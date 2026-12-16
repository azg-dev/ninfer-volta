#include "ops/common/cuda/volta_quadpair.cuh"
#include "ops/common/host/launch.h"
#include "ops/kv_cache/v100/rht_int4.cuh"
#include "ops/softmax_attention/qsa/sparse_gqa/compact.cuh"
#include "ops/softmax_attention/qsa/sparse_gqa/merge.cuh"
#include "ops/softmax_attention/qsa/sparse_gqa/v100/plan.h"

#include <cuda_fp16.h>

namespace ninfer::ops::detail::qsa {
namespace {

constexpr auto kInt4Storage = KvCacheStorage::Int4Group32;
using GeometryQ16           = HeadGeometry<16, 2>;
using UnionTile             = SparseGqaUnionTile;

template <bool Vector>
__device__ __forceinline__ uint2 load_u8_bytes(const std::uint8_t* ptr) {
    if constexpr (Vector) {
        return __ldg(reinterpret_cast<const uint2*>(ptr));
    } else {
        unsigned w[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            w[i] = unsigned(ptr[4 * i + 0]) | (unsigned(ptr[4 * i + 1]) << 8) |
                   (unsigned(ptr[4 * i + 2]) << 16) | (unsigned(ptr[4 * i + 3]) << 24);
        }
        return make_uint2(w[0], w[1]);
    }
}

__device__ __forceinline__ bool i4_scale_exceeds_fp16_safe(__half sc) {
    return (__half_as_ushort(sc) & 0x7fffu) > 0x7000u; // > 8192.0h (7 * sc > 57344)
}

__device__ __forceinline__ bool i4_scale_below_safe_down(__half sc) {
    const unsigned u = __half_as_ushort(sc) & 0x7fffu;
    return u != 0u && u < 0x1000u; // < 2^-11 (times 0.125h would leave FP16 normal range)
}

template <int Warps>
__device__ __forceinline__ int sparse_gqa_sync_or(int pred) {
    if constexpr (Warps == 1) {
        __syncwarp();
        return __any_sync(0xffffffffu, pred);
    } else {
        return __syncthreads_or(pred);
    }
}

// Subtract raw maxima BEFORE scaling by scale_log2 so huge non-pow2 Q*K logits
// (e.g. 1.8e10) never lose exact score==maximum cancellation to FMA rounding.
struct OnlineSoftmaxRowI4 {
    float maximum;
    float sum;

    __device__ OnlineSoftmaxRowI4() : maximum(kAttentionNegativeInfinity), sum(0.0f) {}

    __device__ __forceinline__ float update(float tile_maximum, float scale_log2) {
        const float previous = maximum;
        maximum              = fmaxf(maximum, tile_maximum);
        if (previous == kAttentionNegativeInfinity || maximum == kAttentionNegativeInfinity)
            return 1.0f;
        return common::exp2_approx((previous - maximum) * scale_log2);
    }

    __device__ __forceinline__ void accumulate(float alpha, float tile_sum) {
        sum = __fmaf_rn(sum, alpha, tile_sum);
    }

    __device__ __forceinline__ float probability(float score, float scale_log2) const {
        if (score == kAttentionNegativeInfinity || maximum == kAttentionNegativeInfinity)
            return 0.0f;
        return common::exp2_approx((score - maximum) * scale_log2);
    }
};

__device__ __forceinline__ double i4_dequant_like_hmma_f64(int code, __half sc) {
    const __half qh = __int2half_rn(code);
    if (i4_scale_exceeds_fp16_safe(sc)) {
        return static_cast<double>(__half2float(__hmul(qh, __hmul(sc, __ushort_as_half(0x3000u))))) *
               8.0;
    }
    return static_cast<double>(__half2float(__hmul(qh, sc)));
}

__device__ __forceinline__ float softmax_natural_state_weight(float maximum, float sum,
                                                              float combined) {
    return (sum > 0.0f && combined > -CUDART_INF_F)
               ? common::exp2_approx((maximum - combined) * (2.0f * common::kLog2E))
               : 0.0f;
}

__device__ __noinline__ float qsa_i4_qk_cold_fp32(
    const std::uint16_t* q_smem, const std::uint8_t* key_data, std::int64_t key_row,
    const std::uint8_t* ks_data, std::int64_t ks_row, const std::int64_t* addr_k,
    const std::int64_t* addr_ks, int q_r, int k_tile, float q_inv) {
    const int blk            = k_tile >> 2;
    const int off            = k_tile & 3;
    const std::uint8_t* kptr = key_data + addr_k[blk] + off * key_row;
    const __half* kscp       = reinterpret_cast<const __half*>(ks_data + addr_ks[blk] + off * ks_row);
    double dot               = 0.0;
    for (int d = 0; d < 256; ++d) {
        const half qh = __ushort_as_half(q_smem[q_r * 256 + common::swizzle_xor_64(q_r, d)]);
        dot           = fma(static_cast<double>(__half2float(qh)),
                            i4_dequant_like_hmma_f64(kv::extract_i4_code(kptr, d), kscp[d >> 5]),
                            dot);
    }
    return static_cast<float>(dot * static_cast<double>(q_inv) * 0.03125);
}

__device__ __noinline__ float qsa_i4_pv_cold_fp32(
    const half* p_row, const std::uint8_t* val_data, std::int64_t val_row,
    const std::uint8_t* vs_data, std::int64_t vs_row, const std::int64_t* addr_v,
    const std::int64_t* addr_vs, const unsigned* union_mask, int k0, int end, int k_base, int nk,
    int dim, float cur) {
    double acc = static_cast<double>(cur);
    for (int lk = 0; lk < nk; ++lk) {
        const int k_tile = k_base + lk;
        if (k0 + k_tile >= end) continue;
        if (union_mask != nullptr && (((union_mask[k_tile >> 2] >> ((k_tile & 3) * 8)) & 0xffu) == 0u))
            continue;
        const float pv = __half2float(p_row[lk]);
        if (pv == 0.0f) continue;
        const int blk            = k_tile >> 2;
        const int off            = k_tile & 3;
        const std::uint8_t* vptr = val_data + addr_v[blk] + off * val_row;
        const __half vsc =
            reinterpret_cast<const __half*>(vs_data + addr_vs[blk] + off * vs_row)[dim >> 5];
        acc = fma(static_cast<double>(pv),
                  i4_dequant_like_hmma_f64(kv::extract_i4_code(vptr, dim), vsc), acc);
    }
    return static_cast<float>(acc);
}

__device__ __forceinline__ float safe_rcp_f32(float denom) {
    return (denom > 0.0f && isfinite(denom)) ? __frcp_rn(denom) : 0.0f;
}

template <int Warps, int Queries, int PaddedHeads = 8, int PacketHeads = 8, bool Ragged>
__device__ void prepare_query_rht_i4(const SparseGqaKernelArguments<GeometryQ16, Ragged>& a,
                                     std::int64_t first, std::int64_t last, int head,
                                     std::uint16_t* target, float* q_inv,
                                     unsigned live_mask = ~0u) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int row = warp; row < Queries * PaddedHeads; row += Warps) {
        const int column = row % PaddedHeads;
        const int h      = PacketHeads ? column / 8 * PacketHeads + column % 8 : column;
        const auto q     = first + row / PaddedHeads;
        float values[8]{};
        float inv_row = 1.0f;
        float q_sc    = 1.0f;
        if (q < last && ((live_mask >> (row / PaddedHeads)) & 1u) && h < a.ratio &&
            (!PacketHeads || column % 8 < PacketHeads)) {
            float pre_max = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                values[i] = __bfloat162float(
                    a.query[(q * a.query_heads + head * a.ratio + h) * 256 + lane + 32 * i]);
                pre_max = fmaxf(pre_max, fabsf(values[i]));
            }
            pre_max = common::warp_max(pre_max);
            if (__builtin_expect(pre_max > 1.0e34f && isfinite(pre_max), false)) {
                constexpr float kPreDown = 1.0f / 65536.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) values[i] *= kPreDown;
                inv_row = 65536.0f;
            } else if (__builtin_expect(pre_max > 0.0f && pre_max < 1.0e-30f, false)) {
                constexpr float kPreUp = 65536.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) values[i] *= kPreUp;
                inv_row = 1.0f / 65536.0f;
            }
            kv::rht_d256_forward_inplace(values, lane);
            float post_max    = 0.0f;
            float post_min_nz = 3.4028234e38f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float av = fabsf(values[i]);
                post_max       = fmaxf(post_max, av);
                if (av > 0.0f) post_min_nz = fminf(post_min_nz, av);
            }
            post_max = common::warp_max(post_max);
#pragma unroll
            for (int step = 16; step > 0; step >>= 1)
                post_min_nz = fminf(post_min_nz, __shfl_xor_sync(0xffffffffu, post_min_nz, step));
            if (__builtin_expect(post_max > 0.0f && isfinite(post_max) &&
                                     (post_max > 16384.0f || post_min_nz < (1.0f / 4096.0f)),
                                 false)) {
                const int exp    = static_cast<int>((__float_as_uint(post_max) >> 23) & 0xffu) - 127;
                const int target = (post_max > 16384.0f) ? 8 : 14;
                const int shift  = max(-125, min(120, target - exp));
                q_sc             = __uint_as_float(static_cast<unsigned>(127 + shift) << 23);
                inv_row *= __uint_as_float(static_cast<unsigned>(127 - shift) << 23);
            }
        }
        if (lane == 0) q_inv[row] = inv_row;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            target[row * 256 + common::swizzle_xor_64(row, lane + 32 * i)] =
                __half_as_ushort(__float2half_rn(values[i] * q_sc));
    }
    sparse_gqa_sync<Warps>();
}

template <int N, int Warps, bool Vector, bool ScaleDown = false, bool Ragged, class Present>
__device__ __forceinline__ unsigned load_k_i4_direct(
    const SparseGqaKernelArguments<GeometryQ16, Ragged>& a, const std::int64_t* addr_k,
    const std::int64_t* addr_ks, std::uint16_t* k_smem, int start, int end, Present present) {
    unsigned flags = 0u;
    for (int idx = threadIdx.x; idx < N * 16; idx += Warps * 32) {
        const int row = idx >> 4;
        const int d   = (idx & 15) * 16;
        auto* dst0    = k_smem + row * 256 + common::swizzle_xor_64(row, d);
        auto* dst1    = k_smem + row * 256 + common::swizzle_xor_64(row, d + 8);
        if (start + row < end && present(row)) {
            const int blk   = row >> 2;
            const int off   = row & 3;
            const auto* src = a.key.data + addr_k[blk] + off * a.key.row + (d >> 1);
            __half sc       = reinterpret_cast<const __half*>(
                a.key_scale.data + addr_ks[blk] + off * a.key_scale.row)[d >> 5];
            if constexpr (ScaleDown) {
                sc = __hmul(sc, __ushort_as_half(0x3000u));
            } else {
                if (__builtin_expect(i4_scale_exceeds_fp16_safe(sc), false)) flags |= 1u;
                if (__builtin_expect(i4_scale_below_safe_down(sc), false)) flags |= 2u;
            }
            uint4 lo, hi;
            kv::direct_dequant16_i4(load_u8_bytes<Vector>(src), sc, lo, hi);
            common::store_vec(dst0, lo);
            common::store_vec(dst1, hi);
        } else {
            common::store_vec(dst0, make_uint4(0u, 0u, 0u, 0u));
            common::store_vec(dst1, make_uint4(0u, 0u, 0u, 0u));
        }
    }
    return flags;
}

template <int N, int Warps, bool Vector, bool ScaleDown = false, bool Ragged, class Present>
__device__ __forceinline__ unsigned load_vt_i4_direct(
    const SparseGqaKernelArguments<GeometryQ16, Ragged>& a, const std::int64_t* addr_v,
    const std::int64_t* addr_vs, std::uint16_t* vt_smem, int start, int end, Present present) {
    constexpr int VTStride  = N + 8;
    constexpr int ChunkMask = (N / 8) - 1;
    unsigned flags          = 0u;
    for (int idx = threadIdx.x; idx < (N / 2) * 16; idx += Warps * 32) {
        const int r_pair = idx >> 4;
        const int row0   = r_pair * 2;
        const int row1   = row0 + 1;
        const int d      = (idx & 15) * 16;
        const int blk    = row0 >> 2;
        const int off0   = row0 & 3;
        const int off1   = row1 & 3;
        const int sg     = d >> 5;
        uint4 lo0{}, hi0{}, lo1{}, hi1{};
        if (start + row0 < end && present(row0)) {
            const auto* src0 = a.value.data + addr_v[blk] + off0 * a.value.row + (d >> 1);
            __half s0        = reinterpret_cast<const __half*>(
                a.value_scale.data + addr_vs[blk] + off0 * a.value_scale.row)[sg];
            if constexpr (ScaleDown) {
                s0 = __hmul(s0, __ushort_as_half(0x3000u));
            } else {
                if (__builtin_expect(i4_scale_exceeds_fp16_safe(s0), false)) flags |= 1u;
                if (__builtin_expect(i4_scale_below_safe_down(s0), false)) flags |= 2u;
            }
            kv::direct_dequant16_i4(load_u8_bytes<Vector>(src0), s0, lo0, hi0);
        }
        if (start + row1 < end && present(row1)) {
            const auto* src1 = a.value.data + addr_v[blk] + off1 * a.value.row + (d >> 1);
            __half s1        = reinterpret_cast<const __half*>(
                a.value_scale.data + addr_vs[blk] + off1 * a.value_scale.row)[sg];
            if constexpr (ScaleDown) {
                s1 = __hmul(s1, __ushort_as_half(0x3000u));
            } else {
                if (__builtin_expect(i4_scale_exceeds_fp16_safe(s1), false)) flags |= 1u;
                if (__builtin_expect(i4_scale_below_safe_down(s1), false)) flags |= 2u;
            }
            kv::direct_dequant16_i4(load_u8_bytes<Vector>(src1), s1, lo1, hi1);
        }
        const int pk = (((row0 >> 3) ^ ((d >> 4) & ChunkMask)) << 3) | (row0 & 7);
        const unsigned w0[8]{lo0.x, lo0.y, lo0.z, lo0.w, hi0.x, hi0.y, hi0.z, hi0.w};
        const unsigned w1[8]{lo1.x, lo1.y, lo1.z, lo1.w, hi1.x, hi1.y, hi1.z, hi1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned p0 = __byte_perm(w0[j], w1[j], 0x5410);
            const unsigned p1 = __byte_perm(w0[j], w1[j], 0x7632);
            *reinterpret_cast<unsigned*>(&vt_smem[(d + 2 * j + 0) * VTStride + pk]) = p0;
            *reinterpret_cast<unsigned*>(&vt_smem[(d + 2 * j + 1) * VTStride + pk]) = p1;
        }
    }
    return flags;
}

// Inverse RHT followed by QSA sigmoid gate, strided-32 coalesced across warp lanes.
template <bool Ragged>
__device__ __forceinline__ void store_rht_gated_strided(
    const SparseGqaKernelArguments<GeometryQ16, Ragged>& a, std::int64_t q, int h,
    float (&values)[8], int lane) {
    kv::rht_d256_inverse_inplace(values, lane);
    const auto row_base = (q * a.query_heads + h) * 256;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const auto index = row_base + lane + 32 * i;
        const float gate = __bfloat162float(a.gate[index]);
        a.out[index]     = __float2bfloat16_rn(
            values[i] * __frcp_rn(1.0f + common::exp2_approx(-gate * common::kLog2E)));
    }
}

// Direct output with in-place RHT inverse reusing s.k (512 floats = 2 heads/warp).
// Caller MUST synchronize the CTA after the KV loop before invoking so s.vt is dead.
template <bool Ragged>
__device__ __forceinline__ void store_hmma_direct_i4(
    const SparseGqaKernelArguments<GeometryQ16, Ragged>& a, std::int64_t q, int first_head,
    const float (&acc)[8][8], const float (&inv)[2], int qp, int lane, float* wbuf) {
    const int c0       = qp * 8 + (lane & 2);
    const int row_bit  = lane & 1;
    const bool hi_half = (lane & 16) != 0;
    const auto emit_pair = [&](bool my_half, int hi_idx, int pair_base) {
        if (my_half) {
            const float s_inv = inv[hi_idx];
            float* dst_row    = wbuf + row_bit * 256;
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const int d0 = dt * 32 + c0;
                const int d4 = d0 + 4;
                common::store_vec(
                    dst_row + d0,
                    make_float2((hi_idx ? acc[dt][2] : acc[dt][0]) * s_inv,
                                (hi_idx ? acc[dt][3] : acc[dt][1]) * s_inv));
                common::store_vec(
                    dst_row + d4,
                    make_float2((hi_idx ? acc[dt][6] : acc[dt][4]) * s_inv,
                                (hi_idx ? acc[dt][7] : acc[dt][5]) * s_inv));
            }
        }
        __syncwarp();
#pragma unroll 1
        for (int r = 0; r < 2; ++r) {
            float vals[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) vals[j] = wbuf[r * 256 + lane + 32 * j];
            store_rht_gated_strided(a, q, first_head + pair_base + r, vals, lane);
        }
        __syncwarp();
    };
    emit_pair(!hi_half, 0, 0);
    emit_pair(!hi_half, 1, 2);
    emit_pair(hi_half, 0, 4);
    emit_pair(hi_half, 1, 6);
}

template <bool Ragged>
__device__ __forceinline__ void store_hmma_partial_i4(
    const SparseGqaKernelArguments<GeometryQ16, Ragged>& a, std::int64_t q, int split,
    int first_head, const float (&acc)[8][8], const float (&maximum)[2], const float (&sum)[2],
    int m0, int m1, int qp, int lane) {
    const auto r0 = a.partial_row(q, split, first_head + m0);
    const auto r1 = a.partial_row(q, split, first_head + m1);
    const int c0  = qp * 8 + (lane & 2);
    if (qp == 0 && (lane & 2) == 0) {
        a.maximum[r0] = maximum[0];
        a.sum[r0]     = sum[0];
        a.maximum[r1] = maximum[1];
        a.sum[r1]     = sum[1];
    }
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        const int d0 = dt * 32 + c0;
        const int d4 = d0 + 4;
        common::store_vec(a.numerator + r0 * 256 + d0, make_float2(acc[dt][0], acc[dt][1]));
        common::store_vec(a.numerator + r0 * 256 + d4, make_float2(acc[dt][4], acc[dt][5]));
        common::store_vec(a.numerator + r1 * 256 + d0, make_float2(acc[dt][2], acc[dt][3]));
        common::store_vec(a.numerator + r1 * 256 + d4, make_float2(acc[dt][6], acc[dt][7]));
    }
}

template <int N, int Warps, int MaxQueries, int MaxNK>
struct VoltaGqaI4Storage {
    static constexpr int VTStride = N + 8;
    alignas(16) std::uint16_t q[MaxQueries * 8 * 256];
    union {
        alignas(16) std::uint16_t k[N * 256];
        alignas(16) std::uint16_t vt[256 * VTStride];
        alignas(16) float partial[(N == 64 ? 2 : 1) * 8 * 256];
    };
    alignas(16) half p[Warps][8][MaxNK + 8];
    std::int64_t addr_k[N / 4];
    std::int64_t addr_v[N / 4];
    std::int64_t addr_ks[N / 4];
    std::int64_t addr_vs[N / 4];
    float stat_max[2 * 8];
    float stat_sum[2 * 8];
    float q_inv[MaxQueries * 8];
};

template <int N, int Warps, bool Vector, bool Prefix, int MaxQueries, int MaxNK, bool Ragged>
__device__ __forceinline__ void sparse_gqa_volta_hmma_i4_body(
    const SparseGqaKernelArguments<GeometryQ16, Ragged>& a,
    VoltaGqaI4Storage<N, Warps, MaxQueries, MaxNK>& s, std::int64_t first, int head, int split,
    int packed = Prefix ? Warps : 1) {
    constexpr int Queries     = Prefix ? Warps : 1;
    constexpr int ActiveWarps = Prefix ? Warps : (N / 32);
    constexpr int NK          = Prefix ? N : 32;
    constexpr int KeyTiles32  = NK / 32;
    constexpr int VTStride    = N + 8;
    constexpr int ChunkMask   = (N / 8) - 1;
    static_assert(N == 32 || N == 64);
    static_assert(ActiveWarps <= Warps);
    static_assert(Warps * 512 * sizeof(float) <= sizeof(s.k));

    const int lane       = threadIdx.x & 31;
    const int warp       = threadIdx.x >> 5;
    const int qp         = (lane >> 2) & 3;
    const int r          = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int m0         = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int m1         = m0 | 2;
    const auto total     = std::int64_t(a.tokens) * a.batch;
    const auto last      = a.packet_end(first, packed);
    const auto q         = first + (Prefix ? warp : 0);
    const int first_head = head * 8;
    const bool live      = q < last;

    auto work = a.work(first);
    if constexpr (Prefix) {
        const int end =
            last > first ? (Ragged ? a.work(last - 1).size : a.positions[last - 1] + 1) : 0;
        const int tiles = (end + N - 1) / N;
        work            = {end / 4, end / 4, end, tiles, min(a.splits, tiles)};
    }
    const bool direct =
        !a.numerator || (!Prefix && a.direct_single && work.size && work.splits == 1);
    if constexpr (!Prefix)
        if (direct && split) return;
    if (!work.size) {
        if (!a.numerator) {
            for (int i = threadIdx.x; i < packed * 8 * 128; i += Warps * 32) {
                const auto dstq = first + i / (8 * 128);
                if (dstq < total) {
                    *reinterpret_cast<unsigned*>(
                        a.out + (dstq * a.query_heads + first_head + (i / 128) % 8) * 256 +
                        (i % 128) * 2) = 0;
                }
            }
        }
        return;
    }
    if (split >= work.splits) return;

    const int start      = split * work.tiles / work.splits * N;
    const int end        = min(work.size, (split + 1) * work.tiles / work.splits * N);
    const int position   = Prefix ? (live ? a.positions[q] : -1) : end - 1;
    const auto address_q = Prefix ? last - 1 : first;

    prepare_query_rht_i4<Warps, Queries, 8, 8>(a, first, last, head, s.q, s.q_inv);

    constexpr float scale = 2.0f * common::kLog2E;
    float acc[8][8]{};
    OnlineSoftmaxRowI4 state[2];

    const int q_base          = (Prefix ? warp : 0) * 8;
    const int q_row           = q_base + r;
    const float q_inv_row[2]{s.q_inv[q_base + m0], s.q_inv[q_base + m1]};
    const int k_base          = Prefix ? 0 : warp * 32;
    const auto always_present = [](int) { return true; };

    for (int k0 = start; k0 < end; k0 += N) {
        if (threadIdx.x < N / 4 && k0 + 4 * int(threadIdx.x) < end) {
            const int i       = threadIdx.x;
            const int ordinal = k0 / 4 + i;
            const int id      = ordinal == work.count         ? work.complete
                                : work.count == work.complete ? ordinal
                                                              : a.ids[address_q * 512 + ordinal];
            const auto page =
                a.tables[std::int64_t(a.table_row(address_q)) * a.table_stride + id / 16];
            const int row = (id % 16) * 4;
            s.addr_k[i]   = page + row * a.key.row + head * a.key.head;
            s.addr_v[i]   = page + row * a.value.row + head * a.value.head;
            s.addr_ks[i]  = page + row * a.key_scale.row + head * a.key_scale.head;
            s.addr_vs[i]  = page + row * a.value_scale.row + head * a.value_scale.head;
        }
        sparse_gqa_sync<Warps>();

        const unsigned k_flags =
            load_k_i4_direct<N, Warps, Vector, false>(a, s.addr_k, s.addr_ks, s.k, k0, end,
                                                      always_present);
        const bool k_huge  = sparse_gqa_sync_or<Warps>(k_flags & 1u) != 0;
        const bool k_mixed = k_huge && (sparse_gqa_sync_or<Warps>(k_flags & 2u) != 0);
        if (__builtin_expect(k_huge && !k_mixed, false)) {
            load_k_i4_direct<N, Warps, Vector, true>(a, s.addr_k, s.addr_ks, s.k, k0, end,
                                                     always_present);
            sparse_gqa_sync<Warps>();
        }

        float alpha[2]{1.0f, 1.0f};
        if (warp < ActiveWarps) {
            float score[KeyTiles32][8]{};
            if (__builtin_expect(k_mixed, false)) {
#pragma unroll
                for (int kt = 0; kt < KeyTiles32; ++kt) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int hi = (i >> 1) & 1;
                        const int local_k =
                            kt * 32 + qp * 8 + ((i & 1) | (lane & 2) | ((i >> 2) << 2));
                        const int k_tile = k_base + local_k;
                        if (k0 + k_tile <= position && k0 + k_tile < end) {
                            score[kt][i] = qsa_i4_qk_cold_fp32(
                                s.q, a.key.data, a.key.row, a.key_scale.data, a.key_scale.row,
                                s.addr_k, s.addr_ks, q_base + (hi ? m1 : m0), k_tile,
                                q_inv_row[hi]);
                        }
                    }
                }
            } else {
                for (int d = 0; d < 256; d += 8) {
                    const uint4 qv = *reinterpret_cast<const uint4*>(
                        s.q + q_row * 256 + common::swizzle_xor_64(q_row, d));
#pragma unroll
                    for (int kt = 0; kt < KeyTiles32; ++kt) {
                        const int kr   = k_base + kt * 32 + qp * 8 + r;
                        const uint4 kv = *reinterpret_cast<const uint4*>(
                            s.k + kr * 256 + common::swizzle_xor_64(kr, d));
                        volta_qpn_mma(score[kt], qv.x, qv.y, kv.x, kv.y);
                        volta_qpn_mma(score[kt], qv.z, qv.w, kv.z, kv.w);
                    }
                }
                const float k_mult[2]{q_inv_row[0] * (k_huge ? 0.25f : 0.03125f),
                                      q_inv_row[1] * (k_huge ? 0.25f : 0.03125f)};
#pragma unroll
                for (int kt = 0; kt < KeyTiles32; ++kt)
#pragma unroll
                    for (int i = 0; i < 8; ++i) score[kt][i] *= k_mult[(i >> 1) & 1];
            }

            float maximum[2]{-CUDART_INF_F, -CUDART_INF_F};
#pragma unroll
            for (int kt = 0; kt < KeyTiles32; ++kt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int hi = (i >> 1) & 1;
                    const int local_k =
                        kt * 32 + qp * 8 + ((i & 1) | (lane & 2) | ((i >> 2) << 2));
                    if (k0 + k_base + local_k > position) score[kt][i] = -CUDART_INF_F;
                    maximum[hi] = fmaxf(maximum[hi], score[kt][i]);
                }
            }
#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                maximum[hi] = fmaxf(maximum[hi], __shfl_xor_sync(0xffffffffu, maximum[hi], 2));
                maximum[hi] = fmaxf(maximum[hi], __shfl_xor_sync(0xffffffffu, maximum[hi], 4));
                maximum[hi] = fmaxf(maximum[hi], __shfl_xor_sync(0xffffffffu, maximum[hi], 8));
            }
            alpha[0] = state[0].update(maximum[0], scale);
            alpha[1] = state[1].update(maximum[1], scale);

            float tile_sum[2]{};
#pragma unroll
            for (int kt = 0; kt < KeyTiles32; ++kt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int hi = (i >> 1) & 1;
                    const int local_k =
                        kt * 32 + qp * 8 + ((i & 1) | (lane & 2) | ((i >> 2) << 2));
                    const float p = state[hi].probability(score[kt][i], scale);
                    tile_sum[hi] += p;
                    s.p[warp][hi ? m1 : m0][local_k] = __float2half_rn(p);
                }
            }
            state[0].accumulate(alpha[0], tile_sum[0]);
            state[1].accumulate(alpha[1], tile_sum[1]);
        }
        sparse_gqa_sync<Warps>();

        const unsigned v_flags =
            load_vt_i4_direct<N, Warps, Vector, false>(a, s.addr_v, s.addr_vs, s.vt, k0, end,
                                                       always_present);
        const bool v_huge  = sparse_gqa_sync_or<Warps>(v_flags & 1u) != 0;
        const bool v_mixed = v_huge && (sparse_gqa_sync_or<Warps>(v_flags & 2u) != 0);
        if (__builtin_expect(v_huge && !v_mixed, false)) {
            load_vt_i4_direct<N, Warps, Vector, true>(a, s.addr_v, s.addr_vs, s.vt, k0, end,
                                                      always_present);
            sparse_gqa_sync<Warps>();
        }

        if (warp < ActiveWarps) {
            if (__builtin_expect(v_mixed, false)) {
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int hi  = (i >> 1) & 1;
                        const int dim = dt * 32 + qp * 8 + (lane & 2) + ((i & 4) ? 4 : 0) + (i & 1);
                        acc[dt][i]    = qsa_i4_pv_cold_fp32(
                            &s.p[warp][hi ? m1 : m0][0], a.value.data, a.value.row,
                            a.value_scale.data, a.value_scale.row, s.addr_v, s.addr_vs, nullptr,
                            k0, end, k_base, NK, dim, acc[dt][i] * alpha[hi]);
                    }
                }
            } else {
                const float a_mul[2]{alpha[0] * (v_huge ? 0.125f : 1.0f),
                                     alpha[1] * (v_huge ? 0.125f : 1.0f)};
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[dt][i] *= a_mul[(i >> 1) & 1];
                }
                for (int k8 = 0; k8 < NK; k8 += 8) {
                    const uint4 pv    = *reinterpret_cast<const uint4*>(&s.p[warp][r][k8]);
                    const int k_chunk = (k_base + k8) >> 3;
#pragma unroll
                    for (int dt = 0; dt < 8; ++dt) {
                        const int col_d = dt * 32 + qp * 8 + r;
                        const int pk    = ((k_chunk ^ ((col_d >> 4) & ChunkMask)) << 3);
                        const uint4 vv =
                            *reinterpret_cast<const uint4*>(&s.vt[col_d * VTStride + pk]);
                        volta_qpn_mma(acc[dt], pv.x, pv.y, vv.x, vv.y);
                        volta_qpn_mma(acc[dt], pv.z, pv.w, vv.z, vv.w);
                    }
                }
                if (__builtin_expect(v_huge, false)) {
#pragma unroll
                    for (int dt = 0; dt < 8; ++dt)
#pragma unroll
                        for (int i = 0; i < 8; ++i) acc[dt][i] *= 8.0f;
                }
            }
        }
        if (__builtin_expect(v_mixed, false)) sparse_gqa_sync<Warps>();
    }

    float maximum[2]{state[0].maximum, state[1].maximum};
    float sum[2]{state[0].sum, state[1].sum};
    if (warp < ActiveWarps) {
#pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            sum[hi] += __shfl_xor_sync(0xffffffffu, sum[hi], 2);
            sum[hi] += __shfl_xor_sync(0xffffffffu, sum[hi], 4);
            sum[hi] += __shfl_xor_sync(0xffffffffu, sum[hi], 8);
        }
    }

    if constexpr (!Prefix && ActiveWarps > 1) {
        sparse_gqa_sync<Warps>();
        if (warp < ActiveWarps) {
            if (qp == 0 && (lane & 2) == 0) {
                s.stat_max[warp * 8 + m0] = maximum[0];
                s.stat_max[warp * 8 + m1] = maximum[1];
                s.stat_sum[warp * 8 + m0] = sum[0];
                s.stat_sum[warp * 8 + m1] = sum[1];
            }
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int h = (i & 2) ? m1 : m0;
                    const int d = dt * 32 + qp * 8 + ((i & 1) | (lane & 2) | ((i >> 2) << 2));
                    s.partial[(warp * 8 + h) * 256 + d] = acc[dt][i];
                }
            }
        }
        sparse_gqa_sync<Warps>();
        if (warp != 0 || q >= total || q >= first + packed) return;
        for (int h = 0; h < 8; ++h) {
            float m_comb = -CUDART_INF_F;
#pragma unroll
            for (int w = 0; w < ActiveWarps; ++w) m_comb = fmaxf(m_comb, s.stat_max[w * 8 + h]);
            float weights[ActiveWarps];
            float s_comb = 0.0f;
#pragma unroll
            for (int w = 0; w < ActiveWarps; ++w) {
                weights[w] = softmax_natural_state_weight(s.stat_max[w * 8 + h],
                                                          s.stat_sum[w * 8 + h], m_comb);
                s_comb += weights[w] * s.stat_sum[w * 8 + h];
            }
            if (direct) {
                if (live) {
                    float vals[8]{};
#pragma unroll
                    for (int w = 0; w < ActiveWarps; ++w) {
#pragma unroll
                        for (int j = 0; j < 8; ++j)
                            vals[j] += weights[w] * s.partial[(w * 8 + h) * 256 + lane + 32 * j];
                    }
                    const float inv = safe_rcp_f32(s_comb);
#pragma unroll
                    for (int j = 0; j < 8; ++j) vals[j] *= inv;
                    store_rht_gated_strided(a, q, first_head + h, vals, lane);
                } else {
                    common::store_vec(a.out + (q * a.query_heads + first_head + h) * 256 + lane * 8,
                                      make_uint4(0u, 0u, 0u, 0u));
                }
            } else {
                float vals[8]{};
#pragma unroll
                for (int w = 0; w < ActiveWarps; ++w) {
                    const float4 lo =
                        common::load_vec<float4>(s.partial + (w * 8 + h) * 256 + lane * 8);
                    const float4 hi =
                        common::load_vec<float4>(s.partial + (w * 8 + h) * 256 + lane * 8 + 4);
                    vals[0] += weights[w] * lo.x;
                    vals[1] += weights[w] * lo.y;
                    vals[2] += weights[w] * lo.z;
                    vals[3] += weights[w] * lo.w;
                    vals[4] += weights[w] * hi.x;
                    vals[5] += weights[w] * hi.y;
                    vals[6] += weights[w] * hi.z;
                    vals[7] += weights[w] * hi.w;
                }
                const auto row = a.partial_row(q, split, first_head + h);
                common::store_vec(a.numerator + row * 256 + lane * 8,
                                  make_float4(vals[0], vals[1], vals[2], vals[3]));
                common::store_vec(a.numerator + row * 256 + lane * 8 + 4,
                                  make_float4(vals[4], vals[5], vals[6], vals[7]));
                if (lane == 0) {
                    a.maximum[row] = m_comb;
                    a.sum[row]     = s_comb;
                }
            }
        }
        return;
    }

    if (direct) sparse_gqa_sync<Warps>();
    if (warp >= ActiveWarps || q >= total || q >= first + packed) return;
    if (direct) {
        if (live) {
            const float inv[2]{(sum[0] > 0.0f && isfinite(sum[0])) ? __frcp_rn(sum[0]) : 0.0f,
                               (sum[1] > 0.0f && isfinite(sum[1])) ? __frcp_rn(sum[1]) : 0.0f};
            float* wbuf = reinterpret_cast<float*>(s.k) + warp * 512;
            store_hmma_direct_i4(a, q, first_head, acc, inv, qp, lane, wbuf);
        } else {
            for (int i = lane; i < 8 * 128; i += 32) {
                *reinterpret_cast<unsigned*>(
                    a.out + (q * a.query_heads + first_head + i / 128) * 256 + (i % 128) * 2) = 0;
            }
        }
        return;
    }
    store_hmma_partial_i4(a, q, split, first_head, acc, maximum, sum, m0, m1, qp, lane);
}

template <int N, int Warps, bool Vector, bool Prefix, bool Ragged>
__launch_bounds__(Warps * 32, 1) __global__ void sparse_gqa_volta_hmma_i4_kernel(
    const __grid_constant__ SparseGqaKernelArguments<GeometryQ16, Ragged> a, int slab_queries) {
    constexpr int MaxQueries = Prefix ? Warps : 1;
    constexpr int MaxNK      = Prefix ? N : 32;
    extern __shared__ __align__(16) unsigned char smem[];
    auto& s = *reinterpret_cast<VoltaGqaI4Storage<N, Warps, MaxQueries, MaxNK>*>(smem);
    const auto group =
        std::int64_t(a.group_query(Prefix ? blockIdx.x : sparse_gqa_group_block(a, blockIdx.x)));
    constexpr int Queries = Prefix ? Warps : 1;
    auto first            = a.begin + group * (Prefix ? Queries : 1);
    int packed            = Prefix ? Queries : 1;
    if constexpr (Prefix) {
        const int leading = (slab_queries - 1) % Queries + 1;
        first             = a.begin + (group ? leading + (group - 1) * Queries : 0);
        if (!group) packed = leading;
    }
    const int head = a.group_head(Prefix ? blockIdx.x : sparse_gqa_group_block(a, blockIdx.x));
    if constexpr (Prefix) {
        if (sparse_gqa_all_selected<Queries>(a, first, packed)) {
            sparse_gqa_volta_hmma_i4_body<N, Warps, Vector, true>(a, s, first, head, blockIdx.y,
                                                                  packed);
        } else {
            const auto total = std::int64_t(a.tokens) * a.batch;
            for (int i = 0; i < packed && first + i < total; ++i) {
                sparse_gqa_volta_hmma_i4_body<N, Warps, Vector, false>(a, s, first + i, head,
                                                                       blockIdx.y);
                sparse_gqa_sync<Warps>();
            }
        }
    } else {
        sparse_gqa_volta_hmma_i4_body<N, Warps, Vector, false>(
            a, s, first, head, sparse_gqa_split(a, blockIdx.x, blockIdx.y));
    }
}

// ---------- Volta Native HMMA.884 BlockUnion for INT4 G32 + RHT ----------

template <bool Ragged>
__global__ void classify_tiles_volta_i4(
    const __grid_constant__ SparseGqaKernelArguments<GeometryQ16, Ragged> a, int queries,
    int limit) {
    const int tid = threadIdx.x, m = tid / 32, lane = tid % 32;
    const int offset = blockIdx.x * UnionTile::queries;
    const int n      = min(UnionTile::queries, queries - offset);
    const auto first = a.begin + offset;
    auto& tile       = a.union_tiles[blockIdx.x];
    if (!a.same_segment(first, first + n)) {
        if (!tid) tile.count = UnionTile::fallback;
        return;
    }
    const auto q        = first + m;
    const auto work     = m < n ? a.work(q) : SparseGqaWork{};
    const unsigned live = __syncthreads_or(work.size > 0);
    if (!live) {
        if (!tid) {
            tile.count = 0;
            tile.live  = 0;
        }
        return;
    }
    if (__syncthreads_and(work.count == work.complete && work.size <= 2048)) {
        if (!tid) tile.count = UnionTile::dense;
        return;
    }
    constexpr int slots = 2048;
    __shared__ int ids[slots], used, written;
    __shared__ unsigned masks[slots], active;
    for (int i = tid; i < slots; i += blockDim.x) {
        ids[i]   = -1;
        masks[i] = 0;
    }
    if (!tid) {
        used = written = 0;
        active         = 0;
    }
    __syncthreads();
    if (!lane && work.size) atomicOr(&active, 1u << m);
    const int tail = work.size % 4;
    for (int base = 0; base < 513; base += 32) {
        const int i = base + lane;
        if (i < work.count || (i == work.count && tail)) {
            const int id = i == work.count               ? work.complete
                           : work.count == work.complete ? i
                                                         : a.ids[q * 512 + i];
            const unsigned mask =
                (0x01010101u << m) & (i == work.count ? ~0u >> ((4 - tail) * 8) : ~0u);
            unsigned slot = (unsigned(id) * 2654435761u) >> 21;
            for (;;) {
                const int prior = atomicCAS(&ids[slot], -1, id);
                if (prior == -1 || prior == id) {
                    if (prior == -1) atomicAdd(&used, 1);
                    atomicOr(&masks[slot], mask);
                    break;
                }
                slot = (slot + 1) % slots;
            }
        }
        __syncthreads();
        if (used > limit) {
            if (!tid) tile.count = UnionTile::fallback;
            return;
        }
        __syncthreads();
    }
    for (int i = tid; i < slots; i += blockDim.x) {
        const unsigned occupied = __ballot_sync(~0u, ids[i] >= 0);
        int base                = 0;
        if (!lane && occupied) base = atomicAdd(&written, __popc(occupied));
        base = __shfl_sync(~0u, base, 0);
        if (ids[i] >= 0)
            tile.blocks[base + __popc(occupied & ((1u << lane) - 1u))] = {ids[i], masks[i]};
    }
    if (!tid) {
        tile.count = used;
        tile.live  = active;
    }
}

struct VoltaUnionI4Storage {
    static constexpr int N        = 32;
    static constexpr int Warps    = 8;
    static constexpr int VTStride = N + 8;
    alignas(16) std::uint16_t q[Warps * 8 * 256];
    union {
        alignas(16) std::uint16_t k[N * 256];
        alignas(16) std::uint16_t vt[256 * VTStride];
    };
    alignas(16) half p[Warps][8][N + 8];
    std::int64_t addr_k[N / 4];
    std::int64_t addr_v[N / 4];
    std::int64_t addr_ks[N / 4];
    std::int64_t addr_vs[N / 4];
    unsigned mask[N / 4];
    float q_inv[Warps * 8];
};
static_assert(VoltaUnionI4Storage::Warps * 512 * sizeof(float) <=
              sizeof(VoltaUnionI4Storage::k));

template <bool Dense, bool Vector, bool Ragged>
__launch_bounds__(256, 1) __global__ void qsa_volta_hmma_union_i4_kernel(
    const __grid_constant__ SparseGqaKernelArguments<GeometryQ16, Ragged> a, int queries) {
    constexpr int N         = VoltaUnionI4Storage::N;
    constexpr int Warps     = VoltaUnionI4Storage::Warps;
    constexpr int VTStride  = VoltaUnionI4Storage::VTStride;
    constexpr int ChunkMask = (N / 8) - 1;
    extern __shared__ __align__(16) unsigned char smem[];
    auto& s = *reinterpret_cast<VoltaUnionI4Storage*>(smem);

    const int group = (queries + 7) / 8 - 1 - int(blockIdx.x);
    const int head  = int(blockIdx.z);
    const int count = a.union_tiles[group].count;
    if (Dense ? count != UnionTile::dense : count < 0) return;

    const int offset      = group * 8;
    const auto first      = a.begin + offset;
    const int packed      = min(8, queries - offset);
    const auto last       = a.packet_end(first, packed);
    const int lane        = threadIdx.x & 31;
    const int warp        = threadIdx.x >> 5;
    const int qp          = (lane >> 2) & 3;
    const int r           = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int m0          = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int m1          = m0 | 2;
    const auto q          = first + warp;
    const unsigned active = Dense ? ~0u : a.union_tiles[group].live;
    const bool live       = (q < last) && ((active >> warp) & 1u);
    const int position    = Dense && live ? a.positions[q] : -1;
    const int end         = Dense ? (last > first ? a.positions[last - 1] + 1 : 0) : count * 4;
    const int first_head  = head * 8;

    prepare_query_rht_i4<Warps, Warps, 8, 8>(a, first, last, head, s.q, s.q_inv, active);

    constexpr float scale = 2.0f * common::kLog2E;
    float acc[8][8]{};
    OnlineSoftmaxRowI4 state[2];

    const int tiles    = (end + N - 1) / N;
    const int low      = int(blockIdx.y) * tiles / a.splits * N;
    const int high     = min(end, (int(blockIdx.y) + 1) * tiles / a.splits * N);
    const int q_base   = warp * 8;
    const int q_row    = q_base + r;
    const float q_inv_row[2]{s.q_inv[q_base + m0], s.q_inv[q_base + m1]};
    const auto present = [&](int row) {
        return Dense || (((s.mask[row >> 2] >> ((row & 3) * 8)) & 0xffu) != 0u);
    };

    for (int k0 = low; k0 < high; k0 += N) {
        if (threadIdx.x < N / 4) {
            const int i = threadIdx.x;
            if (k0 + 4 * i < end) {
                const int ordinal = k0 / 4 + i;
                int id            = ordinal;
                if constexpr (!Dense) {
                    const auto block = a.union_tiles[group].blocks[ordinal];
                    id               = block.id;
                    s.mask[i]        = block.membership;
                }
                const auto page =
                    a.tables[std::int64_t(a.table_row(first)) * a.table_stride + id / 16];
                const int row = (id % 16) * 4;
                s.addr_k[i]   = page + row * a.key.row + head * a.key.head;
                s.addr_v[i]   = page + row * a.value.row + head * a.value.head;
                s.addr_ks[i]  = page + row * a.key_scale.row + head * a.key_scale.head;
                s.addr_vs[i]  = page + row * a.value_scale.row + head * a.value_scale.head;
            } else if constexpr (!Dense) {
                s.mask[i] = 0u;
            }
        }
        __syncthreads();

        const unsigned k_flags =
            load_k_i4_direct<N, Warps, Vector, false>(a, s.addr_k, s.addr_ks, s.k, k0, end,
                                                      present);
        const bool k_huge  = __syncthreads_or(k_flags & 1u) != 0;
        const bool k_mixed = k_huge && (__syncthreads_or(k_flags & 2u) != 0);
        if (__builtin_expect(k_huge && !k_mixed, false)) {
            load_k_i4_direct<N, Warps, Vector, true>(a, s.addr_k, s.addr_ks, s.k, k0, end, present);
            __syncthreads();
        }

        float score[8]{};
        if (__builtin_expect(k_mixed, false)) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int hi      = (i >> 1) & 1;
                const int local_k = qp * 8 + ((i & 1) | (lane & 2) | ((i >> 2) << 2));
                const bool k_ok   = Dense
                                        ? (k0 + local_k <= position && k0 + local_k < end)
                                        : (k0 + local_k < end &&
                                           (s.mask[local_k >> 2] & (1u << (8 * (local_k & 3) + warp))));
                if (k_ok) {
                    score[i] = qsa_i4_qk_cold_fp32(
                        s.q, a.key.data, a.key.row, a.key_scale.data, a.key_scale.row, s.addr_k,
                        s.addr_ks, q_base + (hi ? m1 : m0), local_k, q_inv_row[hi]);
                }
            }
        } else {
            for (int d = 0; d < 256; d += 8) {
                const uint4 qv = *reinterpret_cast<const uint4*>(
                    s.q + q_row * 256 + common::swizzle_xor_64(q_row, d));
                const int kr   = qp * 8 + r;
                const uint4 kv = *reinterpret_cast<const uint4*>(
                    s.k + kr * 256 + common::swizzle_xor_64(kr, d));
                volta_qpn_mma(score, qv.x, qv.y, kv.x, kv.y);
                volta_qpn_mma(score, qv.z, qv.w, kv.z, kv.w);
            }
            const float k_mult[2]{q_inv_row[0] * (k_huge ? 0.25f : 0.03125f),
                                  q_inv_row[1] * (k_huge ? 0.25f : 0.03125f)};
#pragma unroll
            for (int i = 0; i < 8; ++i) score[i] *= k_mult[(i >> 1) & 1];
        }

        float maximum[2]{-CUDART_INF_F, -CUDART_INF_F};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int hi      = (i >> 1) & 1;
            const int local_k = qp * 8 + ((i & 1) | (lane & 2) | ((i >> 2) << 2));
            if constexpr (Dense) {
                if (k0 + local_k > position) score[i] = -CUDART_INF_F;
            } else {
                if (k0 + local_k >= end ||
                    !(s.mask[local_k >> 2] & (1u << (8 * (local_k & 3) + warp))))
                    score[i] = -CUDART_INF_F;
            }
            maximum[hi] = fmaxf(maximum[hi], score[i]);
        }
#pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            maximum[hi] = fmaxf(maximum[hi], __shfl_xor_sync(0xffffffffu, maximum[hi], 2));
            maximum[hi] = fmaxf(maximum[hi], __shfl_xor_sync(0xffffffffu, maximum[hi], 4));
            maximum[hi] = fmaxf(maximum[hi], __shfl_xor_sync(0xffffffffu, maximum[hi], 8));
        }
        const float alpha[2]{state[0].update(maximum[0], scale),
                             state[1].update(maximum[1], scale)};

        float tile_sum[2]{};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int hi      = (i >> 1) & 1;
            const int local_k = qp * 8 + ((i & 1) | (lane & 2) | ((i >> 2) << 2));
            const float p     = state[hi].probability(score[i], scale);
            tile_sum[hi] += p;
            s.p[warp][hi ? m1 : m0][local_k] = __float2half_rn(p);
        }
        state[0].accumulate(alpha[0], tile_sum[0]);
        state[1].accumulate(alpha[1], tile_sum[1]);
        __syncthreads();

        const unsigned v_flags =
            load_vt_i4_direct<N, Warps, Vector, false>(a, s.addr_v, s.addr_vs, s.vt, k0, end,
                                                       present);
        const bool v_huge  = __syncthreads_or(v_flags & 1u) != 0;
        const bool v_mixed = v_huge && (__syncthreads_or(v_flags & 2u) != 0);
        if (__builtin_expect(v_huge && !v_mixed, false)) {
            load_vt_i4_direct<N, Warps, Vector, true>(a, s.addr_v, s.addr_vs, s.vt, k0, end,
                                                      present);
            __syncthreads();
        }

        if (__builtin_expect(v_mixed, false)) {
            const unsigned* u_mask = Dense ? nullptr : s.mask;
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int hi  = (i >> 1) & 1;
                    const int dim = dt * 32 + qp * 8 + (lane & 2) + ((i & 4) ? 4 : 0) + (i & 1);
                    acc[dt][i]    = qsa_i4_pv_cold_fp32(
                        &s.p[warp][hi ? m1 : m0][0], a.value.data, a.value.row,
                        a.value_scale.data, a.value_scale.row, s.addr_v, s.addr_vs, u_mask, k0,
                        end, 0, N, dim, acc[dt][i] * alpha[hi]);
                }
            }
        } else {
            const float a_mul[2]{alpha[0] * (v_huge ? 0.125f : 1.0f),
                                 alpha[1] * (v_huge ? 0.125f : 1.0f)};
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[dt][i] *= a_mul[(i >> 1) & 1];
            }
            for (int k8 = 0; k8 < N; k8 += 8) {
                const uint4 pv    = *reinterpret_cast<const uint4*>(&s.p[warp][r][k8]);
                const int k_chunk = k8 >> 3;
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    const int col_d = dt * 32 + qp * 8 + r;
                    const int pk    = ((k_chunk ^ ((col_d >> 4) & ChunkMask)) << 3);
                    const uint4 vv  = *reinterpret_cast<const uint4*>(&s.vt[col_d * VTStride + pk]);
                    volta_qpn_mma(acc[dt], pv.x, pv.y, vv.x, vv.y);
                    volta_qpn_mma(acc[dt], pv.z, pv.w, vv.z, vv.w);
                }
            }
            if (__builtin_expect(v_huge, false)) {
#pragma unroll
                for (int dt = 0; dt < 8; ++dt)
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[dt][i] *= 8.0f;
            }
        }
        if (__builtin_expect(v_mixed, false)) __syncthreads();
    }

    float maximum[2]{state[0].maximum, state[1].maximum};
    float sum[2]{state[0].sum, state[1].sum};
#pragma unroll
    for (int hi = 0; hi < 2; ++hi) {
        sum[hi] += __shfl_xor_sync(0xffffffffu, sum[hi], 2);
        sum[hi] += __shfl_xor_sync(0xffffffffu, sum[hi], 4);
        sum[hi] += __shfl_xor_sync(0xffffffffu, sum[hi], 8);
    }

    if (a.numerator) {
        if (!live) return;
        store_hmma_partial_i4(a, q, int(blockIdx.y), first_head, acc, maximum, sum, m0, m1, qp,
                              lane);
        return;
    }
    __syncthreads();
    if (warp >= packed) return;
    if (!live) {
        for (int i = lane; i < 8 * 128; i += 32) {
            *reinterpret_cast<unsigned*>(a.out + (q * a.query_heads + first_head + i / 128) * 256 +
                                         (i % 128) * 2) = 0;
        }
        return;
    }
    const float inv[2]{(sum[0] > 0.0f && isfinite(sum[0])) ? __frcp_rn(sum[0]) : 0.0f,
                       (sum[1] > 0.0f && isfinite(sum[1])) ? __frcp_rn(sum[1]) : 0.0f};
    float* wbuf = reinterpret_cast<float*>(s.k) + warp * 512;
    store_hmma_direct_i4(a, q, first_head, acc, inv, qp, lane, wbuf);
}

template <bool Vector, bool Ragged>
__launch_bounds__(64, 1) __global__ void qsa_volta_hmma_fallback_i4_kernel(
    const __grid_constant__ SparseGqaKernelArguments<GeometryQ16, Ragged> a) {
    const int q_local = a.group_query(blockIdx.x);
    if (a.union_tiles[q_local / UnionTile::queries].count != UnionTile::fallback) return;
    extern __shared__ __align__(16) unsigned char smem[];
    auto& s = *reinterpret_cast<VoltaGqaI4Storage<64, 2, 1, 32>*>(smem);
    sparse_gqa_volta_hmma_i4_body<64, 2, Vector, false>(a, s, a.begin + q_local,
                                                        a.group_head(blockIdx.x), int(blockIdx.y));
}

// ---------- Split-K Merge Kernels with RHT Inverse + Sigmoid Gate ----------

template <bool Ragged>
__device__ __forceinline__ void sparse_gqa_merge_i4_row(
    const SparseGqaKernelArguments<GeometryQ16, Ragged>& a, std::int64_t q, int h,
    SparseGqaWork work, float* weights) {
    const int lane = threadIdx.x & 31;
    float inverse;
    if (work.splits == 1) {
        inverse = safe_rcp_f32(a.sum[a.partial_row(q, 0, h)]);
    } else {
        float maximum = -CUDART_INF_F;
        for (int i = lane; i < work.splits; i += 32)
            maximum = fmaxf(maximum, a.maximum[a.partial_row(q, i, h)]);
        maximum   = common::warp_max(maximum);
        float sum = 0.0f;
        for (int i = lane; i < work.splits; i += 32) {
            const auto row = a.partial_row(q, i, h);
            const auto w   = softmax_natural_state_weight(a.maximum[row], a.sum[row], maximum);
            weights[i]     = w;
            sum += w * a.sum[row];
        }
        inverse = safe_rcp_f32(common::warp_sum(sum));
        __syncwarp();
    }
    float values[8]{};
    for (int i = 0; i < work.splits; ++i) {
        const float weight = work.splits == 1 ? 1.0f : weights[i];
        const float* num   = a.numerator + a.partial_row(q, i, h) * 256;
#pragma unroll
        for (int j = 0; j < 8; ++j) values[j] += weight * num[lane + 32 * j];
    }
#pragma unroll
    for (auto& v : values) v *= inverse;
    store_rht_gated_strided(a, q, h, values, lane);
}

template <bool Ragged>
__global__ void sparse_gqa_merge_i4_kernel(SparseGqaKernelArguments<GeometryQ16, Ragged> a) {
    if (!a.numerator) return;
    const auto q    = a.begin + a.head_query(blockIdx.x);
    const int h     = a.head_index(blockIdx.x);
    const int d     = threadIdx.x * 2;
    const auto work = a.work(q);
    if (a.direct_single && work.size && work.splits <= 1) return;
    if (!work.size) {
        *reinterpret_cast<unsigned*>(a.out + (q * a.query_heads + h) * 256 + d) = 0u;
        return;
    }
    __shared__ float weights[64], denominator;
    if (work.splits <= 16) {
        if (threadIdx.x < 32) sparse_gqa_merge_i4_row(a, q, h, work, weights);
        return;
    }
    if (threadIdx.x < 32) {
        const int lane = threadIdx.x;
        float m        = -CUDART_INF_F;
        for (int s = lane; s < work.splits; s += 32)
            m = fmaxf(m, a.maximum[a.partial_row(q, s, h)]);
        m         = common::warp_max(m);
        float sum = 0.0f;
        for (int s = lane; s < work.splits; s += 32) {
            const auto i  = a.partial_row(q, s, h);
            const float w = softmax_natural_state_weight(a.maximum[i], a.sum[i], m);
            weights[s]    = w;
            sum += w * a.sum[i];
        }
        sum = common::warp_sum(sum);
        if (lane == 0) denominator = sum;
    }
    __syncthreads();
    float x = 0.0f, y = 0.0f;
    for (int s = 0; s < work.splits; ++s) {
        const auto v =
            *reinterpret_cast<const float2*>(a.numerator + a.partial_row(q, s, h) * 256 + d);
        x += weights[s] * v.x;
        y += weights[s] * v.y;
    }
    const float inv = safe_rcp_f32(denominator);
    __shared__ float row[256];
    row[d]     = x * inv;
    row[d + 1] = y * inv;
    __syncthreads();
    if (threadIdx.x < 32) {
        const int lane = threadIdx.x;
        float values[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) values[i] = row[lane + 32 * i];
        store_rht_gated_strided(a, q, h, values, lane);
    }
}

template <int Heads, bool Union = false, bool Ragged>
__global__ void sparse_gqa_merge_i4_warp_kernel(SparseGqaKernelArguments<GeometryQ16, Ragged> a) {
    if (!a.numerator) return;
    const int lane       = threadIdx.x & 31;
    const int warp       = threadIdx.x >> 5;
    constexpr int groups = (a.query_heads + Heads - 1) / Heads;
    const auto q         = a.begin + blockIdx.x / groups;
    const int h          = blockIdx.x % groups * Heads + warp;
    if (h >= a.query_heads) return;
    auto work = a.work(q);
    if constexpr (Union)
        if (!a.union_is_fallback(int(q - a.begin))) work.splits = a.splits;
    if (a.direct_single && work.size && work.splits <= 1) return;
    if (!work.size) {
        reinterpret_cast<uint4*>(a.out + (q * a.query_heads + h) * 256)[lane] =
            make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    __shared__ float weights[Heads][64];
    sparse_gqa_merge_i4_row(a, q, h, work, weights[warp]);
}

template <int Bytes, auto Kernel>
int prepare_shared_for_context() {
    static_assert(Bytes >= 0 && Bytes <= 99 * 1024);
    if constexpr (Bytes > 0) {
        cudaFuncAttributes attr{};
        CUDA_CHECK(cudaFuncGetAttributes(&attr, Kernel));
        if (attr.maxDynamicSharedSizeBytes < Bytes) {
            CUDA_CHECK(
                cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Bytes));
        }
    }
    return Bytes;
}

template <bool Vector, bool Ragged>
void launch_block_union_volta_i4(SparseGqaKernelArguments<GeometryQ16, Ragged> a, int queries,
                                 cudaStream_t stream) {
    const int groups = (queries + 7) / 8;
    classify_tiles_volta_i4<Ragged><<<groups, 256, 0, stream>>>(a, queries, UnionTile::capacity);
    const auto submit_union = [&]<bool Dense>() {
        constexpr auto kernel = qsa_volta_hmma_union_i4_kernel<Dense, Vector, Ragged>;
        constexpr int bytes   = int(sizeof(VoltaUnionI4Storage));
        const int shared      = prepare_shared_for_context<bytes, kernel>();
        kernel<<<dim3(groups, a.splits, 2), 256, shared, stream>>>(a, queries);
    };
    submit_union.template operator()<true>();
    submit_union.template operator()<false>();
    {
        constexpr auto kernel = qsa_volta_hmma_fallback_i4_kernel<Vector, Ragged>;
        constexpr int bytes   = int(sizeof(VoltaGqaI4Storage<64, 2, 1, 32>));
        const int shared      = prepare_shared_for_context<bytes, kernel>();
        kernel<<<dim3(queries * 2, a.splits), 64, shared, stream>>>(a);
    }
    if (a.numerator)
        sparse_gqa_merge_i4_warp_kernel<4, true><<<queries * 4, 128, 0, stream>>>(a);
}

template <bool Ragged>
void launch_merge_i4_q16(SparseGqaKernelArguments<GeometryQ16, Ragged> a, SparseGqaMerge merge,
                         int queries, cudaStream_t stream) {
    switch (merge) {
    case SparseGqaMerge::None:
    case SparseGqaMerge::DimensionPdl:
        return;
    case SparseGqaMerge::Empty:
        sparse_gqa_merge_i4_kernel<<<1, 1, 0, stream>>>(a);
        return;
    case SparseGqaMerge::Block:
        sparse_gqa_merge_i4_kernel<<<queries * a.query_heads, 128, 0, stream>>>(a);
        return;
    case SparseGqaMerge::Warp4:
        sparse_gqa_merge_i4_warp_kernel<4, false>
            <<<queries * ((a.query_heads + 3) / 4), 128, 0, stream>>>(a);
        return;
    case SparseGqaMerge::Warp8:
        sparse_gqa_merge_i4_warp_kernel<8, false>
            <<<queries * ((a.query_heads + 7) / 8), 256, 0, stream>>>(a);
        return;
    }
}

template <int N, int Warps, bool Vector, bool Prefix, bool Ragged>
void submit_hmma_i4(SparseGqaKernelArguments<GeometryQ16, Ragged> a, int queries,
                    cudaStream_t stream) {
    constexpr int MaxQueries = Prefix ? Warps : 1;
    constexpr int MaxNK      = Prefix ? N : 32;
    constexpr auto kernel    = sparse_gqa_volta_hmma_i4_kernel<N, Warps, Vector, Prefix, Ragged>;
    constexpr int bytes      = int(sizeof(VoltaGqaI4Storage<N, Warps, MaxQueries, MaxNK>));
    const int shared         = prepare_shared_for_context<bytes, kernel>();
    const int groups         = Prefix ? (queries + Warps - 1) / Warps : queries;
    dim3 grid;
    if constexpr (Ragged) {
        grid = a.adjacent_splits ? dim3(groups * a.kv_heads * a.splits)
                                 : dim3(groups * a.kv_heads, a.splits);
    } else {
        grid = dim3(groups * a.kv_heads, a.splits);
    }
    kernel<<<grid, Warps * 32, shared, stream>>>(a, queries);
}

template <class Arguments>
bool try_launch_i4_impl(Arguments arguments, KvCacheStorage storage, HeadCounts heads,
                        ContextBucket bucket, SparseGqaPlan plan, int queries, bool vector_cache,
                        CudaExecutionView execution) {
    if (storage != kInt4Storage || heads != HeadCounts{16, 2} || plan.key_rows < 32) return false;
    constexpr bool Ragged = std::is_same_v<Arguments, RaggedSparseGqaArguments>;
    const auto launch_plan =
        select_sparse_gqa_launch(storage, heads, bucket, plan,
                                 {arguments.tokens, Ragged ? 1 : arguments.batch, queries,
                                  execution.multiprocessor_count(), vector_cache, Ragged});
    SparseGqaKernelArguments<GeometryQ16, Ragged> a{arguments};
    a.splits = launch_plan.splits;
    if constexpr (Ragged) a.adjacent_splits = launch_plan.adjacent_splits;

    const auto dispatch_vec = [&]<bool Vec>() {
        if (launch_plan.kernel == SparseGqaKernel::BlockUnion) {
            launch_block_union_volta_i4<Vec>(a, queries, execution.stream());
        } else if (plan.instance == SparseGqaInstance::FullPrefix) {
            if (plan.key_rows == 32)
                submit_hmma_i4<32, 2, Vec, true>(a, queries, execution.stream());
            else
                submit_hmma_i4<64, 4, Vec, true>(a, queries, execution.stream());
        } else if (plan.key_rows == 32) {
            submit_hmma_i4<32, 1, Vec, false>(a, queries, execution.stream());
        } else {
            submit_hmma_i4<64, 2, Vec, false>(a, queries, execution.stream());
        }
    };
    if (launch_plan.vector_cache)
        dispatch_vec.template operator()<true>();
    else
        dispatch_vec.template operator()<false>();
    launch_merge_i4_q16(a, launch_plan.merge, queries, execution.stream());
    return true;
}

} // namespace

bool try_launch_sparse_gqa_volta_hmma_i4(SparseGqaArguments a, KvCacheStorage storage,
                                         HeadCounts heads, ContextBucket bucket, SparseGqaPlan plan,
                                         int queries, bool vector_cache,
                                         CudaExecutionView execution) {
    return try_launch_i4_impl(a, storage, heads, bucket, plan, queries, vector_cache, execution);
}

bool try_launch_sparse_gqa_volta_hmma_i4(RaggedSparseGqaArguments a, KvCacheStorage storage,
                                         HeadCounts heads, ContextBucket bucket, SparseGqaPlan plan,
                                         int queries, bool vector_cache,
                                         CudaExecutionView execution) {
    return try_launch_i4_impl(a, storage, heads, bucket, plan, queries, vector_cache, execution);
}

} // namespace ninfer::ops::detail::qsa
