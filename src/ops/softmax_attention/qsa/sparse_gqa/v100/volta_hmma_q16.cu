#include "ops/common/cuda/volta_quadpair.cuh"
#include "ops/common/host/launch.h"
#include "ops/softmax_attention/qsa/sparse_gqa/compact.cuh"
#include "ops/softmax_attention/qsa/sparse_gqa/merge.cuh"
#include "ops/softmax_attention/qsa/sparse_gqa/v100/plan.h"

#include <cuda_fp16.h>

namespace ninfer::ops::detail::qsa {
namespace {

constexpr auto kFp8Storage = KvCacheStorage::Fp8E4m3fnGroup128Ue8m0;
using GeometryQ16          = HeadGeometry<16, 2>;
using UnionTile            = SparseGqaUnionTile;

template <bool Vector>
__device__ __forceinline__ uint4 load_u16_bytes(const std::uint8_t* ptr) {
    if constexpr (Vector) {
        return __ldg(reinterpret_cast<const uint4*>(ptr));
    } else {
        unsigned w[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            w[i] = unsigned(ptr[4 * i + 0]) | (unsigned(ptr[4 * i + 1]) << 8) |
                   (unsigned(ptr[4 * i + 2]) << 16) | (unsigned(ptr[4 * i + 3]) << 24);
        }
        return make_uint4(w[0], w[1], w[2], w[3]);
    }
}

// Branchless Volta FP8 E4M3 + UE8M0 -> 16 FP16 values.
// Placing sign at bit 15 and [e:4][m:3] at bits [13:7] yields exact FP16 value (x * 2^-8) for
// EVERY finite E4M3 code (normal, subnormal, and zero). For normal KV scales in [105, 134],
// a single power-of-two __hmul2 by 2^(scale - 119) is bit-exact.
__device__ __forceinline__ void volta_fp8_dequant_16(uint4 raw, std::uint8_t scale, uint4& lo,
                                                     uint4& hi) {
    const unsigned ws[4]{raw.x, raw.y, raw.z, raw.w};
    unsigned h[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned b01 = __byte_perm(ws[i], 0u, 0x4140);
        const unsigned b23 = __byte_perm(ws[i], 0u, 0x4342);
        h[2 * i + 0]       = ((b01 & 0x00800080u) << 8) | ((b01 & 0x007f007fu) << 7);
        h[2 * i + 1]       = ((b23 & 0x00800080u) << 8) | ((b23 & 0x007f007fu) << 7);
    }
    if (scale >= 105 && scale <= 134) {
        const __half s   = __ushort_as_half(static_cast<unsigned short>((int(scale) - 104) << 10));
        const __half2 s2 = __halves2half2(s, s);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const __half2 v = __hmul2(*reinterpret_cast<const __half2*>(&h[i]), s2);
            h[i]            = *reinterpret_cast<const unsigned*>(&v);
        }
    } else {
        const __half s256 = __ushort_as_half(0x5c00u);
        const __half2 m0  = __halves2half2(s256, s256);
        const int primary = min(142, max(113, int(scale)));
        const __half f1   = __ushort_as_half(static_cast<unsigned short>((primary - 112) << 10));
        const __half2 m1  = __halves2half2(f1, f1);
        const bool extra  = int(scale) != primary;
        const int res     = min(15, max(-24, int(scale) - primary));
        const __half f2   = __float2half_rn(__uint_as_float(unsigned(res + 127) << 23));
        const __half2 m2  = __halves2half2(f2, f2);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            __half2 v = __hmul2(*reinterpret_cast<const __half2*>(&h[i]), m0);
            v         = __hmul2(v, m1);
            if (extra) v = __hmul2(v, m2);
            h[i] = *reinterpret_cast<const unsigned*>(&v);
        }
    }
    lo = make_uint4(h[0], h[1], h[2], h[3]);
    hi = make_uint4(h[4], h[5], h[6], h[7]);
}

template <int N, int Warps, bool Vector, bool Ragged, class Present>
__device__ __forceinline__ void load_k_fp8_direct(
    const SparseGqaKernelArguments<GeometryQ16, Ragged>& a, const std::int64_t* addr_k,
    const std::int64_t* addr_ks, std::uint16_t* k_smem, int start, int end, Present present) {
    for (int idx = threadIdx.x; idx < N * 16; idx += Warps * 32) {
        const int row = idx >> 4;
        const int d   = (idx & 15) * 16;
        auto* dst0    = k_smem + row * 256 + common::swizzle_xor_64(row, d);
        auto* dst1    = k_smem + row * 256 + common::swizzle_xor_64(row, d + 8);
        if (start + row < end && present(row)) {
            const int blk      = row >> 2;
            const int off      = row & 3;
            const auto* src    = a.key.data + addr_k[blk] + off * a.key.row + d;
            const auto scale   = a.key_scale.data[addr_ks[blk] + off * a.key_scale.row + (d >> 7)];
            const uint4 raw    = load_u16_bytes<Vector>(src);
            uint4 lo, hi;
            volta_fp8_dequant_16(raw, scale, lo, hi);
            common::store_vec(dst0, lo);
            common::store_vec(dst1, hi);
        } else {
            common::store_vec(dst0, make_uint4(0u, 0u, 0u, 0u));
            common::store_vec(dst1, make_uint4(0u, 0u, 0u, 0u));
        }
    }
}

template <int N, int Warps, bool Vector, bool Ragged, class Present>
__device__ __forceinline__ void load_vt_fp8_direct(
    const SparseGqaKernelArguments<GeometryQ16, Ragged>& a, const std::int64_t* addr_v,
    const std::int64_t* addr_vs, std::uint16_t* vt_smem, int start, int end, Present present) {
    constexpr int VTStride  = N + 8;
    constexpr int ChunkMask = (N / 8) - 1;
    for (int idx = threadIdx.x; idx < (N / 2) * 16; idx += Warps * 32) {
        const int r_pair = idx >> 4;
        const int row0   = r_pair * 2;
        const int row1   = row0 + 1;
        const int d      = (idx & 15) * 16;
        const int blk    = row0 >> 2;
        const int off0   = row0 & 3;
        const int off1   = row1 & 3;
        const int sg     = d >> 7;
        uint4 lo0{}, hi0{}, lo1{}, hi1{};
        if (start + row0 < end && present(row0)) {
            const auto* src0 = a.value.data + addr_v[blk] + off0 * a.value.row + d;
            const auto s0    = a.value_scale.data[addr_vs[blk] + off0 * a.value_scale.row + sg];
            volta_fp8_dequant_16(load_u16_bytes<Vector>(src0), s0, lo0, hi0);
        }
        if (start + row1 < end && present(row1)) {
            const auto* src1 = a.value.data + addr_v[blk] + off1 * a.value.row + d;
            const auto s1    = a.value_scale.data[addr_vs[blk] + off1 * a.value_scale.row + sg];
            volta_fp8_dequant_16(load_u16_bytes<Vector>(src1), s1, lo1, hi1);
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
}

template <bool Ragged>
__device__ __forceinline__ void store_hmma_direct(
    const SparseGqaKernelArguments<GeometryQ16, Ragged>& a, std::int64_t q, int first_head,
    const float (&acc)[8][8], const float (&inv)[2], int m0, int m1, int qp, int lane) {
    const int h0 = first_head + m0;
    const int h1 = first_head + m1;
    const int c0 = qp * 8 + (lane & 2);
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        const int d0 = dt * 32 + c0;
        const int d4 = d0 + 4;
        sparse_gqa_store(a, q, h0, d0, acc[dt][0] * inv[0], acc[dt][1] * inv[0]);
        sparse_gqa_store(a, q, h0, d4, acc[dt][4] * inv[0], acc[dt][5] * inv[0]);
        sparse_gqa_store(a, q, h1, d0, acc[dt][2] * inv[1], acc[dt][3] * inv[1]);
        sparse_gqa_store(a, q, h1, d4, acc[dt][6] * inv[1], acc[dt][7] * inv[1]);
    }
}

template <bool Ragged>
__device__ __forceinline__ void store_hmma_partial(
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
struct VoltaGqaStorage {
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
};

template <int N, int Warps, bool Vector, bool Prefix, int MaxQueries, int MaxNK, bool Ragged>
__device__ __forceinline__ void sparse_gqa_volta_hmma_body(
    const SparseGqaKernelArguments<GeometryQ16, Ragged>& a,
    VoltaGqaStorage<N, Warps, MaxQueries, MaxNK>& s, std::int64_t first, int head, int split,
    int packed = Prefix ? Warps : 1) {
    constexpr int Queries     = Prefix ? Warps : 1;
    constexpr int ActiveWarps = Prefix ? Warps : (N / 32);
    constexpr int NK          = Prefix ? N : 32;
    constexpr int KeyTiles32  = NK / 32;
    constexpr int VTStride    = N + 8;
    constexpr int ChunkMask   = (N / 8) - 1;
    static_assert(N == 32 || N == 64);
    static_assert(ActiveWarps <= Warps);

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

    sparse_gqa_prepare_query<kFp8Storage, Warps, Queries, 8, 8>(a, first, last, head, s.q);

    constexpr float scale = common::kLog2E / 16;
    float acc[8][8]{};
    OnlineSoftmaxRow state[2];

    const int q_row  = (Prefix ? warp : 0) * 8 + r;
    const int k_base = Prefix ? 0 : warp * 32;
    const auto always_present = [](int) { return true; };

    for (int k0 = start; k0 < end; k0 += N) {
        if (threadIdx.x < N / 4 && k0 + 4 * int(threadIdx.x) < end) {
            const int i       = threadIdx.x;
            const int ordinal = k0 / 4 + i;
            const int id      = ordinal == work.count        ? work.complete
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

        load_k_fp8_direct<N, Warps, Vector>(a, s.addr_k, s.addr_ks, s.k, k0, end, always_present);
        sparse_gqa_sync<Warps>();

        float alpha[2]{1.0f, 1.0f};
        if (warp < ActiveWarps) {
            float score[KeyTiles32][8]{};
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

            float maximum[2]{-CUDART_INF_F, -CUDART_INF_F};
#pragma unroll
            for (int kt = 0; kt < KeyTiles32; ++kt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int local_k = kt * 32 + qp * 8 + ((i & 1) | (lane & 2) | ((i >> 2) << 2));
                    if (k0 + k_base + local_k > position) score[kt][i] = -CUDART_INF_F;
                    const int hi = (i >> 1) & 1;
                    maximum[hi]  = fmaxf(maximum[hi], score[kt][i]);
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
                    const int hi      = (i >> 1) & 1;
                    const int local_k = kt * 32 + qp * 8 + ((i & 1) | (lane & 2) | ((i >> 2) << 2));
                    const float p     = state[hi].probability(score[kt][i], scale);
                    tile_sum[hi] += p;
                    s.p[warp][hi ? m1 : m0][local_k] = __float2half_rn(p);
                }
            }
            state[0].accumulate(alpha[0], tile_sum[0]);
            state[1].accumulate(alpha[1], tile_sum[1]);
        }
        sparse_gqa_sync<Warps>();

        load_vt_fp8_direct<N, Warps, Vector>(a, s.addr_v, s.addr_vs, s.vt, k0, end, always_present);
        sparse_gqa_sync<Warps>();

        if (warp < ActiveWarps) {
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[dt][i] *= alpha[(i >> 1) & 1];
            }
            for (int k8 = 0; k8 < NK; k8 += 8) {
                const uint4 pv    = *reinterpret_cast<const uint4*>(&s.p[warp][r][k8]);
                const int k_chunk = (k_base + k8) >> 3;
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    const int col_d = dt * 32 + qp * 8 + r;
                    const int pk    = ((k_chunk ^ ((col_d >> 4) & ChunkMask)) << 3);
                    const uint4 vv  = *reinterpret_cast<const uint4*>(&s.vt[col_d * VTStride + pk]);
                    volta_qpn_mma(acc[dt], pv.x, pv.y, vv.x, vv.y);
                    volta_qpn_mma(acc[dt], pv.z, pv.w, vv.z, vv.w);
                }
            }
        }
    }

    float maximum[2]{state[0].maximum * scale, state[1].maximum * scale};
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
                weights[w] = softmax_log2_state_weight(s.stat_max[w * 8 + h], s.stat_sum[w * 8 + h],
                                                       m_comb);
                s_comb += weights[w] * s.stat_sum[w * 8 + h];
            }
            float vals[8]{};
#pragma unroll
            for (int w = 0; w < ActiveWarps; ++w) {
                const float4 lo = common::load_vec<float4>(s.partial + (w * 8 + h) * 256 + lane * 8);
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
            if (direct) {
                if (live) {
                    const float inv = __frcp_rn(s_comb);
#pragma unroll
                    for (int j = 0; j < 8; ++j) vals[j] *= inv;
                    sparse_gqa_store_vector(a, q, first_head + h, vals);
                } else {
                    common::store_vec(a.out + (q * a.query_heads + first_head + h) * 256 + lane * 8,
                                      make_uint4(0u, 0u, 0u, 0u));
                }
            } else {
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

    if (warp >= ActiveWarps || q >= total || q >= first + packed) return;
    if (direct) {
        if (live) {
            const float inv[2]{__frcp_rn(sum[0]), __frcp_rn(sum[1])};
            store_hmma_direct(a, q, first_head, acc, inv, m0, m1, qp, lane);
        } else {
            for (int i = lane; i < 8 * 128; i += 32) {
                *reinterpret_cast<unsigned*>(a.out + (q * a.query_heads + first_head + i / 128) * 256 +
                                             (i % 128) * 2) = 0;
            }
        }
        return;
    }
    store_hmma_partial(a, q, split, first_head, acc, maximum, sum, m0, m1, qp, lane);
}

template <int N, int Warps, bool Vector, bool Prefix, bool Ragged>
__launch_bounds__(Warps * 32, 1) __global__ void sparse_gqa_volta_hmma_kernel(
    const __grid_constant__ SparseGqaKernelArguments<GeometryQ16, Ragged> a, int slab_queries) {
    constexpr int MaxQueries = Prefix ? Warps : 1;
    constexpr int MaxNK      = Prefix ? N : 32;
    extern __shared__ __align__(16) unsigned char smem[];
    auto& s = *reinterpret_cast<VoltaGqaStorage<N, Warps, MaxQueries, MaxNK>*>(smem);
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
            sparse_gqa_volta_hmma_body<N, Warps, Vector, true>(a, s, first, head, blockIdx.y,
                                                               packed);
        } else {
            const auto total = std::int64_t(a.tokens) * a.batch;
            for (int i = 0; i < packed && first + i < total; ++i) {
                sparse_gqa_volta_hmma_body<N, Warps, Vector, false>(a, s, first + i, head,
                                                                    blockIdx.y);
                sparse_gqa_sync<Warps>();
            }
        }
    } else {
        sparse_gqa_volta_hmma_body<N, Warps, Vector, false>(
            a, s, first, head, sparse_gqa_split(a, blockIdx.x, blockIdx.y));
    }
}

// ---------- Volta Native HMMA.884 4-Query Quad BlockUnion (3 CTAs/SM, 0% fallback, Gray-code sort) ----------

__device__ __forceinline__ void volta_qpn_mma_rr(float (&d)[8], unsigned a0, unsigned a1,
                                                 unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
                   "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// Branchless FP8 E4M3 quad -> 2x FP16 pairs scaled by 2^-8 (4 ALU insts/half2, zero IMAD.SHL).
__device__ __forceinline__ void fp8_u32_to_half2_u32(unsigned word, unsigned& h0, unsigned& h1) {
    const unsigned b01 = __byte_perm(word, 0u, 0x1404);
    const unsigned b23 = __byte_perm(word, 0u, 0x3424);
    h0                 = (b01 & 0x80008000u) | ((b01 & 0x7f007f00u) >> 1);
    h1                 = (b23 & 0x80008000u) | ((b23 & 0x7f007f00u) >> 1);
}

__device__ __forceinline__ bool quad_is_normal_f32(float x) {
    const unsigned exp = __float_as_uint(x) & 0x7f800000u;
    return exp != 0u && exp != 0x7f800000u;
}

__device__ __forceinline__ int fast_ilogb_plus1(float v) {
    if (v < 1.17549435e-38f) {
        v *= 16777216.0f;
        return int((__float_as_uint(v) >> 23) & 0xffu) - 150;
    }
    return int((__float_as_uint(v) >> 23) & 0xffu) - 126;
}

__device__ __forceinline__ void split_pow2_2(int shift, float& m0, float& m1) {
    const int s0 = max(-120, min(120, shift));
    const int s1 = max(-120, min(120, shift - s0));
    m0           = __uint_as_float(unsigned(s0 + 127) << 23);
    m1           = __uint_as_float(unsigned(s1 + 127) << 23);
}

__device__ __forceinline__ void split_pow2_3(int shift, float& m0, float& m1, float& m2) {
    const int s0 = max(-120, min(120, shift));
    const int r1 = shift - s0;
    const int s1 = max(-120, min(120, r1));
    const int s2 = max(-120, min(120, r1 - s1));
    m0           = __uint_as_float(unsigned(s0 + 127) << 23);
    m1           = __uint_as_float(unsigned(s1 + 127) << 23);
    m2           = __uint_as_float(unsigned(s2 + 127) << 23);
}

__device__ __forceinline__ int fast_ilogb_plus1_f64(double v) {
    const unsigned long long bits = static_cast<unsigned long long>(__double_as_longlong(v));
    return int((bits >> 52) & 0x7ffULL) - 1022;
}

__device__ __forceinline__ double shfl_xor_f64(double v, int lane_mask) {
    const int lo = __shfl_xor_sync(0xffffffffu, __double2loint(v), lane_mask);
    const int hi = __shfl_xor_sync(0xffffffffu, __double2hiint(v), lane_mask);
    return __hiloint2double(hi, lo);
}

__device__ __forceinline__ double ldexp_pow2_f64(double x, int exp) {
    const int e = max(-1022, min(1023, exp));
    return x * __longlong_as_double(static_cast<std::int64_t>(e + 1023) << 52);
}

__device__ __forceinline__ double decode_e4m3_f64_scaled256(std::uint8_t b) {
    if ((b & 0x7fu) == 0x7fu) return CUDART_NAN;
    const unsigned short h =
        static_cast<unsigned short>(((unsigned(b) & 0x80u) << 8) | ((unsigned(b) & 0x7fu) << 7));
    return double(__half2float(__ushort_as_half(h)));
}

__device__ __forceinline__ void normalized_hadamard_d256_f64_inplace(double (&values)[8],
                                                                     int lane) {
#pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
#pragma unroll
        for (int col = 0; col < 8; ++col) {
            const double val  = values[col];
            const double peer = shfl_xor_f64(val, stride);
            values[col]       = (lane & stride) == 0 ? (val + peer) : (peer - val);
        }
    }
#pragma unroll
    for (int span = 1; span < 8; span <<= 1) {
#pragma unroll
        for (int base = 0; base < 8; base += 2 * span) {
#pragma unroll
            for (int offset = 0; offset < span; ++offset) {
                const double low         = values[base + offset];
                const double high        = values[base + offset + span];
                values[base + offset]    = low + high;
                values[base + offset + span] = low - high;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) values[i] *= 0.0625;
}

__device__ __forceinline__ __half encode_vs_h16(std::uint8_t code, bool ok, int u_tile) {
    if (!ok) return __ushort_as_half(0u);
    if (code == 255u) return __float2half_rn(CUDART_NAN_F);
    // Applied to V (not P) so V_fp8*2^-8 * 2^(code - 134 + u_tile) stays in [2^-16, 57344]
    // (exact for all 3-bit FP8 codes across spread+du <= 14) while P keeps full 10-bit [2^-29, 1].
    const int e = int(code) - 134 + u_tile;
    if (e > 15) return __ushort_as_half(0x7c00u);
    if (e < -24) return __ushort_as_half(0u);
    if (e >= -14) return __ushort_as_half(static_cast<unsigned short>((e + 15) << 10));
    return __ushort_as_half(static_cast<unsigned short>(1u << (e + 24)));
}

__device__ __forceinline__ void split_exp2_3(float total, float& m0, float& m1, float& m2) {
    if (isnan(total)) {
        m0 = CUDART_NAN_F;
        m1 = 1.0f;
        m2 = 1.0f;
    } else if (total <= -360.0f) {
        m0 = 0.0f;
        m1 = 1.0f;
        m2 = 1.0f;
    } else if (total >= -120.0f && total <= 120.0f) {
        m0 = common::exp2_approx(total);
        m1 = 1.0f;
        m2 = 1.0f;
    } else {
        const float t_int = rintf(total);
        const float t_rem = total - t_int;
        float p0, p1, p2;
        split_pow2_3(int(t_int), p0, p1, p2);
        m0 = common::exp2_approx(t_rem) * p0;
        m1 = p1;
        m2 = p2;
    }
}

// Branchless FP8 E4M3 quad -> 2x FP16 pairs scaled by 2^-8, preserving FP8 NaN (0x7f/0xff) as FP16 NaN.
__device__ __forceinline__ void fp8_u32_to_half2_u32_nan(unsigned word, unsigned& h0, unsigned& h1) {
    fp8_u32_to_half2_u32(word, h0, h1);
    const unsigned n0 = (((h0 & 0x00007fffu) == 0x00003f80u) ? 0x00007e00u : 0u) |
                        (((h0 & 0x7fff0000u) == 0x3f800000u) ? 0x7e000000u : 0u);
    const unsigned n1 = (((h1 & 0x00007fffu) == 0x00003f80u) ? 0x00007e00u : 0u) |
                        (((h1 & 0x7fff0000u) == 0x3f800000u) ? 0x7e000000u : 0u);
    h0 |= n0;
    h1 |= n1;
}

__device__ __forceinline__ void add_pv_fp32_block_fast(float (&ob)[8], float s0, float s1,
                                                       const std::uint8_t* vk, int d0) {
    const unsigned b01   = *reinterpret_cast<const unsigned short*>(vk + d0);
    const unsigned b45   = *reinterpret_cast<const unsigned short*>(vk + d0 + 4);
    const unsigned b01_4 = __byte_perm(b01, b45, 0x5410);
    unsigned h01, h45;
    fp8_u32_to_half2_u32_nan(b01_4, h01, h45);
    const float2 v01 = __half22float2(*reinterpret_cast<const half2*>(&h01));
    const float2 v45 = __half22float2(*reinterpret_cast<const half2*>(&h45));
    ob[0]            = fmaf(v01.x, s0, ob[0]);
    ob[1]            = fmaf(v01.y, s0, ob[1]);
    ob[4]            = fmaf(v45.x, s0, ob[4]);
    ob[5]            = fmaf(v45.y, s0, ob[5]);
    ob[2]            = fmaf(v01.x, s1, ob[2]);
    ob[3]            = fmaf(v01.y, s1, ob[3]);
    ob[6]            = fmaf(v45.x, s1, ob[6]);
    ob[7]            = fmaf(v45.y, s1, ob[7]);
}

__device__ __forceinline__ void add_pv_fp32_block_split(float (&ob)[8], float pk0, float a0,
                                                        float a1, float a2, float pk1, float b0,
                                                        float b1, float b2,
                                                        const std::uint8_t* vk, int d0) {
    const unsigned b01   = *reinterpret_cast<const unsigned short*>(vk + d0);
    const unsigned b45   = *reinterpret_cast<const unsigned short*>(vk + d0 + 4);
    const unsigned b01_4 = __byte_perm(b01, b45, 0x5410);
    unsigned h01, h45;
    fp8_u32_to_half2_u32_nan(b01_4, h01, h45);
    const float2 v01 = __half22float2(*reinterpret_cast<const half2*>(&h01));
    const float2 v45 = __half22float2(*reinterpret_cast<const half2*>(&h45));
    ob[0] += (((pk0 * (v01.x * a0)) * a1) * a2);
    ob[1] += (((pk0 * (v01.y * a0)) * a1) * a2);
    ob[4] += (((pk0 * (v45.x * a0)) * a1) * a2);
    ob[5] += (((pk0 * (v45.y * a0)) * a1) * a2);
    ob[2] += (((pk1 * (v01.x * b0)) * b1) * b2);
    ob[3] += (((pk1 * (v01.y * b0)) * b1) * b2);
    ob[6] += (((pk1 * (v45.x * b0)) * b1) * b2);
    ob[7] += (((pk1 * (v45.y * b0)) * b1) * b2);
}

// One CTA (128 threads = 4 warps) per 4-query sub-tile:
// - 4 queries x 513 blocks = 2052 max <= UnionTile::sub_capacity (2052) -> 0% overflow fallback.
// - Gray-code 15-bucket counting sort groups identical 4-bit membership masks consecutively so
//   inactive warps skip QK+softmax+PV completely in qsa_volta_hmma_quad_kernel.
template <bool Ragged>
__launch_bounds__(128, 2) __global__ void classify_tiles_quad_volta(
    const __grid_constant__ SparseGqaKernelArguments<GeometryQ16, Ragged> a, int queries) {
    const int tid          = int(threadIdx.x);
    const int m            = tid >> 5; // 0..3
    const int lane         = tid & 31;
    const int group        = int(blockIdx.x) >> 1;
    const int half         = int(blockIdx.x) & 1;
    const int group_offset = a.union_start(group);
    const int group_n =
        min(UnionTile::queries,
            a.union_rows() ? a.tokens - group_offset % a.tokens : queries - group_offset);
    const int sub_offset = group_offset + half * 4;
    const int sub_n      = max(0, min(4, group_n - half * 4));
    auto& tile           = a.union_tiles[group];

    if (half == 0 && tid == 0) tile.count = UnionTile::sub4;
    if (sub_n == 0) {
        if (tid == 0) {
            tile.sub_count[half] = 0;
            tile.sub_live[half]  = 0u;
        }
        return;
    }

    const auto first = a.begin + sub_offset;
    if (!a.same_segment(first, first + sub_n)) {
        if (tid == 0) {
            tile.sub_count[half] = UnionTile::fallback;
            tile.sub_live[half]  = 0u;
        }
        return;
    }

    const auto q    = first + m;
    const auto work = m < sub_n ? a.work(q) : SparseGqaWork{};

    constexpr int slots = 4096;
    __shared__ int ids[slots];
    __shared__ unsigned masks[slots];
    __shared__ int cls[16];
    __shared__ unsigned s_active;

    if (tid == 0) s_active = 0u;
    __syncthreads();
    if (lane == 0 && work.size > 0) atomicOr(&s_active, 1u << m);
    __syncthreads();

    const unsigned active = s_active;
    if (!active) {
        if (tid == 0) {
            tile.sub_count[half] = 0;
            tile.sub_live[half]  = 0u;
        }
        return;
    }
    if (__syncthreads_and(work.count == work.complete && work.size <= 2048)) {
        if (tid == 0) {
            tile.sub_count[half] = UnionTile::dense;
            tile.sub_live[half]  = active;
        }
        return;
    }

    for (int i = tid; i < slots; i += 128) {
        ids[i]   = -1;
        masks[i] = 0u;
    }
    if (tid < 16) cls[tid] = 0;
    __syncthreads();

    const int tail = work.size % 4;
    for (int base = 0; base < 513; base += 32) {
        const int i = base + lane;
        if (i < work.count || (i == work.count && tail)) {
            const int id = i == work.count               ? work.complete
                           : work.count == work.complete ? i
                                                         : a.ids[q * 512 + i];
            const unsigned mask =
                (0x01010101u << m) & (i == work.count ? ~0u >> ((4 - tail) * 8) : ~0u);
            // Page-preserving hash: keeps the 4 blocks of each 16-key KV page in 4 consecutive
            // hash slots so blocks from the same page stay adjacent within each Gray class / tile.
            unsigned slot = (((unsigned(id >> 2) * 2654435761u) >> 20) & ~3u) | (unsigned(id) & 3u);
            for (;;) {
                const int prior = atomicCAS(&ids[slot], -1, id);
                if (prior == -1 || prior == id) {
                    atomicOr(&masks[slot], mask);
                    break;
                }
                slot = (slot + 1u) & (slots - 1u);
            }
        }
    }
    __syncthreads();

    // Pass 1: count blocks per 4-bit membership class (1..15).
    for (int i = tid; i < slots; i += 128) {
        const int id        = ids[i];
        const unsigned m4w  = id >= 0 ? masks[i] : 0u;
        const int c         = id >= 0 ? int((m4w | (m4w >> 8) | (m4w >> 16) | (m4w >> 24)) & 0xfu) : 0;
        const unsigned same = __match_any_sync(0xffffffffu, c);
        if (c > 0 && (same & ((1u << lane) - 1u)) == 0u) atomicAdd(&cls[c], __popc(same));
    }
    __syncthreads();

    // Gray-code exclusive prefix sum across the 15 non-empty 4-bit classes.
    if (tid == 0) {
        constexpr unsigned long long kGrayMasks = 0x89BAEFDC4576231ULL;
        int start                               = 0;
#pragma unroll 1
        for (int g = 0; g < 15; ++g) {
            const int c   = int((kGrayMasks >> (4 * g)) & 15ULL);
            const int cnt = cls[c];
            cls[c]        = start;
            start += cnt;
        }
        tile.sub_count[half] = start;
        tile.sub_live[half]  = active;
    }
    __syncthreads();

    // Pass 2: scatter into Gray-ordered sub-tile block list.
    auto* out_blocks = tile.blocks + half * UnionTile::sub_capacity;
    for (int i = tid; i < slots; i += 128) {
        const int id          = ids[i];
        const unsigned m4w    = id >= 0 ? masks[i] : 0u;
        const int c           = id >= 0 ? int((m4w | (m4w >> 8) | (m4w >> 16) | (m4w >> 24)) & 0xfu) : 0;
        const unsigned same   = __match_any_sync(0xffffffffu, c);
        const int leader      = int(__ffs(same) - 1);
        int base              = 0;
        if (c > 0 && lane == leader) base = atomicAdd(&cls[c], __popc(same));
        base = __shfl_sync(0xffffffffu, base, leader);
        if (c > 0) {
            const int dst   = base + __popc(same & ((1u << lane) - 1u));
            out_blocks[dst] = {id, m4w};
        }
    }
}

struct VoltaQuadStorage {
    static constexpr int N     = 16;
    static constexpr int Warps = 4;
    static constexpr int KvLd  = 272; // 256 FP8 bytes + 16B pad (bank-conflict-free)
    alignas(16) std::uint16_t q[Warps * 8 * 256];      // 16,384 B
    alignas(16) std::uint8_t bufK[N * KvLd];           //  4,352 B
    alignas(16) std::uint8_t bufV[N * KvLd];           //  4,352 B
    alignas(16) unsigned sp16[Warps * 8 * 8];          //  1,024 B (Band 0: p * 2^(15+boost))
    alignas(16) float sp32[Warps * 8 * 16];            //  2,048 B (Band 2 / full FP32 P)
    alignas(16) float ks[N][2];                        //    128 B
    alignas(16) __half vs_h16[2][2][N];                //    128 B ([buf][group][key] pre-scaled FP16)
    alignas(16) std::uint8_t vs_raw[2][2][N];          //     64 B ([buf][group][key] raw UE8M0)
    alignas(16) std::uint8_t ks_code[N][2];            //     32 B (raw UE8M0 for code >= 247 path)
    alignas(16) int u_tile[2][2];                      //     16 B ([buf][group] tile exponent)
    alignas(16) std::uint8_t vs_spread[2][2];          //      4 B (max_vs - min_vs, or 255 on NaN)
    alignas(16) unsigned ks_high;                      //      4 B (1 if any K scale code >= 220)
    alignas(16) std::int16_t q_inv_exp[Warps * 8];     //     64 B (per-head Q power-of-2 inverse shift)
    alignas(16) float q_unscale[Warps * 8];            //    128 B (per-head exact 2^q_inv_exp for FP32 fast QK)
    alignas(16) unsigned q_fp64;                       //      4 B (1 if any Q head needs FP64 QK combine/dot)
    alignas(16) unsigned q_wide_mask;                  //      4 B (bit row = 1 if row needs FP64 Hadamard+QK)
    alignas(16) std::int64_t addr_k[N / 4];            //     32 B
    alignas(16) std::int64_t addr_v[N / 4];            //     32 B
    alignas(16) std::int64_t addr_ks[N / 4];           //     32 B
    alignas(16) std::int64_t addr_vs[N / 4];           //     32 B
    alignas(16) unsigned tile_mask[N / 4];             //     16 B
    alignas(16) unsigned valid_mask[Warps];            //     16 B
    alignas(16) int pos[Warps];                        //     16 B
    alignas(16) unsigned row_present;                  //      4 B
};

template <bool Ragged>
__device__ __forceinline__ void store_quad_direct(
    const SparseGqaKernelArguments<GeometryQ16, Ragged>& a, std::int64_t q, int first_head,
    const float (&acc)[8][8], bool first_active, int unscale_exp, const float (&sum)[2], int m0,
    int m1, int qp, int k_half, int lane, float* ep_warp) {
    const int hi = (lane >> 4) & 1;
    const int c0 = qp * 64 + (lane & 2);
    const int r0 = m0 & 3;
    const int r1 = m1 & 3;

    float s0 = 0.0f, s1 = 0.0f;
    float f0 = 0.0f, f1 = 0.0f, um1 = 1.0f;
    bool fast_ok = true;
    if (!first_active) {
        const float inv0 = sum[0] == 0.0f ? 0.0f : __frcp_rn(sum[0]);
        const float inv1 = sum[1] == 0.0f ? 0.0f : __frcp_rn(sum[1]);
        fast_ok          = (unscale_exp >= -110 && unscale_exp <= 110);
        if (fast_ok) {
            const float unscale = __uint_as_float(unsigned(unscale_exp + 127) << 23);
            s0                  = unscale * inv0;
            s1                  = unscale * inv1;
            fast_ok             = (sum[0] <= 0.0f || quad_is_normal_f32(s0)) &&
                                  (sum[1] <= 0.0f || quad_is_normal_f32(s1));
        }
        if (!fast_ok) {
            const int s0_exp = unscale_exp / 2;
            const int s1_exp = unscale_exp - s0_exp;
            const float um0  = __uint_as_float(unsigned(s0_exp + 127) << 23);
            um1              = __uint_as_float(unsigned(s1_exp + 127) << 23);
            f0               = inv0 * um0;
            f1               = inv1 * um0;
        }
    }

    // 2-pass coalesced SMEM epilogue reusing dead s.q (4 heads x 256 floats = 4 KiB/warp):
    // Pass 0 (hi==0 -> heads 0..3), Pass 1 (hi==1 -> heads 4..7); each pass issues 4 coalesced
    // 128B LDG.128 gate loads and 4 coalesced 128B STG.128 BF16 output stores.
#pragma unroll
    for (int hg = 0; hg < 2; ++hg) {
        if (hi == hg) {
            if (first_active) {
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    const int d0 = c0 + (b ^ k_half) * 8;
                    const int d4 = d0 + 4;
                    common::store_vec(ep_warp + r0 * 256 + d0, make_float2(0.0f, 0.0f));
                    common::store_vec(ep_warp + r0 * 256 + d4, make_float2(0.0f, 0.0f));
                    common::store_vec(ep_warp + r1 * 256 + d0, make_float2(0.0f, 0.0f));
                    common::store_vec(ep_warp + r1 * 256 + d4, make_float2(0.0f, 0.0f));
                }
            } else if (__builtin_expect(fast_ok, true)) {
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    const int d0 = c0 + (b ^ k_half) * 8;
                    const int d4 = d0 + 4;
                    common::store_vec(ep_warp + r0 * 256 + d0,
                                      make_float2(acc[b][0] * s0, acc[b][1] * s0));
                    common::store_vec(ep_warp + r0 * 256 + d4,
                                      make_float2(acc[b][4] * s0, acc[b][5] * s0));
                    common::store_vec(ep_warp + r1 * 256 + d0,
                                      make_float2(acc[b][2] * s1, acc[b][3] * s1));
                    common::store_vec(ep_warp + r1 * 256 + d4,
                                      make_float2(acc[b][6] * s1, acc[b][7] * s1));
                }
            } else {
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    const int d0 = c0 + (b ^ k_half) * 8;
                    const int d4 = d0 + 4;
                    common::store_vec(ep_warp + r0 * 256 + d0,
                                      make_float2((acc[b][0] * f0) * um1, (acc[b][1] * f0) * um1));
                    common::store_vec(ep_warp + r0 * 256 + d4,
                                      make_float2((acc[b][4] * f0) * um1, (acc[b][5] * f0) * um1));
                    common::store_vec(ep_warp + r1 * 256 + d0,
                                      make_float2((acc[b][2] * f1) * um1, (acc[b][3] * f1) * um1));
                    common::store_vec(ep_warp + r1 * 256 + d4,
                                      make_float2((acc[b][6] * f1) * um1, (acc[b][7] * f1) * um1));
                }
            }
        }
        __syncwarp();
        sparse_gqa_compact_store_vector<false, 4>(a, q, first_head + hg * 4, ep_warp);
        __syncwarp();
    }
}

template <bool Ragged>
__device__ __forceinline__ void store_quad_partial(
    const SparseGqaKernelArguments<GeometryQ16, Ragged>& a, std::int64_t q, int split,
    int first_head, const float (&acc)[8][8], bool first_active, int unscale_exp,
    const float (&maximum)[2], const float (&sum)[2], int m0, int m1, int qp, int k_half,
    int lane, float* ep_warp) {
    const int hi  = (lane >> 4) & 1;
    const int c0  = qp * 64 + (lane & 2);
    const int r0  = m0 & 3;
    const int r1  = m1 & 3;
    if (qp == 0 && (lane & 2) == 0) {
        const auto pr0 = a.partial_row(q, split, first_head + m0);
        const auto pr1 = a.partial_row(q, split, first_head + m1);
        a.maximum[pr0] = maximum[0];
        a.sum[pr0]     = sum[0];
        a.maximum[pr1] = maximum[1];
        a.sum[pr1]     = sum[1];
    }
    const bool fast_ok = !first_active && (unscale_exp >= -120 && unscale_exp <= 120);
    const float unscale =
        fast_ok ? __uint_as_float(unsigned(unscale_exp + 127) << 23) : 1.0f;
    float um0 = 1.0f, um1 = 1.0f;
    if (!first_active && !fast_ok) split_pow2_2(unscale_exp, um0, um1);

#pragma unroll
    for (int hg = 0; hg < 2; ++hg) {
        if (hi == hg) {
            if (first_active) {
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    const int d0 = c0 + (b ^ k_half) * 8;
                    const int d4 = d0 + 4;
                    common::store_vec(ep_warp + r0 * 256 + d0, make_float2(0.0f, 0.0f));
                    common::store_vec(ep_warp + r0 * 256 + d4, make_float2(0.0f, 0.0f));
                    common::store_vec(ep_warp + r1 * 256 + d0, make_float2(0.0f, 0.0f));
                    common::store_vec(ep_warp + r1 * 256 + d4, make_float2(0.0f, 0.0f));
                }
            } else if (__builtin_expect(fast_ok, true)) {
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    const int d0 = c0 + (b ^ k_half) * 8;
                    const int d4 = d0 + 4;
                    common::store_vec(ep_warp + r0 * 256 + d0,
                                      make_float2(acc[b][0] * unscale, acc[b][1] * unscale));
                    common::store_vec(ep_warp + r0 * 256 + d4,
                                      make_float2(acc[b][4] * unscale, acc[b][5] * unscale));
                    common::store_vec(ep_warp + r1 * 256 + d0,
                                      make_float2(acc[b][2] * unscale, acc[b][3] * unscale));
                    common::store_vec(ep_warp + r1 * 256 + d4,
                                      make_float2(acc[b][6] * unscale, acc[b][7] * unscale));
                }
            } else {
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    const int d0 = c0 + (b ^ k_half) * 8;
                    const int d4 = d0 + 4;
                    common::store_vec(ep_warp + r0 * 256 + d0,
                                      make_float2((acc[b][0] * um0) * um1, (acc[b][1] * um0) * um1));
                    common::store_vec(ep_warp + r0 * 256 + d4,
                                      make_float2((acc[b][4] * um0) * um1, (acc[b][5] * um0) * um1));
                    common::store_vec(ep_warp + r1 * 256 + d0,
                                      make_float2((acc[b][2] * um0) * um1, (acc[b][3] * um0) * um1));
                    common::store_vec(ep_warp + r1 * 256 + d4,
                                      make_float2((acc[b][6] * um0) * um1, (acc[b][7] * um0) * um1));
                }
            }
        }
        __syncwarp();
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const auto prow = a.partial_row(q, split, first_head + hg * 4 + h);
            const float4 v0 = common::load_vec<float4>(ep_warp + h * 256 + lane * 8);
            const float4 v1 = common::load_vec<float4>(ep_warp + h * 256 + lane * 8 + 4);
            common::store_vec(a.numerator + prow * 256 + lane * 8, v0);
            common::store_vec(a.numerator + prow * 256 + lane * 8 + 4, v1);
        }
        __syncwarp();
    }
}

// Prepare & Hadamard-rotate all 4 queries in FP64 (matching the double reference), then stage into FP16 SMEM:
// - Fast path: unscaled 10-bit normal FP16 whenever all nonzero transformed coeffs lie in [2^-14, 65504].
// - Scaled path: exact power-of-2 shift when nonzero coeffs span <= 29 exponents (10-bit normal FP16).
// - Wide path: flag row in q_wide_mask so QK runs exact FP64 Hadamard + dot product (zero mixed-magnitude loss).
template <int Warps, bool Ragged>
__device__ void volta_prepare_query(const SparseGqaKernelArguments<GeometryQ16, Ragged>& a,
                                    std::int64_t first, std::int64_t last, int head,
                                    std::uint16_t* target, std::int16_t* q_inv_exp,
                                    float* q_unscale, unsigned& q_fp64, unsigned& q_wide_mask,
                                    unsigned live_mask) {
    const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    if (tid == 0) {
        q_fp64      = 0u;
        q_wide_mask = 0u;
    }
    __syncthreads();
    unsigned local_fp64 = 0u;
    unsigned local_wide = 0u;
    for (int row = warp; row < Warps * 8; row += Warps) {
        const int h  = row & 7;
        const auto q = first + (row >> 3);
        double values[8]{};
        if (q < last && ((live_mask >> (row >> 3)) & 1u) && h < a.ratio) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                values[i] = double(__bfloat162float(
                    a.query[(q * a.query_heads + head * a.ratio + h) * 256 + lane + 32 * i]));
            }
            normalized_hadamard_d256_f64_inplace(values, lane);
        }
        double q_max    = 0.0;
        double q_min_nz = CUDART_INF;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const double av = fabs(values[i]);
            q_max           = fmax(q_max, av);
            if (av > 0.0) q_min_nz = fmin(q_min_nz, av);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            q_max    = fmax(q_max, shfl_xor_f64(q_max, off));
            q_min_nz = fmin(q_min_nz, shfl_xor_f64(q_min_nz, off));
        }
        int post_shift = 0;
        bool row_wide  = false;
        if (isfinite(q_max) && q_max > 0.0) {
            if (!(q_max <= 65504.0 && q_min_nz >= 0x1p-14)) {
                const int e_max = fast_ilogb_plus1_f64(q_max);
                const int e_min = fast_ilogb_plus1_f64(q_min_nz) - 1;
                if (e_max - e_min <= 29) {
                    post_shift = 15 - e_max;
#pragma unroll
                    for (int i = 0; i < 8; ++i) values[i] = ldexp_pow2_f64(values[i], post_shift);
                } else {
                    row_wide = true;
                }
            }
        }
        const int inv_exp     = -post_shift;
        const bool need_fp64  = row_wide || (inv_exp < -30) || (inv_exp > 25);
        if (lane == 0) {
            q_inv_exp[row] = static_cast<std::int16_t>(inv_exp);
            q_unscale[row] = need_fp64 ? 1.0f : __uint_as_float(unsigned(inv_exp + 127) << 23);
        }
        if (need_fp64) local_fp64 = 1u;
        if (row_wide) local_wide |= (1u << row);
#pragma unroll
        for (int i = 0; i < 8; ++i)
            target[row * 256 + common::swizzle_xor_64(row, lane + 32 * i)] =
                __half_as_ushort(__float2half_rn(float(values[i])));
    }
    if (lane == 0) {
        if (local_fp64 != 0u) atomicOr(&q_fp64, 1u);
        if (local_wide != 0u) atomicOr(&q_wide_mask, local_wide);
    }
    __syncthreads();
}

// 4-query Quad HMMA kernel (4 warps = 128 threads, N = 16 keys, ~29 KiB SMEM -> 3 CTAs/SM):
// - Raw FP8 bufK + bufV (no VT transpose, no per-element dequant multiplies).
// - Register-pipelined HBM prefetch overlapped with PV HMMA (2 barriers/tile).
// - Per-warp skip when a query has 0 valid keys in the Gray-sorted 16-key tile.
// - Per-warp rescale skip when softmax alpha == 1 and V-scale exponent stays within band.
template <bool Dense, bool Vector, bool Ragged>
__launch_bounds__(128, 3) __global__ void qsa_volta_hmma_quad_kernel(
    const __grid_constant__ SparseGqaKernelArguments<GeometryQ16, Ragged> a, int queries,
    int groups) {
    constexpr int N     = VoltaQuadStorage::N;
    constexpr int Warps = VoltaQuadStorage::Warps;
    constexpr int KvLd  = VoltaQuadStorage::KvLd;
    extern __shared__ __align__(16) unsigned char smem[];
    auto& s = *reinterpret_cast<VoltaQuadStorage*>(smem);

    const int sub_id = groups * 2 - 1 - int(blockIdx.x);
    const int group  = sub_id >> 1;
    const int half   = sub_id & 1;
    const int head   = int(blockIdx.z);
    const auto& tile = a.union_tiles[group];
    const int count  = tile.sub_count[half];
    if (Dense ? count != UnionTile::dense : count < 0) return;

    const int group_offset = a.union_start(group);
    const int group_n =
        min(UnionTile::queries,
            a.union_rows() ? a.tokens - group_offset % a.tokens : queries - group_offset);
    const int sub_offset = group_offset + half * 4;
    const int sub_n      = max(0, min(4, group_n - half * 4));
    if (sub_n == 0) return;

    const auto first      = a.begin + sub_offset;
    const auto last       = a.packet_end(first, sub_n);
    const int tid         = int(threadIdx.x);
    const int warp        = tid >> 5; // 0..3
    const int lane        = tid & 31;
    const int qp          = (lane >> 2) & 3;
    const int key_half    = qp & 1;
    const int k_half      = qp >> 1;
    const int hi          = (lane >> 4) & 1;
    const int pos         = (lane & 3) + 4 * hi;
    const int m0          = (lane & 1) | (4 * hi);
    const int m1          = m0 | 2;
    const int col_a       = lane & 2;
    const int sm_row      = m0 | (2 * k_half);
    const int sm_k0       = key_half * 8 + col_a;
    const int sm_h2_0     = sm_k0 >> 1;
    const auto q          = first + warp;
    const unsigned active = tile.sub_live[half];
    const bool live       = (q < last) && (((active >> warp) & 1u) != 0u);
    const int first_head  = head * 8;

    // Completely inactive quad: avoid inspecting query/table metadata for inert slots.
    if (active == 0u) {
        if (!a.numerator && warp < sub_n) {
            for (int i = lane; i < 8 * 128; i += 32) {
                *reinterpret_cast<unsigned*>(a.out +
                                             (q * a.query_heads + first_head + i / 128) * 256 +
                                             (i % 128) * 2) = 0u;
            }
        }
        return;
    }

    if constexpr (Dense) {
        if (lane == 0) s.pos[warp] = live ? a.positions[q] : -1;
    }

    // Load & Hadamard-rotate all 4 queries into s.q with per-head power-of-2 / FP64 protection.
    volta_prepare_query<Warps>(a, first, last, head, s.q, s.q_inv_exp, s.q_unscale, s.q_fp64,
                               s.q_wide_mask, active);

    const int end = Dense ? (max(max(s.pos[0], s.pos[1]), max(s.pos[2], s.pos[3])) + 1) : count * 4;
    const int total_tiles = (end + N - 1) / N;
    const int low_tile    = int(blockIdx.y) * total_tiles / a.splits;
    const int high_tile   = (int(blockIdx.y) + 1) * total_tiles / a.splits;
    const int num_tiles   = high_tile - low_tile;

    const auto* sub_blocks = tile.blocks + half * UnionTile::sub_capacity;
    std::int64_t table_base = 0;

    // Warp 0 resolves the 4 blocks of tile `tile_idx` -> addr_*, valid_mask[0..3], row_present.
    const auto resolve_tile = [&](int tile_idx) {
        const int k0 = tile_idx * N;
        if (lane < 4) {
            if (k0 + 4 * lane < end) {
                const int ordinal = tile_idx * 4 + lane;
                int id            = ordinal;
                if constexpr (!Dense) {
                    const auto blk  = sub_blocks[ordinal];
                    id              = blk.id;
                    s.tile_mask[lane] = blk.membership;
                }
                const auto page = a.tables[table_base + id / 16];
                const int row   = (id % 16) * 4;
                s.addr_k[lane]  = page + row * a.key.row + head * a.key.head;
                s.addr_v[lane]  = page + row * a.value.row + head * a.value.head;
                s.addr_ks[lane] = page + row * a.key_scale.row + head * a.key_scale.head;
                s.addr_vs[lane] = page + row * a.value_scale.row + head * a.value_scale.head;
            } else if constexpr (!Dense) {
                s.tile_mask[lane] = 0u;
            }
        }
        __syncwarp();
        unsigned m4 = 0u;
        if (lane < N) {
            if constexpr (Dense) {
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    if (k0 + lane <= s.pos[w]) m4 |= (1u << w);
                }
            } else {
                if (k0 + lane < end) m4 = (s.tile_mask[lane >> 2] >> ((lane & 3) * 8)) & 0xfu;
            }
        }
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const unsigned vm = __ballot_sync(0xffffffffu, lane < N && ((m4 >> w) & 1u));
            if (lane == 0) s.valid_mask[w] = vm;
        }
        const unsigned rp = __ballot_sync(0xffffffffu, lane < N && m4 != 0u);
        if (lane == 0) s.row_present = rp;
    };

    const int r0 = tid >> 4; // 0..7
    const int r1 = r0 + 8;   // 8..15
    const int ch = tid & 15; // 0..15 (16B chunks -> 256B/row)

    auto fetch_tile = [&](uint4& k0_out, uint4& k1_out, uint4& v0_out, uint4& v1_out,
                          std::uint8_t& ks0, std::uint8_t& ks1, std::uint8_t& vs0,
                          std::uint8_t& vs1, bool& vs_ok, unsigned& vmask_out) {
        const unsigned rp       = s.row_present;
        const int b0_idx        = r0 >> 2;
        const int b1_idx        = b0_idx + 2;
        const std::int64_t koff = (r0 & 3) * a.key.row + ch * 16;
        const std::int64_t voff = (r0 & 3) * a.value.row + ch * 16;
        vmask_out               = s.valid_mask[warp];
        if ((rp >> r0) & 1u) {
            k0_out = load_u16_bytes<Vector>(a.key.data + s.addr_k[b0_idx] + koff);
            v0_out = load_u16_bytes<Vector>(a.value.data + s.addr_v[b0_idx] + voff);
        } else {
            k0_out = make_uint4(0u, 0u, 0u, 0u);
            v0_out = make_uint4(0u, 0u, 0u, 0u);
        }
        if ((rp >> r1) & 1u) {
            k1_out = load_u16_bytes<Vector>(a.key.data + s.addr_k[b1_idx] + koff);
            v1_out = load_u16_bytes<Vector>(a.value.data + s.addr_v[b1_idx] + voff);
        } else {
            k1_out = make_uint4(0u, 0u, 0u, 0u);
            v1_out = make_uint4(0u, 0u, 0u, 0u);
        }
        if (warp == 0) {
            const int sr = lane & 15;
            const bool ok = ((rp >> sr) & 1u) != 0u;
            vs_ok         = ok;
            if (lane < 16) {
                if (ok) {
                    const auto base = s.addr_ks[sr >> 2] + (sr & 3) * a.key_scale.row;
                    ks0             = a.key_scale.data[base];
                    ks1             = a.key_scale.data[base + 1];
                } else {
                    ks0 = 0u;
                    ks1 = 0u;
                }
            } else {
                if (ok) {
                    const auto base = s.addr_vs[sr >> 2] + (sr & 3) * a.value_scale.row;
                    vs0             = a.value_scale.data[base];
                    vs1             = a.value_scale.data[base + 1];
                } else {
                    vs0 = 0u;
                    vs1 = 0u;
                }
            }
        }
    };

    constexpr int kKeepExponent = -(1 << 30);
    auto deposit_scales_warp0 = [&](int ns, std::uint8_t ks0, std::uint8_t ks1, std::uint8_t vs0,
                                    std::uint8_t vs1, bool ok) {
        const int sr        = lane & 15;
        const unsigned k_hi = __ballot_sync(
            0xffffffffu, lane < 16 && ok && (ks0 < 60u || ks0 > 190u || ks1 < 60u || ks1 > 190u));
        const unsigned nan0 = __ballot_sync(0xffffffffu, lane >= 16 && ok && vs0 == 255u);
        const unsigned nan1 = __ballot_sync(0xffffffffu, lane >= 16 && ok && vs1 == 255u);
        int mv0             = (lane >= 16 && ok && vs0 != 255u) ? int(vs0) : -1;
        int mv1             = (lane >= 16 && ok && vs1 != 255u) ? int(vs1) : -1;
        int minv0           = (lane >= 16 && ok && vs0 != 255u) ? int(vs0) : 256;
        int minv1           = (lane >= 16 && ok && vs1 != 255u) ? int(vs1) : 256;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            mv0   = max(mv0, __shfl_xor_sync(0xffffffffu, mv0, off));
            mv1   = max(mv1, __shfl_xor_sync(0xffffffffu, mv1, off));
            minv0 = min(minv0, __shfl_xor_sync(0xffffffffu, minv0, off));
            minv1 = min(minv1, __shfl_xor_sync(0xffffffffu, minv1, off));
        }
        if (lane < 16) {
            s.ks_code[sr][0] = ok ? ks0 : 0u;
            s.ks_code[sr][1] = ok ? ks1 : 0u;
            // Bake exact 1/16 attention factor (2^-4) into s.ks: 2^(ks - 123) is normal FP32 for ks in [60, 190].
            s.ks[sr][0] = (ok && ks0 >= 60u && ks0 <= 190u)
                              ? __uint_as_float(unsigned(int(ks0) + 4) << 23)
                              : 0.0f;
            s.ks[sr][1] = (ok && ks1 >= 60u && ks1 <= 190u)
                              ? __uint_as_float(unsigned(int(ks1) + 4) << 23)
                              : 0.0f;
            if (lane == 0) s.ks_high = (k_hi != 0u) ? 1u : 0u;
        } else {
            const int u0               = mv0 >= 0 ? (149 - mv0) : kKeepExponent;
            const int u1               = mv1 >= 0 ? (149 - mv1) : kKeepExponent;
            const std::uint8_t sp0     = (nan0 != 0u) ? 255u : (mv0 >= 0 ? std::uint8_t(mv0 - minv0) : 0u);
            const std::uint8_t sp1     = (nan1 != 0u) ? 255u : (mv1 >= 0 ? std::uint8_t(mv1 - minv1) : 0u);
            s.vs_raw[ns][0][sr]        = ok ? vs0 : 0u;
            s.vs_raw[ns][1][sr]        = ok ? vs1 : 0u;
            s.vs_h16[ns][0][sr]        = encode_vs_h16(vs0, ok, mv0 >= 0 ? u0 : 0);
            s.vs_h16[ns][1][sr]        = encode_vs_h16(vs1, ok, mv1 >= 0 ? u1 : 0);
            if (lane == 16) {
                s.u_tile[ns][0]    = u0;
                s.u_tile[ns][1]    = u1;
                s.vs_spread[ns][0] = sp0;
                s.vs_spread[ns][1] = sp1;
            }
        }
    };

    // 1/16 attention scale is folded into s.ks (2^(ks - 123)), leaving pure kLog2E for softmax.
    constexpr float scale = common::kLog2E;
    float o[8][8]{};
    float sm_max      = kAttentionNegativeInfinity;
    float sm_sum      = 0.0f;
    int u_cur         = 0;
    bool first_active = true;
    bool o_huge       = false;

    const int q_row     = warp * 8 + pos;
    const int key_b     = key_half * 8 + pos;
    const int vflip     = 8 * k_half;
    const auto* k_row_p = s.bufK + key_b * KvLd + k_half * 128;
    const auto* vbase   = s.bufV + (lane & 3) * KvLd + qp * 64 + 4 * hi;

    if (num_tiles > 0) {
        if (warp == 0) {
            table_base = std::int64_t(a.table_row(first + (__ffs(active) - 1))) * a.table_stride;
            resolve_tile(low_tile);
        }
        __syncthreads();

        uint4 nk0, nk1, pv0, pv1;
        std::uint8_t nks0 = 0u, nks1 = 0u, nvs0 = 0u, nvs1 = 0u;
        bool nvs_ok        = false;
        unsigned cur_valid = 0u;
        fetch_tile(nk0, nk1, pv0, pv1, nks0, nks1, nvs0, nvs1, nvs_ok, cur_valid);
        *(reinterpret_cast<uint4*>(s.bufK + r0 * KvLd) + ch) = nk0;
        *(reinterpret_cast<uint4*>(s.bufK + r1 * KvLd) + ch) = nk1;
        if (warp == 0) deposit_scales_warp0(0, nks0, nks1, nvs0, nvs1, nvs_ok);
        __syncthreads();
        if (num_tiles > 1 && warp == 0) resolve_tile(low_tile + 1);
        __syncthreads();

        for (int t = 0; t < num_tiles; ++t) {
            // Deposit current tile's V (prefetched during previous tile's PV).
            *(reinterpret_cast<uint4*>(s.bufV + r0 * KvLd) + ch) = pv0;
            *(reinterpret_cast<uint4*>(s.bufV + r1 * KvLd) + ch) = pv1;

            const bool active_tile = live && (cur_valid != 0u);
            float al_a = 1.0f, al_b = 1.0f;
            float log2_al_a = 0.0f, log2_al_b = 0.0f;
            bool fast_tile       = false;
            bool tile_has_prob   = true;
            bool force_full_fp32 = false;
            bool may_u_clamp     = false;
            bool run_hmma        = false;
            bool any_boost       = false;
            int boost_a          = 0;
            int boost_b          = 0;
            int u_pred           = 0;
            int cur_usl_saved    = 0;
            unsigned sub_k_mask  = 0u;
            unsigned p_nz_mask   = 0u;

            if (active_tile) {
                // QK: k_half = 0 computes dims 0..127 (group 0), k_half = 1 computes 128..255 (group 1).
                // Batch 2 d_blks (8 FP8 words -> 8 HMMA) to overlap LDS + decode with tensor cores.
                float score[8]{};
                const std::uint16_t* q_row_base = s.q + q_row * 256;
                const int q_swz                 = (q_row & 7) << 3;
#pragma unroll
                for (int dp = 0; dp < 4; ++dp) {
                    unsigned kcode[8], qa[16];
#pragma unroll
                    for (int di = 0; di < 2; ++di) {
                        const int d_blk = 2 * dp + di;
                        const int d     = k_half * 128 + d_blk * 16;
                        const uint4 kw  = *reinterpret_cast<const uint4*>(k_row_p + d_blk * 16);
                        const uint4 q0  = *reinterpret_cast<const uint4*>(q_row_base + (d ^ q_swz));
                        const uint4 q1 =
                            *reinterpret_cast<const uint4*>(q_row_base + ((d + 8) ^ q_swz));
                        kcode[4 * di + 0] = kw.x;
                        kcode[4 * di + 1] = kw.y;
                        kcode[4 * di + 2] = kw.z;
                        kcode[4 * di + 3] = kw.w;
                        qa[8 * di + 0]    = q0.x;
                        qa[8 * di + 1]    = q0.y;
                        qa[8 * di + 2]    = q0.z;
                        qa[8 * di + 3]    = q0.w;
                        qa[8 * di + 4]    = q1.x;
                        qa[8 * di + 5]    = q1.y;
                        qa[8 * di + 6]    = q1.z;
                        qa[8 * di + 7]    = q1.w;
                    }
                    unsigned klo[8], khi[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) fp8_u32_to_half2_u32(kcode[j], klo[j], khi[j]);
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        volta_qpn_mma(score, qa[2 * j], qa[2 * j + 1], klo[j], khi[j]);
                }

                // Apply UE8M0 group scale (with 1/16 folded in) + exact power-of-2 Q unscale and combine k_half=0/1.
                // Fast path (ks in [60, 190] and inv_exp in [-30, 25]): |score * sc * qu| in [2^-124, 2^116],
                // impossible to overflow or underflow FP32. Cold path runs exact FP64 group combine / wide-Q dot.
                float kept[4];
                if (__builtin_expect(s.ks_high == 0u && s.q_fp64 == 0u, true)) {
                    const float qu0 = s.q_unscale[warp * 8 + m0];
                    const float qu1 = s.q_unscale[warp * 8 + m1];
#pragma unroll
                    for (int kq = 0; kq < 4; ++kq) {
                        const int key  = key_half * 8 + col_a + (kq & 1) + 4 * (kq >> 1);
                        const float sc = s.ks[key][k_half];
                        const int e0   = (kq & 1) + 4 * (kq >> 1);
                        score[e0] *= (sc * qu0);
                        score[e0 + 2] *= (sc * qu1);
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int e      = (j & 1) + 4 * (j >> 1);
                        const float mine = k_half ? score[e + 2] : score[e];
                        const float send = k_half ? score[e] : score[e + 2];
                        kept[j]          = mine + __shfl_xor_sync(0xffffffffu, send, 8);
                    }
                } else {
                    const int qe0 = int(s.q_inv_exp[warp * 8 + m0]);
                    const int qe1 = int(s.q_inv_exp[warp * 8 + m1]);
#pragma unroll
                    for (int kq = 0; kq < 4; ++kq) {
                        const int key         = key_half * 8 + col_a + (kq & 1) + 4 * (kq >> 1);
                        const std::uint8_t kc = s.ks_code[key][k_half];
                        const int e0          = (kq & 1) + 4 * (kq >> 1);
                        const double g0 =
                            (kc == 255u) ? (double(score[e0]) * CUDART_NAN)
                                         : ldexp_pow2_f64(double(score[e0]), int(kc) - 123 + qe0);
                        const double g1 =
                            (kc == 255u) ? (double(score[e0 + 2]) * CUDART_NAN)
                                         : ldexp_pow2_f64(double(score[e0 + 2]), int(kc) - 123 + qe1);
                        const double mine_d = k_half ? g1 : g0;
                        const double send_d = k_half ? g0 : g1;
                        kept[kq]            = float(mine_d + shfl_xor_f64(send_d, 8));
                    }
                    const unsigned warp_wide_bits = (s.q_wide_mask >> (warp * 8)) & 0xffu;
                    if (__builtin_expect(warp_wide_bits != 0u, false)) {
                        float* sp32_tmp = s.sp32 + warp * 128;
#pragma unroll 1
                        for (int h = 0; h < 8; ++h) {
                            if (((warp_wide_bits >> h) & 1u) == 0u) continue;
                            double qd[8];
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                qd[i] = double(__bfloat162float(
                                    a.query[(q * a.query_heads + first_head + h) * 256 + lane +
                                            32 * i]));
                            }
                            normalized_hadamard_d256_f64_inplace(qd, lane);
                            unsigned rem_k = cur_valid;
#pragma unroll 1
                            while (rem_k != 0u) {
                                const int k = __ffs(rem_k) - 1;
                                rem_k &= rem_k - 1u;
                                const std::uint8_t* kp = s.bufK + k * KvLd;
                                double g0 = 0.0, g1 = 0.0;
#pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    g0 += qd[i] * decode_e4m3_f64_scaled256(kp[lane + 32 * i]);
                                    g1 += qd[i + 4] *
                                          decode_e4m3_f64_scaled256(kp[lane + 128 + 32 * i]);
                                }
#pragma unroll
                                for (int off = 16; off > 0; off >>= 1) {
                                    g0 += shfl_xor_f64(g0, off);
                                    g1 += shfl_xor_f64(g1, off);
                                }
                                if (lane == 0) {
                                    const std::uint8_t kc0 = s.ks_code[k][0];
                                    const std::uint8_t kc1 = s.ks_code[k][1];
                                    const double s0d =
                                        (kc0 == 255u) ? (g0 * CUDART_NAN)
                                                      : ldexp_pow2_f64(g0, int(kc0) - 123);
                                    const double s1d =
                                        (kc1 == 255u) ? (g1 * CUDART_NAN)
                                                      : ldexp_pow2_f64(g1, int(kc1) - 123);
                                    sp32_tmp[h * 16 + k] = float(s0d + s1d);
                                }
                            }
                        }
                        __syncwarp();
                        if ((warp_wide_bits >> sm_row) & 1u) {
                            kept[0] = sp32_tmp[sm_row * 16 + sm_k0];
                            kept[1] = sp32_tmp[sm_row * 16 + sm_k0 + 1];
                            kept[2] = sp32_tmp[sm_row * 16 + sm_k0 + 4];
                            kept[3] = sp32_tmp[sm_row * 16 + sm_k0 + 5];
                        }
                        __syncwarp();
                    }
                }

                // All-32-lane register-only online softmax: compute (score - max) * scale directly
                // so extreme finite maxima always receive p = 1.0, and retain log2 rescale exponent.
                const unsigned mv = cur_valid >> sm_k0;
                const float s0    = (mv & 1u) ? kept[0] : -CUDART_INF_F;
                const float s1    = (mv & 2u) ? kept[1] : -CUDART_INF_F;
                const float s2    = (mv & 16u) ? kept[2] : -CUDART_INF_F;
                const float s3    = (mv & 32u) ? kept[3] : -CUDART_INF_F;
                float bm          = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
                bm                = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
                bm                = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 4));
                const float prev_max = sm_max;
                sm_max               = fmaxf(sm_max, bm);
                const float my_log2_al =
                    (prev_max == kAttentionNegativeInfinity || prev_max == sm_max)
                        ? 0.0f
                        : (prev_max - sm_max) * scale;
                const float my_al = common::exp2_approx(my_log2_al);
                const float l2p0 =
                    (s0 == kAttentionNegativeInfinity) ? -CUDART_INF_F : (s0 - sm_max) * scale;
                const float l2p1 =
                    (s1 == kAttentionNegativeInfinity) ? -CUDART_INF_F : (s1 - sm_max) * scale;
                const float l2p2 =
                    (s2 == kAttentionNegativeInfinity) ? -CUDART_INF_F : (s2 - sm_max) * scale;
                const float l2p3 =
                    (s3 == kAttentionNegativeInfinity) ? -CUDART_INF_F : (s3 - sm_max) * scale;
                const float p0 =
                    (s0 == kAttentionNegativeInfinity) ? 0.0f : common::exp2_approx(l2p0);
                const float p1 =
                    (s1 == kAttentionNegativeInfinity) ? 0.0f : common::exp2_approx(l2p1);
                const float p2 =
                    (s2 == kAttentionNegativeInfinity) ? 0.0f : common::exp2_approx(l2p2);
                const float p3 =
                    (s3 == kAttentionNegativeInfinity) ? 0.0f : common::exp2_approx(l2p3);
                float bl          = (p0 + p1) + (p2 + p3);
                bl += __shfl_xor_sync(0xffffffffu, bl, 2);
                bl += __shfl_xor_sync(0xffffffffu, bl, 4);
                sm_sum = __fmaf_rn(sm_sum, my_al, bl);

                const float other_al      = __shfl_xor_sync(0xffffffffu, my_al, 8);
                const float other_log2_al = __shfl_xor_sync(0xffffffffu, my_log2_al, 8);
                al_a                      = k_half ? other_al : my_al;
                al_b                      = k_half ? my_al : other_al;
                log2_al_a                 = k_half ? other_log2_al : my_log2_al;
                log2_al_b                 = k_half ? my_log2_al : other_log2_al;

                // Single warp-wide fast-path test: V-scale is applied directly to B (V) so A (P)
                // stays pure (p * 2^15) in exact 10-bit normal FP16 down to p >= 2^-29 regardless of
                // vs_spread or cur_du (as long as cur_sp + cur_du <= 14).
                const int cur_sp          = int(s.vs_spread[t & 1][k_half]);
                const int cur_usl         = s.u_tile[t & 1][k_half];
                cur_usl_saved             = cur_usl;
                const int cur_du          = (!first_active && cur_usl != kKeepExponent) ? (cur_usl - u_cur) : 0;
                const int sp_du           = cur_sp + cur_du;
                constexpr float p_thr_tile = 0x1p-29f;

                const bool m_r0 = (l2p0 <= -138.0f && l2p0 >= -300.0f);
                const bool m_r1 = (l2p1 <= -138.0f && l2p1 >= -300.0f);
                const bool m_r2 = (l2p2 <= -138.0f && l2p2 >= -300.0f);
                const bool m_r3 = (l2p3 <= -138.0f && l2p3 >= -300.0f);

                const bool fast_lane =
                    (cur_usl != kKeepExponent) && (cur_du >= 0 && cur_du <= 14) && (sp_du <= 14) &&
                    (log2_al_a >= -100.0f && log2_al_b >= -100.0f) &&
                    (first_active || u_cur >= 0 || (log2_al_a == 0.0f && log2_al_b == 0.0f)) &&
                    !(p0 > 0.0f && p0 < p_thr_tile) && !(p1 > 0.0f && p1 < p_thr_tile) &&
                    !(p2 > 0.0f && p2 < p_thr_tile) && !(p3 > 0.0f && p3 < p_thr_tile) &&
                    !m_r0 && !m_r1 && !m_r2 && !m_r3;
                fast_tile = (__all_sync(0xffffffffu, fast_lane) != 0);

                unsigned* sp_warp = s.sp16 + warp * 64;
                if (__builtin_expect(fast_tile, true)) {
                    run_hmma = true;
                    sp_warp[sm_row * 8 + sm_h2_0] =
                        common::pack_f16x2(p0 * 32768.0f, p1 * 32768.0f);
                    sp_warp[sm_row * 8 + sm_h2_0 + 2] =
                        common::pack_f16x2(p2 * 32768.0f, p3 * 32768.0f);
                } else {
                    bool r0_l2 = false, r1_l2 = false, r2_l2 = false, r3_l2 = false;
                    if (m_r0 || m_r1 || m_r2 || m_r3) {
                        const int u_g0 = s.u_tile[t & 1][0];
                        const int u_g1 = s.u_tile[t & 1][1];
                        const int mv_tile_max =
                            max(u_g0 == kKeepExponent ? -1 : (149 - u_g0),
                                u_g1 == kKeepExponent ? -1 : (149 - u_g1));
                        const float l2p_floor =
                            (s.vs_spread[t & 1][0] > 14u || s.vs_spread[t & 1][1] > 14u)
                                ? -300.0f
                                : (mv_tile_max >= 0 ? float(-40 - mv_tile_max) : 1.0f);
                        r0_l2 = m_r0 && (l2p0 >= l2p_floor);
                        r1_l2 = m_r1 && (l2p1 >= l2p_floor);
                        r2_l2 = m_r2 && (l2p2 >= l2p_floor);
                        r3_l2 = m_r3 && (l2p3 >= l2p_floor);
                    }
                    const bool my_rescued = r0_l2 || r1_l2 || r2_l2 || r3_l2;
                    tile_has_prob =
                        __any_sync(0xffffffffu, !(bl == 0.0f) || log2_al_a != 0.0f ||
                                                    log2_al_b != 0.0f || my_rescued) != 0;

                    const bool u_will_shift = !first_active && (cur_du < 0 || cur_sp + cur_du > 14);
                    u_pred = (first_active || u_will_shift) ? cur_usl : u_cur;
                    // Vote negative_u across both V-scale groups and low_p across all 8 GQA heads
                    // separately: each head multiplies into both k_half=0 and k_half=1 V groups.
                    const bool negative_u =
                        __any_sync(0xffffffffu, u_pred < 0 || (!first_active && u_cur < 0)) != 0;
                    const bool low_p =
                        __any_sync(0xffffffffu,
                                   (l2p0 < -110.0f && l2p0 >= -300.0f) ||
                                       (l2p1 < -110.0f && l2p1 >= -300.0f) ||
                                       (l2p2 < -110.0f && l2p2 >= -300.0f) ||
                                       (l2p3 < -110.0f && l2p3 >= -300.0f)) != 0;
                    const bool l2p_low  = negative_u && low_p;
                    const int eff_sp_du = cur_sp + (cur_usl - u_pred);
                    force_full_fp32 =
                        __any_sync(0xffffffffu, cur_usl == kKeepExponent || cur_sp > 14 ||
                                                    eff_sp_du > 14 || log2_al_a < -100.0f ||
                                                    log2_al_b < -100.0f || my_rescued || l2p_low) !=
                        0;
                    may_u_clamp =
                        !force_full_fp32 &&
                        __any_sync(0xffffffffu,
                                   u_will_shift ||
                                       (!first_active && u_cur < 0 &&
                                        (log2_al_a != 0.0f || log2_al_b != 0.0f))) != 0;

                    if (__builtin_expect(!force_full_fp32, true)) {
                        // Single-pass per-head power-of-2 boost when a head's tile max(p) < 0.5:
                        // each of the 8 GQA query heads gets its own independent boost (up to 2^45)
                        // so a local-attention head (p_max ~ 1) never disables boost for sink heads.
                        int my_boost = 0;
                        if (!o_huge && !may_u_clamp) {
                            float p_max_h = fmaxf(fmaxf(p0, p1), fmaxf(p2, p3));
                            p_max_h = fmaxf(p_max_h, __shfl_xor_sync(0xffffffffu, p_max_h, 2));
                            p_max_h = fmaxf(p_max_h, __shfl_xor_sync(0xffffffffu, p_max_h, 4));
                            if (p_max_h > 0.0f && p_max_h < 0.5f && isfinite(p_max_h)) {
                                my_boost = min(45, max(0, -fast_ilogb_plus1(p_max_h)));
                            }
                        }
                        const int other_boost = __shfl_xor_sync(0xffffffffu, my_boost, 8);
                        boost_a               = k_half ? other_boost : my_boost;
                        boost_b               = k_half ? my_boost : other_boost;
                        any_boost             = __any_sync(0xffffffffu, my_boost != 0) != 0;

                        const float pt  = __uint_as_float(unsigned(-29 - my_boost + 127) << 23);
                        const bool b2_0 = (p0 > 0.0f && p0 < pt) || r0_l2;
                        const bool b2_1 = (p1 > 0.0f && p1 < pt) || r1_l2;
                        const bool b2_2 = (p2 > 0.0f && p2 < pt) || r2_l2;
                        const bool b2_3 = (p3 > 0.0f && p3 < pt) || r3_l2;
                        const bool b0_0 = !b2_0 && !(p0 == 0.0f);
                        const bool b0_1 = !b2_1 && !(p1 == 0.0f);
                        const bool b0_2 = !b2_2 && !(p2 == 0.0f);
                        const bool b0_3 = !b2_3 && !(p3 == 0.0f);

                        run_hmma = __any_sync(0xffffffffu, b0_0 || b0_1 || b0_2 || b0_3) != 0;
                        const bool any_sp32 =
                            __any_sync(0xffffffffu, b2_0 || b2_1 || b2_2 || b2_3) != 0;

                        if (run_hmma) {
                            const float b0_scale =
                                __uint_as_float(unsigned(15 + my_boost + 127) << 23);
                            sp_warp[sm_row * 8 + sm_h2_0] = common::pack_f16x2(
                                b2_0 ? 0.0f : (p0 * b0_scale), b2_1 ? 0.0f : (p1 * b0_scale));
                            sp_warp[sm_row * 8 + sm_h2_0 + 2] = common::pack_f16x2(
                                b2_2 ? 0.0f : (p2 * b0_scale), b2_3 ? 0.0f : (p3 * b0_scale));
                        }
                        if (any_sp32 || may_u_clamp) {
                            if (any_sp32) {
                                unsigned sm =
                                    (b2_0 ? (1u << sm_k0) : 0u) | (b2_1 ? (2u << sm_k0) : 0u) |
                                    (b2_2 ? (16u << sm_k0) : 0u) | (b2_3 ? (32u << sm_k0) : 0u);
                                sm |= __shfl_xor_sync(0xffffffffu, sm, 1);
                                sm |= __shfl_xor_sync(0xffffffffu, sm, 2);
                                sm |= __shfl_xor_sync(0xffffffffu, sm, 4);
                                sm |= __shfl_xor_sync(0xffffffffu, sm, 8);
                                sm |= __shfl_xor_sync(0xffffffffu, sm, 16);
                                sub_k_mask = sm;
                            }
                            float* sp32_warp = s.sp32 + warp * 128;
                            if (may_u_clamp) {
                                sp32_warp[sm_row * 16 + sm_k0]     = r0_l2 ? l2p0 : p0;
                                sp32_warp[sm_row * 16 + sm_k0 + 1] = r1_l2 ? l2p1 : p1;
                                sp32_warp[sm_row * 16 + sm_k0 + 4] = r2_l2 ? l2p2 : p2;
                                sp32_warp[sm_row * 16 + sm_k0 + 5] = r3_l2 ? l2p3 : p3;
                            } else {
                                sp32_warp[sm_row * 16 + sm_k0]     = b2_0 ? (r0_l2 ? l2p0 : p0) : 0.0f;
                                sp32_warp[sm_row * 16 + sm_k0 + 1] = b2_1 ? (r1_l2 ? l2p1 : p1) : 0.0f;
                                sp32_warp[sm_row * 16 + sm_k0 + 4] = b2_2 ? (r2_l2 ? l2p2 : p2) : 0.0f;
                                sp32_warp[sm_row * 16 + sm_k0 + 5] = b2_3 ? (r3_l2 ? l2p3 : p3) : 0.0f;
                            }
                        }
                    } else {
                        unsigned my_pnz = ((!(p0 == 0.0f) || r0_l2) ? (1u << sm_k0) : 0u) |
                                          ((!(p1 == 0.0f) || r1_l2) ? (2u << sm_k0) : 0u) |
                                          ((!(p2 == 0.0f) || r2_l2) ? (16u << sm_k0) : 0u) |
                                          ((!(p3 == 0.0f) || r3_l2) ? (32u << sm_k0) : 0u);
                        my_pnz |= __shfl_xor_sync(0xffffffffu, my_pnz, 1);
                        my_pnz |= __shfl_xor_sync(0xffffffffu, my_pnz, 2);
                        my_pnz |= __shfl_xor_sync(0xffffffffu, my_pnz, 4);
                        my_pnz |= __shfl_xor_sync(0xffffffffu, my_pnz, 8);
                        my_pnz |= __shfl_xor_sync(0xffffffffu, my_pnz, 16);
                        p_nz_mask                          = my_pnz;
                        float* sp32_warp                   = s.sp32 + warp * 128;
                        sp32_warp[sm_row * 16 + sm_k0]     = r0_l2 ? l2p0 : p0;
                        sp32_warp[sm_row * 16 + sm_k0 + 1] = r1_l2 ? l2p1 : p1;
                        sp32_warp[sm_row * 16 + sm_k0 + 4] = r2_l2 ? l2p2 : p2;
                        sp32_warp[sm_row * 16 + sm_k0 + 5] = r3_l2 ? l2p3 : p3;
                    }
                }
            }

            // Issue next tile's HBM prefetch so it overlaps with PV HMMA below.
            uint4 nv0{}, nv1{};
            unsigned next_valid = 0u;
            const bool more     = (t + 1) < num_tiles;
            if (more) {
                fetch_tile(nk0, nk1, nv0, nv1, nks0, nks1, nvs0, nvs1, nvs_ok, next_valid);
            }
            __syncthreads(); // #1: bufV ready for PV; bufK/ks/addr_* done for QK & prefetch.

            if (active_tile) {
                const unsigned half_mask = k_half ? 0xff00ff00u : 0x00ff00ffu;
                int du_tile              = 0;
                if (__builtin_expect(fast_tile, true)) {
                    if (first_active) {
                        u_cur        = cur_usl_saved;
                        first_active = false;
                    } else {
                        du_tile = u_cur - cur_usl_saved;
                        if (__any_sync(half_mask, al_a != 1.0f || al_b != 1.0f)) {
#pragma unroll
                            for (int b = 0; b < 8; ++b) {
#pragma unroll
                                for (int e = 0; e < 8; ++e) o[b][e] *= (e & 2) ? al_b : al_a;
                            }
                        }
                    }
                } else {
                    const int tile_spread   = int(s.vs_spread[t & 1][k_half]);
                    const bool tile_wide    = (tile_spread > 14);
                    const bool ran_eff_scan = force_full_fp32 || tile_wide;
                    int my_max              = -1;
                    int eff_max             = -10000;
                    int eff_min             = 10000;
                    int u_tile;
                    if (__builtin_expect(!ran_eff_scan, true)) {
                        const int u_slot = cur_usl_saved;
                        if (u_slot == kKeepExponent) {
                            u_tile = u_cur;
                        } else {
                            u_tile = u_slot;
                            my_max = 149 - u_slot;
                        }
                    } else {
                        // Compute incoming tile's effective log2(|p * V|) contribution exponent range
                        // so rescued sub-FP32 probabilities and extreme V scales choose a safe u_tile.
                        const float* sp32_warp = s.sp32 + warp * 128;
                        const float* sp32_0    = sp32_warp + m0 * 16;
                        const float* sp32_1    = sp32_warp + m1 * 16;
                        const unsigned scan_mask =
                            (cur_valid & p_nz_mask) != 0u ? (cur_valid & p_nz_mask) : cur_valid;
                        const auto pk_exp = [](float pk) -> int {
                            return (pk < 0.0f) ? int(floorf(pk)) : fast_ilogb_plus1(pk);
                        };
                        unsigned rem_s = scan_mask;
#pragma unroll 1
                        while (rem_s != 0u) {
                            const int k = __ffs(rem_s) - 1;
                            rem_s &= rem_s - 1u;
                            const int vc = int(s.vs_raw[t & 1][k_half][k]);
                            if (vc == 255) continue;
                            my_max          = max(my_max, vc);
                            const float pk0 = sp32_0[k];
                            const float pk1 = sp32_1[k];
                            if (pk0 != 0.0f && isfinite(pk0)) {
                                const int ep = pk_exp(pk0);
                                eff_max      = max(eff_max, ep + (vc - 118));
                                eff_min      = min(eff_min, ep + (vc - 136));
                            }
                            if (pk1 != 0.0f && isfinite(pk1)) {
                                const int ep = pk_exp(pk1);
                                eff_max      = max(eff_max, ep + (vc - 118));
                                eff_min      = min(eff_min, ep + (vc - 136));
                            }
                        }
                        eff_max = max(eff_max, __shfl_xor_sync(half_mask, eff_max, 1));
                        eff_max = max(eff_max, __shfl_xor_sync(half_mask, eff_max, 2));
                        eff_max = max(eff_max, __shfl_xor_sync(half_mask, eff_max, 4));
                        eff_max = max(eff_max, __shfl_xor_sync(half_mask, eff_max, 16));
                        eff_min = min(eff_min, __shfl_xor_sync(half_mask, eff_min, 1));
                        eff_min = min(eff_min, __shfl_xor_sync(half_mask, eff_min, 2));
                        eff_min = min(eff_min, __shfl_xor_sync(half_mask, eff_min, 4));
                        eff_min = min(eff_min, __shfl_xor_sync(half_mask, eff_min, 16));

                        // When extreme V scales or >180-bit incoming span occur, inspect actual bufV
                        // magnitudes so zero-V keys with huge UE8M0 scales don't restrict u_tile.
                        if (__builtin_expect(eff_max > 110 || (eff_max - eff_min > 180), false)) {
                            int ref_max = -10000;
                            int ref_min = 10000;
                            const int c0 = qp * 64 + (lane & 2);
                            unsigned rem_r = scan_mask;
#pragma unroll 1
                            while (rem_r != 0u) {
                                const int k = __ffs(rem_r) - 1;
                                rem_r &= rem_r - 1u;
                                const int vc = int(s.vs_raw[t & 1][k_half][k]);
                                if (vc == 255) continue;
                                const std::uint8_t* vk = s.bufV + k * KvLd;
                                int vmax_c             = 0;
                                int vmin_c             = 256;
#pragma unroll
                                for (int b = 0; b < 8; ++b) {
                                    const int d0 = c0 + (b ^ k_half) * 8;
                                    const int c00 = int(vk[d0 + 0] & 0x7fu);
                                    const int c01 = int(vk[d0 + 1] & 0x7fu);
                                    const int c40 = int(vk[d0 + 4] & 0x7fu);
                                    const int c41 = int(vk[d0 + 5] & 0x7fu);
                                    if (c00 > 0 && c00 < 0x7f) { vmax_c = max(vmax_c, c00); vmin_c = min(vmin_c, c00); }
                                    if (c01 > 0 && c01 < 0x7f) { vmax_c = max(vmax_c, c01); vmin_c = min(vmin_c, c01); }
                                    if (c40 > 0 && c40 < 0x7f) { vmax_c = max(vmax_c, c40); vmin_c = min(vmin_c, c40); }
                                    if (c41 > 0 && c41 < 0x7f) { vmax_c = max(vmax_c, c41); vmin_c = min(vmin_c, c41); }
                                }
                                vmax_c = max(vmax_c, __shfl_xor_sync(half_mask, vmax_c, 1));
                                vmax_c = max(vmax_c, __shfl_xor_sync(half_mask, vmax_c, 2));
                                vmax_c = max(vmax_c, __shfl_xor_sync(half_mask, vmax_c, 4));
                                vmax_c = max(vmax_c, __shfl_xor_sync(half_mask, vmax_c, 16));
                                vmin_c = min(vmin_c, __shfl_xor_sync(half_mask, vmin_c, 1));
                                vmin_c = min(vmin_c, __shfl_xor_sync(half_mask, vmin_c, 2));
                                vmin_c = min(vmin_c, __shfl_xor_sync(half_mask, vmin_c, 4));
                                vmin_c = min(vmin_c, __shfl_xor_sync(half_mask, vmin_c, 16));
                                if (vmax_c == 0) continue;
                                const int e_vmax = (vmax_c >= 8) ? ((vmax_c >> 3) - 6) : -6;
                                const int e_vmin = (vmin_c >= 8) ? ((vmin_c >> 3) - 7) : -9;
                                const float pk0  = sp32_0[k];
                                const float pk1  = sp32_1[k];
                                if (pk0 != 0.0f && isfinite(pk0)) {
                                    const int ep = pk_exp(pk0);
                                    ref_max      = max(ref_max, ep + (vc - 127) + e_vmax);
                                    ref_min      = min(ref_min, ep + (vc - 127) + e_vmin);
                                }
                                if (pk1 != 0.0f && isfinite(pk1)) {
                                    const int ep = pk_exp(pk1);
                                    ref_max      = max(ref_max, ep + (vc - 127) + e_vmax);
                                    ref_min      = min(ref_min, ep + (vc - 127) + e_vmin);
                                }
                            }
                            ref_max = max(ref_max, __shfl_xor_sync(half_mask, ref_max, 1));
                            ref_max = max(ref_max, __shfl_xor_sync(half_mask, ref_max, 2));
                            ref_max = max(ref_max, __shfl_xor_sync(half_mask, ref_max, 4));
                            ref_max = max(ref_max, __shfl_xor_sync(half_mask, ref_max, 16));
                            ref_min = min(ref_min, __shfl_xor_sync(half_mask, ref_min, 1));
                            ref_min = min(ref_min, __shfl_xor_sync(half_mask, ref_min, 2));
                            ref_min = min(ref_min, __shfl_xor_sync(half_mask, ref_min, 4));
                            ref_min = min(ref_min, __shfl_xor_sync(half_mask, ref_min, 16));
                            eff_max = ref_max;
                            eff_min = ref_min;
                        }

                        if (eff_max <= -9000) {
                            u_tile = u_cur;
                        } else {
                            const int u_cap = max(-120, min(120, 122 - eff_max));
                            const int mid   = (eff_max + eff_min) >> 1;
                            u_tile          = min(u_cap, max(-120, min(120, -mid)));
                        }
                    }

                    int u_next = u_tile;
                    if (!first_active) {
                        const int du          = u_tile - u_cur;
                        const bool any_al_lt1 =
                            __any_sync(half_mask, log2_al_a != 0.0f || log2_al_b != 0.0f) != 0;
                        const bool any_al_tiny =
                            __any_sync(half_mask, log2_al_a < -100.0f || log2_al_b < -100.0f) != 0;
                        const bool in_needs_u =
                            force_full_fp32 &&
                            ((eff_min < 9000 && eff_min + u_cur < -115) ||
                             (eff_max > -9000 && eff_max + u_cur > 118));
                        const bool need_guard = (du < 0 || tile_spread + du > 14) ||
                                                (u_cur < 0 && any_al_lt1) || any_al_tiny ||
                                                in_needs_u;
                        if (__builtin_expect(!need_guard, true)) {
                            u_next = u_cur;
                        } else {
                            // Compute effective exponent range of (o * 2^log2_al) in log2 space so extreme
                            // softmax rescales (log2_al < -126) are rescued before exp2 underflows.
                            float o_max_a = 0.0f, o_max_b = 0.0f;
                            float o_min_a = CUDART_INF_F, o_min_b = CUDART_INF_F;
                            float fin_chk = 0.0f;
#pragma unroll
                            for (int b = 0; b < 8; ++b) {
#pragma unroll
                                for (int e = 0; e < 8; ++e) {
                                    const float v  = fabsf(o[b][e]);
                                    fin_chk        = fmaf(v, 0.0f, fin_chk);
                                    const float vn = v > 0.0f ? v : CUDART_INF_F;
                                    if (e & 2) {
                                        o_max_b = fmaxf(o_max_b, v);
                                        o_min_b = fminf(o_min_b, vn);
                                    } else {
                                        o_max_a = fmaxf(o_max_a, v);
                                        o_min_a = fminf(o_min_a, vn);
                                    }
                                }
                            }
                            const bool nonfin =
                                isnan(log2_al_a) || isnan(log2_al_b) || isnan(fin_chk);
                            int exp_max_eff = -10000;
                            int exp_min_eff = 10000;
                            if (!nonfin) {
                                if (o_max_a > 0.0f && log2_al_a > -512.0f) {
                                    const int ea = int(floorf(log2_al_a));
                                    exp_max_eff  = max(exp_max_eff, fast_ilogb_plus1(o_max_a) + ea);
                                    exp_min_eff  = min(exp_min_eff, fast_ilogb_plus1(o_min_a) + ea);
                                }
                                if (o_max_b > 0.0f && log2_al_b > -512.0f) {
                                    const int eb = int(floorf(log2_al_b));
                                    exp_max_eff  = max(exp_max_eff, fast_ilogb_plus1(o_max_b) + eb);
                                    exp_min_eff  = min(exp_min_eff, fast_ilogb_plus1(o_min_b) + eb);
                                }
                            }
                            const bool any_nonfin = __any_sync(half_mask, nonfin) != 0;
                            exp_max_eff = max(exp_max_eff, __shfl_xor_sync(half_mask, exp_max_eff, 1));
                            exp_max_eff = max(exp_max_eff, __shfl_xor_sync(half_mask, exp_max_eff, 2));
                            exp_max_eff = max(exp_max_eff, __shfl_xor_sync(half_mask, exp_max_eff, 4));
                            exp_max_eff = max(exp_max_eff, __shfl_xor_sync(half_mask, exp_max_eff, 16));
                            exp_min_eff = min(exp_min_eff, __shfl_xor_sync(half_mask, exp_min_eff, 1));
                            exp_min_eff = min(exp_min_eff, __shfl_xor_sync(half_mask, exp_min_eff, 2));
                            exp_min_eff = min(exp_min_eff, __shfl_xor_sync(half_mask, exp_min_eff, 4));
                            exp_min_eff = min(exp_min_eff, __shfl_xor_sync(half_mask, exp_min_eff, 16));

                            const int u_tile_safe =
                                force_full_fp32
                                    ? (eff_max > -9000 ? max(-120, min(120, 122 - eff_max)) : 120)
                                    : (my_max >= 0 ? (240 - my_max) : 120);
                            if (any_nonfin) {
                                u_next = u_cur;
                            } else if (exp_max_eff <= -9000) {
                                u_next = (du < 0 && !tile_has_prob && !force_full_fp32) ? u_cur
                                                                                        : u_tile;
                            } else if (force_full_fp32) {
                                // Center combined unscaled ranges of (o * 2^log2_al) and incoming tile
                                // while strictly preventing FP32 overflow (> 2^122) and underflow.
                                const int max_up_u = max(-120, min(120, u_cur + (120 - exp_max_eff)));
                                const int u_cap    = min(max_up_u, u_tile_safe);
                                const int comb_max = max(exp_max_eff - u_cur, eff_max);
                                const int comb_min = min(exp_min_eff - u_cur, eff_min);
                                const int u_mid    = max(-120, min(120, -((comb_max + comb_min) >> 1)));
                                u_next             = min(u_cap, u_mid);
                                if (exp_min_eff + (u_next - u_cur) < -115 ||
                                    (eff_min < 9000 && eff_min + u_next < -115)) {
                                    u_next = max(u_next, u_cap);
                                }
                            } else {
                                u_next =
                                    (du >= 0 && tile_spread + du <= 14) || (du < 0 && !tile_has_prob)
                                        ? u_cur
                                        : u_tile;
                                const int max_up_u = u_cur + max(0, 60 - exp_max_eff);
                                if (u_cur < 0 && exp_min_eff + (u_next - u_cur) < -100) {
                                    const int lift_u = min(min(0, u_tile_safe), max_up_u);
                                    u_next           = max(u_next, lift_u);
                                }
                                if (u_next > u_cur) {
                                    u_next = min(u_next, max_up_u);
                                } else if (u_next < u_cur && exp_min_eff + (u_next - u_cur) < -120) {
                                    const int keep_u =
                                        min(min(0, u_tile_safe), u_cur - max(0, exp_min_eff + 120));
                                    u_next = max(u_next, keep_u);
                                }
                            }
                            if (any_nonfin || exp_max_eff + max(0, u_next - u_cur) > 60) o_huge = true;
                        }

                        const int shift = u_next - u_cur;
                        if (__builtin_expect(shift == 0 && !any_al_tiny, true)) {
                            if (any_al_lt1) {
#pragma unroll
                                for (int b = 0; b < 8; ++b) {
#pragma unroll
                                    for (int e = 0; e < 8; ++e) o[b][e] *= (e & 2) ? al_b : al_a;
                                }
                            }
                        } else {
                            // Combine log2_al and integer shift BEFORE exp2, splitting wide factors
                            // monotonically across 3 normal FP32 multipliers (zero premature underflow).
                            float ma0, ma1, ma2;
                            float mb0, mb1, mb2;
                            split_exp2_3(log2_al_a + float(shift), ma0, ma1, ma2);
                            split_exp2_3(log2_al_b + float(shift), mb0, mb1, mb2);
#pragma unroll
                            for (int b = 0; b < 8; ++b) {
#pragma unroll
                                for (int e = 0; e < 8; ++e) {
                                    if (e & 2)
                                        o[b][e] = ((o[b][e] * mb0) * mb1) * mb2;
                                    else
                                        o[b][e] = ((o[b][e] * ma0) * ma1) * ma2;
                                }
                            }
                        }
                    }
                    u_cur        = u_next;
                    first_active = false;
                    du_tile      = u_next - u_tile;

                    if (may_u_clamp &&
                        __any_sync(0xffffffffu, u_next != u_pred || sub_k_mask != 0u) != 0) {
                        force_full_fp32 = true;
                    }
                    if (tile_wide ||
                        (ran_eff_scan ? (eff_max > -9000 && eff_max + u_next > 40)
                                      : (my_max >= 0 && my_max - 118 + u_next > 40))) {
                        o_huge = true;
                    }
                    o_huge = __any_sync(0xffffffffu, o_huge) != 0;
                    if (force_full_fp32) run_hmma = false;
                }

                if (__builtin_expect(run_hmma, true)) {
                    if (__builtin_expect(any_boost, false)) {
                        const float up_a = __uint_as_float(unsigned(boost_a + 127) << 23);
                        const float up_b = __uint_as_float(unsigned(boost_b + 127) << 23);
#pragma unroll
                        for (int b = 0; b < 8; ++b)
#pragma unroll
                            for (int e = 0; e < 8; ++e) o[b][e] *= (e & 2) ? up_b : up_a;
                    }
                    const unsigned* sp_warp = s.sp16 + warp * 64;
                    const uint4 pa0         = *reinterpret_cast<const uint4*>(sp_warp + pos * 8);
                    const uint4 pa1         = *reinterpret_cast<const uint4*>(sp_warp + pos * 8 + 4);
                    const unsigned a_frag[4][2]{
                        {pa0.x, pa0.y}, {pa0.z, pa0.w}, {pa1.x, pa1.y}, {pa1.z, pa1.w}};
                    const __half2 pk2 =
                        __float2half2_rn(__uint_as_float(unsigned(du_tile + 127) << 23));
                    const __half* vs_row = s.vs_h16[t & 1][k_half];
                    __half2 vq_st[4];
#pragma unroll
                    for (int st = 0; st < 4; ++st) {
                        vq_st[st] = __hmul2(__half2half2(vs_row[(lane & 3) + 4 * st]), pk2);
                    }

                    // PV: 8 dim blocks x 4 key steps = 32 row.row HMMA (0-way bank conflict).
#pragma unroll
                    for (int bh = 0; bh < 4; ++bh) {
                        unsigned vcode[8];
#pragma unroll
                        for (int bi = 0; bi < 2; ++bi) {
                            const auto* vb = vbase + (((2 * bh + bi) * 8) ^ vflip);
#pragma unroll
                            for (int st = 0; st < 4; ++st) {
                                vcode[4 * bi + st] =
                                    *reinterpret_cast<const unsigned*>(vb + st * (4 * KvLd));
                            }
                        }
                        unsigned vlo[8], vhi[8];
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            fp8_u32_to_half2_u32(vcode[j], vlo[j], vhi[j]);
                            const __half2 sc = vq_st[j & 3];
                            const __half2 l2 = __hmul2(*reinterpret_cast<const __half2*>(&vlo[j]), sc);
                            const __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&vhi[j]), sc);
                            vlo[j]           = *reinterpret_cast<const unsigned*>(&l2);
                            vhi[j]           = *reinterpret_cast<const unsigned*>(&h2);
                        }
#pragma unroll
                        for (int bi = 0; bi < 2; ++bi) {
#pragma unroll
                            for (int st = 0; st < 4; ++st) {
                                volta_qpn_mma_rr(o[2 * bh + bi], a_frag[st][0], a_frag[st][1],
                                                 vlo[4 * bi + st], vhi[4 * bi + st]);
                            }
                        }
                    }

                    if (__builtin_expect(any_boost, false)) {
                        const float dn_a = __uint_as_float(unsigned(127 - boost_a) << 23);
                        const float dn_b = __uint_as_float(unsigned(127 - boost_b) << 23);
#pragma unroll
                        for (int b = 0; b < 8; ++b)
#pragma unroll
                            for (int e = 0; e < 8; ++e) o[b][e] *= (e & 2) ? dn_b : dn_a;
                    }
                }

                const unsigned fp32_k_mask = force_full_fp32 ? cur_valid : (cur_valid & sub_k_mask);
                if (__builtin_expect(fp32_k_mask != 0u, false)) {
                    // Range-preserving FP32 PV path (full FP32 probabilities + fast 1-factor or
                    // 3-factor V scale; negative sp32 encodes rescued log2 probability <= -120).
                    const int c0           = qp * 64 + (lane & 2);
                    const float* sp32_warp = s.sp32 + warp * 128;
                    const float* sp32_0    = sp32_warp + m0 * 16;
                    const float* sp32_1    = sp32_warp + m1 * 16;
                    unsigned rem           = fp32_k_mask;
#pragma unroll 1
                    while (rem != 0u) {
                        const int k            = __ffs(rem) - 1;
                        rem &= rem - 1u;
                        const float pk0        = sp32_0[k];
                        const float pk1        = sp32_1[k];
                        const std::uint8_t vc  = s.vs_raw[t & 1][k_half][k];
                        if (pk0 == 0.0f && pk1 == 0.0f && vc != 255u) continue;
                        const std::uint8_t* vk = s.bufV + k * KvLd;
                        const int v_exp        = int(vc) - 119 + u_cur;
                        if (__builtin_expect(vc != 255u && !(pk0 < 0.0f) && !(pk1 < 0.0f) &&
                                                 v_exp >= -110 && v_exp <= 110,
                                             true)) {
                            const float vm = __uint_as_float(unsigned(v_exp + 127) << 23);
                            const float s0 = pk0 * vm;
                            const float s1 = pk1 * vm;
                            if (__builtin_expect((pk0 == 0.0f || quad_is_normal_f32(s0)) &&
                                                     (pk1 == 0.0f || quad_is_normal_f32(s1)),
                                                 true)) {
#pragma unroll
                                for (int b = 0; b < 8; ++b) {
                                    const int d0 = c0 + (b ^ k_half) * 8;
                                    add_pv_fp32_block_fast(o[b], s0, s1, vk, d0);
                                }
                                continue;
                            }
                        }
                        // Negative sp32 encodes a rescued log2 probability (l2p <= -138):
                        // combine l2p + (vc - 119 + u_cur) before exp2 to prevent underflow.
                        const auto prep_row = [&](float pk, float& rpk, float& m0, float& m1,
                                                  float& m2) {
                            if (vc == 255u) {
                                rpk = (pk < 0.0f) ? 1.0f : pk;
                                m0  = CUDART_NAN_F;
                                m1  = 1.0f;
                                m2  = 1.0f;
                            } else if (!(pk < 0.0f)) {
                                rpk = pk;
                                split_pow2_3(v_exp, m0, m1, m2);
                            } else {
                                rpk = 1.0f;
                                split_exp2_3(pk + float(v_exp), m0, m1, m2);
                            }
                        };
                        float r0, a0, a1, a2, r1, b0, b1, b2;
                        prep_row(pk0, r0, a0, a1, a2);
                        prep_row(pk1, r1, b0, b1, b2);
#pragma unroll
                        for (int b = 0; b < 8; ++b) {
                            const int d0 = c0 + (b ^ k_half) * 8;
                            add_pv_fp32_block_split(o[b], r0, a0, a1, a2, r1, b0, b1, b2, vk, d0);
                        }
                    }
                }
            }

            if (more) {
                *(reinterpret_cast<uint4*>(s.bufK + r0 * KvLd) + ch) = nk0;
                *(reinterpret_cast<uint4*>(s.bufK + r1 * KvLd) + ch) = nk1;
                pv0   = nv0;
                pv1   = nv1;
                if (warp == 0) deposit_scales_warp0((t + 1) & 1, nks0, nks1, nvs0, nvs1, nvs_ok);
                if (warp == 0 && (t + 2) < num_tiles) resolve_tile(low_tile + t + 2);
                cur_valid = next_valid;
                __syncthreads(); // #2: next K/ks/vs/addr ready & all warps done with bufV.
            }
        }
    }

    const float my_max    = sm_max * scale;
    const float other_max = __shfl_xor_sync(0xffffffffu, my_max, 8);
    const float my_sum    = sm_sum;
    const float other_sum = __shfl_xor_sync(0xffffffffu, my_sum, 8);
    const float maximum[2]{k_half ? other_max : my_max, k_half ? my_max : other_max};
    const float sum[2]{k_half ? other_sum : my_sum, k_half ? my_sum : other_sum};
    const int unscale_exp = -u_cur;

    // CTA-uniform barrier so all 4 warps finish reading s.q before reusing it as epilogue staging.
    __syncthreads();
    float* const ep_warp = reinterpret_cast<float*>(s.q) + warp * 1024;

    if (a.numerator) {
        if (!live) return;
        store_quad_partial(a, q, int(blockIdx.y), first_head, o, first_active, unscale_exp, maximum,
                           sum, m0, m1, qp, k_half, lane, ep_warp);
        return;
    }
    if (warp >= sub_n) return;
    if (!live) {
        for (int i = lane; i < 8 * 128; i += 32) {
            *reinterpret_cast<unsigned*>(a.out + (q * a.query_heads + first_head + i / 128) * 256 +
                                         (i % 128) * 2) = 0u;
        }
        return;
    }
    store_quad_direct(a, q, first_head, o, first_active, unscale_exp, sum, m0, m1, qp, k_half, lane,
                      ep_warp);
}

template <bool Vector, bool Ragged>
__launch_bounds__(64, 1) __global__ void qsa_volta_hmma_fallback_kernel(
    const __grid_constant__ SparseGqaKernelArguments<GeometryQ16, Ragged> a) {
    const int q_local = a.group_query(blockIdx.x);
    if (!a.union_is_fallback(q_local)) return;
    extern __shared__ __align__(16) unsigned char smem[];
    auto& s = *reinterpret_cast<VoltaGqaStorage<64, 2, 1, 32>*>(smem);
    sparse_gqa_volta_hmma_body<64, 2, Vector, false>(a, s, a.begin + q_local,
                                                     a.group_head(blockIdx.x), int(blockIdx.y));
}

template <bool Vector, bool Ragged>
void launch_block_union_volta(SparseGqaKernelArguments<GeometryQ16, Ragged> a, int queries,
                              cudaStream_t stream) {
    const int groups = a.union_rows() ? a.batch * sparse_gqa_union_groups(a.tokens)
                                      : sparse_gqa_union_groups(queries);
    {
        static const bool classify_smem_configured = []() {
            (void)cudaFuncSetAttribute(classify_tiles_quad_volta<true>,
                                       cudaFuncAttributePreferredSharedMemoryCarveout,
                                       cudaSharedmemCarveoutMaxShared);
            (void)cudaFuncSetAttribute(classify_tiles_quad_volta<false>,
                                       cudaFuncAttributePreferredSharedMemoryCarveout,
                                       cudaSharedmemCarveoutMaxShared);
            return true;
        }();
        (void)classify_smem_configured;
        classify_tiles_quad_volta<Ragged><<<groups * 2, 128, 0, stream>>>(a, queries);
    }
    const auto submit_quad = [&]<bool Dense>() {
        constexpr auto kernel = qsa_volta_hmma_quad_kernel<Dense, Vector, Ragged>;
        constexpr int bytes   = int(sizeof(VoltaQuadStorage));
        const int shared      = common::prepare_shared<bytes, kernel, true>();
        kernel<<<dim3(groups * 2, a.splits, 2), 128, shared, stream>>>(a, queries, groups);
    };
    submit_quad.template operator()<true>();
    submit_quad.template operator()<false>();
    {
        constexpr auto kernel = qsa_volta_hmma_fallback_kernel<Vector, Ragged>;
        constexpr int bytes   = int(sizeof(VoltaGqaStorage<64, 2, 1, 32>));
        const int shared      = common::prepare_shared<bytes, kernel, true>();
        kernel<<<dim3(queries * 2, a.splits), 64, shared, stream>>>(a);
    }
    if (a.numerator)
        sparse_gqa_merge_warp_kernel<kFp8Storage, 4, false, true>
            <<<queries * 4, 128, 0, stream>>>(a);
}

template <bool Ragged>
void launch_merge_fp8_q16(SparseGqaKernelArguments<GeometryQ16, Ragged> a, SparseGqaMerge merge,
                          int queries, cudaStream_t stream) {
    switch (merge) {
    case SparseGqaMerge::None:
    case SparseGqaMerge::DimensionPdl:
        return;
    case SparseGqaMerge::Empty:
        sparse_gqa_merge_kernel<kFp8Storage><<<1, 1, 0, stream>>>(a);
        return;
    case SparseGqaMerge::Block:
        sparse_gqa_merge_kernel<kFp8Storage><<<queries * a.query_heads, 128, 0, stream>>>(a);
        return;
    case SparseGqaMerge::Warp4:
        if (queries <= 8) {
            sparse_gqa_merge_warp_kernel<kFp8Storage, 1>
                <<<queries * a.query_heads, 32, 0, stream>>>(a);
        } else if (queries <= 16) {
            sparse_gqa_merge_warp_kernel<kFp8Storage, 2>
                <<<queries * ((a.query_heads + 1) / 2), 64, 0, stream>>>(a);
        } else {
            sparse_gqa_merge_warp_kernel<kFp8Storage, 4>
                <<<queries * ((a.query_heads + 3) / 4), 128, 0, stream>>>(a);
        }
        return;
    case SparseGqaMerge::Warp8:
        sparse_gqa_merge_warp_kernel<kFp8Storage, 8>
            <<<queries * ((a.query_heads + 7) / 8), 256, 0, stream>>>(a);
        return;
    }
}

template <int N, int Warps, bool Vector, bool Prefix, bool Ragged>
void submit_hmma(SparseGqaKernelArguments<GeometryQ16, Ragged> a, int queries,
                 cudaStream_t stream) {
    constexpr int MaxQueries = Prefix ? Warps : 1;
    constexpr int MaxNK      = Prefix ? N : 32;
    constexpr auto kernel    = sparse_gqa_volta_hmma_kernel<N, Warps, Vector, Prefix, Ragged>;
    constexpr int bytes      = int(sizeof(VoltaGqaStorage<N, Warps, MaxQueries, MaxNK>));
    const int shared         = common::prepare_shared<bytes, kernel, true>();
    const int groups         = Prefix ? (queries + Warps - 1) / Warps : queries;
    dim3 grid;
    if constexpr (Ragged && !Prefix) {
        grid = a.adjacent_splits ? dim3(groups * a.kv_heads * a.splits)
                                 : dim3(groups * a.kv_heads, a.splits);
    } else {
        grid = dim3(groups * a.kv_heads, a.splits);
    }
    kernel<<<grid, Warps * 32, shared, stream>>>(a, queries);
}

template <class Arguments>
bool try_launch_impl(Arguments arguments, KvCacheStorage storage, HeadCounts heads,
                     ContextBucket bucket, SparseGqaPlan plan, int queries, bool vector_cache,
                     CudaExecutionView execution) {
    if (storage != kFp8Storage || heads != HeadCounts{16, 2} || plan.key_rows < 32) return false;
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
            launch_block_union_volta<Vec>(a, queries, execution.stream());
        } else if (plan.instance == SparseGqaInstance::FullPrefix) {
            if (plan.key_rows == 32)
                submit_hmma<32, 2, Vec, true>(a, queries, execution.stream());
            else
                submit_hmma<64, 4, Vec, true>(a, queries, execution.stream());
        } else if (plan.key_rows == 32) {
            submit_hmma<32, 1, Vec, false>(a, queries, execution.stream());
        } else {
            submit_hmma<64, 2, Vec, false>(a, queries, execution.stream());
        }
    };
    if (launch_plan.vector_cache)
        dispatch_vec.template operator()<true>();
    else
        dispatch_vec.template operator()<false>();
    launch_merge_fp8_q16(a, launch_plan.merge, queries, execution.stream());
    return true;
}

} // namespace

bool try_launch_sparse_gqa_volta_hmma(SparseGqaArguments a, KvCacheStorage storage,
                                      HeadCounts heads, ContextBucket bucket, SparseGqaPlan plan,
                                      int queries, bool vector_cache,
                                      CudaExecutionView execution) {
    return try_launch_impl(a, storage, heads, bucket, plan, queries, vector_cache, execution);
}

bool try_launch_sparse_gqa_volta_hmma(RaggedSparseGqaArguments a, KvCacheStorage storage,
                                      HeadCounts heads, ContextBucket bucket, SparseGqaPlan plan,
                                      int queries, bool vector_cache,
                                      CudaExecutionView execution) {
    return try_launch_impl(a, storage, heads, bucket, plan, queries, vector_cache, execution);
}

} // namespace ninfer::ops::detail::qsa
