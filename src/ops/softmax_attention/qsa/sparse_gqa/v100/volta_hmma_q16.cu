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

__device__ __forceinline__ float decode_e4m3_f32_scaled256(std::uint8_t b) {
    if ((b & 0x7fu) == 0x7fu) return CUDART_NAN_F;
    const unsigned short h =
        static_cast<unsigned short>(((unsigned(b) & 0x80u) << 8) | ((unsigned(b) & 0x7fu) << 7));
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ __half encode_vs_h16(std::uint8_t code, bool ok, int u_tile) {
    if (!ok) return __ushort_as_half(0u);
    if (code == 255u) return __float2half_rn(CUDART_NAN_F);
    const int e = int(code) - 119 + u_tile;
    if (e < -24) return __ushort_as_half(0u);
    if (e >= -14) return __ushort_as_half(static_cast<unsigned short>((e + 15) << 10));
    return __ushort_as_half(static_cast<unsigned short>(1u << (e + 24)));
}

__device__ __forceinline__ void add_pv_fp32_block(float (&ob)[8], float pk0, float pk1,
                                                  const std::uint8_t* vk, int d0, float m0,
                                                  float m1, float m2) {
    const float v0x = decode_e4m3_f32_scaled256(vk[d0 + 0]) * m0;
    const float v0y = decode_e4m3_f32_scaled256(vk[d0 + 1]) * m0;
    const float v4x = decode_e4m3_f32_scaled256(vk[d0 + 4]) * m0;
    const float v4y = decode_e4m3_f32_scaled256(vk[d0 + 5]) * m0;
    ob[0] += ((pk0 * v0x) * m1) * m2;
    ob[1] += ((pk0 * v0y) * m1) * m2;
    ob[4] += ((pk0 * v4x) * m1) * m2;
    ob[5] += ((pk0 * v4y) * m1) * m2;
    ob[2] += ((pk1 * v0x) * m1) * m2;
    ob[3] += ((pk1 * v0y) * m1) * m2;
    ob[6] += ((pk1 * v4x) * m1) * m2;
    ob[7] += ((pk1 * v4y) * m1) * m2;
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
            unsigned slot = (unsigned(id) * 2654435761u) >> 20;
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
    alignas(16) unsigned sp16[Warps * 8 * 8];          //  1,024 B
    alignas(16) float sp32[Warps * 8 * 16];            //  2,048 B (full-precision P for FP32 PV)
    alignas(16) float ks[N][2];                        //    128 B
    alignas(16) __half vs_h16[2][2][N];                //    128 B ([buf][group][key] pre-scaled FP16)
    alignas(16) std::uint8_t vs_raw[2][2][N];          //     64 B ([buf][group][key] raw UE8M0)
    alignas(16) std::uint8_t ks_code[N][2];            //     32 B (raw UE8M0 for code >= 247 path)
    alignas(16) int u_tile[2][2];                      //     16 B ([buf][group] tile exponent)
    alignas(16) std::uint8_t vs_spread[2][2];          //      4 B (max_vs - min_vs, or 255 on NaN)
    alignas(16) unsigned ks_high;                      //      4 B (1 if any K scale code >= 247)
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
    int m1, int qp, int k_half, int lane) {
    const int h0 = first_head + m0;
    const int h1 = first_head + m1;
    const int c0 = qp * 64 + (lane & 2);
    if (first_active) {
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const int d0 = c0 + (b ^ k_half) * 8;
            const int d4 = d0 + 4;
            sparse_gqa_store(a, q, h0, d0, 0.0f, 0.0f);
            sparse_gqa_store(a, q, h0, d4, 0.0f, 0.0f);
            sparse_gqa_store(a, q, h1, d0, 0.0f, 0.0f);
            sparse_gqa_store(a, q, h1, d4, 0.0f, 0.0f);
        }
        return;
    }
    const float inv0 = sum[0] > 0.0f ? __frcp_rn(sum[0]) : 0.0f;
    const float inv1 = sum[1] > 0.0f ? __frcp_rn(sum[1]) : 0.0f;
    bool fast_ok     = (unscale_exp >= -110 && unscale_exp <= 110);
    float s0 = 0.0f, s1 = 0.0f;
    if (fast_ok) {
        const float unscale = __uint_as_float(unsigned(unscale_exp + 127) << 23);
        s0                  = unscale * inv0;
        s1                  = unscale * inv1;
        fast_ok             = (sum[0] <= 0.0f || quad_is_normal_f32(s0)) &&
                              (sum[1] <= 0.0f || quad_is_normal_f32(s1));
    }
    if (__builtin_expect(fast_ok, true)) {
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const int d0 = c0 + (b ^ k_half) * 8;
            const int d4 = d0 + 4;
            sparse_gqa_store(a, q, h0, d0, acc[b][0] * s0, acc[b][1] * s0);
            sparse_gqa_store(a, q, h0, d4, acc[b][4] * s0, acc[b][5] * s0);
            sparse_gqa_store(a, q, h1, d0, acc[b][2] * s1, acc[b][3] * s1);
            sparse_gqa_store(a, q, h1, d4, acc[b][6] * s1, acc[b][7] * s1);
        }
    } else {
        const int s0_exp = unscale_exp / 2;
        const int s1_exp = unscale_exp - s0_exp;
        const float um0  = __uint_as_float(unsigned(s0_exp + 127) << 23);
        const float um1  = __uint_as_float(unsigned(s1_exp + 127) << 23);
        const float f0   = inv0 * um0;
        const float f1   = inv1 * um0;
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const int d0 = c0 + (b ^ k_half) * 8;
            const int d4 = d0 + 4;
            sparse_gqa_store(a, q, h0, d0, (acc[b][0] * f0) * um1, (acc[b][1] * f0) * um1);
            sparse_gqa_store(a, q, h0, d4, (acc[b][4] * f0) * um1, (acc[b][5] * f0) * um1);
            sparse_gqa_store(a, q, h1, d0, (acc[b][2] * f1) * um1, (acc[b][3] * f1) * um1);
            sparse_gqa_store(a, q, h1, d4, (acc[b][6] * f1) * um1, (acc[b][7] * f1) * um1);
        }
    }
}

template <bool Ragged>
__device__ __forceinline__ void store_quad_partial(
    const SparseGqaKernelArguments<GeometryQ16, Ragged>& a, std::int64_t q, int split,
    int first_head, const float (&acc)[8][8], bool first_active, int unscale_exp,
    const float (&maximum)[2], const float (&sum)[2], int m0, int m1, int qp, int k_half,
    int lane) {
    const auto r0 = a.partial_row(q, split, first_head + m0);
    const auto r1 = a.partial_row(q, split, first_head + m1);
    const int c0  = qp * 64 + (lane & 2);
    if (qp == 0 && (lane & 2) == 0) {
        a.maximum[r0] = maximum[0];
        a.sum[r0]     = sum[0];
        a.maximum[r1] = maximum[1];
        a.sum[r1]     = sum[1];
    }
    if (first_active) {
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const int d0 = c0 + (b ^ k_half) * 8;
            const int d4 = d0 + 4;
            common::store_vec(a.numerator + r0 * 256 + d0, make_float2(0.0f, 0.0f));
            common::store_vec(a.numerator + r0 * 256 + d4, make_float2(0.0f, 0.0f));
            common::store_vec(a.numerator + r1 * 256 + d0, make_float2(0.0f, 0.0f));
            common::store_vec(a.numerator + r1 * 256 + d4, make_float2(0.0f, 0.0f));
        }
    } else if (__builtin_expect(unscale_exp >= -120 && unscale_exp <= 120, true)) {
        const float unscale = __uint_as_float(unsigned(unscale_exp + 127) << 23);
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const int d0 = c0 + (b ^ k_half) * 8;
            const int d4 = d0 + 4;
            common::store_vec(a.numerator + r0 * 256 + d0,
                              make_float2(acc[b][0] * unscale, acc[b][1] * unscale));
            common::store_vec(a.numerator + r0 * 256 + d4,
                              make_float2(acc[b][4] * unscale, acc[b][5] * unscale));
            common::store_vec(a.numerator + r1 * 256 + d0,
                              make_float2(acc[b][2] * unscale, acc[b][3] * unscale));
            common::store_vec(a.numerator + r1 * 256 + d4,
                              make_float2(acc[b][6] * unscale, acc[b][7] * unscale));
        }
    } else {
        float um0, um1;
        split_pow2_2(unscale_exp, um0, um1);
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const int d0 = c0 + (b ^ k_half) * 8;
            const int d4 = d0 + 4;
            common::store_vec(a.numerator + r0 * 256 + d0,
                              make_float2((acc[b][0] * um0) * um1, (acc[b][1] * um0) * um1));
            common::store_vec(a.numerator + r0 * 256 + d4,
                              make_float2((acc[b][4] * um0) * um1, (acc[b][5] * um0) * um1));
            common::store_vec(a.numerator + r1 * 256 + d0,
                              make_float2((acc[b][2] * um0) * um1, (acc[b][3] * um0) * um1));
            common::store_vec(a.numerator + r1 * 256 + d4,
                              make_float2((acc[b][6] * um0) * um1, (acc[b][7] * um0) * um1));
        }
    }
}

// 4-query Quad HMMA kernel (4 warps = 128 threads, N = 16 keys, 26.5 KiB SMEM -> 3 CTAs/SM):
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

    // Load & Hadamard-rotate all 4 queries into s.q (already ends with __syncthreads()).
    sparse_gqa_prepare_query<kFp8Storage, Warps, Warps, 8, 8>(a, first, last, head, s.q, active);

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
        const unsigned k_hi = __ballot_sync(0xffffffffu, lane < 16 && ok && (ks0 >= 247u || ks1 >= 247u));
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
            s.ks[sr][0] =
                (ok && ks0 <= 246u) ? __uint_as_float(unsigned(int(ks0) + 8) << 23) : 0.0f;
            s.ks[sr][1] =
                (ok && ks1 <= 246u) ? __uint_as_float(unsigned(int(ks1) + 8) << 23) : 0.0f;
            if (lane == 0) s.ks_high = (k_hi != 0u) ? 1u : 0u;
        } else {
            const int u0               = mv0 >= 0 ? (131 - mv0) : kKeepExponent;
            const int u1               = mv1 >= 0 ? (131 - mv1) : kKeepExponent;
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

    constexpr float scale = common::kLog2E / 16;
    float o[8][8]{};
    OnlineSoftmaxRow state_my;
    int u_cur         = 0;
    bool first_active = true;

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
            bool tile_has_prob = true;
            unsigned p_nz_mask = 0u;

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

                // Apply UE8M0 group scale once per key; avoid 2^128 overflow for code >= 247.
                if (__builtin_expect(s.ks_high == 0u, true)) {
#pragma unroll
                    for (int kq = 0; kq < 4; ++kq) {
                        const int key  = key_half * 8 + col_a + (kq & 1) + 4 * (kq >> 1);
                        const float sc = s.ks[key][k_half];
                        const int e0   = (kq & 1) + 4 * (kq >> 1);
                        score[e0] *= sc;
                        score[e0 + 2] *= sc;
                    }
                } else {
#pragma unroll
                    for (int kq = 0; kq < 4; ++kq) {
                        const int key         = key_half * 8 + col_a + (kq & 1) + 4 * (kq >> 1);
                        const std::uint8_t kc = s.ks_code[key][k_half];
                        const int e0          = (kq & 1) + 4 * (kq >> 1);
                        if (kc == 255u) {
                            score[e0] *= CUDART_NAN_F;
                            score[e0 + 2] *= CUDART_NAN_F;
                        } else {
                            float km0, km1;
                            split_pow2_2(int(kc) - 119, km0, km1);
                            score[e0]     = (score[e0] * km0) * km1;
                            score[e0 + 2] = (score[e0 + 2] * km0) * km1;
                        }
                    }
                }

                // Combine k_half=0 and k_half=1 across lane ^ 8: every lane owns 4 keys of head sm_row.
                float kept[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int e      = (j & 1) + 4 * (j >> 1);
                    const float mine = k_half ? score[e + 2] : score[e];
                    const float send = k_half ? score[e] : score[e + 2];
                    kept[j]          = mine + __shfl_xor_sync(0xffffffffu, send, 8);
                }

                // All-32-lane register-only online softmax.
                const unsigned mv = cur_valid >> sm_k0;
                const float s0    = (mv & 1u) ? kept[0] : -CUDART_INF_F;
                const float s1    = (mv & 2u) ? kept[1] : -CUDART_INF_F;
                const float s2    = (mv & 16u) ? kept[2] : -CUDART_INF_F;
                const float s3    = (mv & 32u) ? kept[3] : -CUDART_INF_F;
                float bm          = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
                bm                = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
                bm                = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 4));
                const float my_al = state_my.update<true>(bm, scale);
                const float p0    = state_my.probability(s0, scale);
                const float p1    = state_my.probability(s1, scale);
                const float p2    = state_my.probability(s2, scale);
                const float p3    = state_my.probability(s3, scale);
                float bl          = (p0 + p1) + (p2 + p3);
                bl += __shfl_xor_sync(0xffffffffu, bl, 2);
                bl += __shfl_xor_sync(0xffffffffu, bl, 4);
                state_my.accumulate(my_al, bl);

                const float other_al = __shfl_xor_sync(0xffffffffu, my_al, 8);
                al_a                 = k_half ? other_al : my_al;
                al_b                 = k_half ? my_al : other_al;
                tile_has_prob =
                    __any_sync(0xffffffffu, !(bl == 0.0f) || al_a != 1.0f || al_b != 1.0f) != 0;

                unsigned* sp_warp                 = s.sp16 + warp * 64;
                sp_warp[sm_row * 8 + sm_h2_0]     = common::pack_f16x2(p0, p1);
                sp_warp[sm_row * 8 + sm_h2_0 + 2] = common::pack_f16x2(p2, p3);

                // Sound superset of (tile_wide || use_fp32_pv): skip sp32 stores & p_nz shuffles on fast path.
                const int cur_sp  = int(s.vs_spread[t & 1][k_half]);
                const int cur_usl = s.u_tile[t & 1][k_half];
                const int cur_du =
                    (!first_active && cur_usl != kKeepExponent) ? (cur_usl - u_cur) : 0;
                const bool may_fp32 =
                    __any_sync(0xffffffffu, cur_sp > 9 || cur_du < -3 || cur_du > 3 ||
                                                (!first_active && u_cur < 0)) != 0;
                if (__builtin_expect(may_fp32, false)) {
                    unsigned my_pnz = (!(p0 == 0.0f) ? (1u << sm_k0) : 0u) |
                                      (!(p1 == 0.0f) ? (2u << sm_k0) : 0u) |
                                      (!(p2 == 0.0f) ? (16u << sm_k0) : 0u) |
                                      (!(p3 == 0.0f) ? (32u << sm_k0) : 0u);
                    my_pnz |= __shfl_xor_sync(0xffffffffu, my_pnz, 1);
                    my_pnz |= __shfl_xor_sync(0xffffffffu, my_pnz, 2);
                    my_pnz |= __shfl_xor_sync(0xffffffffu, my_pnz, 4);
                    my_pnz |= __shfl_xor_sync(0xffffffffu, my_pnz, 8);
                    my_pnz |= __shfl_xor_sync(0xffffffffu, my_pnz, 16);
                    p_nz_mask                          = my_pnz;
                    float* sp32_warp                   = s.sp32 + warp * 128;
                    sp32_warp[sm_row * 16 + sm_k0]     = p0;
                    sp32_warp[sm_row * 16 + sm_k0 + 1] = p1;
                    sp32_warp[sm_row * 16 + sm_k0 + 4] = p2;
                    sp32_warp[sm_row * 16 + sm_k0 + 5] = p3;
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
                const int tile_spread = int(s.vs_spread[t & 1][k_half]);
                const bool tile_wide  = (tile_spread > 12);
                int my_max            = -1;
                int u_tile;
                if (__builtin_expect(!tile_wide, true)) {
                    const int u_slot = s.u_tile[t & 1][k_half];
                    if (u_slot == kKeepExponent) {
                        u_tile = u_cur;
                    } else {
                        u_tile = u_slot;
                        my_max = 131 - u_slot;
                    }
                } else {
                    const unsigned scan_mask =
                        (cur_valid & p_nz_mask) != 0u ? (cur_valid & p_nz_mask) : cur_valid;
                    int my_min = 256;
#pragma unroll
                    for (int k = 0; k < N; ++k) {
                        if ((scan_mask >> k) & 1u) {
                            const int vc = int(s.vs_raw[t & 1][k_half][k]);
                            if (vc != 255) {
                                my_max = max(my_max, vc);
                                my_min = min(my_min, vc);
                            }
                        }
                    }
                    if (my_max < 0) {
                        u_tile = u_cur;
                    } else if (my_max - my_min <= 40) {
                        u_tile = 131 - my_max;
                    } else {
                        const int mid = (my_max + my_min) >> 1;
                        u_tile        = min(230 - my_max, max(-120, min(120, 127 - mid)));
                    }
                }

                int u_next               = u_tile;
                const unsigned half_mask = k_half ? 0xff00ff00u : 0x00ff00ffu;
                if (!first_active) {
                    const int du          = u_tile - u_cur;
                    const bool any_al_lt1 = __any_sync(half_mask, al_a != 1.0f || al_b != 1.0f) != 0;
                    const bool need_guard = (du < -3 || du > 3) || (u_cur < 0 && any_al_lt1);
                    if (__builtin_expect(!need_guard, true)) {
                        u_next = u_cur;
                    } else {
                        // Compute effective exponent range of (o * al) without multiplying o * al first,
                        // preventing premature underflow when u_cur < 0 or du > 3.
                        float o_max_a = 0.0f, o_max_b = 0.0f;
                        float o_min_a = CUDART_INF_F, o_min_b = CUDART_INF_F;
                        bool nonfin = !isfinite(al_a) || !isfinite(al_b);
#pragma unroll
                        for (int b = 0; b < 8; ++b) {
#pragma unroll
                            for (int e = 0; e < 8; ++e) {
                                const float v = fabsf(o[b][e]);
                                if (!isfinite(v)) {
                                    nonfin = true;
                                } else if (v > 0.0f) {
                                    if (e & 2) {
                                        o_max_b = fmaxf(o_max_b, v);
                                        o_min_b = fminf(o_min_b, v);
                                    } else {
                                        o_max_a = fmaxf(o_max_a, v);
                                        o_min_a = fminf(o_min_a, v);
                                    }
                                }
                            }
                        }
                        int exp_max_eff = -10000;
                        int exp_min_eff = 10000;
                        if (!nonfin) {
                            if (o_max_a > 0.0f && al_a > 0.0f) {
                                const int ea = fast_ilogb_plus1(al_a);
                                exp_max_eff  = max(exp_max_eff, fast_ilogb_plus1(o_max_a) + ea);
                                exp_min_eff  = min(exp_min_eff, fast_ilogb_plus1(o_min_a) + ea);
                            }
                            if (o_max_b > 0.0f && al_b > 0.0f) {
                                const int eb = fast_ilogb_plus1(al_b);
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

                        const int u_tile_safe = (my_max >= 0) ? (230 - my_max) : 120;
                        if (any_nonfin) {
                            u_next = u_cur;
                        } else if (exp_max_eff <= -9000) {
                            u_next = (du < -3 && !tile_has_prob) ? u_cur : u_tile;
                        } else {
                            u_next = (du >= -3 && du <= 3) || (du < -3 && !tile_has_prob) ? u_cur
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
                    }

                    const int shift = u_next - u_cur;
                    if (__builtin_expect(shift == 0, true)) {
                        if (any_al_lt1) {
#pragma unroll
                            for (int b = 0; b < 8; ++b) {
#pragma unroll
                                for (int e = 0; e < 8; ++e) o[b][e] *= (e & 2) ? al_b : al_a;
                            }
                        }
                    } else if (shift > 0) {
                        // Absorb upward shift into small al first so o * al cannot underflow prematurely.
                        const auto prep_up = [&](float al, float& al_s, float& m0, float& m1,
                                                 float& m2) {
                            if (al > 0.0f && isfinite(al)) {
                                const int s_al = min(shift, max(0, -fast_ilogb_plus1(al)));
                                float a0, a1;
                                split_pow2_2(s_al, a0, a1);
                                al_s = (al * a0) * a1;
                                split_pow2_3(shift - s_al, m0, m1, m2);
                            } else {
                                al_s = al;
                                split_pow2_3(shift, m0, m1, m2);
                            }
                        };
                        float ala_s, ma0, ma1, ma2;
                        float alb_s, mb0, mb1, mb2;
                        prep_up(al_a, ala_s, ma0, ma1, ma2);
                        prep_up(al_b, alb_s, mb0, mb1, mb2);
#pragma unroll
                        for (int b = 0; b < 8; ++b) {
#pragma unroll
                            for (int e = 0; e < 8; ++e) {
                                if (e & 2)
                                    o[b][e] = (((o[b][e] * alb_s) * mb0) * mb1) * mb2;
                                else
                                    o[b][e] = (((o[b][e] * ala_s) * ma0) * ma1) * ma2;
                            }
                        }
                    } else {
                        float sm0, sm1, sm2;
                        split_pow2_3(shift, sm0, sm1, sm2);
#pragma unroll
                        for (int b = 0; b < 8; ++b) {
#pragma unroll
                            for (int e = 0; e < 8; ++e) {
                                o[b][e] = (((o[b][e] * ((e & 2) ? al_b : al_a)) * sm0) * sm1) * sm2;
                            }
                        }
                    }
                }
                u_cur        = u_next;
                first_active = false;

                // FP16 PV fast path requires 1.0 <= pk2 * vs_h16 <= 32768.0 (zero P*V underflow/overflow).
                const int du_tile      = u_next - u_tile;
                const bool use_fp32_pv = __any_sync(0xffffffffu, tile_wide || du_tile < -3 ||
                                                                     du_tile > 3 ||
                                                                     tile_spread > 12 + du_tile) !=
                                         0;
                const unsigned* sp_warp = s.sp16 + warp * 64;

                if (__builtin_expect(!use_fp32_pv, true)) {
                    // Branchless FP16 probability * pre-scaled FP16 v_scale (exact power-of-two scale).
                    const uint4 pa0 = *reinterpret_cast<const uint4*>(sp_warp + pos * 8);
                    const uint4 pa1 = *reinterpret_cast<const uint4*>(sp_warp + pos * 8 + 4);
                    const unsigned pa[8]{pa0.x, pa0.y, pa0.z, pa0.w, pa1.x, pa1.y, pa1.z, pa1.w};
                    const uint4 vq0 = *reinterpret_cast<const uint4*>(s.vs_h16[t & 1][k_half]);
                    const uint4 vq1 = *reinterpret_cast<const uint4*>(s.vs_h16[t & 1][k_half] + 8);
                    const unsigned vq[8]{vq0.x, vq0.y, vq0.z, vq0.w, vq1.x, vq1.y, vq1.z, vq1.w};
                    const __half2 pk2 =
                        __float2half2_rn(__uint_as_float(unsigned(du_tile + 127) << 23));
                    unsigned a_frag[4][2];
#pragma unroll
                    for (int h2 = 0; h2 < 8; ++h2) {
                        const __half2 av =
                            __hmul2(*reinterpret_cast<const __half2*>(&pa[h2]),
                                    __hmul2(pk2, *reinterpret_cast<const __half2*>(&vq[h2])));
                        a_frag[h2 >> 1][h2 & 1] = *reinterpret_cast<const unsigned*>(&av);
                    }

                    // PV: 8 dim blocks x 4 key steps = 32 row.row HMMA (0-way bank conflict via vflip).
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
                        for (int j = 0; j < 8; ++j) fp8_u32_to_half2_u32(vcode[j], vlo[j], vhi[j]);
#pragma unroll
                        for (int bi = 0; bi < 2; ++bi) {
#pragma unroll
                            for (int st = 0; st < 4; ++st) {
                                volta_qpn_mma_rr(o[2 * bh + bi], a_frag[st][0], a_frag[st][1],
                                                 vlo[4 * bi + st], vhi[4 * bi + st]);
                            }
                        }
                    }
                } else {
                    // Range-preserving FP32 PV path (full FP32 probabilities + 3-factor V scale).
                    const int c0           = qp * 64 + (lane & 2);
                    const float* sp32_warp = s.sp32 + warp * 128;
                    const float* sp32_0    = sp32_warp + m0 * 16;
                    const float* sp32_1    = sp32_warp + m1 * 16;
#pragma unroll 1
                    for (int k = 0; k < N; ++k) {
                        if (!((cur_valid >> k) & 1u)) continue;
                        const float pk0       = sp32_0[k];
                        const float pk1       = sp32_1[k];
                        const std::uint8_t vc = s.vs_raw[t & 1][k_half][k];
                        float vm0 = CUDART_NAN_F, vm1 = 1.0f, vm2 = 1.0f;
                        if (vc != 255u) split_pow2_3(int(vc) - 119 + u_cur, vm0, vm1, vm2);
                        const std::uint8_t* vk = s.bufV + k * KvLd;
#pragma unroll
                        for (int b = 0; b < 8; ++b) {
                            const int d0 = c0 + (b ^ k_half) * 8;
                            add_pv_fp32_block(o[b], pk0, pk1, vk, d0, vm0, vm1, vm2);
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

    const float my_max    = state_my.maximum * scale;
    const float other_max = __shfl_xor_sync(0xffffffffu, my_max, 8);
    const float my_sum    = state_my.sum;
    const float other_sum = __shfl_xor_sync(0xffffffffu, my_sum, 8);
    const float maximum[2]{k_half ? other_max : my_max, k_half ? my_max : other_max};
    const float sum[2]{k_half ? other_sum : my_sum, k_half ? my_sum : other_sum};
    const int unscale_exp = -u_cur;

    if (a.numerator) {
        if (!live) return;
        store_quad_partial(a, q, int(blockIdx.y), first_head, o, first_active, unscale_exp, maximum,
                           sum, m0, m1, qp, k_half, lane);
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
    store_quad_direct(a, q, first_head, o, first_active, unscale_exp, sum, m0, m1, qp, k_half,
                      lane);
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
