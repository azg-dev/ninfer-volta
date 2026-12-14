#pragma once

#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/volta_quadpair.cuh"
#include "ops/common/numeric/convert.cuh"
#include "ops/softmax_attention/qsa/indexer/arguments.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::detail::qsa {

// Zero-padding bank-conflict-free swizzle for 16-byte (8-half) chunks of a 128-half row.
// Maps the 8 rows loaded by any LDS.128 phase of Volta m8n8k4 ({0..3, 8..11}, etc.) onto
// all 8 distinct 16-byte SMEM bank groups while keeping sequential row writes conflict-free.
__device__ __forceinline__ int indexer_v100_swizzle_chunk(int row, int chunk) {
    return chunk ^ ((row & 3) | (((row >> 3) & 1) << 2));
}

template <int QueryTile>
inline constexpr std::size_t kIndexerV100HmmaSmemBytes =
    (std::size_t(kIndexerStageKeys<kIndexHeadDim>) + std::size_t(QueryTile) * kIndexHeads) *
    kIndexHeadDim * sizeof(half);

__device__ __forceinline__ void indexer_v100_bf16x8_to_f16x8_scaled16(uint4 raw, half* dst,
                                                                      unsigned& bad_flag,
                                                                      unsigned& max_mag,
                                                                      unsigned& any_tiny) {
    const unsigned words[4]{raw.x, raw.y, raw.z, raw.w};
    __align__(16) half2 h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned lo = words[j] & 0x7fffu;
        const unsigned hi = (words[j] >> 16) & 0x7fffu;
        const unsigned mx = max(lo, hi);
        max_mag           = max(max_mag, mx);
        // Scale by 16 (2^4): exact in FP16 for nonzero BF16 in [2^-21, 2^12) = [0x3500, 0x4580).
        if (mx >= 0x4580u) bad_flag = 1u;
        if ((lo != 0u && lo < 0x3500u) || (hi != 0u && hi < 0x3500u)) any_tiny = 1u;
        const float2 f = common::bf16x2_bits_to_float2(words[j]);
        h[j]           = __floats2half2_rn(f.x * 16.0f, f.y * 16.0f);
    }
    common::store_vec(dst, *reinterpret_cast<const uint4*>(h));
}

__device__ __forceinline__ float indexer_v100_fp32_score(const __nv_bfloat16* q_tok,
                                                         const __nv_bfloat16* k_row) {
    float dot[kIndexHeads]{};
#pragma unroll 1
    for (int d = 0; d < kIndexHeadDim; d += 8) {
        const uint4 kv = common::load_ldg<uint4>(k_row + d);
        const float2 k0 = common::bf16x2_bits_to_float2(kv.x);
        const float2 k1 = common::bf16x2_bits_to_float2(kv.y);
        const float2 k2 = common::bf16x2_bits_to_float2(kv.z);
        const float2 k3 = common::bf16x2_bits_to_float2(kv.w);
#pragma unroll
        for (int h = 0; h < kIndexHeads; ++h) {
            const uint4 qv = common::load_ldg<uint4>(q_tok + h * kIndexHeadDim + d);
            const float2 q0 = common::bf16x2_bits_to_float2(qv.x);
            const float2 q1 = common::bf16x2_bits_to_float2(qv.y);
            const float2 q2 = common::bf16x2_bits_to_float2(qv.z);
            const float2 q3 = common::bf16x2_bits_to_float2(qv.w);
            float s         = dot[h];
            s               = fmaf(q0.x, k0.x, s);
            s               = fmaf(q0.y, k0.y, s);
            s               = fmaf(q1.x, k1.x, s);
            s               = fmaf(q1.y, k1.y, s);
            s               = fmaf(q2.x, k2.x, s);
            s               = fmaf(q2.y, k2.y, s);
            s               = fmaf(q3.x, k3.x, s);
            s               = fmaf(q3.y, k3.y, s);
            dot[h]          = s;
        }
    }
    float total = 0.0f;
#pragma unroll
    for (int h = 0; h < kIndexHeads; ++h) total += fmaxf(dot[h], 0.0f);
    return total;
}

// Native Volta sm_70 HMMA (mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32) QSA indexer scorer.
// - Each quadpair multiplies 2 queries x 4 heads (8 A-rows) against 8 keys (8 B-cols), so one
//   warp scores 2 queries against 32 keys per m8n8k4 step with 1-tile-ahead register prefetch of K.
// - Exact 4-head ReLU reduction finishes with a single __shfl_xor_sync(..., 1).
// - Preserves full BF16 range via zero-cost exponent tracking + FP32 tile fallback.
template <int QueryTile, bool Vector, int Threads, class Arguments, class Store>
__device__ __forceinline__ void
indexer_score_tile_v100_hmma(const Arguments& a, int b, int start, int first_key, int key_end,
                             int key_stride, half* smem_base, Store store) {
    static_assert(kIndexHeads == 4 && kIndexHeadDim == 128);
    static_assert(QueryTile == 4 || QueryTile == 8 || QueryTile == 16 || QueryTile == 32);
    static_assert(Threads == 128 || Threads == 256);

    constexpr int KeyTile      = kIndexerStageKeys<kIndexHeadDim>; // 64
    constexpr int Chunks       = kIndexHeadDim / 8;                // 16
    constexpr int Warps        = Threads / 32;
    constexpr int QPairs       = QueryTile / 2;
    constexpr bool SplitKeys   = QPairs < Warps;
    constexpr int KeySplits    = SplitKeys ? 2 : 1;
    constexpr int WarpQPairs   = SplitKeys ? 1 : (QPairs / Warps);
    constexpr int WarpKeyHalves = SplitKeys ? 1 : 2;
    constexpr int KLoadPerThr  = (KeyTile * Chunks) / Threads; // 4 (256T) or 8 (128T)
    static_assert((KeyTile * Chunks) % Threads == 0);
    static_assert(SplitKeys || (QPairs % Warps == 0));

    half* k_s = smem_base;
    half* q_s = smem_base + KeyTile * kIndexHeadDim;

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qp   = (lane >> 2) & 3;
    const int r    = (lane & 3) + ((lane >> 4) << 2);

    const bool hmma_active = !SplitKeys || (warp < QPairs * KeySplits);
    const int warp_qp0     = SplitKeys ? (warp / KeySplits) : (warp * WarpQPairs);
    const int warp_kh0     = SplitKeys ? (warp % KeySplits) : 0;

    int tile_end = min(a.width, start + QueryTile);
    if constexpr (!Arguments::ragged) tile_end = min(tile_end, a.valid[b] - a.begin);

    for (int q0 = start; q0 < tile_end;) {
        const int segment = indexer_segment(a, q0, b);
        int end           = tile_end;
        if constexpr (Arguments::ragged) end = min(end, a.cu_seqlens[segment + 1] - a.begin);
        const int last   = a.positions[a.column(b * a.width + end - 1)] + 1;
        const int length = min(key_end, last / 4);
        if (last / 4 <= kIndexerSelected || first_key >= length) {
            q0 = end;
            continue;
        }
        const int seg_queries = end - q0;

        // 1. Stage Q [seg_queries * 4, 128] BF16 -> scaled FP16 into q_s once per segment.
        unsigned q_bad = 0u, q_max = 0u, q_tiny = 0u;
        const int total_q_chunks = QueryTile * kIndexHeads * Chunks;
        for (int i = tid; i < total_q_chunks; i += Threads) {
            const int q_row = i / Chunks;
            const int chunk = i % Chunks;
            const int t_rel = q_row >> 2;
            const int t     = q0 + t_rel;
            uint4 raw{0u, 0u, 0u, 0u};
            if (t_rel < seg_queries) {
                const int slot = b * a.width + t;
                const int lim  = (a.positions[a.column(slot)] + 1) / 4;
                if (lim > kIndexerSelected) {
                    const auto* src = a.query + a.column(slot) * kIndexHeads * kIndexHeadDim +
                                      (q_row & 3) * kIndexHeadDim + chunk * 8;
                    raw = common::load_ldg<uint4>(src);
                }
            }
            const int swz = indexer_v100_swizzle_chunk(q_row, chunk);
            indexer_v100_bf16x8_to_f16x8_scaled16(raw, q_s + q_row * kIndexHeadDim + swz * 8,
                                                  q_bad, q_max, q_tiny);
        }
        const bool q_overflow = __syncthreads_or(q_bad != 0u) != 0;
        const bool q_has_tiny = __syncthreads_or(q_tiny != 0u) != 0;
        const bool q_has_norm = __syncthreads_or(q_max >= 0x3d00u) != 0;
        const bool q_fallback = q_overflow || (q_has_tiny && !q_has_norm);

        // Precompute per-warp token slots and causal limits once per segment.
        int w_slot[WarpQPairs];
        int w_limit[WarpQPairs];
        const int tok_lane = (lane >> 4) & 1;
#pragma unroll
        for (int qi = 0; qi < WarpQPairs; ++qi) {
            const int t_rel = (warp_qp0 + qi) * 2 + tok_lane;
            const int t     = q0 + t_rel;
            w_slot[qi]      = b * a.width + t;
            const int full_lim =
                t_rel < seg_queries ? (a.positions[a.column(w_slot[qi])] + 1) / 4 : 0;
            w_limit[qi] = full_lim > kIndexerSelected ? min(full_lim, key_end) : 0;
        }

        const auto load_k_regs = [&](int g0, uint4 (&buf)[KLoadPerThr]) {
#pragma unroll
            for (int u = 0; u < KLoadPerThr; ++u) {
                const int i     = tid + u * Threads;
                const int row   = i / Chunks;
                const int chunk = i % Chunks;
                if (g0 + row >= length) {
                    buf[u] = uint4{0u, 0u, 0u, 0u};
                } else {
                    const auto* src = a.key(segment, g0 + row) + chunk * 8;
                    if constexpr (Vector) {
                        buf[u] = common::load_ldg<uint4>(src);
                    } else {
                        __nv_bfloat16 tmp[8];
#pragma unroll
                        for (int j = 0; j < 8; ++j) tmp[j] = src[j];
                        buf[u] = common::load_vec<uint4>(tmp);
                    }
                }
            }
        };

        // Prefetch first K-tile into registers.
        uint4 k_reg[KLoadPerThr];
        load_k_regs(first_key, k_reg);

#pragma unroll 1
        for (int g0 = first_key; g0 < length; g0 += key_stride) {
            // Convert prefetched K-tile into k_s with range check.
            unsigned k_bad = 0u, k_max = 0u, k_tiny = 0u;
#pragma unroll
            for (int u = 0; u < KLoadPerThr; ++u) {
                const int i     = tid + u * Threads;
                const int row   = i / Chunks;
                const int chunk = i % Chunks;
                const int swz   = indexer_v100_swizzle_chunk(row, chunk);
                indexer_v100_bf16x8_to_f16x8_scaled16(
                    k_reg[u], k_s + row * kIndexHeadDim + swz * 8, k_bad, k_max, k_tiny);
            }
            const bool k_overflow = __syncthreads_or(k_bad != 0u) != 0;
            const bool k_has_tiny = __syncthreads_or(k_tiny != 0u) != 0;
            const bool k_has_norm = __syncthreads_or(k_max >= 0x3d00u) != 0;
            const bool use_fp32   = q_fallback || k_overflow || (k_has_tiny && !k_has_norm);

            // Prefetch next K-tile into registers while Tensor Cores execute on k_s.
            const int next_g0 = g0 + key_stride;
            if (next_g0 < length) load_k_regs(next_g0, k_reg);

            if (__builtin_expect(use_fp32, false)) {
                const int k_count = min(KeyTile, length - g0);
                for (int idx = tid; idx < seg_queries * k_count; idx += Threads) {
                    const int t_rel = idx / k_count;
                    const int g_rel = idx - t_rel * k_count;
                    const int slot  = b * a.width + q0 + t_rel;
                    const int lim   = (a.positions[a.column(slot)] + 1) / 4;
                    const int g     = g0 + g_rel;
                    if (lim > kIndexerSelected && g < lim) {
                        const auto* q_tok = a.query + a.column(slot) * kIndexHeads * kIndexHeadDim;
                        store(slot, g, indexer_v100_fp32_score(q_tok, a.key(segment, g)));
                    }
                }
            } else if (hmma_active) {
                float acc[WarpQPairs][WarpKeyHalves][8]{};
#pragma unroll 1
                for (int chunk = 0; chunk < Chunks; ++chunk) {
                    uint4 av[WarpQPairs];
                    uint4 bv[WarpKeyHalves];
#pragma unroll
                    for (int qi = 0; qi < WarpQPairs; ++qi) {
                        const int qr = (warp_qp0 + qi) * 8 + r;
                        const int sw = indexer_v100_swizzle_chunk(qr, chunk);
                        av[qi]       = common::load_vec<uint4>(q_s + qr * kIndexHeadDim + sw * 8);
                    }
#pragma unroll
                    for (int kh = 0; kh < WarpKeyHalves; ++kh) {
                        const int kr = (warp_kh0 + kh) * 32 + qp * 8 + r;
                        const int sw = indexer_v100_swizzle_chunk(kr, chunk);
                        bv[kh]       = common::load_vec<uint4>(k_s + kr * kIndexHeadDim + sw * 8);
                    }
#pragma unroll
                    for (int qi = 0; qi < WarpQPairs; ++qi) {
#pragma unroll
                        for (int kh = 0; kh < WarpKeyHalves; ++kh) {
                            volta_qpn_mma(acc[qi][kh], av[qi].x, av[qi].y, bv[kh].x, bv[kh].y);
                            volta_qpn_mma(acc[qi][kh], av[qi].z, av[qi].w, bv[kh].z, bv[kh].w);
                        }
                    }
                }

                // 4-head ReLU reduction: pair (p0, p1) in same lane gives 2 heads; xor-1 gives 4.
                const int col_base = lane & 2;
#pragma unroll
                for (int qi = 0; qi < WarpQPairs; ++qi) {
                    const int slot = w_slot[qi];
                    const int lim  = w_limit[qi];
#pragma unroll
                    for (int kh = 0; kh < WarpKeyHalves; ++kh) {
                        const int g_base  = g0 + (warp_kh0 + kh) * 32 + qp * 8 + col_base;
                        const float (&d)[8] = acc[qi][kh];
                        float s0 = fmaxf(d[0], 0.0f) + fmaxf(d[2], 0.0f);
                        float s1 = fmaxf(d[1], 0.0f) + fmaxf(d[3], 0.0f);
                        float s4 = fmaxf(d[4], 0.0f) + fmaxf(d[6], 0.0f);
                        float s5 = fmaxf(d[5], 0.0f) + fmaxf(d[7], 0.0f);
                        s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
                        s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
                        s4 += __shfl_xor_sync(0xffffffffu, s4, 1);
                        s5 += __shfl_xor_sync(0xffffffffu, s5, 1);
                        if ((lane & 1) == 0 && lim > 0) {
                            constexpr float kInv256 = 1.0f / 256.0f;
                            if (g_base + 0 < lim) store(slot, g_base + 0, s0 * kInv256);
                            if (g_base + 1 < lim) store(slot, g_base + 1, s1 * kInv256);
                            if (g_base + 4 < lim) store(slot, g_base + 4, s4 * kInv256);
                            if (g_base + 5 < lim) store(slot, g_base + 5, s5 * kInv256);
                        }
                    }
                }
            }
            if (next_g0 < length) __syncthreads();
        }
        q0 = end;
        if (q0 < tile_end) __syncthreads();
    }
}

template <int QueryTile, bool Vector, class Arguments>
__global__ __launch_bounds__(QueryTile >= 16 ? 256 : 128, QueryTile >= 16 ? 2 : 3) void
indexer_score_v100_hmma_kernel(const __grid_constant__ Arguments a) {
    extern __shared__ __align__(16) half smem[];
    const int per_row = (a.width + QueryTile - 1) / QueryTile;
    const int groups  = per_row * a.batch;
    const int group   = int(blockIdx.x) % groups;
    constexpr int Threads = QueryTile >= 16 ? 256 : 128;
    indexer_score_tile_v100_hmma<QueryTile, Vector, Threads>(
        a, group / per_row, (group % per_row) * QueryTile,
        (int(blockIdx.x) / groups) * kIndexerStageKeys<kIndexHeadDim>, a.columns,
        (int(gridDim.x) / groups) * kIndexerStageKeys<kIndexHeadDim>, smem,
        [&](int slot, int g, float value) {
            a.scores[std::int64_t(slot) * a.columns + g] = value;
        });
}

} // namespace ninfer::ops::detail::qsa
