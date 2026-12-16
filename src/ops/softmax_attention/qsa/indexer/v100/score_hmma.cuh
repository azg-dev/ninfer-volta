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

__device__ __forceinline__ void indexer_v100_bf16x8_to_f16x8_fast(uint4 raw, half* dst,
                                                                  unsigned& issue) {
    const unsigned words[4]{raw.x, raw.y, raw.z, raw.w};
    __align__(16) half2 h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned lo = words[j] & 0x7fffu;
        const unsigned hi = (words[j] >> 16) & 0x7fffu;
        const float2 f    = common::bf16x2_bits_to_float2(words[j]);
        h[j]              = __floats2half2_rn(f.x * 16.0f, f.y * 16.0f);
        issue |= (lo >= 0x4580u || hi >= 0x4580u || (lo != 0u && lo < 0x3500u) ||
                  (hi != 0u && hi < 0x3500u))
                     ? 1u
                     : 0u;
    }
    common::store_vec(dst, *reinterpret_cast<const uint4*>(h));
}

__device__ __forceinline__ void indexer_v100_bf16x8_stats(uint4 raw, unsigned& ovf,
                                                          unsigned& max_u, float& err_l1) {
    const unsigned words[4]{raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned lo = words[j] & 0x7fffu;
        const unsigned hi = (words[j] >> 16) & 0x7fffu;
        max_u             = max(max_u, max(lo, hi));
        if (__builtin_expect(lo >= 0x4580u || hi >= 0x4580u, false)) {
            ovf = 1u;
        } else if (__builtin_expect((lo != 0u && lo < 0x3500u) || (hi != 0u && hi < 0x3500u),
                                    false)) {
            const float2 f  = common::bf16x2_bits_to_float2(words[j]);
            const half2 h   = __floats2half2_rn(f.x * 16.0f, f.y * 16.0f);
            const float2 hf = __half22float2(h);
            err_l1 += fabsf(f.x - hf.x * (1.0f / 16.0f)) + fabsf(f.y - hf.y * (1.0f / 16.0f));
        }
    }
}

__device__ __forceinline__ void indexer_v100_bf16x8_to_f16x8_scaled16(
    uint4 raw, half* dst, unsigned& ovf, unsigned& max_u, float& err_l1) {
    const unsigned words[4]{raw.x, raw.y, raw.z, raw.w};
    __align__(16) half2 h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned lo = words[j] & 0x7fffu;
        const unsigned hi = (words[j] >> 16) & 0x7fffu;
        const float2 f    = common::bf16x2_bits_to_float2(words[j]);
        h[j]              = __floats2half2_rn(f.x * 16.0f, f.y * 16.0f);
        max_u             = max(max_u, max(lo, hi));
        if (__builtin_expect(lo >= 0x4580u || hi >= 0x4580u, false)) {
            ovf = 1u;
        } else if (__builtin_expect((lo != 0u && lo < 0x3500u) || (hi != 0u && hi < 0x3500u),
                                    false)) {
            const float2 hf = __half22float2(h[j]);
            err_l1 += fabsf(f.x - hf.x * (1.0f / 16.0f)) + fabsf(f.y - hf.y * (1.0f / 16.0f));
        }
    }
    common::store_vec(dst, *reinterpret_cast<const uint4*>(h));
}

template <bool Vector>
__device__ __forceinline__ float indexer_v100_fp32_score(const __nv_bfloat16* q_tok,
                                                         const __nv_bfloat16* k_row) {
    float dot[kIndexHeads]{};
#pragma unroll 1
    for (int d = 0; d < kIndexHeadDim; d += 8) {
        uint4 kv;
        if constexpr (Vector) {
            kv = common::load_ldg<uint4>(k_row + d);
        } else {
            alignas(16) __nv_bfloat16 tmp[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) tmp[j] = __ldg(k_row + d + j);
            kv = common::load_vec<uint4>(tmp);
        }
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
// - QueryTile=64 with 512 threads (16 warps/SM = 4 warps/SMSP) doubles occupancy and K reuse
//   within Volta's 96 KiB SMEM while halving K staging work and k_reg register pressure.
// - Half-warp shuffle reductions eliminate all SMEM atomics and reduce per-K-tile barriers to 2.
// - Preserves full BF16 range via exact Holder L1 / ReLU sign-flip guard + FP32 tile fallback.
template <int QueryTile, bool Vector, int Threads, class Arguments, class Store>
__device__ __forceinline__ void
indexer_score_tile_v100_hmma(const Arguments& a, int b, int start, int first_key, int key_end,
                             int key_stride, half* smem_base, Store store) {
    static_assert(kIndexHeads == 4 && kIndexHeadDim == 128);
    static_assert(QueryTile == 4 || QueryTile == 8 || QueryTile == 16 || QueryTile == 32 ||
                  QueryTile == 64);
    static_assert(Threads == 128 || Threads == 256 || Threads == 512);

    constexpr int KeyTile       = kIndexerStageKeys<kIndexHeadDim>; // 64
    constexpr int Chunks        = kIndexHeadDim / 8;                // 16
    constexpr int Warps         = Threads / 32;
    constexpr int QPairs        = QueryTile / 2;
    constexpr bool SplitKeys    = QPairs < Warps;
    constexpr int KeySplits     = SplitKeys ? 2 : 1;
    constexpr int WarpQPairs    = SplitKeys ? 1 : (QPairs / Warps);
    constexpr int WarpKeyHalves = SplitKeys ? 1 : 2;
    constexpr int KLoadPerThr   = (KeyTile * Chunks) / Threads; // 2 (512T), 4 (256T), 8 (128T)
    static_assert((KeyTile * Chunks) % Threads == 0);
    static_assert(SplitKeys || (QPairs % Warps == 0));

    half* k_s = smem_base;
    half* q_s = smem_base + KeyTile * kIndexHeadDim;

    __shared__ int s_lim[QueryTile];
    __shared__ unsigned q_ovf[QueryTile];
    __shared__ unsigned q_max_u[QueryTile][kIndexHeads];
    __shared__ float q_dx_l1[QueryTile][kIndexHeads];
    __shared__ unsigned k_ovf[KeyTile];
    __shared__ unsigned k_max_u[KeyTile];
    __shared__ float k_dx_l1[KeyTile];
    __shared__ unsigned fb_mask[QueryTile][KeyTile / 32];

    const int tid        = int(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int qp         = (lane >> 2) & 3;
    const int r          = (lane & 3) + ((lane >> 4) << 2);
    const unsigned hmask = 0xffffu << (lane & 16);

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

        if (tid < QueryTile) {
            q_ovf[tid] = 0u;
            int lim    = 0;
            if (tid < seg_queries) {
                const int full_lim = (a.positions[a.column(b * a.width + q0 + tid)] + 1) / 4;
                lim                = full_lim > kIndexerSelected ? min(full_lim, key_end) : 0;
            }
            s_lim[tid] = lim;
        }
        __syncthreads();

        // 1. Stage Q [QueryTile * 4, 128] BF16 -> scaled FP16 into q_s with half-warp reductions.
        bool q_local_issue       = false;
        const int total_q_chunks = QueryTile * kIndexHeads * Chunks;
        for (int i = tid; i < total_q_chunks; i += Threads) {
            const int q_row = i / Chunks;
            const int chunk = i & (Chunks - 1);
            const int t_rel = q_row >> 2;
            const int head  = q_row & 3;
            uint4 raw{0u, 0u, 0u, 0u};
            if (s_lim[t_rel] > 0) {
                const int slot  = b * a.width + q0 + t_rel;
                const auto* src = a.query + a.column(slot) * kIndexHeads * kIndexHeadDim +
                                  head * kIndexHeadDim + chunk * 8;
                raw = common::load_ldg<uint4>(src);
            }
            const int swz = indexer_v100_swizzle_chunk(q_row, chunk);
            unsigned ovf = 0u, max_u = 0u;
            float err_l1 = 0.0f;
            indexer_v100_bf16x8_to_f16x8_scaled16(raw, q_s + q_row * kIndexHeadDim + swz * 8, ovf,
                                                  max_u, err_l1);
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                max_u = max(max_u, __shfl_xor_sync(hmask, max_u, off));
                ovf |= __shfl_xor_sync(hmask, ovf, off);
                err_l1 += __shfl_xor_sync(hmask, err_l1, off);
            }
            if (chunk == 0) {
                q_max_u[t_rel][head] = max_u;
                q_dx_l1[t_rel][head] = err_l1;
                if (__builtin_expect(ovf != 0u, false)) {
                    atomicOr(&q_ovf[t_rel], 1u);
                    q_local_issue = true;
                }
                if (__builtin_expect(err_l1 > 0.0f, false)) {
                    q_local_issue = true;
                }
            }
        }
        const bool q_any_issue = __syncthreads_or(q_local_issue) != 0;

        const auto load_k_regs = [&](int g0, uint4 (&buf)[KLoadPerThr]) {
#pragma unroll
            for (int u = 0; u < KLoadPerThr; ++u) {
                const int i     = tid + u * Threads;
                const int row   = i / Chunks;
                const int chunk = i & (Chunks - 1);
                if (g0 + row >= length) {
                    buf[u] = uint4{0u, 0u, 0u, 0u};
                } else {
                    const auto* src = a.key(segment, g0 + row) + chunk * 8;
                    if constexpr (Vector) {
                        buf[u] = common::load_ldg<uint4>(src);
                    } else {
                        alignas(16) __nv_bfloat16 tmp[8];
#pragma unroll
                        for (int j = 0; j < 8; ++j) tmp[j] = __ldg(src + j);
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
            // Fast path: convert prefetched K-tile into k_s with zero shuffles and zero stat SMEM
            // writes; only compute exact Holder L1 stats if Q or K has an overflow/subnormal.
            unsigned k_local_issue = 0u;
#pragma unroll
            for (int u = 0; u < KLoadPerThr; ++u) {
                const int i     = tid + u * Threads;
                const int row   = i / Chunks;
                const int chunk = i & (Chunks - 1);
                const int swz   = indexer_v100_swizzle_chunk(row, chunk);
                indexer_v100_bf16x8_to_f16x8_fast(k_reg[u], k_s + row * kIndexHeadDim + swz * 8,
                                                  k_local_issue);
            }
            const bool any_issue = (__syncthreads_or(k_local_issue != 0u) != 0) || q_any_issue;

            if (__builtin_expect(any_issue, false)) {
#pragma unroll
                for (int u = 0; u < KLoadPerThr; ++u) {
                    const int i     = tid + u * Threads;
                    const int row   = i / Chunks;
                    const int chunk = i & (Chunks - 1);
                    unsigned ovf = 0u, max_u = 0u;
                    float err_l1 = 0.0f;
                    indexer_v100_bf16x8_stats(k_reg[u], ovf, max_u, err_l1);
#pragma unroll
                    for (int off = 8; off > 0; off >>= 1) {
                        max_u = max(max_u, __shfl_xor_sync(hmask, max_u, off));
                        ovf |= __shfl_xor_sync(hmask, ovf, off);
                        err_l1 += __shfl_xor_sync(hmask, err_l1, off);
                    }
                    if (chunk == 0) {
                        k_max_u[row] = max_u;
                        k_ovf[row]   = ovf;
                        k_dx_l1[row] = err_l1;
                    }
                }
                for (int i = tid; i < QueryTile * (KeyTile / 32); i += Threads) {
                    fb_mask[i >> 1][i & 1] = 0u;
                }
                __syncthreads();
            }

            // Prefetch next K-tile into registers while Tensor Cores execute on k_s.
            const int next_g0 = g0 + key_stride;
            if (next_g0 < length) load_k_regs(next_g0, k_reg);

            bool local_fb = false;
            if (hmma_active) {
                float acc[WarpQPairs][WarpKeyHalves][8]{};
#pragma unroll 4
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

                constexpr float kInv256  = 1.0f / 256.0f;
                const int shfl_src0      = ((lane >> 3) << 2) | (lane & 3);
                const int shfl_hi4       = (lane >> 2) & 1;
                const auto check_need_fb = [&](int t_rel, int g_rel, float out_val, float max_d) {
                    if (q_ovf[t_rel] != 0u || k_ovf[g_rel] != 0u) return true;
                    const float km    = __uint_as_float(k_max_u[g_rel] << 16);
                    const float kl1   = k_dx_l1[g_rel];
                    float total_bound = 0.0f;
#pragma unroll
                    for (int h = 0; h < kIndexHeads; ++h) {
                        const float ql1 = q_dx_l1[t_rel][h];
                        if (ql1 > 0.0f || kl1 > 0.0f) {
                            const float qm = __uint_as_float(q_max_u[t_rel][h] << 16);
                            total_bound += 2.0f * (ql1 * km + qm * kl1);
                        }
                    }
                    if (total_bound <= 0.0f) return false;
                    return !isfinite(total_bound) ||
                           (out_val > 0.0f ? (total_bound > 1e-7f * out_val)
                                           : (max_d * kInv256 + total_bound > 0.0f));
                };
#pragma unroll
                for (int qi = 0; qi < WarpQPairs; ++qi) {
                    const int tr0   = (warp_qp0 + qi) * 2;
                    const int tr1   = tr0 + 1;
                    const int slot0 = b * a.width + q0 + tr0;
                    const int slot1 = slot0 + 1;
                    const int lim0  = s_lim[tr0];
                    const int lim1  = s_lim[tr1];
#pragma unroll
                    for (int kh = 0; kh < WarpKeyHalves; ++kh) {
                        const int kh_idx    = warp_kh0 + kh;
                        const int g_rel     = kh_idx * 32 + lane;
                        const int g_abs     = g0 + g_rel;
                        const float (&d)[8] = acc[qi][kh];
                        float s0            = fmaxf(d[0], 0.0f) + fmaxf(d[2], 0.0f);
                        float s1            = fmaxf(d[1], 0.0f) + fmaxf(d[3], 0.0f);
                        float s4            = fmaxf(d[4], 0.0f) + fmaxf(d[6], 0.0f);
                        float s5            = fmaxf(d[5], 0.0f) + fmaxf(d[7], 0.0f);
                        s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
                        s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
                        s4 += __shfl_xor_sync(0xffffffffu, s4, 1);
                        s5 += __shfl_xor_sync(0xffffffffu, s5, 1);
                        const float v0   = (lane & 1) ? s1 : s0;
                        const float v4   = (lane & 1) ? s5 : s4;
                        const float sv0a = __shfl_sync(0xffffffffu, v0, shfl_src0);
                        const float sv0b = __shfl_sync(0xffffffffu, v4, shfl_src0);
                        const float sv1a = __shfl_sync(0xffffffffu, v0, shfl_src0 | 16);
                        const float sv1b = __shfl_sync(0xffffffffu, v4, shfl_src0 | 16);
                        const float out0 = (shfl_hi4 ? sv0b : sv0a) * kInv256;
                        const float out1 = (shfl_hi4 ? sv1b : sv1a) * kInv256;
                        if (__builtin_expect(!any_issue, true)) {
                            if (g_abs < lim0) store(slot0, g_abs, out0);
                            if (g_abs < lim1) store(slot1, g_abs, out1);
                        } else {
                            float m0 = fmaxf(d[0], d[2]);
                            float m1 = fmaxf(d[1], d[3]);
                            float m4 = fmaxf(d[4], d[6]);
                            float m5 = fmaxf(d[5], d[7]);
                            m0       = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
                            m1       = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
                            m4       = fmaxf(m4, __shfl_xor_sync(0xffffffffu, m4, 1));
                            m5       = fmaxf(m5, __shfl_xor_sync(0xffffffffu, m5, 1));
                            const float mv0  = (lane & 1) ? m1 : m0;
                            const float mv4  = (lane & 1) ? m5 : m4;
                            const float m0a  = __shfl_sync(0xffffffffu, mv0, shfl_src0);
                            const float m0b  = __shfl_sync(0xffffffffu, mv4, shfl_src0);
                            const float m1a  = __shfl_sync(0xffffffffu, mv0, shfl_src0 | 16);
                            const float m1b  = __shfl_sync(0xffffffffu, mv4, shfl_src0 | 16);
                            const float md0  = shfl_hi4 ? m0b : m0a;
                            const float md1  = shfl_hi4 ? m1b : m1a;

                            const bool in0     = (g_abs < lim0);
                            const bool fb0     = in0 && check_need_fb(tr0, g_rel, out0, md0);
                            const unsigned bm0 = __ballot_sync(0xffffffffu, fb0);
                            if (lane == 0 && tr0 < seg_queries) fb_mask[tr0][kh_idx] = bm0;
                            if (in0 && !fb0) store(slot0, g_abs, out0);
                            if (bm0 != 0u) local_fb = true;

                            const bool in1     = (g_abs < lim1);
                            const bool fb1     = in1 && check_need_fb(tr1, g_rel, out1, md1);
                            const unsigned bm1 = __ballot_sync(0xffffffffu, fb1);
                            if (lane == 0 && tr1 < seg_queries) fb_mask[tr1][kh_idx] = bm1;
                            if (in1 && !fb1) store(slot1, g_abs, out1);
                            if (bm1 != 0u) local_fb = true;
                        }
                    }
                }
            }
            if (__builtin_expect(any_issue, false)) {
                if (__syncthreads_or(local_fb) != 0) {
                    const int k_count = min(KeyTile, length - g0);
                    for (int idx = tid; idx < seg_queries * k_count; idx += Threads) {
                        const int t_rel = idx / k_count;
                        const int g_rel = idx - t_rel * k_count;
                        if (((fb_mask[t_rel][g_rel >> 5] >> (g_rel & 31)) & 1u) != 0u) {
                            const int slot = b * a.width + q0 + t_rel;
                            const auto* q_tok =
                                a.query + a.column(slot) * kIndexHeads * kIndexHeadDim;
                            store(slot, g0 + g_rel,
                                  indexer_v100_fp32_score<Vector>(q_tok, a.key(segment, g0 + g_rel)));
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
__global__ __launch_bounds__(QueryTile >= 64 ? 512 : QueryTile >= 16 ? 256 : 128,
                             QueryTile >= 64 ? 1 : QueryTile >= 16 ? 2 : 3) void
indexer_score_v100_hmma_kernel(const __grid_constant__ Arguments a) {
    extern __shared__ __align__(16) half smem[];
    const int per_row     = (a.width + QueryTile - 1) / QueryTile;
    const int groups      = per_row * a.batch;
    const int group       = int(blockIdx.x) % groups;
    constexpr int Threads = QueryTile >= 64 ? 512 : QueryTile >= 16 ? 256 : 128;
    indexer_score_tile_v100_hmma<QueryTile, Vector, Threads>(
        a, group / per_row, (group % per_row) * QueryTile,
        (int(blockIdx.x) / groups) * kIndexerStageKeys<kIndexHeadDim>, a.columns,
        (int(gridDim.x) / groups) * kIndexerStageKeys<kIndexHeadDim>, smem,
        [&](int slot, int g, float value) {
            a.scores[std::int64_t(slot) * a.columns + g] = value;
        });
}

} // namespace ninfer::ops::detail::qsa
