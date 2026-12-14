#pragma once

#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/volta_quadpair.cuh"
#include "ops/common/host/launch.h"
#include "ops/common/numeric/convert.cuh"
#include "ops/linear/common/epilogue.cuh"
#include "ops/linear/kernels/bf16/bf16_operands.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {

namespace v100_bf16_hmma {

template <bool Paired>
__device__ __forceinline__ int qpn_row(int block_row, int local, int rows) {
    if constexpr (Paired)
        return block_row * 16 + (local & 15) + ((local >> 4) * (rows / 2));
    else
        return block_row * 32 + local;
}

__device__ __forceinline__ half2 bf16x2_to_half2(unsigned bits) {
    const float2 f = common::bf16x2_bits_to_float2(bits);
    return __floats2half2_rn(f.x, f.y);
}

__device__ __forceinline__ bool bf16_holder_exceeds(float ref_mag, unsigned tok_x_max_u,
                                                    float tok_dx_l1, unsigned row_w_max_u,
                                                    float row_dw_l1) {
    if (tok_dx_l1 == 0.0f && row_dw_l1 == 0.0f) return false;
    const float x_max = __uint_as_float(tok_x_max_u << 16);
    const float w_max = __uint_as_float(row_w_max_u << 16);
    const float bound = 2.0f * (tok_dx_l1 * w_max + x_max * row_dw_l1);
    return !isfinite(bound) || !isfinite(ref_mag) || bound > 1e-6f * ref_mag;
}

__device__ __forceinline__ float dot_bf16_row_fp32(const __nv_bfloat16* x_row,
                                                   const __nv_bfloat16* w_row, int k) {
    float sum = 0.0f;
    int i     = 0;
    for (; i + 7 < k; i += 8) {
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_row + i));
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_row + i));
        const unsigned a[4]{xv.x, xv.y, xv.z, xv.w};
        const unsigned b[4]{wv.x, wv.y, wv.z, wv.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 af = common::bf16x2_bits_to_float2(a[j]);
            const float2 bf = common::bf16x2_bits_to_float2(b[j]);
            sum             = fmaf(af.x, bf.x, sum);
            sum             = fmaf(af.y, bf.y, sum);
        }
    }
    for (; i < k; ++i) sum = fmaf(__bfloat162float(x_row[i]), __bfloat162float(w_row[i]), sum);
    return sum;
}

// ---------- Small-T (T = 2..16) 4/8-warp Split-K Volta HMMA.884 Kernel ----------
// Cooperatively stages (Warps*32)-K slices of X (BF16 -> FP16) into SMEM (Tiles uint4/thread)
// while prefetching each warp's 32-K weight slice via __ldcs from HBM, saturating V100 HBM2.

template <int Tiles, int Warps, bool Paired, class Output, class Epilogue>
__device__ __forceinline__ void bf16_volta_qpn_body(
    Bf16A16Operands p, Output output, Epilogue epilogue) {
    constexpr int TileCols = Tiles * 8;
    constexpr int kThreads = Warps * 32;
    constexpr int kChunkK  = Warps * 32;
    constexpr int kVecK    = kChunkK / 8; // 16 for Warps=4, 32 for Warps=8
    constexpr int kXStride = kChunkK + 8; // 16B aligned

    __shared__ __align__(16) half x_s[TileCols * kXStride];
    __shared__ float partial[Warps][TileCols * 32];
    __shared__ unsigned row_w_ovf[32];
    __shared__ unsigned row_w_max_u[32];
    __shared__ float row_dw_l1[32];
    __shared__ unsigned tok_x_ovf[TileCols];
    __shared__ unsigned tok_x_max_u[TileCols];
    __shared__ float tok_dx_l1[TileCols];

    const int tid    = int(threadIdx.x);
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const int qp     = (lane >> 2) & 3;
    const int r      = (lane & 3) + ((lane >> 4) << 2);
    const int token0 = int(blockIdx.y) * TileCols;
    const int tokens = min(TileCols, p.tokens - token0);
    const auto* x    = p.x + std::int64_t(token0) * p.k;

    if (tid < 32) {
        row_w_ovf[tid]   = 0u;
        row_w_max_u[tid] = 0u;
        row_dw_l1[tid]   = 0.0f;
    }
    if (tid < TileCols) {
        tok_x_ovf[tid]   = 0u;
        tok_x_max_u[tid] = 0u;
        tok_dx_l1[tid]   = 0.0f;
    }
    __syncthreads();

    const int local_row  = qp * 8 + r;
    const int weight_row = qpn_row<Paired>(int(blockIdx.x), local_row, p.rows);
    const int safe_row   = min(weight_row, p.rows - 1);
    const auto* w_base   = p.weight + std::int64_t(safe_row) * p.k;

    float c[Tiles][8]{};
    unsigned w_ovf   = 0u;
    unsigned w_max_u = 0u;
    float dw_l1      = 0.0f;
    unsigned x_ovf[Tiles]{};
    unsigned x_max_u[Tiles]{};
    float dx_l1[Tiles]{};

    const auto load_w8 = [&](int k_off) -> uint4 {
        return k_off < p.k ? __ldcs(reinterpret_cast<const uint4*>(w_base + k_off))
                           : uint4{0u, 0u, 0u, 0u};
    };

    const int k_chunks = (p.k + kChunkK - 1) / kChunkK;
    for (int ch = 0; ch < k_chunks; ++ch) {
        const int k0 = ch * kChunkK;
        // Issue HBM weight loads before SMEM sync so memory latency overlaps X staging.
        const int wk   = k0 + warp * 32;
        const uint4 w0 = load_w8(wk);
        const uint4 w1 = load_w8(wk + 8);
        const uint4 w2 = load_w8(wk + 16);
        const uint4 w3 = load_w8(wk + 24);

        // Stage TileCols x kChunkK BF16 -> scaled FP16 (*16) with per-token Hölder error tracking.
#pragma unroll
        for (int s = 0; s < Tiles; ++s) {
            const int item = tid + s * kThreads;
            const int tok  = item / kVecK;
            const int kk   = (item & (kVecK - 1)) * 8;
            uint4 raw{0u, 0u, 0u, 0u};
            if (tok < tokens && k0 + kk < p.k) {
                raw = __ldg(reinterpret_cast<const uint4*>(x + std::int64_t(tok) * p.k + k0 + kk));
            }
            const unsigned words[4]{raw.x, raw.y, raw.z, raw.w};
            __align__(16) half2 h[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned lo = words[j] & 0x7fffu, hi = (words[j] >> 16) & 0x7fffu;
                const float2 f = common::bf16x2_bits_to_float2(words[j]);
                h[j]           = __floats2half2_rn(f.x * 16.0f, f.y * 16.0f);
                x_max_u[s]     = max(x_max_u[s], max(lo, hi));
                if (__builtin_expect(lo >= 0x4580u || hi >= 0x4580u, false)) {
                    x_ovf[s] = 1u;
                } else if (__builtin_expect((lo != 0u && lo < 0x3500u) ||
                                            (hi != 0u && hi < 0x3500u),
                                            false)) {
                    const float2 hf = __half22float2(h[j]);
                    dx_l1[s] += fabsf(f.x - hf.x * (1.0f / 16.0f)) +
                                fabsf(f.y - hf.y * (1.0f / 16.0f));
                }
            }
            *reinterpret_cast<uint4*>(x_s + tok * kXStride + kk) =
                *reinterpret_cast<const uint4*>(h);
        }
        __syncthreads();

        const auto run_k16 = [&](uint4 wa, uint4 wb, int x_off) {
            const unsigned ww[8]{wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
            half2 b[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const unsigned lo = ww[j] & 0x7fffu, hi = (ww[j] >> 16) & 0x7fffu;
                const float2 f = common::bf16x2_bits_to_float2(ww[j]);
                b[j]           = __floats2half2_rn(f.x * 64.0f, f.y * 64.0f);
                w_max_u        = max(w_max_u, max(lo, hi));
                if (__builtin_expect(lo >= 0x4480u || hi >= 0x4480u, false)) {
                    w_ovf = 1u;
                } else if (__builtin_expect((lo != 0u && lo < 0x3400u) ||
                                            (hi != 0u && hi < 0x3400u),
                                            false)) {
                    const float2 hf = __half22float2(b[j]);
                    dw_l1 += fabsf(f.x - hf.x * (1.0f / 64.0f)) +
                             fabsf(f.y - hf.y * (1.0f / 64.0f));
                }
            }
            const auto* bv = reinterpret_cast<const unsigned*>(b);
#pragma unroll
            for (int t = 0; t < Tiles; ++t) {
                const int tok    = t * 8 + r;
                const half* xsrc = x_s + tok * kXStride + x_off;
                const uint4 a0   = *reinterpret_cast<const uint4*>(xsrc);
                const uint4 a1   = *reinterpret_cast<const uint4*>(xsrc + 8);
                volta_qpn_mma(c[t], a0.x, a0.y, bv[0], bv[1]);
                volta_qpn_mma(c[t], a0.z, a0.w, bv[2], bv[3]);
                volta_qpn_mma(c[t], a1.x, a1.y, bv[4], bv[5]);
                volta_qpn_mma(c[t], a1.z, a1.w, bv[6], bv[7]);
            }
        };

        run_k16(w0, w1, warp * 32);
        run_k16(w2, w3, warp * 32 + 16);
        __syncthreads();
    }

    bool local_issue = (w_ovf != 0u || dw_l1 > 0.0f);
    if (w_ovf != 0u) atomicOr(&row_w_ovf[local_row], 1u);
    if (w_max_u != 0u) atomicMax(&row_w_max_u[local_row], w_max_u);
    if (dw_l1 > 0.0f) atomicAdd(&row_dw_l1[local_row], dw_l1);
#pragma unroll
    for (int s = 0; s < Tiles; ++s) {
        const int tok = (tid + s * kThreads) / kVecK;
        if (tok < tokens) {
            if (x_ovf[s] != 0u) {
                atomicOr(&tok_x_ovf[tok], 1u);
                local_issue = true;
            }
            if (x_max_u[s] != 0u) atomicMax(&tok_x_max_u[tok], x_max_u[s]);
            if (dx_l1[s] > 0.0f) {
                atomicAdd(&tok_dx_l1[tok], dx_l1[s]);
                local_issue = true;
            }
        }
    }

#pragma unroll
    for (int t = 0; t < Tiles; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            partial[warp][(t * 8 + tok_idx) * 32 + qp * 8 + col_idx] = c[t][i];
        }
    }
    const bool any_issue = __syncthreads_or(local_issue) != 0;

    for (int e = tid; e < tokens * 32; e += kThreads) {
        const int local = e & 31;
        const int tok   = e >> 5;
        const int row   = qpn_row<Paired>(int(blockIdx.x), local, p.rows);
        if (row >= p.rows) {
            partial[0][e] = 0.0f;
        } else {
            float val = 0.0f;
#pragma unroll
            for (int w = 0; w < Warps; ++w) val += partial[w][e];
            val *= (1.0f / 1024.0f);
            if (__builtin_expect(any_issue, false)) {
                bool need_fb = (tok_x_ovf[tok] != 0u || row_w_ovf[local] != 0u);
                if (!need_fb && (tok_dx_l1[tok] > 0.0f || row_dw_l1[local] > 0.0f)) {
                    float ref_mag = fabsf(val);
                    if constexpr (!Paired) {
                        const float after = epilogue.apply(row, token0 + tok, val);
                        ref_mag           = isfinite(after) ? fminf(ref_mag, fabsf(after)) : 0.0f;
                    }
                    need_fb = bf16_holder_exceeds(ref_mag, tok_x_max_u[tok], tok_dx_l1[tok],
                                                  row_w_max_u[local], row_dw_l1[local]);
                }
                if (need_fb) {
                    val = dot_bf16_row_fp32(x + std::int64_t(tok) * p.k,
                                            p.weight + std::int64_t(row) * p.k, p.k);
                }
            }
            partial[0][e] = val;
        }
    }
    __syncthreads();

    for (int e = tid; e < tokens * 32; e += kThreads) {
        const int local = e & 31;
        const int token = token0 + (e >> 5);
        const int row   = qpn_row<Paired>(int(blockIdx.x), local, p.rows);
        if (row < p.rows) {
            if constexpr (Paired) {
                if (local < 16) {
                    epilogue.apply_pair(output, row, token, partial[0][e], partial[0][e + 16]);
                }
            } else {
                output.store(row, token, epilogue.apply(row, token, partial[0][e]));
            }
        }
    }
}

template <int Tiles, int Warps, bool Paired, class Output, class Epilogue>
__global__ __launch_bounds__(Warps * 32, Warps == 16 ? 1 : (Warps == 8 ? 2 : 4)) void bf16_volta_qpn_kernel(
    Bf16A16Operands p, Output output, Epilogue epilogue) {
    bf16_volta_qpn_body<Tiles, Warps, Paired>(p, output, epilogue);
}

template <int Tiles, int Warps, class Output, class Epilogue>
__global__ __launch_bounds__(Warps * 32, Warps == 16 ? 1 : (Warps == 8 ? 2 : 4)) void bf16_volta_qpn_pair_kernel(
    Bf16A16Operands a, Bf16A16Operands b, Output out_a, Output out_b, Epilogue epilogue) {
    if (blockIdx.z == 0)
        bf16_volta_qpn_body<Tiles, Warps, false>(a, out_a, epilogue);
    else
        bf16_volta_qpn_body<Tiles, Warps, false>(b, out_b, epilogue);
}

// ---------- Prefill (T >= 17) 2D Shared-Memory Volta HMMA.884 GEMM ----------
// Supported shapes:
//   (BM=64,  BN=32, BK=32): 128 threads (2x2 warps), each warp computes 32x16 (1x2 HMMA tiles)
//   (BM=128, BN=64, BK=32): 256 threads (2x4 warps), each warp computes 64x16 (2x2 HMMA tiles)
// Both shapes have EVERY thread load exactly 2 uint4s of W and 1 uint4 of X per BK=32 step,
// enabling register prefetching overlapped with Tensor Core HMMA.884 execution.

template <int BM, int BN, int BK, bool Paired, class Output, class Epilogue>
__global__ __launch_bounds__((BM == 128 ? 256 : 128), BM == 128 ? 2 : 4)
void bf16_volta_gemm_kernel(Bf16A16Operands p, Output output, Epilogue epilogue) {
    static_assert(BK == 32);
    static_assert((BM == 64 && BN == 32) || (BM == 128 && BN == 64));
    constexpr int kThreads    = BM == 128 ? 256 : 128;
    constexpr int kWarpTilesM = BM == 128 ? 2 : 1; // each tile = 32 rows
    constexpr int kWarpTilesN = 2;                 // each tile = 8 tokens -> 16 tokens/warp
    constexpr int kStride     = BK + 8;            // 40 halves = 80 bytes (16B aligned)
    constexpr int kStageElems = (BM + BN) * kStride;
    constexpr int kSmemBytes  = Paired
                                    ? (kStageElems * int(sizeof(half)) > BM * BN * int(sizeof(float))
                                           ? kStageElems * int(sizeof(half))
                                           : BM * BN * int(sizeof(float)))
                                    : kStageElems * int(sizeof(half));

    __shared__ __align__(16) unsigned char shared_raw[kSmemBytes];
    __shared__ unsigned row_w_ovf[BM];
    __shared__ unsigned row_w_max_u[BM];
    __shared__ float row_dw_l1[BM];
    __shared__ unsigned tok_x_ovf[BN];
    __shared__ unsigned tok_x_max_u[BN];
    __shared__ float tok_dx_l1[BN];
    half* w_s = reinterpret_cast<half*>(shared_raw);
    half* x_s = w_s + BM * kStride;

    const int tid    = int(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int qp     = (lane >> 2) & 3;
    const int r      = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m = warp & 1;
    const int warp_n = warp >> 1;

    const int m0     = int(blockIdx.x) * BM;
    const int m0_h   = int(blockIdx.x) * (BM / 2);
    const int token0 = int(blockIdx.y) * BN;
    const int tokens = min(BN, p.tokens - token0);
    const int half_n = p.rows / 2;

    const auto map_weight_row = [&](int local_r) -> int {
        if constexpr (Paired) {
            return local_r < (BM / 2) ? (m0_h + local_r) : (m0_h + (local_r - BM / 2) + half_n);
        } else {
            return m0 + local_r;
        }
    };

    // Exact per-thread loader coordinates: 2 uint4s of W, 1 uint4 of X.
    const int w_row0 = tid / 4;
    const int w_k0   = (tid & 3) * 8;
    const int w_row1 = (tid + kThreads) / 4;
    const int w_k1   = ((tid + kThreads) & 3) * 8;
    const int x_tok  = tid / 4;
    const int x_k    = (tid & 3) * 8;

    const int g_w_row0 = map_weight_row(w_row0);
    const int g_w_row1 = map_weight_row(w_row1);
    const bool w_ok0   = Paired ? ((w_row0 < BM / 2 ? m0_h + w_row0 : m0_h + w_row0 - BM / 2) < half_n)
                                : (g_w_row0 < p.rows);
    const bool w_ok1   = Paired ? ((w_row1 < BM / 2 ? m0_h + w_row1 : m0_h + w_row1 - BM / 2) < half_n)
                                : (g_w_row1 < p.rows);
    const bool x_ok    = x_tok < tokens;

    const auto* w_ptr0 = w_ok0 ? (p.weight + std::int64_t(g_w_row0) * p.k) : nullptr;
    const auto* w_ptr1 = w_ok1 ? (p.weight + std::int64_t(g_w_row1) * p.k) : nullptr;
    const auto* x_ptr  = x_ok ? (p.x + std::int64_t(token0 + x_tok) * p.k) : nullptr;

    const int k_tiles = (p.k + BK - 1) / BK;
    unsigned w_ovf0 = 0u, w_ovf1 = 0u, x_ovf = 0u;
    unsigned w_max0 = 0u, w_max1 = 0u, x_max = 0u;
    float dw_l1_0 = 0.0f, dw_l1_1 = 0.0f, dx_l1 = 0.0f;

    const auto load_w = [&](const __nv_bfloat16* base, int k_off) -> uint4 {
        if (!base || k_off >= p.k) return uint4{0u, 0u, 0u, 0u};
        return __ldg(reinterpret_cast<const uint4*>(base + k_off));
    };
    const auto load_x = [&](const __nv_bfloat16* base, int k_off) -> uint4 {
        if (!base || k_off >= p.k) return uint4{0u, 0u, 0u, 0u};
        return __ldg(reinterpret_cast<const uint4*>(base + k_off));
    };

    const auto conv_store_w = [&](half* dst, uint4 raw, unsigned& ovf, unsigned& max_u,
                                  float& err_l1) {
        const unsigned words[4]{raw.x, raw.y, raw.z, raw.w};
        __align__(16) half2 h[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned lo = words[j] & 0x7fffu, hi = (words[j] >> 16) & 0x7fffu;
            const float2 f = common::bf16x2_bits_to_float2(words[j]);
            h[j]           = __floats2half2_rn(f.x * 64.0f, f.y * 64.0f);
            max_u          = max(max_u, max(lo, hi));
            if (__builtin_expect(lo >= 0x4480u || hi >= 0x4480u, false)) {
                ovf = 1u;
            } else if (__builtin_expect((lo != 0u && lo < 0x3400u) || (hi != 0u && hi < 0x3400u),
                                        false)) {
                const float2 hf = __half22float2(h[j]);
                err_l1 += fabsf(f.x - hf.x * (1.0f / 64.0f)) + fabsf(f.y - hf.y * (1.0f / 64.0f));
            }
        }
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(h);
    };
    const auto conv_store_x = [&](half* dst, uint4 raw) {
        const unsigned words[4]{raw.x, raw.y, raw.z, raw.w};
        __align__(16) half2 h[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned lo = words[j] & 0x7fffu, hi = (words[j] >> 16) & 0x7fffu;
            const float2 f = common::bf16x2_bits_to_float2(words[j]);
            h[j]           = __floats2half2_rn(f.x * 16.0f, f.y * 16.0f);
            x_max          = max(x_max, max(lo, hi));
            if (__builtin_expect(lo >= 0x4580u || hi >= 0x4580u, false)) {
                x_ovf = 1u;
            } else if (__builtin_expect((lo != 0u && lo < 0x3500u) || (hi != 0u && hi < 0x3500u),
                                        false)) {
                const float2 hf = __half22float2(h[j]);
                dx_l1 += fabsf(f.x - hf.x * (1.0f / 16.0f)) + fabsf(f.y - hf.y * (1.0f / 16.0f));
            }
        }
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(h);
    };

    // Prefetch first K-tile into registers; 15 KiB SMEM keeps 2 blocks/SM + 96 KiB L1 cache.
    uint4 rw0 = load_w(w_ptr0, w_k0);
    uint4 rw1 = load_w(w_ptr1, w_k1);
    uint4 rx0 = load_x(x_ptr, x_k);

    float c[kWarpTilesM][kWarpTilesN][8]{};

    for (int kt = 0; kt < k_tiles; ++kt) {
        conv_store_w(w_s + w_row0 * kStride + w_k0, rw0, w_ovf0, w_max0, dw_l1_0);
        conv_store_w(w_s + w_row1 * kStride + w_k1, rw1, w_ovf1, w_max1, dw_l1_1);
        conv_store_x(x_s + x_tok * kStride + x_k, rx0);
        __syncthreads();

        // Prefetch next K-tile while Tensor Cores execute on SMEM.
        if (kt + 1 < k_tiles) {
            const int next_k = (kt + 1) * BK;
            rw0              = load_w(w_ptr0, next_k + w_k0);
            rw1              = load_w(w_ptr1, next_k + w_k1);
            rx0              = load_x(x_ptr, next_k + x_k);
        }

#pragma unroll
        for (int k8 = 0; k8 < BK; k8 += 8) {
            uint4 bv[kWarpTilesM];
            uint4 av[kWarpTilesN];
#pragma unroll
            for (int mi = 0; mi < kWarpTilesM; ++mi) {
                const int wr = warp_m * (kWarpTilesM * 32) + mi * 32 + qp * 8 + r;
                bv[mi]       = *reinterpret_cast<const uint4*>(w_s + wr * kStride + k8);
            }
#pragma unroll
            for (int ni = 0; ni < kWarpTilesN; ++ni) {
                const int xr = warp_n * 16 + ni * 8 + r;
                av[ni]       = *reinterpret_cast<const uint4*>(x_s + xr * kStride + k8);
            }
#pragma unroll
            for (int mi = 0; mi < kWarpTilesM; ++mi) {
#pragma unroll
                for (int ni = 0; ni < kWarpTilesN; ++ni) {
                    volta_qpn_mma(c[mi][ni], av[ni].x, av[ni].y, bv[mi].x, bv[mi].y);
                }
            }
#pragma unroll
            for (int mi = 0; mi < kWarpTilesM; ++mi) {
#pragma unroll
                for (int ni = 0; ni < kWarpTilesN; ++ni) {
                    volta_qpn_mma(c[mi][ni], av[ni].z, av[ni].w, bv[mi].z, bv[mi].w);
                }
            }
        }
        __syncthreads();
    }

    // Reduce per-row W and per-token X error stats across the 4 adjacent lanes sharing each row/tok.
    const auto reduce4_or = [](unsigned v) {
        v |= __shfl_xor_sync(0xffffffffu, v, 1);
        v |= __shfl_xor_sync(0xffffffffu, v, 2);
        return v;
    };
    const auto reduce4_max = [](unsigned v) {
        v = max(v, __shfl_xor_sync(0xffffffffu, v, 1));
        v = max(v, __shfl_xor_sync(0xffffffffu, v, 2));
        return v;
    };
    const auto reduce4_sum = [](float v) {
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        return v;
    };
    w_ovf0  = reduce4_or(w_ovf0);
    w_ovf1  = reduce4_or(w_ovf1);
    x_ovf   = reduce4_or(x_ok ? x_ovf : 0u);
    w_max0  = reduce4_max(w_max0);
    w_max1  = reduce4_max(w_max1);
    x_max   = reduce4_max(x_ok ? x_max : 0u);
    dw_l1_0 = reduce4_sum(dw_l1_0);
    dw_l1_1 = reduce4_sum(dw_l1_1);
    dx_l1   = reduce4_sum(x_ok ? dx_l1 : 0.0f);
    if ((lane & 3) == 0) {
        row_w_ovf[w_row0]   = w_ovf0;
        row_w_max_u[w_row0] = w_max0;
        row_dw_l1[w_row0]   = dw_l1_0;
        row_w_ovf[w_row1]   = w_ovf1;
        row_w_max_u[w_row1] = w_max1;
        row_dw_l1[w_row1]   = dw_l1_1;
        tok_x_ovf[x_tok]    = x_ovf;
        tok_x_max_u[x_tok]  = x_max;
        tok_dx_l1[x_tok]    = dx_l1;
    }
    const bool any_issue =
        __syncthreads_or(w_ovf0 != 0u || w_ovf1 != 0u || x_ovf != 0u || dw_l1_0 > 0.0f ||
                         dw_l1_1 > 0.0f || dx_l1 > 0.0f) != 0;

    if constexpr (Paired) {
        auto* out_s = reinterpret_cast<float*>(shared_raw);
#pragma unroll
        for (int mi = 0; mi < kWarpTilesM; ++mi) {
#pragma unroll
            for (int ni = 0; ni < kWarpTilesN; ++ni) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                    const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
                    const int local_t = warp_n * 16 + ni * 8 + tok_idx;
                    const int local_r = warp_m * (kWarpTilesM * 32) + mi * 32 + qp * 8 + col_idx;
                    out_s[local_t * BM + local_r] = c[mi][ni][i] * (1.0f / 1024.0f);
                }
            }
        }
        __syncthreads();
        for (int e = tid; e < tokens * (BM / 2); e += kThreads) {
            const int tok = e / (BM / 2);
            const int rl  = e % (BM / 2);
            const int row = m0_h + rl;
            if (row < half_n) {
                float g = out_s[tok * BM + rl];
                float u = out_s[tok * BM + rl + BM / 2];
                if (__builtin_expect(any_issue, false)) {
                    const bool g_fb =
                        tok_x_ovf[tok] != 0u || row_w_ovf[rl] != 0u ||
                        bf16_holder_exceeds(fabsf(g), tok_x_max_u[tok], tok_dx_l1[tok],
                                            row_w_max_u[rl], row_dw_l1[rl]);
                    const bool u_fb =
                        tok_x_ovf[tok] != 0u || row_w_ovf[rl + BM / 2] != 0u ||
                        bf16_holder_exceeds(fabsf(u), tok_x_max_u[tok], tok_dx_l1[tok],
                                            row_w_max_u[rl + BM / 2], row_dw_l1[rl + BM / 2]);
                    if (g_fb) {
                        g = dot_bf16_row_fp32(p.x + std::int64_t(token0 + tok) * p.k,
                                              p.weight + std::int64_t(row) * p.k, p.k);
                    }
                    if (u_fb) {
                        u = dot_bf16_row_fp32(p.x + std::int64_t(token0 + tok) * p.k,
                                              p.weight + std::int64_t(row + half_n) * p.k, p.k);
                    }
                }
                epilogue.apply_pair(output, row, token0 + tok, g, u);
            }
        }
    } else {
#pragma unroll
        for (int mi = 0; mi < kWarpTilesM; ++mi) {
#pragma unroll
            for (int ni = 0; ni < kWarpTilesN; ++ni) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                    const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
                    const int local_t = warp_n * 16 + ni * 8 + tok_idx;
                    const int local_r = warp_m * (kWarpTilesM * 32) + mi * 32 + qp * 8 + col_idx;
                    const int row     = m0 + local_r;
                    if (local_t < tokens && row < p.rows) {
                        const int tok = token0 + local_t;
                        float v       = c[mi][ni][i] * (1.0f / 1024.0f);
                        if (__builtin_expect(any_issue, false)) {
                            bool need_fb = (tok_x_ovf[local_t] != 0u || row_w_ovf[local_r] != 0u);
                            if (!need_fb &&
                                (tok_dx_l1[local_t] > 0.0f || row_dw_l1[local_r] > 0.0f)) {
                                const float after = epilogue.apply(row, tok, v);
                                const float ref_mag =
                                    isfinite(after) ? fminf(fabsf(v), fabsf(after)) : 0.0f;
                                need_fb = bf16_holder_exceeds(
                                    ref_mag, tok_x_max_u[local_t], tok_dx_l1[local_t],
                                    row_w_max_u[local_r], row_dw_l1[local_r]);
                            }
                            if (need_fb) {
                                v = dot_bf16_row_fp32(p.x + std::int64_t(tok) * p.k,
                                                      p.weight + std::int64_t(row) * p.k, p.k);
                            }
                        }
                        output.store(row, tok, epilogue.apply(row, tok, v));
                    }
                }
            }
        }
    }
}

} // namespace v100_bf16_hmma

template <bool Paired = false, class Output, class Epilogue>
void launch_bf16_volta_hmma(const Bf16A16Operands& p, Output output, Epilogue epilogue,
                            cudaStream_t stream) {
    if (p.k % 8 != 0) throw std::invalid_argument("BF16 Volta HMMA requires K divisible by 8");
    if (p.tokens <= 8) {
        const dim3 grid((p.rows + 31) / 32, (p.tokens + 7) / 8);
        if constexpr (!Paired) {
            if (p.rows <= 2560 && p.k >= 1024) {
                v100_bf16_hmma::bf16_volta_qpn_kernel<1, 16, false>
                    <<<grid, 512, 0, stream>>>(p, output, epilogue);
                CUDA_CHECK(cudaGetLastError());
                return;
            }
            if (p.rows <= 5120 && p.k >= 512) {
                v100_bf16_hmma::bf16_volta_qpn_kernel<1, 8, false>
                    <<<grid, 256, 0, stream>>>(p, output, epilogue);
                CUDA_CHECK(cudaGetLastError());
                return;
            }
        }
        v100_bf16_hmma::bf16_volta_qpn_kernel<1, 4, Paired>
            <<<grid, 128, 0, stream>>>(p, output, epilogue);
    } else if (p.tokens <= 16) {
        const dim3 grid((p.rows + 31) / 32, (p.tokens + 15) / 16);
        v100_bf16_hmma::bf16_volta_qpn_kernel<2, 4, Paired>
            <<<grid, 128, 0, stream>>>(p, output, epilogue);
    } else if (p.tokens <= 64 || p.rows < 128) {
        const dim3 grid((p.rows + 63) / 64, (p.tokens + 31) / 32);
        v100_bf16_hmma::bf16_volta_gemm_kernel<64, 32, 32, Paired>
            <<<grid, 128, 0, stream>>>(p, output, epilogue);
    } else {
        const dim3 grid((p.rows + 127) / 128, (p.tokens + 63) / 64);
        v100_bf16_hmma::bf16_volta_gemm_kernel<128, 64, 32, Paired>
            <<<grid, 256, 0, stream>>>(p, output, epilogue);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <class Output, class Epilogue>
void launch_bf16_volta_hmma_pair(const Bf16A16Operands& a, const Bf16A16Operands& b, Output out_a,
                                 Output out_b, Epilogue epilogue, cudaStream_t stream) {
    if (a.rows == b.rows && a.tokens == b.tokens && a.k == b.k && a.k % 8 == 0 && a.tokens <= 16) {
        if (a.tokens <= 8) {
            const dim3 grid((a.rows + 31) / 32, (a.tokens + 7) / 8, 2);
            if (a.rows <= 1280 && a.k >= 1024) {
                v100_bf16_hmma::bf16_volta_qpn_pair_kernel<1, 16>
                    <<<grid, 512, 0, stream>>>(a, b, out_a, out_b, epilogue);
            } else if (a.rows <= 2560 && a.k >= 512) {
                v100_bf16_hmma::bf16_volta_qpn_pair_kernel<1, 8>
                    <<<grid, 256, 0, stream>>>(a, b, out_a, out_b, epilogue);
            } else {
                v100_bf16_hmma::bf16_volta_qpn_pair_kernel<1, 4>
                    <<<grid, 128, 0, stream>>>(a, b, out_a, out_b, epilogue);
            }
        } else {
            const dim3 grid((a.rows + 31) / 32, (a.tokens + 15) / 16, 2);
            v100_bf16_hmma::bf16_volta_qpn_pair_kernel<2, 4>
                <<<grid, 128, 0, stream>>>(a, b, out_a, out_b, epilogue);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    launch_bf16_volta_hmma(a, out_a, epilogue, stream);
    launch_bf16_volta_hmma(b, out_b, epilogue, stream);
}

} // namespace ninfer::ops::detail
