#pragma once

#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/volta_quadpair.cuh"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/linear_attention/gated_delta_net/control/bf16/launch.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::detail::gdn_control {

namespace v100_hmma {

__device__ __forceinline__ float dot_bf16_k2048_fp32(const __nv_bfloat16* x_row,
                                                     const __nv_bfloat16* w_row) {
    float sum = 0.0f;
#pragma unroll 1
    for (int k = 0; k < 2048; k += 8) {
        const uint4 xv = common::load_ldg<uint4>(x_row + k);
        const uint4 wv = common::load_ldg<uint4>(w_row + k);
        const float2 x0 = common::bf16x2_bits_to_float2(xv.x);
        const float2 x1 = common::bf16x2_bits_to_float2(xv.y);
        const float2 x2 = common::bf16x2_bits_to_float2(xv.z);
        const float2 x3 = common::bf16x2_bits_to_float2(xv.w);
        const float2 w0 = common::bf16x2_bits_to_float2(wv.x);
        const float2 w1 = common::bf16x2_bits_to_float2(wv.y);
        const float2 w2 = common::bf16x2_bits_to_float2(wv.z);
        const float2 w3 = common::bf16x2_bits_to_float2(wv.w);
        sum             = fmaf(x0.x, w0.x, sum);
        sum             = fmaf(x0.y, w0.y, sum);
        sum             = fmaf(x1.x, w1.x, sum);
        sum             = fmaf(x1.y, w1.y, sum);
        sum             = fmaf(x2.x, w2.x, sum);
        sum             = fmaf(x2.y, w2.y, sum);
        sum             = fmaf(x3.x, w3.x, sum);
        sum             = fmaf(x3.y, w3.y, sum);
    }
    return sum;
}

// Native Volta m8n8k4 HMMA GDN control projection (32 a-rows + 32 b-rows, K=2048).
// One 128-thread CTA computes all 64 rows for BN=32 tokens with fused softplus/sigmoid epilogue,
// zero workspace, 7.5 KiB SMEM, 1-tile-ahead register prefetch, and exact FP32 range fallback.
__global__ __launch_bounds__(128, 4) void n64_k2048_volta_hmma_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ a_weight,
    const __nv_bfloat16* __restrict__ b_weight, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, float* __restrict__ g_out, float* __restrict__ beta_out,
    int tokens) {
    constexpr int kHeads   = 32;
    constexpr int kHidden  = 2048;
    constexpr int kBN      = 32;
    constexpr int kBK      = 32;
    constexpr int kStride  = kBK + 8; // 40 halves = 80 B (16B aligned)
    constexpr int kKTiles  = kHidden / kBK;

    __shared__ __align__(16) half w_s[2 * kHeads * kStride];
    __shared__ __align__(16) half x_s[kBN * kStride];
    __shared__ unsigned s_w_ovf[2 * kHeads];
    __shared__ unsigned s_w_max_u[2 * kHeads];
    __shared__ float s_dw_l1[2 * kHeads];
    __shared__ unsigned s_x_ovf[kBN];
    __shared__ unsigned s_x_max_u[kBN];
    __shared__ float s_dx_l1[kBN];

    const int tid    = int(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int qp     = (lane >> 2) & 3;
    const int r      = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m = warp & 1; // 0 = a_weight (g), 1 = b_weight (beta)
    const int warp_n = warp >> 1;

    const int token0 = int(blockIdx.x) * kBN;
    const int count  = min(kBN, tokens - token0);

    const int row_l = tid >> 2;        // 0..31
    const int k_l   = (tid & 3) * 8;   // 0, 8, 16, 24

    const auto* wa_ptr = a_weight + std::int64_t(row_l) * kHidden;
    const auto* wb_ptr = b_weight + std::int64_t(row_l) * kHidden;
    const auto* x_ptr  = row_l < count ? (x + std::int64_t(token0 + row_l) * kHidden) : nullptr;

    unsigned wa_ovf = 0u, wb_ovf = 0u, x_ovf = 0u;
    unsigned wa_max = 0u, wb_max = 0u, x_max = 0u;
    float dwa_l1 = 0.0f, dwb_l1 = 0.0f, dx_l1 = 0.0f;

    const auto conv_store_w = [&](half* dst, uint4 raw, unsigned& ovf, unsigned& max_u,
                                  float& err_l1) {
        const unsigned words[4]{raw.x, raw.y, raw.z, raw.w};
        __align__(16) half2 h[4];
        unsigned bad = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned lo = words[j] & 0x7fffu;
            const unsigned hi = (words[j] >> 16) & 0x7fffu;
            const float2 f    = common::bf16x2_bits_to_float2(words[j]);
            h[j]              = __floats2half2_rn(f.x * 64.0f, f.y * 64.0f);
            max_u             = max(max_u, max(lo, hi));
            bad |= unsigned((lo != 0u && (lo - 0x3400u) >= 0x1080u) ||
                            (hi != 0u && (hi - 0x3400u) >= 0x1080u));
        }
        if (__builtin_expect(bad != 0u, false)) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned lo = words[j] & 0x7fffu;
                const unsigned hi = (words[j] >> 16) & 0x7fffu;
                if (lo >= 0x4480u || hi >= 0x4480u) {
                    ovf = 1u;
                } else if ((lo != 0u && lo < 0x3400u) || (hi != 0u && hi < 0x3400u)) {
                    const float2 f  = common::bf16x2_bits_to_float2(words[j]);
                    const float2 hf = __half22float2(h[j]);
                    err_l1 +=
                        fabsf(f.x - hf.x * (1.0f / 64.0f)) + fabsf(f.y - hf.y * (1.0f / 64.0f));
                }
            }
        }
        common::store_vec(dst, *reinterpret_cast<const uint4*>(h));
    };

    const auto conv_store_x = [&](half* dst, uint4 raw) {
        const unsigned words[4]{raw.x, raw.y, raw.z, raw.w};
        __align__(16) half2 h[4];
        unsigned bad = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned lo = words[j] & 0x7fffu;
            const unsigned hi = (words[j] >> 16) & 0x7fffu;
            const float2 f    = common::bf16x2_bits_to_float2(words[j]);
            h[j]              = __floats2half2_rn(f.x * 16.0f, f.y * 16.0f);
            x_max             = max(x_max, max(lo, hi));
            bad |= unsigned((lo != 0u && (lo - 0x3500u) >= 0x1080u) ||
                            (hi != 0u && (hi - 0x3500u) >= 0x1080u));
        }
        if (__builtin_expect(bad != 0u, false)) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned lo = words[j] & 0x7fffu;
                const unsigned hi = (words[j] >> 16) & 0x7fffu;
                if (lo >= 0x4580u || hi >= 0x4580u) {
                    x_ovf = 1u;
                } else if ((lo != 0u && lo < 0x3500u) || (hi != 0u && hi < 0x3500u)) {
                    const float2 f  = common::bf16x2_bits_to_float2(words[j]);
                    const float2 hf = __half22float2(h[j]);
                    dx_l1 +=
                        fabsf(f.x - hf.x * (1.0f / 16.0f)) + fabsf(f.y - hf.y * (1.0f / 16.0f));
                }
            }
        }
        common::store_vec(dst, *reinterpret_cast<const uint4*>(h));
    };

    // Prefetch first K-tile into registers.
    uint4 rwa = common::load_ldg<uint4>(wa_ptr + k_l);
    uint4 rwb = common::load_ldg<uint4>(wb_ptr + k_l);
    uint4 rx  = x_ptr ? common::load_ldg<uint4>(x_ptr + k_l) : uint4{0u, 0u, 0u, 0u};

    float c[2][8]{};

#pragma unroll 1
    for (int kt = 0; kt < kKTiles; ++kt) {
        conv_store_w(w_s + row_l * kStride + k_l, rwa, wa_ovf, wa_max, dwa_l1);
        conv_store_w(w_s + (kHeads + row_l) * kStride + k_l, rwb, wb_ovf, wb_max, dwb_l1);
        conv_store_x(x_s + row_l * kStride + k_l, rx);
        __syncthreads();

        if (kt + 1 < kKTiles) {
            const int nk = (kt + 1) * kBK + k_l;
            rwa          = common::load_ldg<uint4>(wa_ptr + nk);
            rwb          = common::load_ldg<uint4>(wb_ptr + nk);
            rx           = x_ptr ? common::load_ldg<uint4>(x_ptr + nk) : uint4{0u, 0u, 0u, 0u};
        }

#pragma unroll
        for (int k8 = 0; k8 < kBK; k8 += 8) {
            const int wr   = warp_m * kHeads + qp * 8 + r;
            const uint4 bv = common::load_vec<uint4>(w_s + wr * kStride + k8);
            const uint4 a0 = common::load_vec<uint4>(x_s + (warp_n * 16 + r) * kStride + k8);
            const uint4 a1 = common::load_vec<uint4>(x_s + (warp_n * 16 + 8 + r) * kStride + k8);
            volta_qpn_mma(c[0], a0.x, a0.y, bv.x, bv.y);
            volta_qpn_mma(c[1], a1.x, a1.y, bv.x, bv.y);
            volta_qpn_mma(c[0], a0.z, a0.w, bv.z, bv.w);
            volta_qpn_mma(c[1], a1.z, a1.w, bv.z, bv.w);
        }
        __syncthreads();
    }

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
    wa_ovf = reduce4_or(wa_ovf);
    wb_ovf = reduce4_or(wb_ovf);
    x_ovf  = reduce4_or(row_l < count ? x_ovf : 0u);
    wa_max = reduce4_max(wa_max);
    wb_max = reduce4_max(wb_max);
    x_max  = reduce4_max(row_l < count ? x_max : 0u);
    dwa_l1 = reduce4_sum(dwa_l1);
    dwb_l1 = reduce4_sum(dwb_l1);
    dx_l1  = reduce4_sum(row_l < count ? dx_l1 : 0.0f);
    if ((lane & 3) == 0) {
        s_w_ovf[row_l]           = wa_ovf;
        s_w_max_u[row_l]         = wa_max;
        s_dw_l1[row_l]           = dwa_l1;
        s_w_ovf[kHeads + row_l]  = wb_ovf;
        s_w_max_u[kHeads + row_l] = wb_max;
        s_dw_l1[kHeads + row_l]  = dwb_l1;
        s_x_ovf[row_l]           = x_ovf;
        s_x_max_u[row_l]         = x_max;
        s_dx_l1[row_l]           = dx_l1;
    }
    const bool any_issue =
        __syncthreads_or(wa_ovf != 0u || wb_ovf != 0u || x_ovf != 0u || dwa_l1 > 0.0f ||
                         dwb_l1 > 0.0f || dx_l1 > 0.0f) != 0;

#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            const int local_t = warp_n * 16 + ni * 8 + tok_idx;
            if (local_t < count) {
                const int head             = qp * 8 + col_idx;
                const int w_slot           = warp_m * kHeads + head;
                const int tok              = token0 + local_t;
                const std::int64_t out_idx = std::int64_t(tok) * kHeads + head;
                float val                  = c[ni][i] * (1.0f / 1024.0f);
                if (__builtin_expect(any_issue, false)) {
                    bool need_fb = (s_w_ovf[w_slot] != 0u || s_x_ovf[local_t] != 0u);
                    if (!need_fb && (s_dx_l1[local_t] > 0.0f || s_dw_l1[w_slot] > 0.0f)) {
                        const float xm    = __uint_as_float(s_x_max_u[local_t] << 16);
                        const float wm    = __uint_as_float(s_w_max_u[w_slot] << 16);
                        const float bound = 2.0f * (s_dx_l1[local_t] * wm + xm * s_dw_l1[w_slot]);
                        float tol;
                        if (warp_m == 0) {
                            const float shifted = val + dt_bias[head];
                            // |d/dx ln(softplus(x))| <= 1 / max(1, x) for all real x.
                            tol = isfinite(shifted) ? (1e-6f * fmaxf(1.0f, shifted)) : -1.0f;
                        } else {
                            // |d/dx ln(sigmoid(x))| <= 1 and |d/dx sigmoid(x)| <= 0.25.
                            tol = 1e-6f;
                        }
                        if (!isfinite(bound) || bound > tol) need_fb = true;
                    }
                    if (need_fb) {
                        val = dot_bf16_k2048_fp32(
                            x + std::int64_t(tok) * kHidden,
                            (warp_m ? b_weight : a_weight) + std::int64_t(head) * kHidden);
                    }
                }
                if (warp_m == 0) {
                    g_out[out_idx] =
                        -expf(a_log[head]) * common::softplus(val + dt_bias[head]);
                } else {
                    beta_out[out_idx] = common::sigmoid(val);
                }
            }
        }
    }
}

} // namespace v100_hmma

inline void launch_n64_k2048_v100_hmma(const Inputs& in, GdnControlOutputs out,
                                       cudaStream_t stream) {
    const int tokens = in.x.ne[1];
    const dim3 grid(static_cast<unsigned>((tokens + 31) / 32));
    v100_hmma::n64_k2048_volta_hmma_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(in.x.data), static_cast<const __nv_bfloat16*>(in.a),
        static_cast<const __nv_bfloat16*>(in.b), static_cast<const float*>(in.a_log.data),
        static_cast<const float*>(in.dt_bias.data), static_cast<float*>(out.g.data),
        static_cast<float*>(out.beta.data), tokens);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail::gdn_control
