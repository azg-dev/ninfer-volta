#include "ops/linear/projection/q4/v100/volta_qpn.h"

#include "core/device.h"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/cuda/volta_quadpair.cuh"
#include "ops/common/host/operands.h"
#include "ops/common/numeric/convert.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail {
namespace {

__device__ __forceinline__ void scan_bf16_pair_err(unsigned word, unsigned& mx, float& err,
                                                   float& l1) {
    const unsigned lo = word & 0x7fffu;
    const unsigned hi = (word >> 16) & 0x7fffu;
    mx                = max(mx, max(lo, hi));
    if (lo < 0x7f80u) l1 += __uint_as_float(lo << 16);
    if (hi < 0x7f80u) l1 += __uint_as_float(hi << 16);
    if (lo != 0u && lo < 0x3700u) {
        if (lo < 0x0080u)
            mx = 0x7fffu;
        else
            err += fminf(__uint_as_float(lo << 16), 0x1p-25f);
    }
    if (hi != 0u && hi < 0x3700u) {
        if (hi < 0x0080u)
            mx = 0x7fffu;
        else
            err += fminf(__uint_as_float(hi << 16), 0x1p-25f);
    }
}

__device__ __forceinline__ float q4_nibble_f32(unsigned shifted) {
    // Bit-exact IEEE-754 float: (16.0f + u) - 24.0f == u - 8.0f for u in [0..15] (0 F2F/XU ops).
    return __uint_as_float((shifted & 0x00780000u) | 0x41800000u) - 24.0f;
}

__device__ __forceinline__ float q4_dot_word_f32_unscaled(unsigned word, const __nv_bfloat16* x8,
                                                          float acc) {
    const uint4 raw_x = __ldg(reinterpret_cast<const uint4*>(x8));
    const float2 f0   = common::bf16x2_bits_to_float2(raw_x.x);
    const float2 f1   = common::bf16x2_bits_to_float2(raw_x.y);
    const float2 f2   = common::bf16x2_bits_to_float2(raw_x.z);
    const float2 f3   = common::bf16x2_bits_to_float2(raw_x.w);
    const unsigned p4 = word ^ 0x88888888u;
    acc               = fmaf(q4_nibble_f32(p4 << 19), f0.x, acc);
    acc               = fmaf(q4_nibble_f32(p4 << 15), f0.y, acc);
    acc               = fmaf(q4_nibble_f32(p4 << 11), f1.x, acc);
    acc               = fmaf(q4_nibble_f32(p4 << 7), f1.y, acc);
    acc               = fmaf(q4_nibble_f32(p4 << 3), f2.x, acc);
    acc               = fmaf(q4_nibble_f32(p4 >> 1), f2.y, acc);
    acc               = fmaf(q4_nibble_f32(p4 >> 5), f3.x, acc);
    acc               = fmaf(q4_nibble_f32(p4 >> 9), f3.y, acc);
    return acc;
}

__device__ __forceinline__ float q4_dot_word_f32_smem(unsigned word, const float4* sx2, float acc) {
    const float4 a0   = sx2[0];
    const float4 a1   = sx2[1];
    const unsigned p4 = word ^ 0x88888888u;
    acc               = fmaf(q4_nibble_f32(p4 << 19), a0.x, acc);
    acc               = fmaf(q4_nibble_f32(p4 << 15), a0.y, acc);
    acc               = fmaf(q4_nibble_f32(p4 << 11), a0.z, acc);
    acc               = fmaf(q4_nibble_f32(p4 << 7), a0.w, acc);
    acc               = fmaf(q4_nibble_f32(p4 << 3), a1.x, acc);
    acc               = fmaf(q4_nibble_f32(p4 >> 1), a1.y, acc);
    acc               = fmaf(q4_nibble_f32(p4 >> 5), a1.z, acc);
    acc               = fmaf(q4_nibble_f32(p4 >> 9), a1.w, acc);
    return acc;
}

template <bool CacheX>
__device__ __forceinline__ float q4_group_gemv_exact_scale(const uint4& cw0, const uint4& cw1,
                                                           std::uint16_t sc_bits,
                                                           const __nv_bfloat16* x,
                                                           const float4* s_x4, int g, float acc,
                                                           float grp_l1, float outer_k,
                                                           float& err_acc) {
    // Four independent 16-term FP32 accumulators shorten the FMA dependency chain to depth <= 18
    // (improving both ILP and deterministic Higham rounding bound).
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    if constexpr (CacheX) {
        const float4* sx = s_x4 + g * 16;
        g0               = q4_dot_word_f32_smem(cw0.x, sx + 0, g0);
        g1               = q4_dot_word_f32_smem(cw0.y, sx + 2, g1);
        g2               = q4_dot_word_f32_smem(cw0.z, sx + 4, g2);
        g3               = q4_dot_word_f32_smem(cw0.w, sx + 6, g3);
        g0               = q4_dot_word_f32_smem(cw1.x, sx + 8, g0);
        g1               = q4_dot_word_f32_smem(cw1.y, sx + 10, g1);
        g2               = q4_dot_word_f32_smem(cw1.z, sx + 12, g2);
        g3               = q4_dot_word_f32_smem(cw1.w, sx + 14, g3);
    } else {
        const int kbase = g * 64;
        g0              = q4_dot_word_f32_unscaled(cw0.x, x + kbase + 0, g0);
        g1              = q4_dot_word_f32_unscaled(cw0.y, x + kbase + 8, g1);
        g2              = q4_dot_word_f32_unscaled(cw0.z, x + kbase + 16, g2);
        g3              = q4_dot_word_f32_unscaled(cw0.w, x + kbase + 24, g3);
        g0              = q4_dot_word_f32_unscaled(cw1.x, x + kbase + 32, g0);
        g1              = q4_dot_word_f32_unscaled(cw1.y, x + kbase + 40, g1);
        g2              = q4_dot_word_f32_unscaled(cw1.z, x + kbase + 48, g2);
        g3              = q4_dot_word_f32_unscaled(cw1.w, x + kbase + 56, g3);
    }
    const float gsum = (g0 + g1) + (g2 + g3);
    const float sc_f = __half2float(__ushort_as_half(sc_bits));
    if constexpr (CacheX) {
        // Per-row per-group Higham bound: 160 * |sc| * ||x_g||_1 + (k_groups + 4) * |gsum * sc|.
        err_acc = fmaf(fabsf(sc_f), fmaf(outer_k, fabsf(gsum), 160.0f * grp_l1), err_acc);
    }
    return fmaf(gsum, sc_f, acc);
}

// Exact infinite-precision Q4 x FP16 x BF16 warp dot product over 20 16-bit exponent bands
// covering [-160, +160) (every finite product q*sc*x has <= 20 significant bits, so summing up
// to 262,144 terms per band in IEEE FP64 is exact with zero rounding error) followed by Shewchuk
// Grow-Expansion in lane 0. Eliminates arbitrary-range cross-group cancellation up to 2^305 : 1.
__device__ __forceinline__ void q4_bucket_accum_term(double p, double* buckets, double& nf_acc) {
    if (p == 0.0) return;
    if (!isfinite(p)) {
        nf_acc += p;
        return;
    }
    const int e =
        static_cast<int>((static_cast<std::uint64_t>(__double_as_longlong(p)) >> 52) & 0x7ffu) -
        1023;
    const int b = min(19, max(0, (e + 160) >> 4));
    atomicAdd(buckets + b, p);
}

__device__ __forceinline__ void q4_bucket_accum_word(unsigned word, double sc,
                                                     const __nv_bfloat16* x8, double* buckets,
                                                     double& nf_acc) {
    const uint4 raw_x    = __ldg(reinterpret_cast<const uint4*>(x8));
    const unsigned xw[4] = {raw_x.x, raw_x.y, raw_x.z, raw_x.w};
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const unsigned byte = (word >> (8 * b)) & 0xffu;
        const int q0        = (static_cast<int>(byte & 0x0fu) ^ 0x08) - 0x08;
        const int q1        = (static_cast<int>(byte >> 4) ^ 0x08) - 0x08;
        const float2 xv     = common::bf16x2_bits_to_float2(xw[b]);
        q4_bucket_accum_term((static_cast<double>(q0) * sc) * static_cast<double>(xv.x), buckets,
                             nf_acc);
        q4_bucket_accum_term((static_cast<double>(q1) * sc) * static_cast<double>(xv.y), buckets,
                             nf_acc);
    }
}

__device__ __noinline__ float q4_warp_exact_dot_prepacked(
    const __nv_bfloat16* __restrict__ xt, const uint4* __restrict__ c_tile,
    const std::uint16_t* __restrict__ s_tile, int k_groups, int lane, double* __restrict__ buckets,
    double* __restrict__ exp_buf) {
    if (lane < 20) buckets[lane] = 0.0;
    __syncwarp();
    double nf_acc = 0.0;
    for (int g = lane; g < k_groups; g += 32) {
        const double sc =
            static_cast<double>(__half2float(__ushort_as_half(s_tile[static_cast<std::int64_t>(g) * 32])));
        const uint4 c0  = c_tile[static_cast<std::int64_t>(g) * 64];
        const uint4 c1  = c_tile[static_cast<std::int64_t>(g) * 64 + 32];
        const int kbase = g * 64;
        q4_bucket_accum_word(c0.x, sc, xt + kbase + 0, buckets, nf_acc);
        q4_bucket_accum_word(c0.y, sc, xt + kbase + 8, buckets, nf_acc);
        q4_bucket_accum_word(c0.z, sc, xt + kbase + 16, buckets, nf_acc);
        q4_bucket_accum_word(c0.w, sc, xt + kbase + 24, buckets, nf_acc);
        q4_bucket_accum_word(c1.x, sc, xt + kbase + 32, buckets, nf_acc);
        q4_bucket_accum_word(c1.y, sc, xt + kbase + 40, buckets, nf_acc);
        q4_bucket_accum_word(c1.z, sc, xt + kbase + 48, buckets, nf_acc);
        q4_bucket_accum_word(c1.w, sc, xt + kbase + 56, buckets, nf_acc);
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) nf_acc += __shfl_down_sync(0xffffffffu, nf_acc, d);
    __syncwarp();
    if (lane != 0) return 0.0f;
    if (!isfinite(nf_acc) || nf_acc != 0.0) return static_cast<float>(nf_acc);

    int len = 0;
    for (int b = 0; b < 20; ++b) {
        double q = buckets[b];
        if (q == 0.0) continue;
        int out_len = 0;
        for (int i = 0; i < len; ++i) {
            const double s   = q + exp_buf[i];
            const double bv  = s - q;
            const double err = (q - (s - bv)) + (exp_buf[i] - bv);
            if (err != 0.0) exp_buf[out_len++] = err;
            q = s;
        }
        if (q != 0.0) exp_buf[out_len++] = q;
        len = out_len;
    }
    if (len == 0) return 0.0f;
    const double hi = exp_buf[len - 1];
    const double lo = (len >= 2) ? exp_buf[len - 2] : 0.0;
    float f         = static_cast<float>(hi);
    // Preserve sticky direction of non-overlapping tail `lo` when `hi` is an exact FP32 value
    // (including exact BF16 midpoints) so subsequent bf16_rn(f) matches exact real rounding.
    if (lo != 0.0 && isfinite(f) && static_cast<double>(f) == hi && f != 0.0f) {
        const unsigned bits  = __float_as_uint(f);
        const bool same_sign = ((f > 0.0f) == (lo > 0.0));
        if (same_sign) {
            if ((bits & 0x7fffffffu) < 0x7f7fffffu) f = __uint_as_float(bits + 1u);
        } else {
            f = __uint_as_float(bits - 1u);
        }
    }
    return f;
}

__device__ __forceinline__ float bf16_midpoint_margin(float val, float& bf16_err) {
    if (!isfinite(val)) {
        bf16_err = 0.0f;
        return 0.0f;
    }
    const float b      = __bfloat162float(common::bf16_rn(val));
    bf16_err           = fabsf(val - b);
    const unsigned ua  = __float_as_uint(fabsf(val));
    const unsigned exp = ua & 0x7f800000u;
    if (exp < 0x04800000u) return 0.0f;
    const float half_u_hi = __uint_as_float(exp - (8u << 23));
    const float half_u_lo = ((ua & 0x007fffffu) == 0u) ? (0.5f * half_u_hi) : half_u_hi;
    return fmaxf(0.0f, half_u_lo - bf16_err);
}

// Accumulate one 64-element Q4 group via exact unscaled FP16 HMMA (q in [-8..+7] has zero FP16
// rounding error), then apply the FP16 group scale once in FP32 via 4 warp shuffles. Eliminates
// both weight-side FP16 rounding error and FP16 scale*q overflow for all finite scales <= 65504.
template <int Tiles>
__device__ __forceinline__ void q4_group_mma_exact_scale(float (&c)[Tiles][8], const uint4& cw0,
                                                         const uint4& cw1, std::uint16_t sc_bits,
                                                         const __nv_bfloat16* x, int g, int k,
                                                         int tokens, int lane, int r, half2 bias) {
    float gc[Tiles][8]{};
    const unsigned words[8] = {cw0.x, cw0.y, cw0.z, cw0.w, cw1.x, cw1.y, cw1.z, cw1.w};
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const unsigned p4 = words[w] ^ 0x88888888u;
        half2 b[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned byte = (p4 >> (8 * j)) & 0xffu;
            const unsigned bits = ((byte & 0x0fu) | ((byte & 0xf0u) << 12)) | 0x64006400u;
            b[j]                = __hsub2(*reinterpret_cast<const half2*>(&bits), bias);
        }
        const auto* bv  = reinterpret_cast<const unsigned*>(b);
        const int kbase = g * 64 + w * 8;
#pragma unroll
        for (int tile = 0; tile < Tiles; ++tile) {
            const int tok = tile * 8 + r;
            half2 a[4];
            if (tok < tokens) {
                const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                    x + static_cast<std::int64_t>(tok) * k + kbase));
                const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 fv = __bfloat1622float2(pairs[j]);
                    a[j]            = __floats2half2_rn(fv.x, fv.y);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) a[j] = __half2half2(__ushort_as_half(0));
            }
            const auto* av = reinterpret_cast<const unsigned*>(a);
            volta_qpn_mma(gc[tile], av[0], av[1], bv[0], bv[1]);
            volta_qpn_mma(gc[tile], av[2], av[3], bv[2], bv[3]);
        }
    }
    const float sc_f = __half2float(__ushort_as_half(sc_bits));
    const int base_l = lane & 0x0e;
    const float s0   = __shfl_sync(0xffffffffu, sc_f, base_l);
    const float s1   = __shfl_sync(0xffffffffu, sc_f, base_l | 1);
    const float s4   = __shfl_sync(0xffffffffu, sc_f, base_l | 16);
    const float s5   = __shfl_sync(0xffffffffu, sc_f, base_l | 17);
#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
        c[tile][0] = fmaf(gc[tile][0], s0, c[tile][0]);
        c[tile][1] = fmaf(gc[tile][1], s1, c[tile][1]);
        c[tile][2] = fmaf(gc[tile][2], s0, c[tile][2]);
        c[tile][3] = fmaf(gc[tile][3], s1, c[tile][3]);
        c[tile][4] = fmaf(gc[tile][4], s4, c[tile][4]);
        c[tile][5] = fmaf(gc[tile][5], s5, c[tile][5]);
        c[tile][6] = fmaf(gc[tile][6], s4, c[tile][6]);
        c[tile][7] = fmaf(gc[tile][7], s5, c[tile][7]);
    }
}

// Dedicated T==1 bandwidth-bound VoltaQpn Q4 GEMV (zero HMMA padding, zero activation FP16
// rounding, 0-F2F FP32 bit-decode, optional 8 KiB SMEM x staging, kBlk=2 512B weight prefetching).
template <int RowTiles, bool CacheX>
__global__ __launch_bounds__(128, 8) void q4_volta_qpn_gemv_t1_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint16_t* __restrict__ scales, __nv_bfloat16* __restrict__ out, int rows, int k) {
    constexpr int kSplitK = 4;
    __shared__ float4 s_x4[CacheX ? 512 : 1]; // 8,192 B when k <= 2048 (8 CTAs/SM in 96 KiB SMEM)
    __shared__ float s_grp_l1[CacheX ? 32 : 1];
    __shared__ float cs[kSplitK][32];
    __shared__ float cs_err[CacheX ? kSplitK : 1][32];
    __shared__ double s_exact[kSplitK][40]; // 1,280 B (20 buckets + 20 Shewchuk expansion / warp)
    __shared__ unsigned s_tok_max[kSplitK];
    __shared__ float s_tok_l1_w[kSplitK];
    __shared__ unsigned s_scale_max[kSplitK];
    __shared__ std::uint8_t s_row_fb[32];

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int qp   = (lane >> 2) & 3;
    const int r    = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int wrow = qp * 8 + r;

    // Scan x once for non-finite / extreme / subnormal inputs, per-group L1 norms, and SMEM cache.
    const int k8     = k >> 3;
    const auto* x_u4 = reinterpret_cast<const uint4*>(x);
    unsigned mx      = 0u;
    float dummy_err  = 0.0f;
    float l1         = 0.0f;
    for (int idx = tid; idx < k8; idx += 128) {
        const uint4 raw = __ldg(x_u4 + idx);
        float gl1       = 0.0f;
        scan_bf16_pair_err(raw.x, mx, dummy_err, gl1);
        scan_bf16_pair_err(raw.y, mx, dummy_err, gl1);
        scan_bf16_pair_err(raw.z, mx, dummy_err, gl1);
        scan_bf16_pair_err(raw.w, mx, dummy_err, gl1);
        l1 += gl1;
        if constexpr (CacheX) {
            const float2 f0   = common::bf16x2_bits_to_float2(raw.x);
            const float2 f1   = common::bf16x2_bits_to_float2(raw.y);
            const float2 f2   = common::bf16x2_bits_to_float2(raw.z);
            const float2 f3   = common::bf16x2_bits_to_float2(raw.w);
            s_x4[idx * 2 + 0] = make_float4(f0.x, f0.y, f1.x, f1.y);
            s_x4[idx * 2 + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
            // k % 64 == 0 => k8 % 8 == 0: every 8-lane subwarp owns one exact 64-element group.
            float gsum_l1 = gl1;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1)
                gsum_l1 += __shfl_xor_sync(0xffffffffu, gsum_l1, off, 8);
            if ((tid & 7) == 0) s_grp_l1[idx >> 3] = gsum_l1;
        }
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) {
        mx = max(mx, __shfl_down_sync(0xffffffffu, mx, d));
        l1 += __shfl_down_sync(0xffffffffu, l1, d);
    }
    if (lane == 0) {
        s_tok_max[warp]  = mx;
        s_tok_l1_w[warp] = l1;
    }
    __syncthreads();

    const unsigned tok_mx =
        max(max(s_tok_max[0], s_tok_max[1]), max(s_tok_max[2], s_tok_max[3]));
    const bool tok_fb  = (tok_mx >= 0x4700u) || (tok_mx != 0u && tok_mx < 0x1000u);
    const float tok_l1 = s_tok_l1_w[0] + s_tok_l1_w[1] + s_tok_l1_w[2] + s_tok_l1_w[3];

    const int k_groups   = k >> 6;
    const float outer_k  = static_cast<float>(k_groups + 4);
    const int base_g     = k_groups >> 2;
    const int rem_g      = k_groups & 3;
    const int g0         = warp * base_g + (warp < rem_g ? warp : rem_g);
    const int gend       = g0 + base_g + (warp < rem_g ? 1 : 0);

    for (int rt = 0; rt < RowTiles; ++rt) {
        const int tile_idx = static_cast<int>(blockIdx.x) * RowTiles + rt;
        const int row0     = tile_idx * 32;
        if (row0 >= rows) break;

        const auto* codes_pre = reinterpret_cast<const uint4*>(codes) +
                                static_cast<std::int64_t>(tile_idx) * k_groups * 64 + lane;
        const std::uint16_t* scales_pre =
            scales + static_cast<std::int64_t>(tile_idx) * k_groups * 32 + lane;

        float acc       = 0.0f;
        float err_acc   = 0.0f;
        unsigned max_sc = 0u;
        int g           = g0;
        for (; g + 2 <= gend; g += 2) {
            const uint4 cw0_a        = __ldcs(codes_pre + static_cast<std::int64_t>(g) * 64);
            const uint4 cw1_a        = __ldcs(codes_pre + static_cast<std::int64_t>(g) * 64 + 32);
            const std::uint16_t sc_a = __ldcs(scales_pre + static_cast<std::int64_t>(g) * 32);
            const uint4 cw0_b        = __ldcs(codes_pre + static_cast<std::int64_t>(g + 1) * 64);
            const uint4 cw1_b        = __ldcs(codes_pre + static_cast<std::int64_t>(g + 1) * 64 + 32);
            const std::uint16_t sc_b = __ldcs(scales_pre + static_cast<std::int64_t>(g + 1) * 32);
            max_sc = max(max_sc, max(static_cast<unsigned>(sc_a) & 0x7fffu,
                                     static_cast<unsigned>(sc_b) & 0x7fffu));
            acc    = q4_group_gemv_exact_scale<CacheX>(
                cw0_a, cw1_a, sc_a, x, s_x4, g, acc, CacheX ? s_grp_l1[g] : 0.0f, outer_k, err_acc);
            acc    = q4_group_gemv_exact_scale<CacheX>(cw0_b, cw1_b, sc_b, x, s_x4, g + 1, acc,
                                                       CacheX ? s_grp_l1[g + 1] : 0.0f, outer_k,
                                                       err_acc);
        }
        for (; g < gend; ++g) {
            const uint4 cw0         = __ldcs(codes_pre + static_cast<std::int64_t>(g) * 64);
            const uint4 cw1         = __ldcs(codes_pre + static_cast<std::int64_t>(g) * 64 + 32);
            const std::uint16_t sc0 = __ldcs(scales_pre + static_cast<std::int64_t>(g) * 32);
            max_sc                  = max(max_sc, static_cast<unsigned>(sc0) & 0x7fffu);
            acc                     = q4_group_gemv_exact_scale<CacheX>(
                cw0, cw1, sc0, x, s_x4, g, acc, CacheX ? s_grp_l1[g] : 0.0f, outer_k, err_acc);
        }

        cs[warp][wrow] = acc;
        if constexpr (CacheX) cs_err[warp][wrow] = err_acc;
#pragma unroll
        for (int d = 16; d; d >>= 1) max_sc = max(max_sc, __shfl_down_sync(0xffffffffu, max_sc, d));
        if (lane == 0) s_scale_max[warp] = max_sc;
        __syncthreads();

        bool any_fb = false;
        if (warp == 0) {
            const unsigned tile_max_sc =
                max(max(s_scale_max[0], s_scale_max[1]), max(s_scale_max[2], s_scale_max[3]));
            const bool any_sc_fb = (tile_max_sc >= 0x7c00u);
            const float max_sc_f =
                any_sc_fb ? 0.0f
                          : __half2float(__ushort_as_half(static_cast<std::uint16_t>(tile_max_sc)));
            const float val  = cs[0][lane] + cs[1][lane] + cs[2][lane] + cs[3][lane];
            const int row    = row0 + lane;
            const bool live  = row < rows;
            float tile_max_y = (live && isfinite(val)) ? fabsf(val) : 0.0f;
#pragma unroll
            for (int d = 16; d; d >>= 1)
                tile_max_y = fmaxf(tile_max_y, __shfl_xor_sync(0xffffffffu, tile_max_y, d));
            const float rel_y =
                (live && isfinite(val) && tile_max_y > 0.0f) ? (val / tile_max_y) : 0.0f;
            float sq_sum = rel_y * rel_y;
#pragma unroll
            for (int d = 16; d; d >>= 1) sq_sum += __shfl_xor_sync(0xffffffffu, sq_sum, d);
            const double tile_l2 = double(tile_max_y) * sqrt(double(sq_sum));
            // Deterministic per-row Higham accumulation bound (4x16 inner tree + per-group scale
            // + split-K) plus post-BF16 rounding residual & midpoint-margin check so final published
            // BF16 output is provably within A16 rel_l2 < 1/256 and gross < 2/256.
            double err_bound;
            if constexpr (CacheX) {
                const float r_err =
                    cs_err[0][lane] + cs_err[1][lane] + cs_err[2][lane] + cs_err[3][lane];
                err_bound = double(r_err) * 0x1p-24;
            } else {
                err_bound = 8.0 * double(max_sc_f) * double(tok_l1) *
                            ((24.0 + double(k_groups)) * 0x1p-24);
            }
            float max_err_b = live ? static_cast<float>(err_bound) : 0.0f;
#pragma unroll
            for (int d = 16; d; d >>= 1)
                max_err_b = fmaxf(max_err_b, __shfl_xor_sync(0xffffffffu, max_err_b, d));
            float bf16_err          = 0.0f;
            const float margin      = bf16_midpoint_margin(val, bf16_err);
            const bool may_flip     = !isfinite(val) || (err_bound > 0.0 && err_bound >= double(margin));
            const double row_post_e = (live && isfinite(val)) ? (double(bf16_err) + err_bound) : 0.0;
            const double rel_e =
                (live && isfinite(val) && tile_max_y > 0.0f) ? (row_post_e / double(tile_max_y)) : 0.0;
            float sq_e = static_cast<float>(rel_e * rel_e);
#pragma unroll
            for (int d = 16; d; d >>= 1) sq_e += __shfl_xor_sync(0xffffffffu, sq_e, d);
            const double post_err_l2 =
                (tile_max_y > 0.0f) ? (double(tile_max_y) * sqrt(double(sq_e)))
                                    : (5.656854249492381 * double(max_err_b));
            const double true_l2_lb = fmax(0.0, tile_l2 - 5.656854249492381 * double(max_err_b));
            const bool tile_exceeded =
                (err_bound > 0.0003 * tile_l2) || (post_err_l2 > 0.00385 * true_l2_lb);
            const bool need_fb =
                live && (any_sc_fb || tok_fb || !isfinite(val) || !isfinite(err_bound) ||
                         (may_flip &&
                          (tile_exceeded || (row_post_e > 0.0075 * double(tile_max_y)))));
            cs[0][lane]    = val;
            s_row_fb[lane] = need_fb ? 1u : 0u;
            any_fb         = __any_sync(0xffffffffu, need_fb) != 0;
        }
        if (__builtin_expect(__syncthreads_or(any_fb) != 0, false)) {
            for (int local = warp; local < 32; local += kSplitK) {
                if (!s_row_fb[local]) continue;
                const int src_lane = ((local >> 3) << 2) | (local & 3) | ((local & 4) << 2);
                const auto* c_tile = reinterpret_cast<const uint4*>(codes) +
                                     static_cast<std::int64_t>(tile_idx) * k_groups * 64 + src_lane;
                const auto* s_tile =
                    scales + static_cast<std::int64_t>(tile_idx) * k_groups * 32 + src_lane;
                const float exact_val = q4_warp_exact_dot_prepacked(
                    x, c_tile, s_tile, k_groups, lane, s_exact[warp], s_exact[warp] + 20);
                if (lane == 0) cs[0][local] = exact_val;
            }
            __syncthreads();
        }
        if (warp == 0 && row0 + lane < rows) out[row0 + lane] = common::bf16_rn(cs[0][lane]);
        if (rt + 1 < RowTiles) __syncthreads();
    }
}

// Native Volta QPN HMMA projection for prepacked QuantLayout::VoltaQpn Q4_G64_FP16 weights.
// Uses 4 split-K warps (128 threads), 8 CTAs/SM for Tiles=1 (T<=8), coalesced 512B code loads,
// 64B scale loads, 4 row-tiles/CTA (128 rows/CTA) for wide heads, exact unscaled Q4 HMMA with
// FP32 group scaling, and scale-invariant FP64 cancellation/exception fallback.
template <int Tiles, int RowTiles>
__global__ __launch_bounds__(128, Tiles == 1 ? 8 : 4) void q4_volta_qpn_projection_kernel(
    const __nv_bfloat16* __restrict__ x_all, const std::uint8_t* __restrict__ codes,
    const std::uint16_t* __restrict__ scales, __nv_bfloat16* __restrict__ out, int rows, int k,
    int total_tokens) {
    constexpr int kSplitK = 4;
    __shared__ alignas(16) float cs[kSplitK][Tiles * 8 * 32];
    __shared__ unsigned s_tok_max[kSplitK][Tiles * 8];
    __shared__ float s_tok_err_w[kSplitK][Tiles * 8];
    __shared__ float s_tok_l1_w[kSplitK][Tiles * 8];
    __shared__ float s_tok_err[Tiles * 8];
    __shared__ float s_tok_l1[Tiles * 8];
    __shared__ std::uint8_t s_tok_fb[Tiles * 8];
    __shared__ unsigned s_scale_max[kSplitK];
    __shared__ std::uint8_t s_row_fb[Tiles * 8][32];

    const int tid    = static_cast<int>(threadIdx.x);
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const int qp     = (lane >> 2) & 3;
    const int r      = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int token0 = static_cast<int>(blockIdx.y) * (Tiles * 8);
    const int tokens = min(Tiles * 8, total_tokens - token0);
    const auto* x    = x_all + static_cast<std::int64_t>(token0) * k;

    const int k8 = k >> 3;
    for (int t = 0; t < tokens; ++t) {
        const auto* xt_u4 =
            reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(t) * k);
        unsigned mx = 0u;
        float err   = 0.0f;
        float l1    = 0.0f;
        for (int idx = tid; idx < k8; idx += 128) {
            const uint4 raw = __ldg(xt_u4 + idx);
            scan_bf16_pair_err(raw.x, mx, err, l1);
            scan_bf16_pair_err(raw.y, mx, err, l1);
            scan_bf16_pair_err(raw.z, mx, err, l1);
            scan_bf16_pair_err(raw.w, mx, err, l1);
        }
#pragma unroll
        for (int d = 16; d; d >>= 1) {
            mx = max(mx, __shfl_down_sync(0xffffffffu, mx, d));
            err += __shfl_down_sync(0xffffffffu, err, d);
            l1 += __shfl_down_sync(0xffffffffu, l1, d);
        }
        if (lane == 0) {
            s_tok_max[warp][t]   = mx;
            s_tok_err_w[warp][t] = err;
            s_tok_l1_w[warp][t]  = l1;
        }
    }
    __syncthreads();

    if (tid < tokens) {
        const unsigned mx = max(max(s_tok_max[0][tid], s_tok_max[1][tid]),
                                max(s_tok_max[2][tid], s_tok_max[3][tid]));
        const float err =
            s_tok_err_w[0][tid] + s_tok_err_w[1][tid] + s_tok_err_w[2][tid] + s_tok_err_w[3][tid];
        const float l1 =
            s_tok_l1_w[0][tid] + s_tok_l1_w[1][tid] + s_tok_l1_w[2][tid] + s_tok_l1_w[3][tid];
        s_tok_fb[tid]  = (mx >= 0x4700u) ? 1u : 0u;
        s_tok_err[tid] = err;
        s_tok_l1[tid]  = l1;
    }
    __syncthreads();

    const int k_groups = k >> 6;
    const int base_g   = k_groups >> 2;
    const int rem_g    = k_groups & 3;
    const int g0       = warp * base_g + (warp < rem_g ? warp : rem_g);
    const int gend     = g0 + base_g + (warp < rem_g ? 1 : 0);
    const half2 bias   = __half2half2(__ushort_as_half(0x6408)); // 1032.0f

    for (int rt = 0; rt < RowTiles; ++rt) {
        const int tile_idx = static_cast<int>(blockIdx.x) * RowTiles + rt;
        const int row0     = tile_idx * 32;
        if (row0 >= rows) break;

        const auto* codes_pre =
            reinterpret_cast<const uint4*>(codes) +
            static_cast<std::int64_t>(tile_idx) * k_groups * 64 + lane;
        const std::uint16_t* scales_pre =
            scales + static_cast<std::int64_t>(tile_idx) * k_groups * 32 + lane;

        float c[Tiles][8]{};
        unsigned max_sc = 0u;
        for (int g = g0; g < gend; ++g) {
            const uint4 cw0         = __ldcs(codes_pre + static_cast<std::int64_t>(g) * 64);
            const uint4 cw1         = __ldcs(codes_pre + static_cast<std::int64_t>(g) * 64 + 32);
            const std::uint16_t sc0 = __ldcs(scales_pre + static_cast<std::int64_t>(g) * 32);
            max_sc                  = max(max_sc, static_cast<unsigned>(sc0) & 0x7fffu);
            q4_group_mma_exact_scale<Tiles>(c, cw0, cw1, sc0, x, g, k, tokens, lane, r, bias);
        }

#pragma unroll
        for (int tile = 0; tile < Tiles; ++tile) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tok  = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                const int cl   = (i & 1) | (lane & 2) | ((i >> 2) << 2);
                const int ltok = tile * 8 + tok;
                cs[warp][ltok * 32 + volta_qpn_partial_col(ltok, qp * 8 + cl)] = c[tile][i];
            }
        }
#pragma unroll
        for (int d = 16; d; d >>= 1) max_sc = max(max_sc, __shfl_down_sync(0xffffffffu, max_sc, d));
        if (lane == 0) s_scale_max[warp] = max_sc;
        __syncthreads();

        const unsigned tile_max_sc =
            max(max(s_scale_max[0], s_scale_max[1]), max(s_scale_max[2], s_scale_max[3]));
        const bool any_sc_fb = (tile_max_sc >= 0x7c00u);
        const float max_sc_f =
            any_sc_fb ? 0.0f
                      : __half2float(__ushort_as_half(static_cast<std::uint16_t>(tile_max_sc)));

        bool any_fb          = any_sc_fb;
        const double acc_eps = (68.0 + double(k_groups)) * 0x1p-24;
        for (int t = warp; t < tokens; t += kSplitK) {
            const int pe    = t * 32 + volta_qpn_partial_col(t, lane);
            const float val = cs[0][pe] + cs[1][pe] + cs[2][pe] + cs[3][pe];
            cs[0][pe]       = val;
            const bool live = (row0 + lane) < rows;
            float tmax      = (live && isfinite(val)) ? fabsf(val) : 0.0f;
#pragma unroll
            for (int d = 16; d; d >>= 1)
                tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, d));
            const float rel_y = (live && isfinite(val) && tmax > 0.0f) ? (val / tmax) : 0.0f;
            float sq_sum      = rel_y * rel_y;
#pragma unroll
            for (int d = 16; d; d >>= 1) sq_sum += __shfl_xor_sync(0xffffffffu, sq_sum, d);
            const double tl2 = double(tmax) * sqrt(double(sq_sum));
            const double err_bound =
                8.0 * double(max_sc_f) * (double(s_tok_err[t]) + double(s_tok_l1[t]) * acc_eps);
            float bf16_err          = 0.0f;
            const float margin      = bf16_midpoint_margin(val, bf16_err);
            const bool may_flip     = !isfinite(val) || (err_bound > 0.0 && err_bound >= double(margin));
            const double row_post_e = (live && isfinite(val)) ? (double(bf16_err) + err_bound) : 0.0;
            const double rel_e =
                (live && isfinite(val) && tmax > 0.0f) ? (row_post_e / double(tmax)) : 0.0;
            float sq_e = static_cast<float>(rel_e * rel_e);
#pragma unroll
            for (int d = 16; d; d >>= 1) sq_e += __shfl_xor_sync(0xffffffffu, sq_e, d);
            const double post_err_l2 =
                (tmax > 0.0f) ? (double(tmax) * sqrt(double(sq_e)))
                              : (5.656854249492381 * err_bound);
            const double true_l2_lb = fmax(0.0, tl2 - 5.656854249492381 * err_bound);
            const bool tile_exceeded =
                (err_bound > 0.0003 * tl2) || (post_err_l2 > 0.00385 * true_l2_lb);
            const bool need_fb =
                live && (any_sc_fb || (s_tok_fb[t] != 0u) || !isfinite(val) ||
                         (may_flip &&
                          (tile_exceeded || (row_post_e > 0.0075 * double(tmax)))));
            s_row_fb[t][lane] = need_fb ? 1u : 0u;
            if (need_fb) any_fb = true;
        }
        if (__builtin_expect(__syncthreads_or(any_fb) != 0, false)) {
            // cs[1..3] is dead (>= 3,072 B for Tiles=1, 6,144 B for Tiles=2); reuse 1,280 B for
            // per-warp 20-bucket + 20-expansion exact accumulation (0 extra SMEM bytes).
            double* s_exact = reinterpret_cast<double*>(cs[1]) + warp * 40;
            for (int e = warp; e < tokens * 32; e += kSplitK) {
                const int ltok  = e >> 5;
                const int local = e & 31;
                if (!s_row_fb[ltok][local]) continue;
                const int row = row0 + local;
                if (row >= rows) continue;
                const int pe       = ltok * 32 + volta_qpn_partial_col(ltok, local);
                const int src_lane = ((local >> 3) << 2) | (local & 3) | ((local & 4) << 2);
                const auto* xt     = x + static_cast<std::int64_t>(ltok) * k;
                const auto* c_tile = reinterpret_cast<const uint4*>(codes) +
                                     static_cast<std::int64_t>(tile_idx) * k_groups * 64 + src_lane;
                const auto* s_tile =
                    scales + static_cast<std::int64_t>(tile_idx) * k_groups * 32 + src_lane;
                const float exact_val = q4_warp_exact_dot_prepacked(
                    xt, c_tile, s_tile, k_groups, lane, s_exact, s_exact + 20);
                if (lane == 0) cs[0][pe] = exact_val;
            }
            __syncthreads();
        }
        for (int e = tid; e < tokens * 32; e += 128) {
            const int ltok  = e >> 5;
            const int local = e & 31;
            const int row   = row0 + local;
            if (row < rows) {
                const int pe = ltok * 32 + volta_qpn_partial_col(ltok, local);
                out[static_cast<std::int64_t>(token0 + ltok) * rows + row] =
                    common::bf16_rn(cs[0][pe]);
            }
        }
        if (rt + 1 < RowTiles) __syncthreads();
    }
}

void validate_q4_volta_qpn_operands(const Tensor& x, const Weight& weight, const Tensor& out) {
    namespace operand        = common::operand;
    constexpr const char* op = "q4 volta_qpn linear";
    if (weight.qtype != QType::Q4_G64_FP16 || weight.layout != QuantLayout::VoltaQpn ||
        weight.scale_dtype != DType::FP16 || weight.group_size != 64u || weight.group != 64) {
        throw std::invalid_argument(std::string(op) + ": invalid VoltaQpn Q4_G64_FP16 metadata");
    }
    if (weight.n <= 0 || weight.k <= 0 || x.ne[1] <= 0 || (weight.n % 32) != 0 ||
        (weight.k % 64) != 0) {
        throw std::invalid_argument(std::string(op) +
                                    ": requires positive N%32, K%64, and positive T");
    }
    const std::int32_t groups        = weight.k / 64;
    const std::int64_t scale_row_b   = static_cast<std::int64_t>(groups) * 2;
    const std::int64_t scale_plane_b = scale_row_b * weight.n;
    if (weight.ndim != 2 || weight.shape[0] != weight.n || weight.shape[1] != weight.k ||
        weight.shape[2] != 1 || weight.shape[3] != 1 || weight.padded_shape[0] != weight.n ||
        weight.padded_shape[1] != weight.k || weight.padded_shape[2] != 1 ||
        weight.padded_shape[3] != 1) {
        throw std::invalid_argument(std::string(op) + ": inconsistent Q4 shape layout");
    }
    const bool has_scale_strides = weight.scale_nb[0] != 0 || weight.scale_nb[1] != 0;
    if (has_scale_strides &&
        (weight.scale_ne[0] != groups || weight.scale_ne[1] != weight.n ||
         weight.scale_ne[2] != 1 || weight.scale_ne[3] != 1 || weight.scale_nb[0] != 2 ||
         weight.scale_nb[1] != scale_row_b || weight.scale_nb[2] != scale_plane_b ||
         weight.scale_nb[3] != scale_plane_b)) {
        throw std::invalid_argument(std::string(op) + ": inconsistent Q4 scale layout");
    }
    if (weight.payload == nullptr || weight.qhigh != nullptr || weight.high_plane_bytes != 0 ||
        !operand::aligned(x.data, 16) || !operand::aligned(out.data, 16) ||
        !operand::aligned(weight.qdata, 16) || !operand::aligned(weight.scales, 4)) {
        throw std::invalid_argument(std::string(op) + ": invalid or misaligned operand planes");
    }
    const std::uint64_t code_bytes =
        static_cast<std::uint64_t>(weight.n) * static_cast<std::uint64_t>(weight.k / 2);
    const std::uint64_t scale_bytes = static_cast<std::uint64_t>(scale_plane_b);
    const auto backing              = operand::range(weight.payload, weight.payload_bytes, op);
    const auto codes_range          = operand::range(weight.qdata, code_bytes, op);
    const auto scales_range         = operand::range(weight.scales, scale_bytes, op);
    if (codes_range.begin < backing.begin || codes_range.end > backing.end ||
        scales_range.begin < backing.begin || scales_range.end > backing.end ||
        operand::overlaps(codes_range, scales_range)) {
        throw std::invalid_argument(std::string(op) + ": weight planes exceed or overlap backing");
    }
    const auto x_range   = operand::range(x, op);
    const auto out_range = operand::range(out, op);
    operand::disjoint(out_range, x_range, op);
    operand::disjoint(out_range, codes_range, op);
    operand::disjoint(out_range, scales_range, op);
}

template <int Tiles, int RowTiles>
void launch_impl(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    const int rows                         = weight.n;
    const int k                            = weight.k;
    const std::int64_t total_tokens        = x.ne[1];
    constexpr std::int64_t kMaxChunkTokens = 32768LL * (Tiles * 8);
    const auto* x_base                     = static_cast<const __nv_bfloat16*>(x.data);
    const auto* codes                      = static_cast<const std::uint8_t*>(weight.qdata);
    const auto* scales                     = static_cast<const std::uint16_t*>(weight.scales);
    auto* out_base                         = static_cast<__nv_bfloat16*>(out.data);
    const unsigned grid_x =
        static_cast<unsigned>((rows + RowTiles * 32 - 1) / (RowTiles * 32));
    for (std::int64_t tok0 = 0; tok0 < total_tokens;) {
        const int chunk_tokens = static_cast<int>(std::min(kMaxChunkTokens, total_tokens - tok0));
        const dim3 grid(grid_x, static_cast<unsigned>((chunk_tokens + Tiles * 8 - 1) / (Tiles * 8)));
        q4_volta_qpn_projection_kernel<Tiles, RowTiles><<<grid, 128, 0, stream>>>(
            x_base + tok0 * k, codes, scales, out_base + tok0 * rows, rows, k, chunk_tokens);
        CUDA_CHECK(cudaGetLastError());
        tok0 += chunk_tokens;
    }
}

void ensure_q4_gemv_smem_carveout(cudaStream_t stream) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return;
    static std::atomic<std::uint64_t> configured_mask{0u};
    const std::uint64_t bit = std::uint64_t(1) << dev;
    if ((configured_mask.load(std::memory_order_acquire) & bit) != 0u) return;
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &status) != cudaSuccess ||
        status != cudaStreamCaptureStatusNone) {
        return;
    }
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    if ((configured_mask.load(std::memory_order_relaxed) & bit) != 0u) return;
    if (cudaFuncSetAttribute(q4_volta_qpn_gemv_t1_kernel<4, true>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared) == cudaSuccess &&
        cudaFuncSetAttribute(q4_volta_qpn_gemv_t1_kernel<1, true>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared) == cudaSuccess) {
        configured_mask.fetch_or(bit, std::memory_order_release);
    }
}

} // namespace

void launch_q4_volta_qpn_projection(const Tensor& x, const Weight& weight, Tensor& out,
                                    cudaStream_t stream) {
    validate_q4_volta_qpn_operands(x, weight, out);
    const bool wide_rows = weight.n >= 4096;
    if (x.ne[1] == 1) {
        const auto* x_ptr  = static_cast<const __nv_bfloat16*>(x.data);
        const auto* codes  = static_cast<const std::uint8_t*>(weight.qdata);
        const auto* scales = static_cast<const std::uint16_t*>(weight.scales);
        auto* out_ptr      = static_cast<__nv_bfloat16*>(out.data);
        const bool cache_x = weight.k <= 2048;
        if (cache_x) ensure_q4_gemv_smem_carveout(stream);
        if (wide_rows) {
            const unsigned grid_x = static_cast<unsigned>((weight.n + 127) / 128);
            if (cache_x) {
                q4_volta_qpn_gemv_t1_kernel<4, true>
                    <<<grid_x, 128, 0, stream>>>(x_ptr, codes, scales, out_ptr, weight.n, weight.k);
            } else {
                q4_volta_qpn_gemv_t1_kernel<4, false>
                    <<<grid_x, 128, 0, stream>>>(x_ptr, codes, scales, out_ptr, weight.n, weight.k);
            }
        } else {
            const unsigned grid_x = static_cast<unsigned>((weight.n + 31) / 32);
            if (cache_x) {
                q4_volta_qpn_gemv_t1_kernel<1, true>
                    <<<grid_x, 128, 0, stream>>>(x_ptr, codes, scales, out_ptr, weight.n, weight.k);
            } else {
                q4_volta_qpn_gemv_t1_kernel<1, false>
                    <<<grid_x, 128, 0, stream>>>(x_ptr, codes, scales, out_ptr, weight.n, weight.k);
            }
        }
        CUDA_CHECK(cudaGetLastError());
    } else if (x.ne[1] <= 8) {
        if (wide_rows)
            launch_impl<1, 4>(x, weight, out, stream);
        else
            launch_impl<1, 1>(x, weight, out, stream);
    } else {
        if (wide_rows)
            launch_impl<2, 4>(x, weight, out, stream);
        else
            launch_impl<2, 1>(x, weight, out, stream);
    }
}

} // namespace ninfer::ops::detail
