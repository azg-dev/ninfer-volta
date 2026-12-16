#include "ops/moe/kernels/cuda/block_scaled/nvfp4/v100/h2048_i512_e256_k8.h"

#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/common/quant/nvfp4.cuh"
#include "ops/linear/kernels/volta/prepared_qpn.cuh"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/resolve.cuh"
#include "ops/moe/kernels/cuda/output.cuh"
#include "ops/moe/kernels/cuda/routing/topk.cuh"
#include "ops/moe/routed_swiglu/cuda/v100_softcap_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <type_traits>

namespace ninfer {
void register_device_teardown_callback(void (*fn)(int device_id)) noexcept;
}

namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048 {
namespace {

constexpr int H = Shape::hidden;       // 2048
constexpr int I = Shape::intermediate; // 512
constexpr int E = Shape::experts;      // 256
constexpr int K = Shape::top_k;        // 8

namespace nvfp4  = block_scaled::nvfp4;
namespace common = ninfer::ops::common;
namespace v100   = ninfer::ops::detail::moe_routed::v100_softcap;

using v100::fp8_pair_to_half2;
using v100::inverse_pow2;
using v100::nvfp4_word_to_half2x4;

__device__ __forceinline__ bool is_normal_f32(float x) {
    const unsigned exp = __float_as_uint(x) & 0x7f800000u;
    return exp != 0u && exp != 0x7f800000u;
}

__device__ __forceinline__ float v100_silu_mul_safe(float g, float u) {
    if (__builtin_expect(g > -87.0f && g < 88.0f, true)) {
        const float p = __fdividef(g, 1.0f + __expf(-g)) * u;
        if (__builtin_expect(!is_normal_f32(p) && g != 0.0f && u != 0.0f, false))
            return __int_as_float(0x7f800000);
        return p;
    }
    if (g <= -87.0f && u != 0.0f) return __int_as_float(0x7f800000);
    const float p = common::silu(g) * u;
    if (__builtin_expect(!is_normal_f32(p) && g != 0.0f && u != 0.0f, false))
        return __int_as_float(0x7f800000);
    return p;
}

__device__ __forceinline__ bool try_hoist_div_scale(float inv, float divisor, float& out_f) {
    const float f = inv / divisor;
    out_f         = f;
    return is_normal_f32(inv) && is_normal_f32(divisor) && is_normal_f32(f);
}

__device__ __forceinline__ bool try_hoist_down_scale(float inv, float cval, float divisor,
                                                     float& out_f) {
    if (cval == 0.0f) {
        out_f = 0.0f;
        return is_normal_f32(inv) && is_normal_f32(divisor);
    }
    const float prod = inv * cval;
    const float f    = prod / divisor;
    out_f            = f;
    return is_normal_f32(inv) && is_normal_f32(cval) && is_normal_f32(divisor) &&
           is_normal_f32(prod) && is_normal_f32(f);
}

__device__ __forceinline__ float scale_by_divisor(float val, float inv_scale, float divisor) {
    float f;
    float res;
    if (__builtin_expect(try_hoist_div_scale(inv_scale, divisor, f), true)) {
        res = val * f;
    } else {
        res = static_cast<float>((static_cast<double>(val) * static_cast<double>(inv_scale)) /
                                 static_cast<double>(divisor));
    }
    if (__builtin_expect(!is_normal_f32(res) && val != 0.0f, false))
        return __int_as_float(0x7f800000);
    return res;
}

__device__ __forceinline__ float scale_down_val(float val, float inv_scale, float divisor,
                                                float coeff) {
    float f;
    if (__builtin_expect(try_hoist_down_scale(inv_scale, coeff, divisor, f), true)) return val * f;
    return static_cast<float>(
        (static_cast<double>(val) * static_cast<double>(inv_scale) * static_cast<double>(coeff)) /
        static_cast<double>(divisor));
}

__device__ __forceinline__ bool expert_active(ExpertSubsetKind subset, const int* mask,
                                              ExpertMatrixDeviceView gate_up,
                                              ExpertMatrixDeviceView down, int expert) {
    return expert >= 0 && expert_in_subset(subset, mask, expert) &&
           nvfp4::resolve<true>(gate_up, expert).codes != nullptr &&
           nvfp4::resolve<true>(down, expert).codes != nullptr;
}

__device__ __forceinline__ float dot_bf16_k16_fast(float sum, unsigned word0, unsigned word1,
                                                   std::uint8_t scale_code, uint4 x0, uint4 x1) {
    const half2 sc = fp8_pair_to_half2(scale_code, scale_code);
    half2 w0[4], w1[4];
    nvfp4_word_to_half2x4(word0, sc, w0);
    nvfp4_word_to_half2x4(word1, sc, w1);

    const float2 a0 = common::bf16x2_bits_to_float2(x0.x);
    const float2 a1 = common::bf16x2_bits_to_float2(x0.y);
    const float2 a2 = common::bf16x2_bits_to_float2(x0.z);
    const float2 a3 = common::bf16x2_bits_to_float2(x0.w);
    {
        const float2 p0 = __half22float2(w0[0]);
        const float2 p1 = __half22float2(w0[1]);
        const float2 p2 = __half22float2(w0[2]);
        const float2 p3 = __half22float2(w0[3]);
        sum             = fmaf(a0.x, p0.x, fmaf(a2.x, p0.y, sum));
        sum             = fmaf(a0.y, p1.x, fmaf(a2.y, p1.y, sum));
        sum             = fmaf(a1.x, p2.x, fmaf(a3.x, p2.y, sum));
        sum             = fmaf(a1.y, p3.x, fmaf(a3.y, p3.y, sum));
    }
    const float2 b0 = common::bf16x2_bits_to_float2(x1.x);
    const float2 b1 = common::bf16x2_bits_to_float2(x1.y);
    const float2 b2 = common::bf16x2_bits_to_float2(x1.z);
    const float2 b3 = common::bf16x2_bits_to_float2(x1.w);
    {
        const float2 p0 = __half22float2(w1[0]);
        const float2 p1 = __half22float2(w1[1]);
        const float2 p2 = __half22float2(w1[2]);
        const float2 p3 = __half22float2(w1[3]);
        sum             = fmaf(b0.x, p0.x, fmaf(b2.x, p0.y, sum));
        sum             = fmaf(b0.y, p1.x, fmaf(b2.y, p1.y, sum));
        sum             = fmaf(b1.x, p2.x, fmaf(b3.x, p2.y, sum));
        sum             = fmaf(b1.y, p3.x, fmaf(b3.y, p3.y, sum));
    }
    return sum;
}

__device__ __forceinline__ float dot_fp32_k16_fast(float sum, uint2 packed, std::uint8_t scale_code,
                                                   const float4 (&x)[4]) {
    const half2 sc = fp8_pair_to_half2(scale_code, scale_code);
    half2 w0[4], w1[4];
    nvfp4_word_to_half2x4(packed.x, sc, w0);
    nvfp4_word_to_half2x4(packed.y, sc, w1);
    {
        const float2 p0 = __half22float2(w0[0]);
        const float2 p1 = __half22float2(w0[1]);
        const float2 p2 = __half22float2(w0[2]);
        const float2 p3 = __half22float2(w0[3]);
        sum             = fmaf(x[0].x, p0.x, fmaf(x[1].x, p0.y, sum));
        sum             = fmaf(x[0].y, p1.x, fmaf(x[1].y, p1.y, sum));
        sum             = fmaf(x[0].z, p2.x, fmaf(x[1].z, p2.y, sum));
        sum             = fmaf(x[0].w, p3.x, fmaf(x[1].w, p3.y, sum));
    }
    {
        const float2 p0 = __half22float2(w1[0]);
        const float2 p1 = __half22float2(w1[1]);
        const float2 p2 = __half22float2(w1[2]);
        const float2 p3 = __half22float2(w1[3]);
        sum             = fmaf(x[2].x, p0.x, fmaf(x[3].x, p0.y, sum));
        sum             = fmaf(x[2].y, p1.x, fmaf(x[3].y, p1.y, sum));
        sum             = fmaf(x[2].z, p2.x, fmaf(x[3].z, p2.y, sum));
        sum             = fmaf(x[2].w, p3.x, fmaf(x[3].w, p3.y, sum));
    }
    return sum;
}

__device__ __forceinline__ double silu_f64(double x) {
    return x >= 0.0 ? x / (1.0 + exp(-x)) : (x * exp(x)) / (1.0 + exp(x));
}

__device__ __forceinline__ float silu_mul_safe_f32(float g, float u) {
    // Guard against FP32 expf(-g) overflow or subnormal/zero underflow silently degrading silu(g)*u.
    // Emitting +Inf triggers the exact FP64 silu_f64 fallback with zero overhead on normal gates.
    if (__builtin_expect(g <= -87.0f && u != 0.0f, false)) return __int_as_float(0x7f800000);
    const float p = common::silu(g) * u;
    if (__builtin_expect(!is_normal_f32(p) && g != 0.0f && u != 0.0f, false))
        return __int_as_float(0x7f800000);
    return p;
}

__device__ __forceinline__ double dot_fp64_k16_f64(double sum, uint2 packed,
                                                   std::uint8_t scale_code, const double* x) {
    const half2 sc = fp8_pair_to_half2(scale_code, scale_code);
    half2 w0[4], w1[4];
    nvfp4_word_to_half2x4(packed.x, sc, w0);
    nvfp4_word_to_half2x4(packed.y, sc, w1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 p0 = __half22float2(w0[j]);
        const float2 p1 = __half22float2(w1[j]);
        sum             = fma(x[j], double(p0.x), fma(x[j + 4], double(p0.y), sum));
        sum             = fma(x[j + 8], double(p1.x), fma(x[j + 12], double(p1.y), sum));
    }
    return sum;
}

__device__ __forceinline__ double dot_bf16_k16_f64(double sum, unsigned w0_word, unsigned w1_word,
                                                   std::uint8_t scale_code, uint4 x0, uint4 x1) {
    const half2 sc = fp8_pair_to_half2(scale_code, scale_code);
    half2 w0[4], w1[4];
    nvfp4_word_to_half2x4(w0_word, sc, w0);
    nvfp4_word_to_half2x4(w1_word, sc, w1);
    const auto* b0 = reinterpret_cast<const __nv_bfloat16*>(&x0);
    const auto* b1 = reinterpret_cast<const __nv_bfloat16*>(&x1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 p0 = __half22float2(w0[j]);
        const float2 p1 = __half22float2(w1[j]);
        sum = fma(double(__bfloat162float(b0[j])), double(p0.x),
                  fma(double(__bfloat162float(b0[j + 4])), double(p0.y), sum));
        sum = fma(double(__bfloat162float(b1[j])), double(p1.x),
                  fma(double(__bfloat162float(b1[j + 4])), double(p1.y), sum));
    }
    return sum;
}

__device__ __forceinline__ int v100_moe_w_row(int row) {
    return (row & ~12) | ((row & 4) << 1) | ((row & 8) >> 1);
}

__device__ __forceinline__ int v100_moe_pcol32(int tok, int col) {
    return col ^ (tok & 5) ^ ((tok & 1) << 4);
}

__device__ __forceinline__ int v100_moe_pcol64(int tok, int col) {
    return col ^ (tok & 5);
}

__device__ __forceinline__ void decode_nvfp4_k32_to_smem(half* dst, uint4 w4, std::uint16_t sc16) {
    const half2 sc0 = fp8_pair_to_half2(sc16 & 255u, sc16 & 255u);
    const half2 sc1 = fp8_pair_to_half2((sc16 >> 8) & 255u, (sc16 >> 8) & 255u);
    __align__(16) half2 h[4];
    nvfp4_word_to_half2x4(w4.x, sc0, h);
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(h);
    nvfp4_word_to_half2x4(w4.y, sc0, h);
    *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(h);
    nvfp4_word_to_half2x4(w4.z, sc1, h);
    *reinterpret_cast<uint4*>(dst + 16) = *reinterpret_cast<const uint4*>(h);
    nvfp4_word_to_half2x4(w4.w, sc1, h);
    *reinterpret_cast<uint4*>(dst + 24) = *reinterpret_cast<const uint4*>(h);
}

// ---------- Decode T == 1 Direct Coalesced Vector Gate + Down ----------

__global__ __launch_bounds__(256) void vector_gate_t1(const __nv_bfloat16* __restrict__ x,
                                                      ExpertMatrixDeviceView gate_up_bank,
                                                      ExpertMatrixDeviceView down_bank,
                                                      const int* __restrict__ ids,
                                                      ExpertSubsetKind subset,
                                                      const int* __restrict__ mask,
                                                      TokenValidity validity,
                                                      float* __restrict__ activation) {
    if (!validity.contains(0)) return;
    const int route  = int(blockIdx.y);
    const int expert = ids[route];
    if (!expert_active(subset, mask, gate_up_bank, down_bank, expert)) return;
    const auto weight = nvfp4::resolve<true>(gate_up_bank, expert);

    constexpr int warps     = 8;
    constexpr int x_vectors = H / 8; // 256
    __shared__ uint4 input[x_vectors];
    input[threadIdx.x] = __ldg(reinterpret_cast<const uint4*>(x) + threadIdx.x);
    __syncthreads();

    const int row  = int(blockIdx.x) * warps + int(threadIdx.x) / 32;
    const int lane = int(threadIdx.x) & 31;
    const auto* g_row = weight.codes + std::int64_t(row) * (H / 2);
    const auto* u_row = weight.codes + std::int64_t(row + I) * (H / 2);

    float gate = 0.0f, up = 0.0f;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int g2           = p * 32 + lane; // 0..63 pairs of 16
        const uint4 gw         = __ldcs(reinterpret_cast<const uint4*>(g_row + g2 * 16));
        const std::uint16_t gs = __ldcs(reinterpret_cast<const std::uint16_t*>(
            weight.scales + common::nvfp4_scale_byte_offset(row, g2 * 2, H)));
        const uint4 uw         = __ldcs(reinterpret_cast<const uint4*>(u_row + g2 * 16));
        const std::uint16_t us = __ldcs(reinterpret_cast<const std::uint16_t*>(
            weight.scales + common::nvfp4_scale_byte_offset(row + I, g2 * 2, H)));

        const uint4 a0 = input[g2 * 4 + 0];
        const uint4 a1 = input[g2 * 4 + 1];
        const uint4 a2 = input[g2 * 4 + 2];
        const uint4 a3 = input[g2 * 4 + 3];

        gate = dot_bf16_k16_fast(gate, gw.x, gw.y, gs & 255u, a0, a1);
        gate = dot_bf16_k16_fast(gate, gw.z, gw.w, (gs >> 8) & 255u, a2, a3);
        up   = dot_bf16_k16_fast(up, uw.x, uw.y, us & 255u, a0, a1);
        up   = dot_bf16_k16_fast(up, uw.z, uw.w, (us >> 8) & 255u, a2, a3);
    }
    gate = scale_by_divisor(common::warp_reduce_sum(gate), 1.0f, weight.divisor);
    up   = scale_by_divisor(common::warp_reduce_sum(up), 1.0f, weight.divisor);
    if (!lane) activation[route * I + row] = silu_mul_safe_f32(gate, up);
}

__device__ __forceinline__ double2 gate_up_fallback_bf16_f64_inline(
    const __nv_bfloat16* __restrict__ x_bf16, int tok, nvfp4::Matrix weight, int out_r) {
    const auto* xb = x_bf16 + std::int64_t(tok) * H;
    double g_acc = 0.0, u_acc = 0.0;
    for (int g = 0; g < H / 16; ++g) {
        const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(xb + g * 16));
        const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(xb + g * 16 + 8));
        const uint2 gw = __ldg(reinterpret_cast<const uint2*>(
            weight.codes + std::int64_t(out_r) * (H / 2) + g * 8));
        const auto gs  = __ldg(weight.scales + common::nvfp4_scale_byte_offset(out_r, g, H));
        g_acc          = dot_bf16_k16_f64(g_acc, gw.x, gw.y, gs, x0, x1);
        const uint2 uw = __ldg(reinterpret_cast<const uint2*>(
            weight.codes + std::int64_t(out_r + I) * (H / 2) + g * 8));
        const auto us  = __ldg(weight.scales + common::nvfp4_scale_byte_offset(out_r + I, g, H));
        u_acc          = dot_bf16_k16_f64(u_acc, uw.x, uw.y, us, x0, x1);
    }
    const double inv_div = 1.0 / double(weight.divisor);
    return make_double2(g_acc * inv_div, u_acc * inv_div);
}

__device__ __noinline__ double2 gate_up_fallback_bf16_f64(const __nv_bfloat16* __restrict__ x_bf16,
                                                          int tok, nvfp4::Matrix weight, int out_r) {
    return gate_up_fallback_bf16_f64_inline(x_bf16, tok, weight, out_r);
}

struct VectorDownT1F64Ctx {
    const float* activation;
    const __nv_bfloat16* x_bf16;
    nvfp4::Matrix gu_w;
    nvfp4::Matrix down_w;
    float coeff;
    int route;
};

__device__ __noinline__ float vector_down_t1_row_f64(const VectorDownT1F64Ctx* ctx, int row,
                                                     int lane) {
    const float* xp        = ctx->activation + ctx->route * I + lane * 16;
    const nvfp4::Matrix dn = ctx->down_w;
    const auto code =
        __ldcs(reinterpret_cast<const uint2*>(dn.codes + std::int64_t(row) * (I / 2) + lane * 8));
    const auto sc    = __ldcs(dn.scales + common::nvfp4_scale_byte_offset(row, lane, I));
    const half sc_h  = __low2half(fp8_pair_to_half2(sc, sc));
    const half reb_h = __float2half_rn(16384.f);
    double sum       = 0.0;
#pragma unroll 1
    for (int i = 0; i < 16; ++i) {
        const float v = __ldg(xp + i);
        double xv;
        if (__builtin_expect(isfinite(v), true)) {
            xv = double(v);
        } else {
            const int out_r        = lane * 16 + i;
            const nvfp4::Matrix gu = ctx->gu_w;
            const auto* xb         = ctx->x_bf16;
            double g_acc = 0.0, u_acc = 0.0;
#pragma unroll 1
            for (int g = 0; g < H / 16; ++g) {
                const uint2 gw = __ldg(reinterpret_cast<const uint2*>(
                    gu.codes + std::int64_t(out_r) * (H / 2) + g * 8));
                const half gsc = __low2half(fp8_pair_to_half2(
                    __ldg(gu.scales + common::nvfp4_scale_byte_offset(out_r, g, H)), 0u));
                const uint2 uw = __ldg(reinterpret_cast<const uint2*>(
                    gu.codes + std::int64_t(out_r + I) * (H / 2) + g * 8));
                const half usc = __low2half(fp8_pair_to_half2(
                    __ldg(gu.scales + common::nvfp4_scale_byte_offset(out_r + I, g, H)), 0u));
#pragma unroll 1
                for (int k = 0; k < 16; ++k) {
                    const double xk  = double(__bfloat162float(__ldg(xb + g * 16 + k)));
                    const unsigned gn = (((k < 8) ? gw.x : gw.y) >> ((k & 7) * 4)) & 0xfu;
                    const unsigned un = (((k < 8) ? uw.x : uw.y) >> ((k & 7) * 4)) & 0xfu;
                    const unsigned gh = ((gn & 8u) << 12) | ((gn & 7u) << 9);
                    const unsigned uh = ((un & 8u) << 12) | ((un & 7u) << 9);
                    const double gw_d = double(__half2float(
                        __hmul(__hmul(__ushort_as_half(static_cast<unsigned short>(gh)), reb_h),
                               gsc)));
                    const double uw_d = double(__half2float(
                        __hmul(__hmul(__ushort_as_half(static_cast<unsigned short>(uh)), reb_h),
                               usc)));
                    g_acc = fma(xk, gw_d, g_acc);
                    u_acc = fma(xk, uw_d, u_acc);
                }
            }
            const double inv_d = 1.0 / double(gu.divisor);
            xv                 = silu_f64(g_acc * inv_d) * (u_acc * inv_d);
        }
        const unsigned word  = (i < 8) ? code.x : code.y;
        const unsigned nib   = (word >> ((i & 7) * 4)) & 0xfu;
        const unsigned hbits = ((nib & 8u) << 12) | ((nib & 7u) << 9);
        const float wf =
            __half2float(__hmul(__hmul(__ushort_as_half(static_cast<unsigned short>(hbits)), reb_h),
                                sc_h));
        sum = fma(xv, double(wf), sum);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    return float((sum * double(ctx->coeff)) / double(dn.divisor));
}

template <int Rows, class Output>
__global__ __launch_bounds__(K * 32, 4) void vector_down_t1(
    const float* __restrict__ activation, const __nv_bfloat16* __restrict__ x_bf16,
    ExpertMatrixDeviceView gate_up_bank, ExpertMatrixDeviceView down_bank,
    const int* __restrict__ ids, const float* __restrict__ coefficients, ExpertSubsetKind subset,
    const int* __restrict__ mask, const __nv_bfloat16* __restrict__ shared_out,
    const float* __restrict__ shared_beta, Output destination) {
    __shared__ float values[K][Rows];
    __shared__ VectorDownT1F64Ctx f64_ctx[K];
    const int route = int(threadIdx.x) / 32;
    const int lane  = int(threadIdx.x) & 31;
    const bool live = destination.is_live(0);

    float sums[Rows]{};
    if (live) {
        const int expert = ids[route];
        if (expert_active(subset, mask, gate_up_bank, down_bank, expert)) {
            const auto weight = nvfp4::resolve<true>(down_bank, expert);
            // I = 512 => 32 groups of 16 => exact 1 group per lane!
            const float* xp = activation + route * I + lane * 16;
            const float4 src[4]{__ldg(reinterpret_cast<const float4*>(xp)),
                                __ldg(reinterpret_cast<const float4*>(xp + 4)),
                                __ldg(reinterpret_cast<const float4*>(xp + 8)),
                                __ldg(reinterpret_cast<const float4*>(xp + 12))};
            bool src_nonfinite = false;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                src_nonfinite |= !isfinite(src[q].x) || !isfinite(src[q].y) || !isfinite(src[q].z) ||
                                 !isfinite(src[q].w);
            }
            const bool any_src_nf = __any_sync(0xffffffffu, src_nonfinite);
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const int row   = int(blockIdx.x) * Rows + r;
                const auto code = __ldcs(reinterpret_cast<const uint2*>(
                    weight.codes + std::int64_t(row) * (I / 2) + lane * 8));
                const auto sc =
                    __ldcs(weight.scales + common::nvfp4_scale_byte_offset(row, lane, I));
                sums[r] = dot_fp32_k16_fast(sums[r], code, sc, src);
            }
            const float coeff = coefficients[route];
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const float reduced = common::warp_reduce_sum(sums[r]);
                const float out_v   = scale_down_val(reduced, 1.0f, weight.divisor, coeff);
                const bool need_f64 =
                    __any_sync(0xffffffffu, any_src_nf || !isfinite(reduced) || !isfinite(out_v));
                if (__builtin_expect(need_f64, false)) {
                    if (lane == 0) {
                        f64_ctx[route] = {activation, x_bf16,
                                          nvfp4::resolve<true>(gate_up_bank, expert), weight,
                                          coeff, route};
                    }
                    __syncwarp();
                    sums[r] = vector_down_t1_row_f64(&f64_ctx[route], int(blockIdx.x) * Rows + r,
                                                     lane);
                } else {
                    sums[r] = out_v;
                }
            }
        }
    }
    if (!lane) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) values[route][r] = sums[r];
    }
    __syncthreads();

    if (int(threadIdx.x) < Rows) {
        const int row = int(blockIdx.x) * Rows + int(threadIdx.x);
        float result  = 0.0f;
        if (live) {
#pragma unroll
            for (int j = 0; j < K; ++j) result += values[j][threadIdx.x];
            if (shared_out) result = fmaf(shared_beta[0], __bfloat162float(shared_out[row]), result);
        }
        destination.store(row, destination.initial(row, live) + result, live);
    }
}

// ---------- Expert Grouping (respects TokenValidity, ExpertSubset, absent experts) ----------

__global__ void group_small(const int* __restrict__ ids, ExpertSubsetKind subset,
                            const int* __restrict__ mask, ExpertMatrixDeviceView gate_up,
                            ExpertMatrixDeviceView down, TokenValidity validity,
                            grouped::Groups groups, int assignments, int columns) {
    __shared__ int counts[E], scan[E / 32], ranks[K * kSingleBlock];
    const int e = int(threadIdx.x);
    counts[e]   = 0;
    __syncthreads();
    for (int a = e; a < assignments; a += E) {
        const int token  = a / K;
        const int expert = validity.contains(token) ? ids[a] : -1;
        ranks[a]         = expert_active(subset, mask, gate_up, down, expert)
                               ? atomicAdd(counts + expert, 1)
                               : -1;
    }
    __syncthreads();
    v100::publish_groups<E>(groups, counts[e], columns, scan);
    __syncthreads();
    for (int a = e; a < assignments; a += E) {
        if (ranks[a] >= 0) {
            const int expert                                      = ids[a];
            groups.assignments[groups.offsets[expert] + ranks[a]] = a;
        }
    }
}

__global__ void count_routes(const int* __restrict__ ids, ExpertSubsetKind subset,
                             const int* __restrict__ mask, ExpertMatrixDeviceView gate_up,
                             ExpertMatrixDeviceView down, TokenValidity validity,
                             int* __restrict__ counts, int assignments) {
    __shared__ int local[E];
    local[threadIdx.x] = 0;
    __syncthreads();
    const int a = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (a < assignments) {
        const int token = a / K;
        if (validity.contains(token)) {
            const int e = ids[a];
            if (expert_active(subset, mask, gate_up, down, e)) atomicAdd(local + e, 1);
        }
    }
    __syncthreads();
    const int count = local[threadIdx.x];
    if (count) atomicAdd(counts + threadIdx.x, count);
}

__global__ void scan_routes(grouped::Groups groups, int columns) {
    __shared__ int scan[E / 32];
    v100::publish_groups<E>(groups, groups.counts[threadIdx.x], columns, scan);
}

__global__ void scan_routes_split(grouped::Groups groups, int* __restrict__ small_experts,
                                  int* __restrict__ small_columns, int* __restrict__ small_jobs) {
    __shared__ int scan[E / 32];
    const int e       = int(threadIdx.x);
    const int count   = groups.counts[e];
    const int off_inc = block_scaled::inclusive_expert_scan<E>(count, scan);
    const int off     = off_inc - count;
    groups.offsets[e] = off;
    if (groups.cursors) groups.cursors[e] = off;
    if (e == E - 1) groups.offsets[E] = off_inc;

    const int full128 = count >> 7;
    const int rem     = count & 127;
    const int n_big   = full128 + (rem > 64 ? 1 : 0);
    const int n_small = (rem > 0 && rem <= 64) ? 1 : 0;

    const int big_inc = block_scaled::inclusive_expert_scan<E>(n_big, scan);
    const int big_pos = big_inc - n_big;
    if (e == E - 1) *groups.jobs = big_inc;
    for (int j = 0; j < n_big; ++j) {
        groups.job_experts[big_pos + j] = e;
        groups.job_columns[big_pos + j] = j * 128;
    }

    const int sm_inc = block_scaled::inclusive_expert_scan<E>(n_small, scan);
    const int sm_pos = sm_inc - n_small;
    if (e == E - 1) *small_jobs = sm_inc;
    if (n_small) {
        small_experts[sm_pos] = e;
        small_columns[sm_pos] = full128 * 128;
    }
}

// Exact power-of-2 product prescale for fused FP16 emission:
// - Products in [2^-17, 4096) scale into [2^-14, 32768) in FP16 (full 10-bit normal FP16,
//   strictly >= BF16 precision, with 2x headroom below FP16 max 65504).
// - prod_max[packed] stores a 4-bit atomicOr range classification mask:
//     bit 0 (kProdFlagNormal):   at least one element in [2^-4, 4096)
//     bit 1 (kProdFlagMidSmall): at least one element in [2^-17, 2^-4)
//     bit 2 (kProdFlagTiny):     at least one nonzero element < 2^-17 (FP16 subnormal, err <= 2^-28)
//     bit 3 (kProdFlagHard):     >= 4096, Inf/NaN, input prep fallback, or FP32 underflow
// - Any hard flag or all-small row (< 2^-4) always falls back to exact FP64.
// - When normal channels coexist with subnormal (< 2^-17) channels (common in real SwiGLU for
//   negative gates g < -14.5), worst-case down-output error from subnormal rounding is bounded
//   by I * 2688 * 2^-28 * |coeff / divisor| ~= 5.12e-3 * |coeff / divisor|; fallback triggers
//   whenever |coeff| > 0.25 * |divisor| (catching all tiny-divisor adversarial tests while
//   keeping real NVFP4 weights with divisor ~ 1e2..1e5 100% on the HMMA fast path).
constexpr float kProdScale             = 8.0f;
constexpr float kProdInvScale          = 0.125f;
constexpr unsigned kProdMaxFallback    = 0x45800000u; // 4096.0f
constexpr unsigned kProdMinMaxFallback = 0x3d800000u; // 2^-4 (0.0625f)
constexpr unsigned kProdMinSafeSmall   = 0x37000000u; // 2^-17 (scaled >= 2^-14, full 10-bit normal FP16)
constexpr unsigned kProdFlagNormal     = 1u;
constexpr unsigned kProdFlagMidSmall   = 2u;
constexpr unsigned kProdFlagTiny       = 4u;
constexpr unsigned kProdFlagHard       = 8u;

__device__ __forceinline__ bool prod_flags_need_fallback(unsigned flags, float coeff,
                                                         float divisor) {
    if (__builtin_expect((flags & kProdFlagHard) != 0u, false)) return true;
    if (__builtin_expect((flags & kProdFlagNormal) == 0u &&
                             (flags & (kProdFlagMidSmall | kProdFlagTiny)) != 0u,
                         false)) {
        return true;
    }
    if (__builtin_expect((flags & kProdFlagTiny) != 0u, false)) {
        const float ac = fabsf(coeff);
        const float ad = fabsf(divisor);
        if (!isfinite(ac) || !isfinite(ad) || ac > 0.25f * ad) return true;
    }
    return false;
}

__device__ __forceinline__ unsigned prod_elem_track(float v, unsigned flags) {
    const unsigned u = __float_as_uint(v) & 0x7fffffffu;
    if (u == 0u) return flags;
    if (u >= kProdMaxFallback) return flags | kProdFlagHard;
    if (u >= kProdMinMaxFallback) return flags | kProdFlagNormal;
    if (u >= kProdMinSafeSmall) return flags | kProdFlagMidSmall;
    return flags | kProdFlagTiny;
}

__device__ __forceinline__ void store_prod_fp16_k8_and_max(
    std::uint16_t* __restrict__ product_fp16, unsigned* __restrict__ prod_max, int packed, int r0,
    float4 o0, float4 o1, int lane) {
    __align__(16) half2 h[4]{
        __floats2half2_rn(o0.x * kProdScale, o1.x * kProdScale),
        __floats2half2_rn(o0.y * kProdScale, o1.y * kProdScale),
        __floats2half2_rn(o0.z * kProdScale, o1.z * kProdScale),
        __floats2half2_rn(o0.w * kProdScale, o1.w * kProdScale)};
    *reinterpret_cast<uint4*>(product_fp16 + std::int64_t(packed) * I + r0) =
        *reinterpret_cast<const uint4*>(h);
    unsigned flags = 0u;
    flags          = prod_elem_track(o0.x, flags);
    flags          = prod_elem_track(o0.y, flags);
    flags          = prod_elem_track(o0.z, flags);
    flags          = prod_elem_track(o0.w, flags);
    flags          = prod_elem_track(o1.x, flags);
    flags          = prod_elem_track(o1.y, flags);
    flags          = prod_elem_track(o1.z, flags);
    flags          = prod_elem_track(o1.w, flags);
    const unsigned gmask = 0xffu << (lane & 24);
    flags |= __shfl_down_sync(gmask, flags, 4, 8);
    flags |= __shfl_down_sync(gmask, flags, 2, 8);
    flags |= __shfl_down_sync(gmask, flags, 1, 8);
    if ((lane & 7) == 0 && flags != 0u) {
        atomicOr(prod_max + packed, flags);
    }
}

__global__ void pack_routes(const int* __restrict__ ids, ExpertSubsetKind subset,
                            const int* __restrict__ mask, ExpertMatrixDeviceView gate_up,
                            ExpertMatrixDeviceView down, TokenValidity validity,
                            grouped::Groups groups, unsigned* __restrict__ prod_max,
                            unsigned* __restrict__ any_fb, int assignments) {
    const int a = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (a >= assignments) return;
    prod_max[a] = 0u;
    if (a == 0) *any_fb = 0u;
    if (!validity.contains(a / K)) return;
    const int e = ids[a];
    if (expert_active(subset, mask, gate_up, down, e)) {
        const int packed           = atomicAdd(groups.cursors + e, 1);
        groups.assignments[packed] = a;
    }
}

// ---------- Grouped Decode 2 <= T <= 64 (100%-coalesced 64B K_TILE=128 SMEM-staged Volta HMMA.884) ----------

__device__ __noinline__ double gate_up_prod_fallback_f64(const __nv_bfloat16* __restrict__ x_bf16,
                                                         int tok, nvfp4::Matrix weight, int out_r) {
    const double2 gu = gate_up_fallback_bf16_f64_inline(x_bf16, tok, weight, out_r);
    return silu_f64(gu.x) * gu.y;
}

__device__ __noinline__ float down_fallback_fp64(const double* __restrict__ prod_fp64, int packed,
                                                 nvfp4::Matrix weight, int out_r, float coeff) {
    const double* xp = prod_fp64 + std::int64_t(packed) * I;
    double val       = 0.0;
    for (int g = 0; g < I / 16; ++g) {
        const uint2 dw = __ldg(reinterpret_cast<const uint2*>(
            weight.codes + std::int64_t(out_r) * (I / 2) + g * 8));
        const auto ds  = __ldg(weight.scales + common::nvfp4_scale_byte_offset(out_r, g, I));
        val            = dot_fp64_k16_f64(val, dw, ds, xp + g * 16);
    }
    return float((val * double(coeff)) / double(weight.divisor));
}

__global__ __launch_bounds__(128, 8) void grouped_gate_up_decode_v100(
    const __nv_bfloat16* __restrict__ x_bf16, const std::uint16_t* __restrict__ x_fp16,
    const float* __restrict__ x_scale, const std::uint8_t* __restrict__ x_fallback,
    ExpertMatrixDeviceView bank, grouped::Groups groups, double* __restrict__ product_fp64,
    std::uint16_t* __restrict__ product_fp16, unsigned* __restrict__ prod_max) {
    constexpr int TileCols = 8;
    constexpr int RowTiles = I / 16; // 32 tiles of 16 (gate+up = 32 rows/CTA)
    constexpr int kBK      = 128;
    constexpr int kStride  = kBK + 8; // 136 halves (16B aligned, bank-conflict-free)
    constexpr int kTiles   = H / kBK; // 16 exact tiles
    const int work         = int(blockIdx.x);
    if (work >= (*groups.jobs) * RowTiles) return;

    const int tid      = int(threadIdx.x);
    const int lane     = tid & 31;
    const int warp     = tid >> 5;
    const int qp       = (lane >> 2) & 3;
    const int r        = (lane & 3) + ((lane >> 4) << 2);
    const int load_row = tid >> 2; // 0..31
    const int load_col = tid & 3;  // 0..3 (4 x 16B = 64B coalesced)

    union alignas(16) {
        half w_s[32 * kStride];          // 8,704 B (8 CTAs/SM = 69.6 KiB <= 96 KiB)
        float partial[4][TileCols * 32]; // 4,096 B
    } __shared__ smem;
    __shared__ int s_tokens[TileCols];
    __shared__ int s_packed[TileCols];
    __shared__ float s_inv_scale[TileCols];
    __shared__ std::uint8_t s_fb[TileCols];

    const int job      = work / RowTiles;
    const int row_tile = work % RowTiles;
    const int expert   = groups.job_experts[job];
    const int col0     = groups.job_columns[job];
    const int base_off = groups.offsets[expert] + col0;
    const int count    = min(TileCols, groups.counts[expert] - col0);
    const auto weight  = nvfp4::resolve<true>(bank, expert);

    if (tid < TileCols) {
        if (tid < count) {
            const int packed = base_off + tid;
            const int tok    = groups.assignments[packed] / K;
            s_packed[tid]    = packed;
            s_tokens[tid]    = tok;
            s_inv_scale[tid] = inverse_pow2(x_scale[tok]);
            s_fb[tid]        = x_fallback[tok];
        } else {
            s_packed[tid]    = -1;
            s_tokens[tid]    = 0;
            s_inv_scale[tid] = 0.0f;
            s_fb[tid]        = 0u;
        }
    }

    const int g_load_row = row_tile * 16 + (load_row & 15) + ((load_row >> 4) * I);
    const auto* w_row    = weight.codes + std::int64_t(g_load_row) * (H / 2);
    auto load_w          = [&](int kt, uint4& rw, std::uint16_t& rs) {
        const int g0 = kt * 8 + load_col * 2;
        rw           = __ldcs(reinterpret_cast<const uint4*>(w_row + g0 * 8));
        rs           = __ldcs(reinterpret_cast<const std::uint16_t*>(
            weight.scales + common::nvfp4_scale_byte_offset(g_load_row, g0, H)));
    };

    uint4 rw;
    std::uint16_t rs;
    load_w(0, rw, rs);
    __syncthreads();

    const auto* x_h2       = reinterpret_cast<const uint4*>(x_fp16);
    constexpr int x_stride = H / 8;
    const auto* x_tok_ptr =
        (r < count && !s_fb[r]) ? (x_h2 + std::int64_t(s_tokens[r]) * x_stride) : nullptr;
    const int wr            = qp * 8 + r;
    const int phys_load_row = v100_moe_w_row(load_row) ^ (load_col << 1);
    const int phys_wr       = v100_moe_w_row(wr) ^ (warp << 1);

    float c[8]{};
    for (int kt = 0; kt < kTiles; ++kt) {
        decode_nvfp4_k32_to_smem(smem.w_s + phys_load_row * kStride + load_col * 32, rw, rs);
        __syncthreads();

        if (kt + 1 < kTiles) load_w(kt + 1, rw, rs);

        const int k_base = warp * 32;
        const int x_base = kt * 16 + warp * 4;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint4 bv =
                *reinterpret_cast<const uint4*>(smem.w_s + phys_wr * kStride + k_base + s * 8);
            const uint4 av = x_tok_ptr ? __ldg(x_tok_ptr + x_base + s) : uint4{};
            volta_qpn_mma(c, av.x, av.y, bv.x, bv.y);
            volta_qpn_mma(c, av.z, av.w, bv.z, bv.w);
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
        smem.partial[warp][tok_idx * 32 + v100_moe_pcol32(tok_idx, qp * 8 + col_idx)] = c[i];
    }
    __syncthreads();

    if (tid < count * 16) {
        const int col    = tid >> 4;
        const int row_in = tid & 15;
        const int out_r  = row_tile * 16 + row_in;
        bool need_fb   = (s_fb[col] != 0u);
        float prod_val = 0.0f;
        if (__builtin_expect(!need_fb, true)) {
            const int gate_e = col * 32 + v100_moe_pcol32(col, row_in);
            const int up_e   = col * 32 + v100_moe_pcol32(col, row_in + 16);
            float gate_val = 0.0f, up_val = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                gate_val += smem.partial[w][gate_e];
                up_val += smem.partial[w][up_e];
            }
            gate_val = scale_by_divisor(gate_val, s_inv_scale[col], weight.divisor);
            up_val   = scale_by_divisor(up_val, s_inv_scale[col], weight.divisor);
            if (__builtin_expect(!isfinite(gate_val) || !isfinite(up_val) ||
                                     (gate_val < -80.0f && up_val != 0.0f),
                                 false)) {
                need_fb = true;
            } else {
                prod_val = common::silu(gate_val) * up_val;
                need_fb  = !isfinite(prod_val) ||
                           (!is_normal_f32(prod_val) && gate_val != 0.0f && up_val != 0.0f);
            }
        }
        double prod_d;
        if (__builtin_expect(need_fb, false)) {
            prod_d   = gate_up_prod_fallback_f64(x_bf16, s_tokens[col], weight, out_r);
            prod_val = float(prod_d);
        } else {
            prod_d = double(prod_val);
        }
        const int packed                               = s_packed[col];
        product_fp64[std::int64_t(packed) * I + out_r] = prod_d;
        const bool prod_underflow                      = (prod_d != 0.0 && prod_val == 0.0f);

        const unsigned half_mask = (lane < 16) ? 0x0000ffffu : 0xffff0000u;
        const float partner      = __shfl_down_sync(half_mask, prod_val, 4, 16);
        if ((row_in & 4) == 0) {
            const int pair_idx = row_tile * 8 + ((row_in >> 3) * 4) + (row_in & 3);
            reinterpret_cast<half2*>(product_fp16)[std::int64_t(packed) * (I / 2) + pair_idx] =
                __floats2half2_rn(prod_val * kProdScale, partner * kProdScale);
        }
        unsigned flags = prod_elem_track(prod_val, 0u);
        if (__builtin_expect(prod_underflow, false)) flags |= kProdFlagHard;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1)
            flags |= __shfl_down_sync(half_mask, flags, off, 16);
        if (row_in == 0 && flags != 0u) atomicOr(prod_max + packed, flags);
    }
}

__global__ __launch_bounds__(128, 8) void grouped_down_decode_v100(
    const double* __restrict__ prod_fp64, const std::uint16_t* __restrict__ prod_fp16,
    const unsigned* __restrict__ prod_max, ExpertMatrixDeviceView bank, grouped::Groups groups,
    const float* __restrict__ coefficients, float* __restrict__ routed_sum) {
    constexpr int TileCols = 8;
    constexpr int kBM      = 64;      // 2 M-warps x 32 rows
    constexpr int RowTiles = H / kBM; // 32 tiles of 64 rows
    constexpr int kBK      = 64;      // 2 K-warps x 32 K
    constexpr int kStride  = kBK + 8; // 72 halves (16B aligned, bank-conflict-free)
    constexpr int kTiles   = I / kBK; // 8 exact tiles
    const int work         = int(blockIdx.x);
    if (work >= (*groups.jobs) * RowTiles) return;

    const int tid      = int(threadIdx.x);
    const int lane     = tid & 31;
    const int warp     = tid >> 5;
    const int warp_m   = warp & 1;  // 0: rows 0..31, 1: rows 32..63
    const int warp_k   = warp >> 1; // 0: K 0..31, 1: K 32..63
    const int qp       = (lane >> 2) & 3;
    const int r        = (lane & 3) + ((lane >> 4) << 2);
    const int load_row = tid >> 1; // 0..63
    const int load_col = tid & 1;  // 0..1 (2 x 16B = 32B coalesced sector per row)

    union alignas(16) {
        half w_s[kBM * kStride];          // 9,216 B (8 CTAs/SM = 73.7 KiB <= 96 KiB)
        float partial[2][TileCols * kBM]; // 4,096 B
    } __shared__ smem;
    __shared__ int s_packed[TileCols];
    __shared__ int s_tokens[TileCols];
    __shared__ float s_coeff[TileCols];
    __shared__ std::uint8_t s_fb[TileCols];

    const int job      = work / RowTiles;
    const int row_tile = work % RowTiles;
    const int expert   = groups.job_experts[job];
    const int col0     = groups.job_columns[job];
    const int base_off = groups.offsets[expert] + col0;
    const int count    = min(TileCols, groups.counts[expert] - col0);
    const auto weight  = nvfp4::resolve<true>(bank, expert);

    if (tid < TileCols) {
        if (tid < count) {
            const int packed   = base_off + tid;
            const int assign   = groups.assignments[packed];
            const unsigned fl  = prod_max[packed];
            const float cval   = coefficients[assign];
            s_packed[tid]      = packed;
            s_tokens[tid]      = assign / K;
            s_coeff[tid]       = cval;
            s_fb[tid]          = prod_flags_need_fallback(fl, cval, weight.divisor) ? 1u : 0u;
        } else {
            s_packed[tid] = -1;
            s_tokens[tid] = 0;
            s_coeff[tid]  = 0.0f;
            s_fb[tid]     = 0u;
        }
    }

    const int g_load_row = row_tile * kBM + load_row;
    const auto* w_row    = weight.codes + std::int64_t(g_load_row) * (I / 2);
    auto load_w          = [&](int kt, uint4& rw, std::uint16_t& rs) {
        const int g0 = kt * 4 + load_col * 2;
        rw           = __ldcs(reinterpret_cast<const uint4*>(w_row + g0 * 8));
        rs           = __ldcs(reinterpret_cast<const std::uint16_t*>(
            weight.scales + common::nvfp4_scale_byte_offset(g_load_row, g0, I)));
    };

    uint4 rw;
    std::uint16_t rs;
    load_w(0, rw, rs);
    __syncthreads();

    const auto* a_h2       = reinterpret_cast<const uint4*>(prod_fp16);
    constexpr int a_stride = I / 8;
    const uint4* a_tok_ptr =
        (r < count && !s_fb[r]) ? (a_h2 + std::int64_t(s_packed[r]) * a_stride) : nullptr;
    const int wr            = warp_m * 32 + qp * 8 + r;
    const int phys_load_row = v100_moe_w_row(load_row);
    const int phys_wr       = v100_moe_w_row(wr);

    float c[8]{};
    for (int kt = 0; kt < kTiles; ++kt) {
        decode_nvfp4_k32_to_smem(smem.w_s + phys_load_row * kStride + load_col * 32, rw, rs);
        __syncthreads();

        if (kt + 1 < kTiles) load_w(kt + 1, rw, rs);

        const int k_base = warp_k * 32;
        const int a_vec0 = kt * 8 + warp_k * 4;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint4 bv =
                *reinterpret_cast<const uint4*>(smem.w_s + phys_wr * kStride + k_base + s * 8);
            const uint4 av = a_tok_ptr ? __ldg(a_tok_ptr + a_vec0 + s) : uint4{};
            volta_qpn_mma(c, av.x, av.y, bv.x, bv.y);
            volta_qpn_mma(c, av.z, av.w, bv.z, bv.w);
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int tok_idx = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
        const int col_idx = (i & 1) | (lane & 2) | ((i >> 2) << 2);
        smem.partial[warp_k][tok_idx * kBM + v100_moe_pcol64(tok_idx, warp_m * 32 + qp * 8 + col_idx)] =
            c[i];
    }
    __syncthreads();

    for (int e = tid; e < count * kBM; e += 128) {
        const int col    = e >> 6;
        const int row_in = e & 63;
        const int out_r  = row_tile * kBM + row_in;
        float val        = 0.0f;
        if (__builtin_expect(s_fb[col] != 0u, false)) {
            val = down_fallback_fp64(prod_fp64, s_packed[col], weight, out_r, s_coeff[col]);
        } else {
            const int pe = col * kBM + v100_moe_pcol64(col, row_in);
            val          = scale_down_val(smem.partial[0][pe] + smem.partial[1][pe], kProdInvScale,
                                          weight.divisor, s_coeff[col]);
        }
        atomicAdd(routed_sum + std::int64_t(s_tokens[col]) * H + out_r, val);
    }
}

// ---------- Prefill Mid-Batch (65 <= T <= 512): Double-Buffered BM=128, BN=32, BK=64 ----------

__global__ __launch_bounds__(256, 2) void grouped_gate_up_prefill_bn32_v100(
    const __nv_bfloat16* __restrict__ x_bf16, const std::uint16_t* __restrict__ x_fp16,
    const float* __restrict__ x_scale, const std::uint8_t* __restrict__ x_fallback,
    ExpertMatrixDeviceView bank, grouped::Groups groups, std::uint16_t* __restrict__ product_fp16,
    unsigned* __restrict__ prod_max) {
    constexpr int kBM      = 128; // 64 gate + 64 up rows
    constexpr int kBN      = 32;  // 32 tokens per job
    constexpr int kBK      = 64;
    constexpr int kStride  = kBK + 8;  // 72 halves (16B aligned, bank-conflict-free)
    constexpr int RowTiles = I / 64;   // 8 tiles
    constexpr int kTiles   = H / kBK;  // 32 exact K-tiles
    constexpr int x_stride = H / 8;

    union alignas(16) {
        struct {
            half w_s[2][kBM * kStride]; // 36,864 B
            half x_s[2][kBN * kStride]; //  9,216 B
        } stage;                        // 46,080 B total (2 CTAs/SM in 96 KB carveout)
        float out_s[kBN * kBM];         // 16,384 B
    } __shared__ smem;
    __shared__ int s_tokens[kBN];
    __shared__ int s_packed[kBN];
    __shared__ float s_inv_scale[kBN];
    __shared__ std::uint8_t s_fb[kBN];

    const int total_jobs = *groups.jobs;
    const int total_work = total_jobs * RowTiles;
    const int tid        = int(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int qp         = (lane >> 2) & 3;
    const int r          = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m     = warp & 3;  // 0,1: gate (0..63), 2,3: up (64..127)
    const int warp_n     = warp >> 2; // 0: tok 0..15, 1: tok 16..31

    const int w_row  = tid >> 1; // 0..127
    const int w_half = tid & 1;  // 0..1 (32B L2-sector coalesced)
    const int xt     = tid >> 3; // 0..31
    const int xk     = tid & 7;  // 0..7 (128B coalesced)
    const auto* x_h2 = reinterpret_cast<const uint4*>(x_fp16);

    for (int work = int(blockIdx.x); work < total_work; work += int(gridDim.x)) {
        const int job      = work / RowTiles;
        const int row_tile = work % RowTiles;
        const int expert   = groups.job_experts[job];
        const int col0     = groups.job_columns[job];
        const int base_off = groups.offsets[expert] + col0;
        const int count    = min(kBN, groups.counts[expert] - col0);
        const auto weight  = nvfp4::resolve<true>(bank, expert);

        if (tid < kBN) {
            if (tid < count) {
                const int packed = base_off + tid;
                const int tok    = groups.assignments[packed] / K;
                s_packed[tid]    = packed;
                s_tokens[tid]    = tok;
                s_inv_scale[tid] = inverse_pow2(x_scale[tok]);
                s_fb[tid]        = x_fallback[tok];
            } else {
                s_packed[tid]    = -1;
                s_tokens[tid]    = 0;
                s_inv_scale[tid] = 0.0f;
                s_fb[tid]        = 0u;
            }
        }
        __syncthreads();

        const int g_w_row =
            w_row < 64 ? (row_tile * 64 + w_row) : (row_tile * 64 + (w_row - 64) + I);
        const auto* w_code_row = weight.codes + std::int64_t(g_w_row) * (H / 2);
        const auto* x_ptr =
            (xt < count && !s_fb[xt]) ? (x_h2 + std::int64_t(s_tokens[xt]) * x_stride) : nullptr;
        const int phys_w_row = v100_moe_w_row(w_row);

        auto load_w = [&](int kt, uint4& rw, std::uint16_t& rs) {
            const int g0 = kt * 4 + w_half * 2;
            rw           = __ldg(reinterpret_cast<const uint4*>(w_code_row + g0 * 8));
            rs           = __ldg(reinterpret_cast<const std::uint16_t*>(
                weight.scales + common::nvfp4_scale_byte_offset(g_w_row, g0, H)));
        };

        uint4 rw;
        std::uint16_t rs;
        load_w(0, rw, rs);
        uint4 rx = x_ptr ? __ldg(x_ptr + xk) : uint4{};
        decode_nvfp4_k32_to_smem(smem.stage.w_s[0] + phys_w_row * kStride + w_half * 32, rw, rs);
        *reinterpret_cast<uint4*>(smem.stage.x_s[0] + xt * kStride + xk * 8) = rx;
        __syncthreads();

        const int phys_wr = v100_moe_w_row(warp_m * 32 + qp * 8 + r);
        const int xr0     = warp_n * 16 + r;
        const int xr1     = warp_n * 16 + 8 + r;
        float c[2][8]{};
        int cur = 0;
        for (int kt = 0; kt < kTiles; ++kt) {
            const int nxt = cur ^ 1;
            if (kt + 1 < kTiles) {
                load_w(kt + 1, rw, rs);
                rx = x_ptr ? __ldg(x_ptr + (kt + 1) * 8 + xk) : uint4{};
            }

            const half* ws = smem.stage.w_s[cur];
            const half* xs = smem.stage.x_s[cur];
#pragma unroll
            for (int k8 = 0; k8 < kBK; k8 += 8) {
                const uint4 bv  = *reinterpret_cast<const uint4*>(ws + phys_wr * kStride + k8);
                const uint4 av0 = *reinterpret_cast<const uint4*>(xs + xr0 * kStride + k8);
                const uint4 av1 = *reinterpret_cast<const uint4*>(xs + xr1 * kStride + k8);
                volta_qpn_mma(c[0], av0.x, av0.y, bv.x, bv.y);
                volta_qpn_mma(c[1], av1.x, av1.y, bv.x, bv.y);
                volta_qpn_mma(c[0], av0.z, av0.w, bv.z, bv.w);
                volta_qpn_mma(c[1], av1.z, av1.w, bv.z, bv.w);
            }

            if (kt + 1 < kTiles) {
                decode_nvfp4_k32_to_smem(smem.stage.w_s[nxt] + phys_w_row * kStride + w_half * 32,
                                         rw, rs);
                *reinterpret_cast<uint4*>(smem.stage.x_s[nxt] + xt * kStride + xk * 8) = rx;
            }
            __syncthreads();
            cur = nxt;
        }

#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tok_idx                   = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                const int col_idx                   = (i & 1) | (lane & 2) | ((i >> 2) << 2);
                const int local_t                   = warp_n * 16 + ni * 8 + tok_idx;
                const int local_r                   = warp_m * 32 + qp * 8 + col_idx;
                smem.out_s[local_t * kBM + local_r] = c[ni][i];
            }
        }
        __syncthreads();

        for (int idx = tid; idx < count * 8; idx += 256) {
            const int col    = idx >> 3;
            const int k8     = (idx & 7) * 8;
            const int r0     = row_tile * 64 + k8;
            const int packed = s_packed[col];
            float4 o0, o1;
            if (__builtin_expect(s_fb[col] != 0u, false)) {
                if ((lane & 7) == 0) atomicOr(prod_max + packed, kProdFlagHard);
                continue;
            }
            {
                const float* col_s = smem.out_s + col * kBM + k8;
                const float4 g0    = *reinterpret_cast<const float4*>(col_s);
                const float4 g1    = *reinterpret_cast<const float4*>(col_s + 4);
                const float4 u0    = *reinterpret_cast<const float4*>(col_s + 64);
                const float4 u1    = *reinterpret_cast<const float4*>(col_s + 68);
                const float inv    = s_inv_scale[col];
                const float div    = weight.divisor;
                float f;
                if (__builtin_expect(try_hoist_div_scale(inv, div, f), true)) {
                    o0 = make_float4(v100_silu_mul_safe(g0.x * f, u0.x * f),
                                     v100_silu_mul_safe(g0.y * f, u0.y * f),
                                     v100_silu_mul_safe(g0.z * f, u0.z * f),
                                     v100_silu_mul_safe(g0.w * f, u0.w * f));
                    o1 = make_float4(v100_silu_mul_safe(g1.x * f, u1.x * f),
                                     v100_silu_mul_safe(g1.y * f, u1.y * f),
                                     v100_silu_mul_safe(g1.z * f, u1.z * f),
                                     v100_silu_mul_safe(g1.w * f, u1.w * f));
                } else {
                    o0 = make_float4(
                        silu_mul_safe_f32(scale_by_divisor(g0.x, inv, div), scale_by_divisor(u0.x, inv, div)),
                        silu_mul_safe_f32(scale_by_divisor(g0.y, inv, div), scale_by_divisor(u0.y, inv, div)),
                        silu_mul_safe_f32(scale_by_divisor(g0.z, inv, div), scale_by_divisor(u0.z, inv, div)),
                        silu_mul_safe_f32(scale_by_divisor(g0.w, inv, div), scale_by_divisor(u0.w, inv, div)));
                    o1 = make_float4(
                        silu_mul_safe_f32(scale_by_divisor(g1.x, inv, div), scale_by_divisor(u1.x, inv, div)),
                        silu_mul_safe_f32(scale_by_divisor(g1.y, inv, div), scale_by_divisor(u1.y, inv, div)),
                        silu_mul_safe_f32(scale_by_divisor(g1.z, inv, div), scale_by_divisor(u1.z, inv, div)),
                        silu_mul_safe_f32(scale_by_divisor(g1.w, inv, div), scale_by_divisor(u1.w, inv, div)));
                }
            }
            store_prod_fp16_k8_and_max(product_fp16, prod_max, packed, r0, o0, o1, lane);
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256, 2) void grouped_down_prefill_bn32_v100(
    const std::uint16_t* __restrict__ prod_fp16, const unsigned* __restrict__ prod_max,
    unsigned* __restrict__ any_fb, ExpertMatrixDeviceView bank, grouped::Groups groups,
    const float* __restrict__ coefficients, float* __restrict__ routed_sum) {
    constexpr int kBM      = 128;
    constexpr int kBN      = 32;
    constexpr int kBK      = 64;
    constexpr int kStride  = kBK + 8;  // 72 halves (16B aligned, bank-conflict-free)
    constexpr int RowTiles = H / kBM;  // 16 tiles
    constexpr int kTiles   = I / kBK;  // 8 exact K-tiles
    constexpr int a_stride = I / 8;

    union alignas(16) {
        struct {
            half w_s[2][kBM * kStride]; // 36,864 B
            half x_s[2][kBN * kStride]; //  9,216 B
        } stage;                        // 46,080 B total (2 CTAs/SM in 96 KB carveout)
        float out_s[kBN * kBM];         // 16,384 B (enables 128B-coalesced atomicAdd epilogue)
    } __shared__ smem;
    __shared__ int s_packed[kBN];
    __shared__ int s_tokens[kBN];
    __shared__ float s_coeff[kBN];
    __shared__ float s_scale[kBN];
    __shared__ std::uint8_t s_fb[kBN];

    const int total_jobs = *groups.jobs;
    const int total_work = total_jobs * RowTiles;
    const int tid        = int(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int qp         = (lane >> 2) & 3;
    const int r          = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m     = warp & 3;  // 4 row warps x 32 rows = 128 rows
    const int warp_n     = warp >> 2; // 2 token warps x 16 tokens = 32 tokens

    const int w_row  = tid >> 1;
    const int w_half = tid & 1;
    const int xt     = tid >> 3;
    const int xk     = tid & 7;
    const auto* a_h2 = reinterpret_cast<const uint4*>(prod_fp16);

    for (int work = int(blockIdx.x); work < total_work; work += int(gridDim.x)) {
        const int job      = work / RowTiles;
        const int row_tile = work % RowTiles;
        const int expert   = groups.job_experts[job];
        const int col0     = groups.job_columns[job];
        const int base_off = groups.offsets[expert] + col0;
        const int count    = min(kBN, groups.counts[expert] - col0);
        const auto weight  = nvfp4::resolve<true>(bank, expert);

        if (tid < kBN) {
            if (tid < count) {
                const int packed = base_off + tid;
                const int assign = groups.assignments[packed];
                s_packed[tid]    = packed;
                s_tokens[tid]    = assign / K;
                const float cval = coefficients[assign];
                float f;
                std::uint8_t fb =
                    prod_flags_need_fallback(prod_max[packed], cval, weight.divisor) ? 1u : 0u;
                if (__builtin_expect(fb != 0u, false)) atomicExch(any_fb, 1u);
                if (!try_hoist_down_scale(kProdInvScale, cval, weight.divisor, f)) fb |= 2u;
                s_coeff[tid] = cval;
                s_scale[tid] = f;
                s_fb[tid]    = fb;
            } else {
                s_packed[tid] = -1;
                s_tokens[tid] = 0;
                s_coeff[tid]  = 0.0f;
                s_scale[tid]  = 0.0f;
                s_fb[tid]     = 0u;
            }
        }
        __syncthreads();

        const int g_w_row      = row_tile * kBM + w_row;
        const auto* w_code_row = weight.codes + std::int64_t(g_w_row) * (I / 2);
        const auto* x_ptr =
            (xt < count && !(s_fb[xt] & 1u)) ? (a_h2 + std::int64_t(s_packed[xt]) * a_stride) : nullptr;
        const int phys_w_row = v100_moe_w_row(w_row);

        auto load_w = [&](int kt, uint4& rw, std::uint16_t& rs) {
            const int g0 = kt * 4 + w_half * 2;
            rw           = __ldg(reinterpret_cast<const uint4*>(w_code_row + g0 * 8));
            rs           = __ldg(reinterpret_cast<const std::uint16_t*>(
                weight.scales + common::nvfp4_scale_byte_offset(g_w_row, g0, I)));
        };

        uint4 rw;
        std::uint16_t rs;
        load_w(0, rw, rs);
        uint4 rx = x_ptr ? __ldg(x_ptr + xk) : uint4{};
        decode_nvfp4_k32_to_smem(smem.stage.w_s[0] + phys_w_row * kStride + w_half * 32, rw, rs);
        *reinterpret_cast<uint4*>(smem.stage.x_s[0] + xt * kStride + xk * 8) = rx;
        __syncthreads();

        const int phys_wr = v100_moe_w_row(warp_m * 32 + qp * 8 + r);
        const int xr0     = warp_n * 16 + r;
        const int xr1     = warp_n * 16 + 8 + r;
        float c[2][8]{};
        int cur = 0;
        for (int kt = 0; kt < kTiles; ++kt) {
            const int nxt = cur ^ 1;
            if (kt + 1 < kTiles) {
                load_w(kt + 1, rw, rs);
                rx = x_ptr ? __ldg(x_ptr + (kt + 1) * 8 + xk) : uint4{};
            }

            const half* ws = smem.stage.w_s[cur];
            const half* xs = smem.stage.x_s[cur];
#pragma unroll
            for (int k8 = 0; k8 < kBK; k8 += 8) {
                const uint4 bv  = *reinterpret_cast<const uint4*>(ws + phys_wr * kStride + k8);
                const uint4 av0 = *reinterpret_cast<const uint4*>(xs + xr0 * kStride + k8);
                const uint4 av1 = *reinterpret_cast<const uint4*>(xs + xr1 * kStride + k8);
                volta_qpn_mma(c[0], av0.x, av0.y, bv.x, bv.y);
                volta_qpn_mma(c[1], av1.x, av1.y, bv.x, bv.y);
                volta_qpn_mma(c[0], av0.z, av0.w, bv.z, bv.w);
                volta_qpn_mma(c[1], av1.z, av1.w, bv.z, bv.w);
            }

            if (kt + 1 < kTiles) {
                decode_nvfp4_k32_to_smem(smem.stage.w_s[nxt] + phys_w_row * kStride + w_half * 32,
                                         rw, rs);
                *reinterpret_cast<uint4*>(smem.stage.x_s[nxt] + xt * kStride + xk * 8) = rx;
            }
            __syncthreads();
            cur = nxt;
        }

#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int tok_idx                   = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                const int col_idx                   = (i & 1) | (lane & 2) | ((i >> 2) << 2);
                const int local_t                   = warp_n * 16 + ni * 8 + tok_idx;
                const int local_r                   = warp_m * 32 + qp * 8 + col_idx;
                smem.out_s[local_t * kBM + local_r] = c[ni][i];
            }
        }
        __syncthreads();

        for (int e = tid; e < count * kBM; e += 256) {
            const int col = e >> 7;
            if (__builtin_expect((s_fb[col] & 1u) != 0u, false)) continue;
            const int rr    = e & 127;
            const int out_r = row_tile * kBM + rr;
            const float val = __builtin_expect((s_fb[col] & 2u) != 0u, false)
                                  ? scale_down_val(smem.out_s[e], kProdInvScale, weight.divisor, s_coeff[col])
                                  : (smem.out_s[e] * s_scale[col]);
            atomicAdd(routed_sum + std::int64_t(s_tokens[col]) * H + out_r, val);
        }
        __syncthreads();
    }
}

// ---------- Prefill Wide-Batch (T > 1024): Role-Split 4+4 Warp-Specialized 128x128 Ring-Buffer HMMA ----------
// Warps 0..3 (1 per Volta SM sub-core): pure HMMA consumers holding 64x64 FP32 accumulators (acc[4][4][8]),
// never touching global memory; skips unused 16-column groups via `nin`.
// Warps 4..7: producers staging 2 K=32 steps ahead into a 4-slot SMEM ring buffer (1 barrier per 2 K steps).

struct MoERs128Storage {
    static constexpr int kBM   = 128;
    static constexpr int kBN   = 128;
    static constexpr int kALd  = kBM + 2;   // 130 uint4s per 8-K slice (4-way bank-conflict-free)
    static constexpr int kBLd  = kBN + 2;   // 130 uint4s per 8-K slice
    static constexpr int kABuf = 4 * kALd;  // 520 uint4s per K=32 step (8,320 B)
    static constexpr int kBBuf = 4 * kBLd;  // 520 uint4s per K=32 step (8,320 B)
    static constexpr int kBufs = 4;
    static constexpr int kCLd  = kBM + 8;   // 136 floats per column (2-way dump, bank-conflict-free)
    union alignas(16) {
        struct {
            uint4 As[kBufs * kABuf]; // 33,280 B
            uint4 Bs[kBufs * kBBuf]; // 33,280 B
        } ring;                      // 66,560 B
        float Cs[kBN * kCLd];        // 69,632 B
    };
    alignas(16) int s_tokens[kBN];
    alignas(16) int s_packed[kBN];
    alignas(16) float s_coeff[kBN];
    alignas(16) float s_inv_scale[kBN];
    alignas(16) float s_scale[kBN];
    alignas(16) std::uint8_t s_fb[kBN];
};

static_assert(sizeof(MoERs128Storage) <= 96 * 1024, "MoERs128Storage must fit in 96 KiB Volta SMEM");

__device__ __forceinline__ void decode_nvfp4_k32_to_ring(uint4* a_dst, int k_ld, uint4 w4,
                                                         std::uint16_t sc16) {
    const half2 sc0 = fp8_pair_to_half2(sc16 & 255u, sc16 & 255u);
    const half2 sc1 = fp8_pair_to_half2((sc16 >> 8) & 255u, (sc16 >> 8) & 255u);
    __align__(16) half2 h[4];
    nvfp4_word_to_half2x4(w4.x, sc0, h);
    a_dst[0 * k_ld] = *reinterpret_cast<const uint4*>(h);
    nvfp4_word_to_half2x4(w4.y, sc0, h);
    a_dst[1 * k_ld] = *reinterpret_cast<const uint4*>(h);
    nvfp4_word_to_half2x4(w4.z, sc1, h);
    a_dst[2 * k_ld] = *reinterpret_cast<const uint4*>(h);
    nvfp4_word_to_half2x4(w4.w, sc1, h);
    a_dst[3 * k_ld] = *reinterpret_cast<const uint4*>(h);
}

template <bool GateUp>
__global__ __launch_bounds__(256, 1) void grouped_prefill_rs128_v100(
    const __nv_bfloat16* __restrict__ x_bf16, const std::uint16_t* __restrict__ act_fp16,
    const float* __restrict__ act_scale, const std::uint8_t* __restrict__ act_fallback,
    const unsigned* __restrict__ prod_max_in, ExpertMatrixDeviceView bank, grouped::Groups groups,
    const float* __restrict__ coefficients, std::uint16_t* __restrict__ product_fp16_out,
    unsigned* __restrict__ prod_max_out, unsigned* __restrict__ any_fb,
    float* __restrict__ routed_sum) {
    constexpr int kBM      = MoERs128Storage::kBM;
    constexpr int kBN      = MoERs128Storage::kBN;
    constexpr int kALd     = MoERs128Storage::kALd;
    constexpr int kBLd     = MoERs128Storage::kBLd;
    constexpr int kABuf    = MoERs128Storage::kABuf;
    constexpr int kBBuf    = MoERs128Storage::kBBuf;
    constexpr int kCLd     = MoERs128Storage::kCLd;
    constexpr int kK       = GateUp ? H : I;
    constexpr int kSteps   = kK / 32; // 64 (gate_up) or 16 (down)
    constexpr int kPairs   = kSteps / 2;
    constexpr int RowTiles = GateUp ? (I / 64) : (H / kBM); // 8 or 16
    constexpr int a_stride = kK / 8;

    const int total_jobs = *groups.jobs;
    const int work       = int(blockIdx.x);
    if (work >= total_jobs * RowTiles) return;

    extern __shared__ __align__(16) unsigned char raw_smem[];
    auto& smem = *reinterpret_cast<MoERs128Storage*>(raw_smem);

    const int job      = work / RowTiles;
    const int row_tile = work % RowTiles;
    const int expert   = groups.job_experts[job];
    const int col0     = groups.job_columns[job];
    const int base_off = groups.offsets[expert] + col0;
    const int count    = min(kBN, groups.counts[expert] - col0);
    const auto weight  = nvfp4::resolve<true>(bank, expert);

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid < kBN) {
        if (tid < count) {
            const int packed   = base_off + tid;
            const int assign   = groups.assignments[packed];
            const int tok      = assign / K;
            smem.s_packed[tid] = packed;
            smem.s_tokens[tid] = tok;
            if constexpr (GateUp) {
                smem.s_inv_scale[tid] = inverse_pow2(act_scale[tok]);
                smem.s_fb[tid]        = act_fallback[tok] ? 1u : 0u;
            } else {
                const float cval = coefficients[assign];
                float f;
                std::uint8_t fb =
                    prod_flags_need_fallback(prod_max_in[packed], cval, weight.divisor) ? 1u : 0u;
                if (__builtin_expect(fb != 0u, false)) atomicExch(any_fb, 1u);
                if (!try_hoist_down_scale(kProdInvScale, cval, weight.divisor, f)) fb |= 2u;
                smem.s_coeff[tid] = cval;
                smem.s_scale[tid] = f;
                smem.s_fb[tid]    = fb;
            }
        } else {
            smem.s_packed[tid] = -1;
            smem.s_tokens[tid] = 0;
            smem.s_fb[tid]     = 0u;
            if constexpr (GateUp) {
                smem.s_inv_scale[tid] = 0.0f;
            } else {
                smem.s_coeff[tid] = 0.0f;
                smem.s_scale[tid] = 0.0f;
            }
        }
    }
    __syncthreads(); // #0: metadata ready

    // Role-split consumer/producer setup with hoisted invariants & CTA-uniform __syncthreads() (§10.6).
    const int wm  = warp & 1;
    const int wn  = (warp >> 1) & 1;
    const int qp  = (lane >> 2) & 3;
    const int hi  = (lane >> 4) & 1;
    const int pos = (lane & 3) + 4 * hi;
    const int qm  = qp & 1;
    const int qn  = qp >> 1;
    const int nin = (warp < 4) ? min(4, max(0, (count - wn * 64 + 15) >> 4)) : 0;

    // Hoisted consumer SMEM bases (warps 0..3).
    const uint4* const a0 =
        (warp < 4) ? (smem.ring.As + v100_moe_w_row(wm * 64 + qm * 8 + pos)) : nullptr;
    const uint4* const b0 =
        (warp < 4) ? (smem.ring.Bs + v100_moe_w_row(wn * 64 + qn * 8 + pos)) : nullptr;

    // Hoisted producer pointers & SMEM bases (warps 4..7; disjoint live range from consumer acc).
    const int ts     = tid - 128;
    const int w_row0 = ts >> 1;
    const int w_row1 = w_row0 + 64;
    const int w_half = ts & 1;
    const int gw0    = GateUp ? (row_tile * 64 + w_row0) : (row_tile * kBM + w_row0);
    const int gw1    = GateUp ? (row_tile * 64 + w_row0 + I) : (row_tile * kBM + w_row1);
    const auto* const w_code_row0 =
        (warp >= 4) ? (weight.codes + std::int64_t(gw0) * (kK / 2)) : nullptr;
    const auto* const w_code_row1 =
        (warp >= 4) ? (weight.codes + std::int64_t(gw1) * (kK / 2)) : nullptr;
    uint4* const a_dst0 = (warp >= 4) ? (smem.ring.As + v100_moe_w_row(w_row0)) : nullptr;
    uint4* const a_dst1 = (warp >= 4) ? (a_dst0 + 64) : nullptr;
    const int x_t0      = ts >> 3;
    const int x_k8      = ts & 7;
    const int x_sub     = x_k8 >> 2;
    const int x_lc      = x_k8 & 3;
    uint4* const b_dst_base =
        (warp >= 4) ? (smem.ring.Bs + x_lc * kBLd + v100_moe_w_row(x_t0)) : nullptr;
    const uint4* x_ptrs[8];
    if (warp >= 4) {
        const auto* act_u4 = reinterpret_cast<const uint4*>(act_fp16);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = x_t0 + 16 * j;
            if (col < count && !(smem.s_fb[col] & 1u)) {
                const int idx = GateUp ? smem.s_tokens[col] : smem.s_packed[col];
                x_ptrs[j]     = act_u4 + std::int64_t(idx) * a_stride + x_k8;
            } else {
                x_ptrs[j] = nullptr;
            }
        }
    }

    auto stage_pair = [&](int s0, int p_base) {
        const int g0            = s0 * 2 + w_half * 2;
        const uint4 rw0         = __ldg(reinterpret_cast<const uint4*>(w_code_row0 + g0 * 8));
        const std::uint16_t rs0 = __ldg(reinterpret_cast<const std::uint16_t*>(
            weight.scales + common::nvfp4_scale_byte_offset(gw0, g0, kK)));
        const uint4 rw1         = __ldg(reinterpret_cast<const uint4*>(w_code_row1 + g0 * 8));
        const std::uint16_t rs1 = __ldg(reinterpret_cast<const std::uint16_t*>(
            weight.scales + common::nvfp4_scale_byte_offset(gw1, g0, kK)));

        const int x_off = s0 * 4;
        uint4 xb[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            xb[j] = x_ptrs[j] ? __ldg(x_ptrs[j] + x_off) : make_uint4(0u, 0u, 0u, 0u);
        }

        decode_nvfp4_k32_to_ring(a_dst0 + (p_base + w_half) * kABuf, kALd, rw0, rs0);
        decode_nvfp4_k32_to_ring(a_dst1 + (p_base + w_half) * kABuf, kALd, rw1, rs1);

        uint4* b_dst = b_dst_base + (p_base + x_sub) * kBBuf;
#pragma unroll
        for (int j = 0; j < 8; ++j) b_dst[16 * j] = xb[j];
    };

    float acc[4][4][8];
    if (warp < 4) {
#pragma unroll
        for (int im = 0; im < 4; ++im) {
#pragma unroll
            for (int in = 0; in < 4; ++in) {
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[im][in][e] = 0.0f;
            }
        }
    } else {
        stage_pair(0, 0);
    }
    __syncthreads(); // #1: buffers 0 & 1 ready (unconditional CTA barrier)

    // CTA-uniform branch: when count >= 113, all 4 consumer warps have nin == 4.
    if (count >= 113) {
#pragma unroll 1
        for (int pair = 0; pair < kPairs; ++pair) {
            if (warp < 4) {
                const int c_base  = (pair & 1) * 2;
                const uint4* a_p0 = a0 + c_base * kABuf;
                const uint4* b_p0 = b0 + c_base * kBBuf;
                const uint4* a_p1 = a_p0 + kABuf;
                const uint4* b_p1 = b_p0 + kBBuf;
                uint4 fa[2][4], fb[2][4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    fa[0][i] = a_p0[i * 16];
                    fb[0][i] = b_p0[i * 16];
                }
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int cur = ks & 1;
                    const int nxt = cur ^ 1;
#pragma unroll
                    for (int in = 0; in < 4; ++in) {
#pragma unroll
                        for (int im = 0; im < 4; ++im) {
                            volta_qpn_mma(acc[im][in], fa[cur][im].x, fa[cur][im].y, fb[cur][in].x,
                                          fb[cur][in].y);
                        }
                    }
                    if (ks + 1 < 8) {
                        const int nks     = ks + 1;
                        const uint4* a_ns = (nks < 4 ? a_p0 : a_p1) + (nks & 3) * kALd;
                        const uint4* b_ns = (nks < 4 ? b_p0 : b_p1) + (nks & 3) * kBLd;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            fa[nxt][i] = a_ns[i * 16];
                            fb[nxt][i] = b_ns[i * 16];
                        }
                    }
#pragma unroll
                    for (int in = 0; in < 4; ++in) {
#pragma unroll
                        for (int im = 0; im < 4; ++im) {
                            volta_qpn_mma(acc[im][in], fa[cur][im].z, fa[cur][im].w, fb[cur][in].z,
                                          fb[cur][in].w);
                        }
                    }
                }
            } else if (pair + 1 < kPairs) {
                stage_pair((pair + 1) * 2, ((pair & 1) ^ 1) * 2);
            }
            __syncthreads(); // #2: single unconditional CTA barrier per K-pair
        }
    } else {
#pragma unroll 1
        for (int pair = 0; pair < kPairs; ++pair) {
            if (warp < 4) {
                const int c_base = (pair & 1) * 2;
                if (nin == 4) {
                    const uint4* a_p0 = a0 + c_base * kABuf;
                    const uint4* b_p0 = b0 + c_base * kBBuf;
                    const uint4* a_p1 = a_p0 + kABuf;
                    const uint4* b_p1 = b_p0 + kBBuf;
                    uint4 fa[2][4], fb[2][4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        fa[0][i] = a_p0[i * 16];
                        fb[0][i] = b_p0[i * 16];
                    }
#pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        const int cur = ks & 1;
                        const int nxt = cur ^ 1;
#pragma unroll
                        for (int in = 0; in < 4; ++in) {
#pragma unroll
                            for (int im = 0; im < 4; ++im) {
                                volta_qpn_mma(acc[im][in], fa[cur][im].x, fa[cur][im].y,
                                              fb[cur][in].x, fb[cur][in].y);
                            }
                        }
                        if (ks + 1 < 8) {
                            const int nks     = ks + 1;
                            const uint4* a_ns = (nks < 4 ? a_p0 : a_p1) + (nks & 3) * kALd;
                            const uint4* b_ns = (nks < 4 ? b_p0 : b_p1) + (nks & 3) * kBLd;
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                fa[nxt][i] = a_ns[i * 16];
                                fb[nxt][i] = b_ns[i * 16];
                            }
                        }
#pragma unroll
                        for (int in = 0; in < 4; ++in) {
#pragma unroll
                            for (int im = 0; im < 4; ++im) {
                                volta_qpn_mma(acc[im][in], fa[cur][im].z, fa[cur][im].w,
                                              fb[cur][in].z, fb[cur][in].w);
                            }
                        }
                    }
                } else if (nin > 0) {
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const uint4* a = a0 + (c_base + sub) * kABuf;
                        const uint4* b = b0 + (c_base + sub) * kBBuf;
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            uint4 fa[4], fb[4];
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                fa[i] = a[c * kALd + i * 16];
                                fb[i] = b[c * kBLd + i * 16];
                            }
#pragma unroll
                            for (int in = 0; in < 3; ++in) {
                                if (in < nin) {
#pragma unroll
                                    for (int im = 0; im < 4; ++im) {
                                        volta_qpn_mma(acc[im][in], fa[im].x, fa[im].y, fb[in].x,
                                                      fb[in].y);
                                    }
                                }
                            }
#pragma unroll
                            for (int in = 0; in < 3; ++in) {
                                if (in < nin) {
#pragma unroll
                                    for (int im = 0; im < 4; ++im) {
                                        volta_qpn_mma(acc[im][in], fa[im].z, fa[im].w, fb[in].z,
                                                      fb[in].w);
                                    }
                                }
                            }
                        }
                    }
                }
            } else if (pair + 1 < kPairs) {
                stage_pair((pair + 1) * 2, ((pair & 1) ^ 1) * 2);
            }
            __syncthreads(); // #2: single unconditional CTA barrier per K-pair
        }
    }

    if (warp < 4) {
        const int row_a = (lane & 1) | (4 * hi);
        const int col_a = 2 * ((lane >> 1) & 1);
#pragma unroll
        for (int in = 0; in < 4; ++in) {
            if (in < nin) {
#pragma unroll
                for (int im = 0; im < 4; ++im) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int r = wm * 64 + im * 16 + qm * 8 + row_a + (e & 2);
                        const int c = wn * 64 + in * 16 + qn * 8 + col_a + (e & 1) + 4 * (e >> 2);
                        smem.Cs[c * kCLd + r] = acc[im][in][e];
                    }
                }
            }
        }
    }
    __syncthreads(); // Cs is complete

    if constexpr (GateUp) {
        // Coalesced 8-row SwiGLU epilogue emitting K8-permuted FP16 + prod_max directly.
        for (int idx = tid; idx < count * 8; idx += 256) {
            const int col    = idx >> 3;
            const int k8     = (idx & 7) * 8;
            const int r0     = row_tile * 64 + k8;
            const int packed = smem.s_packed[col];
            float4 o0, o1;
            if (__builtin_expect(smem.s_fb[col] != 0u, false)) {
                if ((lane & 7) == 0) atomicOr(prod_max_out + packed, kProdFlagHard);
                continue;
            }
            {
                const float* col_s = smem.Cs + col * kCLd + k8;
                const float4 g0    = *reinterpret_cast<const float4*>(col_s);
                const float4 g1    = *reinterpret_cast<const float4*>(col_s + 4);
                const float4 u0    = *reinterpret_cast<const float4*>(col_s + 64);
                const float4 u1    = *reinterpret_cast<const float4*>(col_s + 68);
                const float inv    = smem.s_inv_scale[col];
                const float div    = weight.divisor;
                float f;
                if (__builtin_expect(try_hoist_div_scale(inv, div, f), true)) {
                    o0 = make_float4(v100_silu_mul_safe(g0.x * f, u0.x * f),
                                     v100_silu_mul_safe(g0.y * f, u0.y * f),
                                     v100_silu_mul_safe(g0.z * f, u0.z * f),
                                     v100_silu_mul_safe(g0.w * f, u0.w * f));
                    o1 = make_float4(v100_silu_mul_safe(g1.x * f, u1.x * f),
                                     v100_silu_mul_safe(g1.y * f, u1.y * f),
                                     v100_silu_mul_safe(g1.z * f, u1.z * f),
                                     v100_silu_mul_safe(g1.w * f, u1.w * f));
                } else {
                    o0 = make_float4(
                        silu_mul_safe_f32(scale_by_divisor(g0.x, inv, div), scale_by_divisor(u0.x, inv, div)),
                        silu_mul_safe_f32(scale_by_divisor(g0.y, inv, div), scale_by_divisor(u0.y, inv, div)),
                        silu_mul_safe_f32(scale_by_divisor(g0.z, inv, div), scale_by_divisor(u0.z, inv, div)),
                        silu_mul_safe_f32(scale_by_divisor(g0.w, inv, div), scale_by_divisor(u0.w, inv, div)));
                    o1 = make_float4(
                        silu_mul_safe_f32(scale_by_divisor(g1.x, inv, div), scale_by_divisor(u1.x, inv, div)),
                        silu_mul_safe_f32(scale_by_divisor(g1.y, inv, div), scale_by_divisor(u1.y, inv, div)),
                        silu_mul_safe_f32(scale_by_divisor(g1.z, inv, div), scale_by_divisor(u1.z, inv, div)),
                        silu_mul_safe_f32(scale_by_divisor(g1.w, inv, div), scale_by_divisor(u1.w, inv, div)));
                }
            }
            store_prod_fp16_k8_and_max(product_fp16_out, prod_max_out, packed, r0, o0, o1, lane);
        }
    } else {
        for (int e = tid; e < count * kBM; e += 256) {
            const int col = e >> 7;
            if (__builtin_expect((smem.s_fb[col] & 1u) != 0u, false)) continue;
            const int rr    = e & 127;
            const int out_r = row_tile * kBM + rr;
            const float val = __builtin_expect((smem.s_fb[col] & 2u) != 0u, false)
                                  ? scale_down_val(smem.Cs[col * kCLd + rr], kProdInvScale, weight.divisor,
                                                   smem.s_coeff[col])
                                  : (smem.Cs[col * kCLd + rr] * smem.s_scale[col]);
            atomicAdd(routed_sum + std::int64_t(smem.s_tokens[col]) * H + out_r, val);
        }
    }
}

// ---------- Prefill Large-Batch (T > 512): BM=128, BN=64, BK=64 (2 CTAs/SM via 96 KB SMEM) ----------
// 32B-coalesced uint4 weight loads (100% HBM2 sector utilization) + 32/8 K-tiles + 2 CTAs/SM.
__global__ __launch_bounds__(256, 2) void grouped_gate_up_prefill_bn64_v100(
    const __nv_bfloat16* __restrict__ x_bf16, const std::uint16_t* __restrict__ x_fp16,
    const float* __restrict__ x_scale, const std::uint8_t* __restrict__ x_fallback,
    ExpertMatrixDeviceView bank, grouped::Groups groups, std::uint16_t* __restrict__ product_fp16,
    unsigned* __restrict__ prod_max) {
    constexpr int kBM      = 128; // 64 gate + 64 up rows
    constexpr int kBN      = 64;  // 64 tokens per job
    constexpr int kBK      = 64;
    constexpr int kStride  = kBK + 8;  // 72 halves (16B aligned, bank-conflict-free)
    constexpr int RowTiles = I / 64;   // 8 tiles
    constexpr int kTiles   = H / kBK;  // 32 exact K-tiles
    constexpr int x_stride = H / 8;

    union alignas(16) {
        struct {
            half w_s[kBM * kStride]; // 18,432 B
            half x_s[kBN * kStride]; //  9,216 B
        } stage;
        float out_s[kBN * kBM]; // 32,768 B (2 CTAs/SM in 96 KB carveout!)
    } __shared__ smem;
    __shared__ int s_tokens[kBN];
    __shared__ int s_packed[kBN];
    __shared__ float s_inv_scale[kBN];
    __shared__ std::uint8_t s_fb[kBN];

    const int total_jobs = *groups.jobs;
    const int total_work = total_jobs * RowTiles;
    const int tid        = int(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int qp         = (lane >> 2) & 3;
    const int r          = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m     = warp & 1; // 0: gate (0..63), 1: up (64..127)
    const int warp_n     = warp >> 1;

    const int w_row  = tid >> 1;
    const int w_half = tid & 1;
    const int xt0 = tid >> 3, xk0 = tid & 7;
    const int xt1 = (tid + 256) >> 3, xk1 = (tid + 256) & 7;
    const auto* x_h2 = reinterpret_cast<const uint4*>(x_fp16);

    for (int work = int(blockIdx.x); work < total_work; work += int(gridDim.x)) {
        const int job      = work / RowTiles;
        const int row_tile = work % RowTiles;
        const int expert   = groups.job_experts[job];
        const int col0     = groups.job_columns[job];
        const int base_off = groups.offsets[expert] + col0;
        const int count    = min(kBN, groups.counts[expert] - col0);
        const auto weight  = nvfp4::resolve<true>(bank, expert);

        if (tid < kBN) {
            if (tid < count) {
                const int packed = base_off + tid;
                const int tok    = groups.assignments[packed] / K;
                s_packed[tid]    = packed;
                s_tokens[tid]    = tok;
                s_inv_scale[tid] = inverse_pow2(x_scale[tok]);
                s_fb[tid]        = x_fallback[tok];
            } else {
                s_packed[tid]    = -1;
                s_tokens[tid]    = 0;
                s_inv_scale[tid] = 0.0f;
                s_fb[tid]        = 0u;
            }
        }
        __syncthreads();

        const int g_w_row =
            w_row < 64 ? (row_tile * 64 + w_row) : (row_tile * 64 + (w_row - 64) + I);
        const auto* w_code_row = weight.codes + std::int64_t(g_w_row) * (H / 2);
        const auto* x_ptr0 =
            (xt0 < count && !s_fb[xt0]) ? (x_h2 + std::int64_t(s_tokens[xt0]) * x_stride) : nullptr;
        const auto* x_ptr1 =
            (xt1 < count && !s_fb[xt1]) ? (x_h2 + std::int64_t(s_tokens[xt1]) * x_stride) : nullptr;
        const int phys_w_row = v100_moe_w_row(w_row);
        const int phys_wr0   = v100_moe_w_row(warp_m * 64 + qp * 8 + r);
        const int phys_wr1   = v100_moe_w_row(warp_m * 64 + 32 + qp * 8 + r);

        auto load_w = [&](int kt, uint4& rw, std::uint16_t& rs) {
            const int g0 = kt * 4 + w_half * 2;
            rw           = __ldg(reinterpret_cast<const uint4*>(w_code_row + g0 * 8));
            rs           = __ldg(reinterpret_cast<const std::uint16_t*>(
                weight.scales + common::nvfp4_scale_byte_offset(g_w_row, g0, H)));
        };

        uint4 rw;
        std::uint16_t rs;
        load_w(0, rw, rs);
        uint4 rx0 = x_ptr0 ? __ldg(x_ptr0 + xk0) : uint4{};
        uint4 rx1 = x_ptr1 ? __ldg(x_ptr1 + xk1) : uint4{};

        float c[2][2][8]{};
        for (int kt = 0; kt < kTiles; ++kt) {
            decode_nvfp4_k32_to_smem(smem.stage.w_s + phys_w_row * kStride + w_half * 32, rw, rs);
            *reinterpret_cast<uint4*>(smem.stage.x_s + xt0 * kStride + xk0 * 8) = rx0;
            *reinterpret_cast<uint4*>(smem.stage.x_s + xt1 * kStride + xk1 * 8) = rx1;
            __syncthreads();

            if (kt + 1 < kTiles) {
                load_w(kt + 1, rw, rs);
                const int nk = (kt + 1) * 8;
                rx0          = x_ptr0 ? __ldg(x_ptr0 + nk + xk0) : uint4{};
                rx1          = x_ptr1 ? __ldg(x_ptr1 + nk + xk1) : uint4{};
            }

#pragma unroll
            for (int k8 = 0; k8 < kBK; k8 += 8) {
                uint4 bv[2], av[2];
                bv[0] = *reinterpret_cast<const uint4*>(smem.stage.w_s + phys_wr0 * kStride + k8);
                bv[1] = *reinterpret_cast<const uint4*>(smem.stage.w_s + phys_wr1 * kStride + k8);
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int xr = warp_n * 16 + ni * 8 + r;
                    av[ni]       = *reinterpret_cast<const uint4*>(smem.stage.x_s + xr * kStride + k8);
                }
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        volta_qpn_mma(c[mi][ni], av[ni].x, av[ni].y, bv[mi].x, bv[mi].y);
                        volta_qpn_mma(c[mi][ni], av[ni].z, av[ni].w, bv[mi].z, bv[mi].w);
                    }
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int tok_idx                   = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                    const int col_idx                   = (i & 1) | (lane & 2) | ((i >> 2) << 2);
                    const int local_t                   = warp_n * 16 + ni * 8 + tok_idx;
                    const int local_r                   = warp_m * 64 + mi * 32 + qp * 8 + col_idx;
                    smem.out_s[local_t * kBM + local_r] = c[mi][ni][i];
                }
            }
        }
        __syncthreads();

        for (int idx = tid; idx < count * 8; idx += 256) {
            const int col    = idx >> 3;
            const int k8     = (idx & 7) * 8;
            const int r0     = row_tile * 64 + k8;
            const int packed = s_packed[col];
            float4 o0, o1;
            if (__builtin_expect(s_fb[col] != 0u, false)) {
                if ((lane & 7) == 0) atomicOr(prod_max + packed, kProdFlagHard);
                continue;
            }
            {
                const float* col_s = smem.out_s + col * kBM + k8;
                const float4 g0    = *reinterpret_cast<const float4*>(col_s);
                const float4 g1    = *reinterpret_cast<const float4*>(col_s + 4);
                const float4 u0    = *reinterpret_cast<const float4*>(col_s + 64);
                const float4 u1    = *reinterpret_cast<const float4*>(col_s + 68);
                const float inv    = s_inv_scale[col];
                const float div    = weight.divisor;
                float f;
                if (__builtin_expect(try_hoist_div_scale(inv, div, f), true)) {
                    o0 = make_float4(v100_silu_mul_safe(g0.x * f, u0.x * f),
                                     v100_silu_mul_safe(g0.y * f, u0.y * f),
                                     v100_silu_mul_safe(g0.z * f, u0.z * f),
                                     v100_silu_mul_safe(g0.w * f, u0.w * f));
                    o1 = make_float4(v100_silu_mul_safe(g1.x * f, u1.x * f),
                                     v100_silu_mul_safe(g1.y * f, u1.y * f),
                                     v100_silu_mul_safe(g1.z * f, u1.z * f),
                                     v100_silu_mul_safe(g1.w * f, u1.w * f));
                } else {
                    o0 = make_float4(
                        silu_mul_safe_f32(scale_by_divisor(g0.x, inv, div), scale_by_divisor(u0.x, inv, div)),
                        silu_mul_safe_f32(scale_by_divisor(g0.y, inv, div), scale_by_divisor(u0.y, inv, div)),
                        silu_mul_safe_f32(scale_by_divisor(g0.z, inv, div), scale_by_divisor(u0.z, inv, div)),
                        silu_mul_safe_f32(scale_by_divisor(g0.w, inv, div), scale_by_divisor(u0.w, inv, div)));
                    o1 = make_float4(
                        silu_mul_safe_f32(scale_by_divisor(g1.x, inv, div), scale_by_divisor(u1.x, inv, div)),
                        silu_mul_safe_f32(scale_by_divisor(g1.y, inv, div), scale_by_divisor(u1.y, inv, div)),
                        silu_mul_safe_f32(scale_by_divisor(g1.z, inv, div), scale_by_divisor(u1.z, inv, div)),
                        silu_mul_safe_f32(scale_by_divisor(g1.w, inv, div), scale_by_divisor(u1.w, inv, div)));
                }
            }
            store_prod_fp16_k8_and_max(product_fp16, prod_max, packed, r0, o0, o1, lane);
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256, 2) void grouped_down_prefill_bn64_v100(
    const std::uint16_t* __restrict__ prod_fp16, const unsigned* __restrict__ prod_max,
    unsigned* __restrict__ any_fb, ExpertMatrixDeviceView bank, grouped::Groups groups,
    const float* __restrict__ coefficients, float* __restrict__ routed_sum) {
    constexpr int kBM      = 128;
    constexpr int kBN      = 64;
    constexpr int kBK      = 64;
    constexpr int kStride  = kBK + 8;
    constexpr int RowTiles = H / kBM; // 16 tiles
    constexpr int kTiles   = I / kBK; // 8 exact K-tiles
    constexpr int a_stride = I / 8;

    union alignas(16) {
        struct {
            half w_s[kBM * kStride]; // 18,432 B
            half x_s[kBN * kStride]; //  9,216 B
        } stage;
        float out_s[kBN * kBM]; // 32,768 B (enables 128B-coalesced atomicAdd + 2 CTAs/SM in 96 KB)
    } __shared__ smem;
    __shared__ int s_packed[kBN];
    __shared__ int s_tokens[kBN];
    __shared__ float s_coeff[kBN];
    __shared__ float s_scale[kBN];
    __shared__ std::uint8_t s_fb[kBN];

    const int total_jobs = *groups.jobs;
    const int total_work = total_jobs * RowTiles;
    const int tid        = int(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int qp         = (lane >> 2) & 3;
    const int r          = (lane & 3) + ((lane >> 4) << 2);
    const int warp_m     = warp & 1;
    const int warp_n     = warp >> 1;

    const int w_row  = tid >> 1;
    const int w_half = tid & 1;
    const int xt0 = tid >> 3, xk0 = tid & 7;
    const int xt1 = (tid + 256) >> 3, xk1 = (tid + 256) & 7;
    const auto* a_h2 = reinterpret_cast<const uint4*>(prod_fp16);

    for (int work = int(blockIdx.x); work < total_work; work += int(gridDim.x)) {
        const int job      = work / RowTiles;
        const int row_tile = work % RowTiles;
        const int expert   = groups.job_experts[job];
        const int col0     = groups.job_columns[job];
        const int base_off = groups.offsets[expert] + col0;
        const int count    = min(kBN, groups.counts[expert] - col0);
        const auto weight  = nvfp4::resolve<true>(bank, expert);

        if (tid < kBN) {
            if (tid < count) {
                const int packed = base_off + tid;
                const int assign = groups.assignments[packed];
                s_packed[tid]    = packed;
                s_tokens[tid]    = assign / K;
                const float cval = coefficients[assign];
                float f;
                std::uint8_t fb =
                    prod_flags_need_fallback(prod_max[packed], cval, weight.divisor) ? 1u : 0u;
                if (__builtin_expect(fb != 0u, false)) atomicExch(any_fb, 1u);
                if (!try_hoist_down_scale(kProdInvScale, cval, weight.divisor, f)) fb |= 2u;
                s_coeff[tid] = cval;
                s_scale[tid] = f;
                s_fb[tid]    = fb;
            } else {
                s_packed[tid] = -1;
                s_tokens[tid] = 0;
                s_coeff[tid]  = 0.0f;
                s_scale[tid]  = 0.0f;
                s_fb[tid]     = 0u;
            }
        }
        __syncthreads();

        const int g_w_row      = row_tile * kBM + w_row;
        const auto* w_code_row = weight.codes + std::int64_t(g_w_row) * (I / 2);
        const auto* x_ptr0 = (xt0 < count && !(s_fb[xt0] & 1u))
                                 ? (a_h2 + std::int64_t(s_packed[xt0]) * a_stride)
                                 : nullptr;
        const auto* x_ptr1 = (xt1 < count && !(s_fb[xt1] & 1u))
                                 ? (a_h2 + std::int64_t(s_packed[xt1]) * a_stride)
                                 : nullptr;
        const int phys_w_row = v100_moe_w_row(w_row);
        const int phys_wr0   = v100_moe_w_row(warp_m * 64 + qp * 8 + r);
        const int phys_wr1   = v100_moe_w_row(warp_m * 64 + 32 + qp * 8 + r);

        auto load_w = [&](int kt, uint4& rw, std::uint16_t& rs) {
            const int g0 = kt * 4 + w_half * 2;
            rw           = __ldg(reinterpret_cast<const uint4*>(w_code_row + g0 * 8));
            rs           = __ldg(reinterpret_cast<const std::uint16_t*>(
                weight.scales + common::nvfp4_scale_byte_offset(g_w_row, g0, I)));
        };

        uint4 rw;
        std::uint16_t rs;
        load_w(0, rw, rs);
        uint4 rx0 = x_ptr0 ? __ldg(x_ptr0 + xk0) : uint4{};
        uint4 rx1 = x_ptr1 ? __ldg(x_ptr1 + xk1) : uint4{};

        float c[2][2][8]{};
        for (int kt = 0; kt < kTiles; ++kt) {
            decode_nvfp4_k32_to_smem(smem.stage.w_s + phys_w_row * kStride + w_half * 32, rw, rs);
            *reinterpret_cast<uint4*>(smem.stage.x_s + xt0 * kStride + xk0 * 8) = rx0;
            *reinterpret_cast<uint4*>(smem.stage.x_s + xt1 * kStride + xk1 * 8) = rx1;
            __syncthreads();

            if (kt + 1 < kTiles) {
                load_w(kt + 1, rw, rs);
                const int nk = (kt + 1) * 8;
                rx0          = x_ptr0 ? __ldg(x_ptr0 + nk + xk0) : uint4{};
                rx1          = x_ptr1 ? __ldg(x_ptr1 + nk + xk1) : uint4{};
            }

#pragma unroll
            for (int k8 = 0; k8 < kBK; k8 += 8) {
                uint4 bv[2], av[2];
                bv[0] = *reinterpret_cast<const uint4*>(smem.stage.w_s + phys_wr0 * kStride + k8);
                bv[1] = *reinterpret_cast<const uint4*>(smem.stage.w_s + phys_wr1 * kStride + k8);
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int xr = warp_n * 16 + ni * 8 + r;
                    av[ni]       = *reinterpret_cast<const uint4*>(smem.stage.x_s + xr * kStride + k8);
                }
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        volta_qpn_mma(c[mi][ni], av[ni].x, av[ni].y, bv[mi].x, bv[mi].y);
                        volta_qpn_mma(c[mi][ni], av[ni].z, av[ni].w, bv[mi].z, bv[mi].w);
                    }
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int tok_idx                   = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
                    const int col_idx                   = (i & 1) | (lane & 2) | ((i >> 2) << 2);
                    const int local_t                   = warp_n * 16 + ni * 8 + tok_idx;
                    const int local_r                   = warp_m * 64 + mi * 32 + qp * 8 + col_idx;
                    smem.out_s[local_t * kBM + local_r] = c[mi][ni][i];
                }
            }
        }
        __syncthreads();

        for (int e = tid; e < count * kBM; e += 256) {
            const int col = e >> 7;
            if (__builtin_expect((s_fb[col] & 1u) != 0u, false)) continue;
            const int rr    = e & 127;
            const int out_r = row_tile * kBM + rr;
            const float val = __builtin_expect((s_fb[col] & 2u) != 0u, false)
                                  ? scale_down_val(smem.out_s[e], kProdInvScale, weight.divisor, s_coeff[col])
                                  : (smem.out_s[e] * s_scale[col]);
            atomicAdd(routed_sum + std::int64_t(s_tokens[col]) * H + out_r, val);
        }
        __syncthreads();
    }
}

// Cold lossless FP32/FP64 fallback for any prefill assignment whose fused FP16 product
// exceeded the exact prod_max window (>= 2^15 / Inf / NaN or 0 < max < 2^-4).
// Early-exits in 1 global load on 100% of normal layers (*any_fb == 0); eliminates
// the 64-128 MiB product_fp32 buffer and prepare_fp32_to_fp16 pass completely.
__global__ __launch_bounds__(256, 2) void grouped_down_fallback_v100(
    const __nv_bfloat16* __restrict__ x_bf16, const unsigned* __restrict__ prod_max,
    const unsigned* __restrict__ any_fb, ExpertMatrixDeviceView gate_up_bank,
    ExpertMatrixDeviceView down_bank, grouped::Groups groups,
    const float* __restrict__ coefficients, float* __restrict__ routed_sum) {
    if (__builtin_expect(*any_fb == 0u, true)) return;
    __shared__ double s_prod[I];
    const int total_packed = groups.offsets[E];
    const int tid          = int(threadIdx.x);
    for (int packed = int(blockIdx.x); packed < total_packed; packed += int(gridDim.x)) {
        const unsigned flags = prod_max[packed];
        if ((flags & (kProdFlagHard | kProdFlagTiny)) == 0u &&
            !((flags & kProdFlagNormal) == 0u && (flags & kProdFlagMidSmall) != 0u)) {
            continue;
        }
        int lo = 0, hi = E;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) >> 1;
            if (groups.offsets[mid] <= packed)
                lo = mid;
            else
                hi = mid;
        }
        const int expert  = lo;
        const int assign  = groups.assignments[packed];
        const float coeff = coefficients[assign];
        const auto dn_w   = nvfp4::resolve<true>(down_bank, expert);
        if (!prod_flags_need_fallback(flags, coeff, dn_w.divisor)) continue;
        const int tok     = assign / K;
        const auto gu_w   = nvfp4::resolve<true>(gate_up_bank, expert);
        for (int out_r = tid; out_r < I; out_r += 256) {
            const double2 gu = gate_up_fallback_bf16_f64(x_bf16, tok, gu_w, out_r);
            s_prod[out_r]    = silu_f64(gu.x) * gu.y;
        }
        __syncthreads();
        for (int out_r = tid; out_r < H; out_r += 256) {
            double val = 0.0;
            for (int g = 0; g < I / 16; ++g) {
                const uint2 dw = __ldg(reinterpret_cast<const uint2*>(
                    dn_w.codes + std::int64_t(out_r) * (I / 2) + g * 8));
                const auto ds =
                    __ldg(dn_w.scales + common::nvfp4_scale_byte_offset(out_r, g, I));
                val = dot_fp64_k16_f64(val, dw, ds, s_prod + g * 16);
            }
            const float out_val = float((val * double(coeff)) / double(dn_w.divisor));
            atomicAdd(routed_sum + std::int64_t(tok) * H + out_r, out_val);
        }
        __syncthreads();
    }
}

// ---------- Vectorized Finalize (routed_sum + optional beta * shared_out -> Output) ----------

template <class Output>
__global__ void finish_routed_shared(const float* __restrict__ routed,
                                     const __nv_bfloat16* __restrict__ shared_out,
                                     const float* __restrict__ shared_beta, Output output,
                                     int elements) {
    const int idx = (int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x)) * 4;
    if (idx >= elements) return;
    const int token = idx / H;
    const bool live = output.is_live(token);

    if (!live) {
        if constexpr (std::is_same_v<Output, BfloatResult>) {
            if (!output.add_residual) {
                common::store_vec(output.data + idx, make_uint2(0u, 0u));
            }
        } else {
            common::store_vec(output.data + idx, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
        }
        return;
    }

    float4 v = routed ? common::load_vec<float4>(routed + idx) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (shared_out) {
        const float b   = shared_beta[token];
        const auto s_lo = __bfloat1622float2(common::load_vec<__nv_bfloat162>(shared_out + idx));
        const auto s_hi =
            __bfloat1622float2(common::load_vec<__nv_bfloat162>(shared_out + idx + 2));
        v.x = fmaf(b, s_lo.x, v.x);
        v.y = fmaf(b, s_lo.y, v.y);
        v.z = fmaf(b, s_hi.x, v.z);
        v.w = fmaf(b, s_hi.y, v.w);
    }
    if constexpr (std::is_same_v<Output, BfloatResult>) {
        if (output.add_residual) {
            const auto r_lo = __bfloat1622float2(common::load_vec<__nv_bfloat162>(output.data + idx));
            const auto r_hi =
                __bfloat1622float2(common::load_vec<__nv_bfloat162>(output.data + idx + 2));
            v.x += r_lo.x;
            v.y += r_lo.y;
            v.z += r_hi.x;
            v.w += r_hi.y;
        }
        alignas(8) const __nv_bfloat162 packed[2]{common::bf16x2_rn(v.x, v.y),
                                                  common::bf16x2_rn(v.z, v.w)};
        common::store_vec(output.data + idx, common::load_vec<uint2>(packed));
    } else {
        common::store_vec(output.data + idx, v);
    }
}

// ---------- Fused Decode Control + Shared Expert + Route/Group (1 <= T <= 64) ----------

__device__ __forceinline__ float dot_fp8_bf16_k8(float sum, uint2 cw, uint4 xv) {
    half2 h0, h1, h2, h3;
    volta_fp8_decode_quad_fast(cw.x, h0, h1);
    volta_fp8_decode_quad_fast(cw.y, h2, h3);
    const float2 w0 = __half22float2(h0), w1 = __half22float2(h1);
    const float2 w2 = __half22float2(h2), w3 = __half22float2(h3);
    const float2 a0 = common::bf16x2_bits_to_float2(xv.x);
    const float2 a1 = common::bf16x2_bits_to_float2(xv.y);
    const float2 a2 = common::bf16x2_bits_to_float2(xv.z);
    const float2 a3 = common::bf16x2_bits_to_float2(xv.w);
    sum = fmaf(a0.x, w0.x, fmaf(a0.y, w0.y, sum));
    sum = fmaf(a1.x, w1.x, fmaf(a1.y, w1.y, sum));
    sum = fmaf(a2.x, w2.x, fmaf(a2.y, w2.y, sum));
    sum = fmaf(a3.x, w3.x, fmaf(a3.y, w3.y, sum));
    return sum;
}

// Kernel A (65-73 CTAs per 8-token tile):
//   blockIdx.x 0..31 : shared_gate_up (VoltaQpn HMMA.884 or RowScale fallback) -> shared_product
//   blockIdx.x 32..64: 257-row BF16 router -> router.scores[tok * score_rows + row]
//   blockIdx.x 65..65+min(8,tokens)-1: prepare_bf16_to_fp16 (1 CTA/token when tokens > 1)
template <bool Packed>
__global__ __launch_bounds__(256, 2) void v100_decode_control_shared_kernel(
    const __nv_bfloat16* __restrict__ x_all, const __nv_bfloat16* __restrict__ control_w,
    VoltaPackedFp8 shared_gu, float* __restrict__ scores, __nv_bfloat16* __restrict__ shared_prod,
    std::uint16_t* __restrict__ x_fp16, float* __restrict__ x_scale,
    std::uint8_t* __restrict__ x_fallback, int tokens) {
    constexpr int kWarps   = 8;
    constexpr int kThreads = kWarps * 32;
    const int tid          = int(threadIdx.x);
    const int warp         = tid >> 5;
    const int lane         = tid & 31;
    const int tok0         = int(blockIdx.y) * 8;
    const int local_tokens = min(8, tokens - tok0);
    if (local_tokens <= 0) return;
    const auto* x = x_all + std::int64_t(tok0) * H;

    // Branch 3: Fused single-pass prepare_bf16_to_fp16 (1 CTA per token in this 8-token chunk;
    // 256 threads x 8 BF16 elements = 2048 -> zero second global read).
    if (int(blockIdx.x) >= 65) {
        const int local_t = int(blockIdx.x) - 65;
        if (!x_fp16 || local_t >= local_tokens) return;
        const int g_tok   = tok0 + local_t;
        const auto* row   = x_all + std::int64_t(g_tok) * H;
        const uint4 pv    = __ldg(reinterpret_cast<const uint4*>(row + tid * 8));
        const unsigned w[4]{pv.x, pv.y, pv.z, pv.w};
        unsigned largest  = 0u;
        unsigned smallest = 0x7fffu;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned lo = w[j] & 0x7fffu;
            const unsigned hi = (w[j] >> 16) & 0x7fffu;
            largest           = max(largest, max(lo, hi));
            smallest          = min(smallest, min(lo ? lo : 0x7fffu, hi ? hi : 0x7fffu));
        }
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            largest  = max(largest, __shfl_xor_sync(0xffffffffu, largest, d));
            smallest = min(smallest, __shfl_xor_sync(0xffffffffu, smallest, d));
        }
        __shared__ unsigned s_prep_max[kWarps];
        __shared__ unsigned s_prep_min[kWarps];
        if (lane == 0) {
            s_prep_max[warp] = largest;
            s_prep_min[warp] = smallest;
        }
        __syncthreads();
        largest  = 0u;
        smallest = 0x7fffu;
#pragma unroll
        for (int wi = 0; wi < kWarps; ++wi) {
            largest  = max(largest, s_prep_max[wi]);
            smallest = min(smallest, s_prep_min[wi]);
        }

        float scale = 1.0f;
        bool fb     = false;
        if (largest >= 0x7f80u) {
            fb = true;
        } else if (largest != 0u) {
            const int exp_max = int(largest >> 7) - 127;
            const int shift   = min(120, max(-120, 15 - exp_max));
            scale             = __uint_as_float(unsigned(shift + 127) << 23);
            if (exp_max + shift > 15 || smallest < 128u || int(smallest >> 7) + shift < 110)
                fb = true;
        }
        if (tid == 0) {
            x_scale[g_tok]    = scale;
            x_fallback[g_tok] = fb ? 1u : 0u;
        }
        if (fb) return;
        const auto* v0 = reinterpret_cast<const __nv_bfloat16*>(&pv);
        __align__(16) half2 o0[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            o0[j] = __floats2half2_rn(__bfloat162float(v0[j]) * scale,
                                      __bfloat162float(v0[j + 4]) * scale);
        }
        auto* dst = reinterpret_cast<half2*>(x_fp16 + std::int64_t(g_tok) * H);
        common::store_vec(dst + tid * 4, *reinterpret_cast<const uint4*>(o0));
        return;
    }

    // Branch 2: 257-row BF16 router (33 CTAs x 8 warps = 264 warps -> 1 warp per control row).
    if (int(blockIdx.x) >= 32) {
        const int row = (int(blockIdx.x) - 32) * kWarps + warp;
        if (row >= Shape::control_rows) return;
        const auto* wrow = control_w + std::int64_t(row) * H;
        float acc[8]{};
        for (int vec = lane; vec < H / 8; vec += 32) {
            const uint4 wv = __ldcs(reinterpret_cast<const uint4*>(wrow + vec * 8));
            const float2 wf[4]{common::bf16x2_bits_to_float2(wv.x),
                               common::bf16x2_bits_to_float2(wv.y),
                               common::bf16x2_bits_to_float2(wv.z),
                               common::bf16x2_bits_to_float2(wv.w)};
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < local_tokens) {
                    const uint4 xv =
                        __ldg(reinterpret_cast<const uint4*>(x + std::int64_t(t) * H + vec * 8));
                    const float2 xf[4]{common::bf16x2_bits_to_float2(xv.x),
                                       common::bf16x2_bits_to_float2(xv.y),
                                       common::bf16x2_bits_to_float2(xv.z),
                                       common::bf16x2_bits_to_float2(xv.w)};
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        acc[t] = fmaf(wf[j].x, xf[j].x, fmaf(wf[j].y, xf[j].y, acc[t]));
                }
            }
        }
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < local_tokens) {
                const float total = common::warp_reduce_sum(acc[t]);
                if (lane == 0) scores[std::int64_t(tok0 + t) * Shape::score_rows + row] = total;
            }
        }
        return;
    }

    // Branch 1: Shared expert gate_up (32 CTAs x 16 gate/up pairs = 512 pairs).
    if constexpr (Packed) {
        __shared__ float partial[kWarps][8 * 32];
        __shared__ unsigned s_max[kWarps][8];
        __shared__ std::uint8_t s_tok_fb[8];

        const int qp       = (lane >> 2) & 3;
        const int r        = (lane & 3) + ((lane & 16) ? 4 : 0);
        const int weight_r = volta_qpn_row<true>(qp * 8 + r, 2 * I);
        float c[8]{};
        unsigned tok_max = 0u;

        constexpr int kChunks        = H / 16; // 128
        constexpr int kChunksPerWarp = kChunks / kWarps; // 16
        const int begin              = warp * kChunksPerWarp;
        const int end                = begin + kChunksPerWarp;
        const std::int64_t tile_base = volta_qpn_tile_base(weight_r, H);

        constexpr int kBatch = 4;
        const auto* cp =
            reinterpret_cast<const uint4*>(shared_gu.codes) + tile_base + std::int64_t(begin) * 32;
        for (int cb = begin; cb < end; cb += kBatch) {
            uint4 cw[kBatch];
#pragma unroll
            for (int u = 0; u < kBatch; ++u) cw[u] = __ldcs(cp + u * 32);
#pragma unroll
            for (int u = 0; u < kBatch; ++u) {
                half2 b[8];
                volta_decode_packed_group<VoltaPackedFp8>(cw[u], 0u, b);
                const auto* bv = reinterpret_cast<const unsigned*>(b);
                uint4 raw[2]{};
                if (r < local_tokens) {
                    const auto* src = x + std::int64_t(r) * H + (cb + u) * 16;
                    raw[0]          = volta_bf16_u4_to_fp16_u4_track(
                        __ldg(reinterpret_cast<const uint4*>(src)), tok_max);
                    raw[1] = volta_bf16_u4_to_fp16_u4_track(
                        __ldg(reinterpret_cast<const uint4*>(src + 8)), tok_max);
                }
                const auto* av = reinterpret_cast<const unsigned*>(raw);
#pragma unroll
                for (int j = 0; j < 8; j += 2) volta_qpn_mma(c, av[j], av[j + 1], bv[j], bv[j + 1]);
            }
            cp += kBatch * 32;
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int token = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int col   = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            partial[warp][token * 32 + v100_moe_pcol32(token, qp * 8 + col)] = c[i];
        }
        if (qp == 0) s_max[warp][r] = tok_max;
        __syncthreads();

        bool thread_fb = false;
        if (tid < local_tokens) {
            unsigned mx = 0u;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) mx = max(mx, s_max[w][tid]);
            const bool fb = (mx >= 0x4700u) || (mx != 0u && mx < 0x3d80u);
            s_tok_fb[tid] = fb ? 1u : 0u;
            if (fb) thread_fb = true;
        }
        for (int e = tid; e < local_tokens * 32; e += kThreads) {
            const int tok_e = e >> 5;
            const int loc_e = e & 31;
            const int pe    = tok_e * 32 + v100_moe_pcol32(tok_e, loc_e);
            float value     = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) value += partial[w][pe];
            const int row  = volta_qpn_row<true>(loc_e, 2 * I);
            partial[0][pe] = value * 256.0f * volta_weight_factor(shared_gu, row);
        }
        const bool any_fb = __syncthreads_or(thread_fb) != 0;
        if (__builtin_expect(any_fb, false)) {
            for (int e = warp; e < local_tokens * 32; e += kWarps) {
                const int tok_e = e >> 5;
                if (!s_tok_fb[tok_e]) continue;
                const int loc_e = e & 31;
                const int row   = volta_qpn_row<true>(loc_e, 2 * I);
                const auto* xt  = x + std::int64_t(tok_e) * H;
                float value     = 0.0f;
                for (int k = lane; k < H; k += 32)
                    value = fmaf(__bfloat162float(xt[k]), volta_weight(shared_gu, row, k), value);
                value = common::warp_reduce_sum(value) * volta_weight_factor(shared_gu, row);
                if (lane == 0) partial[0][tok_e * 32 + v100_moe_pcol32(tok_e, loc_e)] = value;
            }
            __syncthreads();
        }
        for (int e = tid; e < local_tokens * 32; e += kThreads) {
            const int local = e & 31;
            if (local < 16) {
                const int tok_e = e >> 5;
                const int token = tok0 + tok_e;
                const int row   = int(blockIdx.x) * 16 + local;
                const int ge    = tok_e * 32 + v100_moe_pcol32(tok_e, local);
                const int ue    = tok_e * 32 + v100_moe_pcol32(tok_e, local + 16);
                shared_prod[std::int64_t(token) * I + row] =
                    common::bf16_rn(common::silu(partial[0][ge]) * partial[0][ue]);
            }
        }
    } else {
        // RowScale FP8 fallback (unit tests with unpacked shared weights): 2 pairs per warp.
#pragma unroll
        for (int p_idx = 0; p_idx < 2; ++p_idx) {
            const int row      = int(blockIdx.x) * 16 + warp * 2 + p_idx;
            const auto* gw_row = shared_gu.codes + std::int64_t(row) * H;
            const auto* uw_row = shared_gu.codes + std::int64_t(row + I) * H;
            float g_acc[8]{}, u_acc[8]{};
            for (int vec = lane; vec < H / 8; vec += 32) {
                const uint2 gw = __ldcs(reinterpret_cast<const uint2*>(gw_row + vec * 8));
                const uint2 uw = __ldcs(reinterpret_cast<const uint2*>(uw_row + vec * 8));
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t < local_tokens) {
                        const uint4 xv =
                            __ldg(reinterpret_cast<const uint4*>(x + std::int64_t(t) * H + vec * 8));
                        g_acc[t] = dot_fp8_bf16_k8(g_acc[t], gw, xv);
                        u_acc[t] = dot_fp8_bf16_k8(u_acc[t], uw, xv);
                    }
                }
            }
            const float g_sc = __bfloat162float(shared_gu.scales[row]) * 256.0f;
            const float u_sc = __bfloat162float(shared_gu.scales[row + I]) * 256.0f;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < local_tokens) {
                    const float gv = common::warp_reduce_sum(g_acc[t]) * g_sc;
                    const float uv = common::warp_reduce_sum(u_acc[t]) * u_sc;
                    if (lane == 0)
                        shared_prod[std::int64_t(tok0 + t) * I + row] =
                            common::bf16_rn(common::silu(gv) * uv);
                }
            }
        }
    }
}

// Kernel B (65 CTAs per 8-token tile; CTA 64 runs on blockIdx.y == 0 only):
//   blockIdx.x 0..63: shared_down (VoltaQpn HMMA.884 or RowScale fallback) -> shared_output
//                     + zero routed_sum (eliminates cudaMemsetAsync)
//   blockIdx.x 64   : fused select_experts<FixedIndices=true> + group_small (when tokens > 1)
template <bool Packed, bool SmallM>
__global__ __launch_bounds__(256, 2) void v100_decode_select_group_shared_down_kernel(
    const __nv_bfloat16* __restrict__ shared_prod_all, VoltaPackedFp8 shared_dn,
    __nv_bfloat16* __restrict__ shared_out, float* __restrict__ routed_sum,
    unsigned* __restrict__ prod_max, const float* __restrict__ scores, int* __restrict__ ids,
    float* __restrict__ alpha, float* __restrict__ beta, ExpertSubsetKind subset,
    const int* __restrict__ mask, ExpertMatrixDeviceView gate_up_bank,
    ExpertMatrixDeviceView down_bank, TokenValidity validity, grouped::Groups groups, int tokens) {
    constexpr int kWarps   = 8;
    constexpr int kThreads = kWarps * 32;
    const int tid          = int(threadIdx.x);
    const int warp         = tid >> 5;
    const int lane         = tid & 31;

    union alignas(16) {
        struct {
            float partial[kWarps][8 * 32];
            unsigned s_max[kWarps][8];
            std::uint8_t s_tok_fb[8];
        } dn;
        struct {
            float logits[kWarps][K];
            int counts[E];
            int scan[E / 32];
            int ranks[SmallM ? 1 : (K * kSingleBlock)];
        } sel;
    } __shared__ smem;

    // Branch 2: Fused select_experts (register bitonic sort) + group_small in 1 CTA.
    if (int(blockIdx.x) == 64) {
        if (blockIdx.y != 0) return;
        for (int t = warp; t < tokens; t += kWarps) {
            routing::select_experts<Shape, true>(
                scores + std::int64_t(t) * Shape::score_rows, ids + std::int64_t(t) * K,
                alpha + std::int64_t(t) * K, beta + t, smem.sel.logits[warp], validity.contains(t));
        }
        if (tokens <= 1 || subset == ExpertSubsetKind::None) return;
        __syncthreads();

        const int assignments = K * tokens;
        smem.sel.counts[tid]  = 0;
        if (prod_max) {
            for (int a = tid; a < assignments; a += E) prod_max[a] = 0u;
        }
        __syncthreads();
        if constexpr (SmallM) {
            int my_rank   = -1;
            int my_expert = -1;
            if (tid < assignments) {
                const int token = tid / K;
                my_expert       = validity.contains(token) ? ids[tid] : -1;
                my_rank         = expert_active(subset, mask, gate_up_bank, down_bank, my_expert)
                                      ? atomicAdd(smem.sel.counts + my_expert, 1)
                                      : -1;
            }
            __syncthreads();
            v100::publish_groups<E>(groups, smem.sel.counts[tid], 8, smem.sel.scan);
            __syncthreads();
            if (my_rank >= 0) {
                groups.assignments[groups.offsets[my_expert] + my_rank] = tid;
            }
        } else {
            for (int a = tid; a < assignments; a += E) {
                const int token  = a / K;
                const int expert = validity.contains(token) ? ids[a] : -1;
                smem.sel.ranks[a] =
                    expert_active(subset, mask, gate_up_bank, down_bank, expert)
                        ? atomicAdd(smem.sel.counts + expert, 1)
                        : -1;
            }
            __syncthreads();
            v100::publish_groups<E>(groups, smem.sel.counts[tid], 8, smem.sel.scan);
            __syncthreads();
            for (int a = tid; a < assignments; a += E) {
                if (smem.sel.ranks[a] >= 0) {
                    const int expert = ids[a];
                    groups.assignments[groups.offsets[expert] + smem.sel.ranks[a]] = a;
                }
            }
        }
        return;
    }

    const int tok0         = int(blockIdx.y) * 8;
    const int local_tokens = min(8, tokens - tok0);
    if (local_tokens <= 0) return;
    const auto* x = shared_prod_all + std::int64_t(tok0) * I;

    // Branch 1: Shared expert down (64 CTAs x 32 rows = 2048 rows) + zero routed_sum.
    if constexpr (Packed) {
        const int qp       = (lane >> 2) & 3;
        const int r        = (lane & 3) + ((lane & 16) ? 4 : 0);
        const int weight_r = int(blockIdx.x) * 32 + qp * 8 + r;
        float c[8]{};
        unsigned tok_max = 0u;

        constexpr int kChunks        = I / 16; // 32
        constexpr int kChunksPerWarp = kChunks / kWarps; // 4 (exact 1 kBatch=4!)
        const int begin              = warp * kChunksPerWarp;
        const std::int64_t tile_base = volta_qpn_tile_base(weight_r, I);

        const auto* cp =
            reinterpret_cast<const uint4*>(shared_dn.codes) + tile_base + std::int64_t(begin) * 32;
        uint4 cw[kChunksPerWarp];
#pragma unroll
        for (int u = 0; u < kChunksPerWarp; ++u) cw[u] = __ldcs(cp + u * 32);
#pragma unroll
        for (int u = 0; u < kChunksPerWarp; ++u) {
            half2 b[8];
            volta_decode_packed_group<VoltaPackedFp8>(cw[u], 0u, b);
            const auto* bv = reinterpret_cast<const unsigned*>(b);
            uint4 raw[2]{};
            if (r < local_tokens) {
                const auto* src = x + std::int64_t(r) * I + (begin + u) * 16;
                raw[0]          = volta_bf16_u4_to_fp16_u4_track(
                    __ldg(reinterpret_cast<const uint4*>(src)), tok_max);
                raw[1] = volta_bf16_u4_to_fp16_u4_track(
                    __ldg(reinterpret_cast<const uint4*>(src + 8)), tok_max);
            }
            const auto* av = reinterpret_cast<const unsigned*>(raw);
#pragma unroll
            for (int j = 0; j < 8; j += 2) volta_qpn_mma(c, av[j], av[j + 1], bv[j], bv[j + 1]);
        }

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int token = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int col   = (i & 1) | (lane & 2) | ((i >> 2) << 2);
            smem.dn.partial[warp][token * 32 + v100_moe_pcol32(token, qp * 8 + col)] = c[i];
        }
        if (qp == 0) smem.dn.s_max[warp][r] = tok_max;
        __syncthreads();

        bool thread_fb = false;
        if (tid < local_tokens) {
            unsigned mx = 0u;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) mx = max(mx, smem.dn.s_max[w][tid]);
            const bool fb      = (mx >= 0x4700u) || (mx != 0u && mx < 0x3d80u);
            smem.dn.s_tok_fb[tid] = fb ? 1u : 0u;
            if (fb) thread_fb = true;
        }
        for (int e = tid; e < local_tokens * 32; e += kThreads) {
            const int tok_e = e >> 5;
            const int loc_e = e & 31;
            const int pe    = tok_e * 32 + v100_moe_pcol32(tok_e, loc_e);
            float value     = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) value += smem.dn.partial[w][pe];
            const int row         = int(blockIdx.x) * 32 + loc_e;
            smem.dn.partial[0][pe] = value * 256.0f * volta_weight_factor(shared_dn, row);
        }
        const bool any_fb = __syncthreads_or(thread_fb) != 0;
        if (__builtin_expect(any_fb, false)) {
            for (int e = warp; e < local_tokens * 32; e += kWarps) {
                const int tok_e = e >> 5;
                if (!smem.dn.s_tok_fb[tok_e]) continue;
                const int loc_e = e & 31;
                const int row   = int(blockIdx.x) * 32 + loc_e;
                const auto* xt  = x + std::int64_t(tok_e) * I;
                float value     = 0.0f;
                for (int k = lane; k < I; k += 32)
                    value = fmaf(__bfloat162float(xt[k]), volta_weight(shared_dn, row, k), value);
                value = common::warp_reduce_sum(value) * volta_weight_factor(shared_dn, row);
                if (lane == 0)
                    smem.dn.partial[0][tok_e * 32 + v100_moe_pcol32(tok_e, loc_e)] = value;
            }
            __syncthreads();
        }
        for (int e = tid; e < local_tokens * 32; e += kThreads) {
            const int tok_e        = e >> 5;
            const int loc_e        = e & 31;
            const int token        = tok0 + tok_e;
            const int row          = int(blockIdx.x) * 32 + loc_e;
            const std::int64_t idx = std::int64_t(token) * H + row;
            shared_out[idx] =
                common::bf16_rn(smem.dn.partial[0][tok_e * 32 + v100_moe_pcol32(tok_e, loc_e)]);
            if (routed_sum) routed_sum[idx] = 0.0f;
        }
    } else {
        // RowScale FP8 fallback (4 rows per warp).
#pragma unroll
        for (int r_idx = 0; r_idx < 4; ++r_idx) {
            const int row     = int(blockIdx.x) * 32 + warp * 4 + r_idx;
            const auto* w_row = shared_dn.codes + std::int64_t(row) * I;
            float acc[8]{};
            for (int vec = lane; vec < I / 8; vec += 32) {
                const uint2 cw = __ldcs(reinterpret_cast<const uint2*>(w_row + vec * 8));
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t < local_tokens) {
                        const uint4 xv =
                            __ldg(reinterpret_cast<const uint4*>(x + std::int64_t(t) * I + vec * 8));
                        acc[t] = dot_fp8_bf16_k8(acc[t], cw, xv);
                    }
                }
            }
            const float sc = __bfloat162float(shared_dn.scales[row]) * 256.0f;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < local_tokens) {
                    const float val = common::warp_reduce_sum(acc[t]) * sc;
                    if (lane == 0) {
                        const std::int64_t idx = std::int64_t(tok0 + t) * H + row;
                        shared_out[idx]        = common::bf16_rn(val);
                        if (routed_sum) routed_sum[idx] = 0.0f;
                    }
                }
            }
        }
    }
}

template <class Kernel>
void ensure_dynamic_smem_for_context(Kernel kernel, int bytes) {
    cudaFuncAttributes attr{};
    CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));
    if (attr.maxDynamicSharedSizeBytes < bytes) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
        (void)cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                   cudaSharedmemCarveoutMaxShared);
    }
}

void ensure_rs128_dynamic_smem(int bytes) {
    // Query current context's function attributes so cudaDeviceReset / context switches stay safe.
    ensure_dynamic_smem_for_context(grouped_prefill_rs128_v100<true>, bytes);
    ensure_dynamic_smem_for_context(grouped_prefill_rs128_v100<false>, bytes);
}

struct SharedSideStreamSlot {
    std::mutex mu;
    cudaStream_t stream = nullptr;
    cudaEvent_t ev_fork = nullptr;
    cudaEvent_t ev_join = nullptr;
};

SharedSideStreamSlot& shared_side_stream_slot(int dev) {
    static SharedSideStreamSlot slots[16];
    return slots[dev];
}

std::atomic<std::uint64_t>& static_smem_carveout_mask() {
    static std::atomic<std::uint64_t> mask{0u};
    return mask;
}

void release_moe_device_resources(int dev) noexcept {
    if (dev >= 0 && dev < 64) {
        static_smem_carveout_mask().fetch_and(~(std::uint64_t(1) << dev),
                                              std::memory_order_relaxed);
    }
    if (dev < 0 || dev >= 16) return;
    auto& slot = shared_side_stream_slot(dev);
    std::lock_guard<std::mutex> lock(slot.mu);
    if (slot.ev_fork) {
        (void)cudaEventDestroy(slot.ev_fork);
        slot.ev_fork = nullptr;
    }
    if (slot.ev_join) {
        (void)cudaEventDestroy(slot.ev_join);
        slot.ev_join = nullptr;
    }
    if (slot.stream) {
        (void)cudaStreamDestroy(slot.stream);
        slot.stream = nullptr;
    }
}

void register_moe_teardown_once() {
    static std::once_flag once;
    std::call_once(once, []() {
        ::ninfer::register_device_teardown_callback(&release_moe_device_resources);
    });
}

void ensure_static_smem_carveout() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return;
    const std::uint64_t bit = std::uint64_t(1) << dev;
    if (static_smem_carveout_mask().load(std::memory_order_acquire) & bit) return;
    register_moe_teardown_once();
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    if (static_smem_carveout_mask().load(std::memory_order_relaxed) & bit) return;
    if (cudaFuncSetAttribute(grouped_gate_up_prefill_bn32_v100,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared) == cudaSuccess &&
        cudaFuncSetAttribute(grouped_down_prefill_bn32_v100,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared) == cudaSuccess &&
        cudaFuncSetAttribute(grouped_gate_up_prefill_bn64_v100,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared) == cudaSuccess &&
        cudaFuncSetAttribute(grouped_down_prefill_bn64_v100,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared) == cudaSuccess) {
        static_smem_carveout_mask().fetch_or(bit, std::memory_order_release);
    }
}

void run_shared(const Tensor& x, const ScaledSwiGLUTerm& term, const Storage& s,
                cudaStream_t stream) {
    Tensor shared_prod = s.shared_product;
    Tensor shared_out  = s.shared_output;
    volta_linear_swiglu(x, term.weights.gate_up.weight, shared_prod, s.shared_gate_scratch, stream);
    volta_linear_projection(shared_prod, term.weights.down.weight, {&shared_out, 1},
                            s.shared_down_scratch, stream);
}

struct SharedSideStreamJoin {
    std::unique_lock<std::mutex> lock;
    cudaStream_t main_stream = nullptr;
    cudaStream_t side_stream = nullptr;
    cudaEvent_t ev_join      = nullptr;
    bool active              = false;

    void join() {
        if (!active) return;
        const cudaError_t err = cudaStreamWaitEvent(main_stream, ev_join, 0);
        if (err != cudaSuccess) {
            if (side_stream) (void)cudaStreamSynchronize(side_stream);
            active = false;
            if (lock.owns_lock()) lock.unlock();
            CUDA_CHECK(err);
        }
        active = false;
        if (lock.owns_lock()) lock.unlock();
    }

    ~SharedSideStreamJoin() noexcept {
        if (active) {
            if (cudaStreamWaitEvent(main_stream, ev_join, 0) != cudaSuccess && side_stream) {
                (void)cudaStreamSynchronize(side_stream);
            }
            active = false;
        }
    }
};

void launch_shared_async(const Tensor& x, const ScaledSwiGLUTerm& term, const Storage& s,
                         cudaStream_t main_stream, bool allow_overlap,
                         SharedSideStreamJoin& join_guard) {
    if (allow_overlap) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        int dev                     = -1;
        if (cudaStreamIsCapturing(main_stream, &cap) == cudaSuccess &&
            cap == cudaStreamCaptureStatusNone && cudaGetDevice(&dev) == cudaSuccess && dev >= 0 &&
            dev < 16) {
            register_moe_teardown_once();
            auto& slot = shared_side_stream_slot(dev);
            std::unique_lock<std::mutex> lock(slot.mu, std::try_to_lock);
            if (lock.owns_lock()) {
                bool ok = (slot.stream != nullptr && slot.ev_fork != nullptr &&
                           slot.ev_join != nullptr);
                if (!ok) {
                    if (!slot.stream)
                        (void)cudaStreamCreateWithFlags(&slot.stream, cudaStreamNonBlocking);
                    if (!slot.ev_fork)
                        (void)cudaEventCreateWithFlags(&slot.ev_fork, cudaEventDisableTiming);
                    if (!slot.ev_join)
                        (void)cudaEventCreateWithFlags(&slot.ev_join, cudaEventDisableTiming);
                    ok = (slot.stream != nullptr && slot.ev_fork != nullptr &&
                          slot.ev_join != nullptr);
                }
                if (ok && cudaEventRecord(slot.ev_fork, main_stream) == cudaSuccess &&
                    cudaStreamWaitEvent(slot.stream, slot.ev_fork, 0) == cudaSuccess) {
                    try {
                        run_shared(x, term, s, slot.stream);
                        CUDA_CHECK(cudaEventRecord(slot.ev_join, slot.stream));
                    } catch (...) {
                        if (cudaEventRecord(slot.ev_join, slot.stream) != cudaSuccess ||
                            cudaStreamWaitEvent(main_stream, slot.ev_join, 0) != cudaSuccess) {
                            (void)cudaStreamSynchronize(slot.stream);
                        }
                        throw;
                    }
                    join_guard.lock        = std::move(lock);
                    join_guard.main_stream = main_stream;
                    join_guard.side_stream = slot.stream;
                    join_guard.ev_join     = slot.ev_join;
                    join_guard.active      = true;
                    return;
                }
            }
        }
    }
    run_shared(x, term, s, main_stream);
}

} // namespace

bool launch_decode_control_shared(const Tensor& x, const MoeWeights& weights,
                                  const ExpertRoutes& routes, ExpertSubset subset,
                                  const Tensor& coefficient, const routing::RouteStorage& router,
                                  const Storage& storage, TokenValidity validity,
                                  CudaExecutionView execution) {
    const int tokens = x.ne[1];
    if (tokens < 1 || tokens > kDecodeGrouped) return false;
    const auto& gu = weights.shared.gate_up.weight;
    const auto& dn = weights.shared.down.weight;
    if (gu.qtype != QType::FP8_E4M3FN_ROW_BF16 || dn.qtype != QType::FP8_E4M3FN_ROW_BF16)
        return false;
    const bool gu_packed = gu.layout == QuantLayout::VoltaQpn;
    const bool dn_packed = dn.layout == QuantLayout::VoltaQpn;
    if ((!gu_packed && gu.layout != QuantLayout::RowScale) ||
        (!dn_packed && dn.layout != QuantLayout::RowScale))
        return false;

    const auto stream    = execution.stream();
    const int tok_blocks = common::div_up(tokens, 8);
    const VoltaPackedFp8 gu_op{fp8_a16_operands(x, gu)};
    const VoltaPackedFp8 dn_op{fp8_a16_operands(storage.shared_product, dn)};

    const unsigned prep_ctas = tokens > 1 ? static_cast<unsigned>(std::min(8, tokens)) : 0u;
    const dim3 grid_a(65u + prep_ctas, static_cast<unsigned>(tok_blocks));
    if (gu_packed) {
        v100_decode_control_shared_kernel<true><<<grid_a, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weights.control.qdata), gu_op, router.scores,
            static_cast<__nv_bfloat16*>(storage.shared_product.data), storage.x_fp16,
            storage.x_scale, storage.x_fallback, tokens);
    } else {
        v100_decode_control_shared_kernel<false><<<grid_a, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weights.control.qdata), gu_op, router.scores,
            static_cast<__nv_bfloat16*>(storage.shared_product.data), storage.x_fp16,
            storage.x_scale, storage.x_fallback, tokens);
    }
    CUDA_CHECK(cudaGetLastError());

    const dim3 grid_b(65u, static_cast<unsigned>(tok_blocks));
    float* routed_sum =
        (tokens > 1 && subset.kind != ExpertSubsetKind::None) ? storage.experts.routed_sum : nullptr;
    unsigned* prod_max = (tokens > 1 && subset.kind != ExpertSubsetKind::None)
                             ? reinterpret_cast<unsigned*>(storage.product_scale)
                             : nullptr;
    const auto launch_b = [&]<bool Packed, bool SmallM>() {
        v100_decode_select_group_shared_down_kernel<Packed, SmallM><<<grid_b, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(storage.shared_product.data), dn_op,
            static_cast<__nv_bfloat16*>(storage.shared_output.data), routed_sum, prod_max,
            router.scores, static_cast<int*>(routes.ids.data),
            static_cast<float*>(routes.coefficients.data), static_cast<float*>(coefficient.data),
            subset.kind, static_cast<const int*>(subset.mask.data), weights.routed.bank.gate_up,
            weights.routed.bank.down, validity, storage.experts.groups, tokens);
    };
    const bool small_m = tokens <= 32;
    if (dn_packed) {
        if (small_m)
            launch_b.template operator()<true, true>();
        else
            launch_b.template operator()<true, false>();
    } else {
        if (small_m)
            launch_b.template operator()<false, true>();
        else
            launch_b.template operator()<false, false>();
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

void launch(const Tensor& x, const SwiGLUProfile&, const CudaSwiGLUExperts& experts,
            const ExpertRoutes& routes, ExpertSubset subset, const ScaledSwiGLUTerm* shared,
            MoeEpilogue mode, Tensor& destination, const Storage& s, TokenValidity validity,
            CudaExecutionView execution, bool, bool shared_prepared) {
    const auto stream = execution.stream();
    const int tokens  = x.ne[1];

    const __nv_bfloat16* shared_out = nullptr;
    const float* shared_beta        = nullptr;
    SharedSideStreamJoin shared_join;
    if (shared) {
        if (!shared_prepared) {
            const bool overlap_shared =
                (tokens > kDecodeGrouped) && (subset.kind != ExpertSubsetKind::None);
            launch_shared_async(x, *shared, s, stream, overlap_shared, shared_join);
        }
        shared_out  = static_cast<const __nv_bfloat16*>(s.shared_output.data);
        shared_beta = static_cast<const float*>(shared->coefficients.data);
    }

    if (subset.kind == ExpertSubsetKind::None) {
        with_output(
            destination, mode,
            [&](auto output) {
                const int elements = tokens * H;
                finish_routed_shared<<<(elements / 4 + 255) / 256, 256, 0, stream>>>(
                    nullptr, shared_out, shared_beta, output, elements);
            },
            validity);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const auto* input        = static_cast<const __nv_bfloat16*>(x.data);
    const auto* ids          = static_cast<const int*>(routes.ids.data);
    const auto* coefficients = static_cast<const float*>(routes.coefficients.data);
    const auto* mask         = static_cast<const int*>(subset.mask.data);

    if (tokens == kDecode) {
        vector_gate_t1<<<dim3(I / 8, K), 256, 0, stream>>>(
            input, experts.bank.gate_up, experts.bank.down, ids, subset.kind, mask, validity,
            s.activation_fp32);
        with_output(
            destination, mode,
            [&](auto output) {
                constexpr int rows = 4;
                vector_down_t1<rows><<<dim3(H / rows, 1), K * 32, 0, stream>>>(
                    s.activation_fp32, input, experts.bank.gate_up, experts.bank.down, ids,
                    coefficients, subset.kind, mask, shared_out, shared_beta, output);
            },
            validity);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    constexpr int kSplitMinTokens = 2560;
    const int assignments  = K * tokens;
    const int cols         = job_columns(tokens);
    const bool use_split   = tokens > kSplitMinTokens;
    const auto& g          = s.experts.groups;
    grouped::Groups small_g = g;
    small_g.job_experts     = s.small_job_experts;
    small_g.job_columns     = s.small_job_columns;
    small_g.jobs            = s.small_jobs;
    unsigned* prod_max = reinterpret_cast<unsigned*>(s.product_scale);
    if (!shared_prepared) {
        if (tokens <= kSingleBlock) {
            group_small<<<1, E, 0, stream>>>(ids, subset.kind, mask, experts.bank.gate_up,
                                             experts.bank.down, validity, g, assignments, cols);
        } else {
            CUDA_CHECK(cudaMemsetAsync(g.counts, 0, E * sizeof(int), stream));
            count_routes<<<(assignments + E - 1) / E, E, 0, stream>>>(
                ids, subset.kind, mask, experts.bank.gate_up, experts.bank.down, validity, g.counts,
                assignments);
            if (use_split) {
                scan_routes_split<<<1, E, 0, stream>>>(g, s.small_job_experts, s.small_job_columns,
                                                       s.small_jobs);
            } else {
                scan_routes<<<1, E, 0, stream>>>(g, cols);
            }
            pack_routes<<<(assignments + 255) / 256, 256, 0, stream>>>(
                ids, subset.kind, mask, experts.bank.gate_up, experts.bank.down, validity, g,
                prod_max, s.product_any_fb, assignments);
        }

        v100::prepare_bf16_to_fp16<H, true>
            <<<tokens, 128, 0, stream>>>(input, s.x_fp16, s.x_scale, s.x_fallback, tokens);
    }

    const int max_jobs = std::min(assignments, assignments / cols + std::min(E, assignments));
    if (cols == 8) {
        if (!shared_prepared) {
            CUDA_CHECK(cudaMemsetAsync(prod_max, 0, std::size_t(assignments) * sizeof(unsigned),
                                       stream));
        }
        const int blocks = max_jobs * (I / 16);
        grouped_gate_up_decode_v100<<<blocks, 128, 0, stream>>>(
            input, s.x_fp16, s.x_scale, s.x_fallback, experts.bank.gate_up, g, s.product_fp64,
            s.product_fp16, prod_max);
    } else {
        ensure_static_smem_carveout();
        if (use_split) {
            constexpr int rs_bytes = int(sizeof(MoERs128Storage));
            const int big_blocks   = (assignments / 65) * (I / 64);
            if (big_blocks > 0) {
                ensure_rs128_dynamic_smem(rs_bytes);
                grouped_prefill_rs128_v100<true><<<big_blocks, 256, rs_bytes, stream>>>(
                    input, s.x_fp16, s.x_scale, s.x_fallback, nullptr, experts.bank.gate_up, g,
                    nullptr, s.product_fp16, prod_max, nullptr, nullptr);
            }
            const int sm_blocks = std::min(E * (I / 64), execution.multiprocessor_count() * 4);
            grouped_gate_up_prefill_bn64_v100<<<sm_blocks, 256, 0, stream>>>(
                input, s.x_fp16, s.x_scale, s.x_fallback, experts.bank.gate_up, small_g,
                s.product_fp16, prod_max);
        } else if (cols == 64) {
            const int blocks = std::min(max_jobs * (I / 64), execution.multiprocessor_count() * 4);
            grouped_gate_up_prefill_bn64_v100<<<blocks, 256, 0, stream>>>(
                input, s.x_fp16, s.x_scale, s.x_fallback, experts.bank.gate_up, g, s.product_fp16,
                prod_max);
        } else {
            const int blocks = std::min(max_jobs * (I / 64), execution.multiprocessor_count() * 4);
            grouped_gate_up_prefill_bn32_v100<<<blocks, 256, 0, stream>>>(
                input, s.x_fp16, s.x_scale, s.x_fallback, experts.bank.gate_up, g, s.product_fp16,
                prod_max);
        }
    }

    if (!shared_prepared) {
        CUDA_CHECK(cudaMemsetAsync(s.experts.routed_sum, 0, std::size_t(tokens) * H * sizeof(float),
                                   stream));
    }
    if (cols == 8) {
        const int blocks = max_jobs * (H / 64);
        grouped_down_decode_v100<<<blocks, 128, 0, stream>>>(
            s.product_fp64, s.product_fp16, prod_max, experts.bank.down, g, coefficients,
            s.experts.routed_sum);
    } else if (use_split) {
        constexpr int rs_bytes = int(sizeof(MoERs128Storage));
        const int big_blocks   = (assignments / 65) * (H / 128);
        if (big_blocks > 0) {
            ensure_rs128_dynamic_smem(rs_bytes);
            grouped_prefill_rs128_v100<false><<<big_blocks, 256, rs_bytes, stream>>>(
                nullptr, s.product_fp16, nullptr, nullptr, prod_max, experts.bank.down, g,
                coefficients, nullptr, nullptr, s.product_any_fb, s.experts.routed_sum);
        }
        const int sm_blocks = std::min(E * (H / 128), execution.multiprocessor_count() * 4);
        grouped_down_prefill_bn64_v100<<<sm_blocks, 256, 0, stream>>>(
            s.product_fp16, prod_max, s.product_any_fb, experts.bank.down, small_g, coefficients,
            s.experts.routed_sum);
    } else if (cols == 64) {
        const int blocks = std::min(max_jobs * (H / 128), execution.multiprocessor_count() * 4);
        grouped_down_prefill_bn64_v100<<<blocks, 256, 0, stream>>>(
            s.product_fp16, prod_max, s.product_any_fb, experts.bank.down, g, coefficients,
            s.experts.routed_sum);
    } else {
        const int blocks = std::min(max_jobs * (H / 128), execution.multiprocessor_count() * 4);
        grouped_down_prefill_bn32_v100<<<blocks, 256, 0, stream>>>(
            s.product_fp16, prod_max, s.product_any_fb, experts.bank.down, g, coefficients,
            s.experts.routed_sum);
    }

    if (cols != 8) {
        const int fb_blocks = std::min(assignments, execution.multiprocessor_count() * 2);
        grouped_down_fallback_v100<<<fb_blocks, 256, 0, stream>>>(
            input, prod_max, s.product_any_fb, experts.bank.gate_up, experts.bank.down, g,
            coefficients, s.experts.routed_sum);
    }

    shared_join.join();

    with_output(
        destination, mode,
        [&](auto output) {
            const int elements = tokens * H;
            const int threads  = elements <= 32768 ? 64 : 256;
            finish_routed_shared<<<(elements / 4 + threads - 1) / threads, threads, 0, stream>>>(
                s.experts.routed_sum, shared_out, shared_beta, output, elements);
        },
        validity);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048
