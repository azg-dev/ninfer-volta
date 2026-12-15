#pragma once

#include "ops/linear/kernels/bf16/v100/bf16_cublas.h"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/host/launch.h"
#include "ops/common/numeric/convert.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

bool volta_cublas_prepare(cudaStream_t stream);
bool volta_cublas_gemm_tn(const half* a, const half* b, void* c, cudaDataType_t c_type, int m,
                          int n, int k, float alpha, cudaStream_t stream);

namespace v100_bf16_cublas {

inline constexpr std::size_t align256(std::size_t n) noexcept {
    return (n + 255u) & ~std::size_t{255u};
}

inline constexpr std::size_t staging_bytes(int rows, int k, int slice_tokens) noexcept {
    const std::size_t m_pad = static_cast<std::size_t>((rows + 7) & ~7);
    const std::size_t n_pad = static_cast<std::size_t>((slice_tokens + 7) & ~7);
    const std::size_t kk    = static_cast<std::size_t>(k);
    return align256(m_pad * kk * sizeof(half)) + align256(n_pad * kk * sizeof(half)) +
           align256(m_pad * n_pad * sizeof(float)) + align256(m_pad) + align256(m_pad) +
           align256(n_pad) + align256(n_pad);
}

struct StagingLayout {
    half* w_fp16          = nullptr;
    half* x_fp16          = nullptr;
    float* c_f32          = nullptr;
    std::int8_t* w_shift  = nullptr;
    std::uint8_t* w_fb    = nullptr;
    std::int8_t* x_shift  = nullptr;
    std::uint8_t* x_fb    = nullptr;
    int m_pad             = 0;
    int n_pad             = 0;
};

inline StagingLayout partition_staging(void* base, int rows, int k, int slice_tokens) noexcept {
    StagingLayout s;
    s.m_pad            = (rows + 7) & ~7;
    s.n_pad            = (slice_tokens + 7) & ~7;
    auto* cur          = static_cast<unsigned char*>(base);
    auto take          = [&](std::size_t bytes) -> void* {
        void* p = cur;
        cur += align256(bytes);
        return p;
    };
    s.w_fp16  = static_cast<half*>(take(std::size_t(s.m_pad) * k * sizeof(half)));
    s.x_fp16  = static_cast<half*>(take(std::size_t(s.n_pad) * k * sizeof(half)));
    s.c_f32   = static_cast<float*>(take(std::size_t(s.m_pad) * s.n_pad * sizeof(float)));
    s.w_shift = static_cast<std::int8_t*>(take(std::size_t(s.m_pad)));
    s.w_fb    = static_cast<std::uint8_t*>(take(std::size_t(s.m_pad)));
    s.x_shift = static_cast<std::int8_t*>(take(std::size_t(s.n_pad)));
    s.x_fb    = static_cast<std::uint8_t*>(take(std::size_t(s.n_pad)));
    return s;
}

__device__ __forceinline__ float dot_bf16_row_fp32(const __nv_bfloat16* x_row,
                                                   const __nv_bfloat16* w_row, int k) {
    double sum = 0.0;
#pragma unroll 1
    for (int i = 0; i < k; i += 8) {
        const uint4 xv  = __ldg(reinterpret_cast<const uint4*>(x_row + i));
        const uint4 wv  = __ldg(reinterpret_cast<const uint4*>(w_row + i));
        const float2 a0 = common::bf16x2_bits_to_float2(xv.x);
        const float2 b0 = common::bf16x2_bits_to_float2(wv.x);
        sum             = fma(double(a0.x), double(b0.x), sum);
        sum             = fma(double(a0.y), double(b0.y), sum);
        const float2 a1 = common::bf16x2_bits_to_float2(xv.y);
        const float2 b1 = common::bf16x2_bits_to_float2(wv.y);
        sum             = fma(double(a1.x), double(b1.x), sum);
        sum             = fma(double(a1.y), double(b1.y), sum);
        const float2 a2 = common::bf16x2_bits_to_float2(xv.z);
        const float2 b2 = common::bf16x2_bits_to_float2(wv.z);
        sum             = fma(double(a2.x), double(b2.x), sum);
        sum             = fma(double(a2.y), double(b2.y), sum);
        const float2 a3 = common::bf16x2_bits_to_float2(xv.w);
        const float2 b3 = common::bf16x2_bits_to_float2(wv.w);
        sum             = fma(double(a3.x), double(b3.x), sum);
        sum             = fma(double(a3.y), double(b3.y), sum);
    }
    return float(sum);
}

__device__ __forceinline__ float unscale_pow2(float v, int s) {
    if (__builtin_expect(s >= -126 && s <= 127, true)) {
        return v * __uint_as_float(unsigned(s + 127) << 23);
    }
    const int s0 = s >> 1;
    const int s1 = s - s0;
    return (v * __uint_as_float(unsigned(s0 + 127) << 23)) *
           __uint_as_float(unsigned(s1 + 127) << 23);
}

__device__ __forceinline__ void update_extrema_u4(uint4 raw, unsigned& max_u, unsigned& min_nz) {
    const unsigned words[4]{raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned lo = words[j] & 0x7fffu;
        const unsigned hi = (words[j] >> 16) & 0x7fffu;
        max_u             = max(max_u, max(lo, hi));
        min_nz            = min(min_nz, min(lo ? lo : 0x7fffu, hi ? hi : 0x7fffu));
    }
}

__device__ __forceinline__ uint4 scale_bf16_u4_to_fp16(uint4 raw, float scale) {
    const unsigned words[4]{raw.x, raw.y, raw.z, raw.w};
    __align__(16) half2 h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = common::bf16x2_bits_to_float2(words[j]);
        h[j]           = __floats2half2_rn(f.x * scale, f.y * scale);
    }
    return *reinterpret_cast<const uint4*>(h);
}

__device__ __forceinline__ void compute_exact_row_shift(unsigned bmax, unsigned bmin, int& shift,
                                                        unsigned& fb) {
    if (bmax >= 0x7f80u) {
        shift = 0;
        fb    = 1u;
    } else if (bmax == 0u) {
        shift = 0;
        fb    = 0u;
    } else {
        const int exp_max = (bmax >= 0x0080u) ? (int(bmax >> 7) - 127) : -127;
        const int sh      = max(-120, min(120, 14 - exp_max));
        // Normal BF16 LSB is 2^(e_b - 134) -> exact in FP16 iff e_b + sh >= 110.
        // Subnormal BF16 LSB is >= 2^-133 -> exact in FP16 iff sh >= 109.
        const bool exact =
            (bmin >= 0x0080u) ? (int(bmin >> 7) + sh >= 110) : (sh >= 109);
        shift = exact ? sh : 0;
        fb    = exact ? 0u : 1u;
    }
}

// Single-pass K=2048 BF16 -> exact power-of-2 scaled FP16 (2 uint4 loads/thread, 1 HBM read).
__global__ __launch_bounds__(128, 8) void bf16_to_fp16_rows_k2048_kernel(
    const __nv_bfloat16* __restrict__ src, int rows, half* __restrict__ dst,
    std::int8_t* __restrict__ shift_out, std::uint8_t* __restrict__ fb_out) {
    const int row  = int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    auto* dst_row  = reinterpret_cast<uint4*>(dst + std::int64_t(row) * 2048);

    if (row >= rows) {
        dst_row[tid]       = uint4{0u, 0u, 0u, 0u};
        dst_row[tid + 128] = uint4{0u, 0u, 0u, 0u};
        if (tid == 0) {
            shift_out[row] = 0;
            fb_out[row]    = 0u;
        }
        return;
    }

    __shared__ unsigned s_max[4];
    __shared__ unsigned s_min[4];

    const auto* src_row = reinterpret_cast<const uint4*>(src + std::int64_t(row) * 2048);
    const uint4 r0      = __ldg(src_row + tid);
    const uint4 r1      = __ldg(src_row + tid + 128);

    unsigned max_u  = 0u;
    unsigned min_nz = 0x7fffu;
    update_extrema_u4(r0, max_u, min_nz);
    update_extrema_u4(r1, max_u, min_nz);

#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        max_u  = max(max_u, __shfl_down_sync(0xffffffffu, max_u, d));
        min_nz = min(min_nz, __shfl_down_sync(0xffffffffu, min_nz, d));
    }
    if (lane == 0) {
        s_max[warp] = max_u;
        s_min[warp] = min_nz;
    }
    __syncthreads();

    const unsigned bmax = max(max(s_max[0], s_max[1]), max(s_max[2], s_max[3]));
    const unsigned bmin = min(min(s_min[0], s_min[1]), min(s_min[2], s_min[3]));

    int shift   = 0;
    unsigned fb = 0u;
    compute_exact_row_shift(bmax, bmin, shift, fb);
    if (tid == 0) {
        shift_out[row] = static_cast<std::int8_t>(shift);
        fb_out[row]    = static_cast<std::uint8_t>(fb);
    }

    if (fb != 0u || bmax == 0u) {
        dst_row[tid]       = uint4{0u, 0u, 0u, 0u};
        dst_row[tid + 128] = uint4{0u, 0u, 0u, 0u};
    } else {
        const float scale  = __uint_as_float(unsigned(shift + 127) << 23);
        dst_row[tid]       = scale_bf16_u4_to_fp16(r0, scale);
        dst_row[tid + 128] = scale_bf16_u4_to_fp16(r1, scale);
    }
}

// Generic K (% 8 == 0) BF16 -> exact power-of-2 scaled FP16 (2-pass).
__global__ __launch_bounds__(128, 8) void bf16_to_fp16_rows_generic_kernel(
    const __nv_bfloat16* __restrict__ src, int rows, int k, half* __restrict__ dst,
    std::int8_t* __restrict__ shift_out, std::uint8_t* __restrict__ fb_out) {
    const int row  = int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k8   = k >> 3;
    auto* dst_row  = reinterpret_cast<uint4*>(dst + std::int64_t(row) * k);

    if (row >= rows) {
        for (int i = tid; i < k8; i += 128) dst_row[i] = uint4{0u, 0u, 0u, 0u};
        if (tid == 0) {
            shift_out[row] = 0;
            fb_out[row]    = 0u;
        }
        return;
    }

    __shared__ unsigned s_max[4];
    __shared__ unsigned s_min[4];

    const auto* src_row = reinterpret_cast<const uint4*>(src + std::int64_t(row) * k);
    unsigned max_u      = 0u;
    unsigned min_nz     = 0x7fffu;
    for (int i = tid; i < k8; i += 128) {
        update_extrema_u4(__ldg(src_row + i), max_u, min_nz);
    }

#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        max_u  = max(max_u, __shfl_down_sync(0xffffffffu, max_u, d));
        min_nz = min(min_nz, __shfl_down_sync(0xffffffffu, min_nz, d));
    }
    if (lane == 0) {
        s_max[warp] = max_u;
        s_min[warp] = min_nz;
    }
    __syncthreads();

    const unsigned bmax = max(max(s_max[0], s_max[1]), max(s_max[2], s_max[3]));
    const unsigned bmin = min(min(s_min[0], s_min[1]), min(s_min[2], s_min[3]));

    int shift   = 0;
    unsigned fb = 0u;
    compute_exact_row_shift(bmax, bmin, shift, fb);
    if (tid == 0) {
        shift_out[row] = static_cast<std::int8_t>(shift);
        fb_out[row]    = static_cast<std::uint8_t>(fb);
    }

    if (fb != 0u || bmax == 0u) {
        for (int i = tid; i < k8; i += 128) dst_row[i] = uint4{0u, 0u, 0u, 0u};
    } else {
        const float scale = __uint_as_float(unsigned(shift + 127) << 23);
        for (int i = tid; i < k8; i += 128) {
            dst_row[i] = scale_bf16_u4_to_fp16(__ldg(src_row + i), scale);
        }
    }
}

inline void launch_prepare_rows(const __nv_bfloat16* src, int rows, int m_pad, int k, half* dst,
                                std::int8_t* shift_out, std::uint8_t* fb_out,
                                cudaStream_t stream) {
    if (k == 2048) {
        bf16_to_fp16_rows_k2048_kernel<<<m_pad, 128, 0, stream>>>(src, rows, dst, shift_out, fb_out);
    } else {
        bf16_to_fp16_rows_generic_kernel<<<m_pad, 128, 0, stream>>>(src, rows, k, dst, shift_out,
                                                                    fb_out);
    }
    CUDA_CHECK(cudaGetLastError());
}

// FP32 output finisher (Router scores[tok * out_ld + row]).
__global__ __launch_bounds__(256, 4) void bf16_cublas_finish_f32_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ c_f32, const std::int8_t* __restrict__ w_shift,
    const std::uint8_t* __restrict__ w_fb, const std::int8_t* __restrict__ x_shift,
    const std::uint8_t* __restrict__ x_fb, float* __restrict__ out, int rows, int m_pad, int tokens,
    int k, int out_ld) {
    const int row = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (row >= rows) return;
    const int t0            = int(blockIdx.y) * 2;
    const std::uint8_t rfb  = w_fb[row];
    const int rsh           = int(w_shift[row]);
#pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
        const int t = t0 + dt;
        if (t >= tokens) break;
        float val;
        if (__builtin_expect(rfb != 0u || x_fb[t] != 0u, false)) {
            val = dot_bf16_row_fp32(x + std::int64_t(t) * k, w + std::int64_t(row) * k, k);
        } else {
            val = unscale_pow2(c_f32[std::int64_t(t) * m_pad + row], -(rsh + int(x_shift[t])));
        }
        out[std::int64_t(t) * out_ld + row] = val;
    }
}

// Vectorized 8-row x 2-token BF16 output finisher (PLE & general aligned BF16 linear).
__global__ __launch_bounds__(256, 4) void bf16_cublas_finish_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ c_f32, const std::int8_t* __restrict__ w_shift,
    const std::uint8_t* __restrict__ w_fb, const std::int8_t* __restrict__ x_shift,
    const std::uint8_t* __restrict__ x_fb, __nv_bfloat16* __restrict__ out, int rows, int m_pad,
    int tokens, int k) {
    const int r0 = (int(blockIdx.x) * 256 + int(threadIdx.x)) * 8;
    if (r0 >= rows) return;
    const int t0 = int(blockIdx.y) * 2;

    const std::uint64_t fb64 = *reinterpret_cast<const std::uint64_t*>(w_fb + r0);
    const std::uint64_t sh64 = *reinterpret_cast<const std::uint64_t*>(w_shift + r0);
    const bool any_row_fb    = (fb64 != 0ULL);

    int rsh[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        rsh[j] = static_cast<int>(static_cast<std::int8_t>((sh64 >> (j * 8)) & 0xffULL));
    }

#pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
        const int t = t0 + dt;
        if (t >= tokens) break;
        const std::uint8_t tfb = x_fb[t];
        const int tsh          = int(x_shift[t]);

        float v[8];
        if (__builtin_expect(!any_row_fb && tfb == 0u, true)) {
            const float* cp = c_f32 + std::int64_t(t) * m_pad + r0;
            const float4 c0 = __ldg(reinterpret_cast<const float4*>(cp));
            const float4 c1 = __ldg(reinterpret_cast<const float4*>(cp + 4));
            v[0]            = unscale_pow2(c0.x, -(rsh[0] + tsh));
            v[1]            = unscale_pow2(c0.y, -(rsh[1] + tsh));
            v[2]            = unscale_pow2(c0.z, -(rsh[2] + tsh));
            v[3]            = unscale_pow2(c0.w, -(rsh[3] + tsh));
            v[4]            = unscale_pow2(c1.x, -(rsh[4] + tsh));
            v[5]            = unscale_pow2(c1.y, -(rsh[5] + tsh));
            v[6]            = unscale_pow2(c1.z, -(rsh[6] + tsh));
            v[7]            = unscale_pow2(c1.w, -(rsh[7] + tsh));
        } else {
            const float* cp = c_f32 + std::int64_t(t) * m_pad + r0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const bool need_fb = tfb != 0u || (((fb64 >> (j * 8)) & 0xffULL) != 0ULL);
                if (need_fb) {
                    v[j] = dot_bf16_row_fp32(x + std::int64_t(t) * k,
                                             w + std::int64_t(r0 + j) * k, k);
                } else {
                    v[j] = unscale_pow2(cp[j], -(rsh[j] + tsh));
                }
            }
        }

        uint4 packed;
        auto* out_h2 = reinterpret_cast<__nv_bfloat162*>(&packed);
        out_h2[0]    = common::bf16x2_rn(v[0], v[1]);
        out_h2[1]    = common::bf16x2_rn(v[2], v[3]);
        out_h2[2]    = common::bf16x2_rn(v[4], v[5]);
        out_h2[3]    = common::bf16x2_rn(v[6], v[7]);
        common::store_vec(out + std::int64_t(t) * rows + r0, packed);
    }
}

bool launch_v100_bf16_cublas_f32(const __nv_bfloat16* x, const __nv_bfloat16* w, float* out,
                                 int rows, int tokens, int k, int out_ld, void* scratch,
                                 std::size_t scratch_bytes, int max_slice, cudaStream_t stream) {
    if (!scratch || k <= 0 || (k & 7) != 0 || tokens < 128 || rows <= 0) return false;
    const int slice = std::min(tokens, max_slice);
    if (scratch_bytes < staging_bytes(rows, k, slice)) return false;
    if (!volta_cublas_prepare(stream)) return false;

    const StagingLayout st = partition_staging(scratch, rows, k, slice);
    launch_prepare_rows(w, rows, st.m_pad, k, st.w_fp16, st.w_shift, st.w_fb, stream);

    for (int t0 = 0; t0 < tokens; t0 += slice) {
        const int count = std::min(tokens - t0, slice);
        const int n_pad = (count + 7) & ~7;
        const auto* xt  = x + std::int64_t(t0) * k;
        launch_prepare_rows(xt, count, n_pad, k, st.x_fp16, st.x_shift, st.x_fb, stream);
        if (!volta_cublas_gemm_tn(st.w_fp16, st.x_fp16, st.c_f32, CUDA_R_32F, st.m_pad, n_pad, k,
                                  1.0f, stream)) {
            return false;
        }
        const dim3 grid(static_cast<unsigned>((rows + 255) / 256),
                        static_cast<unsigned>((count + 1) / 2));
        bf16_cublas_finish_f32_kernel<<<grid, 256, 0, stream>>>(
            xt, w, st.c_f32, st.w_shift, st.w_fb, st.x_shift, st.x_fb,
            out + std::int64_t(t0) * out_ld, rows, st.m_pad, count, k, out_ld);
        CUDA_CHECK(cudaGetLastError());
    }
    return true;
}

inline bool launch_v100_bf16_cublas_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w,
                                         __nv_bfloat16* out, int rows, int tokens, int k,
                                         void* scratch, std::size_t scratch_bytes, int slice,
                                         cudaStream_t stream) {
    if (!scratch || k <= 0 || (k & 7) != 0 || (rows & 7) != 0 || tokens < 128 || rows <= 0 ||
        slice < 8)
        return false;
    slice = std::min(tokens, slice);
    if (scratch_bytes < staging_bytes(rows, k, slice)) return false;
    if (!volta_cublas_prepare(stream)) return false;

    const StagingLayout st = partition_staging(scratch, rows, k, slice);
    launch_prepare_rows(w, rows, st.m_pad, k, st.w_fp16, st.w_shift, st.w_fb, stream);

    for (int t0 = 0; t0 < tokens; t0 += slice) {
        const int count = std::min(tokens - t0, slice);
        const int n_pad = (count + 7) & ~7;
        const auto* xt  = x + std::int64_t(t0) * k;
        launch_prepare_rows(xt, count, n_pad, k, st.x_fp16, st.x_shift, st.x_fb, stream);
        if (!volta_cublas_gemm_tn(st.w_fp16, st.x_fp16, st.c_f32, CUDA_R_32F, st.m_pad, n_pad, k,
                                  1.0f, stream)) {
            return false;
        }
        const dim3 grid(static_cast<unsigned>((rows / 8 + 255) / 256),
                        static_cast<unsigned>((count + 1) / 2));
        bf16_cublas_finish_bf16_vec8_kernel<<<grid, 256, 0, stream>>>(
            xt, w, st.c_f32, st.w_shift, st.w_fb, st.x_shift, st.x_fb,
            out + std::int64_t(t0) * rows, rows, st.m_pad, count, k);
        CUDA_CHECK(cudaGetLastError());
    }
    return true;
}

} // namespace v100_bf16_cublas
} // namespace ninfer::ops::detail
