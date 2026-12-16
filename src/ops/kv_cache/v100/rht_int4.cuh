#pragma once

#include "ops/kv_cache/kernels/hadamard.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace ninfer::ops::detail::kv {

// Balanced seed-0 256-bit RHT sign mask (compile-time immediates, 0 constant-cache loads).
// Bit (d & 31) of rht_sign_word(d >> 5) == 1 means s[d] = -1; 0 means s[d] = +1.
__host__ __device__ __forceinline__ constexpr std::uint32_t rht_sign_word(int r) noexcept {
    constexpr std::uint32_t kWords[8] = {
        0x118f27dcu, 0x5a659875u, 0xae402ecfu, 0xc530a031u,
        0xbbda055du, 0x4522933fu, 0x8b31b697u, 0xe338e9b7u,
    };
    return kWords[r];
}

__host__ __device__ __forceinline__ constexpr bool rht_sign_is_neg(int d) noexcept {
    return ((rht_sign_word(d >> 5) >> (d & 31)) & 1u) != 0u;
}

#if defined(__CUDACC__)

// Warp-level RHT forward: y = (x * s) H_256, lane l carries d = l + 32 * r.
__device__ __forceinline__ void rht_d256_forward_inplace(float (&vals)[8], int lane) {
    float local_max = 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        if ((rht_sign_word(r) >> lane) & 1u) vals[r] = -vals[r];
        local_max = fmaxf(local_max, fabsf(vals[r]));
    }
    const bool prescale = __any_sync(0xffffffffu, local_max > 0x1p118f);
    if (__builtin_expect(prescale, false)) {
#pragma unroll
        for (int r = 0; r < 8; ++r) vals[r] *= 0x1p-8f;
    }
    normalized_hadamard_d256_inplace(vals, lane);
    if (__builtin_expect(prescale, false)) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float v = vals[r] * 0x1p8f;
            vals[r]       = fminf(fmaxf(v, -3.4028234e38f), 3.4028234e38f);
        }
    }
}

// Warp-level RHT inverse: y = (x H_256) * s, lane l carries d = l + 32 * r.
__device__ __forceinline__ void rht_d256_inverse_inplace(float (&vals)[8], int lane) {
    float local_max = 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) local_max = fmaxf(local_max, fabsf(vals[r]));
    const bool prescale = __any_sync(0xffffffffu, local_max > 0x1p118f);
    if (__builtin_expect(prescale, false)) {
#pragma unroll
        for (int r = 0; r < 8; ++r) vals[r] *= 0x1p-8f;
    }
    normalized_hadamard_d256_inplace(vals, lane);
    if (__builtin_expect(prescale, false)) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float v = vals[r] * 0x1p8f;
            vals[r]       = fminf(fmaxf(v, -3.4028234e38f), 3.4028234e38f);
        }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        if ((rht_sign_word(r) >> lane) & 1u) vals[r] = -vals[r];
    }
}

struct Int4Fp16Scale {
    __half scale;
    float inverse_scale;
};

// Symmetric INT4 [-7..+7] group-32 FP16 scale: s = FP16_RNE(min(absmax/7, 65504)).
__device__ __forceinline__ Int4Fp16Scale int4_fp16_scale(float absmax) {
    const float raw               = absmax > 0.0f ? fminf(absmax / 7.0f, 65504.0f) : 0.0f;
    const __half scale            = __float2half_rn(raw);
    const float represented_scale = __half2float(scale);
    return {
        .scale         = scale,
        .inverse_scale = represented_scale > 0.0f ? 1.0f / represented_scale : 0.0f,
    };
}

// Quantize one element to unsigned offset-binary nibble u = q + 8 in [1..15] (zero -> 8).
__device__ __forceinline__ unsigned int4_quant_u4(float x, float inv_scale) {
    if (inv_scale == 0.0f || isnan(x)) return 8u;
    const float scaled = fminf(fmaxf(x * inv_scale, -7.0f), 7.0f);
    int q              = __float2int_rn(scaled);
    q                  = max(-7, min(7, q));
    return static_cast<unsigned>(q + 8);
}

// Register-only Volta dequant of 8 packed INT4 elements (1 uint32_t -> 4 x half2 = 8 FP16).
// Packing: byte j (j=0..3) low nibble = elem j, high nibble = elem j + 4.
__device__ __forceinline__ uint4 direct_dequant8_i4(unsigned w, __half2 s2) {
    const __half2 bias = __half2half2(__ushort_as_half(0x6408u)); // 1032.0h = 1024 + 8
    const unsigned lo  = w & 0x0F0F0F0Fu;
    const unsigned hi  = (w >> 4) & 0x0F0F0F0Fu;
    const unsigned p0  = __byte_perm(lo, 0x64646464u, 0x4140);
    const unsigned p1  = __byte_perm(lo, 0x64646464u, 0x4342);
    const unsigned p2  = __byte_perm(hi, 0x64646464u, 0x4140);
    const unsigned p3  = __byte_perm(hi, 0x64646464u, 0x4342);
    const __half2 y0   = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&p0), bias), s2);
    const __half2 y1   = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&p1), bias), s2);
    const __half2 y2   = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&p2), bias), s2);
    const __half2 y3   = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&p3), bias), s2);
    return make_uint4(*reinterpret_cast<const unsigned*>(&y0),
                      *reinterpret_cast<const unsigned*>(&y1),
                      *reinterpret_cast<const unsigned*>(&y2),
                      *reinterpret_cast<const unsigned*>(&y3));
}

// Register-only Volta dequant of 16 packed INT4 elements (uint2 = 8 bytes -> 16 FP16).
// Zero LDS, zero SMEM LUT, zero bank conflicts.
__device__ __forceinline__ void direct_dequant16_i4(uint2 codes, __half scale, uint4& lo,
                                                    uint4& hi) {
    const __half2 s2 = __half2half2(scale);
    lo               = direct_dequant8_i4(codes.x, s2);
    hi               = direct_dequant8_i4(codes.y, s2);
}

#endif // defined(__CUDACC__)

// Extract signed q in [-7..+7] for element d in [0..255] from a 128-byte INT4 row.
__host__ __device__ __forceinline__ int extract_i4_code(const std::uint8_t* row_codes,
                                                        int d) noexcept {
    const int word_idx = d >> 3;
    const int in_word  = d & 7;
    const int byte_idx = (word_idx << 2) | (in_word & 3);
    const std::uint8_t byte = row_codes[byte_idx];
    const int u = (in_word >= 4) ? static_cast<int>(byte >> 4) : static_cast<int>(byte & 0x0Fu);
    return u - 8;
}

} // namespace ninfer::ops::detail::kv
