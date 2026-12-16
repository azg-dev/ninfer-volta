#pragma once

#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/cuda/volta_mma.cuh"
#include "ops/common/cuda/volta_quadpair.cuh"
#include "ops/common/numeric/convert.cuh"
#include "ops/moe/kernels/cuda/block_scaled/clamped/launch.h"
#include "ops/moe/kernels/cuda/block_scaled/grouping.cuh"
#include "ops/moe/kernels/cuda/output.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace ninfer::ops::detail::moe_routed::v100_softcap {

// Fast branchless E4M3 pair -> FP16 pair (identical to qpn.cuh:16-22, exact including subnormals).
__device__ __forceinline__ half2 fp8_pair_to_half2(unsigned lo, unsigned hi) {
    const unsigned packed = (lo & 255u) | ((hi & 255u) << 16);
    unsigned bits         = ((packed << 8) & 0x80008000u) | ((packed << 7) & 0x3f803f80u);
    if ((lo & 127u) == 127u) bits |= 0x7fffu;
    if ((hi & 127u) == 127u) bits |= 0x7fff0000u;
    return __hmul2(*reinterpret_cast<const half2*>(&bits), __float2half2_rn(256.f));
}

// Fast branchless NVFP4 (8 nibbles in 32-bit word) -> 4 half2s in (0,4),(1,5),(2,6),(3,7) order,
// scaled by E4M3 group scale (bit-exact with E2M1 * E4M3 <= 2688 in FP16).
__device__ __forceinline__ void nvfp4_word_to_half2x4(unsigned word, half2 scale2, half2 (&out)[4]) {
    const half2 rebias = __float2half2_rn(16384.f);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned bits =
            ((word << (12 - 4 * j)) & 0x80008000u) |
            (j < 3 ? (word << (9 - 4 * j)) & 0x0e000e00u : (word >> 3) & 0x0e000e00u);
        out[j] = __hmul2(__hmul2(*reinterpret_cast<const half2*>(&bits), rebias), scale2);
    }
}

__device__ __forceinline__ float inverse_pow2(float scale) {
    return __uint_as_float((254u - (__float_as_uint(scale) >> 23)) << 23);
}

// Convert BF16 [K, N] -> K-permuted half2 [K/16, 8, N] in (0,4),(1,5),(2,6),(3,7) order per K8.
// When CheckSmallest is true (softcap extreme-multiplier tests), falls back if any nonzero
// element would underflow below FP16 subnormal floor.
template <int K, bool CheckSmallest = true>
__global__ __launch_bounds__(128) void prepare_bf16_to_fp16(const __nv_bfloat16* __restrict__ src,
                                                            std::uint16_t* __restrict__ dst_raw,
                                                            float* __restrict__ scales,
                                                            std::uint8_t* __restrict__ fallback,
                                                            int count) {
    const int row = int(blockIdx.x);
    if (row >= count) return;
    const int tid = int(threadIdx.x);
    const auto* x = src + std::int64_t(row) * K;

    unsigned largest = 0u, smallest = 0x7fffu;
    for (int i = tid * 8; i < K; i += 128 * 8) {
        const uint4 packed = __ldg(reinterpret_cast<const uint4*>(x + i));
        const unsigned words[4]{packed.x, packed.y, packed.z, packed.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned lo = words[j] & 0x7fffu, hi = (words[j] >> 16) & 0x7fffu;
            largest = max(largest, max(lo, hi));
            if constexpr (CheckSmallest) {
                smallest = min(smallest, min(lo ? lo : 0x7fffu, hi ? hi : 0x7fffu));
            }
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        largest = max(largest, __shfl_down_sync(0xffffffffu, largest, d));
        if constexpr (CheckSmallest) {
            smallest = min(smallest, __shfl_down_sync(0xffffffffu, smallest, d));
        }
    }
    __shared__ unsigned extrema[8];
    if ((tid & 31) == 0) {
        extrema[tid >> 5] = largest;
        if constexpr (CheckSmallest) extrema[4 + (tid >> 5)] = smallest;
    }
    __syncthreads();
    largest = max(max(extrema[0], extrema[1]), max(extrema[2], extrema[3]));
    if constexpr (CheckSmallest) {
        smallest = min(min(extrema[4], extrema[5]), min(extrema[6], extrema[7]));
    }

    float scale = 1.0f;
    bool fb     = false;
    if (largest >= 0x7f80u) {
        fb = true;
    } else if (largest != 0u) {
        const int exp_max = int(largest >> 7) - 127;
        const int shift   = min(120, max(-120, 15 - exp_max));
        scale             = __uint_as_float(unsigned(shift + 127) << 23);
        if constexpr (CheckSmallest) {
            if (exp_max + shift > 15 || smallest < 128u || int(smallest >> 7) + shift < 110)
                fb = true;
        } else {
            if (exp_max + shift > 15 || exp_max + shift < -10) fb = true;
        }
    }
    if (tid == 0) {
        scales[row]   = scale;
        fallback[row] = fb ? 1u : 0u;
    }
    if (fb) return;

    auto* dst = reinterpret_cast<half2*>(dst_raw + std::int64_t(row) * K);
    for (int g = tid; g < K / 16; g += 128) {
        const uint4 p0     = __ldg(reinterpret_cast<const uint4*>(x + g * 16));
        const uint4 p1     = __ldg(reinterpret_cast<const uint4*>(x + g * 16 + 8));
        const auto* v0     = reinterpret_cast<const __nv_bfloat16*>(&p0);
        const auto* v1     = reinterpret_cast<const __nv_bfloat16*>(&p1);
        __align__(16) half2 o0[4], o1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            o0[j] = __floats2half2_rn(__bfloat162float(v0[j]) * scale,
                                      __bfloat162float(v0[j + 4]) * scale);
            o1[j] = __floats2half2_rn(__bfloat162float(v1[j]) * scale,
                                      __bfloat162float(v1[j + 4]) * scale);
        }
        common::store_vec(dst + g * 8, *reinterpret_cast<const uint4*>(o0));
        common::store_vec(dst + g * 8 + 4, *reinterpret_cast<const uint4*>(o1));
    }
}

// Convert FP32 [K, N] -> K-permuted half2 [K/16, 8, N] in (0,4),(1,5),(2,6),(3,7) order per K8.
template <int K, bool CheckSmallest = true>
__global__ __launch_bounds__(128) void prepare_fp32_to_fp16(const float* __restrict__ src,
                                                            std::uint16_t* __restrict__ dst_raw,
                                                            float* __restrict__ scales,
                                                            std::uint8_t* __restrict__ fallback,
                                                            const int* __restrict__ live_count) {
    const int row = int(blockIdx.x);
    if (row >= *live_count) return;
    const int tid = int(threadIdx.x);
    const float* x = src + std::int64_t(row) * K;

    unsigned largest = 0u, smallest = 0x7f800000u;
    for (int i = tid * 4; i < K; i += 128 * 4) {
        const float4 v    = __ldg(reinterpret_cast<const float4*>(x + i));
        const unsigned u0 = __float_as_uint(v.x) & 0x7fffffffu;
        const unsigned u1 = __float_as_uint(v.y) & 0x7fffffffu;
        const unsigned u2 = __float_as_uint(v.z) & 0x7fffffffu;
        const unsigned u3 = __float_as_uint(v.w) & 0x7fffffffu;
        largest           = max(largest, max(max(u0, u1), max(u2, u3)));
        if constexpr (CheckSmallest) {
            smallest = min(smallest,
                           min(min(u0 ? u0 : 0x7f800000u, u1 ? u1 : 0x7f800000u),
                               min(u2 ? u2 : 0x7f800000u, u3 ? u3 : 0x7f800000u)));
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        largest = max(largest, __shfl_down_sync(0xffffffffu, largest, d));
        if constexpr (CheckSmallest) {
            smallest = min(smallest, __shfl_down_sync(0xffffffffu, smallest, d));
        }
    }
    __shared__ unsigned extrema[8];
    if ((tid & 31) == 0) {
        extrema[tid >> 5] = largest;
        if constexpr (CheckSmallest) extrema[4 + (tid >> 5)] = smallest;
    }
    __syncthreads();
    largest = max(max(extrema[0], extrema[1]), max(extrema[2], extrema[3]));
    if constexpr (CheckSmallest) {
        smallest = min(min(extrema[4], extrema[5]), min(extrema[6], extrema[7]));
    }

    float scale = 1.0f;
    bool fb     = false;
    if (largest >= 0x7f800000u) {
        fb = true;
    } else if (largest != 0u) {
        const int exp_max = int(largest >> 23) - 127;
        const int shift   = min(120, max(-120, 14 - exp_max));
        scale             = __uint_as_float(unsigned(shift + 127) << 23);
        if constexpr (CheckSmallest) {
            if (exp_max + shift > 15 || smallest < 0x00800000u ||
                int(smallest >> 23) - 127 + shift < -24) {
                fb = true;
            }
        } else {
            if (exp_max + shift > 15 || exp_max + shift < -10) fb = true;
        }
    }
    if (tid == 0) {
        scales[row]   = scale;
        fallback[row] = fb ? 1u : 0u;
    }
    if (fb) return;

    auto* dst = reinterpret_cast<half2*>(dst_raw + std::int64_t(row) * K);
    for (int g = tid; g < K / 16; g += 128) {
        const float4 v0 = __ldg(reinterpret_cast<const float4*>(x + g * 16));
        const float4 v1 = __ldg(reinterpret_cast<const float4*>(x + g * 16 + 4));
        const float4 v2 = __ldg(reinterpret_cast<const float4*>(x + g * 16 + 8));
        const float4 v3 = __ldg(reinterpret_cast<const float4*>(x + g * 16 + 12));
        __align__(16) half2 o0[4]{__floats2half2_rn(v0.x * scale, v1.x * scale),
                                  __floats2half2_rn(v0.y * scale, v1.y * scale),
                                  __floats2half2_rn(v0.z * scale, v1.z * scale),
                                  __floats2half2_rn(v0.w * scale, v1.w * scale)};
        __align__(16) half2 o1[4]{__floats2half2_rn(v2.x * scale, v3.x * scale),
                                  __floats2half2_rn(v2.y * scale, v3.y * scale),
                                  __floats2half2_rn(v2.z * scale, v3.z * scale),
                                  __floats2half2_rn(v2.w * scale, v3.w * scale)};
        common::store_vec(dst + g * 8, *reinterpret_cast<const uint4*>(o0));
        common::store_vec(dst + g * 8 + 4, *reinterpret_cast<const uint4*>(o1));
    }
}

template <int Experts>
__device__ __forceinline__ int scan_experts(int* warp_totals, int value) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
#pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
        const int other = __shfl_up_sync(0xffffffffu, value, delta);
        if (lane >= delta) value += other;
    }
    if (lane == 31) warp_totals[warp] = value;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < Experts / 32 - 1; ++i) {
        if (i < warp) value += warp_totals[i];
    }
    __syncthreads();
    return value;
}

template <int Experts>
__device__ __forceinline__ void publish_groups(moe_cuda::block_scaled::clamped::Groups groups,
                                               int count, int columns, int* scan) {
    const int e      = threadIdx.x;
    groups.counts[e] = count;
    if (groups.load_range) moe_cuda::block_scaled::publish_load_range<Experts>(groups.load_range, count);
    const int end     = scan_experts<Experts>(scan, count);
    const int begin   = end - count;
    groups.offsets[e] = begin;
    if (groups.cursors) groups.cursors[e] = begin;
    if (e == Experts - 1) groups.offsets[Experts] = end;
    const int jobs    = (count + columns - 1) / columns;
    const int end_job = scan_experts<Experts>(scan, jobs);
    for (int j = 0; j < jobs; ++j) {
        groups.job_experts[end_job - jobs + j] = e;
        groups.job_columns[end_job - jobs + j] = j * columns;
    }
    if (e == Experts - 1) *groups.jobs = end_job;
}

template <class Output>
__global__ void store_routed_sum(const float* __restrict__ sums, Output output, int elements) {
    const int i = (int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x)) * 4;
    if (i >= elements) return;
    auto v = common::load_vec<float4>(sums + i);
    if constexpr (std::is_same_v<Output, moe_cuda::BfloatResult>) {
        if (output.add_residual) {
            const auto lo = __bfloat1622float2(common::load_vec<__nv_bfloat162>(output.data + i));
            const auto hi =
                __bfloat1622float2(common::load_vec<__nv_bfloat162>(output.data + i + 2));
            v.x += lo.x;
            v.y += lo.y;
            v.z += hi.x;
            v.w += hi.y;
        }
        alignas(8) const __nv_bfloat162 packed[2]{__floats2bfloat162_rn(v.x, v.y),
                                                  __floats2bfloat162_rn(v.z, v.w)};
        common::store_vec(output.data + i, common::load_vec<uint2>(packed));
    } else {
        common::store_vec(output.data + i, v);
    }
}

} // namespace ninfer::ops::detail::moe_routed::v100_softcap
