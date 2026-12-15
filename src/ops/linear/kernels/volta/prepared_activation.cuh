#pragma once
#include "ops/common/numeric/convert.cuh"
#include "ops/linear/kernels/volta/packed.cuh"

namespace ninfer::ops::detail {
// Prepared once per token tile in caller-owned workspace. The exceptional
// correction list preserves the original BF16 input range without host reads.
struct VoltaActivationTile {
    float scale;
    bool fallback;
    VoltaActivationResiduals residuals;
};

struct VoltaPreparedActivation {
    half* values               = nullptr;
    VoltaActivationTile* tiles = nullptr;
};

// Single-pass register-cached activation prep for K <= Vecs * 1024 (K divisible by 8).
// Reads BF16 input from HBM once on the exact fast path (zero second pass, vectorized half2).
template <int Vecs>
__global__ __launch_bounds__(128, 4) void volta_prepare_activation_fast(
    const __nv_bfloat16* __restrict__ x, int k, VoltaPreparedActivation prepared) {
    __shared__ unsigned extrema[8];
    __shared__ VoltaActivationResiduals residuals;
    const int tid       = int(threadIdx.x);
    const int k8        = k >> 3;
    const std::int64_t begin = std::int64_t(blockIdx.x) * k;
    const auto* x_row   = reinterpret_cast<const uint4*>(x + begin);
    auto* dst_row       = reinterpret_cast<uint4*>(prepared.values + begin);

    uint4 raw[Vecs];
    unsigned largest = 0u, smallest = 0x7fffu;
#pragma unroll
    for (int v = 0; v < Vecs; ++v) {
        const int idx = tid + v * 128;
        if (idx < k8) {
            raw[v] = __ldg(x_row + idx);
            const unsigned words[4]{raw[v].x, raw[v].y, raw[v].z, raw[v].w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned lo = words[j] & 0x7fffu, hi = (words[j] >> 16) & 0x7fffu;
                largest  = max(largest, max(lo, hi));
                smallest = min(smallest, min(lo ? lo : 0x7fffu, hi ? hi : 0x7fffu));
            }
        }
    }
#pragma unroll
    for (int delta = 16; delta; delta >>= 1) {
        largest  = max(largest, __shfl_down_sync(0xffffffffu, largest, delta));
        smallest = min(smallest, __shfl_down_sync(0xffffffffu, smallest, delta));
    }
    if ((tid & 31) == 0) {
        extrema[tid >> 5]     = largest;
        extrema[4 + (tid >> 5)] = smallest;
    }
    __syncthreads();
    largest  = max(max(extrema[0], extrema[1]), max(extrema[2], extrema[3]));
    smallest = min(min(extrema[4], extrema[5]), min(extrema[6], extrema[7]));

    const int exponent = min(120, max(-120, 15 - (int(largest >> 7) - 127)));
    const bool exact =
        largest < 0x7f80u && smallest >= 128u && int(smallest >> 7) + exponent >= 110;
    const float scale = __uint_as_float(unsigned(exponent + 127) << 23);

    auto& tile = prepared.tiles[blockIdx.x];
    if (__builtin_expect(exact, true)) {
        if (tid == 0) {
            tile.scale               = scale;
            tile.fallback            = false;
            tile.residuals.count     = 0u;
            tile.residuals.nonfinite = 0u;
        }
    } else {
        const bool fallback = volta_activation_residuals(x + begin, k, scale, residuals, false);
        if (tid == 0) {
            tile.scale               = scale;
            tile.fallback            = fallback;
            tile.residuals.count     = residuals.count;
            tile.residuals.nonfinite = residuals.nonfinite;
        }
        if (!fallback && tid < int(residuals.count)) {
            tile.residuals.index[tid] = residuals.index[tid];
            tile.residuals.value[tid] = residuals.value[tid];
        }
    }

#pragma unroll
    for (int v = 0; v < Vecs; ++v) {
        const int idx = tid + v * 128;
        if (idx < k8) {
            const unsigned words[4]{raw[v].x, raw[v].y, raw[v].z, raw[v].w};
            __align__(16) half2 h[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = common::bf16x2_bits_to_float2(words[j]);
                h[j]           = __floats2half2_rn(f.x * scale, f.y * scale);
            }
            dst_row[idx] = *reinterpret_cast<const uint4*>(h);
        }
    }
}

template <int Tokens>
__global__ void volta_prepare_activation(const __nv_bfloat16* x, int k, int tokens,
                                         VoltaPreparedActivation prepared) {
    __shared__ unsigned extrema[8];
    __shared__ VoltaActivationResiduals residuals;
    const int begin = int(blockIdx.x) * Tokens * k;
    const int count = min(Tokens, tokens - int(blockIdx.x) * Tokens) * k;
    bool exact;
    const float scale   = volta_activation_scale(x + begin, count, extrema, exact);
    const bool fallback = volta_activation_residuals(x + begin, count, scale, residuals, exact);
    auto& tile          = prepared.tiles[blockIdx.x];
    if (threadIdx.x == 0) {
        tile.scale               = scale;
        tile.fallback            = fallback;
        tile.residuals.count     = residuals.count;
        tile.residuals.nonfinite = residuals.nonfinite;
    }
    if (!fallback && threadIdx.x < residuals.count) {
        tile.residuals.index[threadIdx.x] = residuals.index[threadIdx.x];
        tile.residuals.value[threadIdx.x] = residuals.value[threadIdx.x];
    }
    for (int i = threadIdx.x * 8; i < count; i += 128 * 8) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(x + begin + i));
        const unsigned words[4]{raw.x, raw.y, raw.z, raw.w};
        __align__(16) half2 h[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = common::bf16x2_bits_to_float2(words[j]);
            h[j]           = __floats2half2_rn(f.x * scale, f.y * scale);
        }
        *reinterpret_cast<uint4*>(prepared.values + begin + i) =
            *reinterpret_cast<const uint4*>(h);
    }
}

inline void launch_volta_prepare_activation(const __nv_bfloat16* x, int k, int tokens,
                                            VoltaPreparedActivation prepared, cudaStream_t stream) {
    if ((k & 7) == 0 && k <= 1024) {
        volta_prepare_activation_fast<1><<<tokens, 128, 0, stream>>>(x, k, prepared);
    } else if ((k & 7) == 0 && k <= 2048) {
        volta_prepare_activation_fast<2><<<tokens, 128, 0, stream>>>(x, k, prepared);
    } else if ((k & 7) == 0 && k <= 4096) {
        volta_prepare_activation_fast<4><<<tokens, 128, 0, stream>>>(x, k, prepared);
    } else {
        volta_prepare_activation<1><<<tokens, 128, 0, stream>>>(x, k, tokens, prepared);
    }
}

} // namespace ninfer::ops::detail
