#pragma once

#include "core/layout.h"
#include "ops/common/numeric/math.h"
#include "ops/linear_attention/gated_delta_net/operands.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ninfer::ops::detail::gated_delta_net::v100 {

inline constexpr int kChunkSize64       = 64;
inline constexpr int kMinChunk64Tokens  = 192;
inline constexpr int kMaxWindowChunks64 = 20; // 1280 tokens -> 320 CTAs (exact 2 waves on 80 SMs), 29.5 MiB cap
inline constexpr int kMaxWindowTokens64 = kChunkSize64 * kMaxWindowChunks64;
inline constexpr int kLowerBlocks64     = 10; // 4x4 lower-triangular 16x16 sub-blocks

// Pre-scaled, swizzled FP16 Q/K chunk shared across all value heads in a Q/K group.
struct alignas(256) QkChunk64 {
    half q_h[kChunkSize64 * kStateDim];
    half k_h[kChunkSize64 * kStateDim];
};

// Packed contiguous fast-path FP16 control packet per (value_head, chunk64).
// block_id(rb, cb) = rb * (rb + 1) / 2 + cb for 0 <= cb <= rb < 4.
struct alignas(256) ControlChunk64 {
    half solve_h[kLowerBlocks64][256];
    half mqk_h[kLowerBlocks64][256];
    float prefix[kChunkSize64];
    float suffix[kChunkSize64];
    float key_prefix[kChunkSize64];
    float query_prefix[kChunkSize64];
    float solve_blk_inv[kLowerBlocks64];
    float mqk_blk_inv[kLowerBlocks64];
    float q_inv;
    float k_inv;
    std::uint32_t solve_fp32_mask;
    std::uint32_t mqk_fp32_mask;
    std::uint32_t qk_ok;
    float mqk_max;
    double g_total;
    std::uint32_t pad_[36];
};

// Separate cold exact-FP32/FP64 fallback storage, never touched on the fast path.
struct alignas(256) ControlFallback64 {
    float solve_f[kLowerBlocks64][256];
    float mqk_f[kLowerBlocks64][256];
    double g_prefix_f64[kChunkSize64];
    float q_mant[kChunkSize64];
    float k_mant[kChunkSize64];
};

static_assert(sizeof(QkChunk64) == 32768);
static_assert(sizeof(ControlChunk64) == 11520);
static_assert(sizeof(ControlChunk64) % 256 == 0);
static_assert(sizeof(ControlFallback64) == 21504);
static_assert(sizeof(ControlFallback64) % 256 == 0);

__host__ __device__ inline int chunk64_count(int tokens) {
    return (tokens - 1) / kChunkSize64 + 1;
}

inline int chunk64_window_chunks(int tokens) {
    return std::min(chunk64_count(tokens), kMaxWindowChunks64);
}

struct Chunk64WorkspaceLayout {
    TensorRegion qk;
    TensorRegion control;
    TensorRegion fallback;
    TensorRegion carry_state;
    std::size_t total_bytes;
};

inline Chunk64WorkspaceLayout chunk64_workspace_layout(int qk_heads, int value_heads, int tokens) {
    const std::size_t total_chunks = static_cast<std::size_t>(chunk64_count(tokens));
    const std::size_t per_chunk_head =
        sizeof(ControlChunk64) + sizeof(ControlFallback64) + sizeof(QkChunk64);
    if (static_cast<std::size_t>(value_heads) >
        std::numeric_limits<std::size_t>::max() / per_chunk_head / std::max<std::size_t>(1, total_chunks)) {
        throw std::overflow_error("GDN V100 BT=64 workspace size overflow");
    }
    const int chunks = chunk64_window_chunks(tokens);
    LayoutBuilder builder;
    Chunk64WorkspaceLayout layout{};
    layout.qk =
        builder.add_tensor(DType::U8, {int(sizeof(QkChunk64)), chunks, qk_heads}, 256, "gdn.v100.qk64");
    layout.control = builder.add_tensor(DType::U8, {int(sizeof(ControlChunk64)), chunks, value_heads},
                                        256, "gdn.v100.control64");
    layout.fallback = builder.add_tensor(DType::U8,
                                         {int(sizeof(ControlFallback64)), chunks, value_heads}, 256,
                                         "gdn.v100.fallback64");
    if (total_chunks > static_cast<std::size_t>(kMaxWindowChunks64)) {
        layout.carry_state = builder.add_tensor(
            DType::FP32, {kStateDim, kStateDim, value_heads}, 256, "gdn.v100.carry64");
    }
    layout.total_bytes = builder.finish(1, "GDN V100 BT=64 chunk workspace");
    return layout;
}

void launch_chunk64(const RecurrenceOperands& args, QkChunk64* qk, ControlChunk64* control,
                    ControlFallback64* fallback, float* carry_state, bool normalize_qk,
                    cudaStream_t stream);

} // namespace ninfer::ops::detail::gated_delta_net::v100
