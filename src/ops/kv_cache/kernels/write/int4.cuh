#pragma once

#include "ops/common/cuda/reduce.cuh"
#include "ops/kv_cache/kernels/layout.cuh"
#include "ops/kv_cache/v100/rht_int4.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace ninfer::ops::detail::kv {

template <typename Geometry>
__device__ __forceinline__ void
write_i4_vec(const __nv_bfloat16* __restrict__ src, std::uint8_t* __restrict__ dst_codes,
             __half* __restrict__ dst_scales, int token, int kv_head, std::int64_t record,
             int page_off, int lane) {
    constexpr unsigned FullMask = 0xffffffffu;
    float vals[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d = lane + 32 * r;
        vals[r]     = __bfloat162float(src[source_offset<Geometry>(kv_head, d, token)]);
    }
    rht_d256_forward_inplace(vals, lane);

    std::uint32_t out_word = 0u;
    __half out_scale       = __ushort_as_half(0);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float absmax   = common::warp_max(fabsf(vals[r]), FullMask);
        const auto qsc       = int4_fp16_scale(absmax);
        const unsigned u     = int4_quant_u4(vals[r], qsc.inverse_scale);
        const unsigned hi_u  = __shfl_down_sync(FullMask, u, 4);
        const unsigned byte  = u | (hi_u << 4);
        const unsigned b1    = __shfl_down_sync(FullMask, byte, 1);
        const unsigned b2    = __shfl_down_sync(FullMask, byte, 2);
        const unsigned b3    = __shfl_down_sync(FullMask, byte, 3);
        const unsigned word  = byte | (b1 << 8) | (b2 << 16) | (b3 << 24);
        const unsigned w_sel = __shfl_sync(FullMask, word, (lane & 3) << 3);
        if ((lane >> 2) == r) out_word = w_sel;
        if (lane == r) out_scale = qsc.scale;
    }

    const std::int64_t code_base = Int4G32Layout::code_offset(record, kv_head, 0, page_off);
    reinterpret_cast<std::uint32_t*>(dst_codes + code_base)[lane] = out_word;
    if (lane < kInt4Groups) {
        const std::int64_t scale_base = Int4G32Layout::scale_offset(record, kv_head, 0, page_off);
        dst_scales[scale_base + lane] = out_scale;
    }
}

template <typename Geometry, typename Metadata, bool MultiBatch = false>
__launch_bounds__(256) __global__
    void write_i4_kernel(const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
                         const std::int32_t* __restrict__ positions, Metadata metadata,
                         std::uint8_t* __restrict__ cache_k, std::uint8_t* __restrict__ cache_v,
                         __half* __restrict__ scale_k, __half* __restrict__ scale_v,
                         std::int32_t width) {
    if constexpr (MultiBatch) {
        const int batch = blockIdx.z;
        metadata.table_rows += batch;
        if (metadata.valid_columns) metadata.valid_columns += batch;
        const auto offset = static_cast<std::int64_t>(batch) * width * 256 * Geometry::KVHeads;
        k += offset;
        v += offset;
        positions += static_cast<std::int64_t>(batch) * width;
    }
    constexpr int Warps         = 8;
    constexpr unsigned FullMask = 0xffffffffu;
    const int tokens            = metadata.valid_tokens(width);
    if (tokens <= 0) return;
    const int warp              = static_cast<int>(threadIdx.x) >> 5;
    const int lane              = static_cast<int>(threadIdx.x) & 31;
    using Row = std::conditional_t<std::is_same_v<Metadata, RaggedMetadata>, std::int64_t, int>;
    const Row unit  = static_cast<Row>(blockIdx.x) * Warps + warp;
    const Row units = Row(tokens) * Geometry::KVHeads;
    if (unit >= units) return;

    const int kv_head = unit % Geometry::KVHeads;
    const int token   = unit / Geometry::KVHeads;
    int position      = 0;
    std::int64_t page = 0;
    if (!write_token_page(metadata, positions, token, lane, position, page)) return;
    const int page_off = position & kPageMask;
    page               = __shfl_sync(FullMask, page, 0);

    write_i4_vec<Geometry>(k, cache_k, scale_k, token, kv_head, page, page_off, lane);
    write_i4_vec<Geometry>(v, cache_v, scale_v, token, kv_head, page, page_off, lane);
}

template <typename Geometry, typename Metadata>
__launch_bounds__(256) __global__
    void write_i4_page_kernel(const __nv_bfloat16* __restrict__ k,
                              const __nv_bfloat16* __restrict__ v,
                              const std::int32_t* __restrict__ positions, Metadata metadata,
                              std::uint8_t* __restrict__ cache_k,
                              std::uint8_t* __restrict__ cache_v, __half* __restrict__ scale_k,
                              __half* __restrict__ scale_v, std::int32_t width) {
    constexpr int TokensPerTile = 8;
    constexpr unsigned FullMask = 0xffffffffu;
    const int tokens            = metadata.valid_tokens(width);
    if (tokens <= 0) return;
    const int warp              = static_cast<int>(threadIdx.x) >> 5;
    const int lane              = static_cast<int>(threadIdx.x) & 31;
    const int kv_head           = static_cast<int>(blockIdx.y);
    const int tile_delta        = static_cast<int>(blockIdx.x);
    const int base_position     = positions[0];
    const int tile_position     = (base_position / TokensPerTile + tile_delta) * TokensPerTile;
    const int logical_page      = tile_position >> kPageShift;
    const int token_begin       = max(0, tile_position - base_position);
    const int token_end         = min(tokens, tile_position + TokensPerTile - base_position);
    if (token_begin >= token_end) return;

    const int token = token_begin + warp;
    if (token >= token_end) return;

    const std::int64_t* block_table = metadata.block_table();
    std::int64_t record             = lane == 0 ? block_table[logical_page] : 0;
    record                          = __shfl_sync(FullMask, record, 0);

    const int position = base_position + token;
    const int page_off = position & kPageMask;

    write_i4_vec<Geometry>(k, cache_k, scale_k, token, kv_head, record, page_off, lane);
    write_i4_vec<Geometry>(v, cache_v, scale_v, token, kv_head, record, page_off, lane);
}

} // namespace ninfer::ops::detail::kv
