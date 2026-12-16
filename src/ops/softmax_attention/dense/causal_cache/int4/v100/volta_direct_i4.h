#pragma once

#include "ops/softmax_attention/kernels/causal/operands.h"
#include "ops/softmax_attention/kernels/causal/partition.h"

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstddef>

namespace ninfer::ops::detail {

inline constexpr std::size_t volta_direct_i4_prepared_q_bytes(int query_heads, int width,
                                                              int batch) {
    return static_cast<std::size_t>(batch) * width * query_heads * kCausalHeadDim * sizeof(half);
}

void volta_direct_i4_attention(const CausalAttentionOperands& p, Int4KvReadView cache,
                               CausalKvPartition partition, CausalPartialView partial,
                               half* prepared_q, cudaStream_t stream);

} // namespace ninfer::ops::detail
