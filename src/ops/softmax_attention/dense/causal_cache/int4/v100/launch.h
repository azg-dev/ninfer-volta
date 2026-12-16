#pragma once

#include "core/arena.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"
#include "ninfer/ops/softmax_attention.h"
#include "ops/kv_cache/kernels/write.h"
#include "ops/softmax_attention/dense/causal_cache/internal.h"
#include "ops/softmax_attention/kernels/causal/partition.h"

#include <cstddef>

namespace ninfer::ops::detail {

enum class Int4KvFamily { Grouped, Tiled };

struct Int4KvCausalPlan {
    static constexpr int kTokenTile = 8;
    Int4KvFamily family;
    int query_heads;
    int width;
    int batch;
    int query_tile;
    ContextBucket bucket;
    CausalKvPartition partition;
};

Int4KvCausalPlan select_int4_kv_causal_plan(int heads, int width, int batch, ContextBucket bucket,
                                            int multiprocessor_count);

std::size_t int4_kv_workspace_bytes(int heads, int batch, int min_width, int max_width,
                                    ContextBucket bucket, int multiprocessor_count);

kv::PagedWriteInstance select_int4_kv_write(int heads, int width, int batch);

void int4_kv_append_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              const Tensor& positions, const Tensor& valid, const Tensor& rows,
                              float scale, PagedKVBatchLayerView cache, ContextBucket bucket,
                              MemoryArena& workspace, Tensor& out, CudaExecutionView execution);

void int4_kv_cached_attention(const Tensor& q, const Tensor& positions, float scale,
                              const ConstPagedKVLayerView& cache, ContextBucket bucket,
                              MemoryArena& workspace, Tensor& out, CudaExecutionView execution);

} // namespace ninfer::ops::detail
