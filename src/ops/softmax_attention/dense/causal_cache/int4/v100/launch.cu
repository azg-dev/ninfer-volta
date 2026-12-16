#include "ops/softmax_attention/dense/causal_cache/int4/v100/launch.h"

#include "core/platform.h"
#include "ops/softmax_attention/dense/causal_cache/int4/v100/volta_direct_i4.h"
#include "ops/softmax_attention/dense/causal_cache/volta/flash.h"
#include "ops/softmax_attention/kernels/causal/operands.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

void execute_volta_direct_i4(const CausalAttentionOperands& p, Int4KvReadView cache,
                             const Int4KvCausalPlan& plan, MemoryArena& workspace,
                             cudaStream_t stream) {
    auto scope         = workspace.scope();
    const auto partial = allocate_causal_partials(workspace, plan.query_heads, plan.width,
                                                  plan.partition.capacity, plan.batch);
    auto* prepared_q   = static_cast<half*>(
        workspace
            .alloc_bytes(volta_direct_i4_prepared_q_bytes(plan.query_heads, plan.width, plan.batch),
                         256)
            .data);
    volta_direct_i4_attention(p, cache, plan.partition, partial.view(), prepared_q, stream);
}

} // namespace

Int4KvCausalPlan select_int4_kv_causal_plan(int heads, int width, int batch, ContextBucket bucket,
                                            int multiprocessor_count) {
    if (multiprocessor_count <= 0 || (heads != 24 && heads != 16) || width < 1 || batch < 1 ||
        (batch > 1 && width > 16))
        throw std::invalid_argument("INT4 attention: invalid plan inputs");
    ContextBucketRange{bucket}.validate(ContextBucket::K256, "causal_softmax_attention");
    constexpr int grouped_limit = Int4KvCausalPlan::kTokenTile;
    const auto family = width <= grouped_limit ? Int4KvFamily::Grouped : Int4KvFamily::Tiled;
    if (family == Int4KvFamily::Tiled)
        return {family, heads, width, batch, width, bucket, {}};
    const int kv_heads     = heads == 24 ? 4 : 2;
    const int tiles_per_row = kv_heads;
    const std::int64_t sms = multiprocessor_count;
    // W=1 uses 1-warp CTAs (4.8 KB SMEM): 8*sms at >=32K saturates HBM2 (~690 GB/s, 2.6x vs INT8),
    // while 4*sms keeps short-context merge overhead minimal.
    // W=2..8 uses cooperative staged CTAs (up to 6 warps/CTA, 2 CTAs/SM): 2*sms matches occupancy.
    const auto budget = (width == 1)
                            ? ((bucket >= ContextBucket::K32) ? (8 * sms) : (4 * sms))
                            : (2 * sms);
    CausalKvPartition partition{1, causal_partition_target(budget, batch * tiles_per_row)};
    partition.single_target = causal_partition_target(budget, tiles_per_row);
    partition.key_shift     = 5; // 32-key tiles minimum
    partition.capacity      = partition.active(int(context_bucket_tokens(bucket)));
    return {family, heads, width, batch, width, bucket, partition};
}

std::size_t int4_kv_workspace_bytes(int heads, int batch, int min_width, int max_width,
                                    ContextBucket bucket, int multiprocessor_count) {
    std::size_t maximum = 0;
    for (int width = min_width; width <= std::min(max_width, Int4KvCausalPlan::kTokenTile);
         ++width) {
        const auto plan =
            select_int4_kv_causal_plan(heads, width, batch, bucket, multiprocessor_count);
        WorkspaceLayoutBuilder layout;
        (void)allocate_causal_partials(layout, heads, width, plan.partition.capacity, batch);
        (void)layout.alloc_bytes(volta_direct_i4_prepared_q_bytes(heads, width, batch), 256);
        maximum = std::max(maximum, layout.peak_bytes(1));
    }
    if (max_width > Int4KvCausalPlan::kTokenTile) {
        maximum = std::max(maximum,
                           volta_flash_workspace_bytes(heads, max_width,
                                                       int(context_bucket_tokens(bucket)),
                                                       multiprocessor_count));
    }
    return maximum;
}

kv::PagedWriteInstance select_int4_kv_write(int heads, int width, int batch) {
    using Instance = kv::PagedWriteInstance;
    if (batch > 1) return Instance::BatchRows256;
    return width >= 128 && heads == 2 ? Instance::Page8x256 : Instance::WarpRows256;
}

void int4_kv_append_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              const Tensor& positions, const Tensor& valid, const Tensor& rows,
                              float scale, PagedKVBatchLayerView cache, ContextBucket bucket,
                              MemoryArena& workspace, Tensor& out, CudaExecutionView execution) {
    const cudaStream_t stream = execution.stream();
    const auto plan           = select_int4_kv_causal_plan(q.ne[1], q.ne[2], q.ne[3], bucket,
                                                           execution.multiprocessor_count());
    kv::launch_paged_write(select_int4_kv_write(k.ne[1], k.ne[2], k.ne[3]), k, v, positions, valid,
                           rows, cache, stream);
    if (plan.family == Int4KvFamily::Tiled) {
        for (int b = 0; b < q.ne[3]; ++b) {
            const Tensor qb   = q.slice(3, b, 1);
            const Tensor posb = positions.slice(1, b, 1);
            Tensor outb       = out.slice(3, b, 1);
            const Tensor vb   = valid.data ? valid.slice(0, b, 1) : Tensor{};
            const Tensor rb   = rows.data ? rows.slice(0, b, 1) : Tensor{};
            const auto pb =
                make_causal_operands(qb, posb, outb, scale, int(context_bucket_tokens(bucket)));
            const auto viewb = make_quantized_causal_cache_view<Int4KvCacheView<false>>(
                cache, vb.data ? &vb : nullptr, rb.data ? &rb : nullptr);
            volta_flash_i4_attention(pb, viewb, workspace, execution.multiprocessor_count(), stream);
        }
    } else {
        const auto p =
            make_causal_operands(q, positions, out, scale, int(context_bucket_tokens(bucket)));
        const auto view =
            make_quantized_causal_cache_view<Int4KvCacheView<false>>(cache, &valid, &rows);
        execute_volta_direct_i4(p, view, plan, workspace, stream);
    }
}

void int4_kv_cached_attention(const Tensor& q, const Tensor& positions, float scale,
                              const ConstPagedKVLayerView& cache, ContextBucket bucket,
                              MemoryArena& workspace, Tensor& out, CudaExecutionView execution) {
    const cudaStream_t stream = execution.stream();
    const auto plan =
        select_int4_kv_causal_plan(q.ne[1], q.ne[2], 1, bucket, execution.multiprocessor_count());
    const auto p =
        make_causal_operands(q, positions, out, scale, int(context_bucket_tokens(bucket)));
    const auto view = make_quantized_causal_cache_view<Int4KvCacheView<false>>(
        single_row_paged_kv_batch_view(cache));
    if (plan.family == Int4KvFamily::Tiled)
        volta_flash_i4_attention(p, view, workspace, execution.multiprocessor_count(), stream);
    else
        execute_volta_direct_i4(p, view, plan, workspace, stream);
}

} // namespace ninfer::ops::detail
