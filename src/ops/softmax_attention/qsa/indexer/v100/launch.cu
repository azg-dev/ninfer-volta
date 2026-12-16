#include "ops/softmax_attention/qsa/indexer/plan.h"
#include "ops/common/host/launch.h"
#include "ops/common/host/operands.h"
#include "ops/softmax_attention/qsa/indexer/v100/score_hmma.cuh"
#include "ops/softmax_attention/qsa/indexer/score_simt.cuh"
#include "ops/softmax_attention/qsa/indexer/finish.cuh"

#include <algorithm>

namespace ninfer::ops::detail::qsa {
namespace {

template <bool Vector, class Arguments>
__global__ __launch_bounds__(256, 1) void indexer_mma_partition_v100(const __grid_constant__ Arguments a,
                                                                     int first_part) {
    constexpr int Tile = 4;
    extern __shared__ __align__(16) half pipe[];
    constexpr std::size_t kPipeElems = kIndexerV100HmmaSmemBytes<Tile> / sizeof(half);
    auto* scores                     = reinterpret_cast<float*>(pipe + kPipeElems);
    const int task    = blockIdx.x;
    const int per_row = (a.width + Tile - 1) / Tile;
    const int groups = per_row * a.batch, group = task % groups;
    const int start = group % per_row * Tile, b = group / per_row;
    const int part = first_part + task / groups, first = part * kIndexerPartition;
    indexer_score_tile_v100_hmma<Tile, Vector, 256>(
        a, b, start, first, first + kIndexerPartition, kIndexerStageKeys<kIndexHeadDim>, pipe,
        [&](int slot, int g, float value) {
            scores[(slot - (b * a.width + start)) * kIndexerPartition + g - first] = value;
        });
    __syncthreads();
    static_assert(sizeof(Top512Storage<8, 8>) <= kIndexerV100HmmaSmemBytes<Tile>);
    auto& radix = *reinterpret_cast<Top512Storage<8, 8>*>(pipe);
    for (int t = start; t < min(start + Tile, a.width); ++t) {
        const int slot = b * a.width + t, visible = a.visible(slot);
        const int count = min(kIndexerPartition, visible - first);
        if (visible <= kIndexerSelected || count <= 0) continue;
        std::uint64_t keys[kIndexerPartition / 256];
        auto* row = scores + (t - start) * kIndexerPartition;
        indexer_load_score_keys<kIndexerPartition>(keys, row, first, count);
        indexer_store_partition<kIndexerPartition>(a, slot, part, visible, keys, radix);
        __syncthreads();
    }
}

template <int Bytes, auto Kernel>
int prepare_shared_for_context() {
    static_assert(Bytes >= 0 && Bytes <= 99 * 1024);
    if constexpr (Bytes > 0) {
        cudaFuncAttributes attr{};
        CUDA_CHECK(cudaFuncGetAttributes(&attr, Kernel));
        if (attr.maxDynamicSharedSizeBytes < Bytes) {
            CUDA_CHECK(
                cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Bytes));
        }
    }
    return Bytes;
}

template <int Tile, bool Vector, class Arguments>
void launch_score(Arguments a, IndexerWindowPlan plan, cudaStream_t stream) {
    constexpr int threads = Tile >= 64 ? 512 : Tile >= 16 ? 256 : 128;
    constexpr auto kernel = indexer_score_v100_hmma_kernel<Tile, Vector, Arguments>;
    constexpr int bytes   = static_cast<int>(kIndexerV100HmmaSmemBytes<Tile>);
    const int shared      = prepare_shared_for_context<bytes, kernel>();
    kernel<<<plan.score_workers, threads, shared, stream>>>(a);
}

template <int Partition = kIndexerPartition, class Arguments>
void launch_merge(Arguments a, cudaStream_t stream) {
    const int slots = a.width * a.batch;
    if (a.partitions <= 4)
        indexer_finish_kernel<Partition, 8, 8, 4><<<slots, 256, 0, stream>>>(a);
    else if (a.partitions <= 8)
        indexer_merge_large<8, Partition><<<slots, 1024, 0, stream>>>(a);
    else if (a.partitions <= 16)
        indexer_merge_large<16, Partition><<<slots, 1024, 0, stream>>>(a);
    else if (a.partitions <= 32)
        indexer_merge_large<32, Partition><<<slots, 1024, 0, stream>>>(a);
    else
        indexer_merge_large<64, Partition><<<slots, 1024, 0, stream>>>(a);
}

template <bool Vector, class Arguments>
void launch_scoring_window(Arguments a, IndexerPlan plan, IndexerWindowPlan window,
                           cudaStream_t stream) {
    if (plan.partition_scores_on_chip) {
        constexpr auto kernel = indexer_mma_partition_v100<Vector, Arguments>;
        constexpr int bytes   = 4 * kIndexerPartition * sizeof(float) +
                                static_cast<int>(kIndexerV100HmmaSmemBytes<4>);
        const int shared = prepare_shared_for_context<bytes, kernel>();
        const int splits  = plan.patch_nodes ? 2 : 1;
        const int per_row = (a.width + 3) / 4;
        const int groups  = per_row * a.batch;
        for (int split = 0; split < splits; ++split) {
            const int lo      = split * a.partitions / splits;
            const int hi      = (split + 1) * a.partitions / splits;
            const int workers = (hi - lo) * groups;
            if (workers > 0)
                kernel<<<workers, 256, shared, stream>>>(a, lo);
            else
                indexer_idle_kernel<<<1, 1, 0, stream>>>();
        }
        launch_merge(a, stream);
        return;
    }
    if (window.score == IndexerScore::Simt16) {
        indexer_score_simt_pipeline_kernel<Vector>
            <<<window.score_workers, kIndexerSimtThreads, 0, stream>>>(a);
    } else {
        switch (window.query_tile) {
        case 4:
            launch_score<4, Vector>(a, window, stream);
            break;
        case 8:
            launch_score<8, Vector>(a, window, stream);
            break;
        case 16:
            launch_score<16, Vector>(a, window, stream);
            break;
        case 32:
            launch_score<32, Vector>(a, window, stream);
            break;
        default:
            launch_score<64, Vector>(a, window, stream);
            break;
        }
    }
    if (a.partitions == 1) {
        if (plan.window_queries <= 4)
            launch_indexer_single_select<8, 8, true>(a, window.select_workers, stream,
                                                     plan.patch_nodes != 0);
        else
            launch_indexer_single_select<8, 8>(a, window.select_workers, stream,
                                               plan.patch_nodes != 0);
    } else {
        indexer_partition_select<kIndexerPartition, 8, 8>
            <<<window.select_workers, 256, 0, stream>>>(a);
        launch_merge(a, stream);
    }
}
} // namespace

template <class Arguments>
void launch_indexer_windows(Arguments input, IndexerPlan plan, std::size_t,
                            std::size_t key_alignment, CudaExecutionView execution,
                            std::span<const std::int32_t> offsets) {
    const auto stream = execution.stream();
    const int sms     = execution.multiprocessor_count();
    if constexpr (Arguments::ragged) plan.patch_nodes = 0;
    if (!plan.partitions) {
        const int workers = indexer_workers(2, sms, std::int64_t(input.tokens) * input.batch);
        if constexpr (Arguments::ragged)
            launch_indexer_select_all(input, workers, stream);
        else
            launch_indexer_select_all(input, workers, stream, plan.patch_nodes);
        return;
    }
    int longest = input.width;
    if constexpr (Arguments::ragged) {
        longest = 1;
        for (std::size_t i = 1; i < offsets.size(); ++i)
            longest = std::max(longest, offsets[i] - offsets[i - 1]);
    }
    const bool vector = common::operand::aligned(input.keys, 16) && input.key_row_stride % 8 == 0 &&
                        key_alignment % 16 == 0;
    for (std::int64_t first = 0; first < input.batch; first += plan.window_batch) {
        auto rows         = input;
        rows.batch        = std::min(plan.window_batch, input.batch - int(first));
        const auto column = first * input.tokens;
        rows.query += column * kIndexHeads * kIndexHeadDim;
        rows.positions += column;
        rows.ids += column * kIndexerSelected;
        rows.counts += column;
        rows.valid += first;
        rows.table_rows += first;
        for_each_indexer_window(rows, plan, [&](Arguments a) {
            const auto window = select_indexer_window(plan, a.width, a.batch, sms, false, longest);
            const auto launch = [&](auto args) {
                if (vector)
                    launch_scoring_window<true>(args, plan, window, stream);
                else
                    launch_scoring_window<false>(args, plan, window, stream);
            };
            if constexpr (Arguments::ragged) {
                if (const auto row = single_segment_indexer_window(a, offsets)) {
                    launch(*row);
                    return;
                }
            }
            launch(a);
        });
    }
}

template void launch_indexer_windows(IndexerArguments, IndexerPlan, std::size_t, std::size_t,
                                     CudaExecutionView, std::span<const std::int32_t>);
template void launch_indexer_windows(RaggedIndexerArguments, IndexerPlan, std::size_t, std::size_t,
                                     CudaExecutionView, std::span<const std::int32_t>);

} // namespace ninfer::ops::detail::qsa
