#include "ops/softmax_attention/qsa/indexer/plan.h"

#include <algorithm>

namespace ninfer::ops::detail::qsa {
namespace {
constexpr int kPrefillScoreBudget = 32 * 1024 * 1024;
constexpr int kGraphScoreBudget   = 32 * 1024 * 1024;
constexpr int kGraphPatchMaxSlots = 256;

int graph_score_slots(int columns) {
    return std::max(1, std::min(kGraphPatchMaxSlots, kGraphScoreBudget / int(columns * sizeof(float))));
}
} // namespace

int indexer_workspace_breakpoint(int batch, ContextBucket bucket) {
    return graph_score_slots(context_bucket_tokens(bucket) / 4) / batch;
}

IndexerPlan select_indexer_plan(int tokens, int batch, ContextBucket bucket) {
    const auto slots      = std::int64_t(tokens) * batch;
    const int columns     = context_bucket_tokens(bucket) / 4;
    const int parts       = columns <= kIndexerSelected ? 0 : std::max(1, columns / kIndexerPartition);
    const int patch_nodes = slots <= kGraphPatchMaxSlots ? 3 : 0;
    if (!parts) return {tokens, 0, columns, 0, batch, false, patch_nodes};

    const int capacity = patch_nodes
                             ? int(slots)
                             : std::min(4096, kPrefillScoreBudget / int(columns * sizeof(float)));
    const int rows     = std::min(batch, capacity);
    const int width    = std::min(tokens, capacity / rows);
    const bool on_chip = patch_nodes && slots > graph_score_slots(columns);
    return {width, rows * width, columns, parts, rows, on_chip, patch_nodes};
}

IndexerWindowPlan select_indexer_window(IndexerPlan plan, int width, int batch, int sms, bool,
                                        int max_query_span) {
    const auto slots = std::int64_t(width) * batch;
    if (!plan.partitions) return {0, 0, indexer_workers(2, sms, slots)};
    const int span = std::min(width, max_query_span);
    if (plan.window_queries <= 4 && plan.columns > kIndexerPartition && span <= 2) {
        const auto tiles = slots * (plan.columns / kIndexerKeyTile);
        return {1, indexer_workers(4, sms, tiles), int(slots * plan.partitions), 2,
                IndexerScore::Simt16};
    }
    if (plan.partition_scores_on_chip) {
        constexpr int tile = 4;
        return {tile, ((width + tile - 1) / tile) * batch * plan.partitions, int(slots), 2};
    }
    const int tile   = span <= 4 ? 4 : span <= 8 ? 8 : span <= 16 ? 16 : span <= 32 ? 32 : 64;
    const int groups = ((width + tile - 1) / tile) * batch;
    const int ktiles = plan.columns / kIndexerStageKeys<kIndexHeadDim>;
    const auto tiles = std::int64_t(groups) * ktiles;
    int stripes;
    if (tile >= 64) {
        // 1 CTA/SM (512 threads = 16 warps/SM): pick the fewest stripes (<= 2 waves) that fill
        // whole SM waves to avoid both wave-quantization tails and redundant Q-tile re-staging.
        const int max_stripes = std::max(1, std::min(ktiles, (2 * sms + groups - 1) / groups));
        stripes               = 1;
        double best_eff       = -1.0;
        for (int s = 1; s <= max_stripes; ++s) {
            const int ctas  = s * groups;
            const int waves = (ctas + sms - 1) / sms;
            const double eff = double(ctas) / double(waves * sms);
            if (eff > best_eff + 1e-6) {
                best_eff = eff;
                stripes  = s;
            }
        }
    } else {
        const int workers = indexer_workers(4, sms, tiles);
        stripes           = (workers + groups - 1) / groups;
    }
    return {tile, stripes * groups, int(slots * plan.partitions), 2};
}

} // namespace ninfer::ops::detail::qsa
