#include "ops/linear_attention/gated_delta_net/recurrence/plan.h"

#include <climits>

namespace ninfer::ops::detail::gated_delta_net {
bool uses_register_direct(int /*qk_heads*/, int /*value_heads*/) { return false; }

int first_chunked_tokens(int /*qk_heads*/, int /*value_heads*/) { return 16; }

int first_solo_chunk_tokens(int qk_heads, int value_heads, int /*batch*/) {
    return first_chunked_tokens(qk_heads, value_heads);
}

int max_packed_window_chunks(int /*qk_heads*/, int /*value_heads*/) { return 64; }

int select_ragged_value_tile(int /*qk_heads*/, int /*value_heads*/, int /*tokens*/,
                             int /*segments*/, int /*total_chunks*/, int /*multiprocessor_count*/) {
    // Volta uses the dedicated HMMA.884 Tensor Core recurrence kernel at DV=32.
    return 32;
}

} // namespace ninfer::ops::detail::gated_delta_net
