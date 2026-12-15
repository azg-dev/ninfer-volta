#include "core/arena.h"
#include "ops/linear/kernels/bf16/bf16_a16_volta_hmma.cuh"
#include "ops/linear/kernels/bf16/v100/bf16_cublas.cuh"
#include "ops/linear/projection/bf16/bf16_dispatch.h"
#include "ops/linear/projection/bf16/bf16_shapes.h"
#include "ops/linear/projection/bf16/shapes/contiguous_routes.cuh"
#include "ops/linear/projection/bf16/v100/inkling2_schedules.cuh"

namespace ninfer::ops::detail {
namespace {
void launch_v100_bf16_hmma(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    launch_bf16_volta_hmma(bf16_a16_operands(x, w),
                           LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), w.n},
                           LinearIdentityEpilogue{}, stream);
}

template <int K, bool SmallN = false>
Bf16Launch select_v100_bf16(std::int32_t tokens) {
    if (tokens == 1) return launch_bf16_gemv<typename v100_bf16::Schedules<K, SmallN>::Gemv>;
    return launch_v100_bf16_hmma;
}
} // namespace

Bf16Launch select_bf16_n32_k2304(std::int32_t tokens) { return select_v100_bf16<2304, true>(tokens); }
Bf16Launch select_bf16_n1024_k2304(std::int32_t tokens) { return select_v100_bf16<2304>(tokens); }
Bf16Launch select_bf16_n768_k2304(std::int32_t tokens) { return select_v100_bf16<2304>(tokens); }
Bf16Launch select_bf16_n8576_k2304(std::int32_t tokens) { return select_v100_bf16<2304>(tokens); }
Bf16Launch select_bf16_n6528_k2304(std::int32_t tokens) { return select_v100_bf16<2304>(tokens); }
Bf16Launch select_bf16_n5120_k2304(std::int32_t tokens) { return select_v100_bf16<2304>(tokens); }
Bf16Launch select_bf16_n2048_k2304(std::int32_t tokens) { return select_v100_bf16<2304>(tokens); }
Bf16Launch select_bf16_n18432_k2304(std::int32_t tokens) { return select_v100_bf16<2304>(tokens); }
Bf16Launch select_bf16_n2304_k3072(std::int32_t tokens) { return select_v100_bf16<3072>(tokens); }
Bf16Launch select_bf16_n200064_k2304(std::int32_t tokens) { return select_v100_bf16<2304>(tokens); }
Bf16Launch select_bf16_n2304_k9216(std::int32_t tokens) { return select_v100_bf16<9216>(tokens); }
Bf16Launch select_bf16_n3072_k1024(std::int32_t tokens) { return select_v100_bf16<1024>(tokens); }
Bf16Launch select_bf16_n1024_k1024(std::int32_t tokens) { return select_v100_bf16<1024>(tokens); }
Bf16Launch select_bf16_n4096_k1024(std::int32_t tokens) { return select_v100_bf16<1024>(tokens); }
Bf16Launch select_bf16_n1024_k4096(std::int32_t tokens) { return select_v100_bf16<4096>(tokens); }
Bf16Launch select_bf16_n1024_k1200(std::int32_t tokens) { return select_v100_bf16<1200>(tokens); }
Bf16Launch select_bf16_n4096_k4096(std::int32_t tokens) { return select_v100_bf16<4096>(tokens); }
Bf16Launch select_bf16_n2304_k4096(std::int32_t tokens) { return select_v100_bf16<4096>(tokens); }
Bf16Launch select_bf16_n10240_k2048(std::int32_t tokens) { return select_v100_bf16<2048>(tokens); }

bool try_launch_v100_bf16_cublas(const Tensor& x, const Weight& w, Tensor& out,
                                 MemoryArena* workspace, cudaStream_t stream) {
    if (!workspace || w.k < 512 || (w.k & 7) != 0 || w.n < 256 || (w.n & 7) != 0 || x.ne[1] < 128)
        return false;
    // Validate BF16 weight qtype, layout, non-nullness, and 16-byte alignment identically to native launchers.
    const auto operands = bf16_a16_operands(x, w);
    const auto aligned16 = [](const void* p) {
        return p != nullptr && (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
    };
    if (w.qtype != QType::BF16 || w.layout != QuantLayout::Contiguous ||
        !aligned16(operands.x) || !aligned16(operands.weight)) {
        throw std::invalid_argument("BF16 linear requires contiguous, non-null, 16-byte-aligned operands");
    }
    const auto base_addr = reinterpret_cast<std::uintptr_t>(workspace->storage().data);
    if (base_addr == 0u || workspace->used() >= workspace->capacity()) return false;
    const auto cur_addr     = base_addr + workspace->used();
    const auto aligned_addr = (cur_addr + 255u) & ~std::uintptr_t{255u};
    const std::size_t pad   = static_cast<std::size_t>(aligned_addr - cur_addr);
    if (pad >= workspace->capacity() - workspace->used()) return false;
    const std::size_t avail = (workspace->capacity() - workspace->used()) - pad;
    const int max_s         = std::min(operands.tokens, operands.rows > 6144 ? 2048 : 4096);
    int chosen              = 0;
    for (const int cand : {4096, 2048, 1024, 512, 256, 128}) {
        const int s = std::min(max_s, cand);
        if (s < 128) continue;
        if (avail >= v100_bf16_cublas::staging_bytes(operands.rows, operands.k, s)) {
            chosen = s;
            break;
        }
    }
    if (chosen == 0 || !volta_cublas_prepare(stream)) return false;
    auto scope              = workspace->scope();
    const std::size_t bytes = v100_bf16_cublas::staging_bytes(operands.rows, operands.k, chosen);
    auto buf                = workspace->alloc_bytes(bytes, 256);
    return v100_bf16_cublas::launch_v100_bf16_cublas_bf16(
        operands.x, operands.weight, static_cast<__nv_bfloat16*>(out.data), operands.rows,
        operands.tokens, operands.k, buf.data, bytes, chosen, stream);
}

} // namespace ninfer::ops::detail
