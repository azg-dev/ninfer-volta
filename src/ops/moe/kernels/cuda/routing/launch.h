#pragma once

#include "core/platform.h"
#include "ops/moe/kernels/cuda/launch.h"

#include <algorithm>
#include <cstddef>

namespace ninfer::ops::detail::moe_cuda::routing {

enum class RouterAlgorithm : std::uint8_t { Vector, TokenTile, Mma };

struct RouterPlan {
    RouterAlgorithm algorithm = RouterAlgorithm::Vector;
    bool programmatic         = false;
    bool count_assignments    = false;
    int mma_rows              = 16;
    bool network_topk         = false;
};

struct RouteStorage {
    float* scores    = nullptr;
    int* local_ranks = nullptr;
    int* tile_counts = nullptr;
#if NINFER_TARGET_V100
    void* cublas_scratch     = nullptr;
    std::size_t cublas_bytes = 0;
#endif
};

#if NINFER_TARGET_V100
inline constexpr int kV100RouterCublasMinTokens = 640;

inline constexpr int v100_router_cublas_max_slice(int experts) noexcept {
    return experts <= 256 ? 4096 : 2048;
}

inline constexpr std::size_t v100_router_cublas_bytes(int tokens, int experts) noexcept {
    auto align256           = [](std::size_t n) { return (n + 255u) & ~std::size_t{255u}; };
    const std::size_t m_pad = static_cast<std::size_t>(((experts + 1) + 7) & ~7);
    const std::size_t slice =
        static_cast<std::size_t>(std::min(tokens, v100_router_cublas_max_slice(experts)));
    const std::size_t n_pad = (slice + 7u) & ~std::size_t{7u};
    const std::size_t max_k = experts > 256 ? 2560u : 2048u;
    return align256(m_pad * max_k * 2u) + align256(n_pad * max_k * 2u) +
           align256(m_pad * n_pad * 4u) + align256(m_pad) + align256(m_pad) + align256(n_pad) +
           align256(n_pad);
}
#endif

void launch_route(const Tensor& x, const Weight& control, const ExpertRoutes& routes,
                  const Tensor& shared, const RouterPlan& plan, const RouteStorage& storage,
                  const MoeExecutionHints& hints, TokenValidity validity,
                  CudaExecutionView execution);

void launch_shared_gate(const Tensor& x, const Weight& control, const Tensor& shared,
                        TokenValidity validity, CudaExecutionView execution);

template <class Arena>
RouteStorage allocate_route(Arena& arena, const RouterPlan& plan, int tokens, int experts) {
    const int rows =
        plan.algorithm == RouterAlgorithm::TokenTile ? (experts + 1) * 4 : (experts + 4) / 4 * 4;
    auto scores = arena.alloc(DType::FP32, {rows, tokens});
    RouteStorage out{static_cast<float*>(scores.data)};
#if NINFER_TARGET_V100
    if (plan.algorithm == RouterAlgorithm::Mma && tokens >= kV100RouterCublasMinTokens &&
        (experts == 256 || experts == 512)) {
        const std::size_t bytes = v100_router_cublas_bytes(tokens, experts);
        out.cublas_scratch      = arena.alloc_bytes(bytes, 256).data;
        out.cublas_bytes        = bytes;
    }
#endif
    return out;
}

} // namespace ninfer::ops::detail::moe_cuda::routing
