#pragma once

#include "core/arena.h"
#include "ops/linear/kernels/volta/prepared.h"
#include "ops/moe/kernels/cuda/block_scaled/clamped/launch.h"
#include "ops/moe/kernels/cuda/routing/launch.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <type_traits>

namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048 {

using Shape       = SwiGLUH2048I512E256K8;
namespace grouped = block_scaled::clamped;

inline constexpr int kDecode        = 1;
inline constexpr int kSingleBlock   = 64;
inline constexpr int kDecodeGrouped = 64;
inline constexpr int kSliceTokens   = 8192;

inline constexpr std::array kAllocationBoundaries{kDecode + 1, kDecodeGrouped, kDecodeGrouped + 1,
                                                  128,         256,            512,
                                                  513,         640,            1024,
                                                  1025};

inline int job_columns(int tokens) {
    return tokens <= kDecodeGrouped ? 8 : (tokens <= 512 ? 32 : 64);
}

struct Storage {
    grouped::Storage experts;
    float* activation_fp32         = nullptr;
    std::uint16_t* x_fp16          = nullptr;
    float* x_scale                 = nullptr;
    std::uint8_t* x_fallback       = nullptr;
    double* product_fp64           = nullptr;
    std::uint16_t* product_fp16    = nullptr;
    float* product_scale           = nullptr;
    unsigned* product_any_fb       = nullptr;
    int* small_job_experts         = nullptr;
    int* small_job_columns         = nullptr;
    int* small_jobs                = nullptr;
    Tensor shared_product;
    Tensor shared_output;
    VoltaLinearScratch shared_gate_scratch;
    VoltaLinearScratch shared_down_scratch;
};

template <class Arena>
Storage allocate(Arena& arena, const SwiGLUProfile&, const SwiGLUProfile* shared, int tokens,
                 ExpertSubsetKind subset) {
    Storage s{};
    constexpr int H = Shape::hidden, I = Shape::intermediate, E = Shape::experts, K = Shape::top_k;
    const int assignments = K * tokens;

    if (shared) {
        s.shared_product = arena.alloc(DType::BF16, {I, tokens}, 256);
        s.shared_output  = arena.alloc(DType::BF16, {H, tokens}, 256);
        // Shared gate_up and down execute sequentially (including on the shared side stream)
        // and share one disjoint Volta scratch span (saves ~38 MiB at T=4096).
        const std::size_t shared_bytes = std::max(volta_linear_capacity(2 * I, H, tokens),
                                                  volta_linear_capacity(H, I, tokens));
        const MemorySpan shared_span   = arena.alloc_bytes(shared_bytes, 256);
        if constexpr (std::is_same_v<Arena, MemoryArena>) {
            MemoryArena gate_arena(shared_span);
            s.shared_gate_scratch = allocate_volta_linear(gate_arena, 2 * I, H, tokens);
            MemoryArena down_arena(shared_span);
            s.shared_down_scratch = allocate_volta_linear(down_arena, H, I, tokens);
        }
    }

    if (subset == ExpertSubsetKind::None) return s;

    if (tokens == kDecode) {
        s.activation_fp32 =
            static_cast<float*>(arena.alloc(DType::FP32, {I, assignments}, 256).data);
        return s;
    }

    const auto ints = [&](int count) {
        return static_cast<int*>(arena.alloc(DType::I32, {count}, 256).data);
    };
    const int cols = job_columns(tokens);
    const int jobs = assignments / cols + std::min(E, assignments);
    auto& e        = s.experts;
    e.groups       = {ints(E),
                      ints(E + 1),
                      tokens > kSingleBlock ? ints(E) : nullptr,
                      ints(jobs),
                      ints(jobs),
                      ints(1),
                      ints(assignments),
                      nullptr,
                      nullptr};
    e.routed_sum   = static_cast<float*>(arena.alloc(DType::FP32, {H, tokens}, 256).data);

    s.x_fp16     = static_cast<std::uint16_t*>(arena.alloc(DType::FP16, {H, tokens}, 256).data);
    s.x_scale    = static_cast<float*>(arena.alloc(DType::FP32, {tokens}, 256).data);
    s.x_fallback = static_cast<std::uint8_t*>(arena.alloc_bytes(std::size_t(tokens), 256).data);

    if (tokens <= kDecodeGrouped) {
        s.product_fp64 = static_cast<double*>(
            arena.alloc_bytes(std::size_t(I) * assignments * sizeof(double), 256).data);
    }
    s.product_fp16 =
        static_cast<std::uint16_t*>(arena.alloc(DType::FP16, {I, assignments}, 256).data);
    s.product_scale = static_cast<float*>(arena.alloc(DType::FP32, {assignments}, 256).data);
    if (tokens > kDecodeGrouped) {
        s.product_any_fb = reinterpret_cast<unsigned*>(ints(1));
    }
    if (tokens > 512) {
        s.small_job_experts = ints(E);
        s.small_job_columns = ints(E);
        s.small_jobs        = ints(1);
    }
    return s;
}

void launch(const Tensor& x, const SwiGLUProfile& profile, const CudaSwiGLUExperts& experts,
            const ExpertRoutes& routes, ExpertSubset subset, const ScaledSwiGLUTerm* shared,
            MoeEpilogue mode, Tensor& destination, const Storage& storage, TokenValidity validity,
            CudaExecutionView execution, bool programmatic = false, bool shared_prepared = false);

bool launch_decode_control_shared(const Tensor& x, const MoeWeights& weights,
                                  const ExpertRoutes& routes, ExpertSubset subset,
                                  const Tensor& coefficient, const routing::RouteStorage& router,
                                  const Storage& storage, TokenValidity validity,
                                  CudaExecutionView execution);

} // namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048
