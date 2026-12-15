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
    const std::size_t aligned_used = (workspace->used() + 255u) & ~std::size_t{255u};
    if (aligned_used >= workspace->capacity()) return false;
    const std::size_t avail = workspace->capacity() - aligned_used;
    const int max_s         = std::min(x.ne[1], w.n > 6144 ? 2048 : 4096);
    int chosen              = 0;
    for (const int cand : {4096, 2048, 1024, 512, 256, 128}) {
        const int s = std::min(max_s, cand);
        if (s < 128) continue;
        if (avail >= v100_bf16_cublas::staging_bytes(w.n, w.k, s)) {
            chosen = s;
            break;
        }
    }
    if (chosen == 0) return false;
    auto scope              = workspace->scope();
    const std::size_t bytes = v100_bf16_cublas::staging_bytes(w.n, w.k, chosen);
    auto buf                = workspace->alloc_bytes(bytes, 256);
    return v100_bf16_cublas::launch_v100_bf16_cublas_bf16(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(w.qdata),
        static_cast<__nv_bfloat16*>(out.data), w.n, x.ne[1], w.k, buf.data, bytes, chosen, stream);
}

} // namespace ninfer::ops::detail
