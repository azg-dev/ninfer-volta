#include "ops/common/host/launch.h"
#include "core/platform.h"
#if NINFER_TARGET_V100
#    include "ops/common/cuda/volta_contraction.cuh"
#endif
#include "ops/linear_attention/gated_delta_net/recurrence/chunked/launch.h"
#include "ops/common/numeric/convert.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/memory.cuh"

#include <atomic>
#include <climits>

#include "core/platform.h"
#include "ops/linear_attention/gated_delta_net/recurrence/chunked/chunk_recurrence.cuh"
#include "ops/linear_attention/gated_delta_net/recurrence/plan.h"

namespace ninfer::ops::detail::gated_delta_net::chunked {
namespace {
#if NINFER_TARGET_V100
namespace contraction = common::volta::unrolled;
#else
namespace contraction = common;
#endif

#if NINFER_TARGET_SPARK || NINFER_TARGET_V100
namespace staged {
template <int DV>
#if NINFER_TARGET_V100
// One warp per value tile reuses the prediction/history operands on Volta.
inline constexpr int kThreads = DV >= 64 ? 256 : 128;
#else
inline constexpr int kThreads = DV >= 32 ? 256 : 128;
#endif

template <int Width>
__device__ __forceinline__ int value_index(int row, int col) {
    if constexpr (Width == 8) return row * Width + col;
    if constexpr (Width == 16) return row * Width + (col ^ (((row >> 1) & 1) * 8));
    return row * Width + (col ^ ((row & 3) * 8));
}

__device__ __forceinline__ void load_vector_tf32_a(const __nv_bfloat16* p, int k, int lane,
                                                   unsigned (&a)[4]) {
    unsigned low, high;
    common::ldmatrix_x2(low, high,
                        common::smem_addr(p + vector_index((lane & 7) + ((lane >> 3) & 1) * 8, k)));
    common::unpack_bf16x2_to_fp32_bits(low, a[0], a[2]);
    common::unpack_bf16x2_to_fp32_bits(high, a[1], a[3]);
}

// Q/K retain their native BF16 coordinates. TF32 A expands adjacent pairs;
// its FP32 B loads follow the corresponding even/odd inner-coordinate order.
__device__ __forceinline__ void load_vector_bf16_a(const __nv_bfloat16* p, int k, int lane,
                                                   unsigned (&a)[4]) {
    common::ldmatrix_x4(a[0], a[1], a[2], a[3],
                        common::smem_addr(p + vector_index((lane & 7) + ((lane >> 3) & 1) * 8,
                                                           k + (lane >> 4) * 8)));
}

__device__ __forceinline__ void load_transposed_bf16_a(const __nv_bfloat16* p, int key, int lane,
                                                       unsigned (&a)[4]) {
    common::ldmatrix_x4_t(a[0], a[1], a[2], a[3],
                          common::smem_addr(p + vector_index((lane & 7) + (lane >> 4) * 8,
                                                             key + ((lane >> 3) & 1) * 8)));
}

template <int DV>
__device__ __forceinline__ void load_bf16_b(const float* p, int k, int n, int lane, unsigned& b0,
                                            unsigned& b1) {
    const int t = lane & 3, col = n * 8 + lane / 4;
    b0 = common::pack_bf16x2(p[value_index<DV>(k + 2 * t, col)],
                             p[value_index<DV>(k + 2 * t + 1, col)]);
    b1 = common::pack_bf16x2(p[value_index<DV>(k + 2 * t + 8, col)],
                             p[value_index<DV>(k + 2 * t + 9, col)]);
}

template <int DV>
struct RecurrenceShared {
    struct alignas(256) Stage {
        QkChunk qk;
        ControlChunk control;
        __nv_bfloat16 value[kChunkSize * DV];
    } stage[2];

    float snapshot[kStateDim * DV];
    float delta[kChunkSize * DV];
};

struct SegmentPackets {
    const QkChunk* qk;
    const ControlChunk* control;
};

template <int DV, bool Packed>
__device__ __forceinline__ void
load_stage(typename RecurrenceShared<DV>::Stage& stage, const RecurrenceOperands& args,
           const QkChunk* qk_workspace, const ControlChunk* control_workspace, int head,
           int value_start, int chunk, int tid, SegmentPackets packets) {
    const int qh       = head / (args.value_heads / args.qk_heads);
    const int chunks   = chunk_count(args.tokens);
    const auto* qk_src = reinterpret_cast<const uint4*>(
        Packed ? packets.qk + chunk
               : qk_workspace + static_cast<std::int64_t>(qh) * chunks + chunk);
    auto* qk_dst = reinterpret_cast<uint4*>(&stage.qk);
#    pragma unroll
    for (int i = tid; i < sizeof(QkChunk) / 16; i += kThreads<DV>)
        common::cp_async<16, Cache::cg>(qk_dst + i, qk_src + i);
    const auto* ctrl_src = reinterpret_cast<const uint4*>(
        Packed ? packets.control + chunk
               : control_workspace + static_cast<std::int64_t>(head) * chunks + chunk);
    auto* ctrl_dst = reinterpret_cast<uint4*>(&stage.control);
#    pragma unroll
    for (int i = tid; i < sizeof(ControlChunk) / 16; i += kThreads<DV>)
        common::cp_async<16, Cache::cg>(ctrl_dst + i, ctrl_src + i);
    constexpr int vectors = kChunkSize * DV / 8;
#    pragma unroll
    for (int i = tid; i < vectors; i += kThreads<DV>) {
        const int row = i / (DV / 8), col = i % (DV / 8) * 8;
        const int token       = chunk * kChunkSize + row;
        const int valid_token = token < args.tokens ? token : 0;
        const auto off =
            (static_cast<std::int64_t>(valid_token) * args.value_heads + head) * kStateDim +
            value_start + col;
        common::cp_async_zfill<16, Cache::cg>(stage.value + row * DV + col, args.v + off,
                                              token < args.tokens ? 16 : 0);
    }
    common::cp_commit();
}

template <int DV>
__device__ __forceinline__ void store_residual(float* delta, const __nv_bfloat16* value,
                                               const float (&prediction)[4], const float* prefix,
                                               int n, int lane) {
    const int row = lane / 4, col = n * 8 + (lane & 3) * 2;
    const float2 v0 = __bfloat1622float2(common::load_vec<__nv_bfloat162>(value + row * DV + col));
    const float2 v1 =
        __bfloat1622float2(common::load_vec<__nv_bfloat162>(value + (row + 8) * DV + col));
    common::store_vec(
        delta + value_index<DV>(row, col),
        make_float2(v0.x - prefix[row] * prediction[0], v0.y - prefix[row] * prediction[1]));
    common::store_vec(delta + value_index<DV>(row + 8, col),
                      make_float2(v1.x - prefix[row + 8] * prediction[2],
                                  v1.y - prefix[row + 8] * prediction[3]));
}

template <int DV>
__device__ __forceinline__ void matrix_delta(float (&acc)[4], const float* matrix,
                                             const float* delta, int n, int lane) {
    const int g = lane / 4, t = lane & 3;
#    pragma unroll
    for (int k = 0; k < kChunkSize; k += 8) {
        unsigned af[4];
        common::ldmatrix_x4(
            af[0], af[1], af[2], af[3],
            common::smem_addr(
                matrix + square_index((lane & 7) + ((lane >> 3) & 1) * 8, k + (lane >> 4) * 4)));
        contraction::mma_tf32_bits(acc[0], acc[1], acc[2], acc[3], af[0], af[1], af[2], af[3],
                                   __float_as_uint(delta[value_index<DV>(k + t, n * 8 + g)]),
                                   __float_as_uint(delta[value_index<DV>(k + t + 4, n * 8 + g)]));
    }
}

__device__ __forceinline__ void store_output(const RecurrenceOperands& args, float (&acc)[4],
                                             int chunk, int head, int value_start, int n,
                                             int lane) {
    const int row = lane / 4, col = value_start + n * 8 + (lane & 3) * 2;
    const int t0  = chunk * kChunkSize + row;
    const auto o0 = (static_cast<std::int64_t>(t0) * args.value_heads + head) * kStateDim + col;
    if (t0 < args.tokens) {
        common::store_vec(args.out + o0,
                          __floats2bfloat162_rn(acc[0] * args.scale, acc[1] * args.scale));
    }
    if (t0 + 8 < args.tokens) {
        common::store_vec(args.out + o0 +
                              static_cast<std::int64_t>(8) * args.value_heads * kStateDim,
                          __floats2bfloat162_rn(acc[2] * args.scale, acc[3] * args.scale));
    }
}

template <int DV, class StateT, class... Metadata>
__global__ __launch_bounds__(kThreads<DV>, (DV >= 32 ? 2 : 4)) void chunk_recurrence_kernel(
    RecurrenceOperands base_args, const QkChunk* __restrict__ qk_workspace,
    const ControlChunk* __restrict__ control_workspace,
    const __grid_constant__ Metadata... metadata) {
    constexpr bool Packed = sizeof...(Metadata) != 0;
    constexpr int kWarps  = kThreads<DV> / 32;
    constexpr int NT      = DV / 8;
    constexpr int MW      = NT < kWarps ? kWarps / NT : 1;
    constexpr int MPW     = (kStateDim / 16) / MW;
    constexpr int NPW     = NT > kWarps ? NT / kWarps : 1;
    extern __shared__ __align__(256) unsigned char backing[];
    auto& sm      = *reinterpret_cast<RecurrenceShared<DV>*>(backing);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
    const int g = lane / 4, t = lane & 3;
    const PackedChunks* packed = nullptr;
    if constexpr (Packed) packed = &(..., metadata);
    unsigned i = Packed ? blockIdx.y : 0;
    do {
        auto args = base_args;
        int head, value_start, chunks;
        staged::SegmentPackets packets{};
        if constexpr (Packed) {
            constexpr int stripes = kStateDim / DV;
            head                  = gridDim.z == 1 ? blockIdx.x / stripes : blockIdx.x;
            value_start           = (gridDim.z == 1 ? blockIdx.x % stripes : blockIdx.z) * DV;
            const auto* index     = packed->index();
            const auto [s, first] = index[i];
            const auto start      = static_cast<std::int64_t>(packed->segments.cu_seqlens[s]) *
                               args.value_heads * kStateDim;
            // Use segment-local tokens in load_stage and store_output, including their padding
            // predicates. Rebase the shared packets independently of the physical token rows.
            args.v += start;
            args.out += start;
            args.tokens = packed->segments.lengths[s];
            args.source_offset += s;
            args.destination_offset += s;
            const int end =
                i + 1 < packed->chunked_segments ? index[i + 1].first_chunk : packed->total_chunks;
            chunks       = end - first;
            const int qh = head / (args.value_heads / args.qk_heads);
            packets = {qk_workspace + static_cast<std::int64_t>(qh) * packed->total_chunks + first,
                       control_workspace + static_cast<std::int64_t>(head) * packed->total_chunks +
                           first};
        } else {
            head        = blockIdx.x / (kStateDim / DV);
            value_start = blockIdx.x % (kStateDim / DV) * DV;
            chunks      = chunk_count(args.tokens);
        }
        const int n_start     = warp % NT;
        const int m_start     = NT < kWarps ? warp / NT : 0;
        const auto state_base = static_cast<std::int64_t>(head) * kStateDim * kStateDim;
        const auto source_base =
            state_base +
            (args.source_offset ? *args.source_offset / std::int64_t(sizeof(StateT)) : 0);
        const auto destination_base =
            state_base +
            (args.destination_offset ? *args.destination_offset / std::int64_t(sizeof(StateT)) : 0);
        const auto* state_in = static_cast<const StateT*>(args.state_in);
        auto* state_out      = static_cast<StateT*>(args.state_out);

        // MMA accumulators describe S^T[key,value]. External state remains [value,key].
        float state[NPW][MPW][4];
#    pragma unroll
        for (int ni = 0; ni < NPW; ++ni) {
            const int n = n_start + ni * kWarps;
#    pragma unroll
            for (int mi = 0; mi < MPW; ++mi) {
                const int key   = (m_start + mi * MW) * 16 + g;
                const int value = value_start + n * 8 + t * 2;
                state[ni][mi][0] =
                    common::load_state_scalar(state_in + source_base + value * kStateDim + key);
                state[ni][mi][1] = common::load_state_scalar(state_in + source_base +
                                                             (value + 1) * kStateDim + key);
                state[ni][mi][2] =
                    common::load_state_scalar(state_in + source_base + value * kStateDim + key + 8);
                state[ni][mi][3] = common::load_state_scalar(state_in + source_base +
                                                             (value + 1) * kStateDim + key + 8);
            }
        }
        load_stage<DV, Packed>(sm.stage[0], args, qk_workspace, control_workspace, head,
                               value_start, 0, tid, packets);
        if (chunks > 1)
            load_stage<DV, Packed>(sm.stage[1], args, qk_workspace, control_workspace, head,
                                   value_start, 1, tid, packets);

        for (int chunk = 0; chunk < chunks; ++chunk) {
            if (chunk + 1 < chunks)
                common::cp_wait<1>();
            else
                common::cp_wait<0>();
#    pragma unroll
            for (int ni = 0; ni < NPW; ++ni) {
                const int n = n_start + ni * kWarps;
#    pragma unroll
                for (int mi = 0; mi < MPW; ++mi) {
                    const int key = (m_start + mi * MW) * 16 + g;
                    const int col = n * 8 + t * 2;
                    common::store_vec(sm.snapshot + value_index<DV>(key, col),
                                      make_float2(state[ni][mi][0], state[ni][mi][1]));
                    common::store_vec(sm.snapshot + value_index<DV>(key + 8, col),
                                      make_float2(state[ni][mi][2], state[ni][mi][3]));
                }
            }
            __syncthreads();
            const auto& stage     = sm.stage[chunk & 1];
            const ControlChunk& p = stage.control;
            const QkChunk& qk     = stage.qk;
            float history[NPW][4]{};

            if constexpr (NT >= kWarps) {
                float prediction[NPW][4]{};
#    pragma unroll
                for (int k = 0; k < kStateDim; k += 16) {
                    unsigned ka0[4], ka1[4], qa[4];
                    load_vector_tf32_a(qk.k, k, lane, ka0);
                    load_vector_tf32_a(qk.k, k + 8, lane, ka1);
                    load_vector_bf16_a(qk.q, k, lane, qa);
#    pragma unroll
                    for (int ni = 0; ni < NPW; ++ni) {
                        const int n    = warp + ni * kWarps;
                        const float b0 = sm.snapshot[value_index<DV>(k + 2 * t, n * 8 + g)];
                        const float b1 = sm.snapshot[value_index<DV>(k + 2 * t + 1, n * 8 + g)];
                        const float b2 = sm.snapshot[value_index<DV>(k + 2 * t + 8, n * 8 + g)];
                        const float b3 = sm.snapshot[value_index<DV>(k + 2 * t + 9, n * 8 + g)];
                        contraction::mma_tf32_bits(prediction[ni][0], prediction[ni][1],
                                                   prediction[ni][2], prediction[ni][3], ka0[0],
                                                   ka0[1], ka0[2], ka0[3], __float_as_uint(b0),
                                                   __float_as_uint(b1));
                        contraction::mma_tf32_bits(prediction[ni][0], prediction[ni][1],
                                                   prediction[ni][2], prediction[ni][3], ka1[0],
                                                   ka1[1], ka1[2], ka1[3], __float_as_uint(b2),
                                                   __float_as_uint(b3));
                        contraction::mma_bf16(history[ni][0], history[ni][1], history[ni][2],
                                              history[ni][3], qa[0], qa[1], qa[2], qa[3],
                                              common::pack_bf16x2(b0, b1),
                                              common::pack_bf16x2(b2, b3));
                    }
                }
#    pragma unroll
                for (int ni = 0; ni < NPW; ++ni) {
                    store_residual<DV>(sm.delta, stage.value, prediction[ni], p.prefix,
                                       warp + ni * kWarps, lane);
                }
            } else {
                if (warp < 2 * NT) {
                    const bool query = warp >= NT;
                    const int n      = warp % NT;
                    if (query) {
#    pragma unroll
                        for (int k = 0; k < kStateDim; k += 16) {
                            unsigned af[4], b0, b1;
                            load_vector_bf16_a(qk.q, k, lane, af);
                            load_bf16_b<DV>(sm.snapshot, k, n, lane, b0, b1);
                            contraction::mma_bf16(history[0][0], history[0][1], history[0][2],
                                                  history[0][3], af[0], af[1], af[2], af[3], b0,
                                                  b1);
                        }
                    } else {
#    pragma unroll
                        for (int k = 0; k < kStateDim; k += 8) {
                            unsigned af[4];
                            load_vector_tf32_a(qk.k, k, lane, af);
                            contraction::mma_tf32_bits(
                                history[0][0], history[0][1], history[0][2], history[0][3], af[0],
                                af[1], af[2], af[3],
                                __float_as_uint(sm.snapshot[value_index<DV>(k + 2 * t, n * 8 + g)]),
                                __float_as_uint(
                                    sm.snapshot[value_index<DV>(k + 2 * t + 1, n * 8 + g)]));
                        }
                        store_residual<DV>(sm.delta, stage.value, history[0], p.prefix, n, lane);
                    }
                }
            }
            __syncthreads();

            // Each value tile reads only its own R columns, so R can become Delta in place.
#    pragma unroll
            for (int n = warp; n < NT; n += kWarps) {
                float delta[4]{};
                matrix_delta<DV>(delta, p.solve, sm.delta, n, lane);
                const int col = n * 8 + t * 2;
                __syncwarp();
                common::store_vec(sm.delta + value_index<DV>(g, col),
                                  make_float2(delta[0], delta[1]));
                common::store_vec(sm.delta + value_index<DV>(g + 8, col),
                                  make_float2(delta[2], delta[3]));
            }
            __syncthreads();

            if constexpr (NT >= kWarps) {
#    pragma unroll
                for (int ni = 0; ni < NPW; ++ni) {
                    const int n = warp + ni * kWarps;
                    history[ni][0] *= p.prefix[g];
                    history[ni][1] *= p.prefix[g];
                    history[ni][2] *= p.prefix[g + 8];
                    history[ni][3] *= p.prefix[g + 8];
                    matrix_delta<DV>(history[ni], p.mqk, sm.delta, n, lane);
                    store_output(args, history[ni], chunk, head, value_start, n, lane);
                }
            } else if (warp >= NT && warp < 2 * NT) {
                const int n = warp - NT;
                history[0][0] *= p.prefix[g];
                history[0][1] *= p.prefix[g];
                history[0][2] *= p.prefix[g + 8];
                history[0][3] *= p.prefix[g + 8];
                matrix_delta<DV>(history[0], p.mqk, sm.delta, n, lane);
                store_output(args, history[0], chunk, head, value_start, n, lane);
            }

            // S^T = gamma S^T + K^T diag(suffix) Delta. The master state stays FP32.
            // Convert Delta only for this MMA and reuse its fragment across all key tiles.
            // The output branch above consumes the original FP32 Delta through TF32 MMA.
            unsigned delta_b[NPW][2];
#    pragma unroll
            for (int ni = 0; ni < NPW; ++ni) {
                const int col  = (n_start + ni * kWarps) * 8 + g;
                delta_b[ni][0] = common::pack_bf16x2(
                    p.suffix[2 * t] * sm.delta[value_index<DV>(2 * t, col)],
                    p.suffix[2 * t + 1] * sm.delta[value_index<DV>(2 * t + 1, col)]);
                delta_b[ni][1] = common::pack_bf16x2(
                    p.suffix[2 * t + 8] * sm.delta[value_index<DV>(2 * t + 8, col)],
                    p.suffix[2 * t + 9] * sm.delta[value_index<DV>(2 * t + 9, col)]);
            }
#    pragma unroll
            for (int mi = 0; mi < MPW; ++mi) {
                const int key     = (m_start + mi * MW) * 16 + g;
                const float decay = p.prefix[kChunkSize - 1];
#    pragma unroll
                for (int ni = 0; ni < NPW; ++ni) {
                    state[ni][mi][0] *= decay;
                    state[ni][mi][1] *= decay;
                    state[ni][mi][2] *= decay;
                    state[ni][mi][3] *= decay;
                }
                unsigned af[4];
                load_transposed_bf16_a(qk.k, key - g, lane, af);
#    pragma unroll
                for (int ni = 0; ni < NPW; ++ni) {
                    contraction::mma_bf16(state[ni][mi][0], state[ni][mi][1], state[ni][mi][2],
                                          state[ni][mi][3], af[0], af[1], af[2], af[3],
                                          delta_b[ni][0], delta_b[ni][1]);
                }
            }
            __syncthreads();
            if (chunk + 2 < chunks) {
                load_stage<DV, Packed>(sm.stage[chunk & 1], args, qk_workspace, control_workspace,
                                       head, value_start, chunk + 2, tid, packets);
            }
        }
#    pragma unroll
        for (int ni = 0; ni < NPW; ++ni) {
            const int n = n_start + ni * kWarps;
#    pragma unroll
            for (int mi = 0; mi < MPW; ++mi) {
                const int key   = (m_start + mi * MW) * 16 + g;
                const int value = value_start + n * 8 + t * 2;
                common::store_state_scalar(state_out + destination_base + value * kStateDim + key,
                                           state[ni][mi][0]);
                common::store_state_scalar(
                    state_out + destination_base + (value + 1) * kStateDim + key, state[ni][mi][1]);
                common::store_state_scalar(
                    state_out + destination_base + value * kStateDim + key + 8, state[ni][mi][2]);
                common::store_state_scalar(state_out + destination_base + (value + 1) * kStateDim +
                                               key + 8,
                                           state[ni][mi][3]);
            }
        }
        if constexpr (Packed) i += gridDim.y;
    } while (Packed && i < packed->chunked_segments);
}

} // namespace staged
#endif

template <int SharedBytes, int DV, bool Direct, class StateT, class... Metadata>
void opt_in_shared_memory(const void* kernel) {
    constexpr int shared_bytes = SharedBytes;
    if constexpr (shared_bytes > 48 * 1024) {
        static std::atomic<std::uint64_t> configured{0};
        int device;
        CUDA_CHECK(cudaGetDevice(&device));
        // CUDA's device ordinal is nonnegative. Fall back to opting in at launch
        // for ordinals beyond the mask.
        const auto bit = device < 64 ? std::uint64_t{1} << device : 0;
        if ((configured.load(std::memory_order_acquire) & bit) == 0) {
            CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            shared_bytes));
            if (bit) configured.fetch_or(bit, std::memory_order_release);
        }
    }
}

#if NINFER_TARGET_V100
__device__ __forceinline__ void volta_hmma_rr(float (&c)[8], unsigned a0, unsigned a1, unsigned b0,
                                              unsigned b1) {
#    if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]),
          "+f"(c[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#    else
    (void)c;
    (void)a0;
    (void)a1;
    (void)b0;
    (void)b1;
#    endif
}

__device__ __forceinline__ void volta_pow2_norm(float max_abs, float& scale, float& inv_scale) {
    if (!(max_abs > 0.f) || !isfinite(max_abs)) {
        scale     = 1.f;
        inv_scale = 1.f;
        return;
    }
    const int exp   = static_cast<int>((__float_as_uint(max_abs) >> 23) & 0xffu) - 127;
    const int shift = max(-120, min(120, 8 - exp));
    scale           = __uint_as_float(static_cast<unsigned>(127 + shift) << 23);
    inv_scale       = __uint_as_float(static_cast<unsigned>(127 - shift) << 23);
}

__device__ __forceinline__ int volta_swiz32(int r, int col4) { return col4 ^ ((r >> 1) & 1); }

// 30.0 KB static shared memory -> 3 CTAs/SM on Volta (96 KB smem).
// solve @ R and mqk @ Delta execute in exact FP32 (matching Blackwell TF32/FP32 precision).
struct VoltaGdnShared {
    __align__(16) half q_h[kChunkSize][kStateDim + 8];
    __align__(16) half k_h[kChunkSize][kStateDim + 8];
    __align__(16) half kt_h[kStateDim][kChunkSize + 8];
    __align__(16) uint2 s_h[kStateDim][8];
    __align__(16) uint2 ds_h[kChunkSize][8];
    float solve_f[kChunkSize][kChunkSize + 1];
    float mqk_f[kChunkSize][kChunkSize + 1];
    float r_f[kChunkSize][33];
    union {
        float v_f[kChunkSize][33];
        float d_f[kChunkSize][33];
    };
    float prefix[kChunkSize];
    float suffix[kChunkSize];
    float wmax_s[4], wmax_q[4], wmax_k[4], wmax_ds[4];
};

template <class StateT, class... Metadata>
__global__ __launch_bounds__(128, 3) void volta_chunk_recurrence_kernel(
    RecurrenceOperands base_args, const QkChunk* __restrict__ qk_workspace,
    const ControlChunk* __restrict__ control_workspace,
    const __grid_constant__ Metadata... metadata) {
    constexpr bool Packed = sizeof...(Metadata) != 0;
    constexpr int kDV     = 32;
    constexpr int stripes = kStateDim / kDV;
    __shared__ VoltaGdnShared sm;

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int qp     = (lane >> 2) & 3;
    const int h      = lane >> 4;
    const int t      = lane & 3;
    const int a_row  = t + 4 * h;
    const int c_row0 = (lane & 1) + 4 * h;
    const int c_row1 = c_row0 + 2;
    const int c_col  = qp * 8 + (lane & 2);
    const int b_col4 = 2 * qp + h;
    const int w_k0   = warp * 32;

    const PackedChunks* packed = nullptr;
    if constexpr (Packed) packed = &(..., metadata);
    unsigned seg_i = Packed ? blockIdx.y : 0;
    do {
        auto args = base_args;
        int head, v0, chunks;
        staged::SegmentPackets packets{};
        if constexpr (Packed) {
            head                  = gridDim.z == 1 ? int(blockIdx.x) / stripes : int(blockIdx.x);
            v0                    = (gridDim.z == 1 ? int(blockIdx.x) % stripes : int(blockIdx.z)) * kDV;
            const auto* index     = packed->index();
            const auto [s, first] = index[seg_i];
            const auto start      = static_cast<std::int64_t>(packed->segments.cu_seqlens[s]) *
                               args.value_heads * kStateDim;
            args.v += start;
            args.out += start;
            args.tokens = packed->segments.lengths[s];
            args.source_offset += s;
            args.destination_offset += s;
            const int end = seg_i + 1 < packed->chunked_segments ? index[seg_i + 1].first_chunk
                                                                 : packed->total_chunks;
            chunks        = end - first;
            const int qh  = head / (args.value_heads / args.qk_heads);
            packets       = {qk_workspace + static_cast<std::int64_t>(qh) * packed->total_chunks + first,
                             control_workspace + static_cast<std::int64_t>(head) * packed->total_chunks +
                                 first};
        } else {
            head   = int(blockIdx.x) / stripes;
            v0     = (int(blockIdx.x) % stripes) * kDV;
            chunks = chunk_count(args.tokens);
        }
        const int qh          = head / (args.value_heads / args.qk_heads);
        const auto state_base = static_cast<std::int64_t>(head) * kStateDim * kStateDim;
        const auto source_base =
            state_base +
            (args.source_offset ? *args.source_offset / std::int64_t(sizeof(StateT)) : 0);
        const auto destination_base =
            state_base +
            (args.destination_offset ? *args.destination_offset / std::int64_t(sizeof(StateT)) : 0);
        const auto* state_in = static_cast<const StateT*>(args.state_in);
        auto* state_out      = static_cast<StateT*>(args.state_out);

        float state[4][8];
#    pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int r0 = w_k0 + mi * 8 + c_row0;
            const int r1 = w_k0 + mi * 8 + c_row1;
            state[mi][0] = common::load_state_scalar(
                state_in + source_base + std::int64_t(v0 + c_col + 0) * kStateDim + r0);
            state[mi][1] = common::load_state_scalar(
                state_in + source_base + std::int64_t(v0 + c_col + 1) * kStateDim + r0);
            state[mi][2] = common::load_state_scalar(
                state_in + source_base + std::int64_t(v0 + c_col + 0) * kStateDim + r1);
            state[mi][3] = common::load_state_scalar(
                state_in + source_base + std::int64_t(v0 + c_col + 1) * kStateDim + r1);
            state[mi][4] = common::load_state_scalar(
                state_in + source_base + std::int64_t(v0 + c_col + 4) * kStateDim + r0);
            state[mi][5] = common::load_state_scalar(
                state_in + source_base + std::int64_t(v0 + c_col + 5) * kStateDim + r0);
            state[mi][6] = common::load_state_scalar(
                state_in + source_base + std::int64_t(v0 + c_col + 4) * kStateDim + r1);
            state[mi][7] = common::load_state_scalar(
                state_in + source_base + std::int64_t(v0 + c_col + 5) * kStateDim + r1);
        }

        for (int c = 0; c < chunks; ++c) {
            const QkChunk& qk =
                Packed ? packets.qk[c]
                       : qk_workspace[static_cast<std::int64_t>(qh) * chunks + c];
            const ControlChunk& ct =
                Packed ? packets.control[c]
                       : control_workspace[static_cast<std::int64_t>(head) * chunks + c];

            float ms = 0.f;
#    pragma unroll
            for (int mi = 0; mi < 4; ++mi)
#        pragma unroll
                for (int i = 0; i < 8; ++i) ms = fmaxf(ms, fabsf(state[mi][i]));

            float qf_reg[2][8], kf_reg[2][8];
            float mq = 0.f, mk = 0.f;
            const int qr = tid >> 3, qg8 = (tid & 7) * 2;
#    pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int src_col = ((qg8 + p) * 8) ^ (qr * 8);
                const uint4 qq    = __ldg(reinterpret_cast<const uint4*>(qk.q + qr * kStateDim + src_col));
                const uint4 kk    = __ldg(reinterpret_cast<const uint4*>(qk.k + qr * kStateDim + src_col));
                const auto* qb    = reinterpret_cast<const __nv_bfloat162*>(&qq);
                const auto* kb    = reinterpret_cast<const __nv_bfloat162*>(&kk);
#        pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 fq      = __bfloat1622float2(qb[j]);
                    const float2 fk      = __bfloat1622float2(kb[j]);
                    qf_reg[p][j * 2]     = fq.x;
                    qf_reg[p][j * 2 + 1] = fq.y;
                    kf_reg[p][j * 2]     = fk.x;
                    kf_reg[p][j * 2 + 1] = fk.y;
                    mq                   = fmaxf(mq, fmaxf(fabsf(fq.x), fabsf(fq.y)));
                    mk                   = fmaxf(mk, fmaxf(fabsf(fk.x), fabsf(fk.y)));
                }
            }
            {
                const int r   = tid >> 3;
                const int col = (tid & 7) * 4;
                const int tok = c * kChunkSize + r;
                const uint2 vr =
                    (tok < args.tokens)
                        ? __ldg(reinterpret_cast<const uint2*>(
                              args.v +
                              (static_cast<std::int64_t>(tok) * args.value_heads + head) * kStateDim +
                              v0 + col))
                        : make_uint2(0, 0);
                const auto* vb     = reinterpret_cast<const __nv_bfloat162*>(&vr);
                const float2 f0    = __bfloat1622float2(vb[0]);
                const float2 f1    = __bfloat1622float2(vb[1]);
                sm.v_f[r][col + 0] = f0.x;
                sm.v_f[r][col + 1] = f0.y;
                sm.v_f[r][col + 2] = f1.x;
                sm.v_f[r][col + 3] = f1.y;
            }
            if (tid < kChunkSize) {
                sm.prefix[tid] = __ldg(ct.prefix + tid);
                sm.suffix[tid] = __ldg(ct.suffix + tid);
            }
            {
                const int sr                 = tid >> 3;
                const int sc_col             = (tid & 7) * 2;
                sm.solve_f[sr][sc_col + 0]   = __ldg(ct.solve + square_index(sr, sc_col));
                sm.solve_f[sr][sc_col + 1]   = __ldg(ct.solve + square_index(sr, sc_col + 1));
                sm.mqk_f[sr][sc_col + 0]     = __ldg(ct.mqk + square_index(sr, sc_col));
                sm.mqk_f[sr][sc_col + 1]     = __ldg(ct.mqk + square_index(sr, sc_col + 1));
            }
#    pragma unroll
            for (int step = 16; step; step >>= 1) {
                ms = fmaxf(ms, __shfl_xor_sync(0xffffffffu, ms, step));
                mq = fmaxf(mq, __shfl_xor_sync(0xffffffffu, mq, step));
                mk = fmaxf(mk, __shfl_xor_sync(0xffffffffu, mk, step));
            }
            if (lane == 0) {
                sm.wmax_s[warp] = ms;
                sm.wmax_q[warp] = mq;
                sm.wmax_k[warp] = mk;
            }
            __syncthreads();

            float sc_s, inv_s, sc_q, inv_q, sc_k, inv_k;
            volta_pow2_norm(fmaxf(fmaxf(sm.wmax_s[0], sm.wmax_s[1]), fmaxf(sm.wmax_s[2], sm.wmax_s[3])),
                            sc_s, inv_s);
            volta_pow2_norm(fmaxf(fmaxf(sm.wmax_q[0], sm.wmax_q[1]), fmaxf(sm.wmax_q[2], sm.wmax_q[3])),
                            sc_q, inv_q);
            volta_pow2_norm(fmaxf(fmaxf(sm.wmax_k[0], sm.wmax_k[1]), fmaxf(sm.wmax_k[2], sm.wmax_k[3])),
                            sc_k, inv_k);

#    pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int col = (qg8 + p) * 8;
                __align__(16) half2 qh2[4], kh2[4];
#        pragma unroll
                for (int j = 0; j < 4; ++j) {
                    qh2[j] = __floats2half2_rn(qf_reg[p][j * 2] * sc_q, qf_reg[p][j * 2 + 1] * sc_q);
                    kh2[j] = __floats2half2_rn(kf_reg[p][j * 2] * sc_k, kf_reg[p][j * 2 + 1] * sc_k);
                    sm.kt_h[col + j * 2 + 0][qr] = __low2half(kh2[j]);
                    sm.kt_h[col + j * 2 + 1][qr] = __high2half(kh2[j]);
                }
                *reinterpret_cast<uint4*>(&sm.q_h[qr][col]) = *reinterpret_cast<const uint4*>(qh2);
                *reinterpret_cast<uint4*>(&sm.k_h[qr][col]) = *reinterpret_cast<const uint4*>(kh2);
            }
#    pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int r0  = w_k0 + mi * 8 + c_row0;
                const int r1  = w_k0 + mi * 8 + c_row1;
                const int sub = (lane & 2) >> 1;
                reinterpret_cast<half2*>(&sm.s_h[r0][volta_swiz32(r0, qp * 2 + 0)])[sub] =
                    __floats2half2_rn(state[mi][0] * sc_s, state[mi][1] * sc_s);
                reinterpret_cast<half2*>(&sm.s_h[r1][volta_swiz32(r1, qp * 2 + 0)])[sub] =
                    __floats2half2_rn(state[mi][2] * sc_s, state[mi][3] * sc_s);
                reinterpret_cast<half2*>(&sm.s_h[r0][volta_swiz32(r0, qp * 2 + 1)])[sub] =
                    __floats2half2_rn(state[mi][4] * sc_s, state[mi][5] * sc_s);
                reinterpret_cast<half2*>(&sm.s_h[r1][volta_swiz32(r1, qp * 2 + 1)])[sub] =
                    __floats2half2_rn(state[mi][6] * sc_s, state[mi][7] * sc_s);
            }
            __syncthreads();

            float acc_qh[8] = {};
            {
                const half* a_row_ptr = (warp < 2) ? &sm.k_h[(warp & 1) * 8 + a_row][0]
                                                   : &sm.q_h[(warp & 1) * 8 + a_row][0];
#    pragma unroll 8
                for (int k = 0; k < kStateDim; k += 4) {
                    const uint2 a4 = *reinterpret_cast<const uint2*>(a_row_ptr + k);
                    const int br   = k + t;
                    const uint2 b4 = sm.s_h[br][volta_swiz32(br, b_col4)];
                    volta_hmma_rr(acc_qh, a4.x, a4.y, b4.x, b4.y);
                }
                const float inv_a = (warp < 2) ? inv_k : inv_q;
#    pragma unroll
                for (int i = 0; i < 8; ++i) acc_qh[i] = (acc_qh[i] * inv_a) * inv_s;
            }
            if (warp < 2) {
                const int r0   = warp * 8 + c_row0;
                const int r1   = warp * 8 + c_row1;
                const float p0 = sm.prefix[r0];
                const float p1 = sm.prefix[r1];
                sm.r_f[r0][c_col + 0] = sm.v_f[r0][c_col + 0] - p0 * acc_qh[0];
                sm.r_f[r0][c_col + 1] = sm.v_f[r0][c_col + 1] - p0 * acc_qh[1];
                sm.r_f[r1][c_col + 0] = sm.v_f[r1][c_col + 0] - p1 * acc_qh[2];
                sm.r_f[r1][c_col + 1] = sm.v_f[r1][c_col + 1] - p1 * acc_qh[3];
                sm.r_f[r0][c_col + 4] = sm.v_f[r0][c_col + 4] - p0 * acc_qh[4];
                sm.r_f[r0][c_col + 5] = sm.v_f[r0][c_col + 5] - p0 * acc_qh[5];
                sm.r_f[r1][c_col + 4] = sm.v_f[r1][c_col + 4] - p1 * acc_qh[6];
                sm.r_f[r1][c_col + 5] = sm.v_f[r1][c_col + 5] - p1 * acc_qh[7];
            }
            __syncthreads();

            // Exact FP32 Delta = solve @ R across all 128 threads (4 rows x 1 col per thread).
            {
                const int col    = lane;
                const int r_base = warp * 4;
                float rf[kChunkSize];
#    pragma unroll
                for (int k = 0; k < kChunkSize; ++k) rf[k] = sm.r_f[k][col];
                float mds = 0.f;
#    pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r = r_base + i;
                    float dl    = 0.f;
#        pragma unroll
                    for (int k = 0; k < kChunkSize; ++k) dl = fmaf(sm.solve_f[r][k], rf[k], dl);
                    sm.d_f[r][col] = dl;
                    mds            = fmaxf(mds, fabsf(dl * sm.suffix[r]));
                }
#    pragma unroll
                for (int step = 16; step; step >>= 1)
                    mds = fmaxf(mds, __shfl_xor_sync(0xffffffffu, mds, step));
                if (lane == 0) sm.wmax_ds[warp] = mds;
            }
            __syncthreads();

            float sc_ds, inv_ds;
            volta_pow2_norm(
                fmaxf(fmaxf(sm.wmax_ds[0], sm.wmax_ds[1]), fmaxf(sm.wmax_ds[2], sm.wmax_ds[3])),
                sc_ds, inv_ds);
            {
                const int r         = tid >> 3;
                const int col4      = tid & 7;
                const float sc_ds_r = sc_ds * sm.suffix[r];
                const half2 s0 =
                    __floats2half2_rn(sm.d_f[r][col4 * 4 + 0] * sc_ds_r,
                                      sm.d_f[r][col4 * 4 + 1] * sc_ds_r);
                const half2 s1 =
                    __floats2half2_rn(sm.d_f[r][col4 * 4 + 2] * sc_ds_r,
                                      sm.d_f[r][col4 * 4 + 3] * sc_ds_r);
                sm.ds_h[r][volta_swiz32(r, col4)] = make_uint2(
                    *reinterpret_cast<const std::uint32_t*>(&s0),
                    *reinterpret_cast<const std::uint32_t*>(&s1));
            }
            __syncthreads();

            // Exact FP32 Output = (prefix * (Q @ S^T) + mqk @ Delta) * scale.
            if (warp >= 2) {
                const int m_off = (warp - 2) * 8;
                const int r0    = m_off + c_row0;
                const int r1    = m_off + c_row1;
                float o_acc[8]  = {};
#    pragma unroll
                for (int k = 0; k < kChunkSize; ++k) {
                    const float m0 = sm.mqk_f[r0][k];
                    const float m1 = sm.mqk_f[r1][k];
                    const float d0 = sm.d_f[k][c_col + 0];
                    const float d1 = sm.d_f[k][c_col + 1];
                    const float d4 = sm.d_f[k][c_col + 4];
                    const float d5 = sm.d_f[k][c_col + 5];
                    o_acc[0]       = fmaf(m0, d0, o_acc[0]);
                    o_acc[1]       = fmaf(m0, d1, o_acc[1]);
                    o_acc[2]       = fmaf(m1, d0, o_acc[2]);
                    o_acc[3]       = fmaf(m1, d1, o_acc[3]);
                    o_acc[4]       = fmaf(m0, d4, o_acc[4]);
                    o_acc[5]       = fmaf(m0, d5, o_acc[5]);
                    o_acc[6]       = fmaf(m1, d4, o_acc[6]);
                    o_acc[7]       = fmaf(m1, d5, o_acc[7]);
                }
                const float p0 = sm.prefix[r0];
                const float p1 = sm.prefix[r1];
                const int t0   = c * kChunkSize + r0;
                const int t1   = c * kChunkSize + r1;
                if (t0 < args.tokens) {
                    const auto off0 =
                        (static_cast<std::int64_t>(t0) * args.value_heads + head) * kStateDim + v0 +
                        c_col;
                    common::store_vec(
                        args.out + off0 + 0,
                        common::bf16x2_rn((p0 * acc_qh[0] + o_acc[0]) * args.scale,
                                          (p0 * acc_qh[1] + o_acc[1]) * args.scale));
                    common::store_vec(
                        args.out + off0 + 4,
                        common::bf16x2_rn((p0 * acc_qh[4] + o_acc[4]) * args.scale,
                                          (p0 * acc_qh[5] + o_acc[5]) * args.scale));
                }
                if (t1 < args.tokens) {
                    const auto off1 =
                        (static_cast<std::int64_t>(t1) * args.value_heads + head) * kStateDim + v0 +
                        c_col;
                    common::store_vec(
                        args.out + off1 + 0,
                        common::bf16x2_rn((p1 * acc_qh[2] + o_acc[2]) * args.scale,
                                          (p1 * acc_qh[3] + o_acc[3]) * args.scale));
                    common::store_vec(
                        args.out + off1 + 4,
                        common::bf16x2_rn((p1 * acc_qh[6] + o_acc[6]) * args.scale,
                                          (p1 * acc_qh[7] + o_acc[7]) * args.scale));
                }
            }
            {
                const float decay = sm.prefix[kChunkSize - 1];
                float upd[4][8]   = {};
#    pragma unroll
                for (int k = 0; k < kChunkSize; k += 4) {
                    const int br   = k + t;
                    const uint2 b4 = sm.ds_h[br][volta_swiz32(br, b_col4)];
#        pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        const uint2 a4 =
                            *reinterpret_cast<const uint2*>(&sm.kt_h[w_k0 + mi * 8 + a_row][k]);
                        volta_hmma_rr(upd[mi], a4.x, a4.y, b4.x, b4.y);
                    }
                }
#    pragma unroll
                for (int mi = 0; mi < 4; ++mi)
#        pragma unroll
                    for (int i = 0; i < 8; ++i)
                        state[mi][i] = fmaf(state[mi][i], decay, (upd[mi][i] * inv_k) * inv_ds);
            }
            __syncthreads();
        }

#    pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int r0 = w_k0 + mi * 8 + c_row0;
            const int r1 = w_k0 + mi * 8 + c_row1;
            common::store_state_scalar(
                state_out + destination_base + std::int64_t(v0 + c_col + 0) * kStateDim + r0,
                state[mi][0]);
            common::store_state_scalar(
                state_out + destination_base + std::int64_t(v0 + c_col + 1) * kStateDim + r0,
                state[mi][1]);
            common::store_state_scalar(
                state_out + destination_base + std::int64_t(v0 + c_col + 0) * kStateDim + r1,
                state[mi][2]);
            common::store_state_scalar(
                state_out + destination_base + std::int64_t(v0 + c_col + 1) * kStateDim + r1,
                state[mi][3]);
            common::store_state_scalar(
                state_out + destination_base + std::int64_t(v0 + c_col + 4) * kStateDim + r0,
                state[mi][4]);
            common::store_state_scalar(
                state_out + destination_base + std::int64_t(v0 + c_col + 5) * kStateDim + r0,
                state[mi][5]);
            common::store_state_scalar(
                state_out + destination_base + std::int64_t(v0 + c_col + 4) * kStateDim + r1,
                state[mi][6]);
            common::store_state_scalar(
                state_out + destination_base + std::int64_t(v0 + c_col + 5) * kStateDim + r1,
                state[mi][7]);
        }
        if constexpr (Packed) seg_i += gridDim.y;
    } while (Packed && seg_i < packed->chunked_segments);
}
#endif

template <int DV, class StateT, class... Metadata>
void launch_grid(dim3 grid, const RecurrenceOperands& args, const QkChunk* qk,
                 const ControlChunk* control, cudaStream_t stream, const Metadata&... metadata) {
#if NINFER_TARGET_V100
    if constexpr (DV == 32) {
        volta_chunk_recurrence_kernel<StateT, Metadata...>
            <<<grid, 128, 0, stream>>>(args, qk, control, metadata...);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    constexpr int shared_bytes = sizeof(staged::RecurrenceShared<DV>);
    opt_in_shared_memory<shared_bytes, DV, false, StateT, Metadata...>(reinterpret_cast<const void*>(
        staged::chunk_recurrence_kernel<DV, StateT, Metadata...>));
    staged::chunk_recurrence_kernel<DV, StateT, Metadata...>
        <<<grid, staged::kThreads<DV>, shared_bytes, stream>>>(args, qk, control, metadata...);
    CUDA_CHECK(cudaGetLastError());
#else
#    if NINFER_TARGET_SPARK
    if (!uses_register_direct(args.qk_heads, args.value_heads)) {
        constexpr int shared_bytes = sizeof(staged::RecurrenceShared<DV>);
        opt_in_shared_memory<shared_bytes, DV, false, StateT, Metadata...>(
            reinterpret_cast<const void*>(
                staged::chunk_recurrence_kernel<DV, StateT, Metadata...>));
        staged::chunk_recurrence_kernel<DV, StateT, Metadata...>
            <<<grid, staged::kThreads<DV>, shared_bytes, stream>>>(args, qk, control, metadata...);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#    endif
    constexpr int shared_bytes = sizeof(register_direct::RecurrenceShared<DV>);
    opt_in_shared_memory<shared_bytes, DV, true, StateT, Metadata...>(reinterpret_cast<const void*>(
        register_direct::chunk_recurrence_kernel<DV, StateT, Metadata...>));
    register_direct::chunk_recurrence_kernel<DV, StateT, Metadata...>
        <<<grid, register_direct::kThreads<DV>, shared_bytes, stream>>>(args, qk, control,
                                                                        metadata...);
    CUDA_CHECK(cudaGetLastError());
#endif
}

template <int DV, class StateT>
void launch_ragged(const RecurrenceOperands& args, const PackedChunks& packed, const QkChunk* qk,
                   const ControlChunk* control, cudaStream_t stream) {
    constexpr int stripes  = kStateDim / DV;
    const int segment_grid = std::min(packed.chunked_segments, common::kCudaGridYLimit);
    const dim3 grid        = args.value_heads <= INT_MAX / stripes
                                 ? dim3(args.value_heads * stripes, segment_grid)
                                 : dim3(args.value_heads, segment_grid, stripes);
    launch_grid<DV, StateT>(grid, args, qk, control, stream, packed);
}

template <int DV, class StateT>
void launch(const RecurrenceOperands& args, const QkChunk* qk, const ControlChunk* control,
            cudaStream_t stream) {
    launch_grid<DV, StateT>(args.value_heads * (kStateDim / DV), args, qk, control, stream);
}

} // namespace

void launch_recurrence_ragged(const RecurrenceOperands& args, const PackedChunks& packed,
                              const QkChunk* qk, const ControlChunk* control, int value_tile,
                              cudaStream_t stream) {
    const auto dispatch = [&]<class StateT>() {
        switch (value_tile) {
        case 64:
            return launch_ragged<64, StateT>(args, packed, qk, control, stream);
        case 32:
            return launch_ragged<32, StateT>(args, packed, qk, control, stream);
        case 16:
            return launch_ragged<16, StateT>(args, packed, qk, control, stream);
        case 8:
            return launch_ragged<8, StateT>(args, packed, qk, control, stream);
        }
        throw std::logic_error("linear attention: invalid recurrence value tile");
    };
    if (args.state_dtype == DType::BF16)
        dispatch.template operator()<__nv_bfloat16>();
    else
        dispatch.template operator()<float>();
}

void launch_recurrence(const RecurrenceOperands& args, const QkChunk* qk,
                       const ControlChunk* control, int value_tile, cudaStream_t stream) {
    const auto dispatch = [&]<class StateT>() {
        switch (value_tile) {
        case 64:
            return launch<64, StateT>(args, qk, control, stream);
        case 32:
            return launch<32, StateT>(args, qk, control, stream);
        case 16:
            return launch<16, StateT>(args, qk, control, stream);
        case 8:
            return launch<8, StateT>(args, qk, control, stream);
        }
        throw std::logic_error("linear attention: invalid recurrence value tile");
    };
    if (args.state_dtype == DType::BF16)
        dispatch.template operator()<__nv_bfloat16>();
    else
        dispatch.template operator()<float>();
}

} // namespace ninfer::ops::detail::gated_delta_net::chunked
