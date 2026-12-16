#include "ops/linear_attention/gated_delta_net/recurrence/launch.h"
#include "ops/common/cuda/reduce.cuh"
#include "ops/linear_attention/gated_delta_net/recurrence/recurrent_io.cuh"
#include "core/device.h"
#include "ops/common/host/operands.h"
#include "ops/common/host/launch.h"
#include "ops/linear_attention/gated_delta_net/recurrence/chunked/packed.cuh"
#include <cuda_bf16.h>
#include <algorithm>
#include <cstdint>
#include <cstring>

namespace ninfer::ops::detail::gated_delta_net {
namespace {

// V100 8-lane subwarp single/narrow-width GDN decode kernel (6 CTAs/SM, 3+3 shuffles vs 20+20,
// streaming state loads overlapped behind SMEM Q/K normalization).
template <bool NormalizeInputs, int MaxTok, class StateT, class Access>
__device__ __forceinline__ void run_v100_sub8_update(const Access& access,
                                                     const RecurrentCoordinates& coord,
                                                     int valid) {
    __shared__ float sk[MaxTok][kStateDim];
    __shared__ float sq[MaxTok][kStateDim];
    __shared__ float sv_sh[MaxTok][kBlockDv];
    __shared__ float salpha[MaxTok];
    __shared__ float sbeta[MaxTok];

    const int lane         = coord.lane;
    const int warp         = coord.warp;
    const int tid          = warp * common::kWarpSize + lane;
    const int dv_tile_base = coord.state_tile * kBlockDv;

    // 8-lane subwarp owns 1 dv row (16 dqk elems = 4 float4s at stride 32).
    const int sub       = lane >> 3;
    const int sl        = lane & 7;
    const int local_row = warp * 4 + sub;
    const int dv        = dv_tile_base + local_row;

    // Issue streaming state-tile loads first so HBM2 latency overlaps with Q/K/V prep.
    const StateT* r_ptr = access.state_read_base(coord) + static_cast<std::int64_t>(dv) * kStateDim;
    float4 s[4];
#pragma unroll
    for (int g4 = 0; g4 < 4; ++g4) {
        const int col = g4 * 32 + sl * 4;
        if constexpr (std::is_same_v<StateT, float>) {
            s[g4] = __ldcs(reinterpret_cast<const float4*>(r_ptr + col));
        } else {
            const uint2 raw = __ldcs(reinterpret_cast<const uint2*>(r_ptr + col));
            const auto* b   = reinterpret_cast<const __nv_bfloat162*>(&raw);
            const float2 lo = common::bf16x2_to_float2(b[0]);
            const float2 hi = common::bf16x2_to_float2(b[1]);
            s[g4]           = make_float4(lo.x, lo.y, hi.x, hi.y);
        }
    }

    if constexpr (MaxTok == 1) {
        // Overlap K norm (warp 0), Q norm (warp 1), and V+gate load (warp 2) in parallel.
        if (warp == 0) {
            const common::Bf16x4Pack kb =
                common::load_vec<common::Bf16x4Pack>(access.key_ptr(coord, 0) + coord.dqk_base);
            float kv[kQkPerLane];
            unpack_qk_lane(kv, kb);
            normalize_qk_lane<NormalizeInputs>(kv, lane);
            *reinterpret_cast<float4*>(&sk[0][coord.dqk_base]) =
                make_float4(kv[0], kv[1], kv[2], kv[3]);
        } else if (warp == 1) {
            const common::Bf16x4Pack qb =
                common::load_vec<common::Bf16x4Pack>(access.query_ptr(coord, 0) + coord.dqk_base);
            float qv[kQkPerLane];
            unpack_qk_lane(qv, qb);
            normalize_qk_lane<NormalizeInputs>(qv, lane);
            *reinterpret_cast<float4*>(&sq[0][coord.dqk_base]) =
                make_float4(qv[0], qv[1], qv[2], qv[3]);
        } else if (warp == 2) {
            if (lane < kBlockDv) {
                sv_sh[0][lane] =
                    __bfloat162float(__ldg(access.value_ptr(coord, 0) + dv_tile_base + lane));
            }
            if (lane == 0) {
                const RawGatePair gate = access.load_gate(coord, 0);
                salpha[0]              = expf(gate.g);
                sbeta[0]               = gate.beta;
            }
        }
    } else {
        for (int t = warp; t < valid; t += kNumWarps) {
            const common::Bf16x4Pack kb =
                common::load_vec<common::Bf16x4Pack>(access.key_ptr(coord, t) + coord.dqk_base);
            float kv[kQkPerLane];
            unpack_qk_lane(kv, kb);
            normalize_qk_lane<NormalizeInputs>(kv, lane);
            *reinterpret_cast<float4*>(&sk[t][coord.dqk_base]) =
                make_float4(kv[0], kv[1], kv[2], kv[3]);

            const common::Bf16x4Pack qb =
                common::load_vec<common::Bf16x4Pack>(access.query_ptr(coord, t) + coord.dqk_base);
            float qv[kQkPerLane];
            unpack_qk_lane(qv, qb);
            normalize_qk_lane<NormalizeInputs>(qv, lane);
            *reinterpret_cast<float4*>(&sq[t][coord.dqk_base]) =
                make_float4(qv[0], qv[1], qv[2], qv[3]);

            if (lane == 0) {
                const RawGatePair gate = access.load_gate(coord, t);
                salpha[t]              = expf(gate.g);
                sbeta[t]               = gate.beta;
            }
        }
        for (int idx = tid; idx < valid * kBlockDv; idx += common::kWarpSize * kNumWarps) {
            const int t = idx / kBlockDv;
            const int d = idx % kBlockDv;
            sv_sh[t][d] = __bfloat162float(__ldg(access.value_ptr(coord, t) + dv_tile_base + d));
        }
    }
    __syncthreads();

    auto step = [&](int t) {
        const float alpha = salpha[t];
        const float beta  = sbeta[t];
        const float vr    = sv_sh[t][local_row];

        float4 kt[4];
        float p = 0.0f;
#pragma unroll
        for (int g4 = 0; g4 < 4; ++g4) {
            const int col = g4 * 32 + sl * 4;
            kt[g4]        = *reinterpret_cast<const float4*>(&sk[t][col]);
            p += s[g4].x * kt[g4].x + s[g4].y * kt[g4].y + s[g4].z * kt[g4].z +
                 s[g4].w * kt[g4].w;
        }
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            p += __shfl_xor_sync(common::kFullWarpMask, p, off, 8);
        }

        const float delta = beta * (vr - alpha * p);

        float o = 0.0f;
#pragma unroll
        for (int g4 = 0; g4 < 4; ++g4) {
            const int col   = g4 * 32 + sl * 4;
            const float4 qt = *reinterpret_cast<const float4*>(&sq[t][col]);
            s[g4].x         = fmaf(delta, kt[g4].x, alpha * s[g4].x);
            s[g4].y         = fmaf(delta, kt[g4].y, alpha * s[g4].y);
            s[g4].z         = fmaf(delta, kt[g4].z, alpha * s[g4].z);
            s[g4].w         = fmaf(delta, kt[g4].w, alpha * s[g4].w);
            o += s[g4].x * qt.x + s[g4].y * qt.y + s[g4].z * qt.z + s[g4].w * qt.w;
        }
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            o += __shfl_xor_sync(common::kFullWarpMask, o, off, 8);
        }
        if (sl == 0) { access.output_ptr(coord, t)[dv] = common::bf16_rn(o * access.scale); }
    };

    if constexpr (MaxTok == 1) {
        step(0);
    } else {
        for (int t = 0; t < valid; ++t) step(t);
    }

    StateT* w_ptr = access.state_write_base(coord) + static_cast<std::int64_t>(dv) * kStateDim;
#pragma unroll
    for (int g4 = 0; g4 < 4; ++g4) {
        const int col = g4 * 32 + sl * 4;
        if constexpr (std::is_same_v<StateT, float>) {
            asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(w_ptr + col),
                         "f"(s[g4].x), "f"(s[g4].y), "f"(s[g4].z), "f"(s[g4].w));
        } else {
            const __nv_bfloat162 lo = common::bf16x2_rn(s[g4].x, s[g4].y);
            const __nv_bfloat162 hi = common::bf16x2_rn(s[g4].z, s[g4].w);
            uint2 packed;
            std::memcpy(&packed.x, &lo, sizeof(packed.x));
            std::memcpy(&packed.y, &hi, sizeof(packed.y));
            *reinterpret_cast<uint2*>(w_ptr + col) = packed;
        }
    }
}

template <bool NormalizeQK, int MaxTok, class StateT>
__global__ void __launch_bounds__(common::kWarpSize* kNumWarps, 6)
    recurrent_bf16_direct_v100_sub8_kernel(DirectAccess<StateT> access) {
    const RecurrentCoordinates coord = access.coordinates();
    run_v100_sub8_update<NormalizeQK, MaxTok, StateT>(access, coord, access.width);
}

template <bool NormalizeInputs, class StateT>
__global__ void __launch_bounds__(common::kWarpSize* kNumWarps, 6)
    recurrent_batch_update_v100_sub8_kernel(BatchUpdateAccess<StateT> access) {
    const RecurrentCoordinates coord = access.coordinates();
    if (access.valid_columns && !access.valid_columns[coord.batch]) {
        zero_output_suffix(access, coord, 0, 1);
        return;
    }
    run_v100_sub8_update<NormalizeInputs, 1, StateT>(access, coord, 1);
}

template <bool NormalizeQK, class StateT>
void launch_recurrent_direct_fixed(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& g, const Tensor& beta, float scale,
                                   const Tensor& state_read, Tensor& state_write, Tensor& out,
                                   cudaStream_t stream, const std::int64_t* source_offset,
                                   const std::int64_t* destination_offset) {
    const auto heads = HeadMap::of(q.ne[1], v.ne[1]);
    const dim3 grid(static_cast<unsigned>(v.ne[1]), 1, static_cast<unsigned>(kStateDim / kBlockDv));
    const dim3 block(common::kWarpSize, kNumWarps, 1);
    const int width = q.ne[2];
    if (width == 1 || width <= 8) {
        const DirectAccess<StateT> access{
            static_cast<const __nv_bfloat16*>(q.data),
            static_cast<const __nv_bfloat16*>(k.data),
            static_cast<const __nv_bfloat16*>(v.data),
            static_cast<const float*>(g.data),
            static_cast<const float*>(beta.data),
            static_cast<const StateT*>(state_read.data),
            static_cast<StateT*>(state_write.data),
            static_cast<__nv_bfloat16*>(out.data),
            heads,
            width,
            scale,
            source_offset,
            destination_offset};
        if (width == 1) {
            recurrent_bf16_direct_v100_sub8_kernel<NormalizeQK, 1, StateT>
                <<<grid, block, 0, stream>>>(access);
        } else {
            recurrent_bf16_direct_v100_sub8_kernel<NormalizeQK, 8, StateT>
                <<<grid, block, 0, stream>>>(access);
        }
    } else {
        recurrent_bf16_direct_kernel<NormalizeQK, StateT><<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(q.data), static_cast<const __nv_bfloat16*>(k.data),
            static_cast<const __nv_bfloat16*>(v.data), static_cast<const float*>(g.data),
            static_cast<const float*>(beta.data), static_cast<const StateT*>(state_read.data),
            static_cast<StateT*>(state_write.data), static_cast<__nv_bfloat16*>(out.data), width,
            heads, scale, source_offset, destination_offset);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <bool NormalizeInputs, class StateT>
void launch_recurrent_batch_update_fixed(const Tensor& q, const Tensor& k, const Tensor& v,
                                         const Tensor& g, const Tensor& beta, float scale,
                                         ConstStateFieldView source_state,
                                         StateFieldView destination_state,
                                         const Tensor& valid_columns, Tensor& out,
                                         cudaStream_t stream) {
    const auto heads = HeadMap::of(q.ne[1], v.ne[1]);
    dim3 grid(static_cast<unsigned>(v.ne[1]), 1, static_cast<unsigned>(kStateDim / kBlockDv));
    const dim3 block(common::kWarpSize, kNumWarps, 1);
    BatchUpdateAccess<StateT> access{
        static_cast<const __nv_bfloat16*>(q.data),
        static_cast<const __nv_bfloat16*>(k.data),
        static_cast<const __nv_bfloat16*>(v.data),
        static_cast<const float*>(g.data),
        static_cast<const float*>(beta.data),
        common::operand::state_field_base<const StateT>(source_state),
        common::operand::state_field_base<StateT>(destination_state),
        static_cast<const std::int64_t*>(source_state.records.byte_offsets.data),
        static_cast<const std::int64_t*>(destination_state.records.byte_offsets.data),
        static_cast<const std::int32_t*>(valid_columns.data),
        static_cast<__nv_bfloat16*>(out.data),
        heads,
        scale,
    };
    for (std::int64_t begin = 0; begin < q.ne[3]; begin += 65535) {
        access.batch_begin = static_cast<int>(begin);
        grid.y             = static_cast<unsigned>(std::min<std::int64_t>(65535, q.ne[3] - begin));
        recurrent_batch_update_v100_sub8_kernel<NormalizeInputs, StateT>
            <<<grid, block, 0, stream>>>(access);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <bool Normalize, class StateT>
__global__ __launch_bounds__(common::kWarpSize* kNumWarps, 2) void recurrent_ragged_kernel(
    RecurrenceOperands args, RaggedSegments segments, HeadMap heads, int recurrent_before,
    chunked::ChunkIndexEntry* build_index) {
    if (build_index && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0) {
        chunked::build_chunk_index<common::kWarpSize, kNumWarps>(segments, recurrent_before,
                                                                 build_index);
    }
    for (std::int64_t s = blockIdx.y; s < segments.count; s += gridDim.y) {
        const int length = segments.lengths[s];
        if (recurrent_before && length >= recurrent_before) continue;
        const auto access =
            ragged_access<StateT>(args, heads, int(s), segments.cu_seqlens[s], length);
        const auto coord = access.coordinates();
        __align__(16) float state[kDvPerWarp][kQkPerLane];
        load_state_tile(state, access.state_read_base(coord), coord);
        run_recurrent_sequence<Normalize, OutputEffects>(state, access, coord, length);
        store_state_tile(state, access.state_write_base(coord), coord);
    }
}

} // namespace

void launch_recurrent_ragged(const RecurrenceOperands& args, RaggedSegments segments,
                             bool normalize_qk, int recurrent_before,
                             chunked::ChunkIndexEntry* build_index, cudaStream_t stream) {
    const auto heads = HeadMap::of(args.qk_heads, args.value_heads);
    const dim3 grid(args.value_heads, std::min(segments.count, common::kCudaGridYLimit),
                    kStateDim / kBlockDv);
    const dim3 block(common::kWarpSize, kNumWarps);
    const auto dispatch = [&]<class StateT>() {
        if (normalize_qk)
            recurrent_ragged_kernel<true, StateT>
                <<<grid, block, 0, stream>>>(args, segments, heads, recurrent_before, build_index);
        else
            recurrent_ragged_kernel<false, StateT>
                <<<grid, block, 0, stream>>>(args, segments, heads, recurrent_before, build_index);
    };
    if (args.state_dtype == DType::BF16)
        dispatch.template operator()<__nv_bfloat16>();
    else
        dispatch.template operator()<float>();
    CUDA_CHECK(cudaGetLastError());
}

void launch_recurrent_inout(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                            const Tensor& beta, float scale, bool normalize_qk,
                            const Tensor& ssm_state_in, Tensor& ssm_state_out, Tensor& out,
                            cudaStream_t stream, const std::int64_t* source_offset,
                            const std::int64_t* destination_offset) {
    const auto dispatch = [&]<class StateT>() {
        if (normalize_qk) {
            launch_recurrent_direct_fixed<true, StateT>(q, k, v, g, beta, scale, ssm_state_in,
                                                        ssm_state_out, out, stream, source_offset,
                                                        destination_offset);
        } else {
            launch_recurrent_direct_fixed<false, StateT>(q, k, v, g, beta, scale, ssm_state_in,
                                                         ssm_state_out, out, stream, source_offset,
                                                         destination_offset);
        }
    };
    if (ssm_state_out.dtype == DType::BF16)
        dispatch.template operator()<__nv_bfloat16>();
    else
        dispatch.template operator()<float>();
}

void launch_recurrent_batch_update(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& g, const Tensor& beta, float scale,
                                   bool normalize_qk, ConstStateFieldView source_state,
                                   StateFieldView destination_state, const Tensor& valid_columns,
                                   Tensor& out, cudaStream_t stream) {
    const auto dispatch = [&]<class StateT>() {
        if (normalize_qk) {
            launch_recurrent_batch_update_fixed<true, StateT>(q, k, v, g, beta, scale, source_state,
                                                              destination_state, valid_columns, out,
                                                              stream);
        } else {
            launch_recurrent_batch_update_fixed<false, StateT>(q, k, v, g, beta, scale,
                                                               source_state, destination_state,
                                                               valid_columns, out, stream);
        }
    };
    if (destination_state.field.tensor.dtype == DType::BF16)
        dispatch.template operator()<__nv_bfloat16>();
    else
        dispatch.template operator()<float>();
}

} // namespace ninfer::ops::detail::gated_delta_net
