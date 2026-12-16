#include "ops/softmax_attention/qsa/prepare/v100/launch_i4.h"

#include "core/device.h"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/host/operands.h"
#include "ops/kv_cache/v100/rht_int4.cuh"
#include "ops/softmax_attention/qsa/geometry.h"
#include "ops/softmax_attention/qsa/prepare/kernel.cuh"

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail::qsa {
namespace {

__device__ __forceinline__ void store_i4_g32_strided(const float (&vals)[8], std::uint8_t* codes,
                                                     std::uint8_t* scales, int lane) {
    constexpr unsigned FullMask = 0xffffffffu;
    std::uint32_t out_word      = 0u;
    __half out_scale            = __ushort_as_half(0);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float absmax   = common::warp_max(fabsf(vals[r]), FullMask);
        const auto qsc       = kv::int4_fp16_scale(absmax);
        const unsigned u     = kv::int4_quant_u4(vals[r], qsc.inverse_scale);
        const unsigned hi_u  = __shfl_down_sync(FullMask, u, 4);
        const unsigned byte  = u | (hi_u << 4);
        const unsigned b1    = __shfl_down_sync(FullMask, byte, 1);
        const unsigned b2    = __shfl_down_sync(FullMask, byte, 2);
        const unsigned b3    = __shfl_down_sync(FullMask, byte, 3);
        const unsigned word  = byte | (b1 << 8) | (b2 << 16) | (b3 << 24);
        const unsigned w_sel = __shfl_sync(FullMask, word, (lane & 3) << 3);
        if ((lane >> 2) == r) out_word = w_sel;
        if (lane == r) out_scale = qsc.scale;
    }
    if (reinterpret_cast<std::uintptr_t>(codes) % 4 == 0) {
        reinterpret_cast<std::uint32_t*>(codes)[lane] = out_word;
    } else {
        codes[lane * 4 + 0] = static_cast<std::uint8_t>(out_word);
        codes[lane * 4 + 1] = static_cast<std::uint8_t>(out_word >> 8);
        codes[lane * 4 + 2] = static_cast<std::uint8_t>(out_word >> 16);
        codes[lane * 4 + 3] = static_cast<std::uint8_t>(out_word >> 24);
    }
    if (lane < 8) reinterpret_cast<__half*>(scales)[lane] = out_scale;
}

template <int KvHeads>
__device__ __forceinline__ void prepare_kv_i4(const PrepareArguments& a, int head, int t, int b,
                                              int lane, float2 sc) {
    const auto m          = t + std::int64_t(b) * a.tokens;
    const int p           = a.positions[m];
    const auto page       = a.tables[p / 64 + std::int64_t(a.table_rows[b]) * a.table_stride];
    auto* key             = a.keys.at(p % 64, head, page);
    auto* value           = a.values.at(p % 64, head, page);
    auto* key_scales      = a.key_scales.at(p % 64, head, page);
    auto* value_scales    = a.value_scales.at(p % 64, head, page);
    const auto* raw_key   = a.k + (m * KvHeads + head) * 256;
    const auto* raw_value = a.v + (m * KvHeads + head) * 256;

    float values[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) values[j] = __bfloat162float(raw_key[lane + 32 * j]);
    norm_rotate<256>(values, a.wk, a.epsilon, sc, lane);
    kv::rht_d256_forward_inplace(values, lane);
    store_i4_g32_strided(values, key, key_scales, lane);

#pragma unroll
    for (int j = 0; j < 8; ++j) values[j] = __bfloat162float(raw_value[lane + 32 * j]);
    kv::rht_d256_forward_inplace(values, lane);
    store_i4_g32_strided(values, value, value_scales, lane);
}

template <bool BoundedPhase, bool VectorWeights, bool TokenMajor, int QueryHeads, int KvHeads,
          int Warps = 4>
__global__ __launch_bounds__(Warps * 32) void prepare_i4_kernel(
    const __grid_constant__ PrepareArguments a) {
    using Geometry  = PrepareGeometry<QueryHeads, KvHeads, Warps>;
    const int t     = a.token_begin + (TokenMajor ? blockIdx.x / Geometry::groups : blockIdx.x);
    const int b     = a.row_begin + blockIdx.y;
    const int lane  = threadIdx.x % 32;
    const int group = TokenMajor ? blockIdx.x % Geometry::groups : blockIdx.z;
    const int task  = group * Warps + threadIdx.x / 32;
    const auto m    = t + std::int64_t(b) * a.tokens;
    const bool live = t < a.valid[b];
    __shared__ float2 coefficients[32];
    const bool current_coefficients = group * Warps < Geometry::raw_task;
    if (live && current_coefficients && threadIdx.x < 32)
        coefficients[lane] = prepare_sincos<BoundedPhase>(
            a.frequency[lane], coordinate<false>(a, t, b, lane % 3));
    __syncthreads();
    if constexpr (QueryHeads > 0) {
        if (task < QueryHeads) {
            const auto offset = (m * QueryHeads + task) * 256;
            vector_head<256, VectorWeights>(a.q + offset, a.wq, a.out_q + offset, a.epsilon,
                                            coefficients, lane, live);
            return;
        }
        if (task < Geometry::key_task) {
            const auto offset = (m * 4 + task - QueryHeads) * 128;
            vector_head<128, VectorWeights>(a.iq + offset, a.wiq, a.out_iq + offset, a.epsilon,
                                            coefficients, lane, live);
            return;
        }
    }
    if (live && task < Geometry::raw_task) {
        prepare_kv_i4<KvHeads>(a, task - Geometry::key_task, t, b, lane, coefficients[lane]);
    } else if (task == Geometry::raw_task) {
        if (live) prepare_pool<BoundedPhase, false>(a, t, b, lane, m);
        if (a.after_raw.data) {
            if (a.live_rows && !a.live_rows[b]) return;
            const int valid            = a.valid[b];
            const int base             = valid ? a.positions[std::int64_t(b) * a.tokens] : 0;
            const int first_completion = 3 - (base % 4);
            if (t == (first_completion < valid ? first_completion : 0))
                update_tail<false>(a, b, lane, base, valid);
        } else if (live) {
            const int record = a.offsets[b] + t;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                *a.raw_records.at(lane + 32 * j, record, b) = a.ik[m * 128 + lane + 32 * j];
            if (lane < 3)
                *a.rope_records.at(lane, record, b) = coordinate<false>(a, t, b, lane);
        }
    }
}

template <bool BoundedPhase, bool VectorWeights, bool TokenMajor, int QueryHeads, int KvHeads,
          bool SingleSegment, int Warps = 4>
__global__ __launch_bounds__(Warps * 32) void prepare_ragged_i4_kernel(
    const __grid_constant__ RaggedPrepareArguments a) {
    using Geometry  = PrepareGeometry<QueryHeads, KvHeads, Warps>;
    const int t     = a.token_begin + (TokenMajor ? blockIdx.x / Geometry::groups : blockIdx.x);
    const int lane  = threadIdx.x % 32;
    const int group = TokenMajor ? blockIdx.x % Geometry::groups : blockIdx.z;
    const int task  = group * Warps + threadIdx.x / 32;
    const auto m    = std::int64_t(t);
    __shared__ float2 coefficients[32];
    const bool current_coefficients = group * Warps < Geometry::raw_task;
    if (current_coefficients && threadIdx.x < 32)
        coefficients[lane] =
            prepare_sincos<BoundedPhase>(a.frequency[lane], coordinate<true>(a, t, 0, lane % 3));
    __syncthreads();
    if constexpr (QueryHeads > 0) {
        if (task < QueryHeads) {
            const auto offset = (m * QueryHeads + task) * 256;
            vector_head<256, VectorWeights>(a.q + offset, a.wq, a.out_q + offset, a.epsilon,
                                            coefficients, lane, true);
            return;
        }
        if (task < Geometry::key_task) {
            const auto offset = (m * 4 + task - QueryHeads) * 128;
            vector_head<128, VectorWeights>(a.iq + offset, a.wiq, a.out_iq + offset, a.epsilon,
                                            coefficients, lane, true);
            return;
        }
    }
    if (task < Geometry::raw_task) {
        PrepareArguments token = a;
        if constexpr (!SingleSegment) token.table_rows += a.token_to_seq[t];
        prepare_kv_i4<KvHeads>(token, task - Geometry::key_task, t, 0, lane, coefficients[lane]);
    } else if (task == Geometry::raw_task) {
        prepare_ragged_pool<BoundedPhase, SingleSegment>(a, t, lane);
    }
}

template <class T>
PrepareColumns<T> prepare_columns(const Tensor& t) {
    return {static_cast<T*>(t.data), t.nb[1] / std::int64_t(sizeof(T)),
            t.nb[2] / std::int64_t(sizeof(T))};
}

template <class T>
PreparePage<T> prepare_page(const PagedPlaneView& t) {
    return {static_cast<T*>(t.data()), std::int64_t(t.row_stride_bytes() / sizeof(T)),
            std::int64_t(t.head_stride_bytes() / sizeof(T))};
}

template <class T>
PrepareState<const T> prepare_state(const ConstStateFieldView& view) {
    return {common::operand::state_field_base<const T>(view),
            static_cast<const std::int64_t*>(view.records.byte_offsets.data),
            view.field.tensor.shape[0]};
}

template <class T>
PrepareState<T> prepare_destination(const StateFieldView& v) {
    return {common::operand::state_field_base<T>(v),
            static_cast<const std::int64_t*>(v.records.byte_offsets.data), v.field.tensor.shape[0]};
}

template <bool Ragged>
PrepareArguments make_prepare_args(const QsaKvProjectionView& p,
                                   const QsaKvPrepareParameters& params, const QsaBatchView& batch,
                                   const Tensor& rope, const ConstQsaTailStateView& before,
                                   QsaCacheView cache, QsaRawRecordWriteView records) {
    const auto bf  = [](const Tensor& t) { return static_cast<const __nv_bfloat16*>(t.data); };
    const auto i32 = [](const Tensor& t) { return static_cast<const std::int32_t*>(t.data); };
    PrepareArguments a{
        nullptr,
        bf(p.key),
        bf(p.value),
        nullptr,
        bf(p.index_key),
        nullptr,
        bf(params.key_norm),
        nullptr,
        bf(params.index_key_norm),
        nullptr,
        nullptr,
        i32(batch.positions),
        i32(rope),
        i32(batch.valid_columns),
        i32(batch.table_rows),
        i32(records.offsets),
        static_cast<const std::int64_t*>(cache.main.k_pages.records.page_offsets.data),
        cache.main.k_pages.records.page_offsets.nb[1] / 8,
        prepare_state<__nv_bfloat16>(before.raw_keys),
        prepare_state<std::int32_t>(before.first_rope),
        prepare_columns<__nv_bfloat16>(records.raw_keys),
        prepare_columns<std::int32_t>(records.rope_positions),
        prepare_page<__nv_bfloat16>(cache.index.keys),
        prepare_page<std::uint8_t>(cache.main.k_pages),
        prepare_page<std::uint8_t>(cache.main.v_pages),
        prepare_page<std::uint8_t>(cache.main.k_scale_pages),
        prepare_page<std::uint8_t>(cache.main.v_scale_pages),
        p.key.ne[2],
        p.key.ne[3],
        rope.ne[1],
        p.key.ne[1],
        params.rms_epsilon,
        {}};
    if constexpr (Ragged) {
        a.rope_axis_stride = rope.nb[1] / std::int64_t(sizeof(std::int32_t));
        a.rope_row_stride  = rope.nb[2] / std::int64_t(sizeof(std::int32_t));
    }
    static const auto default_frequency = [] {
        std::array<double, 32> result{};
        for (int i = 0; i < 32; ++i) result[i] = std::pow(1e7, -double(i) / 32);
        return result;
    }();
    for (int i = 0; i < 32; ++i)
        a.frequency[i] = params.rope_theta == 1e7F
                             ? default_frequency[i]
                             : std::pow(double(params.rope_theta), -double(i) / 32);
    return a;
}

struct PreparePlanI4 {
    bool token_major, bounded_phase, vector_weights;
    int warps;
    bool single_segment = false;
};

PreparePlanI4 select_plan_i4(const PrepareArguments& args, float theta, int query_heads) {
    const auto columns        = std::int64_t(args.tokens) * args.batch;
    const bool queries        = query_heads > 0;
    const bool token_major    = !queries || columns <= 320;
    const bool bounded_phase  = theta >= 1;
    const bool vector_weights = queries && common::operand::aligned(args.wq, 16) &&
                                common::operand::aligned(args.wiq, 8);
    const bool wide = query_heads == 16 && columns >= 256 && bounded_phase && vector_weights;
    return {wide || token_major, bounded_phase, vector_weights, wide ? 8 : 4};
}

template <bool BoundedPhase, bool VectorWeights, int QueryHeads, int KvHeads, bool Ragged>
void submit_i4(const PrepareInput<Ragged>& args, PreparePlanI4 plan, cudaStream_t stream) {
    const auto launch = [&]<bool TokenMajor, int Warps = 4>() {
        constexpr int groups      = PrepareGeometry<QueryHeads, KvHeads, Warps>::groups;
        constexpr int token_limit = TokenMajor ? INT_MAX / groups : INT_MAX;
        for (std::int64_t row = 0; row < args.batch; row += 65535) {
            for (std::int64_t token = 0; token < args.tokens; token += token_limit) {
                auto window        = args;
                window.row_begin   = static_cast<int>(row);
                window.token_begin = static_cast<int>(token);
                const auto rows    = std::min(65535, args.batch - window.row_begin);
                const auto tokens  = std::min(token_limit, args.tokens - window.token_begin);
                const dim3 grid(TokenMajor ? tokens * groups : tokens, rows,
                                TokenMajor ? 1 : groups);
                if constexpr (Ragged) {
                    if (plan.single_segment)
                        prepare_ragged_i4_kernel<BoundedPhase, VectorWeights, TokenMajor,
                                                 QueryHeads, KvHeads, true, Warps>
                            <<<grid, Warps * 32, 0, stream>>>(window);
                    else
                        prepare_ragged_i4_kernel<BoundedPhase, VectorWeights, TokenMajor,
                                                 QueryHeads, KvHeads, false, Warps>
                            <<<grid, Warps * 32, 0, stream>>>(window);
                } else {
                    prepare_i4_kernel<BoundedPhase, VectorWeights, TokenMajor, QueryHeads, KvHeads,
                                      Warps><<<grid, Warps * 32, 0, stream>>>(window);
                }
            }
        }
    };
    if constexpr (QueryHeads == 16 && BoundedPhase && VectorWeights) {
        if (plan.warps == 8) {
            launch.template operator()<true, 8>();
            return;
        }
    }
    if (plan.token_major)
        launch.template operator()<true>();
    else
        launch.template operator()<false>();
}

template <bool Queries, bool Ragged>
void dispatch_i4(const PrepareInput<Ragged>& args, PreparePlanI4 plan, int query_heads,
                 cudaStream_t stream) {
    const auto run = [&]<int Q, int K>() {
        if (plan.bounded_phase) {
            if constexpr (Q > 0) {
                if (plan.vector_weights)
                    submit_i4<true, true, Q, K, Ragged>(args, plan, stream);
                else
                    submit_i4<true, false, Q, K, Ragged>(args, plan, stream);
            } else {
                submit_i4<true, false, 0, K, Ragged>(args, plan, stream);
            }
        } else {
            if constexpr (Q > 0) {
                if (plan.vector_weights)
                    submit_i4<false, true, Q, K, Ragged>(args, plan, stream);
                else
                    submit_i4<false, false, Q, K, Ragged>(args, plan, stream);
            } else {
                submit_i4<false, false, 0, K, Ragged>(args, plan, stream);
            }
        }
    };
    if constexpr (Queries) {
        if (query_heads == 16 && args.kv_heads == 2)
            run.template operator()<16, 2>();
        else
            throw std::invalid_argument("qsa_prepare_i4: only Q=16/KV=2 supported on V100");
    } else {
        if (args.kv_heads == 2)
            run.template operator()<0, 2>();
        else
            throw std::invalid_argument("qsa_prepare_kv_i4: only KV=2 supported on V100");
    }
    CUDA_CHECK(cudaGetLastError());
}

template <class T>
struct TailDestI4 {
    T* data;
    const std::int64_t* offsets;

    __device__ T* at(int segment) const {
        return reinterpret_cast<T*>(reinterpret_cast<std::uint8_t*>(data) + offsets[segment]);
    }
};

struct PrepareTailArgsI4 {
    PrepareState<const std::uint16_t> before_raw;
    PrepareState<const int> before_rope;
    TailDestI4<std::uint16_t> after_raw;
    TailDestI4<int> after_rope;
    const std::uint16_t* index_key;
    const int *positions, *rope, *cu_seqlens, *seq_lengths;
    std::int64_t axis_stride;
    int axes;
};

template <class Word>
__global__ void qsa_prepare_tail_update_i4_kernel(const __grid_constant__ PrepareTailArgsI4 a) {
    const int s         = blockIdx.x;
    const int lane      = threadIdx.x;
    const int c         = lane * (sizeof(Word) / 2);
    const int seg_begin = a.cu_seqlens[s], base = a.positions[seg_begin];
    const int frontier = base + a.seq_lengths[s], r = frontier % 4, begin = frontier - r;
    Word words[3]{};
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        if (j < r) {
            const auto* source =
                begin + j < base
                    ? a.before_raw.at(c, j, s)
                    : a.index_key + (std::int64_t(seg_begin) + begin + j - base) * 128 + c;
            words[j] = *reinterpret_cast<const Word*>(source);
        }
    }
    int rho = 0;
    if (lane < 3 && r != 0)
        rho = begin < base ? *a.before_rope.at(lane, 0, s)
                           : a.rope[std::int64_t(seg_begin) + begin - base +
                                    a.axis_stride * (a.axes == 1 ? 0 : lane)];
    auto* raw = a.after_raw.at(s);
#pragma unroll
    for (int j = 0; j < 3; ++j) *reinterpret_cast<Word*>(raw + j * 128 + c) = words[j];
    if (lane < 3) a.after_rope.at(s)[lane] = rho;
}

bool pair_aligned_i4(const ConstStateFieldView& field) {
    return field.field.tensor.region.alignment % 4 == 0 &&
           common::operand::aligned(common::operand::state_field_base<const std::byte>(field), 4);
}

void launch_tail_update_i4(const QsaKvProjectionView& p, const QsaRaggedBatchView& batch,
                           const Tensor& rope, const ConstQsaTailStateView& before,
                           QsaTailStateView after, CudaExecutionView execution) {
    const auto i32  = [](const Tensor& t) { return static_cast<const int*>(t.data); };
    const auto i64  = [](const Tensor& t) { return static_cast<const std::int64_t*>(t.data); };
    const auto& seq = batch.ragged;
    PrepareTailArgsI4 a{prepare_state<std::uint16_t>(before.raw_keys),
                        prepare_state<int>(before.first_rope),
                        {common::operand::state_field_base<std::uint16_t>(after.raw_keys),
                         i64(after.raw_keys.records.byte_offsets)},
                        {common::operand::state_field_base<int>(after.first_rope),
                         i64(after.first_rope.records.byte_offsets)},
                        static_cast<const std::uint16_t*>(p.index_key.data),
                        i32(batch.positions),
                        i32(rope),
                        i32(seq.cu_seqlens),
                        i32(seq.seq_lengths),
                        rope.nb[1] / 4,
                        rope.ne[1]};
    const bool paired = pair_aligned_i4(before.raw_keys) && pair_aligned_i4(after.raw_keys) &&
                        common::operand::aligned(p.index_key.data, 4);
    const int rows = seq.num_seqs();
    if (paired)
        qsa_prepare_tail_update_i4_kernel<std::uint32_t><<<rows, 64, 0, execution.stream()>>>(a);
    else
        qsa_prepare_tail_update_i4_kernel<std::uint16_t><<<rows, 128, 0, execution.stream()>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

RaggedPrepareArguments make_ragged_args(const QsaKvProjectionView& p,
                                        const QsaKvPrepareParameters& params,
                                        const QsaRaggedBatchView& batch, const Tensor& rope,
                                        const ConstQsaTailStateView& before, QsaCacheView cache) {
    return {make_prepare_args<true>(p, params, {batch.positions, {}, batch.table_rows}, rope,
                                    before, cache, {}),
            static_cast<const int*>(batch.ragged.token_to_seq.data),
            static_cast<const int*>(batch.ragged.cu_seqlens.data)};
}

} // namespace

void launch_prepare_i4(const QsaProjectionView& projected, const QsaPrepareParameters& parameters,
                       const QsaBatchView& batch, const Tensor& rope_positions,
                       const ConstQsaTailStateView& before, QsaCacheView cache,
                       QsaRawRecordWriteView records, Tensor& query, Tensor& index_query,
                       CudaExecutionView execution, const QsaTailStateView* after,
                       const Tensor& live_rows) {
    auto args =
        make_prepare_args<false>({projected.key, projected.value, projected.index_key},
                                 parameters.kv, batch, rope_positions, before, cache, records);
    args.q      = static_cast<const __nv_bfloat16*>(projected.query.data);
    args.iq     = static_cast<const __nv_bfloat16*>(projected.index_query.data);
    args.wq     = static_cast<const __nv_bfloat16*>(parameters.query_norm.data);
    args.wiq    = static_cast<const __nv_bfloat16*>(parameters.index_query_norm.data);
    args.out_q  = static_cast<__nv_bfloat16*>(query.data);
    args.out_iq = static_cast<__nv_bfloat16*>(index_query.data);
    if (after) {
        args.live_rows  = static_cast<const int*>(live_rows.data);
        args.after_raw  = prepare_destination<__nv_bfloat16>(after->raw_keys);
        args.after_rope = prepare_destination<int>(after->first_rope);
    }
    dispatch_i4<true, false>(args,
                             select_plan_i4(args, parameters.kv.rope_theta, projected.query.ne[1]),
                             projected.query.ne[1], execution.stream());
}

void launch_prepare_kv_i4(const QsaKvProjectionView& projected,
                          const QsaKvPrepareParameters& parameters, const QsaBatchView& batch,
                          const Tensor& rope_positions, const ConstQsaTailStateView& before,
                          QsaCacheView cache, QsaRawRecordWriteView records,
                          CudaExecutionView execution, const QsaTailStateView* after,
                          const Tensor& live_rows) {
    auto args = make_prepare_args<false>(projected, parameters, batch, rope_positions, before,
                                         cache, records);
    if (after) {
        args.live_rows  = static_cast<const int*>(live_rows.data);
        args.after_raw  = prepare_destination<__nv_bfloat16>(after->raw_keys);
        args.after_rope = prepare_destination<int>(after->first_rope);
    }
    dispatch_i4<false, false>(args, select_plan_i4(args, parameters.rope_theta, 0), 0,
                              execution.stream());
}

void launch_prepare_update_i4(const QsaProjectionView& p, const QsaPrepareParameters& params,
                              const QsaRaggedBatchView& batch, const Tensor& rope,
                              const ConstQsaTailStateView& before, QsaCacheView cache,
                              QsaTailStateView after, Tensor& query, Tensor& index_query,
                              CudaExecutionView execution) {
    const QsaKvProjectionView kv{p.key, p.value, p.index_key};
    auto args           = make_ragged_args(kv, params.kv, batch, rope, before, cache);
    args.q              = static_cast<const __nv_bfloat16*>(p.query.data);
    args.iq             = static_cast<const __nv_bfloat16*>(p.index_query.data);
    args.wq             = static_cast<const __nv_bfloat16*>(params.query_norm.data);
    args.wiq            = static_cast<const __nv_bfloat16*>(params.index_query_norm.data);
    args.out_q          = static_cast<__nv_bfloat16*>(query.data);
    args.out_iq         = static_cast<__nv_bfloat16*>(index_query.data);
    auto plan           = select_plan_i4(args, params.kv.rope_theta, p.query.ne[1]);
    plan.single_segment = batch.ragged.num_seqs() == 1;
    dispatch_i4<true, true>(args, plan, p.query.ne[1], execution.stream());
    launch_tail_update_i4(kv, batch, rope, before, after, execution);
}

void launch_prepare_kv_update_i4(const QsaKvProjectionView& p, const QsaKvPrepareParameters& params,
                                 const QsaRaggedBatchView& batch, const Tensor& rope,
                                 const ConstQsaTailStateView& before, QsaCacheView cache,
                                 QsaTailStateView after, CudaExecutionView execution) {
    const auto args     = make_ragged_args(p, params, batch, rope, before, cache);
    auto plan           = select_plan_i4(args, params.rope_theta, 0);
    plan.single_segment = batch.ragged.num_seqs() == 1;
    dispatch_i4<false, true>(args, plan, 0, execution.stream());
    launch_tail_update_i4(p, batch, rope, before, after, execution);
}

} // namespace ninfer::ops::detail::qsa
