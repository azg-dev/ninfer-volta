#include "models/qwen4/execution/gdn.h"
#include "models/qwen4/execution/workspace.h"
#include "ninfer/ops/causal_conv1d_silu.h"
#include "ninfer/ops/gdn_control.h"
#include "ninfer/ops/gdn_input_conv.h"
#include "ninfer/ops/gated_delta_net.h"
#include "ninfer/ops/gated_rmsnorm_linear.h"
#include "ninfer/ops/linear_split.h"

#include <cmath>

namespace ninfer::models::qwen4::execution {

void gdn(const Tensor& input, const GdnConfig& c, const GdnParameters& p, const BatchView& batch,
         const LinearAttentionStateView& states, std::uint32_t layer, const StateUpdate& update,
         float epsilon, Tensor& output, MemoryArena& arena, CudaExecutionView cuda) {
    const auto kd = dimension(c.key_dim), vd = dimension(c.value_dim);
    const auto kh = dimension(c.key_heads), vh = dimension(c.value_heads);
    const auto kw = dimension(c.key_width()), vw = dimension(c.value_width());
    const float scale    = static_cast<float>(1.0 / std::sqrt(double(c.key_dim)));
    auto scope           = arena.scope();
    const auto m         = batch.tokens * batch.batch;
    const auto* sequence = std::get_if<SequenceState>(&update);
    const auto* packed   = std::get_if<PackedPrefillState>(&update);
    Tensor z_buf, recurrent_buf;
    if (sequence || packed) {
        z_buf         = arena.alloc(DType::BF16, {vw, m});
        recurrent_buf = arena.alloc(DType::BF16, {vw, m});
        {
            auto inner = arena.scope();
            auto g     = arena.alloc(DType::FP32, {vh, m});
            auto beta  = arena.alloc(DType::FP32, {vh, m});
            {
                auto scratch = arena.scope();
                ops::gdn_control_proj(input, p.control, p.a_log, p.dt_bias, {g, beta}, arena, cuda);
            }
            auto query = arena.alloc(DType::BF16, {kd, kh, m});
            auto key   = arena.alloc(DType::BF16, {kd, kh, m});
            auto value = arena.alloc(DType::BF16, {vd, vh, m});
            auto q     = query.view({kw, m});
            auto k     = key.view({kw, m});
            auto v     = value.view({vw, m});
            {
                auto conv_scope = arena.scope();
                auto qkv        = arena.alloc(DType::BF16, {dimension(c.conv_channels()), m});
                {
                    auto scratch = arena.scope();
                    const std::array outputs{qkv, z_buf};
                    ops::linear_split(input, p.input, outputs, arena, cuda);
                }
                if (packed) {
                    const auto before = states.layer_view(layer, batch.source_offsets);
                    const auto after  = states.layer_view(layer, batch.destination_offsets);
                    ops::causal_conv1d_silu_split(qkv, p.convolution, packed->ragged, before.conv,
                                                  after.conv, q, k, v, cuda);
                } else {
                    auto before = states.conv_tensor(layer, sequence->source);
                    auto after  = states.conv_tensor(layer, sequence->destination);
                    ops::causal_conv1d_silu_split(qkv, p.convolution, before, after, q, k, v, cuda);
                }
            }
            auto recurrent = recurrent_buf.view({vd, vh, m});
            auto scratch   = arena.scope();
            if (packed) {
                const auto before = states.layer_view(layer, batch.source_offsets);
                const auto after  = states.layer_view(layer, batch.destination_offsets);
                ops::gated_delta_net(query, key, value, g, beta, scale, true, packed->ragged, arena,
                                     before.recurrent, after.recurrent, recurrent, cuda);
            } else {
                auto initial = states.recurrent_tensor(layer, sequence->source);
                auto final   = states.recurrent_tensor(layer, sequence->destination);
                ops::gated_delta_net(query, key, value, g, beta, scale, true, arena, initial, final,
                                     recurrent, cuda);
            }
        }
    } else if (const auto* record = std::get_if<VerifyRecords>(&update)) {
        auto b             = workspace::gdn(arena, c, m, false);
        z_buf              = b.z;
        recurrent_buf      = b.recurrent;
        auto state         = states.layer_view(layer, batch.source_offsets);
        const auto records = record->gdn.layer(layer, batch.batch);
        const auto t       = batch.tokens;
        auto q             = b.query.view({kd, kh, t, batch.batch});
        auto k             = b.key.view({kd, kh, t, batch.batch});
        auto v             = b.value.view({vd, vh, t, batch.batch});
        auto z             = b.z.view({vw, t, batch.batch});
        {
            auto scratch = arena.scope();
            ops::gdn_input_proj_conv_control(
                input.view({input.ne[0], t, batch.batch}), p.input, p.convolution, state.conv,
                records.conv, batch.valid_columns,
                {q.view({kw, t, batch.batch}), k.view({kw, t, batch.batch}),
                 v.view({vw, t, batch.batch}), z},
                {p.control, p.a_log, p.dt_bias, {b.g, b.beta}}, arena, cuda);
        }
        auto recurrent = b.recurrent.view({vd, vh, t, batch.batch});
        ops::gated_delta_net_replay_record(
            q, k, v, b.g.view({vh, t, batch.batch}), b.beta.view({vh, t, batch.batch}), scale,
            state.recurrent, batch.valid_columns, records.recurrence, recurrent, cuda);
    } else {
        auto b        = workspace::gdn(arena, c, m, false);
        z_buf         = b.z;
        recurrent_buf = b.recurrent;
        auto before   = states.layer_view(layer, batch.source_offsets);
        auto after    = states.layer_view(layer, batch.destination_offsets);
        auto q        = b.query.view({kd, kh, 1, batch.batch});
        auto k        = b.key.view({kd, kh, 1, batch.batch});
        auto v        = b.value.view({vd, vh, 1, batch.batch});
        auto z        = b.z.view({vw, 1, batch.batch});
        {
            auto scratch = arena.scope();
            ops::gdn_input_proj_conv_control(
                input.view({input.ne[0], 1, batch.batch}), p.input, p.convolution, before.conv,
                after.conv, batch.valid_columns,
                {q.view({kw, 1, batch.batch}), k.view({kw, 1, batch.batch}),
                 v.view({vw, 1, batch.batch}), z},
                {p.control, p.a_log, p.dt_bias, {b.g, b.beta}}, arena, cuda);
        }
        auto recurrent = b.recurrent.view({vd, vh, 1, batch.batch});
        ops::gated_delta_net_batch_update(
            q, k, v, b.g.view({vh, 1, batch.batch}), b.beta.view({vh, 1, batch.batch}), scale, true,
            before.recurrent, after.recurrent, batch.valid_columns, recurrent, cuda);
    }
    const auto gate_type = c.output_gate_type == GdnOutputGate::Sigmoid
                               ? ops::GatedRmsNormGate::Sigmoid
                               : ops::GatedRmsNormGate::SiLU;
    ops::gated_rmsnorm_linear(recurrent_buf.view({vd, vh, m}), p.norm, z_buf.view({vd, vh, m}),
                              epsilon, gate_type, p.output.weight, output, p.output.policy, arena,
                              cuda);
}

} // namespace ninfer::models::qwen4::execution
