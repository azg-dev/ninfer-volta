#include "models/qwen4/load.h"

#include "models/common/bindings.h"
#include "core/nf4.h"
#include "core/platform.h"
#include "models/qwen4/ple/placement.h"
#if NINFER_TARGET_V100
#    include "ninfer/ops/volta_fused.h"
#    include <unordered_set>
#endif

namespace ninfer::models::qwen4 {

ResolvedLoadPlan::ResolvedLoadPlan(const artifact::Reader& reader,
                                   std::shared_ptr<const ModelDefinition> definition,
                                   artifact::MaterializationPlan materialization,
                                   std::vector<Device> devices, std::vector<Device> bank_devices,
                                   std::shared_ptr<const ple::disk::Table> ple)
    : reader_(&reader), definition_(std::move(definition)),
      materialization_(std::move(materialization)), devices_(std::move(devices)),
      bank_devices_(std::move(bank_devices)), disk_ple_(std::move(ple)),
      rank_(plan_single_rank(*definition_)) {}

const ple::disk::Table& ResolvedLoadPlan::disk_ple_table() {
    if (rank_.ple_placement != ple::Placement::Disk)
        throw std::logic_error("load plan does not use Disk PLE");
    if (!disk_ple_)
        disk_ple_ =
            std::make_shared<const ple::disk::Table>(*reader_, definition_->ple_parameters());
    return *disk_ple_;
}

ResolvedLoadPlan resolve_load(const artifact::Reader& reader,
                              std::shared_ptr<const ModelDefinition> definition, Device cuda,
                              std::optional<Device> main_experts,
                              std::optional<ple::Placement> placement,
                              std::shared_ptr<const ple::disk::Table> table,
                              const artifact::Reader* external_ple) {
    if (!definition || definition->artifact_id() != reader.artifact_id())
        throw artifact::ArtifactError("model definition belongs to another artifact");
    if (!definition->config().text.ple)
        placement.reset();
    else if (!placement)
        throw artifact::ArtifactError("missing local Qwen4 PLE placement");
    if (placement) definition->ple_parameters().require_placement(*placement);
    if (placement == ple::Placement::Host) {
        ple::require_host_placement();
        const auto& params = definition->ple_parameters();
        if (params.row.bf16() &&
            (!external_ple || !params.external_artifact_id ||
             external_ple->artifact_id() != *params.external_artifact_id))
            throw artifact::ArtifactError("BF16 PLE requires its matching external table reader");
    }
    const auto expert_device = main_experts.value_or(cuda);
    if (cuda.type() != DeviceType::CUDA ||
        (expert_device != cuda && expert_device != Device::cpu()))
        throw artifact::ArtifactError("weight placement requires the selected GPU or CPU");
    std::vector<Device> devices(definition->weight_data().size(), cuda);
    std::vector<Device> banks(definition->expert_banks().size(), cuda);
    for (const auto& layer : definition->weights().text.layers) {
        if (!std::holds_alternative<MoeWeights>(layer.ffn)) continue;
        const auto& w = std::get<MoeWeights>(layer.ffn);
        for (const auto id : {w.gate, w.up, w.down}) devices[id.index] = expert_device;
        banks[w.bank.index] = expert_device;
    }
    std::vector<artifact::PlacementRequest> requests;
    for (std::size_t i = 0; i < devices.size(); ++i)
        for (const auto& part : definition->parameter({i}).binding.parts)
            requests.push_back({part.object, devices[i],
                                devices[i] == Device::cpu() ? artifact::HostAccess::CudaTransfer
                                                            : artifact::HostAccess::CpuOnly});
    std::vector<std::size_t> device_ple;
    if (placement == ple::Placement::Device) {
        for (const auto& shard : definition->ple_parameters().shards) {
            device_ple.push_back(requests.size());
            requests.push_back({shard.object, cuda, artifact::HostAccess::CpuOnly});
        }
    }
    auto storage = artifact::plan_materialization(reader, requests);
    ResolvedLoadPlan out(reader, std::move(definition), std::move(storage), std::move(devices),
                         std::move(banks), std::move(table));
    out.external_ple_        = external_ple;
    out.rank_.ple_placement  = placement;
    out.device_ple_requests_ = std::move(device_ple);
    return out;
}

ResolvedLoadPlan resolve_rank_load(const artifact::Reader& reader,
                                   std::shared_ptr<const ModelDefinition> definition, RankPlan rank,
                                   Device device, const artifact::Reader* external_ple) {
    if (rank.size == 1)
        return resolve_load(reader, std::move(definition), device, {}, rank.ple_placement, {},
                            external_ple);
    if (!definition || definition->artifact_id() != reader.artifact_id())
        throw artifact::ArtifactError("rank definition belongs to another artifact");
    if (definition->config().text.ple)
        definition->ple_parameters().require_placement(ple::Placement::Device);
    if (definition->config().draft)
        throw std::invalid_argument("Qwen4 DFlash2 requires a single GPU");
    if (definition->config().text.ple && rank.ple_placement != ple::Placement::Device)
        throw artifact::ArtifactError("distributed Qwen4 requires Device PLE placement");
    auto selection = select_weights(reader, *definition, rank, device);
    auto storage   = artifact::plan_materialization(reader, selection.weights.requests);
    ResolvedLoadPlan out(reader, std::move(definition), std::move(storage), {}, {}, {});
    out.rank_      = std::move(rank);
    out.selection_ = std::move(selection);
    out.parents_.reserve(out.materialization_.tensors.size());
    for (const auto& tensor : out.materialization_.tensors)
        out.parents_.push_back({tensor.geometry, device, nullptr, {}});
    out.descriptions_ =
        bind_selected_weights(out.definition_->weight_data(), out.selection_->weights,
                              out.materialization_.requests, out.parents_);
    return out;
}

std::unique_ptr<ModelShard> materialize_model(ResolvedLoadPlan&& plan, DeviceContext& device,
                                              const StartupObserver* observer) {
    if (!plan.definition_) throw artifact::ArtifactError("load plan was already consumed");
    if (plan.rank_.ple_placement == ple::Placement::Disk) (void)plan.disk_ple_table();
    auto definition         = std::move(plan.definition_);
    auto requests           = std::move(plan.materialization_.requests);
    const auto parent_count = plan.materialization_.tensors.size();
    auto backing            = artifact::materialize(*plan.reader_, std::move(plan.materialization_),
                                                    device.transfer_view(), observer);
    PleTable table;
    if (plan.rank_.ple_placement) {
        switch (*plan.rank_.ple_placement) {
        case ple::Placement::Host: {
            const auto& params = definition->ple_parameters();
            if (params.row.bf16() && !plan.external_ple_)
                throw artifact::ArtifactError("BF16 PLE requires its matching external table reader");
            table.emplace<ple::host::Table>(params.row.bf16() ? *plan.external_ple_ : *plan.reader_,
                                            params);
            break;
        }
        case ple::Placement::Disk:
            table = std::move(plan.disk_ple_);
            break;
        case ple::Placement::Device: {
            const auto& indices =
                plan.selection_ ? plan.selection_->ple : plan.device_ple_requests_;
            DevicePleTable device_table;
            device_table.decode =
                DeviceBuffer(device.device(), indices.size() * sizeof(Nf4Bf16Lut));
            for (std::size_t i = 0; i < indices.size(); ++i) {
                const auto shard_id = plan.rank_.ple_shards.begin + i;
                const auto& shard   = definition->ple_parameters().shards.at(shard_id);
                const auto& p       = backing.parent(requests.at(indices[i]), device.device());
                const auto lut      = make_nf4_bf16_lut(shard.divisor);
                const auto offset   = i * sizeof(lut);
                device_table.decode.copy_from_host(&lut, sizeof(lut), offset);
                device_table.shards.push_back(
                    {{p.data, p.geometry.matrix_scale_offset, device.device()},
                     Tensor(device_table.decode.span().subspan(offset, sizeof(lut)), DType::BF16,
                            {16, 128}),
                     static_cast<std::uint32_t>(shard.row_end - shard.geometry.shape[0]),
                     static_cast<std::uint32_t>(shard.geometry.shape[0])});
            }
            table = std::move(device_table);
            break;
        }
        }
    }
    if (plan.selection_) {
        auto out = std::unique_ptr<ModelShard>(
            new ModelShard(definition, std::move(backing), {}, {}, std::move(table)));
        out->rank_ = std::move(plan.rank_);
        out->local_parents_.reserve(parent_count);
        for (std::size_t i = 0; i < parent_count; ++i)
            out->local_parents_.push_back(out->backing_.parent({i}, device.device()));
        out->bound_ = bind_selected_weights(definition->weight_data(), plan.selection_->weights,
                                            requests, out->local_parents_);
        out->local_banks_         = bind_selected_experts(plan.selection_->weights, requests,
                                                          out->local_parents_, device.device());
        out->expert_descriptions_ = std::move(plan.selection_->weights.expert_descriptions);
        return out;
    }
    std::vector<PendingWeight> pending;
    pending.reserve(definition->weight_data().size());
    for (std::size_t i = 0; i < definition->weight_data().size(); ++i) {
        const auto& description = definition->weight_data()[i];
        pending.push_back(
            {definition->parameter({i}), description.uses, description.source_objects});
    }
    auto bound = resolve_weights(std::move(pending), backing, plan.devices_);
    auto banks = moe::bind_banks(definition->expert_banks(), backing, plan.bank_devices_);
#if NINFER_TARGET_V100
    {
        std::unordered_set<const WeightParent*> excluded;
        auto exclude_id = [&](WeightId id) {
            for (const auto& part : bound.at(id.index).view.parts)
                if (part.parent) excluded.insert(part.parent);
        };
        auto exclude_hc = [&](const HcWeights& hc) {
            exclude_id(hc.down);
            exclude_id(hc.up);
        };
        for (const auto& bw : bound) {
            for (const auto& part : bw.view.parts) {
                if (!part.parent) continue;
                const auto& g = part.parent->geometry;
                if (g.shape.size() != 2 || g.shape[1] == 0) {
                    excluded.insert(part.parent);
                    continue;
                }
                const auto tile_elems = std::uint64_t{32} * g.shape[1];
                if ((part.begin % tile_elems) != 0 || (part.end % tile_elems) != 0)
                    excluded.insert(part.parent);
            }
        }
        const auto& w = definition->weights();
        exclude_id(w.text.embedding);
        exclude_hc(w.text.final_hc);
        for (const auto& layer : w.text.layers) {
            exclude_hc(layer.attention_hc);
            exclude_hc(layer.ffn_hc);
        }
        if (w.mtp) {
            exclude_id(w.mtp->embedding);
            exclude_hc(w.mtp->layer.attention_hc);
            exclude_hc(w.mtp->layer.ffn_hc);
            exclude_hc(w.mtp->final_hc);
        }
        if (w.draft) exclude_id(w.draft->token_embedding);

        std::unordered_set<const WeightParent*> visited;
        auto prepack_parent = [&](const WeightParent* parent, bool paired) {
            if (!parent || parent->device != device.device()) return;
            if (excluded.count(parent) || !visited.insert(parent).second) return;
            auto& mutable_parent = const_cast<WeightParent&>(*parent);
            auto& g              = mutable_parent.geometry;
            if (g.shape.size() != 2) return;
            const auto n = g.shape[0], k = g.shape[1];
            if ((n % (paired ? 64 : 32)) != 0) return;
            Weight wt{};
            wt.device          = mutable_parent.device;
            wt.qtype           = g.format;
            wt.layout          = g.layout;
            wt.n               = static_cast<std::int32_t>(n);
            wt.k               = static_cast<std::int32_t>(k);
            wt.padded_shape[0] = wt.n;
            wt.padded_shape[1] = wt.k;
            wt.qdata           = mutable_parent.data;
            wt.scales          = mutable_parent.data + g.scale_offset;
            if (g.format == QType::FP8_E4M3FN_ROW_BF16 && g.layout == QuantLayout::RowScale &&
                (k % 128) == 0) {
                ops::volta_prepack_fp8_qpn(wt, device.transfer_view());
                g.layout = QuantLayout::VoltaQpn;
            } else if (g.format == QType::Q8_G32_FP16 && g.layout == QuantLayout::RowSplit &&
                       g.padded_columns == k && (k % 128) == 0) {
                ops::volta_prepack_q8_qpn(wt, device.transfer_view());
                g.layout = QuantLayout::VoltaQpn;
            } else if (g.format == QType::Q4_G64_FP16 && g.layout == QuantLayout::RowSplit &&
                       !paired && g.padded_columns == k && (k % 64) == 0) {
                ops::volta_prepack_q4_qpn(wt, device.transfer_view());
                g.layout = QuantLayout::VoltaQpn;
            }
        };
        auto prepack_id = [&](WeightId id, bool paired = false) {
            const auto& view = bound.at(id.index).view;
            if (view.parts.size() != 1) return;
            prepack_parent(view.parts[0].parent, paired);
        };
        auto prepack_block = [&](const BlockWeights& blk) {
            if (const auto* gdn = std::get_if<GdnWeights>(&blk.mixer)) {
                prepack_id(gdn->query);
                prepack_id(gdn->key);
                prepack_id(gdn->value);
                prepack_id(gdn->z);
                prepack_id(gdn->output);
            } else {
                const auto& qsa = std::get<QsaWeights>(blk.mixer);
                prepack_id(qsa.key);
                prepack_id(qsa.value);
                prepack_id(qsa.index_key);
                prepack_id(qsa.query);
                prepack_id(qsa.gate);
                prepack_id(qsa.index_query);
                prepack_id(qsa.output);
            }
            if (const auto* dense = std::get_if<DenseWeights>(&blk.ffn)) {
                prepack_id(dense->gate, true);
                prepack_id(dense->up, true);
                prepack_id(dense->down);
            } else {
                const auto& moe = std::get<MoeWeights>(blk.ffn);
                prepack_id(moe.shared_gate, true);
                prepack_id(moe.shared_up, true);
                prepack_id(moe.shared_down);
            }
        };

        prepack_id(w.text.head);
        for (const auto& layer : w.text.layers) prepack_block(layer);
        if (w.text.ple) {
            prepack_id(w.text.ple->key);
            prepack_id(w.text.ple->value);
        }
        if (w.mtp) {
            prepack_id(w.mtp->head);
            prepack_id(w.mtp->fc_embedding);
            prepack_id(w.mtp->fc_hidden);
            prepack_block(w.mtp->layer);
        }
        if (w.draft) {
            prepack_id(w.draft->feature_projection);
            prepack_id(w.draft->output_head);
            for (const auto& layer : w.draft->layers) {
                prepack_id(layer.attention.query);
                prepack_id(layer.attention.key);
                prepack_id(layer.attention.value);
                prepack_id(layer.attention.output);
                prepack_id(layer.mlp.gate, true);
                prepack_id(layer.mlp.up, true);
                prepack_id(layer.mlp.down);
            }
        }
    }
#endif
    auto out = std::unique_ptr<ModelShard>(new ModelShard(std::move(definition), std::move(backing),
                                                          std::move(bound), std::move(banks),
                                                          std::move(table)));
    out->rank_ = std::move(plan.rank_);
    return out;
}

} // namespace ninfer::models::qwen4
