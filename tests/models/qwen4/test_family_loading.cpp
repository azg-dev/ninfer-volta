#include "artifact/fixture.h"
#include "core/platform.h"
#include "models/qwen4/ple/placement.h"
#include "models/qwen4/startup.h"
#include "models/qwen4/execution/ffn.h"
#include "models/qwen4/program/internal.h"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

using namespace ninfer;
namespace q4 = models::qwen4;
using test::artifact_fixture::require;

namespace {
struct OwnedTempDir {
    std::filesystem::path root;

    OwnedTempDir() {
        auto pattern =
            (std::filesystem::temp_directory_path() / "ninfer-qwen4-bf16-XXXXXX").string();
        std::vector<char> buf(pattern.begin(), pattern.end());
        buf.push_back('\0');
        char* created = ::mkdtemp(buf.data());
        if (!created)
            throw std::runtime_error(std::string("mkdtemp failed: ") + std::strerror(errno));
        root = created;
    }

    ~OwnedTempDir() {
        std::error_code ec;
        if (!root.empty()) std::filesystem::remove_all(root, ec);
    }
};

void write_external_bf16_table(const std::filesystem::path& path, const q4::ModelDefinition& def,
                               const std::string& sha, std::uint8_t tag,
                               std::span<const std::uint16_t> words = {}) {
    const auto& c            = def.config().text;
    const auto& main_ple     = def.ple_parameters();
    const auto payload_bytes = main_ple.rows * main_ple.row.elements * 2ULL;
    using test::artifact_fixture::Json;
    Json cfg{{"architectures", {"Qwen4ExpNgramTable"}},
             {"model_type", "qwen4_exp_ngram"},
             {"vocab_size", c.vocabulary},
             {"eos_token_id", c.eos},
             {"ngram_size", 3},
             {"heads_per_ngram", 8},
             {"row_width", main_ple.row.elements},
             {"rows", main_ple.rows},
             {"multipliers", main_ple.hash.multipliers},
             {"head_vocab", main_ple.hash.vocab_sizes},
             {"head_offset", main_ple.hash.offsets},
             {"format", "bf16"},
             {"table_sha256", sha}};
    Json tensor{{"id", "weight/000000"},
                {"kind", "tensor"},
                {"shape", {main_ple.rows, main_ple.row.elements}},
                {"format", "bf16"},
                {"layout", "contiguous_le_v1"},
                {"offset", 0},
                {"bytes", payload_bytes}};
    Json dir{{"components", {{"ngram", {{"config", cfg}}}}},
             {"objects", Json::array({tensor})},
             {"bindings", {{"ngram/table", {{"object", "weight/000000"}}}}},
             {"uses", Json::array()},
             {"files", Json::array({{{"path", nullptr}, {"payload_bytes", payload_bytes}}})}};
    const auto text         = dir.dump();
    const std::uint64_t len = text.size();
    require(len + artifact::kHeaderBytes <= 4096, "external fixture directory too big");
    std::array<std::byte, artifact::kHeaderBytes> hdr{};
    std::copy(artifact::kEntryMagic.begin(), artifact::kEntryMagic.end(), hdr.begin());
    std::memcpy(hdr.data() + 8, &len, sizeof(len));
    for (std::size_t i = 0; i < 16; ++i)
        hdr[16 + i] = static_cast<std::byte>(tag + static_cast<std::uint8_t>(i * 5));
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(hdr.data()), hdr.size());
    out << text;
    if (!words.empty()) {
        require(words.size() * sizeof(std::uint16_t) == payload_bytes,
                "external BF16 fixture payload size mismatch");
        out.seekp(4096);
        out.write(reinterpret_cast<const char*>(words.data()),
                  static_cast<std::streamsize>(payload_bytes));
        out.close();
    } else {
        out.close();
        std::filesystem::resize_file(path, 4096 + payload_bytes);
    }
}

int check_dense_gpu(const artifact::Reader& reader, std::shared_ptr<const q4::ModelDefinition> def,
                    std::shared_ptr<const q4::execution::ModelProfile> profile) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 77;
    DeviceContext device;
    auto shard = q4::materialize_model(q4::resolve_load(reader, def, device.device()), device);
    require(std::holds_alternative<std::monostate>(shard->ple_table()),
            "unexpected Dense PLE backing");
    q4::execution::Parameters p(*shard, profile);
    const int hidden = q4::dimension(def->config().text.hidden);
    std::vector<std::uint16_t> input(2 * hidden), output(input.size());
    input[0]          = 0x4200; // 32
    input[1]          = 0x4040; // 3
    input[hidden]     = 0x4200;
    input[hidden + 1] = 0xbf80; // -1
    DeviceBuffer x(device.device(), 2 * input.size()), y(device.device(), x.size());
    x.copy_from_host(input.data(), x.size());
    auto input_view = Tensor(x.span(), DType::BF16, {hidden, 2});
    auto result     = Tensor(y.span(), DType::BF16, {hidden, 2});
    DeviceBuffer scratch(device.device(),
                         q4::execution::feed_forward_workspace_bytes(profile->mtp->layer, 2, 2));
    MemoryArena arena(scratch.span());
    for (const auto* layer : {&p.text.layers.front(), &p.mtp->layer}) {
        q4::execution::feed_forward(input_view, *layer, result, {}, arena, device.execution_view());
        device.synchronize();
        y.copy_to_host(output.data(), y.size());
        // Column 7 is -2 * BF16(SiLU(32) * up). SiLU(32) rounds to 32 in both products.
        for (int i = 0; i < 2 * hidden; ++i) {
            const unsigned expected = i == 7 ? 0xc340 : i == hidden + 7 ? 0x4280 : 0;
            require(output[i] == expected,
                    "Dense SwiGLU differs from sparse mathematical reference");
        }
    }
    EngineOptions o;
    o.max_context = o.prefill_chunk = 128;
    o.max_concurrency               = 1;
    o.use_cuda_graph                = true;
    o.enable_vision                 = false;
    o.speculative                   = {SpeculativeBackend::Mtp, 3};
    auto batches                    = std::make_shared<const models::BatchExecutionPlan>(
        models::make_batch_execution_spec(1, 1, true));
    auto plan = q4::plan_graph_probe(profile, {}, o, batches, device, {});
    require(!plan.ple && !plan.moe && !plan.ple_prepare_bytes && !plan.ple_upload.device_bytes &&
                !plan.pinned_ple_handoff_bytes,
            "Dense execution reserved unused producers");
    q4::detail::RankProgramImpl program(p, std::move(plan), device);
    {
        q4::detail::GraphInputs inputs(program);
        inputs.prepare();
        const auto& frame = *program.resources.buffers().mtp;
        const auto call   = program.resources.mtp_batch(frame.draft_steps[0], 1, 1, 1);
        inputs.batch(call, 1);
        const int streams = q4::dimension(def->config().text.hc.streams);
        std::vector<std::uint16_t> conditioning(hidden * streams, 0);
        // Place 2.0 in one stream of four so global RMS across all streams is 1.0 (output 2.0),
        // whereas per-stream grouped RMSNorm would normalize that stream to 1.0.
        std::fill_n(conditioning.begin() + (streams - 1) * hidden, hidden, std::uint16_t{0x4000});
        DeviceBuffer source(device.device(), 2 * conditioning.size()),
            dest(device.device(), source.size());
        source.copy_from_host(conditioning.data(), source.size());
        Tensor residual(source.span(), DType::BF16, {hidden * streams, 1});
        Tensor result(dest.span(), DType::BF16, {hidden * streams, 1});
        q4::execution::mtp_forward(def->config().text, profile->local.qsa, *p.mtp, residual, call,
                                   program.mtp_working_tail(0, 1), program.mtp_working_tail(1, 1),
                                   program.resources.mtp->layer(0),
                                   {program.resources.tensor(frame.sample), result},
                                   program.resources.workspace, program.cuda);
        device.synchronize();
        dest.copy_to_host(conditioning.data(), dest.size());
        // Global RMSNorm across all streams leaves the nonzero stream at 2.0; only fc_hidden[0,0]
        // is nonzero.
        for (std::size_t i = 0; i < conditioning.size(); ++i)
            require(conditioning[i] == (i == std::size_t(streams - 1) * hidden ? 0x4000 : 0),
                    "MTP global conditioning projection");
    }
    program.initialize_graphs();
    require(program.graphs->topology() == models::ProposalTopology::FusedGatedMtp,
            "no-PLE Dense MTP graph topology");
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 3) return 1;
        artifact::Reader reader(argv[1]);
        EngineOptions o;
        o.max_context     = 1536;
        o.max_concurrency = 1;
        const bool dense  = std::string_view(argv[2]).starts_with("dense");
        if (dense) o.speculative = {SpeculativeBackend::Mtp, 3};
        o.enable_vision = false;
        auto def        = q4::read_definition(reader, models::load_options(o));
        const auto& c   = def->config().text;
        if (std::string_view(argv[2]) == "exp-state") {
            const auto state = q4::plan_state_image(def->config(), c.gdn);
            require(c.is_moe() && c.ple && state.ple_history && state.gdn.spec.layers == 1 &&
                        !state.mtp_qsa,
                    "legacy hybrid PLE state");
            int devices = 0;
            if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
            DeviceContext device;
            auto model = q4::materialize_model(
                q4::resolve_load(reader, def, device.device(), {}, q4::ple::Placement::Device),
                device);
            const auto& table = std::get<q4::DevicePleTable>(model->ple_table());
            require(table.shards.size() == c.ple->shards &&
                        table.shards.front().rows == c.ple->rows_per_shard &&
                        table.shards.front().row_begin == 0 &&
                        table.shards.front().pages.device == device.device(),
                    "single rank Device PLE materialization");
            if constexpr (NINFER_SHARED_PHYSICAL_MEMORY == 0) {
                OwnedTempDir tmp;
                const auto ext_path = tmp.root / "bf16.ninfer";
                const auto& ple_p   = def->ple_parameters();
                std::vector<std::uint16_t> words(ple_p.rows * ple_p.row.elements);
                for (std::size_t i = 0; i < words.size(); ++i)
                    words[i] = static_cast<std::uint16_t>((i * 257 + 0x3f80) & 0xffffU);
                write_external_bf16_table(ext_path, *def, std::string(64, 'c'), 0x63, words);
                std::unique_ptr<q4::ModelShard> host_shard;
                {
                    artifact::Reader ext_reader(ext_path, artifact::DirectoryRole::NgramTable);
                    auto def_bf16 = q4::read_definition(reader, models::load_options(o),
                                                        &ext_reader);
                    auto resolved = q4::resolve_load(reader, def_bf16, device.device(), {},
                                                     q4::ple::Placement::Host, {}, &ext_reader);
                    host_shard    = q4::materialize_model(std::move(resolved), device);
                }
                // External reader is now destroyed; unlink the file to verify zero open-FD
                // dependency on the materialized ModelShard.
                std::filesystem::remove(ext_path);
                const auto* host_ple = std::get_if<q4::ple::host::Table>(&host_shard->ple_table());
                require(host_ple != nullptr && host_ple->row_geometry().bf16() &&
                            host_ple->read_bytes() == words.size() * sizeof(std::uint16_t),
                        "GPU materialize_model did not build external BF16 host::Table");
                std::vector<std::uint16_t> row_out(ple_p.row.elements);
                for (std::uint32_t r = 0; r < ple_p.rows; ++r) {
                    host_ple->decode_row(r, row_out);
                    require(std::equal(row_out.begin(), row_out.end(),
                                       words.begin() + std::size_t(r) * ple_p.row.elements),
                            "materialized external BF16 host::Table row mismatch");
                }
            }
            return 0;
        }
        if (!dense) {
            require(c.is_moe() && c.ple && def->expert_banks().size() == c.layers.size() &&
                        def->ple_parameters().shards.size() == 2,
                    "legacy MoE/PLE binding (expected 2 embedded shards)");
            OwnedTempDir tmp;
            const auto ext_a = tmp.root / "bf16-a.ninfer";
            const auto ext_b = tmp.root / "bf16-b.ninfer";
            write_external_bf16_table(ext_a, *def, std::string(64, 'a'), 0x21);
            write_external_bf16_table(ext_b, *def, std::string(64, 'b'), 0x42);

            artifact::Reader r_a(ext_a, artifact::DirectoryRole::NgramTable);
            artifact::Reader r_b(ext_b, artifact::DirectoryRole::NgramTable);
            auto def_a = q4::read_definition(reader, models::load_options(o), &r_a);
            auto def_b = q4::read_definition(reader, models::load_options(o), &r_b);

            // Embedded divisor read accounting must retain both embedded NF4 shards (8 B vs 4 B).
            require(def_a->ple_parameters().shards.size() == 1 &&
                        def_a->resource_stats().read_bytes == def->resource_stats().read_bytes,
                    "external BF16 definition lost embedded NF4 divisor read bytes");
            // Prefill signatures distinguish embedded NF4 and distinct external digests.
            const auto sig_nf4 = q4::prefill_signature(*def, nullptr, 4096);
            const auto sig_a   = q4::prefill_signature(*def_a, nullptr, 4096);
            const auto sig_b   = q4::prefill_signature(*def_b, nullptr, 4096);
            require(sig_nf4 != sig_a && sig_a != sig_b && sig_nf4 != sig_b,
                    "prefill_signature failed to differentiate external BF16 digests");
            // Single-rank auto selects Host; multi-rank rejects external BF16.
            const auto rp1 = q4::plan_single_rank(*def_a);
            require(rp1.ple_placement == q4::ple::Placement::Host && rp1.ple_shards.size == 1,
                    "single-rank external BF16 plan_single_rank did not select Host");
            DeploymentOptions two_ranks;
            two_ranks.parallel.tp = 2;
            two_ranks.nodes       = {{.id = 0, .artifact = argv[1]}};
            two_ranks.ranks       = {{.rank = 0, .node = 0, .device = 0},
                                     {.rank = 1, .node = 0, .device = 1}};
            test::artifact_fixture::rejects<std::invalid_argument>(
                [&] { (void)q4::plan_parallel(*def_a, two_ranks); },
                "multi-rank BF16 accepted by plan_parallel");
            auto multi_rank          = rp1;
            multi_rank.size          = 2;
            multi_rank.ple_placement = q4::ple::Placement::Device;
            test::artifact_fixture::rejects<std::invalid_argument>(
                [&] { (void)q4::resolve_rank_load(reader, def_a, multi_rank, Device::cuda(0)); },
                "multi-rank BF16 accepted by resolve_rank_load");
            if constexpr (NINFER_SHARED_PHYSICAL_MEMORY == 0) {
                // resolve_load requires the matching external reader and Host placement.
                (void)q4::resolve_load(reader, def_a, Device::cuda(0), {},
                                       q4::ple::Placement::Host, {}, &r_a);
                test::artifact_fixture::rejects(
                    [&] {
                        (void)q4::resolve_load(reader, def_a, Device::cuda(0), {},
                                               q4::ple::Placement::Host);
                    },
                    "resolve_load accepted missing external reader");
                test::artifact_fixture::rejects(
                    [&] {
                        (void)q4::resolve_load(reader, def_a, Device::cuda(0), {},
                                               q4::ple::Placement::Host, {}, &r_b);
                    },
                    "resolve_load accepted mismatched external reader");
            } else {
                // Unified-memory targets (e.g. DGX Spark) reject Host placement for BF16.
                test::artifact_fixture::rejects<std::invalid_argument>(
                    [&] {
                        (void)q4::resolve_load(reader, def_a, Device::cuda(0), {},
                                               q4::ple::Placement::Host, {}, &r_a);
                    },
                    "unified-memory target accepted BF16 Host placement");
                auto auto_opts             = o;
                auto_opts.ngram_table_path = ext_a;
                auto_opts.ple_placement    = PlePlacement::Auto;
                test::artifact_fixture::rejects<std::invalid_argument>(
                    [&] { (void)q4::Startup(reader, reader, auto_opts, Device::cuda(0)); },
                    "unified-memory Startup accepted external BF16 table");
            }
            test::artifact_fixture::rejects<std::invalid_argument>(
                [&] {
                    (void)q4::resolve_load(reader, def_a, Device::cuda(0), {},
                                           q4::ple::Placement::Disk, {}, &r_a);
                },
                "resolve_load accepted Disk placement for BF16");
            test::artifact_fixture::rejects<std::invalid_argument>(
                [&] {
                    (void)q4::resolve_load(reader, def_a, Device::cuda(0), {},
                                           q4::ple::Placement::Device, {}, &r_a);
                },
                "resolve_load accepted Device placement for BF16");
            // Startup rejects explicit Disk placement when ngram_table_path is set.
            auto disk_opts             = o;
            disk_opts.ngram_table_path = ext_a;
            disk_opts.ple_placement    = PlePlacement::Disk;
            test::artifact_fixture::rejects<std::invalid_argument>(
                [&] { (void)q4::Startup(reader, reader, disk_opts, Device::cuda(0)); },
                "Startup accepted Disk placement with external BF16 table");
            return 0;
        }
        require(!c.is_moe() && !c.ple && !def->weights().text.ple && def->expert_banks().empty(),
                "Dense definition retained optional components");
        const auto profile = q4::execution::describe_model(*def);
        require(profile->mtp && !profile->text.ple && !q4::describe_moe_plan(*profile, {}) &&
                    std::holds_alternative<q4::execution::DenseFfnProfile>(profile->mtp->layer.ffn),
                "Dense MTP profile");
        if (std::string_view(argv[2]) == "dense-gpu") return check_dense_gpu(reader, def, profile);
        const auto shape = q4::describe_execution_shape(*profile, o);
        require(shape.prefill_chunk == 1024, "Dense chunk default");
        const auto workspace = q4::execution::plan_workspace(*profile, o, 128, 128, nullptr);
        require(workspace.prefill && workspace.mtp && workspace.verify && workspace.history,
                "Dense workspace");
        const auto state = q4::plan_state_image(def->config(), c.gdn);
        require(!state.ple_history && state.mtp_qsa && state.conditioning, "no-PLE state with MTP");
        LayoutBuilder layout;
        const auto buffers = q4::plan_buffers(layout, def->config(), o, 128, profile->public_tokens,
                                              c.gdn, c.vocabulary, 1, false);
        require(!buffers.ple_records && !buffers.ple_embedding && !buffers.batch.raw_tail &&
                    !buffers.packed_main->raw_tail && buffers.mtp,
                "no-PLE frame");
        DeploymentOptions d;
        d.control_host = "127.0.0.1";
        d.parallel     = {2, 1, 1, 1};
        d.nodes        = {{0, {}, "/worker", "/model", {}}, {1, "rank1", "/worker", "/model", {}}};
        d.ranks        = {{0, 0, 0}, {1, 1, 0}};
        const auto tp  = q4::plan_parallel(*def, d);
        for (const auto& rank : tp.ranks) {
            require(rank.experts.empty() && !rank.ple_shards.size,
                    "unexpected TP expert or PLE assignment");
            const auto check = [&](const q4::BlockWeights& block) {
                const auto& f    = std::get<models::DenseWeights>(block.ffn);
                const auto width = c.dense_ffn().intermediate / 2;
                unsigned seen    = 0;
                for (const auto& a : rank.assemblies) {
                    for (const auto& s : a.slices) {
                        if (s.parameter == f.gate || s.parameter == f.up) {
                            require(s.row == rank.rank * width && s.rows == width &&
                                        s.destination_row == (s.parameter == f.up ? width : 0) &&
                                        a.shape == artifact::Shape{2 * width, c.hidden},
                                    "SwiGLU half partition");
                            ++seen;
                        }
                        if (s.parameter == f.down) {
                            require(s.column == rank.rank * width && s.columns == width &&
                                        s.rows == c.hidden,
                                    "Dense down projection partition");
                            ++seen;
                        }
                    }
                }
                require(seen == 3, "incomplete Dense TP assembly");
            };
            for (const auto& b : def->weights().text.layers) check(b);
            check(def->weights().mtp->layer);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
