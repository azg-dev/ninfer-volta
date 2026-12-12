#include "artifact/reader.h"
#include "models/qwen4/ple/host/table.h"
#include "models/qwen4/ple/placement.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#include <unistd.h>

namespace {
using namespace ninfer::artifact;
using namespace ninfer::models::qwen4::ple;

void check(bool ok) {
    if (!ok) throw std::runtime_error("PLE fixture mismatch");
}

template<class F>
void rejects(F f) {
    try { f(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("invalid PLE input accepted");
}

struct Fixture {
    std::filesystem::path path = std::filesystem::temp_directory_path() /
                                 ("ple-" + std::to_string(getpid()) + ".ninfer");
    ~Fixture() { std::error_code ec; std::filesystem::remove(path, ec); }

    void write(Json directory, std::span<const std::byte> payload) const {
        directory["files"] = Json::array({{{"path", nullptr}, {"payload_bytes", payload.size()}}});
        directory["uses"] = Json::array();
        const auto json = directory.dump();
        const std::uint64_t len = json.size();
        check(len + kHeaderBytes <= 4096);
        std::ofstream file(path, std::ios::binary);
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.write(reinterpret_cast<const char*>(kEntryMagic.data()), 8);
        file.write(reinterpret_cast<const char*>(&len), 8);
        file.seekp(kHeaderBytes);
        file << json;
        file.seekp(4096);
        file.write(reinterpret_cast<const char*>(payload.data()), payload.size());
    }
};

void run(std::uint32_t width) {
    Fixture f;
    // Two 8-row NF4 shards, one page and one divisor each. Code 15 with scale 1.0.
    std::vector<std::byte> pages(8192 + 4100);
    Json objects = Json::array(), parts = Json::array();
    for (unsigned i = 0; i < 2; ++i) {
        auto id = "shard/" + std::to_string(i);
        const auto base = 8192 * i;
        objects.push_back({{"kind", "tensor"}, {"id", id}, {"shape", {8, width}},
                           {"format", "nf4_g16_e4m3fn"}, {"layout", "row_paged_g16_4k_v1"},
                           {"offset", base}, {"bytes", 4100}});
        parts.push_back({{"object", id}, {"range", {0, 8 * width}}});
        for (unsigned row = 0; row < 8; ++row) {
            auto p = pages.data() + base + row * width * 9 / 16;
            std::memset(p, 0xff, width / 2);
            std::memset(p + width / 2, 0x38, width / 16);
        }
        const float divisor = i + 1;
        std::memcpy(pages.data() + base + 4096, &divisor, 4);
    }
    Json model{{"components", {{"text", {{"config", Json::object()}}}}},
               {"objects", objects}, {"bindings", {{"table", {{"parts", parts}}}}}};
    f.write(model, pages);
    std::array<std::int64_t, 35> hash{3, 5, 7};
    for (int i = 0; i < 16; ++i) {
        hash[3 + i] = 1;
        hash[19 + i] = i;
    }
    auto main = [&] {
        Reader reader(f.path);
        const auto& binding = reader.directory().bindings.at("table");
        const auto controls = std::as_bytes(std::span(hash));
        rejects([&] { (void)load_lookup_parameters(reader, binding, controls.first(279), {3, 8}); });
        auto params = load_lookup_parameters(reader, binding, controls, {3, 8});
        host::Table table(reader, params);
        std::vector<std::uint16_t> result(width);
        check(params.row.bytes() == width * 9 / 16);
        for (auto i : {0, 7, 8, 15}) {
            table.decode_row(i, result);
            check(std::ranges::all_of(result, [i](auto w) { return w == (i < 8 ? 0x3f80 : 0x3f00); }));
        }
        return params;
    }();
    std::filesystem::remove(f.path);
    const auto load = [&] { return load_external_table(f.path, main, 1024, 17); };
    rejects(load);
    std::vector<std::uint16_t> words(16 * width);
    for (unsigned i = 0; i < words.size(); ++i) words[i] = i * 513 + 0x7fc1;
    const auto bytes = std::as_bytes(std::span(words));
    Json config{{"architectures", {"Qwen4ExpNgramTable"}}, {"model_type", "qwen4_exp_ngram"},
                {"vocab_size", 1024}, {"eos_token_id", 17}, {"ngram_size", 3},
                {"heads_per_ngram", 8}, {"row_width", width}, {"rows", 16},
                {"multipliers", main.hash.multipliers}, {"head_vocab", main.hash.vocab_sizes},
                {"head_offset", main.hash.offsets}, {"format", "bf16"},
                {"table_sha256", std::string(64, 'a')}};
    Json tensor{{"id", "weight/000000"}, {"kind", "tensor"}, {"shape", {16, width}},
                {"format", "bf16"}, {"layout", "contiguous_le_v1"},
                {"offset", 0}, {"bytes", bytes.size()}};
    Json dir{{"components", {{"ngram", {{"config", config}}}}},
             {"objects", Json::array({tensor})},
             {"bindings", {{"ngram/table", {{"object", "weight/000000"}}}}}};
    f.write(dir, bytes);
    rejects([&] { Reader model_reader(f.path); });
    auto table = [&] {
        auto params = load();
        check(params.external->payload_read_bytes() == 0);
        params.require_placement(Placement::Host);
        rejects([&] { params.require_placement(Placement::Disk); });
        rejects([&] { params.require_placement(Placement::Device); });
        Reader unrelated(f.path, DirectoryRole::NgramTable);
        rejects([&] { host::Table wrong(unrelated, params); });
        host::Table loaded(*params.external, params);
        check(loaded.read_bytes() == bytes.size() && loaded.memory_bytes() > bytes.size());
        check(loaded.memory_bytes() == host::Table::memory_bytes(params));
        const auto budget = kHostReserveBytes + 256 + loaded.memory_bytes();
        check(host_execution_budget(budget, 256, loaded.memory_bytes()) == 256);
        rejects([&] { (void)host_execution_budget(budget - 1, 256, loaded.memory_bytes()); });
        return loaded;
    }();
    std::filesystem::resize_file(f.path, 4096 + bytes.size() - 1);
    rejects(load);
    std::vector<std::uint16_t> output(words.size());
    std::vector<host::RowRequest> requests;
    for (unsigned i = 0; i < 16; ++i) {
        table.decode_row(i, std::span(output).subspan(i * width, width));
        requests.push_back({(i * 7) % 16, i});
    }
    check(output == words);
    table.decode_rows(requests, output);
    for (const auto& r : requests)
        check(std::equal(words.begin() + r.row * width, words.begin() + (r.row + 1) * width,
                         output.begin() + r.destination * width));
    rejects([&] { table.decode_row(16, std::span(output).first(width)); });
    requests.front().destination = 16;
    rejects([&] { table.decode_rows(requests, output); });
    auto invalid = [&](const char* pointer, Json value) {
        auto copy = dir;
        copy[Json::json_pointer(pointer)] = value;
        f.write(copy, bytes);
        rejects(load);
    };
    invalid("/objects/0/shape", {8, width * 2});
    invalid("/objects/0/shape", {UINT64_MAX, width});
    invalid("/objects/0/format", "fp32");
    invalid("/objects/0/layout", "row_paged_g16_4k_v1");
    invalid("/objects/0/offset", UINT64_MAX);
    invalid("/components/ngram/config/format", "gguf_q8_0");
    invalid("/components/ngram/config/row_width", 96);
    invalid("/components/ngram/config/rows", 15);
    invalid("/components/ngram/config/vocab_size", 1050);
    invalid("/components/ngram/config/head_offset/1", 0);
    invalid("/components/ngram/config/head_vocab/0", 2);
    invalid("/components/ngram/config/multipliers/2", 9);
    invalid("/components/ngram/config/table_sha256", "bad");
    invalid("/bindings/ngram~1table", {{"parts", parts}});
    check(RowGeometry{128, Encoding::Bf16}.bytes() * 160003584ULL == 40960917504ULL);
}
} // namespace

int main() {
    try {
        run(128);
        run(160);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
