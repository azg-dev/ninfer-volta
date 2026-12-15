#include "artifact/reader.h"
#include "core/buffer.h"
#include "core/cgroup_memory.h"
#include "core/device.h"
#include "models/qwen4/ple/host/row_decoder.h"
#include "models/qwen4/ple/host/table.h"
#include "models/qwen4/ple/placement.h"
#include "models/qwen4/ple/prepare.h"
#include "runtime/engine/startup_memory.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <linux/mempolicy.h>
#include <string>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::artifact;
using namespace ninfer::models::qwen4::ple;

void check(bool ok, const char* message = "PLE fixture mismatch") {
    if (!ok) throw std::runtime_error(message);
}

template <class F>
void rejects(F f, std::string_view expected_substring = {}) {
    try {
        f();
    } catch (const std::exception& e) {
        if (!expected_substring.empty() &&
            std::string_view(e.what()).find(expected_substring) == std::string_view::npos) {
            throw std::runtime_error(std::string("unexpected rejection error: '") + e.what() +
                                     "' (expected substring '" + std::string(expected_substring) +
                                     "')");
        }
        return;
    }
    throw std::runtime_error("invalid PLE input accepted");
}

struct TempDir {
    std::filesystem::path root;

    explicit TempDir(const char* prefix) {
        auto pattern =
            (std::filesystem::temp_directory_path() / (std::string(prefix) + "-XXXXXX")).string();
        std::vector<char> buf(pattern.begin(), pattern.end());
        buf.push_back('\0');
        char* created = ::mkdtemp(buf.data());
        if (!created)
            throw std::runtime_error(std::string("mkdtemp failed: ") + std::strerror(errno));
        root = created;
    }

    TempDir(const TempDir&)            = delete;
    TempDir& operator=(const TempDir&) = delete;

    ~TempDir() {
        std::error_code ec;
        if (!root.empty()) std::filesystem::remove_all(root, ec);
    }

    void write_text(const std::filesystem::path& rel, std::string_view content) const {
        const auto target = root / rel;
        std::filesystem::create_directories(target.parent_path());
        std::ofstream file(target);
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file << content;
    }
};

struct Fixture {
    TempDir dir;
    std::filesystem::path path;

    explicit Fixture(std::string_view suffix = "")
        : dir("ninfer-ple-bf16"), path(dir.root / ("fixture" + std::string(suffix) + ".ninfer")) {}

    void write(Json directory, std::span<const std::byte> payload,
               std::uint8_t id_tag = 1) const {
        directory["files"] = Json::array({{{"path", nullptr}, {"payload_bytes", payload.size()}}});
        directory["uses"]  = Json::array();
        const auto json    = directory.dump();
        const std::uint64_t len = json.size();
        check(len + kHeaderBytes <= 4096, "fixture directory exceeds 4 KiB header alignment");
        std::array<std::byte, kHeaderBytes> header{};
        std::copy(kEntryMagic.begin(), kEntryMagic.end(), header.begin());
        std::memcpy(header.data() + 8, &len, sizeof(len));
        for (std::size_t i = 0; i < 16; ++i)
            header[16 + i] = static_cast<std::byte>(id_tag + static_cast<std::uint8_t>(i * 7));
        std::ofstream file(path, std::ios::binary | std::ios::trunc);
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.write(reinterpret_cast<const char*>(header.data()), header.size());
        file << json;
        file.seekp(4096);
        if (!payload.empty())
            file.write(reinterpret_cast<const char*>(payload.data()),
                       static_cast<std::streamsize>(payload.size()));
    }
};

Json make_bf16_dir(std::uint32_t width, std::uint64_t rows, std::uint32_t vocab, std::int32_t eos,
                   const HashControls& hash, Json multipliers_json, std::size_t payload_bytes,
                   const std::string& sha256 = std::string(64, 'a')) {
    Json config{{"architectures", {"Qwen4ExpNgramTable"}},
                {"model_type", "qwen4_exp_ngram"},
                {"vocab_size", vocab},
                {"eos_token_id", eos},
                {"ngram_size", 3},
                {"heads_per_ngram", 8},
                {"row_width", width},
                {"rows", rows},
                {"multipliers", std::move(multipliers_json)},
                {"head_vocab", hash.vocab_sizes},
                {"head_offset", hash.offsets},
                {"format", "bf16"},
                {"table_sha256", sha256}};
    Json tensor{{"id", "weight/000000"},
                {"kind", "tensor"},
                {"shape", {rows, width}},
                {"format", "bf16"},
                {"layout", "contiguous_le_v1"},
                {"offset", 0},
                {"bytes", payload_bytes}};
    return Json{{"components", {{"ngram", {{"config", std::move(config)}}}}},
                {"objects", Json::array({std::move(tensor)})},
                {"bindings", {{"ngram/table", {{"object", "weight/000000"}}}}}};
}

std::uint32_t reference_hash_row(std::int32_t current, std::int32_t previous, std::int32_t older,
                                 std::int32_t eos, const HashControls& hash, std::size_t head) {
    const auto eff_older = previous == eos ? eos : older;
    const auto m0        = static_cast<std::uint64_t>(hash.multipliers[0]);
    const auto m1        = static_cast<std::uint64_t>(hash.multipliers[1]);
    const auto m2        = static_cast<std::uint64_t>(hash.multipliers[2]);
    const auto pair      = std::uint64_t(current) * m0 ^ std::uint64_t(previous) * m1;
    const auto triple    = pair ^ std::uint64_t(eff_older) * m2;
    const auto word      = head < 8 ? pair : triple;
    const auto signed_w  = static_cast<__int128>(std::bit_cast<std::int64_t>(word));
    const auto vocab     = static_cast<__int128>(hash.vocab_sizes[head]);
    auto rem             = signed_w % vocab;
    if (rem < 0) rem += vocab;
    return static_cast<std::uint32_t>(hash.offsets[head] + static_cast<std::int64_t>(rem));
}

void run_geometry_and_validation(std::uint32_t width) {
    Fixture f_model("-model");
    Fixture f_ext("-ext");
    Fixture f_other("-other");

    // Two 8-row NF4 shards, one page and one divisor each. Code 15 with scale 1.0.
    std::vector<std::byte> pages(8192 + 4100);
    Json objects = Json::array(), nf4_parts = Json::array();
    for (unsigned i = 0; i < 2; ++i) {
        auto id         = "shard/" + std::to_string(i);
        const auto base = 8192 * i;
        objects.push_back({{"kind", "tensor"},
                           {"id", id},
                           {"shape", {8, width}},
                           {"format", "nf4_g16_e4m3fn"},
                           {"layout", "row_paged_g16_4k_v1"},
                           {"offset", base},
                           {"bytes", 4100}});
        nf4_parts.push_back({{"object", id}, {"range", {0, 8 * width}}});
        for (unsigned row = 0; row < 8; ++row) {
            auto p = pages.data() + base + row * width * 9 / 16;
            std::memset(p, 0xff, width / 2);
            std::memset(p + width / 2, 0x38, width / 16);
        }
        const float divisor = static_cast<float>(i + 1);
        std::memcpy(pages.data() + base + 4096, &divisor, 4);
    }
    Json model{{"components", {{"text", {{"config", Json::object()}}}}},
               {"objects", objects},
               {"bindings", {{"table", {{"parts", nf4_parts}}}}}};
    f_model.write(model, pages, 0x11);

    // Include negative signed multipliers and INT64_MIN to verify signed 64-bit contract.
    constexpr std::int64_t kMinI64 = std::numeric_limits<std::int64_t>::min();
    std::array<std::int64_t, 35> hash{kMinI64, 0x7123456789123456LL, -77};
    for (int i = 0; i < 16; ++i) {
        hash[3 + i]  = 1;
        hash[19 + i] = i;
    }

    Reader model_reader(f_model.path);
    const auto main = [&] {
        const auto& binding = model_reader.directory().bindings.at("table");
        const auto controls = std::as_bytes(std::span(hash));
        rejects([&] {
            (void)load_lookup_parameters(model_reader, binding, controls.first(279), {3, 8});
        });
        auto params = load_lookup_parameters(model_reader, binding, controls, {3, 8});
        host::Table table(model_reader, params);
        std::vector<std::uint16_t> result(width);
        check(params.row.bytes() == width * 9 / 16, "NF4 row bytes mismatch");
        for (auto i : {0, 7, 8, 15}) {
            table.decode_row(i, result);
            check(std::ranges::all_of(
                      result, [i](auto w) { return w == (i < 8 ? 0x3f80 : 0x3f00); }),
                  "NF4 decode value mismatch");
        }
        return params;
    }();

    rejects([&] { (void)Reader(f_ext.path, DirectoryRole::NgramTable); });

    std::vector<std::uint16_t> words(16 * width);
    for (unsigned i = 0; i < words.size(); ++i)
        words[i] = static_cast<std::uint16_t>(i * 513 + 0x7fc1);
    const auto bytes = std::as_bytes(std::span(words));

    const Json dir = make_bf16_dir(width, 16, 1024, 17, main.hash, main.hash.multipliers,
                                   bytes.size());
    f_ext.write(dir, bytes, 0x22);
    f_other.write(dir, bytes, 0x33);

    // Default model role rejects standalone ngram artifacts.
    rejects([&] { Reader wrong_role(f_ext.path); }, "components must contain text");

    auto load_from = [&](const std::filesystem::path& p) {
        Reader reader(p, DirectoryRole::NgramTable);
        return load_external_table(reader, main, 1024, 17);
    };

    // Unsigned 64-bit two's-complement bit representation of negative multipliers is also valid.
    {
        Fixture f_u64("-u64");
        Json u64_mults = Json::array({std::bit_cast<std::uint64_t>(main.hash.multipliers[0]),
                                      std::bit_cast<std::uint64_t>(main.hash.multipliers[1]),
                                      std::bit_cast<std::uint64_t>(main.hash.multipliers[2])});
        f_u64.write(make_bf16_dir(width, 16, 1024, 17, main.hash, std::move(u64_mults),
                                  bytes.size()),
                    bytes, 0x44);
        const auto params = load_from(f_u64.path);
        check(params.hash.multipliers == main.hash.multipliers,
              "unsigned two's-complement multiplier normalization failed");
    }

    // Materialize host::Table, then destroy external Reader AND unlink file to prove
    // zero retained FD / Reader dependency after materialization.
    auto table = [&] {
        Reader ext_reader(f_ext.path, DirectoryRole::NgramTable);
        const auto params = load_external_table(ext_reader, main, 1024, 17);
        check(ext_reader.payload_read_bytes() == 0, "load_external_table read payload bytes");
        check(params.external_artifact_id.has_value() &&
                  *params.external_artifact_id == ext_reader.artifact_id(),
              "missing external artifact id");
        params.require_placement(Placement::Host);
        rejects([&] { params.require_placement(Placement::Disk); }, "Host placement");
        rejects([&] { params.require_placement(Placement::Device); }, "Host placement");
        // Reject main model reader and a different BF16 artifact reader.
        rejects([&] { host::Table wrong_model(model_reader, params); },
                "matching external table reader");
        Reader other_reader(f_other.path, DirectoryRole::NgramTable);
        rejects([&] { host::Table wrong_art(other_reader, params); },
                "matching external table reader");
        host::Table loaded(ext_reader, params);
        check(loaded.read_bytes() == bytes.size() && loaded.memory_bytes() > bytes.size(),
              "host::Table byte accounting mismatch");
        check(loaded.memory_bytes() == host::Table::memory_bytes(params),
              "host::Table memory_bytes estimate diverged");
        const auto budget = kHostReserveBytes + 256 + loaded.memory_bytes();
        check(host_execution_budget(budget, 256, loaded.memory_bytes()) == 256,
              "host_execution_budget exact fit failed");
        rejects([&] { (void)host_execution_budget(budget - 1, 256, loaded.memory_bytes()); });
        return loaded;
    }();

    // Truncated file is rejected; removing the file leaves the already-loaded Table intact.
    std::filesystem::resize_file(f_ext.path, 4096 + bytes.size() - 1);
    rejects([&] { (void)load_from(f_ext.path); });
    std::filesystem::remove(f_ext.path);

    std::vector<std::uint16_t> output(words.size());
    std::vector<host::RowRequest> requests;
    for (unsigned i = 0; i < 16; ++i) {
        table.decode_row(i, std::span(output).subspan(i * width, width));
        requests.push_back({(i * 7) % 16, i});
    }
    check(output == words, "decode_row output mismatch after external reader destruction");
    table.decode_rows(requests, output);
    for (const auto& r : requests)
        check(std::equal(words.begin() + r.row * width, words.begin() + (r.row + 1) * width,
                         output.begin() + r.destination * width),
              "decode_rows permuted output mismatch");
    rejects([&] { table.decode_row(16, std::span(output).first(width)); });
    requests.front().destination = 16;
    rejects([&] { table.decode_rows(requests, output); });

    auto invalid = [&](const char* pointer, Json value, std::string_view expected_err = {}) {
        auto copy                          = dir;
        copy[Json::json_pointer(pointer)]  = std::move(value);
        f_ext.write(copy, bytes, 0x55);
        rejects([&] { (void)load_from(f_ext.path); }, expected_err);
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
    invalid("/components/ngram/config/multipliers/0", kMinI64 + 1, "hash mismatch: multipliers");
    invalid("/components/ngram/config/multipliers/2", -78, "hash mismatch: multipliers");
    invalid("/components/ngram/config/multipliers/1", 3.5, "64-bit integers");
    invalid("/components/ngram/config/multipliers/1", true, "64-bit integers");
    invalid("/components/ngram/config/table_sha256", "bad");
    // Valid partial binding referencing the actual BF16 object: must reach the whole_object check!
    invalid("/bindings/ngram~1table",
            {{"parts", Json::array({{{"object", "weight/000000"}, {"range", {0, 8 * width}}},
                                    {{"object", "weight/000000"},
                                     {"range", {8 * width, 16 * width}}}})}},
            "standalone ngram/table");
    check(RowGeometry{128, Encoding::Bf16}.bytes() * 160003584ULL == 40960917504ULL,
          "Qwen4 BF16 table byte product mismatch");
}

void test_chunked_materialization() {
    // Exceed the 16 MiB read chunk with a non-aligned partial final chunk:
    // 66,000 rows * 256 bytes/row = 16,896,000 bytes (16 MiB + 118,784 bytes).
    constexpr std::uint32_t kWidth = 128;
    constexpr std::uint64_t kRows  = 66000;
    LookupParameters main{};
    main.row  = {kWidth, Encoding::Nf4};
    main.rows = kRows;
    main.hash.multipliers = {-19, 31, 47};
    for (std::size_t h = 0; h < kHeads; ++h) {
        main.hash.vocab_sizes[h] = 100;
        main.hash.offsets[h]     = static_cast<std::int64_t>(h * 100);
    }

    std::vector<std::uint16_t> words(kRows * kWidth);
    for (std::uint64_t r = 0; r < kRows; ++r) {
        // Mix high row bits (r >> 16) so chunk 1 (>= row 65,536) cannot alias chunk 0!
        const auto hi = static_cast<std::uint64_t>((r >> 16) * 257U + (r >> 8) * 13U);
        for (std::uint32_t c = 0; c < kWidth; ++c)
            words[r * kWidth + c] = static_cast<std::uint16_t>(((r * 131 + c * 17) ^ hi) ^ 0x3c00U);
    }
    check(!std::equal(words.begin(), words.begin() + kWidth, words.begin() + 65536ULL * kWidth),
          "chunk 0 and chunk 1 prefixes must be distinct");
    const auto bytes = std::as_bytes(std::span(words));
    check(bytes.size() == (16U << 20) + 118784U, "chunked fixture size mismatch");

    Fixture f("-chunked");
    f.write(make_bf16_dir(kWidth, kRows, 1024, 17, main.hash, main.hash.multipliers, bytes.size()),
            bytes, 0x66);
    Reader reader(f.path, DirectoryRole::NgramTable);
    const auto params = load_external_table(reader, main, 1024, 17);
    host::Table table(reader, params);
    check(table.read_bytes() == bytes.size(), "chunked read_bytes mismatch");

    std::vector<std::uint16_t> out(kWidth);
    for (std::uint32_t r : {0U, 1U, 65535U, 65536U, 65537U, 65999U}) {
        table.decode_row(r, out);
        check(std::equal(out.begin(), out.end(), words.begin() + std::size_t(r) * kWidth),
              "chunk boundary row mismatch");
    }
}

void test_parallel_decoder_and_prepare_service() {
    constexpr std::uint32_t kWidth = 128;
    constexpr std::uint64_t kRows  = 64; // 16 heads * 4 rows/head
    constexpr std::int32_t kEos    = 99;
    LookupParameters main{};
    main.row  = {kWidth, Encoding::Nf4};
    main.rows = kRows;
    main.hash.multipliers = {-(1LL << 62) + 23, 0x7123456789123456LL, -77};
    for (std::size_t h = 0; h < kHeads; ++h) {
        main.hash.vocab_sizes[h] = 4;
        main.hash.offsets[h]     = static_cast<std::int64_t>(h * 4);
    }

    std::vector<std::uint16_t> words(kRows * kWidth);
    for (std::uint64_t r = 0; r < kRows; ++r) {
        for (std::uint32_t c = 0; c < kWidth; ++c)
            words[r * kWidth + c] = static_cast<std::uint16_t>((r << 8) | c);
    }
    const auto bytes = std::as_bytes(std::span(words));
    Fixture f("-parallel");
    f.write(make_bf16_dir(kWidth, kRows, 1024, kEos, main.hash, main.hash.multipliers,
                          bytes.size()),
            bytes, 0x77);

    auto table = [&] {
        Reader reader(f.path, DirectoryRole::NgramTable);
        const auto params = load_external_table(reader, main, 1024, kEos);
        return host::Table(reader, params);
    }();

    // 1. Exercise host::RowDecoder parallel worker pool (>= 256 rows) with repeated source
    //    rows and permuted disjoint destinations.
    {
        constexpr std::uint32_t kRequests = 320;
        std::vector<std::uint16_t> out(kRequests * kWidth, 0xdead);
        host::RowDecoder decoder(table, 1, kRequests, {});
        decoder.begin(0, out, false);
        std::vector<host::RowRequest> reqs;
        reqs.reserve(kRequests);
        for (std::uint32_t i = 0; i < kRequests; ++i) {
            const auto dst = (i * 37) % kRequests;
            const auto row = (i * 11) % static_cast<std::uint32_t>(kRows);
            reqs.push_back({dst, row});
            decoder.request(0, dst, row);
        }
        decoder.pump();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (decoder.pending(0)) {
            check(std::chrono::steady_clock::now() < deadline, "RowDecoder timed out");
            std::this_thread::yield();
        }
        if (auto err = decoder.error(0)) std::rethrow_exception(err);
        for (const auto& r : reqs) {
            check(std::equal(words.begin() + std::size_t(r.row) * kWidth,
                             words.begin() + std::size_t(r.row + 1) * kWidth,
                             out.begin() + std::size_t(r.destination) * kWidth),
                  "parallel RowDecoder output mismatch");
        }
        decoder.release(0);
    }

    // 2. Exercise PrepareService end-to-end with >= 256 head lookups (24 tokens * 16 heads = 384)
    //    including EOS resets and inactive trailing positions, checked against an independent oracle.
    {
        constexpr std::uint32_t kTokens = 6;
        constexpr std::uint32_t kBatch  = 4;
        const std::array<std::array<std::int32_t, 2>, kBatch> tails{
            {{12, kEos}, {5, 19}, {kEos, 41}, {77, 88}}};
        const std::array<std::array<std::int32_t, kTokens>, kBatch> ids{
            {{3, 14, kEos, 27, 8, 55},
             {101, 202, 303, 404, 505, 606},
             {kEos, 1, 2, 3, 4, 5},
             {9, 8, 7, kEos, 6, 5}}};
        const std::array<std::uint32_t, kBatch> valid{6, 4, 6, 3};
        std::array<InputRow, kBatch> rows;
        for (std::uint32_t b = 0; b < kBatch; ++b)
            rows[b] = {{100 + b, 7, 1 + b, tails[b]}, std::span(ids[b]).first(valid[b])};

        const auto emb_elems = table.row_geometry().embedding_elements();
        HostBuffer buf(kTokens * kBatch * table.row_geometry().embedding_bytes());
        const std::array outputs{buf.span()};
        PrepareService service(table, kEos, {.max_positions = kTokens * kBatch, .max_rows = kBatch},
                               outputs);
        const auto ticket = service.prepare_complete(kTokens, kBatch, rows, true);
        check(ticket.has_value(), "PrepareService failed to admit window");
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        for (;;) {
            const auto snap = service.poll(*ticket);
            if (snap.error) std::rethrow_exception(snap.error);
            if (snap.status == PrepareStatus::HostReady && snap.drained) break;
            check(std::chrono::steady_clock::now() < deadline, "PrepareService timed out");
            std::this_thread::yield();
        }
        const auto emb     = service.embedding(*ticket);
        const auto* actual = static_cast<const std::uint16_t*>(emb.values.data);
        for (std::uint32_t b = 0; b < kBatch; ++b) {
            for (std::uint32_t t = 0; t < kTokens; ++t) {
                const auto* dst = actual + (std::size_t(b) * kTokens + t) * emb_elems;
                if (t >= valid[b]) {
                    check(std::all_of(dst, dst + emb_elems, [](auto w) { return w == 0; }),
                          "inactive PLE position was not zeroed");
                    continue;
                }
                const auto prev  = t == 0 ? tails[b][1] : ids[b][t - 1];
                const auto older = t == 0 ? tails[b][0] : (t == 1 ? tails[b][1] : ids[b][t - 2]);
                for (std::size_t h = 0; h < kHeads; ++h) {
                    const auto row =
                        reference_hash_row(ids[b][t], prev, older, kEos, main.hash, h);
                    check(std::equal(words.begin() + std::size_t(row) * kWidth,
                                     words.begin() + std::size_t(row + 1) * kWidth,
                                     dst + h * kWidth),
                          "PrepareService BF16 embedding mismatch against hash oracle");
                }
            }
        }
        service.release(*ticket);
    }
}

std::vector<unsigned long> make_mask(std::initializer_list<unsigned> nodes) {
    constexpr unsigned kBits = sizeof(unsigned long) * 8;
    std::vector<unsigned long> mask(2, 0);
    for (unsigned n : nodes) {
        if (n / kBits >= mask.size()) mask.resize(n / kBits + 1, 0);
        mask[n / kBits] |= (1UL << (n % kBits));
    }
    return mask;
}

void test_numa_accounting() {
    // 1. parse_node_list
    check(parse_node_list("0\n") == std::vector<unsigned>{0}, "parse single node");
    check(parse_node_list("0-1,3-4,3") == std::vector<unsigned>{0, 1, 3, 4}, "parse node ranges");
    check(parse_node_list("") == std::vector<unsigned>{}, "parse empty node list");
    check(!parse_node_list("3-1").has_value(), "reversed range accepted");
    check(!parse_node_list("0,,1").has_value(), "empty token accepted");
    check(!parse_node_list("abc").has_value(), "non-numeric node accepted");

    // 2. resolve_numa_bind_nodes: ordinary, static, static-disjoint, relative (including folding)
    const auto allowed_13  = make_mask({1, 3});
    const auto allowed_135 = make_mask({1, 3, 5});

    check(resolve_numa_bind_nodes(MPOL_DEFAULT, make_mask({1}), allowed_13) ==
              std::vector<unsigned>{1, 3},
          "MPOL_DEFAULT should return all allowed nodes");
    check(resolve_numa_bind_nodes(MPOL_PREFERRED, make_mask({1}), allowed_13) ==
              std::vector<unsigned>{1, 3},
          "MPOL_PREFERRED should return all allowed nodes");
    check(resolve_numa_bind_nodes(MPOL_BIND, make_mask({1}), allowed_13) ==
              std::vector<unsigned>{1},
          "ordinary MPOL_BIND should select physical node 1");
    check(resolve_numa_bind_nodes(MPOL_BIND | MPOL_F_STATIC_NODES, make_mask({0, 3}), allowed_13) ==
              std::vector<unsigned>{3},
          "static MPOL_BIND should intersect with allowed nodes");
    check(resolve_numa_bind_nodes(MPOL_BIND | MPOL_F_STATIC_NODES, make_mask({0, 2}), allowed_13) ==
              std::vector<unsigned>{1, 3},
          "disjoint static MPOL_BIND should fall back to allowed nodes");
    // Relative bind on allowed {1, 3} with relative mask {1} maps to physical node 3 (NOT 1).
    check(resolve_numa_bind_nodes(MPOL_BIND | MPOL_F_RELATIVE_NODES, make_mask({1}), allowed_13) ==
              std::vector<unsigned>{3},
          "relative MPOL_BIND {1} on allowed {1,3} must map to physical node 3");
    // Relative folding: bit 2 mod 2 == 0 -> physical node 1.
    check(resolve_numa_bind_nodes(MPOL_BIND | MPOL_F_RELATIVE_NODES, make_mask({2}), allowed_13) ==
              std::vector<unsigned>{1},
          "relative MPOL_BIND {2} on allowed {1,3} must fold to physical node 1");
    // Relative folding with 3 allowed nodes: {0, 4} -> {0, 1} -> {1, 3}.
    check(resolve_numa_bind_nodes(MPOL_BIND | MPOL_F_RELATIVE_NODES, make_mask({0, 4}),
                                  allowed_135) == std::vector<unsigned>{1, 3},
          "relative MPOL_BIND {0,4} on allowed {1,3,5} must map to {1,3}");
    rejects([&] {
        (void)resolve_numa_bind_nodes(MPOL_BIND | MPOL_F_STATIC_NODES | MPOL_F_RELATIVE_NODES,
                                      make_mask({0}), allowed_13);
    });

    // 3. evaluate_numa_host_bytes on synthetic sysfs node trees
    TempDir tmp("ple-numa");
    auto write_node = [&](unsigned n, std::size_t free_kib, std::size_t file_kib,
                          std::size_t shmem_kib, std::size_t dirty_kib) {
        const std::string p = "Node " + std::to_string(n) + " ";
        tmp.write_text("multi/node" + std::to_string(n) + "/meminfo",
                       p + "MemFree: " + std::to_string(free_kib) + " kB\n" + p +
                           "FilePages: " + std::to_string(file_kib) + " kB\n" + p +
                           "Shmem: " + std::to_string(shmem_kib) + " kB\n" + p +
                           "Dirty: " + std::to_string(dirty_kib) + " kB\n" + p +
                           "Writeback: 0 kB\n" + p + "Unevictable: 0 kB\n");
    };
    tmp.write_text("single/has_memory", "0\n");
    tmp.write_text("multi/has_memory", "0-3\n");
    write_node(0, 1000, 500, 100, 50);  // 1350 KiB
    write_node(1, 60000, 4000, 0, 0);   // 64000 KiB
    write_node(2, 2000, 0, 0, 0);       // 2000 KiB
    write_node(3, 15000, 1000, 200, 0); // 15800 KiB

    // Single-node host defers to global MemAvailable/ZFS/cgroup even under seccomp EPERM/ENOSYS.
    {
        NumaPolicySnapshot snap;
        snap.policy_errno = EPERM;
        check(!evaluate_numa_host_bytes(snap, tmp.root / "single").has_value(),
              "single-node host should return nullopt even on EPERM");
        snap.policy_errno = ENOSYS;
        check(!evaluate_numa_host_bytes(snap, tmp.root / "single").has_value(),
              "single-node host should return nullopt on ENOSYS");
    }
    // Non-NUMA kernel (ENOSYS + absent sysfs + no cpuset mems) defers to global availability.
    {
        NumaPolicySnapshot snap;
        snap.policy_errno = ENOSYS;
        check(!evaluate_numa_host_bytes(snap, tmp.root / "absent").has_value(),
              "true non-NUMA kernel should return nullopt");
    }
    // Seccomp ENOSYS on a multi-node host MUST NOT bypass NUMA accounting!
    {
        NumaPolicySnapshot snap;
        snap.policy_errno        = ENOSYS;
        snap.status_mems_allowed = std::vector<unsigned>{3};
        const auto bytes         = evaluate_numa_host_bytes(snap, tmp.root / "multi");
        check(bytes.has_value() && *bytes == 15800ULL * 1024,
              "ENOSYS with single cpuset node on multi-node host must measure that node");
        snap.status_mems_allowed = std::vector<unsigned>{1, 3};
        rejects([&] { (void)evaluate_numa_host_bytes(snap, tmp.root / "multi"); },
                "errno " + std::to_string(ENOSYS));
    }
    // Hidden sysfs with cpuset mems or active get_mempolicy cannot establish single physical node.
    {
        NumaPolicySnapshot snap;
        snap.policy_errno        = ENOSYS;
        snap.status_mems_allowed = std::vector<unsigned>{0};
        rejects([&] { (void)evaluate_numa_host_bytes(snap, tmp.root / "absent"); });

        NumaPolicySnapshot ok_snap;
        ok_snap.mode         = MPOL_BIND;
        ok_snap.allowed_mask = make_mask({0});
        ok_snap.policy_mask  = make_mask({0});
        rejects([&] { (void)evaluate_numa_host_bytes(ok_snap, tmp.root / "absent"); },
                "node0/meminfo");
    }
    // Multi-node host with unrestricted policy across all memory nodes defers to global
    // availability (preserving OpenZFS ARC and cgroup accounting).
    {
        NumaPolicySnapshot snap;
        snap.mode         = MPOL_DEFAULT;
        snap.allowed_mask = make_mask({0, 1, 2, 3});
        snap.policy_mask  = make_mask({0});
        check(!evaluate_numa_host_bytes(snap, tmp.root / "multi").has_value(),
              "unrestricted multi-node policy should return nullopt");
    }
    // Multi-node host with relative bind {1} on allowed {1, 3} MUST charge node 3 (15800 KiB),
    // NOT node 1 (64000 KiB).
    {
        NumaPolicySnapshot snap;
        snap.mode         = MPOL_BIND | MPOL_F_RELATIVE_NODES;
        snap.allowed_mask = allowed_13;
        snap.policy_mask  = make_mask({1});
        const auto bytes  = evaluate_numa_host_bytes(snap, tmp.root / "multi");
        check(bytes.has_value() && *bytes == 15800ULL * 1024,
              "relative MPOL_BIND measured wrong physical node");
    }
    // EPERM on multi-node host with cpuset narrowed to one memory node measures that node.
    {
        NumaPolicySnapshot snap;
        snap.policy_errno        = EPERM;
        snap.status_mems_allowed = std::vector<unsigned>{3};
        const auto bytes         = evaluate_numa_host_bytes(snap, tmp.root / "multi");
        check(bytes.has_value() && *bytes == 15800ULL * 1024,
              "EPERM with single cpuset node should measure that node");
    }
    // EPERM on multi-node host with multiple allowed nodes fails safely with errno context.
    {
        NumaPolicySnapshot snap;
        snap.policy_errno        = EPERM;
        snap.status_mems_allowed = std::vector<unsigned>{1, 3};
        rejects([&] { (void)evaluate_numa_host_bytes(snap, tmp.root / "multi"); },
                "errno " + std::to_string(EPERM));
    }
    // Missing node meminfo reports the failing path.
    {
        NumaPolicySnapshot snap;
        snap.mode         = MPOL_BIND;
        snap.allowed_mask = make_mask({0, 1, 2, 3, 4});
        snap.policy_mask  = make_mask({4});
        tmp.write_text("multi/has_memory", "0-4\n");
        rejects([&] { (void)evaluate_numa_host_bytes(snap, tmp.root / "multi"); }, "node4/meminfo");
    }
}

void test_cgroup_memory_limit() {
    TempDir tmp("ple-cgroup");

    // 1. Cgroup v2: parent ancestor (32 GiB max, 8 GiB used => 24 GiB avail) is tighter than
    //    leaf child (64 GiB max, 4 GiB used => 60 GiB avail).
    tmp.write_text("cg_v2", "0::/system.slice/ninfer.service\n");
    tmp.write_text("mi_v2", "40 38 0:28 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n");
    constexpr std::uint64_t GiB = 1ULL << 30;
    tmp.write_text("fs/sys/fs/cgroup/system.slice/memory.max", std::to_string(32 * GiB) + "\n");
    tmp.write_text("fs/sys/fs/cgroup/system.slice/memory.current", std::to_string(8 * GiB) + "\n");
    tmp.write_text("fs/sys/fs/cgroup/system.slice/ninfer.service/memory.max",
                   std::to_string(64 * GiB) + "\n");
    tmp.write_text("fs/sys/fs/cgroup/system.slice/ninfer.service/memory.current",
                   std::to_string(4 * GiB) + "\n");
    {
        const auto avail =
            cgroup_available_memory_bytes(tmp.root / "cg_v2", tmp.root / "mi_v2", tmp.root / "fs");
        check(avail.has_value() && *avail == 24 * GiB, "cgroup v2 ancestor limit not enforced");
    }

    // 2. Clean reclaimable file cache (inactive_file + active_file - dirty - writeback) is
    //    excluded from non-reclaimable usage, and child "max" still respects ancestor.
    tmp.write_text("fs/sys/fs/cgroup/system.slice/ninfer.service/memory.max", "max\n");
    tmp.write_text("fs/sys/fs/cgroup/system.slice/memory.max", std::to_string(64 * GiB) + "\n");
    tmp.write_text("fs/sys/fs/cgroup/system.slice/memory.current", std::to_string(40 * GiB) + "\n");
    tmp.write_text("fs/sys/fs/cgroup/system.slice/memory.stat",
                   "inactive_file " + std::to_string(36 * GiB) + "\n" + "active_file " +
                       std::to_string(2 * GiB) + "\n" + "file_dirty " + std::to_string(1 * GiB) +
                       "\n" + "file_writeback 0\n");
    {
        // Reclaimable = 36 + 2 - 1 = 37 GiB; effective_used = 40 - 37 = 3 GiB; avail = 61 GiB.
        const auto avail =
            cgroup_available_memory_bytes(tmp.root / "cg_v2", tmp.root / "mi_v2", tmp.root / "fs");
        check(avail.has_value() && *avail == 61 * GiB,
              "cgroup v2 reclaimable file cache accounting mismatch");
    }

    // 3. Usage exceeding limit saturates at 0 (no unsigned underflow).
    tmp.write_text("fs/sys/fs/cgroup/system.slice/memory.stat", "inactive_file 0\n");
    tmp.write_text("fs/sys/fs/cgroup/system.slice/memory.current", std::to_string(70 * GiB) + "\n");
    {
        const auto avail =
            cgroup_available_memory_bytes(tmp.root / "cg_v2", tmp.root / "mi_v2", tmp.root / "fs");
        check(avail.has_value() && *avail == 0, "cgroup v2 saturation to 0 failed");
    }

    // 4. Cgroup-namespaced container mount (mount root is host slice, /proc/self/cgroup is "/").
    tmp.write_text("cg_ns", "0::/\n");
    tmp.write_text("mi_ns",
                   "41 38 0:28 /system.slice/docker-1.scope /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n");
    tmp.write_text("fs_ns/sys/fs/cgroup/memory.max", std::to_string(20 * GiB) + "\n");
    tmp.write_text("fs_ns/sys/fs/cgroup/memory.current", std::to_string(5 * GiB) + "\n");
    {
        const auto avail = cgroup_available_memory_bytes(tmp.root / "cg_ns", tmp.root / "mi_ns",
                                                         tmp.root / "fs_ns");
        check(avail.has_value() && *avail == 15 * GiB,
              "cgroup v2 namespaced root limit mismatch");
    }

    // 5. Multiple visible cgroup2 mounts: a narrower mount at /run/service-cgroup (with
    //    memory.max=max) must NOT hide a tighter ancestor limit visible via /sys/fs/cgroup!
    tmp.write_text("mi_multi",
                   "40 38 0:28 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n"
                   "42 38 0:28 /system.slice/ninfer.service /run/service-cgroup rw - cgroup2 cgroup2 rw\n");
    tmp.write_text("fs_multi/sys/fs/cgroup/system.slice/memory.max", std::to_string(32 * GiB) + "\n");
    tmp.write_text("fs_multi/sys/fs/cgroup/system.slice/memory.current", std::to_string(8 * GiB) + "\n");
    tmp.write_text("fs_multi/sys/fs/cgroup/system.slice/ninfer.service/memory.max", "max\n");
    tmp.write_text("fs_multi/run/service-cgroup/memory.max", "max\n");
    tmp.write_text("fs_multi/run/service-cgroup/memory.current", std::to_string(4 * GiB) + "\n");
    {
        const auto avail = cgroup_available_memory_bytes(tmp.root / "cg_v2", tmp.root / "mi_multi",
                                                         tmp.root / "fs_multi");
        check(avail.has_value() && *avail == 24 * GiB,
              "narrower cgroup bind mount hid tighter ancestor limit");
    }

    // 6. Readable finite limit with unreadable usage fails conservatively to 0 (never nullopt).
    tmp.write_text("fs_unreadable/sys/fs/cgroup/system.slice/memory.max",
                   std::to_string(32 * GiB) + "\n");
    {
        const auto avail = cgroup_available_memory_bytes(tmp.root / "cg_v2", tmp.root / "mi_v2",
                                                         tmp.root / "fs_unreadable");
        check(avail.has_value() && *avail == 0,
              "finite cgroup limit with unreadable current usage must saturate conservatively to 0");
    }

    // 7. Cgroup v1 memory controller (ignores unlimited sentinel, enforces finite ancestor).
    tmp.write_text("cg_v1", "4:memory:/pod/container\n");
    tmp.write_text("mi_v1", "50 38 0:30 / /sys/fs/cgroup/memory rw - cgroup cgroup rw,memory\n");
    tmp.write_text("fs_v1/sys/fs/cgroup/memory/pod/memory.limit_in_bytes",
                   std::to_string(16 * GiB) + "\n");
    tmp.write_text("fs_v1/sys/fs/cgroup/memory/pod/memory.usage_in_bytes",
                   std::to_string(6 * GiB) + "\n");
    tmp.write_text("fs_v1/sys/fs/cgroup/memory/pod/memory.stat",
                   "total_inactive_file " + std::to_string(2 * GiB) + "\n");
    tmp.write_text("fs_v1/sys/fs/cgroup/memory/pod/container/memory.limit_in_bytes",
                   "9223372036854771712\n");
    tmp.write_text("fs_v1/sys/fs/cgroup/memory/pod/container/memory.usage_in_bytes",
                   std::to_string(3 * GiB) + "\n");
    {
        // Effective used = 6 - 2 = 4 GiB; avail = 16 - 4 = 12 GiB.
        const auto avail = cgroup_available_memory_bytes(tmp.root / "cg_v1", tmp.root / "mi_v1",
                                                         tmp.root / "fs_v1");
        check(avail.has_value() && *avail == 12 * GiB, "cgroup v1 memory limit mismatch");
    }

    // 8. Physical telemetry stays separated from cgroup-capped planning budget.
    {
        DeviceMemorySnapshot physical{};
        physical.cuda_free_bytes        = 30 * GiB;
        physical.total_bytes            = 32 * GiB;
        physical.system_total_bytes     = 128 * GiB;
        physical.system_available_bytes = 90 * GiB;
        physical.shared_physical_memory = false;
        const auto planned = apply_cgroup_memory_limit(physical, 6 * GiB);
        check(physical.system_available_bytes == 90 * GiB, "physical telemetry was overwritten");
        check(planned.system_available_bytes == 6 * GiB,
              "apply_cgroup_memory_limit ignored cgroup cap");
        runtime::StartupMemoryBudget budget(planned, 30 * GiB, 512ULL << 20, 1 * GiB);
        check(budget.available_host(planned) == 5 * GiB,
              "StartupMemoryBudget ignored cgroup cap");
        const auto low = apply_cgroup_memory_limit(physical, 512ULL << 20);
        check(!budget.fits(low), "StartupMemoryBudget::fits ignored cgroup shortfall");
    }
}

} // namespace

int main() {
    try {
        run_geometry_and_validation(128);
        run_geometry_and_validation(160);
        test_chunked_materialization();
        test_parallel_decoder_and_prepare_service();
        test_numa_accounting();
        test_cgroup_memory_limit();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
