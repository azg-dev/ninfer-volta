#include "models/qwen4/ple/parameters.h"

#include "artifact/reader.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>

namespace ninfer::models::qwen4::ple {

void LookupParameters::require_placement(Placement placement) const {
    if (row.bf16() && placement != Placement::Host)
        throw std::invalid_argument("external BF16 PLE requires Host placement (no disk or device)");
}

LookupParameters load_external_table(const artifact::Reader& reader, const LookupParameters& main,
                                     std::uint32_t vocabulary, std::int32_t eos) {
    using namespace artifact;
    static_assert(std::endian::native == std::endian::little);
    if (eos < 0) throw ArtifactError("external PLE requires nonnegative model eos_token_id");
    const auto& dir       = reader.directory();
    const auto& component = dir.component("ngram");
    const auto& c         = component.config;
    const auto binding    = dir.bindings.find("ngram/table");
    if (dir.components.size() != 1 || component.target || !component.resources.empty() ||
        !dir.uses.empty() || dir.bindings.size() != 1 || binding == dir.bindings.end() ||
        !binding->second.whole_object || dir.objects.size() != 1 || dir.files.size() != 1)
        throw ArtifactError("expected one complete standalone ngram/table tensor");
    require_members(c,
                    {"architectures", "model_type", "vocab_size", "eos_token_id", "ngram_size",
                     "heads_per_ngram", "row_width", "rows", "multipliers", "head_vocab",
                     "head_offset", "format", "table_sha256"},
                    {}, "external PLE config");
    if (c.at("architectures") != Json::array({"Qwen4ExpNgramTable"}) ||
        c.at("model_type") != "qwen4_exp_ngram" || c.at("format") != "bf16")
        throw ArtifactError("expected Qwen4ExpNgramTable in BF16 format");
    auto check = [&](const char* key, std::uint64_t expected) {
        if (require_u64(c.at(key), key) != expected)
            throw ArtifactError(std::string("external PLE differs from model: ") + key);
    };
    check("vocab_size", vocabulary);
    check("eos_token_id", static_cast<std::uint64_t>(eos));
    check("ngram_size", 3);
    check("heads_per_ngram", kHeads / 2);
    check("rows", main.rows);
    check("row_width", main.row.elements);

    // Multipliers follow the signed 64-bit contract of ple_hash_controls (negative values
    // are valid; unsigned two's-complement 64-bit bit patterns are also normalized explicitly).
    {
        const auto& values = c.at("multipliers");
        if (!values.is_array() || values.size() != main.hash.multipliers.size())
            throw ArtifactError("invalid external PLE controls: multipliers");
        for (std::size_t i = 0; i < main.hash.multipliers.size(); ++i) {
            const auto& entry = values[i];
            if (!entry.is_number_integer())
                throw ArtifactError("multipliers must contain 64-bit integers");
            const std::int64_t parsed =
                entry.is_number_unsigned()
                    ? std::bit_cast<std::int64_t>(entry.get<std::uint64_t>())
                    : entry.get<std::int64_t>();
            if (parsed != main.hash.multipliers[i])
                throw ArtifactError("external PLE hash mismatch: multipliers");
        }
    }
    auto u64_controls = [&](const char* key, const auto& expected) {
        const auto& values = c.at(key);
        if (!values.is_array() || values.size() != expected.size())
            throw ArtifactError(std::string("invalid external PLE controls: ") + key);
        for (std::size_t i = 0; i < expected.size(); ++i)
            if (require_u64(values[i], key) != static_cast<std::uint64_t>(expected[i]))
                throw ArtifactError(std::string("external PLE hash mismatch: ") + key);
    };
    u64_controls("head_vocab", main.hash.vocab_sizes);
    u64_controls("head_offset", main.hash.offsets);

    LookupParameters out{};
    out.row          = {main.row.elements, Encoding::Bf16};
    out.rows         = main.rows;
    out.hash         = main.hash;
    out.table_sha256 = require_id(c.at("table_sha256"), "table_sha256");
    if (out.table_sha256.size() != 64 ||
        out.table_sha256.find_first_not_of("0123456789abcdef") != std::string::npos)
        throw ArtifactError("invalid external PLE table_sha256");
    const auto handle    = binding->second.parts.front().object;
    const auto& geometry = reader.geometry(handle);
    if (!out.row.supported() || !out.rows || out.rows > std::numeric_limits<std::uint32_t>::max() ||
        geometry.format != QType::BF16 || geometry.layout != QuantLayout::Contiguous ||
        geometry.shape != Shape{out.rows, out.row.elements} || dir.tensor(handle).offset != 0 ||
        geometry.bytes != checked_mul(out.rows, out.row.bytes(), "BF16 PLE bytes") ||
        geometry.bytes != dir.payload_bytes)
        throw ArtifactError("external PLE requires complete contiguous_le_v1 BF16 rows");
    out.shards.push_back({handle, geometry, out.rows, 0});
    out.external_artifact_id = reader.artifact_id();
    return out;
}

std::size_t LookupParameters::shard_index(std::uint32_t global_row) const {
    if (global_row >= rows) throw std::out_of_range("PLE global row exceeds table");
    return std::upper_bound(shards.begin(), shards.end(), global_row,
                            [](auto row, const TableShard& shard) { return row < shard.row_end; }) -
           shards.begin();
}

LookupParameters load_lookup_parameters(const artifact::Reader& reader,
                                        const artifact::Binding& table,
                                        std::span<const std::byte> controls,
                                        HashGeometry hash_geometry) {
    using namespace artifact;
    if (hash_geometry.ngram_size != 3 || hash_geometry.heads_per_ngram != kHeads / 2)
        throw ArtifactError(
            "PLE hash controls v1 require eight heads for each of 2-gram and 3-gram");
    if (table.parts.empty()) throw ArtifactError("PLE table has no shards");
    LookupParameters result{};
    result.shards.reserve(table.parts.size());
    for (const auto& part : table.parts) {
        const auto& geometry = reader.geometry(part.object);
        if (result.shards.empty() && geometry.shape.size() == 2 &&
            geometry.shape[1] <= kMaxRowElements)
            result.row.elements = static_cast<std::uint32_t>(geometry.shape[1]);
        if (geometry.format != QType::NF4_G16_E4M3FN ||
            geometry.layout != QuantLayout::RowPagedG16_4K || geometry.shape.size() != 2 ||
            !result.row.supported() || geometry.shape[1] != result.row.elements || part.begin ||
            part.end != geometry.elements) {
            throw ArtifactError("PLE requires complete NF4 shards of a common width (128 or 160)");
        }
        result.rows = checked_add(result.rows, geometry.shape[0], "PLE rows");
        std::array<std::byte, 4> word{};
        reader.read_into(checked_add(reader.directory().tensor(part.object).offset,
                                     geometry.matrix_scale_offset, "PLE divisor offset"),
                         word);
        const auto divisor = std::bit_cast<float>(read_u32_le(word.data()));
        if (!(divisor > 0) || !std::isfinite(divisor)) {
            throw ArtifactError("PLE requires a positive finite divisor");
        }
        result.shards.push_back({part.object, geometry, result.rows, divisor});
    }
    if (result.rows > std::numeric_limits<std::uint32_t>::max() ||
        checked_mul(result.rows, result.row.elements, "PLE elements") != table.elements) {
        throw ArtifactError("PLE table logical extent is inconsistent");
    }
    if (controls.size() != 280) throw ArtifactError("invalid PLE hash controls resource");
    auto word = [&](std::size_t i) {
        return std::bit_cast<std::int64_t>(read_u64_le(controls.data() + 8 * i));
    };
    auto& hash = result.hash;
    for (std::size_t i = 0; i < 3; ++i) hash.multipliers[i] = word(i);
    for (std::size_t i = 0; i < kHeads; ++i) {
        hash.vocab_sizes[i] = word(3 + i);
        hash.offsets[i]     = word(19 + i);
        if (hash.vocab_sizes[i] <= 0 || hash.offsets[i] < 0 ||
            std::uint64_t(hash.offsets[i]) > result.rows ||
            std::uint64_t(hash.vocab_sizes[i]) > result.rows - hash.offsets[i]) {
            throw ArtifactError("PLE hash head exceeds table rows");
        }
    }
    return result;
}

} // namespace ninfer::models::qwen4::ple
