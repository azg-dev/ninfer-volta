#pragma once

#include "artifact/framing.h"
#include "artifact/schema.h"
#include "core/weight_view.h"

#include <array>
#include <optional>
#include <span>
#include <string>

namespace ninfer::artifact {
class Reader;
}

namespace ninfer::models::qwen4::ple {

enum class Placement { Disk, Device, Host };

inline constexpr std::uint32_t kHeads          = 16;
inline constexpr std::uint32_t kMaxRowElements = 160;
inline constexpr std::size_t kMaxNf4RowBytes      = kMaxRowElements * 9 / 16;

enum class Encoding { Nf4, Bf16 };

struct RowGeometry {
    std::uint32_t elements = 0;
    Encoding encoding = Encoding::Nf4;

    [[nodiscard]] bool supported() const noexcept { return elements == 128 || elements == 160; }

    [[nodiscard]] bool bf16() const noexcept { return encoding == Encoding::Bf16; }

    [[nodiscard]] std::size_t bytes() const noexcept {
        return bf16() ? elements * sizeof(std::uint16_t) : elements * 9 / 16;
    }

    [[nodiscard]] std::uint32_t embedding_elements() const noexcept { return kHeads * elements; }

    [[nodiscard]] std::size_t embedding_bytes() const noexcept {
        return embedding_elements() * sizeof(std::uint16_t);
    }
};

struct HashGeometry {
    std::uint32_t ngram_size, heads_per_ngram;
};

struct HashControls {
    std::array<std::int64_t, 3> multipliers;
    std::array<std::int64_t, kHeads> vocab_sizes;
    std::array<std::int64_t, kHeads> offsets;
};

struct TableShard {
    artifact::ObjectHandle object;
    WeightGeometry geometry;
    std::uint64_t row_end;
    float divisor;
};

// Immutable lookup parameters in binding order. Representation and logical rows do not
// prescribe residency. Object handles belong to the Reader used to load these parameters
// (or to the external Reader matching external_artifact_id when row.bf16() is true).
struct LookupParameters {
    HashControls hash;
    std::vector<TableShard> shards;
    std::uint64_t rows;
    RowGeometry row;
    std::optional<artifact::ArtifactId> external_artifact_id;
    std::string table_sha256;

    void require_placement(Placement placement) const;

    [[nodiscard]] std::size_t shard_index(std::uint32_t global_row) const;
};

// Validates a standalone external BF16 table Reader against the model's addressing contract.
// The model supplies the addressing contract, never the external table.
// The caller retains ownership of the Reader until materialization completes.
[[nodiscard]] LookupParameters load_external_table(const artifact::Reader& reader,
                                                   const LookupParameters& main,
                                                   std::uint32_t vocabulary, std::int32_t eos);

// Parses controls and reads divisors, without materializing table rows or opening I/O backing.
// The supported representation is complete NF4_G16_E4M3FN/RowPagedG16_4K shards with a common width
// of 128 or 160.
[[nodiscard]] LookupParameters load_lookup_parameters(const artifact::Reader&,
                                                      const artifact::Binding& table,
                                                      std::span<const std::byte> controls,
                                                      HashGeometry);

} // namespace ninfer::models::qwen4::ple
