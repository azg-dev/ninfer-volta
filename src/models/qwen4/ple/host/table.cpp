#include "models/qwen4/ple/host/table.h"

#include "artifact/reader.h"

#include <algorithm>
#include <cstring>
#include <sys/mman.h>

namespace ninfer::models::qwen4::ple::host {
namespace {

constexpr std::size_t kArtifactPage = 4096;

std::size_t packed_bytes(const LookupParameters& params) {
    return artifact::checked_mul(params.rows, params.row.bytes(), "PLE Host rows");
}


} // namespace

std::size_t Table::memory_bytes(const LookupParameters& params) {
    if (params.shards.empty() || !params.row.supported())
        throw std::invalid_argument("invalid PLE Host table geometry");
    using artifact::checked_add;
    using artifact::checked_mul;
    return checked_add(
        packed_bytes(params),
        checked_add(sizeof(Table),
                    checked_mul(params.shards.size(), sizeof(Shard), "PLE Host LUTs"),
                    "PLE Host metadata"),
        "PLE Host table");
}

Table::Table(const artifact::Reader& reader, const LookupParameters& params)
    : row_(params.row), hash_(params.hash), rows_(params.rows), uniform_shard_rows_(0),
      bytes_(memory_bytes(params)) {
    uniform_shard_rows_               = params.shards.front().geometry.shape[0];
    constexpr std::size_t block_pages = 512;
    if (row_.bf16()) {
        if (!params.external_artifact_id || !reader.directory().components.contains("ngram") ||
            reader.directory().components.contains("text") ||
            reader.artifact_id() != *params.external_artifact_id || params.shards.size() != 1)
            throw artifact::ArtifactError("BF16 PLE requires its matching external table reader");
        const auto& shard  = params.shards.front();
        const auto& tensor = reader.directory().tensor(shard.object);
        const auto& geom   = reader.geometry(shard.object);
        if (tensor.offset != 0 || geom.format != QType::BF16 ||
            geom.layout != QuantLayout::Contiguous || geom.shape != shard.geometry.shape ||
            geom.bytes != shard.geometry.bytes)
            throw artifact::ArtifactError("BF16 PLE reader geometry differs from parameters");
    }
    std::unique_ptr<std::byte[]> scratch;
    if (!row_.bf16())
        scratch = std::make_unique_for_overwrite<std::byte[]>(block_pages * kArtifactPage);
    shards_.reserve(params.shards.size());
    for (const auto& shard : params.shards) {
        const auto& tensor   = reader.directory().tensor(shard.object);
        const auto& geometry = shard.geometry;
        const auto rows      = geometry.shape[0];
        if (rows != uniform_shard_rows_) uniform_shard_rows_ = 0;
        constexpr std::size_t alignment = 2U << 20;
        const auto size = artifact::checked_mul(rows, row_.bytes(), "PLE Host shard");
        void* address   = nullptr;
        if (posix_memalign(&address, alignment, size) != 0) throw std::bad_alloc();
        std::unique_ptr<std::byte, Shard::Free> data(static_cast<std::byte*>(address));
        // Advisory only. The immutable backing stays pageable on kernels without THP.
        (void)madvise(address, size, MADV_HUGEPAGE);
        try {
            if (row_.bf16()) {
                // Read directly into the final pageable allocation. No scale data or LUT.
                constexpr std::size_t chunk = 16U << 20;
                for (std::size_t first = 0; first < size; first += chunk) {
                    const auto bytes = std::min(chunk, size - first);
                    reader.read_into(tensor.offset + first, {data.get() + first, bytes});
                    read_bytes_ += bytes;
                }
                shards_.push_back({std::move(data), std::nullopt, shard.row_end});
                continue;
            }
            const auto lut   = make_nf4_bf16_lut(shard.divisor);
            const auto pages = geometry.page_count;
            for (std::uint64_t first = 0; first < pages; first += block_pages) {
                const auto count = std::min<std::uint64_t>(block_pages, pages - first);
                const auto bytes = count * kArtifactPage;
                reader.read_into(tensor.offset + first * kArtifactPage, {scratch.get(), bytes});
                read_bytes_ += bytes;
                for (std::uint64_t p = 0; p < count; ++p) {
                    const auto row   = (first + p) * geometry.rows_per_page;
                    const auto valid = std::min<std::uint64_t>(rows - row, geometry.rows_per_page);
                    const auto* encoded = scratch.get() + p * kArtifactPage;
                    for (std::size_t r = 0; r < valid; ++r) {
                        const auto* end = encoded + (r + 1) * row_.bytes();
                        if (std::any_of(end - row_.elements / 16, end,
                                        [](std::byte s) { return s >= std::byte{127}; }))
                            throw std::invalid_argument("invalid NF4 scale word");
                    }
                    std::memcpy(data.get() + row * row_.bytes(), scratch.get() + p * kArtifactPage,
                                valid * row_.bytes());
                }
            }
            shards_.push_back({std::move(data), lut, shard.row_end});
        } catch (const std::exception& e) {
            throw artifact::ArtifactError(tensor.id + ": " + e.what());
        }
    }
}

Table::Row Table::locate(std::uint32_t global_row) const {
    if (global_row >= rows_) throw std::out_of_range("PLE global row exceeds table");
    const auto index =
        uniform_shard_rows_
            ? std::size_t(global_row / uniform_shard_rows_)
            : std::size_t(
                  std::upper_bound(shards_.begin(), shards_.end(), global_row,
                                   [](auto row, const Shard& shard) { return row < shard.end; }) -
                  shards_.begin());
    const auto local  = global_row - (index ? shards_[index - 1].end : 0);
    const auto& shard = shards_[index];
    return {&shard, shard.rows.get() + local * row_.bytes()};
}

void Table::decode_row(std::uint32_t global_row, std::span<std::uint16_t> output) const {
    if (output.size() != row_.elements) throw std::invalid_argument("invalid PLE Host row width");
    copy_row(locate(global_row), output);
}

void Table::copy_row(Row row, std::span<std::uint16_t> output) const {
    if (row_.bf16())
        std::memcpy(output.data(), row.encoded, row_.bytes());
    else
        decode_nf4_row_validated({row.encoded, row_.bytes()}, *row.shard->lut, output);
}

void Table::decode_rows(std::span<const RowRequest> requests,
                        std::span<std::uint16_t> output) const {
    // Issue independent cache misses for one token's heads before resolving its scales.
    std::array<Row, kHeads> batch;
    while (!requests.empty()) {
        const auto count = std::min(requests.size(), batch.size());
        for (std::size_t i = 0; i < count; ++i) {
            batch[i] = locate(requests[i].row);
            if (requests[i].destination >= output.size() / row_.elements)
                throw std::out_of_range("PLE Host destination exceeds output");
            __builtin_prefetch(batch[i].encoded, 0, 3);
            if (row_.bf16())
                for (std::size_t j = 64; j + 64 < row_.bytes(); j += 64)
                    __builtin_prefetch(batch[i].encoded + j, 0, 3);
            __builtin_prefetch(batch[i].encoded + row_.bytes() - 1, 0, 3);
        }
        for (std::size_t i = 0; i < count; ++i)
            copy_row(batch[i], output.subspan(std::size_t(requests[i].destination) * row_.elements,
                                              row_.elements));
        requests = requests.subspan(count);
    }
}

} // namespace ninfer::models::qwen4::ple::host
