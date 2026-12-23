#pragma once

// Preallocated CPU reference receiver. Not installed in the distributed worker.
#include "distributed/wire.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace dual_v100 {
namespace wire = ninfer::distributed::wire;

struct Window {
    std::uint64_t id;
    std::uint64_t generation;
    std::uint32_t width;
    std::uint32_t columns;
    std::uint32_t valid;
};

inline wire::Bytes encode(Window m) {
    wire::Encoder out;
    out.u8(1); // One text-only row, BF16 little-endian words.
    out.u64(m.id);
    out.u64(m.generation);
    out.u32(m.width);
    out.u32(m.columns);
    out.u32(m.valid);
    return std::move(out).take();
}

class Receiver {
public:
    explicit Receiver(std::span<std::byte> storage) : storage_(storage) {}

    void begin(std::span<const std::byte> metadata) {
        if (active_) throw std::logic_error("window still owns receive storage");
        wire::Decoder in(metadata);
        if (in.u8() != 1) throw std::invalid_argument("unknown PLE metadata version");
        const Window m{in.u64(), in.u64(), in.u32(), in.u32(), in.u32()};
        in.finish();
        if (m.id <= window_.id || m.generation <= generation_ || (m.width != 2048 && m.width != 2560) ||
            !m.valid || m.valid > m.columns || m.columns > storage_.size() / (2 * m.width))
            throw std::invalid_argument("invalid PLE window geometry or generation");
        window_ = m;
        expected_ = std::size_t(m.columns) * 2 * m.width;
        received_ = 0;
        active_ = true;
        ready_ = false;
    }

    void append(std::uint64_t id, std::uint64_t offset, std::span<const std::byte> bytes) {
        check(id);
        if (ready_ || offset != received_ || bytes.empty() || bytes.size() % 2 ||
            bytes.size() > (256U << 10) || bytes.size() > expected_ - received_)
            throw std::invalid_argument("invalid PLE chunk");
        std::copy(bytes.begin(), bytes.end(), storage_.begin() + received_);
        received_ += bytes.size();
    }

    void seal(std::uint64_t id) {
        check(id);
        if (ready_ || received_ != expected_)
            throw std::logic_error("incomplete or already sealed PLE window");
        const auto used = std::size_t(window_.valid) * 2 * window_.width;
        const auto padding = storage_.subspan(used, expected_ - used);
        if (!std::ranges::all_of(padding, [](auto b) { return b == std::byte{0}; }))
            throw std::invalid_argument("non-zero PLE padding");
        ready_ = true;
    }

    std::span<const std::byte> view(std::uint64_t id) const {
        check(id);
        if (!ready_) throw std::logic_error("PLE window not ready");
        return storage_.first(expected_);
    }

    // Caller confirms device retirement (or abort with no live readers).
    void release(std::uint64_t id) {
        check(id);
        generation_ = window_.generation;
        active_ = false;
        ready_ = false;
    }

private:
    void check(std::uint64_t id) const {
        if (!active_ || id != window_.id) throw std::logic_error("unknown PLE window");
    }
    std::span<std::byte> storage_;
    Window window_{};
    std::uint64_t generation_ = 0;
    std::size_t expected_ = 0, received_ = 0;
    bool active_ = false, ready_ = false;
};
} // namespace dual_v100
