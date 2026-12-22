// CPU-only exercise of the existing NInfer InputTransfers and wire codec.
#include "runtime/executor/input.h"

#include <array>
#include <iostream>
#include <stdexcept>

namespace dist = ninfer::distributed;
namespace rt = ninfer::runtime;
namespace wire = dist::wire;

void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

struct Receiver {
    bool begun = false;
    bool ended = false;
    wire::Bytes bytes;
};

struct Sender {
    std::array<Receiver, 2> ranks;
    unsigned credits = 1;
    unsigned blocked = 0;

    bool try_send(std::span<const dist::OutgoingMessage> messages, dist::Traffic traffic) {
        require(messages.size() == 1 && traffic == dist::Traffic::Input, "wrong transport lane");
        if (!credits) {
            ++blocked;
            return false;
        }
        --credits;
        const auto& [rank, packet] = messages.front();
        auto& state = ranks.at(rank);
        require(packet->epoch == 7 && !state.ended, "wrong epoch or post-end message");
        wire::Decoder in(packet->payload);
        require(in.u64() == 9, "resource identity changed");
        if (packet->kind == wire::Kind::InputBegin) {
            const auto meta = in.bytes();
            require(!state.begun && meta.size() == 1 && meta[0] == std::byte{42}, "bad begin");
            state.begun = true;
        } else if (packet->kind == wire::Kind::InputChunk) {
            require(state.begun && in.u64() == 0 && in.u64() == state.bytes.size(), "bad chunk order");
            const auto chunk = in.bytes();
            require(!chunk.empty() && chunk.size() <= (256U << 10), "bad chunk size");
            state.bytes.insert(state.bytes.end(), chunk.begin(), chunk.end());
        } else {
            require(packet->kind == wire::Kind::InputEnd && state.begun, "bad end");
            state.ended = true;
        }
        in.finish();
        return true;
    }
};

int main() {
    constexpr std::size_t size = (600U << 10) + 2;
    auto bytes = std::make_shared<wire::Bytes>(size);
    for (std::size_t i = 0; i < size; ++i) (*bytes)[i] = std::byte(i % 251);
    const auto expected = *bytes;
    const std::weak_ptr<wire::Bytes> owner = bytes;
    rt::InputTransfers transfers;
    const auto keys = transfers.begin({{0, 9, {std::byte{42}}, {*bytes}, bytes},
                                       {1, 9, {std::byte{42}}, {*bytes}, bytes}});
    bytes.reset();
    Sender sender;
    for (unsigned rounds = 0; rounds < 32 && !sender.ranks[1].ended; ++rounds) {
        sender.credits = 1;
        transfers.progress(sender, 7);
    }
    require(sender.blocked && sender.ranks[0].ended && sender.ranks[1].ended,
            "did not exercise both rank sends and backpressure");
    for (const auto& rank : sender.ranks) require(rank.bytes == expected, "payload changed");
    require(!transfers.ready(keys) && !owner.expired(), "transport readiness before ack");
    transfers.complete(1, 9);
    require(!transfers.ready(keys) && !owner.expired(), "one rank released shared host owner");
    transfers.complete(0, 9);
    require(transfers.ready(keys) && owner.expired(), "both transport acks did not release owner");
    transfers.release(9);
    std::cout << "Two ranks, 3 bounded chunks each, backpressure and both transport acks passed\n";
}
