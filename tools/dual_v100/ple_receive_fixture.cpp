#include "ple_receive_fixture.h"

#include <iostream>
#include <vector>

using namespace dual_v100;

void require(bool condition) {
    if (!condition) throw std::logic_error("unexpected test outcome");
}

template<class Function> void rejects(Function run) {
    try {
        run();
    } catch (const std::logic_error&) {
        return;
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::logic_error("invalid receive operation was accepted");
}

int main() {
    for (const auto width : {2048U, 2560U}) {
        const auto stride = width * 2;
        wire::Bytes backing(stride * 3, std::byte{0xcc});
        wire::Bytes payload(stride * 2);
        payload[1] = std::byte{0x80}; // Signed zero in a live word.
        Receiver r({backing.data(), payload.size()});
        const Window window{1, 1, width, 2, 1};
        auto frame = encode(window);
        frame.push_back(std::byte{42});
        rejects([&] { r.begin(frame); });
        frame.pop_back();
        rejects([&] { r.begin(encode({1, 1, width, 3, 1})); });
        r.begin(frame);
        rejects([&] { r.begin(frame); });
        rejects([&] { (void)r.view(1); });
        rejects([&] { r.append(1, 2, payload); });
        rejects([&] { r.append(2, 0, payload); });
        rejects([&] { r.append(1, 0, std::span(payload).first(3)); });
        r.append(1, 0, std::span(payload).first(stride));
        rejects([&] { r.seal(1); });
        rejects([&] { r.append(1, 0, payload); });
        r.append(1, stride, std::span(payload).subspan(stride));
        r.seal(1);
        require(std::ranges::equal(r.view(1), payload));
        require(backing.back() == std::byte{0xcc});
        rejects([&] { r.seal(1); });
        r.release(1);
        rejects([&] { r.begin(frame); });
        rejects([&] { (void)r.view(1); });
        rejects([&] { r.begin(encode({1, 2, width, 2, 1})); });
        r.begin(encode({2, 2, width, 2, 1}));
        payload.back() = std::byte{0x80}; // Negative zero is not positive-zero padding.
        r.append(2, 0, payload);
        rejects([&] { r.seal(2); });
        r.release(2); // Simulates abort before any consumer acquired the view.
        r.begin(encode({3, 3, width, 2, 1}));
        payload.back() = std::byte{0};
        r.append(3, 0, payload);
        r.seal(3);
        require(std::ranges::equal(r.view(3), payload));
    }
    std::cout << "PLE receiver: both widths, exact bytes, capacity, padding and retirement passed\n";
}
