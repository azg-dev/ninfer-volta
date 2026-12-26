// CPU adapter for the production Reader and symbolic byte-copy planner.
#include "artifact/encoded_slice.h"
#include "artifact/reader.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace a = ninfer::artifact;

namespace {
std::uint64_t number(std::string_view word) {
    std::uint64_t out = 0;
    const auto [stop, err] = std::from_chars(word.data(), word.data() + word.size(), out);
    if (err != std::errc{} || stop != word.data() + word.size() || out > 1024)
        throw std::runtime_error("fixture coordinate out of bounds");
    return out;
}
} // namespace

int main(int argc, char** argv) try {
    if (argc < 6) throw std::runtime_error("expected artifact, output, mode and coordinates");
    const a::Reader reader(argv[1]);
    const auto source = reader.find("source");
    const std::string_view mode(argv[3]);
    a::EncodedTensor plan;
    if (mode == "whole" && argc == 6) {
        plan = a::whole_tensor(reader, source);
        if (plan.whole_object != source) throw std::runtime_error("whole marker not set");
    } else if (mode == "slices" && argc >= 12 && (argc - 6) % 6 == 0) {
        const std::array shape{number(argv[4]), number(argv[5])};
        std::vector<a::MatrixSlice> slices;
        for (int i = 6; i < argc; i += 6)
            slices.push_back({source, number(argv[i]), number(argv[i + 1]), number(argv[i + 2]),
                              number(argv[i + 3]), number(argv[i + 4]), number(argv[i + 5])});
        plan = a::slice_tensor(reader, shape, slices);
        if (plan.whole_object) throw std::runtime_error("slice marked as whole");
    } else {
        throw std::runtime_error("unknown or incomplete fixture request");
    }
    // The test interpreter is intentionally separate from the runtime materializer. Audit every
    // destination byte for coverage and bounds before it leaves the fixture.
    const auto original = reader.read_object(source);
    std::vector<std::byte> out(plan.geometry.bytes);
    std::vector<bool> written(out.size());
    for (const auto& c : plan.copies) {
        if (c.object != source) throw std::runtime_error("unexpected source object");
        for (std::uint64_t i = 0; i < c.count; ++i) {
            const auto from = c.source + i * c.source_stride;
            const auto to = c.destination + i * c.destination_stride;
            if (from > original.size() || c.bytes > original.size() - from || to > out.size() ||
                c.bytes > out.size() - to)
                throw std::runtime_error("encoded byte copy exceeds bounds");
            for (std::uint64_t j = 0; j < c.bytes; ++j) {
                if (written[to + j]) throw std::runtime_error("encoded byte copy overlaps");
                written[to + j] = true;
                out[to + j] = original[from + j];
            }
        }
    }
    if (std::find(written.begin(), written.end(), false) != written.end())
        throw std::runtime_error("encoded byte copy left a gap");
    std::ofstream output(argv[2], std::ios::binary);
    output.write(reinterpret_cast<const char*>(out.data()), out.size());
    if (!output) throw std::runtime_error("could not write planned bytes");
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
