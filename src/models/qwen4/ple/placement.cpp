#include "models/qwen4/ple/placement.h"
#include "core/platform.h"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <linux/mempolicy.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/syscall.h>
#include <unistd.h>

namespace ninfer::models::qwen4::ple {
namespace {

std::size_t saturating_add(std::size_t a, std::size_t b) noexcept {
    return a > std::numeric_limits<std::size_t>::max() - b
               ? std::numeric_limits<std::size_t>::max()
               : a + b;
}

std::size_t saturating_mul_kib(std::size_t kib) noexcept {
    constexpr std::size_t kMaxKib = std::numeric_limits<std::size_t>::max() / 1024;
    return kib > kMaxKib ? std::numeric_limits<std::size_t>::max() : kib * 1024;
}

std::string_view trim_ascii(std::string_view text) noexcept {
    while (!text.empty() && (text.front() == ' ' || text.front() == '\t' ||
                             text.front() == '\n' || text.front() == '\r'))
        text.remove_prefix(1);
    while (!text.empty() && (text.back() == ' ' || text.back() == '\t' ||
                             text.back() == '\n' || text.back() == '\r'))
        text.remove_suffix(1);
    return text;
}

std::optional<unsigned> parse_unsigned_strict(std::string_view text) noexcept {
    if (text.empty()) return std::nullopt;
    unsigned value    = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size()) return std::nullopt;
    return value;
}

std::vector<unsigned> mask_to_nodes(std::span<const unsigned long> mask) {
    constexpr unsigned kBits = sizeof(unsigned long) * 8;
    std::vector<unsigned> nodes;
    for (std::size_t word_index = 0; word_index < mask.size(); ++word_index) {
        auto word = mask[word_index];
        while (word) {
            const auto bit = static_cast<unsigned>(__builtin_ctzl(word));
            nodes.push_back(static_cast<unsigned>(word_index * kBits + bit));
            word &= word - 1;
        }
    }
    return nodes;
}

std::vector<unsigned> intersect_sorted(const std::vector<unsigned>& a,
                                       const std::vector<unsigned>& b) {
    std::vector<unsigned> out;
    std::set_intersection(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(out));
    return out;
}

std::optional<std::vector<unsigned>> read_node_list_file(const std::filesystem::path& path) {
    std::ifstream file(path);
    if (!file) return std::nullopt;
    std::string line;
    if (!std::getline(file, line)) return std::nullopt;
    return parse_node_list(line);
}

std::optional<std::vector<unsigned>>
read_status_mems_allowed(const std::filesystem::path& proc_status) {
    std::ifstream file(proc_status);
    if (!file) return std::nullopt;
    constexpr std::string_view kPrefix = "Mems_allowed_list:";
    for (std::string line; std::getline(file, line);) {
        if (line.size() >= kPrefix.size() && line.compare(0, kPrefix.size(), kPrefix) == 0)
            return parse_node_list(std::string_view(line).substr(kPrefix.size()));
    }
    return std::nullopt;
}

std::string errno_description(int err) {
    const char* msg = std::strerror(err);
    return "errno " + std::to_string(err) + " (" + (msg ? msg : "unknown error") + ")";
}

} // namespace

std::optional<std::vector<unsigned>> parse_node_list(std::string_view text) {
    text = trim_ascii(text);
    std::vector<unsigned> nodes;
    if (text.empty()) return nodes;
    std::size_t pos = 0;
    while (pos <= text.size()) {
        const auto comma = text.find(',', pos);
        const auto token = trim_ascii(
            comma == std::string_view::npos ? text.substr(pos) : text.substr(pos, comma - pos));
        if (token.empty()) return std::nullopt;
        const auto dash = token.find('-');
        if (dash == std::string_view::npos) {
            const auto node = parse_unsigned_strict(token);
            if (!node) return std::nullopt;
            nodes.push_back(*node);
        } else {
            if (token.find('-', dash + 1) != std::string_view::npos) return std::nullopt;
            const auto first = parse_unsigned_strict(token.substr(0, dash));
            const auto last  = parse_unsigned_strict(token.substr(dash + 1));
            if (!first || !last || *first > *last || (*last - *first) > 65535U)
                return std::nullopt;
            for (unsigned n = *first;; ++n) {
                nodes.push_back(n);
                if (n == *last) break;
            }
        }
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    std::sort(nodes.begin(), nodes.end());
    nodes.erase(std::unique(nodes.begin(), nodes.end()), nodes.end());
    return nodes;
}

std::vector<unsigned> resolve_numa_bind_nodes(int mode, std::span<const unsigned long> policy_mask,
                                              std::span<const unsigned long> allowed_mask) {
    const bool is_static   = (mode & MPOL_F_STATIC_NODES) != 0;
    const bool is_relative = (mode & MPOL_F_RELATIVE_NODES) != 0;
    if (is_static && is_relative)
        throw HostRamBudgetError(
            "BF16 PLE observed invalid NUMA policy flags (both static and relative)");
    const auto allowed_nodes = mask_to_nodes(allowed_mask);
    if ((mode & ~MPOL_MODE_FLAGS) != MPOL_BIND || allowed_nodes.empty()) return allowed_nodes;
    const auto policy_nodes = mask_to_nodes(policy_mask);
    if (policy_nodes.empty()) return allowed_nodes;
    if (is_relative) {
        // Matches Linux mpol_relative_nodemask(): fold policy bits modulo |allowed|,
        // then map each folded index onto the corresponding ordered allowed physical node.
        std::vector<unsigned> mapped;
        mapped.reserve(policy_nodes.size());
        const auto count = allowed_nodes.size();
        for (const unsigned bit : policy_nodes) mapped.push_back(allowed_nodes[bit % count]);
        std::sort(mapped.begin(), mapped.end());
        mapped.erase(std::unique(mapped.begin(), mapped.end()), mapped.end());
        return mapped;
    }
    // Ordinary MPOL_BIND and MPOL_F_STATIC_NODES intersect with allowed physical nodes;
    // when a static policy has no overlap with the current cpuset, Linux falls back to allowed.
    auto effective = intersect_sorted(policy_nodes, allowed_nodes);
    return effective.empty() ? allowed_nodes : effective;
}

std::size_t read_numa_node_available_bytes(const std::filesystem::path& node_meminfo_path) {
    errno = 0;
    std::ifstream file(node_meminfo_path);
    if (!file.is_open()) {
        const int err = errno;
        throw HostRamBudgetError("BF16 PLE cannot open NUMA node meminfo '" +
                                 node_meminfo_path.string() + "': " + errno_description(err));
    }
    std::size_t free = 0, cache = 0, unavailable = 0;
    bool found = false;
    for (std::string line; std::getline(file, line);) {
        std::istringstream fields(line);
        std::string prefix, index, key;
        std::size_t kib = 0;
        if (!(fields >> prefix >> index >> key >> kib)) continue;
        if (key == "MemFree:") {
            free  = kib;
            found = true;
        } else if (key == "FilePages:") {
            cache = kib;
        } else if (key == "Shmem:" || key == "Dirty:" || key == "Writeback:" ||
                   key == "Unevictable:") {
            unavailable = saturating_add(unavailable, kib);
        }
    }
    if (!found)
        throw HostRamBudgetError("BF16 PLE could not parse MemFree from NUMA node meminfo '" +
                                 node_meminfo_path.string() + "'");
    // Estimate reclaimable file pages (including a recently downloaded table). The global
    // MemAvailable/cgroup ceiling and the additional 8 GiB PLE reserve both still apply.
    const auto reclaimable = cache - std::min(cache, unavailable);
    return saturating_mul_kib(saturating_add(free, reclaimable));
}

std::optional<std::size_t> evaluate_numa_host_bytes(const NumaPolicySnapshot& snapshot,
                                                    const std::filesystem::path& sys_node_root) {
    const auto memory_nodes = read_node_list_file(sys_node_root / "has_memory");
    if (memory_nodes && memory_nodes->size() == 1) {
        // Single memory-bearing node: no NUMA sub-node restriction is possible, so global
        // MemAvailable (including ZFS ARC and cgroup limits) is already authoritative.
        return std::nullopt;
    }

    std::error_code ec;
    const bool sys_node_absent = !std::filesystem::exists(sys_node_root, ec) && !ec;

    if (snapshot.policy_errno != 0) {
        if (memory_nodes && memory_nodes->size() > 1) {
            // Multi-node host with restricted get_mempolicy (e.g. seccomp returning EPERM or
            // ENOSYS): if cpuset Mems_allowed narrows to one memory node, measure it directly.
            if (snapshot.status_mems_allowed) {
                const auto usable = intersect_sorted(*snapshot.status_mems_allowed, *memory_nodes);
                if (usable.size() == 1)
                    return read_numa_node_available_bytes(
                        sys_node_root / ("node" + std::to_string(usable.front()) + "/meminfo"));
            }
            throw HostRamBudgetError("BF16 PLE cannot inspect NUMA policy (get_mempolicy failed: " +
                                     errno_description(snapshot.policy_errno) +
                                     ") on a multi-node host");
        }
        // Only treat ENOSYS as a non-NUMA kernel when both NUMA sysfs and cpuset mems are absent;
        // a container can otherwise return ENOSYS via seccomp while hiding /sys on a NUMA host.
        if (snapshot.policy_errno == ENOSYS && sys_node_absent && !snapshot.status_mems_allowed)
            return std::nullopt;
        throw HostRamBudgetError("BF16 PLE cannot inspect NUMA policy (get_mempolicy failed: " +
                                 errno_description(snapshot.policy_errno) +
                                 ") and cannot establish a single memory node from '" +
                                 sys_node_root.string() + "'");
    }

    auto effective =
        resolve_numa_bind_nodes(snapshot.mode, snapshot.policy_mask, snapshot.allowed_mask);
    if (memory_nodes && !memory_nodes->empty()) {
        effective = intersect_sorted(effective, *memory_nodes);
        if (effective.size() == memory_nodes->size()) {
            // Every memory-bearing NUMA node is usable; defer to global MemAvailable/cgroup/ZFS.
            return std::nullopt;
        }
    }
    if (effective.empty())
        throw HostRamBudgetError("BF16 PLE NUMA policy allows no memory-bearing nodes");

    std::size_t total = 0;
    for (const unsigned node : effective) {
        total = saturating_add(
            total, read_numa_node_available_bytes(
                       sys_node_root / ("node" + std::to_string(node) + "/meminfo")));
    }
    return total;
}

std::optional<std::size_t> numa_host_bytes() {
    constexpr unsigned kBits     = sizeof(unsigned long) * 8;
    constexpr unsigned kMaxNodes = 4096;
    NumaPolicySnapshot snapshot;
    snapshot.policy_mask.assign(kMaxNodes / kBits, 0);
    snapshot.allowed_mask.assign(kMaxNodes / kBits, 0);
    errno = 0;
    if (syscall(SYS_get_mempolicy, &snapshot.mode, snapshot.policy_mask.data(), kMaxNodes, nullptr,
                0) < 0 ||
        syscall(SYS_get_mempolicy, nullptr, snapshot.allowed_mask.data(), kMaxNodes, nullptr,
                MPOL_F_MEMS_ALLOWED) < 0) {
        snapshot.policy_errno        = errno ? errno : EPERM;
        snapshot.status_mems_allowed = read_status_mems_allowed("/proc/thread-self/status");
        if (!snapshot.status_mems_allowed)
            snapshot.status_mems_allowed = read_status_mems_allowed("/proc/self/status");
    }
    return evaluate_numa_host_bytes(snapshot);
}

void require_host_placement() {
    if constexpr (NINFER_SHARED_PHYSICAL_MEMORY != 0)
        throw std::invalid_argument(
            "PLE host placement is unsupported on unified-memory devices. Use 'auto' or 'disk'.");
}

std::size_t host_execution_budget(std::size_t offered, std::size_t required_runtime,
                                  std::size_t pending_table) {
    const auto net = offered >= required_runtime ? offered - required_runtime : 0;
    if (net < kHostReserveBytes || pending_table > net - kHostReserveBytes)
        throw HostRamBudgetError(
            "PLE Host RAM budget is insufficient: " + std::to_string(pending_table) +
            " bytes of pending table backing and the 8 GiB reserve require more than " +
            std::to_string(net) + " bytes available after other allocations");
    return offered - kHostReserveBytes - pending_table;
}

} // namespace ninfer::models::qwen4::ple
