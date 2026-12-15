#pragma once

#include <cstddef>
#include <filesystem>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace ninfer::models::qwen4::ple {

inline constexpr std::size_t kHostReserveBytes = 8ULL << 30;

class HostRamBudgetError : public std::invalid_argument {
public:
    using std::invalid_argument::invalid_argument;
};

void require_host_placement();

struct NumaPolicySnapshot {
    int policy_errno = 0;
    int mode         = 0;
    std::vector<unsigned long> policy_mask;
    std::vector<unsigned long> allowed_mask;
    std::optional<std::vector<unsigned>> status_mems_allowed;
};

// Parses Linux nodelist syntax (e.g. "0", "0-1", "0,2-3").
[[nodiscard]] std::optional<std::vector<unsigned>> parse_node_list(std::string_view text);

// Translates a Linux get_mempolicy mode + masks into sorted physical node IDs, handling
// ordinary MPOL_BIND, MPOL_F_STATIC_NODES and MPOL_F_RELATIVE_NODES folding/mapping.
[[nodiscard]] std::vector<unsigned>
resolve_numa_bind_nodes(int mode, std::span<const unsigned long> policy_mask,
                        std::span<const unsigned long> allowed_mask);

// Reads conservative node-local available bytes from a Linux sysfs nodeN/meminfo file.
[[nodiscard]] std::size_t
read_numa_node_available_bytes(const std::filesystem::path& node_meminfo_path);

// Evaluates an optional node-local host RAM ceiling when the calling thread is restricted
// to a strict subset of memory-bearing NUMA nodes. Returns nullopt when no NUMA sub-node
// restriction applies (single-node host, non-NUMA kernel, or all memory nodes usable).
[[nodiscard]] std::optional<std::size_t>
evaluate_numa_host_bytes(const NumaPolicySnapshot& snapshot,
                         const std::filesystem::path& sys_node_root = "/sys/devices/system/node");

// Upper bound for external tables under the calling thread's cpuset and NUMA policy,
// or nullopt when global system/cgroup memory availability is already authoritative.
[[nodiscard]] std::optional<std::size_t> numa_host_bytes();

// The offer excludes ordinary model weights and media. Only a pending table is charged here.
// The returned offer still includes Host execution and control allocations.
[[nodiscard]] std::size_t host_execution_budget(std::size_t offered, std::size_t required_runtime,
                                                std::size_t pending_table);

} // namespace ninfer::models::qwen4::ple
