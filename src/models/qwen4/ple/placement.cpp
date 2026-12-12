#include "models/qwen4/ple/placement.h"
#include "core/platform.h"

#include <algorithm>
#include <array>
#include <fstream>
#include <linux/mempolicy.h>
#include <sstream>
#include <sys/syscall.h>
#include <unistd.h>
#include <stdexcept>
#include <string>

namespace ninfer::models::qwen4::ple {

std::size_t numa_host_bytes() {
    // get_mempolicy returns the effective bind mask by default, including MPOL_F_RELATIVE_NODES.
    constexpr unsigned bits = sizeof(unsigned long) * 8;
    constexpr unsigned max_nodes = 4096;
    std::array<unsigned long, max_nodes / bits> allowed{}, policy{};
    int mode = 0;
    if (syscall(SYS_get_mempolicy, &mode, policy.data(), max_nodes, nullptr, 0) < 0 ||
        syscall(SYS_get_mempolicy, nullptr, allowed.data(), max_nodes, nullptr,
                MPOL_F_MEMS_ALLOWED) < 0)
        throw HostRamBudgetError("BF16 PLE cannot inspect NUMA policy (get_mempolicy)");
    const bool bind = (mode & ~MPOL_MODE_FLAGS) == MPOL_BIND;
    std::size_t total = 0;
    for (unsigned node = 0; node < max_nodes; ++node) {
        const auto bit = 1UL << (node % bits);
        if (!(allowed[node / bits] & bit) || (bind && !(policy[node / bits] & bit))) continue;
        std::ifstream file("/sys/devices/system/node/node" + std::to_string(node) + "/meminfo");
        std::size_t free = 0, cache = 0, unavailable = 0;
        bool found = false;
        for (std::string line; std::getline(file, line);) {
            std::istringstream fields(line);
            std::string prefix, index, key;
            std::size_t kib;
            if (!(fields >> prefix >> index >> key >> kib)) continue;
            if (key == "MemFree:") {
                free = kib;
                found = true;
            } else if (key == "FilePages:") {
                cache = kib;
            } else if (key == "Shmem:" || key == "Dirty:" || key == "Writeback:" ||
                       key == "Unevictable:") {
                unavailable += kib;
            }
        }
        if (!found) throw HostRamBudgetError("BF16 PLE cannot read NUMA node memory information");
        // Estimate reclaimable file pages (including a recently downloaded table). The normal
        // MemAvailable ceiling and the additional 8 GiB PLE reserve both still apply.
        total += (free + (cache - std::min(cache, unavailable))) * 1024;
    }
    return total;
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
