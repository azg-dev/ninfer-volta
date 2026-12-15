#pragma once

#include "core/device.h"

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <optional>

namespace ninfer {

// Returns the tightest finite cgroup memory headroom visible for the calling process
// (cgroup v2 memory.max and/or cgroup v1 memory.limit_in_bytes across all visible mounts
// and ancestors), or nullopt if no finite cgroup limit is configured or readable.
[[nodiscard]] std::optional<std::size_t> cgroup_available_memory_bytes();
[[nodiscard]] std::optional<std::size_t>
cgroup_available_memory_bytes(const std::filesystem::path& proc_cgroup,
                              const std::filesystem::path& proc_mountinfo,
                              const std::filesystem::path& fs_root = {});

// Bounds a planning snapshot by finite cgroup memory headroom without altering the physical
// MemAvailable contract of device_memory_snapshot() used by telemetry.
[[nodiscard]] inline DeviceMemorySnapshot
apply_cgroup_memory_limit(DeviceMemorySnapshot snapshot,
                          std::optional<std::size_t> cgroup_available) noexcept {
    if (cgroup_available)
        snapshot.system_available_bytes =
            std::min(snapshot.system_available_bytes, *cgroup_available);
    return snapshot;
}

// Planning-specific memory snapshot bounded by the calling process's live cgroup headroom.
[[nodiscard]] inline DeviceMemorySnapshot planning_memory_snapshot(Device device) {
    return apply_cgroup_memory_limit(device_memory_snapshot(device),
                                     cgroup_available_memory_bytes());
}

} // namespace ninfer
