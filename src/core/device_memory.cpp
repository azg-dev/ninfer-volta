#include "core/cgroup_memory.h"
#include "core/device.h"
#include "core/platform.h"

#include <algorithm>
#include <charconv>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer {
namespace {

std::uint64_t saturating_add(std::uint64_t a, std::uint64_t b) noexcept {
    return a > std::numeric_limits<std::uint64_t>::max() - b
               ? std::numeric_limits<std::uint64_t>::max()
               : a + b;
}

std::uint64_t saturating_sub(std::uint64_t a, std::uint64_t b) noexcept {
    return a > b ? a - b : 0;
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

std::optional<std::uint64_t> parse_u64_strict(std::string_view text) noexcept {
    text = trim_ascii(text);
    if (text.empty()) return std::nullopt;
    std::uint64_t value = 0;
    const auto parsed   = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size()) return std::nullopt;
    return value;
}

std::optional<std::string> read_first_line(const std::filesystem::path& path) {
    std::ifstream file(path);
    if (!file) return std::nullopt;
    std::string line;
    if (!std::getline(file, line)) return std::nullopt;
    return line;
}

std::string unescape_mountinfo(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '\\' && i + 3 < text.size() && text[i + 1] >= '0' && text[i + 1] <= '7' &&
            text[i + 2] >= '0' && text[i + 2] <= '7' && text[i + 3] >= '0' && text[i + 3] <= '7') {
            const unsigned code =
                unsigned(text[i + 1] - '0') * 64U + unsigned(text[i + 2] - '0') * 8U +
                unsigned(text[i + 3] - '0');
            out.push_back(static_cast<char>(code));
            i += 3;
        } else {
            out.push_back(text[i]);
        }
    }
    return out;
}

bool has_csv_token(std::string_view csv, std::string_view token) noexcept {
    std::size_t pos = 0;
    while (pos <= csv.size()) {
        const auto comma = csv.find(',', pos);
        const auto part =
            comma == std::string_view::npos ? csv.substr(pos) : csv.substr(pos, comma - pos);
        if (part == token) return true;
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    return false;
}

std::string normalize_cgroup_path(std::string_view path) {
    std::string out(path);
    while (out.size() > 1 && out.back() == '/') out.pop_back();
    if (out.empty()) out = "/";
    return out;
}

struct CgroupMount {
    std::string root;
    std::string mount_point;
};

bool relative_is_safe(const std::filesystem::path& rel) {
    if (rel.is_absolute()) return false;
    for (const auto& part : rel)
        if (part == "..") return false;
    return true;
}

std::vector<std::pair<std::filesystem::path, std::filesystem::path>>
resolve_cgroup_dirs(const std::vector<CgroupMount>& mounts, std::string_view raw_cgroup_path,
                    const std::filesystem::path& fs_root) {
    std::vector<std::pair<std::filesystem::path, std::filesystem::path>> out;
    if (mounts.empty()) return out;
    const auto cgroup_path = normalize_cgroup_path(raw_cgroup_path);

    auto make_pair = [&](const CgroupMount& mount, std::string_view relative)
        -> std::optional<std::pair<std::filesystem::path, std::filesystem::path>> {
        const std::filesystem::path rel_path(relative);
        if (!relative_is_safe(rel_path)) return std::nullopt;
        std::filesystem::path mount_fs;
        if (fs_root.empty()) {
            mount_fs = std::filesystem::path(mount.mount_point);
        } else {
            auto mp = mount.mount_point;
            while (!mp.empty() && mp.front() == '/') mp.erase(mp.begin());
            mount_fs = fs_root / mp;
        }
        mount_fs = mount_fs.lexically_normal();
        if (mount_fs.filename().empty() && mount_fs.has_parent_path() && mount_fs != "/")
            mount_fs = mount_fs.parent_path();
        auto leaf = rel_path.empty() ? mount_fs : (mount_fs / rel_path).lexically_normal();
        if (leaf.filename().empty() && leaf.has_parent_path() && leaf != "/")
            leaf = leaf.parent_path();
        return std::pair{std::move(mount_fs), std::move(leaf)};
    };

    // Collect every mount whose root covers cgroup_path so a narrower bind mount cannot hide
    // a tighter finite ancestor limit exposed through a broader mount (e.g. "/sys/fs/cgroup").
    for (const auto& mount : mounts) {
        std::optional<std::string> relative;
        if (mount.root == "/") {
            relative = cgroup_path.size() > 1 ? cgroup_path.substr(1) : "";
        } else if (cgroup_path == mount.root) {
            relative = "";
        } else if (cgroup_path.size() > mount.root.size() &&
                   cgroup_path.compare(0, mount.root.size(), mount.root) == 0 &&
                   cgroup_path[mount.root.size()] == '/') {
            relative = cgroup_path.substr(mount.root.size() + 1);
        }
        if (relative) {
            if (auto pair = make_pair(mount, *relative)) out.push_back(std::move(*pair));
        }
    }
    if (out.empty()) {
        // Inside a cgroup-namespaced container, mountinfo's root can reflect the host cgroup
        // while /proc/self/cgroup is rooted at "/". Only apply this fallback when the resolved
        // directory actually exists under the mount point.
        std::string relative =
            cgroup_path.size() > 1 && cgroup_path.front() == '/' ? cgroup_path.substr(1)
                                                                 : cgroup_path;
        if (relative == "/") relative.clear();
        for (const auto& mount : mounts) {
            if (auto pair = make_pair(mount, relative)) {
                std::error_code ec;
                if (std::filesystem::is_directory(pair->second, ec) && !ec)
                    out.push_back(std::move(*pair));
            }
        }
    }
    return out;
}

std::uint64_t read_cgroup_v2_reclaimable_file(const std::filesystem::path& stat_path) {
    std::ifstream file(stat_path);
    if (!file) return 0;
    std::uint64_t inactive_file = 0, active_file = 0, file_dirty = 0, file_writeback = 0;
    std::string key;
    std::uint64_t value = 0;
    while (file >> key >> value) {
        if (key == "inactive_file")
            inactive_file = value;
        else if (key == "active_file")
            active_file = value;
        else if (key == "file_dirty")
            file_dirty = value;
        else if (key == "file_writeback")
            file_writeback = value;
    }
    return saturating_sub(saturating_add(inactive_file, active_file),
                          saturating_add(file_dirty, file_writeback));
}

std::uint64_t read_cgroup_v1_reclaimable_file(const std::filesystem::path& stat_path) {
    std::ifstream file(stat_path);
    if (!file) return 0;
    std::uint64_t inactive_file = 0, active_file = 0, dirty = 0, writeback = 0;
    std::uint64_t total_inactive_file = 0, total_active_file = 0, total_dirty = 0,
                  total_writeback = 0;
    bool has_total                = false;
    std::string key;
    std::uint64_t value = 0;
    while (file >> key >> value) {
        if (key == "total_inactive_file") {
            total_inactive_file = value;
            has_total           = true;
        } else if (key == "total_active_file") {
            total_active_file = value;
            has_total         = true;
        } else if (key == "total_dirty") {
            total_dirty = value;
        } else if (key == "total_writeback") {
            total_writeback = value;
        } else if (key == "inactive_file") {
            inactive_file = value;
        } else if (key == "active_file") {
            active_file = value;
        } else if (key == "dirty") {
            dirty = value;
        } else if (key == "writeback") {
            writeback = value;
        }
    }
    if (has_total)
        return saturating_sub(saturating_add(total_inactive_file, total_active_file),
                              saturating_add(total_dirty, total_writeback));
    return saturating_sub(saturating_add(inactive_file, active_file),
                          saturating_add(dirty, writeback));
}

std::optional<std::uint64_t> walk_cgroup_v2(const std::filesystem::path& mount_fs,
                                            const std::filesystem::path& leaf) {
    std::optional<std::uint64_t> tightest;
    auto dir = leaf;
    for (;;) {
        if (const auto max_line = read_first_line(dir / "memory.max")) {
            const auto trimmed = trim_ascii(*max_line);
            if (trimmed != "max") {
                if (const auto limit = parse_u64_strict(trimmed)) {
                    std::uint64_t available = 0;
                    if (const auto cur_line = read_first_line(dir / "memory.current")) {
                        if (const auto current = parse_u64_strict(*cur_line)) {
                            const auto reclaimable =
                                read_cgroup_v2_reclaimable_file(dir / "memory.stat");
                            const auto effective_used = saturating_sub(*current, reclaimable);
                            available                 = saturating_sub(*limit, effective_used);
                        }
                    }
                    // When a finite limit is readable but usage is unreadable, fail safely (0).
                    tightest = tightest ? std::min(*tightest, available) : available;
                }
            }
        }
        if (dir == mount_fs) break;
        const auto parent = dir.parent_path();
        if (parent == dir) break;
        dir = parent;
    }
    return tightest;
}

std::optional<std::uint64_t> walk_cgroup_v1(const std::filesystem::path& mount_fs,
                                            const std::filesystem::path& leaf) {
    // Linux cgroup v1 encodes "unlimited" near PAGE_COUNTER_MAX * PAGE_SIZE (~2^63).
    constexpr std::uint64_t kUnlimitedThreshold = 1ULL << 60;
    std::optional<std::uint64_t> tightest;
    auto dir = leaf;
    for (;;) {
        if (const auto limit_line = read_first_line(dir / "memory.limit_in_bytes")) {
            if (const auto limit = parse_u64_strict(*limit_line);
                limit && *limit < kUnlimitedThreshold) {
                std::uint64_t available = 0;
                if (const auto usage_line = read_first_line(dir / "memory.usage_in_bytes")) {
                    if (const auto usage = parse_u64_strict(*usage_line)) {
                        const auto reclaimable =
                            read_cgroup_v1_reclaimable_file(dir / "memory.stat");
                        const auto effective_used = saturating_sub(*usage, reclaimable);
                        available                 = saturating_sub(*limit, effective_used);
                    }
                }
                tightest = tightest ? std::min(*tightest, available) : available;
            }
        }
        if (dir == mount_fs) break;
        const auto parent = dir.parent_path();
        if (parent == dir) break;
        dir = parent;
    }
    return tightest;
}

std::uint64_t read_zfs_reclaimable_arc() {
    std::ifstream arc("/proc/spl/kstat/zfs/arcstats");
    if (!arc) return 0;
    std::string line, name;
    std::uint64_t type = 0, value = 0;
    std::uint64_t size = 0, c_min = 0;
    while (std::getline(arc, line)) {
        std::istringstream iss(line);
        if (!(iss >> name >> type >> value)) continue;
        if (name == "size")
            size = value;
        else if (name == "c_min")
            c_min = value;
        if (size && c_min) break;
    }
    return size > c_min ? (size - c_min) : 0;
}

void read_system_memory(DeviceMemorySnapshot& snapshot) {
    std::ifstream input("/proc/meminfo");
    std::string key, rest;
    std::uint64_t kib;
    while (input >> key >> kib) {
        std::getline(input, rest);
        if (key == "MemAvailable:") snapshot.system_available_bytes = kib * 1024;
        if (key == "MemTotal:") snapshot.system_total_bytes = kib * 1024;
        if (snapshot.system_available_bytes && snapshot.system_total_bytes) {
            // OpenZFS allocates ARC via kernel pages outside Linux Slab, so /proc/meminfo
            // MemAvailable excludes reclaimable ARC above c_min. Include it (capped to total RAM).
            const auto zfs_reclaimable = read_zfs_reclaimable_arc();
            snapshot.system_available_bytes = static_cast<std::size_t>(std::min<std::uint64_t>(
                snapshot.system_total_bytes,
                saturating_add(snapshot.system_available_bytes, zfs_reclaimable)));
            return;
        }
    }
    throw std::runtime_error("cannot read system memory availability");
}
} // namespace

std::optional<std::size_t>
cgroup_available_memory_bytes(const std::filesystem::path& proc_cgroup,
                              const std::filesystem::path& proc_mountinfo,
                              const std::filesystem::path& fs_root) {
    std::ifstream cg_file(proc_cgroup);
    std::ifstream mi_file(proc_mountinfo);
    if (!cg_file || !mi_file) return std::nullopt;

    std::optional<std::string> v2_path, v1_path;
    for (std::string line; std::getline(cg_file, line);) {
        const auto c1 = line.find(':');
        if (c1 == std::string::npos) continue;
        const auto c2 = line.find(':', c1 + 1);
        if (c2 == std::string::npos) continue;
        const auto hierarchy   = std::string_view(line).substr(0, c1);
        const auto controllers = std::string_view(line).substr(c1 + 1, c2 - c1 - 1);
        const auto path        = std::string_view(line).substr(c2 + 1);
        if (hierarchy == "0" && controllers.empty())
            v2_path = std::string(path);
        else if (has_csv_token(controllers, "memory"))
            v1_path = std::string(path);
    }
    if (!v2_path && !v1_path) return std::nullopt;

    std::vector<CgroupMount> v2_mounts, v1_mounts;
    for (std::string line; std::getline(mi_file, line);) {
        std::istringstream iss(line);
        std::vector<std::string> fields;
        for (std::string token; iss >> token;) fields.push_back(std::move(token));
        const auto sep_it = std::find(fields.begin(), fields.end(), "-");
        if (sep_it == fields.end()) continue;
        const auto sep = static_cast<std::size_t>(sep_it - fields.begin());
        if (sep < 5 || sep + 3 >= fields.size()) continue;
        const auto& fstype     = fields[sep + 1];
        const auto& super_opts = fields[sep + 3];
        if (fstype == "cgroup2") {
            v2_mounts.push_back({normalize_cgroup_path(unescape_mountinfo(fields[3])),
                                 normalize_cgroup_path(unescape_mountinfo(fields[4]))});
        } else if (fstype == "cgroup" && has_csv_token(super_opts, "memory")) {
            v1_mounts.push_back({normalize_cgroup_path(unescape_mountinfo(fields[3])),
                                 normalize_cgroup_path(unescape_mountinfo(fields[4]))});
        }
    }

    std::optional<std::uint64_t> tightest;
    auto merge = [&](std::optional<std::uint64_t> candidate) {
        if (candidate) tightest = tightest ? std::min(*tightest, *candidate) : *candidate;
    };
    if (v2_path) {
        for (const auto& [mount_fs, leaf] : resolve_cgroup_dirs(v2_mounts, *v2_path, fs_root))
            merge(walk_cgroup_v2(mount_fs, leaf));
    }
    if (v1_path) {
        for (const auto& [mount_fs, leaf] : resolve_cgroup_dirs(v1_mounts, *v1_path, fs_root))
            merge(walk_cgroup_v1(mount_fs, leaf));
    }
    if (!tightest) return std::nullopt;
    return static_cast<std::size_t>(
        std::min<std::uint64_t>(*tightest, std::numeric_limits<std::size_t>::max()));
}

std::optional<std::size_t> cgroup_available_memory_bytes() {
    return cgroup_available_memory_bytes("/proc/self/cgroup", "/proc/self/mountinfo");
}

DeviceMemorySnapshot device_memory_snapshot(Device device) {
    CudaDeviceScope scope(device);
    DeviceMemorySnapshot snapshot;
    CUDA_CHECK(cudaMemGetInfo(&snapshot.cuda_free_bytes, &snapshot.total_bytes));
    read_system_memory(snapshot);
    snapshot.shared_physical_memory = NINFER_SHARED_PHYSICAL_MEMORY != 0;
    return snapshot;
}

std::int64_t device_memory_growth(DeviceMemorySnapshot before, DeviceMemorySnapshot after) {
    return static_cast<std::int64_t>(before.available_bytes()) -
           static_cast<std::int64_t>(after.available_bytes());
}

} // namespace ninfer
