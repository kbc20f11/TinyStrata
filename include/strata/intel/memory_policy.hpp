#pragma once
#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace strata::intel {
constexpr uint64_t GiB = uint64_t{1} << 30;
constexpr uint64_t uma_wddm_headroom = 768ull << 20;
constexpr uint64_t default_os_headroom = 4 * GiB;

inline uint64_t parse_os_headroom(const char* setting) {
    if (!setting) return default_os_headroom;
    if (setting[0] < '1' || setting[0] > '5' || setting[1] != '\0')
        throw std::invalid_argument("TINYSTRATA_INTEL_OS_HEADROOM_GIB must be an integer from 1 to 5");
    return static_cast<uint64_t>(setting[0] - '0') * GiB;
}

struct MemoryBudget {
    uint64_t available_physical = 0;
    uint64_t available_commit = 0;
    uint64_t wddm_available = 0;
    bool wddm_known = false;
    bool integrated = true;
    uint64_t wddm_nonlocal_available = 0;
    bool wddm_nonlocal_known = false;
    uint64_t os_headroom = default_os_headroom;
};
enum class MemoryPool { Host, Shared, Device };
inline uint64_t wddm_headroom(const MemoryBudget& m) {
    return m.integrated ? uma_wddm_headroom : GiB / 4;
}
inline uint64_t wddm_allocation_budget(const MemoryBudget& m) {
    const uint64_t reserve = wddm_headroom(m);
    return m.wddm_known && m.wddm_available > reserve ? m.wddm_available - reserve : 0;
}
inline int64_t uma_gpu_allocation_limit(const MemoryBudget& m) {
    return m.integrated && m.wddm_known ? static_cast<int64_t>(wddm_allocation_budget(m)) : -1;
}
inline uint64_t system_memory_available(const MemoryBudget& m) {
    return std::min(m.available_physical, m.available_commit);
}
inline uint64_t system_allocation_budget(const MemoryBudget& m) {
    const uint64_t available = system_memory_available(m);
    return available > m.os_headroom ? available - m.os_headroom : 0;
}
// UMA is one pool: never add "shared GPU memory" to physical memory. Leave
// headroom for Windows and the desktop, then respect the process's WDDM budget.
inline uint64_t allocation_budget(const MemoryBudget& m) {
    // A discrete GPU's local budget is VRAM, not another view of system RAM.
    // Keep modest local headroom; host staging/control is checked separately.
    if (!m.integrated) {
        return wddm_allocation_budget(m);
    }
    uint64_t budget = system_allocation_budget(m);
    // RAM and WDDM are two constraints on the same UMA backing, not two
    // capacities. Each reserve is applied once to its own reported available
    // value, then the tighter ceiling wins. Unknown WDDM retains the existing
    // RAM/commit fallback and must not be presented as measured GPU headroom.
    if (m.wddm_known) budget = std::min(budget, wddm_allocation_budget(m));
    return budget;
}
inline uint64_t allocation_budget(const MemoryBudget& m, MemoryPool pool) {
    if (m.integrated) return allocation_budget(m);
    if (pool == MemoryPool::Device) return allocation_budget(m);
    // Migrating a shared weight arena between RAM/VRAM has not been validated.
    // Host-USM weights are explicitly GPU-readable and remain in one RAM arena.
    if (pool == MemoryPool::Shared || !m.wddm_nonlocal_known) return 0;
    const uint64_t host = system_allocation_budget(m);
    return std::min(host, m.wddm_nonlocal_available);
}
inline bool allocation_fits(const MemoryBudget& m, uint64_t bytes, uint64_t max_allocation) {
    return bytes != 0 && bytes <= max_allocation && bytes <= allocation_budget(m);
}
inline bool allocation_fits(const MemoryBudget& m, uint64_t bytes, uint64_t max_allocation, MemoryPool pool) {
    // max_mem_alloc_size describes the device limit. Host USM is allocated in
    // system memory; its allocator can still refuse an unsupported large arena.
    const bool limit = !m.integrated && pool == MemoryPool::Host ? true : bytes <= max_allocation;
    return bytes != 0 && limit && bytes <= allocation_budget(m, pool);
}
// device_bytes already includes shared/control USM's possible device backing.
// UMA counts that single RAM pool once, but ordinary CPU snapshots/work do
// not consume WDDM GPU backing. Discrete additionally admits its possible
// host backing and ordinary host-only snapshots/work without charging snapshots
// to VRAM. RAM and VRAM capacities are never added together.
inline bool execution_allocation_fits(const MemoryBudget& m, uint64_t device_bytes,
                                      uint64_t host_visible_bytes, uint64_t host_only_bytes) {
    const uint64_t device = allocation_budget(m);
    if (device_bytes > device) return false;
    if (m.integrated) {
        // The check above already admits device backing against WDDM and RAM.
        // Admit the additional ordinary host allocations against RAM/commit,
        // preserving the same OS floor without charging them to WDDM.
        return host_only_bytes <= system_allocation_budget(m) - device_bytes;
    }
    const uint64_t host = system_allocation_budget(m);
    if (host_visible_bytes > host || host_only_bytes > host - host_visible_bytes) return false;
    if (host_visible_bytes && (!m.wddm_nonlocal_known || host_visible_bytes > m.wddm_nonlocal_available)) return false;
    return true;
}
} // namespace strata::intel
