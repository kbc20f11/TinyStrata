#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::qwen35::hybrid_buffer_policy {

inline bool multiply(size_t a, size_t b, size_t& result) {
    if (a && b > std::numeric_limits<size_t>::max() / a) return false;
    result = a * b;
    return true;
}

struct Layout {
    size_t entries = 0, values_bytes = 0, map_bytes = 0, total_bytes = 0;
};

// The two GPU result buffers only. Host routing arrays also serve streamed
// prompt chunks and deliberately retain their full tmax allocation.
inline bool layout(size_t rows, size_t top_k, size_t width, Layout& result) {
    Layout next;
    size_t values = 0;
    if (!rows || !top_k || !width || !multiply(rows, top_k, next.entries) ||
        !multiply(next.entries, width, values) ||
        !multiply(values, sizeof(float), next.values_bytes) ||
        !multiply(next.entries, sizeof(int32_t), next.map_bytes) ||
        next.values_bytes > std::numeric_limits<size_t>::max() - next.map_bytes)
        return false;
    next.total_bytes = next.values_bytes + next.map_bytes;
    result = next;
    return true;
}

// With zero Expert slots, lazy KV cannot borrow any Expert backing later.
// Preserve its growth headroom even when the full scratch happens to fit now.
inline bool protect_unbacked_kv_growth(int expert_slots, bool kv_grow,
                                       int64_t committed_rows, int64_t context_rows) {
    return expert_slots == 0 && kv_grow && committed_rows >= 0 &&
           context_rows > 0 && committed_rows < context_rows;
}

inline int capacity_rows(size_t full_need, size_t free_bytes, int tmax,
                         int hybrid_rows, int verify_rows,
                         bool main_hybrid, bool mmq, bool stage_loan,
                         bool protect_unbacked_growth = false) {
    if ((full_need <= free_bytes && !protect_unbacked_growth) || !main_hybrid || !mmq || stage_loan ||
        tmax <= 0 || hybrid_rows <= 0 || verify_rows <= 0)
        return tmax;
    return std::min(tmax, std::max(hybrid_rows, verify_rows));
}

// Temporary native staging can borrow mapped Expert pages, but pages
// needed to cover an existing reserve deficit cannot be promised back.
inline constexpr size_t loan_headroom = size_t(64) << 20;
struct StagePlan {
    int buffers = 0;
    size_t rebase = 0;
};

inline StagePlan plan_stage(size_t free, size_t reserve, size_t cache, size_t budget,
                            size_t buffer, int preferred, bool allow_single) {
    if (!buffer || (preferred != 1 && preferred != 2)) return {};
    const size_t deficit = reserve > free ? reserve - free : 0;
    if (deficit > cache) return {};
    const size_t spare = free > reserve ? free - reserve : 0;
    const size_t reclaimable = cache - deficit;
    const auto fits = [&](size_t bytes) {
        return bytes <= budget && (bytes <= spare || bytes - spare <= reclaimable);
    };
    if (!fits(buffer)) return {};
    if (preferred == 2 && (buffer > budget / 2 || !fits(2 * buffer))) {
        if (!allow_single) return {};
        preferred = 1;
    }
    return {preferred, deficit ? deficit + std::min(loan_headroom, reclaimable) : 0};
}

struct Transfer {
    size_t values_bytes = 0, map_bytes = 0;
};

// output_entries can be compacted, but the map still has T * top_k entries.
// Validate both independently before submitting either asynchronous copy.
inline bool transfer(int capacity, int token_rows, size_t output_entries,
                     size_t top_k, size_t width, Transfer& result) {
    if (capacity <= 0 || token_rows <= 0 || token_rows > capacity) return false;
    Layout allocation, request;
    if (!layout((size_t) capacity, top_k, width, allocation) ||
        !layout((size_t) token_rows, top_k, width, request) ||
        output_entries > request.entries || output_entries > allocation.entries)
        return false;
    Transfer next;
    size_t values = 0;
    if (!multiply(output_entries, width, values) ||
        !multiply(values, sizeof(float), next.values_bytes)) return false;
    next.map_bytes = request.map_bytes;
    if (next.values_bytes > allocation.values_bytes || next.map_bytes > allocation.map_bytes)
        return false;
    result = next;
    return true;
}

} // namespace strata::qwen35::hybrid_buffer_policy
