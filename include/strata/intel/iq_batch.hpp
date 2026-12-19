#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::intel {
// Only consecutive nonempty experts can share one interleaved unpack. Keep
// each GEMM's original dimensions and compact only its activation scratch.
struct IqBatch {
    static constexpr int limit = 4;
    int experts = 0, slots = 0;
    int starts[limit] = {};

    // Map a compact scratch row back to the unmodified plan's slot index.
    int plan_index(int row, int stride) const {
        int result = row;
        for (int i = 1; i < limit; ++i)
            if (i < experts && row >= starts[i]) result = i * stride + row - starts[i];
        return result;
    }
};

inline IqBatch plan_iq_batch(const int32_t* counts, int remaining, int tokens, int rows, int width,
                             size_t weight_elements, size_t input_elements, size_t output_elements) {
    IqBatch batch;
    if (!counts || tokens < 1 || rows < 1 || width < 1) return batch;
    const size_t matrices = weight_elements / size_t(rows) / size_t(width);
    const size_t slots = std::min(input_elements / size_t(width), output_elements / size_t(rows));
    for (int e = 0; e < remaining && e < IqBatch::limit && size_t(e) < matrices; ++e) {
        const int count = counts[e];
        if (count <= 0 || count > tokens || size_t(batch.slots) + size_t(count) > slots) break;
        batch.starts[e] = batch.slots;
        batch.slots += count;
        ++batch.experts;
    }
    return batch;
}
} // namespace strata::intel
