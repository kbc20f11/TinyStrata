// Standalone Qwen4 SYCL test. Compile with the engine flags and its
// engine/sycl/src/kernels/cuda include path, with no additional kernel objects.
// Compare FP32 and packed XMX prompt scores, selected IDs and boundary writes.
// Define TINYSTRATA_QSA_IDX_XMX for the ptl-h build to exercise the XMX path.
#include "qsa_select.dp.cpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

namespace k = strata::kernels;

template <class T> struct Buffer {
    sycl::queue& q;
    std::vector<T> host;
    T* ptr;
    Buffer(sycl::queue& queue, size_t n) : q(queue), host(n), ptr(sycl::malloc_device<T>(n, q)) {
        if (!ptr)
            throw std::bad_alloc();
    }
    ~Buffer() { sycl::free(ptr, q); }
    void upload() { q.memcpy(ptr, host.data(), sizeof(T) * host.size()); }
    void download() { q.memcpy(host.data(), ptr, sizeof(T) * host.size()).wait_and_throw(); }
};

enum class Workspace { Normal, Disabled, Short, Misaligned };

void check(sycl::queue& q, int ctx, int rows, int padding = 0, Workspace mode = Workspace::Normal) {
    const int active = ctx / 4 + 1;
    const int stride = active + padding;
    const auto shape = k::qsa_real_shapes();
    const int cap = int(k::qsa_selection_width(k::kTopkMaxCells, shape));
    std::mt19937 gen(71 + ctx);
    std::normal_distribution<float> nd(0, 1);
    Buffer<float> pool(q, size_t(active) * 128), dead(q, 128), query(q, rows * 512);
    Buffer<int32_t> steps(q, rows * k::kStepCount);
    for (auto* b : {&pool, &dead, &query}) {
        for (auto& v : b->host)
            v = nd(gen);
        b->upload();
    }
    for (int row = 0; row < rows; ++row) {
        const int n = ctx - rows + row + 1;
        auto* s = steps.host.data() + row * k::kStepCount;
        s[k::kStepPos] = n - 1;
        s[k::kStepNKv] = n;
        s[k::kStepNBid] = n / 4;
        s[k::kStepWidth] = int(k::qsa_selection_width(n, shape));
    }
    steps.upload();
    Buffer<float> a(q, size_t(rows) * stride + 32), b(q, a.host.size());
    Buffer<int32_t> ia(q, size_t(rows) * cap + 32), ib(q, ia.host.size());
    // Invalid scores will be reused on the next tile. Poison them differently
    // so an accidental read by top-k cannot silently pass the ID comparison.
    constexpr uint32_t poison = 0x71717171u;
    q.memset(a.ptr, 0xff, a.host.size() * sizeof(float));
    q.memset(b.ptr, 0x71, b.host.size() * sizeof(float));
    for (auto* buf : {&ia, &ib})
        q.memset(buf->ptr, 0xff, buf->host.size() * sizeof(int32_t));

    const size_t needed = (size_t((rows + 7) / 8 * 8) * 4 + (active + 15) / 16 * 16) * 128;
    Buffer<float> work(q, needed + 64);
    q.memset(work.ptr, 0x71, work.host.size() * sizeof(float));
    const size_t offset = 16 + ((64 - uintptr_t(work.ptr) % 64) % 64) / sizeof(float) +
                          (mode == Workspace::Misaligned);
    float* scratch = mode == Workspace::Disabled ? nullptr : work.ptr + offset;
    const size_t available = needed - (mode == Workspace::Short);
    bool expect_xmx = false;
#if defined(TINYSTRATA_QSA_IDX_XMX)
    expect_xmx = rows >= 64 && rows <= 256 && mode == Workspace::Normal;
#endif
    k::qsa_block_scores(pool.ptr, dead.ptr, query.ptr, steps.ptr, rows, stride, shape, a.ptr, &q, active);
    k::qsa_prompt_block_scores(pool.ptr, dead.ptr, query.ptr, steps.ptr, rows, stride, shape, b.ptr, &q,
                               active, scratch, available);
    k::qsa_block_topk(a.ptr, steps.ptr, rows, stride, cap, shape, ia.ptr, &q, active);
    k::qsa_block_topk(b.ptr, steps.ptr, rows, stride, cap, shape, ib.ptr, &q, active);
    a.download();
    b.download();
    ia.download();
    ib.download();
    work.download();
    bool wrote = false;
    for (size_t i = 0; i < work.host.size(); ++i) {
        if (sycl::bit_cast<uint32_t>(work.host[i]) == poison) continue;
        if (i < offset || i >= offset + available)
            throw std::runtime_error("scratch guard overwritten");
        wrote = true;
    }
    if (wrote != expect_xmx)
        throw std::runtime_error("unexpected XMX dispatch");

    double diff = 0.0, norm = 0.0, max_diff = 0.0;
    for (size_t i = 0; i < a.host.size(); ++i) {
        const size_t row = i / stride;
        const bool live =
            row < size_t(rows) && int(i % stride) <= steps.host[row * k::kStepCount + k::kStepNBid];
        const float x = a.host[i], y = b.host[i];
        if (!live) {
            if (!std::isnan(x) || sycl::bit_cast<uint32_t>(y) != poison)
                throw std::runtime_error("inactive score overwritten");
            continue;
        }
        if (!std::isfinite(x) || !std::isfinite(y))
            throw std::runtime_error("nonfinite score");
        if (!expect_xmx || x >= 1e8f) {
            if (std::memcmp(&x, &y, sizeof(float)))
                throw std::runtime_error("fallback or partial block score changed");
            continue;
        }
        // Exclude the 1e9 partial-block bonuses from both norms.
        const double d = double(x) - y;
        diff += d * d;
        norm += double(x) * x;
        max_diff = std::max(max_diff, std::abs(d));
    }
    const double rel = std::sqrt(diff / std::max(norm, 1e-30));
    if (rel > 1e-5 || max_diff > 5e-4)
        throw std::runtime_error("XMX score tolerance exceeded");
    if (ia.host != ib.host)
        throw std::runtime_error("selected IDs differ");
    for (int row = 0; row < rows; ++row) {
        const auto* st = steps.host.data() + row * k::kStepCount;
        const auto* ids = ib.host.data() + size_t(row) * cap;
        for (int i = 0; i < st[k::kStepWidth]; ++i) {
            if (ids[i] < 0 || ids[i] >= st[k::kStepNKv] || (i && ids[i] <= ids[i - 1]))
                throw std::runtime_error("invalid selected cell");
        }
    }
    std::printf("ctx=%d rows=%d xmx=%d rel_l2=%.4g max_abs=%.4g\n", ctx, rows, int(wrote), rel, max_diff);
}

int main() try {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    for (auto [context, rows] : std::vector<std::pair<int, int>>{{7, 7},
                                                                 {8, 8},
                                                                 {9, 9},
                                                                 {16, 15},
                                                                 {63, 16},
                                                                 {2051, 17},
                                                                 {2052, 33},
                                                                 {4093, 63},
                                                                 {4094, 64},
                                                                 {4095, 65},
                                                                 {4093, 127},
                                                                 {4094, 250},
                                                                 {4095, 255},
                                                                 {4096, 256},
                                                                 {65537, 75}}) {
        check(q, context, rows, 19);
    }
    for (auto mode : {Workspace::Disabled, Workspace::Short, Workspace::Misaligned})
        check(q, 4093, 255, 19, mode);
    for (int context : {2048, 4096, 8192, 16384, 32768, 65536, 131072})
        check(q, context, 256);
    std::puts("Qwen4 prompt scores, boundaries and top-k IDs passed");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
