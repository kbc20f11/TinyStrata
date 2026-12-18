// Standalone Qwen4 SYCL test. Compile with the engine flags and its
// engine/sycl/src/kernels/cuda include path, with no additional kernel objects.
// Compare the actual prompt and single-query scorers, including the live tail.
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

void check(sycl::queue& q, int ctx, int rows, int padding = 0) {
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
    for (auto* buf : {&a, &b})
        q.memset(buf->ptr, 0xff, buf->host.size() * 4);
    for (auto* buf : {&ia, &ib})
        q.memset(buf->ptr, 0xff, buf->host.size() * 4);
    k::qsa_block_scores(pool.ptr, dead.ptr, query.ptr, steps.ptr, rows, stride, shape, a.ptr, &q, active);
    k::qsa_prompt_block_scores(pool.ptr, dead.ptr, query.ptr, steps.ptr, rows, stride, shape, b.ptr, &q,
                               active);
    k::qsa_block_topk(a.ptr, steps.ptr, rows, stride, cap, shape, ia.ptr, &q, active);
    k::qsa_block_topk(b.ptr, steps.ptr, rows, stride, cap, shape, ib.ptr, &q, active);
    a.download();
    b.download();
    ia.download();
    ib.download();
    for (size_t i = 0; i < a.host.size(); ++i) {
        const size_t row = i / stride;
        const bool live =
            row < size_t(rows) && int(i % stride) <= steps.host[row * k::kStepCount + k::kStepNBid];
        if (std::memcmp(&a.host[i], &b.host[i], sizeof(float)) ||
            (live ? !std::isfinite(a.host[i]) : !std::isnan(a.host[i]))) {
            std::fprintf(stderr, "DIFF ctx=%d rows=%d score[%zu]=%g vs %g\n", ctx, rows, i, a.host[i],
                         b.host[i]);
            throw std::runtime_error("score parity failed");
        }
    }
    if (ia.host != ib.host)
        throw std::runtime_error("selected IDs differ");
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
                                                                 {4093, 127},
                                                                 {4094, 250},
                                                                 {4095, 255},
                                                                 {4096, 256},
                                                                 {65537, 75}}) {
        check(q, context, rows, 19);
    }
    for (int context : {2048, 4096, 8192, 16384, 32768, 65536, 131072})
        check(q, context, 256);
    std::puts("Qwen4 prompt scores and top-k IDs match");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
