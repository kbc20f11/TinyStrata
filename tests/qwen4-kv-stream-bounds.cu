/* Build with nvcc -std=c++17 -I<patched engine>/include -I<patched engine>/src
 * and target the local CUDA architecture. Keep guard storage allocated even
 * when running this against a build predating the bounds fix. */
#include "kernels/cuda/kv_stream.cu"
#include <cassert>
#include <vector>

using namespace strata::kernels;
static void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(2);
    }
}

int main() {
    constexpr int slots = 1024, blocks = slots + 64, guard = 64, sentinel = -777;
    std::vector<int32_t*> buffers;
    auto alloc = [&](size_t count) {
        int32_t* p = nullptr;
        check_cuda(cudaMallocManaged(&p, count * sizeof(*p)));
        buffers.push_back(p);
        std::fill_n(p, count, sentinel);
        return p;
    };
    KvStreamMap m{};
    m.n_blocks = blocks;
    m.n_slots = slots;
    m.page_table = alloc(blocks + 2 * guard) + guard;
    m.slot_block = alloc(slots);
    m.slot_stamp = alloc(slots);
    m.slot_ref = alloc(slots);
    m.ctl = alloc(kKvCtlInts);
    m.miss_block = alloc(slots + guard);
    m.miss_slot = alloc(slots + guard);
    auto* ids = alloc(blocks + 2);
    auto* steps = alloc(kStepCount);
    auto run = [&](int count) {
        steps[kStepWidth] = count;
        resolve_kernel<<<1, RT>>>(m, ids, steps, 1, count, 8);
        check_cuda(cudaDeviceSynchronize());
        for (int b = 0; b < blocks; ++b) {
            const int s = m.page_table[b];
            assert(s == -1 || (s >= 0 && s < slots && m.slot_block[s] == b));
        }
    };
    kv_stream_reset(m, nullptr);
    check_cuda(cudaDeviceSynchronize());
    ids[0] = -1;
    ids[1] = 0;
    run(1);
    assert(m.ctl[2] == 0 && m.page_table[0] == -1);
    run(2);
    assert(m.ctl[2] == 1 && m.page_table[0] >= 0);
    for (int count : {1, slots - 1, slots, slots + 1, blocks}) {
        kv_stream_reset(m, nullptr);
        check_cuda(cudaDeviceSynchronize());
        for (int i = 0; i < count; ++i) ids[i] = i * 8;
        run(count);
        assert(m.ctl[2] == std::min(count, slots));
        assert(m.ctl[3] == (count > slots));
        for (int i = 0; i < guard; ++i) {
            if (m.miss_block[slots + i] != sentinel || m.miss_slot[slots + i] != sentinel) {
                std::fprintf(stderr, "miss array overrun at %d for %d requests\n", slots + i, count);
                return 1;
            }
        }
        ids[0] = -8;
        ids[1] = (blocks - 1) * 8;
        ids[2] = blocks * 8;
        run(3);
        assert(m.page_table[blocks - 1] >= 0);
        assert(m.page_table[-1] == sentinel && m.page_table[blocks] == sentinel);
        run(3);
        assert(m.ctl[2] == 0);
    }
    for (auto* p : buffers) check_cuda(cudaFree(p));
    std::puts("KV bounds and retry passed");
}
