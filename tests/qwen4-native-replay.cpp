// Link against the patched Qwen4 strata_kernels and CUDA runtime.
// Compare speculative replay with appending only the retained prefix.
#include <cuda_runtime.h>
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include <initializer_list>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace k = strata::kernels;
constexpr int dim = 128, cells = 24;
struct State {
    float tail[3 * dim], dead[dim], pooled[(cells / 4 + 1) * dim];
    int32_t pos;
    k::QsaIndexerBuffers view() { return {tail, dead, pooled, &pos}; }
};
struct Data {
    State fresh, replay;
    float keys[cells * dim], gamma[dim], gates[384];
    int32_t offset[cells], keep[8];
};
static void check(cudaError_t code) {
    if (code != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(code));
        std::exit(2);
    }
}
int main() {
    cudaStream_t st;
    check(cudaStreamCreate(&st));
    Data* p = nullptr;
    check(cudaMallocManaged(&p, sizeof(Data)));
    for (int i = 0; i < cells * dim; ++i) p->keys[i] = std::sin(0.019f * i);
    for (int i = 0; i < dim; ++i) p->gamma[i] = 1;
    for (int i = 0; i < cells; ++i) p->offset[i] = i;
    k::QsaShapes s{};
    s.idx_dim = dim;
    s.idx_block = 4;
    s.n_rot = 64;
    const k::RopeScaling rope{};
    int failures = 0, tested = 0;
    for (int base : {0, 12}) {
        auto append = [&](State& state, int at, const int32_t* positions, int count) {
            k::native_qsa_indexer_append_steps(p->keys + at * dim, positions, 1, count, base,
                                               p->gamma, 1e-6f, state.view(), s, cells, rope, st);
        };
        for (int start = 1; start <= 12; ++start) {
            for (int proposed = 1; proposed <= 8; ++proposed) {
                for (int kept = 1; kept <= proposed; ++kept) {
                    for (int i = 0; i < 8; ++i) p->keep[i] = i < kept ? start + i : -1;
                    for (int mode = 0; mode < 3; ++mode) {
                        State& a = p->fresh;
                        State& b = p->replay;
                        check(cudaMemsetAsync(&a, 0, sizeof(State), st));
                        check(cudaMemsetAsync(&b, 0, sizeof(State), st));
                        append(a, 0, p->offset, start);
                        append(b, 0, p->offset, start + proposed);
                        if (mode == 0) {
                            k::QsaIndexerLayers group{};
                            group.gamma[0] = p->gamma;
                            group.tail_src[0] = a.tail;
                            group.tail[0] = b.tail;
                            group.dead[0] = b.dead;
                            group.pooled[0] = b.pooled;
                            group.block_pos[0] = &b.pos;
                            k::native_qsa_indexer_append_steps_layers(
                                p->keys + start * dim, 8 * dim, p->keep, 1, 8, base, 1e-6f,
                                group, 1, s, cells, rope, st);
                        } else {
                            check(cudaMemcpyAsync(b.tail, a.tail, sizeof(a.tail), cudaMemcpyDeviceToDevice, st));
                            if (mode == 1) append(b, start, p->keep, 8);
                            else for (int i = 0; i < kept; ++i) append(b, start + i, p->keep + i, 1);
                        }
                        append(a, start, p->offset + start, kept);
                        check(cudaStreamSynchronize(st));
                        const int complete = (start + kept) / 4;
                        const int expected = complete ? base + (complete - 1) * 4 : 0;
                        if (std::memcmp(a.pooled, b.pooled, (complete + 1) * dim * sizeof(float)) ||
                            std::memcmp(a.tail, b.tail, sizeof(a.tail)) ||
                            std::memcmp(a.dead, b.dead, sizeof(a.dead)) ||
                            std::memcmp(b.dead, b.pooled + complete * dim, sizeof(b.dead)) ||
                            a.pos != expected || b.pos != expected) ++failures;
                        ++tested;
                    }
                }
            }
        }
    }
    std::printf("QSA replay mismatches: %d/%d\n", failures, tested);
    check(cudaMemsetAsync(p->gates, 0, sizeof(p->gates), st));
    k::gdn_gate(p->keys, p->gamma, p->keys + 512, p->gates, 12, 32, st);
    check(cudaStreamSynchronize(st));
    int wrong = 0;
    for (int i = 0; i < 384; ++i) {
        const float expected = std::log1p(std::exp(p->keys[i] + 1)) * p->keys[512 + i % 32];
        if (!(std::abs(p->gates[i] - expected) < 1e-5f)) ++wrong;
    }
    std::printf("GDN gate mismatches: %d/384\n", wrong);
    check(cudaFree(p));
    check(cudaStreamDestroy(st));
    return failures || wrong;
}
