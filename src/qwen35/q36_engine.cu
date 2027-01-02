// src/qwen35/q36_engine.cu - tinystrata: the engine path for Qwen3.6-35B-A3B (GGUF architecture qwen35moe),
// Extracted from Strata; FP32 KV remains available alongside optional FP8 storage.
//
//   * weights straight from the GGUF: dense Q8_0 / K-quant matrices in their blocks (native MMVQ), the 1-D tensors and
//     the F32 projections (ssm_alpha/beta, the router, the shared-expert gate) as f32, the routed experts repacked at
//     load into native expert blobs [gate | up | down] per (layer, expert) for `native_expert_grouped`;
//   * the plain pre-norm residual layer driver: x += mixer(rms(x) * attn_norm); x += moe(rms(x) * post_attention_norm);
//   * GDN: fused conv + L2 and the fused step with the SiLU-gated norm (per token, the state carried);
//   * attention without an indexer: dense, 16 query heads over 2 KV heads, split-K over 256-cell chunks with a
//     log-sum-exp merge, causal for a batch of queries (the prompt) and for one (decode);
//   * MoE: the native router (256 / top-8), the experts grouped per expert on the device (one weight read per expert
//     for the whole batch), the shared expert with its sigmoid gate, the native combine;
//   * the prompt read in chunks of --chunk tokens through the same driver (batched matmuls, ncols <= 8 per launch);
//   * decode one token at a time from a captured graph (positions on the device), or with --no-graph eagerly.
//
// Modes: --serve (serve/server.py's engine protocol: READY / GEN / T / DONE / STOP / PP), --tokens IDS [--n N]
// [--force IDS] [--dump-full-logits F] (tools/qwen35/kl.py's reference interface), --bench-pp N / --bench-tg N.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/family_layout.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/qwen35/engine.hpp"
#include "q36_kernels.cuh"
#include "q36_pair.cuh"
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
#include "q36_gdn_chain.cuh"
#endif
#include "clover_kernels.cuh"
#include "clover_diffusion.cuh"
#include "strata/qwen35/clover_decode.hpp"
#include "strata/qwen35/suffix_lookup.hpp"
#include "strata/qwen35/draft_policy.hpp"
#include "strata/qwen35/clover_diffusion.hpp"
#include "strata/qwen35/attention.cuh"
#include "strata/qwen35/clover_attention.cuh"
#include "strata/qwen35/int8_attention.hpp"
#include "strata/qwen35/fp8_attention.hpp"
#include "strata/qwen35/environment_policy.hpp"
#include "strata/qwen35/chunk_policy.hpp"
#include "strata/qwen35/cache_policy.hpp"
#include "strata/qwen35/expert_profile.hpp"
#include "strata/qwen35/topic_policy.hpp"
#include "strata/qwen35/speculative_sampling.hpp"
#include "strata/qwen35/vision.hpp"
#include "strata/qwen35/kv_grow.hpp"
#include "strata/qwen35/hybrid_publish.cuh"
#include "strata/qwen35/hybrid_mapped_output.cuh"
#include "strata/common/command_inbox.hpp"
#include "strata/common/utf8_path.hpp"
#if defined(STRATA_Q36_INT8_FDEC)
#include "strata/qwen35/int8_fdec.hpp"
#endif
#if defined(STRATA_Q36_CPU_POOL)
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/qwen35/cpu_workers.hpp"
#endif

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "strata/qwen35/hybrid_buffer_policy.hpp"
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
#include "strata/qwen35/hybrid_buffer_dma.cuh"
#endif
#if defined(_WIN32) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
#include <windows.h>
#endif
#if defined(STRATA_Q36_CPU_POOL) && !defined(__HIPCC__)
#include "strata/qwen35/hybrid_graph.cuh"
#include "strata/qwen35/hybrid_graph_launch.hpp"
#if defined(_M_X64) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif
#endif

#include <algorithm>
#include <cctype>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace {

namespace K = strata::kernels;
namespace A = strata::qwen35::attention;
namespace MMQ = strata::prefill::mmq;
namespace P = strata::qwen35::environment_policy;
namespace V = strata::qwen35::vision;
namespace EP = strata::qwen35::expert_profile;

#define CK(x)                                                                                                          \
    do {                                                                                                               \
        cudaError_t e_ = (x);                                                                                          \
        if (e_ != cudaSuccess) {                                                                                       \
            std::fprintf(stderr, "tinystrata: %s failed: %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

constexpr int kThreads = 256;
constexpr int kConvTile = 16;     // tokens per block of the prompt conv
constexpr int kChunkCells = 256;   // attention split-K chunk

// WDDM can satisfy CUDA allocations with pageable GPU memory. cudaMemGetInfo is
// still an allocation estimate, but is not a promise that the whole allocation
// will remain in dedicated VRAM. Automatic expert placement needs the latter:
// bound the estimate by the active adapter's device-wide dedicated-memory free
// count. NVML is supplied by the NVIDIA driver; neither its SDK nor an import
// library is required. An unavailable query keeps the existing CUDA estimate.
#if defined(_WIN32) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
struct ResidentVram {
    struct Memory { unsigned long long total, free, used; };
    using Init = int (*)();
    using Shutdown = int (*)();
    using HandleByPci = int (*)(const char*, void**);
    using MemoryInfo = int (*)(void*, Memory*);
    HMODULE module = nullptr;
    Shutdown shutdown = nullptr;
    HandleByPci handle_by_pci = nullptr;
    MemoryInfo memory_info = nullptr;
    bool initialized = false;

    ResidentVram() {
        // Never search the working/model directory or PATH for a driver DLL.
        module = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (module == nullptr) return;
        const auto init = reinterpret_cast<Init>(GetProcAddress(module, "nvmlInit_v2"));
        shutdown = reinterpret_cast<Shutdown>(GetProcAddress(module, "nvmlShutdown"));
        handle_by_pci = reinterpret_cast<HandleByPci>(GetProcAddress(module, "nvmlDeviceGetHandleByPciBusId_v2"));
        memory_info = reinterpret_cast<MemoryInfo>(GetProcAddress(module, "nvmlDeviceGetMemoryInfo"));
        if (init && shutdown && handle_by_pci && memory_info) initialized = init() == 0;
    }
    ~ResidentVram() {
        if (initialized) shutdown();
        if (module) FreeLibrary(module);
    }
    bool query(size_t& free_bytes) const {
        if (!initialized) return false;
        int device = 0;
        char pci[32] = {};
        if (cudaGetDevice(&device) != cudaSuccess || cudaDeviceGetPCIBusId(pci, sizeof pci, device) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        // NVML ordinals need not match CUDA ordinals (e.g. CUDA_VISIBLE_DEVICES).
        void* nvml_device = nullptr;
        Memory memory{};
        if (handle_by_pci(pci, &nvml_device) != 0 || nvml_device == nullptr ||
            memory_info(nvml_device, &memory) != 0 || memory.total == 0 || memory.free > memory.total)
            return false;
        free_bytes = (size_t) memory.free;
        return true;
    }
};
ResidentVram& resident_vram() {
    static ResidentVram resident;
    return resident;
}
#endif

cudaError_t resident_mem_info(size_t* free_bytes, size_t* total_bytes) {
    const cudaError_t status = cudaMemGetInfo(free_bytes, total_bytes);
#if defined(_WIN32) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (status == cudaSuccess && free_bytes != nullptr && total_bytes != nullptr) {
        size_t physical = 0;
        const size_t raw = *free_bytes;
        const bool known = resident_vram().query(physical);
        if (known) *free_bytes = std::min(raw, physical);
        if (std::getenv("STRATA_Q36_PLACE_DEBUG")) {
            if (known)
                std::fprintf(stderr, "strata-q36: resident VRAM budget: CUDA %.2f GiB, physical %.2f GiB, using %.2f GiB\n",
                             raw / 1073741824.0, physical / 1073741824.0, *free_bytes / 1073741824.0);
            else
                std::fprintf(stderr, "strata-q36: resident VRAM budget: NVML unavailable, using CUDA %.2f GiB\n",
                             raw / 1073741824.0);
        }
    }
#endif
    return status;
}

struct VramAvailability {
    size_t free = 0, cuda_free = 0, cuda_total = 0, physical_free = 0;
    bool physical = false;
    const char* source() const { return physical ? "cuda+nvml" : "cuda"; }
};
VramAvailability available_vram(bool physical = true) {
    VramAvailability memory;
    CK(cudaMemGetInfo(&memory.cuda_free, &memory.cuda_total));
    memory.free = memory.cuda_free;
#if defined(_WIN32) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (physical) {
        ResidentVram& nvml = resident_vram();
        memory.physical = nvml.query(memory.physical_free);
        if (memory.physical) memory.free = std::min(memory.free, memory.physical_free);
        else {
            static bool reported = false;
            if (!reported) {
                std::fprintf(stderr, "tinystrata: NVML unavailable; available VRAM falls back to CUDA's memory query\n");
                reported = true;
            }
        }
    }
#else
    (void) physical;
#endif
    return memory;
}

// ------------------------------------------------------------------------------------------------ small kernels
__device__ __forceinline__ float silu(float v) { return v / (1.0f + expf(-v)); }
__device__ __forceinline__ float sigm(float v) { return 1.0f / (1.0f + expf(-v)); }
__device__ __forceinline__ float softplus(float v) { return v > 20.f ? v : log1pf(expf(v)); }

__device__ float block_sum(float v, float* sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    const float r = sh[0];
    __syncthreads();
    return r;
}
__device__ float block_max(float v, float* sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + s]);
        __syncthreads();
    }
    const float r = sh[0];
    __syncthreads();
    return r;
}

/// y[r] = rms(x[r]) * w, one block per row of n.
__global__ void k_rms(const float* x, const float* w, float* y, int n, float eps) {
    __shared__ float sh[kThreads];
    const float* xr = x + (size_t) blockIdx.x * n;
    float* yr = y + (size_t) blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * r * w[i];
}
/// x[r] += y[r]; h[r] = rms(x[r]) * w (one block per row of n): the residual add and the next norm in one launch.
/// out[r * ld_out + i] = rms(x[r * ldx + ..]) * w (one block per row of n): a norm into a slice of a wider row.
__global__ void k_rms_ld(const float* x, int ldx, const float* w, float* out, int ld_out, int n, float eps) {
    __shared__ float sh[kThreads];
    const float* xr = x + (size_t) blockIdx.x * ldx;
    float* yr = out + (size_t) blockIdx.x * ld_out;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * r * w[i];
}
__global__ void k_add_rms(float* x, const float* y, const float* w, float* h, int n, float eps) {
    __shared__ float sh[kThreads];
    float* xr = x + (size_t) blockIdx.x * n;
    const float* yr = y + (size_t) blockIdx.x * n;
    float* hr = h + (size_t) blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i] + yr[i];
        xr[i] = v;
        s += v * v;
    }
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) hr[i] = xr[i] * r * w[i];
}
/// The MoE block's end for one token row (block per row): x += sum_k w_k part_k (in pick order, FMA after the first
/// product, as native_moe_combine) + sigmoid(sgate) * shared; then, with `wn`, h = rms(x) * wn (the next layer's
/// attention norm).  Replaces combine + gate + add + rms.
__global__ void k_moe_out(float* x, const float* parts, const int32_t* prow, const float* wts, int K_,
                          const float* shared, const float* sgate, int sg_stride, const float* wn, float* h, int n,
                          float eps) {
    __shared__ float sh[kThreads];
    __shared__ const float* pk[16];
    const int t = blockIdx.x;
    float* xr = x + (size_t) t * n;
    if (threadIdx.x < K_)   // pick k's row: t * K + k, or its sorted row (`prow`, the prompt's MMQ order)
        pk[threadIdx.x] = parts + (size_t) (prow ? prow[t * K_ + threadIdx.x] : t * K_ + threadIdx.x) * n;
    __syncthreads();
    const float* wr = wts + (size_t) t * K_;
    const float gs = sigm(sgate[(size_t) t * sg_stride]);
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float acc = wr[0] * pk[0][i];
        for (int k = 1; k < K_; ++k) acc = fmaf(wr[k], pk[k][i], acc);
        acc += gs * shared[(size_t) t * n + i];
        const float v = xr[i] + acc;
        xr[i] = v;
        s += v * v;
    }
    if (wn == nullptr) return;
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) h[(size_t) t * n + i] = xr[i] * r * wn[i];
}
/// GDN alpha and beta for T <= 8 rows in one launch, their epilogues applied: rows [0, HV) of the output are
/// softplus(alpha . x + dt) * ssm_a, rows [HV, 2 HV) sigmoid(beta . x).  Warp per row (grid (ceil(2 HV / 8), T)).
__global__ void k_gdn_ab(const float* Wa, const float* Wb, const float* x, const float* dt, const float* ssm_a,
                         float* alpha, float* beta, int n_in, int HV) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int o = blockIdx.x * 8 + warp;
    if (o >= 2 * HV) return;
    const bool isb = o >= HV;
    const int r = isb ? o - HV : o;
    const float4* wr = (const float4*) ((isb ? Wb : Wa) + (size_t) r * n_in);
    const float4* xr = (const float4*) (x + (size_t) blockIdx.y * n_in);
    float acc = 0.f;
    for (int i = lane; i < n_in / 4; i += 32) {
        const float4 a = wr[i], b = xr[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if (lane != 0) return;
    if (isb) beta[(size_t) blockIdx.y * HV + r] = sigm(acc);
    else alpha[(size_t) blockIdx.y * HV + r] = softplus(acc + dt[r]) * ssm_a[r];
}
__global__ void k_add(float* x, const float* y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}
__global__ void k_swiglu(const float* g, const float* u, float* h, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = silu(g[i]) * u[i];
}
/// y[t][o] = W[o] . x[t] for f32 W [n_out][n_in], n_in a multiple of 128: one warp per row, float4 loads, 8 rows per
/// block (grid (ceil(n_out / 8), T)).
__global__ void k_gemv_f32(const float* W, const float* x, float* y, int n_in, int n_out) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int o = blockIdx.x * 8 + warp;
    if (o >= n_out) return;
    const float4* wr = (const float4*) (W + (size_t) o * n_in);
    const float4* xr = (const float4*) (x + (size_t) blockIdx.y * n_in);
    float acc = 0.f;
    for (int i = lane; i < n_in / 4; i += 32) {
        const float4 a = wr[i], b = xr[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, m);
    if (lane == 0) y[(size_t) blockIdx.y * n_out + o] = acc;
}
unsigned rows8(int n) { return (unsigned) ((n + 7) / 8); }
/// GDN gate / beta in place for T rows of HV: alpha -> softplus(alpha + dt) * ssm_a, beta -> sigmoid(beta).
__global__ void k_gdn_gb(float* alpha, const float* dt, const float* ssm_a, float* beta, int HV, int T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= HV * T) return;
    const int h = i % HV;
    alpha[i] = softplus(alpha[i] + dt[h]) * ssm_a[h];
    beta[i] = sigm(beta[i]);
}
/// sh[t] *= sigmoid(gate[t]) (the shared expert's scalar gate), rows of n.
__global__ void k_gate_rows(float* sh, const float* gate, int n, int T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) n * T) return;
    sh[i] *= sigm(gate[i / n]);
}

/// The routed entries (T tokens x K picks, entry e = t * K + k) grouped per expert, on the device: one group per
/// expert used (ascending id), its blob address, its entries in entry order.  One block.
__global__ void k_group(const int32_t* ids, int n_ent, int K_, int n_expert, const uint8_t* blobs, unsigned long long blob,
                        unsigned long long* grp_ptr, int32_t* grp_start, int32_t* n_groups, int32_t* ent_dst,
                        int32_t* ent_tok) {
    __shared__ int cnt[512], off[512];
    for (int x = threadIdx.x; x < n_expert; x += blockDim.x) cnt[x] = 0;
    __syncthreads();
    for (int e = threadIdx.x; e < n_ent; e += blockDim.x) atomicAdd(&cnt[ids[e]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int g = 0, pos = 0;
        for (int x = 0; x < n_expert; ++x) {
            off[x] = pos;
            if (cnt[x] == 0) continue;
            grp_ptr[g] = (unsigned long long) (blobs + (size_t) x * blob);
            grp_start[g] = pos;
            pos += cnt[x];
            ++g;
        }
        grp_start[g] = pos;
        *n_groups = g;
        for (int e = 0; e < n_ent; ++e) {
            const int p = off[ids[e]]++;
            ent_dst[p] = e;
            ent_tok[p] = e / K_;
        }
    }
}
/// k_group for the hybrid mode: only the entries whose expert has a VRAM slot (slot_of[x] >= 0) are grouped, each
/// group's blob at blobs + slot * blob; the others are the CPU pool's (their rows come from k_merge_cpu).  One block.
__global__ void k_group_hy(const int32_t* ids, int n_ent, int K_, int n_expert, const int32_t* slot_of,
                           const uint8_t* blobs, unsigned long long blob, unsigned long long* grp_ptr, int32_t* grp_start,
                           int32_t* n_groups, int32_t* ent_dst, int32_t* ent_tok) {
    __shared__ int cnt[512], off[512];
    for (int x = threadIdx.x; x < n_expert; x += blockDim.x) cnt[x] = 0;
    __syncthreads();
    for (int e = threadIdx.x; e < n_ent; e += blockDim.x)
        if (slot_of[ids[e]] >= 0) atomicAdd(&cnt[ids[e]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int g = 0, pos = 0;
        for (int x = 0; x < n_expert; ++x) {
            off[x] = pos;
            if (cnt[x] == 0) continue;
            grp_ptr[g] = (unsigned long long) (blobs + (size_t) slot_of[x] * blob);
            grp_start[g] = pos;
            pos += cnt[x];
            ++g;
        }
        grp_start[g] = pos;
        *n_groups = g;
        for (int e = 0; e < n_ent; ++e) {
            if (slot_of[ids[e]] < 0) continue;
            const int p = off[ids[e]]++;
            ent_dst[p] = e;
            ent_tok[p] = e / K_;
        }
    }
}
/// The CPU pool's expert rows into the entries' rows: parts[e] = cpu[e] where miss[e].  grid (n_ent), block 256.
__global__ void k_merge_cpu(float* parts, const float* cpu, const int32_t* miss, int n) {
    const int e = blockIdx.x;
    if (!miss[e]) return;
    for (int i = threadIdx.x; i < n; i += blockDim.x) parts[(size_t) e * n + i] = cpu[(size_t) e * n + i];
}
/// The prompt's causal softmax: row (h, t) of S (ld floats, P cells) -> softmax(S * scale) over the cells
/// [0, pos0 + t], 0 past them, as FP16 probabilities (S16, the same row offsets, ld halves).  grid (T, H), block 256.
__global__ void k_attn_softmax16(const float* S, __half* S16, int ld, int T, int P, int pos0, float scale) {
    __shared__ float sh[kThreads];
    const int t = blockIdx.x, h = blockIdx.y;
    const float* row = S + ((size_t) h * T + t) * ld;
    __half* out = S16 + ((size_t) h * T + t) * ld;
    const int n = min(P, pos0 + t + 1);
    float mx = -INFINITY;
    for (int p = threadIdx.x; p < n; p += blockDim.x) mx = fmaxf(mx, row[p] * scale);
    mx = block_max(mx, sh);
    float sum = 0.f;
    for (int p = threadIdx.x; p < n; p += blockDim.x) sum += expf(row[p] * scale - mx);
    sum = block_sum(sum, sh);
    const float inv = 1.0f / sum;
    for (int p = threadIdx.x; p < P; p += blockDim.x) out[p] = __float2half(p < n ? expf(row[p] * scale - mx) * inv : 0.f);
}
/// att *= sigmoid(gate) (the attention output gate), n values.
__global__ void k_gate_mul(float* att, const float* gate, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) att[i] *= sigm(gate[i]);
}

/// The prompt's routed entries sorted by expert for MMQ: bounds[x] .. bounds[x + 1] are expert x's rows; sorted row r
/// holds entry dst[r] (= t * K + k, the row of the per-slot outputs) of token src[r].  The order inside an expert is the
/// atomics' (no output depends on it: every row's products are its own).  cnt / cur: n_expert ints of scratch.
__global__ void k_route_count(const int32_t* ids, int n_ent, int32_t* cnt) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n_ent) atomicAdd(&cnt[ids[e]], 1);
}
__global__ void k_route_scan(const int32_t* cnt, int n_expert, int32_t* bounds, int32_t* cur, int32_t* max_rows) {
    if (threadIdx.x != 0) return;
    int pos = 0, mx = 0;
    for (int x = 0; x < n_expert; ++x) {
        bounds[x] = pos;
        cur[x] = pos;
        pos += cnt[x];
        mx = max(mx, cnt[x]);
    }
    bounds[n_expert] = pos;
    *max_rows = mx;
}
__global__ void k_route_scatter(const int32_t* ids, int n_ent, int K_, int32_t* cur, int32_t* dst, int32_t* src,
                                int32_t* inv) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n_ent) return;
    const int r = atomicAdd(&cur[ids[e]], 1);
    dst[r] = e;
    src[r] = e / K_;
    inv[e] = r;   // entry e's sorted row: where its down product lands
}

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
// Each Expert's rows are emitted in ascending original entry order. A slot's
// position within the MMQ tile is identical across runs of the same prompt.
__global__ void k_route_scatter_stable(const int32_t* ids, int n_ent, int top_k,
                                       const int32_t* bounds, int32_t* src, int32_t* inverse) {
    const int expert = blockIdx.x;
    const int lane = threadIdx.x;
    int base = bounds[expert];
    const int end = bounds[expert + 1];
    for (int start = 0; start < n_ent && base < end; start += 32) {
        const int entry = start + lane;
        const bool match = entry < n_ent && ids[entry] == expert;
        const unsigned mask = __ballot_sync(0xffffffffu, match);
        if (match) {
            const int row = base + __popc(mask & ((1u << lane) - 1u));
            src[row] = entry / top_k;
            inverse[entry] = row;
        }
        base += __popc(mask);
    }
}
#endif

/// The greedy pick of one logits row: out = argmax (lowest id on ties).  Stage 1: `gridDim.x` blocks each write the
/// best of their stride into (pv, pi); stage 2 (one block, n = the stage-1 block count) reads those.
__global__ void k_argmax(const float* x, int n, int32_t* out, float* pv, int32_t* pi, bool stage2) {
    __shared__ float bv[kThreads];
    __shared__ int bi[kThreads];
    // row blockIdx.y: its logits (stage 1, n = the vocabulary) and its kArgBlocks partials
    x += (size_t) blockIdx.y * (stage2 ? 0 : n);
    pv += (size_t) blockIdx.y * 128;
    pi += (size_t) blockIdx.y * 128;
    out += blockIdx.y;
    float v = -INFINITY;
    int id = 0x7fffffff;
    if (stage2) {
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            if (pv[i] > v || (pv[i] == v && pi[i] < id)) { v = pv[i]; id = pi[i]; }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
            if (x[i] > v) { v = x[i]; id = i; }
    }
    bv[threadIdx.x] = v;
    bi[threadIdx.x] = id;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) {
            const float ov = bv[threadIdx.x + s];
            const int oi = bi[threadIdx.x + s];
            if (ov > bv[threadIdx.x] || (ov == bv[threadIdx.x] && oi < bi[threadIdx.x])) {
                bv[threadIdx.x] = ov;
                bi[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        if (stage2) *out = bi[0];
        else { pv[blockIdx.x] = bv[0]; pi[blockIdx.x] = bi[0]; }
    }
}
constexpr int kArgBlocks = 128;   // (the row stride of k_argmax's partials)

unsigned grid1(int64_t n, int b = kThreads) { return (unsigned) ((n + b - 1) / b); }

/// out[t][o] = W[o] . x[t] in FP32 for a prompt chunk's small F32 projections (the router, the GDN alpha / beta,
/// the shared expert's gate: n_out <= 256): a (16 TM) x 64 output tile per block, K in steps of 16 through shared
/// memory, TM x 4 outputs per thread (TM = 4 for the router, 1 for the 32-wide alpha / beta: more blocks).  hipBLAS
/// picked 8 x 8 / 16 x 16 tiles for these shapes (~10% of a prompt).  K % 4 == 0.
template <int TM>
__global__ void __launch_bounds__(256) k_sgemm_nt(const float* __restrict__ W, const float* __restrict__ x,
                                                  float* __restrict__ out, int K, int n_out, int T, int ldo, int kz) {
    constexpr int BM = 16 * TM, BN = 64, BK = 16;
    const int kb = blockIdx.z * kz, ke = min(K, kb + kz);   // split-K: this block's K range, its own partial
    out += (size_t) blockIdx.z * T * ldo;
    __shared__ float As[BK][BM + 4], Bs[BK][BN + 4];
    const int tid = threadIdx.x;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int tm = (tid / 16) * TM, tn = (tid % 16) * 4;
    const int lr = tid / 4, lk = (tid % 4) * 4;   // this thread's loads: row lr of each tile, k lk .. lk + 3
    float acc[TM][4] = {};
    for (int k0 = kb; k0 < ke; k0 += BK) {
        if (lr < BM) {
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
            if (m0 + lr < T && k0 + lk < ke) a = *reinterpret_cast<const float4*>(x + (size_t) (m0 + lr) * K + k0 + lk);
            As[lk][lr] = a.x; As[lk + 1][lr] = a.y; As[lk + 2][lr] = a.z; As[lk + 3][lr] = a.w;
        }
        float4 b = make_float4(0.f, 0.f, 0.f, 0.f);
        if (n0 + lr < n_out && k0 + lk < ke) b = *reinterpret_cast<const float4*>(W + (size_t) (n0 + lr) * K + k0 + lk);
        Bs[lk][lr] = b.x; Bs[lk + 1][lr] = b.y; Bs[lk + 2][lr] = b.z; Bs[lk + 3][lr] = b.w;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            float ar[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i) ar[i] = As[k][tm + i];
            const float4 bv = *reinterpret_cast<const float4*>(&Bs[k][tn]);
            const float br[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (m0 + tm + i < T && n0 + tn + j < n_out) out[(size_t) (m0 + tm + i) * ldo + n0 + tn + j] = acc[i][j];
}

/// out[i] = the sum of the split-K partials part[z][i] in order (deterministic), n values each.
__global__ void k_sum_splits(const float* part, float* out, int64_t n, int splits) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = 0.f;
    for (int z = 0; z < splits; ++z) a += part[(size_t) z * n + i];
    out[i] = a;
}

/// x f32 -> FP16 bits (the prompt GEMMs' activations).
__global__ void k_to_f16(const float* x, __half* y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}

/// The GDN conv for T tokens in ONE launch (the prompt): one block per 128-channel head, thread = channel, the
/// 3-entry history carried in registers across the tokens and written back at the end; SiLU, then the L2 norm of the
/// q/k heads (block < qk_heads) per token - fused_gdn_conv_l2's arithmetic, token after token.  History [channel][3].
__global__ void __launch_bounds__(128) k_conv_seq(float* hist, const float* qkv, const float* w, float* h, int C,
                                                  int qk_heads, float eps, int T, bool write) {
    __shared__ float part[4];
    const int c = blockIdx.x * 128 + threadIdx.x;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f;
    if (gridDim.y == 1 || blockIdx.y == 0) {   // other tiles read only qkv; avoid racing tile zero's history write
        v0 = hist[c * 3]; v1 = hist[c * 3 + 1]; v2 = hist[c * 3 + 2];
    }
    // Prompt tiles run independently. Only tile zero writes the final history; each later tile's history is
    // the same three preceding inputs as in the sequential loop. Decode / verify / commit use one tile.
    int t_first = 0, t_end = T;
    const bool tiled = gridDim.y > 1;
    if (tiled) {
        t_first = (int) blockIdx.y * kConvTile;
        t_end = min(T, t_first + kConvTile);
        if (t_first == 0 && write) {
            const float old3[3] = {v0, v1, v2};
            for (int k = 0; k < 3; ++k) {
                const int idx = T - 3 + k;
                hist[c * 3 + k] = idx >= 0 ? qkv[(size_t) idx * C + c] : old3[idx + 3];
            }
        }
        if (t_first > 0) {
            v0 = qkv[(size_t) (t_first - 3) * C + c];
            v1 = qkv[(size_t) (t_first - 2) * C + c];
            v2 = qkv[(size_t) (t_first - 1) * C + c];
        }
        if (t_first >= T) return;
    }
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    const bool qk = (int) blockIdx.x < qk_heads;
    for (int t = t_first; t < t_end; ++t) {
        const float x = qkv[(size_t) t * C + c];
        const float sum = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        v0 = v1;
        v1 = v2;
        v2 = x;
        float y = sum / (1.0f + __expf(-sum));
        if (qk) {
            float sq = y * y;
            for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
            if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
            __syncthreads();
            const float ss = part[0] + part[1] + part[2] + part[3];
            __syncthreads();
            y *= rsqrtf(ss + eps);
        }
        h[(size_t) t * C + c] = y;
    }
    if (!write || tiled) return;   // verify: commit owns it; tile zero already stored it
    hist[c * 3] = v0;
    hist[c * 3 + 1] = v1;
    hist[c * 3 + 2] = v2;
}

/// The gated delta rule + SiLU-gated norm for T tokens in ONE launch (the prompt): fused_gdn_step_norm's kernel
/// (block = one V head, 128 columns x 4 row groups, state [row][head][col]) with its 32 state rows per thread kept in
/// registers across the tokens.  h (T, C) = q | k | v, gate / beta (T, HV), z / y (T, ZV).
__global__ void __launch_bounds__(512) k_gdn_seq(float* state, const float* h, int C, const float* gate,
                                                 const float* beta, const float* z, const float* gamma, float eps,
                                                 float* y, int h_k, int h_v, int T, bool write) {
    constexpr int S = 128, RG = 4, RPG = 32;
    __shared__ float sk[S], sq[S];
    __shared__ float red_kv[RG][S];
    __shared__ float red_o[RG][S];
    __shared__ float wsum[S * RG / 32];
    const int head = blockIdx.x, col = threadIdx.x, rg = threadIdx.y, tid = rg * S + col;
    const int qh = head % h_k;
    const int ZV = h_v * S;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    for (int t = 0; t < T; ++t) {
        const float* ht = h + (size_t) t * C;
        if (tid < S) { sk[tid] = ht[h_k * S + qh * S + tid]; sq[tid] = ht[qh * S + tid]; }
        __syncthreads();
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red_kv[rg][col] = kv;
        __syncthreads();
        const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
        const float delta = (ht[2 * h_k * S + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        red_o[rg][col] = o;
        __syncthreads();
        float oc = 0.0f, sq_part = 0.0f;
        if (rg == 0) {
            oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf((float) S);
            sq_part = oc * oc;
        }
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
        __syncthreads();
        if (rg == 0 && y != nullptr) {   // (the commit runs without outputs)
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float scale = rsqrtf(ss / (float) S + eps);
            const float zz = z[(size_t) t * ZV + head * S + col];
            y[(size_t) t * ZV + head * S + col] = oc * scale * gamma[col] * (zz / (1.0f + __expf(-zz)));
        }
        __syncthreads();   // sk / sq / the reductions are rewritten by the next token
    }
    if (!write) return;   // a verify window: the state is commit()'s to write
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
}

/// The prompt's gated delta rule with more parallelism: a state column's update needs only that column (kv, delta and
/// the output o all reduce over the rows), so a V head splits into kGdnColGroups blocks of 128 / kGdnColGroups columns,
/// each with 16 row groups of 8 rows (512 threads, 8 state values per thread in registers).  Writes the raw outputs
/// o (T, HV * 128); k_gdn_norm applies the SiLU-gated RMS norm.  grid (HV, kGdnColGroups), block (32, 16).
constexpr int kGdnColGroups = 4;
__global__ void __launch_bounds__(512) k_gdn_seq_cols_old(float* state, const float* h, int C, const float* gate,
                                                      const float* beta, float* o_raw, int h_k, int h_v, int T) {
    constexpr int S = 128, NC = S / kGdnColGroups, RG = 16, RPG = S / RG;
    __shared__ float sk[S], sq[S];
    __shared__ float red_kv[RG][NC];
    __shared__ float red_o[RG][NC];
    const int head = blockIdx.x, cl = threadIdx.x, rg = threadIdx.y, tid = rg * NC + cl;
    const int col = blockIdx.y * NC + cl;
    const int qh = head % h_k;
    float sv[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) sv[r] = base[r * row_stride];
    for (int t = 0; t < T; ++t) {
        const float* ht = h + (size_t) t * C;
        if (tid < S) { sk[tid] = ht[h_k * S + qh * S + tid]; sq[tid] = ht[qh * S + tid]; }
        __syncthreads();
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(sv[r], sk[rg * RPG + r], kv);
        red_kv[rg][cl] = kv;
        __syncthreads();
        float kv_col = 0.0f;
#pragma unroll
        for (int i = 0; i < RG; ++i) kv_col += red_kv[i][cl];
        const float delta = (ht[2 * h_k * S + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            sv[r] = fmaf(g, sv[r], sk[rg * RPG + r] * delta);
            o = fmaf(sv[r], sq[rg * RPG + r], o);
        }
        red_o[rg][cl] = o;
        __syncthreads();
        if (rg == 0) {
            float oc = 0.0f;
#pragma unroll
            for (int i = 0; i < RG; ++i) oc += red_o[i][cl];
            o_raw[(size_t) t * h_v * S + head * S + col] = oc * rsqrtf((float) S);
        }
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = sv[r];
}
__global__ void __launch_bounds__(512) k_gdn_seq_cols(float* state, const float* h, int C, const float* gate,
                                                      const float* beta, float* o_raw, int h_k, int h_v, int T) {
    constexpr int S = 128, NC = S / kGdnColGroups, RG = 16, RPG = S / RG;
    // two barriers per token (was three): sk / sq are double-buffered, and the output sum of token t is done after token t + 1's first
    // barrier, off the chain of the recurrence (red_o is read between that barrier and the next one, written after it)
    __shared__ float sk[2][S], sq[2][S];
    __shared__ float red_kv[RG][NC];
    __shared__ float red_o[RG][NC];
    const int head = blockIdx.x, cl = threadIdx.x, rg = threadIdx.y, tid = rg * NC + cl;
    const int col = blockIdx.y * NC + cl;
    const int qh = head % h_k;
    float sv[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) sv[r] = base[r * row_stride];
    // the next token's inputs are loaded while this one is computed (the loads were the head of every iteration)
    float nsk = 0.0f, nsq = 0.0f, nvv = 0.0f, ngate = 0.0f, nbeta = 0.0f;
    auto load = [&](int t) {
        const float* ht = h + (size_t) t * C;
        if (tid < S) { nsk = ht[h_k * S + qh * S + tid]; nsq = ht[qh * S + tid]; }
        nvv = ht[2 * h_k * S + head * S + col];
        ngate = gate[(size_t) t * h_v + head];
        nbeta = beta[(size_t) t * h_v + head];
    };
    if (T > 0) load(0);
    for (int t = 0; t < T; ++t) {
        const int par = t & 1;
        if (tid < S) { sk[par][tid] = nsk; sq[par][tid] = nsq; }
        const float vcur = nvv, gcur = ngate, bcur = nbeta;
        if (t + 1 < T) load(t + 1);
        __syncthreads();
        if (t > 0 && rg == 0) {   // token t - 1's output
            float oc = 0.0f;
#pragma unroll
            for (int i = 0; i < RG; ++i) oc += red_o[i][cl];
            o_raw[(size_t) (t - 1) * h_v * S + head * S + col] = oc * rsqrtf((float) S);
        }
        const float g = __expf(gcur);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(sv[r], sk[par][rg * RPG + r], kv);
        red_kv[rg][cl] = kv;
        __syncthreads();
        float kv_col = 0.0f;
#pragma unroll
        for (int i = 0; i < RG; ++i) kv_col += red_kv[i][cl];
        const float delta = (vcur - g * kv_col) * bcur;
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            sv[r] = fmaf(g, sv[r], sk[par][rg * RPG + r] * delta);
            o = fmaf(sv[r], sq[par][rg * RPG + r], o);
        }
        red_o[rg][cl] = o;
    }
    __syncthreads();
    if (T > 0 && rg == 0) {   // the last token's output
        float oc = 0.0f;
#pragma unroll
        for (int i = 0; i < RG; ++i) oc += red_o[i][cl];
        o_raw[(size_t) (T - 1) * h_v * S + head * S + col] = oc * rsqrtf((float) S);
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = sv[r];
}
/// y = rms(o) * gamma * SiLU(z) per (token, V head): grid (HV, T), block 128.
__global__ void __launch_bounds__(128) k_gdn_norm(const float* o_raw, const float* z, const float* gamma, float eps,
                                                  float* y, int h_v) {
    __shared__ float part[4];
    const size_t i = ((size_t) blockIdx.y * h_v + blockIdx.x) * 128 + threadIdx.x;
    const float oc = o_raw[i];
    float sq = oc * oc;
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
    __syncthreads();
    const float ss = part[0] + part[1] + part[2] + part[3];
    const float scale = rsqrtf(ss / 128.0f + eps);
    const float zz = z[i];
    y[i] = oc * scale * gamma[threadIdx.x] * (zz / (1.0f + __expf(-zz)));
}

// ------------------------------------------------------------------------------------------------ the model
struct Mat {
    const uint8_t* d = nullptr;   // device, GGUF blocks
    int type = -1;
    int n_in = 0, n_out = 0;
};

struct Layer {
    bool attn = false;
    const float *attn_norm = nullptr, *post_norm = nullptr;
    // GDN
    Mat qkv, zg, ssm_out;
    const float *alpha = nullptr, *beta = nullptr, *dt = nullptr, *ssm_a = nullptr, *conv = nullptr, *ssm_norm = nullptr;
    const float *conv_right = nullptr, *bd_scale = nullptr, *bd_bias = nullptr, *bd_c = nullptr;
    // attention
    Mat wq, wk, wv, wo;
    const float *q_norm = nullptr, *k_norm = nullptr;
    // MoE
    const float* router = nullptr;   // [n_expert][N] f32
    float* router_ext = nullptr;     // the same with the shared expert's gate row appended: [n_expert + 1][N]
    Mat sh_gate, sh_up, sh_down;
    const float* sh_gate_inp = nullptr;   // [N]
    K::NativeExpertLayout L;
    uint8_t* blobs = nullptr;   // n_expert blobs, `stride` bytes apart (L.bytes rounded up to whole blocks of every
    size_t stride = 0;          // part's type, so MMQ can step over them by blocks), then kMmqTail zero bytes
                                // (hybrid mode: n_slots slots, see place_experts)
    // the GGUF's expert tensors (the mapped file stays open): place_experts builds the blobs from them
    const uint8_t *src_g = nullptr, *src_u = nullptr, *src_d = nullptr;
    size_t src_gsz = 0, src_dsz = 0;
    uint8_t* hblobs = nullptr;  // hybrid mode: every expert's blob in host memory, `stride` apart
    int n_slots = 0;            // hybrid mode: the experts resident in VRAM
};

struct Model {
    strata::core::ModelGeometry g;
    std::shared_ptr<strata::GgufModel> file;   // kept mapped: the experts are placed after the engine's buffers
    bool hybrid = false;                       // not every expert fits in VRAM: slots + the CPU pool
    bool clover = false, clover_coreset = true;
    float clover_top_p = 0.9f;
    int32_t mask_token = 151669;
    // the packed Q8_0 decode copies (gguf weights, packed copy, bytes): given back when that lets every expert fit
    std::vector<std::tuple<const uint8_t*, uint8_t*, size_t>> packed;
    // the GGUF-native MTP block (blk.<n_layers>, loaded with --mtp): eh_proj over [enorm(e) | hnorm(h)], then an
    // attention + MoE layer, shared_head_norm, the main head
    bool has_mtp = false;
    Layer mtp;
    Mat eh_proj;
    const float *mtp_enorm = nullptr, *mtp_hnorm = nullptr, *mtp_shnorm = nullptr;
    int64_t top_k = 8;
    float eps = 1e-6f, rope_base = 1e7f;
    int n_rot = 64;
    bool vision_rope = true;   // Qwen3.6 interleaved M-RoPE sections {11,11,10,0}
    int32_t image_pad = V::kImagePad;
    std::vector<Layer> layers;
    const float* out_norm = nullptr;
    Mat head;
    const uint8_t* embd = nullptr;
    int embd_type = -1;
    size_t embd_row = 0;
};

constexpr size_t kMmqTail = 4096;
constexpr int kIq3Xxs = 18;

size_t gcd_sz(size_t a, size_t b) { return b ? gcd_sz(b, a % b) : a; }
size_t lcm_sz(size_t a, size_t b) { return a / gcd_sz(a, b) * b; }
size_t block_bytes(int type) {
    int be = 0, bb = 0;
    return strata::block_geometry((uint32_t) type, be, bb) ? (size_t) bb : 1;
}   // zeroed bytes after the last expert (MMQ reads a little past a matrix)

size_t row_bytes(int type, int64_t n) {
    int be = 0, bb = 0;
    if (!strata::block_geometry((uint32_t) type, be, bb)) return 0;
    return (size_t) (n / be) * (size_t) bb;
}

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
bool has_tiel_mmq_layout(const Model& model) {
    // Match Tiel Coder UD-IQ3_XXS main-layer weights. Keep other IQ3_XXS
    // model layouts on their existing native path.
    constexpr int kIq2S = 22, kIq4Xs = 23;
    if (model.clover || model.g.n_expert != 256 || model.g.n_ff != 512 ||
        model.top_k != 8 || model.layers.size() != 40)
        return false;
    const auto layers_with_type = [&](int down_type) {
        return std::count_if(model.layers.begin(), model.layers.end(), [&](const Layer& layer) {
            return layer.L.gu_type == kIq2S && layer.L.d_type == down_type && layer.L.tail_off == 0 &&
                   layer.stride % block_bytes(kIq2S) == 0 && layer.stride % block_bytes(down_type) == 0;
        });
    };
    return layers_with_type(kIq3Xxs) == 37 && layers_with_type(kIq4Xs) == 3;
}

// Limit the resident prefill route to the measured Qwen3.6 UD-IQ3_XXS
// layout. Tiel shares the geometry but has different Expert quantizers.
bool has_q36_resident_layout(const Model& model) {
    constexpr int kIq2S = 22, kIq3S = 21, kIq4Xs = 23;
    if (model.clover || model.g.n_expert != 256 || model.g.n_ff != 512 ||
        model.top_k != 8 || model.layers.size() != 40 || !model.has_mtp)
        return false;
    int iq2_gate = 0, iq3_down = 0;
    for (const Layer& layer : model.layers) {
        if (layer.L.gu_type == kIq2S) ++iq2_gate;
        else if (layer.L.gu_type != kIq3S) return false;
        if (layer.L.d_type == kIq3S) ++iq3_down;
        else if (layer.L.d_type != kIq4Xs) return false;
    }
    return iq2_gate == 39 && iq3_down == 37;
}
#endif

float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// IEEE binary16 -> f32 by hand. __ushort_as_half is a __device__ intrinsic and
// upload_f32 runs on the host, so a CUDA toolkit older than 12.5 refuses the
// call; widen the bits here instead, the way bf16_to_f32 does.
float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000) << 16;
    const uint32_t exponent = (h >> 10) & 0x1f;
    const uint32_t mantissa = h & 0x3ff;
    uint32_t u;
    if (exponent == 0) {
        if (mantissa == 0) {
            u = sign;                                               // +-0
        } else {
            uint32_t m = mantissa, shift = 0;                        // subnormal: normalize it
            while ((m & 0x400) == 0) {
                m <<= 1;
                ++shift;
            }
            u = sign | ((uint32_t) (127 - 14 - shift) << 23) | ((m & 0x3ff) << 13);
        }
    } else if (exponent == 0x1f) {
        u = sign | 0x7f800000u | (mantissa << 13);                   // inf / nan
    } else {
        u = sign | ((exponent + (127 - 15)) << 23) | (mantissa << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/// A tensor as f32 on the device (F32 as it is, BF16 / F16 widened).
float* upload_f32(const strata::TensorInfo& t, const uint8_t* src) {
    std::vector<float> h((size_t) t.elements());
    if (t.type == 0) std::memcpy(h.data(), src, h.size() * 4);
    else if (t.type == 30)
        for (size_t i = 0; i < h.size(); ++i) h[i] = bf16_to_f32((uint16_t) (src[2 * i] | (src[2 * i + 1] << 8)));
    else if (t.type == 1)   // F16
        for (size_t i = 0; i < h.size(); ++i)
            h[i] = f16_to_f32((uint16_t) (src[2 * i] | (src[2 * i + 1] << 8)));
    else if (t.type == 2 && h.size() % 32 == 0) {
        // Official Clover Q4_0 also quantizes the small alpha/beta matrices.
        for (size_t b = 0; b < h.size() / 32; ++b) {
            const uint8_t* block = src + b * 18;
            const float d = f16_to_f32((uint16_t) (block[0] | (block[1] << 8)));
            for (int j = 0; j < 16; ++j) {
                h[b * 32 + j] = d * ((int) (block[2 + j] & 15) - 8);
                h[b * 32 + j + 16] = d * ((int) (block[2 + j] >> 4) - 8);
            }
        }
    } else if (t.type == 8 && h.size() % 32 == 0) {
        // Q8_0 (the Q8_0 file stores ssm_alpha / ssm_beta so): blocks of an fp16 scale and 32 int8, widened here
        for (size_t b = 0; b < h.size() / 32; ++b) {
            const uint8_t* q = src + b * 34;
            const float d = f16_to_f32((uint16_t) (q[0] | (q[1] << 8)));
            for (int j = 0; j < 32; ++j) h[b * 32 + j] = d * (float) (int8_t) q[2 + j];
        }
    } else {
        std::fprintf(stderr, "tinystrata: %s is %s, expected F32, BF16, F16 or Q8_0\n", t.name.c_str(), t.type_name());
        std::exit(1);
    }
    float* d = nullptr;
    CK(cudaMalloc(&d, h.size() * 4));
    CK(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
    return d;
}

bool load(const std::string& path, Model& m, std::string& err, bool want_mtp) {
    const auto t0 = Clock::now();
    m.file = std::make_shared<strata::GgufModel>(strata::GgufModel::open(path));
    const strata::GgufModel& gm = *m.file;
    if (!strata::core::geometry_from_gguf(gm.meta(), m.g, m.top_k, err)) return false;
    m.clover = m.g.family == strata::ModelFamily::CloverMoe;
    if (!strata::model_family_runs(m.g.family)) {
        err = "tinystrata requires qwen35moe or clover_moe";
        return false;
    }
    size_t checked = 0;
    if (!strata::core::check_gguf_layout(gm, m.g, err, &checked)) return false;
    const auto& g = m.g;
    if (g.head_dim != 256 || g.ssm_state_size != 128 || g.ssm_d_conv != 4 || g.n_expert > 512 || m.top_k > 15) {
        err = "a geometry this driver's kernels do not take (head 256, state 128, conv 4, <= 512 experts, top-k <= 15)";
        return false;
    }
    const std::string p = std::string(strata::model_family_arch(m.g.family)) + ".";
    if (m.clover) {
        m.vision_rope = false;
        if (const auto* v = gm.meta().get(p + "moe_block_coreset_enabled")) m.clover_coreset = v->u != 0;
        if (const auto* v = gm.meta().get(p + "moe_block_coreset_top_p")) m.clover_top_p = (float) v->num();
        if (!(m.clover_top_p > 0.f && m.clover_top_p <= 1.f)) { err = "invalid Clover coreset top_p"; return false; }
    }
    if (const strata::MetaValue* v = gm.meta().get(p + "attention.layer_norm_rms_epsilon")) m.eps = (float) v->num();
    if (const strata::MetaValue* v = gm.meta().get(p + "rope.freq_base")) m.rope_base = (float) v->num();
    if (const strata::MetaValue* v = gm.meta().get(p + "rope.dimension_count")) m.n_rot = (int) v->u;
    if (const strata::MetaValue* v = gm.meta().get(p + "ple.image_token_id")) m.image_pad = (int32_t) v->u;
    if (const strata::MetaValue* v = gm.meta().get(p + "rope.dimension_sections")) {
        m.vision_rope = v->type == strata::MetaType::ARRAY && v->items.size() >= 3 &&
                        v->items[0].u == 11 && v->items[1].u == 11 && v->items[2].u == 10;
        for (size_t i = 3; i < v->items.size(); ++i) m.vision_rope = m.vision_rope && v->items[i].u == 0;
    }
    uint64_t bytes = 0;
    auto find = [&](const std::string& name, size_t& s) -> const strata::TensorInfo* {
        const strata::TensorInfo* t = gm.find(name, &s);
        if (!t) {
            std::fprintf(stderr, "tinystrata: missing %s\n", name.c_str());
            std::exit(1);
        }
        return t;
    };
    auto f32 = [&](const std::string& name) -> const float* {
        size_t s = 0;
        const strata::TensorInfo* t = find(name, s);
        bytes += t->elements() * 4;
        return upload_f32(*t, gm.shard(s).tensor_data(*t));
    };
    auto mat = [&](const std::string& name) -> Mat {
        size_t s = 0;
        const strata::TensorInfo* t = find(name, s);
        Mat w;
        w.type = (int) t->type;
        w.n_in = (int) t->shape[0];
        w.n_out = (int) t->shape[1];
        if (!K::native_mmvq_supported(w.type)) {
            std::fprintf(stderr, "tinystrata: %s is %s, which the native MMVQ does not take\n", name.c_str(), t->type_name());
            std::exit(1);
        }
        const uint64_t nb = strata::tensor_payload_bytes(*t);
        uint8_t* d = nullptr;
        CK(cudaMalloc(&d, nb));
        CK(cudaMemcpy(d, gm.shard(s).tensor_data(*t), nb, cudaMemcpyHostToDevice));
        bytes += nb;
        w.d = d;
        // STRATA_Q8_PACKED (on by default here): the lossless qs / d plane copy the Q8_0 decode kernels read instead,
        // bitwise the same outputs
        if (w.type == 8 && K::native_q8_0_packed_enabled() && K::native_q8_0_packed_eligible(w.n_in, w.n_out)) {
            std::vector<uint8_t> packed(nb);
            K::native_q8_0_pack_host(gm.shard(s).tensor_data(*t), packed.data(), w.n_in, w.n_out);
            uint8_t* pd = nullptr;
            CK(cudaMalloc(&pd, nb));
            CK(cudaMemcpy(pd, packed.data(), nb, cudaMemcpyHostToDevice));
            K::native_q8_0_packed_register(d, pd, w.n_in, w.n_out);
            m.packed.emplace_back(d, pd, (size_t) nb);
            bytes += nb;
        }
        return w;
    };
    auto L = [](int64_t l, const char* s) { return "blk." + std::to_string(l) + "." + s; };
    m.layers.resize((size_t) g.n_layers);
    // the MTP block whenever the file has one, with or without drafts (--mtp): the VRAM it takes is then the same
    // either way, so the hybrid mode's slot tables - and with them the greedy text - do not depend on --mtp
    (void) want_mtp;
    m.has_mtp = g.n_mtp_layers > 0;
    for (int64_t l = 0; l < g.n_layers + (m.has_mtp ? 1 : 0); ++l) {
        const bool is_mtp = l == g.n_layers;
        Layer& y = is_mtp ? m.mtp : m.layers[(size_t) l];
        y.attn = is_mtp || strata::core::is_attention_layer(g, l);
        y.attn_norm = f32(L(l, "attn_norm.weight"));
        y.post_norm = f32(L(l, "post_attention_norm.weight"));
        if (!y.attn) {
            y.qkv = mat(L(l, "attn_qkv.weight"));
            y.zg = mat(L(l, "attn_gate.weight"));
            y.ssm_out = mat(L(l, "ssm_out.weight"));
            y.alpha = f32(L(l, "ssm_alpha.weight"));
            y.beta = f32(L(l, "ssm_beta.weight"));
            y.dt = f32(L(l, "ssm_dt.bias"));
            y.ssm_a = f32(L(l, "ssm_a"));
            y.conv = f32(L(l, "ssm_conv1d.weight"));
            y.ssm_norm = f32(L(l, "ssm_norm.weight"));
            if (m.clover) {
                // Clover exports raw A_log, whereas Qwen exports -exp(A_log).
                std::vector<float> raw((size_t) g.ssm_v_heads);
                CK(cudaMemcpy(raw.data(), y.ssm_a, raw.size() * sizeof(float), cudaMemcpyDeviceToHost));
                for (float& value : raw) value = -std::exp(value);
                CK(cudaMemcpy(const_cast<float*>(y.ssm_a), raw.data(), raw.size() * sizeof(float), cudaMemcpyHostToDevice));
                y.conv_right = f32(L(l, "ssm_conv1d.weight_right"));
                y.bd_scale = f32(L(l, "ssm_bd_logit_scale.weight"));
                y.bd_bias = f32(L(l, "ssm_bd_history.bias"));
                y.bd_c = f32(L(l, "ssm_bd_history.weight"));
            }
        } else {
            y.wq = mat(L(l, "attn_q.weight"));
            y.wk = mat(L(l, "attn_k.weight"));
            y.wv = mat(L(l, "attn_v.weight"));
            y.wo = mat(L(l, "attn_output.weight"));
            y.q_norm = f32(L(l, "attn_q_norm.weight"));
            y.k_norm = f32(L(l, "attn_k_norm.weight"));
        }
        y.router = f32(L(l, "ffn_gate_inp.weight"));
        y.sh_gate = mat(L(l, "ffn_gate_shexp.weight"));
        y.sh_up = mat(L(l, "ffn_up_shexp.weight"));
        y.sh_down = mat(L(l, "ffn_down_shexp.weight"));
        y.sh_gate_inp = f32(L(l, "ffn_gate_inp_shexp.weight"));
        CK(cudaMalloc(&y.router_ext, (size_t) (g.n_expert + 1) * g.n_embd * 4));
        CK(cudaMemcpy(y.router_ext, y.router, (size_t) g.n_expert * g.n_embd * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(y.router_ext + (size_t) g.n_expert * g.n_embd, y.sh_gate_inp, (size_t) g.n_embd * 4,
                      cudaMemcpyDeviceToDevice));
        bytes += (size_t) (g.n_expert + 1) * g.n_embd * 4;
        // the routed experts: [gate | up | down] per expert, the native expert layout
        size_t sg = 0, su = 0, sd = 0;
        const strata::TensorInfo* tg = find(L(l, "ffn_gate_exps.weight"), sg);
        const strata::TensorInfo* tu = find(L(l, "ffn_up_exps.weight"), su);
        const strata::TensorInfo* td = find(L(l, "ffn_down_exps.weight"), sd);
        if (tg->type != tu->type) {
            err = L(l, "ffn_gate_exps / ffn_up_exps differ in type");
            return false;
        }
        if (!K::native_expert_supported((int) tg->type, (int) td->type, g.n_embd, g.n_ff)) {
            err = L(l, "experts are ") + tg->type_name() + "/" + td->type_name() + ", which the native expert kernels " +
                  "do not take (build with -DSTRATA_Q6K_EXPERTS=ON for Q6_K)";
            return false;
        }
        y.L = K::native_expert_layout((int) tg->type, (int) td->type, g.n_embd, g.n_ff);
        const size_t gsz = (size_t) g.n_ff * y.L.gu_row, dsz = (size_t) g.n_embd * y.L.d_row;
        // a stride in whole blocks of both parts' types (MMQ steps over the experts by blocks), 16-byte aligned
        const size_t al = lcm_sz(lcm_sz(block_bytes(y.L.gu_type), block_bytes(y.L.d_type)), 16);
        y.stride = (y.L.bytes + al - 1) / al * al;
        y.src_g = gm.shard(sg).tensor_data(*tg);
        y.src_u = gm.shard(su).tensor_data(*tu);
        y.src_d = gm.shard(sd).tensor_data(*td);
        y.src_gsz = gsz;
        y.src_dsz = dsz;
    }
    if (m.has_mtp) {
        const int64_t l = g.n_layers;
        m.eh_proj = mat(L(l, "nextn.eh_proj.weight"));
        m.mtp_enorm = f32(L(l, "nextn.enorm.weight"));
        m.mtp_hnorm = f32(L(l, "nextn.hnorm.weight"));
        m.mtp_shnorm = f32(L(l, "nextn.shared_head_norm.weight"));
    }
    m.out_norm = f32("output_norm.weight");
    m.head = mat("output.weight");
    {
        size_t s = 0;
        const strata::TensorInfo* t = find("token_embd.weight", s);
        m.embd_type = (int) t->type;
        m.embd_row = row_bytes(m.embd_type, (int64_t) t->shape[0]);
        const uint64_t nb = strata::tensor_payload_bytes(*t);
        uint8_t* d = nullptr;
        CK(cudaMalloc(&d, nb));
        CK(cudaMemcpy(d, gm.shard(s).tensor_data(*t), nb, cudaMemcpyHostToDevice));
        m.embd = d;
        bytes += nb;
    }
    std::fprintf(stderr, "tinystrata: %s: %zu tensors (layout checked), %.2f GiB on the GPU in %.1f s (the routed "
                 "experts are placed after the engine's buffers)\n", path.c_str(), checked, (double) bytes / (1 << 30),
                 ms_since(t0) / 1000.0);
    return true;
}

/// Expert e of layer L as its native blob [gate | up | down] (L.L.bytes) at dst (host memory).
void expert_blob(const Layer& L, int64_t e, uint8_t* dst) {
    std::memcpy(dst, L.src_g + (size_t) e * L.src_gsz, L.src_gsz);
    std::memcpy(dst + L.L.up_off, L.src_u + (size_t) e * L.src_gsz, L.src_gsz);
    std::memcpy(dst + L.L.down_off, L.src_d + (size_t) e * L.src_dsz, L.src_dsz);
}

// ------------------------------------------------------------------------------------------------ the engine
float* dalloc(size_t n) {
    float* p = nullptr;
    CK(cudaMalloc(&p, n * 4));
    CK(cudaMemset(p, 0, n * 4));
    return p;
}
template <class T> T* dalloc_t(size_t n) {
    T* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    CK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}

EP::Identity expert_artifact_identity(const Model& model) {
    // A cache-hint identity, not a full weight checksum. Bind every shard's
    // metadata and sampled content, plus the actual loaded quantized layout.
    uint64_t hash = 1469598103934665603ull;
    const auto mix = [&](const void* data, size_t bytes) {
        const auto* p = (const unsigned char*) data;
        for (size_t i = 0; i < bytes; ++i) { hash ^= p[i]; hash *= 1099511628211ull; }
    };
    const auto text = [&](const std::string& value) { mix(value.data(), value.size()); const char zero = 0; mix(&zero, 1); };
    for (size_t i = 0; i < model.file->size(); ++i) {
        const auto& shard = model.file->shard(i);
        const auto path = std::filesystem::absolute(strata::paths::native_path(shard.path())).lexically_normal();
        const auto changed = std::filesystem::last_write_time(path);
        const auto utf8 = path.generic_u8string();
        text(std::string(utf8.begin(), utf8.end())); text(std::to_string(shard.file_size()));
        text(std::to_string(changed.time_since_epoch().count()));
        std::ifstream file(path, std::ios::binary);
        if (!file || std::filesystem::file_size(path) != shard.file_size())
            throw std::runtime_error("cannot fingerprint model shard");
        constexpr uint64_t sample_bytes = 65536;
        std::array<char, sample_bytes> buffer{};
        const uint64_t count = std::min(sample_bytes, shard.file_size());
        for (uint64_t offset : {uint64_t(0), (shard.file_size() - count) / 3,
                                (shard.file_size() - count) * 2 / 3, shard.file_size() - count}) {
            file.seekg((std::streamoff) offset);
            if (!file.read(buffer.data(), (std::streamsize) count))
                throw std::runtime_error("cannot fingerprint model content");
            mix(buffer.data(), (size_t) count);
        }
        if (std::filesystem::last_write_time(path) != changed)
            throw std::runtime_error("model changed during fingerprinting");
    }
    char key[32]; std::snprintf(key, sizeof(key), "%016llx", (unsigned long long) hash);
    EP::Identity result;
    result.model = "stat-content-v1:" + std::string(key);
    result.layers = (uint32_t) (model.layers.size() + (model.has_mtp ? 1 : 0));
    result.experts = (uint32_t) model.g.n_expert;
    result.layout = std::to_string(model.g.n_embd) + ":" + std::to_string(model.g.n_ff) + ":" + std::to_string(model.top_k);
    for (size_t i = 0; i < result.layers; ++i) {
        const Layer& layer = i < model.layers.size() ? model.layers[i] : model.mtp;
        result.layout += ";" + std::to_string(layer.L.gu_type) + ":" + std::to_string(layer.L.d_type) +
                         ":" + std::to_string(layer.L.bytes) + ":" + std::to_string(layer.stride);
    }
    return result;
}

struct Engine {
    const Model* m = nullptr;
    cudaStream_t st = nullptr;
    int ctx = 32768, tmax = 512;
    int64_t pos = 0;   // cells holding a processed token
    bool vision_enabled = false, image_positions = false;
    // Stable pointer captured by decode/verify/MTP graphs; only table contents
    // change between requests. Image rows themselves are streamed into prompt
    // activations, avoiding a second persistent image allocation in VRAM.
    int32_t* mrope = nullptr;
    V::Input image_input;
    // activations [tmax][...]
    float *x, *h, *y, *qkv, *hc, *z, *alpha, *beta, *gdn_y, *qg, *kx, *vx, *q, *gate, *att, *logits_r, *eparts, *moe_out,
        *sg, *su, *shh, *sy, *sgate, *ewts, *logits;
    float* hmain = nullptr;   // [tmax][N] the main model's final normed hidden of each row (the MTP seeds)
    float* hlast = nullptr;   // [N] that of the last processed position (zeros before the first)
    void *q8, *xq, *escr;
    struct IlScratchDeleter {
        void operator()(void* p) const { if (p) (void) cudaFree(p); }
    };
    std::unique_ptr<void, IlScratchDeleter> mmvq_il_scratch;
    bool mmvq_il_enabled = false, mmvq_il_auto = false;
    int mmvq_il_override = -1; // unset: choose after placement; an explicit value retains the opt-in behavior.
    size_t mmvq_il_scratch_bytes = 0;
    int32_t *ids, *grp_start, *n_groups, *ent_dst, *ent_tok, *tok, *pos0, *pick;
    int32_t* hpin = nullptr;   // pinned staging: [0] decode token, [1] position, [2..9] picks, [10] max rows, [16..] tokens
    unsigned long long* grp_ptr;
    float *pacc, *pm, *pl, *amv;
    int32_t* ami;
    int n_chunk = 0, att_rows = 0;   // attention partials: att_rows query rows x n_chunk chunks
    std::vector<float*> conv, S;
    std::vector<A::KvCache> kv;   // per layer; MTP cache at index n_layers
    int kv_format = 0; // 0 FP32, 1 FP8, 2 INT8, 3 native FP8 MMA
    bool kv_auto = false, context_auto = false;
    bool kv_grow = true, grow_hybrid = false;
    bool report_memory = false; // INFO allocation events belong only to the serve protocol.
    int64_t kv_committed_rows = 0;
    size_t kv_logical_bytes = 0;
    // Declared before every attached Range: reverse member destruction releases
    // their mappings first, then the pool's remaining unmapped physical handles.
    std::unique_ptr<strata::qwen35::kv_grow::PagePool> kv_page_pool;
    struct KvPlane {
        std::unique_ptr<strata::qwen35::kv_grow::Range> range;
        size_t row_bytes;
    };
    std::vector<KvPlane> kv_planes;
    std::vector<std::unique_ptr<strata::qwen35::kv_grow::Range>> expert_ranges;
    std::vector<int> grow_max_slots;
    int gpu_cc = 0;
    bool int8_prompt = false, fp8_prompt = false;
    bool int8_fdec_enabled = false;
    bool tiled_prompt() const { return int8_prompt || fp8_prompt; }
    const char* kv_name() const { return kv_format == 3 ? "fp8-mma" : kv_format == 2 ? "int8" : kv_format == 1 ? "fp8" : "fp32"; }
    // verify windows (T <= kVerify): the GDN inputs of every row per layer, kept for the commit
    static constexpr int kVerify = 32;
    int verify_capacity = 8;
    int clover_draft = 0;
    int clover_lookup = 0;
    std::string clover_mode = "causal";
    int clover_block_size = 32;
    float clover_threshold = 0.95f;
    std::string clover_accept = "exact";
    float clover_accept_ratio = 0.9f, clover_accept_delta = 0.6f;
    bool clover_draft_penalty_gpu = [] {
        const char* value = std::getenv("TINYSTRATA_CLOVER_DRAFT_PENALTY_GPU");
        return !value || std::strcmp(value, "0") != 0;
    }();
    bool clover_gpu_exact_verify = [] {
        const char* value = std::getenv("TINYSTRATA_CLOVER_GPU_EXACT_VERIFY");
        return !value || std::strcmp(value, "0") != 0;
    }();
    long long clover_blocks = 0, clover_passes = 0;
    double clover_preview_ms = 0, clover_replay_ms = 0;
    double clover_select_ms = 0;
    size_t clover_copy_bytes = 0;
    long long clover_preview_cpu_entries = 0, clover_preview_gpu_entries = 0;
    long long clover_preview_wmma_calls = 0, clover_preview_simt_calls = 0;
    int clover_query_tile = 0; // HIP INT8 only; zero retains independent-query attention.
    long long clover_query_shared_calls = 0;
    int clover_gqa_heads = 0; // HIP INT8: tested automatic T1 policy or explicit diagnostic width.
    bool clover_gqa_auto = false;
    int clover_gqa_min_prefix = 8192;
    int clover_sm86_gqa_heads = 0;
    static constexpr int kCloverSm86GqaMinPrefix = 8192;
    bool clover_sm86_gqa_reported = false;
    long long clover_gqa_head_calls = 0;
    long long clover_gqa_effective_calls = 0, clover_gqa_graph_launches = 0, clover_gqa_graph_invalidations = 0;
    int clover_gqa_graph_variant = -1; // unknown / short / eligible long prefix
    std::map<cudaGraphExec_t, long long> clover_gqa_graph_nodes;
    double clover_preview_cpu_ms = 0;
    int64_t* clover_counts = nullptr;
    int32_t* clover_predictions = nullptr;
    float* clover_confidences = nullptr;
    float* clover_entropies = nullptr;
    int* clover_bad = nullptr;
    float* clover_route_mass = nullptr;
    cudaEvent_t clover_select_begin = nullptr, clover_select_end = nullptr;
    bool clover_block_preview = false;
    bool clover_fast_kernels = std::getenv("TINYSTRATA_CLOVER_OLD_KERNELS") == nullptr;
#if defined(__HIPCC__)
    bool clover_wmma_preview = true;
#else
    bool clover_wmma_preview = false; // CUDA preview is available for explicit A/B testing.
#endif
    static constexpr int kCloverWmmaRows = 16;
    bool clover_preview = false;
    std::vector<float*> v_qkv, v_hc, v_alpha, v_beta;
    // the MTP block (when loaded)
    float *mtp_cat = nullptr, *hmtp = nullptr, *logits_m = nullptr;
    int32_t *tok_m = nullptr, *pos0_m = nullptr, *pick_m = nullptr;
    // graphs: [0] the decode step, [T] a verify window of T rows, mtp1 the MTP draft step
    cudaGraphExec_t g1 = nullptr, gv[kVerify + 1] = {}, gm1 = nullptr;
    strata::prefill::Gemm gemm;
    cublasHandle_t blas = nullptr;
    float* att_s = nullptr;            // the prompt attention's scores / probabilities, kAttScoreFloats floats
    static constexpr int kSplitK = 16;
    float* sk_part = nullptr;          // the split-K partials of the F32 projections: [kSplitK][tmax][<= 257]
    __half* att_p16 = nullptr;         // the probabilities in FP16 (kAttScoreFloats halves)
    __half *k16 = nullptr, *v16 = nullptr, *q16 = nullptr;   // the prompt attention's FP16 operands
    size_t kAttScoreFloats = (size_t) 64 << 20;   // 256 MB (16 M floats when the experts' fit is close)
    // the prompt's MMQ experts
    bool use_mmq = false;
    bool main_only_mmq = false, mtp_mmq = false;
    bool auto_main_mmq_pending = false, auto_main_mmq_selected = false, auto_main_mmq_mtp = false;
    bool stable_tiel_mmq = false;
    size_t auto_main_mmq_workspace = 0;
    int mmq_min_t = 9; // Legacy/Clover keep T>kGemmT; new main-only Qwen mode protects short prompts.
    bool native_stream = false;       // stream full Expert layers, retaining native grouped arithmetic
    bool native_stream_auto = false;  // CUDA default: temporary staging only when hybrid VMM is available
    bool resident_prefill_auto = false;
    bool stage_loan_requested = false, stage_loan = false, stage_loan_active = false, stage_loan_failed = false;
    unsigned long long stage_loan_attempts = 0, stage_loan_successes = 0;
    // Auto0 prefers the existing pair and retries one buffer only when
    // capacity requires it. Explicit1/2 force that count; unknown settings use2.
    int stage_buffers_requested = 0, stage_buffers = 2, stage_buffers_preferred = 2;
    unsigned long long stage_single_fallbacks = 0, stage_loan_pair_attempts = 0, stage_loan_single_attempts = 0;
    std::unique_ptr<MMQ::Context> mctx;
    int32_t *rcnt = nullptr, *rcur = nullptr, *rbounds = nullptr, *rmax = nullptr, *ident = nullptr, *rinv = nullptr;
    void *mq_x = nullptr, *mq_hq = nullptr;
    float *mq_gu = nullptr, *mq_h = nullptr;
    __half* x16 = nullptr;
    bool use_graph = true;
    int mtp_d = 0;   // MTP drafts per speculative step (0: none)
    bool mtp_auto = false;
    int lookup_draft = 0;
    std::vector<int32_t> mtp_pending;   // accepted rows needing the main model's hidden states on a later MTP pass
    bool mtp_sampled_pending = false;
    bool expert_auto = true;
    size_t vram_reserve = (size_t) 768 << 20;

    // ---- the hybrid mode (Model::hybrid): per state index (the layers, then the MTP block) the slot tables; a
    // batch of up to hybrid_t rows runs its VRAM-resident experts on the GPU and the others on the CPU pool, side by
    // side; a bigger prompt chunk streams each layer's experts into a staging buffer for MMQ (two, double-buffered)
    struct Hy {
        std::vector<int> slot_of, exp_in_slot;
        std::vector<double> score;   // routing counts, halved at each rebalance
        std::vector<double> heat;
        std::vector<uint64_t> prompt_hist;
        int32_t* slot_of_d = nullptr;
#if defined(STRATA_Q36_CPU_POOL)
        strata::kernels::cpu::NativeFmt fmt;
#endif
    };
    std::vector<Hy> hy;
    EP::Identity expert_identity;
    EP::Profile expert_prior;
    std::filesystem::path expert_profile_path;
    bool expert_profile_loaded = false, expert_profile_dirty = false;
    bool expert_topic = false, expert_prompt_active = false;
    unsigned long long expert_profile_applied = 0, expert_profile_saves = 0, expert_topic_seeds = 0;
    unsigned long long expert_topic_new = 0;
    unsigned long long expert_prompt_read = 0, expert_prompt_entries = 0;
    double expert_profile_save_ms = 0;
    bool fair_rebalance = false, fair_rebalance_reported = false;
    size_t rebalance_next_layer = 0;
    int hybrid_t = 32;
    bool main_hybrid = false;   // some main layer is hybrid (else only the MTP block is: the decode graph stays)
    bool mtp_graph = true;      // the MTP draft step may be a graph (not when its layer is hybrid)
    bool hybrid_graph_requested = false, hybrid_graph = false, recording_hybrid = false;
    struct HybridStep { size_t layer; int rows; };
    std::vector<HybridStep> recorded_steps;
    std::map<cudaGraphExec_t, std::vector<HybridStep>> graph_steps;
#if defined(STRATA_Q36_CPU_POOL) && !defined(__HIPCC__)
    strata::qwen35::hybrid_graph::Flags *graph_flags = nullptr, *graph_flags_d = nullptr;
    float *graph_h = nullptr, *graph_h_d = nullptr, *graph_cpu = nullptr, *graph_cpu_d = nullptr;
    int32_t *graph_ids = nullptr, *graph_ids_d = nullptr, *graph_miss = nullptr, *graph_miss_d = nullptr;
    std::unique_ptr<strata::qwen35::hybrid_graph::Launcher> graph_launcher;
#endif
    /// state index li's layer runs hybrid (its experts not all in VRAM)
    bool lhy(size_t li) const {
        if (!m->hybrid) return false;
        const Layer& L = li < m->layers.size() ? m->layers[li] : m->mtp;
        return grow_hybrid || L.n_slots < (int) m->g.n_expert;
    }
#if defined(STRATA_Q36_CPU_POOL)
    std::unique_ptr<strata::kernels::cpu::ExpertPool> pool;
    std::vector<strata::kernels::cpu::ExpertJobMulti> jobs;
#endif
    float *h_h = nullptr, *cpu_out = nullptr, *ecpu = nullptr;
    int cpu_output_rows = 0;
    int32_t *h_ids = nullptr, *h_miss = nullptr, *d_miss = nullptr, *h_cnt = nullptr;
    float* cpu_out_mapped = nullptr;
    int32_t* h_miss_mapped = nullptr;
    bool mapped_cpu_output_auto = false, mapped_cpu_output_requested = false;
    bool mapped_cpu_output_enabled = false, mapped_cpu_output_pending = false;
    long long mapped_cpu_output_calls = 0, mapped_cpu_output_rows = 0;
    unsigned long long mapped_cpu_output_bytes = 0;
    float* h_h_publish = nullptr;
    int32_t* h_ids_publish = nullptr;
    int hybrid_publish_mode = 0; // HIP: 0=two DMA copies, 1=fused, 2=conditional per row
    bool route_publish_active = false;
    long long route_publish_calls = 0, route_publish_rows = 0, route_publish_skipped_rows = 0;
    // Eager hybrid decode: compact CPU rows are consumed by the combine
    // directly; mapped Graph results retain their indexed output/flag layout.
    bool cpu_compact_enabled = false, cpu_compact_pending = false;
    long long cpu_compact_calls = 0, cpu_compact_rows = 0, cpu_compact_merges_avoided = 0;
    unsigned long long cpu_compact_upload_bytes = 0, cpu_compact_unpacked_bytes = 0;
    uint8_t* acts = nullptr;   // per token: its quantized activation (kNativeActBytes)
    cudaEvent_t ev_route = nullptr;
    cudaEvent_t resident_chunk_done = nullptr;
    uint8_t* stage[2] = {};
    cudaStream_t cst = nullptr;
    cudaEvent_t ev_copy[2] = {}, ev_used[2] = {};
    std::unique_ptr<strata::qwen35::kv_grow::Range> loan_stage_ranges[2];
    size_t stage_buffer_bytes = 0, stage_loan_budget = 0;
    bool stage_loan_preflight = false;
    bool stage_cache_reduced = false;
    struct StageLoanLayer {
        int slots;
        std::vector<int> slot_of, exp_in_slot;
    };
    std::vector<StageLoanLayer> stage_loan_snapshot;
    size_t stage_loan_mapped_before = 0;
    uint64_t stage_loan_fingerprint_before = 0;
    std::vector<int> stream_seq;   // the state indices a streamed forward visits, in order
    int stream_pos = 0;
    long long hy_cpu = 0, hy_gpu = 0, hy_swaps = 0;   // entries computed on the CPU / GPU, slot replacements
    double hy_cpu_ms = 0;
    // decode / verify rows: their routing is counted once the rows are kept (commit), so a verify window's rejected
    // drafts never move the slots; the slots follow the counts at every kRebalanceEvery-th position exactly (a
    // window never steps over one), so plain and speculative decoding see the same slot tables at every position
    static constexpr int kRebalanceEvery = 32;
    bool rows_deferred = false;          // set while a decode step or a verify window runs
    bool lookup_verifying = false;
    bool draft_compatibility = false;
    std::vector<std::vector<int32_t>> row_ids;   // [main layer][row * top_k + k] of the last such call
    void count_expert(size_t li, size_t e, uint64_t hits = 1) {
        Hy& H = hy[li];
        if (expert_prompt_active) {
            if (!strata::qwen35::topic_policy::record(H.prompt_hist, e, hits))
                throw std::runtime_error("Expert prompt histogram overflow");
            if (!expert_topic) H.score[e] += (double) hits;
        } else H.score[e] += (double) hits;
        if (!expert_profile_path.empty() && !warming && !expert_prompt_active) {
            H.heat[e] += (double) hits;
            expert_profile_dirty = true;
        }
    }
    void begin_expert_prompt() {
        expert_prompt_read = expert_prompt_entries = 0;
        expert_prompt_active = !warming && !hy.empty() && (expert_topic || !expert_profile_path.empty());
        if (expert_prompt_active)
            for (Hy& H : hy) std::fill(H.prompt_hist.begin(), H.prompt_hist.end(), uint64_t(0));
    }
    void finish_expert_prompt(int64_t read, bool complete) {
        if (!expert_prompt_active) return;
        expert_prompt_active = false;
        if (!complete || read <= 0) return;
        expert_prompt_read = (unsigned long long) read;
        for (Hy& H : hy) {
            for (uint64_t hits : H.prompt_hist) expert_prompt_entries += hits;
            if (!expert_profile_path.empty()) {
                const double scale = 64.0 / (double) read;
                for (size_t e = 0; e < H.heat.size(); ++e) H.heat[e] += scale * (double) H.prompt_hist[e];
                expert_profile_dirty = true;
            }
            if (expert_topic) {
                strata::qwen35::topic_policy::SeedStats stats;
                if (!strata::qwen35::topic_policy::seed_prompt(H.score, H.prompt_hist, (uint64_t) read,
                                                             H.slot_of, {}, &stats))
                    throw std::runtime_error("invalid Expert topic statistics");
                expert_topic_new += stats.nonresident_seeded;
            }
        }
        if (expert_topic) {
            ++expert_topic_seeds;
            rebalance(hybrid_swaps_after_prompt);
        }
    }
    void save_expert_profile() noexcept {
        if (!expert_profile_dirty || expert_profile_path.empty() || hy.empty() || warming) return;
        try {
            std::vector<std::vector<double>> heat;
            EP::Order resident;
            for (const Hy& H : hy) { heat.push_back(H.heat); resident.emplace_back(H.exp_in_slot.begin(), H.exp_in_slot.end()); }
            EP::Profile profile;
            std::string error;
            const auto start = Clock::now();
            if (EP::rank(expert_identity, heat, resident, expert_prior.order, profile, error) &&
                EP::save(expert_profile_path, profile, error)) {
                expert_prior = std::move(profile);
                expert_profile_dirty = false;
                ++expert_profile_saves;
            } else std::fprintf(stderr, "tinystrata: Expert profile not saved: %s\n", error.c_str());
            expert_profile_save_ms += ms_since(start);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "tinystrata: Expert profile not saved: %s\n", e.what());
        }
    }
    void count_rows(int n) {
        const int Kp = (int) m->top_k;
        for (size_t li = 0; li < row_ids.size() && li < hy.size(); ++li)
            if (!row_ids[li].empty())
                for (int e = 0; e < n * Kp; ++e) count_expert(li, (size_t) row_ids[li][(size_t) e]);
    }
    void after_rows(int n) {   // a decode step / verify window kept n rows: count them, rebalance at the boundary
        if (!m->hybrid) return;
        count_rows(n);
        if (pos % kRebalanceEvery == 0 && !(expert_prompt_active && expert_topic)) {
            CK(cudaStreamSynchronize(st));
            rebalance(8);
        }
    }

    void init(const Model& model, int ctx_, int tmax_) {
        m = &model;
        clover_draft_penalty_gpu = m->clover && clover_draft_penalty_gpu;
        clover_gpu_exact_verify = m->clover && clover_gpu_exact_verify;
        verify_capacity = m->clover ? kVerify : 8;
        ctx = ctx_;
        if (kv_grow && !strata::qwen35::kv_grow::api().ok) {
            std::fprintf(stderr, "tinystrata: KV growth unavailable on this device/build; using whole KV allocation\n");
            kv_grow = false;
        }
#if defined(_WIN32) && (defined(STRATA_USE_HIP) || defined(__HIPCC__))
        if (kv_grow) {
            kv_page_pool = std::make_unique<strata::qwen35::kv_grow::PagePool>();
            std::fprintf(stderr, "tinystrata: Windows HIP VMM page pool enabled (%zu MiB backing quantum)\n",
                         strata::qwen35::kv_grow::api().gran >> 20);
        }
#endif
        tmax = std::max(tmax_, verify_capacity);
        const auto& g = m->g;
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
        if (m->clover && kv_format == 2 && g.head_dim == 256 && g.n_head == 8 * g.n_head_kv) {
            clover_query_tile = 4;
            if (const char* value = std::getenv("TINYSTRATA_CLOVER_QUERY_TILE")) {
                if (std::strcmp(value, "0") == 0) clover_query_tile = 0;
                else if (std::strcmp(value, "2") == 0) clover_query_tile = 2;
                else if (std::strcmp(value, "4") != 0)
                    throw std::invalid_argument("TINYSTRATA_CLOVER_QUERY_TILE must be 0, 2 or 4");
            }
            const char* gqa_value = std::getenv("TINYSTRATA_CLOVER_INT8_GQA_HEADS");
            clover_gqa_auto = !gqa_value || std::strcmp(gqa_value, "auto") == 0;
            clover_gqa_min_prefix = clover_gqa_auto ? 8192 : 4096;
            if (clover_gqa_auto) clover_gqa_heads = 4;
            else if (const char* value = gqa_value) {
                if (std::strcmp(value, "2") == 0) clover_gqa_heads = 2;
                else if (std::strcmp(value, "4") == 0) clover_gqa_heads = 4;
                else if (std::strcmp(value, "0") != 0)
                    throw std::invalid_argument("TINYSTRATA_CLOVER_INT8_GQA_HEADS must be auto, 0, 2 or 4");
            }
            if (clover_gqa_heads) {
                int ordinal = 0;
                cudaDeviceProp properties{};
                auto status = cudaGetDevice(&ordinal);
                if (status == cudaSuccess) status = cudaGetDeviceProperties(&properties, ordinal);
                // Largest variant is 4 heads x4 rows x3 FP32[256] arrays.
                // No opt-in enlarged LDS allocation or device-wide sync.
                if (status != cudaSuccess ||
                    (clover_gqa_auto && !strata::kernels::gfx_arch_is_gfx12(properties.gcnArchName)) ||
                    properties.maxThreadsPerBlock < 256 || properties.sharedMemPerBlock < 49152) {
                    clover_gqa_heads = 0;
                    if (status != cudaSuccess) (void) cudaGetLastError();
                    std::fprintf(stderr, "tinystrata: Clover GQA sharing unavailable; retaining old attention\n");
                }
            }
        }
#endif
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        fair_rebalance = true;
        if (const char* value = std::getenv("TINYSTRATA_Q36_FAIR_REBALANCE"))
            fair_rebalance = std::strcmp(value, "0") != 0;
#endif
        if (expert_topic) {
            const char* fairness = std::getenv("TINYSTRATA_Q36_FAIR_REBALANCE");
            fair_rebalance = !fairness || std::strcmp(fairness, "0") != 0;
        }
        const size_t T = (size_t) tmax, N = (size_t) g.n_embd, Kp = (size_t) m->top_k, FF = (size_t) g.n_ff;
        const size_t C = (size_t) g.ssm_conv_channels;
        CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        if (vision_enabled) {
            mrope = dalloc_t<int32_t>((size_t) ctx * 3);
            const auto identity = V::identity_positions(ctx);
            CK(cudaMemcpy(mrope, identity.data(), identity.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        }
        x = dalloc(T * N); h = dalloc(T * N); y = dalloc(T * N); hmain = dalloc(T * N); hlast = dalloc(N);
        qkv = dalloc(T * C); hc = dalloc(T * C); z = dalloc(T * g.ssm_value_dim);
        alpha = dalloc(T * g.ssm_v_heads); beta = dalloc(T * g.ssm_v_heads); gdn_y = dalloc(T * g.ssm_value_dim);
        qg = dalloc(T * 2 * g.n_head * g.head_dim); kx = dalloc(T * g.n_head_kv * g.head_dim);
        vx = dalloc(T * g.n_head_kv * g.head_dim); q = dalloc(T * g.n_head * g.head_dim);
        gate = dalloc(T * g.n_head * g.head_dim); att = dalloc(T * g.n_head * g.head_dim);
        logits_r = dalloc(T * (g.n_expert + 1));
        eparts = dalloc(T * Kp * N); moe_out = dalloc(T * N);
        sg = dalloc(T * g.n_ff_shexp); su = dalloc(T * g.n_ff_shexp); shh = dalloc(T * g.n_ff_shexp); sy = dalloc(T * N);
        sgate = dalloc(T); ewts = dalloc(T * Kp); logits = dalloc((size_t) verify_capacity * g.n_vocab);
        if (m->clover) {
            if (const char* value = std::getenv("TINYSTRATA_CLOVER_WMMA_PREVIEW"))
                clover_wmma_preview = std::strcmp(value, "0") != 0;
            clover_counts = dalloc_t<int64_t>((size_t) g.n_vocab);
            clover_route_mass = dalloc_t<float>((size_t) 32 * g.n_expert);
            clover_predictions = dalloc_t<int32_t>(kVerify);
            clover_confidences = dalloc(kVerify);
            clover_entropies = dalloc(kVerify);
            clover_bad = dalloc_t<int>(1);
            CK(cudaEventCreate(&clover_select_begin));
            CK(cudaEventCreate(&clover_select_end));
        }
        const int max_in = (int) std::max<int64_t>({2 * g.n_embd, g.ssm_value_dim, g.n_head * g.head_dim, g.n_ff_shexp});
        CK(cudaMalloc(&q8, K::native_q8_1_bytes(max_in, 1) * T));
        CK(cudaMalloc(&xq, K::native_q8_1_bytes((int) N, 1) * T));
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        mmvq_il_scratch_bytes = K::native_q8_1_il_bytes(max_in, 4);
        if (const char* value = std::getenv("TINYSTRATA_Q36_MMVQ_IL")) {
            mmvq_il_override = std::strcmp(value, "1") == 0 ? 1 : 0;
            mmvq_il_enabled = mmvq_il_override == 1;
        }
        if (mmvq_il_enabled) {
            // Allocate before any graph capture. Each projection rewrites this scratch from its own current input.
            void* scratch = nullptr;
            CK(cudaMalloc(&scratch, mmvq_il_scratch_bytes));
            mmvq_il_scratch.reset(scratch);
            std::fprintf(stderr, "tinystrata: opt-in interleaved dense MMVQ enabled (up to 4 rows)\n");
        }
#endif
        x16 = dalloc_t<__half>(T * (size_t) max_in);
        if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS || cublasSetStream(blas, st) != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "tinystrata: cuBLAS handle failed\n");
            std::exit(1);
        }
        int8_prompt = kv_format == 2 && g.head_dim == 256 && g.n_head == 8 * g.n_head_kv &&
                       strata::qwen35::int8_attention::available();
        fp8_prompt = kv_format == 3 && g.head_dim == 256 && g.n_head == 8 * g.n_head_kv &&
                     strata::qwen35::fp8_attention::available();
        if (kv_format == 3 && !fp8_prompt) {
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
            std::fprintf(stderr, "tinystrata: fp8-mma requires a compiled RDNA4 FP8 WMMA kernel/device, HD256 and GQA8; use int8\n");
#else
            std::fprintf(stderr, "tinystrata: fp8-mma requires a CUDA sm_89+ build/device, HD256 and GQA8; use int8 on Ampere\n");
#endif
            std::exit(2);
        }
        if (fp8_prompt) std::fprintf(stderr, "tinystrata: experimental native FP8 prompt attention (Q/P residual, FP32 outer accumulation); decode uses native FP8 split-K\n");
        if (kv_format == 2)
            std::fprintf(stderr, "tinystrata: INT8 prompt attention: %s\n",
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
                         int8_prompt ? "INT8 dense WMMA kernel" : "FP16 staging fallback");
#else
                         int8_prompt ? "INT8 dense tiled kernel" : "FP16 staging fallback");
#endif
        sk_part = dalloc((size_t) kSplitK * T * (g.n_expert + 1));
        // On WDDM Turing, a fixed 384 MiB score workspace can exhaust
        // dedicated VRAM before the initial KV pages are mapped.
#if defined(_WIN32) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        const bool defer_att_scores = gpu_cc == 75 && !m->clover && kv_grow && !tiled_prompt();
#else
        const bool defer_att_scores = false;
#endif
        if (tiled_prompt()) {
            kAttScoreFloats = 0; // tiled attention reads byte KV directly; no full-context FP16 copies or score matrix
        } else {
            if (!defer_att_scores) allocate_att_scores(kAttScoreFloats);
            k16 = dalloc_t<__half>((size_t) g.n_head_kv * ctx * g.head_dim);
            v16 = dalloc_t<__half>((size_t) g.n_head_kv * ctx * g.head_dim);
            q16 = dalloc_t<__half>(T * g.n_head * g.head_dim);
        }
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        if (const char* setting = std::getenv("STRATA_Q36_NATIVE_STREAM")) {
            native_stream = std::strcmp(setting, "1") == 0;
        } else {
            native_stream_auto = true;
        }
        stage_loan_requested = native_stream_auto;
        if (const char* setting = std::getenv("TINYSTRATA_Q36_STAGE_LOAN"))
            stage_loan_requested = std::strcmp(setting, "1") == 0;
        resident_prefill_auto = (gpu_cc == 89 || gpu_cc == 120) && native_stream_auto &&
            !std::getenv("TINYSTRATA_Q36_STAGE_LOAN") && !std::getenv("TINYSTRATA_Q36_STAGE_BUFFERS") &&
            has_q36_resident_layout(*m);
#endif
        if (const char* setting = std::getenv("TINYSTRATA_Q36_STAGE_BUFFERS")) {
            if (std::strcmp(setting, "0") == 0) stage_buffers_requested = 0;
            else if (std::strcmp(setting, "1") == 0) stage_buffers_requested = 1;
            else if (std::strcmp(setting, "2") == 0) stage_buffers_requested = 2;
            else stage_buffers_requested = 2; // unrecognized explicit values keep the conservative pair
        }
        stage_buffers = stage_buffers_preferred = stage_buffers_requested == 1 ? 1 : 2;
        // Native streaming changes Expert residency, not the quantizer/product kernels.
        use_mmq = !native_stream && MMQ::built() && std::getenv("STRATA_Q36_NO_MMQ") == nullptr;
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        const char* main_mmq_setting = std::getenv("TINYSTRATA_Q36_MAIN_MMQ");
        const bool main_mmq_auto = !main_mmq_setting || std::strcmp(main_mmq_setting, "auto") == 0;
        stable_tiel_mmq = use_mmq && main_mmq_auto && P::cuda_ada_or_newer(gpu_cc) && has_tiel_mmq_layout(*m);
        main_only_mmq = main_mmq_setting && std::strcmp(main_mmq_setting, "1") == 0;
        if (main_only_mmq && !m->clover) {
            mmq_min_t = 128;
            if (const char* value = std::getenv("TINYSTRATA_Q36_MMQ_MIN_T")) {
                if (std::strcmp(value, "64") == 0) mmq_min_t = 64;
                else if (std::strcmp(value, "128") != 0)
                    throw std::invalid_argument("TINYSTRATA_Q36_MMQ_MIN_T must be 64 or 128");
            }
        }
#endif
        auto mmq_ok = [&](const Layer& L, bool stable_iq3_down) {
            // Atomic scatter let rows change MMQ tile positions across
            // runs. Allow IQ3_XXS down only with Tiel's stable prompt sort.
            if (L.L.d_type == kIq3Xxs && !stable_iq3_down) return false;
            return MMQ::supported(L.L.gu_type) && MMQ::supported(L.L.d_type) && MMQ::fits(L.L.gu_type, 2 * g.n_ff) &&
                   MMQ::fits(L.L.d_type, g.n_embd);
        };
        for (const Layer& L : m->layers) use_mmq = use_mmq && mmq_ok(L, stable_tiel_mmq);
        const bool main_mmq_supported = use_mmq;
        if (m->has_mtp) {
            mtp_mmq = !stable_tiel_mmq && use_mmq && mmq_ok(m->mtp, false);
            if (!main_only_mmq) use_mmq = mtp_mmq;
        }
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        // For Tiel, postpone allocation until all main Experts are placed,
        // even when the caller has disabled MTP.
        if (stable_tiel_mmq) use_mmq = false;
        // Legacy all-layer MMQ and explicit overrides keep their allocation
        // order. A new automatic mixed route waits until actual placement is
        // known, so its workspace cannot reduce the hybrid Expert cache.
        auto_main_mmq_pending = main_mmq_auto && !m->clover && main_mmq_supported && !use_mmq;
        auto_main_mmq_mtp = mtp_mmq;
        if (auto_main_mmq_pending) {
            mmq_min_t = 128;
            if (const char* value = std::getenv("TINYSTRATA_Q36_MMQ_MIN_T")) {
                if (std::strcmp(value, "64") == 0) mmq_min_t = 64;
                else if (std::strcmp(value, "128") != 0)
                    throw std::invalid_argument("TINYSTRATA_Q36_MMQ_MIN_T must be 64 or 128");
            }
        }
#else
        (void) main_mmq_supported;
#endif
        if (main_only_mmq)
            std::fprintf(stderr, "tinystrata: experimental per-layer MMQ: main %s (minimum %d rows); MTP %s (unsupported MTP formats retain native kernels)\n",
                         use_mmq ? "MMQ" : "native", mmq_min_t, mtp_mmq ? "MMQ" : "native");
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
        if (use_mmq && m->clover && !m->layers.empty() &&
            std::all_of(m->layers.begin(), m->layers.end(), [](const Layer& L) {
                return L.L.gu_type == 18 && L.L.d_type == 21;
            })) {
            int device = 0;
            cudaDeviceProp properties{};
            CK(cudaGetDevice(&device));
            CK(cudaGetDeviceProperties(&properties, device));
            if (K::gfx_arch_is_gfx12(properties.gcnArchName)) {
                size_t free = 0, total = 0, experts = 0;
                CK(resident_mem_info(&free, &total));
                for (const Layer& L : m->layers) experts += L.stride * (size_t) g.n_expert + kMmqTail;
                const size_t budget = free > vram_reserve ? free - vram_reserve : 0;
                // Dense weights and base buffers are already allocated; later
                // KV/work buffers can only reduce this upper bound. If even
                // the Experts alone cannot fit, retain the measured CPU/GPU
                // route and lend MMQ's permanent scratch/staging to the cache.
                // Larger-memory devices keep the existing MMQ prompt route.
                if (experts > budget) {
                    use_mmq = false;
                    std::fprintf(stderr, "tinystrata: automatic HIP Clover IQ3 prompt policy: native grouped kernels "
                                         "(all Experts %zu MiB exceed %zu MiB free less %zu MiB reserve); "
                                         "no permanent MMQ scratch/staging\n",
                                 experts >> 20, free >> 20, vram_reserve >> 20);
                }
            }
        }
#endif
        if (use_mmq) {
            const int64_t ne = (int64_t) T * Kp;
            MMQ::IdsLayout id_layout;
            if (!MMQ::ids_layout((uint64_t) ne, (uint64_t) T, id_layout))
                throw std::overflow_error("MMQ row-map storage exceeds the supported size");
            mctx = std::make_unique<MMQ::Context>();
            rcnt = dalloc_t<int32_t>((size_t) g.n_expert);
            rcur = dalloc_t<int32_t>((size_t) g.n_expert);
            rbounds = dalloc_t<int32_t>((size_t) g.n_expert + 1);
            rmax = dalloc_t<int32_t>(1);
            ident = dalloc_t<int32_t>(id_layout.storage_rows);
            rinv = dalloc_t<int32_t>((size_t) ne);
            CK(cudaDeviceSynchronize());   // ident's cudaMemset (legacy stream) before the iota on the non-blocking stream
            MMQ::iota(ident, (int64_t) id_layout.storage_rows, st);
            CK(cudaMalloc(&mq_x, MMQ::q8_bytes(ne, g.n_embd)));
            CK(cudaMalloc(&mq_hq, MMQ::q8_bytes(ne, g.n_ff)));
            mq_gu = dalloc((size_t) ne * 2 * FF);
            mq_h = dalloc((size_t) ne * FF);
        }
        std::fprintf(stderr, "tinystrata: prompt experts on %s\n", use_mmq ? "MMQ (int8)" : "the native grouped kernels");
        {
            std::string gerr;
            int64_t big = 0;
            auto take = [&](const Layer& L) {
                for (const Mat* w : {&L.qkv, &L.zg, &L.ssm_out, &L.wq, &L.wk, &L.wv, &L.wo, &L.sh_gate, &L.sh_up, &L.sh_down})
                    big = std::max<int64_t>(big, (int64_t) w->n_in * w->n_out);
            };
            for (const Layer& L : m->layers) take(L);
            if (m->has_mtp) {
                take(m->mtp);
                big = std::max<int64_t>(big, (int64_t) m->eh_proj.n_in * m->eh_proj.n_out);
            }
            if (!gemm.init(st, big, gerr)) {
                std::fprintf(stderr, "tinystrata: prompt GEMM: %s\n", gerr.c_str());
                std::exit(1);
            }
        }
        CK(cudaMalloc(&escr, K::native_expert_scratch_bytes((int64_t) (T * Kp), (int64_t) FF)));
        ids = dalloc_t<int32_t>(T * Kp);
        grp_ptr = dalloc_t<unsigned long long>(std::min<size_t>(T * Kp, (size_t) g.n_expert) + 1);
        grp_start = dalloc_t<int32_t>(std::min<size_t>(T * Kp, (size_t) g.n_expert) + 1);
        n_groups = dalloc_t<int32_t>(1);
        ent_dst = dalloc_t<int32_t>(T * Kp);
        ent_tok = dalloc_t<int32_t>(T * Kp);
        tok = dalloc_t<int32_t>(T);
        pos0 = dalloc_t<int32_t>(1);
        pick = dalloc_t<int32_t>(verify_capacity);
        amv = dalloc((size_t) kArgBlocks * verify_capacity);
        ami = dalloc_t<int32_t>((size_t) kArgBlocks * verify_capacity);
        CK(cudaHostAlloc((void**) &hpin, 64 * sizeof(int32_t), cudaHostAllocDefault));
        n_chunk = (ctx + kChunkCells - 1) / kChunkCells;
        // Turing Qwen/Tiel enter split-K only for batches up to kGemmT.
        int partial_queries = tiled_prompt() || (gpu_cc == 75 && !m->clover) ? kGemmT : 64;
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
        // Larger prompt batches use GEMM (or tiled attention), not these
        // split-K partials. The split-K loops reuse the buffers across slices.
        // Keep the old allocation available for paired measurements.
        const char* legacy_partials = std::getenv("TINYSTRATA_Q36_LEGACY_ATTN_SCRATCH");
        partial_queries = legacy_partials && std::strcmp(legacy_partials, "1") == 0 ? 64 : 8;
#endif
        att_rows = (int) (g.n_head * std::min<int64_t>((int64_t) T, partial_queries));
        pacc = dalloc((size_t) att_rows * n_chunk * g.head_dim);
        pm = dalloc((size_t) att_rows * n_chunk);
        pl = dalloc((size_t) att_rows * n_chunk);
#if defined(STRATA_Q36_INT8_FDEC)
        if (const char* setting = std::getenv("TINYSTRATA_Q36_INT8_FDEC");
            !m->clover && kv_format == 2 && (!setting || std::strcmp(setting, "1") == 0)) {
            namespace F = strata::qwen35::int8_fdec;
            const size_t fdec_part = F::part_floats(ctx, (int) g.n_head_kv);
            const size_t fdec_meta = F::meta_floats(ctx, (int) g.n_head_kv);
            int8_fdec_enabled = !m->clover && kv_format == 2 && g.head_dim == 256 &&
                g.n_head == 8 * g.n_head_kv && ctx >= 4096 &&
                fdec_part && fdec_meta && fdec_part <= (size_t) att_rows * n_chunk * g.head_dim &&
                fdec_meta <= (size_t) att_rows * n_chunk && F::available();
            std::fprintf(stderr, "tinystrata: compensated INT8 FDEC %s (main Qwen rows1..4; existing partial scratch; TINYSTRATA_Q36_INT8_FDEC=0 disables)\n",
                         int8_fdec_enabled ? "enabled" : "unavailable");
        }
#endif
        auto alloc_kv = [&]() {
            A::KvCache cache;
            const size_t slots = (size_t) g.n_head_kv * ctx;
            const auto plane = [&](size_t bytes_per_row) -> void* {
                const size_t bytes = slots * bytes_per_row;
                kv_logical_bytes += bytes;
                if (!kv_grow) {
                    uint8_t* p = nullptr;
                    CK(cudaMalloc(&p, bytes));
                    CK(cudaMemset(p, 0, bytes));
                    return p;
                }
                KvPlane p;
                p.row_bytes = bytes_per_row;
                p.range = std::make_unique<strata::qwen35::kv_grow::Range>(kv_page_pool.get());
                if (!p.range->reserve(bytes)) {
                    std::fprintf(stderr, "tinystrata: cannot reserve stable KV virtual addresses\n");
                    std::exit(1);
                }
                void* base = p.range->base();
                kv_planes.push_back(std::move(p));
                return base;
            };
            if (kv_format == 2 || kv_format == 3) {
                cache.key = plane(g.head_dim);
                cache.value = plane(g.head_dim);
                cache.key_scale16 = (uint16_t*) plane(g.head_dim / 64 * sizeof(uint16_t));
                cache.value_scale16 = (uint16_t*) plane(g.head_dim / 64 * sizeof(uint16_t));
            } else if (kv_format == 1) {
                cache.key = plane(g.head_dim);
                cache.value = plane(g.head_dim);
                cache.key_scale = (float*) plane(sizeof(float));
                cache.value_scale = (float*) plane(sizeof(float));
            } else {
                cache.key = plane(g.head_dim * sizeof(float));
                cache.value = plane(g.head_dim * sizeof(float));
            }
            return cache;
        };
        for (const Layer& L : m->layers) {
            if (L.attn) {
                conv.push_back(nullptr);
                S.push_back(nullptr);
                kv.push_back(alloc_kv());
                for (auto* v : {&v_qkv, &v_hc, &v_alpha, &v_beta}) v->push_back(nullptr);
            } else {
                conv.push_back(dalloc(C * (g.ssm_d_conv - 1)));
                S.push_back(dalloc((size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size));
                kv.push_back({});
                v_qkv.push_back(dalloc((size_t) verify_capacity * C));
                v_hc.push_back(dalloc((size_t) verify_capacity * C));
                v_alpha.push_back(dalloc((size_t) verify_capacity * g.ssm_v_heads));
                v_beta.push_back(dalloc((size_t) verify_capacity * g.ssm_v_heads));
            }
        }
        if (m->has_mtp) {   // the MTP block's own K / V (an attention layer at index n_layers)
            conv.push_back(nullptr);
            S.push_back(nullptr);
            kv.push_back(alloc_kv());
            mtp_cat = dalloc(T * 2 * N);
            hmtp = dalloc(T * N);
            logits_m = dalloc((size_t) g.n_vocab);
            tok_m = dalloc_t<int32_t>(T);
            pos0_m = dalloc_t<int32_t>(1);
            pick_m = dalloc_t<int32_t>(1);
        }
        if (kv_grow) ensure_kv(std::min(ctx, 16384));
        else kv_committed_rows = ctx;
        if (defer_att_scores) {
            namespace CP = strata::qwen35::chunk_policy;
            strata::qwen35::hybrid_buffer_policy::Layout cpu_results;
            if (!strata::qwen35::hybrid_buffer_policy::layout(tmax, m->top_k, g.n_embd, cpu_results))
                throw std::overflow_error("hybrid CPU result buffer size overflow");
            size_t free = 0, total = 0;
            CK(resident_mem_info(&free, &total));
            // Leave room for hybrid CPU results and small lazy CUDA allocations.
            const auto headroom = std::max<CP::Bytes>(64 * CP::MiB, cpu_results.total_bytes);
            const auto floats = CP::fallback_score_floats(free, headroom, g.n_head, ctx, kAttScoreFloats);
            if (!floats) {
                std::fprintf(stderr, "tinystrata: %zu MiB of VRAM left after initial KV; FP16 prompt attention "
                                     "cannot fit at context %d (try a shorter --max-context or CPU vision)\n",
                             free >> 20, ctx);
                std::exit(1);
            }
            allocate_att_scores(static_cast<size_t>(floats));
            std::fprintf(stderr, "tinystrata: Turing FP16 prompt score workspace %zu MiB (%zu MiB free before allocation)\n",
                         (kAttScoreFloats * 6) >> 20, free >> 20);
        }
        CK(cudaDeviceSynchronize());   // every legacy-stream cudaMemset of the buffers above is done
        const auto memory = available_vram();
        std::fprintf(stderr, "tinystrata: context %d cells, prompt chunk %d%s, %.2f GiB of VRAM free\n", ctx, tmax,
                     m->has_mtp ? ", MTP block loaded" : "", (double) memory.free / (1 << 30));
        std::fprintf(stderr, "tinystrata: KV storage %s\n",
                     kv_format == 3 ? "FP8 E4M3 (per-64 FP16 scale, native MMA)" : kv_format == 2 ? "INT8 (FP16 scale per 64 values)" : kv_format == 1 ? "FP8 E4M3 (per-token, per-head K/V scales)" : "FP32");
        std::fprintf(stderr, "tinystrata: KV growth %s: %lld/%d rows, %.2f/%.2f GiB physically committed/logical\n",
                     kv_grow ? "enabled" : "disabled", (long long) kv_committed_rows, ctx,
                     kv_mapped_bytes() / 1073741824.0, kv_logical_bytes / 1073741824.0);
    }

    /// The recurrent state and the cache to a fresh sequence.
    void reset() {
        xq_ready = xq_post = grouped_by_route = false;
        const auto& g = m->g;
        for (size_t l = 0; l < conv.size(); ++l) {
            if (conv[l]) CK(cudaMemsetAsync(conv[l], 0, (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1) * 4, st));
            if (S[l]) CK(cudaMemsetAsync(S[l], 0, (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4, st));
        }
        CK(cudaMemsetAsync(hlast, 0, (size_t) g.n_embd * 4, st));
        CK(cudaStreamSynchronize(st));
        pos = 0;
        mtp_pending.clear();
        mtp_sampled_pending = false;
    }

    // A turn checkpoint keeps only the recurrent state in host RAM. Attention
    // rows before it remain at their original VRAM addresses. As in Strata's
    // conversation cache, it is valid only while that token prefix is intact.
    struct TurnState {
        std::vector<uint8_t> bytes;
        int64_t pos = 0;
        // Capture overwrites the entire payload. Keep its size as well as its
        // capacity so invalidating a turn does not zero-fill it on the next save.
        void invalidate() { pos = 0; }
    };
    void save_turn(TurnState& saved) {
        const auto& g = m->g;
        const size_t cb = (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1) * sizeof(float);
        const size_t sb = (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * sizeof(float);
        size_t bytes = (size_t) g.n_embd * sizeof(float);
        for (size_t l = 0; l < conv.size(); ++l) bytes += (conv[l] ? cb : 0) + (S[l] ? sb : 0);
        saved.bytes.resize(bytes);
        size_t at = 0;
        const auto copy = [&](const float* src, size_t n) {
            CK(cudaMemcpyAsync(saved.bytes.data() + at, src, n, cudaMemcpyDeviceToHost, st));
            at += n;
        };
        for (size_t l = 0; l < conv.size(); ++l) {
            if (conv[l]) copy(conv[l], cb);
            if (S[l]) copy(S[l], sb);
        }
        copy(hlast, (size_t) g.n_embd * sizeof(float));
        CK(cudaStreamSynchronize(st));
        saved.pos = pos;
    }
    void load_turn(const TurnState& saved) {
        const auto& g = m->g;
        const size_t cb = (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1) * sizeof(float);
        const size_t sb = (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * sizeof(float);
        size_t at = 0;
        const auto copy = [&](float* dst, size_t n) {
            CK(cudaMemcpyAsync(dst, saved.bytes.data() + at, n, cudaMemcpyHostToDevice, st));
            at += n;
        };
        for (size_t l = 0; l < conv.size(); ++l) {
            if (conv[l]) copy(conv[l], cb);
            if (S[l]) copy(S[l], sb);
        }
        copy(hlast, (size_t) g.n_embd * sizeof(float));
        CK(cudaStreamSynchronize(st));
        pos = saved.pos;
        xq_ready = xq_post = grouped_by_route = false;
        mtp_pending.clear();
        mtp_sampled_pending = false;
    }

    void set_images(V::Input input) {
        CK(cudaStreamSynchronize(st));
        image_input = std::move(input);
        CK(cudaMemcpy(mrope, image_input.positions.data(), image_input.positions.size() * sizeof(int32_t),
                      cudaMemcpyHostToDevice));
        image_positions = true;
    }
    void clear_images() {
        if (!image_positions) return;
        CK(cudaStreamSynchronize(st));
        const auto identity = V::identity_positions(ctx);
        CK(cudaMemcpy(mrope, identity.data(), identity.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        image_input = {};
        image_positions = false;
    }
    // Replace only image-pad embeddings. This is used for both the main model
    // and MTP prompt pass, before their embedding norms/projection. Generated
    // tokens always lie after these spans, so graph launches need no copies.
    void image_rows(float* destination, int T, int64_t p0) {
        const size_t width = (size_t) m->g.n_embd;
        for (const V::Image& image : image_input.images) {
            const int64_t begin = std::max<int64_t>(p0, (int64_t) image.cell);
            const int64_t end = std::min<int64_t>(p0 + T, (int64_t) image.cell + image.rows);
            if (begin >= end) continue;
            const float* source = image_input.embeddings.data() + image.offset + (size_t) (begin - image.cell) * width;
            CK(cudaMemcpyAsync(destination + (size_t) (begin - p0) * width, source,
                               (size_t) (end - begin) * width * sizeof(float), cudaMemcpyHostToDevice, st));
        }
    }

    /// y [T][n_out] = W x [T][n_in] on the native MMVQ, 8 columns per launch.
    void mm(const Mat& w, const float* xin, float* out, int T) {
        prep(xin, w.n_in, T, q8);
        apply(w, q8, out, T);
    }
    /// y [T][n_out] = W [n_out][n_in] (f32) x [T][n_in]: a decode batch on the warp-per-row kernel, a prompt chunk on
    /// cuBLAS's FP32 GEMM (the router and the GDN alpha / beta stay in FP32, as llama.cpp keeps them).
    void f32mm(const float* W, const float* xin, float* out, int n_in, int n_out, int T) {
        if (decode_rows(T)) {
            k_gemv_f32<<<dim3(rows8(n_out), T), kThreads, 0, st>>>(W, xin, out, n_in, n_out);
            return;
        }
        static const bool blas_f32 = std::getenv("STRATA_Q36_BLAS_F32") != nullptr;   // the hipBLAS / cuBLAS SGEMM (A/B)
        if (!blas_f32 && n_in % 4 == 0) {
            // K split so that about 128 blocks run (the partials summed in a fixed order: deterministic); TM = 4 rows per
            // thread for the 256-wide router, 1 for the narrow ones (alpha / beta 32, the gate 1)
            const int tm = n_out > 64 ? 4 : 1;
            const int gx = (n_out + 63) / 64, gy = (T + 16 * tm - 1) / (16 * tm);
            const int want = std::max(1, std::min(kSplitK, 128 / std::max(1, gx * gy)));
            const int kz = (n_in / want + 15) / 16 * 16;
            const int splits = (n_in + kz - 1) / kz;
            float* dst = splits > 1 ? sk_part : out;
            if (tm == 4) k_sgemm_nt<4><<<dim3(gx, gy, splits), 256, 0, st>>>(W, xin, dst, n_in, n_out, T, n_out, kz);
            else k_sgemm_nt<1><<<dim3(gx, gy, splits), 256, 0, st>>>(W, xin, dst, n_in, n_out, T, n_out, kz);
            if (splits > 1)
                k_sum_splits<<<grid1((int64_t) T * n_out), kThreads, 0, st>>>(sk_part, out, (int64_t) T * n_out, splits);
            return;
        }
        const float one = 1.0f, zero = 0.0f;
        if (cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, n_out, T, n_in, &one, W, n_in, xin, n_in, &zero, out, n_out) !=
            CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "tinystrata: cublasSgemm failed\n");
            std::exit(1);
        }
    }

    /// A batch above kGemmT tokens (a prompt chunk) runs its projections as GEMMs (prefill::Gemm::native: the GGUF
    /// blocks dequantized to FP16, the activations FP16); a decode batch on the native MMVQ (q8_1 activations).
    static constexpr int kGemmT = 8;
    bool decode_rows(int T) const {
        return T <= kGemmT || (m->clover && rows_deferred && !clover_preview);
    }
    void prep(const float* xin, int n, int T, void* q) {
        if (!decode_rows(T)) k_to_f16<<<grid1((int64_t) n * T), kThreads, 0, st>>>(xin, x16, (int64_t) n * T);
        else quant(xin, n, T, q);
    }
    void apply(const Mat& w, const void* q, float* out, int T) {
        if (!decode_rows(T)) gemm.native((const uint16_t*) x16, w.type, w.d, out, T, w.n_out, w.n_in);
        else mmq(w, q, out, T);
    }
    /// x [T][n] -> its q8_1 image (T contiguous columns: one vector of T * n), for every matrix that reads x.
    void quant(const float* xin, int n, int T, void* q) { K::native_quantize_q8_1(xin, q, n * T, 1, st); }
    // ---- decode kernels of this engine (q36_kernels.cuh), each the old kernel's bits (STRATA_Q36_VERIFY=1 compares)
    bool q8_pair_enabled = [] {
        // HIP requires an explicit choice: paired-grid performance varies with
        // the device and number of verification rows. CUDA defaults are set below.
        const char* value = std::getenv("TINYSTRATA_Q36_Q8_PAIR");
        return value && std::strcmp(value, "1") == 0;
    }();
    long long q8_pair_dispatches = 0;
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    q36g::Plan gdn_chain_plan;
#endif
    bool gdn_chain_enabled = false;
    long long gdn_chain_dispatches = 0;
    bool fast_k = std::getenv("STRATA_Q36_OLD_KERNELS") == nullptr;
    bool verify_k = std::getenv("STRATA_Q36_VERIFY") != nullptr;
    float* vbuf = nullptr;                       // verify scratch
    long long v_calls = 0, v_bad = 0;
    std::map<std::string, long long> v_by;   // mismatches per check
    void verify_cmp(const char* what, const float* a, const float* b, size_t n, const std::string& tag = "") {
        CK(cudaStreamSynchronize(st));
        std::vector<float> ha(n), hb(n);
        CK(cudaMemcpy(ha.data(), a, n * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hb.data(), b, n * 4, cudaMemcpyDeviceToHost));
        ++v_calls;
        if (std::memcmp(ha.data(), hb.data(), n * 4) != 0) {
            ++v_bad;
            size_t i = 0;
            while (i < n && std::memcmp(&ha[i], &hb[i], 4) == 0) ++i;
            if (++v_by[what] <= 3)
                std::fprintf(stderr, "tinystrata VERIFY MISMATCH %s%s: first at %zu of %zu: new %g old %g (bits %08x %08x)\n", what,
                             tag.c_str(), i, n, (double) ha[i], (double) hb[i], *(unsigned*) &ha[i], *(unsigned*) &hb[i]);
        }
    }
    bool can_q8_pair(const Mat& a, const Mat& b, int T) const {
        if (!fast_k || a.type != 8 || b.type != 8 || T < 1 || T > 8 ||
            a.n_in != b.n_in || a.n_in <= 0 || a.n_in > 2048 || a.n_in % 32 || a.n_out <= 0 || b.n_out <= 0)
            return false;
        if (K::native_q8_0_packed_enabled() &&
            (K::native_q8_0_packed_eligible(a.n_in, a.n_out) || K::native_q8_0_packed_eligible(b.n_in, b.n_out)))
            return false;
        return true;
    }
    int q8_pair_eligible_layers() const {
        int eligible = 0;
        for (const Layer& layer : m->layers)
            eligible += !layer.attn && can_q8_pair(layer.qkv, layer.zg, 1);
        return eligible;
    }
    bool q8_pair(const Mat& a, const Mat& b, const void* input, float* ya, float* yb, int T) {
        if (!q8_pair_enabled || !can_q8_pair(a, b, T)) return false;
        const int nb = a.n_in / 32;
#define Q36_PAIR(NCV) \
    case NCV: \
        if (nb <= 32) q36k::launch_q8_rows_pair<NCV, 1>(a.d, b.d, input, ya, yb, nb, a.n_out, b.n_out, st); \
        else q36k::launch_q8_rows_pair<NCV, 2>(a.d, b.d, input, ya, yb, nb, a.n_out, b.n_out, st); \
        break;
        switch (T) { Q36_PAIR(1) Q36_PAIR(2) Q36_PAIR(3) Q36_PAIR(4) Q36_PAIR(5) Q36_PAIR(6) Q36_PAIR(7) Q36_PAIR(8) }
#undef Q36_PAIR
        ++q8_pair_dispatches;
        if (verify_k) {
            if (!vbuf) CK(cudaMalloc((void**) &vbuf, size_t(8) * std::max<int64_t>(16384, std::max(m->g.n_vocab, m->g.n_ff_shexp)) * sizeof(float)));
            mmq_ref(a, input, vbuf, T);
            verify_cmp("q8_pair first", ya, vbuf, size_t(T) * a.n_out);
            mmq_ref(b, input, vbuf, T);
            verify_cmp("q8_pair second", yb, vbuf, size_t(T) * b.n_out);
        }
        return true;
    }
    bool gdn_chain_format(const Layer& L, int T) const {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
        (void) L; (void) T;
        return false;
#else
        const auto& g = m->g;
        if (!fast_k || verify_k || L.attn || clover_preview || T < 1 || T > 4 ||
            g.n_embd != 2048 || g.ssm_k_heads != 16 || g.ssm_v_heads != 32 ||
            g.ssm_state_size != 128 || g.ssm_d_conv != 4 || g.ssm_conv_channels != 8192 ||
            g.ssm_value_dim != 4096 || (L.qkv.type != 8 && L.qkv.type != 14) ||
            L.zg.type != L.qkv.type || L.ssm_out.type != L.qkv.type ||
            L.qkv.n_in != 2048 || L.qkv.n_out != 8192 || L.zg.n_in != 2048 || L.zg.n_out != 4096 ||
            L.ssm_out.n_in != 4096 || L.ssm_out.n_out != 2048)
            return false;
        if (L.qkv.type == 8 && K::native_q8_0_packed_enabled() &&
            (K::native_q8_0_packed_eligible(L.qkv.n_in, L.qkv.n_out) ||
             K::native_q8_0_packed_eligible(L.zg.n_in, L.zg.n_out) ||
             K::native_q8_0_packed_eligible(L.ssm_out.n_in, L.ssm_out.n_out)))
            return false;
        return true;
#endif
    }
    int gdn_chain_eligible_layers() const {
        int n = 0;
        for (const Layer& L : m->layers) n += gdn_chain_format(L, 1);
        return n;
    }
    void configure_gdn_chain() {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
        const char* value = std::getenv("TINYSTRATA_Q36_GDN_CHAIN");
        const bool automatic = value == nullptr;
        if (!(automatic ? m->clover : std::strcmp(value, "1") == 0) || !P::cuda_ada_or_newer(gpu_cc)) return;
        int max_blocks = 0;
        if (const char* v = std::getenv("TINYSTRATA_Q36_GDN_BLOCKS")) max_blocks = std::atoi(v);
        q36g::Args shape;
        bool found = false;
        for (const Layer& L : m->layers)
            if (gdn_chain_format(L, 1) && (!automatic || L.qkv.type == 8)) {
                shape.type = L.qkv.type; found = true; break;
            }
        if (!found) return;
        const auto status = q36g::prepare(gdn_chain_plan, shape, max_blocks);
        if (status == cudaErrorNotSupported || status == cudaErrorMemoryAllocation) { (void) cudaGetLastError(); return; }
        CK(status);
        gdn_chain_enabled = true;
#endif
    }
    bool gdn_chain(const Layer& L, size_t li, int T, bool verify,
                   float* qkv_b, float* hc_b, float* al_b, float* be_b) {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
        (void) L; (void) li; (void) T; (void) verify;
        (void) qkv_b; (void) hc_b; (void) al_b; (void) be_b;
        return false;
#else
        if (!gdn_chain_enabled || !gdn_chain_format(L, T)) return false;
        q36g::Args a;
        a.type = L.qkv.type; a.T = T; a.write_state = !verify;
        a.wqkv = L.qkv.d; a.wz = L.zg.d; a.wo = L.ssm_out.d;
        a.input = h; a.input_q = (const q36k::QB*) xq;
        a.wa = L.alpha; a.wb = L.beta; a.dt = L.dt; a.ssm_a = L.ssm_a;
        a.conv_w = L.conv; a.norm = L.ssm_norm;
        a.hist = conv[li]; a.state = S[li];
        a.qkv = qkv_b; a.z = z; a.alpha = al_b; a.beta = be_b; a.hc = hc_b;
        a.gdn_y = gdn_y; a.out_q = (q36k::QB*) q8; a.out = y; a.eps = m->eps;
        if (!q36g::supported(gdn_chain_plan, a)) return false;
        CK(q36g::launch(gdn_chain_plan, a, st));
        ++gdn_chain_dispatches;
        return true;
#endif
    }
    /// A Q8_0 matrix that is not on the packed decode kernel (the shared expert, attention k / v: fewer than 2048
    /// rows) for T <= 8 columns: one warp per row (q36k::k_q8_rows) in place of the 4-warp block of
    /// native_small_mmvq_kernel; the same bits.
    bool q8_small(const Mat& w, const void* q, float* out, int T) {
        if (!fast_k || w.type != 8 || T < 1 || T > 8 || w.n_in <= 0 || w.n_out <= 0 || w.n_in % 32 != 0) return false;
        if (K::native_q8_0_packed_eligible(w.n_in, w.n_out) && K::native_q8_0_packed_enabled()) return false;
        const int nb = w.n_in / 32;
        if (nb > 64) return false;
        const void* wp = w.d;
        const half* dpl = nullptr;
        const int NJ = nb <= 32 ? 1 : 2;
#define Q36_Q8(NCV)                                                                                          \
    case NCV:                                                                                                \
        if (NJ == 1) q36k::launch_q8_rows<NCV, 1, false>(wp, dpl, q, out, nb, w.n_out, st);                  \
        else q36k::launch_q8_rows<NCV, 2, false>(wp, dpl, q, out, nb, w.n_out, st);                          \
        break;
        switch (T) { Q36_Q8(1) Q36_Q8(2) Q36_Q8(3) Q36_Q8(4) Q36_Q8(5) Q36_Q8(6) Q36_Q8(7) Q36_Q8(8) }
#undef Q36_Q8
        if (verify_k) {
            if (!vbuf) CK(cudaMalloc((void**) &vbuf, (size_t) 8 * std::max<int64_t>(16384, std::max(m->g.n_vocab, m->g.n_ff_shexp)) * 4));
            const size_t qb = K::native_q8_1_bytes(w.n_in, 1);
            for (int c0 = 0; c0 < T; c0 += 8) {
                const int nc = std::min(8, T - c0);
                K::native_mmvq(w.type, w.d, (const char*) q + (size_t) c0 * qb, vbuf + (size_t) c0 * w.n_out, w.n_in, w.n_out,
                               nc, st);
            }
            verify_cmp("q8_small", out, vbuf, (size_t) T * w.n_out,
                       " n_in " + std::to_string(w.n_in) + " n_out " + std::to_string(w.n_out) + " T " + std::to_string(T));
        }
        return true;
    }
    // ---- the q8_1 images produced by the norm kernels themselves (fast_k, T <= kGemmT): xq_ready = the layer's input h is
    // already quantized in xq (k_moe_out_small of the layer before), xq_post = the MoE input h is (k_add_rms_q)
    bool xq_ready = false, xq_post = false;
    void* vq = nullptr;
    void verify_q8(const char* what, const float* hsrc, int T, const std::string& tag) {
        const int N = (int) m->g.n_embd;
        const size_t qb = K::native_q8_1_bytes(N, 1);
        if (!vq) CK(cudaMalloc(&vq, K::native_q8_1_bytes((int) std::max(m->g.n_embd, m->g.n_ff_shexp), 1) * verify_capacity));
        K::native_quantize_q8_1(hsrc, vq, N * T, 1, st);
        const long long before = v_bad;
        verify_cmp(what, (const float*) xq, (const float*) vq, qb * (size_t) T / 4, tag);
        if (v_bad != before && std::getenv("STRATA_Q36_VDEBUG") && v_by[what] <= 2) {   // a mismatching block, on the host
            std::vector<uint8_t> a(qb * (size_t) T), b(qb * (size_t) T);
            std::vector<float> hv((size_t) N * T);
            CK(cudaMemcpy(a.data(), xq, a.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), vq, b.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hv.data(), hsrc, hv.size() * 4, cudaMemcpyDeviceToHost));
            for (size_t o = 0; o < a.size(); o += 36)
                if (std::memcmp(&a[o], &b[o], 36) != 0) {
                    const size_t blk = o / 36;
                    float v[32], t[32];
                    for (int l = 0; l < 32; ++l) v[l] = t[l] = hv[blk * 32 + (size_t) l];
                    for (int off = 16; off > 0; off >>= 1) {   // the xor butterfly, lane by lane
                        float u[32];
                        for (int l = 0; l < 32; ++l) u[l] = t[l] + t[l ^ off];
                        std::memcpy(t, u, sizeof(u));
                    }
                    unsigned ds_a, ds_b;
                    std::memcpy(&ds_a, &a[o], 4);
                    std::memcpy(&ds_b, &b[o], 4);
                    std::fprintf(stderr, "VDEBUG block %zu: ds new %08x old %08x, qs bytes %s, cpu butterfly sum %.9g (half %04x)\n",
                                 blk, ds_a, ds_b, std::memcmp(&a[o + 4], &b[o + 4], 32) == 0 ? "equal" : "DIFFER", (double) t[0],
                                 (unsigned) __half_as_ushort(__float2half(t[0])));
                    break;
                }
        }
    }
    void prep_in(int T) {
        if (xq_ready && decode_rows(T)) {
            xq_ready = false;
            return;
        }
        xq_ready = false;
        prep(h, (int) m->g.n_embd, T, xq);
    }
    void add_rms_post(const Layer& L, int T) {
        const int N = (int) m->g.n_embd;
        xq_post = false;
        if (fast_k && T >= 1 && decode_rows(T) && N > 0 && N % 32 == 0) {
            if (verify_k) {
                if (!vx_) {
                    CK(cudaMalloc((void**) &vx_, (size_t) verify_capacity * m->g.n_embd * 4));
                    CK(cudaMalloc((void**) &vh_, (size_t) verify_capacity * m->g.n_embd * 4));
                }
                CK(cudaMemcpyAsync(vx_, x, (size_t) T * N * 4, cudaMemcpyDeviceToDevice, st));
                k_add_rms<<<T, kThreads, 0, st>>>(vx_, y, L.post_norm, vh_, N, m->eps);
            }
            q36k::k_add_rms_q<<<T, 256, 0, st>>>(x, y, L.post_norm, h, (q36k::QB*) xq, N, m->eps);
            xq_post = true;
            if (verify_k) {
                verify_cmp("add_rms x", x, vx_, (size_t) T * N, " T " + std::to_string(T));
                verify_cmp("add_rms h", h, vh_, (size_t) T * N, " T " + std::to_string(T));
                verify_q8("add_rms q8", h, T, " T " + std::to_string(T));
            }
            return;
        }
        k_add_rms<<<T, kThreads, 0, st>>>(x, y, L.post_norm, h, N, m->eps);
    }
    /// The shared expert's gate + up + SwiGLU + q8_1 image (into q8) for T <= 4 rows in one launch (q36k::k_sh_gu), else false.
    bool shared_gu(const Layer& L, int T) {
        const int FS = (int) m->g.n_ff_shexp;
        const Mat &a = L.sh_gate, &b = L.sh_up;
        if (!fast_k || T < 1 || T > 4 || FS <= 0 || a.type != 8 || b.type != 8 || a.n_in != b.n_in || a.n_out != FS || b.n_out != FS ||
            a.n_in % 32 != 0 || a.n_in / 32 > 64 || a.n_in / 32 <= 32 || FS % 32 != 0 ||
            (K::native_q8_0_packed_eligible(a.n_in, a.n_out) && K::native_q8_0_packed_enabled()))
            return false;
        const int nb = a.n_in / 32;
        const dim3 grid((unsigned) (FS / 32));
        const bool pkd = false;
        const uint8_t* wa = a.d;
        const uint8_t* wb = b.d;
        const half* da = nullptr;
        const half* db = nullptr;
#define Q36_SH(NCV)                                                                                          \
    case NCV:                                                                                                \
        if (pkd)                                                                                             \
            q36k::k_sh_gu<NCV, 2, true><<<grid, 1024, 0, st>>>(wa, da, wb, db, (const q36k::QB*) xq,        \
                                                               (q36k::QB*) q8, nb, FS);                      \
        else                                                                                                 \
            q36k::k_sh_gu<NCV, 2, false><<<grid, 1024, 0, st>>>(wa, nullptr, wb, nullptr, (const q36k::QB*) xq, \
                                                                (q36k::QB*) q8, nb, FS);                     \
        break;
        switch (T) { Q36_SH(1) Q36_SH(2) Q36_SH(3) Q36_SH(4) }
#undef Q36_SH
        if (verify_k) {
            if (!vbuf) CK(cudaMalloc((void**) &vbuf, (size_t) 8 * std::max<int64_t>(16384, std::max(m->g.n_vocab, m->g.n_ff_shexp)) * 4));
            if (!vq) CK(cudaMalloc(&vq, K::native_q8_1_bytes((int) std::max(m->g.n_embd, m->g.n_ff_shexp), 1) * 8));
            float* vg = vbuf;
            float* vu = vbuf + (size_t) 8 * FS;
            mmq_ref(a, xq, vg, T);
            mmq_ref(b, xq, vu, T);
            K::native_swiglu_quantize_q8_1(vg, vu, vq, FS, T, st);
            verify_cmp("shared_gu q8", (const float*) q8, (const float*) vq, K::native_q8_1_bytes(FS, 1) * (size_t) T / 4,
                       " T " + std::to_string(T));
        }
        return true;
    }
    /// The old products (native MMVQ), for the checks.
    void mmq_ref(const Mat& w, const void* q, float* out, int T) {
        const size_t qb = K::native_q8_1_bytes(w.n_in, 1);
        for (int c0 = 0; c0 < T; c0 += 8) {
            const int nc = std::min(8, T - c0);
            K::native_mmvq(w.type, w.d, (const char*) q + (size_t) c0 * qb, out + (size_t) c0 * w.n_out, w.n_in, w.n_out, nc, st);
        }
    }
    void group_old(const Layer& L, const int32_t* slot_of, int T, unsigned long long* o_ptr, int32_t* o_start, int32_t* o_ng,
                   int32_t* o_dst, int32_t* o_tok) {
        const int Kp = (int) m->top_k, n_ent = T * Kp;
        if (slot_of)
            k_group_hy<<<1, kThreads, 0, st>>>(ids, n_ent, Kp, (int) m->g.n_expert, slot_of, L.blobs, L.stride, o_ptr, o_start,
                                               o_ng, o_dst, o_tok);
        else
            k_group<<<1, kThreads, 0, st>>>(ids, n_ent, Kp, (int) m->g.n_expert, L.blobs, L.stride, o_ptr, o_start, o_ng, o_dst,
                                            o_tok);
    }
    /// VERIFY: the old grouping of the current `ids` into scratch, compared with grp_ptr / grp_start / n_groups / ent_dst / ent_tok.
    void group_verify(const Layer& L, const int32_t* slot_of, int T) {
        if (!vgrp) CK(cudaMalloc((void**) &vgrp, 2048));
        unsigned long long* o_ptr = (unsigned long long*) vgrp;
        int32_t* o_start = (int32_t*) (o_ptr + 65);
        int32_t* o_ng = o_start + 66;
        int32_t* o_dst = o_ng + 2;
        int32_t* o_tok = o_dst + 64;
        group_old(L, slot_of, T, o_ptr, o_start, o_ng, o_dst, o_tok);
        CK(cudaStreamSynchronize(st));
        int nn = 0, no = 0;
        CK(cudaMemcpy(&nn, n_groups, 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&no, o_ng, 4, cudaMemcpyDeviceToHost));
        ++v_calls;
        bool bad = nn != no;
        if (!bad) {
            std::vector<unsigned long long> a((size_t) nn + 1), b((size_t) nn + 1);
            std::vector<int32_t> sa((size_t) nn + 1), sb((size_t) nn + 1), da(64), db(64), ta(64), tb(64);
            CK(cudaMemcpy(a.data(), grp_ptr, (size_t) nn * 8, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), o_ptr, (size_t) nn * 8, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(sa.data(), grp_start, ((size_t) nn + 1) * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(sb.data(), o_start, ((size_t) nn + 1) * 4, cudaMemcpyDeviceToHost));
            const int tot = sa[(size_t) nn];
            CK(cudaMemcpy(da.data(), ent_dst, (size_t) tot * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(db.data(), o_dst, (size_t) tot * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(ta.data(), ent_tok, (size_t) tot * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(tb.data(), o_tok, (size_t) tot * 4, cudaMemcpyDeviceToHost));
            bad = std::memcmp(a.data(), b.data(), (size_t) nn * 8) != 0 ||
                  std::memcmp(sa.data(), sb.data(), ((size_t) nn + 1) * 4) != 0 ||
                  std::memcmp(da.data(), db.data(), (size_t) tot * 4) != 0 ||
                  std::memcmp(ta.data(), tb.data(), (size_t) tot * 4) != 0;
        }
        if (bad) {
            ++v_bad;
            if (v_bad <= 20) std::fprintf(stderr, "tinystrata VERIFY MISMATCH group (T %d, groups %d vs %d)\n", T, nn, no);
        }
    }
    bool grouped_by_route = false;   // route_group already filled the group arrays of this layer
    /// The router's top-k and the grouping of the picks in one launch (T <= 8, 256 experts, 8 picks); the logits are in logits_r.
    /// `slot_of`: the hybrid mode's slot table (null: every expert resident).  Returns false when the old kernels must run.
    bool route_group(const Layer& L, const int32_t* slot_of, int T, int ld) {
        const int Kp = (int) m->top_k;
        grouped_by_route = false;
        if (!fast_k || T < 1 || T > 8 || m->g.n_expert != 256 || Kp != 8) return false;
        if (slot_of)
            q36k::k_route_group<true><<<1, dim3(32, 8), 0, st>>>(logits_r, ids, ewts, T, ld, slot_of, L.blobs, L.stride, grp_ptr,
                                                                 grp_start, n_groups, ent_dst, ent_tok);
        else
            q36k::k_route_group<false><<<1, dim3(32, 8), 0, st>>>(logits_r, ids, ewts, T, ld, nullptr, L.blobs, L.stride, grp_ptr,
                                                                  grp_start, n_groups, ent_dst, ent_tok);
        grouped_by_route = true;
        if (verify_k) {
            // the old top-k into scratch, the ids / weights compared, then the old grouping of the new ids
            if (!vbuf) CK(cudaMalloc((void**) &vbuf, (size_t) 8 * std::max<int64_t>(16384, std::max(m->g.n_vocab, m->g.n_ff_shexp)) * 4));
            int32_t* vid = (int32_t*) (vbuf + 8 * 8192);
            float* vw = vbuf + 8 * 8192 + 64;
            K::native_router_topk(logits_r, vid, vw, 256, Kp, T, st);
            verify_cmp("route ids", (const float*) ids, (const float*) vid, (size_t) T * Kp, " T " + std::to_string(T));
            verify_cmp("route weights", ewts, vw, (size_t) T * Kp, " T " + std::to_string(T));
            group_verify(L, slot_of, T);
        }
        return true;
    }
    /// The routed entries of T rows grouped per expert (k_group; with slot_of the hybrid mode's k_group_hy).
    void group_entries(const Layer& L, const int32_t* slot_of, int T) {
        if (grouped_by_route) {   // route_group did it
            grouped_by_route = false;
            return;
        }
        const int Kp = (int) m->top_k, n_ent = T * Kp;
        if (fast_k && T > 0 && Kp > 0 && n_ent <= 64) {
            if (slot_of)
                q36k::k_group_small<true><<<1, 64, 0, st>>>(ids, n_ent, Kp, slot_of, L.blobs, L.stride, grp_ptr, grp_start,
                                                            n_groups, ent_dst, ent_tok);
            else
                q36k::k_group_small<false><<<1, 64, 0, st>>>(ids, n_ent, Kp, nullptr, L.blobs, L.stride, grp_ptr, grp_start,
                                                             n_groups, ent_dst, ent_tok);
            if (verify_k) group_verify(L, slot_of, T);
            return;
        }
        group_old(L, slot_of, T, grp_ptr, grp_start, n_groups, ent_dst, ent_tok);
    }
    void* vgrp = nullptr;
    float *vx_ = nullptr, *vh_ = nullptr;
    /// The MoE block's end (k_moe_out) for T rows.
    void moe_end(int T, const int32_t* prow, const float* shared, const float* sgate, const float* wn, float* hout, int sgs = 1) {
        const int N = (int) m->g.n_embd, Kp = (int) m->top_k;
        const bool small = fast_k && T >= 1 && decode_rows(T) && N > 0 && N <= 2048 && N % 256 == 0 && Kp > 0 && Kp <= 15;
        if (cpu_compact_pending) {
            // The pack predicate below guarantees this exact combine contract.
            // No legacy fallback can read unmerged CPU entries after packing.
            if (!small || verify_k || prow || N != 2048 || Kp != 8 || T > 8) {
                std::fprintf(stderr, "tinystrata: compact CPU combine contract changed\n");
                std::exit(1);
            }
            const bool mkq = wn != nullptr && hout == h;
            const float* cpu_source = mapped_cpu_output_pending ? cpu_out_mapped : ecpu;
            const int32_t* cpu_map = mapped_cpu_output_pending ? h_miss_mapped : d_miss;
            q36k::k_moe_out_cpu_small<<<T, 1024, 0, st>>>(x, eparts, cpu_source, cpu_map, prow, ewts, Kp, shared, sgate,
                sgs, wn, hout, N, m->eps, mkq ? (q36k::QB*) xq : nullptr);
            cpu_compact_pending = false;
            mapped_cpu_output_pending = false;
            ++cpu_compact_calls;
            ++cpu_compact_merges_avoided;
            xq_ready = mkq;
            return;
        }
        if (small && verify_k) {
            if (!vx_) {
                CK(cudaMalloc((void**) &vx_, (size_t) verify_capacity * m->g.n_embd * 4));
                CK(cudaMalloc((void**) &vh_, (size_t) verify_capacity * m->g.n_embd * 4));
            }
            CK(cudaMemcpyAsync(vx_, x, (size_t) T * N * 4, cudaMemcpyDeviceToDevice, st));
            k_moe_out<<<T, kThreads, 0, st>>>(vx_, eparts, prow, ewts, Kp, shared, sgate, sgs, wn, vh_, N, m->eps);
        }
        if (small) {
            const bool mkq = wn != nullptr && hout == h;   // the next layer's input, quantized here
            q36k::k_moe_out_small<<<T, 1024, 0, st>>>(x, eparts, prow, ewts, Kp, shared, sgate, sgs, wn, hout, N, m->eps,
                                                      mkq ? (q36k::QB*) xq : nullptr);
            xq_ready = mkq;
            if (verify_k) {
                if (mkq) verify_q8("moe_out q8", hout, T, " T " + std::to_string(T));
                verify_cmp("moe_out x", x, vx_, (size_t) T * N, " T " + std::to_string(T));
                if (wn) verify_cmp("moe_out h", hout, vh_, (size_t) T * N, " T " + std::to_string(T));
            }
            return;
        }
        xq_ready = false;
        k_moe_out<<<T, kThreads, 0, st>>>(x, eparts, prow, ewts, Kp, shared, sgate, sgs, wn, hout, N, m->eps);
    }
    /// y [T][n_out] = W x from x's q8_1 image, 8 columns per launch.
    void mmq(const Mat& w, const void* q, float* out, int T) {
        if (q8_small(w, q, out, T)) return;
        const size_t qb = K::native_q8_1_bytes(w.n_in, 1);
        for (int c0 = 0; c0 < T; c0 += 8) {
            const int nc = std::min(8, T - c0);
            const void* input = (const char*) q + (size_t) c0 * qb;
            float* output = out + (size_t) c0 * w.n_out;
            if (mmvq_il_enabled && K::native_mmvq_il_supported(w.type, nc, w.n_out)) {
                // One column reads the plain blocks. Never reuse an interleaved image across q8_1 producers.
                if (nc > 1) K::native_q8_1_interleave(input, mmvq_il_scratch.get(), w.n_in, nc, st);
                K::native_mmvq_il(w.type, w.d, input, mmvq_il_scratch.get(), output, w.n_in, w.n_out, nc, st);
                if (verify_k) {
                    if (!vbuf) CK(cudaMalloc((void**) &vbuf, (size_t) 8 * std::max<int64_t>(16384, std::max(m->g.n_vocab, m->g.n_ff_shexp)) * 4));
                    K::native_mmvq(w.type, w.d, input, vbuf, w.n_in, w.n_out, nc, st);
                    verify_cmp("mmvq_il", output, vbuf, (size_t) nc * w.n_out,
                               " type " + std::to_string(w.type) + " T " + std::to_string(nc));
                }
            } else {
                K::native_mmvq(w.type, w.d, input, output, w.n_in, w.n_out, nc, st);
            }
        }
    }

    /// One layer for T rows: x (the residual) += mixer(h); then MoE; x += moe; `hout` = rms(x) * wn (the next norm).
    /// `li` indexes the layer's state; positions *dpos .. + T - 1 (device), p0 the same on the host (eager grids);
    /// `verify`: a verify window - the GDN state is read, not written (commit() writes it for the kept rows).
    void layer(const Layer& L, size_t li, int T, int64_t p0, const int32_t* dpos, bool graph_mode, bool verify,
               const float* wn, float* hout, bool clover_causal_decode = false, int32_t* prompt_counts = nullptr) {
        cpu_compact_pending = false;
        const auto& g = m->g;
        const int N = (int) g.n_embd, Kp = (int) m->top_k, FF = (int) g.n_ff, FS = (int) g.n_ff_shexp;
        const int HK = (int) g.ssm_k_heads, HV = (int) g.ssm_v_heads, D = (int) g.ssm_state_size;
        const int C = (int) g.ssm_conv_channels;
        const int H = (int) g.n_head, HKV = (int) g.n_head_kv, HD = (int) g.head_dim;
        if (!L.attn) {
            float* qkv_b = verify ? v_qkv[li] : qkv;
            float* hc_b = verify ? v_hc[li] : hc;
            float* al_b = verify ? v_alpha[li] : alpha;
            float* be_b = verify ? v_beta[li] : beta;
            prep_in(T);
            if (!gdn_chain(L, li, T, verify, qkv_b, hc_b, al_b, be_b)) {
            if (!q8_pair(L.qkv, L.zg, xq, qkv_b, z, T)) {
                apply(L.qkv, xq, qkv_b, T);
                apply(L.zg, xq, z, T);
            }
            if (T <= kGemmT || (m->clover && T <= verify_capacity)) {
                k_gdn_ab<<<dim3(rows8(2 * HV), T), kThreads, 0, st>>>(L.alpha, L.beta, h, L.dt, L.ssm_a, al_b, be_b, N,
                                                                      HV);
            } else {
                f32mm(L.alpha, h, al_b, N, HV, T);
                f32mm(L.beta, h, be_b, N, HV, T);
                k_gdn_gb<<<grid1((int64_t) HV * T), kThreads, 0, st>>>(al_b, L.dt, L.ssm_a, be_b, HV, T);
            }
            // one token, a window or a chunk: the same kernels (every token in one launch each), so a decode step and a
            // verify window compute bitwise the same rows and the MTP's greedy text is the plain greedy text.  (Strata's
            // fused single-token kernels are not used here: fused_gdn_conv_l2's 4-tap sum contracts into FMAs
            // differently from k_conv_seq's, a 1-ulp difference in h that the Q8_1 activation rounding can turn into a
            // flipped near-tie later; with them the KL is the same, 1.05x / 0.81x the floor, but MTP would not be exact.)
            const int tiles = (fast_k && T > kGemmT && !verify) ? (T + kConvTile - 1) / kConvTile : 1;
            if (clover_preview) {
                strata::qwen35::clover::conv_preview<<<dim3(C / 128, T), 128, 0, st>>>(conv[li], qkv_b, L.conv,
                    L.conv_right, hc_b, C, HK, m->eps, T);
                if (clover_fast_kernels && T == 32)
                    strata::qwen35::clover::gdn_preview_tiled<4><<<dim3(HV, (T + 3) / 4), 128, 0, st>>>(S[li], hc_b, al_b, L.bd_scale,
                        L.bd_bias, L.bd_c, gdn_y, C, HK, HV, T);
                else if (clover_fast_kernels && T == 16)
                    strata::qwen35::clover::gdn_preview_tiled<2><<<dim3(HV, (T + 1) / 2), 128, 0, st>>>(S[li], hc_b, al_b, L.bd_scale,
                        L.bd_bias, L.bd_c, gdn_y, C, HK, HV, T);
                else
                    strata::qwen35::clover::gdn_preview<<<dim3(HV, T), 128, 0, st>>>(S[li], hc_b, al_b, L.bd_scale,
                        L.bd_bias, L.bd_c, gdn_y, C, HK, HV, T);
                k_gdn_norm<<<dim3(HV, T), 128, 0, st>>>(gdn_y, z, L.ssm_norm, m->eps, gdn_y, HV);
            } else {
            k_conv_seq<<<dim3(C / 128, tiles), 128, 0, st>>>(conv[li], qkv_b, L.conv, hc_b, C, 2 * HK, m->eps, T, !verify);
            if (T > kGemmT && !verify) {   // a prompt chunk: the column-split delta rule, then the norm
                if (fast_k)
                    k_gdn_seq_cols<<<dim3(HV, kGdnColGroups), dim3(128 / kGdnColGroups, 16), 0, st>>>(S[li], hc_b, C, al_b,
                                                                                                      be_b, gdn_y, HK, HV, T);
                else
                    k_gdn_seq_cols_old<<<dim3(HV, kGdnColGroups), dim3(128 / kGdnColGroups, 16), 0, st>>>(S[li], hc_b, C, al_b,
                                                                                                          be_b, gdn_y, HK, HV, T);
                k_gdn_norm<<<dim3(HV, T), 128, 0, st>>>(gdn_y, z, L.ssm_norm, m->eps, gdn_y, HV);
            } else {   // decode, verify windows and commits: one kernel, so a window's rows are a decode step's rows
                k_gdn_seq<<<HV, dim3(128, 4), 0, st>>>(S[li], hc_b, C, al_b, be_b, z, L.ssm_norm, m->eps, gdn_y, HK, HV,
                                                       T, !verify);
            }
            }
            mm(L.ssm_out, gdn_y, y, T);
            }
        } else {
            prep_in(T);
            apply(L.wq, xq, qg, T);
            apply(L.wk, xq, kx, T);
            apply(L.wv, xq, vx, T);
            auto attention = [&]<int Format>() {
                A::k_attn_prep<Format><<<dim3(H + HKV, T), kThreads, 0, st>>>(qg, kx, vx, L.q_norm, L.k_norm, q, gate, kv[li], H,
                                                                  HKV, HD, m->n_rot, dpos, ctx, m->rope_base, m->eps, mrope);
#if defined(STRATA_Q36_INT8_FDEC)
                if constexpr (Format == 2) {
                    if (int8_fdec_enabled && !clover_preview && li < m->layers.size() && T >= 1 && T <= 4) {
                        const auto& c = kv[li];
                        const strata::qwen35::int8_fdec::Cache view{(const int8_t*) c.key, (const int8_t*) c.value,
                            c.key_scale16, c.value_scale16};
                        if (strata::qwen35::int8_fdec::run(q, view, dpos, p0, T, H, HKV, ctx, 1.f / sqrtf((float) HD),
                                pacc, (size_t) att_rows * n_chunk * HD, pm, (size_t) att_rows * n_chunk,
                                gate, att, st, graph_mode)) return;
                    }
                }
#endif
                auto launch_part = [&](int nc, int nt, int t0, int visible_end = 0) {
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
                    if constexpr (Format == 2) {
                        if (m->clover && clover_gqa_heads && !clover_preview && nt >= 1 && nt <= 4 &&
                            (!clover_gqa_auto || (nt == 1 && !verify)) &&
                            HD == 256 && H == 8 * HKV && p0 + t0 >= clover_gqa_min_prefix) {
                            CK(strata::qwen35::clover_attention::launch_gqa(q, kv[li], dpos, t0, nt, H, HKV, ctx,
                                1.f / sqrtf((float) HD), n_chunk, nc, pacc, pm, pl, st, clover_gqa_heads, visible_end));
                            ++clover_gqa_head_calls;
                            ++clover_gqa_effective_calls;
                            return;
                        }
                        // Short histories retain the old path: partial-chunk query sharing
                        // costs more than it saves. Use the measured conservative 4K crossover.
                        if (m->clover && clover_query_tile && nt >= 2 && nt <= 4 && HD == 256 && H == 8 * HKV &&
                            p0 + t0 >= 4096) {
                            // T2 uses the measured two-query tile; T3 pads the four-query tile.
                            const int tile = std::min(clover_query_tile, nt == 2 ? 2 : 4);
                            CK(strata::qwen35::clover_attention::launch(q, kv[li], dpos, t0, nt, H, HKV, ctx,
                                1.f / sqrtf((float) HD), n_chunk, nc, pacc, pm, pl, st, visible_end, tile));
                            ++clover_query_shared_calls;
                            return;
                        }
                    }
#else
                    if constexpr (Format == 2) {
                        // Only live one-row causal decoding uses this host prefix
                        // switch. Graph captures, verification and prompts keep
                        // the existing dispatch and do not depend on it.
                        if (clover_sm86_gqa_heads && clover_causal_decode && !graph_mode && !verify &&
                            !clover_preview && T == 1 && nt == 1 && visible_end == 0 &&
                            HD == 256 && H == 8 * HKV && p0 >= kCloverSm86GqaMinPrefix) {
                            CK(strata::qwen35::clover_attention::launch_gqa(q, kv[li], dpos, t0, nt, H, HKV, ctx,
                                1.f / sqrtf((float) HD), n_chunk, nc, pacc, pm, pl, st, clover_sm86_gqa_heads));
                            if (!clover_sm86_gqa_reported) {
                                std::fprintf(stderr, "tinystrata: SM86 Clover INT8 GQA head sharing active (heads=%d, prefix=%lld)\n",
                                             clover_sm86_gqa_heads, (long long) p0);
                                clover_sm86_gqa_reported = true;
                            }
                            return;
                        }
                    }
#endif
                    A::k_attn_part<Format><<<dim3(nc, nt * H), kChunkCells, 0, st>>>(q, kv[li], dpos, t0,
                        H, HKV, ctx, 1.f / sqrtf((float) HD), n_chunk, pacc, pm, pl, visible_end);
                };
                if (clover_preview) {
                    // Every preview query sees the entire noisy block and the
                    // committed prefix. KV suffix writes are temporary: verify
                    // overwrites them, and logical position never advances here.
                    const int end = (int) p0 + T, nc = (end + kChunkCells - 1) / kChunkCells;
                    if constexpr (Format == 2) {
                        if (clover_fast_kernels && clover_wmma_preview && int8_prompt && T >= kCloverWmmaRows) {
                            const auto& c = kv[li];
                            strata::qwen35::int8_attention::Cache view{(const int8_t*) c.key, (const int8_t*) c.value,
                                c.key_scale16, c.value_scale16};
                            strata::qwen35::int8_attention::run_preview(q, view, dpos, T, HKV, ctx, end, att, st);
                            ++clover_preview_wmma_calls;
                            CK(cudaGetLastError());
                            k_gate_mul<<<grid1((int64_t) T * H * HD), kThreads, 0, st>>>(att, gate, (int64_t) T * H * HD);
                            return;
                        }
                    }
                    ++clover_preview_simt_calls;
                    const int rows_per = att_rows / H;
                    for (int t0 = 0; t0 < T; t0 += rows_per) {
                        const int nt = std::min(rows_per, T - t0);
                        launch_part(nc, nt, t0, end);
                        A::k_attn_merge<<<nt * H, HD, 0, st>>>(pacc, pm, pl, gate, dpos, t0, H, n_chunk, att, end);
                    }
                    return;
                }
                if (!decode_rows(T) && tiled_prompt()) {
                    const auto& c = kv[li];
                    if constexpr (Format == 3) {
                        strata::qwen35::fp8_attention::Cache view{(const uint8_t*) c.key, (const uint8_t*) c.value,
                                                                  c.key_scale16, c.value_scale16};
                        strata::qwen35::fp8_attention::run(q, view, dpos, T, HKV, ctx, att, st);
                    } else {
                        strata::qwen35::int8_attention::Cache view{(const int8_t*) c.key, (const int8_t*) c.value,
                                                                   c.key_scale16, c.value_scale16};
                        strata::qwen35::int8_attention::run(q, view, dpos, T, HKV, ctx, att, st);
                    }
                    CK(cudaGetLastError());
                    k_gate_mul<<<grid1((int64_t) T * H * HD), kThreads, 0, st>>>(att, gate, (int64_t) T * H * HD);
                } else if (!decode_rows(T)) {
                    // a prompt chunk: scores = Q K^T and out = P V as FP16 GEMMs (FP32 accumulation, FP32 scores) per KV
                    // head (its query heads one strided batch over the shared K / V), the causal softmax in between writing
                    // FP16 probabilities; the queries in slices whose scores fit
                    const int P = (int) p0 + T;
                    const int ldp = (P + 7) / 8 * 8;
                    const int tq = (int) std::max<int64_t>(1, std::min<int64_t>(T, (int64_t) (kAttScoreFloats / ((size_t) H * ldp))));
                    const int G = H / HKV;
                    const float one = 1.0f, zero = 0.0f;
                    A::k_kv_f16<Format><<<grid1((int64_t) HKV * P * HD), kThreads, 0, st>>>(kv[li], k16, v16, ctx, P, HD, HKV);
                    k_to_f16<<<grid1((int64_t) T * H * HD), kThreads, 0, st>>>(q, q16, (int64_t) T * H * HD);
                    for (int t0 = 0; t0 < T; t0 += tq) {
                        const int nt = std::min(tq, T - t0);
                        for (int kvh = 0; kvh < HKV; ++kvh) {
                            const __half* Kh = k16 + (size_t) kvh * P * HD;
                            const __half* Qh = q16 + ((size_t) t0 * H + kvh * G) * HD;
                            float* Sh = att_s + (size_t) kvh * G * nt * ldp;
                            if (cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, P, nt, HD, &one, Kh, CUDA_R_16F, HD,
                                                           0, Qh, CUDA_R_16F, H * HD, HD, &zero, Sh, CUDA_R_32F, ldp,
                                                           (long long) nt * ldp, G, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) !=
                                CUBLAS_STATUS_SUCCESS) {
                                std::fprintf(stderr, "tinystrata: attention scores GEMM failed\n");
                                std::exit(1);
                            }
                        }
                        k_attn_softmax16<<<dim3(nt, H), kThreads, 0, st>>>(att_s, att_p16, ldp, nt, P, (int) p0 + t0,
                                                                           1.0f / sqrtf((float) HD));
                        for (int kvh = 0; kvh < HKV; ++kvh) {
                            const __half* Vh = v16 + (size_t) kvh * P * HD;
                            const __half* Sh = att_p16 + (size_t) kvh * G * nt * ldp;
                            float* Oh = att + ((size_t) t0 * H + kvh * G) * HD;
                            if (cublasGemmStridedBatchedEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, HD, nt, P, &one, Vh, CUDA_R_16F, HD,
                                                           0, Sh, CUDA_R_16F, ldp, (long long) nt * ldp, &zero, Oh, CUDA_R_32F,
                                                           H * HD, HD, G, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) !=
                                CUBLAS_STATUS_SUCCESS) {
                                std::fprintf(stderr, "tinystrata: attention values GEMM failed\n");
                                std::exit(1);
                            }
                        }
                    }
                    k_gate_mul<<<grid1((int64_t) T * H * HD), kThreads, 0, st>>>(att, gate, (int64_t) T * H * HD);
                } else {
                    // split-K over 256-cell chunks; the chunk grid covers every cell a row can see (graph mode: the whole
                    // context, past-the-end chunks return at once)
                    const int rows_per = att_rows / H;
                    for (int t0 = 0; t0 < T; t0 += rows_per) {
                        const int nt = std::min(rows_per, T - t0);
                        const int nc = graph_mode ? n_chunk
                                                  : (int) std::min<int64_t>(n_chunk, (p0 + t0 + nt + kChunkCells - 1) / kChunkCells);
                        if constexpr (Format == 3) {
                            const auto& c = kv[li];
                            strata::qwen35::fp8_attention::Cache view{(const uint8_t*) c.key, (const uint8_t*) c.value,
                                                                      c.key_scale16,c.value_scale16};
                            strata::qwen35::fp8_attention::run_split(q, view, dpos, t0, nt, HKV, ctx, nc, n_chunk,
                                                                   pacc, pm, pl, st);
                        } else {
                            launch_part(nc, nt, t0);
                        }
                        A::k_attn_merge<<<nt * H, HD, 0, st>>>(pacc, pm, pl, gate, dpos, t0, H, n_chunk, att);
                    }
                }
            };
            if (kv_format == 3) attention.template operator()<3>();
            else if (kv_format == 2) attention.template operator()<2>();
            else if (kv_format == 1) attention.template operator()<1>();
            else attention.template operator()<0>();
            mm(L.wo, att, y, T);
        }
        add_rms_post(L, T);
        // routed experts (one token: the router and the shared expert's gate in one product, the gate its last row)
        const bool one = T == 1;
        // Decode batches append the shared expert's gate, using the same per-row F32 dot products.
        const bool ext = !clover_preview && (one || (fast_k && std::getenv("STRATA_Q36_NO_EXT") == nullptr && !verify_k &&
                                 T >= 1 && T <= kGemmT && g.n_expert == 256 && Kp == 8));
        if (ext) f32mm(L.router_ext, h, logits_r, N, (int) g.n_expert + 1, T);
        else f32mm(L.router, h, logits_r, N, (int) g.n_expert, T);
        if (clover_preview && m->clover_coreset) {
            if (clover_fast_kernels) {
                strata::qwen35::clover::router_coreset_rows<<<T, 256, 0, st>>>(logits_r, clover_route_mass,
                    T, (int) g.n_expert, Kp, (int) g.n_expert);
                strata::qwen35::clover::router_coreset_finish<<<1, 256, 0, st>>>(logits_r, clover_route_mass,
                    T, (int) g.n_expert, (int) g.n_expert, m->clover_top_p);
            } else
                strata::qwen35::clover::router_coreset<<<1, 256, 0, st>>>(logits_r, T, (int) g.n_expert, Kp,
                    (int) g.n_expert, m->clover_top_p);
        }
        // the hybrid rows path: a batch of up to hybrid_t rows; when only the MTP block is hybrid, its every batch
        // (its prompt pass too: no staging buffers then)
        const bool hy_rows = lhy(li) && ((m->clover && verify) || T <= hybrid_t || !main_hybrid || (stage_loan && !stage_loan_active));
        const bool mmq_for_layer = use_mmq && (li < m->layers.size() || mtp_mmq);
        const bool mmq_rows = !hy_rows && T >= mmq_min_t && mmq_for_layer;
        // A non-MMQ MTP layer shares the already allocated stream/staging pair in mixed mode.
        // Its native grouping must read that complete staged layer, never the partial Expert cache.
        const bool native_stream_rows = !hy_rows && lhy(li) &&
            (native_stream_ready() || (use_mmq && (!mmq_for_layer ||
                (main_only_mmq && !m->clover && T < mmq_min_t))));
        if (clover_preview || mmq_rows || native_stream_rows || !route_group(L, hy_rows ? hy[li].slot_of_d : nullptr, T,
                                                          ext ? (int) g.n_expert + 1 : (int) g.n_expert))
            K::native_router_topk(logits_r, ids, ewts, (int) g.n_expert, Kp, T, st);
        const int64_t n_ent = (int64_t) T * Kp;
        const int32_t* prow = nullptr;
        if (hy_rows) {
            moe_hybrid_gpu(L, li, T, prompt_counts);
        } else if (mmq_rows) {
            // a prompt chunk: the experts on llama.cpp's MMQ (int8, the weights read once per expert): the entries
            // sorted by expert on the device, gate+up as one [2 FF] product per expert, SwiGLU, down into rows the
            // combine reads through entry -> sorted row
            const int ne = (int) g.n_expert;
            CK(cudaMemsetAsync(rcnt, 0, (size_t) ne * 4, st));
            k_route_count<<<grid1(n_ent), kThreads, 0, st>>>(ids, (int) n_ent, rcnt);
            k_route_scan<<<1, 32, 0, st>>>(rcnt, ne, rbounds, rcur, rmax);
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
            if (stable_tiel_mmq) {
                k_route_scatter_stable<<<ne, 32, 0, st>>>(ids, (int) n_ent, Kp, rbounds, ent_tok, rinv);
            } else
#endif
            {
                k_route_scatter<<<grid1(n_ent), kThreads, 0, st>>>(ids, (int) n_ent, Kp, rcur, ent_dst, ent_tok, rinv);
            }
            CK(cudaMemcpyAsync(hpin + 10, rmax, 4, cudaMemcpyDeviceToHost, st));
            if (lhy(li)) CK(cudaMemcpyAsync(h_cnt + li * g.n_expert, rcnt, (size_t) ne * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            if (lhy(li))
                for (int x = 0; x < ne; ++x) count_expert(li, (size_t) x, (uint64_t) h_cnt[li * g.n_expert + x]);
            const int64_t maxr = hpin[10];
            const uint8_t* wbase = lhy(li) ? stream_take((int) li) : L.blobs;
            MMQ::quantize(h, ent_tok, mq_x, L.L.gu_type, N, N, n_ent, st);
            MMQ::Product gu;
            gu.w = wbase; gu.type = L.L.gu_type; gu.w_rows = 2 * FF; gu.w_cols = N; gu.expert_bytes = L.stride;
            gu.n = ne; gu.xq = mq_x; gu.bounds = rbounds; gu.ids = ident; gu.total_rows = n_ent; gu.max_rows = maxr;
            gu.dst = mq_gu; gu.ld_dst = 2 * FF;
            mctx->run(gu, st);
            MMQ::swiglu(mq_gu, mq_h, n_ent, FF, false, st);
            MMQ::quantize(mq_h, nullptr, mq_hq, L.L.d_type, FF, FF, n_ent, st);
            MMQ::Product dn;
            dn.w = wbase + L.L.down_off; dn.type = L.L.d_type; dn.w_rows = N; dn.w_cols = FF;
            dn.expert_bytes = L.stride; dn.n = ne; dn.xq = mq_hq; dn.bounds = rbounds; dn.ids = ident;
            dn.total_rows = n_ent; dn.max_rows = maxr; dn.dst = eparts; dn.ld_dst = N;
            mctx->run(dn, st);
            if (lhy(li)) stream_done();
            prow = rinv;
        } else {
            if (native_stream_rows) {
                // The cache holds only n_slots Experts, in slot order. Group against
                // the complete streamed layer in Expert order, never that cache.
                Layer streamed = L;
                streamed.blobs = const_cast<uint8_t*>(stream_take((int) li));
                group_entries(streamed, nullptr, T);
                CK(cudaMemcpyAsync(h_ids, ids, (size_t) n_ent * 4, cudaMemcpyDeviceToHost, st));
                CK(cudaEventRecord(ev_route, st));
            } else group_entries(L, nullptr, T);
            if (!xq_post) quant(h, N, T, xq);   // the experts' and the shared expert's input
            K::native_expert_grouped(L.L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok,
                                     std::min<int64_t>(n_ent, g.n_expert), n_ent, xq, escr, eparts, st);
            if (native_stream_rows) {
                stream_done();   // the next layer may overwrite this buffer only after the native products finish
                CK(cudaEventSynchronize(ev_route));
                for (int64_t e = 0; e < n_ent; ++e) count_expert(li, (size_t) h_ids[e]);
                hy_gpu += n_ent;
            }
        }
        // the shared expert, scaled by sigmoid(w . h)
        if (!decode_rows(T)) k_to_f16<<<grid1((int64_t) N * T), kThreads, 0, st>>>(h, x16, (int64_t) N * T);
        if (decode_rows(T)) {
            if (!shared_gu(L, T)) {
                apply(L.sh_gate, xq, sg, T);
                apply(L.sh_up, xq, su, T);
                K::native_swiglu_quantize_q8_1(sg, su, q8, FS * T, 1, st);
            }
            mmq(L.sh_down, q8, sy, T);
        } else {
            apply(L.sh_gate, xq, sg, T);
            apply(L.sh_up, xq, su, T);
            k_swiglu<<<grid1((int64_t) T * FS), kThreads, 0, st>>>(sg, su, shh, (int64_t) T * FS);
            mm(L.sh_down, shh, sy, T);
        }
        if (!ext) f32mm(L.sh_gate_inp, h, sgate, N, 1, T);
        if (hy_rows && !prompt_counts) moe_hybrid_cpu(li, T);
        // the combine, the shared expert's gate, the residual add and the next norm in one launch
        moe_end(T, prow, sy, ext ? logits_r + g.n_expert : sgate, wn, hout, ext ? (int) g.n_expert + 1 : 1);
    }

    /// The main model over T rows (device `tok`, positions p0 .. p0 + T - 1, also at *pos0): hmain gets every row's
    /// final normed hidden; `heads` rows from the end get logits (rows [T - heads, T): logits row r - (T - heads)) and
    /// their greedy picks (`pick`).  `verify`: a verify window (the GDN state left for commit()).
    void forward(int T, int64_t p0, int heads, bool graph_mode, bool verify, bool clover_causal_decode = false,
                 int32_t* prompt_counts = nullptr) {
        xq_ready = false;
        const auto& g = m->g;
        const int N = (int) g.n_embd;
        if (main_hybrid && !(m->clover && verify) && T > hybrid_t && (use_mmq || native_stream_ready())) {
            std::vector<int> seq;
            for (size_t l = 0; l < m->layers.size(); ++l)
                if (lhy(l)) seq.push_back((int) l);
            stream_begin(seq);
        }
        K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, tok, T, N, x, st);
        image_rows(x, T, p0);
        k_rms<<<T, kThreads, 0, st>>>(x, m->layers[0].attn_norm, h, N, m->eps);   // later layers: from k_moe_out
        for (size_t l = 0; l < m->layers.size(); ++l) {
            const bool last = l + 1 == m->layers.size();
            layer(m->layers[l], l, T, p0, pos0, graph_mode, verify, last ? m->out_norm : m->layers[l + 1].attn_norm,
                  last ? hmain : h, clover_causal_decode, prompt_counts);
        }
        if (heads > 0) head_rows(hmain + (size_t) (T - heads) * N, heads, logits, pick);
    }
    /// logits [n][V] = W_out hn rows, and each row's greedy pick.
    void head_rows(const float* hn, int n, float* lg, int32_t* pk) {
        const auto& g = m->g;
        mm(m->head, hn, lg, n);
        if (clover_block_preview) return; // LowConfidence applies penalties before its own selection.
        k_argmax<<<dim3(kArgBlocks, n), kThreads, 0, st>>>(lg, (int) g.n_vocab, pk, amv, ami, false);
        k_argmax<<<dim3(1, n), kThreads, 0, st>>>(lg, kArgBlocks, pk, amv, ami, true);
    }

    /// The MTP block over T rows: row t reads token tok_m[t] at position p0 + t (also at *pos0_m) and the seed hidden
    /// seeds[t] (the main model's normed hidden of the position before, or the block's own for a chained draft);
    /// hmtp gets each row's normed output.  `draft`: logits of the last row and its pick (`pick_m`).
    void forward_mtp(int T, int64_t p0, const float* seeds, bool draft, bool graph_mode,
                     int32_t* prompt_counts = nullptr) {
        xq_ready = false;
        const auto& g = m->g;
        const int N = (int) g.n_embd;
        if (main_hybrid && lhy(m->layers.size()) && T > hybrid_t && (use_mmq || native_stream_ready()))
            stream_begin({(int) m->layers.size()});
        K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, tok_m, T, N, y, st);
        image_rows(y, T, p0);
        k_rms_ld<<<T, kThreads, 0, st>>>(y, N, m->mtp_enorm, mtp_cat, 2 * N, N, m->eps);              // [e | ...]
        k_rms_ld<<<T, kThreads, 0, st>>>(seeds, N, m->mtp_hnorm, mtp_cat + N, 2 * N, N, m->eps);      // [... | h]
        mm(m->eh_proj, mtp_cat, x, T);
        k_rms<<<T, kThreads, 0, st>>>(x, m->mtp.attn_norm, h, N, m->eps);
        layer(m->mtp, m->layers.size(), T, p0, pos0_m, graph_mode, false, m->mtp_shnorm, hmtp, false, prompt_counts);
        if (draft) head_rows(hmtp + (size_t) (T - 1) * N, 1, logits_m, pick_m);
    }

    /// After a verify window of T rows: the GDN state takes the first n_keep rows (conv history and recurrence run
    /// again over the rows' kept inputs).
    void commit(int n_keep) {
        const auto& g = m->g;
        const int HK = (int) g.ssm_k_heads, HV = (int) g.ssm_v_heads, C = (int) g.ssm_conv_channels;
        for (size_t l = 0; l < m->layers.size(); ++l) {
            const Layer& L = m->layers[l];
            if (L.attn) continue;
            k_conv_seq<<<C / 128, 128, 0, st>>>(conv[l], v_qkv[l], L.conv, hc, C, 2 * HK, m->eps, n_keep, true);
            k_gdn_seq<<<HV, dim3(128, 4), 0, st>>>(S[l], v_hc[l], C, v_alpha[l], v_beta[l], z, L.ssm_norm, m->eps,
                                                   nullptr, HK, HV, n_keep, true);
        }
    }

    // ---- the hybrid mode
    const Layer& layer_at(int li) const { return li < (int) m->layers.size() ? m->layers[(size_t) li] : m->mtp; }

    /// A streamed forward: start at most one layer per available staging buffer.
    void stream_begin(const std::vector<int>& seq) {
        stream_seq = seq;
        stream_pos = 0;
        for (int i = 0; i < stage_buffers && i < (int) seq.size(); ++i) stream_kick(i);
    }
    void stream_kick(int i) {   // reuse a ring entry only after its last reader
        const int b = i % stage_buffers;
        const Layer& L = layer_at(stream_seq[(size_t) i]);
        CK(cudaStreamWaitEvent(cst, ev_used[b], 0));
        // the experts with a VRAM slot come from it (device to device, at VRAM speed), only the others over PCIe; runs
        // of consecutive experts from the same source in one copy each.  STRATA_Q36_STREAM_ALL=1: the whole layer from
        // host memory (the first version: PCIe-bound)
        static const bool all = std::getenv("STRATA_Q36_STREAM_ALL") != nullptr;
        const int ne = (int) m->g.n_expert;
        const Hy& H = hy[(size_t) stream_seq[(size_t) i]];
        // fewer than half the experts resident (a 12 GB card): the one whole-layer copy is faster than many small ones
        // (RTX 3060, UD-Q4_K_XL at 37 of 256: pp2048 1970 whole vs 1540 in runs)
        if (all || 2 * L.n_slots < ne) {
            CK(cudaMemcpyAsync(stage[b], L.hblobs, L.stride * (size_t) ne, cudaMemcpyHostToDevice, cst));
        } else {
            for (int x = 0; x < ne;) {
                const bool dev = H.slot_of[(size_t) x] >= 0;
                int y = x + 1;
                if (dev)   // consecutive slots holding consecutive experts
                    while (y < ne && H.slot_of[(size_t) y] == H.slot_of[(size_t) y - 1] + 1) ++y;
                else
                    while (y < ne && H.slot_of[(size_t) y] < 0) ++y;
                const size_t n = (size_t) (y - x) * L.stride;
                if (dev)
                    CK(cudaMemcpyAsync(stage[b] + (size_t) x * L.stride, L.blobs + (size_t) H.slot_of[(size_t) x] * L.stride,
                                       n, cudaMemcpyDeviceToDevice, cst));
                else
                    CK(cudaMemcpyAsync(stage[b] + (size_t) x * L.stride, L.hblobs + (size_t) x * L.stride, n,
                                       cudaMemcpyHostToDevice, cst));
                x = y;
            }
        }
        CK(cudaEventRecord(ev_copy[b], cst));
    }
    const uint8_t* stream_take(int li) {
        if (stream_pos >= (int) stream_seq.size() || stream_seq[(size_t) stream_pos] != li) {
            std::fprintf(stderr, "tinystrata: the expert stream is out of step (layer %d)\n", li);
            std::exit(1);
        }
        const int b = stream_pos % stage_buffers;
        CK(cudaStreamWaitEvent(st, ev_copy[b], 0));
        return stage[b];
    }
    void stream_done() {
        const int b = stream_pos % stage_buffers;
        CK(cudaEventRecord(ev_used[b], st));
        if (stream_pos + stage_buffers < (int) stream_seq.size()) stream_kick(stream_pos + stage_buffers);
        ++stream_pos;
    }

    /// The GPU half of a hybrid MoE: the routing to the host, the resident experts' entries grouped and run.
    void moe_hybrid_gpu(const Layer& L, size_t li, int T, int32_t* prompt_counts) {
        const auto& g = m->g;
        const int N = (int) g.n_embd, Kp = (int) m->top_k;
        const int64_t n_ent = (int64_t) T * Kp;
        if (prompt_counts) {
            // All slots are present, but they can be permuted after a KV resize.
            // Keep grouping by slot below and preserve usage by original Expert ID.
            k_route_count<<<grid1(n_ent), kThreads, 0, st>>>(ids, (int) n_ent, prompt_counts + li * g.n_expert);
            hy_gpu += n_ent;
        } else
#if defined(STRATA_Q36_CPU_POOL) && !defined(__HIPCC__)
        if (recording_hybrid) {
            recorded_steps.push_back({li, T});
            strata::qwen35::hybrid_graph::publish(h, ids, graph_h_d, graph_ids_d, graph_flags_d,
                                                 (uint32_t) recorded_steps.size(), T, N, Kp, st);
            CK(cudaGetLastError());
        } else
#endif
        {
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
            route_publish_active = hybrid_publish_mode != 0 &&
                T <= strata::qwen35::hybrid_publish::kMaxRows;
            if (route_publish_active) {
                strata::qwen35::hybrid_publish::publish(h, ids, hy[li].slot_of_d,
                    h_h_publish, h_ids_publish, T, N, Kp, (int) g.n_expert,
                    hybrid_publish_mode == 2, st);
                CK(cudaGetLastError());
            } else
#endif
            {
                CK(cudaMemcpyAsync(h_ids, ids, (size_t) n_ent * 4, cudaMemcpyDeviceToHost, st));
                CK(cudaMemcpyAsync(h_h, h, (size_t) T * N * 4, cudaMemcpyDeviceToHost, st));
            }
            CK(cudaEventRecord(ev_route, st));
        }
        group_entries(L, hy[li].slot_of_d, T);
        if (!xq_post) quant(h, N, T, xq);   // the experts' and the shared expert's input
        K::native_expert_grouped(L.L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok,
                                 std::min<int64_t>(n_ent, g.n_expert), n_ent, xq, escr, eparts, st);
    }
    /// The CPU half: the entries without a slot on the pool (ggml-cpu's arithmetic for the layer's formats), their
    /// rows uploaded and merged into the entries' rows.
    void moe_hybrid_cpu(size_t li, int T, bool graph_service = false) {
#if defined(STRATA_Q36_CPU_POOL)
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        if (!graph_service && (T <= 0 || T > cpu_output_rows))
            throw std::out_of_range("hybrid CPU rows exceed the allocated result buffers");
#endif
        if (!graph_service) {
            cpu_compact_pending = false;
            mapped_cpu_output_pending = false;
        }
        namespace C = strata::kernels::cpu;
        const auto& g = m->g;
        const int N = (int) g.n_embd, Kp = (int) m->top_k;
        const int n_ent = T * Kp;
        Hy& H = hy[li];
        const Layer& L = layer_at((int) li);
#if !defined(__HIPCC__)
        if (recording_hybrid) {
            strata::qwen35::hybrid_graph::wait_and_merge(eparts, graph_cpu_d, graph_miss_d, graph_flags_d,
                                                       (uint32_t) recorded_steps.size(), n_ent, N, st);
            CK(cudaGetLastError());
            return;
        }
        const int32_t* host_ids = graph_service ? graph_ids : h_ids;
        const float* host_h = graph_service ? graph_h : h_h;
        int32_t* host_miss = graph_service ? graph_miss : h_miss;
        float* host_cpu = graph_service ? graph_cpu : cpu_out;
#else
        const int32_t* host_ids = h_ids;
        const float* host_h = h_h;
        int32_t* host_miss = h_miss;
        float* host_cpu = cpu_out;
#endif
        if (!graph_service) {
            cudaError_t status;
            do { status = cudaEventQuery(ev_route); } while (status == cudaErrorNotReady);
            CK(status);
        }
        const auto t0 = Clock::now();
        // the missed entries per expert (up to MAXT tokens per job)
        jobs.clear();
        std::vector<char> quantized((size_t) T, 0);
        int n_miss = 0;
        std::map<int, size_t> open;   // expert -> its job with room
        // A user may keep the original singleton GGML dot (MT_MIN > 1).
        // Lookup must not switch that arithmetic merely by grouping proposals.
        const bool singleton = (lookup_verifying || draft_compatibility) && C::native_gu_mt_min(H.fmt.gu_type) > 1;
        const bool defer = rows_deferred && li < m->layers.size();
        const bool compact = cpu_compact_enabled && !graph_service && !recording_hybrid &&
            fast_k && !verify_k && !clover_preview && T >= 1 && T <= 8 && N == 2048 && Kp == 8;
        if (defer) {
            if (row_ids.size() < m->layers.size()) row_ids.resize(m->layers.size());
            row_ids[li].assign(host_ids, host_ids + n_ent);
        }
        for (int e = 0; e < n_ent; ++e) {
            const int x = host_ids[e];
            if (!defer) count_expert(li, (size_t) x);
            const bool miss = H.slot_of[(size_t) x] < 0;
            host_miss[e] = compact ? (miss ? n_miss : -1) : int(miss);
            if (!miss) continue;
            const int result_row = compact ? n_miss : e;
            ++n_miss;
            const int t = e / Kp;
            if (!quantized[(size_t) t]) {
                C::native_quant_act(H.fmt, host_h + (size_t) t * N, acts + (size_t) t * C::kNativeActBytes);
                quantized[(size_t) t] = 1;
            }
            auto it = open.find(x);
            if (it == open.end() || jobs[it->second].nt == C::MAXT || singleton) {
                C::ExpertJobMulti j;
                j.blob = L.hblobs + (size_t) x * L.stride;
                jobs.push_back(j);
                it = open.insert_or_assign(x, jobs.size() - 1).first;
            }
            C::ExpertJobMulti& j = jobs[it->second];
            j.nact[j.nt] = acts + (size_t) t * C::kNativeActBytes;
            j.out[j.nt] = host_cpu + (size_t) result_row * N;
            ++j.nt;
        }
        hy_cpu += n_miss;
        hy_gpu += n_ent - n_miss;
        if (!graph_service && route_publish_active) {
            ++route_publish_calls;
            route_publish_rows += T;
            if (hybrid_publish_mode == 2)
                for (int t = 0; t < T; ++t) route_publish_skipped_rows += !quantized[(size_t) t];
        }
        if (n_miss == 0) return;
        pool->run_split_multi_native(H.fmt, jobs.data(), (int) jobs.size());
        hy_cpu_ms += ms_since(t0);
        if (graph_service) return; // the captured GPU wait/merge consumes mapped results
        const int rows = compact ? n_miss : n_ent;
        const bool mapped = compact && mapped_cpu_output_enabled;
        if (mapped) {
            strata::qwen35::hybrid_mapped_output::publish_host_writes();
            mapped_cpu_output_pending = true;
            ++mapped_cpu_output_calls;
            mapped_cpu_output_rows += rows;
            mapped_cpu_output_bytes += (unsigned long long) (rows * N + n_ent) * 4;
            // The combine is submitted only after the CPU pool has finished.
            // Before a later layer/request rewrites these host buffers, its
            // existing route event is completed on this same stream, therefore
            // every earlier combine reader has finished. No GPU spin is used.
        } else {
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
            CK(cudaMemcpyAsync(ecpu, cpu_out, (size_t) rows * N * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(d_miss, h_miss, (size_t) n_ent * 4, cudaMemcpyHostToDevice, st));
#else
            CK(strata::qwen35::hybrid_buffer_policy::upload(ecpu, d_miss, cpu_out, h_miss,
                cpu_output_rows, T, (size_t) rows, (size_t) Kp, (size_t) N, st));
#endif
        }
        if (compact) {
            cpu_compact_pending = true;
            cpu_compact_rows += n_miss;
            if (!mapped) cpu_compact_upload_bytes += (unsigned long long) (rows * N + n_ent) * 4;
            cpu_compact_unpacked_bytes += (unsigned long long) (n_ent * N + n_ent) * 4;
        } else k_merge_cpu<<<n_ent, kThreads, 0, st>>>(eparts, ecpu, d_miss, N);
#else
        (void) li;
        (void) T;
        (void) graph_service;
#endif
    }

    /// The slots to the experts the routing used most (the counts halved each time): at most max_swaps replacements
    /// over all layers, between forwards (the copies are on the engine's stream).
    void rebalance(int max_swaps) {
        static const bool off = std::getenv("STRATA_Q36_FIXED_SLOTS") != nullptr;   // the slots as placed (tests)
        if (!m->hybrid || off || warming) return;
        if (fair_rebalance && !fair_rebalance_reported) {
            std::fprintf(stderr, "tinystrata: Qwen fair cache rebalance active (rotating layers, all-layer aging)\n");
            fair_rebalance_reported = true;
        }
        const int64_t ne = m->g.n_expert;
        int left = max_swaps;
        strata::qwen35::cache_policy::LayerScan scan(hy.size(), fair_rebalance, rebalance_next_layer);
        size_t li = 0;
        while (scan.next(left, li)) {
            Hy& H = hy[li];
            const Layer& L = layer_at((int) li);
            const int S = L.n_slots;
            if (S <= 0 || S >= ne) continue;
            std::vector<int> order((size_t) ne);
            for (int x = 0; x < ne; ++x) order[(size_t) x] = x;
            std::sort(order.begin(), order.end(), [&](int a, int b) { return H.score[(size_t) a] > H.score[(size_t) b]; });
            // residents outside the top S, lowest score first: the slots to give away
            std::vector<int> victims;
            for (int s = 0; s < S; ++s) victims.push_back(s);
            std::sort(victims.begin(), victims.end(), [&](int a, int b) {
                return H.score[(size_t) H.exp_in_slot[(size_t) a]] < H.score[(size_t) H.exp_in_slot[(size_t) b]];
            });
            size_t vi = 0;
            bool changed = false;
            for (int i = 0; i < S && left > 0; ++i) {
                const int x = order[(size_t) i];
                if (H.slot_of[(size_t) x] >= 0) continue;
                while (vi < victims.size()) {
                    const int s = victims[vi];
                    const int y = H.exp_in_slot[(size_t) s];
                    if (H.score[(size_t) y] >= H.score[(size_t) x]) { vi = victims.size(); break; }
                    // y must not be in the top S itself
                    ++vi;
                    H.slot_of[(size_t) y] = -1;
                    H.slot_of[(size_t) x] = s;
                    H.exp_in_slot[(size_t) s] = x;
                    CK(cudaMemcpyAsync(L.blobs + (size_t) s * L.stride, L.hblobs + (size_t) x * L.stride, L.L.bytes,
                                       cudaMemcpyHostToDevice, st));
                    --left;
                    ++hy_swaps;
                    changed = true;
                    break;
                }
                if (vi >= victims.size()) break;
            }
            if (changed)
                CK(cudaMemcpyAsync(H.slot_of_d, H.slot_of.data(), (size_t) ne * 4, cudaMemcpyHostToDevice, st));
            if (!fair_rebalance) strata::qwen35::cache_policy::age(H.score);
        }
        // A spent swap budget must not leave later layers' prompt scores at a
        // different age. Keep all scores on the same timescale between calls.
        if (fair_rebalance)
            for (Hy& H : hy) strata::qwen35::cache_policy::age(H.score);
        CK(cudaStreamSynchronize(st));   // slot_of's host copy is pageable: the upload is done before it changes
    }

    size_t kv_mapped_bytes() const {
        if (!kv_grow) return kv_logical_bytes;
        size_t bytes = 0;
        for (const auto& p : kv_planes) bytes += p.range->mapped();
        return bytes;
    }
    std::vector<uint8_t> kv_mask(const KvPlane& p, int64_t rows) const {
        return p.range->mask((size_t) rows, (size_t) m->g.n_head_kv,
                             (size_t) ctx * p.row_bytes, p.row_bytes);
    }
    int64_t kv_target(int64_t end) const {
        return std::min<int64_t>(ctx, std::max<int64_t>(16384, (end + 8191) / 8192 * 8192));
    }
    // Every caller is outside graph capture/replay. Virtual addresses stay fixed
    // while the physical prefixes and the hybrid table change between launches.
    void ensure_kv(int64_t end) {
        if (!kv_grow || end <= kv_committed_rows) return;
        if (end > ctx) {
            std::fprintf(stderr, "tinystrata: KV growth exceeds logical context (%lld > %d)\n", (long long) end, ctx);
            std::exit(1);
        }
        const int64_t rows = kv_target(end);
        size_t more = 0;
        for (const auto& p : kv_planes) more += p.range->need(kv_mask(p, rows));
        CK(cudaDeviceSynchronize()); // includes prompt's copy stream and slot replacements
        size_t free = 0, total = 0;
        CK(resident_mem_info(&free, &total));
        if (kv_page_pool) {
            // Windows HIP need not report released VMM backing as newly free.
            // Lend owned live pages instead. Only genuinely fresh allocation
            // competes with free VRAM/headroom; a transfer adds no physical use.
            const size_t fresh = kv_page_pool->fresh_bytes(more);
            const size_t room = free > vram_reserve ? free - vram_reserve : 0;
            if (grow_hybrid && fresh > room) shrink_grow_cache(fresh - room);
        } else if (grow_hybrid && more + vram_reserve > free) {
            shrink_grow_cache(more + vram_reserve - free);
        }
        CK(resident_mem_info(&free, &total));
        const size_t fresh = kv_page_pool ? kv_page_pool->fresh_bytes(more) : more;
        const size_t fresh_room = kv_page_pool && grow_hybrid
                                      ? (free > vram_reserve ? free - vram_reserve : 0) : free;
        if (fresh > fresh_room) {
            std::fprintf(stderr, "tinystrata: KV cannot grow to %lld rows: %zu MiB fresh backing needed "
                                 "(%zu MiB mapped demand), %zu MiB available for fresh allocation\n",
                         (long long) rows, fresh >> 20, more >> 20, fresh_room >> 20);
            std::exit(1);
        }
        const size_t reused = more - fresh;
        for (const auto& p : kv_planes) if (!p.range->map(kv_mask(p, rows), st)) {
            std::fprintf(stderr, "tinystrata: mapping physical KV pages failed\n");
            std::exit(1);
        }
        CK(cudaStreamSynchronize(st)); // reused physical pages are zero before any graph reads them
        kv_committed_rows = rows;
        if (kv_page_pool)
            std::fprintf(stderr, "tinystrata: KV backing transfer: reused=%zu MiB fresh=%zu MiB spare=%zu MiB\n",
                         reused >> 20, fresh >> 20, kv_page_pool->bytes() >> 20);
        if (m->hybrid)
            std::fprintf(stderr, "tinystrata: KV grown to %lld/%d rows, %zu MiB physically committed\n",
                         (long long) rows, ctx, kv_mapped_bytes() >> 20);
        if (report_memory) { print_kv_info(); std::fflush(stdout); }
    }
    size_t shrink_grow_cache(size_t bytes, const char* purpose = "KV growth") {
        if (!grow_hybrid) return 0;
        CK(cudaDeviceSynchronize());
        size_t freed = 0;
        bool changed = true;
        while (freed < bytes && changed) {
            changed = false;
            for (size_t li = 0; li < expert_ranges.size() && freed < bytes; ++li) {
                auto& r = expert_ranges[li];
                Layer& L = const_cast<Layer&>(layer_at((int) li));
                Hy& H = hy[li];
                if (!r || L.n_slots <= 0) continue;
                changed = true;
                const int last = L.n_slots - 1;
                int cold = last;
                for (int s = 0; s < last; ++s)
                    if (H.score[(size_t) H.exp_in_slot[(size_t) s]] <
                        H.score[(size_t) H.exp_in_slot[(size_t) cold]]) cold = s;
                const int evicted = H.exp_in_slot[(size_t) cold];
                const int moved = H.exp_in_slot[(size_t) last];
                if (cold != last) {
                    CK(cudaMemcpyAsync(L.blobs + (size_t) cold * L.stride, L.blobs + (size_t) last * L.stride,
                                       L.L.bytes, cudaMemcpyDeviceToDevice, st));
                    H.slot_of[(size_t) moved] = cold;
                    H.exp_in_slot[(size_t) cold] = moved;
                }
                H.slot_of[(size_t) evicted] = -1;
                H.exp_in_slot.pop_back();
                --L.n_slots;
                // The old last expert is now the MMQ over-read tail. Preserve
                // the same zero padding as a newly allocated Expert arena.
                if (L.n_slots)
                    CK(cudaMemsetAsync(L.blobs + (size_t) L.n_slots * L.stride, 0, kMmqTail, st));
                CK(cudaMemcpyAsync(H.slot_of_d, H.slot_of.data(), H.slot_of.size() * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, st));
                CK(cudaStreamSynchronize(st)); // the moved blob must not be unmapped under its copy
                const size_t before = r->mapped();
                const size_t keep = L.n_slots ? (size_t) L.n_slots * L.stride + kMmqTail : 0;
                if (!r->trim(r->prefix(keep))) {
                    std::fprintf(stderr, "tinystrata: returning expert pages for KV failed\n");
                    std::exit(1);
                }
                freed += before - r->mapped();
            }
        }
        std::fprintf(stderr, "tinystrata: Expert cache returned %zu MiB for %s%s\n", freed >> 20, purpose,
                     kv_page_pool ? " (live backing retained for KV reuse)" : "");
        return freed;
    }
    bool native_stream_ready() const { return native_stream && (!stage_loan || stage_loan_active); }
    size_t loan_stage_bytes() const {
        const size_t gran = strata::qwen35::kv_grow::api().gran;
        return (size_t) stage_buffers * ((stage_buffer_bytes + gran - 1) / gran) * gran;
    }
    bool auto_stage_cache() const {
        return stage_loan && native_stream_auto && expert_auto && !use_mmq && !m->clover;
    }
    size_t loan_stage_mapped_bytes() const {
        size_t bytes = 0;
        for (const auto& range : loan_stage_ranges) if (range) bytes += range->mapped();
        return bytes;
    }
    size_t expert_mapped_bytes() const {
        size_t bytes = 0;
        for (const auto& r : expert_ranges) if (r) bytes += r->mapped();
        return bytes;
    }
    int expert_slot_count() const {
        int slots = 0;
        for (size_t li = 0; li < hy.size(); ++li) slots += layer_at((int) li).n_slots;
        return slots;
    }
    uint64_t expert_slot_fingerprint() const {
        uint64_t hash = 14695981039346656037ull;
        const auto add = [&](int value) {
            const uint32_t bits = (uint32_t) value;
            for (int j = 0; j < 4; ++j) { hash ^= (bits >> (8 * j)) & 255u; hash *= 1099511628211ull; }
        };
        for (size_t li = 0; li < hy.size(); ++li) {
            add(layer_at((int) li).n_slots);
            for (int value : hy[li].slot_of) add(value);
            for (int value : hy[li].exp_in_slot) add(value);
        }
        return hash;
    }
    // Stage buffers are never Graph operands. The Expert arenas and slot tables
    // retain their virtual addresses, just as when ensure_kv returns cache pages.
    bool finish_stage_loan() {
        if (stage_loan_snapshot.empty()) return true;
        CK(cudaDeviceSynchronize()); // includes the last main AND MTP stage readers and copy stream
        for (int b = 0; b < 2; ++b) {
            if (loan_stage_ranges[b] && !loan_stage_ranges[b]->trim(loan_stage_ranges[b]->prefix(0))) {
                std::fprintf(stderr, "tinystrata: returning stage-loan pages failed\n");
                std::exit(1);
            }
            stage[b] = nullptr;
        }
        stage_loan_active = false;

        size_t need = 0;
        for (size_t li = 0; li < stage_loan_snapshot.size(); ++li) {
            const Layer& L = layer_at((int) li);
            const int slots = stage_loan_snapshot[li].slots;
            const size_t keep = slots ? (size_t) slots * L.stride + kMmqTail : 0;
            need += expert_ranges[li]->need(expert_ranges[li]->prefix(keep));
        }
        size_t free = 0, total = 0;
        CK(resident_mem_info(&free, &total));
        bool mapped = need <= (free > vram_reserve ? free - vram_reserve : 0);
        if (mapped) {
            // Map every prefix before overwriting any surviving slot. Range::map
            // can fail after a partial map; the reduced cache stays valid then.
            for (size_t li = 0; li < stage_loan_snapshot.size(); ++li) {
                const Layer& L = layer_at((int) li);
                const int slots = stage_loan_snapshot[li].slots;
                const size_t keep = slots ? (size_t) slots * L.stride + kMmqTail : 0;
                if (!expert_ranges[li]->map(expert_ranges[li]->prefix(keep), st)) { mapped = false; break; }
            }
        }
        if (!mapped) {
            // External VRAM pressure can consume the pages while they are lent.
            // Roll back only newly mapped pages; keep the valid compacted cache
            // and its tables. Never retry within the current request.
            (void) cudaGetLastError();
            CK(cudaDeviceSynchronize());
            for (size_t li = 0; li < expert_ranges.size(); ++li) {
                const Layer& L = layer_at((int) li);
                const size_t keep = L.n_slots ? (size_t) L.n_slots * L.stride + kMmqTail : 0;
                if (!expert_ranges[li]->trim(expert_ranges[li]->prefix(keep))) {
                    std::fprintf(stderr, "tinystrata: rolling back a stage-loan cache map failed\n");
                    std::exit(1);
                }
            }
            stage_loan_failed = true;
            stage_cache_reduced = auto_stage_cache();
            stage_loan_snapshot.clear();
            std::fprintf(stderr, "tinystrata: stage loan could not restore its full cache under VRAM pressure; "
                                 "keeping %d valid slots and %s (CPU/GPU fallback, "
                                 "need=%zu MiB free=%zu MiB reserve=%zu MiB)\n",
                         expert_slot_count(), stage_cache_reduced ? "deferring loans until the next request"
                                                                  : "disabling further loans",
                         need >> 20, free >> 20, vram_reserve >> 20);
            return false;
        }

        size_t reloaded = 0;
        for (size_t li = 0; li < stage_loan_snapshot.size(); ++li) {
            Layer& L = const_cast<Layer&>(layer_at((int) li));
            Hy& H = hy[li];
            const StageLoanLayer& saved = stage_loan_snapshot[li];
            for (int slot = 0; slot < saved.slots; ++slot) {
                const int expert = saved.exp_in_slot[(size_t) slot];
                if (slot < L.n_slots && H.exp_in_slot[(size_t) slot] == expert) continue;
                CK(cudaMemcpyAsync(L.blobs + (size_t) slot * L.stride, L.hblobs + (size_t) expert * L.stride,
                                   L.L.bytes, cudaMemcpyHostToDevice, st));
                reloaded += L.L.bytes;
            }
            if (saved.slots) CK(cudaMemsetAsync(L.blobs + (size_t) saved.slots * L.stride, 0, kMmqTail, st));
            CK(cudaMemcpyAsync(H.slot_of_d, saved.slot_of.data(), saved.slot_of.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice, st));
            L.n_slots = saved.slots;
            H.slot_of = saved.slot_of;
            H.exp_in_slot = saved.exp_in_slot;
            // Routing counts accumulated during the prompt remain current.
        }
        CK(cudaStreamSynchronize(st));
        const bool tables_checked = std::getenv("STRATA_Q36_FIXED_SLOTS") != nullptr;
        if (tables_checked) {
            // The fixed-slot validation route checks the actual device tables,
            // not just the host snapshot that was assigned above.
            std::vector<std::vector<int>> actual(hy.size());
            for (size_t li = 0; li < hy.size(); ++li) {
                actual[li].resize(hy[li].slot_of.size());
                CK(cudaMemcpyAsync(actual[li].data(), hy[li].slot_of_d, actual[li].size() * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, st));
            }
            CK(cudaStreamSynchronize(st));
            for (size_t li = 0; li < hy.size(); ++li) if (actual[li] != stage_loan_snapshot[li].slot_of) {
                std::fprintf(stderr, "tinystrata: stage loan restored an incorrect device slot table\n");
                std::exit(1);
            }
        }
        const uint64_t after = expert_slot_fingerprint();
        const size_t mapped_after = expert_mapped_bytes();
        if (after != stage_loan_fingerprint_before || mapped_after != stage_loan_mapped_before) {
            std::fprintf(stderr, "tinystrata: stage loan did not restore its original cache layout\n");
            std::exit(1);
        }
        std::fprintf(stderr, "tinystrata: stage loan restored %d slots, %zu MiB cache, mapping=%016llx "
                             "exact=1 device_tables_checked=%d reloaded=%zu MiB cache_bytes=%zu\n",
                     expert_slot_count(), mapped_after >> 20, (unsigned long long) after,
                     tables_checked ? 1 : 0, reloaded >> 20, mapped_after);
        stage_loan_snapshot.clear();
        return true;
    }
    bool try_stage_loan() {
        if (!stage_loan || stage_loan_failed || stage_loan_active) return stage_loan_active;
        ++stage_loan_attempts;
        CK(cudaDeviceSynchronize());
        size_t free = 0, total = 0;
        CK(resident_mem_info(&free, &total));
        if (stage_loan_preflight && free < vram_reserve) {
            std::fprintf(stderr, "tinystrata: stage loan preflight skipped (free_bytes=%zu reserve_bytes=%zu)\n",
                         free, vram_reserve);
            return false;
        }
        if (auto_stage_cache()) {
            // Account for pressure that appeared after initial Expert sizing.
            // Only the pages borrowed *after* this adjustment can be returned.
            const auto plan = strata::qwen35::hybrid_buffer_policy::plan_stage(
                free, vram_reserve, expert_mapped_bytes(), stage_loan_budget,
                loan_stage_bytes() / stage_buffers, stage_buffers, stage_buffers_requested == 0);
            if (!plan.buffers) return false; // not even a single layer fits; do not evict anything
            if (plan.buffers != stage_buffers) {
                stage_buffers = plan.buffers;
                ++stage_single_fallbacks;
            }
            if (plan.rebase) {
                shrink_grow_cache(plan.rebase, "native staging reserve");
                stage_cache_reduced = true;
                CK(resident_mem_info(&free, &total));
                if (free < vram_reserve) return false;
            }
        }
        if (stage_buffers == 1) ++stage_loan_single_attempts;
        else ++stage_loan_pair_attempts;
        std::vector<StageLoanLayer> snapshot;
        snapshot.reserve(hy.size());
        for (size_t li = 0; li < hy.size(); ++li)
            snapshot.push_back({layer_at((int) li).n_slots, hy[li].slot_of, hy[li].exp_in_slot});
        stage_loan_snapshot.swap(snapshot);
        stage_loan_mapped_before = expert_mapped_bytes();
        stage_loan_fingerprint_before = expert_slot_fingerprint();
        const int slots_before = expert_slot_count();
        const size_t pair = loan_stage_bytes();
        const size_t for_free = pair + vram_reserve > free ? pair + vram_reserve - free : 0;
        const size_t for_budget = stage_loan_mapped_before + pair > stage_loan_budget
                                     ? stage_loan_mapped_before + pair - stage_loan_budget : 0;
        const size_t give = std::max(for_free, for_budget);
        if (give) shrink_grow_cache(give, "temporary native staging");
        CK(resident_mem_info(&free, &total));
        const char* failed_step = "precheck";
        int failed_buffer = -1;
        bool ok = pair + vram_reserve <= free && expert_mapped_bytes() + pair <= stage_loan_budget;
        if (ok) {
            failed_step = "mapping";
            for (int b = 0; b < stage_buffers; ++b) {
                if (!loan_stage_ranges[b]) loan_stage_ranges[b] = std::make_unique<strata::qwen35::kv_grow::Range>();
                auto& range = *loan_stage_ranges[b];
                if ((!range.base() && !range.reserve(stage_buffer_bytes)) ||
                    !range.map(range.prefix(stage_buffer_bytes), st)) { ok = false; failed_buffer = b; break; }
                stage[b] = (uint8_t*) range.base();
                CK(cudaEventRecord(ev_used[b], st));
            }
        }
        if (ok) {
            failed_step = "postmap";
            CK(cudaStreamSynchronize(st));
            CK(resident_mem_info(&free, &total));
            ok = free >= vram_reserve && loan_stage_mapped_bytes() == pair &&
                 expert_mapped_bytes() + loan_stage_mapped_bytes() <= stage_loan_budget;
        }
        if (!ok) {
            (void) cudaGetLastError();
            const size_t failed_cache = expert_mapped_bytes(), failed_stage = loan_stage_mapped_bytes();
            size_t observed_free = 0, observed_total = 0;
            const auto observed_status = resident_mem_info(&observed_free, &observed_total);
            finish_stage_loan();
            std::fprintf(stderr, "tinystrata: stage loan attempt unavailable "
                                 "(step=%s buffer=%d guard_free_bytes=%zu observed_free_bytes=%zu observed_free_valid=%d "
                                 "reserve_bytes=%zu pair_bytes=%zu cache_bytes=%zu stage_bytes=%zu budget_bytes=%zu "
                                 "buffers=%d)\n",
                         failed_step, failed_buffer, free, observed_free, observed_status == cudaSuccess ? 1 : 0,
                         vram_reserve, pair, failed_cache, failed_stage, stage_loan_budget, stage_buffers);
            return false;
        }
        stage_loan_active = true;
        ++stage_loan_successes;
        std::fprintf(stderr, "tinystrata: stage loan borrowed %zu MiB for %zu MiB staging, slots %d -> %d, "
                             "mapping=%016llx budget=%zu MiB cache_bytes=%zu stage_bytes=%zu budget_bytes=%zu "
                             "cache_before_bytes=%zu buffers=%d\n",
                     (stage_loan_mapped_before - expert_mapped_bytes()) >> 20, pair >> 20,
                     slots_before, expert_slot_count(), (unsigned long long) stage_loan_fingerprint_before,
                     stage_loan_budget >> 20, expert_mapped_bytes(), loan_stage_mapped_bytes(), stage_loan_budget,
                     stage_loan_mapped_before, stage_buffers);
        return true;
    }
    bool begin_stage_loan() {
        if (!stage_loan || stage_loan_failed || stage_loan_active) return stage_loan_active;
        // Retry the preferred count at a prompt boundary, never mid-forward.
        stage_buffers = stage_buffers_preferred;
        if (try_stage_loan()) return true;
        std::fprintf(stderr, "tinystrata: optional stage loan unavailable; this prompt uses the CPU/GPU path\n");
        return false;
    }
    void refill_expert_cache(size_t room) {
        for (size_t li = 0; li < expert_ranges.size(); ++li) {
            auto& r = expert_ranges[li];
            if (!r) continue;
            Layer& L = const_cast<Layer&>(layer_at((int) li));
            Hy& H = hy[li];
            bool changed = false;
            while (L.n_slots < grow_max_slots[li]) {
                const auto want = r->prefix((size_t) (L.n_slots + 1) * L.stride + kMmqTail);
                const size_t need = r->need(want);
                const size_t fresh = kv_page_pool ? kv_page_pool->fresh_bytes(need) : need;
                if (fresh > room) break;
                int best = -1;
                for (int e = 0; e < (int) H.slot_of.size(); ++e)
                    if (H.slot_of[(size_t) e] < 0 && (best < 0 || H.score[(size_t) e] > H.score[(size_t) best])) best = e;
                if (best < 0) break;
                if (!r->map(want, st)) {
                    if (kv_page_pool) {
                        room -= fresh; // pooled backing may already own some fresh pages
                    } else {
                        // A failed map may have extended the prefix. A later
                        // loan must never snapshot unassigned trailing pages.
                        (void) cudaGetLastError();
                        CK(cudaStreamSynchronize(st));
                        const size_t keep = L.n_slots ? (size_t) L.n_slots * L.stride + kMmqTail : 0;
                        if (!r->trim(r->prefix(keep))) {
                            std::fprintf(stderr, "tinystrata: rolling back an Expert refill failed\n");
                            std::exit(1);
                        }
                        room = 0;
                    }
                    break;
                }
                room -= fresh;
                const int slot = L.n_slots++;
                CK(cudaMemcpyAsync(L.blobs + (size_t) slot * L.stride, L.hblobs + (size_t) best * L.stride,
                                   L.L.bytes, cudaMemcpyHostToDevice, st));
                H.exp_in_slot.push_back(best);
                H.slot_of[(size_t) best] = slot;
                changed = true;
            }
            if (changed) {
                CK(cudaMemsetAsync(L.blobs + (size_t) L.n_slots * L.stride, 0, kMmqTail, st));
                CK(cudaMemcpyAsync(H.slot_of_d, H.slot_of.data(), H.slot_of.size() * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, st));
            }
        }
        CK(cudaStreamSynchronize(st));
    }
    // A failed restore leaves only valid compact slots. At the next request
    // boundary, recheck physical headroom even if KV did not shrink. A turn
    // checkpoint can split one request into two process() calls.
    void recover_stage_cache() {
        if (!stage_cache_reduced) return;
        CK(cudaDeviceSynchronize());
        size_t free = 0, total = 0;
        CK(resident_mem_info(&free, &total));
        // Even below the reserve, the next plan may safely reclaim enough
        // pages for one buffer. Do not refill until spare memory reappears.
        const size_t room = free > vram_reserve ? free - vram_reserve : 0;
        constexpr size_t slack = strata::qwen35::hybrid_buffer_policy::loan_headroom;
        if (room > slack) refill_expert_cache(room - slack);
        if (stage_loan_failed)
            std::fprintf(stderr, "tinystrata: rechecking stage loans with %d valid slots at request boundary\n",
                         expert_slot_count());
        stage_loan_failed = false;
        stage_cache_reduced = false;
        for (size_t li = 0; li < grow_max_slots.size(); ++li)
            if (layer_at((int) li).n_slots < grow_max_slots[li]) stage_cache_reduced = true;
    }
    // A fresh request has discarded the previous sequence, so KV pages beyond
    // its prompt can return to the hottest missing experts. No history goes to RAM.
    void trim_kv_for_request(int64_t end) {
        if (!kv_grow || !grow_hybrid) return;
        const int64_t rows = kv_target(end);
        if (rows >= kv_committed_rows) return;
        CK(cudaDeviceSynchronize());
        const size_t before = kv_mapped_bytes();
        for (const auto& p : kv_planes) if (!p.range->trim(kv_mask(p, rows))) {
            std::fprintf(stderr, "tinystrata: trimming unused KV pages failed\n");
            std::exit(1);
        }
        kv_committed_rows = rows;
        size_t free = 0, total = 0;
        CK(resident_mem_info(&free, &total));
        if (!stage_cache_reduced) refill_expert_cache(free > vram_reserve ? free - vram_reserve : 0);
        std::fprintf(stderr, "tinystrata: KV trimmed to %lld/%d rows, %zu MiB returned to Expert cache\n",
                     (long long) rows, ctx, (before - kv_mapped_bytes()) >> 20);
        if (report_memory) { print_kv_info(); std::fflush(stdout); }
    }
    int total_experts() const {
        // Count the same loaded layers as place_experts/cache slots, including
        // the MTP block even when its experts are only partly resident on GPU.
        return (int) m->g.n_expert * ((int) m->layers.size() + (m->has_mtp ? 1 : 0));
    }
    void print_kv_info() const {
        size_t bytes = 0, arena = 0;
        int slots = 0;
        const auto add = [&](const Layer& L) {
            slots += L.n_slots;
            bytes += (size_t) L.n_slots * L.stride;
            if (L.n_slots) arena += (size_t) L.n_slots * L.stride + kMmqTail;
        };
        for (const Layer& L : m->layers) add(L);
        if (m->has_mtp) add(m->mtp);
        std::printf("INFO kv_grow=%d kv_logical_bytes=%zu kv_mapped_bytes=%zu kv_committed_rows=%lld "
                    "expert_slots=%d expert_total=%d expert_cache_bytes=%zu expert_cache_mib=%zu expert_arena_bytes=%zu\n",
                    kv_grow ? 1 : 0, kv_logical_bytes, kv_mapped_bytes(), (long long) kv_committed_rows,
                    slots, total_experts(), bytes, bytes >> 20, arena);
        if (kv_page_pool) std::printf("INFO hip_vmm_spare_bytes=%zu\n", kv_page_pool->bytes());
        if (q8_pair_enabled) std::printf("INFO q36_q8_pair_dispatches=%lld\n", q8_pair_dispatches);
        if (gdn_chain_enabled) std::printf("INFO q36_gdn_chain_dispatches=%lld\n", gdn_chain_dispatches);
        std::printf("INFO q36_hybrid_cpu_entries=%lld q36_hybrid_gpu_entries=%lld q36_hybrid_swaps=%lld "
                    "q36_slot_fingerprint=0x%016llx\n", hy_cpu, hy_gpu, hy_swaps,
                    (unsigned long long) expert_slot_fingerprint());
        std::printf("INFO q36_route_publish_mode=%d q36_route_publish_calls=%lld "
                    "q36_route_publish_rows=%lld q36_route_publish_skipped_rows=%lld\n",
                    hybrid_publish_mode, route_publish_calls, route_publish_rows, route_publish_skipped_rows);
        std::printf("INFO clover_gqa_heads=%d clover_gqa_auto=%d clover_gqa_min_prefix=%d "
                    "clover_gqa_head_calls=%lld clover_gqa_effective_calls=%lld "
                    "clover_gqa_graph_launches=%lld clover_gqa_graph_invalidations=%lld\n", clover_gqa_heads,
                    clover_gqa_auto ? 1 : 0, clover_gqa_min_prefix, clover_gqa_head_calls,
                    clover_gqa_effective_calls, clover_gqa_graph_launches,
                    clover_gqa_graph_invalidations);
        std::printf("INFO q36_mapped_cpu_output_auto=%d q36_mapped_cpu_output_requested=%d q36_mapped_cpu_output=%d "
                    "q36_mapped_cpu_output_calls=%lld q36_mapped_cpu_output_rows=%lld "
                    "q36_mapped_cpu_output_bytes=%llu\n", mapped_cpu_output_auto ? 1 : 0, mapped_cpu_output_requested ? 1 : 0,
                    mapped_cpu_output_enabled ? 1 : 0, mapped_cpu_output_calls, mapped_cpu_output_rows,
                    mapped_cpu_output_bytes);
        std::printf("INFO q36_stage_loan_requested=%d q36_stage_loan=%d q36_stage_loan_active=%d "
                    "q36_stage_loan_failed=%d q36_stage_loan_attempts=%llu q36_stage_loan_successes=%llu\n",
                    stage_loan_requested ? 1 : 0, stage_loan ? 1 : 0, stage_loan_active ? 1 : 0,
                    stage_loan_failed ? 1 : 0, stage_loan_attempts, stage_loan_successes);
        std::printf("INFO q36_stage_buffers_requested=%d q36_stage_buffers=%d q36_stage_buffers_active=%d "
                    "q36_stage_buffer_bytes=%zu q36_stage_allocated_bytes=%zu "
                    "q36_stage_single_fallbacks=%llu q36_stage_loan_pair_attempts=%llu "
                    "q36_stage_loan_single_attempts=%llu\n", stage_buffers_requested, stage_buffers,
                    stage_loan ? (stage_loan_active ? stage_buffers : 0) : (stage[0] ? stage_buffers : 0),
                    stage_buffer_bytes, stage_loan ? loan_stage_mapped_bytes() :
                        (stage[0] ? (size_t) stage_buffers * stage_buffer_bytes : 0),
                    stage_single_fallbacks, stage_loan_pair_attempts, stage_loan_single_attempts);
        std::printf("INFO q36_cpu_compact=%d q36_cpu_compact_calls=%lld q36_cpu_compact_rows=%lld "
                    "q36_cpu_compact_upload_bytes=%llu q36_cpu_compact_unpacked_bytes=%llu "
                    "q36_cpu_compact_merges_avoided=%lld\n", cpu_compact_enabled ? 1 : 0, cpu_compact_calls,
                    cpu_compact_rows, cpu_compact_upload_bytes, cpu_compact_unpacked_bytes, cpu_compact_merges_avoided);
        std::printf("INFO q36_expert_profile=%d q36_expert_profile_loaded=%d q36_expert_profile_applied=%llu "
                    "q36_expert_profile_saves=%llu q36_expert_profile_save_ms=%.3f "
                    "q36_expert_topic=%d q36_expert_topic_seeds=%llu q36_expert_topic_new=%llu "
                    "q36_expert_prompt_read=%llu q36_expert_prompt_entries=%llu\n",
                    expert_profile_path.empty() ? 0 : 1, expert_profile_loaded ? 1 : 0, expert_profile_applied,
                    expert_profile_saves, expert_profile_save_ms, expert_topic ? 1 : 0, expert_topic_seeds, expert_topic_new,
                    expert_prompt_read, expert_prompt_entries);
    }

    void allocate_att_scores(size_t floats) {
        kAttScoreFloats = floats;
        att_s = dalloc(floats);
        att_p16 = dalloc_t<__half>(floats);
    }
    void shrink_att(size_t floats) {
        if (tiled_prompt()) return;
        CK(cudaDeviceSynchronize());
        CK(cudaFree(att_s));
        CK(cudaFree(att_p16));
        allocate_att_scores(floats);
        CK(cudaDeviceSynchronize());
    }
    void reset_graphs() {
        for (cudaGraphExec_t* g : {&g1, &gm1})
            if (*g) { CK(cudaGraphExecDestroy(*g)); *g = nullptr; }
        for (auto& g : gv)
            if (g) { CK(cudaGraphExecDestroy(g)); g = nullptr; }
        graph_steps.clear();
        clover_gqa_graph_nodes.clear();
        clover_gqa_graph_variant = -1;
    }

    // CUDA only. Keep eager buffers and the HIP path available if mapping fails.
    bool init_hybrid_graph() {
#if defined(STRATA_Q36_CPU_POOL) && !defined(__HIPCC__)
        const size_t N = (size_t) m->g.n_embd, Kp = (size_t) m->top_k;
        auto mapped = [](void** host, void** device, size_t bytes) {
            if (cudaHostAlloc(host, bytes, cudaHostAllocMapped) != cudaSuccess) return false;
            return cudaHostGetDevicePointer(device, *host, 0) == cudaSuccess;
        };
        const bool ok = mapped((void**) &graph_flags, (void**) &graph_flags_d, sizeof(*graph_flags)) &&
                        mapped((void**) &graph_h, (void**) &graph_h_d, verify_capacity * N * sizeof(float)) &&
                        mapped((void**) &graph_ids, (void**) &graph_ids_d, verify_capacity * Kp * sizeof(int32_t)) &&
                        mapped((void**) &graph_cpu, (void**) &graph_cpu_d, verify_capacity * Kp * N * sizeof(float)) &&
                        mapped((void**) &graph_miss, (void**) &graph_miss_d, verify_capacity * Kp * sizeof(int32_t));
        if (!ok) {
            cudaGetLastError();
            for (void* p : {(void*) graph_flags, (void*) graph_h, (void*) graph_ids, (void*) graph_cpu, (void*) graph_miss})
                if (p) cudaFreeHost(p);
            graph_flags = graph_flags_d = nullptr;
            graph_h = graph_h_d = graph_cpu = graph_cpu_d = nullptr;
            graph_ids = graph_ids_d = graph_miss = graph_miss_d = nullptr;
            std::fprintf(stderr, "tinystrata: hybrid Graph mapping unavailable; keeping eager CPU/GPU execution\n");
            return false;
        }
        int device = 0;
        CK(cudaGetDevice(&device));
        graph_launcher = std::make_unique<strata::qwen35::hybrid_graph::Launcher>(device);
        std::fprintf(stderr, "tinystrata: hybrid CUDA Graph enabled (mapped CPU handoff, persistent launch worker)\n");
        return true;
#else
        std::fprintf(stderr, "tinystrata: hybrid Graph is currently CUDA-only; keeping eager CPU/GPU execution\n");
        return false;
#endif
    }

#if defined(STRATA_Q36_CPU_POOL) && !defined(__HIPCC__)
    static void publish_host_done(volatile uint32_t* target, uint32_t value) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
#if defined(_M_X64) || defined(__x86_64__) || defined(__i386__)
        _mm_sfence();
#endif
        *target = value;
    }
    [[noreturn]] void fail_hybrid_graph(const char* reason) {
        // Release both current and future wait nodes before ending the process.
        publish_host_done(&graph_flags->abort, 1);
        publish_host_done(&graph_flags->done, UINT32_MAX);
        const auto deadline = Clock::now() + std::chrono::seconds(5);
        bool drained = false;
        while (Clock::now() < deadline) {
            if (!graph_launcher->pending()) {
                const cudaError_t q = cudaStreamQuery(st);
                if (q != cudaErrorNotReady) { drained = true; break; }
            }
            std::this_thread::yield();
        }
        std::fprintf(stderr, "tinystrata: hybrid Graph failed: %s; GPU waits %s\n", reason,
                     drained ? "released" : "release timed out");
        std::exit(1);
    }
    void run_hybrid_graph(cudaGraphExec_t gx, const std::vector<HybridStep>& steps) {
        // Prior hybrid replay drained the stream, so these staging words are free.
        graph_flags->ready = graph_flags->done = graph_flags->abort = 0;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        graph_launcher->start(gx, st);
        for (size_t i = 0; i < steps.size(); ++i) {
            const uint32_t want = (uint32_t) i + 1;
            const auto start = Clock::now();
            auto queried = start;
            unsigned spins = 0;
            while (*(volatile uint32_t*) &graph_flags->ready < want) {
#if defined(_M_X64) || defined(__x86_64__) || defined(__i386__)
                _mm_pause();
#else
                std::this_thread::yield();
#endif
                if ((++spins & 1023u) != 0) continue;
                const auto now = Clock::now();
                if (now - start > std::chrono::seconds(20)) fail_hybrid_graph("CPU notification timeout");
                if (now - queried > std::chrono::milliseconds(2) && !graph_launcher->pending()) {
                    queried = now;
                    if (graph_launcher->status() != cudaSuccess) fail_hybrid_graph("launch error");
                    const auto q = cudaStreamQuery(st);
                    if (q != cudaErrorNotReady && *(volatile uint32_t*) &graph_flags->ready < want)
                        fail_hybrid_graph(q == cudaSuccess ? "Graph ended before CPU notification" : cudaGetErrorString(q));
                }
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);
            try { moe_hybrid_cpu(steps[i].layer, steps[i].rows, true); }
            catch (const std::exception& e) { fail_hybrid_graph(e.what()); }
            // Also required for a layer with zero CPU misses.
            publish_host_done(&graph_flags->done, want);
        }
        if (graph_launcher->finish() != cudaSuccess) fail_hybrid_graph("launch error after CPU service");
        const auto error = cudaStreamSynchronize(st);
        if (error != cudaSuccess) fail_hybrid_graph(cudaGetErrorString(error));
    }
#endif

    template <class F> void graph_run(cudaGraphExec_t& gx, F body, int rows = 1) {
        if (!use_graph) { body(); return; }
        if (hybrid_graph && (rows > kVerify || rows > hybrid_t)) { body(); return; }
        if (clover_gqa_heads) {
            // GQA eligibility uses a host-side prefix threshold. Cached g1/gv
            // graphs otherwise retain the first sequence's choice forever.
            // Invalidate once when changing class, including long -> short
            // after prefix replacement; ordinary replays keep the same cache.
            const int variant = pos >= clover_gqa_min_prefix ? 1 : 0;
            if (clover_gqa_graph_variant >= 0 && clover_gqa_graph_variant != variant) {
                CK(cudaStreamSynchronize(st));
                reset_graphs();
                ++clover_gqa_graph_invalidations;
            }
            clover_gqa_graph_variant = variant;
        }
        if (!gx) {
            cudaGraph_t graph = nullptr;
            recorded_steps.clear();
            recording_hybrid = hybrid_graph;
            const auto gqa_before = clover_gqa_head_calls;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            body();
            CK(cudaStreamEndCapture(st, &graph));
            recording_hybrid = false;
            CK(cudaGraphInstantiate(&gx, graph, 0));
            CK(cudaGraphDestroy(graph));
            if (!recorded_steps.empty()) graph_steps[gx] = recorded_steps;
            if (const auto nodes = clover_gqa_head_calls - gqa_before; nodes > 0) {
                clover_gqa_graph_nodes[gx] = nodes;
                // Capture enqueues no GPU work; only subsequent graph launches
                // count toward effective kernel dispatches below.
                clover_gqa_effective_calls -= nodes;
            }
            std::fprintf(stderr, "tinystrata: captured GPU graph\n");
        }
#if defined(STRATA_Q36_CPU_POOL) && !defined(__HIPCC__)
        const auto service = graph_steps.find(gx);
        if (service != graph_steps.end()) { run_hybrid_graph(gx, service->second); return; }
#endif
        CK(cudaGraphLaunch(gx, st));
        if (clover_gqa_heads) {
            const auto it = clover_gqa_graph_nodes.find(gx);
            if (it != clover_gqa_graph_nodes.end()) {
                clover_gqa_effective_calls += it->second;
                ++clover_gqa_graph_launches;
            }
        }
    }

    /// The tokens at the current position: a prompt in chunks (eager), one token from the decode graph.  The last
    /// token's logits stay in `logits` (its greedy pick in `pick`), hlast its normed hidden.  With the MTP block the
    /// prompt also runs through it (its K / V for every position: row q reads h_{q-1} and token q).
    template <class F> int64_t process(const int32_t* toks, int64_t n, F on_chunk, bool sync_mtp = false,
                                       bool need_head = true, const std::atomic<bool>* cancel = nullptr,
                                       bool clover_causal_decode = false) {
        if (n <= 0 || (cancel && cancel->load())) return 0;
        ensure_kv(std::min<int64_t>(ctx, pos + n + 64));
        const int N = (int) m->g.n_embd;
        const bool sampled_request = sync_mtp;
        // A resumed sampled request may append just one token to a previous
        // verify window. Repair its accepted drafts before hmain is replaced.
        // Ordinary decode (without a cancellation pointer) retains its existing operations.
        // A cancellable read can become a reusable checkpoint after any whole
        // chunk, including one row. Fill its MTP prefix before replacing hlast.
        sync_mtp = sync_mtp || mtp_sampled_pending || cancel != nullptr;
        if (sync_mtp && m->has_mtp && mtp_d > 0 && !mtp_pending.empty()) {
            CK(cudaStreamSynchronize(st));
            const int T = (int) mtp_pending.size();
            for (int i = 0; i < T; ++i) hpin[16 + i] = mtp_pending[(size_t) i];
            hpin[1] = (int32_t) (pos - T);
            CK(cudaMemcpyAsync(tok_m, hpin + 16, (size_t) T * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(pos0_m, hpin + 1, 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(mtp_seed(), hmain, (size_t) T * N * 4, cudaMemcpyDeviceToDevice, st));
            {
                // Repair belongs to the accepted old prefix, not this prompt.
                struct RestoreCollection {
                    bool& flag; bool previous;
                    ~RestoreCollection() { flag = previous; }
                } restore{expert_prompt_active, expert_prompt_active};
                expert_prompt_active = false;
                forward_mtp(T, pos - T, mtp_seed(), false, false);
            }
            CK(cudaStreamSynchronize(st));
        }
        mtp_pending.clear();
        // Keep the next prefix extension synchronized even when this sampled
        // request emits only one token and never opens a verify window.
        mtp_sampled_pending = sampled_request;
        if (n == 1) {
            CK(cudaStreamSynchronize(st));   // the pinned staging is free again
            hpin[0] = toks[0];
            hpin[1] = (int32_t) pos;
            CK(cudaMemcpyAsync(tok, hpin, 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(pos0, hpin + 1, 4, cudaMemcpyHostToDevice, st));
            rows_deferred = true;
            // Do not reuse the ordinary decode graph for a no-head prefill:
            // the following causal request may need its vocabulary logits.
            if (need_head) graph_run(g1, [&] { forward(1, pos, 1, use_graph, false, clover_causal_decode); });
            else forward(1, pos, 0, false, false);
            rows_deferred = false;
            if (sync_mtp && m->has_mtp && mtp_d > 0) {
                // hlast still belongs to the previous position here. Filling
                // this MTP KV row after replacing it would use the wrong seed.
                CK(cudaMemcpyAsync(mtp_seed(), hlast, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(tok_m, tok, 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(pos0_m, pos0, 4, cudaMemcpyDeviceToDevice, st));
                forward_mtp(1, pos, mtp_seed(), false, false);
            }
            CK(cudaMemcpyAsync(hlast, hmain, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
            pos += 1;
            after_rows(1);
            if (cancel) CK(cudaStreamSynchronize(st));
            on_chunk(1);
            return 1;
        }
        struct ScopedStageLoan {
            Engine& engine;
            bool tried = false;
            ~ScopedStageLoan() { engine.finish_stage_loan(); }
            bool prepare(int rows) {
                bool small_auto_native = false;
                bool resident = false;
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
                // A complete layer transfer is not amortized by a short prompt.
                // Only the automatic CUDA Qwen route uses this threshold;
                // explicit streaming/Expert budgets retain their chosen path.
                // ensure_kv() has already adjusted the live mapping. Only skip a
                // loan if every layer (including MTP) still has all its slots.
                // Never latch residency across requests or a KV resize.
                if (engine.native_stream && engine.auto_stage_cache()) {
                    resident = rows >= 512 && engine.resident_prefill_auto && !engine.stage_loan_active &&
                               engine.expert_slot_count() == engine.total_experts();
                    small_auto_native = rows < 512 || resident;
                }
#endif
                if (rows <= engine.hybrid_t || small_auto_native) {
                    if (engine.stage_loan_active)
                        std::fprintf(stderr, "tinystrata: returning stage loan before %d-row tail at position %lld\n",
                                     rows, (long long) engine.pos);
                    engine.finish_stage_loan();
                }
                else if (!tried) { tried = true; engine.begin_stage_loan(); }
                return resident && engine.resident_chunk_done;
            }
        } loan{*this};
        int64_t consumed = 0;
        for (int64_t i = 0; i < n; i += tmax) {
            if (cancel && cancel->load()) break;
            const int T = (int) std::min<int64_t>(tmax, n - i);
            const bool resident = loan.prepare(T);
            CK(cudaStreamSynchronize(st));
            // On a fully resident Blackwell chunk the CPU has no Expert results
            // to upload. Reuse its idle device buffer for one histogram per
            // executed layer and read them at the existing chunk boundary.
            const bool run_mtp = m->has_mtp && mtp_d > 0;
            const size_t layers = m->layers.size() + (run_mtp ? 1 : 0);
            const size_t ne = (size_t) m->g.n_expert;
            const size_t count_bytes = layers * ne * sizeof(int32_t);
            int32_t* counts = nullptr;
            if (resident && count_bytes <= (size_t) cpu_output_rows * m->top_k * m->g.n_embd * sizeof(float)) {
                counts = reinterpret_cast<int32_t*>(ecpu);
                CK(cudaMemsetAsync(counts, 0, count_bytes, st));
            }
            hpin[1] = (int32_t) pos;
            CK(cudaMemcpyAsync(tok, toks + i, (size_t) T * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(pos0, hpin + 1, 4, cudaMemcpyHostToDevice, st));
            forward(T, pos, need_head && i + T == n ? 1 : 0, false, false, false, counts);
            if (run_mtp) {
                // seeds: h_{q-1} for each row q: hlast, then this chunk's rows 0 .. T - 2 (in `y`, free here)
                CK(cudaMemcpyAsync(mtp_seed(), hlast, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
                if (T > 1)
                    CK(cudaMemcpyAsync(mtp_seed() + N, hmain, (size_t) (T - 1) * N * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(tok_m, toks + i, (size_t) T * 4, cudaMemcpyHostToDevice, st));
                CK(cudaMemcpyAsync(pos0_m, hpin + 1, 4, cudaMemcpyHostToDevice, st));
                forward_mtp(T, pos, mtp_seed(), false, false, counts);
            }
            CK(cudaMemcpyAsync(hlast, hmain + (size_t) (T - 1) * N, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
            pos += T;
            if (counts) {
                CK(cudaMemcpyAsync(h_cnt, counts, count_bytes, cudaMemcpyDeviceToHost, st));
                // No CPU work remains until the chunk is complete. Sleep here
                // without changing the wait policy for decode or mixed layers.
                CK(cudaEventRecord(resident_chunk_done, st));
                CK(cudaEventSynchronize(resident_chunk_done));
                for (size_t li = 0; li < layers; ++li)
                    for (size_t e = 0; e < ne; ++e)
                        if (const int hits = h_cnt[li * ne + e]) count_expert(li, e, hits);
            } else {
                CK(cudaStreamSynchronize(st));
            }
            // Cancellation is observed only after main + MTP, recurrent state,
            // hlast and position all describe the same complete causal prefix.
            consumed = i + T;
            on_chunk(consumed);
        }
        finish_stage_loan(); // includes allocation, transfer and restoration time in prompt_ms
        if (m->hybrid && consumed == n && (!cancel || !cancel->load()) &&
            !(expert_prompt_active && expert_topic)) rebalance(hybrid_swaps_after_prompt);
        return consumed;
    }
    int hybrid_swaps_after_prompt = 2048;
    /// the MTP seed rows of a prompt chunk: a buffer the block's own forward does not use (`moe_out`, [tmax][N])
    float* mtp_seed() { return moe_out; }

    // A LowConfidence iteration reads the committed prefix but never advances
    // conv/SSM or logical KV. Every row, including row zero, is a generated
    // position. Full-attention suffix writes are scratch until causal replay.
    void clover_preview_block(std::span<const int32_t> block) {
        const int T = (int) block.size();
        strata::qwen35::clover_diffusion::validate_block_size(T);
        ensure_kv(pos + T);
        CK(cudaStreamSynchronize(st));
        hpin[1] = (int32_t) pos;
        std::copy(block.begin(), block.end(), hpin + 16);
        CK(cudaMemcpyAsync(tok, hpin + 16, block.size_bytes(), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(pos0, hpin + 1, sizeof(int32_t), cudaMemcpyHostToDevice, st));
        const auto cpu_before = hy_cpu, gpu_before = hy_gpu;
        const double cpu_ms_before = hy_cpu_ms;
        rows_deferred = clover_preview = clover_block_preview = true;
        try { forward(T, pos, T, false, true); }
        catch (...) { clover_preview = rows_deferred = clover_block_preview = false; throw; }
        clover_preview = rows_deferred = clover_block_preview = false;
        clover_preview_cpu_entries += hy_cpu - cpu_before;
        clover_preview_gpu_entries += hy_gpu - gpu_before;
        clover_preview_cpu_ms += hy_cpu_ms - cpu_ms_before;
    }

    // Replay RESOLVED tokens to update causal prefix state, without comparing
    // them to AR predictions and without computing unused vocabulary logits.
    // Rebalance once if this block crossed the ordinary 32-token boundary.
    void clover_replay_block(std::span<const int32_t> block) {
        const int T = (int) block.size();
        if (T < 1 || T > verify_capacity) throw std::invalid_argument("Invalid Clover replay size");
        ensure_kv(pos + T);
        CK(cudaStreamSynchronize(st));
        hpin[1] = (int32_t) pos;
        std::copy(block.begin(), block.end(), hpin + 16);
        CK(cudaMemcpyAsync(tok, hpin + 16, block.size_bytes(), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(pos0, hpin + 1, sizeof(int32_t), cudaMemcpyHostToDevice, st));
        rows_deferred = true;
        try { forward(T, pos, 0, false, true); }
        catch (...) { rows_deferred = false; throw; }
        rows_deferred = false;
        commit(T);
        CK(cudaMemcpyAsync(hlast, hmain + (size_t) (T - 1) * m->g.n_embd,
                           (size_t) m->g.n_embd * sizeof(float), cudaMemcpyDeviceToDevice, st));
        const int64_t before = pos;
        pos += T;
        if (m->hybrid) {
            count_rows(T);
            if (pos / kRebalanceEvery != before / kRebalanceEvery) {
                CK(cudaStreamSynchronize(st));
                rebalance(8);
            }
        }
        CK(cudaStreamSynchronize(st));
    }

    // External lookup guesses have no preview forward. Verification writes
    // scratch recurrent rows; only the exact accepted causal prefix commits.
    template <class Verify>
    int clover_lookup_step_with(int anchor, const std::vector<int32_t>& drafts,
                                int32_t* picks, Verify verify) {
        const int T = (int) drafts.size() + 1;
        if (drafts.empty() || T > verify_capacity || pos + T > ctx)
            throw std::invalid_argument("Invalid Clover lookup window");
        ensure_kv(pos + T);
        CK(cudaStreamSynchronize(st));
        hpin[1] = (int32_t) pos;
        hpin[16] = anchor;
        std::copy(drafts.begin(), drafts.end(), hpin + 17);
        CK(cudaMemcpyAsync(tok, hpin + 16, (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(pos0, hpin + 1, sizeof(int32_t), cudaMemcpyHostToDevice, st));
        rows_deferred = lookup_verifying = true;
        try { forward(T, pos, T, false, true); }
        catch (...) { rows_deferred = lookup_verifying = false; throw; }
        rows_deferred = lookup_verifying = false;
        const int accepted = verify(T, drafts, picks);
        commit(accepted + 1);
        CK(cudaMemcpyAsync(hlast, hmain + (size_t) accepted * m->g.n_embd,
                           (size_t) m->g.n_embd * sizeof(float), cudaMemcpyDeviceToDevice, st));
        pos += accepted + 1;
        after_rows(accepted + 1);
        return accepted;
    }

    // Resolve the preceding MTP window before another main forward replaces its seed rows.
    void repair_lookup_mtp() {
        if (!m->has_mtp || mtp_d <= 0 || mtp_pending.empty()) return;
        const int T = (int) mtp_pending.size(), N = (int) m->g.n_embd;
        CK(cudaStreamSynchronize(st));
        std::copy(mtp_pending.begin(), mtp_pending.end(), hpin + 16);
        hpin[1] = (int32_t) (pos - T);
        CK(cudaMemcpyAsync(tok_m, hpin + 16, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(pos0_m, hpin + 1, 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(mtp_seed(), hmain, (size_t) T * N * 4, cudaMemcpyDeviceToDevice, st));
        forward_mtp(T, pos - T, mtp_seed(), false, false);
        CK(cudaStreamSynchronize(st));
        mtp_pending.clear();
        mtp_sampled_pending = false;
    }

    template <class Verify>
    int qwen_lookup_step_with(int anchor, const std::vector<int32_t>& drafts, int32_t* picks, Verify verify) {
        const int T = (int) drafts.size() + 1, N = (int) m->g.n_embd;
        if (m->clover || drafts.empty() || T > verify_capacity || pos + T > ctx)
            throw std::invalid_argument("Invalid Qwen lookup window");
        struct Restore {
            Engine& e; bool old;
            ~Restore() { e.draft_compatibility = old; e.rows_deferred = false; }
        } restore{*this, draft_compatibility};
        draft_compatibility = true;
        repair_lookup_mtp();
        ensure_kv(pos + T);
        CK(cudaStreamSynchronize(st));
        hpin[1] = (int32_t) pos;
        hpin[16] = anchor;
        std::copy(drafts.begin(), drafts.end(), hpin + 17);
        CK(cudaMemcpyAsync(tok, hpin + 16, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(pos0, hpin + 1, 4, cudaMemcpyHostToDevice, st));
        rows_deferred = true;
        graph_run(gv[T], [&] { forward(T, pos, T, use_graph, true); }, T);
        rows_deferred = false;
        const int accepted = verify(T, drafts, picks), kept = accepted + 1;
        commit(kept);
        // The anchor's seed is still the old hlast. Subsequent seeds are this window's main hidden rows.
        if (m->has_mtp && mtp_d > 0) {
            CK(cudaMemcpyAsync(mtp_seed(), hlast, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
            if (kept > 1)
                CK(cudaMemcpyAsync(mtp_seed() + N, hmain, (size_t) (kept - 1) * N * 4, cudaMemcpyDeviceToDevice, st));
            hpin[16] = anchor;
            std::copy_n(drafts.begin(), accepted, hpin + 17);
            CK(cudaMemcpyAsync(tok_m, hpin + 16, (size_t) kept * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(pos0_m, pos0, 4, cudaMemcpyDeviceToDevice, st));
            forward_mtp(kept, pos, mtp_seed(), false, false);
            mtp_pending.clear();
            mtp_sampled_pending = false;
        }
        CK(cudaMemcpyAsync(hlast, hmain + (size_t) accepted * N, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
        pos += kept;
        after_rows(kept);
        return accepted;
    }

    // Clover drafts with the SAME model, without an MTP head. Preview has its
    // own read-only GDN path; only the causal accepted prefix is committed.
    template <class Verify>
    int clover_step_with(int anchor, const strata::qwen35::clover_decode::Plan& plan,
                         std::vector<int32_t>& drafts, int32_t* picks, Verify verify,
                         const strata::qwen35::clover_diffusion_gpu::Controls* preview_controls = nullptr,
                          int64_t response_length = 0) {
        namespace CD = strata::qwen35::clover_decode;
        const int64_t start = pos;
        // `start` is a logical KV cell, including image-pad rows. Image
        // prefill has already committed their convolution/SSM history; the
        // full-context M-RoPE table also supplies the following generated
        // positions. Preview and causal verify reuse that same table/start,
        // without advancing positions or re-injecting earlier image rows.
        ensure_kv(start + plan.preview_rows);
        auto block = CD::masked_block(anchor, plan, m->mask_token);
        CK(cudaStreamSynchronize(st));
        hpin[1] = (int32_t) start;
        std::copy(block.begin(), block.end(), hpin + 16);
        CK(cudaMemcpyAsync(tok, hpin + 16, block.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(pos0, hpin + 1, sizeof(int32_t), cudaMemcpyHostToDevice, st));
        rows_deferred = clover_preview = true;
        try {
            forward(plan.preview_rows, start, plan.preview_rows, false, true);
            if (preview_controls) {
                CK(strata::qwen35::clover_diffusion_gpu::launch_self_spec_stats(logits, clover_counts,
                    response_length - 1, nullptr, plan.preview_rows, (int) m->g.n_vocab,
                    *preview_controls, pick, nullptr, nullptr, clover_bad, st));
                int bad = 0;
                CK(cudaMemcpyAsync(&bad, clover_bad, sizeof(int), cudaMemcpyDeviceToHost, st));
                CK(cudaStreamSynchronize(st));
                if (bad) throw std::runtime_error("invalid Clover self-spec preview distribution");
            }
        } catch (...) { clover_preview = rows_deferred = false; throw; }
        clover_preview = rows_deferred = false;
        std::vector<int32_t> preview_picks((size_t) plan.preview_rows);
        CK(cudaMemcpyAsync(preview_picks.data(), pick, preview_picks.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        drafts = CD::drafts_from_preview(preview_picks, plan);
        block = CD::verify_inputs(anchor, drafts);
        std::copy(block.begin(), block.end(), hpin + 16);
        CK(cudaMemcpyAsync(tok, hpin + 16, block.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        rows_deferred = true;
        try { forward((int) block.size(), start, (int) block.size(), false, true); }
        catch (...) { rows_deferred = false; throw; }
        rows_deferred = false;
        const int accepted = verify((int) block.size(), drafts, picks);
        commit(accepted + 1);
        CK(cudaMemcpyAsync(hlast, hmain + (size_t) accepted * m->g.n_embd, (size_t) m->g.n_embd * sizeof(float), cudaMemcpyDeviceToDevice, st));
        pos += accepted + 1;
        after_rows(accepted + 1);
        return accepted;
    }

    /// One speculative step with D MTP drafts: `x` is the next token (decided, not processed); `fix` the
    /// tokens of the rows the block must redo first (the drafts the last window accepted, seeded by hmain rows
    /// 0 .. fix.size() - 1 of that window).  Drafts d1 .. dD, then the window [x, d1 .. dD] through the main model;
    /// returns the accepted count a and writes the picks of rows 0 .. a (row a's pick is the token after them).
    template <class Verify>
    int spec_step_with(int x_tok, const std::vector<int32_t>& fix, int D, std::vector<int32_t>& drafts,
                       int32_t* picks, Verify verify) {
        const int N = (int) m->g.n_embd;
        if (main_hybrid) D = std::min<int>(D, (int) (kRebalanceEvery - pos % kRebalanceEvery) - 1);
        ensure_kv(std::min<int64_t>(ctx, pos + D + 64));
        const int T0 = (int) fix.size() + 1;   // the redo rows and the row of x
        CK(cudaStreamSynchronize(st));
        // rows of the first MTP call: (hmain row i, fix[i]) at positions pos - fix.size() + i, then (hlast, x) at pos
        for (int i = 0; i < (int) fix.size(); ++i) hpin[16 + i] = fix[(size_t) i];
        hpin[16 + fix.size()] = x_tok;
        hpin[1] = (int32_t) (pos - (int64_t) fix.size());
        CK(cudaMemcpyAsync(tok_m, hpin + 16, (size_t) T0 * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(pos0_m, hpin + 1, 4, cudaMemcpyHostToDevice, st));
        // seeds: hmain rows 0 .. fix - 1 are the h of the positions before the fixed rows; hlast is that before x
        float* seeds = mtp_seed();
        if (!fix.empty())
            CK(cudaMemcpyAsync(seeds, hmain, fix.size() * (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(seeds + fix.size() * (size_t) N, hlast, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
        forward_mtp(T0, pos - (int64_t) fix.size(), seeds, D > 0, false);
        drafts.assign((size_t) D, 0);
        if (D > 0) {
            CK(cudaMemcpyAsync(hpin + 2, pick_m, 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            drafts[0] = hpin[2];
        }
        int last_row = T0 - 1;   // the row of the previous MTP call whose output seeds the next draft
        for (int d = 1; d < D; ++d) {   // chained: (the block's own output, the last draft) at the next position
            hpin[0] = drafts[(size_t) d - 1];
            hpin[1] = (int32_t) (pos + d);
            CK(cudaMemcpyAsync(tok_m, hpin, 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(pos0_m, hpin + 1, 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(seeds, hmtp + (size_t) last_row * N, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
            last_row = 0;
            if (mtp_graph) graph_run(gm1, [&] { forward_mtp(1, pos + d, seeds, true, use_graph); });
            else forward_mtp(1, pos + d, seeds, true, false);
            CK(cudaMemcpyAsync(hpin + 2, pick_m, 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            drafts[(size_t) d] = hpin[2];
        }
        // the verify window
        const int T = D + 1;
        hpin[16] = x_tok;
        for (int d = 0; d < D; ++d) hpin[17 + d] = drafts[(size_t) d];
        hpin[1] = (int32_t) pos;
        CK(cudaMemcpyAsync(tok, hpin + 16, (size_t) T * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(pos0, hpin + 1, 4, cudaMemcpyHostToDevice, st));
        rows_deferred = true;
        graph_run(gv[T], [&] { forward(T, pos, T, use_graph, true); }, T);
        rows_deferred = false;
        const int a = verify(T, drafts, picks);
        commit(a + 1);
        CK(cudaMemcpyAsync(hlast, hmain + (size_t) a * N, (size_t) N * 4, cudaMemcpyDeviceToDevice, st));
        pos += a + 1;
        after_rows(a + 1);
        mtp_pending.assign(drafts.begin(), drafts.begin() + a);
        return a;
    }

    // Keep the original GPU argmax verification and transfers for pure greedy
    // requests. Sampled verification below uses the same main-model window.
    int spec_step(int x_tok, const std::vector<int32_t>& fix, int D, std::vector<int32_t>& drafts, int32_t* picks) {
        mtp_sampled_pending = false;
        return spec_step_with(x_tok, fix, D, drafts, picks,
            [&](int T, const std::vector<int32_t>& proposed, int32_t* selected) {
                CK(cudaMemcpyAsync(hpin + 2, pick, (size_t) T * 4, cudaMemcpyDeviceToHost, st));
                CK(cudaStreamSynchronize(st));
                int a = 0;
                while (a < T - 1 && hpin[2 + a] == proposed[(size_t) a]) ++a;
                for (int i = 0; i <= a; ++i) selected[i] = hpin[2 + i];
                return a;
            });
    }

    template <class Select, class Stop>
    int sampled_spec_step(int x_tok, const std::vector<int32_t>& fix, int D, std::vector<int32_t>& drafts,
                          int32_t* picks, std::vector<float>& rows, Select select, Stop terminal) {
        const int a = spec_step_with(x_tok, fix, D, drafts, picks,
            [&](int T, const std::vector<int32_t>& proposed, int32_t* selected) {
                rows.resize((size_t) T * (size_t) m->g.n_vocab);
                CK(cudaMemcpyAsync(rows.data(), logits, rows.size() * 4, cudaMemcpyDeviceToHost, st));
                CK(cudaStreamSynchronize(st));
                return strata::qwen35::speculative_sampling::select_prefix(proposed.data(), T - 1, selected,
                    [&](int row) { return select(row, rows.data() + (size_t) row * (size_t) m->g.n_vocab); },
                    terminal);
            });
        // Also repair before a following greedy request reuses this prefix.
        mtp_sampled_pending = true;
        return a;
    }

    void configure_auto_mmvq_il() {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        // Placement decides whether the main model stays on the GPU and can use graphs. An explicit setting,
        // Clover, wider verification windows and eager/hybrid execution retain their existing dispatch.
        if (mmvq_il_override >= 0 || m->clover || !m->has_mtp || mtp_d < 1 || mtp_d > 3 ||
            main_hybrid || !use_graph || !K::native_mmvq_il_supported(m->head.type, mtp_d + 1, (int) m->head.n_out))
            return;
        void* scratch = nullptr;
        const auto result = cudaMalloc(&scratch, mmvq_il_scratch_bytes);
        if (result == cudaErrorMemoryAllocation) {
            (void) cudaGetLastError();
            std::fprintf(stderr, "tinystrata: automatic interleaved dense MMVQ kept off: no room for scratch\n");
            return;
        }
        CK(result);
        mmvq_il_scratch.reset(scratch);
        mmvq_il_enabled = mmvq_il_auto = true;
        std::fprintf(stderr, "tinystrata: automatic interleaved dense MMVQ enabled (MTP %d, GPU main model with graphs)\n", mtp_d);
#endif
    }

    void configure_auto_main_mmq() {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        if (!auto_main_mmq_pending || use_mmq) return;
        auto_main_mmq_pending = false;
        const auto keep_native = [](const char* reason) {
            std::fprintf(stderr, "tinystrata: automatic per-layer MMQ kept off: %s; native prompt kernels retained\n", reason);
        };
        // Placement has already allocated the Experts and, for an all-GPU
        // context, committed future KV. Never shrink/re-plan those resources
        // merely to enable this optional prompt route.
        if (main_hybrid || grow_hybrid || m->clover || native_stream ||
            std::getenv("STRATA_Q36_NO_MMQ") != nullptr) {
            keep_native("main Experts are hybrid or the route is explicitly disabled");
            return;
        }
        namespace CP = strata::qwen35::chunk_policy;
        const auto& g = m->g;
        CP::Bytes entries = 0, sizes[10] = {}, total_bytes = 0, values = 0;
        MMQ::IdsLayout id_layout;
        const auto size_for_q8 = [](CP::Bytes rows, int64_t cols, CP::Bytes& bytes) {
            // Query the pinned MMQ layout rather than duplicating its block
            // size. One row is bounded by the already validated int32 shape.
            const CP::Bytes tail = MMQ::q8_bytes(0, cols), one = MMQ::q8_bytes(1, cols);
            return one >= tail && CP::mul(rows, one - tail, bytes) && CP::add(bytes, tail, bytes);
        };
        const bool valid = tmax > 0 && m->top_k > 0 && g.n_expert > 0 && g.n_expert <= INT_MAX &&
            g.n_embd > 0 && g.n_embd <= INT_MAX && g.n_ff > 0 && g.n_ff <= INT_MAX &&
            CP::mul((CP::Bytes) tmax, (CP::Bytes) m->top_k, entries) && entries <= INT_MAX &&
            CP::mul((CP::Bytes) g.n_expert, 4, sizes[0]) &&
            CP::add((CP::Bytes) g.n_expert, 1, values) && CP::mul(values, 4, sizes[2]) &&
            MMQ::ids_layout(entries, (CP::Bytes) tmax, id_layout) &&
            CP::mul(entries, 4, sizes[5]) && size_for_q8(entries, g.n_embd, sizes[6]) &&
            size_for_q8(entries, g.n_ff, sizes[7]) &&
            CP::mul(entries, (CP::Bytes) g.n_ff, values) && CP::mul(values, 4, sizes[9]) &&
            CP::mul(sizes[9], 2, sizes[8]);
        if (!valid) { keep_native("workspace dimensions overflow"); return; }
        sizes[1] = sizes[0]; sizes[3] = sizeof(int32_t); sizes[4] = id_layout.storage_bytes;
        for (CP::Bytes bytes : sizes) {
            if (!CP::add(total_bytes, bytes, total_bytes)) { keep_native("workspace bytes overflow"); return; }
        }
        int device = 0, sms = 0;
        auto status = cudaGetDevice(&device);
        if (status == cudaSuccess) status = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
        if (status != cudaSuccess || sms <= 0) {
            (void) cudaGetLastError(); keep_native("device resources unavailable"); return;
        }
        // The largest pinned CUDA MMQ configuration family uses I=128 and
        // J<=128. Its distinct fixup sizes total 331776 bytes/SM; the caching
        // pool can retain smaller earlier buffers. Leave at least 1 MiB/SM
        // (and 64 MiB minimum) for that lazy pool, in addition to the reserve.
        CP::Bytes fixup_guard = 0, guard = 0, required = 0;
        if (!CP::mul((CP::Bytes) sms, CP::MiB, fixup_guard) ||
            !CP::add((CP::Bytes) vram_reserve, std::max<CP::Bytes>(64 * CP::MiB, fixup_guard), guard) ||
            !CP::add(total_bytes, guard, required)) {
            keep_native("workspace headroom overflow"); return;
        }
        size_t free = 0, total = 0;
        status = resident_mem_info(&free, &total);
        if (status != cudaSuccess) { (void) cudaGetLastError(); keep_native("free VRAM unavailable"); return; }
        if (required > (CP::Bytes) free) {
            std::fprintf(stderr, "tinystrata: automatic per-layer MMQ kept off: %zu MiB workspace plus %zu MiB "
                                 "reserve/fixup headroom exceeds %zu MiB free; Expert residency retained\n",
                         (size_t) (total_bytes >> 20), (size_t) (guard >> 20), free >> 20);
            return;
        }
        // Publish no engine pointers or route flags until every optional
        // allocation and initialization succeeds. OOM rolls back to native.
        void* buffers[10] = {};
        std::unique_ptr<MMQ::Context> context;
        try { context = std::make_unique<MMQ::Context>(); }
        catch (const std::bad_alloc&) { keep_native("host context allocation failed"); return; }
        for (int i = 0; i < 10 && status == cudaSuccess; ++i)
            status = cudaMalloc(&buffers[i], (size_t) sizes[i]);
        if (status == cudaSuccess) {
            for (int i = 0; i < 10 && status == cudaSuccess; ++i)
                if (i != 6 && i != 7) status = cudaMemsetAsync(buffers[i], 0, (size_t) sizes[i], st);
            if (status == cudaSuccess) {
                MMQ::iota((int32_t*) buffers[4], (int64_t) id_layout.storage_rows, st);
                status = cudaGetLastError();
            }
            if (status == cudaSuccess) status = cudaStreamSynchronize(st);
        }
        const auto rollback = [&]() {
            (void) cudaGetLastError();
            const auto drained = cudaStreamSynchronize(st);
            cudaError_t freed = cudaSuccess;
            for (void* p : buffers) if (p) {
                const auto result = cudaFree(p);
                if (freed == cudaSuccess) freed = result;
            }
            if (drained != cudaSuccess || freed != cudaSuccess)
                throw std::runtime_error("automatic MMQ workspace rollback could not drain/free its buffers");
        };
        if (status != cudaSuccess) {
            const auto failure = status;
            rollback();
            if (failure == cudaErrorMemoryAllocation) { keep_native("optional CUDA allocation ran out of memory"); return; }
            throw std::runtime_error(std::string("automatic MMQ workspace initialization: ") + cudaGetErrorString(failure));
        }
        status = resident_mem_info(&free, &total);
        if (status != cudaSuccess || (CP::Bytes) free < guard) {
            rollback();
            keep_native("VRAM headroom changed during allocation");
            return;
        }
        rcnt = (int32_t*) buffers[0]; rcur = (int32_t*) buffers[1]; rbounds = (int32_t*) buffers[2];
        rmax = (int32_t*) buffers[3]; ident = (int32_t*) buffers[4]; rinv = (int32_t*) buffers[5];
        mq_x = buffers[6]; mq_hq = buffers[7]; mq_gu = (float*) buffers[8]; mq_h = (float*) buffers[9];
        mctx = std::move(context);
        main_only_mmq = use_mmq = auto_main_mmq_selected = true;
        mtp_mmq = auto_main_mmq_mtp;
        if (stable_tiel_mmq) std::fprintf(stderr, "tinystrata: Tiel MMQ prefill uses stable Expert row order\n");
        auto_main_mmq_workspace = (size_t) total_bytes;
        std::fprintf(stderr, "tinystrata: automatic per-layer MMQ enabled: GPU-resident main Experts, minimum %d rows, "
                             "%zu MiB workspace, %zu MiB reserve/fixup headroom; no permanent staging pair\n",
                     mmq_min_t, auto_main_mmq_workspace >> 20, (size_t) (guard >> 20));
#endif
    }

    /// The first prompt after load ran at about half speed (pp4096 rep 0: ~1770 tok/s against ~3290): the GPU's code
    /// objects, the BLAS handles' kernels and the decode graph are made on first use.  A throw-away prompt of one
    /// chunk, a decode step and (with drafts) a speculative step at load do that before the first request; then the
    /// state, the cache position and the hybrid counters are as after load.
    bool warming = false;
    void warmup() {
        const auto t0 = Clock::now();
        warming = true;
        const int32_t filler = 198;   // a newline: any token works
        // The prompt chunk may fill the context. Warm only valid KV cells,
        // then start the small probes in a fresh sequence (upstream #4708).
        std::vector<int32_t> toks((size_t) std::max(1, std::min(tmax, ctx)), filler);
        process(toks.data(), (int64_t) toks.size(), [](int64_t) {});
        reset();
        if (tmax > kGemmT + 1 && ctx > kGemmT + 1) process(toks.data(), kGemmT + 1, [](int64_t) {});   // the smallest GEMM chunk too
        process(&filler, 1, [](int64_t) {});
        const int warm_drafts = (int) std::min<int64_t>(mtp_d, ctx - pos - 1);
        if (warm_drafts > 0) {
            std::vector<int32_t> fix, drafts;
            int32_t picks[16];
            spec_step(filler, fix, warm_drafts, drafts, picks);
        }
        if (clover_draft > 0) {
            const auto plan = strata::qwen35::clover_decode::plan(clover_draft, pos, ctx);
            if (plan) {
                std::vector<int32_t> drafts;
                int32_t selected[kVerify];
                clover_step_with(filler, plan, drafts, selected,
                    [&](int rows, const std::vector<int32_t>& proposed, int32_t* picks) {
                        CK(cudaMemcpyAsync(picks, pick, (size_t) rows * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
                        CK(cudaStreamSynchronize(st));
                        return strata::qwen35::clover_decode::exact_prefix(proposed,
                            std::span<const int32_t>(picks, (size_t) rows)).accepted;
                    });
            }
        }
        if (m->clover && clover_mode == "diffusion" && pos + clover_block_size <= ctx) {
            const std::vector<int32_t> block((size_t) clover_block_size, m->mask_token);
            clover_preview_block(block);
        }
        CK(cudaStreamSynchronize(st));
        warming = false;
        for (Hy& H : hy) std::fill(H.score.begin(), H.score.end(), 0.0);
        hy_cpu = hy_gpu = hy_swaps = 0;
        hy_cpu_ms = 0;
        reset();
        std::fprintf(stderr, "tinystrata: warmed up in %.1f s (one prompt chunk, a decode step%s)\n",
                     ms_since(t0) / 1000.0, mtp_d > 0 || clover_draft > 0 ? ", a speculative step" : "");
    }

    int greedy() {
        CK(cudaMemcpyAsync(hpin + 2, pick, 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        return hpin[2];
    }
    void host_logits(std::vector<float>& out) {
        out.resize((size_t) m->g.n_vocab);
        CK(cudaMemcpyAsync(out.data(), logits, out.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
    }
};

// ------------------------------------------------------------------------------------------------ expert placement
/// The routed experts after the engine's buffers: all in VRAM when they fit in `vram_gib` (< 0: the free VRAM less a
/// reserve), else the hybrid mode - every expert in host memory, the same number of VRAM slots per layer, a decode
/// batch's other experts on the CPU pool and a prompt chunk's streamed through a bounded staging ring.
bool place_experts(Model& m, Engine& E, double vram_gib, int threads, int hybrid_t, int slots,
                   size_t reserve, bool reserve_explicit, std::string& err) {
    const auto t0 = Clock::now();
    const auto& g = m.g;
    const int64_t ne = g.n_expert;
    std::vector<Layer*> all;
    for (Layer& L : m.layers) all.push_back(&L);
    if (m.has_mtp) all.push_back(&m.mtp);
    size_t total = 0, per_slot = 0, max_layer = 0;
    for (Layer* L : all) {
        total += L->stride * (size_t) ne + kMmqTail;
        per_slot += L->stride;
        max_layer = std::max(max_layer, L->stride * (size_t) ne);
    }
    size_t fr = 0, tot = 0;
    CK(resident_mem_info(&fr, &tot));
    E.expert_auto = vram_gib < 0 && slots <= 0;
    E.vram_reserve = reserve;
    const size_t budget = vram_gib >= 0 ? (size_t) (vram_gib * (double) (1ull << 30))
                                        : (fr > reserve ? fr - reserve : 0);
    // every expert fits once the packed Q8_0 decode copies are given back (a file a few GiB larger than the card's
    // room, UD-Q6_K_XL on 32 GB): drop them - the decode reads the GGUF layout then, bitwise the same outputs, a little
    // slower - rather than run the hybrid mode with its CPU share and streamed prompt layers.  STRATA_Q36_KEEP_PACKED=1
    // keeps them (and the hybrid mode).
    size_t packed_bytes = 0;
    for (const auto& pk : m.packed) packed_bytes += std::get<2>(pk);
    size_t main_need = 0;   // the main layers' experts (the MTP block's can go to the CPU, see below)
    for (Layer& L : m.layers) main_need += L.stride * (size_t) ne + kMmqTail;
    // Tiled INT8/FP8 attention has no score buffer; its saving is zero.
    const size_t score_save = (E.kAttScoreFloats > ((size_t) 16 << 20)
                                  ? E.kAttScoreFloats - ((size_t) 16 << 20) : 0) * 6;
    const size_t slack = (reserve_explicit ? 0 : ((size_t) 512 << 20)) + score_save;   // reserve + scores
    const bool mtp_cpu_ok = m.has_mtp && std::getenv("STRATA_Q36_NO_MTP_CPU") == nullptr;
    if (slots <= 0 && vram_gib < 0 && total > budget && packed_bytes > 0 &&
        (total <= budget + packed_bytes || (mtp_cpu_ok && main_need <= budget + packed_bytes + slack)) &&
        std::getenv("STRATA_Q36_KEEP_PACKED") == nullptr) {
        CK(cudaDeviceSynchronize());
        for (const auto& pk : m.packed) {
            K::native_q8_0_packed_unregister(std::get<0>(pk));
            CK(cudaFree(std::get<1>(pk)));
        }
        m.packed.clear();
        E.reset_graphs();
        CK(resident_mem_info(&fr, &tot));
        std::fprintf(stderr, "tinystrata: the packed Q8_0 decode copies (%.2f GiB) given back so that every routed "
                     "expert fits in VRAM (STRATA_Q36_KEEP_PACKED=1 keeps them and runs the hybrid mode)\n",
                     (double) packed_bytes / (1 << 30));
    }
    size_t budget2 = vram_gib >= 0 ? budget : (fr > reserve ? fr - reserve : 0);
    if (E.kv_grow) {
        size_t future = 0;
        for (const auto& p : E.kv_planes) future += p.range->need(E.kv_mask(p, E.ctx));
        // If the maximum KV and every expert fit, commit it now and retain the
        // existing all-GPU graph path. Otherwise prepare all CPU fallback state
        // from the beginning: a later KV growth must not change graph topology.
        const bool all_fit = slots <= 0 && total + future <= budget2 &&
                             total + future + ((size_t) 256 << 20) <= fr;
        if (all_fit) {
            E.ensure_kv(E.ctx);
            CK(resident_mem_info(&fr, &tot));
            budget2 = vram_gib >= 0 ? budget : (fr > reserve ? fr - reserve : 0);
        } else E.grow_hybrid = true;
    }
    // the MAIN layers' experts fit, the MTP block's not all (UD-Q6_K_XL on 32 GB): the main layers all in VRAM - the
    // text is the all-in-VRAM text, the decode graph stays - and the MTP block's experts on slots + the CPU pool (its
    // drafts only).  When that needs it: the attention scores buffer at 64 MB instead of 256 MB (more, smaller
    // slices in a long prompt) and the reserve at 256 MiB instead of 768 (said in the log; --expert-vram sets the
    // budget instead).  STRATA_Q36_NO_MTP_CPU=1: the plain hybrid mode for every layer.
    size_t total_main = 0;
    for (Layer& L : m.layers) total_main += L.stride * (size_t) ne + kMmqTail;
    bool mtp_only = false;
    if (!E.grow_hybrid && slots <= 0 && vram_gib < 0 && m.has_mtp && total > budget2 && std::getenv("STRATA_Q36_NO_MTP_CPU") == nullptr) {
        const size_t att_save = score_save;   // att_s (4 B) + att_p16 (2 B), if present
        const size_t small_reserve = reserve_explicit ? reserve : (size_t) 256 << 20;
        const size_t room = fr + att_save > small_reserve ? fr + att_save - small_reserve : 0;
        if (total_main + ((size_t) 64 << 20) <= budget2) {
            mtp_only = true;
        } else if (total_main + ((size_t) 64 << 20) <= room) {
            E.shrink_att((size_t) 16 << 20);
            CK(resident_mem_info(&fr, &tot));
            budget2 = fr > small_reserve ? fr - small_reserve : 0;
            E.vram_reserve = small_reserve;
            mtp_only = total_main + ((size_t) 64 << 20) <= budget2;
            std::fprintf(stderr, "tinystrata: the experts nearly fit: reduced attention scores workspace where present "
                         "and a %zu MiB VRAM reserve so that every main layer's experts fit; a driver or "
                         "another program needing more VRAM later can make it fail - --expert-vram GiB sets the experts' "
                         "budget instead\n", small_reserve >> 20);
        }
    }
    if (!E.grow_hybrid && slots <= 0 && total <= budget2 && total + ((size_t) 256 << 20) <= fr) {
        std::vector<uint8_t> blob;
        for (Layer* L : all) {
            CK(cudaMalloc(&L->blobs, L->stride * (size_t) ne + kMmqTail));
            CK(cudaMemset(L->blobs, 0, L->stride * (size_t) ne + kMmqTail));
            blob.assign(L->L.bytes, 0);
            for (int64_t e = 0; e < ne; ++e) {
                expert_blob(*L, e, blob.data());
                CK(cudaMemcpy(L->blobs + (size_t) e * L->stride, blob.data(), L->L.bytes, cudaMemcpyHostToDevice));
            }
            L->n_slots = (int) ne;
        }
        std::fprintf(stderr, "tinystrata: every routed expert in VRAM (%.2f GiB) in %.1f s\n", (double) total / (1 << 30),
                     ms_since(t0) / 1000.0);
        return true;
    }
#if !defined(STRATA_Q36_CPU_POOL)
    (void) threads;
    (void) hybrid_t;
    err = "the routed experts (" + std::to_string(total >> 20) + " MiB) do not fit in VRAM, and this build has no CPU "
          "expert pool (STRATA_NATIVE_EXPERTS=OFF)";
    return false;
#else
    namespace C = strata::kernels::cpu;
    const bool graph_requested = E.use_graph;
    m.hybrid = true;
    E.main_hybrid = !mtp_only;
    if (E.main_hybrid) E.use_graph = false;   // the host takes part in every layer
    E.mtp_graph = false;                      // the MTP block's layer is hybrid either way
    E.hybrid_t = std::max(1, std::min(hybrid_t, E.tmax));
    if (E.main_only_mmq && E.use_mmq) E.hybrid_t = std::max(E.hybrid_t, Engine::kGemmT);
    E.stage_buffer_bytes = max_layer + kMmqTail;
    // Select the default only after placement is known. Whole-KV/non-VMM and
    // MTP-only hybrid retain their existing routes without a permanent pair.
    // Models with an existing MMQ route retain that route as well.
    const bool auto_native_stream = E.native_stream_auto && E.stage_loan_requested &&
                                    !E.use_mmq && E.main_hybrid && E.grow_hybrid;
    if (auto_native_stream) E.native_stream = true;
    E.stage_loan = E.stage_loan_requested && E.native_stream && E.main_hybrid && E.grow_hybrid;
    E.stage_loan_budget = budget2;
    if (E.native_stream) {
        E.hybrid_t = std::max(E.hybrid_t, Engine::kGemmT); // decode/MTP verify stay on their existing CPU/GPU paths
        if (E.main_hybrid) {
            const size_t cpu_buffers = (size_t) E.tmax * (size_t) m.top_k * ((size_t) g.n_embd + 1) * 4;
            const size_t guard = std::max(reserve, (size_t) 256 << 20);
            const size_t fixed_slots = slots > 0 ? (size_t) std::min<int64_t>(ne, slots) : 0;
            const size_t slot_need = fixed_slots * per_slot + (fixed_slots > 0 ? all.size() * kMmqTail : 0);
            // A loan needs the pair only while the cache is temporarily smaller.
            // Other modes retain the original permanent-pair allocation policy.
            const size_t fixed_need = E.stage_loan ? 0 : slot_need;
            const auto stage_bytes = [&]() {
                return E.stage_loan ? E.loan_stage_bytes() : (size_t) E.stage_buffers * E.stage_buffer_bytes;
            };
            const auto stage_fits = [&]() {
                return stage_bytes() + cpu_buffers + fixed_need + guard <= fr && stage_bytes() + fixed_need <= budget2;
            };
            if (!stage_fits() && E.stage_buffers_requested == 0 && E.stage_buffers == 2) {
                E.stage_buffers = 1;
                ++E.stage_single_fallbacks;
                std::fprintf(stderr, "tinystrata: native staging capacity check selected one buffer\n");
            }
            const size_t pair_bytes = stage_bytes();
            if (!stage_fits()) {
                // Streaming must not turn a working low-memory configuration
                // into an OOM just to retain its two complete layer buffers.
                E.native_stream = false;
                E.stage_loan = false;
                std::fprintf(stderr, "tinystrata: native Expert streaming disabled: %zu MiB staging (%d buffers) does not fit "
                                     "beside CPU buffers, the requested slots and VRAM reserve\n", pair_bytes >> 20, E.stage_buffers);
            } else {
                std::fprintf(stderr, "tinystrata: native Expert streaming: %zu MiB staging (%d buffers); "
                                     "batches > %d rows use native grouped GPU kernels (STRATA_Q36_NATIVE_STREAM=0 disables)\n",
                             pair_bytes >> 20, E.stage_buffers, E.hybrid_t);
                if (E.stage_loan)
                    std::fprintf(stderr, "tinystrata: native staging loan enabled: buffers are temporary, "
                                         "the idle cache keeps its full budget (TINYSTRATA_Q36_STAGE_LOAN=0 disables)\n");
                else if (E.stage_loan_requested)
                    std::fprintf(stderr, "tinystrata: native staging loan needs growable Expert VMM; "
                                         "keeping permanent staging buffers\n");
            }
        }
    }
    if (!E.use_mmq && !E.native_stream) E.hybrid_t = E.tmax; // every batch on slots + the pool
    size_t staging = 0, slot_bytes = 0;
    size_t loan_cpu_buffers = 0, loan_lazy_headroom = 0;
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    if (E.expert_auto && !m.clover && E.stage_loan) {
        // These two GPU output buffers are allocated below, after selecting the
        // slots. Keep them and a small allowance for lazy CUDA allocations out
        // of the idle cache so a staging loan can restore it above the reserve.
        loan_cpu_buffers = (size_t) E.tmax * (size_t) m.top_k * ((size_t) g.n_embd + 1) * 4;
        loan_lazy_headroom = strata::qwen35::hybrid_buffer_policy::loan_headroom;
        std::fprintf(stderr, "tinystrata: staging loan auto budget: %zu bytes CPU outputs + %zu bytes lazy CUDA headroom reserved\n",
                     loan_cpu_buffers, loan_lazy_headroom);
    }
#endif
    const auto slot_allocation = [&](Layer* L, int count) {
        if (count <= 0) return size_t(0);
        const size_t bytes = L->stride * (size_t) count + kMmqTail;
        if (!E.grow_hybrid) return bytes;
        const size_t gran = strata::qwen35::kv_grow::api().gran;
        return ((bytes + gran - 1) / gran) * gran;
    };
    int S = 0;
    const auto plan_slots = [&]() {
        staging = (E.use_mmq || (E.native_stream && !E.stage_loan)) && E.main_hybrid
                      ? (size_t) E.stage_buffers * E.stage_buffer_bytes : 0;
        slot_bytes = budget2 > staging ? budget2 - staging : 0;
        if (slot_bytes + staging + ((size_t) 256 << 20) > fr)
            slot_bytes = fr > staging + ((size_t) 512 << 20) ? fr - staging - ((size_t) 512 << 20) : 0;
        slot_bytes -= std::min(slot_bytes, loan_cpu_buffers + loan_lazy_headroom);
        // Apply the same explicit-slot and automatic placement rules to either count.
        S = slots > 0 ? (int) std::min<int64_t>(ne, slots) : (int) std::min<size_t>((size_t) ne, slot_bytes / per_slot);
        if (mtp_only) {
            const size_t left = budget2 > total_main ? budget2 - total_main : 0;
            S = (int) std::min<size_t>((size_t) ne, left / m.mtp.stride);
        }
        if (E.grow_hybrid) {
            // Physical VMM rounding applies to CUDA and HIP alike.
            const auto mapped_for = [&](int count) {
                size_t bytes = 0;
                for (Layer* L : all) bytes += slot_allocation(L, count);
                return bytes;
            };
            while (S > 0 && mapped_for(S) > slot_bytes) --S;
        }
    };
    E.cpu_output_rows = E.tmax;
    const auto cpu_result_layout = [&]() {
        strata::qwen35::hybrid_buffer_policy::Layout bytes;
        if (!strata::qwen35::hybrid_buffer_policy::layout((size_t) E.cpu_output_rows,
                (size_t) m.top_k, (size_t) g.n_embd, bytes))
            throw std::overflow_error("hybrid CPU result buffer size overflow");
        return bytes;
    };
    const auto hybrid_need = [&]() {
        const size_t cpu_bytes = cpu_result_layout().total_bytes;
        if (cpu_bytes > std::numeric_limits<size_t>::max() - staging)
            throw std::overflow_error("hybrid CPU result and staging size overflow");
        size_t need = staging + cpu_bytes;
        for (Layer* L : all) {
            const size_t layer_bytes = mtp_only && L != &m.mtp
                ? L->stride * (size_t) ne + kMmqTail : slot_allocation(L, S);
            if (layer_bytes > std::numeric_limits<size_t>::max() - need)
                throw std::overflow_error("hybrid Expert buffer size overflow");
            need += layer_bytes;
        }
        return need;
    };
    plan_slots();
    if (E.stage_buffers_requested == 0 && E.stage_buffers == 2 && staging &&
        (hybrid_need() > fr || staging > budget2)) {
        // Retain the streamed large-batch route with a smaller ring before
        // any Expert cache or permanent stage is allocated.
        E.stage_buffers = 1;
        ++E.stage_single_fallbacks;
        plan_slots();
        std::fprintf(stderr, "tinystrata: hybrid staging capacity check selected one buffer\n");
    }
    E.stage_buffers_preferred = E.stage_buffers;
    // A permanent MMQ ring handles every larger prompt batch. CPU work is
    // bounded by hybrid_t, plus Clover's separately bounded verify window.
    // Rescue a failing allocation, or retain future lazy-KV headroom when no
    // Expert slots can return backing. Other fitting configurations keep their
    // original scratch sizes and Expert placement unchanged.
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    const bool protect_unbacked_kv = strata::qwen35::hybrid_buffer_policy::protect_unbacked_kv_growth(
        S, E.kv_grow, E.kv_committed_rows, E.ctx);
    E.cpu_output_rows = strata::qwen35::hybrid_buffer_policy::capacity_rows(
        hybrid_need(), fr, E.tmax, E.hybrid_t, E.verify_capacity,
        E.main_hybrid, E.use_mmq, E.stage_loan, protect_unbacked_kv);
    if (E.cpu_output_rows != E.tmax)
        std::fprintf(stderr, "tinystrata: bounded hybrid CPU result scratch: %d -> %d rows, %zu MiB; "
                             "prompt chunk, host routing arrays and Expert slots unchanged%s\n",
                     E.tmax, E.cpu_output_rows, cpu_result_layout().total_bytes >> 20,
                     protect_unbacked_kv ? "; future KV growth has no Expert backing to reclaim" : "");
#endif
    {   // what the hybrid mode allocates next (staging, the CPU part's outputs, the slots) against the VRAM the
        // sessions and the context left: said with the numbers instead of a cudaMalloc failure (8 slots on a 12 GB card)
        const size_t need = hybrid_need();
        if (need > fr) {
            err = "not enough VRAM left for the hybrid experts' buffers and slots (" + std::to_string((need >> 20)) +
                  " MiB needed, " + std::to_string(fr >> 20) + " MiB free after the weights, the context and the sessions): use "
                  "fewer slots (\"parallel\" / --batch), a shorter --max-context" +
                  (slots > 0 ? ", or fewer --expert-slots" : "");
            return false;
        }
    }
    // host memory: every expert, pinned where the driver allows it (the prompt's stream and the slot copies)
    size_t host = 0;
    for (Layer* L : all)
        if (!mtp_only || L == &m.mtp) host += L->stride * (size_t) ne + kMmqTail;
    uint8_t* arena = nullptr;
    bool pinned = cudaHostAlloc((void**) &arena, host, cudaHostAllocDefault) == cudaSuccess;
    if (!pinned) {
        (void) cudaGetLastError();
        arena = (uint8_t*) std::malloc(host);
        if (!arena) {
            err = "no host memory for the experts (" + std::to_string(host >> 20) + " MiB)";
            return false;
        }
    }
    size_t off = 0;
    E.hy.resize(all.size());
    for (Engine::Hy& H : E.hy) {
        H.heat.assign((size_t) ne, 0.0);
        H.prompt_hist.assign((size_t) ne, 0);
    }
    if (E.grow_hybrid) {
        E.expert_ranges.resize(all.size());
        E.grow_max_slots.assign(all.size(), S);
    }
    for (size_t li = 0; li < all.size(); ++li) {
        Layer& L = *all[li];
        if (mtp_only && &L != &m.mtp) {   // a main layer: every expert in VRAM, as in the all-in-VRAM placement
            CK(cudaMalloc(&L.blobs, L.stride * (size_t) ne + kMmqTail));
            CK(cudaMemset(L.blobs, 0, L.stride * (size_t) ne + kMmqTail));
            std::vector<uint8_t> blob(L.L.bytes, 0);
            for (int64_t e = 0; e < ne; ++e) {
                expert_blob(L, e, blob.data());
                CK(cudaMemcpy(L.blobs + (size_t) e * L.stride, blob.data(), L.L.bytes, cudaMemcpyHostToDevice));
            }
            L.n_slots = (int) ne;
            Engine::Hy& H = E.hy[li];
            H.score.assign((size_t) ne, 0.0);
            H.slot_of.resize((size_t) ne); H.exp_in_slot.resize((size_t) ne);
            for (int e = 0; e < ne; ++e) H.slot_of[(size_t) e] = H.exp_in_slot[(size_t) e] = e;
            continue;
        }
        L.hblobs = arena + off;
        off += L.stride * (size_t) ne + kMmqTail;
        std::memset(L.hblobs, 0, L.stride * (size_t) ne + kMmqTail);
        for (int64_t e = 0; e < ne; ++e) expert_blob(L, e, L.hblobs + (size_t) e * L.stride);
        L.n_slots = S;
        // Fully resident kernels address blobs by Expert ID without a slot map.
        const bool learned_slots = E.expert_profile_loaded && S < ne;
        std::vector<int> initial((size_t) S);
        for (int s = 0; s < S; ++s)
            initial[(size_t) s] = learned_slots ? E.expert_prior.order[li][(size_t) s] : s;
        const auto fill_slots = [&]() {
            if (S <= 0) return;
            if (!learned_slots)
                CK(cudaMemcpyAsync(L.blobs, L.hblobs, L.stride * (size_t) S, cudaMemcpyHostToDevice, E.st));
            else {
                for (int s = 0; s < S; ++s)
                    CK(cudaMemcpyAsync(L.blobs + (size_t) s * L.stride,
                                       L.hblobs + (size_t) initial[(size_t) s] * L.stride,
                                       L.stride, cudaMemcpyHostToDevice, E.st));
                E.expert_profile_applied += (size_t) S;
            }
        };
        if (E.grow_hybrid) {
            auto r = std::make_unique<strata::qwen35::kv_grow::Range>(E.kv_page_pool.get());
            if (!r->reserve(L.stride * (size_t) ne + kMmqTail) ||
                !r->map(r->prefix(S > 0 ? L.stride * (size_t) S + kMmqTail : 0), E.st)) {
                err = "cannot commit the growable Expert cache";
                return false;
            }
            L.blobs = (uint8_t*) r->base();
            E.expert_ranges[li] = std::move(r);
            fill_slots();
        } else if (S > 0) {
            CK(cudaMalloc(&L.blobs, L.stride * (size_t) S + kMmqTail));
            CK(cudaMemset(L.blobs, 0, L.stride * (size_t) S + kMmqTail));
            fill_slots();
        }
        Engine::Hy& H = E.hy[li];
        H.slot_of.assign((size_t) ne, -1);
        H.exp_in_slot.assign((size_t) S, 0);
        for (int s = 0; s < S; ++s) {
            H.slot_of[(size_t) initial[(size_t) s]] = s;
            H.exp_in_slot[(size_t) s] = initial[(size_t) s];
        }
        H.score.assign((size_t) ne, 0.0);
        CK(cudaMalloc(&H.slot_of_d, (size_t) ne * 4));
        CK(cudaMemcpy(H.slot_of_d, H.slot_of.data(), (size_t) ne * 4, cudaMemcpyHostToDevice));
        if (!C::native_fmt(L.L.gu_type, L.L.d_type, g.n_embd, g.n_ff, H.fmt, err)) return false;
        if (H.fmt.up_off != L.L.up_off || H.fmt.down_off != L.L.down_off || H.fmt.bytes != L.L.bytes) {
            err = "the CPU and GPU expert layouts differ";
            return false;
        }
    }
    const size_t T = (size_t) E.tmax, N = (size_t) g.n_embd, Kp = (size_t) m.top_k;
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    // Windows HIP benefits from the reduced driver handoff. Other HIP hosts
    // retain DMA by default until their end-to-end costs have been measured.
    // CUDA's captured graph handoff remains independent.
    const char* publish = std::getenv("TINYSTRATA_HYBRID_PUBLISH");
#if defined(_WIN32)
    constexpr int default_publish_mode = 2;
#else
    constexpr int default_publish_mode = 0;
#endif
    E.hybrid_publish_mode = !publish ? default_publish_mode : std::strcmp(publish, "2") == 0 ? 2 :
                           std::strcmp(publish, "1") == 0 ? 1 : 0;
    if (E.hybrid_publish_mode) {
        cudaError_t status = cudaHostAlloc((void**) &E.h_h, T * N * 4, cudaHostAllocMapped);
        if (status == cudaSuccess) status = cudaHostGetDevicePointer((void**) &E.h_h_publish, E.h_h, 0);
        if (status == cudaSuccess) status = cudaHostAlloc((void**) &E.h_ids, T * Kp * 4, cudaHostAllocMapped);
        if (status == cudaSuccess) status = cudaHostGetDevicePointer((void**) &E.h_ids_publish, E.h_ids, 0);
        if (status != cudaSuccess) {
            if (E.h_h) CK(cudaFreeHost(E.h_h));
            if (E.h_ids) CK(cudaFreeHost(E.h_ids));
            E.h_h = E.h_h_publish = nullptr;
            E.h_ids = E.h_ids_publish = nullptr;
            E.hybrid_publish_mode = 0;
            (void) cudaGetLastError();
            std::fprintf(stderr, "tinystrata: mapped routing unavailable; retaining DMA transfers\n");
        }
    }
#endif
    if (!E.h_h) CK(cudaHostAlloc((void**) &E.h_h, T * N * 4, cudaHostAllocDefault));
    const char* mapped_output = std::getenv("TINYSTRATA_HYBRID_MAPPED_CPU_OUTPUT");
    E.mapped_cpu_output_auto = !mapped_output || std::strcmp(mapped_output, "auto") == 0;
    E.mapped_cpu_output_requested = mapped_output && std::strcmp(mapped_output, "1") == 0;
#if defined(_WIN32) && (defined(STRATA_USE_HIP) || defined(__HIPCC__))
    // Automatic only on Windows HIP; allocation, actual coherent/mapped flags
    // and device alias must still pass verification before any direct consume.
    E.mapped_cpu_output_requested = E.mapped_cpu_output_requested || E.mapped_cpu_output_auto;
#endif
    if (E.mapped_cpu_output_requested && E.cpu_compact_enabled) {
        const char* reason = "not attempted";
        E.mapped_cpu_output_enabled =
            strata::qwen35::hybrid_mapped_output::allocate((void**) &E.cpu_out, (void**) &E.cpu_out_mapped,
                                                         T * Kp * N * 4, reason) &&
            strata::qwen35::hybrid_mapped_output::allocate((void**) &E.h_miss, (void**) &E.h_miss_mapped,
                                                         T * Kp * 4, reason);
        if (!E.mapped_cpu_output_enabled) {
            if (E.cpu_out) CK(cudaFreeHost(E.cpu_out));
            if (E.h_miss) CK(cudaFreeHost(E.h_miss));
            E.cpu_out = E.cpu_out_mapped = nullptr;
            E.h_miss = E.h_miss_mapped = nullptr;
        }
        std::fprintf(stderr, "tinystrata: eager mapped CPU output %s (%s)\n",
                     E.mapped_cpu_output_enabled ? "enabled" : "unavailable; retaining DMA", reason);
    }
    if (!E.cpu_out) CK(cudaHostAlloc((void**) &E.cpu_out, T * Kp * N * 4, cudaHostAllocDefault));
    if (!E.h_ids) CK(cudaHostAlloc((void**) &E.h_ids, T * Kp * 4, cudaHostAllocDefault));
    if (!E.h_miss) CK(cudaHostAlloc((void**) &E.h_miss, T * Kp * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &E.h_cnt, all.size() * (size_t) ne * 4, cudaHostAllocDefault));
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    CK(cudaMalloc(&E.ecpu, T * Kp * N * 4));
    CK(cudaMalloc(&E.d_miss, T * Kp * 4));
#else
    const auto cpu_result_bytes = cpu_result_layout();
    CK(cudaMalloc(&E.ecpu, cpu_result_bytes.values_bytes));
    CK(cudaMalloc(&E.d_miss, cpu_result_bytes.map_bytes));
#endif
    E.acts = (uint8_t*) std::malloc(T * C::kNativeActBytes + 64);
    if (!E.acts) { err = "no host memory for expert activations"; return false; }
    CK(cudaEventCreateWithFlags(&E.ev_route, cudaEventDisableTiming));
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    if (E.gpu_cc == 120 && E.resident_prefill_auto && E.auto_stage_cache())
        CK(cudaEventCreateWithFlags(&E.resident_chunk_done, cudaEventDisableTiming | cudaEventBlockingSync));
#endif
    if (staging || E.stage_loan) {
        CK(cudaStreamCreateWithFlags(&E.cst, cudaStreamNonBlocking));
        if (!E.stage_loan) {
            cudaError_t allocated = cudaSuccess;
            for (int b = 0; b < E.stage_buffers; ++b) {
                uint8_t* buffer = nullptr;
                allocated = cudaMalloc(&buffer, E.stage_buffer_bytes);
                if (allocated != cudaSuccess) break;
                E.stage[b] = buffer;
                CK(cudaMemset(E.stage[b], 0, E.stage_buffer_bytes));
            }
            if (allocated == cudaErrorMemoryAllocation && E.stage_buffers_requested == 0 && E.stage_buffers == 2) {
                (void) cudaGetLastError();
                // No forward has started. Release a partially allocated pair
                // before retrying, retaining every already-placed Expert slot.
                for (int b = 0; b < 2; ++b) if (E.stage[b]) {
                    CK(cudaFree(E.stage[b]));
                    E.stage[b] = nullptr;
                }
                E.stage_buffers = E.stage_buffers_preferred = 1;
                ++E.stage_single_fallbacks;
                staging = E.stage_buffer_bytes;
                allocated = cudaMalloc(&E.stage[0], E.stage_buffer_bytes);
                if (allocated == cudaSuccess) CK(cudaMemset(E.stage[0], 0, E.stage_buffer_bytes));
                std::fprintf(stderr, "tinystrata: permanent staging pair allocation failed; retrying one buffer with unchanged Expert slots\n");
            }
            CK(allocated);
        }
        // Keep two event pairs even for one physical buffer: an automatic loan
        // may choose a different count on a later prompt, after a full drain.
        for (int b = 0; b < 2; ++b) {
            CK(cudaEventCreateWithFlags(&E.ev_copy[b], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&E.ev_used[b], cudaEventDisableTiming));
            CK(cudaEventRecord(E.ev_used[b], E.st));
        }
    }
    int pool_workers = threads;
    if (threads <= 0) {
        const auto topo = C::detect_cpu_topology(true);
        pool_workers = strata::qwen35::resolve_cpu_workers(threads, topo.is_hybrid, topo.p_cores, topo.e_cores,
                                                         (int) topo.worker_cores.size());
        if (pool_workers != threads)
            std::fprintf(stderr, "tinystrata: Qwen CPU workers auto: %d workers + host (%d P-cores, %d E-cores; "
                                 "upstream hybrid plan)\n", pool_workers, topo.p_cores, topo.e_cores);
    }
    E.pool = std::make_unique<C::ExpertPool>(pool_workers);
    CK(cudaDeviceSynchronize());
    if (E.hybrid_graph_requested && graph_requested && E.init_hybrid_graph()) {
        E.hybrid_graph = true;
        E.use_graph = true;
        E.mtp_graph = true;
    }
    if (mtp_only)
        std::fprintf(stderr, "tinystrata: every main layer's routed experts in VRAM (%.2f GiB); the MTP block's: %d of "
                     "%lld in VRAM, the rest on the CPU pool (its drafts only)\n", (double) total_main / (1 << 30), S,
                     (long long) ne);
    else
    std::fprintf(stderr, "tinystrata: hybrid experts: %d of %lld per layer in VRAM (%.2f GiB), all %.2f GiB in %s host "
                 "memory, the rest of a batch of <= %d rows on %d CPU threads, bigger prompt chunks streamed (%.2f GiB "
                 "staging); %.1f s\n", S, (long long) ne, (double) S * per_slot / (1 << 30), (double) host / (1 << 30),
                 pinned ? "pinned" : "pageable", E.hybrid_t, E.pool->workers() + (E.pool->host_works() ? 1 : 0),
                 (double) staging / (1 << 30), ms_since(t0) / 1000.0);
    return true;
#endif
}

// ------------------------------------------------------------------------------------------------ sampling
struct Sampling {
    float temperature = 0.f, top_p = 1.f, min_p = 0.f, repeat = 1.f, freq = 0.f, present = 0.f;
    int top_k = 20, last_n = 0;
    unsigned long long seed = 0;
    bool clover = false;
    bool needs_logits() const { return clover || temperature > 0.f || repeat != 1.f || freq != 0.f || present != 0.f; }
};

int sample(std::vector<float>& lg, const Sampling& s, const std::vector<int32_t>& hist, std::mt19937_64& rng) {
    if (s.clover) {
        strata::qwen35::clover_decode::PenaltyOptions controls;
        controls.presence = s.present;
        controls.frequency = s.freq;
        controls.repetition = s.repeat;
        strata::qwen35::clover_decode::apply_penalties(lg, hist, controls);
    } else if (s.last_n != 0 && (s.repeat != 1.f || s.freq != 0.f || s.present != 0.f)) {
        std::map<int, int> cnt;
        const size_t from = s.last_n < 0 || (size_t) s.last_n >= hist.size() ? 0 : hist.size() - (size_t) s.last_n;
        for (size_t i = from; i < hist.size(); ++i) ++cnt[hist[i]];
        for (const auto& [id, c] : cnt) {
            float& v = lg[(size_t) id];
            if (s.repeat != 1.f) v = v > 0 ? v / s.repeat : v * s.repeat;
            v -= (float) c * s.freq + s.present;
        }
    }
    if (s.temperature <= 0.f) return (int) (std::max_element(lg.begin(), lg.end()) - lg.begin());
    const int kk = std::max(1, std::min(s.top_k > 0 ? s.top_k : 64, (int) lg.size()));
    std::vector<int> idx(lg.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int) i;
    std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
    idx.resize((size_t) kk);
    std::vector<double> p(idx.size());
    const double mx = lg[(size_t) idx[0]];
    double sum = 0;
    for (size_t i = 0; i < idx.size(); ++i) sum += (p[i] = std::exp((lg[(size_t) idx[i]] - mx) / s.temperature));
    size_t keep = idx.size();
    double cum = 0;
    for (size_t i = 0; i < idx.size(); ++i) {
        if (p[i] / sum < s.min_p * (p[0] / sum)) { keep = i; break; }
        cum += p[i] / sum;
        if (cum >= s.top_p) { keep = i + 1; break; }
    }
    keep = std::max<size_t>(1, keep);
    double tot = 0;
    for (size_t i = 0; i < keep; ++i) tot += p[i];
    std::uniform_real_distribution<double> u(0.0, tot);
    double r = u(rng);
    for (size_t i = 0; i < keep; ++i) {
        if ((r -= p[i]) <= 0) return idx[i];
    }
    return idx[keep - 1];
}

// HF LowConfidence sampling: penalties are ALREADY applied to the block
// snapshot. Filters select a token; confidence is computed separately at T=1
// from the unfiltered logits. The API's min_p is an optional extra filter.
int diffusion_prediction(std::span<const float> logits, const Sampling& s, std::mt19937_64& rng) {
    namespace D = strata::qwen35::clover_diffusion;
    const int best = D::greedy(logits);
    if (s.temperature <= 0.f) return best;
    if (!std::isfinite(s.temperature) || !std::isfinite(s.top_p) || s.top_p <= 0 || s.top_p > 1 ||
        !std::isfinite(s.min_p) || s.min_p < 0 || s.min_p > 1 || s.top_k < 0)
        throw std::invalid_argument("Invalid Clover diffusion sampling settings");
    std::vector<float> scaled(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) scaled[i] = logits[i] / s.temperature;
    float cutoff = -std::numeric_limits<float>::infinity();
    if (s.top_k > 0 && (size_t) s.top_k < scaled.size()) {
        auto sorted = scaled;
        std::nth_element(sorted.begin(), sorted.begin() + s.top_k - 1, sorted.end(), std::greater<float>());
        cutoff = sorted[(size_t) s.top_k - 1];
    }
    const float maximum = scaled[(size_t) best];
    if (s.min_p > 0) cutoff = std::max(cutoff, maximum + std::log(s.min_p));
    std::vector<int32_t> order;
    for (size_t i = 0; i < scaled.size(); ++i)
        if (scaled[i] >= cutoff) order.push_back((int32_t) i);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return scaled[(size_t) a] == scaled[(size_t) b] ? a < b : scaled[(size_t) a] > scaled[(size_t) b];
    });
    std::vector<double> weights(order.size());
    double sum = 0;
    for (size_t i = 0; i < order.size(); ++i)
        sum += weights[i] = std::exp((double) (scaled[(size_t) order[i]] - maximum));
    size_t keep = order.size();
    if (s.top_p < 1) {
        float cumulative = 0;
        for (size_t i = 0; i < order.size(); ++i) {
            // HF removes a position only if the probability BEFORE it is > p.
            if (cumulative > s.top_p) { keep = i; break; }
            cumulative += (float) (weights[i] / sum);
        }
    }
    keep = std::max<size_t>(1, keep);
    double total = 0;
    for (size_t i = 0; i < keep; ++i) total += weights[i];
    std::uniform_real_distribution<double> draw(0.0, total);
    double value = draw(rng);
    for (size_t i = 0; i < keep; ++i)
        if ((value -= weights[i]) <= 0) return order[i];
    return order[keep - 1];
}

std::vector<int32_t> parse_ids(const char* s) {
    std::vector<int32_t> v;
    while (*s) {
        while (*s == ',' || *s == ' ') ++s;
        if (!*s) break;
        char* e = nullptr;
        const long x = std::strtol(s, &e, 10);
        if (e == s) break;
        v.push_back((int32_t) x);
        s = e;
    }
    return v;
}

bool is_eos(int t) { return t == 248044 || t == 248046; }

// ------------------------------------------------------------------------------------------------ serve
// Report the prefix actually retained by serving, never a preview/verify cursor
// or merely emitted token. Important state transitions bypass decode throttling.
struct KvUsageReporter {
    int64_t last_tokens = -1;
    Clock::time_point last_at{};
    void publish(int64_t committed, bool force = false) {
        const auto now = Clock::now();
        if (!force && (committed == last_tokens || now - last_at < std::chrono::milliseconds(250))) return;
        std::printf("INFO kv_used_tokens=%lld\n", (long long) committed);
        std::fflush(stdout);
        last_tokens = committed;
        last_at = now;
    }
};

int serve(Engine& E) {
    KvUsageReporter kv_usage;
    E.report_memory = true;
    // Startup facts for the inherited HTTP server's Monitor/About views.
    size_t expert_bytes = 0, arena_bytes = 0;
    int expert_slots = 0;
    const auto add_info = [&](const Layer& L) {
        const int n = E.m->hybrid ? L.n_slots : (int) E.m->g.n_expert;
        expert_slots += n;
        expert_bytes += L.stride * (size_t) n;
        if (n > 0) arena_bytes += L.stride * (size_t) n + kMmqTail;
    };
    for (const Layer& L : E.m->layers) add_info(L);
    if (E.m->has_mtp) add_info(E.m->mtp);
    const auto memory = available_vram();
    std::printf("INFO version=0.1.0 kv=%s expert_slots=%d expert_total=%d expert_cache_mib=%zu expert_cache_bytes=%zu "
                "expert_arena_bytes=%zu expert_auto=%d vram_free_bytes=%zu vram_cuda_free_bytes=%zu "
                "vram_physical_free_bytes=%zu vram_free_source=%s vram_reserve_mib=%zu mtp=%d "
                "kv_auto=%d context_auto=%d gpu_cc=%d vision=%d chunk=%d q36_mmvq_il=%d q36_mmvq_il_auto=%d "
                "q36_main_mmq=%d q36_main_mmq_auto=%d q36_mtp_mmq=%d q36_mmq_min_rows=%d q36_mmq_auto_workspace_bytes=%zu q36_int8_fdec=%d q36_q8_pair=%d q36_q8_pair_eligible_layers=%d clover_draft=%d "
                "clover_lookup=%d clover_mode=%s clover_block_size=%d clover_threshold=%.9g "
                "clover_accept=%s clover_accept_ratio=%.9g clover_accept_delta=%.9g clover_draft_penalty_gpu=%d clover_gpu_exact_verify=%d clover_query_tile=%d\n",
                E.kv_name(), expert_slots, E.total_experts(), expert_bytes >> 20, expert_bytes, arena_bytes, E.expert_auto ? 1 : 0,
                memory.free, memory.cuda_free, memory.physical ? memory.physical_free : memory.cuda_free,
                memory.source(), E.vram_reserve >> 20, E.mtp_d,
                E.kv_auto ? 1 : 0, E.context_auto ? 1 : 0, E.gpu_cc, E.vision_enabled ? 1 : 0, E.tmax,
                E.mmvq_il_enabled ? 1 : 0, E.mmvq_il_auto ? 1 : 0,
                E.use_mmq ? 1 : 0, E.auto_main_mmq_selected ? 1 : 0, E.use_mmq && E.mtp_mmq ? 1 : 0, E.mmq_min_t,
                E.auto_main_mmq_workspace, E.int8_fdec_enabled ? 1 : 0, E.q8_pair_enabled ? 1 : 0, E.q8_pair_eligible_layers(), E.clover_draft,
                E.clover_lookup, E.clover_mode.c_str(), E.clover_block_size, (double) E.clover_threshold,
                E.clover_accept.c_str(), (double) E.clover_accept_ratio, (double) E.clover_accept_delta,
                E.clover_draft_penalty_gpu ? 1 : 0, E.clover_gpu_exact_verify ? 1 : 0, E.clover_query_tile);
    E.print_kv_info();
    if (!E.m->clover)
        std::printf("INFO mtp_auto=%d lookup_draft=%d\n", E.mtp_auto ? 1 : 0, E.lookup_draft);
    std::printf("INFO q36_gdn_chain=%d q36_gdn_chain_eligible_layers=%d\n",
                E.gdn_chain_enabled ? 1 : 0, E.gdn_chain_eligible_layers());
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    if (E.gdn_chain_enabled)
        std::printf("INFO q36_gdn_q8_blocks1=%d q36_gdn_q8_blocks4=%d q36_gdn_q6_blocks1=%d q36_gdn_q6_blocks4=%d "
                    "q36_gdn_q8_regs1=%d q36_gdn_q8_regs4=%d q36_gdn_q6_regs1=%d q36_gdn_q6_regs4=%d\n",
                    E.gdn_chain_plan.blocks[0][0], E.gdn_chain_plan.blocks[0][3],
                    E.gdn_chain_plan.blocks[1][0], E.gdn_chain_plan.blocks[1][3],
                    E.gdn_chain_plan.registers[0][0], E.gdn_chain_plan.registers[0][3],
                    E.gdn_chain_plan.registers[1][0], E.gdn_chain_plan.registers[1][3]);
#endif
    kv_usage.publish(0, true);
#if defined(STRATA_Q36_CPU_POOL)
    if (E.pool) std::printf("INFO cpu_workers=%d cpu_threads=%d\n", E.pool->workers(),
                           E.pool->workers() + (E.pool->host_works() ? 1 : 0));
#endif
    std::printf("READY %d stop\n", E.ctx);
    std::fflush(stdout);
    strata::common::CommandInbox inbox;
    auto& stop = inbox.cancelled();
    std::vector<int32_t> live;   // the tokens whose state the engine holds (cell i = live[i])
    std::vector<int32_t> turn_ids;
    Engine::TurnState turn_state; // one recent turn; bounded RAM, no duplicate full KV cache
    std::vector<float> lg;
    // Cost evidence belongs to the serving engine, rather than a single GEN.
    // Keep it for repeats/continuations; reset when the prompt, sampler or
    // physical execution regime changes. No target sampling state lives here.
    std::unique_ptr<strata::qwen35::DraftDepthPolicy> qwen_mtp_policy;
    strata::qwen35::LookupDraftGate qwen_lookup_gate;
    std::vector<int32_t> qwen_policy_prefix;
    std::array<float, 6> qwen_policy_sampling{};
    std::array<int64_t, 8> qwen_policy_geometry{};
    bool qwen_policy_valid = false;
    for (;;) {
        std::string line;
        if (!inbox.next(line) || line == "QUIT") return 0;
        if (line.empty()) continue;
        // Invalid commands/requests leave this exact prefix intact, including
        // unsupported session-file restores; do not infer usage from new IDs.
        kv_usage.publish((int64_t) live.size(), true);
        const bool image_request = line.rfind("GENI ", 0) == 0;
        if (!image_request && line.rfind("GEN ", 0) != 0) {
            std::printf("ERR expected: GEN <max_new> [key=value ...] <ids> or GENI <max_new> [key=value ...] <file> <ids>\n");
            std::fflush(stdout);
            continue;
        }
        char* p = nullptr;
        const long long max_new = std::strtoll(line.c_str() + (image_request ? 5 : 4), &p, 10);
        Sampling smp;
        smp.clover = E.m->clover;
        if (smp.clover) {
            smp.temperature = 0.f;
            smp.top_k = 64;
            smp.present = .9f;
            smp.repeat = 1.05f;
        }
        // A request may select a smaller/larger self-draft window without
        // reloading weights or changing the configured default. The benchmark
        // harness uses this native-protocol key to compare the same cache.
        int request_mtp_auto = E.mtp_auto ? 1 : 0;
        int request_lookup_draft = E.lookup_draft;
        int request_clover_draft = E.clover_draft;
        int request_clover_lookup = E.clover_lookup;
        std::string request_clover_mode = E.clover_mode;
        int request_clover_block = E.clover_block_size;
        float request_clover_threshold = E.clover_threshold;
        std::string request_clover_accept = E.clover_accept;
        float request_clover_accept_ratio = E.clover_accept_ratio, request_clover_accept_delta = E.clover_accept_delta;
        bool request_mode_explicit = false, request_draft_explicit = false, request_accept_explicit = false;
        int64_t turn_at = 0;
        bool checkpoint = true;
        for (;;) {
            while (*p == ' ') ++p;
            const char* st0 = p;
            while (*p && *p != ' ') ++p;
            const std::string tk(st0, (size_t) (p - st0));
            const size_t eq = tk.find('=');
            if (tk.empty() || eq == std::string::npos) { p = const_cast<char*>(st0); break; }
            const std::string key = tk.substr(0, eq);
            const char* v = tk.c_str() + eq + 1;
            if (key == "temperature") smp.temperature = std::strtof(v, nullptr);
            else if (key == "top_p") smp.top_p = std::strtof(v, nullptr);
            else if (key == "top_k") smp.top_k = std::atoi(v);
            else if (key == "min_p") smp.min_p = std::strtof(v, nullptr);
            else if (key == "penalty_last_n") smp.last_n = std::atoi(v);
            else if (key == "penalty_repeat") smp.repeat = std::strtof(v, nullptr);
            else if (key == "penalty_freq") smp.freq = std::strtof(v, nullptr);
            else if (key == "penalty_present") smp.present = std::strtof(v, nullptr);
            else if (key == "seed") smp.seed = std::strtoull(v, nullptr, 10);
            else if (key == "turn_at") turn_at = std::strtoll(v, nullptr, 10);
            else if (key == "ckpt") checkpoint = std::atoi(v) != 0;
            else if (key == "mtp_auto" || key == "lookup_draft") {
                char* end = nullptr;
                const long parsed = std::strtol(v, &end, 10);
                const int maximum = key == "mtp_auto" ? 1 : 7;
                const int value = end == v || *end || parsed < 0 || parsed > maximum ? -1 : (int) parsed;
                (key == "mtp_auto" ? request_mtp_auto : request_lookup_draft) = value;
            }
            else if (key == "clover_lookup") {
                char* end = nullptr;
                const long parsed = std::strtol(v, &end, 10);
                request_clover_lookup = end == v || *end || parsed < 0 || parsed > 7 ? -1 : (int) parsed;
            }
            else if (key == "clover_draft" && E.m->clover) {
                request_draft_explicit = true;
                char* end = nullptr;
                const long parsed = std::strtol(v, &end, 10);
                request_clover_draft = end == v || *end || parsed < 0 || parsed > 31 ? -1 : (int) parsed;
            }
            else if (key == "clover_mode" && E.m->clover) {
                request_mode_explicit = true;
                request_clover_mode = v;
            }
            else if (key == "clover_block_size" && E.m->clover) {
                char* end = nullptr;
                const long parsed = std::strtol(v, &end, 10);
                request_clover_block = end == v || *end || parsed < 1 || parsed > 32 || 32 % parsed ? -1 : (int) parsed;
            }
            else if (key == "clover_threshold" && E.m->clover) {
                char* end = nullptr;
                const float parsed = std::strtof(v, &end);
                request_clover_threshold = end == v || *end || !std::isfinite(parsed) || parsed < 0 || parsed > 1 ? -1.f : parsed;
            }
            else if (key == "clover_accept" && E.m->clover) {
                request_accept_explicit = true;
                request_clover_accept = v;
            }
            else if ((key == "clover_accept_ratio" || key == "clover_accept_delta") && E.m->clover) {
                char* end = nullptr;
                const float parsed = std::strtof(v, &end);
                const float checked = end == v || *end || !std::isfinite(parsed) || parsed < 0 || parsed > 1 ? -1.f : parsed;
                (key == "clover_accept_ratio" ? request_clover_accept_ratio : request_clover_accept_delta) = checked;
            }
        }
        if (request_mtp_auto < 0 || request_lookup_draft < 0 ||
            ((request_mtp_auto || request_lookup_draft) && E.m->clover) ||
            (request_mtp_auto && (!E.m->has_mtp || E.mtp_d < 1))) {
            std::printf("ERR mtp_auto takes 0|1 with a Qwen MTP head; lookup_draft takes 0..7 for Qwen\n");
            std::fflush(stdout); continue;
        }
        if (request_lookup_draft > 0 && (size_t) E.ctx + 64 > strata::qwen35::SuffixLookup::kMaxCapacity) {
            std::printf("ERR lookup_draft context exceeds lookup capacity\n"); std::fflush(stdout); continue;
        }
        if (request_clover_draft < 0) {
            std::printf("ERR clover_draft takes 0 .. 31\n"); std::fflush(stdout); continue;
        }
        if (request_draft_explicit && !request_mode_explicit)
            request_clover_mode = request_clover_draft > 0 ? "self-spec" : "causal";
        if (request_mode_explicit && !request_draft_explicit)
            request_clover_draft = request_clover_mode == "self-spec" ? std::max(1, E.clover_draft ? E.clover_draft : 4) : 0;
        if (request_clover_lookup < 0 || (request_clover_lookup > 0 &&
            (!E.m->clover || request_clover_mode != "causal" || request_clover_draft != 0 ||
             !std::isfinite(smp.temperature) || smp.temperature != 0.f))) {
            std::printf("ERR clover_lookup takes 0 .. 7 and requires Clover causal, zero self drafts and temperature=0\n");
            std::fflush(stdout); continue;
        }
        if ((request_clover_mode != "causal" && request_clover_mode != "self-spec" && request_clover_mode != "diffusion") ||
            (request_clover_mode == "self-spec") != (request_clover_draft > 0) ||
            request_clover_block < 1 || request_clover_threshold < 0) {
            std::printf("ERR invalid Clover generation mode, block size, threshold or drafts\n"); std::fflush(stdout); continue;
        }
        if (request_clover_lookup > 0 && (size_t) E.ctx + 64 > strata::qwen35::SuffixLookup::kMaxCapacity) {
            std::printf("ERR clover_lookup supports context capacities below 1048513 tokens\n");
            std::fflush(stdout); continue;
        }
        // A client may override a managed greedy/self-spec default with a
        // temperature or a causal request. Inherit exact verification there;
        // an explicit, incompatible threshold request remains an error.
        if (!request_accept_explicit && request_clover_accept == "threshold" &&
            (request_clover_mode != "self-spec" || smp.temperature != 0.f))
            request_clover_accept = "exact";
        if ((request_clover_accept != "exact" && request_clover_accept != "threshold") ||
            request_clover_accept_ratio < 0 || request_clover_accept_delta < 0 ||
            (request_clover_accept == "threshold" && (request_clover_mode != "self-spec" || smp.temperature != 0.f))) {
            std::printf("ERR Clover threshold acceptance requires self-spec, temperature=0 and finite ratio/delta in [0,1]\n");
            std::fflush(stdout); continue;
        }
        // Image prefill shares the committed KV/GDN prefix with ordinary
        // Clover exact verification. LowConfidence and threshold acceptance
        // remain outside the validated multimodal decoding contract.
        if (E.m->clover && E.vision_enabled &&
            (request_clover_mode == "diffusion" ||
             (request_clover_mode == "self-spec" && request_clover_accept != "exact"))) {
            std::printf("ERR Clover vision supports causal or exact self-speculative generation\n");
            std::fflush(stdout); continue;
        }
        std::string embeddings_path;
        if (image_request) {
            while (*p == ' ') ++p;
            const char* begin = p;
            while (*p && *p != ' ') ++p;
            embeddings_path.assign(begin, (size_t) (p - begin));
        }
        const std::vector<int32_t> ids = parse_ids(p);
        if (max_new < 1 || ids.empty()) {
            std::printf("ERR bad request: max_new or the ids\n");
            std::fflush(stdout);
            continue;
        }
        if (ids.size() > (size_t) E.ctx || max_new > E.ctx - (int64_t) ids.size()) {
            std::printf("ERR prompt (%zu tokens) + max_new (%lld) exceeds the context (%d)\n", ids.size(), max_new, E.ctx);
            std::fflush(stdout);
            continue;
        }
        if (request_clover_mode == "diffusion") {
            try {
                strata::qwen35::clover_diffusion::validate_capacity(request_clover_block, (int64_t) ids.size(), max_new, E.ctx);
            } catch (const std::exception& error) {
                std::printf("ERR %s\n", error.what()); std::fflush(stdout); continue;
            }
        }
        bool bad = false;
        for (int32_t t : ids) bad |= t < 0 || t >= (int32_t) E.m->g.n_vocab;
        if (bad) { std::printf("ERR a token id is outside the vocabulary\n"); std::fflush(stdout); continue; }
        V::Input image_input;
        if (image_request) {
            if (!E.vision_enabled) {
                std::printf("ERR this engine was started without --vision\n"); std::fflush(stdout); continue;
            }
            std::string error;
            if (!V::load(embeddings_path, ids, (int) E.m->g.n_embd, E.ctx, image_input, error, E.m->image_pad)) {
                std::printf("ERR %s\n", error.c_str()); std::fflush(stdout); continue;
            }
        }
        if (turn_at > 0 && !V::whole_prefix(image_input, (size_t) turn_at)) {
            std::printf("ERR turn_at cannot split an image\n"); std::fflush(stdout); continue;
        }
        if ((int64_t) live.size() != E.pos) {
            std::fprintf(stderr, "tinystrata: consumed history (%zu) differs from model position (%lld)\n",
                         live.size(), (long long) E.pos);
            std::printf("ERR consumed history does not match model state\n");
            std::fflush(stdout);
            return 1;
        }
        // Prefer a direct continuation, otherwise restore a matching turn's
        // recurrent state. A position-only rewind would corrupt GDN history.
        size_t reuse = 0;
        // Image identity and mRoPE positions are checked along with token IDs.
        // Replacing a picture, including one with the same grid, cannot reuse
        // its state. A text follow-up retaining the same picture can.
        const auto image_prefix = [&](size_t end) {
            return V::same_prefix(E.image_input, image_input, end, (int) E.m->g.n_embd);
        };
        // A different image can have exactly the same image-pad IDs.
        const bool policy_image_match = !qwen_policy_valid ||
            image_prefix(std::min(qwen_policy_prefix.size(), ids.size()));
        if (!request_mtp_auto && !request_lookup_draft) qwen_policy_valid = false;
        if (live.size() < ids.size() && std::equal(live.begin(), live.end(), ids.begin()) &&
            image_prefix(live.size())) reuse = live.size();
        else if (!turn_ids.empty() &&
                 turn_ids.size() < ids.size() && turn_ids.size() <= live.size() &&
                 std::equal(turn_ids.begin(), turn_ids.end(), live.begin()) &&
                 std::equal(turn_ids.begin(), turn_ids.end(), ids.begin()) && image_prefix(turn_ids.size())) {
            E.load_turn(turn_state);
            live = turn_ids;
            reuse = live.size();
        }
        else {
            E.reset();
            live.clear();
            turn_ids.clear();
            turn_state.invalidate();
            kv_usage.publish(0, true);
            E.trim_kv_for_request((int64_t) ids.size() + 64);
        }
        if (image_request) E.set_images(std::move(image_input));
        else E.clear_images();
        const auto t0 = Clock::now();
        E.recover_stage_cache();
        const int64_t fresh = (int64_t) (ids.size() - reuse);
        if (reuse) {
            kv_usage.publish((int64_t) live.size(), true); // includes a restored turn checkpoint
            std::printf("RESUME %zu\n", reuse); std::fflush(stdout);
        }
        const auto progress = [&](int64_t done) {
            // process() calls back only after advancing a completed causal chunk.
            // live is extended at the end of prefill; this is its committed reach.
            kv_usage.publish((int64_t) reuse + done, true);
            std::printf("PP %lld %zu %.0f %.1f\n", (long long) reuse + done, ids.size(), ms_since(t0),
                        (double) done / std::max(1e-9, ms_since(t0) / 1000.0));
            std::fflush(stdout);
        };
        const long long expert_cpu_start = E.hy_cpu, expert_gpu_start = E.hy_gpu, expert_swaps_start = E.hy_swaps;
        E.begin_expert_prompt();
        int64_t read = 0;
        if (checkpoint && turn_at > (int64_t) reuse && turn_at < (int64_t) ids.size()) {
            const int64_t before = turn_at - (int64_t) reuse;
            // Even a one-token boundary must populate its MTP KV row before
            // saving, so a restored turn has no deferred draft repair to run.
            read = E.process(ids.data() + reuse, before, progress, true, request_clover_mode != "diffusion", &stop);
            if (read == before) {
                turn_ids.clear();
                try {
                    E.save_turn(turn_state);
                    turn_ids.assign(ids.begin(), ids.begin() + turn_at);
                } catch (const std::bad_alloc&) {
                    std::fprintf(stderr, "tinystrata: skipping conversation checkpoint: insufficient host memory\n");
                }
                read += E.process(ids.data() + turn_at, (int64_t) ids.size() - turn_at,
                          [&](int64_t done) { progress(before + done); }, smp.needs_logits(), request_clover_mode != "diffusion", &stop);
            }
        } else read = E.process(ids.data() + reuse, fresh, progress, smp.needs_logits(), request_clover_mode != "diffusion", &stop);
        E.finish_expert_prompt(read, read == fresh && !stop.load());
        const long long prompt_cpu_entries = E.hy_cpu - expert_cpu_start;
        const long long prompt_gpu_entries = E.hy_gpu - expert_gpu_start;
        const long long prompt_swaps = E.hy_swaps - expert_swaps_start;
        const auto expert_phase_info = [&]() {
            std::printf("INFO q36_prompt_cpu_entries=%lld q36_prompt_gpu_entries=%lld q36_prompt_swaps=%lld "
                        "q36_decode_cpu_entries=%lld q36_decode_gpu_entries=%lld q36_decode_swaps=%lld\n",
                        prompt_cpu_entries, prompt_gpu_entries, prompt_swaps,
                        E.hy_cpu - expert_cpu_start - prompt_cpu_entries,
                        E.hy_gpu - expert_gpu_start - prompt_gpu_entries,
                        E.hy_swaps - expert_swaps_start - prompt_swaps);
        };
        if (E.pos != (int64_t) reuse + read) throw std::runtime_error("prefill position does not match its committed prefix");
        live.insert(live.end(), ids.begin() + (std::ptrdiff_t) reuse, ids.begin() + (std::ptrdiff_t) E.pos);
        kv_usage.publish((int64_t) live.size(), true);
        const double prompt_ms = ms_since(t0);
        if (read < fresh || stop.load()) {
            // The live causal prefix itself is a checkpoint: its attention KV
            // and GDN/MTP state remain resident for an immediate matching retry.
            // A prefix ending inside an image cannot be reused as a whole image.
            if (!V::whole_prefix(E.image_input, live.size())) {
                if (!turn_ids.empty() && turn_ids.size() <= live.size() &&
                    std::equal(turn_ids.begin(), turn_ids.end(), live.begin()) &&
                    V::whole_prefix(E.image_input, turn_ids.size())) {
                    E.load_turn(turn_state);
                    live = turn_ids;
                } else {
                    E.reset(); live.clear(); turn_ids.clear(); turn_state.invalidate();
                    E.clear_images();
                }
            }
            kv_usage.publish((int64_t) live.size(), true);
            std::fprintf(stderr, "tinystrata: prefill cancelled after %lld new tokens; %zu committed tokens retained\n",
                         (long long) read, live.size());
            expert_phase_info();
            E.print_kv_info();
            std::printf("DONE 0 %zu %.1f 0 cancel 0 0 %zu 0 0 0 0 0.0 %lld 0\n",
                        ids.size(), prompt_ms, reuse, (long long) read);
            std::fflush(stdout);
            continue;
        }
        const auto d0 = Clock::now(); // include request-local lookup indexing
        std::mt19937_64 rng(smp.seed);
        std::vector<int32_t> hist = E.m->clover ? std::vector<int32_t>{} : ids;
        // Response penalties stay response-only. Lookup history is local to
        // this request, including its current prompt and actually emitted IDs.
        std::unique_ptr<strata::qwen35::SuffixLookup> lookup;
        if (request_clover_lookup > 0) {
            lookup = std::make_unique<strata::qwen35::SuffixLookup>(3, 64,
                (size_t) E.ctx + 64);
            lookup->rebuild(ids.data(), ids.size());
        }
        long long produced = 0, offered = 0, accepted = 0;
        long long lookup_rounds = 0, lookup_fallbacks = 0;
        std::unique_ptr<strata::qwen35::SuffixLookup> qwen_lookup;
        if (request_lookup_draft > 0) {
            qwen_lookup = std::make_unique<strata::qwen35::SuffixLookup>(3, 64, (size_t) E.ctx + 64);
            qwen_lookup->rebuild(ids.data(), ids.size());
        }
        if (!E.m->clover && (request_mtp_auto || request_lookup_draft)) {
            const std::array<float, 6> sampling{ smp.temperature, smp.top_p, smp.min_p, smp.repeat, smp.freq, smp.present };
            int64_t slots = 0;
            for (const Layer& layer : E.m->layers) slots += layer.n_slots;
            if (E.m->has_mtp) slots += E.m->mtp.n_slots;
            const std::array<int64_t, 8> geometry{ E.mtp_d, request_mtp_auto, request_lookup_draft,
                E.pos / 4096, E.kv_committed_rows, slots, smp.top_k, smp.last_n };
            const bool same_prompt = qwen_policy_prefix.size() <= ids.size() &&
                std::equal(qwen_policy_prefix.begin(), qwen_policy_prefix.end(), ids.begin());
            if (!qwen_policy_valid || !same_prompt || !policy_image_match ||
                sampling != qwen_policy_sampling || geometry != qwen_policy_geometry) {
                qwen_mtp_policy = std::make_unique<strata::qwen35::DraftDepthPolicy>(E.mtp_d);
                qwen_lookup_gate = strata::qwen35::LookupDraftGate{};
                qwen_policy_sampling = sampling;
                qwen_policy_geometry = geometry;
                qwen_policy_valid = true;
            }
            qwen_policy_prefix = ids;
        }
        auto* mtp_policy = request_mtp_auto ? qwen_mtp_policy.get() : nullptr;
        std::array<long long, 8> qwen_depth_rounds{};
        long long qwen_lookup_rounds = 0, qwen_lookup_accepted = 0;
        const char* finish = "length";
        E.clover_blocks = E.clover_passes = 0;
        E.clover_preview_ms = E.clover_replay_ms = 0;
        E.clover_select_ms = 0;
        E.clover_copy_bytes = 0;
        E.clover_preview_cpu_entries = E.clover_preview_gpu_entries = 0;
        E.clover_preview_cpu_ms = 0;
        E.clover_preview_wmma_calls = E.clover_preview_simt_calls = 0;
        E.clover_query_shared_calls = 0;
        if (request_clover_mode == "diffusion") {
            namespace D = strata::qwen35::clover_diffusion;
            D::PenaltyOptions options;
            options.presence = smp.present;
            options.frequency = smp.freq;
            options.repetition = smp.repeat;
            D::PenaltyState penalties((int) E.m->g.n_vocab, options);
            std::vector<float> rows((size_t) request_clover_block * (size_t) E.m->g.n_vocab);
            std::vector<int32_t> prediction((size_t) request_clover_block);
            std::vector<float> confidence((size_t) request_clover_block);
            const bool host_select = smp.temperature > 0 || std::getenv("TINYSTRATA_CLOVER_HOST_SELECT") != nullptr;
            strata::qwen35::clover_diffusion_gpu::Controls controls;
            controls.presence = options.presence; controls.frequency = options.frequency; controls.repetition = options.repetition;
            controls.length_strength = options.length_strength; controls.length_start = options.length_start; controls.length_window = options.length_window;
            controls.think_strength = options.think_strength; controls.think_start = options.think_start; controls.think_window = options.think_window;
            controls.mask = E.m->mask_token;
            while (produced < max_new && !stop.load()) {
                std::vector<int32_t> block((size_t) request_clover_block, E.m->mask_token);
                int pending = request_clover_block;
                if (!host_select)
                    CK(cudaMemcpyAsync(E.clover_counts, penalties.counts().data(), penalties.counts().size_bytes(), cudaMemcpyHostToDevice, E.st));
                for (int iteration = 0; pending && iteration < request_clover_block && !stop.load(); ++iteration) {
                    const auto before = Clock::now();
                    E.clover_preview_block(block);
                    auto selecting = Clock::now();
                    if (host_select) {
                        CK(cudaMemcpyAsync(rows.data(), E.logits, rows.size() * sizeof(float), cudaMemcpyDeviceToHost, E.st));
                        CK(cudaStreamSynchronize(E.st));
                        E.clover_copy_bytes += rows.size() * sizeof(float);
                        selecting = Clock::now();
                        penalties.apply(rows, request_clover_block, block, E.m->mask_token);
                        for (int row = 0; row < request_clover_block; ++row) {
                            // HF samples every row; filled positions remain frozen.
                            const std::span<const float> values(rows.data() + (size_t) row * E.m->g.n_vocab, (size_t) E.m->g.n_vocab);
                            prediction[(size_t) row] = diffusion_prediction(values, smp, rng);
                            confidence[(size_t) row] = D::selected_probability(values, prediction[(size_t) row]);
                        }
                    } else {
                        CK(cudaEventRecord(E.clover_select_begin, E.st));
                        CK(strata::qwen35::clover_diffusion_gpu::launch_greedy(E.logits, E.clover_counts, E.tok,
                            request_clover_block, (int) E.m->g.n_vocab, penalties.length(), controls,
                            E.clover_predictions, E.clover_confidences, E.clover_bad, E.st));
                        CK(cudaEventRecord(E.clover_select_end, E.st));
                        int bad_prediction = 0;
                        CK(cudaMemcpyAsync(prediction.data(), E.clover_predictions, prediction.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, E.st));
                        CK(cudaMemcpyAsync(confidence.data(), E.clover_confidences, confidence.size() * sizeof(float), cudaMemcpyDeviceToHost, E.st));
                        CK(cudaMemcpyAsync(&bad_prediction, E.clover_bad, sizeof(int), cudaMemcpyDeviceToHost, E.st));
                        CK(cudaStreamSynchronize(E.st));
                        float selected_ms = 0;
                        CK(cudaEventElapsedTime(&selected_ms, E.clover_select_begin, E.clover_select_end));
                        E.clover_select_ms += selected_ms;
                        selecting = Clock::now();
                        E.clover_copy_bytes += prediction.size() * sizeof(int32_t) + confidence.size() * sizeof(float) + sizeof(int);
                        if (bad_prediction) throw std::runtime_error("Nonfinite Clover preview logits or confidence");
                    }
                    const auto positions = D::transfer(block, prediction, confidence, request_clover_threshold,
                                                       E.m->mask_token, (int) E.m->g.n_vocab);
                    for (int row : positions) block[(size_t) row] = prediction[(size_t) row];
                    pending -= (int) positions.size();
                    E.clover_select_ms += ms_since(selecting);
                    ++E.clover_passes;
                    E.clover_preview_ms += ms_since(before);
                }
                if (stop.load()) { finish = "cancel"; break; }
                if (pending) throw std::runtime_error("Clover block left unresolved masks");
                ++E.clover_blocks;
                int emitted = 0;
                bool ending = false;
                for (int32_t token : block) {
                    if (produced >= max_new || stop.load()) { ending = true; break; }
                    std::printf("T %d\n", token); std::fflush(stdout);
                    ++produced; ++emitted;
                    if (is_eos(token)) { finish = "stop"; ending = true; break; }
                }
                penalties.commit(std::span<const int32_t>(block.data(), (size_t) emitted));
                if (stop.load()) { finish = "cancel"; ending = true; }
                if (ending || produced >= max_new) break;
                const auto before = Clock::now();
                E.clover_replay_block(block);
                live.insert(live.end(), block.begin(), block.end());
                kv_usage.publish((int64_t) live.size()); // resolved tokens only after causal replay
                E.clover_replay_ms += ms_since(before);
            }
            // Like HF, the final block is not replayed just to compute unused
            // state. Keep its causal PREFIX alive; a later request processes
            // the uncommitted <= block_size response suffix before extending it.
        } else {
        // Greedy and sampled requests verify the same MTP proposals against the
        // main model. Sampling visits only the matching prefix, never a row
        // whose proposed history has already been rejected.
        const bool sampled = smp.needs_logits();
        const bool spec = E.mtp_d > 0;
        const bool threshold_spec = request_clover_mode == "self-spec" && request_clover_accept == "threshold";
        const bool gpu_spec_drafts = request_clover_mode == "self-spec" &&
            (threshold_spec || E.clover_draft_penalty_gpu);
        const bool gpu_exact_spec = (request_clover_mode == "self-spec" || lookup) &&
            request_clover_accept == "exact" && smp.temperature == 0.f && E.clover_gpu_exact_verify;
        const bool gpu_spec_counts = gpu_spec_drafts || gpu_exact_spec;
        strata::qwen35::clover_diffusion_gpu::Controls spec_controls;
        spec_controls.presence = smp.present;
        spec_controls.frequency = smp.freq;
        spec_controls.repetition = smp.repeat;
        spec_controls.mask = E.m->mask_token;
        std::vector<int64_t> spec_counts;
        if (gpu_spec_counts) spec_counts.resize((size_t) E.m->g.n_vocab);
        std::vector<int32_t> fix, drafts;
        std::vector<float> verify_rows;
        int32_t picks[Engine::kVerify];
        int nx;
        if (sampled) {
            E.host_logits(lg);
            nx = sample(lg, smp, hist, rng);
        } else nx = E.greedy();
        bool done = false;
        while (!done) {
            auto emit = [&](int t) {   // false: the answer ends here
                std::printf("T %d\n", t);
                std::fflush(stdout);
                ++produced;
                hist.push_back(t);
                if (lookup) lookup->append(t);
                if (qwen_lookup) qwen_lookup->append(t);
                if (gpu_spec_counts && t >= 0 && t < E.m->g.n_vocab) ++spec_counts[(size_t) t];
                if (is_eos(t)) { finish = "stop"; return false; }
                if (produced >= max_new) return false;
                if (stop.load()) { finish = "cancel"; return false; }
                return true;
            };
            if (!emit(nx)) break;
            const int clover_budget = (int) std::min<long long>(max_new - produced - 1,
                E.main_hybrid ? Engine::kRebalanceEvery - E.pos % Engine::kRebalanceEvery - 1 : request_clover_draft);
            const auto clover_plan = strata::qwen35::clover_decode::plan(request_clover_draft, E.pos, E.ctx,
                std::max(0, clover_budget));
            int lookup_count = 0;
            if (lookup) {
                // Ordinary process(1) reserves 64 KV rows ahead and may move
                // Experts between CPU and GPU when that reserve grows. Do not
                // batch across that maintenance point: take the same causal
                // step there so lookup cannot change the arithmetic route early.
                const int64_t before_growth = E.kv_grow && E.kv_committed_rows < E.ctx
                    ? E.kv_committed_rows - E.pos - 65 : request_clover_lookup;
                const int budget = (int) std::min<long long>(request_clover_lookup,
                    std::min<long long>(before_growth, std::min<long long>(E.verify_capacity - 1, std::min<long long>(E.ctx - E.pos - 1,
                    std::min<long long>(max_new - produced - 1,
                        E.main_hybrid ? Engine::kRebalanceEvery - E.pos % Engine::kRebalanceEvery - 1 : request_clover_lookup)))));
                drafts.resize((size_t) std::max(0, budget));
                lookup_count = lookup->propose(std::max(0, budget), drafts.data());
                // Short common phrases often have an unrelated continuation.
                // Wider windows pay off for copying a substantial shared span;
                // the suffix length changes proposal cost, never acceptance.
                if (lookup->last_match() < 8) lookup_count = std::min(lookup_count, 3);
                drafts.resize((size_t) lookup_count);
                if (lookup_count) ++lookup_rounds;
                else ++lookup_fallbacks;
            }
            if (clover_plan || lookup_count > 0) {
                if (gpu_spec_counts)
                    CK(cudaMemcpyAsync(E.clover_counts, spec_counts.data(), spec_counts.size() * sizeof(int64_t), cudaMemcpyHostToDevice, E.st));
                std::vector<int32_t> row_history = hist;
                auto verify = [&](int T, const std::vector<int32_t>& proposed, int32_t* selected) {
                        if (threshold_spec) {
                            namespace CD = strata::qwen35::clover_decode;
                            std::vector<int32_t> candidates(proposed);
                            candidates.push_back(-1); // final causal row supplies only the boundary bonus
                            CK(cudaMemcpyAsync(E.clover_predictions, candidates.data(), (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, E.st));
                            CK(strata::qwen35::clover_diffusion_gpu::launch_self_spec_stats(E.logits, E.clover_counts,
                                (int64_t) hist.size(), E.clover_predictions, T, (int) E.m->g.n_vocab, spec_controls,
                                E.pick, E.clover_confidences, E.clover_entropies, E.clover_bad, E.st));
                            std::vector<int32_t> target((size_t) T);
                            std::vector<float> probabilities((size_t) T), entropies((size_t) T);
                            int bad = 0;
                            CK(cudaMemcpyAsync(target.data(), E.pick, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost, E.st));
                            CK(cudaMemcpyAsync(probabilities.data(), E.clover_confidences, (size_t) T * sizeof(float), cudaMemcpyDeviceToHost, E.st));
                            CK(cudaMemcpyAsync(entropies.data(), E.clover_entropies, (size_t) T * sizeof(float), cudaMemcpyDeviceToHost, E.st));
                            CK(cudaMemcpyAsync(&bad, E.clover_bad, sizeof(int), cudaMemcpyDeviceToHost, E.st));
                            CK(cudaStreamSynchronize(E.st));
                            if (bad) throw std::runtime_error("invalid Clover threshold verification distribution");
                            E.clover_copy_bytes += (size_t) T * (sizeof(int32_t) + 2 * sizeof(float)) + sizeof(int);
                            std::vector<CD::ThresholdStats> stats((size_t) T);
                            for (int row = 0; row < T; ++row)
                                stats[(size_t) row] = {target[(size_t) row], probabilities[(size_t) row], entropies[(size_t) row]};
                            const auto accepted_prefix = CD::threshold_prefix(proposed, stats, request_clover_accept_ratio,
                                request_clover_accept_delta, [&](int token) { return is_eos(token) || stop.load(); });
                            for (int row = 0; row < accepted_prefix.accepted; ++row) selected[row] = proposed[(size_t) row];
                            selected[accepted_prefix.accepted] = accepted_prefix.next;
                            return accepted_prefix.accepted;
                        }
                        if (gpu_exact_spec) {
                            namespace CD = strata::qwen35::clover_decode;
                            std::vector<int32_t> candidates(proposed);
                            candidates.push_back(-1);
                            CK(cudaMemcpyAsync(E.clover_predictions, candidates.data(), (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, E.st));
                            CK(strata::qwen35::clover_diffusion_gpu::launch_self_spec_exact(E.logits, E.clover_counts,
                                (int64_t) hist.size(), E.clover_predictions, T, (int) E.m->g.n_vocab, spec_controls,
                                E.pick, E.clover_bad, E.st));
                            std::vector<int32_t> target((size_t) T);
                            int bad = 0;
                            CK(cudaMemcpyAsync(target.data(), E.pick, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost, E.st));
                            CK(cudaMemcpyAsync(&bad, E.clover_bad, sizeof(int), cudaMemcpyDeviceToHost, E.st));
                            CK(cudaStreamSynchronize(E.st));
                            if (bad) throw std::runtime_error("invalid Clover exact verification distribution");
                            E.clover_copy_bytes += (size_t) T * sizeof(int32_t) + sizeof(int);
                            const auto prefix = CD::exact_prefix(proposed, target,
                                [&](int token) { return is_eos(token) || stop.load(); });
                            std::copy_n(target.begin(), prefix.accepted + 1, selected);
                            return prefix.accepted;
                        }
                        verify_rows.resize((size_t) T * E.m->g.n_vocab);
                        E.clover_copy_bytes += verify_rows.size() * sizeof(float);
                        CK(cudaMemcpyAsync(verify_rows.data(), E.logits, verify_rows.size() * sizeof(float), cudaMemcpyDeviceToHost, E.st));
                        CK(cudaStreamSynchronize(E.st));
                        return strata::qwen35::speculative_sampling::select_prefix(proposed.data(), T - 1, selected,
                            [&](int row) {
                                if (row > 0) row_history.push_back(proposed[(size_t) row - 1]);
                                lg.assign(verify_rows.data() + (size_t) row * E.m->g.n_vocab,
                                          verify_rows.data() + (size_t) (row + 1) * E.m->g.n_vocab);
                                return sample(lg, smp, row_history, rng);
                            }, [&](int token) { return is_eos(token) || stop.load(); });
                    };
                const int a = lookup_count > 0
                    ? E.clover_lookup_step_with(nx, drafts, picks, verify)
                    : E.clover_step_with(nx, clover_plan, drafts, picks, verify,
                        gpu_spec_drafts ? &spec_controls : nullptr, (int64_t) hist.size());
                offered += (long long) drafts.size(); accepted += a;
                live.push_back(nx);
                live.insert(live.end(), drafts.begin(), drafts.begin() + a);
                kv_usage.publish((int64_t) live.size()); // all committed drafts, even if emission stops early
                fix.clear();
                for (int i = 0; i < a; ++i) if (!emit(drafts[(size_t) i])) { done = true; break; }
                nx = picks[a];
                continue;
            }
            if (qwen_lookup) {
                const int64_t lookahead = E.mtp_d > 0 ? E.mtp_d + 64 : 65;
                const int64_t before_growth = E.kv_grow && E.kv_committed_rows < E.ctx
                    ? E.kv_committed_rows - E.pos - lookahead : request_lookup_draft;
                const int maximum = E.int8_fdec_enabled ? std::min(request_lookup_draft, 3) : request_lookup_draft;
                const int budget = (int) std::max<int64_t>(0, std::min<int64_t>({maximum, E.verify_capacity - 1,
                    before_growth, E.ctx - E.pos - 1, max_new - produced - 1,
                    E.main_hybrid ? Engine::kRebalanceEvery - E.pos % Engine::kRebalanceEvery - 1 : maximum}));
                drafts.resize((size_t) budget);
                int count = qwen_lookup->propose(budget, drafts.data());
                if (qwen_lookup->last_match() < 8) count = std::min(count, 3);
                drafts.resize((size_t) count);
                if (count > 0 && qwen_lookup_gate.choose()) {
                    const int T = count + 1;
                    const bool recorded = E.use_graph && !E.gv[T] &&
                        (!E.hybrid_graph || (T <= Engine::kVerify && T <= E.hybrid_t));
                    const auto began = Clock::now();
                    std::vector<int32_t> row_history = hist;
                    const int a = E.qwen_lookup_step_with(nx, drafts, picks,
                        [&](int rows, const std::vector<int32_t>& proposed, int32_t* selected) {
                            if (!sampled) {
                                CK(cudaMemcpyAsync(E.hpin + 2, E.pick, (size_t) rows * 4, cudaMemcpyDeviceToHost, E.st));
                                CK(cudaStreamSynchronize(E.st));
                                return strata::qwen35::speculative_sampling::select_prefix(proposed.data(), rows - 1, selected,
                                    [&](int row) { return E.hpin[2 + row]; },
                                    [&](int token) { return is_eos(token) || stop.load(); });
                            }
                            verify_rows.resize((size_t) rows * E.m->g.n_vocab);
                            CK(cudaMemcpyAsync(verify_rows.data(), E.logits, verify_rows.size() * 4, cudaMemcpyDeviceToHost, E.st));
                            CK(cudaStreamSynchronize(E.st));
                            return strata::qwen35::speculative_sampling::select_prefix(proposed.data(), rows - 1, selected,
                                [&](int row) {
                                    if (row) row_history.push_back(proposed[(size_t) row - 1]);
                                    lg.assign(verify_rows.data() + (size_t) row * E.m->g.n_vocab,
                                              verify_rows.data() + (size_t) (row + 1) * E.m->g.n_vocab);
                                    return sample(lg, smp, row_history, rng);
                                }, [&](int token) { return is_eos(token) || stop.load(); });
                        });
                    CK(cudaStreamSynchronize(E.st));
                    qwen_lookup_gate.observe(true, a + 1, count, a, ms_since(began), recorded);
                    ++qwen_lookup_rounds; qwen_lookup_accepted += a;
                    offered += count; accepted += a;
                    live.push_back(nx);
                    live.insert(live.end(), drafts.begin(), drafts.begin() + a);
                    kv_usage.publish((int64_t) live.size());
                    fix.clear();
                    for (int i = 0; i < a; ++i) if (!emit(drafts[(size_t) i])) { done = true; break; }
                    nx = picks[a];
                    continue;
                }
            }
            if (spec && (sampled || request_mtp_auto || E.pos + E.mtp_d + 1 <= E.ctx)) {
                int a;
                const bool measured = request_mtp_auto || request_lookup_draft > 0;
                if (measured && E.pos >= E.ctx) break;
                int chosen_depth = mtp_policy ? mtp_policy->choose() : E.mtp_d;
                if (measured) {
                    chosen_depth = (int) std::max<int64_t>(0, std::min<int64_t>({chosen_depth,
                        E.ctx - E.pos - 1, max_new - produced - 1,
                        E.main_hybrid ? Engine::kRebalanceEvery - E.pos % Engine::kRebalanceEvery - 1 : chosen_depth}));
                    // A depth probe must not change when the configured baseline grows KV or moves Experts.
                    E.ensure_kv(std::min<int64_t>(E.ctx, E.pos + E.mtp_d + 64));
                }
                const bool recorded = measured && E.use_graph &&
                    ((!E.gv[chosen_depth + 1] && (!E.hybrid_graph || chosen_depth + 1 <= E.hybrid_t)) ||
                     (chosen_depth > 1 && E.mtp_graph && !E.gm1));
                const auto began = measured ? Clock::now() : Clock::time_point{};
                if (sampled) {
                    // Leave room for the returned next token. In particular,
                    // max_new=2 verifies only nx (D=0), rather than sampling a
                    // speculative tail that can never be emitted.
                    const int D = (int) std::min<long long>(chosen_depth,
                        std::min<long long>(E.ctx - E.pos - 1, max_new - produced - 1));
                    std::vector<int32_t> row_history = hist;   // already includes nx
                    a = E.sampled_spec_step(nx, fix, D, drafts, picks, verify_rows,
                        [&](int row, const float* logits) {
                            if (row > 0) row_history.push_back(drafts[(size_t) row - 1]);
                            lg.assign(logits, logits + (size_t) E.m->g.n_vocab);
                            return sample(lg, smp, row_history, rng);
                        }, [&](int token) { return is_eos(token) || stop.load(); });
                } else a = E.spec_step(nx, fix, chosen_depth, drafts, picks);
                if (measured) {
                    CK(cudaStreamSynchronize(E.st));
                    const double elapsed = ms_since(began);
                    ++qwen_depth_rounds[drafts.size()];
                    if (mtp_policy) mtp_policy->observe((int) drafts.size(), a, elapsed, recorded);
                    qwen_lookup_gate.observe(false, a + 1, (int) drafts.size(), a, elapsed, recorded);
                }
                offered += (long long) drafts.size();
                accepted += a;
                // As in Strata's Flash-Next consumed-history bookkeeping:
                // spec_step already committed nx AND every accepted draft.
                // Keep the complete processed prefix even if EOS, a limit or
                // cancellation stops emission partway through those drafts.
                // A later request may reuse only a matching processed prefix.
                live.push_back(nx);
                live.insert(live.end(), drafts.begin(), drafts.begin() + a);
                kv_usage.publish((int64_t) live.size()); // all committed drafts, even if emission stops early
                fix.assign(drafts.begin(), drafts.begin() + a);
                for (int i = 0; i < a; ++i) {
                    if (!emit(drafts[(size_t) i])) { done = true; break; }
                }
                nx = picks[a];
                continue;
            }
            if (E.pos + 1 > E.ctx) break;
            const int32_t one = nx;
            const bool measured = request_mtp_auto || request_lookup_draft > 0;
            const bool recorded = measured && E.use_graph && !E.g1;
            const auto began = measured ? Clock::now() : Clock::time_point{};
            const bool causal_decode = E.clover_sm86_gqa_heads && request_clover_mode == "causal" && !lookup;
            E.process(&one, 1, [](int64_t) {}, measured, true, nullptr, causal_decode);
            if (measured) {
                CK(cudaStreamSynchronize(E.st));
                qwen_lookup_gate.observe(false, 1, 0, 0, ms_since(began), recorded);
            }
            live.push_back(nx);
            kv_usage.publish((int64_t) live.size());
            fix.clear();
            if (sampled) {
                E.host_logits(lg);
                nx = sample(lg, smp, hist, rng);
            } else nx = E.greedy();
        }
        }
        if ((int64_t) live.size() != E.pos) {
            std::fprintf(stderr, "tinystrata: consumed history (%zu) differs from model position (%lld) after generation\n",
                         live.size(), (long long) E.pos);
            std::printf("ERR consumed history does not match model state\n");
            std::fflush(stdout);
            return 1;
        }
        const double decode_ms = ms_since(d0);
        if (!E.m->clover)
            std::printf("INFO qwen_last_mtp_auto=%d qwen_last_lookup_draft=%d qwen_lookup_rounds=%lld "
                        "qwen_lookup_accepted=%lld qwen_mtp_d0_rounds=%lld qwen_mtp_d1_rounds=%lld qwen_mtp_max_rounds=%lld\n",
                        request_mtp_auto, request_lookup_draft, qwen_lookup_rounds, qwen_lookup_accepted,
                        qwen_depth_rounds[0], qwen_depth_rounds[1], qwen_depth_rounds[E.mtp_d]);
        if (mtp_policy) {
            const auto& d0 = mtp_policy->rate(0);
            const auto& d1 = mtp_policy->rate(1);
            const auto& dm = mtp_policy->rate(E.mtp_d);
            std::printf("INFO qwen_auto_leader=%d qwen_auto_probes=%llu qwen_auto_d0_samples=%d "
                        "qwen_auto_d0_tok_s=%.3f qwen_auto_d1_samples=%d qwen_auto_d1_tok_s=%.3f "
                        "qwen_auto_max_samples=%d qwen_auto_max_tok_s=%.3f qwen_auto_max_acceptance=%.6f\n",
                        mtp_policy->leader(), mtp_policy->probes(), d0.samples, 1000 * d0.rate(),
                        d1.samples, 1000 * d1.rate(), dm.samples, 1000 * dm.rate(),
                        dm.offered > 0 ? dm.accepted / dm.offered : 0.);
        }
        kv_usage.publish((int64_t) live.size(), true);
        if (E.m->clover) {
            std::printf("INFO clover_last_lookup=%d clover_lookup_rounds=%lld clover_lookup_fallbacks=%lld\n",
                        request_clover_lookup, lookup_rounds, lookup_fallbacks);
            std::printf("INFO clover_last_mode=%s clover_last_block_size=%d clover_last_threshold=%.9g "
                         "clover_last_accept=%s clover_last_accept_ratio=%.9g clover_last_accept_delta=%.9g "
                         "clover_last_draft_penalty_gpu=%d clover_last_gpu_exact_verify=%d "
                        "clover_blocks=%lld clover_passes=%lld clover_preview_ms=%.1f clover_replay_ms=%.1f "
                        "clover_select_ms=%.1f clover_copy_bytes=%zu "
                        "clover_preview_cpu_entries=%lld clover_preview_gpu_entries=%lld clover_preview_cpu_ms=%.1f "
                        "clover_preview_wmma_calls=%lld clover_preview_simt_calls=%lld "
                        "clover_query_tile=%d clover_query_shared_calls=%lld\n",
                        request_clover_mode.c_str(), request_clover_block, (double) request_clover_threshold,
                        request_clover_accept.c_str(), (double) request_clover_accept_ratio, (double) request_clover_accept_delta,
                         request_clover_mode == "self-spec" && (request_clover_accept == "threshold" || E.clover_draft_penalty_gpu) ? 1 : 0,
                         request_clover_mode == "self-spec" && request_clover_accept == "exact" && smp.temperature == 0.f && E.clover_gpu_exact_verify ? 1 : 0,
                        E.clover_blocks, E.clover_passes, E.clover_preview_ms, E.clover_replay_ms, E.clover_select_ms, E.clover_copy_bytes,
                        E.clover_preview_cpu_entries, E.clover_preview_gpu_entries, E.clover_preview_cpu_ms,
                        E.clover_preview_wmma_calls, E.clover_preview_simt_calls,
                        E.clover_query_tile, E.clover_query_shared_calls);
        }
        E.save_expert_profile();
        expert_phase_info();
        E.print_kv_info();
        std::printf("DONE %lld %zu %.1f %.1f %s %lld %lld %zu 0 0 0 0 0.0 %lld 0\n", produced, ids.size(), prompt_ms,
                    decode_ms, finish, accepted, offered, reuse, (long long) fresh);
        std::fflush(stdout);
    }
}

}  // namespace

int strata::qwen35::run(int argc, char** argv) {
    std::string model, tokens, force, dump_full;
    std::filesystem::path expert_profile, expert_profile_dir;
#if defined(_WIN32)
    if (const wchar_t* value = _wgetenv(L"TINYSTRATA_Q36_EXPERT_PROFILE")) expert_profile = value;
    if (const wchar_t* value = _wgetenv(L"TINYSTRATA_Q36_EXPERT_PROFILE_DIR")) expert_profile_dir = value;
#else
    if (const char* value = std::getenv("TINYSTRATA_Q36_EXPERT_PROFILE")) expert_profile = value;
    if (const char* value = std::getenv("TINYSTRATA_Q36_EXPERT_PROFILE_DIR")) expert_profile_dir = value;
#endif
    bool expert_topic = false;
    if (const char* value = std::getenv("TINYSTRATA_Q36_EXPERT_TOPIC")) expert_topic = std::strcmp(value, "1") == 0;
    int ctx = 0, chunk = 0, n_gen = 64, bench_pp = 0, bench_tg = 0, mtp_d = 0, cpu_threads = 0, hybrid_rows = 128;
    int clover_draft = -1;
    int clover_lookup = 0;
    int mtp_auto = 0, lookup_draft = 0;
    std::string clover_mode;
    int clover_block_size = 32;
    float clover_threshold = 0.95f;
    std::string clover_accept = "exact";
    float clover_accept_ratio = 0.9f, clover_accept_delta = 0.6f;
    bool clover_diffusion_option = false;
    double expert_vram = -1.0;
    size_t vram_reserve = (size_t) 768 << 20;
    bool reserve_explicit = false;
    bool warm = true;
    int kv_format = P::kAutomaticKv; // -1 auto; 0 FP32, 1 FP8, 2 INT8, 3 native FP8 MMA
    int expert_slots = 0;
    bool serve_mode = false, graph = true, vision = false;
    bool kv_grow = true;
    if (const char* v = std::getenv("STRATA_KV_GROW")) kv_grow = std::atoi(v) != 0;
    const char* hybrid_graph_env = std::getenv("STRATA_Q36_HYBRID_GRAPH");
    bool hybrid_graph_requested = hybrid_graph_env != nullptr && hybrid_graph_env[0] == '1';
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "tinystrata: %s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") {
            std::printf("usage: tinystrata --model GGUF [options]\n"
                        "  --tokens IDS --n N       Generate from comma-separated token IDs\n"
                        "  --serve                  Native stdin/stdout engine protocol\n"
                        "  --vision                 Accept SVE1 image embeddings through GENI in --serve\n"
                        "  --bench-pp N --bench-tg N Benchmark prompt and generation\n"
                        "  --max-context auto|N     KV capacity (default: auto, total GPU VRAM selects 64K/128K/256K)\n"
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
                        "  --kv-type auto|int8|fp8|fp8-mma  HIP auto: native FP8 on supported RDNA4, otherwise INT8\n"
#else
                        "  --kv-type auto|fp32|int8|fp8|fp8-mma  Default auto: native FP8, otherwise INT8; fp8 = fp8-mma\n"
#endif
                        "  --kv-type clover-auto    Apply the managed Clover KV policy\n"
                        "  --kv-grow --kv-whole      Grow physical KV with sequence length (default: grow)\n"
                        "  --chunk auto|N           Prompt chunk size (default: auto)\n"
                        "  --mtp N                  MTP drafts, 0..7 (default: 0)\n"
                        "  --mtp-auto 0|1           Qwen measured MTP proposal scheduling (default: 0)\n"
                        "  --lookup-draft N         Qwen exact suffix proposals, 0..7 (default: 0)\n"
                        "  --clover-mode MODE       Clover: causal (default), self-spec, diffusion\n"
                        "  --clover-draft N         Legacy self drafts, 0..31 (0: causal, positive: self-spec)\n"
                        "  --clover-lookup N        Exact suffix lookup drafts, 0..7 (default: 0; causal greedy only)\n"
                        "  --clover-block-size N    Diffusion width: 1,2,4,8,16,32 (default: 32)\n"
                        "  --clover-threshold P     LowConfidence threshold in [0,1] (default: 0.95)\n"
                        "  --clover-accept MODE     Self-spec acceptance: exact (default), threshold (approximate, greedy only)\n"
                        "  --clover-accept-ratio P  Entropy acceptance cap in [0,1] (default: 0.9)\n"
                        "  --clover-accept-delta P  Entropy acceptance multiplier in [0,1] (default: 0.6)\n"
                        "  --expert-vram auto|GiB   Routed expert budget (default: available VRAM)\n"
                        "  --expert-slots N         Resident expert slots per layer\n"
                        "  --expert-profile P|off   Restore/save learned Expert rankings at P\n"
                        "  --expert-topic-cache 0|1 Normalize prompt frequency for topic adaptation\n"
                        "  --vram-reserve-mib N     Override automatic VRAM reserve (default: 768, near-fit: 256)\n"
                        "  --cpu-threads N          CPU expert workers\n"
                        "  --hybrid-rows N          CPU/GPU batch threshold (default: 128)\n"
                        "  --no-graph --no-warmup   Disable graphs or startup warm-up\n"
                        "  --hybrid-graph           Enable CUDA Graph with RAM experts (CUDA only)\n"
                        "  --force IDS --dump-full-logits FILE  Numerical comparison tools\n");
            return 0;
        }
        if (a == "--model" || a == "--native") model = next();
        else if (a == "--max-new") n_gen = std::atoi(next().c_str());
        else if (a == "--no-token-graph") graph = false;
        else if (a == "--hybrid-graph") hybrid_graph_requested = true;
        else if (a == "--no-hybrid-graph") hybrid_graph_requested = false;
        else if (a == "--kv-grow") kv_grow = true;
        else if (a == "--kv-whole" || a == "--no-kv-grow") kv_grow = false;
        else if (a == "--pool-workers") cpu_threads = std::atoi(next().c_str());
        else if (a == "--greedy") {}            // --tokens decodes greedily here anyway
        else if (a == "--serve") serve_mode = true;
        else if (a == "--max-context" || a == "--ctx") {
            const std::string v = next();
            char* end = nullptr;
            const long long parsed = v == "auto" ? 0 : std::strtoll(v.c_str(), &end, 10);
            // Match the launcher's numeric range; zero is reserved for auto.
            if (v != "auto" && (end == v.c_str() || *end != '\0' || parsed < 16 || parsed > INT_MAX)) {
                std::fprintf(stderr, "tinystrata: --max-context takes auto or an integer >= 16\n");
                return 2;
            }
            ctx = (int) parsed;
        }
        else if (a == "--chunk" || a == "--prefill") { const std::string v = next(); chunk = v == "auto" ? 0 : std::atoi(v.c_str()); }
        else if (a == "--tokens") tokens = next();
        else if (a == "--n") n_gen = std::atoi(next().c_str());
        else if (a == "--force") force = next();
        else if (a == "--dump-full-logits") dump_full = next();
        else if (a == "--bench-pp") bench_pp = std::atoi(next().c_str());
        else if (a == "--bench-tg") bench_tg = std::atoi(next().c_str());
        else if (a == "--vision") vision = true;
        else if (a == "--no-graph") graph = false;
        else if (a == "--no-warmup") warm = false;
        else if (a == "--kv-type") {
            const std::string v = next();
            if (v == "clover-auto") kv_format = P::kCloverAutomaticKv;
            else if (v == "auto") kv_format = P::kAutomaticKv;
            else if (v == "int8") kv_format = P::kInt8Kv;
            else if (v == "fp8" || v == "fp8-mma") kv_format = P::kNativeFp8Kv;
            else if (v == "fp32") kv_format = 0;
            else {
                std::fprintf(stderr, "tinystrata: --kv-type takes auto, clover-auto, fp32, fp8, int8 or fp8-mma\n");
                return 2;
            }
        }
        else if (a == "--mtp") {
            // The MTP weights come from this model's GGUF.
            const std::string v = next();
            if (!v.empty() && std::isdigit((unsigned char) v[0])) mtp_d = std::atoi(v.c_str());
            else { std::fprintf(stderr, "tinystrata: --mtp requires a number of drafts\n"); return 2; }
        }
        else if (a == "--mtp-auto" || a == "--lookup-draft") {
            const std::string value = next();
            char* end = nullptr;
            const long parsed = std::strtol(value.c_str(), &end, 10);
            const int maximum = a == "--mtp-auto" ? 1 : 7;
            if (end == value.c_str() || *end || parsed < 0 || parsed > maximum) {
                std::fprintf(stderr, "tinystrata: invalid %s value\n", a.c_str()); return 2;
            }
            (a == "--mtp-auto" ? mtp_auto : lookup_draft) = (int) parsed;
        }
        else if (a == "--clover-lookup") {
            const std::string value = next();
            char* end = nullptr;
            const long parsed = std::strtol(value.c_str(), &end, 10);
            if (end == value.c_str() || *end || parsed < 0 || parsed > 7) {
                std::fprintf(stderr, "tinystrata: --clover-lookup takes 0 .. 7\n"); return 2;
            }
            clover_lookup = (int) parsed;
        }
        else if (a == "--clover-draft") {
            const std::string value = next();
            char* end = nullptr;
            const long parsed = std::strtol(value.c_str(), &end, 10);
            if (end == value.c_str() || *end || parsed < 0 || parsed > 31) {
                std::fprintf(stderr, "tinystrata: --clover-draft takes 0 .. 31\n"); return 2;
            }
            clover_draft = (int) parsed;
        }
        else if (a == "--clover-mode") {
            clover_mode = next();
            if (clover_mode != "causal" && clover_mode != "self-spec" && clover_mode != "diffusion") {
                std::fprintf(stderr, "tinystrata: --clover-mode takes causal, self-spec or diffusion\n"); return 2;
            }
            clover_diffusion_option = true;
        }
        else if (a == "--clover-block-size") {
            const std::string value = next();
            char* end = nullptr;
            const long parsed = std::strtol(value.c_str(), &end, 10);
            if (end == value.c_str() || *end || parsed < 1 || parsed > 32 || 32 % parsed != 0) {
                std::fprintf(stderr, "tinystrata: --clover-block-size must divide 32\n"); return 2;
            }
            clover_block_size = (int) parsed;
            clover_diffusion_option = true;
        }
        else if (a == "--clover-threshold") {
            const std::string value = next();
            char* end = nullptr;
            clover_threshold = std::strtof(value.c_str(), &end);
            if (end == value.c_str() || *end || !std::isfinite(clover_threshold) || clover_threshold < 0 || clover_threshold > 1) {
                std::fprintf(stderr, "tinystrata: --clover-threshold takes a finite value in [0,1]\n"); return 2;
            }
            clover_diffusion_option = true;
        }
        else if (a == "--clover-accept") {
            clover_accept = next();
            if (clover_accept != "exact" && clover_accept != "threshold") {
                std::fprintf(stderr, "tinystrata: --clover-accept takes exact or threshold\n"); return 2;
            }
            clover_diffusion_option = true;
        }
        else if (a == "--clover-accept-ratio" || a == "--clover-accept-delta") {
            const std::string value = next();
            char* end = nullptr;
            const float parsed = std::strtof(value.c_str(), &end);
            if (end == value.c_str() || *end || !std::isfinite(parsed) || parsed < 0 || parsed > 1) {
                std::fprintf(stderr, "tinystrata: %s takes a finite value in [0,1]\n", a.c_str()); return 2;
            }
            (a == "--clover-accept-ratio" ? clover_accept_ratio : clover_accept_delta) = parsed;
            clover_diffusion_option = true;
        }
        else if (a == "--expert-profile") {
            expert_profile = strata::paths::native_path(next());
            expert_profile_dir.clear();
        }
        else if (a == "--expert-topic-cache") {
            const std::string value = next();
            if (value != "0" && value != "1") {
                std::fprintf(stderr, "tinystrata: --expert-topic-cache takes 0 or 1\n"); return 2;
            }
            expert_topic = value == "1";
        }
        else if (a == "--expert-vram") {
            const std::string v = next();
            char* end = nullptr;
            expert_vram = v == "auto" ? -1.0 : std::strtod(v.c_str(), &end);
            if (v != "auto" && (end == v.c_str() || *end != '\0' || !std::isfinite(expert_vram))) {
                std::fprintf(stderr, "tinystrata: --expert-vram takes auto or a GiB budget\n");
                return 2;
            }
        }
        else if (a == "--vram-reserve-mib") {
            const std::string v = next();
            char* end = nullptr;
            const long long mib = std::strtoll(v.c_str(), &end, 10);
            if (end == v.c_str() || *end != '\0' || mib < 0 || mib > 1048576) {
                std::fprintf(stderr, "tinystrata: --vram-reserve-mib takes 0 .. 1048576 MiB\n");
                return 2;
            }
            vram_reserve = (size_t) mib << 20;
            reserve_explicit = true;
        }
        else if (a == "--cpu-threads") cpu_threads = std::atoi(next().c_str());
        else if (a == "--expert-slots") expert_slots = std::atoi(next().c_str());
        else if (a == "--hybrid-rows") hybrid_rows = std::atoi(next().c_str());
        else {
            std::fprintf(stderr,
                         "usage: tinystrata --model GGUF [--max-context auto|N] [--chunk auto|N] [--no-graph]\n"
                         "       (--serve | --tokens IDS [--n 64] [--force IDS] [--dump-full-logits F] | --bench-pp N "
                         "--bench-tg N)\n");
            return 2;
        }
    }
    if (model.empty()) { std::fprintf(stderr, "tinystrata: --model is required\n"); return 2; }
#if !defined(_WIN32)
    setenv("CUDA_MODULE_LOADING", "EAGER", 0);   // every kernel loaded with the context, not in the first prompt
    setenv("STRATA_Q8_PACKED", "1", 0);   // the packed Q8_0 decode copy unless STRATA_Q8_PACKED is set otherwise
    setenv("STRATA_MMQ_KQ", "1", 0);      // the K-quant MMQ prompt kernels (every expert of this family is a K-quant)
#else
    if (std::getenv("STRATA_MMQ_KQ") == nullptr) _putenv_s("STRATA_MMQ_KQ", "1");
    if (std::getenv("CUDA_MODULE_LOADING") == nullptr) _putenv_s("CUDA_MODULE_LOADING", "EAGER");
#endif
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    if (kv_format != P::kAutomaticKv && kv_format != P::kCloverAutomaticKv &&
        kv_format != P::kInt8Kv && kv_format != P::kNativeFp8Kv) {
        std::fprintf(stderr, "tinystrata: the HIP backend supports --kv-type auto, int8 or native fp8\n");
        return 2;
    }
#endif
    if (mtp_d < 0 || mtp_d > 7) { std::fprintf(stderr, "tinystrata: --mtp takes 0 .. 7 drafts\n"); return 2; }
    if (chunk < 0 || chunk > 4096) { std::fprintf(stderr, "tinystrata: bad --chunk\n"); return 2; }
    const bool context_auto = ctx == 0;
    VramAvailability context_memory;
    if (context_auto) {
        // Installed capacity fixes the context class; other applications and
        // Vision reduce the Expert cache, not the selected context capacity.
        context_memory = available_vram(true);
        ctx = P::resolve_context(ctx, context_memory.cuda_total);
    }
    Model m;
    std::string err;
    try {
        if (!load(model, m, err, mtp_d > 0)) { std::fprintf(stderr, "tinystrata: %s\n", err.c_str()); return 1; }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "tinystrata: %s\n", e.what());
        return 1;
    }
    const bool clover_kv_auto = kv_format == P::kCloverAutomaticKv;
    if (clover_kv_auto && !m.clover) {
        std::fprintf(stderr, "tinystrata: --kv-type clover-auto requires a Clover model\n");
        return 2;
    }
    if ((mtp_auto || lookup_draft) && (m.clover || !serve_mode)) {
        std::fprintf(stderr, "tinystrata: --mtp-auto/--lookup-draft require a Qwen model and --serve\n"); return 2;
    }
    if (mtp_auto && (!m.has_mtp || mtp_d < 1)) {
        std::fprintf(stderr, "tinystrata: --mtp-auto requires positive --mtp and an embedded MTP head\n"); return 2;
    }
    if (m.clover) {
        if (mtp_d != 0) {
            std::fprintf(stderr, "tinystrata: Clover has no MTP head; use --clover-draft for self drafting\n");
            return 2;
        }
        // Use the same native capacity policy as Qwen. Clover's published
        // context limit is 128K; capacity above it is a TinyStrata extension.
        if (clover_mode.empty())
            clover_mode = clover_draft > 0 ? "self-spec" : "causal";
        if (clover_mode == "self-spec" && clover_draft < 0) clover_draft = 4;
        if (clover_draft < 0) clover_draft = 0;
        if (clover_lookup > 0 && (clover_mode != "causal" || clover_draft != 0 || !serve_mode)) {
            std::fprintf(stderr, "tinystrata: --clover-lookup requires --serve and causal mode without self drafts\n"); return 2;
        }
        if ((clover_mode == "self-spec") != (clover_draft > 0)) {
            std::fprintf(stderr, "tinystrata: self-spec requires positive --clover-draft; other modes require zero drafts\n"); return 2;
        }
        if (clover_accept == "threshold" && clover_mode != "self-spec") {
            std::fprintf(stderr, "tinystrata: threshold acceptance requires --clover-mode self-spec\n"); return 2;
        }
        if (vision) {
            if (clover_mode == "diffusion" || (clover_mode == "self-spec" && clover_accept != "exact")) {
                std::fprintf(stderr, "tinystrata: Clover vision supports causal or exact self-speculative generation\n"); return 2;
            }
            if (m.g.n_embd != 2048 || m.n_rot != 64 || m.g.n_vocab <= V::kImagePad) {
                std::fprintf(stderr, "tinystrata: Clover vision requires Qwen3.6-compatible 2048-wide input and 64 rotary dimensions\n"); return 2;
            }
            // The original Qwen projector supplies 2048-wide image rows. Restore
            // the Qwen interleaved t/h/w positions whenever Vision is enabled;
            // text-only Clover runs keep their published one-dimensional RoPE.
            // The existing attention kernel implements sections {11,11,10}.
            m.vision_rope = true;
            m.image_pad = V::kImagePad;
            std::fprintf(stderr, "tinystrata: Clover vision enabled (Qwen3.6 projector, interleaved M-RoPE, causal/exact self-spec)\n");
        }
        if (!serve_mode && clover_mode != "causal") {
            std::fprintf(stderr, "tinystrata: Clover diffusion/self-spec use --serve or the API; numerical --tokens tools use --clover-mode causal\n"); return 2;
        }
    } else if (clover_draft > 0 || clover_lookup > 0 || clover_diffusion_option) {
        std::fprintf(stderr, "tinystrata: --clover-* options require a Clover model\n"); return 2;
    }
    if (context_auto)
        std::fprintf(stderr, "tinystrata: automatic context: %.2f GiB total GPU VRAM -> %d tokens "
                             "(%.2f GiB free, %s)\n",
                     context_memory.cuda_total / 1073741824.0, ctx,
                     context_memory.free / 1073741824.0, context_memory.source());
    Engine E;
    E.expert_topic = expert_topic;
    if (expert_profile == "off") { expert_profile.clear(); expert_profile_dir.clear(); }
    if (!expert_profile.empty() || !expert_profile_dir.empty()) {
        try {
            E.expert_identity = expert_artifact_identity(m);
            if (expert_profile.empty()) {
                uint64_t key = 1469598103934665603ull;
                const std::string identity = E.expert_identity.model + E.expert_identity.layout;
                for (unsigned char c : identity) { key ^= c; key *= 1099511628211ull; }
                char name[40]; std::snprintf(name, sizeof(name), "%016llx.rank", (unsigned long long) key);
                expert_profile = expert_profile_dir / name;
            }
            E.expert_profile_path = expert_profile;
            std::string error;
            E.expert_profile_loaded = EP::load(expert_profile, E.expert_identity, E.expert_prior, error);
            if (E.expert_profile_loaded) std::fprintf(stderr, "tinystrata: learned Expert profile loaded\n");
            else if (std::filesystem::exists(expert_profile))
                std::fprintf(stderr, "tinystrata: Expert profile ignored: %s\n", error.c_str());
        } catch (const std::exception& error) {
            E.expert_profile_path.clear();
            std::fprintf(stderr, "tinystrata: Expert profile unavailable: %s\n", error.what());
        }
    }
    E.clover_draft = m.clover ? clover_draft : 0;
    E.clover_lookup = m.clover ? clover_lookup : 0;
    E.mtp_auto = !m.clover && mtp_auto != 0;
    E.lookup_draft = m.clover ? 0 : lookup_draft;
    E.clover_mode = m.clover ? clover_mode : "causal";
    E.clover_block_size = clover_block_size;
    E.clover_threshold = clover_threshold;
    E.clover_accept = clover_accept;
    E.clover_accept_ratio = clover_accept_ratio;
    E.clover_accept_delta = clover_accept_delta;
    if (vision && (m.n_rot != 64 || !m.vision_rope || m.image_pad < 0 || m.image_pad >= m.g.n_vocab)) {
        std::fprintf(stderr, "tinystrata: vision requires Qwen3.6 interleaved M-RoPE with 64 rotary dimensions and sections 11/11/10\n");
        return 2;
    }
    E.vision_enabled = vision;
    E.kv_grow = kv_grow;
    E.context_auto = context_auto;
    E.kv_auto = kv_format == P::kAutomaticKv || clover_kv_auto;
    const char* kv_policy_reason = nullptr;
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    if (clover_kv_auto) kv_policy_reason = "managed HIP Clover default";
    // Same eager combine arithmetic with fewer CPU upload rows and no scatter
    // launch. Shape/graph eligibility is checked at dispatch; explicit0 keeps
    // the original merge for a paired measurement or a driver-specific fallback.
    const char* compact = std::getenv("TINYSTRATA_Q36_CPU_COMPACT");
    E.cpu_compact_enabled = !compact || std::strcmp(compact, "1") == 0;
#else
    int dev = 0;
    cudaDeviceProp prop{};
    CK(cudaGetDevice(&dev));
    CK(cudaGetDeviceProperties(&prop, dev));
    E.gpu_cc = prop.major * 10 + prop.minor;
    if (clover_kv_auto && !P::cuda_ada_or_newer(E.gpu_cc))
        kv_policy_reason = "managed Clover FP8 requires Ada or newer";
    // Ada and newer CUDA GPUs share the compact eager CPU merge policy.
    const char* compact = std::getenv("TINYSTRATA_Q36_CPU_COMPACT");
    E.cpu_compact_enabled = P::cuda_ada_or_newer(E.gpu_cc) && (!compact || std::strcmp(compact, "1") == 0);
#if defined(_WIN32)
    // Avoid shrinking the Expert cache for an optional staging loan if the
    // dedicated-memory query already shows less than the restoration reserve.
    const char* preflight = std::getenv("TINYSTRATA_Q36_STAGE_LOAN_PREFLIGHT");
    E.stage_loan_preflight = E.gpu_cc == 86 && (!preflight || std::strcmp(preflight, "0") != 0);
#endif
    if (E.gpu_cc == 86 && m.clover) {
        int heads = 4;
        if (const char* setting = std::getenv("TINYSTRATA_CLOVER_SM86_INT8_GQA_HEADS")) {
            if (std::strcmp(setting, "0") == 0) heads = 0;
            else if (std::strcmp(setting, "2") == 0) heads = 2;
            else if (std::strcmp(setting, "4") != 0)
                throw std::invalid_argument("TINYSTRATA_CLOVER_SM86_INT8_GQA_HEADS must be 0, 2 or 4");
        }
        if (prop.maxThreadsPerBlock >= 256 && prop.sharedMemPerBlock >= (size_t) heads * 3 * 256 * sizeof(float))
            E.clover_sm86_gqa_heads = heads;
    }
    if (std::getenv("TINYSTRATA_Q36_Q8_PAIR") == nullptr)
        E.q8_pair_enabled = m.clover && P::cuda_ada_or_newer(E.gpu_cc);
#endif
    if (E.kv_auto) {
        const bool shape = m.g.head_dim == 256 && m.g.n_head == 8 * m.g.n_head_kv;
        const bool native_fp8 = !kv_policy_reason && shape && strata::qwen35::fp8_attention::available();
        if (!native_fp8) cudaGetLastError(); // optional capability probe must leave a clean fallback error state
        kv_format = P::resolve_kv(P::kAutomaticKv, shape, native_fp8);
        const char* reason = kv_policy_reason ? kv_policy_reason
                           : native_fp8 ? "native FP8 device, compiled kernel and shared memory supported"
                           : !shape ? "model shape does not support native FP8"
                           : E.gpu_cc > 0 && E.gpu_cc < 89 ? "device has no native FP8 MMA"
                           : "native FP8 kernel unavailable in this backend/build";
        E.kv_format = kv_format;
        std::fprintf(stderr, "tinystrata: automatic KV/attention: %s (GPU CC %d; %s)\n", E.kv_name(), E.gpu_cc, reason);
    } else {
        E.kv_format = kv_format;
    }
    E.use_graph = graph;
    E.hybrid_graph_requested = hybrid_graph_requested;
    if (chunk == 0) {
        // auto: the largest chunk (4096 .. 1024) that fits beside every expert in VRAM; 2048 when they will not all fit (a prompt chunk streams every layer's
        // experts over PCIe once, so a bigger chunk pays that once for more tokens)
        size_t fr = 0, tot = 0, experts = 0;
        CK(resident_mem_info(&fr, &tot));
        for (const Layer& L : m.layers) experts += L.stride * (size_t) m.g.n_expert;
        const size_t fr_raw = fr;   // before the packed Q8_0 copies count as given back
        // (the MTP block's experts can go to the CPU, the packed Q8_0 copies can be given back: see place_experts)
        size_t packed = 0;
        for (const auto& pk : m.packed) packed += std::get<2>(pk);
        fr += packed;
        // the engine's buffers at 512 (~1.1 GiB on gfx1201 at 8K, less the scores buffer's shrink) + the small reserve
        const double want = (double) experts + 1.1 * (1ull << 30);
        const bool fits = expert_slots <= 0 && (expert_vram < 0 ? want <= (double) fr
                                                               : (double) experts <= expert_vram * (double) (1ull << 30));
        chunk = fits ? 512 : 2048;
        const double GiB = (double) (1ull << 30);
        if (fits && expert_vram < 0) {
            bool geometry_planned = false;
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
            if (!m.clover) {
                namespace CP = strata::qwen35::chunk_policy;
                CP::Geometry geometry;
                geometry.context = (CP::Bytes) ctx;
                for (const Layer& L : m.layers) geometry.attention_layers += L.attn ? 1 : 0;
                geometry.mtp_attention = m.has_mtp;
                geometry.kv_heads = (CP::Bytes) m.g.n_head_kv;
                geometry.head_dim = (CP::Bytes) m.g.head_dim;
                geometry.kv_format = kv_format;
                const bool byte_shape = m.g.head_dim == 256 && m.g.n_head == 8 * m.g.n_head_kv;
                geometry.tiled_prompt = byte_shape &&
                    ((kv_format == 2 && strata::qwen35::int8_attention::available()) ||
                     (kv_format == 3 && strata::qwen35::fp8_attention::available()));
                // Match Engine::init: a requested growth mode may fall back
                // to whole allocation when this device/build has no VMM.
                geometry.growth = kv_grow && strata::qwen35::kv_grow::api().ok;
                if (geometry.growth) geometry.granularity = strata::qwen35::kv_grow::api().gran;
                // A larger prompt must not buy scratch by evicting a loaded
                // drafter's Experts. The legacy initial fits test deliberately
                // considers only main Experts; keep that fallback unchanged.
                CP::Bytes mtp_experts = 0, resident_experts = 0;
                const bool expert_bytes_valid =
                    (!m.has_mtp || CP::mul((CP::Bytes) m.mtp.stride, (CP::Bytes) m.g.n_expert, mtp_experts)) &&
                    CP::add((CP::Bytes) experts, mtp_experts, resident_experts);
                CP::Plan plan;
                if (expert_bytes_valid && CP::plan((CP::Bytes) fr_raw, resident_experts, (CP::Bytes) vram_reserve, geometry, plan)) {
                    chunk = plan.chunk;
                    geometry_planned = true;
                    std::fprintf(stderr, "tinystrata: Qwen chunk geometry: %llu attention caches, KV %.2f GiB logical / "
                                         "%.2f GiB initial backing / %.2f GiB full backing, FP16 staging %.2f GiB; "
                                         "main+MTP Experts %.2f GiB; full-growth budget chunk %d%s\n",
                                 (unsigned long long) (geometry.attention_layers + (geometry.mtp_attention ? 1 : 0)),
                                 plan.memory.logical_kv / 1073741824.0, plan.memory.initial_backing / 1073741824.0,
                                 plan.memory.full_backing / 1073741824.0, plan.memory.fallback_fp16 / 1073741824.0,
                                 resident_experts / 1073741824.0,
                                 chunk, plan.full_resident_fits ? "" : " (full residency exceeds envelope)");
                } else {
                    std::fprintf(stderr, "tinystrata: Qwen chunk geometry unavailable; retaining conservative legacy rule\n");
                }
            }
#endif
            if (!geometry_planned) {
                // a bigger prompt chunk feeds the MMQ expert kernels more rows per expert (R9700, UD-Q4_K_XL, pp4096: 512 3390, 1024
                // 4495, 2048 5353, 4096 5750 tok/s): the largest that fits beside the experts.  Its buffers grow by about 0.5 MiB per
                // token (measured 0.47: 1.66 GiB more at 4096 than at 512), the sessions' K / V caches by 50 KB per cell and session.
                // With several slots a long prompt would hold the other slots' windows for a whole chunk: 1024 at most there.
                // (measured on a 32 GB R9700 at 8192 cells, 512 chunk: 1.77 GiB of buffers + K / V; the free room after init must still hold
                // every expert and the 0.77 GiB reserve, or place_experts gives the packed decode copies back - slower decode - or goes hybrid)
                const int ns = 1;   // TinyStrata has one native session
                const double kv_one = 45056.0, kv_shared = 5120.0;   // per cell: a session's K / V, and the fp16 copies the prompt attention keeps
                const double sess_extra = std::max(0.0, (double) ctx * (kv_one * ns + kv_shared) - 8192.0 * (kv_one + kv_shared));
                const int cap = ns > 1 ? 1024 : 4096;
                for (int c : {4096, 2048, 1024})
                    if (c <= cap && (double) experts + 2.75 * GiB + (double) (c - 512) * 0.5 * 1048576.0 + sess_extra <= (double) fr_raw) {   // (no give-back of the packed decode copies for a bigger chunk)
                        chunk = c;
                        break;
                    }
            }
        } else if (!fits) {
            // the hybrid mode: 2048 (a chunk streams every layer's experts over PCIe once); a small card, where the chunk's buffers
            // would take the slots' room, falls back to less
            const double fr_gib = (double) fr / GiB;
            chunk = fr_gib >= 7.5 ? 2048 : fr_gib >= 5.5 ? 1024 : 512;
        }
        if (const char* cv = std::getenv("STRATA_Q36_CHUNK")) chunk = std::max(256, std::min(4096, std::atoi(cv)));   // force a chunk (512: the old default)
        if (std::getenv("STRATA_Q36_PLACE_DEBUG"))
            std::fprintf(stderr, "tinystrata: chunk rule: free %.2f GiB (raw %.2f, with %.2f packed), main experts %.2f GiB, chunk %d\n",
                         fr / 1073741824.0, fr_raw / 1073741824.0, packed / 1073741824.0, experts / 1073741824.0, chunk);
    }
    E.vram_reserve = vram_reserve;
    E.init(m, ctx, chunk);
    if (!place_experts(m, E, expert_vram, cpu_threads, hybrid_rows, expert_slots, vram_reserve, reserve_explicit, err)) {
        std::fprintf(stderr, "tinystrata: %s\n", err.c_str());
        return 1;
    }
    std::fprintf(stderr, "tinystrata: decode graphs %s (requested %s; main experts %s)\n",
                 E.use_graph ? "enabled" : "disabled", graph ? "on" : "off",
                 E.main_hybrid ? "CPU/GPU hybrid" : "GPU resident");
    struct Report {
        Engine& E;
        ~Report() {
            E.save_expert_profile();
            if (E.verify_k) std::fprintf(stderr, "tinystrata VERIFY: %lld comparisons, %lld mismatches\n", E.v_calls, E.v_bad);
            if (E.verify_k)
                for (const auto& kv : E.v_by)
                    std::fprintf(stderr, "tinystrata VERIFY   %s: %lld mismatches\n", kv.first.c_str(), kv.second);
            if (!E.m->hybrid) return;
            const long long n = E.hy_cpu + E.hy_gpu;
            std::fprintf(stderr, "tinystrata: hybrid experts: %lld of %lld batch entries on the GPU (%.1f%%), %lld on the "
                         "CPU pool in %.0f ms, %lld slot replacements\n", E.hy_gpu, n, n ? 100.0 * E.hy_gpu / n : 0.0,
                         E.hy_cpu, E.hy_cpu_ms, E.hy_swaps);
        }
    } report{E};
    E.reset();
    E.mtp_d = m.has_mtp ? mtp_d : 0;
    E.configure_auto_mmvq_il();
    E.configure_auto_main_mmq();
    E.configure_gdn_chain();
    if (warm) E.warmup();
    if (!serve_mode && !bench_pp && !bench_tg) E.recover_stage_cache();
    if (serve_mode) {
        try { return serve(E); }
        catch (const std::exception& failure) {
            std::fprintf(stderr, "tinystrata: generation failed: %s\n", failure.what());
            return 1;
        }
    }
    if (bench_pp > 0 || bench_tg > 0) {
        // llama-bench's shapes: a prompt of bench_pp tokens from a fresh state, then bench_tg tokens one at a time
        std::vector<int32_t> toks((size_t) std::max(bench_pp, 1));
        std::mt19937 rng(1234);
        for (auto& t : toks) t = (int32_t) (rng() % 200000u);
        for (int rep = 0; rep < 3; ++rep) {
            E.reset();
            const auto t0 = Clock::now();
            E.recover_stage_cache();
            E.process(toks.data(), (int64_t) toks.size(), [](int64_t) {});
            CK(cudaStreamSynchronize(E.st));
            const double pp_ms = ms_since(t0);
            const auto t1 = Clock::now();
            int nx = E.greedy();
            for (int i = 0; i < bench_tg; ++i) {
                const int32_t one = nx;
                E.process(&one, 1, [](int64_t) {});
                nx = E.greedy();
            }
            const double tg_ms = ms_since(t1);
            std::printf("bench %d: pp%d %.1f tok/s, tg%d %.1f tok/s\n", rep, (int) toks.size(),
                        (double) toks.size() / (pp_ms / 1000.0), bench_tg,
                        bench_tg > 0 ? (double) bench_tg / (tg_ms / 1000.0) : 0.0);
            std::fflush(stdout);
        }
        return 0;
    }
    const std::vector<int32_t> prompt = parse_ids(tokens.c_str()), forced = parse_ids(force.c_str());
    if (prompt.empty()) { std::fprintf(stderr, "tinystrata: --tokens, --serve or --bench-pp is required\n"); return 2; }
    if (!forced.empty()) n_gen = (int) forced.size() + 1;
    FILE* ff = dump_full.empty() ? nullptr : strata::paths::fopen(dump_full.c_str(), "wb");
    std::vector<float> lg;
    std::vector<int32_t> gen;
    const auto t0 = Clock::now();
    E.process(prompt.data(), (int64_t) prompt.size(), [](int64_t) {});
    const double pp_ms = ms_since(t0);
    const auto t1 = Clock::now();
    if (E.mtp_d > 0 && forced.empty() && !ff) {
        long long offered = 0, accepted = 0;
        std::vector<int32_t> fix, drafts;
        int32_t picks[16];
        int nx = E.greedy();
        while ((int) gen.size() < n_gen) {
            gen.push_back(nx);
            if ((int) gen.size() >= n_gen) break;
            const int a = E.spec_step(nx, fix, E.mtp_d, drafts, picks);
            offered += E.mtp_d;
            accepted += a;
            fix.assign(drafts.begin(), drafts.begin() + a);
            for (int i = 0; i < a && (int) gen.size() < n_gen; ++i) gen.push_back(drafts[(size_t) i]);
            nx = picks[a];
        }
        gen.resize((size_t) n_gen);
        std::printf("gen:");
        for (int t : gen) std::printf(" %d", t);
        std::printf("\n");
        std::fprintf(stderr, "tinystrata: prompt %zu tokens in %.1f ms, %zu generated in %.1f ms (%.1f tok/s), MTP %d drafts: "
                     "%lld of %lld accepted (%.0f%%)\n", prompt.size(), pp_ms, gen.size(), ms_since(t1),
                     gen.size() / (ms_since(t1) / 1000.0), E.mtp_d, accepted, offered,
                     offered ? 100.0 * accepted / offered : 0.0);
        return 0;
    }
    for (int i = 0; i < n_gen; ++i) {
        const int a = E.greedy();
        gen.push_back(a);
        if (ff) {
            E.host_logits(lg);
            std::fwrite(lg.data(), 4, lg.size(), ff);
        }
        if (i + 1 == n_gen) break;
        const int32_t nx = i < (int) forced.size() ? forced[(size_t) i] : a;
        E.process(&nx, 1, [](int64_t) {});
    }
    if (ff) std::fclose(ff);
    std::printf("gen:");
    for (int t : gen) std::printf(" %d", t);
    std::printf("\n");
    std::fprintf(stderr, "tinystrata: prompt %zu tokens in %.1f ms (%.1f tok/s), %zu generated in %.1f ms (%.1f tok/s)\n",
                 prompt.size(), pp_ms, prompt.size() / (pp_ms / 1000.0), gen.size(), ms_since(t1),
                 gen.size() / (ms_since(t1) / 1000.0));
    return 0;
}
