#include "ink_backend.h"

#include <cstdio>

int main() {
    using ink2::BackendOpts;
    using ink2::KvDtype;
    using ink2::cuda_gpu_first_auto_kv;
    using ink2::hip_gpu_first_auto_fp8;

    BackendOpts opts;
    opts.kv_gpu_first = true;
    // The managed context targets for 8, 12, 16 and 24 GB, plus a shorter override.
    for (const int context : {65536, 131072, 262144, 32768}) {
        opts.max_ctx = context;
        for (const bool draft : {false, true}) {
            opts.enable_dspark = draft;
            if (cuda_gpu_first_auto_kv(opts, 89) != KvDtype::FP8_E4M3 ||
                cuda_gpu_first_auto_kv(opts, 120) != KvDtype::FP8_E4M3 ||
                cuda_gpu_first_auto_kv(opts, 80) != KvDtype::K8V8 ||
                cuda_gpu_first_auto_kv(opts, 86) != KvDtype::K8V8 ||
                cuda_gpu_first_auto_kv(opts, 87) != KvDtype::K8V8 ||
                !hip_gpu_first_auto_fp8(opts, true, true)) {
                std::fprintf(stderr, "Managed KV precision changed at context %d, draft=%d\n", context, draft);
                return 1;
            }
        }
    }

    if (cuda_gpu_first_auto_kv(opts, 75) || hip_gpu_first_auto_fp8(opts, true, false) ||
        hip_gpu_first_auto_fp8(opts, false, true)) return 1;
    opts.kv_dtype_auto = false;
    opts.kv_dtype = KvDtype::FP16;
    if (cuda_gpu_first_auto_kv(opts, 89) || cuda_gpu_first_auto_kv(opts, 86) ||
        hip_gpu_first_auto_fp8(opts, true, true)) return 1;
    opts.kv_dtype_auto = true;
    opts.kv_gpu_first = false;
    if (cuda_gpu_first_auto_kv(opts, 120)) return 1;
    std::puts("PASS Inkling managed KV settings across context sizes, GPU families, and overrides");
}
