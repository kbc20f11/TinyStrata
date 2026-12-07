#pragma once

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>

namespace strata::common {

// Host scratch for the residual between prompt chunks. The engine drains the
// copy streams before resizing or releasing it. Pageable fallback can make
// stream copies block on the host, but uses the same device-side ordering.
class PrefillHostBuffer {
public:
    enum class Policy { Pinned, PageableFallback };

    explicit PrefillHostBuffer(Policy policy = Policy::Pinned) : policy_(policy) {}
    ~PrefillHostBuffer() { (void) release(); }
    PrefillHostBuffer(const PrefillHostBuffer&) = delete;
    PrefillHostBuffer& operator=(const PrefillHostBuffer&) = delete;

    float* data() const { return data_; }
    void reset() noexcept { (void) release(); }

    void ensure(int needed, int preferred, size_t row_bytes) {
        if (rows_ >= needed) return;
        if (preferred < needed || row_bytes == 0 ||
            size_t(preferred) > std::numeric_limits<size_t>::max() / row_bytes)
            throw std::invalid_argument("invalid prompt residual host buffer size");
        if (const auto status = release(); status != cudaSuccess)
            fail("freeing prompt residual host buffer", status);

        auto status = pin(preferred, row_bytes);
        if (status == cudaSuccess) return;
        if (!allocation_failure(status)) fail("allocating prompt residual host buffer", status);
        if (policy_ == Policy::Pinned) {
            // Match hmalloc's retries for transient pinning failures.
            for (int retry = 0; retry < 3; ++retry) {
                std::this_thread::sleep_for(std::chrono::milliseconds(250));
                status = pin(preferred, row_bytes);
                if (status == cudaSuccess) return;
                if (!allocation_failure(status)) break;
            }
            fail("allocating prompt residual host buffer", status);
        }

        // Avoid pinning an entire rounded-up chunk if the request is smaller.
        if (needed != preferred) {
            status = pin(needed, row_bytes);
            if (status == cudaSuccess) return;
            if (!allocation_failure(status)) fail("allocating prompt residual host buffer", status);
        }
        auto* p = static_cast<float*>(std::malloc(size_t(needed) * row_bytes));
        if (!p) throw std::bad_alloc();
        data_ = p;
        rows_ = needed;
        pageable_ = true;
        std::fprintf(stderr, "prompt residual host buffer: pinning failed (%s); using pageable memory\n",
                     cudaGetErrorString(status));
    }

private:
    static bool allocation_failure(cudaError_t status) {
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
        constexpr auto already_mapped = hipErrorAlreadyMapped;
        constexpr auto invalid_value = hipErrorInvalidValue;
#else
        constexpr auto already_mapped = cudaErrorAlreadyMapped;
        constexpr auto invalid_value = cudaErrorInvalidValue;
#endif
        return status == cudaErrorMemoryAllocation || status == invalid_value || status == already_mapped;
    }

    [[noreturn]] static void fail(const char* what, cudaError_t status) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }

    cudaError_t pin(int rows, size_t row_bytes) {
        void* p = nullptr;
        const auto status = cudaMallocHost(&p, size_t(rows) * row_bytes);
        if (status == cudaSuccess) {
            data_ = static_cast<float*>(p);
            rows_ = rows;
        } else {
            (void) cudaGetLastError();
        }
        return status;
    }

    cudaError_t release() noexcept {
        auto* p = data_;
        const bool pageable = pageable_;
        data_ = nullptr;
        rows_ = 0;
        pageable_ = false;
        if (!p) return cudaSuccess;
        if (pageable) {
            std::free(p);
            return cudaSuccess;
        }
        const auto status = cudaFreeHost(p);
        if (status != cudaSuccess) (void) cudaGetLastError();
        return status;
    }

    Policy policy_;
    float* data_ = nullptr;
    int rows_ = 0;
    bool pageable_ = false;
};

}  // namespace strata::common
