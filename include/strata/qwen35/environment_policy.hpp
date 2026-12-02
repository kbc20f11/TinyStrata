// TinyStrata environment choices; explicit settings always take precedence.
#pragma once
#include <cstddef>
#include "strata/common/context_policy.hpp"

namespace strata::qwen35::environment_policy {
constexpr int kAutomaticKv = -1;
constexpr int kCloverAutomaticKv = -2;
constexpr int kInt8Kv = 2;
constexpr int kNativeFp8Kv = 3;

// Installed capacity determines context. Free memory determines Expert placement.
constexpr int context_for_total_vram(std::size_t total_bytes) {
    return strata::context_policy::for_total_vram(total_bytes);
}

constexpr int resolve_context(int requested, std::size_t total_bytes) {
    return requested == 0 ? context_for_total_vram(total_bytes) : requested;
}

constexpr bool cuda_ada_or_newer(int compute_capability) {
    return compute_capability >= 89;
}

constexpr bool clover_auto_fp8_eligible(int gpu_cc, std::size_t total_bytes, int context) {
    constexpr std::size_t gib = std::size_t{1} << 30;
    return cuda_ada_or_newer(gpu_cc) && total_bytes >= 15 * gib && total_bytes <= 25 * gib && context == 262144;
}

// `native_fp8_available` includes the active device, the compiled kernel image
// and the shared-memory requirement, not only the GPU product name.
constexpr int resolve_kv(int requested, bool supported_shape, bool native_fp8_available) {
    return requested != kAutomaticKv ? requested
         : supported_shape && native_fp8_available ? kNativeFp8Kv : kInt8Kv;
}
} // namespace strata::qwen35::environment_policy
