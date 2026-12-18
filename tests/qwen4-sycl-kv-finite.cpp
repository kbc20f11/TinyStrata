// Host-only SYCL regression. Compile with the patched engine/sycl/include,
// engine/include and Level Zero include paths from the Qwen4 build.
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/tinystrata_kv_q8.hpp"
#include <cmath>
#include <cstdio>
#include <limits>

using namespace strata::kernels;

static bool safe_group(float x) {
    const float bounded = finite_kv_input(x);
    const float amax = std::fabs(bounded);
    const auto scale = f32_from_f16(f16_from_f32(amax / 127.0f));
    const auto reconstructed = f32_from_f16(f16_from_f32(127.0f * scale));
    return std::isfinite(reconstructed) && std::isfinite(float(sycl::half(scale * 127.0f))) &&
           (scale != 0.0f || amax < 0.000004f);
}

int main() {
    constexpr float maximum = 515.5f * 127.0f;
    constexpr float infinity = std::numeric_limits<float>::infinity();
    const auto old_scale = f32_from_f16(f16_from_f32(65504.0f / 127.0f));
    if (!std::isinf(f32_from_f16(f16_from_f32(127.0f * old_scale)))) return 1;
    for (float magnitude : {maximum, 65499.0f, 65504.0f, 1.0e7f, std::numeric_limits<float>::max()}) {
        for (float x : {-magnitude, magnitude}) {
            if (finite_kv_input(x) != std::copysign(maximum, x) || !safe_group(x)) return 2;
        }
    }
    for (unsigned bits = 0; bits < 65536; ++bits) {
        const float x = f32_from_f16(static_cast<uint16_t>(bits));
        if (!std::isfinite(x)) continue;
        if (std::fabs(x) < maximum && finite_kv_input(x) != x) return 3;
        if (!safe_group(x)) return 4;
    }
    if (!std::isnan(finite_kv_input(std::numeric_limits<float>::quiet_NaN())) ||
        finite_kv_input(infinity) != infinity || finite_kv_input(-infinity) != -infinity) return 5;
    std::puts("Qwen4 SYCL int8 KV half reconstruction passed");
}
