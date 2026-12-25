#pragma once

#include "stb/stb_image.h"

#include <cstdio>
#include <cstring>
#include <memory>

namespace strata::vision {

using pixels = std::unique_ptr<stbi_uc, decltype(&stbi_image_free)>;

// MTMD normally asks stb for RGB, dropping PNG transparency. Match the white
// background used by the API's other transparent image formats. The API's
// scratch files have a generic .img extension, so check the bytes.
inline pixels read_rgb(std::FILE* file, int& width, int& height) {
    unsigned char signature[8];
    const bool png = std::fread(signature, 1, sizeof signature, file) == sizeof signature &&
                     std::memcmp(signature, "\x89PNG\r\n\x1a\n", sizeof signature) == 0;
    if (std::fseek(file, 0, SEEK_SET) != 0) return pixels(nullptr, stbi_image_free);
    pixels data(stbi_load_from_file(file, &width, &height, nullptr, png ? STBI_rgb_alpha : STBI_rgb),
                stbi_image_free);
    if (!data || !png) return data;

    // Compact in place. Asking for RGBA also covers grayscale and palette
    // transparency, including PNG tRNS without an explicit alpha channel.
    auto* rgb = data.get();
    const auto* rgba = rgb;
    const size_t count = size_t(width) * size_t(height);
    for (size_t i = 0; i < count; ++i, rgba += 4) {
        const int alpha = rgba[3];
        for (int c = 0; c < 3; ++c)
            *rgb++ = static_cast<stbi_uc>((rgba[c] * alpha + 255 * (255 - alpha) + 127) / 255);
    }
    return data;
}

} // namespace strata::vision
