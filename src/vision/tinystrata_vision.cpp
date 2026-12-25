// Image encoder adapted from Niko1221/Strata tools/vision/strata_vision.cpp.
// Source: 296b59d2f73c8f04a805df29c2fa97655adace78 (MIT).
// AMD backend selection follows Strata cbfd5b926b794b356195d3cb600191b0c3567540.
// Copyright (c) 2026 Niko1221 and the Strata contributors. See LICENSE and NOTICE.
//
// Turns an image into the embeddings the text model reads in place of its <|image_pad|> tokens, with llama.cpp's
// mtmd library and the model's mmproj file (vision encoder + projector).  The engine does the rest: it places the
// rows at the image's pad tokens. Qwen uses a 2-D M-RoPE grid; Gemma uses a 1-D span and image attention.
//
//   tinystrata-vision --mmproj <mmproj.gguf> --model <text model .gguf, first split> [--gpu] [--threads N]
//                 [--device GPU_NAME] [--max-tokens N] [--min-tokens N] [--flash-attn on|off|auto]
// Flash attention defaults to auto, and to off on the CPU when ggml is built with AVX-512 (see main).
//
// Resident: prints "READY <n_embd>", then per stdin line
//   ENC <image path> <output path>   ->  "OK <n_tokens> <nx> <ny> <ms>"  or  "ERR <message>"
//   QUIT
// The output file is  int32 {0x31455653 'SVE1', n_tokens, nx, ny, n_embd}  then float32 [n_tokens][n_embd],
// Qwen row i has grid position (x = i % nx, y = i / nx); Gemma writes nx=n_tokens, ny=1.
// The text model is opened vocab-only (no weights).
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "strata/common/utf8_args.hpp"
#include "strata/vision/image.hpp"
#include "strata/vision/protocol.hpp"
#ifdef TINYSTRATA_VISION_SYCL
#include "strata/vision/intel_device.hpp"
#include "intel-vision-source.hpp"
#endif

#include <algorithm>
#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

#if defined(TINYSTRATA_VISION_HIP)
constexpr const char* gpu_backend = "ROCm";
#elif defined(TINYSTRATA_VISION_SYCL)
constexpr const char* gpu_backend = "SYCL";
#else
constexpr const char* gpu_backend = "CUDA";
#endif

#ifdef TINYSTRATA_VISION_SYCL
std::string json_text(const std::string& value) {
    constexpr char hex[] = "0123456789abcdef";
    std::string result = "\"";
    for (unsigned char c : value) {
        if (c == '"' || c == '\\') { result += '\\'; result += char(c); }
        else if (c < 32) { result += "\\u00"; result += hex[c >> 4]; result += hex[c & 15]; }
        else result += char(c);
    }
    return result + '"';
}
bool valid_luid(const std::string& value) {
    if (value.size() != 17 || value[8] != ':') return false;
    for (size_t i = 0; i < value.size(); ++i)
        if (i != 8 && !std::isxdigit(static_cast<unsigned char>(value[i]))) return false;
    return true;
}
void print_device(const char* name, const strata::intel::DeviceInfo& identity) {
    std::printf("{\"name\":%s,\"description\":%s,\"vendor_id\":%u,\"device_id\":%u,"
                "\"integrated\":%s,\"adapter_luid\":%s,\"adapter_node_mask\":%u}",
        json_text(name).c_str(), json_text(identity.name).c_str(), identity.vendor_id, identity.device_id,
        identity.integrated ? "true" : "false", json_text(identity.adapter_luid).c_str(), identity.adapter_node_mask);
}
#endif

void quiet_log(ggml_log_level level, const char* text, void*) {
    if (level >= GGML_LOG_LEVEL_WARN || std::strstr(text, "CLIP using ") ||
        std::getenv("TINYSTRATA_VISION_MEMORY_DIAGNOSTICS")) std::fputs(text, stderr);
}

// Clover uses the original Qwen3.6 input interface. Other
// projector geometries and intermediate DeepStack features are unsupported.
bool clover_projector_compatible(const std::string& path) {
    gguf_init_params params{true, nullptr};
    gguf_context* metadata = gguf_init_from_file(path.c_str(), params);
    if (!metadata) return false;
    const int64_t kind = gguf_find_key(metadata, "clip.projector_type");
    const int64_t width = gguf_find_key(metadata, "clip.vision.projection_dim");
    const int64_t merge = gguf_find_key(metadata, "clip.vision.spatial_merge_size");
    bool valid = kind >= 0 && gguf_get_kv_type(metadata, kind) == GGUF_TYPE_STRING &&
                 std::strcmp(gguf_get_val_str(metadata, kind), "qwen3vl_merger") == 0 &&
                 width >= 0 && gguf_get_kv_type(metadata, width) == GGUF_TYPE_UINT32 &&
                 gguf_get_val_u32(metadata, width) == 2048 &&
                 merge >= 0 && gguf_get_kv_type(metadata, merge) == GGUF_TYPE_UINT32 &&
                 gguf_get_val_u32(metadata, merge) == 2;
    const int64_t deepstack = gguf_find_key(metadata, "clip.vision.is_deepstack_layers");
    if (valid && deepstack >= 0) {
        valid = gguf_get_kv_type(metadata, deepstack) == GGUF_TYPE_ARRAY &&
                gguf_get_arr_type(metadata, deepstack) == GGUF_TYPE_BOOL;
        if (valid) {
            const auto* flags = static_cast<const uint8_t*>(gguf_get_arr_data(metadata, deepstack));
            for (size_t i = 0; i < gguf_get_arr_n(metadata, deepstack); ++i) valid = valid && flags[i] == 0;
        }
    }
    gguf_free(metadata);
    return valid;
}

}  // namespace

int vision_main(int argc, char** argv) {
    std::string mmproj, model, device_name;
    bool gpu = false, capabilities = false;
#ifdef TINYSTRATA_VISION_SYCL
    std::string device_luid;
    bool device_info = false;
#endif
    int threads = 0, max_tokens = 0, min_tokens = 0;
    llama_flash_attn_type fa = LLAMA_FLASH_ATTN_TYPE_AUTO;
    bool fa_given = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--mmproj") mmproj = next();
        else if (a == "--model") model = next();
        else if (a == "--gpu") gpu = true;
        else if (a == "--device") device_name = next();
        else if (a == "--capabilities") capabilities = true;
#ifdef TINYSTRATA_VISION_SYCL
        else if (a == "--device-info") device_info = true;
        else if (a == "--device-luid") {
            device_luid = next();
            if (!valid_luid(device_luid)) throw std::invalid_argument("--device-luid requires eight hex digits, colon, eight hex digits");
            for (char& c : device_luid) c = char(std::tolower(static_cast<unsigned char>(c)));
        }
#endif
        else if (a == "--threads") threads = std::atoi(next().c_str());
        else if (a == "--max-tokens") max_tokens = std::atoi(next().c_str());
        else if (a == "--min-tokens") min_tokens = std::atoi(next().c_str());   // mtmd image_min_tokens (#767)
        else if (a == "--flash-attn") {   // FA keeps K and V in FP16; off = the attention in FP32
            const std::string v = next();
            fa = v == "on" ? LLAMA_FLASH_ATTN_TYPE_ENABLED : v == "off" ? LLAMA_FLASH_ATTN_TYPE_DISABLED
                                                                        : LLAMA_FLASH_ATTN_TYPE_AUTO;
            fa_given = true;
        }
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (capabilities) {
#if defined(TINYSTRATA_VISION_CUDA)
        std::puts("{\"cuda\":true,\"hip\":false,\"backend\":\"cuda\"}");
#elif defined(TINYSTRATA_VISION_HIP)
        std::puts("{\"cuda\":false,\"hip\":true,\"backend\":\"hip\"}");
#elif defined(TINYSTRATA_VISION_SYCL)
        std::printf("{\"cuda\":false,\"hip\":false,\"sycl\":true,\"cpu\":false,\"backend\":\"sycl\",\"device_luid\":true,\"warmup_before_ready\":true,\"input_protocol\":\"enc-tabs\",\"count_dimensions\":true,%s}\n", strata::vision::source_metadata_json);
#else
        std::puts("{\"cuda\":false,\"hip\":false,\"backend\":\"cpu\"}");
#endif
        return 0;
    }
#ifdef TINYSTRATA_VISION_SYCL
    if (device_info) {
        llama_log_set(quiet_log, nullptr);
        llama_backend_init();
        std::printf("{\"schema\":1,\"backend\":\"sycl\",\"devices\":[");
        bool first = true;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            const auto d = ggml_backend_dev_get(i);
            const auto type = ggml_backend_dev_type(d);
            if ((type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) ||
                std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(d)), gpu_backend)) continue;
            try {
                const auto identity = strata::vision::intel_device(ggml_backend_dev_name(d));
                if (!first) std::putchar(',');
                print_device(ggml_backend_dev_name(d), identity); first = false;
            } catch (const std::exception& error) {
                std::fprintf(stderr, "tinystrata-vision: unavailable Intel device: %s\n", error.what());
            }
        }
        std::puts("]}");
        llama_backend_free();
        return first ? 1 : 0;
    }
    // This distribution is a real Intel GPU reader. CPU mode requires a
    // separately built CPU reader; do not relabel a failed GPU launch as CPU.
    if (!gpu) {
        std::puts("ERR Intel SYCL vision requires --gpu; CPU vision requires a CPU encoder executable");
        return 2;
    }
#endif
    if (mmproj.empty() || model.empty()) {
        std::fprintf(stderr, "usage: tinystrata-vision --mmproj <mmproj.gguf> --model <model.gguf> [--gpu] [--threads N] "
                             "[--device GPU_NAME] [--max-tokens N] [--min-tokens N] [--flash-attn on|off|auto]\n");
        return 2;
    }
    if (!device_name.empty() && !gpu) {
        std::fprintf(stderr, "--device requires --gpu\n");
        return 2;
    }
    bool gemma = false, clover = false;
    uint32_t clover_width = 0;
    {
        gguf_init_params params{true, nullptr};
        gguf_context* metadata = gguf_init_from_file(model.c_str(), params);
        const int64_t arch = metadata ? gguf_find_key(metadata, "general.architecture") : -1;
        if (arch >= 0 && gguf_get_kv_type(metadata, arch) == GGUF_TYPE_STRING) {
            const char* name = gguf_get_val_str(metadata, arch);
            gemma = std::strcmp(name, "gemma4") == 0;
            clover = std::strcmp(name, "clover_moe") == 0;
        }
        const int64_t width = clover ? gguf_find_key(metadata, "clover_moe.embedding_length") : -1;
        if (width >= 0 && gguf_get_kv_type(metadata, width) == GGUF_TYPE_UINT32)
            clover_width = gguf_get_val_u32(metadata, width);
        if (metadata) gguf_free(metadata);
    }
    if (clover && (clover_width != 2048 || !clover_projector_compatible(mmproj))) {
        std::printf("ERR Clover vision requires the Qwen3.6 2048-wide non-DeepStack projector\n");
        std::fflush(stdout);
        return 2;
    }
    // On the CPU the GPU stays unseen: a CUDA build otherwise opens a context there (measured: 0.4-0.7 GB of VRAM,
    // 150-260 expert slots less for the engine beside it).  Before anything reaches the CUDA runtime.
    if (!gpu) {
#ifdef _WIN32
        _putenv_s("CUDA_VISIBLE_DEVICES", "-1");
        _putenv_s("HIP_VISIBLE_DEVICES", "-1");
#else
        setenv("CUDA_VISIBLE_DEVICES", "-1", 1);
        setenv("HIP_VISIBLE_DEVICES", "-1", 1);
#endif
    }
    llama_log_set(quiet_log, nullptr);
    mtmd_helper_log_set(quiet_log, nullptr);
    llama_backend_init();
    ggml_backend_dev_t gpu_device = nullptr;
#ifdef TINYSTRATA_VISION_SYCL
    strata::intel::DeviceInfo gpu_identity;
#endif
    if (gpu) {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t device = ggml_backend_dev_get(i);
            const auto type = ggml_backend_dev_type(device);
            bool supported_type = type == GGML_BACKEND_DEVICE_TYPE_GPU;
#ifdef TINYSTRATA_VISION_SYCL
            supported_type = supported_type || type == GGML_BACKEND_DEVICE_TYPE_IGPU;
#endif
            if (!supported_type ||
                std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(device)), gpu_backend) != 0) continue;
            if (!device_name.empty() && device_name != ggml_backend_dev_name(device)) continue;
#ifdef TINYSTRATA_VISION_SYCL
            try {
                const auto identity = strata::vision::intel_device(ggml_backend_dev_name(device));
                if (!device_luid.empty() && identity.adapter_luid != device_luid) continue;
                gpu_identity = identity;
            } catch (const std::exception&) { continue; }
#endif
            gpu_device = device;
            break;
        }
        if (!gpu_device) {
            std::printf("ERR GPU vision unavailable: no %s device%s%s\n", gpu_backend,
                        device_name.empty() ? "" : " named ", device_name.c_str());
            std::fflush(stdout);
            llama_backend_free();
            return 1;
        }
        std::fprintf(stderr, "tinystrata-vision: using %s (%s)\n", ggml_backend_dev_name(gpu_device),
                     ggml_backend_dev_description(gpu_device));
#ifdef TINYSTRATA_VISION_SYCL
        std::fprintf(stderr, "tinystrata-vision: backend=sycl vendor_id=%u device_id=%u integrated=%d adapter_luid=%s\n",
            gpu_identity.vendor_id, gpu_identity.device_id, int(gpu_identity.integrated), gpu_identity.adapter_luid.c_str());
#endif
    }

    const auto load_t0 = std::chrono::steady_clock::now();
#if !defined(_WIN32) && !defined(__APPLE__)   // macOS has no posix_fadvise
    // ask the OS for the projector file up front (128 KiB steps) so the loader's sequential reads find it cached;
    // STRATA_READ_AHEAD=0 turns it off, as in the engine
    if (const char* ra = std::getenv("STRATA_READ_AHEAD"); ra == nullptr || std::atoi(ra) != 0) {
        const int fd = open(mmproj.c_str(), O_RDONLY);
        if (fd >= 0) {
            const off_t n = lseek(fd, 0, SEEK_END);
            for (off_t at = 0; at < n; at += (off_t) (128 << 10))
                (void) posix_fadvise(fd, at, std::min<off_t>((off_t) (128 << 10), n - at), POSIX_FADV_WILLNEED);
            close(fd);
        }
    }
#endif
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model_kv_override overrides[2]{};
    if (clover) {
        // Only architecture dispatch is overridden in memory, strictly for
        // vocab_only loading. The actual Clover token IDs, token strings, BPE
        // merges and pre-tokenizer remain those in its original GGUF. No Qwen
        // model/carrier is copied and no text weights are opened or evaluated.
        overrides[0].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
        std::strcpy(overrides[0].key, "general.architecture");
        std::strcpy(overrides[0].val_str, "qwen35moe");
        mp.kv_overrides = overrides;
        std::fprintf(stderr, "tinystrata-vision: Clover vocabulary compatibility (original tokenizer, no text weights)\n");
    }
    llama_model* text = llama_model_load_from_file(model.c_str(), mp);
    if (!text) { std::printf("ERR cannot open the text model %s\n", model.c_str()); std::fflush(stdout); return 1; }
    if (clover) {
        const llama_vocab* vocab = llama_model_get_vocab(text);
        const auto token_is = [&](int32_t id, const char* expected) {
            if (!vocab || id < 0 || id >= llama_vocab_n_tokens(vocab)) return false;
            const char* value = llama_vocab_get_text(vocab, id);
            return value && std::strcmp(value, expected) == 0;
        };
        if (!token_is(151669, "<|mask|>") || !token_is(248053, "<|vision_start|>") ||
            !token_is(248054, "<|vision_end|>") || !token_is(248056, "<|image_pad|>")) {
            std::printf("ERR Clover vocabulary has incompatible mask or image token IDs\n");
            std::fflush(stdout);
            llama_model_free(text);
            llama_backend_free();
            return 1;
        }
    }

    mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = gpu;
    cp.device = gpu_device; // An explicit device makes failed GPU initialization an error, never a CPU fallback.
    cp.print_timings = false;
    cp.warmup = false;
    // On the CPU "auto" turns flash attention on.  ggml's fast (tiled) CPU kernel for it needs the head size, 72 in this
    // encoder, to be a multiple of the vector width: 8 floats with AVX2 (the release builds), 16 with AVX-512 (a build
    // from source on a CPU that has it), where ggml falls back to a kernel that is several times slower and accumulates
    // in FP16.  A 1024x1024 picture on a Ryzen 7 7700X, 8 threads: AVX2 8-10 s with it, 14-15 s without; AVX-512 44 s
    // with it (26% off the FP32 attention's output), 13 s without.
    if (!gpu && !fa_given && ggml_cpu_has_avx512()) fa = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.flash_attn_type = fa;
    // on the CPU without --threads: one per core (mtmd's own default is 4 threads)
    if (threads <= 0 && !gpu) threads = std::max(1u, std::thread::hardware_concurrency() / 2);
    if (threads > 0) cp.n_threads = threads;
    // The pinned Qwen-VL preprocessor already defaults to 4096 output tokens.
    // Making that limit explicit allows the GPU warm-up to reserve its full
    // workspace without reducing the current image resolution.
    const int token_limit = max_tokens > 0 ? max_tokens : gemma ? 1120 : 4096;
    if (min_tokens > token_limit) {
        std::printf("ERR image min tokens exceeds max tokens\n"); std::fflush(stdout); return 1;
    }
    cp.image_max_tokens = token_limit;
    if (min_tokens > 0) cp.image_min_tokens = min_tokens;
    else if (gemma) cp.image_min_tokens = std::min(70, token_limit);
    mtmd_context* ctx = mtmd_init_from_file(mmproj.c_str(), text, cp);
    if (!ctx || !mtmd_support_vision(ctx)) {
        std::printf("ERR cannot load the vision encoder %s\n", mmproj.c_str());
        std::fflush(stdout);
        return 1;
    }
    std::fprintf(stderr, "tinystrata-vision: model files loaded in %.1f s\n",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - load_t0).count());
    // a vocab-only model reports no hparams, so the width comes from the projector: its output is the model's input
    int n_embd = 0, patch_size = 0, merge_size = 0;
    {
        gguf_init_params gp{true, nullptr};
        gguf_context* gg = gguf_init_from_file(mmproj.c_str(), gp);
        const int64_t k = gg ? gguf_find_key(gg, "clip.vision.projection_dim") : -1;
        if (k >= 0) n_embd = (int) gguf_get_val_u32(gg, k);
        const int64_t patch = gg ? gguf_find_key(gg, "clip.vision.patch_size") : -1;
        const int64_t merge = gg ? gguf_find_key(gg, "clip.vision.spatial_merge_size") : -1;
        if (patch >= 0) patch_size = (int) gguf_get_val_u32(gg, patch);
        if (merge >= 0) merge_size = (int) gguf_get_val_u32(gg, merge);
        if (gemma) {
            // Gemma4V pools 3x3 patches; unified V performs that merge in the
            // patch convolution. Match mtmd's projector metadata handling.
            const int64_t factor = gg ? gguf_find_key(gg, "clip.vision.projector.scale_factor") : -1;
            merge_size = factor >= 0 ? (int) gguf_get_val_u32(gg, factor) : 3;
        }
        if (gg) gguf_free(gg);
    }
    if (n_embd <= 0) { std::printf("ERR the vision encoder has no projection_dim\n"); std::fflush(stdout); return 1; }
    // Warm up at the LARGEST picture before READY: the encoder's GPU work buffers are allocated now, not at the first
    // real picture.  The server starts this process before the engine, so the engine sizes its expert cache from
    // what is really left; allocating ~1 GB later, on a GPU the engine has filled, made Windows page GPU memory and
    // the engine crawl to a standstill. Use the configured full token capacity,
    // with dimensions aligned to the projector's patch/merge sizes.
    // On the CPU there is no VRAM to reserve, and the warm-up would only delay the engine's start by one encode
    // (~6 s at 1,024 tokens).
    if (!gpu) std::fprintf(stderr, "tinystrata-vision: on the CPU, %d threads, no warm-up\n", threads);
    else {
        const auto warm_t0 = std::chrono::steady_clock::now();
        if (patch_size <= 0 || merge_size <= 0) {
            std::printf("ERR GPU vision warm-up failed: missing patch or merge size\n"); std::fflush(stdout); return 1;
        }
        int nx = std::max(1, (int) std::sqrt((double) token_limit));
        while (token_limit % nx != 0) --nx;
        const int ny = token_limit / nx;
        const uint32_t width = (uint32_t) nx * patch_size * merge_size;
        const uint32_t height = (uint32_t) ny * patch_size * merge_size;
        std::vector<unsigned char> rgb((size_t) width * height * 3, 128);
        mtmd_bitmap* bm = mtmd_bitmap_init(width, height, rgb.data());
        mtmd_input_chunks* chunks = mtmd_input_chunks_init();
        const std::string marker = mtmd_default_marker();
        mtmd_input_text txt{marker.c_str(), marker.size(), false, true};
        const mtmd_bitmap* bms[1] = {bm};
        int warm_tokens = 0;
        bool warm_ok = false;
        if (bm && mtmd_tokenize(ctx, chunks, &txt, bms, 1) == 0) {
            for (size_t c = 0; c < mtmd_input_chunks_size(chunks); ++c) {
                const mtmd_input_chunk* ch = mtmd_input_chunks_get(chunks, c);
                if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                    warm_tokens = (int) mtmd_input_chunk_get_n_tokens(ch);
                    warm_ok = warm_tokens == token_limit && mtmd_encode_chunk(ctx, ch) == 0;
                    break;
                }
            }
        }
        std::fprintf(stderr, "tinystrata-vision: warmed up at %d image tokens in %.1f s\n", warm_tokens,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - warm_t0).count());
        mtmd_input_chunks_free(chunks);
        if (bm) mtmd_bitmap_free(bm);
        if (!warm_ok) {
            std::printf("ERR GPU vision warm-up failed at %d/%d image tokens\n", warm_tokens, token_limit);
            std::fflush(stdout);
            mtmd_free(ctx); llama_model_free(text); llama_backend_free();
            return 1;
        }
    }
#ifdef TINYSTRATA_VISION_SYCL
    strata::intel::print_memory("vision_ready", gpu_identity);
#endif
    std::printf("READY %d\n", n_embd);
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line == "QUIT") break;
        if (line.substr(0, 5) == "COUNT") {
            uint32_t width = 0, height = 0;
            if (!strata::vision::parse_count(line, width, height)) {
                std::printf("ERR expected: COUNT followed by tab-separated positive image dimensions\n");
                std::fflush(stdout); continue;
            }
            // Pinned MTMD explicitly supports null-data bitmaps as token-count
            // placeholders. Tokenization performs CPU geometry preprocessing;
            // no pixels, output embeddings, or GPU graph are allocated/evaluated.
            mtmd_bitmap* bitmap = mtmd_bitmap_init(width, height, nullptr);
            mtmd_input_chunks* counted = mtmd_input_chunks_init();
            std::string error;
            size_t n = 0; int nx = 0, ny = 0;
            try {
                const std::string marker = mtmd_default_marker();
                const mtmd_input_text text{marker.c_str(), marker.size(), false, true};
                const mtmd_bitmap* bitmaps[1] = {bitmap};
                if (!bitmap || !counted || mtmd_tokenize(ctx, counted, &text, bitmaps, 1) != 0) error = "image dimensions could not be preprocessed";
                for (size_t i = 0; error.empty() && i < mtmd_input_chunks_size(counted); ++i) {
                    const auto* chunk = mtmd_input_chunks_get(counted, i);
                    if (mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue;
                    if (n != 0) { error = "dimensions produced more than one image chunk"; break; }
                    n = mtmd_input_chunk_get_n_tokens(chunk);
                    if (n == 0 || n > size_t(token_limit)) { error = "image dimensions exceed vision capacity"; break; }
                    const auto* tokens = mtmd_input_chunk_get_tokens_image(chunk);
                    const auto last = mtmd_image_tokens_get_decoder_pos(tokens, 0, n - 1);
                    nx = gemma ? int(n) : int(last.x) + 1; ny = gemma ? 1 : int(last.y) + 1;
                    if (int64_t(nx) * ny != int64_t(n) ||
                        (gemma && (last.x != uint32_t(n - 1) || last.y != uint32_t(n - 1)))) error = "image decoder positions do not match the model";
                }
                if (error.empty() && n == 0) error = "dimensions produced no image chunk";
            } catch (const std::exception&) { error = "image dimensions could not be counted"; }
            if (counted) mtmd_input_chunks_free(counted);
            if (bitmap) mtmd_bitmap_free(bitmap);
            if (error.empty()) std::printf("TOKENS %zu %d %d\n", n, nx, ny);
            else std::printf("ERR %s\n", error.c_str());
            std::fflush(stdout); continue;
        }
        std::string img, out;
        if (!strata::vision::parse_enc(line, img, out)) { std::printf("ERR expected: ENC <image> <output>, or tab-separated ENC fields\n"); std::fflush(stdout); continue; }
        const auto t0 = std::chrono::steady_clock::now();
        mtmd_bitmap* bitmap = nullptr;
        if (FILE* file = strata::paths::fopen(img.c_str(), "rb")) {
            int width, height;
            auto pixels = strata::vision::read_rgb(file, width, height);
            std::fclose(file);
            if (pixels) bitmap = mtmd_bitmap_init(width, height, pixels.get());
        }
        if (!bitmap) { std::printf("ERR cannot read the image %s\n", img.c_str()); std::fflush(stdout); continue; }
        mtmd_input_chunks* chunks = mtmd_input_chunks_init();
        const std::string prompt = mtmd_default_marker();
        mtmd_input_text txt{prompt.c_str(), prompt.size(), false, true};
        const mtmd_bitmap* bm[1] = {bitmap};
        std::string err;
        const mtmd_input_chunk* ichunk = nullptr;
        if (mtmd_tokenize(ctx, chunks, &txt, bm, 1) != 0) err = "the image could not be preprocessed";
        for (size_t c = 0; err.empty() && c < mtmd_input_chunks_size(chunks); ++c) {
            const mtmd_input_chunk* ch = mtmd_input_chunks_get(chunks, c);
            if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_IMAGE) ichunk = ch;
        }
        if (err.empty() && !ichunk) err = "no image chunk";
        if (err.empty()) {
            const size_t n = mtmd_input_chunk_get_n_tokens(ichunk);
            // Pathological thin images can exceed mtmd's nominal pixel cap
            // because its resize clamps the shorter side to one patch group.
            // Refuse them before GPU allocation can outgrow the warmed budget.
            if (n == 0 || n > (size_t) token_limit)
                err = "image needs " + std::to_string(n) + " tokens; vision capacity is " + std::to_string(token_limit);
        }
        if (err.empty() && mtmd_encode_chunk(ctx, ichunk) != 0) err = "the vision encoder failed";
        if (err.empty()) {
            const mtmd_image_tokens* it = mtmd_input_chunk_get_tokens_image(ichunk);
            const int n = (int) mtmd_input_chunk_get_n_tokens(ichunk);
            // the grid from the decoder positions (nx/ny getters are deprecated): x and y of the last token
            const mtmd_decoder_pos last = mtmd_image_tokens_get_decoder_pos(it, 0, (size_t) n - 1);
            const int nx = gemma ? n : (int) last.x + 1, ny = gemma ? 1 : (int) last.y + 1;
            if ((int64_t) nx * ny != n ||
                (gemma && (last.x != (uint32_t) (n - 1) || last.y != (uint32_t) (n - 1))))
                err = "the image decoder positions do not match the model (" + std::to_string(n) + " tokens)";
            const float* embd = mtmd_get_output_embd(ctx);
            FILE* f = err.empty() ? strata::paths::fopen(out.c_str(), "wb") : nullptr;
            if (err.empty() && !f) err = "cannot write " + out;
            if (f) {
                const int32_t hdr[5] = {0x31455653, n, nx, ny, n_embd};
                const bool ok = std::fwrite(hdr, sizeof hdr, 1, f) == 1 &&
                                std::fwrite(embd, sizeof(float) * (size_t) n_embd, (size_t) n, f) == (size_t) n;
                std::fclose(f);
                if (!ok) err = "short write to " + out;
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (ok) std::printf("OK %d %d %d %.0f\n", n, nx, ny, ms);
            }
        }
        if (!err.empty()) std::printf("ERR %s\n", err.c_str());
        std::fflush(stdout);
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bitmap);
    }
    mtmd_free(ctx);
    llama_model_free(text);
    llama_backend_free();
    return 0;
}

int main(int argc, char** argv) {
    try {
        // GGML/MTMD filename arguments already follow a UTF-8 contract.
        strata::paths::Utf8Arguments arguments(argc, argv);
        return vision_main(arguments.argc(), arguments.argv());
    } catch (const std::exception& error) {
        std::fprintf(stderr, "tinystrata-vision: %s\n", error.what());
        return 2;
    }
}
