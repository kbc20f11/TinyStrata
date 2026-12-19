// Qwen3.6 operation semantics follow TinyStrata's q36_engine.cu, originally
// adapted from Niko1221/Strata (MIT; see LICENSE and NOTICE).
#include "strata/intel/qwen_ops.hpp"
#include "strata/intel/quant.hpp"
#include <cstddef>
#include <stdexcept>
#include <type_traits>

namespace strata::intel {
namespace {
void require_in_order(const sycl::queue& queue) {
    if (!queue.has_property<sycl::property::queue::in_order>())
        throw std::invalid_argument("Qwen SYCL operations require an in-order queue");
}
template<int Type> constexpr size_t row_bytes(size_t width) {
    if constexpr (Type == 0) return width * 4;
    if constexpr (Type == 1 || Type == 30) return width * 2;
    if constexpr (Type == 2) return width / 32 * 18;
    if constexpr (Type == 8) return width / 32 * 34;
    if constexpr (Type == 14) return width / 256 * 210;
    if constexpr (Type == 12) return width / 256 * 144;
    if constexpr (Type == 18) return width / 256 * 98;
    if constexpr (Type == 10) return width / 256 * 84;
    if constexpr (Type == 11 || Type == 21) return width / 256 * 110;
    if constexpr (Type == 22) return width / 256 * 82;
    if constexpr (Type == 23) return width / 256 * 136;
}
// One 16-lane subgroup owns a row. Each lane decodes eight adjacent
// elements, allowing the compiler to reuse IQ codebook entries and scales.
// Independent accumulators avoid a long FMA dependency chain.
template<int Type, int Tile, bool ExactDense = false> sycl::event packed_product(sycl::queue& q, const uint8_t* w, const float* input, float* output,
    int rows, int width, int tokens, const int32_t* ids = nullptr, int picks = 1, bool separate_inputs = false) {
    static_assert(!ExactDense || (Type == 2 && Tile >= 2 && Tile <= 4));
    constexpr size_t group = 128, subgroup = 16, rows_per_group = group / subgroup, pack = 8;
    const size_t stride = row_bytes<Type>(size_t(width));
    const size_t entries = ExactDense ? size_t(rows) :
        ids ? size_t(tokens) * picks * rows : size_t((tokens + Tile - 1) / Tile) * rows;
    return q.parallel_for(sycl::nd_range<1>(((entries + rows_per_group - 1) / rows_per_group) * group, group),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const auto sg = it.get_sub_group();
        const size_t entry = it.get_group_linear_id() * rows_per_group + sg.get_group_linear_id();
        if (entry >= entries) return; // Uniform within this subgroup.
        const size_t row = ExactDense ? entry : entry % rows;
        const size_t lane = sg.get_local_linear_id(), pick = ExactDense ? 0 : entry / rows;
        const size_t first = ExactDense ? 0 : ids ? pick / picks : pick * Tile;
        const uint8_t* weight = w + (!ExactDense && ids ? size_t(ids[pick]) * rows + row : row) * stride;
        float acc[Tile][pack] = {};
        for (size_t base = lane * pack; base < size_t(width); base += subgroup * pack) {
#pragma unroll
            for (size_t k = 0; k < pack; ++k) {
                // Full Q4_0 blocks guarantee that all eight cells of a live
                // lane are valid in the single-tile verifier specialization.
                const bool cell = ExactDense || base + k < size_t(width);
                const float value = cell ? quant::value<Type>(weight, base + k) : 0.f;
#pragma unroll
                for (size_t t = 0; t < Tile; ++t) {
                    if ((ExactDense || first + t < size_t(tokens)) && cell) {
                        const size_t offset = !ExactDense && ids && separate_inputs ? pick * width : (first + t) * width;
                        acc[t][k] = sycl::fma(value, input[offset + base + k], acc[t][k]);
                    }
                }
            }
        }
#pragma unroll
        for (size_t t = 0; t < Tile; ++t) {
            float sum = acc[t][0];
#pragma unroll
            for (size_t k = 1; k < pack; ++k) sum += acc[t][k];
            sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
            if (lane == 0 && (ExactDense || first + t < size_t(tokens)))
                output[!ExactDense && ids ? entry : (first + t) * rows + row] = sum;
        }
    });
}
template<int Type> sycl::event matvec(sycl::queue& q, const uint8_t* w, const float* x, float* y, int rows, int width) {
    return packed_product<Type, 1>(q, w, x, y, rows, width, 1);
}
template<int Type> sycl::event matmul(sycl::queue& q, const uint8_t* w, const float* x, float* y, int rows, int width, int tokens) {
    return packed_product<Type, 4>(q, w, x, y, rows, width, tokens);
}
template<int Tokens> sycl::event staged_q4_projection(sycl::queue& q, const uint8_t* weights,
    const float* input, float* output, int rows) {
    using Load = sycl::vec<uint32_t, 4>;
    constexpr size_t width = 2816, rows_per_group = 4, subgroup = 16, pack = 8;
    constexpr size_t group = rows_per_group * subgroup, stride = row_bytes<2>(width);
    constexpr size_t vectors = group / subgroup * stride / sizeof(Load);
    static_assert(sizeof(Load) == 16 && stride % sizeof(Load) == 0 && width % (subgroup * pack) == 0);
    return q.submit([&](sycl::handler& handler) {
        sycl::local_accessor<Load, 1> staged(sycl::range<1>(vectors), handler);
        handler.parallel_for(sycl::nd_range<1>(size_t(rows) / rows_per_group * group, group),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t tile = it.get_group_linear_id();
            const auto source = sycl::address_space_cast<sycl::access::address_space::global_space,
                sycl::access::decorated::no>(reinterpret_cast<const uint32_t*>(weights));
            // Read four physically adjacent rows in one coalesced stream.
            for (size_t i = it.get_local_linear_id(); i < vectors; i += group) {
                Load block;
                block.load(tile * vectors + i, source);
                staged[i] = block;
            }
            it.barrier(sycl::access::fence_space::local_space);

            const auto sg = it.get_sub_group();
            const size_t local_row = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
            const auto* bytes = reinterpret_cast<const uint8_t*>(
                staged.template get_multi_ptr<sycl::access::decorated::no>().get());
            const auto* weight = bytes + local_row * stride;
            float acc[Tokens][pack] = {};
            for (size_t base = lane * pack; base < width; base += subgroup * pack) {
#pragma unroll
                for (size_t k = 0; k < pack; ++k) {
                    const float value = quant::value<2>(weight, base + k);
#pragma unroll
                    for (int t = 0; t < Tokens; ++t)
                        acc[t][k] = sycl::fma(value, input[size_t(t) * width + base + k], acc[t][k]);
                }
            }
            const size_t row = tile * rows_per_group + local_row;
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                float sum = acc[t][0];
#pragma unroll
                for (size_t k = 1; k < pack; ++k) sum += acc[t][k];
                sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
                if (lane == 0) output[size_t(t) * rows + row] = sum;
            }
        });
    });
}
template<int Type> sycl::event unpack(sycl::queue& q, const uint8_t* w, float* output, size_t elements) {
    return q.parallel_for(sycl::range<1>(elements), [=](sycl::id<1> index) { output[index[0]] = quant::value<Type>(w, index[0]); });
}
template<int Type> sycl::event unpack_half(sycl::queue& q, const uint8_t* w, sycl::half* output, size_t elements) {
    return q.parallel_for(sycl::range<1>(elements), [=](sycl::id<1> index) { output[index] = sycl::half(quant::value<Type>(w, index[0])); });
}
sycl::event unpack_q4_k_half(sycl::queue& q, const block_q4_K* weights, sycl::half* output, size_t elements) {
    constexpr int lanes = 4, block_elements = 256, items_per_block = block_elements / (2 * lanes);
    return q.parallel_for(sycl::range<1>(elements / (2 * lanes)), [=](sycl::id<1> id) {
        const size_t block_id = id[0] / items_per_block;
        const int item = int(id[0] % items_per_block);
        const int pair = item / (32 / lanes), lane = (item % (32 / lanes)) * lanes;
        const auto& block = weights[block_id];
        const auto low = quant::q4_k_scale(block, pair * 2);
        const auto high = quant::q4_k_scale(block, pair * 2 + 1);
        const float delta = quant::half(block.data.data.d);
        const float minimum = quant::half(block.data.data.dmin);
        const float low_scale = delta * low.scale, high_scale = delta * high.scale;
        const float low_min = minimum * low.minimum, high_min = minimum * high.minimum;
        const auto* codes = block.qs + pair * 32 + lane;
        auto* values = output + block_id * block_elements + pair * 64 + lane;
        // The two groups share the packed nibbles and the block's FP16 metadata.
#pragma unroll
        for (int i = 0; i < lanes; ++i) {
            const uint8_t code = codes[i];
            values[i] = sycl::half(low_scale * (code & 15) - low_min);
            values[32 + i] = sycl::half(high_scale * (code >> 4) - high_min);
        }
    });
}
sycl::event unpack_q6_k_half(sycl::queue& q, const block_q6_K* weights, sycl::half* output, size_t elements) {
    constexpr int lanes = 2, block_elements = 256, items_per_block = block_elements / (4 * lanes);
    return q.parallel_for(sycl::range<1>(elements / (4 * lanes)), [=](sycl::id<1> id) {
        const size_t block_id = id[0] / items_per_block;
        const int item = int(id[0] % items_per_block);
        const int segment = item / (32 / lanes), lane = (item % (32 / lanes)) * lanes;
        const auto& block = weights[block_id];
        const float delta = quant::half(block.d);
        const uint8_t* low = block.ql + segment * 64 + lane;
        const uint8_t* high = block.qh + segment * 32 + lane;
        sycl::half* values = output + block_id * block_elements + segment * 128 + lane;
#pragma unroll
        for (int part = 0; part < 4; ++part) {
            const float scale = delta * block.scales[segment * 8 + part * 2 + lane / 16];
#pragma unroll
            for (int i = 0; i < lanes; ++i) {
                const int lo = (low[(part % 2) * 32 + i] >> (4 * (part / 2))) & 15;
                const int hi = (high[i] >> (2 * part)) & 3;
                values[part * 32 + i] = sycl::half(scale * ((lo | (hi << 4)) - 32));
            }
        }
    });
}
template<int Type> sycl::event unpack_interleaved_iq_half(sycl::queue& q, const uint8_t* weights,
    sycl::half* output, int rows, int width) {
    static_assert(Type == 18 || Type == 21 || Type == 22);
    using Block = std::conditional_t<Type == 22, block_iq2_s,
        std::conditional_t<Type == 21, block_iq3_s, block_iq3_xxs>>;
    constexpr size_t block_words = (sizeof(Block) + 3) / 4;
    const size_t blocks_per_row = size_t(width) / 256;
    return q.parallel_for(sycl::range<2>(size_t(rows), size_t(width) / 8), [=](sycl::id<2> id) {
        const size_t row = id[0], block = id[1] / 32;
        const int octet = int(id[1] % 32), group = octet / 4, in_group = octet % 4;
        // Consecutive words of the same row are 16 rows apart in ExpertInterleaved16.
        const auto* source = weights + (((row / 16) * blocks_per_row + block) * block_words * 16 + row % 16) * 4;
        const auto byte = [=](size_t offset) { return source[(offset / 4) * 64 + offset % 4]; };
        const float delta = quant::half(uint16_t(byte(0)) | (uint16_t(byte(1)) << 8));
        uint32_t grids[2];
        uint8_t signs;
        float multiplier;
        if constexpr (Type == 22) {
            const uint8_t high = byte(offsetof(Block, qh) + group);
            const int code = byte(offsetof(Block, qs) + octet) | (((high >> (2 * in_group)) & 3) << 8);
            const uint64_t grid = iq2s_grid[code];
            grids[0] = uint32_t(grid);
            grids[1] = uint32_t(grid >> 32);
            const int scale = (byte(offsetof(Block, scales) + group) >> (in_group >= 2 ? 4 : 0)) & 15;
            signs = byte(offsetof(Block, qs) + 32 + octet);
            multiplier = delta * (.5f + scale) * .25f;
        } else if constexpr (Type == 21) {
            const uint8_t high = byte(offsetof(Block, qh) + group);
            for (int part = 0; part < 2; ++part) {
                const int code = byte(offsetof(Block, qs) + 2 * octet + part) |
                    (((high >> (2 * in_group + part)) & 1) << 8);
                grids[part] = iq3s_grid[code];
            }
            const int scale = (byte(offsetof(Block, scales) + group / 2) >> (4 * (group % 2))) & 15;
            signs = byte(offsetof(Block, signs) + octet);
            multiplier = delta * (1 + 2 * scale);
        } else {
            const size_t codes = offsetof(Block, qs) + 2 * octet;
            const size_t meta = offsetof(Block, qs) + 64 + 4 * group;
            const uint32_t aux = uint32_t(byte(meta)) | (uint32_t(byte(meta + 1)) << 8) |
                (uint32_t(byte(meta + 2)) << 16) | (uint32_t(byte(meta + 3)) << 24);
            grids[0] = iq3xxs_grid[byte(codes)];
            grids[1] = iq3xxs_grid[byte(codes + 1)];
            signs = ksigns_iq2xs[(aux >> (7 * in_group)) & 127];
            multiplier = delta * (.5f + float(aux >> 28)) * .5f;
        }
        auto* values = output + row * width + id[1] * 8;
        for (int part = 0; part < 2; ++part) {
            for (int lane = 0; lane < 4; ++lane) {
                const int element = part * 4 + lane;
                const int grid = (grids[part] >> (8 * lane)) & 255;
                const float sign = (signs & (1 << element)) ? -1.f : 1.f;
                values[element] = sycl::half(multiplier * grid * sign);
            }
        }
    });
}
template<int Type> sycl::event embedding(sycl::queue& q, const uint8_t* w, const int32_t* ids, float* output, int width, int tokens) {
    const size_t stride = row_bytes<Type>(size_t(width));
    return q.parallel_for(sycl::range<1>(size_t(tokens) * width), [=](sycl::id<1> id) {
        const size_t token = id[0] / width, col = id[0] % width;
        output[id] = quant::value<Type>(w + size_t(ids[token]) * stride, col);
    });
}
template<int Type> sycl::event selected(sycl::queue& q, const uint8_t* w, const int32_t* ids,
    int picks, const float* input, float* output, int rows, int width, bool separate_inputs, int tokens) {
    return packed_product<Type, 1>(q, w, input, output, rows, width, tokens, ids, picks, separate_inputs);
}
void validate_quantized_shape(int type, size_t width) {
    const size_t block = type == 0 || type == 1 || type == 30 ? 1 : type == 2 || type == 8 ? 32 : 256;
    if (!width || width % block) throw std::invalid_argument("Invalid quantized row width");
}
template<int Type> sycl::event grouped_product(sycl::queue& q, const uint8_t* w, ExpertPlan plan,
    const float* input, float* output, int rows, int width, bool separate_inputs) {
    constexpr size_t group = 128, subgroup = 16, rows_per_group = group / subgroup, pack = 8, tile = 4;
    const size_t stride = row_bytes<Type>(size_t(width));
    const size_t capacity = (size_t(plan.tokens) * plan.picks + tile - 1) / tile + plan.experts;
    return q.parallel_for(sycl::nd_range<1>(capacity * ((rows + rows_per_group - 1) / rows_per_group) * group, group),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const auto sg = it.get_sub_group();
        const size_t row_groups = (rows + rows_per_group - 1) / rows_per_group;
        const size_t index = it.get_group_linear_id() / row_groups;
        const size_t row = (it.get_group_linear_id() % row_groups) * rows_per_group + sg.get_group_linear_id();
        if (index >= size_t(plan.tiles[0]) || row >= size_t(rows)) return;
        const size_t expert = plan.owners[index], first = plan.offsets[index], lane = sg.get_local_linear_id();
        const uint8_t* weight = w + (expert * rows + row) * stride;
        int entries[tile];
#pragma unroll
        for (size_t t = 0; t < tile; ++t)
            entries[t] = first + t < size_t(plan.counts[expert]) ? plan.slots[expert * plan.tokens + first + t] : -1;
        float acc[tile][pack] = {};
        for (size_t base = lane * pack; base < size_t(width); base += subgroup * pack) {
#pragma unroll
            for (size_t k = 0; k < pack; ++k) {
                const float value = base + k < size_t(width) ? quant::value<Type>(weight, base + k) : 0.f;
#pragma unroll
                for (size_t t = 0; t < tile; ++t) if (entries[t] >= 0 && base + k < size_t(width)) {
                    const size_t source = separate_inputs ? size_t(entries[t]) : size_t(entries[t]) / plan.picks;
                    acc[t][k] = sycl::fma(value, input[source * width + base + k], acc[t][k]);
                }
            }
        }
#pragma unroll
        for (size_t t = 0; t < tile; ++t) {
            float sum = acc[t][0];
#pragma unroll
            for (size_t k = 1; k < pack; ++k) sum += acc[t][k];
            sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
            if (lane == 0 && entries[t] >= 0) output[size_t(entries[t]) * rows + row] = sum;
        }
    });
}
}
#define TINYSTRATA_INTEL_DISPATCH(call) \
    switch (type) { \
        case 0: return call(0); case 1: return call(1); case 2: return call(2); case 30: return call(30); \
        case 8: return call(8); case 10: return call(10); case 11: return call(11); \
        case 12: return call(12); case 14: return call(14); case 18: return call(18); case 21: return call(21); case 22: return call(22); case 23: return call(23); \
        default: throw std::invalid_argument("GGUF type is not implemented by the initial Intel kernels"); }
sycl::event quantized_matvec(sycl::queue& q, int type, const uint8_t* w, const float* x, float* y, int rows, int width) {
    require_in_order(q);
    if (rows <= 0 || width <= 0) throw std::invalid_argument("Invalid matrix shape");
    validate_quantized_shape(type, size_t(width));
#define RUN(T) matvec<T>(q, w, x, y, rows, width)
    TINYSTRATA_INTEL_DISPATCH(RUN)
#undef RUN
}
sycl::event quantized_matmul(sycl::queue& q, int type, const uint8_t* w, const float* x, float* y, int rows, int width, int tokens) {
    if (tokens == 1) return quantized_matvec(q, type, w, x, y, rows, width);
    require_in_order(q);
    if (rows <= 0 || width <= 0 || tokens <= 0 || tokens > qwen_prefill_max_chunk) throw std::invalid_argument("Invalid batched matrix shape");
    validate_quantized_shape(type, size_t(width));
#define RUN(T) matmul<T>(q, w, x, y, rows, width, tokens)
    TINYSTRATA_INTEL_DISPATCH(RUN)
#undef RUN
}
sycl::event q4_0_verify_matmul(sycl::queue& q, const uint8_t* w, const float* x, float* y, int rows, int width, int tokens) {
    require_in_order(q);
    if (!w || !x || !y || rows <= 0 || width <= 0 || width % 32 || tokens < 2 || tokens > 4)
        throw std::invalid_argument("Q4_0 verifier projection requires full blocks and 2..4 rows");
    if (tokens == 2) return packed_product<2, 2, true>(q, w, x, y, rows, width, tokens);
    if (tokens == 3) return packed_product<2, 3, true>(q, w, x, y, rows, width, tokens);
    return packed_product<2, 4, true>(q, w, x, y, rows, width, tokens);
}
sycl::event q4_0_verify_matmul_slm(sycl::queue& q, const uint8_t* w, const float* x, float* y, int rows, int width, int tokens) {
    if (width != 2816 || (rows != 4096 && rows != 8192) || !w || reinterpret_cast<uintptr_t>(w) % 16 ||
        !x || !y || tokens < 2 || tokens > 4)
        return q4_0_verify_matmul(q, w, x, y, rows, width, tokens);
    require_in_order(q);
    if (tokens == 2) return staged_q4_projection<2>(q, w, x, y, rows);
    if (tokens == 3) return staged_q4_projection<3>(q, w, x, y, rows);
    return staged_q4_projection<4>(q, w, x, y, rows);
}
sycl::event dequantize(sycl::queue& q, int type, const uint8_t* w, float* output, size_t elements) {
    require_in_order(q);
    validate_quantized_shape(type, elements);
#define RUN(T) unpack<T>(q, w, output, elements)
    TINYSTRATA_INTEL_DISPATCH(RUN)
#undef RUN
}
sycl::event selected_matvec(sycl::queue& q, int type, const uint8_t* w, const int32_t* ids,
    int picks, const float* input, float* output, int rows, int width, bool separate_inputs, int tokens) {
    require_in_order(q);
    if (rows <= 0 || width <= 0 || picks <= 0 || picks > 512 || tokens <= 0 || tokens > qwen_prefill_max_chunk) throw std::invalid_argument("Invalid selected-expert shape");
    validate_quantized_shape(type, size_t(width));
#define RUN(T) selected<T>(q, w, ids, picks, input, output, rows, width, separate_inputs, tokens)
    TINYSTRATA_INTEL_DISPATCH(RUN)
#undef RUN
}
sycl::event plan_experts(sycl::queue& q, const int32_t* ids, ExpertPlan plan) {
    require_in_order(q);
    if (plan.experts < 1 || plan.tokens < 1 || plan.picks < 1 || plan.picks > plan.experts || (plan.tile_width != 1 && plan.tile_width != 2 && plan.tile_width != 4 && plan.tile_width != 8))
        throw std::invalid_argument("Invalid expert plan geometry");
    // Each expert owns its list, preserving the token/pick order. IDs come from
    // top-k without duplicates per token, hence at most tokens entries/expert.
    q.parallel_for(sycl::range<1>(size_t(plan.experts)), [=](sycl::id<1> id) {
        const size_t expert = id[0];
        int count = 0;
        for (int entry = 0; entry < plan.tokens * plan.picks; ++entry)
            if (ids[entry] == int(expert)) plan.slots[expert * plan.tokens + count++] = entry;
        plan.counts[expert] = count;
    });
    return q.single_task([=] {
        int tile = 0;
        for (int expert = 0; expert < plan.experts; ++expert) for (int offset = 0; offset < plan.counts[expert]; offset += plan.tile_width) {
            plan.owners[tile] = expert;
            plan.offsets[tile++] = offset;
        }
        plan.tiles[0] = tile;
    });
}
sycl::event selected_matmul(sycl::queue& q, int type, const uint8_t* w, ExpertPlan plan,
    const float* input, float* output, int rows, int width, bool separate_inputs) {
    require_in_order(q);
    if (rows <= 0 || width <= 0 || plan.tokens <= 0 || plan.tokens > qwen_prefill_max_chunk || plan.picks < 1 || plan.tile_width != 4)
        throw std::invalid_argument("Invalid grouped expert shape");
    validate_quantized_shape(type, size_t(width));
#define RUN(T) grouped_product<T>(q, w, plan, input, output, rows, width, separate_inputs)
    TINYSTRATA_INTEL_DISPATCH(RUN)
#undef RUN
}
sycl::event embedding_lookup(sycl::queue& q, int type, const uint8_t* w, const int32_t* ids, float* output, int width, int tokens) {
    require_in_order(q);
    if (width <= 0 || tokens <= 0 || tokens > qwen_prefill_max_chunk) throw std::invalid_argument("Invalid embedding shape");
    validate_quantized_shape(type, size_t(width));
#define RUN(T) embedding<T>(q, w, ids, output, width, tokens)
    TINYSTRATA_INTEL_DISPATCH(RUN)
#undef RUN
}
sycl::event prepare_qwen_attention(sycl::queue& q, const float* packed_query_gate,
    const float* keys, const float* values, const float* query_norm, const float* key_norm,
    float* queries, float* gates, float* rotated_keys, float* cache_keys, float* cache_values,
    int heads, int kv_heads, int context, int rotary_dimensions, int tokens,
    const int32_t* position, const int32_t* mrope, float base, float epsilon, bool quantized_kv) {
    require_in_order(q);
    if (heads < 1 || kv_heads < 1 || context < 1 || tokens < 1 || tokens > qwen_prefill_max_chunk ||
        rotary_dimensions < 2 || rotary_dimensions > 256 || rotary_dimensions % 2 ||
        !(base > 0) || !(epsilon > 0) || !packed_query_gate || !keys || !values ||
        !query_norm || !key_norm || !queries || !gates || !position ||
        (quantized_kv ? !rotated_keys : (!cache_keys || !cache_values)))
        throw std::invalid_argument("Invalid Qwen normalized rotary/cache geometry");
    return q.submit([&](sycl::handler& handler) {
        sycl::local_accessor<float, 1> normalized(256, handler);
        handler.parallel_for(sycl::nd_range<1>(size_t(tokens) * (heads + kv_heads) * 256, 256), [=](sycl::nd_item<1> it) {
            const size_t entry = it.get_group_linear_id(), token = entry / (heads + kv_heads);
            const size_t head = entry % (heads + kv_heads), col = it.get_local_linear_id();
            const bool query = head < size_t(heads);
            const float* input = query ? packed_query_gate + (token * heads + head) * 512
                                      : keys + (token * kv_heads + head - heads) * 256;
            const float value = input[col];
            const float sum = sycl::reduce_over_group(it.get_group(), value * value, sycl::plus<float>());
            normalized[col] = value * sycl::rsqrt(sum / 256.f + epsilon) * (query ? query_norm[col] : key_norm[col]);
            sycl::group_barrier(it.get_group());
            float result = normalized[col];
            const int half = rotary_dimensions / 2;
            const size_t physical = size_t(position[0]) + token;
            if (col < size_t(rotary_dimensions)) {
                const size_t pair = col < size_t(half) ? col : col - half;
                const int rotary_position = mrope ? mrope[physical * 3 + pair % 3] : int(physical);
                const float theta = float(rotary_position) * sycl::pow(base, -2.f * float(pair) / float(rotary_dimensions));
                const float sine = sycl::sin(theta), cosine = sycl::cos(theta);
                result = col < size_t(half) ? normalized[col] * cosine - normalized[col + half] * sine
                                          : normalized[col - half] * sine + normalized[col] * cosine;
            }
            if (query) {
                queries[(token * heads + head) * 256 + col] = result;
                gates[(token * heads + head) * 256 + col] = packed_query_gate[(token * heads + head) * 512 + 256 + col];
            } else {
                const size_t key_head = head - heads;
                if (quantized_kv) rotated_keys[(token * kv_heads + key_head) * 256 + col] = result;
                else {
                    const size_t index = (key_head * context + physical) * 256 + col;
                    cache_keys[index] = result;
                    cache_values[index] = values[(token * kv_heads + key_head) * 256 + col];
                }
            }
        });
    });
}
sycl::event dequantize_half(sycl::queue& q, int type, const uint8_t* w, sycl::half* output, size_t elements) {
    require_in_order(q);
    validate_quantized_shape(type, elements);
#define RUN(T) unpack_half<T>(q, w, output, elements)
    TINYSTRATA_INTEL_DISPATCH(RUN)
#undef RUN
}
sycl::event dequantize_k_blocks_half(sycl::queue& q, int type, const uint8_t* w, sycl::half* output, size_t elements) {
    require_in_order(q);
    if (!w || !output || !elements || elements % 256)
        throw std::invalid_argument("Invalid K-quant unpack extent");
    if (type == 12) return unpack_q4_k_half(q, reinterpret_cast<const block_q4_K*>(w), output, elements);
    if (type == 14) return unpack_q6_k_half(q, reinterpret_cast<const block_q6_K*>(w), output, elements);
    throw std::invalid_argument("Unsupported K-quant unpack type");
}
sycl::event dequantize_interleaved_iq_half(sycl::queue& q, int type, const uint8_t* w, sycl::half* output,
    int rows, int width) {
    require_in_order(q);
    if (!w || !output || rows < 1 || rows % 16 || width < 256 || width % 256)
        throw std::invalid_argument("Invalid interleaved IQ unpack geometry");
    if (type == 22) return unpack_interleaved_iq_half<22>(q, w, output, rows, width);
    if (type == 21) return unpack_interleaved_iq_half<21>(q, w, output, rows, width);
    if (type == 18) return unpack_interleaved_iq_half<18>(q, w, output, rows, width);
    throw std::invalid_argument("Unsupported interleaved IQ unpack type");
}
sycl::event convert_half(sycl::queue& q, const float* input, sycl::half* output, size_t elements) {
    require_in_order(q);
    return q.parallel_for(sycl::range<1>(elements), [=](sycl::id<1> id) { output[id] = sycl::half(input[id]); });
}
#undef TINYSTRATA_INTEL_DISPATCH
sycl::event silu_mul(sycl::queue& q,const float* gate,const float* up,float* output,size_t count) {
    require_in_order(q);
    if(!gate||!up||!output||!count)throw std::invalid_argument("Invalid SiLU product extent");
    return q.parallel_for(sycl::range<1>(count),[=](sycl::id<1> i){
        output[i]=gate[i]/(1.f+sycl::exp(-gate[i]))*up[i];
    });
}
sycl::event conv_step_many(sycl::queue& q,const float* input,float* history,const float* weight,
    float* output,int hk,int hv,int tokens,float epsilon) {
    require_in_order(q);
    if(!input||!history||!weight||!output||hk<1||hv<1||tokens<1||tokens>qwen_prefill_max_chunk||!(epsilon>0))
        throw std::invalid_argument("Invalid causal convolution extent");
    const int channels=(2*hk+hv)*128;
    return q.parallel_for(sycl::nd_range<1>(size_t(channels),128),[=](sycl::nd_item<1> it){
        const size_t channel=it.get_global_linear_id();
        for(int token=0;token<tokens;++token){
            const float current=input[size_t(token)*channels+channel];
            float value=history[channel*3]*weight[channel*4]+history[channel*3+1]*weight[channel*4+1]
                +history[channel*3+2]*weight[channel*4+2]+current*weight[channel*4+3];
            history[channel*3]=history[channel*3+1];
            history[channel*3+1]=history[channel*3+2];
            history[channel*3+2]=current;
            value=value/(1.f+sycl::exp(-value));
            if(it.get_group_linear_id()<size_t(2*hk)){
                const float sum=sycl::reduce_over_group(it.get_group(),value*value,sycl::plus<float>());
                value*=sycl::rsqrt(sum+epsilon);
            }
            output[size_t(token)*channels+channel]=value;
        }
    });
}
sycl::event rms_norm(sycl::queue& q, const float* x, const float* w, float* y,
                     int rows, int width, float epsilon) {
    require_in_order(q);
    if (rows <= 0 || width <= 0 || !(epsilon > 0)) throw std::invalid_argument("Invalid RMS dimensions/epsilon");
    constexpr size_t group = 128;
    return q.parallel_for(sycl::nd_range<1>(size_t(rows) * group, group), [=](sycl::nd_item<1> it) {
        const size_t row = it.get_group_linear_id(), lane = it.get_local_linear_id();
        float sum = 0;
        for (size_t col = lane; col < size_t(width); col += group) {
            const float value = x[row * width + col];
            sum = sycl::fma(value, value, sum);
        }
        sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
        const float scale = sycl::rsqrt(sum / float(width) + epsilon);
        for (size_t col = lane; col < size_t(width); col += group)
            y[row * width + col] = x[row * width + col] * scale * w[col];
    });
}
sycl::event q8_matvec(sycl::queue& q, const Q8Block* w, const float* x, float* y, int rows, int width) {
    require_in_order(q);
    if (rows <= 0 || width <= 0 || width % 32) throw std::invalid_argument("Invalid Q8_0 matrix dimensions");
    constexpr size_t group = 128;
    return q.parallel_for(sycl::nd_range<1>(size_t(rows) * group, group), [=](sycl::nd_item<1> it) {
        const size_t row = it.get_group_linear_id(), lane = it.get_local_linear_id();
        float sum = 0;
        for (size_t col = lane; col < size_t(width); col += group) {
            const Q8Block& block = w[row * (width / 32) + col / 32];
            sum = sycl::fma(float(block.scale) * float(block.values[col % 32]), x[col], sum);
        }
        sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
        if (lane == 0) y[row] = sum;
    });
}
sycl::event gdn_recurrence(sycl::queue& q, float* state, const float* qkv, const float* gate,
                          const float* beta, float* output, int hk, int hv, int tokens) {
    require_in_order(q);
    if (hk <= 0 || hv <= 0 || hv % hk || tokens <= 0) throw std::invalid_argument("Invalid GDN geometry");
    // One work item owns a complete state column. No host polling, fixed warp
    // size, cross-work-group synchronization, or duplicate recurrent store.
    constexpr size_t width = 128;
    const size_t channels = (2 * size_t(hk) + hv) * width;
    return q.parallel_for(sycl::range<1>(size_t(hv) * width), [=](sycl::id<1> id) {
        const size_t head = id[0] / width, col = id[0] % width, qhead = head % hk;
        float column[128];
        for (size_t row = 0; row < width; ++row) column[row] = state[(row * hv + head) * width + col];
        for (int token = 0; token < tokens; ++token) {
            const float* input = qkv + size_t(token) * channels;
            const float* query = input + qhead * width;
            const float* key = input + (size_t(hk) + qhead) * width;
            const float value = input[2 * size_t(hk) * width + head * width + col];
            const float decay = sycl::exp(gate[size_t(token) * hv + head]);
            float prediction = 0;
            for (size_t row = 0; row < width; ++row) prediction = sycl::fma(column[row], key[row], prediction);
            const float delta = (value - decay * prediction) * beta[size_t(token) * hv + head];
            float result = 0;
            for (size_t row = 0; row < width; ++row) {
                column[row] = sycl::fma(decay, column[row], key[row] * delta);
                result = sycl::fma(column[row], query[row], result);
            }
            output[(size_t(token) * hv + head) * width + col] = result * sycl::rsqrt(float(width));
        }
        for (size_t row = 0; row < width; ++row) state[(row * hv + head) * width + col] = column[row];
    });
}
sycl::event gdn_recurrence_tiled(sycl::queue& q, float* state, const float* qkv, const float* gate,
                                const float* beta, float* output, int hk, int hv, int tokens) {
    require_in_order(q);
    if (hk <= 0 || hv <= 0 || hv % hk || tokens <= 0) throw std::invalid_argument("Invalid GDN geometry");
    // Four row partitions cooperate on 32 contiguous value columns. Keeping
    // 32 rather than 128 state elements per work item reduces register spills.
    constexpr size_t width = 128, columns = 32, partitions = 4, rows = width / partitions;
    const size_t channels = (2 * size_t(hk) + hv) * width;
    return q.submit([&](sycl::handler& handler) {
        sycl::local_accessor<float, 1> partial(columns * partitions, handler);
        handler.parallel_for(sycl::nd_range<1>(size_t(hv) * width * partitions, columns * partitions), [=](sycl::nd_item<1> it) {
            const size_t group = it.get_group_linear_id(), head = group / (width / columns);
            const size_t lane = it.get_local_linear_id(), col_lane = lane % columns, partition = lane / columns;
            const size_t col = (group % (width / columns)) * columns + col_lane, first_row = partition * rows, qhead = head % hk;
            float column[rows];
            for (size_t r = 0; r < rows; ++r) column[r] = state[((first_row + r) * hv + head) * width + col];
            for (int token = 0; token < tokens; ++token) {
                const float* input = qkv + size_t(token) * channels;
                const float* query = input + qhead * width;
                const float* key = input + (size_t(hk) + qhead) * width;
                const float value = input[2 * size_t(hk) * width + head * width + col];
                const float decay = sycl::exp(gate[size_t(token) * hv + head]);
                float prediction = 0;
                for (size_t r = 0; r < rows; ++r) prediction = sycl::fma(column[r], key[first_row + r], prediction);
                partial[lane] = prediction;
                sycl::group_barrier(it.get_group());
                prediction = partial[col_lane];
                for (size_t p = 1; p < partitions; ++p) prediction += partial[p * columns + col_lane];
                const float delta = (value - decay * prediction) * beta[size_t(token) * hv + head];
                float result = 0;
                for (size_t r = 0; r < rows; ++r) {
                    column[r] = sycl::fma(decay, column[r], key[first_row + r] * delta);
                    result = sycl::fma(column[r], query[first_row + r], result);
                }
                // Every partition must finish reading the previous partials.
                sycl::group_barrier(it.get_group());
                partial[lane] = result;
                sycl::group_barrier(it.get_group());
                if (partition == 0) {
                    result = partial[col_lane];
                    for (size_t p = 1; p < partitions; ++p) result += partial[p * columns + col_lane];
                    output[(size_t(token) * hv + head) * width + col] = result * sycl::rsqrt(float(width));
                }
                sycl::group_barrier(it.get_group());
            }
            for (size_t r = 0; r < rows; ++r) state[((first_row + r) * hv + head) * width + col] = column[r];
        });
    });
}
sycl::event gdn_recurrence_paired(sycl::queue& q, float* state, const float* qkv, const float* gate,
                                 const float* beta, float* output, int tokens) {
    require_in_order(q);
    if (tokens <= 0) throw std::invalid_argument("Invalid paired GDN token count");
    constexpr size_t hk = 16, hv = 32, width = 128;
    constexpr size_t columns = 32, partitions = 4, rows = width / partitions, subgroup_size = 16;
    constexpr size_t channels = (2 * hk + hv) * width, group_size = columns * partitions;
    return q.submit([&](sycl::handler& handler) {
        // Distinct prediction and output tiles let two barriers per token also
        // order the reads of the preceding token's other tile.
        sycl::local_accessor<float, 1> partial(2 * group_size, handler);
        handler.parallel_for(sycl::nd_range<1>(hv * width * partitions, group_size),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto subgroup = it.get_sub_group();
            const size_t group = it.get_group_linear_id(), head = group / (width / columns);
            const size_t lane = it.get_local_linear_id(), col_lane = lane % columns, partition = lane / columns;
            const size_t col = (group % (width / columns)) * columns + col_lane, first_row = partition * rows;
            const size_t qk_index = (head % hk) * width + first_row + subgroup.get_local_linear_id();
            float column[rows];
#pragma unroll
            for (size_t r = 0; r < rows; ++r) column[r] = state[((first_row + r) * hv + head) * width + col];

            struct Input {
                float query[2], key[2], value, decay, beta;
            };
            auto load = [&](int token) {
                const float* query = qkv + size_t(token) * channels + qk_index;
                const float* key = query + hk * width;
                return Input{{query[0], query[subgroup_size]}, {key[0], key[subgroup_size]},
                    qkv[size_t(token) * channels + 2 * hk * width + head * width + col],
                    sycl::exp(gate[size_t(token) * hv + head]), beta[size_t(token) * hv + head]};
            };
            auto update = [&](int token, const Input& input) {
                float prediction = 0;
#pragma unroll
                for (size_t r = 0; r < rows; ++r) {
                    const float key = sycl::group_broadcast(subgroup, input.key[r / subgroup_size], r % subgroup_size);
                    prediction = sycl::fma(column[r], key, prediction);
                }
                partial[lane] = prediction;
                it.barrier(sycl::access::fence_space::local_space);
                prediction = partial[col_lane];
#pragma unroll
                for (size_t p = 1; p < partitions; ++p) prediction += partial[p * columns + col_lane];
                const float delta = (input.value - input.decay * prediction) * input.beta;
                float result = 0;
#pragma unroll
                for (size_t r = 0; r < rows; ++r) {
                    const float key = sycl::group_broadcast(subgroup, input.key[r / subgroup_size], r % subgroup_size);
                    const float query = sycl::group_broadcast(subgroup, input.query[r / subgroup_size], r % subgroup_size);
                    column[r] = sycl::fma(input.decay, column[r], key * delta);
                    result = sycl::fma(column[r], query, result);
                }
                partial[group_size + lane] = result;
                it.barrier(sycl::access::fence_space::local_space);
                if (partition == 0) {
                    result = partial[group_size + col_lane];
#pragma unroll
                    for (size_t p = 1; p < partitions; ++p) result += partial[group_size + p * columns + col_lane];
                    output[(size_t(token) * hv + head) * width + col] = result * sycl::rsqrt(float(width));
                }
            };
            int token = 0;
            for (; token + 1 < tokens; token += 2) {
                const Input first = load(token), second = load(token + 1);
                update(token, first);
                update(token + 1, second);
            }
            if (token < tokens) update(token, load(token));
#pragma unroll
            for (size_t r = 0; r < rows; ++r) state[((first_row + r) * hv + head) * width + col] = column[r];
        });
    });
}
} // namespace strata::intel
