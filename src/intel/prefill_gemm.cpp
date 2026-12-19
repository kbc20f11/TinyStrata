#include "strata/intel/prefill_gemm.hpp"
#include "strata/intel/iq_batch.hpp"
#include "strata/intel/context_policy.hpp"
#include "strata/intel/q6_interleave.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include <oneapi/mkl/blas.hpp>
#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <stdexcept>
#include <string_view>

namespace strata::intel {
struct PrefillGemm::Impl {
    sycl::queue& q;
    sycl::half *weights = nullptr, *input = nullptr;
    float* output = nullptr;
    float* scores = nullptr;
    size_t output_elements;
    size_t score_elements;
    bool q6_tile = true;
    const int direct_iq_chunk;
    static constexpr size_t weight_elements = context_policy::gemm_weight_elements;
    size_t input_elements;
    explicit Impl(sycl::queue& queue, int context, int max_tokens, int direct_iq_chunk, int max_input_width, int max_expert_rows)
        : q(queue), score_elements(size_t(context) * max_tokens), direct_iq_chunk(direct_iq_chunk) {
        if (context < 0 || context > context_policy::full_limit || max_tokens < 1 || max_tokens > context_policy::gemm_max_tokens ||
            max_input_width < 1 || max_expert_rows < 1)
            throw std::invalid_argument("Invalid GEMM attention scratch shape");
        input_elements = context_policy::gemm_input_elements(max_tokens, max_input_width);
        output_elements = context_policy::gemm_output_elements(max_tokens, max_expert_rows);
        if (const char* raw = std::getenv("STRATA_REVIEW_INTEL_PREFILL_Q6_TILE")) {
            const std::string_view value(raw);
            if (value != "0" && value != "1") throw std::invalid_argument("STRATA_REVIEW_INTEL_PREFILL_Q6_TILE must be 0 or 1");
            q6_tile = value == "1";
        }
        try {
            weights = sycl::malloc_device<sycl::half>(weight_elements, q);
            input = sycl::malloc_device<sycl::half>(input_elements, q);
            output = sycl::malloc_device<float>(output_elements, q);
            if (score_elements) scores = sycl::malloc_device<float>(score_elements, q);
            if (!weights || !input || !output || (score_elements && !scores)) throw std::runtime_error("Intel GEMM scratch allocation failed");
        } catch (...) {
            if (weights) sycl::free(weights, q);
            if (input) sycl::free(input, q);
            if (output) sycl::free(output, q);
            if (scores) sycl::free(scores, q);
            throw;
        }
        std::fprintf(stderr, "Intel prefill_gemm=oneMKL FP16_multiplicands=1 FP32_output=1 bounded_scratch_bytes=%zu\n",
            (weight_elements + input_elements) * sizeof(sycl::half) + (output_elements + score_elements) * sizeof(float));
        std::fprintf(stderr, "Intel prefill_q6_tile=%d\n", int(q6_tile));
        if (direct_iq_chunk) std::fprintf(stderr, "Intel moe_direct_unpack=1\n");
    }
    ~Impl() {
        try { q.wait_and_throw(); } catch (...) {}
        for (void* p : {static_cast<void*>(weights), static_cast<void*>(input), static_cast<void*>(output), static_cast<void*>(scores)})
            if (p) try { sycl::free(p, q); } catch (...) {}
    }
    void validate(int rows, int width, int tokens, bool selected) const {
        if (rows < 1 || width < 1 || tokens < 1 || size_t(rows) * width > weight_elements ||
            size_t(tokens) * width > input_elements || (selected && size_t(tokens) * rows > output_elements))
            throw std::invalid_argument("Intel GEMM exceeds bounded scratch");
    }
    sycl::event gemm(float* destination, int rows, int width, int tokens, const std::vector<sycl::event>& dependencies, bool transposed_storage = false,
                     int output_stride = 0, size_t input_offset = 0, size_t weight_offset = 0) {
        return oneapi::mkl::blas::row_major::gemm(q, oneapi::mkl::transpose::nontrans,
            transposed_storage ? oneapi::mkl::transpose::nontrans : oneapi::mkl::transpose::trans,
            tokens, rows, width, 1.f, input + input_offset, width, weights + weight_offset, transposed_storage ? rows : width,
            0.f, destination, output_stride ? output_stride : rows, oneapi::mkl::blas::compute_mode::standard, dependencies);
    }
};
PrefillGemm::PrefillGemm(sycl::queue& q, int context, int max_tokens, int direct_iq_chunk, int max_input_width, int max_expert_rows)
    : impl_(std::make_unique<Impl>(q, context, max_tokens, direct_iq_chunk, max_input_width, max_expert_rows)) {}
PrefillGemm::~PrefillGemm() = default;
sycl::event PrefillGemm::clover_dense(int type, const uint8_t* weights, const float* input, float* output,
        int rows, int width, int tokens, bool interleaved_q6) {
    auto& p = *impl_;
    constexpr int slice = clover_slice;
    if (tokens < slice || tokens % slice || !p.q.is_in_order())
        throw std::invalid_argument("Invalid Clover dense slice");
    // The entire decoded weight must fit the arena. For multi-tile weights the
    // first projection leaves only the final tile, which cannot be reused.
    p.validate(rows, width, slice, false);
    auto last = interleaved_q6
        ? dense_interleaved_q6(weights, input, output, rows, width, slice)
        : dense(type, weights, input, output, rows, width, slice);
    for (int first = slice; first < tokens; first += slice) {
        const auto x = convert_half(p.q, input + size_t(first) * width, p.input, size_t(slice) * width);
        last = p.gemm(output + size_t(first) * rows, rows, width, slice, {last, x}, interleaved_q6);
    }
    return last;
}
sycl::event PrefillGemm::dense(int type, const uint8_t* weights, const float* input, float* output, int rows, int width, int tokens, int output_stride) {
    auto& p = *impl_;
    if(rows<1||width<1||tokens<1||size_t(tokens)*width>p.input_elements||size_t(width)>p.weight_elements ||
       (output_stride != 0 && output_stride < rows))
        throw std::invalid_argument("Intel dense GEMM exceeds bounded scratch");
    int block=0,bytes=0;
    if(!strata::block_geometry(uint32_t(type),block,bytes)||width%block)throw std::invalid_argument("Invalid dense GEMM weight format");
    const size_t row_bytes=size_t(width/block)*bytes;
    const int tile=int(p.weight_elements/size_t(width));
    auto x=convert_half(p.q,input,p.input,size_t(tokens)*width);
    sycl::event last;
    for(int first=0;first<rows;first+=tile){
        const int count=std::min(tile,rows-first);
        auto w=dequantize_half(p.q,type,weights+size_t(first)*row_bytes,p.weights,size_t(count)*width);
        last=p.gemm(output+first,count,width,tokens,{w,x},false,output_stride ? output_stride : rows);
    }
    return last;
}
sycl::event PrefillGemm::dense_interleaved_q6(const uint8_t* weights, const float* input, float* output, int rows, int width, int tokens, int output_stride) {
    auto& p = *impl_;
    p.validate(rows, width, tokens, false);
    if (rows % 16 || width % 256) throw std::invalid_argument("Interleaved dense GEMM needs complete tiles");
    if (output_stride != 0 && output_stride < rows) throw std::invalid_argument("Invalid dense GEMM output stride");
    sycl::half* decoded = p.weights;
    sycl::event w;
    if (p.q6_tile && reinterpret_cast<uintptr_t>(weights) % alignof(uint32_t) == 0) {
        w = p.q.submit([&](sycl::handler& handler) {
            // One compressed 16-row/256-column tile, including Q6 padding.
            // The decoded storage and GEMM arithmetic remain unchanged.
            constexpr size_t words = 53 * 16, workgroup = 128;
            sycl::local_accessor<uint32_t, 1> tile(sycl::range<1>(words), handler);
            handler.parallel_for(sycl::nd_range<1>(size_t(rows / 16) * (width / 256) * workgroup, workgroup),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const size_t group = item.get_group_linear_id(), local = item.get_local_linear_id();
                const auto* source = reinterpret_cast<const uint32_t*>(weights) + group * words;
                for (size_t i = local; i < words; i += workgroup) tile[i] = source[i];
                item.barrier(sycl::access::fence_space::local_space);
                const size_t row_lane = local % 16, column_lane = local / 16;
                const size_t row = (group / (width / 256)) * 16 + row_lane, block = group % (width / 256);
                const auto byte = [=](size_t offset) { return uint8_t(tile[(offset / 4) * 16 + row_lane] >> (8 * (offset % 4))); };
                const float delta = float(sycl::bit_cast<sycl::half>(uint16_t(tile[52 * 16 + row_lane])));
                #pragma unroll
                for (int iteration = 0; iteration < 32; ++iteration) {
                    const size_t col = column_lane + size_t(iteration) * 8;
                    const size_t segment = col / 128, part = (col % 128) / 32, lane = col % 32;
                    const int low = (byte(segment * 64 + (part % 2) * 32 + lane) >> (part >= 2 ? 4 : 0)) & 15;
                    const int high = (byte(128 + segment * 32 + lane) >> (2 * part)) & 3;
                    const int scale = int8_t(byte(192 + segment * 8 + part * 2 + lane / 16));
                    decoded[(block * 256 + col) * rows + row] = sycl::half(delta * float(scale) * float((low | (high << 4)) - 32));
                }
            });
        });
    } else w = p.q.parallel_for(sycl::range<1>(size_t(rows) * width), [=](sycl::id<1> id) {
        // Enumerate adjacent output rows for coalesced reads and writes. The
        // FP16 values are unchanged; GEMM consumes their transposed storage.
        const size_t row = id[0] % rows, col = id[0] / rows;
        const size_t block = col / 256, local = col % 256;
        const size_t start = (((row / 16) * (width / 256) + block) * 53 * 16 + row % 16) * 4;
        const auto byte = [=](size_t offset) { return weights[start + (offset / 4) * 64 + offset % 4]; };
        const size_t segment = local / 128, part = (local % 128) / 32, lane = local % 32;
        const int low = (byte(segment * 64 + (part % 2) * 32 + lane) >> (part >= 2 ? 4 : 0)) & 15;
        const int high = (byte(128 + segment * 32 + lane) >> (2 * part)) & 3;
        const int scale = int8_t(byte(192 + segment * 8 + part * 2 + lane / 16));
        const uint16_t bits = uint16_t(byte(208)) | (uint16_t(byte(209)) << 8);
        const float delta = float(sycl::bit_cast<sycl::half>(bits));
        decoded[col * rows + row] = sycl::half(delta * float(scale) * float((low | (high << 4)) - 32));
    });
    auto x = convert_half(p.q, input, p.input, size_t(tokens) * width);
    return p.gemm(output, rows, width, tokens, {w,x}, true, output_stride);
}
sycl::event PrefillGemm::selected(int type, const uint8_t* weights, size_t expert_bytes, ExpertPlan plan,
    const float* input, float* output, int rows, int width, bool separate_inputs, bool interleaved, bool packed_k_blocks,
    const int32_t* ready_counts) {
    auto& p = *impl_;
    p.validate(rows, width, plan.tokens, true);
    const bool direct_unpack = plan.tokens == p.direct_iq_chunk && plan.experts == 256 &&
        plan.picks == 8 && interleaved && (type == 18 || type == 21 || type == 22);
    const int block_bytes = type == 14 ? 210 : type == 18 ? 98 : type == 21 ? 110 : type == 22 ? 82 : 0;
    const size_t original_bytes = block_bytes ? size_t(rows) * (width / 256) * block_bytes : 0;
    if (interleaved && (!block_bytes || rows % 16 || width % 256 ||
            original_bytes > p.output_elements * sizeof(float) ||
            expert_bytes != quant_interleaved_bytes(rows, width, block_bytes)))
        throw std::invalid_argument("Invalid interleaved expert GEMM layout/scratch");
    // Read only the small device-generated counts, once per projection. The
    // token/expert lists and all gathered/scattered activations stay on GPU.
    if(plan.experts<1||plan.experts>512||!plan.counts)throw std::invalid_argument("Invalid expert count control");
    std::vector<int32_t> count_readback;
    const int32_t* counts=plan.counts;
    if (ready_counts) {
        if (!p.q.is_in_order()) throw std::invalid_argument("Shared expert routing requires an in-order queue");
        counts = ready_counts;
    } else if (const auto count_kind=sycl::get_pointer_type(plan.counts,p.q.get_context());
               count_kind==sycl::usm::alloc::device){
        count_readback.resize(size_t(plan.experts));
        p.q.memcpy(count_readback.data(),plan.counts,size_t(plan.experts)*sizeof(int32_t)).wait_and_throw();
        counts=count_readback.data();
    } else {
        if(count_kind==sycl::usm::alloc::unknown)throw std::invalid_argument("Expert counts require USM in the GEMM context");
        p.q.wait_and_throw(); // Preserve the established host/shared-USM path.
    }
    // Pack only adjacent, complete matrices. Preserve the original expert
    // row counts and oneMKL accumulation for each separate matrix.
    const bool iq_batch = direct_unpack && plan.tokens >= 2048 &&
        ((!separate_inputs && rows == 512 && width == 2048) ||
         (separate_inputs && rows == 2048 && width == 512));
    sycl::event last;
    for (int expert = 0; expert < plan.experts; ++expert) {
        const int count = counts[expert];
        if (!count) continue;
        if (count < 0 || count > plan.tokens) throw std::runtime_error("Invalid expert token count");
        const uint8_t* source = weights + size_t(expert) * expert_bytes;
        if (iq_batch) {
            const IqBatch batch = plan_iq_batch(counts + expert, plan.experts - expert, plan.tokens, rows, width,
                                                p.weight_elements, p.input_elements, p.output_elements);
            if (batch.experts > 1) {
                const auto decoded = dequantize_interleaved_iq_half(p.q, type, source, p.weights,
                                                                     batch.experts * rows, width);
                const int picks = plan.picks;
                const int stride = plan.tokens;
                const int32_t* slots = plan.slots + size_t(expert) * stride;
                sycl::half* gathered = p.input;
                constexpr int lanes = 128;
                const sycl::range<1> work(size_t(batch.slots) * lanes);
                const auto packed = p.q.parallel_for(work, [=](sycl::id<1> i) {
                    const int row = int(i[0]) / lanes;
                    const int slot = slots[batch.plan_index(row, stride)];
                    const int src = separate_inputs ? slot : slot / picks;
                    for (int k = int(i[0]) % lanes; k < width; k += lanes)
                        gathered[row * width + k] = sycl::half(input[src * width + k]);
                });
                // Same in-order queue, same FP16 operands, same per-expert
                // oneMKL calls. Never round up or merge reduction dimensions.
                sycl::event dot;
                for (int e = 0; e < batch.experts; ++e) {
                    const size_t start = size_t(batch.starts[e]);
                    dot = p.gemm(p.output + start * rows, rows, width, counts[expert + e], {decoded, packed},
                                 false, 0, start * width, size_t(e) * rows * width);
                }
                const float* result = p.output;
                last = p.q.submit([&](sycl::handler& h) {
                    h.depends_on(dot);
                    h.parallel_for(work, [=](sycl::id<1> i) {
                        const int row = int(i[0]) / lanes;
                        const int slot = slots[batch.plan_index(row, stride)];
                        for (int k = int(i[0]) % lanes; k < rows; k += lanes)
                            output[slot * rows + k] = result[row * rows + k];
                    });
                });
                expert += batch.experts - 1;
                continue;
            }
        }
        sycl::event w;
        if (direct_unpack) {
            w = dequantize_interleaved_iq_half(p.q, type, source, p.weights, rows, width);
        } else if (packed_k_blocks && !interleaved && (type == 12 || type == 14)) {
            w = dequantize_k_blocks_half(p.q, type, source, p.weights, size_t(rows) * width);
        } else {
            if (interleaved) {
                // The output scratch holds one restored expert until GEMM.
                auto restored = reinterpret_cast<uint8_t*>(p.output);
                p.q.parallel_for(sycl::range<1>(original_bytes), [=](sycl::id<1> id) {
                    restored[id[0]] = source[quant_interleaved_offset(id[0], width, block_bytes)];
                });
                source = restored;
            }
            w = dequantize_half(p.q, type, source, p.weights, size_t(rows) * width);
        }
        sycl::half* gathered = p.input;
        const int32_t* slots = plan.slots + size_t(expert) * plan.tokens;
        const int picks = plan.picks;
        auto x = p.q.parallel_for(sycl::range<1>(size_t(count) * width), [=](sycl::id<1> i) {
            const size_t slot = i[0] / width, col = i[0] % width;
            const size_t source = separate_inputs ? size_t(slots[slot]) : size_t(slots[slot]) / picks;
            gathered[i] = sycl::half(input[source * width + col]);
        });
        const auto dot = p.gemm(p.output, rows, width, count, {w,x});
        const float* result = p.output;
        last = p.q.submit([&](sycl::handler& h) {
            h.depends_on(dot);
            h.parallel_for(sycl::range<1>(size_t(count) * rows), [=](sycl::id<1> i) {
                const size_t slot = i[0] / rows, row = i[0] % rows;
                output[size_t(slots[slot]) * rows + row] = result[i];
            });
        });
    }
    return last;
}
sycl::event PrefillGemm::attention_small(const float* queries, const float* gates, const float* keys, const float* values,
    float* output, int heads, int kv_heads, int context, int position, int tokens) {
    auto& p = *impl_;
    if (!p.scores || heads < 1 || kv_heads < 1 || heads % kv_heads || tokens < 1 || tokens > 8 || position < 0 || position + tokens > context)
        throw std::invalid_argument("Invalid grouped GEMM attention geometry");
    const int group = heads / kv_heads, rows = tokens * group;
    // The caller zeroes the padded KV tail. Keep GEMM shapes stable while the
    // causal prefix grows; future scores are masked before the value product.
    const int visible = std::min(context, (position + tokens + 255) / 256 * 256);
    if (size_t(rows) * visible > p.score_elements || size_t(rows) * 256 > p.output_elements)
        throw std::invalid_argument("Grouped GEMM attention exceeds bounded scratch");
    float* scratch = p.output;
    float* scores = p.scores;
    sycl::event last;
    for (int kv = 0; kv < kv_heads; ++kv) {
        p.q.parallel_for(sycl::range<1>(size_t(rows) * 256), [=](sycl::id<1> id) {
            const size_t row = id[0] / 256, column = id[0] % 256;
            scratch[id[0]] = queries[((row / group) * heads + kv * group + row % group) * 256 + column];
        });
        auto qk = oneapi::mkl::blas::row_major::gemm(p.q, oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::trans,
            rows, visible, 256, 1.f / 16.f, scratch, 256, keys + size_t(kv) * context * 256, 256,
            0.f, scores, visible, oneapi::mkl::blas::compute_mode::standard);
        p.q.submit([&](sycl::handler& handler) {
            handler.depends_on(qk);
            handler.parallel_for(sycl::nd_range<1>(size_t(rows) * 128, 128), [=](sycl::nd_item<1> it) {
                const size_t row = it.get_group_linear_id(), lane = it.get_local_linear_id(), end = position + row / group;
                float maximum = -INFINITY;
                for (size_t cell = lane; cell <= end; cell += 128) maximum = sycl::fmax(maximum, scores[row * visible + cell]);
                maximum = sycl::reduce_over_group(it.get_group(), maximum, sycl::maximum<float>());
                float sum = 0;
                for (size_t cell = lane; cell <= end; cell += 128) sum += sycl::exp(scores[row * visible + cell] - maximum);
                sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
                for (size_t cell = lane; cell < size_t(visible); cell += 128)
                    scores[row * visible + cell] = cell <= end ? sycl::exp(scores[row * visible + cell] - maximum) / sum : 0.f;
            });
        });
        auto pv = oneapi::mkl::blas::row_major::gemm(p.q, oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::nontrans,
            rows, 256, visible, 1.f, scores, visible, values + size_t(kv) * context * 256, 256,
            0.f, scratch, 256, oneapi::mkl::blas::compute_mode::standard);
        last = p.q.submit([&](sycl::handler& handler) {
            handler.depends_on(pv);
            handler.parallel_for(sycl::range<1>(size_t(rows) * 256), [=](sycl::id<1> id) {
                const size_t row = id[0] / 256, column = id[0] % 256;
                const size_t index = ((row / group) * heads + kv * group + row % group) * 256 + column;
                output[index] = scratch[id[0]] / (1.f + sycl::exp(-gates[index]));
            });
        });
    }
    return last;
}
sycl::event PrefillGemm::attention(const float* queries, const float* gates, const float* keys, const float* values,
    float* output, int heads, int kv_heads, int context, int position, int tokens) {
    auto& p = *impl_;
    const int visible = position + tokens;
    if (!p.scores || heads < 1 || kv_heads < 1 || heads % kv_heads || position < 0 || tokens < 1 || visible > context || size_t(tokens) * visible > p.score_elements)
        throw std::invalid_argument("Invalid GEMM causal attention shape");
    float* scores = p.scores;
    sycl::event last;
    for (int head = 0; head < heads; ++head) {
        const int kv = head / (heads / kv_heads);
        auto qk = oneapi::mkl::blas::row_major::gemm(p.q, oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::trans,
            tokens, visible, 256, 1.f / 16.f, queries + head * 256, heads * 256,
            keys + size_t(kv) * context * 256, 256, 0.f, scores, visible, oneapi::mkl::blas::compute_mode::standard);
        auto softmax = p.q.submit([&](sycl::handler& h) {
            h.depends_on(qk);
            h.parallel_for(sycl::nd_range<1>(size_t(tokens) * 128, 128), [=](sycl::nd_item<1> it) {
                const size_t token = it.get_group_linear_id(), lane = it.get_local_linear_id(), end = position + token;
                float maximum = -INFINITY;
                for (size_t cell = lane; cell <= end; cell += 128) maximum = sycl::fmax(maximum, scores[token * visible + cell]);
                maximum = sycl::reduce_over_group(it.get_group(), maximum, sycl::maximum<float>());
                float sum = 0;
                for (size_t cell = lane; cell <= end; cell += 128) sum += sycl::exp(scores[token * visible + cell] - maximum);
                sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
                for (size_t cell = lane; cell < size_t(visible); cell += 128)
                    scores[token * visible + cell] = cell <= end ? sycl::exp(scores[token * visible + cell] - maximum) / sum : 0.f;
            });
        });
        auto pv = oneapi::mkl::blas::row_major::gemm(p.q, oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::nontrans,
            tokens, 256, visible, 1.f, scores, visible, values + size_t(kv) * context * 256, 256,
            0.f, output + head * 256, heads * 256, oneapi::mkl::blas::compute_mode::standard, {softmax});
        last = p.q.submit([&](sycl::handler& h) {
            h.depends_on(pv);
            h.parallel_for(sycl::range<1>(size_t(tokens) * 256), [=](sycl::id<1> id) {
                const size_t index = (id[0] / 256 * heads + head) * 256 + id[0] % 256;
                output[index] /= 1.f + sycl::exp(-gates[index]);
            });
        });
    }
    return last;
}

std::vector<int32_t> PrefillGemm::mkl_plan(const int32_t* ids, ExpertPlan plan, int slice) {
    auto& p = *impl_;
    const bool full = plan.tokens == slice && (slice == 2048 || slice == 4096);
    const bool clover = slice == clover_slice && plan.tokens >= 2 * slice && plan.tokens % slice == 0;
    if (!p.q.is_in_order() || !ids || !plan.slots || !plan.owners || plan.experts != 256 || plan.picks != 8 ||
        plan.tokens > context_policy::gemm_max_tokens || (!full && !clover))
        throw std::invalid_argument("Invalid oneMKL expert routing geometry");
    // These projections do not use the tile list. Its existing owner arena
    // has at least T + experts entries and the bins need at most T/2.
    const int slices = plan.tokens / slice;
    const size_t bins = size_t(slices) * plan.experts;
    std::vector<int32_t> counts(bins);
    constexpr int lanes = 128;
    p.q.parallel_for(sycl::nd_range<1>(bins * lanes, lanes), [=](sycl::nd_item<1> it) {
        const int bin = int(it.get_group_linear_id()), lane = int(it.get_local_linear_id());
        const int expert = bin / slices, entries = slice * plan.picks / lanes;
        const int start = (bin % slices) * slice * plan.picks + lane * entries;
        // Each work item scans contiguous entries. The prefix sum places
        // the selected slots in the same token/pick order as plan_experts.
        uint32_t masks[8];
        int count = 0;
        for (int i = 0; i < entries; i += 32) {
            uint32_t mask = 0;
            for (int b = 0; b < 32; ++b)
                mask |= uint32_t(ids[start + i + b] == expert) << b;
            masks[i / 32] = mask;
            count += sycl::popcount(mask);
        }
        int offset = sycl::exclusive_scan_over_group(it.get_group(), count, sycl::plus<int>());
        if (lane == lanes - 1) plan.owners[bin] = offset + count;
        for (int i = 0; i < entries; i += 32) {
            for (uint32_t mask = masks[i / 32]; mask; mask &= mask - 1) {
                const int index = start + i + sycl::ctz(mask);
                if (offset < slice) plan.slots[bin * slice + offset++] = index;
            }
        }
    });
    p.q.memcpy(counts.data(), plan.owners, bins * sizeof(int32_t)).wait_and_throw();
    for (const int count : counts)
        if (count < 0 || count > slice) throw std::runtime_error("Invalid oneMKL expert count");
    return counts;
}

sycl::event PrefillGemm::clover_selected(int type, const uint8_t* weights, size_t expert_bytes,
        ExpertPlan plan, const std::vector<int32_t>& counts,
        const float* input, float* output, int rows, int width, bool separate_inputs) {
    auto& p = *impl_;
    p.validate(rows, width, plan.tokens, true);
    const int slices = plan.tokens / clover_slice;
    const int bytes = type == 14 ? 210 : type == 18 ? 98 : type == 21 ? 110 : type == 22 ? 82 : 0;
    const size_t original = size_t(rows) * (width / 256) * bytes;
    if (!bytes || rows % 16 || width % 256 || original > p.output_elements * sizeof(float) ||
            expert_bytes != quant_interleaved_bytes(rows, width, bytes) ||
            plan.experts != 256 || plan.picks != 8 || slices < 2 || plan.tokens % clover_slice ||
            counts.size() != size_t(slices) * plan.experts)
        throw std::invalid_argument("Invalid Clover sliced expert layout");
    sycl::event last;
    for (int expert = 0; expert < plan.experts; ++expert) {
        const int32_t* count = counts.data() + expert * slices;
        const int peak = *std::max_element(count, count + slices);
        if (!peak) continue;
        const auto* source = weights + size_t(expert) * expert_bytes;
        sycl::event w;
        if (type == 14) {
            auto* restored = reinterpret_cast<uint8_t*>(p.output);
            p.q.parallel_for(sycl::range<1>(original), [=](sycl::id<1> id) {
                restored[id[0]] = source[quant_interleaved_offset(id[0], width, bytes)];
            });
            w = dequantize_half(p.q, type, restored, p.weights, size_t(rows) * width);
        } else {
            w = dequantize_interleaved_iq_half(p.q, type, source, p.weights, rows, width);
        }
        const int32_t* slots = plan.slots + size_t(expert) * plan.tokens;
        const int32_t* sizes = plan.owners + expert * slices;
        auto* gathered = p.input;
        const int picks = plan.picks;
        const auto x = p.q.parallel_for(sycl::range<2>(slices, size_t(peak) * width), [=](sycl::id<2> id) {
            const size_t slot = id[1] / width;
            if (slot >= size_t(sizes[id[0]])) return;
            const size_t base = id[0] * clover_slice;
            const size_t entry = size_t(slots[base + slot]);
            gathered[base * width + id[1]] = sycl::half(input[(separate_inputs ? entry : entry / picks) * width + id[1] % width]);
        });
        // Each slice keeps its original oneMKL shape and a 512-row aligned base.
        // Only the weight conversion and movement share work across slices.
        for (int i = 0; i < slices; ++i) {
            if (!count[i]) continue;
            const size_t base = size_t(i) * clover_slice;
            p.gemm(p.output + base * rows, rows, width, count[i], {w, x}, false, 0, base * width);
        }
        const float* result = p.output;
        last = p.q.parallel_for(sycl::range<2>(slices, size_t(peak) * rows), [=](sycl::id<2> id) {
            const size_t slot = id[1] / rows;
            if (slot >= size_t(sizes[id[0]])) return;
            const size_t base = id[0] * clover_slice;
            output[size_t(slots[base + slot]) * rows + id[1] % rows] = result[base * rows + id[1]];
        });
    }
    return last;
}
} // namespace strata::intel
