#pragma once
#include "strata/intel/qwen_ops.hpp"
#include <memory>
#include <vector>
namespace strata::intel {
class PrefillGemm {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    // A zero context requests matrix-only scratch without attention scores.
    explicit PrefillGemm(sycl::queue& queue, int context = 1, int max_tokens = 1024, int direct_iq_chunk = 0,
                         int max_input_width = 4096, int max_expert_rows = 2048);
    ~PrefillGemm();
    // Keep the original Clover GEMM shapes while sharing decoded weights.
    static constexpr int clover_slice = 512;
    sycl::event clover_dense(int type, const uint8_t* weights, const float* input, float* output,
                             int rows, int width, int tokens, bool interleaved_q6);
    // Zero stride uses rows; larger strides write directly into a row slice.
    sycl::event dense(int type, const uint8_t* weights, const float* input, float* output,
                      int rows, int width, int tokens, int output_stride = 0);
    sycl::event dense_interleaved_q6(const uint8_t* weights, const float* input, float* output,
                      int rows, int width, int tokens, int output_stride = 0);
    // Counts may be device, host or shared USM. Only a bounded counts array is
    // read back for device USM; slots/weights/activations remain on the GPU.
    // ready_counts is a synchronized host view of this exact routing plan.
    sycl::event selected(int type, const uint8_t* weights, size_t expert_bytes, ExpertPlan plan,
                         const float* input, float* output, int rows, int width, bool separate_inputs,
                         bool interleaved = false, bool packed_k_blocks = false,
                         const int32_t* ready_counts = nullptr);
    sycl::event attention(const float* queries, const float* gates, const float* keys, const float* values,
                          float* output, int heads, int kv_heads, int context, int position, int tokens);
    // The KV tail through min(context, ceil((position+tokens)/256)*256) must be
    // zero, including V: zero probabilities must not multiply uninitialized NaNs.
    sycl::event attention_small(const float* queries, const float* gates, const float* keys, const float* values,
                          float* output, int heads, int kv_heads, int context, int position, int tokens);
    // Stable expert-major routes for full Qwen/Tiel chunks or Clover slices.
    // Reuse plan.owners for device counts and return the host copy once per layer.
    std::vector<int32_t> mkl_plan(const int32_t* ids, ExpertPlan plan, int slice);
    sycl::event clover_selected(int type, const uint8_t* weights, size_t expert_bytes,
                               ExpertPlan plan, const std::vector<int32_t>& counts,
                               const float* input, float* output, int rows, int width, bool separate_inputs);
};
} // namespace strata::intel
