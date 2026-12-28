#pragma once
#include <sycl/sycl.hpp>
#include <cstdint>
#include <memory>
#include <stdexcept>

namespace strata::intel {
struct GemmaKv {
    int8_t *key=nullptr,*value=nullptr;
    sycl::half *key_scale=nullptr,*value_scale=nullptr;
    int capacity=0,heads=0,dim=0,window=0;
};
sycl::event gemma_head_norm_rope(sycl::queue&,const float* input,const float* weights,float* output,
    int heads,int dim,int rotation,int position,int tokens,float epsilon,float base,const float* frequencies=nullptr);
sycl::event gemma_store_q8(sycl::queue&,const float* key,const float* value,GemmaKv,int position,int tokens,int32_t* error);
// The shared step error word already uses bits 0 and 1 for INT8 KV failures.
inline constexpr int32_t gemma_logit_error = 4;
inline bool gemma_finite_logit(float value) {
    // Inspect the FP32 exponent even when compiling with finite-math assumptions.
    return (sycl::bit_cast<uint32_t>(value) & 0x7f800000u) != 0x7f800000u;
}
inline sycl::event gemma_softcap_logits(sycl::queue& q,float* logits,size_t count,float cap,int32_t* error) {
    return q.parallel_for(sycl::range<1>(count),[=](sycl::id<1> i){
        const float value=logits[i];
        // tanh would silently turn an infinite projection into a finite score.
        if(!gemma_finite_logit(value)){
            sycl::atomic_ref<int32_t,sycl::memory_order::relaxed,sycl::memory_scope::device> flag(*error);
            flag.fetch_or(gemma_logit_error);
            return;
        }
        logits[i]=cap*sycl::tanh(value/cap);
    });
}
inline int gemma_checked_draft_argmax(const float* scores,int count) {
    int best=0;
    for(int i=0;i<count;++i){
        if(!gemma_finite_logit(scores[i]))throw std::runtime_error("Nonfinite Gemma assistant proposal logits");
        if(scores[i]>scores[best])best=i;
    }
    return best;
}
sycl::event gemma_geglu(sycl::queue&,const float* gate,const float* up,float* output,size_t count);
sycl::event gemma_geglu_packed(sycl::queue&,const float* gate_up,float* output,int width,int rows);
// Original Q4_0 Expert gate/up with width 2816 and four adjacent output rows.
sycl::event gemma_q4_expert_gate_up_slm(sycl::queue&,const uint8_t* weights,const int32_t* expert_ids,
    const float* input,float* output,int rows,int tokens,int picks);
sycl::event gemma_route(sycl::queue&,const float* logits,const float* expert_scales,int32_t* ids,float* weights,
    int experts,int picks,int tokens,int embedding_width);
// Original Q6_K layout, width 2816, four adjacent vocabulary rows per group.
sycl::event gemma_q6_vocab_packed(sycl::queue&,const uint8_t* weights,const float* input,
    float* output,int vocabulary,int tokens);
class GemmaAttention {
    struct Impl;std::unique_ptr<Impl> impl_;
public:
    // Each model selects split PV independently of its prefill path.
    // Grouped split PV shares value loads across head pairs in full-context layers.
    // Paired full QK shares each key across two verification rows.
    GemmaAttention(sycl::queue&,int context,int tokens,int heads,int max_dim,size_t max_cache_elements,
        bool prefill_mkl,bool split_pv=false,int verification_rows=1,bool grouped_split_pv=false,bool paired_full_qk=false);
    ~GemmaAttention();
    unsigned take_attention_usage();
    // Decode GQA also shares keys across heads within each verification
    // row when admitted by verification_rows; false keeps the original QK.
    // Whole-image calls and ordinary prefill retain their existing paths.
    sycl::event run(const float* queries,GemmaKv,float* output,int heads,int position,int tokens,float scale=1.f,bool whole_image=false,bool decode_gqa=false,bool align_verify_rows=false);
};
}
