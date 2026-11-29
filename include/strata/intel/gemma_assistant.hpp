#pragma once
#include "strata/intel/gemma_model.hpp"
#include "strata/intel/gemma_ops.hpp"
#include "strata/intel/weight_store.hpp"
#include "strata/intel/context_policy.hpp"
#include <memory>

namespace strata::intel {
// The separate Gemma4 assistant never owns or appends target KV. Layer source
// indices refer to the pinned target's last SWA/full layers (28 and29).
struct GemmaAssistantLayer {
    bool sliding=false;
    int source_layer=0,dim=0,rotation=0;
    float rope_base=0;
    bool has_output_scale=false;
};
struct GemmaAssistantGeometry {
    int width=0,ff=0,target_width=0,vocabulary=0,heads=0,window=0,model_context=0;
    float epsilon=0;
    uint64_t weight_bytes=0;
    std::vector<GemmaAssistantLayer> layers;
    static GemmaAssistantGeometry validate(const strata::GgufModel&,const GemmaGeometry& target);
};
// Scratch only: weights must already be reserved/loaded before auto-context
// admission. Includes all assistant USM and its shared full-vocabulary logits.
context_policy::Footprint gemma_assistant_workspace(const GemmaAssistantGeometry&,int context,bool split_pv=false,bool greedy_pipeline=false);

class GemmaAssistant {
    struct Impl;
    std::unique_ptr<Impl> impl_;
    const float* step_impl(int32_t token,const int32_t* device_token,int depth,int target_position,
        const ResidentTensor&,const float* normalized_target_hidden,GemmaKv target_sliding,GemmaKv target_full);
public:
    // Load/validate the original compressed assistant without allocating
    // context-dependent scratch; this permits ordinary automatic sizing.
    GemmaAssistant(sycl::queue,const std::string& path,const GemmaGeometry& target,
                   WeightMemory memory=WeightMemory::Host);
    ~GemmaAssistant();
    GemmaAssistant(const GemmaAssistant&)=delete;
    const GemmaAssistantGeometry& geometry() const;
    uint64_t weight_bytes() const;
    void allocate_workspace(int context,bool split_pv=false,bool decode_gqa=false,bool greedy_pipeline=false);
    void reset();
    // Queue one proposal. depth0 reads normalized_target_hidden; subsequent
    // depths read the previous assistant post-projection. All depths use the
    // SAME target_position P and target KV through P-1, with no KV writes.
    // The target embedding remains its original Q6_K tensor. Returned logits
    // contain the FULL vocabulary, without target softcap or sampling. Work
    // is asynchronous on the supplied in-order queue: wait before host access.
    const float* step(int32_t token,int depth,int target_position,
        const ResidentTensor& target_embedding,const float* normalized_target_hidden,
        GemmaKv target_sliding,GemmaKv target_full);
    // Optional exact greedy rollout: full-vocabulary argmax, ties to lower
    // IDs, no intermediate host reads/waits. Requires workspace admission
    // with greedy_pipeline=true. Queues count(1..3) whole forwards, waits
    // once at the end and returns proposal IDs (anchor is not included).
    // A terminal proposal does not prune GPU work: caller trims at EOS.
    std::vector<int32_t> greedy(int32_t anchor,int count,int target_position,
        const ResidentTensor& target_embedding,const float* normalized_target_hidden,
        GemmaKv target_sliding,GemmaKv target_full);
    void wait();
    unsigned take_attention_usage();
};
}
