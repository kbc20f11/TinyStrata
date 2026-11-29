// Gemma assistant semantics ported from src/gemma4/gemma4.cpp (MIT; NOTICE).
// This preserves the actual pinned assistant's original Q4_0 tensors. The
// older CUDA source comment mentioning a Q8_0 table is not its file format.
#include "strata/intel/gemma_assistant.hpp"
#include "strata/intel/qwen_ops.hpp"
#include "strata/intel/quant.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <new>
#include <set>
#include <stdexcept>

namespace strata::intel {
namespace {
[[noreturn]] void invalid(const std::string& why){throw std::runtime_error("Gemma assistant GGUF: "+why);}
void ordered(const sycl::queue& q){
    if(!q.has_property<sycl::property::queue::in_order>())throw std::invalid_argument("Gemma assistant requires an in-order queue");
}
}

GemmaAssistantGeometry GemmaAssistantGeometry::validate(const strata::GgufModel& model,const GemmaGeometry& target){
    const auto* architecture=model.meta().get("general.architecture");
    if(!architecture||architecture->type!=strata::MetaType::STRING||architecture->s!="gemma4-assistant")invalid("expected gemma4-assistant architecture");
    if(target.layers!=30||target.width!=2816||target.vocabulary!=262144||target.heads!=16||target.window!=1024||
       target.full_dim!=512||target.swa_dim!=256||target.kv_heads.size()!=30||target.sliding.size()!=30||
       !target.sliding[28]||target.sliding[29]||target.kv_heads[28]!=8||target.kv_heads[29]!=2)
        invalid("target is not the pinned26B geometry");
    const auto number=[&](const std::string& key){
        const auto* v=model.meta().get("gemma4-assistant."+key);
        if(!v||!v->is_num()||!std::isfinite(v->num()))invalid("missing/nonnumeric "+key);
        return v->num();
    };
    const auto exact=[&](const std::string& key,double expected){if(number(key)!=expected)invalid("unexpected "+key);};
    exact("embedding_length",1024);exact("feed_forward_length",8192);exact("block_count",4);
    exact("embedding_length_out",2816);exact("attention.head_count",16);exact("attention.sliding_window",1024);
    exact("attention.key_length",512);exact("attention.key_length_swa",256);
    exact("attention.value_length",512);exact("attention.value_length_swa",256);
    exact("rope.dimension_count",512);exact("rope.dimension_count_swa",256);
    exact("rope.freq_base",1000000);exact("rope.freq_base_swa",10000);
    exact("attention.shared_kv_layers",4);exact("nextn_predict_layers",4);
    exact("embedding_length_per_layer_input",0);exact("context_length",131072);
    const double epsilon=number("attention.layer_norm_rms_epsilon");
    if(std::abs(epsilon-1e-6)>1e-12)invalid("unexpected attention.layer_norm_rms_epsilon");
    GemmaAssistantGeometry g;
    g.width=1024;g.ff=8192;g.target_width=2816;g.vocabulary=262144;g.heads=16;g.window=1024;
    g.model_context=131072;g.epsilon=float(epsilon);
    const auto array=[&](const std::string& key,int layer){
        const auto* v=model.meta().get("gemma4-assistant."+key);
        if(!v||v->type!=strata::MetaType::ARRAY||v->items.size()!=4||!v->items[size_t(layer)].is_num())invalid("invalid "+key);
        return v->items[size_t(layer)].num();
    };
    std::set<std::string> expected;
    const auto tensor=[&](const std::string& name,std::vector<uint64_t> shape,uint32_t type){
        size_t shard=0;const auto* t=model.find(name,&shard);
        if(!t||t->shape!=shape||t->type!=type||!model.in_bounds(*t,shard))invalid("missing/invalid "+name);
        if(!expected.insert(name).second)invalid("duplicate tensor admission "+name);
        const uint64_t bytes=strata::tensor_payload_bytes(*t);
        g.weight_bytes=context_policy::add(g.weight_bytes,context_policy::mul((context_policy::add(bytes,255)/256),256));
    };
    tensor("nextn.pre_projection.weight",{5632,1024},2);
    tensor("nextn.post_projection.weight",{1024,2816},2);
    tensor("token_embd.weight",{1024,262144},2);
    tensor("output_norm.weight",{1024},0);tensor("rope_freqs.weight",{256},0);
    for(int l=0;l<4;++l){
        const bool sliding=l<3;
        if(array("attention.sliding_window_pattern",l)!=double(sliding)||array("attention.head_count_kv",l)!=(sliding?8:2))
            invalid("assistant KV/window pattern differs from target");
        GemmaAssistantLayer layer;
        layer.sliding=sliding;layer.source_layer=sliding?28:29;layer.dim=layer.rotation=sliding?256:512;
        layer.rope_base=sliding?10000.f:1000000.f;layer.has_output_scale=true;g.layers.push_back(layer);
        const std::string p="blk."+std::to_string(l)+".";
        for(const char* n:{"attn_norm.weight","post_attention_norm.weight","ffn_norm.weight","post_ffw_norm.weight"})tensor(p+n,{1024},0);
        tensor(p+"attn_q_norm.weight",{uint64_t(layer.dim)},0);
        tensor(p+"attn_q.weight",{1024,uint64_t(16*layer.dim)},2);
        tensor(p+"attn_output.weight",{uint64_t(16*layer.dim),1024},2);
        tensor(p+"ffn_gate.weight",{1024,8192},2);tensor(p+"ffn_up.weight",{1024,8192},2);tensor(p+"ffn_down.weight",{8192,1024},2);
        tensor(p+"layer_output_scale.weight",{1},0);
    }
    size_t count=0;
    for(size_t shard=0;shard<model.size();++shard)for(const auto& t:model.shard(shard).tensors()){
        if(!expected.count(t.name))invalid("unhandled tensor "+t.name);
        ++count;
    }
    if(count!=49||count!=expected.size())invalid("tensor count differs from pinned49-tensor assistant");
    return g;
}

context_policy::Footprint gemma_assistant_workspace(const GemmaAssistantGeometry& g,int context,bool split_pv,bool greedy_pipeline){
    if(g.width!=1024||g.ff!=8192||g.target_width!=2816||g.vocabulary!=262144||g.heads!=16||
       g.model_context!=131072||g.layers.size()!=4||context<1||context>g.model_context)
        throw std::invalid_argument("Invalid pinned Gemma assistant workspace geometry/context");
    context_policy::Footprint p;
    p.allocation(2ull*g.target_width,4); // token embedding | preceding hidden
    p.allocation(g.width,4, false,5); // residual, norm, attention out, FFN out, FFN post norm
    p.allocation(uint64_t(g.heads)*512,4,false,3); // raw/normalized query and attended values
    p.allocation(g.ff,4,false,3);p.allocation(g.target_width,4); // gate, up, GELU and next hidden
    p.allocation(g.vocabulary,4,true); // full original assistant head, CPU-readable
    p.allocation(uint64_t(context)*8*g.heads,4); // GemmaAttention scores, t=1
    if(split_pv)p.allocation(uint64_t(g.heads)*((uint64_t(context)+255)/256)*512,4);
    if(greedy_pipeline){
        p.allocation(3,sizeof(int32_t),true); // at most3 full-vocabulary proposals
        p.allocation(1,sizeof(int32_t),true); // nonfinite-logit error flag
        const uint64_t groups=(uint64_t(g.vocabulary)+255)/256;
        p.allocation(groups,sizeof(float));p.allocation(groups,sizeof(int32_t));
    }
    p.own();return p;
}

struct GemmaAssistant::Impl {
    sycl::queue queue;
    GemmaGeometry target;
    GemmaAssistantGeometry geometry;
    std::unique_ptr<WeightStore> weights;
    std::unique_ptr<GemmaAttention> attention;
    std::vector<void*> allocations;
    int context=0,next_depth=0,window_position=-1;
    bool split_pv=false,decode_gqa=false,greedy_enabled=false;
    float *concat=nullptr,*residual=nullptr,*norm=nullptr,*query_raw=nullptr,*query=nullptr,*attended=nullptr;
    float *attention_out=nullptr,*gate=nullptr,*up=nullptr,*hidden=nullptr,*ffn_out=nullptr,*post_norm=nullptr,*own=nullptr,*logits=nullptr;
    int32_t *greedy_tokens=nullptr,*greedy_error=nullptr,*argmax_ids=nullptr;
    float* argmax_values=nullptr;
    Impl(sycl::queue q,const std::string& path,const GemmaGeometry& t,WeightMemory memory):queue(std::move(q)),target(t){
        ordered(queue);
        weights=WeightStore::load_validated(queue,path,memory,[&](const strata::GgufModel& m){geometry=GemmaAssistantGeometry::validate(m,target);});
        if(weights->allocated_bytes()!=geometry.weight_bytes)throw std::runtime_error("Gemma assistant arena estimate differs from loaded weights");
    }
    ~Impl(){clear_workspace();}
    void clear_workspace() noexcept {
        try{queue.wait_and_throw();}catch(...){}
        attention.reset();for(void* pointer:allocations)try{sycl::free(pointer,queue);}catch(...){}
        allocations.clear();context=0;next_depth=0;window_position=-1;greedy_enabled=false;
        greedy_tokens=greedy_error=argmax_ids=nullptr;argmax_values=nullptr;
    }
    template<class T>T* allocate_as(size_t count,bool shared=false){
        T* pointer=shared?sycl::malloc_shared<T>(count,queue):sycl::malloc_device<T>(count,queue);
        if(!pointer)throw std::bad_alloc();
        try{allocations.push_back(pointer);}catch(...){sycl::free(pointer,queue);throw;}
        return pointer;
    }
    float* allocate(size_t count,bool shared=false){return allocate_as<float>(count,shared);}
    const ResidentTensor& tensor(const std::string& name) const {
        const auto it=weights->tensors().find(name);
        if(it==weights->tensors().end())throw std::runtime_error("Gemma assistant tensor disappeared: "+name);
        return it->second;
    }
    const float* f32(const std::string& name) const {
        const auto& t=tensor(name);
        if(t.info.type!=0)throw std::logic_error("Gemma assistant expected F32 tensor");
        return reinterpret_cast<const float*>(t.data);
    }
    void matrix(const std::string& name,const float* input,float* output){
        const auto& t=tensor(name);
        quantized_matvec(queue,int(t.info.type),t.data,input,output,int(t.info.shape[1]),int(t.info.shape[0]));
    }
    void add(const float* input,float* output){const int width=geometry.width;
        queue.parallel_for(sycl::range<1>(size_t(width)),[=](sycl::id<1> i){output[i]+=input[i];});}
    void initialize(int c,bool pv,bool gqa,bool greedy){
        if(context||!allocations.empty())throw std::logic_error("Gemma assistant workspace already initialized");
        const auto estimate=gemma_assistant_workspace(geometry,c,pv,greedy);
        const auto device=inspect_device(queue.get_device());const auto available=memory_budget(device);
        if(!context_policy::fits(available,device.max_allocation,estimate))throw std::runtime_error("Gemma assistant scratch exceeds current memory admission");
        try{
            const auto& g=geometry;
            concat=allocate(2*size_t(g.target_width));residual=allocate(g.width);norm=allocate(g.width);
            query_raw=allocate(size_t(g.heads)*512);query=allocate(size_t(g.heads)*512);attended=allocate(size_t(g.heads)*512);
            attention_out=allocate(g.width);gate=allocate(g.ff);up=allocate(g.ff);hidden=allocate(g.ff);
            ffn_out=allocate(g.width);post_norm=allocate(g.width);own=allocate(g.target_width);logits=allocate(g.vocabulary,true);
            if(greedy){
                const size_t groups=(size_t(g.vocabulary)+255)/256;
                greedy_tokens=allocate_as<int32_t>(3,true);greedy_error=allocate_as<int32_t>(1,true);
                argmax_values=allocate(groups);argmax_ids=allocate_as<int32_t>(groups);
            }
            attention=std::make_unique<GemmaAttention>(queue,c,1,g.heads,512,size_t(c)*8*512,false,pv);
            context=c;split_pv=pv;decode_gqa=gqa;greedy_enabled=greedy;
        }catch(...){clear_workspace();throw;}
    }
    void argmax(int32_t* output){
        constexpr size_t group=256;
        const int vocabulary=geometry.vocabulary;
        const size_t groups=(size_t(vocabulary)+group-1)/group;
        const float* row=logits;float* values=argmax_values;int32_t* ids=argmax_ids;int32_t* error=greedy_error;
        queue.parallel_for(sycl::nd_range<1>(groups*group,group),[=](sycl::nd_item<1> it){
            const size_t index=it.get_global_linear_id();const bool valid=index<size_t(vocabulary);
            const float value=valid?row[index]:-std::numeric_limits<float>::infinity();
            const bool finite=!valid||sycl::isfinite(value);
            const float maximum=sycl::reduce_over_group(it.get_group(),finite?value:-std::numeric_limits<float>::infinity(),sycl::maximum<float>());
            const int32_t best=sycl::reduce_over_group(it.get_group(),valid&&finite&&value==maximum?int32_t(index):vocabulary,sycl::minimum<int32_t>());
            const int bad=sycl::reduce_over_group(it.get_group(),finite?0:1,sycl::maximum<int>());
            if(it.get_local_linear_id()==0){
                values[it.get_group_linear_id()]=maximum;ids[it.get_group_linear_id()]=best;
                if(bad){sycl::atomic_ref<int32_t,sycl::memory_order::relaxed,sycl::memory_scope::device> flag(*error);flag.fetch_or(1);}
            }
        });
        queue.parallel_for(sycl::nd_range<1>(group,group),[=](sycl::nd_item<1> it){
            float best=-std::numeric_limits<float>::infinity();int32_t best_id=vocabulary;
            for(size_t index=it.get_local_linear_id();index<groups;index+=group){
                const float value=values[index];const int32_t id=ids[index];
                if(value>best||(value==best&&id<best_id)){best=value;best_id=id;}
            }
            const float maximum=sycl::reduce_over_group(it.get_group(),best,sycl::maximum<float>());
            const int32_t winner=sycl::reduce_over_group(it.get_group(),best==maximum?best_id:vocabulary,sycl::minimum<int32_t>());
            // Invalid/nonfinite rows still produce a bounded temporary ID;
            // the single final host wait checks the error flag and rejects.
            if(it.get_local_linear_id()==0)*output=winner<vocabulary?winner:0;
        });
    }
};

GemmaAssistant::GemmaAssistant(sycl::queue queue,const std::string& path,const GemmaGeometry& target,WeightMemory memory)
    :impl_(std::make_unique<Impl>(std::move(queue),path,target,memory)){}
GemmaAssistant::~GemmaAssistant()=default;
const GemmaAssistantGeometry& GemmaAssistant::geometry() const{return impl_->geometry;}
uint64_t GemmaAssistant::weight_bytes() const{return impl_->weights->allocated_bytes();}
void GemmaAssistant::allocate_workspace(int context,bool split_pv,bool decode_gqa,bool greedy_pipeline){impl_->initialize(context,split_pv,decode_gqa,greedy_pipeline);}
void GemmaAssistant::reset(){impl_->next_depth=0;impl_->window_position=-1;}
void GemmaAssistant::wait(){impl_->queue.wait_and_throw();}
unsigned GemmaAssistant::take_attention_usage(){return impl_->attention?impl_->attention->take_attention_usage():0;}

const float* GemmaAssistant::step(int32_t token,int depth,int position,const ResidentTensor& embedding,
    const float* target_hidden,GemmaKv sliding,GemmaKv full){
    return step_impl(token,nullptr,depth,position,embedding,target_hidden,sliding,full);
}

const float* GemmaAssistant::step_impl(int32_t token,const int32_t* device_token,int depth,int position,const ResidentTensor& embedding,
    const float* target_hidden,GemmaKv sliding,GemmaKv full){
    auto& p=*impl_;const auto& g=p.geometry;
    if(!p.context||(!device_token&&(token<0||token>=g.vocabulary))||depth<0||position<1||int64_t(position)+depth>=p.context)
        throw std::invalid_argument("Gemma assistant token/depth/position is outside its initialized context");
    if(embedding.info.type!=14||embedding.info.shape!=std::vector<uint64_t>{uint64_t(g.target_width),uint64_t(g.vocabulary)}||
       !embedding.data||embedding.layout!=WeightLayout::Original)
        throw std::invalid_argument("Gemma assistant requires the unchanged target Q6_K embedding");
    if(!sliding.key||!sliding.value||!sliding.key_scale||!sliding.value_scale||!full.key||!full.value||!full.key_scale||!full.value_scale||
       sliding.heads!=8||sliding.dim!=256||sliding.window!=1024||full.heads!=2||full.dim!=512||full.window!=0||
       full.capacity<position||sliding.capacity<std::min(position,g.window-1))
        throw std::invalid_argument("Gemma assistant target KV bindings differ from final target layers");
    if(depth==0){if(!target_hidden)throw std::invalid_argument("Gemma assistant first proposal needs normalized target hidden");}
    else if(depth!=p.next_depth||position!=p.window_position)throw std::logic_error("Gemma assistant proposal depths must be contiguous at one fixed target position");
    const float* previous=depth==0?target_hidden:p.own;
    float* concat=p.concat;const int e=g.target_width;const float embed_scale=std::sqrt(float(e));
    if(device_token){
        const uint8_t* table=embedding.data;const size_t stride=size_t(e)/256*210;
        p.queue.parallel_for(sycl::range<1>(2*size_t(e)),[=](sycl::id<1> i){
            if(i[0]<size_t(e))concat[i]=quant::value<14>(table+size_t(*device_token)*stride,i[0])*embed_scale;
            else concat[i]=previous[i[0]-e];
        });
    }else{
        const uint8_t* table=embedding.data+size_t(token)*(size_t(e)/256*210);
        p.queue.parallel_for(sycl::range<1>(2*size_t(e)),[=](sycl::id<1> i){
            if(i[0]<size_t(e))concat[i]=quant::value<14>(table,i[0])*embed_scale;
            else concat[i]=previous[i[0]-e];
        });
    }
    p.matrix("nextn.pre_projection.weight",p.concat,p.residual);
    for(size_t l=0;l<g.layers.size();++l){
        const auto& layer=g.layers[l];const std::string name="blk."+std::to_string(l)+".";
        rms_norm(p.queue,p.residual,p.f32(name+"attn_norm.weight"),p.norm,1,g.width,g.epsilon);
        p.matrix(name+"attn_q.weight",p.norm,p.query_raw);
        gemma_head_norm_rope(p.queue,p.query_raw,p.f32(name+"attn_q_norm.weight"),p.query,g.heads,layer.dim,layer.rotation,
                            position,1,g.epsilon,layer.rope_base,layer.sliding?nullptr:p.f32("rope_freqs.weight"));
        auto cache=layer.sliding?sliding:full;
        if(layer.sliding)--cache.window; // Asking token P has no row of its own.
        p.attention->run(p.query,cache,p.attended,g.heads,position-1,1,1.f,false,p.decode_gqa);
        p.matrix(name+"attn_output.weight",p.attended,p.attention_out);
        rms_norm(p.queue,p.attention_out,p.f32(name+"post_attention_norm.weight"),p.post_norm,1,g.width,g.epsilon);p.add(p.post_norm,p.residual);
        rms_norm(p.queue,p.residual,p.f32(name+"ffn_norm.weight"),p.norm,1,g.width,g.epsilon);
        p.matrix(name+"ffn_gate.weight",p.norm,p.gate);p.matrix(name+"ffn_up.weight",p.norm,p.up);
        gemma_geglu(p.queue,p.gate,p.up,p.hidden,g.ff);p.matrix(name+"ffn_down.weight",p.hidden,p.ffn_out);
        rms_norm(p.queue,p.ffn_out,p.f32(name+"post_ffw_norm.weight"),p.post_norm,1,g.width,g.epsilon);p.add(p.post_norm,p.residual);
        const float* scale=p.f32(name+"layer_output_scale.weight");float* residual=p.residual;const int width=g.width;
        p.queue.parallel_for(sycl::range<1>(size_t(width)),[=](sycl::id<1> i){residual[i]*=scale[0];});
    }
    rms_norm(p.queue,p.residual,p.f32("output_norm.weight"),p.norm,1,g.width,g.epsilon);
    p.matrix("token_embd.weight",p.norm,p.logits); // Full original Q4_0 head; no target softcap.
    p.matrix("nextn.post_projection.weight",p.norm,p.own);
    p.window_position=position;p.next_depth=depth+1;
    return p.logits;
}

std::vector<int32_t> GemmaAssistant::greedy(int32_t anchor,int count,int position,const ResidentTensor& embedding,
    const float* target_hidden,GemmaKv sliding,GemmaKv full){
    auto& p=*impl_;
    if(!p.greedy_enabled||count<1||count>3||anchor<0||anchor>=p.geometry.vocabulary||position<1||int64_t(position)+count-1>=p.context)
        throw std::invalid_argument("Gemma assistant greedy pipeline requires admitted scratch and1..3 proposals within context");
    *p.greedy_error=0;
    for(int depth=0;depth<count;++depth){
        step_impl(anchor,depth?p.greedy_tokens+depth-1:nullptr,depth,position,embedding,target_hidden,sliding,full);
        p.argmax(p.greedy_tokens+depth);
    }
    wait(); // The only host wait in the entire rollout.
    if(*p.greedy_error)throw std::runtime_error("Nonfinite full-vocabulary Gemma assistant proposal logits");
    return std::vector<int32_t>(p.greedy_tokens,p.greedy_tokens+count);
}
}
