// Native Gemma4 text/vision engine. Model formulas are the existing
// TinyStrata Gemma engine's formulas (MIT; LICENSE/NOTICE), not Qwen aliases.
#include "strata/intel/gemma_model.hpp"
#include "strata/intel/context_policy.hpp"
#include "strata/intel/attention_usage.hpp"
#include "strata/intel/gemma_assistant.hpp"
#include "strata/intel/gemma_ops.hpp"
#include "strata/intel/gemma_turn_snapshot.hpp"
#include "strata/intel/gemma_vision.hpp"
#include "strata/intel/weight_store.hpp"
#include "strata/intel/qwen_ops.hpp"
#include "strata/intel/execution_request.hpp"
#include "strata/intel/sampling_policy.hpp"
#ifdef TINYSTRATA_INTEL_MKL
#include "strata/intel/prefill_gemm.hpp"
#endif
#include "strata/common/command_inbox.hpp"
#include "strata/common/utf8_args.hpp"
#include "strata/common/utf8_path.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <new>
#include <random>
#include <sstream>
#include <stdexcept>

namespace strata::intel {
namespace {
enum class DensePath { standard, verify, verify_query };

class GemmaEngine {
    sycl::queue queue_;
    DeviceInfo device_;
    std::unique_ptr<WeightStore> weights_;
    GemmaGeometry geometry_;
    std::vector<GemmaKv> cache_;
    std::vector<void*> allocations_;
    context_policy::Footprint actual_allocations_;
    std::unique_ptr<GemmaAttention> attention_;
    std::unique_ptr<GemmaTurnSnapshot> turn_;
    std::unique_ptr<GemmaAssistant> assistant_;
#ifdef TINYSTRATA_INTEL_MKL
    std::unique_ptr<PrefillGemm> gemm_;
#endif
    int context_,chunk_,workspace_=0,position_=0;
    int requested_mtp_=0,mtp_=0,assistant_context_=0,logit_row_=0;
    const char* mtp_fallback_="none";
    bool logits_valid_=false,pv_split_=false,vision_=false,decode_gqa_=false;
    bool gpu_drafts_=false,exact_verify_dense_=false,q6_vocab_packed_=false;
    bool q4_expert_slm_=false;
    std::shared_ptr<const gemma_vision::Input> pictures_;
    float *residual_=nullptr,*norm_=nullptr,*query_raw_=nullptr,*key_raw_=nullptr,*value_raw_=nullptr;
    float *query_=nullptr,*key_=nullptr,*value_=nullptr,*attended_=nullptr,*attention_out_=nullptr;
    float *dense_gate_=nullptr,*dense_up_=nullptr,*dense_hidden_=nullptr,*dense_out_=nullptr,*dense_norm_=nullptr;
    float *router_input_=nullptr,*router_=nullptr,*expert_gu_=nullptr,*expert_hidden_=nullptr,*expert_down_=nullptr;
    float *expert_sum_=nullptr,*expert_norm_=nullptr,*weights_selected_=nullptr,*logits_=nullptr;
    int32_t *ids_=nullptr,*input_ids_=nullptr,*quant_error_=nullptr;
    int32_t *counts_=nullptr,*slots_=nullptr,*owners_=nullptr,*offsets_=nullptr,*tiles_=nullptr;
    std::vector<int> stops_;
    template<class T>T* allocate(size_t count,bool shared=false){
        if(!count||count>std::numeric_limits<size_t>::max()/sizeof(T))throw std::runtime_error("Gemma allocation overflow");
        auto* p=shared?sycl::malloc_shared<T>(count,queue_):sycl::malloc_device<T>(count,queue_);
        if(!p)throw std::bad_alloc();
        try{allocations_.push_back(p);}catch(...){sycl::free(p,queue_);throw;}
        actual_allocations_.allocation(count,sizeof(T),shared);return p;
    }
    const ResidentTensor& tensor(const std::string& name) const {
        const auto it=weights_->tensors().find(name);if(it==weights_->tensors().end())throw std::runtime_error("Missing Gemma tensor "+name);return it->second;
    }
    const float* f32(const std::string& name) const {
        const auto& t=tensor(name);if(t.info.type!=0)throw std::runtime_error("Expected F32 Gemma tensor "+name);return reinterpret_cast<const float*>(t.data);
    }
    void matrix(const std::string& name,const float* input,float* output,int tokens,
        DensePath path=DensePath::standard){
        const auto& t=tensor(name);if(t.info.shape.size()!=2)throw std::runtime_error("Gemma dense matrix rank differs");
        const int rows=int(t.info.shape[1]),width=int(t.info.shape[0]);
        if(tokens>chunk_){for(int first=0;first<tokens;first+=chunk_)matrix(name,input+size_t(first)*width,output+size_t(first)*rows,std::min(chunk_,tokens-first));return;}
        if(path!=DensePath::standard&&t.info.type==2){
            if(path==DensePath::verify_query)q4_0_verify_matmul_slm(queue_,t.data,input,output,rows,width,tokens);
            else q4_0_verify_matmul(queue_,t.data,input,output,rows,width,tokens);
            return;
        }
#ifdef TINYSTRATA_INTEL_MKL
        if(gemm_&&tokens>=16&&t.info.type!=0){gemm_->dense(int(t.info.type),t.data,input,output,rows,width,tokens);return;}
#endif
        quantized_matmul(queue_,int(t.info.type),t.data,input,output,rows,width,tokens);
    }
    void expert_matrix(const ResidentTensor& t,ExpertPlan plan,const float* input,float* output,int rows,int width,bool separate,int tokens,const int32_t* ids=nullptr){
        if(!ids)ids=ids_;
        if(tokens>chunk_){
            for(int first=0;first<tokens;first+=chunk_){
                const int n=std::min(chunk_,tokens-first);auto sub=plan;sub.tokens=n;
                if(n>=16)plan_experts(queue_,ids+size_t(first)*geometry_.picks,sub);
                expert_matrix(t,sub,input+size_t(first)*(separate?geometry_.picks:1)*width,
                    output+size_t(first)*geometry_.picks*rows,rows,width,separate,n,ids+size_t(first)*geometry_.picks);
            }
            return;
        }
#ifdef TINYSTRATA_INTEL_MKL
        if(gemm_&&tokens>=16){gemm_->selected(int(t.info.type),t.data,t.bytes/geometry_.experts,plan,input,output,rows,width,separate);return;}
#endif
        if(tokens>=16)selected_matmul(queue_,int(t.info.type),t.data,plan,input,output,rows,width,separate);
        else selected_matvec(queue_,int(t.info.type),t.data,ids,geometry_.picks,input,output,rows,width,separate,tokens);
    }
    void add(const float* input,float* destination,size_t count){queue_.parallel_for(sycl::range<1>(count),[=](sycl::id<1> i){destination[i]+=input[i];});}
    void clear_target_workspace() noexcept {
        turn_.reset();attention_.reset();
#ifdef TINYSTRATA_INTEL_MKL
        gemm_.reset();
#endif
        for(auto* p:allocations_)try{sycl::free(p,queue_);}catch(...){}
        allocations_.clear();cache_.clear();actual_allocations_={};
    }
    void release() noexcept {
        try{queue_.wait_and_throw();}catch(...){}
        assistant_.reset();clear_target_workspace();weights_.reset();
    }
public:
    GemmaEngine(const std::string& path,unsigned device,int context,int chunk,WeightMemory memory,bool prefill_mkl,bool vision=false,
                int requested_mtp=0,const std::string& draft_path={})
        :queue_(select_device(device),sycl::property::queue::in_order{}),
            device_(inspect_device(queue_.get_device())),context_(context),chunk_(chunk),requested_mtp_(requested_mtp),vision_(vision){
        if(context<0||context>context_policy::full_limit||chunk<1||chunk>context_policy::gemm_max_tokens)throw std::runtime_error("Gemma context must be auto or1..262144; chunk 1..4096 required");
        bool measured_runtime=false;
#ifdef TINYSTRATA_INTEL_AOT_TARGET
        measured_runtime=std::string(TINYSTRATA_INTEL_AOT_TARGET)=="intel_gpu_ptl_h";
#endif
        const bool arc_b390=measured_runtime&&device_.vendor_id==0x8086&&device_.device_id==0xB082&&device_.integrated&&device_.ptl_h_aot;
        pv_split_=arc_b390;
        decode_gqa_=arc_b390;
        gpu_drafts_=arc_b390;
        exact_verify_dense_=arc_b390;
        q6_vocab_packed_=arc_b390;
        q4_expert_slm_=arc_b390;
        if(const char* value=std::getenv("TINYSTRATA_INTEL_GEMMA_SPLIT_PV")){
            const std::string mode(value);
            if(!mode.empty()&&mode!="0"&&mode!="1")throw std::runtime_error("Gemma PV candidate accepts only0/1");
            pv_split_=mode=="1";
        }
        try{
            ExecutionRequest loading;
            weights_=WeightStore::load_validated(queue_,path,memory,[&](const strata::GgufModel& m){geometry_=GemmaGeometry::validate(m);},true);
            const auto& g=geometry_;
            context_policy::GemmaSpec context_shape;
            context_shape.chunk=chunk_;context_shape.mkl=prefill_mkl;context_shape.pv_split=pv_split_;context_shape.vision=vision_;
            auto remaining=memory_budget(device_);
            const bool automatic=context_policy::chunk_auto();
            auto estimate=[&](uint64_t tokens,int rows){
                auto shape=context_shape;shape.chunk=rows;
                return context_policy::gemma(tokens,shape);
            };
            context_policy::Selection chosen;
            context_policy::ChunkPlan chunks;
            const auto choose=[&](auto footprint){
                chunks=context_policy::chunk_plan(chunk,context,g.model_context,remaining,device_.max_allocation,footprint,automatic);
                chunk_=chunks.rows;
                context_shape.chunk=chunk_;
                chosen=context_policy::select(context,g.model_context,remaining,device_.max_allocation,
                    [&](uint64_t tokens){return footprint(tokens,chunk_);});
            };
            const auto budget_fallback=[&]{
                assistant_.reset();mtp_=0;assistant_context_=0;mtp_fallback_="uma_budget";
                remaining=memory_budget(device_);
            };
            const auto choose_target_only=[&]{
                context_shape.logit_rows=1;
                choose(estimate);
            };
            if(requested_mtp_){
                constexpr uint64_t pinned_assistant_bytes=251939328;
                std::error_code error;
                const auto bytes=draft_path.empty()?0:std::filesystem::file_size(strata::paths::native_path(draft_path),error);
                if(error||bytes!=pinned_assistant_bytes)mtp_fallback_="assistant_missing";
                else{
                    context_shape.logit_rows=uint64_t(requested_mtp_+1);
                    auto forecast=estimate(context?uint64_t(context):context_policy::auto_quantum,automatic?1024:chunk);
                    forecast.allocation(bytes,1,memory!=WeightMemory::Device);
                    if(!context_policy::fits(remaining,device_.max_allocation,forecast))mtp_fallback_="uma_budget";
                    else try{
                        assistant_=std::make_unique<GemmaAssistant>(queue_,draft_path,g,memory);
                    }catch(const sycl::exception& failure){
                        if(failure.code()!=sycl::errc::memory_allocation)throw;
                        budget_fallback();
                    }catch(const std::bad_alloc&){budget_fallback();}
                    catch(const std::exception& failure){
                        mtp_fallback_="assistant_missing";
                        std::fprintf(stderr,"Gemma MTP assistant could not load: %s\n",failure.what());
                    }
                    if(assistant_)try{
                        remaining=memory_budget(device_);
                        const int draft_limit=assistant_->geometry().model_context;
                        choose([&](uint64_t tokens,int rows){
                            auto target=estimate(tokens,rows);
                            const auto draft=gemma_assistant_workspace(assistant_->geometry(),std::min(int(tokens),draft_limit),pv_split_,gpu_drafts_);
                            target.device=context_policy::add(target.device,draft.device);
                            target.host_visible=context_policy::add(target.host_visible,draft.host_visible);
                            target.host_only=context_policy::add(target.host_only,draft.host_only);
                            target.largest=std::max(target.largest,draft.largest);
                            return target;
                        });
                        assistant_context_=std::min(chosen.tokens,draft_limit);
                        assistant_->allocate_workspace(assistant_context_,pv_split_,decode_gqa_,gpu_drafts_);
                        mtp_=requested_mtp_;
                    }catch(const sycl::exception& failure){
                        if(failure.code()!=sycl::errc::memory_allocation)throw;
                        budget_fallback();
                    }catch(const std::bad_alloc&){budget_fallback();}
                    catch(const std::runtime_error& failure){
                        std::fprintf(stderr,"Gemma MTP assistant workspace could not fit: %s\n",failure.what());
                        budget_fallback();
                    }
                }
            }
            if(!mtp_)choose_target_only();
            const auto allocate_target_workspace=[&]{
                context_=chosen.tokens;
                workspace_=int(gemma_vision::workspace(chunk_,context_,vision_));const size_t n=size_t(workspace_);
                size_t cache_elements=0;
                for(int l=0;l<g.layers;++l)cache_elements=std::max(cache_elements,g.capacity(l,context_,workspace_)*g.kv_heads[l]*g.dim(l));
                cache_.resize(g.layers);
                for(int l=0;l<g.layers;++l){auto& c=cache_[l];c.capacity=int(g.capacity(l,context_,workspace_));c.heads=g.kv_heads[l];c.dim=g.dim(l);c.window=g.sliding[l]?g.window:0;
                    const size_t cells=size_t(c.capacity)*c.heads*c.dim;c.key=allocate<int8_t>(cells);c.value=allocate<int8_t>(cells);c.key_scale=allocate<sycl::half>(cells/32);c.value_scale=allocate<sycl::half>(cells/32);}
                turn_=std::make_unique<GemmaTurnSnapshot>(cache_);
                if(turn_->bytes()!=gemma_prefix::snapshot_bytes(std::min(size_t(context_),size_t(g.window+workspace_)),8,g.swa_dim,25))
                    throw std::logic_error("Gemma turn snapshot differs from admitted host footprint");
                actual_allocations_.host(turn_->bytes());
                residual_=allocate<float>(n*g.width);norm_=allocate<float>(n*g.width);
                query_raw_=allocate<float>(n*g.heads*g.full_dim);query_=allocate<float>(n*g.heads*g.full_dim);
                key_raw_=allocate<float>(n*8*g.swa_dim);value_raw_=allocate<float>(n*8*g.swa_dim);key_=allocate<float>(n*8*g.swa_dim);value_=allocate<float>(n*8*g.swa_dim);
                attended_=allocate<float>(n*g.heads*g.full_dim);attention_out_=allocate<float>(n*g.width);
                dense_gate_=allocate<float>(n*g.dense_ff);dense_up_=allocate<float>(n*g.dense_ff);dense_hidden_=allocate<float>(n*g.dense_ff);
                dense_out_=allocate<float>(n*g.width);dense_norm_=allocate<float>(n*g.width);router_input_=allocate<float>(n*g.width);router_=allocate<float>(n*g.experts);
                expert_gu_=allocate<float>(n*g.picks*2*g.expert_ff);expert_hidden_=allocate<float>(n*g.picks*g.expert_ff);expert_down_=allocate<float>(n*g.picks*g.width);
                expert_sum_=allocate<float>(n*g.width);expert_norm_=allocate<float>(n*g.width);weights_selected_=allocate<float>(n*g.picks);ids_=allocate<int32_t>(n*g.picks);
                input_ids_=allocate<int32_t>(n,true);quant_error_=allocate<int32_t>(1,true);
                logits_=allocate<float>(size_t(g.vocabulary)*context_shape.logit_rows,true);
                counts_=allocate<int32_t>(g.experts);slots_=allocate<int32_t>(n*g.experts);
                const size_t max_tiles=(n*g.picks+3)/4+g.experts;owners_=allocate<int32_t>(max_tiles);offsets_=allocate<int32_t>(max_tiles);tiles_=allocate<int32_t>(1);
                if(actual_allocations_.device!=chosen.bytes.owned_device||actual_allocations_.host_visible!=chosen.bytes.owned_host_visible||actual_allocations_.largest>chosen.bytes.largest||actual_allocations_.host_only!=chosen.bytes.host_only-(16ull<<20)-(vision_?gemma_vision::host_reservation(context_,g.width):0))
                    throw std::logic_error("Gemma context planner differs from actual engine allocations");
                attention_=std::make_unique<GemmaAttention>(queue_,context_,chunk_,g.heads,g.full_dim,cache_elements,
                    prefill_mkl,pv_split_,int(context_shape.logit_rows),arc_b390&&pv_split_,arc_b390);
#ifdef TINYSTRATA_INTEL_MKL
                if(prefill_mkl)gemm_=std::make_unique<PrefillGemm>(queue_,1,chunk_,0,g.heads*g.full_dim,g.width);
#endif
            };
            try{allocate_target_workspace();}
            catch(const sycl::exception& failure){
                if(!mtp_||failure.code()!=sycl::errc::memory_allocation)throw;
                clear_target_workspace();budget_fallback();choose_target_only();allocate_target_workspace();
            }catch(const std::bad_alloc&){
                if(!mtp_)throw;
                clear_target_workspace();budget_fallback();choose_target_only();allocate_target_workspace();
            }
            std::printf("INFO gemma_turn_checkpoint=1 turn_snapshot_host_bytes=%zu\n",turn_->bytes());std::fflush(stdout);
            std::fprintf(stderr,"Intel Gemma split_pv=%d decode_only=1 min_visible=1024 key_tile=256 scratch_bytes=%llu\n",int(pv_split_),
                (unsigned long long)(pv_split_?uint64_t(g.heads)*((context_+255)/256)*g.full_dim*sizeof(float)*context_shape.logit_rows:0));
            std::printf("INFO gemma_pv_split=%d\n",int(pv_split_));std::fflush(stdout);
            stops_=g.terminal_tokens;
            std::fprintf(stderr,"Intel Gemma terminal_ids=");for(int id:stops_)std::fprintf(stderr,"%d,",id);std::fprintf(stderr," full_vocabulary_lookup=1\n");
            std::fprintf(stderr,"Intel Gemma4 layers=%d width=%d SWA_window=%d full_dim=%d swa_dim=%d experts=%d picks=%d KV=int8 cache_bytes=%llu single_weight_store=1\n",g.layers,g.width,g.window,g.full_dim,g.swa_dim,g.experts,g.picks,(unsigned long long)g.cache_bytes(context_,workspace_));
            context_policy::report_chunks(chunks);
            context_policy::report(chosen,g.model_context,remaining,device_.max_allocation);
            std::printf("INFO gemma_image_workspace=%d gemma_image_payload_host_reserve=%llu\n",workspace_,(unsigned long long)(vision_?gemma_vision::host_reservation(context_,g.width):0));std::fflush(stdout);
        }catch(...){release();throw;}
    }
    ~GemmaEngine(){release();}
    const DeviceInfo& device_info() const{return device_;}
    int context() const{return context_;}int chunk() const{return chunk_;}int consumed() const{return position_;}int vocabulary() const{return geometry_.vocabulary;}
    int requested_mtp() const{return requested_mtp_;}int mtp() const{return mtp_;}
    int verification_rows() const{return 1+std::clamp(assistant_context_-position_,0,mtp_);}
    const char* mtp_fallback() const{return mtp_fallback_;}
    bool gpu_drafts() const{return gpu_drafts_;}
    uint64_t assistant_bytes() const{return assistant_?assistant_->weight_bytes():0;}
    unsigned take_attention_usage(){return attention_->take_attention_usage();}
    int width() const{return geometry_.width;}bool vision_enabled()const{return vision_;}
    void images(std::shared_ptr<const gemma_vision::Input> input){queue_.wait_and_throw();pictures_=std::move(input);}
    bool terminal(int token) const{return std::find(stops_.begin(),stops_.end(),token)!=stops_.end();}
    bool logits_valid()const{return logits_valid_;}
    bool turn_valid()const{return turn_->valid();}
    void invalidate_turn(){turn_->invalidate();}
    void reset(){queue_.wait_and_throw();position_=0;logits_valid_=false;invalidate_turn();if(assistant_)assistant_->reset();}
    bool save_turn(size_t logical,const std::atomic<bool>* cancelled){return turn_->save(queue_,logical,size_t(position_),size_t(chunk_),cancelled);}
    void restore_turn(){if(turn_->position()>size_t(position_))throw std::logic_error("Gemma turn is ahead of resident KV");position_=int(turn_->restore(queue_));logits_valid_=false;}
    void rewind_one(){
        if(position_<1)throw std::logic_error("Gemma cannot replay before position0");
        for(const auto& c:cache_)if(c.window&&!gemma_prefix::ring_retains(size_t(position_-1),size_t(position_),c.capacity,c.window))
            throw std::logic_error("Gemma replay no longer retains the required window");
        queue_.wait_and_throw();--position_;logits_valid_=false;
    }
    const float* logits(){if(!logits_valid_)throw std::runtime_error("Gemma logits are not available");return logits_+size_t(logit_row_)*vocabulary();}
    int draft(int token,int depth){
        if(!assistant_||!logits_valid_)throw std::logic_error("Gemma assistant has no committed target hidden row");
        const auto* scores=assistant_->step(token,depth,position_,tensor("token_embd.weight"),norm_+size_t(logit_row_)*width(),cache_[28],cache_[29]);
        assistant_->wait();
        return gemma_checked_draft_argmax(scores,vocabulary());
    }
    std::vector<int32_t> draft_window(int token,int count){
        if(!assistant_||!logits_valid_)throw std::logic_error("Gemma assistant has no committed target hidden row");
        return assistant_->greedy(token,count,position_,tensor("token_embd.weight"),norm_+size_t(logit_row_)*width(),cache_[28],cache_[29]);
    }
    const float* verification_logits(int row) const{return logits_+size_t(row)*vocabulary();}
    void keep_verification(int start,int kept){
        if(kept<1||start<0||start+kept>position_)throw std::logic_error("Invalid Gemma verification prefix");
        for(const auto& cache:cache_)if(cache.window&&!gemma_prefix::ring_retains(size_t(start+kept),size_t(position_),cache.capacity,cache.window))
            throw std::logic_error("Gemma verification overwrote a retained sliding-window row");
        // The ring has window+workspace rows; uncommitted rows stay beyond
        // the logical end and are masked until the next step writes them.
        position_=start+kept;
        logit_row_=kept-1;
    }
    const float* step_many(const int* tokens,int count,bool final=true,const std::atomic<bool>* cancelled=nullptr,bool decoding=false,bool verify=false){
        const auto* picture=pictures_?gemma_vision::image_at(*pictures_,size_t(position_)):nullptr;
        if(count<1||count>workspace_||position_+count>context_||(count>chunk_&&(!picture||picture->cell!=size_t(position_)||picture->rows!=size_t(count))))throw std::runtime_error("Gemma step exceeds context/chunk or splits a picture");
        if(pictures_)for(const auto& im:pictures_->images)if(im.cell<size_t(position_+count)&&im.cell+im.rows>size_t(position_)&&
            (!picture||im.cell!=size_t(position_)||im.rows!=size_t(count)))throw std::runtime_error("Gemma image must occupy one complete evaluation");
        for(int i=0;i<count;++i)if(tokens[i]<0||tokens[i]>=vocabulary())throw std::runtime_error("Gemma token outside vocabulary");
        if(cancelled&&cancelled->load())return nullptr;
        if(verify&&(!mtp_||!final||!decoding||count>mtp_+1||picture))throw std::logic_error("Invalid Gemma verification window");
        const auto& g=geometry_;const int width=g.width,picks=g.picks,ff=g.expert_ff,heads=g.heads;const size_t all=size_t(count)*width;
        // A speculative window must use the target's single-token math.
        const bool grouped_attention = decoding && decode_gqa_;
        const bool exact_dense=verify&&exact_verify_dense_&&count>=2&&count<=4;
        const auto dense_path=exact_dense?DensePath::verify:DensePath::standard;
        const auto query_path=exact_dense?DensePath::verify_query:DensePath::standard;
        std::copy_n(tokens,count,input_ids_);*quant_error_=0;logits_valid_=false;
        const auto& table=tensor("token_embd.weight");float* residual=residual_;
        if(picture)queue_.memcpy(residual_,pictures_->embeddings.data()+picture->offset,all*sizeof(float));
        else{
            embedding_lookup(queue_,int(table.info.type),table.data,input_ids_,residual_,width,count);
            const float embed=std::sqrt(float(width));queue_.parallel_for(sycl::range<1>(all),[=](sycl::id<1> i){residual[i]*=embed;});
        }
        for(int l=0;l<g.layers;++l){
            if(cancelled&&cancelled->load()){queue_.wait_and_throw();reset();return nullptr;}
            const std::string p="blk."+std::to_string(l)+".";const int dim=g.dim(l),kv=g.kv_heads[l];
            rms_norm(queue_,residual_,f32(p+"attn_norm.weight"),norm_,count,width,g.epsilon);
            matrix(p+"attn_q.weight",norm_,query_raw_,count,query_path);
            matrix(p+"attn_k.weight",norm_,key_raw_,count,dense_path);
            const float* raw_value=key_raw_;
            if(g.sliding[l]){matrix(p+"attn_v.weight",norm_,value_raw_,count,dense_path);raw_value=value_raw_;}
            const float* frequency=g.sliding[l]?nullptr:f32("rope_freqs.weight");
            gemma_head_norm_rope(queue_,query_raw_,f32(p+"attn_q_norm.weight"),query_,heads,dim,g.rotation(l),position_,count,g.epsilon,g.base(l),frequency);
            gemma_head_norm_rope(queue_,key_raw_,f32(p+"attn_k_norm.weight"),key_,kv,dim,g.rotation(l),position_,count,g.epsilon,g.base(l),frequency);
            gemma_head_norm_rope(queue_,raw_value,nullptr,value_,kv,dim,0,position_,count,g.epsilon,1.f);
            gemma_store_q8(queue_,key_,value_,cache_[l],position_,count,quant_error_);
            attention_->run(query_,cache_[l],attended_,heads,position_,count,1.f,picture!=nullptr,
                grouped_attention,verify&&grouped_attention);
            matrix(p+"attn_output.weight",attended_,attention_out_,count,dense_path);
            rms_norm(queue_,attention_out_,f32(p+"post_attention_norm.weight"),norm_,count,width,g.epsilon);add(norm_,residual_,all);
            // Router, dense MLP and routed FFN read differently normalized
            // copies of this same post-attention residual.
            rms_norm(queue_,residual_,f32(p+"ffn_gate_inp.scale"),router_input_,count,width,g.epsilon);
            matrix(p+"ffn_gate_inp.weight",router_input_,router_,count);
            gemma_route(queue_,router_,f32(p+"ffn_down_exps.scale"),ids_,weights_selected_,g.experts,picks,count,width);
            rms_norm(queue_,residual_,f32(p+"ffn_norm.weight"),norm_,count,width,g.epsilon);
            matrix(p+"ffn_gate.weight",norm_,dense_gate_,count,dense_path);
            matrix(p+"ffn_up.weight",norm_,dense_up_,count,dense_path);
            gemma_geglu(queue_,dense_gate_,dense_up_,dense_hidden_,size_t(count)*g.dense_ff);
            matrix(p+"ffn_down.weight",dense_hidden_,dense_out_,count,dense_path);
            rms_norm(queue_,dense_out_,f32(p+"post_ffw_norm_1.weight"),dense_norm_,count,width,g.epsilon);
            rms_norm(queue_,residual_,f32(p+"pre_ffw_norm_2.weight"),norm_,count,width,g.epsilon);
            ExpertPlan plan{counts_,slots_,owners_,offsets_,tiles_,g.experts,count,picks};
            if(count>=16&&count<=chunk_)plan_experts(queue_,ids_,plan);
            const auto& gate_up=tensor(p+"ffn_gate_up_exps.weight");
            if(q4_expert_slm_&&verify&&count>=2&&count<=4&&count<=chunk_&&width==2816&&(2*ff)%4==0&&
                picks<=8&&gate_up.info.type==2&&gate_up.layout==WeightLayout::Original&&
                reinterpret_cast<uintptr_t>(gate_up.data)%alignof(uint32_t)==0)
                gemma_q4_expert_gate_up_slm(queue_,gate_up.data,ids_,norm_,expert_gu_,2*ff,count,picks);
            else expert_matrix(gate_up,plan,norm_,expert_gu_,2*ff,width,false,count);
            gemma_geglu_packed(queue_,expert_gu_,expert_hidden_,ff,count*picks);
            expert_matrix(tensor(p+"ffn_down_exps.weight"),plan,expert_hidden_,expert_down_,width,ff,true,count);
            float *sum=expert_sum_;const float *down=expert_down_,*weight=weights_selected_;
            queue_.parallel_for(sycl::range<1>(all),[=](sycl::id<1> i){const size_t token=i[0]/width,col=i[0]%width;float v=0;for(int k=0;k<picks;++k)v+=weight[token*picks+k]*down[(token*picks+k)*width+col];sum[i]=v;});
            rms_norm(queue_,expert_sum_,f32(p+"post_ffw_norm_2.weight"),expert_norm_,count,width,g.epsilon);add(dense_norm_,expert_norm_,all);
            rms_norm(queue_,expert_norm_,f32(p+"post_ffw_norm.weight"),norm_,count,width,g.epsilon);add(norm_,residual_,all);
            const float* scale=f32(p+"layer_output_scale.weight");
            queue_.parallel_for(sycl::range<1>(all),[=](sycl::id<1> i){residual[i]*=scale[0];});
        }
        if(final){
            const int rows=verify?count:1;
            rms_norm(queue_,residual_+size_t(count-rows)*width,f32("output_norm.weight"),norm_,rows,width,g.epsilon);
            if(q6_vocab_packed_&&verify&&table.info.type==14&&width==2816&&
                g.vocabulary%4==0&&rows>=2&&rows<=4&&reinterpret_cast<uintptr_t>(table.data)%alignof(uint32_t)==0)
                gemma_q6_vocab_packed(queue_,table.data,norm_,logits_,g.vocabulary,rows);
            else quantized_matmul(queue_,int(table.info.type),table.data,norm_,logits_,g.vocabulary,width,rows);
            gemma_softcap_logits(queue_,logits_,size_t(rows)*g.vocabulary,g.softcap,quant_error_);
        }
        queue_.wait_and_throw();
        if(*quant_error_&gemma_logit_error)throw std::runtime_error("Nonfinite Gemma target logits");
        if(*quant_error_)throw std::runtime_error("Nonfinite/overflow Gemma INT8 KV input");
        if(cancelled&&cancelled->load()){reset();return nullptr;}
        position_+=count;logits_valid_=final;logit_row_=verify?count-1:0;
        return final?logits():residual_;
    }
};

std::vector<int> parse_tokens(std::string text){
    std::replace(text.begin(),text.end(),',',' ');std::istringstream stream(text);std::vector<int> ids;int64_t id;
    while(stream>>id){if(id<0||id>std::numeric_limits<int>::max())throw std::runtime_error("Invalid token ID");ids.push_back(int(id));}
    if(!stream.eof()||ids.empty())throw std::runtime_error("Expected nonempty token ID list");return ids;
}
int integer(const std::string& text,int maximum){
    if(text.empty()||text.find_first_not_of("0123456789")!=std::string::npos)throw std::runtime_error("Expected nonnegative integer");
    const uint64_t v=std::stoull(text);if(v>uint64_t(maximum))throw std::runtime_error("Integer outside supported range");return int(v);
}
void option(sampling_policy::Sampling& s,const std::string& text){
    const auto at=text.find('=');const std::string k=text.substr(0,at),v=text.substr(at+1);size_t used=0;
    if(k=="seed"){if(v.empty()||v.find_first_not_of("0123456789")!=std::string::npos)throw std::runtime_error("Invalid seed");s.seed=std::stoull(v);return;}
    const float n=std::stof(v,&used);if(used!=v.size()||!std::isfinite(n))throw std::runtime_error("Invalid sampler field");
    if(k=="temperature"&&n>=0)s.temperature=n;
    else if(k=="top_p"&&n>0&&n<=1)s.top_p=n;
    else if(k=="min_p"&&n>=0&&n<=1)s.min_p=n;
    else if(k=="top_k")s.top_k=integer(v,64);
    else if(k=="penalty_repeat"&&n>0)s.repeat=n;
    else if(k=="penalty_freq")s.frequency=n;
    else if(k=="penalty_present")s.presence=n;
    else if(k=="penalty_last_n"&&n>=-1&&n<=32768&&n==std::floor(n))s.last_n=int(n);
    else if((k=="mtp_auto"||k=="lookup_draft")&&n==0){}
    else throw std::runtime_error("Unsupported Gemma request option: "+text);
}
int serve(GemmaEngine& e){
    const auto& d=e.device_info();
    std::printf("INFO backend=sycl experimental=1 model=gemma-4-26b-a4b-it family=gemma4 kv=int8 mtp=%d requested_mtp=%d assistant=%d mtp_fallback=%s assistant_weight_bytes=%llu chunk=%d vision=%d memory_model=%s single_weight_store=1 expert_gpu_percent=100 expert_cpu_percent=0 device_vendor=%u device_id=%u device_integrated=%d device_architecture=%s adapter_luid=%s adapter_node_mask=%u kv_used_tokens=0\nREADY %d stop\n",
        e.mtp(),e.requested_mtp(),int(e.mtp()>0),e.mtp_fallback(),static_cast<unsigned long long>(e.assistant_bytes()),e.chunk(),int(e.vision_enabled()),
        d.integrated?"uma":"discrete",d.vendor_id,d.device_id,int(d.integrated),d.architecture.c_str(),d.adapter_luid.empty()?"unknown":d.adapter_luid.c_str(),d.adapter_node_mask,e.context());
    std::fflush(stdout);
    strata::common::CommandInbox inbox;std::string line;std::vector<int> live,saved;
    auto live_pictures=std::make_shared<const gemma_vision::Input>();auto saved_pictures=live_pictures;
    int reported_position=0;
    const auto report_position=[&]{if(reported_position!=e.consumed()){reported_position=e.consumed();std::printf("INFO kv_used_tokens=%d\n",reported_position);std::fflush(stdout);}};
    while(inbox.next(line)){
        if(line=="QUIT")return 0;if(line.empty())continue;
        std::vector<int> prompt;int count=0;sampling_policy::Sampling sampling;
        bool checkpoint=true,seen_checkpoint=false,seen_turn=false;size_t turn_at=0;
        const bool geni=line.rfind("GENI ",0)==0;int image_pad=-1;bool seen_pad=false;
        auto next_pictures=std::make_shared<gemma_vision::Input>();
        try{
            if(!geni&&line.rfind("GEN ",0)!=0)throw std::runtime_error("Gemma route expects GEN or GENI");
            if(geni&&!e.vision_enabled())throw std::runtime_error("Gemma images require --vision");
            std::istringstream in(line.substr(geni?5:4));std::string field,ids;
            if(!(in>>field))throw std::runtime_error("Missing output count");count=integer(field,e.context());
            while(in>>field){if(ids.empty()&&field.find('=')!=std::string::npos){
                if(field.rfind("ckpt=",0)==0){if(seen_checkpoint)throw std::runtime_error("Duplicate Gemma ckpt option");checkpoint=integer(field.substr(5),1)!=0;seen_checkpoint=true;}
                else if(field.rfind("turn_at=",0)==0){if(seen_turn)throw std::runtime_error("Duplicate Gemma turn_at option");turn_at=size_t(integer(field.substr(8),e.context()));seen_turn=true;}
                else if(field.rfind("image_pad=",0)==0){if(seen_pad)throw std::runtime_error("Duplicate Gemma image_pad option");image_pad=integer(field.substr(10),e.vocabulary()-1);seen_pad=true;}
                else if(field.rfind("img_keys=",0)==0){const auto keys=field.substr(9);if(keys.empty()||keys.size()>8192||keys.find_first_not_of("0123456789abcdef,")!=std::string::npos)throw std::runtime_error("Invalid Gemma image cache keys");}
                else option(sampling,field);
            }else{if(!ids.empty())ids+=' ';ids+=field;}}
            std::string file;
            if(geni){
                const auto split=ids.find_last_of(" \t");if(split==std::string::npos||!seen_pad)throw std::runtime_error("GENI requires image_pad, embeddings file and token IDs");
                file=ids.substr(0,split);ids=ids.substr(split+1);
                while(!file.empty()&&(file.back()==' '||file.back()=='\t'))file.pop_back();
                if(file.size()>=2&&file.front()=='"'&&file.back()=='"')file=file.substr(1,file.size()-2);
            }else if(seen_pad)throw std::runtime_error("image_pad requires GENI");
            prompt=parse_tokens(ids);if(count<1||prompt.size()+size_t(count)>size_t(e.context()))throw std::runtime_error("Gemma request exceeds context");
            for(int id:prompt)if(id>=e.vocabulary())throw std::runtime_error("Gemma token outside vocabulary");
            turn_at=gemma_prefix::turn_boundary(turn_at,prompt.size());
            if(geni){std::string error;if(!gemma_vision::load(file,prompt,e.width(),e.context(),image_pad,*next_pictures,error))throw std::runtime_error(error);}
            if(!gemma_vision::whole_prefix(*next_pictures,turn_at))throw std::runtime_error("Gemma turn_at cannot split a picture");
        }catch(const std::exception& error){std::printf("ERROR %s\n",error.what());std::fflush(stdout);continue;}
        ExecutionRequest active;const auto start=std::chrono::steady_clock::now();
        if(live.size()!=size_t(e.consumed()))throw std::logic_error("Gemma committed history/position mismatch");
        auto reuse=gemma_prefix::choose(live,prompt,saved,size_t(e.consumed()),e.logits_valid(),e.turn_valid(),checkpoint);
        const auto& reused_pictures=reuse.source==gemma_prefix::Source::saved_turn?saved_pictures:live_pictures;
        if(!gemma_vision::same_prefix(*reused_pictures,*next_pictures,reuse.tokens,e.width()))reuse={};
        if(reuse.source==gemma_prefix::Source::reset){e.reset();live.clear();saved.clear();}
        else if(reuse.source==gemma_prefix::Source::saved_turn){e.restore_turn();live=saved;}
        else if(reuse.source==gemma_prefix::Source::replay_last){e.rewind_one();live.resize(reuse.tokens);}
        // Exact image bytes, positions and whole-image boundaries have been
        // compared before state mutation. Rebind saved/live metadata to this
        // request's one payload; the old/new validation peak is bounded at two.
        if(!saved.empty()&&(!gemma_prefix::prefix(saved,prompt)||!gemma_vision::same_prefix(*saved_pictures,*next_pictures,saved.size(),e.width()))){e.invalidate_turn();saved.clear();}
        saved_pictures=next_pictures;live_pictures=next_pictures;e.images(next_pictures);
        const size_t reused=reuse.tokens;
        report_position();std::printf("RESUME %zu\n",reused);std::fflush(stdout);
        size_t consumed=reused;const float* logits=nullptr;
        for(;consumed<prompt.size()&&!inbox.cancelled().load();){const int n=int(gemma_vision::next_count(*next_pictures,consumed,prompt.size()-consumed,e.chunk()));
            const size_t before=consumed;
            logits=e.step_many(prompt.data()+consumed,n,consumed+n==prompt.size(),&inbox.cancelled());if(!logits)break;consumed+=n;
            live.insert(live.end(),prompt.begin()+before,prompt.begin()+consumed);
            // Keep the existing cold-prefill chunks. Save their complete SWA
            // rings but attach only the requested logical boundary. Causal
            // masking ignores later rows, and every fresh suffix rewrites them.
            if(checkpoint&&before<turn_at&&turn_at<=consumed){
                saved.clear();
                if(e.save_turn(turn_at,&inbox.cancelled()))saved.assign(prompt.begin(),prompt.begin()+turn_at);
            }
            const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            report_position();std::printf("PP %zu %zu %.3f\n",consumed,prompt.size(),ms);std::fflush(stdout);}
        const auto decode_start=std::chrono::steady_clock::now();const double prefill=std::chrono::duration<double,std::milli>(decode_start-start).count();
        const auto prefill_attention=attention_usage::format(e.take_attention_usage());
        const uint64_t seed=sampling.seed?sampling.seed:std::random_device{}();
        std::vector<int> history(prompt);std::mt19937_64 random(seed);
        int produced=0;const char* finish="length";
        uint64_t accepted=0,offered=0,rounds=0;
        std::array<uint64_t,3> accepted_by_depth{},offered_by_depth{};
        double draft_ms=0,verify_ms=0;
        sampling_policy::Scratch target_scratch;
        auto* target_buffers=e.mtp()?&target_scratch:nullptr;
        const auto pick=[&](const float* scores){return sampling_policy::sample(scores,e.vocabulary(),sampling,history,random,nullptr,target_buffers);};
        const auto emit=[&](int token){
            if(inbox.cancelled().load()){finish="cancel";return false;}
            ++produced;history.push_back(token);
            std::printf("T %d\n",token);std::fflush(stdout);
            if(e.terminal(token)){finish="stop";return false;}
            return produced<count;
        };
        if(inbox.cancelled().load())finish="cancel";
        else{
            int token=pick(e.logits());
            while(emit(token)){
                const int width=std::min({e.verification_rows(),e.chunk(),e.context()-e.consumed(),count-produced+1});
                if(width<=1){
                    logits=e.step_many(&token,1,true,&inbox.cancelled(),true);
                    if(!logits){finish="cancel";break;}
                    live.push_back(token);report_position();token=pick(logits);continue;
                }
                std::array<int,4> window{};
                window[0]=token;
                const auto draft_begin=std::chrono::steady_clock::now();
                int proposed=0;
                if(e.gpu_drafts()){
                    for(const int next:e.draft_window(token,width-1)){
                        window[++proposed]=next;
                        if(e.terminal(next))break;
                    }
                }else for(;proposed<width-1&&!inbox.cancelled().load();){
                    const int next=e.draft(window[proposed],proposed);
                    window[++proposed]=next;
                    if(e.terminal(next))break;
                }
                if(inbox.cancelled().load()){finish="cancel";break;}
                const int start=e.consumed();
                const auto verify_begin=std::chrono::steady_clock::now();
                logits=e.step_many(window.data(),proposed+1,true,&inbox.cancelled(),true,true);
                if(!logits){finish="cancel";break;}
                draft_ms+=std::chrono::duration<double,std::milli>(verify_begin-draft_begin).count();
                verify_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-verify_begin).count();
                ++rounds;
                offered+=unsigned(proposed);
                for(int depth=0;depth<proposed;++depth)++offered_by_depth[depth];
                int keep=1;
                bool more=true;
                token=pick(e.verification_logits(0));
                while(keep<=proposed&&token==window[keep]){
                    const int before=produced;
                    more=emit(token);
                    accepted+=unsigned(produced-before);
                    accepted_by_depth[keep-1]+=unsigned(produced-before);
                    if(!more)break;
                    token=pick(e.verification_logits(keep));
                    ++keep;
                }
                e.keep_verification(start,keep);
                live.insert(live.end(),window.begin(),window.begin()+keep);
                report_position();
                if(!more)break;
            }
        }
        if(inbox.cancelled().load()){e.reset();live.clear();saved.clear();}
        report_position();
        const double decode=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-decode_start).count();
        if(e.mtp()){
            std::fprintf(stderr,"gemma_mtp rounds=%llu offered=%llu accepted=%llu draft_ms=%.3f verify_ms=%.3f depth=%llu/%llu,%llu/%llu,%llu/%llu\n",
                static_cast<unsigned long long>(rounds),static_cast<unsigned long long>(offered),static_cast<unsigned long long>(accepted),draft_ms,verify_ms,
                static_cast<unsigned long long>(accepted_by_depth[0]),static_cast<unsigned long long>(offered_by_depth[0]),
                static_cast<unsigned long long>(accepted_by_depth[1]),static_cast<unsigned long long>(offered_by_depth[1]),
                static_cast<unsigned long long>(accepted_by_depth[2]),static_cast<unsigned long long>(offered_by_depth[2]));
        }
        std::printf("INFO prefill_attention_route=%s decode_attention_route=%s\n",
            prefill_attention.c_str(),attention_usage::format(e.take_attention_usage()).c_str());
        std::printf("DONE %d %zu %.3f %.3f %s %llu %llu %zu 0 0 0 0 0.0 %zu 0\n",produced,prompt.size(),prefill,decode,finish,
            static_cast<unsigned long long>(accepted),static_cast<unsigned long long>(offered),reused,consumed-reused);
        std::fflush(stdout);
    }
    return 0;
}
}
}

int main(int argc,char** argv){
    try{
        strata::paths::Utf8Arguments arguments(argc,argv);argc=arguments.argc();argv=arguments.argv();
        if(strata::intel::print_device_report_if_requested(argc,argv))return 0;
        std::string model,draft_model,tokens,token_file,dump;unsigned device=0;int context=0,chunk=1024,mtp=0;bool server=false,vision=false;
#ifdef TINYSTRATA_INTEL_MKL
        bool mkl=true;
#else
        bool mkl=false;
#endif
        auto memory=strata::intel::WeightMemory::Host;
        for(int i=1;i<argc;++i){const std::string option=argv[i];
            if(option=="--help"){std::puts("tinystrata-intel-gemma4 --model TARGET.gguf [--serve | --tokens IDS | --tokens-file FILE] [--dump FILE] [--max-context auto|N] [--chunk N] [--kv-type int8] [--mtp 0..3 --draft-model ASSISTANT.gguf] [--vision] [--prefill-mkl | --no-prefill-mkl] [--device N] [--weight-memory host|shared|device]\nGemma INT8 KV text/vision path. MTP falls back to 0 if the matching assistant is unavailable or exceeds the memory budget.");return 0;}
            if(option=="--capabilities"){
#ifdef TINYSTRATA_INTEL_MKL
                constexpr const char* mkl="true";
#else
                constexpr const char* mkl="false";
#endif
#ifdef TINYSTRATA_INTEL_INT8_XMX
                constexpr const char* int8_xmx="true";
#else
                constexpr const char* int8_xmx="false";
#endif
#ifdef TINYSTRATA_INTEL_AOT_TARGET
                constexpr const char* aot=TINYSTRATA_INTEL_AOT_TARGET;
#else
                constexpr const char* aot="";
#endif
                std::printf("{\"backend\":\"sycl\",\"experimental\":true,\"model_families\":[],"
                    "\"experimental_models\":[\"gemma-4-26b-a4b-it\"],\"experimental_profiles\":{\"b390-gemma4\":1,\"gemma4-target-only\":1},"
                    "\"experimental_model_contracts\":{\"gemma-4-26b-a4b-it\":{\"version\":3,\"architecture\":\"gemma4\",\"kv_types\":[\"int8\"],\"mtp\":true,\"experimental_mtp_max_depth\":3,\"assistant\":true,\"images\":true,\"thinking\":\"on_off\",\"mode\":\"target_with_assistant\",\"context_max\":262144}},"
                    "\"kv_types\":[\"int8\"],\"images\":true,\"mtp\":true,\"experimental_mtp_max_depth\":3,\"assistant\":true,\"serve\":true,\"capabilities_schema\":1,\"image_protocol\":\"geni_sve1\",\"vision_contract_version\":1,\"context_auto\":true,\"chunk_policy_version\":1,\"os_headroom_control\":true,\"allocation_budget\":true,\"max_context\":262144,\"target_only\":false,"
                    "\"build\":{\"mkl\":%s,\"int8_xmx\":%s,\"aot_target\":\"%s\"},"
                    "\"weight_types\":{\"scalar\":[0,2,14],\"dp4a\":[],\"int8_xmx\":[]}}\n",mkl,int8_xmx,aot);return 0;}
            if(option=="--serve"){server=true;continue;}if(option=="--vision"){vision=true;continue;}if(option=="--prefill-mkl"){mkl=true;continue;}if(option=="--no-prefill-mkl"){mkl=false;continue;}
            if(i+1>=argc)throw std::runtime_error("Missing value for "+option);const std::string value=argv[++i];
            if(option=="--model")model=value;else if(option=="--draft-model")draft_model=value;else if(option=="--tokens")tokens=value;else if(option=="--tokens-file")token_file=value;else if(option=="--dump")dump=value;
            else if(option=="--device")device=unsigned(strata::intel::integer(value,1024));
            else if(option=="--max-context")context=strata::intel::context_policy::parse(value,strata::intel::context_policy::full_limit);else if(option=="--chunk")chunk=strata::intel::integer(value,strata::intel::context_policy::gemm_max_tokens);
            else if(option=="--kv-type"){if(value!="int8"&&value!="auto")throw std::runtime_error("Gemma SYCL requires INT8 KV");}
            else if(option=="--mtp")mtp=strata::intel::integer(value,3);
            else if(option=="--weight-memory"){if(value=="host")memory=strata::intel::WeightMemory::Host;else if(value=="shared")memory=strata::intel::WeightMemory::Shared;else if(value=="device")memory=strata::intel::WeightMemory::Device;else throw std::runtime_error("Invalid weight memory kind");}
            else throw std::runtime_error("Unknown Gemma option "+option);
        }
        if(model.empty())throw std::runtime_error("--model is required");if(server&&(!tokens.empty()||!token_file.empty()||!dump.empty()))throw std::runtime_error("CLI token options cannot accompany --serve");
        strata::intel::GemmaEngine engine(model,device,context,chunk,memory,mkl,vision,mtp,draft_model);
        if(server)return strata::intel::serve(engine);
        if(!token_file.empty()){std::ifstream f(strata::paths::native_path(token_file));if(!f)throw std::runtime_error("Cannot read token file");std::ostringstream s;s<<f.rdbuf();tokens=s.str();}
        const auto ids=strata::intel::parse_tokens(tokens);strata::intel::ExecutionRequest active;
        for(size_t first=0;first<ids.size();){const int n=int(std::min(size_t(engine.chunk()),ids.size()-first));engine.step_many(ids.data()+first,n,first+n==ids.size());first+=n;}
        if(!dump.empty()){std::ofstream f(strata::paths::native_path(dump),std::ios::binary);f.write(reinterpret_cast<const char*>(engine.logits()),size_t(engine.vocabulary())*sizeof(float));if(!f)throw std::runtime_error("Cannot write logits dump");}
        const float* logits=engine.logits();const int best=int(std::max_element(logits,logits+engine.vocabulary())-logits);std::printf("LOGITS tokens=%zu vocabulary=%d argmax=%d value=%.9g\n",ids.size(),engine.vocabulary(),best,logits[best]);return 0;
    }catch(const std::exception& error){std::fprintf(stderr,"Intel Gemma4: %s\n",error.what());return 1;}
}
