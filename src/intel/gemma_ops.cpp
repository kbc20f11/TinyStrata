// Gemma formulas follow src/gemma4/{gemma4.cpp,kernels.cu} (MIT; NOTICE).
#include "strata/intel/gemma_ops.hpp"
#include "strata/intel/attention_usage.hpp"
#include "strata/intel/gemma_vision.hpp"
#include "strata/intel/quant.hpp"
#ifdef TINYSTRATA_INTEL_MKL
#include <oneapi/mkl/blas.hpp>
#endif
#include <algorithm>
#include <cmath>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strata::intel {
namespace {
void ordered(const sycl::queue& q) {
    if(!q.has_property<sycl::property::queue::in_order>())throw std::invalid_argument("Gemma operations require an in-order queue");
}
void cache_shape(GemmaKv c) {
    if(!c.key||!c.value||!c.key_scale||!c.value_scale||c.capacity<1||c.heads<1||c.dim<32||c.dim>1024||c.dim%32||c.window<0)
        throw std::invalid_argument("Invalid Gemma INT8 cache");
}
float gelu(float x) { return .5f*x*(1.f+sycl::tanh(.79788456080286535588f*x*(1.f+.044715f*x*x))); }
float sum_eight_products(sycl::sub_group subgroup,const float (&acc)[8]) {
    float sum=acc[0];
#pragma unroll
    for(int k=1;k<8;++k)sum+=acc[k];
    return sycl::reduce_over_group(subgroup,sum,sycl::plus<float>());
}
template<int Tokens>
void q4_gate_up_row(sycl::sub_group subgroup,const uint8_t* weight,const float* const (&input)[Tokens],
    float* const (&output)[Tokens],int width) {
    const size_t lane=subgroup.get_local_linear_id();
    float acc[Tokens][8]={};
    for(size_t base=lane*8;base<size_t(width);base+=128){
#pragma unroll
        for(size_t k=0;k<8;++k){
            const float value=quant::value<2>(weight,base+k);
#pragma unroll
            for(int token=0;token<Tokens;++token)
                acc[token][k]=sycl::fma(value,input[token][base+k],acc[token][k]);
        }
    }
#pragma unroll
    for(int token=0;token<Tokens;++token){
        const float sum=sum_eight_products(subgroup,acc[token]);
        if(lane==0)*output[token]=sum;
    }
}
template<int Tokens>
sycl::event q6_vocab_packed(sycl::queue& q,const uint8_t* weights,const float* input,float* output,int vocabulary) {
    constexpr size_t width=2816,vocab_per_group=4,group=16*vocab_per_group;
    constexpr size_t stride=(width/256)*sizeof(block_q6_K), words=vocab_per_group*stride/sizeof(uint32_t);
    static_assert(sizeof(block_q6_K)==210 && vocab_per_group*stride%sizeof(uint32_t)==0);
    return q.submit([&](sycl::handler& h){
        sycl::local_accessor<uint32_t,1> packed(sycl::range<1>(words),h);
        h.parallel_for(sycl::nd_range<1>(size_t(vocabulary)/vocab_per_group*group,group),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t tile=it.get_group_linear_id();
            const auto* global_words=reinterpret_cast<const uint32_t*>(weights)+tile*words;
            // The group starts on a word boundary even though odd rows start
            // two bytes into a word. Stage the original bytes in one stream.
            for(size_t i=it.get_local_linear_id();i<words;i+=group)packed[i]=global_words[i];
            it.barrier(sycl::access::fence_space::local_space);
            const auto subgroup=it.get_sub_group();
            const size_t local_row=subgroup.get_group_linear_id(),lane=subgroup.get_local_linear_id();
            const auto* local_bytes=reinterpret_cast<const uint8_t*>(packed.get_multi_ptr<sycl::access::decorated::no>().get());
            const auto* row=local_bytes+local_row*stride;
            float acc[Tokens][8]={};
            for(size_t base=lane*8;base<width;base+=128){
#pragma unroll
                for(size_t k=0;k<8;++k){
                    const float w=quant::value<14>(row,base+k);
#pragma unroll
                    for(int t=0;t<Tokens;++t)
                        acc[t][k]=sycl::fma(w,input[size_t(t)*width+base+k],acc[t][k]);
                }
            }
            const size_t vocab_row=tile*vocab_per_group+local_row;
#pragma unroll
            for(int t=0;t<Tokens;++t){
                const float sum=sum_eight_products(subgroup,acc[t]);
                if(lane==0)output[size_t(t)*vocabulary+vocab_row]=sum;
            }
        });
    });
}
// One subgroup owns a token/KV-head/cell and shares its exact dequantized key
// across the corresponding query heads. Each query keeps the original
// lane-strided FP32 FMA chain and the same SG16 reduction. No score layout,
// softmax, masking, value reduction, cache representation or weights change.
template<int GroupHeads,bool Ring,bool MultipleRows=false>
sycl::event gemma_decode_grouped_qk(sycl::queue& q,const float* queries,GemmaKv c,
    float* scores,int tokens,int first,int span,float scale){
    static_assert(GroupHeads==2||GroupHeads==4||GroupHeads==8);
    const size_t entries=(MultipleRows?size_t(tokens):1)*c.heads*span;
    return q.parallel_for(sycl::nd_range<1>(((entries+7)/8)*128,128),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const auto sg=it.get_sub_group();
        const size_t entry=it.get_group_linear_id()*8+sg.get_group_linear_id();
        if(entry>=entries)return; // Uniform within this subgroup.
        const size_t cell=entry%size_t(span),kv=MultipleRows?(entry/size_t(span))%size_t(c.heads):entry/size_t(span);
        const size_t token=MultipleRows?entry/size_t(span)/size_t(c.heads):0,lane=sg.get_local_linear_id();
        size_t physical=size_t(first)+cell;
        if constexpr(Ring)physical%=size_t(c.capacity);
        const size_t source=(kv*size_t(c.capacity)+physical)*size_t(c.dim);
        float sum[GroupHeads]={};
        for(size_t col=lane;col<size_t(c.dim);col+=16){
            const float key=float(c.key[source+col])*float(c.key_scale[(source+col)/32]);
#pragma unroll
            for(int h=0;h<GroupHeads;++h){
                const size_t head=kv*GroupHeads+size_t(h);
                sum[h]=sycl::fma(queries[(token*size_t(c.heads)*GroupHeads+head)*size_t(c.dim)+col],key,sum[h]);
            }
        }
#pragma unroll
        for(int h=0;h<GroupHeads;++h){
            const float dot=sycl::reduce_over_group(sg,sum[h],sycl::plus<float>());
            if(lane==0)scores[(token*size_t(c.heads)*GroupHeads+kv*GroupHeads+size_t(h))*size_t(span)+cell]=dot*scale;
        }
    });
}
// Full-context Gemma coverage uses 16 query heads, two KV heads and D512.
// Share one dequantized key across two adjacent verification rows. Reuse each
// block's scale for its two lane positions, retaining their original FP32 FMA
// order and SG16 reduction independently for every row and query head.
sycl::event gemma_verify_full_qk_pairs(sycl::queue& q,const float* queries,GemmaKv c,
    float* scores,int tokens,int span,float scale){
    constexpr size_t width=512,heads=16,kv_heads=2,group_heads=8,lanes=16,block=32;
    const size_t entries=size_t((tokens+1)/2)*kv_heads*span;
    return q.parallel_for(sycl::nd_range<1>(((entries+7)/8)*128,128),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const auto sg=it.get_sub_group();
        const size_t entry=it.get_group_linear_id()*8+sg.get_group_linear_id();
        if(entry>=entries)return;
        const size_t cell=entry%size_t(span),kv=entry/size_t(span)%kv_heads;
        const size_t token=2*(entry/size_t(span)/kv_heads),lane=sg.get_local_linear_id();
        const bool pair=token+1<size_t(tokens);
        const size_t key=(kv*size_t(c.capacity)+cell)*width;
        const size_t query=(token*heads+kv*group_heads)*width;
        float first[group_heads]={},second[group_heads]={};
        for(size_t base=0;base<width;base+=block){
            const float factor=float(c.key_scale[(key+base)/block]);
#pragma unroll
            for(size_t half=0;half<block;half+=lanes){
                const size_t col=base+half+lane;
                const float value=float(c.key[key+col])*factor;
#pragma unroll
                for(size_t head=0;head<group_heads;++head){
                    const size_t offset=query+head*width+col;
                    first[head]=sycl::fma(queries[offset],value,first[head]);
                    if(pair)second[head]=sycl::fma(queries[offset+heads*width],value,second[head]);
                }
            }
        }
#pragma unroll
        for(size_t head=0;head<group_heads;++head){
            const size_t output=(token*heads+kv*group_heads+head)*size_t(span)+cell;
            const float a=sycl::reduce_over_group(sg,first[head],sycl::plus<float>());
            if(lane==0)scores[output]=a*scale;
            if(pair){
                const float b=sycl::reduce_over_group(sg,second[head],sycl::plus<float>());
                if(lane==0)scores[output+heads*size_t(span)]=b*scale;
            }
        }
    });
}
// A work item holds two independent head accumulators per query row and
// reuses their value load. Row truncation and the split join are unchanged.
template<int Rows>
sycl::event gemma_decode_grouped_split_pv(sycl::queue& q, const float* scores, GemmaKv c, float* partial,
    int heads, int tokens, int base, int span, int splits, bool align_rows) {
    constexpr int group_heads = 2, split_cells = 256;
    const size_t head_stride = size_t(splits)*c.dim, row_stride = size_t(heads)*head_stride;
    return q.parallel_for(sycl::range<1>(row_stride/group_heads), [=](sycl::id<1> id) {
        const size_t head = id[0]/head_stride*group_heads, kv = head/(heads/c.heads);
        const size_t split = id[0]/c.dim%splits, col = id[0]%c.dim;
        const int begin = int(split)*split_cells, end = sycl::min(span, begin+split_cells);
        float sum[Rows][group_heads] = {};
        const size_t value_offset = kv*c.capacity*c.dim+col;
        for (int cell = begin; cell < end; ++cell) {
            const size_t at = value_offset+size_t(cell)*c.dim;
            const float value = float(c.value[at])*float(c.value_scale[at/32]);
#pragma unroll
            for (int row = 0; row < Rows; ++row) {
                if (row < tokens && (!align_rows || cell <= base+row)) {
                    const size_t score = (size_t(row)*heads+head)*span+cell;
#pragma unroll
                    for (int h = 0; h < group_heads; ++h)
                        sum[row][h] = sycl::fma(scores[score+size_t(h)*span], value, sum[row][h]);
                }
            }
        }
        const size_t first = head*head_stride+split*c.dim+col;
#pragma unroll
        for (int row = 0; row < Rows; ++row) if (row < tokens) {
#pragma unroll
            for (int h = 0; h < group_heads; ++h)
                partial[size_t(row)*row_stride+first+size_t(h)*head_stride] = sum[row][h];
        }
    });
}
}
sycl::event gemma_head_norm_rope(sycl::queue& q,const float* x,const float* w,float* y,
    int heads,int dim,int rotation,int position,int tokens,float epsilon,float base,const float* freq) {
    ordered(q);
    if(!x||!y||heads<1||dim<1||dim>1024||rotation<0||rotation>dim||rotation%2||position<0||tokens<1||!(epsilon>0)||!(base>0))
        throw std::invalid_argument("Invalid Gemma head normalization/rotation");
    const float theta_scale=std::pow(base,-2.f/float(std::max(rotation,1)));
    return q.submit([&](sycl::handler& h){
        sycl::local_accessor<float,1> normalized(size_t(dim),h);
        h.parallel_for(sycl::nd_range<1>(size_t(tokens)*heads*256,256),[=](sycl::nd_item<1> it){
            const size_t row=it.get_group_linear_id(),lane=it.get_local_linear_id();
            float squares=0;
            for(size_t col=lane;col<size_t(dim);col+=256){const float v=x[row*dim+col];squares+=v*v;}
            const float scale=sycl::rsqrt(sycl::reduce_over_group(it.get_group(),squares,sycl::plus<float>())/float(dim)+epsilon);
            for(size_t col=lane;col<size_t(dim);col+=256)normalized[col]=x[row*dim+col]*scale*(w?w[col]:1.f);
            sycl::group_barrier(it.get_group());
            for(size_t col=lane;col<size_t(dim);col+=256){
                float result=normalized[col];const int half=rotation/2;
                if(col<size_t(rotation)){
                    const size_t j=col<size_t(half)?col:col-half;
                    const float angle=float(position+int(row/heads))*sycl::pow(theta_scale,float(j))/(freq?freq[j]:1.f);
                    const float a=normalized[j],b=normalized[j+half],s=sycl::sin(angle),c=sycl::cos(angle);
                    result=col<size_t(half)?a*c-b*s:a*s+b*c;
                }
                y[row*dim+col]=result;
            }
        });
    });
}
sycl::event gemma_q6_vocab_packed(sycl::queue& q,const uint8_t* weights,const float* input,
    float* output,int vocabulary,int tokens) {
    ordered(q);
    if(!weights||!input||!output||reinterpret_cast<uintptr_t>(weights)%alignof(uint32_t)||
        vocabulary<4||vocabulary%4||tokens<1||tokens>4)
        throw std::invalid_argument("Invalid staged Gemma Q6_K vocabulary shape");
    switch(tokens){
        case 1:return q6_vocab_packed<1>(q,weights,input,output,vocabulary);
        case 2:return q6_vocab_packed<2>(q,weights,input,output,vocabulary);
        case 3:return q6_vocab_packed<3>(q,weights,input,output,vocabulary);
        default:return q6_vocab_packed<4>(q,weights,input,output,vocabulary);
    }
}
sycl::event gemma_store_q8(sycl::queue& q,const float* key,const float* value,GemmaKv c,int position,int tokens,int32_t* error) {
    ordered(q);cache_shape(c);
    if(!key||!value||!error||position<0||tokens<1||tokens>c.capacity||(!c.window&&position+tokens>c.capacity))
        throw std::invalid_argument("Invalid Gemma cache store extent");
    const size_t blocks=size_t(tokens)*c.heads*(c.dim/32);
    return q.parallel_for(sycl::range<1>(blocks),[=](sycl::id<1> id){
        const size_t block=id[0],col=(block%(c.dim/32))*32,head=(block/(c.dim/32))%c.heads,token=block/(c.dim/32)/c.heads;
        const size_t input=(token*c.heads+head)*c.dim+col;
        const size_t output=(head*c.capacity+(position+int(token))%c.capacity)*c.dim+col;
        for(int which=0;which<2;++which){
            const float* x=(which?value:key)+input;float maximum=0;bool finite=true;
            for(int j=0;j<32;++j){finite=finite&&sycl::isfinite(x[j]);maximum=sycl::fmax(maximum,sycl::fabs(x[j]));}
            const float d=maximum/127.f;const sycl::half stored=sycl::half(d);
            if(!finite||!sycl::isfinite(float(stored))){
                sycl::atomic_ref<int32_t,sycl::memory_order::relaxed,sycl::memory_scope::device> flag(*error);flag.fetch_or(finite?2:1);
            }
            auto* codes=which?c.value:c.key;auto* scales=which?c.value_scale:c.key_scale;
            scales[output/32]=finite&&sycl::isfinite(float(stored))?stored:sycl::half(0);
            // Match Gemma's CUDA quantizer: codes use unrounded FP32 d,
            // while persistent scales are rounded to FP16.
            const float inverse=d>0?1.f/d:0.f;
            for(int j=0;j<32;++j)codes[output+j]=finite?int8_t(sycl::clamp(sycl::rint(x[j]*inverse),-127.f,127.f)):0;
        }
    });
}
sycl::event gemma_geglu(sycl::queue& q,const float* gate,const float* up,float* output,size_t count) {
    ordered(q);if(!count)throw std::invalid_argument("Empty Gemma GELU");
    return q.parallel_for(sycl::range<1>(count),[=](sycl::id<1> i){output[i]=gelu(gate[i])*up[i];});
}
sycl::event gemma_geglu_packed(sycl::queue& q,const float* gu,float* output,int width,int rows) {
    ordered(q);if(width<1||rows<1)throw std::invalid_argument("Invalid packed Gemma GELU");
    return q.parallel_for(sycl::range<1>(size_t(width)*rows),[=](sycl::id<1> i){
        const size_t row=i[0]/width,col=i[0]%width;output[i]=gelu(gu[row*2*width+col])*gu[row*2*width+width+col];
    });
}
sycl::event gemma_q4_expert_gate_up_slm(sycl::queue& q,const uint8_t* weights,const int32_t* ids,
    const float* input,float* output,int rows,int tokens,int picks) {
    ordered(q);
    constexpr size_t width=2816,rows_per_group=4,group=16*rows_per_group;
    constexpr size_t stride=(width/32)*sizeof(block_q4_0),words=rows_per_group*stride/sizeof(uint32_t);
    static_assert(sizeof(block_q4_0)==18&&stride%sizeof(uint32_t)==0);
    if(!weights||!ids||!input||!output||reinterpret_cast<uintptr_t>(weights)%alignof(uint32_t)||
        rows<4||rows%4||tokens<1||tokens>4||picks<1||picks>8)
        throw std::invalid_argument("Invalid staged Gemma Q4_0 Expert gate/up shape");
    const size_t row_groups=size_t(rows)/rows_per_group;
    return q.submit([&](sycl::handler& h){
        sycl::local_accessor<uint32_t,1> packed(sycl::range<1>(words),h);
        h.parallel_for(sycl::nd_range<1>(size_t(tokens)*picks*row_groups*group,group),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t tile=it.get_group_linear_id();
            const size_t slot=tile/row_groups,first_row=(tile%row_groups)*rows_per_group;
            const size_t first_weight=(size_t(ids[slot])*rows+first_row)*stride;
            const auto* source=reinterpret_cast<const uint32_t*>(weights+first_weight);
            for(size_t i=it.get_local_linear_id();i<words;i+=group)packed[i]=source[i];
            it.barrier(sycl::access::fence_space::local_space);
            const auto subgroup=it.get_sub_group();
            const size_t local_row=subgroup.get_group_linear_id();
            const auto* local_bytes=reinterpret_cast<const uint8_t*>(packed.get_multi_ptr<sycl::access::decorated::no>().get());
            const float* inputs[]={input+(slot/picks)*width};
            float* outputs[]={output+slot*rows+first_row+local_row};
            q4_gate_up_row(subgroup,local_bytes+local_row*stride,inputs,outputs,width);
        });
    });
}
sycl::event gemma_route(sycl::queue& q,const float* logits,const float* escale,int32_t* ids,float* weights,
    int experts,int picks,int tokens,int width) {
    ordered(q);if(experts<1||experts>512||picks<1||picks>16||picks>experts||tokens<1||width<1)throw std::invalid_argument("Invalid Gemma routing geometry");
    const float scale=1.f/std::sqrt(float(width));
    return q.parallel_for(sycl::nd_range<1>(size_t(tokens)*128,128),[=](sycl::nd_item<1> it){
        const size_t token=it.get_group_linear_id(),lane=it.get_local_linear_id();const float* row=logits+token*experts;
        float mx=-INFINITY;for(int e=int(lane);e<experts;e+=128)mx=sycl::fmax(mx,row[e]*scale);
        const float maximum=sycl::reduce_over_group(it.get_group(),mx,sycl::maximum<float>());
        float subtotal=0;for(int e=int(lane);e<experts;e+=128)subtotal+=sycl::exp(row[e]*scale-maximum);
        const float total=sycl::reduce_over_group(it.get_group(),subtotal,sycl::plus<float>());
        int selected[16];
        for(int pick=0;pick<picks;++pick){
            float best=-INFINITY;int best_id=experts;
            for(int e=int(lane);e<experts;e+=128){
                bool used=false;for(int k=0;k<pick;++k)used=used||selected[k]==e;
                if(!used&&(row[e]>best||(row[e]==best&&e<best_id))){best=row[e];best_id=e;}
            }
            const float picked_max=sycl::reduce_over_group(it.get_group(),best,sycl::maximum<float>());
            selected[pick]=sycl::reduce_over_group(it.get_group(),best==picked_max?best_id:experts,sycl::minimum<int>());
        }
        if(lane==0){
            float sum=0;for(int k=0;k<picks;++k){const float v=sycl::exp(row[selected[k]]*scale-maximum)/total;weights[token*picks+k]=v;sum+=v;}
            for(int k=0;k<picks;++k){ids[token*picks+k]=selected[k];weights[token*picks+k]=weights[token*picks+k]/sycl::fmax(sum,6.103515625e-5f)*(escale?escale[selected[k]]:1.f);}
        }
    });
}

struct GemmaAttention::Impl {
    sycl::queue& q;int context,tokens,heads,dim,verification_rows;size_t cache_elements;bool mkl,split_pv,grouped_split_pv,paired_full_qk;
    float *scores=nullptr,*keys=nullptr,*values=nullptr,*temporary=nullptr,*partials=nullptr;
    unsigned active_attention=0;
    std::vector<void*> allocations;
    template<class T>T* allocate(size_t count){
        auto* p=sycl::malloc_device<T>(count,q);
        if(!p)throw std::bad_alloc();
        try{allocations.push_back(p);}catch(...){sycl::free(p,q);throw;}
        return p;
    }
    Impl(sycl::queue& queue,int c,int t,int h,int d,size_t elements,bool use_mkl,bool split,int rows,bool grouped,bool paired):
        q(queue),context(c),tokens(t),heads(h),dim(d),verification_rows(rows),cache_elements(elements),mkl(use_mkl),split_pv(split),grouped_split_pv(grouped),paired_full_qk(paired){
        ordered(q);if(c<1||t<1||t>1024||h<1||d<1||elements<1||rows<1||rows>4)throw std::invalid_argument("Invalid Gemma attention scratch");
#ifndef TINYSTRATA_INTEL_MKL
        if(mkl)throw std::runtime_error("Gemma prefill oneMKL requires TINYSTRATA_INTEL_MKL");
#endif
        try{
            scores=allocate<float>(size_t(c)*std::max(t,8*h));
            if(mkl){keys=allocate<float>(elements);values=allocate<float>(elements);temporary=allocate<float>(size_t(t)*d);}
            if(split_pv)partials=allocate<float>(size_t(h)*((c+255)/256)*d*rows);
        }catch(...){for(auto* p:allocations)sycl::free(p,q);throw;}
    }
    ~Impl(){try{q.wait_and_throw();}catch(...){}for(auto* p:allocations)try{sycl::free(p,q);}catch(...){} }
    sycl::event normalize(float* score,int rows,int stride,int position,int first,int window,int whole_end=-1){
        return q.parallel_for(sycl::nd_range<1>(size_t(rows)*128,128),[=](sycl::nd_item<1> it){
            const size_t row=it.get_group_linear_id(),lane=it.get_local_linear_id();const int own=position+int(row),end=whole_end<0?own:whole_end,low=window?sycl::max(0,own-window+1):0;
            float maximum=-INFINITY;for(int col=int(lane);col<stride;col+=128)if(first+col>=low&&first+col<=end)maximum=sycl::fmax(maximum,score[row*stride+col]);
            maximum=sycl::reduce_over_group(it.get_group(),maximum,sycl::maximum<float>());
            float total=0;for(int col=int(lane);col<stride;col+=128)if(first+col>=low&&first+col<=end)total+=sycl::exp(score[row*stride+col]-maximum);
            total=sycl::reduce_over_group(it.get_group(),total,sycl::plus<float>());
            for(int col=int(lane);col<stride;col+=128)score[row*stride+col]=first+col>=low&&first+col<=end?sycl::exp(score[row*stride+col]-maximum)/total:0.f;
        });
    }
};
GemmaAttention::GemmaAttention(sycl::queue& q,int c,int t,int h,int d,size_t e,bool m,bool split,int rows,bool grouped,bool paired):
    impl_(std::make_unique<Impl>(q,c,t,h,d,e,m,split,rows,grouped,paired)){}
GemmaAttention::~GemmaAttention()=default;
unsigned GemmaAttention::take_attention_usage(){return std::exchange(impl_->active_attention,0);}
sycl::event GemmaAttention::run(const float* query,GemmaKv c,float* output,int heads,int position,int tokens,float scale,bool whole_image,bool decode_gqa,bool align_verify_rows){
    auto& p=*impl_;auto& q=p.q;cache_shape(c);
    if(heads<1||heads>p.heads||heads%c.heads||c.dim>p.dim||tokens<1||
       (tokens>p.tokens&&(!whole_image||tokens>gemma_vision::max_image_rows))||position<0||position+tokens>p.context||!std::isfinite(scale)||!(scale>0))
        throw std::invalid_argument("Invalid Gemma attention extent");
    const int first=c.window?std::max(0,position-c.window+1):0,span=position+tokens-first;
    if(span>c.capacity)throw std::invalid_argument("Gemma ring no longer holds this causal chunk");
    const bool align_rows=align_verify_rows&&tokens>1&&!whole_image;
    // At the split-PV/GQA threshold, individual rows use different kernels.
    if (align_rows && position+1-first < 1024 && span >= 1024) {
        sycl::event last;
        const size_t stride=size_t(heads)*c.dim;
        for (int row=0;row<tokens;++row) {
            last=run(query+size_t(row)*stride,c,output+size_t(row)*stride,
                heads,position+row,1,scale,false,decode_gqa);
        }
        return last;
    }
    float* scores=p.scores;
    const bool sees_all=whole_image&&c.window>0;
    const int image_end=sees_all?position+tokens-1:-1;
#ifdef TINYSTRATA_INTEL_MKL
    if(p.mkl&&tokens>=16){
        p.active_attention|=attention_usage::int8_expanded_mkl;
        const size_t count=size_t(c.heads)*span*c.dim;if(count>p.cache_elements)throw std::runtime_error("Gemma KV expansion exceeds its bound");
        float *keys=p.keys,*values=p.values,*temporary=p.temporary;
        q.parallel_for(sycl::range<1>(count),[=](sycl::id<1> id){
            const size_t col=id[0]%c.dim,cell=(id[0]/c.dim)%span,head=id[0]/c.dim/span;
            const size_t source=(head*c.capacity+(first+cell)%c.capacity)*c.dim+col;
            keys[id]=float(c.key[source])*float(c.key_scale[source/32]);values[id]=float(c.value[source])*float(c.value_scale[source/32]);
        });
        sycl::event last;
        for(int begin=0;begin<tokens;begin+=p.tokens)for(int head=0;head<heads;++head){
            const int n=std::min(p.tokens,tokens-begin);
            const int kv=head/(heads/c.heads);
            oneapi::mkl::blas::row_major::gemm(q,oneapi::mkl::transpose::nontrans,oneapi::mkl::transpose::trans,
                n,span,c.dim,scale,query+(size_t(begin)*heads+head)*c.dim,heads*c.dim,keys+size_t(kv)*span*c.dim,c.dim,0.f,scores,span);
            p.normalize(scores,n,span,position+begin,first,c.window,image_end);
            auto pv=oneapi::mkl::blas::row_major::gemm(q,oneapi::mkl::transpose::nontrans,oneapi::mkl::transpose::nontrans,
                n,c.dim,span,1.f,scores,span,values+size_t(kv)*span*c.dim,c.dim,0.f,temporary,c.dim);
            last=q.submit([&](sycl::handler& h){h.depends_on(pv);h.parallel_for(sycl::range<1>(size_t(n)*c.dim),[=](sycl::id<1> i){output[((size_t(begin)+i[0]/c.dim)*heads+head)*c.dim+i[0]%c.dim]=temporary[i];});});
        }
        return last;
    }
#endif
    sycl::event last;
    for(int begin=0;begin<tokens;begin+=8){
        const int n=std::min(8,tokens-begin),base=position+begin;
        const float* queries=query+size_t(begin)*heads*c.dim;float* out=output+size_t(begin)*heads*c.dim;
        const size_t entries=size_t(n)*heads*span;
        const int grouped_heads=heads/c.heads;
        const bool grouped_verify=decode_gqa&&p.verification_rows>=2&&tokens>=2&&tokens<=p.verification_rows&&!whole_image;
        if(p.paired_full_qk&&grouped_verify&&align_rows&&!c.window&&span>=1024&&heads==16&&c.heads==2&&c.dim==512){
            p.active_attention|=attention_usage::int8_full_qk_pairs;
            gemma_verify_full_qk_pairs(q,queries,c,scores,n,span,scale);
        }else if(decode_gqa&&(tokens==1||grouped_verify)&&span>=1024&&(grouped_heads==2||grouped_heads==4||grouped_heads==8)){
            // Non-ring caches have first==0 and span<=capacity (validated
            // above), so their logical cell is already its physical offset.
            const auto launch=[&]<int GroupHeads,bool MultipleRows>(){
                if(c.window)return gemma_decode_grouped_qk<GroupHeads,true,MultipleRows>(q,queries,c,scores,n,first,span,scale);
                return gemma_decode_grouped_qk<GroupHeads,false,MultipleRows>(q,queries,c,scores,n,first,span,scale);
            };
            const auto dispatch=[&]<bool MultipleRows>(){
                if(grouped_heads==2)launch.template operator()<2,MultipleRows>();
                else if(grouped_heads==4)launch.template operator()<4,MultipleRows>();
                else launch.template operator()<8,MultipleRows>();
            };
            if(grouped_verify)dispatch.template operator()<true>();
            else dispatch.template operator()<false>();
        }else{
        q.parallel_for(sycl::nd_range<1>(((entries+7)/8)*128,128),[=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg=it.get_sub_group();const size_t entry=it.get_group_linear_id()*8+sg.get_group_linear_id();if(entry>=entries)return;
            const size_t cell=entry%span,head=(entry/span)%heads,token=entry/span/heads,lane=sg.get_local_linear_id(),kv=head/(heads/c.heads);
            const size_t source=(kv*c.capacity+(first+cell)%c.capacity)*c.dim;float sum=0;
            for(size_t col=lane;col<size_t(c.dim);col+=16)sum=sycl::fma(queries[(token*heads+head)*c.dim+col],float(c.key[source+col])*float(c.key_scale[(source+col)/32]),sum);
            sum=sycl::reduce_over_group(sg,sum,sycl::plus<float>());if(lane==0)scores[entry]=sum*scale;
        });
        }
        q.parallel_for(sycl::nd_range<1>(size_t(n)*heads*128,128),[=](sycl::nd_item<1> it){
            const size_t row=it.get_group_linear_id(),token=row/heads,lane=it.get_local_linear_id();const int own=base+int(token),end=sees_all?image_end:own,low=c.window?sycl::max(0,own-c.window+1):0;
            const int from=align_rows?low-first:0,until=align_rows?end+1-first:span;
            float maximum=-INFINITY;for(int col=from+int(lane);col<until;col+=128)if(first+col>=low&&first+col<=end)maximum=sycl::fmax(maximum,scores[row*span+col]);
            maximum=sycl::reduce_over_group(it.get_group(),maximum,sycl::maximum<float>());
            float sum=0;for(int col=from+int(lane);col<until;col+=128)if(first+col>=low&&first+col<=end)sum+=sycl::exp(scores[row*span+col]-maximum);
            sum=sycl::reduce_over_group(it.get_group(),sum,sycl::plus<float>());
            for(int col=from+int(lane);col<until;col+=128)scores[row*span+col]=first+col>=low&&first+col<=end?sycl::exp(scores[row*span+col]-maximum)/sum:0.f;
        });
        const bool verify=decode_gqa&&tokens>1&&tokens<=p.verification_rows&&!whole_image;
        if(p.split_pv&&(tokens==1||verify)&&span>=1024){
            p.active_attention|=attention_usage::int8_split_pv;
            // Preserve QK, exact causal/window masking, and normalized
            // probabilities. Only partition the FP32 PV reduction; no key,
            // selected expert, or KV quantization is changed.
            const int splits=(span+255)/256;float* partial=p.partials;
            const size_t row_size=size_t(heads)*splits*c.dim;
            const auto split_product=[&]<bool Ring,int Rows>(){
                return q.parallel_for(sycl::range<1>(row_size),[=](sycl::id<1> id){
                    const size_t col=id[0]%c.dim,split=(id[0]/c.dim)%splits,head=id[0]/c.dim/splits,kv=head/(heads/c.heads);
                    const int begin_cell=int(split*256);
                    const int end_cell=sycl::min(span,begin_cell+256+(align_rows&&Ring?n-1:0));
                    int lower[Rows],upper[Rows];
                    float sum[Rows]={};
#pragma unroll
                    for(int row=0;row<Rows;++row){
                        const int own=base+row;
                        const int start=align_rows&&Ring?sycl::max(0,own-c.window+1)-first:0;
                        lower[row]=begin_cell+start;
                        upper[row]=align_rows?sycl::min(own+1-first,lower[row]+256):end_cell;
                    }
                    for(int cell=begin_cell;cell<end_cell;++cell){
                        const int logical=first+cell;
                        const size_t physical=Ring?size_t(logical%c.capacity):size_t(logical);
                        const size_t src=(kv*c.capacity+physical)*c.dim+col;
                        const float value=float(c.value[src])*float(c.value_scale[src/32]);
#pragma unroll
                        for(int row=0;row<Rows;++row)if(row<n&&cell>=lower[row]&&cell<upper[row])
                            sum[row]=sycl::fma(scores[(size_t(row)*heads+head)*span+cell],value,sum[row]);
                    }
#pragma unroll
                    for(int row=0;row<Rows;++row)if(row<n)partial[size_t(row)*row_size+id[0]]=sum[row];
                });
            };
            if(p.grouped_split_pv&&!c.window&&!whole_image&&grouped_heads%2==0){
                if(verify)gemma_decode_grouped_split_pv<4>(q,scores,c,partial,heads,n,base,span,splits,align_rows);
                else gemma_decode_grouped_split_pv<1>(q,scores,c,partial,heads,n,base,span,splits,align_rows);
            }else if(verify){
                if(c.window)split_product.template operator()<true,4>();
                else split_product.template operator()<false,4>();
            }else if(c.window)split_product.template operator()<true,1>();
            else split_product.template operator()<false,1>();
            last=q.parallel_for(sycl::range<1>(size_t(n)*heads*c.dim),[=](sycl::id<1> id){
                const size_t col=id[0]%c.dim,head=(id[0]/c.dim)%heads,row=id[0]/c.dim/heads;float sum=0;
                const int own=base+int(row);
                const int low=c.window?sycl::max(0,own-c.window+1):0;
                const int row_splits=align_rows?(own+1-low+255)/256:splits;
                for(int split=0;split<row_splits;++split)sum+=partial[row*row_size+(head*splits+split)*c.dim+col];
                out[id]=sum;
            });
            continue;
        }
        p.active_attention|=attention_usage::int8_split;
        last=q.parallel_for(sycl::range<1>(size_t(n)*heads*c.dim),[=](sycl::id<1> id){
            const size_t col=id[0]%c.dim,head=(id[0]/c.dim)%heads,token=id[0]/c.dim/heads,kv=head/(heads/c.heads);float sum=0;
            const int own=base+int(token);
            const int from=align_rows&&c.window?sycl::max(0,own-c.window+1)-first:0,until=align_rows?own+1-first:span;
            for(int cell=from;cell<until;++cell){const size_t src=(kv*c.capacity+(first+cell)%c.capacity)*c.dim+col;sum=sycl::fma(scores[(token*heads+head)*span+cell],float(c.value[src])*float(c.value_scale[src/32]),sum);}
            out[id]=sum;
        });
    }
    return last;
}
}
