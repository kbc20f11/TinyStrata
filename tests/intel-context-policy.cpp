#include "strata/intel/context_policy.hpp"
#include <cstdio>
#include <functional>
#include <string>
using namespace strata::intel;
namespace cp=strata::intel::context_policy;
static int checks=0;
static void check(bool value){++checks;if(!value)throw std::runtime_error("context policy check "+std::to_string(checks));}
template<class F>static void rejected(F f){bool no=false;try{f();}catch(const std::exception&){no=true;}check(no);}
int main(){try{
    check(cp::parse("auto",262144)==0);check(cp::parse("32768",262144)==32768);
    check(cp::parse("262144",262144)==262144);check(cp::parse("131072",131072)==131072);
    check(cp::model_limit(262144,262144)==262144);check(cp::model_limit(131072,262144)==131072);
    rejected([]{cp::model_limit(0,262144);});rejected([]{cp::model_limit(INFINITY,262144);});
    for(const char* s:{"","0","-1","+1","1.5"," 8192","8192x","262145","99999999999999999999999999999999999"})rejected([&]{cp::parse(s,262144);});
    rejected([]{cp::mul(UINT64_MAX,2);});rejected([]{cp::add(UINT64_MAX,1);});rejected([]{cp::round256(UINT64_MAX);});
    rejected([]{auto s=cp::GemmaSpec{};s.chunk=UINT64_MAX;cp::gemma(262144,s);});
    rejected([]{auto s=cp::QwenSpec{};s.vocabulary=UINT64_MAX;cp::qwen(262144,s);});
    // Independently sum the actual declared Gemma arrays, including the
    // packed2*E gate/up allocation and bounded tile/control arrays.
    for(uint64_t c:{1,1023,1024,1535,1536,1537,32768,131073,262144}){
        const uint64_t ring=std::min(c,uint64_t(1536));
        const uint64_t cache=(25*ring*8*256+5*c*2*512)*2*34/32;
        const uint64_t floats=512ull*(8*2816+3*16*512+4*8*256+3*2112+3*8*704+8*2816+128+8);
        const uint64_t ints=512*8+512+1+128+512*128+2*((512*8+3)/4+128)+1;
        const uint64_t shared=262144*4+512*4+4;
        const auto p=cp::gemma(c);
        check(p.cache==cache);check(p.owned_device==cache+(floats+262144+ints)*4);
        check(p.owned_host_visible==shared);
        cp::GemmaSpec scalar;scalar.mkl=false;const auto old=cp::gemma(c,scalar);
        const uint64_t expansion=std::max(ring*8*256,c*2*512);
        const uint64_t gemm=8192ull*2048*2+1024ull*8192*2+1024ull*2048*4+512*4;
        check(p.device-old.device==2*expansion*4+512*512*4+gemm);
        check(old.device==old.owned_device+c*512*4);
    }
    {
        const auto target=cp::gemma(32768);
        cp::GemmaSpec verification;
        verification.logit_rows=4;
        const auto candidate=cp::gemma(32768,verification);
        constexpr uint64_t additional_logits=3ull*262144*sizeof(float);
        check(candidate.device-target.device==additional_logits);
        check(candidate.host_visible-target.host_visible==additional_logits);
        check(candidate.owned_device-target.owned_device==additional_logits);
        check(candidate.owned_host_visible-target.owned_host_visible==additional_logits);
        check(candidate.cache==target.cache&&candidate.host_only==target.host_only);
        for(size_t kept=1;kept<=4;++kept)
            check(gemma_prefix::ring_retains(32760+kept,32764,1024+4,1024));
        check(!gemma_prefix::ring_retains(32761,32764,1024,1024));
    }
    // Independent explicit sizes of the single Gemma PV partial array. It is
    // auxiliary device storage, never engine-owned arrays or a second KV copy.
    for(const auto pair:{std::pair<uint64_t,uint64_t>{8192,1ull<<20},{32768,4ull<<20},{131072,16ull<<20},{262144,32ull<<20}}){
        const auto control=cp::gemma(pair.first);cp::GemmaSpec split;split.pv_split=true;
        const auto candidate=cp::gemma(pair.first,split);
        check(candidate.device-control.device==pair.second);
        check(candidate.host_visible==control.host_visible&&candidate.host_only==control.host_only);
        check(candidate.owned_device==control.owned_device&&candidate.owned_host_visible==control.owned_host_visible);
        check(candidate.cache==control.cache&&candidate.uma_total()-control.uma_total()==pair.second);
    }
    for(uint64_t c:{1,32767,32768,65537,131072}){
        const auto p=cp::lfm(c);const uint64_t cache=10ull*c*8*64*2*34/32;
        const uint64_t floats=30*4*2048+512ull*(8*2048+3*32*64+3*8*64+3*11776+4*2048+64+4)+2*2048;
        const uint64_t ints=512*4+512+1+64+512*64+2*((512*4+3)/4+64)+1;
        check(p.cache==cache);check(p.owned_device==cache+(floats+128000+ints)*4);
        check(p.owned_host_visible==128000*4+512*4+4+64*4);
    }
    cp::QwenSpec q;q.chunk=1024;q.int8=true;q.mtp=true;q.mkl=true;q.dp4a=true;q.support=true;q.draft_vocabulary=2048;
    for(uint64_t c:{1,255,256,257,32768,262144}){
        const auto p=cp::qwen(c,q);check(p.cache==11ull*2*c*256*2*34/32);
        const uint64_t n=1024,rows=8*16,cells=2*c*256;
        const uint64_t states=2*30ull*(32*128*128+64*128*3)*4;
        const uint64_t base=(n*80713+248320+2048+n*270+770)*4; // includes INT8 error word
        const uint64_t attention=(rows*(c+((c+255)/256)*256)+2*cells)*4;
        const uint64_t mtp=(n*12288+4096+2048+2048+8*248320+2*8*2048+30*(2*8*8192+2*8*32))*4;
        if(p.owned_device!=p.cache+states+base+attention+mtp)std::fprintf(stderr,"Qwen ledger c=%llu got=%llu expected=%llu\n",(unsigned long long)c,(unsigned long long)p.owned_device,(unsigned long long)(p.cache+states+base+attention+mtp));
        check(p.owned_device==p.cache+states+base+attention+mtp);
        check(p.owned_host_visible==p.owned_device);
        auto tile=q;tile.direct_kv_prefill=true;
        const auto direct=cp::qwen(c,tile);
        check(direct.cache==p.cache && p.owned_device-direct.owned_device==cells*8);
        check(p.device-direct.device==cells*8+c*n*4);
        auto d=q;d.device_state=true;const auto discrete=cp::qwen(c,d);
        check(discrete.device==p.device);check(discrete.host_visible<p.host_visible);
        auto off=q;off.support=false;const auto no=cp::qwen(c,off);
        check(p.device-no.device==248320*12+65536*4+8192*4+8);
        check(p.host_visible-no.host_visible==p.device-no.device);
        auto snapshot=q;snapshot.turn_checkpoint=false;
        check(p.host_only-cp::qwen(c,snapshot).host_only==30ull*(32*128*128+64*128*3)*4+2048*4*2+c*4);
    }
    // A remaining10GiB RAM/commit snapshot means6GiB after the existing OS
    // floor, once. All full model limits fit this synthetic UMA budget.
    MemoryBudget uma{10*GiB,10*GiB,12*GiB,true,true};
    check(cp::select(0,262144,uma,16*GiB,[](uint64_t c){return cp::gemma(c);}).tokens==262144);
    check(cp::select(0,131072,uma,16*GiB,[](uint64_t c){return cp::lfm(c);}).tokens==131072);
    check(cp::select(0,262144,uma,16*GiB,[&](uint64_t c){return cp::qwen(c,q);}).tokens==262144);
    const auto linear=[](uint64_t c){cp::Footprint p;p.allocation(c,1024);p.host(63ull<<20);return p;};
    const uint64_t need=65537ull*1024+(63ull<<20);
    MemoryBudget edge{4*GiB+need,4*GiB+need,0,false,true};
    auto chosen=cp::select(0,262144,edge,GiB,linear);check(chosen.automatic&&chosen.tokens==65536);
    check(cp::select(65537,262144,edge,GiB,linear).tokens==65537); // explicit unaligned retained
    rejected([&]{cp::select(65538,262144,edge,GiB,linear);});
    rejected([&]{cp::select(262145,262144,edge,GiB,linear);});
    auto low_reserve=edge;low_reserve.os_headroom=parse_os_headroom("1");
    check(cp::select(0,262144,low_reserve,GiB,linear).tokens==262144);
    auto high_reserve=edge;high_reserve.os_headroom=parse_os_headroom("5");
    rejected([&]{cp::select(0,262144,high_reserve,GiB,linear);});
    auto none=edge;none.available_physical=none.available_commit=4*GiB;
    rejected([&]{cp::select(0,262144,none,GiB,linear);});
    // WDDM and max single allocation can independently limit auto. There is
    // no sum of RAM and shared/local GPU capacity.
    auto wddm=uma;wddm.wddm_available=uma_wddm_headroom+65537ull*1024;check(cp::select(0,262144,wddm,GiB,linear).tokens==65536);
    const auto chunk_workspace=[](uint64_t c,int rows){cp::Footprint p;p.allocation(c,1024);p.allocation(rows,65536);return p;};
    auto small=uma;small.wddm_available=uma_wddm_headroom+80*(1ull<<20);
    const auto plan=[&](const MemoryBudget& budget,int requested=0,bool automatic=true,const char* order="4096,2048,1024"){
        return cp::chunk_plan(4096,requested,262144,budget,GiB,chunk_workspace,automatic,order);
    };
    check(plan(uma).rows==4096);
    check(plan(uma,0,true,"2048,4096,1024").rows==2048);
    check(plan(uma,0,true,"1024,4096,2048").rows==1024);
    check(plan(uma,0,true,"4096,512,2048").rows==1024);
    check(plan(uma,0,true,"4096,4096,2048").rows==4096);
    check(plan(uma,0,true,nullptr).rows==4096);
    check(plan(small).rows==1024&&plan(small).automatic);
    check(plan(small).contexts==std::array<int,3>{16384,0,0});
    check(plan(small,0,false).rows==4096&&!plan(small,0,false).automatic);
    auto middle=uma;middle.wddm_available=uma_wddm_headroom+192*(1ull<<20);
    check(plan(middle).contexts==std::array<int,3>{131072,65536,0});
    check(plan(middle).rows==2048);
    check(plan(middle,65537).rows==1024);
    --middle.wddm_available;
    check(plan(middle).rows==1024);
    check(plan(middle,65535).rows==2048);
    check(cp::gemm_input_elements(4096,11776)==4096ull*11776);
    check(cp::gemm_input_elements(4096,8192)==4096ull*8192);
    check(cp::gemm_output_elements(4096,2816)==4096ull*2816);
    for(int rows:{1024,2048,4096}){
        cp::GemmaSpec gemma;gemma.chunk=rows;gemma.vision=true;gemma.logit_rows=4;
        cp::LfmSpec lfm;lfm.chunk=rows;
        check(cp::fits(uma,16*GiB,cp::gemma(65536,gemma)));
        check(cp::fits(uma,16*GiB,cp::lfm(65536,lfm)));
    }
    const auto qwen_workspace = [&](uint64_t c, int rows) {
        auto shape=q;shape.chunk=rows;return cp::qwen(c,shape);
    };
    auto clover=q;clover.mtp=false;clover.vision=clover.clover_vision_aliases=true;clover.chunk=4096;
    const auto expanded=cp::qwen(65536,clover);
    clover.direct_kv_prefill=true;
    const auto tiled=cp::qwen(65536,clover);
    check(expanded.cache==tiled.cache);
    check(expanded.device-tiled.device==(1ull<<30)+(256ull<<20));
    check(!cp::fits(uma,GiB-1,expanded)&&cp::fits(uma,GiB-1,tiled));
    check(qwen_workspace(32768,2048).cache==qwen_workspace(32768,1024).cache);
    check(cp::chunk_plan(2048,0,262144,uma,16*GiB,qwen_workspace,true,nullptr).rows==2048);
    auto qwen_tight=uma;qwen_tight.wddm_available=uma_wddm_headroom+qwen_workspace(32768,1024).device;
    check(cp::chunk_plan(2048,0,262144,qwen_tight,16*GiB,qwen_workspace,true,nullptr).rows==1024);
    check(cp::select(65537,262144,wddm,GiB,linear).tokens==65537);
    rejected([&]{cp::select(65538,262144,wddm,GiB,linear);});
    for(uint64_t raw:{uint64_t{0},uma_wddm_headroom-1,uma_wddm_headroom}){
        auto exhausted=uma;exhausted.wddm_available=raw;
        rejected([&]{cp::select(0,262144,exhausted,GiB,linear);});
    }
    auto unknown=edge;unknown.wddm_known=false;unknown.wddm_available=uma_wddm_headroom;
    check(cp::select(0,262144,unknown,GiB,linear).tokens==65536);
    // Replay the first real B390 auto-startup budgets. Device USM is WDDM
    // charged; the ordinary83MiB snapshot/work is RAM-only. This is a CPU
    // admission fixture, not a claim of a new real GPU allocation.
    MemoryBudget measured{7494410240ull+4*GiB,7494410240ull+4*GiB,4039076372ull,true,true};
    q.device_state=true;q.dense_split=true;
    const auto improved=cp::select(0,262144,measured,17677697024ull,[&](uint64_t c){return cp::qwen(c,q);});
    check(improved.tokens==120832);check(improved.bytes.device==3233257636ull);
    check(improved.bytes.host_only==83140608ull);
    check(measured.wddm_available-improved.bytes.device>=uma_wddm_headroom);
    check(!cp::fits(measured,17677697024ull,cp::qwen(122880,q)));
    // The installed 2026-11-16 startup left only3.5MiB at the old157696
    // capacity. Keep auto large while reserving768MiB in the WDDM ceiling.
    auto current=measured;current.wddm_available=4017682964ull;
    const auto reserved=cp::select(0,262144,current,17677697024ull,[&](uint64_t c){return cp::qwen(c,q);});
    check(reserved.automatic&&reserved.tokens==118784);
    check(reserved.bytes.device==3189872804ull);
    check(reserved.bytes.host_only==83132416ull);
    check(current.wddm_available-reserved.bytes.device==827810160ull);
    check(current.wddm_available-reserved.bytes.device>=uma_wddm_headroom);
    check(!cp::fits(current,17677697024ull,cp::qwen(120832,q)));
    rejected([&]{cp::select(157696,262144,current,17677697024ull,[&](uint64_t c){return cp::qwen(c,q);});});
    check(cp::select(0,262144,uma,65536ull*1024,linear).tokens==65536);
    rejected([&]{cp::select(65537,262144,uma,65536ull*1024,linear);});
    MemoryBudget separate{4*GiB+(63ull<<20),4*GiB+(63ull<<20),8*GiB,true,false,GiB,true};
    cp::Footprint p;p.allocation(GiB,1);p.host(63ull<<20);check(cp::fits(separate,2*GiB,p));
    p.allocation(1,1,true);check(!cp::fits(separate,2*GiB,p)); // one RAM byte below OS floor
    separate.available_physical++;separate.available_commit++;check(cp::fits(separate,2*GiB,p));
    separate.wddm_nonlocal_known=false;check(!cp::fits(separate,2*GiB,p));
    std::printf("Intel auto-context CPU checks=%d PASS\n",checks);return 0;
}catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}}
