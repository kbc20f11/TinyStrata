'use strict';
// Resource operations are injected. No network, model process, storage or GPU.
const assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const R=require('../ui/web/resource-dialogs.js');
let checks=0;
const ok=(value,label)=>{assert.ok(value,label);checks++;};
const tick=()=>new Promise(resolve=>setImmediate(resolve));
class Element {
 constructor(doc){this.doc=doc;this.nodes=new Map();this.listeners=new Map();this.attributes={};this.dataset={};this.style={setProperty(key,value){this[key]=value;}};this.open=false;this.hidden=false;this.disabled=false;this.isConnected=true;this.textContent='';this.value='50';}
 setAttribute(k,v){this.attributes[k]=String(v);}
 removeAttribute(k){delete this.attributes[k];}
 querySelector(key){if(!this.nodes.has(key))this.nodes.set(key,new Element(this.doc));return this.nodes.get(key);}
 querySelectorAll(){return [];}
 addEventListener(name,fn){if(!this.listeners.has(name))this.listeners.set(name,[]);this.listeners.get(name).push(fn);}
 emit(name,detail){const event={...detail,defaultPrevented:false,preventDefault(){this.defaultPrevented=true;},stopPropagation(){}};for(const fn of this.listeners.get(name)||[])fn(event);return event;}
 click(){if(!this.disabled)this.emit('click');}
 focus(){this.doc.activeElement=this;}
 showModal(){this.open=true;}
 close(){this.open=false;this.emit('close');}
 appendChild(node){node.isConnected=true;(this.children??=[]).push(node);return node;}
 remove(){this.isConnected=false;}
}
function document(){const d={createElement(){return new Element(d);}};d.body=new Element(d);d.activeElement=new Element(d);return d;}
function fixture(extra={}){
 const doc=document(),state={model:'model-a',busy:false,kv:{used:750,total:1000,canCompact:true},placement:{gpuPct:65,cpuPct:35,requestedGpuPercent:null,adjustable:true}};
 const calls=[];
 const api=R.create({document:doc,getSnapshot:()=>state,onCompact:async(args)=>{calls.push(args);state.kv.used=250;return {beforeTokens:750,afterTokens:250,summary:'Remember the decision.'};},onPlacement:async(args)=>{calls.push(args);state.placement.requestedGpuPercent=args.gpuPercent;},...extra});
 return {doc,state,api,calls,find:s=>api.element.querySelector(s)};
}
async function resourcePolicyChecks(){
 const app=fs.readFileSync(path.join(__dirname,'../ui/web/app.js'),'utf8');
 const actions=fs.readFileSync(path.join(__dirname,'../ui/web/resource-actions.js'),'utf8');
 const block=(start,end)=>{const at=app.indexOf(start),stop=app.indexOf(end,at);assert(at>=0&&stop>at);return app.slice(at,stop);};
 const doc=document(),nodes=new Map(),requests=[];
 const ctx={console,Map,Number,Math,JSON,Error,Promise,AbortController,
  $:id=>{if(!nodes.has(id))nodes.set(id,new Element(doc));return nodes.get(id);},
  tr:(key,fallback,values={})=>fallback.replace(/\{(\w+)\}/g,(_,key)=>values[key]),fmt:String,kfmt:String,ctxfmt:String,
  lastMetrics:null,placementSampleValid:true,modelSwitching:false,modelOp:null,health:{model:'qwen3.6-35b-a3b',backend:'sycl'},messages:[],chat:{},chatId:'a',apiKey:'',
  runtimeModelId:()=>ctx.health.model,generatingChat:()=>false,settings:{},effortForModel:()=> 'medium',thinkingPayload:()=>({}),mcpInfo:{tools:0},
  modelOperationBusy:()=>false,StrataContextCompaction:{canCompact:()=>true,project:async rows=>({messages:rows})},StrataResourceDialogs:R,
  apiMessageSerializer:()=>rows=>rows,StrataLocalTools:{definitions:()=>[]},
  modelControl:async(url,options)=>{requests.push({url,options});return {placement:{model:ctx.health.model,supported:true,gpu_percent:null,expert_total:10240,count_step:40}};}};
 vm.createContext(ctx);vm.runInContext(block('function umaMemory(','function gpuMemoryReading(')+block('function expertPlacement(','function render(m)')+actions,ctx);
 const intel={engine:{backend:'sycl',memory_model:'uma',expert_slots:0,kv_used_tokens:7112,max_context:262144},hardware_static:{gpu_memory_model:'uma'},live:{state:'idle'}};
 const paint=metrics=>{ctx.lastMetrics=metrics;ctx.renderPlacement(metrics);ctx.renderContext(metrics);};
 paint(intel);
 ok(!ctx.$('chat-placement').disabled&&ctx.$('chat-placement').attributes['aria-haspopup']==='dialog','Intel UMA opens the TinyStrata memory settings');
 ok(ctx.$('placement-gpu').textContent==='100%'&&ctx.$('placement-cpu').textContent==='0%'&&!ctx.$('placement-track').hidden,'Intel UMA shows the fixed GPU execution policy without expert residency counters');
 ok(ctx.$('placement-gpu-bar').style.width==='100%'&&ctx.$('placement-cpu-bar').style.width==='0%','fixed UMA execution draws a complete GPU share');
 ok(ctx.$('chat-placement').title.includes('policy')&&!ctx.$('chat-placement').title.includes('undefined'),'tooltip identifies policy rather than inventing counts');
 ok(ctx.$('context-value').textContent==='0 / 262144'&&ctx.contextUsage(intel.engine).used===7112,'empty chat and engine KV retain their separate counts');
 vm.runInContext('resourcePlacementSettings.set(health.model,{supported:true,gpu_percent:20,gpu_experts:2048,expert_total:10240,count_step:40})',ctx);
 let snapshot=ctx.resourceSnapshot();
 ok(snapshot.kv.chunkOnly,'Intel hides manual KV sizing even before chunk settings arrive');
 ok(snapshot.placement.fixed&&snapshot.placement.adjustable===false&&snapshot.placement.gpuPct===100&&snapshot.placement.cpuPct===0,'UMA policy overrides stale adjustable managed-endpoint settings');
 ok(snapshot.placement.total===undefined&&snapshot.placement.gpu===undefined&&snapshot.placement.requestedGpuExperts===undefined,'UMA policy never fabricates expert counts or retains a stale target');
 const request={model:ctx.health.model,signal:new AbortController().signal};
 ok((await ctx.readResourcePlacement(request)).adjustable===false&&requests.length===0,'read-only UMA settings do not query a discrete placement endpoint');
 for(const target of [{gpuPercent:0},{gpuExperts:0}]) await assert.rejects(ctx.applyResourcePlacement({...request,...target}),/policy/);
 ok(requests.length===0&&ctx.placementSampleValid,'direct UMA percentage and expert-count mutations fail before network or state invalidation');
 let opens=0,intelOpens=0,options;
 ctx.StrataResourceDialogs={usage:R.usage,create:hooks=>{
  options=hooks;
  return {openKV:()=>{opens++;},openPlacement:()=>{opens++;},openIntelMemory:()=>{intelOpens++;},refresh(){}};
 }};
 ctx.initResourceDialogs();ctx.$('chat-placement').onclick();
 ok(opens===0&&intelOpens===1,'the Intel button opens TinyStrata memory without opening discrete placement controls');
 ctx.$('chat-context').onclick();ok(opens===1,'KV usage and compaction stay independently accessible');
 for(const transition of [{state:'unloaded'}, {state:'idle',switching:true}, {state:'idle',operation:'load'}]){
  ctx.placementSampleValid=false;ctx.modelSwitching=!!transition.switching;ctx.modelOp=transition.operation||null;
  paint({...intel,engine:{memory_model:'uma',kv_used_tokens:999,max_context:262144},live:{state:transition.state}});
  ok(ctx.$('placement-gpu').textContent==='100%'&&!ctx.$('chat-placement').disabled,'fixed Intel UMA execution stays visible alongside the memory action during transitions');
  ok(ctx.$('context-value').textContent==='–'&&ctx.resourceSnapshot().kv.used===undefined,'stale KV usage is cleared during unload, load and switch');
 }
 ctx.placementSampleValid=true;ctx.modelSwitching=false;ctx.modelOp=null;
 for(const backend of ['cuda','hip','sycl']){
  ctx.health.backend=backend;
  paint({engine:{backend,memory_model:'discrete',expert_total:10000,expert_slots:3200,kv_used_tokens:0,max_context:32768},hardware_static:{gpu_memory_model:'discrete'},live:{state:'idle'}});
  ok(ctx.resourceSnapshot().kv.chunkOnly===(backend==='sycl'),'KV controls follow the backend for '+backend);
  ok(!ctx.$('chat-placement').disabled&&ctx.$('chat-placement').attributes['aria-haspopup']==='dialog'&&ctx.$('placement-gpu').textContent==='32%','discrete '+backend+' keeps measured placement and an operable dialog');
  ok(ctx.resourceSnapshot().placement.adjustable===true&&ctx.resourceSnapshot().placement.gpu===3200,'discrete '+backend+' retains managed settings and measured resident counts');
  ok(ctx.$('context-value').textContent==='0 / 32768','empty discrete KV remains a valid zero');
 }
 const GiB=2**30;
 const loaned={arch:'qwen4exp',backend:'cuda',memory_model:'discrete',expert_total:5120,expert_slots:2000,
   expert_slots_primary:4000,expert_cache_mib:8192,kv_mapped_bytes:2*GiB,kv_logical_bytes:24*GiB,vision_gpu_bytes:GiB,process_gpu_bytes:9*GiB};
 const board={gpu_mem_total:48*GiB,gpu_mem_used:0,gpus:[{mem_total:24*GiB,mem_used:12*GiB}]};
 paint({engine:loaned,hardware:board,live:{state:'idle'}});
 let vram=ctx.resourceSnapshot().placement.vram;
 ok(vram.total===24*GiB&&vram.used===12*GiB&&vram.experts===4*GiB&&vram.expertsEstimated&&vram.kv===2*GiB&&vram.vision===GiB,
   'a Qwen4 loan is estimated from live versus initial residency and the single board’s physical memory');
 ok(vram.engineBytes===9*GiB&&R.expertMemory(vram).model===3*GiB&&R.expertMemory(vram).other===2*GiB,
   'only active Expert slots are deducted from the engine when KV borrows space');
 paint({engine:{...loaned,expert_slots_primary:undefined},hardware:board,live:{state:'idle'}});
 ok(ctx.resourceSnapshot().placement.vram.experts===undefined,'a Qwen4 size with unknown startup residency is not invented');
 paint({engine:loaned,hardware:{...board,gpus:[{mem_total:24*GiB},{mem_total:24*GiB}]},live:{state:'idle'}});
 ok(ctx.resourceSnapshot().placement.vram===null,'one board breakdown is not invented from combined adapters');
 ctx.busy=false;
 ctx.performance=performance;
 ctx.headers=()=>({});
 ctx.setBusy=()=>{};
 ctx.loadHealth=async()=>{};
 ctx.render=()=>{};
 ctx.fetch=async()=>({ok:false});
 ctx.StrataResourceDialogs={usage:R.usage};
 let body;
 ctx.modelControl=async (url,opts)=>{
   body=JSON.parse(opts.body);
   return {placement:{...body, placement_reserve_mib:body.reserve_mib}};
 };
 ctx.lastMetrics={engine:{memory_model:'discrete'}};
 await ctx.applyResourcePlacement({model:ctx.health.model,gpuExperts:0,reserveMiB:256});
 ok(body.gpu_experts===0&&body.reserve_mib===256,'the wire payload carries the Expert reserve with CPU-only placement');
 await ctx.applyResourcePlacement({model:ctx.health.model,gpuExperts:null,reserveMiB:256});
 ok(body.gpu_experts===null&&!Object.hasOwn(body,'reserve_mib'),'the wire payload omits Expert reserve on reset');
 ctx.modelControl=async()=>{throw Object.assign(Error('Unsupported endpoint'),{status:404});};
 ok(!Object.keys(await options.readKV(request)).length,'an older API can still show context usage');
 const context={model:request.model,requested:'auto',allocated_tokens:262144,model_limit:262144,pending:null};
 ctx.modelControl=async(url,opts)=>{
  assert.equal(url,'v1/model/context');
  assert.equal(opts.signal,request.signal);
  return {context,used:1,total:2};
 };
 const info=await options.readKV(request);
 ok(info.limitSetting===context&&!('used' in info)&&!('total' in info),'the model preference never supplies a cached conversation count');
 ctx.modelControl=async()=>({context:{...context,model:'different-model'}});
 await assert.rejects(options.readKV(request),/model changed/i);
 const writes=[];
 ctx.setTimeout=fn=>setImmediate(fn);
 ctx.modelControl=async(url,opts)=>{
  assert.equal(url,'v1/model/context');
  if(opts?.method==='POST'){
   writes.push(JSON.parse(opts.body));
   return {operation:{switching:true}};
  }
  return {context:{...context,requested:196608,allocated_tokens:196608},operation:{switching:false}};
 };
 ctx.fetch=async()=>({ok:true,json:async()=>({...intel,engine:{...intel.engine,max_context:196608}})});
 const saved=await options.onContext({...request,maxContext:196608});
 assert.deepEqual(writes,[{model:request.model,max_context:196608}]);
 ok(saved.requested===196608&&ctx.$('context-value').textContent==='0 / 196608',
   'a single POST changes only the ceiling and refreshes usage after polling the completed operation');
 for(const [maxContext,actual] of [['auto',null],[65536,131072]]){
  ctx.modelControl=async()=>({context:{...context,requested:maxContext,allocated_tokens:actual},operation:{switching:false}});
  await assert.rejects(options.onContext({...request,maxContext}),/could not be completed/);
 }
 const chunk={supported:true,requested:'auto',actual:2048,forced:false};
 let active={...context,chunk:{...chunk,requested:2048}};
 ctx.modelControl=async(url,opts)=>{
   assert.equal(url,'v1/model/context');
   if(opts?.method==='POST'){
     writes.push(JSON.parse(opts.body));
     return {operation:{switching:true}};
   }
   return {context:active,operation:{switching:false}};
 };
 await options.onContext({...request,chunk:2048});
 assert.deepEqual(writes.at(-1),{model:request.model,chunk:2048});
 active={...context,requested:65536,allocated_tokens:65536,chunk};
 await options.onContext({...request,maxContext:65536,chunk:'auto'});
 assert.deepEqual(writes.at(-1),{model:request.model,max_context:65536,chunk:'auto'});
 for(const invalid of [undefined,{...chunk,requested:2048},{...chunk,actual:512},{...chunk,actual:null}]){
   active={...context,chunk:invalid};
   await assert.rejects(options.onContext({...request,chunk:'auto'}),/could not be completed/);
 }
 active={...context,chunk:{...chunk,requested:4096}};
 await assert.rejects(options.onContext({...request,chunk:4096}),/could not be completed/);
 active.chunk={...active.chunk,actual:1024,forced:true};
 await options.onContext({...request,chunk:4096});
 ctx.placementSampleValid=true;

 paint({engine:{memory_model:'discrete'},hardware_static:{},live:{state:'idle'}});
 ok(ctx.$('context-value').textContent==='–'&&ctx.$('placement-gpu').textContent==='–','missing discrete metrics stay unknown instead of inheriting UMA policy or KV usage');
 let finishRead;ctx.modelControl=(url,options)=>{requests.push({url,options});return new Promise(resolve=>finishRead=resolve);};
 const pending=ctx.readResourcePlacement(request);paint(intel);
 finishRead({placement:{model:ctx.health.model,supported:true,gpu_percent:20,expert_total:10240,count_step:40}});
 const late=await pending;
 ok(late.fixed&&late.adjustable===false&&late.total===undefined,'a managed endpoint read that completes after UMA detection cannot re-enable controls');

 const counts=[];
 ctx.contextJson=async (url,body,signal)=>new Promise(resolve=>counts.push({url,body,signal,resolve}));
 ctx.messages=[{role:'user',text:'original chat'}];
 paint(intel); paint(intel); await tick();
 ok(counts.length===1&&ctx.resourceSnapshot().kv.counting&&ctx.$('context-value').textContent==='–',
   'the footer and dialog wait for one shared count and do not fall back to engine KV');
 ctx.chatId='b'; ctx.messages=[{role:'user',text:'selected chat'}];
 paint(intel); await tick();
 counts[0].resolve({model:ctx.health.model,prompt_tokens:999,max_context:262144}); await tick();
 ok(counts[0].signal.aborted&&ctx.resourceSnapshot().kv.used===undefined,'a previous chat cannot publish a late count');
 counts[1].resolve({model:ctx.health.model,prompt_tokens:56130,max_context:262144,exact:false}); await tick();
 ok(ctx.resourceSnapshot().kv.used===56130&&ctx.resourceSnapshot().kv.estimated&&ctx.$('context-value').textContent==='≈56130 / 262144',
   'both displays use the active chat count and mark an estimated image count');
 paint({...intel,engine:{...intel.engine,kv_used_tokens:56931}});
 ok(counts.length===2&&ctx.$('context-value').textContent==='≈56130 / 262144','engine KV changes do not invalidate the chat count');
 ctx.messages[0].text='in-place edit'; ctx.chat.time=1;
 paint(intel); await tick();
 ok(counts.length===3&&counts[2].body.messages[0].text==='in-place edit','saving an in-place edit starts a new count');
 counts[2].resolve({model:ctx.health.model,prompt_tokens:7,max_context:262144}); await tick();
}
async function contextLimitChecks(){
 const setting={model:'model-a',requested:'auto',model_limit:262144,allocated_tokens:262144,pending:null};
 const writes=[];
 let finish,fail;
 const f=fixture({
  readKV:async({model})=>model===setting.model?{limitSetting:{...setting}}:{},
  onContext:input=>{
   writes.push(input);
   return new Promise((resolve,reject)=>{
    fail=reject;
    finish=()=>{
     setting.requested=input.maxContext;
     setting.allocated_tokens=input.maxContext==='auto'?262144:input.maxContext;
     f.state.kv.total=setting.allocated_tokens;
     resolve({...setting});
    };
   });
  }
 });
 const slider=f.find('[data-context-range]'),apply=f.find('[data-apply-context]'),compact=f.find('[data-action]');
 const reset=f.find('[data-reset-context]'),value=f.find('[data-context-value]');
 const move=index=>{slider.value=String(index);slider.emit('input');};
 const reopen=async()=>{f.api.close();f.api.openKV();await tick();};
 f.state.kv={used:0,total:262144,canCompact:false};
 f.api.openKV();await tick();
 ok(!f.find('[data-context-controls]').hidden&&+slider.max===3&&+slider.value===3&&value.textContent==='Auto (256K)'&&
    reset.disabled&&apply.disabled&&!writes.length,'automatic opens at the allocated capacity without saving a manual limit');
 const ticks=()=>f.find('[data-context-ticks]').children.filter(button=>!button.hidden);
 assert.deepEqual(ticks().map(button=>button.textContent),['64K','128K','192K','256K']);
 ticks()[3].click();apply.click();
 ok(value.textContent==='Auto (256K)'&&reset.disabled&&apply.disabled&&!writes.length,
   'clicking the current capacity preserves auto and cannot reload the model');
 for(const index of [0,1,2]){
  move(index);
  const label=value.textContent;
  ok(label.replace(/\D/g,'')===String((index+1)*65536)&&slider.attributes['aria-valuetext']===label&&!apply.disabled&&compact.disabled,
    'a new chat can select '+(index+1)*64+'K independently of compaction');
 }
 move(3);f.api.refresh();
 ok(value.textContent==='Auto (256K)'&&reset.disabled&&apply.disabled&&!writes.length,
   'dragging back to the current capacity discards the draft and restores auto');
 move(1);reset.click();
 ok(+slider.value===3&&value.textContent==='Auto (256K)'&&reset.disabled&&apply.disabled&&!writes.length,
   'reset discards an unsaved edit when the saved limit is already automatic');
 ticks()[0].click();f.state.kv={used:98304,total:262144,canCompact:true};f.api.refresh();
 ok(+slider.value===0&&f.find('[data-percent]').textContent==='37.5%'&&!f.find('[data-context-warning]').hidden&&!writes.length,
   'a live count warns about the smaller draft while the ring still uses the active limit');
 f.state.busy=true;f.api.refresh();apply.click();
 ok(apply.disabled&&!writes.length,'inference prevents an overlapping context reload');
 f.state.busy=false;f.api.refresh();apply.click();apply.click();compact.click();
 ok(writes.length===1&&writes[0].model==='model-a'&&writes[0].maxContext===65536&&!f.calls.length,
   'applying 64K starts one model reload without silently compacting an over-limit chat');
 ok(slider.disabled&&reset.disabled&&apply.disabled&&compact.disabled&&f.find('[data-close]').disabled&&f.find('[data-dismiss]').disabled,
   'a context reload disables edits and both close buttons');
 const previous=f.state.kv;f.state.kv={};f.api.refresh();
 ok(f.find('[data-count]').textContent===R.COPY.loading,'missing usage during a reload shows a loading message');
 f.state.kv=previous;f.api.refresh();
 ok(f.api.element.emit('keydown',{key:'Escape'}).defaultPrevented&&f.api.element.emit('cancel').defaultPrevented&&
    !f.api.close()&&f.api.element.open,'Escape and close cannot cancel an in-flight context change');
 fail(Error('Reload failed'));await tick();
 ok(f.find('.resource-dialog__status').dataset.state==='error'&&+slider.value===0&&!apply.disabled&&f.state.kv.total===262144,
   'a failed reload leaves the previous capacity intact and permits retry');
 apply.click();finish();await tick();
 ok(writes.length===2&&writes[1].maxContext===65536&&apply.disabled&&!reset.disabled&&+slider.value===0&&
    f.state.kv.used===98304&&f.find('[data-percent]').textContent==='100%'&&!compact.disabled&&!f.calls.length,
    'retry applies the new capacity without dropping history or forcing compaction');
 move(2);ok(!apply.disabled,'changing a manual limit enables Apply');
 move(0);apply.click();
 ok(apply.disabled&&!reset.disabled&&writes.length===2,'dragging back keeps the saved manual limit without a reload');
 move(2);reset.click();f.api.refresh();
 ok(reset.disabled&&!apply.disabled&&+slider.value===0&&f.state.kv.total===65536&&writes.length===2,
   'resetting a saved manual limit previews auto at the current allocation without guessing or sending a request');
 apply.click();finish();await tick();
 ok(writes.length===3&&writes[2].maxContext==='auto'&&apply.disabled&&reset.disabled&&+slider.value===3&&
    value.textContent==='Auto (256K)'&&f.find('[data-percent]').textContent==='37.5%'&&f.find('[data-context-warning]').hidden,
   'applying auto moves the thumb to the capacity returned after reload');
 for(const k of [64,128,192,32]){
  setting.allocated_tokens=k*1024;f.state.kv.total=setting.allocated_tokens;await reopen();
  const labels=ticks().map(button=>button.textContent);
  ok(labels[+slider.value]===k+'K'&&value.textContent==='Auto ('+k+'K)'&&reset.disabled&&apply.disabled&&writes.length===3,
    'auto at '+k+'K selects its exact size without silently switching to manual');
  const current=+slider.value;
  move(labels.length-1);ok(!apply.disabled,'a 256K target differs from auto at '+k+'K');
  ticks()[current].click();apply.click();
  ok(apply.disabled&&reset.disabled&&value.textContent==='Auto ('+k+'K)'&&writes.length===3,
    'returning via the '+k+'K tick also preserves auto');
 }
 assert.deepEqual(ticks().map(button=>button.textContent),['32K','64K','128K','192K','256K']);
 for(const transition of [{allocated_tokens:null},{allocated_tokens:262144,pending:65536}]){
  Object.assign(setting,transition);await reopen();
  ok(slider.disabled&&reset.disabled&&apply.disabled,'unloaded and reloading models cannot accept a new draft');
 }
 Object.assign(setting,{model_limit:131072,requested:98304,allocated_tokens:98304,pending:null});
 f.state.kv.total=98304;await reopen();
 assert.deepEqual(ticks().map(button=>button.textContent),['64K','96K','128K']);
 ok(+slider.max===2&&+slider.value===1&&apply.disabled&&!reset.disabled&&writes.length===3,
   'a saved 96K API limit sorts between 64K and 128K with larger unsupported presets omitted');
 move(0);ticks()[1].click();
 ok(apply.disabled&&!reset.disabled,'the custom tick restores the saved manual setting');
 move(2);f.state.model='model-b';f.api.refresh();apply.click();
 ok(apply.disabled&&reset.disabled&&writes.length===3,'a model switch invalidates the original model’s draft');
 await reopen();
 ok(f.find('[data-context-controls]').hidden&&!compact.disabled,
   'an unavailable setting hides the previous slider without blocking compaction');
 f.api.destroy();
}
async function chunkChecks(){
 let setting={model:'model-a',requested:'auto',model_limit:262144,allocated_tokens:131072,pending:null,
   chunk:{supported:true,requested:'auto',actual:2048,forced:false,
     estimated_contexts:{auto:131072,1024:262144,2048:131072,4096:49152}}};
 const writes=[];
 let complete;
 const f=fixture({
   readKV:async()=>({limitSetting:setting}),
   onContext:input=>new Promise(resolve=>{
     writes.push(input);
     complete=()=>{
       const requested=input.maxContext??setting.requested;
       const chunk={...setting.chunk,requested:input.chunk??setting.chunk.requested};
       chunk.actual=chunk.requested==='auto'?2048:chunk.requested;
       const capacity=requested==='auto'?chunk.estimated_contexts[chunk.actual]:requested;
       setting={...setting,chunk,requested,allocated_tokens:capacity};
       f.state.kv.total=capacity;
       resolve(setting);
     };
   }),
 });
 const range=f.find('[data-chunk-range]'),value=f.find('[data-chunk-value]'),apply=f.find('[data-apply-context]');
 const context=f.find('[data-context-range]'),estimate=f.find('[data-chunk-estimate]');
 const ticks=f.find('[data-chunk-ticks]').children;
 const reopen=async()=>{f.api.close();f.api.openKV();await tick();};
 const move=i=>{range.value=String(i);range.emit('input');};
 f.state.kv={used:65536,total:131072,canCompact:true,chunkOnly:true};
 await reopen();
 ok(f.find('[data-context-controls]').hidden&&context.disabled&&!range.disabled&&!apply.hidden,
    'Intel exposes the chunk slider without a manual context slider');
 ok(!f.find('[data-chunk-controls]').hidden&&+range.value===0&&value.textContent.startsWith('Auto (')&&
   value.textContent.replace(/\D/g,'')==='2048'&&apply.disabled&&estimate.hidden,
   'auto shows the actual input size without pinning it');
 ticks[2].click();
 ok(!apply.disabled&&ticks[2].attributes['aria-pressed']==='true','pinning the current auto size is a deliberate change');
 ticks[0].click();
 ok(apply.disabled&&estimate.hidden,'selecting auto again discards the pending change');
 f.find('[data-context-ticks]').children[3].click();
 f.find('[data-reset-context]').click();
 context.emit('input');apply.click();
 ok(estimate.hidden&&apply.disabled&&!writes.length,'hidden context controls cannot trigger an Intel reload');
 move(3);f.api.refresh();
 ok(!estimate.hidden&&estimate.textContent.includes('48K')&&estimate.dataset.state==='error'&&
    f.find('[data-percent]').textContent==='50%','a smaller chunk capacity warns without changing live usage');
 f.state.busy=true;f.api.refresh();apply.click();
 ok(range.disabled&&ticks.every(t=>t.disabled)&&!writes.length,'busy models block input changes');
 f.state.busy=false;f.api.refresh();apply.click();apply.click();
 ok(writes.length===1&&writes[0].chunk===4096&&!('maxContext' in writes[0])&&range.disabled&&context.disabled,
   'one reload adjusts only the chunk, even below 64K');
 complete();await tick();await reopen();
 ok(+range.value===3&&apply.disabled&&estimate.hidden,'the saved chunk is selected when reopening the dialog');
 setting.requested=98304;setting.allocated_tokens=98304;
 setting.chunk={...setting.chunk,requested:1024,actual:1024};await reopen();move(3);
 ok(estimate.dataset.state==='error'&&estimate.textContent.includes('48K')&&estimate.textContent.includes('96K')&&
    f.find('[data-context-controls]').hidden,'a fixed API limit is respected when previewing a smaller capacity');
 ticks[2].click();
 ok(estimate.dataset.state==='estimate'&&estimate.textContent.includes('96K'),'a smaller fixed API limit caps the preview');
 apply.click();
 ok(writes.length===2&&writes[1].chunk===2048&&!('maxContext' in writes[1]),'changing the chunk preserves the API context preference');
 complete();await tick();
 ticks[1].click();apply.click();
 ok(writes.length===3&&writes[2].chunk===1024&&!('maxContext' in writes[2]),'the 1024 preset changes only the chunk');
 complete();await tick();delete setting.chunk.estimated_contexts.auto;ticks[0].click();
 ok(estimate.hidden&&!apply.disabled,'auto can be restored without inventing a capacity');
 setting.chunk={...setting.chunk,requested:4096,actual:1024,forced:true};await reopen();
 ok(range.disabled&&+range.value===1&&context.disabled&&apply.disabled,'a paused image encoder forces 1024 without changing the saved preference');
 setting.chunk={...setting.chunk,supported:false};await reopen();
 ok(f.find('[data-chunk-controls]').hidden&&apply.hidden&&context.disabled,'unsupported Intel engines cannot edit the context limit');
 delete setting.chunk;await reopen();
 ok(f.find('[data-context-controls]').hidden&&apply.hidden&&!f.find('[data-action]').disabled,
   'older Intel engines still show usage and allow compaction without any size slider');
 f.state.kv.chunkOnly=false;await reopen();
 ok(!f.find('[data-context-controls]').hidden&&!context.disabled&&f.find('[data-chunk-controls]').hidden,
   'switching back to a non-Intel backend restores manual context controls');
 f.api.destroy();
}
async function main(){
 ok(R.usage({used:0,total:1000}).available===1000,'an empty context has all capacity available');
 ok(R.usage({used:1200,total:1000}).pct===100&&R.usage({used:1200,total:1000}).available===0,'over-limit contexts do not draw an invalid pie or negative free space');
 ok(R.usage({used:10,total:0})===null&&R.usage({used:NaN,total:100})===null,'unknown limits and invalid counts stay unknown');
 ok(R.targetPercent(null)===null&&R.targetPercent(0)===0&&R.targetPercent(100)===100,'automatic, CPU-only and all-GPU requests stay distinct');
 const GiB=2**30;
 const sharedBudget={host_available_bytes:18*GiB,gpu_limit_bytes:18*GiB};
 const allocation=R.intelAllocation(sharedBudget);
 ok(allocation.total===18*GiB&&allocation.steps[0].bytes===13*GiB&&allocation.steps.at(-1).bytes===17*GiB,
    'all allocations and the fixed portion are measured on the same scale');
 const capped=R.intelAllocation({...sharedBudget,gpu_limit_bytes:14*GiB});
 ok(capped.total===14*GiB&&capped.steps.length===2&&capped.steps.at(-1).bytes===14*GiB,
    'a driver ceiling removes duplicate slider positions');
 ok(R.intelAllocation({...sharedBudget,gpu_limit_bytes:0})===null&&R.intelAllocation({})===null&&
    R.intelAllocation({...sharedBudget,gpu_limit_bytes:-1}).total===18*GiB,'zero, missing and uncapped budgets remain distinct');
 const geometry=R.countGeometry({total:10240,countStep:40});
 ok(geometry.total===10240&&geometry.step===40&&R.countGeometry({total:100,countStep:3})===null,'count geometry exposes only legal whole-layer steps');
 ok(R.targetCount(5000,geometry)===5000&&R.targetCount(5015,geometry)===5000&&R.targetCount(5025,geometry)===5040,'expert counts preserve exact values and round to legal native slots');
 ok(R.targetCount(-4,geometry)===0&&R.targetCount(999999,geometry)===10240&&R.targetCount(null,geometry)===null,'expert counts clamp without conflating zero and automatic');
 assert.throws(()=>R.create({}),TypeError);checks++;
 let f=fixture(),opener=f.doc.activeElement;
 f.api.openKV(opener);ok(f.api.element.open&&f.find('[data-percent]').textContent==='75%','KV dialog displays current-chat usage');
 ok(f.find('[data-used]').textContent.includes('750')&&f.find('[data-remaining]').textContent.includes('250'),'used and available token counts are explicit');
 f.find('[data-action]').click();await tick();
 ok(f.calls.length===1&&f.calls[0].model==='model-a'&&f.calls[0].signal instanceof AbortSignal,'manual compaction delegates the owned model and cancellation signal');
 ok(f.find('[data-percent]').textContent==='25%'&&f.find('.resource-dialog__status').textContent.includes('750'),'successful compaction updates the pie and result');
 ok(f.find('.resource-dialog__summary').hidden===false&&f.find('.resource-dialog__summary').querySelector('div').textContent==='Remember the decision.','summary is available as plain text');
 f.api.close();ok(f.doc.activeElement===opener,'closing restores the original trigger focus');
 f.state.busy=true;f.api.openKV(opener);ok(f.find('[data-action]').disabled,'busy inference cannot start another compaction');f.api.close();
 f.state.busy=false;f.api.openPlacement(opener);
 const range=f.find('[data-expert-range]');
 ok(!range.disabled&&range.value==='70'&&f.find('[data-action]').disabled,'an old API leaves the measured position immediately adjustable');
 ok(!f.api.element.innerHTML.includes('type="radio"')&&!f.api.element.innerHTML.includes('type="number"'),'placement has no mode radios or numeric target');
 range.value='0';range.emit('input');
 f.api.refresh();ok(range.value==='0','live metrics do not overwrite an edited target');
 f.find('[data-action]').click();await tick();ok(f.calls.at(-1).gpuPercent===0,'zero remains an explicit CPU-only request on old APIs');
 ok(f.find('[data-expert-share]').textContent==='Experts: VRAM 65% · RAM 35%','the dialog retains only the actual placement shares');
 f.find('[data-reset-placement]').click();await tick();ok(f.calls.at(-1).gpuPercent===null,'reset clears an existing custom target');
 f.api.close();
 f.state.placement.legacyBudgetGiB=3.5;f.api.openPlacement();
 ok(!f.find('[data-reset-placement]').hidden&&f.find('[data-action]').disabled,'an existing legacy limit can be reset without automatically rewriting it');
 f.api.destroy();
 let resolveReload,args;
 f=fixture({onPlacement:input=>{args=input;return new Promise(resolve=>{resolveReload=resolve;});}});f.api.openPlacement();
 f.find('[data-expert-range]').value='100';f.find('[data-expert-range]').emit('input');f.find('[data-action]').click();
 ok(args.gpuPercent===100&&f.find('[data-close]').disabled&&f.find('[data-dismiss]').disabled,'model reload holds the dialog and preserves a 100 percent request');
 ok(f.api.close()===false&&f.api.element.emit('cancel').defaultPrevented&&f.api.element.open,'Escape and programmatic close cannot orphan an in-flight reload');
 args.onProgress('Reading model weights');f.api.refresh();ok(f.find('.resource-dialog__status').textContent==='Reading model weights','polling preserves detailed reload progress');
 resolveReload();await tick();ok(!f.find('[data-close]').disabled,'reload completion releases the dialog');f.api.destroy();
 let compactArgs;
 f=fixture({onCompact:input=>{compactArgs=input;return new Promise((resolve,reject)=>input.signal.addEventListener('abort',()=>reject(new DOMException('cancelled','AbortError'))));}});f.api.openKV();f.find('[data-action]').click();f.find('[data-close]').click();await tick();
 ok(compactArgs.signal.aborted&&f.api.element.open&&f.find('.resource-dialog__status').textContent.includes('stopped'),'Stop cancels compaction while keeping its result dialog visible');
 ok(f.state.kv.used===750,'cancellation never edits resource state');f.api.destroy();
 f=fixture({onCompact:async()=>{throw new Error('Summary failed');}});f.api.openKV();f.find('[data-action]').click();await tick();ok(f.find('.resource-dialog__status').textContent==='Summary failed'&&!f.find('[data-action]').disabled,'failed compaction shows a recoverable error');f.api.destroy();
 let readArgs,resolveRead;
 f=fixture({readKV:input=>{readArgs=input;return new Promise(resolve=>resolveRead=resolve);}});f.api.openKV();ok(f.find('[data-action]').disabled,'current-chat counting finishes before the action is enabled');f.api.close();f.api.openPlacement();resolveRead({used:1,total:10,canCompact:true});await tick();ok(readArgs.signal.aborted&&f.api.element.querySelector('[data-kv]').hidden,'a late count cannot overwrite another dialog');
 f.state.model='model-b';f.api.refresh();ok(f.find('[data-action]').disabled&&f.find('.resource-dialog__reason').textContent.includes('model changed'),'model switches invalidate old resource actions');f.api.destroy();
 ok(f.api.element.isConnected===false,'destroy removes the modal');
 const countCalls=[];
 f=fixture({onPlacement:async args=>{
   countCalls.push(args);f.state.placement.requestedGpuExperts=args.gpuExperts;
   f.state.placement.placementReserveMiB=args.reserveMiB ?? null;
 }});
 const vram={total:24*GiB,used:20*GiB,experts:10*GiB,kv:2*GiB};
 const split=R.expertMemory({...vram,vision:GiB});
 ok(split.vision===GiB&&split.combined===7*GiB&&split.other===null&&split.free===4*GiB,'vision is carved out of other usage only');
 const measured=R.expertMemory({...vram,vision:GiB,engineBytes:17*GiB});
 ok(measured.model===5*GiB&&measured.other===2*GiB&&measured.vision===GiB,
   'engine includes KV and experts but excludes the separate vision worker');
 ok(R.expertMemory({...vram,engineBytes:17*GiB}).other===3*GiB,'standalone process data does not require a vision reading');
 for(const engineBytes of [undefined,null,0,-1,NaN,Infinity,11*GiB,20*GiB]){
  const parts=R.expertMemory({...vram,vision:GiB,engineBytes});
  ok(parts.model===null&&parts.combined===7*GiB&&parts.other===null&&parts.vision===GiB,'out-of-sync or missing engine counter leaves the residual combined');
 }
 for(const vision of [undefined,null,0,-1,NaN,Infinity,9*GiB]){
  const parts=R.expertMemory({...vram,vision});
  ok(parts.vision===null&&parts.combined===8*GiB&&parts.other===null&&parts.experts===10*GiB,'missing or incompatible vision readings do not affect placement');
 }
 Object.assign(f.state.placement,{total:10240,countStep:40,gpu:5120,cpu:5120,gpuPct:50,cpuPct:50,
   requestedGpuExperts:null,totalExpertBytes:20*GiB,minReserveMiB:256,defaultReserveMiB:768,vram});
 f.api.openPlacement();
 const countRange=f.find('[data-expert-range]');
 const left=()=>parseFloat(f.find('[data-expert-scale]').style['--expert-low']);
 const width=()=>parseFloat(f.find('[data-expert-scale]').style['--expert-width']);
 const aligned=()=>Math.abs(parseFloat(f.find('[data-vram-segment="experts"]').style.width)-
   width()*Number(countRange.value)/Number(countRange.max)) < 1e-8;
 const originalWidth=width();
 ok(left()===100*10/24 && f.find('[data-vram-row="other"]').hidden,'missing counters keep combined bytes before experts');
 const display=R.memoryDisplay({});
 for(const markup of [display.track,display.legend]){
  ok(markup.indexOf('="experts"')<markup.indexOf('="free"')&&markup.indexOf('="free"')<markup.indexOf('="other"'),
     'both the legend and bar end with other apps after the adjustable region');
 }
 ok(countRange.max==='7040'&&countRange.step==='40'&&countRange.value==='6760'&&!countRange.disabled&&f.find('[data-action]').disabled,
   'the slider starts at 768 MiB of headroom and its maximum leaves 256 MiB after rounding down to a native step');
 ok(aligned()&&f.find('[data-vram-heading]').textContent==='Estimated GPU memory after applying',
   'the default slider and allocation bar agree even before the first edit');
 const reset = f.find('[data-reset-placement]');
 ok(!reset.hidden && reset.disabled, 'reset is visible and disabled at the unsaved default');
 countRange.value='0';countRange.emit('input');
 ok(!reset.disabled, 'moving the slider enables reset without saving placement');
 reset.focus();reset.click();await tick();
 ok(countCalls.length===0&&countRange.value==='6760'&&reset.disabled&&f.doc.activeElement===countRange,
   'reset discards a draft locally and restores slider focus and the recommended position');
 ok(f.find('[data-expert-share]').textContent==='Current placement VRAM 50% (10 GiB) · RAM 50%'&&
   f.find('[data-vram-note]').textContent==='Free now 4 GiB · Minimum free 256 MiB'&&
   f.find('[data-expert-target]').textContent==='About 13.2 GiB','current usage and shares are separate from the allocation target');
 ok(aligned()&&f.find('[data-vram-value="experts"]').textContent==='13.2 GiB'&&f.find('[data-vram-value="free"]').textContent==='816 MiB'&&
   f.find('[data-vram-value="combined"]').textContent==='8 GiB','local reset keeps the bar on the recommended target');
 vram.vision=GiB;f.api.refresh();
 ok(f.find('[data-vram-value="combined"]').textContent==='7 GiB'&&f.find('[data-vram-value="vision"]').textContent==='1 GiB'&&
   countRange.max==='7040'&&countRange.value==='6760','separating the image encoder keeps the same Expert range');
 vram.engineBytes=17*GiB;f.api.refresh();
 ok(left()===100*8/24&&width()===originalWidth&&f.find('[data-vram-row="combined"]').hidden,
   'the slider starts after model, KV and vision, and excludes other apps');
 ok(f.find('[data-vram-value="model"]').textContent==='5 GiB'&&f.find('[data-vram-value="other"]').textContent==='2 GiB'&&
   countRange.max==='7040'&&countRange.value==='6760','the engine split must not move the slider');
 countRange.value='99999';countRange.emit('input');f.api.refresh();
 ok(countRange.value==='7040'&&f.find('[data-vram-heading]').textContent==='Estimated GPU memory after applying'&&
   f.find('[data-vram-value="free"]').textContent==='256 MiB'&&countRange.attributes['aria-valuetext'].includes('256 MiB remaining'),
   'moving the slider previews the adjusted allocation and clamps its remaining VRAM');
 ok(f.find('[data-vram-value="vision"]').textContent==='1 GiB','vision usage stays fixed when previewing');
 ok(f.find('[data-vram-value="model"]').textContent==='5 GiB','the workspace stays fixed in the preview');
 ok(f.find('[data-vram-value="other"]').textContent==='2 GiB'&&left()===100*8/24,'the preview never consumes other apps');
 delete vram.engineBytes;f.api.refresh();
 ok(left()===100*10/24&&width()===originalWidth&&f.find('[data-vram-row="other"]').hidden,
   'a missing engine measurement restores the combined fixed area');
 ok(f.find('[data-vram-row="model"]').hidden&&f.find('[data-vram-value="combined"]').textContent==='7 GiB',
   'the previous process split disappears on a missing sample');
 delete vram.vision;
 f.find('[data-action]').click();await tick();
 ok(countCalls.at(-1).gpuExperts===7040&&countCalls.at(-1).reserveMiB===256&&!Object.hasOwn(countCalls.at(-1),'gpuPercent'),
   'Apply sends a legal count plus the supported reserve');
 ok(aligned()&&f.find('[data-vram-value="free"]').textContent==='256 MiB'&&
   f.find('[data-expert-share]').textContent.includes('(10 GiB)'), 'a saved request can exceed actual residency after a reload');
 countRange.value='0';countRange.emit('input');f.find('[data-action]').click();await tick();
 ok(countCalls.at(-1).gpuExperts===0&&countCalls.at(-1).reserveMiB===256,'the left endpoint places zero experts on VRAM');
 reset.focus();reset.click();await tick();
 ok(countCalls.at(-1).gpuExperts===null&&countCalls.at(-1).reserveMiB===undefined&&countRange.value==='6760',
   'reset drops the user reserve and returns the slider to the recommended position');
 ok(!reset.hidden&&reset.disabled&&f.doc.activeElement===f.find('[data-close]'),
   'after saving a reset, the button stays visible and focus moves to Close');
 f.state.placement.vram={...vram,expertsEstimated:true};f.api.refresh();
 ok(aligned()&&f.find('[data-vram-value="experts"]').textContent==='≈13.2 GiB'&&
   f.find('[data-expert-share]').textContent.includes('(≈10 GiB)')&&f.find('[data-vram-value="combined"]').textContent==='≈8 GiB',
   'an estimated current reading remains distinct from the restored allocation target');
 f.state.placement.vram={...vram,kv:undefined};f.api.refresh();
 ok(f.find('[data-vram-row="kv"]').hidden&&f.find('[data-vram-value="combined"]').textContent==='10 GiB',
   'unknown KV is not shown as zero and stays in other usage');
 f.state.placement.vram=undefined;f.api.refresh();
 ok(!countRange.disabled&&countRange.value==='5120'&&f.find('[data-expert-target]').textContent==='–',
   'unavailable memory leaves the measured placement usable without inventing a byte estimate');
 f.api.destroy();
 // A dialog opened before topology is known must obey a newly fixed policy,
 // even if an earlier managed endpoint read returns editable discrete data.
 let completePlacementRead;
 f=fixture({readPlacement:()=>new Promise(resolve=>completePlacementRead=resolve)});f.api.openPlacement();
 f.state.placement={fixed:true,gpuPct:100,cpuPct:0,adjustable:false,reason:'Fixed GPU execution uses shared system RAM.'};f.api.refresh();
 completePlacementRead({gpuPct:65,cpuPct:35,requestedGpuPercent:20,adjustable:true,total:10240,countStep:40});await tick();
 ok(f.find('[data-gpu-actual]').textContent==='100%'&&f.find('[data-cpu-actual]').textContent==='0%','live UMA policy overrides cached managed endpoint percentages and counts');
 ok(f.find('[data-fixed-label]').textContent==='Fixed execution policy'&&f.find('#'+f.api.element.attributes['aria-describedby']).textContent===f.state.placement.reason,'read-only direct dialog explains the fixed policy');
 ok(f.find('[data-expert-controls]').hidden&&f.find('[data-action]').hidden&&f.find('[data-action]').disabled,'direct UMA dialog has no reload or placement controls');
 f.find('[data-expert-range]').value='0';f.find('[data-expert-range]').emit('input');f.find('[data-action]').click();await tick();
 ok(f.calls.length===0&&f.find('[data-expert-range]').disabled,'synthetic changes in a read-only dialog cannot call the placement mutation');
 f.api.close();f.api.openKV();
 ok(!f.find('[data-action]').hidden&&!f.find('[data-action]').disabled,'returning to KV restores its independent supported action');f.api.destroy();
 let applyMemory;
 f=fixture({onIntelMemory: input => {
  f.calls.push(input);
  return new Promise(resolve => {applyMemory = () => {f.state.intelMemory.gib=input.gib; resolve();};});
 }});
 f.state.intelMemory={supported:true,gib:4,loaded:false,allocation:sharedBudget};
 f.api.openIntelMemory();
 const intelRange=f.find('[data-intel-memory-range]');
 ok(!f.find('[data-intel-memory]').hidden&&f.find('[data-placement]').hidden,'Intel opens only the TinyStrata memory section');
 ok(f.find('.resource-dialog__model').hidden&&f.find('[data-dismiss]').hidden,'the allocation dialog hides the backend label and duplicate close action');
 ok(f.find('#'+f.api.element.attributes['aria-describedby']).textContent.includes('longer conversations'),'the dialog explains how memory affects conversation length');
 ok(intelRange.value===String(14*GiB)&&!intelRange.disabled&&f.find('[data-action]').disabled,'the saved choice starts at 14 GB');
 ok(f.find('[data-intel-memory-total]').textContent==='/ 18 GB total'&&f.find('[data-allocation-min]').textContent==='13 GB fixed'&&
    f.find('[data-allocation-max]').textContent==='17 GB max'&&parseFloat(f.find('[data-allocation-scale]').style['--allocation-low'])===100*13/18,
    'the denominator, fixed section, and range reflect the same budget');
 intelRange.emit('keydown',{key:'ArrowLeft'});
 ok(f.find('[data-intel-memory-value]').textContent==='13 GB'&&!f.find('[data-action]').disabled,'left arrow moves to the fixed portion boundary');
 intelRange.emit('keydown',{key:'ArrowRight'});
 ok(f.find('[data-action]').disabled,'returning to the saved allocation disables Apply');
 intelRange.value=String(16.9*GiB);intelRange.emit('input');
 ok(intelRange.attributes['aria-valuetext']==='17 GB','pointer movement snaps to a supported allocation');
 f.find('[data-action]').click();
 ok(f.calls.at(-1).gib===1&&f.api.close()===false,'giving TinyStrata 17 GB sends the corresponding 1 GB reserve');
 applyMemory();await tick();
 ok(intelRange.value===String(17*GiB)&&f.find('[data-action]').disabled,'Intel retains the confirmed allocation after Apply');
 f.api.close();f.state.intelMemory.allocation={...sharedBudget,gpu_limit_bytes:12*GiB};f.api.openIntelMemory();
 ok(intelRange.disabled&&f.find('[data-intel-memory-value]').textContent==='12 GB','an already saturated allocation cannot be adjusted');
 f.api.close();f.state.intelMemory.supported=false;f.api.openIntelMemory();
 ok(intelRange.disabled&&f.find('[data-action]').disabled,'an older Intel runtime keeps its memory control unavailable');
 f.api.close();f.api.openKV();
 ok(!f.find('.resource-dialog__model').hidden&&!f.find('[data-dismiss]').hidden,'the context dialog restores its model name and dismiss control');
 f.api.destroy();
 f=fixture({readIntelMemory:async()=>{throw Error('Internal SYCL initialization trace');}});
 f.state.intelMemory={supported:true,gib:4,loaded:true};
 f.api.openIntelMemory();await tick();
 ok(!f.find('.resource-dialog__status').textContent.includes('SYCL')&&f.find('.resource-dialog__status').textContent.includes("Couldn't read"),'the Windows memory dialog replaces technical errors with instructions');
 ok(f.find('[data-intel-memory-range]').disabled,'a failed read cannot reuse an earlier editable state');
 f.api.destroy();
 await contextLimitChecks();
 await chunkChecks();
 await resourcePolicyChecks();
 console.log(`PASS ${checks} resource dialog checks`);
}
main().catch(error=>{console.error(error);process.exitCode=1;});
