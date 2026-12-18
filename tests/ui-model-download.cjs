'use strict';
// Run: node tests/ui-model-download.cjs
// DOM, timers, storage and model requests are simulated. No API/GPU is started.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert'),path=require('node:path');
const webDirectory=path.join(__dirname,'..','ui','web');
const localeDirectory=path.join(webDirectory,'locales');
const source=fs.readFileSync(path.join(webDirectory,'app.js'),'utf8');
const sectionStart=source.indexOf('let modelCatalog ='),sectionEnd=source.indexOf('$("composer-effort").onchange');
assert(sectionStart>=0&&sectionEnd>sectionStart,'Model controls section not found in app.js');
const snippet=source.slice(sectionStart,sectionEnd);
const preferences=source.slice(source.indexOf('const DEFAULTS ='),source.indexOf('let globalTools ='));
const activeModel=source.slice(source.indexOf('function runtimeModelId()'),source.indexOf('function runtimeDateContext()'));
const healthFunction=source.slice(source.indexOf('async function loadHealth()'),source.indexOf('// ------------------------------------------------------------------ Monitor'));
const visionFunction=source.slice(source.indexOf('function visionTurnedOff()'),source.indexOf('function apiMessages('));
const IDS=['qwen3.6-35b-a3b','gemma-4-26b-a4b-it','lfm2.5-24b-a2b','clover-35b-a3b-preview','tiel-coder-35b-a3b','inkling-2-mini'];
const QWEN4='qwen4-35b-a3b';
let checks=0;
function ok(value,label){assert(value,label);checks++;}
function fixture(saved=[]){
 const elements=new Map(),calls=[],toasts=[],timers=new Map(),storage={'model-downloads':saved};let tid=0;
 class Element {
  constructor(tag='div'){this.tagName=tag.toUpperCase();this.children=[];this.parentNode=null;this.dataset={};this.style={};this.attributes={};this.hidden=false;this.disabled=false;this.value='';this._text='';this.open=false;this.writes=0;}
  get options(){return this.children.filter(n=>n.tagName==='OPTION');}
  set options(rows){this.children=rows;}
  get textContent(){return this._text+this.children.map(n=>n.textContent||'').join('');}
  set textContent(value){this._text=String(value);this.children=[];}
  set innerHTML(value){
   this.children=[];const stack=[this];
   for(const token of value.matchAll(/<([^>]+)>|([^<]+)/g)){
    if(token[2]){stack.at(-1)._text+=token[2];continue;}
    if(token[1][0]==='/'){stack.pop();continue;}
    const tag=/^([\w-]+)/.exec(token[1]);if(!tag)continue;
    const child=new Element(tag[1]);
    for(const attr of token[1].matchAll(/([\w-]+)(?:="([^"]*)")?/g))if(attr.index>0)child.setAttribute(attr[1],attr[2]??'');
    stack.at(-1).appendChild(child);if(!token[1].endsWith('/')&&!['INPUT','BR','IMG'].includes(child.tagName))stack.push(child);
   }
  }
  appendChild(node){if(node.parentNode)node.remove();this.children.push(node);node.parentNode=this;return node;}
  contains(node){return this===node||this.children.some(child=>child.contains(node));}
  insertBefore(node,next){if(node.parentNode)node.remove();const at=next?this.children.indexOf(next):-1;this.children.splice(at<0?this.children.length:at,0,node);node.parentNode=this;return node;}
  remove(){if(this.parentNode){this.parentNode.children.splice(this.parentNode.children.indexOf(this),1);this.parentNode=null;}}
  setAttribute(k,v){this.attributes[k]=String(v);this.writes++;if(k==='class')this.className=String(v);if(k==='hidden')this.hidden=true;}
  getAttribute(k){return Object.hasOwn(this.attributes,k)?this.attributes[k]:null;}
  removeAttribute(k){delete this.attributes[k];if(k==='value')this.value=undefined;}
  querySelector(selector){return this.querySelectorAll(selector)[0]||null;}
  querySelectorAll(selector){
   const parts=selector.split(' '),leaf=parts.at(-1),matches=n=>leaf.startsWith('.')?(n.className||'').split(' ').includes(leaf.slice(1)):leaf.startsWith('[value=')?n.value===leaf.slice(8,-2):n.tagName===leaf.toUpperCase();
   const all=[];const walk=n=>{for(const c of n.children){if(matches(c))all.push(c);walk(c);}};walk(this);
   if(parts.length===1)return all;
   return all.filter(n=>{let p=n.parentNode;while(p&&p!==this){if((p.className||'').split(' ').includes(parts[0].slice(1)))return true;p=p.parentNode;}return false;});
  }
  showModal(){this.open=true;}close(){this.open=false;}focus(){ctx.document.activeElement=this;}
 }
 function element(id){if(!elements.has(id)){const el=new Element(id==='composer-model'?'select':'div');el.id=id;elements.set(id,el);}return elements.get(id);}
 const body=new Element('body'),view=element('view-chat'),gate=element('chat-model-gate');
 view.appendChild(element('sidebar'));view.appendChild(element('chat-content'));view.appendChild(gate);
 element('chat-content').appendChild(element('input'));gate.appendChild(element('chat-model-gate-open'));
 element('sidebar').inert=element('chat-content').inert=gate.hidden=true;
 const noThinking=new Element('option');noThinking.value='none';element('composer-effort').appendChild(noThinking);
 element('composer-model').value=IDS[0];
 const jobs=Object.fromEntries(IDS.map(model_id=>[model_id,{state:'idle',bytes_downloaded:0,total_bytes:100,progress:0,error:null,can_cancel:false,model_id}]));
 const backend={model:IDS[0],jobs,nextError:null,rejectSwitch:false,rollback:false};
 const ctx={console,Map,Promise,Number,JSON,Array,String,Error,encodeURIComponent,AbortSignal,
  document:{body,activeElement:body,createElement:tag=>new Element(tag)},SPRITE:'web/sprite.svg',
  $:element,health:{status:'ok',model:IDS[0],images:true},healthRequestEpoch:0,healthRequestPath:()=> 'health',
  location:{hash:''},loadShared:async()=>{},renderEmptyChat(){},showTab(){},sharedOn:false,messages:[],attachments:[],busy:null,pending:null,
  sharedSaving:false,sharedLoading:false,toolSettingsSaving:false,modelOp:null,resourceOperation:null,resourceDialogs:null,panel:null,lastMetrics:{live:{state:'idle'}},inflight:false,
  tr:(key,en,values={})=>en.replace(/\{(\w+)\}/g,(_,k)=>values[k]),fmt:(v,d=0)=>Number(v).toFixed(d),
  store:{get:(key,d)=>storage[key]??d,set:(key,value)=>{storage[key]=JSON.parse(JSON.stringify(value));return true;}},
  turnBlocksUnload:()=>ctx.inflight||ctx.busy!==null,pageBusy:()=>ctx.busy!==null||ctx.resourceOperation!==null,
  generatingChat:()=>ctx.busy!==null,parksWhileBusy:()=>false,busyHint:()=> 'Generating reply',
  toast:(...args)=>toasts.push(args),paintLive(){},setPill(){},
  setTimeout:(fn,delay)=>{timers.set(++tid,{fn,delay});return tid;},clearTimeout:id=>timers.delete(id),
  headers:()=>({}),fetch:()=>{throw Error('Real fetch prohibited');},
  loadHealth:async()=>{ctx.health.model=backend.model;return true;},
  setBusy:()=>{},backend,calls,storage};
 vm.createContext(ctx);vm.runInContext(fs.readFileSync(path.join(webDirectory,'model-library.js'),'utf8'),ctx);
 vm.runInContext(fs.readFileSync(path.join(webDirectory,'thinking-controls.js'),'utf8'),ctx);
 vm.runInContext(fs.readFileSync(path.join(webDirectory,'model-preferences.js'),'utf8'),ctx);
 vm.runInContext(activeModel+preferences+visionFunction+snippet,ctx);
 vm.runInContext(`modelCatalog=${JSON.stringify(IDS.map((id,i)=>({id,installed:i===0,active:i===0,management:{source:'managed',can_delete:false,can_download:i!==0,complete:i===0,disk_bytes:i===0?1000000000:0,deletable_bytes:i===0?1000000000:0,reclaimable_bytes:i===0?1000000000:0,download_bytes:2000000000}})))};
 modelSwitchAvailable=modelCatalogChecked=true;
 const productionRefresh=refreshModelCatalog;
 refreshModelCatalog=async()=>{syncComposerControls();renderModelLibrary();};
 modelControl=async(path,options={})=>{
   const method=options.method||'GET',body=options.body?JSON.parse(options.body):null;
   calls.push({path,method,body});
   if(backend.nextError){const e=backend.nextError;backend.nextError=null;throw e;}
   if(path==='v1/model/switch'){
     if(method==='POST'){
       if(backend.rejectSwitch){const e=new Error('busy');e.status=409;throw e;}
       backend.target=body.model;
       if(!backend.rollback)backend.model=body.model;
       return {state:'ready',switching:false,model:backend.model,target:body.model};
     }
     return {state:backend.rollback?'error':'ready',switching:false,model:backend.model,target:backend.target,error:backend.rollback?(backend.switchError||'activation failed'):null,rolled_back:backend.rollback};
   }
   if(path==='v1/model/delete'){const row=modelCatalog.find(row=>row.id===body.model);row.installed=false;row.management.complete=false;row.management.disk_bytes=0;row.management.deletable_bytes=0;row.management.reclaimable_bytes=0;row.management.can_delete=false;row.management.can_download=true;return {model_id:body.model,deleted_bytes:1000000000,retained_shared_bytes:0,catalog:JSON.parse(JSON.stringify(modelCatalog))};}
   const target=body?body.model:decodeURIComponent(path.split('?model=')[1]);
   const job=backend.jobs[target];
   if(!job)throw new Error('Unexpected target');
   if(method==='POST'&&path==='v1/model/download')Object.assign(job,{state:'downloading',can_cancel:true,error:null});
   return JSON.parse(JSON.stringify(job));
 };
 globalThis.test={flows:modelDownloads,open:openModelDownload,start:startModelDownload,cancel:cancelModelDownload,
  poll:pollModelDownload,status:acceptDownloadStatus,render:renderModelDownload,recover:recoverModelDownloads,
  controls:syncComposerControls,dismiss:dismissModelDownload,switch:requestModelSwitch,pollSwitch:pollModelSwitch,
  state:()=>({switching:modelSwitching,dialogTarget:modelDownloadDialogTarget,target:modelSwitchTarget}),
  library:renderModelLibrary,openDelete:openModelDelete,delete:deleteModel,dismissDelete:dismissModelDelete,catalog:()=>modelCatalog,refresh:productionRefresh,useProductionRefresh:()=>{refreshModelCatalog=productionRefresh;},
  ready:activeModelNeedsDownload,setCatalog:(rows,available=true)=>{modelCatalog=rows;modelSwitchAvailable=available;},
  install:(id,complete=true)=>{const row=modelCatalog.find(row=>row.id===id);row.installed=true;row.management.complete=complete;row.management.can_download=!complete;row.management.can_delete=true;row.management.disk_bytes=row.management.deletable_bytes=row.management.reclaimable_bytes=1000000000;}};`,ctx);
 return {ctx,element,backend,calls,toasts,timers,storage,t:ctx.test,
  useProductionHealth:()=>vm.runInContext(healthFunction,ctx)};
}

const posts=(f,path)=>f.calls.filter(c=>c.method==='POST'&&c.path===path);
const drain=()=>new Promise(resolve=>setImmediate(resolve));
const catalogSnapshot=(f,active)=>JSON.parse(JSON.stringify(f.t.catalog())).map(row=>({...row,active:row.id===active,
 management:{...row.management,can_delete:row.installed&&row.id!==active,delete_reason:row.id===active?'active':null}}));
const healthResponse=model=>({ok:true,json:async()=>({status:'ok',model,images:true})});
function externalSwitchFixture(){
 const f=fixture();f.t.install(IDS[1]);f.t.install(IDS[3]);f.ctx.health.model=f.backend.model=IDS[3];
 f.t.setCatalog(catalogSnapshot(f,IDS[3]));f.t.useProductionRefresh();f.useProductionHealth();
 f.ctx.fetch=async()=>healthResponse(f.backend.model);
 const original=f.ctx.modelControl;
 f.ctx.modelControl=(path,options)=>path==='v1/models'?Promise.resolve({data:catalogSnapshot(f,f.backend.model)}):original(path,options);
 return f;
}
function assertExternalSelection(f,model,label){
 f.t.library();const rows=f.element('model-library-list')._modelRows;
 ok(f.element('composer-model').value===model,label+': picker follows authoritative health');
 ok([...rows.values()].filter(row=>row.el.dataset.active==='true').length===1&&rows.get(model).el.dataset.active==='true',label+': exactly one model is in use');
 ok(rows.get(model).remove.disabled,label+': active model delete stays locked');
 ok(!rows.get(IDS[3]).remove.disabled&&rows.get(IDS[3]).status.textContent==='Downloaded',label+': old Clover is eligible and no longer in use');
 ok(posts(f,'v1/model/switch').length===0,label+': synchronization never posts a model switch');
}
async function pausedVisionControls(){
 const f=externalSwitchFixture(),{ctx,element,t}=f;
 const model=ctx.health.model;
 const images=element('s-images'),note=element('s-images-note');
 Object.assign(ctx.health,{images:false,vision_supported:true,vision_enabled:false});
 let paused=true;
 ctx.modelControl=async path=>{
  assert.equal(path,'v1/models');
  const data=catalogSnapshot(f,model);
  data.find(row=>row.active).vision={supported:true,enabled:!paused,paused_reason:paused?'low_vram':null};
  return {data};
 };
 ctx.fetch=async()=>({ok:true,json:async()=>({status:'ok',model,images:!paused,vision_supported:true,
  vision_enabled:!paused,vision_paused_reason:paused?'low_vram':null})});
 t.controls();
 ok(!images.disabled&&note.hidden,'manual image OFF can still be reversed');
 await t.refresh();
 ok(images.disabled&&!images.checked&&!element('s-images-toggle').hidden,'paused vision remains visible but disabled');
 ok(!note.hidden&&note.textContent.includes('VRAM不足')&&images.getAttribute('aria-describedby')===note.id,
    'the low-memory reason is visible even when only the pause reason changed');
 ctx.health.backend='sycl';t.controls();
 ok(note.textContent.includes('Free up memory')&&note.textContent.includes('reload the model')&&images.disabled,
    'shared memory recovery instructions are visible for Intel');
 delete ctx.health.backend;
 images.checked=true;await images.onchange();
 ok(!images.checked&&f.calls.length===0,'a disabled image toggle never writes model settings');
 const img={url:'data:image/png;base64,AAAA',kind:'image'};
 ctx.messages.push({role:'assistant',tools:[{vision:true,images:[img]}]});
 ctx.attachments.push(img);t.controls();
 ok(note.textContent.includes('履歴の画像は送信しません')&&note.textContent.includes('添付画像を外し'),
    'history and draft handling are disclosed');
 ok(element('send-btn').disabled&&!ctx.canUseModelImages([],ctx.attachments)&&ctx.attachments[0]===img,
    'image draft is retained but cannot be submitted');
 ctx.attachments.pop();t.controls();
 ok(!element('send-btn').disabled&&!element('input').disabled&&ctx.canUseModelImages(),'text chat can continue');
 paused=false;await t.refresh();
 ok(note.hidden&&images.checked&&!images.disabled&&ctx.canUseModelImages([],[img]),'same-model recovery restores image input');
}
async function externalSwitchRegressions(){
 let f=externalSwitchFixture();f.backend.model=IDS[1];await f.t.refresh();await drain();
 assertExternalSelection(f,IDS[1],'external API switch');

 f=externalSwitchFixture();const before=catalogSnapshot(f,IDS[3]),original=f.ctx.modelControl;let resolveCatalog,reads=0;
 f.ctx.modelControl=(path,options)=>path==='v1/models'&&++reads===1?new Promise(resolve=>{resolveCatalog=resolve;}):original(path,options);
 const oldCatalog=f.t.refresh();f.backend.model=IDS[1];await f.ctx.loadHealth();
 f.t.library();let rows=f.element('model-library-list')._modelRows;
 ok([...rows.values()].filter(row=>row.el.dataset.active==='true').length===1&&rows.get(IDS[1]).el.dataset.active==='true','health crossing an old catalog cannot label two models in use');
 ok(rows.get(IDS[3]).remove.disabled&&rows.get(IDS[3]).remove.title==='Updating model status…','stale catalog delete stays conservative with a distinct synchronization reason');
 resolveCatalog({data:before});await oldCatalog;await drain();
 assertExternalSelection(f,IDS[1],'delayed pre-switch catalog');
 ok(reads===2,'health change invalidates an in-flight catalog and queues one fresh read');

 f=externalSwitchFixture();let resolveOldHealth,healthReads=0;
 f.ctx.fetch=()=>++healthReads===1?new Promise(resolve=>{resolveOldHealth=resolve;}):Promise.resolve(healthResponse(f.backend.model));
 const oldHealth=f.ctx.loadHealth();f.backend.model=IDS[1];await f.ctx.loadHealth();
 resolveOldHealth(healthResponse(IDS[3]));await oldHealth;await drain();
 ok(f.ctx.health.model===IDS[1],'older overlapping health response cannot restore the previous model');
 assertExternalSelection(f,IDS[1],'delayed pre-switch health');

 f=externalSwitchFixture();f.backend.model=IDS[1];let resolveSyncHealth,requests=0;
 f.ctx.fetch=()=>++requests===1?new Promise(resolve=>{resolveSyncHealth=resolve;}):Promise.resolve(healthResponse(f.backend.model));
 const waitingRefresh=f.t.refresh();await drain();
 f.backend.model=IDS[0];await f.ctx.loadHealth();resolveSyncHealth(healthResponse(IDS[1]));await waitingRefresh;await drain();
 assertExternalSelection(f,IDS[0],'model changes during catalog health reconciliation');
 ok(f.t.catalog().find(row=>row.active).id===IDS[0],'catalog is revalidated after awaiting health and cannot overwrite a newer switch snapshot');
}
function healthFixture({controlled=false,registration=null}={}){
 const start=source.indexOf('let health ='),end=source.indexOf('// ------------------------------------------------------------------ Monitor',start);
 assert(start>=0&&end>start,'Health controls section not found in app.js');
 const paths=[],elements=new Map();let updates=0;
 const context={URL,Date:{now:()=>12345},location:{origin:'http://127.0.0.1:3000',hash:''},
  navigator:{},sharedOn:true,activateModelSettings(){},settings:{webSearch:true},loadShared:async()=>{},syncComposerControls(){},showTab(){},setTimeout(){},
  $:(id)=>{if(!elements.has(id))elements.set(id,{});return elements.get(id);},
  tr:(_key,en,values={})=>en.replace(/\{(\w+)\}/g,(_,key)=>values[key]),
  fetch:async(path,options)=>{
   paths.push({path,options});
   // Reproduce the old cache-first worker: bare health is stale even though
   // the native switch succeeded. A new query URL reaches authoritative data.
   return {ok:true,json:async()=>({status:'ok',model:path==='health'?IDS[0]:IDS[1],images:true})};
  }};
 if(controlled)context.navigator.serviceWorker={controller:{},getRegistration:async()=>registration};
 if(registration)registration.update=async()=>{updates++;};
 vm.createContext(context);vm.runInContext(source.slice(start,end),context);
 context.currentHealth=vm.runInContext('()=>health',context);
 return {context,paths,updates:()=>updates};
}
async function workerRegressions(){
 let f=healthFixture();
 ok(f.context.healthRequestPath()==='health','uncontrolled health keeps ordinary same-origin path');
 const origin='http://127.0.0.1:3000';
 const registration={scope:origin+'/',active:{scriptURL:origin+'/sw.js'}};
 f=healthFixture({controlled:true,registration});await drain();
 const first=f.context.healthRequestPath(),second=f.context.healthRequestPath();
 ok(first.startsWith('health?_fresh=')&&first!==second,'old service-worker control gets a unique health URL even at the same timestamp');
 ok(await f.context.loadHealth(),'health can update all model-dependent UI on a forced refresh');
 ok(f.context.currentHealth().model===IDS[1],'stale cached Qwen health cannot report a failed successful Gemma switch');
 ok(f.paths[0].options.cache==='no-store'&&f.paths[0].path.startsWith('health?_fresh='),'loadHealth actually uses the nonce path and no-store');
 ok(f.updates()===1,'same-origin root sw.js registration is updated for retirement');
 f.context.navigator.serviceWorker.controller=null;
 ok(f.context.healthRequestPath()==='health','health nonce is unnecessary once worker control ends');
 for(const other of [
  {scope:origin+'/another-app/',active:{scriptURL:origin+'/sw.js'}},
  {scope:origin+'/',active:{scriptURL:origin+'/other-worker.js'}},
  {scope:origin+'/',active:{scriptURL:'https://example.invalid/sw.js'}},
  {scope:origin+'/',active:null}
 ]){
  const untouched=healthFixture({controlled:true,registration:other});await drain();
  ok(untouched.updates()===0,'unrelated worker registration is untouched');
 }
 const events=new Map(),sequence=[];
 const worker={self:{addEventListener:(name,fn)=>events.set(name,fn),
  skipWaiting:async()=>{sequence.push('skipWaiting');},
  clients:{claim:async()=>{sequence.push('claim');}},
  registration:{unregister:async()=>{sequence.push('unregister');}}}};
 vm.createContext(worker);vm.runInContext(fs.readFileSync(path.join(webDirectory,'sw.js'),'utf8'),worker);
 await events.get('install')();let activation;
 events.get('activate')({waitUntil:task=>{activation=task;}});await activation;
 ok(sequence.join(',')==='skipWaiting,claim,unregister','retirement worker activates, claims old pages, then unregisters itself');
 ok(!events.has('fetch'),'retirement worker cannot continue returning cached health responses');
}
async function backgroundTransferRegressions(){
 let f=fixture();f.t.install(IDS[1]);f.t.install(IDS[4]);
 const reply={msg:{content:'already streaming'}};f.ctx.busy=reply;
 await f.t.open(IDS[3]);const flow=f.t.flows.get(IDS[3]);await f.t.start(flow);f.t.dismiss();
 ok(posts(f,'v1/model/download').length===1&&flow.stage==='downloading'&&f.ctx.busy===reply,'a background download can start without cancelling a streaming reply');
 f.t.controls();
 ok(f.element('composer-model').disabled&&f.element('send-btn').disabled,'a reply still locks model changes and sending according to the existing busy policy');
 f.ctx.busy=null;f.t.controls();
 ok(!f.element('input').disabled&&!f.element('send-btn').disabled&&!f.element('composer-model').disabled,'finishing a reply immediately unlocks chat and installed models while the transfer continues');
 // A server may serialize new file jobs. That eligibility must not become an
 // inference lock for a different already-complete model.
 for(const row of f.t.catalog())row.management.can_download=false;
 for(const stage of ['downloading','verifying','loading','recovering','cancelling']){
  flow.stage=stage;flow.cancelRequested=stage==='cancelling';f.t.controls();f.t.library();
  ok(!f.element('input').disabled&&!f.element('send-btn').disabled&&!f.element('composer-model').disabled,'background '+stage+' does not lock another complete model');
  ok(!f.element('composer-model').options.some(o=>o.value===IDS[3]),'incomplete transfer target stays out of the picker during '+stage);
  const target=f.element('model-library-list')._modelRows.get(IDS[3]);
  ok(target.remove.disabled,'transferring model cannot be deleted during '+stage);
 }
 flow.stage='downloading';flow.cancelRequested=false;flow.requestBusy=true;f.t.controls();
 ok(!f.element('input').disabled&&!f.element('composer-model').disabled,'an in-flight transfer request does not lock another complete model');
 flow.requestBusy=false;f.element('composer-model').value=IDS[4];await f.element('composer-model').onchange();await drain();f.t.controls();
 ok(posts(f,'v1/model/switch').length===1&&f.ctx.health.model===IDS[4]&&!f.t.state().switching,'another complete model can be selected while downloading');
 ok(flow.stage==='downloading'&&posts(f,'v1/model/download').length===1,'switching an installed model neither restarts nor interrupts the transfer');
 f.t.install(IDS[3]);await f.t.status(flow,{...f.backend.jobs[IDS[3]],state:'ready',can_cancel:false,progress:1});
 ok(f.ctx.health.model===IDS[4]&&posts(f,'v1/model/switch').length===1,'download completion preserves the model selected during the transfer');
 ok(f.element('composer-model').options.some(o=>o.value===IDS[3])&&!f.element('input').disabled,'completed model joins the picker without blocking the active chat');

 f=fixture();await f.t.open(IDS[1]);const cancelled=f.t.flows.get(IDS[1]);await f.t.start(cancelled);f.t.dismiss();
 f.ctx.busy=reply;await f.t.cancel(cancelled);
 ok(posts(f,'v1/model/download/cancel').length===1&&f.ctx.busy===reply&&f.ctx.health.model===IDS[0],'cancelling a transfer leaves an active reply and model intact');
 await f.t.status(cancelled,{...f.backend.jobs[IDS[1]],state:'cancelled',can_cancel:false});f.ctx.busy=null;f.t.controls();
 ok(!f.element('input').disabled&&!f.element('send-btn').disabled&&!f.element('composer-model').disabled,'cancelled download leaves the complete active model usable');

 f=fixture();f.t.install(IDS[1]);await f.t.open(IDS[3]);await f.t.start(f.t.flows.get(IDS[3]));f.t.dismiss();
 const original=f.ctx.modelControl;let finishSwitch;
 f.ctx.modelControl=(path,options={})=>path==='v1/model/switch'&&options.method==='POST'
  ?new Promise(resolve=>{finishSwitch=()=>resolve(original(path,options));}):original(path,options);
 const switching=f.t.switch(IDS[1]);f.t.controls();
 ok(f.t.state().switching&&f.element('input').disabled&&f.element('send-btn').disabled&&f.element('composer-model').disabled,'a real pending switch still locks chat even while a background transfer exists');
 finishSwitch();await switching;await drain();f.t.controls();
 ok(!f.t.state().switching&&!f.element('input').disabled&&f.t.flows.get(IDS[3]).stage==='downloading','switch completion unlocks chat without waiting for the background download');
}
async function transferPermissionRefreshRegressions(){
 const f=fixture();f.t.install(IDS[1]);f.t.useProductionRefresh();let reads=0;
 const base=f.ctx.modelControl;
 f.ctx.modelControl=(path,options)=>{
  if(path!=='v1/models')return base(path,options);
  reads++;
  const filesBusy=Object.values(f.backend.jobs).some(job=>['downloading','verifying','loading'].includes(job.state));
  return Promise.resolve({data:JSON.parse(JSON.stringify(f.t.catalog())).map(row=>({...row,
   management:{...row.management,can_download:!filesBusy&&!row.installed,
    can_delete:!filesBusy&&row.installed&&row.id!==f.backend.model,
    delete_reason:filesBusy?'downloading':row.id===f.backend.model?'active':null}}))});
 };
 await f.t.open(IDS[3]);let flow=f.t.flows.get(IDS[3]);
 ok(reads===0,'idle download confirmation does not refresh unchanged catalog permissions');
 await f.t.start(flow);f.t.dismiss();await drain();
 let rows=f.element('model-library-list')._modelRows;
 ok(reads===1&&rows.get(IDS[1]).remove.disabled&&rows.get(IDS[2]).download.disabled,'starting a transfer refreshes authoritative delete and new-download eligibility once');
 ok(!f.element('input').disabled&&!f.element('send-btn').disabled&&!f.element('composer-model').disabled,'catalog file-job restrictions do not lock chat or complete model selection');
 for(let i=1;i<=10;i++){
  Object.assign(f.backend.jobs[IDS[3]],{bytes_downloaded:i,progress:i/100});await f.t.poll(flow);
 }
 for(const state of ['verifying','loading','downloading']){
  Object.assign(f.backend.jobs[IDS[3]],{state});await f.t.poll(flow);
 }
 ok(reads===1,'byte progress and busy-to-busy file stages do not fetch the catalog every tick');
 await f.t.cancel(flow);
 ok(reads===1,'a cancellation request cannot unlock file operations while the server still reports an active transfer');
 Object.assign(f.backend.jobs[IDS[3]],{state:'cancelled',can_cancel:false});await f.t.poll(flow);await drain();
 rows=f.element('model-library-list')._modelRows;
 ok(reads===2&&!rows.get(IDS[1]).remove.disabled&&!rows.get(IDS[2]).download.disabled,'authoritative cancellation refreshes and releases file controls once');
 await f.t.start(flow);await drain();
 ok(reads===3&&rows.get(IDS[1]).remove.disabled,'resuming a cancelled transfer refreshes busy permissions once');
 f.t.install(IDS[3]);Object.assign(f.backend.jobs[IDS[3]],{state:'ready',can_cancel:false,progress:1});await f.t.poll(flow);await drain();
 ok(reads===4&&!rows.get(IDS[1]).remove.disabled&&f.element('composer-model').options.some(o=>o.value===IDS[3]),'completion retains one catalog refresh and adds the ready model');
 ok(f.ctx.health.model===IDS[0]&&posts(f,'v1/model/switch').length===0,'permission refreshes never switch the active model');
 await f.t.open(IDS[4]);flow=f.t.flows.get(IDS[4]);await f.t.start(flow);await drain();
 ok(reads===5&&rows.get(IDS[1]).remove.disabled,'a subsequent transfer acquires visible file-job restrictions');
 Object.assign(f.backend.jobs[IDS[4]],{state:'error',error:'disk full',can_cancel:false});await f.t.poll(flow);await drain();
 ok(reads===6&&!rows.get(IDS[1]).remove.disabled&&!rows.get(IDS[2]).download.disabled,'terminal download errors refresh and release unrelated file controls');
 ok(flow.stage==='error'&&!f.element('input').disabled&&f.ctx.health.model===IDS[0],'download error stays visible without disabling the complete active model');
}
async function proofreadControls(){
 const f=fixture(),{ctx,element,t,backend}=f;
 const row={id:QWEN4,active:true,installed:true,management:{complete:true,can_download:true,
   proofread_installed:false,proofread_bytes:3349516256}};
 t.setCatalog([row]);Object.assign(ctx.health,{model:QWEN4,backend:'cuda',loaded:true});ctx.activateModelSettings();
 const input=element('s-proofread'),label=element('s-proofread-toggle');
 backend.jobs[QWEN4]={model_id:QWEN4,state:'idle',proofread_only:true,total_bytes:row.management.proofread_bytes};
 t.controls();t.library();
 const buttons=element('model-library-list')._modelRows.get(QWEN4);
 ok(!input.checked&&!label.hidden&&!input.disabled&&!t.ready(),'a missing companion does not block an installed Qwen4');
 ok(!buttons.download.hidden&&!buttons.download.disabled&&buttons.download.textContent==='清書用を追加','only the companion is offered');
 input.checked=true;input.onchange();await drain();
 ok(!input.checked&&element('model-download-dialog').open&&element('model-download-description').textContent.includes('3.35\u00a0GB'),
    'the checkbox requests companion-only confirmation without causing a model switch');
 ok(!f.calls.some(c=>c.method==='POST'),'no transfer until explicitly confirmed');
 const flow=t.flows.get(QWEN4);await t.start(flow);
 ok(posts(f,'v1/model/download').length===1&&!posts(f,'v1/model/switch').length,'reuse ordinary model download with no model switch');
 const controls=[];let release;
 const route=ctx.modelControl;
 ctx.modelControl=async(path,options)=>{
   if(!path.startsWith('v1/proofread/'))return route(path,options);
   controls.push(path);
   ok(JSON.parse(options.body).model===QWEN4,'proofreader control is scoped to Qwen4');
   if(controls.length===1)await new Promise(resolve=>{release=resolve;});
   return {status:'ready'};
 };
 row.management.proofread_installed=true;row.management.can_download=false;
 await t.status(flow,{...backend.jobs[QWEN4],state:'ready'});t.dismiss();await drain();
 ok(input.checked&&!label.hidden&&buttons.download.hidden,'the installed proofreader is on by default');
 for(let i=0;i<20;i++)t.controls();
 input.checked=false;input.onchange();await drain();
 ok(controls.join()==='v1/proofread/load','health polling and rapid toggle do not duplicate or overtake an in-flight load');
 release();await drain();
 ok(controls.at(-1)==='v1/proofread/unload'&&!input.checked&&element('proofread-temperature').hidden,
    'disabling unloads an in-flight CPU model and removes the temperature override');
 ok(f.storage.sampling.modelPreferences[QWEN4].proofread===false&&!Object.hasOwn(f.storage.sampling,'proofread'),'only the Qwen4 preference is saved');
 input.checked=true;input.onchange();await drain();
 ok(controls.at(-1)==='v1/proofread/load'&&!element('proofread-temperature').hidden,'re-enabling warms the assistant');
 for(const state of ['unloaded','unloaded','idle','idle']){ctx.lastMetrics.live.state=state;t.controls();await drain();}
 ok(controls.join()==='v1/proofread/load,v1/proofread/unload,v1/proofread/load,v1/proofread/unload,v1/proofread/load',
    'each unload and reload edge triggers one control request');
 ctx.health.model=IDS[0];t.controls();await drain();
 ok(label.hidden&&controls.at(-1)==='v1/proofread/unload','switching away from Qwen4 releases CPU memory');
 ctx.health.model=QWEN4;ctx.health.backend='sycl';t.controls();await drain();
 ok(label.hidden&&controls.length===6,'Intel never warms the helper, even with stale catalog data');
 ctx.health.backend='cuda';delete row.management.proofread_installed;t.controls();await drain();
 ok(label.hidden&&controls.length===6,'no helper on builds that do not advertise it');
}
(async()=>{
 await proofreadControls();
 await pausedVisionControls();
 const html=fs.readFileSync(path.join(webDirectory,'index.html'),'utf8');
 ok(html.includes('id="tab-btn-models"')&&html.includes('id="view-models"'),'Models has an explicit tab and panel');
 ok(!html.includes('<option value="tiel-coder-35b-a3b">'),'composer no longer embeds uninstalled model options');
 let f=fixture();f.t.controls();f.t.library();
 ok(f.element('composer-model').options.length===1&&f.element('composer-model').options[0].value===IDS[0],'picker contains only downloaded complete models');
 ok(f.element('s-images-toggle').hidden,'models that do not report vision support hide the image control');
 Object.assign(f.ctx.health,{vision_supported:true,vision_enabled:true});f.t.controls();
 ok(!f.element('s-images-toggle').hidden&&f.element('s-images').checked,'the vision control starts checked for the supported model');
 f.ctx.health.vision_enabled=false;f.ctx.attachments.push({kind:'image'});f.t.controls();
 ok(!f.element('s-images').checked&&f.element('send-btn').disabled&&!f.element('input').disabled,'an image draft stays editable while images are off');
 f.ctx.attachments.pop();f.t.controls();ok(!f.element('send-btn').disabled,'removing the image restores text-only sending');
 f.t.install(IDS[4],false);f.t.controls();
 ok(!f.element('composer-model').options.some(o=>o.value===IDS[4]),'main GGUF with missing required assets is excluded');
 f.t.install(IDS[1]);f.t.controls();
 ok(f.element('composer-model').options.some(o=>o.value===IDS[1]),'complete downloaded model joins picker');
 const pickerOption=f.element('composer-model').options[0];f.t.controls();
 ok(f.element('composer-model').options[0]===pickerOption,'unchanged picker options retain identity');
 const list=f.element('model-library-list'),row=list._modelRows.get(IDS[1]),image=row.image,button=row.download;
 button.focus();const sourceWrites=image.writes;
 for(let i=0;i<20;i++)f.t.library();
 ok(list.children.length===IDS.length&&list._modelRows.get(IDS[1])===row,'all model rows retain keyed DOM');
 ok(row.image===image&&image.writes===sourceWrites&&row.download===button&&f.ctx.document.activeElement===button,'catalog polls preserve image src, button and focus');
 ok(image.tagName==='IMG'&&image.getAttribute('alt')===''&&image.getAttribute('aria-hidden')==='true','model images are decorative beside their text names');
 for(const id of IDS){const modelImage=list._modelRows.get(id).image;ok(modelImage.getAttribute('src')===f.ctx.StrataModelLibrary.get(id).iconSrc&&!modelImage.getAttribute('src').includes('#'),'each model renders its local standalone official or generic asset');}
 ok(list._modelRows.get(IDS[0]).remove.disabled&&list._modelRows.get(IDS[0]).status.textContent==='In use','active model clearly disables delete');
 ok(list._modelRows.get(IDS[0]).remove.title==='Switch to another model to delete.'&&list._modelRows.get(IDS[0]).remove.getAttribute('aria-label')==='Delete: Switch to another model to delete.','active delete lock has a concise tooltip and accessible reason');
 const sharedOnly=fixture(),clover=sharedOnly.t.catalog()[3];
 Object.assign(clover.management,{disk_bytes:899283584,shared_bytes:899283584,deletable_bytes:0,reclaimable_bytes:0,can_delete:false,delete_reason:'not_downloaded'});
 sharedOnly.t.library();const cloverRow=sharedOnly.element('model-library-list')._modelRows.get(IDS[3]);
 ok(cloverRow.remove.hidden&&!cloverRow.download.hidden&&!cloverRow.download.disabled,'shared Qwen projector alone leaves missing Clover with Download only');
 Object.assign(clover.management,{disk_bytes:899283592,deletable_bytes:8,can_delete:true,delete_reason:null});sharedOnly.t.library();
 ok(!cloverRow.remove.hidden&&!cloverRow.remove.disabled,'owned partial remains removable even when its bytes cannot be reclaimed through a hardlink');
 Object.assign(clover.management,{can_delete:false,delete_reason:'busy'});sharedOnly.t.library();
 ok(!cloverRow.remove.hidden&&cloverRow.remove.disabled,'owned partial deletion stays visible but locked during an operation');
 Object.assign(clover.management,{disk_bytes:899283584,deletable_bytes:0,can_delete:true,delete_reason:null});sharedOnly.t.library();
 ok(!cloverRow.remove.hidden&&!cloverRow.remove.disabled,'an owned zero-byte partial can still be removed');
 Object.assign(clover.management,{can_delete:false,delete_reason:'not_downloaded'});sharedOnly.t.library();
 ok(cloverRow.remove.hidden&&sharedOnly.element('model-library-list')._modelRows.get(IDS[3])===cloverRow,'removing owned leftovers hides Delete while retaining the shared projector and row');
 const reasons={custom:'Local files are managed outside TinyStrata.',local:'Local files are managed outside TinyStrata.',
  shared:'Required by another model.',unsafe_path:'The file path could not be verified.',busy:'Wait for the current operation to finish.',
  downloading:'Wait for the download to finish.',not_downloaded:'No downloaded files to delete.',active:'Updating model status…',other:'Deletion is unavailable.'};
 for(const [reason,text] of Object.entries(reasons)){
  const blocked=fixture();blocked.t.install(IDS[1]);Object.assign(blocked.t.catalog()[1].management,{can_delete:false,delete_reason:reason});
  blocked.t.library();const row=blocked.element('model-library-list')._modelRows.get(IDS[1]);
  ok(row.remove.disabled&&row.remove.title===text&&row.remove.getAttribute('aria-label')==='Delete: '+text,'disabled deletion explains '+reason+' without an inline warning');
  ok(row.el.dataset.active==='false'&&row.status.textContent==='Downloaded','delete reason '+reason+' does not falsely mark an inactive model in use');
 }
 f.element('composer-model').value=IDS[2];await f.element('composer-model').onchange();
 ok(f.calls.length===0&&!f.element('model-download-dialog').open,'invalid programmatic selection cannot fetch or download');
 f.element('composer-model').value=IDS[4];await f.element('composer-model').onchange();
 ok(f.calls.length===0,'incomplete programmatic selection cannot start loading or transfer');
 const noModels=fixture(),missingRows=JSON.parse(JSON.stringify(noModels.t.catalog()));
 for(const row of missingRows){row.installed=false;row.management.complete=false;row.management.can_download=true;row.management.can_delete=false;row.management.disk_bytes=0;}
 noModels.ctx.health.loaded=false;noModels.t.setCatalog(missingRows);noModels.t.controls();noModels.t.library();
 ok(noModels.element('composer-model').options.length===1&&noModels.element('composer-model').options[0].value===''&&noModels.element('composer-model').disabled,'zero installed models leaves a disabled Select a model placeholder');
 ok(noModels.t.ready()&&noModels.element('input').disabled&&noModels.element('send-btn').disabled&&noModels.element('input').placeholder==='Download a model to chat','known missing active model disables composer with a short placeholder');
 ok(!noModels.element('chat-model-gate').hidden&&noModels.element('chat-content').inert&&noModels.element('sidebar').inert&&noModels.ctx.document.activeElement===noModels.element('chat-model-gate-open'),'known missing models block the chat region and focus the model management action');
 ok(noModels.element('model-library-list')._modelRows.get(IDS[0]).status.textContent==='Not downloaded'&&!noModels.element('model-library-list')._modelRows.get(IDS[0]).download.disabled,'missing active profile is downloadable in Models and is not labelled in use');
 const firstModel=fixture(),firstRows=JSON.parse(JSON.stringify(missingRows));
 firstRows[2].installed=true;firstRows[2].management.complete=true;
 firstModel.t.setCatalog(firstRows);firstModel.t.controls();
 ok(firstModel.element('chat-model-gate').hidden&&!firstModel.element('chat-content').inert&&!firstModel.element('sidebar').inert,'an installed but unloaded model keeps the chat page available');
 ok(firstModel.element('composer-model').value===''&&!firstModel.element('composer-model').disabled,'first downloaded non-active model requires an explicit choice instead of a false auto-selection');
 ok(firstModel.element('composer-model').options.length===2&&firstModel.element('composer-model').options[0].disabled,'single downloaded model remains reachable from a disabled placeholder');
 firstModel.element('composer-model').value=IDS[2];await firstModel.element('composer-model').onchange();
 ok(posts(firstModel,'v1/model/switch').length===1&&posts(firstModel,'v1/model/download').length===0,'choosing the first downloaded model switches without downloading');
 const sendStart=source.indexOf('async function send('),replyStart=source.indexOf('async function generateReply('),replyEnd=source.indexOf('\n$("composer").onsubmit',replyStart);
 assert(sendStart>=0&&replyStart>sendStart&&replyEnd>replyStart,'Send controls section not found in app.js');
 vm.runInContext(source.slice(sendStart,replyStart)+'\n'+source.slice(replyStart,replyEnd),noModels.ctx);
 const targetChat={messages:noModels.ctx.messages};
 await noModels.ctx.send({text:'must not request',images:[],files:[]},targetChat);await noModels.ctx.generateReply(targetChat);
 ok(noModels.calls.length===0&&noModels.ctx.messages.length===0,'send and regenerate guards perform no fetch, download or chat mutation when the model is missing');
 noModels.t.setCatalog(missingRows,false);noModels.t.controls();
 ok(noModels.t.ready()&&noModels.element('input').disabled&&!noModels.element('chat-model-gate').hidden,'temporary catalog failure retains the last confirmed empty state');
 const legacyRows=JSON.parse(JSON.stringify(missingRows));delete legacyRows[0].installed;noModels.t.setCatalog(legacyRows);noModels.t.controls();
 ok(!noModels.t.ready()&&!noModels.element('input').disabled,'legacy unknown installation state does not block chat');
 const localRows=JSON.parse(JSON.stringify(missingRows));localRows[0].installed=true;localRows[0].management.complete=null;localRows[0].management.source='local';noModels.t.setCatalog(localRows);noModels.t.controls();
 ok(!noModels.t.ready()&&!noModels.element('input').disabled&&noModels.element('composer-model').options.length===1,'valid installed custom model with complete null stays usable');
 localRows[0].management.complete=false;noModels.t.setCatalog(localRows);noModels.t.controls();noModels.t.library();
 ok(noModels.t.ready()&&noModels.element('input').disabled&&noModels.element('model-library-list')._modelRows.get(IDS[0]).status.textContent==='Incomplete','known missing required assets blocks chat and labels the active profile incomplete');
 f.element('composer-model').value=IDS[1];await f.element('composer-model').onchange();await drain();
 ok(posts(f,'v1/model/switch').length===1&&posts(f,'v1/model/download').length===0&&f.ctx.health.model===IDS[1],'installed picker selection only switches the model');

 const retiredInkling=fixture();
 const inkling=retiredInkling.t.catalog().find(row=>row.id===IDS[5]);
 Object.assign(inkling.management,{download_bytes:12299837376,deletable_bytes:15733755232,can_delete:true});
 retiredInkling.t.controls();retiredInkling.t.library();
 const inklingRow=retiredInkling.element('model-library-list')._modelRows.get(inkling.id);
 ok(!retiredInkling.element('composer-model').options.some(option=>option.value===inkling.id),'retained Inkling weights never substitute for the current package in the picker');
 ok(inklingRow.size.textContent==='12.30 GB'&&inklingRow.download.textContent==='Download'&&!inklingRow.download.disabled,'Model Management offers the current package with its own size');

 const qwen4=fixture(),qwen4Rows=qwen4.element('model-library-list');
 qwen4.t.library();
 ok(!qwen4Rows._modelRows.has(QWEN4),'Qwen4 stays hidden on backends that omit it');
 qwen4.t.catalog().push({id:QWEN4,installed:false,
  management:{source:'managed',complete:false,can_download:true,download_bytes:28735222048}});
 qwen4.t.library();qwen4.t.controls();
 const qwen4Row=qwen4Rows._modelRows.get(QWEN4);
 assert.deepStrictEqual(qwen4Rows.children.map(row=>row.dataset.model),[IDS[0],QWEN4,...IDS.slice(1)]);
 ok(qwen4Row.description.textContent==='現時点の最強モデル、高度な推論や長文の読み取りに','Qwen4 introduction');
 ok(qwen4Row.name.textContent==='Qwen4 35B-A3B'&&qwen4Row.image.getAttribute('src')==='web/model-logos/qwen.png'&&!qwen4Row.download.disabled,'Qwen4 has its own entry with the existing Qwen icon');
 ok(!qwen4.element('composer-model').options.some(option=>option.value===QWEN4),'Qwen4 cannot be picked until its managed files are complete');
 qwen4.t.install(QWEN4);qwen4.t.library();qwen4.t.controls();
 ok(qwen4.element('composer-model').options.some(option=>option.value===QWEN4&&option.textContent==='Qwen4'),'Qwen4 appears in the picker when complete');

 f=fixture();await f.t.open(IDS[1]);
 ok(f.element('model-download-dialog').open&&f.element('model-download-description').textContent.includes('0.00 GB'),'management confirmation includes reported size');
 ok(posts(f,'v1/model/download').length===0,'opening confirmation starts no transfer');
 f.t.dismiss();ok(!f.element('model-download-dialog').open&&posts(f,'v1/model/download').length===0,'cancelling confirmation performs no mutation');
 await f.t.open(IDS[1]);let flow=f.t.flows.get(IDS[1]);await f.t.start(flow);
 ok(posts(f,'v1/model/download').length===1&&flow.stage==='downloading'&&!flow.autoSwitch,'confirm starts one download without switch intent');
 const downloadRow=f.element('model-library-list')._modelRows.get(IDS[1]),originalIcon=downloadRow.image,originalAction=downloadRow.download;
 f.t.dismiss();ok(f.ctx.health.model===IDS[0]&&!f.element('model-download-dialog').open,'background transfer leaves active model and modal alone');
 Object.assign(f.backend.jobs[IDS[1]],{bytes_downloaded:50,progress:.5});await f.t.poll(flow);
 ok(downloadRow.status.textContent.includes('50.0%')&&downloadRow.progress.value===50,'management row shows authoritative byte progress with modal closed');
 ok(downloadRow.image===originalIcon&&downloadRow.download===originalAction,'download progress preserves row images and controls');
 await f.t.open(IDS[1]);ok(f.element('model-download-dialog').open&&posts(f,'v1/model/download').length===1,'management Progress reopens existing transfer without duplicate POST');
 await f.t.cancel(flow);ok(posts(f,'v1/model/download/cancel').length===1&&flow.stage==='cancelling','explicit cancel uses the separate endpoint');
 Object.assign(f.backend.jobs[IDS[1]],{state:'cancelled',can_cancel:false});await f.t.poll(flow);
 ok(flow.stage==='cancelled'&&posts(f,'v1/model/switch').length===0,'cancelled transfer cannot switch');
 await f.t.start(flow);ok(posts(f,'v1/model/download').length===2,'resume restarts the same managed job');
 f.t.install(IDS[1]);Object.assign(f.backend.jobs[IDS[1]],{state:'ready',can_cancel:false,progress:1,bytes_downloaded:100});await f.t.poll(flow);await drain();
 ok(flow.stage==='ready'&&posts(f,'v1/model/switch').length===0&&f.ctx.health.model===IDS[0],'completion never switches even while idle');
 ok(f.storage['model-downloads'].length===0,'completed transfer is removed from recovery state');
 ok(f.element('model-download-action').hidden,'completed progress offers no switch action');
 await f.element('model-download-action').onclick();
 ok(f.ctx.health.model===IDS[0]&&posts(f,'v1/model/switch').length===0,'even a programmatic completed action cannot switch');

 const damaged=f.t.catalog().find(row=>row.id===IDS[1]);
 damaged.installed=false;Object.assign(damaged.management,{complete:false,can_download:true});
 Object.assign(f.backend.jobs[IDS[1]],{state:'idle',progress:0,bytes_downloaded:0});
 await f.t.open(IDS[1]);flow=f.t.flows.get(IDS[1]);
 ok(flow.stage==='confirm'&&!f.element('model-download-action').hidden,'incomplete catalog reopens a completed flow for repair');
 await f.t.start(flow);
 ok(posts(f,'v1/model/download').length===3&&flow.stage==='downloading','repair starts a fresh job without reloading the browser');

 f=fixture();await f.t.open(IDS[1]);flow=f.t.flows.get(IDS[1]);let seen=false;const base=f.ctx.modelControl;
 f.ctx.modelControl=async(path,options={})=>{if(path==='v1/model/download'&&options.method==='POST'&&!seen){seen=true;f.calls.push({path,method:'POST'});Object.assign(f.backend.jobs[IDS[1]],{state:'downloading',can_cancel:true});throw Error('lost POST response');}return base(path,options);};
 await f.t.start(flow);ok(flow.stage==='recovering','ambiguous POST failure enters recovery');
 await f.t.poll(flow);ok(flow.stage==='downloading'&&posts(f,'v1/model/download').length===1,'read-only recovery never duplicates POST');
 Object.assign(f.backend.jobs[IDS[1]],{state:'error',error:'disk full',can_cancel:false});await f.t.poll(flow);
 ok(flow.stage==='error'&&flow.error==='disk full'&&posts(f,'v1/model/switch').length===0,'job errors remain errors without loading a model');

 f=fixture([{model:IDS[1],switchWhenReady:true}]);Object.assign(f.backend.jobs[IDS[1]],{state:'downloading',can_cancel:true});await f.t.recover();flow=f.t.flows.get(IDS[1]);
 ok(flow&&flow.confirmed&&!flow.autoSwitch&&!f.element('model-download-dialog').open,'reload restores progress while retiring old automatic switch intent');
 ok(posts(f,'v1/model/download').length===0,'reload recovery stays read-only');
 Object.assign(f.backend.jobs[IDS[1]],{state:'ready',can_cancel:false});await f.t.poll(flow);
 ok(flow.stage==='ready'&&posts(f,'v1/model/switch').length===0&&f.ctx.health.model===IDS[0],'legacy recovered completion never switches');
 f=fixture();Object.assign(f.backend.jobs[IDS[2]],{state:'downloading',can_cancel:true});await f.t.recover();flow=f.t.flows.get(IDS[2]);
 ok(flow&&!flow.autoSwitch&&!flow.confirmed,'externally started transfers appear without switch intent');

 f=fixture();f.t.install(IDS[1]);f.t.library();f.t.openDelete(IDS[0]);
 ok(!f.element('model-delete-dialog').open&&posts(f,'v1/model/delete').length===0,'active model cannot enter delete confirmation');
 f.t.openDelete(IDS[1]);ok(f.element('model-delete-dialog').open&&f.element('model-delete-title').textContent==='Delete Gemma 4?'&&f.element('model-delete-size').textContent==='The model files for Gemma 4 (1.00 GB) will be deleted.','delete confirmation explains the model files and reclaimable size');
 f.t.dismissDelete();Object.assign(f.t.catalog()[1].management,{deletable_bytes:2000000000,reclaimable_bytes:0});f.t.openDelete(IDS[1]);
 ok(f.element('model-delete-size').textContent==='The model files for Gemma 4 (2.00 GB) will be deleted.','confirmation names logical files removed even when hardlinks prevent reclaiming storage');
 f.t.dismissDelete();ok(posts(f,'v1/model/delete').length===0,'delete cancellation is mutation-free');
 f.t.openDelete(IDS[1]);f.backend.nextError=Object.assign(Error('busy'),{status:409});await f.t.delete();
 ok(f.element('model-delete-dialog').open&&f.element('model-delete-error').textContent==='busy'&&f.t.catalog().find(r=>r.id===IDS[1]).installed,'rejected delete keeps files/catalog and exposes the error');
 await f.t.delete();
 ok(!f.element('model-delete-dialog').open&&!f.t.catalog().find(r=>r.id===IDS[1]).installed,'confirmed delete refreshes from the returned catalog');
 ok(!f.element('composer-model').options.some(o=>o.value===IDS[1])&&f.ctx.health.model===IDS[0],'deleted model leaves picker without switching current model');
 ok(posts(f,'v1/model/delete').at(-1).body.model===IDS[1]&&f.storage.chat===undefined,'delete targets only the model and never touches chat storage');
 f=fixture();f.t.install(IDS[1]);f.t.controls();
 let resolveCatalog;const beforeDelete=JSON.parse(JSON.stringify(f.t.catalog())),deleteBase=f.ctx.modelControl;
 f.ctx.modelControl=(path,options)=>path==='v1/models'?new Promise(resolve=>{resolveCatalog=resolve;}):deleteBase(path,options);
 const oldRead=f.t.refresh();f.t.openDelete(IDS[1]);await f.t.delete();resolveCatalog({data:beforeDelete});await oldRead;
 ok(!f.t.catalog().find(r=>r.id===IDS[1]).installed&&!f.element('composer-model').options.some(o=>o.value===IDS[1]),'catalog GET started before deletion cannot resurrect the model');
 f=fixture();f.t.useProductionRefresh();const beforeReady=JSON.parse(JSON.stringify(f.t.catalog())),readyBase=f.ctx.modelControl;let catalogReads=0,resolveOldCatalog;
 f.ctx.modelControl=(path,options)=>path==='v1/models'?(++catalogReads===1?new Promise(resolve=>{resolveOldCatalog=resolve;}):Promise.resolve({data:JSON.parse(JSON.stringify(f.t.catalog()))})):readyBase(path,options);
 const oldReadyRead=f.t.refresh();await f.t.open(IDS[1]);flow=f.t.flows.get(IDS[1]);f.t.install(IDS[1]);
 await f.t.status(flow,{...f.backend.jobs[IDS[1]],state:'ready'});resolveOldCatalog({data:beforeReady});await oldReadyRead;await drain();
 ok(catalogReads===2&&f.element('composer-model').options.some(o=>o.value===IDS[1]),'ready download invalidates older catalog and queues a fresh read');
 f=fixture();f.t.install(IDS[1]);f.t.useProductionRefresh();
 const partialCatalog=JSON.parse(JSON.stringify(f.t.catalog())),partialRow=partialCatalog.find(r=>r.id===IDS[1]),partialBase=f.ctx.modelControl;
 partialRow.installed=false;partialRow.management.complete=false;partialRow.management.can_delete=false;
 let failedDeletes=0;
 f.ctx.modelControl=async(path,options)=>{
   if(path==='v1/model/delete'){failedDeletes++;throw Object.assign(Error('partially deleted'),{status:500});}
   if(path==='v1/models')return {data:partialCatalog};
   return partialBase(path,options);
 };
 f.t.openDelete(IDS[1]);await f.t.delete();
 ok(failedDeletes===1&&!f.element('composer-model').options.some(o=>o.value===IDS[1]),'partial delete failure refreshes file availability without retrying POST');
 ok(f.element('model-delete-dialog').open&&f.element('model-delete-error').textContent==='partially deleted'&&f.element('model-delete-confirm').disabled,'partial failure remains visible and cannot confirm a now-ineligible delete');
 f=fixture();f.t.install(IDS[1]);delete f.t.catalog().find(r=>r.id===IDS[1]).management;f.t.controls();f.t.library();f.t.openDelete(IDS[1]);
 ok(f.element('composer-model').options.some(o=>o.value===IDS[1])&&!f.element('model-delete-dialog').open,'older backend retains downloaded picker support but cannot delete');
 f=fixture();await f.t.open(IDS[1]);flow=f.t.flows.get(IDS[1]);f.backend.nextError=Object.assign(Error('need key'),{status:401});await f.t.start(flow);
 ok(flow.stage==='error'&&posts(f,'v1/model/download').length===0,'authentication failure cannot start a download');
 f=fixture();let resolveConfirmation;const original=f.ctx.modelControl;
 f.ctx.modelControl=(path,options)=>path.includes('download?')?new Promise(resolve=>{resolveConfirmation=resolve;}):original(path,options);
 const opening=f.t.open(IDS[1]);f.t.dismiss();resolveConfirmation({...f.backend.jobs[IDS[1]]});await opening;
 ok(!f.element('model-download-dialog').open&&posts(f,'v1/model/download').length===0,'late confirmation response cannot reopen or start transfer');
 await workerRegressions();
 await externalSwitchRegressions();
 await backgroundTransferRegressions();
 await transferPermissionRefreshRegressions();
 f=fixture();f.ctx.resourceOperation='placement';f.t.controls();
 ok(f.element('composer-model').disabled&&f.element('composer-effort').disabled,'placement reload locks model and effort controls');
 ok(f.element('s-web-search').disabled&&f.element('s-apply').disabled,'resource operation keeps request settings stable');
 await f.t.open(IDS[1]);
 ok(posts(f,'v1/model/switch').length===0,'a resource operation cannot race a model switch');
 const required=[...snippet.matchAll(/(?:tr\(|\[)"(model\.download[^\"]+|models\.delete[A-Z][^\"]*)"/g)].map(m=>m[1]);
 for(const name of fs.readdirSync(localeDirectory)){
   if(!name.endsWith('.json'))continue;
   const locale=JSON.parse(fs.readFileSync(path.join(localeDirectory,name),'utf8'));
   ok(required.every(key=>typeof locale[key]==='string'),'all dynamic labels localized '+name);
   ok(typeof locale['models.description.qwen4']==='string'&&locale['models.description.qwen4'].length>0,'Qwen4 description localized '+name);
 }
 console.log(JSON.stringify({checks,passed:true,api_started:false,download_started:false,gpu_started:false}));
})().catch(error=>{console.error(error);process.exitCode=1;});
