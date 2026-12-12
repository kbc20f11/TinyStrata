'use strict';
// Production preference/payload/DOM helpers only. No browser, API or model runs.
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),assert=require('node:assert/strict');
const web=path.join(__dirname,'../ui/web'),app=fs.readFileSync(path.join(web,'app.js'),'utf8');
const library=fs.readFileSync(path.join(web,'thinking-controls.js'),'utf8');
const preferences=fs.readFileSync(path.join(web,'model-preferences.js'),'utf8');
const sampling=app.slice(app.indexOf('const DEFAULTS ='),app.indexOf('let globalTools ='));
const activeModel=app.slice(app.indexOf('function runtimeModelId()'),app.indexOf('function runtimeDateContext()'));
const helpers=app.slice(app.indexOf('function effortForModel('),app.indexOf('function syncComposerControls('));
const drawer=app.slice(app.indexOf('function openDrawer('),app.indexOf('function renderLocalToolStatus('));
const composer=app.slice(app.indexOf('$("composer-effort").onchange'),app.indexOf('function timeStr('));
const shared=app.slice(app.indexOf('function sharedDefaults('),app.indexOf('async function saveShared('));
const reset=app.slice(app.indexOf('$("s-reset").onclick'),app.indexOf('$("s-apply").onclick'));
const apply=app.slice(app.indexOf('$("s-apply").onclick'),app.indexOf('$("sampling-btn").onclick'));
const ids=['qwen3.6-35b-a3b','clover-35b-a3b-preview','gemma-4-26b-a4b-it','lfm2.5-24b-a2b','tiel-coder-35b-a3b'];
const inkling='inkling-2-mini';
const qwen4='qwen4-35b-a3b';
const plain=value=>JSON.parse(JSON.stringify(value));let checks=0;
function equal(value,expected,label){assert.deepStrictEqual(plain(value),expected,label);checks++;}
function ok(value,label){assert.ok(value,label);checks++;}
function fixture(saved={thinking:'high'}){
 const elements=new Map(),storage={};let mutations=0;
 class Element{
  constructor(tag='div'){this.tagName=tag;this.children=[];this.parentNode=null;this.dataset={};this.attributes={};this.style={};this.value='';this.disabled=false;this._text='';}
  get options(){return this.children;}
  get value(){return this._value;}
  set value(value){this._value=String(value);}
  get valueAsNumber(){return this.value===''?NaN:Number(this.value);}
  reportValidity(){return this.value===''||(Number.isSafeInteger(this.valueAsNumber)&&this.valueAsNumber>=0);}
  get textContent(){return this._text;}
  set textContent(value){this._text=String(value);mutations++;}
  appendChild(node){return this.insertBefore(node,null);}
  insertBefore(node,before){if(node.parentNode)node.remove();const index=before?this.children.indexOf(before):this.children.length;this.children.splice(index,0,node);node.parentNode=this;mutations++;return node;}
  remove(){this.parentNode.children.splice(this.parentNode.children.indexOf(this),1);this.parentNode=null;mutations++;}
  setAttribute(name,value){this.attributes[name]=String(value);mutations++;}
  getAttribute(name){return this.attributes[name]??null;}
  focus(){ctx.document.activeElement=this;}
  querySelectorAll(){return [];}
  querySelector(selector){return element(selector); }
 }
 const element=id=>{if(!elements.has(id))elements.set(id,new Element());return elements.get(id);};
 const ctx={console,StrataI18n:{lang:'en'},StrataModelLibrary:{describe:id=>({name:id})},document:{createElement:tag=>new Element(tag)},$:element,
  health:{status:'ok',model:ids[0]},modelNames:{},modelCatalog:[],modelSwitching:false,sharedSaving:false,
  tr:(_key,fallback)=>fallback,store:{get:key=>key==='sampling'?plain(saved):{},set:(key,value)=>{storage[key]=plain(value);return true;}},
  outputs(){},projectionLoaded:()=>false,sharedOn:false,resourceOperation:null,toast(){},
  saveGlobalTools:async()=>assert.fail('per-model settings must not write global tool preferences'),
  loadShared:async()=>{},saveShared:async()=>{}};
 vm.createContext(ctx);vm.runInContext(library,ctx);vm.runInContext(preferences,ctx);
 vm.runInContext([activeModel,sampling,helpers,drawer,composer,shared,reset,apply].join('\n'),ctx);
 Object.defineProperty(ctx,'settings',{get:vm.runInContext('()=>settings',ctx)});
 ctx.activateModelSettings();
 const defaults=[[1,.95,20],[0,1,64],[1,.95,64],[.1,1,50],[1,.95,20]];
 ids.forEach((model,i)=>ctx.receiveSamplingDefaults(model,{model_alias:model,default_generation_settings:{params:{temperature:defaults[i][0],top_p:defaults[i][1],top_k:defaults[i][2]}}}));
 ctx.syncComposerControls=()=>ctx.syncThinkingControls();
 return {ctx,element,storage,mutations:()=>mutations,model(id,metadata){ctx.health.model=id;ctx.modelCatalog=metadata?[{id,thinking:metadata}]:[];ctx.activateModelSettings();ctx.syncThinkingControls();},
  values:()=>element('composer-effort').options.map(node=>node.value),radios:()=>element('s-thinking').children.map(node=>node.dataset.v)};
}
async function main(){
 const f=fixture(),T=f.ctx.StrataThinkingControls;
 for(const id of ids){
  f.model(id);const effort=id===ids[4],always=id===ids[3];
  equal(f.values(),effort?['none','low','medium','xhigh']:always?['on']:['none','on'],'model-native options');
  equal(f.radios(),f.values(),'drawer and composer use the same choices and order');
  equal(f.element('composer-effort').value,effort?'medium':'on','legacy factory high migrates to native defaults');
  equal(f.ctx.thinkingPayload(),effort?{reasoning_effort:'medium',reasoning_budget_tokens:8192}:{chat_template_kwargs:{enable_thinking:true},reasoning_budget_tokens:8192},'request uses canonical native controls with the UI budget');
  equal(f.ctx.sharedDefaults(f.ctx.settings),effort?{reasoning_effort:'medium',reasoning_budget_tokens:8192}:{enable_thinking:true,reasoning_budget_tokens:8192},'opt-in sharing includes the budget alongside the native control');
  equal(f.element('composer-effort').disabled,always,'always-on control is fixed');
 }
 ok(!Object.hasOwn(f.ctx.settings,'thinking'),'retired global preference removed');
 for(const value of [null,'high','max',3,{},false])equal(T.choice(ids[4],{thinkingByModel:{[ids[4]]:value}}),'medium','invalid saved Tiel level falls back safely');
 equal(T.migrate({thinking:'none',thinkingByModel:{[ids[0]]:'none',[ids[4]]:'xhigh',unknown:'on'},seed:'123'}),
  {thinkingByModel:{[ids[0]]:'none',[ids[1]]:'none',[ids[2]]:'none',[ids[4]]:'xhigh',[inkling]:'none',[qwen4]:'none'},seed:'123'},'explicit legacy off is preserved; valid per-model choice wins and unrelated settings retained');
 for(const legacy of ['none','low','medium','high']){
  const migrated=T.migrate({thinking:legacy,seed:'keep',futureOption:{enabled:true}});
  for(const id of ids){
   const expected=id===ids[3]?'on':legacy==='none'?'none':id===ids[4]&&legacy!=='high'?legacy:id===ids[4]?'medium':'on';
   equal(T.choice(id,migrated),expected,'legacy '+legacy+' migrates meaningfully for '+id);
  }
  equal(migrated.futureOption,{enabled:true},'migration retains unrelated future settings');
 }
 equal(T.choice(ids[0],T.migrate({thinking:'none',thinkingByModel:{[ids[0]]:'on'}})),'on','explicit model ON takes precedence over legacy OFF');
 equal(T.choice(ids[4],T.migrate({thinking:'low',thinkingByModel:{[ids[4]]:'medium'}})),'medium','explicit model effort takes precedence over legacy effort');
 equal(T.payload(inkling,T.migrate({})),{reasoning_effort:'medium'},'fresh Inkling settings send its native medium default');
 equal(T.payload(inkling,T.migrate({thinking:'none',thinkingByModel:{[inkling]:'high'}})),
  {reasoning_effort:'high'},'saved Inkling effort takes precedence over legacy OFF');
 const q4=fixture(),q4Metadata={mode:'effort',default:'high',options:['none','low','high','xhigh']};
 q4.model(qwen4,q4Metadata);
 equal(q4.values(),q4Metadata.options,'Qwen4 offers the four native choices in order');
 equal(q4.element('composer-effort').value,'high','Qwen4 defaults to its middle native effort');
 equal(q4.ctx.thinkingPayload(),{reasoning_effort:'high',reasoning_budget_tokens:8192},'Qwen4 sends native high with the default budget');
 q4.element('composer-effort').value='xhigh';await q4.element('composer-effort').onchange();
 const q4Reload=fixture(q4.storage.sampling);q4Reload.model(qwen4);
 equal(q4Reload.ctx.thinkingPayload(),{reasoning_effort:'xhigh',reasoning_budget_tokens:8192},'Qwen4 preserves a saved xhigh across reload without metadata');

 const withBudget=fixture(), input=withBudget.element('s-thinking-budget');
 const applyBudget=withBudget.element('s-apply');
 withBudget.model(qwen4);
 withBudget.ctx.openDrawer(true);
 equal(input.value,'8192','a fresh drawer displays the default thinking budget');
 equal(withBudget.ctx.thinkingPayload(),{reasoning_effort:'high',reasoning_budget_tokens:8192},'the first chat request uses the default without Apply');
 input.value='4096';
 await applyBudget.onclick();
 const budget=()=>withBudget.storage.sampling.modelPreferences[qwen4].thinkingBudget;
 equal(budget(),4096,'a typed budget is saved as a number for Qwen4');
 equal(withBudget.ctx.thinkingPayload(),{reasoning_effort:'high',reasoning_budget_tokens:4096},'the chat request includes the budget and the selected effort');
 equal(withBudget.ctx.sharedDefaults(withBudget.ctx.settings),{reasoning_effort:'high',reasoning_budget_tokens:4096},'the explicit shared defaults include the budget');
 const budgetReload=fixture(withBudget.storage.sampling);
 budgetReload.model(qwen4);
 budgetReload.ctx.loadDrawer();
 equal(budgetReload.element('s-thinking-budget').value,'4096','the drawer restores a saved budget after reload');
 equal(budgetReload.ctx.thinkingPayload(),{reasoning_effort:'high',reasoning_budget_tokens:4096},'the saved budget survives reload in chat requests');
 let writes=0;
 const write=withBudget.ctx.store.set;
 withBudget.ctx.store.set=(...args)=>{writes++;return write(...args);};
 withBudget.ctx.openDrawer(true);
 for(const invalid of ['-1','1.5','9007199254740992']){
  input.value=invalid;
  await applyBudget.onclick();
  equal(budget(),4096,'invalid input cannot replace the saved budget');
 }
 equal(writes,0,'invalid input is rejected before settings are saved');
 input.value='0';
 await applyBudget.onclick();
 equal(budget(),0,'zero is saved as an explicit unlimited thinking budget');
 equal(withBudget.ctx.thinkingPayload(),{reasoning_effort:'high',reasoning_budget_tokens:0},'the request preserves zero instead of inheriting');
 withBudget.ctx.openDrawer(true);withBudget.element('s-reset').onclick();
 equal(input.value,'8192','reset stages the factory thinking budget');
 equal(budget(),0,'reset does not save before Apply');
 await applyBudget.onclick();
 equal(budget(),8192,'applying reset restores the factory thinking budget');
 withBudget.ctx.openDrawer(true);
 input.value='';
 await applyBudget.onclick();
 equal(budget(),null,'applying a blank budget clears the local override');
 equal(withBudget.ctx.thinkingPayload(),{reasoning_effort:'high'},'clearing the budget omits it from chat requests again');
 equal(withBudget.ctx.sharedDefaults(withBudget.ctx.settings),{reasoning_effort:'high'},'clearing also omits the budget from shared defaults');
 const inherited=fixture(withBudget.storage.sampling);
 inherited.model(qwen4);inherited.ctx.openDrawer(true);
 equal(inherited.element('s-thinking-budget').value,'','saved server inheritance survives reload');
 ok(!Object.hasOwn(inherited.ctx.thinkingPayload(),'reasoning_budget_tokens'),'previously saved inheritance still defers to the server');
 const uncapped=fixture({thinkingBudget:0});
 equal(uncapped.ctx.thinkingPayload().reasoning_budget_tokens,0,'an existing uncapped preference survives reload');

 for(const metadata of [null,{}, {mode:'effort',default:'max',options:['none','max']},{mode:'toggle',default:'on',options:['none','on','max']}])
  equal(T.contract(ids[4],metadata).options,['none','low','medium','xhigh'],'invalid/older metadata has known-model fallback');
 f.model(ids[0]);f.element('composer-effort').value='none';await f.element('composer-effort').onchange();
 f.model(ids[4]);f.element('composer-effort').value='xhigh';await f.element('composer-effort').onchange();
 equal(f.ctx.thinkingPayload(),{reasoning_effort:'xhigh',reasoning_budget_tokens:8192},'High is xhigh on the actual request');
 f.model(ids[0]);equal(f.element('composer-effort').value,'none','switching restores Qwen preference');
 equal(f.ctx.thinkingPayload(),{chat_template_kwargs:{enable_thinking:false},reasoning_budget_tokens:8192},'toggle off remains explicit false with a budget');
 f.model(ids[2]);equal(f.element('composer-effort').value,'on','Gemma does not inherit Qwen off');
 const reload=fixture(f.storage.sampling);reload.model(ids[4]);equal(reload.element('composer-effort').value,'xhigh','reload restores model-specific explicit choice');
 f.model(ids[3]);f.element('composer-effort').value='none';await f.element('composer-effort').onchange();
 equal(f.ctx.thinkingPayload(),{chat_template_kwargs:{enable_thinking:true},reasoning_budget_tokens:8192},'invalid programmatic LFM off cannot escape always-on');
 f.model(ids[4]);const selectNodes=[...f.element('composer-effort').options],radioNodes=[...f.element('s-thinking').children],before=f.mutations();
 for(let i=0;i<50;i++)f.ctx.syncThinkingControls();
 ok(f.element('composer-effort').options.every((node,i)=>node===selectNodes[i]),'polls retain select option identity');
 ok(f.element('s-thinking').children.every((node,i)=>node===radioNodes[i]),'polls retain radio node identity');
 equal(f.mutations(),before,'unchanged polls do not write text or attributes');
 radioNodes[1].onclick();f.ctx.syncThinkingControls();equal(f.ctx.segValue?f.ctx.segValue('s-thinking'):vm.runInContext('segValue("s-thinking")',f.ctx),'low','polls preserve an unapplied drawer choice');
 f.ctx.tr=(_key,text)=>'JP '+text;f.ctx.syncThinkingControls();
 ok(f.element('s-thinking').children[1]===radioNodes[1]&&radioNodes[1].textContent==='JP Low','language changes patch labels without replacing controls');
 radioNodes[1].focus();let prevented=false;radioNodes[1].onkeydown({key:'End',preventDefault(){prevented=true;}});
 ok(prevented&&f.ctx.document.activeElement===radioNodes[3],'radio keyboard selection moves focus to the selected endpoint');
 equal(vm.runInContext('segValue("s-thinking")',f.ctx),'xhigh','keyboard uses canonical xhigh');
 f.ctx.openDrawer(true);f.element('s-reset').onclick();
 equal(vm.runInContext('segValue("s-thinking")',f.ctx),'medium','reset stages this model default');
 equal(f.ctx.settings.thinkingByModel[ids[4]],'xhigh','reset does not commit before Apply');
 await f.element('s-apply').onclick();
 equal(f.ctx.settings.thinkingByModel,{[ids[0]]:'none',[ids[4]]:'medium'},'drawer Apply/reset changes only current model preference');
 f.ctx.modelSwitching=true;f.ctx.syncThinkingControls();ok(f.element('composer-effort').disabled&&f.element('s-thinking').children.every(node=>node.disabled),'model switching locks thinking controls');
 const html=fs.readFileSync(path.join(web,'index.html'),'utf8');
 ok(html.indexOf('web/thinking-controls.js')<html.indexOf('web/app.js'),'native control module loads before app');
 ok(html.includes('web/model-preferences.js')&&html.indexOf('web/model-preferences.js')<html.indexOf('web/app.js'),'model preferences load before app');
 for(const lang of ['en','ja','de','es','fr','pt-BR','zh-CN']){
  const locale=JSON.parse(fs.readFileSync(path.join(web,'locales',lang+'.json'),'utf8'));
  for(const key of ['thinking.on','thinking.alwaysOn','thinking.high','drawer.thinkingBudget','drawer.thinkingBudgetDefault',
    'drawer.thinkingBudgetNote'])ok(typeof locale[key]==='string'&&locale[key].length>0,'localized concise thinking labels');
 }
 const retired=T.migrate({thinkingByModel:{'gpt-oss-20b':'high',[ids[4]]:'xhigh'},seed:'123'});
 equal(retired,{thinkingByModel:{[ids[4]]:'xhigh'},seed:'123'},'retired model preference is dropped without changing supported preferences');
 const g=fixture(),shown=x=>['s-temp','s-topp','s-topk'].map(id=>+x.element(id).value);
 for(const id of ids){
  g.model(id);g.ctx.loadDrawer();
  equal(shown(g),[[1,.95,20],[0,1,64],[1,.95,64],[.1,1,50],[1,.95,20]][ids.indexOf(id)],'drawer displays effective per-model server defaults');
  equal(g.element('s-topk').min,'1','supported models retain their top-k control range');
  ok(g.ctx.samplingUntouched(g.ctx.settings),'switching models does not create sampling overrides');
 }
 g.model(ids[4]);
 equal(g.element('composer-effort').options.at(-1).textContent,'High (xhigh)','Tiel retains its existing xhigh label');
 const legacy=fixture({temperature:.85,top_p:.8,top_k:37,seed:'123',chatList:false,webSearch:false});legacy.model(ids[0]);legacy.ctx.openDrawer(true);
 equal(shown(legacy),[.85,.8,37],'existing explicit browser customization survives retirement');
 equal(legacy.ctx.settings.seed,'123','sampling migration leaves unrelated saved settings intact');
 legacy.element('s-reset').onclick();
 equal(shown(legacy),[1,.95,20],'reset stages the factory defaults');
 equal(legacy.ctx.settings.temperature,.85,'reset preserves saved customization until Apply');
 await legacy.element('s-apply').onclick();
 ok(legacy.ctx.samplingUntouched(legacy.storage.sampling.modelPreferences[ids[0]]),'reset Apply returns to omitted sampling overrides');
 ok(!legacy.storage.sampling.webSearch&&!legacy.storage.sampling.chatList,'model reset preserves shared UI preferences');
 legacy.model(ids[2]);legacy.ctx.openDrawer(true);
 equal(shown(legacy),[.85,.8,37],'resetting Qwen preserves the old shared values as the initial Gemma preferences');
 legacy.element('s-thinking-budget').value='4096';legacy.element('s-max').value='12345';
 legacy.element('s-temp').value='.42';legacy.element('s-esp').setAttribute('aria-checked','false');
 await legacy.element('s-apply').onclick();
 const profiles=plain(legacy.storage.sampling.modelPreferences);
 equal(profiles[ids[2]],{samplingMode:'custom',temperature:.42,top_p:.8,top_k:37,thinkingBudget:4096,max:'12345',seed:'123',esp:false},
  'Apply scopes all generation preferences to Gemma');
 legacy.ctx.openDrawer(true);legacy.element('s-thinking-budget').value='57';
 legacy.model(ids[0]);
 equal(legacy.element('drawer').dataset.open,'false','external model change dismisses the previous model draft');
 await legacy.element('s-apply').onclick();
 equal(legacy.storage.sampling.modelPreferences,profiles,'a stale Apply cannot change either model');
 legacy.ctx.openDrawer(true);
 equal(shown(legacy),[1,.95,20],'Gemma customization does not restore sampling overrides on Qwen');
 equal(legacy.element('s-thinking-budget').value,'8192','the previous model budget stays unchanged');
 legacy.model(ids[2]);legacy.ctx.openDrawer(true);
 equal(legacy.element('s-thinking-budget').value,'4096','returning to Gemma restores its own saved value');
 equal(legacy.element('s-max').value,'12345','model-specific output limit survives switching');
 console.log(`ui thinking controls: ${checks} checks PASS`);
}
main().catch(error=>{console.error(error);process.exitCode=1;});
