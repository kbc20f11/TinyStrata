'use strict';
// Bounded UI tool protocol and accounting. No browser, network, model or GPU.
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),assert=require('node:assert/strict');
const grounding=fs.readFileSync(path.join(__dirname,'..','ui','web','grounding.js'),'utf8');
const source=fs.readFileSync(path.join(__dirname,'..','ui','web','local-tools.js'),'utf8');
const app=fs.readFileSync(path.join(__dirname,'..','ui','web','app.js'),'utf8');
let checks=0;
const ok=(value,label)=>{assert(value,label);checks++;};
function fixture(){
 const calls=[],executed=[];
 const ctx={console,URL,Map,Set,Promise,JSON,Number,Object,Array,Error,DOMException,
  StrataAskUser:require('../ui/web/ask-user.js'),StrataVisualization:require('../ui/web/visualization.js'),
  StrataSandbox:{execute:async({code,signal})=>{executed.push(code);if(signal?.aborted)throw new DOMException('cancelled','AbortError');return {stdout:'42\n',stderr:'',result:'',exitstatus:0,timeMs:1,images:[{name:'x.png',mime:'image/png',size:3,data_url:'data:image/png;base64,AAAA'}],files:[]};}},
  fetch:async(url,options)=>{calls.push({url,options});return {ok:true,json:async()=>url.endsWith('/prepare')?{ready:true}:{result:'42',expression:JSON.parse(options.body).expression,query:JSON.parse(options.body).query,provider:'ddgs',results:[{title:'Source',url:'https://example.org/',snippet:'Result'}]}};}};
 vm.createContext(ctx);vm.runInContext(grounding,ctx);vm.runInContext(source,ctx);return {api:ctx.StrataLocalTools,ctx,calls,executed};
}
const call=(name,args,id='call_test')=>({id,name,arguments:JSON.stringify(args)});
function production(name) {
  const match = new RegExp(`(?:async )?function ${name}\\(`).exec(app);
  assert(match, 'Missing production function: ' + name);
  return app.slice(match.index, app.indexOf('\n}\n', match.index) + 3);
}
function chunk(delta={}, finish_reason=null) {
  return {choices:[{index:0,delta,finish_reason}]};
}
function toolRound(...calls) {
  return [chunk({tool_calls:calls.map(({id,name,arguments:args},index)=>
    ({id,index,function:{name,arguments:args}}))}),chunk({},'tool_calls'),'[DONE]'];
}
async function chatWithToolRounds(streams, {localReply, onAsk, compactFinal=false}={}) {
  const f=fixture(), ctx=f.ctx, requests=[], counts=[], summaries=[], saved=[];
  const chat={id:'test',messages:[
    {role:'user',text:'Unrelated older question'}, {role:'assistant',text:'Unrelated older answer'},
    {role:'user',text:'Recent context'}, {role:'assistant',text:'Recent answer'},
    {role:'user',text:'Please verify the current input'},
  ]};
  const execute=ctx.fetch, noop=()=>{};
  Object.assign(ctx,{
    AbortController,TextDecoder,performance,chat,messages:chat.messages,busy:null,
    modelSwitching:false,resourceOperation:null,activeModelNeedsDownload:()=>false,canUseModelImages:()=>true,
    health:{model:'qwen',images:false},settings:{autoCompact:true,webSearch:true},mcpInfo:{tools:1},globalTools:{max_concurrency:1},
    renderBackgroundReply:()=>{if(ctx.busy?.question)onAsk(ctx.busy.question,requests.length);},
    saveChat:value=>saved.push(JSON.stringify(value)), renderChat:noop,renderSidebar:noop,terminalMessageElement:()=>null,
    startTerminalClock:()=>noop,setBusy:noop,paintLive:noop,thinkingPayload:()=>({}),samplingUntouched:()=>true,
    headers:()=>({}),terminalBeginRound:noop,terminalFinalStats:value=>value,
    terminalNumber:Number.isFinite,refreshTerminalStats:noop,requestAnimationFrame:()=>1,cancelAnimationFrame:noop,
    toast:noop,tr:(_, fallback)=>typeof fallback==='string'?fallback:fallback.other,fmt:String,settlePending:noop,
    StrataContextCompaction:require('../ui/web/context-compaction.js'),safeToolMedia:()=>false,
    apiMessageSerializer:()=> (rows,summary)=>[
      ...(summary?[{role:'assistant',content:summary}]:[]),
      ...rows.flatMap(m=>m.role==='assistant'? ctx.assistantMessages(m,true):[{role:m.role,content:m.text}]),
    ],
    countContext:async request=>{
      counts.push(structuredClone(request));
      const final=request.messages.at(-1).content===f.api.wrapUpMessage;
      return {prompt_tokens:compactFinal && final && !chat.compaction &&
        request.messages.some(m=>m.content==='Unrelated older question') ? 3700:120,max_context:4096,model:'qwen'};
    },
    summarizeContext:async messages=>{summaries.push(structuredClone(messages));return 'Older context compressed';},
    fetch:async(url,options)=>{
      if(url!=='v1/chat/completions') return localReply?localReply(execute,url,options):execute(url,options);
      requests.push(JSON.parse(options.body));
      const packets=streams[requests.length-1]||[];
      let index=0;
      return {ok:true,body:{getReader:()=>({read:async()=>{
        if(index>=packets.length)return {done:true};
        const packet=packets[index++];
        if(packet==='abort'){ctx.busy.controller.abort();return {done:true};}
        const data=typeof packet==='string'?packet:JSON.stringify(packet);
        return {done:false,value:Buffer.from('data: '+data+'\n\n')};
      }})}};
    },
  });
  for(const name of ['assistantMessages','toolDisplayName','onTool','prepareContext','generateReply']) vm.runInContext(production(name),ctx);
  await ctx.generateReply();
  return {...f,requests,counts,summaries,saved,message:chat.messages.at(-1)};
}
function checkFinalRequest(result){
  const {requests,counts,message,api,saved}=result, final=requests.at(-1);
  ok(requests.every((request,index)=>index===requests.length-1||request.strata_mcp===true&&request.tools.length>0),
    'ordinary rounds retain both local and MCP tools');
  ok(final.tool_choice==='none'&&final.strata_mcp===false&&!Object.hasOwn(final,'tools'),
    'the final round cannot invoke any tools');
  ok(final.messages.at(-1).content===api.wrapUpMessage&&final.messages.at(-1).role==='user'&&
    final.messages.filter(m=>m.content===api.wrapUpMessage).length===1,'one answer instruction follows the evidence');
  assert.deepEqual(counts.at(-1).messages,final.messages,'the token count sees the same final request');checks++;
  ok(saved.every(value=>!value.includes(api.wrapUpMessage))&&!message.error,'the answer instruction stays out of saved chats');
}
async function checkSavedSearchKey() {
  const fields = new Map(), writes = [];
  const $ = id => {
    if (!fields.has(id)) fields.set(id, {dataset:{}, value:'', checked:false, focus() {}});
    return fields.get(id);
  };
  const key = $('s-search-key'), remove = $('s-search-clear'), confirmation = $('search-key-delete');
  const provider = $('s-search-provider'), count = $('s-search-concurrency'), status = $('tools-settings-status');
  count.checkValidity = () => /^[1-4]$/.test(count.value);
  const saved = $('settings-status');
  let failure = '';
  const ctx = { $, settings:{webSearch:true}, tr:(name, fallback)=>fallback, toolSettingsSaving:false,
    tab:'settings', syncComposerControls(){}, headers:()=>({}),
    globalTools:{provider:'brave', has_brave_key:true, has_tavily_key:false, max_concurrency:1, revision:1},
    StrataLocalTools:{json:async(path,{body})=>{
      if (!body) return ctx.globalTools;
      if (failure) throw Error(failure);
      writes.push(body);
      const hasBrave = 'brave_api_key' in body ? body.brave_api_key !== '' : ctx.globalTools.has_brave_key;
      const hasTavily = 'tavily_api_key' in body ? body.tavily_api_key !== '' : ctx.globalTools.has_tavily_key;
      return {provider:body.provider, max_concurrency:body.max_concurrency, revision:body.revision+1,
              has_brave_key:hasBrave, has_tavily_key:hasTavily};
    }} };
  vm.runInNewContext(production('settingsSaved') + production('searchKeyMeta') + production('renderLocalToolStatus') +
    app.slice(app.indexOf('let toolsLoadEpoch ='), app.indexOf('// "Use for other apps too"')), ctx);
  async function select(name) {
    provider.value = name;
    provider.onchange();
    await new Promise(resolve => setImmediate(resolve));
  }
  await ctx.loadGlobalTools(true);
  ok(key.placeholder === '●'.repeat(10) && key.value === '', 'a saved key has a fixed visual mask only');
  await key.onchange();
  ok(!writes.length, 'an unchanged mask is never written back');
  count.value = '5';
  await count.onchange();
  ok(!writes.length && status.textContent, 'an invalid concurrency value is reported without writing');
  count.value = '2';
  await count.onchange();
  ok(writes[0].max_concurrency === 2 && !('brave_api_key' in writes[0]), 'an unrelated edit preserves the credential');
  key.value = 'replacement';
  await key.onchange();
  ok(writes[1].brave_api_key === 'replacement' && key.value === '', 'a replacement is cleared after saving');
  await select('ddgs');
  ok(writes.at(-1).provider === 'ddgs' && !remove.hidden, 'switching to DDGS retains access to the only stored key');
  const before = writes.length;
  remove.onclick();
  ok(!confirmation.hidden && writes.length === before, 'deletion requires confirmation');
  $('search-key-keep').onclick();
  ok(confirmation.hidden && !remove.hidden && key.placeholder === '●'.repeat(10) && writes.length === before,
    'cancelling deletion keeps the credential');
  remove.onclick();
  await $('search-key-confirm').onclick();
  ok(writes.at(-1).brave_api_key === '' && !key.placeholder.includes('●') && confirmation.hidden,
    'explicit deletion removes the saved state');
  await select('tavily');
  ok(ctx.globalTools.provider === 'ddgs' && status.textContent && !$('search-key-field').hidden && !key.placeholder.includes('●'),
    'selecting Tavily waits for a missing key before changing the active provider');
  key.value = 'tvly-fixture-key';
  await key.onchange();
  ok(writes.at(-1).provider === 'tavily' && writes.at(-1).tavily_api_key === 'tvly-fixture-key' &&
    key.value === '' && key.placeholder === '●'.repeat(10), 'saving a Tavily key masks it and clears the input');
  key.value = 'unsaved-tavily';
  await select('brave');
  ok(!key.value && remove.hidden && writes.at(-1).provider === 'tavily', 'switching never submits another provider’s unsaved key');
  key.value = 'brave-fixture';
  await key.onchange();
  await select('ddgs');
  ok($('search-key-field').hidden, 'DDGS does not pick a credential when both are saved');
  await select('tavily');
  remove.onclick();
  await $('search-key-confirm').onclick();
  const deletion = writes.at(-1);
  ok(deletion.provider === 'ddgs' && deletion.tavily_api_key === '' && !('brave_api_key' in deletion)
    && ctx.globalTools.has_brave_key && !ctx.globalTools.has_tavily_key, 'removing only Tavily keeps search on and Brave saved');
  await select('brave');
  ok(key.placeholder === '●'.repeat(10) && confirmation.hidden, 'the other key is still masked and not marked for deletion');
  ok(saved.textContent, 'the last successful change is acknowledged');
  failure = 'Search settings changed in another page';
  key.value = 'failed-fixture';
  await key.onchange();
  ok(!saved.textContent, 'a failed change clears any previous saved status');
  ok(!$('search-retry').hidden && status.textContent && !status.textContent.includes('failed-fixture') && !ctx.toolSettingsSaving,
    'a conflicting save offers recovery without echoing the key');
  failure = '';
  await $('search-retry').onclick();
  ok($('search-retry').hidden && !key.value && !status.textContent && !remove.hidden, 'retry restores saved settings');
  failure = 'connection lost';
  count.value = '3';
  await count.onchange();
  ok(!$('search-retry').hidden && status.textContent && !saved.textContent, 'a network failure offers recovery');
  failure = '';
  count.value = '4';
  await count.onchange();
  ok(writes.at(-1).max_concurrency === 4 && $('search-retry').hidden && !status.textContent && saved.textContent,
    'a successful edit after failure clears the retry link and shows saved status');
}
async function main(){
 await checkSavedSearchKey();
 let f=fixture(),a=f.api;
 ok(a.definitions({}).map(t=>t.function.name).join(',')==='get_current_time,calculate,run_python,ask_user,render_visualization','chat tools work with search off');
 ok(a.definitions({codeExecution:false,askUser:false,visualization:false}).map(t=>t.function.name).join(',')==='get_current_time,calculate,run_python','retired saved code-off preference does not disable Python');
 ok(f.calls.length===0&&f.executed.length===0,'offering Python does not download or start its runtime');
 ok(a.definitions({webSearch:true,codeExecution:true}).map(t=>t.function.name).join(',')==='web_search,read_webpage,get_current_time,calculate,run_python,ask_user,render_visualization','tools are model-independent');
 let lightweight=a.session({webSearch:false});
 let clock=await lightweight.run(call('get_current_time',{}));
 ok(clock.ok&&JSON.parse(clock.text).source==='computer_clock'&&f.calls.length===0,'clock reads browser time without network or Python');
 let calc=await lightweight.run(call('calculate',{expression:'6*7'}));
 ok(calc.ok&&JSON.parse(calc.text).result==='42'&&f.calls[0].url==='local-ui/calculate'&&f.executed.length===0,'calculator never bootstraps Python');
 ok(!(await lightweight.run(call('calculate',{expression:'1',code:'print(1)'}))).ok,'calculator rejects extra arguments before HTTP');
 ok(!(await lightweight.run(call('get_current_time',{code:'x'}))).ok,'clock rejects unrelated arguments');
 f.calls.length=0;
 const choice={webSearch:true}, snapshot=a.session(choice);choice.webSearch=false;
 ok((await snapshot.run(call('web_search',{query:'snapshot'}))).ok,'reply snapshots original search setting');
 let pages=a.session({webSearch:false});
 ok(!(await pages.run(call('read_webpage',{url:'https://example.org/'}))).ok,'page read cannot bypass search-off preference');
 pages=a.session({webSearch:true});
 ok((await pages.run(call('read_webpage',{url:'https://example.org/'}))).ok,'page lookup runs only when enabled');
 ok(!(await pages.run(call('read_webpage',{url:'https://example.org/#section'}))).ok,'same-page anchor cannot repeat lookup');
 ok((await pages.run(call('web_search',{query:'page context'}))).ok,'search shares page lookup budget');
 ok(!(await pages.run(call('web_search',{query:'fourth lookup'}))).ok,'combined web budget includes repeats');
 const readsBeforeLimit=f.calls.length;
 const skipped=await pages.run(call('read_webpage',{url:'https://example.org/more'}));
 ok(!skipped.ok && skipped.skipped && JSON.parse(skipped.text).code==='web_lookup_limit' &&
    f.calls.length===readsBeforeLimit,'calls over the shared budget are skipped without network access');
 const ask=call('ask_user',{questions:[{question:'優先するのは？',options:['速度','品質']}]},'ask1');
 const viz=call('render_visualization',{type:'bar',title:'件数',labels:['A','B'],values:[30,40]},'viz1');
 const answer={answers:[{question:'優先するのは？',answer:'品質'}]};
 const interactive=await chatWithToolRounds([
   toolRound(ask),toolRound(viz),[chunk({content:'品質を優先します。'},'stop'),'[DONE]']
 ],{onAsk:(question,n)=>{assert.equal(n,1);question.onSubmit(answer);}});
 const sent=interactive.requests[1].messages.at(-1);
 ok(sent.role==='tool' && sent.tool_call_id==='ask1' && JSON.parse(sent.content).answers[0].answer==='品質' &&
   interactive.message.tools[1].ok && interactive.message.text.includes('品質'),'answers resume the original tool call before a chart');
 ok(interactive.requests[1].tools.every(t=>t.function.name!=='ask_user') &&
   interactive.requests[2].tools.every(t=>!['ask_user','render_visualization'].includes(t.function.name)),'completed interactive tools are withdrawn');
 const cancelledAsk=await chatWithToolRounds([toolRound(ask)],{onAsk:q=>q.onCancel()});
 ok(cancelledAsk.message.stopped && cancelledAsk.message.tools[0].state==='skipped' &&
   cancelledAsk.requests.length===1,'cancelling never submits answers or triggers another turn');
 const mixed=await chatWithToolRounds([toolRound(ask,call('web_search',{query:'unconfirmed'},'search1')),
   [chunk({content:'確認します。'},'stop'),'[DONE]']]);
 ok(mixed.calls.length===0 && mixed.message.tools.every(t=>!t.ok),'a question never triggers another simultaneous tool');
 const damaged=await chatWithToolRounds([['{',...toolRound(ask)]]);
 ok(damaged.message.error && damaged.requests.length===1 && !damaged.message.tools[0].ok,'corrupt stream cannot open a question');
 const disabled=a.session({askUser:false,visualization:false},{ask:()=>{throw new Error('unexpected call')}});
 ok(!(await disabled.run(ask)).ok && !(await disabled.run(viz)).ok,'settings block calls even when a model requests a hidden tool');
 const afterBudget=await chatWithToolRounds([
   toolRound(call('web_search',{query:'catalogue'},'search')),
   toolRound(call('read_webpage',{url:'https://example.org/a'},'read_a')),
   toolRound(call('read_webpage',{url:'https://example.org/b'},'read_b')),
   [chunk({content:'Done.'}),chunk({},'stop'),'[DONE]']
 ]);
 const remaining=afterBudget.requests[3].tools.map(t=>t.function.name);
 ok(afterBudget.requests[2].tools.some(t=>t.function.name==='read_webpage') &&
    remaining.includes('calculate') && !remaining.includes('read_webpage') && !remaining.includes('web_search'),
    'only the exhausted web tools are withdrawn in the following round');
 const parallel=await chatWithToolRounds([
   toolRound(...['a','b','c','d'].map(id=>call('read_webpage',{url:'https://example.org/'+id},id))),
   [chunk({content:'Answer based on available pages.'}),chunk({},'stop'),'[DONE]']
 ]);
 ok(parallel.message.tools[3].state==='skipped' && parallel.calls.length===3 &&
    parallel.requests[1].messages.filter(m=>m.role==='tool').length===3,'over-budget parallel call has no fake tool result');
 const show=fixture().ctx;
 show.tr=(key,fallback,params)=>params ? key+' '+params.n : key;
 vm.runInContext(app.split('\n').find(line=>line.startsWith('const esc = ')),show);
 vm.runInContext(app.slice(app.indexOf('function toolDisplayName('),app.indexOf('function toolSourceLabel(')),show);
 const past={name:'web_search',local:true,server:'TinyStrata',state:'done',ok:true};
 for(const [provider,caption] of Object.entries({brave:'Brave検索',ddgs:'DuckDuckGo検索',tavily:'Tavily検索'})){
   const tool={...past,provider:'old',result:JSON.stringify({provider})};
   const details=show.toolDetails(tool);
   ok(!details.server && show.toolDisplayName(tool,details.searchName)===caption,'result provider takes precedence over the current settings: '+provider);
 }
 const query='aaa   bbb <tag> & "指定"', saved={...past,arguments:{query}};
 ok(show.toolPreviewHtml(saved,'')==='「<bdi>aaa bbb &lt;tag&gt; &amp; &quot;指定&quot;</bdi>」' && saved.arguments.query===query,'only the search preview is quoted and escaped');
 ok(show.toolPreviewHtml({...saved,local:false},'')===show.toolPreviewHtml(saved,'') &&
    show.toolPreviewHtml(past,'')==='' && show.toolPreviewHtml({...saved,server:'external',local:false},'external')==='external',
    'old local queries use the same brackets while empty and external previews are unchanged');
 ok(show.toolPreviewHtml({...past,name:'read_webpage',arguments:{url:'https://example.org'}},'')==='https://example.org','page URLs do not get search brackets');
 ok(show.toolDetails({...past,provider:'ddgs',state:'running'}).hint.includes('Yahoo!'),'DDGS discloses other search engines');
 ok(show.toolDetails({...past,provider:'tavily',state:'running'}).searchName==='Tavily検索' &&
    !show.toolDetails({...past,result:'{}'}).searchName && !show.toolDetails({...past,name:'read_webpage'}).searchName &&
    !show.toolDetails({...past,name:'calculate'}).searchName,'local tools do not invent a provider');
 ok(show.toolDetails({server:'adapter',name:'web_search',state:'done'}).server==='adapter','external tool labels stay intact');
 const legacy={...past,name:'read_webpage',state:'error',ok:false,
   result:JSON.stringify({error:'Web lookup limit reached for this reply',code:'tool_error'})};
 ok(show.toolDetails(legacy).state==='skipped' && show.toolDetails(legacy).reason.endsWith(' 3') &&
    legacy.state==='error','saved lookup limits are displayed as skipped without rewriting history');
 const missingPage={...legacy,result:JSON.stringify({error:'HTTP 404',code:'http_error'})};
 ok(show.toolDetails(missingPage).state==='error' && show.toolDetails(missingPage).reason==='HTTP 404','actual page errors retain the site status');
 const cancelled=new AbortController();cancelled.abort();
 await assert.rejects(a.session({}).run(call('get_current_time',{}),cancelled.signal),e=>e.name==='AbortError');checks++;
 f.calls.length=0;
 const collected=new Map();
 a.mergeCalls(collected,[{index:0,id:'call_a',function:{name:'web_search',arguments:'{"que'}}]);
 const merged=a.mergeCalls(collected,[{index:0,function:{arguments:'ry":"hello"}'}}]);
 ok(a.parseCall(merged[0]).query==='hello','split streamed arguments reconstruct correctly');
 const wrapped=fixture(), local=wrapped.api.session({webSearch:true});
 const encoded=call('web_search',JSON.stringify({query:'00123'}),'double');
 ok((await local.run(encoded)).ok && JSON.parse(wrapped.calls[0].options.body).query==='00123',
   'double encoding is unwrapped once and numeric-looking search terms stay text');
 ok((await local.run(call('web_search',{query:'00123'}))).skipped && wrapped.calls.length===1,
   'normalized calls share the normal duplicate check');
 ok(!(await wrapped.api.session({webSearch:false}).run(encoded)).ok && wrapped.calls.length===1,
   'an extra encoding cannot re-enable a disabled tool');
 const numericOptions=call('ask_user',JSON.stringify({questions:[{question:'部署コードは？',options:['001','002']}]}));
 const checked=await wrapped.api.session({},{ask:async(id,spec)=>spec}).run(numericOptions);
 ok(checked.ok && JSON.parse(checked.text).questions[0].options[0]==='001','choice codes remain text');
 const fenceArgs=text=>'```json\r\n'+text+'\r\n```';
 const wrappedChart={...viz,arguments:fenceArgs(JSON.stringify({
   type:'bar',title:'2026',labels:['001','002'],values:['120','80.5'],base:['100','-20'],
   slider:{label:'部数',min:'1',max:'20',step:'0.5',value:'3'}
 }))};
 const chartReply=await chatWithToolRounds([toolRound(wrappedChart),[chunk({content:'試算結果です。'},'stop'),'[DONE]']]);
 const normalized={type:'bar',title:'2026',labels:['001','002'],values:[120,80.5],base:[100,-20],
   slider:{label:'部数',min:1,max:20,step:0.5,value:3}};
 const toolView=chartReply.message.tools[0], history=chartReply.requests[1].messages.at(-2);
 ok(toolView.ok && JSON.stringify(toolView.arguments)===JSON.stringify(normalized) &&
   history.tool_calls[0].function.arguments===JSON.stringify(normalized),
   'chart, saved arguments and next model input use the same typed values');
 const literal='print("00123")  # ```json';
 const pythonCall=call('run_python',{code:literal});
 ok((await local.run({...pythonCall,arguments:fenceArgs(pythonCall.arguments)})).ok &&
   wrapped.executed.length===1 && wrapped.executed[0]===literal,'the Python string itself is never rewritten');
 const rejected=fixture();
 for(const raw of [fenceArgs(pythonCall.arguments).slice(0,-1),'説明 '+fenceArgs(pythonCall.arguments),
   fenceArgs(pythonCall.arguments)+' 続き',fenceArgs(pythonCall.arguments.slice(0,-1)),
   JSON.stringify(JSON.stringify(pythonCall.arguments)),pythonCall.arguments+pythonCall.arguments,
   '```python\n'+pythonCall.arguments+'\n```','null','[]','{"code":123}']){
   ok(!(await rejected.api.session({}).run({...pythonCall,arguments:raw})).ok,
     'incomplete, ambiguous or unrelated wrappers are not executed');
 }
 ok(!rejected.calls.length && !rejected.executed.length,'rejected calls do not even prepare Python');
 for(const value of ['','01','1,000','0x10','1e999','1.23円','true','1.0000000001','999999999999.000000001',
   '1000000000001',true,null,[]]){
   const invalid=call('render_visualization',{...normalized,values:[value,'1']});
   ok(!(await wrapped.api.session({}).run(invalid)).ok,'invalid or lossy values cannot become chart numbers');
 }
 const cutCall=await chatWithToolRounds([[toolRound(encoded)[0],chunk({},'length'),'[DONE]']]);
 ok(!cutCall.calls.length && cutCall.requests.length===1,'a complete JSON string does not override a truncated stream');
 assert.throws(()=>a.parseCall({...encoded,name:'external_mcp'}));checks++;
 assert.throws(()=>a.mergeCalls(new Map(),[{index:0,function:{name:'get_current_time',arguments:false}}]));checks++;
 assert.throws(()=>a.mergeCalls(new Map(),[{index:999,function:{name:'web_search'}}]));checks++;
 assert.throws(()=>a.mergeCalls(new Map(),[{index:0,function:{arguments:'x'.repeat(110001)}}]));checks++;
 assert.throws(()=>a.parseCall(call('web_search',{},'')));checks++;
 let session=a.session({webSearch:true},{headers:()=>({'Content-Type':'application/json'})});
 let r=await session.run(call('web_search',{query:'Official docs'}));
 ok(r.ok&&r.sources.length===1&&f.calls.length===1,'search result and citations returned');
 r=await session.run(call('web_search',{query:'  official   DOCS '}));
 const duplicate=show.toolDetails({...past,provider:'brave',state:'skipped',ok:false,result:r.text});
 ok(!r.ok&&r.skipped&&!duplicate.server&&!duplicate.searchName&&duplicate.reason==='localTools.duplicateLookup'&&f.calls.length===1,'duplicate search is skipped without a provider request');
 const providerError=fixture();
 providerError.ctx.fetch=async()=>({ok:false,status:503,json:async()=>({error:{code:'authentication',message:'Rejected',provider:'tavily'}})});
 const failedSearch=await providerError.api.session({webSearch:true}).run(call('web_search',{query:'Catalogue'}));
 const failedTool={...past,state:'error',ok:false,provider:'ddgs',result:failedSearch.text};
 ok(show.toolDetails(failedTool).searchName==='Tavily検索' && !show.toolDetails({...failedTool,result:'{}'}).searchName,
    'failed searches use only a confirmed provider from the response');
 await session.run(call('web_search',{query:'second'}));
 r=await session.run(call('web_search',{query:'third'}));
 ok(!r.ok&&f.calls.length===2,'search budget includes failed/repeated attempts');
 session=a.session({webSearch:false,codeExecution:false});
 r=await session.run(call('web_search',{query:'secret'}));
 ok(!r.ok&&f.calls.length===2,'disabled tool cannot run');
 f=fixture();a=f.api;session=a.session({codeExecution:false});
 r=await session.run(call('run_python',{code:'print(6*7)'}));
 ok(r.ok&&r.images.length===1&&!r.text.includes('data:image'),'Python works with a retired false preference and binary exports stay separate from context');
 await session.run(call('run_python',{code:'print(1)'}));
 ok(f.calls.filter(c=>c.url.endsWith('/prepare')).length===1&&f.executed.length===2,'runtime preparation is cached for this page');
 await session.run(call('run_python',{code:'print(2)'}));
 r=await session.run(call('run_python',{code:'print(3)'}));
 ok(!r.ok&&f.executed.length===3,'Python loop has a per-reply budget');
 const controller=new AbortController();controller.abort();
 await assert.rejects(a.executePython('print(0)',{signal:controller.signal}),e=>e.name==='AbortError');checks++;
 const sum=a.combined([{usage:{prompt_tokens:100,completion_tokens:5,prompt_tokens_details:{cached_tokens:90}},timings:{prompt_n:10,prompt_ms:10,cache_n:90,predicted_n:5,predicted_ms:100}},
  {usage:{prompt_tokens:120,completion_tokens:15,prompt_tokens_details:{cached_tokens:100}},timings:{prompt_n:20,prompt_ms:20,cache_n:100,predicted_n:15,predicted_ms:400}}]);
 ok(sum.usage.completion_tokens===20&&sum.usage.prompt_tokens===220&&sum.timings.cache_n===190,'multi-round token/cache counts are cumulative');
 ok(sum.timings.predicted_per_second===40&&sum.timings.prompt_per_second===1000,'rates use pooled time, not per-round averages');
 const mcp=a.combined([{usage:{prompt_tokens:100,completion_tokens:50},timings:{prompt_n:100,prompt_ms:10,predicted_n:5,predicted_ms:100}}]);
 ok(mcp.usage.completion_tokens===50&&mcp.timings.predicted_per_second===undefined&&mcp.timings.predicted_n===undefined,'partial MCP native timing cannot label a cumulative reply rate');
 const missing=a.combined([{usage:{completion_tokens:5},timings:{predicted_n:5,predicted_ms:100}},{usage:{completion_tokens:20}}]);
 ok(missing.usage.completion_tokens===25&&!missing.timings,'a round without timings cannot be omitted from a pooled native rate');
 ok(a.safeURL('https://example.org/docs')==='https://example.org/docs'&&!a.safeURL('javascript:alert(1)')&&!a.safeURL('http://127.0.0.1/admin')&&!a.safeURL('http://user:password@example.org/'),'citations reject unsafe links');
 ok(a.safeImage('data:image/png;base64,AAAA')&&!a.safeImage('data:image/svg+xml;base64,AAAA'),'only raster data URLs can be displayed');
 let active=0,peak=0;
 await a.mapLimit([1,2,3,4],2,async()=>{active++;peak=Math.max(peak,active);await new Promise(r=>setTimeout(r,2));active--;});
 ok(peak===2&&active===0,'parallel execution obeys configured concurrency');
 const wrapupWithUnhandledCall=toolRound(call('calculate',{expression:'9+9'},'final_call'));
 const rounds=await chatWithToolRounds([
   toolRound(call('calculate',{expression:'2*21'},'calc1')),
   toolRound(call('calculate',{expression:'50-8'},'calc2')),
   toolRound(call('get_current_time',{},'clock')),
   toolRound(call('run_python',{code:'print(42)'},'python')),
   [chunk({content:'The verified result is 42.'}),...wrapupWithUnhandledCall],
 ],{compactFinal:true});
 checkFinalRequest(rounds);
 ok(rounds.requests.length===5&&rounds.message.text==='The verified result is 42.'&&rounds.message.localToolLimit,
   'four usable rounds are followed by one answer and a limit indication');
 ok(rounds.calls.filter(call=>call.url==='local-ui/calculate').length===2,'an unoffered call in the final round does not execute');
 ok(rounds.requests.at(-1).messages.filter(m=>m.role==='tool').length===4,'the final round retains every completed tool result');
 ok(rounds.summaries.length===1&&rounds.summaries[0].every(m=>m.content!==rounds.api.wrapUpMessage),
   'the final answer instruction is not included in the durable context summary');
 const repeated=await chatWithToolRounds([
   toolRound(call('calculate',{expression:'21+21'},'evidence')),
   toolRound(call('calculate',{expression:'1/0'},'bad1')),
   toolRound(call('calculate',{expression:'1/0'},'bad2')),
   [chunk({content:'42, but the other calculation failed.'},'stop'),'[DONE]'],
 ],{localReply:(execute,url,options)=>JSON.parse(options.body).expression==='1/0'
   ?{ok:false,status:400,json:async()=>({error:'Division by zero'})}:execute(url,options)});
 checkFinalRequest(repeated);
 ok(repeated.requests.length===4&&repeated.message.localToolRepeatedFailure&&!repeated.message.localToolLimit,
   'two identical definitive failures reach the final round before the round cap');
 const transient=await chatWithToolRounds([
   toolRound(call('web_search',{query:'Initial search'},'retry1')),
   toolRound(call('web_search',{query:'Refined search'},'retry2')),
   [chunk({content:'Answer with the refined results.'},'stop'),'[DONE]'],
 ],{localReply:(execute,url,options)=>JSON.parse(options.body).query==='Initial search'
   ?{ok:false,status:429,json:async()=>({error:{code:'rate_limited',message:'Try again',retry_after:1}})}:execute(url,options)});
 ok(transient.requests.length===3&&transient.calls.length===1&&transient.requests.at(-1).strata_mcp===true&&
   !transient.message.localToolRepeatedFailure&&!transient.message.error,'a transient search failure leaves an alternate query available');
 const completedMcp=[
   {strata_mcp:{event:'call',id:'mcp_tool',name:'mcp__inspect',round:1,arguments:{}}},
   {strata_mcp:{event:'result',id:'mcp_tool',ok:true,text:'Verified MCP result'}},
   {strata_mcp:{event:'limit',max_rounds:1}},
 ];
 const mcpLimit=await chatWithToolRounds([
   [...completedMcp,chunk({},'stop'),'[DONE]'],
   [chunk({content:'Answer with the MCP result.'},'stop'),'[DONE]'],
 ]);
 checkFinalRequest(mcpLimit);
 ok(mcpLimit.requests.length===2&&mcpLimit.requests.at(-1).messages.some(m=>m.role==='tool'&&m.content==='Verified MCP result'),
   'a completed server MCP limit allows one answer using its prior result');
 ok(mcpLimit.saved.slice(0,-1).some(value=>value.includes('Verified MCP result')),
   'the completed MCP result is saved before the one-shot follow-up can be interrupted');
 for(const incomplete of [[],['abort'],[{error:{message:'Provider failed'}}]]){
   const ended=await chatWithToolRounds([[...completedMcp,...incomplete]]);
   ok(ended.requests.length===1,'disconnect, explicit abort and stream errors all prevent a new request');
 }
 console.log(`PASS ${checks} local-tool protocol checks`);
}
main().catch(error=>{console.error(error);process.exitCode=1;});
