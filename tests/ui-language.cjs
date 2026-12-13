'use strict';
// Use the shipped scripts with a foreign browser locale and an old saved preference.
const fs = require('node:fs'), path = require('node:path'), vm = require('node:vm');
const assert = require('node:assert/strict');
const web = path.join(__dirname, '../ui/web');
const read = file => fs.readFileSync(path.join(web, file), 'utf8');
const messages = JSON.parse(read('locales/ja.json'));
const {MODELS} = require(path.join(web, 'model-library.js'));
const app = read('app.js');

async function checkMessages() {
  assert.deepEqual(fs.readdirSync(path.join(web, 'locales')).filter(n => n.endsWith('.json')), ['ja.json']);
  const ctx = vm.createContext({
    navigator: {language: 'en-US'}, location: new URL('http://localhost/?lang=fr'),
    localStorage: {getItem: () => '"de"'},
    fetch: async url => {
      assert.equal(url.split('?')[0], 'web/locales/ja.json');
      return {ok:true, json:async () => messages};
    },
  });
  vm.runInContext(read('i18n.js'), ctx);
  await ctx.loadJapaneseMessages();
  assert.equal(ctx.tr('chat.you', 'You'), 'あなた');
  assert.equal(ctx.tr('hist.hidden', null, {n:3}), '3 件のメッセージを非表示');
  assert.equal(ctx.tr('model.downloadTitle', null, {model:'$&'}), '$&のダウンロード');
  assert.match(ctx.tr('model.proofreadConfirm', null, {size:'3.35 GB'}), /Gemma 4 E2B（3\.35 GB）/);
  assert.equal(ctx.tr('does.not.exist', 'English'), '不明');
  for (const model of MODELS) {
    assert.match(ctx.tr(model.descriptionKey), /[ぁ-んァ-ン一-龠]/);
    assert.equal(ctx.tr(model.descriptionKey), model.descriptionFallback);
  }
  for (const page of ['index.html', 'startup.html']) {
    assert.match(read(page), /<html lang="ja"/);
    assert.doesNotMatch(read(page), /id="lang"|data-i18n/);
  }
  assert.doesNotMatch(app, /setLanguage|urlLang|StrataI18n|\$\("lang"\)/);
  // Run the real startup failure path. Only the retry button reloads the page.
  let reloads = 0, nodes;
  ctx.location = {reload() { reloads++; }};
  ctx.document = {
    body:{replaceChildren(panel) { nodes = panel.items; }},
    createElement:() => ({setAttribute(){}, focus(){}, append(...items){ this.items = items; }}),
  };
  ctx.console = {error() {}};
  vm.runInContext(app.slice(app.indexOf('async function start()'), app.lastIndexOf('start();')), ctx);
  for (const response of [{ok:false,status:503}, {ok:true,json:async()=>({})}]) {
    ctx.fetch = async () => response;
    nodes = null;
    await ctx.start();
    assert.match(nodes[0].textContent, /読み込めませんでした/);
    assert.equal(nodes[1].textContent, '再試行');
    nodes[1].onclick();
  }
  assert.equal(reloads, 2);

  // Historical tools may have a saved English name. Never translate third-party identifiers.
  vm.runInContext(app.slice(app.indexOf('function toolDisplayName('), app.indexOf('function toolPreview(')), ctx);
  const tool = {name:'web_search', tool:'Web search'};
  assert.equal(ctx.toolDisplayName({...tool, local:true}), 'ウェブ検索');
  assert.equal(ctx.toolDisplayName({...tool, server:'external'}), 'Web search');
}

async function checkStartup() {
  const elements = {}, handlers = {}, queue = [];
  const states = [{phase:'loading',model:'Qwen4'}, {phase:'failed',reason:'api',retry:true}, {phase:'ready'}];
  let retried = false, target = '';
  const ctx = {
    document:{getElementById:id => elements[id] = {addEventListener:(_,f)=>handlers[id]=f}},
    location:{pathname:'/startup', search:'?lang=pt-BR',hash:'#models',replace:url=>target=url},
    setTimeout:f=>{queue.push(f);return f;}, clearTimeout:f=>queue.splice(queue.indexOf(f),1),
    AbortController, performance, fetch:async (url,opts)=>{
      if (url.endsWith('/retry')) {assert.equal(opts.method,'POST'); retried = true;}
      return {ok:true, json:async()=>states.shift()};
    },
  };
  vm.runInNewContext(read('startup.js'), ctx);
  const tick = () => new Promise(resolve => setImmediate(resolve));
  await tick();
  assert.match(elements['startup-status'].textContent, /Qwen4を読み込んでいます/);
  await queue.shift()();
  assert.match(elements['startup-detail'].textContent, /ローカルAPIを起動できませんでした/);
  assert.equal(elements['startup-retry'].textContent, '再試行');
  await handlers['startup-retry']();
  await tick();
  assert.equal(retried, true);
  assert.equal(target, '/?lang=pt-BR#models');
}

Promise.all([checkMessages(),checkStartup()]).then(() => console.log('PASS Japanese UI and recovery'))
  .catch(error => {console.error(error); process.exitCode = 1;});
