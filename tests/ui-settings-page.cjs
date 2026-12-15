"use strict";
// Exercise the live page handlers in isolation. No real settings are read or written.
const assert = require("node:assert/strict"), fs = require("node:fs"), path = require("node:path"), vm = require("node:vm");
const {create} = require("../ui/web/model-preferences.js");
const app = fs.readFileSync(path.join(__dirname, "../ui/web/app.js"), "utf8");
const sections = ["general", "chat", "search", "tools", "connection", "about"];
const nodes = new Map(), writes = new Map();
let focused, denied = false;
function $(id) {
  if (!nodes.has(id)) nodes.set(id, {
    id, dataset:{}, querySelectorAll:() => [],
    setAttribute(k,v) { this[k] = v; }, getAttribute(k) { return this[k]; },
    focus() { focused = id; }, scrollIntoView() {}, blur() { this.onchange(); },
  });
  return nodes.get(id);
}
const tabs = $("settings-tabs").children = sections.map(section => {
  const button = $("settings-tab-" + section);
  button.textContent = section;
  button.setAttribute("aria-controls", "settings-" + section);
  return button;
});
const modes = $("s-busy").children = ["wait","queue","interject"].map(v => Object.assign($(v), {dataset:{v}}));
const profiles = {qwen:{temperature:0, thinkingBudget:8192}, gemma:{temperature:.8, thinkingBudget:null}};
const defaults = {askUser:true, visualization:true, show:true, math:true, chatList:true, autoCompact:true, mcp:true, whileBusy:"wait"};
const preferences = create({modelPreferences:profiles}, defaults);
const location = {hash:""};
const ctx = {
  $, location, preferences, settings:preferences.forModel("qwen"), tab:"settings", lastMetrics:null,
  toolSettingsSaving:false, toolsLoadEpoch:0, pending:null, busy:null, apiKey:"fixture-only",
  history:{replaceState(a,b,hash) { location.hash = hash; }}, matchMedia:()=>({matches:false, addEventListener(){}}),
  store:{set(key,value) { if (!denied) writes.set(key,value); return !denied; }},
  renderMcp(){}, loadMcp(){}, loadGlobalTools(){}, renderLocalToolStatus(){}, renderConnection(){}, renderAbout(){},
  loadHealth:async()=>{}, refreshModelCatalog(){}, refreshDesktopUpdate(){}, outputs(){}, setBusy(){}, setChatList(){}, StrataMath:{reset(){}},
  tr:(_,text)=>text,
};
vm.runInNewContext(app.slice(app.indexOf("const checked = (id)"), app.indexOf("function loadDrawer(")) +
  app.slice(app.indexOf("const settingsTabs ="), app.indexOf("async function start()")), ctx);
function selected(section) {
  assert.equal($("settings-section-title").textContent, section);
  assert.equal(location.hash, section === "general" ? "#settings" : "#settings/" + section);
  assert.equal(focused, "settings-tab-" + section);
  for (const name of sections) {
    const button = $("settings-tab-" + name);
    assert.equal(button["aria-selected"], String(section === name));
    assert.equal(button.tabIndex, section === name ? 0 : -1);
    assert.equal($("settings-" + name).hidden, section !== name);
  }
}
// Use Fetch's actual header validation with the production connection settings.
ctx.TextEncoder = TextEncoder;
vm.runInNewContext(app.slice(app.indexOf("function headers(json"), app.indexOf("let health =")), ctx);
ctx.enterSettings();
selected("general");
$("settings-body").scrollTop = 320;
tabs[0].onkeydown({key:"End", preventDefault(){}});
selected("about");
assert.equal($("settings-body").scrollTop, 0);
assert.equal($("settings-status").textContent, "");
tabs.at(-1).onkeydown({key:"ArrowDown", preventDefault(){}});
selected("general");
assert.equal(writes.size, 0);
for (const [section, id, name] of [["general","s-list","chatList"],["chat","s-show","show"],
  ["chat","s-math","math"],["chat","s-compact","autoCompact"],["tools","s-mcp","mcp"],
  ["tools","s-ask-user","askUser"],["tools","s-visualization","visualization"]]) {
  $("settings-tab-" + section).onclick();
  $(id).onclick();
  selected(section);
  assert.equal($(id)["aria-checked"], "false");
  assert.equal(writes.get("sampling")[name], false);
}
$("settings-tab-chat").onclick();
modes[1].onclick();
const saved = writes.get("sampling");
assert.equal(saved.whileBusy, "queue");
assert.deepEqual(saved.modelPreferences, profiles);
assert.equal(create(saved, defaults).forModel("gemma").whileBusy, "queue");
denied = true;
modes[2].onclick();
assert.ok($("settings-error").textContent);
assert.equal(writes.get("sampling").whileBusy, "queue");
denied = false;
$("settings-tab-connection").onclick();
const key = $("api-key");
assert.equal(key.placeholder, "●".repeat(10));
assert.equal(key.value, "");
key.value = "replacement";
key.oninput();
assert.match($("settings-status").textContent, /Enter/);
const enter = {key:"Enter", currentTarget:key, preventDefault(){}};
key.onkeydown({...enter, isComposing:true});
key.onkeydown({...enter, keyCode:229});
assert.ok(!writes.has("apikey"));
key.onkeydown(enter);
assert.equal(writes.get("apikey"), "replacement");
assert.doesNotMatch($("settings-status").textContent, /Enter/);
assert.equal(key.value, "");
key.value = "replacement";
key.oninput();
key.onchange();
assert.doesNotMatch($("settings-status").textContent, /Enter/);
key.value = "unfinished";
key.oninput();
key.value = "";
key.oninput();
assert.doesNotMatch($("settings-status").textContent, /Enter/);
assert.equal(writes.get("apikey"), "replacement");
$("api-key-clear").onclick();
assert.equal($("api-key-delete").hidden, false);
$("api-key-keep").onclick();
assert.equal(writes.get("apikey"), "replacement");
$("api-key-clear").onclick();
$("api-key-confirm").onclick();
assert.equal(writes.get("apikey"), "");
assert.ok($("api-key-clear").hidden && $("api-key-delete").hidden);
assert.equal(new Headers(ctx.headers()).has("Authorization"), false);
for (const fixture of ["local-key", "試験用-東京", "開発-α-🔑", "café"]) {
  key.value = fixture;
  key.onchange();
  const request = new Headers(ctx.headers(true));
  assert.equal(Buffer.from(request.get("Authorization"), "latin1").toString("utf8"), "Bearer " + fixture);
  assert.equal(request.get("Content-Type"), "application/json");
  assert.equal(writes.get("apikey"), fixture);
  assert.equal(key.value, "");
  assert.equal(key.placeholder, "●".repeat(10));
}
$("api-key-clear").onclick();
$("api-key-confirm").onclick();
key.value = $("s-search-key").value = "uncommitted";
ctx.leaveSettings();
assert.equal(key.value, "");
assert.equal($("s-search-key").value, "");
ctx.enterSettings("unknown");
selected("general");

// Use the actual update controls, with a fake local status endpoint and clock.
(async function testDesktopUpdate() {
  const dialog = $("update-dialog"), button = $("update-action"), auto = $("update-auto");
  const status = $("update-status"), badge = $("tab-btn-settings");
  for (const element of [badge, $("settings-tab-about"), status]) {
    element.toggleAttribute = function (name, value) { this[name] = value; };
    element.removeAttribute = function (name) { delete this[name]; };
  }
  button.classList = { toggle() {} };
  dialog.showModal = () => { dialog.open = true; };
  dialog.close = () => { dialog.open = false; };
  $("settings-about").hidden = false;
  $("input").value = "";
  const calls = [];
  let response, delay;
  Object.assign(ctx, {
    document: {addEventListener() {}}, setTimeout(fn, ms) { delay = ms; }, clearTimeout() { delay = null; },
    modelOperationBusy: () => !!ctx.busy, modelDeleting: null, modelDownloads: new Map(), downloadIsActive() {},
    attachments: [], composerDrafts: new Map(), composerDraft: {}, downloadSize: n => n + " B",
    StrataLocalTools: {async json(path, options) {
      assert.equal(path, "local-ui/update");
      if (options.method) {
        assert.equal(options.method, "POST");
        assert.deepEqual(Object.keys(options.headers()), ["Content-Type"]);
        calls.push(options.body);
      }
      if (response instanceof Error) throw response;
      return response;
    }},
  });
  vm.runInNewContext(app.slice(app.indexOf("function initDesktopUpdate()"), app.indexOf("const refreshDesktopUpdate =")), ctx);
  const refresh = ctx.initDesktopUpdate();
  response = {state:"unsupported"};
  await refresh();
  assert.equal($("app-update").hidden, true);
  assert.equal(delay, null);
  response = {state:"current", auto:true, current:"v1.0.0.0"};
  await refresh();
  assert.equal($("app-update").hidden, false);
  assert.equal($("update-version").textContent, response.current);
  assert.equal(auto["aria-checked"], "true");
  assert.ok(delay >= 60000);
  response = {...response, auto:false};
  await auto.onclick();
  assert.equal(calls.at(-1).enabled, false);
  assert.equal(auto["aria-checked"], "false");
  response = {...response, state:"checking"};
  await Promise.all([button.onclick(), button.onclick()]);
  assert.deepEqual(calls.map(c => c.action), ["auto", "check"]);
  assert.equal(button.disabled, true);
  response = {...response, state:"downloading", version:"v1.0.0.1", total:1024, received:512};
  await refresh();
  assert.match(status.textContent, /50%/);
  assert.equal($("update-progress").value, 512);
  response = {...response, state:"ready"};
  ctx.busy = {};
  await refresh();
  assert.equal(badge["data-update-ready"], true);
  assert.equal(button.disabled, true);
  ctx.busy = null;
  ctx.composerDrafts.set("other", {text:"ほかのチャットの入力", attachments:[]});
  await refresh();
  assert.match(status.textContent, /未送信/);
  assert.equal(button.disabled, true);
  ctx.composerDrafts.clear();
  await refresh();
  $("input").value = "クリック直前の下書き";
  await button.onclick();
  assert.equal(calls.length, 2);
  $("input").value = "";
  await refresh();
  const ready = response;
  for (const code of [409, 503]) {
    response = Object.assign(new Error("準備できません"), {status:code});
    await button.onclick();
    assert.equal(dialog.open, false);
    assert.equal(button.textContent, "再試行");
    assert.equal(status.textContent, "準備できません");
    response = ready;
    await button.onclick();
    assert.equal(calls.at(-1).action, "check");
  }
  response = {...ready, state:"installing"};
  const count = calls.length;
  await Promise.all([button.onclick(), button.onclick()]);
  assert.equal(calls.length, count + 1);
  assert.equal(calls.at(-1).action, "install");
  assert.equal(dialog.open, true);
  response = {...ready, state:"error", error:"更新が中断されました。"};
  await refresh();
  assert.equal(dialog.open, false);
  assert.equal(status.textContent, response.error);
})().catch(error => { console.error(error); process.exitCode = 1; });
