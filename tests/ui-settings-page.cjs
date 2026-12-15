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
  loadHealth:async()=>{}, refreshModelCatalog(){}, outputs(){}, setBusy(){}, setChatList(){}, StrataMath:{reset(){}},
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
