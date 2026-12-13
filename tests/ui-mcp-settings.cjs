"use strict";
// Run the actual status renderer with /mcp responses. No MCP process is launched.
const assert = require("node:assert/strict"), fs = require("node:fs"), path = require("node:path"), vm = require("node:vm");
const read = name => fs.readFileSync(path.join(__dirname, "../ui/web", name), "utf8");
const app = read("app.js");
const nodes = Object.fromEntries([...read("index.html").matchAll(/ id="([^"]+)"/g)].map(([,id]) => [id, {}]));
const ctx = vm.createContext({document: {getElementById: id => nodes[id]}, headers: () => ({}),
  clearTimeout, setTimeout, tab: "chat"});
vm.runInContext(read("i18n.js") + "\njapaneseMessages = " + read("locales/ja.json") + ";\n" +
  app.slice(0, app.indexOf("const store =")) +
  app.slice(app.indexOf("let mcpInfo ="), app.indexOf("function inline(s)")), ctx);
const reply = (servers, tools = 0) => ({ok: true, json: async () => ({servers, tools})});
const show = async response => {
  ctx.fetch = async () => response;
  await ctx.loadMcp();
};
const tab = nodes["settings-tab-tools"], list = nodes["mcp-settings-list"], status = nodes["mcp-settings-status"];
async function check() {
  await show(reply([]));
  assert.ok(!tab.hidden && nodes["mcp-row"].hidden && nodes["mcp-card"].hidden);
  assert.match(status.textContent, /設定されていません/);
  assert.doesNotMatch(status.textContent, /モニター/);
  const servers = [
    {name:"one", status:"ready", tools:[{tool:"read"}]},
    {name:"two", status:"stopped", tools:[{tool:"search"}]},
    {name:"three", status:"failed", error:"broken <server>", tools:[]},
  ];
  await show(reply(servers, 2));
  assert.ok(!tab.hidden && !nodes["mcp-row"].hidden && !list.hidden);
  assert.equal(status.textContent, nodes["mcp-sum"].textContent);
  assert.match(status.textContent, /1 \/ 3.*2 件/);
  assert.equal(list.innerHTML, nodes["mcp-list"].innerHTML);
  assert.match(list.innerHTML, /接続済み.*read.*停止.*search.*失敗.*broken &lt;server&gt;/);
  assert.equal(vm.runInContext("mcpInfo.tools", ctx), 2);
  ctx.tab = "settings";
  nodes["settings-tools"].hidden = false;
  await show({ok:false, status:503});
  assert.match(status.textContent, /取得できません/);
  assert.ok(list.hidden && !tab.hidden);
  let finish;
  ctx.fetch = () => new Promise(resolve => {finish = resolve;});
  const stale = ctx.loadMcp();
  await show(reply([]));
  finish(reply(servers, 2));
  await stale;
  assert.ok(!tab.hidden && nodes["mcp-row"].hidden && list.hidden);
  assert.match(status.textContent, /設定されていません/);
  ctx.tab = "chat";
  ctx.renderMcp();
  assert.ok(!tab.hidden, "the tools category stays available without an MCP server");
}
check().catch(error => { console.error(error); process.exitCode = 1; });
