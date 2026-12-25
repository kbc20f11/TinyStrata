// Exercise the same keyboard handlers and file sniffing as the chat page.
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path"), vm = require("node:vm");
const {File} = require("node:buffer");
const source = name => fs.readFileSync(path.join(__dirname, "../ui/web", name), "utf8");
const app = source("app.js"), chats = source("chats-ui.js");
const slice = (s, start, end) => s.slice(s.indexOf(start), s.indexOf(end, s.indexOf(start)));
let sent = 0, saved = 0, rendered = 0;
const handlers = {};
const input = {addEventListener(key, cb) { handlers[key] = cb; }, setAttribute() {}, focus() {}, select() {}};
const ctx = vm.createContext({File, $: () => input, send() { sent++; }, node: () => input,
  titleOf: () => "保存前", tr: key => key, renderSidebar() { rendered++; }, chatStore: {put() { saved++; }}});
vm.runInContext(slice(app, '$("input").addEventListener("keydown"', "function autosize("), ctx);
const press = (key, options) => {
  let consumed = false;
  handlers.keydown({key, preventDefault() { consumed = true; }, ...options});
  return consumed;
};
assert.equal(press("Enter", {isComposing: true}), false);
assert.equal(press("Enter", {keyCode: 229}), false);
assert.equal(press("Enter", {shiftKey: true}), false);
assert.equal(sent, 0);
assert.equal(press("Enter"), true);
assert.equal(sent, 1);
let titleFocused = 0;
const row = {dataset: {id: "chat"}, querySelector() { return {replaceWith() {}, focus() { titleFocused++; }}; }};
input.querySelectorAll = () => [row];
vm.runInContext(slice(chats, "function sidebarFocusAfterChange(", "function setSidebar("), ctx);
const rename = () => ctx.renameChat(row, {id: "chat"});
rename();
for (const key of ["Enter", "Escape"]) {
  assert.equal(press(key, {isComposing: true}), false);
  assert.equal(press(key, {keyCode: 229}), false);
}
assert.equal(rendered, 0);
press("Enter");
assert.equal(saved, 1);
assert.equal(titleFocused, 1);
rename();
press("Escape");
assert.equal(rendered, 2);
assert.equal(saved, 1);
assert.equal(titleFocused, 2);
rename();
handlers.blur();
assert.equal(titleFocused, 2, "clicking elsewhere must not move focus back to the title");
assert.equal(saved, 2);

vm.runInContext(slice(app, "function unknownFileType(", "async function addFiles("), ctx);
(async () => {
  for (const [signature, expected] of [
    ["\x89PNG\r\n\x1a\n", "image/png"], ["\xff\xd8\xff", "image/jpeg"],
    ["GIF89a", "image/gif"], ["RIFF1234WEBP", "image/webp"], ["BM1234\0\0\0\0", "image/bmp"],
    ["1234ftypavif", "image/avif"], ["BM test", ""], ["<svg>", ""], ["", ""]
  ]) {
    for (const type of ["", "application/octet-stream"]) {
      const original = new File([Buffer.from(signature, "latin1")], "写真.png", {type, lastModified: 42});
      const result = await ctx.imageAttachment(original);
      assert.equal(result.type, expected || type);
      assert.equal(result.name, original.name);
      assert.equal(result.lastModified, original.lastModified);
      assert.deepEqual(await result.arrayBuffer(), await original.arrayBuffer());
    }
  }
  const typed = new File(["GIF89a"], "notes.txt", {type: "text/plain"});
  assert.equal(await ctx.imageAttachment(typed), typed);
  const notices=[], added=[];
  Object.assign(ctx, {
    health: {images:false, vision_supported:true, vision_enabled:false, vision_paused_reason:"low_vram"},
    toast: (...args) => notices.push(args.join(" ")), saveComposerDraft:()=>({}),
    addDraftAttachment:(_, a)=>added.push(a),
    FileReader:class {
      readAsText(){ this.result="text"; this.onload(); }
      readAsDataURL(){ this.result="data:image/png;base64,AAAA"; this.onload(); }
    }
  });
  input.classList={remove(){}, add(){}};
  vm.runInContext(slice(app, "function visionTurnedOff(", "function apiMessages("), ctx);
  vm.runInContext(slice(app, "const TEXT_EXT =", "// ------------------------------------------------------------------ the model settings drawer"), ctx);
  const photo=new File(["GIF89a"], "photo.gif", {type:"image/gif"});
  const untyped=new File(["GIF89a"], "photo.gif");
  let blocked=0;
  const preventDefault=()=>{blocked++;};
  input.files=[photo,typed];
  input.onchange();
  handlers.drop({dataTransfer:{files:[untyped]},preventDefault});
  handlers.paste({clipboardData:{files:[photo],types:["Files"]},preventDefault});
  handlers.paste({clipboardData:{files:[],types:["text/plain"]},preventDefault});
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(blocked,2,"only drop and picture paste are consumed");
  assert.equal(notices.filter(s=>s.includes("VRAM不足")).length,3,"picker, drop and paste explain the pause");
  assert.deepEqual(added.map(a=>a.name),["notes.txt"],"a mixed selection still attaches the text file");
  Object.assign(ctx.health,{images:true, vision_enabled:true, vision_paused_reason:null});
  await ctx.addFiles([photo]);
  assert.equal(added.at(-1).kind,"image","images can be attached after recovery");
  console.log("PASS composer, rename IME, untyped image files and low-memory image suspension");
})().catch(error => { console.error(error); process.exitCode = 1; });
