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
vm.runInContext(slice(chats, "function renameChat(", "function setSidebar("), ctx);
const rename = () => ctx.renameChat({querySelector() { return {replaceWith() {}}; }}, {});
rename();
for (const key of ["Enter", "Escape"]) {
  assert.equal(press(key, {isComposing: true}), false);
  assert.equal(press(key, {keyCode: 229}), false);
}
assert.equal(rendered, 0);
press("Enter");
assert.equal(saved, 1);
rename();
press("Escape");
assert.equal(rendered, 2);
assert.equal(saved, 1);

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
  console.log("PASS composer and rename IME controls, untyped image files");
})().catch(error => { console.error(error); process.exitCode = 1; });
