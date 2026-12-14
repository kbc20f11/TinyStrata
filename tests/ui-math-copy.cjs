"use strict";
const assert = require("node:assert/strict");
// The renderer's startup deadline need not keep the test process alive.
const timer = global.setTimeout;
global.setTimeout = (...args) => timer(...args).unref();
let copy, selection;
global.document = {addEventListener(type, handler) { if (type === "copy") copy = handler; }};
global.getSelection = () => selection;
global.StrataMathAdapter = {initialize() {}, render() {
  return {ok: true, element: {cloneNode() { return {textContent: "duplicate glyphs"}; }}};
}};
const math = require("../ui/web/math.js");

async function check(raw) {
  const [part] = math.split(raw);
  const slot = {
    dataset: {display: part.display ? "1" : "0", math: encodeURIComponent(part.source)},
    textContent: raw, replaceChildren(node) { this.textContent = node.textContent; }
  };
  const owner = {querySelectorAll: () => [slot], contains: () => true};
  math.hydrate(owner);
  await math.result(part.source, part.display);
  math.hydrate(owner); // A second hydration must never store the rendered glyphs as source.
  assert.equal(slot.dataset.mathRaw, raw);
  const fragment = {querySelectorAll(selector) {
    return selector === ".chat-math[data-math-raw]" ? [{
      dataset: slot.dataset, replaceWith(value) { fragment.textContent = "式 " + value; }
    }] : [];
  }};
  const node = {nodeType: 1, closest: selector => selector === ".st-bubble" ? owner : slot};
  const range = {
    commonAncestorContainer: node, startContainer: node, endContainer: node,
    intersectsNode: () => true,
    setStartBefore(first) { assert.equal(first, slot); this.before = true; },
    setEndAfter(last) { assert.equal(last, slot); this.after = true; },
    cloneContents() { assert(this.before && this.after); return fragment; }
  };
  selection = {rangeCount: 1, getRangeAt: () => ({cloneRange: () => range})};
  let text, prevented = false;
  const event = {clipboardData: {setData(type, data) {
    assert.equal(type, "text/plain"); text = data;
  }}, preventDefault() { prevented = true; }};
  copy(event);
  assert.equal(text, "式 " + raw);
  assert(prevented);
  assert.equal(slot.textContent, "duplicate glyphs");
  prevented = false;
  copy({...event, target: {closest: () => ({})}}); // Text field and copy button fallback
  range.intersectsNode = () => false;
  copy(event); // A selection elsewhere in the same answer
  assert(!prevented);
}
(async () => {
  for (const raw of ["$x^2$", "$$\\frac{1}{2}$$", "\\(a+b\\)", "\\[x^2 + y^2\\]"]) await check(raw);
  console.log("Inline and block math copy checks passed");
})().catch(error => { console.error(error); process.exitCode = 1; });
