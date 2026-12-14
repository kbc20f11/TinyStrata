"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require.resolve("../ui/web/ask-user.js");
const {definition, validate, render} = require(path);

const browser = {window: {}};
vm.runInNewContext(fs.readFileSync(path, "utf8"), browser);
assert.equal(typeof browser.window.StrataAskUser.render, "function");
assert.equal(definition.type, "function");
assert.equal(definition.function.name, "ask_user");
const schema = definition.function.parameters.properties.questions;
assert.deepEqual([schema.minItems, schema.maxItems], [1, 3]);
assert.deepEqual(schema.items.required, ["question", "options"]);

const first = {question: " 仕上がりは？ ", options: ["報告書", " 箇条書き "]};
const second = {question: "誰に共有しますか？", options: ["役員", "営業部", "開発部"]};
const third = {question: "分量は？", options: ["短く", "詳しく"]};
const spec = validate({questions: [first, second, third]});
const saved = JSON.stringify(spec);
assert.deepEqual(spec.questions[0], {question: "仕上がりは？", options: ["報告書", "箇条書き"]});
assert.equal(first.options[1], " 箇条書き ");
assert.deepEqual(validate(JSON.parse(saved)), spec);
for (const value of [
  undefined, null, {}, [], "[]", {questions: null}, {questions: []}, {questions: [first], extra: true},
  {questions: [first, second, third, {question: "追加", options: ["A", "B"]}]},
  {questions: [first, {...first, question: first.question.trim()}]},
  ...[null, {}, "?", {...first, invalid: "x"}, {...first, question: 2}, {...first, question: "　"},
    {...first, question: "あ".repeat(201)},
    ...[null, [], ["A"], [1, "B"], ["A", {}], ["A", "A "], ["A", "\u200b"], ["A", " "],
      ["A", "B", "C", "D"], ["A", "字".repeat(81)]].map(options => ({...first, options})),
  ].map(item => ({questions: [item]})),
]) assert.throws(() => validate(value), Error);
validate({questions: [{question: "あ".repeat(200), options: ["い".repeat(80), "う"]}]});

// Exercise the card's event handlers without a network request or browser dependencies.
class Element {
  constructor(tag) {
    this.tag = tag;
    this.ownerDocument = {createElement: tag => new Element(tag)};
    this.children = [];
    this.attributes = {};
  }
  set innerHTML(_) { assert.fail("Never parse model or user text as markup"); }
  setAttribute(key, value) { this.attributes[key] = value; }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = nodes; }
  find(tag) { return this.children.flatMap(child => [...(child.tag === tag ? [child] : []), ...child.find(tag)]); }
  get elements() { return ["fieldset", "input", "textarea", "button"].flatMap(tag => this.find(tag)); }
}
function mount(spec) {
  const host = new Element("div");
  const events = [];
  render(host, spec, {onSubmit: answer => events.push(answer), onCancel: () => events.push("cancel")});
  const [form] = host.find("form");
  const fields = form.find("fieldset");
  const [cancel, submit] = form.find("button");
  assert.equal(submit.type, "submit");
  assert.equal(cancel.type, "button");
  return {
    host, events, fields, submit,
    select(i, index) {
      const group = fields[i].find("input");
      for (const radio of group) radio.checked = radio === group[index];
      group[index].onchange();
    },
    type(i, value) {
      const [text] = fields[i].find("textarea");
      assert.equal(text.hidden, false);
      text.value = value;
      text.oninput();
    },
    send() {
      let prevented = false;
      form.onsubmit({preventDefault() { prevented = true; }});
      assert(prevented);
    },
    cancel() { cancel.onclick(); },
  };
}

const card = mount(spec);
assert.deepEqual(card.fields.map(field => field.find("input").length), [3, 4, 3]);
assert(card.host.find("input").every(input => input.type === "radio" && !input.checked));
assert(card.host.find("textarea").every(input => input.hidden && input.maxLength === 500));
assert(card.submit.disabled);
card.select(0, 1);
card.select(1, 3);
card.select(2, 0);
for (const value of ["  ", "\u200b", "字".repeat(501)]) {
  card.type(1, value);
  assert(card.submit.disabled);
  card.send();
}
assert.deepEqual(card.events, []);
card.type(1, "字".repeat(500));
assert(!card.submit.disabled);
const literal = "<img src=x onerror=alert(1)>\n先方の担当者";
card.type(1, " " + literal + " ");
card.select(1, 1);
assert(card.fields[1].find("textarea")[0].hidden);
assert.equal(JSON.stringify(spec), saved, "drafts must not change tool arguments or history");

const unrelated = mount(validate(JSON.parse(saved)));
assert(unrelated.submit.disabled);
const restored = mount(spec);
assert(!restored.submit.disabled);
assert(restored.fields[0].find("input")[1].checked);
assert(restored.fields[1].find("textarea")[0].hidden);
card.send();
card.cancel();
assert.deepEqual(card.events, [], "a detached card cannot finish a remounted request");
restored.select(1, 3);
assert.equal(restored.fields[1].find("textarea")[0].value.trim(), literal);
restored.send();
restored.send();
restored.cancel();
const expected = {answers: [
  {question: "仕上がりは？", answer: "箇条書き"},
  {question: second.question, answer: literal},
  {question: third.question, answer: "短く"},
]};
assert.deepEqual(restored.events, [expected]);
assert(restored.host.elements.every(control => control.disabled));
render(restored.host, spec, {answer: JSON.parse(JSON.stringify(expected))});
assert.deepEqual(restored.host.elements, []);
assert.deepEqual(restored.host.find("dd").map(item => item.textContent), ["箇条書き", literal, "短く"]);
render(restored.host, spec, {answer: {answers: expected.answers.slice().reverse()}});
assert.deepEqual(restored.host.find("dd"), [], "do not misattribute malformed saved answers");
render(restored.host, spec, {answer: null});
assert.deepEqual(restored.host.elements, [], "a malformed saved answer must never reopen the card");

const single = validate({questions: [{question: "<script>?</script>", options: ["<b>1</b>", "2"]}]});
const cancelled = mount(single);
cancelled.select(0, 2);
cancelled.type(0, "送らない");
cancelled.cancel();
cancelled.cancel();
cancelled.send();
assert.deepEqual(cancelled.events, ["cancel"]);
const retry = mount(single);
assert(retry.submit.disabled);
assert.equal(retry.fields[0].find("textarea")[0].value, "");
retry.select(0, 0);
retry.send();
assert.deepEqual(retry.events, [{answers: [{question: "<script>?</script>", answer: "<b>1</b>"}]}]);
console.log("ask_user: schema, input, draft isolation, cancellation, history and text handling passed");
