"use strict";
const assert = require("node:assert/strict");
const {definition, validate, render} = require("../ui/web/visualization.js");
assert.equal(definition.type, "function");
assert.equal(definition.function.name, "render_visualization");
assert.equal(definition.function.parameters.additionalProperties, false);
assert.equal(globalThis.StrataVisualization.render, render);

const basic = {type: "bar", title: "発注先別の見積額", labels: ["A社", "B社", "定額プラン"], values: [120, 80, 0], unit: "円"};
const slider = {label: "発注数量", min: 1, max: 20, step: 1, value: 3, unit: "個"};
const estimate = {...basic, base: [100, 200, 580], slider};
const persisted = validate(JSON.parse(JSON.stringify(estimate)));
assert.deepEqual(persisted, estimate);
assert.deepEqual(validate(JSON.parse(JSON.stringify(persisted))), persisted);
assert.notEqual(persisted.values, estimate.values);
assert.notEqual(persisted.slider, estimate.slider);
const invalid = data => assert.throws(() => validate(data), error => error instanceof Error && /[ぁ-ん]/.test(error.message));
for (const input of [null, [], "x", {}, {...basic, type: "html"}, {...basic, title: " "},
    {...basic, labels: Array(61).fill("a"), values: Array(61).fill(1)},
    {...basic, labels: ["長".repeat(61), "B", "C"]}, {...basic, values: []},
    {...basic, labels: ["", "B", "C"]}, {...basic, labels: ["A", "B", "C\nD"]},
    {...basic, unit: null}, {...basic, base: basic.values}, {...estimate, base: [1, 2]},
    {...basic, html: "<b>テスト</b>"}, {...basic, title: "<img src=x onerror=alert(1)>"},
    {...basic, formula: "alert(1)"}, {...basic, ...JSON.parse('{"__proto__": {}}')},
    {...basic, values: new Array(3)}, {...basic, labels: [], values: []},
    {...estimate, values: [1e12, 1, 2], slider: {...slider, max: 10000}}]) invalid(input);
for (const n of [NaN, Infinity, -Infinity, 1e-10, "12", null, true, {}, 1e13]) {
  invalid({...basic, values: [n, 1, 0]});
  invalid({...estimate, base: [0, n, 10]});
}
for (const changes of [{max: 0}, {min: 21}, {value: 0}, {value: 21}, {step: 0}, {step: -1},
    {max: 100002}, {value: 1.25}, {step: 2}, {max: Infinity}, {unit: []},
    {label: "<script>x</script>"}, {expression: "1+1"}])
  invalid({...estimate, slider: {...slider, ...changes}});

// Minimal node surface for exercising the real event handlers without a DOM dependency.
class Element {
  constructor(tag, namespaceURI) {
    this.tag = tag;
    this.namespaceURI = namespaceURI;
    this.ownerDocument = doc;
    this.children = [];
    this.attrs = {};
    this.events = {};
    this.style = {};
    this.classList = {add: name => { this.className += " " + name; }};
  }
  set innerHTML(_) { assert.fail("Chart text must not be parsed as HTML"); }
  appendChild(node) { this.children.push(node); }
  replaceChildren(...children) { this.children = children; }
  setAttribute(key, value) { this.attrs[key] = String(value); }
  addEventListener(key, handler) { this.events[key] = handler; }
  focus() { this.events.focus(); }
  find(key) {
    const found = key === this.tag || key === this.className ? [this] : [];
    return found.concat(...this.children.map(el => el.find(key)));
  }
}
const doc = {createElement: tag => new Element(tag), createElementNS: (ns, tag) => new Element(tag, ns)};
const host = new Element("div");
const first = key => host.find(key)[0];
const readout = () => first("ts-viz__readout").children.map(el => el.textContent);
const press = (el, key) => {
  let handled = false;
  el.events.keydown({key, preventDefault() { handled = true; }});
  return handled;
};
render(host, persisted);
assert.deepEqual(readout(), ["A社", "460 円"]);
const [a, b, c] = host.find("ts-viz__point");
const amounts = () => host.find("ts-viz__amount").map(el => el.textContent);
assert.deepEqual(amounts(), ["460", "440", "580"]);
assert.equal(a.tabIndex, 0);
assert.equal(b.tabIndex, -1);
assert.ok(press(a, "ArrowRight"));
assert.deepEqual(readout(), ["B社", "440 円"]);
assert.equal(b.attrs["aria-pressed"], "true");
assert.equal(press(b, "Tab"), false);
press(b, "End");
assert.deepEqual(readout(), ["定額プラン", "580 円"]);
press(c, "Home");
assert.deepEqual(readout(), ["A社", "460 円"]);
b.events.pointerenter();
const input = first("input"), axisLabels = () => first("ts-viz__axis").children.map(el => el.textContent);
const ticks = axisLabels(), bars = host.find("ts-viz__bar"), fixedHeight = bars[2].style.height;
input.value = "20";
input.events.input();
assert.deepEqual(readout(), ["B社", "1,800 円"]);
assert.deepEqual(amounts(), ["2,500", "1,800", "580"]);
assert.deepEqual(ticks, axisLabels());
assert.equal(bars[2].style.height, fixedHeight);
assert.deepEqual(host.find("td").map(el => el.textContent), [
  "100 ＋ 120 × 20", "2,500 円", "200 ＋ 80 × 20", "1,800 円", "580 ＋ 0 × 20", "580 円"
]);
first("ts-viz__reset").events.click();
assert.deepEqual(readout(), ["B社", "440 円"]);
assert.equal(input.attrs["aria-valuetext"], "3 個");
assert.deepEqual(persisted, estimate);
assert.throws(() => render(host, {...basic, values: ["text"]}), /件数/);
assert.deepEqual(readout(), ["B社", "440 円"]);

const decimal = {...basic, type: "line", values: [0.1, -0.1, -0.3], base: [0, 0.03, 0.2],
  slider: {label: "割合", min: -0.5, max: 0.5, value: 0.3}};
assert.equal(validate(decimal).slider.step, 0.1);
render(host, decimal);
assert.deepEqual(amounts(), []);
assert.equal(host.children.length, 1);
assert.deepEqual(readout(), ["A社", "0.03 円"]);
host.find("ts-viz__point")[1].events.click();
assert.deepEqual(readout(), ["B社", "0 円"]);
const path = first("polyline").attrs.points;
first("input").value = "-0.5";
first("input").events.input();
assert.deepEqual(readout(), ["B社", "0.08 円"]);
assert.notEqual(first("polyline").attrs.points, path);
assert.deepEqual(validate(decimal), validate(JSON.parse(JSON.stringify(validate(decimal)))));

const largeStep = 810972764204.149;
const wide = {...basic, slider: {label: "量", min: 0, max: largeStep, step: largeStep, value: largeStep}};
assert.deepEqual(validate(validate(wide)), validate(wide));
for (const values of [[0], [-70, -70], [1e-9, 0, -1e-9], [-1e12, 1e12], [999999999999.991, 999999999999.992],
    [800, 0, -250, 1000],
    Array.from({length: 60}, (_, i) => (i - 30) ** 3)]) {
  for (const type of ["line", "bar"]) {
    render(host, {...basic, type, values, labels: values.map((_, i) => "第" + (i + 1) + "期")});
    assert.equal(host.find("input").length, 0);
    assert.equal(host.find("ts-viz__point").length, values.length);
    assert.equal(host.find("td").length, values.length);
    assert.equal(amounts().length, type === "bar" && values.length <= 4 ? values.length : 0);
    assert.ok(axisLabels().length >= 2 && axisLabels().length <= 7);
    assert.equal(new Set(axisLabels()).size, axisLabels().length);
    const marks = host.find(type === "line" ? "ts-viz__dot" : "ts-viz__bar");
    for (const el of marks) {
      const y = parseFloat(el.style.top), height = type === "line" ? 0 : parseFloat(el.style.height);
      assert.ok(y >= 0 && height >= 0 && y + height <= 100.000001);
    }
    if (type === "line") assert.doesNotMatch(first("polyline").attrs.points, /NaN|Infinity/);
  }
}
console.log("Visualization validation, rendering, interaction and restore passed.");
