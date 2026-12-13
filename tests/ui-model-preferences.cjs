"use strict";
// Exercise the same legacy migrations and request choices as the web UI.
const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path"), vm = require("node:vm");
const {create} = require("../ui/web/model-preferences.js");
require("../ui/web/thinking-controls.js");
const thinking = globalThis.StrataThinkingControls;
const source = fs.readFileSync(path.join(__dirname, "../ui/web/app.js"), "utf8");
const begin = source.indexOf("const DEFAULTS ="), end = source.indexOf("function modelSamplingDefaults(", begin);
assert(begin >= 0 && end > begin);
const {DEFAULTS, migrateSampling} = vm.runInNewContext(source.slice(begin, end) + "\n({DEFAULTS, migrateSampling})");
const roundTrip = value => JSON.parse(JSON.stringify(value));
const load = saved => create(thinking.migrate(migrateSampling({...DEFAULTS, ...roundTrip(saved)})), DEFAULTS);
const q4 = "qwen4-35b-a3b", gemma = "gemma-4-26b-a4b-it", q36 = "qwen3.6-35b-a3b";

const fresh = load({});
assert.equal(fresh.forModel(q4).samplingMode, "model");
assert.equal(fresh.forModel(q4).thinkingBudget, 8192);
const legacy = {temperature: .1, top_p: .88, top_k: 0, max: "1024", seed: "42", esp: false,
  thinkingBudget: null, thinkingByModel: {[gemma]: "none"}, show: false, autoCompact: false};
const prefs = load(legacy);
const old = prefs.forModel(gemma);
assert.equal(old.samplingMode, "custom");
assert(!Object.hasOwn(old, "esp"));
const upgraded = load({modelPreferences: {[q4]: {esp: true, top_k: 17}, [gemma]: {esp: false, seed: "42"}}});
assert.equal(upgraded.forModel(q4).top_k, 17);
assert.equal(upgraded.forModel(gemma).seed, "42");
assert(!Object.hasOwn(upgraded.forModel(q4), "esp"));
assert(!JSON.stringify(upgraded.saveCommon({show: true})).includes('"esp"'));
assert.deepEqual(thinking.payload(gemma, old), {chat_template_kwargs: {enable_thinking: false}});
const edited = {...thinking.select(prefs.forModel(q4), q4, "xhigh"),
  temperature: 0, top_p: .99, top_k: 32, max: "", seed: "", thinkingBudget: 0};
const saved = prefs.save(q4, edited);
assert.deepEqual(prefs.forModel(q4), edited);
assert.deepEqual(prefs.forModel(gemma), {...old, thinkingByModel: edited.thinkingByModel});
assert.deepEqual(thinking.payload(q4, load(saved).forModel(q4)), {reasoning_effort: "xhigh", reasoning_budget_tokens: 0});

// Changing common settings before the API identifies a model cannot apply a
// stale draft, reset thinking, or turn a transient placeholder into a profile.
const restored = load(saved);
const common = restored.saveCommon({...DEFAULTS, show: false, webSearch: false, chatList: false});
assert.deepEqual(common.modelPreferences, saved.modelPreferences);
assert.deepEqual(common.thinkingByModel, saved.thinkingByModel);
for (const id of [undefined, null, "", "  ", "strata"]) {
  const result = restored.save(id, {...edited, thinkingBudget: 999, thinkingByModel: {}});
  assert.deepEqual(result.modelPreferences, saved.modelPreferences);
  assert.deepEqual(result.thinkingByModel, saved.thinkingByModel);
}
const reloaded = load(common);
for (const id of [q4, gemma, q36]) {
  assert.equal(reloaded.forModel(id).webSearch, false);
  assert.equal(reloaded.forModel(id).chatList, false);
}
assert.equal(reloaded.forModel(q36).temperature, legacy.temperature);
assert.equal(reloaded.forModel(q36).thinkingBudget, null);
assert.equal(reloaded.forModel(q4).temperature, 0);

// Reset only the active model, even with a legacy custom sampling fallback.
const other = {...reloaded.forModel(gemma), thinkingBudget: 4096, temperature: .6, samplingMode: "custom"};
reloaded.save(gemma, other);
const reset = reloaded.save(q4, {...reloaded.forModel(q4), samplingMode: "model", thinkingByModel: {},
  thinkingBudget: DEFAULTS.thinkingBudget, max: DEFAULTS.max, seed: DEFAULTS.seed});
const afterReset = load(reset);
assert.equal(afterReset.forModel(q4).samplingMode, "model");
assert.equal(afterReset.forModel(q4).webSearch, false);
assert.equal(afterReset.forModel(gemma).chatList, false);
assert.deepEqual(thinking.payload(q4, afterReset.forModel(q4)), {reasoning_effort: "high", reasoning_budget_tokens: 8192});
assert.equal(afterReset.forModel(gemma).temperature, .6);
assert.equal(afterReset.forModel(gemma).samplingMode, "custom");
assert.deepEqual(thinking.payload(gemma, afterReset.forModel(gemma)), {chat_template_kwargs: {enable_thinking: false}, reasoning_budget_tokens: 4096});
assert.equal(afterReset.forModel(q36).temperature, legacy.temperature);
assert.deepEqual(saved.thinkingByModel, edited.thinkingByModel);
console.log("PASS model preference migration, isolation, shared UI preferences and per-model reset");
