"use strict";
const assert = require("node:assert/strict");
require("../ui/web/local-tools.js");
const C = require("../ui/web/citations.js");

const page = (url, text, title = "Reference") => ({ok: true, text: JSON.stringify({url, text, title, cached: false}), sources: [{url, title}]});
const tool = (name, result) => ({name, local: true, state: result.ok ? "done" : "error", result: result.text, sources: result.sources});
const hit = {ok: true, text: '{"results":[]}', sources: [{url: "https://other.example.com/a", snippet: "A search hint"}]};
const a = page("https://reference.example.com/a", "Figures from the page\nBudget 128,000 yen");
const b = page("https://other.example.com/a", "<details>Data here</details> " + "B".repeat(410));
const catalog = C.create();
assert.equal(C.kind(tool("web_search", hit)), "candidate");
assert.equal(C.annotate("web_search", hit, catalog), hit, "a snippet cannot earn a citation id");
assert.deepEqual(catalog.observe({tools: [tool("web_search", hit)]}), []);

const annotatedA = C.annotate("read_webpage", a, catalog);
const annotatedB = C.annotate("read_webpage", b, catalog);
assert.equal(JSON.parse(annotatedA.text).citation, "[source:1]");
assert.equal(JSON.parse(annotatedB.text).citation, "[source:2]");
assert.equal(JSON.parse(annotatedB.text).text, JSON.parse(b.text).text, "the wire keeps the complete original page result");
assert.equal(annotatedA.sources[0].sourceNumber, 1);
assert.equal(C.kind(tool("read_webpage", annotatedA)), "evidence");
assert.equal(C.annotate("read_webpage", page(a.sources[0].url + "#section", "Another view of the same page"), catalog).sources[0].sourceNumber, 1);
const failed = {...a, ok: false};
const invalid = page("http://127.0.0.1/", "No");
const blank = page(a.sources[0].url, " ");
for (const result of [failed, invalid, blank]) assert.equal(C.annotate("read_webpage", result, catalog), result);

const history = JSON.parse(JSON.stringify([
  {tools: [tool("web_search", hit), tool("read_webpage", annotatedA)]},
  {tools: [tool("read_webpage", annotatedB)]},
  {text: "Use [source:1] and [source:2], not [source:109]."},
]));
const frozen = JSON.stringify(history);
const earlier = C.forReply(history, history[0]);
assert.equal(earlier.catalog.byNumber(2), undefined, "an old answer cannot resolve an evidence id from a future turn");
assert.equal(C.selectExcerpt(earlier.sources[0].text).excerpt, "Figures from the page Budget 128,000 yen");
const afterReload = C.forReply(history, history[2]);
assert.equal(afterReload.catalog.byNumber(1).url, a.sources[0].url);
assert.equal(afterReload.catalog.byNumber(2).url, b.sources[0].url);
assert.equal(afterReload.catalog.byNumber(109), undefined);
assert.equal(C.selectExcerpt(afterReload.catalog.byNumber(2).text).excerpt.length, 400);
assert.equal(C.selectExcerpt(afterReload.catalog.byNumber(2).text).clipped, true);
assert.equal(JSON.stringify(history), frozen, "read-only display must not rewrite saved history");

const legacy = {tools: [
  tool("read_webpage", {...a, text: "An earlier fetched page without a JSON envelope."}),
  tool("read_webpage", {...b, text: undefined}),
  tool("read_webpage", {...invalid, text: undefined}),
  {...tool("read_webpage", a), state: "skipped"},
  {...tool("read_webpage", a), local: false},
]};
const old = C.forReply([legacy], legacy);
assert.deepEqual(old.sources.map((source) => [source.sourceNumber, C.selectExcerpt(source.text).excerpt]), [
  [1, "An earlier fetched page without a JSON envelope."], [2, ""],
]);
const malformed = {tools: [tool("read_webpage", page(a.sources[0].url, "Excerpt", {toString: "invalid title"}))]};
assert.equal(C.forReply([malformed], malformed).sources[0].title, "reference.example.com");
for (const reference of ["[source:1]", "(source:12)", "（source:１）", "（ＳＯＵＲＣＥ：１２）", "［source：１］", "[Source : 1 ]"])
  assert.equal(C.hasMarker(reference), true, reference);
for (const invalid of ["[source:1)", "(source:1]", "（source:1)", "（source:1］", "[source:0]", "[source:9007199254740992]", "(source:1"])
  assert.equal(C.hasMarker(invalid), false, invalid);

const navigation = "国土地理院リサーチポータル\n東京湾 地図メニュー 標高の索引\n".repeat(160);
const record = "標高は東京湾の平均海面を基準に測定します";
const relevant = navigation + record + "。";
assert.equal(C.selectExcerpt(relevant, "", "山の標高は東京湾の平均海面が基準です。 (source:1)").excerpt, record + "。");
const long = "一般的な地図データの索引 ".repeat(110) + record + "。";
assert.match(C.selectExcerpt(long, "東京湾の平均海面が基準です").excerpt, /東京湾の平均海面/);
assert.match(C.selectExcerpt(relevant, " unrelated topic ").excerpt, /^国土地理院リサーチポータル/);
assert.equal(C.selectExcerpt("リンクだけではなく短い保存済みの文章です", "", "").clipped, false);
console.log("PASS citation provenance, stable ids and legacy evidence checks");
