"use strict";
// Homepage/history presentation fixtures. No browser storage, SQLite or network.
const assert = require("node:assert/strict");
const H = require("../ui/web/history.js");
const make = (messages, extra = {}) => ({id: "cfixture", title: "", time: 1234, messages, ...extra});
const copy = (value) => JSON.parse(JSON.stringify(value));
let checks = 0;
function equal(actual, expected) { assert.deepEqual(actual, expected); checks++; }

for (const value of [null, undefined, {}, make([]), make([{role: "assistant", text: "", reasoning: "", tools: []}]),
  make([{role: "user", text: " \n\t "}]), make([{role: "assistant", stats: {tokens: 3}, meta: "Stopped"}]),
  make([{role: "system", text: "Internal instructions"}]), make([{role: "tool", text: "An orphan result"}])]) {
  equal(H.hasConversation(value), false);
  equal(H.chatTitle(value, "新しいチャット"), "新しいチャット");
}
for (const message of [
  {role: "user", text: "Actual question"}, {role: "assistant", text: "Actual answer"},
  {role: "assistant", reasoning: "Thinking while generating"}, {role: "assistant", error: "Interrupted"},
  {role: "assistant", error: {message: "Failed request"}},
  {role: "user", images: [{name: "picture.png"}]}, {role: "user", files: [{name: "notes.txt", text: ""}]},
  {role: "assistant", tools: [{name: "web_search", arguments: {query: "train"}}]}
]) equal(H.hasConversation(make([message])), true);

equal(H.chatTitle(make([{role: "user", text: "\n \n 最初の質問\r\n二行目"}])), "最初の質問");
equal(H.chatTitle(make([{role: "user", text: "Question"}]), "New", "Attachment"), "Question");
equal(H.chatTitle(make([{role: "user", text: "Question"}], {title: "My custom title"})), "My custom title");
equal(H.chatTitle(make([{role: "user", text: "x".repeat(100)}])).length, H.TITLE_MAX);
equal(H.chatTitle(make([{role: "user", text: " \n "}, {role: "assistant", text: ""},
  {role: "user", text: "First real question"}])), "First real question");
equal(H.chatTitle(make([{role: "user", images: [{name: "地図.png", url: "data:image/png;base64,AA=="}]},
  {role: "assistant", text: "A map"}, {role: "user", text: "Describe it further"}])), "地図.png");
equal(H.chatTitle(make([{role: "user", files: [{name: "report.txt", text: "report contents"}]}])), "report.txt");
equal(H.chatTitle(make([{role: "assistant", text: "\n Imported answer\nMore"}]), "New"), "Imported answer");
equal(H.chatTitle(make([{role: "assistant", reasoning: "Private reasoning"}]), "New"), "New");
equal(H.chatTitle(make([{role: "user", images: [{url: "data:image/png;base64,AA=="}]}]),
  "新しいチャット", "添付ファイルの会話"), "添付ファイルの会話");
equal(H.chatTitle(make([{role: "user", images: [{}]}, {role: "assistant", text: "An untitled attachment answer"}]),
  "New", "Attachment"), "Attachment");
equal(H.chatTitle(make([{role: "user", images: [{}]}])), "Attachment chat");
const anonymousAttachment = [{role: "user", images: [{url: "data:image/png;base64,AA=="}]}];
equal(H.chatTitle(make(anonymousAttachment), "新しいチャット", "添付ファイルの会話"), "添付ファイルの会話");
equal(H.chatTitle(make([...anonymousAttachment, {role: "assistant", text: "画像の説明です。"}]),
  "新しいチャット", "添付ファイルの会話"), "添付ファイルの会話");

const existing = [make([], {id: "coldempty", _revision: 7, title: "New chat"}),
  make([{role: "user", text: "Saved question", images: [{name: "x.png", url: "data:image/png;base64,AA=="}]}],
    {id: "csaved", _revision: 11})];
const before = copy(existing);
const visible = existing.filter(H.hasConversation);
equal(visible.map((c) => c.id), ["csaved"]);
equal(existing, before); // Filtering must not delete old rows or change attachment data/revisions.
equal(H.searchChats(existing, [], H.chatTitle).length, 2); // The caller alone owns homepage filtering.

for (const role of [undefined, null, "", " ", "Assistant", "other", "system", "tool"]) {
  const unknown = {role, text: "Unattributed entry", images: [{name: "lost.png"}]};
  const rows = [{role: "user", text: "Question"}, unknown, {role: "assistant", text: "Answer"}];
  const snapshot = copy(rows);
  equal(H.searchChats([make(rows)], ["unattributed"], H.chatTitle), []);
  equal(H.rewind(rows, 1), null);
  equal(H.editAnswer(rows, 1, "Ignored"), null);
  equal(H.regenerate(rows, 1), null);
  const retry = H.regenerate(rows, 2);
  equal(retry.keep, [rows[0], unknown]);
  equal(retry.question, rows[0]);
  equal(H.lostAttachments(retry.question), 0);
  equal(copy(rows), snapshot);
  const orphan = [rows[0], rows[2], unknown, {role: "assistant", text: "Orphan"}];
  equal(H.regenerate(orphan, 3), null);
  equal(H.regenerate(orphan, 1).keep, [rows[0], unknown]);
}

const history = [
  make([
    {role: "user", text: "Ｑ４の納品先は？", files: [{name: "明細.txt", text: "資料限定"}]},
    {role: "assistant", text: "納品先は東口です。", reasoning: "思考限定", tools: [{result: "検索限定"}]},
    {role: "user", text: "締切と担当は？"},
    {role: "assistant", text: "締切は３月３１日。担当は山田です。山田宛にご連絡ください。"},
    {role: "system", text: "指示限定"}, {role: "tool", text: "結果限定"},
    {role: "assistant", text: "", error: "エラー限定"}, null, {role: "user", text: " \n"}
  ], {id: "older", time: 10, title: "西館設備", _revision: 8}),
  make([{role: "user", text: "納品先は？"}, {role: "assistant", text: "南口です。"}],
    {id: "newer", time: 20, title: "東館設備"})
];
const savedHistory = copy(history);
const results = query => H.searchChats(history, H.searchTerms(query), H.chatTitle)
  .map(({chat, turns}) => [chat.id, turns]);
equal(H.searchTerms(" Ｑ４　Q4 \nq4\t３月 "), ["q4", "3月"]);
equal(results(" \t　"), [["newer", []], ["older", []]]);
equal(results("西館"), [["older", []]]); // A title alone does not identify a matching turn.
equal(results("納品先"), [["newer", [0]], ["older", [1, 0]]]);
equal(results("締切 山田"), [["older", [3, 2]]]); // One turn even when several occurrences match.
equal(results("西館　q4 3月31日"), [["older", [3, 0]]]);
equal(results("南口 山田"), []); // All terms must occur in the same chat.
for (const hidden of ["資料限定", "思考限定", "検索限定", "指示限定", "結果限定", "エラー限定"]) {
  equal(results(hidden), []);
}
equal(history, savedHistory);

const ranges = (text, query, limit) => H.matchRanges(text, H.searchTerms(query), limit);
const sample = "🙂İ記録 Ｑ４…<b>.*[a]+?</b>";
equal(ranges(sample, "<b>.*[a]+?</b> q4").map(([a, b]) => sample.slice(a, b)), ["Ｑ４", "<b>.*[a]+?</b>"]);
equal(ranges("abcd", "ab bc d"), [[0, 4]]); // Overlapping and adjacent highlights are merged.
equal(ranges("abc", " 　"), []);
equal(ranges("ｶﾞﾗｽとﾊﾟﾝの数", "ガラス パン 数"), [[0, 4], [5, 8], [9, 10]]);
equal(ranges("パン", "ﾊﾟﾝ"), [[0, 2]]);
equal(ranges("a b a b a", "b a", 3), [[0, 1], [2, 3], [4, 5]]);
equal(ranges("本文 ".repeat(10000), "本").length, 100);

const current = existing[1];
const originalMessages = current.messages;
const plan = H.rewind(originalMessages, 0);
current.messages = plan.keep;
equal(H.hasConversation(current), false);
equal(current.id, "csaved");
equal(current._revision, 11);
equal(originalMessages.length, 1);
current.messages = originalMessages; // Undo restores the same chat identity rather than creating another row.
equal(H.hasConversation(current), true);
equal(H.chatTitle(current), "Saved question");

const branched = H.branch(current, [], 0, "Branch of saved", 1235, .5);
equal(H.hasConversation(branched), false);
equal(H.chatTitle(branched), "Branch of saved");
equal(branched.parent.id, "csaved");

console.log(JSON.stringify({checks, result: "PASS", storage_mutations: false, network: false}));
