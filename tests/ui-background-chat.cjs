"use strict";
// Exercise production ownership helpers and a gated SSE generation in Node.
// Real browser/SQLite navigation is verified separately with the private UI.
const fs = require("node:fs"), path = require("node:path"), vm = require("node:vm"), assert = require("node:assert/strict");
const H = require("../ui/web/history.js");
const app = fs.readFileSync(path.join(__dirname, "../ui/web/app.js"), "utf8");
const chatsSource = fs.readFileSync(path.join(__dirname, "../ui/web/chats-ui.js"), "utf8");
let checks = 0;
const equal = (a, b, label) => { assert.deepStrictEqual(a, b, label); checks++; };
const ok = (a, label) => { assert.ok(a, label); checks++; };
const plain = value => JSON.parse(JSON.stringify(value));
const deferred = () => { let resolve; const promise = new Promise(r => { resolve = r; }); return {promise, resolve}; };

function production(name, source = app) {
  const match = new RegExp(`(?:async )?function ${name}\\(`).exec(source);
  assert(match, "Missing production function: " + name);
  const end = source.indexOf("\n}\n", match.index);
  assert(end > match.index, "Missing function boundary: " + name);
  return source.slice(match.index, end + 3);
}

function fixture() {
  const A = {id: "A", title: "Origin A", time: 1, messages: [{role: "user", text: "A source"}]};
  const B = {id: "B", title: "Archive B", time: 2, messages: [{role: "user", text: "B source"}]};
  const values = new Map([["chatId", "B"]]), writes = [], removed = [], calls = [];
  const input = {value: "B unsent draft"}, elements = {input};
  const ctx = {console, H, Map, Set, Array, Object, String, JSON, Math, Date, Number, Promise,
    AbortController, DOMException, TextDecoder, performance,
    chat: B, chatId: B.id, chats: [A, B], messages: B.messages, homeChat: null, listOn: true,
    busy: null, pending: null, panel: null, modelSwitching: false, resourceOperation: null,
    settings: {autoCompact: true, whileBusy: "queue"}, health: {model: "qwen", images: false},
    attachments: [{kind: "file", name: "B.txt", text: "B attachment"}], composerDrafts: new Map(),
    store: {set: (key, value) => values.set(key, value)},
    chatStore: {put: value => writes.push(plain(value)), remove: id => removed.push(id)},
    $: id => elements[id] || (elements[id] = {}),
    tr: (key, fallback) => fallback, titleOf: c => c.title, stillWriting: () => calls.push("blocked"),
    renderSidebar: () => calls.push("sidebar"), renderAttachments: () => calls.push("attachments"),
    autosize: () => calls.push("autosize"), setBusy: value => calls.push(["busy", value]),
    activeModelNeedsDownload: () => false, canUseModelImages: () => true, clearUndo: () => {},
    toast: () => {}, saveComposerDraft: () => {}, closePanel: () => {},
    refreshTerminalStats: () => {}, updateAssistant: () => calls.push("paint"),
    terminalMessageElement: m => ctx.messages.includes(m) ? {message: m} : null,
  };
  vm.createContext(ctx);
  for (const name of ["generatingChat", "saveChat", "chatDraft", "deletableChatIndex", "deleteChat", "sidebarFocusAfterChange", "removeChat"]) vm.runInContext(production(name, chatsSource), ctx);
  for (const name of ["prepareContext", "settlePending", "pendingNow", "releasePending", "send"]) vm.runInContext(production(name), ctx);
  return {ctx, A, B, values, writes, removed, calls, input};
}

function deletionFixture() {
  const f = fixture(), {ctx, B, calls} = f;
  const dialog = Object.assign(ctx.$("chat-delete-dialog"), {
    open: false, showModal() { this.open = true; }, close() { this.open = false; this.onclose?.(); },
  });
  ctx.searchWords = [];
  ctx.$("sidebar-list").querySelectorAll = () => ctx.chats.map(({id}) => ({
    dataset: {id}, querySelector: () => ({focus() { ctx.focused = id; }}),
  }));
  for (const id of ["sidebar-new", "sidebar-search"]) ctx.$(id).focus = () => {ctx.focused = id;};
  ctx.renderChat = () => {};
  ctx.toast = () => calls.push("toast");
  ctx.composerDraft = ctx.chatDraft(B);
  for (const name of ["homePage", "saveComposerDraft", "restoreComposerDraft", "showChat", "openChat"]) vm.runInContext(production(name, chatsSource), ctx);
  return {...f, dialog, confirm: ctx.$("chat-delete-confirm"), cancel: ctx.$("chat-delete-cancel"), name: ctx.$("chat-delete-name")};
}

async function proofreadChat({query = "担当と期限を日本語でまとめて", text = "担当は generally 田中さんです。",
                              enabled = true, backend = "cuda", installed = true, interrupted = false,
                              cancelled = false, reason = "stop", fail = false, tool = false,
                              malformed = false, warmupFailed = false} = {}) {
  const {ctx, A, B, writes} = fixture();
  const model = "qwen4-35b-a3b", calls = [], other = plain(B);
  A.messages[0].text = query;
  A.messages[0].files = [{name: "資料.txt", text: "田中さんが担当。"}];
  const packet = (delta, finish_reason = null) => ({choices: [{delta, finish_reason}]});
  const parts = [packet({reasoning_content: "private thoughts"})];
  if (tool) parts.push(packet({content: "検索します。"}), {strata_mcp: {event: "call", id: "t", arguments: {search: "hidden"}}},
                      {strata_mcp: {event: "result", id: "t", ok: true, text: "not an answer"}});
  parts.push(packet({content: text.slice(0, 2)}), packet({content: text.slice(2)}, reason));
  const stream = (malformed ? "data: {broken\n\n" : "") +
    parts.map(body => "data: " + JSON.stringify(body) + "\n\n").join("") + (interrupted ? "" : "data: [DONE]\n\n");
  let request, finished;
  Object.assign(ctx, {
    AbortSignal, health: {model, backend}, modelCatalog: [{id:model, installed:true, management:{proofread_installed:installed}}],
    settings: {temperature: .73, top_p: .94, top_k: 18, proofread: enabled},
    proofreadQueue: Promise.resolve(), proofreadWanted: true, proofreadFailed: warmupFailed, mcpInfo: {tools: 0}, globalTools: null,
    renderChat() {}, startTerminalClock: () => () => {}, paintLive() {}, terminalBeginRound() {}, terminalFinalStats: s => s,
    apiMessageSerializer: () => rows => rows.map(m => ({role:m.role,content:m.text})), thinkingPayload: () => ({}),
    samplingUntouched: () => false, headers: () => ({}), requestAnimationFrame: () => 1, cancelAnimationFrame() {},
    terminalNumber: Number.isFinite, fmt: String, scrollDown() {}, settlePending(cut, ok) { finished = ok; }, prepareContext: async body => body,
    StrataLocalTools: {MAX_ROUNDS: 2, session: () => ({}), definitions: () => [], combined: () => ({}), mergeCalls: () => []},
    fetch: async (_url, options) => {
      request = JSON.parse(options.body); let done = false;
      return {ok: true, body: {getReader: () => ({read: async () => {
        if (done) return {done: true};
        done = true;
        return {done: false, value: Buffer.from(stream)};
      }})}};
    },
    modelControl: async (url, options) => {
      equal(url, "v1/proofread", "the final answer uses the dedicated endpoint");
      calls.push(JSON.parse(options.body));
      if (fail) throw Error("unavailable");
      if (cancelled) ctx.busy.controller.abort();
      return {changed: true, status: "changed", text: calls[0].text.replace(" generally ", "")};
    }
  });
  for (const fn of ["modelIsSelectable", "hasProofreadOption", "proofreadRow", "proofreadCompletedAnswer", "onTool", "generateReply", "sharedDefaults"])
    vm.runInContext(production(fn), ctx);
  await ctx.generateReply(A);
  equal(plain(B), other, "a cleanup in A does not touch the visible conversation B");
  equal(ctx.busy, null, "the slot is released after cleanup");
  equal(plain(ctx.sharedDefaults(ctx.settings)), {temperature: .73, top_p: .94, top_k: 18}, "UI cleanup does not override shared API settings");
  const answer = A.messages.at(-1);
  equal(writes.at(-1).messages.at(-1).text, answer.text, "history has the final displayed text");
  equal(answer.reasoning, "private thoughts", "the thought trace is not edited");
  const complete = !interrupted && !malformed && reason === "stop";
  equal(finished, complete, "only completed replies release the queue");
  if (complete) ok(!answer.error && !answer.stopped && !answer.incomplete, "even a failed proofreader leaves a normal answer");
  else {
    ok(answer.text.endsWith(text), "incomplete replies retain their text");
    const label = answer.error || answer.incomplete;
    ok(label && label === (writes.at(-1).messages.at(-1).error || writes.at(-1).messages.at(-1).incomplete), "history retains the reason");
    if (reason === "length") ok(label.includes("出力上限"), "token exhaustion differs from connection loss");
  }
  return {request, answer, calls, failed:ctx.proofreadFailed};
}

async function main() {
  {
    const q = await proofreadChat({tool: true});
    equal(q.request.temperature, .1, "only the chat request temporarily overrides the temperature");
    equal(q.calls, [{model: "qwen4-35b-a3b", query: "担当と期限を日本語でまとめて", text: "\n\n担当は generally 田中さんです。",
                      sources: ["資料.txt", "田中さんが担当。"]}], "only final prose and protected source data are sent once");
    equal(q.answer.text, "検索します。\n\n担当は田中さんです。", "prefix retained around tools");
    equal(q.answer.tools[0].at, "検索します。".length, "stable tool anchor");
    const cold = await proofreadChat({warmupFailed: true});
    equal(cold.calls.length, 1, "transient warmup failure still allows one explicit request");
    ok(!cold.failed && cold.answer.text === "担当は田中さんです。", "successful cold reply clears the load failure");
    for (const query of ["このCSV資料の概要を説明して", "JSON形式の資料を要約して", "明細を仕訳してください",
                         "英語ではなく日本語で答えて", "翻訳は不要です", "英語について要約して"])
      equal((await proofreadChat({query})).calls.length, 1, "Japanese prose requested about source material");
    for (const scenario of [{enabled:false}, {backend:"sycl"}, {installed:false}, {installed:null}]) {
      const result = await proofreadChat(scenario);
      equal(result.calls.length, 0, "disabled or unsupported chat omits proofreading");
      equal(result.request.temperature, .73, "saved temperature restored");
    }
    for (const scenario of [{interrupted:true}, {malformed:true}, {reason:null}, {reason:"length"}, {reason:"tool_calls"}, {query:"日本語を英語に翻訳して"},
                             {query:"英語 で回答して"}, {query:"英語の文章に変換して"},
                             {query:"英語で答えて"}, {query:"JSONでお願い"}, {text:'{"value":"一般的な例です"}'}, {text:"Pure English."}])
      equal((await proofreadChat(scenario)).calls.length, 0, "ineligible answers do not start a cleanup");
    for (const scenario of [{cancelled:true}, {fail:true}])
      equal((await proofreadChat(scenario)).answer.text, "担当は generally 田中さんです。", "cancel or failure retains the original");
  }
  {
    const {ctx, A, B, values, writes} = fixture();
    const before = JSON.stringify(B);
    A.messages.push({role: "assistant", text: "A completed"});
    ctx.saveChat(A);
    equal(writes.map(c => c.id), ["A"], "a hidden answer saves its own SQLite record");
    equal(values.get("chatId"), "B", "background persistence leaves the selected chat untouched");
    equal(ctx.messages, B.messages, "visible transcript identity stays B");
    equal(JSON.stringify(B), before, "background save does not rewrite B");
  }
  {
    const {ctx, A, B, writes} = fixture(), gate = deferred();
    const message = {role: "assistant", text: ""};
    A.messages.push(message);
    ctx.chat = A; ctx.chatId = "A"; ctx.messages = A.messages;
    ctx.StrataContextCompaction = {project: async rows => ({messages: rows, summary: ""}), prepare: () => gate.promise};
    const owner = {chat: A, messages: A.messages, settings: {autoCompact: true}};
    const run = ctx.prepareContext({model: "qwen"}, A.messages.slice(0, -1), message,
                                   new AbortController().signal, rows => rows, owner);
    await Promise.resolve();
    ctx.chat = B; ctx.chatId = "B"; ctx.messages = B.messages;
    gate.resolve({changed: true, checkpoint: {summary: "Only A source"}, beforeTokens: 500, afterTokens: 100,
                  request: {model: "qwen", messages: [{role: "assistant", content: "Only A source"}]}});
    const prepared = await run;
    equal(A.compaction.summary, "Only A source", "a count/summary that finishes off-screen commits to A");
    equal(B.compaction, undefined, "compaction never lands in the visible B record");
    equal(writes.map(c => c.id), ["A"], "compaction persistence retains its owner");
    equal(prepared.messages[0].content, "Only A source", "the prepared continuation keeps A's summary");
    equal(message.compacting, false, "the off-screen progress flag is cleared");
  }
  {
    const {ctx, A} = fixture(), gate = deferred(), message = {role: "assistant", text: ""};
    A.messages.push(message);
    const old = A.messages;
    ctx.StrataContextCompaction = {project: async rows => ({messages: rows, summary: ""}), prepare: () => gate.promise};
    const run = ctx.prepareContext({model: "qwen"}, old, message, new AbortController().signal,
      rows => rows, {chat: A, messages: old, settings: {autoCompact: true}});
    await Promise.resolve();
    A.messages = [{role: "user", text: "Replaced by another operation"}];
    gate.resolve({changed: true, checkpoint: {summary: "Stale"}});
    await assert.rejects(run, error => error.name === "AbortError"); checks++;
    equal(A.compaction, undefined, "replacing the origin transcript invalidates its pending checkpoint");
  }
  {
    const {ctx, A, B, calls} = fixture(), payload = {text: "queued A", images: [], files: [], mode: "queue", chat: A, chatId: "A"};
    ctx.pending = payload;
    ctx.send = (p, target) => calls.push({p, target});
    ctx.settlePending(false, true, A);
    equal(ctx.pending, null, "a completed origin releases its queued message");
    const sent = calls.find(c => c && c.target);
    equal(sent.target, A, "the automatic follow-up stays in origin A while B is visible");
    equal(sent.p, payload, "queued text and attachments survive unchanged");
    equal(ctx.messages, B.messages, "automatic follow-up does not switch the visible transcript");
    ctx.pending = {...payload, mode: "interject"};
    ctx.settlePending(false, true, A);
    ok(ctx.pending, "an interjection is not sent when the original did not acknowledge interruption");
    ctx.settlePending(true, false, A);
    equal(ctx.pending, null, "an acknowledged cut releases the origin interjection");
  }
  {
    const {ctx, A, B, input} = fixture();
    const beforeAttachments = JSON.stringify(ctx.attachments);
    ctx.pending = {text: "A parked", images: [], files: [{kind: "file", name: "A.txt"}], chat: A, chatId: "A"};
    ctx.releasePending();
    equal(input.value, "B unsent draft", "taking back a hidden pending message never changes B's composer");
    equal(JSON.stringify(ctx.attachments), beforeAttachments, "B attachments are not replaced by A's pending attachments");
    equal(ctx.chatDraft(A).text, "A parked", "the pending message returns to A's own draft");
    equal(ctx.chatDraft(A).attachments[0].name, "A.txt", "A's attachment returns with its text");
    equal(B.messages[0].text, "B source", "B's source message is intact");
  }
  {
    const {ctx, A, input} = fixture();
    const image = {kind: "image", url: "data:image/png;base64,AA=="};
    ctx.pending = {text: "Queued photo", images: [image], files: [], mode: "queue", chat: A, chatId: "A"};
    ctx.canUseModelImages = () => false;
    ctx.settlePending(false, true, A);
    equal(ctx.chatDraft(A).text, "Queued photo", "an image blocked after enqueue restores the question");
    equal(ctx.chatDraft(A).attachments[0], image, "the image is not silently discarded");
    equal(input.value, "B unsent draft", "another draft remains intact");
  }
  {
    const {ctx, A, B, removed, input} = fixture();
    ctx.busy = {chat: A, chatId: "A", messages: A.messages, msg: {role: "assistant"}};
    const before = JSON.stringify(B);
    await ctx.send();
    equal(JSON.stringify(B), before, "submitting in B cannot join A's in-flight generation");
    equal(input.value, "B unsent draft", "a blocked cross-chat submit keeps the draft");
    ctx.deleteChat(A);
    equal(removed, [], "the hidden generating owner cannot be deleted from the sidebar");
    equal(ctx.chats.length, 2, "a blocked deletion leaves both records present");
  }
  {
    const {ctx, A, B, values, writes, input} = deletionFixture();
    ctx.openChat(A.id);
    equal(values.get("chatId"), A.id, "opening a saved chat remembers the selection");
    ctx.openChat(B.id);
    equal(input.value, "B unsent draft", "browsing restores the local draft");
    equal(writes, [], "reading saved conversations must not advance either revision");
    ctx.busy = {chatId: B.id};
    ctx.openChat(A.id);
    equal(writes.map(c => c.id), [B.id], "switching away still saves the generating owner");
  }
  {
    const {ctx, A, B, dialog, confirm, cancel, name, calls, removed, input} = deletionFixture();
    A.title = "<notes> & review";
    ctx.chatDraft(A).text = "A draft";
    ctx.deleteChat(A);
    equal(dialog.open, true, "a delete click only opens a confirmation");
    equal(name.textContent, A.title, "the target title is plain text");
    equal(removed, [], "opening the prompt never deletes a record");
    cancel.onclick();
    equal(ctx.chatDraft(A).text, "A draft", "cancelling preserves unsent text");
    equal(removed, [], "cancel does not touch storage");
    ctx.deleteChat(A);
    dialog.close(); // native Escape
    equal(confirm.onclick, null, "closing drops the pending deletion");
    equal(removed, [], "dismissal does not touch storage");
    ctx.deleteChat(A);
    ctx.deleteChat(B);
    ctx.chats.reverse();
    confirm.onclick();
    equal(removed, ["A"], "confirmation follows only the original chat through reordering");
    equal(ctx.chats, [B], "the other record stays in the list");
    equal(ctx.focused, B.id, "deleting the last row focuses the preceding title");
    equal(ctx.composerDrafts.has(A.id), false, "the deleted draft is discarded");
    equal(input.value, "B unsent draft", "deleting a hidden chat leaves the composer untouched");
    equal(calls.includes("toast"), false, "deletion has no undo notification");
  }
  {
    const {ctx, A, B, confirm} = deletionFixture();
    const C = {...A, id: "C"};
    ctx.chats.push(C);
    ctx.deleteChat(B);
    confirm.onclick();
    equal(ctx.focused, C.id, "deleting the middle row focuses the next title");
    equal(ctx.chatId, C.id, "deleting the active chat opens the same neighboring title");
    ctx.searchWords = ["Archive"];
    const rows = ctx.$("sidebar-list").querySelectorAll;
    ctx.$("sidebar-list").querySelectorAll = () => rows().filter(row => row.dataset.id === C.id);
    ctx.deleteChat(C);
    confirm.onclick();
    equal(ctx.focused, "sidebar-search", "empty search results return focus to search");
  }
  {
    const {ctx, A, B, confirm, values, writes, removed, input, calls} = deletionFixture();
    ctx.chatDraft(A).text = "A draft";
    ctx.deleteChat(B);
    confirm.onclick();
    equal(values.get("chatId"), "A", "deleting the active chat selects the surviving chat");
    equal(input.value, "A draft", "the surviving draft is restored");
    ctx.deleteChat(A);
    confirm.onclick();
    equal(values.get("chatId"), "", "deleting the final chat returns home");
    equal(ctx.focused, "sidebar-new", "an empty list focuses new chat");
    equal(removed, ["B", "A"], "each confirmation removes exactly one record");
    equal(writes, [], "deletion does not rewrite the surviving chat");
    equal(calls.includes("toast"), false, "active chat deletion has no undo notification");
  }
  for (const lock of ["busy", "pending", "resourceOperation", "replaced"]) {
    const {ctx, B, dialog, confirm, removed, calls} = deletionFixture();
    ctx.deleteChat(B);
    if (lock === "replaced") ctx.chats[1] = {...B};
    else ctx[lock] = {chatId: B.id};
    confirm.onclick();
    equal(dialog.open, false, "the prompt closes after a changed target");
    equal(removed, [], "confirmation rechecks " + lock);
    equal(calls.includes("blocked"), lock !== "replaced", "in-progress warnings remain intact");
  }
  {
    const f = fixture(), {ctx, A, B, writes, values, calls} = f;
    const stream = deferred(), requested = deferred();
    const packets = [
      'data: {"choices":[{"delta":{"content":"A prefix "}}]}\n\n',
      'data: {"choices":[{"delta":{"content":"A final"},"finish_reason":"stop"}],"usage":{"completion_tokens":4,"prompt_tokens":3}}\n\ndata: [DONE]\n\n'];
    let reads = 0, frames = 0, request;
    Object.assign(ctx, {
      settings: {autoCompact: true}, globalTools: {max_concurrency: 1}, mcpInfo: {tools: 0},
      renderChat: () => {}, startTerminalClock: () => () => {}, paintLive: () => {},
      apiMessageSerializer: () => rows => rows.map(m => ({role: m.role, content: m.text})),
      thinkingPayload: () => ({}), samplingUntouched: () => true,
      headers: () => ({}), requestAnimationFrame: () => ++frames, cancelAnimationFrame: () => {},
      terminalBeginRound: () => {}, terminalFinalStats: value => value,
      terminalNumber: value => typeof value === "number" && Number.isFinite(value),
      fmt: String, scrollDown: () => calls.push("scroll"), settlePending: () => {},
      StrataLocalTools: {MAX_ROUNDS: 2, session: () => ({}), definitions: () => [],
        combined: rounds => rounds.length ? rounds[rounds.length - 1] : {},
        mergeCalls: () => [], mapLimit: async () => {}},
      prepareContext: async (body, rows) => ({...body, messages: rows.map(m => ({role: m.role, content: m.text}))}),
      fetch: async (_url, options) => {
        request = JSON.parse(options.body); requested.resolve();
        return {ok: true, body: {getReader: () => ({read: async () => {
          if (reads === 1) await stream.promise;
          if (reads >= packets.length) return {done: true};
          return {done: false, value: Buffer.from(packets[reads++])};
        }})}};
      },
    });
    vm.runInContext(production("generateReply"), ctx);
    ctx.chat = A; ctx.chatId = "A"; ctx.messages = A.messages;
    const generating = ctx.generateReply(A);
    await requested.promise;
    await new Promise(resolve => setImmediate(resolve));
    ctx.chat = B; ctx.chatId = "B"; ctx.messages = B.messages; values.set("chatId", "B");
    const visibleBefore = JSON.stringify(B);
    stream.resolve();
    await generating;
    equal(A.messages.at(-1).text, "A prefix A final", "a real streamed continuation completes in A after B is selected");
    equal(JSON.stringify(B), visibleBefore, "stream completion cannot mutate B's transcript");
    equal(values.get("chatId"), "B", "completion does not move the selected chat back to A");
    ok(writes.length >= 2 && writes.every(row => row.id === "A"), "initial and final records are persisted to A");
    equal(request.messages, [{role: "user", content: "A source"}], "the model request contains A's transcript only");
    equal(calls.filter(c => c === "scroll").length, 0, "background completion never scrolls the reader in B");
    equal(ctx.busy, null, "the completed stream releases the global generation slot");
  }
  console.log(`PASS background chat ownership: ${checks} checks`);
}

main().catch(error => { console.error(error); process.exitCode = 1; });
