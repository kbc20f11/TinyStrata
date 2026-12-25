// serve/web/chats-ui.js - the chat history on the page: the saved-chats list, and edit / regenerate / go back / branch / undo.
// One design for the proposals in PRs #1787 (list), #2615 (edit, regenerate, undo) and issue #3823 (rewind asks: here or a branch);
// the pure part is serve/web/history.js, the browser store is serve/web/chatstore.js.
//
// The saved-chats list is on by default; message actions are always available. With the list off, the page keeps one chat,
// with "New chat" opening a fresh chat. History is stored by the local UI server.
//
// This file is loaded before app.js and uses its globals when its functions run: $, esc, icon, node, toast, store, settings,
// messages, attachments, busy, pending, setBusy, renderChat, renderAttachments, autosize, generateReply, releasePending.
// app.js calls initChats() once, from start().
"use strict";

const H = StrataHistory;
const untitled = () => tr("chat.untitled", "New chat");
const titleOf = (c) => H.chatTitle(c, untitled(), tr("chat.attachmentTitle", "Attachment chat"));
const node = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
};

// ------------------------------------------------------------------ state
let listOn = false;                  // the saved-chats list is on
let chats = [], chat = null, chatId = "";
let homeChat = null;                 // an unsent home draft is never a saved conversation
function homePage() {
  if (!homeChat || H.hasConversation(homeChat)) homeChat = H.newChat();
  return homeChat;
}
// Unsent text and attachment contents belong to one chat. Keep them only for
// this visit, outside the persisted chat records.
const composerDrafts = new Map();
let composerDraft = {text: "", attachments: []};
function saveComposerDraft() {
  composerDraft.text = $("input").value;
  composerDraft.attachments = attachments.slice();
  return composerDraft;
}
function restoreComposerDraft(draft = {text: "", attachments: []}) {
  composerDraft = draft;
  $("input").value = draft.text;
  attachments = draft.attachments.slice();
  renderAttachments();
  autosize();
}
function chatDraft(c) {
  if (!composerDrafts.has(c.id)) composerDrafts.set(c.id, {text: "", attachments: []});
  return composerDrafts.get(c.id);
}
function addDraftAttachment(owner, attachment) {
  if (owner === composerDraft) {
    attachments.push(attachment);
    saveComposerDraft();
    renderAttachments();
  } else owner.attachments.push(attachment);
}
let sidebarQuery = "", sidebarOpen = true;
let undoState = null;                // one change, in memory until a new question, another chat or a reload
let panel = null;                    // the open "Rewind to here" panel or answer editor: {kind, index, el}
const chatStore = StrataChatStore.createChatStore({
  onProblem(kind) {
    toast("warn", tr("store.title", "Chat list not saved"), kind === "memory"
      ? tr("store.memory", "This browser will not keep the chat list. It stays in memory until you close the page.")
      : kind === "quota" ? tr("store.quota", "This browser cannot keep more. The chats on the screen are still there.")
      : tr("store.failed", "The chat list could not be saved. The chats on the screen are still there."), 6000);
  },
});

// the open chat's messages are the page's `messages`; with the list on they are also the chat's, the same array
function setMessages(next) {
  messages = next;
  if (chat) chat.messages = next;
}
function generatingChat(c = chat) { return !!(busy && c && busy.chatId === c.id); }
function saveChat(owner = chat) {
  // A reply may finish while another conversation is on screen. Persist its
  // own record without changing the selected chat or its single-chat copy.
  if (owner && owner !== chat) {
    const index = chats.findIndex((item) => item.id === owner.id);
    if (index >= 0) chats[index] = owner;
    else if (H.hasConversation(owner)) chats.push(owner);
    owner.time = Date.now();
    chatStore.put(owner);
    renderSidebar();
    return;
  }
  if (!chat || chat.id !== chatId) {
    chat = chats.find((item) => item.id === chatId) || {...H.newChat(), id: chatId || H.newChat().id};
    chatId = chat.id;
  }
  chat.messages = messages;
  const saved = chats.some((item) => item.id === chatId);
  if (!saved && !H.hasConversation(chat)) {
    store.set("chatId", "");
    if (!listOn) store.set("chat", []);
    else renderSidebar();
    return;
  }
  if (!saved) chats.push(chat);
  if (homeChat === chat && H.hasConversation(chat)) homeChat = null;
  chat.time = Date.now();
  store.set("chatId", H.hasConversation(chat) ? chatId : "");
  chatStore.put(chat);
  if (!listOn) store.set("chat", H.cleanMessages(messages));
  else renderSidebar();
}
function stillWriting() { toast("warn", tr("busy.stillWriting", "Still writing"), tr("busy.stopFirst", "Stop the answer first.")); }

// ------------------------------------------------------------------ the saved-chats list (#1787)
// Turning the list on: the chat on the screen becomes the first record. Only when the switch is flipped in this visit: on a page
// load the list is the list, so a fresh chat stays empty and the single chat of before ("strata.chat") is read once, when the
// store is empty.
async function openChats(fromScreen) {
  const screenMessages = messages, screenChat = chat, screenDraft = fromScreen ? saveComposerDraft() : null;
  await chatStore.start();
  await chatStore.flush();
  chats = await chatStore.all();
  if (!chats.length && !fromScreen) {
    const old = store.get("chat", []);
    if (H.hasConversation({messages: old})) {
      const c = {...H.newChat(), messages: old, time: old[old.length - 1].time || Date.now()};
      chats = [c];
      chatStore.put(c);                                // the original browser copy is retained
    }
  }
  if (fromScreen) {
    chat = chats.find((c) => c.id === chatId) || screenChat || homePage();
    chat.messages = screenMessages;
    composerDrafts.set(chat.id, screenDraft);
  } else chat = chats.find((c) => c.id === store.get("chatId", "") && H.hasConversation(c)) || homePage();
  if (H.hasConversation(chat) && !chats.some((c) => c.id === chat.id)) chats.push(chat);
  chatId = chat.id;
  setMessages(chat.messages);
  restoreComposerDraft(chatDraft(chat));
  if (fromScreen) {
    store.set("chatId", H.hasConversation(chat) ? chatId : "");
    if (H.hasConversation(chat)) chatStore.put(chat);
  }
}
async function setChatList(on, fromScreen) {
  listOn = on;
  if (!on) clearSearchTarget();
  $("sidebar").hidden = !on;
  $("new-btn").hidden = on;                              // the list has its own New chat
  if (!on) {                                             // off writes the single chat, so a reload shows the chat you were in
    if (!fromScreen) await openChats(false);
    if (chat) messages = chat.messages;
    store.set("chat", H.cleanMessages(messages));
    renderChat();
    return;
  }
  await openChats(fromScreen);
  renderChat();
}

function groupName(key) {
  return {today: tr("group.today", "Today"), yesterday: tr("group.yesterday", "Yesterday"), week: tr("group.week", "Previous 7 days"),
          month: tr("group.month", "Previous 30 days"), older: tr("group.older", "Older")}[key];
}
function chatItem(c) {
  const t = titleOf(c);
  const row = node("div", `chat-item${c.id === chatId ? " on" : ""}`);
  row.dataset.id = c.id;
  row.innerHTML = `<button class="chat-item__title" data-open-chat title="${esc(t)}">${esc(t)}</button>` +
    (generatingChat(c) ? `<span class="chat-item__busy" role="status" aria-label="${esc(tr("busy.stillWriting", "Still writing"))}">${statusIcon("running")}</span>` : "") +
    `<span class="chat-item__actions">` +
    `<button class="st-btn st-btn--icon" data-rename aria-label="${esc(tr("sidebar.rename", "Rename this chat"))}" title="${esc(tr("sidebar.renameShort", "Rename"))}">${icon("edit")}</button>` +
    `<button class="st-btn st-btn--icon" data-delete aria-label="${esc(tr("sidebar.delete", "Delete this chat"))}" title="${esc(tr("sidebar.deleteShort", "Delete"))}">${icon("trash")}</button>` +
    `</span>`;
  row.querySelector("[data-delete]").disabled = generatingChat(c) || pending?.chatId === c.id;
  return row;
}
// The chat list already has the full local transcript. Only build previews
// for the visible page, and never render a search string as HTML.
let searchWords = [], searchLimit = 30, activeHit = null;
const expandedHits = new Map();

function searchPreview(element, text, context) {
  const ranges = H.matchRanges(text, searchWords, 12);
  const at = ranges[0]?.[0] || 0;
  let pos = Math.max(0, at - context);
  if (pos && /[\uDC00-\uDFFF]/.test(text[pos])) pos--;
  if (pos) element.append("…");
  for (const [start, end] of ranges) {
    if (start > at + 65) break;
    element.append(text.slice(pos, start), node("mark", "", text.slice(start, end)));
    pos = end;
  }
  element.append(text.slice(pos, pos + 80));
}

function searchResult({chat: c, turns}) {
  const group = node("div", "search-result");
  group.dataset.id = c.id;
  const row = chatItem(c), title = row.querySelector("[data-open-chat]");
  title.replaceChildren();
  searchPreview(title, titleOf(c), 4);
  group.append(row);
  const count = expandedHits.get(c.id) || 2;
  for (const index of turns.slice(0, count)) {
    const m = c.messages[index];
    const hit = node("button", "search-hit");
    hit.type = "button";
    hit.dataset.turn = index;
    if (m === activeHit) hit.setAttribute("aria-current", "true");
    const label = node("span", "search-hit__label", m.role === "user" ? "質問" : "回答");
    const snippet = node("span", "search-hit__text");
    // Keep surrounding emphasis and inline code legible, while still
    // allowing searches for literal Markdown punctuation.
    const preview = m.role === "assistant" && !searchWords.some(word => /[~*`]/.test(word))
      ? m.text.replace(/\*\*|~~|`/g, "") : m.text;
    searchPreview(snippet, preview, 9);
    hit.append(label, snippet);
    group.append(hit);
  }
  if (turns.length > count) {
    const more = node("button", "search-more", "ほか" + Math.min(20, turns.length - count) + "件の発言を表示");
    more.type = "button";
    more.onclick = () => {
      expandedHits.set(c.id, count + 20);
      const next = searchResult({chat: c, turns});
      group.replaceWith(next);
      next.querySelectorAll(".search-hit")[count].focus({preventScroll: true});
    };
    group.append(more);
  }
  return group;
}

function clearSearchTarget() {
  if (!activeHit) return;
  activeHit = null;
  CSS.highlights?.delete("chat-match");
  $("chat").querySelector(".search-target")?.classList.remove("search-target");
}

// Search rendered answer text across inline markup. CSS highlights leave the
// Markdown DOM, copy behavior, saved messages and browser selection intact.
function highlightTurn(el) {
  if (!CSS.highlights) return;
  const ranges = [];
  for (const root of el.querySelectorAll(".answer-part, .st-msg--user > .st-bubble")) {
    const walk = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    const parts = [];
    let text = "";
    for (let n; (n = walk.nextNode());) {
      if (!n.length || n.parentElement.closest("button, [hidden], [aria-hidden=true], .katex-mathml")) continue;
      parts.push({start: text.length, n});
      text += n.data;
    }
    let part = 0;
    for (const [a, b] of H.matchRanges(text, searchWords)) {
      const range = new Range();
      while (parts[part].start + parts[part].n.length <= a) part++;
      range.setStart(parts[part].n, a - parts[part].start);
      while (parts[part].start + parts[part].n.length < b) part++;
      range.setEnd(parts[part].n, b - parts[part].start);
      ranges.push(range);
    }
  }
  if (ranges.length) CSS.highlights.set("chat-match", new Highlight(...ranges));
  return ranges.find(range => range.getClientRects().length);
}

function openSearchResult(group, button) {
  if (resourceOperation) { stillWriting(); return; }
  const id = group.dataset.id, hit = button || group.querySelector(".search-hit");
  const index = hit ? Number(hit.dataset.turn) : -1;
  clearSearchTarget();
  if (id !== chatId) openChat(id, {fromSearch: true});
  if (chatId !== id) return;
  const narrow = matchMedia("(max-width: 760px)").matches;
  if (narrow) setSidebar(false, false);
  const el = $("chat").querySelector('.st-msg[data-i="' + index + '"]');
  if (!el) return;
  activeHit = messages[index];
  const box = $("sidebar-list");
  box.querySelector(".search-hit[aria-current]")?.removeAttribute("aria-current");
  const selected = box.querySelector(".search-result:has(.chat-item.on)")
    ?.querySelector('[data-turn="' + index + '"]');
  selected?.setAttribute("aria-current", "true");
  if (!narrow && document.activeElement !== $("sidebar-search")) selected?.focus({preventScroll: true});
  stickToBottom = false;
  readingToolOutput = false;
  const range = highlightTurn(el);
  if (!range) el.classList.add("search-target");
  const scroll = $("chat-scroll"), rect = (range || el).getBoundingClientRect();
  scroll.scrollTop += rect.top - scroll.getBoundingClientRect().top - scroll.clientHeight * (range ? 0.35 : 0.1);
}

function renderSidebar(force = false) {
  if (!listOn) return;
  const box = $("sidebar-list");
  if (!force && box.querySelector(".chat-item__input")) return;
  const visible = chats.filter(H.hasConversation);
  const list = H.searchChats(visible, searchWords, titleOf);
  const status = $("search-count");
  status.hidden = !searchWords.length;
  status.textContent = searchWords.length ? list.length + "件のチャット · " +
    list.reduce((n, item) => n + item.turns.length, 0) + "件の発言" : "";
  const fragment = document.createDocumentFragment();
  if (!list.length) {
    fragment.append(node("p", "muted small sidebar-empty", searchWords.length ? tr("sidebar.noMatch", "No chat matches") : tr("sidebar.none", "No chats yet")));
  } else if (searchWords.length) {
    for (const item of list.slice(0, searchLimit)) fragment.append(searchResult(item));
    if (list.length > searchLimit) {
      const more = node("button", "search-more", "さらにチャットを表示");
      more.type = "button";
      more.onclick = () => {
        const next = searchLimit;
        searchLimit += 30;
        renderSidebar();
        box.querySelectorAll("[data-open-chat]")[next]?.focus({preventScroll: true});
      };
      fragment.append(more);
    }
  } else {
    let group = "";
    for (const {chat: c} of list) {
      const g = H.groupKey(c.time);
      if (g !== group) { group = g; fragment.append(node("p", "sidebar-group", groupName(g))); }
      fragment.append(chatItem(c));
    }
  }
  box.replaceChildren(fragment);
  $("sidebar-foot").textContent = chatStore.storage === "sqlite"
    ? tr("sidebar.footSqlite", {one: "{n} chat · saved on this PC", other: "{n} chats · saved on this PC"}, {n: visible.length})
    : tr("sidebar.foot", {one: "{n} chat · kept in this browser", other: "{n} chats · kept in this browser"}, {n: visible.length});
}

function showChat(c, {fromSearch = false} = {}) {
  if (typeof StrataCodeRunner !== "undefined") StrataCodeRunner.cancelAll();
  if (generatingChat()) saveChat(chat);
  saveComposerDraft();
  clearUndo();
  chat = c; chatId = c.id; messages = c.messages;
  restoreComposerDraft(chatDraft(c));
  store.set("chatId", H.hasConversation(chat) ? chatId : "");
  if (!H.hasConversation(chat) || !listOn) store.set("chat", H.cleanMessages(messages));
  // Reading an existing search result must not write a new revision.
  if (!fromSearch && H.hasConversation(chat)) chatStore.put(chat);
  renderChat();
  setBusy(!!busy);
}
function openChat(id, options) {
  if (resourceOperation) { stillWriting(); return; }
  const c = chats.find((x) => x.id === id);
  if (!c || c === chat) return;
  closePanel();
  showChat(c, options);
}
function startChat() {
  if (resourceOperation) { stillWriting(); return false; }
  closePanel();
  const c = homePage();
  if (chat !== c) showChat(c);
  store.set("chatId", "");
  showTab("chat");
  $("input").focus();
  return true;
}
function deletableChatIndex(c) {
  if (generatingChat(c) || pending?.chatId === c.id || (resourceOperation && c.id === chatId)) { stillWriting(); return -1; }
  return chats.indexOf(c);
}
function deleteChat(c) {
  const dialog = $("chat-delete-dialog");
  if (dialog.open || deletableChatIndex(c) < 0) return;
  const id = c.id, name = $("chat-delete-name"), confirm = $("chat-delete-confirm");
  name.textContent = titleOf(c);
  $("chat-delete-cancel").onclick = () => dialog.close();
  // Escape closes the native dialog too. A delayed close event must not reset a new prompt.
  dialog.onclose = () => {
    if (dialog.open) return;
    name.textContent = "";
    confirm.onclick = null;
    $("chat-delete-cancel").onclick = null;
    dialog.onclose = null;
  };
  confirm.onclick = function accept() {
    if (!dialog.open || confirm.onclick !== accept) return;
    dialog.close();
    // A background reply or a list refresh may have changed the target while the dialog was open.
    if (c.id === id) removeChat(c);
  };
  dialog.showModal();
}
// The rendered order can differ from `chats` because of search and sorting.
// After rebuilding, keep the same title or the nearest remaining result.
function sidebarFocusAfterChange(id) {
  const rows = () => Array.from($("sidebar-list").querySelectorAll(".chat-item"));
  const items = rows();
  const index = items.findIndex(row => row.dataset.id === id);
  const neighbor = (items[index + 1] || items[index - 1])?.dataset.id;
  return {
    neighbor,
    restore() {
      const list = rows();
      const row = list.find(item => item.dataset.id === id) || list.find(item => item.dataset.id === neighbor);
      const target = row?.querySelector("[data-open-chat]") || $(searchWords.length ? "sidebar-search" : "sidebar-new");
      target.focus();
    },
  };
}
function removeChat(c) {
  const i = deletableChatIndex(c);
  if (i < 0) return;
  const focus = sidebarFocusAfterChange(c.id);
  chats.splice(i, 1);
  chatStore.remove(c.id);
  if (c.id === chatId) {
    closePanel();
    const next = chats.find(item => item.id === focus.neighbor) || chats.find(H.hasConversation) || homePage();
    showChat(next);
  } else renderSidebar();
  composerDrafts.delete(c.id);
  focus.restore();
}
// rename: the row turns into a field; Enter or a click outside keeps the name, Escape gives it up
function renameChat(row, c) {
  const title = row.querySelector(".chat-item__title");
  const input = node("input", "st-input chat-item__input");
  input.value = titleOf(c);
  input.setAttribute("aria-label", tr("sidebar.nameFor", "Name for this chat"));
  title.replaceWith(input);
  input.focus(); input.select();
  let done = false;
  const finish = (keep, focus) => {
    if (done) return;
    done = true;
    if (keep) { c.title = input.value.trim(); chatStore.put(c); }
    renderSidebar(true);
    focus?.restore();
  };
  input.addEventListener("keydown", (e) => {
    if (e.isComposing || e.keyCode === 229) return;
    if (e.key === "Enter" || e.key === "Escape") {
      e.preventDefault();
      finish(e.key === "Enter", sidebarFocusAfterChange(c.id));
    }
  });
  input.addEventListener("blur", () => finish(true));
}
function setSidebar(open, save) {
  sidebarOpen = open;
  $("sidebar").dataset.open = String(open);
  const t = open ? tr("sidebar.collapse", "Collapse the chat list") : tr("sidebar.expand", "Open the chat list");
  $("sidebar-toggle").title = t; $("sidebar-toggle").setAttribute("aria-label", t);
  $("sidebar-toggle").setAttribute("aria-expanded", String(open));
  if (save) store.set("sidebar", open);
}

// a chat that was branched from another says so, and links back while the original is still in the list
function renderParent() {
  const bar = $("chat-parent");
  const p = listOn && chat ? chat.parent : null;
  bar.hidden = !p;
  if (!p) return;
  const alive = chats.some((c) => c.id === p.id);
  bar.innerHTML = "";
  bar.appendChild(node("span", "muted", tr("branch.from", "Branched from “{title}”", {title: p.title})));
  if (alive) {
    const b = node("button", "st-btn st-btn--secondary", tr("branch.open", "Open the original"));
    b.type = "button";
    b.onclick = () => openChat(p.id);
    bar.appendChild(b);
  }
}

// ------------------------------------------------------------------ edit, regenerate, go back (#2615, #3823)
// Every change keeps the messages it replaced for one Undo: a new question, another chat or a reload ends it.
// Local edits belong to the visible chat. Another chat's run only blocks
// actions that send a new model request, not local edits, rewinds or Undo.
const pendingForChat = () => !!(pending && (!pending.chatId || pending.chatId === chatId));
const historyOperationBusy = () => modelSwitching || !!modelOp || !!resourceOperation || generatingChat();
const historyRequestBusy = () => historyOperationBusy() || !!busy;
const historyLocked = () => historyOperationBusy() || !!panel || pendingForChat();
const historyRequestLocked = () => historyRequestBusy() || !!panel || pendingForChat();
function clearUndo() { undoState = null; renderUndoBar(); }
function renderUndoBar() {
  let el = $("history-undo");
  if (!undoState) { if (el) el.remove(); return; }
  if (!el) {
    el = node("div", "history-undo");
    el.id = "history-undo";
    el.setAttribute("role", "status");
    el.innerHTML = "<span></span><button type=\"button\" class=\"st-btn st-btn--secondary\"></button>";
    el.querySelector("button").onclick = undoHistory;
    $("composer").before(el);
  }
  el.querySelector("span").textContent = undoState.text;
  el.querySelector("button").textContent = tr("undo", "Undo");
  el.querySelector("button").disabled = historyLocked();
}
// replace the messages with `next`; text says what happened, for the Undo bar
function commit(next, text) {
  undoState = {messages, text, inserted: undefined, draftBefore: null};
  setMessages(next);
  saveChat();
  renderChat();
  return undoState;
}
function undoHistory() {
  if (!undoState || historyLocked()) return false;
  const u = undoState;
  setMessages(u.messages);
  if (u.inserted !== undefined && $("input").value === u.inserted && u.draftBefore) {   // the box still holds what the rewind put there
    $("input").value = u.draftBefore.text;
    attachments = u.draftBefore.attachments;
    renderAttachments(); autosize();
  }
  undoState = null;
  saveChat();
  renderChat();
  $("input").focus();
  return true;
}
const hiddenText = (n) => tr("hist.hidden", {one: "{n} message hidden", other: "{n} messages hidden"}, {n});

function msgActions(m, i) {
  if (m.role !== "user" && m.role !== "assistant") return null;
  if (busy && busy.msg === m) return null;              // no actions on the answer still being written
  const user = m.role === "user";
  const row = node("div", `history-actions history-actions--${user ? "user" : "assistant"}`);
  const lock = historyLocked();
  const add = (symbol, label, title, run, disabled = lock, attr = "") => {
    const b = node("button", "st-btn st-btn--icon");
    b.type = "button"; b.title = title; b.disabled = disabled;
    b.setAttribute("aria-label", label);
    if (attr) b.setAttribute(attr, "");
    b.innerHTML = icon(symbol);
    b.onclick = () => run(b);
    row.appendChild(b);
  };
  if (user) {
    const copy = tr("hist.copyUser", "Copy message"), edit = tr("hist.editUser", "Edit message");
    add("copy", copy, copy, (b) => copyText(m.text || "", b), !m.text, "data-msg-user-copy");
    add("edit", edit, edit, () => editUserAt(i), historyRequestLocked(), "data-msg-user-edit");
  } else {
    if (H.questionIndex(messages, i) >= 0)
      add("refresh", tr("hist.regenerate", "Regenerate"), tr("hist.regenerateTitle", "Ask for a new answer to this question. Tools may run again."), () => regenerateAt(i), historyRequestLocked());
    add("edit", tr("hist.editAnswer", "Edit answer"), tr("hist.editAnswerTitle", "Correct the answer's text. No request is sent."), () => editAnswerAt(i));
    add("clock", tr("hist.rewind", "Rewind to here"), tr("hist.rewindTitle", "Go back to this point in the chat"), () => openRewind(i));
  }
  return row;
}
// Reuse this mount point both when building a message and when its lock changes.
function mountMsgActions(el, m, i) {
  const old = el.querySelector(".history-actions");
  if (old) old.remove();
  // A language/theme repaint may replace the message element while an editor
  // is open. Move its live fields, preserving unsent edits and caret state.
  if (panel && panel.index === i && panel.el !== el) {
    const open = panel.el.querySelector(".history-panel, .history-editor");
    if (open) {
      el.appendChild(open);
      if (panel.kind === "edit" || panel.kind === "edit-user") el.dataset.editing = "true";
      panel.el = el;
    }
  }
  const row = msgActions(m, i);
  if (row) (m.role === "assistant" ? el.querySelector(".st-msg__meta") || el : el).appendChild(row);
}
// true when a history change may start now (and says why not when it may not)
function historyReady(request = false) {
  if (modelSwitching) { toast("warn", tr("model.switching", "Switching model…"), ""); return false; }
  if ((request && busy) || generatingChat() || resourceOperation) { stillWriting(); return false; }
  if (modelOp) { toast("warn", tr("model.switchBusy", "Wait for the current reply or operation to finish."), ""); return false; }
  if (panel) { toast("warn", tr("hist.finishFirst", "Finish what is open first"), tr("hist.finishFirstText", "Save it or press Cancel.")); return false; }
  if (pendingForChat()) { toast("warn", tr("hist.pendingFirst", "A message is waiting"), tr("hist.pendingFirstText", "Send it or take it back first.")); return false; }
  return true;
}
// Update the action locks without replacing message contents (an answer may be streaming into one).
function syncActions() {
  for (const el of $("chat").querySelectorAll(".st-msg")) {
    const i = +el.dataset.i;
    if (messages[i]) mountMsgActions(el, messages[i], i);
  }
}
function closePanel() {
  if (!panel) return;
  const {el} = panel;
  const open = el.querySelector(".history-panel, .history-editor");
  if (open) open.remove();
  delete el.dataset.editing;
  panel = null;
  setBusy(!!busy);
}
function regenerateAt(i) {
  if (!historyReady(true)) return false;
  const plan = H.regenerate(messages, i);
  if (!plan) return false;
  // generateReply validates the projected history after checking its summary.
  if (H.lostAttachments(plan.question)) {
    toast("warn", tr("hist.lostTitle", "Attachments need to be added again"), tr("hist.lostText", "This browser kept their names, not their contents. Start a new chat and attach them again."), 7000);
    return false;
  }
  commit(plan.keep, tr("hist.replaced", "The answer was replaced"));
  return generateReply();
}

// Edit a user turn in place. Opening/cancelling never touches history or the
// composer; Send replaces only text and retains the original attachment data.
function editUserAt(i) {
  if (!historyReady(true) || !messages[i] || messages[i].role !== "user") return false;
  const m = messages[i], el = $("chat").querySelector(`[data-i="${i}"]`);
  if (!el) return false;
  const box = node("div", "history-editor history-editor--user");
  box.innerHTML = "<label></label><textarea class=\"st-input\" rows=\"6\"></textarea><p class=\"muted small\"></p>" +
    "<div class=\"history-editor__actions\"><button type=\"button\" class=\"st-btn st-btn--primary\" data-edit-send></button>" +
    "<button type=\"button\" class=\"st-btn st-btn--secondary\" data-edit-cancel></button></div>";
  const label = tr("hist.editUserLabel", "Edit your message");
  box.querySelector("label").textContent = label;
  const input = box.querySelector("textarea");
  input.setAttribute("aria-label", label);
  input.value = m.text || "";
  box.querySelector("p").textContent = tr("hist.editUserNote", "Sending replaces this message and the replies after it. Undo restores them.");
  const send = box.querySelector("[data-edit-send]");
  send.textContent = tr("hist.sendUser", "Send");
  send.onclick = () => sendUserEdit(i, input.value);
  const cancel = () => { closePanel(); $("input").focus(); };
  const cancelButton = box.querySelector("[data-edit-cancel]");
  cancelButton.textContent = tr("cancel", "Cancel");
  cancelButton.onclick = cancel;
  input.onkeydown = (e) => {
    if (e.isComposing || e.keyCode === 229) return;
    if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); cancel(); }
    else if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); e.stopPropagation(); send.click(); }
  };
  el.dataset.editing = "true";
  el.appendChild(box);
  panel = {kind: "edit-user", index: i, el, message: m};
  setBusy(!!busy);
  input.focus();
  input.scrollIntoView({block: "nearest"});
  return true;
}
function sendUserEdit(i, text) {
  if (historyRequestBusy() || pendingForChat() || !panel || panel.kind !== "edit-user" || panel.index !== i ||
      panel.message !== messages[i] || messages[i].role !== "user" || typeof text !== "string") return false;
  const original = messages[i], plan = H.rewind(messages, i);
  if (!plan) return false;
  const edited = {...original, text}; // preserve time, images/files and other message metadata
  if (!text.trim() && !(edited.images || []).length && !(edited.files || []).length) {
    toast("warn", tr("hist.emptyUser", "The message is empty"), tr("hist.emptyUserText", "Write a message before sending."));
    return false;
  }
  const next = [...plan.keep, edited];
  if (next.some((m) => m.role === "user" && H.lostAttachments(m))) {
    toast("warn", tr("hist.lostTitle", "Attachments need to be added again"), tr("hist.lostText", "This browser kept their names, not their contents. Start a new chat and attach them again."), 7000);
    return false;
  }
  if (!canUseModelImages([], edited.images || [])) return false;
  closePanel();
  commit(next, tr("hist.userEdited", "Message edited and sent"));
  return generateReply();
}

// edit an answer: its text, in place. The old thinking and tool calls go, and so do the messages after it.
function editAnswerAt(i) {
  if (!historyReady() || messages[i]?.role !== "assistant") return false;
  const m = messages[i], el = $("chat").querySelector(`[data-i="${i}"]`);
  const later = messages.length - i - 1;
  const box = node("div", "history-editor");
  box.innerHTML = "<label></label><textarea class=\"st-input\" rows=\"6\"></textarea><p class=\"muted small\"></p>" +
    "<div class=\"history-editor__actions\"><button type=\"button\" class=\"st-btn st-btn--primary\" data-edit-save></button>" +
    "<button type=\"button\" class=\"st-btn st-btn--secondary\" data-edit-cancel></button></div>";
  const label = tr("hist.editLabel", "Edit the answer");
  box.querySelector("label").textContent = label;
  const input = box.querySelector("textarea");
  input.setAttribute("aria-label", label);
  input.value = m.text || "";
  box.querySelector("p").textContent = (later ? tr("hist.editRemoves", {one: "Saving hides the {n} message after it. ", other: "Saving hides the {n} messages after it. "}, {n: later}) : "") +
    tr("hist.editNote", "The answer's old thinking and tool calls are removed. No request is sent.");
  const save = box.querySelector("[data-edit-save]");
  save.textContent = tr("hist.save", "Save");
  box.querySelector("[data-edit-cancel]").textContent = tr("cancel", "Cancel");
  save.onclick = () => saveAnswerEdit(i, input.value);
  box.querySelector("[data-edit-cancel]").onclick = closePanel;
  input.onkeydown = (e) => {
    if (e.isComposing || e.keyCode === 229) return;
    if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); closePanel(); }
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); save.click(); }
  };
  el.dataset.editing = "true";
  el.appendChild(box);
  panel = {kind: "edit", index: i, el};
  setBusy(!!busy);
  input.focus();
  input.scrollIntoView({block: "nearest"});
  return true;
}
function saveAnswerEdit(i, text) {
  if (historyOperationBusy() || pendingForChat() || !panel || panel.kind !== "edit" || panel.index !== i) return false;
  if (typeof text !== "string" || !text.trim()) { toast("warn", tr("hist.empty", "The answer is empty"), tr("hist.emptyText", "Write something before saving.")); return false; }
  const plan = H.editAnswer(messages, i, text, tr("hist.edited", "Edited"));
  if (!plan) return false;
  closePanel();
  commit(plan.keep, plan.hidden ? tr("hist.editedHidden", {one: "Answer edited, {n} message hidden", other: "Answer edited, {n} messages hidden"}, {n: plan.hidden})
                                : tr("hist.editedOnly", "Answer edited"));
  return true;
}

// "Rewind to here" asks what to do (#3823): go back HERE (this chat, with an Undo) or BRANCH (a new chat, this one stays)
function openRewind(i) {
  if (!historyReady() || (messages[i]?.role !== "user" && messages[i]?.role !== "assistant")) return false;
  const m = messages[i], el = $("chat").querySelector(`[data-i="${i}"]`);
  const user = m.role === "user";
  const box = node("div", "history-panel");
  box.setAttribute("role", "group");
  box.setAttribute("aria-label", tr("rewind.title", "Rewind to here"));
  const choice = (label, text, run, primary) => {
    const row = node("div", "history-choice");
    const b = node("button", `st-btn ${primary ? "st-btn--primary" : "st-btn--secondary"}`, label);
    b.type = "button"; b.onclick = run;
    row.appendChild(b);
    row.appendChild(node("span", "muted small", text));
    box.appendChild(row);
  };
  choice(user ? tr("rewind.hereUser", "Edit and send again here") : tr("rewind.hereAnswer", "Continue from here"),
         user ? tr("rewind.hereUserText", "Hides this message and the ones after it, and puts your message in the box below. Undo brings them back.")
              : tr("rewind.hereAnswerText", "Hides the messages after this answer. Undo brings them back."),
         () => rewindHere(i), true);
  if (listOn) {
    choice(tr("rewind.branch", "Branch from here"),
           user ? tr("rewind.branchUserText", "Starts a new chat with the messages before this one, and puts your message in its box. This chat stays as it is.")
                : tr("rewind.branchAnswerText", "Starts a new chat with the messages up to this answer. This chat stays as it is."),
           () => branchHere(i), false);
  } else {
    box.appendChild(node("p", "muted small", tr("rewind.noList", "To start a new chat from here, turn on Saved chats list in Settings > General.")));
  }
  const cancel = node("button", "st-btn st-btn--secondary", tr("cancel", "Cancel"));
  cancel.type = "button"; cancel.onclick = closePanel;
  box.appendChild(cancel);
  box.onkeydown = (e) => { if (!e.isComposing && e.keyCode !== 229 && e.key === "Escape") { e.preventDefault(); closePanel(); } };
  el.appendChild(box);
  panel = {kind: "rewind", index: i, el};
  setBusy(!!busy);
  box.querySelector("button").focus();
  box.scrollIntoView({block: "nearest"});
  return true;
}
function fillBox(draft) {
  $("input").value = draft.text;
  attachments = [...draft.images, ...draft.files];
  renderAttachments();
  autosize();
  if (draft.lost) toast("warn", tr("hist.lostTitle", "Attachments need to be added again"), tr("hist.lostText2", "This browser kept their names, not their contents. Attach them again."), 7000);
}
function rewindHere(i) {
  if (historyOperationBusy() || pendingForChat() || !panel || panel.kind !== "rewind") return false; // called from the open panel
  const plan = H.rewind(messages, i);
  if (!plan) return false;
  const draftBefore = {text: $("input").value, attachments: attachments.slice()};
  closePanel();
  const u = commit(plan.keep, plan.hidden ? hiddenText(plan.hidden) : tr("hist.nothingHidden", "Back at this message"));
  if (plan.draft) { u.draftBefore = draftBefore; fillBox(plan.draft); u.inserted = $("input").value; }
  $("input").focus();
  return true;
}
function branchHere(i) {
  if (!listOn || historyOperationBusy() || pendingForChat() || !panel || panel.kind !== "rewind") return false;
  const plan = H.rewind(messages, i);
  if (!plan) return false;
  closePanel();
  const c = H.branch(chat, plan.keep, plan.keep.length, tr("branch.title", "Branch of {title}", {title: titleOf(chat)}));
  if (H.hasConversation(c)) chats.push(c);
  showChat(c);
  if (plan.draft) fillBox(plan.draft);
  $("input").focus();
  toast("info", tr("branch.started", "Branch started"), tr("branch.startedText", "The chat you were in is unchanged, in the list on the left."));
  return true;
}

// ------------------------------------------------------------------ wiring (called once by app.js)
function initChats() {
  $("sidebar-toggle").onclick = () => setSidebar(!sidebarOpen, true);
  $("sidebar-new").onclick = startChat;
  $("home-btn").onclick = startChat;
  const search = $("sidebar-search"), list = $("sidebar-list");
  const focusSearch = () => {
    setSidebar(true, false);
    search.focus();
    search.select();
  };
  $("sidebar-search-button").onclick = focusSearch;
  let timer;
  const applySearch = () => {
    clearTimeout(timer);
    if (sidebarQuery === search.value) return;
    sidebarQuery = search.value;
    searchWords = H.searchTerms(sidebarQuery);
    clearSearchTarget();
    expandedHits.clear();
    searchLimit = 30;
    renderSidebar();
    list.scrollTop = 0;
  };
  search.addEventListener("input", e => {
    clearTimeout(timer);
    if (e.isComposing) return;
    if (search.value.trim()) timer = setTimeout(applySearch, 100);
    else applySearch();
  });
  search.addEventListener("compositionend", applySearch);
  document.addEventListener("keydown", e => {
    if (e.isComposing || e.keyCode === 229 || !listOn || $("sidebar").inert || $("view-chat").hidden ||
        document.querySelector("dialog[open]") || $("drawer").dataset.open === "true") return;
    if (e.ctrlKey && !e.altKey && !e.shiftKey && e.key.toLowerCase() === "k") {
      e.preventDefault();
      focusSearch();
      return;
    }
    if (e.target !== search && !e.target.closest?.(".search-hit, .search-result [data-open-chat]")) return;
    if (e.key === "Escape") {
      e.preventDefault();
      search.value = "";
      applySearch();
      search.focus();
      return;
    }
    if (e.target === search && (e.key === "Enter" || e.key === "ArrowDown")) {
      applySearch();
      if (!searchWords.length) return;
      e.preventDefault();
      const first = list.querySelector(".search-result");
      const item = first?.querySelector(".search-hit") || first?.querySelector("[data-open-chat]");
      if (e.key === "Enter") item?.click();
      else item?.focus();
    } else if (e.target !== search && (e.key === "ArrowUp" || e.key === "ArrowDown")) {
      e.preventDefault();
      const hits = [...list.querySelectorAll(".search-hit, .search-result:not(:has(.search-hit)) [data-open-chat]")];
      const next = hits.indexOf(e.target) + (e.key === "ArrowDown" ? 1 : -1);
      (next < 0 ? search : hits[next])?.focus();
    }
  });
  $("sidebar-list").addEventListener("click", (e) => {
    // a click inside the rename field is caret placement, not a click on the row: the row's handler would open the chat,
    // which re-renders the list and takes the field away mid-click
    if (e.target.closest(".chat-item__input, .search-more")) return;
    const result = e.target.closest(".search-result");
    if (result && e.target.closest(".search-hit, [data-open-chat]")) {
      if (sidebarQuery !== search.value) { applySearch(); return; }
      openSearchResult(result, e.target.closest(".search-hit"));
      return;
    }
    const row = e.target.closest(".chat-item");
    if (!row) return;
    const c = chats.find((x) => x.id === row.dataset.id);
    if (!c) return;
    if (e.target.closest("[data-delete]")) { deleteChat(c); return; }
    if (e.target.closest("[data-rename]")) { renameChat(row, c); return; }
    openChat(c.id);
  });
  // a narrow screen starts with the list closed so the chat has room
  setSidebar(store.get("sidebar", true) && !matchMedia("(max-width: 760px)").matches, false);
}
