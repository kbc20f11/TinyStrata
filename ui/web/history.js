// serve/web/history.js - what the chat history does to a list of messages. Pure functions: no page, no storage, no clock of
// their own, so they can be tested alone (serve/test_web_history.js). app.js draws the controls and keeps the state.
//
// One design for five proposals (see docs/DETAILS.md, "The web page"):
//   #2615 (uppet)         edit your question, correct an answer, regenerate, go back, undo
//   #1787 (Scotty-Hudson)  saved chats in a list, kept in this browser (IndexedDB), renamed, deleted, searched
//   #3823 (xvcezrqpbxtpzblrt) "Rewind to here" asks: edit and send again HERE, or BRANCH into a new chat
//   #3550 / #4004           the header's Load / Unload; sending while an answer is being written (app.js)
// A message list is an array of {role, text, time, images, files, reasoning, tools, meta, ...}; an attachment that was read
// in this page has its contents (image url, file text), one that came back from the browser's store has its name only.
"use strict";
(function (root) {
  const TITLE_MAX = 60;

  const newChatId = (now, rnd) => `c${now.toString(36)}${Math.floor(rnd * 1e6).toString(36)}`;
  function newChat(now = Date.now(), rnd = Math.random()) {
    return {id: newChatId(now, rnd), title: "", time: now, messages: []};
  }
  const nonemptyText = (value) => typeof value === "string" && !!value.trim();
  const items = (value) => Array.isArray(value) && value.length > 0;
  const firstLine = (value) => typeof value === "string" ? value.split(/\r?\n/).map((line) => line.trim()).find(Boolean) || "" : "";
  const transcript = (c) => Array.isArray(c?.messages) ? c.messages : [];
  // Presentation only: hiding an empty record must never delete it or alter its
  // saved identity/revision (an edit or rewind may temporarily make it empty).
  function hasConversation(c) {
    return transcript(c).some((m) => m && ["user", "assistant"].includes(m.role) &&
      (nonemptyText(m.text) || nonemptyText(m.reasoning) || items(m.images) || items(m.files) || items(m.tools) ||
       nonemptyText(m.error) || (m.error && typeof m.error === "object" && Object.keys(m.error).length > 0)));
  }
  // The first meaningful question owns the automatic title. An attachment-only
  // question keeps its filename when the user later sends a text follow-up.
  function chatTitle(c, untitled = "New chat", attachmentTitle = "Attachment chat") {
    if (nonemptyText(c?.title)) return c.title;
    const messages = transcript(c);
    const first = messages.find((m) => m && m.role === "user" &&
      (nonemptyText(m.text) || items(m.images) || items(m.files)));
    const line = firstLine(first?.text);
    if (line) return line.slice(0, TITLE_MAX);
    const attachments = first ? [...(Array.isArray(first.images) ? first.images : []),
                                  ...(Array.isArray(first.files) ? first.files : [])] : [];
    const named = attachments.map((item) => firstLine(item?.name)).find(Boolean);
    if (named) return named.slice(0, TITLE_MAX);
    if (attachments.length) return attachmentTitle;
    const answer = messages.filter((m) => m && m.role === "assistant").map((m) => firstLine(m.text)).find(Boolean);
    if (answer) return answer.slice(0, TITLE_MAX);
    return untitled;
  }

  // pictures and files are kept as their names only: a data URL would fill the browser's storage
  const cleanMessages = (list) => list.map((m) => ({...m, images: (m.images || []).map((i) => ({name: i.name})),
                                                    files: (m.files || []).map((f) => ({name: f.name}))}));
  const cleanChat = (c) => ({...c, messages: cleanMessages(c.messages)});

  // "today" | "yesterday" | "week" | "month" | "older", by calendar days back from now
  function groupKey(t, now = Date.now()) {
    const days = Math.floor((now - t) / 86400000);
    if (!days) return "today";
    if (days === 1) return "yesterday";
    if (days <= 7) return "week";
    if (days <= 30) return "month";
    return "older";
  }
  // Keep offsets in the original text, including half-width kana where
  // a voiced sound mark and the preceding character can become one.
  function fold(text, joins) {
    if (/[｡-ﾟ]/.test(text)) text = text.replace(/[｡-ﾟ][ﾞﾟ]?/g, (part, start) => {
      const kana = part.normalize("NFKC");
      if (joins && kana.length < part.length) joins.push(start);
      return kana;
    });
    return text.replace(/[！-～]/g, c => String.fromCharCode(c.charCodeAt(0) - 0xfee0))
               .replace(/İ/g, "i").toLowerCase();
  }
  function searchTerms(query) {
    return [...new Set(fold(query).split(/\s+/).filter(Boolean))];
  }
  // All terms must occur in this chat, possibly in different turns. Never
  // index the contents of attachments, model reasoning, or tool responses.
  function searchChats(chats, terms, titleOf) {
    const results = [];
    for (const chat of chats) {
      const turns = [];
      if (terms.length) {
        const title = fold(titleOf(chat));
        const missing = new Set(terms.filter(term => !title.includes(term)));
        for (let i = chat.messages.length - 1; i >= 0; --i) {
          const m = chat.messages[i];
          if (!m || (m.role !== "user" && m.role !== "assistant") || !nonemptyText(m.text)) continue;
          const text = fold(m.text);
          let hit = false;
          for (const term of terms) {
            if (!text.includes(term)) continue;
            hit = true;
            missing.delete(term);
          }
          if (hit) turns.push(i);
        }
        if (missing.size) continue;
      }
      results.push({chat, turns});
    }
    return results.sort((a, b) => b.chat.time - a.chat.time);
  }

  // Highlight literal matches only. Bound the number of ranges even for a
  // very common character in a long answer.
  function matchRanges(value, terms, limit = 100) {
    const joins = [], text = fold(value, joins), ranges = [];
    for (const term of terms) {
      let count = 0;
      for (let start = text.indexOf(term); start !== -1 && count < limit; start = text.indexOf(term, start + term.length)) {
        ranges.push([start, start + term.length]);
        count++;
      }
    }
    ranges.sort((a, b) => a[0] - b[0]);
    const merged = [];
    for (const range of ranges) {
      const last = merged.at(-1);
      if (last && range[0] <= last[1]) last[1] = Math.max(last[1], range[1]);
      else if (merged.length < limit) merged.push(range);
      else break;
    }
    let skip = 0;
    for (const pair of merged) {
      for (let i = 0; i < 2; i++) {
        while (skip < joins.length && joins[skip] < pair[i] + skip) skip++;
        pair[i] += skip;
      }
    }
    return merged;
  }

  // Can a user turn be sent again as it was? A picture or file that came back from the browser's store has only its name.
  const lostAttachments = (m) => ((m.images || []).filter((x) => !x.url).length + (m.files || []).filter((x) => typeof x.text !== "string").length);
  // what goes back into the message box when a user turn is edited: its text and the attachments that still have contents
  function draftOf(m) {
    return {text: m.text || "",
            images: (m.images || []).filter((x) => x.url).map((x) => ({kind: "image", name: x.name, url: x.url})),
            files: (m.files || []).filter((x) => typeof x.text === "string").map((x) => ({kind: "file", name: x.name, text: x.text})),
            lost: lostAttachments(m)};
  }

  // "Rewind to here" on message i. A user turn goes back into the box and leaves the list; an answer stays and the list ends
  // with it. {keep, draft, hidden}: the messages that stay, the draft for the box (null for an answer), how many are hidden.
  function rewind(messages, i) {
    const m = messages[i];
    if (m?.role !== "user" && m?.role !== "assistant") return null;
    if (m.role === "user") return {keep: messages.slice(0, i), draft: draftOf(m), hidden: messages.length - i};
    return {keep: messages.slice(0, i + 1), draft: null, hidden: messages.length - i - 1};
  }
  // An orphaned reply must never resend a question from an earlier exchange.
  function questionIndex(messages, i) {
    if (messages[i]?.role === "user") return i;
    if (messages[i]?.role !== "assistant") return -1;
    for (let j = i - 1; j >= 0; j--) {
      if (messages[j].role === "user") return j;
      if (messages[j].role === "assistant") break;
    }
    return -1;
  }
  function regenerate(messages, i) {
    const u = questionIndex(messages, i);
    if (u < 0) return null;
    // Preserve unattributed records in the exchange when replacing its answer.
    const keep = messages.slice(0, i === u ? i + 1 : i);
    for (let j = i + 1; j < messages.length; j++) {
      if (messages[j].role === "user" || messages[j].role === "assistant") break;
      keep.push(messages[j]);
    }
    return {keep, question: messages[u], hidden: messages.length - keep.length};
  }
  // Edit the answer at i: its text replaced, its thinking, tool calls, error and stats dropped, everything after it hidden
  function editAnswer(messages, i, text, meta = "Edited") {
    const m = messages[i];
    if (!m || m.role !== "assistant") return null;
    return {keep: [...messages.slice(0, i), {role: "assistant", text, time: m.time, meta}], hidden: messages.length - i - 1};
  }
  // A branch: a new chat that starts with a copy of the first `end` messages. The original is not touched. The title says
  // where it came from and stays: the first question does not rename it (the first-message case of #3823).
  function branch(chat, messages, end, title, now = Date.now(), rnd = Math.random()) {
    const copy = JSON.parse(JSON.stringify(messages.slice(0, end)));
    return {...newChat(now, rnd), title, parent: {id: chat.id, title: chatTitle(chat)}, messages: copy};
  }

  const api = {TITLE_MAX, newChat, hasConversation, chatTitle, cleanMessages, cleanChat, groupKey, searchTerms, searchChats, matchRanges, lostAttachments, draftOf, rewind,
               questionIndex, regenerate, editAnswer, branch};
  root.StrataHistory = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
