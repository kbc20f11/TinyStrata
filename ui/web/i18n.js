"use strict";

// Only the Japanese catalogue is shipped. Ignore locale preferences from older versions.
let japaneseMessages = {};
async function loadJapaneseMessages() {
  const response = await fetch("web/locales/ja.json?v=20261222.1", {cache: "no-store"});
  if (!response.ok) throw new Error("HTTP " + response.status);
  const data = await response.json();
  if (typeof data?.["chat.you"] !== "string") throw new Error("表示データが不正です。");
  japaneseMessages = data;
}

// Keep the shared UI helpers' call signature without a second display language.
function tr(key, _fallback, vars) {
  const template = japaneseMessages[key];
  if (typeof template !== "string") return "不明";
  return template.replace(/\{(\w+)\}/g, (token, name) =>
    vars && Object.hasOwn(vars, name) ? String(vars[name]) : token);
}
