"use strict";

(() => {
  // Keep these few strings on the startup page so it can report a dropped connection.
  const copy = {
    starting: "TinyStrataを起動しています…", loading: "{model}を読み込んでいます…",
    loadingModel: "モデルを読み込んでいます…", failed: "TinyStrataを起動できませんでした", retry: "再試行",
    disconnected: "TinyStrataに接続できません", reopen: "デスクトップのショートカットからTinyStrataを起動してください。",
    delayed: "通常より時間がかかっています。", checkAgain: "もう一度確認する",
    steps: {ui: "画面を準備できませんでした。", configuration: "起動設定を準備できませんでした。",
      api: "ローカルAPIを起動できませんでした。", settings: "設定を保存できませんでした。"},
    log: "詳しくは launch.log を確認してください。",
  };
  const status = document.getElementById("startup-status");
  const detail = document.getElementById("startup-detail");
  const indicator = document.getElementById("startup-indicator");
  const retry = document.getElementById("startup-retry");

  let connectionLostAt;
  let restartOnRetry = false;

  function show(message, {messageDetail = "", action = "", busy = false} = {}) {
    if (status.textContent !== message) status.textContent = message;
    if (detail.textContent !== messageDetail) detail.textContent = messageDetail;
    detail.hidden = !messageDetail;
    indicator.hidden = !busy;
    retry.hidden = !action;
    retry.textContent = action;
  }

  async function request(path, options) {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 4000);
    try {
      const response = await fetch(path, {...options, signal: controller.signal, cache: "no-store"});
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      if (!options) return await response.json();
    } finally {
      clearTimeout(timeout);
    }
  }

  async function poll() {
    let nextCheck = 500;
    try {
      const result = await request("/local-ui/startup");
      if (!["starting", "loading", "ready", "failed"].includes(result?.phase)) {
        throw new Error("Invalid startup state");
      }
      connectionLostAt = null;
      if (result.phase === "ready") {
        if (location.pathname === "/") location.reload();
        else location.replace(`/${location.search}${location.hash}`);
        return;
      }
      if (result.phase === "failed") {
        restartOnRetry = result.retry === true;
        const error = typeof result.error === "string" ? result.error.trim() : "";
        const step = Object.hasOwn(copy.steps, result.reason) ? copy.steps[result.reason] : "";
        const explanation = [error || step, step ? copy.log : "", restartOnRetry ? "" : copy.reopen];
        show(copy.failed, {messageDetail: explanation.filter(Boolean).join("\n"),
          action: restartOnRetry ? copy.retry : ""});
        return;
      }
      const model = typeof result.model === "string" ? result.model.trim() : "";
      const loadingMessage = model ? copy.loading.replace("{model}", () => model) : copy.loadingModel;
      show(result.phase === "loading" ? loadingMessage : copy.starting,
        {messageDetail: result.delayed ? copy.delayed : "", busy: true});
      if (result.delayed) nextCheck = 1500;
    } catch (_) {
      connectionLostAt ??= performance.now();
      if (performance.now() - connectionLostAt >= 6500) {
        show(copy.disconnected, {messageDetail: copy.reopen, action: copy.checkAgain});
        return;
      }
    }
    setTimeout(poll, nextCheck);
  }

  function beginPolling() {
    connectionLostAt = null;
    show(copy.starting, {busy: true});
    void poll();
  }

  retry.addEventListener("click", async () => {
    if (retry.hidden) return;
    if (restartOnRetry) {
      restartOnRetry = false;
      show(copy.starting, {busy: true});
      try {
        await request("/local-ui/startup/retry", {method: "POST", headers: {"Content-Type": "application/json"}, body: "{}"});
      } catch (_) { /* Read the latest state even if another tab already retried. */ }
    }
    beginPolling();
  });

  beginPolling();
})();
