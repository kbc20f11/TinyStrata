"use strict";

(() => {
  // Keep these few strings on the startup page so it can report a dropped connection.
  const labels = {
    ja: {
      starting: "TinyStrataを起動しています…", loading: "{model}を読み込んでいます…",
      loadingModel: "モデルを読み込んでいます…", failed: "TinyStrataを起動できませんでした", retry: "再試行",
      disconnected: "TinyStrataに接続できません", reopen: "デスクトップのショートカットからTinyStrataを起動してください。",
      delayed: "通常より時間がかかっています。", checkAgain: "もう一度確認する",
      steps: {ui: "画面を準備できませんでした。", configuration: "起動設定を準備できませんでした。",
        api: "ローカルAPIを起動できませんでした。", settings: "設定を保存できませんでした。"},
      log: "詳しくは launch.log を確認してください。",
    },
    en: {
      starting: "Starting TinyStrata…", loading: "Loading {model}…", loadingModel: "Loading the model…",
      failed: "TinyStrata couldn’t start", retry: "Retry", disconnected: "Can’t connect to TinyStrata",
      reopen: "Open TinyStrata from its desktop shortcut.", delayed: "This is taking longer than usual.", checkAgain: "Check again",
      steps: {ui: "The interface could not be prepared.", configuration: "The startup configuration could not be prepared.",
        api: "The local API could not start.", settings: "Settings could not be saved."},
      log: "See launch.log for details.",
    },
    "zh-CN": {
      starting: "正在启动 TinyStrata…", loading: "正在加载 {model}…", loadingModel: "正在加载模型…",
      failed: "无法启动 TinyStrata", retry: "重试", disconnected: "无法连接到 TinyStrata",
      reopen: "请通过桌面快捷方式启动 TinyStrata。", delayed: "启动时间比平时长。", checkAgain: "再次检查",
      steps: {ui: "无法准备界面。", configuration: "无法准备启动配置。", api: "无法启动本地 API。", settings: "无法保存设置。"},
      log: "详情请查看 launch.log。",
    },
    de: {
      starting: "TinyStrata wird gestartet…", loading: "{model} wird geladen…", loadingModel: "Das Modell wird geladen…",
      failed: "TinyStrata konnte nicht gestartet werden", retry: "Erneut versuchen", disconnected: "Keine Verbindung zu TinyStrata",
      reopen: "Öffnen Sie TinyStrata über die Desktop-Verknüpfung.", delayed: "Der Start dauert länger als üblich.",
      checkAgain: "Erneut prüfen",
      steps: {ui: "Die Oberfläche konnte nicht vorbereitet werden.", configuration: "Die Startkonfiguration konnte nicht vorbereitet werden.",
        api: "Die lokale API konnte nicht gestartet werden.", settings: "Die Einstellungen konnten nicht gespeichert werden."},
      log: "Weitere Informationen stehen in launch.log.",
    },
    fr: {
      starting: "Démarrage de TinyStrata…", loading: "Chargement de {model}…", loadingModel: "Chargement du modèle…",
      failed: "TinyStrata n’a pas pu démarrer", retry: "Réessayer", disconnected: "Impossible de se connecter à TinyStrata",
      reopen: "Ouvrez TinyStrata depuis son raccourci sur le bureau.", delayed: "Le démarrage prend plus de temps que d’habitude.",
      checkAgain: "Vérifier à nouveau",
      steps: {ui: "Impossible de préparer l’interface.", configuration: "Impossible de préparer la configuration de démarrage.",
        api: "Impossible de démarrer l’API locale.", settings: "Impossible d’enregistrer les paramètres."},
      log: "Consultez launch.log pour en savoir plus.",
    },
    es: {
      starting: "Iniciando TinyStrata…", loading: "Cargando {model}…", loadingModel: "Cargando el modelo…",
      failed: "No se pudo iniciar TinyStrata", retry: "Reintentar", disconnected: "No se puede conectar con TinyStrata",
      reopen: "Abre TinyStrata desde su acceso directo en el escritorio.", delayed: "El inicio está tardando más de lo habitual.",
      checkAgain: "Volver a comprobar",
      steps: {ui: "No se pudo preparar la interfaz.", configuration: "No se pudo preparar la configuración de inicio.",
        api: "No se pudo iniciar la API local.", settings: "No se pudieron guardar los ajustes."},
      log: "Consulta launch.log para obtener más información.",
    },
    "pt-BR": {
      starting: "Iniciando o TinyStrata…", loading: "Carregando {model}…", loadingModel: "Carregando o modelo…",
      failed: "Não foi possível iniciar o TinyStrata", retry: "Tentar novamente", disconnected: "Não foi possível conectar ao TinyStrata",
      reopen: "Abra o TinyStrata pelo atalho na área de trabalho.", delayed: "A inicialização está demorando mais do que o normal.",
      checkAgain: "Verificar novamente",
      steps: {ui: "Não foi possível preparar a interface.", configuration: "Não foi possível preparar a configuração de inicialização.",
        api: "Não foi possível iniciar a API local.", settings: "Não foi possível salvar as configurações."},
      log: "Consulte launch.log para mais detalhes.",
    },
  };
  const status = document.getElementById("startup-status");
  const detail = document.getElementById("startup-detail");
  const indicator = document.getElementById("startup-indicator");
  const retry = document.getElementById("startup-retry");

  let savedLanguage;
  try { savedLanguage = JSON.parse(localStorage.getItem("strata.lang")); } catch (_) {}
  const requestedLanguage = new URLSearchParams(location.search).get("lang") || savedLanguage || "ja";
  const normalized = StrataI18n.normalizeLanguage(requestedLanguage);
  const language = Object.hasOwn(labels, normalized) ? normalized : "en";
  document.documentElement.lang = language;
  const copy = labels[language];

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
