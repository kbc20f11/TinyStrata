// Display metadata only. Installation, download sizes and capabilities come
// from the model-management API, never from this presentation catalogue.
"use strict";
(function (root) {
  const definitions = [
    ["qwen3.6-35b-a3b", "Qwen3.6 35B-A3B", "Qwen", "qwen",
      "Most versatile, TinyStrata's default model", "一番汎用性が高い、TinyStrataのデフォルトモデル"],
    ["gemma-4-26b-a4b-it", "Gemma 4 26B-A4B", "Google", "gemma",
      "Warm conversation and natural language", "温かみのある会話、自然な語の出力"],
    ["lfm2.5-24b-a2b", "LFM2.5 24B-A2B", "Liquid AI", "lfm",
      "Lightest and fastest, no image support", "最も軽量で高速に動作する、画像は非対応"],
    ["clover-35b-a3b-preview", "Clover 35B-A3B Preview", "DiffuSpace", "clover",
      "Balanced conversation and reasoning", "会話能力と知能のバランスがよい"],
    ["tiel-coder-35b-a3b", "Tiel Coder 35B-A3B", "peculiar-ragdoll", "tiel",
      "Specialized in programming questions", "プログラミングの質問に特化"],
    ["inkling-2-mini", "Inkling 2 Mini", "Thinking Machines Lab", "inkling",
      "Improved performance through a loop architecture", "ループ構造による性能向上"],
    ["qwen4-35b-a3b", "Qwen4 35B-A3B", "Qwen", "qwen4",
      "For advanced reasoning and reading long texts", "高度な推論や長文の読み取りに", {icon: "qwen", catalogOnly: true}],
  ];
  const iconSources = {qwen: "web/model-logos/qwen.png", gemma: "web/model-logos/gemma.svg",
    lfm: "web/model-logos/liquid.png", clover: "web/model-logos/diffuspace.jpg", tiel: "web/model-icons.svg",
    inkling: "web/model-logos/thinking-machines.png"};
  const MODELS = Object.freeze(definitions.map(([id, name, provider, mark, en, ja, options = {}]) => {
    const icon = options.icon || mark;
    return Object.freeze({
      id, name, provider,
      descriptionKey: `models.description.${mark}`,
      descriptionFallback: en,
      summary: Object.freeze({en, ja}),
      icon,
      iconSrc: iconSources[icon],
      iconHref: iconSources[icon],
      catalogOnly: options.catalogOnly === true,
    });
  }));
  const byId = new Map(MODELS.map((model) => [model.id, model]));
  const get = (id) => byId.get(id) || null;
  function describe(id, language = "en") {
    const model = get(id);
    if (!model) return null;
    return Object.freeze({...model, descriptionFallback: model.summary[String(language).split("-")[0]] || model.summary.en});
  }
  const api = Object.freeze({MODELS, get, describe, list: () => MODELS});
  root.StrataModelLibrary = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(globalThis);
