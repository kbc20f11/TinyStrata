// Chat resource dialogs own presentation only. The app supplies current-chat
// token counting, compaction and model reloading; no API paths live here.
"use strict";
(function (root) {
  let instance = 0;
  const COPY = {
    kvTitle: "Context usage", kvDescription: "Tokens used by this chat’s history and instructions.",
    contextLimit: "Context limit", contextAuto: "Auto", contextAutomatic: "Auto ({size})", contextCustom: "Custom",
    contextReset: "Reset to auto", contextRecalculate: "The automatic limit is determined when you reload the model.",
    contextHint: "This limit includes input and output for all chats using this model.",
    contextOverflow: "This chat exceeds the selected limit. You may need to compact it before sending.",
    contextSaved: "Context limit updated.",
    chunkSize: "Tokens read at once",
    chunkHint: "Larger batches can speed up long inputs but leave less room for conversation history.",
    chunkForced: "Limited to 1,024 tokens because there is not enough memory for images.",
    chunkEstimate: "Estimated context after reload · {size}",
    chunkOverflow: "The estimated limit of {size} is smaller than this chat. You may need to compact it before sending.",
    chunkSaved: "Input settings updated.",
    used: "Used", available: "Available", unavailable: "Not available", tokens: "{n} tokens", usage: "{used} / {total} tokens ({pct}%)",
    compact: "Compact now", compactNote: "Summarize older exchanges while keeping recent turns. The full original history stays saved; summaries can omit details.",
    compactDisabled: "There are no older exchanges to summarize yet.", compacting: "Summarizing earlier conversation…", compacted: "Compacted: {before} → {after} tokens", summary: "View summary",
    placementTitle: "Expert placement", placementDescription: "Adjust the GPU memory allocated to experts.",
    fixedPolicy: "Fixed execution policy", gpu: "GPU", cpu: "CPU", target: "Expert allocation target",
    expertCapacity: "About {size}", expertCapacityAccessible: "About {size} for experts, {free} remaining",
    expertShare: "Experts: VRAM {gpu}% · RAM {ram}%",
    expertCurrent: "Current placement VRAM {gpu}% ({size}) · RAM {ram}%",
    vramCurrentFree: "Free now {free} · Minimum free {size}",
    placementDisabled: "Expert placement cannot be adjusted right now.", apply: "Apply and reload", applying: "Reloading model…", applied: "Expert placement updated.",
    vramTotal: "{size} total", vramActual: "GPU memory", vramPreview: "Estimated GPU memory after applying",
    vramModel: "Model and workspace", vramCombined: "Model and other usage",
    vramOther: "Other apps", vramVision: "Image encoder", vramKV: "KV cache", vramExpert: "Experts", vramFree: "Free",
    vramGiB: "{n} GiB", vramMiB: "{n} MiB", vramUnknown: "GPU memory details are unavailable.",
    vramMinFree: "{size} minimum free", placementReset: "Reset to default",
    allocationTitle: "Memory for TinyStrata",
    intelMemoryDescription: "Giving TinyStrata more memory can support longer conversations and leaves less memory for other apps.",
    intelMemoryValue: "{n} GB", intelMemoryUpdate: "Update TinyStrata to change this setting.",
    intelMemoryTotal: "/ {n} GB total",
    allocationFixed: "{n} GB fixed",
    allocationMax: "{n} GB max",
    allocationUnavailable: "The available memory couldn't be measured.",
    allocationAtLimit: "TinyStrata is at its memory limit.",
    intelMemoryReadFailed: "Couldn't read the setting. Try reopening this window.",
    intelMemorySaveFailed: "Couldn't save the setting. Try again.",
    intelMemoryApplying: "Applying…", intelMemorySaved: "Saved.", applySetting: "Apply",
    loading: "Loading…", close: "Close", stop: "Stop", stopping: "Stopping…", stopped: "Summarization stopped.", busy: "Wait for the current operation to finish.",
    failed: "The operation could not be completed. Please try again.", modelChanged: "The model changed. Reopen this dialog to continue.",
  };
  const finite = (n) => typeof n === "number" && Number.isFinite(n);
  const GiB = 2 ** 30, MiB = 2 ** 20;
  const percent = (n) => finite(n) ? Math.max(0, Math.min(100, n)) : null;
  const targetPercent = (n) => n == null ? null : finite(n) ? Math.round(Math.max(0, Math.min(100, n)) / 10) * 10 : null;
  function countGeometry(value) {
    const total = value?.total, step = value?.countStep;
    return Number.isSafeInteger(total) && total > 0 && Number.isSafeInteger(step) && step > 0 && step <= total && total % step === 0 ? {total, step} : null;
  }
  const targetCount = (n, geometry) => n == null || !finite(n) || !geometry ? null :
    Math.min(geometry.total, Math.max(0, Math.round(n / geometry.step) * geometry.step));
  function usage(value) {
    if (!finite(value?.used) || !finite(value?.total) || value.used < 0 || value.total <= 0) return null;
    return {used: value.used, total: value.total, available: Math.max(0, value.total - value.used), pct: Math.max(0, Math.min(100, value.used / value.total * 100))};
  }
  function expertMemory(sample) {
    const {used, total, kv: measuredKV, experts: measuredExperts} = sample || {};
    if (!finite(used) || !finite(total) || total <= 0 || used < 0 || used > total) return null;
    const experts = finite(measuredExperts) && measuredExperts >= 0 && measuredExperts <= used ? measuredExperts : null;
    const remaining = used - (experts ?? 0);
    const kv = finite(measuredKV) && measuredKV >= 0 && measuredKV <= remaining ? measuredKV : null;
    const rest = remaining - (kv ?? 0);
    // Process counters are sampled independently. Never let a stale value make the remainder negative.
    const vision = finite(sample.vision) && sample.vision > 0 && sample.vision <= rest ? sample.vision : null;
    // The engine counter already includes its KV and expert allocations.
    // Discard inconsistent snapshots rather than inventing a process split.
    const engine = sample.engineBytes, attributed = used - rest;
    const model = finite(engine) && engine > 0 && engine >= attributed && engine <= used - (vision ?? 0)
      ? engine - attributed : null;
    const combined = model == null ? rest - (vision ?? 0) : null;
    const other = model == null ? null : used - engine - (vision ?? 0);
    return {total, combined, model, kv, vision, experts, free: total - used, other,
      estimated: experts != null && sample.expertsEstimated === true};
  }
  // Keep the adjustable experts and free space together. Other apps are outside
  // the slider range. Without process readings, show a single combined bucket first.
  const segments = {combined: "vramCombined", model: "vramModel", kv: "vramKV", vision: "vramVision",
    experts: "vramExpert", free: "vramFree", other: "vramOther"};
  const track = `<div class="resource-dialog__vram-track" aria-hidden="true">${Object.keys(segments).map(type =>
    `<span data-vram-segment="${type}"></span>`).join("")}</div>`;
  const legend = `<dl class="resource-dialog__vram-legend" data-vram-legend>${Object.keys(segments).map(type =>
    `<div data-vram-row="${type}"><dt data-vram-label="${type}"></dt><dd data-vram-value="${type}"></dd></div>`).join("")}</dl>`;
  function memoryDisplay(options) {
    const text = (key, vars = {}) => {
      const fallback = COPY[key] || key;
      const value = options.tr ? options.tr(`resources.${key}`, fallback, vars) : fallback;
      return String(value).replace(/\{(\w+)\}/g, (all, name) => vars[name] == null ? all : String(vars[name]));
    };
    const number = (n, digits = 0) => options.format ? options.format(n, digits) : new Intl.NumberFormat(undefined, {maximumFractionDigits: digits}).format(n);
    const memoryNumber = (bytes) => {
      const gib = Math.round(bytes / GiB * 10) / 10;
      return number(gib, Number.isInteger(gib) ? 0 : 1);
    };
    const memorySize = (bytes) => bytes >= GiB ? text("vramGiB", {n: memoryNumber(bytes)}) :
      text("vramMiB", {n: number(Math.round(bytes / MiB))});
    function paint(find, memory, combinedLabel) {
      const residual = memory.model == null ? "combined" : "model";
      find('[data-vram-row="combined"]').title = combinedLabel ? "" : text("vramCombinedHint");
      find('[data-vram-row="model"]').title = text("vramModelHint");
      find('[data-vram-row="other"]').title = text("vramOtherHint");
      find('[data-vram-row="vision"]').title = text("vramVisionHint");
      for (const [type, label] of Object.entries(segments)) {
        const bytes = memory[type];
        find(`[data-vram-segment="${type}"]`).style.width = `${100 * (bytes ?? 0) / memory.total}%`;
        find(`[data-vram-row="${type}"]`).hidden = bytes == null;
        find(`[data-vram-label="${type}"]`).textContent = type === "combined" && combinedLabel ? combinedLabel : text(label);
        const approximation = memory.estimated && (type === residual || type === "experts") ? "≈" : "";
        find(`[data-vram-value="${type}"]`).textContent = bytes == null ? "" : approximation + memorySize(bytes);
      }
    }
    return {text, number, memoryNumber, memorySize, paint, track, legend};
  }
  function expertScale(data, geometry, memory) {
    const total = geometry?.total ?? 100, step = geometry?.step ?? 10;
    const actual = geometry ? targetCount(data.gpu, geometry) : targetPercent(data.gpuPct);
    const reserve = Number.isSafeInteger(data.minReserveMiB) && data.minReserveMiB > 0 ? data.minReserveMiB : null;
    const defaultReserve = finite(data.defaultReserveMiB) ? Math.max(data.defaultReserveMiB, reserve ?? 0) : 768;
    // Use the measured slice's average when available, so the range starts at
    // zero bytes and crosses the measured allocation at the current position.
    // Native Expert sizes vary and a reload may fit fewer than this estimate.
    const bytesPerUnit = memory?.experts > 0 && actual > 0 ? memory.experts / actual :
      finite(data.totalExpertBytes) && data.totalExpertBytes > 0 ? data.totalExpertBytes / total : null;
    const anchored = memory?.experts != null && actual != null && bytesPerUnit != null;
    const fit = (headroom) => {
      const available = (memory.experts + memory.free - headroom * MiB) / bytesPerUnit;
      return Math.max(0, Math.min(total, Math.floor(available / step) * step));
    };
    const max = anchored && reserve != null ? fit(reserve) : total;
    const recommended = anchored && reserve != null ? fit(defaultReserve) : Math.min(max, actual ?? 0);
    return {max, step, actual, reserve, recommended, bytesPerUnit: anchored ? bytesPerUnit : null};
  }
  function intelAllocation(sample) {
    const {host_available_bytes: host, gpu_limit_bytes: limit} = sample || {};
    if (!finite(host) || host <= 0 || !finite(limit) || limit < -1) return null;
    const gpu = limit === -1 ? Infinity : limit, total = Math.min(host, gpu);
    if (total <= 0) return null;
    const points = [5, 4, 3, 2, 1].map(gib => ({gib, bytes: Math.min(Math.max(0, host - gib * GiB), gpu)}));
    const steps = points.filter((point, i) => i === 0 || point.bytes > points[i - 1].bytes);
    return {total, points, steps};
  }
  function create(options) {
    if (!options || typeof options.getSnapshot !== "function") throw new TypeError("Resource dialogs need getSnapshot");
    const doc = options.document || root.document;
    if (!doc?.body) throw new Error("Resource dialogs need a document body");
    const id = `resource-dialog-${++instance}`;
    const dialog = doc.createElement("dialog");
    dialog.className = "resource-dialog";
    dialog.setAttribute("aria-labelledby", `${id}-title`);
    dialog.setAttribute("aria-describedby", `${id}-description`);
    dialog.innerHTML = `<header class="resource-dialog__header"><div><p class="resource-dialog__model"></p><h2 id="${id}-title"></h2></div><button type="button" class="st-btn st-btn--icon resource-dialog__dismiss" data-dismiss><svg viewBox="0 0 24 24" aria-hidden="true"><path d="m6 6 12 12M18 6 6 18"/></svg></button></header>
      <div class="resource-dialog__body"><p class="resource-dialog__description" id="${id}-description"></p>
        <section data-kv><div class="resource-dialog__usage"><div class="resource-dialog__donut" role="img"><svg viewBox="0 0 160 160" aria-hidden="true"><circle class="resource-dialog__ring-track" cx="80" cy="80" r="62" pathLength="100"/><circle class="resource-dialog__ring-fill" cx="80" cy="80" r="62" pathLength="100"/></svg><div class="resource-dialog__donut-value"><strong data-percent>–</strong><span data-count>–</span></div></div><dl class="resource-dialog__legend"><div><dt data-used-label></dt><dd data-used>–</dd></div><div><dt data-available-label></dt><dd data-remaining>–</dd></div></dl></div><p class="resource-dialog__note" data-compact-note></p><details class="resource-dialog__summary" hidden><summary></summary><div></div></details></section>
        <section class="resource-dialog__range resource-dialog__context" data-context-controls hidden>
          <div><label for="${id}-context" data-context-label></label>
            <output for="${id}-context" data-context-value></output>
            <button type="button" class="st-btn st-btn--secondary" data-reset-context></button>
          </div>
          <input id="${id}-context" type="range" min="0" step="1" data-context-range aria-describedby="${id}-context-note">
          <div class="resource-dialog__context-ticks" data-context-ticks></div>
          <p class="resource-dialog__note" id="${id}-context-note"></p>
          <p class="resource-dialog__note" data-context-warning role="status" hidden></p>
        </section>
        <section class="resource-dialog__range resource-dialog__context" data-chunk-controls hidden>
          <div><label for="${id}-chunk" data-chunk-label></label>
            <output for="${id}-chunk" data-chunk-value></output>
          </div>
          <input id="${id}-chunk" type="range" min="0" max="3" step="1" data-chunk-range aria-describedby="${id}-chunk-note">
          <div class="resource-dialog__context-ticks" data-chunk-ticks></div>
          <p class="resource-dialog__note" id="${id}-chunk-note"></p>
          <p class="resource-dialog__note" data-chunk-estimate role="status" hidden></p>
        </section>
        <section data-placement hidden>
          <div class="resource-dialog__fixed-placement" data-fixed-placement hidden>
            <h3 data-fixed-label></h3><p><span data-gpu-label></span> <strong data-gpu-actual></strong><span data-cpu-label></span> <strong data-cpu-actual></strong></p>
          </div>
          <div class="resource-dialog__range resource-dialog__expert-range" data-expert-controls>
            <div><label for="${id}-range" data-target-label></label><output for="${id}-range" data-expert-target>–</output></div>
            <div class="resource-dialog__vram-caption" data-vram-caption><span data-vram-heading></span><span data-vram-total></span></div>
            <div class="resource-dialog__expert-scale" data-expert-scale>
              ${track}
              <input id="${id}-range" data-expert-range type="range" min="0" max="100" step="10" value="0">
            </div>
            ${legend}
            <p class="resource-dialog__expert-share" data-expert-share></p>
            <p class="resource-dialog__note" data-vram-note></p>
          </div>
        </section>
        <section data-intel-memory hidden><div class="resource-dialog__range">
          <div class="resource-dialog__memory-capacity"><output class="resource-dialog__memory-value" for="${id}-intel-memory" data-intel-memory-value>–</output><span data-intel-memory-total hidden></span></div>
          <div class="resource-dialog__allocation-scale" data-allocation-scale hidden>
            <div class="resource-dialog__allocation-track" aria-hidden="true"><span></span><span></span><span></span></div>
            <input id="${id}-intel-memory" data-intel-memory-range type="range" step="any" aria-labelledby="${id}-title">
          </div>
          <div class="resource-dialog__range-ticks" data-allocation-limits aria-hidden="true" hidden><span data-allocation-min></span><span data-allocation-max></span></div>
        </div></section>
        <p class="resource-dialog__status" role="status" aria-live="polite"></p><p class="resource-dialog__reason" hidden></p>
      </div><footer class="resource-dialog__actions">
        <button type="button" class="st-btn st-btn--secondary resource-dialog__reset" data-reset-placement hidden></button>
        <button type="button" class="st-btn st-btn--secondary" data-close></button>
        <button type="button" class="st-btn st-btn--primary" data-action></button>
        <button type="button" class="st-btn st-btn--primary" data-apply-context hidden></button>
      </footer>`;
    doc.body.appendChild(dialog);
    const find = (selector) => dialog.querySelector(selector);
    const range = find("[data-expert-range]"), expertScaleElement = find("[data-expert-scale]");
    const resetPlacement = find("[data-reset-placement]");
    const contextRange = find("[data-context-range]"), applyContext = find("[data-apply-context]");
    const resetContext = find("[data-reset-context]");
    const contextPresets = [64, 128, 192, 256].map(k => k * 1024);
    // One extra stop for a non-preset size chosen by the engine or an API client.
    const contextTicks = Array.from({length: contextPresets.length + 1}, (_, index) => {
      const tick = doc.createElement("button");
      tick.type = "button";
      tick.addEventListener("click", () => selectLimit(limits[index]));
      return find("[data-context-ticks]").appendChild(tick);
    });
    const chunkRange = find("[data-chunk-range]"), chunkPresets = ["auto", 1024, 2048, 4096];
    const chunkTicks = chunkPresets.map(size => {
      const button = doc.createElement("button");
      button.type = "button";
      button.addEventListener("click", () => selectChunk(size));
      return find("[data-chunk-ticks]").appendChild(button);
    });
    let chunkDraft = null;
    let limits = [], changingContext = false;
    const intelRange = find("[data-intel-memory-range]"), allocationScale = find("[data-allocation-scale]");
    let kind = "kv", opener = null, epoch = 0, snapshot = {}, cached = null, model = "", pending = false, reading = false, stopping = false;
    let control = null, readControl = null, draft = null, dirty = false, status = null, failureText = "", lastSummary = "", progressText = "", countMode = null, allocation = null, placementScale = null, placementInitial = null;
    let placementSaved = false;
    const {text, number, memoryNumber, memorySize, paint} = memoryDisplay(options);
    const tokens = (n) => text("tokens", {n: number(n)});
    const shortLimit = n => n % 1024 === 0 ? `${n / 1024}K` : tokens(n);
    function selectLimit(value) {
      if (kind !== "kv" || contextRange.disabled || value == null) return;
      draft = value; dirty = true;
      failureText = ""; status = null; render();
    }
    contextRange.addEventListener("input", () => selectLimit(limits[+contextRange.value]));
    resetContext.addEventListener("click", () => selectLimit("auto"));
    function selectChunk(size) {
      if (kind !== "kv" || chunkRange.disabled || !chunkPresets.includes(size)) return;
      chunkDraft = size;
      failureText = ""; status = null; render();
    }
    chunkRange.addEventListener("input", () => selectChunk(chunkPresets[+chunkRange.value]));
    function renderChunk(chunk, requested, sample, disabled) {
      if (chunk.forced || chunkDraft === chunk.requested) chunkDraft = null;
      // Keep the Auto stop distinct from pinning the size chosen on this load.
      const selected = chunk.forced ? 1024 : chunkDraft ?? chunk.requested;
      const label = selected !== "auto" ? number(selected) : chunk.requested === "auto" && chunk.actual
        ? text("contextAutomatic", {size: number(chunk.actual)}) : text("contextAuto");
      find("[data-chunk-label]").textContent = text("chunkSize");
      find("[data-chunk-value]").textContent = label;
      chunkRange.disabled = disabled || !!chunk.forced || !chunk.actual;
      chunkRange.value = String(chunkPresets.indexOf(selected));
      chunkRange.setAttribute("aria-valuetext", label);
      chunkTicks.forEach((tick, i) => {
        const size = chunkPresets[i];
        tick.textContent = size === "auto" ? text("contextAuto") : number(size);
        tick.setAttribute("aria-label", size === "auto" ? text("contextAuto") : tokens(size));
        tick.setAttribute("aria-pressed", String(selected === size));
        tick.disabled = chunkRange.disabled;
      });
      find(`#${id}-chunk-note`).textContent = text(chunk.forced ? "chunkForced" : "chunkHint");
      const preview = find("[data-chunk-estimate]");
      // A saved limit from the CLI or API still constrains the preview.
      const capacity = chunk.estimated_contexts?.[selected];
      const known = Number.isSafeInteger(capacity) && capacity > 0;
      const conflict = known && requested !== "auto" && requested > capacity;
      const limit = requested === "auto" ? capacity : Math.min(requested, capacity);
      const overflow = known && sample?.used >= limit;
      preview.hidden = !known || chunkDraft == null;
      preview.dataset.state = conflict || overflow ? "error" : "estimate";
      preview.textContent = preview.hidden ? "" : conflict
        ? text("chunkEstimate", {size: shortLimit(capacity)}) + " < " + text("contextLimit") + " " + shortLimit(requested)
        : text(overflow ? "chunkOverflow" : "chunkEstimate", {size: shortLimit(limit)});
    }
    function renderLimit(setting, sample, busy) {
      const valid = setting?.model === model && Number.isSafeInteger(setting.model_limit) &&
        (setting.requested === "auto" || Number.isSafeInteger(setting.requested)) && typeof options.onContext === "function";
      // Intel exposes only the batch size. An older worker can still show usage and compact the chat.
      const chunkOnly = snapshot.kv?.chunkOnly ?? (setting?.chunk != null);
      const showLimit = valid && !chunkOnly;
      const showChunk = valid && chunkOnly && setting.chunk?.supported === true && chunkPresets.includes(setting.chunk.requested);
      const disabled = !valid || busy || pending || reading || !setting.allocated_tokens || setting.pending != null;
      find("[data-context-controls]").hidden = !showLimit;
      find("[data-chunk-controls]").hidden = !showChunk;
      contextRange.disabled = !showLimit || disabled;
      applyContext.hidden = !showLimit && !showChunk;
      applyContext.textContent = text("apply");
      if (!showChunk) { chunkDraft = null; chunkRange.disabled = true; }
      if (!showLimit) {
        if (kind === "kv") dirty = false;
        if (showChunk) renderChunk(setting.chunk, setting.requested, sample, disabled);
        applyContext.disabled = !showChunk || chunkRange.disabled || chunkDraft == null;
        return;
      }
      const {requested, model_limit: max, allocated_tokens: actual} = setting;
      limits = contextPresets.filter(size => size <= max);
      const current = requested === "auto" ? actual : requested;
      if (current && !limits.includes(current)) {
        limits.push(current);
        limits.sort((a, b) => a - b);
      }
      // Returning to the current size also restores the saved policy (including auto).
      if (!dirty || draft === current || (draft !== "auto" && !limits.includes(draft))) draft = requested;
      dirty = draft !== requested;
      // The dial shows the loaded capacity. A chunk preview is an estimate only.
      const selected = draft === "auto" ? actual : draft;
      const label = draft !== "auto" ? tokens(draft) : requested === "auto" && actual
        ? text("contextAutomatic", {size: shortLimit(actual)}) : text("contextAuto");
      find("[data-context-label]").textContent = text("contextLimit");
      find("[data-context-value]").textContent = label;
      contextRange.max = String(limits.length - 1);
      contextRange.hidden = !selected;
      contextRange.value = String(limits.indexOf(selected));
      contextRange.setAttribute("aria-valuetext", label);
      resetContext.textContent = text("contextReset");
      resetContext.disabled = contextRange.disabled || draft === "auto";
      contextTicks.forEach((tick, index) => {
        const size = limits[index];
        tick.hidden = !selected || size == null;
        if (tick.hidden) return;
        tick.disabled = contextRange.disabled;
        tick.textContent = size % 1024 === 0 ? shortLimit(size) : text("contextCustom");
        tick.setAttribute("aria-label", tokens(size));
        tick.setAttribute("aria-pressed", String(size === selected));
      });
      find(`#${id}-context-note`).textContent = text(draft === "auto" && dirty ? "contextRecalculate" : "contextHint");
      const warning = find("[data-context-warning]");
      warning.hidden = !sample || !selected || (draft === "auto" && dirty) || sample.used < selected;
      warning.textContent = warning.hidden ? "" : text("contextOverflow");
      applyContext.disabled = contextRange.disabled || !dirty;
    }
    const get = () => {
      const value = options.getSnapshot();
      return value && typeof value === "object" ? value : {};
    };
    const reloading = () => pending && (kind !== "kv" || changingContext);
    function statusText() {
      if (failureText) return failureText;
      if (stopping) return text("stopping");
      if (pending && kind === "intel-memory") return text("intelMemoryApplying");
      if (pending) return progressText || text(reloading() ? "applying" : "compacting");
      if (reading || kind === "kv" && snapshot.kv?.counting) return text("loading");
      return status ? text(status.key, status.values) : "";
    }
    function render() {
      snapshot = get();
      const changed = dialog.open && String(snapshot.model || "") !== model;
      const kv = kind === "kv", intelMemory = kind === "intel-memory";
      const fixed = kind === "placement" && snapshot.placement?.fixed === true;
      // Live topology owns the policy. A settings read cached before a switch
      // must not expose controls or discrete resident counts on shared memory.
      const data = fixed ? {...snapshot.placement, adjustable: false} :
        {...(kv ? snapshot.kv : intelMemory ? snapshot.intelMemory : snapshot.placement), ...(cached || {})};
      const busy = !!snapshot.busy || changed;
      dialog.dataset.kind = kind;
      find(".resource-dialog__model").hidden = intelMemory;
      find(".resource-dialog__model").textContent = intelMemory ? "" : model;
      find(`#${id}-title`).textContent = text(kv ? "kvTitle" : intelMemory ? "allocationTitle" : "placementTitle");
      countMode = kind === "placement" && !fixed ? countGeometry(data) : null;
      find(`#${id}-description`).textContent = fixed ? data.reason || text("fixedPolicy") :
        text(kv ? "kvDescription" : intelMemory ? "intelMemoryDescription" : "placementDescription");
      find("[data-kv]").hidden = !kv;
      find("[data-placement]").hidden = kind !== "placement";
      find("[data-intel-memory]").hidden = !intelMemory;
      find("[data-dismiss]").setAttribute("aria-label", text("close"));
      find("[data-dismiss]").hidden = intelMemory;
      find("[data-dismiss]").disabled = reloading();
      find("[data-close]").textContent = text(pending && !reloading() ? "stop" : "close");
      find("[data-close]").disabled = stopping || reloading();
      find("[data-action]").textContent = text(pending && !intelMemory && !changingContext ? kv ? "compacting" : "applying" :
        kv ? "compact" : intelMemory && data.loaded === false ? "applySetting" : "apply");
      find("[data-action]").hidden = fixed;
      find("[data-action]").className = kv ? "st-btn st-btn--secondary" : "st-btn st-btn--primary";
      resetPlacement.hidden = true;
      placementSaved = false;
      let reason = changed ? text("modelChanged") : busy && !pending ? text("busy") : fixed || intelMemory ? "" : data.reason || "";
      const sample = kv ? usage(data) : null;
      renderLimit(kv ? data.limitSetting : null, sample, busy);
      if (kv) {
        const donut = find(".resource-dialog__donut"), ring = find(".resource-dialog__ring-fill");
        const estimate = data.estimated ? "≈" : "";
        const used = sample && (estimate + number(sample.used)), pct = sample && (estimate + number(sample.pct, 1));
        donut.dataset.available = String(!!sample);
        const missing = text(changingContext || data.counting ? "loading" : "unavailable");
        donut.setAttribute("aria-label", sample ? text("usage", {used, total: number(sample.total), pct}) : missing);
        ring.setAttribute("stroke-dasharray", `${sample?.pct || 0} 100`);
        ring.style.visibility = sample && sample.pct > 0 ? "" : "hidden";
        find("[data-percent]").textContent = sample ? pct + "%" : "–";
        find("[data-count]").textContent = sample ? `${used} / ${number(sample.total)}` : missing;
        find("[data-used-label]").textContent = text("used"); find("[data-available-label]").textContent = text("available");
        find("[data-used]").textContent = sample ? estimate + tokens(sample.used) : "–";
        find("[data-remaining]").textContent = sample ? estimate + tokens(sample.available) : "–";
        find("[data-compact-note]").textContent = text(data.canCompact ? "compactNote" : "compactDisabled");
        find("[data-compact-note]").hidden = !sample && (changingContext || !!data.counting);
        find("[data-action]").disabled = pending || reading || data.counting || busy || data.canCompact !== true || typeof options.onCompact !== "function";
        const summary = find(".resource-dialog__summary"); summary.hidden = !lastSummary;
        summary.querySelector("summary").textContent = text("summary"); summary.querySelector("div").textContent = lastSummary;
      } else if (intelMemory) {
        allocation = data.supported === true ? intelAllocation(data.allocation) : null;
        const saved = allocation?.points.find(point => point.gib === data.gib);
        if (!dirty && !pending) draft = saved?.gib ?? null;
        const selected = allocation?.points.find(point => point.gib === draft);
        const low = allocation?.steps[0].bytes, high = allocation?.steps.at(-1).bytes;
        allocationScale.hidden = !selected;
        allocationScale.dataset.adjustable = String(low !== high);
        find("[data-allocation-limits]").hidden = !selected || low === high;
        const total = find("[data-intel-memory-total]");
        total.hidden = !selected;
        const value = selected ? text("intelMemoryValue", {n: memoryNumber(selected.bytes)}) : "";
        find("[data-intel-memory-value]").textContent = value || "–";
        total.textContent = selected ? text("intelMemoryTotal", {n: memoryNumber(allocation.total)}) : "";
        intelRange.disabled = !selected || pending || reading || busy || low === high;
        if (selected) {
          intelRange.min = String(low); intelRange.max = String(high); intelRange.value = String(selected.bytes);
          intelRange.setAttribute("aria-valuetext", value);
          allocationScale.style.setProperty("--allocation-low", `${100 * low / allocation.total}%`);
          allocationScale.style.setProperty("--allocation-high", `${100 * high / allocation.total}%`);
          allocationScale.style.setProperty("--allocation-selected", `${100 * selected.bytes / allocation.total}%`);
          find("[data-allocation-min]").textContent = text("allocationFixed", {n: memoryNumber(low)});
          find("[data-allocation-max]").textContent = text("allocationMax", {n: memoryNumber(high)});
        } else intelRange.removeAttribute("aria-valuetext");
        find("[data-action]").disabled = intelRange.disabled || !dirty || selected?.bytes === saved?.bytes || typeof options.onIntelMemory !== "function";
        if (!reason && !reading && !failureText && !pending) {
          if (data.error) reason = text("intelMemoryReadFailed");
          else if (data.supported !== true) reason = text("intelMemoryUpdate");
          else if (!selected) reason = text("allocationUnavailable");
          else if (low === high) reason = text("allocationAtLimit");
        }
      } else {
        find("[data-fixed-placement]").hidden = !fixed;
        find("[data-expert-controls]").hidden = fixed;
        if (fixed) {
          find("[data-fixed-label]").textContent = text("fixedPolicy");
          for (const name of ["gpu", "cpu"]) {
            find(`[data-${name}-label]`).textContent = text(name);
            find(`[data-${name}-actual]`).textContent = `${number(percent(data[`${name}Pct`]), 1)}%`;
          }
        }
        const memory = fixed ? null : expertMemory(data.vram);
        placementScale = expertScale(data, countMode, memory);
        const saved = countMode ? targetCount(data.requestedGpuExperts, countMode) : targetPercent(data.requestedGpuPercent);
        placementInitial = Math.min(placementScale.max, saved ?? placementScale.recommended);
        if (!pending && !dirty) draft = placementInitial;
        if (draft != null && draft > placementScale.max) draft = placementScale.max;
        const canApply = !fixed && !pending && !reading && !busy && data.adjustable === true &&
          typeof options.onPlacement === "function";
        range.disabled = !canApply || placementScale.max <= 0;
        range.max = String(placementScale.max);
        range.step = String(placementScale.step);
        range.dataset.unit = countMode ? "experts" : "percent";
        range.value = String(draft ?? placementInitial);
        const target = draft ?? placementInitial;
        const estimated = memory && placementScale.bytesPerUnit != null ? Math.max(0,
          Math.min(memory.experts + memory.free, target * placementScale.bytesPerUnit)) : null;
        const targetText = estimated == null ? "–" : text("expertCapacity", {size: memorySize(estimated)});
        if (estimated == null) {
          range.setAttribute("aria-valuetext", text("vramUnknown"));
        } else {
          const remaining = memory.experts + memory.free - estimated;
          range.setAttribute("aria-valuetext", text("expertCapacityAccessible", {size: memorySize(estimated), free: memorySize(remaining)}));
        }
        find("[data-target-label]").textContent = text("target");
        find("[data-expert-target]").textContent = targetText;
        const share = find("[data-expert-share]"), gpu = percent(data.gpuPct), ram = percent(data.cpuPct);
        share.hidden = gpu == null || ram == null;
        const currentSize = memory?.experts == null ? null : (memory.estimated ? "≈" : "") + memorySize(memory.experts);
        share.textContent = share.hidden ? "" : text(currentSize == null ? "expertShare" : "expertCurrent",
          {gpu: number(gpu, 1), ram: number(ram, 1), size: currentSize});
        find("[data-vram-caption]").hidden = !memory;
        find("[data-vram-legend]").hidden = !memory;
        expertScaleElement.dataset.measured = String(!!(memory && placementScale.bytesPerUnit && placementScale.max > 0));
        if (memory) {
          // Even the default or a saved target can exceed actual residency.
          // Keep the bar on the slider's scale before edits and after reloads.
          const experts = estimated ?? memory.experts;
          const free = memory.free + (memory.experts ?? 0) - (experts ?? 0);
          find("[data-vram-heading]").textContent = text(estimated != null ? "vramPreview" : "vramActual");
          find("[data-vram-total]").textContent = text("vramTotal", {size: memorySize(memory.total)});
          paint(find, {...memory, experts, free});
          if (placementScale.bytesPerUnit) {
            const available = (memory.experts ?? 0) + memory.free;
            const left = memory.total - available - (memory.other ?? 0);
            const width = Math.min(available, placementScale.max * placementScale.bytesPerUnit);
            expertScaleElement.style.setProperty("--expert-low", `${100 * left / memory.total}%`);
            expertScaleElement.style.setProperty("--expert-width", `${100 * width / memory.total}%`);
          }
        }
        const note = memory && placementScale.reserve != null ? text(estimated != null ? "vramCurrentFree" : "vramMinFree",
          {free: memorySize(memory.free), size: memorySize(placementScale.reserve * MiB)}) :
          !memory && !fixed ? text("vramUnknown") : "";
        find("[data-vram-note]").textContent = note;
        find("[data-vram-note]").hidden = !note;
        placementSaved = saved != null || data.legacyBudget === true || finite(data.legacyBudgetGiB) ||
          finite(data.legacyExpertSlots) || finite(data.placementReserveMiB);
        resetPlacement.hidden = fixed;
        resetPlacement.disabled = !canApply || (!placementSaved && !dirty);
        resetPlacement.textContent = text("placementReset");
        find("[data-action]").disabled = !canApply || !dirty || draft == null || draft === placementInitial;
        if (!reason && !reading && !fixed && data.adjustable !== true) reason = text("placementDisabled");
      }
      const working = pending || reading || kv && !!data.counting;
      const feedback = find(".resource-dialog__status"); feedback.textContent = statusText(); feedback.dataset.state = failureText ? "error" : working ? "working" : status?.key === "stopped" ? "neutral" : status ? "success" : "neutral";
      find(".resource-dialog__reason").textContent = reason; find(".resource-dialog__reason").hidden = !reason;
      dialog.setAttribute("aria-busy", String(working));
    }
    async function read() {
      const reader = kind === "kv" ? options.readKV : kind === "intel-memory" ? options.readIntelMemory : options.readPlacement;
      if (typeof reader !== "function") {render(); return;}
      const current = ++epoch, selected = kind, selectedModel = model;
      readControl?.abort(); readControl = new AbortController(); reading = true; render();
      try {
        const value = await reader({signal: readControl.signal, model: selectedModel});
        if (current !== epoch || !dialog.open || selected !== kind) return;
        if (String(get().model || "") !== selectedModel) throw new Error(text("modelChanged"));
        cached = value && typeof value === "object" ? value : null;
      } catch (error) {
        if (current === epoch && error.name !== "AbortError") {
          if (selected === "intel-memory") cached = {supported: false};
          failureText = selected === "intel-memory" ? text(error.status === 404 ? "intelMemoryUpdate" : "intelMemoryReadFailed") :
            error.message || text("failed");
        }
      }
      finally { if (current === epoch) {reading = false; render();} }
    }
    function close() {
      if (!dialog.open || reloading()) return false;
      ++epoch; readControl?.abort(); if (pending) control?.abort();
      dialog.close(); return true;
    }
    function open(next, trigger) {
      if (reloading()) return false;
      if (dialog.open) close();
      kind = next; opener = trigger || doc.activeElement; snapshot = get(); model = String(snapshot.model || "");
      cached = null; pending = false; reading = false; stopping = false; dirty = false; status = null; failureText = ""; lastSummary = ""; progressText = "";
      chunkDraft = null;
      draft = kind === "intel-memory" ? snapshot.intelMemory?.gib ?? null : targetPercent(snapshot.placement?.requestedGpuPercent);
      render(); dialog.showModal(); render(); find(kind === "intel-memory" ? "[data-close]" : "[data-dismiss]").focus(); read(); return true;
    }
    async function act(action = kind) {
      const reset = action === "reset";
      const button = reset ? resetPlacement : action === "context" ? applyContext : find("[data-action]");
      if (button.disabled || button.hidden || pending) return;
      const resetHadFocus = reset && doc.activeElement === resetPlacement;
      if (reset && !placementSaved) {
        dirty = false; status = null; failureText = "";
        render();
        if (resetHadFocus) range.focus();
        return;
      }
      const selected = reset ? kind : action, selectedModel = model, current = ++epoch;
      const contextChange = chunkDraft != null ? {chunk: chunkDraft} : {maxContext: draft};
      changingContext = selected === "context";
      control = new AbortController(); const signal = control.signal;
      pending = true; stopping = false; failureText = ""; status = null; progressText = ""; render();
      try {
        const callback = {kv: options.onCompact, context: options.onContext, "intel-memory": options.onIntelMemory,
          placement: options.onPlacement}[selected];
        const values = changingContext ? contextChange
          : selected === "intel-memory" ? {gib: draft} : selected === "placement"
          ? (countMode ? {gpuExperts: reset ? null : draft, reserveMiB: reset ? undefined : placementScale?.reserve ?? undefined}
            : {gpuPercent: reset ? null : draft}) : {};
        const result = await callback({signal, model: selectedModel, ...values,
          onProgress(value) {if (current === epoch && dialog.open && !signal.aborted && typeof value === "string") {progressText = value; render();}}});
        if (current !== epoch || !dialog.open) return;
        if (signal.aborted) throw new DOMException("Cancelled", "AbortError");
        if (String(get().model || "") !== selectedModel) throw new Error(text("modelChanged"));
        if (changingContext) {
          cached = {limitSetting: result};
          dirty = false; chunkDraft = null; status = {key: values.chunk != null ? "chunkSaved" : "contextSaved"};
        } else if (selected === "kv") {
          if (typeof result?.summary === "string") lastSummary = result.summary;
          status = finite(result?.beforeTokens) && finite(result?.afterTokens) ? {key: "compacted", values: {before: number(result.beforeTokens), after: number(result.afterTokens)}} : {key: "compacted", values: {before: "–", after: "–"}};
        } else { dirty = false; status = {key: selected === "intel-memory" ? "intelMemorySaved" : "applied"}; }
        if (kind !== "kv") cached = null;
      } catch (error) {
        if (current !== epoch || !dialog.open) return;
        if (signal.aborted || error.name === "AbortError") status = {key: "stopped"};
        else failureText = selected === "intel-memory" ? text("intelMemorySaveFailed") : error.message || text("failed");
      } finally {
        if (current === epoch) {
          pending = false; changingContext = false; stopping = false; render();
          if (!failureText && !signal.aborted) {
            if (resetHadFocus) find("[data-close]").focus();
            read();
          }
        }
      }
    }
    function stopOrClose() {
      if (pending && !reloading()) {stopping = true; control?.abort(); render();} else close();
    }
    find("[data-dismiss]").addEventListener("click", close);
    find("[data-close]").addEventListener("click", stopOrClose);
    find("[data-action]").addEventListener("click", () => act());
    applyContext.addEventListener("click", () => act("context"));
    resetPlacement.addEventListener("click", () => act("reset"));
    dialog.addEventListener("cancel", (event) => {event.preventDefault(); close();});
    // Block the key's default close signal during a reload. Repeated native
    // close signals are not guaranteed to keep dispatching cancelable events.
    dialog.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && reloading()) {event.preventDefault(); event.stopPropagation();}
    }, true);
    dialog.addEventListener("close", () => {if (!dialog.open && opener?.isConnected && typeof opener.focus === "function") opener.focus();});
    range.addEventListener("input", () => {
      if (range.disabled) return;
      const target = countMode ? targetCount(+range.value, countMode) : targetPercent(+range.value);
      if (target == null) return;
      draft = Math.min(target, placementScale.max);
      dirty = draft !== placementInitial;
      failureText = ""; status = null; render();
    });
    function pickAllocation(point) {
      draft = point.gib; dirty = true; failureText = ""; status = null; render();
    }
    intelRange.addEventListener("input", () => {
      if (intelRange.disabled || !allocation) return;
      const requested = +intelRange.value;
      const nearest = allocation.steps.reduce((best, step) =>
        Math.abs(requested - step.bytes) < Math.abs(requested - best.bytes) ? step : best);
      pickAllocation(nearest);
    });
    intelRange.addEventListener("keydown", (event) => {
      if (intelRange.disabled || !allocation) return;
      const directions = {ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1};
      const {steps} = allocation, current = steps.findIndex(step => step.bytes === +intelRange.value);
      let target = current;
      if (event.key === "Home") target = 0;
      else if (event.key === "End") target = steps.length - 1;
      else if (Object.hasOwn(directions, event.key)) target = Math.max(0, Math.min(steps.length - 1, current + directions[event.key]));
      else return;
      event.preventDefault();
      if (target !== current) pickAllocation(steps[target]);
    });
    return {openKV: (trigger) => open("kv", trigger), openPlacement: (trigger) => open("placement", trigger),
      openIntelMemory: (trigger) => open("intel-memory", trigger),
      refresh: () => {if (dialog.open) render();}, close,
      destroy: () => {if (reloading()) return false; close(); ++epoch; readControl?.abort(); control?.abort(); dialog.remove(); return true;},
      get operation() { return pending ? kind : null; }, element: dialog};
  }
  const api = {COPY, targetPercent, countGeometry, targetCount, usage, expertMemory, memoryDisplay, expertScale, intelAllocation, create};
  root.StrataResourceDialogs = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(globalThis);
