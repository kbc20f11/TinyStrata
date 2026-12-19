// Dialog presentation is separate from requests and conversation ownership.
"use strict";
let resourceOperation = null, resourceDialogs = null;
const resourcePlacementSettings = new Map();
let resourceIntelMemory = null, chatContextCount = null;

function resourceChatRequest() {
  const body = {model: health.model, stream: false, fit_max_tokens: true, ...thinkingPayload()};
  if (settings.max) body.max_tokens = +settings.max;
  const tools = StrataLocalTools.definitions(settings);
  if (tools.length) body.tools = tools;
  if (settings.mcp !== false && mcpInfo.tools > 0) body.strata_mcp = true;
  return body;
}

function refreshChatContext(metrics) {
  const model = runtimeModelId();
  const available = model && metrics && placementSampleValid && metrics.live?.state !== "unloaded" &&
    (!metrics.engine?.model || metrics.engine.model === model) &&
    !modelSwitching && !modelOp && !generatingChat() && resourceOperation !== "compact" && resourceOperation !== "vision";
  if (!available) {
    chatContextCount?.controller?.abort();
    chatContextCount = null;
    return null;
  }
  const limit = metrics.engine?.max_context || health.max_context;
  const checkpoint = chat?.compaction;
  // The saved chat's timestamp changes on in-place edits and completed replies.
  // The logical limit can also change after a model starts, notably on Intel.
  const key = [chatId, messages, messages.length, chat?.time, checkpoint, model, limit, apiKey,
    settings.max, effortForModel(), !!settings.webSearch, settings.mcp !== false && mcpInfo.tools,
    health.vision_enabled, new Date().toDateString()];
  if (chatContextCount && key.every((value, i) => value === chatContextCount.key[i])) return chatContextCount.sample;
  chatContextCount?.controller?.abort();
  const request = {key, sample: null, controller: null};
  chatContextCount = request;
  if (!messages.length) {
    if (Number.isSafeInteger(limit) && limit > 0) request.sample = {used: 0, total: limit};
    return request.sample;
  }
  request.controller = new AbortController();
  const {signal} = request.controller;
  readChatContext(model, messages.slice(), checkpoint, signal).then((sample) => {
    if (!signal.aborted) request.sample = sample;
  }).catch(() => { /* An unavailable count stays unknown, without using an unrelated engine prefix. */ })
    .finally(() => {
      if (chatContextCount !== request) return;
      request.controller = null;
      renderContext(lastMetrics);
    });
  return null;
}

async function readChatContext(model, rows, checkpoint, signal) {
  const body = resourceChatRequest(), serialize = apiMessageSerializer(model);
  const projection = await StrataContextCompaction.project(rows, checkpoint);
  if (signal.aborted) return null;
  body.messages = serialize(projection.messages, projection.summary);
  const count = await contextJson("v1/chat/token-count", body, signal);
  if (count.model !== model || !Number.isSafeInteger(count.prompt_tokens) || count.prompt_tokens < 0 ||
      !Number.isSafeInteger(count.max_context) || count.max_context <= 0) return null;
  return {used: count.prompt_tokens, total: count.max_context, estimated: count.exact === false,
    canCompact: StrataContextCompaction.canCompact(rows, {checkpoint: projection.checkpoint})};
}

function placementPreferences(settings) {
  return {requestedGpuPercent: settings?.gpu_percent ?? null,
    requestedGpuExperts: settings?.gpu_experts ?? null, adjustable: settings?.supported === true,
    countStep: settings?.count_step, totalExpertBytes: settings?.total_expert_bytes,
    minReserveMiB: settings?.min_reserve_mib, defaultReserveMiB: settings?.default_reserve_mib,
    placementReserveMiB: settings?.placement_reserve_mib, legacyBudget: settings?.legacy_budget === true,
    legacyBudgetGiB: settings?.legacy_budget ? settings.expert_vram_gib : null,
    legacyExpertSlots: settings?.legacy_expert_slots,
    reason: settings?.supported === false ? settings.error || tr("resources.placementDisabled", "Expert placement cannot be adjusted right now.") : ""};
}

function placementVram(engine, hardware = lastMetrics?.hardware) {
  if (!placementSampleValid || !hardware || (hardware.gpus || []).length > 1) return null;
  const device = hardware.gpus?.[0];
  let experts = engine?.expert_cache_bytes ??
    (Number.isFinite(engine?.expert_cache_mib) ? engine.expert_cache_mib * 1048576 : undefined);
  let expertsEstimated = false;
  if (engine?.arch === "qwen4exp" && Number.isFinite(experts)) {
    // This engine reports the initial arena size even after KV borrows Expert slots.
    const active = engine.expert_slots, initial = engine.expert_slots_primary;
    if (!Number.isSafeInteger(active) || !Number.isSafeInteger(initial) || active < 0 || initial < active) experts = undefined;
    else if (active !== initial) {
      experts *= active / initial;
      expertsEstimated = true;
    }
  }
  // Mapped bytes track allocated KV pages. Logical capacity and token counts do not.
  return {used: device?.mem_used ?? hardware.gpu_mem_used, total: device?.mem_total ?? hardware.gpu_mem_total,
    experts, expertsEstimated, kv: engine?.kv_mapped_bytes, vision: engine?.vision_gpu_bytes,
    engineBytes: engine?.process_gpu_bytes};
}

function resourceSnapshot() {
  const unloaded = lastMetrics?.live?.state === "unloaded";
  const engine = placementSampleValid && !unloaded && !modelSwitching && !modelOp ? lastMetrics?.engine : null;
  const fixed = fixedExpertPlacement(lastMetrics), placement = expertPlacement(engine);
  const configured = resourcePlacementSettings.get(health.model);
  return {model: health.model, busy: modelOperationBusy(),
    kv: {...chatContextCount?.sample, counting: !!chatContextCount?.controller, chunkOnly: intelMemoryPlacement(lastMetrics),
      canCompact: chatContextCount?.sample?.canCompact ?? StrataContextCompaction.canCompact(messages, {checkpoint: chat?.compaction})},
    intelMemory: resourceIntelMemory?.model === health.model ? resourceIntelMemory : null,
    placement: fixed ? {...fixed, reason: fixedExpertPlacementHint()} : {...placementPreferences(configured),
      gpuPct: placement?.gpuPct, cpuPct: placement?.cpuPct, gpu: placement?.gpu,
      total: placement?.total ?? configured?.expert_total, vram: placementVram(engine)}};
}

async function readResourceContext({signal, model}) {
  if (!model) return {};
  let result;
  try { result = await modelControl("v1/model/context", {signal}); }
  catch (error) {
    // Usage and compaction still work with APIs that predate this setting.
    if (error.status === 404) return {};
    throw error;
  }
  if (model !== health.model || result.context?.model !== model)
    throw new Error(tr("resources.modelChanged", "The model changed. Reopen this dialog to continue."));
  // Never cache the current conversation's token count with a model preference.
  return {limitSetting: result.context};
}

async function applyResourceContext({model, maxContext, chunk, onProgress}) {
  const accepted = ({context}) => {
    if (context?.model !== model || !Number.isSafeInteger(context.allocated_tokens) || context.allocated_tokens <= 0) return false;
    if (maxContext !== undefined && (context.requested !== maxContext ||
        maxContext !== "auto" && context.allocated_tokens !== maxContext)) return false;
    if (chunk === undefined) return true;
    const saved = context.chunk;
    if (saved?.requested !== chunk || ![1024, 2048, 4096].includes(saved.actual)) return false;
    return saved.forced ? saved.actual === 1024 : chunk === "auto" || saved.actual === chunk;
  };
  try {
    const result = await applyResourceModelSetting(model, "v1/model/context", {model, max_context: maxContext, chunk}, onProgress, accepted);
    return result.context;
  } catch (error) {
    if (error.status === 409) throw new Error(tr("resources.busy", "Wait for the current operation to finish."));
    throw error;
  } finally {
    // Recount after the reload lock is released, including after a rollback.
    renderContext(lastMetrics);
  }
}

async function readResourcePlacement({signal, model}) {
  if (model !== health.model) throw new Error(tr("resources.modelChanged", "The model changed. Reopen this dialog to continue."));
  const fixed = fixedExpertPlacement(lastMetrics);
  if (fixed) return {...fixed, reason: fixedExpertPlacementHint()};
  let value;
  try { value = await modelControl("v1/model/expert-placement", {signal}); }
  catch (error) {
    if (error.status === 404) throw new Error(tr("resources.updateRequired", "Update the TinyStrata API to adjust expert placement."));
    throw error;
  }
  if (model !== health.model || value.placement?.model !== model)
    throw new Error(tr("resources.modelChanged", "The model changed. Reopen this dialog to continue."));
  // A metrics refresh may have identified UMA while the settings read was in
  // flight. A managed endpoint must not re-enable a discrete placement slider.
  const currentFixed = fixedExpertPlacement(lastMetrics);
  if (currentFixed) return {...currentFixed, reason: fixedExpertPlacementHint()};
  resourcePlacementSettings.set(model, value.placement);
  return {...placementPreferences(value.placement), total: value.placement.expert_total};
}

async function readIntelMemory({signal, model}) {
  const result = await modelControl("v1/model/intel-memory-reserve", {signal});
  if (model !== health.model || result.reserve?.model !== model)
    throw new Error(tr("resources.modelChanged", "The model changed. Reopen this dialog to continue."));
  resourceIntelMemory = result.reserve;
  return resourceIntelMemory;
}

async function compactResourceKV({signal, model, onProgress}) {
  if (modelOperationBusy() || model !== health.model) throw new Error(tr("resources.busy", "Wait for the current operation to finish."));
  const owner = chat, source = messages;
  resourceOperation = "compact";
  setBusy(false);
  try {
    const body = resourceChatRequest();
    const serialize = apiMessageSerializer(body.model);
    const prepared = await StrataContextCompaction.prepare({messages: source, checkpoint: owner?.compaction, request: body, force: true,
      signal, serialize, count: (request) => contextJson("v1/chat/token-count", request, signal),
      summarize: (history, maxTokens) => summarizeContext(history, maxTokens, body, signal),
      onProgress: () => onProgress(tr("resources.compacting", "Summarizing earlier conversation…"))});
    if (!prepared.changed) throw new Error(tr("resources.noChange", "This conversation is already compact enough. Recent turns are kept in full."));
    if (signal.aborted || owner !== chat || source !== messages || model !== health.model) throw new DOMException("Cancelled", "AbortError");
    onProgress(tr("resources.warming", "Loading compacted context…"));
    // Native GEN requires at least one output token. Install the compacted
    // prefix now, without adding its warm-up token to the visible transcript.
    // Tool execution is disabled for this bounded request.
    const warm = {...prepared.request, stream: false, max_tokens: 1, temperature: 0, strata_mcp: false};
    await contextJson("v1/chat/completions", warm, signal);
    if (signal.aborted || owner !== chat || source !== messages || model !== health.model) throw new DOMException("Cancelled", "AbortError");
    owner.compaction = prepared.checkpoint;
    const last = source.findLast((row) => row.role === "assistant");
    if (last) last.compaction = {summary: prepared.checkpoint.summary, beforeTokens: prepared.beforeTokens, afterTokens: prepared.afterTokens};
    saveChat(); renderChat();
    // No cancellable await follows the atomic checkpoint commit.
    return {beforeTokens: prepared.beforeTokens, afterTokens: prepared.afterTokens, summary: prepared.checkpoint.summary};
  } finally { resourceOperation = null; setBusy(!!busy); }
}

async function applyResourcePlacement({signal, model, gpuPercent, gpuExperts, reserveMiB, onProgress}) {
  if (fixedExpertPlacement(lastMetrics)) throw new Error(fixedExpertPlacementHint());
  const byCount = gpuExperts !== undefined;
  const payload = byCount ? {model, gpu_experts: gpuExperts} : {model, gpu_percent: gpuPercent};
  if (byCount && Number.isSafeInteger(gpuExperts) && reserveMiB != null) payload.reserve_mib = reserveMiB;
  const result = await applyResourceModelSetting(model, "v1/model/expert-placement", payload, onProgress,
    ({placement}) => placement?.model === model && (byCount ? placement.gpu_experts === gpuExperts : placement.gpu_percent === gpuPercent));
  resourcePlacementSettings.set(model, result.placement);
  return result.placement;
}

async function applyIntelMemory({model, gib, onProgress}) {
  const result = await applyResourceModelSetting(model, "v1/model/intel-memory-reserve", {model, gib}, onProgress,
    ({reserve}) => reserve?.model === model && reserve.gib === gib);
  resourceIntelMemory = result.reserve;
  return resourceIntelMemory;
}

async function applyResourceModelSetting(model, path, payload, onProgress, accepted, kind = "placement") {
  if (modelOperationBusy() || model !== health.model) throw new Error(tr("resources.busy", "Wait for the current operation to finish."));
  resourceOperation = kind; placementSampleValid = false; setBusy(false);
  try {
    let result = await modelControl(path, {method: "POST", body: JSON.stringify(payload)}).catch((error) => {
      if (error.status) throw error;
      // A dropped response may have followed an accepted POST. Read its state without sending it twice.
      return modelControl(path);
    });
    const deadline = performance.now() + 300000;
    while (result.operation?.switching) {
      if (performance.now() > deadline) throw new Error(tr("resources.failed", "The operation could not be completed. Please try again."));
      onProgress?.(tr("resources.applying", "Reloading model…"));
      await new Promise((resolve) => setTimeout(resolve, 750));
      result = await modelControl(path);
    }
    if (result.operation?.error || !accepted(result))
      throw new Error(result.operation?.error || tr("resources.failed", "The operation could not be completed. Please try again."));
    await loadHealth();
    const response = await fetch("metrics", {headers: headers()});
    if (response.ok) {lastMetrics = await response.json(); placementSampleValid = true; render(lastMetrics);}
    return result;
  } finally { resourceOperation = null; setBusy(!!busy); }
}

function initResourceDialogs() {
  resourceDialogs = StrataResourceDialogs.create({getSnapshot: resourceSnapshot, readPlacement: readResourcePlacement,
    readKV: readResourceContext, onContext: applyResourceContext,
    readIntelMemory, onIntelMemory: applyIntelMemory, onCompact: compactResourceKV, onPlacement: applyResourcePlacement, tr, format: fmt});
  $("chat-context").onclick = () => {
    renderContext(lastMetrics);
    resourceDialogs.openKV($("chat-context"));
  };
  $("chat-placement").onclick = () => {
    const trigger = $("chat-placement");
    if (intelMemoryPlacement(lastMetrics)) resourceDialogs.openIntelMemory(trigger);
    else if (!fixedExpertPlacement(lastMetrics)) resourceDialogs.openPlacement(trigger);
  };
}
