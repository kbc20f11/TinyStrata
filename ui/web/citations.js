(function (root) {
  "use strict";
  const MAX_EXCERPT = 400;
  const MAX_RESULT = 128 * 1024;
  const SOURCE_MARKER = /\[source:([1-9][0-9]*)\]/g;
  const parsed = new WeakMap();

  function sourceURL(value) {
    const safe = typeof value === "string" && root.StrataLocalTools.safeURL(value);
    if (!safe) return null;
    const url = new URL(safe);
    url.hash = "";
    return url.href;
  }

  function kind(tool) {
    if (!tool?.local || tool.state !== "done") return "";
    return tool.name === "web_search" ? "candidate" : tool.name === "read_webpage" ? "evidence" : "";
  }

  function decode(value) {
    if (typeof value !== "string" || value.length > MAX_RESULT) return null;
    try {
      const result = JSON.parse(value);
      return result && typeof result === "object" && !Array.isArray(result) && !result.error ? result : null;
    } catch (_) { return null; }
  }

  function evidence(tool) {
    if (kind(tool) !== "evidence") return null;
    const saved = Array.isArray(tool.sources) ? tool.sources[0] : null;
    const cached = parsed.get(tool);
    if (cached && cached.result === tool.result && cached.saved === saved) return cached.source;
    const body = decode(tool.result);
    const url = sourceURL(body?.url) || sourceURL(saved?.url);
    const title = (typeof body?.title === "string" ? body.title : typeof saved?.title === "string" ? saved.title : "").trim().slice(0, 300);
    const legacy = typeof tool.result === "string" && tool.result.length <= MAX_RESULT && !tool.result.trimStart().startsWith("{") ? tool.result : "";
    const excerpt = (typeof body?.text === "string" ? body.text : body ? "" : legacy).replace(/\s+/g, " ").trim();
    const source = url ? {url, title: title || new URL(url).hostname, excerpt: excerpt.slice(0, MAX_EXCERPT),
      clipped: excerpt.length > MAX_EXCERPT || body?.truncated === true,
      sourceNumber: sourceURL(saved?.url) === url ? saved?.sourceNumber : undefined} : null;
    parsed.set(tool, {result: tool.result, saved, source});
    return source;
  }

  function create() {
    const urls = new Map(), numbers = new Map();
    let nextNumber = 1;
    const add = (source) => {
      const earlier = urls.get(source.url);
      const saved = source.sourceNumber;
      const number = earlier?.sourceNumber || (Number.isSafeInteger(saved) && saved > 0 && !numbers.has(saved) ? saved : nextNumber);
      const entry = {...source, sourceNumber: number};
      // Link-only legacy records must not replace an available excerpt.
      const shown = earlier?.excerpt && !entry.excerpt ? earlier : entry;
      urls.set(shown.url, shown);
      numbers.set(number, shown);
      while (numbers.has(nextNumber)) nextNumber++;
      return shown;
    };
    const observe = (message) => (Array.isArray(message?.tools) ? message.tools : []).flatMap((tool) => {
      const source = evidence(tool);
      return source ? [add(source)] : [];
    });
    return {add, observe, byNumber: (number) => numbers.get(number)};
  }

  function forReply(messages, reply) {
    const catalog = create();
    for (const message of messages) {
      const sources = catalog.observe(message);
      if (message === reply) return {catalog, sources};
    }
    return {catalog, sources: catalog.observe(reply)};
  }

  function annotate(name, result, catalog) {
    if (name !== "read_webpage" || !result?.ok) return result;
    const body = decode(result.text);
    const url = sourceURL(body?.url);
    if (!url || typeof body?.text !== "string" || !body.text.trim()) return result;
    const sources = [{url, title: body.title, sourceNumber: catalog.add({url}).sourceNumber}];
    return {...result, sources, text: JSON.stringify({...body, citation: `[source:${sources[0].sourceNumber}]`})};
  }

  function show(container, number) {
    const row = [...container.querySelectorAll("[data-source-id]")].find((item) => item.dataset.sourceId === String(number));
    if (!row) return;
    container.open = true;
    row.querySelector("a")?.focus({preventScroll: true});
    row.scrollIntoView({block: "nearest"});
  }

  function decorate(bubble, container, view, tr) {
    const document = bubble.ownerDocument;
    const records = new Map(view.sources.map((source) => [source.sourceNumber, source]));
    const found = new Map();
    for (const part of bubble.querySelectorAll(".answer-part")) {
      const walker = document.createTreeWalker(part, 4);
      const nodes = [];
      for (let node = walker.nextNode(); node; node = walker.nextNode()) {
        if (node.data.includes("[source:") && !node.parentElement.closest("a, button, code, pre, .math, .katex")) nodes.push(node);
      }
      for (const node of nodes) {
        let end = 0;
        const fragment = document.createDocumentFragment();
        for (const match of node.data.matchAll(SOURCE_MARKER)) {
          const number = Number(match[1]), source = view.catalog.byNumber(number);
          if (!source) continue;
          found.set(number, records.get(number) || source);
          fragment.append(node.data.slice(end, match.index));
          const button = document.createElement("button");
          button.type = "button";
          button.className = "answer-citation";
          button.dataset.citation = String(number);
          button.textContent = `[${number}]`;
          button.setAttribute("aria-label", tr("localTools.showSource", "Show source {n} ({title})", {n: number, title: source.title}));
          button.addEventListener("click", () => show(container, number));
          fragment.append(button);
          end = match.index + match[0].length;
        }
        if (end) {
          fragment.append(node.data.slice(end));
          node.replaceWith(fragment);
        }
      }
      // Previously decorated nodes may have stayed mounted.
      for (const button of part.querySelectorAll("[data-citation]")) {
        const number = Number(button.dataset.citation), source = records.get(number) || view.catalog.byNumber(number);
        if (source) found.set(number, source);
      }
    }
    for (const [number, source] of records) if (!found.has(number)) found.set(number, source);
    container.hidden = !found.size;
    const label = tr("localTools.readSources", "Sources read");
    const signature = JSON.stringify([label, ...found.values()]);
    if (container._sourceSignature === signature) return;
    container._sourceSignature = signature;
    const summary = document.createElement("summary"), list = document.createElement("ul");
    summary.textContent = label;
    for (const {sourceNumber, url, title, excerpt, clipped} of found.values()) {
      const row = document.createElement("li"), link = document.createElement("a");
      row.dataset.sourceId = String(sourceNumber);
      link.href = url; link.target = "_blank"; link.rel = "noopener noreferrer";
      link.textContent = `[${sourceNumber}] ${title}`;
      row.append(link);
      if (excerpt) {
        const quote = document.createElement("p");
        quote.textContent = excerpt + (clipped ? "…" : "");
        row.append(quote);
      }
      list.append(row);
    }
    container.replaceChildren(summary, list);
  }

  const api = {create, forReply, annotate, decorate, kind};
  root.StrataCitations = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(globalThis);
