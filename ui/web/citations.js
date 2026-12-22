(function (root) {
  "use strict";
  const MAX_EXCERPT = 400;
  const MAX_RESULT = 128 * 1024;
  const SOURCE_MARKER = /[\[(][ \t\u3000]*source[ \t\u3000]*:[ \t\u3000]*([1-9]\d*)[ \t\u3000]*[\])]/gi;
  const CLOSER = {"[": "]", "(": ")", "［": "］", "（": "）"};
  const parsed = new WeakMap();

  function markers(value) {
    if (typeof value !== "string") return [];
    // Fold only the single-code-unit fullwidth ASCII range. The offsets and
    // original delimiters still identify the exact text to replace.
    const folded = value.replace(/[\uff01-\uff5e]/g, (char) => String.fromCharCode(char.charCodeAt(0) - 0xfee0));
    return [...folded.matchAll(SOURCE_MARKER)].flatMap((match) => {
      const start = match.index, end = start + match[0].length, number = Number(match[1]);
      return CLOSER[value[start]] === value[end - 1] && Number.isSafeInteger(number) ? [{start, end, number}] : [];
    });
  }
  const hasMarker = (value) => markers(value).length > 0;
  const words = (value) => value.replace(/\s+/g, " ").trim();
  const sentences = (value) => value.split(/\r?\n|(?<=[。！？!?])|(?<=\.)[ \t]+/u);
  const bibliography = /^[#*\s-]*(?:出典|参考(?:文献|資料)?|情報源|来源|参考资料|sources?|references?|quellen?|fuentes?|fontes?|références?)[*\s]*[:：]/iu;

  function proseMarkers(value) {
    let offset = 0;
    return (root.StrataMath?.split(value) || [{raw: value}]).flatMap((part) => {
      const startOffset = offset;
      offset += part.raw.length;
      if (part.source !== undefined || part.incomplete) return [];
      return markers(part.raw).map(({start, end, number}) => ({start: startOffset + start, end: startOffset + end, number}));
    });
  }

  function searchTerms(value) {
    const normalized = value.normalize("NFKC").toLowerCase();
    const terms = new Set();
    const tokens = normalized.match(/[\p{L}\p{N}]+/gu) || [];
    for (const word of tokens) {
      if (/[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]/u.test(word)) {
        for (let i = 0; i + 3 <= word.length; i++) terms.add(word.slice(i, i + 3));
      } else if (word.length >= 3 || /^\d{2}$/.test(word)) terms.add(word);
    }
    // A short Japanese label such as 横浜市 produces only one trigram. Keep
    // complete runs separately so 新横浜市 and 横浜市役所 cannot earn this match.
    const labels = new Set((normalized.match(/[\p{Script=Han}\p{Script=Katakana}ー]+/gu) || [])
      .filter((word) => word.length === 2 || word.length === 3));
    const isolated = tokens.length === 1 && labels.has(tokens[0]) ? tokens[0] : "";
    return {terms, labels, isolated};
  }

  function excerptQuery(value) {
    const query = searchTerms(value);
    const normalized = value.normalize("NFKC");
    const quotes = normalized.matchAll(/[「『“"]\s*([\p{Script=Han}\p{Script=Katakana}ー]{2,3})\s*[」』”"]/gu);
    const explicit = new Set(Array.from(quotes, (match) => match[1]));
    // Don't pick the heading when a table puts the field and value on
    // separate lines (e.g. 出荷地 / 横浜市 for 出荷地は横浜市です).
    const field = normalized.match(/[はが:]\s*([\p{Script=Han}\p{Script=Katakana}ー]{2,3})(?:です|でした|だ)?[\s。!?]*$/u);
    if (!explicit.size && field) explicit.add(field[1]);
    return {...query, labels: explicit.size ? explicit : query.labels, explicit};
  }

  function citationContext(answer) {
    const clauses = new Map(), content = [];
    let previous = "";
    for (const part of sentences(answer)) {
      if (bibliography.test(part)) continue;
      const matches = markers(part);
      let last = 0, clause = "";
      for (const match of matches) {
        clause += part.slice(last, match.start);
        last = match.end;
      }
      clause = words((clause + part.slice(last)).replace(/https?:\/\/\S+/gi, ""));
      const {terms, labels} = searchTerms(clause);
      const context = terms.size || labels.size ? clause : "";
      for (const {number} of matches) clauses.set(number, ((clauses.get(number) || "") + " " + (context || previous)).slice(0, 8000));
      if (context) { content.push(context); previous = context; }
    }
    return {clauses, content: content.join(" ")};
  }

  function selectExcerpt(text, nearby = "", answer = "", truncated = false) {
    const fallback = words(text);
    const queries = [nearby.slice(0, 8000), answer.slice(0, 16000)].map(excerptQuery)
      .filter(({terms, labels}) => terms.size >= 2 || labels.size);
    const candidates = [];
    for (const paragraph of queries.length ? text.split(/\r?\n/u) : []) {
      const line = words(paragraph);
      if (!line) continue;
      // A fact can be late in a long paragraph. Overlap the bounded passages
      // so a fact at a window boundary is still visible in a complete passage.
      for (let i = 0; i < line.length; i += MAX_EXCERPT - 80) {
        const excerpt = line.slice(i, i + MAX_EXCERPT);
        candidates.push({excerpt, clipped: i > 0 || i + excerpt.length < line.length, ...searchTerms(excerpt)});
        if (i + excerpt.length >= line.length) break;
      }
    }
    for (const query of queries) {
      // Common course/website headings count less than matched proper names
      // or measurements that only occur once. Repetition earns no credit.
      const frequencies = new Map();
      const matches = candidates.map(({terms}) => [...terms].filter((term) => {
        if (!query.terms.has(term)) return false;
        frequencies.set(term, (frequencies.get(term) || 0) + 1);
        return true;
      }));
      let best = null, score = 0;
      for (let i = 0; i < candidates.length; i++) {
        const candidate = candidates[i];
        // A single match needs a whole label on one side or an explicit value.
        const label = query.labels.has(candidate.isolated) || candidate.labels.has(query.isolated);
        const explicit = query.explicit.size > 0 && [...candidate.labels].some((word) => query.explicit.has(word));
        if (matches[i].length < 2 && !label && !explicit) continue;
        const weight = matches[i].reduce((sum, term) => sum + (/^\d+$/.test(term) ? 2 : 1) / Math.sqrt(frequencies.get(term)), 0);
        const exact = candidate.isolated && candidate.isolated === query.isolated;
        const rank = weight * (candidate.excerpt.length < 24 ? .65 : 1) + (label ? 1 : 0) + (explicit || exact ? 2 : 0);
        if (rank > score) { best = candidate; score = rank; }
      }
      if (best) return {excerpt: best.excerpt, clipped: best.clipped};
    }
    return {excerpt: fallback.slice(0, MAX_EXCERPT), clipped: fallback.length > MAX_EXCERPT || truncated};
  }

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
    const text = typeof body?.text === "string" ? body.text : body ? "" : legacy;
    const source = url ? {url, title: title || new URL(url).hostname, text, truncated: body?.truncated === true,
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
      const shown = earlier?.text && !entry.text ? earlier : entry;
      urls.set(shown.url, shown);
      numbers.set(number, shown);
      while (numbers.has(nextNumber)) nextNumber++;
      return shown;
    };
    const observe = (message) => (message?.role === "assistant" && Array.isArray(message.tools) ? message.tools : []).flatMap((tool) => {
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

  function decorate(bubble, container, view, tr, answer = "") {
    const document = bubble.ownerDocument;
    const records = new Map(view.sources.map((source) => [source.sourceNumber, source]));
    const found = new Map();
    for (const part of bubble.querySelectorAll(".answer-part")) {
      const walker = document.createTreeWalker(part, 4);
      const nodes = [];
      for (let node = walker.nextNode(); node; node = walker.nextNode()) {
        if (hasMarker(node.data) && !node.parentElement.closest("a, button, code, pre, .chat-math, .katex")) nodes.push(node);
      }
      for (const node of nodes) {
        let end = 0;
        const fragment = document.createDocumentFragment();
        for (const {start, end: next, number} of proseMarkers(node.data)) {
          const source = view.catalog.byNumber(number);
          if (!source) continue;
          found.set(number, records.get(number) || source);
          fragment.append(node.data.slice(end, start));
          const button = document.createElement("button");
          button.type = "button";
          button.className = "answer-citation";
          button.dataset.citation = String(number);
          button.textContent = `[${number}]`;
          button.setAttribute("aria-label", tr("localTools.showSource", "Show source {n} ({title})", {n: number, title: source.title}));
          button.addEventListener("click", () => show(container, number));
          fragment.append(button);
          end = next;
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
    if (!found.size) return;
    const context = citationContext(answer);
    const rows = [...found.values()].map(({sourceNumber, url, title, text, truncated}) => ({
      sourceNumber, url, title, ...selectExcerpt(text, context.clauses.get(sourceNumber), context.content, truncated),
    }));
    const signature = JSON.stringify([label, ...rows]);
    if (container._sourceSignature === signature) return;
    container._sourceSignature = signature;
    const summary = document.createElement("summary"), list = document.createElement("ul");
    summary.textContent = label;
    for (const {sourceNumber, url, title, excerpt, clipped} of rows) {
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

  const api = {create, forReply, annotate, decorate, kind, hasMarker, selectExcerpt};
  root.StrataCitations = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(globalThis);
