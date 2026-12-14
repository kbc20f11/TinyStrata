// Chat-local charts. The tool supplies data only. A stored chart goes through
// the same validation as a new call before any elements are created.
"use strict";
(function (root) {
  const limit = 60, maxValue = 1e12;
  const numeric = {type: "number", minimum: -maxValue, maximum: maxValue};
  const series = {type: "array", minItems: 1, maxItems: limit, items: numeric};
  const unit = {type: "string", maxLength: 16};
  const definition = {type: "function", function: {
    name: "render_visualization",
    description: "Show one interactive chart for a comparison (bar) or trend (line). Use actual data or explicit assumptions. Give equal length arrays of labels and numbers, in the same order. No code or markup.",
    parameters: {type: "object", additionalProperties: false, required: ["type", "title", "labels", "values"], properties: {
      type: {type: "string", enum: ["bar", "line"]},
      title: {type: "string", maxLength: 100},
      labels: {type: "array", minItems: 1, maxItems: limit, items: {type: "string", maxLength: 60}},
      values: {...series, description: "Displayed values. With a slider, give the per-unit rates instead."},
      unit,
      slider: {type: "object", description: "Optional input for a what-if calculation. Each result = base + values × slider value. Use a positive step aligned to min, max and the initial value.",
        additionalProperties: false, required: ["label", "min", "max", "value"], properties: {
          label: {type: "string", maxLength: 60}, unit, min: numeric, max: numeric, step: {...numeric, exclusiveMinimum: 0}, value: numeric
        }},
      base: {...series, description: "Optional fixed amounts for the slider, one per label. Defaults to zero."}
    }}
  }};
  function fields(object, allowed) {
    if (!object || typeof object !== "object" || Array.isArray(object) ||
        Object.keys(object).some(key => !Object.hasOwn(allowed, key)))
      throw new Error("グラフの指定に使えない項目があります。");
  }
  function checkText(text, length, optional = false) {
    if (typeof text !== "string" || text.length > length || (!optional && !text.trim()) ||
        /[\u0000-\u001f\u007f\u202a-\u202e\u2066-\u2069]|<\/?[a-z!][^>]*>/i.test(text))
      throw new Error("タイトル・項目名・単位には短いプレーンテキストを指定してください。");
    return text.trim();
  }
  // Fixed-point arithmetic keeps decimal steps on their grid and avoids
  // displaying results such as 0.30000000000000004 or a spurious negative zero.
  const scale = 1000000000n;
  function scaled(n) {
    if (!Number.isFinite(n) || Math.abs(n) > maxValue)
      throw new Error("グラフの数値は絶対値が1兆以下の有限の数で指定してください。");
    const [mantissa, exponent] = Math.abs(n).toExponential().split("e");
    const digits = mantissa.replace(".", ""), power = 10 + Number(exponent) - digits.length;
    if (power < 0) throw new Error("小数点以下は9桁まで指定できます。");
    return (n < 0 ? -1n : 1n) * BigInt(digits) * 10n ** BigInt(power);
  }
  function results(spec, value) {
    if (!spec.slider) return spec.values;
    const x = scaled(value);
    return spec.values.map((rate, i) => {
      const total = scaled(spec.base?.[i] ?? 0) * scale + scaled(rate) * x;
      const result = Number(String(total) + "e-18");
      if (Math.abs(result) > Number.MAX_SAFE_INTEGER) throw new Error("試算結果が大きすぎます。単位を変更してください。");
      return result;
    });
  }
  function validate(args) {
    const {properties} = definition.function.parameters;
    fields(args, properties);
    if (!["bar", "line"].includes(args.type)) throw new Error("グラフの種類は bar または line を指定してください。");
    if (!Array.isArray(args.labels) || !args.labels.length || args.labels.length > limit)
      throw new Error("項目名は1〜60件の配列で指定してください。");
    const labels = Array.from(args.labels, label => checkText(label, 60));
    function numbers(array) {
      if (!Array.isArray(array) || array.length !== labels.length) throw new Error("項目名と数値の件数をそろえてください。");
      return Array.from(array, n => { scaled(n); return n || 0; });
    }
    const spec = {type: args.type, title: checkText(args.title, 100), labels, values: numbers(args.values),
      unit: checkText(args.unit === undefined ? "" : args.unit, 16, true)};
    if (args.slider !== undefined) {
      fields(args.slider, properties.slider.properties);
      const {min, max, value, label, unit = ""} = args.slider, start = scaled(min), end = scaled(max), initial = scaled(value);
      if (start >= end || initial < start || initial > end) throw new Error("スライダーの最小値・最大値・初期値を確認してください。");
      let step = scale;
      if (args.slider.step !== undefined) step = scaled(args.slider.step);
      else while ((end - start) % step || (initial - start) % step) step /= 10n;
      if (step <= 0n || (end - start) % step || (initial - start) % step || (end - start) / step > 100000n)
        throw new Error("スライダーは最小値から初期値・最大値までを10万段階以内で等分できる正の刻みにしてください。");
      spec.slider = {label: checkText(label, 60), unit: checkText(unit, 16, true), min, max, value, step: Number(String(step) + "e-9")};
      if (args.base !== undefined) spec.base = numbers(args.base);
      results(spec, min); results(spec, max);
    } else if (args.base !== undefined) throw new Error("固定値を使う場合はスライダーも指定してください。");
    return spec;
  }

  const format = new Intl.NumberFormat("ja-JP", {maximumFractionDigits: 18});
  const display = (n, unit) => format.format(n) + (unit ? " " + unit : "");
  function axis(spec) {
    // Keep the same scale while dragging so changes remain visible even
    // when every column is a multiple of the same input.
    const values = spec.slider ? [...results(spec, spec.slider.min), ...results(spec, spec.slider.max)] : spec.values;
    let low = Math.min(...values), high = Math.max(...values);
    if (spec.type === "bar" || low === high) { low = Math.min(0, low); high = Math.max(0, high); }
    if (low === high) high = 1;
    // At almost equal large coordinates, rounding intermediate ticks could
    // print identical labels. Use the exact endpoints of the observed range.
    if (high - low < Math.max(Math.abs(low), Math.abs(high)) * 1e-11)
      return {ticks: [high, low], position: n => 100 * (high - n) / (high - low)};
    const raw = (high - low) / 4, magnitude = 10 ** Math.floor(Math.log10(raw));
    const step = Math.max(1e-18, ([1, 2, 2.5, 5, 10].find(x => x * magnitude >= raw) || 10) * magnitude);
    const bottom = Math.floor(low / step), top = Math.ceil(high / step);
    const ticks = Array.from({length: top - bottom + 1}, (_, i) => Number(((top - i) * step).toPrecision(14)));
    return {ticks, position: n => 100 * (top - n / step) / (top - bottom)};
  }
  function render(host, data) {
    const spec = validate(data), {title, labels, unit, slider} = spec, count = labels.length, line = spec.type === "line";
    const doc = host.ownerDocument, {ticks, position} = axis(spec);
    function add(parent, tag, name, text) {
      const node = doc.createElement(tag);
      if (name) node.className = "ts-viz__" + name;
      if (text !== undefined) node.textContent = text;
      parent.appendChild(node);
      return node;
    }
    const card = doc.createElement("section");
    card.className = "ts-viz";
    card.setAttribute("aria-label", title);
    const head = add(card, "div", "head");
    add(head, "strong", "title", title);
    add(head, "span", "type", (line ? "折れ線グラフ" : "棒グラフ") + (unit ? "（" + unit + "）" : ""));
    const readout = add(card, "div", "readout"), label = add(readout, "span"), number = add(readout, "strong");
    const showAmounts = !line && count <= 4;
    const grid = add(card, "div", "grid"), yLabels = add(grid, "div", "axis"), scroll = add(grid, "div", "scroll");
    if (showAmounts) grid.classList.add("ts-viz__with-amounts");
    const plot = add(scroll, "div", "plot");
    plot.style.minWidth = (count * 48) + "px";
    plot.setAttribute("role", "group");
    plot.setAttribute("aria-label", "項目を左右の矢印キーで選択");
    yLabels.setAttribute("aria-hidden", "true");
    ticks.forEach((tick, i) => {
      const y = 100 * i / (ticks.length - 1) + "%";
      add(yLabels, "span", "", format.format(tick)).style.top = y;
      const rule = add(plot, "div", "rule");
      rule.style.top = y;
      if (tick === 0) rule.classList.add("ts-viz__zero");
    });
    let curve;
    if (line) {
      const svg = doc.createElementNS("http://www.w3.org/2000/svg", "svg");
      svg.setAttribute("viewBox", "0 0 100 100");
      svg.setAttribute("preserveAspectRatio", "none");
      svg.setAttribute("aria-hidden", "true");
      curve = doc.createElementNS(svg.namespaceURI, "polyline");
      curve.setAttribute("vector-effect", "non-scaling-stroke");
      svg.appendChild(curve);
      plot.appendChild(svg);
    }
    let selected = 0, values;
    function select(index) {
      points[selected].button.tabIndex = -1;
      points[selected].button.setAttribute("aria-pressed", "false");
      selected = index;
      points[index].button.tabIndex = 0;
      points[index].button.setAttribute("aria-pressed", "true");
      label.textContent = labels[index];
      number.textContent = display(values[index], unit);
    }
    const points = labels.map((text, i) => {
      const button = add(plot, "button", "point");
      button.type = "button";
      button.tabIndex = -1;
      button.setAttribute("aria-pressed", "false");
      const mark = add(button, "span", line ? "dot" : "bar");
      const amount = showAmounts && add(button, "span", "amount");
      add(button, "span", "caption", text);
      for (const type of ["pointerenter", "focus", "click"]) button.addEventListener(type, () => select(i));
      button.addEventListener("keydown", event => {
        const key = event.key;
        if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(key)) return;
        event.preventDefault();
        const next = key === "Home" ? 0 : key === "End" ? count - 1 : i + (key === "ArrowRight" ? 1 : -1);
        points[Math.max(0, Math.min(count - 1, next))].button.focus();
      });
      return {button, mark, amount};
    });
    let input, output;
    if (slider) {
      const control = add(card, "div", "control"), header = add(control, "div", "head");
      add(header, "span", "", slider.label);
      output = add(header, "output");
      input = add(control, "input");
      input.type = "range";
      input.setAttribute("aria-label", slider.label);
      for (const key of ["min", "max", "step", "value"]) input[key] = String(slider[key]);
      input.addEventListener("input", update);
      const ends = add(control, "div", "ends");
      add(ends, "span", "", display(slider.min, slider.unit));
      const reset = add(ends, "button", "reset", "初期値に戻す");
      reset.type = "button";
      reset.addEventListener("click", () => { input.value = String(slider.value); update(); });
      add(ends, "span", "", display(slider.max, slider.unit));
    }
    const details = add(card, "details", "data");
    add(details, "summary", "", slider ? "試算の内訳" : "データを表示");
    const table = add(add(details, "div", "rows"), "table");
    table.setAttribute("aria-label", title);
    const headings = add(add(table, "thead"), "tr");
    for (const text of slider ? ["項目", "計算式", "結果"] : ["項目", "値"]) add(headings, "th", "", text).scope = "col";
    const body = add(table, "tbody");
    const cells = labels.map(text => {
      const row = add(body, "tr");
      add(row, "th", "", text).scope = "row";
      return {formula: slider && add(row, "td"), value: add(row, "td")};
    });
    function update() {
      const x = input ? Number(input.value) : undefined;
      if (input) {
        output.textContent = display(x, slider.unit);
        input.setAttribute("aria-valuetext", output.textContent);
      }
      values = results(spec, x);
      if (curve) curve.setAttribute("points", values.map((v, i) => (i + .5) * 100 / count + "," + position(v)).join(" "));
      if (showAmounts) {
        const length = Math.max(...values.map(value => format.format(value).length));
        plot.style.minWidth = count * Math.max(48, length * 8 + 8) + "px";
      }
      values.forEach((value, i) => {
        const {button, mark, amount} = points[i], y = position(value);
        mark.style.top = (line ? y : Math.min(y, position(0))) + "%";
        if (!line) mark.style.height = Math.abs(y - position(0)) + "%";
        if (amount) {
          amount.style.top = mark.style.top;
          amount.textContent = format.format(value);
        }
        const text = display(value, unit);
        button.title = labels[i] + "　" + text;
        button.setAttribute("aria-label", button.title);
        cells[i].value.textContent = text;
        if (slider) cells[i].formula.textContent = format.format(spec.base?.[i] ?? 0) + " ＋ " + format.format(spec.values[i]) + " × " + format.format(x);
      });
      select(selected);
    }
    update();
    host.replaceChildren(card);
  }
  const api = {definition, validate, render};
  root.StrataVisualization = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(globalThis);
