"use strict";
(function (root) {
  const QUESTION_MAX = 200, OPTION_MAX = 80, ANSWER_MAX = 500;
  const definition = {type: "function", function: {
    name: "ask_user",
    description: "Ask only when a missing user choice materially changes the answer. Call this tool alone with 1-3 short questions in the user's language. Give 2-3 distinct choices each. The UI adds free text. Do not ask for secrets or repeat answered questions.",
    parameters: {type: "object", additionalProperties: false, required: ["questions"], properties: {
      questions: {type: "array", minItems: 1, maxItems: 3, items: {
        type: "object", additionalProperties: false, required: ["question", "options"], properties: {
          question: {type: "string", minLength: 1, maxLength: QUESTION_MAX},
          options: {type: "array", minItems: 2, maxItems: 3, uniqueItems: true,
            items: {type: "string", minLength: 1, maxLength: OPTION_MAX}},
        },
      }},
    }},
  }};

  function hasFields(value, fields) {
    return value && typeof value === "object" && !Array.isArray(value) &&
      Object.keys(value).length === fields.length && fields.every(key => Object.hasOwn(value, key));
  }
  function validText(value, max) {
    return typeof value === "string" && value.length <= max && /[^\s\p{Cf}\p{Cc}]/u.test(value);
  }
  function validate(args) {
    if (!hasFields(args, ["questions"]) || !Array.isArray(args.questions) ||
        args.questions.length < 1 || args.questions.length > 3)
      throw new Error("questions に1〜3問をまとめてください。");
    const questions = Array.from(args.questions, item => {
      if (!hasFields(item, ["question", "options"]) || !validText(item.question, QUESTION_MAX))
        throw new Error("各 question には200文字以内の質問文を指定してください。");
      if (!Array.isArray(item.options) || item.options.length < 2 || item.options.length > 3 ||
          !Array.from(item.options).every(value => validText(value, OPTION_MAX)))
        throw new Error("各 options には80文字以内の選択肢を2〜3個指定してください。");
      const options = item.options.map(value => value.trim());
      if (new Set(options).size !== options.length) throw new Error("同じ選択肢が重複しています。");
      return {question: item.question.trim(), options};
    });
    if (new Set(questions.map(item => item.question)).size !== questions.length)
      throw new Error("同じ質問が重複しています。");
    return {questions};
  }

  // Keep unfinished input off the serializable tool arguments. Reopening a chat
  // mounts the same pending spec again and retires the old event handlers.
  const drafts = new WeakMap();
  function render(host, spec, {onSubmit, onCancel, answer}) {
    const {questions} = validate(spec);
    function node(tag, className, text) {
      const el = host.ownerDocument.createElement(tag);
      if (className) el.className = className;
      if (text != null) el.textContent = text;
      return el;
    }
    if (answer != null || typeof onSubmit !== "function" || typeof onCancel !== "function") {
      drafts.delete(spec);
      const history = node("div", "ask-user ask-user--answered");
      if (!Array.isArray(answer?.answers) || answer.answers.length !== questions.length ||
          !questions.every(({question}, i) => answer.answers[i]?.question === question &&
            validText(answer.answers[i].answer, ANSWER_MAX))) {
        history.textContent = "回答を表示できません。";
      } else {
        const list = node("dl", "ask-user__results");
        for (const row of answer.answers) list.append(node("dt", "", row.question), node("dd", "", row.answer));
        history.append(node("span", "ask-user__title", "回答済み"), list);
      }
      host.replaceChildren(history);
      return;
    }

    const rows = drafts.get(spec)?.rows || questions.map(() => ({choice: -1, text: ""}));
    const draft = {rows};
    drafts.set(spec, draft);
    const active = () => drafts.get(spec) === draft;
    const form = node("form", "ask-user");
    form.setAttribute("aria-label", "回答をお願いします");
    form.autocomplete = "off";
    const header = node("div", "ask-user__head");
    const progress = node("span", "ask-user__progress");
    progress.setAttribute("role", "status");
    header.append(node("span", "ask-user__title", "回答をお願いします"), progress);
    form.append(header);
    const actions = node("div", "ask-user__actions");
    const cancel = node("button", "st-btn st-btn--secondary", "キャンセル");
    const submit = node("button", "st-btn st-btn--primary", "回答を送信");
    cancel.type = "button";
    submit.type = "submit";
    actions.append(cancel, submit);
    function response({options}, i) {
      const {choice, text} = rows[i];
      if (choice === options.length) return validText(text, ANSWER_MAX) ? text.trim() : "";
      return options[choice] || "";
    }
    function update() {
      const count = questions.filter(response).length;
      const value = "回答済み " + count + " / " + questions.length;
      if (progress.textContent !== value) progress.textContent = value;
      submit.disabled = count !== questions.length;
    }
    questions.forEach(({question, options}, i) => {
      const row = rows[i];
      const field = node("fieldset", "ask-user__field");
      const legend = node("legend", "ask-user__question");
      if (questions.length > 1) legend.append(node("span", "ask-user__number", String(i + 1)));
      legend.append(node("span", "", question));
      const choices = node("div", "ask-user__choices");
      const text = node("textarea", "ask-user__text st-input");
      text.rows = 2;
      text.maxLength = ANSWER_MAX;
      text.placeholder = "回答を入力（500文字以内）";
      text.setAttribute("aria-label", question + "（自由記述）");
      text.hidden = row.choice !== options.length;
      text.value = row.text;
      text.oninput = () => {
        if (!active()) return;
        row.text = text.value;
        update();
      };
      [...options, "その他（自由記述）"].forEach((value, index) => {
        const label = node("label", "ask-user__choice");
        const radio = node("input");
        radio.type = "radio";
        radio.name = "question-" + i;
        radio.checked = row.choice === index;
        radio.onchange = () => {
          if (!active() || !radio.checked) return;
          row.choice = index;
          text.hidden = index !== options.length;
          update();
        };
        label.append(radio, node("span", "", value));
        choices.append(label);
      });
      field.append(legend, choices, text);
      form.append(field);
    });
    function finish() {
      drafts.delete(spec);
      for (const control of form.elements) control.disabled = true;
    }
    form.onsubmit = event => {
      event.preventDefault();
      if (!active() || submit.disabled) return;
      const answers = questions.map((item, i) => ({question: item.question, answer: response(item, i)}));
      finish();
      onSubmit({answers});
    };
    cancel.onclick = () => {
      if (!active()) return;
      finish();
      onCancel();
    };
    update();
    form.append(actions);
    host.replaceChildren(form);
  }

  const api = {definition, validate, render};
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.StrataAskUser = api;
})(typeof window === "undefined" ? globalThis : window);
