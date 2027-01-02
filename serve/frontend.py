"""serve/frontend.py - plan v0.3 P8: the request/response layer between API clients and the engine.

Everything here is text: no model, no GPU. The engine consumes token ids and produces text deltas; this module

  * normalizes OpenAI Chat Completions and Anthropic Messages requests into the chat template's message form,
  * renders the model's own Jinja chat template with its thinking and tool-call options,
  * parses the streamed output incrementally into reasoning (`<think>...</think>`), content and tool calls in
    the template's XML form (`<tool_call><function=NAME><parameter=P>VALUE</parameter>...</function></tool_call>`),
    never emitting a partial tag to the client.

Design note: plan v0.3 describes a single C++ process. The frontend is Python first because the template is Jinja
and the formats change often; the engine boundary is token ids in, text deltas out, which keeps a later C++ port
(or a pybind wrapper) a local change.
"""
from __future__ import annotations

import ast
import datetime
import functools
import json
import logging
import math
import os
import re
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import jinja2
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment

LOGGER = logging.getLogger(__name__)


class GenerationExtension(Extension):
    """Render transformers' assistant-training markers as ordinary blocks."""
    tags = {"generation"}

    def parse(self, parser):
        token = next(parser.stream)
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return jinja2.nodes.Scope(body).set_lineno(token.lineno)


# ------------------------------------------------------------------------------------------------ template
class TemplateRequestError(jinja2.exceptions.TemplateError, ValueError):
    """The template refused the request's messages (e.g. "No user query found in messages."): a ValueError, so the
    client gets a 400 with the template's message instead of a dropped connection (#365)."""


def _clover_vision_template(source: str) -> str:
    """Restore image placeholders in the known Clover template, retaining its tokenizer and conversation rules.

    An unknown/custom template fails closed rather than silently changing how it
    renders thinking, tools or the generation prefix. No tokenizer file is edited.
    """
    text_branch = "{%- if item.type == 'text' and 'text' in item %}"
    if source.count(text_branch) != 1 or "This model accepts text content only." not in source:
        raise ValueError("the Clover Vision adapter requires Clover's original text-only chat template")
    image_branch = ("{%- if item.type == 'image' %}\n"
                    "                {{- '<|vision_start|><|image_pad|><|vision_end|>' }}\n"
                    "            {%- elif item.type == 'text' and 'text' in item %}")
    return source.replace(text_branch, image_branch, 1)


class ChatTemplate:
    """The model's chat template, rendered with the same Jinja settings as transformers' apply_chat_template."""

    def __init__(self, path: str | Path, *, clover_vision: bool = False):
        def raise_exception(message):
            raise TemplateRequestError(message)

        def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
            return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                            extensions=["jinja2.ext.loopcontrols", GenerationExtension])
        env.filters["tojson"] = tojson
        env.globals["raise_exception"] = raise_exception
        env.globals["strftime_now"] = lambda fmt: datetime.datetime.now().strftime(fmt)   # as transformers gives it
        self.source = Path(path).read_text(encoding="utf-8")
        self.clover_vision = clover_vision
        if clover_vision:
            self.source = _clover_vision_template(self.source)
        self.call_format = ("inkling2" if "<|content_invoke_tool_json|>" in self.source else
                            "lfm2" if "<|tool_call_start|>" in self.source else
                            "gemma" if "<|turn>" in self.source else "function")
        self.template = env.from_string(self.source)
        self.caps = self._detect_caps()

    def render(self, messages: list[dict], tools: list[dict] | None = None, add_generation_prompt: bool = True,
               **kwargs) -> str:
        if self.clover_vision and any(
                m.get("role") in ("system", "developer") and _has_image(m.get("content")) for m in messages):
            raise TemplateRequestError("System message cannot contain images.")
        # Do not use completed empty assistant turns as examples for the next reply. Keep the final message.
        # (#843.  STRATA_KEEP_EMPTY_TURNS=1 renders them as before.)
        messages = [m for i, m in enumerate(messages)
                    if i == len(messages) - 1 or os.environ.get("STRATA_KEEP_EMPTY_TURNS") == "1" or not (isinstance(m, dict) and m.get("role") == "assistant"
                                                      and not _text_of(m.get("content")).strip()
                                                      and not _has_image(m.get("content")) and not m.get("tool_calls"))]
        if self.call_format == "lfm2":
            messages = [{**m, "thinking": m["reasoning_content"]}
                        if "reasoning_content" in m and "thinking" not in m else m for m in messages]
        elif self.call_format == "gemma":
            if not messages:
                raise ValueError("No messages provided")
            messages = _answers_in_call_order(messages)
            tools = [{"type": "function", "function": t} if "function" not in t else t for t in tools or []] or None
        elif self.call_format == "inkling2":
            from serve import inkling_dialect
            kwargs = inkling_dialect.template_kwargs(kwargs)
            messages = inkling_dialect.prepare_messages(_answers_in_call_order(messages), has_tools=bool(tools),
                                                         thinking=kwargs["enable_thinking"])
        elif self.call_format == "function" and "<tool_response>" in self.source:
            # Native Qwen-family responses carry neither the call ID nor its
            # name in the rendered envelope, so parallel results pair by order.
            # Unrelated custom templates retain their original message order.
            messages = _answers_in_call_order(messages)
        prompt = self.template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                                      **kwargs)
        if self.call_format == "inkling2":
            prompt = inkling_dialect.finish_prompt(prompt, has_tools=bool(tools),
                                                   thinking=kwargs["enable_thinking"], forced=not add_generation_prompt)
        return prompt

    def _detect_caps(self) -> dict[str, bool]:
        """llama.cpp's capability names, checked at load time against this template and Strata's tool-call format.
        These are rendering hints, not a guarantee that the model will follow a request."""
        def render(messages, tools=None):
            try:
                return self.render(messages, tools=tools)
            except Exception as exc:                # noqa: BLE001 - a hint only: never stop the server for a probe
                # A template may reject a role or feature (a custom one may fail in any way): the feature is off,
                # discovery still answers for the others, and the start-up goes on.
                LOGGER.debug("chat template capability probe failed: %s", exc, exc_info=True)
                return ""

        user = {"role": "user", "content": "strata_caps_user"}
        tools = [{"name": f"strata_caps_call_{i}", "description": "strata_caps_description",
                  "parameters": {"type": "object", "properties": {"arg": {"type": "string"}}}}
                 for i in range(2)]
        tool_prompt = render([user], tools)

        def calls_supported(count):
            calls = [{"name": f"strata_caps_call_{i}", "arguments": {"arg": f"strata_caps_arg_{i}"}}
                     for i in range(count)]
            messages = [user, {"role": "assistant", "content": "",
                               "tool_calls": [{"function": call, "id": f"caps_{i}"} for i, call in enumerate(calls)]}]
            replies = [f"strata_caps_result_{i}" for i in range(count)]
            messages += [{"role": "tool", "content": reply, "tool_call_id": f"caps_{i}"}
                         for i, reply in enumerate(replies)] + [user]
            prompt = render(messages, tools)
            # Instructions include example XML and literal tag names, which are not model output. Parse only
            # complete calls to our probe functions, using the same body parser as OutputParser.
            try:
                if self.call_format == "lfm2":
                    bodies = re.findall(r"<\|tool_call_start\|>(.*?)<\|tool_call_end\|>", prompt, re.S)
                    parsed = [call for body in bodies for call in parse_lfm2_tool_calls(body)]
                elif self.call_format == "gemma":
                    bodies = re.findall(r"<\|tool_call>(.*?)<tool_call\|>", prompt, re.S)
                    parsed = [parse_gemma_tool_call(body) for body in bodies]
                elif self.call_format == "inkling2":
                    bodies = re.findall(r"<\|content_invoke_tool_json\|>(.*?)<\|end_message\|>", prompt, re.S)
                    schemas = {tool["name"]: tool for tool in tools}
                    parsed = [call for body in bodies if (call := json_tool_call(body, schemas)) is not None]
                else:
                    bodies = re.findall(r"<tool_call>\s*(<function=strata_caps_call_\d+>.*?</function>)\s*</tool_call>",
                                        prompt, re.S)
                    parsed = [parse_tool_call(body) for body in bodies]
            except ValueError:
                return False
            return [{"name": call.name, "arguments": call.arguments} for call in parsed] == calls \
                and all(reply in prompt for reply in replies)

        history = [user, {"role": "assistant", "content": "strata_caps_answer",
                          "reasoning_content": "strata_caps_reasoning"}, user]
        tool_markers = () if self.call_format in ("lfm2", "gemma", "inkling2") else ("<tool_call>", "<function=")
        reasoning_prompt = self.render(history, preserve_thinking=True) if self.call_format == "lfm2" else render(history)
        return {"supports_tools": all(s in tool_prompt for s in
                                      ("strata_caps_call_0", "strata_caps_description", *tool_markers)),
                "supports_tool_calls": calls_supported(1),
                "supports_system_role": "strata_caps_system" in render(
                    [{"role": "system", "content": "strata_caps_system"}, user]),
                "supports_parallel_tool_calls": calls_supported(2),
                "supports_preserve_reasoning": "strata_caps_reasoning" in reasoning_prompt}


# ------------------------------------------------------------------------------------------------ requests
# The content-part types the readers take as text (a part with no type that has a "text" field reads as text too)
TEXT_PARTS = ("text", "input_text", None)


def _text_of(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") in
                   TEXT_PARTS)


IMAGE_PARTS = ("image_url", "input_image", "image")

# Thinking levels.  The model's template knows low, medium and xhigh (its default; "high" means xhigh), and
# enable_thinking=false for none.  Clients spell these many ways; everything maps onto those four.
EFFORT = {"none": None, "off": None, "minimal": None, "disabled": None, "false": None,
          "low": "low", "medium": "medium", "high": "xhigh", "xhigh": "xhigh", "max": "xhigh", "maximum": "xhigh"}


def effort_kwargs(value, *, inkling2: bool = False) -> dict:
    """A reasoning effort as given by a client -> the template's kwargs.  Unknown values are a 400, not a crash."""
    if value is None or value == "":
        return {}
    if value is False:
        return {"enable_thinking": False}
    if inkling2:
        from serve.inkling_dialect import normalize_effort
        level = normalize_effort(value)
        return {"enable_thinking": False} if level == "none" else {"reasoning_effort": level}
    key = str(value).strip().lower()
    if key not in EFFORT:
        raise ValueError(f"unknown reasoning effort {value!r}: use none, low, medium or high")
    level = EFFORT[key]
    return {"enable_thinking": False} if level is None else {"reasoning_effort": level}


def budget_effort(tokens) -> dict:
    """Anthropic's thinking budget (budget_tokens) -> a level: under 2K low, under 8K medium, else high."""
    try:
        n = int(tokens)
    except (TypeError, ValueError):
        return {}
    return {"reasoning_effort": "low" if n < 2048 else "medium" if n < 8192 else "xhigh"}


def _has_image(content) -> bool:
    return isinstance(content, list) and any(isinstance(p, dict) and p.get("type") in IMAGE_PARTS for p in content)


def _image_source(part: dict) -> str:
    """An image part's source as one string: a data: URL, an http(s) URL or a local file path.
    OpenAI: {"type": "image_url", "image_url": {"url": ...}} (or "image_url": "..."), Responses-style
    {"type": "input_image", "image_url": ...}; Anthropic: {"type": "image", "source": {"type": "base64",
    "media_type": ..., "data": ...}} or {"source": {"type": "url", "url": ...}}."""
    if part.get("type") == "image":
        src = part.get("source") or {}
        if src.get("type") == "base64":
            return f"data:{src.get('media_type', 'image/png')};base64,{src.get('data', '')}"
        return src.get("url") or src.get("path") or ""
    url = part.get("image_url")
    if isinstance(url, dict):
        url = url.get("url")
    return url or ""


def _parts_of(content):
    """Message content for the template: a string when there is no image (unchanged behaviour), otherwise the
    template's list form - text items and image items, in order - whose image items carry their source."""
    if not _has_image(content):
        return _text_of(content)
    items = []
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") in IMAGE_PARTS:
            items.append({"type": "image", "source": _image_source(part)})
        elif part.get("type") in TEXT_PARTS and "text" in part:
            items.append({"type": "text", "text": part.get("text", "")})
    return items


# The blocks a messages request may carry: text, the image parts, thinking, tool_use and tool_result.
# redacted_thinking is allowed only to be dropped without an error: another server's encrypted reasoning, which
# carries nothing this server can read - the same reason responses.py's _reasoning_text gives for another server's
# encrypted_content.
ANTHROPIC_BLOCKS = ("text",) + IMAGE_PARTS + ("thinking", "tool_use", "tool_result", "redacted_thinking")


def _check_parts(content, path: str, kinds, *, reject_video=False):
    """A request's content parts (on chat) or content blocks (on messages), looked at while the request is converted.
    Qwen4 explicitly rejects video_url so the answer cannot silently omit the video. Other unsupported parts
    (files, audio, documents, Anthropic's tool_reference, search_result or server_tool_use blocks, etc.)
    are omitted with a debug line: real clients (Claude Code, Codex, opencode, Cline, Continue, Open WebUI) send such parts
    next to text the model can answer from, so refusing them would break requests that work.  A "refusal" part is read
    as its text, as /v1/responses does.  Content that is not a list, and a part that is not an object, passes through
    unchanged."""
    if not isinstance(content, list):
        return content
    out = content
    for j, part in enumerate(content):
        if not isinstance(part, dict):
            continue
        kind = part.get("type")
        if kind == "refusal":
            if out is content:
                out = list(content)
            out[j] = {"type": "text", "text": part.get("refusal") or ""}
        elif reject_video and kind == "video_url":
            raise ValueError(f"{path}[{j}]: Qwen4 は動画（video_url）に対応していません。"
                             "画像入力を有効にし、必要な場面を静止画（image_url）で送信してください。")
        elif kind not in kinds:
            LOGGER.debug("%s[%d].type: content part of type %r is not read by this server; left out of the prompt",
                         path, j, kind)
    return out


def images_of(messages: list[dict]) -> list[str]:
    """The image sources of the rendered conversation, in prompt order (the template renders one
    <|vision_start|><|image_pad|><|vision_end|> per image item, message by message)."""
    return [item["source"] for m in messages if isinstance(m.get("content"), list)
            for item in m["content"] if item.get("type") == "image"]


# #537: a literal <think> / </think> inside a message's text is plain text, not the model's reasoning markers.  The
# tokenizer matches those two strings as their special tokens everywhere (GGUF token type 4, as llama.cpp does), so
# a user quoting "</think>" used to hand the model a real end-of-reasoning token.  Before the template is rendered
# they are swapped for these private-use characters, and the server encodes the spans they mark as ordinary text.
THINK_TAGS = {"<think>": "\U000F0E01", "</think>": "\U000F0E02"}
# #554: the vision markers the same way.  They are special tokens only where the template writes them for an image
# item; the same strings in a message's text (an agent reading chat_template.jinja, a tool result quoting it) became
# the same special ids, so text with <|vision_start|><|image_pad|> before a picture took that picture's embeddings
VISION_TAGS = {"<|vision_start|>": "\U000F0E03", "<|image_pad|>": "\U000F0E04", "<|vision_end|>": "\U000F0E05",
               "<|video_pad|>": "\U000F0E06", "<|image|>": "\U000F0E0B", "<|image>": "\U000F0E0C",
               "<image|>": "\U000F0E0D"}
# #2026: `</tool_call>` the same way.  A user asking for the string verbatim handed the model the real end-of-call token
# (type 4, matched everywhere); it copied that token into its answer and the reply came back empty.  An assistant
# message keeps its own: a client replaying the model's raw call text sends the tokens the model wrote.
# 0.1.44: `<tool_call>`, `<tool_response>` and `</tool_response>` are type 4 too (ids 248058, 248066, 248070), so a quoted
# one handed the model the real call / tool-result marker in the same way (found by 47Hunter47 in #2026).  The template
# writes the tool-result markers around a tool message itself; only the text inside a message is marked.
TOOL_LITERAL_TAGS = {"</tool_call>": "\U000F0E07", "<tool_call>": "\U000F0E08", "<tool_response>": "\U000F0E09",
                     "</tool_response>": "\U000F0E0A"}
LITERAL_TAGS = {**THINK_TAGS, **VISION_TAGS, **TOOL_LITERAL_TAGS}
THINK_MARKS = {v: k for k, v in LITERAL_TAGS.items()}
CONTROL_MARK0 = 0xF0E10      # the control tokens' marks start here, clear of the two sets above


def literal_tags(controls) -> dict[str, str]:
    """LITERAL_TAGS plus a mark for each control token's text (`controls`: the tokenizer's CONTROL literals,
    <|im_start|>, <|im_end|>, <|endoftext|>, ...).  The rendered prompt is encoded with those literals parsed, so one
    written inside a message - a file an agent reads, a pasted chat template - opened or ended a turn there.  Longest
    first, as the tokenizer matches them: a literal inside a longer one is not marked before it."""
    tags = {**LITERAL_TAGS, **{c: chr(CONTROL_MARK0 + k) for k, c in enumerate(c for c in controls
                                                                                if c not in LITERAL_TAGS)}}
    return dict(sorted(tags.items(), key=lambda t: -len(t[0])))


@functools.lru_cache(maxsize=32)
def _literal_pattern(keys: tuple[str, ...]) -> re.Pattern:
    """Compile only the model's literals, never the conversation (Strata #11052, #11651)."""
    if not keys:
        return re.compile(r"(?!)")
    if all(len(key) == 1 for key in keys):
        # The private-use marks form short ranges. Listing each supplementary
        # character separately costs a comparison per mark per prompt character.
        ranges = []
        for char in sorted(keys):
            if ranges and ord(char) == ord(ranges[-1][1]) + 1:
                ranges[-1] = (ranges[-1][0], char)
            else:
                ranges.append((char, char))
        return re.compile("[" + "".join(re.escape(a) + "-" + re.escape(b) for a, b in ranges) + "]")
    return re.compile("|".join(map(re.escape, keys)))


@functools.lru_cache(maxsize=32)
def _replacement_pattern(items: tuple[tuple[str, str], ...]) -> re.Pattern | None:
    # Whole <...> tags cannot overlap, and their single-character marks must
    # never create a new match. Keep ordered replacement for custom vocabularies.
    marks = {mark for _, mark in items}
    if (all(len(mark) == 1 for mark in marks)
            and all(re.fullmatch(r"<[^<>]+>", tag) and marks.isdisjoint(tag) for tag, _ in items)):
        return _literal_pattern(tuple(tag for tag, _ in items))
    return None


def _mark(text: str, tags: dict[str, str] = LITERAL_TAGS) -> str:
    pattern = _replacement_pattern(tuple(tags.items()))
    if pattern is not None:
        return pattern.sub(lambda match: tags[match[0]], text)
    for tag, mark in tags.items():
        text = text.replace(tag, mark)
    return text


def _mark_deep(v, tags: dict[str, str] = LITERAL_TAGS):
    if isinstance(v, str):
        return _mark(v, tags)
    if isinstance(v, dict):
        return {k: _mark_deep(x, tags) for k, x in v.items()}
    if isinstance(v, list):
        return [_mark_deep(x, tags) for x in v]
    return v


def _has_tag(v, tags: dict[str, str] = LITERAL_TAGS, pattern: re.Pattern | None = None) -> bool:
    if pattern is None:
        pattern = _literal_pattern(tuple(tags))
    if isinstance(v, str):
        return pattern.search(v) is not None
    if isinstance(v, dict):
        return any(_has_tag(x, tags, pattern) for x in v.values())
    if isinstance(v, list):
        return any(_has_tag(x, tags, pattern) for x in v)
    return False


_TOOL_RESULT_OPEN, _TOOL_RESULT_CLOSE = "<tool_response>", "</tool_response>"


def _keep_tool_result_wrap(content, tags: dict[str, str]):
    """A user message whose whole text is <tool_response>...</tool_response> (a client that formats a tool result the way
    the template does for a tool message) keeps that outer pair as the markers - the template tells such a turn from a
    real question by exactly that pair - and only the text inside is marked.  None: not such a message."""
    o, c = _TOOL_RESULT_OPEN, _TOOL_RESULT_CLOSE

    def wrap(text: str, first: bool, last: bool) -> str:
        i = text.index(o) + len(o) if first else 0
        j = text.rindex(c) if last else len(text)
        head = _mark(text[:i - len(o)], tags) + o if first else ""
        tail = c + _mark(text[j + len(c):], tags) if last else ""
        return head + _mark(text[i:j], tags) + tail

    if isinstance(content, str):
        body = content.strip()
        if len(body) >= len(o) + len(c) and body.startswith(o) and body.endswith(c):
            return wrap(content, True, True)
        return None
    if not (isinstance(content, list) and content and all(isinstance(x, dict) and "text" in x for x in content)):
        return None
    texts = [x["text"] for x in content]
    if not all(isinstance(t, str) for t in texts):
        return None
    body = "".join(texts).strip()
    if not (len(body) >= len(o) + len(c) and body.startswith(o) and body.endswith(c)):
        return None
    if not (texts[0].lstrip().startswith(o) and texts[-1].rstrip().endswith(c)):
        return None          # the pair is split across parts: mark it all, as before
    if len(content) == 1:
        return [{**content[0], "text": wrap(texts[0], True, True)}]
    return ([{**content[0], "text": wrap(texts[0], True, False)}] +
            [_mark_deep(x, tags) for x in content[1:-1]] +
            [{**content[-1], "text": wrap(texts[-1], False, True)}])


def mark_think_literals(messages: list[dict], tools: list[dict] | None, tags: dict[str, str] = LITERAL_TAGS):
    """#537: (messages, tools) with every literal <think> / </think> (#554: and vision marker) in their text swapped for
    LITERAL_TAGS' marks (or `tags`': literal_tags() adds the control tokens' texts), and
    whether there was one (None: no change, the same objects back - a prompt without them renders as it always did).
    An assistant message whose content opens with a whole <think>...</think> block (clients that send the reasoning
    inline) keeps that one block as the model's markers, as before."""
    if not _has_tag(messages, tags) and not _has_tag(tools, tags):
        return messages, tools, False
    out = []
    own = {t: v for t, v in tags.items() if t not in TOOL_LITERAL_TAGS}     # what an assistant message keeps as written
    for m in messages:
        m = dict(m)
        content = m.get("content")
        mine = own if m.get("role") == "assistant" else tags
        for k, v in m.items():
            if k != "role":
                m[k] = _mark_deep(v, mine)
        if m.get("role") == "user":
            kept = _keep_tool_result_wrap(content, tags)
            if kept is not None:
                m["content"] = kept
        if m.get("role") == "assistant" and isinstance(content, str) and content.lstrip().startswith("<think>") \
                and "</think>" in content:
            i, j = content.index("<think>") + len("<think>"), content.index("</think>")
            m["content"] = (content[:i] + _mark(content[i:j], own) + "</think>" +
                            _mark(content[j + len("</think>"):], own))
        out.append(m)
    return out, _mark_deep(tools, tags), True


def unmark_think_literals(prompt: str, tags: dict[str, str] = LITERAL_TAGS) -> tuple[str, list[tuple[int, int]]]:
    """The rendered prompt with THINK_TAGS' marks turned back into the tags' text, and the (start, end) spans of those
    tags in it: the server encodes them as ordinary text (the tokenizer's encode_plain_spans)."""
    marks = THINK_MARKS if tags is LITERAL_TAGS else {v: k for k, v in tags.items()}
    mark_re = _literal_pattern(tuple(marks))
    out, spans, pos, n = [], [], 0, 0
    for m in mark_re.finditer(prompt):
        out.append(prompt[pos:m.start()])
        n += m.start() - pos
        tag = marks[m.group(0)]
        out.append(tag)
        spans.append((n, n + len(tag)))
        n += len(tag)
        pos = m.end()
    out.append(prompt[pos:])
    return "".join(out), spans


# Config "env_to_user" (opt-in): opencode writes its <env> block (working directory, today's date) near the START of
# the system message, before ~40K characters of instructions and tool definitions that are the same in every session.
# The prefix cache only reuses a prompt's start, so a new folder or a new day read all of it again (~14K tokens, 8-11 s).
# Moved to the front of the first user message, the system turn (and the tools the template writes into it) is the same
# for every session and the disk prefix cache restores it.  The model still sees the same lines, one turn later.
ENV_TO_USER = False
_ENV_BLOCK = re.compile(r"(?:[^\n]*environment you are running in:\n)?<env>\n.*?\n</env>\n?", re.S)


def _env_to_user(messages: list[dict]) -> list[dict]:
    if not ENV_TO_USER or not messages or messages[0].get("role") != "system":
        return messages
    sys_text = messages[0].get("content")
    if not isinstance(sys_text, str):
        return messages
    m = _ENV_BLOCK.search(sys_text)
    if m is None:
        return messages
    for i in range(1, len(messages)):
        if messages[i].get("role") != "user":
            continue
        block = m.group(0).rstrip("\n")
        c = messages[i].get("content")
        if isinstance(c, str):
            nc = block + "\n\n" + c
        elif isinstance(c, list):
            nc = [{"type": "text", "text": block + "\n\n"}] + c
        else:
            return messages
        out = list(messages)
        out[0] = dict(messages[0], content=sys_text[:m.start()] + sys_text[m.end():])
        out[i] = dict(messages[i], content=nc)
        return out
    return messages


def _late_system_to_user(messages: list[dict]) -> list[dict]:
    """The chat template takes a system message only at the start ("System message must be at the beginning").
    Clients also send them mid-conversation - Claude Code's hook context as {"role": "system"} after the first user
    turn, some OpenAI clients a late "developer" message (issue #56) - so those become user messages, in place:
    merging them into the first one would change the prompt's start and cost the conversation cache every turn."""
    return [dict(m, role="user") if m.get("role") == "system" and i > 0 else m for i, m in enumerate(messages)]


def _object_list(value, name: str) -> list[dict]:
    """#460: a request's "messages" (or a message's "tool_calls") as a list of objects.  Some clients send the array
    double-encoded, as a JSON string, which used to be iterated character by character and crashed on m.get: such a
    string is decoded.  Anything that is still not a list of objects is a ValueError, which the server answers with
    a 400 naming the field.  None (or no field) is an empty list, as a missing field always was."""
    if value is None:
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            raise ValueError(f"{name} must be a list of objects (a string was sent that is not JSON)") from None
    if not isinstance(value, list) or not all(isinstance(m, dict) for m in value):
        raise ValueError(f"{name} must be a list of objects")
    return value


_TOOL_ORDERS: "OrderedDict[frozenset, tuple]" = OrderedDict()   # a set of tool names -> the order it first came in
_TOOL_ORDERS_LOCK = threading.Lock()
_TOOL_ORDERS_MAX = 64


def _stable_tool_order(tools: list[dict], name_of) -> list[dict]:
    """The same set of tools comes back in the order it was first seen.  Clients send their tools in the order their
    MCP servers finished registering, which can differ from one request (or one client restart) to the next, and the
    template renders the tool list before the system prompt: one swap moves the shared prefix back thousands of
    tokens and the whole conversation is read again (opencode issue 23571).  A request's first sight of a tool set
    is untouched (so its prompt is byte for byte what the client sent); later requests with the same names in
    another order are put back in that first order.  Duplicate names, or a single tool: left as sent."""
    if len(tools) < 2:
        return tools
    names = [name_of(t) for t in tools]
    if len(set(names)) != len(names):
        return tools
    key = frozenset(names)
    with _TOOL_ORDERS_LOCK:
        order = _TOOL_ORDERS.get(key)
        if order is None:
            _TOOL_ORDERS[key] = tuple(names)
            while len(_TOOL_ORDERS) > _TOOL_ORDERS_MAX:
                _TOOL_ORDERS.popitem(last=False)
            return tools
        _TOOL_ORDERS.move_to_end(key)
    pos = {n: k for k, n in enumerate(order)}
    return sorted(tools, key=lambda t: pos[name_of(t)])


def check_tool_schema(schema, field: str) -> None:
    """Check the part read by the argument decoders before starting a stream."""
    if schema is None:
        return
    if not isinstance(schema, dict):
        raise ValueError(f'{field} must be an object (the JSON schema of its parameters), not {type(schema).__name__}')
    props = schema.get("properties", {})
    if not isinstance(props, dict):
        raise ValueError(f"{field}.properties must be an object")
    for name, spec in props.items():
        if not isinstance(spec, (dict, bool)):
            raise ValueError(f"{field}.properties[{name!r}] must be an object or a boolean")


def _tool_list(value, wrapper: str | None) -> list[dict]:
    """#592: a request's "tools" as a list of tool objects, each with a name - in the OpenAI shape
    {"type": "function", "function": {"name": ...}} (`wrapper` "function"; a bare {"name": ...} is still taken), or
    in the Anthropic shape {"name": ...} (`wrapper` None).  A value that is not (a string such as "auto", a list of
    names, an object without a name) is a ValueError - a 400 naming the field - where it used to take the request
    thread down with no reply at all.  No value (or an empty one) is no tools, as always.  A tool's schema -
    "parameters" in the OpenAI shape, "input_schema" in the Anthropic one - is an object when it is there, for the
    same reason: a string or a list passed and raised later instead, on the model's first call of that tool."""
    if not value:
        return []
    shape = ('{"type": "function", "function": {"name": ..., "parameters": {...}}}' if wrapper else
             '{"name": ..., "input_schema": {...}}')
    try:
        tools = _object_list(value, "tools")
    except ValueError:
        raise ValueError(f"tools must be a list of tool objects, each {shape}") from None
    key = "parameters" if wrapper else "input_schema"
    for i, t in enumerate(tools):
        fn = t.get(wrapper, t) if wrapper and t.get("type") == wrapper else t
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
            raise ValueError(f"tools[{i}] has no name: each tool must be {shape}")
        check_tool_schema(fn.get(key), f'tools[{i}] ({fn["name"]}): "{key}"')
    return _stable_tool_order(tools, lambda t: (t.get(wrapper, t) if wrapper and t.get("type") == wrapper else t)["name"])


def _answers_in_call_order(messages: list[dict]) -> list[dict]:
    """Match complete, unambiguous tool-result runs to their preceding calls.

    Gemma and Qwen's native envelopes omit IDs. Completion order can differ
    from call order; histories without a full one-to-one ID match stay intact.
    """
    out, i = [], 0
    while i < len(messages):
        previous = messages[i]
        out.append(previous)
        ids = [c.get("id") for c in previous.get("tool_calls") or []]
        i += 1
        end = i
        while end < len(messages) and messages[end].get("role") == "tool":
            end += 1
        run = messages[i:end]
        named = [t.get("tool_call_id") for t in run]
        if (previous.get("role") == "assistant" and len(run) > 1 and len(run) == len(ids)
                and all(isinstance(value, str) and value for value in ids + named)
                and len(set(ids)) == len(ids) and len(set(named)) == len(named) and set(named) == set(ids)):
            order = {call_id: index for index, call_id in enumerate(ids)}
            run = sorted(run, key=lambda t: order[t["tool_call_id"]])
        out += run
        i = end
    return out


def tool_arguments(raw) -> dict:
    """A call's arguments from a client's history -> the mapping the template renders (both APIs).  A JSON object
    (as text or already parsed) is used as it is; empty is {}; anything else (cut-off or malformed JSON, a list, a
    number) is kept as text under "arguments" instead of refusing the whole conversation (#510)."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            value = json.loads(raw)
        except ValueError:
            return {"arguments": raw}
        return value if isinstance(value, dict) else {"arguments": raw}
    return {"arguments": json.dumps(raw, ensure_ascii=False)}


def openai_to_messages(req: dict, *, inkling2: bool = False,
                       qwen4: bool = False) -> tuple[list[dict], list[dict] | None, dict]:
    """OpenAI Chat Completions -> (template messages, template tools, template kwargs)."""
    messages = []
    for i, m in enumerate(_object_list(req.get("messages"), "messages")):
        role = m.get("role")
        if role == "developer":
            role = "system"
        # an image is read in a user, tool or assistant message; the system prompt takes text only, as _text_of reads
        images = role in ("user", "tool", "assistant")
        content = _check_parts(m.get("content"), f"messages[{i}].content",
                               TEXT_PARTS + IMAGE_PARTS if images else TEXT_PARTS, reject_video=qwen4)
        out = {"role": role, "content": _parts_of(content) if images else _text_of(content)}
        if m.get("reasoning_content"):
            out["reasoning_content"] = m["reasoning_content"]
        if m.get("tool_calls"):
            calls = []
            for c in _object_list(m["tool_calls"], "tool_calls"):
                fn = c.get("function", c)
                if not isinstance(fn, dict):
                    raise ValueError("tool_calls must be a list of objects (each with a \"function\" object)")
                calls.append({"function": {"name": fn.get("name"), "arguments": tool_arguments(fn.get("arguments"))},
                              **({"id": c["id"]} if c.get("id") else {})})
            out["tool_calls"] = calls
        if role == "tool" and m.get("tool_call_id"):
            out["tool_call_id"] = m["tool_call_id"]
        messages.append(out)
    tools = [t.get("function", t) if t.get("type") == "function" else t
             for t in _tool_list(req.get("tools"), "function")] or None
    kwargs = {}
    # OpenAI Chat Completions: "reasoning_effort"; Responses style: "reasoning": {"effort": ...}
    reasoning = req.get("reasoning") if isinstance(req.get("reasoning"), dict) else {}
    given = req.get("reasoning_effort")
    # `false` is a level (thinking off, effort_kwargs): an `or` between the two fields dropped it
    kwargs.update(effort_kwargs(given if given is not None and given != "" else reasoning.get("effort"), inkling2=inkling2))
    # the vLLM / llama.cpp convention: {"chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "low"}}
    for k, v in (req.get("chat_template_kwargs") or {}).items():
        if k == "enable_thinking" and not v:
            kwargs = {"enable_thinking": False}
        elif k == "reasoning_effort" and "enable_thinking" not in kwargs:
            kwargs.update(effort_kwargs(v, inkling2=inkling2))
    return _env_to_user(_late_system_to_user(messages)), tools, kwargs


BILLING_HEADER = "x-anthropic-billing-header:"


def pin_billing_stamp(system: str) -> str:
    """Claude Code starts its system prompt with `x-anthropic-billing-header: cc_version=2.1.170.bf4;
    cc_entrypoint=sdk-cli; cch=b145e;`.  cch changes on EVERY request and the version's 4th part on every session, so
    the prompt changed ~22K tokens in (after the tool list) on every turn and the conversation cache could only reuse
    up to its last 16K checkpoint: half of every agent prompt was read again.  Both stamps are pinned to f's, as
    llama.cpp does (ggml-org/llama.cpp#21793); only a header at the very start of the system text is touched, and
    only inside its first 160 characters."""
    if not system.startswith(BILLING_HEADER):
        return system
    s = list(system)
    cch = system.find("cch=", len(BILLING_HEADER))
    if 0 <= cch <= 160:
        v, end = cch + 4, system.find(";", cch + 4)
        if end > v and end - v <= 16:
            s[v:end] = "f" * (end - v)
    cv = system.find("cc_version=")
    if 0 <= cv <= 160:
        v, end = cv + len("cc_version="), system.find(";", cv)
        if v < end and end - v <= 64:
            parts = system[v:end].split(".")
            if len(parts) > 3:
                tail = v + len(".".join(parts[:3])) + 1
                s[tail:end] = "f" * (end - tail)
    return "".join(s)


def anthropic_to_messages(req: dict, think_unasked: bool = True, *, inkling2: bool = False) -> tuple[list[dict], list[dict] | None, dict]:
    """Anthropic Messages -> (template messages, template tools, template kwargs).  `think_unasked`: a request
    without "thinking", an effort or a budget gets the template's default (it thinks), as through 0.1.31; False
    renders it without thinking (#278, the config's "anthropic_thinking": "on_request")."""
    messages = []
    system = req.get("system")
    if system:
        messages.append({"role": "system",
                         "content": pin_billing_stamp(_text_of(_check_parts(system, "system", TEXT_PARTS)))})
    for i, m in enumerate(_object_list(req.get("messages"), "messages")):
        content = _check_parts(m.get("content"), f"messages[{i}].content", ANTHROPIC_BLOCKS)
        if isinstance(content, str):
            messages.append({"role": m["role"], "content": content})
            continue
        if m.get("role") == "user" and _has_image(content) and not any(
                isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
            messages.append({"role": "user", "content": _parts_of(content)})
            continue
        text, reasoning, calls, parts = [], [], [], []
        for j, block in enumerate(content or []):
            kind = block.get("type")
            if kind == "text":
                text.append(block.get("text", ""))
                parts.append(block)
            elif kind in IMAGE_PARTS:
                parts.append(block)
            elif kind == "thinking":
                reasoning.append(block.get("thinking", ""))
            elif kind == "tool_use":
                calls.append({"function": {"name": block.get("name"), "arguments": tool_arguments(block.get("input"))},
                              **({"id": block["id"]} if block.get("id") else {})})
            elif kind == "tool_result":
                # A tool's image (Claude Code's Read of a picture) reaches the encoder like a user's, as the OpenAI
                # path's tool messages already do; a text-only result is one string, as before.
                messages.append({"role": "tool", "content": _parts_of(_check_parts(
                    block.get("content"), f"messages[{i}].content[{j}].content", TEXT_PARTS + IMAGE_PARTS)),
                                 **({"tool_call_id": block["tool_use_id"]} if block.get("tool_use_id") else {})})
        if text or calls or reasoning or parts:
            # an image sent beside tool results stays in this turn instead of being dropped
            out = {"role": m["role"], "content": _parts_of(parts) if _has_image(parts) else "".join(text)}
            if reasoning:
                out["reasoning_content"] = "".join(reasoning)
            if calls:
                out["tool_calls"] = calls
            messages.append(out)
    tools = [{"name": t["name"], "description": t.get("description", ""), "parameters": t.get("input_schema", {})}
             for t in _tool_list(req.get("tools"), None)] or None
    kwargs = {}
    # Anthropic: "thinking": {"type": "disabled"} or {"type": "enabled", "budget_tokens": N};
    # "output_config": {"effort": "low" | "medium" | "high"}
    thinking = req.get("thinking")
    effort = (req.get("output_config") or {}).get("effort") if isinstance(req.get("output_config"), dict) else None
    if isinstance(thinking, dict) and thinking.get("type") == "disabled":
        kwargs["enable_thinking"] = False
    elif effort:
        kwargs.update(effort_kwargs(effort, inkling2=inkling2))
    elif isinstance(thinking, dict) and thinking.get("budget_tokens"):
        kwargs.update(budget_effort(thinking["budget_tokens"]))
    elif thinking is None and not req.get("reasoning_budget_tokens") and not think_unasked:
        # Opt-in (the config's "anthropic_thinking": "on_request"; the default thinks as 0.1.31 did, since a
        # client that never asks would otherwise lose the thinking on every turn).  Anthropic's thinking is
        # opt-in there. Claude Code's helper calls (a session title, a topic check) ask for none
        # and allow a few dozen tokens, which the model otherwise spent thinking and answered with no text at all.
        # A config's reasoning_effort still applies: Service.with_shared sets output_config before this runs.  A
        # request that gives its own reasoning_budget_tokens (#123) asks for thinking, so it thinks as before.
        kwargs["enable_thinking"] = False
    return _env_to_user(_late_system_to_user(messages)), tools, kwargs


# ------------------------------------------------------------------------------------------------ output parser
@dataclass
class ToolCall:
    name: str
    arguments: dict
    id: str = field(default_factory=lambda: "call_" + uuid.uuid4().hex[:24])


@dataclass
class Event:
    kind: str                     # "reasoning" | "content" | "tool_call"
    text: str = ""
    call: ToolCall | None = None


THINK_END = "</think>"
CALL_START = "<tool_call>"
CALL_END = "</tool_call>"
QWEN4_ORPHAN_TAILS = tuple(
    newline.join(("", "</parameter>", "</function>", CALL_END)) for newline in ("\n", "\r\n")
)

# LFM2 list-style calls adapted from PolyStrata serve/frontend.py at
# 26e4cb5df7996edfb5ff549a63b82d8581e1e658 (MIT).
LFM2_CALL, LFM2_CALL_END = "<|tool_call_start|>", "<|tool_call_end|>"
_LFM2_NAME = re.compile(r"[\s,\[]*([\w.\-]+)\s*\(")
_LFM2_KEY = re.compile(r"[\s,]*(\w+)\s*=\s*")
_LFM2_WORD, _LFM2_CLOSE = re.compile(r"[^,)]*"), re.compile(r"\s*\)")
_LFM2_WORDS = {"true": True, "True": True, "false": False, "False": False, "null": None, "None": None}


def lfm2_call_name(text: str) -> str | None:
    match = _LFM2_NAME.match(text)
    return match.group(1) if match else None


def lfm2_call_end(text: str) -> int:
    """Find the closing token outside quoted argument strings."""
    quote, escaped = "", False
    for i, char in enumerate(text):
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
        elif char in "'\"":
            quote = char
        elif text.startswith(LFM2_CALL_END, i):
            return i
    return -1


def _lfm2_close(text: str, i: int) -> int:
    depth, quote = 0, ""
    while i < len(text):
        char = text[i]
        if quote:
            if char == "\\":
                i += 1
            elif char == quote:
                quote = ""
        elif char in "'\"":
            quote = char
        elif char in "[{":
            depth += 1
        elif char in "]}":
            depth -= 1
        i += 1
        if not quote and not depth:
            return i
    return i


def _tool_float(token: str):
    # Preserve out-of-range literals as text. Infinity and NaN would break
    # the client's JSON parser, including when nested in a tool argument.
    value = float(token)
    return value if math.isfinite(value) else token


def _tool_json(text: str):
    return json.loads(text, parse_float=_tool_float, parse_constant=str)


def _lfm2_value(text: str, i: int):
    if i < len(text) and text[i] in "'\"[{":
        end = _lfm2_close(text, i)
        value = text[i:end]
        for read in (_tool_json, ast.literal_eval) if text[i] in "[{" else (ast.literal_eval,):
            try:
                return read(value), end
            except (ValueError, SyntaxError, TypeError):
                pass
        return value, end
    match = _LFM2_WORD.match(text, i)
    word = match.group().strip()
    if word in _LFM2_WORDS:
        return _LFM2_WORDS[word], match.end()
    try:
        return _tool_json(word), match.end()
    except ValueError:
        return word, match.end()


def parse_lfm2_tool_calls(body: str, schema: dict | None = None) -> list[ToolCall]:
    """Decode `[f(a='x', n=1), g()]` without executing Python expressions."""
    calls, i = [], 0
    while match := _LFM2_NAME.match(body, i):
        name, args, i = match.group(1), {}, match.end()
        while key := _LFM2_KEY.match(body, i):
            args[key.group(1)], i = _lfm2_value(body, key.end())
        close = _LFM2_CLOSE.match(body, i)
        if close is None:
            return []
        i = close.end()
        calls.append(ToolCall(name=name, arguments=args))
    return calls if body[i:].strip() in ("", "]") else []


PARAM_END = "</parameter>"
FUNC_START = "<function="
FUNC_END = "</function>"


# A quoted call needs a complete opener and its first parameter or close. A bare FUNC_START is ordinary text.
_QUOTED_OPEN = re.compile(r"<function=[^<>\s]+>\s*(?:<parameter=|</function>)")
_XML_ELEMENT = re.compile(r"</(?:parameter|function)>|<(?:parameter|function)(?:\s[^<>]*)?>")


def _xml_parameter_ends(text: str) -> set[int]:
    """Strata #11220: a file can contain parameter elements, including ones inside a function.

    Track children of XML tags separately from the model's <parameter=...> syntax. Do not wait for
    the rest of a long file to know that such a child's closing tag belongs in the streamed value.
    """
    ends, opened, functions = set(), [], 0
    for match in _XML_ELEMENT.finditer(text):
        tag = match[0]
        if tag.endswith("/>"):
            continue
        if tag == FUNC_END:
            functions = max(0, functions - 1)
        elif tag.startswith("<function"):
            functions += 1
        elif tag == PARAM_END:
            if opened and opened.pop():
                ends.add(match.start())
        else:
            before = match.start() - 1
            while before >= 0 and text[before].isspace():
                before -= 1
            opened.append(functions > 0 or (tag != "<parameter>" and before >= 0 and text[before] == ">"))
    return ends


# Adapted from Strata 49b880c / 3bbf0f3 / 404b5f45f (MIT): a value may document the closing tags themselves.
CLOSE_LOOKAHEAD_CHARS = 1500


def _close_verdict(after: str, final: bool) -> str:
    """Decide whether closing tags end a value or are its literal text; hold ambiguous streaming suffixes.
    A turn end, another call, or 1500 characters of following prose bounds the lookahead."""
    match = re.match(r"(?:</function>)?\s*</tool_call>", after)
    if not match:
        tail = after[len(FUNC_END):].lstrip() if after.startswith(FUNC_END) else after
        if not final and CALL_END.startswith(tail):
            return "hold"
        if not after.startswith(FUNC_END) or tail.startswith((CALL_START, FUNC_START)):
            return "end"  # a missing wrapper close before the next call
        if not final and (CALL_START.startswith(tail) or FUNC_START.startswith(tail)):
            return "hold"
        # A parameter and a function may be XML elements inside a file argument.
        if PARAM_END in tail or FUNC_END in tail or CALL_END in tail:
            return "continue"
        return "end" if final or len(tail) > CLOSE_LOOKAHEAD_CHARS else "hold"
    rest = after[match.end():].lstrip()
    if not rest:
        return "end" if final else "hold"
    if rest.startswith(CALL_START):
        return "end"
    if not final and CALL_START.startswith(rest):
        return "hold"
    if CALL_START in rest:
        return "end"
    if PARAM_END in rest or CALL_END in rest or FUNC_END in rest:
        return "continue"
    if final or len(rest) > CLOSE_LOOKAHEAD_CHARS:
        return "end"
    return "hold"


def param_end(text: str, final: bool = False, name: str | None = None, hold: bool = True) -> int:
    """Where a parameter value in `text` ends: the first PARAM_END followed (after whitespace) by the next
    PARAM_START or FUNC_END. A close inside a call quoted by the value, or followed by the same parameter name
    again, is part of the value (#4078). `text` starts at the value, including when streaming.
    -1: none yet; -2: a candidate whose follower has not arrived (`final` accepts it)."""
    at = text.find(PARAM_END)
    elements = _xml_parameter_ends(text) if at >= 0 and re.search(r"<parameter[\s>]", text) else ()
    while at >= 0:
        if at not in elements and len(_QUOTED_OPEN.findall(text, 0, at)) <= text.count(FUNC_END, 0, at):
            after = text[at + len(PARAM_END):].lstrip()
            if after.startswith(PARAM_START):
                gt = after.find(">")
                if gt < 0:
                    return at if final else -2
                if name is None or after[len(PARAM_START):gt].strip() != name:
                    return at
            elif after.startswith(FUNC_END):
                verdict = _close_verdict(after, final) if hold else "end"
                if verdict == "end":
                    return at
                if verdict == "hold":
                    return -2
            elif not after or PARAM_START.startswith(after) or FUNC_END.startswith(after):
                return at if final else -2
        at = text.find(PARAM_END, at + 1)
    return -1


def call_end(text: str, final: bool = False, hold: bool = True) -> int:
    """Where a tool call's body ends (#210): the `</tool_call>` after the call's own `</function>`, found by walking
    its parameters with param_end, so a value may contain either tag.  -1: not complete yet.  A body that is not in
    the call format ends at the first `</tool_call>`, as before."""
    s = text.lstrip()
    pos = len(text) - len(s)
    if not s.startswith("<function="):
        return text.find(CALL_END) if not "<function=".startswith(s) else -1
    gt = text.find(">", pos)
    if gt < 0:
        return -1
    pos = gt + 1
    while True:
        rest = text[pos:]
        s = rest.lstrip()
        pos += len(rest) - len(s)
        if s.startswith("<parameter="):
            gt = text.find(">", pos)
            if gt < 0:
                return -1
            end = param_end(text[gt + 1:], final, text[pos:gt].split("=", 1)[1].strip(), hold)
            if end < 0:
                return -1
            pos = gt + 1 + end + len(PARAM_END)
        elif s.startswith(FUNC_END):
            rest = text[pos + len(FUNC_END):]
            s = rest.lstrip()
            if s.startswith(CALL_END):
                return pos + len(FUNC_END) + len(rest) - len(s)
            return -1 if CALL_END.startswith(s) else text.find(CALL_END, pos)
        elif not s or "<parameter=".startswith(s) or FUNC_END.startswith(s):
            return -1
        else:
            return text.find(CALL_END, pos)


def tool_choice_of(tool_choice) -> tuple[str, str | None]:
    """A client's `tool_choice` in either API's shape -> ("auto" | "none" | "required" | "named", name).  OpenAI:
    "auto" / "none" / "required", {"type": "function", "function": {"name": N}} or the flat {"type": "function",
    "name": N}; Anthropic: {"type": "auto" | "any" | "none"} and {"type": "tool", "name": N}.  A value it does not
    know is ("unknown", None)."""
    if tool_choice is None:
        return "auto", None
    if isinstance(tool_choice, str):
        return (tool_choice, None) if tool_choice in ("auto", "none", "required") else ("unknown", None)
    if isinstance(tool_choice, dict):
        kind = tool_choice.get("type")
        if kind in ("auto", "none"):
            return kind, None
        if kind in ("any", "required"):
            return "required", None
        if kind in ("function", "tool"):
            fn = tool_choice.get("function")
            name = (fn.get("name") if isinstance(fn, dict) else None) or tool_choice.get("name")
            if isinstance(name, str) and name:
                return "named", name
    return "unknown", None


def forced_call(tool_choice, tools: list[dict] | None, call_format: str = "function") -> str | None:
    """`tool_choice` -> the text that opens the call the reply must make, or None (the model decides).
    There is no grammar here: the server writes this opening itself, so the model can only go on with a call.
    "required" / Anthropic "any": any of the tools; a named function: that one.  A value it cannot honour (an
    unknown shape, a name that is not one of the tools, "required" with no tools) is logged and acts as "auto",
    not a 400: a client's odd choice must not stop its request.  "none" is handled by the caller (no tools)."""
    kind, name = tool_choice_of(tool_choice)
    names = {t.get("name") for t in tools or [] if isinstance(t, dict)}
    if kind in ("auto", "none"):
        return None
    if kind == "required" and len(names) == 1:     # one tool to call: name it, the model cannot invent another
        kind, name = "named", next(iter(names))
    if kind == "required" and names:
        if call_format == "lfm2":
            return LFM2_CALL + "["
        if call_format == "gemma":
            return GEMMA_CALL + "call:"
        if call_format == "inkling2":
            from serve.inkling_dialect import MSG_MODEL
            return MSG_MODEL
        # Basalt c771f334 (MIT, see NOTICE): let Qwen write the complete function tag when it chooses the name.
        return CALL_START + "\n"
    if kind == "named" and name in names:
        if call_format == "lfm2":
            return LFM2_CALL + f"[{name}("
        if call_format == "gemma":
            return GEMMA_CALL + f"call:{name}{{"
        if call_format == "inkling2":
            from serve.inkling_dialect import force_text
            return force_text(CALL_START + f"\n<function={name}>\n")
        return CALL_START + f"\n<function={name}>\n"
    print(f"[strata] tool_choice {json.dumps(tool_choice)[:200]} is not supported here (or names no tool of the "
          "request): the model decides, as with \"auto\"", flush=True)
    return None


PARAM_START = "<parameter="


def function_end(text: str) -> int:
    """Where a `<function=NAME>...</function>` at the start of `text` ends (just past `</function>`), walking its
    parameters with param_end like call_end does; -1: not complete (or not in the call format)."""
    s = text.lstrip()
    pos = len(text) - len(s)
    if not s.startswith(FUNC_START):
        return -1
    gt = text.find(">", pos)
    if gt < 0:
        return -1
    pos = gt + 1
    while True:
        rest = text[pos:]
        s = rest.lstrip()
        pos += len(rest) - len(s)
        if s.startswith(PARAM_START):
            gt = text.find(">", pos)
            if gt < 0:
                return -1
            # This walk locates a bare function; its caller decides whether a wrapper follows it.
            end = param_end(text[gt + 1:], name=text[pos:gt].split("=", 1)[1].strip(), hold=False)
            if end < 0:
                return -1
            pos = gt + 1 + end + len(PARAM_END)
        elif s.startswith(FUNC_END):
            return pos + len(FUNC_END)
        else:
            return -1


_JSON_FENCE = re.compile(r"```[ \t]*(?:json)?[ \t]*\r?\n\s*", re.I)


def json_tool_call(body: str, schemas: dict) -> ToolCall | None:
    """`{"name": N, "arguments": {...}}` (or "parameters", or the arguments as a JSON string) of a declared tool -> its
    call; anything else -> None.  #2037: the object may sit in a Markdown fence (```json ... ```)."""
    body = body.strip()
    m = _JSON_FENCE.match(body)
    if m:
        body = body[m.end():].rstrip()
        body = body[:-3] if body.endswith("```") else body
    try:
        obj = _tool_json(body)
    except ValueError:
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or obj["name"] not in schemas:
        return None
    args = obj.get("arguments", obj.get("parameters", obj.get("args", {})))
    if isinstance(args, str):
        try:
            args = _tool_json(args)
        except ValueError:
            return None
    if args is None:
        args = {}
    return ToolCall(name=obj["name"], arguments=args) if isinstance(args, dict) else None


def coerce_tool_value(value: str, declared):
    """Decode a parameter; Python boolean spellings require a boolean-only schema."""
    if declared == "string":
        return value
    boolean = declared == "boolean" or (
        isinstance(declared, list) and "boolean" in declared and "string" not in declared)
    if boolean and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    try:
        return _tool_json(value)
    except ValueError:
        return value


def _tool_argument_types(schema: dict | None) -> dict:
    # Boolean JSON subschemas don't declare a type for coercion.
    props = ((schema or {}).get("parameters") or {}).get("properties") or {}
    return {key: spec.get("type") for key, spec in props.items() if isinstance(spec, dict)}


def _param_start(value: str) -> int:
    return 2 if value.startswith("\r\n") else int(value.startswith("\n"))


def _param_tail(value: str, crlf: bool) -> str:
    return value[:-2] if crlf and value.endswith("\r\n") else value.removesuffix("\n")


def _param_value(value: str) -> str:
    """Exclude one formatting newline at each boundary, preserving line breaks in the value."""
    skip = _param_start(value)
    return _param_tail(value[skip:], skip == 2)


def parse_tool_call(body: str, schema: dict | None = None) -> ToolCall:
    """`<function=NAME>\\n<parameter=P>\\nVALUE\\n</parameter>...</function>` -> ToolCall. Values are JSON-decoded
    when the tool's schema says the parameter is not a string (or, without a schema, when they parse as JSON
    objects/arrays/numbers/booleans)."""
    body = body.strip()
    if not body.startswith("<function=") or ">" not in body:
        raise ValueError("malformed tool call: " + body[:80])
    name = body[len("<function="):body.index(">")].strip()      # `<function= capture>`: the model's stray space
    rest = body[body.index(">") + 1:]
    declared = _tool_argument_types(schema)
    args = {}
    while "<parameter=" in rest:
        rest = rest[rest.index("<parameter=") + len("<parameter="):]
        pname = rest[:rest.index(">")]
        rest = rest[rest.index(">") + 1:]
        end = param_end(rest, final=True, name=pname.strip())
        value = rest[:end] if end >= 0 else rest
        rest = rest[end + len(PARAM_END):] if end >= 0 else ""
        args[pname] = coerce_tool_value(_param_value(value), declared.get(pname))
    return ToolCall(name=name, arguments=args)


# Gemma tool notation and prompt continuation adapted from PolyStrata (MIT; see NOTICE).

GEMMA_CALL, GEMMA_CALL_END, GEMMA_QUOTE = "<|tool_call>", "<tool_call|>", '<|"|>'
GEMMA_THOUGHT, GEMMA_THOUGHT_END = "<|channel>thought", "<channel|>"
GEMMA_ORPHAN_MARKERS = ("<|channel>", GEMMA_THOUGHT_END, GEMMA_CALL_END, "<|turn>", "<turn|>",
                        "<|tool_response>", "<tool_response|>", "<|think|>", "<|tool>", "<tool|>")
GEMMA_CONTENT_MARKERS = (GEMMA_CALL, *GEMMA_ORPHAN_MARKERS)
GEMMA_CONTENT_RE = re.compile("|".join(map(re.escape, GEMMA_CONTENT_MARKERS)))
GEMMA_ORPHAN_RE = re.compile("|".join(map(re.escape, GEMMA_ORPHAN_MARKERS)))

def gemma_call_name(text: str) -> str | None:
    """A Gemma call's name, or None while it is still arriving."""
    at = [i for i in (text.find("{"), text.find(GEMMA_CALL_END)) if i >= 0]
    return text[:min(at)].strip().removeprefix("call:") if at else None

@dataclass
class _GemmaCallScan:
    """Find a closing marker outside both native and JSON strings as the call grows."""
    pos: int = 0
    quote: str = ""

    def end(self, text: str) -> int:
        while self.pos < len(text):
            c = text[self.pos]
            if self.quote == '"':
                if c == "\\":
                    self.pos += 2  # the escaped character may arrive in the next delta
                    continue
                if c == '"':
                    self.quote = ""
            elif c == '"' and not self.quote:
                # An inch mark in a bare value such as 13" isn't a string opener.
                prev = self.pos - 1
                while prev >= 0 and text[prev].isspace():
                    prev -= 1
                if prev >= 0 and text[prev] in "{[:,":
                    self.quote = '"'
            elif c == "<":
                part = text[self.pos:self.pos + len(GEMMA_CALL_END)]
                if part.startswith(GEMMA_QUOTE):
                    self.quote = "" if self.quote else GEMMA_QUOTE
                    self.pos += len(GEMMA_QUOTE)
                    continue
                if not self.quote and part == GEMMA_CALL_END:
                    return self.pos
                if GEMMA_QUOTE.startswith(part) or (not self.quote and GEMMA_CALL_END.startswith(part)):
                    return -1
            self.pos += 1
        return -1

def gemma_call_end(text: str) -> int:
    return _GemmaCallScan().end(text)

def _gemma_string(s: str, i: int, delimiters: str) -> tuple[str, int] | None:
    """Keys and values can use either Gemma delimiters or JSON double quotes."""
    if s.startswith(GEMMA_QUOTE, i):
        i += len(GEMMA_QUOTE)
        end = s.find(GEMMA_QUOTE, i)
        return (s[i:], len(s)) if end < 0 else (s[i:end], end + len(GEMMA_QUOTE))
    if s.startswith('"', i):
        try:
            value, end = json.JSONDecoder().raw_decode(s, i)
        except json.JSONDecodeError:
            return None
        while end < len(s) and s[end].isspace():
            end += 1
        # A bare query like "exact phrase" site:example.com needs its suffix too.
        if end == len(s) or s[end] in delimiters:
            return value, end
    return None

def _gemma_value(s: str, i: int):
    """The value of Gemma's call notation that starts at s[i] -> (value, the index after it).  Text that ends
    early (a call the output stopped in) gives what was there."""
    while i < len(s) and s[i].isspace():
        i += 1
    quoted = _gemma_string(s, i, ",}]")
    if quoted is not None:
        return quoted
    if s.startswith(("{", "["), i):
        mapping, close = s[i] == "{", "}" if s[i] == "{" else "]"
        out, i = ({} if mapping else []), i + 1
        while True:
            while i < len(s) and (s[i].isspace() or s[i] == ","):
                i += 1
            if i >= len(s) or s[i] == close:
                return out, i + 1
            if not mapping and s[i] == "}":
                # Gemma sometimes closes a list with its enclosing mapping's
                # bracket. Leave it for the mapping; reading an empty value
                # here would never advance and would block the request thread.
                return out, i
            if mapping:
                quoted = _gemma_string(s, i, ":")
                if quoted is not None:
                    key, colon = quoted
                    while colon < len(s) and s[colon].isspace():
                        colon += 1
                    if not s.startswith(":", colon):
                        return out, len(s)
                else:
                    colon = s.find(":", i)
                    if colon < 0:
                        return out, len(s)
                    key = s[i:colon].strip()
                out[key], i = _gemma_value(s, colon + 1)
            else:
                value, i = _gemma_value(s, i)
                out.append(value)
    end = i
    while end < len(s) and s[end] not in ",}]":
        end += 1
    word = s[i:end].strip()
    try:
        return _tool_json(word), end
    except ValueError:
        return word, end

def parse_gemma_tool_call(body: str, schema: dict | None = None) -> ToolCall:
    """`call:NAME{key:value,...}` -> ToolCall.  A parameter the tool's schema declares a string stays one when the
    model wrote it bare."""
    brace = body.find("{")
    args = _gemma_value(body, brace)[0] if brace >= 0 else {}
    declared = _tool_argument_types(schema)
    for key, value in args.items():
        if declared.get(key) == "string" and not isinstance(value, str):
            args[key] = json.dumps(value, ensure_ascii=False)
    return ToolCall(name=gemma_call_name(body + GEMMA_CALL_END), arguments=args)

def gemma_model_turn(prompt: str, thinking: bool) -> str:
    """Gemma's template opens no turn for the model after an answer that came with text, tool calls and their
    results: the prompt ends on that closed turn and, with thinking on, on a thought opened outside any turn.  This
    ends it as the template ends every other prompt.  (llama.cpp adds the turn too, in the case without thinking.)"""
    thought = "<|channel>thought\n"
    if prompt.endswith("<turn|>\n" + thought):
        prompt = prompt[:-len(thought)]
    if prompt.endswith("<turn|>\n"):
        prompt += "<|turn>model\n" + ("" if thinking else thought + "<channel|>")
    return prompt


RCALL_MAX = 32768        # the most of a `<tool_call>` inside the reasoning that is held while waiting for its end (#804)


# Strata #10174 and #10203 (MIT, see NOTICE). Guessed boundaries need stronger evidence than
# the normal parser, which also handles explicit, schema-free calls.
_ARGUMENT_TYPES = {"string": (str,), "integer": (int,), "number": (int, float),
                   "boolean": (bool,), "object": (dict,), "array": (list,)}


def _declared_arguments(schema, args, *, nullable=False) -> bool:
    params = schema.get("parameters") if isinstance(schema, dict) else None
    if not isinstance(params, dict):
        return False
    props, required = params.get("properties", {}), params.get("required", [])
    if not isinstance(props, dict) or not isinstance(required, list):
        return False
    try:
        json.dumps(args, allow_nan=False)
    except (ValueError, RecursionError):
        return False
    for key, value in args.items():
        field = props.get(key)
        declared = field.get("type") if isinstance(field, dict) else None
        if nullable and isinstance(declared, list) and len(declared) == 2 and "null" in declared:
            declared = next((t for t in declared if t != "null"), None)
        if not isinstance(declared, str) or type(value) not in _ARGUMENT_TYPES.get(declared, ()):
            return False
        if isinstance(value, str) and not value.strip():
            return False
    return all(isinstance(k, str) and k in args for k in required)


def _repair_function_opener(body: str, schemas: dict) -> str | None:
    """Normalize a damaged opener only after a complete, declared call arrives."""
    text = body.strip()
    while text.startswith(CALL_START):
        text = text[len(CALL_START):].lstrip()
    # Strata #6032 and repeated wrappers. Do not infer a name from prose.
    start = re.match(r"<(?:function[ \t]*[=:][ \t]*|=)?([^<>\s]+)>", text)
    if not start or start[1] not in schemas or not text.endswith(FUNC_END):
        return None
    fixed = FUNC_START + start[1] + ">" + text[start.end():]
    if function_end(fixed) != len(fixed):
        return None
    schema = schemas[start[1]]
    try:
        args = parse_tool_call(fixed, schema).arguments
    except (ValueError, RecursionError):
        return None
    if fixed.count(PARAM_START) != len(args) or not _declared_arguments(schema, args):
        return None
    return fixed


def _restore_parameter_closers(body: str, schemas: dict, *, native_end=False) -> str | None:
    """Only the terminal, line-oriented spelling with *all* parameter closers missing.

    Insert the delimiters and let the existing scanner and final parser consume the same body.
    Don't split a partly closed value or try to infer an argument from an unknown tag.
    """
    start = re.match(r"\s*<function=([^<>\s]+)>\r?\n", body)
    if not start or start[1] not in schemas or PARAM_END in body:
        return None
    # Preserve all bytes already sent to clients, including embedded CRLF.
    lines = body[start.end():].rstrip().split("\n")
    last = lines.pop()
    inline_end = native_end and last.endswith(CALL_END) and last != CALL_END
    if inline_end:
        # Qwen4's control token can immediately follow the final value without a newline.
        lines.append(last[:-len(CALL_END)])
    elif last != CALL_END:
        return None
    if lines and lines[-1].removesuffix("\r") == FUNC_END:
        lines.pop()
        inline_end = False
    seen = set()
    parts = [body[:start.end()]]
    for line in lines:
        opener = re.fullmatch(r"<parameter=([^<>\s]+)>\r?", line)
        if opener:
            if opener[1] in seen:
                return None
            if seen:
                parts.extend((PARAM_END, "\n"))
            seen.add(opener[1])
        else:
            # An inline spelling inside the value (e.g. source code) is data when a
            # distinct native terminator follows. Never rewrite the actual value.
            check = line.replace(CALL_END, "") if native_end and line.strip() != CALL_END else line
            if not seen or re.search(r"</?(?:parameter|function|tool_call|think)\b", check):
                return None
        parts.extend((line, "\n"))
    if not seen:
        return None
    if inline_end:
        parts.pop()  # no formatting newline here: an argument's final CR must remain a CR
    schema = schemas[start[1]]
    restored = "".join(parts) + PARAM_END + "\n" + FUNC_END
    try:
        call = parse_tool_call(restored, schema)
    except (ValueError, RecursionError):
        return None
    if _declared_arguments(schema, call.arguments, nullable=native_end):
        return restored + "\n" + CALL_END
    return None


class OutputParser:
    """Incremental parser of the model's text. Feed deltas; get events. A tag split across deltas is held back
    until it is complete, so clients never see `<tool_` or `</thi`."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False,
                 recover: bool = False, call_format: str = "function", opened: bool = False,
                 repair_tail: bool = False, allow_tool_calls: bool = True, qwen4_end_id: int | None = None):
        self.call_format = call_format
        self.allow_tool_calls = allow_tool_calls
        self.lfm_opening = call_format == "lfm2"
        self.gemma_opening = call_format == "gemma" and not opened
        self.state = "reasoning" if thinking and (call_format != "gemma" or opened) else "content"
        self.buf = ""
        self.lead = call_format == "lfm2" and not thinking
        self.schemas = {t.get("name"): t for t in tools or []} if allow_tool_calls else {}
        self._qwen4_end_id = qwen4_end_id if self.schemas else None
        self._orphan_end = ""
        self.repair_tail = repair_tail and bool(self.schemas) and call_format == "function"
        self._tail_start = False
        # stream_tools: a tool call is also reported while it is being written - "tool_start" (its name and id) as
        # soon as the name is known, then "tool_args" pieces of its JSON arguments (string parameters character by
        # character; other types whole, once complete) - before the final "tool_call".  Without it, a client sees
        # nothing until the call is complete, which for a large file write can be many minutes.
        self.stream_tools = stream_tools
        # #804/#1058: calls found inside the reasoning wait here as [raw text, ToolCall | None] until the turn shows
        # they were acts: only whitespace (or more calls) after them, then the end of the turn or `</think>`.  The
        # reasoning text before them is tracked (code fence, inline code, current line) to tell an act from a quote.
        self.pending: list[list] = []
        self._inline_reasoning = False
        self._has_text = False
        self.rescued = 0             # calls delivered from the reasoning
        self.refused = 0             # declared calls kept as reasoning text (quoted, or the turn was cut)
        self.fence, self.line, self.ticks = "", "", 0
        self._prev_blank = self._indented = False   # the preceding line was blank / inside an indented code block
        # recover (opt-in, the config's "tool_call_recovery"): a declared tool's call written next to the template's
        # form is the call - `<parameter=NAME>` as the opener, JSON inside <tool_call>, a bare <function=NAME> at the
        # start of a line outside code, or a second call in the same <tool_call> (which otherwise merges into one).
        self.recover = recover
        self.bare = False            # the call being read opened with <function= alone (no <tool_call> around it)
        self.batch = False           # the call being finished is followed by another in the same wrapper
        self._final = False          # resolve closing tags held for possible literal text at the turn's end
        self._reset_scan()

    def _ok_at(self, p: int) -> bool:
        """self.buf[p] would open a call: at the start of a line, outside a code fence and inline code."""
        snap = self._snap()
        self._track(self.buf[:p])
        ok = self._opener_ok()
        self._restore(snap)
        return ok

    def _follower(self, after: str) -> str:
        """recover: what a `<tool_call>` followed (after whitespace) by `after` opens: "call" (`<function=`), "param"
        (a declared tool's name written as `<parameter=NAME>`), "json" (`{`), "wait" (not decided yet) or "text"."""
        if after.startswith(FUNC_START):
            return "call"
        if after.startswith(PARAM_START):
            gt = after.find(">")
            if gt < 0:
                return "wait" if "\n" not in after else "text"
            return "param" if after[len(PARAM_START):gt] in self.schemas else "text"
        if after.startswith("{"):
            return "json" if self.schemas else "text"
        if after.startswith("```") or (after and "```".startswith(after)):
            # #2037: the JSON call inside a Markdown fence (```json ... ```) in the explicit wrapper
            m = _JSON_FENCE.match(after)
            if m:
                rest = after[m.end():]
                if rest.startswith("{"):
                    return "json" if self.schemas else "text"
                return "wait" if not rest else "text"
            return "wait" if "\n" not in after else "text"
        if not after or FUNC_START.startswith(after) or PARAM_START.startswith(after):
            return "wait"
        return "text"

    def _bare_opener(self) -> tuple[int, bool]:
        """recover: the first `<function=` in self.buf that opens a call without the wrapper (start of a line, outside
        code, a declared tool) -> (position, decided); (-1, False) for none.  A name still arriving is undecided."""
        p = self.buf.find(FUNC_START)
        while p >= 0:
            if self._ok_at(p):
                gt = self.buf.find(">", p)
                name = self.buf[p + len(FUNC_START):gt if gt >= 0 else len(self.buf)]
                if gt < 0 and not any(c.isspace() for c in name):
                    return p, False
                if gt >= 0 and name in self.schemas:
                    return p, True
            p = self.buf.find(FUNC_START, p + 1)
        return -1, False

    @property
    def line(self) -> str:
        """Materialize the current line only for a decision, newline, or state snapshot."""
        if self._line_blocks is not None:
            self._line_blocks.extend(self._line_parts)
            self._line_parts = ["".join(self._line_blocks)]
            self._line_blocks = None
        elif len(self._line_parts) > 1:
            self._line_parts = ["".join(self._line_parts)]
        return self._line_parts[0] if self._line_parts else ""

    @line.setter
    def line(self, text: str):
        self._line_parts = [text] if text else []
        self._line_blocks = None

    def _inline_ticks(self, line: str) -> int:
        """Width of the unmatched inline code delimiter at the end of this line."""
        width = self.ticks
        if "`" in line:
            for run in re.finditer(r"`+", line):
                size = run.end() - run.start()
                if not width:
                    width = size
                elif width == size:
                    width = 0
        return width

    @staticmethod
    def _fence_line(line: str, closing: bool) -> str:
        """A Markdown fence can start inside a block quote or a list item."""
        line = line.lstrip()
        if line.startswith(">"):
            line = re.sub(r"^(?:>[ \t]*)+", "", line)
        if not closing:
            line = re.sub(r"^(?:[-*+]|[0-9]{1,9}[.)])[ \t]+", "", line)
        return line

    def _track(self, text: str) -> str:
        """Follow the reasoning text that has gone out: the open code fence, the current line, and the backticks of
        the current paragraph.  Returns the text."""
        self._has_text = self._has_text or bool(text.strip())
        # Most token fragments stay on the current line. Fence and paragraph
        # bookkeeping happens only when a newline completes that line.
        if "\n" not in text:
            if text:
                self._line_parts.append(text)
                if len(self._line_parts) == 64:
                    # Release small fragment objects in bounded groups. Completed
                    # blocks are never recopied until the full line is requested.
                    if self._line_blocks is None:
                        self._line_blocks = []
                    self._line_blocks.append("".join(self._line_parts))
                    self._line_parts.clear()
            return text
        parts = text.split("\n")
        for k, part in enumerate(parts):
            if k < len(parts) - 1:
                line = self.line + part if self._line_parts or self._line_blocks else part
                self._line_parts.clear()
                self._line_blocks = None
                s = self._fence_line(line, bool(self.fence))
                run = len(s) - len(s.lstrip(s[0])) if s else 0
                was_fenced = bool(self.fence)
                if self.fence:
                    # #4702: an inner ``` block cannot close an outer ```` fence.
                    if s.startswith(self.fence[0]) and run >= len(self.fence) and not s[run:].strip():
                        self.fence = ""
                elif run >= 3 and s[0] in ("`", "~") and s[0] * 3 not in s[run:]:
                    # Count the whole opener, including runs of six or more characters. Keep one-line examples inline.
                    self.fence = s[0] * run
                elif not s:
                    self.ticks = 0
                else:
                    self.ticks = self._inline_ticks(line)
                    # Mentioning a fence marker in prose does not start a block on the next line.
                    if self.ticks >= 3:
                        self.ticks = 0
                # #4703: indentation starts code after a blank line and continues an existing code block.
                if was_fenced or self.fence:
                    self._prev_blank = self._indented = False
                elif not s:
                    self._prev_blank = True
                elif line.startswith(("    ", "\t")):
                    self._indented = self._prev_blank or self._indented
                    self._prev_blank = False
                else:
                    self._prev_blank = self._indented = False
            else:
                if part:
                    self._line_parts.append(part)
        return text

    def _opener_ok(self) -> bool:
        """The reasoning text so far puts a `<tool_call>` at the start of a line, outside a code fence and outside
        inline code."""
        return not self.fence and not self.line.strip() and not self.ticks and not self._in_indented_block()

    def _inline_reasoning_opener(self) -> bool:
        """Qwen sometimes omits the newline before the last call in reasoning (#10174).
        A colon can equally introduce a usage example. Only the opt-in recovery mode
        accepts it on its own. The default needs the model's token-count marker.
        """
        if not (self.recover or self.repair_tail):
            return False
        line = self.line
        if not ((self.recover and line.rstrip().endswith((":", "：")))
                or re.search(r"(?:^|[。.!?！？][ \t]*)<actokens>[0-9]+</actokens>$", line)):
            return False
        if re.search(r"\b(?:examples?|format|syntax)\b|例|書式|構文", line, re.I):
            return False
        return not self._in_code() and not self._in_quoted_text()

    def _in_indented_block(self) -> bool:
        """Four spaces or a tab after a blank line, or another indented code line."""
        return (self._prev_blank or self._indented) and self.line.startswith(("    ", "\t"))

    def _snap(self) -> tuple:
        return (self.fence, self.line, self.ticks, self._prev_blank, self._indented, self._has_text)

    def _restore(self, snap: tuple) -> None:
        self.fence, self.line, self.ticks, self._prev_blank, self._indented, self._has_text = snap

    def _reset_track(self) -> None:
        self.fence, self.line, self.ticks = "", "", 0
        self._prev_blank = self._indented = False
        self._has_text = False

    def _in_code(self) -> bool:
        """The next character is inside a code fence, inline code or an indented code block."""
        return bool(self.fence or self._inline_ticks(self.line)) or self._in_indented_block()

    def _in_quoted_text(self) -> bool:
        line = self.line
        if line.lstrip().startswith(">"):
            return True
        quotes = {'"': '"', "'": "'", "“": "”", "‘": "’", "「": "」", "『": "』", "«": "»"}
        closing, escaped = "", False
        width, end = self.ticks, 0
        for index, char in enumerate(line):
            if index < end:
                continue
            if escaped:
                escaped = False
                continue
            if char == "`":
                end = index + 1
                while end < len(line) and line[end] == "`":
                    end += 1
                if not width:
                    width = end - index
                elif width == end - index:
                    width = 0
                continue
            if width:
                continue
            if char == "\\":
                escaped = True
                continue
            if char == "'" and index and index + 1 < len(line) and line[index - 1].isalnum() and line[index + 1].isalnum():
                continue
            if closing:
                if char == closing:
                    closing = ""
            elif char in quotes:
                closing = quotes[char]
        return bool(closing)

    def unread_tool_tail(self) -> str:
        """Unannounced, malformed terminal Qwen markup held back from the answer."""
        if not self.repair_tail:
            return ""
        if self.state == "broken_call":
            return self.buf
        if self.state == "json":
            return CALL_START + self.buf
        if self.state == "call" and self.scall is None and not self.bare:
            self._restore_scan_body()
            # A complete call for a different tool is literal text, not a cut
            # opener. Do not spend another generation trying to finish it.
            if call_end(self.buf, final=True) >= 0:
                return ""
            return CALL_START + self.buf
        if self.state == "content" and self._tail_start:
            tail = self.buf.strip()
            if tail.startswith(CALL_START) and FUNC_START.startswith(tail[len(CALL_START):].lstrip()):
                return self.buf
        return ""

    def _quoted_think_end(self, i: int) -> bool | None:
        """Tell a quoted tag from a real `</think>` even when Qwen writes an answer on the same line."""
        # Adapted from Strata dd22221e6, a2497178b and a16119dac5 (MIT, see NOTICE).
        # Inspect exactly the same Markdown state for whole and fragmented tags.
        snap = self._snap()
        self._track(self.buf[:i])
        try:
            return self._quoted_end_here(self.buf[i + len(THINK_END):])
        finally:
            self._restore(snap)

    def _quoted_end_here(self, after: str) -> bool | None:
        line = self.line
        if self.fence:
            # The delimiter can immediately follow a matching closing fence.
            closing = self._fence_line(line, closing=True).rstrip()
            return not (closing.startswith(self.fence) and not closing.rstrip(self.fence[0]))
        if self._in_indented_block() or line.lstrip().startswith(">"):
            return True
        before = line[-1:]
        ticks = self._inline_ticks(line)
        if before == "`":
            # A closed span may end in punctuation or whitespace. Its final
            # character alone cannot distinguish a closing tick from an opener.
            return bool(ticks) or self._in_quoted_text() or line.endswith("\\`")
        if before not in ('"', "'"):
            if "`" in line and ticks in (1, 2):
                return True
            # An isolated tick can quote a tag across lines. Mentioning a
            # triple-backtick marker in prose does not open a fenced block.
            if ticks or self._in_quoted_text():
                rest = after.lstrip()
                if rest.startswith(CALL_START):
                    return True
                if CALL_START.startswith(rest):
                    return None
                if ticks in (1, 2) and not line.strip():
                    if len(rest) < ticks and not rest.strip("`"):
                        return None
                    return rest.startswith("`" * ticks)
            return False
        if not after:
            return None
        if after[0] == before:
            return True
        prev = line[-2:-1]
        if prev and not prev.isspace() and prev not in "([{<=:,;":
            if after[0] in "\r\n":
                return False
            # Keep an escaped quote or a quote in code from opening the answer or dispatching a tool.
            quote_prefix = line[:-1]
            if (len(quote_prefix) - len(quote_prefix.rstrip("\\"))) % 2:
                return True
            return self._in_code()
        return after[0] not in "\r\n"

    def _joined_call_after_quote(self, i: int) -> bool | None:
        """Use the stricter call lookahead when a closing quote leads directly to a tool tag."""
        before = self.buf[i - 1] if i else self.line[-1:]
        if self.schemas and before in ('"', "'", "`"):
            after = self.buf[i + len(THINK_END):]
            if after.startswith(CALL_START):
                return True
            if CALL_START.startswith(after):
                return None
        return False

    def _release(self, deliver: bool) -> list[Event]:
        """Settle the calls waiting in self.pending: events for real calls, or all of it back as reasoning text."""
        out = []
        for raw, call in self.pending:
            if call is not None and deliver:
                out.append(Event("tool_call", call=call))
                self.rescued += 1
            elif call is None or not deliver:
                if call is not None:
                    self.refused += 1
                if raw:
                    out.append(Event("reasoning", self._track(raw)))
        self.pending = []
        self._inline_reasoning = False
        return out

    def _reset_scan(self):
        self._unclosed_candidate = False
        self._native_param_end = False
        self._call_end_checked = 0   # search progress for the current wrapped call's closing tag
        self._function_end_checked = 0
        self._scan_parts: list[str] = []
        self.sp = 0                  # how much of self.buf (the call body) the scanner has consumed
        self.ss = "name"             # name -> between -> str|raw -> ... -> done
        self.scall = None            # the ToolCall being streamed (its id is reused by the final event)
        self.sfirst = True
        self.sval_started = False
        self.sdeclared = {}
        self.spname = None
        self.svstart = 0

    def _restore_scan_body(self) -> None:
        if not self._scan_parts:
            return
        prefix = "".join(self._scan_parts)
        shift = len(prefix)
        self.buf = prefix + self.buf
        self.sp += shift
        if self.ss == "str" and self.sval_started:
            self.svstart += shift
        if self._call_end_checked >= 0:
            self._call_end_checked += shift
        if self._function_end_checked >= 0:
            self._function_end_checked += shift
        self._scan_parts.clear()

    def _compact_scan_body(self) -> None:
        if self.sp < 4096:
            return
        # Keep overlap for split closing tags and keep buf nonempty while the call body is pending.
        cut = self.sp - max(len(CALL_END), len(FUNC_END))
        self._scan_parts.append(self.buf[:cut])
        self.buf = self.buf[cut:]
        self.sp -= cut
        if self.ss == "str" and self.sval_started:
            self.svstart -= cut
        if self._call_end_checked >= 0:
            self._call_end_checked = max(0, self._call_end_checked - cut)
        if self._function_end_checked >= 0:
            self._function_end_checked = max(0, self._function_end_checked - cut)

    def _function_end(self) -> int:
        if self._function_end_checked >= 0:
            start = max(0, self._function_end_checked - len(FUNC_END) + 1)
            if self.buf.find(FUNC_END, start) < 0:
                self._function_end_checked = len(self.buf)
                return -1
        self._restore_scan_body()
        end = function_end(self.buf)
        self._function_end_checked = -1 if end >= 0 else len(self.buf)
        return end

    def _wrapped_call_end(self) -> int:
        # Check the arriving text first, then disambiguate possible closing tags against the complete body.
        if self._call_end_checked >= 0 and not self._final:
            start = max(0, self._call_end_checked - len(CALL_END) + 1)
            if self.buf.find(CALL_END, start) < 0:
                self._call_end_checked = len(self.buf)
                return -1
        self._restore_scan_body()
        end = call_end(self.buf, self._final)
        # A structurally complete call can still be waiting for bounded lookahead or the end of generation.
        pending = end < 0 and not self._final and call_end(self.buf, final=True) >= 0
        self._call_end_checked = -1 if end >= 0 or pending else len(self.buf)
        return end

    def _scan(self) -> list[Event]:
        """Advance the streaming view of the call body in self.buf (see stream_tools)."""
        out = []

        def args(s):
            if s:
                out.append(Event("tool_args", s, call=self.scall))
        while True:
            rest = self.buf[self.sp:]
            if self.ss == "name":
                a = rest.find("<function=")
                b = rest.find(">", a + 10) if a >= 0 else -1
                if b < 0:
                    return out
                name = rest[a + 10:b].strip()
                if self.schemas and name not in self.schemas:
                    return out  # Do not announce an undeclared call before _finish_call.
                self.scall = ToolCall(name=name, arguments={})
                self.sdeclared = _tool_argument_types(self.schemas.get(name))
                out.append(Event("tool_start", call=self.scall))
                args("{")
                self.sp += b + 1
                self.ss = "between"
            elif self.ss == "between":
                stripped = rest.lstrip()
                self.sp += len(rest) - len(stripped)
                if stripped.startswith("<parameter="):
                    b = stripped.find(">")
                    if b < 0:
                        return out
                    pname = stripped[11:b]
                    args(("" if self.sfirst else ",") + json.dumps(pname) + ":")
                    self.sfirst = False
                    self.sp += b + 1
                    self.spname = pname.strip()
                    if self.sdeclared.get(pname) == "string":
                        args('"')
                        self.ss, self.sval_started = "str", False
                    else:
                        self.ss = "raw"
                elif stripped.startswith("</function>"):
                    args("}")
                    self.sp += len("</function>")
                    self.ss = "done"
                else:
                    return out          # a tag still arriving (or trailing text): wait
            elif self.ss == "str":
                if not self.sval_started:
                    if not rest or (rest == "\r" and not self._final):
                        return out
                    skip = _param_start(rest)
                    self._value_crlf = skip == 2
                    self.sp += skip
                    rest = self.buf[self.sp:]
                    self.sval_started = True
                    self.svstart = self.sp
                # A possible parameter closer needs the entire value to check quoted openers and nested calls.
                end = -1
                if PARAM_END in rest:
                    self._unclosed_candidate = False
                    self._restore_scan_body()
                    rest = self.buf[self.sp:]
                    end = param_end(self.buf[self.svstart:], self._final, name=self.spname)
                end = end - (self.sp - self.svstart) if end >= 0 else end
                if end >= 0:
                    value = _param_tail(rest[:end], self._value_crlf)
                    args(json.dumps(value)[1:-1] + '"')
                    self.sp += end + len(PARAM_END)
                    self.ss = "between"
                    continue
                # an undecided </parameter> (-2) is held from its start, like a tag still arriving
                safe = rest.find(PARAM_END) if end == -2 else len(rest) - self._hold(rest, (PARAM_END,))
                if self._native_param_end and rest.rstrip("\r\n").endswith(CALL_END):
                    # The boundary can still be literal text if a normal closer follows later.
                    safe = min(safe, len(rest.rstrip("\r\n")) - len(CALL_END))
                if self._unclosed_candidate and not self._final:
                    # A missing closer may put the next line's tag inside this string.
                    # Keep the uncertain suffix until the normal closer or the end of the turn.
                    tags = ("\n" + PARAM_START, "\n" + FUNC_END, "\n" + CALL_END)
                    safe = min(safe, len(rest) - self._hold(rest, tags))
                    for tag in tags:
                        pos = rest.find(tag)
                        if pos >= 0:
                            safe = min(safe, pos)
                if safe > 0 and rest[safe - 1] == "\n":   # may be the trailing newline before </parameter>
                    safe -= 1
                if safe > 0 and rest[safe - 1] == "\r":
                    safe -= 1
                if safe > 0:
                    args(json.dumps(rest[:safe])[1:-1])
                    self.sp += safe
                return out
            elif self.ss == "raw":
                end = param_end(rest, self._final, name=self.spname)
                if end < 0:
                    return out
                self._unclosed_candidate = False
                v = coerce_tool_value(_param_value(rest[:end]), self.sdeclared.get(self.spname))
                args(json.dumps(v, ensure_ascii=False))
                self.sp += end + len(PARAM_END)
                self.ss = "between"
            else:
                return out

    def _close_scan(self) -> list[Event]:
        """A streamed call that ended without a clean </function>: close its JSON so clients can still parse it."""
        out = []
        if self.scall is None or self.ss == "done":
            return out
        tail = ""
        if self.ss == "str":
            tail += '"'
        elif self.ss == "raw":
            tail += json.dumps(self.buf[self.sp:].strip("\n"))
        tail += "}"
        out.append(Event("tool_args", tail, call=self.scall))
        self.ss = "done"
        return out

    def _hold(self, text: str, tags: tuple[str, ...]) -> int:
        """Length of the longest suffix of `text` that is a proper prefix of one of `tags`."""
        best = 0
        for tag in tags:
            for n in range(1, len(tag)):
                if text.endswith(tag[:n]):
                    best = max(best, n)
        return best

    def _lfm2_end(self) -> int:
        """Scan each arriving tool argument character once, holding partial tags."""
        while self.lfm_scan < len(self.buf):
            i, char = self.lfm_scan, self.buf[self.lfm_scan]
            if self.lfm_quote:
                if self.lfm_escape:
                    self.lfm_escape = False
                elif char == "\\":
                    self.lfm_escape = True
                elif char == self.lfm_quote:
                    self.lfm_quote = ""
            elif char in "'\"":
                self.lfm_quote = char
            elif char == "<":
                rest = self.buf[i:]
                if rest.startswith(LFM2_CALL_END):
                    return i
                if LFM2_CALL_END.startswith(rest):
                    return -1
            self.lfm_scan += 1
        return -1

    def _feed_lfm2(self, delta: str) -> list[Event]:
        self.buf += delta
        out = []
        while True:
            if self.lfm_opening:
                if self.buf.startswith("<think>"):
                    self.buf = self.buf[len("<think>"):]
                    self.state = "reasoning"
                elif "<think>".startswith(self.buf):
                    return out
                self.lfm_opening = False
            if self.state == "reasoning":
                end = self.buf.find(THINK_END)
                if end < 0:
                    keep = self._hold(self.buf, (THINK_END,))
                    text, self.buf = self.buf[:len(self.buf) - keep], self.buf[len(self.buf) - keep:]
                    if text:
                        out.append(Event("reasoning", text))
                    return out
                if end:
                    out.append(Event("reasoning", self.buf[:end]))
                self.buf = self.buf[end + len(THINK_END):]
                self.state, self.lead = "content", True
            elif self.state == "content":
                if self.lead:
                    self.buf = self.buf.lstrip("\r\n")
                    if not self.buf:
                        return out
                    self.lead = False
                start = self.buf.find(LFM2_CALL) if self.schemas else -1
                if start < 0:
                    keep = self._hold(self.buf, (LFM2_CALL,)) if self.schemas else 0
                    text, self.buf = self.buf[:len(self.buf) - keep], self.buf[len(self.buf) - keep:]
                    if text:
                        out.append(Event("content", text))
                    return out
                if start:
                    out.append(Event("content", self.buf[:start]))
                self.buf = self.buf[start + len(LFM2_CALL):]
                self.state = "lfm_call"
                self.lfm_scan, self.lfm_quote, self.lfm_escape = 0, "", False
            elif self.state == "lfm_call":
                if self.stream_tools and self.scall is None:
                    name = lfm2_call_name(self.buf)
                    if name:
                        self.scall = ToolCall(name=name, arguments={})
                        out.append(Event("tool_start", call=self.scall))
                end = self._lfm2_end()
                if end < 0:
                    return out
                body, self.buf = self.buf[:end], self.buf[end + len(LFM2_CALL_END):]
                calls = parse_lfm2_tool_calls(body)
                if calls:
                    if self.scall is not None:
                        calls[0].id = self.scall.id
                        out.append(Event("tool_args", json.dumps(calls[0].arguments, ensure_ascii=False), call=self.scall))
                    out.extend(Event("tool_call", call=call) for call in calls)
                else:
                    out.append(Event("content", LFM2_CALL + body + LFM2_CALL_END))
                self.scall = None
                self.state, self.lead = "content", True

    def _feed_gemma(self, delta: str) -> list[Event]:
        self.buf += delta
        out = []
        markers, pattern = ((GEMMA_CONTENT_MARKERS, GEMMA_CONTENT_RE) if self.schemas
                            else (GEMMA_ORPHAN_MARKERS, GEMMA_ORPHAN_RE))
        while True:
            if self.gemma_opening:
                if GEMMA_THOUGHT.startswith(self.buf):
                    return out
                if self.buf.startswith(GEMMA_THOUGHT):
                    body = self.buf[len(GEMMA_THOUGHT):]
                    if GEMMA_CONTENT_RE.match(body):
                        # A second control token directly after the opener closes an empty channel.
                        self.buf, self.lead = body, True
                    elif body == "\r" or any(tag.startswith(body) for tag in GEMMA_CONTENT_MARKERS):
                        return out
                    else:
                        self.buf = body.removeprefix("\r\n") if body.startswith("\r\n") else body.removeprefix("\n")
                        self.state = "reasoning"
                self.gemma_opening = False
            if self.state == "reasoning":
                end = self.buf.find(GEMMA_THOUGHT_END)
                if end < 0:
                    keep = self._hold(self.buf, (GEMMA_THOUGHT_END,))
                    text, self.buf = self.buf[:len(self.buf) - keep], self.buf[len(self.buf) - keep:]
                    if text:
                        out.append(Event("reasoning", text))
                    return out
                if end:
                    out.append(Event("reasoning", self.buf[:end]))
                self.buf = self.buf[end + len(GEMMA_THOUGHT_END):]
                self.state, self.lead = "content", True
            elif self.state == "content":
                if self.lead:
                    self.buf = self.buf.lstrip("\r\n")
                    if not self.buf:
                        return out
                    self.lead = False
                if "<" not in self.buf:
                    if self.buf:
                        out.append(Event("content", self._track(self.buf)))
                    self.buf = ""
                    return out
                marker = pattern.search(self.buf)
                if marker is None:
                    keep = self._hold(self.buf, markers)
                    text, self.buf = self.buf[:len(self.buf) - keep], self.buf[len(self.buf) - keep:]
                    if text:
                        out.append(Event("content", self._track(text)))
                    return out
                if marker.start():
                    out.append(Event("content", self._track(self.buf[:marker.start()])))
                self.buf = self.buf[marker.end():]
                if marker.group() == GEMMA_CALL:
                    self.state = "gemma_call"
                    self.gemma_scan = _GemmaCallScan()
                elif self._in_code():
                    out.append(Event("content", self._track(marker.group())))
            elif self.state == "gemma_call":
                if self.stream_tools and self.scall is None:
                    name = gemma_call_name(self.buf)
                    if name:
                        self.scall = ToolCall(name=name, arguments={})
                        out.append(Event("tool_start", call=self.scall))
                end = self.gemma_scan.end(self.buf)
                if end < 0:
                    return out
                body, self.buf = self.buf[:end], self.buf[end + len(GEMMA_CALL_END):]
                name = gemma_call_name(body + GEMMA_CALL_END)
                call = parse_gemma_tool_call(body, self.schemas.get(name))
                if self.scall is not None:
                    call.id = self.scall.id
                    out.append(Event("tool_args", json.dumps(call.arguments, ensure_ascii=False), call=self.scall))
                out.append(Event("tool_call", call=call))
                self.scall = None
                self.state, self.lead = "content", True

    def discard_orphan_tail(self) -> None:
        """At a natural stop, suppress only a standalone Qwen4 control suffix outside quotes and code."""
        if not self._orphan_end or not self.line.strip() or self._in_code() or self._in_quoted_text():
            return
        # The held newline may itself complete a fence opener, including a tilde fence.
        snap = self._snap()
        self._track("\n")
        if not self.fence:
            self.buf = self.buf.rstrip("\r\n").removesuffix(self._orphan_end)
        self._restore(snap)

    def feed(self, delta: str, *, injected_close: bool = False, token_id: int | None = None) -> list[Event]:
        if self.call_format == "lfm2":
            return self._feed_lfm2(delta)
        if self.call_format == "gemma":
            return self._feed_gemma(delta)
        self.buf += delta
        # Basalt #3113. The same spelling produced by ordinary text tokens must survive.
        if self._qwen4_end_id is not None and delta.strip("\r\n"):
            self._orphan_end = ""
            if self._native_param_end:
                # More text after a control token needs the ordinary explicit closers.
                self._unclosed_candidate = False
            native_end = token_id == self._qwen4_end_id and delta == CALL_END
            self._native_param_end = native_end and self.state == "call" and self._unclosed_candidate and not self.bare
            if native_end and self.state == "content":
                self._orphan_end = next((tail for tail in QWEN4_ORPHAN_TAILS if self.buf.endswith(tail)), "")
        out: list[Event] = []
        while True:
            if self.state == "rcall":
                # #804: a `<tool_call>` inside the reasoning, with tools declared.  It is held whole (never streamed
                # as a call) until it ends: a declared name is then a tool call, anything else stays reasoning text.
                joined = self.buf.startswith(THINK_END)
                start = len(CALL_START) + (len(THINK_END) if joined else 0)
                body = self.buf[start:]
                end, think = call_end(body, hold=False), body.find(THINK_END)
                if end >= 0 and (think < 0 or think >= end):
                    call = None
                    # Keep the same validation for every call after a quoted boundary.
                    strict = self._inline_reasoning or joined or bool(self.pending and self.pending[0][0].startswith(THINK_END))
                    try:
                        block = body[:end].strip()
                        name = block[len(FUNC_START):].split(">", 1)[0].strip()
                        schema = self.schemas.get(name)
                        complete = block.startswith(FUNC_START) and block.endswith(FUNC_END)
                        if schema is not None and (not strict or complete):
                            call = parse_tool_call(body[:end], schema)
                            if self._inline_reasoning:
                                if (function_end(block) != len(block) or block.count(PARAM_START) != len(call.arguments)
                                        or not _declared_arguments(schema, call.arguments)):
                                    call = None
                            elif strict:
                                required = (schema.get("parameters") or {}).get("required")
                                if isinstance(required, list) and not all(key in call.arguments for key in required):
                                    call = None
                    except (ValueError, RecursionError):
                        pass
                    raw = self.buf[:start + end + len(CALL_END)]
                    if call is not None or self.pending:
                        self.pending.append([raw, call])    # settled by what follows it (see __init__)
                        if strict and call is None:
                            out += self._release(False)
                    else:
                        self._inline_reasoning = False
                        out.append(Event("reasoning", self._track(raw)))
                    self.buf = body[end + len(CALL_END):]
                    self.state = "reasoning"
                elif think >= 0:                     # the thinking ended inside it: it never was a call
                    out += self._release(False)
                    out.append(Event("reasoning", self._track(self.buf[:start + think])))
                    self.buf = body[think:]
                    self.state = "reasoning"
                elif len(body) > RCALL_MAX:          # a tag in the prose that never closes: stop holding the thinking back
                    out += self._release(False)
                    out.append(Event("reasoning", self._track(self.buf)))
                    self.buf = ""
                    self.state = "reasoning"
                else:
                    return out
            elif self.state == "reasoning":
                if self.pending:
                    # calls wait for what follows: more calls or whitespace keep them, `</think>` makes them acts,
                    # any other text means they were quoted
                    stripped = self.buf.lstrip()
                    if len(stripped) < len(self.buf):
                        self.pending[-1][0] += self.buf[:len(self.buf) - len(stripped)]
                        self.buf = stripped
                    if not self.buf:
                        return out
                    if self.buf.startswith(CALL_START):
                        self.state = "rcall"
                    elif self.buf.startswith(THINK_END):
                        # A quoted example inside an otherwise normal reasoning/answer pair
                        # must not become an action. Only rescue inline calls at natural EOF.
                        out += self._release(not self._inline_reasoning)
                    elif CALL_START.startswith(self.buf) or THINK_END.startswith(self.buf):
                        return out
                    else:
                        out += self._release(False)
                    continue
                i = self.buf.find(THINK_END)
                tool = self.buf.find(CALL_START) if self.schemas else -1
                if tool >= 0 and (i < 0 or tool < i):
                    if tool:
                        out.append(Event("reasoning", self._track(self.buf[:tool])))
                    if self._inline_reasoning_opener():
                        follower = self.buf[tool + len(CALL_START):].lstrip()
                        if FUNC_START.startswith(follower) and len(follower) < len(FUNC_START):
                            self.buf = self.buf[tool:]
                            return out
                        self._inline_reasoning = follower.startswith(FUNC_START)
                    if self._inline_reasoning or self._opener_ok():
                        self.buf = self.buf[tool:]
                        self.state = "rcall"
                    else:                            # mid-sentence, in a fence or in inline code: a quote
                        out.append(Event("reasoning", self._track(CALL_START)))
                        self.buf = self.buf[tool + len(CALL_START):]
                    continue
                if i < 0:
                    keep = self._hold(self.buf, (THINK_END, CALL_START) if self.schemas else (THINK_END,))
                    if len(self.buf) > keep:
                        out.append(Event("reasoning", self._track(self.buf[:len(self.buf) - keep])))
                        self.buf = self.buf[len(self.buf) - keep:]
                    return out
                if injected_close:
                    # A model tag held for lookahead is still reasoning. Only the server's
                    # delimiter (completed by this piece) closes even an unfinished code span.
                    quoted = i + len(THINK_END) <= len(self.buf) - len(delta)
                else:
                    quoted = self._quoted_think_end(i)
                if quoted is None:                   # held like a partial tag until the character after it is here
                    if i:
                        out.append(Event("reasoning", self._track(self.buf[:i])))
                        self.buf = self.buf[i:]
                    return out
                if not quoted and not injected_close:
                    joined = self._joined_call_after_quote(i)
                    if joined is not False:
                        if i:
                            out.append(Event("reasoning", self._track(self.buf[:i])))
                            self.buf = self.buf[i:]
                        if joined is None:
                            return out
                        self.state = "rcall"
                        continue
                if quoted:
                    # #537: a quoted `</think>` is reasoning text.
                    out.append(Event("reasoning", self._track(self.buf[:i + len(THINK_END)])))
                    self.buf = self.buf[i + len(THINK_END):]
                    continue
                if i:
                    out.append(Event("reasoning", self._track(self.buf[:i])))
                self.buf = self.buf[i + len(THINK_END):]
                self.state, self.lead = "content", True
                self._reset_track()                               # the answer's own text starts here
            elif self.state == "content":
                if self.lead:                                   # newlines right after </think> or a call
                    stripped = self.buf.lstrip("\n")
                    if not stripped:
                        self.buf = ""
                        return out
                    self.buf, self.lead = stripped, False
                # Qwen normally accepts explicit XML even without a schema. With tool_choice=none
                # the same syntax is plain answer text, including across streaming boundaries.
                i = self.buf.find(CALL_START) if self.allow_tool_calls else -1
                b, decided = self._bare_opener() if self.recover and self.schemas else (-1, False)
                if b >= 0 and (i < 0 or b < i):
                    # recover: <function=NAME> alone at the start of a line - the call without its <tool_call>.
                    # Until the name has arrived it is held.
                    j = b
                    while j > 0 and self.buf[j - 1] == "\n":
                        j -= 1
                    if j > 0 and self.buf[:j].strip():
                        out.append(Event("content", self._track(self.buf[:j])))
                    if not decided:
                        self.buf = self.buf[j:]
                        return out
                    self.buf = self.buf[b:]
                    self.state, self.bare = "call", True
                    continue
                if i < 0:
                    # Hold a partial tag AND the newlines before it: if a tool call follows, they are dropped,
                    # so emitting them early would make streamed and whole outputs differ.
                    j = len(self.buf) - self._hold(self.buf, (CALL_START,))
                    if self._orphan_end:
                        j = len(self.buf.rstrip("\r\n")) - len(self._orphan_end)
                    elif self._qwen4_end_id is not None and ("\n" in self.buf or "\r" in self.buf):
                        # Hold even a lone CR when CRLF is split across tokens.
                        j = min(j, len(self.buf) - self._hold(self.buf, QWEN4_ORPHAN_TAILS))
                    if self.recover and self.schemas:            # a line that may be becoming a bare <function=
                        k = self.buf.rfind("\n") + 1
                        tail = self.buf[k:]
                        if tail and FUNC_START.startswith(tail) and self._ok_at(k):
                            j = min(j, k)
                    while j > 0 and self.buf[j - 1] == "\n":
                        j -= 1
                    if j > 0:
                        out.append(Event("content", self._track(self.buf[:j])))
                        self.buf = self.buf[j:]
                    return out
                # #1058: an opener inside a code fence or inline code is text (a quoted example), never a call.  The
                # text before it decides, so streamed and whole outputs agree.  Mid-sentence openers still count.
                snap = self._snap()
                self._track(self.buf[:i])
                protected = self._in_code() or (self.repair_tail and self._in_quoted_text())
                leading = self.line.rstrip()
                self._tail_start = self.repair_tail and (not leading or leading.endswith(("。", "！", "？", ".", "!", "?")))
                self._restore(snap)
                if protected:
                    out.append(Event("content", self._track(self.buf[:i + len(CALL_START)])))
                    self.buf = self.buf[i + len(CALL_START):]
                    continue
                # A call is `<tool_call>` and then (after whitespace) `<function=`; the tag with anything else after
                # it is prose that names the format ("I'll use a <tool_call> block") - content, not a malformed call
                # that ends the request.  Until its follower has arrived it is held, like a partial tag.
                after = self.buf[i + len(CALL_START):].lstrip()
                kind = self._follower(after) if self.recover else None
                if kind in ("param", "json"):
                    if i and self.buf[:i].strip():
                        out.append(Event("content", self._track(self.buf[:i].rstrip("\n"))))
                    rest = self.buf[i + len(CALL_START):]
                    if kind == "param":                  # <parameter=NAME> as the opener: the call's <function=NAME>
                        at = len(rest) - len(after)
                        rest = rest[:at] + FUNC_START + after[len(PARAM_START):]
                    self.buf = rest
                    self.state = "call" if kind == "param" else "json"
                    continue
                if kind == "wait":
                    after = ""
                if after and not after.startswith(FUNC_START) and not FUNC_START.startswith(after):
                    if (self._tail_start or (self.recover and self.schemas and self._ok_at(i))) and after.startswith("<"):
                        if i:
                            out.append(Event("content", self._track(self.buf[:i])))
                        self.buf, self.state = self.buf[i:], "broken_call"
                        continue
                    out.append(Event("content", self._track(self.buf[:i + len(CALL_START)])))
                    self.buf = self.buf[i + len(CALL_START):]
                    continue
                if not after.startswith(FUNC_START):
                    j = i
                    while j > 0 and self.buf[j - 1] == "\n":
                        j -= 1
                    if j > 0:
                        out.append(Event("content", self._track(self.buf[:j])))
                        self.buf = self.buf[j:]
                    return out
                if i and self.buf[:i].strip():
                    out.append(Event("content", self._track(self.buf[:i].rstrip("\n"))))
                self._unclosed_candidate = bool(self.schemas) and (self.recover or self.repair_tail) and not self._has_text
                self.buf = self.buf[i + len(CALL_START):]
                self.state = "call"
            elif self.state == "broken_call":
                # PolyStrata b0dfd379 / 461eeedf (MIT, see NOTICE): withhold only a terminal, unreadable attempt.
                # If the model carries on with prose, the markup remains part of that answer.
                close = self.buf.find(CALL_END, len(CALL_START))
                if 0 <= close <= RCALL_MAX:
                    repaired = _repair_function_opener(self.buf[len(CALL_START):close], self.schemas)
                    if repaired is not None:
                        self.buf = repaired + self.buf[close:]
                        self.state = "call"
                        continue
                if close >= 0 and self.buf[close + len(CALL_END):].strip():
                    end = close + len(CALL_END)
                elif len(self.buf) > RCALL_MAX:
                    end = len(self.buf)
                else:
                    return out
                out.append(Event("content", self._track(self.buf[:end])))
                self.buf, self.state = self.buf[end:], "content"
            elif self.state == "json":
                # recover: `{"name": ..., "arguments": {...}}` inside the wrapper is the call once its </tool_call> has
                # arrived and it names a declared tool; anything else is the text it is
                i = self.buf.find(CALL_END)
                if i < 0:
                    return out
                call = json_tool_call(self.buf[:i].strip(), self.schemas)
                if call is None:
                    if self.repair_tail:
                        self.buf, self.state = CALL_START + self.buf, "broken_call"
                        continue
                    out.append(Event("content", self._track(CALL_START + self.buf[:i + len(CALL_END)])))
                else:
                    out.append(Event("tool_call", call=call))
                    self._has_text = True
                self.buf = self.buf[i + len(CALL_END):]
                self.state, self.lead = "content", call is not None
            else:
                drop = None
                if self._unclosed_candidate and len(self.buf) > RCALL_MAX:
                    self._unclosed_candidate = False
                if self.bare:                       # no wrapper: the call ends at its </function>; a stray
                    i = self._function_end()        # </tool_call> after it is the wrapper's closer, dropped
                    if i >= 0:
                        after = self.buf[i:].lstrip()
                        if after.startswith(CALL_END):
                            drop = len(self.buf[i:]) - len(after) + len(CALL_END)
                        elif after and not CALL_END.startswith(after):
                            drop = 0
                else:
                    i = self._wrapped_call_end()
                    if i >= 0:
                        drop = len(CALL_END)
                    if self.recover or CALL_START in self.buf:
                        f = self._function_end()    # </function> (or opens as <parameter=NAME>)
                        nxt = self.buf[f:].lstrip() if f >= 0 else ""
                        if nxt.startswith(CALL_START):
                            # A missing wrapper close must not bind the next
                            # function's arguments to the current function.
                            i, drop = f, 0
                        elif self.recover and nxt.startswith(PARAM_START) and self._follower(nxt) == "param":
                            at = len(self.buf) - len(nxt)
                            self.buf = self.buf[:at] + FUNC_START + nxt[len(PARAM_START):]
                            nxt = self.buf[at:]
                        if self.recover and nxt.startswith(FUNC_START):
                            i, drop, self.batch = f, 0, True
                if self.stream_tools:
                    if i >= 0:
                        whole, self.buf = self.buf, self.buf[:i]     # scan only the body
                        final, self._final = self._final, True       # this body's end is already known
                        out += self._scan()
                        out += self._close_scan()
                        self.buf, self._final = whole, final
                    else:
                        out += self._scan()
                if i < 0 or drop is None:
                    if self.stream_tools:
                        self._compact_scan_body()
                    return out
                body = self.buf[:i]
                self.buf = self.buf[i + drop:]
                batch, self.batch = self.batch, False
                out += self._finish_call(body)
                if batch and out[-1].kind == "tool_call":
                    self.state, self.lead = "call", False

    def finish(self, reason: str | None = None) -> list[Event]:
        """End of generation: flush whatever is held (an unterminated tool call is returned as content; one that was
        already announced stays unfinished: its JSON is not closed and no "tool_call" follows it, #211).  `reason` is
        how the turn ended: calls waiting from the reasoning become real calls only on a natural stop (None = stop);
        a turn cut by max tokens (or cancelled, or failed) keeps them as reasoning text (#1058)."""
        if self.call_format in ("lfm2", "gemma"):
            call_state = "gemma_call" if self.call_format == "gemma" else "lfm_call"
            call_mark = GEMMA_CALL if self.call_format == "gemma" else LFM2_CALL
            if self.state == call_state and self.scall is not None:
                self.buf = ""
                return []
            text = call_mark + self.buf if self.state == call_state else self.buf
            if self.call_format == "gemma" and self.gemma_opening and text == GEMMA_THOUGHT:
                text = ""
            kind = "reasoning" if self.state == "reasoning" else "content"
            self.buf = ""
            return [Event(kind, text)] if text else []
        out = []
        self._restore_scan_body()
        if (self.state == "call" and self._unclosed_candidate and len(self.buf) <= RCALL_MAX
                and reason in (None, "stop")):
            # Ordinary tokens can close a call on a line of their own. Only the inline form needs a native ID.
            repaired = _restore_parameter_closers(self.buf, self.schemas, native_end=self._native_param_end)
            if repaired is not None:
                self.buf = repaired
        self._unclosed_candidate = False
        if self.buf and self.state in ("call", "rcall"):
            self._final = True
            out += self.feed("")
        self._restore_scan_body()
        if self.pending:
            out += self._release(reason in (None, "stop") and self.state == "reasoning" and not self.buf)
        if self.state == "call" and self.bare and function_end(self.buf) >= 0:
            i = function_end(self.buf)          # recover: a bare call is whole at its </function>
            body, rest = self.buf[:i], self.buf[i:].strip()
            self.buf = ""
            out += self._finish_call(body)
            if rest and not CALL_END.startswith(rest):
                out.append(Event("content", self._track(rest)))
            return out
        if self.state == "call" and self.stream_tools and self.scall is not None:
            out += self._scan()                 # the output ended inside a call that was already announced
            if self.ss == "done":               # only its </tool_call> is missing: the call itself is whole
                out.append(Event("tool_call", call=self.scall))
            self.buf = ""
            self._reset_scan()
            return out
        if self.state == "reasoning" and self.buf == THINK_END:   # the output ends on a held `</think>`: its end
            self.buf, self.state = "", "content"
        if self.buf:
            # an unfinished call inside the reasoning (#804) is reasoning text, never a call
            kind = {"reasoning": "reasoning", "rcall": "reasoning", "content": "content"}.get(self.state, "content")
            text = CALL_START + self.buf if self.state in ("call", "json") and not self.bare else self.buf
            out.append(Event(kind, text))
            self.buf = ""
        return out

    def _finish_call(self, body: str) -> list[Event]:
        """A whole call body in the template's form -> its tool_call event.  With recover, one that still does not
        parse is the text it is instead of an error that ends the request."""
        name = body.strip()[len(FUNC_START):].split(">", 1)[0].strip()
        bare, self.bare = self.bare, False
        if self.schemas and name not in self.schemas:
            self._reset_scan()
            self.state = "content"
            return [Event("content", self._track(body if bare else CALL_START + body + CALL_END))]
        try:
            call = parse_tool_call(body, self.schemas.get(name))
        except ValueError:
            if not self.recover:
                raise
            self._reset_scan()
            self.state = "content"
            return [Event("content", self._track(body if bare else CALL_START + body + CALL_END))]
        if self.scall is not None:
            call.id = self.scall.id
        self._reset_scan()
        self.state, self.lead = "content", True
        self._has_text = True
        return [Event("tool_call", call=call)]


class InklingOutputParser:
    """Read Inkling's explicit reasoning, answer and tool channels."""

    pending = ()
    rescued = refused = 0

    def __init__(self, tools=None):
        from serve.inkling_dialect import InklingDialect
        self._dialect = InklingDialect()
        self.schemas = {tool["name"]: tool for tool in tools or [] if tool.get("name")}

    @property
    def state(self) -> str:
        state = self._dialect.state
        if state == "think":
            return "reasoning"
        if state in ("think_end", "text", "text_end"):
            return "content"
        return state

    @property
    def buf(self) -> str:
        return self._dialect.buf

    def _events(self, chunks) -> list[Event]:
        from serve.inkling_dialect import ToolFrame

        events = []
        for kind, text in chunks:
            call = None
            if kind == "content" and isinstance(text, ToolFrame):
                body = text[len(CALL_START):-len(CALL_END)].strip()
                if body.startswith(FUNC_START) and function_end(body) == len(body):
                    name = body[len(FUNC_START):].partition(">")[0].strip()
                    if name in self.schemas:
                        call = parse_tool_call(body, self.schemas[name])
                else:
                    call = json_tool_call(body, self.schemas)
            if call is None:
                events.append(Event(kind, text))
            else:
                events.extend((Event("tool_start", call=call),
                               Event("tool_args", json.dumps(call.arguments, ensure_ascii=False), call=call),
                               Event("tool_call", call=call)))
        return events

    def feed(self, text: str) -> list[Event]:
        return self._events(self._dialect.feed_channels(text))

    def feed_token(self, text: str, is_special: bool) -> list[Event]:
        return self._events(self._dialect.feed_token(text, is_special=is_special))

    def finish(self, reason: str | None = None) -> list[Event]:
        return self._events(self._dialect.feed_channels(final=True, reason=reason))
