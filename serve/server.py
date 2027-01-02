"""serve/server.py - plan v0.3 P8: OpenAI and Anthropic endpoints over any engine that maps token ids to tokens.

    python -m serve.server --engine mock --port 8095            (a scripted engine, for clients and tests)
    python run.py --port 18080                                  (the configured TinyStrata engine)

Endpoints: POST /v1/chat/completions (OpenAI, stream and non-stream), POST /v1/chat/token-count (prompt planning),
POST /v1/messages (Anthropic, stream and
non-stream), POST /v1/responses (Responses API), GET /v1/models, GET /models, GET /props, GET /slots, GET /health, GET /mcp. One sequence at a time behind a FIFO (plan: one resident sequence).
Tools from MCP servers (serve/mcp.py, `"mcp_servers"` in the config or --mcp-config) are offered only to requests that
ask for them with `"strata_mcp": true`; other clients see exactly the API they always saw.
Images (optional, when the config has a "vision" entry): OpenAI image_url parts and Anthropic image blocks (base64
data, http(s) URLs or local file paths) go through `strata-vision` (the model's mmproj file) and reach the engine as
embeddings (`GENI`).  JPEG/PNG/BMP/GIF go straight in; WebP, TIFF, AVIF, ... (agents like omp send WebP) are
converted to PNG first with Pillow.
Explicit output limits that exceed the engine's context are REJECTED with 400, never truncated.
An omitted limit defaults to 32768 (bounded by remaining context); explicit 0 or -1 means the remaining context.

The engine boundary is `Engine.generate(prompt_ids, max_new, sampling, cancel) -> iterator of token ids`.
`StrataEngine` keeps one `strata --serve` process resident (weights, expert arena and VRAM tier load once) and
talks to it over stdin/stdout; `MockEngine` is a scripted stand-in that makes every API path testable without a GPU.
"""
from __future__ import annotations

import argparse
import contextlib
import collections
import base64
import hashlib
import hmac
import codecs
import copy
import ctypes
import json
import math
import os
import queue
import re
import select
import signal
import socket
import socketserver
import stat
import struct
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterator, Protocol
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))   # run as a script as well as a module
from serve.frontend import (CALL_END, THINK_END, ChatTemplate, Event, InklingOutputParser, OutputParser, anthropic_to_messages,  # noqa: E402
                            effort_kwargs, forced_call, gemma_model_turn, images_of, literal_tags, mark_think_literals, openai_to_messages,
                            tool_choice_of, unmark_think_literals)
from serve.mcp import McpCancelled, hub_from_config  # noqa: E402
from serve import PRODUCT_VERSION, USER_AGENT, config  # noqa: E402
from serve.stdio import print_diagnostic
from serve import inkling_vision  # noqa: E402
from serve import vision_memory  # noqa: E402
from serve.tinyconfig import clover_vision_enabled, single_gpu_index  # noqa: E402
from serve import logit_bias as bias_api  # noqa: E402
from serve.winjob import start_contained  # noqa: E402
from serve.structured import StructuredOutputError, prepare_format, validated_json  # noqa: E402
from serve import responses as responses_api  # noqa: E402
from serve import thinking as thinking_api  # noqa: E402
from serve import qwen4_runtime as qwen4  # noqa: E402
from serve.responses import ResponsesError, error_body as responses_error_body  # noqa: E402
from serve.model_switch import ModelControlError, ModelSwitcher  # noqa: E402

IM_END = "<|im_end|>"
IMAGE_PAD = "<|image_pad|>"
SUPPORT_URL = "https://github.com/kbc20f11/TinyStrata/issues"


def popen(what: str, args: list, **kw):
    """#735: subprocess.Popen, but Windows' refusal to start a program (WinError 4551, or 1260 when a policy blocks it:
    Smart App Control on a clean Windows 11 blocks an exe that is not signed) is said in words instead of a bare
    OSError."""
    # These are pipe-driven background workers. A GUI/no-console launcher
    # otherwise gives each console executable its own window on Windows;
    # closing that window kills the resident engine or image encoder.
    if os.name == "nt":
        kw["creationflags"] = kw.get("creationflags", 0) | subprocess.CREATE_NO_WINDOW
    try:
        return start_contained(args, **kw)
    except OSError as e:
        if getattr(e, "winerror", None) in (4551, 1260):
            raise OSError(f"Windows が{what}の起動をブロックしました（{args[0]}、WinError {e.winerror}）。"
                          "Windows セキュリティの保護の履歴とファイルの配布元を確認してください。"
                          "管理対象の PC では管理者にお問い合わせください。") from e
        raise


def listen_problem(host: str, port: int, e: OSError) -> str:
    """#769: why the server cannot listen.  Only an address that is taken says "already in use"; anything else (a port
    Windows keeps reserved, an address this PC does not have, no permission) says what the OS said."""
    import errno
    code = getattr(e, "winerror", None) or e.errno
    if code in (errno.EADDRINUSE, 10048):
        return (f"ポート {port} は使用中です。TinyStrata がすでに起動していないか確認してください。"
                "別のポートを使う場合は --port で指定してください。")
    what = e.strerror or str(e)
    if code in (10013, errno.EACCES):
        hint = "予約済みのポートか、アクセスが制限されている可能性があります。--port で別のポートを指定してください。"
    elif code in (10049, errno.EADDRNOTAVAIL):
        hint = f"{host} はこの PC のアドレスではありません。モデル設定の host または --host を確認してください。"
    else:
        hint = "--host と --port を確認してください。"
    return f"{host}:{port} で待ち受けを開始できません。{what} [{code}]。{hint}"


def combined_embeddings_path(vision_dir: Path, nbytes: int) -> Path:
    """#874: where one request's combined image-embeddings file goes.  Every request with images rewrites it (it is
    deleted after the request), which on a disk is steady heavy writing: on Linux it goes to /dev/shm when that has
    room (the engine reads it back at once), on Windows the file is opened short-lived (the cache is not forced out
    to the drive).  Anywhere else, or when /dev/shm is too small (Docker's default is 64 MB), it stays in the encoder's
    own directory, as before."""
    name = f"req-{uuid.uuid4().hex[:12]}.sve"
    shm = Path("/dev/shm")
    if os.name != "nt" and shm.is_dir() and os.access(shm, os.W_OK):
        try:
            if shutil.disk_usage(shm).free > 2 * nbytes + (16 << 20):
                return shm / f"strata-vision-{os.getpid()}-{name}"
        except OSError:
            pass
    return Path(vision_dir) / name


def write_temporary(path: Path, parts: list) -> None:
    """#874: write `parts` (files) one after the other into `path`; on Windows with FILE_ATTRIBUTE_TEMPORARY
    (os.O_SHORT_LIVED), so the file normally never reaches the drive before it is deleted."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0) | getattr(os, "O_SHORT_LIVED", 0)
    with os.fdopen(os.open(path, flags, 0o600), "wb") as f:
        for part in parts:
            f.write(Path(part).read_bytes())
# #458: the trailing effort turn ("effort_position": "end"); low is the template's own sentence, medium (which the
# template says nothing for: no xhigh sentence is medium there) says it, since the xhigh one stays at the top
EFFORT_TURN = "<|im_start|>system\n{}<|im_end|>\n"
EFFORT_TEXT = {"low": "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the "
                      "conclusion without unnecessary elaboration.",
               "medium": "Reasoning effort is set to medium. Think as much as the task needs, without unnecessary "
                         "elaboration.",
               # the template's own xhigh sentence (chat_template.jinja), which #728's recovery swaps for the low one
               "xhigh": "Reasoning effort is set to xhigh. Please think carefully through the task, validate key "
                        "assumptions, consider plausible alternatives, and prioritize correctness, consistency, and "
                        "clarity in the final answer."}
VISION_START = "<|vision_start|>"
# #606: a reply that repeats one token this many times in a row is ended there ("length"): a model in a loop, or a
# broken state that answers one token forever (an issue saw 36,689 tokens of "!"). The config's "repeat_stop_tokens"
# sets it; 0 turns it off.
REPEAT_STOP_TOKENS = 256
ANSWER_RESERVE_MIN = 512      # #984: the tokens kept for the answer when a thinking budget is cut down to fit max_tokens
_INKLING_HOLD = object()       # private sampling key, never accepted from a JSON request
# #123: what closes the thinking when it reaches reasoning_budget_tokens (the model's own end-of-thinking tag after it)
# #1053 ("reasoning_close_retry", default on for Clover): a reply ending inside <think>, with no answer
# and no call, is continued once with the thinking closed (the same way the budget's wrap-up closes it)
REASONING_CLOSE = "\n</think>\n\n"
REASONING_WRAP_TEXT = "\n\nI have thought about this long enough; time to give my answer."
REASONING_WRAP_UP = REASONING_WRAP_TEXT + REASONING_CLOSE
QWEN4_REASONING_WRAP_UP = REASONING_WRAP_TEXT + THINK_END
# #728: opt-in handling of reasoning that repeats whole passages (which the single-token guard above cannot see).
# "reasoning_loop_recovery": "stop" ends the reply there; "recover" (or true) goes on from the same output with the
# low-effort instruction in place of the xhigh one.  Both off by default.
HIGH_EFFORT = EFFORT_TEXT["xhigh"]
LOW_EFFORT = EFFORT_TEXT["low"]
LOOP_CHECK_EVERY = 512           # output tokens between two looks at the reasoning (at a clean parser boundary)
LOOP_COVERAGE = 0.25             # the share of the last 2,000 words inside 12-word passages seen three times
LOOP_HISTORY_WORDS = 30000       # how far back the passages are counted (bounds the cost of a look)
LOOP_TAIL_CHARS = 2048           # chars at the end of the reasoning also checked for a short period (#1753)
LOOP_TAIL_PERIOD = 64            # a period at most this long in that tail reads as a fully repeated window


def reasoning_repeat_coverage(text):
    """Coverage of recent words by 12-word passages seen at least three times.

    Only reasoning is supplied. The history (the last LOOP_HISTORY_WORDS words) detects repeated verification passes
    separated by long code drafts; the recent window excludes old repetitions.  #1753: a loop can also be one long
    word (a 24k-digit string cycling an 11-digit pattern): the word split makes it a single word and no word count
    grows, and #606's token run never grows either (the tokenizer has no multi-digit tokens), so before the word
    count the last LOOP_TAIL_CHARS chars are checked for a period of at most LOOP_TAIL_PERIOD, and a periodic tail
    reads as full coverage: it is all of the recent output, repeated.
    """
    tail = text[-LOOP_TAIL_CHARS:].lower()
    if len(tail) == LOOP_TAIL_CHARS and any(tail[p:] == tail[:-p] for p in range(1, LOOP_TAIL_PERIOD + 1)):
        return 1.0
    words = re.findall(r"\w+|[^\w\s]", text.lower())[-LOOP_HISTORY_WORDS:]
    width, window = 12, 2000
    if len(words) < window:
        return 0.0
    grams = [tuple(words[i:i + width]) for i in range(len(words) - width + 1)]
    counts = collections.Counter(grams)
    start = max(0, len(words) - window)
    covered = set()
    for i in range(start, len(grams)):
        if counts[grams[i]] >= 3:
            covered.update(range(i, i + width))
    return len(covered) / (len(words) - start)


def focused_recovery_prompt(tok, ids, generated):
    """The prompt's ids with the xhigh effort sentence of the first system message replaced by the low one, then
    every token generated so far.  A splice of token ids: the prompt is never decoded and encoded again, so a literal
    `</think>` or vision marker in it (#537, #554) stays what it was.  None when the sentence is not there as whole
    tokens in the first system message (a user's text never counts).  No answer or end-of-thinking is inserted."""
    end = tok.encode(IM_END, parse_special=True)
    if len(end) != 1 or end[0] not in ids:
        return None
    head = ids[:ids.index(end[0])]
    if not tok.decode(head).startswith("<|im_start|>system\n"):
        return None
    old, new = tok.encode(HIGH_EFFORT, parse_special=False), tok.encode(LOW_EFFORT, parse_special=False)
    for i in range(len(head) - len(old) + 1):
        if head[i:i + len(old)] == old:
            return ids[:i] + new + ids[i + len(old):] + list(generated)
    return None


def qwen4_recovery_prompt(tok, ids, generated, *, effort_end):
    """Match only Qwen4's native effort turn, including the punctuation merged by BPE with the tool header."""
    formats = ((EFFORT_TURN + "<|im_start|>assistant\n<think>",) if effort_end else
               (EFFORT_TURN, "<|im_start|>system\n{}\n\n# Tools"))
    for form in formats:
        for level in ("high", "xhigh"):
            old = tok.encode(form.format(f"Reasoning effort is set to {level}."), parse_special=True)
            at = len(ids) - len(old) if effort_end else 0
            if at < 0 or ids[at:at + len(old)] != old:
                continue
            new = tok.encode(form.format("Reasoning effort is set to low."), parse_special=True)
            if len(new) <= len(old):  # keep the original context and completion budget valid
                return ids[:at] + new + ids[at + len(old):] + list(generated)
    return None


TOOL_TAIL_RETRY_NOTE = (
    "\nA tool call at the end of the answer could not be read and was not run. "
    "Continue from the text already written, without repeating it. "
    "If a tool is needed, write a complete call to one of the offered tools. "
    "Otherwise continue in plain text."
)


def tool_tail_recovery_prompt(tok, prompt, generated, tail):
    """Keep the generated prefix intact and add the retry note only to the first ChatML system message."""
    end = tok.encode(IM_END, parse_special=True)
    if len(end) != 1 or end[0] not in prompt:
        return None
    i = prompt.index(end[0])
    if not tok.decode(prompt[:i]).startswith("<|im_start|>system\n"):
        return None
    if hasattr(tok, "token_bytes"):
        raw_tail = tail.encode("utf-8")
        end_at = len(raw_tail)
        cut = len(generated)
        while end_at and cut:
            cut -= 1
            piece = tok.token_bytes(generated[cut])
            if not raw_tail.endswith(piece, 0, end_at):
                return None
            end_at -= len(piece)
        if end_at:
            return None
        kept = generated[:cut]
    else:
        text = tok.decode(generated)
        if not text.endswith(tail):
            return None
        kept = tok.encode(text[:-len(tail)], parse_special=True)
        if generated[:len(kept)] != kept:
            return None
    note = tok.encode(TOOL_TAIL_RETRY_NOTE, parse_special=False)
    return prompt[:i] + note + prompt[i:] + kept


LOOPBACK_NAMES = ("localhost", "127.0.0.1", "::1")
QUEUE_BEAT_S = 10.0         # a request waiting for the single turn sends a keep-alive this often (#1619)
KEEPALIVE_S = 10.0          # a held-back tool argument leaves the stream quiet: ping at least this often
CTX_SLACK = 8               # `strata --serve` rejects prompt + max_new + 8 > context: keep the same margin here
# The live tok/s is a rate over a window, not a mean since the first token: a mean reads ~1/elapsed at the first
# token (the Monitor showed five-digit numbers) and then undershoots for the first second of every answer.
RATE_WINDOW_S = 2.0
RATE_MIN_SPAN_S = 0.25      # younger than this there is no rate yet: the mean so far, with the span floored here
RATE_SAMPLE_S = 0.05
RATE_SAMPLES = 64          # time buckets retain >2 seconds even at thousands of tokens/s
LIVE_STATS_INTERVAL_S = 0.1


def note_rate_sample(samples, now, generated):
    """Keep the first anchor and a moving end inside each bounded 50 ms bucket."""
    if len(samples) > 1 and now - samples[-2][0] < RATE_SAMPLE_S:
        samples[-1] = (now, generated)
    else:
        samples.append((now, generated))


def measured_token_rate(generated, first, samples, now):
    """Observed tokens over the last two seconds, including a quiet current tail."""
    if first is None:
        return 0.0
    age = max(0.0, now - first)
    if age < RATE_MIN_SPAN_S:
        return max(0.0, generated / RATE_MIN_SPAN_S)
    oldest = next(((t, n) for t, n in samples if now - t <= RATE_WINDOW_S), None)
    if oldest is None:
        return 0.0  # no newly observed token in the window; never fall back to a lifetime average
    return max(0.0, (generated - oldest[1]) / max(RATE_MIN_SPAN_S, now - oldest[0]))


class LiveStreamStats:
    """Request-owned observations; never consult shared status, text length or hardware."""
    def __init__(self):
        self.started = time.monotonic()
        self.first = None
        self.generated = 0
        self.samples = collections.deque(maxlen=RATE_SAMPLES)
        self.last_sent = None

    def observe(self, generated):
        now = time.monotonic()
        if self.first is None and generated > 0:
            self.first = now
            self.samples.append((now, 0))
        self.generated = generated
        if self.first is not None:
            note_rate_sample(self.samples, now, generated)

    def snapshot(self, *, force=False, done=False):
        now = time.monotonic()
        if not force and self.last_sent is not None and now - self.last_sent < LIVE_STATS_INTERVAL_S:
            return None
        self.last_sent = now
        return {"generated": self.generated,
                "tok_s": round(measured_token_rate(self.generated, self.first, self.samples, now), 1)
                         if self.first is not None else None,
                "elapsed_s": round(max(0.0, now - self.started), 3),
                "first_token_s": round(max(0.0, self.first - self.started), 3) if self.first is not None else None,
                "done": done}


# #481: a running request whose engine prints nothing (no T, PP or any other line) for this long has lost step with the
# server (the engine's main thread waits, untimed, for its next command): the engine is ended and the request fails;
# the next request starts it again.  The config's "engine_silence_s" sets it (0: wait forever, as before).
ENGINE_SILENCE_S = 300.0
# A connected SSE client that stops reading can fill its socket buffer while
# holding the inference turn. Bound an individual blocked write, not generation
# or prefill time; 0 retains the previous unbounded-write behavior.
STREAM_WRITE_TIMEOUT_S = float(os.environ.get("STRATA_STREAM_WRITE_TIMEOUT_S", "60") or 0)
# Disk sessions: the longest allowance an engine may announce (`SWAIT <phase> <s>`) for one step that blocks in a
# single call (a file flush, the host->device transfer); the engine's own bound is the same (session_phase_limit_s).
SESSION_WAIT_MAX_S = 3600
# ... except while a prompt is read: a PP line comes once per chunk (up to 32768 tokens with --prefill auto, issue
# #282), and the slowest PCs read ~100 tok/s, so a first chunk can take minutes before the first line.  Until the first
# PP the wait adds the chunk's tokens at PP_FLOOR_TOK_S; after one, a chunk may take PP_SLACK x the last one's time.
PP_CHUNK_MAX = 32768
PP_FLOOR_TOK_S = 50.0
PP_SLACK = 3.0
# Reads that had no timeout (#1317).  A blocking read of the image encoder's pipe or of the engine's READY line that
# never returned held the request turn for good: the engine then sat idle in its command loop, so no watchdog could
# fire and every later request queued behind it (the "lost step" class of #481).  Generous on purpose: a cold model
# load, a slow disk or a slow CPU encode is not a hang.  During a model load, new log data or reads renew the
# inactivity window up to a separate total startup limit.
# STRATA_ENGINE_READY_S / STRATA_VISION_READY_S / STRATA_VISION_ENCODE_S override them (0 = wait for ever, as before).


def _timeout_env(name: str, default: float) -> float | None:
    try:
        v = float(os.environ.get(name, default))
    except ValueError:
        v = default
    if not math.isfinite(v):
        v = default
    return None if v <= 0 else v


# #1317 part 2: the quick watchdog for a FROZEN engine.  engine_silence_s (above) is generous on purpose: a slow PC reads a
# prompt chunk for minutes without a line.  But an engine that prints nothing for ENGINE_STALL_S and also uses no CPU time and
# moves no bytes of I/O in that time is not slow, it is idle or frozen (a deadlock in a CUDA call, a driver stall, a lost
# step), and waiting longer cannot help: it is ended, and the next request starts it again.  An engine that is silent but
# still working is never ended by this, only reported once (the recommendation: engine_silence_s, or this variable).
# STRATA_ENGINE_STALL_S overrides it (0 = off).  Needs psutil (setup installs it); without it nothing is ended.
ENGINE_STALL_S = _timeout_env("STRATA_ENGINE_STALL_S", 90.0)
STALL_CPU_EPS_S = 0.5       # CPU seconds the engine may use in the whole stall window and still count as frozen
STALL_IO_EPS_B = 1 << 20    # bytes read or written in that window


def engine_frozen(base: tuple[float, int], now: tuple[float, int]) -> bool:
    """#1317: True when two (cpu seconds, io bytes) samples of the engine show no work between them."""
    return (now[0] - base[0]) <= STALL_CPU_EPS_S and (now[1] - base[1]) <= STALL_IO_EPS_B


VISION_READY_S = _timeout_env("STRATA_VISION_READY_S", 300.0)
VISION_ENCODE_S = _timeout_env("STRATA_VISION_ENCODE_S", 300.0)
ENGINE_READY_S = _timeout_env("STRATA_ENGINE_READY_S", 900.0)
READY_POLL_S = 5.0
READY_CEILING_S = 2 * 60 * 60
# A stalled client must release its handler and any acquired generation turn.
# This bounds each socket operation, not the duration of a working request.
# Ported from aflin/momoe e7fe3200; zero keeps unbounded peer waits.
PEER_STALL_S = _timeout_env("STRATA_PEER_STALL_S", 120.0)


class _ReadyDeadline:
    """Allow a slow model load to finish while bounding a startup that never reports READY."""

    def __init__(self, window_s, probe):
        self.window = window_s
        self.probe = probe
        self.poll_interval = min(READY_POLL_S, window_s / 2)
        self.started = time.monotonic()
        self.deadline = self.started + window_s
        self.ceiling = self.started + max(READY_CEILING_S, 4 * window_s)
        self.next_probe = self.started + self.poll_interval
        self.counters = probe()

    def wait_seconds(self) -> float:
        now = time.monotonic()
        if now >= self.ceiling:
            return 0.0
        if now >= min(self.deadline, self.next_probe):
            sample = self.probe()
            now = time.monotonic()
            if any(old is not None and new is not None and new > old for old, new in zip(self.counters, sample)):
                self.deadline = now + self.window
            # Retain the last high-water mark if a counter becomes unavailable or resets.
            self.counters = tuple(old if new is None or (old is not None and old > new) else new
                                  for old, new in zip(self.counters, sample))
            self.next_probe = now + self.poll_interval
        return min(self.ceiling, self.deadline, self.next_probe) - now

    def timeout_reason(self) -> str:
        if time.monotonic() >= self.ceiling:
            return f"the engine did not report READY before the {self.ceiling - self.started:g} s startup limit"
        return f"the engine did not report READY within {self.window:g} s without loading progress"


# ------------------------------------------------------------------------------------------------ engines
class Engine(Protocol):
    max_context: int
    def generate(self, ids: list[int], max_new: int, sampling: dict, cancel: threading.Event) -> Iterator[int]: ...


class MockEngine:
    """Replays a scripted completion (text) as token ids, one per step, then the end-of-turn token.  Given a list of
    scripts, each request gets the next one and the last one repeats (a tool call, then the answer after it)."""

    def __init__(self, tokenizer, script: str | list[str], max_context: int = 32768, delay_s: float = 0.0):
        self.tok, self.max_context, self.delay = tokenizer, max_context, delay_s
        end = tokenizer.encode(IM_END, parse_special=True)
        self.scripts = [tokenizer.encode(x, parse_special=True) + end for x in ([script] if isinstance(script, str)
                                                                                 else script)]
        self.script, self.turns = self.scripts[0], 0
        self.last_prompt: list[int] = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.last_prompt = list(ids)
        self.last_embeddings = embeddings
        if len(self.scripts) > 1:
            self.script = self.scripts[min(self.turns, len(self.scripts) - 1)]
            self.turns += 1
        for t in self.script[:max_new]:
            if cancel.is_set():
                return
            if self.delay:
                time.sleep(self.delay)
            yield t


class EngineDied(RuntimeError):
    """The engine process ended in the middle of a request (issue #27: on Linux, the out-of-memory killer)."""


class EngineStarting(RuntimeError):
    """The engine is (re)starting and has not said READY yet (#344): no context size to plan a request with - a 503,
    not a 400 about the prompt."""


class ClientGone(Exception):
    """#1999: the client hung up while its request was being prepared (an image URL downloading, a picture encoding or
    waiting for its turn): nothing is left to answer."""


class ModelBusy(RuntimeError):
    """Explicit model controls must not interrupt active or queued requests."""


class EngineSilent(EngineDied):
    """#481: the engine said nothing for too long during a request (or never acknowledged a STOP): the two sides lost
    step - the engine waiting for its next command, the server for this request's end - and the server ended it.  An
    EngineDied, so the request ends with an error and the next one starts the engine again."""


class EngineNonFinite(ValueError):
    """#879: the engine's DONE (or a slot's BDONE) said `nonfinite`: a window's logits held a NaN or an infinity.  The
    engine wrote none of that window's tokens and drops every cached state that may carry the poison, so its next
    request reads the prompt from token 0.  Service.run sends a request that had produced nothing yet once more, and
    ends one that had started (as "length").  A ValueError, so a stream that has started reports it as an error event."""


class SessionRefused(ValueError):
    """Disk sessions: the engine refused or failed a SAVE / RESTORE and is still in step (`SERR <kind> <published>
    <reason>`).  `kind` is the engine's category - invalid (400), storage (507), memory (503), io (500); `published`:
    a save whose new file already replaced the old one before a later step (the folder flush) failed."""

    STATUS = {"invalid": 400, "storage": 507, "memory": 503, "io": 500}

    def __init__(self, kind: str, message: str, published: bool = False):
        super().__init__(message)
        self.kind = kind if kind in self.STATUS else "io"
        self.published = published

    @property
    def status(self) -> int:
        return self.STATUS[self.kind]


class EngineStuck(RuntimeError):
    """A native model or image process still owns resources after shutdown was attempted."""


def owns_live_process(worker) -> bool:
    proc = getattr(worker, "proc", None)
    return proc is not None and proc.poll() is None


def stop_native_process(proc, name: str, quit_wait: float | None, kill_wait: float, *, terminate_wait: float = 0):
    def quit():
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.stdin.close()  # Windows' detached stdin reader must see EOF before shutdown.

    # After a terminal protocol failure the engine may no longer read stdin.
    attempts = [] if quit_wait is None else [(quit, quit_wait)]
    if terminate_wait:
        attempts.append((proc.terminate, terminate_wait))
    attempts.append((proc.kill, kill_wait))
    for action, timeout in attempts:
        if proc.poll() is not None:
            return
        try:
            action()
            proc.wait(timeout=timeout)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
    if proc.poll() is None:
        raise EngineStuck(f"{name} is still releasing GPU/RAM; retry unloading after it exits")


class GpuBusy(RuntimeError):
    """The model is unloaded and the GPU has less free VRAM than min_free_vram_mib: something else (a game, another
    model server) is using it, so the engine is not started into the little that is left.  `retry_after`: seconds
    for the Retry-After header of the 503."""

    def __init__(self, message="", retry_after=None):
        super().__init__(message)
        self.retry_after = retry_after


def engine_quit_wait(info: dict | None) -> int:
    """Small verified HIP pages take longer to release; keep other budgets."""
    facts = info or {}
    quantum = facts.get("hip_vmm_quantum_kib")
    return 60 if (facts.get("hip_vmm_verified") == 1 and type(quantum) is int and
                  0 < quantum < 4096) else 20


def unload_wait(value, default: float) -> float:
    """#1997: the `wait` of POST /unload?wait=...: absent / 0 / false: 0 (answer "busy" at once, as before); 1 / true /
    yes: `default` seconds; a number of seconds above 1: that long (at most an hour)."""
    if value is None:
        return 0.0
    v = str(value).strip().lower()
    if v in ("", "0", "false", "no", "off"):
        return 0.0
    if v in ("1", "true", "yes", "on"):
        return default
    try:
        return min(3600.0, max(0.0, float(v)))
    except ValueError:
        return default


ENGINE_REQUEST = re.compile(
    # "+ 12288 of 98179 read": a request cancelled while its prompt was read (#471)
    r"prompt (?P<prompt>\d+) tokens = (?P<reused>\d+) reused \+ \d+(?: of \d+)? read in (?P<read>[\d.]+) ms "
    r"\((?P<pp>[\d.]+) tok/s\), "
    r"(?P<gen>\d+) generated in (?P<gen_ms>[\d.]+) ms \((?P<tg>[\d.]+) tok/s\)")


_echoing: set[str] = set()      # the logs echo_requests already follows (restart() runs StrataEngine.__init__ again)

DRAFT_HEAD_FAIL = "the draft head does not fit"
DRAFT_HEAD_HINT = ("MTP に必要な VRAM が不足しています。GPU を使う他のアプリを閉じるか、"
                   "最大コンテキスト長を短くして再試行してください。")


def native_error_summary(line: str) -> str:
    """Replace upstream setup advice in displayed errors only. Keep the engine log and diagnostic data intact."""
    if line.strip().startswith("strata mtp: hint:") and "--draft-vocab" in line:
        return DRAFT_HEAD_HINT
    if "(run tools/mtp_rt.py)" in line:
        return line.replace("(run tools/mtp_rt.py)", "（モデル管理で MTP 用ファイルの準備状況を確認してください）")
    if "setup --draft-vocab" in line:
        # The native error also reports the number of MiB needed by the context and draft head.
        line = line.replace("--kv q4_0, ", "")
        line = line.replace("the English draft subset (setup --draft-vocab en; the draft head takes ", "(draft head: ")
        return line.replace("setup --draft-vocab en, ", "")
    if " - rebuild it for this card" in line or "; compile it for this card" in line:
        detail = line.partition(" - rebuild it for this card")[0].partition("; compile it for this card")[0]
        return detail.replace("this Strata engine", "this engine") + "。この GPU に対応する TinyStrata をお使いください。"
    if "a DLL it imports is missing" in line and "; run " in line:
        return line.partition("; run ")[0] + "。TinyStrata の配布ファイルが揃っているか確認してください。"
    return line


def start_failure_hint(log: str | None, offset: int) -> str:
    """Include this start's MTP allocation figures, without the upstream launcher's suggested flags."""
    if not log:
        return ""
    try:
        with open(log, "rb") as f:
            f.seek(offset)
            text = f.read().decode("utf-8", "replace")
    except (OSError, ValueError):
        return ""
    if DRAFT_HEAD_FAIL not in text:
        return ""
    said = [x.strip()[len("strata mtp: "):] for x in text.splitlines()
            if x.strip().startswith("strata mtp: the draft head over ")]
    return "\n" + " ".join([DRAFT_HEAD_HINT, *said])


def start_log_tail(log: str | None, offset: int, n: int = 20) -> str:
    """#496: the last n lines this start wrote to the engine log, for the error when the engine ended before READY -
    whatever the failure, the engine's own reason is in them (people posted the traceback without the log).  "" when
    there is no log or nothing in it from this start."""
    if not log:
        return ""
    try:
        with open(log, "rb") as f:
            f.seek(0, 2)
            start = max(offset, f.tell() - 64 * 1024)   # enough for 20 lines, never an earlier start's
            f.seek(start)
            text = f.read().decode("utf-8", "replace")
    except (OSError, ValueError):
        return ""
    lines = text.splitlines()[1 if start > offset else 0:]   # not a line cut in half
    lines = [summary for x in lines if (summary := native_error_summary(x.rstrip())).strip()][-n:]
    if not lines:
        return ""
    return "\nエンジンログの末尾\n" + "\n".join("  " + x for x in lines)


# Windows NTSTATUS exit codes of a process the system ended (a crash, not an error the engine reported)
_WIN_CRASH = {0xC000001D: "illegal instruction (the CPU lacks an instruction the program uses)",
              0xC0000005: "access violation", 0xC0000409: "stack buffer overrun / fast-fail",
              0xC0000017: "insufficient virtual memory", 0xC000012D: "system commit limit reached",
              0xC0000135: "a DLL the program needs was not found", 0xC0000139: "entry point not found in a DLL",
              0xC0000142: "a DLL failed to initialize", 0xC000007B: "bad image (32-bit / 64-bit mix-up)",
              0xC00000FD: "stack overflow", 0xC0000094: "integer division by zero", 0xC0000096: "privileged instruction"}


def engine_exit_words(rc: int | None) -> str:
    """What a process's exit status says, in words: "killed by signal 4 (SIGILL, Illegal instruction)" (a negative status
    on Linux / macOS), a Windows NTSTATUS crash code, or "exit code N".  "" when there is no status."""
    if rc is None:
        return ""
    if rc < 0 and os.name != "nt":
        try:
            sig = signal.Signals(-rc)
            return f"killed by signal {-rc} ({sig.name}, {signal.strsignal(sig) or sig.name})"
        except (ValueError, AttributeError):
            return f"killed by signal {-rc}"
    code = rc & 0xFFFFFFFF
    if code in _WIN_CRASH:
        return f"exit code 0x{code:08X}: {_WIN_CRASH[code]}"
    if 0xC0000000 <= code < 0xD0000000:
        return f"exit code 0x{code:08X} (a system error status)"
    return f"exit code {rc}"


def engine_crashed(rc: int | None) -> bool:
    """True when the engine process was ended by the system (an illegal instruction, a bad memory access, the
    out-of-memory killer, a missing DLL ...) rather than leaving by itself: nothing a second try fixes."""
    if rc is None:
        return False
    if rc < 0 and os.name != "nt":
        return -rc in {int(getattr(signal, n)) for n in ("SIGILL", "SIGSEGV", "SIGBUS", "SIGFPE", "SIGKILL")
                       if hasattr(signal, n)}
    return 0xC0000000 <= (rc & 0xFFFFFFFF) < 0xD0000000      # an NTSTATUS error code


def cpu_isa_words() -> tuple:
    """(text, missing): the CPU's model and which of AVX / AVX2 / FMA / F16C it reports (Linux: /proc/cpuinfo), and the
    ones of those it lacks.  ("", []) where it cannot be read."""
    try:
        text = Path("/proc/cpuinfo").read_text(errors="replace")
    except OSError:
        return "", []
    model = next((x.split(":", 1)[1].strip() for x in text.splitlines() if x.lower().startswith("model name")), "")
    flags = next((x.split(":", 1)[1].split() for x in text.splitlines() if x.lower().startswith("flags")), [])
    have = ", ".join(f"{f} {'yes' if f in flags else 'NO'}" for f in ("avx", "avx2", "fma", "f16c", "avx512f"))
    missing = [f for f in ("avx", "avx2", "fma", "f16c") if f not in flags]
    return f"{model or 'this CPU'} ({have})", missing


def start_exit_note(rc: int | None) -> str:
    """The sentence the start error carries about how the engine process ended (the engine log is silent when the
    system ends it): "" without a status, else a line, with the CPU's AVX flags after an illegal instruction."""
    words = engine_exit_words(rc)
    if not words:
        return ""
    note = f"\nエンジンの終了状態　{words}"
    if rc is not None and ((rc < 0 and os.name != "nt" and -rc == int(getattr(signal, "SIGILL", 4))) or
                           (rc & 0xFFFFFFFF) == 0xC000001D):
        isa, missing = cpu_isa_words()
        note += "\nCPU で不正な命令を検出しました。"
        if isa and missing:
            note += f"この環境では {', '.join(m.upper() for m in missing)} を利用できません（{isa}）。"
        elif isa:
            note += f"CPU は AVX、AVX2、FMA、F16C に対応しています（{isa}）。"
        note += f"不具合を報告する場合は CPU の型番をお知らせください。{SUPPORT_URL}"
    return note


def start_log_marks(log: str | None, offset: int) -> list:
    """The GPU runtime failure texts (TRANSIENT_START_MARKS) this start wrote to the log: what lets a retry notice say the
    GPU runtime failed.  [] when none, or no log."""
    if not log:
        return []
    try:
        with open(log, "rb") as f:
            f.seek(offset)
            text = f.read(64 * 1024).decode("utf-8", "replace")
    except (OSError, ValueError):
        return []
    return [m for m in TRANSIENT_START_MARKS if m in text]


# A start that ends at once with the GPU runtime's own failure and none of the engine's lines: on ROCm, a start right
# after the previous engine exited can fail inside the runtime's device/queue set-up while the old process's queues are
# still being torn down ("terminate called after throwing an instance of 'rocr::AMD::hsa_exception'", or an exit with
# nothing in the log).  Such a start is tried again after a short wait (STRATA_START_RETRIES, default 3; 0: never).
TRANSIENT_START_MARKS = ("hsa_exception", "HSA_STATUS_ERROR", "hsaKmt")
START_RETRIES = max(0, int(os.environ.get("STRATA_START_RETRIES", "3") or 0))


def transient_start_failure(log: str | None, offset: int, elapsed_s: float, rc: int | None = None) -> bool:
    """True when the start that wrote the log from `offset` failed the transient way above: within 30 s, and its lines
    are only the launcher's own "engine started" line plus (optionally) a GPU runtime failure.  An exit with no line
    at all counts only when it was not the engine's own error exit (1: it said why on stdout)."""
    if not log or elapsed_s > 30.0:
        return False
    try:
        with open(log, "rb") as f:
            f.seek(offset)
            text = f.read(64 * 1024).decode("utf-8", "replace")
    except (OSError, ValueError):
        return False
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    engine_lines = [x for x in lines if not x.startswith("[strata]")]
    if any(m in text for m in TRANSIENT_START_MARKS):
        return all(x.startswith("terminate called") or x.startswith("what()") or
                   any(m in x for m in TRANSIENT_START_MARKS) for x in engine_lines)
    # it exited without writing a single line of its own - but not when the system ended it (an illegal instruction, a
    # bad memory access, the OOM killer, a missing DLL): that is a crash a second try repeats, and the retry notice
    # must not call it a GPU runtime start (#2324: an old CPU's illegal instruction was retried 3 times as "GPU
    # runtime" and the real reason never shown)
    return not engine_lines and rc != 1 and not engine_crashed(rc)


def echo_requests(log_path: str, offset: int) -> None:
    """STRATA_REQUEST_LINES=1: one stdout line per finished request, from the engine's own summary in its log.

    The engine's stderr goes to the log file (the start narrator reads it), so a supervisor that only sees this
    process's output - a tray, llama-swap - has no per-request numbers. This re-states the engine's line with the
    total the two times make: `request prompt P cached C output O prompt_read R ms total S ms prefill X tok/s decode Y
    tok/s` (prompt_read: the time the engine spent reading the prompt's new tokens, not a time to first token).
    """
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        f.seek(offset)
        while True:
            line = f.readline()
            if not line:
                time.sleep(0.2)
                continue
            m = ENGINE_REQUEST.search(line)
            if m:
                read_ms, gen_ms = float(m["read"]), float(m["gen_ms"])
                print("[strata] request prompt %s cached %s output %s prompt_read %.0f ms total %.0f ms prefill %s "
                      "tok/s decode %s tok/s" % (m["prompt"], m["reused"], m["gen"], read_ms, read_ms + gen_ms, m["pp"],
                                                 m["tg"]), flush=True)


def experts_loading_words(args: list, size: str) -> str:
    """#505: what the start does with the experts, by the engine's flags (generate.cpp's option parsing): a RAM budget
    copies the hottest N GiB into RAM (--resident-budget-gib), the resident low-RAM mode the ones the GPU does not hold
    (--resident-experts), plain --mmap-experts reads them from the model files through the OS file cache (nothing is
    loaded into RAM up front); otherwise all of them go into RAM."""
    if "--resident-budget-gib" in args:
        try:
            n = f"up to {float(args[args.index('--resident-budget-gib') + 1]):g} GiB"
        except (IndexError, ValueError):
            n = "a RAM budget"
        return (f"loading the most-used experts into RAM ({n}; the rest are read from the model files as needed) "
                "and locking part of them for the GPU.")
    if "--resident-experts" in args:
        return (f"loading the experts the GPU does not hold into RAM (of {size}) and locking part of them for the "
                "GPU.")
    if "--mmap-experts" in args:
        return (f"mapping the experts from the model files ({size}, --mmap-experts): they are not loaded into RAM - "
                "the OS file cache reads them as the GPU's expert cache fills and as requests need them.")
    return f"loading the experts into RAM ({size}) and locking part of them for the GPU."


def narrate_start(log_path: str, offset: int, args: list, done: threading.Event, heartbeat=20.0) -> None:
    """While the engine starts, say in the server window what it is doing, from its log: the start reads tens of GB
    into RAM and locks part of it for the GPU, and on many PCs everything is slow or frozen for a minute or more -
    people closed the window thinking it had hung.  The warning comes at that step, not after it."""
    gb = 0.0
    if "--native" in args:                              # about the size of the experts it will read
        try:
            gb = os.path.getsize(args[args.index("--native") + 1]) / 1e9
        except (OSError, IndexError):
            pass
    size = f"about {gb:.0f} GB" if gb >= 1 else "tens of GB"
    loading = experts_loading_words(args, size)
    t0 = last = time.time()
    said = set()

    def say(key, text):
        nonlocal last
        if key not in said:
            said.add(key)
            last = time.time()
            print(text, flush=True)

    say("weights", "[strata] starting the engine: reading the model's weights ...")
    pos = offset
    while not done.wait(0.5):
        try:
            with open(log_path, "rb") as f:
                f.seek(pos)
                chunk = f.read()
        except OSError:
            chunk = b""
        if chunk.count(b"\n"):
            cut = chunk.rfind(b"\n") + 1
            pos += cut
            for line in chunk[:cut].decode("utf-8", "replace").splitlines():
                if "PLE on" in line or "expert arena:" in line or "experts via mmap" in line:   # #505: mapped
                    say("arena", f"[strata] {loading}\n"
                                 "         YOUR PC CAN BE SLOW OR STOP RESPONDING FOR 1-3 MINUTES NOW - this is normal.\n"
                                 "         Please wait; the API is available when loading finishes.")
                elif " loaded " in line and "GiB at" in line:
                    say("loaded", "[strata] experts loaded: " + line.split(" loaded ", 1)[1].strip() +
                        f" ({time.time() - t0:.0f} s so far)")
                elif "expert cache " in line and " slots, " in line and "auto" not in line:
                    n = line.split("expert cache ", 1)[1].split(";")[0].replace(" slots,", " experts,").strip()
                    say("cache", f"[strata] filling the GPU's expert cache ({n}) ...")
                elif "session is up" in line:
                    say("up", "[strata] almost ready ...")
        if time.time() - last > heartbeat:
            last = time.time()
            print(f"[strata] still starting ({time.time() - t0:.0f} s) - please wait ...", flush=True)


class ConvCacheLog:
    """#596: the engine's conversation cache as its log tells it (the engine writes "strata serve: conversation
    cache: parked N tokens ...; parked=P bytes=B evictions=E" and "restored N tokens ...; parked=P bytes=B" to stderr,
    which is the log): read on from where it was last read, from the start of the engine's current run."""
    EVENT = re.compile(r"conversation cache: (parked|skipped|restored) (\d+) tokens.*?parked=(\d+) bytes=(\d+)"
                       r"(?: evictions=(\d+))?")
    DROPPED = re.compile(r"conversation cache: dropped \d+ superseded .*?parked=(\d+)")
    READ_MAX = 1 << 20                                  # at most the last MiB of new lines per read

    def __init__(self):
        self.key, self.pos = None, 0
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        self.state = {"parked": 0, "bytes": 0, "evictions": 0, "parks": 0, "restores": 0, "last_event": None,
                      "last_tokens": None, "last_at": None}

    def poll(self, path, start) -> dict:
        """The state after the log's new lines; `start` is where the engine's current run began in it."""
        # Metrics readers can overlap. Size, offset and counters must describe
        # the same read, or one poll may count another poll's lines twice.
        with self.lock:
            return self._poll(path, start)

    def _poll(self, path, start) -> dict:
        if not path or start is None:
            return dict(self.state)
        if self.key != (path, start):                   # another start of the engine: its cache starts empty
            self.key, self.pos = (path, start), start
            self.reset()
        try:
            size = os.path.getsize(path)
            if size < self.pos:                         # the log was emptied or replaced
                self.pos = 0
            if size - self.pos > self.READ_MAX:
                self.pos = size - self.READ_MAX
            with open(path, "rb") as f:
                f.seek(self.pos)
                data = f.read(size - self.pos)
        except OSError:
            return dict(self.state)
        end = data.rfind(b"\n") + 1                     # whole lines only: the rest is read next time
        self.pos += end
        now = time.time()
        for line in data[:end].decode("utf-8", "replace").splitlines():
            if "conversation cache:" not in line:
                continue
            m = self.EVENT.search(line)
            if m:
                st = self.state
                st["parked"], st["bytes"] = int(m.group(3)), int(m.group(4))
                if m.group(5) is not None:
                    st["evictions"] = int(m.group(5))
                if m.group(1) != "skipped":
                    st["parks" if m.group(1) == "parked" else "restores"] += 1
                    st["last_event"], st["last_tokens"], st["last_at"] = m.group(1), int(m.group(2)), now
                continue
            m = self.DROPPED.search(line)
            if m:
                self.state["parked"] = int(m.group(1))
        return dict(self.state)


def conversation_cache_view(info: dict, hist: list, totals: dict, parked: dict) -> dict:
    """#596: the Monitor's Conversation cache card: the parked conversations (the engine's opt-in
    --conversation-cache-mib: budget, slots, what its log says) and how much of the prompts the cache gave back."""
    mib = info.get("conversation_cache_mib")
    last = hist[-1] if hist else None
    return {"enabled": isinstance(mib, int) and mib > 0, "budget_mib": mib if isinstance(mib, int) else None,
            "slots": info.get("conversation_cache_slots"), **parked,
            "requests": len(hist), "requests_reused": sum(1 for r in hist if (r.get("reused") or 0) > 0),
            "reused_tokens": totals.get("reused", 0), "prompt_tokens": totals.get("prompt_tokens", 0),
            "last_reused": last.get("reused") if last else None,
            "last_prompt": last.get("prompt_tokens") if last else None}


_BTRACE = bool(os.environ.get("STRATA_BATCH_TRACE"))


def btrace(*a):
    if _BTRACE:
        print("[batch-trace]", threading.get_ident() % 10000, *a, file=sys.stderr, flush=True)


EOS_IDS = {248044, 248046}   # <|endoftext|>, <|im_end|>: the engine's default --eos-ids


# The engine's own words for a verifier that cannot go on (its GPU waits were released, or an earlier window never
# finished, #267): the process may stay alive and even print DONE, but it must not take another request.
FATAL_PREFIXES = ("ERR verify: timed out at layer ", "ERR verify batch: timed out at layer ",
                  "ERR verify: an earlier window never finished", "ERR verify batch: an earlier window never finished",
                  "ERR verify: the GPU stopped waiting for ", "ERR session_run_token: the GPU stopped waiting for ")


# Older engines report persistent device faults as ordinary ERR lines, then keep
# reading commands. Match runtime diagnostics, never arbitrary text in a path.
# See PolyStrata 3cfa27f44 and the native Qwen4 / Inkling2 fatal GPU protocol.
_GPU_CONTEXT_FAULT = re.compile(
    r"(?:^|:\s+)(?:an? )?(?:illegal memory access|illegal address|(?:unspecified )?launch failure|"
    r"hardware exception|illegal instruction|misaligned address|uncorrectable ecc|"
    r"(?:the )?(?:kernel )?launch timed out|device-side assert|device lost|(?:the )?context is destroyed|"
    r"command buffer failed|sycl kernel or command failed|level_zero backend failed with error: 20)\b|"
    r"(?:^|[\s(])(?:(?:hip|cuda)Error(?:IllegalAddress|LaunchFailure|LaunchTimeOut|Assert|MisalignedAddress|"
    r"IllegalInstruction|ContextIsDestroyed|ECCUncorrectable)|(?:UR|ZE)_RESULT_ERROR_DEVICE_LOST)(?=$|[\s):,])", re.I)


def fatal_gpu_error(line: str) -> bool:
    if not line.startswith("ERR "):
        return False
    text = line[4:].strip().lower()
    if text.startswith("fatal gpu error:"):
        return True
    if text.startswith(("cannot ", "bad ", "the file ", "the prompt ", "prompt ", "expected:",
                        "unsupported model:", "invalid ")):
        return False
    if any(reason in text for reason in ("out of memory", "out_of_device_memory", "out_of_host_memory",
                                         "invalid argument", "invalid_value", "bad_alloc")):
        return False
    return _GPU_CONTEXT_FAULT.search(text) is not None


VISION_PAUSED_VRAM = "VRAM不足のため画像機能を停止しています。画像を外すか、GPUメモリを空けてモデルを再読み込みしてください。"


def gpu_memory_shortage(message: str) -> bool:
    """Use device allocation failures only. Missing files, host OOM and driver errors must stay visible."""
    explicit_vram = re.compile(
        r"(?:not enough|insufficient|out of|too little) (?:free )?(?:VRAM|GPU memory|device memory)|"
        r"KV cannot grow to \d+ rows: \d+ MiB fresh backing needed|"
        r"no VRAM for .+ \(\d+ MiB(?: more)?\)|KV allocation in VRAM failed|"
        r"(?:device KV|routed experts .+) (?:does|do) not fit in (?:available )?VRAM|"
        r"the draft head does not fit|VRAM が不足", re.I)
    device_oom = re.compile(
        r"cudaErrorMemoryAllocation|hipErrorOutOfMemory|(?:CUDA|HIP)_ERROR_OUT_OF_MEMORY|"
        r"(?:CUDA|HIP|GPU|device|VRAM)[^\n]{0,60}(?:out of memory|insufficient memory)", re.I)
    host_allocation = re.compile(r"malloc_?host|host_?(?:alloc|malloc|register|memory)|"
                                 r"\b(?:host|pinned|system RAM|CPU memory)\b", re.I)
    # A smaller cache or skipped optional allocation can also be reported
    # shortly before an unrelated failure. Neither is a failed model load.
    return bool(explicit_vram.search(message)) or any(
        device_oom.search(line) and not host_allocation.search(line)
        and "optional CUDA allocation ran out of memory" not in line
        for line in message.splitlines())


def bind_image_policy(engine, cfg, vision):
    """Keep the user's image configuration for each new load, including after a live model switch."""
    engine._tinystrata_arch = cfg.get("arch")
    engine._tinystrata_inkling_vision = bool(cfg.get("inkling_vision"))
    discrete = cfg.get("backend", "cuda") in ("cuda", "hip")
    gpu = getattr(vision, "gpu", False)
    engine._sycl_images = cfg.get("backend") == "sycl" and gpu
    engine._gpu_encoder = vision if (discrete and gpu) or engine._sycl_images else None
    engine._native_images = discrete and engine._tinystrata_inkling_vision
    engine._native_image_cfg = cfg if engine._native_images else None


def image_memory_shortage(engine, message: str) -> bool:
    if getattr(engine, "_sycl_images", False):
        from serve.intel_memory_errors import intel_memory_shortage
        return intel_memory_shortage(message)
    return gpu_memory_shortage(message)


def image_contract_ready(engine) -> bool:
    # An intentionally text-only Intel launch omits --vision and reports vision=0.
    return engine.info.get("vision") == 1 or (
        getattr(engine, "_sycl_images", False) and engine.vision_paused_reason == "low_vram")


def _intel_start_tail(proc):
    """When logging is off, Intel reports some startup failures only on stderr."""
    blocks = collections.deque(maxlen=16)

    def drain():
        with proc.stderr as stream:
            while block := stream.read(4096):
                blocks.append(block)

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()

    def tail():
        reader.join(timeout=1)
        return "" if reader.is_alive() else "".join(blocks)

    return tail


class StrataEngine:
    """The resident engine: `strata --serve` reads `GEN <max_new> <ids>` lines and streams `T <id>` lines, then
    `DONE ...`.  Requests are serialized by the service's FIFO, so one pipe is enough.

    Per-request sampling rides the same line as engine-side keys between max_new and the ids
    (`temperature=F top_p=F top_k=N seed=N`, the engine's own spelling).  An absent temperature keeps the
    engine's default, which is greedy; `temperature=0` means the same thing, so it is not forwarded.
    """
    silence_s = ENGINE_SILENCE_S         # #481: main() sets the config's engine_silence_s (survives restart())
    silent_note = None                   # #481: why the server ended a silent engine (death_note says it)
    gpu_busy = None                      # #1317: () -> bool, "the GPU is working" (the telemetry's reading); a GPU at work is not frozen
    last_err = None                      # #997: an ERR that was its last stdout line (death_note says it)
    batch = 0                            # --batch: the engine's batch slots (0: one request at a time)
    vision_paused_reason = None
    _gpu_encoder = None
    _sycl_images = False
    _native_images = False
    hip_adapter = None

    # `last`: the figures of the engine's last DONE line.  With batch slots several requests run at once, each on its
    # own thread, so each one reads its own request's figures (Service.run records them); one at a time, the one dict.
    @property
    def last(self):
        if self.batch:
            tl = self.__dict__.setdefault("_tl", threading.local())
            if not hasattr(tl, "last"):
                tl.last = {}
            return tl.last
        return self.__dict__.get("_last", {})

    @last.setter
    def last(self, value):
        self.__dict__["_last"] = value
        if self.batch:
            tl = self.__dict__.setdefault("_tl", threading.local())
            tl.last = value

    def __init__(self, exe: str, args: list[str], cwd: str | None = None, log: str | None = None,
                 env: dict | None = None, lazy: bool = False, _attempt: int = 0):
        self.spawn = (exe, list(args), cwd, log, env, False)   # to start it again after it died (issue #27)
        self.session_save_reclaim = '--session-save-reclaim' in args
        paths = {k: v for k, v in zip(args, args[1:]) if k in ("--model", "--native", "--pack")}
        self.model_path = paths.get("--model") or paths.get("--native") or paths.get("--pack", "")
        self.log_path = log
        self.proc, self.pump, self.log = None, None, None
        self.ended, self.unloaded = True, True
        requested_ctx = args[args.index("--max-context") + 1] if "--max-context" in args else "auto"
        self.context_auto = requested_ctx in ("auto", "0")
        # The device chooses auto at load time. Until READY there is no known
        # limit to advertise; generation handlers load before planning a turn.
        self.max_context = 0 if self.context_auto else int(requested_ctx)
        self.can_stop = False            # the engine honours a STOP line mid-request (READY <ctx> stop)
        self.inkling_hold = False
        self.last = {}
        self.info = {}                   # INFO key=value facts (engine 0.1.8+): kv, expert slots, ... (Monitor tab)
        requested_chunk = args[args.index("--chunk") + 1] if "--chunk" in args else "auto"
        self.info["chunk_auto"] = requested_chunk in ("auto", "0")
        self.prefill_tok_s_mean = None
        self.progress = None             # (read, total) prompt tokens while a prompt is read, from PP lines
        self.progress_ms = 0             # PP's own milliseconds since the prompt started (its third field)
        self.reused = 0                  # RESUME: prompt tokens not read again (a client takes them out of the work)
        self.silent_note = None
        self.last_err = None
        try:                            # a ready-made engine's BUILD.json says its version
            self.info["version"] = json.loads((Path(exe).parent / "BUILD.json").read_text()).get("version")
        except (OSError, ValueError):
            self.info["version"] = None
        if lazy:
            return
        self.unloaded = False            # `ended` stays True until READY (below): not alive while starting (#344)
        capture = self._sycl_images and not log
        self.log = open(log, "a", encoding="utf-8") if log else subprocess.DEVNULL
        loading = threading.Event()                     # set once READY: the narrator below stops
        log_start = os.path.getsize(log) if log else 0  # where this start's lines begin (start_failure_hint)
        self.log_start = log_start                      # #596: the Monitor's conversation cache reads from here
        narrator = None
        if log:
            narrator = threading.Thread(target=narrate_start, args=(log, os.path.getsize(log), args, loading),
                                        daemon=True)
            narrator.start()
            # once per log: the follower keeps reading the same (appended) log across restarts and reloads
            if os.environ.get("STRATA_REQUEST_LINES") and os.path.abspath(log) not in _echoing:
                _echoing.add(os.path.abspath(log))
                threading.Thread(target=echo_requests, args=(log, os.path.getsize(log)), daemon=True).start()
        if log:                                          # #779: when an engine started (a crash report has the time)
            try:
                self.log.write(f"[strata] {time.strftime('%Y-%m-%d %H:%M:%S')} engine started: {exe} --serve "
                               f"{' '.join(args)}\n")
                self.log.flush()
            except OSError:
                pass
        self.max_context = 0                             # before the new process is visible: never its predecessor's
        spawned_at = time.monotonic()
        try:
            self.proc = popen("TinyStrata エンジン", [exe, "--serve", *args], cwd=cwd, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE if capture else self.log,
                              text=True, encoding="utf-8", errors="replace", bufsize=1, env=env)
        except BaseException:
            loading.set()
            if narrator is not None:
                narrator.join(timeout=2)
            if log:
                self.log.close()
            raise
        stderr_tail = _intel_start_tail(self.proc) if capture else None
        # The lines come from a thread up to READY so the rest of the stream stays for _pump (one reader at a time).
        # A cold load can exceed the original timeout (#1317) while its log grows or it is still reading weights.
        ready_q: queue.Queue = queue.Queue()
        ready_thread = threading.Thread(target=self._ready_pump, args=(self.proc, ready_q), daemon=True)
        ready_thread.start()
        ready_deadline = None if ENGINE_READY_S is None else _ReadyDeadline(ENGINE_READY_S, self._startup_progress)
        timeout_reason = ""
        protocol_error = ""
        while True:
            left = None if ready_deadline is None else ready_deadline.wait_seconds()
            if left is not None and left <= 0:
                timeout_reason = ready_deadline.timeout_reason()
                break
            try:
                line = ready_q.get(timeout=left)
            except queue.Empty:
                continue
            if line is None:
                break
            if line.startswith(("ERR ", "ERROR ")):
                protocol_error = line.partition(" ")[2].strip()[:4096]
            if line.startswith("INFO "):
                for kv in line.split()[1:]:
                    k, _, v = kv.partition("=")
                    self.info[k] = int(v) if v.lstrip("-").isdigit() else v
            if line.startswith("READY"):
                f = line.split()
                self.max_context = int(f[1])
                self.can_stop = "stop" in f[2:]
                # Earlier Inkling engines advertised hold/holdb but did not stop a verified draft.
                self.inkling_hold = "inkling_hold" in f[2:]
                break
        loading.set()
        if self.max_context <= 0:
            if timeout_reason:                          # release the turn on a stalled startup or at the hard limit
                try:
                    self.proc.kill()
                except OSError:
                    pass
            try:                                        # do not overlap two processes' GPU allocations
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    raise EngineStuck("TinyStrata is still releasing GPU/RAM; startup cannot be retried yet") from None
            ready_thread.join(timeout=2)
            if narrator is not None:
                narrator.join(timeout=2)
            for pipe in (self.proc.stdin, self.proc.stdout):
                try:
                    pipe.close()
                except (OSError, ValueError):
                    pass
            if log:
                self.log.close()
            if not timeout_reason and not protocol_error and _attempt < START_RETRIES and \
                    transient_start_failure(log, log_start, time.monotonic() - spawned_at, self.proc.returncode):
                wait_s = 2.0 * (2 ** _attempt)              # 2, 4, 8 s: the previous process's GPU queues go away
                exit_words = engine_exit_words(self.proc.returncode)
                if start_log_marks(log, log_start):         # the runtime said so itself (hsa_exception ...)
                    print(f"[strata] the engine stopped while the GPU runtime was starting (most often right after "
                          f"another engine exited, whose GPU queues were still being released"
                          f"{'; ' + exit_words if exit_words else ''}): starting it again in {wait_s:.0f} s "
                          f"(try {_attempt + 2} of {START_RETRIES + 1})", flush=True)
                else:                                       # an exit with nothing in the log: say only what is known
                    print(f"[strata] the engine exited before it wrote anything to its log"
                          f"{' (' + exit_words + ')' if exit_words else ''}; it may be a GPU runtime that was not "
                          f"ready yet: starting it again in {wait_s:.0f} s (try {_attempt + 2} of {START_RETRIES + 1})",
                          flush=True)
                time.sleep(wait_s)
                StrataEngine.__init__(self, exe, args, cwd, log, env, lazy, _attempt=_attempt + 1)
                return
            why = timeout_reason or "エンジンが起動処理の途中で終了しました。"
            # EngineDied, not bare RuntimeError: a request waiting on this load must end with a 503
            # through the request path's handler - a RuntimeError there left the turn with no answer (#1527)
            note = (" 起動待ち時間は STRATA_ENGINE_READY_S で延長できます。" if timeout_reason
                    else start_exit_note(self.proc.returncode))
            tail = start_log_tail(log, log_start)
            if stderr_tail is not None and image_memory_shortage(self, stderr_tail()):
                tail = "\n[Intel out of memory]"
            lines = [x for x in tail.split("\n")[2:] if x.strip()]
            if tail and lines and not protocol_error and all(x.strip().startswith("[strata]") for x in lines):
                tail += "\n  （起動処理の記録のみで、エンジンからのログ出力はありません）"
            failure = f"\n起動エラー　{native_error_summary(protocol_error)}" if protocol_error else ""
            hint = "" if DRAFT_HEAD_HINT in tail else start_failure_hint(log, log_start)
            message = why + (f"（ログ {log}）" if log else "") + note + failure + hint + tail
            raise EngineDied(message)
        self.known_ctx = self.max_context   # survives a failed restart: requests keep their limit and restart it
        # (from PR #41, midhatn) a locally built engine can sit next to another release's BUILD.json: engines that
        # report their own version (INFO engine=, 0.1.8+) win, the manifest stays the fallback for older ones
        if self.info.get("engine"):
            self.info["version"] = str(self.info["engine"])
        self.ended = False                              # READY: alive from here (restart() set it True, #344)
        # the engine's stdout on a thread, so a request can wait with a timeout (heartbeats, cancel checks)
        self.lines: queue.Queue = queue.Queue()
        # --batch: concurrent requests in the engine's batch slots (see generate_batched).  The engine says how many
        # it runs (INFO batch_slots=N: it may have fewer than asked, or none, when they do not fit)
        asked = next((int(args[args.index(k) + 1]) for k in ("--batch", "--slots") if k in args), 0)
        self.batch = 0 if self.info.get("arch") == "inkling2_loop" else int(self.info.get("batch_slots") or 0)
        if asked and self.batch != asked:
            print(f"[strata] parallel requests: {asked} asked, the engine runs {self.batch or 'one at a time'} "
                  "(its log says why)", flush=True)
        _bg = args[args.index("--batch-groups") + 1] if "--batch-groups" in args else "default"
        # no `--batch-groups` or `auto`: the engine picks the groups and says so
        # (INFO batch_groups=G); a number is the group count asked for (1 = off)
        groups = int(self.info.get("batch_groups") or 1) if _bg in ("auto", "default") else int(_bg)
        groups = groups if self.batch and groups > 0 and self.batch % groups == 0 else 1
        gs = self.batch // groups if self.batch else 0
        # slots in the order that spreads requests over the pipeline's groups first: 0, gs, 2gs, .., 1, gs+1, ..
        self.slot_order = [g * gs + t for t in range(gs) for g in range(groups)]
        self.slot_group = [b // gs if gs else 0 for b in range(self.batch)]   # each slot's pipeline group
        self.slot_groups = groups
        # pipelined groups (the engine says how many it runs: INFO batch_groups; older engines: the args).  A pipelined
        # group's window spans its slots up to its last busy one, and the engine keeps no pipelined slot as a
        # conversation cache - see pick_slot
        groups_run = int(self.info.get("batch_groups") or groups)
        self.slot_gs = gs if groups > 1 and groups_run > 1 else 0
        self.slot_q = [queue.Queue() for _ in range(self.batch)]
        self.slot_busy = [False] * self.batch
        # #1603: who owns a busy flag.  slot_claims: slots a request of this server picked or reserved and has not
        # given back; slot_releasing: slots handed to the background BDONE wait.  A busy slot in neither has no owner
        # (its flag leaked) and would keep every later request waiting for a slot that nothing will free.
        self.slot_claims: set[int] = set()
        self.slot_releasing: set[int] = set()
        self._orphan_seen: dict[int, float] = {}
        # what each slot's sessions hold (prompt + every token a window fed), so a conversation's next turn goes to
        # the slot that has its start (the engine checks it again); when the slot was last used
        self.slot_held: list[list[int]] = [[] for _ in range(self.batch)]
        self.slot_used = [0.0] * self.batch
        self.slot_live: list[dict | None] = [None] * self.batch   # /metrics: the request in each slot
        # #1012: the admission state belongs to the server, not to one engine process.  restart() runs this again
        # while requests still wait on it (they hold these very objects), so it is made once and kept: new ones
        # would leave the waiters on a lock and a condition nobody notifies, with their counts missing from the
        # new lists.
        if "slot_cv" not in self.__dict__:
            self.slot_cv = threading.Condition()
            self.waiting = 0                            # requests waiting for the control lines (ctl)
            self.admitting = 0                          # #1603: ... and those that gave the lines back to wait for a slot
            self.wait_lens: list[list[int]] = []        # ... their prompt lengths (a long read gives way to short ones)
            self.ctl_epoch = 0                          # how often the control lines were taken
            self.ctl = threading.Lock()                 # one admission or solo request on the control lines at a time
        self.gen = self.__dict__.get("gen", 0) + 1      # which engine process this is (a request notes its own)
        self._ctl_erred = False                         # #1059: the control lines ended on an ERR
        self._yielded = None                            # (slot, tokens read): the last request on them gave way
        self.wlock = threading.Lock()                   # stdin writes from several request threads
        self.pump = threading.Thread(target=self._pump, daemon=True)
        self.pump.start()

    def _pump(self):
        proc, lines = self.proc, self.lines             # this process's: a restart replaces both (#344)
        slot_q = self.slot_q
        line = None
        terminal = False
        for line in proc.stdout:
            if line.rstrip() == "ERR image: Inkling GPU out of memory" and self.proc is proc:
                # The projector fits at startup but this image needs more workspace.
                self.vision_paused_reason = "low_vram"
                line = "ERR " + VISION_PAUSED_VRAM + "\n"
            # checked before batch routing: a fatal line is never a slot's own
            if line.startswith(FATAL_PREFIXES) or fatal_gpu_error(line):
                terminal = True
                if self.proc is proc:
                    self.silent_note = "GPU 処理を続行できません。" + native_error_summary(line[4:].strip())
                    self.ended = True
                break                           # publish EOF, never the trailing DONE
            if line.startswith("INFO "):
                # A growing KV cache borrows pages from the Expert cache. Keep
                # the current allocation visible without changing token/DONE routing.
                if self.proc is proc:
                    facts = {}
                    for word in line.split()[1:]:
                        key, separator, value = word.partition("=")
                        if separator:
                            facts[key] = int(value) if value.lstrip("-").isdigit() else value
                    self.info.update(facts)
                continue
            if line.startswith(("BT ", "BDONE ")) and slot_q:   # --batch: a batch slot's own lines
                try:
                    slot_q[int(line.split()[1])].put(line)
                    continue
                except (IndexError, ValueError):
                    pass
            lines.put(line)
        if self.proc is proc:                           # a killed engine's pump must not mark its successor dead
            self.ended = True                           # its output closed: it is gone, even before the OS says so
            if line and line.startswith("ERR"):         # #997 #890: why it exited, though no request may read it
                self.last_err = line[4:].strip()        # (a failed batch window: every request reads its slot)
        lines.put(None)
        for q in slot_q:
            q.put(None)
        if terminal:
            # Wake all waiters before reaping. Only touch the captured child:
            # close()/restart() may already be handling its replacement.
            if line.startswith("ERR fatal GPU error:"):
                # Native Qwen4 and Inkling2 exit immediately. Preserve their
                # diagnostic exit code, but never wait indefinitely for it.
                try:
                    proc.wait(timeout=0.5)
                    return
                except (OSError, subprocess.TimeoutExpired):
                    pass
            try:
                stop_native_process(proc, "TinyStrata", None, 20, terminate_wait=2)
            except EngineStuck:
                # Keep the handle. close() must confirm exit before a new start.
                pass

    def death_note(self) -> str:
        """Explain what the current engine's exit status and diagnostics establish."""
        if getattr(self, "silent_note", None):          # #481: the server ended it, not the OS or the engine itself
            return self.silent_note
        tail = wide = ""
        try:
            with open(self.log_path, "rb") as f:
                f.seek(0, 2)
                f.seek(max(getattr(self, "log_start", 0), f.tell() - 262144))
                wide = f.read().decode("utf-8", "replace")
            tail = wide[-4096:]
        except (OSError, TypeError):
            pass
        # #1705: STRATA_VERIFY_TRACE dumps are ~30 KB and push the watchdog's line out of a 4 KB tail
        for line in reversed(wide.splitlines()):
            if "issue #29" in line:
                return (f"エンジンが処理の停滞を検出し、自動停止しました。{native_error_summary(line.strip())}\n"
                        f"繰り返し発生する場合の報告先　{SUPPORT_URL}")
        proc = self.proc                                 # None while a restart has not started the next one yet
        rc = proc.poll() if proc is not None else None
        crashed = engine_crashed(rc)
        if rc is not None and rc >= 0 and not crashed and self.last_err:
            return (f"エンジンが終了しました（終了コード {rc}）。{native_error_summary(self.last_err)}\n"
                    f"繰り返し発生する場合の報告先　{SUPPORT_URL}")
        last = next((x.strip() for x in reversed(tail.splitlines()) if x.strip().startswith(("strata", "ERR"))), "")
        if rc is not None and rc >= 0 and not crashed and last:
            return (f"エンジンが終了しました（終了コード {rc}）。最終ログ　{native_error_summary(last)}\n"
                    f"繰り返し発生する場合の報告先　{SUPPORT_URL}")
        detail = engine_exit_words(rc)
        windows = os.name == "nt"
        killed = not windows and rc == -signal.SIGKILL
        if crashed and not killed:
            note = f"システムがエンジンを終了しました（{detail}）。"
            if windows and (rc & 0xFFFFFFFF) not in (0xC0000017, 0xC000012D):
                note += "Windows のイベント ビューアーの「アプリケーション」ログで障害モジュールを確認してください。"
            return note
        diagnostic = self.last_err or next((x.strip() for x in reversed(tail.splitlines()) if x.strip()), "")
        if re.search(r"\b(?:bad_alloc|cannot allocate memory|not enough (?:memory|ram)|out of memory|memory allocation failed)\b",
                     diagnostic, re.I):
            return f"エンジンがメモリの確保に失敗しました。{native_error_summary(diagnostic)}"
        if rc is None:
            return "The engine stopped and its exit status is unavailable."
        if killed and sys.platform.startswith("linux"):
            return f"The engine was {detail}. Check the kernel log for an out-of-memory kill or another cause."
        return f"The engine ended ({detail}). The cause is unknown."

    def alive(self) -> bool:
        proc = self.proc                                 # read once: restart() / close() may set it to None meanwhile
        return proc is not None and not getattr(self, "ended", False) and proc.poll() is None

    def exit_code(self):
        proc = self.proc
        if proc is None:
            return None
        try:
            return proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            return None

    def _unexpected_stop(self) -> EngineDied:
        # The pump publishes this protocol line before EOF. On Windows, reaping
        # a slow child can change its exit code. Never forward the stderr tail.
        detail = self.last_err
        code = self.exit_code()
        if detail and detail.startswith("fatal GPU error:"):
            return EngineDied(detail)
        return EngineDied(f"the engine stopped unexpectedly (exit code {code})")

    def unload(self):
        """Release GPU/RAM between requests, retaining the spawn config for automatic reloading."""
        self.close()
        self.unloaded = True
        self.vision_paused_reason = None

    def _start_with_image_policy(self):
        """Prefer one load. Retain one text-only retry for uncertain or changing VRAM."""
        self.vision_paused_reason = None
        self._vision_skipped_before_load = False
        encoder = self._gpu_encoder
        if encoder is None and not self._native_images:
            self.__init__(*self.spawn)
            return

        args = self.spawn[1]
        pause = getattr(encoder, "preflight_pause", None)
        if self._native_images and "--vision" in args:
            pause = vision_memory.preflight(self._native_image_cfg, self.hip_adapter, self.spawn[4])
        if pause is not None:
            self._vision_skipped_before_load = True
            self.vision_paused_reason = "low_vram"
            self._start_text_only(pause.auto_chunk)
            return
        if encoder is not None and encoder.startup_error:
            if image_memory_shortage(self, encoder.startup_error):
                encoder.unload()  # A timed-out child may still be holding its allocations.
                self.vision_paused_reason = "low_vram"
                encoder.startup_error = ""  # Retry at the next load, not on each text request.
                self._start_text_only()
                return
            self.__init__(*self.spawn)
            return
        try:
            self.__init__(*self.spawn)
        except EngineDied as exc:
            if not image_memory_shortage(self, str(exc)):
                raise
        else:
            # Qwen4's native memory check runs after weights and session allocation.
            # Its INFO reports the effective MTP, while --spec still says what we asked for.
            if self._sycl_images:
                return
            if not (self._tinystrata_arch == qwen4.ARCH and encoder is not None
                    and "--mtp" in args and "--mtp-max-t" in args and "--spec" in args
                    and int(args[args.index("--spec") + 1]) >= 2
                    and int(args[args.index("--mtp-max-t") + 1]) >= 2
                    and "--draft" not in args and self.info.get("mtp") == 0):
                return
        self.close()
        if encoder is not None:
            encoder.unload()
        self.vision_paused_reason = "low_vram"
        if self._sycl_images:
            print_diagnostic("[tinystrata] low memory, released the image encoder and retrying with text only")
        else:
            print_diagnostic("[tinystrata] VRAM不足のため画像機能を停止し、テキスト用に再読み込みします。")
        self._start_text_only()

    def _start_text_only(self, auto_chunk=None):
        # Inkling takes a projector path. Intel's standalone switch reserves
        # image workspace even when the separate encoder is no longer running.
        original = self.spawn
        try:
            retry = list(original)
            args = original[1]
            if self._native_images:
                index = args.index("--vision")
                retry[1] = args[:index] + args[index + 2:]
            elif self._sycl_images and "--vision" in args:
                index = args.index("--vision")
                retry[1] = args[:index] + args[index + 1:]
            elif auto_chunk is not None:
                retry[1] = list(args)
                if "--chunk" not in args:
                    retry[1].extend(["--chunk", str(auto_chunk)])
                elif args[args.index("--chunk") + 1] == "auto":
                    retry[1][args.index("--chunk") + 1] = str(auto_chunk)
            if self._sycl_images:
                # Vision could not be admitted. Pin this load only, so the
                # next normal load can retry Vision and the saved chunk.
                from serve.intel_chunks import AUTO_ENV
                retry[1] = list(retry[1])
                for flag in ("--prefill", "--chunk"):
                    if flag in retry[1]:
                        pos = retry[1].index(flag) + 1
                        if retry[1][pos] in ("auto", "2048", "4096"):
                            retry[1][pos] = "1024"
                retry[4] = {k: v for k, v in (retry[4] or {}).items() if k.upper() != AUTO_ENV}
                retry[4][AUTO_ENV] = "0"
            self.__init__(*retry)
        finally:
            self.spawn = original

    RESTART_RETRY_S = 15.0   # between the tries of restart(): a dying engine's VRAM may take a while to come back

    def _startup_progress(self) -> tuple[int | None, int | None]:
        """Use the new engine's stderr and read bytes where the OS exposes them."""
        log_bytes = read_bytes = None
        if self.log_path:
            try:
                log_bytes = os.fstat(self.log.fileno()).st_size
            except (OSError, ValueError):
                pass
        try:
            import psutil
            read_bytes = psutil.Process(self.proc.pid).io_counters().read_bytes
        except Exception:  # noqa: BLE001 - optional psutil, no permission, no counter, or the process exited
            pass
        return log_bytes, read_bytes

    @staticmethod
    def _ready_pump(proc, out: queue.Queue) -> None:
        """The engine's first lines up to READY, for a read that can time out; None when its output closed first."""
        done = False
        try:
            for line in proc.stdout:
                out.put(line)
                if line.startswith("READY"):
                    done = True
                    return
        except (OSError, ValueError):                   # the pipe closed under us (the engine was killed)
            pass
        finally:
            if not done:
                out.put(None)

    def restart(self, tries: int = 3):
        """Start the engine again (the same command) after it died; the new process has its own line queue.
        close() ends and waits for the old process first (EngineStuck when it cannot be ended).  A start that still
        exits before READY - a dead engine's VRAM can take a while to come back, notably on ROCm - is retried
        (PR #637)."""
        info = dict(self.info)
        self.starting = True                     # prepare() answers 503 "starting" meanwhile (#344)
        try:
            self.close()
            for i in range(tries):
                # #344: not alive until READY - __init__ sets max_context to 0 and blocks until the engine says
                # READY, and a request that saw alive() in that window skipped load() and failed with "context
                # (0)".  __init__ clears `ended` itself once READY (before its pump thread can set it again).
                self.ended = True
                try:
                    self._start_with_image_policy()
                    break
                except EngineStuck:
                    raise  # Keep the still-running child's handle and do not start a second engine.
                except RuntimeError as exc:
                    # Preflight made only one attempt. Preserve the normal retry
                    # for transient non-allocation failures (e.g. after switching).
                    if self.vision_paused_reason and (not self._vision_skipped_before_load
                                                      or image_memory_shortage(self, str(exc))):
                        raise
                    if self.proc is not None:
                        try:
                            self.proc.wait(timeout=60)
                        except (subprocess.TimeoutExpired, OSError):
                            if owns_live_process(self):
                                raise EngineStuck("TinyStrata が GPU と RAM を解放中です。完了してから再試行してください。")
                    if i == tries - 1:
                        raise
                    print(f"[strata] the engine did not start (try {i + 1} of {tries}); again in "
                          f"{self.RESTART_RETRY_S:g} s", flush=True)
                    time.sleep(self.RESTART_RETRY_S)
        finally:
            self.starting = False
            # a lazy first start never reached the post-READY __init__ where slot_cv is made (#1527)
            if "slot_cv" in self.__dict__:
                with self.slot_cv:               # #1012: wake the requests that waited through it: they go on with the
                    self.slot_cv.notify_all()    # new engine, or (it did not start) end with a clean EngineDied
        self.info = {**info, **self.info}

    def _parse_done(self, line):
        f = line.split()
        self.last = {"generated": int(f[1]), "prompt_tokens": int(f[2]), "prompt_ms": float(f[3]),
                     "decode_ms": float(f[4]), "finish": f[5]}
        if len(f) >= 9:                                   # the conversation cache's fields (engine 0.1.3+)
            self.last.update(drafts_accepted=int(f[6]), drafts_offered=int(f[7]), reused=int(f[8]))
        if len(f) >= 11:                                  # decode hit rate fields
            self.last.update(hits=int(f[9]), lookups=int(f[10]))
        if len(f) >= 14:                                  # the expert tiers (engine 0.1.31+): RAM / file blobs, file MB
            self.last.update(ram_blobs=int(f[11]), file_blobs=int(f[12]), file_mb=float(f[13]))
        if len(f) >= 15:                                  # #471 (engine 0.1.36+): the prompt tokens actually read
            self.last.update(prompt_read=int(f[14]))
        if len(f) >= 16:                                  # #588 (engine 0.1.39+): routed experts read over PCIe
            self.last.update(offloaded=int(f[15]))

    @staticmethod
    def sampling_keys(sampling: dict, *, arch: str | None = None) -> str:
        keys = ""
        inkling = arch == "inkling2_loop"
        if inkling:
            if _INKLING_HOLD in sampling:
                count, end, begin = sampling[_INKLING_HOLD]
                keys += f" hold={count}:{end}"
                if begin is not None:
                    keys += f":{begin}"
            for image in sampling.get("_tinystrata_inkling_images", ()):
                keys += f" image={image}"
        pad = sampling.get("image_pad")
        if not inkling and isinstance(pad, int) and not isinstance(pad, bool) and pad >= 0:
            keys += f" image_pad={pad}"
        t = sampling.get("temperature")
        if isinstance(t, (int, float)) and float(t) > 0.0:
            keys += f" temperature={float(t)!r}"
        tp = sampling.get("top_p")
        if isinstance(tp, (int, float)) and float(tp) < 1.0:
            keys += f" top_p={float(tp)!r}"
        tk = sampling.get("top_k")
        if isinstance(tk, int) and not isinstance(tk, bool) and tk >= 0:
            top_k = min(tk, 2147483647) if inkling else (tk if 1 <= tk <= 64 else 64)
            keys += f" top_k={top_k}"
        if not inkling:
            for key, value in config.clover_request_options(sampling).items():
                keys += f" {key}={value!r}" if isinstance(value, float) else f" {key}={value}"
            for key, value in config.speculation_request_options(sampling).items():
                keys += f" {key}={value}"
        mp = sampling.get("min_p")
        if isinstance(mp, (int, float)) and 0.0 < float(mp) <= 1.0:
            keys += f" min_p={float(mp)!r}"
        rp = sampling.get("repetition_penalty")
        rp_on = isinstance(rp, (int, float)) and float(rp) != 1.0
        pf = sampling.get("frequency_penalty")
        pf_on = isinstance(pf, (int, float)) and float(pf) != 0.0
        pp = sampling.get("presence_penalty")
        pp_on = isinstance(pp, (int, float)) and float(pp) != 0.0
        if isinstance(rp, (int, float)):
            keys += f" penalty_repeat={float(rp)!r}"
        if pf_on:
            keys += f" penalty_freq={float(pf)!r}"
        if isinstance(pp, (int, float)):
            keys += f" penalty_present={float(pp)!r}"
        if rp_on or pf_on or pp_on:
            # a penalty without a window counts over nothing: the engine's default is the last 64 tokens
            pln = sampling.get("penalty_last_n")
            if isinstance(pln, int) and not isinstance(pln, bool) and pln > 0:
                keys += f" penalty_last_n={pln}"
            else:
                keys += " penalty_last_n=64"
        seed = sampling.get("seed")
        if isinstance(seed, int) and seed > 0:
            keys += f" seed={seed}"
        # Per-request tuning accepted by the Qwen4 runtime, without a restart.
        tune = sampling.get("strata_tune")
        if not inkling and isinstance(tune, dict):
            for k in ("pcie_frac", "spec_min_p"):
                v = tune.get(k)
                if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= float(v) <= 1.0:
                    keys += f" {k}={float(v)!r}"
            # --aux-cpus for this request: 1 puts the engine's threads that are neither pool workers nor the host on the
            # spare CPUs, 0 leaves them where they were created (true/false or 1/0; the engine started without a spare CPU
            # ignores a 1).  Anything else is not sent.
            ac = tune.get("aux_cpus")
            if isinstance(ac, bool) or (isinstance(ac, (int, float)) and ac in (0, 1)):
                keys += f" aux_cpus={int(ac)}"
        # "strata_checkpoint": false - a one-shot call (a classification, a probe) whose turn no later request
        # extends: no conversation checkpoint for it (#830).  It still reuses a cached prefix.  Absent = as before.
        if sampling.get("strata_checkpoint") is False:
            keys += " ckpt=0"
        # Computed by Service.prepare from the template, never a client-supplied
        # position. Save the history before the next assistant/thinking prefix:
        # completed-turn rendering may omit that prefix on the following turn.
        turn_at = sampling.get("_tinystrata_turn_at")
        if not inkling and sampling.get("strata_checkpoint") is not False and isinstance(turn_at, int) and \
                not isinstance(turn_at, bool) and turn_at > 0:
            keys += f" turn_at={turn_at}"
        # #2228: the pictures' keys (hex, in prompt order): the engine matches a picture by them, not by its embeddings
        ik = sampling.get("strata_img_keys")
        if not inkling and isinstance(ik, list) and ik and all(isinstance(k, str) and k and all(c in "0123456789abcdef" for c in k)
                                                               for k in ik):
            keys += " img_keys=" + ",".join(ik)
        # "strata_prefix" (resolved by Service.resolve_prefix to {"tokens": N}): the first N prompt tokens are a shared
        # prefix - the engine pins the checkpoint there.  Absent or unresolved = as before.
        prefix = sampling.get("strata_prefix")
        if isinstance(prefix, dict):
            pn = prefix.get("tokens")
            if isinstance(pn, int) and not isinstance(pn, bool) and pn > 0:
                keys += f" pin={pn}"
        return keys if inkling else keys + bias_api.engine_key(sampling.get("logit_bias"))

    def _send(self, text: str, *, target=None):
        btrace("send>", text[:60])
        try:
            proc, lock = target if target is not None else (self.proc, self.wlock)
            with lock:
                proc.stdin.write(text + "\n")
                proc.stdin.flush()
        except (OSError, AttributeError, ValueError):     # a restart may have closed this process's pipe
            if target is None:
                code = self.exit_code()
            else:
                code = proc.poll() if proc is not None else None
            raise EngineDied(f"the engine stopped unexpectedly (exit code {code})") from None

    def _control(self, cancel, on_token, stop_when=None, on_quiet=None):
        """Reads the control lines of the request on them (GEN / BGEN), yielding None heartbeats.  Calls on_token(id)
        for each `T`; returns ("done", None) at DONE, or ("badm", continues) at BADM (after DONE).  `stop_when()`
        true sends STOP once (the request is then read to its DONE).  `on_quiet()` runs whenever the engine has been
        quiet for half a second: between two PP lines of a read whose chunks take longer than that."""
        stopped = False
        beat = time.monotonic()
        while True:
            try:
                # A client can leave before the first PP/token.  Poll its Event as often as _take_control does;
                # the ten-second HTTP heartbeat is independent of how promptly STOP reaches the engine.
                line = self.lines.get(timeout=0.5)
            except queue.Empty:
                if cancel.is_set() and not stopped:
                    self._send("STOP")
                    stopped = True
                if on_quiet is not None:
                    on_quiet()
                if time.monotonic() - beat >= 10.0:
                    beat = time.monotonic()
                    yield None
                continue
            beat = time.monotonic()
            if line is None:
                raise self._unexpected_stop()
            if not line.startswith(("PP ", "INFO")):
                btrace("ctl<", self._ctl_mode, line.strip()[:60])
            if line.startswith("T "):
                on_token(int(line[2:]))
                if not stopped and (cancel.is_set() or (stop_when is not None and stop_when())):
                    self._send("STOP")
                    stopped = True
                yield False                              # a token is pending (not a heartbeat)
            elif line.startswith("PP "):
                f = line.split()
                if len(f) >= 3 and f[1].isdigit() and f[2].isdigit():
                    self.progress = (int(f[1]), int(f[2]))
                    self.progress_ms = float(f[3]) if len(f) >= 4 else 0.0
                    self.prefill_tok_s_mean = float(f[4]) if len(f) >= 5 else None
                if not stopped and cancel.is_set():
                    # #879: a Stop during the prompt read went out only after the first token (or after 10 s of
                    # silence, which a stream of PP lines never allows): the engine read the whole prompt first
                    self._send("STOP")
                    stopped = True
                yield None
            elif line.startswith("DONE"):
                self._parse_done(line)
                self._last_done = line
            elif line.startswith("BADM "):
                f = line.split()
                self._ctl_result = ("badm", len(f) >= 3 and f[2] == "1")
                return
            elif line.startswith("YIELDED "):            # the read gave way (BYIELD): <slot> <tokens read>
                f = line.split()
                if len(f) >= 3 and f[1].lstrip("-").isdigit() and f[2].isdigit():
                    self._yielded = (int(f[1]), int(f[2]))
            elif line.startswith("ERR"):
                self._ctl_erred = True                   # #1059: the engine refused it and is idle: no DONE follows
                raise ValueError(line[4:].strip())
            if line.startswith("DONE") and self._ctl_mode == "solo":
                self._ctl_result = ("done", None)
                return

    def _done_finish(self) -> str | None:
        """The finish field of the DONE line the control lines read last (None: none since it was cleared)."""
        f = (getattr(self, "_last_done", None) or "").split()
        return f[5] if len(f) > 5 else None

    def _drain_control(self, until: str, timeout: float = 300.0, born: int | None = None):
        """After a consumer left early: read the control lines up to the next `until` line (DONE or BADM) so the next
        request does not read this one's leftovers.  Returns that line (None: the engine ended or never answered).
        `born`: the engine process (self.gen) the request started on; once that one is gone there is nothing to
        drain - its end line was read already (by the request's own EngineDied), and waiting for another one held
        a request that had failed for the whole 300 s (#1012), or read the lines of the engine that replaced it."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if born is not None and (self.gen != born or not self.alive()):
                return None
            try:
                line = self.lines.get(timeout=max(0.1, min(1.0, end - time.monotonic())))
            except queue.Empty:
                continue
            if line is None:
                return None
            if line.startswith("DONE"):
                self._parse_done(line)
            if line.startswith(until) or line.startswith("ERR"):
                return line
        return None

    def _apply_bdone(self, f: list[str]) -> None:
        """`BDONE <slot> <produced> <finish> <ms>` into this request's figures."""
        if len(f) >= 5 and isinstance(self.last, dict):
            self.last = {**self.last, "finish": f[3], "decode_ms": float(f[4]),
                         "generated": int(f[2]) if f[2].isdigit() else self.last.get("generated")}

    def _bdone_after_eos(self, slot: int, born: int, wait_s: float = 2.0):
        """#1869: a request in a slot whose consumer left at the stop token has its BDONE right behind it (the engine prints it
        in the same window).  Read it here, so the request's figures are the slot leg's (the background wait would eat it,
        and the request kept the admission's single token).  None when it does not come in `wait_s`: then the background
        wait takes over."""
        queues = self.slot_q
        if getattr(self, "starting", False) or self.gen != born or slot >= len(queues):
            return None
        end = time.monotonic() + wait_s
        while time.monotonic() < end:
            try:
                line = queues[slot].get(timeout=max(0.05, end - time.monotonic()))
            except queue.Empty:
                return None
            if line is None:
                return None
            if line.startswith("BDONE "):
                return line
        return None

    def _release_slot_when_done(self, slot: int, stream: list[int] | None = None, *, born: int):
        """A slot whose consumer left (a stop token, a stop string, a disconnect): BSTOP it and free it once the engine
        says BDONE (in the background).  `stream`: the prompt and every token of it so far - with the tokens still to
        come before BDONE, all but the last are what the slot holds then (the next turn of its conversation)."""
        with self.slot_cv:
            queues, busy, held = self.slot_q, self.slot_busy, self.slot_held
            releasing, claims = self.slot_releasing, self.slot_claims
            target = self.proc, self.wlock
            if getattr(self, "starting", False) or self.gen != born or slot >= len(queues):
                return
            # Transfer the claim before the waiter can free the slot. Its BDONE may already be queued.
            releasing.add(slot)
            claims.discard(slot)
            held[slot] = []
        try:
            self._send(f"BSTOP {slot}", target=target)
        except EngineDied:
            pass
        q = queues[slot]

        def wait():
            end = time.monotonic() + 600.0
            tail = list(stream or [])
            while time.monotonic() < end:
                try:
                    line = q.get(timeout=5.0)
                except queue.Empty:
                    continue
                if line is None:
                    tail = []
                    break
                if line.startswith("BT "):
                    try:
                        tail.append(int(line.split()[2]))
                    except (IndexError, ValueError):
                        tail = []
                if line.startswith("BDONE "):
                    if line.split()[3:4] == ["nonfinite"]:   # #879: the engine dropped the slot's state
                        tail = []
                    break
            held[slot] = tail[:-1] if stream and tail else []
            with self.slot_cv:
                busy[slot] = False
                releasing.discard(slot)
                self.slot_cv.notify_all()
        threading.Thread(target=wait, daemon=True).start()

    BGEN_REFUSALS_MAX = 6    # #1994: how often one request tries another slot after the engine refused a BGEN
    SLOT_PARK_S = 2.0        # ... and how long a refused slot stays out of the picks

    def _park_slot(self, slot: int) -> None:
        """#1994: the engine refused a BGEN for `slot`.  Keep it busy here for SLOT_PARK_S (no request owns it), then
        give it back: the engine's view has caught up, or the next refusal parks it again."""
        with self.slot_cv:
            self.slot_claims.discard(slot)
            self.slot_busy[slot] = True
        busy = self.slot_busy

        def free():
            with self.slot_cv:
                if slot not in self.slot_claims and slot not in self.slot_releasing:
                    busy[slot] = False
                self.slot_cv.notify_all()
        t = threading.Timer(self.SLOT_PARK_S, free)
        t.daemon = True
        t.start()

    ORPHAN_SLOT_S = 3.0   # #1603: a busy flag nobody owns this long is a leak and is given back

    def _reap_orphan_slots(self) -> list[int]:
        """#1603: free the slots whose busy flag has no owner (no request holds or reserves them and no BDONE wait is
        running for them).  The caller holds slot_cv.  A flag that leaked kept every later request waiting for a slot
        that nothing would free - with nothing running, nothing queued and nothing for the frozen-engine check to see.
        A slot is only given back after it has looked ownerless for ORPHAN_SLOT_S, so a flag set a moment before its
        owner registers is never taken."""
        now = time.monotonic()
        freed = []
        for b, busy in enumerate(self.slot_busy):
            if busy and b not in self.slot_claims and b not in self.slot_releasing:
                first = self._orphan_seen.setdefault(b, now)
                if now - first >= self.ORPHAN_SLOT_S:
                    self.slot_busy[b] = False
                    self._orphan_seen.pop(b, None)
                    freed.append(b)
            else:
                self._orphan_seen.pop(b, None)
        if freed:
            print(f"[strata] parallel: slot(s) {', '.join(map(str, freed))} were marked busy with no request using them "
                  "(issue #1603); freed, the waiting request goes on", flush=True)
            self.slot_cv.notify_all()
        return freed

    YIELDS_MAX = 2   # #656: how often one request's prompt read gives way to a shorter waiting one

    def _take_control(self, cancel, plen: int, after_epoch: int | None = None):
        """Waits for the control lines (one prompt read at a time), yielding None heartbeats; False when cancelled.
        `after_epoch`: a request whose read gave way lets the requests waiting then go first."""
        entry = [plen]
        with self.slot_cv:
            self.waiting += 1
            self.wait_lens.append(entry)
        beat = time.monotonic()
        try:
            while True:
                if not self.alive() and not getattr(self, "starting", False):
                    # #1012: the engine is gone and nobody is starting it again: this request was not sent, so it
                    # ends now (a clean 503) instead of waiting for control lines nothing will answer on.  While a
                    # restart is under way it keeps waiting and goes on with the new engine.
                    raise EngineDied("the engine stopped while this request waited; it was not sent")
                with self.slot_cv:
                    turn = after_epoch is None or self.ctl_epoch > after_epoch or self.waiting <= 1
                if turn and self.ctl.acquire(timeout=0.5):
                    if self.alive():
                        break
                    self.ctl.release()                  # it died (or is being restarted) while this one was getting
                    turn = False                        # the lines: not the engine this request was meant for
                if not turn:
                    with self.slot_cv:
                        self.slot_cv.wait(timeout=0.5)
                if cancel.is_set():
                    return False
                if time.monotonic() - beat >= 10.0:     # a heartbeat every 10 s, as the engine's own wait
                    beat = time.monotonic()
                    yield None
        finally:
            with self.slot_cv:
                self.waiting = max(0, self.waiting - 1)
                if entry in self.wait_lens:
                    self.wait_lens.remove(entry)
        with self.slot_cv:
            self.ctl_epoch += 1
            self.slot_cv.notify_all()
        return True

    SOLO_AGAIN_MAX = 2      # how often a request left alone in a slot goes back to the solo path
    SOLO_AGAIN_MIN_LEFT = 32  # ... only with at least this many tokens still allowed (max_tokens)

    def _may_go_solo(self, left: int, times: int, embeddings) -> bool:
        """A request decoding in a slot that is alone now (no other slot busy, nobody waiting) goes back to the solo
        path with its MTP drafts: the engine continues it from the slot's sessions (its slot cache; INFO
        slot_cache=1).  STRATA_PARALLEL_SOLO=0 keeps it in the slot."""
        if (embeddings or times >= self.SOLO_AGAIN_MAX or left < self.SOLO_AGAIN_MIN_LEFT or
                not (self.info or {}).get("slot_cache") or os.environ.get("STRATA_PARALLEL_SOLO") == "0"):
            return False
        with self.slot_cv:
            return sum(1 for b in self.slot_busy if b) == 1 and self.waiting == 0

    def _shorter_waiting(self, plen: int) -> bool:
        """#656: someone waits for the control lines with a prompt under half this one's: worth giving way to."""
        with self.slot_cv:
            return any(e[0] * 2 <= plen for e in self.wait_lens)

    def generate_batched(self, ids, max_new, sampling, cancel, embeddings=None):
        """--batch.  Alone (no slot busy, nobody waiting): the solo path (GEN, with drafts: the fastest stream)
        - and when another request arrives meanwhile, this one is STOPped and continues in a batch slot (BGEN with
        its prompt + what it generated: the engine reuses that prefix).  Otherwise: BGEN into a free slot, then the
        slot's own BT lines until BDONE.  Several requests run at once; the control lines (prompt reading, admission)
        are taken one request at a time - and a long prompt read gives way at a chunk boundary to a waiting request
        with a much shorter prompt (#656: `BYIELD <slot>`; the part read waits in a slot and the read goes on after).
        A consumer that stops early leaves the engine in step: the solo request is STOPped and read to its DONE, an
        admission to its BADM, a slot is BSTOPped and freed at its BDONE."""
        if not self.alive():
            raise EngineDied("the engine is unavailable; this request was not sent")
        self.progress, self.progress_ms, self.reused = None, 0, 0
        born = self.gen                                 # the engine process this request is sent to
        keys = self.sampling_keys(sampling or {}, arch=getattr(self, "_tinystrata_arch", None))
        out: list[int] = []
        pending: list[int] = []
        prompt, left = list(ids), int(max_new)
        reused0 = None      # the first read's reused tokens: a continued leg's count includes this request's own output
        carry = {}          # #1869: the figures of the legs that ended in a hand-back to the solo path (the final DONE adds to them)
        ok = yield from self._take_control(cancel, len(prompt))
        if not ok:
            return
        holding, born = True, self.gen                  # (the engine it now has the control lines of)
        btrace("ctl acquired")
        slot, gen0, reserved = None, None, None
        phase = "none"            # solo -> (admit -> slot) ; "done" once the engine has finished with this request
        stop_sent = False
        yields, solo_again, refused = 0, 0, 0
        admit_wait, admit_since, admit_said = False, 0.0, False   # #1603: waiting for a slot, since when, said
        try:
            while True:   # a request in a slot that is left alone goes back to the solo path
                if not holding:
                    ok = yield from self._take_control(cancel, len(prompt))
                    if not ok:
                        return
                    holding, born = True, self.gen                  # (the engine it now has the control lines of)
                with self.slot_cv:
                    alone = not any(self.slot_busy) and self.waiting == 0
                if alone and left > 1:
                    head = f"GENI {left}{keys} {embeddings}" if embeddings else f"GEN {left}{keys}"
                    self._last_done = None                  # (#879: this request's DONE decides below)
                    self._send(f"{head} {','.join(str(int(t)) for t in prompt)}")
                    phase = "solo"
                    self._ctl_mode, self._ctl_result, self._yielded = "solo", None, None
                    self._ctl_erred = False
                    def others():
                        with self.slot_cv:
                            return self.waiting > 0

                    def give_way():   # at a PP line, and between two far apart (the engine takes it at its next boundary)
                        nonlocal reserved
                        if (reserved is None and not out and not embeddings and yields < self.YIELDS_MAX and
                                self._shorter_waiting(len(prompt))):
                            with self.slot_cv:          # the slot the part read will wait in
                                reserved = self.pick_slot(prompt)
                                if reserved is not None:
                                    self.slot_busy[reserved] = True
                                    self.slot_claims.add(reserved)
                            if reserved is not None:
                                self._send(f"BYIELD {reserved}")
                    for x in self._control(cancel, pending.append, stop_when=others, on_quiet=give_way):
                        while pending:
                            t = pending.pop(0)
                            out.append(t)
                            yield t
                        if x is None:                       # a heartbeat (False: a token, flushed above)
                            give_way()
                            yield None
                    phase = "none"                          # its DONE is read
                    while pending:
                        t = pending.pop(0)
                        out.append(t)
                        yield t
                    if self._done_finish() == "nonfinite":    # #879 (never promoted to a slot)
                        raise EngineNonFinite("the engine's logits became non-finite (#879)")
                    if self._yielded is not None and reserved is not None and self._yielded[0] == reserved:
                        slot, reserved = reserved, None     # gave way: the read goes on in that slot (below)
                    elif reserved is not None:              # it did not give way: the slot is free again
                        with self.slot_cv:
                            self.slot_busy[reserved] = False
                            self.slot_claims.discard(reserved)
                            self.slot_cv.notify_all()
                        reserved = None
                    if slot is None:
                        finish = (self.last or {}).get("finish") if isinstance(self.last, dict) else None
                        left = int(max_new) - len(out)
                        if cancel.is_set() or left <= 0 or finish in ("stop", "length") or (out and out[-1] in EOS_IDS):
                            return
                        if reused0 is None:
                            reused0 = (self.last or {}).get("reused")
                        carry_leg(carry, self.last)         # #1869: the solo leg's figures; the slot's admission (a copy of
                                                            # the held prefix: prompt_read 1) and BDONE replace them
                        prompt = list(ids) + out            # promoted: it continues in a batch slot from here
                while True:
                    if slot is None:
                        # a free slot (they free themselves at BDONE, which needs no control lines): the one that holds
                        # the start of this prompt (its conversation's last turn), else the one used longest ago.
                        # With none free the control lines are given back while waiting: a slot can be held by a read
                        # that gave way (BYIELD) and needs them to go on, so waiting with them is a deadlock - long,
                        # long, short at 0.25 s steps under parallel: 2 (ENGINE_REVIEW finding 1, reproduced in 0.1.41).
                        while True:
                            with self.slot_cv:
                                slot = self.pick_slot(prompt)
                                if slot is not None:
                                    self.slot_busy[slot] = True
                                    self.slot_claims.add(slot)
                                    if admit_wait:
                                        admit_wait = False
                                        self.admitting = max(0, self.admitting - 1)
                                    break
                                if not admit_wait:          # #1603: counted while it waits for a slot (it holds no
                                    admit_wait, admit_since = True, time.monotonic()   # control lines then)
                                    self.admitting += 1
                            if holding:
                                self.ctl.release()
                                holding = False
                            with self.slot_cv:
                                if self.pick_slot(prompt) is None:
                                    if (ENGINE_STALL_S or 0) > 0 and time.monotonic() - admit_since >= ENGINE_STALL_S:
                                        # the stall check of #1317 only watches a request on the control lines; one
                                        # waiting here is covered by looking for a slot nobody owns, and by saying so
                                        if not admit_said:
                                            admit_said = True
                                            busy = [b for b, v in enumerate(self.slot_busy) if v]
                                            print(f"[strata] parallel: a request has waited {time.monotonic() - admit_since:.0f} s "
                                                  f"for a free slot (busy: {busy}, in use: {sorted(self.slot_claims)}, "
                                                  f"ending: {sorted(self.slot_releasing)}) (issue #1603)", flush=True)
                                    self._reap_orphan_slots()
                                if self.pick_slot(prompt) is None:
                                    self.slot_cv.wait(timeout=1.0)
                            if cancel.is_set():
                                return
                            if not holding:
                                ok = yield from self._take_control(cancel, len(prompt))
                                if not ok:
                                    return
                                holding, born = True, self.gen
                    if self._yielded is not None:           # it gave way: the others waiting then go first
                        self.slot_held[slot] = list(prompt[:self._yielded[1]])
                        self._yielded = None
                        yields += 1
                        self.ctl.release()
                        holding = False
                        with self.slot_cv:
                            epoch = self.ctl_epoch
                        ok = yield from self._take_control(cancel, len(prompt), after_epoch=epoch)
                        if not ok:
                            return
                        holding, born = True, self.gen                  # (the engine it now has the control lines of)
                    while not self.slot_q[slot].empty():
                        self.slot_q[slot].get_nowait()
                    head = f"BGENI {slot} {left}{keys} {embeddings}" if embeddings else f"BGEN {slot} {left}{keys}"
                    live = {"slot": slot, "state": "reading", "prompt_tokens": len(prompt), "generated": 0,
                            "started": time.time(), "first_token": None}
                    self.slot_live[slot] = live
                    self._last_done = None                  # (#879: this admission's DONE decides below)
                    self._send(f"{head} {','.join(str(int(t)) for t in prompt)}")
                    self.slot_held[slot] = []               # the admission overwrites what the slot held
                    phase = "admit"
                    self._ctl_mode, self._ctl_result, self._yielded = "batch", None, None
                    self._ctl_erred = False
                    asked = False

                    def ask():        # as give_way above, for the slot this admission reads into
                        nonlocal asked
                        if (not asked and not embeddings and yields < self.YIELDS_MAX and
                                self._shorter_waiting(len(prompt))):
                            self._send(f"BYIELD {slot}")
                            asked = True
                    try:
                        for x in self._control(cancel, pending.append, on_quiet=ask):
                            while pending:
                                t = pending.pop(0)
                                out.append(t)
                                yield t
                            if x is None:
                                ask()
                                yield None
                    except ValueError as e:
                        # #1994: the engine says this slot is not free (its view and ours differ for a moment, or a
                        # slot it still holds).  That is not the request's fault and nothing was read: park the slot
                        # for a moment (busy here too), and wait for another one - never a 400 for the conversation.
                        if not (self._ctl_erred and str(e).startswith("BGEN:") and left >= 1 and not cancel.is_set()):
                            raise
                        refused += 1
                        print(f"[strata] parallel: the engine refused slot {slot} ({e}); trying another slot "
                              f"({refused}/{self.BGEN_REFUSALS_MAX}) (issue #1994)", flush=True)
                        if refused > self.BGEN_REFUSALS_MAX:
                            raise GpuBusy("the engine's batch slots are not free right now; try again in a moment",
                                      retry_after=5) from e
                        self.slot_live[slot] = None
                        self.slot_held[slot] = []
                        phase = "none"
                        self._ctl_erred = False
                        self._park_slot(slot)
                        slot = None
                        continue
                    cont = bool(self._ctl_result and self._ctl_result[1])
                    phase = "slot" if cont else "none"
                    while pending:
                        t = pending.pop(0)
                        out.append(t)
                        yield t
                    if not cont and self._done_finish() == "nonfinite":   # #879
                        raise EngineNonFinite("the engine's logits became non-finite (#879)")
                    if not cont and self._yielded is not None and self._yielded[0] == slot and not cancel.is_set():
                        continue                            # gave way: again once the shorter request is in
                    break
                self.ctl.release()
                holding = False
                if not cont:
                    return
                live.update(state="decoding", first_token=time.time(), generated=len(out))
                gen0 = len(out) - 1                         # the admission's own token: the slot feeds it first
                going_solo = False
                while True:
                    try:
                        line = self.slot_q[slot].get(timeout=10.0)
                    except queue.Empty:
                        if cancel.is_set() and not stop_sent:
                            self._send(f"BSTOP {slot}")
                            stop_sent = True
                        yield None
                        continue
                    if line is None:
                        phase = "none"
                        raise self._unexpected_stop()
                    if line.startswith("BT "):
                        t = int(line.split()[2])
                        out.append(t)
                        live["generated"] = len(out)
                        if cancel.is_set():
                            if not stop_sent:
                                self._send(f"BSTOP {slot}")
                                stop_sent = True
                            continue
                        yield t
                        if not going_solo and not stop_sent and self._may_go_solo(int(max_new) - len(out), solo_again,
                                                                                  embeddings):
                            self._send(f"BSTOP {slot}")         # alone now: on with the drafts (below)
                            going_solo = True
                    elif line.startswith("BDONE "):
                        phase = "none"
                        f = line.split()
                        self._apply_bdone(f)
                        # what the slot's sessions hold now: the prompt and every token fed (all but the last one)
                        self.slot_held[slot] = list(prompt) + out[gen0:-1] if len(out) > gen0 else []
                        if f[3:4] == ["nonfinite"]:              # #879: the engine dropped the slot's state
                            self.slot_held[slot] = []
                            raise EngineNonFinite("the engine's logits became non-finite (#879)")
                        if (going_solo and f[3:4] == ["cancel"] and not cancel.is_set() and len(out) < int(max_new)
                                and not (out and out[-1] in EOS_IDS)):
                            # the solo path continues it: the engine copies the slot's sessions back (all but the
                            # last token are in them) and decodes with MTP drafts again
                            carry_leg(carry, self.last)         # #1869: the solo path's DONE replaces these figures
                            self.slot_live[slot] = None
                            self.slot_used[slot] = time.time()
                            with self.slot_cv:
                                self.slot_busy[slot] = False
                                self.slot_claims.discard(slot)
                                self.slot_cv.notify_all()
                            slot, gen0 = None, None
                            if reused0 is None:
                                reused0 = (self.last or {}).get("reused")
                            prompt, left = list(ids) + out, int(max_new) - len(out)
                            solo_again += 1
                            btrace("back to the solo path")
                            break
                        return
        finally:
            # a consumer that left early (or an error): keep the engine and this server in step
            btrace("finally phase", phase, "slot", slot, "holding", holding)
            try:
                if phase in ("solo", "admit") and (self.gen != born or not self.alive()):
                    phase = "none"                      # #1012: its engine is gone: nothing to stop or drain
                if phase in ("solo", "admit") and self._ctl_erred:
                    phase = "none"                      # #1059: it ended on the engine's ERR: no DONE to wait 300 s for
                if phase == "solo":
                    self._send("STOP")
                    self._drain_control("DONE", born=born)
                elif phase == "admit":
                    line = self._drain_control("BADM", born=born)
                    if line and line.startswith("BADM ") and line.split()[2:3] == ["1"]:
                        phase = "slot"
            except EngineDied:
                pass
            bdone_in = False
            if phase == "slot" and slot is not None and out and out[-1] in EOS_IDS and self.gen == born:
                bd = self._bdone_after_eos(slot, born)      # (#1869) the slot's figures, not the admission's
                if bd is not None:
                    self._apply_bdone(bd.split())
                    bdone_in = True
            if reused0 is not None and isinstance(self.last, dict):
                self.last = {**self.last, "reused": reused0}
            if carry and isinstance(self.last, dict):
                self.last = add_carry(carry, self.last)
            if holding:
                self.ctl.release()
            if admit_wait:
                with self.slot_cv:
                    self.admitting = max(0, self.admitting - 1)
            if reserved is not None or slot is not None:
                stream = list(prompt) + out[gen0:] if phase == "slot" and gen0 is not None and len(out) > gen0 else None
                with self.slot_cv:
                    # Restart replaces these lists. Capture them before checking whose slots these are.
                    busy, claims, held = self.slot_busy, self.slot_claims, self.slot_held
                    live, used = self.slot_live, self.slot_used
                    current = not getattr(self, "starting", False) and self.gen == born
                    release = current and slot is not None and phase == "slot" and not bdone_in
                    if current and reserved is not None:
                        busy[reserved] = False
                        claims.discard(reserved)
                        self.slot_cv.notify_all()
                    if current and slot is not None:
                        live[slot] = None
                        used[slot] = time.time()
                        if not release:
                            if bdone_in:
                                held[slot] = stream[:-1] if stream else []
                            busy[slot] = False
                            claims.discard(slot)
                            self.slot_cv.notify_all()
                if release:
                    self._release_slot_when_done(slot, stream, born=born)

    slot_groups = 1         # --batch-groups (set when the engine starts)
    SLOT_PREFIX_MIN = 512   # a held prefix shorter than this is not worth unbalancing the pipeline's groups

    def pick_slot(self, prompt: list[int]) -> int | None:
        """A free slot for `prompt` (the caller holds slot_cv): the one whose held tokens are the longest start of the
        prompt (the engine then reads only the rest), else an empty one, else the one used longest ago - so the
        conversations other slots hold stay for their next turns.  None: every slot is busy."""
        free = [b for b in self.slot_order if not self.slot_busy[b]]
        if not free:
            return None
        gs = getattr(self, "slot_gs", 0)
        if gs:
            # pipelined groups: the engine keeps no pipelined slot as a conversation cache, so nothing is worth keeping
            # free for a next turn.  A group's window spans its slots up to its last busy one, so first fill a hole
            # below a busy slot of the same group (it costs no extra row), then follow the spreading order
            # (reported on #793: least-recently-used picks left leading holes, [_ B], that cost a whole row each)
            def fills_hole(b):
                g0 = b - b % gs
                return any(self.slot_busy[x] for x in range(b + 1, g0 + gs))
            return min(free, key=lambda b: (not fills_hole(b), self.slot_order.index(b)))
        def held_prefix(b):
            h = self.slot_held[b]
            return len(h) if h and len(h) < len(prompt) and prompt[:len(h)] == h else 0
        best = max(free, key=held_prefix)
        # without --batch-groups a held prefix of any length is taken, as before
        if held_prefix(best) >= (self.SLOT_PREFIX_MIN if self.slot_groups > 1 else 1):
            return best
        # with --batch-groups: the group with the fewest busy slots first, so the requests spread over the
        # pipeline's stages (two requests in one group leave the other stage idle); then empty, then least recent
        busy_in = {}
        for b in range(self.batch):
            if self.slot_busy[b]:
                busy_in[self.slot_group[b]] = busy_in.get(self.slot_group[b], 0) + 1
        return min(free, key=lambda b: (busy_in.get(self.slot_group[b], 0) if self.slot_groups > 1 else 0,
                                        bool(self.slot_held[b]), self.slot_used[b]))

    def slots_view(self) -> list[dict]:
        """/metrics: each batch slot - idle (with the tokens it holds for a next turn), reading or decoding."""
        now, view = time.time(), []
        for b in range(self.batch):
            r = self.slot_live[b]
            if r is None:
                view.append({"slot": b, "state": "idle", "held_tokens": len(self.slot_held[b])})
                continue
            ft = r.get("first_token")
            view.append({"slot": b, "state": r["state"], "prompt_tokens": r["prompt_tokens"],
                         "generated": r["generated"], "elapsed_s": round(now - r["started"], 1),
                         "tok_s": round(r["generated"] / max(1e-6, now - ft), 1) if ft else None})
        return view

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        """Yields token ids, and None as a heartbeat every 10 s while the engine is quiet (reading a long prompt):
        the HTTP layer turns it into an SSE comment, which keeps clients' watchdogs calm and notices a client that
        has gone.  A consumer that stops early (or `cancel`) makes the engine STOP, so it does not run to max_new."""
        if not self.alive():
            raise EngineDied("the engine is unavailable; this request was not sent")
        bias_api.validate_request(sampling or {}, self, None)
        if getattr(self, "batch", 0):
            yield from self.generate_batched(ids, max_new, sampling, cancel, embeddings)
            return
        self.progress, self.progress_ms, self.reused = None, 0, 0
        self.prefill_tok_s_mean = None
        # an image request takes the same sampling keys as text (#75: it used to decode greedily whatever was asked)
        keys = self.sampling_keys(sampling or {}, arch=getattr(self, "_tinystrata_arch", None))
        head = f"GENI {int(max_new)}{keys} {embeddings}" if embeddings else f"GEN {int(max_new)}{keys}"
        try:
            self.proc.stdin.write(f"{head} {','.join(str(int(t)) for t in ids)}\n")
            self.proc.stdin.flush()
        except OSError:                                  # the pipe is gone: the engine died (not the client)
            raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None
        done = False
        # #481: how long the engine may stay silent from here.  Until the first line: the request's first prompt
        # chunk at the slowest prompt reading on top of silence_s; a PP line resets it to its own chunk's time.
        silence = float(self.silence_s or 0)
        allow = silence + min(len(ids), PP_CHUNK_MAX) / PP_FLOOR_TOK_S if silence > 0 else 0.0
        heard, read_to = time.monotonic(), 0
        beat = heard
        stall_s = ENGINE_STALL_S or 0.0
        stall_state: dict = {}
        try:
            while True:
                wait = 10.0
                if allow > 0:
                    wait = min(wait, allow - (time.monotonic() - heard))
                    if wait <= 0:
                        done = True                       # no STOP and no drain: nothing is listening
                        raise self._silent(f"the engine said nothing for {time.monotonic() - heard:.0f} s during "
                                           "the request")
                try:
                    line = self.lines.get(timeout=min(wait, 0.5))
                except queue.Empty:
                    if cancel.is_set():
                        return
                    if stall_s > 0:
                        try:
                            self._stall_check(heard, stall_state, stall_s)
                        except EngineSilent:
                            done = True                   # as above: nothing is listening
                            raise
                    if allow > 0 and time.monotonic() - heard >= allow:
                        continue                          # enforce the expired deadline before another heartbeat
                    if time.monotonic() - beat >= 10.0:
                        beat = time.monotonic()
                        yield None                        # polling cancellation does not add HTTP heartbeats
                    continue
                if line is None:
                    done = True
                    raise self._unexpected_stop()
                heard = time.monotonic()                  # any line is output: T, PP, RESUME, INFO ...
                beat = heard
                if stall_state:
                    stall_state.clear()
                if line.startswith("T "):
                    allow = silence
                    if cancel.is_set():
                        return
                    yield int(line[2:])
                elif line.startswith("PP "):
                    f = line.split()
                    if len(f) >= 3 and f[1].isdigit() and f[2].isdigit():
                        self.progress = (int(f[1]), int(f[2]))             # prompt progress, one per chunk: also a heartbeat (the
                        self.progress_ms = float(f[3]) if len(f) >= 4 else 0.0
                        self.prefill_tok_s_mean = float(f[4]) if len(f) >= 5 else None
                        rate, chunk = self.prefill_tok_s_mean or 0.0, int(f[1]) - read_to
                        read_to = int(f[1])
                        if silence > 0 and rate > 0 and chunk > 0:   # #481: the next chunk, as long as this one
                            allow = max(silence, PP_SLACK * chunk / rate)
                    if cancel.is_set():                   # lines reset the 10 s wait, so without this a long prompt
                        return                            # would send no keep-alives at all)
                    yield None
                elif line.startswith("RESUME "):          # the reused tokens: the first chunk starts after them
                    try:
                        read_to = self.reused = int(line.split()[1])
                    except (IndexError, ValueError):
                        pass
                elif line.startswith("DONE"):
                    self._parse_done(line)
                    done = True
                    if self.last.get("finish") == "nonfinite":   # #879
                        raise EngineNonFinite("the engine's logits became non-finite (#879)")
                    return
                elif line.startswith("ERR"):
                    done = True
                    raise ValueError(line[4:].strip())
        finally:
            if not done:                                  # the consumer stopped early: stop the engine, drain to DONE
                # close/restart can close stdin or clear proc while the consumer
                # is leaving. A failed STOP must not replace its own outcome.
                proc = self.proc
                if self.can_stop and proc is not None:
                    try:
                        proc.stdin.write("STOP\n")
                        proc.stdin.flush()
                    except (OSError, ValueError):
                        pass
                # #481: never an untimed wait here - it holds the request FIFO, and an engine that lost step never
                # answers.  An engine that honours STOP gets the current allowance in all (a STOP during a prompt
                # chunk is seen after it); an older one runs on to max_new, so each line only has to come in time.
                heard = time.monotonic()
                while True:
                    left = allow - (time.monotonic() - heard) if allow > 0 else None
                    try:
                        if left is not None and left <= 0:
                            raise queue.Empty
                        line = self.lines.get(timeout=left)
                    except queue.Empty:
                        raise self._silent("the engine did not finish the request after it was stopped (STOP) "
                                           f"within {allow:.0f} s") from None
                    if line is None or line.startswith("ERR"):
                        break
                    if line.startswith("DONE"):
                        self._parse_done(line)
                        break
                    if not self.can_stop:
                        heard = time.monotonic()

    def _activity(self) -> tuple[float, int] | None:
        """#1317: (CPU seconds, I/O bytes) the engine process has used so far, or None when they cannot be read."""
        try:
            import psutil
            pr = psutil.Process(self.proc.pid)
            t = pr.cpu_times()
            io = pr.io_counters()
            return (t.user + t.system, io.read_bytes + io.write_bytes)
        except Exception:  # noqa: BLE001 - psutil missing, the process gone, no permission: no reading
            return None

    def _stall_check(self, heard: float, state: dict, stall_s: float) -> None:
        """#1317: called while the engine is silent.  Takes a baseline soon after the last line, and at stall_s of silence
        compares: no CPU and no I/O in all that time -> the engine is ended (EngineSilent); work going on -> one warning."""
        age = time.monotonic() - heard
        if state.get("base") is None:
            state["base"] = self._activity()
            return
        if age < state.get("next", stall_s) or state["base"] is None:
            return
        now = self._activity()
        try:
            gpu_working = bool(self.gpu_busy()) if self.gpu_busy is not None else False
        except Exception:  # noqa: BLE001 - a telemetry hiccup must not decide anything
            gpu_working = False
        if now is not None and not gpu_working and engine_frozen(state["base"], now):
            raise self._silent(f"the engine said nothing for {age:.0f} s and used no CPU or disk in that time (frozen; "
                               "STRATA_ENGINE_STALL_S sets this, 0 = off)")
        if now is not None:   # working: look again after another window from here, and say so once
            state["base"], state["next"] = now, age + stall_s
            if not state.get("warned"):
                state["warned"] = True
                print(f"[strata] the engine has said nothing for {age:.0f} s but is still working; it is not ended (the "
                      "limit is engine_silence_s). If it is stuck, \"engine_silence_s\" can be set lower.", flush=True)
        else:
            state["next"] = float("inf")   # no reading (psutil missing): nothing to decide on

    def _silent(self, what: str) -> EngineSilent:
        """#481: end an engine that lost step with the server (its main thread waits for a command the server never
        sends), so the next request starts it again: killed now, its GPU and RAM go back with the process."""
        self.silent_note = ("エンジンからの応答が途絶えたため停止しました。応答待ち時間はモデル設定の "
                            f"engine_silence_s で調整できます。繰り返し発生する場合の報告先　{SUPPORT_URL}")
        self.ended = True                               # not alive from now: the next request restarts it
        proc = self.proc
        try:
            proc.kill()
            proc.wait(timeout=20)                       # restart() -> close() handles one that is still exiting
        except (OSError, AttributeError, subprocess.TimeoutExpired):
            pass
        return EngineSilent(f"{what}; the server ended the engine")

    def session_file(self, action: str, path: str) -> dict:
        """Disk sessions: `SAVE <path>` / `RESTORE <path>` between requests (the caller holds the service FIFO).
        -> {"tokens", "bytes", "ms"}.  SessionRefused (kind, published) when the engine refused or failed the file and
        is still in step (`SERR <kind> <0|1> <reason>`).  Any line this exchange does not allow - an unknown or
        malformed one, a bare ERR, an answer with negative counts or a non-finite time - means the two sides lost
        step: the engine is ended (EngineDied) and the next request starts it again.  EngineDied also when it ended
        by itself (a restore transfer that failed after the device state changed ends it on purpose: FATAL), and
        EngineSilent (#481) when it printed nothing valid for engine_silence_s - a SESSION progress line (one per
        block of the file moved, at most 16 MiB) counts only when its numbers are.  `SWAIT <phase> <seconds>` announces
        a step that blocks in one call (a flush, the device transfer): until the next line the wait is that step's
        explicit allowance (at most SESSION_WAIT_MAX_S) when it is longer than engine_silence_s - no more, so a step
        that never ends is still ended."""
        if action not in ("save", "restore") or any(c in path for c in "\r\n\0"):
            raise ValueError("invalid session command")
        try:
            with self.wlock:
                stream = self.proc.stdin
                stream.write(f"{'SAVE' if action == 'save' else 'RESTORE'} {path}\n")
                stream.flush()
        except (OSError, AttributeError, ValueError):  # close() may already have detached the child or closed stdin
            raise self._unexpected_stop() from None
        silence = float(self.silence_s or 0)
        heard = time.monotonic()
        want = "SAVED" if action == "save" else "RESTORED"

        def out_of_step(line: str) -> EngineDied:
            self.ended = True                               # not alive from now: the next request restarts it
            try:
                self.proc.kill()
                self.proc.wait(timeout=20)
            except (OSError, AttributeError, subprocess.TimeoutExpired):
                pass
            return EngineDied(f"the engine answered a session {action} with {line.strip()[:200]!r}; "
                              "the server ended the engine")

        def count(s: str) -> int:
            if not s.isdigit():                             # no sign, no blank, no fraction
                raise ValueError
            return int(s)

        last_done = -1
        allow = 0.0                                         # the announced blocking step's allowance, seconds
        while True:
            limit = max(silence, allow)
            left = limit - (time.monotonic() - heard) if silence > 0 else None
            try:
                if left is not None and left <= 0:
                    raise queue.Empty
                line = self.lines.get(timeout=left)
            except queue.Empty:
                raise self._silent(f"the engine said nothing for {limit:.0f} s during a session {action}"
                                   + (f" (in a blocking step allowed {allow:.0f} s)" if allow > silence else "")) from None
            if line is None:
                raise self._unexpected_stop()
            f = line.split()
            head = f[0] if f else ""
            if head == "SESSION":                          # a large file moving: progress, and a heartbeat
                try:
                    if len(f) != 3:
                        raise ValueError
                    done, total = count(f[1]), count(f[2])
                    if done > total or done < last_done:
                        raise ValueError
                except ValueError:
                    raise out_of_step(line) from None
                last_done = done
                heard, allow = time.monotonic(), 0.0
                continue
            if head == "SWAIT":                            # a blocking step starts: its bounded allowance
                try:
                    if len(f) != 3 or not f[1].isalpha() or not f[1].isascii():
                        raise ValueError
                    seconds = count(f[2])
                    if not 0 < seconds <= SESSION_WAIT_MAX_S:
                        raise ValueError
                except ValueError:
                    raise out_of_step(line) from None
                heard, allow = time.monotonic(), float(seconds)
                continue
            if head == "FATAL":
                raise EngineDied(line[6:].strip() or "the engine ended during a session restore")
            if head == "SERR":
                parts = line.rstrip("\r\n").split(" ", 3)
                if len(parts) != 4 or parts[1] not in SessionRefused.STATUS or parts[2] not in ("0", "1"):
                    raise out_of_step(line)
                raise SessionRefused(parts[1], parts[3].strip(), parts[2] == "1")
            if head == want:
                try:
                    if len(f) != 4:
                        raise ValueError
                    tokens, size, ms = count(f[1]), count(f[2]), float(f[3])
                    if not math.isfinite(ms) or ms < 0:
                        raise ValueError
                except ValueError:
                    raise out_of_step(line) from None
                return {"tokens": tokens, "bytes": size, "ms": ms}
            if head == "INFO" or head == "WARN":          # engine log lines may interleave; they are not answers
                heard = time.monotonic()
                continue
            raise out_of_step(line)

    def close(self):
        """End the engine process: QUIT first (the engine frees its memory itself - unpinning tens of GB can take
        a while). Verified sub-4-MiB HIP gets 60 s for QUIT; other paths get 20 s.
        Skip QUIT if the protocol has ended. Terminate and kill each retain 20 s.
        Raises EngineStuck if the child is still running."""
        proc = self.proc
        if proc is None:
            return
        quit_wait = None if getattr(self, "ended", False) else engine_quit_wait(getattr(self, "info", None))
        self.ended = True
        stop_native_process(proc, "TinyStrata", quit_wait, 20, terminate_wait=20)
        if self.pump is not None and self.pump.ident is not None:   # a restart can stop before starting it
            self.pump.join(timeout=2)
        try:
            proc.stdin.close()  # buffered data may flush again after the engine has exited
        except OSError:
            pass
        if self.pump is None or not self.pump.is_alive():  # An inherited stdout handle can keep its reader blocked.
            proc.stdout.close()
        if self.log not in (None, subprocess.DEVNULL):
            self.log.close()
        self.proc = None
        self.progress, self.last = None, {}
        self.progress_ms, self.reused = 0, 0


IMAGE_URL_MAX = 32 << 20        # Maximum image URL response body read into memory.
OMITTED_HISTORY_IMAGE = "[過去の画像は読み取れなかったため省略しました]"
OMITTED_HISTORY_HEADER = "X-TinyStrata-Omitted-History-Images"


class UnreadableImage(ValueError):
    """A missing or undecodable picture. Policy, resource and encoder failures must still fail the request."""


def network_path(path: str) -> bool:
    r"""A path to another computer: \\host\share or //host/share (either slash), \\?\UNC\host\..., \\.\UNC\host\...
    or the NT form \??\UNC\host\...  Windows connects to that host at the first look at the path (os.path.isfile is
    enough) and signs in with the user's NTLM credentials.  \\?\ and \??\ name local files too; no client needs them."""
    p = path.replace("/", "\\")
    return p.startswith("\\\\") or p.startswith("\\??\\")


def vision_start_error(line: str, log=None, *, exit_code: int | None = None,
                       log_start: int = 0, reason: str | None = None, strays=(), intel=False, stderr_tail=None) -> str:
    """The message when the image encoder answered something other than READY.  #1445: a card in the Exclusive_Process
    compute mode (or one another process holds) refuses the encoder's CUDA context with "busy or unavailable"; that
    cause is named instead of leaving the user the first line of a traceback.  `log` is the encoder's stderr file, whose
    tail is searched too (the CUDA error is printed there)."""
    text = line.strip()
    tail = ""
    try:
        name = getattr(log, "name", None)
        if name:
            with open(name, "rb") as f:
                f.seek(0, 2)
                f.seek(max(log_start, f.tell() - 16384))
                tail = f.read().decode("utf-8", "replace")
    except (OSError, ValueError):
        pass
    if not intel and "busy or unavailable" in (text + tail + "\n".join(strays)).lower():
        message = ("the vision encoder did not start: the GPU refused a second CUDA context (\"CUDA-capable device(s) "
                "is/are busy or unavailable\"). This is usually the compute mode Exclusive_Process: only one process "
                "may use the card, and the engine already holds it. Check with: nvidia-smi --query-gpu=compute_mode "
                "--format=csv; set it back with: sudo nvidia-smi -c DEFAULT (or run the encoder on another card). "
                "First line from the encoder: " + (text or "(none)"))
    else:
        message = reason or "the vision encoder did not start: " + (text or "stdout closed before READY")
    if exit_code is not None:
        detail = engine_exit_words(exit_code)
        if os.name == "nt":
            code = exit_code & 0xFFFFFFFF
            detail = f"exit code {exit_code} (0x{code:08X})"
            if code == 0xC000013A:
                detail += ": interrupted; the console window may have been closed"
            elif code in _WIN_CRASH:
                detail += ": " + _WIN_CRASH[code]
        message += f" [{detail}]"
    last_lines = [x.rstrip() for x in tail.splitlines() if x.strip()][-8:]
    # Keep diagnostics brief without losing an allocation failure above the displayed tail.
    if intel:
        from serve.intel_memory_errors import intel_memory_shortage
        if intel_memory_shortage(stderr_tail() if stderr_tail else tail):
            message += "\n[Intel out of memory]"
    elif gpu_memory_shortage(tail) and not gpu_memory_shortage("\n".join(last_lines)):
        message += " [GPU out of memory]"
    if last_lines:
        message += "\nthe vision encoder log's last lines from this start:\n" + "\n".join("  " + x for x in last_lines)
    if strays:
        message += "\nthe image encoder also printed: " + " | ".join(x[:200] for x in list(strays)[-3:])
    return message


class Vision:
    """The resident image encoder: `strata-vision` (llama.cpp mtmd + the mmproj file) reads `ENC <image> <out>`
    lines and writes each image's embeddings; results are cached by the image's hash, so a conversation that
    sends the same picture again (every turn, with most clients) encodes it once."""

    CACHE_LIMIT = 64

    @staticmethod
    def work_dir() -> Path:
        """#480: the directory for the encoder's files.  The engine reads the embeddings file named in a `GENI` line
        and the encoder the output named in an `ENC <image> <out>` line, both split at spaces, so a space in the path
        (a %TEMP% under a user name with a space) broke every image.  The system temp directory is used while its path
        has no space, then the working directory, then the system drive's root; the plain temp directory is the last
        resort (the encoder's own files are then named relative to it, see `_start`)."""
        for parent in (None, Path.cwd(), Path(os.environ.get("SystemDrive", "C:") + os.sep)):
            try:
                d = Path(tempfile.mkdtemp(prefix="strata-vision-", dir=parent))
            except OSError:
                continue                                       # not writable, or no such drive
            if " " not in str(d):
                return d
            try:
                d.rmdir()                                      # just created, so still empty
            except OSError:
                pass
        return Path(tempfile.mkdtemp(prefix="strata-vision-"))

    def __init__(self, cfg: dict, log=None, env: dict | None = None, lazy: bool = False,
                 *, model_cfg: dict | None = None, hip_adapter: vision_memory.HipAdapter | None = None):
        absolute = lambda p: os.path.abspath(p) if os.path.dirname(str(p)) else p   # the encoder runs in its own dir (#480)  # noqa: E731
        args = [absolute(cfg["exe"]), "--mmproj", absolute(cfg["mmproj"]), "--model", absolute(cfg["model"])]
        self.gpu = bool(cfg.get("gpu"))
        self.model_cfg = model_cfg
        self.hip_adapter = hip_adapter
        self.preflight_pause = None
        self.backend = cfg.get("backend")
        self.input_protocol = cfg.get("input_protocol", "enc")
        self.count_dimensions_enabled = self.backend == "sycl" and cfg.get("count_dimensions") is True
        self._count_pending = None
        self._dimension_counts = {}
        if self.gpu:
            args.append("--gpu")
        if cfg.get("device_luid"):
            args += ["--device-luid", str(cfg["device_luid"])]
        if cfg.get("threads"):
            args += ["--threads", str(cfg["threads"])]
        if cfg.get("max_tokens"):
            args += ["--max-tokens", str(cfg["max_tokens"])]
        self.max_tokens = int(cfg.get("max_tokens") or 0)
        if cfg.get("min_tokens"):                       # #767: mtmd's image_min_tokens (a hand-edited key)
            args += ["--min-tokens", str(cfg["min_tokens"])]
        self.min_tokens = int(cfg.get("min_tokens") or 0)
        self.dir = self.work_dir()
        self.spawn = (args, log, env)                   # to start it again after an unload
        self.proc = None
        self.stopped = True
        self.startup_error = ""
        self.lock = threading.RLock()
        self.cache: dict[str, tuple[Path, int]] = {}
        self._cache_pins: dict[Path, int] = {}
        if not lazy:
            try:
                self.restart()
            except (RuntimeError, OSError):
                # Keep this configured encoder for an explicit load retry. Text
                # inference remains available; images are refused with a reason.
                print(f"[tinystrata] {self.startup_error}; continuing with text only", flush=True)

    def _start(self):
        args, log, env = self.spawn
        log_start = 0
        try:
            name = getattr(log, "name", None)
            if name:
                log.flush()
                log_start = os.path.getsize(name)
                # A paused encoder can retain this handle across a complete
                # text-only session. Windows children inherit its old offset,
                # not Python's append semantics, so preserve that session's log.
                if os.name == "nt" and log.seekable():
                    log.seek(0, os.SEEK_END)
        except (OSError, ValueError):
            pass
        # cwd is the encoder's directory: the ENC lines name the files relative to it (#480: no space in the line)
        intel = getattr(self, "backend", None) == "sycl" and self.gpu
        stderr = log or (subprocess.PIPE if intel else subprocess.DEVNULL)
        self.proc = popen("画像エンコーダー", args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=stderr, text=True, encoding="utf-8", errors="replace", bufsize=1, env=env,
                          cwd=self.dir)
        stderr_tail = _intel_start_tail(self.proc) if intel and not log else None
        strays = []
        try:
            line = self._await_ready(VISION_READY_S, strays)
        except RuntimeError as e:                       # silent for VISION_READY_S: it was ended, and it is not left half-started
            proc = self.proc
            try:
                proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
            self.stopped = True
            if proc.poll() is not None:
                self.proc = None
            # _await_ready killed the timed-out process; that cleanup status is
            # not an encoder failure code. Keep the timeout and its log tail.
            raise RuntimeError(vision_start_error("", log, log_start=log_start, reason=str(e), strays=strays,
                                                 intel=intel, stderr_tail=stderr_tail)) from None
        if self._startup_kind(line) != "READY":
            proc = self.proc
            self.stopped = True
            # EOF may reach the reader just before Windows publishes the exit
            # status. Capture the encoder's status before cleanup can replace it
            # with the code from our own kill().
            code = proc.poll()
            if code is None:
                try:
                    code = proc.wait(timeout=0.25)
                except (OSError, subprocess.TimeoutExpired):
                    code = proc.poll()
            try:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
            if proc.poll() is not None:
                self.proc = None
            raise RuntimeError(vision_start_error(line, log, exit_code=code, log_start=log_start, strays=strays,
                                                 intel=intel, stderr_tail=stderr_tail))
        self.stopped = False
        self._count_pending = None
        self._dimension_counts.clear()

    READY_GRACE_S = 2.0
    STRAY_KEEP = 20

    @staticmethod
    def _startup_kind(line: str) -> str:
        match = re.match(r"^(READY|ERR)(?=\s|$)", line)
        return match[1] if match else ""

    def _await_ready(self, timeout: float, strays: list) -> str:
        """One reader/queue and one total deadline; stdout banners do not reset it.

        Stop reading at READY/ERR so no later encode reply is consumed. A dead
        parent whose child holds stdout open gets a bounded exit grace.
        """
        proc, got, stopped = self.proc, queue.Queue(maxsize=64), threading.Event()

        def read():
            while not stopped.is_set():
                try:
                    line = proc.stdout.readline()
                except (OSError, ValueError):
                    line = ""
                while not stopped.is_set():
                    try:
                        got.put(line, timeout=0.1)
                        break
                    except queue.Full:
                        pass
                if not line or self._startup_kind(line):
                    return

        threading.Thread(target=read, daemon=True).start()
        deadline, ended_at, said = time.monotonic() + timeout, None, 0
        try:
            while True:
                now = time.monotonic()
                if now >= deadline:
                    try:
                        proc.kill()
                    except OSError:
                        pass
                    raise RuntimeError(f"the vision encoder did not start: READY was not received within {timeout:g} s")
                if proc.poll() is not None:
                    ended_at = now if ended_at is None else ended_at
                    if now - ended_at >= self.READY_GRACE_S:
                        return ""
                try:
                    line = got.get(timeout=min(0.1, deadline - now))
                except queue.Empty:
                    continue
                if not line or self._startup_kind(line):
                    return line
                stray = line.strip()
                if stray:
                    strays.append(stray[:300])
                    del strays[:-self.STRAY_KEEP]
                    said += 1
                    if said <= self.STRAY_KEEP:
                        log = self.spawn[1]
                        print(f"[tinystrata] image encoder stdout before READY: {stray[:200]}", file=log or sys.stderr, flush=True)
        finally:
            stopped.set()
            # An inherited writer can outlive the encoder. Closing a buffered
            # stdout from this thread can deadlock its read lock; the captured
            # old reader remains isolated until EOF, never reading a new proc.

    def _readline(self, timeout: float, what: str) -> str:
        """One line from the encoder, waiting at most `timeout` s (#1317).  On a timeout the encoder is killed, so the
        next request starts a fresh one, and the read raises RuntimeError instead of holding the request turn."""
        proc = self.proc
        got: queue.Queue = queue.Queue()

        def read():
            try:
                got.put(proc.stdout.readline())
            except (OSError, ValueError):               # killed under the read
                got.put("")

        threading.Thread(target=read, daemon=True).start()
        try:
            return got.get(timeout=timeout)
        except queue.Empty:
            try:
                proc.kill()
            except OSError:
                pass
            raise RuntimeError(f"{what}: it said nothing for {timeout:.0f} s") from None

    def alive(self) -> bool:
        return self.proc is not None and not self.stopped and self.proc.poll() is None

    @staticmethod
    def inline_dimensions(source: str | bytes, *, check_size=True) -> tuple[int, int] | None:
        """Read inline image headers only; never fetch, open a path or decode pixels."""
        try:
            if isinstance(source, bytes):
                data = source
            elif (isinstance(source, str) and source.startswith("data:image/") and
                  ";base64," in source and len(source) <= IMAGE_URL_MAX * 2):
                data = base64.b64decode(source.split(";base64,", 1)[1], validate=True)
            else:
                return None
            if not data or len(data) > IMAGE_URL_MAX:
                return None
            # The formats which normalize() passes straight to stb_image have
            # unambiguous header dimensions. Keep API-only installations free
            # of a Pillow dependency and never invoke a pixel decoder here.
            if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 33 and data[8:16] == b"\0\0\0\rIHDR":
                width, height = struct.unpack_from(">II", data, 16)
            elif data[:6] in (b"GIF87a", b"GIF89a") and len(data) >= 13:
                width, height = struct.unpack_from("<HH", data, 6)
            elif data[:2] == b"BM" and len(data) >= 26:
                header = struct.unpack_from("<I", data, 14)[0]
                if header == 12:
                    width, height = struct.unpack_from("<HH", data, 18)
                elif header in (40, 56, 108, 124) and len(data) >= 14 + header:
                    width, height = struct.unpack_from("<ii", data, 18)
                    height = abs(height)  # top-down DIBs use a negative height
                else:
                    return None
            elif data[:2] == b"\xff\xd8":
                offset = 2
                while offset < len(data):
                    if data[offset] != 255:
                        return None
                    while offset < len(data) and data[offset] == 255:
                        offset += 1
                    if offset >= len(data):
                        return None
                    marker, offset = data[offset], offset + 1
                    if marker in (0, 0xD8, 0xD9, 0xDA) or 0xD0 <= marker <= 0xD7:
                        return None
                    if offset + 2 > len(data):
                        return None
                    size = struct.unpack_from(">H", data, offset)[0]
                    if size < 2 or offset + size > len(data):
                        return None
                    if marker in (0xC0, 0xC1, 0xC2):
                        if size < 8:
                            return None
                        height, width = struct.unpack_from(">HH", data, offset + 3)
                        break
                    offset += size
                else:
                    return None
            else:
                return None
            if (type(width) is not int or type(height) is not int or min(width, height) <= 0 or
                    (check_size and max(width, height) > 65536)):
                return None
            return width, height
        except Exception:  # an unreadable or unsupported header retains the cap
            return None

    def _finish_dimension_count(self, timeout=0):
        """Consume a COUNT reply before another command can use the same pipe."""
        pending = self._count_pending
        if pending is None:
            return None
        proc, reply = pending
        if proc is not self.proc:
            self._count_pending = None
            return None
        try:
            line = reply.get(timeout=timeout)
        except queue.Empty:
            return None
        self._count_pending = None
        return line

    def count_tokens(self, source: str | bytes) -> int | None:
        """Ask the already-ready Intel producer for exact shape metadata only.

        Busy, older, unloaded and unsupported encoders keep the previous upper
        bound. A late reply stays isolated until consumed; counting never starts
        or kills an encoder, writes an image file or enters an encode graph.
        """
        if not self.count_dimensions_enabled or not self.alive():
            return None
        dimensions = self.inline_dimensions(source)
        if dimensions is None or not self.lock.acquire(blocking=False):
            return None
        try:
            self._finish_dimension_count()
            if self._count_pending is not None or not self.alive():
                return None
            key = (*dimensions, self.max_tokens, self.min_tokens)
            if key in self._dimension_counts:
                return self._dimension_counts[key]
            proc, reply = self.proc, queue.Queue(maxsize=1)
            proc.stdin.write(f"COUNT\t{dimensions[0]}\t{dimensions[1]}\n")
            proc.stdin.flush()
            def read():
                try:
                    reply.put(proc.stdout.readline())
                except (OSError, ValueError):
                    reply.put("")
            self._count_pending = (proc, reply)
            threading.Thread(target=read, daemon=True).start()
            line = self._finish_dimension_count(timeout=2)
            match = re.fullmatch(r"TOKENS ([1-9][0-9]*) ([1-9][0-9]*) ([1-9][0-9]*)\s*", line or "")
            if match:
                count, nx, ny = map(int, match.groups())
                if nx * ny == count and count <= (self.max_tokens or 4096):
                    self._dimension_counts[key] = count
                    if len(self._dimension_counts) > 64:
                        del self._dimension_counts[next(iter(self._dimension_counts))]
                    return count
            return None
        except (OSError, ValueError):
            return None
        finally:
            self.lock.release()

    def unload(self):
        """Stop the encoder process (its VRAM or RAM goes back); the encoded images stay cached on disk."""
        self.close()

    def restart(self):
        """Start the encoder again after an unload (or if it died); the cache of encoded images is kept."""
        self.preflight_pause = None
        try:
            self.close()
            if not self.dir.is_dir():
                self.cache.clear()
                self.dir = self.work_dir()
            if self.gpu and self.model_cfg:
                self.preflight_pause = vision_memory.preflight(self.model_cfg, self.hip_adapter, self.spawn[2])
            if self.preflight_pause is None:
                self._start()
        except (RuntimeError, OSError) as error:
            self.startup_error = str(error)
            raise
        self.startup_error = ""

    @staticmethod
    def load(source: str) -> bytes:
        if source.startswith("data:"):
            try:
                return base64.b64decode(source.split(",", 1)[1])
            except (IndexError, ValueError) as e:                # no comma, or not base64
                raise UnreadableImage(f"the image's data: URL could not be read ({e})") from None
        if source.startswith(("http://", "https://")):
            return Vision.download(source)
        path = source[7:] if source.startswith("file://") else source
        # refused before anything looks at the path: file://host/share/x.png is \\host\share\x.png ("file://C:/x.png",
        # a drive, is a client's spelling of file:///C:/x.png)
        host = re.split(r"[/\\]", path, maxsplit=1)[0] if source.startswith("file://") else ""
        if network_path(path) or host and not re.fullmatch(r"[A-Za-z]:|localhost", host, re.IGNORECASE):
            raise ValueError("an image file must be on this computer: network paths (\\\\host\\share, //host/share, "
                             "file://host/...) are not read")
        if path and not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]+://", path):
            try:
                file = Path(path)
                if stat.S_ISREG(file.stat().st_mode):
                    return file.read_bytes()
            except FileNotFoundError:
                raise UnreadableImage("the image file is missing") from None
            except OSError as e:
                raise ValueError(f"the image could not be read from {path} ({e})") from None
        raise ValueError("an image must be a data: URL, an http(s) URL or a local file path")

    @staticmethod
    def download(url: str) -> bytes:
        """An image URL's bytes, at most IMAGE_URL_MAX of them: the whole response was read, so a huge or endless one
        filled the memory.  One that cannot be read is a ValueError (a 400 that says so), not a dropped connection."""
        too_big = f"the image URL's file is over {IMAGE_URL_MAX >> 20} MiB"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout=60) as r:
                size = r.headers.get("Content-Length") or ""
                if size.isdigit() and int(size) > IMAGE_URL_MAX:
                    raise ValueError(too_big)
                data = r.read(IMAGE_URL_MAX + 1)
        except (OSError, HTTPException) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code in (404, 410):
                raise UnreadableImage(f"the image URL could not be read: {e}") from None
            raise ValueError(f"the image URL could not be read: {e}") from None
        if len(data) > IMAGE_URL_MAX:
            raise ValueError(too_big)
        return data

    @staticmethod
    def _exif_rotated(data: bytes) -> bool:
        """A JPEG whose EXIF Orientation says it is stored turned (phones do this for portrait photos): the decoder
        (stb_image) ignores the tag.  False without Pillow, or when the tag is missing, 1 or unreadable (#1229)."""
        try:
            import io
            from PIL import Image
            with Image.open(io.BytesIO(data)) as im:
                return im.getexif().get(0x0112, 1) not in (None, 0, 1)
        except Exception:  # noqa: BLE001 - any failure leaves the image as it was sent
            return False

    @staticmethod
    def normalize(data: bytes) -> bytes:
        """The formats strata-vision's decoder (stb_image) reads pass through; anything else is converted to PNG.
        A JPEG with an EXIF Orientation other than 1 is turned upright first (needs Pillow)."""
        if not data:
            raise UnreadableImage("the image is empty")
        jpeg = data[:3] == b"\xff\xd8\xff"
        if (jpeg and not Vision._exif_rotated(data)) or data[:8] == b"\x89PNG\r\n\x1a\n" or data[:2] == b"BM" or \
                data[:6] in (b"GIF87a", b"GIF89a"):
            return data
        try:
            import io
            from PIL import Image
        except ImportError:
            raise UnreadableImage("this image format needs Pillow (python -m pip install pillow); JPEG, PNG, BMP and "
                                  "GIF work without it") from None
        try:
            im = Image.open(io.BytesIO(data))
            im.load()
            from PIL import ImageOps
            im = ImageOps.exif_transpose(im)             # the camera's orientation tag, applied (#1229)
        except (OSError, SyntaxError) as e:
            raise UnreadableImage(f"the image could not be read ({e})") from None
        except Exception as e:
            raise ValueError(f"the image could not be read ({e})") from None
        if im.mode in ("RGBA", "LA", "P") and "transparency" in im.info or im.mode in ("RGBA", "LA"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))   # transparent areas become white, not black
            bg.paste(im, mask=im.split()[-1])
            im = bg
        elif im.mode != "RGB":
            im = im.convert("RGB")
        out = io.BytesIO()
        im.save(out, format="PNG")
        return out.getvalue()

    def encode_all(self, sources: list, cancel=None) -> list[tuple[Path, int]]:
        """encode() for every image of one request: the files of this request's earlier images are never evicted to
        make room for a later one (#1072: with more than 64 unique images the first was deleted before the request
        had read it).  `cancel` (#1999): a request whose client left does not encode its next pictures."""
        out: list[tuple[Path, int]] = []
        for src in sources:
            if cancel is not None and cancel.is_set():
                raise ClientGone()
            out.append(self.encode(src, keep=[p for p, _ in out]))
        return out

    @contextlib.contextmanager
    def retain_encoded(self, sources: list, cancel=None):
        """Keep this request's images until it finishes copying their embeddings."""
        with self.lock:
            try:
                encoded = self.encode_all(sources, cancel)
            except BaseException:
                self._trim_cache()
                raise
            paths = {path for path, _ in encoded}
            for path in paths:
                self._cache_pins[path] = self._cache_pins.get(path, 0) + 1
        try:
            yield encoded
        finally:
            with self.lock:
                for path in paths:
                    self._cache_pins[path] -= 1
                    if not self._cache_pins[path]:
                        del self._cache_pins[path]
                self._trim_cache()

    def _trim_cache(self, keep=()):
        """Evict oldest unpinned images while the caller holds self.lock."""
        if len(self.cache) <= self.CACHE_LIMIT:
            return
        held = {Path(path) for path in keep}
        for key, (path, _) in list(self.cache.items()):
            if len(self.cache) <= self.CACHE_LIMIT:
                break
            if path not in held and path not in self._cache_pins:
                del self.cache[key]
                self._unlink_scratch(path)

    def encode(self, source: str | bytes, keep=()) -> tuple[Path, int]:
        """-> (embeddings file, number of image tokens).  `source`: what load() reads, or the image's bytes.
        `keep`: files the caller still needs (never evicted by this call)."""
        data = self.normalize(source if isinstance(source, bytes) else self.load(source))
        key = hashlib.sha256(data).hexdigest()[:32]
        with self.lock:
            self._finish_dimension_count(timeout=2)
            if self._count_pending is not None:
                raise ValueError("the image encoder is still completing a token count; retry shortly")
            cached = self.cache.pop(key, None)
            if cached is not None and cached[0].is_file():
                self.cache[key] = cached                             # most recently used last
                return cached
            tag = uuid.uuid4().hex
            img, part = self.dir / f"{key}-{tag}.img", self.dir / f"{key}-{tag}.part"
            out = self.dir / f"{key}.sve"
            try:
                img.write_bytes(data)
                command = (f"ENC\t{img.name}\t{part.name}\n" if self.input_protocol == "enc-tabs" else
                           f"ENC {img.name} {part.name}\n")
                self.proc.stdin.write(command)      # relative to the encoder's cwd (#480)
                self.proc.stdin.flush()
                try:
                    line = self._readline(VISION_ENCODE_S, "the image could not be read").strip()
                except RuntimeError as e:                 # silent for VISION_ENCODE_S: the encoder was ended (#1317)
                    self.stopped = True                   # alive() is False, so the next request starts it again
                    raise ValueError(str(e)) from None
                if line.startswith("ERR cannot read the image "):
                    raise UnreadableImage("the image could not be read")
                if not line.startswith("OK"):
                    raise ValueError("the image could not be read: " + (line[4:] if line.startswith("ERR") else
                                                                         "the vision encoder stopped"))
                rows = int(line.split()[1])
                os.replace(part, out)                       # only a complete encode becomes a cache entry
            finally:
                # A Windows encoder can still hold its input when OK arrives.
                # Cleanup must not replace its result or the original failure.
                self._unlink_scratch(img)
                self._unlink_scratch(part)
            self.cache[key] = (out, rows)
            self._trim_cache((*keep, out))
            return self.cache[key]

    @staticmethod
    def _unlink_scratch(path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass

    def close(self):
        self.stopped = True
        if self.proc is not None:
            stop_native_process(self.proc, "The image encoder", 10, 10)
            self.proc = None
            self._count_pending = None

    def shutdown(self):
        """#914: close() for good: the server ends, so the encoder's directory (one ~10 MB .sve per image, on a tmpfs
        /tmp that is RAM) goes with it instead of piling up with every start.  unload() keeps it for the restart."""
        self.close()
        shutil.rmtree(self.dir, ignore_errors=True)


def gpu_list(cfg: dict) -> list[int]:
    """Keep the list interface used by telemetry and live switching, with at most one GPU."""
    if cfg.get("backend") == "sycl":
        from serve.intel_backend import engine_args as intel_engine_args
        args = intel_engine_args(cfg, allow_uninstalled=True)
        return [int(args[args.index("--device") + 1])]
    index = single_gpu_index(cfg.get("gpu"))
    return [] if index is None else [index]


def qwen4_tail_effort(prompt: str, generating: bool) -> str:
    """Move only the native Qwen4 effort line. Keep the tools and the user's own system turns intact."""
    start = "<|im_start|>system\n"
    match = re.match(r"<\|im_start\|>system\n(Reasoning effort is set to (low|high|xhigh|off)\.)(\n\n|<\|im_end\|>\n)",
                     prompt)
    if not match:
        return prompt
    line, level, separator = match.groups()
    suffix = "<|im_start|>assistant\n<think>" + ("</think>" if level == "off" else "")
    if generating and not prompt.endswith(suffix):
        return prompt
    body = (start if separator == "\n\n" else "") + prompt[match.end():]
    if not generating or level == "off":
        return body
    return body[:-len(suffix)] + EFFORT_TURN.format(line) + suffix


def effort_end_args(cfg: dict, exe: str, tok) -> list[str] | None:
    """#458 (opt-in): the engine arguments for "effort_position": "end" - the id of "system" as --tail-role-token, so
    the engine checkpoints in front of the trailing effort turn - or None when the config leaves it at the top (the
    default) or the engine is too old for it (said once; the prompt stays the default one).  ValueError for a value
    other than "start" / "end"."""
    pos = cfg.get("effort_position", "start")
    if pos not in ("start", "end"):
        raise ValueError(f'"effort_position" must be "start" (the default) or "end", not {pos!r}')
    if pos == "start":
        return None
    try:
        with open(exe, "rb") as f:
            known = b"--tail-role-token" in f.read()
    except OSError:
        known = False
    role = tok.encode("system", parse_special=True)
    if not known or len(role) != 1:
        print_diagnostic('[strata] このエンジンとトークナイザーの組み合わせでは effort_position の "end" を使用できません。'
                         '思考レベルはプロンプトの先頭で指定します。')
        return None
    print_diagnostic("[strata] effort_position end が有効です。思考レベルの変更を回答の直前に挿入し、"
                     "会話のキャッシュを再利用します。")
    return ["--tail-role-token", str(role[0])]


def engine_silence_s(cfg: dict) -> float:
    """#481: the config's "engine_silence_s" - seconds an engine may print nothing during a request before the server
    ends it (default ENGINE_SILENCE_S; 0 = wait forever).  ValueError for anything but a number >= 0."""
    v = cfg.get("engine_silence_s")
    if v is None:
        return ENGINE_SILENCE_S
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
        raise ValueError(f'"engine_silence_s" must be a number of seconds >= 0 (0 = no limit), not {v!r}')
    return float(v)


def engine_args(cfg: dict) -> list[str]:
    """Translate the selected model's settings for its single native engine."""
    if cfg.get("backend") == "sycl":
        from serve.intel_backend import canonical_model, engine_args as intel_engine_args
        from serve.intel_models import TARGET_ONLY_MODELS, CLOVER_MODEL
        from serve import intel_chunks
        args = intel_engine_args(cfg)
        model = canonical_model(cfg)
        if (model in TARGET_ONLY_MODELS and intel_chunks.requested(cfg) == "auto"
                and (model != CLOVER_MODEL or cfg.get("vision_mode") == "gpu")):
            # The last shared release predates the wider Gemma and LFM
            # workspaces. Keep old installations usable until their update.
            from serve.model_setup import resolve_executable
            from serve.intel_capabilities import probe_capabilities
            executable = resolve_executable(cfg)
            if executable and executable.is_file() and not intel_chunks.supported(probe_capabilities(cfg)):
                args[args.index("--chunk") + 1] = "512"
        return args
    if "placement_reserve_mib" in cfg:
        # The slider owns this override. Keep the saved CLI reserve so a reset
        # can restore it without changing the rest of the model profile.
        reserve = config.require_expert_placement_reserve(cfg["placement_reserve_mib"])
        cfg, _ = config.apply(cfg, {"vram_reserve_mib": reserve})
    if cfg.get("arch") == "inkling2_loop":
        return inkling_engine_args(cfg)
    if cfg.get("arch") == qwen4.ARCH:
        return qwen4.engine_args(cfg)
    args = list(cfg["args"])
    if cfg.get("arch") == "lfm2moe" and "--mtp" in args:
        index = args.index("--mtp")
        if index + 1 < len(args) and args[index + 1] == "0":
            del args[index:index + 2]
    # #1322: a config with a "vision" section but without --vision in its args (written by an older setup run, or edited by
    # hand) advertised images and then refused every picture ("this engine was started without --vision").  The section
    # says images are wanted: start the engine with them, and keep the encoder's VRAM free as setup does for a GPU encoder
    # (only when the config has no reserve of its own).
    if isinstance(cfg.get("vision"), dict) and "--vision" not in args:
        args.append("--vision")
        note = "--vision"
        if cfg["vision"].get("gpu") and "--vram-reserve-mib" not in args:
            args += ["--vram-reserve-mib", "700"]
            note += " --vram-reserve-mib 700"
        print_diagnostic(f"[strata] モデルの画像設定に合わせて起動引数に {note} を追加しました。")
    return args


def inkling_engine_args(cfg: dict) -> list[str]:
    """Translate common model controls to the Inkling engine's native flags."""
    source = cfg["args"]
    model = source[source.index("--model") + 1]
    context = config.value_of(cfg, "max_context")
    kv = config.value_of(cfg, "kv_type") or "auto"
    args = ["--native", model, "--max-context", str("auto" if context is None else context),
            "--parallel", "1", "--kv-gpu-first", "--kv", "k8v8" if kv == "int8" else kv]
    for flag, native in (("--chunk", "--chunk"), ("--cpu-threads", "--threads"),
                         ("--expert-vram", "--vram-experts-gb"), ("--vram-reserve-mib", "--vram-reserve-mib")):
        if flag in source:
            value = source[source.index(flag) + 1]
            if value != "auto":
                args += [native, value]
    if "--draft-model" in source:
        args += ["--draft", "dspark", "--dspark", source[source.index("--draft-model") + 1]]
    else:
        args += ["--draft", "off"]
    if cfg.get("inkling_vision"):
        args += ["--vision", cfg["inkling_vision"]]
    return args


def hip_visible(cfg: dict) -> list[int]:
    """Windows may enumerate the discrete GPU differently in HIP and in the display adapter list."""
    selected = gpu_list(cfg)
    ordinal = single_gpu_index(cfg.get("hip_ordinal"), "hip_ordinal")
    return selected if ordinal is None else [ordinal]


def child_env(cfg: dict) -> dict:
    """The engine's environment: the CUDA libraries setup installed (pip's nvidia packages, or the toolkit that
    compiled it) first on the library search path."""
    if cfg.get("backend") == "sycl":
        from serve.intel_backend import runtime_environment, validate_config
        validate_config(cfg, allow_uninstalled=True)
        return quiet_child_env(runtime_environment(cfg, os.environ))
    env = dict(os.environ)
    if cfg.get("arch") in ("qwen35moe", "clover_moe") and cfg.get("log"):
        # Rankings belong to managed runtime state, independently of current
        # VRAM capacity. Native identity separates model artifacts and layouts.
        env.setdefault("TINYSTRATA_Q36_EXPERT_PROFILE_DIR",
                       str(Path(cfg["log"]).expanduser().resolve().parent / "expert-profiles"))
        env.setdefault("TINYSTRATA_Q36_EXPERT_TOPIC", "1")
    if cfg.get("backend") == "hip":
        if devices := hip_visible(cfg):
            env["HIP_VISIBLE_DEVICES"] = str(devices[0])
    elif devices := gpu_list(cfg):
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"      # use nvidia-smi device numbering
        env["CUDA_VISIBLE_DEVICES"] = str(devices[0])
    for k, v in (cfg.get("env") or {}).items():      # engine settings the config carries (AMD: the GEMM tuning table)
        env[str(k)] = str(v)
    if cfg.get("arch") == qwen4.ARCH:
        env["STRATA_KV_GROW"] = "0" if {"--kv-whole", "--no-kv-grow"}.intersection(cfg["args"]) else "1"
        env["TINYSTRATA_Q4_KV_FREE_FIRST"] = "1"
        if cfg.get("backend") == "hip" and cfg.get("model_source") == "managed":
            env.setdefault("STRATA_PF_FUSED_IQD", "1")
            if os.name == "nt" and config.value_of(cfg, "kv_type") in (None, "auto", "int8"):
                # The Qwen4 HIP route admits both RDNA 4 devices. Native code
                # still checks WMMA eligibility for each prompt attention call.
                env.setdefault("STRATA_HIP_WMMA", "1")
                # This single opt-in lets the native engine group stream events
                # at both ends. Builds without the implementation ignore it.
                env.setdefault("STRATA_PF_BATCH_RELEASE", "1")
        depth = qwen4.mtp_depth(cfg)
        if qwen4.managed_mtp(cfg):
            env.setdefault("TINYSTRATA_QWEN4_MTP_SAMPLE", "1")
            env.setdefault("STRATA_SPEC_COUPLED", "1")
            env.setdefault("STRATA_SPEC_PROB", "0")
            if cfg.get("backend", "cuda") in qwen4.BACKENDS:
                env.setdefault("TINYSTRATA_QWEN4_LONG_MTP", "1")
        if cfg.get("backend", "cuda") == "cuda" and depth == 1:
            # Qwen4 depth one verifies two rows. Use the exact CUDA router
            # and group the routing work across those rows.
            env.setdefault("STRATA_Q4_ROUTER_FAST", "1")
            env.setdefault("STRATA_ROUTE_WIN", "1")
        elif cfg.get("backend") == "hip" and depth in (1, 2):
            # The native HIP router can process the short MTP windows together.
            env.setdefault("STRATA_ROUTE_WIN", "1")
            if depth == 1:
                # Skip host submission where both verified rows hit GPU experts.
                env.setdefault("STRATA_VERIFY_DEVICE_HITS", "1")
        if os.name == "nt":
            env.setdefault("STRATA_VRAM_FREE", "device")
    dirs = [d for d in cfg.get("lib_dirs") or [] if Path(d).is_dir()]
    if dirs:
        var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        env[var] = os.pathsep.join(dirs + ([env[var]] if env.get(var) else []))
    if cfg.get("backend") == "hip":
        from serve.hip_runtime import runtime_environment
        env = runtime_environment(cfg, env)
        hip_env_guard(env, cfg)
    return quiet_child_env(env)


# Some native readers test for presence while others compare the same switch
# to "1". Only normalize opt-ins that default to off. For ordinary tuning
# (including KV growth and WMMA), an explicit zero must reach the engine.
_PRESENCE_OPT_INS = frozenset({
    "STRATA_PARK_ASYNC", "STRATA_CKPT_ASYNC", "STRATA_Q8_SM60",
    "STRATA_PREFILL_TIMING", "STRATA_DRAFT_TIMING", "STRATA_DF2_TIMING",
    "STRATA_INK_PROF",
})


def quiet_child_env(env: dict) -> dict:
    """Do not spawn ggml's debugger on a product child; explicit developer settings win."""
    env = config.without_api_keys(env)
    for key in tuple(env):
        if (key.upper() if os.name == "nt" else key) in _PRESENCE_OPT_INS and env[key] == "0":
            del env[key]
    backtrace = any(str(source.get("STRATA_BACKTRACE", "")).strip().lower() not in ("", "0", "no", "off", "false")
                    for source in (env, os.environ))
    if not backtrace:
        env.setdefault("GGML_NO_BACKTRACE", "1")
    return env


def _dir_writable(p: str) -> bool:
    try:
        with tempfile.TemporaryFile(dir=p):
            return True
    except OSError:
        return False


def hip_env_guard(env: dict, cfg: dict) -> list[str]:
    """#654: two things in an AMD user's environment that crash the HIP runtime before it prints a line.  (1) HIP_PATH,
    HIP_DEVICE_LIB_PATH or LLVM_PATH naming a folder that is gone (a ROCm build that was deleted): the bundled runtime
    follows them.  They are dropped, and only when the folder does not exist.  (2) A TEMP / TMP / TMPDIR the engine cannot
    create a file in: the runtime's comgr JIT builds its blit kernels through temporary files and the first call
    crashes in amdhip64 (0xC0000005).  A writable folder next to the engine's log takes its place.  Returns what it
    changed (said once, on stderr); a healthy environment is left exactly as it was."""
    said: list[str] = []
    for k in ("HIP_PATH", "HIP_DEVICE_LIB_PATH", "LLVM_PATH"):
        v = env.get(k)
        if v and not Path(v).exists():
            del env[k]
            said.append(f"{k}={v} does not exist: not passed to the engine")
    bad = [k for k in ("TEMP", "TMP", "TMPDIR") if env.get(k) and not _dir_writable(env[k])]
    if bad:
        base = Path(cfg.get("log") or cfg.get("cwd") or ROOT).resolve()
        for d in (base.parent / "tmp", ROOT / "tmp"):
            try:
                d.mkdir(parents=True, exist_ok=True)
            except OSError:
                continue
            if _dir_writable(str(d)):
                for k in bad:
                    said.append(f"{k}={env[k]} is not writable: using {d}")
                    env[k] = str(d)
                break
        else:
            said.append(f"{', '.join(bad)} not writable (AMD's runtime needs a writable temporary folder)")
    for line in said:
        print(f"strata serve: AMD: {line}", file=sys.stderr, flush=True)
    return said


def vision_config(cfg: dict, env: dict) -> dict:
    """Resolve encoder paths and bind Intel to the language GPU before warmup."""
    vision = {k: (os.path.abspath(os.path.join(cfg.get("cwd") or ".", v))
                  if k in ("exe", "mmproj", "model") and isinstance(v, str) and not os.path.isabs(v) else v)
              for k, v in cfg["vision"].items()}
    # Small tables lose digits on the default Qwen4 patch grid. Use the
    # CUDA encoder's grounding minimum unless the caller chose a budget.
    # Resolve this at launch so existing profiles keep their saved settings.
    if (cfg.get("arch") == qwen4.ARCH and cfg.get("backend") == "cuda"
            and vision.get("gpu") and "max_tokens" not in vision and "vision_tokens" not in cfg):
        vision.setdefault("min_tokens", 1024)
    if cfg.get("backend") == "sycl":
        from serve.intel_vision import prepare_encoder
        vision = prepare_encoder(cfg, vision, env)
    return vision


def vision_env(cfg: dict, env: dict) -> dict:
    """The image encoder's environment: the engine's, unless the config's vision section names its own "cuda_device"
    (numbered like nvidia-smi) - then the encoder runs on that card alone, so a spare GPU can hold it while the engine
    keeps all of its own cards' VRAM (#408, Efs-O).  Without it, nothing changes."""
    env = quiet_child_env(env)
    vision = cfg.get("vision") or {}
    if cfg.get("backend") == "hip" and os.name == "nt" and (vision.get("exe") or cfg.get("vision_exe")):
        from serve.hip_runtime import resolve_hip_runtime, runtime_environment
        vcfg = {**cfg, "exe": vision.get("exe") or cfg["vision_exe"]}
        def selected(executable):
            if executable and not Path(executable).is_absolute():
                executable = Path(cfg.get("cwd") or ".") / executable
            return resolve_hip_runtime(executable, cfg.get("lib_dirs") or ())
        primary = selected(cfg.get("exe"))
        encoder = selected(vcfg["exe"])
        if primary is not None and encoder is not None and vision.get("gpu", True):
            left, right = Path(primary.dll), Path(encoder.dll)
            if left.resolve() != right.resolve():
                import hashlib
                if hashlib.sha256(left.read_bytes()).digest() != hashlib.sha256(right.read_bytes()).digest():
                    raise ValueError("推論エンジンと画像エンコーダーの HIP ランタイムが異なります（different HIP runtimes）。"
                                     "同じ TinyStrata 配布版のエンジンと画像エンコーダーを使用してください。")
            from serve.hip_runtime import runtime_fingerprint
            if runtime_fingerprint(primary) != runtime_fingerprint(encoder):
                raise ValueError("推論エンジンと画像エンコーダーが使う HIP SDK の依存ファイルが異なります"
                                 "（different HIP SDK dependencies）。両方で同じバージョンを使用してください。")
        env = runtime_environment(vcfg, env)
    dev = vision.get("cuda_device")
    if dev is None:
        return env
    env = dict(env)
    if cfg.get("backend") == "hip":
        env["HIP_VISIBLE_DEVICES"] = str(dev)
    else:
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = str(dev)
    return env


class ByteTokenizer:
    """Tiny stand-in tokenizer for tests without the pack: one id per UTF-8 byte, specials as ids >= 256."""
    SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"]

    ALWAYS = ()                                     # specials matched without parse_special (type 4, as <think>)

    @property
    def control_tokens(self):
        return [s for s in self.SPECIALS if s not in self.ALWAYS]

    def encode(self, text, parse_special=False, plain=()):
        out, i = [], 0
        while i < len(text):
            for k, s in enumerate(self.SPECIALS):
                if (parse_special or s in self.ALWAYS) and text.startswith(s, i) and not any(
                        a <= i < b for a, b in plain):
                    out.append(256 + k)
                    i += len(s)
                    break
            else:
                out.extend(text[i].encode("utf-8"))
                i += 1
        return out

    def decode(self, ids, errors="replace"):
        raw = bytearray()
        for t in ids:
            raw += self.SPECIALS[t - 256].encode() if t >= 256 else bytes([t])
        return raw.decode("utf-8", errors=errors)


class UnavailableEngine:
    """An API that can install its model before any native process can be started."""

    max_context = 0
    batch = 0
    info = {}

    def alive(self):
        return False

    def close(self):
        pass

    def restart(self):
        raise GpuBusy("the model is not installed; POST /v1/model/download, then poll GET /v1/model/download")


def model_tokenizer(path: Path):
    """Read the tokenizer exported from the verified GGUF; no remote tokenizer code."""
    from serve import tokenizer as ST
    return ST.Tokenizer.from_dir(path)


def tokenizer_stop_ids(tokenizer) -> set[int]:
    """EOS/control IDs only: an absent marker must not become ordinary BPE stops."""
    result = set()
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, int) and not isinstance(eos, bool) and eos >= 0:
        result.add(eos)
    known = set(getattr(tokenizer, "control_tokens", ())) | set(getattr(tokenizer, "special_tokens", ()))
    for marker in (IM_END, "<|endoftext|>", "<turn|>", "<|tool_response>", "<|content_model_end_sampling|>"):
        if marker in known:
            result.update(tokenizer.encode(marker, parse_special=True))
    return result


# ------------------------------------------------------------------------------------------------ core
class Detokenizer:
    """Incremental decode: each token's bytes go through an incremental UTF-8 decoder, which emits the complete
    characters and holds a multi-byte character split across tokens until it is complete (invalid bytes become
    U+FFFD, as a whole decode with errors="replace" makes them).  Constant time per token - the old re-decode of
    every generated id cost 2 ms per token after 8K tokens and 4 ms after 16K (perf-review F-1).  A tokenizer
    without `token_bytes` (the tests' byte tokenizer) keeps the re-decode."""

    def __init__(self, tok):
        self.tok, self.ids, self.sent = tok, [], 0
        self.inc = codecs.getincrementaldecoder("utf-8")(errors="replace") if hasattr(tok, "token_bytes") else None

    def pending(self) -> bool:
        """A character is split across the tokens so far: its first bytes are held."""
        if self.inc is not None:
            return bool(self.inc.getstate()[0])
        return self.tok.decode(self.ids).endswith("\ufffd")

    def push(self, t: int) -> str:
        if self.inc is not None:
            return self.inc.decode(self.tok.token_bytes(t))
        self.ids.append(t)
        text = self.tok.decode(self.ids)
        if text.endswith("�"):
            return ""
        delta, self.sent = text[self.sent:], len(text)
        return delta


OPENAI_MAX_STOP = 4                                  # OpenAI's limit on `stop`


def stop_strings(req: dict) -> list[str]:
    """The request's stop strings: OpenAI's `stop` (a string or a list of up to 4) or Anthropic's `stop_sequences`
    (a list).  Empty strings are left out.  A bad value is a ValueError, so a 400 before anything is generated."""
    req = req or {}
    if req.get("stop") is not None:
        stop = req["stop"]
        stop = [stop] if isinstance(stop, str) else stop
        if not isinstance(stop, list) or not all(isinstance(x, str) for x in stop):
            raise ValueError("stop must be a string or a list of strings")
        if len(stop) > OPENAI_MAX_STOP:
            raise ValueError(f"stop takes at most {OPENAI_MAX_STOP} strings")
    elif req.get("stop_sequences") is not None:
        stop = req["stop_sequences"]
        if not isinstance(stop, list) or not all(isinstance(x, str) for x in stop):
            raise ValueError("stop_sequences must be a list of strings")
    else:
        return []
    return [x for x in stop if x]


class StopMatcher:
    """Cuts the answer's text at the first stop string.  Text that could still be the start of a stop string is held
    back (only that tail, never more), so a stop string split across tokens or chunks is still found and never sent."""

    def __init__(self, stops: list[str]):
        self.stops, self.held, self.hit = stops, "", None

    def push(self, text: str) -> str:
        """-> the text that is safe to send now; after a match, self.hit is the stop string and nothing more comes."""
        if self.hit is not None:
            return ""
        buf = self.held + text
        first = None
        for s in self.stops:
            i = buf.find(s)
            if i >= 0 and (first is None or i < first[0]):
                first = (i, s)
        if first is not None:
            self.held, self.hit = "", first[1]
            return buf[:first[0]]
        keep = 0                                      # the longest end of buf that a stop string starts with
        for s in self.stops:
            for k in range(min(len(s) - 1, len(buf)), keep, -1):
                if buf.endswith(s[:k]):
                    keep = k
                    break
        self.held = buf[len(buf) - keep:] if keep else ""
        return buf[:len(buf) - keep]

    def flush(self) -> str:
        held, self.held = self.held, ""
        return held



# Windows names that open a device whatever their extension or folder (Microsoft, "Naming Files, Paths, and Namespaces")
_WIN_DEVICES = {"con", "prn", "aux", "nul", "conin$", "conout$", *(f"com{i}" for i in "123456789\u00b9\u00b2\u00b3"),
                *(f"lpt{i}" for i in "123456789\u00b9\u00b2\u00b3")}


def slot_filename_problem(name) -> str | None:
    """/slots/0 {"filename": NAME}: why NAME is not one plain file name inside the slot save path, on Linux and on
    Windows alike (None when it is).  No separator or drive (`D:x`), no stream (`a:b`), no device (`NUL.txt`), no
    trailing dot or space (Windows drops them), no control character, no leading dot (temporary files use it)."""
    if not isinstance(name, str) or not name:
        return "must be a non-empty string"
    if len(name.encode("utf-8", "surrogatepass")) > 200:
        return "is too long (at most 200 bytes)"
    if any(ord(c) < 32 or ord(c) == 127 for c in name):
        return "must not contain control characters"
    if any(c in name for c in '/\\:*?"<>|'):
        return "must be a plain file name (no / \\ : * ? \" < > |)"
    if name.startswith("."):
        return "must not start with a dot"
    if name.endswith((".", " ")):
        return "must not end with a dot or a space"
    if name.split(".")[0].rstrip(" ").lower() in _WIN_DEVICES:
        return "names a Windows device"
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        return "is not valid Unicode"
    return None


def slot_save_dir(value, base: str | None = None) -> str:
    """The slot save path as one absolute, normalized directory (relative to `base`, else the server's working
    directory), created private to this user when missing.  ValueError for anything else."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("slot_save_path must be a directory path (a string)")
    if any(ord(c) < 32 for c in value):
        raise ValueError("slot_save_path must not contain control characters")
    path = os.path.abspath(os.path.join(base, value) if base and not os.path.isabs(value) else value)
    os.makedirs(path, mode=0o700, exist_ok=True)
    if not os.path.isdir(path):
        raise ValueError(f"slot_save_path {path} is not a directory")
    return path

class Service:
    def __init__(self, engine: Engine, tokenizer, template: ChatTemplate, model_name: str = "qwen3.6-35b-a3b",
                 vision: Vision | None = None, sampling_defaults: dict | None = None,
                 fit_max_tokens: bool = False, generation_defaults: dict | None = None,
                 *, force_fit_max_tokens: bool = False):
        self.intel_gemma_mtp = False
        self.intel_gemma_mtp_resolved = 0
        self.intel_memory_reserve_supported = False
        self.intel_allocation_budget_supported = False
        self.intel_chunk_supported = False
        if (generation_defaults or {}).get("backend") == "sycl":
            from serve.intel_backend import validate_config
            validate_config(generation_defaults, allow_uninstalled=True)
            from serve.model_setup import validate_intel_executable
            from serve.intel_memory_reserve import allocation_budget_supported, supported
            proof = validate_intel_executable(generation_defaults, allow_legacy=True)
            self.intel_memory_reserve_supported = supported(proof)
            self.intel_allocation_budget_supported = allocation_budget_supported(proof)
            from serve import intel_chunks
            self.intel_chunk_supported = intel_chunks.managed(generation_defaults) and intel_chunks.supported(proof)
            self.backend = "sycl"
            self.intel_profile = generation_defaults.get("intel_profile", "generic")
            from serve.intel_gemma_mtp import configured
            self.intel_gemma_mtp = configured(generation_defaults)
            if self.intel_gemma_mtp:
                from serve.intel_gemma_mtp import resolution, validate_actual
                self.intel_gemma_mtp_resolved = resolution(generation_defaults)["resolved_mtp"]
                if getattr(engine, "info", {}).get("backend") == "sycl":
                    validate_actual(engine.info, self.intel_gemma_mtp_resolved)
        self.engine, self.tok, self.template, self.model, self.vision = engine, tokenizer, template, model_name, vision
        # Keep the configured family on the engine bundle so live model switches
        # cannot leave request validation using the previous model's family.
        bind_image_policy(engine, generation_defaults or {}, vision)
        self.template_tokens = dict(getattr(tokenizer, "template_tokens", {}))
        self.call_format = getattr(template, "call_format", "function")
        self.literals = literal_tags(getattr(tokenizer, "control_tokens", ()))   # texts that stay text inside a message
        self.fit_max_tokens = fit_max_tokens  # Reloaded with the active model profile.
        # The launch option belongs to the API process, outside ModelSwitcher.MODEL_FIELDS.
        self.force_fit_max_tokens = force_fit_max_tokens
        self.aliases: list[str] = []                  # #297: other names of the model (the config's `aliases`)
        # Clover can emit EOS inside <think> after a history edit. Generate
        # a separate answer within the remaining budget. Apply the same
        # default at startup and on live profile switches, honoring opt-out.
        defaults = generation_defaults or {}
        self.reasoning_close_retry = defaults.get("reasoning_close_retry", defaults.get("arch") == "clover_moe") is True
        self.codex_compaction_cache = False           # #924 (opt-in): a Codex compaction is rendered with its conversation's tools
        self.codex_thread_titles = False              # #923 (opt-in): answer Codex's thread-title turns without the engine
        self.sampling_defaults = dict(sampling_defaults or {})   # the run config's `sampling` block
        from serve.tinyconfig import DEFAULT_MAX_TOKENS
        self.default_enable_thinking = (generation_defaults or {}).get("enable_thinking", True)
        self.default_max_tokens = (generation_defaults or {}).get("max_tokens", DEFAULT_MAX_TOKENS)
        self.shared = {}                              # inference defaults for every client (POST /settings)
        self.shared_path = None                       # where they are kept between starts (next to the config)
        self.config_effort = None                     # #1641: the config's "reasoning_effort": the level for requests with none
        self.keep_awake = None                        # #1727 (opt-in): serve.keepawake.KeepAwake, the config's "prevent_sleep"
        self.fifo = threading.Lock()
        self.slot_save_path = None                    # --slot-save-path: /slots/0?action=save|restore (off when None)
        self.embeddings = threading.local()           # the current request's image embeddings file (GENI)
        self.api_key = ""                              # when set, /v1/* needs it (Bearer or x-api-key)
        self.downloads = None                         # fixed-model installer; never accepts a client URL or path
        self.models = None                            # resident model selection; HTTP/network settings stay fixed
        self.proofreader = None                       # only the explicit proofread API uses this CPU worker
        self._proofread_load = threading.Lock()
        self.model_available = not isinstance(engine, UnavailableEngine)
        self.stopping = threading.Event()
        self.install_lock = threading.Lock()
        # #458 (opt-in, the config's "effort_position": "end"): a non-default reasoning effort goes in a short system
        # turn before the answer instead of the top of the prompt, so switching it keeps the cached conversation
        self.effort_end = False
        self.conv_log = ConvCacheLog()                  # #596: the parked conversations, from the engine's log
        # #321: browser pages of these origins may call /v1/* (CORS; "*" = any page - only with an api_key that
        # matters); empty = no CORS headers at all, as before
        self.cors_origins: list[str] = []
        # #321: trusted origins for administrative API calls and MCP tools; never a wildcard.
        self.trusted_origins: list[str] = []
        # DNS rebinding: extra Host names this server answers to (the config's allowed_hosts, $STRATA_ALLOWED_HOSTS;
        # "*" = any), and every name it answers to, which serve() works out from the address it listens on
        self.allowed_hosts: list[str] = []
        self.host_names: set[str] = set(LOOPBACK_NAMES)
        self.status = {"busy": False, "queued": 0}      # GET /status: what the model is doing right now
        self.rate = collections.deque(maxlen=RATE_SAMPLES)  # bounded time-bucket samples for the live tok/s window
        # "parallel" (the engine's batch slots): every running request's own status and rate window; self.status
        # then says busy while any runs and shows the newest one
        self.live_reqs: dict[int, tuple[dict, collections.deque]] = {}
        self.history = collections.deque(maxlen=500)    # the last finished requests, newest last (GET /metrics)
        # Aggregate request counters since the server started.
        self.totals = {"since": time.time(), "requests": 0, "prompt_tokens": 0, "reused": 0, "output_tokens": 0,
                       "prompt_ms": 0.0, "decode_ms": 0.0,
                       "drafts_offered": 0, "drafts_accepted": 0}   # #457: the MTP drafts, summed where reported
        self.last_timings = None                         # the last finished request's, llama.cpp's names (/v1/status)
        from serve.prometheus import Latencies
        self.latencies = Latencies()                     # GET /metrics in Prometheus text: the latency histograms
        self.last_request_at = None                      # when a request last started or finished
        self.started_at = time.time()
        self.status_lock = threading.Lock()
        self.mcp = None                                  # serve/mcp.py's McpHub when MCP servers are configured
        # sharing the GPU with other programs (all off by default): unload the engine after this many idle seconds,
        # only start it again when this much VRAM is free, and run this command first (e.g. to unload another
        # server's model); the next request after an unload starts the engine again
        self.idle_unload_s = 0
        self.min_free_vram_mib = 0
        self.before_load = None
        self.before_load_timeout_s = 120.0               # #1997: how long the before_load command may run
        self.before_load_ignore_failure = False          # #1997: load even when it fails, without a VRAM check
        self.vram_free_wait_s = 15.0                     # how long a full card is waited on (memory given back)
        self.before_load_strict = False                  # #1997: refuse (503) whenever it fails
        self.reasoning_loop_recovery = False
        self.reasoning_budget_tokens = 0                 # #123: the config's default thinking budget (0: none)
        self.repeat_stop_tokens = REPEAT_STOP_TOKENS     # #606: one token this many times in a row ends a reply (0: off)
        self.anthropic_think_unasked = True               # #278: "anthropic_thinking": "on_request" -> False
        self.tool_call_recovery = False                   # opt-in: tool calls in forms next to the template's
        self.stop_ids = tokenizer_stop_ids(tokenizer)

    def loaded(self) -> bool:
        return self.model_available and (not hasattr(self.engine, "alive") or self.engine.alive())

    def slot_action(self, slot: str, action: str, filename) -> tuple[int, dict]:
        """llama-server's POST /slots/{id}?action=save|restore {"filename": ...}: the conversation the engine holds,
        to or from a file in slot_save_path.  -> (HTTP status, body)."""
        def error(code, message):
            return code, {"error": {"code": code, "message": message,
                                    "type": "invalid_request_error" if code < 500 else "server_error"}}
        if not self.slot_save_path or not hasattr(self.engine, "session_file"):
            return error(501, "slot save/restore is disabled (start the server with --slot-save-path DIR)")
        if getattr(self.engine, "batch", 0):
            # #465 parallel requests do not hold the FIFO and share the engine's control lines: a session file
            # could interleave with a request being admitted, so the two are not combined (the engine refuses too)
            return error(501, "slot save/restore is not available with parallel requests (\"parallel\" / --batch)")
        if slot != "0":
            return error(400, "this server has one slot: 0")
        if action not in ("save", "restore"):
            return error(400, "action must be save or restore")
        why = slot_filename_problem(filename)
        if why:
            return error(400, f"filename {why}")
        path = os.path.join(self.slot_save_path, filename)
        if action == "restore":
            try:
                os.lstat(path)                              # the engine opens it without following a link
            except OSError:
                return error(404, f"no saved session named {filename}")
        self.last_request_at = time.time()                  # the idle unload counts this as activity
        with self.status_lock:
            self.status["queued"] += 1
        waiting = True
        try:
            with self.fifo:
                with self.status_lock:
                    self.status["queued"] -= 1
                waiting = False
                if not self.loaded():
                    return error(503, "the model is not loaded")
                with self.status_lock:
                    self.status.update(busy=True, phase="saving the session" if action == "save"
                                       else "restoring a session", started=time.time(), first_token=None,
                                       prompt_tokens=None, generated=None, max_tokens=None)
                try:
                    if action == 'save' and getattr(self.engine, 'session_save_reclaim', False):
                        from serve.session_save_retry import session_file
                        r = session_file(self, action, path, SessionRefused)
                    else:
                        r = self.engine.session_file(action, path)
                except SessionRefused as e:
                    body = error(e.status, str(e))
                    body[1]["error"]["kind"] = e.kind
                    if e.published:
                        body[1]["error"]["published"] = True
                    return body
                except ValueError as e:                     # the request itself (an invalid command)
                    return error(400, str(e))
                finally:
                    with self.status_lock:
                        self.status["busy"] = False
                    self.last_request_at = time.time()
        finally:
            if waiting:                                     # never reached the FIFO (an exception while waiting)
                with self.status_lock:
                    self.status["queued"] -= 1
        if action == "save":
            return 200, {"id_slot": 0, "filename": filename, "n_saved": r["tokens"], "n_written": r["bytes"],
                         "timings": {"save_ms": r["ms"]}}
        return 200, {"id_slot": 0, "filename": filename, "n_restored": r["tokens"], "n_read": r["bytes"],
                     "timings": {"restore_ms": r["ms"]}}

    def set_aliases(self, aliases) -> None:
        """#297: the config's `aliases` - a list of names (or one comma-separated string), like llama-server's --alias.
        ValueError for anything else."""
        if aliases is None:
            aliases = []
        if isinstance(aliases, str):
            aliases = aliases.split(",")
        if not isinstance(aliases, list) or not all(isinstance(x, str) for x in aliases):
            raise ValueError(f"aliases={aliases!r}: expected a list of model names")
        names = []
        for x in (x.strip() for x in aliases):
            if x and x != self.model and x not in names:
                names.append(x)
        self.aliases = names

    def model_names(self) -> list[str]:
        return [self.model, *self.aliases]

    def model_for(self, req) -> str:
        """The name to answer with: the request's own when it is the model's name or an alias (#297), else the model's.
        Other names are still served, as before."""
        asked = req.get("model") if isinstance(req, dict) else None
        return asked if isinstance(asked, str) and asked in self.aliases else self.model

    def reported_ctx(self) -> int:
        """Observed capacity for Intel; other backends retain their restart fallback.

        An Intel auto allocation may change at every load. Never advertise its
        predecessor's capacity while unloaded/starting; requests load first and
        are checked against that process's READY in prepare().
        """
        if self.intel_context():
            if not self.loaded() or getattr(self.engine, "starting", False):
                return 0
            return int(getattr(self.engine, "max_context", 0) or 0)
        return int(getattr(self.engine, "max_context", 0) or getattr(self.engine, "known_ctx", 0) or 0)

    def intel_context(self) -> bool:
        return (getattr(self, "backend", None) == "sycl" or
                (getattr(self.engine, "info", {}) or {}).get("backend") == "sycl")

    def reasoning_budget(self, req) -> int | None:
        """#123: the most tokens this request may think, or None: the request's `reasoning_budget_tokens`, else the
        config's.  0 (or less) means no budget, so a request can turn a configured one off.  ValueError (a 400) for
        anything that is not a whole number."""
        value = (req or {}).get("reasoning_budget_tokens") if isinstance(req, dict) else None
        if value is None:
            value = self.reasoning_budget_tokens
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"reasoning_budget_tokens={value!r}: expected a whole number of tokens (0: no budget)")
        return value if value > 0 else None

    def _vision_down(self) -> bool:
        """The configured encoder stopped and should start before the next model load."""
        if self.vision_paused_reason:
            return self.vision is not None and not self.loaded()
        # ENC uses relative paths. A process can outlive its working directory
        # on Linux. Leave recovery to the normal load path, including GPU policy.
        directory = getattr(self.vision, "dir", None)
        return (self.vision is not None and not self.vision_error and hasattr(self.vision, "alive")
                and (not self.vision.alive() or isinstance(directory, Path) and not directory.is_dir()))

    @property
    def vision_paused_reason(self):
        return getattr(self.engine, "vision_paused_reason", None)

    @property
    def vision_error(self) -> str:
        if self.vision_paused_reason:
            return ""
        return getattr(self.vision, "startup_error", "") if self.vision is not None else ""

    def vision_available(self) -> bool:
        if self.vision_paused_reason:
            return False
        return (self.vision is not None and not self.vision_error) or self.inkling_vision_available()

    def inkling_vision_configured(self) -> bool:
        return (getattr(self.engine, "_tinystrata_arch", None) == "inkling2_loop" and
                getattr(self.engine, "_tinystrata_inkling_vision", False))

    def inkling_vision_available(self) -> bool:
        return (not self.vision_paused_reason and self.inkling_vision_configured() and self.loaded() and
                (getattr(self.engine, "info", {}) or {}).get("images") == 1)

    def inkling_vision_error(self) -> str:
        if self.vision_paused_reason:
            return ""
        if self.inkling_vision_configured() and self.loaded() and not self.inkling_vision_available():
            return "the native Inkling image encoder is unavailable; see the engine log"
        return ""

    def prompt_size(self, ids) -> int:
        return len(ids) + getattr(self.embeddings, "inkling_extra_tokens", 0)

    @staticmethod
    def inkling_image_rows(data: bytes) -> int:
        dimensions = Vision.inline_dimensions(data, check_size=False)
        if dimensions is None:
            if len(data) > IMAGE_URL_MAX:
                raise ValueError("the image exceeds the image size limit")
            raise UnreadableImage("the image could not be read")
        if max(dimensions) > 65536:
            raise ValueError("the image exceeds the image size limit")
        return inkling_vision.tile_count(*dimensions)

    def vision_off_reason(self) -> str:
        if self.vision_paused_reason:
            if getattr(self.engine, "_sycl_images", False):
                return ("Images are paused because memory is low. Remove the images to send text, "
                        "or free memory and reload the model to use images.")
            return VISION_PAUSED_VRAM
        if error := self.inkling_vision_error():
            return error
        return (f"images are unavailable: {self.vision_error}; retry loading the model to retry the image encoder"
                if self.vision_error else "this server was started without the vision encoder, so it cannot read images")

    def free_vram_mib(self) -> int | None:
        """Free VRAM on the engine's (first) GPU, from NVML (AMD backend: amdgpu's sysfs files, #301); None when it can't
        be read (then nothing is refused)."""
        if getattr(self, "backend", None) == "sycl":
            return None  # UMA shared usage is not a dedicated free-VRAM budget.
        try:
            if getattr(self, "backend", None) == "hip":
                from serve.telemetry import free_vram_mib
                return free_vram_mib(int(getattr(self, "gpu_index", 0) or 0), amd=True)
            from serve.telemetry import _Nvml
            nv = _Nvml(int(getattr(self, "gpu_index", 0) or 0))
            if not nv.ok():
                return None
            m = nv.Mem()
            if nv.lib.nvmlDeviceGetMemoryInfo(nv.dev, ctypes.byref(m)) != 0:
                return None
            return int(m.free >> 20)
        except Exception:
            return None

    def check_load_policy(self):
        """Apply the configured before-load hook and free-VRAM gate. Caller holds self.fifo."""
        if getattr(self, "backend", None) == "sycl" and self.min_free_vram_mib:
            raise ValueError("Intel UMA does not support a dedicated free-VRAM load gate")
        hook_failed = None
        if self.before_load:
            cmd = self.before_load
            print(f"[strata] before loading: {cmd if isinstance(cmd, str) else ' '.join(map(str, cmd))}", flush=True)
            why = None
            try:
                r = subprocess.run(cmd, shell=isinstance(cmd, str), timeout=self.before_load_timeout_s,
                                   stdin=subprocess.DEVNULL, env=config.without_api_keys(os.environ))
                if r.returncode != 0:
                    why = f"it exited with code {r.returncode}"
            except subprocess.TimeoutExpired:
                why = f"it did not finish in {self.before_load_timeout_s:g} s (before_load_timeout_s)"
            except (OSError, subprocess.SubprocessError) as e:
                why = f"it could not run ({e})"
            if why is not None:
                # #1997: a failing hook (e.g. the other server's /unload that is still busy) may mean the GPU was not
                # given back.  A peer that is simply not running also makes `curl` fail (exit 7), so the exit code alone
                # does not refuse: the card's free VRAM decides (min_free_vram_mib, checked just below); "strict" always
                # refuses, "ignore" always loads.
                if self.before_load_strict and not self.before_load_ignore_failure:
                    print(f"[strata] the before_load command failed ({why}); the model stays unloaded and this "
                          "request is answered 503 - try again (before_load_strict)", flush=True)
                    raise GpuBusy(f"the before_load command failed ({why}): the GPU was not given back, so the "
                                  "model was not loaded; try again in a moment", retry_after=15)
                hook_failed = why
                if self.before_load_ignore_failure or not self.min_free_vram_mib:
                    print(f"[strata] the before_load command failed ({why}); loading anyway"
                          + ("" if self.before_load_ignore_failure else
                             " (set min_free_vram_mib to have the free VRAM checked, or before_load_strict to refuse)"),
                          flush=True)
                else:
                    print(f"[strata] the before_load command failed ({why}); checking the free VRAM", flush=True)
        if self.min_free_vram_mib and not (hook_failed and self.before_load_ignore_failure):
            free = self.free_vram_mib()
            deadline = time.time() + self.vram_free_wait_s   # memory another process just gave back can take a moment
            while free is not None and free < self.min_free_vram_mib and time.time() < deadline:
                time.sleep(0.5)
                free = self.free_vram_mib()
            if free is not None and free < self.min_free_vram_mib:
                if hook_failed and not self.before_load_ignore_failure:
                    print(f"[strata] the before_load command failed ({hook_failed}) and only {free} MiB of VRAM is "
                          f"free (the model needs {self.min_free_vram_mib}): not loading; 503", flush=True)
                raise GpuBusy(f"the GPU is in use by another program: {free} MiB of VRAM free, the model needs "
                              f"{self.min_free_vram_mib} (min_free_vram_mib) - it stays unloaded until that is free"
                              + (f"; the before_load command failed ({hook_failed})" if hook_failed else ""),
                              retry_after=15)
            if hook_failed and not self.before_load_ignore_failure:
                print(f"[strata] the before_load command failed ({hook_failed}), but {free} MiB of VRAM is free: "
                      "loading", flush=True)

    def ensure_loaded(self, *, retry_vision=False):
        """Start the engine if it is not running (unloaded, or it died - issue #27), after the before_load hook and
        the free-VRAM check.  The caller holds self.fifo."""
        if not self.model_available:
            raise GpuBusy("the model is not ready; POST /v1/model/download, then poll GET /v1/model/download")
        vision_down = self._vision_down() or (retry_vision and bool(self.vision_error))
        if self.loaded() and not vision_down:
            return
        if self.loaded() and vision_down and (getattr(self.vision, "gpu", False) or getattr(self, "backend", None) == "sycl"):
            # A crashed GPU encoder released its allocation. The language engine
            # may now occupy that room; restore the original load order rather
            # than starting a large image workspace beside a full Expert cache.
            self.engine.unload()
            print("[tinystrata] reloading the model after restarting the GPU image encoder; "
                  "its VRAM is reserved before Expert placement", flush=True)
        self.check_load_policy()
        vision_started = False
        if vision_down:                                # first, as at a start: a GPU encoder takes its VRAM before
            print("[strata] starting the vision encoder ...", flush=True)   # the engine sizes its cache
            try:
                self.vision.restart()
            except EngineStuck:
                raise
            except (RuntimeError, OSError) as e:
                self.vision.startup_error = str(e)
                print(f"[tinystrata] {self.vision_off_reason()}; continuing with text only", flush=True)
            else:
                self.vision.startup_error = ""
                vision_started = True
        if self.loaded():
            return
        if getattr(self.engine, "unloaded", False):
            print("[strata] loading the model again (it was unloaded) ...", flush=True)
        else:
            code = self.engine.exit_code() if hasattr(self.engine, "exit_code") else None
            print(f"[strata] the engine had stopped (exit code {code}); starting it again "
                  "(a minute or two) ...", flush=True)
        try:
            self.engine.restart()
            if self.intel_gemma_mtp:
                from serve.intel_gemma_mtp import validate_actual
                validate_actual(self.engine.info, self.intel_gemma_mtp_resolved)
        except Exception:
            if vision_started:
                self.vision.unload()
            raise
        print("[strata] the engine is running again", flush=True)

    def _say_died(self, e: Exception) -> None:
        """The server window's line for an engine that died (or was ended, #481) in the middle of a request."""
        note = self.engine.death_note() if hasattr(self.engine, "death_note") else ""
        log = getattr(self.engine, "log_path", None)
        print_diagnostic(f"[strata] {e} {note}\n次のリクエストでエンジンを再起動します。"
                         f"{'ログ ' + log if log else ''}")

    def load(self, *, retry_vision=False):
        """POST /load and every generation request: start the engine now if it is unloaded (raises GpuBusy)."""
        # a request is on its way: the idle thread must not unload between this and the request's own start
        self.last_request_at = time.time()
        if self.loaded() and not self._vision_down() and not (retry_vision and self.vision_error):
            return
        with self.status_lock:                          # #1603: waiting for the fifo to start the engine is queued, not nothing
            self.status["queued"] += 1
        counted = True
        try:
            with self.fifo:
                with self.status_lock:
                    self.status["queued"] -= 1
                counted = False
                self.ensure_loaded(retry_vision=retry_vision)
                # A cold load can outlast the idle timeout. Start the interval before releasing the FIFO.
                self.last_request_at = time.time()
        finally:
            if counted:
                with self.status_lock:
                    self.status["queued"] -= 1

    UNLOAD_WAIT_S = 300.0       # #1997: POST /unload?wait=1 waits this long for the running turn (wait=<s> to choose)

    def unload_waiting(self, wait_s: float) -> str:
        """#1997: unload(), but a running or queued request is waited for (up to wait_s) instead of answering "busy":
        a peer server that needs this GPU can then free the card on the server's terms.  "busy" after wait_s."""
        deadline = time.monotonic() + max(0.0, wait_s)
        while True:
            r = self.unload()
            if r != "busy" or time.monotonic() >= deadline:
                return r
            time.sleep(0.25)

    def unload(self, idle_for: float | None = None) -> str:
        """Stop the engine and image encoder between requests: "unloaded", "not loaded", "busy" (a request is running or waiting, or
        with idle_for: one ran more recently than that) or "unsupported"."""
        if not hasattr(self.engine, "unload"):
            return "unsupported"
        if not self.fifo.acquire(blocking=False):
            return "busy"
        # A warm-up must not pin a second worker while its parent model is stopping.
        self._proofread_load.acquire()
        try:
            with self.status_lock:
                if self.status.get("busy") or self.status.get("queued"):
                    return "busy"
            if idle_for is not None and time.time() - (self.last_request_at or self.started_at) < idle_for:
                return "busy"
            helper = getattr(self, "proofreader", None)
            cpu_stuck = helper is not None and not helper.unload()
            engine, vision = self.engine, self.vision
            workers = getattr(engine, "engines", (engine,))
            engine_running = engine.alive() or any(owns_live_process(worker) for worker in workers)
            vision_running = (owns_live_process(vision) or
                              (hasattr(vision, "alive") and vision.alive()))
            if not engine_running and not vision_running and not cpu_stuck:
                return "not loaded"
            engine_error = None
            try:
                if engine_running or any(getattr(worker, "proc", None) is not None for worker in workers):
                    engine.unload()
            except EngineStuck as error:
                engine_error = error
            try:
                if vision is not None and hasattr(vision, "unload"):
                    vision.unload()
            except EngineStuck as error:
                if engine_error is not None:
                    raise EngineStuck(f"{engine_error}; {error}") from error
                raise
            if engine_error is not None:
                raise engine_error
            if cpu_stuck:
                raise EngineStuck("CPU 清書プロセスを終了できませんでした。再度アンロードしてください。")
            print(f"[strata] model unloaded{f' after {idle_for:.0f} s idle' if idle_for else ''}; "
                  "the next request loads it again", flush=True)
            return "unloaded"
        finally:
            self._proofread_load.release()
            self.fifo.release()

    def start_idle_unload(self):
        if not self.idle_unload_s or not hasattr(self.engine, "unload"):
            return
        print(f"[strata] the model unloads after {self.idle_unload_s} s without requests", flush=True)

        def loop():
            while True:
                time.sleep(max(1.0, min(30.0, self.idle_unload_s / 4)))
                try:
                    self.unload(idle_for=self.idle_unload_s)
                except EngineStuck as e:                # tried again at the next turn; the thread keeps running
                    print(f"[strata] idle unload: {e}", flush=True)
        threading.Thread(target=loop, daemon=True).start()

    def set_shared(self, defaults) -> dict:
        """The shared inference defaults every client gets for what it leaves out; {} / None = clients use their own again."""
        if getattr(self, "backend", None) == "sycl" and isinstance(defaults, dict):
            # Validate an explicit OFF before the generic always-on model
            # migration can normalize it to ON and save a different choice.
            thinking_api.template_kwargs(defaults, thinking_api.capabilities(self.model), True)
        self.shared = clean_shared_defaults(defaults, self.model)
        if self.shared_path:
            try:
                if self.shared:
                    Path(self.shared_path).write_text(json.dumps(self.shared, indent=1), encoding="utf-8")
                else:
                    Path(self.shared_path).unlink(missing_ok=True)
            except OSError as e:
                print(f"[strata] could not save the shared settings: {e}", flush=True)
        return self.shared

    def effort_default(self) -> str | None:
        """The thinking level of a request that names none: the shared inference defaults shared with apps first, then the config's
        "reasoning_effort" (#1641).  Every API reads it here (the Responses API did not: 0.1.44.1)."""
        return self.shared.get("reasoning_effort") or self.config_effort

    def with_shared(self, req: dict, api: str) -> dict:
        """Fill omitted limits before context validation; explicit request values win."""
        s = self.shared
        effort = self.effort_default()
        policy = thinking_api.capabilities(self.model)
        req = thinking_api.normalize_request(req, policy)
        if api != "openai":
            req.pop("fit_max_tokens", None)
        elif "fit_max_tokens" in req and type(req["fit_max_tokens"]) is not bool:
            raise ValueError("fit_max_tokens には true または false を指定してください。")
        if tool_choice_of(req.get("tool_choice"))[0] == "none":
            # A per-turn opt-out also overrides an MCP opt-in inherited from the session.
            req.pop("strata_mcp", None)
        req.pop("_tinystrata_default_max_tokens", None)
        limits = ("max_output_tokens",) if api == "responses" else ("max_tokens", "max_completion_tokens")
        if all(req.get(key) is None for key in limits):
            req[limits[0]] = s.get("max_tokens", self.default_max_tokens)
            req["_tinystrata_default_max_tokens"] = True
        if policy is not None:
            default_enable = self.default_enable_thinking
            if api == "anthropic" and not self.anthropic_think_unasked and not req.get("reasoning_budget_tokens"):
                default_enable = False  # explicit legacy on_request config, not the fresh-install default
            return thinking_api.inject_default(req, api, policy, s, self.config_effort,
                                                default_enable)
        if effort:
            if api == "openai":
                ctk = req.get("chat_template_kwargs") if isinstance(req.get("chat_template_kwargs"), dict) else {}
                if not req.get("reasoning_effort") and not req.get("reasoning") and \
                        "enable_thinking" not in ctk and "reasoning_effort" not in ctk:
                    req["reasoning_effort"] = effort
            elif api == "responses":
                if not req.get("reasoning"):
                    req["reasoning"] = {"effort": effort}
            elif not req.get("thinking") and not req.get("output_config"):
                if effort == "none":
                    req["thinking"] = {"type": "disabled"}
                else:
                    req["output_config"] = {"effort": effort}
        return req

    def template_defaults(self, kwargs: dict, req: dict | None = None) -> dict:
        """Apply the config's thinking switch without overriding a client's choice."""
        kwargs = {**self.template_tokens, **kwargs}
        for key in ("enable_thinking", "reasoning_effort"):
            if kwargs.get(key) is None:
                kwargs.pop(key, None)
        req = req or {}
        ctk = req.get("chat_template_kwargs")
        reasoning = req.get("reasoning") if isinstance(req.get("reasoning"), dict) else {}
        output_config = req.get("output_config") if isinstance(req.get("output_config"), dict) else {}
        thinking = req.get("thinking") if isinstance(req.get("thinking"), dict) else {}
        off_values = ("none", "off", "disabled", "false") + (() if self.call_format == "inkling2" else ("minimal",))
        requested_off = (any(value is False or isinstance(value, str) and
                             value.strip().lower() in off_values
                             for value in (req.get("reasoning_effort"), reasoning.get("effort"),
                                           output_config.get("effort"))) or thinking.get("type") == "disabled")
        policy = thinking_api.capabilities(self.model)
        # Responses and Anthropic also accept the native-template override. A
        # translator's explicit OFF keeps its precedence over an effort alias.
        if (isinstance(ctk, dict) and ctk.get("reasoning_effort") not in (None, "") and
                not requested_off):
            override = effort_kwargs(ctk["reasoning_effort"], inkling2=self.call_format == "inkling2")
            if "reasoning_effort" in override:
                kwargs.pop("enable_thinking", None)  # e.g. Anthropic's implicit on_request OFF
            kwargs.update(override)
        if policy and policy.get("dialect") == "qwen4":
            # These requests share the Qwen-family protocol, whose generic
            # translator sends "high" to xhigh. Restore Qwen4's own High.
            explicit = (ctk.get("reasoning_effort") if isinstance(ctk, dict) else None,
                        req.get("reasoning_effort"), reasoning.get("effort"), output_config.get("effort"))
            selected = next((value for value in explicit if value not in (None, "")), None)
            if requested_off:
                kwargs["enable_thinking"] = False
            elif selected is not None:
                effort = thinking_api.normalize_effort(selected, policy)
                kwargs["enable_thinking"] = effort != "none"
                kwargs["reasoning_effort"] = effort
        choice = ctk.get("enable_thinking") if isinstance(ctk, dict) else None
        if choice is None:
            choice = req.get("enable_thinking")
        if isinstance(choice, bool):
            kwargs["enable_thinking"] = choice
        elif isinstance(req.get("thinking"), dict) and req["thinking"].get("type") in ("enabled", "disabled"):
            kwargs["enable_thinking"] = req["thinking"]["type"] == "enabled"
        elif "enable_thinking" not in kwargs:
            # Gemma's template consumes the switch, not reasoning_effort, and
            # otherwise defaults to an already-closed empty thought channel.
            if self.call_format == "gemma" and kwargs.get("reasoning_effort") in ("low", "medium", "high", "xhigh"):
                kwargs["enable_thinking"] = True
            elif "reasoning_effort" not in kwargs:
                kwargs["enable_thinking"] = self.default_enable_thinking
        if self.call_format == "lfm2" and kwargs.get("enable_thinking") is False:
            raise ValueError("LFM2.5-24B-A2B always uses thinking; disabling it is not supported")
        return thinking_api.template_kwargs(kwargs, policy, self.default_enable_thinking)

    def _gpu_processes(self):
        """Active discrete GPU workers. Inkling's integrated encoder is part of its engine."""
        engine, vision = self.engine, self.vision
        info = getattr(engine, "info", {}) or {}
        if (getattr(self, "backend", None) not in (None, "cuda", "hip") or info.get("memory_model") == "uma"
                or info.get("backend") == "sycl" or not self.model_available
                or getattr(engine, "starting", False) or getattr(engine, "ended", False)):
            return {}
        processes = {}
        for key, worker in (("process_gpu_bytes", engine), ("vision_gpu_bytes", vision)):
            if key == "vision_gpu_bytes" and (not getattr(vision, "gpu", False)
                    or getattr(vision, "stopped", True) or getattr(vision, "startup_error", "")):
                continue
            proc = getattr(worker, "proc", None)
            try:
                if proc is not None and proc.poll() is None:
                    processes[key] = proc
            except OSError:
                continue
        return processes

    def start_telemetry(self):
        """The hardware sampler behind GET /metrics (serve/telemetry.py), recording this server's tok/s too."""
        if getattr(self, "telemetry", None) is None:
            from serve.telemetry import Telemetry
            self.telemetry = Telemetry(extra=lambda: {"tok_s": self._tok_s(), "tok_s_mean": self._tok_s_mean(),
                                                    "prefill_tok_s_mean": self._prefill_tok_s_mean()},
                                       gpu_index=int(getattr(self, "gpu_index", 0) or 0),
                                       gpu_indices=getattr(self, "gpu_indices", None),
                                       gpu_processes=self._gpu_processes,
                                       amd=getattr(self, "backend", None) == "hip",
                                       gpu_env=getattr(self, "telemetry_env", None),
                                       hip_devices=getattr(self, "hip_devices", None),
                                       intel_info=dict(getattr(self.engine, "info", {}) or {})
                                       if getattr(self, "backend", None) == "sycl" else None)
            if getattr(self, "engine", None) is not None and hasattr(self.engine, "gpu_busy"):
                # #1317: the quick frozen-engine check does not end an engine whose GPU is busy (a long prompt chunk on a
                # slow card keeps the GPU at work while the host thread sleeps)
                self.engine.gpu_busy = lambda: (self.telemetry.snapshot()["now"].get("gpu_util") or 0) >= 10

    def _tok_s(self):
        """tok/s over the last RATE_WINDOW_S seconds.  Returns 0.0 while nothing is generating.  With parallel requests:
        the sum of theirs."""
        with self.status_lock:
            many = [(dict(st), list(rt)) for st, rt in self.live_reqs.values()]
        if many:
            return sum(self._rate_of(st, rt) for st, rt in many)
        with self.status_lock:
            s = dict(self.status)
            rate = list(self.rate)
        return self._rate_of(s, rate)

    @staticmethod
    def _rate_of(s, rate):
        if not s.get("busy") or not s.get("first_token"):
            return 0.0
        return measured_token_rate(s["generated"], s["first_token"], rate, time.time())

    def _tok_s_mean(self):
        """The whole-request mean since the first token (the old formula), kept so the two can be compared."""
        with self.status_lock:
            many = [dict(st) for st, _ in self.live_reqs.values()] or [dict(self.status)]
        return sum(s["generated"] / max(1e-6, time.time() - s["first_token"]) for s in many
                   if s.get("busy") and s.get("first_token"))

    def _prefill_tok_s_mean(self):
        """Engine-reported mean over newly read tokens, excluding the cached prefix."""
        with self.status_lock:
            reading = self.status.get("busy") and self.status.get("first_token") is None
        return getattr(self.engine, "prefill_tok_s_mean", None) if reading else 0.0



    def metrics(self, all_requests=False) -> dict:
        """GET /metrics: the engine's facts, current activity, recent request timings, and
        the hardware (with a minute of history per series)."""
        with self.status_lock:
            s = dict(self.status)
            if self.live_reqs:                          # parallel requests: the newest one's status
                s = {**s, **dict(list(self.live_reqs.values())[-1][0]), "queued": s.get("queued", 0)}
            hist = list(self.history)
            totals = dict(self.totals)
        now = time.time()
        progress = getattr(self.engine, "progress", None)
        if s.get("busy") and s.get("first_token") is None:
            state = "reading"
        elif s.get("busy"):
            state = "generating"
        elif not self.loaded():
            state = "unloaded"
        else:
            state = "idle"
        live = {"state": state, "queued": s.get("queued", 0), "phase": s.get("phase") if s.get("busy") else None,
                "prompt_tokens": s.get("prompt_tokens") if s.get("busy") else None,
                "prompt_read": None, "prompt_total": None, "generated": s.get("generated") if s.get("busy") else None,
                "max_tokens": s.get("max_tokens") if s.get("busy") else None,
                "elapsed_s": round(now - s["started"], 1) if s.get("busy") and s.get("started") else None,
                "tok_s": round(self._tok_s(), 1) if state == "generating" else None,
                "tok_s_mean": round(self._tok_s_mean(), 1) if state == "generating" else None,
                "prefill_tok_s_mean": getattr(self.engine, "prefill_tok_s_mean", None) if s.get("busy") else None,
                "tok_s_window_s": RATE_WINDOW_S if state == "generating" else None}
        if state == "reading" and progress:
            live["prompt_read"], live["prompt_total"] = progress
        par = int(getattr(self.engine, "batch", 0) or 0)
        if par:                                         # #465: the requests running together, slot by slot
            with self.status_lock:
                running = len(self.live_reqs)
            slots = self.engine.slots_view() if hasattr(self.engine, "slots_view") else []
            # the requests in flight that are not in a slot: the one alone on the solo path, or waiting their turn
            in_slots = sum(1 for x in slots if x["state"] != "idle")
            live.update(parallel=par, running=running, slots=slots, outside_slots=max(0, running - in_slots),
                        waiting=int(getattr(self.engine, "waiting", 0) or 0),
                        admitting=int(getattr(self.engine, "admitting", 0) or 0))
            if running and state == "idle":
                live["state"] = "generating"
        engine = {"model": self.model, "max_context": self.reported_ctx(),
                  **dict(getattr(self.engine, "info", {}) or {})}
        if self.model == qwen4.MODEL and engine.get("experts") is not None:
            mtp = engine.get("mtp", 0)
            engine.update(arch=qwen4.ARCH, expert_total=engine["experts"], mtp=mtp,
                          lookup_draft=0, drafting="mtp" if mtp else "off")
        if self.intel_context():
            # A retained INFO/known_ctx belongs to the released allocation.
            # READY of the currently loaded engine is the sole capacity source.
            engine["max_context"] = self.reported_ctx()
            if not engine["max_context"]:
                engine["kv_used_tokens"] = None
        engine["images"] = self.vision_available()
        tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else {"now": {}, "history": {}, "static": {}}
        # Native INFO may outlive a model. These are current OS process counters only.
        for key in ("process_gpu_bytes", "vision_gpu_bytes"):
            engine.pop(key, None)
            if state != "unloaded" and key in tel and (key != "vision_gpu_bytes" or engine["images"]):
                engine[key] = tel[key]
        parked = self.conv_log.poll(getattr(self.engine, "log_path", None), getattr(self.engine, "log_start", None))
        return {"engine": engine, "live": live, "requests": hist[::-1][:None if all_requests else 12],
                "conversation_cache": conversation_cache_view(engine, hist, totals, parked),
                "requests_kept": len(hist), "totals": totals, "hardware": tel["now"],
                "hardware_static":
                tel["static"], "history": tel["history"], "time": now}

    def prometheus(self) -> str:
        """GET /metrics/prometheus: the totals and what is running in Prometheus' text format, under llama-server's
        metric names (llamacpp:*) so its dashboards work unchanged; the drafts and requests as strata:*."""
        with self.status_lock:
            s, t = dict(self.status), dict(self.totals)
            running = len(self.live_reqs) or int(bool(s.get("busy")))
        prompt_n = t["prompt_tokens"] - t["reused"]               # what was read, as llama.cpp counts it
        prompt_s, decode_s = t["prompt_ms"] / 1000, t["decode_ms"] / 1000
        rows = [
            ("llamacpp:prompt_tokens_total", "counter", "Prompt tokens read", prompt_n),
            ("llamacpp:prompt_tokens_cached_total", "counter", "Prompt tokens the conversation cache already held",
             t["reused"]),
            ("llamacpp:prompt_seconds_total", "counter", "Prompt read time", prompt_s),
            ("llamacpp:tokens_predicted_total", "counter", "Tokens generated", t["output_tokens"]),
            ("llamacpp:tokens_predicted_seconds_total", "counter", "Generation time", decode_s),
            ("llamacpp:prompt_tokens_seconds", "gauge", "Average prompt read throughput in tokens/s",
             prompt_n / prompt_s if prompt_s else 0),
            ("llamacpp:predicted_tokens_seconds", "gauge", "Average generation throughput in tokens/s",
             t["output_tokens"] / decode_s if decode_s else 0),
            ("llamacpp:requests_processing", "gauge", "Requests running", running),
            ("llamacpp:requests_deferred", "gauge", "Requests waiting their turn", s.get("queued") or 0),
            ("strata:requests_total", "counter", "Requests finished", t["requests"]),
            ("strata:drafts_offered_total", "counter", "Speculative draft tokens offered", t["drafts_offered"]),
            ("strata:drafts_accepted_total", "counter", "Speculative draft tokens accepted", t["drafts_accepted"]),
            ("strata:model_loaded", "gauge", "1 while the model is loaded", int(self.loaded())),
        ]
        return "".join(f"# HELP {name} {help_}\n# TYPE {name} {kind}\n{name} {value}\n"
                       for name, kind, help_, value in rows)

    def v1_status(self) -> dict:
        """GET /v1/status: what this server is and does, for a client that would rather ask than guess (a front-end
        that polls its OpenAI-compatible server's status, collabosm's for one): the model and its window, images,
        the APIs, what is running, and the last request's timings in llama.cpp's names.  /metrics has the rest."""
        with self.status_lock:
            s, totals = dict(self.status), dict(self.totals)
            last_t, last_at = (dict(self.last_timings) if self.last_timings else None), self.last_request_at
        tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else {"now": {}, "static": {}}
        hw, static = tel.get("now") or {}, tel.get("static") or {}

        def scaled(v, unit, digits=0):
            return round(v / unit, digits) if isinstance(v, (int, float)) else None

        busy, ctx = bool(s.get("busy")), self.reported_ctx()
        images = self.vision_available()
        return {
            "service": "strata", "model": self.model,
            "loaded": self.loaded(), "auto_load": hasattr(self.engine, "restart"),
            "structured_output": {"formats": ["json_object", "json_schema"], "method": "prompt_and_validate",
                                  "constrained_decoding": False, "stream_buffered": True},
            "engine": (getattr(self.engine, "info", {}) or {}).get("version"),
            "started": int(self.started_at), "uptime_s": int(time.time() - self.started_at),
            "cache_max_tokens": ctx,
            "context": {"native": ctx, "max_positions": ctx},
            # one request at a time (more wait their turn), or "parallel": N batch slots (#465)
            "concurrency": {"serving": max(1, int(getattr(self.engine, "batch", 0) or 0)),
                            "requested": max(1, int(getattr(self.engine, "batch", 0) or 0))},
            "dialects": ["/v1/chat/completions", "/v1/messages", "/v1/responses"],
            "vision": {"enabled": images, "configured": self.vision is not None or self.inkling_vision_configured(),
                       **({"paused_reason": self.vision_paused_reason} if self.vision_paused_reason else {}),
                       "available": images, "error": self.vision_error or self.inkling_vision_error() or None},
            "activity": {"requests": totals["requests"] + int(busy), "in_flight": int(busy) + int(s.get("queued") or 0),
                         "last_request_at": int(last_at) if last_at else None},
            "last_timings": last_t,
            "vram": dict((getattr(self.engine, "info", {}) or {}).get("vram") or {}),
            "machine": {
                "at": int(time.time()),
                "gpu": {"name": static.get("gpu_name"), "used_mib": scaled(hw.get("gpu_mem_used"), 2 ** 20),
                        "total_mib": scaled(hw.get("gpu_mem_total"), 2 ** 20), "util_pct": hw.get("gpu_util"),
                        "temp_c": hw.get("gpu_temp"), "power_w": hw.get("gpu_power"),
                        **({"memory_model": "uma", "shared_used_mib": scaled(hw.get("gpu_shared_mem_used"), 2 ** 20),
                            "memory_usage_scope": "adapter", "shared_overlaps_ram": True}
                           if static.get("gpu_memory_model") == "uma" else {})} if static.get("gpu_name") else None,
                "ram": {"used_gib": scaled(hw.get("ram_used"), 2 ** 30, 1),
                        "total_gib": scaled(hw.get("ram_total"), 2 ** 30, 1)} if hw.get("ram_total") else None}}

    def _render_history(self, messages, tools, kwargs) -> str:
        """Use the same effort-free prefix for the turn checkpoint and explicit prefix pins."""
        kw = dict(kwargs, add_generation_prompt=False)
        if self.effort_end:
            if self.model == qwen4.MODEL:
                return self.render_prompt(messages, tools, kw)
            if kw.get("enable_thinking") is False or kw.get("reasoning_effort") not in (None, "", "xhigh", "high"):
                kw.pop("reasoning_effort", None)
                kw.pop("enable_thinking", None)
        return self.template.render(messages, tools=tools, **kw)

    def render_prompt(self, messages, tools, kwargs) -> str:
        """The template rendered.  #458: with `effort_end`, a request with a non-default effort (low, medium or no
        thinking) is rendered as a default one up to the answer - the same prompt start, so the conversation cache
        keeps it - and its effort follows in a short system turn right before the answer (thinking off: the template's
        empty thinking block).  The engine (--tail-role-token) checkpoints in front of that turn."""
        kwargs = self.template_defaults(kwargs)
        effort = kwargs.get("reasoning_effort")
        off = kwargs.get("enable_thinking") is False
        if self.effort_end and self.model == qwen4.MODEL:
            # Qwen4 writes an effort sentence even with no template arguments (default high).
            return qwen4_tail_effort(self.template.render(messages, tools=tools, **kwargs),
                                     kwargs.get("add_generation_prompt", True))
        if not self.effort_end or (not off and effort in (None, "", "xhigh", "high")):
            prompt = self.template.render(messages, tools=tools, **kwargs)
            return gemma_model_turn(prompt, not off) if self.call_format == "gemma" else prompt
        history = self._render_history(messages, tools, kwargs)
        full = self.template.render(messages, tools=tools, add_generation_prompt=True, **kwargs)
        mine = self.template.render(messages, tools=tools, add_generation_prompt=False, **kwargs)
        if not full.startswith(mine):                  # a template this cannot take apart: rendered as asked
            return full
        tail = "" if off else EFFORT_TURN.format(EFFORT_TEXT.get(effort, EFFORT_TEXT["medium"]))
        return history + tail + full[len(mine):]

    def encode_prompt(self, messages, tools, kwargs) -> list[int]:
        """The request's prompt: the template rendered and tokenized.  #537: a <think> / </think> written inside a
        message's text is encoded as the text it is, not as the model's reasoning markers (the template's own are).
        A control token's text (<|im_start|>, <|im_end|>, <|endoftext|>, ...) inside a message is text as well: only
        the control tokens the template writes are control tokens."""
        if self.vision_paused_reason and images_of(messages):
            raise ValueError(self.vision_off_reason())
        marked, marked_tools, changed = mark_think_literals(messages, tools, self.literals)
        prompt = self.render_prompt(marked, marked_tools, kwargs)
        if not changed:
            return self.tok.encode(prompt, parse_special=True)
        prompt, plain = unmark_think_literals(prompt, self.literals)
        return self.tok.encode(prompt, parse_special=True, plain=plain)

    def chat_token_count(self, req: dict) -> dict:
        """Count the chat prompt without loading, entering the GPU turn or changing cached state.

        Text uses the generation path's template and tokenizer. Inline images
        can query a ready Intel producer's CPU-only dimensions protocol; other
        images retain its enforced upper bound, including Gemma boundary tokens.
        """
        requested_model = req.get("model")
        if self.models is not None:
            self.models.check_model(req)
        elif requested_model is not None and requested_model not in self.model_names():
            raise ValueError("model is not active; count tokens with the active model")
        req = self.with_shared(req, "openai")
        int(req.get("max_completion_tokens") or req.get("max_tokens") or 0)  # same type validation as chat
        bias_api.validate_request(req, self.engine, len(getattr(self.tok, "tokens", ())) or None)
        messages, tools, kw = openai_to_messages(req, inkling2=self.call_format == "inkling2", qwen4=self.model == qwen4.MODEL)
        if tool_choice_of(req.get("tool_choice"))[0] == "none":
            tools = None
        force = forced_call(req.get("tool_choice"), tools, call_format=self.call_format)
        messages, validator = prepare_format(req.get("response_format"), messages)
        if validator is not None and (tools or req.get("strata_mcp")):
            raise ValueError("structured response_format with tools/MCP is not supported")
        use_mcp = req.get("strata_mcp") is True and self.mcp is not None
        if use_mcp:
            if any(thread.is_alive() for thread in self.mcp.threads):
                raise GpuBusy("MCP tools are still starting; retry the token count shortly")
            # routes() updates the hub's routing lookup. Build that lookup on a
            # shallow snapshot so counting never changes the live tool cache.
            hub = copy.copy(self.mcp)
            own = {t.get("name") for t in tools or [] if isinstance(t, dict)}
            extra = hub.template_tools(exclude=own)
            use_mcp = bool(extra)
            tools = (tools or []) + extra or None
        if force and use_mcp:
            raise ValueError("a forced tool_choice with MCP tools is not supported")
        self.reasoning_budget(req)
        stop_strings(req)
        check_request_sampling(req)
        self.clover_request_settings(req)
        kw = self.template_defaults(kw, req)
        self._note_encoder_off_history(messages)
        ids = self.encode_prompt(messages, tools, kw)
        if force and kw.get("enable_thinking") is False:
            ids += self.tok.encode(force, parse_special=True)
        images = images_of(messages)
        count = len(ids)
        counted_images = 0
        if images and (self.inkling_vision_available() or (self.inkling_vision_configured() and not self.loaded())):
            for image in images:
                dimensions = Vision.inline_dimensions(image)
                rows = inkling_vision.tile_count(*dimensions) if dimensions else inkling_vision.tile_count(4096, 4096)
                count += rows - 1
                counted_images += int(dimensions is not None)
        elif images:
            if not self.vision_available():
                raise ValueError(self.vision_off_reason())
            gemma = self.call_format == "gemma"
            mark = "<|image|>" if gemma else IMAGE_PAD
            def one(text):
                values = self.tok.encode(text, parse_special=True)
                if len(values) != 1:
                    raise ValueError(f"the model tokenizer has no image control token {text}")
                return values[0]
            pad = one(mark)
            start = None if gemma else one(VISION_START)
            placeholders = sum(t == pad and (start is None or j > 0 and ids[j - 1] == start)
                               for j, t in enumerate(ids))
            if placeholders != len(images):
                raise ValueError("the prompt and its images do not match")
            limit = getattr(self.vision, "max_tokens", 0)
            if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
                limit = 1120 if gemma else 4096  # tinystrata_vision.cpp's enforced default
            boundaries = len([one("<|image>"), one("<image|>")]) if gemma else 0
            for image in images:
                rows = None
                if self.intel_context() and not gemma and callable(getattr(self.vision, "count_tokens", None)):
                    rows = self.vision.count_tokens(image)
                if type(rows) is int and 0 < rows <= limit:
                    counted_images += 1
                else:
                    rows = limit
                count += rows + boundaries - 1
        result = {"prompt_tokens": count, "max_context": self.reported_ctx(),
                  "exact": len(images) == counted_images, "images_estimated": len(images) - counted_images, "model": self.model}
        if counted_images:
            result["images_counted"] = counted_images
        if self.intel_context() and not result["max_context"]:
            result.update(backend="sycl", context_pending=True)
        return result

    def prompt_turn_at(self, messages, tools, kwargs, ids) -> int | None:
        """A reusable history boundary before the generated assistant prefix.

        Use the same literal escaping as encode_prompt and verify token identity
        against the actual prompt. A BPE merge across the boundary can shorten
        the common prefix; no text length is used as a token position.
        """
        # Keep the checkpoint before this user's whole answer/tool cycle. Some
        # templates retain reasoning within that cycle but remove it once the
        # next user speaks, so a later tool-response boundary is not stable.
        user = next((i for i in range(len(messages) - 1, -1, -1)
                     if messages[i].get("role") == "user"), len(messages) - 1)
        history_messages = messages[:user + 1]
        marked, marked_tools, changed = mark_think_literals(history_messages, tools, self.literals)
        history = self._render_history(marked, marked_tools, kwargs)
        if changed:
            history, plain = unmark_think_literals(history, self.literals)
            head = self.tok.encode(history, parse_special=True, plain=plain)
        else:
            head = self.tok.encode(history, parse_special=True)
        n = 0
        for a, b in zip(head, ids):
            if a != b:
                break
            n += 1
        return n if 0 < n < len(ids) else None

    def text_turn_at(self, boundary):
        # A partial Tiel batch changes the prefill kernels used for that
        # prefix. Even cold replay split there can diverge from a full
        # prefill. Reuse complete batches and recompute the open tail.
        if boundary and self.model == "tiel-coder-35b-a3b":
            chunk = getattr(self.engine, "info", {}).get("chunk")
            if type(chunk) is int and chunk > 0:
                return boundary - boundary % chunk or None
        return boundary

    @contextlib.contextmanager
    def _turn(self, cancel=None):
        """The engine's single turn (self.fifo) for an image encode.  #1999: a client that leaves while this request
        waits for it gives its place up (ClientGone), as a queued generation does (#1619)."""
        if cancel is None:
            self.fifo.acquire()
        else:
            while not cancel.is_set():
                if self.fifo.acquire(timeout=0.25):
                    break
            else:
                raise ClientGone()
        try:
            if cancel is not None and cancel.is_set():
                raise ClientGone()
            yield
        finally:
            self.fifo.release()

    def _note_unreadable_tool_images(self, messages, cancel=None):
        """A picture a tool returned (Claude Code's Read of an image file) that this server cannot read - it has no
        image encoder, or the encoder refuses that picture - becomes a short note in its place instead of a 400.
        Clients resend the whole history every turn, so one unreadable tool picture would fail every later request of
        the conversation; a picture the user sends keeps the 400.  A picture that encodes stays in the cache, so the
        prompt's own encode below finds it."""
        fetched = {}                     # a URL's bytes, so prepare() does not download the same picture again
        for m in messages:
            content = m.get("content")
            if m.get("role") != "tool" or not isinstance(content, list):
                continue
            for n, item in enumerate(content):
                if not isinstance(item, dict) or item.get("type") != "image":
                    continue
                why = self.vision_off_reason() if not self.vision_available() else None
                if why is None:
                    src = item["source"]
                    try:
                        if cancel is not None and cancel.is_set():
                            raise ClientGone()
                        if self.inkling_vision_available():
                            data = Vision.normalize(Vision.load(src))
                            self.inkling_image_rows(data)
                            fetched[src] = data
                            continue
                        if src.startswith(("http://", "https://")):
                            src = fetched[item["source"]] = Vision.download(src)   # outside the FIFO, as in prepare()
                        with self._turn(cancel):  # the encoder takes its turn with the requests (see below)
                            self.vision.encode(src)
                    except (ValueError, OSError) as e:
                        why = str(e)
                if why is not None:
                    print(f"[strata] a picture a tool returned was left out of the prompt: {why}", flush=True)
                    content[n] = {"type": "text", "text": f"[image omitted: {why}]"}
        return fetched

    @staticmethod
    def _answered_user_images(messages):
        last_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
        # A client can split one turn across multiple user messages, including late developer instructions.
        # Only an assistant reply followed by a new question makes an earlier image historical.
        answered = max((i for i, m in enumerate(messages)
                        if i < last_user and m.get("role") == "assistant" and not m.get("tool_calls")
                        and isinstance(m.get("content"), str) and m["content"].strip()), default=-1)
        positions = ((i, j) for i, m in enumerate(messages) if i < answered and isinstance(m.get("content"), list)
                     for j, part in enumerate(m["content"]) if part.get("type") == "image")
        return {n: (i, j) for n, (i, j) in enumerate(positions) if messages[i].get("role") == "user"}

    def _note_encoder_off_history(self, messages, cancel=None):
        """A text follow-up may replay a previous picture after the encoder was turned off.
        Only touch this request's normalized messages. Never fetch the pictures or mask an encoder failure."""
        if (self.vision_available() or self.vision_error or self.vision_paused_reason
                or self.inkling_vision_configured() or self.call_format == "lfm2"
                or getattr(self.engine, "_tinystrata_arch", None) == "lfm2moe"):
            return 0
        images = images_of(messages)
        if not images:
            return 0
        older = self._answered_user_images(messages)
        if len(older) != len(images):
            return 0  # preserve normal validation for any new or unanswered attachment
        if cancel is not None and cancel.is_set():
            raise ClientGone()
        for i, j in older.values():
            messages[i]["content"][j] = {"type": "text", "text": OMITTED_HISTORY_IMAGE}
        return len(older)

    def _read_prompt_images(self, messages, images, fetched, native, vision_files, cancel):
        """Prepare each image once. Replace an unreadable *earlier* user image only in this prompt's copy."""
        older = self._answered_user_images(messages)

        def omit(n, error):
            if cancel is not None and cancel.is_set():
                raise ClientGone()
            if n not in older:
                raise error
            i, j = older[n]
            messages[i]["content"][j] = {"type": "text", "text": OMITTED_HISTORY_IMAGE}
            self.embeddings.omitted_history_images += 1

        prepared, pending = [], []
        # Fetch outside the FIFO. A slow server must not hold the engine's turn.
        for n, source in enumerate(images):
            if cancel is not None and cancel.is_set():
                raise ClientGone()
            try:
                if native:
                    data = fetched[source] if source in fetched else Vision.normalize(Vision.load(source))
                    prepared.append((data, self.inkling_image_rows(data)))
                else:
                    if source in fetched:
                        source = fetched[source]
                    elif source.startswith(("http://", "https://")):
                        source = Vision.download(source)
                    pending.append((n, source))
            except UnreadableImage as error:
                omit(n, error)
        if not pending:
            return prepared

        def encode(sources):
            if hasattr(self.vision, "retain_encoded"):
                return vision_files.enter_context(self.vision.retain_encoded(sources, cancel))
            if hasattr(self.vision, "encode_all"):
                return self.vision.encode_all(sources, cancel)
            return [self.vision.encode(src) for src in sources]

        # Keep the encoder in one FIFO turn. Cache pins outlive the turn, through the final copy.
        # Isolate historical pictures so a failed decode never forces a successful picture to be encoded again.
        with self._turn(cancel):
            if not older:
                return encode([src for _, src in pending])
            for n, src in pending:
                if cancel is not None and cancel.is_set():
                    raise ClientGone()
                try:
                    prepared.extend(encode([src]))
                except UnreadableImage as error:
                    omit(n, error)
        return prepared

    def speculation_request_settings(self, req: dict | None = None) -> dict | None:
        """Validate inherited and explicit target-verified controls before request admission."""
        options = config.speculation_request_options(req)
        if getattr(self, "backend", None) == "sycl":
            if options:
                raise ValueError(f"{next(iter(options))}: this Intel runtime does not support request speculation controls")
            return None
        info = getattr(self.engine, "info", {}) or {}
        spawn = getattr(self.engine, "spawn", ())
        args = list(spawn[1]) if len(spawn) > 1 and isinstance(spawn[1], (tuple, list)) else []
        arch = getattr(self.engine, "_tinystrata_arch", None)
        supported = arch in ("qwen35moe", "gemma4") or (arch is None and
            self.model.startswith(("qwen3.6", "gemma-4", "tiel-coder")))
        if not supported:
            if options:
                raise ValueError(f"{next(iter(options))}: this option requires Qwen35MoE or Gemma 4")
            return None
        cfg = {"args": args, "arch": arch}
        settings = {}
        for key in config.SPECULATION_REQUEST_KEYS:
            value = options.get(key, info.get(key, config.value_of(cfg, key)))
            if isinstance(value, str):
                try:
                    value = int(value)
                except ValueError:
                    pass
            settings[key] = config.check(key, 0 if value is None else value, cfg)
        if settings["lookup_draft"]:
            temperature = (req or {}).get("temperature")
            if temperature is None:
                temperature = self.shared.get("temperature", self.sampling_defaults.get("temperature", 0.0))
            if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or \
                    not math.isfinite(temperature) or temperature < 0:
                raise ValueError("lookup_draft: requires a finite nonnegative temperature")
        return settings

    def clover_request_settings(self, req: dict | None = None) -> dict | None:
        """Resolve validated per-request Clover controls against resident defaults."""
        self.speculation_request_settings(req)
        options = config.clover_request_options(req)
        info = getattr(self.engine, "info", {}) or {}
        spawn = getattr(self.engine, "spawn", ())
        args = list(spawn[1]) if len(spawn) > 1 and isinstance(spawn[1], (tuple, list)) else []
        arch = getattr(self.engine, "_tinystrata_arch", None)
        is_clover = arch == "clover_moe" or (arch is None and
                    (self.model == "clover-35b-a3b-preview" or any(arg.startswith("--clover-") for arg in args)))
        if getattr(self, "backend", None) == "sycl":
            if not is_clover:
                if options:
                    raise ValueError(f"{next(iter(options))}: this option requires the Intel Clover causal D0 route")
                return None
            allowed = {"clover_mode": "causal", "clover_draft": 0}
            if any(key not in allowed or value != allowed[key] for key, value in options.items()):
                raise ValueError("Intel Clover supports causal D0 only; draft, lookup and diffusion controls are unavailable")
            # Do not inherit CUDA Clover block/acceptance defaults from its
            # architecture or the mixed Qwen/Clover native capability report.
            return allowed
        if not is_clover:
            if options:
                raise ValueError(f"{next(iter(options))}: this option requires a Clover model")
            return None
        cfg = {"args": args}
        mode = options.get("clover_mode", info.get("clover_mode", config.clover_mode(cfg)))
        draft = options.get("clover_draft", info.get("clover_draft", config.value_of(cfg, "clover_draft")))
        draft = (3 if mode == "self-spec" else 0) if draft is None else config.check("clover_draft", draft, {})
        if "clover_draft" in options and "clover_mode" not in options:
            mode = "self-spec" if draft > 0 else "causal"
        elif "clover_mode" in options and "clover_draft" not in options:
            draft = max(1, draft or 3) if mode == "self-spec" else 0
        if (mode == "self-spec") != (draft > 0):
            raise ValueError("clover_mode: self-spec requires positive clover_draft; other modes require zero drafts")
        settings = {"clover_mode": mode, "clover_draft": draft}
        for key, default in (("clover_lookup", 0), ("clover_block_size", 32), ("clover_threshold", 0.95), ("clover_accept", "exact"),
                             ("clover_accept_ratio", 0.9), ("clover_accept_delta", 0.6)):
            value = options.get(key, info.get(key, config.value_of(cfg, key)))
            # Native INFO carries floating point values as strings.
            if isinstance(value, str) and key not in ("clover_mode", "clover_accept"):
                try:
                    value = int(value) if key == "clover_lookup" else float(value)
                except ValueError:
                    pass
            settings[key] = config.check(key, default if value is None else value, {})
        if settings["clover_lookup"]:
            if mode != "causal" or draft != 0:
                raise ValueError("clover_lookup: requires Clover causal mode with zero drafts")
            temperature = (req or {}).get("temperature")
            if temperature is None:
                temperature = self.shared.get("temperature", self.sampling_defaults.get("temperature", 0.0))
            if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or temperature != 0:
                raise ValueError("clover_lookup: requires temperature 0")
        if settings["clover_accept"] == "threshold":
            temperature = (req or {}).get("temperature")
            if temperature is None:
                temperature = self.shared.get("temperature", self.sampling_defaults.get("temperature", 0.0))
            invalid_temperature = isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or temperature != 0
            if mode != "self-spec" or invalid_temperature:
                if options.get("clover_accept") == "threshold":
                    if mode != "self-spec":
                        raise ValueError("clover_accept: threshold requires clover_mode self-spec")
                    raise ValueError("clover_accept: threshold requires temperature 0")
                # An ordinary client can change temperature or select causal
                # mode without knowing the profile's approximate default.
                # Explicit threshold requests retain strict validation.
                settings["clover_accept"] = "exact"
                settings["_accept_fallback"] = True
        if self.vision is not None or info.get("vision") == 1:
            if mode not in ("causal", "self-spec") or (mode == "self-spec" and settings["clover_accept"] != "exact"):
                raise ValueError("clover_mode: Clover Vision supports causal or exact self-spec generation")
        return settings

    def clover_request_sampling(self, sampling: dict | None = None) -> dict:
        """Forward an inherited-threshold fallback explicitly to the native engine."""
        settings = self.clover_request_settings(sampling)
        if settings is not None and settings.get("_accept_fallback"):
            return {**(sampling or {}), "clover_accept": "exact"}
        return sampling or {}

    def clover_preview_block(self, req: dict | None = None) -> int | None:
        """The request's diffusion canvas, including explicit mode/block overrides."""
        settings = self.clover_request_settings(req)
        return settings["clover_block_size"] if settings is not None and settings["clover_mode"] == "diffusion" else None

    def fit_clover_preview(self, prompt_tokens: int, max_new: int, context: int, *, allow_clamp: bool,
                           req: dict | None = None) -> int:
        """Keep the full final diffusion block inside the actual native context."""
        block = self.clover_preview_block(req)
        if block is None:
            return max_new
        preview = ((max_new + block - 1) // block) * block
        if prompt_tokens + preview <= context:
            return max_new
        available = max(0, (context - prompt_tokens) // block) * block
        if available < 1:
            raise ValueError("request exceeds the context window: Clover block diffusion needs a complete "
                             f"{block}-token preview block after the prompt ({prompt_tokens} tokens), "
                             f"but the context is {context}; requests are never truncated")
        if not allow_clamp:
            raise ValueError("request exceeds the context window: Clover block diffusion rounds "
                             f"max_tokens ({max_new}) to a full preview of {preview} tokens; prompt "
                             f"({prompt_tokens}) + preview exceeds the context ({context}). "
                             f"Send max_tokens at most {available}, or enable fit_max_tokens")
        return available

    def allow_token_fit(self, req):
        # A request may opt in, but cannot disable a server-wide limit policy.
        return self.force_fit_max_tokens or self.fit_max_tokens or (req or {}).get("fit_max_tokens") is True

    def prepare(self, messages, tools, kwargs, max_new=None, force=None, req=None, cancel=None):
        """-> (ids, thinking, max_new). An omitted limit uses the configured default, bounded by remaining context.
        An explicit non-positive max_new means the rest of the context. `force`: without thinking the reply starts with it, so it ends the
        prompt; with thinking, Service.run writes it once the thinking is over."""
        # `cancel` (#1999): set when the client hangs up; the downloads, the wait for the turn and the encodes stop
        # between pictures and raise ClientGone
        self.drop_embeddings()
        self.embeddings.inkling_extra_tokens = 0
        self.clover_request_settings(req)
        kwargs = self.template_defaults(kwargs, req)
        default_limit = max_new is None or bool((req or {}).get("_tinystrata_default_max_tokens"))
        if max_new is None:
            max_new = self.default_max_tokens
        flexible_limit = default_limit or max_new <= 0 or self.allow_token_fit(req)
        self.embeddings.clover_limit_flexible = False
        # A paused encoder must reject tool results too, before any download
        # or the usual replacement of unreadable tool images with a note.
        images = images_of(messages)
        if images:
            if self.vision_paused_reason:
                raise ValueError(self.vision_off_reason())
            # Notes are specific to this request. A subsequent turn may be able to read the original image again.
            messages = [dict(m, content=list(m["content"])) if isinstance(m.get("content"), list) else m
                        for m in messages]
            self.embeddings.omitted_history_images = self._note_encoder_off_history(messages, cancel)
            fetched = self._note_unreadable_tool_images(messages, cancel)
            images = images_of(messages)  # a tool image may now be a note

        def render():
            ids = self.encode_prompt(messages, tools, kwargs)
            if force and kwargs.get("enable_thinking") is False:
                ids = ids + self.tok.encode(force, parse_special=True)
            return ids
        ids = render()
        self.embeddings.path = None
        self.embeddings.keys = None
        self.embeddings.pad = None
        self.embeddings.turn_at = None
        native_images = bool(images) and self.inkling_vision_available()
        inkling_images = []
        image_extra_tokens = 0
        with contextlib.ExitStack() as vision_files:
            if images:
                if not self.vision_available():
                    raise ValueError(self.vision_off_reason())
                encoded = self._read_prompt_images(messages, images, fetched, native_images, vision_files, cancel)
                if self.embeddings.omitted_history_images:
                    images = images_of(messages)
                    ids = render()
            turn_at = (self.prompt_turn_at(messages, tools, kwargs, ids)
                       if self.call_format != "inkling2" and (req or {}).get("strata_checkpoint") is not False else None)
            if not images:
                self.embeddings.turn_at = self.text_turn_at(turn_at)
                native_images = False
            elif native_images:
                pad = self.engine.info.get("image_pad")
                if type(pad) is not int or ids.count(pad) != len(images):
                    raise ValueError("the prompt and its images do not match")
                inkling_images = [data for data, _ in encoded]
                image_extra_tokens = sum(rows - 1 for _, rows in encoded)
            else:
                gemma = self.call_format == "gemma"
                mark = "<|image|>" if gemma else IMAGE_PAD
                def one(text):
                    values = self.tok.encode(text, parse_special=True)
                    if len(values) != 1:
                        raise ValueError(f"the model tokenizer has no image control token {text}")
                    return values[0]
                pad = one(mark)
                start = None if gemma else one(VISION_START)
                begin, end = ([one("<|image>")], [one("<image|>")]) if gemma else ([], [])
                # one <|image_pad|> per image -> one per image token.  Only the markers the template writes for an image
                # (right after <|vision_start|>) are images: the same text inside a message (an agent reading these docs,
                # #150) is kept as plain text, or it took an image's place and the counts no longer matched.
                literal = self.tok.encode(mark, parse_special=False)
                out, k = [], 0
                expanded_turn_at = None
                for j, t in enumerate(ids):
                    if j == turn_at:
                        # The checkpoint is a token boundary in the rendered
                        # history. Map it before inserting this source token's
                        # complete image span; never place it inside image rows.
                        expanded_turn_at = len(out)
                    if t == pad and (k < len(encoded) if start is None else j > 0 and ids[j - 1] == start):
                        # more pairs than images: text parts that cut both markers apart (the literal marks keep whole ones text)
                        if k == len(encoded):
                            raise ValueError("the prompt and its images do not match")
                        out += begin + [pad] * encoded[k][1] + end
                        k += 1
                    elif t == pad:
                        out += literal
                    else:
                        out.append(t)
                if k != len(encoded):
                    raise ValueError("the prompt and its images do not match")
                ids = out
                if expanded_turn_at is not None and 0 < expanded_turn_at < len(ids):
                    self.embeddings.turn_at = expanded_turn_at
            ctx = self.reported_ctx() if self.intel_context() else self.engine.max_context
            if ctx <= 0:
                if getattr(self.engine, "starting", False):   # #344: (re)starting, not a prompt that is too long
                    raise EngineStarting("the engine is starting (a minute or two); try again shortly")
                # a failed restart leaves max_context 0: check against the last known context, so the request reaches
                # run() - which starts the engine again - instead of failing with "exceeds the context (0)" forever
                ctx = 0 if self.intel_context() else getattr(self.engine, "known_ctx", 0)
                if ctx <= 0:
                    raise EngineStarting("the engine is starting (a minute or two); try again shortly")
            prompt_tokens = len(ids) + image_extra_tokens
            room = ctx - CTX_SLACK - prompt_tokens
            if room < 1:
                raise ValueError("request exceeds the context window: "
                                 f"prompt ({prompt_tokens} tokens) leaves no room to answer in the context "
                                 f"({ctx}); requests are never truncated")
            if max_new <= 0:
                max_new = room
            elif max_new > room:
                if not flexible_limit:
                    raise ValueError("request exceeds the context window: "
                                     f"入力 {prompt_tokens} トークンと最大出力 {max_new} トークンの合計が"
                                     f"上限 {ctx} トークンを超えています。max_tokens を {max(0, room)} 以下にしてください。"
                                     '出力上限を自動調整するには、モデル設定で "fit_max_tokens" を true にします。')
                max_new = max(1, room)          # --fit-max-tokens: a shorter completion beats a 400
            max_new = self.fit_clover_preview(len(ids), max_new, ctx, allow_clamp=flexible_limit, req=req)
            if native_images:
                self.embeddings.inkling_files, self.embeddings.inkling_paths = inkling_vision.stage(inkling_images)
                self.embeddings.inkling_extra_tokens = image_extra_tokens
            elif images:
                # The request's images in one file for GENI (~10 MB a picture), written once nothing above refuses the
                # request: one refused after it (the engine starting, no room) left it in the vision directory for good,
                # one more for every retry of a 503.  run() deletes it; drop_embeddings() if run() never starts.
                combined = combined_embeddings_path(self.vision.dir, sum(Path(p).stat().st_size for p, _ in encoded))
                self.embeddings.path = combined             # first, so a half-written one is found as well
                self.embeddings.pad = pad
                # #2228: each picture's key is its normalized bytes' hash (the encoder's file name), so the engine's
                # conversation cache matches a picture by what it is, not by its embedding floats: a picture encoded again
                # (an encoder restart, the cache's eviction) with other bits still matches its checkpoints
                self.embeddings.keys = [Path(p).stem[:16] for p, _ in encoded]
                write_temporary(combined, [p for p, _ in encoded])
        if req is not None and req.get("strata_prefix") is not None:
            req["strata_prefix"] = self.resolve_prefix(req["strata_prefix"], messages, tools, kwargs, ids, bool(images))
        self.embeddings.clover_limit_flexible = flexible_limit
        return ids, kwargs.get("enable_thinking", True) is not False, max_new

    PREFIX_END = "\u0001strata-prefix-end\u0001"          # marks where a message's shared part ends in the rendered prompt

    def resolve_prefix(self, spec, messages, tools, kwargs, ids, has_images=False) -> dict:
        """R1: `"strata_prefix"` marks the start of the prompt as a shared read-only prefix: a long document that many
        short questions follow.  Three ways to say where it ends: `{"messages": K}` (the first K messages), `{"message":
        I, "chars": N}` (the first N characters of message I's text: a document and its question in one message) or
        `{"tokens": N}`.  The engine reads the prompt in two parts there, keeps the checkpoint at the boundary pinned
        (never evicted) and does not park the branch it leaves, so N questions cost one prefix.  Returns
        {"tokens": N} (what the engine's `pin=N` takes: always a prefix of the prompt's ids, the tokenizer's merge across
        the boundary included), or {} when the prefix cannot be marked (said in the log: the request is never refused for
        it).  A malformed field is a 400."""
        keys = ("messages", "message", "chars", "tokens")
        if (not isinstance(spec, dict) or not spec or any(k not in keys for k in spec) or
                set(spec) not in ({"messages"}, {"tokens"}, {"message", "chars"})):
            raise ValueError('strata_prefix: {"messages": K} (the first K messages), {"message": I, "chars": N} (the first '
                             'N characters of message I) or {"tokens": N}')
        for k, v in spec.items():
            if not isinstance(v, int) or isinstance(v, bool) or v < (0 if k == "message" else 1):
                raise ValueError(f"strata_prefix.{k}: a whole number ({'0' if k == 'message' else '1'} or more)")
        if has_images:
            print("[strata] strata_prefix ignored: the request has images", flush=True)
            return {}
        what = ",".join(f"{k}={v}" for k, v in spec.items())

        def lcp(a, b):
            n = 0
            for x, y in zip(a, b):
                if x != y:
                    break
                n += 1
            return n

        def head_ids(msgs):
            """The ids the rendered `msgs` start with (a message's trailing marker cut at PREFIX_END when it is there)."""
            marked, marked_tools, changed = mark_think_literals(msgs, tools, self.literals)
            text = self._render_history(marked, marked_tools, kwargs)
            cut = text.find(self.PREFIX_END)
            if cut >= 0:
                text = text[:cut]
            if changed:
                text, plain = unmark_think_literals(text, self.literals)
                return self.tok.encode(text, parse_special=True, plain=plain)
            return self.tok.encode(text, parse_special=True)

        if "tokens" in spec:
            n = spec["tokens"]
        elif "messages" in spec:
            k = spec["messages"]
            if k >= len(messages):
                print(f"[strata] strata_prefix.messages={k} ignored: the request has {len(messages)} message(s) and the "
                      "prefix must leave at least the last one", flush=True)
                return {}
            head = head_ids(messages[:k])
            n = lcp(head, ids)
        else:
            i, chars = spec["message"], spec["chars"]
            text = messages[i].get("content") if 0 <= i < len(messages) else None
            if not isinstance(text, str) or chars > len(text):
                print(f"[strata] strata_prefix ignored: message {i} has no text of {chars} characters", flush=True)
                return {}
            cut = messages[:i] + [{**messages[i], "content": text[:chars] + self.PREFIX_END}]
            head = head_ids(cut)
            n = lcp(head, ids)
        if n < 1 or n >= len(ids) - 1:
            print(f"[strata] strata_prefix {what} ignored: it leaves no usable prefix of the {len(ids)}-token prompt "
                  f"(common start {n})", flush=True)
            return {}
        return {"tokens": n}

    def drop_embeddings(self) -> None:
        """Delete the combined image file prepare() wrote when no run() took it over (a run deletes its own as it
        ends): a request can end before its answer starts - its client gone, anything raised after prepare() - and
        then nothing else would.  The handler calls this when a request is done."""
        self.embeddings.omitted_history_images = 0
        path, self.embeddings.path = getattr(self.embeddings, "path", None), None
        if path is not None:
            Path(path).unlink(missing_ok=True)
        directory = getattr(self.embeddings, "inkling_files", None)
        self.embeddings.inkling_files = self.embeddings.inkling_paths = None
        if directory is not None:
            directory.cleanup()

    def _note(self, n, evs, st=None, rate=None):
        with self.status_lock:
            s = self.status if st is None else st
            s["generated"] = n
            now = time.time()
            samples = self.rate if rate is None else rate
            if s.get("first_token") is None:
                s["first_token"] = now
                samples.append((now, 0))
            note_rate_sample(samples, now, n)
            for ev in evs:
                if ev.kind == "reasoning":
                    s["phase"] = "thinking"
                elif ev.kind == "content":
                    s["phase"] = "answering"
                elif ev.kind == "tool_start":
                    s["phase"], s["tool"] = f"writing a tool call: {ev.call.name}", ev.call.name
                elif ev.kind == "tool_call":
                    s["phase"] = "tool call complete"
                s["tail"] = ((s.get("tail") or "") + (ev.text or ""))[-600:]

    def _progress(self, last_print, every=1.0, st=None):
        """A progress line in the server window every `every` seconds while a request runs."""
        now = time.time()
        if now - last_print < every:
            return last_print
        with self.status_lock:
            s = dict(self.status if st is None else st)
        el = now - s.get("started", now)
        if s.get("first_token") is None:
            pr = getattr(self.engine, "progress", None)   # (position reached, prompt tokens): a reused prefix counts
            done = f"{pr[0]:,} of {pr[1]:,}" if pr and pr[1] else f"{s.get('prompt_tokens', 0):,}"   # as read (#29)
            print(f"[strata] reading the prompt: {done} tokens, {el:.0f} s so far", flush=True)
        else:
            rate = s["generated"] / max(1e-6, now - s["first_token"])
            # #984: while a thinking budget applies, the thinking line shows it, not the request's max_tokens
            limit = (f"budget {s['thinking_budget']} (max {s.get('max_tokens')})"
                     if s["phase"] == "thinking" and s.get("thinking_budget") else f"max {s.get('max_tokens')}")
            print(f"[strata] {s['phase']}: {s['generated']} of {limit} tokens, {rate:.1f} tok/s, "
                  f"{el:.0f} s", flush=True)
        return now

    def run(self, ids, thinking, tools, max_new, sampling, cancel, force=None) -> Iterator[tuple[str, object]]:
        """The request's events (see _run); with "prevent_sleep" in the config, the PC stays awake while it runs or waits."""
        ka = self.keep_awake
        if ka is not None:
            ka.acquire()
        try:
            yield from self._run(ids, thinking, tools, max_new, sampling, cancel, force)
        finally:
            if ka is not None:
                ka.release()

    def _run(self, ids, thinking, tools, max_new, sampling, cancel, force=None) -> Iterator[tuple[str, object]]:
        """Yields ("event", Event) as text arrives, then ("done", {"finish": .., "completion_tokens": ..}).
        `force` (forced_call): the opening of the call the reply must make - see prepare()."""
        defaults = dict(self.sampling_defaults)
        if self.model == qwen4.MODEL and not thinking:
            defaults = {**qwen4.DIRECT_SAMPLING, **{k: v for k, v in defaults.items()
                                                   if v != qwen4.THINKING_SAMPLING.get(k)}}
        defaults.update(self.shared)
        if defaults:                   # the request's own fields win (explicit 0 stays greedy)
            req_values = {k: v for k, v in (sampling or {}).items() if v is not None}
            sampling = {**defaults, **req_values}
        sampling = self.clover_request_sampling(sampling)
        # A caller cannot choose the engine's checkpoint position. prepare()
        # calculated this request's literal-safe token boundary on this thread.
        sampling = {k: v for k, v in (sampling or {}).items() if k != "_tinystrata_turn_at"}
        turn_at = getattr(self.embeddings, "turn_at", None)
        self.embeddings.turn_at = None
        flexible_clover_limit = self.allow_token_fit(sampling) or bool(getattr(self.embeddings, "clover_limit_flexible", False))
        self.embeddings.clover_limit_flexible = False
        if isinstance(turn_at, int) and not isinstance(turn_at, bool) and 0 < turn_at < len(ids):
            sampling["_tinystrata_turn_at"] = turn_at
        # #123: read after the merge, so a budget shared through POST /settings is seen like the other keys
        budget = self.reasoning_budget(sampling) if thinking else None
        think_end = "<channel|>" if self.call_format == "gemma" else THINK_END
        reasoning_close = "\n<channel|>" if self.call_format == "gemma" else REASONING_CLOSE
        reasoning_wrap = REASONING_WRAP_UP.replace(THINK_END, think_end)
        if self.call_format == "inkling2":
            from serve import inkling_dialect
            think_end = reasoning_close = inkling_dialect.END_MSG
            reasoning_wrap = inkling_dialect.REASONING_WRAP_UP
        elif self.model == qwen4.MODEL:
            # Qwen4 places the answer immediately after the closing thought tag.
            reasoning_close = THINK_END
            # The next turn renders trimmed reasoning and content on either side
            # of the tag. Extra newlines break prefix reuse after a budget stop.
            reasoning_wrap = QWEN4_REASONING_WRAP_UP
        # A leading newline also prevents Qwen4's bare close from looking like a quoted tag
        # when the last generated character was a quote or a backtick.
        budget_close = "\n" + reasoning_close if reasoning_close == THINK_END else reasoning_close
        budget_wrap, answer_reserve = reasoning_wrap, 0
        # Qwen4 can answer with an XML example even when the client offered no tools (Basalt #3353).
        # Use the effective list, including MCP tools. A declared name needs no parameter schema.
        qwen4_xml = self.model == qwen4.MODEL and self.call_format == "function"
        allow_tool_calls = tool_choice_of(sampling.get("tool_choice"))[0] != "none" and (not qwen4_xml or bool(tools))
        if not allow_tool_calls:
            tools = None
        qwen4_end_id = getattr(self.tok, "special_tokens", {}).get(CALL_END) if qwen4_xml and tools else None
        repair_tool_tail = (self.call_format == "function" and bool(tools) and not force
                            and not getattr(self.embeddings, "path", None))
        parser = InklingOutputParser(tools) if self.call_format == "inkling2" else OutputParser(thinking=thinking, tools=tools, stream_tools=True, recover=self.tool_call_recovery,
                              call_format=self.call_format, repair_tail=repair_tool_tail, allow_tool_calls=allow_tool_calls,
                              qwen4_end_id=qwen4_end_id,
                              opened=(self.call_format == "gemma" and
                                      self.tok.decode(ids[-32:]).endswith("<|channel>thought\n")))
        detok, n, finish = Detokenizer(self.tok), 0, "length"
        if self.call_format == "inkling2":
            special_ids = set(getattr(self.tok, "special_tokens", {}).values())

        def parse_piece(token, piece, *, injected_close=False):
            if self.call_format == "inkling2":
                return parser.feed_token(piece, token in special_ids)
            return parser.feed(piece, injected_close=injected_close, token_id=token)
        run_tok, run_len, repeated = None, 0, False     # #606: the current run of one repeated token
        thinking_n = 0                                  # tokens written while thinking (Responses' reasoning_tokens)
        stop_list = stop_strings(sampling)
        stops = StopMatcher(stop_list) if stop_list else None
        tool_sent, tool_tail_retried, retried_output = False, False, False
        abandoned_tail = ""

        def cut(evs):
            """The events with the answer's text cut at a stop string (OpenAI stop, Anthropic stop_sequences)."""
            nonlocal tool_sent, retried_output
            if stops is not None:
                out = []
                for ev in evs:
                    if stops.hit is not None:
                        break                               # nothing after the stop string is sent
                    if ev.kind == "content":
                        text = stops.push(ev.text or "")
                        if text:
                            out.append(Event("content", text))
                        continue
                    held = stops.flush()                    # a stop string does not run across a tool call or thinking
                    if held:
                        out.append(Event("content", held))
                    out.append(ev)
                evs = out
            if repair_tool_tail:
                tool_sent |= any(ev.kind in ("tool_start", "tool_call") for ev in evs)
                if tool_tail_retried:
                    retried_output |= tool_sent or any(ev.kind == "content" and ev.text for ev in evs)
            return evs
        opening = []                                    # without thinking the prompt ends with the forced opening:
        if force and not thinking:                      # the parser reads it as if the model had written it
            opening, force = parser.feed(force), None
        tail = ""                                       # the last characters written (the newlines before a call)
        answered, close_retried = False, False          # #1053: content or a call came out; the thinking was closed
        nf_retried = False                              # #879: the request was sent again after non-finite logits
        timings, before = None, None                    # this request's timings; the engine's `last` before it
        recovery_count, reasoning_text, repeat_coverage = 0, "", 0.0
        looped, next_loop_check = False, LOOP_CHECK_EVERY       # #728: reasoning that repeats whole passages
        raw_ids = []                                    # every generated id (STRATA_DEBUG: dump raw model text)
        emb, self.embeddings.path = getattr(self.embeddings, "path", None), None   # this run's to delete now
        inkling_files = getattr(self.embeddings, "inkling_files", None)
        if inkling_files is not None:
            sampling["_tinystrata_inkling_images"] = self.embeddings.inkling_paths
            self.embeddings.inkling_files = self.embeddings.inkling_paths = None
        prompt_size = self.prompt_size(ids)
        img_keys, self.embeddings.keys = getattr(self.embeddings, "keys", None), None
        image_pad, self.embeddings.pad = getattr(self.embeddings, "pad", None), None
        if emb and self.call_format == "gemma" and image_pad is not None:
            sampling = {**(sampling or {}), "image_pad": image_pad}
        if emb and img_keys:
            sampling = {**(sampling or {}), "strata_img_keys": img_keys}   # #2228: sent beside the embeddings file
        # Only a DONE line replaces engine.last, so a request that died, errored or was disconnected must not have
        # the PREVIOUS request's decode figures recorded as its own: each pass keeps its own DONE (a segment) if
        # one arrived.  A reasoning-budget continuation is another native generation, not another API request,
        # so the generated reasoning must not become this request's cached input (#615).
        segments = []
        # #465: with "parallel" (the engine's batch slots) requests run at once: each keeps its own status and rate
        # window (self.status says busy while any runs); one at a time they are self.status / self.rate, as before
        par = bool(getattr(self.engine, "batch", 0))
        st = {} if par else self.status
        rate = collections.deque(maxlen=RATE_SAMPLES) if par else self.rate
        live_stats = LiveStreamStats() if sampling.get("return_live_stats") is True else None
        with self.status_lock:
            self.status["queued"] += 1
        try:
            # --batch: the engine runs several requests at once (StrataEngine.generate_batched orders them)
            turn = contextlib.ExitStack()
            try:
                # Parallel requests only need the FIFO while restarting a stopped worker.
                needs_turn = not par or not self.loaded() or self._vision_down()
                # #1619: a request waiting for the single turn sends a keep-alive every QUEUE_BEAT_S, so a client with
                # a stream idle timeout does not abort a healthy queued request (and its retry read the prompt again);
                # a client that left while queued gives its place up instead of taking the turn only to cancel there
                while needs_turn and not cancel.is_set():
                    if self.fifo.acquire(timeout=QUEUE_BEAT_S):
                        turn.callback(self.fifo.release)
                        break
                    if not cancel.is_set():
                        yield "ping", None
            except BaseException:                    # the consumer closed us at a ping: no longer queued
                with self.status_lock:
                    self.status["queued"] -= 1
                raise
            if cancel.is_set():                       # cancellation can race a successful acquire
                turn.close()
                with self.status_lock:
                    self.status["queued"] -= 1
                if live_stats is not None:
                    yield "stats", live_stats.snapshot(force=True, done=True)
                yield "done", {"finish": "cancel", "completion_tokens": 0, "reused": 0, "timings": None,
                               "reasoning_tokens": 0, "reasoning_recoveries": 0}
                return
            with turn:
                try:
                    with self.status_lock:
                        if not par:
                            self.status["queued"] -= 1
                    # issue #27: it died in an earlier request (or was unloaded) - start it again instead of failing
                    # (parallel requests do not hold the fifo: one of them starts it, the others wait for that).
                    # #1603: a parallel request stays counted as queued until it is registered as running below -
                    # waiting here for the fifo (an image encode) left it neither - and one on a
                    # loaded engine has nothing to start, so it does not wait for the fifo at all
                    try:
                        if needs_turn:
                            self.ensure_loaded()
                            if par:
                                turn.close()
                        # Recheck the engine's actual READY context after a reload
                        # before sending any ids to the native process.
                        if getattr(self.engine, "context_auto", False):
                            ctx = self.engine.max_context
                            room = ctx - CTX_SLACK - prompt_size
                            can_fit = self.allow_token_fit(sampling) or (
                                self.clover_preview_block(sampling) is not None and flexible_clover_limit)
                            if room < 1 or (max_new > room and not can_fit):
                                raise ValueError("request exceeds the context window after automatic environment "
                                                 f"selection: prompt ({prompt_size} tokens) + max tokens ({max_new}) "
                                                 f"exceeds the context ({ctx}); requests are never truncated")
                            max_new = min(max_new, room)
                            max_new = self.fit_clover_preview(len(ids), max_new, ctx, allow_clamp=can_fit, req=sampling)
                        if budget and max_new > 0:
                            # Count the dialect's closing text and any forced tool opening against thinking,
                            # so the answer keeps its reserve even after a context clamp.
                            answer_reserve = min(max(ANSWER_RESERVE_MIN, max_new // 4), max_new // 2)
                            thinking_room = max_new - answer_reserve
                            suffix = force or ""
                            closing_cost = len(self.tok.encode(budget_wrap + suffix, parse_special=True))
                            if closing_cost >= thinking_room:
                                budget_wrap = budget_close
                                closing_cost = len(self.tok.encode(budget_wrap + suffix, parse_special=True))
                            limit = max(1, thinking_room - closing_cost)
                            if budget > limit:
                                print(f"[strata] thinking capped at {limit} of max_tokens {max_new} to leave room for "
                                      f"the answer (budget {budget})", flush=True)
                                budget = limit
                    except BaseException:
                        if par:
                            with self.status_lock:
                                self.status["queued"] -= 1
                        raise
                    with self.status_lock:
                        if par:
                            self.status["queued"] -= 1
                        st.update(busy=True, phase="reading the prompt", prompt_tokens=prompt_size,
                                  generated=0, started=time.time(), first_token=None, tool=None, tail="",
                                  max_tokens=max_new, reasoning_recoveries=0, thinking_budget=budget)
                        if par:
                            self.live_reqs[id(st)] = (st, rate)
                            self.status.update(st)
                        self.last_request_at = time.time()
                        rate.clear()                    # the previous request's samples must not leak into this one
                    before = getattr(self.engine, "last", None)
                    last_print = time.time()
                    if live_stats is not None:
                        yield "stats", live_stats.snapshot(force=True)
                    prompt, thought = ids, 0            # thought: the reasoning tokens so far (the budget's count)
                    inkling_begin = inkling_end = None
                    if (budget and self.call_format == "inkling2" and not par
                            and getattr(self.engine, "inkling_hold", False) is True):
                        channels = getattr(self.tok, "special_tokens", {})
                        inkling_begin = channels.get(inkling_dialect.CONTENT_THINK)
                        inkling_end = channels.get(think_end)
                    for ev in opening:
                        yield "event", ev
                    while True:
                        segment_before = getattr(self.engine, "last", None)
                        segments_before = len(segments)     # (#879: a pass sent again leaves no segment)
                        hold = None
                        if inkling_end is not None and inkling_begin is not None and budget:
                            hold = (max(1, budget - thought), inkling_end,
                                    None if parser.state == "reasoning" else inkling_begin)
                        leg_sampling = {**sampling, _INKLING_HOLD: hold} if hold else sampling
                        gen = self.engine.generate(prompt, max_new - n, leg_sampling, cancel, embeddings=emb) if emb \
                            else self.engine.generate(prompt, max_new - n, leg_sampling, cancel)
                        recover_prompt = None
                        seg, wrap, leaving = [], False, False   # this pass's tokens; the budget is reached; closed
                        nonfinite = False               # #879: the engine ended this pass on non-finite logits
                        opens = False                   # the thinking is over: write the forced call's opening
                        try:
                            # A value the frontend holds back (a tool call's array or object argument is sent
                            # whole, once complete) can keep the stream silent for minutes while tokens are
                            # generated; a client's idle timeout then ends the request.  Send the same keep-alive
                            # the engine's heartbeat sends when nothing has gone out for KEEPALIVE_S.
                            last_out = time.perf_counter()
                            for t in gen:
                                if t is None:               # heartbeat while the engine is quiet
                                    last_print = self._progress(last_print, st=st)
                                    last_out = time.perf_counter()
                                    if live_stats is not None:
                                        snapshot = live_stats.snapshot()
                                        if snapshot is not None:
                                            yield "stats", snapshot
                                    yield "ping", None
                                    continue
                                n += 1
                                if live_stats is not None:
                                    first_observation = live_stats.first is None
                                    live_stats.observe(n)
                                    snapshot = live_stats.snapshot(force=first_observation)
                                    if snapshot is not None:
                                        yield "stats", snapshot
                                if t in self.stop_ids:
                                    if force and parser.state == "reasoning" and parser.buf == think_end:
                                        opens = True    # #537: the held </think> was the end: the call opens there
                                        break
                                    finish = "stop"
                                    raw_ids.append(t)
                                    break
                                raw_ids.append(t)
                                seg.append(t)
                                thinking_n += parser.state in ("reasoning", "rcall")
                                run_len = run_len + 1 if t == run_tok else 1
                                run_tok = t
                                if self.repeat_stop_tokens and run_len >= self.repeat_stop_tokens:
                                    repeated = True     # #606: a degenerate output, not an answer: end it here
                                    break
                                piece = detok.push(t)
                                tail = (tail + piece)[-2:]
                                evs = cut(parse_piece(t, piece))
                                self._note(n, evs, st, rate)
                                last_print = self._progress(last_print, st=st)
                                for ev in evs:
                                    if self.reasoning_loop_recovery and ev.kind == "reasoning":
                                        reasoning_text += ev.text or ""
                                    if ev.kind in ("content", "tool_start", "tool_call"):
                                        answered = True
                                    yield "event", ev
                                if evs:
                                    last_out = time.perf_counter()
                                elif time.perf_counter() - last_out >= KEEPALIVE_S:
                                    last_out = time.perf_counter()
                                    yield "ping", None
                                if stops is not None and stops.hit is not None:
                                    finish = "stop"         # gen.close() below STOPs the engine, as for a stop token
                                    break
                                if (self.reasoning_loop_recovery and not recovery_count and parser.state == "reasoning"
                                        and n >= next_loop_check and not parser.buf and not parser.pending
                                        and not detok.pending()):
                                    next_loop_check = n + LOOP_CHECK_EVERY
                                    repeat_coverage = reasoning_repeat_coverage(reasoning_text)
                                    if repeat_coverage >= LOOP_COVERAGE:
                                        if self.reasoning_loop_recovery == "stop":
                                            looped = True        # #728: end the reply here, as for a repeated token
                                            break
                                        if not emb and inkling_files is None and self.call_format != "gemma":
                                            if self.model == qwen4.MODEL:
                                                recover_prompt = qwen4_recovery_prompt(
                                                    self.tok, ids, raw_ids, effort_end=self.effort_end)
                                            else:
                                                recover_prompt = focused_recovery_prompt(self.tok, ids, raw_ids)
                                            if recover_prompt is not None:
                                                break
                                if budget and parser.state == "reasoning":
                                    thought += 1
                                    # at a clean point: no tag held back, no character split across tokens
                                    if thought >= budget and not parser.buf and not detok.pending():
                                        wrap = True
                                        if hold and inkling_end not in seg:
                                            continue    # read DONE hold instead of cancelling a finished pass
                                        break
                                if force:
                                    if any(ev.kind in ("tool_start", "tool_call") for ev in evs):
                                        force = None    # the model is writing a call of its own
                                    elif parser.state == "content" and not parser.buf and not detok.pending():
                                        opens = True
                                        break
                        except EngineNonFinite:
                            nonfinite = True
                        except EngineDied as e:
                            finish = "error"
                            self._say_died(e)
                            raise
                        except ValueError as e:             # the engine's ERR line (it may have ended after it)
                            finish = "error"
                            print(f"[strata] the engine reported an error: {e}", flush=True)
                            raise
                        except GeneratorExit:               # the client went away: an engine that never acknowledges
                            leaving = True                  # the STOP below is ended, but no error replaces this
                            raise
                        finally:
                            try:
                                gen.close()             # STOP+drain to THIS request's DONE while still holding the
                                #                         fifo, so a stop-token break can't leave the shared engine
                                #                         queue mid-drain for the next request to read as its own DONE
                            except EngineSilent as e:   # #481: the STOP was never acknowledged: the engine is ended
                                finish = "error"
                                self._say_died(e)
                                if not leaving and not cancel.is_set():
                                    raise
                            segment_done = getattr(self.engine, "last", None)
                            if segment_done is not None and segment_done is not segment_before:
                                segments.append(dict(segment_done))
                        if nonfinite and not cancel.is_set():
                            # #879: the engine emitted none of the poisoned window's tokens and reads its next prompt
                            # from token 0.  Nothing sent yet: the same request once more, unseen by the client
                            if n == 0 and not nf_retried:
                                nf_retried = True
                                # the retry reads from token 0: its DONE, not this one's, says what was reused
                                del segments[segments_before:]
                                print("[strata] the engine's logits became non-finite before the first token (#879); it "
                                      "dropped its cached state: sending the request again once", flush=True)
                                continue
                            if n == 0:
                                finish = "error"
                                print("[strata] the engine's logits became non-finite again on the retry (#879): the "
                                      "request ends with an error", flush=True)
                                raise EngineNonFinite("the model's output became non-finite (NaN) twice in a row "
                                                      "(#879); the engine has dropped its cached state - send the "
                                                      "request again")
                            print(f"[strata] the engine's logits became non-finite after {n} tokens (#879): the reply "
                                  "ends here as \"length\"; the engine dropped its cached state, so the next request "
                                  "reads its prompt from the start", flush=True)
                            finish = "length"
                            break
                        if recover_prompt is not None and not cancel.is_set() and n < max_new:
                            recovery_count += 1
                            # Only the two settings that keep the same words coming are raised (temperature to at
                            # least 1.0, presence penalty to at least 1.5): a client's top_p and top_k are never
                            # touched, and its own request dict is copied, not changed.
                            want = (max(1.0, float((sampling or {}).get("temperature") or 0)),
                                    max(1.5, float((sampling or {}).get("presence_penalty") or 0)))
                            if want != tuple(float((sampling or {}).get(k) or 0)
                                             for k in ("temperature", "presence_penalty")):
                                sampling = {**(sampling or {}), "temperature": want[0], "presence_penalty": want[1]}
                            # A shorter leading directive also moves the user-turn checkpoint.
                            if self.model == qwen4.MODEL and not self.effort_end and "_tinystrata_turn_at" in sampling:
                                sampling["_tinystrata_turn_at"] += len(recover_prompt) - len(ids) - len(raw_ids)
                            prompt = recover_prompt
                            with self.status_lock:
                                st["reasoning_recoveries"] = recovery_count
                            print(f"[strata] repeated reasoning detected at {n} tokens "
                                  f"(coverage={repeat_coverage:.3f}); resuming the same output with the low-effort "
                                  "instruction (reasoning_loop_recovery)", flush=True)
                            continue
                        if (self.reasoning_close_retry and thinking and finish == "stop" and not close_retried
                                and not answered and not wrap and not opens and parser.state == "reasoning"
                                and parser.buf != think_end
                                and (stops is None or stops.hit is None) and not cancel.is_set()):
                            # #1053: the model wrote its reasoning and stopped before </think>: the client would get
                            # an empty answer.  Close the thinking once and let it answer.
                            close_retried = True
                            extra = self.tok.encode(reasoning_close, parse_special=True)
                            if max_new - n - len(extra) >= 1:
                                print("[strata] the reply ended inside its thinking with no answer: closing the "
                                      "thinking once and continuing (reasoning_close_retry)", flush=True)
                                for t in extra:
                                    n += 1
                                    raw_ids.append(t)
                                    thinking_n += parser.state in ("reasoning", "rcall")
                                    evs = cut(parse_piece(t, detok.push(t), injected_close=True))
                                    self._note(n, evs, st, rate)
                                    for ev in evs:
                                        yield "event", ev
                                prompt = prompt + seg + extra
                                finish = "length"
                                continue
                        if (repair_tool_tail and not tool_tail_retried and not tool_sent and finish == "stop"
                                and not (wrap or opens or nonfinite or cancel.is_set() or detok.pending())
                                and (stops is None or stops.hit is None)):
                            dead = parser.unread_tool_tail()
                            if stops is not None and any(s in stops.held + dead for s in stop_list):
                                dead = ""    # the original tail includes the client's explicit stop
                            retry = tool_tail_recovery_prompt(self.tok, prompt, seg, dead) if dead else None
                            if retry is not None:
                                remaining = min(max_new - n, self.engine.max_context - CTX_SLACK - len(retry))
                                if remaining >= 16:
                                    tool_tail_retried, abandoned_tail = True, dead
                                    parser = OutputParser(thinking=False, tools=tools, stream_tools=True,
                                                          recover=self.tool_call_recovery, repair_tail=True,
                                                          qwen4_end_id=qwen4_end_id)
                                    prompt, finish, tail = retry, "length", ""
                                    max_new = n + remaining
                                    print("[strata] unreadable terminal tool markup: continuing the answer once",
                                          flush=True)
                                    continue
                        # A hold can land in a split UTF-8 character. Complete it from the
                        # live prefix one token at a time, then close the channel.
                        if (hold and not (wrap or opens or repeated or looped or cancel.is_set())
                                and finish == "length" and seg and n < max_new
                                and segment_done is not segment_before and (segment_done or {}).get("finish") == "hold"):
                            prompt = prompt + seg
                            continue
                        if not (wrap or opens) or cancel.is_set():
                            break
                        # #123: the thinking reached reasoning_budget_tokens.  Close it the way the model would (a
                        # short wrap-up and </think>) and let it answer: the next pass's prompt is this one plus what
                        # was generated plus the wrap-up, so the engine continues from the prefix it already holds.
                        # A forced call (tool_choice) is opened the same way: after the wrap-up, or where the
                        # thinking ended, after the blank line the template puts before a call.
                        if wrap:
                            budget = st["thinking_budget"] = None
                            text = budget_wrap + (force or "")
                        elif self.call_format == "inkling2":
                            text = force
                        else:
                            text = "\n" * (2 - (len(tail) - len(tail.rstrip("\n")))) + force
                        extra = self.tok.encode(text, parse_special=True)
                        if wrap and budget_wrap != budget_close and max_new - n - len(extra) < answer_reserve:
                            # A partial tag or UTF-8 sequence can delay reaching a clean stopping point.
                            extra = self.tok.encode(budget_close + (force or ""), parse_special=True)
                        force = None
                        if max_new - n - len(extra) < 1:
                            break                       # no room left to answer: "length", as without a budget
                        if wrap:
                            print(f"[strata] thinking budget reached ({thought} tokens): wrapping up the thinking",
                                  flush=True)
                        for t in extra:
                            n += 1
                            raw_ids.append(t)
                            thinking_n += parser.state in ("reasoning", "rcall")
                            evs = cut(parse_piece(t, detok.push(t), injected_close=wrap))
                            self._note(n, evs, st, rate)
                            for ev in evs:
                                yield "event", ev
                        if stops is not None and stops.hit is not None:
                            finish = "stop"
                            break
                        prompt = prompt + seg + extra
                    if cancel.is_set():
                        finish = "cancel"
                    elif looped:
                        print_diagnostic(f"[strata] 思考の繰り返しを検出したため、{n} トークンで生成を終了しました"
                                         f'（coverage={repeat_coverage:.3f}、length、reasoning_loop_recovery="stop"）。')
                    elif repeated:
                        print_diagnostic(f"[strata] 同じトークン（{self.tok.decode([run_tok])!r}）が {run_len} 回連続したため"
                                         "生成を終了しました（length、repeat_stop_tokens）。短い入力で再試行してください。")
                except GeneratorExit:                   # the client disconnected mid-stream
                    finish = "disconnect"
                    raise
                finally:
                    # #266: settle this request's status, history and totals while still holding the fifo: once
                    # it is released the next request sets its own status, which this must not record or clear
                    with self.status_lock:
                        if st.get("busy"):
                            last = request_stats(segments)          # only this request's own DONEs count
                            started = st.get("started", time.time())
                            hit_rate = round(last["hits"] / last["lookups"], 3) if last.get("lookups") else None
                            # The PCIe share is separate from the VRAM cache hit rate.
                            routed = (last.get("lookups") or 0) + (last.get("offloaded") or 0)
                            pcie_share = round(last["offloaded"] / routed, 3) \
                                if last.get("offloaded") is not None and routed else None
                            seen = prompt_tokens_seen(prompt_size, last)   # #471: less when cancelled mid-read
                            self.history.append({
                                "time": started, "duration_s": round(time.time() - started, 1), "finish": finish,
                                "prompt_tokens": seen, "reused": last.get("reused"), "output_tokens": n,
                                # the request's whole prompt, and the tokens read of it (None: an older engine)
                                "prompt_total": prompt_size, "prompt_read": last.get("prompt_read"),
                                "reasoning_recoveries": recovery_count,
                                "reasoning_repeat_coverage": round(repeat_coverage, 3),
                                "engine_generated": last.get("generated"),
                                "prompt_ms": last.get("prompt_ms"), "decode_ms": last.get("decode_ms"),
                                "decode_tok_s": round(last["generated"] / (last["decode_ms"] / 1000), 1)
                                if n and last.get("generated") and last.get("decode_ms") else None,
                                "hit_rate": hit_rate, "pcie_share": pcie_share, "ram_blobs": last.get("ram_blobs"),
                                "file_blobs": last.get("file_blobs"), "file_mb": last.get("file_mb"),
                                # #457: the speculative drafts from the DONE line (None: the engine did not say)
                                "drafts_offered": last.get("drafts_offered"),
                                "drafts_accepted": last.get("drafts_accepted")})
                            t = self.totals
                            t["requests"] += 1
                            t["prompt_tokens"] += seen
                            t["reused"] += last.get("reused") or 0
                            t["output_tokens"] += n
                            t["prompt_ms"] += last.get("prompt_ms") or 0.0
                            t["decode_ms"] += last.get("decode_ms") or 0.0
                            t["drafts_offered"] += last.get("drafts_offered") or 0
                            t["drafts_accepted"] += last.get("drafts_accepted") or 0
                            ft0 = st.get("first_token")             # this request's own (#465: one per request)
                            self.latencies.observe(ft0 - started if ft0 else None, n,
                                                   (last.get("decode_ms") or 0.0) / 1000, time.time() - started)
                            fresh = getattr(self.engine, "last", None)
                            if fresh is not None and fresh is not before:      # the engine's clock for THIS request
                                timings = request_timings(seen, n, last)
                                self.last_timings = dict(timings, at=int(time.time())) if timings else None
                            self.last_request_at = time.time()
                            now = time.time()
                            el = now - st.get("started", now)
                            ft = st.get("first_token")
                            rate = n / max(1e-6, now - ft) if ft else 0.0
                            hit_msg = f", expert cache {hit_rate*100:.1f}% hit" if hit_rate is not None else ""
                            if hit_msg and pcie_share:
                                hit_msg += f" (+{pcie_share*100:.1f}% of the routed experts over PCIe)"
                            print(f"[strata] done: {n} tokens in {el:.0f} s ({rate:.1f} tok/s) "
                                  f"({finish}, cancel={cancel.is_set()}){hit_msg}", flush=True)
                            if finish == "length" and parser.state in ("reasoning", "rcall"):   # #530
                                print_diagnostic("[strata] 思考中に出力上限に達したため、回答本文がありません。"
                                                 "リクエストまたはモデル設定の reasoning_budget_tokens を小さくし、"
                                                 "回答に使うトークン数を確保してください。")
                            if os.environ.get("STRATA_DEBUG") and raw_ids:
                                print(f"[strata] raw: {self.tok.decode(raw_ids)!r}", flush=True)
                        st["busy"] = False
                        st.pop("tail", None)                     # #212: the answer's end is not kept once it is done
                        st.pop("tool", None)
                        if par:
                            self.live_reqs.pop(id(st), None)
                            if self.live_reqs:              # the newest request still running
                                self.status.update(list(self.live_reqs.values())[-1][0])
                            else:
                                self.status.update(busy=False)
                                self.status.pop("tail", None)
                                self.status.pop("tool", None)
        finally:
            if emb:
                Path(emb).unlink(missing_ok=True)
            if inkling_files is not None:
                inkling_files.cleanup()
        if qwen4_end_id is not None and finish == "stop":
            # An explicit stop inside the held text still cuts it at the requested position.
            if not stops or not any(s in stops.held + parser.buf for s in stop_list):
                parser.discard_orphan_tail()
        for ev in cut(parser.finish(finish)):
            yield "event", ev
        if abandoned_tail and not retried_output and finish == "stop" and not (stops and stops.hit is not None):
            yield from (("event", ev) for ev in cut([Event("content", abandoned_tail)]))
        if parser.rescued or parser.refused:
            self.totals["tool_calls_from_reasoning"] = self.totals.get("tool_calls_from_reasoning", 0) + parser.rescued
            print(f"[strata] tool calls inside the thinking: {parser.rescued} read as calls, {parser.refused} kept as "
                  f"reasoning (quoted, or the turn did not end on a stop)", flush=True)
        if stops is not None and stops.hit is None and stops.held:
            yield "event", Event("content", stops.flush())     # the held tail was not a stop string after all
        done = {"finish": finish, "completion_tokens": n, "reused": (timings or {}).get("cache_n", 0),
                "timings": timings, "reasoning_tokens": thinking_n,
                "reasoning_recoveries": recovery_count}
        if stops is not None and stops.hit is not None:
            done["stop_sequence"] = stops.hit
            if finish == "length":
                # The parser may flush the stop string only after the last token.
                done["finish"] = "stop"
        if live_stats is not None:
            live_stats.observe(n)
            yield "stats", live_stats.snapshot(force=True, done=True)
        yield "done", done


def prompt_tokens_seen(prompt_tokens: int, last: dict) -> int:
    """#471: the prompt tokens a request got through - all of them, unless the engine's DONE line says a cancel stopped
    its prompt read part-way (then the reused ones plus those read).  /metrics' history and totals count these, so a
    cancelled read is neither recorded as the whole prompt nor given a rate from tokens it never read.  An engine
    before 0.1.36 does not say (no `prompt_read`): the whole prompt, as before."""
    read = last.get("prompt_read")
    if read is None or last.get("finish") != "cancel":
        return prompt_tokens
    return min(prompt_tokens, int(last.get("reused") or 0) + int(read))


def carry_leg(carry: dict, leg: dict) -> None:
    """#1869: a request that decoded in a batch slot and went back to the solo path ends with the solo path's DONE, which
    replaces the engine's figures: keep the slot leg's decode time, tokens and prompt figures to add to it."""
    carry["decode_ms"] = carry.get("decode_ms", 0.0) + float(leg.get("decode_ms") or 0.0)
    carry["generated"] = carry.get("generated", 0) + int(leg.get("generated") or 0)
    carry.setdefault("prompt_ms", float(leg.get("prompt_ms") or 0.0))
    if leg.get("prompt_read") is not None:
        carry.setdefault("prompt_read", int(leg["prompt_read"]))


def add_carry(carry: dict, last: dict) -> dict:
    """The request's totals: the earlier legs' decode time and tokens plus the final one's; the prompt figures of the leg
    that read the prompt (the solo continuation reads next to nothing)."""
    out = {**last, "decode_ms": float(last.get("decode_ms") or 0.0) + carry.get("decode_ms", 0.0),
           "generated": int(last.get("generated") or 0) + carry.get("generated", 0),
           "prompt_ms": max(float(last.get("prompt_ms") or 0.0), carry.get("prompt_ms", 0.0))}
    if "prompt_read" in carry:
        out["prompt_read"] = carry["prompt_read"]
    return out


def request_timings(prompt_tokens: int, generated: int, last: dict) -> dict | None:
    """One request's `timings` in llama.cpp's names (what its clients show as speed), from the engine's own clock
    (StrataEngine.last): prompt_n is what was read, cache_n what the conversation cache already held.  None when the
    engine keeps no clock (MockEngine)."""
    if last.get("prompt_ms") is None:
        return None
    cache_n = int(last.get("reused") or 0)
    if last.get("prompt_read") is not None and last.get("finish") != "cancel":
        # #1870: the engine says how many prompt tokens it read: the slot's own session may have held the rest
        # (not the conversation cache), so the rate is not made of tokens it never read
        cache_n = max(cache_n, max(0, prompt_tokens - int(last["prompt_read"])))
    prompt_n, prompt_ms, decode_ms = max(0, prompt_tokens - cache_n), float(last["prompt_ms"]), float(last.get("decode_ms") or 0)
    decoded = int(last.get("generated") or generated)          # the engine's count gives its rate, as /metrics does
    return {"cache_n": cache_n, "prompt_n": prompt_n, "prompt_ms": round(prompt_ms, 1),
            "prompt_per_token_ms": round(prompt_ms / prompt_n, 3) if prompt_n else None,
            "prompt_per_second": round(prompt_n / (prompt_ms / 1000), 1) if prompt_n and prompt_ms > 0 else None,
            "predicted_n": generated, "predicted_ms": round(decode_ms, 1),
            "predicted_per_token_ms": round(decode_ms / decoded, 3) if decoded else None,
            "predicted_per_second": round(decoded / (decode_ms / 1000), 1) if decoded and decode_ms > 0 else None,
            # the speculative drafts, as llama.cpp names them (from PR #83, @mikicvi): only when the engine reported them
            **({"draft_n": int(last["drafts_offered"]), "draft_n_accepted": int(last["drafts_accepted"])}
               if last.get("drafts_offered") is not None else {})}


def request_stats(segments: list[dict]) -> dict:
    """Keep input/cache accounting at the original API boundary and total native work across continuations."""
    if not segments:
        return {}
    result = dict(segments[-1])
    for key in ("reused", "prompt_read"):
        if key in segments[0]:
            result[key] = segments[0][key]
        else:
            result.pop(key, None)
    for key in ("prompt_ms", "decode_ms", "generated", "drafts_offered", "drafts_accepted",
                "hits", "lookups", "offloaded", "ram_blobs", "file_blobs", "file_mb"):
        if any(segment.get(key) is not None for segment in segments):
            result[key] = sum(segment.get(key) or 0 for segment in segments)
    return result


def _debug_req(api, req, messages, tools, max_new, thinking, prompt_tokens):
    """One compact line per request while diagnosing blank/empty turns. Set STRATA_DEBUG=1 to enable."""
    if not os.environ.get("STRATA_DEBUG"):
        return
    last = messages[-1] if messages else {}
    body = last.get("content")
    if isinstance(body, list):
        body = " ".join(p.get("text", "") for p in body if isinstance(p, dict))
    preview = (str(body or "")[:80]).replace("\n", " ")
    print(f"[strata] req {api}: msgs={len(messages)} tools={len(tools or [])} "
          f"max_tokens_raw={req.get('max_tokens')!r}/{req.get('max_completion_tokens')!r} "
          f"max_new={max_new} thinking={thinking} stream={bool(req.get('stream'))} "
          f"prompt_tokens={prompt_tokens} last={last.get('role')!r}:{preview!r}", flush=True)


# ------------------------------------------------------------------------------------------------ MCP tool loop
def run_with_mcp(svc: Service, hub, messages, tools, kw, ids, thinking, max_new, max_req, sampling, cancel,
                 mcp_names):
    """Service.run with the MCP tools executed here: the model writes a call to an MCP tool, the server runs it, adds
    the call and its result to the conversation and lets the model continue - up to `max_rounds` times.  Yields what
    Service.run yields (text, thinking, the request's own tool calls) plus ("mcp", {...}) for the tool activity, and
    one ("done", ...) at the very end with the output tokens of every round.

    `mcp_names`: the MCP tools this request offered; any other call is one of the request's own tools and ends the
    turn as always (the client answers it).  MCP calls written in the same answer are then not run (their results
    could not reach the model before the client's)."""
    max_rounds = int(hub.settings["max_rounds"])
    total, rounds, done = 0, 0, None
    live_stats = LiveStreamStats() if (sampling or {}).get("return_live_stats") is True else None
    messages = list(messages)
    while True:
        text, reasoning, calls, own_calls = [], [], [], 0
        for kind, x in svc.run(ids, thinking, tools, max_new, sampling, cancel):
            if kind == "done":
                done = x
                continue
            if kind == "stats":
                if live_stats is not None:
                    first_observation = live_stats.first is None and x["generated"] > 0
                    live_stats.observe(total + x["generated"])
                    snapshot = live_stats.snapshot(force=first_observation)
                    if snapshot is not None:
                        yield "stats", snapshot
                continue
            if kind == "event":
                ev: Event = x
                if ev.call is not None and ev.call.name in mcp_names:
                    if ev.kind == "tool_start":          # the model has started writing a call: say so at once
                        yield "mcp", {"event": "start", "id": ev.call.id, "name": ev.call.name}
                    elif ev.kind == "tool_call":
                        calls.append(ev.call)
                    continue                             # its argument pieces are not streamed to the client
                if ev.kind == "tool_call":
                    own_calls += 1
                elif ev.kind == "content":
                    text.append(ev.text)
                elif ev.kind == "reasoning":
                    reasoning.append(ev.text)
            yield kind, x
        total += done["completion_tokens"]
        run_them = calls and not own_calls and done["finish"] == "stop" and not cancel.is_set()
        if run_them and rounds >= max_rounds:
            yield "mcp", {"event": "limit", "max_rounds": max_rounds}
            run_them = False
        if not run_them:
            for c in calls:                              # announced, never run: close them in the client's view
                yield "mcp", {"event": "result", "id": c.id, "ok": False, "skipped": True, "text": "not run",
                              "chars": 0, "truncated": False, "ms": 0}
            break
        rounds += 1
        results = []
        for c in calls:
            s, tool = hub.routes().get(c.name, (None, c.name))
            yield "mcp", {"event": "call", "id": c.id, "name": c.name, "server": s.name if s else None,
                          "tool": tool, "arguments": c.arguments, "round": rounds}
            # The call runs on a thread while this generator keeps yielding heartbeats: they reach the client as
            # keep-alives, which is how a client that went away (client cancellation) is noticed during a slow tool.
            box = {}

            def work(c=c, box=box):
                try:
                    box["r"] = hub.call(c.name, c.arguments, cancel)
                except McpCancelled:
                    box["cancelled"] = True
            worker = threading.Thread(target=work, daemon=True)
            worker.start()
            try:
                while worker.is_alive():
                    worker.join(1.0)
                    if worker.is_alive():
                        if live_stats is not None:
                            snapshot = live_stats.snapshot()
                            if snapshot is not None:
                                yield "stats", snapshot
                        yield "ping", None
            except GeneratorExit:
                cancel.set()                             # the client is gone: stop the tool too
                raise
            if "r" not in box:
                break
            r = box["r"]
            print(f"[strata] tool {c.name}: {'ok' if r['ok'] else 'error'}, {r['chars']:,} characters in "
                  f"{r['ms'] / 1000:.1f} s{' (truncated for the model)' if r['truncated'] else ''}", flush=True)
            results.append(r["text"])
            yield "mcp", {"event": "result", "id": c.id, **{k: r[k] for k in ("ok", "text", "chars", "truncated", "ms")}}
        if cancel.is_set() or len(results) < len(calls):
            done = {**done, "finish": "cancel"}
            break
        messages.append({"role": "assistant", "content": "".join(text).strip(),
                         **({"reasoning_content": "".join(reasoning).strip()} if reasoning else {}),
                         "tool_calls": [{"function": {"name": c.name, "arguments": c.arguments}} for c in calls]})
        messages += [{"role": "tool", "content": r} for r in results]
        try:
            # Recount the expanded tool transcript against the original cap. The
            # first prepare already resolved strata_prefix to a token boundary.
            followup = None
            if sampling.get("fit_max_tokens") is True:
                followup = {k: v for k, v in sampling.items() if k != "strata_prefix"}
            ids, thinking, max_new = svc.prepare(messages, tools, kw, max_req, req=followup, cancel=cancel)
        except ClientGone:                                      # #1999: the client left while a picture was prepared
            done = {**done, "finish": "cancel"}
            break
    if live_stats is not None:
        live_stats.observe(total)
        yield "stats", live_stats.snapshot(force=True, done=True)
    yield "done", {**done, "completion_tokens": total, "prompt_tokens": svc.prompt_size(ids)}


# ------------------------------------------------------------------------------------------------ OpenAI
# The engine's last PP line stops short of the prompt: up to `--short-read` tokens (generate.cpp's `short_read`, 64 by
# default) are read through the verify windows instead of the batched path, so the batched path never reports the whole
# prompt.  A PP that close to the end says the prompt is read.  It matters because a prompt shorter than one `--prefill`
# chunk sends exactly one PP, that one: a client would see a bar that appears already full.  Such a line is dropped, and
# the answer's first token ends the progress for the client anyway.
PP_DONE_TAIL = 64


def prompt_progress(svc: Service):
    """The last PP line as llama.cpp's `prompt_progress`, so a client written for llama.cpp reads both servers: the
    same four fields, `time_ms` elapsed since prompt reading started, and `processed` counting from token 0 so that a
    client takes the reused prefix out with `cache` (llama.cpp's rule: the timed progress is
    `(processed-cache)/(total-cache)`).  None when there is nothing to say: no PP yet, or the line that says the prompt
    is read.  An engine too old to print RESUME gives `cache` 0, which only makes a reused prefix count as work."""
    engine = svc.engine
    if getattr(engine, "batch", 0):      # --batch: the engine's progress is one global line, not this request's
        return None
    progress = getattr(engine, "progress", None)
    if not progress:
        return None
    read, total = progress
    if total <= 0 or total - read <= PP_DONE_TAIL:
        return None
    return {"total": int(total), "cache": int(getattr(engine, "reused", 0) or 0), "processed": int(read),
            "time_ms": int(getattr(engine, "progress_ms", 0) or 0)}


def openai_chunks(svc: Service, req: dict, ids, thinking, tools, max_new, cancel, run=None, force=None):
    """`run`: the events to send instead of Service.run's (run_with_mcp); its ("mcp", {...}) items become chunks with
    an empty delta and a `strata_mcp` field, for clients using MCP.  `force`: see Service.run."""
    cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
    model = svc.model_for(req)
    # llama.cpp's flag, and its default: a client that wants prompt progress asks for it, and nothing changes for one
    # that does not.  Strata already sends a keep-alive comment on every PP line, so this only fills that line in.
    want_progress = bool(req.get("return_progress"))
    want_stats = req.get("return_live_stats") is True

    def chunk(delta, finish=None):
        return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    opened = False

    def data(frame):
        nonlocal opened
        if not opened:
            opened = True
            yield chunk({"role": "assistant", "content": ""})
        yield frame

    calls = 0
    streamed = {}                                  # tool call id -> index, for calls sent piece by piece
    finished = set()                               # ... and the ones whose final tool_call came (#211)
    for kind, x in run if run is not None else svc.run(ids, thinking, tools, max_new, req, cancel, force=force):
        if kind == "ping":
            # a PP line: the prompt is being read and there is nothing to say yet.  It used to be only the SSE comment;
            # now it carries the progress when the client asked, and stays the comment when there is nothing to report.
            pp = prompt_progress(svc) if want_progress else None
            if pp is None:
                yield None
            else:
                yield from data({**chunk({}), "prompt_progress": pp})
        elif kind == "stats":
            if want_stats:
                yield from data({**chunk({}), "strata_stats": x})
        elif kind == "mcp":
            c = chunk({})
            c["strata_mcp"] = x
            yield from data(c)
        elif kind == "event":
            ev: Event = x
            if ev.kind == "reasoning" and ev.text:
                yield from data(chunk({"reasoning_content": ev.text}))
            elif ev.kind == "content" and ev.text:
                yield from data(chunk({"content": ev.text}))
            elif ev.kind == "tool_start":
                streamed[ev.call.id] = calls
                calls += 1
                yield from data(chunk({"tool_calls": [{"index": streamed[ev.call.id], "id": ev.call.id, "type": "function",
                                                        "function": {"name": ev.call.name, "arguments": ""}}]}))
            elif ev.kind == "tool_args":
                yield from data(chunk({"tool_calls": [{"index": streamed[ev.call.id], "function": {"arguments": ev.text}}]}))
            elif ev.kind == "tool_call" and ev.call.id in streamed:
                finished.add(ev.call.id)
            elif ev.kind == "tool_call":
                yield from data(chunk({"tool_calls": [{"index": calls, "id": ev.call.id, "type": "function",
                                                        "function": {"name": ev.call.name,
                                                                     "arguments": json.dumps(ev.call.arguments, ensure_ascii=False)}}]}))
                calls += 1
        else:
            # a streamed call without its final tool_call is one the output ended inside: not "tool_calls" (#211)
            whole = calls and streamed.keys() <= finished
            finish = "tool_calls" if whole and x["finish"] == "stop" else {"cancel": "stop"}.get(x["finish"], x["finish"])
            last = chunk({}, finish)
            pt = x.get("prompt_tokens", svc.prompt_size(ids))     # after MCP rounds: the last round's prompt
            last["usage"] = {"prompt_tokens": pt, "completion_tokens": x["completion_tokens"],
                             "total_tokens": pt + x["completion_tokens"],
                             # the part of the prompt the conversation cache already held (OpenAI's field)
                             "prompt_tokens_details": {"cached_tokens": x.get("reused") or 0}}
            if x.get("timings"):
                last["timings"] = x["timings"]          # llama.cpp's field: the speed its clients show
            yield from data(last)


def _is_json(text: str) -> bool:
    try:
        json.loads(text)
        return True
    except ValueError:
        return False


def openai_collect(chunks) -> dict:
    content, reasoning, by_index, last, mcp = [], [], {}, None, []
    for c in chunks:
        if c is None:                              # a heartbeat
            continue
        if c.get("strata_mcp"):
            mcp.append(c["strata_mcp"])
        d = c["choices"][0]["delta"]
        content.append(d.get("content") or "")
        reasoning.append(d.get("reasoning_content") or "")
        for tc in d.get("tool_calls") or []:       # streamed calls arrive in pieces: merge them by index
            cur = by_index.setdefault(tc.get("index", len(by_index)), {"id": None, "type": "function",
                                                                        "function": {"name": "", "arguments": ""}})
            cur["id"] = tc.get("id") or cur["id"]
            fn = tc.get("function") or {}
            cur["function"]["name"] += fn.get("name") or ""
            cur["function"]["arguments"] += fn.get("arguments") or ""
        last = c
    calls = [by_index[i] for i in sorted(by_index)]
    if last["choices"][0]["finish_reason"] != "tool_calls":
        calls = [c for c in calls if _is_json(c["function"]["arguments"])]   # a call the output ended inside (#211)
    msg = {"role": "assistant", "content": "".join(content) or None}
    if "".join(reasoning):
        msg["reasoning_content"] = "".join(reasoning)
    if calls:
        msg["tool_calls"] = calls
    if mcp:
        msg["strata_mcp"] = mcp
    out = {"id": last["id"], "object": "chat.completion", "created": last["created"], "model": last["model"],
           "choices": [{"index": 0, "message": msg, "finish_reason": last["choices"][0]["finish_reason"]}],
           "usage": last["usage"]}
    if last.get("timings"):
        out["timings"] = last["timings"]
    return out


def structured_chunks(chunks, validator):
    """Buffer structured streams so a client never receives unvalidated content."""
    buffered = []
    heartbeat = time.monotonic()
    try:
        for chunk in chunks:
            progress = chunk is not None and "prompt_progress" in chunk
            if chunk is not None and not progress:
                buffered.append(chunk)      # a progress chunk carries no content: there is nothing in it to validate
            if chunk is None or progress or time.monotonic() - heartbeat >= 1:
                heartbeat = time.monotonic()
                yield chunk if progress else None
        result = openai_collect(buffered)
        choice = result["choices"][0]
        content = validated_json(choice["message"]["content"], validator, choice["finish_reason"])
        yield buffered[0]
        delta = {"content": content}
        if choice["message"].get("reasoning_content"):
            delta["reasoning_content"] = choice["message"]["reasoning_content"]
        yield {**buffered[0], "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
        yield buffered[-1]
    finally:
        chunks.close()


# ------------------------------------------------------------------------------------------------ Anthropic
def anthropic_events(svc: Service, req: dict, ids, thinking, tools, max_new, cancel, force=None):
    mid = "msg_" + uuid.uuid4().hex[:24]
    yield "message_start", {"type": "message_start", "message": {
        "id": mid, "type": "message", "role": "assistant", "model": svc.model_for(req), "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": svc.prompt_size(ids), "output_tokens": 0}}}
    index, open_kind, used_tool = -1, None, False

    def close():
        return ("content_block_stop", {"type": "content_block_stop", "index": index})

    streamed, finished = set(), set()              # calls sent piece by piece; those whose final tool_call came (#211)
    for kind, x in svc.run(ids, thinking, tools, max_new, req, cancel, force=force):
        if kind == "ping":
            yield None
            continue
        if kind == "stats":
            # This opt-in extension is an OpenAI chat field, not an Anthropic event.
            continue
        if kind == "event":
            ev: Event = x
            if ev.kind == "tool_args":
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "input_json_delta", "partial_json": ev.text}}
                continue
            if ev.kind == "tool_call" and ev.call.id in streamed:
                finished.add(ev.call.id)
                continue
            want = {"reasoning": "thinking", "content": "text", "tool_call": "tool_use", "tool_start": "tool_use"}[ev.kind]
            if ev.kind not in ("tool_call", "tool_start") and not ev.text:
                continue
            if ev.kind == "tool_start":
                streamed.add(ev.call.id)
                used_tool = True
            if open_kind != want or want == "tool_use":
                if open_kind is not None:
                    yield close()
                index += 1
                open_kind = want
                block = {"thinking": {"type": "thinking", "thinking": "", "signature": ""},
                         "text": {"type": "text", "text": ""},
                         "tool_use": {"type": "tool_use", "id": ev.call.id if ev.call else "", "name":
                                      ev.call.name if ev.call else "", "input": {}}}[want]
                yield "content_block_start", {"type": "content_block_start", "index": index, "content_block": block}
            if want == "thinking":
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "thinking_delta", "thinking": ev.text}}
            elif want == "text":
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "text_delta", "text": ev.text}}
            elif ev.kind == "tool_start":
                pass                                # its input follows as tool_args pieces
            else:
                used_tool = True
                yield "content_block_delta", {"type": "content_block_delta", "index": index, "delta": {
                    "type": "input_json_delta", "partial_json": json.dumps(ev.call.arguments, ensure_ascii=False)}}
        else:
            if open_kind is not None:
                yield close()
            stop = "stop_sequence" if x.get("stop_sequence") is not None else \
                "tool_use" if used_tool and streamed <= finished and x["finish"] == "stop" else \
                {"stop": "end_turn", "length": "max_tokens", "cancel": "end_turn"}[x["finish"]]
            # the final counts, Anthropic's way: input_tokens leaves out what the conversation cache already held,
            # which is cache_read_input_tokens (message_start could only say the whole prompt).  At least the last
            # prompt token is always read, and Claude Code takes an input_tokens of 0 as "not given" and keeps
            # message_start's whole prompt beside cache_read_input_tokens: the prompt counted twice (#1013)
            prompt_size = svc.prompt_size(ids)
            reused = max(0, min(x.get("reused") or 0, prompt_size - 1))
            yield "message_delta", {"type": "message_delta", "delta": {"stop_reason": stop,
                                                                       "stop_sequence": x.get("stop_sequence")},
                                    "usage": {"input_tokens": prompt_size - reused, "cache_read_input_tokens": reused,
                                              "output_tokens": x["completion_tokens"]}}
            yield "message_stop", {"type": "message_stop"}


def anthropic_collect(events) -> dict:
    msg, blocks = None, []
    for item in events:
        if item is None:                           # a heartbeat
            continue
        name, e = item
        if name == "message_start":
            msg = e["message"]
        elif name == "content_block_start":
            blocks.append(dict(e["content_block"]))
        elif name == "content_block_delta":
            d, b = e["delta"], blocks[-1]
            if d["type"] == "text_delta":
                b["text"] += d["text"]
            elif d["type"] == "thinking_delta":
                b["thinking"] += d["thinking"]
            else:                                  # input_json_delta pieces: parsed when complete
                b["_json"] = b.get("_json", "") + d["partial_json"]
        elif name == "content_block_stop" and blocks and "_json" in blocks[-1]:
            b = blocks[-1]
            try:
                b["input"] = json.loads(b.pop("_json") or "{}")
            except ValueError:                     # a call the output ended inside (#211): it has no input to give
                blocks.pop()
        elif name == "message_delta":
            msg["stop_reason"] = e["delta"]["stop_reason"]
            msg["stop_sequence"] = e["delta"].get("stop_sequence")
            msg["usage"].update(e["usage"])
    msg["content"] = blocks
    return msg


# ------------------------------------------------------------------------------------------------ HTTP
CHUNKED_BODY_MAX = 256 << 20                # #893: the most a Transfer-Encoding: chunked body may hold (read into memory)


def body_limit() -> int:
    """The most a request body may hold, in bytes (read into memory): 256 MiB, which is a million-token conversation
    with room to spare; STRATA_MAX_BODY_MIB changes it (0 or an unreadable value: the default).  A larger one is
    answered 413 before it is read (a Content-Length of 10 TB used to be read until the client gave up)."""
    try:
        mib = int(os.environ.get("STRATA_MAX_BODY_MIB", "0"))
    except ValueError:
        mib = 0
    return mib << 20 if mib > 0 else CHUNKED_BODY_MAX


class BadBody(Exception):
    """A request body that cannot be read (a malformed or oversized chunked body): the status and the sentence."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _json_bytes(value) -> bytes:
    """Keep UTF-8 text intact and escape lone surrogates in echoed JSON fields."""
    return json.dumps(value, ensure_ascii=False).encode("utf-8", errors="backslashreplace")


def make_handler(svc: Service):
    class Handler(BaseHTTPRequestHandler):
        timeout = PEER_STALL_S
        protocol_version = "HTTP/1.0"                       # SSE ends by closing the connection

        def setup(self):
            # Flush each SSE event without waiting for earlier TCP data to be acknowledged.
            self.disable_nagle_algorithm = self.request.family in (socket.AF_INET, socket.AF_INET6)
            super().setup()

        watch_done = None                                   # #430 #431: stops this request's disconnect watcher
        body_read = False                                   # whether a handler took this request's body
        DRAIN_SECONDS = 5                                   # the longest an unread body is read and dropped

        def log_message(self, fmt, *args):
            pass

        def handle_one_request(self):
            self.answer_started = False
            super().handle_one_request()
            self._drain_body()

        def send_response(self, code, message=None):
            self.answer_started = True                 # a malformed-request answer can only replace one not yet begun
            super().send_response(code, message)
            self.omitted_images = code == 200 and getattr(getattr(svc, "embeddings", None), "omitted_history_images", 0)
            if self.omitted_images:
                self.send_header(OMITTED_HISTORY_HEADER, str(self.omitted_images))

        def _chunked(self) -> bool:
            """#893: a body sent as Transfer-Encoding: chunked (a relay or proxy that does not buffer it).  By RFC 9112
            it wins over a Content-Length."""
            te = self.headers.get("Transfer-Encoding", "") or ""
            return te.split(",")[-1].strip().lower() == "chunked"

        def _read_chunked(self, limit: int, keep: bool = True, deadline: float | None = None) -> bytes:
            """Decode a chunked body: at most `limit` bytes (BadBody 413 beyond it - the size is checked before a chunk
            is read, so a huge announced chunk is never allocated), BadBody 400 for a malformed one.  keep=False reads
            and drops it (the drain); `deadline` (monotonic) ends the read early."""
            parts, total = [], 0
            while True:
                if deadline is not None:
                    wait = deadline - time.monotonic()
                    if wait <= 0:
                        return b"".join(parts)
                    self.connection.settimeout(min(wait, self.timeout) if self.timeout else wait)
                line = self.rfile.readline(1025)
                if not line.endswith(b"\n"):
                    raise BadBody(400, "malformed chunked request body")
                try:
                    size = int(line.split(b";", 1)[0].strip(), 16)
                except ValueError:
                    raise BadBody(400, "malformed chunk size in the request body") from None
                if size < 0:
                    raise BadBody(400, "malformed chunk size in the request body")
                if size == 0:
                    for _ in range(64):                       # the trailers, including the final blank line
                        trailer = self.rfile.readline(8193)
                        if trailer == b"\r\n":
                            return b"".join(parts)
                        if not trailer.endswith(b"\r\n"):
                            raise BadBody(400, "malformed or incomplete chunked request trailers")
                    raise BadBody(400, "too many chunked request trailers")
                total += size
                if total > limit:
                    self.close_connection = True
                    raise BadBody(413, f"the request body is larger than {limit >> 20} MiB")
                left = size
                while left > 0:
                    piece = self.rfile.read(min(left, 1 << 20))
                    if not piece:
                        raise BadBody(400, "the chunked request body ended early")
                    left -= len(piece)
                    if keep:
                        parts.append(piece)
                if self.rfile.read(2) != b"\r\n":
                    raise BadBody(400, "malformed chunked request body")

        def _body(self) -> bytes:
            self.body_read = True
            limit = body_limit()
            if self._chunked():
                return self._read_chunked(limit)
            try:
                length = int(self.headers.get("Content-Length", 0))
            except ValueError:
                raise BadBody(400, "invalid Content-Length") from None
            if length < 0:
                raise BadBody(400, "invalid Content-Length")
            if length > limit:
                self.close_connection = True               # the body is not read: the connection ends with the answer
                raise BadBody(413, f"the request body is larger than {limit >> 20} MiB "
                                   "(STRATA_MAX_BODY_MIB raises the limit)")
            return self.rfile.read(length)

        def _drain_body(self):
            """An answer sent before the body was read (a 401, a 403, /load, a method with no handler) must not close
            the connection on unread bytes: the close then sends a reset, and a client that sends its body after the
            headers (http.client, urllib, requests) gets a connection error instead of the answer.  So the body is
            read and dropped here, once, after an answer, in pieces so that its size is never held in memory.  What
            has not arrived DRAIN_SECONDS later is left unread: the limit is time, so that a conversation of many
            megabytes, at any speed the client has, still gets its answer."""
            headers = getattr(self, "headers", None)
            if self.body_read or headers is None:
                return
            if self._chunked():
                try:
                    self._read_chunked(body_limit(), keep=False, deadline=time.monotonic() + self.DRAIN_SECONDS)
                except (BadBody, OSError):
                    self.close_connection = True
                return
            try:
                left = int(headers.get("Content-Length", 0))
            except ValueError:
                return
            if left <= 0:
                return
            deadline = time.monotonic() + self.DRAIN_SECONDS
            try:
                while left > 0 and (wait := deadline - time.monotonic()) > 0:
                    self.connection.settimeout(min(wait, self.timeout) if self.timeout else wait)
                    piece = self.rfile.read1(min(left, 1 << 20))   # one socket read: read() would wait for it all
                    if not piece:
                        break
                    left -= len(piece)
            except OSError:
                pass

        def parse_request(self):
            """Without an API key, every request (any method) first passes the Host check: DNS rebinding protection
            (host_allowed).  With a key a rebinding page cannot authenticate, so the check is skipped: tunnels and
            proxies that pass their own name on keep working."""
            if not super().parse_request():
                return False
            host = self.headers.get("Host")
            if svc.api_key or host_allowed(host, svc.host_names, "*" in svc.allowed_hosts):
                return True
            print_diagnostic(f"[strata] 許可されていない Host {host!r} へのリクエストを拒否しました"
                             f"（接続元 {self.client_address[0]}）。")
            self._json(403, {"error": {"type": "forbidden", "message":
                             f"DNS リバインディング対策のため Host {host!r} へのアクセスを拒否しました。"
                             "TinyStrata の接続先を確認してください。信頼するホスト名はモデル設定の "
                             "allowed_hosts または環境変数 STRATA_ALLOWED_HOSTS で指定できます。"}})
            return False

        def _foreign_page(self) -> bool:
            """Without an API key, a /v1 POST from a browser page of another site (any site can POST text/plain
            there without a CORS preflight) would burn GPU time: an Origin header must name an allowed page, and
            then the body must be JSON.  No Origin (curl, the SDKs, other servers): any content type, as before."""
            origin = self.headers.get("Origin")
            if svc.api_key or not origin:
                return False
            if not origin_allowed(origin, self.headers.get("Host"), svc.host_names,
                                  [*svc.trusted_origins, *svc.cors_origins]):
                print_diagnostic(f"[strata] 許可されていない接続元 {origin!r} からの API リクエストを拒否しました。")
                self._json(403, {"error": {"type": "forbidden", "message":
                                 f"{origin} からの API リクエストは許可されていません。"
                                 "接続元を確認し、信頼できる場合のみモデル設定の cors_origins に指定してください。"}})
                return True
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                self._json(415, {"error": {"message": "send application/json"}})
                return True
            return False

        def end_headers(self):
            # HTTP/1.0 without keep-alive: the server closes the connection after every response.  Say so, or a
            # client that pools connections (.NET's SocketsHttpHandler) can put its next request on this socket
            # before the close reaches it, and that request fails with "response ended prematurely" without the
            # server ever reading it (a .NET agent app, 2026-10-03: 25 of ~1000 requests, 1-24 ms after the previous answer).
            self.send_header("Connection", "close")
            super().end_headers()

        def _watch_client(self, cancel: threading.Event) -> None:
            """#430 #431: cancel the request as soon as its client hangs up.  A non-streamed request writes nothing
            until it ends, and a streamed one only a keep-alive per prompt chunk (and the first write after a hang-up
            usually still succeeds), so a dropped request kept the engine busy until its answer or the whole prompt
            was done.  Every 0.5 s: the socket readable with nothing to read (EOF) means the client closed it.  A
            request is HTTP/1.0 and fully read here, so no later bytes are expected - data is not a hang-up."""
            done = self.watch_done = threading.Event()
            sock = self.connection

            def watch():
                while not done.wait(0.5) and not cancel.is_set():
                    try:
                        readable, _, _ = select.select([sock], [], [], 0)
                        gone = bool(readable) and sock.recv(1, socket.MSG_PEEK) == b""
                    except (ConnectionError, TimeoutError):
                        gone = True
                    except (OSError, ValueError):            # the socket was closed here: the request has ended
                        return
                    if gone:
                        cancel.set()
                        return

            threading.Thread(target=watch, daemon=True, name="strata-client-watch").start()


        def _cors(self):
            """#321: CORS headers for an API path (/v1/*) and an origin the config lists in cors_origins - nothing
            otherwise, so a browser keeps every other page away from the API, /settings, /unload and the MCP tools."""
            if not svc.cors_origins or not self.path.split("?")[0].startswith("/v1/"):
                return
            origin = (self.headers.get("Origin") or "").rstrip("/")
            if "*" in svc.cors_origins:
                allow = "*"
            elif origin and origin in svc.cors_origins:
                allow = origin
                self.send_header("Vary", "Origin")
            else:
                return
            self.send_header("Access-Control-Allow-Origin", allow)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            if self.omitted_images:
                self.send_header("Access-Control-Expose-Headers", OMITTED_HISTORY_HEADER)
            # the headers the preflight asks for (SDKs add their own; "*" does not cover Authorization)
            asked = self.headers.get("Access-Control-Request-Headers")
            self.send_header("Access-Control-Allow-Headers",
                             asked or "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta")
            self.send_header("Access-Control-Max-Age", "600")

        def do_OPTIONS(self):
            # a CORS preflight: no credentials come with it, so no API key; the headers only for cors_origins
            self.send_response(204)
            self._cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _json(self, code, obj, headers=None):
            body = _json_bytes(obj)
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            for k, v in (headers or {}).items():
                self.send_header(k, str(v))
            self._cors()
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self) -> bool:
            if not svc.api_key:
                return True
            auth = self.headers.get("Authorization", "")
            # Header bytes are mapped to Latin-1. Only HTTP space and tab are padding,
            # since a UTF-8 key can end in a byte such as 0xA0 or 0x85.
            given = auth[7:].strip(" \t") if auth.lower().startswith("bearer ") else self.headers.get("x-api-key", "")
            if key_matches(given, svc.api_key):
                return True
            self._json(401, {"error": {"type": "authentication_error", "message": "missing or wrong API key"}})
            return False

        def do_GET(self):
            try:
                path = self.path.split("?")[0].rstrip("/")
                control = path in ("/v1/model/switch", "/v1/model/vision", "/v1/model/expert-placement",
                                   "/v1/model/intel-memory-reserve", "/v1/model/context",
                                   "/v1/model/download", "/v1/models", "/models",
                                   "/health", "/api/health")
                lease = (svc.models.admit(allow_update=True) if path in ("/metrics", "/v1/status", "/status")
                         else svc.models.admit()) if svc.models is not None and not control else contextlib.nullcontext()
                with lease:
                    self._get()
            except (ModelControlError, ValueError) as e:
                self._json(getattr(e, "status", 400), {"error": {"type": "invalid_request_error", "message": str(e)}})

        def _get(self):
            path = self.path.split("?")[0].rstrip("/")
            if path == "/v1/proofread":
                if self._authorized():
                    if svc.proofreader is None:
                        self._json(404, {"error": {"message": "proofreading is not configured"}})
                    else:
                        self._json(200, svc.proofreader.status())
                return
            if path == "/v1/model/context":
                if self._authorized():
                    if svc.models is None:
                        self._json(404, {"error": {"message": "context settings are not configured"}})
                    else:
                        self._json(200, svc.models.context_settings())
                return
            if path == "/v1/model/expert-placement":
                if self._authorized():
                    if getattr(svc, "backend", None) == "sycl":
                        raise ValueError("Intel UMA expert placement is unsupported")
                    if svc.models is None:
                        self._json(404, {"error": {"message": "expert placement is not configured"}})
                    else:
                        self._json(200, svc.models.expert_placement())
                return
            if path == "/v1/model/intel-memory-reserve":
                if self._authorized():
                    if svc.models is None or getattr(svc, "backend", None) != "sycl":
                        self._json(404, {"error": {"message": "Intel Windows memory reserve is not configured"}})
                    else:
                        self._json(200, svc.models.memory_reserve())
                return
            if path == "/v1/model/vision":
                if self._authorized():
                    if svc.models is None:
                        self._json(404, {"error": {"message": "image settings are not configured"}})
                    else:
                        self._json(200, svc.models.vision())
                return
            if path == "/v1/model/switch":
                if self._authorized():
                    if svc.models is None:
                        self._json(404, {"error": {"message": "model switching is not configured"}})
                    else:
                        self._json(200, svc.models.status())
                return
            if path == "/v1/model/download":
                if self._authorized():
                    if svc.models is not None:
                        model = parse_qs(urlsplit(self.path).query).get("model", [None])[0]
                        self._json(200, svc.models.download(model))
                    elif svc.downloads is None:
                        self._json(404, {"error": {"message": "model installation is not configured"}})
                    else:
                        self._json(200, svc.downloads.status())
                return
            if path == "/metrics/prometheus":
                if self._authorized():
                    body = svc.prometheus().encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                return
            if path == "/metrics":
                from serve import prometheus
                if prometheus.wants_prometheus(self.headers.get("Accept", ""), urlsplit(self.path).query):
                    if self._authorized():   # a scraper: the text format, vLLM's names (serve/prometheus.py)
                        body = prometheus.render(svc.metrics(), svc.latencies.snapshot()).encode()
                        self.send_response(200)
                        self.send_header("Content-Type", prometheus.CONTENT_TYPE)
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                    return
                if self._authorized():
                    # The last 12 request summaries; `?requests=all` returns every retained summary.
                    self._json(200, svc.metrics(all_requests="requests=all" in self.path))
                return
            if path == "/settings":
                if self._authorized():
                    self._json(200, {"model": svc.model, "shared": bool(svc.shared), "defaults": svc.shared})
                return
            if path == "/mcp":
                # MCP server status and available tools.
                if self._authorized():
                    self._json(200, svc.mcp.status() if svc.mcp else {"servers": [], "tools": 0})
                return
            if path in ("/health", "/api/health"):
                status = svc.models.vision() if svc.models is not None else {}
                control = status.get("operation", {})
                vision = status.get("vision", {})
                vision_flags = {"vision_supported": vision.get("supported", False),
                                "vision_enabled": vision.get("enabled", False)}
                if svc.vision_paused_reason:
                    vision_flags.update(vision_enabled=False, vision_paused_reason=svc.vision_paused_reason)
                if control.get("switching"):
                    self._json(200, {"status": "switching", "model": control["model"], "target": control["target"],
                                     "phase": control["phase"], "loaded": False, "images": False,
                                     "max_context": 0, "api_key": bool(svc.api_key), "service": "strata",
                                     **vision_flags, **intel_health_fields(svc), **intel_feature_fields(svc)})
                    return
                self._json(200, {"status": "ok", "max_context": svc.reported_ctx(), "model": svc.model,
                                 "images": svc.vision_available(), "api_key": bool(svc.api_key),
                                 "loaded": svc.loaded(), "service": "strata", **vision_flags, **intel_health_fields(svc),
                                 **intel_feature_fields(svc)})
            elif path == "/status":
                if not self._authorized():                  # #212: it shows the end of the last answer
                    return
                with svc.status_lock:
                    s = dict(svc.status)
                now = time.time()
                if s.get("busy"):
                    s["elapsed_s"] = round(now - s["started"], 1)
                    if s.get("first_token"):
                        s["tokens_per_s"] = round(svc._tok_s(), 1)
                        s["tokens_per_s_mean"] = round(svc._tok_s_mean(), 1)
                for k in ("started", "first_token"):
                    s.pop(k, None)
                self._json(200, s)
            elif path in ("/v1/models", "/models"):
                if self._authorized():
                    if svc.models is not None:
                        self._json(200, {"object": "list", "data": svc.models.catalog()})
                        return
                    loaded = svc.loaded()
                    model = {"id": svc.model, "object": "model", "status": {"value": "loaded"},
                             "meta": {"n_ctx": svc.reported_ctx()},
                             "architecture": {"input_modalities": ["text", "image"] if svc.vision_available() else ["text"],
                                              "output_modalities": ["text"]}}
                    if (thinking := thinking_api.capabilities(svc.model)) is not None:
                        model["thinking"] = thinking
                    model.update(intel_feature_fields(svc))
                    if not loaded and (svc.idle_unload_s or getattr(svc.engine, "unloaded", False)):
                        model["status"] = {"value": "unloaded"}   # like llama-server's router: listed, loads on use
                        loaded = True
                    if svc.aliases:                       # #297: the aliases, and each one listed under its own id
                        model["aliases"] = list(svc.aliases)
                    data = [model, *({**model, "id": x, "alias_of": svc.model} for x in svc.aliases)]
                    data = data if loaded else []
                    self._json(200, {"object": "list", "data": data})
            elif path == "/props":
                if self._authorized():
                    self._props()
            elif path == "/slots":
                if self._authorized():
                    loaded = not hasattr(svc.engine, "alive") or svc.engine.alive()
                    with svc.status_lock:
                        busy = bool(svc.status.get("busy"))
                        # llama.cpp's name for what the slot's context holds: the running request's prompt size,
                        # kept after it ends (the conversation cache carries it on).  A front-end's context meter
                        # divides it by n_ctx; without the key it reads 0 % against Strata forever (#562).
                        in_use = int(svc.status.get("prompt_tokens") or 0)
                    if getattr(svc.engine, "batch", 0) and hasattr(svc.engine, "slots_view"):
                        # --batch: one entry per slot (the same view /metrics has), not one for the whole engine
                        n_ctx = svc.reported_ctx()
                        slots = [{"id": s["slot"], "n_ctx": n_ctx, "is_processing": s["state"] != "idle",
                                  "n_prompt_tokens": int(s.get("prompt_tokens") or s.get("held_tokens") or 0)}
                                 for s in svc.engine.slots_view()]
                    else:
                        slots = [{"id": 0, "n_ctx": svc.reported_ctx(), "is_processing": busy,
                                  "n_prompt_tokens": in_use}]
                    self._json(200, slots if loaded else [])
            elif path == "/v1/status":
                if self._authorized():
                    self._json(200, svc.v1_status())
            else:
                self._json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            try:
                path = self.path.split("?")[0].rstrip("/")
                control = path in ("/v1/model/switch", "/v1/model/vision", "/v1/model/expert-placement",
                                   "/v1/model/intel-memory-reserve", "/v1/model/context",
                                   "/v1/model/download", "/v1/model/download/cancel", "/v1/model/delete")
                lease = (svc.models.admit(allow_update=True) if path in ("/unload", "/v1/unload")
                         else svc.models.admit()) if svc.models is not None and not control else contextlib.nullcontext()
                with lease:
                    self._post()
            except ModelControlError as e:
                self._json(e.status, {"error": {"type": "server_error" if e.status == 503 else "invalid_request_error",
                                              "message": str(e)}})
            except BadBody as e:                              # #893: a malformed or oversized chunked body
                self._json(e.status, {"error": {"type": "invalid_request_error", "message": str(e)}})

        def _post(self):
            if not self._authorized():
                return
            path = self.path.split("?")[0].rstrip("/")   # issue #55: Claude Code posts /v1/messages?beta=true
            if path.startswith("/v1/") and self._foreign_page():
                return
            if path == "/settings":
                self._settings()
                return
            if path in ("/unload", "/load") and not self._control_body():
                return
            # JSON from Strata's own page only, as /settings: else a plain form POST from any site unloads the model
            if path in ("/unload", "/load") and not self._own_page("モデルの読み込みと解放"):
                return
            # the same for the slot files: else any site could overwrite a saved conversation or replace the live one
            if path.startswith("/slots/") and not self._own_page("会話の保存と復元"):
                return
            if path == "/unload":                            # give the GPU back now (between requests)
                try:
                    wait_s = unload_wait(parse_qs(urlsplit(self.path).query).get("wait", [None])[0],
                                         svc.UNLOAD_WAIT_S)
                    r = svc.unload_waiting(wait_s) if wait_s else svc.unload()
                except EngineStuck as e:
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    return
                self._json(409 if r == "busy" else 200, {"status": r})
                return
            if path == "/load":                              # load now, e.g. ahead of a request
                try:
                    svc.load(retry_vision=True)
                    self._json(200, {"status": "loaded"})
                except GpuBusy as e:
                    ra = getattr(e, "retry_after", None)
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}},
                               headers={"Retry-After": int(ra)} if ra else None)
                return
            try:
                req = json.loads(self._body() or b"{}")
                if not isinstance(req, dict):
                    raise ValueError("send a JSON object")
                if path in ("/v1/proofread", "/v1/proofread/load", "/v1/proofread/unload"):
                    helper = svc.proofreader
                    if helper is None:
                        self._json(404, {"error": {"message": "proofreading is not configured"}})
                        return
                    if req.get("model") != qwen4.MODEL:
                        raise ValueError("proofreading requires " + qwen4.MODEL)
                    if path == "/v1/proofread/unload":
                        if not helper.unload():
                            raise EngineStuck("CPU 清書プロセスを終了できませんでした。")
                        self._json(200, helper.status())
                    else:
                        if svc.models is not None:
                            svc.models.check_model(req)
                        if path == "/v1/proofread/load":
                            with svc._proofread_load:
                                state = helper.load() if svc.loaded() else helper.status()
                            self._json(200, state)
                        else:
                            cancel = threading.Event()
                            self._watch_client(cancel)
                            self._json(200, helper.clean(req, cancel.is_set))
                    return
                if path == "/v1/model/context":
                    if not self._own_page("コンテキスト上限の変更"):
                        return
                    if (not isinstance(req.get("model"), str) or len(req) == 1
                            or set(req) - {"model", "max_context", "chunk"}):
                        raise ValueError("send model and max_context or chunk")
                    if svc.models is None:
                        self._json(404, {"error": {"message": "context settings are not configured"}})
                    else:
                        if "chunk" in req:
                            from serve.intel_chunks import validate
                            result = svc.models.start_context(req["model"], req.get("max_context", ...),
                                                              chunk=validate(req["chunk"]))
                        else:
                            result = svc.models.start_context(req["model"], req["max_context"])
                        self._json(202 if result["operation"]["switching"] else 200, result)
                    return
                if path == "/v1/model/expert-placement":
                    if not self._own_page("Expert の配置変更"):
                        return
                    if getattr(svc, "backend", None) == "sycl":
                        raise ValueError("Intel UMA expert placement is unsupported")
                    if set(req) not in ({"model", "gpu_percent"}, {"model", "gpu_experts"},
                                        {"model", "gpu_experts", "reserve_mib"}):
                        raise ValueError("send model and either gpu_percent or gpu_experts with an optional reserve_mib")
                    if svc.models is None:
                        self._json(404, {"error": {"message": "expert placement is not configured"}})
                    else:
                        reserve = ({"reserve_mib": config.require_expert_placement_reserve(req["reserve_mib"])}
                                   if "reserve_mib" in req else {})
                        result = (svc.models.start_expert_count(req["model"], req["gpu_experts"], **reserve)
                                  if "gpu_experts" in req else
                                  svc.models.start_expert_placement(req["model"], req["gpu_percent"]))
                        self._json(202 if result['operation']['switching'] else 200, result)
                    return
                if path == "/v1/model/intel-memory-reserve":
                    if not self._own_page("Intel GPU の Windows 用メモリ予約の変更"):
                        return
                    if set(req) != {"model", "gib"}:
                        raise ValueError("send a JSON object containing only model and gib")
                    if svc.models is None or getattr(svc, "backend", None) != "sycl":
                        self._json(404, {"error": {"message": "Intel Windows memory reserve is not configured"}})
                    else:
                        result = svc.models.start_memory_reserve(req["model"], req["gib"])
                        self._json(202 if result["operation"]["switching"] else 200, result)
                    return
                if path == "/v1/model/vision":
                    if not self._own_page("画像設定の変更"):
                        return
                    if set(req) != {"model", "enabled"} or not isinstance(req["model"], str):
                        raise ValueError("send a JSON object with the model id and enabled")
                    if svc.models is None:
                        self._json(404, {"error": {"message": "image settings are not configured"}})
                    else:
                        result = svc.models.start_vision(req["model"], req["enabled"])
                        self._json(202 if result["operation"]["switching"] else 200, result)
                    return
                if path == "/v1/model/switch":
                    if not self._own_page("モデルの切り替え"):
                        return
                    if set(req) != {"model"}:
                        raise ValueError("send a JSON object containing only model")
                    if svc.models is None:
                        self._json(404, {"error": {"message": "model switching is not configured"}})
                    else:
                        state = svc.models.start(req["model"])
                        self._json(202 if state["switching"] else 200, state)
                    return
                if path == "/v1/model/delete":
                    if not self._own_page("管理中のモデルファイルの削除"):
                        return
                    if set(req) != {"model"}:
                        raise ValueError("send a JSON object containing only model")
                    if svc.models is None:
                        self._json(404, {"error": {"message": "model management is not configured"}})
                    else:
                        self._json(200, svc.models.delete(req["model"]))
                    return
                if path in ("/v1/model/download", "/v1/model/download/cancel"):
                    if not self._own_page("モデルのダウンロードと中止"):
                        return
                    if set(req) - {"model"} or (req and svc.models is None):
                        raise ValueError("send {} or a supported model name; the model source and destination are fixed")
                    if svc.models is not None:
                        state = svc.models.download(req.get("model"), start=not path.endswith("/cancel"),
                                                    cancel=path.endswith("/cancel"))
                        self._json(200 if state.get("state") in ("ready", "cancelled", "idle", "error") else 202, state)
                    elif svc.downloads is None:
                        self._json(404, {"error": {"message": "model installation is not configured"}})
                    else:
                        state = svc.downloads.cancel() if path.endswith("/cancel") else svc.downloads.start()
                        self._json(200 if state.get("state") in ("ready", "cancelled", "idle", "error") else 202,
                                   state)
                    return
                if svc.models is not None and path in ("/v1/chat/completions", "/v1/chat/token-count", "/v1/messages", "/v1/responses",
                                                       "/v1/messages/count_tokens"):
                    svc.models.check_model(req)
                if path in ("/v1/chat/completions", "/v1/chat/token-count", "/v1/messages", "/v1/responses",
                            "/v1/messages/count_tokens") and not svc.model_available:
                    raise GpuBusy("the model is not ready; POST /v1/model/download, then poll GET /v1/model/download")
                if path.startswith("/v1/responses/"):        # retrieve/delete/cancel/compact: nothing is stored
                    self._json(404, responses_error_body("this server keeps no responses (stateless); send the "
                                                         "whole conversation to POST /v1/responses", code="not_found"))
                    return
                if path in ("/v1/load", "/v1/unload"):
                    if not self._own_page("モデルの読み込みと解放"):
                        return
                    if req.get("model") not in (None, svc.model):
                        self._json(404, {"error": {"message": "model not found"}})
                        return
                    if path == "/v1/unload":
                        wait_s = unload_wait(parse_qs(urlsplit(self.path).query).get("wait", [None])[0],
                                             svc.UNLOAD_WAIT_S)
                        result = svc.unload_waiting(wait_s) if wait_s else svc.unload()
                        if result == "busy":
                            raise ModelBusy("a request is running or queued")
                    else:
                        if not svc.fifo.acquire(blocking=False):
                            raise ModelBusy("a request is running or queued")
                        try:
                            with svc.status_lock:
                                if svc.status.get("busy") or svc.status.get("queued"):
                                    raise ModelBusy("a request is running or queued")
                            svc.ensure_loaded(retry_vision=True)
                            svc.last_request_at = time.time()
                        finally:
                            svc.fifo.release()
                        result = "loaded"
                    self._json(200, {"status": result, **svc.v1_status()})
                    return
                if path == "/v1/responses":
                    self._responses(req)
                elif path.startswith("/slots/"):
                    query = parse_qs(self.path.partition("?")[2])
                    try:
                        code, body = svc.slot_action(path[len("/slots/"):], (query.get("action") or [""])[0],
                                                     req.get("filename"))
                    except EngineDied as e:                  # EngineSilent included: the engine was ended
                        code, body = 500, {"error": {"code": 500, "message": str(e) + "; the next request starts "
                                                     "the engine again", "type": "server_error"}}
                    self._json(code, body)
                elif path == "/v1/chat/completions":
                    self._openai(req)
                elif path == "/v1/chat/token-count":
                    if req.get("strata_mcp") is True and svc.mcp is not None and not self._own_page("MCP ツールの実行"):
                        return
                    self._json(200, svc.chat_token_count(req))
                elif path == "/v1/messages":
                    self._anthropic(req)
                elif path == "/v1/messages/count_tokens":
                    self._count_tokens(req)
                else:
                    self._json(404, {"error": {"message": "not found"}})
            except EngineNonFinite as e:                    # #879, twice: not the request's fault
                print_diagnostic(f"[strata] 503: {e}")
                self._json(503, responses_error_body(str(e), "server_error") if path == "/v1/responses"
                           else {"error": {"type": "server_error", "message": str(e)}})
            except ValueError as e:
                print_diagnostic(f"[strata] 400 invalid request: {e}")
                if path == "/v1/responses":
                    self._json(400, responses_error_body(str(e)))
                else:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
            except ModelBusy as e:
                self._json(409, {"error": {"type": "model_busy", "message": str(e)}})
            except StructuredOutputError as e:
                self._json(502, {"error": {"type": "structured_output_failed", "code": "structured_output_failed",
                                          "message": str(e)}})
            except (GpuBusy, EngineStarting) as e:
                ra = getattr(e, "retry_after", None)       # #1997 / #1994: a refusal that is worth retrying
                self._json(503, {"error": {"type": "server_error", "message": str(e)}},
                           headers={"Retry-After": int(ra)} if ra else None)
            except (TypeError, KeyError, AttributeError, IndexError, UnicodeError) as e:
                # a body that is JSON but the wrong shape ("messages": 5, a content part that is a number): a 400 that
                # says so, with the traceback in the log, instead of a dropped connection - unless the answer began
                if getattr(self, "answer_started", False):
                    raise
                import traceback
                print_diagnostic(f"[strata] 400 malformed request ({type(e).__name__}: {e}):\n" + traceback.format_exc())
                body = {"error": {"type": "invalid_request_error",
                                  "message": f"the request is malformed ({type(e).__name__}: {e})"}}
                self._json(400, responses_error_body(body["error"]["message"]) if path == "/v1/responses" else body)
            except EngineDied as e:                          # before the answer started (not streamed)
                self._json(503, {"error": {"type": "server_error", "message": f"{e}; the next request restarts it"}})
            except EngineStuck as e:                         # an unload or restart that could not end the engine
                self._json(503, {"error": {"type": "server_error", "message": str(e)}})

            except ClientGone:                               # #1999: the client left while the request was prepared
                pass
            finally:
                svc.drop_embeddings()                        # the images' file of a request that never got to run()
                if self.watch_done is not None:
                    self.watch_done.set()

        def _props(self):
            model = parse_qs(urlsplit(self.path).query).get("model", [svc.model])[0]
            if model not in svc.model_names():
                self._json(404, {"error": {"message": "model not found"}})
                return
            if not svc.loaded() and not getattr(svc.engine, "unloaded", False):
                self._json(503, {"error": {"message": "the engine is not running"}})
                return
            defaults = {**svc.sampling_defaults, **svc.shared}
            names = {"repetition_penalty": "repeat_penalty", "penalty_last_n": "repeat_last_n"}
            params = {names.get(k, k): v for k, v in defaults.items()
                      if k in ("temperature", "top_p", "top_k", "min_p", "seed", "repetition_penalty",
                               "presence_penalty", "frequency_penalty", "penalty_last_n")}
            params["n_predict"] = svc.shared.get("max_tokens", svc.default_max_tokens)
            props = {"default_generation_settings": {"n_ctx": svc.reported_ctx(), "params": params},
                     "total_slots": max(1, int(getattr(svc.engine, "batch", 0) or 0)),   # #1004: the batch slots
                     "model_alias": svc.model, "chat_template": svc.template.source,
                     "chat_template_caps": svc.template.caps,
                     "modalities": {"vision": svc.vision_available()}, "models_autoload": hasattr(svc.engine, "restart"),
                     "is_sleeping": not svc.loaded()}
            props.update(intel_feature_fields(svc))
            if getattr(svc.engine, "model_path", None):
                props["model_path"] = svc.engine.model_path
            props["build_info"] = f"TinyStrata v{PRODUCT_VERSION}"
            self._json(200, props)

        def _control_body(self) -> bool:
            """Consume the unused control body before replying/closing (Windows otherwise sends a TCP reset)."""
            if self._chunked():
                self.body_read = True
                try:
                    self.connection.settimeout(min(2.0, self.timeout) if self.timeout else 2.0)
                    self._read_chunked(65536, keep=False)
                except BadBody as e:
                    self._json(e.status, {"error": {"message": f"control request: {e}"}})
                    return False
                except OSError:
                    self._json(400, {"error": {"message": "incomplete control request body"}})
                    return False
                return True
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._json(400, {"error": {"message": "invalid Content-Length"}})
                return False
            if not 0 <= length <= 65536:
                self._json(413, {"error": {"message": "control request body is limited to 64 KiB"}})
                return False
            timeout = self.connection.gettimeout()
            try:
                self.connection.settimeout(min(2.0, self.timeout) if self.timeout else 2.0)
                complete = len(self.rfile.read(length)) == length
            except OSError:
                complete = False
            finally:
                self.connection.settimeout(timeout)
                self.body_read = True                    # nothing left for the drain to wait for (#594)
            if not complete:
                self._json(400, {"error": {"message": "incomplete control request body"}})
            return complete

        def _own_page(self, what) -> bool:
            """Only JSON (a form or a "simple" cross-site request can't send it without a CORS preflight, which this
            server never grants) and no foreign Origin: a web page elsewhere must not change settings or run tools."""
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                self._json(415, {"error": {"message": "send application/json"}})
                return False
            if self._foreign_origin():
                self._json(403, {"error": {"message": f"{what}は TinyStrata の画面または "
                                                      "trusted_origins で許可された接続元からのみ実行できます。"}})
                return False
            return True


        def _foreign_origin(self) -> bool:
            """A web page of another origin sent this.  The Origin must be this server's own address (host and port),
            or an origin the config trusts (trusted_origins: the web app behind a reverse proxy or tunnel); no Origin
            is a client that is no browser.  Headers a proxy adds (X-Forwarded-*, CF-Ray, CF-Connecting-IP) prove
            nothing about the page that sent the request, so they open nothing."""
            origin = (self.headers.get("Origin") or "").rstrip("/")
            return bool(origin) and origin.split("://", 1)[-1] != self.headers.get("Host", "") and \
                origin not in svc.trusted_origins

        def _no_local_images(self, messages):
            """A web page of another origin must not have a file on this computer read as an image.  Without an
            api_key, _foreign_page refuses such a page unless cors_origins lets it in - and a page cors_origins lets
            in (["*"]: every page) could name any file and, CORS allowing, read what the model says about it.  data:
            and http(s) images are the page's own to send; files come from Strata's own page, a trusted origin or a
            client that is no browser.  ValueError (a 400)."""
            if self._foreign_origin() and any(not src.startswith(("data:", "http://", "https://"))
                                              for src in images_of(messages)):
                raise ValueError("別の接続元のページから、この PC の画像ファイルを直接読み込むことはできません。"
                                 "画像は data: URL で送信してください。")

        def _settings(self):
            # They change what every client gets, so only the app's own page may set them
            body = self._body()
            if not self._own_page("設定の変更"):
                return
            try:
                req = json.loads(body or b"{}")
                if not isinstance(req, dict) or "defaults" not in req:
                    self._json(400, {"error": {"type": "invalid_request_error",
                                              "message": 'the body must be {"defaults": {...}} to set them, '
                                                         'or {"defaults": null} to clear them'}})
                    return
                # A different client may have switched models while the drawer was open.
                if svc.models is not None:
                    svc.models.check_model(req)
                elif req.get("model") is not None and req["model"] not in svc.model_names():
                    raise ModelControlError(409, "model is not active")
                shared = svc.set_shared(req["defaults"])
            except ValueError as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            print("[strata] other apps now use the shared inference defaults: " + ", ".join(f"{k}={v}" for k, v in shared.items())
                  if shared else "[strata] other apps use their own settings again", flush=True)
            self._json(200, {"shared": bool(shared), "defaults": shared})

        def _sse(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")   # nginx and similar proxies pass each event at once
            self._cors()
            self.end_headers()
            limits = [value for value in (STREAM_WRITE_TIMEOUT_S, self.timeout) if value is not None and value > 0]
            if limits:
                try:
                    self.connection.settimeout(min(limits))
                except OSError:
                    pass



        def _openai(self, req):
            req = svc.with_shared(req, "openai")
            bias_api.normalize(req.get("logit_bias"), len(getattr(svc.tok, "tokens", ())) or None)
            messages, tools, kw = openai_to_messages(req, inkling2=svc.call_format == "inkling2", qwen4=svc.model == qwen4.MODEL)
            self._no_local_images(messages)
            if tool_choice_of(req.get("tool_choice"))[0] == "none":   # as the Responses route: no tools are offered
                tools = None
            force = forced_call(req.get("tool_choice"), tools, call_format=svc.call_format)
            messages, validator = prepare_format(req.get("response_format"), messages)
            if validator is not None and (tools or req.get("strata_mcp")):
                raise ValueError("structured response_format with tools/MCP is not supported")
            svc.load()
            max_req = max_new = int(req.get("max_completion_tokens") or req.get("max_tokens") or 0)   # 0/-1: the rest
            bias_api.validate_request(req, svc.engine, len(getattr(svc.tok, "tokens", ())) or None)
            use_mcp = req.get("strata_mcp") is True and svc.mcp is not None      # Explicit per-request opt-in (serve/mcp.py).
            own = {t.get("name") for t in tools or [] if isinstance(t, dict)}   # #592: a second line of defence
            if use_mcp:
                if not self._own_page("MCP ツールの実行"):   # tools run with the user's rights on this PC
                    return
                svc.mcp.wait(10)                                  # servers still starting (only right after start)
                extra = svc.mcp.template_tools(exclude=own)       # the request's own tools win a name clash
                use_mcp = bool(extra)
                tools = (tools or []) + extra or None
            if force and use_mcp:
                raise ValueError("a forced tool_choice with MCP tools is not supported")
            svc.reasoning_budget(req)                         # a bad value is a 400 before anything is sent
            stop_strings(req)                                 # ... and so is a bad stop / stop_sequences
            check_request_sampling(req)                       # ... and a sampling field of the wrong type
            cancel = threading.Event()
            self._watch_client(cancel)                       # #430 #431 (#1999: before prepare, which can take long)
            ids, thinking, max_new = svc.prepare(messages, tools, kw, max_new, force=force, req=req, cancel=cancel)
            _debug_req("openai", req, messages, tools, max_new, thinking, len(ids))
            run = run_with_mcp(svc, svc.mcp, messages, tools, kw, ids, thinking, max_new, max_req, req, cancel,
                               {t["name"] for t in extra}) if use_mcp else None
            chunks = openai_chunks(svc, req, ids, thinking, tools, max_new, cancel, run=run, force=force)
            if validator is not None:
                chunks = structured_chunks(chunks, validator)
            if not req.get("stream"):
                return self._json(200, openai_collect(chunks))
            self._sse()
            options = req.get("stream_options")
            include_usage = isinstance(options, dict) and options.get("include_usage") is True
            try:
                for c in chunks:
                    if c is None:
                        self.wfile.write(b": keep-alive\n\n")      # an SSE comment: clients ignore it
                    else:
                        frames = (c,)
                        if include_usage and c.get("usage") is not None:
                            finish = {key: value for key, value in c.items() if key != "usage"}
                            usage = {key: c[key] for key in ("id", "object", "created", "model", "usage")}
                            frames = (finish, {**usage, "choices": []})
                        for frame in frames:
                            self.wfile.write(b"data: " + _json_bytes(frame) + b"\n\n")
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
            except OSError:
                cancel.set()                                 # client went away: stop the engine
                chunks.close()
            except EngineDied as e:                          # mid-stream: say so, then end the stream properly
                err = {"error": {"type": "server_error", "message": f"{e}; the next request restarts it"}}
                self.wfile.write(b"data: " + json.dumps(err).encode() + b"\n\ndata: [DONE]\n\n")
            except StructuredOutputError as e:
                err = {"error": {"type": "structured_output_failed", "code": "structured_output_failed", "message": str(e)}}
                self.wfile.write(b"data: " + json.dumps(err).encode() + b"\n\ndata: [DONE]\n\n")
            except ValueError as e:                          # the engine's ERR after the stream started: the
                err = {"error": {"type": "server_error", "message": str(e)}}   # headers are sent, so no 400 now
                self.wfile.write(b"data: " + json.dumps(err).encode() + b"\n\ndata: [DONE]\n\n")

        def _responses_ready(self, req, events):
            """Send a finished Responses result that did not run on the engine."""
            if not req.get("stream"):
                return self._json(200, responses_api.collect(events))
            self._sse()
            try:
                for e in events:
                    self.wfile.write(f"event: {e['type']}\n".encode() + b"data: " +
                                     _json_bytes(e) + b"\n\n")
                    self.wfile.flush()
            except OSError:
                pass

        def _responses(self, req):
            """#451: POST /v1/responses - OpenAI's Responses API, stateless (serve/responses.py), on the chat path.
            Errors use the Responses format; once the stream has started they arrive as a response.failed event."""
            try:
                title = (responses_api.thread_title_events(req, svc.model_for(req))
                         if svc.codex_thread_titles else None)
            except ResponsesError as e:
                return self._json(e.status, e.body())
            if title is not None:
                return self._responses_ready(req, title)
            cancel = threading.Event()
            self._watch_client(cancel)                       # #430 #431 (#1999: before prepare, which can take long)
            try:
                ids, thinking, tools, max_new, asm, validator, req = self._responses_prepare(req, cancel)
            except ClientGone:
                return
            except ResponsesError as e:
                return self._json(e.status, e.body())
            except ModelBusy as e:
                return self._json(409, responses_error_body(str(e), "server_error", code="model_busy"))
            except (GpuBusy, EngineStarting, EngineStuck, EngineDied) as e:
                return self._json(503, responses_error_body(str(e), "server_error", code="server_error"))

            def check(text, finish):
                return validated_json(text, validator, finish)

            def events():
                yield from asm.start()
                done = None
                last_output = time.monotonic()
                for kind, x in svc.run(ids, thinking, tools, max_new, req, cancel):
                    if kind == "ping":
                        last_output = time.monotonic()
                        yield None
                    elif kind == "event":
                        output = asm.feed(x)
                        now = time.monotonic()
                        if output:
                            last_output = now
                            yield from output
                        elif now - last_output >= KEEPALIVE_S:
                            # Custom tool input is held until the call is complete.
                            last_output = now
                            yield None
                    elif kind == "done":
                        done = x
                if done is not None and done["finish"] != "cancel" and not cancel.is_set():
                    yield from asm.finish(done, check)
            items = events()
            if not req.get("stream"):
                try:
                    result = responses_api.collect(items)
                except StructuredOutputError as e:
                    return self._json(502, responses_error_body(str(e), "server_error",
                                                                code="structured_output_failed"))
                except EngineDied as e:
                    return self._json(503, responses_error_body(f"{e}; the next request restarts it", "server_error",
                                                                code="server_error"))
                except EngineNonFinite as e:                 # #879, twice: not the request's fault
                    return self._json(503, responses_error_body(str(e), "server_error", code="server_error"))
                except ValueError as e:                      # the engine's ERR line
                    return self._json(500, responses_error_body(str(e), "server_error", code="server_error"))
                return self._json(200, result)
            self._sse()
            last = time.monotonic()

            def send(e):
                self.wfile.write(f"event: {e['type']}\n".encode() + b"data: " +
                                 _json_bytes(e) + b"\n\n")

            try:
                for e in items:
                    if e is None:
                        # Codex's idle timeout (5 minutes by default) counts events, not SSE comments: while a long
                        # prompt is read, a response.in_progress every 15 s tells it the server is still working
                        if time.monotonic() - last >= 15:
                            send(asm.in_progress())
                            last = time.monotonic()
                        else:
                            self.wfile.write(b": keep-alive\n\n")
                    else:
                        send(e)
                        last = time.monotonic()
                    self.wfile.flush()
            except OSError:
                cancel.set()                                 # client went away: stop the engine
                items.close()
            except EngineDied as e:                          # mid-stream: response.failed, then the stream ends
                self._responses_failed(asm, f"{e}; the next request restarts it", "server_error", send)
            except StructuredOutputError as e:
                self._responses_failed(asm, str(e), "structured_output_failed", send)
            except ValueError as e:                          # the engine's ERR after the stream started
                self._responses_failed(asm, str(e), "server_error", send)

        def _responses_failed(self, asm, message, code, send):
            e = asm.failed(message, code)
            try:
                send(e)
                self.wfile.flush()
            except OSError:
                pass

        def _responses_prepare(self, req, cancel=None):
            req = svc.with_shared(req, "responses")
            responses_api.check_request(req)
            messages = responses_api.input_messages(req)
            tools, names, skipped = responses_api.request_tools(req)
            kw = responses_api.template_kwargs(req, {"reasoning_effort": svc.effort_default()},
                                               inkling2=svc.call_format == "inkling2")
            try:
                self._no_local_images(messages)              # as on the chat route: no file read for a foreign page
            except ValueError as e:
                raise ResponsesError(str(e), "input") from None
            try:
                messages, validator = prepare_format(responses_api.text_format(req), messages, with_tools=bool(tools))
            except ValueError as e:
                raise ResponsesError(str(e).replace("response_format", "text.format"), "text.format") from None
            noted = svc.__dict__.setdefault("hosted_tools_noted", set())   # said once per tool, not per request
            if set(skipped) - noted:
                print(f"[strata] /v1/responses: left out the hosted tools {', '.join(sorted(set(skipped) - noted))} "
                      f"(this server cannot run them)", flush=True)
                noted.update(skipped)
            try:
                svc.reasoning_budget(req)                    # a bad value is a 400 before anything is sent
            except ValueError as e:
                raise ResponsesError(str(e), "reasoning_budget_tokens") from None
            try:
                stop_strings(req)
            except ValueError as e:
                raise ResponsesError(str(e), "stop") from None
            try:
                check_request_sampling(req)                   # the request is also the sampling dict (see below)
            except ValueError as e:                           # its message starts with the field's name: the param
                raise ResponsesError(str(e), str(e).partition(":")[0]) from None
            svc.load()
            # #924 (opt-in): a Codex compaction request is rendered with its conversation's tools, so its prompt
            # starts as the cached one did; the parser and the response keep the request's own tools
            shown = responses_api.prompt_tools(req, tools) if svc.codex_compaction_cache else tools
            try:
                try:
                    ids, thinking, max_new = svc.prepare(messages, shown, kw, req.get("max_output_tokens") or 0, req=req,
                                                          cancel=cancel)
                except ValueError:
                    if shown is tools:
                        raise
                    shown = tools                            # too long with the kept tools: the request as sent
                    ids, thinking, max_new = svc.prepare(messages, shown, kw, req.get("max_output_tokens") or 0, req=req,
                                                          cancel=cancel)
            except ResponsesError:
                raise
            except ValueError as e:                          # too long for the context, an image without vision
                raise ResponsesError(str(e), "input", "context_length_exceeded" if "context" in str(e) else None) \
                    from None
            if svc.codex_compaction_cache:
                responses_api.prompt_made(req, shown)
            _debug_req("responses", req, messages, tools, max_new, thinking, len(ids))
            include = req.get("include") if isinstance(req.get("include"), list) else []
            asm = responses_api.Assembler(req, svc.model_for(req), svc.prompt_size(ids), names,
                                          "reasoning.encrypted_content" in include, validator is not None)
            # the request is also the sampling dict, as on the chat path (temperature, top_p, top_k, seed, ...)
            return ids, thinking, tools, max_new, asm, validator, req

        def _count_tokens(self, req):
            """Anthropic's token count, which Claude Code asks for its context figures: the prompt this server would
            read for the same request, rendered and tokenized - the model does not run."""
            req = svc.with_shared(req, "anthropic")
            messages, tools, kw = anthropic_to_messages(req, svc.anthropic_think_unasked,
                                                        inkling2=svc.call_format == "inkling2")
            if tool_choice_of(req.get("tool_choice"))[0] == "none":
                tools = None
            kw = svc.template_defaults(kw, req)
            stop_strings(req)                                 # the same 400 as the request itself would get
            check_request_sampling(req)                       # ... likewise a sampling field of the wrong type
            svc.clover_request_settings(req)
            svc._note_encoder_off_history(messages)
            self._json(200, {"input_tokens": len(svc.encode_prompt(messages, tools, kw))})

        def _anthropic(self, req):
            req = svc.with_shared(req, "anthropic")
            messages, tools, kw = anthropic_to_messages(req, svc.anthropic_think_unasked,
                                                        inkling2=svc.call_format == "inkling2")
            if not any(m["role"] != "system" for m in messages):
                raise ValueError("messages must include a conversation")
            self._no_local_images(messages)
            if tool_choice_of(req.get("tool_choice"))[0] == "none":   # Anthropic's {"type": "none"}: no tools offered
                tools = None
            force = forced_call(req.get("tool_choice"), tools, call_format=svc.call_format)
            max_new = int(req.get("max_tokens") or 0)                  # 0/-1: the rest of the context
            svc.reasoning_budget(req)                         # a bad value is a 400 before anything is sent
            stop_strings(req)                                 # ... and so is a bad stop / stop_sequences
            check_request_sampling(req)                       # ... and a sampling field of the wrong type
            svc.load()
            cancel = threading.Event()
            self._watch_client(cancel)                       # #430 #431 (#1999: before prepare, which can take long)
            ids, thinking, max_new = svc.prepare(messages, tools, kw, max_new, force=force, req=req, cancel=cancel)
            _debug_req("anthropic", req, messages, tools, max_new, thinking, len(ids))
            events = anthropic_events(svc, req, ids, thinking, tools, max_new, cancel, force=force)
            if not req.get("stream"):
                return self._json(200, anthropic_collect(events))
            self._sse()
            try:
                for item in events:
                    if item is None:
                        self.wfile.write(b": keep-alive\n\n")
                    else:
                        name, e = item
                        self.wfile.write(f"event: {name}\n".encode() + b"data: " +
                                         _json_bytes(e) + b"\n\n")
                    self.wfile.flush()
            except OSError:
                cancel.set()
                events.close()
            except EngineDied as e:                          # mid-stream: Anthropic's error event
                err = {"type": "error", "error": {"type": "api_error", "message": f"{e}; the next request restarts it"}}
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")
            except ValueError as e:                          # the engine's ERR after the stream started
                err = {"type": "error", "error": {"type": "api_error", "message": str(e)}}
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")

    return Handler


class Server(ThreadingHTTPServer):
    # On Windows SO_REUSEADDR lets a second server bind a port that is already serving, and requests then land on
    # either one. Without it the second start fails loudly instead.
    allow_reuse_address = os.name != "nt"
    # socketserver listens with a backlog of 5: a burst of 30-40 clients at once got "connection reset by peer" on the
    # first ones (measured on 4 x R9700, also with one request at a time); the requests wait in the server, not the kernel
    # (STRATA_HTTP_BACKLOG overrides it)
    request_queue_size = max(5, int(os.environ.get("STRATA_HTTP_BACKLOG") or 256))

    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):   # a client that hangs up needs no stack trace
            super().handle_error(request, client_address)

    def server_close(self):
        # the hardware sampler serve() started for this server stops with it (test isolation: every Service a test
        # started used to leave its sampler running, 21 of them after test_responses, which slowed test_parallel's timing)
        tel = getattr(getattr(self, "svc", None), "telemetry", None)
        if tel is not None and hasattr(tel, "close"):
            tel.close()
        super().server_close()


def warn_tight_ram(arena_mib) -> None:
    """The model's experts live in RAM (INFO arena_mib, engine 0.1.10+).  With less than ~6 GB left beside them for the
    system, the engine and this server, Linux ends the engine mid-answer when memory runs out (issue #27) and Windows
    pages to disk; say so at start instead of after a lost answer."""
    if not isinstance(arena_mib, int) or arena_mib <= 0:
        return
    try:
        import psutil
        total = psutil.virtual_memory().total
    except Exception:  # noqa: BLE001 - psutil is optional here
        return
    left = total / 2**30 - arena_mib / 1024
    if left < 6:
        print_diagnostic(f"[strata] RAM 不足の可能性があります。搭載量 {total / 2**30:.1f} GiB に対して"
                         f"モデルの Expert が {arena_mib / 1024:.1f} GiB を使います。処理が遅くなったり停止したりする場合は、"
                         "他のアプリを閉じるか、使用メモリの少ないモデルを選択してください。")


def warn_budget_over_ram(args) -> str | None:
    """#1080: an explicit `--resident-budget-gib N` bigger than the RAM this PC has free (or than its total beside
    ~6 GB for everything else) pushes experts into swap or the file tier: decode that is "dead slow" until the number is
    removed.  A warning at start, never a refusal (recommend, never force).  -> the sentence printed, or None."""
    try:
        budget = float(args[list(args).index("--resident-budget-gib") + 1])
    except (ValueError, IndexError):
        return None
    try:
        import psutil
        vm = psutil.virtual_memory()
        total, free = vm.total / 2**30, vm.available / 2**30
    except Exception:  # noqa: BLE001 - psutil is optional here
        return None
    if budget <= free and budget <= total - 6:
        return None
    msg = (f"Expert 用の RAM 設定は {budget:g} GiB です（--resident-budget-gib）。"
           f"搭載量 {total:.0f} GiB のうち空きは {free:.0f} GiB です。ディスクへの退避による速度低下を防ぐため、"
           "設定値を小さくするか、この引数を外して自動設定にしてください。")
    print("[strata] " + msg, flush=True)
    return msg


DESKTOP_FREE_MIB = 2048          # #560 #516: below this, an AMD card that also drives a Linux desktop can run out
DESKTOP_RESERVE_MIB = 3072       # what kept KDE/Wayland alive beside a full expert cache in both reports


def linux_desktop(env=None) -> bool:
    """A graphical session on Linux (Wayland or X): its compositor, browser and apps take VRAM after the model has."""
    env = os.environ if env is None else env
    return os.name != "nt" and sys.platform != "darwin" and bool(env.get("WAYLAND_DISPLAY") or env.get("DISPLAY"))


def desktop_vram_note(backend, vram_free_mib, args: list, desktop: bool) -> str:
    """#560 #516: on Linux, when the desktop needs VRAM the AMD card does not have, amdgpu moves GPU memory (the expert
    cache, ~24 GB) to system RAM, which the experts already fill - the OOM killer then ends the compositor.  The
    default reserve (700 MiB) is sized for a card without a desktop.  A recommendation, nothing changes: "" when it
    does not apply."""
    if backend != "hip" or not desktop or not isinstance(vram_free_mib, int) or vram_free_mib >= DESKTOP_FREE_MIB:
        return ""
    try:
        reserve = int(args[args.index("--vram-reserve-mib") + 1]) if "--vram-reserve-mib" in args else 700
    except (ValueError, IndexError):
        reserve = 700
    if reserve >= DESKTOP_RESERVE_MIB:
        return ""
    return (f"[strata] モデル読み込み後の空き VRAM は {vram_free_mib} MiB です。"
            "この AMD GPU を画面表示にも使用していて動作が不安定な場合は、"
            f"run.py の起動時に --vram-reserve-mib {DESKTOP_RESERVE_MIB} を指定してください。"
            f"Expert キャッシュに使える容量は約 {(DESKTOP_RESERVE_MIB - reserve) / 1024:.1f} GiB 減ります。")


def lan_addresses() -> list[str]:
    """This PC's IPv4 addresses on its networks (what another device types in), without loopback/link-local."""
    import socket
    first, ips = None, set()
    try:                                                # the address of the default route; sends nothing (UDP)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            first = s.getsockname()[0]
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    ok = lambda ip: ip and not ip.startswith(("127.", "169.254.", "0."))
    return ([first] if ok(first) else []) + sorted(ip for ip in ips if ok(ip) and ip != first)


def host_name(value) -> str:
    """The name in a Host header (or an origin's host[:port]): "Example.com:8080" -> "example.com",
    "[::1]:8095" -> "::1"; "" when it is malformed."""
    v = (value or "").strip().lower()
    if v.startswith("["):
        name, sep, rest = v[1:].partition("]")
        return name if sep and (not rest or (rest[:1] == ":" and rest[1:].isdigit())) else ""
    if v.count(":") == 1:
        v, port = v.split(":")
        if not port.isdigit():
            return ""
    elif ":" in v:                                       # a bare IPv6 address (a config entry)
        return v
    v = v.rstrip(".")
    return v if v and all(c.isalnum() or c in "-._" for c in v) else ""


def _is_ip(name: str) -> bool:
    import ipaddress
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        return False


def _name_in(name: str, names) -> bool:
    """`name` is one of `names`, or below an entry that starts with a dot (".example.com")."""
    return name in names or any(n.startswith(".") and (name.endswith(n) or name == n[1:]) for n in names)


def allowed_hosts_of(value, env: str = "") -> list[str]:
    """The config's allowed_hosts (a name or a list) plus $STRATA_ALLOWED_HOSTS (comma-separated): host names, "*" or
    ".example.com" (it and every name below it).  A scheme, port or path is dropped ("https://a.example.com:8443/"
    -> "a.example.com"); a wrong entry stops the start (ValueError)."""
    items = [] if value in (None, "") else [value] if isinstance(value, str) else value
    if not isinstance(items, list) or not all(isinstance(x, str) for x in items):
        raise ValueError("allowed_hosts: expected a host name or a list of them")
    out = []
    for raw in items + [x for x in env.split(",") if x.strip()]:
        x = raw.strip().lower()
        if x == "*":
            out.append(x)
            continue
        x = x.split("://", 1)[-1].split("/", 1)[0]
        dot = x.startswith(".")
        name = host_name(x[1:] if dot else x)
        if not name:
            raise ValueError(f"allowed_hosts の {raw!r} は無効です。ホスト名を指定してください（例 api.example.com）。")
        out.append("." + name if dot else name)
    return list(dict.fromkeys(out))


def host_names_for(bind_host: str, allowed_hosts=(), trusted_origins=()) -> set[str]:
    """Every name this server answers to besides an IP address: localhost, the address it listens on, the config's
    allowed_hosts and trusted_origins' hosts, and - listening beyond this PC (0.0.0.0 or a LAN address) - this PC's
    name and LAN addresses (the LAN addresses matter for the Origin check, which takes no IP on trust)."""
    names = set(LOOPBACK_NAMES)
    bind = host_name(bind_host)
    if bind and bind not in ("0.0.0.0", "::"):
        names.add(bind)
    if bind not in LOOPBACK_NAMES:
        try:
            pc = socket.gethostname().lower()
            names.update((pc, pc + ".local"))
        except OSError:
            pass
        names.update(("host.docker.internal", *lan_addresses()))
    names.update(x for x in allowed_hosts if x != "*")
    names.update(filter(None, (host_name(o.split("://", 1)[-1]) for o in trusted_origins)))
    return names


def host_allowed(host, names, any_host=False) -> bool:
    """DNS rebinding: a web page of another site whose name its DNS points at 127.0.0.1 reaches this server as the
    same origin, so the browser lets it read every answer.  Its requests carry that site's name in Host, so only
    the names this server answers to pass.  An IP address passes (a page served from an IP is that IP's own page;
    rebinding needs a name), as does "*.localhost" (browsers never ask DNS for it) and a request without a Host
    header (HTTP/1.0 clients; browsers always send one)."""
    if any_host or not (host or "").strip():
        return True
    name = host_name(host)
    return bool(name) and (_is_ip(name) or name == "localhost" or name.endswith(".localhost")
                           or _name_in(name, names))


def key_list(value) -> list[str]:
    """#1344: the keys a server accepts.  --api-key / TINYSTRATA_API_KEY / "api_key" take llama.cpp's form, several keys
    separated by commas ("k1,k2"; spaces around each are dropped), or a list in the config ("api_key": ["k1", "k2"],
    the way to give a key that contains a comma).  A list is taken as it is."""
    if value is None or value == "":
        return []
    if isinstance(value, (list, tuple)):
        return [str(k) for k in value if str(k)]
    return [k.strip() for k in str(value).split(",") if k.strip()]


def api_key_of(value):
    """The key as a client can send it (#725).  An HTTP header loses the spaces and line ends around its value, so a
    key kept with them (a config file or an environment file with CRLF line ends, a quoted " key ") matched no
    request: every client got 401 with the right key.  A value that is only such characters raises ValueError, it
    never means "no key" (#213).  #1344: a config list of keys returns the list (each key stripped, none empty); a
    string stays a string (its commas separate keys, see key_list)."""
    if isinstance(value, (list, tuple)):
        keys = [str(k).strip() for k in value]
        if not keys or any(not k for k in keys):
            raise ValueError("an API key was given but it is empty")
        return keys
    key = "" if value is None else str(value)
    if key and not key_list(key):
        raise ValueError("an API key was given but it is empty")
    return key.strip()


def key_matches(given: str, key) -> bool:
    """given: a header's value as http.server read it, each byte one character.  A key with characters outside ASCII
    arrives as UTF-8 from most clients and as Latin-1 from some; the right key passes in both forms (#725: the
    bytes were re-encoded before, so a UTF-8 key never matched).  Constant-time (#213).  #1344: `key` may name several
    keys (see key_list); the given one must match any, and every key is compared whatever the outcome."""
    raw = given.encode("latin-1", "replace")
    ok = False
    for k in key_list(key):
        ok |= hmac.compare_digest(raw, k.encode())
        try:
            ok |= hmac.compare_digest(raw, k.encode("latin-1"))
        except UnicodeEncodeError:
            pass
    return ok


def origin_allowed(origin: str, host, names, origins=()) -> bool:
    """A browser page's Origin that may use the model without an API key: this server's own page (the Origin is the
    request's own Host), a page on one of the names this server answers to (any port), or an origin the config lists
    (trusted_origins, cors_origins).  Unlike the Host check no IP passes on trust: a page served from any other IP is
    another site.  "null" (a sandboxed frame, a file:// page) does not pass: any site can send it.  An origin of another
    scheme (chrome-extension://, moz-extension://, an Electron app's app://) does: no web site can send one."""
    origin = (origin or "").strip().rstrip("/")
    if origin in origins or "*" in origins:             # cors_origins ["*"]: the config lets every page in
        return True
    scheme, sep, rest = origin.lower().partition("://")
    if not sep or not scheme:
        return False
    if scheme not in ("http", "https"):
        return True
    if host and rest == host.strip().lower():
        return True
    name = host_name(rest)
    return bool(name) and (name in LOOPBACK_NAMES or name.endswith(".localhost") or _name_in(name, names))


def serve(svc: Service, host="127.0.0.1", port=8095) -> ThreadingHTTPServer:
    svc.host_names = host_names_for(host, svc.allowed_hosts, svc.trusted_origins)
    svc.start_telemetry()
    httpd = Server((host, port), make_handler(svc))
    httpd.svc = svc
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def origins_of(value, key: str, wildcard: bool) -> list[str]:
    """#321: a config's origin list ("https://chat.example.com" or a list of them) - scheme://host[:port], no path;
    "*" only where `wildcard` allows it.  A wrong entry stops the start rather than opening less or more than meant."""
    if value is None or value == "" or value == []:
        return []
    items = [value] if isinstance(value, str) else value
    if not isinstance(items, list) or not all(isinstance(x, str) for x in items):
        raise SystemExit(f"[strata] {key}: expected an origin or a list of origins")
    out = []
    for x in items:
        x = x.strip().rstrip("/")
        if x == "*" and wildcard:
            out.append(x)
            continue
        scheme, sep, rest = x.partition("://")
        if scheme not in ("http", "https") or not sep or not rest or "/" in rest or "*" in rest:
            raise SystemExit(f"[strata] {key}: {x!r} is not an origin like https://chat.example.com"
                             + ("" if wildcard else " (no wildcards here)"))
        out.append(x)
    return out


def clean_shared_defaults(d, model: str | None = None) -> dict:
    """The shared inference defaults other apps get (POST /settings): only known keys, each checked; ValueError names a bad one."""
    if d is None:
        return {}
    if not isinstance(d, dict):
        raise ValueError("defaults must be an object")
    out = {}
    policy = thinking_api.capabilities(model) if model else None
    minimum_top_k = 0 if model == "inkling-2-mini" else 1
    for key, value in d.items():
        if value is None or value == "":
            continue
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if key == "reasoning_effort":
            if policy is not None:
                value = thinking_api.normalize_effort(value, policy)
            elif value not in ("none", "low", "medium", "high"):
                raise ValueError("reasoning_effort: none, low, medium or high")
        elif key == "enable_thinking":
            if not isinstance(value, bool):
                raise ValueError("enable_thinking: true or false")
        elif key == "temperature":
            if not number or not 0 <= value <= 2:
                raise ValueError("temperature: 0..2")
        elif key == "top_p":
            if not number or not 0 < value <= 1:
                raise ValueError("top_p: 0 < top_p <= 1")
        elif key == "top_k":
            if not number or value != int(value) or not minimum_top_k <= value <= 64:
                raise ValueError(f"top_k: an integer {minimum_top_k}..64")
            value = int(value)
        elif key in ("seed", "max_tokens"):
            if not number or value != int(value) or value <= 0:
                raise ValueError(f"{key}: a positive integer")
            value = int(value)
        elif key == "reasoning_budget_tokens":                 # #123: 0 means no budget, so 0 is allowed here
            if not number or value != int(value) or value < 0:
                raise ValueError("reasoning_budget_tokens: a whole number of tokens (0: no budget)")
            value = int(value)
        else:
            raise ValueError(f"unknown setting {key!r}")
        out[key] = float(value) if key in ("temperature", "top_p") else value
    if policy is not None:
        if policy["mode"] not in ("effort", "effort_always") and "reasoning_effort" in out:
            out.setdefault("enable_thinking", out.pop("reasoning_effort") != "none")
        if policy["mode"] == "always" and "enable_thinking" in out:
            out["enable_thinking"] = True
    return out


def lift_reasoning_effort_arg(cfg: dict) -> None:
    """#1641: "--reasoning-effort high" in a config's "args" is meant for the thinking level, which is not an engine
    option (the engine stopped at the unknown flag).  It is the config's "reasoning_effort" (none, low, medium or high:
    the level for requests that name none), so the flag is taken out of the engine's arguments and becomes that key
    unless the config already has one; said at startup."""
    args = cfg.get("args")
    if not isinstance(args, list):
        return
    out, value, i = [], None, 0
    while i < len(args):
        a = args[i]
        if a == "--reasoning-effort" and i + 1 < len(args):
            value, i = args[i + 1], i + 2
        elif isinstance(a, str) and a.startswith("--reasoning-effort="):
            value, i = a.partition("=")[2], i + 1
        else:
            out.append(a)
            i += 1
    if value is None:
        return
    cfg["args"] = out
    if cfg.get("reasoning_effort") is None:
        cfg["reasoning_effort"] = value
    print("[strata] '--reasoning-effort' in the config's args is not an engine option: taken out of them. The thinking "
          "level is the config's 'reasoning_effort' key (outside 'args'); it is used as " +
          f"{cfg['reasoning_effort']!r}", flush=True)


def sampling_defaults_from_config(cfg: dict) -> dict:
    """The run config's optional `sampling` block: defaults for the sampling fields a request leaves out, so
    a plain client gets configured sampling instead of greedy.  Supported: temperature, top_p, top_k, min_p,
    presence_penalty, repetition_penalty, frequency_penalty, penalty_last_n, seed. The request fields
    always win - an explicit temperature=0 still means greedy, a field set to null falls back to the default.
    A bad value refuses to start the server (a typo'd config should not quietly change sampling); unknown keys
    are named at startup and ignored."""
    out = {}
    from serve.tinyconfig import (DEFAULT_SAMPLING, LFM2_SAMPLING, GEMMA4_SAMPLING, CLOVER_SAMPLING, TIEL_SAMPLING,
                                  INKLING_SAMPLING)
    from serve.model_download import is_tiel_model
    block = dict(cfg.get("sampling") or {})
    defaults = {"lfm2moe": LFM2_SAMPLING, "gemma4": GEMMA4_SAMPLING,
                "clover_moe": CLOVER_SAMPLING, "inkling2_loop": INKLING_SAMPLING,
                qwen4.ARCH: qwen4.THINKING_SAMPLING}.get(cfg.get("arch"), DEFAULT_SAMPLING)
    if is_tiel_model(cfg.get("model_name")):
        defaults = TIEL_SAMPLING
    block = {**defaults, **{key: value for key, value in block.items() if value is not None}}
    for key, value in block.items():
        if value is None:
            continue
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if key == "temperature":
            if not number or value < 0:
                raise SystemExit(f"[strata] config sampling.temperature={value!r}: expected a number >= 0 (0 = greedy)")
            out[key] = float(value)
        elif key == "top_p":
            if not number or not 0 < value <= 1:
                raise SystemExit(f"[strata] config sampling.top_p={value!r}: expected 0 < top_p <= 1")
            out[key] = float(value)
        elif key == "min_p":
            if not number or not 0 <= value <= 1:
                raise SystemExit(f"[strata] config sampling.min_p={value!r}: expected 0 <= min_p <= 1")
            out[key] = float(value)
        elif key == "top_k":
            minimum_top_k = 0 if cfg.get("arch") == "inkling2_loop" else 1
            if not number or value != int(value) or not minimum_top_k <= value <= 64:
                raise SystemExit(f"[strata] config sampling.top_k={value!r}: the sampled path takes an integer {minimum_top_k}..64")
            out[key] = int(value)
        elif key == "presence_penalty":
            if not number or value < 0:
                raise SystemExit(f"[strata] config sampling.presence_penalty={value!r}: expected a number >= 0")
            out[key] = float(value)
        elif key == "frequency_penalty":
            if not number or value < 0:
                raise SystemExit(f"[strata] config sampling.frequency_penalty={value!r}: expected a number >= 0")
            out[key] = float(value)
        elif key == "repetition_penalty":
            if not number or value <= 0:
                raise SystemExit(f"[strata] config sampling.repetition_penalty={value!r}: expected a number > 0 (1 = off)")
            out[key] = float(value)
        elif key == "penalty_last_n":
            if not number or value != int(value) or value < 0:
                raise SystemExit(f"[strata] config sampling.penalty_last_n={value!r}: expected a non-negative integer")
            out[key] = int(value)
        elif key == "seed":
            if not number or value != int(value) or value <= 0:
                raise SystemExit(f"[strata] config sampling.seed={value!r}: expected a positive integer")
            out[key] = int(value)
        else:
            print(f"[strata] config sampling.{key}={value!r}: unknown key, ignored", flush=True)
    return out


def check_request_sampling(req) -> None:
    """A request's sampling field of the wrong JSON type ("temperature": "0.7", "top_k": 40.0, "seed": true) is a 400
    that names the field, as the same value is through POST /settings or the run config.  Unchecked, the value
    replaced the configured default in run()'s merge and sampling_keys dropped it, so the reply was greedy.  Only
    types are checked: a number (int or float, never bool) for temperature, top_p, min_p and the three penalties; an
    integer (never bool or float) for top_k, penalty_last_n and seed.  Ranges behave as before (a temperature <= 0 is
    greedy, top_k above 64 or 0 is clamped to the 64-candidate sampled path,
    a seed <= 0 is unset), and an absent or null field is not checked."""
    config.clover_request_options(req)
    config.speculation_request_options(req)
    live_stats = (req or {}).get("return_live_stats")
    if live_stats is not None and not isinstance(live_stats, bool):
        raise ValueError("return_live_stats: a boolean")
    if isinstance(req, dict):      # #1819: llama.cpp's names; the OpenAI-style field wins when both are sent
        if req.get("repeat_penalty") is not None and req.get("repetition_penalty") is None:
            req["repetition_penalty"] = req["repeat_penalty"]
        rl = req.get("repeat_last_n")
        if req.get("penalty_last_n") is None and isinstance(rl, int) and not isinstance(rl, bool) and rl > 0:
            req["penalty_last_n"] = rl      # 0 and -1 (off / the whole context) keep the engine's default window
    for key, integer in (("temperature", False), ("top_p", False), ("min_p", False), ("presence_penalty", False),
                         ("frequency_penalty", False), ("repetition_penalty", False), ("top_k", True),
                         ("penalty_last_n", True), ("seed", True)):
        value = (req or {}).get(key)
        if value is None:
            continue
        if isinstance(value, str) and value.strip():      # some clients send numbers as strings: read and used
            try:
                num = float(value)
                num = int(num) if integer and num == int(num) else (num if not integer else None)
                if integer and num is None:
                    raise ValueError
                if not integer and re.fullmatch(r"\s*[+-]?\d+\s*", value):
                    num = int(value)
            except (ValueError, OverflowError):
                raise ValueError(f"{key}: {'an integer' if integer else 'a number'}") from None
            if num != num or num in (float("inf"), float("-inf")):
                raise ValueError(f"{key}: {'an integer' if integer else 'a number'}")
            req[key] = value = num
        if isinstance(value, bool) or not isinstance(value, int if integer else (int, float)):
            raise ValueError(f"{key}: {'an integer' if integer else 'a number'}")


# the API's model name per model family (the GGUF architecture, "arch" in the config) when the config names none
FAMILY_MODEL_NAMES = {"qwen35moe": "qwen3.6-35b-a3b", "lfm2moe": "lfm2.5-24b-a2b", "gemma4": "gemma-4-26b-a4b-it",
                      "clover_moe": "clover-35b-a3b-preview", "inkling2_loop": "inkling-2-mini"}


def default_model_name(cfg: dict) -> str:
    """The configured API name, or TinyStrata's Qwen3.6 model name."""
    from serve.model_download import is_tiel_model
    if is_tiel_model(cfg.get("model_name")):
        return "tiel-coder-35b-a3b"
    return cfg.get("model_name") or FAMILY_MODEL_NAMES.get(cfg.get("arch", "qwen35moe"), FAMILY_MODEL_NAMES["qwen35moe"])


def intel_health_fields(svc) -> dict:
    """Public opt-in runtime identity; existing CUDA/HIP health stays unchanged."""
    if getattr(svc, "backend", None) != "sycl":
        return {}
    from serve.intel_models import MODEL_PROFILES
    profile = getattr(svc, "intel_profile", None)
    fields = {"backend": "sycl", "intel_profile": profile,
              "experimental": profile not in MODEL_PROFILES.values()}
    if getattr(svc, "intel_memory_reserve_supported", False):
        fields["intel_memory_reserve_supported"] = True
    return fields


def intel_feature_fields(svc) -> dict:
    if getattr(svc, "backend", None) != "sycl":
        return {}
    from serve.intel_models import runtime_features
    from serve.intel_backend import canonical_model
    model = canonical_model({"model_name": svc.model,
                             "arch": getattr(svc.engine, "_tinystrata_arch", None) or "qwen35moe"})
    images = svc.vision_available() and getattr(svc.engine, "info", {}).get("vision") == 1
    gemma_mtp = bool(getattr(svc, "intel_gemma_mtp", False))
    return {"features": runtime_features(model, images=images, gemma_mtp=gemma_mtp)}


def configure_model_downloads(svc: Service, cfg: dict, config_path: str | Path):
    """Install the fixed GGUF and image projector before publishing inference readiness."""
    from serve.model_download import (FixedModelBundleDownloader, FixedModelDownloader,
                                      FixedGemma4BundleDownloader, manifest_for_arch, projector_for_arch)
    from serve.model_setup import model_path, prepare_installed_model, resolve_executable, save_settings
    from serve.tinyconfig import wants_vision_assets

    if cfg.get("backend") == "sycl":
        from serve.intel_backend import validate_config
        validate_config(cfg, allow_uninstalled=True)
        from serve.model_setup import validate_intel_executable
        validate_intel_executable(cfg, allow_legacy=True)

    existing = model_path(cfg)
    directory = Path(cfg.get("download_dir") or Path(config_path).parent / "model-files")
    if not directory.is_absolute():
        directory = Path(cfg.get("cwd") or ROOT) / directory
    owned_download = None

    def activate(path: Path, projector: Path | None = None, assistant: Path | None = None, *,
                 engram: Path | None = None):
        if svc.stopping.is_set() or getattr(owned_download, "closed", False):
            raise RuntimeError("the API is stopping")
        if svc.models is not None:
            original = svc.models.profiles.current_id
            with svc.models.download_activation(original) as live:
                if not live:
                    # A selected or already admitted switch owns the runtime.
                    # Completion of the old download must never steal it back.
                    if engram is None:
                        svc.models.prepare_download(original, path, projector, assistant)
                    else:
                        svc.models.prepare_download(original, path, projector, assistant, engram=engram)
                    return
                return activate_current(path, projector, assistant, engram=engram)
        return activate_current(path, projector, assistant, engram=engram)

    def activate_current(path: Path, projector: Path | None = None, assistant: Path | None = None, *,
                         engram: Path | None = None):
        # Reuse an already complete installation, without another resident model.
        # A text-only installation is upgraded only when images are requested.
        if not isinstance(svc.engine, UnavailableEngine):
            current = model_path(cfg)
            if current is not None and current.resolve() == path.resolve():
                if cfg.get("vision_mode") == "no" and svc.vision is None:
                    if cfg.get("arch") == qwen4.ARCH and projector is not None and wants_vision_assets(cfg):
                        # The repaired file needs a fresh receipt even while the
                        # running text engine keeps the encoder ejected.
                        with svc.install_lock:
                            if svc.stopping.is_set() or getattr(owned_download, "closed", False):
                                raise RuntimeError("the API stopped during image projector repair")
                            if svc.models is not None:
                                updated = svc.models.prepare_download(svc.models.active_id, path, projector, engram=engram)
                            else:
                                disk_config = config.load(config_path) if Path(config_path).is_file() else cfg
                                updated = prepare_installed_model(disk_config, config_path, path, projector=projector,
                                                                   projector_verified=True, engram=engram,
                                                                   engram_verified=True)
                            cfg.clear()
                            cfg.update(updated)
                    return
                if cfg.get("vision_mode") != "no" and (svc.vision_available() or
                        (svc.vision_paused_reason == "low_vram" and svc.loaded())):
                    return
            else:
                raise ValueError(f'the downloaded model is verified; restart run.py --model "{path}" '
                                 "to switch from the configured model")
        # A previous activation may have failed before the native engine was
        # installed. Respect a subsequently configured executable on retry.
        latest = config.load(config_path) if Path(config_path).is_file() else cfg
        if cfg.get("backend") == "sycl":
            from serve.intel_backend import validate_config
            if latest.get("backend") != "sycl":
                raise ValueError("An Intel model activation must keep its sycl runtime")
            validate_config(latest, allow_uninstalled=True)
            from serve.model_setup import validate_intel_executable
            validate_intel_executable(latest, allow_legacy=True)
        from serve.tinyconfig import validate
        validate(latest, allow_uninstalled=True)
        # Retain the installer/control API if either native startup fails. Only
        # the successful publication below clears this pending activation flag.
        latest = {**latest, "model_bootstrap": True}
        extra = {}
        if assistant is not None:
            extra.update(assistant=assistant, assistant_verified=True)
        if engram is not None:
            extra.update(engram=engram, engram_verified=True)
        updated = prepare_installed_model(latest, config_path, path, projector=projector, projector_verified=True, **extra)
        if updated.get("arch") == qwen4.ARCH:
            from serve.model_setup import installed_model_path
            if installed_model_path(updated, config_path) is None:
                raise ValueError("the Qwen4 model bundle is incomplete; retry model preparation")
        exe = resolve_executable(updated)
        if exe is None or not Path(exe).is_file():
            raise ValueError("モデルはダウンロード済みですが、推論エンジンが見つかりません。"
                             "TinyStrata の配布ファイルを確認してください。"
                             "自分でビルドした場合は run.py の --exe で実行ファイルを指定できます。")
        want_vision = updated.get("arch") != "lfm2moe" and updated.get("vision_mode") != "no"
        if want_vision and not (updated.get("vision") or updated.get("inkling_vision")):
            raise ValueError("モデルと画像用プロジェクターは確認済みですが、tinystrata-vision が見つかりません。"
                             "画像エンコーダーの配置を確認してください。"
                             "自分でビルドした場合は run.py の --vision-exe で指定できます。")
        tpath = Path(updated["tokenizer"])
        tokenizer = model_tokenizer(tpath)
        template = ChatTemplate(tpath / "chat_template.jinja", clover_vision=want_vision and clover_vision_enabled(updated))
        effort = effort_end_args(updated, str(exe), tokenizer)
        literals = literal_tags(getattr(tokenizer, "control_tokens", ()))
        stop_ids = tokenizer_stop_ids(tokenizer)
        name, defaults = default_model_name(updated), sampling_defaults_from_config(updated)
        env = child_env(updated)
        memory_reserve_supported = False
        memory_budget_supported = False
        if updated.get("backend") == "sycl":
            from serve.intel_backend import canonical_model
            from serve.intel_memory_reserve import allocation_budget_supported, environment, supported
            from serve.model_setup import validate_intel_executable
            env = environment(env, config_path, model=canonical_model(updated))
            proof = validate_intel_executable(updated, allow_legacy=True)
            memory_reserve_supported = supported(proof)
            memory_budget_supported = allocation_budget_supported(proof)
        candidate = StrataEngine(str(exe), engine_args(updated) + (effort or []), cwd=updated.get("cwd"),
                                 log=updated.get("log"), env=env, lazy=True)
        candidate.hip_adapter = getattr(svc, "hip_adapter", None)
        candidate.silence_s = engine_silence_s(updated)
        image_candidate = (Vision(vision_config(updated, env),
                                  log=open(updated["log"], "a", encoding="utf-8") if updated.get("log") else None,
                                  env=vision_env(updated, env), lazy=True, model_cfg=updated,
                                  hip_adapter=candidate.hip_adapter)
                           if updated.get("vision") else None)
        bind_image_policy(candidate, updated, image_candidate)
        if getattr(svc, "telemetry", None) is not None and hasattr(candidate, "gpu_busy"):
            candidate.gpu_busy = lambda: (svc.telemetry.snapshot()["now"].get("gpu_util") or 0) >= 10
        # In bootstrap, requests remain 503 until the native process is ready.
        # Build all tokenizer-derived fields before publishing the complete bundle.
        with svc.fifo:
            try:
                # Never keep two copies of the language model in VRAM during an
                # upgrade from a running text-only installation.
                if not isinstance(svc.engine, UnavailableEngine):
                    svc.engine.close()
                    if svc.vision is not None:
                        svc.vision.shutdown()
                    svc.engine, svc.vision = UnavailableEngine(), None
                    svc.model_available = False
                svc.check_load_policy()
                if image_candidate is not None:
                    try:
                        image_candidate.restart()
                    except (RuntimeError, OSError) as error:
                        print(f"[tinystrata] images are unavailable: {error}; continuing with text only", flush=True)
                candidate.restart()
                from serve.intel_gemma_mtp import configured, resolution, validate_actual
                if configured(updated):
                    validate_actual(candidate.info, resolution(updated)["resolved_mtp"])
                if image_candidate is not None and not image_contract_ready(candidate):
                    raise ValueError("この推論エンジンは画像入力に対応していません。画像対応版の TinyStrata を使用してください。")
                with svc.install_lock:
                    if svc.stopping.is_set() or getattr(owned_download, "closed", False):
                        raise RuntimeError("the API stopped while the model was loading")
                    # Persist ordinary startup only once native loading really
                    # succeeds. DLL/OOM failures must retain the control API on
                    # the next launch instead of retrying eager startup first.
                    updated.pop("model_bootstrap", None)
                    save_settings(config_path, updated)
                    svc.engine.close()
                    svc.engine, svc.tok, svc.template = candidate, tokenizer, template
                    svc.template_tokens = dict(getattr(tokenizer, "template_tokens", {}))
                    svc.call_format = getattr(template, "call_format", "function")
                    svc.vision = image_candidate
                    svc.model, svc.sampling_defaults = name, defaults
                    svc.default_enable_thinking = updated.get("enable_thinking", True)
                    svc.default_max_tokens = updated.get("max_tokens", 32768)
                    if updated.get("backend") == "sycl":
                        from serve.intel_gemma_mtp import configured, resolution
                        svc.intel_gemma_mtp = configured(updated)
                        svc.intel_gemma_mtp_resolved = resolution(updated)["resolved_mtp"] if svc.intel_gemma_mtp else 0
                        svc.intel_memory_reserve_supported = memory_reserve_supported
                        from serve import intel_chunks
                        svc.intel_chunk_supported = intel_chunks.managed(updated) and intel_chunks.supported(proof)
                        svc.intel_allocation_budget_supported = memory_budget_supported
                    svc.literals, svc.stop_ids = literals, stop_ids
                    svc.effort_end = bool(effort)
                    svc.last_request_at = time.time()
                    cfg.clear()
                    cfg.update(updated)
                    if svc.models is not None:
                        with svc.models._lock:
                            svc.models.profiles.update(svc.models.profiles.current_id, updated)
                    svc.model_available = True
            except BaseException:
                candidate.close()
                if image_candidate is not None:
                    image_candidate.shutdown()
                raise
        svc.start_idle_unload()
        print("[tinystrata] verified model" + (" and image encoder" if svc.vision_available() else "") +
              " loaded; inference API ready", flush=True)

    from serve.intel_gemma_mtp import wants_assistant
    vision_assets = wants_vision_assets(cfg)
    if cfg.get("arch") == qwen4.ARCH:
        from serve import proofread_model
        from serve.model_download import FixedQwen4BundleDownloader
        from serve.model_setup import qwen4_artifacts_ready, qwen4_projector_asset_ready, qwen4_projector_ready, qwen4_trunk_ready
        projector_ready = qwen4_projector_asset_ready if cfg.get("vision_mode") == "no" else qwen4_projector_ready
        complete = qwen4_artifacts_ready(cfg, config_path) and (not vision_assets or projector_ready(cfg, config_path))
        proofread = proofread_model.include_in_download(cfg)
        if complete and proofread and not proofread_model.model_installed(config_path):
            # Adding the CPU weights must never restart an active Qwen engine.
            svc.downloads = proofread_model.ProofreadDownloader(directory)
        else:
            svc.downloads = FixedQwen4BundleDownloader(directory, proofread=proofread,
                    on_ready=lambda model, engram, projector=None: activate(model, projector, engram=engram),
                    vision=vision_assets, split_trunk=cfg.get("backend") == "sycl" and not qwen4_trunk_ready(cfg, config_path),
                    existing_paths=(existing,) if existing is not None else ())
        svc.downloads.configure_managed_repair(directory, incomplete=not complete)
    elif cfg.get("backend") == "sycl" and cfg.get("arch") == "gemma4" and wants_assistant(cfg) and vision_assets:
        projector = (cfg.get("vision") or {}).get("mmproj") or cfg.get("vision_mmproj")
        assistant = cfg.get("draft_model")
        svc.downloads = FixedGemma4BundleDownloader(directory, on_ready=activate,
                    existing_paths=(existing,) if existing is not None else (),
                    projector_paths=(Path(projector),) if projector else (),
                    assistant_paths=(Path(assistant),) if assistant else ())
    elif cfg.get("backend") == "sycl" and cfg.get("arch") == "gemma4" and wants_assistant(cfg):
        from serve.model_download import FIXED_GEMMA4_ASSISTANT
        assistant = cfg.get("draft_model")
        svc.downloads = FixedModelBundleDownloader(directory,
                    on_ready=lambda target, draft: activate(target, None, draft),
                    existing_paths=(existing,) if existing is not None else (),
                    projector_paths=(Path(assistant),) if assistant else (),
                    _manifests=(manifest_for_arch("gemma4", cfg.get("model_name")), FIXED_GEMMA4_ASSISTANT))
    elif cfg.get("backend") == "sycl" and vision_assets and projector_for_arch(cfg.get("arch", "qwen35moe"), cfg.get("model_name")) is not None:
        projector = (cfg.get("vision") or {}).get("mmproj") or cfg.get("vision_mmproj")
        svc.downloads = FixedModelBundleDownloader(directory, on_ready=activate,
                    existing_paths=(existing,) if existing is not None else (),
                    projector_paths=(Path(projector),) if projector else (),
                    _manifests=(manifest_for_arch(cfg.get("arch", "qwen35moe"), cfg.get("model_name")),
                                projector_for_arch(cfg.get("arch", "qwen35moe"), cfg.get("model_name"))))
    elif cfg.get("backend") == "sycl":
        svc.downloads = FixedModelDownloader(directory, on_ready=activate,
                    existing_paths=(existing,) if existing is not None else (),
                    _manifest=manifest_for_arch(cfg.get("arch", "qwen35moe"), cfg.get("model_name")))
    elif cfg.get("arch") == "gemma4":
        projector = (cfg.get("vision") or {}).get("mmproj") or cfg.get("vision_mmproj")
        assistant = cfg.get("draft_model")
        svc.downloads = FixedGemma4BundleDownloader(directory, on_ready=activate,
                    existing_paths=(existing,) if existing is not None else (),
                    projector_paths=(Path(projector),) if projector else (),
                    assistant_paths=(Path(assistant),) if assistant else ())
    elif cfg.get("arch") in ("clover_moe", "inkling2_loop") and vision_assets:
        projector = (cfg.get("vision") or {}).get("mmproj") or cfg.get("vision_mmproj")
        svc.downloads = FixedModelBundleDownloader(directory, on_ready=activate,
                    existing_paths=(existing,) if existing is not None else (),
                    projector_paths=(Path(projector),) if projector else (),
                    _manifests=(manifest_for_arch(cfg["arch"], cfg.get("model_name")),
                                projector_for_arch(cfg["arch"], cfg.get("model_name"))))
    elif cfg.get("arch") in ("lfm2moe", "clover_moe", "inkling2_loop"):
        svc.downloads = FixedModelDownloader(directory, on_ready=activate,
                                             existing_paths=(existing,) if existing is not None else (),
                                             _manifest=manifest_for_arch(cfg["arch"], cfg.get("model_name")))
    else:
        projector = (cfg.get("vision") or {}).get("mmproj") or cfg.get("vision_mmproj")
        svc.downloads = FixedModelBundleDownloader(directory, on_ready=activate,
                                                   existing_paths=(existing,) if existing is not None else (),
                                                   projector_paths=(Path(projector),) if projector else (),
                                                   _manifests=(manifest_for_arch(cfg.get("arch", "qwen35moe"), cfg.get("model_name")),
                                                               projector_for_arch(cfg.get("arch", "qwen35moe"), cfg.get("model_name"))))
    owned_download = svc.downloads
    return owned_download


def main() -> int:
    from serve.stdio import configure_utf8_stdio

    configure_utf8_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", choices=["mock", "tinystrata"], default="mock")
    ap.add_argument("--config", help="engine config (JSON: exe, args, cwd, tokenizer, model_name)")
    ap.add_argument("--host", default=None,
                    help="the address to listen on: 127.0.0.1 = this PC only (the default), 0.0.0.0 = also other devices "
                         "on your network (set an API key); also \"host\" in the config")
    ap.add_argument("--script", action="append",
                    help="the mock engine's answer (default: a short greeting); given more than once, requests get "
                         "them in turn and the last one repeats")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--gpu", type=int, help="one GPU index in the selected backend's device list")
    ap.add_argument("--tokenizer", default=str(ROOT / "pack/full/tokenizer"),
                    help="pack tokenizer directory (falls back to a byte tokenizer if absent)")
    ap.add_argument("--fit-max-tokens", action="store_true",
                    help="clamp max_tokens to the remaining context instead of rejecting the request "
                         "(default: reject with 400, like llama.cpp; also \"fit_max_tokens\": true in the config)")
    ap.add_argument("--api-key", type=config.explicit_api_key,
                    help="require this key on /v1/* (Authorization: Bearer ... or x-api-key); also $TINYSTRATA_API_KEY. "
                         "Several keys: separate them with commas (key1,key2), as llama.cpp does")
    ap.add_argument("--mcp-config", help="a JSON file with MCP servers in Claude Desktop's format ({\"mcpServers\": "
                                         "{...}}); API requests can use their tools (also \"mcp_servers\" in "
                                         "the config)")
    ap.add_argument("--lazy", action="store_true", help="start the API unloaded (the engine and the vision encoder start with the first request)")
    ap.add_argument("--idle-unload", type=float, default=None, metavar="SECONDS",
                    help="unload the model after this many seconds without requests, so other programs (games, other "
                         "model servers) can use the VRAM; the next request loads it again (also \"idle_unload_s\" "
                         "in the config; default: never)")
    ap.add_argument("--min-free-vram-mib", type=int, default=None,
                    help="load an unloaded model only when this much VRAM is free, else answer 503 (also "
                         "\"min_free_vram_mib\" in the config; default: always load)")
    ap.add_argument("--before-load", help="a command run before the model is loaded again (e.g. to unload another "
                                          "server's model; also \"before_load\" in the config, a string or a list)")
    ap.add_argument("--slot-save-path", default=None, metavar="DIR",
                    help="enable POST /slots/0?action=save|restore {\"filename\": NAME} (llama-server's API): the "
                         "conversation the engine holds, to or from DIR/NAME (also \"slot_save_path\" in the config)")
    a = ap.parse_args()
    if a.engine == "tinystrata" and not a.config:
        ap.error("--engine tinystrata needs --config")
    from serve.install_guard import assert_installation_ready
    try:
        assert_installation_ready(a.config)
    except ValueError as error:
        ap.error(str(error))
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8-sig")) if a.config else {}   # Notepad adds a BOM
    # Validate before loading any model, starting tools or opening a listener.
    # Strata's key belongs to another product, even when both are installed.
    a.host = a.host or cfg.get("host") or "127.0.0.1"
    legacy_key_present = bool(os.environ.pop("STRATA_API_KEY", None))
    explicit = a.api_key if a.api_key is not None else os.environ.get(config.API_KEY_ENV)
    try:
        if explicit is not None and not explicit.strip():
            raise ValueError("empty key")
        api_key = api_key_of(explicit if explicit is not None else cfg.get("api_key"))
    except ValueError:
        ap.error('APIキーが空です。--api-key、TINYSTRATA_API_KEY、設定の api_key を確認してください。')
    if legacy_key_present and not api_key and a.host.lower() not in LOOPBACK_NAMES:
        # A previously protected network listener must not silently become public on upgrade.
        ap.error("外部公開時は本家Strataのキーを引き継げません。TINYSTRATA_API_KEY または api_key を設定してください。")

    runtime_config_changed = False
    settings_migrated = False
    if a.engine == "tinystrata" and a.config and cfg.get("arch") == "inkling2_loop":
        from serve.model_setup import installed_model_path, migrate_managed_model, prepare_installed_model
        original = cfg
        cfg = migrate_managed_model(cfg, a.config)
        if cfg.get("model_source") == "managed":
            model = installed_model_path(cfg)
            if model is None:
                cfg = {**cfg, "model_bootstrap": True}
                cfg.pop("tokenizer", None)
            elif cfg.get("args") != original.get("args"):
                try:
                    cfg = prepare_installed_model(cfg, a.config, model)
                except ValueError as error:
                    ap.error(str(error))
        runtime_config_changed = cfg != original
    if a.engine == "tinystrata" and cfg.get("backend") == "hip":
        from serve.hip_runtime import migrate_installed_runtime
        migrated_runtime = migrate_installed_runtime(cfg, a.config)
        if migrated_runtime is not cfg:
            cfg = migrated_runtime
            runtime_config_changed = True

    if (a.engine == "tinystrata" and a.config and cfg.get("arch") == qwen4.ARCH and
            qwen4.managed_mtp(cfg) and
            qwen4.mtp_pack(cfg, allow_uninstalled=True) is None):
        from serve.model_setup import (installed_model_path, model_path, prepare_installed_model,
                                       qwen4_can_prepare_from_disk)
        if qwen4_can_prepare_from_disk(cfg, a.config):
            try:
                candidate = {**cfg}
                candidate.pop("model_bootstrap", None)
                cfg = prepare_installed_model(candidate, a.config, model_path(cfg))
            except (OSError, ValueError) as error:
                print(f"[strata] Qwen4 preparation can be retried from Model Management: {error}", flush=True)
        if installed_model_path(cfg, a.config) is None:
            cfg = {**cfg, "model_bootstrap": True}
            cfg.pop("tokenizer", None)
        runtime_config_changed = True

    if a.engine == "tinystrata" and cfg.get("backend") == "sycl":
        from serve.intel_backend import validate_config
        from serve.model_setup import installed_model_path, intel_managed_primary
        try:
            if a.config and intel_managed_primary(cfg, a.config) and installed_model_path(cfg, a.config) is None:
                cfg = {**cfg, "model_bootstrap": True}
                cfg.pop("tokenizer", None)
            validate_config(cfg, allow_uninstalled=cfg.get("model_bootstrap") is True)
        except ValueError as error:
            ap.error(str(error))
    lift_reasoning_effort_arg(cfg)
    bootstrap = a.engine == "tinystrata" and cfg.get("model_bootstrap") is True
    if a.engine == "tinystrata":
        from serve.tinyconfig import migrate_settings, validate
        try:
            cfg, migrated = migrate_settings(cfg)
            from serve.backend import configure_backend
            cfg = configure_backend(cfg)
            validate(cfg, allow_uninstalled=bootstrap)
            settings_migrated = bool(migrated and a.config)
        except ValueError as e:
            ap.error(str(e))
    if a.gpu is not None:
        cfg["gpu"] = int(a.gpu)
        if cfg["gpu"] < 0:
            ap.error("--gpu requires a non-negative device index")
        cfg.pop("hip_ordinal", None)
    if a.engine == "tinystrata" and cfg.get("arch") == qwen4.ARCH:
        from serve.model_setup import resolve_executable
        try:
            qwen4.validate_runtime(cfg, resolve_executable(cfg))
        except ValueError as error:
            ap.error(str(error))
    if a.engine == "tinystrata" and cfg.get("backend") == "sycl":
        from serve.intel_backend import validate_config
        candidate = dict(cfg)
        if a.min_free_vram_mib is not None:
            candidate["min_free_vram_mib"] = a.min_free_vram_mib
        if a.slot_save_path is not None:
            candidate["slot_save_path"] = a.slot_save_path
        try:
            validate_config(candidate, allow_uninstalled=bootstrap)
            from serve.model_setup import validate_intel_executable
            validate_intel_executable(candidate, allow_legacy=True)
        except ValueError as error:
            ap.error(str(error))
    try:                                                # before the minutes of loading: is the port free?
        Server((a.host, a.port), BaseHTTPRequestHandler).server_close()
    except OSError as e:
        ap.error(listen_problem(a.host, a.port, e))
    if cfg.get("tokenizer"):
        a.tokenizer = cfg["tokenizer"]
    tok = ByteTokenizer()
    tpath = Path(a.tokenizer)
    if a.engine == "tinystrata" and not bootstrap and not (tpath / "vocab.json").exists():
        ap.error(f"the model's tokenizer is missing ({tpath / 'vocab.json'}); run run.py --model MODEL.gguf")
    if (tpath / "vocab.json").exists():
        tok = model_tokenizer(tpath)
    hub = hub_from_config(cfg, a.mcp_config)            # before the minutes of loading: a bad entry stops here
    if runtime_config_changed or settings_migrated:
        from serve.model_setup import save_settings
        # Publish one validated final configuration, preserving the original
        # pre-upgrade .bak even when settings and runtime both migrate.
        save_settings(a.config, cfg)
        if settings_migrated:
            print("[tinystrata] migrated API configuration and automatic available-VRAM allocation; "
                  "other settings were retained and the earlier config was backed up.", flush=True)

    # Move the telemetry probe ahead of the first load. Live switches share
    # its identity only while the HIP runtime and device selection match.
    telemetry_env = child_env(cfg) if cfg.get("backend") == "hip" and os.name == "nt" else None
    hip_devices = None
    if telemetry_env is not None:
        try:
            from serve.windows_amd_telemetry import hip_cards
            hip_devices = hip_cards(telemetry_env)
        except Exception:  # Missing telemetry must not prevent startup.
            hip_devices = []
    hip_adapter = vision_memory.selected_hip_adapter(telemetry_env, hip_devices)
    if bootstrap:
        effort_end = None
        engine, vision = UnavailableEngine(), None
        sampling_defaults = sampling_defaults_from_config(cfg)
        print("[tinystrata] model not ready; the API starts now. POST /v1/model/download installs the fixed model.",
              flush=True)
    elif a.engine == "tinystrata":
        vision = None
        env = telemetry_env if telemetry_env is not None else child_env(cfg)
        if cfg.get("backend") == "sycl":
            from serve.intel_backend import canonical_model
            from serve.intel_memory_reserve import environment
            env = environment(env, a.config, model=canonical_model(cfg))
        sampling_defaults = sampling_defaults_from_config(cfg)
        if sampling_defaults:
            pretty = ", ".join(f"{k}={v}" for k, v in sampling_defaults.items())
            print(f"[strata] sampling defaults from the config: {pretty}", flush=True)
        lazy = a.lazy or cfg.get("lazy_load") is True
        if cfg.get("vision"):
            print("loading the vision encoder ..." if not lazy else
                  "vision encoder unloaded; it starts with the model ...", flush=True)
            vcfg = vision_config(cfg, env)
            vision = Vision(vcfg, log=open(cfg["log"], "a", encoding="utf-8") if cfg.get("log") else None,
                            env=vision_env(cfg, env), lazy=lazy, model_cfg=cfg, hip_adapter=hip_adapter)
        print("model unloaded; the first request loads it ..." if lazy else
              "loading the model (the first start takes a minute or two) ...", flush=True)
        warn_budget_over_ram(engine_args(cfg) if "args" in cfg else [])      # #1080
        # a relative "exe" is the config's cwd's: Windows' CreateProcess resolves "engine/strata.exe" against nothing
        # it is told about (WinError 2), so it is made absolute here
        exe = cfg["exe"] if os.path.isabs(cfg["exe"]) else os.path.abspath(os.path.join(cfg.get("cwd") or ".", cfg["exe"]))
        try:
            silence = engine_silence_s(cfg)             # #481: checked before the (minutes-long) start
        except ValueError as e:
            raise SystemExit(f"[strata] config {e}")
        try:
            effort_end = effort_end_args(cfg, exe, tok)  # #458
        except ValueError as e:
            raise SystemExit(f"[strata] config {e}")
        engine = StrataEngine(exe, engine_args(cfg) + (effort_end or []), cwd=cfg.get("cwd"), log=cfg.get("log"),
                              env=env, lazy=True)
        engine.hip_adapter = hip_adapter
        bind_image_policy(engine, cfg, vision)
        if not lazy:
            try:
                engine.restart(tries=1)
            except BaseException:
                if vision is not None:
                    vision.shutdown()
                raise
        engine.silence_s = silence                      # an attribute of its own: restart() keeps it
        if vision is not None and not lazy and not image_contract_ready(engine):
            engine.close()
            vision.shutdown()
            raise SystemExit("[tinystrata] この推論エンジンは画像入力に対応していません。画像対応版の TinyStrata を使用してください。")
        warn_tight_ram(engine.info.get("arena_mib"))
        note = desktop_vram_note(cfg.get("backend"), engine.info.get("vram_free_mib"), engine.spawn[1],
                                 linux_desktop()) if cfg.get("backend") != "sycl" else None
        if note:                                        # #560 #516: account for desktop VRAM use
            print(note, flush=True)
    else:
        effort_end = None
        engine, vision, sampling_defaults = MockEngine(tok, a.script or [
            "Thinking about it.</think>\n\nHello from the mock engine."]), None, {}
    # the model's own chat template (exported with its tokenizer), else the original model's
    tpl = tpath / "chat_template.jinja"
    if a.engine == "tinystrata" and not bootstrap and not tpl.is_file():
        engine.close()
        ap.error("The model chat template is missing; run run.py --model MODEL.gguf again")
    svc = Service(engine, tok, ChatTemplate(tpl if tpl.exists() else ROOT / "serve/chat_template.jinja",
                                          clover_vision=bool(vision) and clover_vision_enabled(cfg)),
                  model_name=default_model_name(cfg), vision=vision,
                  sampling_defaults=sampling_defaults,
                  fit_max_tokens=cfg.get("fit_max_tokens") is True, force_fit_max_tokens=a.fit_max_tokens,
                  generation_defaults=cfg)
    if cfg.get("prevent_sleep") is not None and not isinstance(cfg["prevent_sleep"], bool):
        raise SystemExit(f"[strata] config \"prevent_sleep\" must be true or false, not {cfg['prevent_sleep']!r}")
    from serve.keepawake import KeepAwake
    svc.keep_awake = KeepAwake.create(cfg.get("prevent_sleep") is True)      # #1727: opt-in, Windows only
    if cfg.get("reasoning_effort") is not None:         # #1641: the thinking level of requests that name none
        try:
            policy = thinking_api.capabilities(svc.model)
            svc.config_effort = (thinking_api.normalize_effort(cfg["reasoning_effort"], policy) if policy else
                                 clean_shared_defaults({"reasoning_effort": cfg["reasoning_effort"]}).get("reasoning_effort"))
        except ValueError as e:
            raise SystemExit(f"[strata] config {e}")
        if svc.config_effort:
            print(f"[strata] thinking level: {svc.config_effort} (reasoning_effort in the config; a request, or the "
                  "shared inference defaults shared with other apps, can set its own)", flush=True)
    svc.codex_thread_titles = cfg.get("codex_thread_titles") is True    # #923: opt-in, off by default
    svc.codex_compaction_cache = cfg.get("codex_compaction_cache") is True   # #924: opt-in, off by default
    try:
        svc.set_aliases(cfg.get("aliases"))             # #297: other names the model answers to
    except ValueError as e:
        raise SystemExit(f"[strata] config {e}")
    if svc.aliases:
        print(f"[strata] model aliases: {', '.join(svc.aliases)}", flush=True)
    svc.api_key = api_key
    if not svc.api_key and "api_key" in cfg:             # #569: written, but empty: the server has none (a warning, not a stop)
        print("[strata] the api_key in the config is empty: this server has no API key (anyone who can reach it can "
              "use it); set one, or leave api_key out", file=sys.stderr, flush=True)
    svc.cors_origins = origins_of(cfg.get("cors_origins"), "cors_origins", wildcard=True)
    svc.trusted_origins = origins_of(cfg.get("trusted_origins"), "trusted_origins", wildcard=False)
    try:
        svc.allowed_hosts = allowed_hosts_of(cfg.get("allowed_hosts"), os.environ.get("STRATA_ALLOWED_HOSTS", ""))
    except ValueError as e:
        raise SystemExit(f"[strata] config {e}")
    if svc.allowed_hosts:
        print("[strata] Host check off: any name reaches this server (allowed_hosts \"*\")" if "*" in svc.allowed_hosts
              else f"[strata] also answers to the host names {', '.join(svc.allowed_hosts)} (allowed_hosts)", flush=True)
    if svc.cors_origins:
        print(f"[strata] CORS on /v1/* for {', '.join(svc.cors_origins)}"
              + ("" if svc.api_key or "*" not in svc.cors_origins else
                 " - WARNING: any web page may use the model (no API key)"), flush=True)
    svc.idle_unload_s = a.idle_unload if a.idle_unload is not None else float(cfg.get("idle_unload_s") or 0)
    svc.min_free_vram_mib = a.min_free_vram_mib if a.min_free_vram_mib is not None else \
        int(cfg.get("min_free_vram_mib") or 0)
    svc.before_load = a.before_load or cfg.get("before_load") or None
    try:
        svc.before_load_timeout_s = float(cfg.get("before_load_timeout_s") or svc.before_load_timeout_s)
    except (TypeError, ValueError):
        print("[strata] \"before_load_timeout_s\" in the config is not a number; using "
              f"{svc.before_load_timeout_s:g} s", flush=True)
    svc.before_load_ignore_failure = cfg.get("before_load_ignore_failure") is True
    svc.before_load_strict = cfg.get("before_load_strict") is True
    # --slot-save-path is relative to the working directory the server was started in; the config's slot_save_path
    # to the config's "cwd" (the engine's folder) when it has one.  Either way the engine gets an absolute path.
    if a.slot_save_path or cfg.get("slot_save_path"):
        try:
            svc.slot_save_path = slot_save_dir(a.slot_save_path) if a.slot_save_path else \
                slot_save_dir(cfg["slot_save_path"], cfg.get("cwd"))
        except (ValueError, OSError) as e:
            raise SystemExit(f"[strata] {e}")
        print(f"[strata] slot save/restore on: {svc.slot_save_path} (session files are kept until deleted: "
              "about 1.2 GB per 63K-token conversation; restore only files this server wrote)", flush=True)
    mode = str(cfg.get("anthropic_thinking") or "model")   # #278: "on_request" = only when the request asks
    if mode not in ("model", "on_request"):
        raise SystemExit(f"[strata] config anthropic_thinking must be \"model\" or \"on_request\", not {mode!r}")
    svc.anthropic_think_unasked = mode == "model"
    recovery = cfg.get("tool_call_recovery", False)     # opt-in: see OutputParser's recover
    if not isinstance(recovery, bool):
        raise SystemExit(f"[strata] config \"tool_call_recovery\" must be true or false, not {recovery!r}")
    svc.tool_call_recovery = recovery
    etu = cfg.get("env_to_user", False)                # opt-in: see frontend._env_to_user
    if not isinstance(etu, bool):
        raise SystemExit(f"[strata] config \"env_to_user\" must be true or false, not {etu!r}")
    import serve.frontend as _frontend
    _frontend.ENV_TO_USER = etu
    rs = cfg.get("repeat_stop_tokens", REPEAT_STOP_TOKENS)   # #606: opt-out with 0
    if isinstance(rs, bool) or not isinstance(rs, int) or rs < 0:
        raise SystemExit(f"[strata] config \"repeat_stop_tokens\" must be a whole number >= 0 (0 = off), not {rs!r}")
    svc.repeat_stop_tokens = rs
    svc.effort_end = bool(effort_end)                   # #458: "effort_position": "end" with an engine that has it
    if cfg.get("reasoning_budget_tokens") is not None:  # #123: a default thinking budget for every request
        try:
            svc.reasoning_budget_tokens = cfg["reasoning_budget_tokens"]
            budget = svc.reasoning_budget({})
        except ValueError as e:
            raise SystemExit(f"[strata] config {e}")
        if budget:
            print(f"[strata] thinking budget: {budget} tokens (reasoning_budget_tokens; a request can set its own)",
                  flush=True)
    recovery = cfg.get("reasoning_loop_recovery", False)   # #728: false (default) | "stop" | "recover" (true)
    if recovery is True:
        recovery = "recover"
    if recovery is not False and recovery not in ("stop", "recover"):
        raise SystemExit("[strata] config \"reasoning_loop_recovery\" must be false, \"stop\" or \"recover\", "
                         f"not {recovery!r}")
    svc.reasoning_loop_recovery = recovery
    svc.gpu_indices = gpu_list(cfg)
    svc.gpu_index = (svc.gpu_indices or [0])[0]
    svc.backend = cfg.get("backend")                    # "hip": the AMD cards' readings come from sysfs (#301)
    svc.telemetry_env = telemetry_env
    svc.hip_devices = hip_devices
    svc.hip_adapter = hip_adapter
    if a.config:                                        # the shared inference defaults shared with other apps, from last time
        svc.shared_path = str(Path(a.config).with_suffix("")) + ".shared-settings.json"
        try:
            svc.shared = clean_shared_defaults(json.loads(Path(svc.shared_path).read_text(encoding="utf-8")), svc.model)
            if svc.shared:
                print("[strata] other apps use the shared inference defaults: " +
                      ", ".join(f"{k}={v}" for k, v in svc.shared.items()), flush=True)
        except (OSError, ValueError):
            svc.shared = {}
    if hub is not None:
        import atexit
        svc.mcp = hub
        print(f"[strata] starting {len(hub.servers)} MCP server{'s' * (len(hub.servers) != 1)} for API requests: "
              f"{', '.join(hub.servers)}", flush=True)
        hub.start()
        atexit.register(hub.close)                      # the servers Strata started end with it
    if a.engine == "tinystrata" and a.config:
        from serve.proofread import Proofreader
        svc.proofreader = Proofreader(a.config, svc.backend or "cuda")
        configure_model_downloads(svc, cfg, a.config)
        svc.models = ModelSwitcher(svc, cfg, a.config, sys.modules[__name__])
    httpd = serve(svc, host=a.host, port=a.port)
    svc.start_idle_unload()
    here = "127.0.0.1" if a.host in ("0.0.0.0", "", "::") else a.host
    print(f"ready: http://{here}:{a.port}/v1  (OpenAI: /v1/chat/completions, Anthropic: /v1/messages, "
          f"context {engine.max_context} tokens{', images paused (low memory)' if svc.vision_paused_reason else ', images on' if svc.vision_available() else ''}"
          f"{', API key required' if svc.api_key else ''})", flush=True)
    print("       Press Ctrl+C to stop the API and engine", flush=True)
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        # issue #26: reachable from other devices - say at which address, and what can still block it
        ips = lan_addresses()
        for ip in ips:
            print(f"       from other devices: http://{ip}:{a.port}/v1", flush=True)
        if not ips:
            print("       from other devices: http://<this PC's IP address>:" + str(a.port) + "/v1", flush=True)
        if not svc.api_key:
            print("       WARNING: no API key - anyone on your network can use this model. Add \"api_key\": \"...\" "
                  "to the config (clients send it as their API key)", flush=True)
        if os.name == "nt":
            print("       nothing arrives? Windows Firewall blocks it until allowed: accept its prompt for Python, or run "
                  "in an admin PowerShell:\n         New-NetFirewallRule -DisplayName \"TinyStrata " + str(a.port) + "\" "
                  "-Direction Inbound -Protocol TCP -LocalPort " + str(a.port) + " -Action Allow -Profile Private\n"
                  "       (and set this network to Private in Windows' network settings)", flush=True)
    # #96: docker stop sends SIGTERM, which Python ignores by default, so the container's PID 1 would be killed after
    # the grace period with the engine still running. SIGTERM takes Ctrl+C's path below (QUIT to the engine).
    # SIGINT keeps Python's own handler, so Ctrl+C and a second Ctrl+C work as before.
    def on_sigterm(signum, frame):
        raise KeyboardInterrupt
    try:
        signal.signal(signal.SIGTERM, on_sigterm)
    except (ValueError, OSError, AttributeError):         # not the main thread
        pass
    try:
        while True:
            time.sleep(1)                               # Windows never delivers Ctrl+C to an untimed Event.wait()
    except KeyboardInterrupt:
        print("\n[strata] stopping (Ctrl+C again to end the engine at once) ...", flush=True)
        with svc.install_lock:
            svc.stopping.set()
        closers = [httpd.shutdown, svc.models.close if svc.models is not None else
                   svc.downloads.close if svc.downloads is not None else None,
                   lambda: svc.engine.close() if hasattr(svc.engine, "close") else None,
                   lambda: svc.vision.shutdown() if svc.vision is not None else None,
                   hub.close if hub is not None else None]
        for close in filter(None, closers):
            try:
                close()
            except EngineStuck as e:
                print(f"[strata] shutdown: {e}", flush=True)
            except KeyboardInterrupt:                   # a second Ctrl+C: don't wait for the engine to free its memory
                if getattr(svc.engine, "proc", None):
                    svc.engine.proc.kill()
        try:
            from serve import cache_drop
            cache_drop.drop_after_exit(svc.engine)       # opt-in (STRATA_DROP_CACHE_ON_EXIT=1), default unchanged
        except Exception as e:  # noqa: BLE001 - never block the exit
            print(f"[strata] could not release the model files' cache: {e}", flush=True)
        print("[strata] stopped", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
