"""Explicit Japanese copy editing for completed Qwen4 answers. No chat API hooks."""
from __future__ import annotations

import http.client
import json
import os
import re
import secrets
import socket
import subprocess
import threading
import time

from serve import proofread_model, proofread_runtime, proofread_text, qwen4_runtime
from serve.stdio import print_diagnostic
from serve.winjob import start_contained


# Classify the requested output, not the source material.
_LANGUAGE = r'(?:英語|英文|中国語|韓国語|外国語|簡体字|繁体字|[ァ-ヺー]{1,32}語|英中|日英)'
_FORMAT = r'(?:JSONL?|YAML|XML|CSV|TSV)'
_NEGATED = re.compile(
    rf'(?:{_LANGUAGE}|{_FORMAT}(?:形式)?|英訳|和訳|翻訳)\s*'
    r'(?:ではな[くい]|じゃな[くい]|(?:を|は)?(?:しない|せず|不要|使わ(?:ず|ない)))', re.IGNORECASE)
_FOREIGN_OR_STRUCTURED = re.compile(
    r'翻訳|英訳|和訳|語訳|原文のまま|逐語|(?<![仕内])訳[しすせ]|原語|訳文|'
    r'日本語に(?:直し|訳|翻|変換)|(?:原文|そのまま|一字一句|全文)を?引用|引用(?:文)?(?:だけ|のみ)|'
    rf'{_LANGUAGE}\s*(?:に(?!ついて)|で|へ|表記|版|併記|のみ|の(?:まま|文章|文面|回答|返事|文書|表現|出力)|も|と日本語|を(?:併記|含め|使って|残))|'
    r'\b(?:in(?:to)?\s+(?:english|chinese|korean|french|spanish|german)|verbatim|translat\w*)\b|'
    rf'{_FORMAT}\s*(?:形式|フォーマット|ファイル)?\s*(?:で|に(?:変換|して)|として|のみ|を(?:作|出力|返)|出力|が欲|$)|'
    rf'(?:\b(?:output|return|in|as|to)\s+(?:valid\s+)?|(?:書式|出力|形式)\s*[:：は]){_FORMAT}', re.IGNORECASE)


def _strings(req, key, count, total, length):
    items = req.get(key, [])
    if (not isinstance(items, list) or len(items) > count
            or not all(isinstance(s, str) and 0 < len(s) <= length for s in items)
            or sum(map(len, items)) > total):
        raise ValueError(f"invalid {key}")
    return items


def validate(req):
    if req.get("model") != qwen4_runtime.MODEL:
        raise ValueError("proofreading requires " + qwen4_runtime.MODEL)
    if set(req) - {"model", "query", "text", "protected_terms", "sources"}:
        raise ValueError("send only the completed answer, query and optional protection data")
    for key in ("text", "query"):
        if not isinstance(req.get(key), str) or len(req[key]) > 131072:
            raise ValueError(f"invalid {key}")
    _strings(req, "protected_terms", 2048, 2048 * 128, 128)
    _strings(req, "sources", 256, 2_000_000, 2_000_000)


def _eligible(text, query):
    if not query.strip() or not text.strip() or _FOREIGN_OR_STRUCTURED.search(_NEGATED.sub("", query)):
        return False
    if re.search(r"<(?:think|tool_call|tool_response|function_call)(?:\s|>)|<\|im_start\|>", text):
        return False
    if text.lstrip().startswith(("{", "[", '"')):
        try:
            json.loads(text)
        except (ValueError, RecursionError):
            pass
        else:
            return False
    return True


class _CPU:
    """A private, authenticated llama.cpp process. No proxy, GPU or remote downloads."""

    def __init__(self, model):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.key, self.alias = secrets.token_hex(32), secrets.token_hex(16)
        threads = str(min(12, os.cpu_count() or 1))
        exe = proofread_runtime.runtime_path()
        args = [str(exe), "-m", str(model), "--host", "127.0.0.1", "--port", str(self.port),
                "--offline", "--no-webui", "--alias", self.alias, "--device", "none", "-ngl", "0",
                "-t", threads, "-tb", threads, "-c", "4096", "-np", "1", "--jinja",
                "--reasoning", "off", "--reasoning-budget", "0",
                "--chat-template-kwargs", '{"enable_thinking":false}']
        env = {k: v for k, v in os.environ.items()
               if not k.upper().startswith(("LLAMA_", "GGML_", "STRATA_", "TINYSTRATA_"))}
        env.update(LLAMA_API_KEY=self.key, CUDA_VISIBLE_DEVICES="-1")
        self.proc = start_contained(args, cwd=exe.parent, env=env, require_job=True,
                                    creationflags=subprocess.CREATE_NO_WINDOW, stdin=subprocess.DEVNULL,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.ready = False

    def alive(self):
        return self.proc.poll() is None

    def close(self):
        for end in (self.proc.terminate, self.proc.kill):
            if not self.alive():
                return
            try:
                end()
                self.proc.wait(timeout=3)
            except (OSError, subprocess.TimeoutExpired):
                pass
        if self.alive():
            raise OSError("CPU worker did not exit")

    def _request(self, path, body=None):
        if not self.alive():
            raise InterruptedError
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2 if body is None else 90)
        try:
            headers = {"Authorization": "Bearer " + self.key, "Content-Type": "application/json"}
            conn.request("GET" if body is None else "POST", path,
                         None if body is None else json.dumps(body).encode(), headers)
            response = conn.getresponse()
            if response.status != 200:
                raise OSError("CPU worker not ready")
            return json.loads(response.read(1024 * 1024))
        finally:
            conn.close()

    def wait_ready(self, stop):
        end = time.monotonic() + 90
        while self.alive() and time.monotonic() < end and not stop():
            try:
                data = self._request("/v1/models")["data"]
                if any(m.get("id") == self.alias for m in data):
                    self.ready = True
                    return
            except (OSError, http.client.HTTPException):
                pass
            time.sleep(.15)
        raise InterruptedError

    def invoke(self, messages, schema, limit):
        result = self._request("/v1/chat/completions", {
            "model": self.alias, "messages": messages, "seed": 11, "temperature": 0,
            "max_tokens": limit, "cache_prompt": True,
            "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}})
        choice = result["choices"][0]
        msg = choice["message"]
        if choice.get("finish_reason") != "stop" or msg.get("reasoning_content"):
            return ""
        return msg.get("content", "")


class Proofreader:
    """One CPU slot per API. Only an explicit load pins it between requests."""

    def __init__(self, config_path, backend):
        self.config_path = config_path
        self.supported = bool(config_path and proofread_model.supported(backend))
        self._lock = threading.RLock()
        self._slot = threading.Lock()
        self._epoch = threading.Event()
        self._worker = None
        self._keep = self._loading = self._failed = False

    def status(self):
        model = self.supported and proofread_model.model_ready(self.config_path)
        runtime = self.supported and proofread_runtime.runtime_ready()
        with self._lock:
            worker = self._worker
            loaded = bool(worker and worker.alive() and worker.ready)
            state = ("unavailable" if not model or not runtime else "failed" if self._failed else
                     "ready" if loaded else "loading" if self._loading else "unloaded")
            return {"version": 1, "supported": self.supported, "model_ready": model,
                    "runtime_ready": runtime, "ready": model and runtime, "loaded": loaded, "status": state}

    def _close(self):
        if self._worker:
            try:
                self._worker.close()
            except (OSError, subprocess.TimeoutExpired):
                # Retain the original process handle for a later shutdown attempt.
                self._failed = True
                print_diagnostic("[tinystrata] CPU 清書プロセスの終了を確認できません。")
                return False
            self._worker = None
        return True

    def unload(self):
        # Never wait for a long inference or a file hash before signalling cancellation.
        with self._lock:
            self._epoch.set()
            self._epoch = threading.Event()
            self._keep = self._loading = self._failed = False
            return self._close()

    def _ensure(self, stop):
        if stop():
            raise InterruptedError
        if not self.status()["ready"]:
            return None
        with self._lock:
            if stop():
                raise InterruptedError
            if self._failed and self._worker and not self._close():
                raise OSError("CPU worker still stopping")
            if not self._worker or not self._worker.alive():
                self._worker = _CPU(proofread_model.model_path(self.config_path))
                self._failed = False
            worker = self._worker
        if not worker.ready:
            worker.wait_ready(stop)
        return worker

    def _recover(self, epoch, error):
        with self._lock:
            if not epoch.is_set():
                self._failed = True
                self._close()
                print_diagnostic(f"[tinystrata] 日本語清書を中止しました ({type(error).__name__})")

    def _warm(self, epoch):
        with self._slot:
            try:
                self._ensure(epoch.is_set)
            except Exception as exc:
                self._recover(epoch, exc)
            finally:
                with self._lock:
                    if not epoch.is_set():
                        self._loading = False

    def load(self):
        if not self.supported:
            return self.status()
        with self._lock:
            self._keep = True
            if not self._loading and not (self._worker and self._worker.alive() and self._worker.ready):
                self._loading, self._failed = True, False
                threading.Thread(target=self._warm, args=(self._epoch,), daemon=True,
                                 name="proofread-load").start()
        return self.status()

    def clean(self, req, cancelled):
        validate(req)
        start = time.monotonic()
        text, query = req["text"], req["query"]

        def result(status, output=text):
            return {"status": status, "text": output, "changed": output != text,
                    "elapsed_ms": round((time.monotonic() - start) * 1000)}

        if not self.supported:
            return result("unavailable")
        epoch = self._epoch

        def stop():
            return cancelled() or epoch.is_set() or time.monotonic() - start >= 120

        try:
            if not _eligible(text, query):
                return result("skipped")
            mask = proofread_text.protected_ranges(text, req.get("protected_terms", ()))
            spans = proofread_text.candidates(text, [query, *req.get("sources", ())], protected=mask)
            if not spans:
                return result("unchanged")
            while not self._slot.acquire(timeout=.1):
                if stop():
                    return result("cancelled")
                if not self._loading:
                    return result("busy")
            try:
                worker = self._ensure(stop)
                if not worker:
                    return result("unavailable")
                # A cancelled HTTP request cannot interrupt a blocking CPU inference on its own.
                done = threading.Event()

                def watch():
                    while not done.wait(.2):
                        if stop():
                            with self._lock:
                                if not done.is_set() and self._worker is worker:
                                    self._close()
                            return

                threading.Thread(target=watch, daemon=True, name="proofread-cancel").start()
                try:
                    output = proofread_text.proofread(text, spans, worker.invoke, stop, protected=mask)
                finally:
                    done.set()
                if stop():
                    return result("cancelled")
                return result("changed" if output != text else "unchanged", output)
            except Exception as exc:
                self._recover(epoch, exc)
                return result("cancelled" if stop() else "failed")
            finally:
                try:
                    with self._lock:
                        if not self._keep:
                            self._close()
                finally:
                    self._slot.release()
        except Exception as exc:
            print_diagnostic(f"[tinystrata] 日本語清書をスキップしました ({type(exc).__name__})")
            return result("failed")
