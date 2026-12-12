"""Private, text-only TinyStrata service for the Win32 window.

One process per window. The UI owns its lifetime and both pipes. No browser,
network listener, history database, external tools or second API process.
"""
from __future__ import annotations

import base64
import os
from pathlib import Path
import queue
import sys
import threading
import traceback
from types import SimpleNamespace


MAX_LINE = 16 * 1024 * 1024


def write_event(output, tag, text=""):
    output.write(tag.encode("ascii") + b" " + base64.b64encode(text.encode("utf-8")) + b"\n")
    output.flush()


class Commands:
    """Read independently of model loading and decoding. EOF means the owner left."""

    def __init__(self):
        self.closing = threading.Event()
        self.pending = queue.Queue()

    def read(self, source):
        # The UI submits at most one turn at a time. Associate cancellation
        # with SEND as soon as it arrives, even if the next line is STOP.
        cancel = threading.Event()
        try:
            while line := source.readline(MAX_LINE + 1):
                if not line.endswith(b"\n"):
                    raise ValueError("Invalid desktop command size")
                tag, _, data = line.rstrip(b"\r\n").partition(b" ")
                if tag == b"QUIT":
                    break
                if tag == b"STOP":
                    cancel.set()
                    continue
                if tag not in (b"NEW", b"SEND", b"SELECT"):
                    raise ValueError("Unknown desktop command")
                value = base64.b64decode(data, validate=True).decode("utf-8")
                if tag == b"SEND":
                    cancel = threading.Event()
                self.pending.put((tag, value, cancel))
        except (ValueError, OSError) as error:
            print(f"Desktop pipe closed: {error}", file=sys.stderr)
        finally:
            self.closing.set()
            cancel.set()
            self.pending.put((b"QUIT", "", cancel))


def stream_turn(svc, history, text, cancel, emit):
    """Use the API's chat template, inference defaults, budgets and cancellation."""
    from serve import server

    user = {"role": "user", "content": text}
    answer = []
    rate = None
    with svc.models.admit():
        if cancel.is_set():
            return
        req = svc.with_shared({"messages": [*history, user], "stream": True,
                               "reasoning_budget_tokens": 8192}, "openai")
        messages, tools, kw = server.openai_to_messages(req, inkling2=svc.call_format == "inkling2")
        svc.load()
        try:
            ids, thinking, limit = svc.prepare(messages, tools, kw, req["max_tokens"], req=req, cancel=cancel)
            for chunk in server.openai_chunks(svc, req, ids, thinking, tools, limit, cancel):
                if chunk is None or cancel.is_set():
                    continue
                delta = chunk["choices"][0]["delta"]
                if delta.get("reasoning_content"):
                    emit("THINK", delta["reasoning_content"])
                if delta.get("content"):
                    answer.append(delta["content"])
                    emit("TEXT", delta["content"])
                if chunk.get("timings"):
                    rate = chunk["timings"].get("predicted_per_second")
        finally:
            svc.drop_embeddings()
    if not cancel.is_set():
        if not answer:
            raise ValueError("The model stopped before producing an answer.")
        history.extend((user, {"role": "assistant", "content": "".join(answer)}))
    return f"{rate:.1f} tok/s" if rate else ""


def select_model(svc, model, closing, emit):
    emit("LOADING", model)
    if closing.is_set():
        return
    if model == svc.models.active_id and svc.model_available:
        svc.load(retry_vision=True)
    else:
        state = svc.models.start(model)
        while state["switching"]:
            if closing.wait(.05):
                return
            state = svc.models.status()
        if state["error"] or not state["loaded"] or state["model"] != model:
            raise RuntimeError(state["error"] or "The selected model did not load.")
    if not closing.is_set():
        print(f"Native desktop ready: {model}, context {svc.engine.max_context}", flush=True)
        emit("READY", model)


def session(svc, commands, emit):
    from ui.launch import MODEL_LABELS, MODELS

    if commands.closing.is_set():
        return
    models = [item["id"] for item in svc.models.catalog()
              if item.get("installed") is True and item.get("management", {}).get("complete") is not False]
    if not models:
        emit("EMPTY")
        return
    for model in models:
        emit("MODEL", model + "\t" + MODEL_LABELS.get(MODELS.get(model), model))
    active = svc.models.active_id
    select_model(svc, active if active in models else models[0], commands.closing, emit)
    history = []
    while not commands.closing.is_set():
        tag, value, cancel = commands.pending.get()
        if tag == b"QUIT" or commands.closing.is_set():
            return
        if tag == b"NEW":
            history.clear()
        elif tag == b"SELECT":
            try:
                if value not in models:
                    raise ValueError("Model is not installed.")
                select_model(svc, value, commands.closing, emit)
            except Exception as error:
                if not svc.loaded():
                    raise
                emit("READY", svc.models.active_id)
                emit("ERROR", str(error))
        elif tag == b"SEND":
            try:
                metrics = stream_turn(svc, history, value, cancel, emit)
            except Exception as error:
                if not cancel.is_set():
                    traceback.print_exc()
                    emit("ERROR", str(error))
                    continue
            if not commands.closing.is_set():
                if cancel.is_set():
                    emit("CANCELLED")
                else:
                    emit("DONE", metrics)


def in_use(python):
    """The installation's own embedded interpreter may be serving another client.

    Check process identity regardless of saved ports or model readiness. Never
    send an unload or stop to the other application's API.
    """
    import psutil

    for proc in psutil.process_iter(["pid", "name"]):
        if proc.pid == os.getpid() or (proc.info["name"] or "").lower() != python.name.lower():
            continue
        try:
            if Path(proc.exe()).resolve() == python.resolve():
                return True
        except (psutil.Error, OSError):
            continue
    return False


def run(commands, emit):
    from portable_ui import PortableLauncher, WORK, installed_backend
    from ui.launch import launch_lock, profile_path

    WORK.mkdir(parents=True, exist_ok=True)
    with launch_lock(WORK / ".tinystrata-ui-launch.lock") as acquired:
        if not acquired:
            emit("BUSY")
            return
        launcher = PortableLauncher(SimpleNamespace(port=None, api_port=None, model_family=None,
                                                   backend=installed_backend()))
        if in_use(launcher.python):
            emit("BUSY")
            return
        if commands.closing.is_set():
            return
        config = profile_path(launcher.runtime, launcher.family, launcher.backend)
        launcher.prepare_api(config)
        if commands.closing.is_set():
            return
        from serve import server

        # Build the catalog first. Loading here is explicit even for a lazy
        # profile, and an empty installation never starts a native engine.
        status = server.main(["--engine", "tinystrata", "--config", str(config), "--lazy"],
                             local_session=lambda svc: session(svc, commands, emit))
        if status:
            raise RuntimeError(f"Service startup failed ({status})")


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    os.environ.pop("STRATA_API_KEY", None)
    # Keep diagnostics (including native writes to fd 1) off the protocol pipe.
    with os.fdopen(os.dup(1), "wb") as output:
        os.dup2(2, 1)

        def emit(tag, text=""):
            write_event(output, tag, text)

        commands = Commands()
        # A separate descriptor avoids a blocked reader owning sys.stdin's
        # buffer lock when a busy/empty worker exits before the UI does.
        def receive():
            with os.fdopen(os.dup(0), "rb") as source:
                commands.read(source)

        threading.Thread(target=receive, name="desktop-input", daemon=True).start()
        try:
            run(commands, emit)
        except (Exception, SystemExit) as error:
            if not commands.closing.is_set():
                traceback.print_exc()
                emit("FATAL", str(error) or type(error).__name__)
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
