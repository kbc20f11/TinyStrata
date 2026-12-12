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
LIBRARY_COMMANDS = (b"LIST", b"DOWNLOAD", b"PAUSE", b"DELETE", b"UNLOAD", b"SELECT")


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
                if tag not in (b"NEW", b"SEND") and tag not in LIBRARY_COMMANDS:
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


def saved_family(path, backend):
    """Only a catalog ID can be restored. Never interpret the file as a path."""
    from ui.launch import INTEL_PROFILES, MODELS
    try:
        family = MODELS.get(path.read_text(encoding="utf-8").strip())
    except (OSError, UnicodeError):
        return None
    return family if backend != "sycl" or family in INTEL_PROFILES else None


def installed(row):
    return row.get("installed") is True and row.get("management", {}).get("complete") is not False


class Library:
    """Use the same admission rules, downloads and owned files as the API."""

    def __init__(self, svc, closing, emit, preference=None):
        self.svc = svc
        self.models = svc.models
        self.closing, self.emit, self.preference = closing, emit, preference
        self.transfers = {}
        self.target = None
        self.first_install = False
        self.poll_failed = False

    def refresh(self):
        from ui.launch import MODEL_LABELS, MODELS

        rows = {row["id"]: row for row in self.models.catalog()}
        if not rows:
            raise RuntimeError("The model catalog is unavailable.")
        lines = []
        for model, row in rows.items():
            mgmt = row.get("management", {})
            job = self.transfers.get(model, {})
            active = model == self.models.active_id
            if self.target == model:
                state = "downloading" if job["state"] == "downloading" else "verifying"
            elif installed(row):
                state = "loaded" if active and self.svc.loaded() else "installed"
            elif job.get("state") == "error":
                state = "failed"
            elif job.get("state") == "cancelled":
                state = "paused"
            else:
                # A projector shared with another model is not a partial transfer.
                state = "partial" if row.get("installed") or mgmt.get("deletable_bytes") else "missing"
            total = job.get("total_bytes") or mgmt.get("download_bytes", 0)
            size = mgmt.get("disk_bytes") if installed(row) else total
            can_download = not self.target and mgmt.get("can_download") is True
            can_delete = not self.target and not active and mgmt.get("can_delete") is True
            lines.append("\t".join(map(str, (model, MODEL_LABELS.get(MODELS.get(model), model), state,
                                             size or total, job.get("bytes_downloaded", 0),
                                             int(can_download), int(can_delete), int(active), total))))
        self.emit("CATALOG", "\n".join(lines))
        return rows

    def select(self, model):
        self.first_install = False
        self.emit("LOADING", model)
        if self.closing.is_set():
            return
        if model == self.models.active_id and self.svc.model_available:
            self.svc.load(retry_vision=True)
        else:
            state = self.models.start(model)
            while state["switching"]:
                if self.closing.wait(.05):
                    return
                state = self.models.status()
            if state["error"] or not state["loaded"] or state["model"] != model:
                raise RuntimeError(state["error"] or "The selected model did not load.")
        if self.closing.is_set():
            return
        if self.preference:
            temp = self.preference.with_suffix(f".{os.getpid()}.tmp")
            try:
                temp.write_text(model, encoding="utf-8")
                temp.replace(self.preference)
            except OSError as error:
                self.emit("NOTICE", str(error))
        print(f"Native desktop ready: {model}, context {self.svc.engine.max_context}", flush=True)
        self.emit("READY", model)

    def restore(self, error, attempted):
        # A failed switch may have rolled back. Never tell the UI that
        # a model is ready (or missing) based on the attempted selection.
        rows = self.refresh()
        if self.svc.loaded():
            self.emit("READY", self.models.active_id)
        else:
            choices = [model for model, row in rows.items() if installed(row)]
            if choices:
                retry = next((m for m in (self.models.active_id, attempted) if m in choices), choices[0])
                self.emit("UNLOADED", retry)
            else:
                self.emit("EMPTY")
        self.emit("NOTICE", str(error))

    def initial(self):
        rows = self.refresh()
        choices = [model for model, row in rows.items() if installed(row)]
        if not choices:
            self.first_install = True
            self.emit("EMPTY")
            return
        active = self.models.active_id
        self.command(b"SELECT", active if active in choices else choices[0])

    def progress(self, job):
        model = self.target
        self.poll_failed = False
        self.transfers[model] = job
        if job["state"] in ("ready", "cancelled", "error"):
            # The controller forbids activation until the download thread has
            # actually exited, even after publishing its terminal state.
            if self.models.status().get("downloading") is True:
                return
            self.target = None
        rows = self.refresh()
        if job["state"] == "error":
            self.emit("NOTICE", job.get("error") or "Model download failed.")
        elif job["state"] == "ready" and self.first_install and installed(rows[model]):
            self.command(b"SELECT", model)

    def change(self, tag, model):
        if tag == b"LIST":
            return
        if tag == b"UNLOAD":
            result = self.svc.unload()
            if result not in ("unloaded", "not loaded"):
                raise RuntimeError(f"Cannot unload model ({result})")
            self.first_install = False
            self.emit("UNLOADED", self.models.active_id)
            return
        row = next((r for r in self.models.catalog() if r["id"] == model), None)
        if not row:
            raise ValueError("Unknown model.")
        mgmt = row.get("management", {})
        if tag == b"DOWNLOAD":
            if self.target or mgmt.get("can_download") is not True:
                raise ValueError("Cannot download this model.")
            job = self.models.download(model, start=True)
            self.target = model
            return job
        if tag == b"DELETE":
            if self.target or self.models.active_id == model or mgmt.get("can_delete") is not True:
                raise ValueError("Cannot delete this model.")
            self.models.delete(model)
            self.transfers.pop(model, None)
        elif tag == b"SELECT":
            if model == self.target or not installed(row):
                raise ValueError("Model is not installed.")
            self.select(model)

    def command(self, tag, model):
        try:
            if tag in (b"POLL", b"PAUSE"):
                if model != self.target:
                    raise ValueError("This download is no longer running.")
                job = self.models.download(model, cancel=tag == b"PAUSE")
            else:
                job = self.change(tag, model)
            if job is not None:
                self.progress(job)
                return
        except Exception as error:
            if tag in (b"SELECT", b"UNLOAD"):
                self.restore(error, model)
                return
            if tag == b"POLL":
                if self.poll_failed:
                    return
                self.poll_failed = True
            self.emit("NOTICE", str(error))
        if not self.closing.is_set():
            rows = self.refresh()
            if tag == b"DELETE" and not any(map(installed, rows.values())):
                self.emit("EMPTY")


def session(svc, commands, emit, preference=None):
    if commands.closing.is_set():
        return
    library = Library(svc, commands.closing, emit, preference)
    library.initial()
    history = []

    # Keep transfers responsive during a long prefill or response. Only a
    # single generation may own the conversation and switcher lease.
    def generate(text, cancelled):
        try:
            metrics = stream_turn(svc, history, text, cancelled, emit)
        except Exception as error:
            if not cancelled.is_set():
                traceback.print_exc()
                emit("ERROR", str(error))
                return
        if not commands.closing.is_set():
            if cancelled.is_set():
                emit("CANCELLED")
            else:
                emit("DONE", metrics)

    generation = None
    try:
        while not commands.closing.is_set():
            try:
                tag, value, cancel = commands.pending.get(timeout=.5 if library.target else None)
            except queue.Empty:
                tag, value = b"POLL", library.target
            if tag == b"QUIT" or commands.closing.is_set():
                break
            if generation and tag not in (b"LIST", b"DOWNLOAD", b"PAUSE", b"POLL"):
                generation.join()
                generation = None
            if tag == b"NEW":
                history.clear()
            elif tag == b"SEND":
                generation = threading.Thread(target=generate, args=(value, cancel), name="desktop-generation")
                generation.start()
            else:
                library.command(tag, value)
    finally:
        if generation:
            generation.join()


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
        backend = installed_backend()
        preference = WORK / "native-model.txt"
        launcher = PortableLauncher(SimpleNamespace(port=None, api_port=None, backend=backend,
                                                   model_family=saved_family(preference, backend)))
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
                             local_session=lambda svc: session(svc, commands, emit, preference))
        if status:
            raise RuntimeError(f"Service startup failed ({status})")


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    os.environ.pop("STRATA_API_KEY", None)
    # Keep diagnostics (including native writes to fd 1) off the protocol pipe.
    with os.fdopen(os.dup(1), "wb") as output:
        os.dup2(2, 1)
        output_lock = threading.Lock()

        def emit(tag, text=""):
            with output_lock:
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
