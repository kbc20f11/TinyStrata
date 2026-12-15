"""Launch the installed chat in its WebView2 window and own its lifetime."""
from __future__ import annotations

import base64
from contextlib import contextmanager
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import traceback
from types import SimpleNamespace

import psutil

from ui.launch import owns_listener


def write_event(output, tag, text=""):
    output.write(tag.encode("ascii") + b" " + base64.b64encode(text.encode("utf-8")) + b"\n")
    output.flush()


@contextmanager
def update_channel(env, backend, emit, closing):
    """A private one-way handle for the owned UI. Never read commands from disk."""
    import msvcrt

    reader, writer = os.pipe()
    def receive():
        with os.fdopen(reader, "rb") as pipe:
            for line in iter(lambda: pipe.readline(112), b""):
                if closing.is_set() or not re.fullmatch(rb"v\d{1,5}(?:\.\d{1,5}){3} [0-9a-f]{64}\n", line):
                    return
                emit("UPDATE", line[:-1].decode("ascii") + " " + backend)

    try:
        handle = msvcrt.get_osfhandle(writer)
        os.set_handle_inheritable(handle, True)
        env["TINYSTRATA_UPDATE_PIPE"] = str(handle)
        info = subprocess.STARTUPINFO(lpAttributeList={"handle_list": [handle]})
        yield {"startupinfo": info}
    except BaseException:
        os.close(reader)
        raise
    finally:
        os.close(writer)
    threading.Thread(target=receive, name="desktop-update", daemon=True).start()


def in_use(python):
    """Do not take over a browser session, even on a non-default port."""
    for proc in psutil.process_iter(["pid", "name"]):
        if proc.pid == os.getpid() or (proc.info["name"] or "").lower() != python.name.lower():
            continue
        try:
            if Path(proc.exe()).resolve() == python.resolve():
                return True
        except (psutil.Error, OSError):
            continue
    return False


def release(launcher):
    """Use the normal unload path, even if just the image encoder remains.

    Never act on a PID from disk. The host's private job also covers children
    started by the retry page, crashes and cancellation during model loading.
    """
    from portable_ui import api_headers
    from ui.launch import MODELS, request_json

    child = launcher._startup_api
    if not owns_listener(child, launcher.api_port):
        return
    try:
        health = request_json(launcher.api_port, "/health", timeout=1)
        if launcher.selected_api_identity(health):
            family = MODELS[health["model"]]
            if family != launcher.family:
                launcher.family = family
                if launcher.backend == "sycl":
                    launcher.intel_profile = health["intel_profile"]
                launcher.save_settings()
    except Exception:
        traceback.print_exc()
    headers = api_headers(child.args[child.args.index("--config") + 1])
    if owns_listener(child, launcher.api_port):
        request_json(launcher.api_port, "/unload?wait=2", method="POST", timeout=4, headers=headers)


def run(closing, emit):
    from portable_ui import PortableLauncher, WORK, installed_backend
    from ui.launch import launch_lock, port_occupied, read_json

    WORK.mkdir(parents=True, exist_ok=True)
    with launch_lock(WORK / ".tinystrata-ui-launch.lock") as acquired:
        if not acquired:
            emit("BUSY")
            return
        args = SimpleNamespace(port=None, api_port=None, backend=installed_backend(),
                               model_family=None, no_browser=False, startup_retry=False)
        launcher = PortableLauncher(args)
        launcher.window_closed = closing
        launcher.update_channel = lambda env: update_channel(env, args.backend, emit, closing)
        if in_use(launcher.python):
            emit("BUSY")
            return
        if closing.is_set():
            return
        # Unlike the browser shortcut, never reuse another listener or restart
        # an existing UI. Keep settings, model profiles and SQLite history shared.
        for attr, other in (("api_port", "port"), ("port", "api_port")):
            port = getattr(launcher, attr)
            if port_occupied(port):
                setattr(launcher, attr, launcher.next_free_port(port, getattr(launcher, other)))
        launcher.url = f"http://127.0.0.1:{launcher.port}"

        def open_ui(url):
            if closing.is_set():
                raise InterruptedError("TinyStrataの画面が閉じられました。")
            if not owns_listener(getattr(launcher, "ui_process", None), launcher.port):
                raise RuntimeError("TinyStrataのUIサーバーを確認できませんでした。")
            emit("OPEN", url)
            return True

        while not closing.is_set():
            launcher.start(args, mode="desktop", open_ui=open_ui)
            if closing.is_set():
                break
            # Only poll the state file while waiting at a startup error.
            state = read_json(launcher.state_dir / "startup.json")
            while state["phase"] == "failed" and not closing.wait(.25):
                if launcher.ui_process.poll() is not None:
                    raise RuntimeError("TinyStrataのUIサーバーが予期せず停止しました。")
                state = read_json(launcher.state_dir / "startup.json")
            if not state.get("retry_requested") or state.get("pid") != os.getpid():
                break
            args.startup_retry = True
    while not closing.wait(.5):
        if launcher.ui_process.poll() is not None:
            raise RuntimeError("TinyStrataのUIサーバーが予期せず停止しました。")
    release(launcher)


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from ui.stdio import configure_utf8_stdio

    os.environ.pop("STRATA_API_KEY", None)
    configure_utf8_stdio()
    closing = threading.Event()

    def receive():
        # QUIT is the only command. A broken pipe or EOF also ends the session.
        try:
            with os.fdopen(os.dup(0), "rb") as source:
                source.readline(64)
        finally:
            closing.set()

    with os.fdopen(os.dup(1), "wb") as output:
        os.dup2(2, 1)  # keep all launcher diagnostics off the host pipe
        threading.Thread(target=receive, name="desktop-close", daemon=True).start()
        try:
            run(closing, lambda tag, text="": write_event(output, tag, text))
        except Exception as error:
            traceback.print_exc()
            if not closing.is_set():
                write_event(output, "ERROR", str(error) or type(error).__name__)
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
