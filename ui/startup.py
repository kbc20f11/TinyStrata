"""Read the desktop launcher's progress and retry startup on the same ports."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time


class StartupStatus:
    def __init__(self, source, data_dir, port, api_port, *, retry_api_key=None):
        self.source = source
        self.data_dir = data_dir
        self.port = port
        self.api_port = api_port
        self._retry_lock = threading.Lock()
        self._retry_process = None
        self._retry_api_key = retry_api_key

    def _load(self):
        try:
            state = json.loads((self.data_dir / "startup.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"phase": "ready"}
        if (not isinstance(state, dict) or state.get("port") != self.port or state.get("api_port") != self.api_port
                or state.get("phase") not in ("starting", "loading", "ready", "failed")):
            return {"phase": "ready"}
        return state

    def _retry_command(self, state):
        options = state.get("retry")
        if state["phase"] != "failed" or not isinstance(options, dict):
            return None
        mode = options.get("mode")
        command = [sys.executable, "-B"]
        if mode == "portable":
            script = self.source / "portable_ui.py"
            command.append(str(script))
        elif mode == "source":
            script = self.source / "ui" / "launch.py"
            command.extend((str(script), "--source-dir", str(self.source), "--work-dir", str(self.data_dir.parents[1])))
            for name, flag in (("family", "model-family"), ("backend", "backend"),
                               ("intel_profile", "intel-profile"), ("vision", "vision")):
                value = options.get(name)
                if isinstance(value, str) and value:
                    command.append(f"--{flag}={value}")
            if options.get("no_api_start") is True:
                command.append("--no-api-start")
        else:
            return None
        if not script.is_file():
            return None
        command.extend(("--port", str(self.port), "--api-port", str(self.api_port), "--no-browser", "--startup-retry"))
        return command

    def _desktop_retry(self, state):
        return (state["phase"] == "failed" and state.get("retry") == {"mode": "desktop"}
                and type(state.get("pid")) is int and state["pid"] > 0
                and not self._launcher_missing(state["pid"]))

    def status(self):
        with self._retry_lock:
            state = self._load()
            if state["phase"] == "failed" and self._retry_process is not None and self._retry_process.poll() is None:
                return {"phase": "starting", "retry": False}
        pid = state.get("pid")
        if state["phase"] in ("starting", "loading") and type(pid) is int and pid > 0 and self._launcher_missing(pid):
            latest = self._load()
            if latest.get("pid") == pid and latest["phase"] in ("starting", "loading"):
                # A vanished launcher can leave an API loading behind. A new
                # desktop launch can check its ownership before starting again.
                return {"phase": "failed", "retry": False}
            state = latest
        phase = state["phase"]
        value = {"phase": phase, "retry": self._desktop_retry(state) or self._retry_command(state) is not None}
        if phase in ("starting", "loading"):
            deadline = state.get("deadline")
            if isinstance(deadline, (float, int)) and time.time() > deadline:
                value["delayed"] = True
        for key in ("model", "error"):
            if isinstance(state.get(key), str) and state[key]:
                value[key] = state[key]
        if phase == "failed" and state.get("reason") in ("ui", "configuration", "api", "settings"):
            value["reason"] = state["reason"]
        return value

    @staticmethod
    def _launcher_missing(pid):
        try:
            if os.name == "nt":
                from ui.launch import process_started
                process_started(pid)
            else:
                os.kill(pid, 0)
        except OSError as error:
            return isinstance(error, ProcessLookupError) or getattr(error, "winerror", None) == 87
        return False

    def retry(self):
        with self._retry_lock:
            if self._retry_process is not None and self._retry_process.poll() is None:
                return True
            state = self._load()
            if self._desktop_retry(state):
                # The window's original worker still owns the job and launch
                # lock. Ask it to retry instead of spawning a second launcher.
                path = self.data_dir / "startup.json"
                temporary = path.with_name(f"startup.{os.getpid()}.tmp")
                state.update(phase="starting", retry_requested=True)
                temporary.write_text(json.dumps(state), encoding="utf-8")
                temporary.replace(path)
                return True
            command = self._retry_command(state)
            if command is None:
                return False
            env = os.environ.copy()
            env.pop("STRATA_API_KEY", None)
            if self._retry_api_key is not None:
                env["TINYSTRATA_API_KEY"] = self._retry_api_key
            self._retry_process = subprocess.Popen(
                command, cwd=self.source, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        return True
