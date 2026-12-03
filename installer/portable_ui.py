"""Start the browser UI and the API installed by TinyStrata UI Setup."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import msvcrt
import os
from pathlib import Path
import subprocess
import sys
import webbrowser


APP = Path(__file__).resolve().parent
ROOT = APP.parent
WORK = ROOT / "TinyStrata-work"
sys.path.insert(0, str(APP))

from ui.launch import (Launcher, matching_ui_process, port_number, port_occupied,
                       process_started, read_json, request_json, stop_owned_ui,
                       windows_ui_metadata)
from ui.stdio import configure_utf8_stdio


@contextmanager
def launch_lock():
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / ".tinystrata-ui-launch.lock").open("a+b") as stream:
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        except OSError as error:
            raise RuntimeError("TinyStrata is already starting. Wait for the UI and try again.") from error
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def installed_backend():
    if (APP / "package-runtime.json").is_file():
        backend = read_json(APP / "package-runtime.json").get("backend")
        if backend in ("hip", "sycl"):
            return backend
        raise ValueError("The installed GPU backend is unrecognized. Run TinyStrata UI Setup again.")
    return "cuda"


class PortableLauncher(Launcher):
    creates_api_config = True

    def __init__(self, args):
        super().__init__(args, APP, WORK)
        self.python = ROOT / "python" / "python.exe"

    def prepare_api(self, config):
        common = ["--model-family", self.family, "--config", str(config), "--host", "127.0.0.1",
                  "--port", str(self.api_port), "--configure-only"]
        if self.backend == "cuda":
            script = APP / "run.py"
            common += ["--backend", "cuda", "--lib-dir", str(self.runtime)]
        else:
            script = APP / "portable_api.py"
        process = self.spawn(script, common, "api-prepare")
        if process.wait() != 0:
            raise RuntimeError(f"API configuration failed; see {self.state_dir / 'api-prepare.stderr.log'}")

    def save_api_process(self, process, config):
        super().save_api_process(process, config)
        state = read_json(self.state_dir / "api-process.json")
        state.update(config=str(config), started=process_started(process.pid), port=self.api_port)
        self.write_state("api-process.json", state)

    def own_api_listener(self):
        # Reuse only this installation's embedded Python listener. Another
        # TinyStrata checkout on the same PC may have different models/settings.
        metadata = windows_ui_metadata(0, self.api_port)
        owners = metadata.get("owners", [])
        if len(owners) != 1:
            return False
        executable = windows_ui_metadata(owners[0], self.api_port).get("executable")
        return bool(executable and Path(executable).resolve() == self.python.resolve())

    def existing_ui(self):
        health = super().existing_ui()
        if health and Path(health.get("data_dir", "")).resolve() != self.state_dir.resolve():
            raise RuntimeError(f"Another TinyStrata installation is using UI port {self.port}.")
        return health

    def choose_ports(self, args):
        if port_occupied(self.api_port) and not self.own_api_listener():
            if args.api_port is not None:
                raise RuntimeError(f"API port {self.api_port} belongs to another application.")
            self.api_port = self.next_free_port(self.api_port, self.port)
        try:
            self.existing_ui()
        except RuntimeError:
            if args.port is not None:
                raise
            self.port = self.next_free_port(self.port, self.api_port)
        self.url = f"http://127.0.0.1:{self.port}"

    @staticmethod
    def next_free_port(current, reserved):
        for port in range(current + 1, min(current + 21, 65536)):
            if port != reserved and not port_occupied(port):
                return port
        raise RuntimeError(f"No nearby port is available after {current}.")

    def stop(self):
        api_state_path = self.state_dir / "api-process.json"
        if port_occupied(self.api_port) and api_state_path.is_file():
            state = read_json(api_state_path)
            pid = state["pid"]
            command = state["command"]
            started = state["started"]
            if state.get("port") == self.api_port and type(pid) is int and pid > 0:
                metadata = windows_ui_metadata(pid, self.api_port)
                if matching_ui_process(metadata, pid, command) and process_started(pid) == started:
                    health = request_json(self.api_port, "/health")
                    if health.get("status") == "switching":
                        raise RuntimeError("Wait for the model switch to finish, then close TinyStrata again.")
                    key = read_json(Path(state["config"])).get("api_key", "")
                    keys = key if isinstance(key, list) else key.split(",")
                    first_key = next((part.strip() for part in keys if part.strip()), "")
                    headers = {"Authorization": f"Bearer {first_key.encode().decode('latin-1')}"} if first_key else None
                    download = request_json(self.api_port, "/v1/model/download", headers=headers)
                    if download.get("state") in ("downloading", "verifying", "loading"):
                        raise RuntimeError("Wait for the model download to finish, then close TinyStrata again.")
                    request_json(self.api_port, "/unload?wait=5", method="POST", timeout=65, headers=headers)
                    stop_owned_ui(pid, command, started, self.api_port)
        health = self.existing_ui() if port_occupied(self.port) else None
        if health is not None:
            self.restart_previous_ui(health)


def main():
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=port_number)
    parser.add_argument("--api-port", type=port_number)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--stop", action="store_true")
    args = parser.parse_args()
    args.model_family = None
    os.environ.pop("STRATA_API_KEY", None)
    launcher = None
    try:
        with launch_lock():
            args.backend = installed_backend()
            launcher = PortableLauncher(args)
            if args.stop:
                launcher.stop()
                return 0
            launcher.choose_ports(args)
            launcher.ensure_api()
            launcher.save_settings()
            launcher.ensure_ui()
            message = f"TinyStrata ready: {launcher.url} (API http://127.0.0.1:{launcher.api_port}/v1)"
            launcher.log(message)
            print(message, flush=True)
            if not args.no_browser:
                webbrowser.open(launcher.url)
            return 0
    except (KeyError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        message = f"TinyStrata UI: {error}"
        if launcher is not None:
            launcher.log(message)
        print(message, file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
