"""Start the browser UI and the API installed by TinyStrata UI Setup."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


APP = Path(__file__).resolve().parent
ROOT = APP.parent
WORK = ROOT / "TinyStrata-work"
sys.path.insert(0, str(APP))

from ui.launch import (Launcher, launch_lock, matching_ui_process, port_number, port_occupied,
                       process_started, read_json, request_json, stop_owned_ui,
                       windows_ui_metadata)
from ui.stdio import configure_utf8_stdio


def installed_backend():
    if (APP / "package-runtime.json").is_file():
        backend = read_json(APP / "package-runtime.json").get("backend")
        if backend in ("hip", "sycl"):
            return backend
        raise ValueError("インストール済みのGPU用ランタイムを識別できません。TinyStrataUISetup.exe をもう一度実行してください。")
    return "cuda"


def api_headers(config):
    # Only used for an owned API's shutdown requests. The browser proxy
    # must never supply these credentials on a client's behalf.
    key = os.environ.get("TINYSTRATA_API_KEY")
    if key is None:
        key = read_json(Path(config)).get("api_key") or ""
    keys = key if isinstance(key, list) else key.split(",")
    first_key = next((part.strip() for part in keys if part.strip()), "")
    return {"Authorization": f"Bearer {first_key.encode().decode('latin-1')}"} if first_key else None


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
            raise RuntimeError(f"APIの設定に失敗しました。{self.state_dir / 'api-prepare.stderr.log'} を確認してください。")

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
            raise RuntimeError(f"別のTinyStrataが画面表示用のポート {self.port} を使用しています。")
        return health

    def choose_ports(self, args):
        if port_occupied(self.api_port) and not self.own_api_listener():
            if args.api_port is not None:
                raise RuntimeError(f"別のアプリがAPI用のポート {self.api_port} を使用しています。")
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
        raise RuntimeError(f"ポート {current} に続く範囲に空きポートがありません。")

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
                        raise RuntimeError("モデルの切り替えが終わってから、もう一度TinyStrataを終了してください。")
                    headers = api_headers(state["config"])
                    download = request_json(self.api_port, "/v1/model/download", headers=headers)
                    if download.get("state") in ("downloading", "verifying", "loading"):
                        raise RuntimeError("モデルのダウンロードが終わってから、もう一度TinyStrataを終了してください。")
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
    parser.add_argument("--startup-retry", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.startup_retry and (not args.no_browser or args.stop):
        parser.error("--startup-retry requires --no-browser and a normal startup")
    args.model_family = None
    os.environ.pop("STRATA_API_KEY", None)
    launcher = None
    try:
        WORK.mkdir(parents=True, exist_ok=True)
        with launch_lock(WORK / ".tinystrata-ui-launch.lock", wait=args.no_browser or args.stop) as acquired:
            if not acquired:
                if args.no_browser or args.stop:
                    raise RuntimeError("TinyStrataは起動中です。画面が開いてからもう一度お試しください。")
                return 0  # The first desktop launch owns the waiting page.
            args.backend = installed_backend()
            launcher = PortableLauncher(args)
            if args.stop:
                launcher.stop()
                return 0
            launcher.choose_ports(args)
            return launcher.start(args, mode="portable")
    except (KeyError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        message = f"TinyStrata UI: {error}"
        if launcher is not None:
            launcher.log(message)
        print(message, file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
