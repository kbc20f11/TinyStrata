"""CPU-only coverage for the private Win32 desktop session and its pipe protocol."""
import base64
from contextlib import nullcontext
from dataclasses import replace
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from serve import server
from ui.native import desktop


ROOT = Path(__file__).resolve().parents[1]
MODEL = "qwen4-35b-a3b"
OTHER = "gemma-4-26b-a4b-it"


def models():
    return SimpleNamespace(active_id=MODEL, close=Mock(), admit=nullcontext, start=Mock(),
                           catalog=lambda: [{"id": MODEL, "installed": True},
                                            {"id": OTHER, "installed": True},
                                            {"id": "missing", "installed": False},
                                            {"id": "broken", "installed": True,
                                             "management": {"complete": False}}])


class DesktopSession(unittest.TestCase):
    def test_no_listener_or_external_tools_and_shutdown_even_on_error(self):
        engine, vision, switcher = Mock(), Mock(), models()
        engine.close.side_effect = server.EngineStuck("still closing")

        def fail(svc):
            svc.engine, svc.vision, svc.models = engine, vision, switcher
            raise RuntimeError("injected failure")

        with patch.object(server, "Server") as socket, patch.object(server, "hub_from_config") as mcp:
            with self.assertRaisesRegex(RuntimeError, "injected failure"):
                server.main(["--engine", "mock"], local_session=fail)
        socket.assert_not_called()
        mcp.assert_not_called()
        switcher.close.assert_called_once()
        engine.close.assert_called_once()
        vision.shutdown.assert_called_once()

    def test_select_installed_only_and_restore_active_on_failure(self):
        svc = Mock(models=models(), model_available=True)
        svc.loaded.return_value = True
        svc.models.start.return_value = dict(switching=False, loaded=True, error="switch failed", model=MODEL)
        commands = desktop.Commands()
        for tag, data in ((b"SELECT", "missing"), (b"SELECT", OTHER), (b"QUIT", "")):
            commands.pending.put((tag, data, None))
        events = []
        desktop.session(svc, commands, lambda *event: events.append(event))
        fields = [line.split("\t") for line in events[0][1].splitlines()]
        self.assertEqual(events[0][0], "CATALOG")
        self.assertEqual([row[2] for row in fields], ["loaded", "installed", "missing", "partial"])
        self.assertTrue(all(len(row) == 9 for row in fields))
        self.assertEqual([value for tag, value in events if tag == "READY"], [MODEL, MODEL, MODEL])
        self.assertEqual(events[-1], ("NOTICE", "switch failed"))
        svc.models.start.assert_called_once_with(OTHER)

    def test_empty_and_close_before_load_start_no_engines(self):
        commands, svc, emit = desktop.Commands(), Mock(), Mock()
        svc.models.catalog.return_value = [{"id": MODEL, "installed": False}]
        commands.pending.put((b"LIST", "", None))
        commands.pending.put((b"QUIT", "", None))
        desktop.session(svc, commands, emit)
        self.assertEqual([call.args[0] for call in emit.call_args_list], ["CATALOG", "EMPTY", "CATALOG"])
        svc.models = models()
        commands.read(BytesIO(b"QUIT\n"))
        desktop.session(svc, commands, emit)
        svc.models.start.assert_not_called()
        svc.load.assert_not_called()

    def test_close_while_starting_suppresses_ready_and_releases_both_children(self):
        commands, events = desktop.Commands(), []
        engine, vision = Mock(), Mock()

        def close_during_start(svc):
            svc.engine, svc.vision, svc.models = engine, vision, models()
            svc.load = lambda **kw: commands.read(BytesIO(b"QUIT \n"))
            desktop.session(svc, commands, lambda tag, value="": events.append(tag))

        server.main(["--engine", "mock"], local_session=close_during_start)
        self.assertIn("LOADING", events)
        self.assertNotIn("READY", events)
        engine.close.assert_called_once()
        vision.shutdown.assert_called_once()

    def test_another_installed_api_is_never_stopped_or_duplicated(self):
        with tempfile.TemporaryDirectory() as temp:
            fake = Mock(WORK=Path(temp))
            fake.installed_backend.return_value = "cuda"
            with patch.dict(sys.modules, {"portable_ui": fake}), patch.object(desktop, "in_use", return_value=True):
                emit = Mock()
                desktop.run(desktop.Commands(), emit)
                emit.assert_called_once_with("BUSY")
                fake.PortableLauncher.return_value.prepare_api.assert_not_called()
                fake.PortableLauncher.return_value.stop.assert_not_called()

    def test_context_and_thinking_budget_are_kept_only_for_completed_turns(self):
        def check(svc):
            svc.models = models()
            history, output = [], []
            with patch.object(svc, "prepare", wraps=svc.prepare) as prepared:
                for value in ("東京駅\n資料", "この続きは？"):
                    desktop.stream_turn(svc, history, value, threading.Event(),
                                        lambda tag, text: output.append((tag, text)))
            request = prepared.call_args.kwargs["req"]
            self.assertEqual(request["reasoning_budget_tokens"], 8192)
            self.assertEqual(len(request["messages"]), 3)
            self.assertEqual(request["messages"][1]["content"], "回答🙂")
            self.assertNotIn("reasoning_content", request["messages"][1])
            self.assertEqual("".join(text for tag, text in output if tag == "THINK"), "思考思考")
            cancelled = threading.Event()
            cancelled.set()
            desktop.stream_turn(svc, history, "無効", cancelled, self.fail)
            self.assertEqual(len(history), 4)

        server.main(["--engine", "mock", "--script", "思考</think>\n\n回答🙂"], local_session=check)


class DesktopLibrary(unittest.TestCase):
    def setUp(self):
        self.svc = Mock(models=models(), model_available=True)
        self.svc.loaded.return_value = False
        self.svc.load.side_effect = lambda **_: setattr(self.svc.loaded, "return_value", True)
        self.rows = {MODEL: dict(id=MODEL, installed=False, management=dict(can_download=True, download_bytes=14)),
                     OTHER: dict(id=OTHER, installed=False, management=dict(can_download=True, download_bytes=22))}
        self.svc.models.catalog = lambda: list(self.rows.values())
        self.svc.models.download = Mock()
        self.svc.models.delete = Mock()
        self.svc.models.status = Mock(return_value={"downloading": False})
        self.events = []
        self.commands = desktop.Commands()
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.preference = Path(tmp) / "モデル.txt"
        self.lib = desktop.Library(self.svc, self.commands.closing, self.emit, self.preference)

    def emit(self, tag, data=""):
        self.events.append((tag, data))

    def row(self, model):
        snapshot = next(text for tag, text in reversed(self.events) if tag == "CATALOG")
        return next(line.split("\t") for line in snapshot.splitlines() if line.split("\t")[0] == model)

    def complete(self, model):
        row = self.rows[model]
        row.update(installed=True)
        row["management"].update(complete=True, can_download=False, can_delete=True, disk_bytes=42)

    def test_native_bootstrap_uses_verified_file_download_without_http_autoactivation(self):
        from serve import model_download, model_setup
        from serve.model_profiles import fresh_profile_defaults

        def extract(_path, cache):
            folder = cache / "tokenizer"
            folder.mkdir(parents=True)
            for filename in model_setup.TOKENIZER_FILES:
                (folder / filename).write_text("test", encoding="utf-8")

        # The model was explicitly released. Repairing its files must not
        # start an engine, even for the original bootstrap profile.
        def check(svc):
            self.assertIsNone(svc.downloads)
            lib = desktop.Library(svc, self.commands.closing, self.emit)
            model = svc.models.active_id
            lib.refresh()
            self.assertEqual(self.row(model)[2], "partial")
            lib.command(b"DOWNLOAD", model)
            svc.models._downloads[model]._thread.join(timeout=5)
            if lib.target:
                lib.command(b"POLL", model)
            self.assertEqual(svc.models.download(model)["state"], "ready")
            self.assertEqual(self.row(model)[2], "installed")
            self.assertFalse(svc.loaded())
            self.assertFalse(any(tag in ("NOTICE", "LOADING", "READY") for tag, _ in self.events))

        content = b"small managed model"
        manifest = replace(model_download.FIXED_LFM2_MODEL, size=len(content),
                           sha256=hashlib.sha256(content).hexdigest())
        config = self.preference.parent / "config-lfm2.json"
        cfg = fresh_profile_defaults("lfm2.5-24b-a2b", "lfm2moe")
        cfg.update(model_bootstrap=True, backend="cuda")
        config.write_text(json.dumps(model_setup.configure_download(cfg, config)), encoding="utf-8")
        partial = config.parent / "model-files" / (manifest.filename + ".part")
        partial.parent.mkdir(exist_ok=True)
        partial.write_bytes(content)
        self.enterContext(patch.object(model_setup, "resolve_executable", return_value=None))
        self.enterContext(patch.object(model_setup, "shared_library_dirs", side_effect=lambda cfg: cfg))
        self.enterContext(patch.object(model_setup, "model_architecture", return_value="lfm2moe"))
        self.enterContext(patch.object(model_setup, "_extract_tokenizer", side_effect=extract))
        self.enterContext(patch.object(model_download, "FIXED_LFM2_MODEL", manifest))
        http = self.enterContext(patch.object(model_download.FixedModelDownloader, "_open_response",
                                              side_effect=AssertionError("must reuse the .part")))
        server.main(["--engine", "tinystrata", "--config", str(config), "--lazy"], local_session=check)
        http.assert_not_called()
        self.assertFalse(partial.exists())
        self.assertEqual(partial.with_suffix("").read_bytes(), content)

    def test_first_download_pause_resume_and_automatic_load(self):
        self.lib.initial()
        self.assertEqual(self.events[-1], ("EMPTY", ""))
        self.svc.models.download.side_effect = [
            dict(state="downloading", total_bytes=14, bytes_downloaded=4),
            dict(state="cancelled", total_bytes=14, bytes_downloaded=5),
            dict(state="verifying", total_bytes=14, bytes_downloaded=14),
            dict(state="ready", total_bytes=14, bytes_downloaded=14)]
        self.lib.command(b"DOWNLOAD", MODEL)
        self.assertEqual(self.row(MODEL)[2:], ["downloading", "14", "4", "0", "0", "1", "14"])
        self.assertEqual(self.row(OTHER)[5], "0")
        self.lib.command(b"PAUSE", MODEL)
        self.svc.models.download.assert_called_with(MODEL, cancel=True)
        self.assertEqual(self.row(MODEL)[2:6], ["paused", "14", "5", "1"])
        self.lib.command(b"DOWNLOAD", MODEL)
        self.assertEqual(self.row(MODEL)[2], "verifying")
        self.complete(MODEL)
        self.svc.models.status.return_value["downloading"] = True
        self.lib.progress(dict(state="ready"))
        self.svc.load.assert_not_called()
        self.svc.models.status.return_value["downloading"] = False
        self.lib.command(b"POLL", MODEL)
        self.assertEqual(self.row(MODEL)[2:4], ["loaded", "42"])
        self.assertIn(("READY", MODEL), self.events)
        self.assertEqual(desktop.saved_family(self.preference, "cuda"), "qwen4")
        self.svc.load.assert_called_once_with(retry_vision=True)

    def test_unload_is_explicit_and_another_download_never_switches_after_release(self):
        self.complete(MODEL)
        self.lib.initial()
        self.svc.unload.return_value = "busy"
        self.lib.command(b"UNLOAD", "")
        self.assertEqual(self.events[-2], ("READY", MODEL))
        self.assertIn("busy", self.events[-1][1])
        self.svc.loaded.return_value = False
        self.svc.unload.return_value = "unloaded"
        self.lib.command(b"UNLOAD", "")
        self.assertIn(("UNLOADED", MODEL), self.events)
        self.assertEqual(self.row(MODEL)[2], "installed")
        self.svc.models.download.side_effect = [dict(state="downloading"), dict(state="ready")]
        self.lib.command(b"DOWNLOAD", OTHER)
        self.complete(OTHER)
        self.lib.command(b"POLL", OTHER)
        self.svc.models.start.assert_not_called()
        self.svc.load.assert_called_once()
        self.assertEqual(self.row(OTHER)[2], "installed")
        self.lib.command(b"SELECT", MODEL)
        self.assertEqual(self.svc.load.call_count, 2)

    def test_unavailable_or_failed_models_do_not_replace_the_preference(self):
        self.preference.write_text("inkling-2-mini", encoding="utf-8")
        self.assertIsNone(desktop.saved_family(self.preference, "sycl"))
        self.assertEqual(desktop.saved_family(self.preference, "hip"), "inkling2")
        self.complete(OTHER)
        self.svc.models.start.return_value = dict(switching=False, loaded=False, error="OOM", model=OTHER)
        self.lib.initial()
        self.assertIn(("NOTICE", "OOM"), self.events)
        self.assertIn(("UNLOADED", OTHER), self.events)
        self.assertEqual(self.preference.read_text(), "inkling-2-mini")
        self.preference.write_text("../../../unknown", encoding="utf-8")
        self.assertIsNone(desktop.saved_family(self.preference, "cuda"))

    def test_failed_download_retry_and_delete_protection(self):
        self.svc.models.download.side_effect = [dict(state="error", error="no space"), dict(state="downloading"),
                                                dict(state="cancelled")]
        self.lib.command(b"DOWNLOAD", OTHER)
        self.lib.command(b"LIST", "")
        self.assertEqual(self.events.count(("NOTICE", "no space")), 1)
        self.assertEqual(self.row(OTHER)[2], "failed")
        self.lib.command(b"DOWNLOAD", OTHER)
        self.lib.command(b"PAUSE", OTHER)
        self.assertEqual(self.row(OTHER)[2], "paused")
        self.complete(MODEL)
        for name in (MODEL, OTHER, "bad/path"):
            self.lib.command(b"DELETE", name)
        self.svc.models.delete.assert_not_called()
        self.rows[OTHER]["management"]["can_delete"] = True
        self.lib.command(b"DELETE", OTHER)
        self.svc.models.delete.assert_called_once_with(OTHER)
        self.assertEqual(self.row(OTHER)[2], "missing")

    def test_poll_failure_reported_once_then_progress_recovers(self):
        self.svc.models.download.side_effect = [dict(state="downloading"), OSError("lost"), OSError("lost"),
                                                dict(state="downloading", bytes_downloaded=8)]
        self.lib.command(b"DOWNLOAD", MODEL)
        for _ in range(3):
            self.lib.command(b"POLL", MODEL)
        self.assertEqual(self.events.count(("NOTICE", "lost")), 1)
        self.assertEqual(self.row(MODEL)[4], "8")

    def test_progress_and_pause_while_generating_and_chat_survives_release(self):
        self.complete(MODEL)
        paused = threading.Event()
        histories = []

        def queue_command(tag, model=""):
            self.commands.pending.put((tag, model, threading.Event()))

        def transfer(_model, *, start=False, cancel=False):
            if cancel:
                paused.set()
                return dict(state="cancelled")
            return dict(state="downloading")

        def generate(svc, history, text, cancel, emit):
            histories.append(history.copy())
            if text == "first":
                queue_command(b"DOWNLOAD", OTHER)
                queue_command(b"PAUSE", OTHER)
                if not paused.wait(5):
                    queue_command(b"QUIT")
                    raise RuntimeError("pause blocked by generation")
                history.append("completed")
                queue_command(b"UNLOAD")
                queue_command(b"SELECT", MODEL)
                queue_command(b"SEND", "second")
            else:
                queue_command(b"QUIT")
            return "done"

        queue_command(b"SEND", "first")
        self.svc.unload.return_value = "unloaded"
        self.svc.models.download.side_effect = transfer
        with patch.object(desktop, "stream_turn", side_effect=generate):
            desktop.session(self.svc, self.commands, self.emit)
        self.assertTrue(paused.is_set())
        self.assertEqual(histories, [[], ["completed"]])
        self.assertNotIn("ERROR", [tag for tag, data in self.events])
        self.assertEqual(self.row(OTHER)[2], "paused")


class DesktopPipe(unittest.TestCase):
    def test_real_pipes_cancel_retry_new_and_close_while_streaming(self):
        # The installed launcher supplies the interpreter. Substitute only
        # its model configuration and the GPU, retaining the real chat parser.
        bootstrap = """
import os, sys
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'tests'))
from test_native_desktop import desktop, models, server
def run(commands, emit):
    def chat(svc):
        svc.models = models()
        svc.engine.delay = .002
        desktop.session(svc, commands, emit)
    server.main(['--engine', 'mock', '--script', 'x' * 1200,
                 '--script', 'ok</think>回答', '--script', 'x' * 1200], local_session=chat)
desktop.run = run
raise SystemExit(desktop.main())
"""
        with tempfile.TemporaryFile() as errors:
            proc = subprocess.Popen([sys.executable, "-B", "-u", "-c", bootstrap], cwd=ROOT,
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            replies = queue.Queue()

            def receive():
                for line in proc.stdout:
                    replies.put(line)
                replies.put(None)

            def until(expected):
                answer = []
                while True:
                    line = replies.get(timeout=10)
                    if line is None:
                        errors.seek(0)
                        self.fail(errors.read().decode("utf-8", "replace"))
                    tag, encoded = line.rstrip(b"\r\n").split(b" ", 1)
                    text = base64.b64decode(encoded, validate=True).decode()
                    self.assertNotIn(tag, (b"ERROR", b"FATAL"), text)
                    if tag == b"TEXT":
                        answer.append(text)
                    if tag == expected:
                        return "".join(answer)

            reader = threading.Thread(target=receive, daemon=True)
            reader.start()
            try:
                until(b"READY")
                desktop.write_event(proc.stdin, "SEND", "長文\n" + "行" * 8000)
                until(b"THINK")
                desktop.write_event(proc.stdin, "STOP")
                until(b"CANCELLED")
                desktop.write_event(proc.stdin, "NEW")
                desktop.write_event(proc.stdin, "SEND", "再試行")
                self.assertEqual(until(b"DONE"), "回答")
                desktop.write_event(proc.stdin, "SEND", "終了")
                until(b"THINK")
                desktop.write_event(proc.stdin, "QUIT")
                self.assertEqual(proc.wait(timeout=10), 0)
                errors.seek(0)
                self.assertIn(b"[strata] stopped", errors.read())
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5)
                reader.join(timeout=5)
                proc.stdout.close()
                proc.stdin.close()


if __name__ == "__main__":
    unittest.main()
