"""CPU-only coverage for the private Win32 desktop session and its pipe protocol."""
import base64
from contextlib import nullcontext
from io import BytesIO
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
        self.assertEqual([value.split("\t")[0] for tag, value in events if tag == "MODEL"], [MODEL, OTHER])
        self.assertEqual([value for tag, value in events if tag == "READY"], [MODEL, MODEL, MODEL])
        self.assertEqual(events[-1], ("ERROR", "switch failed"))
        svc.models.start.assert_called_once_with(OTHER)

    def test_empty_and_close_before_load_start_no_engines(self):
        commands, svc, emit = desktop.Commands(), Mock(), Mock()
        svc.models.catalog.return_value = [{"id": MODEL, "installed": False}]
        desktop.session(svc, commands, emit)
        emit.assert_called_once_with("EMPTY")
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
