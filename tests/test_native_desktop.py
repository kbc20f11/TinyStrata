"""CPU-only WebView2 startup, ownership and shutdown tests."""
from contextlib import nullcontext
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import psutil

from installer import portable_ui
from ui import launch
from ui.native import desktop
from ui.startup import StartupStatus


class TestWindow(unittest.TestCase):
    def setUp(self):
        self.enter_patch(patch.dict(os.environ, {"STRATA_API_KEY": "other-app"}))
        os.environ.pop("TINYSTRATA_API_KEY", None)
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        work = Path(directory.name)
        self.enter_patch(patch.dict(sys.modules, {"portable_ui": portable_ui}))
        self.enter_patch(patch.object(portable_ui, "WORK", work))
        self.enter_patch(patch.object(portable_ui, "installed_backend", return_value="cuda"))
        self.in_use = self.enter_patch(patch.object(desktop, "in_use", return_value=False))
        self.closed = Event()
        self.events = []
        self.config = work / "config.json"
        self.config.write_text(json.dumps({"api_key": ["", "test"]}), encoding="utf-8")

    def enter_patch(self, scope):
        self.addCleanup(scope.stop)
        return scope.start()

    def run_window(self):
        desktop.run(self.closed, lambda *args: self.events.append(args))

    def test_event_format_and_unicode(self):
        data = BytesIO()
        desktop.write_event(data, "OPEN", "http://127.0.0.1:3000/startup")
        desktop.write_event(data, "ERROR", "起動")
        self.assertEqual(data.getvalue(), b"OPEN aHR0cDovLzEyNy4wLjAuMTozMDAwL3N0YXJ0dXA=\nERROR 6LW35YuV\n")

    def test_listener_requires_an_active_child_and_the_exact_loopback_port(self):
        process = Mock(pid=12)
        process.poll.return_value = None
        sockets = [SimpleNamespace(status=psutil.CONN_LISTEN, laddr=("127.0.0.1", 3001))]
        with patch.object(psutil, "Process") as child:
            child.return_value.net_connections.return_value = sockets
            self.assertFalse(desktop.owns_listener(None, 3001))
            self.assertFalse(desktop.owns_listener(process, 3000))
            self.assertTrue(desktop.owns_listener(process, 3001))
            process.poll.return_value = 0
            self.assertFalse(desktop.owns_listener(process, 3001))

    def test_already_starting_or_in_use_does_not_take_over(self):
        with patch.object(launch, "launch_lock", return_value=nullcontext(False)), \
             patch.object(portable_ui, "PortableLauncher") as launcher:
            self.run_window()
            launcher.assert_not_called()
        self.in_use.return_value = True
        with patch.object(portable_ui, "PortableLauncher") as launcher:
            self.run_window()
            launcher.return_value.start.assert_not_called()
            launcher.return_value.stop.assert_not_called()
        self.assertEqual(self.events, [("BUSY",), ("BUSY",)])

    def test_original_wait_page_in_webview_and_browser_never_spawned(self):
        def ui_ready(instance):
            instance.ui_process = Mock()

        def api_ready(instance, no_start):
            self.assertFalse(no_start)
            self.assertEqual(self.events, [("OPEN", "http://127.0.0.1:3001/startup")])
            self.assertEqual(instance.api_port, 18081)
            self.closed.set()

        with patch.object(launch, "port_occupied", side_effect=lambda port: port in (3000, 18080)), \
             patch.object(portable_ui, "port_occupied", return_value=False), \
             patch.object(launch.Launcher, "ensure_ui", autospec=True, side_effect=ui_ready), \
             patch.object(launch.Launcher, "ensure_api", autospec=True, side_effect=api_ready), \
             patch.object(desktop, "owns_listener", return_value=True), \
             patch.object(desktop, "release") as release, \
             patch.object(launch.webbrowser, "open") as browser, \
             patch.object(launch.Launcher, "save_settings"):
            self.run_window()
        browser.assert_not_called()
        release.assert_called_once()
        self.assertEqual(launch.read_json(portable_ui.WORK / "runtime/ui/startup.json")["phase"], "ready")

    def test_port_race_never_reuses_or_restarts_a_different_listener(self):
        launcher = portable_ui.PortableLauncher(SimpleNamespace(model_family=None, backend="cuda",
                                                               port=None, api_port=None))
        launcher.window_closed = self.closed
        with patch.object(launch, "port_occupied", return_value=True), \
             patch.object(launcher, "existing_ui", return_value={"pid": 1}), \
             patch.object(launcher, "restart_previous_ui") as restart, \
             patch.object(launch, "request_json") as http:
            with self.assertRaisesRegex(RuntimeError, "was taken"):
                launcher.ensure_ui()
            with self.assertRaisesRegex(RuntimeError, "was taken"):
                launcher.ensure_api()
            restart.assert_not_called()
            http.assert_not_called()

    def test_close_during_configuration_skips_model_load(self):
        launcher = portable_ui.PortableLauncher(SimpleNamespace(model_family=None, backend="cuda",
                                                               port=None, api_port=None))
        launcher.window_closed = self.closed
        with patch.object(launch, "port_occupied", return_value=False), \
             patch.object(launcher, "prepare_api", side_effect=lambda _: self.closed.set()), \
             patch.object(launcher, "spawn") as spawn:
            with self.assertRaises(InterruptedError):
                launcher.ensure_api()
            spawn.assert_not_called()

    def test_retry_stays_in_the_window_job(self):
        import os
        state = {"phase": "failed", "retry": {"mode": "desktop"}, "pid": os.getpid(),
                 "port": 3000, "api_port": 18080}
        status = StartupStatus(portable_ui.APP, portable_ui.WORK, 3000, 18080)
        path = portable_ui.WORK / "startup.json"
        path.write_text(json.dumps(state), encoding="utf-8")
        with patch("ui.startup.subprocess.Popen") as spawn:
            self.assertTrue(status.status()["retry"])
            self.assertTrue(status.retry())
            self.assertFalse(status.retry())
            self.assertEqual(status.status()["phase"], "starting")
            self.assertTrue(launch.read_json(path)["retry_requested"])
            spawn.assert_not_called()

    def test_owned_release_after_switch_even_if_only_vision_remains(self):
        launcher = Mock(api_port=18080, backend="cuda", family="qwen36")
        launcher._startup_api.args = ["python", "--config", str(self.config)]
        with patch.object(desktop, "owns_listener", return_value=True), \
             patch.object(launch, "request_json", return_value={"loaded": False, "model": "qwen4-35b-a3b"}) as http:
            desktop.release(launcher)
        self.assertEqual(launcher.family, "qwen4")
        launcher.save_settings.assert_called_once()
        self.assertEqual(http.call_args_list, [
            call(18080, "/health", timeout=1),
            call(18080, "/unload?wait=2", method="POST", timeout=4, headers={"Authorization": "Bearer test"})])

    def test_owned_release_uses_only_tinystrata_credentials(self):
        launcher = Mock(api_port=18080, backend="cuda", family="qwen36")
        launcher._startup_api.args = ["python", "--config", str(self.config)]
        for source, saved, expected in ((None, None, None), (None, ["one,key", "two"], "one,key"),
                                        (" first , second ", "saved", "first")):
            self.config.write_text(json.dumps({"api_key": saved}), encoding="utf-8")
            with self.subTest(source=source), patch.dict(os.environ, {} if source is None else {"TINYSTRATA_API_KEY": source}), \
                 patch.object(desktop, "owns_listener", return_value=True), \
                 patch.object(launch, "request_json", return_value={"model": "qwen3.6-35b-a3b"}) as http:
                desktop.release(launcher)
                self.assertEqual(http.call_args.kwargs["headers"], {"Authorization": "Bearer " + expected} if expected else None)

    def test_unrelated_or_replaced_api_never_receives_unload_or_key(self):
        launcher = Mock(api_port=18080)
        launcher._startup_api.args = ["python", "--config", str(self.config)]
        launcher.selected_api_identity.return_value = False
        with patch.object(desktop, "owns_listener", side_effect=[False, True, False]), \
             patch.object(launch, "request_json") as http:
            desktop.release(launcher)
            http.assert_not_called()
            desktop.release(launcher)
            http.assert_called_once_with(18080, "/health", timeout=1)
        launcher.save_settings.assert_not_called()


if __name__ == "__main__":
    unittest.main()
