"""The desktop startup page and its loopback retry endpoint."""
import http.client
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from ui.server import UIServer


class StartupStatusTests(unittest.TestCase):
    def setUp(self):
        self.directory = self.enterContext(tempfile.TemporaryDirectory())
        self.data_dir = Path(self.directory) / "runtime" / "ui"
        self.server = self.enterContext(UIServer(0, 18080, data_dir=self.data_dir))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.thread.join, 3)
        self.addCleanup(self.server.shutdown)
        self.port = self.server.server_port

    def write(self, phase, **state):
        state = {"phase": phase, "port": self.port, "api_port": 18080, **state}
        (self.data_dir / "startup.json").write_text(json.dumps(state), encoding="utf-8")

    def request(self, path, method="GET", body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=3)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            response = conn.getresponse()
            return response.status, response.read()
        finally:
            conn.close()

    def status(self):
        code, data = self.request("/local-ui/startup")
        self.assertEqual(code, 200)
        return json.loads(data)

    def retry(self, body="{}", **extra_headers):
        return self.request("/local-ui/startup/retry", "POST", body,
                            {"Content-Type": "application/json", **extra_headers})[0]

    def test_wait_and_main_pages_are_served_before_the_api(self):
        self.write("loading", model="Qwen4", deadline=time.time() - 1)
        code, wait = self.request("/startup")
        self.assertEqual(code, 200)
        self.assertIn(b'id="startup-status"', wait)
        code, main = self.request("/")
        self.assertEqual(code, 200)
        self.assertIn(b'id="composer"', main)
        self.assertEqual(self.status(), {"phase": "loading", "retry": False, "delayed": True, "model": "Qwen4"})
        self.write("ready")
        self.assertEqual(self.status(), {"phase": "ready", "retry": False})

    def test_retry_reuses_the_original_profile_and_starts_only_one_launcher(self):
        self.write("failed", error="See launch.log", retry={"mode": "source", "family": "gemma4", "backend": "sycl",
                                                            "intel_profile": "generic", "vision": "gpu"})
        self.assertEqual(self.status(), {"phase": "failed", "retry": True, "error": "See launch.log"})
        with patch("ui.startup.subprocess.Popen") as popen:
            popen.return_value.poll.return_value = None
            self.assertEqual(self.retry(), 202)
            self.assertEqual(self.retry(), 202)
            popen.assert_called_once()
            command = popen.call_args.args[0]
            self.assertEqual(command[-6:], ["--port", str(self.port), "--api-port", "18080", "--no-browser", "--startup-retry"])
            self.assertIn("--model-family=gemma4", command)
            self.assertIn("--backend=sycl", command)
            self.assertIn("--intel-profile=generic", command)
            self.assertIn(str(self.data_dir.parents[1]), command)
            self.assertEqual(self.status(), {"phase": "starting", "retry": False})

    def test_retry_rejects_wrong_port_cross_origin_and_supplied_arguments(self):
        with patch("ui.startup.subprocess.Popen") as popen:
            self.write("failed", port=self.port + 1, retry={"mode": "source"})
            self.assertEqual(self.status(), {"phase": "ready", "retry": False})
            self.assertEqual(self.retry(), 409)
            self.write("failed", retry={"mode": "source"})
            self.assertEqual(self.retry(Origin="https://example.com"), 403)
            self.assertEqual(self.retry('{"command":"ignored"}'), 400)
            popen.assert_not_called()

    def test_vanished_launcher_reports_failure_without_restarting(self):
        self.write("starting", pid=100)
        with patch.object(self.server.startup, "_launcher_missing", return_value=True):
            self.assertEqual(self.status(), {"phase": "failed", "retry": False})
        self.assertEqual(self.retry(), 409)

    def test_ready_state_written_as_launcher_exits_wins(self):
        self.write("loading", pid=100)

        def finished(pid):
            self.write("ready", pid=pid)
            return True

        with patch.object(self.server.startup, "_launcher_missing", side_effect=finished):
            self.assertEqual(self.status(), {"phase": "ready", "retry": False})


if __name__ == "__main__":
    unittest.main()
