"""Exercise the desktop-only HTTP boundary and the real one-way update pipe."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

import psutil

from ui import desktop_update as updates
from ui.server import UIServer


class UpdateHTTP(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "利用者"
        self.server = self.enterContext(UIServer(0, 9, data_dir=root))
        self.enterContext(patch("ui.server.Handler.log_message"))
        self.port = self.server.server_port
        self.headers = {"Origin": f"http://127.0.0.1:{self.port}", "Sec-Fetch-Site": "same-origin",
                        "Content-Type": "application/json"}
        self.updater = updates.DesktopUpdate(root / "updates", "hip", "1.0.0.0")
        self.server.updater = self.updater
        reader, writer = os.pipe()
        self.reader = self.enterContext(os.fdopen(reader, "rb"))
        self.server.update_pipe = os.fdopen(writer, "wb", buffering=0)
        self.version = "v1.0.0.1"
        self.files = {"TinyStrataUISetup.exe": b"synthetic installer",
                      "TinyStrata-ui-windows-x64-aaaa5555ff11.zip": b"synthetic desktop",
                      "TinyStrata-api-windows-x64-hip-ffff5555aa11.zip": b"synthetic AMD runtime"}
        self.digest = hashlib.sha256(self.files["TinyStrataUISetup.exe"]).hexdigest()
        self.network = self.enterContext(patch.object(updates, "_open", side_effect=self.fixture))
        worker = threading.Thread(target=self.server.serve_forever, args=(.01,), daemon=True)
        worker.start()
        self.addCleanup(worker.join, 3)
        self.addCleanup(self.server.shutdown)

    def fixture(self, url):
        if url == updates._LATEST:
            assets = [dict(name=k, size=len(v), digest="sha256:" + hashlib.sha256(v).hexdigest())
                      for k, v in self.files.items()]
            return io.BytesIO(json.dumps(dict(tag_name=self.version, draft=False, prerelease=False, assets=assets)).encode())
        return io.BytesIO(self.files[url.rsplit("/", 1)[1]])

    def request(self, body=None, *, method=None, headers=None, expect=200):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=4)
        try:
            content = json.dumps(body).encode() if body is not None else None
            conn.request(method or ("POST" if content else "GET"), "/local-ui/update", content,
                         self.headers if headers is None else headers)
            result = conn.getresponse()
            raw = result.read()
            if expect is None:
                return result.status
            self.assertEqual(result.status, expect, raw[:200])
            self.assertEqual(result.getheader("Cache-Control"), "no-store")
            if "application/json" in result.getheader("Content-Type", "") and raw:
                return json.loads(raw)
            return raw
        finally:
            conn.close()

    def ready(self):
        self.assertEqual(self.request({"action": "check"})["state"], "checking")
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            status = self.request()
            if status["state"] == "ready":
                return
            self.assertIn(status["state"], ("checking", "downloading"), status)
            time.sleep(.01)
        self.fail("Update did not become ready")

    def sent(self):
        self.server.update_pipe.close()
        return self.reader.read()

    def test_non_desktop_is_read_only(self):
        self.server.updater = None
        self.assertEqual(self.request(), {"state": "unsupported"})
        self.assertEqual(self.request(method="HEAD"), b"")
        self.request({"action": "check"}, expect=405)
        self.network.assert_not_called()

    def test_reject_untrusted_or_malformed_requests(self):
        for changes, status in (({"Origin": "https://example.org"}, 403), ({"Origin": ""}, 403),
                                ({"Sec-Fetch-Site": "cross-site"}, 403), ({"Sec-Fetch-Site": ""}, 403),
                                ({"Host": "example.org"}, 403), ({"Content-Type": "text/plain"}, 415)):
            self.request({"action": "check"}, headers={**self.headers, **changes}, expect=status)
        for body in ([], {}, {"action": "install", "sha256": self.digest}, {"action": "check", "url": "/"},
                     {"action": "x" * 256}, *({"action": "auto", "enabled": v} for v in (1, 0, "false", [], None))):
            self.request(body, expect=400)
        self.request({"action": "check"}, method="PUT", expect=405)
        self.request({"action": "install"}, expect=409)
        self.assertEqual(self.sent(), b"")
        self.network.assert_not_called()

    def test_only_verified_bytes_can_be_sent(self):
        self.ready()
        (self.updater.directory / self.version / "TinyStrataUISetup.exe").write_bytes(b"tampered")
        self.request({"action": "install"}, expect=409)
        self.assertEqual(self.request()["state"], "error")
        self.assertEqual(self.sent(), b"")

    def test_simultaneous_install_requests_send_one_message(self):
        self.ready()
        gate = threading.Barrier(3, timeout=4)

        def install():
            gate.wait()
            return self.request({"action": "install"}, expect=None)

        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(install) for _ in range(3)]
            self.assertEqual(sorted(job.result() for job in futures), [200, 409, 409])
        self.assertEqual(self.updater._begin(False)["state"], "installing")
        self.assertEqual(self.sent(), f"{self.version} {self.digest}\n".encode("ascii"))

    def test_cancelled_setup_retry_and_concurrent_actions(self):
        self.assertFalse(self.request({"action": "auto", "enabled": False})["auto"])
        self.ready()
        with patch("ui.server._setup_running") as running:
            status = self.request({"action": "install"})
            self.assertEqual(status["state"], "installing")
            self.assertNotIn(self.digest, str(status))
            self.assertEqual(self.request()["state"], "installing")
            running.assert_not_called()
        for body in ({"action": "install"}, {"action": "auto", "enabled": True}, {"action": "check"}):
            self.request(body, expect=409)
        self.assertFalse(self.request()["auto"])
        self.assertEqual(self.network.call_count, 4)
        installer = Mock(info={"name": "TinyStrataUISetup.exe"})
        installer.exe.return_value = str(self.updater.directory / self.version / "TinyStrataUISetup.exe")
        with patch.object(psutil, "process_iter", return_value=[installer]):
            self.server.next_update_probe = 0
            self.assertEqual(self.request()["state"], "installing")
            installer.exe.side_effect = psutil.AccessDenied()
            self.server.next_update_probe = 0
            self.assertEqual(self.request()["state"], "installing")
            installer.exe.side_effect = None
            installer.exe.return_value = str(Path("other-install") / "TinyStrataUISetup.exe")
            self.server.next_update_probe = 0
            self.assertEqual(self.request()["state"], "error")
        self.assertTrue(self.request()["error"])
        self.ready()
        self.assertEqual(self.network.call_count, 5)  # refresh metadata only
        self.assertEqual(self.request({"action": "install"})["state"], "installing")
        self.assertEqual(self.sent(), f"{self.version} {self.digest}\n".encode("ascii") * 2)

    def test_broken_host_pipe_never_leaves_the_ui_installing(self):
        self.ready()
        self.server.update_pipe.close()
        result = self.request({"action": "install"}, expect=503)
        self.assertNotIn(self.digest, str(result))
        self.assertEqual(self.request()["state"], "error")
        self.ready()


if __name__ == "__main__":
    unittest.main()
