"""Desktop updates against synthetic release assets. Never call GitHub or launch Setup."""
import hashlib
import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import urllib.request

from ui import desktop_update as updates


class TestDesktopUpdate(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "テスト" / "updates"
        self.release = dict(tag_name="v1.0.0.10", draft=False, prerelease=False, assets=[])
        self.files = {}
        for name in ("TinyStrataUISetup.exe", "TinyStrataSetup.exe", "TinyStrata-ui-windows-x64-abcdef000001.zip",
                     *(f"TinyStrata-api-windows-x64-{b}-123456abcdef.zip" for b in ("cuda", "hip", "sycl"))):
            data = name.encode() * 100
            self.files[name] = data
            self.release["assets"].append(dict(name=name, size=len(data), digest="sha256:" + hashlib.sha256(data).hexdigest()))
        self.requests = []
        self.network = patch.object(updates, "_open", side_effect=self.open)
        self.open_mock = self.network.start()
        self.addCleanup(self.network.stop)

    def service(self, backend="hip", *, prerelease=False):
        service = updates.DesktopUpdate(self.root, backend, "1.0.0.9", prerelease=prerelease)
        self.addCleanup(service.close)
        return service

    def open(self, url):
        self.requests.append(url)
        if url == "https://api.github.com/repos/kbc20f11/TinyStrata/releases/latest":
            return io.BytesIO(json.dumps(self.release).encode())
        name = url.split("/")[-1]
        self.assertEqual(url, f"https://github.com/kbc20f11/TinyStrata/releases/download/{self.release['tag_name']}/{name}")
        return io.BytesIO(self.files[name])

    def wait(self, service, expected):
        deadline = time.monotonic() + 4
        while service.public()["state"] in ("checking", "downloading") and time.monotonic() < deadline:
            time.sleep(.01)
        status = service.public()
        self.assertEqual(status["state"], expected, status)
        return status

    def test_exact_assets_and_restart(self):
        for backend in ("cuda", "hip", "sycl"):
            with self.subTest(backend=backend):
                self.root = self.root.parent / backend
                service = self.service(backend)
                self.assertTrue(service.public()["auto"])
                service.check()
                status = self.wait(service, "ready")
                self.assertEqual(status["version"], "v1.0.0.10")
                expected = [updates._SETUP, "TinyStrata-ui-windows-x64-abcdef000001.zip",
                            f"TinyStrata-api-windows-x64-{backend}-123456abcdef.zip"]
                self.assertEqual([s.split("/")[-1] for s in self.requests[1:]], expected)
                self.assertEqual(status["total"], sum(len(self.files[s]) for s in expected))
                self.assertEqual(status["received"], status["total"])
                service.close()
                resumed = self.service(backend)
                resumed.check()
                self.wait(resumed, "ready")
                self.assertEqual(resumed.prepare_install(), dict(version=status["version"],
                                 sha256=hashlib.sha256(self.files[updates._SETUP]).hexdigest()))
                self.assertEqual(len(self.requests), 5)
                self.requests.clear()

    def test_non_stable_or_previous_version(self):
        service = self.service()
        for tag, draft, pre in (("v1.0.0.8", False, False), ("v1.0.0.9", False, False),
                                ("v2.0.0.0", True, False), ("v2.0.0.0-rc", False, True)):
            self.release.update(tag_name=tag, draft=draft, prerelease=pre)
            service.check()
            self.wait(service, "current")
        self.assertEqual(self.requests, [updates._LATEST] * 4)

    def test_same_number_stable_update_only_for_prerelease(self):
        for backend in ("cuda", "sycl"):
            with self.subTest(backend=backend), patch.object(threading, "Timer") as timer:
                self.root = self.root.parent / backend
                self.requests.clear()
                service = self.service(backend, prerelease=True)
                service.start()
                self.assertEqual(timer.call_args.args[0], 20)
                for tag, pre in (("v1.0.0.8", False), ("v1.0.0.10-beta.1", True)):
                    self.release.update(tag_name=tag, prerelease=pre)
                    service._begin(False)
                    self.wait(service, "current")
                self.assertEqual(self.requests, [updates._LATEST] * 2)
                self.release.update(tag_name="v1.0.0.9", prerelease=False)
                service._begin(False)
                status = self.wait(service, "ready")
                self.assertEqual(status["current"], status["version"])
                self.assertNotIn("prerelease", status)
                self.assertEqual(len(self.requests), 6)
                service.close()
                # Restarting before installation must not discard the staged release.
                resumed = self.service(backend, prerelease=True)
                resumed.start()
                resumed.check()
                self.wait(resumed, "ready")
                self.assertEqual(resumed.prepare_install()["version"], "v1.0.0.9")
                self.assertEqual(len(self.requests), 7)
                resumed.close()
                installed = self.service(backend)
                installed.start()
                self.assertFalse((self.root / "v1.0.0.9").exists())
                installed._begin(False)
                self.wait(installed, "current")
                self.assertEqual(len(self.requests), 8)

    def test_reject_untrusted_asset_or_bad_version_before_download(self):
        service = self.service()
        for change in ({"name": "../TinyStrataUISetup.exe"}, {"size": -1}, {"size": 2**42},
                       {"browser_download_url": "https://example.org/other.exe"}, {"digest": None}):
            with patch.dict(self.release["assets"][0], change):
                service.check()
                self.wait(service, "error")
        for tag in ("v1.0.0.65536", "v1.0.0.010", "v1.2.3.4/.."):
            self.release.update(tag_name=tag)
            service.check()
            self.wait(service, "error")
        self.assertEqual(self.requests, [updates._LATEST] * 8)

    def test_interrupt_then_retry_and_detect_tampering(self):
        service = self.service()
        target = self.release["assets"][2]["name"]
        for bad in (b"short", self.files[target] + b"x", b"x" * len(self.files[target])):
            with patch.dict(self.files, {target: bad}):
                service.check()
                self.wait(service, "error")
            self.assertFalse(list(self.root.rglob("*.part")))
        service.check()
        status = self.wait(service, "ready")
        self.assertEqual(sum(url.endswith(".exe") for url in self.requests), 1)
        for name in (target, updates._SETUP, self.release["assets"][4]["name"]):
            path = self.root / status["version"] / name
            path.write_bytes(b"x" * path.stat().st_size)
            with self.assertRaises(RuntimeError):
                service.prepare_install()
            self.open_mock.side_effect = TimeoutError()
            service._begin(False)
            self.wait(service, "error")
            self.open_mock.side_effect = self.open
            service.check()
            self.wait(service, "ready")

    def test_disk_full_and_private_error(self):
        service = self.service()
        with patch.object(updates.shutil, "disk_usage") as disk:
            disk.return_value.free = 0
            service.check()
            self.assertIn("空き容量", self.wait(service, "error")["error"])
        self.assertEqual(self.requests, [updates._LATEST])
        self.open_mock.side_effect = OSError("private data")
        service.check()
        self.assertNotIn("private data", str(self.wait(service, "error")))

    def test_automatic_schedule_opt_out_and_manual_check(self):
        service = self.service()
        with patch.object(threading, "Timer") as timer:
            service.start()
            self.assertEqual(timer.call_args.args[0], 20)
            service.set_auto(False)
            timer.return_value.cancel.assert_called_once()
            service.close()
            new = self.service()
            new.start()
            self.assertFalse(new.public()["auto"])
            self.assertEqual(timer.call_count, 1)
            new.check()
            self.wait(new, "ready")
            new.set_auto(True)
            new.check()
            self.wait(new, "ready")
            self.assertEqual(timer.call_args.args[0], 6 * 3600)

    def test_deduplicate_and_cancel(self):
        service = self.service()
        started, finish = threading.Event(), threading.Event()

        def pause(url):
            started.set()
            finish.wait(3)
            return self.open(url)

        self.open_mock.side_effect = pause
        service._begin(False)
        self.assertTrue(started.wait(2))
        service.check()
        service.set_auto(False)
        finish.set()
        self.wait(service, "idle")
        self.assertEqual(self.requests, [updates._LATEST])

    def test_cleanup_preserves_unrelated_files(self):
        service = self.service()
        service.check()
        old = self.root / self.wait(service, "ready")["version"]
        (old / "unrelated.txt").write_text("kept")
        self.release.update(tag_name="v1.0.1.0")
        service.check()
        self.wait(service, "ready")
        self.assertEqual(list(old.iterdir()), [old / "unrelated.txt"])

    def test_start_after_upgrade_cleans_owned_versions_even_when_auto_offline(self):
        service = self.service()
        service.set_auto(False)
        service.check()
        old = self.root / self.wait(service, "ready")["version"]
        service.close()
        user_dir = self.root / "v1.0.0.1"
        user_dir.mkdir()
        user_file = user_dir / updates._SETUP
        user_file.write_text("untouched")
        self.requests.clear()
        new = updates.DesktopUpdate(self.root, "hip", "1.0.0.10")
        self.addCleanup(new.close)
        new.start()
        self.assertFalse(old.exists())
        self.assertFalse(new.public()["auto"])
        self.assertEqual(user_file.read_text(), "untouched")
        self.assertEqual(self.requests, [])

    def test_temporary_refresh_failure_keeps_the_verified_release(self):
        service = self.service()
        service.check()
        before = self.wait(service, "ready")
        self.open_mock.side_effect = TimeoutError()
        service._begin(False)
        self.assertEqual(self.wait(service, "ready"), before)
        self.assertEqual(service.prepare_install()["version"], before["version"])

    def test_unknown_directory_and_invalid_marker_are_not_owned(self):
        service = self.service()
        folder = self.root / self.release["tag_name"]
        folder.mkdir(parents=True)
        user_file = folder / updates._SETUP
        user_file.write_text("untouched")
        service.check()
        self.wait(service, "error")
        marker = self.root / (".owned-" + folder.name)
        marker.write_text(updates._SETUP + "\n../outside\n")
        service.check()
        self.wait(service, "error")
        self.release.update(tag_name="v2.0.0.0")
        service.check()
        self.wait(service, "ready")
        self.assertEqual(user_file.read_text(), "untouched")

    def test_reject_redirect_outside_cdn(self):
        handler = updates._GitHubRedirects()
        request = urllib.request.Request(updates._DOWNLOAD + "v1.0.0.10/TinyStrataUISetup.exe")
        for url in ("http://release-assets.githubusercontent.com/unsafe", "https://evil.example/",
                    "https://release-assets.githubusercontent.com@evil.example/", "https://127.0.0.1/"):
            with self.assertRaises(RuntimeError):
                handler.redirect_request(request, None, 302, "", {}, url)


if __name__ == "__main__":
    unittest.main()
