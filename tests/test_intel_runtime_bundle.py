"""Installer regression tests for the shared Windows Intel runtime ZIP."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import zipfile


ROOT = Path(__file__).resolve().parents[1]
STAGE = "TinyStrata-work/intel-stages/b390-qwen36"
MODEL = "qwen3.6-35b-a3b"
URL = "https://github.com/kbc20f11/TinyStrata/releases/download/fixture/portable.zip"


def sha(content):
    return hashlib.sha256(content).hexdigest()


def quote(value):
    return "'" + str(value).replace("'", "''") + "'"


@unittest.skipUnless(os.name == "nt" and shutil.which("powershell.exe"), "requires Windows PowerShell")
class IntelRuntimeBundleTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="tinystrata-bundle-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.archive = self.root / "source.zip"
        self.catalog = self.root / "catalog.json"
        self.cache = self.root / "cache"
        self.destination = self.root / "stage"
        names = ["tinystrata-intel.exe", "licenses/TinyStrata/LICENSE", "licenses/TinyStrata/NOTICE",
                 "licenses/TinyStrata/third_party/ggml/LICENSE", "licenses/TinyStrata/third_party/licenses/gufo.txt",
                 "licenses/compiler/credist.txt"]
        self.payloads = {name: name.encode() for name in names}
        files = [{"RelativePath": name, "Sha256": sha(content), "Bytes": len(content),
                  "Component": "compiler" if name.startswith("licenses/compiler/") else "tinystrata",
                  "RedistributionEvidence": "test fixture"} for name, content in self.payloads.items()]
        self.manifest = json.dumps({"Schema": 1, "Backend": "sycl", "State": "staged", "Experimental": True,
                                    "ModelFamilies": [], "ModelsIncluded": False, "DriverIncluded": False,
                                    "GlobalPathChanged": False, "MklEnabled": False,
                                    "DynamicRuntimeSeeds": [], "Files": files}).encode()
        self.payloads[".tinystrata-intel-runtime.json"] = self.manifest

    def write_zip(self, entries):
        with zipfile.ZipFile(self.archive, "w") as archive:
            for name, data in entries.items():
                archive.writestr(name, data)

    def write_catalog(self, *, stage=None, cache_only=False):
        catalog = json.loads((ROOT / "cmake/intel-runtime-catalog.json").read_bytes())
        catalog.pop("bundle", None)
        archive_digest = sha(self.archive.read_bytes())
        descriptor = {"bytes": self.archive.stat().st_size, "sha256": archive_digest}
        artifact = {"id": "fixture", "profile": "generic" if cache_only else "b390-qwen36", "model": MODEL,
                    "aot_target": "" if cache_only else "intel_gpu_ptl_h", "experimental": True,
                    "manifest_sha256": sha(self.manifest),
                    "executable_sha256": sha(self.payloads["tinystrata-intel.exe"])}
        if stage:
            catalog["bundle"] = {"url": URL, **descriptor}
            artifact["bundle_stage"] = stage
        else:
            artifact.update(descriptor)
            artifact.update({"cache_only": True} if cache_only else {"url": URL})
        catalog["artifacts"] = [artifact]
        self.catalog.write_text(json.dumps(catalog), encoding="utf-8")
        return self.cache / f"intel-{archive_digest[:16]}" / f"{archive_digest}.zip"

    def run_powershell(self, command, *, allow_download=False):
        cmake = ROOT / "cmake"
        script = ("$ErrorActionPreference='Stop'; "
                  "Import-Module (Join-Path $PSHOME 'Modules/Microsoft.PowerShell.Utility'); . " +
                  quote(cmake / "install-intel-runtime.ps1") + "; . " +
                  quote(cmake / "intel-runtime-package.ps1") + "; ")
        if allow_download:
            script += ("function Get-VerifiedDownload { param($Uri,$Destination,$Sha256) "
                       "if ($Uri -cne " + quote(URL) + ") { throw 'Unexpected download URL' }; "
                       "[IO.Directory]::CreateDirectory((Split-Path -Parent $Destination)) | Out-Null; "
                       "[IO.File]::Copy(" + quote(self.archive) + ",$Destination); "
                       "if ((Get-FileHash -LiteralPath $Destination).Hash -ine $Sha256) "
                       "{ throw 'Unexpected download hash' }; $Destination }; ")
        else:
            script += "function Get-VerifiedDownload { throw 'Unexpected download call' }; "
        return subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                               "-Command", script + command], capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=30)

    def receive(self, *, cache_only=False):
        command = ("Receive-TinyStrataIntelRuntime -CatalogPath " + quote(self.catalog) +
                   " -CacheRoot " + quote(self.cache) + " -StageDirectory " + quote(self.destination))
        if cache_only:
            command += " -Profile generic -Model " + quote(MODEL) + " -AotTarget ''"
        return self.run_powershell(command + " | Out-Null", allow_download=not cache_only)

    def assert_installed_payload(self):
        actual = {path.relative_to(self.destination).as_posix(): path.read_bytes()
                  for path in self.destination.rglob("*") if path.is_file()}
        self.assertEqual(actual, self.payloads)

    def test_bundle_receives_only_the_pinned_stage(self):
        entries = {f"{STAGE}/{name}": data for name, data in self.payloads.items()}
        entries.update({"TinyStrata/serve/server.py": b"unrelated API payload",
                        f"{STAGE}-extra/tinystrata-intel.exe": b"similar prefix",
                        "TinyStrata-work/intel-stages/b390-gemma4/tinystrata-intel.exe": b"other stage"})
        self.write_zip(entries)
        self.write_catalog(stage=STAGE)
        result = self.receive()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_installed_payload()

    def test_bad_or_missing_bundle_stage_never_creates_destination(self):
        for entries, expected in (
                ({f"{STAGE}/../outside.dll": b"bad"}, "unsafe path"),
                ({f"{STAGE}/case.dll": b"one", f"{STAGE}/CASE.dll": b"two"}, "duplicate"),
                ({f"{STAGE}-other/tinystrata-intel.exe": b"wrong prefix"}, "stage is missing")):
            with self.subTest(expected=expected):
                self.write_zip(entries)
                command = ("Expand-TinyStrataIntelRuntimeArchive -Archive " + quote(self.archive) +
                           " -Destination " + quote(self.destination) + " -BundleStage " + quote(STAGE))
                result = self.run_powershell(command)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(expected, result.stderr)
                self.assertFalse(self.destination.exists())

    def test_qwen4_archive_allows_only_pinned_tool_paths(self):
        stage = "TinyStrata-work/intel-stages/b390-qwen4"
        known = f"{stage}/qwen4-tools/prepare_qwen4.py"
        unknown = f"{stage}/qwen4-tools/unlisted.py"
        command = ("Expand-TinyStrataIntelRuntimeArchive -Archive " + quote(self.archive) +
                   " -Destination " + quote(self.destination) + " -BundleStage " + quote(stage))
        self.write_zip({known: b"validated script", unknown: b"unexpected script"})
        result = self.run_powershell(command + " -Qwen4")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Unexpected Intel archive file", result.stderr)
        self.assertFalse(self.destination.exists())
        self.write_zip({known: b"validated script"})
        self.assertNotEqual(self.run_powershell(command).returncode, 0)
        result = self.run_powershell(command + " -Qwen4")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.destination / "qwen4-tools/prepare_qwen4.py").read_bytes(), b"validated script")

    def test_generic_uses_only_a_verified_cached_flat_archive(self):
        self.write_zip(self.payloads)
        cached = self.write_catalog(cache_only=True)
        missing = self.receive(cache_only=True)
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn("does not publish a generic Intel runtime", missing.stderr)
        self.assertFalse(self.destination.exists())

        cached.parent.mkdir(parents=True)
        content = self.archive.read_bytes()
        cached.write_bytes(bytes([content[0] ^ 1]) + content[1:])
        corrupt = self.receive(cache_only=True)
        self.assertNotEqual(corrupt.returncode, 0)
        self.assertIn("checksum mismatch", corrupt.stderr)
        self.assertFalse(self.destination.exists())

        cached.write_bytes(content)
        valid = self.receive(cache_only=True)
        self.assertEqual(valid.returncode, 0, valid.stderr)
        self.assert_installed_payload()

    def resolve_setup_bundle(self, bundle):
        self.catalog.write_text(json.dumps({"schema": 1, "backend": "sycl",
                                           "availability": "published", "bundle": bundle}), encoding="utf-8")
        status = self.root / "setup-status.txt"
        if status.exists():
            status.unlink()
        command = ("function Invoke-WebRequest { param($Uri) "
                   "if ($Uri -cne "
                   "'https://raw.githubusercontent.com/kbc20f11/TinyStrata/refs/heads/main/cmake/intel-runtime-catalog.json') "
                   "{ throw 'Unexpected catalog URL' }; "
                   "[pscustomobject]@{StatusCode=200;Content=[IO.File]::ReadAllText(" + quote(self.catalog) + ")} }; "
                   "& " + quote(ROOT / "installer/resolve-intel-runtime.ps1") + " -StatusFile " + quote(status))
        return self.run_powershell(command), status

    def test_online_setup_reads_the_current_intel_pin(self):
        release = "https://github.com/kbc20f11/TinyStrata/releases/download/windows-beta/"
        for identity in ("1111111", "2222222"):
            name = f"TinyStrata-api-windows-x64-sycl-{identity}.zip"
            bundle = {"url": release + name, "sha256": sha(identity.encode()),
                      "bytes": 907232059, "unpacked_bytes": 2643264528}
            with self.subTest(identity=identity):
                result, status = self.resolve_setup_bundle(bundle)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(status.read_text(encoding="utf-8").splitlines(),
                                 [name, bundle["url"], bundle["sha256"], "907232059", "2643264528"])

    def test_online_setup_rejects_a_nonrelease_url_or_unverifiable_pin(self):
        bundle = {"url": "https://github.com/kbc20f11/TinyStrata/releases/download/windows-beta/"
                         "TinyStrata-api-windows-x64-sycl-1111111.zip",
                  "sha256": "a" * 64, "bytes": 4, "unpacked_bytes": 8}
        for changes in ({"url": bundle["url"].replace("github.com/", "example.org/")},
                        {"sha256": "unknown"}, {"bytes": "4"}, {"unpacked_bytes": -1}):
            with self.subTest(changes=changes):
                result, status = self.resolve_setup_bundle({**bundle, **changes})
                self.assertNotEqual(result.returncode, 0, result.stderr)
                self.assertFalse(status.exists())


if __name__ == "__main__":
    unittest.main()
