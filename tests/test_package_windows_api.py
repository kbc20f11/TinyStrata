"""Exercise the AVITO Windows ZIP layout without downloading a toolkit or weights."""

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import zipfile


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "package-windows-api.py"
SPEC = importlib.util.spec_from_file_location("package_windows_api", SCRIPT)
packager = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(packager)


class ApiPackageTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.bin = self.root / "native" / "bin"
        self.cuda = self.root / "cuda" / "bin"
        self.crt = self.root / "redist"
        self.output = self.root / "output" / "tinystrata.zip"
        self.version = {"revision": "a" * 40, "date": "2026-12-03T10:00:00+09:00", "subject": "Pack the API"}
        for folder, names in (
            (self.bin, packager.NATIVE_FILES),
            (self.bin / "qwen4-tools", packager.QWEN4_TOOLS),
            (self.cuda / "x64", packager.CUDA_DLLS),
            (self.crt / "x64" / "Microsoft.VC145.CRT", packager.CRT_REQUIRED[:-1]),
            (self.crt / "x64" / "Microsoft.VC145.OpenMP", packager.CRT_REQUIRED[-1:]),
        ):
            folder.mkdir(parents=True)
            for filename in names:
                (folder / filename).write_bytes(filename.encode())
        for relative in (*[f"native/share/licenses/{name}" for name in packager.NATIVE_NOTICES],
                         *[f"cuda/licenses/{name}" for name in packager.CUDA_NOTICES],
                         "native/bin/model.gguf", "native/bin/unused.exe"):
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(relative.encode())
        self.receipt_path = self.bin.parent / "cuda-build.json"
        self.receipt = {
            "revision": self.version["revision"],
            "nvcc": "13.2.86",
            "architectures": ["86", "89", "120"],
            "binaries": {name: {"sass": packager.CUDA_BUILD_PLAN["binaries"][name].copy(),
                                "sha256": hashlib.sha256((self.bin / name).read_bytes()).hexdigest()}
                         for name in packager.NATIVE_FILES},
            "qwen4_tools": {name: hashlib.sha256((self.bin / "qwen4-tools" / name).read_bytes()).hexdigest()
                            for name in packager.QWEN4_TOOLS},
        }
        self.receipt_path.write_text(json.dumps(self.receipt), encoding="utf-8")
        self.embedded = self.root / "python.zip"
        with zipfile.ZipFile(self.embedded, "w") as archive:
            archive.writestr("python.exe", "fixture")
            archive.writestr("python312.zip", "fixture")
            archive.writestr("python312._pth", "old path")
        self.digest = hashlib.sha256(self.embedded.read_bytes()).hexdigest()

    def build(self, smoke=False, verified=True):
        with (mock.patch.object(packager, "PYTHON_EMBED_SHA256", self.digest),
              mock.patch.object(packager, "source_version", return_value=self.version),
              mock.patch.object(packager.subprocess, "run") as pip):
            packager.package(self.output, self.bin, self.cuda, self.crt, self.embedded,
                             smoke=smoke, require_verified_native=verified)
        return pip

    def test_packages_api_and_all_native_engines_in_avito_layout(self):
        pip = self.build()
        guest_dependencies = pip.call_args.args[0]
        self.assertIn("win_amd64", guest_dependencies)
        self.assertIn("cp312", guest_dependencies)
        self.assertIn(str(packager.ROOT / "requirements.txt"), guest_dependencies)
        self.assertIn(str(packager.ROOT / "cmake" / "qwen4-requirements.txt"), guest_dependencies)
        with zipfile.ZipFile(self.output) as archive:
            names = set(archive.namelist())
            for filename in packager.NATIVE_FILES + packager.CRT_REQUIRED:
                self.assertIn(f"TinyStrata-work/build/{filename}", names)
            for filename in packager.CUDA_DLLS:
                self.assertIn(f"TinyStrata-work/runtime/{filename}", names)
            for filename in packager.QWEN4_TOOLS:
                self.assertIn(f"TinyStrata-work/build/qwen4-tools/{filename}", names)
            self.assertIn("TinyStrata/serve/server.py", names)
            self.assertIn("TinyStrata/cuda-build.json", names)
            self.assertIn("TinyStrata/licenses/TinyStrata/ggml/LICENSE", names)
            self.assertIn("TinyStrata/licenses/NVIDIA/libcublas/LICENSE", names)
            self.assertIn("python/python.exe", names)
            self.assertIn("..\\TinyStrata", archive.read("python/python312._pth").decode().splitlines())
            self.assertEqual(json.loads(archive.read("TinyStrata/VERSION.json")), self.version)
            self.assertFalse(any(name.endswith((".gguf", ".pyc")) or "/.tinystrata/" in name
                                 or "/ui/" in name or name.endswith("unused.exe") for name in names))

    def test_preserves_existing_zip_when_native_file_is_missing(self):
        self.output.parent.mkdir()
        self.output.write_bytes(b"previous good archive")
        (self.bin / "tinystrata-vision.exe").unlink()
        with self.assertRaisesRegex(ValueError, "tinystrata-vision.exe"):
            self.build()
        self.assertEqual(self.output.read_bytes(), b"previous good archive")
        self.assertEqual(list(self.output.parent.iterdir()), [self.output])

    def test_does_not_publish_when_extracted_api_fails(self):
        with (mock.patch.object(packager, "smoke_archive", side_effect=ValueError("startup failed")),
              self.assertRaisesRegex(ValueError, "startup failed")):
            self.build(smoke=True)
        self.assertFalse(self.output.exists())

    def test_rejects_cuda_receipt_for_different_revision(self):
        self.receipt["revision"] = "b" * 40
        self.receipt_path.write_text(json.dumps(self.receipt), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "does not match the API source revision"):
            self.build()
        self.assertFalse(self.output.exists())

    def test_rejects_cuda_binary_that_changed_after_verification(self):
        (self.bin / "tinystrata-vision.exe").write_bytes(b"different executable")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch for tinystrata-vision.exe"):
            self.build()
        self.assertFalse(self.output.exists())

    def test_vision_requires_blackwell_architecture_specific_code(self):
        self.receipt["binaries"]["tinystrata-vision.exe"]["sass"] = ["86", "89", "120"]
        self.receipt_path.write_text(json.dumps(self.receipt), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "missing native machine code for tinystrata-vision.exe"):
            self.build()
        self.assertFalse(self.output.exists())

    def test_rejects_modified_qwen4_packer(self):
        (self.bin / "qwen4-tools" / "iq_pack.py").write_bytes(b"modified packer")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch for Qwen4 tool iq_pack.py"):
            self.build()
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
