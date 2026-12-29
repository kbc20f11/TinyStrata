"""Exercise the portable Windows ZIP layout without downloading a toolkit or weights."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import zipfile

from installer import portable_api, portable_hip, portable_intel
from serve.intel_models import MODEL_PROFILES, QWEN4_PROFILE


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "package-windows-api.py"
SPEC = importlib.util.spec_from_file_location("package_windows_api", SCRIPT)
packager = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(packager)
GPU_SPEC = importlib.util.spec_from_file_location(
    "package_windows_gpu_api", SCRIPT.with_name("package-windows-gpu-api.py"))
gpu_packager = importlib.util.module_from_spec(GPU_SPEC)
GPU_SPEC.loader.exec_module(gpu_packager)


def cpu_fixture(test, runtime, root):
    archive = root / "cpu.zip"
    digest = hashlib.sha256()
    with zipfile.ZipFile(archive, "w") as binary:
        for name in runtime.FILES:
            payload = name.encode()
            binary.writestr(name, payload)
            digest.update(hashlib.sha256(payload).digest())
        for other in ("llama-cli.exe", "ggml-rpc.dll", "../unexpected.exe", "weights.gguf"):
            binary.writestr(other, b"excluded")
    test.enterContext(mock.patch.object(runtime, "ZIP_SIZE", archive.stat().st_size))
    test.enterContext(mock.patch.object(runtime, "ZIP_SHA256", hashlib.sha256(archive.read_bytes()).hexdigest()))
    test.enterContext(mock.patch.object(runtime, "FILES_SHA256", digest.hexdigest()))
    return archive


def assert_cpu_files(test, names):
    prefix = "TinyStrata/proofread-cpu/"
    test.assertIn("TinyStrata/serve/proofread_runtime.py", names)
    test.assertEqual({name[len(prefix):] for name in names if name.startswith(prefix)},
                     {*packager.proofreader.FILES, "NOTICE.txt"})
    test.assertNotIn("TinyStrata/unexpected.exe", names)


class WindowsSetupTest(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "win32", "Windows update handoff")
    def test_update_waits_only_for_target_and_never_switches_after_cancel(self):
        script = r"""
$ErrorActionPreference = 'Stop'
$source = (Resolve-Path 'installer/install-runtime.ps1').Path
$ast = [Management.Automation.Language.Parser]::ParseFile($source, [ref]$null, [ref]$null)
foreach ($fn in $ast.FindAll({ param($node)
    $node -is [Management.Automation.Language.FunctionDefinitionAst] -and
    $node.Name -in 'Test-InstallBusy', 'Wait-ForUpdateWindow', 'Assert-InstallIdle'
}, $true)) { . ([scriptblock]::Create($fn.Extent.Text)) }
$root = 'C:\test\desktop'
$UpdateSetup = "$root\TinyStrata-work\runtime\ui\updates\v1.0.0.1\TinyStrataUISetup.exe"
$UpdateCancelFile = Join-Path $env:TEST_STAGE 'cancel'
function Get-CimInstance {
    param($ClassName, $Property)
    foreach ($path in $script:running) { [pscustomobject]@{ExecutablePath=$path} }
}
function Start-Sleep { param($Milliseconds) $script:running = @($UpdateSetup) }
$script:running = @($UpdateSetup, "$root-old\TinyStrataNative.exe")
Assert-InstallIdle $root
if ((Wait-ForUpdateWindow $root) -ne 'update:switch') { throw 'Idle did not switch' }
foreach ($path in 'TinyStrataNative.exe','python\python.exe','other\TinyStrataUISetup.exe') {
    $script:running += "$root\$path"
    if (((Wait-ForUpdateWindow $root) -join ',') -ne 'update:wait,update:switch') {
        throw 'Setup skipped the active target'
    }
}
[IO.File]::WriteAllText($UpdateCancelFile, 'cancel')
$script:running += "$root\TinyStrataNative.exe"
try {
    Wait-ForUpdateWindow $root | ForEach-Object { if ($_ -eq 'update:switch') { throw 'Switched after cancel' } }
    throw 'Missing cancellation'
} catch { if ($_.Exception.Message -ne 'Update cancelled.') { throw } }
exit 0
"""
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                           cwd=SCRIPT.parents[1], env=dict(os.environ, TEST_STAGE=tmp), check=True, timeout=30)

    @unittest.skipUnless(sys.platform == "win32", "Windows installer probe")
    def test_probe_uses_no_inherited_api_key_and_restores_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, TINYSTRATA_API_KEY="local-fixture", STRATA_API_KEY="upstream-fixture",
                       TEST_PYTHON=sys.executable, TEST_STAGE=tmp)
            script = r"""
$ErrorActionPreference = 'Stop'
$source = (Resolve-Path 'installer/install-runtime.ps1').Path
$ast = [Management.Automation.Language.Parser]::ParseFile($source, [ref]$null, [ref]$null)
$fn = $ast.Find({ param($node)
    $node -is [Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'Start-ProbePython'
}, $true)
. ([scriptblock]::Create($fn.Extent.Text))
$log = Join-Path $env:TEST_STAGE 'probe'
$code = "import os; print('STRATA_API_KEY' not in os.environ and 'TINYSTRATA_API_KEY' not in os.environ)"
$child = Start-ProbePython $env:TEST_PYTHON $env:TEST_STAGE @('-B', '-c', $code) $log
try {
    if (-not $child.WaitForExit(10000)) { throw 'Probe timed out' }
    if ((Get-Content -LiteralPath "$log.out" -Encoding UTF8) -ne 'True') { throw 'Probe inherited credentials' }
} finally {
    if (-not $child.HasExited) { $child.Kill(); $child.WaitForExit() }
    $child.Dispose()
}
if ($env:TINYSTRATA_API_KEY -cne 'local-fixture' -or $env:STRATA_API_KEY -cne 'upstream-fixture') {
    throw 'Parent credentials changed'
}
"""
            subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                           cwd=SCRIPT.parents[1], env=env, check=True, timeout=30)

    def test_both_editions_use_only_japanese(self):
        setup = (SCRIPT.parents[1] / "installer" / "TinyStrataSetup.iss").read_text(encoding="utf-8-sig")
        languages = setup.split("[Languages]", 1)[1].split("[", 1)[0]
        self.assertEqual(languages.strip(), r'Name: "japanese"; MessagesFile: "compiler:Languages\Japanese.isl"')
        self.assertIn("ShowLanguageDialog=no", setup)
        self.assertNotRegex(setup, r"(?im)^english\.")


class PortableIntelProfilesTest(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "win32", "requires Windows PowerShell")
    def test_intel_source_build_without_a_published_catalog(self):
        revision = "a" * 40
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            native = root / "TinyStrata-work"
            stages = native / "intel-stages"
            cmake = root / "cmake"
            cmake.mkdir()
            for filename in ("stage-windows-intel-api.ps1", "install-intel-runtime.ps1"):
                shutil.copy2(packager.ROOT / "cmake" / filename, cmake)
            plan = dict(packager.CUDA_BUILD_PLAN, qwen4_draft_vocab_sha256=hashlib.sha256(
                b"qwen4-tools/draft_vocab.bin").hexdigest())
            (cmake / "windows-api-cuda.json").write_text(json.dumps(plan))
            hashes = {}
            for stage in ("b390-qwen36", "b390-gemma4", "b390-lfm25", "b390-qwen4"):
                directory = stages / stage
                files = []
                manifest = dict(Schema=1, Backend="sycl", State="staged", Experimental=True, ModelFamilies=[],
                                ModelsIncluded=False, DriverIncluded=False, GlobalPathChanged=False, MklEnabled=True,
                                DynamicRuntimeSeeds=[], VisionEnabled=stage != "b390-lfm25", Files=files,
                                native_compile_commit=revision, staging_source_commit=revision)
                names = ["tinystrata-intel.exe", "licenses/TinyStrata/LICENSE", "licenses/TinyStrata/NOTICE",
                         "licenses/TinyStrata/third_party/ggml/LICENSE", "licenses/compiler/credist.txt",
                         "licenses/TinyStrata/third_party/licenses/gufo.txt"]
                if manifest["VisionEnabled"]:
                    names.extend(["tinystrata-vision.exe", "licenses/TinyStrata/third_party/licenses/llama-vision.txt"])
                    baseline = "3cf03257f219afbe7334045ff7c6a06ac68c627d"
                    manifest.update(encoder_compile_commit=revision, VisionEncoder=dict(
                        RelativePath="tinystrata-vision.exe", Backend="sycl", InputProtocol="enc-tabs",
                        WarmupBeforeReady=True, LlamaCommit=baseline, BaselineLlamaCommit=baseline,
                        EncoderCompileCommit=revision, EncoderSourceDirty=False, VisionSourcePatchHashes=["c" * 64]))
                if stage == QWEN4_PROFILE:
                    manifest["Qwen4Tools"] = True
                    names.extend("qwen4-tools/" + n for n in plan["qwen4_tools"] + plan["intel_qwen4_extra_tools"])
                    names.extend(["licenses/TinyStrata/strata-qwen4/LICENSE", "licenses/TinyStrata/strata-qwen4/ggml/LICENSE"])
                for name in names:
                    path = directory / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    data = (stage if name == "tinystrata-intel.exe" else name).encode()
                    path.write_bytes(data)
                    files.append(dict(RelativePath=name, Sha256=hashlib.sha256(data).hexdigest(), Bytes=len(data),
                                      Component="tinystrata", RedistributionEvidence="test fixture"))
                raw = json.dumps(manifest).encode()
                (directory / ".tinystrata-intel-runtime.json").write_bytes(raw)
                hashes[stage] = hashlib.sha256(raw).hexdigest()
            command = ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command",
                       "$ErrorActionPreference='Stop'; function git { $global:LASTEXITCODE=0; '" + revision + "' }; "
                       r".\cmake\stage-windows-intel-api.ps1 -NativeDirectory .\TinyStrata-work "
                       r"-StageDirectory .\TinyStrata-work\intel-stages"]
            build = dict(schema=1, revision=revision, aot_target="intel_gpu_ptl_h", manifests=hashes)
            for invalid in (dict(build, revision="b" * 40), dict(build, aot_target=""),
                            dict(build, manifests={**hashes, QWEN4_PROFILE: "0" * 64})):
                (stages / "build.json").write_text(json.dumps(invalid))
                result = subprocess.run(command, cwd=root, capture_output=True, timeout=30)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse((native / "intel-build.json").exists())
            (stages / "build.json").write_text(json.dumps(build))
            subprocess.run(command, cwd=root, check=True, timeout=30)
            output = root / "intel.zip"
            base = gpu_packager.base
            with (mock.patch.object(base, "source_version", return_value={"revision": revision}),
                  mock.patch.object(base, "prepare_python"),
                  mock.patch.object(gpu_packager, "QWEN4_TOOLS_PLAN", cmake / "windows-api-cuda.json")):
                base.write_package(output, lambda target: gpu_packager.stage(target, native, "sycl", None))
            extracted = root / "日本語 の展開先"
            with zipfile.ZipFile(output) as archive:
                archive.extractall(extracted)
            app = extracted / "TinyStrata"
            # The fixture omits its own embedded interpreter. When the test runner
            # uses an isolated ._pth, explicitly import from this extracted app.
            entry = ["portable_api.py"]
            if sys.flags.isolated:
                entry = ["-c", "import runpy, sys; sys.path.insert(0, '.'); "
                         "runpy.run_path('portable_api.py', run_name='__main__')"]
            subprocess.run([sys.executable, "-B", *entry, "--verify-package",
                            "--expected-backend", "sycl"], cwd=app, check=True, timeout=30)
            receipt = json.loads((app / "intel-build.json").read_text())
            self.assertEqual(set(receipt["profiles"]), set(MODEL_PROFILES.values()))
            receipt["profiles"][QWEN4_PROFILE]["native_compile_commit"] = "b" * 40
            (app / "intel-build.json").write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, "Wrong Intel source build"):
                portable_intel.verify_intel_package(extracted)

    def test_intel_qwen4_does_not_download_bundle_or_require_cpu_server(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            native = root / "native"
            for stage_name in ("b390-qwen36", "b390-gemma4", "b390-lfm25", "b390-qwen4"):
                folder = native / "intel-stages" / stage_name
                folder.mkdir(parents=True)
                (folder / "tinystrata-intel.exe").write_bytes(stage_name.encode())
            (native / "intel-stages" / "build.json").write_text("{}")
            (native / "intel-build.json").write_text(json.dumps({
                "backend": "sycl", "api_revision": "a" * 40, "revision": "a" * 40, "native_source": "source-build",
                "profiles": {QWEN4_PROFILE: {"stage": "intel-stages/b390-qwen4"}},
            }), encoding="utf-8")
            output = root / "intel.zip"
            base = gpu_packager.base
            with (mock.patch.object(base, "source_version", return_value={"revision": "a" * 40}),
                  mock.patch.object(base, "prepare_python"),
                  mock.patch.object(base.proofreader, "stage") as cpu,
                  mock.patch.object(base, "verify_proofreader") as verify,
                  mock.patch.object(gpu_packager.subprocess, "run")):
                base.write_package(output, lambda target: gpu_packager.stage(target, native, "sycl", None),
                                   gpu_packager.verify_archive)
                cpu.assert_not_called()
                verify.assert_not_called()
            with zipfile.ZipFile(output) as archive:
                self.assertFalse(any("/proofread-cpu/" in name for name in archive.namelist()))
                self.assertNotIn("TinyStrata-work/intel-stages/build.json", archive.namelist())
                self.assertEqual(len([n for n in archive.namelist() if n.endswith("/tinystrata-intel.exe")]), 4)

    def test_qwen4_requires_a_dedicated_receipt_entry(self):
        old = {profile: {} for profile in MODEL_PROFILES.values() if profile != QWEN4_PROFILE}
        self.assertNotIn("qwen4", portable_intel.available_families(Path(), {"profiles": old}))
        new = {**old, QWEN4_PROFILE: {}}
        self.assertIn("qwen4", portable_intel.available_families(Path(), {"profiles": new}))
        with self.assertRaisesRegex(ValueError, "expected model profiles"):
            portable_intel.available_families(Path(), {"profiles": {QWEN4_PROFILE: {}}})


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
        self.enterContext(mock.patch.dict(
            packager.CUDA_BUILD_PLAN,
            qwen4_draft_vocab_sha256=self.receipt["qwen4_tools"]["draft_vocab.bin"],
        ))
        self.embedded = self.root / "python.zip"
        with zipfile.ZipFile(self.embedded, "w") as archive:
            archive.writestr("python.exe", "fixture")
            archive.writestr("python312.zip", "fixture")
            archive.writestr("python312._pth", "old path")
        self.digest = hashlib.sha256(self.embedded.read_bytes()).hexdigest()
        self.cpu = cpu_fixture(self, packager.proofreader, self.root)

    def build(self, smoke=False, verified=True):
        with (mock.patch.object(packager, "PYTHON_EMBED_SHA256", self.digest),
              mock.patch.object(packager, "source_version", return_value=self.version),
              mock.patch.object(packager.subprocess, "run") as pip):
            packager.package(self.output, self.bin, self.cuda, self.crt, self.embedded,
                             smoke=smoke, require_verified_native=verified, proofread_archive=self.cpu)
        return pip

    def test_preview_and_stable_keep_numeric_product_versions(self):
        for suffix in ("-beta.1", ""):
            with self.subTest(suffix=suffix), mock.patch.dict(os.environ, TINYSTRATA_RELEASE_TAG="v1.0.0.1" + suffix):
                self.build()
                with zipfile.ZipFile(self.output) as archive:
                    api = archive.read("TinyStrata/serve/__init__.py").decode("utf-8")
                self.assertIn('PRODUCT_VERSION = "1.0.0.1"', api)
                self.assertIn(f"PRODUCT_PRERELEASE = {bool(suffix)}", api)
                app = self.root / "app.js"
                app.write_bytes((packager.ROOT / "ui/web/app.js").read_bytes())
                packager.stamp_product_version(app, r'const tinyStrataVersion = "v[0-9.]+"',
                                               'const tinyStrataVersion = "v')
                self.assertIn('const tinyStrataVersion = "v1.0.0.1"', app.read_text(encoding="utf-8"))

    def test_invalid_release_suffix_is_rejected_before_packaging(self):
        for suffix in ("-beta", "-beta.2", "-beta.1-beta.1", "-beta.1/other"):
            with mock.patch.dict(os.environ, TINYSTRATA_RELEASE_TAG="v1.0.0.1" + suffix):
                with self.assertRaisesRegex(ValueError, "four-part"):
                    self.build()
                self.assertFalse(self.output.exists())

    def test_packages_api_and_all_native_engines_in_portable_layout(self):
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
            assert_cpu_files(self, names)
            self.assertIn("TinyStrata/cuda-build.json", names)
            self.assertIn("TinyStrata/licenses/TinyStrata/ggml/LICENSE", names)
            self.assertIn("TinyStrata/licenses/NVIDIA/libcublas/LICENSE", names)
            self.assertIn("python/python.exe", names)
            self.assertIn("..\\TinyStrata", archive.read("python/python312._pth").decode().splitlines())
            self.assertEqual(json.loads(archive.read("TinyStrata/VERSION.json")), self.version)
            self.assertFalse(any(name.endswith((".gguf", ".pyc")) or "/.tinystrata/" in name
                                 or "/ui/" in name or name.endswith("unused.exe") for name in names))

    def test_wrong_cpu_archive_fails_before_publishing(self):
        self.cpu.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.build()
        self.assertFalse(self.output.exists())

    def test_cpu_server_is_verified_locally_and_extra_or_changed_libraries_rejected(self):
        proof = packager.proofreader
        location = self.root / "日本語 のテスト"
        with mock.patch("urllib.request.urlopen") as network:
            proof.stage(location, self.cpu)
            proof.stage(location)
            self.assertTrue(proof.runtime_ready(location))
            extra = location / "ggml-cuda.dll"
            extra.touch()
            self.assertFalse(proof.runtime_ready(location))
            extra.unlink()
            self.assertTrue(proof.runtime_ready(location))
            (location / "llama.dll").write_bytes(b"changed")
            self.assertFalse(proof.runtime_ready(location))
            network.assert_not_called()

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

    def test_rejects_unpinned_draft_vocabulary_even_with_a_matching_receipt(self):
        altered = b"another vocabulary"
        (self.bin / "qwen4-tools" / "draft_vocab.bin").write_bytes(altered)
        self.receipt["qwen4_tools"]["draft_vocab.bin"] = hashlib.sha256(altered).hexdigest()
        self.receipt_path.write_text(json.dumps(self.receipt), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "draft vocabulary does not match the pinned source"):
            self.build()
        self.assertFalse(self.output.exists())


class HipApiPackageTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.native = self.root / "native"
        self.output = self.root / "tinystrata-hip.zip"
        self.version = {"revision": "a" * 40}
        self.plan = dict(gpu_packager.HIP_PLAN)
        for relative in (
            *[f"bin/{name}" for name in self.plan["binaries"]],
            *[f"bin/qwen4-tools/{name}" for name in self.plan["qwen4_tools"]],
            *[f"redist/{name}" for name in packager.CRT_REQUIRED],
            *[f"share/licenses/{name}" for name in packager.NATIVE_NOTICES],
        ):
            file = self.native / relative
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(relative, encoding="utf-8")
        self.report = dict(
            revision=self.version["revision"],
            rocm=self.plan["rocm"],
            architectures=self.plan["architectures"].copy(),
            binaries={name: dict(architectures=self.plan["architectures"].copy(),
                                 sha256=gpu_packager.sha256(self.native / "bin" / name))
                      for name in self.plan["binaries"]},
            qwen4_tools={name: gpu_packager.sha256(self.native / "bin" / "qwen4-tools" / name)
                         for name in self.plan["qwen4_tools"]},
        )
        self.plan["qwen4_draft_vocab_sha256"] = self.report["qwen4_tools"]["draft_vocab.bin"]
        plan_file = self.root / "windows-api-hip.json"
        plan_file.write_text(json.dumps(self.plan), encoding="utf-8")
        self.enterContext(mock.patch.object(gpu_packager, "HIP_PLAN", self.plan))
        self.enterContext(mock.patch.object(gpu_packager, "HIP_PLAN_FILE", plan_file))
        self.cpu = cpu_fixture(self, gpu_packager.base.proofreader, self.root)

    def stage(self, root):
        (self.native / "hip-build.json").write_text(json.dumps(self.report), encoding="utf-8")

        def fake_python(target, archive, *, qwen4):
            self.assertTrue(qwen4)
            target.mkdir()
            (target / "python.exe").touch()

        with (mock.patch.object(gpu_packager.base, "source_version", return_value=self.version),
              mock.patch.object(gpu_packager.base, "prepare_python", side_effect=fake_python)):
            gpu_packager.stage(root, self.native, "hip", None, self.cpu)

    def test_packages_the_qwen4_receipt_packer_and_licenses(self):
        gpu_packager.base.write_package(self.output, self.stage)
        with zipfile.ZipFile(self.output) as archive:
            names = set(archive.namelist())
            self.assertIn("TinyStrata-work/build-hip/tinystrata-qwen4.exe", names)
            assert_cpu_files(self, names)
            for name in self.plan["qwen4_tools"]:
                self.assertIn(f"TinyStrata-work/build-hip/qwen4-tools/{name}", names)
            self.assertIn("TinyStrata/licenses/TinyStrata/strata-qwen4/LICENSE", names)
            self.assertIn("TinyStrata/licenses/TinyStrata/strata-qwen4/ggml/LICENSE", names)
            self.assertEqual(json.loads(archive.read("TinyStrata/hip-build.json")), self.report)
        with mock.patch.object(gpu_packager.subprocess, "run") as verify:
            gpu_packager.verify_archive(self.output)
        self.assertEqual([Path(call.args[0][2 if "-B" in call.args[0] else 0]).name
                          for call in verify.call_args_list],
                         ["proofread_runtime.py", "llama-server.exe", "portable_api.py",
                          "prepare_qwen4.py", "prepare_qwen4_mtp.py", "iq_pack.py"])

    def test_rejects_modified_qwen4_packer_and_keeps_the_previous_zip(self):
        self.output.write_bytes(b"previous good archive")
        (self.native / "bin" / "qwen4-tools" / "prepare_qwen4_mtp.py").write_bytes(b"modified packer")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch for Qwen4 tool prepare_qwen4_mtp.py"):
            gpu_packager.base.write_package(self.output, self.stage)
        self.assertEqual(self.output.read_bytes(), b"previous good archive")

    def test_requires_both_rdna4_code_objects_in_the_qwen4_receipt(self):
        self.report["binaries"]["tinystrata-qwen4.exe"]["architectures"] = ["gfx1200"]
        with self.assertRaisesRegex(ValueError, "both RDNA 4 targets for tinystrata-qwen4.exe"):
            gpu_packager.base.write_package(self.output, self.stage)
        self.assertFalse(self.output.exists())

    def test_rejects_unpinned_hip_draft_vocabulary_even_with_a_matching_receipt(self):
        changed = self.native / "bin" / "qwen4-tools" / "draft_vocab.bin"
        changed.write_bytes(b"another vocabulary")
        self.report["qwen4_tools"]["draft_vocab.bin"] = gpu_packager.sha256(changed)
        with self.assertRaisesRegex(ValueError, "draft vocabulary does not match the pinned source"):
            gpu_packager.base.write_package(self.output, self.stage)
        self.assertFalse(self.output.exists())

    def test_installer_checks_qwen4_tools_and_accepts_a_legacy_hip_package(self):
        target = self.root / "staged"
        target.mkdir()
        self.stage(target)
        app = target / "TinyStrata"
        engines = target / "TinyStrata-work" / "build-hip"
        with (mock.patch.object(portable_api, "APP", app),
              mock.patch.object(portable_api, "HIP_BUILD", engines),
              mock.patch.dict(sys.modules, portable_hip=portable_hip)):
            portable_api.verify_package("hip", "hip")
            packer = engines / "qwen4-tools" / "iq_pack.py"
            original_packer = packer.read_bytes()
            packer.write_bytes(b"modified packer")
            with self.assertRaisesRegex(ValueError, "Invalid SHA-256 for iq_pack.py"):
                portable_api.verify_package("hip", "hip")
            packer.write_bytes(original_packer)
            vocab = engines / "qwen4-tools" / "draft_vocab.bin"
            vocab.write_bytes(b"another vocabulary")
            self.report["qwen4_tools"]["draft_vocab.bin"] = gpu_packager.sha256(vocab)
            (app / "hip-build.json").write_text(json.dumps(self.report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "draft vocabulary does not match the pinned source"):
                portable_api.verify_package("hip", "hip")
            recipe = app / "hip-runtime-assets.json"
            plan = json.loads(recipe.read_text(encoding="utf-8"))
            plan["qwen4_tools"].remove("draft_vocab.bin")
            plan.pop("qwen4_draft_vocab_sha256")
            self.report["qwen4_tools"].pop("draft_vocab.bin")
            recipe.write_text(json.dumps(plan), encoding="utf-8")
            (app / "hip-build.json").write_text(json.dumps(self.report), encoding="utf-8")
            (engines / "qwen4-tools" / "draft_vocab.bin").unlink()
            portable_api.verify_package("hip", "hip")
            plan["binaries"].remove("tinystrata-qwen4.exe")
            plan.pop("qwen4_tools")
            recipe.write_text(json.dumps(plan), encoding="utf-8")
            self.report["binaries"].pop("tinystrata-qwen4.exe")
            self.report.pop("qwen4_tools")
            (app / "hip-build.json").write_text(json.dumps(self.report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unverified Qwen4 engine"):
                portable_api.verify_package("hip", "hip")
            (engines / "tinystrata-qwen4.exe").unlink()
            portable_api.verify_package("hip", "hip")

    def test_qwen4_launcher_selects_the_rdna4_card_and_its_own_executable(self):
        build = self.native / "bin"
        adapters = [{"luid": 2, "vendor_id": 0x1002, "device_id": 0x7590},
                    {"luid": 1, "vendor_id": 0x1002, "device_id": 0x164E}]
        devices = [{"index": 0, "luid": 1, "integrated": True, "mem_total": 32 << 30},
                   {"index": 1, "luid": 2, "integrated": False, "mem_total": 16 << 30}]
        with (mock.patch.object(portable_api, "HIP_BUILD", build),
              mock.patch.dict(sys.modules, portable_hip=portable_hip),
              mock.patch("serve.hip_runtime.runtime_environment", return_value={}),
              mock.patch("serve.windows_gpu_memory.dxgi_adapters", return_value=adapters),
              mock.patch("serve.windows_amd_telemetry.hip_cards", return_value=devices)):
            args = portable_api.hip_launch_args("qwen4", None)
            self.assertEqual(args[args.index("--exe") + 1], str(build / "tinystrata-qwen4.exe"))
            self.assertEqual(args[args.index("--gpu") + 1], "1")
            with self.assertRaisesRegex(ValueError, "No supported Radeon RDNA 4 GPU"):
                portable_api.hip_launch_args("qwen4", 0)


if __name__ == "__main__":
    unittest.main()
