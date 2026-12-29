import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


release = load("windows-release")
base = load("package-windows-api")
ui = load("package-windows-ui")
REV = "abc1234" + "0" * 33
TAG = "v1.0.0.1"
BETA = "v1.0.0.1-beta.1"


def fixture(archive, backend, revision, *, stale=False, beta=False):
    with zipfile.ZipFile(archive, "w") as z:
        if backend == "ui":
            for path in ui.REQUIRED_ARCHIVE - {"TinyStrata/ui/VERSION.json"}:
                z.writestr(path, b"test")
            z.writestr("TinyStrata/ui/web/app.js", f'const tinyStrataVersion = "{TAG}"')
            z.writestr("TinyStrata/ui/VERSION.json", json.dumps(dict(
                schema=1, python="3.12.10", revision=revision, packages={"ddgs": "9.16.1"})))
            return
        z.writestr("TinyStrata/serve/__init__.py", f'PRODUCT_VERSION = "{TAG[1:]}"\nPRODUCT_PRERELEASE = {beta}\n')
        z.writestr("TinyStrata/VERSION.json", json.dumps(dict(revision=revision)))
        if backend in ("hip", "cuda"):
            for file in ("serve/proofread_runtime.py", "proofread-cpu/llama-server.exe",
                         "proofread-cpu/NOTICE.txt", "proofread-cpu/LICENSE-LLVM-OpenMP"):
                z.writestr("TinyStrata/" + file, b"fixture")
        z.writestr("TinyStrata/package-runtime.json", json.dumps(dict(schema=1, backend=backend)))
        engine = "intel" if backend == "sycl" else backend
        z.writestr(f"TinyStrata/{engine}-build.json", json.dumps(dict(
            api_revision=revision, revision=revision, architectures=[86, 89, 120],
            native_source="pinned-intel-runtime-catalog" if stale else "source-build")))


def pair(path):
    path.with_name(path.name + ".sha256").write_text(f"{release.digest(path)}  {path.name}\n", encoding="ascii")


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.names = release.expected_names(REV)
        for name in self.names[:2]:
            (self.root / name).write_bytes(b"test")
        for name, kind in zip(self.names[2:], ("ui", *release.BACKENDS)):
            fixture(self.root / name, kind, REV)
        for name in self.names:
            pair(self.root / name)
        self.env = dict(GITHUB_EVENT_NAME="workflow_dispatch", GITHUB_REF="refs/heads/main",
                        GITHUB_REPOSITORY=release.REPO, GITHUB_SHA=REV, PUBLISH_WINDOWS_RELEASE="true")

    def test_valid_four_part_tags_and_versioned_downloads(self):
        for bad in ("", "beta", "v1", "v1.0.0", "v1.0.0.0\n", "v1.0.0.01", "v1.2.3.65536", "v1.2.3.4/extra",
                    TAG + "-beta", BETA + "-beta.1", BETA + "/extra"):
            with self.subTest(tag=bad), self.assertRaises(ValueError):
                release.version_tag(bad)
        text = release.release_notes(TAG)
        self.assertIn("/download/v1.0.0.1/TinyStrataUISetup.exe", text)
        self.assertLess(text.index(release.EXES[0]), text.index(release.EXES[1]))
        self.assertNotIn("/main/", text)

    def test_version_stamped_only_in_packaged_sources(self):
        with patch.dict(os.environ, TINYSTRATA_RELEASE_TAG=TAG):
            target = self.root / "app.js"
            target.write_bytes((ROOT / "ui/web/app.js").read_bytes())
            base.stamp_product_version(target, r'const tinyStrataVersion = "v[0-9.]+"', 'const tinyStrataVersion = "v')
            self.assertIn(f'"{TAG}"', target.read_text(encoding="utf-8"))
            staged, _ = base.stage_api_source(self.root)
            self.assertIn(f'"{TAG[1:]}"', (staged / "serve/__init__.py").read_text(encoding="utf-8"))

    def test_release_allowlist_and_checksum(self):
        self.assertEqual(len(release.inventory(self.root, REV)), 12)
        old = self.root / "old-sycl.zip"
        old.touch()
        with self.assertRaises(ValueError):
            release.inventory(self.root, REV)
        old.unlink()
        (self.root / self.names[0]).write_bytes(b"wrong")
        with self.assertRaises(ValueError):
            release.inventory(self.root, REV)

    def test_beta_assembly_pins_only_cuda_and_sycl(self):
        staging = self.root / "stage"
        for kind in ("cuda", "sycl"):
            directory = staging / kind
            directory.mkdir(parents=True)
            archive = directory / f"TinyStrata-api-windows-x64-{kind}-{REV[:12]}.zip"
            fixture(archive, kind, REV, beta=True)
            pair(archive)
        calls = []

        def build(args, **kwargs):
            if args[0] == "powershell.exe":
                calls.append(args)
                (staging / "candidate" / release.EXES[int("-UiPackage" not in args)]).write_bytes(b"setup")
            else:
                self.assertEqual(kwargs["env"]["TINYSTRATA_RELEASE_TAG"], BETA)
                fixture(Path(args[-1]), "ui", REV)

        with patch.object(release.subprocess, "run", side_effect=build):
            release.assemble(staging, Path("ISCC.exe"), REV, BETA)
        self.assertEqual(len(calls), 2)
        for cmd in calls:
            self.assertIn("-Beta", cmd)
            self.assertEqual(cmd[cmd.index("-SetupVersion")+1], "1.0.0.1")
            self.assertNotIn("-HipPackage", cmd)
            for flag, kind in (("-CudaUrl", "cuda"), ("-IntelUrl", "sycl")):
                self.assertIn(f"/{BETA}/TinyStrata-api-windows-x64-{kind}-", cmd[cmd.index(flag)+1])
        self.assertIn(f"/{BETA}/TinyStrata-ui-", calls[1][calls[1].index("-UiUrl")+1])
        self.assertEqual(len(release.inventory(staging / "candidate", REV, BETA)), 10)
        with self.assertRaises(ValueError):
            release.inventory(staging / "candidate", REV, TAG)
        with self.assertRaises(ValueError):
            release.inventory(self.root, REV, BETA)
        with self.assertRaisesRegex(ValueError, "API version"):
            release.check_archive(self.root / self.names[3], "cuda", REV, BETA)

    def test_beta_publish_never_promotes_to_latest(self):
        beta = self.root / "prerelease"
        beta.mkdir()
        for name in release.EXES:
            (beta / name).write_bytes(b"fixture")
            pair(beta / name)
        for kind, name in zip(("ui", "cuda", "sycl"), release.expected_names(REV, BETA)[2:]):
            fixture(beta / name, kind, REV, beta=True)
            pair(beta / name)
        assets = [{"name": n, "digest": "sha256:" + x} for n, x in release.inventory(beta, REV, BETA).items()]
        for ok in (False, True):
            draft = dict(isDraft=True, isPrerelease=ok, targetCommitish=REV, assets=assets)
            with patch.dict(os.environ, self.env), patch.object(release, "gh", side_effect=[
                    "[]", "", "", json.dumps(draft), ""]) as cli, patch.object(release, "verify_downloads") as verify:
                if ok:
                    release.publish(beta, REV, BETA)
                    self.assertIn("--prerelease", cli.call_args_list[2].args)
                    self.assertIn("--prerelease", cli.call_args.args)
                    self.assertIn("--latest=false", cli.call_args.args)
                    self.assertNotIn("--latest", cli.call_args.args)
                    verify.assert_called_once()
                else:
                    with self.assertRaisesRegex(ValueError, "draft"):
                        release.publish(beta, REV, BETA)
                    self.assertNotIn("--draft=false", str(cli.call_args_list))
                    verify.assert_not_called()
        notes = release.release_notes(BETA)
        self.assertIn(f"/download/{BETA}/TinyStrataUISetup.exe", notes)
        self.assertIn("Intel", notes)
        self.assertIn("Radeon", notes)

    def test_reject_stale_or_repacked_intel_and_missing_webview(self):
        archive = self.root / self.names[-1]
        for rev in (REV, "0" * 40):
            fixture(archive, "sycl", rev, stale=(rev == REV))
            with self.assertRaises(ValueError):
                release.check_archive(archive, "sycl", REV, TAG)
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("TinyStrata/ui/VERSION.json", json.dumps(dict(revision=REV)))
        with self.assertRaisesRegex(ValueError, "WebView2"):
            release.check_archive(archive, "ui", REV, TAG)

    def test_release_requires_manual_main_confirmation(self):
        for invalid in (dict(GITHUB_EVENT_NAME="push"), dict(GITHUB_REF="refs/heads/feature"),
                        dict(PUBLISH_WINDOWS_RELEASE="false"), dict(GITHUB_REPOSITORY="someone/fork")):
            with patch.dict(os.environ, {**self.env, **invalid}), patch.object(release, "gh") as gh:
                with self.assertRaises(ValueError):
                    release.publish(self.root, REV, TAG)
                gh.assert_not_called()

    def test_existing_version_is_immutable(self):
        with patch.object(release, "gh", return_value=json.dumps([{"ref": f"refs/tags/{TAG}"}])):
            with self.assertRaisesRegex(ValueError, "already exists"):
                release.require_unused(TAG)

    def test_verified_draft_only(self):
        assets = [{"name": n, "digest": "sha256:" + x} for n, x in release.inventory(self.root, REV).items()]
        for ok in (True, False):
            draft = dict(isDraft=True, isPrerelease=False, targetCommitish=REV, assets=assets if ok else assets[:-1])
            with patch.dict(os.environ, self.env), patch.object(release, "gh", side_effect=[
                    "[]", "", "", json.dumps(draft), ""]) as cli, patch.object(release, "verify_downloads") as verify:
                if ok:
                    release.publish(self.root, REV, TAG)
                    self.assertIn("--draft=false", cli.call_args.args)
                    verify.assert_called_once()
                else:
                    with self.assertRaisesRegex(ValueError, "draft"):
                        release.publish(self.root, REV, TAG)
                    self.assertNotIn("--draft=false", str(cli.call_args_list))
                    verify.assert_not_called()


if __name__ == "__main__":
    unittest.main()
