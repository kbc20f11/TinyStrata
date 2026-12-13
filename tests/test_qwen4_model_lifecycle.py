"""Managed Qwen4 shard, preparation and Model Library regression tests."""
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from serve import model_download as download, model_library as library, model_setup as setup, proofread_model
from serve import qwen4_runtime as qwen4, server, tinyconfig
from serve.model_switch import ModelSwitcher
from tests.test_model_download_ranges import RangeSource


class ProofreaderPlatformTests(unittest.TestCase):
    def test_companion_is_windows_x64_cuda_and_hip_only(self):
        for system, machine, backends in (("win32", "AMD64", {"cuda", "hip"}),
                                         ("win32", "arm64", set()), ("linux", "x86_64", set())):
            with self.subTest(system=system, machine=machine), patch.object(proofread_model.sys, "platform", system), \
                    patch.object(proofread_model.platform, "machine", return_value=machine):
                enabled = {name for name in ("cuda", "hip", "sycl", None) if proofread_model.supported(name)}
                self.assertEqual(enabled, backends)


def tokenizer_gguf():
    def string(text):
        data = text.encode()
        return struct.pack("<Q", len(data)) + data

    fields = {
        "general.architecture": "qwen4exp",
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "qwen4",
        "tokenizer.ggml.tokens": ["x", "y", "xy"],
        "tokenizer.ggml.merges": ["x y"],
        "tokenizer.chat_template": "{{ messages[0].content }}",
    }
    payload = bytearray(struct.pack("<IIQQ", 0x46554747, 3, 0, len(fields)))
    for key, value in fields.items():
        payload.extend(string(key))
        if isinstance(value, str):
            payload.extend(struct.pack("<I", 8) + string(value))
        else:
            payload.extend(struct.pack("<IIQ", 9, 8, len(value)))
            for element in value:
                payload.extend(string(element))
    return bytes(payload) + bytes((-len(payload)) % 32)


class Qwen4LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "モデル"
        self.directory = self.root / "model-files"
        self.directory.mkdir(parents=True)
        self.config_path = self.root / "qwen4.json"
        self.model_id = "qwen4-35b-a3b"
        self.shard1 = self.source(tokenizer_gguf())
        self.shard2 = self.source(b"Engram rows " * 2048)
        self.companion = self.source(b"CPU proofreader " * 2048)
        self.cpu = self.manifest(proofread_model.MODEL, self.companion)
        self.enterContext(patch.object(proofread_model, "MODEL", self.cpu))
        self.enterContext(patch.object(proofread_model, "supported", side_effect=lambda b: b in ("cuda", "hip")))
        self.cpu_path = proofread_model.model_path(self.config_path)

        self.first = self.manifest(download.FIXED_QWEN4_MODEL, self.shard1)
        self.engram = self.manifest(download.FIXED_QWEN4_ENGRAM, self.shard2)
        self.enterContext(patch.object(download, "FIXED_QWEN4_MODEL", self.first))
        self.enterContext(patch.object(download, "FIXED_QWEN4_ENGRAM", self.engram))
        self.enterContext(patch.object(library, "FIXED_QWEN4_ENGRAM", self.engram))
        self.enterContext(patch.dict(tinyconfig.MODEL_NAMES, {"qwen4exp": self.model_id}))
        self.model_path = self.directory / self.first.filename
        self.engram_path = self.directory / self.engram.filename
        self.pack = setup.qwen4_pack_path(self.config_path)
        self.draft = setup.qwen4_mtp_pack_path(self.config_path)
        self.profile = SimpleNamespace(
            id=self.model_id, arch="qwen4exp", path=self.config_path,
            config=setup.configure_download({"arch": "qwen4exp", "model_name": self.model_id,
                                             "backend": "cuda", "args": [], "vision_mode": "no"}, self.config_path))

        self.exe = self.root / "runtime" / "tinystrata-qwen4.exe"
        tools = self.exe.parent / "qwen4-tools"
        tools.mkdir(parents=True)
        self.exe.touch()
        self.tool = tools / "prepare_qwen4.py"
        self.mtp_tool = tools / "prepare_qwen4_mtp.py"
        self.shortlist = tools / qwen4.MTP_SHORTLIST
        self.shortlist.write_bytes(b"pinned shortlist fixture")
        self.enterContext(patch.object(setup, "_QWEN4_MTP_SHORTLIST_SIZE", self.shortlist.stat().st_size))
        self.enterContext(patch.object(setup, "_QWEN4_MTP_SHORTLIST_SHA256",
                                       hashlib.sha256(self.shortlist.read_bytes()).hexdigest()))
        self.write_builder()
        self.write_mtp_builder()
        self.enterContext(patch.object(setup, "resolve_executable", return_value=self.exe))

        switcher = ModelSwitcher.__new__(ModelSwitcher)
        switcher._downloads = {}
        switcher.profiles = SimpleNamespace(get=lambda _: self.profile)
        switcher._validate_intel_runtime = lambda _: None
        switcher.prepare_download = self.publish
        self.switcher = switcher
        self.manager = switcher._downloader(self.model_id)
        self.addCleanup(self.manager.close)

    def source(self, payload):
        server = RangeSource(payload)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 3)
        self.addCleanup(server.shutdown)
        self.addCleanup(server.release.set)
        return server

    @staticmethod
    def manifest(asset, server):
        return replace(asset, size=len(server.payload), sha256=hashlib.sha256(server.payload).hexdigest(),
                       url=f"http://127.0.0.1:{server.server_port}/{asset.filename}")

    def write_builder(self):
        files = [name for name in setup.QWEN4_PACK_FILES if not name.startswith("tokenizer/")]
        self.tool.write_text(
            "import pathlib, sys\n"
            "out = pathlib.Path(sys.argv[sys.argv.index('--out') + 1])\n"
            "assert (out / 'tokenizer/tokenizer.json').is_file()\n"
            f"for name in {files!r}:\n"
            "    (out / name).write_bytes(b'fixture pack')\n",
            encoding="utf-8",
        )

    def write_mtp_builder(self):
        self.mtp_tool.write_text(
            "import pathlib, sys\n"
            "out = pathlib.Path(sys.argv[sys.argv.index('--out') + 1])\n"
            "out.mkdir()\n"
            f"for name in {qwen4.MTP_PACK_FILES!r}:\n"
            "    (out / name).write_bytes(b'fixture draft pack')\n",
            encoding="utf-8",
        )

    def publish(self, model, path, *, engram, projector=None):
        self.assertEqual(model, self.model_id)
        self.profile.config = setup.prepare_installed_model(self.profile.config, self.config_path, path,
                                                          engram=engram, engram_verified=True,
                                                          projector=projector, projector_verified=projector is not None)

    def inventory(self):
        return library.inventory(self.profile, ())

    def ready(self):
        return setup.installed_model_path(self.profile.config, self.config_path) is not None

    def run_transfer(self, expected="ready", *, start=True):
        if start:
            self.manager.configure_managed_repair(self.directory, incomplete=not self.inventory().management["complete"])
            self.manager.start()
        deadline = time.monotonic() + 8
        while self.manager.running and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertFalse(self.manager.running, self.manager.status())
        result = self.manager.status()
        self.assertEqual(result["state"], expected, result)
        return result

    def test_interrupt_while_fetching_engram_and_resume_through_library_cleanup(self):
        prefix = 4096
        partial = self.engram_path.with_suffix(".gguf.part")
        partial.write_bytes(self.shard2.payload[:prefix])
        self.shard2.hold_start = prefix
        self.manager.start()
        deadline = time.monotonic() + 5
        while not self.shard2.requests and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertEqual(self.shard2.requests, [f"bytes={prefix}-"])
        self.assertTrue(self.model_path.is_file())
        self.assertFalse(self.ready())
        self.assertFalse(self.inventory().management["complete"])
        self.assertEqual(self.inventory().management["download_bytes"], self.first.size + self.engram.size + self.cpu.size)
        self.manager.cancel()
        self.shard2.release.set()
        self.run_transfer("cancelled", start=False)
        self.assertFalse(self.config_path.exists())

        resume_at = partial.stat().st_size
        self.assertGreaterEqual(resume_at, prefix)
        result = self.run_transfer()
        self.assertTrue(self.ready())
        self.assertEqual([asset["model"]["filename"] for asset in result["assets"]],
                         [self.first.filename, self.engram.filename, self.cpu.filename])
        self.assertEqual(self.companion.requests, [None])
        self.assertTrue(proofread_model.model_ready(self.config_path))
        self.assertEqual(self.shard1.requests, [None])
        self.assertEqual(self.shard2.requests,
                         [f"bytes={prefix}-"] + ([f"bytes={resume_at}-"] if resume_at < self.engram.size else []))
        self.assertEqual(json.loads((self.pack / "tokenizer/tokenizer.json").read_text())["pre"], "qwen4")
        self.assertEqual(qwen4.mtp_pack(self.profile.config), self.draft)
        self.assertEqual((self.draft / qwen4.MTP_SHORTLIST).read_bytes(), self.shortlist.read_bytes())
        self.assertTrue(self.inventory().management["complete"])
        unrelated = self.pack / "keep.txt"
        unrelated.write_bytes(b"do not delete")
        plan = self.inventory()
        self.assertEqual(library.delete_files(plan), plan.management["deletable_bytes"])
        self.assertFalse(self.ready())
        self.assertTrue(unrelated.is_file())
        self.assertFalse(self.model_path.exists())
        self.assertFalse(self.engram_path.exists())
        self.assertFalse(self.cpu_path.exists())
        self.assertFalse((self.pack / setup.QWEN4_PACK_MANIFEST).exists())
        self.assertFalse((self.draft / setup.QWEN4_MTP_MANIFEST).exists())
        self.assertFalse((self.draft / qwen4.MTP_SHORTLIST).exists())

    def test_corrupt_engram_and_interrupted_pack_require_repair(self):
        self.run_transfer()
        original = self.engram_path.stat()
        self.engram_path.write_bytes(b"X" * self.engram.size)
        os.utime(self.engram_path, ns=(original.st_atime_ns, original.st_mtime_ns + 1_000_000))
        self.assertFalse(self.ready())
        self.assertFalse(self.inventory().management["complete"])
        self.tool.write_text("raise RuntimeError('interrupted preparation')\n", encoding="utf-8")
        result = self.run_transfer("error")
        self.assertIn("interrupted preparation", result["error"])
        self.assertEqual(self.engram_path.read_bytes(), self.shard2.payload)
        self.assertFalse(self.ready())
        self.assertEqual(list(self.pack.parent.glob("qwen4-prepare-*")), [])

        self.write_builder()
        self.run_transfer()
        self.assertTrue(self.ready())
        self.assertEqual(self.shard1.requests, [None])
        self.assertEqual(self.shard2.requests, [None, None])

    def test_active_qwen4_adds_only_cpu_weights_and_retries_without_a_model_reload(self):
        self.run_transfer()
        self.cpu_path.unlink()
        self.profile.config["backend"] = "hip"
        before = self.inventory().management
        self.assertTrue(before["complete"])
        self.assertTrue(before["can_download"])
        self.assertFalse(before["proofread_installed"])
        self.assertEqual(before["proofread_bytes"], self.cpu.size)
        tok = server.ByteTokenizer()
        engine = server.MockEngine(tok, "already loaded")
        template = server.ChatTemplate(Path(setup.ROOT) / "serve/chat_template.jinja")
        svc = server.Service(engine, tok, template, model_name=self.model_id, generation_defaults=self.profile.config)
        startup = server.configure_model_downloads(svc, self.profile.config, self.config_path)
        self.assertIsInstance(startup, proofread_model.ProofreadDownloader)
        profiles = SimpleNamespace(current_id=self.model_id, get=lambda _: self.profile, resolve=lambda name: name)
        with patch("serve.model_switch.ModelProfiles", return_value=profiles):
            control = ModelSwitcher(svc, self.profile.config, self.config_path, server)
        self.addCleanup(control.close)
        self.manager = startup
        # A checksum failure must leave Qwen usable and expose retry rather
        # than activate or re-prepare the language model.
        original = self.companion.payload
        self.companion.payload = b"?" * len(original)
        with patch.object(setup, "prepare_qwen4_artifacts", side_effect=AssertionError("repack")), \
                patch.object(svc, "unload", side_effect=AssertionError("reload")):
            preflight = control.download(self.model_id)
            self.assertTrue(preflight["proofread_only"])
            self.assertEqual(preflight["total_bytes"], self.cpu.size)
            control.download(self.model_id, start=True)
            self.assertIn("SHA-256", self.run_transfer("error", start=False)["error"])
            self.assertTrue(self.ready())
            self.assertTrue(self.inventory().management["can_download"])
            self.companion.payload = original
            control.download(self.model_id, start=True)
            self.run_transfer(start=False)
            self.assertEqual(control.download(self.model_id)["state"], "ready")
        after = self.inventory().management
        self.assertEqual(after["disk_bytes"], before["disk_bytes"] + self.cpu.size)
        self.assertTrue(after["proofread_installed"])
        self.assertFalse(after["can_download"])
        self.assertIs(svc.engine, engine)
        self.assertEqual(self.shard1.requests, [None])
        self.assertEqual(self.shard2.requests, [None])

    def test_existing_installation_reuses_addon_and_detects_same_size_damage(self):
        self.cpu_path.write_bytes(self.companion.payload)
        self.run_transfer()
        self.assertEqual(self.companion.requests, [])
        self.assertTrue(proofread_model.model_ready(self.config_path))
        with patch.object(Path, "open", side_effect=AssertionError("duplicate hash")):
            self.assertTrue(proofread_model.model_ready(self.config_path))
        original = self.cpu_path.stat()
        self.cpu_path.write_bytes(b"?" * self.cpu.size)
        os.utime(self.cpu_path, ns=(original.st_atime_ns, original.st_mtime_ns + 1_000_000))
        self.assertFalse(proofread_model.model_ready(self.config_path))
        management = self.inventory().management
        self.assertTrue(management["complete"])
        self.assertTrue(management["can_download"])
        self.assertFalse(management["proofread_installed"])
        self.manager = self.switcher._downloader(self.model_id, management=management)
        self.addCleanup(self.manager.close)
        self.assertIsInstance(self.manager, proofread_model.ProofreadDownloader)
        self.run_transfer()
        self.assertTrue(proofread_model.model_ready(self.config_path))
        self.assertEqual(self.companion.requests, [None])

    def test_proofread_partial_cannot_write_through_a_hardlink(self):
        self.run_transfer()
        self.cpu_path.unlink()
        outside = self.root / "unrelated.txt"
        outside.write_bytes(b"do not overwrite")
        partial = self.cpu_path.with_suffix(".gguf.part")
        partial.hardlink_to(outside)
        self.manager = self.switcher._downloader(self.model_id, management=self.inventory().management)
        self.addCleanup(self.manager.close)
        result = self.run_transfer("error")
        self.assertIn("hardlinked", result["error"])
        self.assertEqual(outside.read_bytes(), b"do not overwrite")
        library.delete_files(self.inventory())
        self.assertFalse(partial.exists())
        self.assertTrue(outside.exists())

    def test_pack_schema_update_reuses_both_verified_shards(self):
        self.run_transfer()
        with patch.object(setup, "_QWEN4_PACK_FORMAT", 2):
            self.assertFalse(self.ready())
            self.run_transfer()
            self.assertTrue(self.ready())
            marker = json.loads((self.pack / setup.QWEN4_PACK_MANIFEST).read_text())
            self.assertEqual(marker["format"], 2)
        self.assertEqual(self.shard1.requests, [None])
        self.assertEqual(self.shard2.requests, [None])

    def test_intel_prepares_and_reuses_its_split_trunk_without_consuming_discrete_pack(self):
        self.run_transfer()
        original = self.profile.config
        # Store the tokenized trunk separately and keep the original for PLE,
        # the image projector's identity, and the embedded draft.
        config = {**original, "backend": "sycl"}
        splitter = self.tool.with_name(qwen4.SYCL_SPLITTER)
        splitter.write_text(
            "import pathlib, sys\n"
            "source = pathlib.Path(sys.argv[sys.argv.index('--gguf') + 1])\n"
            f"assert source.name == {self.model_path.name!r}\n"
            "pathlib.Path(sys.argv[sys.argv.index('--out') + 1]).write_bytes(b'normalised rows')\n",
            encoding='utf-8')
        builder = self.tool.read_text(encoding='utf-8')
        self.tool.write_text(builder +
                             "assert pathlib.Path(sys.argv[sys.argv.index('--gguf') + 1]).read_bytes() == b'normalised rows'\n",
                             encoding='utf-8')
        with patch('serve.model_setup.shutil.disk_usage', return_value=SimpleNamespace(free=0)):
            with self.assertRaisesRegex(OSError, 'Intel Qwen4 preparation needs'):
                setup.prepare_qwen4_artifacts(config, self.config_path, self.model_path, self.engram_path)
        self.assertEqual(list(self.pack.parent.glob('qwen4-prepare-*')), [])
        trunk, draft = setup.prepare_qwen4_artifacts(config, self.config_path, self.model_path, self.engram_path)
        self.assertNotEqual(trunk, self.pack)
        self.assertNotEqual(draft, self.draft)
        self.assertEqual((trunk / setup.QWEN4_SYCL_TRUNK).read_bytes(), b'normalised rows')
        self.assertTrue(setup.qwen4_artifacts_ready(original, self.config_path))
        config.update(qwen4_pack=str(trunk), qwen4_mtp_pack=str(draft), tokenizer=str(trunk / 'tokenizer'))
        self.assertTrue(setup.qwen4_artifacts_ready(config, self.config_path))
        splitter.unlink()
        self.assertEqual(setup.prepare_qwen4_artifacts(config, self.config_path, self.model_path), (trunk, draft))
        profile = SimpleNamespace(**{**vars(self.profile), 'config': config})
        plan = library.inventory(profile, (profile,))
        self.assertIn(trunk / setup.QWEN4_SYCL_TRUNK, [entry.path for entry in plan.files])
        self.assertNotIn(self.pack / 'dense.bin', [entry.path for entry in plan.files])
        self.assertNotIn("proofread_installed", plan.management)
        self.assertNotIn(self.cpu_path, [entry.path for entry in plan.files])
        self.assertEqual(plan.management["download_bytes"], self.first.size + self.engram.size)
        (trunk / setup.QWEN4_SYCL_TRUNK).unlink()
        self.assertFalse(setup.qwen4_artifacts_ready(config, self.config_path))

    def test_failed_mtp_preparation_reuses_trunk_and_retries_without_refetching(self):
        self.mtp_tool.write_text("raise RuntimeError('interrupted draft preparation')\n", encoding="utf-8")
        result = self.run_transfer("error")
        self.assertIn("interrupted draft preparation", result["error"])
        trunk = (self.pack / setup.QWEN4_PACK_MANIFEST).read_bytes()
        self.assertFalse(self.ready())
        self.assertFalse(self.config_path.exists())
        self.assertEqual(list(self.pack.glob("qwen4-mtp-*")), [])
        self.write_mtp_builder()
        self.run_transfer()
        self.assertEqual((self.pack / setup.QWEN4_PACK_MANIFEST).read_bytes(), trunk)
        self.assertTrue(self.ready())
        self.assertEqual(self.shard1.requests, [None])
        self.assertEqual(self.shard2.requests, [None])

    def test_mtp_legacy_upgrade_and_explicit_opt_out(self):
        self.profile.config["args"] += ["--mtp", "0"]
        self.run_transfer()
        self.assertTrue(self.ready())
        self.assertIsNone(qwen4.mtp_pack(self.profile.config))
        self.assertFalse(self.draft.exists())
        args = self.profile.config["args"]
        index = args.index("--mtp")
        del args[index:index + 2]
        self.assertTrue(setup.qwen4_trunk_ready(self.profile.config, self.config_path))
        self.assertFalse(self.ready())
        self.assertFalse(self.inventory().management["complete"])
        self.profile.config = setup.prepare_installed_model(self.profile.config, self.config_path, self.model_path)
        self.assertTrue(self.ready())
        self.assertEqual(qwen4.mtp_pack(self.profile.config), self.draft)
        self.assertEqual(self.profile.config["vision_mode"], "no")
        self.assertEqual(self.shard1.requests, [None])
        self.assertEqual(self.shard2.requests, [None])

    def test_custom_drafter_stays_outside_managed_cleanup(self):
        custom = self.root / "custom-draft"
        custom.mkdir()
        for name in qwen4.MTP_PACK_FILES:
            (custom / name).write_bytes(b"custom")
        self.profile.config["args"] += ["--mtp", "1", "--draft-model", str(custom)]
        self.run_transfer()
        self.assertTrue(self.ready())
        self.assertFalse(self.draft.exists())
        self.assertEqual(qwen4.mtp_pack(self.profile.config), custom)
        library.delete_files(self.inventory())
        self.assertTrue((custom / "dense.bin").is_file())

    def test_projector_is_optional_and_repairs_without_refetching_model_shards(self):
        projector_source = self.source(b"F16 projector rows " * 4096)
        projector = self.manifest(download.FIXED_QWEN4_PROJECTOR, projector_source)
        self.enterContext(patch.object(download, "FIXED_QWEN4_PROJECTOR", projector))
        self.enterContext(patch.object(library, "FIXED_QWEN4_PROJECTOR", projector))
        self.enterContext(patch.object(setup, "resolve_vision_executable", return_value=self.exe))
        path = self.directory / projector.filename

        self.run_transfer()
        self.assertTrue(self.ready())
        self.assertTrue(self.inventory().management["complete"])
        self.assertEqual(projector_source.requests, [])

        self.profile.config["vision_mode"] = "gpu"
        self.manager = self.switcher._downloader(self.model_id)
        self.addCleanup(self.manager.close)
        self.assertFalse(self.ready())
        self.assertFalse(setup.qwen4_can_prepare_from_disk(self.profile.config, self.config_path))
        self.assertFalse(self.inventory().management["complete"])
        self.assertEqual(self.inventory().management["download_bytes"],
                         self.first.size + self.engram.size + projector.size + self.cpu.size)
        with patch.object(tinyconfig, "check_vision_options", return_value="gpu"):
            self.profile.config = setup.prepare_installed_model(self.profile.config, self.config_path, self.model_path)
            self.assertFalse(self.ready())
            self.assertTrue(self.profile.config["vision_download_required"])
            self.assertTrue(self.profile.config["model_bootstrap"])
            self.assertNotIn("vision", self.profile.config)
            self.run_transfer()
            self.assertTrue(setup.qwen4_projector_ready(self.profile.config, self.config_path))
            self.assertTrue(self.inventory().management["complete"])
            with patch.dict(self.profile.config["vision"], {"exe": str(self.exe.with_name("missing.exe"))}):
                self.assertFalse(self.ready())
                self.assertFalse(setup.qwen4_projector_ready(self.profile.config, self.config_path))
            original = path.stat()
            path.write_bytes(b"X" * projector.size)
            os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns + 1_000_000))
            self.assertFalse(self.ready())
            self.assertFalse(setup.qwen4_projector_ready(self.profile.config, self.config_path))
            self.assertFalse(self.inventory().management["complete"])
            self.run_transfer()
        self.assertTrue(setup.qwen4_projector_ready(self.profile.config, self.config_path))
        self.assertEqual(projector_source.requests, [None, None])
        self.assertEqual(self.shard1.requests, [None])
        self.assertEqual(self.shard2.requests, [None])

        self.profile.config["vision_mode"] = "no"
        self.profile.config = setup.prepare_installed_model(self.profile.config, self.config_path, self.model_path)
        self.assertNotIn("qwen4_vision_stamp", self.profile.config)
        self.profile.config["vision_mode"] = "gpu"
        self.assertFalse(self.ready())
        self.assertTrue(setup.qwen4_can_prepare_from_disk(self.profile.config, self.config_path))
        self.profile.config = setup.prepare_installed_model(self.profile.config, self.config_path, self.model_path)
        self.assertTrue(self.ready())
        self.assertEqual(projector_source.requests, [None, None])

        self.profile.config["vision_mode"] = "no"
        plan = self.inventory()
        self.assertTrue(plan.management["complete"])
        self.assertEqual(library.delete_files(plan), plan.management["deletable_bytes"])
        self.assertFalse(path.exists())

    def test_managed_repair_restores_ejected_projector_without_enabling_images(self):
        source = self.source(b"F16 projector rows")
        projector = self.manifest(download.FIXED_QWEN4_PROJECTOR, source)
        self.enterContext(patch.object(download, "FIXED_QWEN4_PROJECTOR", projector))
        self.enterContext(patch.object(library, "FIXED_QWEN4_PROJECTOR", projector))
        self.enterContext(patch.object(setup, "resolve_vision_executable", return_value=self.exe))
        self.profile.config["vision_mode"] = "gpu"
        self.manager = self.switcher._downloader(self.model_id)
        self.addCleanup(self.manager.close)
        self.run_transfer()
        self.profile.config = setup.configure_vision_toggle(self.profile.config, self.config_path, enabled=False)
        self.assertTrue(self.inventory().management["complete"])
        self.assertFalse(setup.qwen4_projector_ready(self.profile.config, self.config_path))
        (self.directory / projector.filename).unlink()
        self.assertTrue(self.inventory().management["can_download"])
        self.assertIs(self.switcher._downloader(self.model_id), self.manager)
        self.run_transfer()
        self.assertEqual(self.profile.config["vision_mode"], "no")
        self.assertTrue(self.ready())  # Text can load with the encoder ejected.
        self.assertTrue(self.inventory().management["complete"])
        self.assertEqual(source.requests, [None, None])
        self.assertEqual(self.shard1.requests, [None])
        self.assertEqual(self.shard2.requests, [None])
        restored = setup.configure_vision_toggle(self.profile.config, self.config_path, enabled=True)
        self.assertTrue(setup.qwen4_projector_ready(restored, self.config_path))

        # Simulate a restart with the saved text runtime active. Its original
        # download callback must record the repaired projector without reloading it.
        tok = server.ByteTokenizer()
        engine = server.MockEngine(tok, "text stays ready")
        template = server.ChatTemplate(Path(setup.ROOT) / "serve/chat_template.jinja")
        svc = server.Service(engine, tok, template, model_name=self.model_id,
                             generation_defaults=self.profile.config)
        (self.directory / projector.filename).unlink()
        self.manager = server.configure_model_downloads(svc, self.profile.config, self.config_path)
        self.addCleanup(self.manager.close)
        self.run_transfer()
        self.assertIs(svc.engine, engine)
        self.assertIsNone(svc.vision)
        self.assertEqual(self.profile.config["vision_mode"], "no")
        self.assertTrue(self.inventory().management["complete"])
        self.assertEqual(source.requests, [None, None, None])
        self.assertEqual(self.shard1.requests, [None])
        self.assertEqual(self.shard2.requests, [None])


if __name__ == "__main__":
    unittest.main()
