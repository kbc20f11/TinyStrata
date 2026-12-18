"""The real model-switch transaction preserves text when its image worker fails.

Only bundle creation and process objects are fixtures. No HTTP listener, native
process, model artifact, GPU, download or installed profile is used.
"""
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import replace
import hashlib
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from serve import frontend, model_download, server, tinyconfig
from serve.frontend import ChatTemplate
from serve.model_profiles import ModelProfile
from serve.model_switch import ModelBundle, ModelControlError, ModelSwitcher
from serve.server import ByteTokenizer, MockEngine, Service, make_handler


ROOT = Path(__file__).resolve().parents[1]
OLD = "qwen3.6-35b-a3b"
NEW = "gemma-4-26b-a4b-it"


class Engine(MockEngine):
    def __init__(self, tok, events, name, *, loaded=False, fail=False):
        super().__init__(tok, name + " text works", max_context=8192)
        self.events, self.name, self.running, self.fail = events, name, loaded, fail
        self.info = {"vision": 1}

    def alive(self):
        return self.running

    def restart(self, tries=1):
        self.events.append(self.name + ".engine.restart")
        if self.fail:
            raise RuntimeError("candidate language engine refused")
        self.running = True

    def unload(self):
        self.events.append(self.name + ".engine.unload")
        self.running = False

    def close(self):
        self.events.append(self.name + ".engine.close")
        self.running = False

    def generate(self, *args, **kwargs):
        if not self.running:
            raise AssertionError("a stopped fixture language engine cannot answer")
        yield from super().generate(*args, **kwargs)


class Vision:
    def __init__(self, events, name, *, failed=False, can_start=False):
        self.events, self.name = events, name
        self.gpu, self.running = True, False
        self.startup_error = "earlier image worker failure" if failed else ""
        self.can_start = can_start

    def alive(self):
        return self.running

    def restart(self):
        self.events.append(self.name + ".vision.restart")
        if self.can_start:
            self.running = True
            self.startup_error = ""
            return
        raise RuntimeError(self.name + " image allocation refused")

    def unload(self):
        self.events.append(self.name + ".vision.unload")
        self.running = False

    def shutdown(self):
        self.events.append(self.name + ".vision.shutdown")
        self.running = False


class ImageLoadPolicy(unittest.TestCase):
    """Feed native startup replies through the real restart and READY handling."""

    draft = ["--spec", "2", "--mtp", "pack", "--mtp-max-t", "2"]

    @staticmethod
    def process(reply):
        failed = reply.startswith("ERR ")
        output = reply + "\n" if failed else f"INFO {reply}\nREADY 65536 stop\n"
        proc = mock.Mock(stdout=StringIO(output), stdin=StringIO(), stderr=StringIO(), pid=-1, returncode=int(failed))
        proc.poll.return_value = proc.wait.return_value = proc.returncode
        return proc

    def setUp(self):
        self.start = self.enterContext(mock.patch.object(server, "popen"))
        self.enterContext(redirect_stdout(StringIO()))

    def engine(self, arch, backend, args, mode="gpu"):
        cfg = {"arch": arch, "backend": backend, "vision_mode": mode}
        self.encoder = None
        if arch == "inkling2_loop":
            cfg["inkling_vision"] = "projector.gguf"
        elif mode != "no":
            self.encoder = Vision([], "test")
            self.encoder.gpu = mode == "gpu"
            self.encoder.running = True
        engine = server.StrataEngine("test-engine", args, lazy=True)
        self.addCleanup(engine.close)
        server.bind_image_policy(engine, cfg, self.encoder)
        return engine

    def test_failed_encoder_must_exit_before_text_only_start(self):
        engine = self.engine("qwen35moe", "cuda", ["--vision"])
        self.encoder.startup_error = "CUDA out of memory"
        with mock.patch.object(self.encoder, "unload", side_effect=server.EngineStuck("still running")):
            with self.assertRaises(server.EngineStuck):
                engine.restart(tries=1)
        self.start.assert_not_called()
        self.assertIsNone(engine.vision_paused_reason)
        self.assertTrue(self.encoder.startup_error)
        self.start.side_effect = [self.process("vision=1")]
        engine.restart(tries=1)
        self.assertFalse(self.encoder.alive())
        self.assertEqual(engine.vision_paused_reason, "low_vram")

    def test_qwen4_retries_once_only_when_requested_mtp_was_dropped(self):
        for backend, final in (("cuda", 1), ("hip", 0)):
            with self.subTest(backend=backend):
                engine = self.engine("qwen4exp", backend, self.draft + ["--vision"])
                self.start.side_effect = [self.process("vision=1 mtp=0"), self.process(f"vision=1 mtp={final}")]
                engine.restart()
                self.assertEqual(engine.info["mtp"], final)
                self.assertEqual(engine.vision_paused_reason, "low_vram")
                self.assertEqual(self.encoder.events, ["test.vision.unload"])

    def test_normal_and_explicitly_disabled_mtp_keep_images(self):
        for args, info in ((self.draft, "vision=1 mtp=1"), (self.draft, "vision=1"),
                           (["--spec", "2"], "vision=1 mtp=0"), (self.draft + ["--draft", "dflash2"], "mtp=0")):
            with self.subTest(args=args, info=info):
                engine = self.engine("qwen4exp", "cuda", args + ["--vision"])
                self.start.side_effect = [self.process(info)]
                engine.restart(tries=1)
                self.assertIsNone(engine.vision_paused_reason)
                self.assertTrue(self.encoder.alive())

    def test_external_gpu_encoder_only_yields_to_device_memory_failures(self):
        for model, arch, backend, error in (
            (OLD, "qwen35moe", "cuda", "not enough VRAM left for the hybrid experts' buffers and slots"),
            ("tiel-coder-35b-a3b", "qwen35moe", "hip", "hipErrorOutOfMemory"),
            ("clover-35b-a3b-preview", "clover_moe", "hip", "HIP error: out of memory"),
            ("clover-35b-a3b-preview", "clover_moe", "cuda",
             "tinystrata: KV cannot grow to 16384 rows: 240 MiB fresh backing needed "
             "(240 MiB mapped demand), 170 MiB available for fresh allocation"),
            (NEW, "gemma4", "cuda", "cudaErrorMemoryAllocation"),
        ):
            with self.subTest(model=model):
                engine = self.engine(arch, backend, ["--vision"])
                self.start.side_effect = [self.process("ERR " + error), self.process("vision=1")]
                engine.restart(tries=1)
                self.assertFalse(self.encoder.alive())
                self.assertEqual(engine.vision_paused_reason, "low_vram")

    def test_intel_preflight_omits_only_the_switch_until_reload(self):
        cfg = dict(backend="sycl", arch="clover_moe", vision_mode="gpu")
        args = ["--model", "clover.gguf", "--vision", "--chunk", "512", "--device", "0"]
        engine = self.engine(cfg["arch"], "sycl", args)
        with mock.patch("serve.intel_vision_memory.should_pause", side_effect=[True, False]) as check, \
                mock.patch.object(server.Vision, "_start") as image_start:
            encoder = server.Vision(dict(exe="vision", mmproj="a", model="b", gpu=True, backend="sycl"),
                                    model_cfg=cfg)
            self.addCleanup(encoder.shutdown)
            server.bind_image_policy(engine, cfg, encoder)
            self.start.side_effect = [self.process("vision=0"), self.process("vision=1")]
            engine.restart()
            image_start.assert_not_called()
            self.assertEqual(engine.vision_paused_reason, "low_vram")
            self.assertTrue(server.image_contract_ready(engine))
            self.assertEqual(self.start.call_args.args[1][2:], args[:2] + args[3:])
            self.assertEqual(engine.spawn[1], args)
            engine.unload()
            self.assertFalse(server.image_contract_ready(engine))
            encoder.restart()
            engine.restart()
            self.assertEqual(check.call_count, 2)
            image_start.assert_called_once()
            self.assertEqual(self.start.call_args.args[1][2:], args)
            self.assertIsNone(engine.vision_paused_reason)
            self.assertTrue(server.image_contract_ready(engine))

    def test_intel_stderr_only_refusal_releases_encoder_before_retry(self):
        args = ["--vision", "--device", "0", "--mtp", "1"]
        engine = self.engine("qwen4exp", "sycl", args)
        first = self.process("ERR ")
        first.stdout = StringIO("")
        first.stderr = StringIO("strata serve: Qwen4 cannot fit all GPU Experts. Available: 12000 MiB")

        def launch(name, argv, **kw):
            if "--vision" in argv:
                self.assertTrue(self.encoder.alive())
                return first
            self.assertFalse(self.encoder.alive())
            self.assertEqual(argv[2:], args[1:])
            return self.process("vision=0 mtp=1")

        self.start.side_effect = launch
        engine.restart()
        self.assertEqual(self.start.call_count, 2)
        self.assertEqual(engine.vision_paused_reason, "low_vram")
        self.assertEqual(engine.spawn[1], args)
        self.assertEqual(engine.info["mtp"], 1)

    def test_intel_memory_retry_stops_on_second_failure(self):
        engine = self.engine("gemma4", "sycl", ["--vision", "--device", "0"])
        self.start.side_effect = [self.process("ERR Intel activation/state allocation refused"),
                                  self.process("ERR invalid weights")]
        with self.assertRaisesRegex(server.EngineDied, "invalid weights"):
            engine.restart()
        self.assertEqual(self.start.call_count, 2)
        self.assertFalse(self.encoder.alive())
        self.assertIn("--vision", engine.spawn[1])

    def test_intel_encoder_failure_is_scoped_to_this_start(self):
        engine = self.engine("qwen35moe", "sycl", ["--vision", "--device", "0"])
        error = "ggml_backend_sycl_buffer_type_alloc_buffer: can't allocate 900000000 Bytes of memory on device"
        self.encoder.startup_error = server.vision_start_error("", intel=True, stderr_tail=lambda: error)
        self.start.side_effect = [self.process("vision=0")]
        engine.restart()
        self.assertEqual(self.start.call_count, 1)
        self.assertNotIn("--vision", self.start.call_args.args[1])
        self.assertEqual(self.encoder.startup_error, "")
        self.assertFalse(self.encoder.alive())
        self.assertEqual(engine.vision_paused_reason, "low_vram")

    def test_intel_switch_accepts_only_an_intentional_text_only_launch(self):
        switcher = SimpleNamespace(svc=mock.Mock(), api=server, _set_phase=mock.Mock())
        engine = self.engine("gemma4", "sycl", ["--vision", "--device", "0"])
        fresh = SimpleNamespace(intel_gemma_mtp=False, vision_available=lambda: False,
                                vision_paused_reason="low_vram")
        bundle = SimpleNamespace(vision=self.encoder, engine=engine, fresh=fresh)
        self.start.side_effect = [self.process("vision=0"), self.process("vision=0")]
        with mock.patch.object(self.encoder, "restart", side_effect=RuntimeError("UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY")):
            ModelSwitcher._activate(switcher, bundle, require_vision=True)
        self.assertEqual(engine.vision_paused_reason, "low_vram")
        self.encoder.can_start = True
        with self.assertRaisesRegex(ValueError, "does not support image embeddings"):
            ModelSwitcher._activate(switcher, bundle, require_vision=True)
        self.assertIsNone(engine.vision_paused_reason)

    def test_non_gpu_modes_and_unrelated_errors_do_not_change_image_policy(self):
        for backend, mode, error in (("sycl", "gpu", "GPU out of memory"), ("cuda", "cpu", "GPU out of memory"),
                                     ("sycl", "cpu", "Intel activation/state allocation refused"),
                                     ("sycl", "gpu", "invalid projector for Intel GPU"),
                                     ("hip", "no", "GPU out of memory"), ("cuda", "gpu", "host out of memory"),
                                     ("hip", "gpu", "missing weights"), ("cuda", "gpu", "CUDA driver failure")):
            with self.subTest(backend=backend, mode=mode, error=error):
                engine = self.engine("qwen35moe", backend, [] if mode == "no" else ["--vision"], mode)
                self.start.side_effect = [self.process("ERR " + error)]
                with self.assertRaisesRegex(server.EngineDied, error):
                    engine.restart(tries=1)
                self.assertIsNone(engine.vision_paused_reason)
                if self.encoder:
                    self.assertTrue(self.encoder.alive())

    def test_preflight_skips_encoder_and_recovers_on_the_next_load(self):
        for backend in ("cuda", "hip"):
            for arch in ("qwen4exp", "qwen35moe", "gemma4", "clover_moe"):
                cfg = dict(arch=arch, backend=backend, args=[], model_source="managed")
                engine = self.engine(arch, backend, ["--vision"])
                with self.subTest(arch=arch, backend=backend), \
                        mock.patch.object(server.vision_memory, "free_vram_mib", side_effect=[2900, 10000]), \
                        mock.patch.object(server.Vision, "_start") as image_start:
                    encoder = server.Vision(dict(exe="vision", mmproj="a", model="b", gpu=True), model_cfg=cfg)
                    self.addCleanup(encoder.shutdown)
                    server.bind_image_policy(engine, cfg, encoder)
                    self.start.reset_mock()
                    self.start.side_effect = [self.process("vision=1"), self.process("vision=1")]
                    engine.restart(tries=1)
                    image_start.assert_not_called()
                    self.assertEqual(engine.vision_paused_reason, "low_vram")
                    self.assertEqual(self.start.call_count, 1)
                    engine.unload()
                    encoder.restart()
                    engine.restart(tries=1)
                    image_start.assert_called_once()
                    self.assertEqual(self.start.call_count, 2)
                    self.assertIsNone(engine.vision_paused_reason)

    def test_tight_clover_load_only_shrinks_automatic_chunks_for_this_start(self):
        for chunk, expected in (("auto", "256"), ("1024", "1024")):
            args = ["--chunk", chunk, "--vision"]
            engine = self.engine("clover_moe", "cuda", args)
            self.encoder.preflight_pause = server.vision_memory.ImagePause(auto_chunk=256)
            self.start.side_effect = [self.process("vision=1"), self.process("vision=1")]
            self.start.reset_mock()
            engine.restart(tries=1)
            self.assertEqual(self.start.call_args.args[1][2:], ["--chunk", expected, "--vision"])
            self.assertEqual(engine.spawn[1], args)
            engine.unload()
            self.encoder.preflight_pause = None
            engine.restart(tries=1)
            self.assertEqual(self.start.call_args.args[1][2:], args)

    def test_inkling_preflight_preserves_projector_and_respects_transient_retry(self):
        args = ["--vision", "projector.gguf", "--max-context", "65536"]
        engine = self.engine("inkling2_loop", "hip", args)
        engine.RESTART_RETRY_S = 0
        self.start.side_effect = [self.process("ERR transient"), self.process("images=0"), self.process("images=1")]
        with mock.patch.object(server.vision_memory, "free_vram_mib", side_effect=[2500, 2500, 8192]):
            engine.restart(tries=2)
            self.assertEqual(engine.vision_paused_reason, "low_vram")
            engine.unload()
            engine.restart(tries=1)
        self.assertIsNone(engine.vision_paused_reason)
        self.assertEqual([call.args[1][2:] for call in self.start.call_args_list], [args[2:], args[2:], args])

    def test_inkling_drops_only_the_projector_for_this_load(self):
        self.enterContext(mock.patch.object(server.vision_memory, "free_vram_mib", return_value=None))
        args = ["--vision", "projector.gguf", "--max-context", "65536"]
        engine = self.engine("inkling2_loop", "cuda", args)
        self.start.side_effect = [self.process("ERR CUDA out of memory"), self.process("images=0"),
                                  self.process("images=1")]
        engine.restart(tries=1)
        self.assertEqual(engine.vision_paused_reason, "low_vram")
        engine.unload()
        engine.restart(tries=1)
        self.assertIsNone(engine.vision_paused_reason)
        self.assertEqual([call.args[1][2:] for call in self.start.call_args_list], [args, args[2:], args])


class Download:
    def status(self):
        return {"state": "idle"}

    def close(self):
        pass


class Profiles:
    current_id = OLD

    def __init__(self, root):
        self.rows = {}
        for model, arch, filename in ((OLD, "qwen35moe", "old.json"), (NEW, "gemma4", "new.json")):
            path = root / filename
            cfg = {"arch": arch, "model_name": model, "args": ["--max-context", "8192"],
                   "fixture_setting": "preserve"}
            path.write_text(json.dumps(cfg), encoding="utf-8")
            self.rows[model] = ModelProfile(model, arch, path, cfg)

    def resolve(self, model):
        if model not in self.rows:
            raise ValueError("unknown fixture model")
        return model

    def get(self, model):
        return self.rows[model]

    def update(self, model, cfg, *, save=False):
        self.rows[model] = replace(self.rows[model], config=deepcopy(cfg))
        if save:
            self.rows[model].path.write_text(json.dumps(cfg), encoding="utf-8")

    def context_info(self, model):
        self.resolve(model)
        return {"native_tokens": 8192, "allocated_tokens": None, "max_tokens": 8192}

    def list(self):
        return [{"id": profile.id, "arch": profile.arch, "installed": True, "vision": True}
                for profile in self.rows.values()]


class ModelSwitchVisionResilience(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="tinystrata-switch-image-test-")
        self.addCleanup(temporary.cleanup)
        self.profiles = Profiles(Path(temporary.name))
        self.original_profiles = {name: p.path.read_bytes() for name, p in self.profiles.rows.items()}
        self.events = []
        self.tok = ByteTokenizer()
        self.old_engine = Engine(self.tok, self.events, "old", loaded=True)
        self.old_vision = Vision(self.events, "old", failed=True)
        self.svc = Service(self.old_engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"),
                           model_name=OLD, vision=self.old_vision)
        self.svc.downloads = Download()
        api = SimpleNamespace(responses_api=SimpleNamespace(_kept_prompt_tools=(None, None)),
                              image_memory_shortage=server.image_memory_shortage,
                              image_contract_ready=server.image_contract_ready)
        with mock.patch("serve.model_switch.ModelProfiles", return_value=self.profiles):
            self.control = ModelSwitcher(self.svc, self.profiles.get(OLD).config,
                                         self.profiles.get(OLD).path, api)
        self.addCleanup(self.control.close)
        self.control._downloads[NEW] = Download()
        self.svc.models = self.control
        # Publication uses the real frontend global policy, restored for any
        # other test sharing this Python process.
        env = mock.patch.object(frontend, "ENV_TO_USER", frontend.ENV_TO_USER)
        env.start(); self.addCleanup(env.stop)
        with frontend._TOOL_ORDERS_LOCK:
            previous_orders = dict(frontend._TOOL_ORDERS)
        def restore_orders():
            with frontend._TOOL_ORDERS_LOCK:
                frontend._TOOL_ORDERS.clear()
                frontend._TOOL_ORDERS.update(previous_orders)
        self.addCleanup(restore_orders)

    def switch(self, *, language_fails=False):
        self.new_engine = Engine(self.tok, self.events, "new", fail=language_fails)
        self.new_vision = Vision(self.events, "new")
        fresh = Service(self.new_engine, self.tok, self.svc.template, model_name=NEW, vision=self.new_vision)
        profile = self.profiles.get(NEW)
        bundle = ModelBundle(NEW, deepcopy(profile.config), profile.path, fresh)
        # Run public admission, the real worker transaction, _activate,
        # publication and rollback. No activation helper is replaced.
        with mock.patch.object(self.control, "_prepare", return_value=bundle) as prepare, redirect_stdout(StringIO()):
            self.control.start(NEW)
            worker = self.control._worker
            self.assertIsNotNone(worker)
            worker.join(timeout=3)
            self.assertFalse(worker.is_alive())
        prepare.assert_called_once_with(NEW)
        return self.control.status()

    def assert_profiles_unchanged(self):
        for model, profile in self.profiles.rows.items():
            self.assertEqual(profile.path.read_bytes(), self.original_profiles[model])

    def assert_text_works(self, prefix):
        messages = [{"role": "user", "content": "hello"}]
        ids, _, _ = self.svc.prepare(messages, None, {}, max_new=128)
        result = list(self.svc.engine.generate(ids, 128, {}, self.svc.stopping))
        self.assertTrue(self.tok.decode(result).startswith(prefix + " text works"))

    def test_candidate_image_failure_publishes_usable_new_text_model(self):
        status = self.switch()
        self.assertEqual((status["state"], status["phase"], status["model"]), ("ready", "ready", NEW))
        self.assertIsNone(status["error"])
        self.assertIs(self.svc.engine, self.new_engine)
        self.assertIs(self.svc.vision, self.new_vision)
        self.assertTrue(self.svc.loaded())
        self.assertFalse(self.svc.vision_available())
        self.assertIn("new image allocation refused", self.svc.vision_error)
        self.assertLess(self.events.index("new.vision.restart"), self.events.index("new.engine.restart"))
        self.assertIn("old.engine.close", self.events)
        self.assertFalse(self.old_engine.alive())
        self.assert_text_works("new")
        self.assert_profiles_unchanged()

    def test_candidate_language_failure_restores_old_text_despite_old_image_failure(self):
        status = self.switch(language_fails=True)
        self.assertEqual(status["state"], "error")
        self.assertTrue(status["rolled_back"])
        self.assertIn("candidate language engine refused", status["error"])
        self.assertNotIn("old model restoration failed", status["error"])
        self.assertEqual(status["model"], OLD)
        self.assertIs(self.svc.engine, self.old_engine)
        self.assertIs(self.svc.vision, self.old_vision)
        self.assertTrue(self.svc.model_available)
        self.assertTrue(self.svc.loaded())
        self.assertFalse(self.svc.vision_available())
        self.assertIn("old image allocation refused", self.svc.vision_error)
        self.assertLess(self.events.index("new.engine.close"), self.events.index("old.engine.restart"))
        self.assertLess(self.events.index("old.vision.restart"), self.events.index("old.engine.restart"))
        self.assertFalse(self.new_engine.alive())
        self.assert_text_works("old")
        self.assert_profiles_unchanged()

    def test_models_route_reports_active_image_failure_without_changing_inactive_capability(self):
        self.switch()
        handler = object.__new__(make_handler(self.svc))
        handler.headers, handler.path = {}, "/v1/models"
        handler._json = lambda status, value: setattr(handler, "result", (status, value))
        # File-management inventory is unrelated to live image capability;
        # replace its disk metadata reads, not the real catalog/HTTP decision.
        with mock.patch("serve.model_library.inventory", side_effect=lambda *_: SimpleNamespace(
                management={"can_delete": False, "can_download": False})):
            handler.do_GET()
        status, response = handler.result
        self.assertEqual(status, 200)
        models = {row["id"]: row for row in response["data"]}
        self.assertEqual(models[NEW]["architecture"]["input_modalities"], ["text"])
        self.assertEqual(models[OLD]["architecture"]["input_modalities"], ["text", "image"])
        self.assertTrue(models[NEW]["active"])
        self.assertFalse(models[OLD]["active"])
        self.assert_profiles_unchanged()

    def set_active_projector(self):
        root = self.profiles.get(OLD).path.parent
        model, projector, exe = (root / name for name in ("model.gguf", "projector.gguf", "vision.exe"))
        model.touch()
        exe.touch()
        projector.write_bytes(b"test projector weights")
        self.enterContext(mock.patch.object(model_download, "FIXED_MMPROJ",
            replace(model_download.FIXED_MMPROJ, filename=projector.name, size=projector.stat().st_size,
                    sha256=hashlib.sha256(projector.read_bytes()).hexdigest())))
        cfg = self.profiles.get(OLD).config
        self.profiles.update(OLD, {**cfg, "vision_mode": "cpu", "args": [*cfg["args"], "--model", str(model), "--vision"],
                                  "download_dir": str(root),
                                  "vision": {"exe": str(exe), "mmproj": str(projector), "model": str(model),
                                             "gpu": False, "threads": 2, "min_tokens": 16, "max_tokens": 32}}, save=True)
        self.old_vision.running = True
        self.old_vision.startup_error = ""
        return projector

    def toggle(self, enabled, *, encoder_starts=True):
        profile = self.profiles.get(OLD)
        tag = "on" if enabled else "off"
        candidate = Engine(self.tok, self.events, tag)
        projector = Vision(self.events, tag, can_start=encoder_starts) if enabled else None
        def prepare(model, config):
            self.assertEqual(model, OLD)
            self.assertEqual(bool(projector), "--vision" in config["args"])
            fresh = Service(candidate, self.tok, self.svc.template, model_name=OLD, vision=projector)
            return ModelBundle(OLD, config, profile.path, fresh)

        handler = object.__new__(make_handler(self.svc))
        handler.headers, handler.path = {"Content-Type": "application/json"}, "/v1/model/vision"
        handler._body = lambda: json.dumps({"model": OLD, "enabled": enabled}).encode()
        handler._json = lambda status, value: setattr(handler, "result", (status, value))
        with mock.patch.object(self.control, "_prepare", side_effect=prepare), redirect_stdout(StringIO()):
            handler.do_POST()
            code, submitted = handler.result
            self.assertEqual(code, 202)
            self.assertIs(submitted["vision"]["pending"], enabled)
            self.control._worker.join(timeout=3)
            self.assertFalse(self.control._worker.is_alive())
        handler.do_GET()
        self.assertEqual(handler.result[0], 200)
        return handler.result[1]

    def test_projector_toggle_reports_persists_and_reloads_text_then_vision(self):
        projector = self.set_active_projector()
        self.assertIs(self.control.vision()["vision"]["enabled"], True)
        disabled = self.toggle(False)
        self.assertEqual(disabled["operation"]["state"], "ready")
        self.assertEqual(disabled["vision"], {"model": OLD, "supported": True, "enabled": False, "pending": None})
        self.assertFalse(self.old_vision.alive())
        self.assertFalse(self.svc.vision_available())
        self.assert_text_works("off")
        off = self.profiles.get(OLD)
        self.assertEqual(json.loads(off.path.read_text("utf-8"))["vision_mode"], "no")
        self.assertTrue(projector.is_file())
        handler = object.__new__(make_handler(self.svc))
        handler.headers, handler.path = {}, "/health"
        handler._json = lambda status, value: setattr(handler, "result", (status, value))
        handler.do_GET()
        self.assertEqual({key: handler.result[1][key] for key in ("images", "vision_supported", "vision_enabled")},
                         {"images": False, "vision_supported": True, "vision_enabled": False})
        enabled = self.toggle(True)
        self.assertEqual(enabled["operation"]["state"], "ready")
        self.assertIs(enabled["vision"]["enabled"], True)
        self.assertTrue(self.svc.vision_available())
        self.assertTrue(self.svc.vision.alive())
        saved = json.loads(off.path.read_text("utf-8"))
        self.assertEqual(saved["vision_mode"], "cpu")
        self.assertEqual(saved["vision"]["threads"], 2)
        self.assertEqual(saved["vision"]["min_tokens"], 16)
        self.assertEqual(saved["vision"]["max_tokens"], 32)
        self.assertLess(self.events.index("on.vision.restart"), self.events.index("on.engine.restart"))

    def test_failed_enable_keeps_text_runtime_and_saved_disabled_preference(self):
        self.set_active_projector()
        self.toggle(False)
        path = self.profiles.get(OLD).path
        saved = path.read_bytes()
        failed = self.toggle(True, encoder_starts=False)
        self.assertEqual(failed["operation"]["state"], "error")
        self.assertTrue(failed["operation"]["rolled_back"])
        self.assertIn("image allocation refused", failed["operation"]["error"])
        self.assertFalse(failed["vision"]["enabled"])
        self.assertEqual(path.read_bytes(), saved)
        self.assertNotIn("on.engine.restart", self.events)
        self.assert_text_works("off")

    def test_active_work_blocks_projector_reload(self):
        self.set_active_projector()
        with self.control.admit(), self.assertRaisesRegex(RuntimeError, "request is preparing"):
            self.control.start_vision(OLD, False)
        self.assertIsNone(self.control.vision()["vision"]["pending"])

    def test_low_vram_pause_is_scoped_to_the_active_model_and_never_saved(self):
        self.old_engine.vision_paused_reason = "low_vram"
        state = self.control.vision()["vision"]
        self.assertTrue(state["supported"])
        self.assertFalse(state["enabled"])
        self.assertEqual(state["paused_reason"], "low_vram")
        with self.assertRaisesRegex(ModelControlError, "VRAM不足") as error:
            self.control.start_vision(OLD, True)
        self.assertEqual(error.exception.status, 409)
        self.assertEqual(self.control.start_vision(OLD, False)["vision"], state)
        self.assertEqual(self.switch()["state"], "ready")
        self.assertNotIn("paused_reason", self.control.vision()["vision"])
        self.assertTrue(self.control._vision_state(self.profiles.get(OLD))["enabled"])
        self.assert_profiles_unchanged()

    def test_explicit_text_only_requires_local_projector_for_a_toggle(self):
        projector = self.set_active_projector()
        data = projector.read_bytes()
        self.profiles.update(OLD, tinyconfig.disable_vision(self.profiles.get(OLD).config))
        projector.unlink()
        self.assertEqual(self.control.vision()["vision"],
                         {"model": OLD, "supported": False, "enabled": False, "pending": None})
        projector.write_bytes(data)
        self.assertEqual(self.control.vision()["vision"],
                         {"model": OLD, "supported": True, "enabled": False, "pending": None})


if __name__ == "__main__":
    unittest.main()
