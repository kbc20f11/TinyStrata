"""Runtime policy regressions for the managed Qwen4 adapter."""
from pathlib import Path
import os
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from serve import qwen4_runtime
from serve.backend import configure_backend
from serve.frontend import openai_to_messages
from serve.model_profiles import fresh_profile_defaults
from serve.server import Service, child_env, engine_args, vision_config
from serve.tinyconfig import validate


class Qwen4RuntimeTest(unittest.TestCase):
    def test_small_image_detail_is_a_runtime_default_only(self):
        cfg = dict(arch=qwen4_runtime.ARCH, backend="cuda", vision={"gpu": True})
        self.assertEqual(vision_config(cfg, {}), {"gpu": True, "min_tokens": 1024})
        self.assertEqual(cfg["vision"], {"gpu": True})
        for changes in ({"backend": "hip"}, {"arch": "gemma4"}, {"vision_tokens": 256},
                        {"vision": {"gpu": False}}, {"vision": {"gpu": True, "max_tokens": 512}},
                        {"vision": {"gpu": True, "min_tokens": 0}},
                        {"vision": {"gpu": True, "min_tokens": 256}}):
            other = {**cfg, **changes}
            self.assertEqual(vision_config(other, {}), other["vision"])

    def config(self):
        cfg = fresh_profile_defaults(qwen4_runtime.MODEL, qwen4_runtime.ARCH)
        cfg.pop("model_source")
        cfg.update(backend="cuda", qwen4_pack="pack", qwen4_engram="engram.gguf")
        cfg["args"] += ["--model", "main.gguf"]
        return cfg

    def test_automatic_capacity_follows_the_common_vram_classes(self):
        gib = 1 << 30
        for size, context in ((8, 65536), (12, 131072), (16, 262144), (24, 262144)):
            with self.subTest(size=size):
                self.assertEqual(qwen4_runtime.auto_context(size * gib - (200 << 20)), context)

    def test_runtime_gate_matches_the_built_cuda_architectures(self):
        with tempfile.TemporaryDirectory() as folder:
            executable = Path(folder) / "tinystrata-qwen4.exe"
            executable.touch()
            tools = executable.parent / "qwen4-tools"
            tools.mkdir()
            for name in ("prepare_qwen4.py", "iq_pack.py", *qwen4_runtime.MTP_TOOLS):
                (tools / name).touch()
            with patch("serve.qwen4_runtime.find_spec", return_value=object()):
                for capability in ((7, 5), (8, 0), (8, 6), (8, 9), (12, 0)):
                    with self.subTest(capability=capability):
                        device = SimpleNamespace(ok=lambda: True, compute_capability=lambda: capability)
                        with patch("serve.telemetry.gpu_reader", return_value=device):
                            if capability in ((7, 5), (8, 0)):
                                with self.assertRaisesRegex(ValueError, "SM86, SM89 or SM120"):
                                    qwen4_runtime.validate_runtime(self.config(), executable)
                            else:
                                qwen4_runtime.validate_runtime(self.config(), executable)

    def test_automatic_int8_and_growth_with_explicit_fp16_and_whole_overrides(self):
        cfg = self.config()
        validate(cfg, allow_uninstalled=True)
        with patch("serve.qwen4_runtime._device", return_value=None):
            args = engine_args(cfg)
        self.assertEqual(args[args.index("--kv") + 1], "int8")
        self.assertEqual(args[args.index("--prefill") + 1], "auto:4096")
        self.assertIn("--kv-grow", args)
        self.assertEqual(child_env(cfg)["TINYSTRATA_Q4_KV_FREE_FIRST"], "1")
        cfg["args"][cfg["args"].index("--kv-type") + 1] = "fp16"
        cfg["args"] += ["--kv-whole"]
        with patch("serve.qwen4_runtime._device", return_value=None):
            args = engine_args(cfg)
        self.assertEqual(args[args.index("--kv") + 1], "fp16")
        self.assertIn("--no-kv-grow", args)
        self.assertEqual(child_env(cfg)["STRATA_KV_GROW"], "0")

    def test_intel_qwen4_uses_int8_direct_ple_and_dedicated_mtp1(self):
        from serve import intel_backend
        from serve.intel_models import QWEN4_PROFILE

        with tempfile.TemporaryDirectory() as folder:
            draft = Path(folder)
            for name in (*qwen4_runtime.MTP_PACK_FILES, qwen4_runtime.MTP_SHORTLIST):
                (draft / name).touch()
            cfg = self.config()
            cfg.update(backend="sycl", intel_profile=QWEN4_PROFILE, model_source="managed", gpu=0,
                       exe="tinystrata-intel-qwen4.exe", qwen4_mtp_pack=str(draft))
            args = intel_backend.engine_args(cfg)
            for flag, expected in (("--native", str(Path('pack') / 'trunk40.gguf')), ("--pack", "pack"), ("--kv", "int8"),
                                   ("--ple-gguf", "engram.gguf"), ("--ple-io", "direct"), ("--device", "0"),
                                   ("--max-context", "auto"), ("--mtp-window", "2048"), ("--spec", "2")):
                self.assertEqual(args[args.index(flag) + 1], expected)
            self.assertNotIn("--kv-grow", args)
            self.assertEqual(args[args.index("--expert-profile") + 1], str(Path('pack') / 'expert-profile-40x256.bin'))
            self.assertEqual(args[args.index("--mtp") + 1], str(draft.resolve()))
            self.assertEqual(qwen4_runtime.mtp_depth(cfg), 1)
            self.assertNotIn("--mtp-q4", args)
            self.assertFalse(qwen4_runtime.mtp_q4_head(cfg))
            shortlist = draft / qwen4_runtime.MTP_SHORTLIST
            shortlist.unlink()
            with self.assertRaisesRegex(ValueError, 'requires draft_vocab.bin'):
                intel_backend.engine_args(cfg)
            shortlist.touch()
            causal = {**cfg, "args": [*cfg["args"], "--mtp", "0"]}
            self.assertNotIn("--mtp", intel_backend.engine_args(causal))
            for override in ({"intel_profile": "generic"}, {"vision_mode": "cpu"}, {"expert_gpu_count": 10},
                             {"args": [*cfg["args"], "--mtp", "2"]}):
                with self.subTest(override=override), self.assertRaises(ValueError):
                    intel_backend.engine_args({**cfg, **override})

    def test_intel_qwen4_only_accepts_the_probed_b390_device_and_dedicated_runtime(self):
        from serve.intel_models import QWEN4_PROFILE

        with tempfile.TemporaryDirectory() as folder:
            exe = Path(folder) / 'tinystrata-intel-qwen4.exe'
            exe.touch()
            tools = exe.parent / 'qwen4-tools'
            tools.mkdir()
            for name in ('prepare_qwen4.py', 'iq_pack.py', qwen4_runtime.SYCL_SPLITTER, *qwen4_runtime.MTP_TOOLS):
                (tools / name).touch()
            cfg = self.config()
            cfg.update(backend='sycl', intel_profile=QWEN4_PROFILE, model_source='managed', gpu=0)
            device = dict(schema=1, backend='sycl', vendor_id=0x8086, device_id=0xB082, integrated=True,
                          device_index=0, architecture='panther_lake_xe3', adapter_luid='00000000:00000001', adapter_node_mask=1)
            with patch('serve.qwen4_runtime.os', SimpleNamespace(name='nt')), \
                    patch('serve.qwen4_runtime.find_spec', return_value=object()), \
                    patch('serve.model_setup.validate_intel_executable', return_value=object()) as verify, \
                    patch('serve.intel_capabilities.query_runtime_report', return_value=device) as query:
                self.assertTrue(qwen4_runtime.runtime_available(cfg, exe))
                self.assertEqual(query.call_args.args[1], ['--device-info', '--device', '0'])
                for field, invalid in (('device_id', 0xB080), ('device_index', 1), ('integrated', False),
                                       ('adapter_luid', 'bad-luid'), ('adapter_node_mask', 0)):
                    query.return_value = {**device, field: invalid}
                    self.assertFalse(qwen4_runtime.runtime_available(cfg, exe))
                verify.return_value = None
                query.reset_mock()
                self.assertFalse(qwen4_runtime.runtime_available(cfg, exe))
                query.assert_not_called()

    def test_manual_expert_placement_sets_the_native_cache_ceiling(self):
        cases = (({}, None), ({"expert_gpu_count": 0}, "0"),
                 ({"expert_gpu_count": 8193}, "8193"), ({"expert_gpu_count": 10240}, "10240"),
                 ({"expert_gpu_percent": 30}, "3072"))
        for backend in ("cuda", "hip"):
            for override, expected in cases:
                with self.subTest(backend=backend, override=override):
                    cfg = {**self.config(), "backend": backend, **override}
                    validate(cfg, allow_uninstalled=True)
                    with patch("serve.qwen4_runtime._device", return_value=None), \
                         patch("serve.qwen4_runtime._hip_device", return_value={}):
                        args = engine_args(cfg)
                    self.assertEqual(args[args.index("--expert-cache") + 1], "auto")
                    if expected is None:
                        self.assertNotIn("--expert-cache-max-slots", args)
                    else:
                        self.assertEqual(args[args.index("--expert-cache-max-slots") + 1], expected)
        for invalid in (-1, 10241, True, 8.0):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "Qwen4 Expert count"):
                validate({**self.config(), "expert_gpu_count": invalid}, allow_uninstalled=True)

    def test_windows_hip_gate_reads_the_visible_rdna4_device(self):
        with tempfile.TemporaryDirectory() as folder:
            executable = Path(folder) / "tinystrata-qwen4.exe"
            executable.write_bytes(b"amdhip64_7.dll")
            tools = executable.parent / "qwen4-tools"
            tools.mkdir()
            for name in ("prepare_qwen4.py", "iq_pack.py", *qwen4_runtime.MTP_TOOLS):
                (tools / name).touch()
            cfg = {**self.config(), "backend": "hip", "exe": str(executable), "hip_ordinal": 1}

            def cards(env):
                if env.get("HIP_VISIBLE_DEVICES") == "1":
                    return [{"index": 0, "compute_capability": [12, 0], "mem_total": 16 << 30}]
                return [{"index": 0, "compute_capability": [10, 3], "mem_total": 36 << 30}]

            with patch("serve.qwen4_runtime.os", SimpleNamespace(name="nt", environ={})), \
                    patch("serve.hip_runtime.runtime_environment", side_effect=lambda cfg, env: env), \
                    patch("serve.windows_amd_telemetry.hip_cards", side_effect=cards), \
                    patch("serve.qwen4_runtime.find_spec", return_value=object()):
                qwen4_runtime.validate_runtime(cfg, executable)
                validate(cfg, allow_uninstalled=True)
                args = engine_args(cfg)
                self.assertEqual(args[args.index("--max-context") + 1], "262144")
                self.assertEqual(args[args.index("--kv") + 1], "int8")
                self.assertEqual(args[args.index("--prefill") + 1], "auto")
                for changed in ({"hip_ordinal": 0}, {"gpu": [0, 1]}, {"env": {"HIP_VISIBLE_DEVICES": "0"}}):
                    with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, "gfx1200/gfx1201"):
                        qwen4_runtime.validate_runtime({**cfg, **changed}, executable)
                executable.write_bytes(b"cudart64_13.dll")
                self.assertFalse(qwen4_runtime.runtime_available(cfg, executable))

    def test_hip_backend_preserves_the_qwen4_kv_contract(self):
        cfg = configure_backend(self.config(), "hip", explicit_kv="fp16")
        validate(cfg, allow_uninstalled=True)
        self.assertEqual(configure_backend(cfg)["args"], cfg["args"])
        with self.assertRaisesRegex(ValueError, "auto, int8, fp16"):
            configure_backend(cfg, "hip", explicit_kv="fp8")

    def test_native_dense_arena_requires_an_explicit_opt_in(self):
        flag = "STRATA_NATIVE_DENSE_ARENA"
        with patch.dict(os.environ, {}, clear=True):
            for backend in ("cuda", "hip"):
                for depth in (0, 1, 2, 3):
                    cfg = {**self.config(), "backend": backend, "model_source": "managed"}
                    cfg["args"] += ["--mtp", str(depth)]
                    with self.subTest(backend=backend, depth=depth):
                        self.assertNotIn(flag, child_env(cfg))
                        if backend == "cuda":
                            for value in ("0", "1"):
                                self.assertEqual(child_env({**cfg, "env": {flag: value}})[flag], value)
                            self.assertNotIn(flag, child_env(cfg))

    def test_windows_hip_managed_int8_uses_the_rdna4_prefill_defaults(self):
        flags = ("STRATA_HIP_WMMA", "STRATA_PF_BATCH_RELEASE")
        cfg = {**self.config(), "backend": "hip", "model_source": "managed"}
        with patch.dict(os.environ, {}, clear=True), patch("serve.server.os", wraps=os) as server_os:
            server_os.environ = os.environ
            server_os.name = "nt"
            env = child_env(cfg)
            self.assertTrue(all(env.get(flag) == "1" for flag in flags))
            # Setting the older switches in Python would change behavior on
            # previously released native builds that ignore batch release.
            self.assertNotIn("STRATA_PREFILL_COPY_EVENT_EVERY", env)
            self.assertNotIn("STRATA_PREFILL_COPY_WAIT_DEDUPE", env)
            for kv in ("auto", "int8", "fp16"):
                profile = configure_backend(cfg, "hip", explicit_kv=kv)
                with self.subTest(kv=kv):
                    env = child_env(profile)
                    self.assertEqual(tuple(env.get(flag) for flag in flags), (None, None) if kv == "fp16" else ("1", "1"))
            for profile in (
                {**cfg, "backend": "cuda"},
                {**cfg, "model_source": "local"},
                {**cfg, "arch": "qwen35moe"},
            ):
                self.assertTrue(all(flag not in child_env(profile) for flag in flags))
            for flag, explicit in zip(flags, ("auto", "1")):
                with patch.dict(os.environ, {flag: "0"}):
                    self.assertEqual(child_env(cfg)[flag], "0")
                    self.assertEqual(child_env({**cfg, "env": {flag: explicit}})[flag], explicit)
            server_os.name = "posix"
            self.assertTrue(all(flag not in child_env(cfg) for flag in flags))

    def test_explicit_mtp_depth_and_custom_pack(self):
        cfg = self.config()
        with tempfile.TemporaryDirectory(prefix="Qwen4 検証-") as folder:
            pack = Path(folder) / "ドラフト"
            pack.mkdir()
            for name in qwen4_runtime.MTP_PACK_FILES:
                (pack / name).touch()
            cfg["cwd"] = folder
            cfg["args"] += ["--draft-model", pack.name, "--mtp", "0"]
            for depth in range(4):
                cfg["args"][-1] = str(depth)
                with self.subTest(depth=depth), patch("serve.qwen4_runtime._device", return_value=None):
                    validate(cfg, allow_uninstalled=True)
                    args = engine_args(cfg)
                    self.assertEqual(args[args.index("--spec") + 1], str(depth + 1 if depth else 2))
                    self.assertEqual(args[args.index("--suffix-draft") + 1], "0")
                    with patch.dict(os.environ, {}, clear=True):
                        env = child_env(cfg)
                    expected = "1" if depth == 1 else None
                    self.assertEqual(env.get("STRATA_Q4_ROUTER_FAST"), expected)
                    self.assertEqual(env.get("STRATA_ROUTE_WIN"), expected)
                    with patch.dict(os.environ, {}, clear=True):
                        hip_env = child_env({**cfg, "backend": "hip"})
                        hip_override = child_env({**cfg, "backend": "hip", "env": {"STRATA_VERIFY_DEVICE_HITS": "0"}})
                    self.assertNotIn("STRATA_Q4_ROUTER_FAST", hip_env)
                    hip_expected = "1" if depth in (1, 2) else None
                    self.assertEqual(hip_env.get("STRATA_ROUTE_WIN"), hip_expected)
                    self.assertEqual(hip_env.get("STRATA_VERIFY_DEVICE_HITS"), "1" if depth == 1 else None)
                    self.assertEqual(hip_override["STRATA_VERIFY_DEVICE_HITS"], "0")
                    if depth:
                        self.assertEqual(args[args.index("--mtp") + 1], str(pack.resolve()))
                        self.assertEqual(args[args.index("--mtp-max-t") + 1], str(depth + 1))
                        self.assertEqual(args[args.index("--mtp-hnorm") + 1], "stream")
                    else:
                        self.assertNotIn("--mtp", args)
            cfg["args"][-1] = "4"
            with self.assertRaisesRegex(ValueError, "0 through 3"):
                validate(cfg, allow_uninstalled=True)
            cfg["args"][-1] = "1"
            cfg["env"] = {"TINYSTRATA_QWEN4_MTP_HEAD_Q4": "1"}
            cfg["env"].update(STRATA_Q4_ROUTER_FAST="0", STRATA_ROUTE_WIN="0")
            self.assertEqual(child_env(cfg)["STRATA_Q4_ROUTER_FAST"], "0")
            self.assertEqual(child_env(cfg)["STRATA_ROUTE_WIN"], "0")
            with self.assertRaisesRegex(ValueError, "requires draft_vocab.bin"):
                validate(cfg, allow_uninstalled=True)
            (pack / "draft_vocab.bin").touch()
            with patch("serve.qwen4_runtime._device", return_value=None):
                args = engine_args(cfg)
            self.assertEqual(args[args.index("--mtp-q4") + 1], "head")
            (pack / "experts.bin").unlink()
            with self.assertRaisesRegex(ValueError, "pack is incomplete"):
                validate(cfg, allow_uninstalled=True)

    def test_fresh_managed_defaults_choose_gpu_vision_and_shortlisted_mtp1(self):
        cfg = fresh_profile_defaults(qwen4_runtime.MODEL, qwen4_runtime.ARCH)
        self.assertEqual(cfg["vision_mode"], "gpu")
        cfg["args"] += ["--model", "main.gguf"]
        self.assertEqual(qwen4_runtime.mtp_depth(cfg), 1)
        self.assertTrue(qwen4_runtime.managed_mtp(cfg))
        self.assertTrue(qwen4_runtime.mtp_q4_head(cfg))
        with patch.dict(os.environ, {}, clear=True):
            flag = "TINYSTRATA_QWEN4_LONG_MTP"
            fused_down = "STRATA_PF_FUSED_IQD"
            cuda = {**cfg, "backend": "cuda"}
            for cuda_profile in (cuda, {k: v for k, v in cuda.items() if k != "backend"}):
                cuda_env = child_env(cuda_profile)
                self.assertEqual(cuda_env[flag], "1")
                self.assertNotIn(fused_down, cuda_env)
                self.assertEqual(child_env({**cuda_profile, "env": {flag: "0"}})[flag], "0")
            with patch.dict(os.environ, {flag: "0"}):
                self.assertEqual(child_env(cuda)[flag], "0")
            self.assertNotIn(flag, child_env({**cuda, "args": cuda["args"] + ["--mtp", "0"]}))
            self.assertNotIn(flag, child_env({**cuda, "model_source": "local"}))
            hip = {**cfg, "backend": "hip"}
            hip_env = child_env(hip)
            self.assertEqual(hip_env[flag], "1")
            self.assertEqual(hip_env[fused_down], "1")
            overrides = child_env({**hip, "env": {flag: "0", fused_down: "0"}})
            self.assertEqual(overrides[flag], "0")
            self.assertEqual(overrides[fused_down], "0")
            self.assertNotIn(fused_down, child_env({**hip, "model_source": "local"}))
        validate(cfg, allow_uninstalled=True)
        with self.assertRaisesRegex(ValueError, "managed Qwen4 MTP pack is missing"):
            qwen4_runtime.mtp_pack(cfg)
        with tempfile.TemporaryDirectory() as folder, patch("serve.qwen4_runtime._device", return_value=None):
            cfg["qwen4_mtp_pack"] = folder
            for name in (*qwen4_runtime.MTP_PACK_FILES, qwen4_runtime.MTP_SHORTLIST):
                (Path(folder) / name).touch()
            args = engine_args(cfg)
            self.assertEqual(args[args.index("--mtp") + 1], str(Path(folder).resolve()))
            self.assertEqual(args[args.index("--mtp-q4") + 1], "head")
            cfg["args"] += ["--mtp", "0"]
            self.assertNotIn("--mtp", engine_args(cfg))

    def test_native_high_is_not_translated_to_xhigh(self):
        svc = object.__new__(Service)
        svc.template_tokens = {}
        svc.model = qwen4_runtime.MODEL
        svc.call_format = "function"
        svc.default_enable_thinking = True
        for level, expected in (("low", "low"), ("medium", "high"), ("high", "high"),
                                ("xhigh", "xhigh"), ("none", None)):
            with self.subTest(level=level):
                req = {"reasoning_effort": level, "messages": [{"role": "user", "content": "test"}]}
                _, _, kwargs = openai_to_messages(req)
                options = svc.template_defaults(kwargs, req)
                self.assertEqual(options.get("reasoning_effort"), expected)
                self.assertEqual(options["enable_thinking"], expected is not None)


if __name__ == "__main__":
    unittest.main()
