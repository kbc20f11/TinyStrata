"""Runtime policy regressions for the managed Qwen4 adapter."""
from pathlib import Path
import os
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from serve import qwen4_runtime
from serve.frontend import openai_to_messages
from serve.model_profiles import fresh_profile_defaults
from serve.server import Service, child_env, engine_args
from serve.tinyconfig import validate


class Qwen4RuntimeTest(unittest.TestCase):
    def config(self):
        cfg = fresh_profile_defaults(qwen4_runtime.MODEL, qwen4_runtime.ARCH)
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
            for name in ("prepare_qwen4.py", "iq_pack.py"):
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

    def test_optional_mtp_uses_qwen4_pack_and_keeps_the_no_draft_default(self):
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
