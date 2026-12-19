"""Intel launch policy and state preservation; no model/GPU process runs."""
from copy import deepcopy
import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import run as launcher
from serve import backend, config, intel_backend, model_setup, tinyconfig


class IntelLaunch(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="tinystrata-intel-launch-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.runtime = self.root / "runtime"
        self.primary = self.runtime / ".tinystrata/config.json"
        self.primary.parent.mkdir(parents=True)
        self.original = {"backend": "cuda", "arch": "qwen35moe", "api_key": "fixture-private-key",
                         "args": ["--kv-type", "fp8"], "sampling": {"temperature": .7}}
        self.primary.write_text(json.dumps(self.original), encoding="utf-8")
        self.original_bytes = self.primary.read_bytes()
        for target in (patch.object(launcher, "RUNTIME", self.runtime),
                       patch.object(launcher, "ROOT", self.root),
                       patch.object(model_setup, "resolve_executable", return_value=None)):
            target.start()
            self.addCleanup(target.stop)

    def prepare(self, **overrides):
        values = dict(model_family="qwen36", config=None, model=None, exe=None, backend="sycl",
                      intel_profile="b390-qwen36", kv_type=None, lib_dir=None, port=None, host=None,
                      api_key=None, gpu=None, configure_only=True)
        values.update(overrides)
        with contextlib.redirect_stdout(io.StringIO()):
            return launcher.prepare(SimpleNamespace(**values))

    def test_separate_config_port_log_and_physical_pool_policy(self):
        cfg, path = self.prepare()
        self.assertEqual(path, self.primary.with_name("config-sycl.json"))
        self.assertEqual(cfg["port"], 18085)
        self.assertEqual(Path(cfg["log"]).name, "engine-intel.log")
        self.assertEqual(cfg["vision_mode"], "no")
        self.assertEqual(config.value_of(cfg, "kv_type"), "auto")
        self.assertIsNone(intel_backend.context_tokens(cfg))
        self.assertEqual(self.primary.read_bytes(), self.original_bytes)
        self.assertTrue(cfg["model_bootstrap"])

    def test_explicit_mtp_zero_survives_profile_defaults_and_restart(self):
        cfg, path = self.prepare(mtp=0)
        native = intel_backend.engine_args(cfg, allow_uninstalled=True)
        self.assertEqual(config.value_of(cfg, "mtp"), 0)
        self.assertNotIn("--mtp-stochastic", native)
        self.assertNotIn("--draft-vocab", native)
        restarted, _ = self.prepare(config=path, backend="auto", intel_profile=None)
        self.assertEqual(config.value_of(restarted, "mtp"), 0)

    def test_qwen4_needs_its_runtime_and_creates_a_model_free_profile_after_validation(self):
        profile = self.primary.with_name("config-qwen4-sycl.json")
        with self.assertRaisesRegex(ValueError, "dedicated native SYCL engine"):
            self.prepare(model_family="qwen4", intel_profile=None)
        self.assertFalse(profile.exists())
        with patch("serve.qwen4_runtime.runtime_available", return_value=True):
            cfg, path = self.prepare(model_family="qwen4", intel_profile=None)
        self.assertEqual(path, profile)
        self.assertEqual(cfg["intel_profile"], intel_backend.QWEN4_PROFILE)
        self.assertEqual(cfg["vision_mode"], "gpu")
        self.assertEqual(cfg["reasoning_effort"], "high")
        self.assertTrue(cfg["model_bootstrap"])
        self.assertEqual(config.value_of(cfg, "mtp"), 1)
        native = intel_backend.engine_args(cfg, allow_uninstalled=True)
        self.assertEqual(native[native.index("--prefill") + 1], "1024")
        self.assertEqual(native[native.index("--short-read") + 1], "32")
        self.assertEqual(self.primary.read_bytes(), self.original_bytes)

        with self.assertRaisesRegex(ValueError, "1024"):
            config.apply(cfg, {"chunk": 512})
        explicit, _ = config.apply(cfg, {"chunk": 4096})
        native = intel_backend.engine_args(explicit, allow_uninstalled=True)
        self.assertEqual(native[native.index("--prefill") + 1], "4096")

    def test_qwen4_mtp_position_override_preserves_legacy_argv(self):
        with patch("serve.qwen4_runtime.runtime_available", return_value=True):
            cfg, _ = self.prepare(model_family="qwen4", intel_profile=None)
        with patch("serve.qwen4_runtime.mtp_pack", return_value=self.root / "mtp"):
            default = intel_backend.engine_args(cfg, allow_uninstalled=True)
            self.assertNotIn("--qwen4-mtp-max-position", default)
            self.assertEqual(default[default.index("--mtp-window") + 1], "2048")
            for limit in ("2048", "4096", "8192", "16384", "32768"):
                with self.subTest(limit=limit):
                    cfg["env"] = {"TINYSTRATA_QWEN4_MTP_MAX_POSITION": limit}
                    command = intel_backend.engine_args(cfg, allow_uninstalled=True)
                    self.assertEqual(command, default)
                    env = intel_backend.runtime_environment(cfg, inherited={})
                    self.assertEqual(env["TINYSTRATA_QWEN4_MTP_MAX_POSITION"], limit)
            for invalid in ("8000", "0", "65536", "8192.0"):
                with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "position limit"):
                    cfg["env"] = {"TINYSTRATA_QWEN4_MTP_MAX_POSITION": invalid}
                    intel_backend.engine_args(cfg, allow_uninstalled=True)

    def test_explicit_other_config_cannot_overwrite_cuda_or_keys(self):
        with self.assertRaisesRegex(ValueError, "separate Intel"):
            self.prepare(config=self.primary)
        self.assertEqual(self.primary.read_bytes(), self.original_bytes)

    def test_wrong_family_profile_rejects_before_save(self):
        for family in ("gemma4", "lfm2", "clover"):
            with self.subTest(family=family), self.assertRaisesRegex(ValueError, "match its pinned model"):
                self.prepare(model_family=family)
            self.assertFalse(self.primary.with_name("config-sycl.json").exists())
        self.assertEqual(self.primary.read_bytes(), self.original_bytes)

    def test_new_text_only_families_use_separate_configs_without_assistant_or_projector(self):
        cases = (("gemma4", intel_backend.GEMMA_MODEL, "config-gemma4-sycl.json"),
                 ("lfm2", intel_backend.LFM_MODEL, "config-lfm2-sycl.json"),
                 ("clover", intel_backend.CLOVER_MODEL, "config-clover-sycl.json"))
        for family, model, filename in cases:
            cfg, path = self.prepare(model_family=family, intel_profile=intel_backend.MODEL_PROFILES[model])
            self.assertEqual(path.name, filename)
            self.assertEqual(cfg["model_name"], model)
            self.assertEqual(config.value_of(cfg, "mtp"), 0)
            self.assertEqual(cfg["vision_mode"], "no")
            self.assertNotIn("vision", cfg)
            self.assertNotIn("draft_model", cfg)
            self.assertNotIn("--draft-model", cfg["args"])
            self.assertTrue(cfg["model_bootstrap"])
        self.assertEqual(self.primary.read_bytes(), self.original_bytes)

    def test_tiel_uses_model_specific_config_sampling_and_profile(self):
        cfg, path = self.prepare(model_family="tiel", intel_profile="b390-tiel-coder")
        self.assertEqual(path, self.primary.with_name("config-tiel-coder-sycl.json"))
        self.assertEqual(cfg["model_name"], "tiel-coder-35b-a3b")
        self.assertEqual(cfg["sampling"]["presence_penalty"], 0)
        self.assertEqual(cfg["intel_profile"], "b390-tiel-coder")
        self.assertEqual(Path(cfg["log"]).name, "engine-intel-tiel.log")
        native = intel_backend.engine_args(cfg, allow_uninstalled=True)
        self.assertIn("--experimental-tiel", native)
        self.assertEqual(self.primary.read_bytes(), self.original_bytes)
        self.assertFalse(self.primary.with_name("config-sycl.json").exists())

    def test_unsupported_context_image_mode_or_placement_do_not_publish(self):
        for options in ({"max_context": 262145}, {"vision": "unsupported"}, {"expert_vram": 4}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.prepare(**options)
            self.assertFalse(self.primary.with_name("config-sycl.json").exists())

    def test_supported_image_modes_prepare_without_claiming_unverified_image_assets(self):
        for family, model in (("qwen36", intel_backend.QWEN_MODEL), ("tiel", intel_backend.TIEL_MODEL),
                              ("gemma4", intel_backend.GEMMA_MODEL), ("clover", intel_backend.CLOVER_MODEL)):
            for mode in ("gpu", "cpu"):
                with self.subTest(family=family, mode=mode):
                    cfg, path = self.prepare(model_family=family, intel_profile=intel_backend.MODEL_PROFILES[model],
                                             vision=mode)
                    self.assertEqual(cfg["vision_mode"], mode)
                    self.assertEqual(config.load(path)["vision_mode"], mode)
                    self.assertTrue(cfg["model_bootstrap"])
                    self.assertNotIn("vision", cfg)
                    self.assertNotIn("intel_vision_contract", cfg)
                    self.assertNotIn("--vision", intel_backend.engine_args(cfg, allow_uninstalled=True))
                    self.assertEqual(self.primary.read_bytes(), self.original_bytes)

    def test_text_only_lfm_still_rejects_image_preparation_before_save(self):
        for mode in ("gpu", "cpu"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "text-only"):
                self.prepare(model_family="lfm2", intel_profile=intel_backend.MODEL_PROFILES[intel_backend.LFM_MODEL],
                             vision=mode)
            self.assertFalse(self.primary.with_name("config-lfm2-sycl.json").exists())

    def test_saved_generation_auth_and_arbitrary_user_state_survive(self):
        cfg, path = self.prepare()
        cfg.update(api_key="private-fixture-key", sampling={"temperature": .7, "top_k": 9},
                   enable_thinking=False, max_tokens=777, private_state={"history": ["kept"]})
        config.save(path, cfg)
        wanted = deepcopy(cfg)
        actual, _ = self.prepare(config=path, backend="auto", intel_profile=None)
        for key in ("api_key", "enable_thinking", "max_tokens", "private_state"):
            self.assertEqual(actual[key], wanted[key])
        for key, value in wanted["sampling"].items():
            self.assertEqual(actual["sampling"][key], value)
        self.assertEqual(self.primary.read_bytes(), self.original_bytes)

    def test_legacy_saved_alias_keeps_canonical_intel_log_selection(self):
        cfg, path = self.prepare()
        cfg["model_name"] = "qwen36"
        config.save(path, cfg)
        actual, _ = self.prepare(config=path, backend="auto", intel_profile=None)
        self.assertEqual(Path(actual["log"]).name, "engine-intel.log")
        self.assertEqual(self.primary.read_bytes(), self.original_bytes)

    def test_migration_does_not_erase_unsupported_intel_options(self):
        cfg = {"backend": "sycl", "arch": "qwen35moe", "args": ["--expert-vram", "4"]}
        migrated, _ = tinyconfig.migrate_settings(cfg)
        self.assertEqual(migrated["args"], cfg["args"])
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            tinyconfig.validate(migrated, allow_uninstalled=True)

    def test_actual_gguf_identity_rejects_wrong_model_before_tokenizer_or_config_writes(self):
        model = self.root / "aliased-qwen.gguf"
        model.write_bytes(b"fixture; not a real model")
        cfg = {"backend": "sycl", "arch": "qwen35moe", "model_name": "qwen3.6-35b-a3b",
               "vision_mode": "no", "args": ["--model", str(model)]}
        with patch.object(model_setup, "model_architecture", return_value="qwen35moe"), \
             patch("serve.gguf_reader.GGUFFile", return_value=SimpleNamespace(metadata={"general.name": "Tiel Coder"})), \
             patch.object(model_setup, "_extract_tokenizer") as extract:
            with self.assertRaisesRegex(ValueError, "identity does not match"):
                model_setup.prepare_installed_model(cfg, self.root / "new.json", model)
            extract.assert_not_called()
        self.assertFalse((self.root / "new.json").exists())

    def test_native_metadata_recognizes_static_cuda_without_launching_engines(self):
        # Windows Qwen4 links cudart statically and cannot handle --capabilities.
        for index, (section, imports, expected) in enumerate((
                (b".nv_fatb", b"", "cuda"),
                (b".nvFatBi", b"", "cuda"),
                (b".rdata", b"cublas64_13.dll", "cuda"),
                (b".rdata", b"cublasLt64_13.dll", "cuda"),
                (b".rdata", b"cudart64_12.dll", "cuda"),
                (b".rdata", b"amdhip64_7.dll", "hip"))):
            with self.subTest(section=section, imports=imports):
                exe = self.root / f"engine-{index}.exe"
                data = bytearray(512)
                data[:2] = b"MZ"
                data[60:64] = (128).to_bytes(4, "little")
                data[128:132] = b"PE\0\0"
                data[134:136] = (2).to_bytes(2, "little")
                data[148:150] = (240).to_bytes(2, "little")
                data[432:440] = section.ljust(8, b"\0")
                exe.write_bytes(data + imports + b"\0")
                with patch.object(backend.subprocess, "run") as probe:
                    self.assertEqual(backend.executable_backend(exe), expected)
                    probe.assert_not_called()

    def test_native_metadata_recognizes_sycl_without_hardware_detection(self):
        exe = self.root / "native.exe"
        data = bytearray(256)
        data[:2] = b"MZ"
        data[60:64] = (128).to_bytes(4, "little")
        data[128:132] = b"PE\0\0"
        exe.write_bytes(data)
        result = SimpleNamespace(returncode=0, stdout=json.dumps({"backend": "sycl", "experimental": True}))
        with patch.object(backend.subprocess, "run", return_value=result) as metadata:
            self.assertEqual(backend.executable_backend(exe), "sycl")
        self.assertEqual(metadata.call_args.args[0], [str(exe), "--capabilities"])

    def test_missing_compiled_xmx_rejects_before_config_publication(self):
        exe = self.root / "native.exe"
        exe.write_bytes(b"fixture; never executed")
        report = {"backend": "sycl", "experimental": True, "model_families": [], "images": False,
                  "serve": True, "mtp": True, "kv_types": ["fp32", "int8"],
                  "context_auto": True, "max_context": 262144,
                  "experimental_mtp_max_depth": 7, "capabilities_schema": 1,
                  "experimental_models": ["qwen3.6-35b-a3b"], "experimental_profiles": {"generic": 1},
                  "build": {"mkl": True, "int8_xmx": False, "aot_target": ""},
                  "weight_types": {"scalar": [0, 8, 10, 11, 14, 21, 22, 23, 30],
                                   "dp4a": [8, 10, 11, 14, 21, 22, 23], "int8_xmx": []}}
        proof = SimpleNamespace(legacy=False, report=report)
        with patch.object(backend, "executable_backend", return_value="sycl"), \
             patch("serve.intel_capabilities.probe_capabilities", return_value=proof):
            with self.assertRaisesRegex(ValueError, "b390-qwen36"):
                self.prepare(exe=exe)
        self.assertFalse(self.primary.with_name("config-sycl.json").exists())
        self.assertEqual(self.primary.read_bytes(), self.original_bytes)

    def test_metadata_gate_keeps_uninstalled_bootstrap_without_starting_probe(self):
        cfg = {"backend": "sycl", "exe": str(self.root / "not-built.exe")}
        with patch("serve.intel_capabilities.probe_capabilities") as probe:
            self.assertIsNone(model_setup.validate_intel_executable(cfg))
            self.assertIsNone(model_setup.validate_intel_executable({"backend": "cuda"}))
        probe.assert_not_called()

    def test_explicit_legacy_qwen_compatibility_does_not_change_saved_config(self):
        exe = self.root / "legacy.exe"
        exe.write_bytes(b"fixture; never executed")
        cfg = {"backend": "sycl", "exe": str(exe), "intel_profile": "b390-qwen36", "args": ["--max-context", "32768"]}
        saved = deepcopy(cfg)
        report = {"backend": "sycl", "experimental": True, "model_families": [], "images": False,
                  "serve": True, "mtp": True, "kv_types": ["fp32", "int8"], "experimental_mtp_max_depth": 7}
        proof = SimpleNamespace(legacy=True, report=report)
        with patch("serve.intel_capabilities.probe_capabilities", return_value=proof):
            self.assertIs(model_setup.validate_intel_executable(cfg), proof)
            with self.assertRaisesRegex(ValueError, "Legacy Intel"):
                model_setup.validate_intel_executable(cfg, allow_legacy=False)
        self.assertEqual(cfg, saved)


if __name__ == "__main__":
    unittest.main()
