import copy
import hashlib
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from serve import config
from serve.intel_backend import configure_backend, engine_args
from serve.intel_gemma_mtp import (ASSISTANT, CONTRACT, POLICY, bind, configured, explicit,
                                   policy, resolution, validate_actual, verify_assistant)
from serve.intel_models import GEMMA_MODEL, GEMMA_MTP_CONTRACT, MODEL_CONTRACTS, VISION_MODEL_CONTRACTS


def native_contract(version=3):
    contract = {1: MODEL_CONTRACTS[GEMMA_MODEL], 2: VISION_MODEL_CONTRACTS[GEMMA_MODEL],
                3: GEMMA_MTP_CONTRACT}[version]
    return {"backend": "sycl", "experimental": True, "model_families": [], "serve": True,
            "capabilities_schema": 1, "kv_types": ["int8"], "mtp": version == 3,
            "experimental_mtp_max_depth": 3 if version == 3 else 0,
            "assistant": version == 3, "target_only": version != 3,
            "images": version >= 2, "image_protocol": "geni_sve1", "vision_contract_version": 1,
            "context_auto": True, "max_context": 262144,
            "experimental_models": [GEMMA_MODEL], "experimental_profiles": {"b390-gemma4": 1},
            "experimental_model_contracts": {GEMMA_MODEL: copy.deepcopy(contract)},
            "build": {"mkl": True, "int8_xmx": False, "aot_target": "intel_gpu_ptl_h"},
            "weight_types": {"scalar": [0, 2, 14], "dp4a": [], "int8_xmx": []}}


class GemmaMtpPolicyTests(unittest.TestCase):
    def cfg(self):
        return {"backend": "sycl", "model_name": GEMMA_MODEL, "arch": "gemma4",
                "intel_profile": "b390-gemma4", "vision_mode": "no",
                "exe": str(Path(tempfile.gettempdir()) / ("sycl-" + "a" * 32) / "tinystrata-intel.exe"),
                "args": ["--mtp", "0"], "sampling": {"temperature": 1}, "api_key": "preserved"}

    def test_legacy_managed_zero_migrates_but_new_explicit_zero_survives(self):
        cfg = self.cfg()
        self.assertEqual(policy(cfg)["mode"], "auto")
        self.assertEqual(policy(explicit(cfg, 0)), {"version": 1, "mode": "explicit", "depth": 0})
        cfg["exe"] = str(Path(tempfile.gettempdir()) / "custom.exe")
        self.assertEqual(policy(cfg)["mode"], "explicit")

    def test_invalid_policy_and_depth_fail_closed(self):
        for saved in ([], {}, {"version": True, "mode": "auto"}, {"version": 1, "mode": "explicit", "depth": 4}):
            cfg = self.cfg()
            cfg[POLICY] = saved
            with self.assertRaises(ValueError):
                policy(cfg)
        for value in (-1, 4, True, 1.5):
            with self.assertRaises(ValueError):
                explicit(self.cfg(), value)

    def test_config_api_zero_is_persistent_even_when_numeric_value_unchanged(self):
        cfg = self.cfg()
        new, changed = config.apply(cfg, {"mtp": 0})
        self.assertIn("mtp", changed)
        self.assertEqual(policy(new)["mode"], "explicit")
        self.assertNotIn(POLICY, cfg)
        self.assertEqual(new["sampling"], cfg["sampling"])
        self.assertEqual(new["api_key"], cfg["api_key"])

    def test_explicit_depth_can_resolve_to_zero_during_assistant_admission(self):
        cfg = self.cfg()
        cfg["args"] += ["--model", "pinned-gemma-model.gguf"]
        cfg, _ = config.apply(cfg, {"mtp": 3})
        launch = engine_args(cfg)
        self.assertEqual(launch[launch.index("--mtp") + 1], "0")
        self.assertEqual(policy(cfg)["depth"], 3)

    def test_reset_explicit_depth_restores_auto_policy(self):
        cfg, _ = config.apply(self.cfg(), {"mtp": 3})
        cfg, changed = config.apply(cfg, {"mtp": None})
        self.assertEqual(changed, ["mtp"])
        self.assertEqual(policy(cfg)["mode"], "auto")
        self.assertNotIn("--mtp", cfg["args"])

    def test_pin_identity_and_runtime_binding_determine_resolved_depth(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "assistant.gguf"
            target.write_bytes(b"independent pinned fixture")
            artifact = SimpleNamespace(filename=target.name, size=target.stat().st_size,
                                       sha256=hashlib.sha256(target.read_bytes()).hexdigest())
            cfg = self.cfg()
            cfg["download_dir"] = folder
            cfg[POLICY] = {"version": 1, "mode": "auto"}
            cfg[CONTRACT] = {"version": 3, "model": GEMMA_MODEL, "executable": str(Path(cfg["exe"]).resolve()), "sha256": "b" * 64}
            original = copy.deepcopy(cfg)
            with patch("serve.model_download.FIXED_GEMMA4_ASSISTANT", artifact):
                evidence, reason = verify_assistant(cfg)
                self.assertEqual(reason, "none")
                cfg[ASSISTANT] = evidence
                self.assertEqual(resolution(cfg)["resolved_mtp"], 3)
                args = engine_args(configure_backend(cfg), allow_uninstalled=True)
                self.assertEqual(args[args.index("--mtp") + 1], "3")
                self.assertEqual(args[args.index("--draft-model") + 1], str(target))
                zero = explicit(cfg, 0)
                self.assertEqual(resolution(zero)["resolved_mtp"], 0)
                target.write_bytes(b"changed pin with same size")
                changed = target.stat()
                os.utime(target, ns=(changed.st_atime_ns, evidence['identity'][3] + 1_000_000_000))
                self.assertEqual(resolution(cfg)["resolved_mtp"], 0)
                self.assertIsNone(verify_assistant(cfg)[0])
            self.assertEqual(original["args"], ["--mtp", "0"])

    def test_native_fallback_is_explicit_and_actual_not_assumed(self):
        for depth in (1, 2, 3):
            validate_actual({"requested_mtp": depth, "mtp": depth, "assistant": 1, "mtp_fallback": "none"}, depth)
            for reason in ("assistant_missing", "uma_budget"):
                validate_actual({"requested_mtp": depth, "mtp": 0, "assistant": 0, "mtp_fallback": reason}, depth)
        validate_actual({"requested_mtp": 0, "mtp": 0, "assistant": 0, "mtp_fallback": "none"}, 0)
        for info in ({"requested_mtp": 3, "mtp": 0, "assistant": 0, "mtp_fallback": "none"},
                     {"requested_mtp": 3, "mtp": 3, "assistant": 0, "mtp_fallback": "none"},
                     {"requested_mtp": 2, "mtp": 2, "assistant": 1, "mtp_fallback": "none"}):
            with self.assertRaises(ValueError):
                validate_actual(info, 3)

    def test_old_contracts_remain_target_only_and_v3_is_exact(self):
        from serve.intel_capabilities import supports_gemma_mtp, validate_capabilities, IntelCapabilityError
        for version in (1, 2, 3):
            report = native_contract(version)
            if version == 1:
                report.pop('image_protocol'); report.pop('vision_contract_version')
            validate_capabilities(report, model=GEMMA_MODEL, profile='b390-gemma4')
            self.assertEqual(supports_gemma_mtp(report), version == 3)
        for key, value in (("assistant", False), ("target_only", True), ("mtp", False), ("experimental_mtp_max_depth", 0)):
            report = native_contract()
            report[key] = value
            with self.subTest(key=key), self.assertRaises(IntelCapabilityError):
                validate_capabilities(report, model=GEMMA_MODEL)

    def test_configure_assistant_verifies_pin_and_preserves_explicit_disable(self):
        from serve.model_setup import configure_assistant
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "assistant.gguf"
            target.write_bytes(b"independent pinned fixture")
            artifact = SimpleNamespace(filename=target.name, size=target.stat().st_size,
                                       sha256=hashlib.sha256(target.read_bytes()).hexdigest())
            cfg = self.cfg()
            cfg['download_dir'] = folder
            proof = SimpleNamespace(report=native_contract(), executable=str(Path(cfg['exe']).resolve()), sha256='b' * 64)
            with patch('serve.model_setup.validate_intel_executable', return_value=proof), \
                    patch('serve.model_download.FIXED_GEMMA4_ASSISTANT', artifact):
                new = configure_assistant(cfg)
                self.assertEqual(resolution(new)['resolved_mtp'], 3)
                self.assertEqual(config.value_of(new, 'mtp'), 3)
                zero, _ = config.apply(new, {'mtp': 0})
                self.assertEqual(resolution(configure_assistant(zero))['resolved_mtp'], 0)
                target.unlink()
                missing = configure_assistant(new)
                self.assertEqual(resolution(missing)['requested_mtp'], 3)
                self.assertEqual(resolution(missing)['resolved_mtp'], 0)
                self.assertTrue(missing['assistant_download_required'])
                self.assertEqual(missing['sampling'], cfg['sampling'])
                self.assertEqual(missing['api_key'], cfg['api_key'])

    def test_benchmark_override_is_isolated_and_records_explicit_zero(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('gemma_mtp_benchmark_test', Path(__file__).parents[1] / 'benchmark/run.py')
        bench = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bench)
        cfg = self.cfg()
        for depth in (0, 1, 2, 3):
            new = bench.intel_gemma_override(cfg, depth)
            self.assertEqual(config.value_of(new, 'mtp'), depth)
            self.assertEqual(policy(new), {'version': 1, 'mode': 'explicit', 'depth': depth})
            self.assertEqual(cfg['args'], ['--mtp', '0'])
        with self.assertRaises(ValueError):
            bench.intel_gemma_override({**cfg, 'backend': 'cuda'}, 0)

    def test_fresh_profile_marks_its_injected_zero_as_auto(self):
        from serve.model_profiles import ModelProfiles
        profiles = ModelProfiles.__new__(ModelProfiles)
        profiles._intel = True
        profiles._generic_intel = False
        profiles._hardware = {}
        profiles._runtime_model = 'qwen3.6-35b-a3b'
        profiles._engine = None
        cfg = profiles._defaults(GEMMA_MODEL, 'gemma4')
        self.assertEqual(policy(cfg), {'version': 1, 'mode': 'auto'})
        self.assertEqual(resolution(cfg)['resolved_mtp'], 0)

    def test_explicit_positive_depth_rejects_old_executable_before_engine_launch(self):
        from serve.model_setup import validate_intel_executable
        with tempfile.TemporaryDirectory() as folder:
            exe = Path(folder) / 'engine.exe'
            exe.write_bytes(b'CPU probe boundary only')
            cfg = self.cfg()
            cfg['exe'] = str(exe)
            cfg['args'] = ['--mtp', '3']
            cfg = explicit(cfg, 3)
            proof = SimpleNamespace(report=native_contract(2), executable=str(exe), sha256='b' * 64, legacy=False)
            with patch('serve.intel_capabilities.probe_capabilities', return_value=proof):
                with self.assertRaisesRegex(ValueError, 'does not declare Gemma assistant'):
                    validate_intel_executable(cfg)

    def test_v3_text_bootstrap_requests_the_assistant_but_old_runtime_does_not(self):
        from serve import server
        with tempfile.TemporaryDirectory() as folder:
            cfg = self.cfg()
            cfg['download_dir'] = folder
            proof = SimpleNamespace(report=native_contract(), executable=str(Path(cfg['exe']).resolve()), sha256='b' * 64)
            cfg = bind(cfg, proof)
            svc = SimpleNamespace(downloads=None)
            manager = SimpleNamespace()
            with patch('serve.model_setup.validate_intel_executable', return_value=proof), \
                    patch('serve.model_download.FixedModelBundleDownloader', return_value=manager) as bundle:
                self.assertIs(server.configure_model_downloads(svc, cfg, Path(folder) / 'config.json'), manager)
                manifests = bundle.call_args.kwargs['_manifests']
                from serve.model_download import FIXED_GEMMA4_ASSISTANT
                self.assertEqual(manifests[1], FIXED_GEMMA4_ASSISTANT)
            cfg.pop(CONTRACT)
            with patch('serve.model_setup.validate_intel_executable', return_value=proof), \
                    patch('serve.model_download.FixedModelDownloader', return_value=manager) as target:
                self.assertIs(server.configure_model_downloads(svc, cfg, Path(folder) / 'config.json'), manager)
                self.assertTrue(target.called)


if __name__ == "__main__":
    unittest.main()
