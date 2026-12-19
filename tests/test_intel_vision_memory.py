"""CPU-only checks for preflight on Intel integrated GPUs."""
from copy import deepcopy
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import intel_models as models, intel_vision_memory as vm, model_download, vision_memory


GIB = 1 << 30
RESERVE = vm.intel_memory_reserve.ENVIRONMENT_KEY


def profile(model):
    arch = models.MODEL_ARCHES[model]
    cfg = dict(backend="sycl", model_name=model, arch=arch, intel_profile=models.MODEL_PROFILES[model],
               args=["--model", "weights.gguf", "--device", "2"], model_source="local", exe="engine.exe",
               vision_mode="gpu", vision=dict(gpu=True, mmproj="projector.gguf", exe="encoder.exe",
                                              model="weights.gguf", backend="sycl"))
    sizes = {"weights.gguf": model_download.manifest_for_arch(arch, model).size,
             "projector.gguf": model_download.projector_for_arch(arch, model).size}
    if model == models.QWEN4_MODEL:
        cfg.update(qwen4_pack="pack", qwen4_engram="ple.gguf", model_source="managed")
        sizes[vm.model_setup.QWEN4_SYCL_TRUNK] = 16_728_177_792
    return cfg, sizes


class IntelVisionMemoryTests(unittest.TestCase):
    def setUp(self):
        self.cfg, self.sizes = profile(models.CLOVER_MODEL)
        self.report = dict(schema=1, backend="sycl", device_index=2, integrated=True, vendor_id=0x8086,
                           allocation_host_available_bytes=18 * GIB, allocation_gpu_limit_bytes=22 * GIB)
        self.query = self.start(mock.patch.object(vm, "query_runtime_report", return_value=self.report))
        self.log = self.start(mock.patch.object(vm, "print_diagnostic"))
        self.start(mock.patch.object(vm.sys, "platform", "win32"))
        self.start(mock.patch.object(vm.model_setup, "resolve_executable", return_value=Path("engine.exe")))
        self.start(mock.patch.object(Path, "stat", autospec=True, side_effect=self.stat))
        self.start(mock.patch("subprocess.Popen", side_effect=AssertionError("unexpected process")))

    def start(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def stat(self, path):
        if path.name not in self.sizes:
            raise FileNotFoundError(path)
        return SimpleNamespace(st_size=self.sizes[path.name])

    def test_all_pinned_models_at_host_boundary(self):
        for model in models.VISION_MODELS:
            with self.subTest(model=model):
                cfg, self.sizes = profile(model)
                saved = deepcopy(cfg)
                host_floor, _ = vm._floor(cfg)
                reserve = vm.intel_memory_reserve.default_gib(model)
                env = {RESERVE: str(reserve)}
                self.report["allocation_host_available_bytes"] = host_floor + reserve * GIB
                self.assertFalse(vm.should_pause(cfg, env))
                self.report["allocation_host_available_bytes"] -= 1
                self.assertTrue(vm.should_pause(cfg, env))
                self.assertEqual(cfg, saved)
                self.assertEqual(env, {RESERVE: str(reserve)})
        self.assertEqual(self.query.call_count, 2 * len(models.VISION_MODELS))

    def test_refreshes_selected_device_and_obeys_child_reserve(self):
        env = {RESERVE: "4", "ONEAPI_DEVICE_SELECTOR": "level_zero:gpu"}
        self.assertTrue(vm.should_pause(self.cfg, env))
        self.query.assert_called_once_with(Path("engine.exe"), ["--device-info", "--allocation-budget", "--device", "2"],
                                           self.cfg, env, timeout=5)
        self.assertIn(f"usable_host_bytes={14 * GIB}", self.log.call_args.args[0])
        self.assertIn(f"host_floor_bytes={(14785 + 857 + 652) << 20}", self.log.call_args.args[0])
        self.assertFalse(vm.should_pause(self.cfg, {RESERVE.lower(): "1"}))
        self.report["allocation_host_available_bytes"] = 22 * GIB
        self.assertFalse(vm.should_pause(self.cfg, env))
        self.assertEqual(self.query.call_count, 3)
        self.log.assert_called_once()

    def test_preflight_can_restore_images_after_memory_recovers_without_retuning_chunks(self):
        saved = deepcopy(self.cfg)
        self.assertEqual(vision_memory.preflight(self.cfg, gpu_env={}), vision_memory.ImagePause())
        self.report["allocation_host_available_bytes"] = 25 * GIB
        self.assertIsNone(vision_memory.preflight(self.cfg, gpu_env={}))
        self.assertEqual(self.cfg, saved)

    def test_wddm_already_has_headroom_and_is_per_process(self):
        self.report["allocation_host_available_bytes"] = 25 * GIB
        self.report["allocation_gpu_limit_bytes"] = 14785 << 20
        self.assertFalse(vm.should_pause(self.cfg, {}))
        self.report["allocation_gpu_limit_bytes"] -= 1
        self.assertTrue(vm.should_pause(self.cfg, {}))
        self.report["allocation_gpu_limit_bytes"] = -1
        self.assertFalse(vm.should_pause(self.cfg, {}))
        self.report["allocation_host_available_bytes"] = 18 * GIB
        self.assertTrue(vm.should_pause(self.cfg, {}))

    def test_qwen4_counts_only_trunk_and_projector(self):
        cfg, self.sizes = profile(models.QWEN4_MODEL)
        del self.sizes["weights.gguf"]
        self.assertEqual(vm._floor(cfg), ((15669 + 857) << 20, 15669 << 20))
        self.sizes[vm.model_setup.QWEN4_SYCL_TRUNK] += 1
        self.assertFalse(vm.should_pause(cfg, {}))
        self.query.assert_not_called()

    def test_measured_b390_qwen4_floor_is_specific_to_the_tested_launch(self):
        cfg, self.sizes = profile(models.QWEN4_MODEL)
        cfg["qwen4_mtp_pack"] = "pack/mtp"
        self.start(mock.patch.object(Path, "is_file", return_value=True))
        self.report.update(device_id=0xB082, allocation_host_available_bytes=21 * GIB,
                           allocation_gpu_limit_bytes=19 * GIB)
        env = {RESERVE: "1"}
        self.assertFalse(vm.should_pause(cfg, env))
        self.report["allocation_host_available_bytes"] -= 1
        self.assertTrue(vm.should_pause(cfg, env))
        for value in ("512", "1024", "2048", "4096"):
            self.assertTrue(vm.should_pause({**cfg, "args": cfg["args"] + ["--chunk", value]}, env))
        for flag, value in (("--max-context", "8192"), ("--mtp", "0")):
            self.assertFalse(vm.should_pause({**cfg, "args": cfg["args"] + [flag, value]}, env))
        self.assertFalse(vm.should_pause({**cfg, "vision": {**cfg["vision"], "max_tokens": 1024}}, env))
        self.report["device_id"] = 123
        self.assertFalse(vm.should_pause(cfg, env))

    def test_unrelated_and_unknown_assets_do_not_launch_probe(self):
        for change in (dict(backend="cuda"), dict(vision_mode="cpu"), dict(vision=None),
                       dict(vision={"gpu": False}), dict(model_name="unknown"),
                       dict(model_name=models.LFM_MODEL, arch="lfm2moe")):
            self.assertFalse(vm.should_pause({**self.cfg, **change}, {}))
        with mock.patch.object(vm.sys, "platform", "linux"):
            self.assertFalse(vm.should_pause(self.cfg, {}))
        self.sizes["weights.gguf"] -= 1
        self.assertFalse(vm.should_pause(self.cfg, {}))
        self.sizes["weights.gguf"] += 1
        self.sizes["projector.gguf"] -= 1
        self.assertFalse(vm.should_pause(self.cfg, {}))
        del self.sizes["projector.gguf"]
        self.assertFalse(vm.should_pause(self.cfg, {}))
        self.query.assert_not_called()

    def test_unknown_budgets_and_unrelated_devices_defer_to_startup(self):
        for change in (dict(schema=2), dict(schema=True), dict(backend="hip"), dict(device_index=0), dict(integrated=False),
                       dict(vendor_id=0x10de), dict(allocation_host_available_bytes=True),
                       dict(allocation_gpu_limit_bytes=-2), dict(allocation_host_available_bytes=None)):
            self.query.return_value = {**self.report, **change}
            self.assertFalse(vm.should_pause(self.cfg, {}))
        for error in (subprocess.TimeoutExpired("probe", 5), OSError(), ValueError()):
            self.query.side_effect = error
            self.assertFalse(vm.should_pause(self.cfg, {}))
        self.log.assert_not_called()


if __name__ == "__main__":
    unittest.main()
