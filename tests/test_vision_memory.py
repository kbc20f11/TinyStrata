"""Preload VRAM estimates must not start a process or trust ambiguous devices."""
from contextlib import redirect_stdout
import ctypes
from io import BytesIO, TextIOWrapper
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import vision_memory as vm
from serve import server, windows_amd_telemetry

MIB = 1 << 20


class VisionMemoryTests(unittest.TestCase):
    hip_env = {"HIP_VISIBLE_DEVICES": "1", vm.FINGERPRINT_ENV: "runtime-a"}
    hip_card = dict(index=0, integrated=False, node_mask=1, luid="00000000:0000f1b7", mem_total=16304 * MIB)
    discrete = dict(vendor_id=0x1002, flags=0, luid=hip_card["luid"], mem_total=16191 * MIB)
    apu = dict(vendor_id=0x1002, flags=0, luid="00000000:00010d36", mem_total=2021 * MIB)

    def setUp(self):
        masks = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")
        env = mock.patch.dict(os.environ, {name: "0" for name in masks})
        env.start()
        self.addCleanup(env.stop)
        process = mock.patch("subprocess.Popen", side_effect=AssertionError("unexpected subprocess"))
        process.start()
        self.addCleanup(process.stop)

    def test_cuda_uses_fresh_driver_free_bytes_and_releases_each_handle(self):
        mem_type = vm.telemetry._Nvml.Mem
        count, free = 1, 6679 * MIB + 5

        def devices(ptr):
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint))[0] = count
            return 0

        def memory(dev, ptr):
            m = ctypes.cast(ptr, ctypes.POINTER(mem_type)).contents
            m.total, m.free = 24576 * MIB, free
            return 0

        with mock.patch.object(vm.telemetry, "_Nvml") as nvml:
            card = nvml.return_value
            card.Mem = mem_type
            card.lib.nvmlDeviceGetCount_v2.side_effect = devices
            card.lib.nvmlDeviceGetMemoryInfo.side_effect = memory
            self.assertEqual(vm.free_vram_mib({"gpu": "0"}), 6679)
            free = 0
            self.assertEqual(vm.free_vram_mib({"backend": "cuda"}), 0)
            free = 25000 * MIB
            self.assertIsNone(vm.free_vram_mib({}))
            card.lib.nvmlDeviceGetMemoryInfo.side_effect = OSError("driver unavailable")
            self.assertIsNone(vm.free_vram_mib({}))
            count = 2
            self.assertIsNone(vm.free_vram_mib({"gpu": 0}))
            self.assertEqual(card.lib.nvmlDeviceGetMemoryInfo.call_count, 4)
            self.assertEqual(card.lib.nvmlShutdown.call_count, 5)
            card.ok.return_value = False
            self.assertIsNone(vm.free_vram_mib({}))
            self.assertEqual(card.lib.nvmlShutdown.call_count, 5)

    def test_rejects_unknown_or_masked_selections_before_reading(self):
        with mock.patch.object(vm, "_cuda_free_mib") as cuda, mock.patch.object(vm, "_hip_free_mib") as hip:
            for cfg in ({"backend": "sycl"}, {"backend": "unknown"}, {"gpu": "0,1"}, {"gpu": 1},
                        {"vision": {"cuda_device": 1}}, {"env": {"CUDA_VISIBLE_DEVICES": "GPU-abc"}},
                        {"backend": "hip", "hip_ordinal": 1},
                        {"backend": "hip", "env": {"HIP_VISIBLE_DEVICES": "1"}},
                        {"backend": "hip", "env": {"ROCR_VISIBLE_DEVICES": ""}}):
                with self.subTest(cfg=cfg):
                    self.assertIsNone(vm.free_vram_mib(cfg))
            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "1"}):
                self.assertIsNone(vm.free_vram_mib({}))
            cuda.assert_not_called()
            hip.assert_not_called()

    def test_windows_hip_uses_only_dedicated_usage_on_one_amd_adapter(self):
        cfg = {"backend": "hip", "hip_ordinal": 0}
        amd = {"luid": "00000000:01234567", "vendor_id": 0x1002, "flags": 0,
               "mem_total": 16384 * MIB, "shared": 32768 * MIB}
        with mock.patch.object(vm.os, "name", "nt"), mock.patch.object(vm, "dxgi_adapters") as adapters, \
                mock.patch.object(vm, "AdapterMemoryUsage") as usage:
            adapters.return_value = [dict(amd, vendor_id=0x8086), amd]
            counter = usage.return_value
            counter.read.side_effect = [10240 * MIB + 1, None, -1, 20000 * MIB, OSError("PDH error")]
            self.assertEqual(vm.free_vram_mib(cfg), 6143)
            usage.assert_called_once_with(amd["luid"], 1)
            for _ in range(4):
                self.assertIsNone(vm.free_vram_mib(cfg))
            self.assertEqual(counter.close.call_count, 5)
            adapters.return_value = [amd, dict(amd, mem_total=512 * MIB, luid="00000000:12345678")]
            self.assertIsNone(vm.free_vram_mib(cfg))
            adapters.return_value = []
            self.assertIsNone(vm.free_vram_mib(cfg))
            self.assertEqual(usage.call_count, 5)

    def test_windows_hip_uses_matching_luid_and_fresh_dedicated_usage_for_each_load(self):
        hip = vm.selected_hip_adapter(self.hip_env, [self.hip_card])
        cfg = dict(backend="hip", hip_ordinal=1, arch="qwen4exp", model_source="managed", args=["--mtp", "1"])
        with mock.patch.object(vm.os, "name", "nt"), mock.patch.object(vm, "dxgi_adapters") as adapters, \
                mock.patch.object(vm, "AdapterMemoryUsage") as usage, mock.patch.dict(os.environ):
            os.environ.pop("STRATA_MTP_KEEP", None)
            adapters.side_effect = [[self.discrete, self.apu], [self.apu, self.discrete], [self.discrete, self.apu]]
            usage.return_value.read.side_effect = [(16191 - free) * MIB for free in (6143, 6144, 4095)]
            self.assertIsNotNone(vm.preflight(cfg, hip, self.hip_env))
            self.assertIsNone(vm.preflight(cfg, hip, self.hip_env))
            self.assertIsNotNone(vm.preflight(dict(backend="hip", gpu="1"), hip, self.hip_env))
            self.assertEqual(usage.call_args_list, [mock.call(self.discrete["luid"], 1)] * 3)
            self.assertEqual(usage.return_value.close.call_count, 3)

    def test_windows_hip_ignores_invalid_or_changed_identity(self):
        env, card = self.hip_env, self.hip_card
        for cards in ([], [card, card], [dict(card, index=1)], [dict(card, integrated=True)],
                      [dict(card, integrated=None)], [dict(card, node_mask=3)], [dict(card, luid=None)],
                      [dict(card, luid="00000000:00000000")]):
            self.assertIsNone(vm.selected_hip_adapter(env, cards))
        hip = vm.selected_hip_adapter(env, [card])
        cfg = dict(backend="hip", hip_ordinal=1)
        with mock.patch.object(vm.os, "name", "nt"), mock.patch.object(vm, "dxgi_adapters") as adapters, \
                mock.patch.object(vm, "AdapterMemoryUsage") as usage:
            for other in ({}, dict(env, HIP_VISIBLE_DEVICES="0"), dict(env, HIP_VISIBLE_DEVICES="1,0"),
                          dict(env, ROCR_VISIBLE_DEVICES="0"), {**env, vm.FINGERPRINT_ENV: "runtime-b"}):
                self.assertIsNone(vm.free_vram_mib(cfg, hip, other))
            self.assertIsNone(vm.free_vram_mib(dict(cfg, hip_ordinal=0), hip, env))
            self.assertIsNone(vm.free_vram_mib(dict(cfg, vision={"cuda_device": 0}), hip, env))
            adapters.assert_not_called()
            for cards in ([self.apu], [self.discrete, self.discrete], [dict(self.discrete, flags=2)]):
                adapters.return_value = cards
                self.assertIsNone(vm.free_vram_mib(cfg, hip, env))
            usage.assert_not_called()

    def test_windows_hip_inkling_floor_tracks_effective_context_and_native_defaults(self):
        hip = vm.selected_hip_adapter(self.hip_env, [self.hip_card])
        cfg = dict(backend="hip", arch="inkling2_loop", model_source="managed", hip_ordinal=1,
                   args=["--max-context", "auto", "--kv-type", "auto", "--chunk", "auto"])
        with mock.patch.object(vm.os, "name", "nt"), mock.patch.dict(os.environ, STRATA_INK_VISION_HIP="1"), \
                mock.patch.object(vm, "free_vram_mib", return_value=8575) as free:
            self.assertIsNotNone(vm.preflight(cfg, hip, self.hip_env))
            free.return_value = 8576
            self.assertIsNone(vm.preflight(cfg, hip, self.hip_env))
            free.return_value = 8497
            for total in (None, 8192 * MIB, 12288 * MIB):
                card = vm.selected_hip_adapter(self.hip_env, [dict(self.hip_card, mem_total=total)])
                self.assertIsNone(vm.preflight(cfg, card, self.hip_env))
            for args in (["--max-context", "131072"], ["--max-context", "196608"], ["--chunk", "256"],
                         ["--kv-type", "fp8"]):
                self.assertIsNone(vm.preflight(dict(cfg, args=args), hip, self.hip_env))
            self.assertIsNotNone(vm.preflight(dict(cfg, args=["--max-context", "262144"]), hip, self.hip_env))
            self.assertIsNone(vm.preflight(dict(cfg, model_source="custom"), hip, self.hip_env))
            self.assertIsNone(vm.preflight(dict(cfg, env={"STRATA_INK_VISION_HIP": "0"}), hip, self.hip_env))
            self.assertIsNone(vm.preflight(cfg, None, self.hip_env))

    def test_windows_hip_lazy_vision_reload_and_native_inkling_reuse_the_same_probe(self):
        env, cards = self.hip_env, [self.hip_card]
        hip = vm.selected_hip_adapter(env, cards)
        cfg = dict(backend="hip", hip_ordinal=1)
        with tempfile.TemporaryDirectory() as path, mock.patch.object(server.Vision, "work_dir", return_value=Path(path)), \
                mock.patch.object(server.Vision, "_start") as start, \
                mock.patch.object(vm, "os", SimpleNamespace(name="nt", environ=os.environ)), \
                mock.patch.object(vm, "dxgi_adapters", return_value=[self.apu, self.discrete]), \
                mock.patch.object(vm, "AdapterMemoryUsage") as usage:
            usage.return_value.read.side_effect = [(16191 - free) * MIB for free in (3000, 12000, 3000)]
            worker = server.Vision(dict(exe="v", mmproj="a", model="b", gpu=True), env=env,
                                   lazy=True, model_cfg=cfg, hip_adapter=hip)
            usage.assert_not_called()
            worker.restart()
            self.assertIsNotNone(worker.preflight_pause)
            start.assert_not_called()
            worker.restart()
            start.assert_called_once()
            self.assertIsNone(worker.preflight_pause)
            worker.shutdown()
            engine = server.StrataEngine("test", ["--vision", "image"], env=env, lazy=True)
            engine.hip_adapter = hip
            server.bind_image_policy(engine, dict(cfg, arch="inkling2_loop", inkling_vision=True), None)
            with mock.patch.object(engine, "_start_text_only") as text:
                engine._start_with_image_policy()
                text.assert_called_once()
            self.assertEqual(engine.vision_paused_reason, "low_vram")

    def test_windows_telemetry_does_not_probe_twice_even_after_failure(self):
        with mock.patch.object(vm.os, "name", "nt"), \
                mock.patch.object(vm.telemetry, "_CpuRamFallback"), \
                mock.patch.object(windows_amd_telemetry, "hip_cards") as probe, \
                mock.patch.object(windows_amd_telemetry, "WindowsAmdCard") as reader, \
                mock.patch.object(vm.telemetry, "_cpu_name"), mock.patch.object(vm.telemetry.threading.Thread, "start"), \
                mock.patch.object(vm.telemetry, "windows_display_adapters", return_value=[]):
            reader.return_value.name.return_value = "device"
            reader.return_value.total = self.discrete["mem_total"]
            for cards in ([self.hip_card], []):
                vm.telemetry.Telemetry(amd=True, gpu_env=self.hip_env, hip_devices=cards).close()
            reader.assert_called_once_with(self.hip_card)
            probe.assert_not_called()

    def test_linux_hip_reads_only_one_kfd_device(self):
        cfg = {"backend": "hip"}
        with tempfile.TemporaryDirectory() as root:
            Path(root, "mem_info_vram_total").write_text(str(16384 * MIB))
            Path(root, "mem_info_vram_used").write_text(str(2048 * MIB))
            with mock.patch.object(vm.os, "name", "posix"), mock.patch.object(vm.telemetry, "amd_device_dir",
                    side_effect=[root, None, root, root, None]):
                self.assertEqual(vm.free_vram_mib(cfg), 14336)
                self.assertIsNone(vm.free_vram_mib(cfg))
                self.assertIsNone(vm.free_vram_mib(cfg))

    def test_managed_qwen4_requires_headroom_only_for_the_automatic_drafter(self):
        cfg = dict(arch="qwen4exp", model_source="managed", args=["--mtp", "1"])
        with mock.patch.object(vm.os, "name", "nt"), mock.patch.object(vm, "free_vram_mib") as read, \
                mock.patch.dict(os.environ):
            os.environ.pop("STRATA_MTP_KEEP", None)
            read.return_value = 6911
            self.assertTrue(vm.preflight(cfg))
            read.return_value = 6912
            self.assertFalse(vm.preflight(cfg))
            read.return_value = 5700
            self.assertTrue(vm.preflight(dict(cfg, backend="hip")))
            for args in (["--mtp", "0"], ["--draft-model", "alternate.gguf"]):
                self.assertFalse(vm.preflight(dict(cfg, args=args)))
            self.assertFalse(vm.preflight(dict(cfg, env={"STRATA_MTP_KEEP": "0"})))
            os.environ["STRATA_MTP_KEEP"] = "1"
            self.assertFalse(vm.preflight(cfg))

    def test_unavailable_measurement_and_unsupported_modes_keep_the_native_decision(self):
        with mock.patch.object(vm, "free_vram_mib", return_value=None) as read:
            for backend in ("cuda", "hip"):
                key = "STRATA_INK_VISION_" + backend.upper()
                self.assertFalse(vm.preflight(dict(arch="inkling2_loop", backend=backend, env={key: "0"})))
            self.assertFalse(vm.preflight({"backend": "sycl", "arch": "qwen4exp"}))
            self.assertFalse(vm.preflight({"arch": "lfm2moe"}))
            read.assert_not_called()
            self.assertFalse(vm.preflight({"backend": "cuda", "arch": "qwen4exp"}))
            read.assert_called_once()

    def test_legacy_output_encoding_cannot_block_a_text_only_start(self):
        with TextIOWrapper(BytesIO(), encoding="cp1252", errors="strict") as log, redirect_stdout(log), \
                mock.patch.object(vm, "free_vram_mib", return_value=2048):
            self.assertIsNotNone(vm.preflight({"arch": "gemma4"}))
            self.assertIn(b"vision preflight: gemma4 cuda 2048", log.buffer.getvalue())

    def test_windows_cuda_boundary_and_clover_auto_chunk(self):
        with mock.patch.object(vm.os, "name", "nt"), mock.patch.object(vm, "free_vram_mib") as read:
            read.return_value = 4680
            self.assertEqual(vm.preflight({"arch": "clover_moe"}).auto_chunk, 256)
            self.assertIsNone(vm.preflight({"arch": "qwen35moe"}))
            read.return_value = 4800
            self.assertIsNone(vm.preflight({"arch": "clover_moe"}).auto_chunk)
            self.assertIsNone(vm.preflight({"arch": "qwen35moe"}))
            self.assertIsNotNone(vm.preflight({"arch": "inkling2_loop", "env": {"STRATA_INK_VISION_CUDA": "1"}}))
            read.return_value = 5120
            self.assertIsNone(vm.preflight({"arch": "clover_moe"}))

    def test_floor_is_model_specific_and_equality_does_not_disable_images(self):
        with mock.patch.object(vm, "free_vram_mib") as read, mock.patch.dict(os.environ):
            for backend in ("cuda", "hip"):
                os.environ.pop("STRATA_INK_VISION_" + backend.upper(), None)
                for arch in vm._IMAGE_FLOOR_MIB:
                    cfg = dict(arch=arch, backend=backend)
                    with self.subTest(arch=arch, backend=backend):
                        read.return_value = 2600
                        self.assertTrue(vm.preflight(cfg))
                        read.return_value = 8192
                        self.assertFalse(vm.preflight(cfg))
            read.return_value = 4095
            self.assertTrue(vm.preflight({"backend": "hip"}))
            read.return_value = 4096
            self.assertFalse(vm.preflight({"backend": "hip"}))
            read.return_value = 4095
            self.assertTrue(vm.preflight({}))
            read.return_value = 4096
            self.assertFalse(vm.preflight({}))
            self.assertFalse(vm.preflight({"arch": "gemma4"}))
            self.assertTrue(vm.preflight({"arch": "clover_moe"}))


if __name__ == "__main__":
    unittest.main()
