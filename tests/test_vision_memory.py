"""Preload VRAM estimates must not start a process or trust ambiguous devices."""
from contextlib import redirect_stdout
import ctypes
from io import BytesIO, TextIOWrapper
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import vision_memory as vm

MIB = 1 << 20


class VisionMemoryTests(unittest.TestCase):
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
