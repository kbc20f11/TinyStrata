"""Intel low-memory startup policy against protocol and stderr diagnostics, without a GPU."""

import unittest

from serve.intel_memory_errors import intel_memory_shortage


class IntelStartupMemory(unittest.TestCase):
    def test_clover_and_qwen4_b390_startup_failures(self):
        clover = ("Intel Qwen engine failed: Compressed model exceeds its selected RAM/non-local "
                  "or device VRAM budget with headroom")
        qwen4 = ("Qwen4 cannot fit all GPU Experts. Available: 12859 MiB after Windows headroom; "
                 "1388 MiB needed for remaining model workspaces. 8689 of 10240 Experts fit.")
        for message in ("エンジンログの末尾\n  Intel experimental_clover=1 causal_D0=1\n  " + clover,
                        "Intel Qwen4: " + qwen4, "ERR " + qwen4, "起動エラー　" + qwen4,
                        "Native startup: " + qwen4):
            with self.subTest(message=message):
                self.assertTrue(intel_memory_shortage(message))

    def test_required_allocations_including_shared_ram(self):
        for message in (
            "Intel Qwen engine failed: Memory pressure while loading compressed weights",
            "Intel Qwen engine failed: Memory pressure while interleaving vocabulary",
            "Intel Qwen engine failed: Intel activation/state allocation refused",
            "Intel Qwen engine failed: Intel GEMM scratch allocation failed",
            "Intel Qwen engine failed: Intel DP4A scratch allocation failed",
            "Intel Gemma4: Compressed weight arena allocation refused",
            "Intel Gemma4: Weight staging allocation refused",
            "Intel Gemma4: Weight check allocation refused",
            "Intel Gemma4: Gemma assistant scratch exceeds current memory admission",
            "Intel Gemma4: bad allocation",
            "Intel Gemma4: std::bad_alloc",
            "Intel LFM2.5: LFM USM allocation failed",
            "Intel LFM2.5: level_zero backend failed with error: 39 (UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY)",
            "ERR Qwen4 ran out of GPU memory while loading",
            "Qwen4 GPU memory allocation failed: Level Zero backend failed",
            "Intel Qwen4: Qwen4 needs 64 MiB for its first inference window after the Windows reserve. "
            "Available: 48 MiB.",
            "strata generate: session state allocation failed",
            "strata generate: cannot allocate the image position table",
            "strata generate: no VRAM is left for the expert cache: it needs at least 40 slots",
            "strata generate: REFUSED: this model does not fit in the memory the integrated GPU "
            "shares with the system: 42 of its experts have no room.",
            "strata serve: the penalty-history allocation failed",
            "エンジンの終了状態　exit code 0xC0000017: insufficient virtual memory",
            "stdout closed before READY [exit code -1073741523 (0xC000012D): system commit limit reached]",
        ):
            with self.subTest(message=message):
                self.assertTrue(intel_memory_shortage(message))

    def test_qwen4_retries_required_allocations_only(self):
        for message in (
            "strata generate: mtp: dense weights allocation failed (unknown), requested 300 MiB, CUDA0 free 59 MiB",
            "strata generate: mtp: the experts do not fit in VRAM",
            "strata generate: mtp: the K/V state does not fit",
            "strata generate: mtp: buffers do not fit",
            "strata serve: mtp: the draft logits do not fit",
            "strata serve: mtp: the draft head does not fit",
            "strata serve: mtp: the coupled draft sampler's buffers do not fit",
            "strata serve: mtp: the coupled draft sampler's token map does not fit",
            "strata serve: verify: mapped staging allocation failed",
            "strata serve: verify: mapped plan allocation failed",
            "strata serve: verify: the device arena (80 MiB) does not fit",
            "strata serve: the GPU has too little free VRAM for the prompt path: turn images off",
            "strata serve: cannot start: this card cannot hold even the smallest start: with prompt chunks of 256",
            "strata generate: ExpertCache: mapping 12.80 GiB of VRAM failed: out of memory",
            "strata generate: ExpertCache: 1600 slots x 10000 B = 0.01 GiB, but only 0.00 GiB of VRAM is free "
            "(16.00 GiB of 16.00 GiB total). Lower --expert-cache.",
        ):
            with self.subTest(message=message):
                self.assertTrue(intel_memory_shortage(message))

        for message in (
            "strata generate: mtp: cannot read dense.bin",
            "strata mtp: no pinned RAM left for the draft layer's K/V copy; keeping it in VRAM",
            "strata serve: prefill: GEMM scratch does not fit: trying a 256-token chunk",
            "strata generate: ExpertCache: mapping 12.80 GiB of VRAM failed: out of memory; "
            "trying a smaller expert cache: 30 slots",
        ):
            with self.subTest(message=message):
                self.assertFalse(intel_memory_shortage(message))

    def test_releasing_vision_can_help_context_budget_but_not_single_allocation_limit(self):
        for message in ("Explicit Intel context does not fit; request was not reduced.",
                        "Intel auto context cannot fit 2048 tokens after weights and the OS memory reserve."):
            error = "Intel Gemma4: " + message + " requested=2048 device_bytes=500 device_budget=400"
            self.assertTrue(intel_memory_shortage(error + " largest_allocation=128 maximum_allocation=128"))
            self.assertFalse(intel_memory_shortage(error + " largest_allocation=129 maximum_allocation=128"))

    def test_encoder_failure_needs_allocation_evidence(self):
        warmup = "the vision encoder did not start: ERR GPU vision warm-up failed at 512/512 image tokens"
        self.assertFalse(intel_memory_shortage(warmup))
        for line in (
            "[Intel out of memory]",
            "tinystrata-vision: bad allocation",
            "level_zero backend failed with error: 3 (ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY)",
            "SYCL error: malloc_device: UR_RESULT_ERROR_OUT_OF_HOST_MEMORY",
            "ggml_backend_sycl_buffer_type_alloc_buffer: can't allocate 1048576 Bytes of memory on device",
            "ggml_gallocr_reserve_n_impl: failed to allocate SYCL0 buffer of size 4194304",
            "alloc_tensor_range: failed to allocate SYCL0 buffer of size 4194304",
        ):
            with self.subTest(line=line):
                self.assertTrue(intel_memory_shortage(warmup + "\nthe vision encoder log's last lines "
                                                      "from this start:\n  " + line))

    def test_optional_allocations_and_other_errors_do_not_mask_the_failure(self):
        for message in (
            "strata serve: conversation cache: allocation failed; skip parking",
            "strata generate: WARNING: optional allocation failed (UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY)",
            "Intel LFM auto context retry: capacity=131072 next_ceiling=98304 reason=level_zero backend "
            "failed with error: 39 (UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY)",
            "strata generate: WARNING: the resident RAM mode does not fit",
            "Intel Qwen4: virtual memory unavailable; allocating the context at startup",
            "Intel Qwen4 Expert admission: available=13496147968 prefill_workspace=1174405120",
            "memory_pools stage=expert_admission model=uma host_budget=0 device_budget=0",
            "ggml_sycl_host_malloc: failed to allocate 32.00 MiB of pinned memory",
            "ggml_sycl: device alloc of 2048 bytes failed, using host memory fallback",
            "ggml_sycl: failed to allocate 4096 bytes for reorder temp buffer, skipping reorder",
            "Intel Qwen engine failed: Intel tiled attention needs 41 KiB of local memory",
            "Intel Gemma4: Gemma allocation overflow",
            "Intel Qwen4: Intel Qwen4 requires the model's full Expert profile",
            "Intel Gemma4: level_zero backend failed with error: 20 (ZE_RESULT_ERROR_DEVICE_LOST)",
            "exit code 0xC0000005: access violation",
            "ERR cannot load the vision encoder C:/models/out of memory.gguf",
            "ERR cannot open [Intel out of memory]",
            "ERR GPU vision warm-up failed: missing patch or merge size",
            "ERR the K/V cannot grow: no VRAM is left",
            "Intel context exceeds model policy limit",
            "bad allocation",
        ):
            with self.subTest(message=message):
                self.assertFalse(intel_memory_shortage(message + "\nmissing weights"))


if __name__ == "__main__":
    unittest.main()
