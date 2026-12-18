"""Check the selected device's budget before starting the image encoder.

CUDA and HIP use short-lived counter handles. Intel reports shared memory
through the native device probe, keeping driver initialization out of the API.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import os
import re

from serve import config, qwen4_runtime as qwen4, telemetry
from serve.hip_runtime import FINGERPRINT_ENV
from serve.stdio import print_diagnostic
from serve.tinyconfig import single_gpu_index
from serve.windows_gpu_memory import AdapterMemoryUsage, dxgi_adapters


# Conservative lower bounds for the shipped models, not target allocations.
# Leave room for smaller native chunks/KV and automatic Expert offloading.
_IMAGE_FLOOR_MIB = {
    "qwen35moe": 4096,  # Qwen3.6 and Tiel
    "gemma4": 3584,
    "inkling2_loop": 3072,
    "clover_moe": 4608,
    qwen4.ARCH: 4096,
}


@dataclass(frozen=True)
class ImagePause:
    auto_chunk: int | None = None


@dataclass(frozen=True)
class HipAdapter:
    """Identity from this server's startup probe. Do not retain a VRAM sample."""
    luid: str
    ordinal: str
    runtime: str
    total_bytes: int | None = None

    def matches(self, env: dict) -> bool:
        return (env.get("HIP_VISIBLE_DEVICES") == self.ordinal
                and env.get(FINGERPRINT_ENV) == self.runtime
                and not any(key in env for key in ("ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL", "CUDA_VISIBLE_DEVICES")))


def selected_hip_adapter(env: dict | None, cards: list | None) -> HipAdapter | None:
    """HIP renumbers the masked device to zero. Never use its index as DXGI's."""
    if not env or not cards or len(cards) != 1:
        return None
    card = cards[0]
    ordinal = env.get("HIP_VISIBLE_DEVICES")
    runtime = env.get(FINGERPRINT_ENV)
    luid = card.get("luid")
    if (card.get("index") != 0 or card.get("integrated") is not False or card.get("node_mask") != 1
            or not runtime or not isinstance(ordinal, str) or not re.fullmatch(r"[0-9]+", ordinal)
            or not isinstance(luid, str) or not re.fullmatch(r"[0-9a-fA-F]{8}:[0-9a-fA-F]{8}", luid)
            or luid == "00000000:00000000"):
        return None
    total = card.get("mem_total")
    adapter = HipAdapter(luid.lower(), ordinal, runtime, total if isinstance(total, int) and total > 0 else None)
    return adapter if adapter.matches(env) else None


def preflight(cfg: dict, hip: HipAdapter | None = None, gpu_env: dict | None = None) -> ImagePause | None:
    """Return a text-only start plan only for a clear shortfall."""
    arch = cfg.get("arch", "qwen35moe")
    backend = cfg.get("backend", "cuda")
    if backend == "sycl":
        from serve.intel_vision_memory import should_pause
        return ImagePause() if should_pause(cfg, gpu_env) else None
    floor = _IMAGE_FLOOR_MIB.get(arch)
    if not floor or backend not in ("cuda", "hip"):
        return None
    env = cfg.get("env") or {}
    if arch == "inkling2_loop":
        key = "STRATA_INK_VISION_" + backend.upper()
        if str(env.get(key, os.environ.get(key))) == "0":
            return None
        if (backend == "hip" and os.name == "nt" and hip is not None and cfg.get("model_source") == "managed"
                and config.value_of(cfg, "chunk") in (None, "auto")
                and config.value_of(cfg, "kv_type") in (None, "auto")):
            # Inkling checks space for the entire GPU KV before committing its first pages.
            # At 256K, Vision forced a second start at 8,557 MiB but fit at 8,677 MiB.
            # Both engines use strata/common/context_policy.hpp for automatic sizing.
            context = config.value_of(cfg, "max_context")
            if context in (None, "auto"):
                context = qwen4.auto_context(hip.total_bytes)
            if context == 262144:
                floor = 8576
    # Qwen4 checks the drafter after its base allocations. With the encoder
    # resident it needs another ~2.5 GiB; don't predict a disabled or forced draft.
    if (arch == qwen4.ARCH and cfg.get("args") is not None and qwen4.managed_mtp(cfg)
            and "STRATA_MTP_KEEP" not in env and "STRATA_MTP_KEEP" not in os.environ):
        floor = 6912 if backend == "cuda" and os.name == "nt" else 6144
    elif backend == "cuda" and os.name == "nt":
        # Initial KV failed at 4,990 MiB on Clover and 4,841 MiB on Inkling.
        # Leave Qwen3.6/Tiel to native placement near 4.7 GiB: preemptive
        # text-only starts there lost GPU Expert staging on long prompts.
        floor = {"clover_moe": 5120, "inkling2_loop": 4864}.get(arch, floor)
    free = free_vram_mib(cfg, hip, gpu_env)
    if free is None or free >= floor:
        return None
    print_diagnostic(f"[tinystrata] vision preflight: {arch} {backend} {free} < {floor} MiB; "
                     "VRAM不足のため画像機能を停止して起動します。")
    # Clover's smallest automatic chunk (512) can still leave too little
    # space for text-only staging. 256 saves ~120 MiB on Windows CUDA.
    if arch == "clover_moe" and backend == "cuda" and os.name == "nt" and free < 4800:
        return ImagePause(auto_chunk=256)
    return ImagePause()


def _cuda_free_mib() -> int | None:
    card = telemetry._Nvml(0)
    if not card.ok():
        return None
    try:
        # NVML indices need not match a masked or reordered CUDA enumeration.
        count = ctypes.c_uint()
        if card.lib.nvmlDeviceGetCount_v2(ctypes.byref(count)) != 0 or count.value != 1:
            return None
        mem = card.Mem()
        if card.lib.nvmlDeviceGetMemoryInfo(card.dev, ctypes.byref(mem)) != 0:
            return None
        return mem.free >> 20 if mem.total and mem.free <= mem.total else None
    finally:
        card.lib.nvmlShutdown()


def _hip_free_mib(luid: str | None = None) -> int | None:
    if os.name == "nt":
        # Use dedicated capacity and current usage of the same Windows adapter.
        cards = [a for a in dxgi_adapters() if a["vendor_id"] == 0x1002 and not a["flags"]]
        if luid is not None:
            cards = [a for a in cards if a["luid"].lower() == luid]
        if len(cards) != 1:
            return None
        total = cards[0]["mem_total"]
        counter = AdapterMemoryUsage(cards[0]["luid"], 1)
        try:
            used = counter.read()
        finally:
            counter.close()
    else:
        device = telemetry.amd_device_dir(0)
        if not device or telemetry.amd_device_dir(1):
            return None
        total = telemetry._Amd._int(os.path.join(device, "mem_info_vram_total"))
        used = telemetry._Amd._int(os.path.join(device, "mem_info_vram_used"))
    if total is None or used is None or total <= 0 or not 0 <= used <= total:
        return None
    return (total - used) >> 20


def free_vram_mib(cfg: dict, hip: HipAdapter | None = None, gpu_env: dict | None = None) -> int | None:
    """Return a fresh reading for one unambiguous GPU, otherwise defer to startup."""
    backend = cfg.get("backend", "cuda")
    if backend not in ("cuda", "hip"):
        return None
    try:
        gpu = single_gpu_index(cfg.get("gpu"))
        vision_gpu = single_gpu_index((cfg.get("vision") or {}).get("cuda_device"))
        masks = ("CUDA_VISIBLE_DEVICES",)
        if backend == "hip":
            ordinal = single_gpu_index(cfg.get("hip_ordinal"))
            if ordinal is not None:
                gpu = ordinal
            if os.name == "nt" and hip is not None:
                if str(gpu) != hip.ordinal or vision_gpu not in (None, gpu) or not hip.matches(gpu_env or {}):
                    return None
                return _hip_free_mib(hip.luid)
            masks = ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL", *masks)
        if gpu or vision_gpu:
            return None
        env = {key.upper(): str(value) for key, value in (cfg.get("env") or {}).items()}
        if any(env.get(key, os.environ.get(key, "0")) != "0" for key in masks):
            return None
        return _hip_free_mib() if backend == "hip" else _cuda_free_mib()
    except (AttributeError, KeyError, OSError, TypeError, ValueError, ctypes.ArgumentError):
        return None
