"""Read dedicated VRAM before starting the model or its image encoder.

Use independent, short-lived driver/counter handles. Never start a helper
process or initialize CUDA/HIP in the API process for this estimate.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import os

from serve import qwen4_runtime as qwen4, telemetry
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


def preflight(cfg: dict) -> ImagePause | None:
    """Return a text-only start plan only for a clear shortfall."""
    arch = cfg.get("arch", "qwen35moe")
    backend = cfg.get("backend", "cuda")
    floor = _IMAGE_FLOOR_MIB.get(arch)
    if not floor or backend not in ("cuda", "hip"):
        return None
    env = cfg.get("env") or {}
    if arch == "inkling2_loop":
        key = "STRATA_INK_VISION_" + backend.upper()
        if str(env.get(key, os.environ.get(key))) == "0":
            return None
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
    free = free_vram_mib(cfg)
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


def _hip_free_mib() -> int | None:
    if os.name == "nt":
        # Display order is not HIP order. Even an integrated Radeon alongside
        # a discrete Radeon makes the mapping ambiguous without a HIP probe.
        cards = [a for a in dxgi_adapters() if a["vendor_id"] == 0x1002 and not a["flags"]]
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


def free_vram_mib(cfg: dict) -> int | None:
    """Return a fresh reading for one unambiguous GPU, otherwise defer to startup."""
    backend = cfg.get("backend", "cuda")
    if backend not in ("cuda", "hip"):
        return None
    try:
        gpu = single_gpu_index(cfg.get("gpu"))
        masks = ("CUDA_VISIBLE_DEVICES",)
        if backend == "hip":
            ordinal = single_gpu_index(cfg.get("hip_ordinal"))
            if ordinal is not None:
                gpu = ordinal
            masks = ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL", *masks)
        if gpu or single_gpu_index((cfg.get("vision") or {}).get("cuda_device")):
            return None
        env = {key.upper(): str(value) for key, value in (cfg.get("env") or {}).items()}
        if any(env.get(key, os.environ.get(key, "0")) != "0" for key in masks):
            return None
        return _hip_free_mib() if backend == "hip" else _cuda_free_mib()
    except (AttributeError, KeyError, OSError, TypeError, ValueError, ctypes.ArgumentError):
        return None
