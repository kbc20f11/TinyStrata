"""Estimate whether the Intel UMA engine and its separate GPU encoder can coexist."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

from serve import intel_backend, intel_memory_reserve, model_setup
from serve.intel_capabilities import query_runtime_report
from serve.intel_models import CLOVER_MODEL, GEMMA_MODEL, QWEN_MODEL, QWEN4_MODEL, TIEL_MODEL
from serve.stdio import print_diagnostic


# (GGUF bytes, projector bytes, weight MiB, projector MiB). Pin both file
# lengths so a different quantization falls back to normal native admission.
# The floors are sums of GGUFFile tensor.expected_bytes() rounded down to MiB.
# Exclude KV and optional assistants from these sizes. For Qwen4 use trunk40
# without the optionally mapped token embedding. Its Experts are already in
# the trunk, and the PLE shard stays on SSD.
_ASSETS = {
    QWEN_MODEL:   (14_069_266_720,   899_283_584, 13_407, 857),
    TIEL_MODEL:   (13_600_579_424,   902_822_016, 12_960, 860),
    GEMMA_MODEL:  (14_439_363_584, 1_194_828_160, 13_755, 1139),
    CLOVER_MODEL: (15_515_157_952,   899_283_584, 14_785, 857),
    QWEN4_MODEL:  (16_728_177_792,   899_283_200, 15_669, 857),
}


def _floor(cfg: dict) -> tuple[int, int] | None:
    vision = cfg.get("vision")
    if (cfg.get("backend") != "sycl" or cfg.get("vision_mode") != "gpu"
            or not isinstance(vision, dict) or vision.get("gpu") is not True):
        return None
    model = intel_backend.canonical_model(cfg)
    if model not in _ASSETS:
        return None
    root = Path(cfg.get("cwd") or ".")
    if model == QWEN4_MODEL:
        weights = root / cfg["qwen4_pack"] / model_setup.QWEN4_SYCL_TRUNK
    else:
        weights = model_setup.model_path(cfg)
    projector = root / vision["mmproj"]
    size, projector_size, weight_mib, projector_mib = _ASSETS[model]
    if weights is None or weights.stat().st_size != size or projector.stat().st_size != projector_size:
        return None
    # context_policy.hpp reserves two 256 MiB image payloads, recurrent
    # state (2 x 62 MiB) and 16 MiB of host metadata for the Qwen engine.
    # The payloads are host-only and do not count against WDDM.
    workspace = 512 + 124 + 16 if model in (QWEN_MODEL, TIEL_MODEL, CLOVER_MODEL) else 0
    return (weight_mib + projector_mib + workspace) << 20, max(weight_mib, projector_mib) << 20


def _budget(cfg: dict, gpu_env: dict | None) -> tuple[int, int, int] | None:
    """Read fresh system and per-process limits from the selected adapter."""
    executable = model_setup.resolve_executable(cfg)
    if executable is None:
        return None
    args = intel_backend.engine_args(cfg, allow_uninstalled=True)
    index = args[args.index("--device") + 1]
    env = gpu_env if gpu_env is not None else intel_backend.runtime_environment(cfg)
    report = query_runtime_report(executable, ["--device-info", "--allocation-budget", "--device", index],
                                  cfg, env, timeout=5)
    if (type(report.get("schema")) is not int or report["schema"] != 1 or report.get("backend") != "sycl"
            or report.get("vendor_id") != 0x8086 or report.get("integrated") is not True
            or type(report.get("device_index")) is not int or report["device_index"] != int(index)):
        return None
    limits = intel_memory_reserve.allocation(report)
    if limits is None:
        return None
    # Native reports min(available physical, commit) and the WDDM limit
    # *after* 768 MiB headroom. Only the former needs the Windows reserve.
    setting = next((v for k, v in env.items() if k.upper() == intel_memory_reserve.ENVIRONMENT_KEY),
                   intel_memory_reserve.DEFAULT_GIB)
    reserve = intel_memory_reserve.require_gib(int(setting)) << 30
    # On the B390, the pinned Qwen4 C1024 MTP1 launch failed Expert admission
    # with 19.83 GiB usable before Vision. Round observed language requirements
    # down to 19,200 MiB and warmed Vision to 1,280 MiB. This is a host-only
    # estimate for this profile, not a second reserve or a device limit.
    measured_floor = 0
    if (report.get("device_id") == 0xB082 and cfg.get("model_source") == "managed"
            and intel_backend.canonical_model(cfg) == QWEN4_MODEL and "--mtp" in args
            and args[args.index("--prefill") + 1] in ("1024", "2048", "4096")
            and args[args.index("--max-context") + 1] == "auto"
            and (cfg["vision"].get("max_tokens") or 4096) == 4096):
        measured_floor = 20 << 30
    return max(0, limits["host_available_bytes"] - reserve), limits["gpu_limit_bytes"], measured_floor


def should_pause(cfg: dict, gpu_env: dict | None = None) -> bool:
    """Skip encoder warmup when a known launch footprint exceeds usable UMA."""
    if sys.platform != "win32":
        return False
    try:
        floor = _floor(cfg)
        if floor is None:
            return False
        budget = _budget(cfg, gpu_env)
    except (OSError, KeyError, TypeError, ValueError, subprocess.TimeoutExpired):
        return False
    if budget is None:
        return False
    host_floor, gpu_floor = floor
    host, gpu, measured_floor = budget
    host_floor = max(host_floor, measured_floor)
    # The two processes share physical RAM but have individual DXGI budgets.
    # An unknown WDDM budget (-1) leaves the native RAM/commit check intact.
    if host >= host_floor and (gpu < 0 or gpu >= gpu_floor):
        return False
    print_diagnostic(f"[tinystrata] vision preflight: {cfg.get('arch', 'qwen35moe')} sycl "
                     f"usable_host_bytes={host} host_floor_bytes={host_floor} "
                     f"wddm_limit_bytes={gpu} process_floor_bytes={gpu_floor} "
                     "starting without the image encoder")
    return True
