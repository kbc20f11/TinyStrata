"""Windows memory defaults and saved overrides for Intel profiles."""
from __future__ import annotations

from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

from serve.intel_models import QWEN4_MODEL


MIN_GIB = 1
MAX_GIB = 5
DEFAULT_GIB = 4
ENVIRONMENT_KEY = "TINYSTRATA_INTEL_OS_HEADROOM_GIB"


def require_gib(gib):
    if type(gib) is not int or not MIN_GIB <= gib <= MAX_GIB:
        raise ValueError("Intel Windows memory reserve must be an integer from 1 to 5 GB")
    return gib


def default_gib(model=None):
    return 1 if model == QWEN4_MODEL else DEFAULT_GIB


def settings_path(config_path, *, model=None):
    filename = "intel-memory-reserve-qwen4.json" if model == QWEN4_MODEL else "intel-memory-reserve.json"
    return Path(config_path).parent / filename


def read(path):
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def value(content, *, model=None):
    if content is not None:
        try:
            return require_gib(json.loads(content)["gib"])
        except (KeyError, TypeError, ValueError):
            pass
    return default_gib(model)


def environment(base, config_path, *, model=None, gib=None):
    if os.name != "nt" or config_path is None:
        return base
    if gib is None:
        gib = value(read(settings_path(config_path, model=model)), model=model)
    result = {key: setting for key, setting in base.items() if key.upper() != ENVIRONMENT_KEY}
    result[ENVIRONMENT_KEY] = str(gib)
    return result


def write(path, content):
    if content is None:
        path.unlink(missing_ok=True)
        return
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False) as draft:
            temp = Path(draft.name)
            draft.write(content)
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def serialize(gib):
    return (json.dumps({"gib": require_gib(gib)}) + "\n").encode("utf-8")


def supported(proof):
    return os.name == "nt" and proof is not None and proof.report.get("os_headroom_control") is True


def allocation_budget_supported(proof):
    return supported(proof) and proof.report.get("allocation_budget") is True


def allocation(report):
    """Translate native startup facts or a device report into UI budget bytes."""
    host = report.get("allocation_host_available_bytes")
    gpu = report.get("allocation_gpu_limit_bytes")
    if type(host) is int and type(gpu) is int and host >= 0 and gpu >= -1:
        return {"host_available_bytes": host, "gpu_limit_bytes": gpu}
    return None


@lru_cache(maxsize=16)
def _probe_allocation(executable, cwd, index, env, sample):
    from serve.intel_capabilities import query_runtime_report
    try:
        report = query_runtime_report(executable, ["--device-info", "--allocation-budget", "--device", index],
                                      {"cwd": cwd}, dict(env), timeout=5)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None
    return allocation(report)


def probe_allocation(cfg, env):
    """Sample current free memory on the configured adapter without loading models."""
    from serve.intel_backend import engine_args
    from serve.model_setup import resolve_executable

    executable = resolve_executable(cfg)
    if executable is None:
        return None
    args = engine_args(cfg, allow_uninstalled=True)
    index = args[args.index("--device") + 1]
    # Short-lived samples keep repeated GETs from reopening the driver, while
    # allowing other applications' allocations to show up on the next visit.
    seen = _probe_allocation(executable, cfg.get("cwd"), index, tuple(sorted(env.items())), time.monotonic() // 5)
    return dict(seen) if seen is not None else None
