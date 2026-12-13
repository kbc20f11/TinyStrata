"""Managed settings for the pinned Qwen4 engine and its native command line."""
from __future__ import annotations

from importlib.util import find_spec
import os
from pathlib import Path
import re
import subprocess

from serve import config


ARCH = "qwen4exp"
MODEL = "qwen4-35b-a3b"
CUDA_CAPABILITIES = {(8, 6), (8, 9), (12, 0)}
HIP_CAPABILITY = [12, 0]  # HIP reports the same major/minor for gfx1200 and gfx1201.
BACKENDS = ("cuda", "hip")
CONTEXT_LIMIT = 262144
EXPERT_LAYERS = 40
EXPERTS_PER_LAYER = 256
EXPERT_TOTAL = EXPERT_LAYERS * EXPERTS_PER_LAYER
MTP_MAX_DEPTH = 3
INTEL_MTP_POSITION_ENV = "TINYSTRATA_QWEN4_MTP_MAX_POSITION"
MTP_POSITION_LIMITS = (2048, 4096, 8192, 16384, 32768)
MTP_PACK_FILES = ("dense.bin", "dense.txt", "experts.bin", "experts.txt")
MTP_SHORTLIST = "draft_vocab.bin"
MTP_TOOLS = ("prepare_qwen4_mtp.py", MTP_SHORTLIST)
SYCL_SPLITTER = "qwen4_split_gguf.py"
THINKING_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                     "presence_penalty": 0.0, "repetition_penalty": 1.0}
DIRECT_SAMPLING = {**THINKING_SAMPLING, "temperature": 0.7, "top_p": 0.80, "presence_penalty": 1.5}


def _device(cfg: dict):
    from serve.telemetry import gpu_reader
    from serve.tinyconfig import single_gpu_index

    if cfg.get("backend", "cuda") != "cuda":
        return None
    try:
        gpu = single_gpu_index(cfg.get("gpu"))
    except ValueError:
        return None
    reader = gpu_reader(0 if gpu is None else gpu)
    return reader if reader.ok() else None


def _hip_device(cfg: dict, exe: Path | None = None) -> dict:
    from serve.hip_runtime import runtime_environment
    from serve.server import hip_visible
    from serve.windows_amd_telemetry import hip_cards

    if os.name != "nt":
        return {}
    try:
        devices = hip_visible(cfg)
    except ValueError:
        return {}  # Unsupported selections must not probe the default adapter.
    env = dict(os.environ)
    if devices:
        env["HIP_VISIBLE_DEVICES"] = str(devices[0])
    for name in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        if name in (cfg.get("env") or {}):
            env[name] = str(cfg["env"][name])
    if exe is not None:
        cfg = {**cfg, "exe": str(exe)}
    cards = hip_cards(runtime_environment(cfg, env))
    # The visibility mask renumbers the selected device to zero in the engine.
    return next((card for card in cards if card.get("index") == 0), {})


def supported_device(cfg: dict, exe: Path | None = None) -> bool:
    if cfg.get("backend") == "hip":
        return _hip_device(cfg, exe).get("compute_capability") == HIP_CAPABILITY
    reader = _device(cfg)
    return reader is not None and reader.compute_capability() in CUDA_CAPABILITIES


def runtime_available(cfg: dict, exe: Path | None) -> bool:
    if exe is None or not exe.is_file():
        return False
    tools = exe.parent / "qwen4-tools"
    if not all((tools / name).is_file() for name in ("prepare_qwen4.py", "iq_pack.py", *MTP_TOOLS)) or find_spec("numpy") is None:
        return False
    if cfg.get("backend") == "sycl":
        from serve.intel_backend import runtime_environment
        from serve.intel_capabilities import query_runtime_report
        from serve.intel_models import QWEN4_PROFILE
        from serve.model_setup import validate_intel_executable

        if os.name != "nt" or cfg.get("intel_profile") != QWEN4_PROFILE or not (tools / SYCL_SPLITTER).is_file():
            return False
        native = {**cfg, "exe": str(exe)}
        try:
            if validate_intel_executable(native, allow_legacy=False) is None:
                return False
            from serve.intel_backend import engine_args as intel_args
            arguments = intel_args(native, allow_uninstalled=True)
            ordinal = arguments[arguments.index("--device") + 1]
            device = query_runtime_report(str(exe), ["--device-info", "--device", ordinal], native,
                                          runtime_environment(native), timeout=10)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return False
        luid = device.get("adapter_luid")
        return (device.get("backend") == "sycl" and device.get("schema") == 1 and
                device.get("vendor_id") == 0x8086 and device.get("device_id") == 0xB082 and
                device.get("integrated") is True and type(device.get("device_index")) is int and
                device["device_index"] == int(ordinal) and device.get("architecture") == "panther_lake_xe3" and
                isinstance(luid, str) and re.fullmatch(r"[0-9a-fA-F]{8}:[0-9a-fA-F]{8}", luid) is not None and
                type(device.get("adapter_node_mask")) is int and device["adapter_node_mask"] > 0)
    if cfg.get("backend") == "hip":
        from serve.backend import executable_backend
        from serve.hip_runtime import HipRuntimeError

        try:
            if executable_backend(exe, cfg.get("lib_dirs") or ()) != "hip":
                return False
            return supported_device(cfg, exe)
        except HipRuntimeError:
            return False
    return supported_device(cfg, exe)


def validate_runtime(cfg: dict, exe: Path | None) -> None:
    if not runtime_available(cfg, exe):
        if cfg.get("backend") == "sycl":
            raise ValueError("Qwen4 requires its dedicated native SYCL engine, verified B390 adapter and packaged Qwen4 tools")
        raise ValueError("Qwen4 requires its matching engine, packer files and NumPy on an SM86, SM89 or SM120 CUDA GPU "
                         "or a gfx1200/gfx1201 Windows HIP GPU")


def auto_context(total_vram: int | None) -> int:
    # Same reported capacity classes as strata/common/context_policy.hpp.
    gib = 1 << 30
    if total_vram is None or total_vram <= 8 * gib + gib // 2:
        return 65536
    if total_vram <= 12 * gib + gib // 2:
        return 131072
    return CONTEXT_LIMIT


def mtp_depth(cfg: dict) -> int:
    depth = config.value_of(cfg, "mtp")
    if depth is None:
        depth = 1 if cfg.get("model_source") == "managed" and "--draft-model" not in cfg["args"] else 0
    limit = 1 if cfg.get("backend") == "sycl" else MTP_MAX_DEPTH
    if not 0 <= depth <= limit:
        if cfg.get("backend") == "sycl":
            raise ValueError("Intel Qwen4 supports MTP0 and MTP1")
        raise ValueError("Qwen4 supports --mtp 0 through 3")
    return depth


def mtp_q4_head(cfg: dict) -> bool:
    if cfg.get("backend") == "sycl":
        # The B390 Q6_K head uses planar weights. Native MTP can gather those
        # rows directly; its packed-row Q4 conversion cannot read that layout.
        return False
    default = "1" if managed_mtp(cfg) else "0"
    return (cfg.get("env") or {}).get("TINYSTRATA_QWEN4_MTP_HEAD_Q4", default) == "1"


def managed_mtp(cfg: dict) -> bool:
    return cfg.get("model_source") == "managed" and "--draft-model" not in cfg["args"] and mtp_depth(cfg) > 0


def mtp_pack(cfg: dict, *, allow_uninstalled: bool = False) -> Path | None:
    if mtp_depth(cfg) == 0:
        return None
    managed = managed_mtp(cfg)
    if managed:
        location = cfg.get("qwen4_mtp_pack")
        if not location:
            if allow_uninstalled:
                return None
            raise ValueError("The managed Qwen4 MTP pack is missing; prepare the model bundle")
    else:
        args = cfg["args"]
        if "--draft-model" not in args[:-1]:
            raise ValueError("Qwen4 MTP requires --draft-model DIRECTORY with a prepared Qwen4 MTP pack")
        location = args[args.index("--draft-model") + 1]
    pack = Path(location).expanduser()
    if not pack.is_absolute():
        pack = Path(cfg.get("cwd") or ".") / pack
    if not all((pack / name).is_file() for name in MTP_PACK_FILES):
        if managed and allow_uninstalled:
            return None
        raise ValueError(f"The Qwen4 MTP pack is incomplete: {pack}")
    if (cfg.get("backend") == "sycl" or mtp_q4_head(cfg)) and not (pack / MTP_SHORTLIST).is_file():
        if managed and allow_uninstalled:
            return None
        raise ValueError("The Qwen4 draft head requires draft_vocab.bin in the Qwen4 MTP pack")
    return pack.resolve()


def expert_cache_limit(cfg: dict) -> int | None:
    if 'expert_gpu_count' in cfg:
        count = cfg['expert_gpu_count']
        if count is not None and (type(count) is not int or not 0 <= count <= EXPERT_TOTAL):
            raise ValueError(f"Qwen4 Expert count must be 0 through {EXPERT_TOTAL}")
        return count
    percent = cfg.get('expert_gpu_percent')
    if percent is None:
        return None
    if type(percent) is not int or not 0 <= percent <= 100 or percent % 10:
        raise ValueError("Qwen4 Expert percentage must be 0 through 100 in steps of 10")
    return EXPERT_TOTAL * percent // 100


def engine_args(cfg: dict) -> list[str]:
    if cfg.get("backend") == "sycl":
        from serve.intel_backend import engine_args as intel_args
        return intel_args(cfg)
    args = cfg["args"]
    # These paths are populated after the model bundle and derived pack are verified.
    model = args[args.index("--model") + 1]
    kv = config.value_of(cfg, "kv_type")
    context = config.value_of(cfg, "max_context")
    if context in (None, "auto"):
        if cfg.get("backend") == "hip":
            memory = _hip_device(cfg).get("mem_total")
        else:
            reader = _device(cfg)
            memory = reader.read().get("mem_total") if reader is not None else None
        context = auto_context(memory)
    chunk = config.value_of(cfg, "chunk")
    # Bare auto retains the native Windows HIP cap. An explicit auto:N bypasses it.
    if chunk in (None, "auto"):
        chunk = "auto" if cfg.get("backend") == "hip" else "auto:4096"
    depth = mtp_depth(cfg)
    window = str(depth + 1 if depth else 2)
    command = ["--native", model, "--kv", "int8" if kv in (None, "auto") else kv,
               "--max-context", str(context),
               "--prefill", str(chunk),
               "--expert-cache", "auto", "--spec", window, "--suffix-draft", "0", "--lookup-chain", "0",
               "--ple-io", "direct", "--eos-ids", "248044,248046"]
    if (limit := expert_cache_limit(cfg)) is not None:
        command += ["--expert-cache-max-slots", str(limit)]
    if draft := mtp_pack(cfg):
        command += ["--mtp", str(draft), "--mtp-max-t", window, "--mtp-hnorm", "stream"]
        if mtp_q4_head(cfg):
            command += ["--mtp-q4", "head"]
    if pack := cfg.get("qwen4_pack"):
        command += ["--pack", pack, "--expert-profile", str(Path(pack) / "expert-profile-40x256.bin")]
    if engram := cfg.get("qwen4_engram"):
        command += ["--ple-gguf", engram]
    if cfg.get("vision") and cfg.get("vision_mode") != "no":
        command.append("--vision")
    command.append("--no-kv-grow" if {"--kv-whole", "--no-kv-grow"}.intersection(args) else "--kv-grow")
    for flag in ("--vram-reserve-mib", "--cpu-threads"):
        if flag in args:
            command += ["--pool-workers" if flag == "--cpu-threads" else flag, args[args.index(flag) + 1]]
    return command


def intel_engine_args(cfg: dict, values: dict, context: int | None, chunk: int, *, allow_uninstalled=False) -> list[str]:
    """Translate saved Intel Qwen4 settings to the q4_lite native GGUF CLI."""
    from serve.model_setup import QWEN4_EXPERT_PROFILE, QWEN4_SYCL_TRUNK

    depth = mtp_depth(cfg)
    # B390 keeps all Experts resident. Batch ordinary short inputs, and use
    # the verifier windows for the small tails of resumed conversations.
    command = ["--device", str(values.get("--device", cfg.get("gpu") or 0)),
               "--max-context", "auto" if context is None else str(context),
               "--prefill", str(chunk), "--short-read", "32", "--kv", "int8", "--ple-io", "direct",
               "--spec", str(depth + 1 if depth else 2), "--suffix-draft", "0", "--eos-ids", "248044,248046"]
    pack = cfg.get("qwen4_pack")
    for option, path in (("--native", Path(pack) / QWEN4_SYCL_TRUNK if pack else None), ("--pack", pack),
                         ("--ple-gguf", cfg.get("qwen4_engram"))):
        if path:
            command.extend((option, str(path)))
        elif not allow_uninstalled:
            raise ValueError("The managed Qwen4 GGUF shards and pack must be prepared before loading")
    if pack:
        command += ["--expert-profile", str(Path(pack) / QWEN4_EXPERT_PROFILE)]
    if draft := mtp_pack(cfg, allow_uninstalled=allow_uninstalled):
        command += ["--mtp", str(draft), "--mtp-window", "2048"]
        # The selected native owns the default. Older stages ignore this
        # environment option and continue to start with their original limit.
        limit = (cfg.get("env") or {}).get(INTEL_MTP_POSITION_ENV)
        if limit is not None and limit not in map(str, MTP_POSITION_LIMITS):
            raise ValueError("Intel Qwen4 MTP position limit must be 2048, 4096, 8192, 16384 or 32768")
    if cfg.get("vision") and cfg.get("vision_mode") == "gpu":
        command.append("--vision")
    return command
