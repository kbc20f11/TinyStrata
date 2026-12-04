"""Managed settings for the pinned Qwen4 engine and its native command line."""
from __future__ import annotations

from importlib.util import find_spec
import os
from pathlib import Path

from serve import config


ARCH = "qwen4exp"
MODEL = "qwen4-35b-a3b"
CUDA_CAPABILITIES = {(8, 6), (8, 9), (12, 0)}
HIP_CAPABILITY = [12, 0]  # HIP reports the same major/minor for gfx1200 and gfx1201.
BACKENDS = ("cuda", "hip")
KV_TYPES = ("auto", "int8", "fp16", "fp8")
CONTEXT_LIMIT = 262144
MTP_MAX_DEPTH = 3
MTP_PACK_FILES = ("dense.bin", "dense.txt", "experts.bin", "experts.txt")
MTP_SHORTLIST = "draft_vocab.bin"
MTP_TOOLS = ("prepare_qwen4_mtp.py", MTP_SHORTLIST)
THINKING_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                     "presence_penalty": 0.0, "repetition_penalty": 1.0}
DIRECT_SAMPLING = {**THINKING_SAMPLING, "temperature": 0.7, "top_p": 0.80, "presence_penalty": 1.5}


def _device(cfg: dict):
    from serve.telemetry import gpu_reader

    if cfg.get("backend", "cuda") != "cuda":
        return None
    gpu = cfg.get("gpu")
    if gpu in (None, "", [], ()):
        gpu = 0
    if isinstance(gpu, (list, tuple)) and len(gpu) == 1:
        gpu = gpu[0]
    if not isinstance(gpu, int) or isinstance(gpu, bool):
        return None
    reader = gpu_reader(gpu)
    return reader if reader.ok() else None


def _hip_device(cfg: dict, exe: Path | None = None) -> dict:
    from serve.hip_runtime import runtime_environment
    from serve.server import gpu_list, hip_visible
    from serve.windows_amd_telemetry import hip_cards

    if os.name != "nt" or len(gpu_list(cfg)) > 1:
        return {}
    env = dict(os.environ)
    if devices := hip_visible(cfg):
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
        raise ValueError("Qwen4 requires its matching engine, packer files and NumPy on an SM86, SM89 or SM120 CUDA GPU "
                         "or a gfx1200/gfx1201 Windows HIP GPU")
    if kv_format(cfg) == "fp8" and cfg.get("backend", "cuda") == "cuda":
        reader = _device(cfg)
        if reader is None or reader.compute_capability() == (8, 6):
            raise ValueError("Qwen4 FP8 KV requires an SM89 or SM120 CUDA GPU")


def kv_format(cfg: dict) -> str:
    requested = config.value_of(cfg, "kv_type")
    return "int8" if requested in (None, "auto") else requested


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
    if not 0 <= depth <= MTP_MAX_DEPTH:
        raise ValueError("Qwen4 supports --mtp 0 through 3")
    return depth


def mtp_q4_head(cfg: dict) -> bool:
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
    if mtp_q4_head(cfg) and not (pack / MTP_SHORTLIST).is_file():
        if managed and allow_uninstalled:
            return None
        raise ValueError("The Q4 draft head requires draft_vocab.bin in the Qwen4 MTP pack")
    return pack.resolve()


def engine_args(cfg: dict) -> list[str]:
    args = cfg["args"]
    # These paths are populated after the model bundle and derived pack are verified.
    model = args[args.index("--model") + 1]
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
    command = ["--native", model, "--kv", kv_format(cfg),
               "--max-context", str(context),
               "--prefill", str(chunk),
               "--expert-cache", "auto", "--spec", window, "--suffix-draft", "0", "--lookup-chain", "0",
               "--ple-io", "direct", "--eos-ids", "248044,248046"]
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
