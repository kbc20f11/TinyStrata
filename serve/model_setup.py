"""Shared launcher and API setup for supported, pinned GGUF models."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

from serve import config, qwen4_runtime as qwen4
from serve.model_download import reject_retired_model

ROOT = Path(__file__).resolve().parent.parent
TOKENIZER_FILES = ("vocab.json", "merges.txt", "token_type.json", "tokenizer.json", "chat_template.jinja")
NATIVE_ENGINE_NAMES = {"lfm2moe": "tinystrata-lfm2", "gemma4": "tinystrata-gemma4",
                       "inkling2_loop": "tinystrata-inkling2", "qwen4exp": "tinystrata-qwen4"}
QWEN4_EXPERT_PROFILE = "expert-profile-40x256.bin"
QWEN4_PACK_FILES = ("dense.bin", "index.txt", "native_experts.txt", "conversions.json",
                    "compat-bf16.json", QWEN4_EXPERT_PROFILE,
                    *(f"tokenizer/{name}" for name in TOKENIZER_FILES))
QWEN4_SYCL_TRUNK = "trunk40.gguf"
QWEN4_PACK_MANIFEST = "ready.json"
_QWEN4_PACK_FORMAT = 1
QWEN4_MTP_FILES = (*qwen4.MTP_PACK_FILES, qwen4.MTP_SHORTLIST)
QWEN4_MTP_MANIFEST = "ready.json"
_QWEN4_MTP_FORMAT = 1
_QWEN4_MTP_SHORTLIST_SIZE = 425196
_QWEN4_MTP_SHORTLIST_SHA256 = "b1e1d3a7a9e4bf862dcd5923ce661fb59bbd07907e594df5cf86a62ac235cb91"


def model_architecture(path: str | Path) -> str:
    """Inspect only a local GGUF header; model weights are not read."""
    from serve.gguf_reader import GGUFFile
    from serve.tinyconfig import MODEL_NAMES
    arch = GGUFFile(Path(path)).metadata.get("general.architecture")
    reject_retired_model(arch)
    if arch == "inkling2":
        arch = "inkling2_loop"
    if arch not in MODEL_NAMES:
        raise ValueError(f"Unsupported GGUF model architecture: {arch}")
    return arch


def shared_library_dirs(cfg: dict) -> dict:
    """Reuse a matching installed GPU runtime for another model config."""
    reject_retired_model(cfg.get("arch"), cfg.get("model_name"))
    if cfg.get("backend") == "sycl":
        # The staged executable owns its runtime; Intel must never borrow CUDA
        # or HIP directories from another model's saved configuration.
        directories = list(cfg.get("lib_dirs") or ())
        if cfg.get("exe"):
            executable = Path(cfg["exe"]).expanduser()
            if not executable.is_absolute():
                executable = Path(cfg.get("cwd") or ROOT) / executable
            directories.insert(0, str(executable.resolve().parent))
        return {**cfg, "lib_dirs": list(dict.fromkeys(directories))}
    if os.name == "nt" and cfg.get("backend") == "hip" and cfg.get("exe"):
        from serve.hip_runtime import resolve_hip_runtime
        executable = Path(cfg["exe"]).expanduser()
        if not executable.is_absolute():
            executable = Path(cfg.get("cwd") or ROOT) / executable
        runtime = resolve_hip_runtime(executable, cfg.get("lib_dirs") or ())
        if runtime is not None and runtime.managed:
            # The executable's installation generation owns its SDK selection.
            # An independently launched model can carry older saved lib_dirs.
            return {**cfg, "lib_dirs": list(dict.fromkeys((*runtime.directories,
                                                           *(cfg.get("lib_dirs") or ()))))}
    if (cfg.get("arch") not in ("lfm2moe", "gemma4", "clover_moe", "inkling2_loop") and
            cfg.get("model_name") != "tiel-coder-35b-a3b") or "lib_dirs" in cfg:
        return cfg
    work = ROOT.with_name(ROOT.name + "-work")
    directories = []
    qwen = work / "runtime/.tinystrata/config.json"
    if qwen.is_file():
        try:
            saved = config.load(qwen)
        except (OSError, ValueError):
            saved = {}
        if saved.get("backend", "cuda") == cfg.get("backend", "cuda"):
            directories.extend(saved.get("lib_dirs") or [])
    if cfg.get("backend") != "hip":
        for toolkit in sorted(work.glob("cuda-*"), reverse=True):
            directories.extend((str(toolkit / "bin"), str(toolkit / "bin/x64")))
    directories.append(str(work / "runtime"))
    found = list(dict.fromkeys(str(Path(item).resolve()) for item in directories if Path(item).is_dir()))
    return {**cfg, "lib_dirs": found} if found else cfg


def model_path(cfg: dict) -> Path | None:
    """Return the configured GGUF path, resolving engine-relative paths."""
    args = cfg.get("args", [])
    if not isinstance(args, list) or "--model" not in args[:-1]:
        return None
    path = Path(args[args.index("--model") + 1]).expanduser()
    return (path if path.is_absolute() else Path(cfg.get("cwd") or ".") / path).resolve()


def intel_managed_primary(cfg: dict, config_path: str | Path | None = None):
    """Recognize only the fixed Intel weight path, including older managed configs."""
    if cfg.get("backend") != "sycl" or cfg.get("model_source") == "local":
        return None
    from serve.model_download import manifest_for_arch

    directory = cfg.get("download_dir")
    if config_path is not None:
        directory = Path(config_path).expanduser().resolve().parent / "model-files"
    elif directory:
        directory = Path(directory).expanduser()
        if not directory.is_absolute():
            directory = Path(cfg.get("cwd") or ROOT) / directory
    else:
        return None
    artifact = manifest_for_arch(cfg.get("arch", "qwen35moe"), cfg.get("model_name"))
    target = (directory / artifact.filename).resolve()
    return artifact if model_path(cfg) == target else None


def installed_model_path(cfg: dict, config_path: str | Path | None = None) -> Path | None:
    """Find a loadable weight file without reading GGUF data."""
    path = model_path(cfg)
    if path is None or not path.is_file():
        return None
    if cfg.get("arch") == "qwen4exp":
        if not qwen4_artifacts_ready(cfg, config_path):
            return None
        return path if cfg.get("vision_mode", "no") == "no" or qwen4_projector_ready(cfg, config_path) else None
    artifact = intel_managed_primary(cfg, config_path)
    if cfg.get("arch") == "inkling2_loop" and cfg.get("model_source") == "managed":
        from serve.model_download import FIXED_INKLING_MODEL
        artifact = FIXED_INKLING_MODEL
    if artifact is not None:
        try:
            if path.name != artifact.filename or path.stat().st_size != artifact.size:
                return None
        except OSError:
            return None
    return path


def validate_intel_executable(cfg: dict, *, allow_legacy: bool = True):
    """Check executable build compatibility without loading a GPU or model.

    A missing executable stays in the existing bootstrap workflow; activation
    must still pass check_files. The returned proof binds metadata to actual
    executable bytes. GGUF identity and geometry remain separate checks.
    """
    if cfg.get("backend") != "sycl" or not cfg.get("exe"):
        return None
    executable = Path(cfg["exe"]).expanduser()
    if not executable.is_absolute():
        executable = Path(cfg.get("cwd") or ROOT) / executable
    if not executable.is_file():
        return None
    from serve.intel_backend import canonical_model, context_tokens, engine_args, MODEL_PROFILES, TIEL_MODEL, QWEN_ENGINE_MODELS, QWEN4_MODEL
    from serve.intel_capabilities import probe_capabilities, validate_capabilities
    proof = probe_capabilities(cfg)
    model = canonical_model(cfg)
    required = None
    if not proof.legacy and model in QWEN_ENGINE_MODELS:
        required = {"scalar": [0, 8, 10, 11, 14, 21, 22, 23, 30]}
        if cfg.get("intel_profile", "generic") in MODEL_PROFILES.values():
            required.update(dp4a=[8, 10, 11, 14, 21, 22, 23], int8_xmx=[14, 21, 22])
        if model == TIEL_MODEL:
            for types in required.values():
                types.append(18)
    elif not proof.legacy:
        selected_path = model_path(cfg)
        if selected_path is not None and selected_path.is_file():
            from serve.gguf_reader import GGUFFile
            required = {"scalar": sorted({tensor.type_id for tensor in GGUFFile(selected_path).tensors})}
    requested_context = context_tokens(cfg)
    validate_capabilities(proof.report, model=model, profile=cfg.get("intel_profile", "generic"),
                          required_types=required, allow_legacy=allow_legacy,
                          requested_context="auto" if requested_context is None else requested_context,
                          require_images=cfg.get("vision_mode", "no") in ("gpu", "cpu"))
    launch_cfg = cfg
    if model == "gemma-4-26b-a4b-it":
        from serve.intel_gemma_mtp import bind, policy
        from serve.intel_capabilities import supports_gemma_mtp
        selected = policy(cfg)
        if selected["mode"] == "explicit" and selected["depth"] and not supports_gemma_mtp(proof.report):
            raise ValueError("The selected Intel runtime does not declare Gemma assistant MTP")
        launch_cfg = bind(cfg, proof)
    launch = engine_args(launch_cfg, allow_uninstalled=True)
    if "--prefill-mkl" in launch and not proof.report.get("build", {}).get("mkl") and not proof.legacy:
        raise ValueError("The selected Intel runtime does not compile the requested MKL path")
    kv_flag = "--kv" if model == QWEN4_MODEL else "--kv-type"
    kv = launch[launch.index(kv_flag) + 1]
    if kv not in proof.report["kv_types"]:
        raise ValueError("The selected Intel runtime does not support the requested KV format")
    return proof


def resolve_executable(cfg: dict) -> Path | None:
    """Resolve an existing engine, also finding a build made after API startup."""
    reject_retired_model(cfg.get("arch"), cfg.get("model_name"))
    from serve.backend import executable_backend
    def usable(path: Path) -> bool:
        if not path.is_file():
            return False
        native = executable_backend(path, cfg.get("lib_dirs") or []) if cfg.get("backend") else None
        return native is None or native == cfg["backend"]
    if cfg.get("exe"):
        path = Path(cfg["exe"]).expanduser()
        path = path if path.is_absolute() else Path(cfg.get("cwd") or ".") / path
        return path.resolve() if usable(path) else None
    suffix = ".exe" if os.name == "nt" else ""
    work = ROOT.with_name(ROOT.name + "-work")
    if cfg.get("backend") == "sycl":
        from serve.intel_backend import supports_model, canonical_model, QWEN_ENGINE_MODELS
        if not supports_model(cfg):
            return None
        if canonical_model(cfg) not in QWEN_ENGINE_MODELS:
            return None  # New families must select their own installed/runtime executable explicitly.
        for folder in (work / "build-intel", work / "build-intel/Release", ROOT / "bin"):
            candidate = folder / ("tinystrata-intel" + suffix)
            if usable(candidate):
                return candidate.resolve()
        return None
    name = NATIVE_ENGINE_NAMES.get(cfg.get("arch"), "tinystrata")
    backend_build = work / ("build-hip" if cfg.get("backend") == "hip" else "build")
    for folder in (backend_build, backend_build / "Release", work / "build-cuda-132" if cfg.get("backend") != "hip" else backend_build,
                   ROOT / "bin", ROOT / "build", ROOT / "build/Release"):
        candidate = folder / (name + suffix)
        if usable(candidate):
            return candidate.resolve()
    return None


def resolve_vision_executable(cfg: dict) -> Path | None:
    """The image encoder is built and installed alongside the engine."""
    selected = cfg.get("vision_exe") or (cfg.get("vision") or {}).get("exe")
    if selected:
        path = Path(selected).expanduser()
        path = path if path.is_absolute() else Path(cfg.get("cwd") or ".") / path
        if path.is_file():
            from serve.backend import executable_backend
            native = executable_backend(path, cfg.get("lib_dirs") or []) if cfg.get("backend") else None
            if native is None or native == cfg["backend"]:
                return path.resolve()
        return None
    engine = resolve_executable(cfg)
    if engine is not None:
        path = engine.with_name("tinystrata-vision" + (".exe" if os.name == "nt" else ""))
        if path.is_file():
            from serve.backend import executable_backend
            native = executable_backend(path, cfg.get("lib_dirs") or []) if cfg.get("backend") else None
            if native is None or native == cfg["backend"]:
                return path.resolve()
    return None


@lru_cache(maxsize=8)
def _artifact_digest(path: str, size: int, modified_ns: int, changed_ns: int) -> str:
    """Hash a legacy managed artifact once per file identity, without loading weights."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def migrate_managed_clover_model(cfg: dict, config_path: str | Path) -> dict:
    if cfg.get("arch") != "clover_moe":
        return cfg
    from serve.model_download import FIXED_CLOVER_MODEL, _LEGACY_CLOVER_MODEL

    legacy = _LEGACY_CLOVER_MODEL
    return _migrate_managed_artifact(cfg, config_path, (legacy.filename, legacy.size, legacy.sha256),
                                     FIXED_CLOVER_MODEL.filename)


def migrate_managed_model(cfg: dict, config_path: str | Path) -> dict:
    if cfg.get("arch") != "inkling2_loop":
        return migrate_managed_clover_model(cfg, config_path)
    source = cfg.get("model_source")
    if source == "local":
        return cfg
    from serve.model_download import FIXED_INKLING_MODEL, LEGACY_INKLING_MODELS
    current = model_path(cfg)
    if current is None or current.name == FIXED_INKLING_MODEL.filename:
        return cfg
    directory = Path(config_path).expanduser().resolve().parent / "model-files"
    old = next((asset for asset in LEGACY_INKLING_MODELS if current == directory / asset.filename), None)
    if source != "managed" and old is None:
        return cfg
    # Unmarked configs predate provenance. A user might have reused a fixed
    # filename for a custom model. Claim only a matching prior download.
    retained = old is not None and _matches_identity(current, old.size, old.sha256, verify=source != "managed")
    if source is None and current.exists() and not retained:
        return {**cfg, "model_source": "local"}
    new = {**cfg, "args": list(cfg["args"]), "model_source": "managed"}
    new["args"][new["args"].index("--model") + 1] = str(directory / FIXED_INKLING_MODEL.filename)
    if retained:
        new["inkling_previous_model"] = old.filename
    new.pop("tokenizer", None)
    if installed_model_path(new) is None:
        new["model_bootstrap"] = True
    return new


def _matches_identity(path: Path, size: int, sha256: str, *, verify: bool = True) -> bool:
    try:
        if not path.is_file():
            return False
        before = path.stat()
        if before.st_size != size:
            return False
        if not verify:
            return True
        signature = (before.st_size, before.st_mtime_ns, before.st_ctime_ns)
        if _artifact_digest(str(path), *signature) != sha256:
            return False
        # Do not adopt a file modified during verification.
        after = path.stat()
        return signature == (after.st_size, after.st_mtime_ns, after.st_ctime_ns)
    except OSError:
        return False


def qwen4_pack_path(config_path: str | Path, *, sycl=False) -> Path:
    from serve.model_download import FIXED_QWEN4_MODEL
    prefix = "qwen4-sycl" if sycl else "qwen4"
    return Path(config_path).expanduser().resolve().parent / "models" / f"{prefix}-{FIXED_QWEN4_MODEL.revision[:7]}"


def qwen4_mtp_pack_path(config_path: str | Path, *, sycl=False, updated=False) -> Path:
    from serve.model_download import QWEN4_MTP_REVISION
    name = f"mtp-{QWEN4_MTP_REVISION[:7]}" if updated else "mtp"
    return qwen4_pack_path(config_path, sycl=sycl) / name


def qwen4_pack_files(*, sycl=False):
    return (*QWEN4_PACK_FILES, QWEN4_SYCL_TRUNK) if sycl else QWEN4_PACK_FILES


def _qwen4_shards(config_path):
    from serve.model_download import FIXED_QWEN4_MODEL, FIXED_QWEN4_ENGRAM
    directory = Path(config_path).expanduser().resolve().parent / "model-files"
    return tuple((directory / spec.filename, spec) for spec in (FIXED_QWEN4_MODEL, FIXED_QWEN4_ENGRAM))


def _qwen4_file_stamp(path: Path, root: Path) -> list[int] | None:
    from serve.model_library import _checked
    info = _checked(path, root)
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns] if info is not None else None


def _qwen4_source_stamps(shards):
    stamps = {}
    for path, spec in shards:
        stamp = _qwen4_file_stamp(path, path.parent)
        if stamp is None or stamp[2] != spec.size:
            raise ValueError(f"The pinned Qwen4 shard is missing or incomplete: {spec.filename}")
        stamps[spec.filename] = {"sha256": spec.sha256, "file": stamp}
    return stamps


def _qwen4_pack_stamps(pack, names=QWEN4_PACK_FILES):
    files = {}
    for name in names:
        stamp = _qwen4_file_stamp(pack / name, pack.parent)
        if stamp is None or not stamp[2]:
            raise ValueError(f"Qwen4 preparation did not produce {name}")
        files[name] = stamp
    return files


def _qwen4_pack_ready(pack, sources, names=QWEN4_PACK_FILES, manifest=QWEN4_PACK_MANIFEST, version=None):
    marker = pack / manifest
    try:
        info = _qwen4_file_stamp(marker, pack.parent)
        if info is None or not 0 < info[2] <= 16 * 1024:
            return False
        record = json.loads(marker.read_text(encoding="utf-8"))
        return record == {"format": _QWEN4_PACK_FORMAT if version is None else version,
                          "sources": sources, "files": _qwen4_pack_stamps(pack, names)}
    except (OSError, ValueError):
        return False


def qwen4_trunk_ready(cfg: dict, config_path: str | Path | None) -> bool:
    """Check the verified GGUFs and their trunk pack without hashing."""
    if config_path is None or cfg.get("model_source") == "local":
        return False
    shards = _qwen4_shards(config_path)
    sycl = cfg.get("backend") == "sycl"
    pack = qwen4_pack_path(config_path, sycl=sycl)
    if (model_path(cfg) != shards[0][0] or cfg.get("qwen4_engram") != str(shards[1][0])
            or cfg.get("qwen4_pack") != str(pack) or cfg.get("tokenizer") != str(pack / "tokenizer")):
        return False
    try:
        return _qwen4_pack_ready(pack, _qwen4_source_stamps(shards), qwen4_pack_files(sycl=sycl))
    except (OSError, ValueError):
        return False


def _qwen4_mtp_sources(shards, *, updated=False):
    from serve.model_download import QWEN4_MTP_OVERLAY_SHA256
    first = _qwen4_source_stamps(shards)[shards[0][0].name]
    sources = {"model": first, "shortlist_sha256": _QWEN4_MTP_SHORTLIST_SHA256}
    if updated:
        sources["draft_sha256"] = QWEN4_MTP_OVERLAY_SHA256
    return sources


def _qwen4_mtp_ready(pack, sources):
    return _qwen4_pack_ready(pack, sources, QWEN4_MTP_FILES, QWEN4_MTP_MANIFEST, _QWEN4_MTP_FORMAT)


def qwen4_artifacts_ready(cfg: dict, config_path: str | Path | None) -> bool:
    """A managed model must have its required derived packs before it can run."""
    if not qwen4_trunk_ready(cfg, config_path):
        return False
    try:
        if not qwen4.managed_mtp(cfg):
            qwen4.mtp_pack(cfg)
            return True
        sycl = cfg.get("backend") == "sycl"
        for updated in (True, False):
            pack = qwen4_mtp_pack_path(config_path, sycl=sycl, updated=updated)
            if cfg.get("qwen4_mtp_pack") == str(pack):
                return _qwen4_mtp_ready(pack, _qwen4_mtp_sources(_qwen4_shards(config_path), updated=updated))
        return False
    except (OSError, ValueError):
        return False


def _qwen4_projector_path(config_path):
    from serve.model_download import FIXED_QWEN4_PROJECTOR
    model = _qwen4_shards(config_path)[0][0]
    return model.with_name(FIXED_QWEN4_PROJECTOR.filename)


def qwen4_projector_asset_ready(cfg: dict, config_path: str | Path) -> bool:
    """A matching verification receipt stays valid when the encoder is ejected."""
    from serve.model_download import FIXED_QWEN4_PROJECTOR
    path = _qwen4_projector_path(config_path)
    try:
        stamp = _qwen4_file_stamp(path, path.parent)
        return (stamp is not None and stamp[2] == FIXED_QWEN4_PROJECTOR.size
                and stamp == cfg.get("qwen4_vision_stamp"))
    except (OSError, ValueError):
        return False


def qwen4_projector_ready(cfg: dict, config_path: str | Path) -> bool:
    """Check the installed projection receipt and configured encoder without rehashing."""
    vision = cfg.get("vision")
    if (cfg.get("vision_mode") not in ("cpu", "gpu") or not isinstance(vision, dict)
            or vision.get("mmproj") != str(_qwen4_projector_path(config_path))
            or vision.get("model") != str(_qwen4_shards(config_path)[0][0])
            or not isinstance(vision.get("exe"), str)):
        return False
    try:
        return qwen4_projector_asset_ready(cfg, config_path) and Path(vision["exe"]).is_file()
    except (OSError, ValueError):
        return False


def qwen4_can_prepare_from_disk(cfg: dict, config_path: str | Path) -> bool:
    """Repair a verified saved bundle locally, including a cached projector."""
    if not qwen4_trunk_ready(cfg, config_path):
        return False
    if cfg.get("vision_mode", "no") == "no":
        return True
    from serve.model_download import FIXED_QWEN4_PROJECTOR
    path = _qwen4_projector_path(config_path)
    try:
        stamp = _qwen4_file_stamp(path, path.parent)
        return (stamp is not None and stamp[2] == FIXED_QWEN4_PROJECTOR.size and
                resolve_vision_executable(cfg) is not None)
    except (OSError, ValueError):
        return False


def _configure_qwen4_vision(cfg, config_path, model, projector, verified):
    from serve.model_download import FIXED_QWEN4_PROJECTOR
    from serve.tinyconfig import wants_vision_assets
    path = _qwen4_projector_path(config_path)
    if projector is not None and Path(projector).expanduser().resolve() != path:
        raise ValueError("Qwen4 requires the pinned F16 image projector")
    if cfg.get("vision_mode") == "no":
        if not wants_vision_assets(cfg):
            cfg.pop("qwen4_vision_stamp", None)
        elif projector is not None and verified:
            stamp = _qwen4_file_stamp(path, path.parent)
            if stamp is None or stamp[2] != FIXED_QWEN4_PROJECTOR.size:
                raise ValueError("The Qwen4 image projector changed during verification; retry the download")
            cfg["qwen4_vision_stamp"] = stamp
        return configure_vision(cfg, model, projector=projector)
    previous_stamp = _qwen4_file_stamp(path, path.parent)
    verified = (projector is not None and verified) or qwen4_projector_asset_ready(cfg, config_path)
    cfg = configure_vision(cfg, model, projector=path, verified=verified)
    if cfg.get("vision"):
        if _qwen4_file_stamp(path, path.parent) != previous_stamp:
            raise ValueError("The Qwen4 image projector changed during verification; retry the download")
        cfg["qwen4_vision_stamp"] = previous_stamp
    else:
        cfg.pop("qwen4_vision_stamp", None)
    return cfg


def _qwen4_tools(cfg, tool_dir):
    if tool_dir is not None:
        return Path(tool_dir)
    exe = resolve_executable(cfg)
    return exe.parent / "qwen4-tools" if exe is not None else None


def prepare_qwen4_pack(cfg: dict, config_path: str | Path, model: Path, engram: Path | None = None,
                       *, verified: bool = False, tool_dir: Path | None = None) -> Path:
    """Build in a private staging directory and record readiness after replacing all output files."""
    shards = _qwen4_shards(config_path)
    if cfg.get("model_source") == "local" or model != shards[0][0] or (engram is not None and engram != shards[1][0]):
        raise ValueError("Qwen4 requires the two pinned managed GGUF shards")
    sycl = cfg.get("backend") == "sycl"
    names = qwen4_pack_files(sycl=sycl)
    pack = qwen4_pack_path(config_path, sycl=sycl)
    sources = _qwen4_source_stamps(shards)
    if _qwen4_pack_ready(pack, sources, names):
        return pack
    if not verified:
        for path, spec in shards:
            if not _matches_identity(path, spec.size, spec.sha256):
                raise ValueError(f"Qwen4 SHA-256 verification failed: {spec.filename}")
        if _qwen4_source_stamps(shards) != sources:
            raise ValueError("The Qwen4 shards changed during verification; retry preparation")
    tools = _qwen4_tools(cfg, tool_dir)
    tool = tools / "prepare_qwen4.py" if tools is not None else None
    if tool is None or not tool.is_file():
        raise ValueError("The Qwen4 pack preparation tools are missing from the installed runtime")
    splitter = tool.with_name(qwen4.SYCL_SPLITTER) if sycl else None
    if splitter is not None and not splitter.is_file():
        raise ValueError("The Qwen4 Intel trunk preparation tool is missing from the installed runtime")
    _qwen4_file_stamp(pack / QWEN4_PACK_MANIFEST, pack.parent)
    pack.parent.mkdir(parents=True, exist_ok=True)
    if sycl:
        from serve.model_download import QWEN4_PACK_RESERVE_BYTES
        # The split writes one contiguous trunk from memory-mapped quantized
        # rows. Bound staging by the pinned source shard plus the ordinary pack.
        needed = shards[0][1].size + QWEN4_PACK_RESERVE_BYTES
        free = shutil.disk_usage(pack.parent).free
        if free < needed:
            raise OSError(f"Intel Qwen4 preparation needs {needed:,} free bytes for its GGUF trunk and pack; {free:,} are available")

    def prepare(tool, arguments):
        result = subprocess.run([sys.executable, str(tool), *map(str, arguments)],
                                cwd=tool.parent, stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if result.returncode:
            detail = result.stdout.strip().splitlines()
            raise ValueError(f"Qwen4 {tool.stem} failed: {detail[-1] if detail else result.returncode}")

    with tempfile.TemporaryDirectory(prefix="qwen4-prepare-", dir=pack.parent) as temporary:
        staging = Path(temporary)
        _extract_tokenizer(model, staging)
        weights = model
        if splitter is not None:
            weights = staging / QWEN4_SYCL_TRUNK
            prepare(splitter, ("--gguf", model, "--out", weights))
        prepare(tool, ("--gguf", weights, "--out", staging))
        _qwen4_pack_stamps(staging, names)
        if _qwen4_source_stamps(shards) != sources:
            raise ValueError("The Qwen4 shards changed during preparation; retry the download")
        for name in (*names, QWEN4_PACK_MANIFEST):
            _qwen4_file_stamp(pack / name, pack.parent)
        (pack / "tokenizer").mkdir(parents=True, exist_ok=True)
        for name in names:
            os.replace(staging / name, pack / name)
        record = {"format": _QWEN4_PACK_FORMAT, "sources": sources, "files": _qwen4_pack_stamps(pack, names)}
        marker = staging / QWEN4_PACK_MANIFEST
        marker.write_text(json.dumps(record), encoding="utf-8")
        os.replace(marker, pack / QWEN4_PACK_MANIFEST)
    return pack


def prepare_qwen4_artifacts(cfg: dict, config_path: str | Path, model: Path, engram: Path | None = None,
                            *, verified: bool = False, tool_dir: Path | None = None,
                            refresh_mtp: bool = False) -> tuple[Path, Path | None]:
    """Prepare trunk and managed drafter, preserving user-provided draft packs."""
    trunk = prepare_qwen4_pack(cfg, config_path, model, engram, verified=verified, tool_dir=tool_dir)
    if not qwen4.managed_mtp(cfg):
        return trunk, None
    sycl = cfg.get("backend") == "sycl"
    shards = _qwen4_shards(config_path)
    updated_pack = qwen4_mtp_pack_path(config_path, sycl=sycl, updated=True)
    updated_sources = _qwen4_mtp_sources(shards, updated=True)
    if _qwen4_mtp_ready(updated_pack, updated_sources):
        return trunk, updated_pack
    if refresh_mtp:
        from serve.model_download import download_qwen4_mtp_overlay
        try:
            with tempfile.TemporaryDirectory(prefix="qwen4-mtp-update-", dir=trunk) as temporary:
                overlay = Path(temporary) / "draft.bin"
                download_qwen4_mtp_overlay(overlay)
                _prepare_qwen4_mtp_pack(cfg, trunk, model, shards, updated_pack, tool_dir, overlay)
            return trunk, updated_pack
        except (OSError, ValueError) as error:
            print(f"[tinystrata] Qwen4 MTP update deferred: {error}", flush=True)
    pack = qwen4_mtp_pack_path(config_path, sycl=sycl)
    if not _qwen4_mtp_ready(pack, _qwen4_mtp_sources(shards)):
        _prepare_qwen4_mtp_pack(cfg, trunk, model, shards, pack, tool_dir)
    return trunk, pack


def _prepare_qwen4_mtp_pack(cfg, trunk, model, shards, pack, tool_dir, overlay=None):
    sources = _qwen4_mtp_sources(shards, updated=overlay is not None)
    tools = _qwen4_tools(cfg, tool_dir)
    if tools is None or not all((tools / name).is_file() for name in qwen4.MTP_TOOLS):
        raise ValueError("The installed runtime lacks the Qwen4 MTP preparation files")
    helper, shortlist = (tools / name for name in qwen4.MTP_TOOLS)
    if not _matches_identity(shortlist, _QWEN4_MTP_SHORTLIST_SIZE, _QWEN4_MTP_SHORTLIST_SHA256):
        raise ValueError("The packaged Qwen4 MTP shortlist failed verification; reinstall TinyStrata")
    with tempfile.TemporaryDirectory(prefix="qwen4-mtp-", dir=trunk) as temporary:
        staging = Path(temporary) / "pack"
        command = [sys.executable, str(helper), "--gguf", str(model), "--out", str(staging)]
        if overlay is not None:
            command += ["--mtp-overlay", str(overlay)]
        result = subprocess.run(command,
                                cwd=tools, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace",
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if result.returncode:
            detail = result.stdout.strip().splitlines()
            raise ValueError(f"Qwen4 MTP preparation failed: {detail[-1] if detail else result.returncode}")
        shutil.copyfile(shortlist, staging / qwen4.MTP_SHORTLIST)
        if not _matches_identity(staging / qwen4.MTP_SHORTLIST, _QWEN4_MTP_SHORTLIST_SIZE, _QWEN4_MTP_SHORTLIST_SHA256):
            raise ValueError("The packaged Qwen4 MTP shortlist changed during preparation")
        _qwen4_pack_stamps(staging, QWEN4_MTP_FILES)
        if _qwen4_mtp_sources(shards, updated=overlay is not None) != sources:
            raise ValueError("The Qwen4 model changed during MTP preparation; retry the download")
        for name in (*QWEN4_MTP_FILES, QWEN4_MTP_MANIFEST):
            _qwen4_file_stamp(pack / name, trunk)
        pack.mkdir(parents=True, exist_ok=True)
        for name in QWEN4_MTP_FILES:
            os.replace(staging / name, pack / name)
        record = {"format": _QWEN4_MTP_FORMAT, "sources": sources, "files": _qwen4_pack_stamps(pack, QWEN4_MTP_FILES)}
        marker = staging / QWEN4_MTP_MANIFEST
        marker.write_text(json.dumps(record), encoding="utf-8")
        os.replace(marker, pack / QWEN4_MTP_MANIFEST)


def _migrate_managed_artifact(cfg: dict, config_path: str | Path, legacy: tuple[str, int, str], filename: str) -> dict:
    """Advance only the former, verified managed default; retain every local selection.

    Older configs have no provenance. Infer it only from the exact managed path,
    size and checksum of the old pinned artifact. A missing old managed target
    can also advance; its incomplete download is left untouched. Explicit
    ``run.py --model`` selections carry model_source=local, even at that path.
    """
    if cfg.get("model_source") == "local":
        return cfg

    current = model_path(cfg)
    directory = Path(config_path).expanduser().resolve().parent / "model-files"
    old_name, old_size, old_sha = legacy
    if current is None or current != (directory / old_name).resolve():
        return cfg
    if current.exists() and not _matches_identity(current, old_size, old_sha):
        return cfg
    new = {**cfg, "args": list(cfg["args"]), "model_source": "managed"}
    target = directory / filename
    new["args"][new["args"].index("--model") + 1] = str(target)
    new.pop("tokenizer", None)
    if not target.is_file():
        new["model_bootstrap"] = True
    return new


def configure_download(cfg: dict, config_path: str | Path) -> dict:
    """Choose the managed destination locally, never from an HTTP request."""
    reject_retired_model(cfg.get("arch"), cfg.get("model_name"))
    from serve.model_download import manifest_for_arch

    args = cfg.get("args", [])
    if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
        raise ValueError("args must be a list of engine argument strings")
    cfg = migrate_managed_model(cfg, config_path)
    args = cfg["args"] if "args" in cfg else []
    new = {**cfg, "args": list(args)}
    directory = Path(config_path).expanduser().resolve().parent / "model-files"
    new["download_dir"] = str(directory)
    if "--model" not in new["args"]:
        artifact = manifest_for_arch(cfg.get("arch", "qwen35moe"), cfg.get("model_name"))
        new["args"].extend(("--model", str(directory / artifact.filename)))
        if cfg.get("arch") in ("clover_moe", "inkling2_loop", "qwen4exp"):
            new["model_source"] = "managed"
    elif cfg.get("arch") == qwen4.ARCH and "model_source" not in new:
        if model_path(new) == directory / manifest_for_arch(qwen4.ARCH).filename:
            new["model_source"] = "managed"
    return new


def _extract_tokenizer(model: Path, cache: Path) -> None:
    # The same extractor is used for local and API-downloaded model weights.
    from serve.gguf_reader import GGUFFile
    from serve.tokenizer import extract
    from serve.tinyconfig import MODEL_NAMES

    md = GGUFFile(model).metadata
    reject_retired_model(md.get("general.architecture"))
    if md.get("general.architecture") not in (*MODEL_NAMES, "inkling2"):
        raise ValueError(f"Unsupported GGUF model architecture: {md.get('general.architecture')}")
    if not md.get("tokenizer.chat_template"):
        raise ValueError("The GGUF does not contain its chat template")
    print("Extracting the model tokenizer and chat template ...", flush=True)
    extract(model, cache)


def save_settings(config_path: str | Path, cfg: dict) -> None:
    path = Path(config_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or config.load(path) != cfg:
        config.save(path, cfg)


def apply_vision_token_defaults(cfg: dict, vision: dict) -> None:
    """Fill the image-token limits used by the managed external encoder."""
    if cfg.get("arch") == "gemma4":
        vision.setdefault("max_tokens", 1120)
    if "vision_tokens" in cfg:
        vision["max_tokens"] = cfg["vision_tokens"]
    if cfg.get("arch") == "clover_moe":
        vision.setdefault("max_tokens", 4096)
        vision.setdefault("min_tokens", min(1024, vision["max_tokens"]))
        if "vision_tokens" in cfg:
            vision["min_tokens"] = min(vision["min_tokens"], cfg["vision_tokens"])


def _vision_projector_path(cfg, model, artifact):
    selected = cfg.get("vision_mmproj")
    path = Path(selected or Path(cfg["download_dir"]) / artifact.filename)
    if not selected and (cfg.get("backend") == "sycl" or cfg.get("arch") == "inkling2_loop") and not path.is_file():
        # An explicitly local model may keep its matching projector next to its weights.
        beside_model = model.with_name(artifact.filename)
        if beside_model.is_file():
            return beside_model
    return path


def installed_projector_available(cfg, config_path, artifact) -> bool:
    """Can an explicitly text-only profile enable images using local files?"""
    try:
        model = model_path(cfg)
        if model is None or not model.is_file():
            return False
        path = (_qwen4_projector_path(config_path) if cfg.get("arch") == "qwen4exp" else
                _vision_projector_path({"download_dir": config_path.parent / "model-files", **cfg}, model, artifact))
        return (path.is_file() and path.stat().st_size == artifact.size and
                (cfg.get("arch") == "inkling2_loop" or resolve_vision_executable(cfg) is not None))
    except (OSError, ValueError):
        return False


def configure_vision(cfg: dict, model: Path, *, projector: Path | None = None,
                     verified: bool = False) -> dict:
    """Apply the selected image mode with the pinned, verified projector.

    A GPU encoder starts and warms before the language engine, so its weights
    and workspace are included in the free-VRAM budget. Off needs no assets.
    """
    from serve.model_download import projector_for_arch
    from serve.tinyconfig import VISION_POLICY_VERSION, check_vision_options, disable_vision

    mode = check_vision_options(cfg)
    new = {**cfg, "args": [arg for arg in cfg["args"] if arg != "--vision"], "vision_mode": mode}
    previous = cfg.get("vision") or {}
    if not isinstance(previous, dict):
        raise ValueError("vision must be an object")
    if previous.get("exe") and not new.get("vision_exe"):
        new["vision_exe"] = previous["exe"]
    if projector is not None:
        new["vision_mmproj"] = str(projector)
    elif previous.get("mmproj") and not new.get("vision_mmproj"):
        new["vision_mmproj"] = previous["mmproj"]
    if mode == "no":
        new = disable_vision(new)
    if cfg.get("backend") == "sycl":
        from serve.intel_capabilities import supports_images
        from serve.intel_models import VISION_PROTOCOL, VISION_CONTRACT_VERSION
        from serve.intel_backend import canonical_model
        proof = validate_intel_executable(new)
        if proof is not None and supports_images(proof.report, canonical_model(new)):
            new["intel_vision_contract"] = {"version": VISION_CONTRACT_VERSION,
                "protocol": VISION_PROTOCOL, "model": canonical_model(new),
                "executable": proof.executable, "sha256": proof.sha256}
        else:
            new.pop("intel_vision_contract", None)
    if mode == "no":
        return new
    if cfg.get("backend") == "sycl" and not new.get("intel_vision_contract"):
        new.pop("vision", None)
        new["vision_download_required"] = True
        return new
    artifact = projector_for_arch(cfg.get("arch", "qwen35moe"), cfg.get("model_name"))
    if artifact is None:
        raise ValueError("This model has no supported image projector")
    explicit_projector = new.get("vision_mmproj")
    projector = _vision_projector_path(new, Path(model), artifact)
    native_vision = cfg.get("arch") == "inkling2_loop"
    if not explicit_projector and projector != Path(cfg["download_dir"]) / artifact.filename:
        verified = False
    encoder = None if native_vision else resolve_vision_executable(new)
    valid = projector.is_file() and projector.stat().st_size == artifact.size
    if valid and not verified:
        digest = hashlib.sha256()
        with projector.open("rb") as source:
            for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
                digest.update(block)
        valid = digest.hexdigest() == artifact.sha256
    if native_vision:
        if valid:
            new["inkling_vision"] = new["vision_mmproj"] = str(projector.resolve())
            new.pop("vision_download_required", None)
        else:
            new.pop("inkling_vision", None)
            new["vision_download_required"] = True
        return new
    if valid and encoder is not None:
        if cfg.get("backend") == "sycl":
            new["vision_mmproj"] = str(projector.resolve())
        new["vision"] = {**previous, "exe": str(encoder), "mmproj": str(projector.resolve()),
                         "model": str(model), "gpu": mode == "gpu"}
        if cfg.get("backend") == "sycl":
            new["vision"].update(backend="sycl", elastic=False)
        apply_vision_token_defaults(cfg, new["vision"])
        new["vision_policy_version"] = VISION_POLICY_VERSION
        new["args"].append("--vision")
        new.pop("vision_download_required", None)
    else:
        new.pop("vision", None)
        new["vision_download_required"] = True
    return new


def configure_vision_toggle(cfg: dict, config_path: Path, *, enabled: bool) -> dict:
    """Change the projector load mode without removing its files or rebuilding model packs."""
    from serve.tinyconfig import (CLOVER_VISION_POLICY_VERSION, check_vision_options, disable_vision)

    if not enabled:
        result = disable_vision(cfg)
        result["vision_resume_mode"] = check_vision_options(cfg)
        result["vision_resume_options"] = {name: value for name, value in (cfg.get("vision") or {}).items()
                                           if name not in ("exe", "mmproj", "model", "gpu", "backend")}
        if cfg.get("arch") == "clover_moe":
            result["clover_vision_policy_version"] = CLOVER_VISION_POLICY_VERSION
        return result

    model = model_path(cfg)
    if model is None or not model.is_file():
        raise ValueError("the model is not installed; install it before enabling images")
    result = dict(cfg)
    if check_vision_options(cfg) == "no":
        result["vision_mode"] = result.pop("vision_resume_mode", "gpu")
        options = result.pop("vision_resume_options", {})
        if options or result.get("vision_mmproj"):
            result["vision"] = {**options, "mmproj": result.get("vision_mmproj"),
                                "model": str(model), "exe": result.get("vision_exe")}
            if cfg.get("arch") == "inkling2_loop":
                result.pop("vision")
    if cfg.get("arch") == "qwen4exp":
        result = _configure_qwen4_vision(result, config_path, model, None, False)
    else:
        result = configure_vision(result, model)
    if not (result.get("vision") or result.get("inkling_vision")):
        raise ValueError("the image projector or vision executable is missing or invalid; prepare image support first")
    return result


def configure_assistant(cfg: dict, *, assistant: Path | None = None, verified: bool = False) -> dict:
    """Attach only the matching pinned QAT assistant to Gemma's native MTP path."""
    if cfg.get("backend") == "sycl":
        if cfg.get("model_name") != "gemma-4-26b-a4b-it":
            if assistant is not None or cfg.get("draft_model") or "--draft-model" in cfg.get("args", []):
                raise ValueError("Intel target-only text does not support an assistant model")
            return cfg
        from serve.intel_gemma_mtp import (POLICY, ASSISTANT, bind, policy, configured,
                                          assistant_path, verify_assistant, resolution)
        new = bind(cfg, validate_intel_executable(cfg))
        new["args"] = list(cfg["args"])
        new[POLICY] = policy(cfg)
        if not configured(new):
            if assistant is not None or cfg.get("draft_model") or "--draft-model" in cfg.get("args", []):
                raise ValueError("Intel target-only runtime does not declare a Gemma assistant")
            new.pop(ASSISTANT, None)
            return new
        if assistant is not None:
            new["draft_model"] = str(assistant)
            if "--draft-model" in new["args"]:
                at = new["args"].index("--draft-model")
                del new["args"][at:at + 2]
        path = assistant_path(new)
        new["draft_model"] = str(path)
        evidence, reason = verify_assistant(new, verified=verified)
        if evidence is None:
            new.pop(ASSISTANT, None)
            new["intel_gemma_mtp_unavailable_reason"] = reason
        else:
            new[ASSISTANT] = evidence
            new.pop("intel_gemma_mtp_unavailable_reason", None)
        depth = resolution(new)["requested_mtp"]
        args = new["args"]
        if "--mtp" in args:
            args[args.index("--mtp") + 1] = str(depth)
        else:
            args.extend(("--mtp", str(depth)))
        if evidence is not None and "--draft-model" not in args:
            args.extend(("--draft-model", str(path)))
        new["intel_gemma_mtp_resolution"] = resolution(new)
        if depth and evidence is None:
            new["assistant_download_required"] = True
            import sys
            print(f"[tinystrata] Intel Gemma assistant unavailable: {reason}; using target-only MTP0", file=sys.stderr)
        else:
            new.pop("assistant_download_required", None)
        return new
    if cfg.get("arch") != "gemma4":
        return cfg
    from serve.model_download import FIXED_GEMMA4_ASSISTANT as artifact

    new = {**cfg, "args": list(cfg["args"])}
    args = new["args"]
    configured = args[args.index("--draft-model") + 1] if "--draft-model" in args[:-1] else cfg.get("draft_model")
    path = Path(assistant or configured or Path(cfg["download_dir"]) / artifact.filename).expanduser()
    if not path.is_absolute():
        path = Path(cfg.get("cwd") or ROOT) / path
    path = path.resolve()
    new["draft_model"] = str(path)
    if "--draft-model" in args[:-1]:
        args[args.index("--draft-model") + 1] = str(path)
    else:
        args.extend(("--draft-model", str(path)))
    enabled = config.value_of(new, "mtp") not in (None, 0)
    valid = path.is_file() and path.stat().st_size == artifact.size
    if enabled and valid and not verified:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
                digest.update(block)
        valid = digest.hexdigest() == artifact.sha256
    if enabled and not valid:
        new["assistant_download_required"] = True
    else:
        new.pop("assistant_download_required", None)
    return new


def prepare_installed_model(cfg: dict, config_path: str | Path, model_path: str | Path, *,
                            projector: Path | None = None, projector_verified: bool = False,
                            assistant: Path | None = None, assistant_verified: bool = False,
                            engram: Path | None = None, engram_verified: bool = False,
                            refresh_qwen4_mtp: bool = False) -> dict:
    """Extract a verified/downloaded or local GGUF tokenizer, then save settings.

    A missing executable does not prevent downloading or preparing the model.
    The API can remain available until the engine has been built/configured.
    """
    path = Path(config_path).expanduser().resolve()
    model = Path(model_path).expanduser().resolve()
    if not model.is_file():
        raise ValueError(f"TinyStrata model not found: {model}")
    if cfg.get("arch") == "inkling2_loop" and cfg.get("model_source") != "local":
        from serve.model_download import FIXED_INKLING_MODEL
        if ((cfg.get("model_source") == "managed" and model.name != FIXED_INKLING_MODEL.filename) or
                (model.name == FIXED_INKLING_MODEL.filename and model.stat().st_size != FIXED_INKLING_MODEL.size)):
            raise ValueError("The managed Inkling weights must match the pinned IQ3 revision")
    actual_arch = model_architecture(model)
    if actual_arch != cfg.get("arch", "qwen35moe"):
        raise ValueError("The GGUF architecture differs from this configuration; use --model-family with a separate config")
    if actual_arch == "qwen4exp":
        new = shared_library_dirs(configure_download(cfg, path))
        pack, draft = prepare_qwen4_artifacts(new, path, model, engram, verified=engram_verified,
                                             refresh_mtp=refresh_qwen4_mtp)
        new["args"][new["args"].index("--model") + 1] = str(model)
        log = "engine-intel-qwen4.log" if cfg.get("backend") == "sycl" else "engine-qwen4.log"
        new.update(qwen4_pack=str(pack), qwen4_engram=str(_qwen4_shards(path)[1][0]),
                   tokenizer=str(pack / "tokenizer"), model_source="managed", vision_mode=cfg.get("vision_mode", "no"),
                   log=str(path.parent / log))
        if draft is not None:
            new["qwen4_mtp_pack"] = str(draft)
        else:
            new.pop("qwen4_mtp_pack", None)
        exe = resolve_executable(new)
        if exe is not None:
            new["exe"] = str(exe)
            if cfg.get("model_bootstrap") is not True:
                new.pop("model_bootstrap", None)
        else:
            new["model_bootstrap"] = True
        new = _configure_qwen4_vision(new, path, model, projector, projector_verified)
        if new.get("vision_download_required"):
            new["model_bootstrap"] = True
        save_settings(path, new)
        return new
    if cfg.get("backend") == "sycl":
        from serve.gguf_reader import GGUFFile
        from serve.intel_backend import canonical_model, QWEN_MODEL, TIEL_MODEL, TARGET_ONLY_MODELS
        from serve.model_download import TIEL_MODEL_FILENAME, manifest_for_arch
        metadata = GGUFFile(model).metadata
        selected = canonical_model(cfg)
        name = str(metadata.get("general.name", ""))
        if (selected == QWEN_MODEL and "qwen3.6" not in name.lower() or
                selected == TIEL_MODEL and (name != "Ornith-1.5-35B" or model.name != TIEL_MODEL_FILENAME)):
            raise ValueError("The Intel GGUF identity does not match the selected pinned Qwen3.6 or Tiel artifact")
        if selected in TARGET_ONLY_MODELS:
            artifact = manifest_for_arch(actual_arch, selected)
            if model.name != artifact.filename or model.stat().st_size != artifact.size:
                raise ValueError("The Intel GGUF does not match the selected pinned family artifact")
        validate_intel_executable(cfg)
    st = model.stat()
    identity = f"{model}\n{st.st_size}\n{st.st_mtime_ns}"
    cache = path.parent / "models" / hashlib.sha256(identity.encode()).hexdigest()[:16]
    tokenizer = cache / "tokenizer"
    required = TOKENIZER_FILES + (("merges.json",) if actual_arch == "gemma4" else ())
    if not all((tokenizer / name).is_file() for name in required):
        _extract_tokenizer(model, cache)
    if not all((tokenizer / name).is_file() for name in required):
        raise ValueError("The GGUF tokenizer extraction did not produce all required files")
    new = shared_library_dirs(configure_download(cfg, path))
    args = new["args"]
    args[args.index("--model") + 1] = str(model)
    new["tokenizer"] = str(tokenizer)
    from serve.intel_models import MODEL_LOGS
    log_name = (MODEL_LOGS[selected] if cfg.get("backend") == "sycl" else "engine-tiel-coder.log" if cfg.get("model_name") == "tiel-coder-35b-a3b" else
                {"lfm2moe": "engine-lfm2.log", "gemma4": "engine-gemma4.log",
                 "clover_moe": "engine-clover.log", "inkling2_loop": "engine-inkling2.log"}.get(actual_arch, "engine.log"))
    new["log"] = str(path.parent / log_name)
    exe = resolve_executable(new)
    if exe is not None:
        new["exe"] = str(exe)
        # A downloaded model is not ready until the native engine reaches READY.
        # Keep the control API available across restarts after a load failure.
        if cfg.get("model_bootstrap") is not True:
            new.pop("model_bootstrap", None)
    else:
        new["model_bootstrap"] = True
    new = configure_vision(new, model, projector=projector, verified=projector_verified)
    new = configure_assistant(new, assistant=assistant, verified=assistant_verified)
    save_settings(path, new)
    return new
