"""Resolve the published B390 profiles for the portable Windows API."""

import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess

from serve.intel_models import (
    CLOVER_MODEL, GEMMA_MODEL, LFM_MODEL, MODEL_CONFIGS, MODEL_PROFILES, QWEN4_MODEL, QWEN4_PROFILE, QWEN_MODEL,
    TIEL_MODEL, VISION_MODELS,
)


INTEL_FAMILIES = {"qwen36": QWEN_MODEL, "gemma4": GEMMA_MODEL, "lfm2": LFM_MODEL,
                  "clover": CLOVER_MODEL, "tiel": TIEL_MODEL, "qwen4": QWEN4_MODEL}
INTEL_CONFIGS = {family: MODEL_CONFIGS[model] for family, model in INTEL_FAMILIES.items()}


def _load_receipt(root: Path) -> dict:
    record = json.loads((root / "TinyStrata" / "intel-build.json").read_text(encoding="utf-8"))
    if (not isinstance(record, dict) or record.get("schema") != 1 or record.get("backend") != "sycl"
            or not isinstance(record.get("profiles"), dict)):
        raise ValueError("Invalid portable B390 runtime receipt.")
    return record


def _runtime(root: Path, family: str, record: dict | None = None) -> tuple[dict, str, Path]:
    model = INTEL_FAMILIES.get(family)
    if model is None:
        raise ValueError(f"The portable B390 runtime does not support {family}.")
    profile = MODEL_PROFILES[model]
    if record is None:
        record = _load_receipt(root)
    entry = record["profiles"].get(profile)
    if not isinstance(entry, dict) or entry.get("model") != model or entry.get("aot_target") != "intel_gpu_ptl_h":
        raise ValueError(f"Invalid portable Intel runtime profile {profile}.")
    relative = entry.get("stage")
    if (not isinstance(relative, str) or not re.fullmatch(r"intel-stages/b390-[a-z0-9-]+", relative)
            or entry.get("vision") is not (model in VISION_MODELS)):
        raise ValueError(f"Invalid portable Intel runtime stage for {profile}.")
    stage = (root / "TinyStrata-work" / relative).resolve()
    if not stage.is_relative_to((root / "TinyStrata-work" / "intel-stages").resolve()):
        raise ValueError(f"Portable Intel runtime stage escapes the installation for {profile}.")
    return entry, profile, stage


def _check_sha256(path: Path, expected: str) -> None:
    with path.open("rb") as payload:
        if hashlib.file_digest(payload, "sha256").hexdigest() != expected:
            raise ValueError(f"Invalid SHA-256 for portable Intel payload {path.name}.")


def available_families(root: Path, record: dict | None = None) -> tuple[str, ...]:
    record = _load_receipt(root) if record is None else record
    present = set(record["profiles"])
    supported = set(MODEL_PROFILES.values())
    if not supported - {QWEN4_PROFILE} <= present <= supported:
        raise ValueError("The portable Intel receipt does not cover the expected model profiles.")
    return tuple(family for family, model in INTEL_FAMILIES.items() if MODEL_PROFILES[model] in present)


def verify_intel_package(root: Path) -> None:
    """Recheck package data after extraction, without loading a driver or GPU."""
    record = _load_receipt(root)
    version = json.loads((root / "TinyStrata" / "VERSION.json").read_text(encoding="utf-8"))
    revision = version["revision"]
    built = record.get("native_source") == "source-build"
    if (record.get("api_revision") != revision or not re.fullmatch("[a-f0-9]{40}", revision)
            or (not built and record.get("native_source") != "pinned-intel-runtime-catalog")
            or (built and (record.get("revision") != revision or QWEN4_PROFILE not in record["profiles"]))):
        raise ValueError("The portable Intel receipt does not match the API source revision.")
    inspected = {}
    for family in available_families(root, record):
        entry, profile, stage = _runtime(root, family, record)
        if built:
            expected_stage = "b390-qwen36" if family in ("clover", "tiel") else profile
            if (entry["stage"] != f"intel-stages/{expected_stage}" or entry.get("native_compile_commit") != revision
                    or (entry["vision"] and entry.get("encoder_compile_commit") != revision)):
                raise ValueError(f"Wrong Intel source build for {profile}.")
        if stage not in inspected:
            manifest_path = stage / ".tinystrata-intel-runtime.json"
            _check_sha256(manifest_path, entry["manifest_sha256"])
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("Backend") != "sycl" or manifest.get("State") != "staged":
                raise ValueError(f"Invalid staged manifest for {profile}.")
            if built and (manifest.get("native_compile_commit") != revision
                          or manifest.get("staging_source_commit") != revision
                          or (entry["vision"] and (manifest.get("encoder_compile_commit") != revision
                              or manifest["VisionEncoder"].get("EncoderCompileCommit") != revision))):
                raise ValueError(f"Intel manifest revision mismatch for {profile}.")
            inventory = {}
            for file in manifest["Files"]:
                name = file["RelativePath"]
                relative = PurePosixPath(name)
                payload = stage.joinpath(*relative.parts).resolve()
                if (not relative.parts or relative.as_posix() != name or ".." in relative.parts
                        or not payload.is_relative_to(stage) or name in inventory
                        or payload.stat().st_size != file["Bytes"]):
                    raise ValueError(f"Invalid Intel staged payload for {profile}.")
                inventory[name] = file["Sha256"]
                _check_sha256(payload, inventory[name])
            actual = {item.relative_to(stage).as_posix() for item in stage.rglob("*") if item.is_file()}
            if actual != set(inventory) | {manifest_path.name}:
                raise ValueError(f"The portable Intel payload inventory is inconsistent for {profile}.")
            inspected[stage] = (entry["manifest_sha256"], inventory)
        manifest_sha, inventory = inspected[stage]
        if (manifest_sha != entry["manifest_sha256"]
                or inventory.get("tinystrata-intel.exe") != entry["executable_sha256"]
                or (inventory.get("tinystrata-vision.exe") if entry["vision"] else None)
                    != entry.get("encoder_executable_sha256")
                or ("tinystrata-vision.exe" in inventory) != entry["vision"]):
            raise ValueError(f"The Intel runtime receipt does not match its payload for {profile}.")
        if family == "qwen4":
            plan = json.loads((root / "TinyStrata" / "qwen4-runtime-assets.json").read_text(encoding="utf-8"))
            expected_tools = {f"qwen4-tools/{name}" for name in (*plan["qwen4_tools"], *plan["intel_qwen4_extra_tools"])}
            if ({name for name in inventory if name.startswith("qwen4-tools/")} != expected_tools
                    or inventory.get("qwen4-tools/draft_vocab.bin") != plan["qwen4_draft_vocab_sha256"]):
                raise ValueError("The portable Intel Qwen4 runtime lacks its verified preparation tools.")


def intel_launch_args(root: Path, family: str, vision: str | None = None) -> list[str]:
    """Supply native paths to run.py while respecting its stored vision mode."""
    entry, profile, stage = _runtime(root, family)
    exe = stage / "tinystrata-intel.exe"
    if not exe.is_file():
        raise ValueError(f"The portable Intel engine is missing for {profile}.")
    args = ["--backend", "sycl", "--model-family", family, "--intel-profile", profile,
            "--exe", str(exe), "--lib-dir", str(stage)]
    if entry["vision"]:
        image = stage / "tinystrata-vision.exe"
        if not image.is_file():
            raise ValueError(f"The portable Intel image encoder is missing for {profile}.")
        args.extend(("--vision-exe", str(image)))
    if vision is not None:
        if vision not in ("gpu", "no") or (vision == "gpu" and not entry["vision"]):
            raise ValueError(f"Unsupported image mode for Intel profile {profile}.")
        args.extend(("--vision", vision))
    return args


def confirm_b390_device(root: Path) -> None:
    """Verify the selected Intel device on the target computer after extraction."""
    from serve.intel_capabilities import capability_environment, probe_capabilities, validate_capabilities

    entry, profile, stage = _runtime(root, "gemma4")
    exe = str(stage / "tinystrata-intel.exe")
    cfg = {"backend": "sycl", "cwd": str(stage), "exe": exe, "lib_dirs": [str(stage)]}
    digest = entry.get("executable_sha256")
    if not isinstance(digest, str):
        raise ValueError("The portable Intel runtime is missing its executable digest.")
    try:
        native = probe_capabilities(cfg, expected_sha256=digest)
        validate_capabilities(native.report, model=GEMMA_MODEL, profile=profile)
        if native.report["build"]["aot_target"] != "intel_gpu_ptl_h":
            raise ValueError("Unexpected Intel AOT target.")
        result = subprocess.run([exe, "--device-info", "--device", "0"], env=capability_environment(cfg),
                                cwd=stage, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                encoding="utf-8", errors="strict", timeout=10, check=True,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if len(result.stdout) > 65536:
            raise ValueError("Oversized Intel device report.")
        report = json.loads(result.stdout)
        probe_capabilities(cfg, expected_sha256=digest)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        raise ValueError("The Intel Arc B390 could not be verified. Check the installed Intel graphics driver.") from error
    if (not isinstance(report, dict) or report.get("schema") != 1 or report.get("backend") != "sycl"
            or report.get("device_index") != 0 or report.get("vendor_id") != 0x8086
            or report.get("device_id") != 0xB082 or report.get("architecture") != "panther_lake_xe3"
            or report.get("integrated") is not True):
        raise ValueError("The selected Intel GPU is not the supported Arc B390 device.")
