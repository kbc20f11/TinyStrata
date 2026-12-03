"""Prepare the pinned AMD runtime directly from AMD's published wheel archives."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
from urllib.parse import urlparse
from urllib.request import urlopen
import zipfile

from serve.hip_runtime import MANIFEST, PROOF, _BUNDLE_FILE, _MATH_FILES, _native_proof, hip_imports, resolve_hip_runtime


AMD_TARGETS = {0x7550: "gfx1201", 0x7551: "gfx1201", 0x7590: "gfx1200"}


def targets_on_this_computer() -> set[str]:
    from serve.windows_gpu_memory import dxgi_adapters

    return {AMD_TARGETS[a["device_id"]] for a in dxgi_adapters()
            if a["vendor_id"] == 0x1002 and a["device_id"] in AMD_TARGETS}


def relative_path(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if (path.as_posix() != name or path.is_absolute() or
            re.search(r'[:\\\x00]', name) or any(part in (".", "..") or part.endswith((".", " ")) for part in path.parts)):
        raise ValueError(f"Unexpected AMD runtime path: {name}")
    return path


def digest(file: Path) -> str:
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def recipe(app: Path) -> dict:
    plan = json.loads((app / "hip-runtime-assets.json").read_text(encoding="utf-8-sig"))
    if plan.get("schema") != 1 or set(plan["architectures"]) != set(AMD_TARGETS.values()):
        raise ValueError("Invalid AMD runtime asset list")
    identities = []
    for wheel in plan["wheels"]:
        url = urlparse(wheel["url"])
        if (url.scheme != "https" or url.hostname != "nightly.repo.amd.com"
                or relative_path(wheel["name"]).name != wheel["name"] or not wheel["name"].endswith(".whl")
                or not re.fullmatch(r"[0-9a-f]{64}", wheel["sha256"]) or type(wheel["bytes"]) is not int
                or wheel["bytes"] < 1 or wheel["archive_root"] not in ("_rocm_sdk_core", "_rocm_sdk_libraries")):
            raise ValueError("Invalid AMD wheel identity")
        identities.append((wheel["architecture"], wheel["archive_root"]))
        for name in [*wheel["files"], *wheel["directories"]]:
            relative_path(name)
    if len(identities) != 4 or set(identities) != {
        (None, "_rocm_sdk_core"), (None, "_rocm_sdk_libraries"),
        ("gfx1200", "_rocm_sdk_libraries"), ("gfx1201", "_rocm_sdk_libraries"),
    }:
        raise ValueError("The AMD runtime recipe must cover both RDNA 4 targets")
    return plan


def verified_wheel(cache: Path, wheel: dict) -> Path:
    archive = cache / wheel["name"]
    if archive.is_file() and archive.stat().st_size == wheel["bytes"] and digest(archive) == wheel["sha256"]:
        return archive
    staging = archive.with_suffix(".pending")
    try:
        print(f"Downloading AMD runtime component {wheel['name']}", flush=True)
        with urlopen(wheel["url"], timeout=120) as response, staging.open("wb") as file:
            remaining = wheel["bytes"]
            checksum = hashlib.sha256()
            while block := response.read(min(1024 * 1024, remaining + 1)):
                if len(block) > remaining:
                    raise ValueError(f"Unexpected AMD wheel size for {wheel['name']}")
                remaining -= len(block)
                checksum.update(block)
                file.write(block)
        if remaining or checksum.hexdigest() != wheel["sha256"]:
            raise ValueError(f"AMD wheel failed size or SHA-256 verification: {wheel['name']}")
        staging.replace(archive)
    finally:
        staging.unlink(missing_ok=True)
    return archive


def extract_wheel(archive: Path, sdk: Path, wheel: dict, hashes: dict, expected_files: set[str]) -> None:
    prefix = wheel["archive_root"] + "/"
    files = set(wheel["files"])
    folders = tuple(directory.rstrip("/") + "/" for directory in wheel["directories"])
    found = set()
    with zipfile.ZipFile(archive) as package:
        for entry in package.infolist():
            if not entry.filename.startswith(prefix) or entry.is_dir():
                continue
            name = entry.filename[len(prefix):]
            matched = tuple(folder for folder in folders if name.startswith(folder))
            if name not in files and not matched:
                continue
            target = sdk.joinpath(*relative_path(name).parts)
            if name not in expected_files or name in found:
                raise ValueError(f"AMD component is absent from the native build receipt: {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                with package.open(entry) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output, 1024 * 1024)
            if digest(target) != hashes[name]:
                raise ValueError(f"AMD runtime component failed SHA-256 verification: {name}")
            found.add(name)
    if expected_files != found:
        raise ValueError(f"AMD wheel is missing its expected runtime files: {archive.name}")


def reuse_runtime(previous: Path | None, sdk: Path, files: set[str], hashes: dict) -> bool:
    if previous is None or not previous.is_dir() or previous.resolve() != previous.absolute():
        return False
    source = {name: previous.joinpath(*relative_path(name).parts) for name in files}
    if any(not path.is_file() or path.resolve() != path.absolute() or digest(path) != hashes[name]
           for name, path in source.items()):
        return False
    for name, path in source.items():
        target = sdk.joinpath(*relative_path(name).parts)
        if not target.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
        if digest(target) != hashes[name]:
            raise ValueError(f"AMD runtime changed during setup: {name}")
    return True


def prepare_runtime(app: Path, build: Path, cache: Path, *, previous: Path | None = None,
                    all_targets: bool = False) -> None:
    plan = recipe(app)
    targets = set(plan["architectures"]) if all_targets else targets_on_this_computer()
    if not targets:
        raise ValueError("Setup could not find a supported Radeon RDNA 4 GPU")
    report = json.loads((app / "hip-build.json").read_text(encoding="utf-8-sig"))
    hashes = report["runtime"]
    cache.mkdir(parents=True, exist_ok=True)
    sdk = build / "hip-sdk"
    for wheel in plan["wheels"]:
        if wheel["architecture"] is not None and wheel["architecture"] not in targets:
            continue
        files = set(report["runtime_wheels"][wheel["name"]])
        if not files or not files <= hashes.keys():
            raise ValueError("Incomplete AMD runtime file inventory")
        if not reuse_runtime(previous, sdk, files, hashes):
            archive = verified_wheel(cache, wheel)
            extract_wheel(archive, sdk, wheel, hashes, files)
    libraries = sdk / "bin"
    runtime = plan["hip_runtime"]
    core = [dll for dll in sorted(libraries.glob("*.dll")) if _BUNDLE_FILE.fullmatch(dll.name)]
    for dll in core:
        shutil.copy2(dll, build / dll.name)
    manifest = {"schema": 2, "runtime_dll": runtime, "sdk_root": "hip-sdk", "lib_dirs": ["hip-sdk/bin"],
                "files": [{"name": dll.name, "sha256": digest(dll)} for dll in core],
                "dependencies": [{"path": name, "sha256": digest(libraries / name)}
                                 for name in sorted(_MATH_FILES) if (libraries / name).is_file()]}
    (build / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (build / PROOF).write_bytes(_native_proof(manifest, build))
    for name in plan["binaries"]:
        exe = build / name
        if hip_imports(exe) != (runtime,):
            raise ValueError(f"{exe.name} uses an unexpected AMD runtime")
        resolve_hip_runtime(exe, (libraries,))
