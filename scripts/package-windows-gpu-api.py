"""Assemble a model-free Windows API package for RDNA 4 or Intel B390."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile


_spec = importlib.util.spec_from_file_location("windows_api", Path(__file__).with_name("package-windows-api.py"))
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)
HIP_PLAN_FILE = base.ROOT / "cmake" / "windows-api-hip.json"
HIP_PLAN = json.loads(HIP_PLAN_FILE.read_text(encoding="utf-8"))
QWEN4_TOOLS_PLAN = base.ROOT / "cmake" / "windows-api-cuda.json"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def link_or_copy(path, target):
    """Avoid a second multi-GB copy of the Intel DLLs on the build runner."""
    try:
        os.link(path, target)
    except OSError:
        shutil.copy2(path, target)


def verify_hip(native: Path, receipt: dict, revision: str) -> None:
    targets = HIP_PLAN["architectures"]
    if (receipt.get("revision") != revision or receipt.get("architectures") != targets
            or receipt.get("rocm") != HIP_PLAN["rocm"]
            or set(receipt.get("binaries", {})) != set(HIP_PLAN["binaries"])):
        raise ValueError("HIP build receipt does not cover the RDNA 4 binaries at the API revision")
    for name, binary in receipt["binaries"].items():
        if binary.get("architectures") != targets:
            raise ValueError(f"HIP build receipt lacks both RDNA 4 targets for {name}")
        if sha256(native / "bin" / name) != binary["sha256"]:
            raise ValueError(f"HIP build receipt SHA-256 mismatch for {name}")
    base.verify_qwen4_tools(native / "bin" / "qwen4-tools", receipt.get("qwen4_tools"), HIP_PLAN, "HIP")


def stage(root: Path, native: Path, backend: str, embedded_python: Path | None,
          proofread_archive: Path | None = None) -> None:
    source, version = base.stage_api_source(root)
    receipt_file = native / ("hip-build.json" if backend == "hip" else "intel-build.json")
    receipt = json.loads(receipt_file.read_text(encoding="utf-8-sig"))
    shutil.copy2(receipt_file, source)
    (source / "package-runtime.json").write_text(
        json.dumps({"schema": 1, "backend": backend}) + "\n", encoding="utf-8")
    for filename in ("portable_api.py", "portable_hip.py" if backend == "hip" else "portable_intel.py"):
        shutil.copy2(base.ROOT / "installer" / filename, source)
    work = root / "TinyStrata-work"
    if backend == "hip":
        verify_hip(native, receipt, version["revision"])
        build = work / "build-hip"
        build.mkdir(parents=True)
        for name in HIP_PLAN["binaries"]:
            shutil.copy2(native / "bin" / name, build)
        tools = build / "qwen4-tools"
        tools.mkdir()
        for name in HIP_PLAN["qwen4_tools"]:
            shutil.copy2(native / "bin" / "qwen4-tools" / name, tools)
        for file in (native / "redist").iterdir():
            if file.is_file() and file.suffix.lower() == ".dll":
                shutil.copy2(file, build)
        base.required_files([build], base.CRT_REQUIRED)
        licenses = native / "share" / "licenses"
        base.required_files([licenses], base.NATIVE_NOTICES)
        shutil.copytree(licenses, source / "licenses")
        shutil.copy2(HIP_PLAN_FILE, source / "hip-runtime-assets.json")
        base.proofreader.stage(source / base.proofreader.DIRECTORY, proofread_archive)
    else:
        if (receipt.get("backend") != "sycl" or receipt.get("native_source") != "source-build"
                or receipt.get("api_revision") != version["revision"] or receipt.get("revision") != version["revision"]
                or "b390-qwen4" not in receipt["profiles"]):
            raise ValueError("Intel staging receipt does not match the API source revision")
        # Only include verified stage payloads. The builder's own build.json stays in CI.
        for profile in ("b390-qwen36", "b390-gemma4", "b390-lfm25", "b390-qwen4"):
            stage_path = Path("intel-stages") / profile
            shutil.copytree(native / stage_path, work / stage_path, copy_function=link_or_copy)
        shutil.copy2(QWEN4_TOOLS_PLAN, source / "qwen4-runtime-assets.json")
    base.prepare_python(root / "python", embedded_python, qwen4=True)


def verify_archive(archive: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="tinystrata-win-gpu-") as scratch:
        root = Path(scratch) / "日本語 の展開先"
        with zipfile.ZipFile(archive) as package:
            if any(Path(name).suffix.lower() in (".gguf", ".safetensors") for name in package.namelist()):
                raise ValueError("A model weight was included in the Windows API ZIP")
            package.extractall(root)
        python = str(root / "python" / "python.exe")
        app = root / "TinyStrata"
        if json.loads((app / "package-runtime.json").read_text(encoding="utf-8"))["backend"] == "hip":
            base.verify_proofreader(root)
        elif (app / base.proofreader.DIRECTORY).exists():
            raise ValueError("The Intel runtime must not bundle a CPU proofreader")
        subprocess.run([python, "-B", str(app / "portable_api.py"), "--verify-package"], cwd=app, check=True)
        work = root / "TinyStrata-work"
        tools = work / "build-hip" / "qwen4-tools"
        intel_qwen4 = (app / "qwen4-runtime-assets.json").is_file()
        if intel_qwen4:
            receipt = json.loads((app / "intel-build.json").read_text(encoding="utf-8-sig"))
            tools = work / receipt["profiles"]["b390-qwen4"]["stage"] / "qwen4-tools"
        if tools.is_dir():
            names = ("prepare_qwen4.py", "prepare_qwen4_mtp.py", "iq_pack.py")
            if intel_qwen4:
                names += ("qwen4_split_gguf.py",)
            for name in names:
                subprocess.run([python, "-B", str(tools / name), "--help"], cwd=app, check=True,
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, timeout=15)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("hip", "sycl"), required=True)
    parser.add_argument("--native-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--embedded-python", type=Path)
    parser.add_argument("--proofread-archive", type=Path, help="local copy of the pinned Windows llama.cpp CPU ZIP")
    args = parser.parse_args()
    try:
        base.write_package(args.output, lambda root: stage(
            root, args.native_dir, args.backend, args.embedded_python, args.proofread_archive), verify_archive)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError, zipfile.BadZipFile) as error:
        parser.exit(1, f"Windows API packaging failed: {error}\n")
    print(f"Windows API package: {args.output.resolve()}")


if __name__ == "__main__":
    main()
