"""Package the prebuilt Windows CUDA API in the portable runtime layout."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import os
import re
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile


ROOT = Path(__file__).resolve().parents[1]
_proofread_spec = importlib.util.spec_from_file_location("proofread_runtime", ROOT / "serve" / "proofread_runtime.py")
proofreader = importlib.util.module_from_spec(_proofread_spec)
_proofread_spec.loader.exec_module(proofreader)
PYTHON_VERSION = "3.12.10"
PYTHON_EMBED_URL = f"https://www.python.org/ftp/python/{PYTHON_VERSION}/python-{PYTHON_VERSION}-embed-amd64.zip"
PYTHON_EMBED_SHA256 = "4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3"
API_FILES = ("run.py", "requirements.txt", "LICENSE", "NOTICE")
CUDA_BUILD_PLAN = json.loads((ROOT / "cmake" / "windows-api-cuda.json").read_text(encoding="utf-8"))
NATIVE_FILES = tuple(CUDA_BUILD_PLAN["binaries"])
QWEN4_TOOLS = tuple(CUDA_BUILD_PLAN["qwen4_tools"])
CUDA_DLLS = ("cudart64_13.dll", "cublas64_13.dll", "cublasLt64_13.dll")
CRT_REQUIRED = ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll", "vcomp140.dll")
CRT_PATTERNS = ("msvcp140*.dll", "vcruntime140*.dll", "vcomp140.dll", "concrt140.dll", "vccorlib140.dll")
NATIVE_NOTICES = ("TinyStrata/LICENSE", "TinyStrata/NOTICE", "TinyStrata/ggml/LICENSE",
                  "TinyStrata/FlashInfer/FlashInfer-BSD-3-Clause.txt", "TinyStrata/strata-inkling/LICENSE",
                  "TinyStrata/strata-inkling/zstd/LICENSE", "TinyStrata/strata-qwen4/LICENSE",
                  "TinyStrata/strata-qwen4/ggml/LICENSE")
CUDA_NOTICES = ("cuda_cudart/LICENSE", "libcublas/LICENSE")


def stamp_product_version(path: Path, pattern: str, prefix: str, *, mark_prerelease: bool = False) -> None:
    """The tag belongs to the packaged copy. Never modify the checkout."""
    tag = os.environ.get("TINYSTRATA_RELEASE_TAG", "")
    if not tag:
        return
    version = tag.removesuffix("-beta.1")
    if not re.fullmatch(r"v[0-9]+(?:\.[0-9]+){3}", version):
        raise ValueError("Expected a four-part Windows release tag")
    data, count = re.subn(pattern, prefix + version[1:] + '"', path.read_text(encoding="utf-8"))
    if count != 1:
        raise ValueError(f"Missing or ambiguous product version in {path}")
    if mark_prerelease:
        data, count = re.subn(r"(?m)^PRODUCT_PRERELEASE = (?:True|False)$",
                              f"PRODUCT_PRERELEASE = {tag != version}", data)
        if count != 1:
            raise ValueError(f"Missing or ambiguous prerelease flag in {path}")
    path.write_text(data, encoding="utf-8", newline="\n")


def source_version() -> dict[str, str]:
    revision, date, subject = subprocess.check_output(
        ["git", "-c", "i18n.logOutputEncoding=UTF-8", "show", "-s", "--format=%H%n%cI%n%s", "HEAD"],
        cwd=ROOT, encoding="utf-8").strip().split("\n", 2)
    return {"revision": revision, "date": date, "subject": subject}


def required_files(directories: list[Path], names: tuple[str, ...]) -> list[Path]:
    files = []
    for name in names:
        path = next((directory / name for directory in directories if (directory / name).is_file()), None)
        if path is None:
            searched = ", ".join(map(str, directories))
            raise ValueError(f"Missing {name} in {searched}")
        files.append(path)
    return files


def redistributable_crt(root: Path) -> list[Path]:
    directories = [root, *sorted((root / "x64").glob("Microsoft.VC*.CRT")),
                   *sorted((root / "x64").glob("Microsoft.VC*.OpenMP"))]
    required_files(directories, CRT_REQUIRED)
    files = {}
    for directory in directories:
        for pattern in CRT_PATTERNS:
            for path in directory.glob(pattern):
                if path.is_file():
                    files.setdefault(path.name.lower(), path)
    return list(files.values())


def prepare_python(target: Path, archive: Path | None, *, qwen4: bool = False) -> None:
    if archive is None:
        with urllib.request.urlopen(PYTHON_EMBED_URL, timeout=60) as response:
            data = response.read()
    else:
        data = archive.read_bytes()
    if hashlib.sha256(data).hexdigest() != PYTHON_EMBED_SHA256:
        raise ValueError("Embedded Python archive has an unexpected SHA-256")
    # The downloaded ZIP is trusted after matching the pinned digest above.
    with zipfile.ZipFile(io.BytesIO(data)) as embedded:
        embedded.extractall(target)
    (target / "python312._pth").write_text(
        "python312.zip\n.\nLib\\site-packages\n..\\TinyStrata\n", encoding="utf-8")
    extras = ["-r", str(ROOT / "cmake" / "qwen4-requirements.txt")] if qwen4 else []
    subprocess.run([
        sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-compile",
        "--only-binary=:all:", "--platform", "win_amd64", "--python-version", "3.12",
        "--implementation", "cp", "--abi", "cp312", "--target", str(target / "Lib" / "site-packages"),
        "-r", str(ROOT / "requirements.txt"), *extras,
    ], check=True)


def stage_api_source(target: Path) -> tuple[Path, dict[str, str]]:
    source = target / "TinyStrata"
    source.mkdir()
    for name in API_FILES:
        shutil.copy2(ROOT / name, source)
    shutil.copytree(ROOT / "serve", source / "serve",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    stamp_product_version(source / "serve" / "__init__.py", r'(?m)^PRODUCT_VERSION = "[0-9.]+"',
                          'PRODUCT_VERSION = "', mark_prerelease=True)
    version = source_version()
    (source / "COMMIT").write_text(version["revision"] + "\n", encoding="utf-8")
    (source / "VERSION.json").write_text(json.dumps(version, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return source, version


def verify_qwen4_tools(directory: Path, tools, plan: dict, backend: str) -> None:
    if not isinstance(tools, dict) or set(tools) != set(plan["qwen4_tools"]):
        raise ValueError(f"{backend} build receipt does not cover the Qwen4 packer files")
    if tools["draft_vocab.bin"] != plan["qwen4_draft_vocab_sha256"]:
        raise ValueError("The Qwen4 draft vocabulary does not match the pinned source")
    for name, expected in tools.items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"{backend} build receipt SHA-256 mismatch for Qwen4 tool {name}")


def verify_native_receipt(receipt_bytes: bytes, binaries: Path, revision: str) -> None:
    receipt = json.loads(receipt_bytes.decode("utf-8-sig"))
    if not isinstance(receipt, dict) or receipt.get("revision") != revision:
        raise ValueError("CUDA build receipt does not match the API source revision")
    if receipt.get("nvcc") != CUDA_BUILD_PLAN["nvcc"]:
        raise ValueError("CUDA build receipt does not match the distribution compiler")
    if receipt.get("architectures") != CUDA_BUILD_PLAN["architectures"]:
        raise ValueError("CUDA build receipt does not cover the distribution architectures")
    entries = receipt.get("binaries")
    if not isinstance(entries, dict) or set(entries) != set(NATIVE_FILES):
        raise ValueError("CUDA build receipt does not cover the packaged binaries")
    for name, required in CUDA_BUILD_PLAN["binaries"].items():
        entry = entries[name]
        sass = entry.get("sass") if isinstance(entry, dict) else None
        if not isinstance(sass, list) or any(architecture not in sass for architecture in required):
            raise ValueError(f"CUDA build receipt is missing native machine code for {name}")
        digest = hashlib.sha256()
        with (binaries / name).open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != entry.get("sha256"):
            raise ValueError(f"CUDA build receipt SHA-256 mismatch for {name}")
    verify_qwen4_tools(binaries / "qwen4-tools", receipt.get("qwen4_tools"), CUDA_BUILD_PLAN, "CUDA")


def stage_package(target: Path, build_dir: Path, cuda_bin: Path, vc_redist: Path,
                  embedded_python: Path | None, require_verified_native: bool,
                  cuda_licenses: Path | None, proofread_archive: Path | None = None) -> None:
    native = required_files([build_dir], NATIVE_FILES)
    cuda = required_files([cuda_bin / "x64", cuda_bin], CUDA_DLLS)
    crt = redistributable_crt(vc_redist)
    source, version = stage_api_source(target)

    native_receipt = build_dir.parent / "cuda-build.json"
    native_licenses = build_dir.parent / "share" / "licenses"
    cuda_root = cuda_bin.parent.parent if cuda_bin.name.lower() == "x64" else cuda_bin.parent
    cuda_licenses = cuda_licenses or cuda_root / "licenses"
    if require_verified_native:
        required_files([native_licenses], NATIVE_NOTICES)
        required_files([cuda_licenses], CUDA_NOTICES)
    if native_licenses.is_dir():
        shutil.copytree(native_licenses, source / "licenses")
    if cuda_licenses.is_dir():
        shutil.copytree(cuda_licenses, source / "licenses" / "NVIDIA")

    build = target / "TinyStrata-work" / "build"
    runtime = target / "TinyStrata-work" / "runtime"
    build.mkdir(parents=True)
    runtime.mkdir()
    for path in native + crt:
        shutil.copy2(path, build)
    qwen4_tools = build / "qwen4-tools"
    qwen4_tools.mkdir()
    for path in required_files([build_dir / "qwen4-tools"], QWEN4_TOOLS):
        shutil.copy2(path, qwen4_tools)
    if require_verified_native or native_receipt.is_file():
        receipt_bytes = native_receipt.read_bytes()
        if require_verified_native:
            verify_native_receipt(receipt_bytes, build, version["revision"])
        (source / native_receipt.name).write_bytes(receipt_bytes)
    for path in cuda:
        shutil.copy2(path, runtime)
    proofreader.stage(source / proofreader.DIRECTORY, proofread_archive)
    prepare_python(target / "python", embedded_python, qwen4=True)


def verify_proofreader(root: Path) -> None:
    source = root / "TinyStrata"
    for command in ([root / "python" / "python.exe", "-B", source / "serve" / "proofread_runtime.py"],
                    [source / proofreader.DIRECTORY / "llama-server.exe", "--version"]):
        subprocess.run(command, cwd=source, check=True, stdin=subprocess.DEVNULL, timeout=20)


def smoke_archive(archive: Path) -> None:
    """Run the unpacked API in the portable runtime layout."""
    if os.name != "nt":
        raise ValueError("Windows is required for the API startup smoke test")
    with tempfile.TemporaryDirectory(prefix="tinystrata-smoke-") as directory:
        root = Path(directory) / "日本語 の展開先"
        with zipfile.ZipFile(archive) as package:
            package.extractall(root)
        verify_proofreader(root)
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        state = Path(directory) / "日本語 の設定" / "config-gemma4.json"
        work = root / "TinyStrata-work"
        source = root / "TinyStrata"
        command = [str(root / "python" / "python.exe"), "-B", str(source / "run.py"),
                   "--backend", "cuda", "--model-family", "gemma4", "--config", str(state),
                   "--exe", str(work / "build" / "tinystrata-gemma4.exe"),
                   "--vision-exe", str(work / "build" / "tinystrata-vision.exe"),
                   "--lib-dir", str(work / "runtime"), "--host", "127.0.0.1", "--port", str(port)]
        log_path = Path(directory) / "startup.log"
        ready = False
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with log_path.open("wb") as log:
            process = subprocess.Popen(command, cwd=source, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT,
                                       creationflags=subprocess.CREATE_NO_WINDOW)
            try:
                deadline = time.monotonic() + 30
                while time.monotonic() < deadline and process.poll() is None:
                    try:
                        with opener.open(f"http://127.0.0.1:{port}/health", timeout=1) as response:
                            health = json.load(response)
                    except (OSError, ValueError):
                        time.sleep(0.25)
                        continue
                    ready = (health.get("service") == "strata" and health.get("status") == "ok"
                             and health.get("model") == "gemma-4-26b-a4b-it" and health.get("loaded") is False)
                    break
            finally:
                if process.poll() is None:
                    subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                                   capture_output=True, timeout=8, creationflags=subprocess.CREATE_NO_WINDOW)
                    process.wait(timeout=5)
        if not ready:
            raise ValueError("Extracted API did not start with Gemma unloaded:\n"
                             + log_path.read_text(encoding="utf-8", errors="replace"))
        if json.loads(state.read_text(encoding="utf-8"))["model_bootstrap"] is not True:
            raise ValueError("Model-less API startup did not write the requested configuration")
        if next(root.rglob("*.gguf"), None) is not None:
            raise ValueError("Model weights appeared inside the unpacked portable runtime")
        print("Verified the extracted API starts with Gemma unloaded under a Japanese path.")
        qwen4_tools = work / "build" / "qwen4-tools"
        for name in ("prepare_qwen4.py", "prepare_qwen4_mtp.py", "iq_pack.py"):
            check = subprocess.run([command[0], "-B", str(qwen4_tools / name), "--help"],
                                   cwd=source, stdin=subprocess.DEVNULL, capture_output=True,
                                   timeout=15, creationflags=subprocess.CREATE_NO_WINDOW)
            if check.returncode:
                output = (check.stdout + check.stderr).decode("utf-8", errors="replace")
                raise ValueError(f"Extracted Qwen4 packer could not start ({name}):\n{output}")
        print("Verified the Qwen4 packer and its dependencies under the same Japanese path.")


def package(output: Path, build_dir: Path, cuda_bin: Path, vc_redist: Path,
            embedded_python: Path | None = None, smoke: bool = False,
            require_verified_native: bool = False, cuda_licenses: Path | None = None,
            proofread_archive: Path | None = None) -> None:
    def stage(root):
        stage_package(root, build_dir, cuda_bin, vc_redist, embedded_python,
                      require_verified_native, cuda_licenses, proofread_archive)

    write_package(output, stage, smoke_archive if smoke else None)


def write_package(output, stage_files, validate=None):
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="tinystrata-package-") as stage, tempfile.NamedTemporaryFile(
        dir=output.parent, suffix=".zip", delete=False,
    ) as temporary:
        pending = Path(temporary.name)
        temporary.close()  # Windows must release the temporary file before ZipFile opens it.
        try:
            root = Path(stage)
            stage_files(root)
            with zipfile.ZipFile(pending, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
                for path in sorted(root.rglob("*")):
                    if path.is_file():
                        archive.write(path, path.relative_to(root).as_posix())
            if validate is not None:
                validate(pending)
            os.replace(pending, output)
        finally:
            pending.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True, help="validated native staging bin directory")
    parser.add_argument("--cuda-bin", type=Path, required=True, help="CUDA Toolkit bin or bin/x64 directory")
    parser.add_argument("--cuda-licenses", type=Path, help="CUDA component notices (defaults to the toolkit's licenses directory)")
    parser.add_argument("--vc-redist", type=Path, default=os.environ.get("VCToolsRedistDir"),
                        help="VC redistributable root or directory of app-local DLLs (defaults to VCToolsRedistDir)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--embedded-python", type=Path, help="already downloaded official Python ZIP")
    parser.add_argument("--proofread-archive", type=Path, help="local copy of the pinned Windows llama.cpp CPU ZIP")
    parser.add_argument("--smoke", action="store_true", help="verify a clean extraction by starting the real API")
    parser.add_argument("--require-verified-native", action="store_true",
                        help="require the matching CUDA build receipt and bundled notices for release candidates")
    args = parser.parse_args()
    if args.vc_redist is None:
        parser.error("Provide --vc-redist or run from a Visual Studio Developer environment")
    try:
        package(args.output, args.build_dir, args.cuda_bin, args.vc_redist, args.embedded_python,
                smoke=args.smoke, require_verified_native=args.require_verified_native, cuda_licenses=args.cuda_licenses,
                proofread_archive=args.proofread_archive)
    except (OSError, ValueError, subprocess.SubprocessError, zipfile.BadZipFile) as error:
        parser.exit(1, f"Windows API packaging failed: {error}\n")
    print(f"Windows API package: {args.output.resolve()}")


if __name__ == "__main__":
    main()
