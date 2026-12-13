"""Pinned Windows x64 CPU server for the optional Japanese proofreader.

Only the packager and source installer call stage(). Checking availability at
runtime is local and never installs software or loads a model.
"""

from __future__ import annotations

import hashlib
import stat
import sys
from functools import lru_cache
from pathlib import Path


DIRECTORY = "proofread-cpu"
VERSION = "b13045"
ZIP_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{VERSION}/llama-{VERSION}-bin-win-cpu-x64.zip"
ZIP_SHA256 = "02c73a47eb518f9ccb4b1f6bff6e37114da92013d7397df17fc2ab4c9b5145b6"
ZIP_SIZE = 25_634_548
# No RPC service, GPU backend, CLI tools or weights.
FILES = sorted([
    "llama-server.exe", "llama-server-impl.dll", "llama-common.dll", "llama.dll",
    "mtmd.dll", "ggml.dll", "ggml-base.dll", "libomp.dll", "LICENSE-LLVM-OpenMP",
    *(f"ggml-cpu-{cpu}.dll" for cpu in (
        "alderlake", "cannonlake", "cascadelake", "cooperlake", "haswell", "icelake",
        "ivybridge", "piledriver", "sandybridge", "sapphirerapids", "skylakex", "sse42",
        "x64", "zen4")),
])
# SHA-256 of the concatenated binary SHA-256 digests in FILES order.
FILES_SHA256 = "76d622dc41da141d10e5de2082d5e8ddd43a05d6b37e8123a206930a8c117ba7"

# The upstream release archive omits the llama.cpp MIT notice.
NOTICE = """Gemma 4 E2B QAT Q4_0 — Google, Apache License 2.0
https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf
https://www.apache.org/licenses/LICENSE-2.0
LLVM OpenMP — see LICENSE-LLVM-OpenMP

llama.cpp b13045 — https://github.com/ggml-org/llama.cpp
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def runtime_path() -> Path:
    source = Path(__file__).resolve().parents[1]
    # PowerShell installs have a private environment outside their immutable
    # source tree. The packaged API and UI share the server in their GPU ZIP.
    if (source / "install.ps1").is_file() and sys.prefix != sys.base_prefix:
        return Path(sys.prefix) / f"{DIRECTORY}-{VERSION}" / "llama-server.exe"
    return source / DIRECTORY / "llama-server.exe"


def _stamp(path: Path, *, directory: bool = False) -> tuple:
    info = path.lstat()
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    if not kind(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise OSError(f"Unexpected proofreader path: {path.name}")
    return info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino


@lru_cache(maxsize=2)
def _valid(directory: Path, stamps: tuple) -> bool:
    digest = hashlib.sha256()
    for name in FILES:
        with (directory / name).open("rb") as stream:
            file_hash = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                file_hash.update(block)
            digest.update(file_hash.digest())
    return (digest.hexdigest() == FILES_SHA256
            and (directory / "NOTICE.txt").read_bytes().replace(b"\r\n", b"\n") == NOTICE.encode("utf-8"))


def runtime_ready(directory: Path | None = None) -> bool:
    directory = directory or runtime_path().parent
    try:
        _stamp(directory, directory=True)
        if {p.name for p in directory.iterdir()} != {*FILES, "NOTICE.txt"}:
            return False
        stamps = tuple(_stamp(directory / name) for name in (*FILES, "NOTICE.txt"))
        return _valid(directory, stamps)
    except OSError:
        return False


def stage(directory: Path, archive: Path | None = None) -> None:
    """Install the fixed CPU build into a new directory, only after verification."""
    import io
    import tempfile
    import urllib.request
    import zipfile

    if runtime_ready(directory):
        return
    if directory.exists() or directory.is_symlink():
        raise ValueError(f"Unexpected existing proofreader directory: {directory}")
    with (archive.open("rb") if archive else urllib.request.urlopen(ZIP_URL, timeout=90)) as response:
        data = response.read(ZIP_SIZE + 1)
    if len(data) != ZIP_SIZE or hashlib.sha256(data).hexdigest() != ZIP_SHA256:
        raise ValueError("Unexpected SHA-256 for the Windows llama.cpp CPU archive")
    with tempfile.TemporaryDirectory(dir=directory.parent, prefix=".proofread-") as scratch:
        staged = Path(scratch) / DIRECTORY
        staged.mkdir()
        with zipfile.ZipFile(io.BytesIO(data)) as package:
            for name in FILES:
                (staged / name).write_bytes(package.read(name))
        (staged / "NOTICE.txt").write_bytes(NOTICE.encode("utf-8"))
        if not runtime_ready(staged):
            raise ValueError("Unexpected files in the staged llama.cpp CPU runtime")
        staged.rename(directory)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true", help="Stage the pinned runtime for a source installation.")
    parser.add_argument("--archive", type=Path, help="Use a downloaded llama.cpp CPU ZIP.")
    args = parser.parse_args()
    if args.install:
        try:
            stage(runtime_path().parent, args.archive)
        except (OSError, ValueError) as error:
            parser.exit(1, f"Qwen4 の日本語清書用ランタイムをインストールできませんでした。{error}\n")
    if not runtime_ready():
        parser.exit(1, "Qwen4 の日本語清書用ランタイムが未導入または破損しています。\n")
