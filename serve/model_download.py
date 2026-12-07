"""Download TinyStrata's pinned model artifacts without an inference process.

This module accepts no model URL, repository, filename or destination from an
HTTP request.  The manifest is deliberately fixed; its private override exists
only so the transfer protocol can be exercised with a local HTTP fixture.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import shutil
from tempfile import SpooledTemporaryFile
import threading
import time
from typing import Callable, Iterable
import urllib.request
import uuid


@dataclass(frozen=True)
class _Manifest:
    repo: str
    revision: str
    filename: str
    size: int
    sha256: str
    url: str


MODEL_REPO = "unsloth/Qwen3.6-35B-A3B-MTP-GGUF"
MODEL_REVISION = "5bc3e238d916f48a861bac2f8a1990a0e9b7e98d"
MODEL_FILENAME = "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf"
MODEL_SIZE = 14_069_266_720
# Pinned Hugging Face LFS SHA-256 from the repository manifest.
MODEL_SHA256 = "36f9ec0e4c775f6efd3a61c1ea76f0875128469c3d012e3d9e2495a90e7a7150"
FIXED_MODEL = _Manifest(
    MODEL_REPO, MODEL_REVISION, MODEL_FILENAME, MODEL_SIZE, MODEL_SHA256,
    f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{MODEL_FILENAME}?download=true",
)
MMPROJ_FILENAME = "mmproj-F16.gguf"
MMPROJ_SIZE = 899_283_584
MMPROJ_SHA256 = "71f3cbc1f7cc0f30d09d41cfa924c0060827ebc33bf15ace7e86661e856f0160"
FIXED_MMPROJ = _Manifest(
    MODEL_REPO, MODEL_REVISION, MMPROJ_FILENAME, MMPROJ_SIZE, MMPROJ_SHA256,
    f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{MMPROJ_FILENAME}?download=true",
)

QWEN4_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
QWEN4_REVISION = "a1d33fca9a3f7cab8a959f600ff3afb9a02d3aa3"
QWEN4_UPSTREAM_STEM = "Qwen4-35B-A3B-UD-IQ3_XXS"
# Leave room for the canonical dense pack, tokenizer and embedded drafter.
QWEN4_PACK_RESERVE_BYTES = 1536 * 1024**2


# Dec 7 official draft update. The main shard's target tensors, Engram and
# projector are identical; keep the managed base filenames and receipts.
QWEN4_BASE_DOWNLOAD_REVISION = "85a51187d937d87d799be9a10fa30732ee31432c"
QWEN4_MTP_REVISION = "9bf175881f7277a5721b020e78d42b0983b07cb1"
QWEN4_MTP_OVERLAY_SHA256 = "05cb20f2a2d2b78535ddf8fdd2a3463feb179c9904f117d1584dd90516bfad7f"
_QWEN4_MTP_START = 16_024_929_376
_QWEN4_MTP_END = 16_511_721_568
QWEN4_MTP_OVERLAY_SIZE = _QWEN4_MTP_END - _QWEN4_MTP_START


def download_qwen4_mtp_overlay(path: Path) -> None:
    """Fetch only the pinned MTP tensor range into the caller's staging directory."""
    stem = QWEN4_UPSTREAM_STEM
    filename = f"UD-IQ3_XXS/{stem}-00001-of-00002.gguf"
    byte_range = f"{_QWEN4_MTP_START}-{_QWEN4_MTP_END - 1}"
    url = f"https://huggingface.co/{QWEN4_REPO}/resolve/{QWEN4_MTP_REVISION}/{filename}?download=true"
    request = urllib.request.Request(url, headers={
        "Range": f"bytes={byte_range}", "Accept-Encoding": "identity",
    })
    digest = hashlib.sha256()
    with urllib.request.urlopen(request, timeout=8) as response:
        expected_range = f"bytes {byte_range}/{FIXED_QWEN4_MODEL.size}"
        if response.status != 206 or response.headers.get("Content-Range") != expected_range:
            raise ValueError("The Qwen4 MTP server returned an unexpected byte range")
        with path.open("xb") as output:
            remaining = QWEN4_MTP_OVERLAY_SIZE
            while remaining:
                chunk = response.read(min(remaining, 8 * 1024**2))
                if not chunk:
                    raise ValueError("The Qwen4 MTP update is incomplete")
                digest.update(chunk)
                output.write(chunk)
                remaining -= len(chunk)
            if response.read(1):
                raise ValueError("The Qwen4 MTP update exceeded its expected size")
    if digest.hexdigest() != QWEN4_MTP_OVERLAY_SHA256:
        raise ValueError("The Qwen4 MTP update failed SHA-256 verification")


def _qwen4_shard(index: int, size: int, sha256: str) -> _Manifest:
    suffix = f"-{index:05d}-of-00002.gguf"
    return _Manifest(
        QWEN4_REPO, QWEN4_REVISION, f"{QWEN4_UPSTREAM_STEM}-{QWEN4_REVISION[:7]}{suffix}", size, sha256,
        f"https://huggingface.co/{QWEN4_REPO}/resolve/{QWEN4_BASE_DOWNLOAD_REVISION}/UD-IQ3_XXS/{QWEN4_UPSTREAM_STEM}{suffix}?download=true",
    )


FIXED_QWEN4_MODEL = _qwen4_shard(1, 17_214_963_808,
    "5dd9d1b30830d9573649aa1d2d2e5a6533e2f6c8eba27bd6e042c6a2adb50ecb")
FIXED_QWEN4_ENGRAM = _qwen4_shard(2, 11_520_258_240,
    "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4")
FIXED_QWEN4_PROJECTOR = _Manifest(
    QWEN4_REPO, QWEN4_REVISION, f"Qwen4-35B-A3B-mmproj-F16-{QWEN4_REVISION[:7]}.gguf", 899_283_200,
    "3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6",
    f"https://huggingface.co/{QWEN4_REPO}/resolve/{QWEN4_BASE_DOWNLOAD_REVISION}/mmproj-F16.gguf?download=true",
)

# Tiel uses the qwen35moe engine, but its own trained Ornith MTP head,
# Sharp template/tokenizer and Ornith vision projector. Model identity must
# stay separate from architecture; do not substitute Qwen's managed files.
TIEL_MODEL_REPO = "peculiar-ragdoll/Tiel-Coder-35B-A3B-GGUF-MTP"
TIEL_MODEL_REVISION = "bb5f3f441849fc24c2d9037c310bc995404bfa0c"
TIEL_MODEL_FILENAME = "Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf"
TIEL_MODEL_SIZE = 13_600_579_424
TIEL_MODEL_SHA256 = "a4d8ffc7f030466c67db289543871a8f9e6d5340241b300c09fbaf16642273ca"
FIXED_TIEL_MODEL = _Manifest(
    TIEL_MODEL_REPO, TIEL_MODEL_REVISION, TIEL_MODEL_FILENAME, TIEL_MODEL_SIZE, TIEL_MODEL_SHA256,
    f"https://huggingface.co/{TIEL_MODEL_REPO}/resolve/{TIEL_MODEL_REVISION}/{TIEL_MODEL_FILENAME}?download=true",
)
TIEL_MMPROJ_FILENAME = "mmproj-BF16.gguf"
TIEL_MMPROJ_SIZE = 902_822_016
TIEL_MMPROJ_SHA256 = "d9ce31026d1cb1f3f8d5152e2e2a014d9d2b302b6c93a7dc07bb0a0487f52837"
FIXED_TIEL_MMPROJ = _Manifest(
    TIEL_MODEL_REPO, TIEL_MODEL_REVISION, TIEL_MMPROJ_FILENAME, TIEL_MMPROJ_SIZE, TIEL_MMPROJ_SHA256,
    f"https://huggingface.co/{TIEL_MODEL_REPO}/resolve/{TIEL_MODEL_REVISION}/{TIEL_MMPROJ_FILENAME}?download=true",
)

LFM2_MODEL_REPO = "LiquidAI/LFM2.5-24B-A2B-GGUF"
LFM2_MODEL_REVISION = "d790f111166905bfb36a81e12a403701ac23a1ca"
LFM2_MODEL_FILENAME = "LFM2.5-24B-A2B-Q4_K_M.gguf"
LFM2_MODEL_SIZE = 14_526_258_464
LFM2_MODEL_SHA256 = "d3334405b96228eb9908cdebb5c6194908f2da64282bda852afc3a3910c64e7d"
FIXED_LFM2_MODEL = _Manifest(
    LFM2_MODEL_REPO, LFM2_MODEL_REVISION, LFM2_MODEL_FILENAME, LFM2_MODEL_SIZE, LFM2_MODEL_SHA256,
    f"https://huggingface.co/{LFM2_MODEL_REPO}/resolve/{LFM2_MODEL_REVISION}/{LFM2_MODEL_FILENAME}?download=true",
)

INKLING_MODEL_REPO = "unsloth/Inkling-2-Mini-GGUF"
INKLING_MODEL_REVISION = "19bf97a66719d0165f6f8082a9d59581912a3863"
INKLING_MODEL_UPSTREAM_FILENAME = "Inkling-2-Mini-UD-IQ3_XXS.gguf"
# The earlier IQ3 revision used the same upstream filename. Keep its file and
# any resumable partial separate from the current pinned bytes.
INKLING_MODEL_FILENAME = f"{Path(INKLING_MODEL_UPSTREAM_FILENAME).stem}-{INKLING_MODEL_REVISION[:7]}.gguf"
FIXED_INKLING_MODEL = _Manifest(
    INKLING_MODEL_REPO, INKLING_MODEL_REVISION, INKLING_MODEL_FILENAME, 11_663_310_784,
    "fd9ccedae17c1bb89744612fbb46730b5275f2a342133d0419776bd1ae311657",
    f"https://huggingface.co/{INKLING_MODEL_REPO}/resolve/{INKLING_MODEL_REVISION}/{INKLING_MODEL_UPSTREAM_FILENAME}?download=true",
)
LEGACY_INKLING_MODELS = (
    _Manifest(INKLING_MODEL_REPO, "800c946d7b9c830c86290df49afbbe91db8455f5",
              INKLING_MODEL_UPSTREAM_FILENAME, 11_663_309_504,
              "bd7ef0865adf119b5183e45e741c629bafa649769b33b5ebf689bb4bcc4690d6", ""),
    _Manifest(INKLING_MODEL_REPO, "800c946d7b9c830c86290df49afbbe91db8455f5",
              "Inkling-2-Mini-UD-IQ4_XS.gguf", 15_733_755_232,
              "a861d21e7c6d7bc69d8cdcdfb9eb195fd37ef1cd2ab31499db61cd7d30d9b3a1", ""),
)
INKLING_VISION_REPO = "strata-engine/Inkling-2-Mini-Strata"
INKLING_VISION_REVISION = "04996a1e2c45009b6a04f2af126cb6bdb2ba3587"
INKLING_VISION_FILENAME = "Inkling-2-Mini-Vision.strata"
FIXED_INKLING_VISION = _Manifest(
    INKLING_VISION_REPO, INKLING_VISION_REVISION, INKLING_VISION_FILENAME, 636_526_592,
    "6589eff47f9c20bc3a032faa3d449f10bf4f04a84cc6b2ee8a44d51d2b6fc677",
    f"https://huggingface.co/{INKLING_VISION_REPO}/resolve/{INKLING_VISION_REVISION}/{INKLING_VISION_FILENAME}?download=true",
)

# Mixed IQ3_XXS Clover quantization, retaining its learned bidirectional GDN
# tensors and its own vocabulary/merges. Never reuse Qwen's tokenizer cache.
CLOVER_MODEL_REPO = "AtomicChat/Clover-35B-A3B-Preview-GGUF"
CLOVER_MODEL_REVISION = "4f7e2918e5315634d9d9720ea4f6e8a9a627a875"
CLOVER_MODEL_FILENAME = "Clover-35B-A3B-Preview-AD-IQ3_S-IQ3_XXS.gguf"
CLOVER_MODEL_SIZE = 15_515_157_952
CLOVER_MODEL_SHA256 = "03816cdc365892dfb628d49e0cae2c80003de903966b9d30db2ece231699c2d3"
FIXED_CLOVER_MODEL = _Manifest(
    CLOVER_MODEL_REPO, CLOVER_MODEL_REVISION, CLOVER_MODEL_FILENAME, CLOVER_MODEL_SIZE, CLOVER_MODEL_SHA256,
    f"https://huggingface.co/{CLOVER_MODEL_REPO}/resolve/{CLOVER_MODEL_REVISION}/{CLOVER_MODEL_FILENAME}?download=true",
)
# Migration identity only. Explicit local selections of this file remain valid.
_LEGACY_CLOVER_MODEL = _Manifest(
    "Diffuspace/Clover-35B-A3B-Preview-GGUF", "32e22a02b885e173177b7ce7661ad13448b4f89e",
    "Clover-35B-A3B-Preview-Q4_0.gguf", 19_586_909_600,
    "3e2cf14ca47f6e41c251f08237ac79cd37ad81a2ea2a220fff731e34c66930d5", "",
)

# Google publishes the QAT Q4_0 target/projector directly. Its matching QAT
# assistant is converted to GGUF by Unsloth (not a non-QAT or abliterated model).
# Source: https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf
# Assistant compatibility: a QAT target requires the same-precision QAT assistant.
# Source: https://huggingface.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF
GEMMA4_MODEL_REPO = "google/gemma-4-26B-A4B-it-qat-q4_0-gguf"
GEMMA4_MODEL_REVISION = "d1c082be9cf3c8a514acf63b8761f4b41935842e"
GEMMA4_MODEL_FILENAME = "gemma-4-26B_q4_0-it.gguf"
GEMMA4_MODEL_SIZE = 14_439_363_584
GEMMA4_MODEL_SHA256 = "3eca3b8f6d7baf218a7dd6bba5fb59a56ee25fe2d567b6f5f589b4f697eca51d"
FIXED_GEMMA4_MODEL = _Manifest(
    GEMMA4_MODEL_REPO, GEMMA4_MODEL_REVISION, GEMMA4_MODEL_FILENAME,
    GEMMA4_MODEL_SIZE, GEMMA4_MODEL_SHA256,
    f"https://huggingface.co/{GEMMA4_MODEL_REPO}/resolve/{GEMMA4_MODEL_REVISION}/{GEMMA4_MODEL_FILENAME}?download=true",
)
GEMMA4_MMPROJ_FILENAME = "gemma-4-26B-it-mmproj.gguf"
GEMMA4_MMPROJ_SIZE = 1_194_828_160
GEMMA4_MMPROJ_SHA256 = "a359953a076b877db30c31dbbb4c6d93b4a6e017ee5db5784247e4d4c0dd4f3b"
FIXED_GEMMA4_MMPROJ = _Manifest(
    GEMMA4_MODEL_REPO, GEMMA4_MODEL_REVISION, GEMMA4_MMPROJ_FILENAME,
    GEMMA4_MMPROJ_SIZE, GEMMA4_MMPROJ_SHA256,
    f"https://huggingface.co/{GEMMA4_MODEL_REPO}/resolve/{GEMMA4_MODEL_REVISION}/{GEMMA4_MMPROJ_FILENAME}?download=true",
)
GEMMA4_ASSISTANT_REPO = "unsloth/gemma-4-26B-A4B-it-qat-GGUF"
GEMMA4_ASSISTANT_REVISION = "7b92b5b28818151e8669af2e45e88d6086f490dd"
GEMMA4_ASSISTANT_FILENAME = "mtp-gemma-4-26B-A4B-it.gguf"
GEMMA4_ASSISTANT_SIZE = 251_939_328
GEMMA4_ASSISTANT_SHA256 = "7272d97595f0d4c74bd7b623492b7dbdaafd8b7c72f329a8270ba4eca68f768a"
FIXED_GEMMA4_ASSISTANT = _Manifest(
    GEMMA4_ASSISTANT_REPO, GEMMA4_ASSISTANT_REVISION, GEMMA4_ASSISTANT_FILENAME,
    GEMMA4_ASSISTANT_SIZE, GEMMA4_ASSISTANT_SHA256,
    f"https://huggingface.co/{GEMMA4_ASSISTANT_REPO}/resolve/{GEMMA4_ASSISTANT_REVISION}/{GEMMA4_ASSISTANT_FILENAME}?download=true",
)


def is_tiel_model(model_name: str | None) -> bool:
    return isinstance(model_name, str) and model_name.strip().lower() in ("tiel", "tiel-coder", "tiel-coder-35b-a3b")


def is_gpt_oss_model(model_name: str | None) -> bool:
    return isinstance(model_name, str) and model_name.strip().lower() in ("gpt-oss", "gptoss", "gpt-oss-20b")


def reject_retired_model(arch: str | None = None, model_name: str | None = None) -> None:
    """Reject active use without touching previously saved model files or chats."""
    if is_gpt_oss_model(arch) or is_gpt_oss_model(model_name):
        raise ValueError("GPT-OSS is no longer supported by TinyStrata. Choose another installed model. "
                         "Existing model files and chats have been kept.")


def manifest_for_arch(arch: str = "qwen35moe", model_name: str | None = None) -> _Manifest:
    """Resolve a supported model family to a fixed, trusted artifact."""
    reject_retired_model(arch, model_name)
    if is_tiel_model(model_name):
        if arch != "qwen35moe":
            raise ValueError("Tiel Coder requires the qwen35moe architecture")
        return FIXED_TIEL_MODEL
    if arch == "qwen35moe":
        return FIXED_MODEL
    if arch == "qwen4exp":
        return FIXED_QWEN4_MODEL
    if arch == "lfm2moe":
        return FIXED_LFM2_MODEL
    if arch == "inkling2_loop":
        return FIXED_INKLING_MODEL
    if arch == "gemma4":
        return FIXED_GEMMA4_MODEL
    if arch == "clover_moe":
        return FIXED_CLOVER_MODEL
    raise ValueError(f"Unsupported TinyStrata model architecture: {arch}")


def projector_for_arch(arch: str = "qwen35moe", model_name: str | None = None) -> _Manifest | None:
    """The projector belonging to the selected model, not just its engine."""
    reject_retired_model(arch, model_name)
    if is_tiel_model(model_name):
        manifest_for_arch(arch, model_name)
        return FIXED_TIEL_MMPROJ
    if arch == "gemma4":
        return FIXED_GEMMA4_MMPROJ
    if arch in ("qwen35moe", "clover_moe"):
        return FIXED_MMPROJ
    if arch == "inkling2_loop":
        return FIXED_INKLING_VISION
    if arch == "qwen4exp":
        return FIXED_QWEN4_PROJECTOR
    if arch == "lfm2moe":
        return None
    raise ValueError(f"Unsupported TinyStrata model architecture: {arch}")


class _Cancelled(Exception):
    pass


class _RangeUnsupported(Exception):
    pass


def _file_stamp(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


class FixedModelDownloader:
    """One resumable download job and verified-model activation at a time.

    ``on_ready`` runs on the download worker after SHA-256 verification.  It can
    install tokenizer/configuration and start the engine.  If activation fails,
    another ``start()`` retries it using the verified file without a download.
    Existing configured files are reused only after the same size/hash checks.
    ``cancel()`` applies to transfer/hash verification; loading has already handed
    the verified file to the engine and cannot be cancelled through that endpoint.
    ``close()`` permanently stops the manager.  Activation callbacks must check
    ``closed`` before publishing a newly loaded engine during server shutdown.
    """

    _ACTIVE = frozenset(("downloading", "verifying", "loading"))
    _RANGE_BYTES = 128 * 1024 * 1024
    _RANGE_BUFFER_BYTES = 4 * 1024 * 1024
    _RANGE_WORKERS = 4
    _PARALLEL_MIN_BYTES = 2 * 1024**3
    _PARALLEL_MIN_GAIN = 1.10

    def __init__(self, directory: Path, on_ready: Callable[[Path], None] | None = None,
                 existing_paths: Iterable[Path] = (), *,
                 _manifest: _Manifest | None = None, _chunk_size: int = 1024 * 1024,
                 _timeout: float = 15.0, _reserve_bytes: int = 64 * 1024 * 1024):
        self.directory = Path(directory).resolve()
        self.manifest = _manifest or FIXED_MODEL
        self.target = self.directory / self.manifest.filename
        self.partial = self.target.with_name(self.target.name + ".part")
        existing = tuple(Path(os.path.abspath(path)) for path in existing_paths)
        self._custom_target = any(path != self.target for path in existing)
        self._existing = tuple(path.resolve() for path in existing)
        self._on_ready = on_ready
        self._chunk_size = _chunk_size
        self._timeout = _timeout
        self._reserve_bytes = _reserve_bytes
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._closed = False
        self._thread: threading.Thread | None = None
        self._state = "idle"
        self._bytes = 0
        self._error: str | None = None
        self._ready_path: Path | None = None
        self._verified_path: Path | None = None
        self._restart_partial = False
        self._repair_managed = False

    def configure_managed_repair(self, directory: Path | None, *, incomplete: bool) -> None:
        """Refresh permissions and a stale completion before a Model Library request."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._apply_managed_repair(directory)
            if incomplete and self._state == "ready":
                self._clear_ready()

    def _apply_managed_repair(self, directory: Path | None) -> None:
        self._repair_managed = self.directory == directory and not self._custom_target

    def _clear_ready(self) -> None:
        self._state, self._ready_path, self._bytes = "idle", None, 0

    def _snapshot(self) -> dict:
        model = self.manifest
        return {
            "state": self._state,
            "bytes_downloaded": self._bytes,
            "total_bytes": model.size,
            "progress": min(1.0, self._bytes / model.size) if model.size else 0.0,
            "error": self._error,
            "can_cancel": self._state in ("downloading", "verifying") and not self._closed,
            "closed": self._closed,
            "model": {"repo": model.repo, "revision": model.revision,
                      "filename": model.filename, "sha256": model.sha256},
            "path": str(self._ready_path) if self._ready_path is not None else None,
        }

    def status(self) -> dict:
        with self._lock:
            return self._snapshot()

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    @property
    def running(self) -> bool:
        """Include worker cleanup/activation, not just the displayed phase."""
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def start(self) -> dict:
        with self._lock:
            if self._closed or self._state == "ready" or self._state in self._ACTIVE:
                return self._snapshot()
            self._cancel.clear()
            self._error = None
            self._ready_path = None
            self._state = "verifying" if self._verified_path is not None else "downloading"
            self._thread = threading.Thread(target=self._run, name="model-download", daemon=True)
            self._thread.start()
            return self._snapshot()

    def cancel(self) -> dict:
        with self._lock:
            if self._state in ("downloading", "verifying"):
                self._cancel.set()
            return self._snapshot()

    def close(self, timeout: float = 5.0) -> None:
        with self._lock:
            self._closed = True
            self._cancel.set()
            worker = self._thread
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout)

    def _update(self, *, state: str | None = None, count: int | None = None) -> None:
        with self._lock:
            if state is not None:
                self._state = state
            if count is not None:
                self._bytes = count

    def _check_cancelled(self) -> None:
        if self._cancel.is_set():
            raise _Cancelled()

    def _matches(self, path: Path) -> bool:
        if not path.is_file():
            return False
        before = _file_stamp(path.stat())
        if before[2] != self.manifest.size:
            return False
        self._update(state="verifying", count=self.manifest.size)
        digest = hashlib.sha256()
        with path.open("rb") as source:
            while True:
                self._check_cancelled()
                block = source.read(self._chunk_size)
                if not block:
                    break
                digest.update(block)
        self._check_cancelled()
        return before == _file_stamp(path.stat()) and digest.hexdigest() == self.manifest.sha256

    def _open_response(self, offset: int, end: int | None = None):
        headers = {"User-Agent": "TinyStrata-model-download/1", "Accept-Encoding": "identity"}
        if offset or end is not None:
            headers["Range"] = f"bytes={offset}-{'' if end is None else end}"
        request = urllib.request.Request(self.manifest.url, headers=headers)
        return urllib.request.urlopen(request, timeout=self._timeout)

    def _response_bounds(self, response, offset: int, end: int | None = None) -> tuple[int, int]:
        if response.status == 206:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
            if not match:
                raise ValueError("The download server returned an invalid Content-Range.")
            first, last, total = map(int, match.groups())
            if (first != offset or total != self.manifest.size or not first <= last < total or
                    (end is not None and last != end)):
                raise ValueError("The download server returned a different model range or size.")
            size = last - first + 1
        elif response.status == 200:
            if end is not None:
                # A range-ignoring server may allow an ordinary full download.
                # Close this response without reading the duplicate body.
                raise _RangeUnsupported()
            offset, size = 0, self.manifest.size
        else:
            raise ValueError(f"Unexpected model download HTTP status: {response.status}")
        length = response.headers.get("Content-Length")
        if length is not None and int(length) != size:
            raise ValueError("The download server returned an unexpected Content-Length.")
        encoding = response.headers.get("Content-Encoding", "identity").lower()
        if encoding not in ("", "identity"):
            raise ValueError("Compressed transfer cannot be used for a resumable model download.")
        return offset, size

    def _receive(self, response, output, size: int, stopped: threading.Event | None = None) -> None:
        received = 0
        while True:
            self._check_cancelled()
            if stopped is not None and stopped.is_set():
                raise _Cancelled()
            block = response.read1(min(self._chunk_size, size - received + 1))
            if not block:
                break
            if len(block) > size - received:
                raise ValueError("The download server sent more bytes than its declared range.")
            output.write(block)
            received += len(block)
            with self._lock:
                self._bytes += len(block)
        if received != size:
            raise OSError("Model download ended early; retry to resume the retained partial file.")

    def _download_single(self, offset: int, end: int | None = None) -> float:
        self._check_cancelled()
        with self._open_response(offset, end) as response:
            self._check_cancelled()
            # Truncate only after validating the full response from a server that ignored Range.
            offset, size = self._response_bounds(response, offset, end)
            self._update(count=offset)
            started = time.perf_counter()
            with self.partial.open("ab" if offset else "wb") as output:
                self._receive(response, output, size)
            expected_stop = self.manifest.size if end is None else end + 1
            if offset + size != expected_stop:
                raise OSError("Model download ended early; retry to resume the retained partial file.")
        return time.perf_counter() - started

    def _fetch_range(self, offset: int, end: int, output, stopped: threading.Event) -> None:
        self._check_cancelled()
        if stopped.is_set():
            raise _Cancelled()
        with self._open_response(offset, end) as response:
            _, size = self._response_bounds(response, offset, end)
            self._receive(response, output, size, stopped)

    def _download_parallel(self, offset: int, stop: int) -> float:
        starts = iter(range(offset, stop, self._RANGE_BYTES))
        stopped = threading.Event()
        started = time.perf_counter()
        try:
            with self.partial.open("ab") as output, ExitStack() as buffers, ThreadPoolExecutor(
                    max_workers=self._RANGE_WORKERS, thread_name_prefix="model-range") as pool:
                # A completed request frees a connection even if an earlier range is
                # still coming in. Spool at most two ranges per connection to keep a
                # slow range from blocking the queue or consuming large RAM buffers.
                pending = deque()
                active = set()
                try:
                    while True:
                        self._check_cancelled()
                        while len(active) < self._RANGE_WORKERS and len(pending) < 2 * self._RANGE_WORKERS:
                            start = next(starts, None)
                            if start is None:
                                break
                            end = min(start + self._RANGE_BYTES, stop) - 1
                            buffer = buffers.enter_context(SpooledTemporaryFile(
                                max_size=self._RANGE_BUFFER_BYTES, dir=self.directory))
                            future = pool.submit(self._fetch_range, start, end, buffer, stopped)
                            active.add(future)
                            pending.append((future, buffer))
                        if not active:
                            break
                        completed, _ = wait(active, return_when=FIRST_COMPLETED)
                        active.difference_update(completed)
                        # Append only complete, consecutive regions so .part remains
                        # a durable prefix if this run is stopped or interrupted.
                        while pending and pending[0][0].done():
                            future, buffer = pending.popleft()
                            future.result()
                            self._check_cancelled()
                            active.discard(future)
                            buffer.seek(0)
                            shutil.copyfileobj(buffer, output, self._chunk_size)
                            buffer.close()
                finally:
                    stopped.set()
                    for future in active:
                        future.cancel()
        except Exception:
            # The live counter includes buffered ranges. After workers stop,
            # report only the bytes that can be reused by a retry.
            self._update(count=self.partial.stat().st_size if self.partial.exists() else offset)
            self._check_cancelled()
            raise
        return time.perf_counter() - started

    def _transfer(self, offset: int) -> None:
        """Measure parallelism on useful bytes, then use the faster transport."""
        end = self.manifest.size
        remaining = end - offset
        # One spooled range is briefly present in both files while it is appended.
        # Leave the existing safety reserve intact when free space is tight.
        if (remaining < self._PARALLEL_MIN_BYTES or shutil.disk_usage(self.directory).free <
                remaining + self._reserve_bytes + self._RANGE_BYTES):
            self._download_single(offset)
            return

        single_bytes = 2 * self._RANGE_BYTES
        parallel_bytes = self._RANGE_WORKERS * self._RANGE_BYTES
        single_stop = offset + single_bytes
        pilot_stop = single_stop + parallel_bytes
        # Compare against sustained single-connection throughput. Parallel
        # requests have recurring setup costs and must also pay for ordered writes.
        single_elapsed = self._download_single(offset, single_stop - 1)
        parallel_elapsed = self._download_parallel(single_stop, pilot_stop)
        if parallel_elapsed * single_bytes * self._PARALLEL_MIN_GAIN >= single_elapsed * parallel_bytes:
            self._download_single(pilot_stop)
            return

        offset = pilot_stop
        while end - offset >= 2 * self._RANGE_BYTES:
            stop = min(offset + 4 * parallel_bytes, end)
            elapsed = self._download_parallel(offset, stop)
            transferred = stop - offset
            offset = stop
            if elapsed * single_bytes >= single_elapsed * transferred:
                break
        if offset < end:
            self._download_single(offset)

    @staticmethod
    def _rename_without_replace(source: Path, target: Path) -> None:
        if os.name == "nt":
            source.rename(target)
        else:
            target.hardlink_to(source)
            source.unlink()

    def _repair_info(self, path: Path):
        from serve.model_library import _checked
        info = _checked(path, self.directory)
        if info is not None and (info.st_nlink != 1 or getattr(info, 'st_file_attributes', 0) & 1):
            raise ValueError("A managed model file is hardlinked or read-only; it was left unchanged.")
        return info

    def _publish_repair(self, original, verified) -> None:
        from serve.model_library import _pin_directories, _signature
        with _pin_directories((self.target,)):
            current = self._repair_info(self.target)
            partial = self._repair_info(self.partial)
            if current is None or partial is None or (_signature(current), _signature(partial)) != (original, verified):
                raise ValueError("The managed model files changed during repair; no replacement was installed.")
            self._check_cancelled()
            backup = self.target.with_name(f".tinystrata-repair-{uuid.uuid4().hex}")
            self._rename_without_replace(self.target, backup)
            try:
                moved = self._repair_info(backup)
                # A rename can change ctime. The identity and data metadata must still match.
                if moved is None or _signature(moved)[:4] != original[:4]:
                    raise ValueError("The managed model file changed during repair.")
                partial = self._repair_info(self.partial)
                if partial is None or _signature(partial) != verified:
                    raise ValueError("The verified download changed during repair.")
                self._check_cancelled()
                self._rename_without_replace(self.partial, self.target)
            except BaseException:
                try:
                    self._rename_without_replace(backup, self.target)
                except OSError as error:
                    raise OSError(f"The prior file was retained at {backup}: {error}") from None
                raise
            backup.unlink()

    def _download(self) -> Path:
        model = self.manifest
        self.directory.mkdir(parents=True, exist_ok=True)
        original = None
        if os.path.lexists(self.target):
            if self._repair_managed:
                from serve.model_library import _checked, _signature
                # Inspect the exact managed name before following it for hashing.
                info = _checked(self.target, self.directory)
            if self._matches(self.target):
                return self.target
            if self._repair_managed and info is not None:
                current = self._repair_info(self.target)
                if current is None or _signature(current) != _signature(info):
                    raise ValueError("The managed model file changed during verification; retry the download.")
                original = _signature(info)
            if original is None:
                raise ValueError("The existing target file does not match the pinned model. "
                                 "Move it aside before downloading; it was not overwritten.")
        for candidate in self._existing:
            if candidate != self.target and self._matches(candidate):
                return candidate
        self._check_cancelled()
        if self._repair_managed:
            self._repair_info(self.partial)
        if self._restart_partial:
            # A failed checksum is retained for inspection until an explicit retry.
            with self.partial.open("wb"):
                pass
            self._restart_partial = False
        offset = self.partial.stat().st_size if self.partial.exists() else 0
        if offset > model.size:
            raise ValueError("The partial file is larger than the pinned model; move it aside to retry.")
        self._update(state="downloading", count=offset)
        remaining = model.size - offset
        if remaining and shutil.disk_usage(self.directory).free < remaining + self._reserve_bytes:
            raise OSError(f"Not enough disk space: need {remaining + self._reserve_bytes:,} more bytes "
                          "including the download safety reserve.")
        if remaining:
            try:
                self._transfer(offset)
            except _RangeUnsupported:
                self._download_single(self.partial.stat().st_size if self.partial.exists() else offset)
        self._check_cancelled()
        verified = None
        if original is not None:
            info = self._repair_info(self.partial)
            if info is not None:
                verified = _signature(info)
        if not self._matches(self.partial):
            self._restart_partial = True
            raise ValueError("Model SHA-256 verification failed. The partial file was retained; "
                             "retry to download it again from the beginning.")
        self._check_cancelled()
        if original is not None:
            self._publish_repair(original, verified)
            return self.target
        # Do not replace a file created by another process while the transfer ran.
        if self.target.exists():
            raise FileExistsError("A target model appeared during download; it was not overwritten.")
        # On the supported Windows host rename fails if the destination exists,
        # including a file created after the check above; replace would overwrite it.
        self.partial.rename(self.target)
        return self.target

    def _run(self) -> None:
        try:
            if not re.fullmatch(r"[0-9a-f]{64}", self.manifest.sha256):
                raise ValueError("The pinned model checksum is missing or invalid.")
            path = self._verified_path
            if path is None or not self._matches(path):
                path = self._download()
            self._verified_path = path
            self._check_cancelled()
            if self._on_ready is not None:
                # Serialize cancellation with the transition into activation.
                # Once loading begins, the public cancel endpoint is a no-op.
                with self._lock:
                    self._check_cancelled()
                    self._state = "loading"
                self._on_ready(path)
            # Activation can finish while shutdown requests cancellation. A verified
            # model remains on disk and can be activated again on the next launch.
            self._check_cancelled()
            with self._lock:
                self._check_cancelled()
                self._ready_path = path
                self._state = "ready"
                self._bytes = self.manifest.size
        except _Cancelled:
            self._update(state="cancelled")
        except Exception as exc:
            with self._lock:
                self._state = "error"
                self._error = str(exc) or type(exc).__name__


class FixedModelBundleDownloader(FixedModelDownloader):
    """Install the pinned language model and companion asset as one cancellable job.

    Each file uses the same resumable, size-checked and SHA-256-checked transfer.
    Activation happens only after both files have passed verification. The API
    keeps its existing aggregate progress fields and adds per-file status.
    """

    def __init__(self, directory: Path, on_ready: Callable[[Path, Path], None] | None = None,
                 existing_paths: Iterable[Path] = (), projector_paths: Iterable[Path] = (), *,
                 _manifests: tuple[_Manifest, _Manifest] | None = None, **transfer_options):
        model, projector = _manifests or (FIXED_MODEL, FIXED_MMPROJ)
        super().__init__(directory, _manifest=model, **transfer_options)
        self._bundle_ready = on_ready
        self._assets = (
            FixedModelDownloader(directory, existing_paths=existing_paths, _manifest=model, **transfer_options),
            FixedModelDownloader(directory, existing_paths=projector_paths, _manifest=projector, **transfer_options),
        )
        self._active_asset: FixedModelDownloader | None = None

    def _apply_managed_repair(self, directory: Path | None) -> None:
        for asset in self._assets:
            asset._apply_managed_repair(directory)

    def _clear_ready(self) -> None:
        super()._clear_ready()
        self._active_asset = None
        for asset in self._assets:
            with asset._lock:
                asset._clear_ready()

    def _snapshot(self) -> dict:
        result = super()._snapshot()
        assets = [asset.status() for asset in self._assets]
        total = sum(asset["total_bytes"] for asset in assets)
        count = sum(asset["bytes_downloaded"] for asset in assets)
        state = self._state
        active = self._active_asset
        if state in ("downloading", "verifying") and active is not None:
            state = active.status()["state"]
            if state not in ("downloading", "verifying"):
                state = "verifying"
        result.update(state=state, total_bytes=total, bytes_downloaded=count,
                      progress=min(1.0, count / total) if total else 0.0,
                      can_cancel=self._state in ("downloading", "verifying") and not self._closed,
                      asset=active.manifest.filename if active is not None else None,
                      assets=assets)
        return result

    def start(self) -> dict:
        with self._lock:
            if self._closed or self._state == "ready" or self._state in self._ACTIVE:
                return self._snapshot()
            for asset in self._assets:
                asset._cancel.clear()
                with asset._lock:
                    asset._error = None
            self._cancel.clear()
            self._error = None
            self._ready_path = None
            self._active_asset = None
            self._state = "downloading"
            self._thread = threading.Thread(target=self._run, name="model-download", daemon=True)
            self._thread.start()
            return self._snapshot()

    def cancel(self) -> dict:
        with self._lock:
            if self._state in ("downloading", "verifying"):
                self._cancel.set()
                for asset in self._assets:
                    asset._cancel.set()
            return self._snapshot()

    def close(self, timeout: float = 5.0) -> None:
        for asset in self._assets:
            asset._cancel.set()
        super().close(timeout)

    def _run(self) -> None:
        try:
            verified = []
            for asset in self._assets:
                self._check_cancelled()
                with self._lock:
                    self._active_asset = asset
                asset._run()
                self._check_cancelled()
                status = asset.status()
                if status["state"] != "ready":
                    raise ValueError(f'{asset.manifest.filename}: {status["error"] or status["state"]}')
                path = Path(status["path"])
                verified.append((path, _file_stamp(path.stat())))
            if any(_file_stamp(path.stat()) != stamp for path, stamp in verified):
                raise ValueError("A verified model file changed during the bundle download; retry the download.")
            paths = [path for path, _ in verified]
            with self._lock:
                self._check_cancelled()
                self._state = "loading"
            if self._bundle_ready is not None:
                self._bundle_ready(*paths)
            with self._lock:
                self._check_cancelled()
                self._ready_path = paths[0]
                self._state = "ready"
        except _Cancelled:
            self._update(state="cancelled")
        except Exception as exc:
            with self._lock:
                self._state = "error"
                self._error = str(exc) or type(exc).__name__


class FixedQwen4BundleDownloader(FixedModelBundleDownloader):
    """Verify the trunk and Engram, and the matching projector when enabled."""

    def __init__(self, directory: Path, on_ready=None, existing_paths: Iterable[Path] = (), *,
                 vision: bool = False, split_trunk: bool = False, **transfer_options):
        transfer_options.setdefault("_reserve_bytes", QWEN4_PACK_RESERVE_BYTES +
                                    (FIXED_QWEN4_MODEL.size if split_trunk else 0))
        super().__init__(directory, on_ready=on_ready, existing_paths=existing_paths,
                         _manifests=(FIXED_QWEN4_MODEL, FIXED_QWEN4_ENGRAM), **transfer_options)
        self.vision = vision
        if vision:
            self._assets += (FixedModelDownloader(directory, _manifest=FIXED_QWEN4_PROJECTOR, **transfer_options),)


class FixedGemma4BundleDownloader(FixedModelBundleDownloader):
    """Verify Gemma's target, projector and QAT assistant before activation.

    ``on_ready`` receives ``(model, projector, assistant)``. Existing Qwen bundle
    callbacks retain their two-argument interface. Every artifact independently
    resumes and verifies its pinned size/SHA-256 before the callback can run.
    """

    def __init__(self, directory: Path, on_ready: Callable[[Path, Path, Path], None] | None = None,
                 existing_paths: Iterable[Path] = (), projector_paths: Iterable[Path] = (),
                 assistant_paths: Iterable[Path] = (), *,
                 _manifests: tuple[_Manifest, _Manifest, _Manifest] | None = None, **transfer_options):
        model, projector, assistant = _manifests or (
            FIXED_GEMMA4_MODEL, FIXED_GEMMA4_MMPROJ, FIXED_GEMMA4_ASSISTANT)
        super().__init__(directory, on_ready=on_ready, existing_paths=existing_paths,
                         projector_paths=projector_paths, _manifests=(model, projector), **transfer_options)
        self._assets += (FixedModelDownloader(directory, existing_paths=assistant_paths,
                                              _manifest=assistant, **transfer_options),)
