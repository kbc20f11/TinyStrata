"""Managed CPU proofreader weights. Never download anything at inference time."""
from __future__ import annotations

import hashlib
from pathlib import Path
import platform
import sys
import threading

from serve.model_download import FixedModelDownloader, _Manifest, _file_stamp


_REPO = "google/gemma-4-E2B-it-qat-q4_0-gguf"
_REVISION = "675cff42a74c774d6cb76f76d8eacb49b48c9b93"
_FILENAME = "gemma-4-E2B_q4_0-it.gguf"
MODEL = _Manifest(
    _REPO, _REVISION, _FILENAME, 3_349_516_256,
    "fa401b55b07ee70a54c6dae3903c783a6e65064312529ea57175cb5f8dec6634",
    f"https://huggingface.co/{_REPO}/resolve/{_REVISION}/{_FILENAME}?download=true",
)
_hash_lock = threading.Lock()
_last_check = (None, False)


def supported(backend: str | None) -> bool:
    return (backend in ("cuda", "hip") and sys.platform == "win32"
            and platform.machine().lower() in ("amd64", "x86_64"))


def include_in_download(cfg: dict) -> bool:
    return cfg.get("model_source") != "local" and supported(cfg.get("backend", "cuda"))


def model_path(config_path: str | Path) -> Path:
    return Path(config_path).expanduser().resolve().parent / "model-files" / MODEL.filename


def _identity(path: Path):
    from serve.model_library import _checked
    info = _checked(path, path.parent.parent)
    if info is not None and info.st_size == MODEL.size:
        return path, _file_stamp(info), MODEL.sha256
    return None


def model_installed(config_path: str | Path) -> bool:
    """Fast catalog check. A hash failure also exposes the repair action."""
    try:
        key = _identity(model_path(config_path))
        previous, valid = _last_check
        return key is not None and (key != previous or valid)
    except (OSError, ValueError):
        return False


def model_ready(config_path: str | Path) -> bool:
    """Validate the actual bytes before CPU use, once per file identity."""
    global _last_check
    try:
        path = model_path(config_path)
        with _hash_lock:
            key = _identity(path)
            if key is None:
                return False
            if key != _last_check[0]:
                digest = hashlib.sha256()
                with path.open("rb") as source:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        digest.update(chunk)
                _last_check = key, key == _identity(path) and digest.hexdigest() == MODEL.sha256
            return _last_check[1]
    except (OSError, ValueError):
        return False


class ProofreadDownloader(FixedModelDownloader):
    """Also usable as a standalone job with no Qwen activation or preparation."""

    def __init__(self, directory: Path, **transfer_options):
        super().__init__(directory, _manifest=MODEL, **transfer_options)
        self._requested_directory = Path(directory).absolute()

    def _snapshot(self):
        return {**super()._snapshot(), "proofread_only": True}

    def _matches(self, path: Path) -> bool:
        # The base worker also rechecks cached verified paths before _download.
        from serve.model_library import _checked
        _checked(path, self.directory)
        return super()._matches(path)

    def _download(self) -> Path:
        from serve.model_library import _pin_directories
        if self.directory != self._requested_directory:
            raise ValueError("The proofreader model directory cannot be a link.")
        self.directory.mkdir(parents=True, exist_ok=True)
        with _pin_directories((self.target,)):
            self._repair_info(self.partial)
            return super()._download()
