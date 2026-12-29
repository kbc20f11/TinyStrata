"""Stage a verified Windows desktop release. Only the native host can run Setup."""
from __future__ import annotations

from dataclasses import dataclass
import errno
import hashlib
import json
from pathlib import Path
import re
import shutil
import stat
import threading
import urllib.request
from urllib.parse import urlsplit

_REPO = "kbc20f11/TinyStrata"
_LATEST = f"https://api.github.com/repos/{_REPO}/releases/latest"
_DOWNLOAD = f"https://github.com/{_REPO}/releases/download/"
_SETUP = "TinyStrataUISetup.exe"
_UI = r"TinyStrata-ui-windows-x64-[a-f0-9]{12}\.zip"
_API = r"TinyStrata-api-windows-x64-%s-[a-f0-9]{12}\.zip"
_MIB = 1024 * 1024
_INTERVAL = 6 * 60 * 60
_INVALID = "更新ファイルの情報を確認できませんでした。"
_CORRUPT = "更新ファイルを検証できませんでした。もう一度確認してください。"
_NO_SPACE = "更新ファイルを保存する空き容量が不足しています。"
_FAILED = "更新を取得できませんでした。接続と保存先を確認し、もう一度お試しください。"


class _Cancelled(Exception):
    pass


class _GitHubRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Metadata has one exact endpoint. Only asset downloads use a signed CDN link.
        dest = urlsplit(newurl)
        if req.full_url == _LATEST or dest.scheme != "https" or dest.netloc not in {
                "release-assets.githubusercontent.com", "objects.githubusercontent.com",
                "github-releases.githubusercontent.com"}:
            raise RuntimeError(_INVALID)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(url):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _GitHubRedirects())
    return opener.open(urllib.request.Request(url, headers={"User-Agent": "TinyStrata-Updater"}), timeout=20)


def _version(tag):
    if not isinstance(tag, str) or not re.fullmatch(r"v(?:0|[1-9][0-9]{0,4})(?:\.(?:0|[1-9][0-9]{0,4})){3}", tag):
        raise RuntimeError(_INVALID)
    parts = tuple(map(int, tag[1:].split(".")))
    if max(parts) > 65535:
        raise RuntimeError(_INVALID)
    return parts


@dataclass(frozen=True)
class _Asset:
    name: str
    size: int
    digest: str


def _assets(release, tag, backend):
    result = []
    for pattern, limit in ((re.escape(_SETUP), 64), (_UI, 512), (_API % backend, 2048)):
        matches = [item for item in release["assets"] if re.fullmatch(pattern, item["name"])]
        if len(matches) != 1:
            raise RuntimeError(_INVALID)
        item, = matches
        name, size, digest = item["name"], item.get("size"), item.get("digest")
        expected_url = _DOWNLOAD + tag + "/" + name
        if (type(size) is not int or not 0 < size <= limit * _MIB
                or not isinstance(digest, str) or not re.fullmatch(r"sha256:[a-f0-9]{64}", digest)
                or item.get("browser_download_url", expected_url) != expected_url):
            raise RuntimeError(_INVALID)
        result.append(_Asset(name, size, digest[7:]))
    return result


def _plain(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise RuntimeError(_CORRUPT)
    return True


def _valid(path, asset, cancel):
    if not _plain(path) or not path.is_file() or path.stat().st_size != asset.size:
        return False
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        while data := stream.read(_MIB):
            if cancel.is_set():
                raise _Cancelled
            sha.update(data)
    return sha.hexdigest() == asset.digest


def _owned_names(marker):
    if not _plain(marker) or not marker.is_file() or marker.stat().st_size > 1024:
        raise RuntimeError(_CORRUPT)
    names = marker.read_text(encoding="ascii").splitlines()
    if (len(names) != 3 or names[0] != _SETUP or not re.fullmatch(_UI, names[1])
            or not re.fullmatch(_API % "(cuda|hip|sycl)", names[2])):
        raise RuntimeError(_CORRUPT)
    return names


class DesktopUpdate:
    def __init__(self, directory: Path, backend: str, current: str, *, prerelease: bool = False):
        self.directory = Path(directory)
        if backend not in ("cuda", "hip", "sycl"):
            raise ValueError("Unsupported update backend")
        self.backend = backend
        self.current = "v" + current.removeprefix("v")
        _version(self.current)
        self._prerelease = prerelease
        self._disabled = self.directory / "auto-off"
        self._status = dict(state="idle", current=self.current, version="", received=0, total=0,
                            auto=not self._disabled.exists(), error="")
        self._lock = threading.RLock()
        self._started = self._closed = False
        self._timer = self._cancel = self._ready = None
        self._manual = False

    def public(self):
        with self._lock:
            return self._status.copy()

    def _schedule(self, delay):
        if self._timer:
            self._timer.cancel()
            self._timer = None
        if self._started and not self._closed and self._status["auto"]:
            self._timer = threading.Timer(delay, self._begin, args=(False,))
            self._timer.daemon = True
            self._timer.start()

    def start(self):
        with self._lock:
            if not self._started:
                self._started = True
                # An upgrade may have been applied manually or with checks disabled.
                # Reclaim its cache at startup without waiting for a network call.
                try:
                    if _plain(self.directory):
                        # A staged stable build can share our numeric version.
                        self._cleanup(self.current, installed=not self._prerelease)
                except (OSError, RuntimeError):
                    pass
                self._schedule(20)

    def close(self):
        with self._lock:
            self._closed = True
            self._schedule(0)
            if self._cancel:
                self._cancel.set()

    def set_auto(self, enabled):
        if type(enabled) is not bool:
            raise ValueError("自動更新の設定が正しくありません。")
        with self._lock:
            self._ensure_directory()
            if enabled:
                self._disabled.unlink(missing_ok=True)
            elif not _plain(self._disabled):
                self._disabled.touch(exist_ok=False)
            self._status.update(auto=enabled)
            if not enabled and self._cancel and not self._manual:
                self._cancel.set()
            self._schedule(1)
            return self.public()

    def check(self):
        return self._begin(True)

    def _begin(self, manual):
        with self._lock:
            if self._closed or self._status["state"] == "installing" or (not manual and not self._status["auto"]):
                return self.public()
            self._schedule(_INTERVAL)
            if not self._cancel:
                self._cancel = threading.Event()
                self._manual = manual
                self._status.update(state="checking", version="", received=0, total=0, error="")
                threading.Thread(target=self._run, args=(self._cancel,), daemon=True).start()
            return self.public()

    def _ensure_directory(self):
        if not _plain(self.directory):
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)

    def _cleanup(self, version, *, installed=False):
        # Only remove names recorded by this updater. Never recursively delete folders.
        for marker in self.directory.glob(".owned-v*"):
            tag = marker.name.removeprefix(".owned-")
            folder = self.directory / tag
            try:
                if _version(tag) > _version(version) or (tag == version and not installed):
                    continue
                names = _owned_names(marker)
                if _plain(folder):
                    # On Windows, Setup may still hold its own EXE open briefly.
                    for name in reversed(names):
                        for suffix in ("", ".part"):
                            path = folder / (name + suffix)
                            if _plain(path):
                                path.unlink()
                    if not any(folder.iterdir()):
                        folder.rmdir()
                marker.unlink()
            except (OSError, ValueError, RuntimeError):
                continue

    def _download(self, folder, asset, cancel):
        target = folder / asset.name
        temp = folder / (asset.name + ".part")
        digest, size = hashlib.sha256(), 0
        try:
            with _open(_DOWNLOAD + folder.name + "/" + asset.name) as response, temp.open("xb") as out:
                while data := response.read(_MIB):
                    if cancel.is_set():
                        raise _Cancelled
                    size += len(data)
                    if size > asset.size:
                        raise RuntimeError(_CORRUPT)
                    digest.update(data)
                    out.write(data)
                    with self._lock:
                        self._status["received"] += len(data)
            if size != asset.size or digest.hexdigest() != asset.digest:
                raise RuntimeError(_CORRUPT)
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)

    def _fetch(self, cancel):
        self._ensure_directory()
        with _open(_LATEST) as response:
            raw = response.read(_MIB + 1)
        if len(raw) > _MIB:
            raise RuntimeError(_INVALID)
        release = json.loads(raw)
        tag = release["tag_name"]
        if release["draft"] or release["prerelease"] or _version(tag) < _version(self.current):
            return None
        if tag == self.current and not self._prerelease:
            return None
        files = _assets(release, tag, self.backend)
        if cancel.is_set():
            raise _Cancelled
        folder = self.directory / tag
        if not _plain(folder):
            folder.mkdir()
        marker = self.directory / (".owned-" + tag)
        names = [asset.name for asset in files]
        if _plain(marker):
            if _owned_names(marker) != names:
                raise RuntimeError(_CORRUPT)
        else:
            if any(folder.iterdir()):
                raise RuntimeError(_CORRUPT)
            with marker.open("x", encoding="ascii") as stream:
                stream.write("\n".join(names))
        total = sum(a.size for a in files)
        needed = []
        with self._lock:
            self._status.update(version=tag, total=total)
        for asset in files:
            part = folder / (asset.name + ".part")
            if _plain(part):
                part.unlink()
            if not _valid(folder / asset.name, asset, cancel):
                needed.append(asset)
        missing = sum(a.size for a in needed)
        if missing and shutil.disk_usage(folder).free < missing + 4 * _MIB:
            raise RuntimeError(_NO_SPACE)
        with self._lock:
            self._status.update(state="downloading", received=total - missing)
        for asset in needed:
            if cancel.is_set():
                raise _Cancelled
            self._download(folder, asset, cancel)
        self._cleanup(tag)
        return tag, files

    def _run(self, cancel):
        ready, error = None, ""
        try:
            ready = self._fetch(cancel)
        except _Cancelled:
            pass
        except Exception as exc:
            # Do not expose URLs, credentials, or local paths in status messages.
            error = _NO_SPACE if getattr(exc, "errno", None) == errno.ENOSPC else _FAILED
            if str(exc) in (_INVALID, _CORRUPT, _NO_SPACE):
                error = str(exc)
        with self._lock:
            self._cancel = None
            if self._ready and (error or cancel.is_set()) and not self._status["version"]:
                # A failed metadata refresh must not invalidate a verified download.
                tag, files = self._ready
                size = sum(a.size for a in files)
                self._status.update(state="ready", version=tag, total=size, received=size, error="")
                return
            self._ready = ready
            if cancel.is_set():
                self._status.update(state="idle", version="", received=0, total=0, error="")
            else:
                self._status.update(state="error" if error else "ready" if ready else "current", error=error)

    def prepare_install(self):
        with self._lock:
            if self._closed or self._cancel or self._status["state"] != "ready":
                raise RuntimeError("更新の準備が完了していません。")
            tag, files = self._ready
            self._cancel = cancel = threading.Event()
            self._manual = True
        try:
            folder = self.directory / tag
            if (not _plain(self.directory) or not _plain(folder)
                    or not all(_valid(folder / asset.name, asset, cancel) for asset in files)):
                raise RuntimeError(_CORRUPT)
            with self._lock:
                if cancel.is_set():
                    raise _Cancelled
                # Do not replace verified ZIPs while Setup is using them.
                self._status.update(state="installing")
            return {"version": tag, "sha256": files[0].digest}
        except (OSError, RuntimeError, _Cancelled):
            with self._lock:
                self._ready = None
                self._status.update(state="error", error=_CORRUPT)
            raise RuntimeError(_CORRUPT) from None
        finally:
            with self._lock:
                self._cancel = None

    def install_failed(self):
        with self._lock:
            self._ready = None
            self._status.update(state="error", error="更新を開始できなかったか、途中で中止されました。もう一度お試しください。")
            self._schedule(_INTERVAL)
