"""Bound Gemma assistant policy; native READY remains the actual UMA outcome."""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import re

from serve.intel_models import GEMMA_MODEL, MODEL_PROFILES

POLICY = "intel_gemma_mtp_policy"
CONTRACT = "intel_gemma_mtp_contract"
ASSISTANT = "intel_gemma_mtp_assistant"


def explicit(cfg: dict, depth: int) -> dict:
    if type(depth) is not int or not 0 <= depth <= 3:
        raise ValueError("Intel Gemma MTP requires a whole depth from 0 to 3")
    new = deepcopy(cfg)
    new[POLICY] = {"version": 1, "mode": "explicit", "depth": depth}
    return new


def policy(cfg: dict) -> dict:
    saved = cfg.get(POLICY)
    if saved is not None:
        if not isinstance(saved, dict):
            raise ValueError("Invalid Intel Gemma MTP policy")
        expected = {"version", "mode", "depth"} if saved.get("mode") == "explicit" else {"version", "mode"}
        if (not isinstance(saved, dict) or set(saved) != expected or type(saved.get("version")) is not int or
                saved["version"] != 1 or saved.get("mode") not in ("auto", "explicit") or
                (saved["mode"] == "explicit" and (type(saved.get("depth")) is not int or not 0 <= saved["depth"] <= 3))):
            raise ValueError("Invalid Intel Gemma MTP policy")
        args = cfg.get("args", [])
        if saved["mode"] == "explicit" and "--mtp" in args[:-1] and args[args.index("--mtp") + 1] != str(saved["depth"]):
            raise ValueError("Intel Gemma MTP policy differs from its explicit engine setting")
        return dict(saved)
    args = cfg.get("args", [])
    value = args[args.index("--mtp") + 1] if "--mtp" in args[:-1] else None
    exe = Path(str(cfg.get("exe") or ""))
    legacy_managed = (cfg.get("intel_profile") == MODEL_PROFILES[GEMMA_MODEL] and value == "0" and
                      exe.name.lower() == "tinystrata-intel.exe" and re.fullmatch(r"sycl-[a-f0-9]{32}", exe.parent.name))
    if value is None or legacy_managed:
        return {"version": 1, "mode": "auto"}
    if not str(value).isascii() or not str(value).isdigit() or not 0 <= int(value) <= 3:
        raise ValueError("Intel Gemma MTP requires depth0..3")
    return {"version": 1, "mode": "explicit", "depth": int(value)}


def bind(cfg: dict, proof) -> dict:
    from serve.intel_capabilities import supports_gemma_mtp
    new = deepcopy(cfg)
    if proof is not None and supports_gemma_mtp(proof.report):
        new[CONTRACT] = {"version": 3, "model": GEMMA_MODEL, "executable": proof.executable, "sha256": proof.sha256}
    else:
        new.pop(CONTRACT, None)
    return new


def configured(cfg: dict) -> bool:
    proof = cfg.get(CONTRACT)
    if (cfg.get("backend") != "sycl" or not isinstance(proof, dict) or type(proof.get("version")) is not int or
            proof["version"] != 3 or proof.get("model") != GEMMA_MODEL):
        return False
    exe = Path(str(cfg.get("exe") or ""))
    if not exe.is_absolute():
        exe = Path(cfg.get("cwd") or os.getcwd()) / exe
    return (re.fullmatch(r"[a-f0-9]{64}", str(proof.get("sha256", ""))) is not None and
            os.path.normcase(str(exe.resolve())) == os.path.normcase(str(proof.get("executable", ""))))


def _requested_depth(cfg: dict, selected: dict, capable: bool) -> int:
    if selected["mode"] == "explicit":
        return selected["depth"]
    return 3 if capable and cfg.get("intel_profile") == MODEL_PROFILES[GEMMA_MODEL] else 0


def wants_assistant(cfg: dict) -> bool:
    return configured(cfg) and _requested_depth(cfg, policy(cfg), True) > 0


def assistant_path(cfg: dict) -> Path:
    from serve.model_download import FIXED_GEMMA4_ASSISTANT
    args = cfg.get("args", [])
    selected = args[args.index("--draft-model") + 1] if "--draft-model" in args[:-1] else cfg.get("draft_model")
    if not selected:
        directory = Path(cfg.get("download_dir") or cfg.get("cwd") or ".")
        model = args[args.index("--model") + 1] if "--model" in args[:-1] else None
        if model:
            model_path = Path(model)
            if not model_path.is_absolute():
                model_path = Path(cfg.get("cwd") or ".") / model_path
            peer = model_path.parent / FIXED_GEMMA4_ASSISTANT.filename
            if peer.is_file():
                selected = peer
        selected = selected or directory / FIXED_GEMMA4_ASSISTANT.filename
    path = Path(selected).expanduser()
    return (path if path.is_absolute() else Path(cfg.get("cwd") or ".") / path).resolve()


def _identity(path: Path):
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


@lru_cache(maxsize=16)
def _verified(path: str, identity: tuple, expected: str) -> bool:
    source = Path(path)
    with source.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    return _identity(source) == identity and actual == expected


def verify_assistant(cfg: dict, *, verified: bool = False) -> tuple[dict | None, str]:
    from serve.model_download import FIXED_GEMMA4_ASSISTANT as artifact
    path = assistant_path(cfg)
    try:
        identity = _identity(path)
        if not path.is_file() or identity[2] != artifact.size:
            return None, "pinned assistant size differs"
        if not verified and not _verified(str(path), identity, artifact.sha256):
            return None, "pinned assistant SHA256 differs or file changed"
        return {"path": str(path), "bytes": artifact.size, "sha256": artifact.sha256,
                "identity": list(identity)}, "none"
    except OSError:
        return None, "pinned assistant is missing or unreadable"


def resolution(cfg: dict) -> dict:
    selected = policy(cfg)
    capable = configured(cfg)
    requested = _requested_depth(cfg, selected, capable)
    asset = cfg.get(ASSISTANT)
    available = False
    try:
        from serve.model_download import FIXED_GEMMA4_ASSISTANT as artifact
        available = (isinstance(asset, dict) and asset.get("sha256") == artifact.sha256 and
                     asset.get("bytes") == artifact.size and asset.get("path") == str(assistant_path(cfg)) and
                     asset.get("identity") == list(_identity(assistant_path(cfg))))
    except OSError:
        pass
    resolved = requested if capable and available else 0
    fallback = "none" if resolved or requested == 0 else "assistant_missing" if capable else "runtime_target_only"
    return {"policy": selected["mode"], "requested_mtp": requested, "resolved_mtp": resolved,
            "assistant_available": bool(available), "fallback": fallback,
            "reason": cfg.get("intel_gemma_mtp_unavailable_reason", "none" if available else "pinned assistant unavailable")}


def validate_actual(info: dict, resolved: int) -> None:
    """A native memory refusal is an observed fallback, never an assumed depth."""
    if type(info.get("requested_mtp")) is not int or info["requested_mtp"] != resolved:
        raise ValueError("Gemma native requested_mtp differs from the resolved launch")
    actual = info.get("mtp")
    assistant = info.get("assistant")
    if type(actual) is not int or type(assistant) is not int or actual not in (0, resolved) or assistant not in (0, 1):
        raise ValueError("Invalid actual Gemma assistant/MTP state")
    reason = info.get("mtp_fallback")
    if actual:
        if assistant != 1 or reason != "none":
            raise ValueError("Active Gemma MTP lacks its assistant")
    elif resolved:
        if assistant != 0 or reason not in ("assistant_missing", "uma_budget"):
            raise ValueError("Gemma MTP0 has no explicit native fallback reason")
    elif assistant != 0 or reason != "none":
        raise ValueError("Gemma MTP0 diagnostic must be explicitly disabled")
