"""The Windows memory reserve shared by an installation's Intel profiles."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile


MIN_GIB = 1
MAX_GIB = 5
DEFAULT_GIB = 4
ENVIRONMENT_KEY = "TINYSTRATA_INTEL_OS_HEADROOM_GIB"


def require_gib(gib):
    if type(gib) is not int or not MIN_GIB <= gib <= MAX_GIB:
        raise ValueError("Intel Windows memory reserve must be an integer from 1 to 5 GB")
    return gib


def settings_path(config_path):
    return Path(config_path).parent / "intel-memory-reserve.json"


def read(path):
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def value(content):
    if content is not None:
        try:
            return require_gib(json.loads(content)["gib"])
        except (KeyError, TypeError, ValueError):
            pass
    return DEFAULT_GIB


def environment(base, config_path, *, gib=None):
    if os.name != "nt" or config_path is None:
        return base
    if gib is None:
        gib = value(read(settings_path(config_path)))
    result = {key: setting for key, setting in base.items() if key.upper() != ENVIRONMENT_KEY}
    result[ENVIRONMENT_KEY] = str(gib)
    return result


def write(path, content):
    if content is None:
        path.unlink(missing_ok=True)
        return
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False) as draft:
            temp = Path(draft.name)
            draft.write(content)
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def serialize(gib):
    return (json.dumps({"gib": require_gib(gib)}) + "\n").encode("utf-8")


def supported(proof):
    return os.name == "nt" and proof is not None and proof.report.get("os_headroom_control") is True
