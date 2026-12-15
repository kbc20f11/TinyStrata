"""Package the Windows chat UI and search dependencies separately from the GPU runtime."""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile


_spec = importlib.util.spec_from_file_location("windows_api", Path(__file__).with_name("package-windows-api.py"))
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

LAUNCHER = "installer/portable_ui.py"
PRIMP_VERSION = "2.0.2"
# The published wheel omits the MIT notice. Copy its upstream notice from v2.0.2
# (deedy5/primp at 5501d23b6b54d3c4eeb8a9fda58c1a98856e9236).
PRIMP_LICENSE = "third_party/licenses/primp-MIT.txt"
REQUIRED_UI = ("ui/server.py", "ui/startup.py", "ui/native/desktop.py", "ui/desktop_update.py",
               "ui/web/index.html", "ui/web/startup.html",
               "ui/web/startup.css", "ui/web/startup.js", "ui/requirements.txt")
REQUIRED_ARCHIVE = {
    "TinyStrataNative.exe",
    "TinyStrata/portable_ui.py",
    "TinyStrata/ui/VERSION.json",
    "TinyStrata/ui-packages/ddgs/__init__.py",
    f"TinyStrata/ui-packages/primp-{PRIMP_VERSION}.dist-info/licenses/LICENSE",
    *(f"TinyStrata/{path}" for path in REQUIRED_UI),
}


def ui_files() -> list[str]:
    files = subprocess.check_output(["git", "ls-files", "-z", "--", "ui/"], cwd=base.ROOT).decode("utf-8")
    # Only ship the WebView2 worker from the native source tree.
    paths = [path for path in files.split("\0") if path and
             (not path.startswith("ui/native/") or path == "ui/native/desktop.py")]
    for path in (*REQUIRED_UI, LAUNCHER, PRIMP_LICENSE):
        if not (base.ROOT / path).is_file() or (path in REQUIRED_UI and path not in paths):
            raise ValueError(f"Missing UI source file: {path}")
    return paths


def stage(root: Path, paths: list[str], version: dict[str, str]) -> None:
    with tempfile.TemporaryDirectory(prefix="ts-webview2-") as temp:
        subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                        "-File", str(base.ROOT / "scripts/build-native-ui.ps1"),
                        "-OutputDirectory", temp, "-Test"], check=True)
        shutil.copy2(Path(temp) / "TinyStrataNative.exe", root)
    source = root / "TinyStrata"
    for path in paths:
        destination = source / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(base.ROOT / path, destination)
    shutil.copy2(base.ROOT / LAUNCHER, source / "portable_ui.py")

    base.stamp_product_version(source / "ui/web/app.js", r'const tinyStrataVersion = "v[0-9.]+"',
                               'const tinyStrataVersion = "v')
    packages = source / "ui-packages"
    python_version = ".".join(base.PYTHON_VERSION.split(".")[:2])
    abi = "cp" + python_version.replace(".", "")
    subprocess.run([
        sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-compile",
        "--only-binary=:all:", "--platform", "win_amd64", "--python-version", python_version,
        "--implementation", "cp", "--abi", abi, "--target", str(packages),
        "-r", str(base.ROOT / "ui" / "requirements.txt"), f"primp=={PRIMP_VERSION}",
    ], check=True)
    # The desktop calls the Python modules directly. pip's CLI shims point at the build interpreter.
    for script in (packages / "bin").glob("*"):
        script.unlink()
    licenses = packages / f"primp-{PRIMP_VERSION}.dist-info" / "licenses"
    licenses.mkdir(exist_ok=True)
    shutil.copy2(base.ROOT / PRIMP_LICENSE, licenses / "LICENSE")
    wheels = {dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions(path=[str(packages)])}
    if "ddgs" not in wheels:
        raise ValueError("The staged UI dependencies are missing DDGS metadata")
    manifest = {"schema": 1, **version, "python": base.PYTHON_VERSION, "packages": wheels}
    (source / "ui" / "VERSION.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def verify_archive(path: Path) -> None:
    with zipfile.ZipFile(path) as archive:
        files = set(archive.namelist())
        missing = REQUIRED_ARCHIVE - files
        if missing:
            raise ValueError(f"The UI ZIP is missing {', '.join(sorted(missing))}")
        if any(name not in {"TinyStrataNative.exe", "TinyStrata/portable_ui.py"} and
               not name.startswith(("TinyStrata/ui/", "TinyStrata/ui-packages/")) for name in files):
            raise ValueError("The UI ZIP includes files outside the desktop overlay")
        if damaged := archive.testzip():
            raise ValueError(f"The UI ZIP failed verification at {damaged}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="check tracked source inputs without installing wheels")
    args = parser.parse_args()
    if not args.dry_run and args.output is None:
        parser.error("--output is required to create a UI ZIP")
    try:
        paths = ui_files()
        version = base.source_version()
        if args.dry_run:
            print(f"Windows UI inputs: {len(paths) + 1} files at {version['revision']}, Python {base.PYTHON_VERSION}")
            return
        expected = f"TinyStrata-ui-windows-x64-{version['revision'][:12]}.zip"
        if args.output.name != expected:
            raise ValueError(f"The revision requires output filename {expected}")
        base.write_package(args.output, lambda root: stage(root, paths, version), verify_archive)
    except (OSError, ValueError, subprocess.SubprocessError, zipfile.BadZipFile) as error:
        parser.exit(1, f"Windows UI packaging failed: {error}\n")
    print(f"Windows UI package: {args.output.resolve()}")


if __name__ == "__main__":
    main()
