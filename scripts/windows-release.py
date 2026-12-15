"""Assemble and verify the exact Windows download set. Publishing is explicit."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
REPO = "kbc20f11/TinyStrata"
EXES = ("TinyStrataUISetup.exe", "TinyStrataSetup.exe")
BACKENDS = ("cuda", "hip", "sycl")


def version_tag(tag):
    if not re.fullmatch(r"v(?:0|[1-9][0-9]{0,4})(?:\.(?:0|[1-9][0-9]{0,4})){3}", tag) or any(
            int(item) > 65535 for item in tag[1:].split(".")):
        raise ValueError("Specify the four-part Windows release tag, e.g. v1.0.0.1")
    return tag


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def url(tag, name):
    return f"https://github.com/{REPO}/releases/download/{version_tag(tag)}/{name}"


def expected_names(revision):
    if not re.fullmatch("[a-f0-9]{40}", revision):
        raise ValueError("Expected a full Git revision")
    return [*EXES, f"TinyStrata-ui-windows-x64-{revision[:12]}.zip",
            *(f"TinyStrata-api-windows-x64-{backend}-{revision[:12]}.zip" for backend in BACKENDS)]


def check_pair(path):
    value = digest(path)
    fields = path.with_name(path.name + ".sha256").read_text("utf-8-sig").split()
    if fields != [value, path.name]:
        raise ValueError(f"Checksum or filename mismatch for {path.name}")
    return value


def inventory(folder, revision):
    names = expected_names(revision)
    expected = set(names) | {name + ".sha256" for name in names}
    if {p.name for p in folder.iterdir()} != expected:
        raise ValueError("Release must contain only the two installers, four archives and six checksums")
    return {**{name: check_pair(folder / name) for name in names},
            **{name: digest(folder / name) for name in expected if name.endswith(".sha256")}}


def check_archive(path, backend, revision, tag):
    with zipfile.ZipFile(path) as z:
        def metadata(name):
            return json.loads(z.read("TinyStrata/" + name).decode("utf-8-sig"))
        ui = backend == "ui"
        if metadata("ui/VERSION.json" if ui else "VERSION.json")["revision"] != revision:
            raise ValueError(f"Wrong source for {path.name}")
        if ui:
            if "TinyStrataNative.exe" not in z.namelist() or "TinyStrata/ui/native/desktop.py" not in z.namelist():
                raise ValueError("Missing WebView2 host or worker")
            if f'const tinyStrataVersion = "{tag}"' not in z.read("TinyStrata/ui/web/app.js").decode("utf-8"):
                raise ValueError("Wrong chat version")
        else:
            if f'PRODUCT_VERSION = "{tag[1:]}"' not in z.read("TinyStrata/serve/__init__.py").decode("utf-8"):
                raise ValueError("Wrong API version")
            receipt = metadata(("intel" if backend == "sycl" else backend) + "-build.json")
            if receipt.get("revision") != revision or (backend == "sycl" and
                    (receipt.get("native_source") != "source-build" or receipt.get("api_revision") != revision)):
                raise ValueError(f"Stale native build for {path.name}")


def assemble(folder, compiler, revision, tag):
    output = folder / "candidate"
    output.mkdir(exist_ok=False)
    names = expected_names(revision)
    for backend, name in zip(BACKENDS, names[3:]):
        archive = folder / backend / name
        check_pair(archive)
        check_archive(archive, backend, revision, tag)
        # Same runner volume. Avoid an extra multi-GB copy.
        (output / name).hardlink_to(archive)
    ui = output / names[2]
    subprocess.run([sys.executable, "-B", "scripts/package-windows-ui.py", "--output", str(ui)],
                   env={**os.environ, "TINYSTRATA_RELEASE_TAG": tag}, check=True, cwd=ROOT)
    check_archive(ui, "ui", revision, tag)
    command = ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File",
               "scripts/build-windows-setup.ps1", "-Compiler", str(compiler), "-OutputDirectory", str(output),
               "-SetupVersion", tag[1:], "-RequiredEngineCommit", revision]
    for prefix, name in zip(("Cuda", "Hip", "Intel"), names[3:]):
        command += [f"-{prefix}Package", str(output / name), f"-{prefix}Url", url(tag, name)]
    subprocess.run(command, cwd=ROOT, check=True)
    subprocess.run(command + ["-UiPackage", str(ui), "-UiUrl", url(tag, ui.name)], cwd=ROOT, check=True)
    for name in names:
        (output / (name + ".sha256")).write_text(f"{digest(output / name)}  {name}\n", encoding="ascii")
    inventory(output, revision)


def gh(*args):
    return subprocess.check_output(["gh", *args], cwd=ROOT).decode("utf-8").strip()


def require_unused(tag):
    version_tag(tag)
    refs = json.loads(gh("api", f"repos/{REPO}/git/matching-refs/tags/{tag}"))
    if any(r["ref"] == f"refs/tags/{tag}" for r in refs):
        raise ValueError(f"{tag} already exists. Choose a new version.")
    releases = gh("api", "--paginate", f"repos/{REPO}/releases?per_page=100", "--jq", ".[].tag_name")
    if tag in releases.splitlines():
        raise ValueError(f"{tag} already exists as a release or draft.")


def release_notes(tag):
    return (f"**[チャット版をダウンロード（TinyStrataUISetup.exe）]({url(tag, EXES[0])})**\n\n"
            "Windows でチャットする方は、このファイルだけを実行してください。GPU に合うファイルは自動で取得します。"
            "起動後に「モデル管理」で使いたいモデルをダウンロードしてください。\n\n"
            f"API だけを使う方は [API 版（TinyStrataSetup.exe）]({url(tag, EXES[1])}) を選んでください。\n\n"
            "チャット版は「設定 → 情報」で「再起動して更新」を押します。"
            "更新欄がない場合や API 版は、同じ種類のインストーラーを実行してください。"
            "更新先が一つに決まる場合はフォルダーの指定を省略します。"
            "モデル・設定・チャット履歴は引き継がれます。\n\n"
            "Windows x64 向け。チャット版には Microsoft Edge WebView2 ランタイムが必要です。"
            "インストーラーは未署名です。SHA-256 は下の Assets にあります。\n")


def verify_downloads(tag, checksums):
    for name, expected in checksums.items():
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url(tag, name), timeout=90) as response:
                    sha = hashlib.sha256()
                    for block in iter(lambda: response.read(1024 * 1024), b""):
                        sha.update(block)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(5)
        if sha.hexdigest() != expected:
            raise ValueError(f"Public download mismatch for {name}")
        print("Verified", name, flush=True)


def publish(folder, revision, tag):
    if (os.getenv("GITHUB_EVENT_NAME") != "workflow_dispatch" or os.getenv("GITHUB_REF") != "refs/heads/main"
            or os.getenv("GITHUB_REPOSITORY") != REPO or os.getenv("GITHUB_SHA") != revision
            or os.getenv("PUBLISH_WINDOWS_RELEASE") != "true"):
        raise ValueError("Publication requires an explicit main release dispatch")
    require_unused(tag)
    checksums = inventory(folder, revision)
    for backend, name in zip(("ui", *BACKENDS), expected_names(revision)[2:]):
        check_archive(folder / name, backend, revision, tag)
    with tempfile.TemporaryDirectory() as temp:
        notes = Path(temp) / "notes.md"
        notes.write_text(release_notes(tag), encoding="utf-8")
        gh("release", "create", tag, "--repo", REPO, "--draft", "--target", revision,
           "--title", f"TinyStrata Windows インストーラー {tag}", "--notes-file", str(notes),
           *(str(folder / name) for name in sorted(checksums)))
    draft = json.loads(gh("release", "view", tag, "--repo", REPO, "--json",
                          "isDraft,targetCommitish,assets"))
    if (not draft["isDraft"] or draft["targetCommitish"] != revision or len(draft["assets"]) != len(checksums)
            or {a["name"]: a["digest"] for a in draft["assets"]} !=
               {n: "sha256:" + sha for n, sha in checksums.items()}):
        raise ValueError("The draft does not match the tested release. Publication stopped.")
    gh("release", "edit", tag, "--repo", REPO, "--draft=false", "--latest")
    verify_downloads(tag, checksums)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("preflight", "assemble", "publish"))
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--compiler", type=Path)
    args = parser.parse_args()
    tag = version_tag(os.environ["TINYSTRATA_RELEASE_TAG"])
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if args.command == "preflight":
        require_unused(tag)
    elif args.command == "assemble":
        assemble(args.folder.resolve(), args.compiler.resolve(), revision, tag)
    else:
        publish(args.folder.resolve(), revision, tag)


if __name__ == "__main__":
    main()
