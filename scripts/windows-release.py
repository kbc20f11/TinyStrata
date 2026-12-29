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
BETA_SUFFIX = "-beta.1"
SETUP_PREFIX = {"cuda": "Cuda", "hip": "Hip", "sycl": "Intel"}


def version_tag(tag):
    numeric = tag.removesuffix(BETA_SUFFIX)
    if not re.fullmatch(r"v(?:0|[1-9][0-9]{0,4})(?:\.(?:0|[1-9][0-9]{0,4})){3}", numeric) or any(
            int(item) > 65535 for item in numeric[1:].split(".")):
        raise ValueError("Specify the four-part Windows release tag, e.g. v1.0.0.1")
    return tag


def backends(tag):
    return ("cuda", "sycl") if tag.endswith(BETA_SUFFIX) else BACKENDS


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def url(tag, name):
    return f"https://github.com/{REPO}/releases/download/{version_tag(tag)}/{name}"


def expected_names(revision, tag=""):
    if not re.fullmatch("[a-f0-9]{40}", revision):
        raise ValueError("Expected a full Git revision")
    return [*EXES, f"TinyStrata-ui-windows-x64-{revision[:12]}.zip",
            *(f"TinyStrata-api-windows-x64-{backend}-{revision[:12]}.zip" for backend in backends(tag))]


def check_pair(path):
    value = digest(path)
    fields = path.with_name(path.name + ".sha256").read_text("utf-8-sig").split()
    if fields != [value, path.name]:
        raise ValueError(f"Checksum or filename mismatch for {path.name}")
    return value


def inventory(folder, revision, tag=""):
    names = expected_names(revision, tag)
    expected = set(names) | {name + ".sha256" for name in names}
    if {p.name for p in folder.iterdir()} != expected:
        raise ValueError(f"Unexpected release inventory for {backends(tag)}")
    return {**{name: check_pair(folder / name) for name in names},
            **{name: digest(folder / name) for name in expected if name.endswith(".sha256")}}


def check_archive(path, backend, revision, tag):
    product = version_tag(tag).removesuffix(BETA_SUFFIX)
    with zipfile.ZipFile(path) as z:
        def metadata(name):
            return json.loads(z.read("TinyStrata/" + name).decode("utf-8-sig"))
        ui = backend == "ui"
        if metadata("ui/VERSION.json" if ui else "VERSION.json")["revision"] != revision:
            raise ValueError(f"Wrong source for {path.name}")
        if ui:
            if "TinyStrataNative.exe" not in z.namelist() or "TinyStrata/ui/native/desktop.py" not in z.namelist():
                raise ValueError("Missing WebView2 host or worker")
            if f'const tinyStrataVersion = "{product}"' not in z.read("TinyStrata/ui/web/app.js").decode("utf-8"):
                raise ValueError("Wrong chat version")
        else:
            source = z.read("TinyStrata/serve/__init__.py").decode("utf-8").splitlines()
            if (f'PRODUCT_VERSION = "{product[1:]}"' not in source or
                    f'PRODUCT_PRERELEASE = {tag.endswith(BETA_SUFFIX)}' not in source):
                raise ValueError("Wrong API version")
            receipt = metadata(("intel" if backend == "sycl" else backend) + "-build.json")
            if receipt.get("revision") != revision or (backend == "sycl" and
                    (receipt.get("native_source") != "source-build" or receipt.get("api_revision") != revision)):
                raise ValueError(f"Stale native build for {path.name}")


def assemble(folder, compiler, revision, tag):
    output = folder / "candidate"
    output.mkdir(exist_ok=False)
    names = expected_names(revision, tag)
    for backend, name in zip(backends(tag), names[3:]):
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
               "-SetupVersion", tag[1:].removesuffix(BETA_SUFFIX), "-RequiredEngineCommit", revision]
    if tag.endswith(BETA_SUFFIX):
        command.append("-Beta")
    for backend, name in zip(backends(tag), names[3:]):
        prefix = SETUP_PREFIX[backend]
        command += [f"-{prefix}Package", str(output / name), f"-{prefix}Url", url(tag, name)]
    subprocess.run(command, cwd=ROOT, check=True)
    subprocess.run(command + ["-UiPackage", str(ui), "-UiUrl", url(tag, ui.name)], cwd=ROOT, check=True)
    for name in names:
        (output / (name + ".sha256")).write_text(f"{digest(output / name)}  {name}\n", encoding="ascii")
    inventory(output, revision, tag)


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
    if tag.endswith(BETA_SUFFIX):
        return (f"**[チャット版をダウンロード（TinyStrataUISetup.exe）]({url(tag, EXES[0])})**\n\n"
                f"API だけを使う方は [API 版（TinyStrataSetup.exe）]({url(tag, EXES[1])}) を選んでください。\n\n"
                "このベータ版は Windows x64 の対応 NVIDIA GPU（CUDA）と Intel Arc B390（SYCL）向けです。"
                "Radeon をお使いの方は[正式版](https://github.com/kbc20f11/TinyStrata/releases/latest)をご利用ください。\n\n"
                "通常の自動更新には配信されません。上のどちらか一方を実行すると、必要なファイルを自動で取得します。"
                "更新する場合は、今お使いの版と同じ種類のインストーラーを選んでください。\n\n"
                "チャット版には Microsoft Edge WebView2 ランタイムが必要です。"
                "インストーラーは未署名です。SHA-256 は下の Assets にあります。\n")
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
    beta = tag.endswith(BETA_SUFFIX)
    checksums = inventory(folder, revision, tag)
    for backend, name in zip(("ui", *backends(tag)), expected_names(revision, tag)[2:]):
        check_archive(folder / name, backend, revision, tag)
    with tempfile.TemporaryDirectory() as temp:
        notes = Path(temp) / "notes.md"
        notes.write_text(release_notes(tag), encoding="utf-8")
        gh("release", "create", tag, "--repo", REPO, "--draft", "--target", revision,
           *(["--prerelease"] if beta else []),
           "--title", f"TinyStrata Windows インストーラー {tag}", "--notes-file", str(notes),
           *(str(folder / name) for name in sorted(checksums)))
    draft = json.loads(gh("release", "view", tag, "--repo", REPO, "--json",
                          "isDraft,isPrerelease,targetCommitish,assets"))
    if (not draft["isDraft"] or draft["isPrerelease"] != beta or
            draft["targetCommitish"] != revision or len(draft["assets"]) != len(checksums)
            or {a["name"]: a["digest"] for a in draft["assets"]} !=
               {n: "sha256:" + sha for n, sha in checksums.items()}):
        raise ValueError("The draft does not match the tested release. Publication stopped.")
    gh("release", "edit", tag, "--repo", REPO, "--draft=false",
       *(["--prerelease", "--latest=false"] if beta else ["--latest"]))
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
