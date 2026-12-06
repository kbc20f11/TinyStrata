"""Start the Windows API with the runtime installed by TinyStrata Setup."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from serve.intel_models import MODEL_CONFIGS
from serve.install_guard import assert_installation_ready


APP = Path(__file__).resolve().parent
ROOT = APP.parent
WORK = ROOT / "TinyStrata-work"
HIP_BUILD = WORK / "build-hip"
FAMILIES = {"qwen36": "qwen3.6-35b-a3b", "tiel": "tiel-coder-35b-a3b",
            "gemma4": "gemma-4-26b-a4b-it", "lfm2": "lfm2.5-24b-a2b",
            "clover": "clover-35b-a3b-preview", "inkling2": "inkling-2-mini", "qwen4": "qwen4-35b-a3b"}
ALIASES = {"qwen3.6": "qwen36", "tiel-coder": "tiel", "gemma-4": "gemma4",
           "lfm2.5": "lfm2", "inkling-2-mini": "inkling2", "qwen4-35b-a3b": "qwen4"}
HIP_ENGINES = {"gemma4": "tinystrata-gemma4.exe", "lfm2": "tinystrata-lfm2.exe",
               "inkling2": "tinystrata-inkling2.exe", "qwen4": "tinystrata-qwen4.exe"}


def manifest(name: str) -> dict:
    return json.loads((APP / name).read_text(encoding="utf-8-sig"))


def verify_file(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Invalid SHA-256 for {path.name}")


def verify_package(backend: str, expected: str | None) -> None:
    if expected is not None and expected != backend:
        raise ValueError(f"The selected ZIP contains the {backend} runtime, not {expected}")
    if backend == "hip":
        from portable_hip import recipe
        plan = recipe(APP)
        report = manifest("hip-build.json")
        targets = ("gfx1200", "gfx1201")
        engines = {"tinystrata.exe", "tinystrata-vision.exe", *HIP_ENGINES.values()}
        qwen4 = HIP_ENGINES["qwen4"]
        declared = set(plan["binaries"])
        if (report["revision"] != manifest("VERSION.json")["revision"]
                or tuple(report["architectures"]) != targets
                or declared not in (engines, engines - {qwen4})
                or declared != set(report["binaries"])):
            raise ValueError("The AMD builds do not match the source revision and RDNA 4 targets")
        for name, info in report["binaries"].items():
            verify_file(HIP_BUILD / name, info["sha256"])
        if qwen4 in declared:
            tools = report.get("qwen4_tools")
            promised = plan.get("qwen4_tools", ())
            required = {"prepare_qwen4.py", "prepare_qwen4_mtp.py", "iq_pack.py"}
            if (tuple(report["binaries"][qwen4].get("architectures", ())) != targets
                    or not isinstance(tools, dict) or set(tools) != set(promised)
                    or not required <= tools.keys()
                    or any(not re.fullmatch(r"[a-z_0-9]+\.py|draft_vocab\.bin", name) for name in tools)):
                raise ValueError("The AMD build receipt does not cover the Qwen4 RDNA 4 engine and packers")
            if tools.get("draft_vocab.bin") != plan.get("qwen4_draft_vocab_sha256"):
                raise ValueError("The Qwen4 draft vocabulary does not match the pinned source")
            for name, expected_hash in tools.items():
                verify_file(HIP_BUILD / "qwen4-tools" / name, expected_hash)
        elif (HIP_BUILD / qwen4).exists():
            raise ValueError("The AMD package contains an unverified Qwen4 engine")
    else:
        from portable_intel import verify_intel_package
        verify_intel_package(ROOT)


def hip_launch_args(family: str, gpu: int | None) -> list[str]:
    from serve.hip_runtime import runtime_environment
    from serve.windows_amd_telemetry import hip_cards
    from serve.windows_gpu_memory import dxgi_adapters
    from portable_hip import AMD_TARGETS

    executable = HIP_BUILD / HIP_ENGINES.get(family, "tinystrata.exe")
    if family == "qwen4" and not executable.is_file():
        raise ValueError("Install a portable AMD package that includes Qwen4.")
    libraries = HIP_BUILD / "hip-sdk" / "bin"
    env = runtime_environment({"backend": "hip", "exe": executable, "lib_dirs": [str(libraries)]}, os.environ)
    adapters = {a["luid"] for a in dxgi_adapters()
                if a["vendor_id"] == 0x1002 and a["device_id"] in AMD_TARGETS}
    devices = [d for d in hip_cards(env) if d.get("luid") in adapters and d.get("integrated") is not True]
    if gpu is not None:
        devices = [d for d in devices if d["index"] == gpu]
    if not devices:
        raise ValueError("No supported Radeon RDNA 4 GPU is available to HIP. Check the AMD graphics driver.")
    device = max(devices, key=lambda d: (d.get("mem_total") or 0, -d["index"]))
    return ["--backend", "hip", "--model-family", family, "--exe", str(executable),
            "--lib-dir", str(libraries), "--gpu", str(device["index"])]


def run_api(args: list[str]) -> int:
    return subprocess.call([sys.executable, "-B", str(APP / "run.py"), *args], cwd=APP)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, add_help=False, allow_abbrev=False)
    parser.add_argument("--model-family", default="gemma4", choices=(*FAMILIES, *ALIASES))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--verify-package", action="store_true")
    parser.add_argument("--expected-backend", choices=("hip", "sycl"))
    parser.add_argument("--prepare-runtime", type=Path, metavar="CACHE")
    parser.add_argument("--previous-hip-sdk", type=Path)
    parser.add_argument("--check-device", action="store_true")
    args, extra = parser.parse_known_args()
    if "-h" in extra or "--help" in extra:
        return run_api(extra)
    try:
        package = manifest("package-runtime.json")
        backend = package.get("backend")
        if package.get("schema") != 1 or backend not in ("hip", "sycl"):
            raise ValueError("Unknown portable TinyStrata runtime")
        if args.verify_package:
            verify_package(backend, args.expected_backend)
            print("TinyStrata package verified.", flush=True)
            return 0
        if args.prepare_runtime is not None:
            if backend == "hip":
                from portable_hip import prepare_runtime
                prepare_runtime(APP, HIP_BUILD, args.prepare_runtime, previous=args.previous_hip_sdk)
            print("TinyStrata runtime prepared.", flush=True)
            return 0
        assert_installation_ready(work_root=WORK)
        family = ALIASES.get(args.model_family, args.model_family)
        model = FAMILIES[family]
        if backend == "hip":
            launch = hip_launch_args(family, args.gpu)
            if args.check_device:
                print("TinyStrata GPU verified.", flush=True)
                return 0
            if args.config:
                launch += ["--config", str(args.config.resolve())]
        else:
            from portable_intel import available_families, confirm_b390_device, intel_launch_args
            installed = available_families(ROOT)
            if family not in installed:
                raise ValueError(f"The portable Intel package does not include {family}.")
            launch = intel_launch_args(ROOT, family)
            if args.check_device:
                confirm_b390_device(ROOT)
                print("TinyStrata GPU verified.", flush=True)
                return 0
            if args.gpu is not None:
                extra += ["--gpu", str(args.gpu)]
            config_dir = (args.config.resolve().parent if args.config else WORK / "runtime" / ".tinystrata")
            selected = args.config.resolve() if args.config else config_dir / MODEL_CONFIGS[model]
            for peer in installed:
                if peer != family:
                    peer_model = FAMILIES[peer]
                    peer_config = config_dir / MODEL_CONFIGS[peer_model]
                    status = run_api(intel_launch_args(ROOT, peer) + ["--config", str(peer_config), "--configure-only"])
                    if status:
                        return status
            launch += ["--config", str(selected)]
        return run_api(["--host", "127.0.0.1", "--port", "18080", *launch, *extra])
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        parser.exit(1, f"TinyStrata runtime: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
