"""Require Issue #30 evidence for new entries in the managed model catalog."""

import argparse
from io import BytesIO
import json
from math import isfinite
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tempfile
from zipfile import ZipFile


EVIDENCE = PurePosixPath("benchmark/model-additions")
DEFERRAL = re.compile(
    r"https://github\.com/kbc20f11/TinyStrata/"
    r"(?:issues/[1-9]\d*#issuecomment-[1-9]\d*|pull/[1-9]\d*#pullrequestreview-[1-9]\d*)"
)


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root)


def model_ids(root):
    # Import the actual catalog, including IDs provided by model modules.
    code = (
        "import json, sys; sys.path.insert(0, '.'); "
        "from serve.model_profiles import _MODELS; print(json.dumps(sorted(_MODELS)))"
    )
    return set(json.loads(subprocess.check_output([sys.executable, "-I", "-S", "-B", "-c", code], cwd=root)))


def base_model_ids(root, base):
    archive = git(root, "archive", "--format=zip", base, "--", "serve")
    with tempfile.TemporaryDirectory(prefix="tinystrata-model-base-") as directory:
        with ZipFile(BytesIO(archive)) as sources:
            sources.extractall(directory)
        return model_ids(directory)


def check_report(root, value, field):
    if not isinstance(value, str) or not value.startswith("benchmark/results/"):
        raise ValueError(f"{field} must name a checked-in report under benchmark/results/")
    path = PurePosixPath(value)
    if path.suffix != ".md" or path != PurePosixPath("benchmark/results", path.name) or path.as_posix() != value:
        raise ValueError(f"{field} must name a Markdown report directly under benchmark/results/")
    if not (root / path).is_file() or git(root, "cat-file", "-t", f"HEAD:{path}") != b"blob\n":
        raise ValueError(f"{field} points to a missing or uncommitted report: {path}")


def check_kv_comparison(root, comparison):
    if not isinstance(comparison, dict):
        raise ValueError("kv_comparison must contain measured FP8 and INT8 results")
    check_report(root, comparison.get("report"), "kv_comparison.report")
    hardware = comparison.get("hardware")
    if not isinstance(hardware, str) or not hardware.strip():
        raise ValueError("kv_comparison.hardware must identify the GPU used for both runs")

    for kv in ("fp8", "int8"):
        result = comparison.get(kv)
        if not isinstance(result, dict):
            raise ValueError(f"kv_comparison.{kv} must contain measured throughput and a quality outcome")
        for metric in ("generation_tok_s", "prefill_4k_tok_s", "prefill_16k_tok_s"):
            value = result.get(metric)
            finite = type(value) is int or (type(value) is float and isfinite(value))
            if not finite or value <= 0:
                raise ValueError(f"kv_comparison.{kv}.{metric} must be a finite positive number")
        if result.get("quality") not in ("pass", "regression"):
            raise ValueError(f"kv_comparison.{kv}.quality must be pass or regression")

    selected = comparison.get("selected_default")
    if selected not in ("fp8", "int8"):
        raise ValueError("kv_comparison.selected_default must be fp8 or int8")
    if comparison[selected]["quality"] != "pass":
        raise ValueError("kv_comparison.selected_default must pass the quality checks")


def check_evidence(root, model):
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", model):
        raise ValueError(f"unsupported managed model ID: {model!r}")
    path = EVIDENCE / f"{model}.json"
    if not (root / path).is_file():
        raise ValueError(f"add {path} with the Issue #30 evidence")
    data = json.loads(git(root, "show", f"HEAD:{path}"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    for field in ("native_gpu", "output_quality", "benchmark"):
        check_report(root, data.get(field), field)
    if "kv_comparison" in data:
        check_kv_comparison(root, data["kv_comparison"])
    if "kv_deferral" in data:
        if not isinstance(data["kv_deferral"], str) or not DEFERRAL.fullmatch(data["kv_deferral"]):
            raise ValueError("kv_deferral must link directly to the TinyStrata maintainer's issue comment or PR review")
    if not {"kv_comparison", "kv_deferral"}.intersection(data):
        raise ValueError("record the FP8/INT8 comparison or link to a maintainer-reviewed deferral")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="PR base commit SHA")
    base = parser.parse_args().base
    if not re.fullmatch(r"[0-9a-f]{40}", base):
        parser.error("base must be a full Git commit SHA")
    root = Path.cwd()
    try:
        added = model_ids(root) - base_model_ids(root, base)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Could not compare the managed model catalogs: {error}\n")
    failed = False
    for model in sorted(added):
        try:
            check_evidence(root, model)
        except (ValueError, OSError, subprocess.CalledProcessError) as error:
            print(f"{model}: {error}", file=sys.stderr)
            failed = True
    if failed:
        return 1
    if added:
        print("Model addition evidence checked for " + ", ".join(sorted(added)))
    else:
        print("No new managed model IDs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
