"""Prepare a Qwen4 pack from TinyStrata's verified managed shards."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

# The redistributable Python's ._pth does not include the script directory.
TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

from exit_with_parent import exit_with_parent
from gguf_reader import GGUFFile
import make_profile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    metadata = GGUFFile(args.gguf).metadata
    blocks = metadata.get("qwen4exp.block_count")
    draft = metadata.get("qwen4exp.nextn_predict_layers", 0)
    experts = metadata.get("qwen4exp.expert_count")
    if (metadata.get("general.architecture") != "qwen4exp" or type(blocks) is not int
            or type(draft) is not int or draft < 0 or blocks - draft != 40 or experts != 256):
        parser.error("expected Qwen4 with 40 trunk layers and 256 Experts")

    tokenizer = args.out / "tokenizer"
    if not all((tokenizer / name).is_file() for name in ("vocab.json", "chat_template.jinja")):
        parser.error("extract the TinyStrata tokenizer into the pack before preparing it")
    exit_with_parent({"STRATA_EXIT_WITH_PARENT": "1"})
    subprocess.run([sys.executable, "-B", str(TOOLS / "iq_pack.py"),
                    "--gguf", str(args.gguf), "--out", str(args.out), "--compat-bf16"],
                   env={**os.environ, "STRATA_EXIT_WITH_PARENT": str(os.getpid())}, check=True)
    make_profile.N_LAYER = blocks - draft
    order = [(layer, expert) for expert in range(experts) for layer in range(make_profile.N_LAYER)]
    make_profile.write_profile(args.out / "expert-profile-40x256.bin", order, experts)


if __name__ == "__main__":
    main()
