"""Prepare the MTP layer from the managed Qwen4 IQ3 GGUF.

Writes the Strata MtpDrafter runtime files. The routed expert blocks keep
their original Q4_K bytes. Only the drafter's dense projections are recoded.
With a verified overlay, the unchanged shard supplies only GGUF metadata.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


# Installed Python uses ._pth and does not include the script directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from _paths import gguf_lib
from gguf_reader import BLOCK_GEOMETRY, GGUFFile


WIDTH = 2048
EXPERT_WIDTH = 512
EXPERT_COUNT = 256
HC_COUNT = 4
HC_RANK = 256
ATTENTION_HEADS = 16
KV_HEADS = 2
HEAD_WIDTH = 256
HC_WIDTH = WIDTH * HC_COUNT
PREFIX = "blk.40."
IQ3_MTP_RANGE = (16_024_929_376, 16_511_721_568)
IQ3_MTP_TENSOR_COUNT = 30


class EmbeddedDraft:
    def __init__(self, source: Path, mtp_overlay: Path | None = None):
        self.gguf = GGUFFile(source)
        expected_meta = {
            "general.architecture": "qwen4exp",
            "qwen4exp.embedding_length": WIDTH,
            "qwen4exp.expert_feed_forward_length": EXPERT_WIDTH,
            "qwen4exp.expert_count": EXPERT_COUNT,
            "qwen4exp.hyper_connection.count": HC_COUNT,
            "qwen4exp.hyper_connection.low_rank": HC_RANK,
            "qwen4exp.attention.head_count": ATTENTION_HEADS,
            "qwen4exp.attention.head_count_kv": KV_HEADS,
            "qwen4exp.attention.key_length": HEAD_WIDTH,
            "qwen4exp.attention.value_length": HEAD_WIDTH,
            "qwen4exp.block_count": 41,
            "qwen4exp.nextn_predict_layers": 1,
        }
        metadata = self.gguf.metadata
        for name, value in expected_meta.items():
            if metadata.get(name) != value:
                raise ValueError(f"{name}: expected {value!r}, got {metadata.get(name)!r}")

        self.tensors = {}
        for tensor in self.gguf.tensors:
            if not tensor.name.startswith(PREFIX):
                continue
            name = tensor.name.removeprefix(PREFIX)
            if name in self.tensors:
                raise ValueError(f"duplicate drafter tensor {tensor.name}")
            self.tensors[name] = tensor
        self.data_start = self.gguf.data_start
        if mtp_overlay is None:
            self.mapped = np.memmap(source, dtype=np.uint8, mode="r")
        else:
            start, end = self._overlay_range()
            self.mapped = np.memmap(mtp_overlay, dtype=np.uint8, mode="r")
            if self.mapped.size != end - start:
                raise ValueError("Qwen4 MTP overlay size does not match its GGUF range")
            self.data_start -= start
        self.quants = gguf_lib().quants

    def _overlay_range(self) -> tuple[int, int]:
        ordered = sorted(self.gguf.tensors, key=lambda tensor: tensor.offset)
        indices = [i for i, tensor in enumerate(ordered) if tensor.name.startswith(PREFIX)]
        if (len(indices) != IQ3_MTP_TENSOR_COUNT
                or indices != list(range(indices[0], indices[-1] + 1))
                or indices[-1] + 1 == len(ordered)):
            raise ValueError("Qwen4 MTP overlay requires the contiguous IQ3 drafter layout")
        start = self.gguf.data_start + ordered[indices[0]].offset
        end = self.gguf.data_start + ordered[indices[-1] + 1].offset
        if (start, end) != IQ3_MTP_RANGE:
            raise ValueError("Qwen4 MTP overlay range does not match the IQ3 shard")
        for index in indices:
            tensor = ordered[index]
            size = tensor.expected_bytes()
            if not size or tensor.offset + size > ordered[index + 1].offset:
                raise ValueError(f"{tensor.name}: invalid position in the Qwen4 MTP overlay")
        return start, end

    def raw(self, name: str, shape: tuple[int, ...], kind: str) -> np.ndarray:
        tensor = self.tensors.get(name)
        if tensor is None:
            raise ValueError(f"{PREFIX + name} is required in the first GGUF shard")
        if tuple(tensor.shape) != shape or tensor.type_name != kind:
            raise ValueError(
                f"{tensor.name}: expected {kind} {shape}, got {tensor.type_name} {tuple(tensor.shape)}"
            )
        start = self.data_start + tensor.offset
        size = tensor.expected_bytes()
        if size is None or start < 0 or start + size > self.mapped.size:
            raise ValueError(f"{tensor.name}: GGUF tensor data is truncated")
        return self.mapped[start:start + size]

    def floats(self, name: str, rows: int, cols: int) -> np.ndarray:
        raw = self.raw(name, (cols, rows), "Q4_K")
        return self.quants.dequantize(raw, "Q4_K").reshape(rows, cols)

    def norm(self, name: str, cols: int) -> np.ndarray:
        # The GGUF converter has already folded the gamma offset.
        return self.raw(name, (cols,), "F32").view("<f4").reshape(1, cols)

    def write_experts(self, output: Path) -> None:
        tensors = [
            self.raw("ffn_gate_exps.weight", (WIDTH, EXPERT_WIDTH, EXPERT_COUNT), "Q4_K"),
            self.raw("ffn_up_exps.weight", (WIDTH, EXPERT_WIDTH, EXPERT_COUNT), "Q4_K"),
            self.raw("ffn_down_exps.weight", (EXPERT_WIDTH, WIDTH, EXPERT_COUNT), "Q4_K"),
        ]
        block, block_bytes = BLOCK_GEOMETRY["Q4_K"]
        plane_bytes = WIDTH * EXPERT_WIDTH // block * block_bytes
        with (output / "experts.bin").open("wb") as file:
            for expert in range(EXPERT_COUNT):
                begin = expert * plane_bytes
                for tensor in tensors:
                    file.write(tensor[begin:begin + plane_bytes])
        exp_type = self.tensors["ffn_gate_exps.weight"].type_id
        (output / "experts.txt").write_text(
            f"format native\ngu_type {exp_type}\nd_type {exp_type}\n"
            f"n_expert {EXPERT_COUNT}\nn_embd {WIDTH}\nn_ff {EXPERT_WIDTH}\n"
            f"blob_bytes {len(tensors) * plane_bytes}\n",
            encoding="utf-8", newline="\n",
        )

    def write_dense(self, output: Path) -> None:
        index = []
        with (output / "dense.bin").open("wb") as file:
            def write(name: str, kind: str, values: np.ndarray) -> None:
                if not np.isfinite(values).all():
                    raise ValueError(f"{name} contains non-finite weights")
                rows, cols = values.shape
                raw = self.quants.quantize(values, kind.upper()).tobytes()
                file.write(bytes(-file.tell() % 256))
                offset = file.tell()
                file.write(raw)
                index.append(f"{name} {kind} {rows} {cols} {offset} {len(raw)}\n")

            # llama.cpp's Qwen4Exp converter cat([fc_embedding, fc_hidden], dim=1).
            eh = self.floats("nextn.eh_proj.weight", WIDTH, 2 * WIDTH)
            write("fc_embedding.weight", "q8_0", eh[:, :WIDTH])
            write("fc_hidden.weight", "q8_0", eh[:, WIDTH:])
            write("pre_fc_norm_embedding.weight", "f32", self.norm("nextn.enorm.weight", WIDTH))
            write("pre_fc_norm_hidden.weight", "f32", self.norm("nextn.hnorm.weight", HC_WIDTH))

            for prefix, key in (("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")):
                merged = self.floats(f"{key}_down_inject.weight", HC_RANK + HC_COUNT, HC_WIDTH)
                write(f"{prefix}.hc_norm.weight", "f32", self.norm(f"{key}_norm.weight", HC_WIDTH))
                write(f"{prefix}.input_mix_weight_down.weight", "bf16", merged[:HC_RANK])
                write(f"{prefix}.input_mix_weight_up.weight", "bf16",
                      self.floats(f"{key}_up.weight", HC_WIDTH, HC_RANK))
                write(f"{prefix}.block_inject_weight.weight", "bf16", merged[HC_RANK:])

            for name, src, rows, cols in (
                ("self_attn.q_proj", "attn_q", ATTENTION_HEADS * 2 * HEAD_WIDTH, WIDTH),
                ("self_attn.k_proj", "attn_k", KV_HEADS * HEAD_WIDTH, WIDTH),
                ("self_attn.v_proj", "attn_v", KV_HEADS * HEAD_WIDTH, WIDTH),
                ("self_attn.o_proj", "attn_output", WIDTH, ATTENTION_HEADS * HEAD_WIDTH),
                ("mlp.shared_expert.gate_proj", "ffn_gate_shexp", EXPERT_WIDTH, WIDTH),
                ("mlp.shared_expert.up_proj", "ffn_up_shexp", EXPERT_WIDTH, WIDTH),
                ("mlp.shared_expert.down_proj", "ffn_down_shexp", WIDTH, EXPERT_WIDTH),
            ):
                write(f"{name}.weight", "q8_0", self.floats(f"{src}.weight", rows, cols))
            for axis in ("q", "k"):
                write(f"self_attn.{axis}_norm.weight", "f32", self.norm(f"attn_{axis}_norm.weight", HEAD_WIDTH))
            router = self.raw("ffn_gate_inp.weight", (WIDTH, EXPERT_COUNT), "F32")
            write("mlp.gate.weight", "bf16", router.view("<f4").reshape(EXPERT_COUNT, WIDTH))
            write("mlp.shared_expert_gate.weight", "bf16", self.norm("ffn_gate_inp_shexp.weight", WIDTH))
            write("hyper_connection_mixer.hc_norm.weight", "f32", self.norm("nextn.hc_head_norm.weight", HC_WIDTH))
            write("hyper_connection_mixer.input_mix_weight_down.weight", "bf16",
                  self.floats("nextn.hc_head_down.weight", HC_RANK, HC_WIDTH))
            write("hyper_connection_mixer.input_mix_weight_up.weight", "bf16",
                  self.floats("nextn.hc_head_up.weight", HC_WIDTH, HC_RANK))
        (output / "dense.txt").write_text("".join(index), encoding="utf-8", newline="\n")


def prepare(source: Path, output: Path, mtp_overlay: Path | None = None) -> None:
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    draft = EmbeddedDraft(source, mtp_overlay)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".qwen4-mtp-", dir=output.parent) as scratch:
        staged = Path(scratch) / "pack"
        staged.mkdir()
        draft.write_dense(staged)
        draft.write_experts(staged)
        os.rename(staged, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True, help="first model shard with the embedded MTP layer")
    parser.add_argument("--mtp-overlay", type=Path, help="verified IQ3 drafter byte range")
    parser.add_argument("--out", type=Path, required=True, help="new drafter pack directory")
    args = parser.parse_args()
    try:
        prepare(args.gguf, args.out, args.mtp_overlay)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    layer = "updated" if args.mtp_overlay is not None else "embedded"
    print(f"Prepared {layer} Qwen4 MTP weights: {args.out}")


if __name__ == "__main__":
    main()
