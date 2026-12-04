"""Measure the experimental Qwen4 engine through TinyStrata's resident adapter.

Run from the checkout with python -m benchmark.qwen4_experiment. The Qwen4
executable is a separate q4_lite CUDA build of the patched Strata engine;
the same runner accepts TinyStrata's Qwen3.6 executable for a matched comparison.
The runner has no dependency on an installed app, its settings, or an API port.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import threading
import time

from serve.frontend import ChatTemplate
from serve.gguf_reader import GGUFFile
from serve.server import StrataEngine, child_env, model_tokenizer, tokenizer_stop_ids
from serve.stdio import configure_utf8_stdio
from serve.tokenizer import extract


def engine_args(options, arch: str) -> list[str]:
    context = ["--max-context", str(options.context)]
    if arch == "qwen4exp":
        if options.engram is None or options.pack is None or options.expert_profile is None:
            raise ValueError("Qwen4 requires --engram, --pack and --expert-profile")
        kv_args = {
            "resident": ["--no-kv-grow"],
            "grow": ["--kv-grow"],
            "grow-keep-experts": ["--kv-grow"],
            "stream": ["--no-kv-grow", "--kv-resident", "4096"],
        }[options.kv_placement]
        return [
            "--pack", str(options.pack),
            "--native", str(options.model),
            "--ple-gguf", str(options.engram),
            "--ple-io", options.engram_io,
            "--kv", "int8",
            "--expert-cache", "auto",
            "--expert-profile", str(options.expert_profile),
            "--spec", "2",
            "--suffix-draft", "0",
            "--lookup-chain", "0",
            "--prefill", str(options.chunk),
            "--conversation-cache-mib", "0",
            *(["--no-prefill-borrow"] if options.no_prefill_borrow else []),
            *kv_args,
            *context,
        ]
    if arch == "qwen35moe" and options.engram is None and options.pack is None:
        return [
            "--model", str(options.model),
            "--kv-type", "int8",
            "--mtp", "0",
            "--lookup-draft", "0",
            "--expert-profile", "off",
            "--chunk", str(options.chunk),
            *context,
        ]
    raise ValueError(f"Unsupported model configuration: {arch}")


def generate(engine, tokenizer, stop_ids: set[int], ids: list[int], max_new: int) -> dict:
    started = time.perf_counter()
    first = None
    output = []
    for token in engine.generate(ids, max_new, {"temperature": 0}, threading.Event()):
        if token is not None:
            if first is None:
                first = time.perf_counter()
            output.append(token)
    stats = dict(engine.last)
    if first is None or stats.get("finish") not in {"length", "stop"}:
        raise RuntimeError(f"Generation failed: {stats.get('finish', 'no tokens')}")
    prompt_read = stats.get("prompt_read", stats["prompt_tokens"] - stats.get("reused", 0))
    answer_ids = output[:-1] if output and output[-1] in stop_ids else output
    return {
        **stats,
        "prefill_tps": prompt_read * 1000 / stats["prompt_ms"] if stats["prompt_ms"] > 0 else None,
        "decode_tps": stats["generated"] * 1000 / stats["decode_ms"] if stats["decode_ms"] > 0 else None,
        "first_token_s": first - started,
        "wall_s": time.perf_counter() - started,
        "output_token_ids": output,
        "answer": tokenizer.decode(answer_ids),
    }


def main() -> None:
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--engram", type=Path)
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--expert-profile", type=Path)
    parser.add_argument("--engram-io", choices=["direct", "mmap"], default="direct")
    parser.add_argument("--kv-placement", choices=["resident", "grow", "grow-keep-experts", "stream"],
                        default="grow-keep-experts",
                        help="Qwen4 KV mode: full GPU, grow by lending slots, grow in free VRAM, or RAM-backed 4K GPU")
    parser.add_argument("--no-prefill-borrow", action="store_true",
                        help="Give Qwen4 prefill dedicated buffers instead of borrowing resident expert slots")
    parser.add_argument("--lib-dir", type=Path, action="append", default=[])
    parser.add_argument("--prompt", required=True, type=Path, action="append")
    parser.add_argument("--out", required=True, type=Path, help="A new directory for this run's logs and report")
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--chunk", type=int, help="Prefill chunk size (Qwen4: 4096, Qwen3.6 control: 512)")
    parser.add_argument("--max-new", type=int, default=256)
    parser.add_argument("--rounds", type=int, default=2)
    options = parser.parse_args()
    if options.context < 16 or min(options.max_new, options.rounds) < 1 or (options.chunk is not None and options.chunk < 1):
        parser.error("Context must be at least 16, and chunk, max-new and rounds must be positive")
    options.engine = options.engine.resolve(strict=True)
    options.model = options.model.resolve(strict=True)
    if options.engram is not None:
        options.engram = options.engram.resolve(strict=True)
    if options.pack is not None:
        options.pack = options.pack.resolve(strict=True)
    if options.expert_profile is not None:
        options.expert_profile = options.expert_profile.resolve(strict=True)
    out = options.out.resolve()
    metadata = GGUFFile(options.model).metadata
    arch = metadata["general.architecture"]
    if options.chunk is None:
        options.chunk = 4096 if arch == "qwen4exp" else 512
    command = engine_args(options, arch)
    out.mkdir(parents=True)
    extract(options.model, out)
    tokenizer_path = out / "tokenizer"
    tokenizer = model_tokenizer(tokenizer_path)
    stop_ids = tokenizer_stop_ids(tokenizer)
    if arch == "qwen4exp" and stop_ids:
        command += ["--eos-ids", ",".join(str(token) for token in sorted(stop_ids))]
    template = ChatTemplate(tokenizer_path / "chat_template.jinja")
    prompts = [(p.stem, p.read_text(encoding="utf-8")) for p in options.prompt]
    env = child_env({"lib_dirs": [str(p.resolve(strict=True)) for p in options.lib_dir]})
    qwen4_env = {}
    if arch == "qwen4exp":
        # Strata lets this environment variable override the CLI flag.
        qwen4_env = {"STRATA_KV_GROW": "1" if options.kv_placement.startswith("grow") else "0",
                     "STRATA_KV_STAGE_OWN": "1"}
        if options.kv_placement == "grow-keep-experts":
            # Strata consumes free VRAM after reaching the minimum expert-slot count.
            trunk = metadata["qwen4exp.block_count"] - metadata.get("qwen4exp.nextn_predict_layers", 0)
            qwen4_env["STRATA_KV_GROW_FLOOR"] = str(trunk * metadata["qwen4exp.expert_count"])
        else:
            env.pop("STRATA_KV_GROW_FLOOR", None)
        env.update(qwen4_env)
    started = time.perf_counter()
    engine = StrataEngine(str(options.engine), command, cwd=str(out), log=str(out / "native.log"), env=env)
    report = {
        "engine": str(options.engine),
        "model": str(options.model),
        "architecture": arch,
        "args": command,
        "experiment_environment": qwen4_env,
        "startup_s": time.perf_counter() - started,
        "context": engine.max_context,
        "engine_info": engine.info,
        "results": [],
    }
    try:
        for round_index in range(options.rounds):
            for name, content in prompts:
                messages = [{"role": "user", "content": f"資料 {name}\n\n{content}"}]
                text = template.render(messages, enable_thinking=False)
                ids = tokenizer.encode(text, parse_special=True)
                if len(ids) + options.max_new > engine.max_context:
                    raise ValueError(f"{name} has {len(ids)} tokens, exceeding the context with its output allowance")
                result = {"case": name, "round": round_index + 1,
                          **generate(engine, tokenizer, stop_ids, ids, options.max_new)}
                report["results"].append(result)
                (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                print(json.dumps({k: v for k, v in result.items() if k not in {"answer", "output_token_ids"}},
                                 ensure_ascii=False), flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
