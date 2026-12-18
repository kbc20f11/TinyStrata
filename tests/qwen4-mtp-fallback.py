"""Real GPU regression for Qwen4 dropping MTP at startup.

Run with an isolated, prepared CUDA/HIP config and limited free VRAM:
    python tests/qwen4-mtp-fallback.py PATH/TO/config-qwen4.json

Requires managed MTP1 and GPU vision. No memory is reserved by this test.
Checks both the pre-load image pause and the native drafter fallback.
"""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark"))
import run as bench
from serve import qwen4_runtime as qwen4


def check_start(service, log, context, offset, stdout_offset=0):
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if service.process.poll() is not None:
            raise RuntimeError("The API exited before the low-VRAM check")
        try:
            health = service.json("/health", timeout=1)
            if health.get("loaded"):
                break
        except (OSError, RuntimeError):
            pass
        time.sleep(.2)
    else:
        raise TimeoutError("The low-VRAM start did not complete")
    engine = service.json("/metrics")["engine"]
    startup = log.read_bytes()[offset:]
    output = (service.folder / "api.stdout.log").read_bytes()[stdout_offset:]
    skipped = b"vision preflight:" in output
    expected_starts = 1 if skipped else 2
    if skipped and b"tinystrata-vision: model files loaded" in startup:
        raise RuntimeError("The image encoder was loaded despite the preflight pause")
    if (engine["max_context"] != context or engine["mtp"] not in (0, 1) or
            engine["images"] or engine["kv"] != "int8" or health.get("vision_paused_reason") != "low_vram"):
        raise RuntimeError(f"Expected {context} tokens and a low-VRAM image pause")
    if startup.count(b"this start runs without the draft layer") != expected_starts - engine["mtp"]:
        raise RuntimeError("Keep MTP unless the native memory check disabled it")
    print(f"{context}: images paused, effective MTP {engine['mtp']}, preflight={skipped}")
    # A single token reaches the draft-cache update even without a speculative step.
    # Repeat on the same engine to also exercise conversation reuse.
    for _ in range(5):
        result = service.json("/v1/chat/completions", {
            "model": qwen4.MODEL, "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 1, "stream": False,
        })
        if result["usage"]["completion_tokens"] != 1 or result["choices"][0]["finish_reason"] != "length":
            raise RuntimeError("Expected one token and a length stop")
    if log.read_bytes()[offset:].count(b"engine started:") != expected_starts:
        raise RuntimeError(f"Expected {expected_starts} starts and no restart on the five requests")


def check(service, log):
    check_start(service, log, 65536, 0)
    offset = log.stat().st_size
    stdout_offset = (service.folder / "api.stdout.log").stat().st_size
    service.json("/v1/model/context", {"model": qwen4.MODEL, "max_context": 131072})
    deadline = time.monotonic() + 120
    while service.json("/v1/model/context")["operation"]["switching"]:
        if time.monotonic() >= deadline:
            raise TimeoutError("Context reload did not complete")
        time.sleep(.2)
    check_start(service, log, 131072, offset, stdout_offset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    cfg = json.loads(parser.parse_args().config.read_bytes())
    if (cfg.get("backend") not in ("cuda", "hip") or cfg.get("arch") != qwen4.ARCH
            or not qwen4.managed_mtp(cfg)
            or qwen4.mtp_depth(cfg) != 1 or cfg.get("vision_mode") != "gpu"):
        parser.error("Use a prepared Qwen4 CUDA/HIP profile with MTP1 and GPU vision")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        log = folder / "engine.log"
        if "--max-context" in cfg["args"]:
            cfg["args"][cfg["args"].index("--max-context") + 1] = "65536"
        else:
            cfg["args"].extend(["--max-context", "65536"])
        cfg.update(host="127.0.0.1", port=bench.free_port(), log=str(log))
        bench.save(folder / "config.json", cfg)
        service = bench.Service(cfg, folder, 120)
        try:
            check(service, log)
        finally:
            service.close()
        if not service.cleanup["graceful_unloaded"] or service.cleanup["forced_fallback"]:
            raise RuntimeError("Engine did not unload gracefully")
    print("Qwen4 automatic MTP fallback: 64K -> 128K, 5 one-token requests passed per start")


if __name__ == "__main__":
    main()
