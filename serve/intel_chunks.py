"""Intel prompt chunk policy. Capacity decisions use native, post-Vision budgets."""

from serve import config
from serve.intel_models import (CLOVER_MODEL, GEMMA_MODEL, LFM_MODEL, QWEN_MODEL,
                                TIEL_MODEL, QWEN4_MODEL, MODEL_PROFILES)

SIZES = (1024, 2048, 4096)
AUTO_TARGET = 65536
AUTO_ENV = "TINYSTRATA_INTEL_CHUNK_AUTO"
ORDER_ENV = "TINYSTRATA_INTEL_CHUNK_ORDER"

# Measured preference including completed-answer quality. The native engine
# checks the live memory budget on every load without changing the saved choice.
B390_ORDER = {
    QWEN_MODEL:  (4096, 2048, 1024),
    TIEL_MODEL:  (4096, 2048, 1024),
    CLOVER_MODEL: (2048, 4096, 1024),
    # Similar pooled throughput at 2048 and 4096, with twice the KV at 2048.
    GEMMA_MODEL: (2048, 4096, 1024),
    # LFM always reasons. Larger batches improved input speed but produced
    # longer completions across the paired English and Japanese workloads.
    LFM_MODEL:   (2048, 4096, 1024),
    # At 2048 the 4K extraction also returned the explicitly excluded record.
    QWEN4_MODEL: (4096, 1024, 2048),
}


def supported(proof):
    report = getattr(proof, "report", None) or {}
    return type(report.get("chunk_policy_version")) is int and report["chunk_policy_version"] == 1


def managed(cfg):
    return cfg.get("backend") == "sycl" and cfg.get("intel_profile") in MODEL_PROFILES.values()


def requested(cfg):
    value = config.value_of(cfg, "chunk")
    return value if type(value) is int and value in SIZES else "auto"


def migrate(cfg):
    """Read retired managed Intel presets without touching discrete/generic profiles."""
    if managed(cfg):
        value = config.value_of(cfg, "chunk")
        if type(value) is int and 0 < value < SIZES[0]:
            return config.apply(cfg, {"chunk": "auto"})[0]
    return cfg


def validate(value):
    if value != "auto" and (type(value) is not int or value not in SIZES):
        raise ValueError('Intel chunk must be "auto", 1024, 2048 or 4096')
    return value


def settings(cfg, model, info, *, forced=False):
    """Expose the requested size separately from an observed, possibly forced value."""
    if cfg.get("intel_profile") != MODEL_PROFILES.get(model):
        return None
    estimates = {}
    for rows in SIZES:
        limit = info.get(f"chunk_context_{rows}")
        if type(limit) is int and limit > 0:
            estimates[str(rows)] = limit
    if all(type(info.get(f"chunk_context_{size}")) is int for size in SIZES):
        target = config.value_of(cfg, "max_context")
        if not isinstance(target, int) or target <= 0:
            target = AUTO_TARGET
        choice = next((size for size in B390_ORDER[model] if estimates.get(str(size), 0) >= target), 1024)
        if limit := estimates.get(str(1024 if forced else choice)):
            estimates["auto"] = limit
    return {"supported": True, "requested": requested(cfg), "actual": info.get("chunk"),
            "forced": forced, "estimated_contexts": estimates}
