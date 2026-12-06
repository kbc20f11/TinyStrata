"""Pure identities/contracts for Intel model engines.

Listing an identity does not install a runtime or establish hardware/quality
support. New families require their own explicit executable and native contract.
"""
from serve.qwen4_runtime import ARCH as QWEN4_ARCH, CONTEXT_LIMIT as QWEN4_CONTEXT_LIMIT, MODEL as QWEN4_MODEL

QWEN_MODEL = "qwen3.6-35b-a3b"
TIEL_MODEL = "tiel-coder-35b-a3b"
GEMMA_MODEL = "gemma-4-26b-a4b-it"
LFM_MODEL = "lfm2.5-24b-a2b"
CLOVER_MODEL = "clover-35b-a3b-preview"
QWEN4_PROFILE = "b390-qwen4"
MODEL_PROFILES = {QWEN_MODEL: "b390-qwen36", TIEL_MODEL: "b390-tiel-coder",
                  GEMMA_MODEL: "b390-gemma4", LFM_MODEL: "b390-lfm25", CLOVER_MODEL: "b390-clover", QWEN4_MODEL: QWEN4_PROFILE}
MODEL_ARCHES = {QWEN_MODEL: "qwen35moe", TIEL_MODEL: "qwen35moe", GEMMA_MODEL: "gemma4",
                LFM_MODEL: "lfm2moe", CLOVER_MODEL: "clover_moe", QWEN4_MODEL: QWEN4_ARCH}
MODEL_CONFIGS = {QWEN_MODEL: "config-sycl.json", TIEL_MODEL: "config-tiel-coder-sycl.json",
                 GEMMA_MODEL: "config-gemma4-sycl.json", LFM_MODEL: "config-lfm2-sycl.json",
                 CLOVER_MODEL: "config-clover-sycl.json", QWEN4_MODEL: "config-qwen4-sycl.json"}
MODEL_LOGS = {QWEN_MODEL: "engine-intel.log", TIEL_MODEL: "engine-intel-tiel.log",
              GEMMA_MODEL: "engine-intel-gemma4.log", LFM_MODEL: "engine-intel-lfm2.log",
              CLOVER_MODEL: "engine-intel-clover.log", QWEN4_MODEL: "engine-intel-qwen4.log"}
MODEL_CONTEXT_LIMITS = {QWEN_MODEL: 262144, TIEL_MODEL: 262144, GEMMA_MODEL: 262144,
                        LFM_MODEL: 131072, CLOVER_MODEL: 131072, QWEN4_MODEL: QWEN4_CONTEXT_LIMIT}
TARGET_ONLY_MODELS = frozenset((GEMMA_MODEL, LFM_MODEL, CLOVER_MODEL))
QWEN_ENGINE_MODELS = frozenset((QWEN_MODEL, TIEL_MODEL))
VISION_MODELS = frozenset((QWEN_MODEL, TIEL_MODEL, GEMMA_MODEL, CLOVER_MODEL, QWEN4_MODEL))
VISION_PROTOCOL = "geni_sve1"
VISION_CONTRACT_VERSION = 1
MODEL_CONTRACTS = {
    GEMMA_MODEL: {"version": 1, "architecture": "gemma4", "kv_types": ["int8"], "mtp": False,
                  "experimental_mtp_max_depth": 0, "images": False, "thinking": "on_off", "mode": "target_only", "context_max": 262144},
    LFM_MODEL: {"version": 1, "architecture": "lfm2moe", "kv_types": ["int8"], "mtp": False,
                "experimental_mtp_max_depth": 0, "images": False, "thinking": "mandatory", "mode": "target_only", "context_max": 131072},
    CLOVER_MODEL: {"version": 1, "architecture": "clover_moe", "kv_types": ["int8"], "mtp": False,
                   "experimental_mtp_max_depth": 0, "images": False, "thinking": "on_off", "mode": "causal_d0", "context_max": 131072},
}
VISION_MODEL_CONTRACTS = {
    model: {**MODEL_CONTRACTS[model], "version": 2, "images": True}
    for model in (GEMMA_MODEL, CLOVER_MODEL)
}
GEMMA_MTP_CONTRACT = {**VISION_MODEL_CONTRACTS[GEMMA_MODEL], "version": 3,
    "mtp": True, "experimental_mtp_max_depth": 3, "assistant": True,
    "mode": "target_with_assistant"}
QWEN4_CONTRACT = {"version": 1, "architecture": QWEN4_ARCH, "kv_types": ["int8"],
                  "mtp": True, "experimental_mtp_max_depth": 1, "images": True,
                  "thinking": "off_low_high_xhigh", "mode": "qsa_ple_direct", "context_max": QWEN4_CONTEXT_LIMIT}


def runtime_features(model: str, *, images: bool = False, gemma_mtp: bool = False) -> dict:
    """Frontend contract of this route, independent of CUDA family features.

    These are available feature choices, not claims about hardware validation,
    current MTP depth, or measured performance. Native compatibility is checked
    separately before a model is activated.
    """
    if model not in MODEL_PROFILES:
        raise ValueError("Unknown Intel model identity")
    assistant = model == GEMMA_MODEL and gemma_mtp
    return {"images": bool(images and model in VISION_MODELS), "assistant": assistant, "lookup": False,
            "mtp": model in QWEN_ENGINE_MODELS or model == QWEN4_MODEL or assistant,
            "target_only": model in TARGET_ONLY_MODELS and not assistant,
            "clover_draft": False, "clover_modes": ["causal"] if model == CLOVER_MODEL else [],
            "kv_types": ["int8"] if model in TARGET_ONLY_MODELS or model == QWEN4_MODEL else ["int8", "fp32"]}
