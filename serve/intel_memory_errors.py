"""Fatal Intel startup diagnostics for a single retry after releasing the image encoder."""

import re


# Match native lines, including the protocol error as rendered by the server.
# Startup logs also contain command lines, budget telemetry and optional cache warnings.
_PREFIX = re.compile(
    r"^(?:Intel (?:Qwen engine failed|Gemma4|LFM2\.5|Qwen4): |tinystrata-vision: |"
    r"strata (?:generate|serve): |(?:the vision encoder did not start: )?ERR(?:OR)? |"
    r"起動エラー\s+|Native startup: )")
_FAILURES = (
    "Compressed model exceeds its selected RAM/non-local or device VRAM budget with headroom",
    "Compressed weight arena allocation refused",
    "Weight staging allocation refused",
    "Weight check allocation refused",
    "Memory pressure while interleaving vocabulary",
    "Memory pressure while loading compressed weights",
    "Intel activation/state allocation refused",
    "Intel DP4A scratch allocation failed",
    "Intel GEMM scratch allocation failed",
    "Gemma assistant scratch exceeds current memory admission",
    "LFM USM allocation failed",
    "Qwen4 cannot fit all GPU Experts.",
    "Qwen4 needs 64 MiB for its first inference window after the Windows reserve.",
    "Qwen4 ran out of GPU memory while loading",
    "Qwen4 GPU memory allocation failed:",
    "mtp: dense weights allocation failed (",
    "mtp: the experts do not fit in VRAM",
    "mtp: the K/V state does not fit",
    "mtp: buffers do not fit",
    "mtp: the draft logits do not fit",
    "mtp: the draft head does not fit",
    "mtp: the coupled draft sampler's buffers do not fit",
    "mtp: the coupled draft sampler's token map does not fit",
    "verify: mapped staging allocation failed",
    "verify: mapped plan allocation failed",
    "the GPU has too little free VRAM for the prompt path:",
    "cannot start: this card cannot hold even the smallest start:",
    "session state allocation failed",
    "cannot allocate the image position table",
    "the penalty-history allocation failed",
    "no VRAM is left for the expert cache:",
    "REFUSED: this model does not fit in the memory the integrated GPU shares with the system:",
)
# Qwen4 reports both recovered Expert-cache allocation attempts and the final
# failure. Only the latter ends without a "trying a smaller expert cache" suffix.
_QWEN4_ALLOCATION = re.compile(
    r"verify: the device arena \(\d+ MiB\) does not fit|"
    r"ExpertCache: mapping \d+\.\d+ GiB of VRAM failed: out of memory|"
    r"ExpertCache: \d+ slots x \d+ B = \d+\.\d+ GiB, but only \d+\.\d+ GiB of VRAM is free "
    r"\(\d+\.\d+ GiB of \d+\.\d+ GiB total\)\. Lower --expert-cache\.")
_CONTEXT = ("Explicit Intel context does not fit; request was not reduced.",
            "Intel auto context cannot fit 2048 tokens after weights and the OS memory reserve.")
_ALLOCATION_LIMIT = re.compile(r"\blargest_allocation=(\d+) maximum_allocation=(\d+)\b")
_SYCL_OOM = re.compile(
    r"(?:^|[\s(])(?:(?:UR|ZE)_RESULT_ERROR_OUT_OF_(?:DEVICE|HOST)_MEMORY|"
    r"CL_MEM_OBJECT_ALLOCATION_FAILURE)(?=$|[\s),:])")
_VISION_OOM = re.compile(
    r"ggml_backend_sycl_buffer_type_alloc_buffer: can't allocate \d+ Bytes of memory on (?:device|host)|"
    r"(?:ggml_gallocr_reserve_n_impl|alloc_tensor_range): failed to allocate SYCL\d* buffer of size \d+")
_WINDOWS_OOM = re.compile(r"\bexit code (?:-?\d+ \()?0xC0000(?:017|12D)\)?: "
                          r"(?:insufficient virtual memory|system commit limit reached)\b")


def intel_memory_shortage(message: str) -> bool:
    """Inspect only the failed start's protocol error and diagnostic tail."""
    for raw in message.splitlines():
        line = raw.strip()
        if line == "[Intel out of memory]" or _WINDOWS_OOM.search(line) or _VISION_OOM.match(line):
            return True
        reason = _PREFIX.sub("", line, count=1)
        if reason.startswith(_FAILURES) or _QWEN4_ALLOCATION.fullmatch(reason):
            return True
        if reason.startswith(_CONTEXT):
            # Dropping vision cannot change the device's maximum single allocation.
            limit = _ALLOCATION_LIMIT.search(reason)
            if not limit or int(limit[1]) <= int(limit[2]):
                return True
        if reason != line and reason in ("bad allocation", "std::bad_alloc"):
            return True
        if (reason.startswith(("level_zero backend failed", "SYCL error:", "UR_", "ZE_", "CL_"))
                and _SYCL_OOM.search(reason)):
            return True
    return False
