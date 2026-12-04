# Qwen4 35B-A3B on RTX PRO 4000 Blackwell SFF

Windows 11, 24 GiB physical VRAM, CUDA 13.2.86. The measurements use the pinned [Strata q4_lite engine](https://github.com/Niko1221/Strata/tree/781d7d55abe30e99eb9394a8601f68536cf99f6c) and [Unsloth UD-IQ3_XXS bundle](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/a1d33fca9a3f7cab8a959f600ff3afb9a02d3aa3). The two required shards total 28.74 GB, with an extra 0.90 GB for the optional F16 projector. The derived local pack is separate from the downloaded files.

## Managed MTP1 v3 remeasurement (2026-12-05)

Four fresh API starts on an RTX PRO 4000 Blackwell SFF Edition (24,467 MiB VRAM, 70 W), with driver 621.47, CUDA 13.2.86, Windows 11 Pro build 26300, Ryzen 9 7945HX3D and 64 GiB of installed RAM. The SM120 engine was built from TinyStrata's current source for this measurement. The standard `tinystrata-bench-v3-qwen4` runner used the pinned model bundle above, application defaults, and an active GPU Vision encoder throughout each start. [Engine source](https://github.com/kbc20f11/TinyStrata/commit/542f19667faae452100dc2212ef19137ab8f1e55)

| Completed starts | KV | Short generation | Context | Prefill chunk | Generation tok/s | 4K input tok/s | 16K input tok/s | Image first output / complete | Expert cache at startup and after 16K |
|---|---|---|---:|---|---:|---:|---:|---:|---:|
| 4/4 | INT8 | MTP1 | 256K | Auto | 134.46 | 2,717.31 | 3,115.02 | 1.06 s / 3.06 s | 13.20 GiB |

The pooled generation result covers 3,072 tokens from 24 short requests. MTP accepted 1,272 of 1,776 proposals (71.6%). The 4K and 16K requests read exactly 4,096 and 16,384 new tokens per start. Long-input and image requests used causal decoding, and all four image responses reached `end_turn`. After 16K, committed KV grew from 16,384 to 24,576 rows and all 10,240 Experts remained resident in each start. The image columns are client wall-time medians.

The earlier GPU Vision profile below used MTP0. Generation is 47.5% higher than that measurement, while 4K and 16K input are 1.4% and 1.6% higher, respectively. The remeasurement covers the physical 24 GB card at its full capacity.

| Input or binary | SHA-256 |
|---|---|
| `cases.json` | `aa49a07349a72542a089222c755d4aa8203ab44b35e22fb3166838ef086eabde` |
| `image.png` | `b6983fe5adacff8a4fc2f8b7b0cd3b235d8961550e9f9bca7a669396b3d33138` |
| `tinystrata-qwen4.exe` | `af91ce55925af0d80798bc29082afcf59d644766d9be3263c056610a9767b31d` |
| `tinystrata-vision.exe` | `054a8f9e56239d80f6e306b260ed8e848a5dd09a814b841aa6526f2e89c80113` |

## V3 measurements

The two earlier MTP0 profiles ran the standard workload from four fresh API starts each. Both resolved to INT8 with a 262,144-token capacity and zero draft tokens. The GPU vision profile kept its encoder resident during the text cases.

| Profile | Generation tok/s | 4K input tok/s | 16K input tok/s | Image first output / complete | Resident experts after 16K |
|---|---:|---:|---:|---:|---:|
| Fresh text profile | 92.81 | 2,732.53 | 3,137.16 | — | 10,240 / 10,240 |
| GPU vision enabled | 91.14 | 2,680.10 | 3,065.67 | 1.06 s / 3.12 s | 10,240 / 10,240 |

The 256K tier started with 16,384 KV rows mapped in VRAM (0.20 GiB against 2.58 GiB logical capacity). At 24 GiB, KV grew to 24,576 rows from free VRAM during the 16K case and kept all Experts. The tighter diagnostic configurations reclaimed Expert slots when necessary.

| Simulated VRAM tier | Context configured for the tier | Experts resident after 16K | 16K input tok/s | Generation after 16K tok/s |
|---|---:|---:|---:|---:|
| 16 GiB | 262,144 | 7,679 | 3,085.5 | 84.3 |
| 12 GiB | 131,072 | 4,723 | 3,002.9 | 79.6 |
| 8 GiB | 65,536 | 1,693 | 2,795.4 | 74.2 |

The diagnostic used a VRAM reservation on the same 24 GiB GPU, checked against device-level free memory. It ran one representative 16K extraction per tier at temperature zero, with thinking off and the context limit set to match the capacity class. All three extracted the required facts and stopped normally.

## Runtime coverage

- Confirmed Qwen4 launch and switching with Qwen3.6, real Japanese chat and GPU image upload in Playwright, and the live KV and Expert display. The managed installation verified both existing shard files and prepared the pack from a Japanese path. Range retry and deletion were exercised separately.
- A real API run extracted the required maintenance records from a 16K prompt. A tool call passed the required ticket ID and used the tool result in the next answer. The image workflow read the known site, temperature, limit, assignee, time and action in a handover form, reused the image context, read a replacement image and recovered after an invalid attachment. CPU image encoding was also exercised. One separate short sampled extraction added a detail absent from the source.
- Basalt's [model-specific Qwen dialect](https://github.com/jesdga95/basalt/blob/695c8ab7f19f224a26a80b7171aefd3f7ed9e261/serve/models/__init__.py#L91) informed the adapter. The installed template defines `off`, `low`, `high`, and `xhigh`; generic `medium` resolves to its default `high`. The current bundled MTP tensors do not match the engine's supported draft format.
- The decoder contains native SM 8.9 and SM 12.0 code. Measurements used a CUDA 13.2.86 SM 12.0a vision encoder with the Qwen4 vocabulary change. Real Ada inference, Radeon HIP, RTX 3060, and the published Setup EXE's full clean-install and upgrade paths remain to be tested. The work stays on the feature branch pending HIP and RTX 3060 validation.
