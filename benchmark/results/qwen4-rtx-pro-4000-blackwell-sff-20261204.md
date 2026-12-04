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

## INT8 and FP8 KV on Blackwell (2026-12-05)

On the same physical 24 GB Blackwell card, four paired comparisons ran the canonical v3 requests from eight fresh API starts. Pair order alternated INT8/FP8 and FP8/INT8. The same candidate executable, model, seed 1234, MTP1, 256K context, automatic chunking and GPU Vision were used in each arm. The explicit KV choice makes this a diagnostic comparison. The candidate uses CUDA E4M3 conversions and tiled FP16 Tensor Core computation for eligible sparse prefill. It is based on `fe818d6` and the earlier FP8 experiment. [FP8 experiment](https://github.com/kbc20f11/TinyStrata/commit/97d8550)

| Metric | INT8 | FP8 | FP8 change |
|---|---:|---:|---:|
| Generation (tok/s) | 136.60 | 129.84 | -4.9% |
| 4K input (tok/s) | 2,757.92 | 2,734.13 | -0.9% |
| 16K input (tok/s) | 3,173.44 | 3,112.39 | -1.9% |
| Image first output (s) | 1.047 | 1.031 | -1.5% |
| Image complete (s) | 3.019 | 3.091 | +2.4% |
| MTP draft acceptance | 1,272/1,776 (71.6%) | 1,184/1,864 (63.5%) | -8.1 pp |

Text rates pool tokens and time from all four starts per format. Image times are medians. FP8 was slower in all four generation pairs (4.2% to 5.7%). Both formats kept all 10,240 Experts and used the same KV allocation. KV grew from 16,384 to 24,576 rows after 16K input in all starts.

In the first pair, both formats recovered all required facts from the short record, 16K dossier and image. Both rejected a malformed image, succeeded on the retry and reused the conversation prefix. The 16K INT8 answer added a note after the correct JSON and reached the output limit. FP8 returned the required fields and reached a normal stop. These quality observations cover the representative first pair. [Earlier RX 9060 XT FP8 comparison](https://github.com/kbc20f11/TinyStrata/blob/4c2bdbde1ed66a430ee68435bcdf641e94bd1f4e/benchmark/results/qwen4-fp8-kv-rx9060-xt-20261204.md)

Qwen4 keeps INT8 as the application default. This CUDA comparison covers SM120 on the RTX PRO 4000 Blackwell SFF. The candidate revision was `4f5ab4583d4f` with executable SHA-256 `faacc2306f0a3ddea3811b726c3b48d41d184af8210a816fb54c263fc7f153d0`.

## Three Qwen4 CUDA decode candidates (2026-12-05)

The RTX PRO 4000 Blackwell SFF ran all four arms from one SM120 candidate executable on the physical 24 GB card, using driver 621.47 and the same Windows and CUDA environment as above. It used current Qwen4 UD-IQ3_XXS, INT8 KV, MTP1, GPU Vision and the 256K context. The control and each single-change arm ran the canonical v3 workloads from four fresh API starts. The launch order rotated each round. Text rates pool actual tokens and time, and image completion is the median.

| Arm | Generation tok/s | Change | 4K input tok/s | 16K input tok/s | Image complete (s) |
|---|---:|---:|---:|---:|---:|
| Control | 136.42 | — | 2,727.89 | 3,169.10 | 3.060 |
| Stage Q8 HC up-projection | 136.68 | +0.19% | 2,716.77 | 3,154.18 | 3.069 |
| Fuse QSA gate and Q8_1 quantization | 135.78 | -0.47% | 2,707.25 | 3,136.44 | 3.050 |
| Fuse router and resident Expert plan | 135.02 | -1.03% | 2,716.45 | 3,147.15 | 3.052 |

The native log confirmed all three dispatches. Every arm retained 10,240 GPU Experts and matched the control's KV allocation. Across all 36 timed requests per candidate, content, reasoning, stop reasons and generated token counts matched the paired control. The first round also checked factual extraction from the 16K dossier, image facts, rejection and recovery from a malformed image, and conversation prefix reuse.

Across the four rounds, the paired generation differences ranged from -0.99% to +0.91% for Q8 HC staging, -2.89% to +0.41% for QSA gate fusion, and -2.73% to +0.07% for resident-plan fusion. The measurements did not show a consistent speedup, so TinyStrata kept the existing CUDA path. The Q8 projection and resident-plan arms exercised one- and two-row windows. This comparison covers the single-client Blackwell MTP1 workload. [Strata Q8 projection](https://github.com/Niko1221/Strata/pull/7834) · [PolyStrata QSA gate](https://github.com/simplexai-labs/PolyStrata/commit/316008cc) · [Strata resident plan](https://github.com/Niko1221/Strata/commit/a389331b9) · [Basalt resident plan](https://github.com/jesdga95/basalt/commit/a10bb0e0)

Source baseline `6c90ae971839`, candidate executable SHA-256 `2559fc479c3661e9c1f1b047c697d336aa5e4560859ba20598e9c1ce4bc0cf59`. The cases and image hashes match the v3 remeasurement above.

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
