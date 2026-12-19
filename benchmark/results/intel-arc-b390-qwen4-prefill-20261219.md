# Intel Arc B390 Qwen4 prefill with oneMKL and fused XMX experts

## Standard v3 results

The [previous run](intel-arc-b390-qwen4-20261219.md) and revision `b4780df1b33c4c1ed1c90097b96d33b903705bdd` used the same Qwen4 UD-IQ3_XXS pack (`9bf1758`), Windows 11 B390 laptop, 32 GiB shared RAM and B390 benchmark plan. Each column covers four fresh starts and 36 requests. The managed profile kept GPU Vision loaded, all 10,240 experts resident, INT8 KV, direct SSD PLE, 1,024-token chunks and a 1 GiB Windows reserve. Text used MTP1 through the 32,768-position limit. Images used causal generation.

Rates pool uncached input or accepted output tokens over the corresponding native times. Completion and first output are median client times. Profiling was disabled.

| Workload | Previous XMX | oneMKL + specialized XMX | Change |
| --- | ---: | ---: | ---: |
| Short text generation, tok/s | 28.67 | 28.40 | -0.9% |
| Short text completion, s | 5.13 | 5.26 | +2.6% |
| 4K input, tok/s | 410.06 | 587.54 | +43.3% |
| 4K generation, tok/s | 30.96 | 27.41 | -11.5% |
| 4K completion, s | 11.03 | 8.18 | -25.9% |
| 16K input, tok/s | 412.25 | 599.76 | +45.5% |
| 16K generation, tok/s | 27.37 | 28.72 | +4.9% |
| 16K completion, s | 40.66 | 28.49 | -29.9% |
| Image first output, s | 4.90 | 4.24 | -13.5% |
| Image completion, s | 14.70 | 13.80 | -6.1% |

The four 16K input rates were 603.42, 598.94, 600.44, 596.30 tok/s. READY capacity was 262,144 tokens. All four runs unloaded cleanly and left the configuration unchanged.

GPU clocks averaged 2,172 MHz during the old 16K input windows and 2,199 MHz with this build. Each window starts at the native request timestamp and spans prompt processing only. GPU limit flags occurred in both sets. This comparison cannot attribute the speedup to frequency alone.

All 32 text cases on each revision reached the protocol limit during reasoning. Thus, the text slots measured token and time budgets without completing answers. The 4K case accepted 52 of 76 drafts, down from 60 of 64. This coincided with slower generation in the 32-token sample, though median completion was 2.85 s faster. For the short prompts the comparable totals were 1,192 of 1,856 versus 1,264 of 1,784. All four image responses identified the shapes, colors, labels and layout correctly.

## Completed answers

The standard long-input cases stop at 32 generated tokens. To evaluate the final answers, we repeated the two archive summaries with up to 2,048 output tokens, temperature 1 and seed 1234. The specialized oneMKL candidate kept XMX index scoring and 1,024-token chunks. Measurements below come from one fresh input per build and prompt, with GPU Vision loaded. The other two prompts used greedy decoding with the same settings on each build.

| Task | Original → candidate tokens | Generation tok/s | Time to final answer, s |
| --- | ---: | ---: | ---: |
| 4K archive summary | 352 → 201 | 27.50 → 25.28 | 22.72 → 15.20 |
| 16K archive summary | 210 → 161 | 29.46 → 26.75 | 46.49 → 34.47 |
| Python deduplication | 427 → 439 | 30.81 → 30.90 | 14.61 → 14.88 |
| Japanese handoff | 295 → 317 | 29.09 → 28.71 | 10.92 → 11.71 |

Both summaries preserved the archive rules in three bullets and reached a natural stop. The 4K answer also noted the repetitive input. The code kept first-occurrence order, included three assertions and explained average linear time and space. The Japanese answer kept the approved ID, owner, date, budget and three checks. The two short answers took slightly longer as their wording changed. The 4K extraction dropped the superseded ID and kept the four approved values.

### Additional text-only quality probes

We also repeated the three distinct v3 generation prompts with GPU Vision unloaded, seed 1234, the original sampling settings and a 3,072-token limit. Each entry below is a single sample. The two explanations reached a natural stop and covered all four refrigeration components. The new workshop summary added an unsupported claim that the cycle was self-sustaining.

| Prompt | Original → candidate tokens | Generation tok/s | Elapsed, s |
| --- | ---: | ---: | ---: |
| LRU cache | 2,676 → 3,072 | 31.70 → 30.92 | 85.02 → 99.89 |
| Refrigerator | 1,123 → 998 | 29.96 → 30.26 | 38.10 → 33.56 |
| Workshop log | 2,137 → 301 | 31.46 → 30.29 | 72.30 → 13.56 |

Both LRU implementations failed all three of their own tests. The previous answer evicted the most recent entry. The candidate omitted initialization of the list links and reached the output limit in an additional paragraph after the code and tests.

At temperature zero with thinking off, the same LRU task produced working implementations on both revisions. Each passed its three generated tests and a separate eviction check. The original generated 1,699 tokens at 32.08 tok/s in 53.59 s. The candidate generated 1,532 at 32.48 tok/s in 47.72 s. These isolated samples do not establish a general change in coding quality.

## Chunk size and the upstream comparison

The [Strata community report](https://github.com/Niko1221/Strata/issues/8448) measured 1,201.6 input tok/s at 16K on a Linux Sigma 2 using UD-Q4_K_XL. A local diagnostic used word lists from the same 20-word vocabulary with seed 7, calibrated to 16,058 input tokens, with 24 output tokens. The original C1024 path read 412.33 tok/s, and the specialized oneMKL candidate reached 544.48 tok/s.

With 4,096-token chunks, oneMKL and GPU Vision, a trial reached 817.66 tok/s on a similar word list at 1,976 MHz and 681.78 tok/s on the 16K extraction at 2,056 MHz. It allocated 1,872 MiB of prompt buffers versus 1,072 MiB, and READY capacity fell from 262,144 to 200,704 tokens. An independent C4096 per-expert trial with Vision unloaded reached 759.43 and 657.06 tok/s respectively. The managed default remains 1,024. These trials differ in workload, memory budget, quantization and platform from the upstream median. They cannot isolate the effect of Windows.

## Isolating the matrix kernels

Each diagnostic row below started a private copy of the managed API and read the same 16,384-token archive with a four-field extraction at temperature zero. All runs used 1,024-token chunks, 10,240 resident experts, MTP1, GPU Vision and INT8 KV. Each row generated the same 71 tokens with the four approved values. Instrumentation was disabled. These are single runs, separate from v3.

| Dense GEMM | PF_XMX | Expert kernel | GPU MHz | Input tok/s | Generation tok/s | Completion, s |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Original XMX | 2 | Fused | 2,192 | 420.56 | 31.05 | 41.30 |
| Original XMX | 1 | Grouped | 2,198 | 365.59 | 30.93 | 47.17 |
| Original XMX | 0 | Per expert | 2,211 | 323.59 | 31.28 | 52.98 |
| oneMKL | 0 | Per expert | 2,179 | 354.49 | 31.16 | 48.54 |
| oneMKL | 2 | Fused | 2,190 | 542.11 | 31.27 | 32.54 |
| Shape-specific ESIMD trial | 2 | Specialized fused | 2,177 | 523.64 | 28.86 | 33.81 |
| oneMKL | 2 | Specialized fused | 2,180 | 584.38 | 31.42 | 30.35 |

At 1,024 tokens, switching to oneMKL with the original fused experts raised throughput by 28.9%. Specializing the weight unpacker for six gate/up and down projections added 7.8% relative to that run. A separate operator check compared all 13,953,024 FP32 words including guards across 42 shapes and tails with no differences. The oneMKL path can change rounding. The prompt index scorer still uses XMX.

### Profiling the original path

The phase timer and kernel profiler add overhead. Phase times include synchronization, and the sum can exceed wall time. The three runs below used both profilers. The timer reported no separate positive wait-copy interval.

| PF_XMX | Dequant, s | Gate/up, s | Down, s | QSA attention, s | Host grouping, s | Wall, s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1.81 | 10.50 | 6.09 | 3.31 | 2.23 | 44.80 |
| 1 | 21.49 | 8.57 | 4.12 | 3.20 | 2.02 | 53.90 |
| 0 | 31.48 | 47.01 | 23.74 | 3.23 | 35.21 | 151.03 |

A separate kernel trace at PF_XMX=2 with Vision unloaded and the phase timer off measured a 42.95 s prompt queue span after subtracting warm-up. Fused experts accounted for 15.22 s (35.4%) and the original dense ESIMD kernel for 12.10 s (28.2%). These shares use individual launches to avoid counting enclosing GEMM regions twice.

## Build identity

| Artifact | SHA-256 |
| --- | --- |
| Qwen4 executable | `44d1e775ac2ac76ccb52078b73460137458823e6a479af659202033649edde72` |
| Vision executable | `038f9315ed93ef03ae8ef757efeb10964ed3ae3e05b82c3b9cb11d2bb7d5f890` |
| Local v3 JSON | `8005b7b615365594353d677f4feeb8504891490c34489202a637379abdc60e1c` |
