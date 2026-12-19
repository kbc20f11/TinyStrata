# Intel Arc B390 Qwen4 grouped XMX prefill

The 128×128 Big XMX tile now selects the decoder once per expert group for the six gate/up and down projections in this Qwen4 pack. The 64×128 Small tile already had this specialization. The build used IntelLLVM 2026.2.0, oneMKL 2026.2.0, PTL-H AOT and Level Zero on Windows.

## Standard v3

Four independent starts per build on the same Windows 11 laptop, Intel Core Ultra X7 358H, 32 GB shared RAM, B390 driver 32.0.101.9261. [Earlier run](intel-arc-b390-chunks-20261219.md) at `7e2c65350991` and new run at `232965abea5e`. Both used automatic 4,096-token chunks, automatic context, GPU Vision, INT8 KV, MTP1 with the standard 32K draft limit, 10,240 resident experts and the 1 GiB Qwen4 Windows reserve. Both ran on AC with the B390 benchmark power plan. No profiling or experimental overrides were active.

Throughput pools actual uncached input or accepted output tokens over the corresponding native times. Client times are medians. Each start includes six short text slots, 4K and 16K input and one image.

| Metric | Previous | Specialized Big | Change |
| --- | ---: | ---: | ---: |
| Short output tok/s | 28.93 | 29.12 | +0.7% |
| Short elapsed s | 5.31 | 5.23 | -1.5% |
| 4K input tok/s | 637.81 | 731.33 | +14.7% |
| 4K output tok/s | 29.00 | 28.50 | -1.7% |
| 4K elapsed s | 7.54 | 6.76 | -10.4% |
| 16K input tok/s | 667.59 | 783.38 | +17.3% |
| 16K output tok/s | 28.61 | 28.62 | +0.0% |
| 16K elapsed s | 25.73 | 22.06 | -14.3% |
| Image first output s | 4.24 | 4.26 | +0.3% |
| Image elapsed s | 13.72 | 13.73 | +0.1% |

- Previous reached 677.73, 658.87, 672.12, 661.97 tok/s at 16K. KV capacity was 192,512 tokens. The 16K requests accepted 56 of 72 drafts. 32 of 32 text requests reached the output limit.
- Specialized Big reached 782.32, 768.49, 796.76, 786.49 tok/s at 16K. KV capacity ranged from 167,936 to 176,128 tokens. The 16K requests accepted 56 of 72 drafts. 32 of 32 text requests reached the output limit.

The new run had less free memory at startup. The reported host allocation budget at READY was 1.97–2.05 GB, compared with 2.24 GB previously. Automatic KV sizing and both reserve policies were unchanged. The fixed 32K measurements below control for context capacity.

The image answers matched the previous correct response across all four starts. Separate checks below allowed the text answers to finish. All runs unloaded normally and left the profiles unchanged.

Comparing the same request at the same start index, 36 of 36 matched the previous content, reasoning text and stop reason exactly.

Native SHA-256 `c63abb8f78479b4156f4b483e0f8ae78c34d23b9eeee9534984599e44f9ba544`. Local v3 result SHA-256 `3c3c597b8edda6c3680a11e7bf540ff11d69f9f4cd6a608d89e5b7a03f7b05c8`.

## Completed answers

A separate comparison fixed context at 32K with elastic KV, Vision, 4,096-token chunks and seed 1234. All four API profiles used the same inputs in the same order. Summaries used the normal thinking sampler with temperature 1 and up to 2,048 tokens. The other requests used greedy decoding without thinking. Each cell reports output tokens including reasoning and seconds to the end of the answer.

| Task | Previous | 96-row cutoff | 65-row cutoff | Specialized Big | Previous / Big output tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4K extraction | 71 / 9.09 | 71 / 8.47 | 86 / 9.29 | 71 / 8.18 | 31.29 / 31.83 |
| 16K extraction | 71 / 26.11 | 71 / 24.64 | 71 / 25.34 | 71 / 22.93 | 31.45 / 32.10 |
| 4K summary | 193 / 13.19 | 202 / 12.96 | 237 / 14.70 | 193 / 12.10 | 28.90 / 29.16 |
| 16K summary | 285 / 34.05 | 208 / 30.30 | 413 / 38.52 | 285 / 30.29 | 29.73 / 30.02 |
| 8,713-token ticket aggregation | 53 / 15.39 | 54 / 14.42 | 53 / 14.89 | 53 / 13.59 | 30.38 / 30.31 |
| 4,308-token Japanese extraction | 63 / 8.69 | 63 / 8.12 | 63 / 8.41 | 63 / 7.60 | 34.10 / 33.72 |

The 65-row cutoff included the superseded P-114 in the 4K response and made the 16K summary longer and slower. The 96-row cutoff retained the requested fields but changed the summaries. The color probe returned blue for all four profiles.

The specialized Big build matched the previous answer text and generated token counts on all six tasks and completed every answer sooner. Both ticket responses gave the correct count (39), IDs and suppliers, but used two sentences when asked for one. The summaries retained the local archive, metadata, history and validation rules. The Japanese JSON kept the approved ID, owner, deadline and budget and excluded the obsolete ID. These are fixed-input regression checks on one device.

The selected change dispatches the same six quantized projections for both tile sizes. The automatic grouping thresholds remain 96 and 200. The unknown shape and format fallbacks remain available. No change was made to KV growth, QSA, GDN, Vision, the initial 256-token pass, sampling or the MTP policy.

## Individual API trials

The [Linux B390 report](https://github.com/Niko1221/Strata/issues/8448) gives 1,201.6 tok/s at 16K on UD-Q4_K_XL. This system uses UD-IQ3_XXS. These trials used the upstream Strata v0.2.26 Suite.prompt_for and ab_engine.long_prompt generators, a fixed nonce, token calibration with 200 and 800 words, seed 7 for the vocabulary draws, temperature zero and 24 output tokens. Each nominal 16K word request read 16,058 tokens. TinyStrata retained its API template, warm-up, MTP1 and Windows runtime. This reproduces the input generator, with differences in hardware, model, OS and launch settings still present.

Each row used a private process with the regular API, 4,096-token chunks, oneMKL, PF_XMX=2 and no profiler. The document task extracts four approved fields while excluding a superseded ID. Word rates are medians over three requests for the first two rows and one request elsewhere. Document rates pool native times. For the fixed 32K runs, a 16K document came first, then 4K, then the 16K document again, then the words. Each request read its entire input without a cache hit. Compare rows within the same context group.

| Context | Variant | Word input tok/s | 4K document tok/s | 16K document tok/s | 16K output tok/s | 16K elapsed s | 16K mean GPU MHz |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Auto | Default | 832.34 | 657.23 | 693.78 | 30.67 | 25.97 | 2162 |
| Auto | Vision off | 836.87 | 628.97 | 681.42 | 32.13 | 26.30 | 2048 |
| Auto | PF_XMX_ROWS=96 | 832.61 | 708.45 | 759.02 | 31.74 | 23.88 | 2036 |
| Auto | SELECT_GEMM=-1 | 824.85 | 637.82 | 667.23 | 31.50 | 26.87 | 1858 |
| Auto | SYCL_GDN_PREFILL_REG_QK=0 | 816.13 | 648.48 | 703.03 | 31.38 | 25.63 | 2054 |
| Auto | PREFILL_FIRST=0 | 818.29 | 659.26 | 691.63 | 31.28 | 26.02 | 1958 |
| 32K | PF_XMX_ROWS=96 | 839.10 | 714.75 | 734.17 | 31.92 | 24.60 | 2067 |
| 32K | Default, elastic KV | 820.60 | 639.69 | 674.41 | 31.59 | 26.59 | 2029 |
| 32K | KV_GROW=0 | 829.49 | 653.45 | 669.97 | 31.93 | 26.73 | 1988 |
| 32K | Specialized Big, elastic KV | 875.07 | 784.58 | 776.56 | 31.88 | 23.37 | 1924 |

The default word measurements were 832.34, 827.80 and 835.65 tok/s with Vision and 838.49, 836.73 and 836.87 without it. PL4 current limits occurred during the Windows measurements. Timing differences of a few percent are inconclusive here.

A separate repeat with the selected build, automatic context at 262,144 and Vision off read the same three word prompts at 875.23, 908.13, 895.76 tok/s. Median throughput rose from 836.87 to 895.76 tok/s (+7.0%). The Linux result remains 1.34× as fast for this workload. The experiment does not separate OS, memory speed, power limits or quantization costs.


All variants kept the four approved values. Disabling the initial 256-token pass also returned the explicitly excluded P-114 on the 4K task and expanded the response from 71 to 98 tokens. Switching to fixed KV mapped 330 MiB up front versus 88 MiB on demand at startup, without a consistent speedup. The first 16K read was 676.47 tok/s with elastic KV and 679.99 with fixed KV. The second was 672.37 and 660.23 respectively.

## Expert routing and kernel checks

Separate instrumentation counted routed rows in the default 200-row policy. Counts include the initial 256-token pass and partial tails. The native batched prefill excludes the final token. Small uses groups averaging fewer than 96 rows per active expert, Big uses 96–199 and the remaining groups use dequantization and oneMKL.

| Input | Small rows | Big rows | Unpacked rows | QSA GEMM calls with SELECT_GEMM=-1 |
| --- | ---: | ---: | ---: | ---: |
| 4K document | 16.68% | 44.85% | 38.47% | 0 / 160 |
| 16K document | 9.29% | 38.09% | 52.62% | 330 / 640 |
| 16K words | 4.29% | 12.07% | 83.64% | 320 / 630 |

At 16K the CPU grouping loop consumed 24.0 ms across 200 layer passes. The input copy submission interval took 18.44 s and explicit queue waits took 14 ms. With GROUP_COPY=0, submission took 12 ms and waits took 18.25 s. CPU grouping took 25.1 ms. Throughput moved from 659.78 to 656.76 tok/s. Much of that wall time overlaps GPU work already in flight. These host intervals cannot be added to GPU phase totals or treated as avoidable transfer cost.

The standalone B390 test used 16 resident experts per group, hidden size 2,048 and FFN size 512. It covered IQ3_XXS/IQ3_S, IQ4_XS/Q4_K and IQ3_S/IQ4_XS gate-up/down weights from layers 0, 24 and 32 with deterministic FP16 activations. The table weights the three pair medians by layer counts 24/8/8. Each sample times five calls through gate/up, SwiGLU and down including dequantization, over six rounds in rotating order. The skewed case distributes the same total across 16 nonempty experts. Units are milliseconds per group.

| Mean rows | Even oneMKL | Even XMX | Even specialized | Skewed oneMKL | Skewed XMX | Skewed specialized |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 1.643 | 1.191 | same Small | 1.655 | 1.150 | same Small |
| 64 | 1.614 | 1.266 | same Small | 1.684 | 1.575 | same Small |
| 65 | 1.650 | 2.291 | same Small | 1.578 | 1.595 | same Small |
| 72 | 1.693 | 2.238 | same Small | 1.705 | 1.898 | same Small |
| 80 | 1.680 | 2.327 | same Small | 1.676 | 1.961 | same Small |
| 88 | 1.674 | 2.247 | same Small | 1.742 | 2.011 | same Small |
| 95 | 1.703 | 2.389 | same Small | 1.797 | 2.331 | same Small |
| 96 | 1.862 | 4.296 | 2.291 | 1.922 | 5.283 | 2.692 |
| 128 | 1.856 | 4.465 | 2.453 | 2.123 | 5.640 | 2.861 |
| 160 | 2.221 | 8.096 | 4.059 | 2.350 | 6.979 | 3.521 |
| 192 | 2.299 | 8.204 | 4.204 | 2.486 | 8.192 | 3.974 |
| 256 | 2.924 | 8.208 | 4.255 | 2.774 | 9.973 | 4.845 |

All 168 cells passed the numerical checks. A separate direct comparison against the previous XMX implementation matched all 33,739,776 FP32 outputs bit for bit over 72 cases. The isolated oneMKL route won the 96–256 row pairs, but a complete request also includes routing, differently sized groups, transfers, queue scheduling and other layers. The end-to-end comparison determined the choice.
