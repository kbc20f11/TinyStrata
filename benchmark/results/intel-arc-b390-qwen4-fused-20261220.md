# Qwen4 on Arc B390 with fused expert expansion

The Intel Qwen4 worker now expands Gate, Up and Down together before the oneMKL projections when a group averages at least 200 rows per expert. The existing `STRATA_PF_DQ_FUSED=0` override restores separate launches. `STRATA_PF_XMX=2`, the 96 and 200 row thresholds, routing, attention, chunk selection and KV allocation are unchanged.

Fusing the existing decoder gave a small repeatable gain on the word lists. The document gain was smaller and sensitive to run order. Additional format-specific kernels reduced isolated expansion time but did not consistently outperform simple fusion on whole requests. The shipped change uses the existing fused decoder.

## Standard v3

Qwen4 only, four independent starts per revision on Windows 11 with an Intel Core Ultra X7 358H, Arc B390, driver 32.0.101.9261, 32 GB shared RAM, AC and the B390 benchmark plan. [Previous result](intel-arc-b390-qwen4-grouped-20261219.md) at `232965abea5e` and new result at `3148045b3215`. Both used automatic chunks resolving to 4,096, automatic context, GPU Vision, INT8 KV, MTP1 with the standard 32K draft limit and 10,240 resident experts. No profiling or experimental settings. Rates pool tokens over native times. Elapsed times are client medians.

| Metric | Previous | Fused | Change |
| --- | ---: | ---: | ---: |
| Short output tok/s | 29.12 | 29.17 | +0.2% |
| Short elapsed s | 5.23 | 5.27 | +0.6% |
| 4K input tok/s | 731.33 | 769.48 | +5.2% |
| 4K output tok/s | 28.50 | 28.94 | +1.5% |
| 4K elapsed s | 6.76 | 6.47 | -4.2% |
| 16K input tok/s | 783.38 | 845.93 | +8.0% |
| 16K output tok/s | 28.62 | 28.69 | +0.3% |
| 16K elapsed s | 22.06 | 20.52 | -7.0% |
| Image first output s | 4.26 | 4.27 | +0.3% |
| Image elapsed s | 13.73 | 13.71 | -0.2% |

- Previous reached 782.32, 768.49, 796.76, 786.49 tok/s at 16K. KV capacity ranged from 167,936 to 176,128 tokens. 32 of 32 text responses reached the output limit.
- Fused reached 852.88, 853.02, 840.44, 837.63 tok/s at 16K. KV capacity ranged from 94,208 to 106,496 tokens. 32 of 32 text responses reached the output limit.

The host allocation budget at READY was 1.09–1.24 GB, compared with 1.97–2.05 GB for the previous runs. Auto KV adapted to the available budget. Both runs used the same 1 GiB Windows reserve and 768 MiB WDDM margin. The 8.0% increase compares two v3 sessions on different dates. In the alternating test below, the isolated change was +0.7% for documents and +2.9% for word lists. The full v3 difference cannot be attributed to fusion alone.

36 of 36 matched the previous content, reasoning, output length and stop reason at the same start index. All runs unloaded gracefully and left the profiles unchanged.

Native SHA-256 `61946d2380f2371242fce54aa534482e86d6bff1091c9cbc6fdc257b7a6d9b73`. Local result SHA-256 `e7f9df7157b99ddd77d8bfdd18160eca147122cf359a8b307e38e2ca44f85a04`.

## Completed answers

Both builds used a fixed 32K context with GPU Vision enabled and 4,096-token chunks. The two summaries used the thinking preset and a 2,048-token limit. The other text and image tasks used greedy decoding. Each row compares the same prompt with the same seed.

| Task | Output tokens | Previous tok/s | Fused tok/s | Previous elapsed s | Fused elapsed s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4K extraction | 71 | 31.73 | 31.67 | 8.00 | 8.02 |
| 16K extraction | 71 | 31.61 | 31.66 | 22.06 | 21.85 |
| 4K summary | 193 | 28.96 | 28.97 | 11.96 | 11.92 |
| 16K summary | 285 | 29.74 | 29.64 | 29.55 | 29.31 |
| Multi-record total | 53 | 30.12 | 30.27 | 12.86 | 12.74 |
| Japanese extraction | 63 | 33.99 | 34.41 | 7.25 | 7.21 |
| Image | 2 | 20.30 | 19.70 | 4.25 | 4.35 |

All seven completed and matched in content, reasoning, output count and stop reason.

## Separate API starts

Each start reused the same inputs in order, 16K document, 4K document, 16K document and two 16,058-token Strata word lists. The document task required four approved fields and exclusion of a superseded ID. Fixed 32K context, 4,096-token chunks, GPU-resident experts, temperature zero, no Vision and no profiling. Each request read the entire prompt. Throughput in tok/s pools native times. Client times are arithmetic means. The first and last rows repeat the control to check for drift.

| Variant in run order | 4K input | 16K input | 16K output | 16K elapsed s | Word input | Word elapsed s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Separate | 785.85 | 815.91 | 30.88 | 22.43 | 909.79 | 18.53 |
| Fused | 785.58 | 832.29 | 31.84 | 21.97 | 945.22 | 17.86 |
| Typed separate | 800.39 | 840.69 | 31.86 | 21.76 | 937.98 | 17.98 |
| Typed fused | 786.45 | 835.83 | 31.83 | 21.88 | 938.12 | 18.00 |
| Typed fused with revised decoders | 784.37 | 825.32 | 31.55 | 22.15 | 939.12 | 17.98 |
| Fused repeat | 785.43 | 828.92 | 31.87 | 22.05 | 939.63 | 17.96 |
| Separate repeat | 768.19 | 820.29 | 31.69 | 22.27 | 916.67 | 18.39 |

All 35 responses matched the reference for content, reasoning, output length and stop reason. Document replies used 71 tokens and word-list replies used 24. Word lists exercise routing and throughput only.

## Alternating paths in a single process

A separate diagnostic build switched the expansion path once per prompt. After three warmups it alternated fixed documents and word lists and reversed the path order. Each cell covers four requests. All 24 matched the separate-start reference and read uncached input. This controls for loading and first-use effects. GPU clocks still vary.

| Input | Path | Input tok/s | Output tok/s | Mean elapsed s |
| --- | --- | ---: | ---: | ---: |
| 16K document | Separate | 829.04 | 31.65 | 22.055 |
| 16K document | Fused | 834.47 | 31.81 | 21.918 |
| 16K document | Typed fused with revised decoders | 840.41 | 31.73 | 21.789 |
| Word list | Separate | 910.38 | 29.63 | 18.500 |
| Word list | Fused | 936.36 | 29.19 | 18.023 |
| Word list | Typed fused with revised decoders | 926.41 | 29.75 | 18.192 |

## Work in the oneMKL path

A diagnostic build inserted device profiling tags on the in-order compute queue around expansion, Gate/Up with activation, and Down. The two modes matched 657 document groups and 721 word-list groups by chunk, layer, start row, formats and expert counts. The totals cover these groups alone. The numbers are elapsed GPU queue intervals, including submission gaps and profiling overhead. They cannot be subtracted from uninstrumented end-to-end times.

| Input | Expansion | Expert calls | Expansion ms | Gate/Up and activation ms | Down ms | Total ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 16K document | Separate | 9,926 | 1,621 | 1,389 | 1,085 | 4,096 |
| 16K document | Fused | 9,926 | 1,436 | 1,274 | 993 | 3,703 |
| Word list | Separate | 10,826 | 1,954 | 1,824 | 1,413 | 5,190 |
| Word list | Fused | 10,826 | 1,661 | 1,675 | 1,284 | 4,620 |

The measured expansion span fell by 11.45% on documents and 14.98% on word lists. The unchanged matrix phases also moved by about 8–9%. Profiling reduced document throughput to 655 and 668 tok/s. The uninstrumented comparisons above determined the decision.

## Isolated expansion

Each sweep used 64 resident experts from each of layers 0, 24 and 32 and a two-slot output ring. Each timing batch processed 128 experts and ended with a queue wait. The benchmark rotated the order with a fixed seed and reversed it on alternate rounds. Each sweep checked all 108 configurations against the original FP16 values, including the interleaved Gate/Up layout and output guards. The first checked eight experts per layer and the second checked sixteen. All checked outputs were bit-identical.

The numbers below are microseconds per expert for all three matrices. Each entry weights the three layer-pair medians by layer counts 24/8/8, independent of routing. The final trial used eight 32-lane subgroups per workgroup, matching the API experiments.

| Sweep | Separate | Fused | Typed fused | Rounds |
| --- | ---: | ---: | ---: | ---: |
| Original decoder formulas | 49.09 | 47.99 | 45.14 | 8 |
| Revised IQ3_XXS signs and contiguous Q4_K stores in typed kernels | 48.78 | 46.95 | 38.99 | 12 |

In the first sweep the same flat 1,048,576-weight shape took 20.43 µs for IQ3_XXS and 32.15 µs for Q4_K. In the second sweep the corresponding controls took 20.04 and 31.14 µs, versus 17.60 and 20.46 µs with the revised decoders. These samples use real tensors with different values and packed sizes. They do not establish the relative speed of two complete quantized models on different systems.
