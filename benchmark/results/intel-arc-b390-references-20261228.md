# Intel Arc B390 reference updates for Qwen4 and Gemma 4

TinyStrata [e77d1a0](https://github.com/kbc20f11/TinyStrata/commit/e77d1a0c6dba982de693d789560dc5129049fa2c) combines Qwen4 query extraction with RMS normalization, applies the same temperature floor to draft and target sampling, and detects nonfinite Gemma logits before softcapping. The query optimization reduced GPU time for that step. Whole-request results were mixed.

## Standard v3 on December 28, 2026

Each model ran four independent starts on Windows 11 with a Core Ultra X7 358H, Arc B390, driver 32.0.101.9261, 32 GB shared RAM, AC power and the B390 benchmark plan. Both used automatic chunks and context, INT8 KV and GPU Vision. Rates pool native tokens over native times. Elapsed times are client medians. All eight starts unloaded cleanly and preserved their configurations.

All 72 responses matched the corresponding prior run in content, reasoning, output length and stop reason. The 64 text cases are capped throughput samples. All eight image answers reached a natural stop. The previous v3 sessions ran on different dates, so the changes below include run-to-run variation.

### Qwen4 35B A3B

[Previous result](intel-arc-b390-qwen4-fused-20261220.md) at `3148045b3215`. Both used MTP1 for text up to 32,768 positions, causal image generation and all 10,240 expert slots. The third 4K decode took 1,531.7 ms for 32 tokens (20.9 tok/s). The table includes it.

| Metric | Previous | Current | Change |
| --- | ---: | ---: | ---: |
| Short output tok/s | 29.17 | 28.17 | -3.4% |
| Short elapsed s | 5.27 | 5.34 | +1.5% |
| 4K input tok/s | 769.48 | 754.14 | -2.0% |
| 4K output tok/s | 28.94 | 26.89 | -7.1% |
| 4K elapsed s | 6.47 | 6.57 | +1.5% |
| 16K input tok/s | 845.93 | 806.25 | -4.7% |
| 16K output tok/s | 28.69 | 29.09 | +1.4% |
| 16K elapsed s | 20.52 | 21.38 | +4.2% |
| Image first output s | 4.27 | 4.19 | -1.9% |
| Image elapsed s | 13.71 | 13.65 | -0.5% |

16K input by start was 812.03, 790.52, 813.89, 808.98 tok/s.
The automatic policy selected 4,096 tokens per chunk. Context capacity ranged from 94,208 to 106,496 tokens.

Worker SHA-256 `e5d39bb4f215e516209c42569e48409fb1fd1329a79a8ebdd51dd340154ab0b7`. Local result SHA-256 `d4be77d3fccabf8c89dea52cf3c260f978f72e9c9a6376ff8711dea53e99d4a1`.

### Gemma 4 26B A4B

[Previous result](intel-arc-b390-chunks-20261219.md) at `6c035133afe1`. Both used MTP3. The change protects the sampling path. These rates do not establish that the guard improved throughput.

| Metric | Previous | Current | Change |
| --- | ---: | ---: | ---: |
| Short output tok/s | 22.68 | 23.24 | +2.5% |
| Short elapsed s | 6.37 | 6.25 | -1.9% |
| 4K input tok/s | 682.26 | 692.44 | +1.5% |
| 4K output tok/s | 21.58 | 22.08 | +2.3% |
| 4K elapsed s | 7.52 | 7.41 | -1.4% |
| 16K input tok/s | 607.48 | 620.30 | +2.1% |
| 16K output tok/s | 16.02 | 16.19 | +1.1% |
| 16K elapsed s | 28.84 | 28.50 | -1.2% |
| Image first output s | 4.62 | 4.52 | -2.1% |
| Image elapsed s | 52.12 | 51.25 | -1.7% |

16K input by start was 612.73, 620.81, 622.78, 625.01 tok/s.
The automatic policy selected 2,048 tokens per chunk. Context capacity ranged from 92,160 to 96,256 tokens.

Worker SHA-256 `57100e00f719f79976f80bd6a458e045cdbc947472a9a4fa33ff22c93be02a91`. Local result SHA-256 `9e9f42b661f1720e5ddbc931a4fad3ca4b7b41765ceffe448f80bbcf168bfa1d`.

## Same-day Qwen4 checks outside v3

The previous and current workers ran in that order with separate API starts, GPU Vision resident, 32,768 positions, 4,096-token chunks and the same prompts and seed. Each extraction read the entire prompt from scratch, returned all four approved values and stopped after 71 tokens. A short Japanese correction task separated repeated documents. All six responses matched in content, reasoning, length and stop reason.

| Completed task | Previous input tok/s | Current input tok/s | Previous output tok/s | Current output tok/s | Previous elapsed s | Current elapsed s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4K | 692.52 | 727.88 | 29.30 | 32.72 | 8.36 | 7.82 |
| 16K first | 768.44 | 823.12 | 32.01 | 32.93 | 23.60 | 22.12 |
| 16K second | 756.48 | 811.36 | 31.98 | 32.93 | 23.93 | 22.39 |
| 16K pooled rates, median time | 762.42 | 817.20 | 32.00 | 32.93 | 23.77 | 22.25 |

The newer worker read the two 16K documents 7.2% faster in this pair of starts. The average sampled GPU frequency during those requests also rose from 1,873 to 2,074 MHz. Level Zero reported current limiting in 35 of 48 samples on the previous worker and 40 of 45 on the current worker. The other samples showed burst power limiting. Both ran on AC. Run order and frequency confound the timing difference, and this check cannot isolate a throughput gain from the kernel change.

A separate text-only check compared 19 completed requests per worker at a fixed 32K context, including JSON, Japanese extraction and Python at temperatures 0, 1e-5, 1e-39, 1e-4 and 0.7 with seed 42. All 19 matched. A host probe checked the sampling boundary directly, including retention of 1e-4. The Intel Gemma test passed 63 geometry and logit checks, including NaN, both infinities, inactive rows, finite output parity and preservation of existing error flags.

## Kernel and policy checks

- Qwen4 query preparation, including the separate rotary pass, took 2.979 ms before and 1.683 ms after at 4,096 tokens, averaged across four position modes. The original FP32 reduction order stayed intact. All 36 operator cases matched bit for bit, including tails and multimodal positions. A more aggressive rotary fusion changed rounding, and a separate experimental variant reported a device loss. Neither is in this build.
- The alternative GDN pipeline matched in 26 cases but increased 4,096-token time from 6.99 to 11.38 ms. The existing kernel remains in use.
- Disabling the Q8 structure-of-arrays caches on the B390 gave 30.17 versus 29.85 tok/s over the 19-request text check. One start per setting provides too little evidence to change the default.
- A 1,024-token minimum for images kept exact extraction at 5/6 on six synthetic fixtures. The small text label's first output moved from 0.83 to 6.15 seconds. The image policy is unchanged.
