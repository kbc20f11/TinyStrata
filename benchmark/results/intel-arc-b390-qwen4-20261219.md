# Qwen4 XMX prompt indexing on Intel Arc B390

The Intel v3 Qwen4 benchmark ran at `714e39946bfaaa5294e32200ea797b6b098a7650` on Windows 11 with an Arc B390 and 32 GiB of shared memory. Both this run and the [December 18 baseline](intel-arc-b390-qwen4-20261218.md) used the managed UD-IQ3_XXS weights at `9bf1758`, GPU Vision, 1,024-token chunks, INT8 KV, 10,240 resident experts, direct SSD PLE and a 1 GiB Windows reserve. Text used MTP1 up to position 32,768. Images used causal generation.

## Standard v3 results

Each column covers four fresh starts and 36 requests. Rates pool actual native tokens and elapsed times. Completion times are client medians. These runs span other changes to the engine and differences in GPU clocks.

| Workload | December 18 | December 19 | Change |
| --- | ---: | ---: | ---: |
| Short generation, tok/s | 28.91 | 28.67 | -0.8% |
| Short completion, s | 5.03 | 5.13 | +2.0% |
| 4K input, tok/s | 412.99 | 410.06 | -0.7% |
| 4K generation, tok/s | 29.02 | 30.96 | +6.7% |
| 4K completion, s | 11.06 | 11.03 | -0.3% |
| 16K input, tok/s | 412.35 | 412.25 | <0.1% lower |
| 16K generation, tok/s | 28.19 | 27.37 | -2.9% |
| 16K completion, s | 40.90 | 40.66 | -0.6% |
| Image first output, s | 4.80 | 4.90 | +2.1% |
| Image completion, s | 14.34 | 14.70 | +2.5% |

All four runs unloaded normally and retained the saved settings. READY capacity ranged from 217,088 to 229,376 tokens. Short text accepted 1,264 of 1,784 drafts. The protocol limits short text to 128 generated tokens and long text to 32.

All 24 short text records and all four images matched the December 18 run in content, reasoning, stop reason and generated length. All eight long text records differed in the reasoning prefix. Both revisions exhausted the text token limits before producing visible answers, so those rates alone cannot establish answer quality. In the 4K test MTP accepted 15 of 16 drafts on each run, up from 13 of 18. Both 16K tests accepted 14 of 18 per run.

### Completed answers outside v3

The diagnostic build replayed the same 4K and 16K archive-summary requests at temperature 1 and seed 1234. Only the output allowance changed to 2,048 tokens. Each run started without a prompt-cache hit.

| Tokens | Scorer | Input tok/s | Generation tok/s | Generated tokens | Completion, s |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4,096 | FP32 | 409.18 | 28.25 | 345 | 22.26 |
| 4,096 | XMX | 414.81 | 27.50 | 352 | 22.72 |
| 16,384 | FP32 | 414.68 | 28.56 | 187 | 46.12 |
| 16,384 | XMX | 416.86 | 29.46 | 210 | 46.49 |

Both paths matched their corresponding 32-token v3 prefixes. Both gave three relevant bullets about archive handling. At 4K the XMX answer added an inaccurate claim that all records were identical, despite the last record being incomplete. At 16K it also generalized about identical entries and omitted the separate timing of input and generation. In these two samples the longer replies cost 0.46 s and 0.37 s end to end even with faster input.

A separate text-only check kept seed 1234 and used temperature zero. The 4K FP32 answer then made the same incorrect claim. XMX recognized the incomplete last entry, preserved the three main points and finished in 17.87 s (238 tokens) versus 20.44 s (322 tokens). When asked directly about the incomplete final record, both paths identified its number and the truncation at both lengths. Neither reliably quoted the exact last ten characters. The requests with the direct question contained 4,112 and 16,400 tokens.

These checks support a modest prompt speedup on longer inputs. They also show that response length and wording can outweigh that benefit. The standard run did not establish an overall throughput improvement over December 18.

## Same-process comparison

A diagnostic build switched only prompt index scoring between FP32 and the XMX candidate from [PolyStrata #848](https://github.com/simplexai-labs/PolyStrata/pull/848). The standard build reuses the existing attention workspace. The diagnostic build used separate temporary storage. Each request read the full input with the same seed and temperature zero. All four 16K requests and both 28K requests returned the same four approved values in 71 tokens.

| Tokens | Scorer | Mean GPU MHz during input | Input tok/s | Generation tok/s | Completion, s |
| ---: | --- | ---: | ---: | ---: | ---: |
| 16,384 | FP32 | 2,158 | 407.75 | 30.51 | 42.57 |
| 16,384 | XMX | 2,186 | 419.91 | 30.92 | 41.37 |
| 16,384 | XMX | 2,199 | 423.55 | 30.74 | 41.03 |
| 16,384 | FP32 | 2,206 | 418.59 | 30.83 | 41.49 |
| 28,672 | XMX | 2,201 | 423.28 | 30.71 | 70.13 |
| 28,672 | FP32 | 2,201 | 414.38 | 30.63 | 71.57 |

The last 16K pair gained 1.2% in input throughput and saved 0.45 s. At 28K the gain was 2.1% and saved 1.44 s. The GPU reported limit flags under load. GPU clocks are averaged from the native request start through the end of prefill, using one sample per second. The first 16K pair differed by 28 MHz. A separate 8,713-token retrieval task returned the same total, both ticket IDs and both suppliers in 53 tokens.

The standalone test covers 25 cases through 131,072 tokens, including live tails, row padding and insufficient or misaligned workspace. Scores differed slightly with XMX. All selected IDs matched for those inputs. The original FP32 scorer handles unsupported tiles and insufficient scratch space. Generation kernels are unchanged.

## Build identity

| Artifact | SHA-256 |
| --- | --- |
| Qwen4 executable | `4859824db31c20a46419621ab4df1b2c4b9b1d7e99614e210a7d70e4741528ae` |
| Vision executable | `038f9315ed93ef03ae8ef757efeb10964ed3ae3e05b82c3b9cb11d2bb7d5f890` |
| Local v3 JSON | `9b0d2b6230326efbde5d8fd6915aebe77470376fe4536d93dc085e1a0d7836ad` |
