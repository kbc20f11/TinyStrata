# Qwen4 prompt scoring and int8 KV on Intel Arc B390

A Windows 11 PC with an Intel Arc B390 and 32 GiB of shared system memory ran the standard Intel v3 Qwen4 workload at revision `c75f80de84b6251686046aba0c7782a2945d1770`. Each column covers four fresh starts and 36 requests. Both used managed UD-IQ3_XXS weights at `9bf1758`, GPU Vision, 1,024-token input chunks, INT8 KV, 10,240 resident experts, direct SSD PLE and a 1 GiB Windows reserve. Text used MTP1 up to position 32,768. Image requests used no drafts.

## Standard v3 results

Rates pool actual native tokens and times. Completion times are client medians in seconds. The [December 8 run](intel-arc-b390-qwen4-mtp-dec08-v3.md) is a historical comparison. Changes to the engine and host environment between runs limit what can be attributed to these kernels.

| Workload | December 8 | December 18 |
| --- | ---: | ---: |
| Short generation, tok/s | 28.88 | 28.91 |
| Short generation completion, s | 5.16 | 5.03 |
| 4K input, tok/s | 408.13 | 412.99 |
| 4K generation, tok/s | 28.94 | 29.02 |
| 4K completion, s | 11.17 | 11.06 |
| 16K input, tok/s | 405.72 | 412.35 |
| 16K generation, tok/s | 28.53 | 28.19 |
| 16K completion, s | 41.54 | 40.90 |
| Image first output, s | 4.80 | 4.80 |
| Image completion, s | 14.12 | 14.34 |

Visible output, reasoning, stop reason and generated token count matched for all 36 requests. Text cases use the protocol's 128-token short and 32-token long output limits. Both runs accepted 1,264 of 1,784 short-text drafts. READY context ranged from 229,376 to 262,144 tokens. All four starts unloaded normally and left the profiles unchanged.

The 16K decode rate dipped by 1.2% while median completion improved by 0.64 seconds. Median image completion increased by 0.22 seconds with unchanged output length.

## Same-process diagnostics

On the same B390, a separate instrumented build switched between the previous prompt kernels and paired GDN plus eight-query indexer scoring. Each request read all tokens afresh. At 24,576 tokens all six requests returned the same four facts in 71 tokens. The first control averaged 2,161 MHz. The final adjacent pair had comparable input clocks.

| 24K case | Mean GPU MHz during input | Input tok/s | Generation tok/s | Completion, s |
| --- | ---: | ---: | ---: | ---: |
| Paired GDN and tiled scoring | 2,216 | 423.53 | 32.11 | 60.29 |
| Previous kernels | 2,211 | 414.70 | 32.16 | 61.54 |

The final 24K pair showed 2.1% higher input throughput and saved 1.25 seconds. The earlier paired-kernel run reached 421.28 tok/s. Tiled scoring alone reached 422.30 tok/s and paired GDN alone reached 420.09 tok/s. The variation across these samples makes it hard to attribute a separate end-to-end gain to GDN. At 8,192 tokens both paths were close to 407–410 tok/s after warmup. All nine 8K outputs matched. The 24K run used the default shared expert path. The 8K diagnostic held a separate shared-expert experiment fixed across all comparisons. That experiment is excluded from the standard build.

The standard run used the Arc B390 power plan. The Level Zero sampler recorded the current limit (PL4) in 689 of 962 samples and no thermal flags. Sampling included startup and unload. The usual power plan was restored afterward.

| Artifact | SHA-256 |
| --- | --- |
| Language executable | `7414f35d887898f526b9eb51011dfece86d54ef0fea2cdc906223a4fd8bd35b9` |
| Vision executable | `038f9315ed93ef03ae8ef757efeb10964ed3ae3e05b82c3b9cb11d2bb7d5f890` |
| Local v3 JSON | `504e629f48b39209c0c9fec3f8940766883c69d1f91f82985da93850b42891ae` |
