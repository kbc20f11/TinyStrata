# Intel Arc B390 Qwen4 prefill tuning

Windows 11 build 26300, Intel Arc B390 and 32 GiB of system RAM shared with the GPU. The tests used the existing Qwen4 35B-A3B UD-IQ3_XXS pack, INT8 KV, all 10,240 Experts on the GPU, MTP1 with a 32,768-position limit, and direct SSD PLE. The Windows and WDDM reserves were 1 GiB and 768 MiB. All controlled extraction trials used seed 1234, temperature zero and the same 71-token response. The Arc B390 power plan was used for timing. Level Zero reported PL4 in both control and candidate prompt windows.

## Prefill chunk comparison

| Chunk | Text-only 4K / 16K input, tok/s | GPU Vision resident, 4K input tok/s | GPU Vision resident, usable context | Reserved prefill workspace, MiB |
|---|---:|---:|---:|---:|
| 512 | 335.07 / 351.22 | 332.70 | 192,512 | 446 |
| 1,024 | 390.28 / 407.91 | 396.13 | 167,936 | 1,136 |
| 2,048 | 402.93 / 427.96 | 402.39 | 151,552 | 1,392 |

All three text-only trials reached the 262,144-position model limit. In the GPU Vision comparison, the median sampled GPU clocks across each request were 2,000, 1,900, and 1,950 MHz respectively. The 2,048-token setting gained 1.6% over 1,024 on the GPU Vision 4K prompt while giving up another 16,384 positions. Auto now selects 1,024. Explicit chunk settings retain their previous behavior.

At the selected setting, cached continuation and a sibling branch with a revised budget returned the expected answers. Cancelling an input stopped at 1,280 of 4,096 tokens and settled in 0.36 s after disconnect. Generation cancellation settled in 0.17 s. The same engine answered the following short and long prompts correctly and trimmed then regrew KV mappings.

## Other candidates

- Paired GDN dispatched at `HK=16/HV=32`. Its FP32 state and output, FP16 output and padded rows matched the stock column kernel for 127, 128, 129, 511 and 512 tokens with two seeds. It measured 331.80 / 353.14 tok/s for 4K / 16K input, down from 341.34 / 356.25. The shipping column kernel remains selected.
- At chunk 512, Expert tiles of 64, 32 and 16 rows measured 365.77, 335.53 and 288.24 tok/s for 16K input. All returned the same extraction answer. The separate occupancy trace recorded 5.24 million assignments over 183,083 active Expert groups. The padded-row estimates were 14.04 million at 64 rows, 9.14 million at 32 and 6.93 million at 16. The measured throughput favored the existing 64-row tile despite these estimates.
- The host-USM grouping arm measured 345.99 / 364.11 tok/s for 4K / 16K input, versus 349.44 / 365.77 for the existing copy path. Its extraction answers matched. The PLE host wait and submission stage took 91 ms in the separate instrumented C512 16K prompt. Direct SSD PLE remains selected.
- The C1024 SYCL kernel trace assigned 875 ms to the QSA block scorer and 149 ms to top-k, 2.3% and 0.4% of 38.85 s in profiled kernels. The downstream Attention has separate timings. The existing scorer remains selected.

## Standard v3 result

All 36 requests across four fresh starts completed and unloaded normally. The earlier [512-token run](intel-arc-b390-qwen4-20261207.md) used the same model, executable, quantization, seed, and canonical workload. The timed source for this rerun was `be72e5b4498f936ff0e879aff61280656cad828c`.

| Metric | Previous v3, C512 | Updated v3, C1024 |
|---|---:|---:|
| Short generation, tok/s | 29.84 | 30.09 |
| 4K input, tok/s | 345.52 | 408.17 |
| 16K input, tok/s | 350.05 | 401.08 |
| Generation after 4K input, tok/s | 27.05 | 28.86 |
| Generation after 16K input, tok/s | 28.45 | 27.86 |
| Median 4K request completion, s | 13.10 | 11.17 |
| Median 16K request completion, s | 48.45 | 42.24 |
| Median image first output / completion, s | 5.38 / 15.18 | 4.85 / 14.21 |

The 24 bounded generation cases matched their previous response and reasoning text. The 4K and 16K cases preserved their response text and output counts. All four images returned the correct labels, colors and shapes. The updated context at READY was 147,456–151,552 positions, versus 192,512–200,704 for the earlier run. The first updated start also reported a smaller host budget at READY, 1.66 GiB versus 2.13 GiB. Windows headroom remained 1 GiB in every start.

On AC, median sampled GPU frequency was 2,200 MHz in each timed category. Level Zero reported PL4 in 385 of 410 samples, with no thermal flag in those samples. The usual Ultimate Performance plan was restored after timing.

| Artifact | SHA-256 |
|---|---|
| Intel language executable | `f17f729205a9ca1c4cd38657dc690c4f8659ad65c2d319993d8bb824c47db3fe` |
| GPU Vision executable | `038f9315ed93ef03ae8ef757efeb10964ed3ae3e05b82c3b9cb11d2bb7d5f890` |
| Native v3 result JSON | `17e2e8ced8b5d0cb7f03ee7e0c2f3a191a85dd59251c05deec7c52f34bb29738` |
