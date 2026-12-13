# RTX PRO 4000 Blackwell SFF 24 GiB — application-default v3

Measured on 2026-12-05 using the physical RTX PRO 4000 Blackwell SFF Edition (24,467 MiB, 70 W), Ryzen 9 7945HX3D, 61.7 GiB usable RAM, Windows 11 Pro build 26300, NVIDIA 597.30 and CUDA 13.2.2. The measurement used the full card with no VRAM reservation.

Four fresh starts per model use the [v3 benchmark charter](../README.md#benchmark-charter). The original five, Inkling extension and Qwen4 extension use the same application-default policy. Each start runs six canonical generation requests, fresh 4,096- and 16,384-token inputs, and the canonical image for models with Vision. Text rates use native token counts and time. Image values are wall-time medians and include vision encoding. Thinking defaults affect image output lengths and completion time.

The workload manifest SHA-256 is `aa49a07349a72542a089222c755d4aa8203ab44b35e22fb3166838ef086eabde`. The image SHA-256 is `b6983fe5adacff8a4fc2f8b7b0cd3b235d8961550e9f9bca7a669396b3d33138`.

## Results

| Model | Starts | Effective KV | Context | Chunk | MTP | Generation tok/s | 4K input tok/s | 16K input tok/s | Image first / complete s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.6 35B-A3B | 4/4 | fp8-mma | 262144 | 4096 | 3 | 142.16 | 3,346.68 | 2,843.89 | 0.677 / 4.627 |
| Gemma 4 26B-A4B | 4/4 | int8 | 262144 | 1120 | 3 | 110.92 | 3,277.85 | 2,902.94 | 0.685 / 13.441 |
| LFM2.5 24B-A2B | 4/4 | int8 | 131072 | 256 | 0 | 155.84 | 2,755.98 | 2,269.25 | N/A |
| Clover 35B-A3B Preview | 4/4 | fp8-mma | 262144 | 512 | 0 | 99.34 | 2,370.61 | 2,125.46 | 1.044 / 7.334 |
| Tiel Coder 35B-A3B | 4/4 | fp8-mma | 262144 | 4096 | 3 | 120.50 | 3,338.63 | 2,845.21 | 0.713 / 2.578 |
| Inkling 2 Mini | 4/4 | fp8 | 262144 | 1024 | off | 41.26 | 1,653.40 | 1,451.53 | 0.723 / 9.783 |
| Qwen4 35B-A3B | 4/4 | int8 | 262144 | 8192 | 1 | 131.98 | 3,070.75 | 3,103.87 | 0.792 / 2.622 |

Qwen4の再測定結果は[12月10日・長文MTP](qwen4-mtp-dec08-blackwell-v3.md#december-10-follow-up-with-long-text-mtp)と[12月13日・INT8 QSA](qwen4-mtp-dec08-blackwell-v3.md#2026-12-13-cuda-int8-qsa)を参照してください。

## Observed settings and artifact identity

| Model | Experts startup → after 16K / total | KV rows startup → after 16K | Vision | Image output tokens | Thinking default | Drafts accepted / proposed | Engine SHA-256 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.6 35B-A3B | 10496 → 10496 / 10496 | 262144 → 262144 | CUDA | 555 | True | 2,072 / 2,856 | 82c10a47dbb6b2632a3227a5f6c8e50bbffd62c51989e2cfbfe1cd267e8307ff |
| Gemma 4 26B-A4B | 3840 → 3840 / 3840 | 262144 → 262144 | CUDA | 1436 | True | 2,048 / 2,992 | 88f6ae2934cdcf4066d51e6e7aa7d70f84da72107be180988796c283080764d1 |
| LFM2.5 24B-A2B | 2432 → 2432 / 2432 | 131072 → 131072 | N/A | — | True | — | bf107acb6087f11eabf386a3ffc902473cbd6d1e67c7c5a2dc91c58a2b0a1b24 |
| Clover 35B-A3B Preview | 10240 → 10240 / 10240 | 262144 → 262144 | CUDA | 606 | True | — | 82c10a47dbb6b2632a3227a5f6c8e50bbffd62c51989e2cfbfe1cd267e8307ff |
| Tiel Coder 35B-A3B | 10496 → 10496 / 10496 | 262144 → 262144 | CUDA | 239 | medium | 1,896 / 3,392 | 82c10a47dbb6b2632a3227a5f6c8e50bbffd62c51989e2cfbfe1cd267e8307ff |
| Inkling 2 Mini | 2975 → 2975 / 3072 | 262144 → 262144 | Native CUDA | 371 | medium | — | b186e134e801dc3788bd69118a436f608b0164625087e2225204b58eae985913 |
| Qwen4 35B-A3B | 10240 → 10240 / 10240 | 16384 → 24576 | GPU | 175 | high | 1,232 / 1,816 | 37212a57dbe31204be6bb5828b9f8ce48e2646bd3b29d98a9bd397256ef54908 |

Benchmark source revisions

- tinystrata-bench-v3 · source `e614924c608be4c8aa454bc2c4b98c0831481ad2` · complete
- tinystrata-bench-v3-inkling · source `c1c7625b4569cf40390c68a97f37b94abb45ce21` · complete
- tinystrata-bench-v3-qwen4 · source `cae2663a194fbcd3decc3b0afe0b04bee302799a` · complete

The Qwen3.6, Clover and Tiel tests used the CUDA binary with [Tiel's guarded MMQ change](https://github.com/kbc20f11/TinyStrata/commit/29863597b550e0b42f311429c4947f1caa4227fb). Gemma and LFM used the matching previously built CUDA engines. The Inkling binary includes [the tiled IQ Expert kernel](https://github.com/kbc20f11/TinyStrata/commit/e614924c608be4c8aa454bc2c4b98c0831481ad2). The Qwen4 engine includes the resident Expert prefill changes below. Model, KV, Vision and draft settings came from the managed profiles.

## Controlled prefill comparisons

### Qwen4 — tiled CUDA prefill

The earlier engine expanded quantized Expert weights into temporary FP16 buffers before the matrix multiplication. The CUDA path now dequantizes tiles of resident Expert weights in shared memory, uses FP16 operands and FP32 accumulation, and preserves the original work queue for streamed Experts. In the streamed path the tile kernel applies to supported chunks through 4,096 rows. Tokenization, the last input token and chunking can make the effective boundary differ from the requested input length. Ada and Blackwell use the same eligibility rules. The normal 256K configuration retained INT8 KV, prefill lending and full startup Expert placement.

| Fresh tokens | Previous route (tok/s) | Tiled route (tok/s) | Change |
| ---: | ---: | ---: | ---: |
| 32 | 139.10 | 137.43 | -1.2% |
| 128 | 375.52 | 620.18 | +65.2% |
| 512 | 962.54 | 1,521.00 | +58.0% |
| 1024 | 1,498.42 | 2,159.43 | +44.1% |
| 1025 | 1,417.12 | 1,984.16 | +40.0% |
| 1800 | 1,950.48 | 2,478.31 | +27.1% |
| 4096 | 2,754.16 | 3,065.19 | +11.3% |
| 4097 | 2,748.23 | 3,073.41 | +11.8% |
| 4098 | 2,726.45 | 2,711.31 | -0.6% |
| 16384 | 3,186.35 | 3,193.64 | +0.2% |

Six fresh native requests per input length use the same binary and the same prompt IDs in two opposite A/B orders, with zero reused prompt tokens and one emitted token. The control sets `TINYSTRATA_QWEN4_DIRECT_F16_PREFILL=0`. The native log confirms dispatch in the default arm. Use these rates for the causal comparison and the four-start section for the normal application workflow.

The paired real API validation checked short, 4K and 16K factual extraction, CUDA vision, invalid-image retry and conversation reuse. Both arms passed all six checks. Token IDs and visible content matched for 6/8 compared responses, and all stop reasons matched. The test scores extracted facts independently of exact output formatting.
The exploratory streamed comparison also dispatched the resident-group kernel (1,025 input tokens 1,356 → 1,937 tok/s, 1,800 input tokens 1,926 → 2,472 tok/s, 4,096 input tokens 2,735 → 3,086 tok/s, 16,384 input tokens 3,215 → 3,208 tok/s). The main comparison uses the integrated build with both routes enabled.


### Tiel Coder — stable MMQ row order

| Fresh tokens | Previous route (tok/s) | Stable MMQ (tok/s) | Change |
|---:|---:|---:|---:|
| 512 | 996.50 | 1,857.09 | +86.4% |
| 1,800 | 951.52 | 2,985.07 | +213.7% |
| 4,096 | 875.33 | 3,246.93 | +270.9% |
| 16,384 | 831.51 | 2,794.00 | +236.0% |

Three fresh requests per length used the same FP8 KV, context and MTP3. Across the seven lengths tested, including 127/128/129, all 21 requests per arm returned the correct fields. Output token IDs matched in 18/21 pairs. The other three returned equivalent JSON with different whitespace. The production API passed eight checks each with the opt-out, the new default and a reduced 10 GiB Expert budget. These included executable coding answers, GPU vision and the cached follow-up. The reduced budget verified the hybrid fallback. The shipped path requires the supported Tiel tensor layout, a suitable CUDA GPU, full Expert residency and workspace headroom.

### Inkling — Tensor Core tiled prefill

| Fresh tokens | Previous route (tok/s) | Tensor Core route (tok/s) | Change |
|---:|---:|---:|---:|
| 512 | 1,197.38 | 1,462.86 | +22.2% |
| 1,800 | 1,146.50 | 1,377.73 | +20.2% |
| 4,096 | 1,134.50 | 1,386.13 | +22.2% |
| 16,384 | 1,028.45 | 1,238.84 | +20.5% |

A separate matched 11.5 GiB Expert budget gave 2,809 resident Experts in both arms. Text, reasoning, output counts and stop reasons matched across seven paired requests. Decode rates differed by less than 1%. With automatic placement, the two candidates also passed the 34K extraction, image and prefix follow-up, tool call, invalid-image retry and context-overflow retry.

### Audit scope

Qwen3.6 and Clover already dispatch to CUDA MMQ on their eligible input shapes. Gemma and LFM already use their own quantized prefill kernels with the supported weight layouts. The three changes above use CUDA paths. Physical Ampere, Ada, RDNA 4 and Intel graphics were unavailable for this run. Qwen4 on HIP still uses the existing dense expansion fallback where its quantized route is unavailable.

The [November 12 capacity report](rtx-pro-4000-blackwell-sff-20261112.md) remains the 24/16/12/8 GiB reference and used one start for each saved-profile condition. The [earlier four-start Qwen4 v3](qwen4-rtx-pro-4000-blackwell-sff-20261204.md#managed-mtp1-v3-remeasurement-2026-12-05) ran with driver 621.47. Use the paired tables above for changes attributable to individual kernels.

## Reproduction

Run from a checkout with the matching CUDA engine builds and installed managed models. Stop other GPU inference before the benchmark.

```powershell
$python = "$env:LOCALAPPDATA\TinyStrata-work\runtime\.venv\Scripts\python.exe"
& $python .\benchmark\run.py --protocol v3 --model all --runs 4
& $python .\benchmark\run.py --protocol v3 --model inkling --runs 4
& $python .\benchmark\run.py --protocol v3 --model qwen4 --runs 4
```
