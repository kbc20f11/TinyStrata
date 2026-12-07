# Qwen4 v3 on Intel Arc B390

Windows 11 build 26300, Arc B390 with driver `32.0.101.9175`, 32 GiB shared memory, and the Arc B390 benchmark power plan. Both runs used the managed Qwen4 35B-A3B UD-IQ3_XXS bundle at revision `a1d33fca9a3f7cab8a959f600ff3afb9a02d3aa3`, INT8 KV, automatic context, a 512-token prefill chunk, GPU Vision, and direct SSD PLE. All 10,240 Experts stayed GPU-resident. The Windows reserve was 1 GiB in every start.

The new run completed all 36 requests across four fresh v3 starts with seed 1234. The output cap was 128 tokens per generation request and 32 tokens for the 4K and 16K input requests. Generation timing includes reasoning tokens. All four canonical images were described correctly. Startup is excluded from the table.

| Metric | Previous B390 v3 | Updated B390 v3 |
|---|---:|---:|
| Short generation, tok/s | 29.90 | 29.84 |
| 44-token code input, tok/s | 37.24 | 77.97 |
| 56-token explanation input, tok/s | 37.58 | 95.45 |
| 4K input, tok/s | 351.12 | 345.52 |
| 16K input, tok/s | 357.31 | 350.05 |
| Generation after 4K input, tok/s | 20.13 | 27.05 |
| Generation after 16K input, tok/s | 20.08 | 28.45 |
| Median image first output / completion, s | 5.32 / 15.06 | 5.38 / 15.18 |

Rates pool the measured native token counts and times. The updated native proposed drafts on all eight 4K and 16K requests and on zero image requests. READY mapped 88 MiB of KV in every start. Available host memory limited the updated context to 192,512–200,704 positions during this run, versus 249,856–258,048 in the earlier run. In the first starts, the host budget at READY was 2.13 GiB and 2.80 GiB respectively. The Expert, prefill, output head, draft, and verifier workspace estimates were identical.

## Adoption checks

- The 32-token cutoff batches the v3 short prompts. A cached continuation with only 23 new tokens retained the verifier route and the same answer.
- With MTP1 extended to 32,768 positions and a 2,048-position draft attention window, the fixed-seed 4K, 8K, and 16K extraction responses matched the previous path byte for byte. They completed in 15.25, 26.05, and 49.15 seconds respectively, compared with 16.67, 26.26, and 50.68 seconds in that screening run. A request beginning at 32,728 positions crossed the limit and completed. A request beginning at 32,768 positions proposed no drafts. Cache continuation and a branch with a revised budget returned the expected values.
- On the integrated runtime, an interrupted prefill stopped after reading 1,280 of 4,096 tokens. An interrupted decode ended after 11 tokens and five draft proposals. The same engine returned correct short and long answers afterward. KV mappings trimmed from 132 MiB to 88 MiB, then returned to 132 MiB.
- The stock generation kernels remain selected. The existing fused Expert mode measured 28.24 / 27.82 tok/s, the PolyStrata-inspired QSA output fusion measured 30.83 / 30.28 tok/s, and the B390 IQ3_S row reuse measured 30.10 / 30.00 tok/s, with control first in each pair. The matching outputs passed all seven cases in each screen. The stock Vision warm-up also remains selected. The reserve-only prototype matched maximum-image embeddings but still committed 94 MiB on the first image after READY.

## Provenance

The measured source is `ab49eab454b8f1049b7389e959c32357957b6a3b`. The earlier baseline is `7b446f984c9273c076fed9b17edc5aa453f2b72c`. The concurrent worker shutdown change in `3ec5e283ae533dd34f852297e9079f0fb6d150d7` was merged after the timed run. Its startup retry and unload behavior received separate tests.

| Artifact | SHA-256 |
|---|---|
| Intel language executable | `f17f729205a9ca1c4cd38657dc690c4f8659ad65c2d319993d8bb824c47db3fe` |
| GPU Vision executable | `038f9315ed93ef03ae8ef757efeb10964ed3ae3e05b82c3b9cb11d2bb7d5f890` |
| Stage manifest | `ffc3768597ccf3be839b17d085b5a9374095079805370f955f921e5cff26e26b` |
| Native v3 result JSON | `854b288d451e878f428770c82de8f26515e66303e8f196d3d5ca3e59241e0db4` |
