# Qwen4 official MTP update on RTX PRO 4000 Blackwell SFF — v3

Measured on 2026-12-08 on the physical 24,467 MiB card with driver 597.30. Each arm ran four fresh starts using the [v3 charter](../README.md#benchmark-charter) and the managed UD-IQ3_XXS profile. Both used INT8 KV, 256K context, auto chunk (4,096), MTP1 with the Q4 draft head, automatic Expert placement (10,240 resident) and GPU Vision. The same CUDA executable was used in both arms (SHA-256 `e999be4da908f82d8629986a3d70d02702ff629fa8bebf07daf0fbaf69c0ecae`).

The candidate uses the official [Qwen draft update](https://huggingface.co/Qwen/Qwen4-35B-A3B/commit/e45bb9529f2e6c3f4c2c91984926a3e1619f296d) as quantized in [Unsloth revision 9bf17588](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/9bf175881f7277a5721b020e78d42b0983b07cb1). Replacing only the 486,792,192-byte draft region produced the exact published first-shard SHA-256. The Engram shard and vision projector were reused on the test PC. Managed installations use the updated pinned GGUF bundle and prepare its embedded drafter.

| Metric | Previous MTP | Updated MTP | Change |
| --- | ---: | ---: | ---: |
| Generation, tok/s | 134.33 | 136.21 | +1.40% |
| 4K input, tok/s | 3,142.07 | 3,100.15 | −1.33% |
| 16K input, tok/s | 3,165.30 | 3,126.26 | −1.23% |
| Image first output / complete, s | 0.773 / 2.589 | 0.792 / 2.623 | +0.019 / +0.034 s |
| Drafts accepted / offered | 1,232 / 1,816 (67.84%) | 1,272 / 1,776 (71.62%) | +3.78 pp |
| Expert cache, GiB | 13.20 | 13.20 | 0.00 |

The four paired generation rates in run order were 136.02 → 138.01, 134.37 → 136.81, 133.83 → 135.87 and 133.13 → 134.20 tok/s. The 4K, 16K and image cases offered zero draft tokens. Their timings include ordinary run variation. The managed MTP depth remains 1. [Unsloth's published gains](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/MTP/README.md) use at least two draft tokens, with different hardware and quantization.

The final installed bundle at `06cc4c9` also completed four fresh v3 starts. It measured 134.33 tok/s generation, 3,126.12 tok/s for 4K, 3,135.63 tok/s for 16K, and 0.78 / 2.61 s for the image. Its responses and 1,272 / 1,776 draft counts matched the first updated run. Generation matched the previous bundle on this replay, so the +1.40% timing difference did not reproduce.

All 36 paired v3 cases matched in visible text, reasoning text, stop reason and token counts. The standard text caps stopped in reasoning. Separate functional checks verified completed short, 4K and 16K document answers, image extraction, invalid-image retry, conversation reuse, and tool calls. These tests used the same native build and public fixture structure. Ampere, Ada, RDNA 4, Intel and MTP2+ inference were not measured for this update.

Benchmark source `c06c0e5f68bdff25b8d100b529bd5f782e41a1e9`; workload manifest SHA-256 `aa49a07349a72542a089222c755d4aa8203ab44b35e22fb3166838ef086eabde`; image SHA-256 `b6983fe5adacff8a4fc2f8b7b0cd3b235d8961550e9f9bca7a669396b3d33138`.
