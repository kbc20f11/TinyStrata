# Qwen4 December 8 MTP weights on Intel Arc B390

Measured on Windows 11 with Arc B390 and 32 GiB of shared system memory. The [previous Intel v3 result](intel-arc-b390-qwen4-prefill-20261207.md) used the same native language and Vision binaries, managed UD-IQ3_XXS profile, INT8 KV, 1,024-token prefill chunks, a 1 GiB Windows reserve, and all 10,240 Experts on the GPU. Both runs used MTP1 for text with a 32,768-position limit, GPU Vision, and direct SSD PLE. Each result covers four fresh v3 starts and 36 requests with seed 1234.

The updated first shard matched the published [Unsloth `9bf1758` revision](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/9bf175881f7277a5721b020e78d42b0983b07cb1) by SHA-256. The Engram shard and image projector matched their previous checksums. The prepared trunk, vocabulary shortlist, and both native executables also matched their previous checksums.

| Metric | Previous `a1d33fc` | Updated `9bf1758` |
| --- | ---: | ---: |
| Short generation, tok/s | 30.09 | 28.88 |
| Short generation median completion, s | 4.82 | 5.16 |
| 4K input, tok/s | 408.17 | 408.13 |
| 16K input, tok/s | 401.08 | 405.72 |
| Generation after 4K input, tok/s | 28.86 | 28.94 |
| Generation after 16K input, tok/s | 27.86 | 28.53 |
| Median 4K completion, s | 11.17 | 11.17 |
| Median 16K completion, s | 42.24 | 41.54 |
| Median image first output / completion, s | 4.85 / 14.21 | 4.80 / 14.12 |
| Short drafts accepted / offered | 1,288/1,760 (73.18%) | 1,264/1,784 (70.85%) |

The four updated short-generation rates were 27.92, 28.20, 29.87, 29.61 tok/s. All 36 paired cases matched in visible text, reasoning text, stop reason, and generated token count. In the standard workload, short text cases use a 128-token output cap and the 4K and 16K cases use a 32-token cap. Both arms used zero draft proposals on image requests. All four updated runs unloaded normally.

Available context at READY was 131,072–155,648 positions, compared with 147,456–151,552 in the previous result. The median GPU clock during the generation requests was 2,150 MHz. Across 981 GPU samples including setup and unload, Level Zero reported PL4 in 682 and a thermal flag in 0. Timing used the Arc B390 power plan, and the normal Ultimate Performance plan was restored afterward.

The timed source was `1dbc899323792875f53eb8e277d9f7acb9f629d6`.

| Artifact | SHA-256 |
| --- | --- |
| Updated first GGUF shard | `baf836c679dd4613b4a91948a70e9aa7ca7ce4f5195083f9e46b60b6c0cd9f30` |
| Intel language executable | `f17f729205a9ca1c4cd38657dc690c4f8659ad65c2d319993d8bb824c47db3fe` |
| GPU Vision executable | `038f9315ed93ef03ae8ef757efeb10964ed3ae3e05b82c3b9cb11d2bb7d5f890` |
| Native v3 result JSON | `26fe72e8926fc95d54d09c43a2d3e5166eaba8c835fd7b607610342bfff6cfe2` |
