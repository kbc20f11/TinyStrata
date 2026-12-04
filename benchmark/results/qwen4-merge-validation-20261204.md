# Qwen4 35B-A3B integration validation

This record tracks the managed Qwen4 integration against the [model addition checklist](https://github.com/kbc20f11/TinyStrata/issues/30). The original comparison reports use the profile and binaries described in each report. They cover inference under the stated settings. The installation and update checks below distinguish those runs from the product entry points.

## Model contract

- `qwen4-35b-a3b` is the model ID and `qwen4` is the launcher alias. The upstream model family is `qwen4_moe`. TinyStrata uses Strata’s Qwen4 Lite geometry and identifies it internally as `qwen4exp`.
- The engine has its own model loader, sparse QSA attention and tokenizer handling. It uses the existing managed download and API switching workflow, GPU Vision process, memory classes and Expert and KV telemetry. The NVIDIA and AMD code select native kernels for the GPU family. Both RDNA 4 targets share the same managed defaults.
- The fresh managed profile uses MTP1, GPU Vision and INT8 KV. Total VRAM selects the default context limit of 64K, 128K or 256K on the 8, 12 and 16+ GB tiers. Free VRAM determines Expert placement and physical KV grows as needed. Explicit FP16 is available. The verifier uses causal generation for images and the part of text sequences beyond the 2,048-position draft range.
- The official thinking options are `off`, `low`, `high` and `xhigh`. TinyStrata uses `high` initially. With thinking enabled, the defaults are temperature 1.0, top-p 0.95, top-k 20 and presence penalty 0. With thinking off, the defaults are temperature 0.7, top-p 0.80, top-k 20 and presence penalty 1.5. Both use min-p 0 and repetition penalty 1.0. [Upstream model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)

## Pinned artifacts

The managed model uses Unsloth’s UD-IQ3_XXS GGUF at revision `a1d33fca9a3f7cab8a959f600ff3afb9a02d3aa3`. The model and projector total **29,634,505,248 bytes**. The tokenizer and the embedded MTP layer come from the first shard. TinyStrata prepares their runtime files locally. The packs used in the Radeon comparison occupied about 1.34 GB of additional disk space. [Unsloth quantization](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [Original Qwen model](https://huggingface.co/Qwen/Qwen4-35B-A3B)

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| [GGUF 1 of 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/a1d33fca9a3f7cab8a959f600ff3afb9a02d3aa3/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf) | 17,214,963,808 | `5dd9d1b30830d9573649aa1d2d2e5a6533e2f6c8eba27bd6e042c6a2adb50ecb` |
| [GGUF 2 of 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/a1d33fca9a3f7cab8a959f600ff3afb9a02d3aa3/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf) | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| [F16 image projector](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/a1d33fca9a3f7cab8a959f600ff3afb9a02d3aa3/mmproj-F16.gguf) | 899,283,200 | `3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6` |
| [Strata draft vocabulary](https://github.com/Niko1221/Strata/blob/781d7d55abe30e99eb9394a8601f68536cf99f6c/terminal/data/draft_vocab.bin) | 425,196 | `b1e1d3a7a9e4bf862dcd5923ce661fb59bbd07907e594df5cf86a62ac235cb91` |

Anonymous requests reached all three GGUF endpoints. Hugging Face’s linked sizes and SHA-256 values matched the manifest. The starter draft vocabulary is bundled with the packer from the pinned Strata revision and its bytes match the SHA-256 above. The Qwen and Unsloth cards specify Apache-2.0. The Strata source and vocabulary are distributed under its MIT license, and the native package installs the Strata and GGML notices. [Pinned engine and license](https://github.com/Niko1221/Strata/blob/781d7d55abe30e99eb9394a8601f68536cf99f6c/LICENSE)

The model library uses the existing Qwen family icon and descriptions in all seven UI locales. The artwork record links to Qwen’s official site and lists the exact revision and SHA-256. The source supplies no separate artwork license. The Qwen model license applies to the weights. [Artwork provenance](../../ui/web/model-logos/PROVENANCE.json) · [Project notices](../../NOTICE)

## Hardware and model results

| Hardware | Previous real-model coverage | Context and KV |
| --- | --- | --- |
| RTX 3060 12 GB, SM86 | Four-start v3 comparisons with and without MTP, GPU images, 16K extraction and tool follow-up. [Results](qwen4-rtx3060-12gb-20261204.md) | 128K, INT8, growth to 24,576 committed rows |
| RTX PRO 4000 Blackwell SFF 24 GB, SM120 | Four-start v3 comparisons, fixed-seed MTP parity, GPU and CPU images, tool follow-up and Playwright model switching. [Baseline](qwen4-rtx-pro-4000-blackwell-sff-20261204.md) · [MTP results](qwen4-mtp-rtx-pro-4000-blackwell-20261204.md) | 256K, INT8, growth from free VRAM while retaining every Expert |
| Radeon RX 9060 XT 16 GB, `gfx1200` | Four-start v3 comparisons, MTP token parity, image recovery, tool follow-up, Playwright chat and unload. [Results](qwen4-rx9060-xt-20261204.md) | 256K, INT8, growth to 24,576 committed rows, with temporary Expert reclamation when required |
| Ada SM89 and Radeon `gfx1201` | Native build coverage | Real-model measurements pending |
| 8 GB VRAM | Blackwell VRAM-reservation diagnostic with a 64K profile and a 16K source-extraction request | Simulated capacity with INT8 and causal decoding |

The RX 9060 XT runs used driver 32.0.32029.2010 and HIP SDK 10.2.0a20260930. The RTX 3060 runs used driver 621.47 and CUDA 13.2.86. Historical MTP results used a manually prepared draft pack with the same embedded layer and shortlisted head. RTX 3060 measured 101.18 tok/s generation at MTP1 versus 91.60 for Qwen3.6. On RX 9060 XT, Qwen4 reached 96.44 tok/s and processed 16K input 2.14× as fast as Qwen3.6. Its generation remained 14.3% below Qwen3.6. RTX PRO 4000 Blackwell SFF reached 134.27 tok/s in the tuned MTP1 comparison. That card’s 140 tok/s target remains open.

## Installation and update evidence

- On RX 9060 XT, the ordinary configure-only entry point prepared MTP from a saved Qwen4 profile and the previously verified GGUF shards. All five generated drafter files matched the preceding measured pack byte for byte. The configuration kept GPU Vision and required no manual `--draft-model` or draft sampler flags.
- A separate real API comparison of that managed default and causal generation matched token for token on the Japanese recovery ticket, the follow-up with 381 reused tokens, the 16K extraction and the valid image. Both returned HTTP 400 for the malformed image, recovered on the next request, and passed the tool call and result follow-up. On an abbreviated Japanese input, the causal control reached its 192-token cap, while managed MTP1 stopped normally after 80 tokens.
- The earlier Blackwell managed launch verified both GGUF shards, prepared the runtime pack under a Japanese path and switched between Qwen3.6 and Qwen4 in Playwright. The earlier Radeon Playwright launch used an already installed model. These reports also record resume, deletion, unload, and invalid image recovery checks performed in their respective environments.
- The UI model-download fixture passed 196 checks and the thinking-controls fixture passed 135 checks. They cover Qwen4 catalogue eligibility, hiding the picker entry until the model is ready, and the reasoning controls.
- The previous branch head passed Windows and Linux host tests and the Windows package dry run. The current distribution candidates still need a product-entry-point check covering clean installation, update of a previously working profile, launch of the existing model, Qwen4 download with preparation and image support, switching, unload and deletion. [Host tests](https://github.com/kbc20f11/TinyStrata/actions/runs/47324060833) · [Package dry run](https://github.com/kbc20f11/TinyStrata/actions/runs/47324060860)
