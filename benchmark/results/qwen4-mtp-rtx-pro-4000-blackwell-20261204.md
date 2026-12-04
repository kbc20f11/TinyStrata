# Qwen4 embedded MTP on RTX PRO 4000 Blackwell SFF

Windows 11, 24 GiB physical VRAM, CUDA 13.2.86. The target uses the same pinned Qwen4 35B-A3B UD-IQ3_XXS shards, INT8 KV, and 256K limit as the [managed Blackwell baseline](qwen4-rtx-pro-4000-blackwell-sff-20261204.md). The GPU Vision encoder stayed resident, and all 10,240 target Experts stayed resident across 16 starts. The MTP pack uses the model's own embedded layer and preserves its routed Expert Q4_K bytes.

## Depth comparison

Four fresh starts per depth with balanced order and the canonical v3 workload. This is an opt-in MTP diagnostic. The six generation requests per start use the normal sampled defaults, the same seed, and target exact-match verification. MTP depth is the maximum number of proposed tokens per verification window. The native engine SHA-256 was `75ddc01441367d1c7d42ddd005f6db2f9329fe621b036c6a3f8126306c879541`.

| Draft depth | Generation tok/s | 4K input tok/s | 16K input tok/s | Image first / complete, s | Drafts accepted | Verify / draft, ms per window |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 91.39 | 2,672.02 | 3,062.26 | 1.08 / 3.16 | — | 10.92 / 0.00 |
| 1 | 110.91 | 2,652.46 | 3,052.81 | 1.09 / 3.19 | 1,296 / 1,752 (74.0%) | 13.29 / 2.27 |
| 2 | 103.15 | 2,647.96 | 3,049.26 | 1.09 / 3.18 | 1,552 / 2,992 (51.9%) | 15.33 / 4.23 |
| 3 | 86.96 | 2,640.15 | 3,047.60 | 1.09 / 3.19 | 1,584 / 4,392 (36.1%) | 17.54 / 6.16 |

All 24 sampled generation requests at each MTP depth committed the same token sequence as depth 0 in their matched round. Depth 3 also matched depth 0 on four greedy requests in the initial diagnostic, including a 16K extraction and a 1,024-token continuation. Both arms returned the correct numeric budget in that extraction and omitted the currency code despite the request to copy the value exactly.

The prototype drafts within the first 2,048 positions of a text sequence. It uses causal generation for image requests and beyond that prefix, where the draft's dense attention no longer covers the model's sparse selection semantics. The 4K and 16K measurements therefore exercise the fallback. The target verifier still uses its usual model, output head, and attention.

## Draft head and verifier tuning

These single-start diagnostics use the six canonical generation requests with depth 1. The shortlisted head uses the 106,299-token `draft_vocab.bin` from the pinned Strata source. The Q4 option re-encodes only that draft head and leaves the full target head in its original format.

| Diagnostic | Generation tok/s | Verify / draft, ms per window |
|---|---:|---:|
| Shortlisted draft vocabulary | 114.90 | 13.25 / 1.44 |
| Shortlisted Q4 draft head | 119.92 | 13.07 / 1.13 |
| Q4 draft head with fused verifier activations | 118.09 | 13.26 / 1.16 |
| Q4 draft head with narrow INT8 Tensor Core projections | 117.55 | 13.33 / 1.15 |
| Q4 draft head with batched routing | 117.66 | 13.32 / 1.16 |

The follow-up used four fresh starts each for depth 0 and the shortlisted Q4 depth 1 arm. With GPU Vision resident, generation increased from **91.17 to 117.91 tok/s (+29.3%)**. All 24 sampled generation requests matched depth 0 token for token. The selected arm accepted 1,272 of 1,776 drafts (71.6%), with 13.29 ms in target verification and 1.15 ms in drafting per window. The actual 1.71 tokens committed per window would require about 12.19 ms per window to reach 140 tok/s. The measured wall time was about 14.47 ms per window.

The selected arm also matched depth 0 on a Japanese recovery-ticket exchange, a greedy 16K extraction, and a handover-form image. The 16K retest specified JSON strings and checked the budget with its currency code. The 16K and image cases offered zero drafts and completed with the same stop reason as the baseline.

The depth-1 verifier already groups target rows that route to the same Expert. Basalt's draft scheduling and its 2,560-wide LM head kernel were reviewed. The scheduling change leaves the target math cost in place, and the head kernel would require a separate 2,048-wide implementation for this model. [Basalt snapshot](https://github.com/jesdga95/basalt/tree/59183ab50d5614fcc93497a2f79a9947c10e573e)

## Reproduction

Run the staged `qwen4-tools/prepare_qwen4_mtp.py` with `--gguf` pointing to the first managed shard and `--out` naming a new output directory. The helper uses the packaged Python and NumPy. Then start the ordinary Qwen4 API with a separate managed configuration and the CUDA build above. Set `TINYSTRATA_QWEN4_MTP_SAMPLE=1`, `STRATA_SPEC_COUPLED=1`, and `STRATA_SPEC_PROB=0` for the sampled diagnostic, and pass `--mtp 1 --draft-model DIRECTORY`. Depths 2 and 3 use the same pack, and `--mtp 0` runs the comparison profile with drafting disabled.

To reproduce the shortlisted Q4 variant, put `draft_vocab.bin` in that directory and set `TINYSTRATA_QWEN4_MTP_HEAD_Q4` to the string `"1"` in the profile's `env` object. [Pinned Strata draft shortlist](https://github.com/Niko1221/Strata/blob/781d7d55abe30e99eb9394a8601f68536cf99f6c/terminal/data/draft_vocab.bin)

Depth 0 remains the ordinary default. This experiment has no real Ada, Radeon HIP, or RTX 3060 MTP coverage.
