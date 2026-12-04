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

The three verifier tuning rows originally reported here were invalid. The benchmark launcher removes inherited tuning variables, so those settings never reached the engine. The draft-head variants above used the managed profile's environment and were active.

The follow-up used four fresh starts each for depth 0 and the shortlisted Q4 depth 1 arm. With GPU Vision resident, generation increased from **91.17 to 117.91 tok/s (+29.3%)**. All 24 sampled generation requests matched depth 0 token for token. The selected arm accepted 1,272 of 1,776 drafts (71.6%), with 13.29 ms in target verification and 1.15 ms in drafting per window. The actual 1.71 tokens committed per window would require about 12.19 ms per window to reach 140 tok/s. The measured wall time was about 14.47 ms per window.

The selected arm also matched depth 0 on a Japanese recovery-ticket exchange, a greedy 16K extraction, and a handover-form image. The 16K retest specified JSON strings and checked the budget with its currency code. The 16K and image cases offered zero drafts and completed with the same stop reason as the baseline.

The depth-1 verifier already groups target rows that route to the same Expert. Basalt's draft scheduling and its 2,560-wide LM head kernel were reviewed. The scheduling change leaves the target math cost in place, and the head kernel would require a separate 2,048-wide implementation for this model. [Basalt snapshot](https://github.com/jesdga95/basalt/tree/59183ab50d5614fcc93497a2f79a9947c10e573e)

## CUDA Expert routing follow-up

The CUDA router from MoMoE computes the same top-eight Expert IDs and renormalized weights. It is enabled for this Qwen4 geometry when the managed runtime starts depth 1. That configuration also batches the routing work for the two verifier rows using Strata's existing route window. [MoMoE CUDA router](https://github.com/aflin/momoe/commit/65a149e3b1972d3e76e3607fe250015e0b797413)

| Screening arm | Generation tok/s | Verify ms/window | Fixed-seed token parity |
|---|---:|---:|---:|
| Existing route, first start | 118.20 | 13.30 | Reference |
| Fast CUDA router alone | 125.50 | 12.39 | 6/6 |
| Batched routing alone | 125.30 | 12.42 | 6/6 |
| Both routing changes, two starts | 130.30–130.60 | 11.86–11.92 | 12/12 |
| Basalt-inspired QSA K/V Tensor Core projection | 111.85 | 13.68 | 0/6 |

The model hash, Q4 draft head, seed, temperature, INT8 KV, GPU image encoder, and Expert placement were held constant within the comparisons. A focused GPU comparison also returned identical Expert IDs and weights for 1, 2, 3, 4, 8, and 8,192 rows, including ties and nonfinite logits. The Basalt-inspired projection ran on the 512-wide QSA K/V weights. The separate GDN z experiment did not record a candidate launch. [Basalt projection changes](https://github.com/jesdga95/basalt/commit/9b716a9e77b189029ca773b54aae22b2e108901f)

A separate trial tested a narrower launch for the current Q8_0 hyper-connection down-projection. That single-start diagnostic increased the median from 131.25 to 132.65 tok/s with six matching sequences. It needs repeated measurements. The upstream draft PR optimizes the BF16 reader, while this Qwen4 model loads the Q8_0 route. Repacking the Q6_K target head used 397.9 MiB more VRAM and yielded 130.40 tok/s in the same screening group. [Strata HC PR](https://github.com/Niko1221/Strata/pull/7709)

Basalt added a 2,048-wide build of its fused HC reader during this comparison. Its RTX 5090 MTP results changed from 347 to 357 tok/s in conversation, 496 to 523 in structured output, and 303 to 306 in prose. Its kernel expects planar HC8 weights and Blackwell-specific TMA. A TinyStrata evaluation would need a byte-preserving conversion of the existing GGUF Q8_0 weights, per-device setup, and parity for the current activation and q8_1 writer before a speed comparison. [Basalt HC source](https://github.com/jesdga95/basalt/commit/14ce5c122c) · [Basalt RTX 5090 results](https://github.com/jesdga95/basalt/commit/4dbca9ceb6e9578f4a7b2d20bc2d9c5a25036694)

### Managed path comparison

Four matched pairs of fresh starts used the same native binary, `1223ed5f1ff0fb79c1afd5a81674a89474739f602a3b0daf72c2ea3507d4aa2a`, and the six canonical v3 generation workloads. Run order was balanced and every request used seed 1234. Controls explicitly disabled both routing switches in the profile. The optimized runs resolved both switches through the normal managed path. Each table rate is the median of the four per-start medians.

| Depth 1 | Generation tok/s | Verify / draft, ms per window | Drafts accepted |
|---|---:|---:|---:|
| Existing routing | 117.67 | 13.32 / 1.15 | 1,272 / 1,776 |
| Fast CUDA router and batched routing | 130.50 | 11.93 / 1.15 | 1,272 / 1,776 |

Generation increased by **10.9%**. The four paired gains ranged from 10.3% to 11.4%, with equal token IDs and stop reasons on all 24 matched requests. The Japanese recovery-ticket exchange reused the expected cached prefix. The greedy 16K extraction matched the source values, and the handover-form response matched the original location, temperature, threshold, owner, time, log ID, and required action. All four workflow outputs matched both the previous depth-1 routing path and the causal path. The long and image requests offered no draft tokens.

## Q6_K output head follow-up

The installed RTX PRO 4000 Blackwell SFF had 70 streaming multiprocessors. Its Qwen4 Q6_K output head uses the existing one-output-row-per-warp interleaved layout when the verifier evaluates two rows. The specialization covers the native Qwen4 Lite head with 248,320 vocabulary rows and the Blackwell dispatch class below 80 SMs. The GGUF head and the existing activation scratch allocation are used as supplied.

Four fresh matched pairs used the same binary, `560a7717120b012659f0c1dc9d31bac1b9f6484c654ca047ff994fd6a08ec250`, and six canonical sampled generation workloads per start. Seed, model, INT8 KV, GPU image encoder, Q4 draft head and all 10,240 resident Experts matched. The control set `STRATA_Q4_HEAD_INTERLEAVED` to `"0"` in the profile, and the optimized arm used the runtime default. Dispatch logs confirmed the ordinary and interleaved paths reached the real 2,048 by 248,320 Q6_K head.

| MTP depth 1 | Generation tok/s | Verify ms/window | Drafts accepted |
|---|---:|---:|---:|
| Existing Q6_K head layout | 131.65 | 11.80 | 1,272 / 1,776 |
| Interleaved Q6_K head | 134.27 | 11.56 | 1,272 / 1,776 |

The median of the per-start medians increased by **1.99%**. The matched increases ranged from 1.43% to 2.48%. All 24 token sequences and stop reasons matched. The Japanese follow-up reused the prefix, and the 16K extraction and handover-form image matched their source values. All four workflows matched the prior MTP path and the causal path token for token. The long text and image used causal generation.

The screening trials below used fresh starts within each comparison. Their run rates are diagnostics.

| Candidate | Control tok/s | Trial tok/s | Observation |
|---|---:|---:|---|
| Single-kernel Q8_0 HC, 70 cooperating blocks | 132.20 | 120.85 | CUDA Graph probe passed and the width-two path ran |
| Single-kernel Q8_0 HC, 140 cooperating blocks | 131.45 | 126.05 | Increased occupancy recovered part of the cost |
| Q8_0 HC intermediates prepared once per up stage | 134.20–134.80 | 134.70 | Within the bracket with the interleaved head enabled |
| Qwen4 shortlist with 65,536 draft IDs | 132.95–133.80 | 129.75 | 302/460 drafts accepted (65.7%) |
| Qwen4 shortlist with 32,768 draft IDs | 132.95–133.80 | 128.15 | 288/474 drafts accepted (60.8%) |

The cooperative trials combined TinyStrata's current arithmetic in one CUDA Graph node. Basalt's separate kernel also uses its own HC8 layout and tensor memory access. The compact lists were generated from independent multilingual text and public code. The 106,299-ID control accepted 318 of 444 drafts (71.6%) in those starts. Fixed-seed target output matched in every screening arm above. [Basalt HC source](https://github.com/jesdga95/basalt/commit/14ce5c122cceed1240c31c38df6b945422909bf0) · [Basalt draft shortlist](https://github.com/jesdga95/basalt/pull/1271)

## GDN verifier follow-up

These development screens use the interleaved target head, INT8 KV, MTP depth 1, and the six canonical v3 generation requests at seed 1234. The GPU image encoder and all 10,240 Expert slots remained resident. Each candidate was timed against the same executable with its switch disabled or absent. The control range shows the medians of the first and last fresh starts in each screen.

| Candidate | Control tok/s | Trial tok/s | Fixed-seed token and stop-reason matches |
|---|---:|---:|---:|
| Q6_K GDN QKV and z projections in one launch | 133.85–135.05 | 133.15 | 6/6 |
| GDN convolution, gate and recurrence in one launch | 133.75–136.05 | 133.95 | 6/6 |
| Q8_0 output projection, two or four weight rows per block | 133.60–134.25 | 133.70 / 132.15 | 12/12 |
| Q6_K GDN z or QKV, two rows per warp | 134.80–138.00 | 136.50 / 136.15 | 12/12 |
| Q6_K GDN z or QKV, four rows per warp | 134.80–138.00 | 133.30 / 133.15 | 12/12 |
| Launch z before QKV | 132.50–133.85 | 134.75 | 6/6 |
| Run z inline, combine convolution with the gates, or do both | 132.50–133.85 | 132.65 / 133.75 / 131.25 | 18/18 |
| Programmatic dependent launch, one-stream variant | 132.50–133.85 | 132.65 | 6/6 |
| CUDA Expert mode 0, two starts | 132.70–133.40 | 124.30 / 123.45 | 12/12 |
| Launch z first, two repeat starts | 132.40–133.75 | 132.70 / 131.80 | 12/12 |
| Two rows per warp for both Q6_K GDN projections | 132.40–133.75 | 131.95 | 6/6 |
| QSA score kernel with one cell per lane | 132.40–133.75 | 131.30 | 6/6 |

Dispatch recorded the fused Q6_K launch for all 30 GDN layers and the fused convolution/recurrence for all 30 layers in their separate arms. It also recorded each Q8_0 variant in 40 verifier outputs, 30 GDN and 10 QSA. The two projection groups contain 976 MB of stored weights per verification window. Reading each weight once at the card's published 432 GB/s takes about 2.26 ms, close to their combined approximately 2.4 ms in the stage profile. This estimate uses the GGUF block sizes and the published bandwidth. [RTX PRO 4000 Blackwell SFF specifications](https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/rtx-pro-4000-sff/)

Both mode-0 starts ran separate Expert gate/up and SwiGLU launches across all 40 layers. The second requested the alternate fusion, which requires hidden width 2,560 and declined the 2,048-wide Qwen4. The default mode 8 ran its fused Expert path and kept its advantage throughout the screen.

The small initial gain from launching z first did not reproduce in either repeat. Across 33 fresh starts, all 114 candidate requests matched their controls' token IDs and stop reasons. Every start accepted 318 of 444 drafts. The comparison supports the previously validated 134.27 tok/s route. The 140 tok/s target remains open.

## Reproduction

Run the staged `qwen4-tools/prepare_qwen4_mtp.py` with `--gguf` pointing to the first managed shard and `--out` naming a new output directory. The helper uses the packaged Python and NumPy. Then start the ordinary Qwen4 API with a separate managed configuration and the CUDA build above. Set `TINYSTRATA_QWEN4_MTP_SAMPLE` to `1`, `STRATA_SPEC_COUPLED` to `1`, and `STRATA_SPEC_PROB` to `0` in the profile's `env` object for the sampled diagnostic, and pass `--mtp 1 --draft-model DIRECTORY`. Depths 2 and 3 use the same pack, and `--mtp 0` runs the comparison profile with drafting disabled.

To reproduce the shortlisted Q4 variant, put `draft_vocab.bin` in that directory and set `TINYSTRATA_QWEN4_MTP_HEAD_Q4` to the string `"1"` in the profile's `env` object. [Pinned Strata draft shortlist](https://github.com/Niko1221/Strata/blob/781d7d55abe30e99eb9394a8601f68536cf99f6c/terminal/data/draft_vocab.bin)

Use the same binary and set both `STRATA_Q4_ROUTER_FAST` and `STRATA_ROUTE_WIN` to the string `"0"` in the control profile for the routing comparison.

Depth 0 remains the ordinary default. This experiment has no real Ada, Radeon HIP, or RTX 3060 MTP coverage.
