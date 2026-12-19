# Intel Arc B390 input chunks and application-default v3

Measured on an Intel Arc B390, driver 32.0.101.9261, Intel(R) Core(TM) Ultra X7 358H, 31.55 GiB usable UMA and Windows-11-10.0.26300-SP0. The laptop ran on AC with the B390 benchmark power plan.

Qwen4 completed four starts on [`7e2c6535`](https://github.com/kbc20f11/TinyStrata/commit/7e2c653509912c658f3c2337b2d587cb78487a97). The other five models ran on [`6c035133`](https://github.com/kbc20f11/TinyStrata/commit/6c035133afe14dde4c3422bfbd048645b787dc11). The latter changes affected the separate Intel engines and left the Qwen4 binary, launcher and benchmark inputs unchanged. The first cohort was stopped during Qwen 3.6 start four to investigate expert projections. The earlier Qwen 3.6 and Clover attempts are excluded from the table.

## Standard v3

Each model used four cold starts, automatic KV and automatic input chunks. Each start included a warm-up, six short generation requests and the 4K and 16K input cases. The five image-capable profiles also ran the v3 image workload. The image encoder stayed resident and the per-model Windows memory reserve remained unchanged. Qwen4 used its standard v3 extension.

Rates pool actual uncached input or accepted output tokens over the corresponding native times. Times are medians in seconds. All 192 bounded text requests hit the protocol output limit. The separate extraction runs below check completed answers.

| Model | Chunk | Allocated KV range | MTP | Short output tok/s | 4K input tok/s | 4K output tok/s | 16K input tok/s | 16K output tok/s | 16K elapsed s | Image first / elapsed s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4 | 4,096 | 192,512 | 1 | 28.93 | 637.81 | 29.00 | 667.59 | 28.61 | 25.73 | 4.24 / 13.72 |
| Qwen 3.6 | 4,096 | 92,160–94,208 | 3 | 34.99 | 734.44 | 39.49 | 622.77 | 32.24 | 27.13 | 5.47 / 101.81 |
| Tiel Coder | 4,096 | 102,400–110,592 | 3 | 28.54 | 739.17 | 31.23 | 617.22 | 29.12 | 27.83 | 6.40 / 26.07 |
| Gemma 4 | 2,048 | 96,256–98,304 | 3 | 22.68 | 682.26 | 21.58 | 607.48 | 16.02 | 28.84 | 4.62 / 52.12 |
| LFM 2.5 | 2,048 | 131,072 | 0 | 28.39 | 1055.44 | 26.18 | 756.35 | 19.50 | 23.38 | n/a |
| Clover | 2,048 | 120,832–129,024 | 0 | 21.56 | 303.70 | 21.15 | 281.12 | 19.96 | 60.29 | 8.38 / 34.65 |

| Model | Individual 16K input rates, tok/s | Output tokens per short / 4K / 16K request (median) |
| --- | --- | ---: |
| Qwen4 | 677.73, 658.87, 672.12, 661.97 | 128 / 32 / 32 |
| Qwen 3.6 | 627.78, 604.89, 631.48, 627.66 | 128 / 32 / 32 |
| Tiel Coder | 610.47, 630.56, 614.09, 614.15 | 128 / 32 / 32 |
| Gemma 4 | 583.70, 617.94, 613.78, 615.81 | 128 / 32 / 32 |
| LFM 2.5 | 757.08, 762.43, 755.33, 750.64 | 128 / 32 / 32 |
| Clover | 292.98, 265.02, 267.14, 303.12 | 128 / 32 / 32 |

| Model | KV format | Short elapsed s | 4K elapsed s | Text cases at output limit | 16K drafts accepted / offered |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen4 | int8 | 5.31 | 7.54 | 32 / 32 | 56 / 72 |
| Qwen 3.6 | int8 | 4.11 | 6.37 | 32 / 32 | 80 / 120 |
| Tiel Coder | int8 | 5.74 | 6.59 | 32 / 32 | 76 / 140 |
| Gemma 4 | int8 | 6.37 | 7.52 | 32 / 32 | 80 / 144 |
| LFM 2.5 | int8 | 5.10 | 5.13 | 32 / 32 | n/a |
| Clover | int8 | 6.25 | 15.14 | 32 / 32 | n/a |

All 24 starts unloaded normally and left the source profiles unchanged. The desktop-only Qwen4 overrides were excluded from v3.

Against the [earlier Qwen4 run on the same day](intel-arc-b390-qwen4-prefill-20261219.md), 16K input rose from 599.76 to 667.59 tok/s (+11.3%). Generation was 28.72 and 28.61 tok/s, respectively. Median completion fell from 28.49 to 25.73 seconds. Available context dropped from 262,144 to 192,512 tokens.

At 2,048, Clover completed a full four-start v3 comparison before and after the expert changes. From `7e2c653` to `6c03513`, 4K input increased from 229.92 to 303.70 tok/s. At 16K, input increased from 218.62 to 281.12 tok/s (+28.6%), output moved from 19.76 to 19.96 tok/s and median elapsed time fell from 76.66 to 60.29 seconds. Both builds gave the same image answer.

### Image answers

The standard image asks for text, colors, labels and layout. The separate blue-circle check in the screening exercises a simpler task. Comparing the actual v3 answers with the [November B390 results](intel-arc-b390-20261129.md) and the earlier Qwen4 run on December 19 showed the following.

- Qwen4 and Gemma reproduced their earlier answers, including the correct heading, shapes and labels. Clover also read all three shapes and the heading correctly. Its response used 562 tokens versus 509 in November, with median elapsed time of 34.65 versus 36.09 seconds.
- Qwen 3.6 and Tiel reproduced their earlier heading errors, reading “First CTA” and “FRIDAY VISION MODEL” respectively. Their responses used 3,271 and 653 tokens, unchanged from the archived tests. Passing the color check does not establish reliable text recognition.

## Initial chunk screening before expert optimizations

The engine allocates the image encoder first. It ranks the remaining choices using measurements on this B390 and checks the current budget after loading weights. With automatic context it aims for at least 65,536 tokens, using 1,024 if no size meets the target. An explicit context limit replaces that target. If images pause because of memory pressure, that load uses 1,024 even if the saved size is larger. A text-only model such as LFM follows its normal ranking.

The following separate screening used fresh 4,096 and 16,384 token inputs, temperature zero and seed 1234. The task was to return four approved values as JSON while excluding an obsolete record. Each vision-capable model also identified a blue circle. This table predates the expert trials below and uses the corrected Clover projection layout. Gemma 2,048 and 4,096 include a repeat in reverse order. LFM includes a second Japanese retrieval task because its mandatory reasoning significantly changed the completion times. A pair is one 4K and one 16K request. The pooled input rate weights by native prompt time.

| Model | Chunk | 4K input tok/s | 16K input tok/s | Pooled input tok/s | 16K output tok/s | Mean seconds per pair | KV tokens | Auto priority |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen4 | 1,024 | 544.86 | 591.50 | 581.55 | 31.82 | 39.81 | 262,144 |  |
| Qwen4 | 2,048 | 554.71 | 603.34 | 592.95 | 31.60 | 39.57 | 241,664 |  |
| Qwen4 | 4,096 | 593.29 | 696.32 | 672.95 | 31.81 | 35.12 | 192,512 | First |
| Qwen 3.6 | 1,024 | 316.19 | 273.09 | 280.74 | 42.05 | 76.04 | 251,904 |  |
| Qwen 3.6 | 2,048 | 505.37 | 454.67 | 463.98 | 40.59 | 47.30 | 194,560 |  |
| Qwen 3.6 | 4,096 | 632.65 | 555.92 | 569.74 | 42.72 | 39.02 | 122,880 | First |
| Tiel Coder | 1,024 | 258.43 | 233.50 | 238.09 | 39.27 | 89.66 | 262,144 |  |
| Tiel Coder | 2,048 | 522.46 | 478.36 | 486.58 | 39.31 | 45.81 | 202,752 |  |
| Tiel Coder | 4,096 | 611.28 | 576.14 | 582.84 | 38.36 | 38.77 | 131,072 | First |
| Gemma 4 | 1,024 | 577.71 | 573.55 | 574.37 | 24.02 | 41.41 | 184,320 |  |
| Gemma 4 | 2,048 | 640.45 | 616.98 | 621.54 | 23.38 | 38.83 | 137,216–139,264 | First |
| Gemma 4 | 4,096 | 672.46 | 601.08 | 614.12 | 23.82 | 39.16 | 69,632 |  |
| LFM 2.5 | 1,024 | 773.66 | 622.93 | 648.19 | 18.61 | 126.96 | 131,072 |  |
| LFM 2.5 | 2,048 | 970.90 | 759.72 | 794.27 | 18.63 | 119.41 | 131,072 | First |
| LFM 2.5 | 4,096 | 1140.17 | 839.60 | 886.33 | 18.57 | 125.34 | 131,072 |  |
| Clover | 1,024 | 243.23 | 240.40 | 240.96 | 19.59 | 91.06 | 131,072 |  |
| Clover | 2,048 | 206.89 | 205.78 | 206.00 | 19.79 | 105.48 | 131,072 | First |
| Clover | 4,096 | 210.81 | 202.83 | 204.38 | 19.65 | 106.48 | 102,400 |  |

The preference for 2,048 applies when its pooled rate and the 4,096 rate differ by less than 5%. The profile also considers whether the answer is correct and how long it takes to finish.

- Qwen4 at 2,048 included the explicitly excluded record in its 4K JSON. The four approved values were correct. The automatic order prefers 4,096, then 1,024. Both passed the two extraction prompts. The 2,048 option remains available manually.
- Qwen 3.6 and Tiel Coder benefited from 4,096 at both lengths. Tiel changed the key name and formatting while retaining the four requested values.
- Gemma kept about twice the KV capacity at 2,048 for similar pooled input throughput.
- LFM produced 4,159, 4,060 and 4,419 output tokens over the four completed requests at 1,024, 2,048 and 4,096 respectively. Wall time totaled 253.92, 238.82 and 250.69 seconds. An initial 512-token output cap ended during reasoning and was excluded. The completed runs used a 3,072-token cap and the same thinking policy.
- Clover initially reached 618.10 tok/s at 16K with 4,096 but omitted the checkpoint ID in the 4K response at all three sizes. Changing attention alone did not fix it. This screening build retained the original 512-row internal grouping for the dense and expert projections with direct weight unpacking. The prompt chunk and attention window still use the selected size. All three sizes then returned all four fields and passed the image test. The 2,048 and 4,096 results were close, so Auto prefers 2,048. The separate 1,024 measurement was faster than both.

## Completed 16K extraction before expert optimizations

The comparison below uses the same English task and model settings in each pair. Qwen4 uses the prior oneMKL control. The other controls used the previous desktop installation. This screen checks the final answers in addition to the bounded throughput tests. Timing and token counts vary with the prompt.

| Model | Prior / selected chunk | Input tok/s | Output tok/s | Generated tokens | Seconds to completion |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4 | 1,024 / 4,096 | 584.38 / 696.32 | 31.42 / 31.81 | 71 / 71 | 30.35 / 25.82 |
| Qwen 3.6 | 2,048 / 4,096 | 427.79 / 555.92 | 41.63 / 42.72 | 66 / 66 | 39.94 / 31.08 |
| Tiel Coder | 2,048 / 4,096 | 473.66 / 576.14 | 38.42 / 38.36 | 71 / 72 | 36.50 / 30.38 |
| Gemma 4 | 512 / 2,048 | 409.12 / 613.52 | 23.65 / 23.61 | 70 / 70 | 43.19 / 29.84 |
| LFM 2.5 | 512 / 2,048 | 446.14 / 758.45 | 18.68 / 18.58 | 1050 / 1012 | 93.00 / 76.12 |
| Clover | 512 / 2,048 | 94.64 / 205.78 | 18.42 / 19.79 | 66 / 66 | 176.76 / 83.02 |

## Expert projections on the other models

These separate B390 trials kept the same oneMKL FP16 inputs and FP32 outputs. The control used the new chunk sizes before the expert changes. Qwen 3.6 and Tiel used a second control run to check laptop variability. Each number in this table is a single completed request. The 16K generation, output count and completion columns refer to the last trial. The extraction text was compared with the control at both lengths, including the excluded value. The color check ran on all four image-capable models.

| Model | Chunk | Control 16K input | First trial 16K input | Second trial 16K input | 16K output | Generated | 16K seconds, control / second trial |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen 3.6 | 4,096 | 585.01 | 601.12 | 609.60 | 41.53 | 66 | 29.64 / 28.52 |
| Tiel Coder | 4,096 | 557.18 | 598.54 | 610.93 | 37.56 | 72 | 31.39 / 28.79 |
| Clover | 2,048 | 205.78 | 264.81 | 306.63 | 19.58 | 66 | 83.02 / 56.85 |
| Gemma 4 | 2,048 | 613.52 | 615.01 | 559.87 | 23.65 | 70 | 29.84 / 32.41 |
| LFM 2.5 | 2,048 | 758.45 | 760.31 | 584.97 | 18.62 | 1012 | 76.12 / 82.40 |

All rates are in tok/s. The first trial batched weight unpack and activation transfers for up to four consecutive nonempty experts on Qwen 3.6 and Tiel. Clover reused decoded weights across 512-row segments, preserving each matrix shape. The second trial added parallel routing and a single count readback per layer. Each expert retained its original token order. Both trials used the existing device scratch buffers.

For Gemma and LFM, the first trial reused routing counts. LFM also shared the gathered gate and up inputs. The second trial batched adjacent weights instead. The second trial made both workloads slower. Testing parallel routing alone gave 595.70 tok/s at 16K for Gemma and 771.43 for LFM. LFM finished the 16K answer in 75.61 s versus 76.12 s on the control, a 0.7% difference in one run. Neither model showed a clear end-to-end benefit, so both retain their earlier expert implementations.

The accepted paths below also kept all four values and the correct image answer across the changed chunk sizes. Clover was fastest at 2,048 with the new projections. Qwen 3.6 and Tiel still favor 4,096.

| Model | Chunk | 4K input tok/s | 16K input tok/s | 16K output tok/s | 16K completion s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen 3.6 | 2,048 | 585.16 | 514.38 | 42.21 | 33.48 |
| Qwen 3.6 | 4,096 | 672.49 | 609.60 | 41.53 | 28.52 |
| Tiel Coder | 2,048 | 629.04 | 562.37 | 40.29 | 30.94 |
| Tiel Coder | 4,096 | 681.91 | 610.93 | 37.56 | 28.79 |
| Clover | 1,024 | 293.15 | 278.75 | 19.70 | 62.17 |
| Clover | 2,048 | 322.59 | 306.63 | 19.58 | 56.85 |
| Clover | 4,096 | 309.09 | 287.66 | 19.62 | 60.38 |

## Qwen4 expert and dense matrix checks

The [original 1,024-token investigation](intel-arc-b390-qwen4-prefill-20261219.md) compared the three expert paths before oneMKL was enabled. The [chunk-control build](https://github.com/kbc20f11/TinyStrata/commit/7e2c653509912c658f3c2337b2d587cb78487a97) already loads oneMKL 2026.2.0. The following checks used that same executable with GPU Vision, all 10,240 resident experts, INT8 KV, MTP1 and the English extraction case. Each API process used a private profile. Speed tests ran without kernel or phase profiling and without KV reuse. Repeated rates pool tokens over native time. Elapsed time is the mean over completed 16K answers.

| Chunk | Matrix implementation | PF_XMX | Samples per length | 4K input tok/s | 16K input tok/s | 16K output tok/s | 16K elapsed s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | oneMKL | 0 | 1 | 302.14 | 352.32 | 31.81 | 48.78 |
| 1,024 | oneMKL | 1 | 1 | 394.68 | 457.68 | 31.61 | 38.10 |
| 1,024 | oneMKL | 2 | 1 | 544.86 | 591.50 | 31.82 | 29.99 |
| 4,096 | oneMKL | 0 | 1 | 524.57 | 690.39 | 31.43 | 26.03 |
| 4,096 | oneMKL | 1 | 3 | 599.97 | 713.91 | 30.72 | 25.32 |
| 4,096 | oneMKL | 2 | 3 | 609.74 | 694.64 | 31.08 | 25.92 |
| 4,096 | STRATA_DENSE_XMX=1 | 2 | 1 | 447.59 | 469.09 | 31.19 | 37.24 |

All 16K answers contained only the four approved values (71 tokens). With a 4,096-token chunk, the per-expert path (0) and the dense XMX override each included the obsolete ID in the 4K answer (86 tokens). Grouped FP16 (1) saved 0.60 seconds on the 16K task but took 0.13 seconds longer at 4K and used 2,012 MiB of prompt workspace versus 1,872 MiB with fusion (2). The default remains 2. The three samples for modes 1 and 2 at 4,096 cover two launches per mode with the order reversed on the second pass.

In a separate 16K kernel trace at 4,096 with mode 2, the prompt queue spanned 31.93 s after removing warm-up. Fused grouped expert launches accounted for 7.65 s (23.9%). The profiler recorded 2.43 s in FP16 GEMM regions and 1.63 s in BF16 GEMM regions. No independent dense XMX launch appeared. Mode 2 delegates groups averaging at least 200 routed rows per expert to the unpacked path. The profiler changes timings, so these shares describe the trace only.

With phase timing also enabled, dequantization took 2.57 s, gate/up 8.54 s, down 4.69 s, QSA attention 3.24 s and host grouping 3.74 s. The timer reported no separate wait-copy interval. These phases include synchronization and overlap with the kernel measurements. The workloads and quantization differ from external Linux runs, so the measurements cannot isolate the effect of Windows or clock frequency.

## Reproducibility

Local Windows builds used IntelLLVM 2026.2.0, the PTL-H AOT target and oneMKL. Each result passed the v3 source, engine, capacity and profile checks.

| Model | Native executable SHA-256 | Local result JSON SHA-256 |
| --- | --- | --- |
| Qwen4 | `ea06f85b10fdcff75f59b6648bf5072681554a4e8a7bb6208ce946fadb9b36db` | `2105bb1be552b3207059e22f2d8ae45ff48b628a6be354c63d7a1d4e33cb3451` |
| Qwen 3.6 | `373aaa91d8826223293fe62a87a078afabf95d6e410dd87f8d03793aed80535f` | `c32f1313d132d720a9155c8e134f1c68176e46f7bdb2bbd98634571b80257a99` |
| Tiel Coder | `373aaa91d8826223293fe62a87a078afabf95d6e410dd87f8d03793aed80535f` | `af307fdc6ddf08990a5445d788d60ebe4ff41d2f3b95b30d0c3b8b8470039119` |
| Gemma 4 | `37d7a075e182f22c7da8ce15a3301c2086f3188600d816a844a65b100e1d2e44` | `7cda2c811e6ef67fa1d16e6cfa7380c43814442e4ff769dab2de740a5df4d121` |
| LFM 2.5 | `b32dd91795b10d93867c7c0ed4074e1f567843bddf948ab9eaafef188ff04b2f` | `3224ca03add6cfb051c853daf530ed437d6d8a0846021b25299b18a35ed8342d` |
| Clover | `373aaa91d8826223293fe62a87a078afabf95d6e410dd87f8d03793aed80535f` | `8292fbdb43d0b85e88df105399700dee4a1051e2be84570d53814e10ead4b7a8` |
