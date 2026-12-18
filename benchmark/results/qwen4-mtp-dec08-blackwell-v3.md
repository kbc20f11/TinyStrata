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

## December 10 follow-up with long-text MTP

Measured the installed Windows CUDA engine on the same physical RTX PRO 4000 Blackwell SFF (24,467 MiB, driver 597.30) after [long-text MTP became the CUDA default](https://github.com/kbc20f11/TinyStrata/commit/9f6d166cd92d65ee3e8020bd66f1984d11c32382). The application-default v3 completed four independent API starts and all 36 requests. It used managed UD-IQ3_XXS with the updated draft pack, INT8 KV, 262,144 context tokens with KV growth, automatic prefill (`auto:4096`), MTP1 with a 32,768-position limit, and GPU Vision. All 10,240 experts stayed GPU-resident, including after the 16K prompt. No VRAM was reserved.

| Metric | December 8 installed v3 | December 10 installed v3 | Change |
| --- | ---: | ---: | ---: |
| Short generation, tok/s | 134.33 | 138.49 | +3.10% |
| 4K input, tok/s | 3,126.12 | 3,155.56 | +0.94% |
| 4K case generation, tok/s | 96.18 | 145.42 | +51.19% |
| 4K case completion, s | 1.674 | 1.539 | −8.02% |
| 16K input, tok/s | 3,135.63 | 3,177.35 | +1.33% |
| 16K case generation, tok/s | 94.06 | 135.82 | +44.41% |
| 16K case completion, s | 5.572 | 5.430 | −2.54% |
| Image first output / complete, s | 0.783 / 2.613 | 0.769 / 2.571 | −0.014 / −0.042 s |

Generation and input rates pool native token counts and times. Completion and image timings are client-wall medians. The exact 4,096- and 16,384-token prompts used zero cached tokens and accepted 56/68 and 52/72 drafts across the four runs. The December 8 long-input cases offered zero drafts. Short generation had the same 1,272/1,776 draft counts on both dates, and images offered zero drafts in both runs.

All 36 paired requests matched in visible text, reasoning, stop reason, and output token count. The timing prompts reached their fixed output caps. All four images identified the three expected colors and shapes and stopped naturally. Each worker unloaded normally.

The two runs used identical GGUF and workload hashes with different native binaries, including the vision encoder. The benchmark runner was [`ff4e606`](https://github.com/kbc20f11/TinyStrata/commit/ff4e6069ec210078f7bffd62016d26ddcfbbdce3). The Qwen4 executable SHA-256 was `ad8e310728707b19479b3376d724317bd89a2f9578b331c9d09a3d89d14bfe09`. The workload manifest and image hashes are listed above.

## 2026-12-13 CUDA INT8 QSA

[実装 e9e5855](https://github.com/kbc20f11/TinyStrata/commit/e9e58552181b4a2555d21e38454d1b0352327c62) を Windows の RTX PRO 4000 Blackwell SFF（24,467 MiB、597.30）で測定した。[Strata #9540](https://github.com/Niko1221/Strata/pull/9540) の行列配置を使い、従来の INT8 QSA と同じ分割係数・符号・除算を維持した。KV は INT8 のまま。入力処理の変更で、生成側の MTP 深度は変えていない。

### 標準 v3

通常の設定で独立に4回起動し、36件を測定した。UD-IQ3_XXS、最大コンテキスト262,144、実効チャンク8,192、テキスト MTP1（32,768位置まで）、GPU Vision。全起動で16K入力後も Expert は10,240個すべて GPU に常駐した。入力キャッシュの再利用は0。モデル、MTP、画像用重み、設問、シードは12月10日と共通で、エンジンと画像エンコーダーの実行ファイルは異なる。

| 指標 | 12月10日 | 12月13日 | 前回比 |
| --- | ---: | ---: | ---: |
| 短文生成（tok/s） | 138.49 | 134.23 | −3.08% |
| 4K入力（tok/s） | 3,155.56 | 3,176.86 | +0.67% |
| 4K入力後の生成（tok/s） | 145.42 | 143.27 | −1.48% |
| 4K完了（秒） | 1.539 | 1.521 | −1.19% |
| 16K入力（tok/s） | 3,177.35 | 3,199.36 | +0.69% |
| 16K入力後の生成（tok/s） | 135.82 | 134.10 | −1.27% |
| 16K完了（秒） | 5.430 | 5.359 | −1.32% |
| 画像の初出 / 完了（秒） | 0.769 / 2.571 | 0.780 / 2.617 | +0.011 / +0.046 秒 |

速度はトークン数の合計を処理時間の合計で割った値。初出と完了はクライアントで測った中央値。36件すべてで本文・思考・終了理由・出力トークン数が前回と一致した。テキストの速度試験は規定長で打ち切る。画像4件は3種類の色と図形がすべて正しく、自然終了した。全プロセスが正常にアンロードされた。

### 同日に旧版と新版を交互に測定

12月10日との比較で短文生成が低下したので、12月13日にデスクトップ更新前のエンジン（SHA-256 `13cfa21d889a0d540b47727beb432ed7ddf366be73c5a0088c4a6874c253b61f`）と新版を旧→新→新→旧の順で独立起動した。API、画像エンコーダー、モデル、設定を共通にして v3 の9件を各起動で再送した。両版とも標準測定と本文・思考・終了理由・出力数が一致し、再利用トークンは0。各版2起動の追加試験で、短文生成の低下は再現しなかった。

| 指標 | 更新前 | 更新後 | 変化 |
| --- | ---: | ---: | ---: |
| 短文生成（tok/s） | 133.40 | 134.40 | +0.75% |
| 4K入力（tok/s） | 3,048.53 | 3,137.50 | +2.92% |
| 16K入力（tok/s） | 3,033.51 | 3,158.97 | +4.14% |
| 16K完了（秒） | 5.656 | 5.455 | −0.201秒 |
| 画像完了（秒） | 2.659 | 2.635 | −0.024秒 |

### 設定を一つずつ変えた追加試験

同じ実行ファイルの `STRATA_PA_I8_TR=0`（従来）と `1`（新方式）を従来→新→新→従来の順で比較した。4K、16K、30,600トークン、画像の順に入力し、全条件で本文・思考・終了理由・出力数を照合した。4Kと16Kは最大192トークン、資料抽出は最大384トークン、温度は0に固定した。下表は各2回の平均で、標準 v3 とは別の測定。

| 入力 | 従来の入力速度（tok/s） | 新方式（tok/s） | 従来の完了時間（秒） | 新方式（秒） |
| --- | ---: | ---: | ---: | ---: |
| 4,096 | 3,048.55 | 3,034.69 | 1.99 | 2.03 |
| 16,384 | 3,086.87 | 3,143.50 | 5.93 | 5.84 |
| 30,600 | 3,013.81 | 3,068.28 | 10.83 | 10.66 |

131,072トークンは、初回に調査ビルドで新→従来、追試に最終ビルドで従来→新の順で測った。どちらも起動ごとにウォームアップした後、最初に同じ長文を入力した。全4回答で、旧情報を含む資料から確定した識別子・担当・金額・期限・支払条件・温度の6項目を正しく抽出し、本文も一致した。各回とも Expert 常駐数は10,240から9,204へ変化した。MTPの適用範囲を超えるためドラフトは0。

| 128Kの比較 | 従来の入力速度（tok/s） | 新方式（tok/s） | 従来の完了時間（秒） | 新方式（秒） |
| --- | ---: | ---: | ---: | ---: |
| 初回 | 2,869.42 | 3,004.82 | 46.92 | 44.85 |
| 追試 | 2,851.69 | 2,946.80 | 47.22 | 45.74 |

[Strata #9433](https://github.com/Niko1221/Strata/pull/9433) の CPU ワーカーを大容量 L3 側に限定する方式は採用しなかった。Ryzen 9 7945HX3D で15ワーカーから7ワーカーに絞ると、8K資料抽出時の生成が仮想16GBで126.41から112.83 tok/s、仮想12GBで101.53から84.84 tok/sに低下した。いずれも同じ24GBカードで事前にVRAMを確保した試験で、容量ごとに各条件2回。実機の別GPUでの測定は行っていない。

最終版 Qwen4 実行ファイルの SHA-256 は `07c4725eb28bac53b3e855435ecb40ea7b478a533e94a0b5102ae1fa8b3de126`。

## 2026-12-17 Qwen4 PLE

SSDから読むPLEのキャッシュを、使った領域から1,024行単位で確保するように変更した。最大行数と置換順は従来通り。効果は起動時のRAM使用量の削減で、キャッシュが埋まるほど差は小さくなる。

### 標準v3

Windows、RTX PRO 4000 Blackwell SFF 24GB、ドライバー597.30、Qwen4 UD-IQ3_XXS、INT8 KV、テキストMTP1、画像エンコーダーGPU常駐。4回の独立起動で36件を完走した。前回と全件で本文・思考・終了理由・出力トークン数が一致した。画像4件とも赤い正方形、青い円、緑の三角形と並び順を正しく回答した。エキスパートの常駐量は起動時と16K入力後でともに13.20 GiB。

| 測定日 | 生成（tok/s） | 4K入力（tok/s） | 16K入力（tok/s） | 画像初出 / 完了（秒） |
| --- | ---: | ---: | ---: | ---: |
| 12月13日 | 134.23 | 3,176.86 | 3,199.36 | 0.78 / 2.62 |
| 12月17日 | 136.43 | 3,172.00 | 3,218.92 | 0.78 / 2.61 |

### 同日にキャッシュの変更だけを比較

標準v3とは別にSM120用の新旧ビルドを旧・新・新・旧・新・旧・旧・新の順で起動。各回とも4K、16K、8K資料、画像の順で測定した。表はネイティブエンジンのワーキングセット（物理RAM）の各4回平均。

| 時点 | 従来（MiB） | 変更後（MiB） | 削減（MiB） |
| --- | ---: | ---: | ---: |
| 起動準備完了 | 16,436.49 | 16,372.42 | 64.07 |
| 4K入力後 | 16,442.99 | 16,381.49 | 61.50 |
| 16K入力後 | 16,444.48 | 16,384.33 | 60.15 |
| 8K資料と画像の処理後 | 16,459.50 | 16,400.85 | 58.65 |

4Kの平均入力速度は3,199.11から3,206.82 tok/s、16Kは3,257.15から3,255.72 tok/sで、安定した高速化は確認できなかった。各入力の回答は新旧で一致。資料の確定事項6項目と画像の図形3種は両版全回で正解した。今回のRAM差から長時間利用時の削減量や別のGPUでの性能は判断できない。

標準v3に使用したQwen4実行ファイルのSHA-256は `93aaee99cba26cae4c423d84245a6b51b4a17bc47ca9f0f68d9543b7df2b2b5f`。

## 2026-12-18 Qwen4 共通資料の再利用

Windows、RTX PRO 4000 Blackwell SFF 24 GB、ドライバー597.30、UD-IQ3_XXS、INT8 KV、テキストMTP1、GPU画像エンコーダー常駐。標準v3は追加のキャッシュを無効にした既定設定で測定した。

| 測定日 | 生成（tok/s） | 4K入力（tok/s） | 16K入力（tok/s） | 画像初出 / 完了（秒） |
| --- | ---: | ---: | ---: | ---: |
| 12月17日 | 136.43 | 3,172.00 | 3,218.92 | 0.78 / 2.61 |
| 12月18日 | 134.98 | 3,140.08 | 3,180.28 | 0.80 / 2.63 |

4回の独立起動で、起動直後と16K入力後の常駐エキスパートはともに13.20 GiB。前回と36件すべてで本文・思考・終了理由・出力トークン数が一致した。画像4件とも図形の色と並び順が正解だった。
Qwen4実行ファイルのSHA-256は `cec3a59ad8d5c76ee4731be3035510cfe6b69db1dad53ed51ef9848270a83143`。

### 同じ資料に短い質問を繰り返す場合

標準v3とは別に、同じSM120用バイナリで `STRATA_CACHE_SHORT_PREFIX` を未指定、1、1、未指定の順で切り替え、毎回エンジンを起動した。表は質問を送ってから最初の出力が届くまでの平均秒数。各条件で会話ごとに初回1件と続く5件を2回ずつ測定した。

| 質問の出し方 | 初回・既定 | 初回・有効 | 2問目以降・既定 | 2問目以降・有効 |
| --- | ---: | ---: | ---: | ---: |
| 同一のシステム指示と注文一覧、全1,567トークン | 0.725 | 0.955 | 0.748 | 0.346 |
| 同一の資料と確認応答を含む履歴、全4,655トークン | 1.758 | 1.993 | 1.795 | 0.383 |
| 2つの会話を交互に継続 | 0.780 | 1.031 | 0.373 | 0.383 |

最初の2条件では質問のたびに1,520または4,608トークンを再利用し、新たに読む部分が47トークンになった。交互に続ける会話では従来の履歴キャッシュでも同じ量を再利用できた。計96件とも注文番号・期日・金額が正解と一致した。質問ごとの再利用が見込める場合だけ使えるようにし、既定では無効とした。

### 見送った変更

密行列を入力処理時に再量子化するW8A8は、同一バイナリの無効・有効・有効・無効の順で比較した。日本語の長文5課題を、要求する項目の順序を変えて各5回、同じ順序の組ごとに照合した。回答の平均完了は6.45秒から6.04秒に短縮した。全項目が正しい回答は両方20/25件だったが、指定されたキーと値が一致した項目は110/115から109/115となった。変更後だけ指定のキーを省く例があり、標準エンジンには含めていない。

## 2026-12-18 Qwen4 VRAM不足時のMTP自動解除

Windows、RTX PRO 4000 Blackwell SFF 24 GB、ドライバー597.30、UD-IQ3_XXS、INT8 KV、MTP1指定、GPU画像エンコーダー常駐で確認した。

### VRAMを16 GiB追加で使用した試験

旧版では起動時に空きVRAMが足りずMTPを解除すると、最初の1トークンを生成した後に未初期化のドラフト用キャッシュに書き込もうとして異常終了した。64Kのままでも発生した。修正版はメモリ判定後の設定を使い、MTPを読み込まなかった場合はこの更新を省く。

- [実機回帰テスト](../../tests/qwen4-mtp-fallback.py)ではモデル起動前の空きが6,519 MiBだった。64Kで起動し、APIから128Kへ変更した。各起動のログとメトリクスでMTPの自動解除を確認し、それぞれ1トークン生成を5回連続で実行できた。各5回の途中でエンジンの再起動はなかった。
- 別に128K固定と自動256Kでも各5回完了した。両設定で続けて約8Kの資料から抽出した番号・担当・金額・期限・支払い条件・温度上限の6項目と、画像の3図形の色・形が正解と一致した。
- 物理VRAMは24 GBのままなので自動上限は256Kとなる。8 GB実機とRadeonでの低メモリ動作は未確認。

### 画像の一時停止を導入した後の確認（2026-12-18）

上記の異常終了対策は、画像を残してMTPが無効になる場合の記録。以後はCUDA・HIPの起動時に、VRAM不足でQwen4のMTPが自動解除された場合、画像エンコーダーを終了してモデルを一度だけ読み込み直す。画像の設定は変更しない。

同じRTX PRO 4000 Blackwell SFF 24 GBで、別プロセスが16 GiBまたは18 GiBを占有した状態で[実機回帰テスト](../../tests/qwen4-mtp-fallback.py)を実行した。起動前の空きはそれぞれ約6,679 MiBと4,682 MiB。どちらも64K起動と128Kへの変更時に一度ずつ再読み込みし、画像を停止してMTP1を維持した。各条件で1トークンの生成を5回、合計20回実行し、生成中の再起動はなかった。

16 GiB占有時には約8Kの資料から6項目を正しく抽出し、画像付き要求は理由を添えてHTTP 400を返した。占有解除後、同じ設定でモデルを読み込むと画像が復帰し、3図形の色と形を正しく回答した。これは起動と機能の確認であり、以下の標準v3の測定条件には含めていない。

### 画像を起動前に停止する場合の比較（2026-12-18）

同じ RTX PRO 4000 Blackwell SFF 24 GB で CUDA の別プロセスが 16 GiB を使用した状態を作った。Qwen4 UD-IQ3_XXS、INT8 KV、128K、MTP1、画像有効で、6303ddf と事前判定を加えた版を順に各5回、毎回 API プロセスから起動した。開始時の空きは変更前が 6,483～6,651 MiB、変更後が 6,634～6,728 MiB。OS のファイルキャッシュは消去していない。実際の 8 GB カードとは条件が異なる。

| 測定項目 | 変更前 | 事前判定あり |
| --- | ---: | ---: |
| 画像エンコーダーの読み込み回数 | 毎回1回 | 毎回0回 |
| 文章用エンジンの起動回数 | 毎回2回 | 毎回1回 |
| 起動からモデル準備完了まで | 21.41 秒 | 8.11 秒 |
| 準備後の約8K資料の回答時間 | 4.44 秒 | 5.05 秒 |
| 起動と回答の合計 | 26.00 秒 | 13.11 秒 |

時間はそれぞれの中央値。合計は各試行の起動時間と回答時間を足してから中央値を取った。両版とも全試行で MTP1 を維持し、資料中の番号・担当・金額・期限・支払い条件・温度上限が6項目とも一致した。画像付き要求は HTTP 400 で理由を返し、追加のモデル読み込みはなかった。

別に 15 GiB 使用時は両版とも画像を維持し、3図形の色と形が一致した。18 GiB 使用時は画像を外しても、事前判定ありの起動時にはドラフト層の判定時点で空きが 1.62 GiB しかなく、必要な約 2.54 GiB を下回り MTP0 になった。従来版は再起動時に MTP1 で動いた。各1回で、どちらも資料の6項目は一致した。空きは読み込み中にも変化し、画像を外しても MTP の維持は保証されない。

[実機回帰テスト](../../tests/qwen4-mtp-fallback.py)でも、16 GiB 占有時は MTP1、18 GiB 占有時は MTP0 で、64K 起動時と 128K への変更時にそれぞれ1回だけ起動した。各条件で1トークンの生成を5回ずつ行い、合計20回すべてで生成中の再起動はなかった。

他モデルの判定には同じしきい値を使っていない。Qwen3.6 と Tiel では、空き約 4,680～4,790 MiB で画像を事前に止めると起動は約35秒から約28秒になったが、GPU での Expert 処理に必要な作業領域が不足し、約8Kの資料の回答時間はそれぞれ 15.75 → 34.75 秒、14.70 → 31.09 秒になった。各1回の比較であり、この空き容量では従来の起動方法を維持した。Clover は空き 4,681 MiB で画像を省いても作業領域が 43 MiB 不足したため、空き 4,800 MiB 未満の Windows CUDA で画像を事前停止するときに限り、自動チャンクを 256 に縮める。空き 4,630 MiB で1回で起動し、資料の6項目は一致した。Inkling は空き約 4,840 MiB では画像を省いても KV が収まらず、両版とも起動できなかった。

### 通常の空き容量での標準v3

| 版 | 生成（tok/s） | 4K入力（tok/s） | 16K入力（tok/s） | 画像初出 / 完了（秒） |
| --- | ---: | ---: | ---: | ---: |
| 修正前（同日、前回測定） | 134.98 | 3,140.08 | 3,180.28 | 0.80 / 2.63 |
| 修正後（5847fde） | 131.58 | 3,055.06 | 3,086.56 | 0.81 / 2.68 |

修正後は独立した4回の起動でMTP1が有効になり、16K入力後もエキスパートは全量常駐（13.20 GiB）した。全36件の本文・思考・終了理由・出力トークン数が修正前と一致し、ドラフト採択も両版とも1,916件中1,380件だった。修正版CUDAエンジンのSHA-256は `9a2324d7cf9fd9b1e97764f2e9db776db3a6808a342a17889fe236809eb7be72`。

同じ時間帯に、保存したv3の9要求を旧版→修正版→修正版→旧版の順で独立起動して再生した。追加比較の結果は次の通り。GPU Visionを常駐させ、全36件でプロンプト再利用は0、本文・思考・終了理由が標準測定と一致した。

| 各2起動の合算 | 生成（tok/s） | 4K入力（tok/s） | 16K入力（tok/s） |
| --- | ---: | ---: | ---: |
| 修正前 | 131.91 | 3,061.51 | 3,108.89 |
| 修正後 | 130.39 | 3,042.07 | 3,094.65 |

この比較では生成が1.15%、4K入力が0.64%、16K入力が0.46%低かった。旧版も前回の標準測定を下回った。各2起動のため、差が継続するかは未確認。
