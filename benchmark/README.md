# TinyStrata ベンチマーク規約

<a name="english"></a>
<a name="日本語"></a>
<a name="benchmark-charter"></a>

## ベンチマーク憲章

**標準ベンチでは、出荷時の既定設定でユーザーが実際に得る性能を測ります。** 標準 `tinystrata-bench-v3` は、モデル・バックエンド・ハードウェアごとにアプリと同じ初期プロファイルを作成し、KV、MTP、入力チャンク、サンプラー、テキストと画像の思考設定に使います。今後の既定値の変更も共通プロファイルを通じて v3 に反映します。これらの既定値はアプリ側で管理します。ベンチのワークロードはプロンプト・seed・テキスト計測の出力上限・同時実行数を定義します。v3 の画像リクエストでは `max_tokens` と思考の上書き指定を省略し、アプリの既定値に従います。手動調整や試験経路を使った値は診断結果として公開します。

計測前にエンジンが報告する実効 KV 形式を確認します。Qwen・Gemma・Clover・Tiel はテキスト測定中も GPU Vision を有効にし、規定の画像テストを実施します。LFM はテキスト専用です。結果には規約バージョン、KV の選択方針、入力の SHA-256 を残します。

Windows Intel のアプリ既定 v3 は **`--intel`** で測定します。モデル、対応する SYCL ランタイム、必要な画像プロジェクターを導入し、ソースフォルダーから実行します。計測前に通常のアプリでモデルをアンロードします。

```powershell
$python = "$env:LOCALAPPDATA\TinyStrata-Intel-work\runtime\.venv\Scripts\python.exe"
& $python .\benchmark\run.py --intel --model all --prepare-only
& $python .\benchmark\run.py --intel --model all
```

`qwen`・`gemma`・`lfm`・`clover`・`tiel` を個別に指定でき、`all` は5モデルすべてを選びます。既定の設定フォルダーは `%LOCALAPPDATA%\TinyStrata-Intel-work\runtime\.tinystrata\` です。別の導入先は `--config-dir`、結果の保存先は `--output` で指定します。

`--prepare-only` はモデルを読み込まず計画を書き出します。測定用の一時プロファイルでは、アプリと同じコンテキスト・チャンクの自動設定と、モデル別の KV・MTP・サンプラー・思考の既定値を使います。Qwen・Gemma・Clover・Tiel はテキスト測定中も GPU Vision を常駐させ、規定画像も測定します。LFM はテキスト専用です。

結果には **`tinystrata-bench-v3-intel`** と `kv_policy: application-default` を記録します。4起動を完了した結果が標準で、起動回数が異なる結果や未完了の結果は診断扱いです。実際のコンテキスト容量・KV・Attention 経路・作業領域のメモリ量を報告に含め、容量に収まらなかった課題も記録します。

従来のコンテキスト固定のテキスト専用診断は **`--intel-text`** で引き続き測定できます。`--model qwen` は `config-sycl.json`、`--model tiel` は `config-tiel-coder-sycl.json`、専用ランタイムを使う `--model gemma` / `lfm` / `clover` はそれぞれ `config-gemma4-sycl.json` / `config-lfm2-sycl.json` / `config-clover-sycl.json` を読みます。必要に応じて `--config-dir` で導入済み設定のフォルダーを指定してください。

```powershell
& $python .\benchmark\run.py --intel-text --model qwen --config-dir PATH_TO_CONFIG_DIRECTORY
& $python .\benchmark\run.py --intel-text --model tiel --config-dir PATH_TO_CONFIG_DIRECTORY
& $python .\benchmark\run.py --intel-text --model gemma --config-dir PATH_TO_CONFIG_DIRECTORY
& $python .\benchmark\run.py --intel-text --model lfm --config-dir PATH_TO_CONFIG_DIRECTORY
& $python .\benchmark\run.py --intel-text --model clover --config-dir PATH_TO_CONFIG_DIRECTORY
```

`PATH_TO_CONFIG_DIRECTORY` は、使用する設定フォルダーのパスに置き換えてください。

入力、シード（1234）、計測対象外のウォームアップ、4 回の独立起動、短文生成 3 課題を各 2 回、正確な 4K／16K 入力、キャッシュを再利用しない条件（`reused=0`）、計時範囲は固定 v1 と共通です。各モデルは固定 v1 のサンプラーを使い、追加モデルの Tiel だけは公式設定を使います。画像には未対応で、測定用のコンテキストを 32,768 に固定します。共有メモリ方式（UMA）では独立したエキスパートキャッシュを持ちません。このため `tinystrata-bench-v1-intel-text`、**`standard: false`** と記録し、標準 v1 の結果とは分けます。

- Qwen3.6 と Tiel は INT8 KV、MTP 3、チャンク 1,024、ドラフト 2,048 です。
- Gemma・LFM・Clover は INT8 KV、MTP 0 で、補助モデルと画像プロジェクターを使いません。チャンクの自動設定は Gemma・LFM が 512、Clover が 1,024 です。Clover は因果生成 D0 でドラフトなし、LFM は思考が必須です。

計測プログラムは元のプロファイルから解決したチャンクとネイティブエンジンの全引数を固定して記録します。モデルごとの機能を照合し、汎用・不明のプロファイルや別モデル向けのランタイムは拒否します。エンジンの `INFO` と起動時の `--serve` 引数を照合し、`INFO` にないチャンクは未報告として扱います。実行ファイルと配布物のハッシュ、バックエンド、プロファイルを記録し、保存済み設定は変更しません。以前の Qwen3.6・Tiel のチャンク 512 の測定は別の診断として残します。`--prepare-only` で確認できるのは計画までです。実機での品質・速度や配布の可否の確認には実測が必要です。

<a name="new-managed-models"></a>

## 管理対象モデルの追加

モデルを追加するPRには、正規のモデルIDを使った `benchmark/model-additions/<model-id>.json` を含めます。実GPUでの動作、出力品質、現行のベンチ結果に加え、FP8とINT8それぞれの生成・4K入力・16K入力の実測速度、品質判定、採用する既定値を記録します。比較の一部または全部を延期する承認がある場合は、メンテナーのコメントやPRレビューの直接リンクを `kv_deferral` に指定します。CIは記録の値と参照先を確認し、レビューで測定結果と延期の判断を確認します。[モデル追加チェックリスト](https://github.com/kbc20f11/TinyStrata/issues/30)

次の例の数値は、実際に測定した 1 秒あたりのトークン数に置き換えてください。各形式の品質判定は `pass` または `regression` とし、品質確認を通過した形式から既定値を選びます。参照先の報告には、使用した機材、ビルドとモデルの版、エンジンの実測値、確認した出力、条件をそろえたときの速度・メモリ・出力の違いを記載します。ビルドのみ確認した範囲や未検証の項目も明記してください。

```json
{
  "native_gpu": "benchmark/results/example-model.md",
  "output_quality": "benchmark/results/example-model.md",
  "benchmark": "benchmark/results/example-model.md",
  "kv_comparison": {
    "report": "benchmark/results/example-model.md",
    "hardware": "RTX PRO 4000 Blackwell SFF 24 GB",
    "fp8": {"generation_tok_s": 95, "prefill_4k_tok_s": 1200, "prefill_16k_tok_s": 900, "quality": "pass"},
    "int8": {"generation_tok_s": 90, "prefill_4k_tok_s": 1120, "prefill_16k_tok_s": 825, "quality": "pass"},
    "selected_default": "fp8"
  }
}
```

## 実行方法

既定は **`tinystrata-bench-v3`**（`kv_policy: application-default`）です。Qwen・Gemma・LFM・Clover・Tiel Coder を各4起動で計測します。現行の Clover は因果 D0・アプリ既定のKV・`STRATA_IQ_MT_MIN=1` を使い、共有 Qwen プロジェクターで画像を1,024〜4,096トークンに設定します。Tiel は専用の Ornith プロジェクターと、現行の既定 MTP 3 を使います。モデルファイルは `Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf` です。

旧 v2 の INT8 固定と当時の Clover 設定は `--protocol v2` で再現できます。4モデルで Clover をテキストのみで測る旧規約は `--protocol v1` を指定します。保存済み設定・`--intel-text`・Clover の診断モードには従来の v1 ラベルを使います。

Inkling 2 Mini は、導入済みの `config-inkling2.json` を使って `--model inkling` で個別に測定できます。**`tinystrata-bench-v3-inkling`** は同じ計時方法で、4起動、短文3件を各2回、正確な4K／16K入力、規定画像を測ります。現行の Inkling は投機生成なし、KV 自動選択が既定です。画像には CPU も使用できる内蔵エンコーダーを使います。結果には `standard: false` と `kv_policy: application-default` を記録します。旧 `tinystrata-bench-v2-inkling`（`kv_policy: engine-auto`）は `--protocol v2 --model inkling` で再現できます。計画の確認は `--prepare-only`、保存済み設定での計測は `--saved-profile --model inkling` を使います。

Qwen4 35B-A3B は、対応するCUDA GPUまたはWindows HIPのRDNA 4 GPU（`gfx1200`／`gfx1201`）で、導入済みの `config-qwen4.json` を指定元として `--model qwen4` で測定します。2つのGGUFと検証済みのパックが必要です。**`tinystrata-bench-v3-qwen4`** は通常プロファイルの設定で、APIを4回新規起動し、生成3課題を各2回、正確な4K／16K入力を測ります。実効 KV が INT8 であること、MTPの深さ、ドラフトの提案数と採用数を確認します。新規導入時はMTP1とGPU画像処理が有効で、標準の画像・テキスト課題の両方で画像エンコーダーを常駐させます。テキスト課題ではエンジンが報告する MTP の位置上限を確認します。CUDA と HIP の管理版で長文 MTP が有効なときは、設定したコンテキスト上限（最大 262,144）まで提案できます。提案時に参照するのは既定で直近 32,768 トークンです。32K 以降の動作は標準 v3 の測定範囲を超えるため、長文入力後の提案数と採択数を別途確認します。画像課題は因果生成で処理します。計画だけを確認するには `--prepare-only`、別の導入先を使うには `--config-dir` を指定します。

[RTX 3060でのInkling 2 Miniブランチ版の測定結果](results/inkling2-rtx3060-route-parity-20261125.md)

[RTX PRO 4000 Blackwell SFFでのQwen4の既定v3、投機生成後の索引復元と64K入力前後の比較](results/qwen4-blackwell-replay-20270102.md)

[RTX 4000 SFF Ada 20 GBでの全7モデルの既定v3とQwen3.6のExpert配置、会話継続、履歴編集の検証](results/rtx-4000-sff-ada-v3-20270102.md)

[RTX PRO 4000 Blackwell SFFでのQwen3.6の既定v3と全Expert常駐時の入力速度・CPU時間の比較](results/qwen36-blackwell-resident-20270102.md)

[RTX PRO 4000 Blackwell SFFでのGemma KVとInklingの容量別比較](results/rtx-pro-4000-blackwell-sff-20261128.md)

[RTX PRO 4000 Blackwell SFFでの全7モデルの既定設定によるv3測定](results/rtx-pro-4000-blackwell-sff-v3-20261205.md)

[RTX PRO 4000 Blackwell SFFでのQwen4のv3結果と26万トークン入力後の動作](results/qwen4-mtp-dec08-blackwell-v3.md#2026-12-22-qwen4-blackwell)

[RTX PRO 4000 Blackwell SFFでのQwen4のv3結果とVRAM不足時のMTP自動解除](results/qwen4-mtp-dec08-blackwell-v3.md#2026-12-18-qwen4-vram不足時のmtp自動解除)

[RTX PRO 4000 Blackwell SFFでのQwen4のv3結果と共通資料の再利用](results/qwen4-mtp-dec08-blackwell-v3.md#2026-12-18-qwen4-共通資料の再利用)

[RTX PRO 4000 Blackwell SFFでのQwen4のv3結果とPLEキャッシュのRAM使用量](results/qwen4-mtp-dec08-blackwell-v3.md#2026-12-17-qwen4-ple)

[RTX PRO 4000 Blackwell SFFでのQwen4入力処理のv3結果と128Kの比較](results/qwen4-mtp-dec08-blackwell-v3.md#2026-12-13-cuda-int8-qsa)

[RTX PRO 4000 Blackwell SFFでのQwen4長文MTP（32K）のv3結果](results/qwen4-mtp-dec08-blackwell-v3.md#december-10-follow-up-with-long-text-mtp)

[RTX PRO 4000 Blackwell SFFでのQwen4測定結果](results/qwen4-rtx-pro-4000-blackwell-sff-20261204.md)

[RTX 3060 12GB の全 7 モデルの v3 測定と長文・画像の確認（2026-12-20）](results/rtx-3060-12gb-v3-20261220.md)

[RTX 3060 12GB 全 7 モデルのドライバー設定別診断（2026-12-21）](results/rtx-3060-12gb-v3-20261220.md#2026年12月21日-ドライバー設定を変更した診断)

[RTX 3060 12GBでのQwen4入力処理のv3結果と新旧比較](results/qwen4-rtx3060-12gb-20261204.md#2026-12-13-cuda-int8-qsa)

[RTX 3060 12GBでのQwen4とQwen3.6の測定結果](results/qwen4-rtx3060-12gb-20261204.md)

[Radeon RX 9060 XT 16GBでのQwen4とQwen3.6の測定結果](results/qwen4-rx9060-xt-20261204.md)

[Qwen4のモデル追加に伴う検証記録](results/qwen4-merge-validation-20261204.md)

[BlackwellでのQwen4 MTP候補数別の比較](results/qwen4-mtp-rtx-pro-4000-blackwell-20261204.md)

測定するモデルを先にダウンロードし、普段の TinyStrata と API を終了します。次の例は、ソースからインストールした環境で 64 ビット PowerShell を使う場合です。

```powershell
$python = "$env:LOCALAPPDATA\TinyStrata-work\runtime\.venv\Scripts\python.exe"
& $python "$env:LOCALAPPDATA\TinyStrata\benchmark\run.py" --model all
```

CUDA・HIP の v3 では `--model all` の対象は Qwen3.6、Gemma、LFM、Clover、Tiel の 5 モデルです。**7 モデルすべてを測るには Qwen4 と Inkling も個別に指定します。**

Windows の UI 版 EXE から導入した場合、ベンチマーク用のソースを別途取得します。以下は既定のインストール先を使う例です。ソースのルートで、`requirements.txt` と `cmake/qwen4-requirements.txt` の依存関係を入れた Python 環境から実行します。インストール先を変更した場合は `$configDir` を実際の設定フォルダーに合わせてください。

```powershell
$configDir = "$env:LOCALAPPDATA\TinyStrata\TinyStrata\TinyStrata-work\runtime\.tinystrata"
foreach ($model in 'all', 'qwen4', 'inkling') {
    & python .\benchmark\run.py --config-dir $configDir --protocol v3 --model $model
    if ($LASTEXITCODE -ne 0) { throw "測定に失敗しました ($model)" }
}
```

各結果の `result.json` で `complete` が `true` になり、合計 7 モデルで各 4 回の起動・終了が記録されたことを確認します。Inkling は v3 拡張として記録されます。

ソースを取得したフォルダーでは、スクリプトのパスを `.\benchmark\run.py` に置き換えます。個別に測る場合は `--model qwen`、`--model gemma`、`--model lfm`、`--model clover`、`--model tiel` を使います。Clover の設定ファイルは `config-clover.json` です。既存のモデルと設定ファイルを使って計測専用 API を起動し、保存済みの設定は書き換えません。結果は `%LOCALAPPDATA%\TinyStrata-work\benchmarks\` に保存します。生成したログや結果は Git に含めません。

現在のアプリ設定で一度ずつ測る場合は、ソースを取得したフォルダーから次のコマンドを実行します。

```powershell
& $python .\benchmark\run.py --saved-profile --runs 1 --model all
```

Tiel も含む5モデルの保存済み native・温度・KV・CPU・Vision 設定を維持し、生成3問を各1回、4K・16K入力を各1回、画像対応モデルでは画像も1回測ります。アプリで一度もロードしていないダウンロード済みモデルも、ベンチ専用APIでは起動時にロードします。初回ロード待ち・遅延ロードのフラグは専用設定のコピーだけから除きます。名前は別枠の `tinystrata-bench-v1-saved-profile`、`standard: false` です。通常の設定・キーは変更せず、標準 v1 の既存の4モデル・2周・4起動の条件や過去の表は変更しません。ウォームアップ 1 回を計測から除き、ログ、ポート、認証、エキスパート配置の保存先を普段の環境と分けます。終了時は通常、プロセスを終了する前にアンロードを実行し、終了処理の結果も記録します。

Gemma の HIP・CUDA 経路は、キャッシュ済み token／Expert を最大32組まとめて実行します。RX 9060 XT の[同配置による開発時比較](results/gemma-hip-cached-slots-20261109.md)では、短文生成が **67.55 → 70.25 tok/s（+4.00%）**、出力は一致し、入力処理はほぼ横ばいでした。NVIDIA側の採否は[CUDA再検証](results/cuda-revalidation-20261112.json)に別記しています。過去の v1 表とは別枠の結果です。診断時は `TINYSTRATA_GEMMA_SLOTS32=0` で8組へ戻せます。

Windows HIP では Qwen 系の小さいルーティング転送もまとめます。6 GiB Expert 配置による[同一処理の開発時比較](results/hip-hybrid-publish-20261109.md)で、短文生成は **Qwen +26.17%、Clover 因果 +35.42%、Tiel +23.84%** となり、出力トークン・Expert 処理件数が一致しました。Qwen の4 GiB配置でも18.07%改善しました。標準 v1 表とは別枠の結果です。`TINYSTRATA_HYBRID_PUBLISH=0` で従来 DMA に戻せます。CUDA と他 OS の既定は維持します。

Clover のアプリの既定はドラフトを使わない因果生成 D0 と `STRATA_IQ_MT_MIN=1` です。CUDAでは Ada以降で対応カーネルが利用できる場合にネイティブFP8 KVを選び、それ以外のCUDA条件とHIPではINT8を選びます。exact D3 は任意選択です。固定 v1 では因果生成 D0・INT8 KV を使用します。 [BlackwellのKV比較](results/rtx-pro-4000-blackwell-sff.md#clover-kv-follow-up-2026-12-02)

LowConfidence 方式のネイティブなブロック拡散は専用の条件で測定します。

```powershell
& $python .\benchmark\run.py --protocol v1 --model clover --clover-mode causal
& $python .\benchmark\run.py --model clover --clover-mode diffusion --clover-block-size 32 --clover-threshold 0.95
```

前者は **`tinystrata-bench-v1` の因果生成の基準値**です。後者は入力・反復数・サンプリング・計時範囲を同じにし、**`tinystrata-bench-v1-clover-diffusion`**・`standard: false` として保存します。因果生成の v1 結果とは混同せず、ブロックサイズと信頼度の閾値も結果へ記録します。生成方式が異なるため、出力トークン列の完全一致は求めません。思考を含む、最終的に返したトークンを一度ずつ数えます。マスク位置の予測回数や拡散の反復回数は出力数に加えず、その実行時間はデコード時間に含めます。

両方式とも Clover のモデル別サンプリング設定を維持します。本規約は greedy 生成を測るため、確率的にサンプリングする場合の結果を示すものではありません。

`--clover-block-size` は **1・2・4・8・16・32**（既定 **32**）、`--clover-threshold` は **0〜1**（既定 **0.95**）を指定できます。未確定のマスク位置のうち、信頼度が閾値を上回る位置を埋め、該当位置がなくても1回の反復で最低1位置は確定させます。どちらもブロック拡散の設定です。native エンジンと `run.py` の従来の `--clover-draft 0` は因果デコード、正のドラフト数は因果検証を使う別方式の自己投機デコードを選びます。ベンチでは生成方式を明示します。

自己投機デコードも別枠の variant として測定できます。exact を対照条件とし、閾値採用は実験的な明示選択として扱います。

```powershell
& $python .\benchmark\run.py --model clover --clover-mode self-spec --clover-draft 3 --clover-accept exact --engine-env STRATA_IQ_MT_MIN=1
& $python .\benchmark\run.py --model clover --clover-mode self-spec --clover-draft 3 --clover-accept threshold --clover-accept-ratio 0.9 --clover-accept-delta 0.6 --engine-env STRATA_IQ_MT_MIN=1
```

前者は因果検証が選んだトークンと一致するドラフトだけを採用し、後者は実験的な閾値採用を測ります。どちらも **`tinystrata-bench-v1-clover-self-spec`**・`standard: false` とし、v1 の入力・サンプリング・反復数・計時範囲を維持します。このベンチスクリプトでは `--clover-draft` は **1〜31**、自己投機を選んだ場合の既定は **3**、`--clover-accept` の既定は **exact** です。ratio と delta は有限の **0〜1**、既定は **0.9** と **0.6** で、自己投機のときだけ指定できます。採用規則の比較では各値を明示してください。

任意選択の exact D3 プロファイルは `STRATA_IQ_MT_MIN=1` を使い、CPU の IQ エキスパートを1行で計算するときと複数行で計算するときの積和経路をそろえます。同じ演算条件の因果対照には、causal のコマンドにも `--engine-env STRATA_IQ_MT_MIN=1` を付けて別枠として測定してください。標準の因果生成 v1 は、アプリの保存済み設定にかかわらず、調整用環境変数なし（`env: {}`）を維持します。

Clover の既定である **GPU 常駐 Vision＋因果 D0** と、任意選択の **exact D3** は、次の別枠の条件でそれぞれ測ります。

```powershell
& $python .\benchmark\run.py --model clover --clover-mode causal --engine-env STRATA_IQ_MT_MIN=1 --clover-vision
& $python .\benchmark\run.py --model clover --clover-mode self-spec --clover-draft 3 --clover-accept exact --engine-env STRATA_IQ_MT_MIN=1 --clover-vision
```

`--clover-vision` は既存の Qwen3.6 プロジェクタを再利用し、すべてのテキスト計測中も画像エンコーダーを常駐させ、Qwen・Gemma と同じ規定の画像説明を追加します。画像は最小 1,024／最大 4,096 トークン、結果には `vision: true` を記録します。プロトコル名はそれぞれ **`tinystrata-bench-v1-clover-causal-variant-vision`** と **`tinystrata-bench-v1-clover-self-spec-vision`**、どちらも `standard: false` とします。因果方式の結果には調整用環境変数により `-variant` が付きます。拡散・閾値採用との併用はできません。固定 v1 の因果対照は引き続き画像なしです。アプリの既定変更によって過去の比較規約を書き換えることはありません。

`threshold` は temperature 0 で使う近似的な採用規則で、確率分布を保存する投機サンプリングではありません。1 ラウンドの preview・検証の全行で、出力済み anchor を含む応答トークン数の履歴を固定し、未確定ドラフトを追加せずに本体の確率とエントロピーから採否を決めます。因果生成や exact と同じトークン列は保証しません。本体が選んだ EOS と採用されたドラフトの EOS は、いずれも応答終了として扱います。最終出力は各トークンを一度だけ数え、preview・因果検証・転送・採用判定もデコード時間に含めます。実際のエンジン設定・採用数／提案数・転送量・カーネル設定を保存し、品質は速度と分けて報告してください。

Clover の診断計測では `--kv-type int8|fp8-mma`、`--cpu-workers N`（0 は自動）、`--chunk auto|N`、繰り返し指定できる `--engine-env STRATA_NAME=VALUE`／`TINYSTRATA_NAME=VALUE` を使えます。たとえばブロック拡散で FP8 を指定するコマンドは次のとおりです。

```powershell
& $python .\benchmark\run.py --model clover --clover-mode diffusion --kv-type fp8-mma --cpu-workers 9 --chunk 1024
```

いずれかを指定すると、因果生成の場合も **variant（条件を明示した別枠の測定）** として保存します。保存済みのモデル設定は変更しません。指定条件を記録し、実際の生成方式・KV・ブロック・閾値・明示したワーカー数とチャンクが一致することを確認します。エンジンが返す実ワーカー数・総スレッド数・ブロック数・反復数・preview／replay 時間も記録します。因果生成とブロック拡散の比較では同じ調整値を指定してください。固定 v1 の因果生成は `--protocol v1 --model clover --clover-mode causal` で再現できます。

Clover で思考なしの比較を別途行う場合は、`--thinking off` を追加します。既定は `--thinking on` です。無効にすると因果生成でも **variant** とし、`thinking: false` を記録して、ウォームアップ・トークン数の確認・すべてのテキスト生成へ適用します。規定の短文本文・サンプラー・seed は同じですが、チャットテンプレートが変わるため短い入力のトークン数は変わります。長文入力は引き続き正確に 4K／16K に合わせます。保存済み設定や標準の v1 条件は変更しません。

Clover の長文比較には **`--include-64k`** を追加できます。

```powershell
& $python .\benchmark\run.py --model clover --include-64k
& $python .\benchmark\run.py --model clover --include-64k --clover-mode self-spec --clover-draft 3 --clover-accept exact --engine-env STRATA_IQ_MT_MIN=1
```

各起動で、短文生成 6 回・4K・16K の後に、**テンプレート込みで正確に 65,536 入力トークン**、既存の**出力上限 32 トークン**の新規入力を 1 回追加します。ウォームアップ・入力本文・サンプラー・seed・思考設定・既定の 4 回起動は同じです。起動時のコンテキスト容量が **65,568 トークン**未満なら、生成リクエストを送る前に停止します。結果は標準 v1 と区別し、プロトコル名に **`-64k`**、メタデータに `include_64k: true` を付け、64K の入力処理速度と入力後の生成速度を実出力数で集計します。16K 時点のキャッシュ記録は維持し、64K 後の Expert キャッシュ・実際に割り当てた KV 領域も別途記録します。フラグなしでは v1 の測定内容と報告項目を変更しません。`--model clover` の場合だけ指定できます。

## Clover の反復 lookup（任意）

ランチャーの `--clover-lookup N`／API の `clover_lookup: N` は、提案するトークン数の上限 **0～7** を指定します。一致を探す suffix の長さではありません。**既定は 0（無効）のまま**です。因果 D0・温度 **0** が必要で、画像にも対応します。ソースを取得したフォルダーから起動する例です。

```powershell
& $python .\run.py --model-family clover --clover-mode causal --clover-draft 0 --clover-lookup 3
```

入力・履歴にある続きをコピーして候補とし、同じ生成ペナルティを適用した因果モデル全体で検証します。一致区間が **8 トークン未満**なら内部で**最大 3 トークン**に抑え、指定した幅 **4～7** を使うには **8 トークン以上**の一致が必要です。D3 の preview・Expert の省略・閾値採用は使いません。出力には実際に返したトークンだけを数え、不採用の提案は処理時間に含めます。コピーできる内容によって効果が変わるため、使う入力で無効時と **3**・**7** を比較してください。標準 v1 は lookup を有効にせず、[lookup の測定](results/clover-lookup-20261107.md)は別の実験として扱います。浮動小数点演算のバッチ化で僅差の候補が変わる可能性があるため、検証入力でのトークン ID 一致を、すべての入力でのビット一致保証とはしません。

## Qwen・Gemma の lookup と自動 MTP（任意）

ランチャーの `--lookup-draft N` は、一致を探す長さではなく提案トークン数の上限 **0～7**、実験的な `--mtp-auto 0|1` は自動 MTP の有効／無効を指定します。API のリクエストごとの指定は `lookup_draft: N` と `mtp_auto: 0|1` です。**どちらも既定は 0（無効）** です。旧 v1・v2 では **MTP 3** と温度（**Qwen 0.7／Gemma 1.0**）を維持します。自動 MTP は実測したラウンドの処理時間から D0・D1・設定した最大幅を選びます。一律に高速化できないため、実験的な任意選択です。

lookup は入力・履歴にある続きを候補にします。採用には、既存の主モデル全体が通常のサンプラーと同じペナルティで選んだトークンとの一致が必要で、通常の温度設定と画像にも対応します。選ばれた Expert はすべて計算し、近似採用や末尾の省略は行いません。実際に出力したトークンだけを数え、不採用の検証時間も生成時間に含めます。浮動小数点演算のバッチ化で選択が変わる可能性はあるため、検証入力での一致をすべての入力でのビット一致保証とはしません。

Gemma の検証用の容量は起動時に確保します。必要な幅はランチャーの `--lookup-draft N` で指定してください。リクエストごとの幅は、起動時の容量（`Engine.max_window() - 1`）が上限です。通常の MTP 3 で起動したサービスへリクエストだけ 7 を指定しても容量は拡張しません。Qwen の native 検証器は 8 行（最大 7 提案）ですが、INT8 FDEC 経路では lookup を最大 3 提案に抑えます。指定幅は上限であり、毎回その幅を使うとは限りません。

ソースを取得したフォルダーから起動する例です。

```powershell
& $python .\run.py --model-family qwen36 --lookup-draft 3
& $python .\run.py --model-family gemma4 --lookup-draft 7
```

まず同じ保存済みプロファイルで lookup 単独を無効時と比較し、その後 `--mtp-auto 1` も個別に試してください。併用が速いとは限りません。[開発用の条件を揃えた測定](results/qwen-gemma-speculation-20261107.md)は **tinystrata-bench-v1** と区別し、過去の表や既定値は変更しません。

## Qwen4 の CUDA 版で重みを一括確保する（任意）

Qwen4 の通常起動では、従来どおり行列ごとに GPU メモリを確保します。比較する場合は複製した Qwen4 設定の `env` に `"STRATA_NATIVE_DENSE_ARENA": "1"` を追加し、エンジンを起動し直してください。未指定または `"0"` で従来の動作に戻ります。HIP と SYCL では使用しません。

有効時は、投影行列を 256 バイト境界にそろえ、まとめて確保します。連続領域の確保に必要なメモリが不足した場合は、行列の転送前に個別確保へ戻ります。一括確保を使った場合は、エンジンログの `native dense: STRATA_NATIVE_DENSE_ARENA=1` に行列数と容量が出ます。

重みや KV の量子化形式は変えません。空き VRAM が増えると GPU に常駐するエキスパート数や CPU との分担が変わり、温度 0 でも回答が変わることがあります。速度と併せて資料の担当や条件を照合してください。標準 v3 はこの設定を引き継がないため、比較には同じ入力を使った個別の API 実行が必要です。

## CPU ワーカー数の調査（診断用）

通常の API を停止してから、Qwen または Clover を [probe.py](probe.py) で調べます。

```powershell
& $python .\benchmark\probe.py --model clover
```

ワーカー数と明示したオプションを除き、保存済みプロファイルの native 引数・調整用環境変数・Expert レイアウト・入力チャンクを維持します。サンプリングは比較用の温度 0 とし、専用サービスだけを起動・終了します。設定は自動保存しません。数値は **バックグラウンドワーカー数**で、呼び出し元も計算するため `--cpu-threads 7` は合計 8 スレッドです。全 Expert が GPU に収まっている場合は、調査対象となる CPU 経路がないと表示します。

候補は 2 の累乗、自動選択数の半分、自動選択数です。順序を反転した選別試験で、最速の計時から 2% 以内にある最小の数を選びます。改善は基準値のばらつきと最低 3% を上回る必要があります。短文 3 種類と正確な 4K／16K 入力による新しい ABBA／BAAB 確認で、回答・思考のハッシュ、native の各トークン数、Expert の実容量が一致し、長文で明確に悪化しない場合だけ手動変更用の `--cpu-threads N` を提案します。結果は標準 v1 とは別の **`tinystrata-worker-probe-v1`** で、提案は記録したモデル・条件に限ります。

`--prepare-only --default-workers N` はサービスを起動せずに計画を保存します。`--expert-gib 4` は Expert の予算を明示的に 4 GiB にします。省略時はプロファイルの予算を維持します。`--chunk N` は 1 つのチャンクサイズを固定するだけで、チャンク探索や入力処理の CPU／GPU 割合調整は行いません。

## 共通設定

モデルはプロジェクト指定の Unsloth Qwen3.6-35B-A3B MTP UD-IQ3_XXS、Google Gemma 4 26B-A4B-it QAT Q4_0 と対応する画像プロジェクタ・QAT MTP アシスタント、LiquidAI LFM2.5-24B-A2B Q4_K_M、[AtomicChat Clover-35B-A3B-Preview IQ3_XXS](https://huggingface.co/AtomicChat/Clover-35B-A3B-Preview-GGUF/blob/4f7e2918e5315634d9d9720ea4f6e8a9a627a875/Clover-35B-A3B-Preview-AD-IQ3_S-IQ3_XXS.gguf)（`Clover-35B-A3B-Preview-AD-IQ3_S-IQ3_XXS.gguf`、エキスパートの gate/up は IQ3_XXS、down は IQ3_S）を使います。過去の Clover Q4_0 の計測は別途 Q4_0 と明記し、この IQ3_XXS プロファイルの結果として扱いません。モデルとバイナリのハッシュ、TinyStrata のバージョン／コミット、GPU・搭載 VRAM、CPU、RAM、OS、ドライバーを結果に併記します。

- **v3 の KV** は CUDA／HIP の通常起動の方針に従います。現行の Qwen・Tiel・LFM は GPU とビルドが対応する場合はネイティブ FP8、その他の場合は INT8 を使用します。Gemma はINT8、Clover は上記のアプリ既定に従います。各起動でエンジンが実際に選んだ KV 形式を記録します。**旧 v1・v2** の標準 CUDA／HIP モデルは INT8 固定です。
- 現行プロファイルでは KV を段階確保し、コンテキスト容量・入力チャンク・Expert 配置・CPU ワーカー数を自動選択します。Graph はエンジンの既定の動作に従います。
- 現行の Qwen・Gemma・Tiel の既定は **MTP 3** です。v3 の Qwen・Gemma・Clover・Tiel はテキストと画像の両方で Vision を GPU に常駐させます。LFM はテキスト専用で、MTP を使いません。旧 v2 でも同じ4モデルで GPU Vision を使います。v1 の Clover は画像なしの因果 D0（`--clover-mode causal`）です。
- 同時実行は 1 リクエスト、**seed は 1234** です。v3 のサンプラーは実行時点のアプリの初期プロファイルから取得します。たとえば現行の Qwen3.6 の温度は 1.0 です。下表は `cases.json` と `benchmark/run.py` に定義された旧 v1・v2 の設定です。

| モデル | temperature | top_p | top_k | min_p | presence_penalty | repetition_penalty |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.6 | 0.7 | 0.95 | 20 | 0 | 1.5 | 1.0 |
| Gemma 4 | 1.0 | 0.95 | 64 | 0 | 0 | 1.0 |
| LFM2.5 | 0.1 | 1.0 | 50 | 0 | 0 | 1.05 |
| Clover | 0 | 1.0 | 64 | 0 | 0.9 | 1.05 |
| Tiel Coder（v2） | 1.0 | 0.95 | 20 | 0 | 0 | 1.0 |

旧規約の `frequency_penalty` は 0 で、テキストでは思考有効、画像では思考無効です。v3 は規定の画像リクエストも含め、各リクエストでアプリの思考設定に従います。早期 EOS も含め、実際に生成したトークン数を使います。

## 4 つの計測

| 項目 | 固定する入力と出力上限 | 掲載する値 |
|---|---|---|
| 生成速度 | `cases.json` の `generation` 3 入力を順に各 2 回。各リクエスト最大 128 トークン、思考を含む | 総生成トークン数 ÷ 総デコード秒数（tok/s） |
| 4K 入力 | `long_paragraph` と `long_question` から作る文書を、**テンプレート込みで 4,096 入力トークン**に調整。出力上限 32 | 新しく読んだ総入力トークン数 ÷ 総入力処理秒数（tok/s） |
| 16K 入力 | 同じ方法で **テンプレート込み 16,384 入力トークン**。出力上限 32 | 同じ入力処理速度（tok/s） |
| 画像説明 | 無加工の **1,024 × 768** `image.png` と `image_prompt`。API 起動後、最初の実画像リクエスト。v3 の出力上限と思考設定はアプリの既定値。v1・v2 は思考なしで出力上限 128 トークン | 最初の出力／完了までの秒数の中央値。LFM は対象外。v2・v3 は Qwen・Gemma・Clover・Tiel、v1 は Qwen・Gemma を計測 |

MTP を含む通常の Messages API を使い、native の `--tokens` 生成ループでは測りません。4K・16K は同じリクエストを `/v1/messages/count_tokens` で数えて作成し、実際のエンジンの入力数でも確認します。テキスト・画像のハッシュで入力を識別し、各モデルの実トークン数で長さを確認します。

## 繰り返しと計時範囲

**各モデルで API を 4 回独立に起動**し、毎回次の順序を守ります。

1. 読み込みと組み込みウォームアップの完了を待つ。画像計測対象のモデルでは GPU 画像エンコーダーの稼働を確認し、起動時の Expert キャッシュ量を記録する。
2. 別の `warmup_text` を出力上限 32 で 1 回送る。このリクエストは集計しない。
3. 生成用の 3 入力を 2 周する。
4. 4K 入力を 1 回、16K 入力を 1 回測り、16K 終了直後の Expert キャッシュ量を記録する。
5. 画像計測対象のモデルは画像説明を 1 回測る。次の周回では **API サーバー全体を再起動**し、画像エンコード結果のキャッシュを引き継がない。

合計で、各モデルの生成は **24 リクエスト**、4K・16K は各 4 リクエスト、Vision 対応モデルの画像説明は 4 リクエストです。テキストは会話を継ぎ足さず独立した単発メッセージとして送り、`reused == 0` と `prompt_read == prompt_total` を確認します。4K・16K は新規入力数がそれぞれ 4,096／16,384 であることも確認します。

テキストの速度は `/metrics` のエンジン実測値から計算します。

```text
生成 tok/s = 1000 × Σ engine_generated / Σ decode_ms
入力 tok/s = 1000 × Σ prompt_read       / Σ prompt_ms
```

各回の tok/s の単純平均や最速値の選別はしません。モデルの読み込みと別枠のウォームアップは除外します。各リクエストに `strata_checkpoint: false` を指定し、会話キャッシュによって繰り返し入力がヒットしないようにします。失敗・中断・KV 再利用・入力数違いの試行を黙って除外せず、未完了として報告するか、原因を直して規約の全手順を測り直します。

画像はクライアントの単調増加時計で POST 直前から測ります。v3 の最初の出力は、空でない思考または本文が届いた時点です。v1・v2 は思考を無効にするため、説明本文の開始を測ります。完了は `message_stop` です。出力の判定にはモデルの出力イベントを使います。計時範囲はアップロード・画像の読み込み／エンコード・入力処理・生成です。サーバーとモデルは計時前に起動します。エンジンの `prompt_ms` は画像エンコードを含みません。説明文と実出力数も保存します。

## Expert キャッシュと表の備考

各ベンチの前後の `expert_cache_bytes` を保存します。`expert_cache_mib` だけを返すエンジンでは 1 MiB = 1,048,576 バイトで換算します。表の備考には **起動時 → 16K 入力直後**を **GiB（バイト数 ÷ 1,073,741,824）** で載せます。4 回の起動で差があれば最小～最大の範囲を示し、個々の試行も JSON に残します。表記例は `エキスパートキャッシュ 9.21 → 9.04 GiB` です。

これは GPU に確保した Expert キャッシュの量であり、モデルファイルの容量や他アプリの使用量の推定値ではありません。KV・作業領域・予備領域の調整でも実行中に変わります。その後の短い画像リクエストで再び増える場合があるため、矢印の後ろは 16K 終了直後の値にします。他アプリのメモリ使用量は収集しません。

| モデル | KV | コンテキスト | チャンク | 生成 tok/s | 4K 入力 tok/s | 16K 入力 tok/s | 画像 最初／完了 秒 | 備考 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| … | … | … | … | … | … | … | … / … | エキスパートキャッシュ … → … GiB |

エンジン変更前後の比較には、同じ規約・入力ハッシュ・モデルファイル・実際の KV 形式を使います。GPU ごとの既定性能を測ると、選ばれる KV 形式が異なる場合があります。ハードウェアと実際の KV 形式、コンテキスト、チャンクを併記します。[11月28日の Radeon ベンチ](results/rx-9060-xt.md#standard-v2-benchmark-2026-11-28) は当時の INT8 固定 v2 の記録です。VRAM を擬似的に制限した結果は物理 GPU の結果と分けます。完了した全試行の集計を公開します。
