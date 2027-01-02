# TinyStrata

**TinyStrata は、30B 級の MoE モデル向けに開発している Windows 専用の高速推論エンジンです。** VRAM が **8–24 GB** の一般的なグラフィックボードを搭載し、システム RAM が **32 GB 以下** の PC を主な対象としています。API と、必要に応じて導入できるチャット UI を提供します。

**NVIDIA Ampere 世代以降（CUDA）と AMD RDNA 4（HIP/ROCm）に対応しています。**

**Intel Arc B390（共有 RAM 32 GB）** では Qwen3.6、Qwen4、Tiel Coder、Gemma 4、LFM2.5、Clover（因果生成 D0）を利用できます。ほかの Intel GPU 向けには汎用 SYCL 版を試験提供しています。[Intel 版の動作条件と検証状況](https://github.com/kbc20f11/TinyStrata/issues/19)

**AMD 構成での注意**　AMD内蔵GPUと別体のRadeonを併用して推論する場合は、**Windowsを起動する前からRadeon側にモニターを接続してください**。内蔵GPU・マザーボード側の映像出力は当面使用しないでください。他ユーザーからPC全体が再起動する報告があり、検証機でも再現しました。起動後の接続変更だけでは再発を防げませんでした。原因は未特定です。[Issue #10](https://github.com/kbc20f11/TinyStrata/issues/10) を参照してください。

## はじめに

1. [チャット版のインストーラー（TinyStrataUISetup.exe）](https://github.com/kbc20f11/TinyStrata/releases/latest/download/TinyStrataUISetup.exe) を実行します。GPU に合うファイルを自動で取得します。
2. デスクトップの **TinyStrata** を開き、**モデル管理** から使いたいモデルをダウンロードします。既定の Qwen3.6 には約 15 GB の空き容量が必要です。
3. チャットの入力欄でモデルを選び、メッセージを送信します。**ウェブ検索** は既定でオンです。検索語句を外部の検索サービスに送りたくない場合は、送信前にチェックを外してください。

API だけ使う場合は [API 版のインストーラー（TinyStrataSetup.exe）](https://github.com/kbc20f11/TinyStrata/releases/latest/download/TinyStrataSetup.exe) を実行し、スタートメニューから API を起動します。[モデルのダウンロードと切り替え](#起動したままモデルを切り替える) は API から行えます。

[配布版の詳細](https://github.com/kbc20f11/TinyStrata/releases/latest) · [更新とソースからの導入](#インストール方法) · [対象モデル](#対象モデル) · [API の設定](#api-サーバー)

## 実測速度の目安

Qwen4 35B-A3B（UD-IQ3_XXS、INT8 KV、MTP 1、GPU 画像入力）で、各 GPU につき 4 回ずつ API を起動した結果です。速度の単位は 1 秒あたりのトークン数（tok/s）です。

| GPU | 測定日 | 短文生成 | 4K 入力 | 16K 入力 |
| --- | --- | ---: | ---: | ---: |
| [GeForce RTX 3060 12 GB](benchmark/results/rtx-3060-12gb-v3-20261220.md) | 2026-12-20 | 101.64 | 1,642.33 | 1,949.67 |
| [Radeon RX 9060 XT 16 GB](benchmark/results/rx-9060-xt.md#2026-12-19-qwen4-windows-hip) | 2026-12-19 | 94.54 | 3,015.76 | 2,892.36 |
| [RTX 4000 SFF Ada 20 GB](benchmark/results/rtx-4000-sff-ada-v3-20270102.md) | 2027-01-02 | 97.64 | 2,326.91 | 2,655.78 |
| [RTX PRO 4000 Blackwell SFF 24 GB](benchmark/results/qwen4-mtp-dec08-blackwell-v3.md#2026-12-22-qwen4-blackwell) | 2026-12-22 | 135.82 | 3,179.75 | 3,246.69 |

短文生成は読み込み・入力処理を除いた速度です。4K／16K はそれぞれ 4,096／16,384 トークンの入力処理速度です。測定時期やエンジンの版、メモリ配置も異なります。各行のリンクから測定条件を確認できます。

全 7 モデルの測定結果　[RTX 3060](benchmark/results/rtx-3060-12gb-v3-20261220.md) · [RTX 4000 SFF Ada](benchmark/results/rtx-4000-sff-ada-v3-20270102.md) · [RTX PRO 4000](benchmark/results/rtx-pro-4000-blackwell-sff-v3-20261205.md) · [Radeon の測定結果](#実測速度--amd-radeonhip) · [Intel Arc B390 の測定結果](#実測速度--intel-arc-b390)

<a name="installation"></a>

## インストール方法

### インストーラーで導入・更新する

[チャット版または API 版](#はじめに) を選びます。「インストール」を押すと、GPU に合ったランタイムの取得と検証が始まります。モデルは同梱していません。チャット版は Microsoft Edge WebView2 を使うデスクトップアプリです。チャット版には API も含まれるため、インストーラーはどちらか 1 本で足ります。

**チャット版の更新**　「設定 → 情報」に更新欄がある場合は、準備ができたら「再起動して更新」を押してください。新しい正式版を GitHub で確認し、必要なファイルをあらかじめダウンロードします。自動取得をオフにすると「更新を確認」を押したときだけ取得します。ダウンロードだけでアプリが再起動することはありません。

**v1.0.0.0 など更新欄がない場合と API 版**　同じ種類の新しいインストーラーを実行してください。更新先が一つに決まる場合はフォルダーの指定を省略します。使用中のアプリや API を閉じるよう案内が出たら、作業を終えてから終了してください。モデル、設定、チャット履歴は引き継がれます。PowerShell で導入した環境とは保存先が異なります。

AMD 版は初回に AMD から対応する HIP ファイルも取得します（RDNA 4 の 1 種類で約 1.3 GB）。Intel Arc B390 では Intel グラフィックスドライバーが必要です。

### ソースから導入・更新する

64 ビット PowerShell で、使いたい構成のコマンドを実行してください。

[UI ありのインストーラー](install-ui.ps1) を使うと、チャットは `http://127.0.0.1:3000`、API は `http://127.0.0.1:18080/v1` で利用できます。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -Command "irm 'https://raw.githubusercontent.com/kbc20f11/TinyStrata/refs/heads/main/install-ui.ps1' | iex"
```

新規インストールも更新も同じコマンドです。**モデル管理**を開いてモデルをダウンロードし、チャットで選択してください。UI のセットアップ中はモデルを自動ダウンロードしません。

Intel Arc B390（共有 RAM 32 GB）だけを搭載した PC では、ハッシュを固定した PTL-H 向けのランタイムを取得し、6 モデル分の設定を用意します。ほかの Intel GPU は汎用 SPIR-V 版で機能と RAM・VRAM の空きを確認します。Intel SDK は不要です。ローカルの `.\install.ps1 -Backend sycl -WithUI` でも指定できます。Intel 版は専用のショートカットを作成し、通常は UI に `http://127.0.0.1:3005`、API に `http://127.0.0.1:18085/v1` を使います。既存の CUDA・HIP 版の設定、鍵、履歴は保持します。

Intel 版の Qwen3.6・Tiel Coder・Gemma・Clover で画像を使うには、画像対応のランタイムと `-Vision gpu` が必要です。画像エンコーダーを先に起動し、システム用 4 GiB、WDDM 用 768 MiB の余裕を残すため、コンテキスト容量が小さくなります。テキスト専用にするには `-Vision no` を指定してください。LFM はテキスト専用です。Gemma は補助モデルがメモリに収まる場合に MTP 3、収まらない場合に MTP 0 を使います。NPU と Clover D3 には未対応です。

対応していないモデルとランタイムの組み合わせは、現在のモデルを解放する前に拒否します。5 モデルでの API・UI 利用、更新、ダウンロードの中断・再開、再起動の検証内容や既存 GGUF の指定方法は [Intel 版の記録](https://github.com/kbc20f11/TinyStrata/issues/19) を参照してください。

[API のみのインストーラー](install.ps1) では、UI を導入せずに同じ API を利用できます。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -Command "irm 'https://raw.githubusercontent.com/kbc20f11/TinyStrata/refs/heads/main/install.ps1' | iex"
```

モデルは自動ダウンロードしません。API で選ぶか、ローカルのインストーラーで `.\install.ps1 -ModelFamily gemma4 -DownloadModel` のように明示的に指定してください。

API のみの構成も、新規インストールと更新は同じコマンドです。ローカルの Git チェックアウトでは、通常は次の手順で更新します。

```powershell
git pull
.\install.ps1
```

`-Rebuild` はネイティブエンジンを強制的に再ビルドするオプションで、通常の更新には不要です。

**AMD ランタイム**　自動インストール・更新では、古いグローバルの `HIP_PATH` やシステム SDK よりも、作業フォルダー内の専用 **ROCm `10.2.0a20260930` SDK（HIP 7.17）** を使います。`-HipDirectory` を明示した場合は、そのカスタム SDK を尊重します。モデルと Vision で HIP・COMGR・Kpack の組み合わせと検証済みの SDK 数学ライブラリの場所を統一し、更新時は新しいネイティブエンジンを別に用意してから設定を切り替えます。ドライバー・System32・永続的なシステム PATH は変更しません。

Windows HIP は、アプリに同梱した 3 ファイルのハッシュ・実際に読み込んだランタイム・コンパイル時の HIP バージョン（7.17 以降）が検証を通った場合だけ、ドライバーが報告する最小 VMM 粒度を使います。従来版・不一致・未検証では **4 MiB を割り当ての下限**にします。復旧時は起動前に `$env:TINYSTRATA_HIP_VMM_COARSE='1'` を設定できます。**空でない値はすべて粗い粒度を強制する**ため、自動選択に戻すには環境変数を削除してください。正常終了を待つ時間は、**検証済みで 4 MiB 未満の HIP のみ 60 秒**とし、ほかの経路の待機時間は維持します。冒頭の AMD 映像出力制限は引き続き適用します。[検証結果と残る制約](benchmark/results/hip-runtime-vmm-20261107.md)を参照してください。

### チャットと API の起動

チャット画面は日本語表示で、画像の添付や生成状況のリアルタイム表示に対応しています。**設定 → 一般 → 配色** から **OSに従う**（既定）・**ライト**・**ダーク** を選べます。配色はアプリまたはブラウザーに保存されます。

画面上部の **設定** で、すべてのモデルに共通する設定を変更できます。選択や切り替えはその場で、数値と API キーは入力欄を離れるか Enter を押すと保存されます。保存済みのキーを削除するには **保存済みのキーを削除** を選んで確認します。

外部ツールの接続先は **設定 → 接続**、モデルや PC の情報は **設定 → 情報** で確認できます。モデル別の温度や思考予算は、チャットの入力欄にある **モデル設定** で変更します。

PowerShell で UI を導入すると、デスクトップに **TinyStrata** のショートカットが作成されます。開くとローカルの API と UI を起動し、起動済みなら再利用して、ブラウザにチャットを表示します。API のみのインストーラーは、このショートカットを作成しません。次のコマンドや `run-ui.bat` のダブルクリックでも起動できます。

```powershell
& "$env:LOCALAPPDATA\TinyStrata\run-ui.bat"
```

API のみの構成では `run-api.bat` を使います。

```powershell
& "$env:LOCALAPPDATA\TinyStrata\run-api.bat" --port 18080
```

### UI のツール・チャット保存

モデルのダウンロードとファイルの削除は **モデル管理** で行います。チャットのモデル選択欄には、インストール済みのモデルだけを表示します。削除する前に確認画面が開きます。使用中のモデルを削除するには、先に別のモデルへ切り替えてください。他のモデルが使用する共有ファイルは残します。

思考の設定はモデルごとに保存します。**モデル設定 → 思考予算（トークン）** は、空欄にするとサーバーの設定に従い、0 にすると思考の上限を解除します。思考レベルや回答全体の出力上限とは別の設定です。

| モデル | 思考の選択肢 | 初期値 |
| --- | --- | --- |
| Qwen3.6・Clover・Gemma 4 | オフ／オン | オン |
| LFM2.5 | オンのみ | オン |
| Tiel Coder | オフ／低／中／極高(xhigh) | 中 |
| [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B) | オフ／低／高／極高(xhigh) | 高 |
| Inkling 2 Mini | オフ／最小／低／中／高／極高(xhigh) | 中 |

Tiel Coder の思考レベルは [Sharp テンプレート](https://huggingface.co/peculiar-ragdoll/Qwen-Sharp-Chat-Templates#setting-reasoning-effort) で指示文を追加する機能です。レベルを上げても、より正しい回答が得られるとは限りません。

画像対応モデルでは、入力欄の **画像** をオフにすると画像エンコーダーを解放できます。オンに戻すと再読み込みします。過去の画像や会話履歴は残ります。

### チャットで選択肢や図を使う

**設定 → ツール** の「選択肢で確認」と「操作できるグラフ」は既定でオンです。必要なときは、次のように頼めます。

- **選択肢**　「速度優先か品質優先かを私に選ばせてから、構成を提案して」。1 回に最大 3 問、各問は 2〜3 択または自由記述です。「回答を送信」を押すと、同じ会話で回答が続きます。
- **グラフ**　「A 社は基本料金 100 円と 1 部 120 円、B 社は基本料金 200 円と 1 部 80 円。部数を 1〜20 部で動かせる棒グラフで合計料金を比較して」。棒グラフと折れ線グラフに対応し、スライダーでは固定額と単価を使った試算ができます。操作中は再生成しません。
- **図解**　「申請から承認、発注までの流れを Mermaid で図解して」。回答が完了すると図が表示され、図とソースを切り替えられます。

### ウェブ検索とその他のツール

UI の設定をまだ保存していない場合、ウェブ検索は**既定でオン**になります。検索サービスを未設定の場合は、**API キー不要の DDGS**を使います。入力欄の **モデル設定** の隣にある **ウェブ検索** のチェックを外すとオフになり、このブラウザでは再起動後も対応モデル共通で設定を保持します。保存済みのオン／オフ・検索サービス・API キーは変更しません。検索サービス・API キー・同時実行数は **設定 → ウェブ検索** で指定します。Python 実行はモデルが必要としたときにいつでも利用できます。生成が完了した Python コードブロックは、**Pythonを実行**ボタンから手動でも実行できます。

- **検索** DDGS はキー不要で、既定では同時実行数 1、開始間隔は最低 2 秒です。Brave と Tavily は API キーが必要で、既定では同時実行数 1、開始間隔は最低 1.1 秒とし、レート制限ヘッダーにも従います。検索とページ取得は合計で 1 回の回答につき最大 3 回です。ウェブ検索がオンの場合、公開 HTTP(S) ページの本文も取得できます。JavaScript・ログイン・PDF は非対応で、取得は最大 10 秒、512 KiB を超える応答は拒否し、返す本文は 20,000 文字までで切り詰めの有無を明示します。検索結果・ページ本文は 5 分間キャッシュし、ページ取得の開始間隔は最低 2 秒、同時実行数は検索と共通です。検索プロバイダー・キー・同時実行数は UI サーバーが全モデルで共通管理します。キーは Windows DPAPI で保護し、ブラウザへ返しません。
- **現在日時** UI は PC 時計のローカル日付と IANA タイムゾーンを初期システムプロンプトに渡し、回答内で固定します。同じローカル日付内では、時刻の経過だけでこの情報は変わりません。モデルの学習知識の期限は現在日付とは別です。正確な時刻は `get_current_time` で取得でき、別の IANA タイムゾーンも指定できます。PC 時計とインターネット時刻との照合は行いません。
- **電卓** 有効数字 100 桁の範囲制限付き十進演算をいつでも使え、丸めの有無も返します。Pyodide の起動や追加依存のインストールは不要です。
- **Python** Pyodide を使い、隔離したブラウザの iframe・Worker 内で標準ライブラリのコードを実行します。実行は 10 秒までで、ネットワーク・ホストのファイル・シェル・`pip` は利用できません。初回のみ、バージョンを固定して SHA-256 で検証する約 **13.5 MB** のランタイムを Git 管理外の作業ディレクトリへダウンロードし、以後は再利用します。
- **会話履歴の検索** チャット左側の **質問・回答を検索**（`Ctrl+K`）で、この PC に保存した会話のタイトルと質問・回答の本文を探せます。`見積 山本` のように空白で区切ると、両方の語を含む会話に絞り込めます。抜粋を選ぶと該当する発言に移動します。検索欄で `Esc` を押すと一覧に戻ります。検索語は外部に送信しません。
- **履歴** 会話・ツールの結果・手動で実行した Python の結果は、既定で `TinyStrata-work/runtime/ui/chat-history.sqlite3` に保存し、別のブラウザからも開けます。従来のブラウザ内履歴は取り込み、取り込み時の元データもバックアップとして保持します。

これらは UI 専用の機能で、API のみで使う場合の推論処理は変わりません。ランタイムのライセンスは [Pyodide のライセンス](ui/python-runtime-LICENSE.txt)と[依存ライブラリの表記](ui/python-runtime-NOTICES.txt)に同梱しています。

### Qwen4 の日本語清書

Windows x64 の CUDA・HIP 版で Qwen4 を選ぶと、チャット入力欄に「外国語の混入を除去」が表示されます。既定はオンです。Intel（SYCL）版にはこの機能はありません。

* オンにするとチャットの生成温度は 0.1 になり、清書用の [Gemma 4 E2B QAT Q4_0](https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf) を CPU で読み込みます。回答が完成した後、意図せず混ざった英語や中国語の候補がある文だけを確認します。修正案を再審査し、数値、引用、コードなどが変わる案は採用しません。混入が残ることもあります。
* オフにすると清書用のプロセスを終了してメモリを解放し、元の温度設定に戻ります。Qwen4 本体はそのまま使えます。翻訳や JSON の出力、ツール呼び出し、思考の内容は清書の対象外です。
* 対応版の「モデル管理」から Qwen4 を新規取得すると、清書用の約 3.35 GB を含め、画像入力ありで計約 32.98 GB を取得します。すでに Qwen4 がある場合は「清書用を追加」で追加分だけを取得できます。清書用ファイルがなくても従来のチャットは利用できます。

### コンテキストの自動圧縮

**設定 → チャット** では、**コンテキストを自動圧縮**が既定で有効です。回答の前とローカルツール実行後に、現在のモデルの tokenizer で入力を数えます。入力と回答用の予約領域の合計がコンテキスト上限の **85%** に達すると、現在のモデルで古いやり取りを要約します。直近の会話は最低 2 回分のユーザーメッセージを含めて原文のまま残し、ツール呼び出しと実行結果を分断しません。システム指示と利用可能なツールは維持します。

要約はチャットと一緒に SQLite に保存し、元の会話全文も UI に残します。要約済みの範囲を編集・巻き戻しした場合、その要約を無効にします。要約の失敗や中断では、メッセージを削除したり有効な要約を置き換えたりしません。要約では細部が失われることがあり、KV 量子化とは別の機能です。圧縮直後は入力の先頭部分が変わるため一度読み直しますが、それ以降の会話では再び KV キャッシュを再利用できます。

チャット下部の **コンテキスト** をクリックすると、使用量のドーナツ表示と **今すぐ圧縮** ボタンが開きます。自動圧縮をオフにしていても手動で実行でき、直近2回のユーザー発言とその応答は原文のまま保持します。元のメッセージと添付は SQLite に残ります。圧縮後のコンテキストはその場で読み込まれ、会話に余分なメッセージを追加しません。

隣の **エキスパート配置** では、**自動** または **GPU に常駐させるエキスパート数**を選べます。モデルに適した刻みで指定でき、割合は目安として併記されます。適用時はモデルを読み込み直し、選択をモデルごとに保存します。実際の配置は空き VRAM やエキスパートの大きさによって変わります。0個ではルーティング対象のエキスパートを GPU に常駐させませんが、共有重み・KV・画像エンコーダーは引き続き GPU を使います。

回答用には指定した出力上限を予約し、未指定なら最大 **8K トークン**、かつコンテキストの 4 分の 1 以下を確保します。要約の出力は最大 **2K トークン**、かつコンテキストの 8 分の 1 以下です。画像のエンコード後の正確なサイズが不明な場合は、余裕を持ったトークン数を見込みます。単一のメッセージや添付ファイルだけで容量を超える場合は、内容を短くする必要があります。計数用の `POST /v1/chat/token-count` は生成や KV キャッシュの変更を行わず、API クライアントの会話を自動圧縮することもありません。

[Open WebUI のローリング要約](https://docs.openwebui.com/troubleshooting/context-window/)と[Anthropic のコンテキスト設計指針](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents)を参考にしています。

### 起動したままモデルを切り替える

`GET /v1/models` で対応モデルを確認できます。起動中の API サーバーで Gemma をダウンロードし、進捗を確認する例です。

```powershell
$api = 'http://127.0.0.1:18080'
Invoke-RestMethod "$api/v1/models"
Invoke-RestMethod "$api/v1/model/download" -Method Post -ContentType 'application/json' -Body '{"model":"gemma-4-26b-a4b-it"}'
Invoke-RestMethod "$api/v1/model/download?model=gemma-4-26b-a4b-it"
```

進捗確認を繰り返して `state` が `ready` になったら、明示的に切り替えます。使用中でないモデルのダウンロードは準備だけを行い、自動では切り替わりません。

```powershell
Invoke-RestMethod "$api/v1/model/switch" -Method Post -ContentType 'application/json' -Body '{"model":"gemma-4-26b-a4b-it"}'
Invoke-RestMethod "$api/v1/model/switch"
```

初めから Gemma で起動する場合は `run-api.bat --model-family gemma4` を実行します。既定の API アドレスは `http://127.0.0.1:18082/v1` です。LFM を使う場合は、上のダウンロード・進捗確認・切り替えリクエストの `gemma-4-26b-a4b-it` を `lfm2.5-24b-a2b` に置き換えるか、`run-api.bat --model-family lfm2`（既定の API アドレス `http://127.0.0.1:18081/v1`）で起動してください。

Clover を使う場合は、同じダウンロード・進捗確認・切り替えリクエストで `clover-35b-a3b-preview` を指定します。起動中の API のポートは変わりません。

Tiel Coder は、同じリクエストで `tiel-coder-35b-a3b` を指定します。Qwen と実行アーキテクチャを共有しますが、本体・プロジェクター・トークナイザー・設定は別々に管理します。

Qwen4 は `qwen4-35b-a3b`、Inkling 2 Mini は `inkling-2-mini` を指定してください。

`GET /v1/model/switch` で `state` が `ready` になるまで確認してください。Qwen に戻す場合は、同じ切り替えリクエストに `{"model":"qwen3.6-35b-a3b"}` を指定します。ダウンロード・切り替えの開始時は `202`、生成中の切り替え要求は `409` を返すので、生成終了後に再試行してください。切り替え中の推論リクエストは `503` になります。ポートと認証設定はそのままです。モデルの選択は今回の起動中だけ有効で、再起動時はランチャーで選んだモデルを使用します。

### APIで過去の画像が読めない場合

画像付きの質問に回答したあと、画像ファイルの削除やリンク切れ、画像データの破損を検出した場合は、読めない画像だけを今回の入力から省きます。モデルには省略した場所を知らせ、元の履歴と読める画像は残します。省いた画像の内容が必要なときは、画像を添付し直してください。

`/v1/chat/completions`、`/v1/messages`、`/v1/responses` は、省略があった場合に応答ヘッダー `X-TinyStrata-Omitted-History-Images` で件数を返します。今回の画像が読めない場合や、画像機能の停止、アクセス制限、容量超過などはエラーになります。Inkling 2 Mini で画像のヘッダーを読み取れたあとにエンジン内部で判明する破損も、エラーになります。

### APIでKVキャッシュの上限を変更する

既定は自動です。使用中のモデルについて、入力と出力を合わせた上限をトークン数で指定できます。KVの精度、必要に応じてメモリを確保する方式、エキスパート配置の設定は変わりません。

チャット画面では入力欄の下の「コンテキスト」を開き、スライダーで 64K・128K・192K・256K から選びます。モデルが対応する範囲だけが表示されます。自動設定ではつまみが現在の上限を示します。手動設定を解除するには「自動に戻す」を選びます。どちらの変更も「適用して再読み込み」を押すと、そのモデルを使うすべてのチャットに反映されます。会話の履歴は残ります。

以下は、現在のモデルの上限を65,536トークンにする例です。APIキーを設定している場合は各リクエストに認証ヘッダーを付けてください。

```powershell
$url = 'http://127.0.0.1:18080/v1/model/context'
$current = (Invoke-RestMethod $url).context
$body = @{ model = $current.model; max_context = 65536 } | ConvertTo-Json
$result = Invoke-RestMethod $url -Method Post -ContentType 'application/json' -Body $body
while ($result.operation.switching) {
    Start-Sleep -Seconds 1
    $result = Invoke-RestMethod $url
}
$result.context
if ($result.operation.error) { Write-Warning $result.operation.error }
```

- 自動に戻すには、同じ例で `max_context = 'auto'` を指定します。通常のチャットリクエストでは変更されません。
- `GET /v1/model/context` の `context` には、モデル名、設定値 `requested`、モデル上限 `model_limit`、読み込み後の実効上限 `allocated_tokens`、変更中の値 `pending` が入ります。読み込み前や変更中の実効上限は `null` です。実効上限の全量を常にVRAMに確保するわけではありません。
- 変更時は `202` を返し、モデルを再読み込みします。成功後にモデル別に保存され、APIの再起動後も有効です。このAPIを共有する全クライアントに反映されます。同じ設定なら `200` を返し、再読み込みしません。
- 範囲外の指定は `400`、生成中や対象モデルが変わった場合は `409` です。再読み込み中の推論は `503` になります。読み込みに失敗した場合は `operation.error` と復元結果 `operation.rolled_back` を確認してください。

## TinyStrata を開発する理由

PC パーツの価格が上昇するなか、ハイエンド PC を組むことは、多くの人にとってますます難しくなっています。

そこで TinyStrata は、RTX 3060 クラス以上のグラフィックボードを搭載した PC で、AI をローカルで高速に動かすために作られました。30B 級の比較的小さな MoE モデルを、できるだけ速く動かすことに注力しています。

主な対象は、**VRAM が 8–24 GB、システム RAM が 32 GB 以下**の PC です。この範囲は、グラフィックボードを搭載した PC で最も一般的な構成に当たると考えています。

TinyStrata は Strata を基盤に、限られた VRAM でも 30B 級の MoE モデルを高速に動かせるよう、GPU メモリの効率的な活用に取り組んでいます。これにより、長い会話や文書も手元の PC で扱える環境を目指しています。

開発は Windows 上でのローカル推論と API 提供に集中しています。

ハードウェアに応じて推論・メモリ設定を自動選択するため、複雑な設定や手動調整をせずに API を使い始められます。

## 対象モデル

一般的なグラフィックボードを搭載した PC での速度・省メモリ性・回答品質のバランスを重視し、[Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) を既定のモデルとしています。比較的小さな MoE モデルに注力し、**Qwen4 35B-A3B、Gemma 4 26B-A4B-it、LFM2.5-24B-A2B、Clover-35B-A3B-Preview、Inkling 2 Mini、Tiel Coder 35B-A3B にも対応しています**。

**Qwen3.6-35B-A3B UD-IQ3_XXS** は、固定版の [Unsloth MTP GGUF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/blob/5bc3e238d916f48a861bac2f8a1990a0e9b7e98d/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf) を使います。ダウンロードは 2 ファイル、合計約 **15.0 GB** です。MTP の重みを含む言語モデルが **14.1 GB**、ビジョンプロジェクタ（`mmproj-F16.gguf`）が **0.9 GB** です。

**Qwen4 35B-A3B UD-IQ3_XXS** は推論や長文の読み取りに適したモデルです。Qwen4 対応の Windows ランタイムで「モデル管理」からダウンロードし、チャットのモデル選択から使えます。モデル本体と F16 ビジョンプロジェクタは合計 **約29.63 GB** です。TinyStrata はトークナイザーとエンジン用データ、本体に含まれる MTP の重みをローカルで準備します。新規プロファイルの既定は **MTP1・GPU での画像入力・INT8 KV** です。VRAM **8／12／16 GB 以上**に対してコンテキスト上限を **64K／128K／256K** に設定し、必要に応じて KV の実領域を増やします。 [現在の Unsloth 固定版](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/9bf175881f7277a5721b020e78d42b0983b07cb1) · [MTP 更新の検証](benchmark/results/qwen4-mtp-dec08-blackwell-v3.md) · [初回検証時のファイル](benchmark/results/qwen4-merge-validation-20261204.md#pinned-artifacts)

Windows 向けのビルド対象は CUDA の SM86・SM89・SM120 と Radeon RDNA 4 の `gfx1200`・`gfx1201` です。RTX 3060 12 GB、RX 9060 XT 16 GB、RTX PRO 4000 Blackwell SFF 24 GB では実モデルを検証しました。GPU や導入経路ごとの検証範囲は記録を参照してください。 [Qwen4 の検証とベンチマーク](benchmark/results/qwen4-merge-validation-20261204.md)

**同じ資料に繰り返し質問する場合**は、Qwen4 の `config-qwen4.json` の `env` に `"STRATA_CACHE_SHORT_PREFIX": "1"` を追加し、エンジンを再起動すると、最後の質問の直前までの計算を再利用できます。資料と質問は別々のメッセージにし、資料までの内容は毎回同じにしてください。初回や会話の切り替えではかえって遅くなることがあるため、既定では無効です。

この機能は CUDA・HIP 版で、質問の前に新しく読み込む部分が 1,024 トークン以上あり、質問がその 4 分の 1 以下かつ 1,024 トークン以下のときに働きます。画像付きの要求や `strata_checkpoint: false` を指定した要求では追加の保存を行いません。読み込みを区切る位置が変わるため、回答が変わる場合があります。

**Gemma 4 26B-A4B-it QAT Q4_0** は、[Google 公式の本体・ビジョンプロジェクタ](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf) と、[対応する Unsloth の QAT MTP アシスタント](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF/blob/7b92b5b28818151e8669af2e45e88d6086f490dd/mtp-gemma-4-26B-A4B-it.gguf) を使います。ダウンロードは 3 ファイル、合計 **15.886 GB** です。本体が **14.439 GB**、プロジェクタが **1.195 GB**、アシスタントが **0.252 GB** です。

Gemma はエキスパートの配置と一時バッファの条件が合うとき、新しい画像の前後にある長いテキストをまとめて処理し、重みを再利用します。GPU に常駐するエキスパートが少ない場合は従来の方法で処理します。[上流の変更点、8／12／16 GiB での測定と復旧試験](benchmark/results/upstream-refresh-20261111.md)

**LFM2.5-24B-A2B Q4_K_M** は、公式の [LiquidAI GGUF](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-GGUF) を使います。ダウンロードは言語モデルの 1 ファイルで、**14.53 GB** です。

**Clover-35B-A3B-Preview IQ3_XXS** は、[AtomicChat 配布の GGUF](https://huggingface.co/AtomicChat/Clover-35B-A3B-Preview-GGUF/blob/4f7e2918e5315634d9d9720ea4f6e8a9a627a875/Clover-35B-A3B-Preview-AD-IQ3_S-IQ3_XXS.gguf) を既定で使います。エキスパートの **gate/up は IQ3_XXS、down は IQ3_S** です。本体は **15.515 GB** で、Clover 専用のトークナイザーと学習済みの双方向 GDN の追加重みを保持しています。CUDA・HIP 版ではコンテキスト容量を最大 **256K** に拡張します。[公式 Clover の公称上限は 128K](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview/blob/main/config.json) で、128K を超える長文全般の回答品質は未評価です。公式 Clover はテキスト専用ですが、TinyStrata は Qwen3.6 の ビジョンプロジェクタ を流用して画像入力に対応します。ビジョンプロジェクタ は **0.899 GB**、合計 **16.414 GB** で、Qwen 用にダウンロード済みなら再利用します。`run-api.bat --model-family clover` で選択でき、新規の単独プロファイルではポート **18083** を使い、設定は `config-clover.json` に保存します。 Intel 版は因果生成 D0 に対応し、コンテキスト上限は **128K** です。

CUDA・HIP 版の Clover プロファイルは、ドラフトを使わない因果生成 D0（`--clover-mode causal --clover-draft 0`）と MT1（`STRATA_IQ_MT_MIN=1`）を既定とします。KV の既定（`--kv-type clover-auto`）は、Ada 以降の CUDA GPU でネイティブ FP8 Attention が利用できる場合に FP8 を選びます。それ以外は INT8 です。明示した KV 形式が優先されます。exact 自己投機 D3 は任意で選べます（`--clover-mode self-spec --clover-draft 3 --clover-accept exact`）。有効にする前に、使う環境で因果生成との速度を比較してください。画像エンコーダは既定で GPU に常駐し、`--vision cpu` で CPU、`--vision no` で無効にできます。画像入力は因果生成と exact 自己投機に対応し、ブロック拡散・閾値採用には `--vision no` が必要です。LowConfidence 方式のブロック拡散と閾値による近似採用は、明示的に選ぶ実験的な機能です。[生成方式の設定](benchmark/README.md#実行方法)を参照してください。

CUDA・HIP 版の Clover では反復 lookup も任意で使えます。`--clover-lookup N` は提案するトークン数の上限 **0～7** を指定し、**既定は 0（無効）** です。入力・履歴にある続きをコピーして候補とし、同じペナルティを適用した因果モデル全体で検証します。因果 D0・温度 0 が必要で、画像にも対応します。使う入力で **3**・**7** を試してください。[測定結果と一致検証の範囲](benchmark/results/clover-lookup-20261107.md)を参照してください。 一致区間が 8 トークン未満なら提案は最大 3 トークンに抑え、4～7 トークンの提案には 8 トークン以上の一致が必要です。

**Tiel Coder 35B-A3B UD-IQ3_XXS** は、Ornith-1.5 を基にした [Tiel の MTP GGUF](https://huggingface.co/peculiar-ragdoll/Tiel-Coder-35B-A3B-GGUF-MTP) を使います。本体は **13.601 GB**、専用の Ornith ビジョンプロジェクタは **0.903 GB**、合計 **14.503 GB** です。専用の tokenizer と Sharp chat template を保持し、Qwen35MoE の実行経路を共有しながらモデル設定を分けて保存します。チャットのモデル選択で **Tiel Coder** を選ぶか、`run-api.bat --model-family tiel` で起動できます。単独プロファイルのポートは **18084**、設定は `config-tiel-coder.json` です。サンプリングの既定は作者の指定に合わせた `temperature 1.0`、`top_p 0.95`、`top_k 20` で、作者のコーディング評価では温度 **0.6** を使っています。MTP の既定は **3** です。`--mtp 0` で無効に、`--mtp 1` で短いドラフトに変更できます。

CUDA・HIP 版の Qwen・Gemma・Clover・LFM・Tiel Coder はいずれも、空き VRAM に合わせたエキスパートキャッシュ、システム RAM を使った CPU でのエキスパート計算、入力時の重みのストリーミング、CUDA Graph に対応しています。共通の API と起動中のモデル切り替えを利用でき、設定はモデルごとに保存します。モデルが選んだエキスパートは省略しません。また、最大コンテキスト容量を変えずに、会話の長さに応じて KV の物理メモリを自動で増やせます。 以下の機能と VRAM 容量の表は CUDA・HIP 版を対象としています。Intel 版は起動時の空きメモリに応じて KV の容量を決めます。

**Inkling 2 Mini** は専用のループ型 MoE エンジンと画像エンコーダを使います。[固定版の Unsloth UD-IQ3_XXS](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/19bf97a66719d0165f6f8082a9d59581912a3863/Inkling-2-Mini-UD-IQ3_XXS.gguf) と [Strata の画像用ファイル](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata/tree/04996a1e2c45009b6a04f2af126cb6bdb2ba3587) を合わせて **約12.30 GB** です。現行版はモデル管理からダウンロードできます。`run-api.bat --model-family inkling2` で単独の API プロファイルを起動できます（ポート **18086**）。思考の既定は **中**です。DSpark は対応する重みを `--draft-model` で指定すると選べます。対応する配布ビルドは CUDA と HIP です。

[InklingのRTX 3060ベンチと経路比較](benchmark/results/inkling2-rtx3060-route-parity-20261125.md)

CUDA・HIP のディスクリート GPU では、Inkling も VRAM **8／12／16 GB 以上**に応じて **64K／128K／256K** を自動設定の目安にします。標準の起動経路では KV に必要な GPU メモリを見積もってから Expert を配置します。Windows で 16 GB の RDNA 4 GPU（gfx1200／gfx1201）を1枚使い、自動配置を選ぶと、会話が伸びるにつれて KV の実領域を GPU に確保し、空き領域を Expert に使います。コンテキスト上限、確保済みの KV 行数、現在の Expert 配置は API で確認できます。

通常のGPU優先設定では、CUDAのAda以降とディスクリートRDNA 4で**FP8 KV**、CUDAのAmpereで**INT8 KV**を選びます。VRAM容量とコンテキスト長はメモリ確保とExpert配置に使います。16〜24 GBのAda以降のCUDA GPUでは、条件を満たす単一GPU・256K設定で未使用のKV行をExpertに貸し出せます。生成には融合型Flash-GQAを使います。

[RX 9060 XT の Inkling ベンチマーク](benchmark/results/inkling2-rx9060-xt-20261127.md)

画像入力を有効にしたCUDA・ディスクリートHIPでは、KVとExpertの配置を決める前に画像エンコーダーをGPUに載せます。画像の作業領域がVRAMに収まらない場合はCPUで処理します。CUDA版は画像パックの重みの精度を維持し、FP32で演算します。AttentionとMLPは同じ作業領域を使い回します。WindowsのNVIDIA環境では、CUDAの空き容量を使い、ドライバーから専用VRAMの空き容量を取得できる場合は、その値も上限にします。

CUDAのsm_86・12 GB級・128Kの自動設定では、VRAMに余裕があれば入力を1,024トークンずつ処理します。CUDAでは `--kv-type fp16`／`int8`／`fp8`、HIPでは `fp16`／`fp8` を明示指定できます。

| 機能 | [Qwen3.6](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | [Gemma 4](https://huggingface.co/google/gemma-4-26B-A4B-it) | [LFM2.5](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B) | [Clover](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview) | [Tiel Coder](https://huggingface.co/peculiar-ragdoll/Tiel-Coder-35B-A3B-GGUF-MTP) |
| --- | --- | --- | --- | --- | --- |
| 最大コンテキスト | 256K | 256K | 128K | 256K（拡張） | 256K |
| 画像入力 | 対応（画像エンコーダは既定で GPU 常駐） | 対応（画像エンコーダは既定で GPU 常駐） | なし | 対応（TinyStrata 拡張・既定で GPU 常駐） | 対応（画像エンコーダは既定で GPU 常駐） |
| MTP | 3 | 3 | なし | なし（exact 自己投機 D3 は任意選択） | 3 |
| KV 形式 | FP32 / INT8 / ネイティブ FP8 | FP16 / INT8 / ネイティブ FP8（実験的） | FP16 / INT8 / ネイティブ FP8 | FP32 / INT8 / ネイティブ FP8 | FP32 / INT8 / ネイティブ FP8 |
| KV の自動選択（既定） | FP8 → INT8 | INT8 | FP8 → INT8 | 対応する CUDA では FP8、ほかは INT8 | FP8 → INT8 |

Clover の画像入力は TinyStrata の拡張で、公式 Clover の機能ではありません。

表のモデル名は公式モデルカードへのリンクです。**FP8 → INT8** は、GPU とコンパイル済みカーネルが対応していれば FP8 KV とネイティブ FP8 Attention（NVIDIA では Tensor Core、AMD RDNA 4 では WMMA）を使い、非対応なら INT8 を使うことを示します。KV の精度と GGUF の重みの量子化は別のものです。低精度の KV では、FP32（Qwen）や FP16（Gemma・LFM）と回答が変わる場合があります。

Gemma の既定は INT8 です。ネイティブ FP8 は実験的な機能で、`run-api.bat --model-family gemma4 --kv-type fp8-mma` で明示的に選択できます。

**コンテキスト容量の自動選択**は、下表のように GPU の総 VRAM を基準とし、空き VRAM はエキスパートキャッシュの容量に反映されます。`--max-context N` を指定した場合は、その値を優先します。

| GPU の総 VRAM（目安） | Qwen3.6 / Gemma 4 / Clover / Tiel Coder | LFM2.5 |
| --- | ---: | ---: |
| 8 GB | 64K | 64K |
| 12 GB | 128K | 128K |
| 16 GB 以上 | 256K | 128K |

ドライバーによる容量表示の差を見込んでいるため、16 GB の GPU が 15.x GiB と表示されても、Qwen・Gemma・Clover・Tiel Coder では 256K が選択されます。

<details>
<summary>追加モデルの実行ファイルがない場合の手動ビルド</summary>

CUDA を導入した x64 Visual Studio 開発者ターミナルで、このリポジトリから実行してください。

```powershell
cmake -S . -B ..\TinyStrata-work\build -DTINYSTRATA_BACKEND=CUDA
cmake --build ..\TinyStrata-work\build --config Release --target tinystrata-gemma4 tinystrata-lfm2 --parallel 4
```

Gemma は `run-api.bat --model-family gemma4`（既定ポート 18082）、LFM は `run-api.bat --model-family lfm2`（既定ポート 18081）で起動できます。

</details>

## 実測速度 — Qwen3.6

2026-12-05にRTX PRO 4000 Blackwell SFF 24 GBで全7モデルをアプリの既定設定で各4回測定しました。 [生成・4K／16K入力・画像の結果](benchmark/results/rtx-pro-4000-blackwell-sff-v3-20261205.md)

**容量別測定（2026-11-12）** [当時の5モデルの24／16／12／8 GB条件](benchmark/results/rtx-pro-4000-blackwell-sff-20261112.md)。採用済みの既定KV経路と実VRAM予約を使い、各条件1回、生成・4K／16K入力・画像入力を測定しています。以下の過去のKV比較表とは測定回数・条件を区別します。

**2026-11-03** に Windows、RTX PRO 4000 Blackwell SFF Edition（24 GB）、Ryzen 9 7945HX3D、システム RAM 64 GB、固定の Unsloth MTP UD-IQ3_XXS モデルで計測しました。画像エンコーダを GPU に常駐させた状態で API を使用し、思考・当時のモデル既定のサンプリング（温度 0.7）・MTP 3 を有効にしています。入力チャンクとエキスパート配置は自動選択、コンテキスト容量は各 VRAM クラスに合わせた設定です。ハイブリッド CUDA Graph は既定の無効設定、通常の全 GPU 実行時の CUDA Graph は有効です。

| VRAM 条件 | コンテキスト容量 | INT8 生成 | ネイティブ FP8 生成 | 備考 |
| --- | ---: | ---: | ---: | --- |
| 24 GB | 256K | 141.52 tok/s | 134.41 tok/s | VRAM にすべての重みを常駐 |
| VRAM を約 16 GB に制限 | 256K | 103.69 tok/s | 105.15 tok/s | GPU と CPU でエキスパートを計算 |
| VRAM を約 12 GB に制限 | 128K | 92.89 tok/s | 94.74 tok/s | GPU と CPU でエキスパートを計算 |
| VRAM を約 8 GB に制限 | 64K | 67.17 tok/s | 69.95 tok/s | GPU と CPU でエキスパートを計算 |

同じ 3 種類の入力文を FP8・INT8 の各設定で 2 回ずつ使い、モデル既定のサンプリングで毎回、思考を含む 128 トークンを生成しました。速度は総生成トークン数を総デコード時間で割った値で、読み込み・入力処理は含みません。コンテキストはキャッシュ容量です。VRAM を制限した行は、同じ 24 GB GPU 上で別途 8・12・16 GiB を確保し、各 VRAM クラスに合わせたコンテキスト容量を設定した条件で、物理的な 16/12/8 GB GPU の測定ではありません。

INT8 と FP8 を交互に各 4 回独立起動し、各起動で 3 入力を 2 回ずつ・毎回 128 トークン生成する条件で計測しました（詳細は[直接比較](benchmark/results/qwen-kv-direct-20261103.md)）。

[Basalt を参考にした CPU 処理・Clover GPU・チェックポイントの比較](benchmark/results/basalt-adoption-20261105.md#日本語)も掲載しています。Expert 予算などを制御した対照実験で、上の通常ベンチ表とは別条件です。

[Basaltの過去コミットの追加検証](benchmark/results/basalt-history-20261107.md#日本語)に、バイト読み出し・CPU停止監視の修正、見送った待機削減案、Radeonでの対照計測を記録しています。大幅な高速化を示す結果ではありません。

Windows HIPでは、Qwen・Clover・Tielのハイブリッド生成で、検証済みの共有ホストメモリからCPU計算結果をGPUへ渡します。RDNA 4（gfx1200、gfx1201）のINT8 Cloverは、8K以降の1トークン単位の因果生成でKV読み出しも共有します。[8／12／16 GiB条件の対照計測と採否](benchmark/results/other-models-20261110.md)を掲載しています。

[CloverのGDN融合の計測](benchmark/results/gdn-chain-20261105.md#日本語)では、全GPU常駐とExpert予算固定のハイブリッド経路を比較しています。Qwenの既定経路は維持します。

[ハイブリッド実行のCPU結果統合と、実測に基づくワーカー数の調整](benchmark/results/basalt-remaining-20261105.md#日本語)
も掲載しています。過去のベンチマーク表はそのまま残しています。

[VRAM制限時の一時バッファ選択](benchmark/results/portable-hybrid-20261105.md#日本語)
についても、別条件の対照実験を掲載しています。

## 実測速度 — Gemma 4

同じ Windows PC（システム RAM 64 GB）で、Gemma 4 26B-A4B-it QAT Q4_0 と対応する QAT MTP アシスタントを使って計測しました。画像エンコーダを GPU に常駐させた状態で API を使用し、MTP 3・CUDA Graph・モデルごとの既定の思考とサンプリングを有効にし、コンテキスト容量は各 VRAM クラスに合わせ、入力チャンクとエキスパート配置は自動選択しています。

ネイティブ FP8・INT8 は **2026-10-27** の測定値です。

| VRAM 条件 | コンテキスト容量 | INT8（既定） | ネイティブ FP8（実験的） | 備考 |
| --- | ---: | ---: | ---: | --- |
| 24 GB | 256K | 115.89 tok/s | 115.46 tok/s | INT8 / FP8: エキスパートを GPU で計算 |
| VRAM を約 16 GB に制限 | 256K | 102.83 tok/s | 100.86 tok/s | INT8 / FP8: GPU と CPU でエキスパートを計算 |
| VRAM を約 12 GB に制限 | 128K | 85.53 tok/s | 91.71 tok/s | INT8 / FP8: GPU と CPU でエキスパートを計算 |
| VRAM を約 8 GB に制限 | 64K | 52.98 tok/s | 55.09 tok/s | INT8 / FP8: GPU と CPU でエキスパートを計算 |

同じ 3 種類の入力文を FP8・INT8 の各設定で 2 回ずつ使い、モデル既定のサンプリングで毎回、思考を含む 128 トークンを生成しました。速度は総生成トークン数を総デコード時間で割った値で、読み込み・入力処理は含みません。コンテキストはキャッシュ容量です。VRAM を制限した行は、同じ 24 GB GPU 上で別途 8・12・16 GiB を確保し、各 VRAM クラスに合わせたコンテキスト容量を設定した条件で、物理的な 16/12/8 GB GPU の測定ではありません。

## 実測速度 — LFM2.5

同じ Windows PC（システム RAM 64 GB）で、公式 LFM2.5-24B-A2B Q4_K_M を使い、MTP・Vision なしで計測しました。CUDA Graph とモデルごとの既定の思考・サンプリングを有効にし、コンテキスト容量は各 VRAM クラスに合わせ、入力チャンクとエキスパート配置は自動選択しています。

ネイティブ FP8・INT8 は **2026-10-27** の測定値です。

| VRAM 条件 | コンテキスト容量 | INT8 | ネイティブ FP8（既定） | 備考 |
| --- | ---: | ---: | ---: | --- |
| 24 GB | 128K | 143.85 tok/s | 148.61 tok/s | INT8 / FP8: エキスパートを GPU で計算 |
| VRAM を約 16 GB に制限 | 128K | 138.14 tok/s | 139.22 tok/s | INT8 / FP8: GPU と CPU でエキスパートを計算 |
| VRAM を約 12 GB に制限 | 128K | 115.61 tok/s | 117.90 tok/s | INT8 / FP8: GPU と CPU でエキスパートを計算 |
| VRAM を約 8 GB に制限 | 64K | 79.74 tok/s | 81.39 tok/s | INT8 / FP8: GPU と CPU でエキスパートを計算 |

同じ 3 種類の入力文を FP8・INT8 の各設定で 2 回ずつ使い、モデル既定のサンプリングで毎回、思考を含む 128 トークンを生成しました。速度は総生成トークン数を総デコード時間で割った値で、読み込み・入力処理は含みません。コンテキストはキャッシュ容量です。VRAM を制限した行は、同じ 24 GB GPU 上で別途 8・12・16 GiB を確保し、各 VRAM クラスに合わせたコンテキスト容量を設定した条件で、物理的な 16/12/8 GB GPU の測定ではありません。

## 実測速度 — Clover

**2026-11-02** に Windows、RTX PRO 4000 Blackwell SFF Edition（24 GB）、Ryzen 9 7945HX3D、システム RAM 64 GB、Clover Preview IQ3_XXS で計測しました。因果実行 D0・思考・画像エンコーダの GPU 常駐を有効にしています。CPU ワーカー数・入力チャンク・Expert 配置は自動で、環境変数は `STRATA_IQ_MT_MIN=1` と `STRATA_EXP_MODE=8` です。

| VRAM 条件 | コンテキスト容量 | INT8 生成 | ネイティブ FP8 生成 | 備考 |
| --- | ---: | ---: | ---: | --- |
| 24 GB | 256K | 91.61 tok/s | 94.67 tok/s | エキスパート（GiB） INT8 12.34 → 12.34、FP8 12.34 → 12.34 |
| VRAM を約 16 GB に制限 | 256K | 58.16 tok/s | 58.17 tok/s | エキスパート（GiB） INT8 6.55–6.60 → 6.07–6.22、FP8 6.55–6.60 → 6.11–6.19 |
| VRAM を約 12 GB に制限 | 128K | 51.31 tok/s | 50.89 tok/s | エキスパート（GiB） INT8 3.08–3.18 → 2.80–3.04、FP8 2.94–3.18 → 2.80–3.04 |
| VRAM を約 8 GB に制限 | 64K | 不安定（成功 3/4） | 39.75 tok/s | エキスパート（GiB） INT8 0.00 → 0.00 (3/4)、FP8 0.00 → 0.00、INT8・FP8 とも生成時のエキスパートは CPU、密行列演算と入力ストリーミングは GPU |

KV／VRAM の各条件で独立起動を 4 回試み、v1 の入力・サンプリング・計時方法を使いました。表の数値は 4 回とも成功した条件で、起動失敗や成功・失敗の混在は明示しています。標準 v1 と当時の配布版の既定である因果 D0／INT8 とは別の比較条件です。Expert キャッシュは成功した起動の実割当範囲を起動時 → 16K 入力後の順に示します。[全測定値と条件](benchmark/results/rtx-pro-4000-blackwell-sff.md)。

制限した行は、同じ 24 GB GPU 上で別途 8・12・16 GiB を確保して書き込み、コンテキスト容量を 256K／256K／128K／64K に設定したものです。物理的な 16／12／8 GB GPU の測定ではありません。今回のチャンク自動設定は、先に示したチャンク 2048 固定のローカル調整とは別条件です。

## 実測速度 — AMD Radeon（HIP）

下表は [固定 v1 の計測条件](benchmark/README.md#実行方法) による比較で、Clover には exact D3 の派生条件を使います。値の順序は生成／4K 入力／16K 入力（tok/s）です。ハードウェア、ドライバー、エンジンのコミット、設定、全項目は [GPU ごとの測定記録](benchmark/results/) で確認できます。

**RX 9060 XT のベンチマーク**　[アプリ既定の v3 と Inkling 拡張（2026-11-28）](benchmark/results/rx-9060-xt.md#standard-v3-benchmark-2026-11-28) · [旧 INT8 固定 v2](benchmark/results/rx-9060-xt.md#standard-v2-benchmark-2026-11-28)

保存した設定での過去の測定もあります。[2026-11-11（6 モデル）](benchmark/results/rx-9060-xt.md#current-saved-settings--2026-11-11-six-models--one-pass) · [2026-11-09](benchmark/results/rx-9060-xt.md#current-saved-settings--2026-11-09-one-pass)

| GPU | Qwen3.6 UD-IQ3_XXS | Gemma 4 QAT Q4_0 | LFM2.5 Q4_K_M | Clover IQ3_XXS（exact D3・GPU 画像処理） |
| --- | ---: | ---: | ---: | ---: |
| [RX 9060 XT](benchmark/results/rx-9060-xt.md) | 82.95 / 895.98 / 808.59 | 78.07 / 2482.20 / 2338.68 | 93.14 / 2062.80 / 1694.56 | 41.67 / 942.27 / 892.94 |
| [RX 9070 XT](benchmark/results/rx-9070-xt.md) | 89.11 / 1056.20 / 1383.33 | 87.81 / 2977.93 / 3667.40 | 102.67 / 2601.75 / 2531.47 | 39.86 / 888.74 / 1215.40 |

この Clover の計測は画像エンコーダ GPU 常駐の exact D3・INT8・MT1 で、D3 は現在のアプリの既定ではありません。画像の最初の出力／完了は **2.43／4.54 秒** (RX 9060 XT), **2.61／5.47 秒** (RX 9070 XT)、Expert キャッシュは **7.32–8.10 → 7.18–7.95 GiB** (RX 9060 XT), **6.84 → 6.70 GiB** (RX 9070 XT)（起動直後 → 16K 入力後）です。[条件・画像検証](benchmark/results/rx-9060-xt.md#clover-vision-with-exact-d3-2026-11-01)。

**Clover IQ3_XXS — RX 9060 XT（2026-11-01・Attention 共有前の記録）**

同じ規定入力を、128K コンテキスト・KV 段階確保・思考有効・CPU ワーカー数とチャンク自動で、各条件 4 回独立に API を起動して測りました。この過去計測の exact 行は別枠の variant、因果生成 INT8 の行は当時の画像なし設定で測った固定 v1 の対照です。Expert キャッシュは起動時 → 16K 入力後、単位は GiB です。

| 条件 | KV | 短文生成 tok/s | 4K 入力 tok/s | 4K 入力後の生成 tok/s | 16K 入力 tok/s | 16K 入力後の生成 tok/s | Expert キャッシュ GiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 因果・標準（対照） | INT8 | 41.27 | 962.29 | 38.05 | 877.43 | 35.68 | 9.98 → 9.83 |
| 因果・MT1（対照） | INT8 | 40.64 | 962.21 | 36.99 | 877.58 | 35.77 | 9.98 → 9.83 |
| exact 自己投機 D3（任意選択） | INT8 | 49.39 | 963.95 | 33.06 | 878.30 | 33.83 | 9.98 → 9.83 |
| exact 自己投機 D3 | FP8（任意選択） | 46.11 | 959.49 | 28.94 | 872.02 | 18.00 | 9.98 → 9.83 |

ここまでは Attention 共有前の対照計測です。現在の HIP 版 Clover の既定は因果 D0・INT8 KV・MT1 で、exact D3 は任意選択です。過去の D3 の数値は現在の既定設定での測定値ではありません。ブロック拡散と閾値による近似採用は実験的な機能です。[詳細設定・品質確認](benchmark/results/rx-9060-xt.md#clover-hip-int8-query-sharing-2026-11-01)／[過去の IQ3 比較](benchmark/results/rx-9060-xt.md#clover-iq3-2026-10-31)／[過去の Q4_0 計測](benchmark/results/rx-9060-xt.md#clover-causal-and-native-block-diffusion-2026-10-31)。

**Clover HIP INT8 Attention 共有 — RX 9060 XT（2026-11-01・Vision 追加前の記録）**

INT8 KV、各条件で API を 4 回独立に起動し、交互に計測しました。短文の出力上限は 128、4K・16K・64K 入力後は 32 トークンです。以前の既定である因果生成の対照は通常の CPU Expert 演算（MT2）、D3 の両行は MT1 を使います。これは Vision 追加前で、画像エンコーダを常駐させていない計測です。D3 の行は、現在も任意選択できる D3・INT8・MT1 の設定です。[詳細条件・品質確認・結果](benchmark/results/rx-9060-xt.md#clover-hip-int8-query-sharing-2026-11-01)。

| 条件 | 短文生成 tok/s | 4K 入力後の生成 tok/s | 16K 入力後の生成 tok/s | 64K 入力後の生成 tok/s | 64K 入力 tok/s | Expert キャッシュ GiB：起動時 → 64K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 因果 MT2（以前の既定・対照） | 41.16 | 38.04 | 36.40 | 24.11 | 662.52 | 9.98 → 9.35 |
| exact D3 MT1（Attention 共有なし・対照） | 49.78 | 33.35 | 34.11 | 17.51 | 663.12 | 9.98 → 9.35 |
| exact D3 MT1（Vision 追加前） | 49.49 | 34.87 | 39.30 | 26.62 | 664.65 | 9.98 → 9.35 |

## 実測速度 — Intel Arc B390

Gemma・LFM・Clover は、テキスト専用の計測でモデルごとに 4 回起動し、合計 96 件を測定しました。条件は `standard: false`、シード 1234、コンテキスト 32,768、INT8 KV、MTP 0 です。Gemma と LFM は `4ad31e7`・チャンク 512、Clover は `f14cf6e`・チャンク 1,024 です。

| モデル | 生成 tok/s | 4K 入力 tok/s | 16K 入力 tok/s |
| --- | ---: | ---: | ---: |
| Gemma 4 | 13.16 | 395.16 | 352.99 |
| LFM2.5 | 23.12 | 189.30 | 177.11 |
| Clover D0 | 18.69 | 201.83 | 190.73 |

この 3 モデルは [生成速度の目標（30～40 tok/s）](https://github.com/kbc20f11/TinyStrata/issues/11) に届いていません。画像入力と固定 v1 の全項目は対象外です。別途、Gemma と LFM では短文・4K・16K の資料訂正とコードの回答を確認しました。[計測値、実行ファイルのハッシュと検証範囲](benchmark/results/intel-models-text-20261115.json)

**旧版 c36 での Qwen3.6・Tiel Coder の参考値**　4 回起動・各 2 周、シード 1234、コンテキスト 32,768、チャンク 1,024、INT8 KV、MTP 3、画像なしの条件です。`f14cf6e` の再測定値とは区別してください。

| モデル | 生成 tok/s | 4K 入力 tok/s | 16K 入力 tok/s |
| --- | ---: | ---: | ---: |
| Qwen3.6 | 32.88 | 307.12 | 274.02 |
| Tiel Coder | 25.77 | 237.61 | 217.97 |

Tiel の生成速度は 30 tok/s 未満でした。[2026-11-14 の測定記録](benchmark/results/intel-review-20261115.json) と比べ、生成の差は小さく、4K／16K の入力速度はほぼ横ばいでした。測定時期が異なるため、個別の最適化の効果はこの差だけでは判断できません。[検証条件と制約](https://github.com/kbc20f11/TinyStrata/issues/19)

## どのプロジェクトを使うべきか

| 目的とハードウェア | プロジェクト |
| --- | --- |
| 一般的なグラフィックボードを搭載した、**VRAM が 8–24 GB、システム RAM が 32 GB 以下**の **Windows** PC で、[対象モデル](#対象モデル) を使いたい。 | TinyStrata（**Windows 専用**、開発中） |
| **RTX 3060 クラス以上の GPU** と **64 GB 以上のシステム RAM** の両方を備えている。 | [Strata（上流プロジェクト）](https://github.com/Niko1221/Strata) をお勧めします。 |
| **生成状況をリアルタイム表示するチャット UI** を使いたい。 | TinyStrata の [UI ありインストーラー](install-ui.ps1)。 |

## メモリの分担 — Qwen3.6

ここでは CUDA・HIP 版のメモリ配置を説明します。Intel の共有メモリでは、[重みを 1 か所に保持し、起動時に KV 領域を確保します](https://github.com/kbc20f11/TinyStrata/issues/19)。

MoE モデルには、トークンごとに選ばれる小さなニューラルネットワークである**エキスパート**（Experts）が多数含まれています。TinyStrata は、できるだけ多くのエキスパートを GPU メモリ（VRAM）に保持します。生成中は、選択されたエキスパートがキャッシュされていない場合、システム RAM を使って CPU で計算できます。大きな入力バッチを処理するときは、代わりに RAM から一時的な GPU バッファへエキスパートの重みをストリーミングできます。モデルが選択したエキスパートは計算から除外されません。

ダウンロードするモデルファイルは合計約 **15.0 GB** です。言語モデル（MTP の重みを含む）が **14.1 GB**、ビジョンプロジェクタ（`mmproj-F16.gguf`）が **0.9 GB** です。言語モデル全体を VRAM に収める必要はありません。GPU メモリには、ビジョンエンコーダと画像処理バッファ、会話の **KV キャッシュ**、モデルのその他の重み、一時計算バッファの領域も必要です。

![TinyStrata が GPU の VRAM とシステム RAM でメモリを分担する仕組み](assets/memory-sharing.png)

これは既定の GPU 画像処理モードでの配置の概念図であり、各領域のサイズが固定されているわけではありません。モデルを読み込むたびに、TinyStrata は言語モデルを読み込む前に GPU のビジョンエンコーダを起動してウォームアップし、その重みと作業バッファを常駐させます。その後、KV キャッシュの初期領域、その他の重み、作業バッファを確保し、残りの空き VRAM からエキスパートキャッシュの容量を決めます。Windows では CUDA の空きメモリと NVIDIA ドライバの専用 VRAM の空き容量を確認し、両方取得できた場合は小さい方を使います。

使用されるエキスパートが変わると、キャッシュの内容も変わります。既定の KV 自動拡張では、短い会話の間はエキスパートに多くの VRAM を使い、会話が伸びると KV に領域を返します。新しい短い入力に切り替わると、不要になった KV 領域をエキスパートキャッシュへ戻せます。`run-api.bat --kv-whole` で最大容量分を最初から確保する方式に切り替え、`run-api.bat --kv-grow` で自動拡張に戻せます。ほかのアプリケーションが VRAM を使うこともあります。

エキスパート配置時の余裕領域は、通常 768 MiB を目標とします。Qwen の `--kv-whole` モードでは、本家 Strata と同様に、本体の全エキスパートがあと少しで GPU に収まる場合は、高速化用の Q8 重みの複製を解放し、Attention のスコア用バッファがあれば縮小し、余裕領域を 256 MiB まで減らすことがあります。MTP のエキスパートは CPU でも処理できます。`--vram-reserve-mib N` で余裕領域を明示的に固定できます。これは配置時の目標であり、その後の空き容量を保証するものではありません。

通常、GPU に常駐するエキスパートが多いほど、CPU の処理は少なくなります。ハイブリッドモードでは、VRAM にキャッシュされたエキスパートの元になるコピーもシステム RAM に保持するため、VRAM を増やしても RAM 使用量が同じバイト数だけ減るわけではありません。OS やほかのアプリケーションが使う RAM も残してください。**RAM 容量**が多ければモデルデータを保持できますが、速度は CPU、RAM の帯域幅、GPU にも左右されます。Windows の「共有 GPU メモリ」は、TinyStrata が意図的に CPU でエキスパートを計算する仕組みとは異なります。

KV キャッシュは VRAM に保持され、このオフロードの仕組みではシステム RAM がエキスパートのデータを保持します。そのため、長い会話には、KV キャッシュに必要な十分な GPU メモリが引き続き必要です。

## 自動設定 — Qwen3.6

Intel 版は、起動時にコンテキスト容量に応じて KV を確保します。`auto` では重み読み込み後の空き RAM、コミット可能な容量、WDDM の予算を基に、KV と作業領域が収まる最大の容量を 2,048 トークン単位で選びます。上限は Qwen3.6・Tiel・Gemma が 262,144、LFM・Clover が 131,072 です。明示指定した容量が収まらないときは起動に失敗します。

Intel の共有 GPU メモリはシステム RAM の一部です。OS 用に 4 GiB の余裕を残します。エキスパートの表示が **GPU 100% / CPU 0%** なら、選ばれたすべてのエキスパートを GPU で計算します。[Intel 版の導入条件](#インストール方法)

以下は CUDA・HIP 版の自動設定です。KV、Attention、コンテキスト容量を自動で決めるため、VRAM 容量ごとに自分で設定を選ぶ必要はありません。

Qwen3.6 と LFM2.5 では、RTX 3060 で INT8 が選択されます。対応する RTX 40/50 シリーズと AMD RDNA 4 環境では、ネイティブ FP8 を自動選択します。エンジンは、GPU の世代だけでなく、コンパイル済みカーネルと GPU の機能も確認します。ネイティブ FP8 が利用できない場合、自動モードは INT8 を使用します。Gemma の既定は NVIDIA・AMD ともに INT8 です。起動時に速度や品質のベンチマークを実行することなく、対応する処理経路を選択します。

入力チャンクは、空き VRAM、コンテキスト容量、エキスパートが GPU に収まるかに基づき、ネイティブエンジンが起動時に 512・1024・2048・4096 トークンから選びます。大きなチャンクでは、入力処理中に RAM から GPU へ重みを転送する回数を減らせます。`run-api.bat --chunk N` でサイズを固定し、`run-api.bat --chunk auto` でネイティブの自動選択に戻せます。

コンテキスト容量は、入力と生成される出力を合わせた論理上限です。既定では、短い会話でも最大容量分を先に確保するのではなく、会話の長さに応じて KV の物理メモリを確保します。長い文書を処理するほど計算量が増え、最終的には KV に必要なメモリも増えます。

最大容量まで使った場合、Qwen の MTP レイヤーを含む INT8 KV だけで、**64K では約 0.71 GiB、128K では約 1.42 GiB、256K では約 2.84 GiB** が目安です。その他の重みや作業バッファは別途必要です。この実装では、ネイティブ FP8 の KV 保存容量は INT8 とほぼ同じです。利点はキャッシュ容量の大幅な削減ではなく、計算経路の違いにあります。

コンテキスト容量は GPU の総 VRAM から選択し、読み込み時に残る空き VRAM にエキスパートキャッシュを収めます。他のアプリが VRAM を使うほど、GPU に置けるエキスパートは少なくなります。入力がコンテキスト容量を超える場合、API は黙って切り詰めずに拒否します。

GGUF の重みの量子化と KV の精度は別のものです。選択されている UD-IQ3_XXS モデルは重みが圧縮されています。INT8 や FP8 は、会話のキャッシュと、その Attention 処理経路を表しています。KV の精度を下げると回答が変わる場合があるため、これらのモードは FP32 KV と同じ出力を保証しません。この実装では、見えているすべてのコンテキスト位置と、モデルが選択したすべてのエキスパートを保持します。

新しいランチャー構成では MTP 3 を使用します。MTP は数トークン先を提案し、メインモデルで検証します。生成を高速化できる場合がありますが、その効果は提案がどれだけ受理されるかによって変わります。検証はメインモデルのデコード動作を保つことを意図しています。ただし、数値計算の実行経路の違いによってトークンが変わる場合があるため、MTP を有効にした場合と無効にした場合で同じ出力になるとは限りません。

MTP は greedy 生成と温度付きサンプリングの両方に対応しており、反復・頻度・出現の各ペナルティも利用できます。サンプリング時は、メインモデルが検証の各行からトークンを選び、予測トークン列のうち先頭から一致した部分だけを採用します。

Qwen・Gemma では `--lookup-draft N`（提案トークン数の上限 **0～7**）と、実験的な `--mtp-auto 0|1` も任意で使えます。**どちらも既定は 0（無効）** です。lookup は入力・履歴にある続きを候補とし、通常の温度設定でも、既存の主モデルのサンプラーとペナルティで各トークンを検証します。選ばれた Expert はすべて計算し、近似採用や末尾の省略は行いません。既定は **MTP 3**、温度は **Qwen 1.0／Gemma 1.0** です。自動 MTP は一律に速くならないため無効のままです。固定 v1 とは別の[開発用の条件を揃えた測定と制約](benchmark/results/qwen-gemma-speculation-20261107.md)を参照してください。

CUDA 版 Qwen では、主モデルのエキスパートが GPU に常駐し、CUDA Graph が有効な MTP 1〜3 の実行で、データを並べ替える行列ベクトル演算の高速経路を自動使用します。`TINYSTRATA_Q36_MMVQ_IL=0` で従来の演算経路に戻せます。MTP は引き続き有効です。また、MTP の重み形式が MMQ 未対応でも、主モデルの入力処理は 128 行以上から MMQ を独立して選択できます。自動選択はエキスパート配置後に行い、作業領域と余裕容量が足りる場合に有効にします。主モデルを RAM と併用する構成では native の CPU/GPU 演算経路を使います。`TINYSTRATA_Q36_MAIN_MMQ=0` で従来の MMQ 選択に戻せます。[CUDA での条件を揃えた比較と検証結果](benchmark/results/qwen-cuda-20261103.md)。

CUDA 版 Qwen は、対応する SM80 以降の GPU で補償付き INT8 FDEC 生成を自動使用します。FP8・Clover は従来経路を維持します。今回の Blackwell 実機では、4K 入力後の生成が **114.24 → 149.14 tok/s** に改善しました。入力処理の取消後も完了したチャンクを保持します。[11月3日の採用結果・計測条件・品質確認](benchmark/results/fork-adoption-20261103.md#日本語)。

CUDA の Gemma/LFM は、同じモデル内のチャット復帰用キャッシュを **1024/512 MiB** の上限・退避2枠・ディスク保存なしで保持します。HIP の追加キャッシュは既定オフです。Gemma の CUDA アップロードバッファは1本256 MiBとなり、2本で **512 MiB** 削減します。LFM は1本512 MiBを維持します。

明示的な設定は自動選択より優先され、既存の手動設定も引き続き有効です。たとえば、`run-api.bat --kv-type int8` は INT8 に固定し、`run-api.bat --kv-type auto --max-context auto --expert-vram auto` は KV、コンテキスト、エキスパート配置を自動設定に戻します。

### エキスパート配置の学習 — Qwen3.6 / Clover / Tiel Coder

通常の Qwen・Clover・Tiel Coder の API 構成では、学習したエキスパートの順位をエンジンログと同じフォルダの `expert-profiles` に自動保存し、新しい入力の使用頻度から話題の変化に追従します。読み込み時の配置数は、現在のエキスパート容量設定と空き VRAM から決めます。保存時の GPU の配置数には固定しません。モデルファイルの属性・内容サンプルの識別子と量子化レイアウトが一致する場合だけ再利用します。無効・読み込み不能なファイルは通常の初期配置に戻り、読み取り専用などで保存に失敗しても、推論と既存の保存ファイルは維持します。

この配置ファイルに保存するのはエキスパートの順位だけです。プロンプト・中間活性・KV は含めず、モデルが選んだエキスパートも省略しません。配置が変わると CPU／GPU の丸め方によって生成トークンが変わる場合があり、同一出力は保証しません。

native 実行ファイルを直接使う場合は、`--expert-profile PATH --expert-topic-cache 1` で明示的に有効化し、`--expert-profile off --expert-topic-cache 0` で両方を無効にできます。ランチャー／API では、次のプロセス環境変数か、設定の `env` に同じ値を指定してください。

```powershell
$env:TINYSTRATA_Q36_EXPERT_PROFILE = 'off'
$env:TINYSTRATA_Q36_EXPERT_TOPIC = '0'
.\run-api.bat
```

## API サーバー

TinyStrata は OpenAI 互換の Chat Completions（`/v1/chat/completions`）と Responses（`/v1/responses`）API、および Anthropic 互換の Messages API（`/v1/messages`）を提供し、ストリーミング生成にも対応しています。オプションの TinyStrata UI、API クライアント、外部のフロントエンドから利用できます。

新しい構成では、モデルごとのサンプリング設定を使います。リクエストで指定した値が優先され、保存済みの手動設定も維持されます。

Qwen3.6 は[公式の思考モード・一般用途の推奨値](https://huggingface.co/Qwen/Qwen3.6-35B-A3B#best-practices)を使います。過去のベンチ表は測定時の温度 0.7 を保持し、固定 v1 の測定条件も変更しません。

| 設定 | Qwen3.6 | Gemma 4 | LFM2.5 | Clover |
| --- | ---: | ---: | ---: | ---: |
| `temperature` | 1.0 | 1.0 | 0.1 | 0.0 |
| `top_p` | 0.95 | 0.95 | 1.0 | 1.0 |
| `top_k` | 20 | 64 | 50 | 64 |
| `min_p` | 0.0 | 0.0 | 0.0 | 0.0 |
| `presence_penalty` | 1.5 | 0.0 | 0.0 | 0.9 |
| `frequency_penalty` | 0.0 | 0.0 | 0.0 | 0.0 |
| `repetition_penalty` | 1.0 | 1.0 | 1.05 | 1.05 |
| `enable_thinking` | true | true | true（常に有効） | true（無効化可） |
| `max_tokens`（思考を含む） | 32768 | 32768 | 32768 | 24576 |

API は、デフォルトで `http://127.0.0.1:18080` で待ち受けます。別のポートを使うには、インストール先の TinyStrata フォルダで `run-api.bat --port 18081` を実行してください。

### 残りのコンテキストに合わせて最大出力を調整する

TinyStrata のチャット画面では、自動調整が標準で有効です。外部アプリから同じ API を使う場合、初期設定では明示した最大出力が収まらないと HTTP 400 を返します。

起動時に `python run.py --fit-max-tokens` と指定すると、そのサーバーが動いている間はすべてのモデルで自動調整が有効になります。モデルの切り替えやコンテキスト容量の変更後も有効で、設定ファイルには保存しません。

`POST /v1/chat/completions` のリクエスト本文に `"fit_max_tokens": true` を加えると、そのリクエストだけ、入力後に残る容量に合わせて `max_tokens` または `max_completion_tokens` を引き下げます。指定した出力が収まるときは値を維持します。省略時と `false` のときはサーバーの設定に従います。

例えば、上限が65,536トークン、会話テンプレート・画像・ツールを含む入力が35,508トークンの場合、余白8トークンを残して最大出力を32,000から30,020に調整します。入力は切り捨てません。回答のための空きがない場合はエラーになります。Cloverのブロック生成では、最後のブロックも収まる範囲に調整します。

### API キー

この PC 内だけで使う場合、初期設定ではキーは不要です。本家 Strata の `STRATA_API_KEY` は TinyStrata の認証に使いません。TinyStrata でも認証が必要な場合は、専用の環境変数 `TINYSTRATA_API_KEY` または設定ファイルの `api_key` を指定して再起動してください。旧版で本家のキーだけを利用して LAN に公開していた場合は、更新前に専用キーを設定してください。意図せず認証が外れるおそれがある場合は起動や更新を中止します。

キーの優先順は起動引数 `--api-key`、`TINYSTRATA_API_KEY`、保存済みの `api_key` です。`run.py` の `--api-key` は設定ファイルに保存されます。専用の環境変数は保存されません。UI を使う場合は「設定 → 接続」の API キー欄に同じキーを入力してください。外部クライアントは `Authorization: Bearer <キー>` または `x-api-key` ヘッダーで送信できます。

### モデルの取得

CUDA・HIP 版の Qwen と Clover では `run-api.bat --vision gpu` で GPU（新規構成の既定）、`--vision cpu` で CPU による画像処理を選べます。`--vision no` は画像を無効にし、`--vision-tokens N` は画像トークン数の上限（既定 4096）を指定します。選択は保存され、次回以降は省略しても維持されます。

CUDA・HIP 版では、モデルを読み込む前に GPU メモリの空きを確認します。画像処理を併用する余裕が明らかにない場合は、最初から画像機能を一時停止して文章用のモデルだけを読み込みます。Qwen4 では MTP に必要な空きも考慮します。

Windows の HIP 版では、内蔵 Radeon と外付けの Radeon が同時に認識されていても、推論に使う GPU を Windows 上で一意に特定できれば、その GPU の専用メモリの空きを読み込みのたびに確認します。内蔵 GPU の共有メモリは合算しません。

空き容量を取得できない場合や、複数の GPU があり対象を特定できない場合は、通常どおり画像付きで起動を試みます。起動時に GPU メモリの不足が判明した場合や、Qwen4 の MTP が容量不足で自動的に外れた場合は、画像用のメモリを解放して一度だけ読み込み直します。それでも MTP が収まらなければ、MTP なしで文章を生成します。画像処理を CPU へ自動で切り替えることはありません。保存済みの画像設定は変わりません。空き容量を増やしてモデルを再読み込みすると、画像を使えるか再判定します。

一時停止中はチャット欄に理由が表示され、画像を添付できません。過去の画像は履歴に残り、モデルには文章だけを送ります。API では `GET /health` が `"images": false` と `"vision_paused_reason": "low_vram"` を返します。`GET /v1/models` の使用中のモデルは `architecture.input_modalities` が `["text"]` になり、`vision.paused_reason` にも `"low_vram"` が入ります。履歴を含め画像付きのリクエストは HTTP 400 になります。

API はモデルファイルをインストールする前でも起動できます。Qwen を選択している場合、`POST /v1/model/download` に空の JSON ボディ（`{}`）を指定すると、固定の [Unsloth Qwen3.6-35B-A3B MTP UD-IQ3_XXS 言語モデル](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/blob/5bc3e238d916f48a861bac2f8a1990a0e9b7e98d/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf)（MTP の重みを含む 14.1 GB）と、その[ビジョンプロジェクタ](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/blob/5bc3e238d916f48a861bac2f8a1990a0e9b7e98d/mmproj-F16.gguf)（0.9 GB）、合計約 **15.0 GB** をダウンロードします。両方のファイルの SHA-256 チェックサムを検証し、トークナイザーを抽出して読み込みます。`GET /v1/model/download` で進捗を確認でき、中断したダウンロードは再開できます。ダウンロードを繰り返し要求した場合は、実行中のジョブを再利用します。`POST /v1/model/download/cancel` で転送や検証をキャンセルできます。ダウンロード完了は推論の準備完了を意味しません。ダウンロード状態が `ready` になり、`/health` が `loaded: true`（画像が有効なら `images: true` も）を返すまで待ってください。

Qwen4 対応のランタイムでは、同じダウンロード API に `{"model":"qwen4-35b-a3b"}` を送ると Qwen4 を取得できます。単独で起動する場合は `run-api.bat --model-family qwen4` を使います。`--vision no` でテキスト専用に、`--mtp 0` で MTP を無効にできます。

Windows のセットアップはエンジンと GPU ランタイムライブラリを準備し、モデルは自動ダウンロードしません。「モデル管理」か API からダウンロードしてください。PowerShell で API のみを導入する場合は、`-DownloadModel` でセットアップ時のダウンロードを指定できます。既存の構成では、選択済みのローカルモデルを変更するまで使い続けます。

### 日本語清書の専用 API

通常の API は、UI のチェック状態にかかわらず清書を実行せず、温度も上書きしません。外部アプリで清書を使う場合は、アプリ側で有効にしたときだけ Qwen4 の生成リクエストに `temperature: 0.1` を指定し、生成完了後に日本語の最終回答を一度だけ次の API に渡します。認証は通常の API と同じです。

1. `GET /v1/proofread` で `version` が 1、`supported` と `ready` がともに true なら利用できます。`model_ready` は重み、`runtime_ready` は CPU エンジン、`loaded` は読み込み状態を示します。推論中にファイルを自動取得することはありません。
2. `POST /v1/proofread` に次の形式の JSON を送ります。任意の `protected_terms` は変更を禁止する語句、`sources` は固有名詞などの照合に使う資料の文字列配列です。引用や翻訳、ツール引数、構造化データ、生成途中の文章は送らないでください。

```json
{
  "model": "qwen4-35b-a3b",
  "query": "検品手順を説明してください。",
  "text": "Orchid の出荷前に inspect（点検）します。",
  "protected_terms": ["Orchid"],
  "sources": ["検品対象は Orchid です。"]
}
```

応答の `changed` が true で `status` が `changed` の場合のみ `text` を採用してください。失敗時や未対応時は元の回答を保持します。`elapsed_ms` は清書処理の所要時間です。単発利用なら必要時のみ CPU エンジンを起動し、処理後に終了します。UI は `POST /v1/proofread/load` と `POST /v1/proofread/unload` に `{"model":"qwen4-35b-a3b"}` を送り、チェック操作に応じて常駐を制御します。

### Windows 配布版のビルドと更新

チャット版は WebView2 の専用ウィンドウで動作します。通常は `TinyStrataUISetup.exe` だけを実行してください。API だけを使う場合は `TinyStrataSetup.exe` を選びます。開発用の手順は [WebView2 版のビルドと起動](ui/native/README.md) にあります。

[Windows 配布ワークフロー](.github/workflows/windows-api-runtime.yml) は、push とプルリクエストでは配布手順のドライランだけを行います。手動で `main` と `backend=all` を選ぶと、同じコミットから NVIDIA CUDA、AMD HIP、Intel SYCL の各エンジンとチャット版、2 種類のインストーラーをまとめて作ります。単一の GPU を選んだ場合は、その GPU 用の検証候補だけを作ります。

正式版を公開する場合は、4 つの数字をドットで区切った未使用のタグ（例 `v1.0.0.1`）を指定し、`publish` を有効にします。既定では公開しません。公開前にファイルの構成、ビルド元と SHA-256 を照合し、公開後もダウンロードした内容を検証します。公開済みの正式版は残し、次の更新には新しいバージョンを使います。CI の検査に加え、対象 GPU での実モデル検証が必要です。

配布 ZIP には Python、API、ネイティブエンジン、ランタイムライブラリが含まれます。[更新手順](#インストーラーで導入更新する)を参照してください。

## 謝辞

TinyStrata は [Strata](https://github.com/Niko1221/Strata) から独立したフォークであり、その実装を広く利用しています。Strata を開発してきた [Niko](https://github.com/Niko1221) と Strata コミュニティに感謝します。

TinyStrata に取り入れた KV キャッシュ、attention、量子化エキスパートのコードを開発・公開している [Aaron Flin](https://github.com/aflin) と [MoMoE プロジェクト](https://github.com/aflin/momoe) にも感謝します。

## ライセンス

TinyStrata は MIT ライセンスで公開されています。詳細は [LICENSE](LICENSE) を参照してください。

Copyright (c) 2026 Niko1221 and the Strata contributors.

利用している外部コードの出典とライセンス情報は [NOTICE](NOTICE) にまとめています。GGML は [MIT ライセンス](third_party/ggml/LICENSE) で公開されています。
