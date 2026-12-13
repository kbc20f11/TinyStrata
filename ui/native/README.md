# TinyStrata の Windows デスクトップ版（WebView2）

デスクトップ版は、インストール済みの TinyStrata の画面を専用ウィンドウに表示します。起動画面、チャット、ツール、添付、モデル管理、モニターを利用できます。更新後も既存のローカル API、モデルファイル、プロファイル、SQLite のチャット履歴を使います。

WebView2 は接続先ごとの設定や復旧用データを `TinyStrata-work\webview2` に保存します。ブラウザーのローカルストレージ、Cookie、API キーは取り込みません。

## 画面の描画

Windows デスクトップ版は全機種で WebView2 の描画に CPU を使います。推論に使える GPU メモリを確保し、Radeon で報告された [生成中の表示の乱れ](https://github.com/kbc20f11/TinyStrata/issues/43) を避けるためです。推論の GPU 設定やほかのアプリの設定は変更せず、画面の更新頻度にも制限を加えません。

この回避策には WebView2 の `--disable-gpu` を使っています。[ブラウザーフラグの動作は将来変わる可能性があります](https://learn.microsoft.com/ja-jp/microsoft-edge/webview2/concepts/webview-features-flags)。ランタイムやドライバーの更新時は、長文生成中にモデル名と思考レベルの欄でポインターを往復し、表示の乱れ、思考欄の追従、CPU と GPU のメモリ使用量を確認してください。

## 開発用ビルド

MSVC x64、Windows SDK、最新の Microsoft Edge WebView2 Evergreen ランタイムを用意してください。初回ビルドではバージョンを固定した WebView2 SDK を NuGet から取得して SHA-256 を照合し、ローダーを静的にリンクします。リポジトリのルートで次のコマンドを実行します。

```powershell
.\scripts\build-native-ui.ps1 -OutputDirectory .\build\desktop -Test
```

同じリビジョンからビルドした Windows チャット版を導入し、`build\desktop\TinyStrataNative.exe` を導入先の `python`、`TinyStrata`、`TinyStrata-work` フォルダーと同じ階層に置きます。起動スクリプトは UI パッケージに含まれます。ホスト実行ファイルは別途ビルドします。旧 RichEdit 試作版から移行する場合は、実行ファイルと UI を一緒に更新してください。

## 起動と終了

同じ導入先でブラウザー版を使用中の場合は、スタートメニューから終了してから `TinyStrataNative.exe` を起動してください。もう一度起動すると既存のウィンドウが前面に出ます。デスクトップ版はループバックの空きポートを選び、UI と API の待ち受けを確認します。外部リンクは既定のブラウザーで開きます。ホストオブジェクトと WebView2 のメッセージ通信は無効です。

チャットを開いたまま GPU メモリを解放するには、ヘッダーのアンロードボタンを使います。ウィンドウを閉じると生成中の応答を切断し、自分で起動したモデルと画像エンコーダーを解放します。この API に接続中の外部クライアントも切断されます。

起動を取り消した場合や、異常終了、終了処理のタイムアウトが起きた場合は、専用の Windows ジョブが子プロセスも含めて終了させます。保存済みのプロセス ID を使って別の API をアンロードすることはありません。

## ログとテスト

診断ログは `TinyStrata-work\runtime\native.stderr.log` と既存の UI ログフォルダーに出力されます。リポジトリのルートから `python -m unittest discover -s tests -p test_native_desktop.py` でランチャーのテストを実行できます。ビルド時の `-Test` は模擬の子プロセスを使って終了処理を確認します。

実機では、待機中・読み込み中・生成中のそれぞれでウィンドウを閉じ、推論エンジンと画像エンコーダーのプロセス ID、GPU メモリ使用量を確認してください。メモリ使用量の比較にはホスト、WebView2 の各プロセス、Python サービスを含め、モデルのプロセスは別に報告します。
