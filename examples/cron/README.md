# cron で `queue drain` を毎日 1 回動かす

Linux などの cron から、ワンショットの `commandinfer queue drain --provider endpoint` を
1 日 1 回実行する手順です。隔離は `strict` の既定のまま使います。多重起動は CommandInfer
内蔵の `fcntl.flock`（同じ DB ごとの排他ロック）で防ぎます。外部の `flock` コマンドは
使いません。

事前の準備（`destinations.yaml` へのローカル宛先の登録、`strict` 隔離の既定のまま、
プロキシと作業用イメージを手元に用意して pull しないこと、推論サーバーと Docker を先に
起動しておくこと、ログ出力先フォルダと権限、登録前に手で 1 回動かすこと）、終了コードの表、
止め方と強制終了後の回収、未回収の警告が出たときの照合、ローカル（$0）と RunPod の
使い分け、翌朝の確認は、[examples/launchd/README.md](../launchd/README.md) に共通の手順と
してまとめています。cron では下の環境と 1 行の書式に注意してください。

## 登録前に手で 1 回動かす

launchd の手順と同じく、登録前に置き換え後の値で実行し、終了コードとログを確かめます。

```bash
commandinfer queue drain --provider endpoint \
  --db "__QUEUE_DB__" \
  --endpoint-url "__ENDPOINT_URL__" \
  --destination-id "__DESTINATION_ID__" \
  --served-model-name "__SERVED_MODEL_NAME__" \
  --context-length "__CONTEXT_LENGTH__"
```

`--served-model-name` の代わりに `--config` でモデル設定を渡すこともできます。どちらも
なければ終了コード 2 です。`--context-length` はサーバーの実際の文脈長に合わせます。
置き換える印は [examples/launchd/README.md](../launchd/README.md) の表と同じです。

## cron の環境

cron のプロセスは対話シェルの環境を引き継ぎません。次の点を crontab に書きます。

- **PATH が短い**: 既定では `/usr/bin:/bin` などに限られ、`docker` や `git` が見つかりません。
  crontab の先頭に `PATH=...` を書き、`docker` と `git` が見つかる場所を含めます。
- **環境変数**: `COMMANDINFER_CONFIG_DIR` も crontab の環境変数として書きます。
  crontab のコマンド行では対話シェルの `~` やエイリアスに頼らず、絶対パスを使います。
- **`%` は特別な文字**: crontab のコマンド行の `%` は改行として扱われます。日付などで
  `%` を使うときは `\%` とエスケープします。使わないのがいちばん安全です。
- **1 行で書く**: crontab のコマンドは 1 行が 1 件です。行末の `\` で続けることはできません。
  長くなっても 1 行で書きます。
- **標準出力・標準エラーと権限**: 標準出力と標準エラーは分けてファイルへリダイレクト
  します。ログを他人から読めないように、あらかじめログファイルを `0600` で作るか、
  行の中で `umask 077;` を先に実行します。置き換える値は launchd の表と同じ `__...__`
  形式です。
- **空白を含むパス**: 空白を含むパスは引用符で囲みます（例: `--db "__QUEUE_DB__"`）。
  crontab の環境変数行は cron の実装で引用符の扱いが異なることがあるため、値に空白を
  含めるときは `crontab -l` と動作で確かめてください。

```bash
mkdir -p "$LOG_DIR"
chmod 700 "$LOG_DIR"
: > "$LOG_DIR/queue-drain.out.log"
: > "$LOG_DIR/queue-drain.err.log"
chmod 600 "$LOG_DIR/queue-drain.out.log" "$LOG_DIR/queue-drain.err.log"
```

## crontab への登録

`crontab -e` で次の形を追加します（時刻と `__...__` は利用者の値に置き換えます）。
`PATH` は環境に合わせて変えてください。

```text
PATH=/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin
COMMANDINFER_CONFIG_DIR=__CONFIG_DIR__
15 2 * * * umask 077; "__COMMANDINFER_BIN__" queue drain --provider endpoint --db "__QUEUE_DB__" --endpoint-url "__ENDPOINT_URL__" --destination-id "__DESTINATION_ID__" --served-model-name "__SERVED_MODEL_NAME__" --context-length "__CONTEXT_LENGTH__" >> "__LOG_DIR__/queue-drain.out.log" 2>> "__LOG_DIR__/queue-drain.err.log"
```

- 1 行のコマンドに `%` を書かないでください。書く必要があれば `\%` にします。
- 標準出力は `queue-drain.out.log`、標準エラーは `queue-drain.err.log` に分かれます。
- `crontab -l` で登録内容を確認し、`launchd` の事前準備と同じように手動実行とログで
  動作を確かめてから、予定を有効にします。
- 予定を止めるときは `crontab -e` でその行を削除します。実行中の drain を止めるときは
  cron が起動した drain のプロセス番号を確かめて `kill -TERM <PID>` を送り、終わるのを
  待ちます。SIGTERM で試行・コンテナ・プロキシ・ネットワークを片付けて終了コード 143 で
  終わり、drain の記録は `status=interrupted`・`stop_reason=sigterm` になります。
  `endpoint` では、中断した試行は `interrupted` と記録され、回数が残り片付けを確認でき、
  既定の `--reconcile-policy requeue` なら `retry_pending` に戻って次の drain が自動で
  やり直します（それ以外は `failed`）。RunPod の drain では中断した試行のジョブは `failed`
  になり、自動ではやり直しません。Ctrl-C に当たる `kill -INT <PID>` は終了コード 130 で、
  中断した試行のジョブは `failed` になります（[examples/launchd/README.md](../launchd/README.md)
  の「止め方・解除・強制終了後の回収」を参照）。
- シャットダウン・電源断などで片付けの途中に SIGKILL されたときは、次に実際にジョブを
  動かす同じ DB の drain が、前回の試行と、DB の identity から作った
  `commandinfer.batch_id=queue-...` 印の古い推論プロキシ・ネットワークを回収します
  （動かすジョブがない drain や、ジョブを断って何も動かさない drain では消しません）。
  直す前の版が残した印のないプロキシは自動では消えないので、
  [examples/launchd/README.md](../launchd/README.md) の手順で人が確かめます。

## ログの切り替え

cron の出力はファイルへ追記されるので、Linux では `logrotate` などで切り替えます。
例（所有者とグループは `__USER__` / `__GROUP__` に置き換えます）:

```text
__LOG_DIR__/queue-drain.out.log __LOG_DIR__/queue-drain.err.log {
    daily
    rotate 14
    missingok
    notifempty
    copytruncate
    su __USER__ __GROUP__
}
```

- ログは `0600`（所有者だけが読み書き）のままにします。`copytruncate` を使う場合も、
  初回に作ったファイルの権限が保たれます。
- 切り替えは drain が動いていない時間帯に行うと、途中の行を取りこぼしません。
- macOS の launchd で `newsyslog` を使う場合は
  [examples/launchd/README.md](../launchd/README.md) の「ログの切り替え」を参照してください。

## 終了コードと RunPod

終了コードの表は [examples/launchd/README.md](../launchd/README.md) の「終了コードの表」を
参照してください。特に、同じ DB で別の drain が実行中の終了コード 3 は重複した起動なので、
すぐに再試行しません。cron 側で自動再試行の設定も入れません。SIGTERM で止めたときは
終了コード 143 で、試行・コンテナ・プロキシ・ネットワークを片付けてから終わります。
片付けの途中で SIGKILL されたときは、次に実際にジョブを動かす同じ DB の drain が回収します。

RunPod は定期実行のひな形を作らず、手動の節
（[examples/launchd/README.md](../launchd/README.md) の「ローカル（$0）と RunPod の
使い分け」）に従って手で実行します。`--reconcile-terminate-orphans` も定期実行には
入れず、未回収の記録を確かめた後に `runpod` の drain で手動実行します。このコマンドは
回収の後に通常の `runpod` の drain として続き、クラウド向けの実行待ちのジョブがあると
新しい Pod を起動するので、先に `queue list` で実行待ちを確かめ、起動してよい場合も
`--max-runtime` と `--max-budget-usd` を付けて実行します（詳細は
[examples/launchd/README.md](../launchd/README.md) の「未回収の警告が出たとき」と
[docs/design-zero-trust-queue.md](../../docs/design-zero-trust-queue.md) の 5.2 節）。

翌朝の確認（`queue list --status verified_ready` → `queue show <job_id> --diff` →
`queue apply <job_id> --create-branch ...`）と `verify_cmd` のないジョブが `review_ready`
になることも、共通の手順を参照してください。
