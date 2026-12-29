# launchd で `queue drain` を毎日 1 回動かす

`examples/launchd/com.commandinfer.drain.plist` は、macOS の LaunchAgent から
ワンショットの `commandinfer queue drain --provider endpoint` を 1 日 1 回実行するための
ひな形です。常駐デーモンではなく、1 回の実行で対象ジョブを処理して終了します。

- 多重起動は CommandInfer 内蔵の `fcntl.flock`（同じ DB ごとの排他ロック）で防ぎます。
  macOS 標準外の `flock` コマンドやスケジューラ側のロックには依存しません。
- 既定の定期実行はローカルの承認済み `endpoint` だけを対象にし、課金のある provider は
  使いません。RunPod は手動実行の節に分け、定期実行のひな形は作りません。
- 隔離は `strict` の既定のまま使います（`--isolate-network` は常に有効で、無効にする
  指定はありません）。自動の `apply` も行いません。翌朝の確認と適用は人が行います。
- Linux の cron 固有の設定は [examples/cron/README.md](../cron/README.md) を参照して
  ください。事前の準備・終了コード・停止と回収・翌朝の確認はこの文書にまとめています。

## 事前の準備

### 1. `destinations.yaml` にローカル宛先を登録する

`COMMANDINFER_CONFIG_DIR`（未設定時は `~/.config/commandinfer/`）に `destinations.yaml` を
置き、接続する既存の推論サーバーをローカル宛先として登録します。次の形は実際に読み込めます
（`local-inference` と `owner` は任意の値に変えられます）。

```yaml
version: 1
destinations:
  local-inference:
    url: http://127.0.0.1:8000/v1
    kind: inference
    locality: local
    owner: admin
    route: direct
    admin_verified_local: true
```

- `--destination-id` にはこの ID（例では `local-inference`）を指定します。
- `--endpoint-url` は `url` と一致するホスト・ポート・パスにします（`/v1` の有無は
  正規化されます）。平文 `http` は `127.0.0.1`・`localhost`・`::1`・
  `host.docker.internal` に限られます。
- 隔離は `strict` の既定のままで、`--isolate-network` を外す指定はありません。
- ジョブの `data_policy` の既定は `local_only` で、`locality: local` かつ
  `admin_verified_local: true` の `direct` / `proxy` 宛先だけを使います。送り先の
  書き方と `data_policy` は [README.md](../../README.md) と
  [docs/commandagent-integration.md](../../docs/commandagent-integration.md) も参照して
  ください。

### 2. イメージとサーバー・Docker を用意する

- 推論プロキシ用のイメージ（既定は `python:3.12-slim`）と、ジョブが使う作業用イメージ
  （`--image` で指定したもの、または既定の `python:3.12-slim`）は、あらかじめ手元に
  用意しておきます。`queue drain` はイメージを pull しません。
- 推論サーバー（例: oMLX / Ollama など）と Docker Desktop を、定期実行の時刻より前に
  起動しておきます。`endpoint` の drain はサーバーを起動も停止もしません。

### 3. 設定フォルダとログの出力先を作る

- plist の `COMMANDINFER_CONFIG_DIR` には、`destinations.yaml` を置いたフォルダの絶対パスを
  書きます。
- ログの出力先フォルダを作り、所有者だけが読み書きできることを確かめます。plist は
  `Umask` を `0o077`（plist の整数では `63`）にしており、ログは他人から読めません。
  例（`LOG_DIR` は置き換える絶対パス）:

```bash
mkdir -p "$LOG_DIR"
chmod 700 "$LOG_DIR"
ls -ld "$LOG_DIR"
```

### 4. 登録前に同じコマンドを手で 1 回動かす

plist を登録する前に、置き換え後の値で同じ `queue drain` を手で動かし、終了コードと
ログを確かめます。

```bash
commandinfer queue drain --provider endpoint \
  --db "$QUEUE_DB" \
  --endpoint-url "http://127.0.0.1:8000/v1" \
  --destination-id local-inference \
  --served-model-name "$SERVED_MODEL_NAME" \
  --context-length 32768
```

- `--served-model-name` は推論サーバーの `/v1/models` が返すモデル名に合わせます。
  `--config <モデル設定名またはファイル>` を指定して、設定ファイル側の
  `served_model_name` / `max_model_len` を使うこともできます。どちらも指定しないと
  終了コード 2 になります。
- `--context-length` はサーバーの実際の文脈長に合わせます。省略すると警告が出て、
  `--config` がなければ安全側の既定値 `32768` が使われます。

## plist の置き換え・検査・登録

### 置き換える印

ひな形には、利用者が置き換える値が `__...__` 形式の印で入っています。値はすべて
1 引数 1 要素のまま書き換えます（シェルを通しません）。

| 印 | 置き換える値 |
| :--- | :--- |
| `__COMMANDINFER_BIN__` | `commandinfer` の実行ファイルの絶対パス |
| `__QUEUE_DB__` | キュー DB の絶対パス（省略すると作業フォルダに空の DB を作り、何もせず 0 で終わる） |
| `__ENDPOINT_URL__` | 推論サーバーの URL（`destinations.yaml` の `url` と一致させる） |
| `__DESTINATION_ID__` | `destinations.yaml` に登録した宛先 ID |
| `__SERVED_MODEL_NAME__` | 推論サーバーのモデル名 |
| `__CONTEXT_LENGTH__` | サーバーの文脈長（整数） |
| `__CONFIG_DIR__` | `destinations.yaml` を置いたフォルダの絶対パス |
| `__LOG_DIR__` | ログの出力先フォルダの絶対パス |

`ProgramArguments` には `--db`・`--endpoint-url`・`--destination-id`・
`--served-model-name`・`--context-length` を 1 引数 1 要素で書いてあります。
`--db` を省くと、作業フォルダに空の DB を作り、何もしないで 0 で終わるので注意して
ください。`RunAtLoad` と `KeepAlive` は無効（`false`）にしてあります。`ExitTimeOut` は
180 秒で、SIGTERM を受け取ったときの片付け（試行を待つ最大 60 秒と、その後のコンテナの
削除）に使う時間です。0 にはしません。

### 検査と登録

コピーして印を置き換えたら、`plutil -lint` で構文を確かめてから登録します。

```bash
cp examples/launchd/com.commandinfer.drain.plist ~/Library/LaunchAgents/com.commandinfer.drain.plist
# エディタで __...__ を置き換える
plutil -lint ~/Library/LaunchAgents/com.commandinfer.drain.plist

launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.commandinfer.drain.plist
launchctl print gui/$(id -u)/com.commandinfer.drain
```

- `launchctl bootstrap` が成功すると登録されます。`RunAtLoad` が無効なので、登録だけでは
  すぐには実行されず、次に `StartCalendarInterval` の時刻（ひな形では 2:15）になったときに
  実行されます。時刻は利用者の環境に合わせて変えてください。
- 手で 1 回実行するときは `launchctl kickstart` を使います。

```bash
launchctl kickstart gui/$(id -u)/com.commandinfer.drain
```

- 実行結果は `StandardOutPath` / `StandardErrorPath` に追記される 2 つのログと、
  `commandinfer queue status --db "$QUEUE_DB"` で確認できます。

## 止め方・解除・強制終了後の回収

### 実行中の drain を止める

`endpoint` と `runpod` の drain はどちらも SIGTERM を受け取ると、新しいジョブを取るのを
やめ、実行中の試行を止めて、試行のコンテナ・推論プロキシ・ネットワークを片付けてから
終了コード 143 で終わります。ログアウト・シャットダウン・`launchctl bootout` は
SIGTERM を送ります。plist の `ExitTimeOut` は 180 秒にしてあり、試行を待つ最大 60 秒と
その後のコンテナの削除の時間を含みます。

- 実行中の drain に SIGTERM を送り、終わるのを待ちます（端末なら `kill -TERM <PID>`、
  launchd 経由なら次のコマンド）。

```bash
launchctl kill SIGTERM gui/$(id -u)/com.commandinfer.drain
```

- SIGTERM で止まると、実行中の drain の記録と `summary.json` は `status=interrupted`、
  `stop_reason=sigterm` になります。中断した試行は `interrupted` と記録され、使った試行
  回数に数えられます。
- `endpoint` の drain では、回数が残っていてコンテナなどの片付けを確認でき、
  `--reconcile-policy` が既定の `requeue` なら、ジョブは `retry_pending` に戻り、次の
  drain が自動でやり直します。回数が残っていない、片付けを確認できない、
  `--reconcile-policy fail` のときは `failed` になります。
- RunPod の drain では、SIGTERM で中断した試行のジョブは `failed` になり、自動では
  やり直しません。必要なら `queue retry <job_id>` でやり直します。
- Ctrl-C（SIGINT）は今までどおり終了コード 130 で、中断した試行のジョブは `failed` に
  なります。やり直すときは `queue retry <job_id>` を使います。
- 実行を待ってから予定を止めるときは、drain が終わっているのを確認してから
  `launchctl bootout` します。実行中に `launchctl bootout` しても SIGTERM で片付けてから
  終わりますが、シャットダウンや電源断では片付けの途中で SIGKILL されることがあり、その
  ときは次に実際にジョブを動かす同じ DB の drain が回収します（下の「強制終了の後に
  何が残るか」）。
- 予定の登録を解除するときは、`launchctl bootout gui/$(id -u)/com.commandinfer.drain`
  を実行し、`~/Library/LaunchAgents/com.commandinfer.drain.plist` を削除します。

### 強制終了の後に何が残るか

SIGTERM の片付けの途中で SIGKILL されたとき（シャットダウン・電源断など）や、SIGKILL で
強制終了したときは、次の同じ DB の drain が起動時に前回の実行を照合して回収します。

- **次の drain が片付けるもの**: 実行中だったジョブの試行記録（ホスト・PID・開始時刻）を
  確かめ、プロセスが止まっていれば、試行に紐づく編集・検証コンテナ、試行用の内部
  ネットワーク、作業ディレクトリを回収します。回収対象は `managed_by=commandinfer` と
  `commandinfer.ownership=<その試行のトークン>` のラベルが一致するものに限られます。
  回収できなかったときはジョブを未確認のまま残し、新しいジョブを取らずに終了コード 1 で
  止まります。
- **推論プロキシとネットワーク**: `repo`・`image`・`container` のどの drain でも、推論用
  プロキシとパッケージ中継には DB の identity（DB のパスと inode）から作った
  `commandinfer.batch_id=queue-...` ラベルが付きます。次に実際にジョブを動かす同じ DB の
  drain は、Docker を使う runner のジョブを動かすと決まったときに、自分のプロキシを作る
  前に、同じ印の古いプロキシとネットワークだけを消します。動かすジョブがない drain や、
  ジョブを断って何も動かさない drain では消しません。別の DB の印や印のないものは消しません
  （DB を複製すると identity が変わり、別の印になります）。消えたことを確認できないとき、
  `repo` と `image` のジョブは警告して続け、`container` のジョブは `OLD_PROXY_LEFT` で
  止まります。消せなかったプロキシは上の片付けの対象として残ります。
- **直す前の版が残したプロキシ**: 印が付いていないので自動では消えません。下のラベルで
  探して人が確かめます。また、片付けの途中で SIGKILL されたときは、次の drain が動くまで
  コンテナとネットワークが残ります。

ラベルで探すときは、次のように確認してから削除します（他の用途のコンテナを消さないため、
必ずラベルと名前を見ます）。

```bash
docker ps -a \
  --filter label=managed_by=commandinfer \
  --filter label=commandinfer.mode=queue \
  --format '{{.ID}}\t{{.Names}}\t{{.Status}}\t{{.Labels}}'

docker network ls \
  --filter label=managed_by=commandinfer \
  --filter label=commandinfer.mode=queue \
  --format '{{.ID}}\t{{.Name}}\t{{.Labels}}'
```

`commandinfer.role=vllm-proxy` のコンテナ（名前は `ci-proxy-queue-...`）と、`--internal` の
ネットワーク（名前は `ci-net-queue-...`）が残っていれば、ラベルを確かめたうえで
`docker rm -f <コンテナ>`、`docker network rm <ネットワーク>` で削除します。
`commandinfer.batch_id=queue-...` があれば同じ DB の drain の印です（DB のパスと inode から
作られ、コピーした DB では別の値になります）。直す前の版が残したプロキシにはこのラベルが
ないので、`managed_by`・`commandinfer.mode`・`commandinfer.role` と名前を確かめて削除します。
削除する前に、同じ DB の別の `queue drain` が動いていないことを `ps` などで確かめて
ください。印の付いたものを消すときは、その印が今動いていない drain のものであることも
確かめます。
`commandinfer.role=package-proxy` の中継が残っている場合も同じようにラベルを確かめて
削除します。次の drain を動かさないときは、試行のコンテナとネットワークも残るので、
必要なら同じくラベルを確かめて片付けます。確かめられないものは消さずにログとラベルを
照合してください。

## 未回収の警告が出たとき

`reconcile left unconfirmed work` や `an instance of an earlier drain is not confirmed
terminated` の警告・エラーが出たら、次の順で照合します。

1. 状態を確認する。`resource_status` が `provisioning`・`active`・`terminating`・
   `cleanup_failed` の drain が残っていないかを見ます。

   ```bash
   commandinfer queue status --db "$QUEUE_DB" --json
   ```

   `drains` の各項目に `id`・`resource_status`・`provider_name`・`provider_instance_id`・
   `ownership_ref`・`cleanup_error` が出ます。`state_root` もここで確認できます。

2. 所有者（アカウント）・ID・状態ファイルを照合する。
   - `state_root/drains/<drain_id>/summary.json` の `provider.account_id` が起動した
     RunPod アカウント、`provider.instance_id` が Pod ID、`provider.ownership_ref` が
     起動時に付けた所有トークンです（`cleanup_error` もここに残ります）。
   - **SIGKILL や電源断で drain が止まったときは `summary.json` がまだ書かれておらず、
     `queue status --json` にも `account_id` は出ません。** その場合は
     `queue status --json` の `provider_instance_id`（Pod ID。作成応答を受け取る前は
     `null` のことがあります）と `ownership_ref` を手掛かりにします。Pod 名は
     `ownership_ref` と同じで、Pod の環境変数 `COMMANDINFER_OWNERSHIP_REF` にも入ります。
     起動に使った `RUNPOD_API_KEY` のアカウントの RunPod コンソールで、Pod ID または
     `ownership_ref` と同じ名前の Pod を探します。
   - `state_root/instances.json` の同じ Pod ID の項目に `drain_id`・`ownership_ref` が
     入っています（SIGKILL や電源断の後も、起動済みなら記録が残ることがあります）。
     DB の記録と `drain_id`・`ownership_ref`・Pod ID が一致することを確かめます。
     `state_root` は、既定の DB（`.commandinfer/queue.db`）ならそのフォルダ、専用の DB なら
     `<db のパス>.state` です。DB が正本で、`instances.json` は補助です。手で
     `instances.json` を書き換えず、一致しないときは原因を確かめます。
   - 見つけた Pod は、コンソールで終了するか
     `commandinfer down --provider runpod <pod ID>` で終了します。

3. 確認後に手動で回収する。同じ DB に RunPod の Pod の未確認の記録が残っていると、
   `endpoint` の drain は毎回終了コード 1 で止まり、新しいジョブを取りません。
   アカウントを確認したうえで、そのアカウントの `RUNPOD_API_KEY` を使って手動で実行します。
   まず、クラウド向けの実行待ちのジョブがないかを確かめます。

   ```bash
   commandinfer queue list --db "$QUEUE_DB" --status queued --json
   commandinfer queue list --db "$QUEUE_DB" --status retry_pending --json
   ```

   `--json` の `data_policy`（`cloud_allowed` など）と `approved_destination_ids` を見て、
   クラウド向けのジョブが実行待ちに残っていないか確かめます。

   **注意: `queue drain --provider runpod --reconcile-terminate-orphans` は、残った Pod を
   回収した後に普通の drain として続くので、クラウド向けの実行待ちのジョブがあると
   新しい Pod を起動します。** クラウド向けのジョブが実行待ちに残っていれば、このコマンドは
   回収の後にそれらを実行して新しい Pod を起動します。新しい Pod を起動しないときは実行しません
   （`--reconcile-terminate-orphans` だけで回収を止める方法はありません）。起動してよい
   ときだけ、`--max-runtime` と `--max-budget-usd` で上限を付けて手動で実行します。
   この注意は [docs/design-zero-trust-queue.md](../../docs/design-zero-trust-queue.md) の
   5.2 節と同じです。

   ```bash
   commandinfer queue drain --db "$QUEUE_DB" \
     --provider runpod \
     --max-runtime 1800 \
     --max-budget-usd 2 \
     --reconcile-terminate-orphans
   ```

   `--reconcile-terminate-orphans` は、確かめた後に `runpod` の drain で手で使うもので、
   定期実行には入れません。`endpoint` に付けると効果がない旨の警告が出るだけで、
   Pod は終了しません。確認を経ずに使うと別アカウントや不明な Pod を扱えないため、
   アカウントが一致しないときは何も終了しません。閉じられないときは終了コード 1 と理由が
   出るので、コンソールで終了した後に同じコマンドをもう一度実行して確認します。

## ログの切り替え

launchd は標準出力と標準エラーを `StandardOutPath` / `StandardErrorPath` に追記します。
ログは `Umask 0o077` で作られるため、所有者だけが読めます。

macOS では `newsyslog`（`/etc/newsyslog.conf` または `/etc/newsyslog.d/` の設定）で
2 つのログを切り替えます。所有者を自分のアカウント、モードを `600` にし、保持数と
サイズまたは時刻を指定します。drain が実行中のときは開いたままの古いファイルへ書き続ける
ので、切り替えは drain が動いていない時間帯に行うか、実行を止めてから行います。
Linux の cron で使う `logrotate` の設定は [examples/cron/README.md](../cron/README.md)
にあります。

## ローカル（$0）と RunPod の使い分け

- **ローカル（$0）**: 既存の推論サーバーに `endpoint` で接続します。`commandinfer` が
  管理する起動費は 0 で、上の定期実行はこの形を前提にしています。ローカルの推論サーバーと
  Docker が起動している必要があります。
- **RunPod（手動）**: クラウド GPU を使うときは `runpod` を別の手順で手動実行します。
  定期実行のひな形は用意しません。`destinations.yaml` には `provider: runpod` の動的宛先を
  登録し、ジョブは `cloud_allowed`（または `approved_endpoints`）にします。書き方は
  [docs/swebench-evaluation.md](../../docs/swebench-evaluation.md) の 6.4 節を参照してください。

```bash
commandinfer queue drain --db "$QUEUE_DB" \
  --provider runpod \
  --config qwen3.8-27b-nvfp4-131k \
  --max-runtime 14400 \
  --max-budget-usd 24
```

- `--max-runtime`（既定 3600 秒）は、Pod の作成要求から Pod が消えるまでの上限で、終了の
  猶予（`--termination-grace-seconds`、既定 120 秒、最小 60 秒）もこの中に含みます。
- `--max-budget-usd` は、候補 GPU の見積もり単価（`rates.yaml` があれば上書きを反映）の
  うち最も高い単価で時間に換算し、`--fixed-cost-usd` を引いた金額で計算した時間と
  `--max-runtime` の短い方が効きます。安い GPU で起動しても期限は延びません。単価が
  分からない GPU では起動前に終了コード 2 になります。
- `endpoint` では `--max-runtime`・`--max-consecutive-errors`・`--timeout`・
  `--termination-grace-seconds`・`--gpu`・`--max-model-len`・`--max-num-seqs`・
  `--idle-timeout` などの課金専用オプションは終了コード 2 で拒否されます。
  `--max-budget-usd` と `--fixed-cost-usd` は警告だけで無視されます。
- 実行中に Mac が眠る・電源が切れる・プロセスが強制終了されると、手元の監視は止まり
  課金を止められません。Pod が残った場合は、次の同じ DB の課金 drain が起動を拒否し、
  `endpoint` の drain も終了コード 1 で止まります。手動の実行は、画面の前で終了まで
  見届けられる時間に行い、終了後は RunPod コンソールと `commandinfer queue status` で
  Pod が残っていないことを確かめてください。

## 翌朝の確認

夜間の `queue drain` が終わったら、翌朝は `verified_ready` のジョブだけを確認し、
差分を見てから適用します。

```bash
commandinfer queue list --db "$QUEUE_DB" --status verified_ready
commandinfer queue show <job_id> --db "$QUEUE_DB" --diff
commandinfer queue apply <job_id> --db "$QUEUE_DB" --create-branch <branch-name>
```

- `verify_cmd` を付けたジョブは、独立検証が通ると `verified_ready` になります。
  `verify_cmd` のないジョブは `review_ready` になり、人が確認して
  `--accept-unverified` を付けたときだけ適用できます。失敗したジョブは `failed` です。
- `queue show <job_id> --diff` で検疫された差分を確認します。`--verify-log`・`--result`・
  `--logs`・`--json` も使えます。
- `queue apply` は `--create-branch`（作業ツリーを変えずにブランチとコミットを作る）、
  `--worktree <パス>`（コミットせずに worktree へ適用）、`--in-place`（作業ツリーの
  ファイルだけ変える）のどれか 1 つを指定します。`--in-place` は `HEAD` がジョブの
  `base_sha` と一致し作業ツリーに変更がないときだけ、`--create-branch` は git の
  `user.name` / `user.email` が設定されているときだけ使えます。自動の `apply` は
  行いません。
- 失敗したジョブをやり直すときは、原因を確認してから
  `commandinfer queue retry <job_id> --db "$QUEUE_DB"` で再実行待ちに戻します。
  `--extra-attempts` で追加の試行回数を指定できます。

## 終了コードの表

| 終了コード | 意味 | 扱い |
| ---: | :--- | :--- |
| 0 | 対象のジョブがない、または全ジョブ成功 | 対象のジョブがないときはサーバーと Docker を確かめずに終わります。 |
| 1 | サーバーが起動していない・接続失敗、ジョブの失敗、未回収の記録が残っている等 | ログと `queue status` を確認します。未回収の記録は上の手順で照合します。 |
| 2 | 設定・引数エラー（`--served-model-name` / `--config` がない、Docker が PATH にない（ジョブがあるとき）、Docker が起動していない（ジョブがあるとき）、課金専用オプションを付けた、`destinations.yaml` と合わない等） | 設定を直します。同じ内容で自動再試行しても直りません。 |
| 3 | 同じ DB で別の drain が実行中（ロック競合） | 重複した起動なので、すぐに再試行しません。次の定時実行に任せます。 |
| 130 | Ctrl-C（SIGINT）で中断 | 実行中の試行は `interrupted` として記録され、ジョブは `failed` になります。必要なら `queue retry <job_id>` でやり直します。 |
| 143 | `endpoint` の drain が SIGTERM を受けた | 新しいジョブの取得をやめ、実行中の試行・コンテナ・プロキシ・ネットワークを片付けてから 143 で終わります。drain の記録は `status=interrupted`・`stop_reason=sigterm` です。中断した試行は、回数が残り片付けを確認でき、既定の `--reconcile-policy requeue` なら `retry_pending` に戻って次の drain が自動でやり直します（それ以外は `failed`）。 |
| 143 | RunPod の drain が SIGTERM を受けた | 終了処理の猶予の範囲で止まり、Pod を終了して確認したうえで 143 で終わります。drain の記録は `status=interrupted`・`stop_reason=sigterm` です。中断した試行のジョブは `failed` になり、自動ではやり直しません。必要なら `queue retry <job_id>` でやり直します。 |

- Docker が PATH にない場合は、ジョブがあるときだけ終了コード 2 です。plist の `PATH` に
  `docker` と `git` が見つかる場所が入っているか確認します。
- Docker のデーモンが起動していない（`docker info` が失敗する）場合も、ジョブがあるときは
  終了コード 2 です（strict 隔離の事前確認が `RunnerUnavailableError` になります）。
  対象のジョブがないときは 0 で終わり、サーバーと Docker には接続しません。
