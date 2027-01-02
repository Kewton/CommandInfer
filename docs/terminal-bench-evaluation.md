# Terminal-Bench 2.1・4.1 評価手順

Terminal-Bench 2.1 の課題をジョブキューに取り込み、CommandInfer で起動したモデルと CommandAgent で解かせ、公式の Harbor で採点して結果を書き出す手順です。

```
課題の取得 → 不足イメージの一覧と取得 → queue import-terminal-bench → queue drain → queue export-terminal-bench
```

- 1 課題の実行は、Harbor の 1 回の試行（trial）です。Harbor がコンテナの起動と採点を行い、その間に CommandInfer がエージェントを動かします。仕組みは [design-zero-trust-queue.md](design-zero-trust-queue.md) の 10.2 節を参照してください。
- 対応しているのは 2.1 と 4.1 です。1〜5 章は 2.1 の手順で、4.1 で違うところは [6 章](#6-terminal-bench-41) にまとめています。
- **GPU の課金が起きるのは `queue drain` だけです。** 取り込みと書き出しは、何も取得せず、何も起動しません。4.1 のイメージを作る `queue prepare-terminal-bench` も、Docker だけを使い、Pod を起動しません。

## 1. 守られること

| 対象 | 扱い |
| :--- | :--- |
| `solution/`（模範解答） | 取り込みも書き出しも開かない。実行時もコピーしない |
| `tests/`（採点のテスト） | 取り込みも書き出しも開かない。エージェントが止まり、一時的な鍵が失効した後に、Harbor がコンテナに入れる |
| `task.toml` の採点の欄 | キューのデータベース・画面・エラー文・書き出しに出さない |
| エージェントの通信 | 推論の proxy だけ。`--agent-network package-registries` で取り込んだ計測では、パッケージの配布元への中継も加わる（[7 章](#7-作業中にパッケージの配布元を使う)）。採点の段階だけ、課題の公式の設定に戻す |
| `RUNPOD_API_KEY`・`HF_TOKEN`・送り先の鍵 | Harbor・コンテナ・エージェント・verifier のどれにも渡さない |

採点の出力（`verify.log`）と試行のエラー文は、採点の内容を含むことがあるため書き出しません。手元で見るときは `commandinfer queue show <job_id> --verify-log` を使います。見た内容を、課題の選び方・プロンプト・エージェントの設定に反映しないでください。

## 2. 用意（GPU 課金 `$0`）

以下では、作業フォルダを `EVAL_ROOT` に入れておきます。

### 2.1 Harbor

Harbor はパッケージの依存に含まれません。**0.31.0** を別の環境に入れます。ほかの版は `queue drain` の開始時に断ります。

```bash
uv tool install harbor==0.31.0
harbor --version    # 0.31.0
```

`PATH` にないときは、`COMMANDINFER_HARBOR_BIN` にプログラムのパスを入れます。Docker には Compose のプラグインが必要です。

### 2.2 課題

```bash
git clone https://github.com/harbor-framework/terminal-bench-2-1 "$EVAL_ROOT/terminal-bench-2-1"
TASKS="$EVAL_ROOT/terminal-bench-2-1/tasks"
```

- 取り込みは `HEAD` のコミットを記録します。比べたい計測があるときは、同じコミットを `git checkout` してください。
- 版は、利用者が指定した `--version`（既定 2.1）をそのまま記録します。フォルダが本当に 2.1 かは調べられないので、取得元を確かめてください。
- `tasks` フォルダに、変更・未追跡・無視（`.gitignore`）のファイルや、sparse checkout などで省かれたファイルがあると、取り込みを断ります。macOS の `.DS_Store` も対象です。緩める引数はありません。
- **取り込んでから推論が終わるまで、このフォルダを変えないでください。** 実行時に同じフォルダを読みます。

### 2.3 エージェントとイメージ

CommandAgent の musl バイナリと、proxy 用のイメージ（`pull --isolate-network` で取得）は、[swebench-evaluation.md](swebench-evaluation.md) の 4 章 Step 0 と同じです。

CommandAgent は v0.1.8 以降が必要です。これより前の版は `config.toml` の `step_wall_clock_cap_secs` を知らないキーとして扱い、起動に失敗します。

課題のイメージは、足りないものを一覧にしてから取得します。

```bash
commandinfer queue import-terminal-bench --tasks-dir "$TASKS" --list-missing-images > "$EVAL_ROOT/missing.txt"
while read -r image; do
  docker pull --platform linux/amd64 "$image" || break
done < "$EVAL_ROOT/missing.txt"
```

- 一覧は標準出力に 1 行に 1 つ出ます。この引数を付けると、取得も登録もしません。除外の課題のイメージは出ません。
- ローカルにあっても `--docker-platform`（既定 `linux/amd64`）と違うイメージは、一覧に入り、理由を標準エラー出力に出します。
- Docker が応答しないときは、一覧を出さずに終了コード 2 で止まります。
- Docker Hub には取得回数の上限があります（匿名は 6 時間に 100 回）。止まったときは、時間をおいて同じ 2 つのコマンドをやり直すと、残りだけを取得します。

## 3. 取り込み（GPU 課金 `$0`）

```bash
QUEUE_DB="$EVAL_ROOT/queue_tb21/queue.db"
mkdir -p "$(dirname "$QUEUE_DB")"
commandinfer queue import-terminal-bench --db "$QUEUE_DB" \
  --tasks-dir "$TASKS" \
  --run-name tb21_full \
  --commandagent-bin "$EVAL_ROOT/bin/commandagent" \
  --reasoning-effort medium \
  --data-policy cloud_allowed
```

- **除外**: 2.1 では `qemu-startup` と `qemu-alpine-ssh` を実行しません（固定の一覧）。全体の取り込みでは自動で外して表示します。ID で名指ししたときは断ります。
- **課題の選択**: `--task-ids a,b` か `--task-ids-file`（1 行に 1 つ、`#` 以降はコメント）で選びます。`--limit N` は、除外した後の課題を ID 順に数えます。結果を見てから課題を入れ替えないよう、推論の前に決めてください。
- **実行の順番**: `--limit` などで課題を選んだ後、制限時間（4.1 は上限を適用した後の値）の長い順、同じなら ID 順にジョブを登録し、優先度が同じならこの順に実行します。
- **全体か一部か**: フォルダに 89 課題があり、除外の 2 課題を除く 87 課題を 1 回で取り込んだときだけ「全体」（`full`）です。それ以外は「一部」（`partial`）と記録し、全課題を分母にした成績は出ません。
- **1 課題でも合わなければ、何も登録しません。** イメージの不足や platform の違い、動かせない課題（GPU・Compose など）、フォルダ名と `[task] name` の違い、同じ計測名への再登録などがあると、該当する ID と理由をすべて示して終了コード 2 で止まります。
- 1 つの計測名に入るのは、1 つの版の 1 つのコミットと、1 つの通信の条件（`--agent-network`）だけです。やり直すときは計測名を変えます。
- **制限時間**: エージェントの制限時間は、課題ごとの公式の値です（秒未満は切り上げ）。同じ値を CommandAgent の時間の上限にも渡します（`config.toml` の `step_wall_clock_cap_secs`。段階のある実行モードでは各段階の上限）。`--extra-arg=--step-wall-clock-cap-secs=<秒>` か `--agent-env COMMANDAGENT_STEP_WALL_CLOCK_CAP_MS=<ミリ秒>` で短くできます。CommandAgent の優先順位（コマンドの引数 → 環境変数 → `config.toml` → 既定）により、明示した値が勝ちます。ジョブの制限時間は延ばす引数はありません。以前の取り込みでは CommandAgent の既定の 900 秒で約 15 分に打ち切られていました。`summary.json` の `agent_timeout_seconds` は今と同じ値なので、記録だけでは新旧の取り込みを見分けられません。
- **プロンプト**: 課題の `instruction.md` をそのまま使います。そのため `import-swebench` の `--prompt-style`・`--network-notice`・`--task-timeout` はありません。
- `--context-budget`・`--num-predict`・`--max-iterations`・`--chat-timeout-secs`・`--execution-mode`・`--extra-arg` などの意味と既定値は `import-swebench` と同じです。`--max-iterations` の既定は 40 で、制限時間より先に効くことがあります。
- `--agent-env NAME=VALUE` で、CommandAgent の設定を環境変数として渡せます（例: `--agent-env COMMANDAGENT_EARLY_LOW_BUDGET_NOTICE=once`）。使える名前と意味は [swebench-evaluation.md](swebench-evaluation.md) の 6.3 節と同じです。端末の環境変数は渡りません。
- 既定は 1 課題 1 回です（`--max-attempts`）。
- `--agent-network package-registries` を付けると、エージェントが作業中に Debian・Ubuntu・PyPI のパッケージを取得できます。付けないときの動きとジョブの記録は今までと同じです。使う前に [7 章](#7-作業中にパッケージの配布元を使う) を読んでください。

## 4. 推論と採点（GPU 課金対象）

送り先と並列度の設定は、[swebench-evaluation.md](swebench-evaluation.md) の 6.4 節と同じです。最初に少ない課題（`--limit 3`、別の計測名）で、動くことと 1 課題の時間を確かめてください。

```bash
commandinfer queue drain --db "$QUEUE_DB" \
  --provider runpod --config qwen3.8-27b-nvfp4-131k \
  --concurrency 4 \
  --max-runtime 14400 --max-budget-usd 24 \
  --max-consecutive-errors 20
```

- **上の数値は例です。** `--max-runtime`（既定 3600 秒）は Pod の作成要求から消えるまでの上限、`--max-budget-usd` は候補 GPU の最高単価で時間に換算した上限で、短い方が効きます。課題の制限時間は 600〜12000 秒と幅が広いので、上限に当たると実行中の課題は中断になります。既定の `--max-runtime`（3600 秒）のままでは長い課題が途中で中断になるため、`--max-runtime` と `--max-budget-usd` は制限時間から見積もって付けてください。
- 採点の間も Pod は動いています。課題のイメージの起動と採点の時間も、上限に含めて見積もってください。
- `--max-consecutive-errors`（既定 5）には、採点まで進んだ不正解は数えません。エージェント・Pod・proxy・Harbor・採点の失敗を数えます。
- エージェントが起動時に送る鍵なしの GET `/v1/models` の 403 は、1 回だけで、推論の応答を中継が最後まで送れていれば、失敗に数えません。
- 開始前に、Harbor の版・課題・イメージ・エージェントを調べ、合わないものがあれば Pod を起動せずに終了コード 2 で止まります。
- 並列度を書き出しに残すには、`--concurrency` か `concurrency.yaml` で指定します。指定しないと `null` になります。
- 上限で止まったときは、始まっていない課題だけが次の `queue drain` で動きます。中断した課題は自動ではやり直しません。やり直すときは `commandinfer queue retry <job_id>` を使います。
- 終了後は `commandinfer queue status --db "$QUEUE_DB"` と RunPod のコンソールで、Pod が残っていないことを確かめます。

## 5. 書き出し（GPU 課金 `$0`）

```bash
commandinfer queue export-terminal-bench --db "$QUEUE_DB" \
  --run-name tb21_full --out "$EVAL_ROOT/export_tb21_full"   # 新しい、または空のフォルダ
```

| 出力 | 内容 |
| :--- | :--- |
| `batch/results.jsonl` | 1 課題 1 行。始まっていない課題は行にならない |
| `batch/summary.json` | 件数・成績・時間・コスト・計測の条件 |
| `runs/<課題 ID>/events.jsonl` | CommandAgent のイベント |

課題は、登録の順番に関係なく ID 順に書き出します。

`export-swebench` と共通のキーは同じ意味です。差分はないので `patches/` は作らず、`patch` は `none`（中断は `interrupted`）になります。

### 5.1 各行

| `outcome` | 意味 | `status` |
| :--- | :--- | :--- |
| `correct` | 報酬が 1 以上。時間切れの後の正解も含む | `ok` |
| `incorrect` | 採点され、報酬が 1 未満 | `failed`（時間切れは `timeout`） |
| `scoring_failed` | 有効な報酬がない（採点の時間切れ、Harbor の失敗など） | `failed`（時間切れは `timeout`） |
| `failed` | 採点の前、または採点の後の片付けで試行が失敗した。報酬が出ていても数えず、`reward` は `null` | `failed` |
| `aborted` | 上限・Ctrl-C・異常終了で中断した | `aborted` |

- `agent_timed_out` は、エージェントが制限時間に達したかどうかです。`agent_timeout_seconds` は適用した値、`official_agent_timeout_seconds` は公式の値です。
- `stop_reason` は、エージェントが報告した終了理由です。
- `wall_s` は試行全体の時間で、コンテナの起動と採点を含みます。
- `prompt_tokens`・`completion_tokens` は proxy の計測値で、今は計測していないため `null` です。`agent_reported_*_tokens` は、CommandAgent が `events.jsonl` に書いた**自己申告**の合計です。イベントがない・壊れている・途中で切れている、または数のない応答が 1 つでもあれば `null` です。

試行が複数あるときは、終わった試行のうち最後のものを使います。その件数が `retried_tasks` で、0 でない成績は「1 回で解けた割合」ではありません。

### 5.2 成績の読み方

`summary.json` の成績は、分母の違う 2 つです。

| キー | 分母 |
| :--- | :--- |
| `score_without_excluded` | 取り込んだ課題数。全体なら 87（除外後） |
| `score_all_tasks` | 除外を含む全課題数の 89。除外の課題は不正解と同じ扱い。一部の取り込みでは `null` |

- 採点の失敗・中断・未実行も、どちらの成績でも「正解でない」と数えます。その件数が `ungraded` です。**`ungraded` が 0 でない成績は、途中の値です。**
- **公式の順位表の値と並べないでください。** エージェントは作業中に推論以外の通信ができず（7 章の計測でも、決まった配布元だけ）、公式の条件と違います。`comparable_to_official_leaderboard` は常に `false` です。
- `isolated` は、書き出したすべての試行で隔離を確認できたときだけ `true` です。隔離の前に失敗した試行や、中断した試行があると `false` になります。課題ごとの値は各行にあります。
- 計測どうしを比べるときは、`benchmark_commit`・`scope`・`excluded_tasks`・`harbor_version`・`concurrency`・エージェントの設定が同じことを確かめます。
- `--agent-env` を使った計測では、`agent_env` に設定の名前と値が残ります。`null` は、課題によって設定が違うことを示し、書き出しのときに警告も出ます。使わなかった計測には、このキーはありません。

### 5.3 断られるとき

次のどれかがあると、該当する課題をすべて示し、何も書かずに終了コード 2 で止まります。

- 実行中の試行がある、または同じ課題のジョブが 2 つある。
- 1 つの計測名に、2 つのコミット・版・通信の条件がある。
- `harbor_result.json` がない・壊れている・試行の記録と矛盾する。公式の制限時間が取り込みのときと違う場合（課題のフォルダを途中で変えた場合）も含みます。中断した試行と、準備の前に失敗した試行には、このファイルがなくても構いません。

## 6. Terminal-Bench 4.1

4.1（v4.1.0、66 課題）の課題には `docker_image` がありません。環境・Compose のほかのサービス・verifier のイメージを、取り込みの前に `queue prepare-terminal-bench` で手元に作ります。

```
課題の取得 → queue prepare-terminal-bench --list-only → queue prepare-terminal-bench → queue import-terminal-bench --version 4.1 → queue drain → queue export-terminal-bench
```

2.1 との違いだけを書きます。書いていないこと（Harbor・エージェント・proxy のイメージ・送り先・書き出しのキー）は 2.1 と同じです。

### 6.1 イメージの準備（GPU 課金 `$0`）

```bash
TASKS41="$EVAL_ROOT/terminal-bench-4-1/tasks"
commandinfer queue prepare-terminal-bench --tasks-dir "$TASKS41" --list-only > "$EVAL_ROOT/images41.tsv"
commandinfer queue prepare-terminal-bench --tasks-dir "$TASKS41"
```

- **イメージを作り、取得するのはこのコマンドだけです。** `queue import-terminal-bench` と `queue drain` は、今までどおり何も作らず、何も取得しません。
- `--list-only` は、作る前に対象を確かめる引数です。1 行に 1 つ、課題・役割・すること（`build`・`pull`・`present`・`other-platform`）・名前・作る元を、タブ区切りで標準出力に出します。何も作らず、何も取得しません。必要なディスクの目安は、`build` と `pull` の行の数から見積もってください。`other-platform` は、同じ名前のイメージが `--docker-platform` と違う platform で手元にあることを示します（使わず、作り直しもしません）。これがあるとき、または準備できない課題があるときは、終了コード 1 で終わります。
- 作ったイメージの名前は `commandinfer-terminal-bench/<課題 ID>:<コミット>-<役割>` です。役割は `main`（エージェントが動く環境）・`service-<サービス名>`・`verifier` です。
- Compose のサービスが外部のイメージを直接使うとき（`image:`、`build:` のない `main` を含む）は、英数字で始まり digest を書いた参照（`name@sha256:...`）だけを、その参照で取得します。digest のないものは、その課題の失敗になります。`main` に `build:` も `image:` もなければ `environment/` から作ります。
- Compose の `build:` で使えるのは `context`・`dockerfile`・`args`・`target`・`no_cache` です。`dockerfile` は `context` からの相対で、`environment/` の中にあればよい（Compose と同じ）。`args` の値は文字列・数・真偽で、値のない名前は（Docker が端末の環境から値を取るため）断ります。`no_cache: true` は `--no-cache`、`target` は `--target` になります。ほかの設定はその課題の失敗になります。
- 時間の上限は、構築が課題の `build_timeout_sec` の 3 倍（amd64 を別の CPU で作ると遅いため）、取得が 1 時間です。時間切れはその課題の失敗です。時間切れ・Ctrl-C・SIGTERM のときは、docker とそれが起動した子のプロセス（buildx など）をまとめて終わらせ、終わったことを確かめてから止まります。Ctrl-C・SIGTERM では残りの課題へ進まず、ほかの queue コマンドと同じ終了コード 130 で終わります。
- 構築の途中で `tasks` フォルダのコミットや中身が変わると、その課題を失敗にし、違う中身のおそれがあるイメージの名前を示して止まります。示されたイメージは消してください（このコマンドは消しません）。
- **すでにあるイメージは作り直しません。何も消しません。** やり直すときは同じコマンドを実行すると、足りないものだけを作ります。作り直したいイメージは、利用者が `docker image rm` で消してから実行してください。
- 1 つの課題が失敗しても、残りの課題を続けます。最後に、失敗した課題と理由をすべて示し、終了コード 1 で終わります。`main` とサービスの失敗は Docker の出力の末尾 20 行まで、verifier の失敗は、出力に採点のテストが含まれることがあるため、終了コードと時間切れだけを示します。
- イメージの名前にコミットが入るため、`tasks` フォルダに変更・未追跡・無視のファイルがあると断ります（2.1 の取り込みと同じ）。Docker が応答しないときは、終了コード 2 で止まります。
- 作成は Docker Hub から元のイメージを取得することがあります。取得回数の上限は 2.3 節と同じです。
- `solution/` は開かず、Docker にも渡しません。`tests/` は verifier のイメージを作るために Docker に渡すだけで、中身を読みません。Docker には、`RUNPOD_API_KEY`・`HF_TOKEN`・そのほかの鍵を渡しません。渡す環境変数は `PATH`・`HOME`・`USER`・`LOGNAME`・`TMPDIR`・`LANG`・`TZ`・`LC_*`・proxy の設定と、`DOCKER_HOST`・`DOCKER_CONFIG`・`DOCKER_CONTEXT`・`DOCKER_TLS_VERIFY`・`DOCKER_CERT_PATH`・`DOCKER_API_VERSION`・`DOCKER_BUILDKIT`・`BUILDKIT_PROGRESS`・`XDG_CONFIG_HOME`・`XDG_RUNTIME_DIR` だけです。`DOCKER_AUTH_CONFIG` などは渡しません（`docker login` の設定は `HOME`・`DOCKER_CONFIG` のファイルから読まれます）。
- GPU の 3 課題は作りません（6.2 節）。`--task-ids`・`--task-ids-file`・`--limit` は取り込みと同じです。

### 6.2 取り込み

```bash
commandinfer queue import-terminal-bench --db "$QUEUE_DB" --version 4.1 \
  --tasks-dir "$TASKS41" --run-name tb41_full \
  --commandagent-bin "$EVAL_ROOT/bin/commandagent" --data-policy cloud_allowed
```

- **除外**: GPU が要る 3 課題（`fp8-rmsnorm-gemm`・`jax-speedrun-gpu`・`math-eval-grader`）を、固定の一覧で実行しません。
- **全体か一部か**: フォルダに 66 課題があり、除外の 3 課題を除く 63 課題を 1 回で取り込んだときだけ「全体」（`full`）です。
- **イメージ**: 全サービスと verifier のイメージを、6.1 節の名前でローカルから調べ、それぞれの digest をジョブに記録します。1 つでも足りない・platform が違うものがあれば、1 件も登録せず、課題と役割をすべて示して終了コード 2 で止まります。`--list-missing-images` は 4.1 では使えません（6.1 節の `--list-only` を使います）。
- **制限時間**: エージェントの制限時間は、課題ごとの公式の値（秒未満は切り上げ）と 1 時間の短い方です。公式の値は最大 8 時間なので、多くの課題で短縮になります。`config.toml` の `step_wall_clock_cap_secs` には、3600 秒の上限を適用した後の値が入ります。延ばす引数はありません。
- **渡さない設定**: MCP サーバー・skills を使う課題（`medical-claims-processing`・`cumulative-layout-shift`）も除外しません。エージェントにはその設定を渡さず、渡していないことを結果に書きます。

### 6.3 推論と採点

- 1 課題が複数のコンテナ（サービスと verifier）を使います。1 課題の必要量は、main とサービスのメモリの合計と、verifier のメモリの大きい方です（verifier はほかのコンテナを消した後に動きます）。メモリを書いていないコンテナは、runner が付ける `--memory` の値で数えます。並列度の数だけ大きい課題を足した量が Docker のメモリを超えそうなときは、`queue drain` が警告します（止まりません）。並列度を下げるか、Docker のメモリを増やしてください。数が大きすぎて計算できないときは、警告を省きます。

### 6.4 書き出し

5 章のキーに加えて、4.1 では次を書きます。

| 場所 | キー | 内容 |
| :--- | :--- | :--- |
| 各行 | `agent_timeout_shortened` | 公式の値より短い制限時間で動かしたか |
| 各行 | `task_tools_not_given` | 渡していない課題の設定（`mcp_servers` の名前と `skills`）。取り込みのときの記録から出し、試行の結果と照合します |
| `summary.json` | `agent_timeout_policy` | `official_capped`（公式の値と上限の短い方）。2.1 は `official` |
| `summary.json` | `agent_timeout_cap_seconds` | 上限の 3600 |
| `summary.json` | `official_agent_timeout_seconds` | 公式の値の最小と最大 |
| `summary.json` | `agent_timeout_shortened_tasks` | 短縮した課題の ID |
| `summary.json` | `task_tools_not_given` | 設定を渡さなかった課題ごとの、渡さなかった設定。実行していない課題も含みます |

- `score_without_excluded` の分母は取り込んだ課題数（全体なら 63）、`score_all_tasks` の分母は除外を含む 66 です。
- 制限時間を短縮し、MCP・skills を渡していないので、公式の条件とはさらに違います。公式の順位表の値と並べないでください。
- 公式の制限時間が取り込みのときと違う試行、短縮や渡していない設定の記録がジョブと合わない試行、取り込みの記録（公式の制限時間・渡していない設定）が欠けている・壊れている・制限時間と合わないジョブがあると、何も書かずに終了コード 2 で止まります。

## 7. 作業中にパッケージの配布元を使う

公式の条件では、エージェントは作業中にインターネットを使えます。既定の計測では推論以外の通信をすべて遮断するため、`apt` や `pip` が要る課題は、モデルの力と関係なく不正解になることがあります。`--agent-network package-registries` は、この差の一部だけを埋める条件です。2.1 と 4.1 のどちらでも使えます。

```bash
commandinfer queue import-terminal-bench --db "$QUEUE_DB" \
  --tasks-dir "$TASKS" --run-name tb21_registries \
  --commandagent-bin "$EVAL_ROOT/bin/commandagent" \
  --data-policy cloud_allowed \
  --agent-network package-registries
```

- `--data-policy cloud_allowed` が必要です。取得する URL が外に出るためです。
- `--extra-arg=--offline` とは一緒に使えません（矛盾するため、取り込みを断ります）。
- `queue drain`・`queue export-terminal-bench` の引数は変わりません。`queue drain` は、選んだジョブが開始時の候補にあるときだけ、中継のコンテナを 1 つ起動します。イメージは推論の proxy と同じものを使い、取得はしません。
- 候補に選んだジョブがない `queue drain` の実行中に、選んだジョブを足しても、その drain では動きません。警告を 1 回出し、ジョブは待ちのまま次の drain で動きます。

### 7.1 使える配布元と、使えないもの

エージェントのコンテナは今までどおり外へ直接は出られず、名前も引けません。つながるのは推論の proxy と中継だけです。中継が許すのは、次の読み取り（`GET`・`HEAD`）だけです（一覧の版 1）。

| 配布元 | 使い方 |
| :--- | :--- |
| Debian・Ubuntu のパッケージの公式ミラー（`http://`） | `http_proxy` を読む `apt` など |
| PyPI の索引とファイル | `pip` と `uv`。索引の URL を環境変数で中継に向けます |

| 動かないもの | 理由 |
| :--- | :--- |
| `https://` の URL への直接の接続（`curl https://...`、`git clone`、npm、Hugging Face など） | 中継は `CONNECT` を断り、暗号化された通信の中身を見ずに通すことをしません |
| `uv.lock` などに書かれたファイルの URL からの取得 | `files.pythonhosted.org` への `https://` の直接の接続になるため |
| `https://` の apt の取得元（PPA や他社のリポジトリを含む） | 同じ理由 |
| `uv` による Python 本体の取得 | 配布元が一覧になく、止めています |
| 環境変数を消して動かすコマンド（`sudo` の既定の設定、`env -i` など） | 中継の場所を環境変数だけで伝えるため。`sudo -E` なら動くことがあります |

**CommandAgent の制限（大事な点）**: 中継の場所は、環境変数（`http_proxy`・`PIP_INDEX_URL`・`UV_DEFAULT_INDEX` など）で CommandAgent のプロセスに渡します。ところが CommandAgent（v0.1.27 のソースで確認）は、Bash の道具で起動するコマンドに、`PATH`・`HOME` など決まった名前の環境変数しか渡しません。そのため、**CommandAgent の側がこれらの変数を渡すようになるまで、モデルが Bash で実行する `apt`・`pip`・`uv` は、そのままでは中継を使いません**（モデルが URL を自分で指定したときを除きます）。CommandInfer は課題のコンテナに設定ファイルを置いて補うことはしません。少ない課題で動かし、`summary.json` の `agent_network.requests` が 0 でないことを確かめてから、全体を計測してください。

### 7.2 記録と読み方

| 場所 | キー・ファイル | 内容 |
| :--- | :--- | :--- |
| 各行・`summary.json` | `agent_network` | 条件（`policy`）、一覧の版（`list_version`）、要求の数（`requests` = `allowed` + `refused` + `failed` + `cut`）、断った理由と件数（`reasons`）、受け取ったバイト数（`bytes_down`）。中継が数を出す前に失敗した試行では、数が `null` です |
| `summary.json` | `agent_network.tasks_with_requests` など | 要求のあった課題の数、数のない課題、記録が上限で切れた課題 |
| `summary.json` | `comparable_to_default_agent_network` | 常に `false` |
| `runs/<課題 ID>/package_requests.jsonl` | — | 取得の一覧（時刻・URL・状態・大きさ・SHA-256・断った理由）。URL の利用者名・パスワード・クエリ・フラグメントは消してあります |

- `isolated` は `false` になります。「推論以外の通信がない」という意味を変えないためです。
- **この条件の成績は、公式の順位表とも、既定の条件の計測とも並べないでください。** 比べるときは、`agent_network` の条件と一覧の版が同じ計測どうしにします。1 つの計測名に、違う条件や違う版は混ざりません（取り込みと書き出しで断ります）。
- **パッケージの版は日付で固定していません。** 配布元の中身は日々変わるので、比べる計測は近い時期に行い、取得の一覧の SHA-256 で差を確かめてください。
- 中継の接続が残っていないことを確かめられなかった試行は、採点せずに失敗にします。
- 配布元を足すときは、断った記録（`refused` の URL と理由）を根拠にし、一覧の版を上げます。版を上げると、前の版で取り込んだ待ちのジョブは断られるので、取り込み直します。
