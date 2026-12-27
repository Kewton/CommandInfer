# Terminal-Bench 2.1 評価手順

Terminal-Bench 2.1 の課題をジョブキューに取り込み、CommandInfer で起動したモデルと CommandAgent で解かせ、公式の Harbor で採点して結果を書き出す手順です。

```
課題の取得 → 不足イメージの一覧と取得 → queue import-terminal-bench → queue drain → queue export-terminal-bench
```

- 1 課題の実行は、Harbor の 1 回の試行（trial）です。Harbor がコンテナの起動と採点を行い、その間に CommandInfer がエージェントを動かします。仕組みは [design-zero-trust-queue.md](design-zero-trust-queue.md) の 10.2 節を参照してください。
- 対応しているのは 2.1 だけです。`--version 4.1` は終了コード 2 で断ります。
- **GPU の課金が起きるのは `queue drain` だけです。** 取り込みと書き出しは、何も取得せず、何も起動しません。

## 1. 守られること

| 対象 | 扱い |
| :--- | :--- |
| `solution/`（模範解答） | 取り込みも書き出しも開かない。実行時もコピーしない |
| `tests/`（採点のテスト） | 取り込みも書き出しも開かない。エージェントが止まり、一時的な鍵が失効した後に、Harbor がコンテナに入れる |
| `task.toml` の採点の欄 | キューのデータベース・画面・エラー文・書き出しに出さない |
| エージェントの通信 | 推論の proxy だけ。採点の段階だけ、課題の公式の設定に戻す |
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
- **全体か一部か**: フォルダに 89 課題があり、除外の 2 課題を除く 87 課題を 1 回で取り込んだときだけ「全体」（`full`）です。それ以外は「一部」（`partial`）と記録し、全課題を分母にした成績は出ません。
- **1 課題でも合わなければ、何も登録しません。** イメージの不足や platform の違い、動かせない課題（GPU・Compose など）、フォルダ名と `[task] name` の違い、同じ計測名への再登録などがあると、該当する ID と理由をすべて示して終了コード 2 で止まります。
- 1 つの計測名に入るのは、1 つの版の 1 つのコミットだけです。やり直すときは計測名を変えます。
- **制限時間**: エージェントの制限時間は、課題ごとの公式の値です（秒未満は切り上げ）。変える引数はありません。
- **プロンプト**: 課題の `instruction.md` をそのまま使います。そのため `import-swebench` の `--prompt-style`・`--network-notice`・`--task-timeout` はありません。
- `--context-budget`・`--num-predict`・`--max-iterations`・`--chat-timeout-secs`・`--execution-mode`・`--extra-arg` などの意味と既定値は `import-swebench` と同じです。`--max-iterations` の既定は 40 で、制限時間より先に効くことがあります。
- `--agent-env NAME=VALUE` で、CommandAgent の設定を環境変数として渡せます（例: `--agent-env COMMANDAGENT_EARLY_LOW_BUDGET_NOTICE=once`）。使える名前と意味は [swebench-evaluation.md](swebench-evaluation.md) の 6.3 節と同じです。端末の環境変数は渡りません。
- 既定は 1 課題 1 回です（`--max-attempts`）。

## 4. 推論と採点（GPU 課金対象）

送り先と並列度の設定は、[swebench-evaluation.md](swebench-evaluation.md) の 6.4 節と同じです。最初に少ない課題（`--limit 3`、別の計測名）で、動くことと 1 課題の時間を確かめてください。

```bash
commandinfer queue drain --db "$QUEUE_DB" \
  --provider runpod --config qwen3.8-27b-nvfp4-131k \
  --concurrency 4 \
  --max-runtime 14400 --max-budget-usd 24 \
  --max-consecutive-errors 20
```

- **上の数値は例です。** `--max-runtime`（既定 3600 秒）は Pod の作成要求から消えるまでの上限、`--max-budget-usd` は候補 GPU の最高単価で時間に換算した上限で、短い方が効きます。課題の制限時間は 600〜12000 秒と幅が広いので、上限に当たると実行中の課題は中断になります。
- 採点の間も Pod は動いています。課題のイメージの起動と採点の時間も、上限に含めて見積もってください。
- `--max-consecutive-errors`（既定 5）には、採点まで進んだ不正解は数えません。エージェント・Pod・proxy・Harbor・採点の失敗を数えます。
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
- **公式の順位表の値と並べないでください。** エージェントは作業中に推論以外の通信ができず、公式の条件と違います。`comparable_to_official_leaderboard` は常に `false` です。
- `isolated` は、書き出したすべての試行で隔離を確認できたときだけ `true` です。隔離の前に失敗した試行や、中断した試行があると `false` になります。課題ごとの値は各行にあります。
- 計測どうしを比べるときは、`benchmark_commit`・`scope`・`excluded_tasks`・`harbor_version`・`concurrency`・エージェントの設定が同じことを確かめます。
- `--agent-env` を使った計測では、`agent_env` に設定の名前と値が残ります。`null` は、課題によって設定が違うことを示し、書き出しのときに警告も出ます。使わなかった計測には、このキーはありません。

### 5.3 断られるとき

次のどれかがあると、該当する課題をすべて示し、何も書かずに終了コード 2 で止まります。

- 実行中の試行がある、または同じ課題のジョブが 2 つある。
- 1 つの計測名に、2 つのコミットまたは版がある。
- `harbor_result.json` がない・壊れている・試行の記録と矛盾する。公式の制限時間が取り込みのときと違う場合（課題のフォルダを途中で変えた場合）も含みます。中断した試行と、準備の前に失敗した試行には、このファイルがなくても構いません。
