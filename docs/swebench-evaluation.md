# SWE-bench 評価ガイド（Host モード vs Docker コンテナ実行モード）

CommandInfer の `commandinfer batch` と専用評価パイプライン（`scripts/swebench_eval.py` / `scripts/swebench_task_runner.py`）を使い、**Host 実行モード** と **Docker コンテナ実行モード（公式 `SWE-bench_Verified` `conda testbed` 環境）** の両方で `CommandAgent` を再現可能にベンチマークする手順書です。

> **batch の経路とキューの経路の使い分け**
> - **2〜5 章（batch の経路）**: `commandinfer batch` と `scripts/swebench_eval.py` による既存の計測手順です。従来のバッチ実行を再現・比較するときに使います。
> - **6 章（キューの経路）**: `queue import-swebench` / `queue drain` / `queue export-swebench` でジョブキューに載せ、同じ採点・分析スクリプトへ渡します。隔離実行・検疫したパッチの確認・ジョブ単位のやり直しをキューで管理するときに使います。

評価用スクリプト（`scripts/swebench_*.py`）は配布パッケージには含まれず、リポジトリのチェックアウトから実行します。隔離プロキシ `commandinfer.vllm_proxy`（`src/commandinfer/vllm_proxy.py`）を import するため、`uv sync` 済みのプロジェクト環境（`.venv` を有効化した `python3`、または `uv run python3 ...`）で実行してください。

---

## 1. Host モード vs Docker モードの比較

| 観点 | Host モード (`--mode host`) | Docker モード (`--mode docker`) |
|---|---|---|
| **エージェント実行場所** | ホスト OS（macOS 等）上の隔離 git worktree | 各タスク専用の公式 SWE-bench `linux/amd64` コンテナ内（`/testbed`） |
| **OSS 依存環境 (`conda testbed`)** | なし（ホストの共通 Python のみ） | **あり**（`CONDA_PREFIX=/opt/miniconda3/envs/testbed` が `PATH` 先頭に設定済み） |
| **実テスト (`pytest` 等) による自己検証** | 不可（検証シム作成でターン消費しやすい） | **可能**（リポジトリ公式テストを実行して修正を自己検証できる） |
| **必要な CommandAgent バイナリ** | ホスト OS 向け（例: `aarch64-apple-darwin`） | **Linux 静的リンクバイナリ**（`x86_64-unknown-linux-musl` 推奨） |
| **推奨並列数（macOS Docker Desktop 16 CPU / 48GB RAM 目安）** | `--concurrency 16` | `--concurrency 16 --docker-concurrency 8`（または `6`〜`12`） |
| **主な用途** | 高速・低コストな純粋コード読解/編集ベースライン | 実環境テストフィードバックを含む実戦ベンチマーク・A/B 比較 |

> **なぜ `x86_64-unknown-linux-musl` バイナリを推奨するのか？**
> SWE-bench の公式評価イメージは古い Ubuntu / Debian ベース（古い glibc）を含むため、`x86_64-unknown-linux-gnu` バイナリは glibc バージョン不一致で起動失敗する場合があります。**static-pie リンクの `x86_64-unknown-linux-musl`** を利用することで全リポジトリのイメージで依存エラーなく動作します。

---

## 2. コンテナライフサイクル・ネットワーク隔離と 3 重クリーンアップ設計

### 2.1 カーネルレベルの外部通信遮断（`--isolate-network`、非汚染計測に推奨）

Docker モードで外部パッケージレジストリ（PyPI / GitHub 等）からの解答取得・データ汚染をエージェント実装に依存せずカーネル層で遮断するため、オプトインの **`--isolate-network`** モードを提供しています（既存の `--mode host` および非隔離 `--mode docker` とは 100% 後方互換です）。

- **外部経路ゼロの `--internal` Docker ネットワーク**:
  - タスクコンテナは `docker network create --internal` で作成した内部専用ネットワークのみに接続され、外部インターネットへのデフォルトゲートウェイも外部 DNS 解決も持ちません。
  - コンテナ内からの `pip download`、`git clone` / `git ls-remote`、`curl`、Python の `socket.create_connection` / `socket.getaddrinfo` はすべてカーネルネットワーク層で即座に失敗します。
- **単一エンドポイント HTTP/1.1 + SSE リバースプロキシサイドカー (`src/commandinfer/vllm_proxy.py`)**:
  - ネイティブアーキテクチャの軽量イメージ（既定: `python:3.12-slim`、`--proxy-image` で変更可）上に標準ライブラリのみで実装されたプロキシを起動し、`--cap-drop=ALL --read-only --memory 256m` と `:ro` マウントでハードニングします。
  - サイドカーのみが `bridge`（外部 RunPod vLLM 向け）と `--internal` ネットワークの双方に接続し、タスクコンテナには `http://ci-vllm-proxy:8080/v1` のみを公開します。
  - **厳格な許可リスト & SSRF 防御**: 許可ルートは `GET /v1/models`・`POST /v1/chat/completions`・`POST /v1/responses` のみ。`CONNECT`、異種 `Host` ヘッダ、絶対 URL プロキシ要求、`/metrics` や `/v1/../metrics` などの許可外パスはすべて HTTP `403` で拒否し、上流からの `3xx` リダイレクトも決して追従しません。
  - **HTTP/1.1 SSE ストリーミング**: `protocol_version = "HTTP/1.1"`・`TCP_NODELAY`・即時 `flush()` により、`CommandAgent` のツール呼び出し付き `text/event-stream` ストリーミングを低遅延で中継します。
  - **バッチ共有と単独実行**: `commandinfer batch --isolate-network` ではバッチ全体で 1 つの `--internal` ネットワークとサイドカーを共有し（ログは `<output_dir>/logs/vllm_proxy.stderr.log`）、ホスト側の `/v1/models` ヘルスチェックや `/metrics` 収集は実 RunPod エンドポイントへ直接アクセスします。`swebench_task_runner.py --isolate-network` の単独起動時はタスク専用ネットワーク＋サイドカーを自動生成・自動破棄します。

### 2.2 3 重クリーンアップ設計（コンテナ → ネットワーク順序保証）

Docker モードでは、タスクの非ゼロ終了・タイムアウト・`SIGINT` / `SIGTERM`・予算停止・サーキットブレーカー発動のいずれの経路でも **`Unstopped containers: 0`** および **`leftover_networks: []`** を保証するため、**必ず全コンテナを強制削除してから管理ネットワークを削除する** 3 層の安全機構を組み込んでいます。

1. **ランナー内部タイムアウト & シグナルハンドリング (`scripts/swebench_task_runner.py`)**:
   - 各コンテナには一意な名前（`ci-sweb-<instance>-<rand>`）およびラベル（`managed_by=commandinfer`, `commandinfer.mode=swebench`, `commandinfer.instance_id=...`, `commandinfer.batch_id=<COMMANDINFER_BATCH_ID>`）を付与します。
   - `prepare` 時に `--container-timeout` を `task_timeout - 15s` に設定するため、外側の `commandinfer batch` タイムアウトより前にランナー自身が `git -C /testbed diff` を救出し、`finally` で `docker rm -f <container_name>` を実行します（単独 `--isolate-network` 時は続けてプロキシサイドカー削除 → `--internal` ネットワーク削除を実行）。
2. **バッチプール終了時のラベル一掃スイーパー (`src/commandinfer/batch.py`)**:
   - `commandinfer batch` はバッチごとに予約環境変数 `COMMANDINFER_BATCH_ID` を自動注入し、プール終了時（`finally`）にサイドカーおよび残存タスクコンテナを `docker rm -f` で強制削除したあと、`label=commandinfer.batch_id=<id>` の `--internal` ネットワークを `docker network rm` で削除します。
   - 掃除結果（`swept_container_ids`, `unstopped_containers`, `swept_network_ids`, `leftover_networks`）は `{output_dir}/summary.json` の `docker_cleanup` フィールドおよび stderr サマリーへ自動記録されます。
3. **手動検査・緊急掃除ユーティリティ (`scripts/swebench_eval.py cleanup`)**:
   - 万一のホスト強制再起動後なども `python3 scripts/swebench_eval.py cleanup` で `managed_by=commandinfer` コンテナと管理ネットワークを順序通りに一括検査・削除できます。`unstopped_containers == 0` かつ `leftover_networks == []` のときのみ終了コード `0` を返します。

### 2.3 環境変数注入とシークレット保護
- 非隔離モードでは `COMMANDINFER_BASE_URL`, `COMMANDINFER_API_KEY`, `COMMANDINFER_MODEL`, `COMMANDINFER_CONTEXT_BUDGET` に加え、`OPENAI_BASE_URL` / `OPENAI_API_KEY` および任意の `COMMANDAGENT_*` を注入します（`COMMANDINFER_API_KEY` / `OPENAI_API_KEY` は `docker run -e KEY` の環境継承形式で渡し、`ps aux` やコマンドログへ露出しません）。
- **`--isolate-network` モードではシークレット完全非露出**:
  - 実 `COMMANDINFER_API_KEY` はプロキシサイドカーのみへ値なし `-e COMMANDINFER_API_KEY`（環境継承）で渡し、サイドカーが上流リクエストへ `Authorization: Bearer <KEY>` を強制上書き注入します。
  - タスクコンテナには `COMMANDINFER_BASE_URL=http://ci-vllm-proxy:8080/v1` と非シークレットのプレースホルダー鍵（`commandinfer-proxy-local`）のみを注入するため、**実 API キーも RunPod プロキシホスト名もタスクコンテナの `env` や `docker inspect` に一切現れません**。
- `RUNPOD_API_KEY` と `HF_TOKEN` はホスト側およびコンテナ側の双方で完全に遮断されます。

---

## 3. macOS Docker Desktop リソース管理と `--docker-concurrency`

Apple Silicon Mac 上で `linux/amd64` イメージを並列稼働させる場合、vLLM 側の上限（`--concurrency 16`）とは別に Docker Desktop の CPU / メモリ制約に合わせて **`--docker-concurrency`** および 1 コンテナあたりの **`--docker-cpus` / `--docker-memory`** を設定してください。

| Docker Desktop 割当 (CPU / RAM) | 推奨 `--docker-concurrency` | 推奨 `--docker-cpus` / `--docker-memory` | 公式採点 `--max-workers` |
|---|---:|---|---:|
| 8 CPU / 16–24GB RAM | `4` | `--docker-cpus 2 --docker-memory 4g` | `4` |
| 12 CPU / 32GB RAM | `6`–`8` | `--docker-cpus 2 --docker-memory 4g` | `6` |
| 16 CPU / 48GB RAM | `8`–`12` | `--docker-cpus 2 --docker-memory 4g`（または無制限） | `6` |

---

## 4. 再現可能な End-to-End 実行手順

### Step 0: 事前準備（GPU 課金 `$0`）

```bash
cd /path/to/CommandInfer

# 1. Docker Desktop の稼働・リソース確認
docker info --format '{{.ServerVersion}} | CPUs={{.NCPU}} | Mem={{.MemTotal}}'

# 2. CommandAgent Linux static-pie (musl) バイナリを取得（例: v0.1.8）
EVAL_ROOT="/Volumes/SSD_NX/CommandInfer_eval"
mkdir -p "$EVAL_ROOT/bin_v018_linux"
gh release download v0.1.8 -R Kewton/CommandAgent \
  -p 'commandagent-*-x86_64-unknown-linux-musl.tar.gz' \
  -D "$EVAL_ROOT/bin_v018_linux"
tar -xzf "$EVAL_ROOT/bin_v018_linux"/commandagent-*-x86_64-unknown-linux-musl.tar.gz \
  -C "$EVAL_ROOT/bin_v018_linux"

# 3. 取得前チェック（容量と Docker Hub の取得枠。何も pull しない）
docker login   # 未ログインなら推奨（Personal で 6 時間あたり 200 回）
python3 scripts/swebench_eval.py pull \
  --dataset "$EVAL_ROOT/datasets/swebench_24.jsonl" \
  --isolate-network \
  --preflight-only

# 4. 対象タスクの公式 SWE-bench linux/amd64 イメージ（および --isolate-network 用のネイティブプロキシイメージ）を事前 pull
python3 scripts/swebench_eval.py pull \
  --dataset "$EVAL_ROOT/datasets/swebench_24.jsonl" \
  --platform linux/amd64 \
  --isolate-network \
  --workers 4
```

> **取得前チェック（`pull` の preflight、既定で有効）**: `pull` は取得を始める前に次を表示します（`--preflight-only` は表示して終了、`--no-preflight` で省略）。ローカルに全部あるときは従来どおり何も表示しません。
> - **容量**: 未取得イメージ数 × 平均サイズ × 1.35（containerd のイメージストアは圧縮データと展開後データを両方持つため）を、Docker のデータ領域の空きと比べます。平均はローカルの SWE-bench イメージの「固有サイズ」（他イメージと共有しない分）の平均で、3 個未満なら 1.0 GB（`--avg-image-gb` で上書き）。空きは、macOS の Docker Desktop では `Docker.raw` の設定上限から割り当て済みを引いた値とホスト側ボリュームの空きの小さい方です（VM 内で消したイメージの領域は trim されるまで戻らないため少なめに出ることがあります）。Linux では `DockerRootDir` のファイルシステムの空きです。どちらも読めなければ `--free-gb` で与えます。**不足なら取得前に終了コード 1 で止まり**、`--force` で続行します。
> - **Docker Hub の取得枠**: ログイン状態は Docker CLI 設定の `auths` の**レジストリ名だけ**で判定します（認証情報は読みません）。未ログインなら Docker が文書化している方法（`ratelimitpreview/test` への HEAD。取得回数を消費しない）で匿名の上限・残り・窓の長さを問い合わせ、ログイン済みや問い合わせ失敗時は文書の既定値（未ログイン 100 回・Personal 200 回／6 時間）を使います（`--pull-limit`・`--pull-window-hours` で上書き、`--no-registry-probe` で問い合わせなし）。2026-12-10 の実測ではヘッダーが `100;w=3600`（1 時間窓）で、文書の 6 時間とは異なっていました。今の窓に収まる数と全体に必要な窓数を表示します。枠を超えても警告だけで、下の 429 処理で待ちながら進みます。
> - **HTTP 429 の扱い**: 1 つの取得失敗でプール全体を止めず、レート制限のエラーは全ワーカー共通のバックオフ（初回 `--rate-limit-wait` 60 秒、倍々で最大 30 分、成功で初期化）で再試行します（1 イメージあたり `--max-retries` 回、既定 8）。待ち時間の合計が `--max-rate-limit-wait`（既定は窓 1 つ分）を超えるときは新しい取得を始めず、「HH:MM 以降に `pull` を再実行」と表示します。最後まで取れなかったイメージは一覧を出して終了コード 1 で終わり、取得済みのイメージは残るので再実行で続きから取れます。

### Step 1: タスクマニフェスト生成（`prepare`）

#### Docker モード（`conda testbed` 環境あり）

```bash
# 3–4 問スモーク用（--instance-ids 省略時はデータセット全件；非汚染計測には --isolate-network を推奨）
python3 scripts/swebench_eval.py prepare \
  --mode docker \
  --isolate-network \
  --dataset "$EVAL_ROOT/datasets/swebench_24.jsonl" \
  --eval-root "$EVAL_ROOT" \
  --run-name v018_docker_smoke \
  --commandagent-bin "$EVAL_ROOT/bin_v018_linux/commandagent" \
  --reasoning-effort medium \
  --max-iterations 40 \
  --task-timeout 1200 \
  --docker-cpus 2 \
  --docker-memory 4g \
  --extra-arg=--offline \
  --instance-ids "django__django-10097,sphinx-doc__sphinx-10323,pydata__xarray-2905,pytest-dev__pytest-10051"
```

> **補足（`/testbed` マウント方針）**: 既定では各 SWE-bench イメージ内蔵の `/testbed`（該当 `base_commit` にチェックアウト済み・完全な `.git` 付き）を直接利用し、終了時に `git -C /testbed diff` をホスト側の `patches_<run_name>/<instance_id>.patch` へ抽出します。macOS ホストの `git worktree` は `.git` ファイルがホスト絶対パスを指すためそのままマウントするとコンテナ内で `git` が失敗します。独立クローン済みディレクトリをマウントしたい場合のみ `--worktrees-dir <dir> --mount-worktree` を指定してください。
>
> **補足（追加フラグ転送 `--extra-arg`）**: `commandagent` へ `--offline` 等の追加オプションを渡したい場合は、`prepare` に `--extra-arg=--offline` のように `=` 形式で指定します（複数回指定可）。先頭が `-` の値でも `argparse` 競合を起こさずに `swebench_task_runner.py` 経由でコンテナ内 `commandagent` へ転送されます。
>
> **補足（タスクプロンプト拡張 `--prompt-style`）**: 既定の `--prompt-style minimal`（従来の 6 行ベースライン）に加え、オプトインの `--prompt-style thorough` を指定すると、汎用的な 2 項目の確認指針（リポジトリ内の類似実装・別経路の横断検索、および公開 API / CLI エントリポイントの戻り値・標準出力・例外までのエンドツーエンド検証）が追加されます。プロンプトファイルは `datasets/prompts_<mode>_thorough/` へ分離出力されるため、従来の `minimal` ベースライン資産を上書きしません。

> **補足（ネットワーク不可の明示 `--network-notice`）**: オプトインの `--network-notice` を付けると、環境ヒントの直後（Host モードでは探索指示の直後）に「この環境はネットワークに接続できない。`curl`・`wget`・`pip download`・`git fetch`・`git clone` を試さず、リポジトリ内のファイルだけで作業する」という 1 行を加えます。作業の進め方の助言ではなく環境についての事実なので、それが真になる `--isolate-network` か `--extra-arg=--offline` のどちらかが必要です（どちらもなければエラー終了。Host モードでは `--extra-arg=--offline` が必要）。プロンプトは `datasets/prompts_<mode>[_<style>]_netnotice/` に分けて出力し、ベースラインのキャッシュを再利用も上書きもしません。`prepare` の出力 JSON に `network_notice` を記録します。既定は計測が済むまでオフです。効果は解決数ではなく `analyze` の `events.jsonl` 集計（`curl`/`wget` を試みた軌跡数と試行数、`--offline` 拒否で終わった Run 数。基準は 100 問あたり 13.75 / 18 / 0.75）で判断し、この行の有無が混ざる比較ではプロンプトが違うことを明記してください（Issue #23）。

#### Host モード（比較用ベースライン）

```bash
python3 scripts/swebench_eval.py prepare \
  --mode host \
  --dataset "$EVAL_ROOT/datasets/swebench_24.jsonl" \
  --eval-root "$EVAL_ROOT" \
  --run-name v018_host_smoke \
  --commandagent-bin "$EVAL_ROOT/bin_v018/commandagent" \
  --worktrees-dir "$EVAL_ROOT/worktrees_v018" \
  --reasoning-effort medium \
  --max-iterations 40 \
  --task-timeout 1200 \
  --instance-ids "django__django-10097,sphinx-doc__sphinx-10323,pydata__xarray-2905,pytest-dev__pytest-10051"
```

### Step 2: `commandinfer batch` で推論バッチ実行（GPU 課金対象）

実行前後に必ず **RunPod 残高** と **残存 Pod 0 台**（RunPod MCP `list-pods` / `get-balance`）を確認してください。

```bash
set -a && source .env && set +a

# Docker モード実行（--docker-concurrency でローカル Docker 同時実行数を制御、--isolate-network で共有内部ネットワーク+プロキシを有効化）
commandinfer batch \
  --config qwen3.8-27b-nvfp4-131k \
  --tasks "$EVAL_ROOT/datasets/tasks_v018_docker_smoke.jsonl" \
  --concurrency 16 \
  --docker-concurrency 4 \
  --isolate-network \
  --task-timeout 1200 \
  --max-budget-usd 1.2 \
  --max-consecutive-errors 0 \
  --no-volume \
  --timeout 900 \
  --output-dir "$EVAL_ROOT/batch_v018_docker_smoke" \
  --resume
```

> **`--resume` の 2 つの意味（`--resume-mode`）**: 既定の `--resume`（= `--resume-mode success`）が飛ばすのは、`results.jsonl` で `exit_code == 0` のタスクだけです。CommandAgent は反復上限に達したときやガードで止まったときに `exit 1` で終わるため、採点できるパッチを残して**終わった**タスクも再実行され、軌跡が上書きされて 1 つの Run に 2 回分の試行が混ざります（random 100 問では `exit 0` は 46〜60 問、解決は 72〜74 問）。途中で止めた Run を「続きから」再開するときは `--resume --resume-mode completed` を使ってください。`status=ok` に加えて、`status=failed` のうち終了コードが許可リスト（既定 `1`、`--resume-completed-exit-codes 1,3` で変更）にあるものを飛ばします。`aborted`・`timeout`・`spawn_error` と、それ以外の終了コードの `failed`（`docker run` 失敗 125〜127、OOM 137、ランナーの引数エラー 2、コンテナタイムアウト 124、130/143）は実際に走り切っていないので常に再実行します。同じタスクに複数の記録があれば最後の記録で判断します。開始時に `[batch] resume-mode=completed: skipping 72 (ok 37, failed rc=1 35); re-running 0 failed (other exit codes), 0 aborted, 0 timeout, 0 spawn_error; 28 not started` のように内訳を表示します。`--resume-mode` を `--resume` なしで、`--resume-completed-exit-codes` を `--resume-mode completed` なしで指定すると終了コード 2 で止まります。

> **モデル別の `reasoning_effort` 注意**:
> - `qwen3.8-27b-nvfp4-131k` → `--reasoning-effort medium`（有効値: `low` / `medium` / `xhigh`）
> - `qwen4-35b-a3b-fp8` → `--reasoning-effort high`（有効値: `none` / `low` / `high` / `xhigh`；`medium` は HTTP 400）

バッチ終了後に確認する項目：
1. RunPod 残存 Pod 0 台（`list-pods` が空）と実行前後残高の差分。
2. `$EVAL_ROOT/batch_<run_name>/summary.json` の `vllm_metrics`（APC / MTP / `num_preemptions` / TPS）および `docker_cleanup.unstopped_containers == 0`・`docker_cleanup.leftover_networks == []`。
3. `python3 scripts/swebench_eval.py cleanup --dry-run` で `found_containers: []` / `unstopped_containers: 0` / `leftover_networks: []`（終了コード `0`）。

### Step 3: 公式 SWE-bench Docker ハーネス採点（ローカル・GPU 課金 `$0`）

```bash
python3 scripts/swebench_eval.py score \
  --dataset "$EVAL_ROOT/datasets/swebench_24.jsonl" \
  --patches-dir "$EVAL_ROOT/patches_v018_docker_smoke" \
  --model-name "commandagent-v0.1.8-docker__qwen3.8-27b-nvfp4" \
  --run-id "commandinfer_qwen38_v018_docker_smoke" \
  --report-dir "$EVAL_ROOT/eval_results" \
  --swebench-python "$EVAL_ROOT/.venv/bin/python" \
  --max-workers 4 \
  --instance-ids "django__django-10097,sphinx-doc__sphinx-10323,pydata__xarray-2905,pytest-dev__pytest-10051"
```

採点完了時に `Instances with errors: 0`、`Unstopped containers: 0` を確認します。

### Step 4: Host vs Docker 比較レポート生成（`compare`）

```bash
python3 scripts/swebench_eval.py compare \
  --run "Q3.8 v0.1.8 Host=$EVAL_ROOT/batch_24_v018:$EVAL_ROOT/eval_results/commandagent-v0.1.8__qwen3.8-27b-nvfp4.commandinfer_qwen38_nvfp4_v018.json:$EVAL_ROOT/patches_v018" \
  --run "Q3.8 v0.1.8 Docker=$EVAL_ROOT/batch_v018_docker_smoke:$EVAL_ROOT/eval_results/commandagent-v0.1.8-docker__qwen3.8-27b-nvfp4.commandinfer_qwen38_v018_docker_smoke.json:$EVAL_ROOT/patches_v018_docker_smoke"
```

Resolved 率、非空パッチ数、パッチ精度（Resolved / 非空）、サンプル数（`N=1` / `Best-of-N`）、wall time、並列数（Docker 枠）、APC / MTP / `num_preemptions` / 実効出力 TPS、推定総コスト、**`$/Task`・`$/Resolved`**、`unstopped_containers` を統一フォーマットの Markdown 表（`--json` 指定時は JSON）で出力します。

---

## 5. Best-of-N 並列サンプリング（`--samples N`）と 4 段階ゼロリーク自動選択（`select`）

CommandInfer の低コスト並列推論を活かし、同一モデルまたは異種モデル（例: `Qwen3.8 + Qwen4`）から問題ごとに `N` 個の独立トラジェクトリを生成して、ゴールドテスト／ゴールドパッチを一切参照しない **4 段階ゼロリーク自動選択** を行うワークフローです。

### 5.1 並列 N サンプル生成（`prepare --samples N`）

- `--samples N`（`N > 1`）は `--mode docker`（かつ `--mount-worktree` なし）専用です（`--mode host` または `--mount-worktree` ではホスト作業ツリー競合を防ぐためエラー終了します）。`--samples 1` は従来と 100% 同一のレイアウトです。
- 同一 `instance_id` の `N` サンプル（`<iid>__s1` .. `<iid>__sN`）を `tasks.jsonl` 内で連続配置し、vLLM Automatic Prefix Caching（APC）のヒット率を最大化します。
- 各サンプルの出力先は完全に分離されます：
  - パッチ: `patches_<run_name>/samples/<instance_id>/s<k>.patch`
  - 実行ログ・イベント: `runs_<run_name>/<instance_id>__s<k>/events.jsonl`
- 任意の多様化オプションとして `--sample-prompt-styles minimal,thorough` や `--sample-reasoning-efforts medium,high` をサンプル間で巡回割当できます。

```bash
python3 scripts/swebench_eval.py prepare \
  --mode docker \
  --isolate-network \
  --samples 3 \
  --sample-prompt-styles minimal,thorough,minimal \
  --dataset "$EVAL_ROOT/datasets/swebench_24.jsonl" \
  --eval-root "$EVAL_ROOT" \
  --run-name q38_bon3 \
  --commandagent-bin "$EVAL_ROOT/bin_v0111_linux/commandagent" \
  --reasoning-effort medium \
  --extra-arg=--offline
```

### 5.2 4 段階ゼロリーク自動選択（`select`）

`scripts/swebench_eval.py select` はデータセットから **`instance_id` とイメージ解決メタデータのみ** を読み込み、ゴールド `patch` / `test_patch` / `FAIL_TO_PASS` / `PASS_TO_PASS` には一切アクセスしません。すべての検証コンテナは `--network none`・`--cpus 2`・`--memory 4g`・`managed_by=commandinfer`・`commandinfer.mode=swebench-select` で実行され、`shell=False`・タイムアウト・`finally: docker rm -f`・`SIGINT`/`SIGTERM` 一括掃除を保証します。

1. **Stage 1（有効性・プロダクション差分フィルタ）**: 差分を `(code_patch, test_patch, doc_patch)` へ分離し、空・ドキュメントのみ・`git apply --check` 失敗候補を除外。生存候補が 1 件以下ならコンテナ起動 0 台の高速経路で即採用します。
2. **Stage 2（既存リポジトリ回帰チェック）**: `events.jsonl` から厳格サニタイズした共有テストコマンド（またはリポジトリ対応フォールバック：`pytest`, `tests/runtests.py`, `bin/test`）を全生存候補へ同一実行し、バイナリ `rc == 0` ではなく **`(errors + failed)` の最小化**（同率時は `passed` 最大化、かつ 0 テスト実行は非パス扱い）で絞り込みます。
3. **Stage 3（自己バイアス排除クロステスト検証）**: 候補記述の `test_patch` $T_j$ を各生存候補 $C_i$ へ適用検証し、**検証（$i \neq j$ で他候補 1 件以上が厳密 PASS した場合のみ採択）** と **スコアリング（採択された $T_j$ について $i = j$ を含む全生存候補で集計）** を分離することで、バグ入り自己正当化テストを排除しつつ正当なテスト著者への不利益を防ぎます。
4. **Stage 4（インデント保持コード差分コンセンサス & 最小差分タイブレーカー）**: Python の先頭インデントを保持したままコメント・空行・末尾空白のみ正規化してクラスタ投票数と平均類似度を算出し、最終タイブレーカーとして変更プロダクションコード行数の最小候補を採用します。

既定では選択候補の **`code_patch` のみ** を `<out-patches-dir>/<instance_id>.patch` へ出力するため（`--keep-test-patch` でフルパッチ維持も可）、そのまま `scripts/swebench_eval.py score` へ渡しても SWE-bench 公式 `test_patch` と適用競合しません。

```bash
# パターン A: 単一 --samples N 実行から自動選択（ローカル Docker 検証・GPU 課金 $0）
python3 scripts/swebench_eval.py select \
  --dataset "$EVAL_ROOT/datasets/swebench_24.jsonl" \
  --samples-dir "$EVAL_ROOT/patches_q38_bon3/samples" \
  --runs-dir "$EVAL_ROOT/runs_q38_bon3" \
  --batch-dir "$EVAL_ROOT/batch_q38_bon3" \
  --out-patches-dir "$EVAL_ROOT/patches_q38_bon3_selected" \
  --max-workers 4

# パターン B: 複数ラン／異種モデルアンサンブルのオフラインリプレイ（GPU 課金 $0）
python3 scripts/swebench_eval.py select \
  --dataset "$EVAL_ROOT/datasets/swebench_24.jsonl" \
  --candidate-dir "q38_40=$EVAL_ROOT/patches_q38_40:$EVAL_ROOT/runs_q38_40:$EVAL_ROOT/batch_q38_40" \
  --candidate-dir "q4_40=$EVAL_ROOT/patches_q4_40:$EVAL_ROOT/runs_q4_40:$EVAL_ROOT/batch_q4_40" \
  --candidate-dir "q38_60=$EVAL_ROOT/patches_q38_60:$EVAL_ROOT/runs_q38_60:$EVAL_ROOT/batch_q38_60" \
  --out-patches-dir "$EVAL_ROOT/patches_ensemble_3" \
  --max-workers 4
```

### 5.3 Pass@1 vs Best-of-N の透明な比較報告（`compare`）

`compare` は実問題数（`total_instances`）と総サンプル数（`total_samples`）を分離して集計するため、`--samples 3` や複数バッチアンサンブルでも分母が `N×` に水増しされず、全サンプル合算コストに基づく `$/Task`・`$/Resolved` を `N=1` と並べて透明に比較できます。

```bash
python3 scripts/swebench_eval.py compare \
  --run "Q3.8 Pass@1=$EVAL_ROOT/batch_q38_40:$EVAL_ROOT/eval_results/q38_40.json:$EVAL_ROOT/patches_q38_40" \
  --run "Q3.8 Best-of-3=$EVAL_ROOT/batch_q38_bon3:$EVAL_ROOT/eval_results/q38_bon3.json:$EVAL_ROOT/patches_q38_bon3_selected" \
  --run "Q3.8+Q4 Ensemble=$EVAL_ROOT/batch_q38_40,$EVAL_ROOT/batch_q4_40,$EVAL_ROOT/batch_q38_60:$EVAL_ROOT/eval_results/ens3.json:$EVAL_ROOT/patches_ensemble_3"
```

### 5.4 反復 Run の分析（`analyze`）

単発 Run の合計は揺れが大きく（100 問 × 4 Run で 29 問が Run ごとに結果が変わる）、2〜3 問の差は見えません。`analyze` は同じタスク集合を複数回実行した Run をまとめて読み、次を Markdown（`--json` で JSON、`--json-out` でファイルにも保存）で出力します。

1. **タスク別の成功回数**: 各タスクが N Run 中 k 回解決された表と、k の分布（flaky = 0 < k < N）。
2. **対応比較**（`--compare A:B`、Run ラベルまたは `group` タグ）: 両側で**完了した**タスクだけを比較し、分母と除外数を表示します。どちらかが未完了なら冒頭に明示します。1 対 1 は McNemar 正確検定、グループ対グループは同じタスクの反復を 1 つの表に混ぜず、タスク単位の平均解決率の差に対する符号検定と並べ替え検定を出します（Run 数が同じなら指定順で組にした 1 対 1 の McNemar も併記）。
3. **停止要因の集計**: 空パッチの停止理由別内訳、完了・反復上限以外の停止（パッチが残ったか）、他 Run では解けたタスクの失敗の 3 分類（空パッチ / `PASS_TO_PASS` を壊した / `FAIL_TO_PASS` だけ失敗。公式の `report.json` から読む）、ネットワーク系コマンドを試みた軌跡の数。
4. **部分分母**（`--exclude-ids FILE`、複数可）: 指定タスクを除いた数値を全体の数値と並べて出します（統合はしません）。
5. **隔離監査**: `events.jsonl` にはツール出力がないため、終了ステータス `ok` を接続成功とは扱いません。`curl` / `wget` を形で `net_cmd_status_ok_swallowed`（`||`・`;`・`&`・パイプ途中など、ステータスが自分のものでない）と `net_cmd_status_ok_plain` に分け、隔離の証拠としてはプロキシ側の `403` 拒否数と上流エラー数（全バッチのプロキシログの合計）を出します。

Run の入力は `--run`（繰り返し可）または `--manifest`（JSON）で与えます。途中で止めて別バッチで再実行した Run は `batch=` を繰り返して 1 つの Run として合算します。各タスクは状態が `ok` / `failed` / `timeout` のときだけ「完了」とし、未着手・中断は未解決に数えません。

```bash
L=logs/run_evaluation
python3 scripts/swebench_eval.py analyze \
  --dataset "$EVAL_ROOT/datasets/tasks_100_seed42.jsonl" \
  --run "label=A1,group=A,batch=$EVAL_ROOT/batch_a1,runs=$EVAL_ROOT/runs_a1,eval=$EVAL_ROOT/eval_results/a1.json,reports=$L/a1" \
  --run "label=B1,group=B,batch=$EVAL_ROOT/batch_b1,batch=$EVAL_ROOT/batch_b1_part2,runs=$EVAL_ROOT/runs_b1,eval=$EVAL_ROOT/eval_results/b1_merged.json,reports=$L/b1_merged" \
  --run "label=A2,group=A,..." --run "label=B2,group=B,..." \
  --compare A1:B1 --compare A:B \
  --exclude-ids hard3.txt --exclude-ids hard6.txt
```

`--manifest` の形式: `{"runs": [{"label": "A1", "group": "A", "batch_dirs": ["..."], "runs_dir": "...", "eval_json": "...", "reports_dir": "..."}]}`（相対パスはマニフェストの場所が基準）。バッチの所要時間・コスト・vLLM カウンタ・プロキシの `403` 拒否数と上流エラー数は全バッチを合算します。`reports_dir` は `logs/run_evaluation/<run_id>`（またはその下の `<model>`）で、`<instance_id>/report.json` を読みます。ゴールドパッチは読みません。

`runs=` を与えた Run に `attempts.json`（5.5 節）があれば、「Empty-patch retries」表（再試行したタスク数・追加試行数・非空になった数・そのうち解決した数・再試行後も空の数・再試行しなかった空パッチの理由別件数）を出し、冒頭の注記でその Run が通常の Pass@1 ではないことを示します。

### 5.5 空パッチの 1 回再試行（`--retry-empty-patch N`）

0 バイトのパッチは採点で解決になり得ません。`prepare --retry-empty-patch N` を付けると、タスクランナーは試行のパッチが空のとき、同じプロンプト・同じ設定で**新しいコンテナ**（クリーンな `/testbed`）を起動して最大 N 回やり直します。ワーカー枠と Docker 枠はそのタスクが持ったままです。

- **再試行する条件**（すべて満たすとき）: パッチが 0 バイト／試行が自分で終了した（中断 `rc` 130・143 でも、コンテナタイムアウト `rc` 124 でもない）／`events.jsonl` に `provider_response` が 1 件以上ある（モデル呼び出しが 1 回も完了していない試行は基盤側の失敗とみなして再試行しない）／再試行回数が N 未満。判断に使うのはパッチサイズとエージェント自身の記録だけで、テストやゴールドパッチは読みません。
- **ファイル配置**: 再試行した試行のファイル（`events.jsonl`、プロキシログなど `runs_<run>/<id>/` 直下のもの）は `attempt-<n>/` に移し、最後の試行のファイルが直下に残ります。提出パッチは最後の試行のものです（再試行も空なら空のまま提出）。`runs_<run>/<id>/attempts.json` に試行数・各試行の `rc`・パッチバイト数・完了したモデル呼び出し数、空パッチで再試行しなかった場合はその理由（`interrupted` / `timeout` / `no_model_call` / `retry_limit`）を記録し、ランナーの stderr 要約行に `attempts=<n>` を出します。`--summary-json` は試行ごとに stdout（`batch` の `logs/<id>.stdout.log`）へ出るため、stdout ログを読む場合は複数の JSON があり得る点に注意してください。
- **タイムアウト**: `--container-timeout`（`--task-timeout` − 15 秒）は試行ごとの上限のままで、`tasks.jsonl` の `timeout_s` を `(1 + N) × --task-timeout` に広げます。
- **非対応**: `--mode host` と `--mount-worktree`（再試行が前の試行の残したホスト作業ツリーから始まってしまうため）、`--samples > 1`（Best-of-N と混ぜると Pass@1 とも Best-of-N とも言えなくなるため）。`prepare` はエラー終了し、ランナーを直接その形で呼ぶと終了コード 2 を返します。
- **コスト**: 再試行分もバッチの所要時間に含まれるので、`$/Task`・`$/Resolved` に自動的に入ります。
- **報告**: このフラグ付きの Run は通常の Pass@1 ではありません。「Pass@1 with one empty-patch retry」のように明記し、再試行したタスク数（`analyze` の表）を添えてください。`prepare` の出力 JSON にも `retry_empty_patch` を記録します。

既存 4 Run（100 問 × 4）の空パッチ 23 件に、同じタスクを他の 3 Run が解いた割合を当てはめると、期待値は 100 問あたり +2.25 解決、追加実行は +5.8% です（Issue #22）。

### 5.6 CommandKev Fast Signal Lane 連携（`KEV_ENABLED=true`）

Docker モードで `KEV_ENABLED=true`（およびホスト側 `KEV_UPSTREAM_URL=http://127.0.0.1:18081`）を設定すると、隔離プロキシの `/v1/kev/*` ルート経由でローカル `CommandKev` サイドカーが有効になります（`KEV_ENABLED` 未設定時はコンテナへ `KEV_*` 環境変数を一切渡しません）。

- **既定セッション ID（コンテナ／試行ごとに一意）**: 呼び出し元が `KEV_SESSION_ID` を明示していない場合、`swebench_task_runner.py` はコンテナ固有の 8 桁 hex サフィックスを付けた **`<instance_id>-<8-hex>`**（プロキシ許可パターン `[A-Za-z0-9._-]{1,128}` 準拠）を自動生成します。これにより、同一バッチ内で同じ `instance_id` を複数アーム／反復実行する場合や、`--retry-empty-patch` の再試行コンテナ間でも `CommandKev` のセッション状態（`source_edit_count` や停滞カウンタ等）が共有・汚染されません。
- **明示指定時の責務**: 呼び出し元が非空の `KEV_SESSION_ID` を明示した場合はその値がそのまま転送されます。その場合、`--retry-empty-patch` の再試行を含む一意性の管理は呼び出し元責務となります（なお、本既定の自動付与は Docker モード対象です）。
- **ログ・トレース**: 使用したセッション ID はタスクランナーの stderr 要約行（`kev_session=<id>`）および `--retry-empty-patch` 使用時の `runs_<run>/<id>/attempts.json`（`per_attempt[].kev_session_id`）に記録され、`/v1/kev/metrics` の `sessions` エントリと 1 対 1 で突合できます。
- **試行終了時のセッション解放**: 各 Docker 試行の終了後（タイムアウト・中断を含む）、ランナーはホスト側から `KEV_UPSTREAM_URL`（未設定時は `KEV_BASE_URL`）へ best-effort で `DELETE /v1/kev/sessions/<id>` を送り、ライブセッション状態（`active_sessions`）を解放します。大規模バッチでも `CommandKev` の `max_sessions`（既定 256）を圧迫せず、DELETE 失敗時もタスクの終了コードには影響しません（また `/v1/kev/metrics` の `sessions` 集計辞書は保持されます）。
- **バッチ終了後の確認（推奨）**: バッチ前後に取得した `/v1/kev/metrics` の `sessions` キー差分（クリーン起動した `kev serve` なら終了後の `len(metrics["sessions"])`）が、そのバッチの **Kev ON 試行総数（リトライ試行を含む）と一致すること** を確認してください。

---

## 6. キュー経由の計測（`queue import-swebench` / `queue export-swebench`）

`commandinfer batch` の代わりにジョブキューで推論し、結果を同じスクリプトで採点・分析する手順です。プロンプト・`config.toml`・既定値は `prepare --mode docker` と同じで、ネットワークは常に隔離されます。設計は [design-zero-trust-queue.md](design-zero-trust-queue.md) の 10 章を参照してください。

### 6.1 イメージの準備（GPU 課金 `$0`）

4 章 Step 0 の手順で、CommandAgent の musl バイナリと対象問題のイメージを用意します。プロキシ用イメージ（`pull --isolate-network` で取得）も必要です。取り込みと実行は何も pull しません。

### 6.2 問題の選び方

問題 ID を 1 行に 1 つ書いたファイルを作ります（`#` 以降はコメント）。結果を見てから問題を入れ替えないよう、**推論の前に**決めて保存します。例: 全 ID から固定の乱数種で 100 問を選ぶ。

```bash
python3 - "$EVAL_ROOT/datasets/swebench_verified.jsonl" > "$EVAL_ROOT/datasets/ids_100.txt" <<'PY'
import json, random, sys
ids = sorted(json.loads(line)["instance_id"] for line in open(sys.argv[1], encoding="utf-8"))
print("\n".join(sorted(random.Random(55).sample(ids, 100))))
PY
```

### 6.3 取り込み（GPU 課金 `$0`）

```bash
QUEUE_DB="$EVAL_ROOT/queue_q38_100/queue.db"
mkdir -p "$(dirname "$QUEUE_DB")"
commandinfer queue import-swebench --db "$QUEUE_DB" \
  --dataset "$EVAL_ROOT/datasets/swebench_verified.jsonl" \
  --instance-ids-file "$EVAL_ROOT/datasets/ids_100.txt" \
  --run-name q38_100 \
  --commandagent-bin "$EVAL_ROOT/bin_v0111_linux/commandagent" \
  --reasoning-effort medium \
  --network-notice \
  --data-policy cloud_allowed
```

- データセットから読むのは `instance_id`・`repo`・`base_commit`・`problem_statement`・`image` だけです。正解パッチ・正解テスト・採点用の一覧・ヒントは読み込み時に捨てます。
- 全問のローカルイメージを、ネットワークもマウントもないコンテナで調べ、`HEAD` が `base_commit` そのもの、または `base_commit` だけを親に持つコミットのときだけ登録します。1 問でも合わない、またはイメージがないときは、該当する ID をすべて表示し、**1 問も登録せずに**終了コード 2 で止まります。
- 差分の基準（`base_sha`）はイメージの `HEAD` なので、イメージ作成時の変更は差分に入りません。プロンプトの `Base commit:` はデータセットの `base_commit` です。エージェントが作った未追跡ファイルも、`batch` と同じく差分に入りません。
- `--data-policy` の既定は `local_only` です。RunPod に送るときは `cloud_allowed`、送り先を限定するときは `approved_endpoints` と `--approved-destination` を指定します。
- 既定は 1 問 1 回で、再試行しません（`--max-attempts`）。同じ計測名に同じ問題は 2 回登録できません。やり直すときは計測名を変えます。
- `--task-timeout`（既定 1800 秒）は `batch` と同じ数え方で、エージェントはその 15 秒前に止まります。
- `--extra-arg` は `prepare` の `--extra-arg` と同じく、CommandAgent へ追加の引数をそのまま渡します。`=` 形式で 1 要素ずつ書き、複数回指定できます（指定した順に渡ります）。例: `--offline --profile generic` を渡すときは `--extra-arg=--offline --extra-arg=--profile --extra-arg=generic`。過去の計測と比べるときは、そのときと同じ引数を指定します。
  - 全問に同じ引数が付きます。空文字、空白だけの値、改行か NUL を含む値は、イメージを調べる前に終了コード 2 で断り、1 問も登録しません。
  - Bash コマンド 1 回の制限時間（既定 180 秒）は、CommandAgent v0.1.29 以降なら `--extra-arg=--bash-timeout-secs --extra-arg=<秒>` で渡せます。全問に同じ値が入ります。
  - `--extra-arg=--offline` を指定しても `--network-notice` は付きません。プロンプトに 1 行を加えるときは、`--network-notice` も指定します。隔離の設定も変わりません（指定の有無によらず、常に隔離されます）。
- `--agent-env NAME=VALUE` は、CommandAgent の設定を環境変数として全問のコンテナに渡します（複数回指定できます）。渡せるのは次の 6 つだけです。既定は何も渡しません。

  | 名前 | 意味 |
  | :--- | :--- |
  | `COMMANDAGENT_EARLY_LOW_BUDGET_NOTICE` | `once` で、残りの呼び出しが 8 回になっても Git 管理下のファイルに変更がないとき、最も確からしい変更を行うよう 1 回だけ促す（v0.1.12 にはなく、v0.1.15 にはある。`COMMANDAGENT_BUDGET_CLOSING=once` と一緒に指定すると、この促しは出ない） |
  | `COMMANDAGENT_BUDGET_CLOSING` | `once` で、残り 3 回のときに締めくくるよう 1 回だけ促し、失敗した確認や書き込みが残ったままの最終回答を差し戻す |
  | `COMMANDAGENT_COMPLETION_OBLIGATION_REVIEW` | `once` で、最初の最終回答の前に、依頼の内容を満たしたかを 1 回見直す。`once_fresh` は、見直しを別の新しいセッションで行う |
  | `COMMANDAGENT_REQUIREMENT_PLAN` | `once` で、実装の前に短い要求の計画を書かせる（`COMMANDAGENT_COMPLETION_OBLIGATION_REVIEW=once` と一緒に指定すると、エージェントが開始時に失敗する） |
  | `COMMANDAGENT_STEP_WALL_CLOCK_CAP_MS` | ステップの時間の上限（ミリ秒） |
  | `COMMANDAGENT_COMPATIBLE_RETRY_REASONING_EFFORT` | ツール呼び出しの無い返答が出力上限で切れたとき、直後の 1 回だけ、推論の強さをこの値にする。`none`・`minimal`・`low`・`medium`・`high`・`xhigh`・`max` のどれか |

  - `COMMANDAGENT_COMPATIBLE_RETRY_REASONING_EFFORT` が効くのは、v0.1.29 以降の、OpenAI 互換の接続を使う実行役だけです。古い版はこの変数を無視し、エラーも出ません。通常の推論の強さ（`--reasoning-effort`）が `none` のときと、CommandAgent の実行予算（run budget）を使うときは効きません。
  - それ以外の名前、同じ名前の 2 回の指定、空の値、改行などの制御文字を含む値は、イメージを調べる前に終了コード 2 で断り、1 問も登録しません。`COMMANDAGENT_COMPATIBLE_REASONING_EFFORT` は `--reasoning-effort` で指定します。
  - 値の検査は `COMMANDAGENT_COMPATIBLE_RETRY_REASONING_EFFORT` だけ行い、`none`・`minimal`・`low`・`medium`・`high`・`xhigh`・`max` のいずれかと完全に一致しない値（大文字、前後の空白、空、それ以外）は、イメージを調べる前に終了コード 2 で断り、1 問も登録しません。ほかの設定の値が正しいかどうかは調べません。また、モデルがその値に対応するかどうかも調べません。使えない値の扱いは CommandAgent の版やモデルによるので、少ない問題数で確かめてください。
  - 値は `summary.json` にそのまま残ります。鍵などの秘密を書かないでください。

#### 過去の `batch` の計測と条件をそろえる

`batch` は、実行した端末にある `COMMANDAGENT_*`（イベントの出力先を除く）を**すべて**コンテナに渡します。キューは端末の環境変数を渡さず、**取り込みで指定したものだけ**を渡します。過去の SWE-bench の計測は `COMMANDAGENT_EARLY_LOW_BUDGET_NOTICE=once` を環境に入れて `batch` を実行していたので、比べるときは取り込みで同じ設定を指定します。

```bash
commandinfer queue import-swebench --db "$QUEUE_DB" \
  --dataset "$EVAL_ROOT/datasets/swebench_verified.jsonl" \
  --instance-ids-file "$EVAL_ROOT/datasets/ids_100.txt" \
  --run-name q38_100_notice \
  --commandagent-bin "$EVAL_ROOT/bin/commandagent" \
  --reasoning-effort medium \
  --network-notice \
  --agent-env COMMANDAGENT_EARLY_LOW_BUDGET_NOTICE=once \
  --data-policy cloud_allowed
```

CommandAgent の版と、`--extra-arg`・`--network-notice` などの引数も、過去の計測と同じにします。

### 6.4 送り先と並列度の設定

送り先は `~/.config/commandinfer/destinations.yaml` に登録します。RunPod の項目は次の 6 つのキーがすべて必須で、`owner` 以外の値はこのとおりに書きます（`runpod-cloud` は任意の送り先 ID、`owner` は管理者の名前）。

```yaml
version: 1
destinations:
  runpod-cloud:
    provider: runpod
    kind: inference
    locality: cloud
    owner: admin
    route: provider
    admin_verified_local: false
```

並列度は同じフォルダの `concurrency.yaml` に送り先とモデルごとに書きます。

```yaml
version: 1
docker_concurrency: 10        # ローカル Docker で同時に動かすコンテナの上限
providers:
  runpod:
    default: 4
    models: {qwen3.8-27b-nvfp4-131k: 8}
```

### 6.5 推論（GPU 課金対象）

```bash
commandinfer queue drain --db "$QUEUE_DB" \
  --provider runpod --config qwen3.8-27b-nvfp4-131k \
  --max-runtime 14400 --max-budget-usd 24 \
  --max-consecutive-errors 20
```

- `--max-runtime`（既定 3600 秒）は Pod の作成要求から消えるまでの上限で、終了処理の猶予も含みます。`--max-budget-usd` は候補 GPU の最高単価で時間に換算され、短い方が効きます。安い GPU で起動しても期限は延びません。
- 上の例の 24 ドルは、候補で最も高い B200 の組み込み単価（$5.98/時）で 4 時間分に合わせた値です。単価は変わるので、実行前に確かめてください（`rates.yaml` で上書きできます）。
- 高い代替 GPU を使わないときは、モデル設定の YAML を別名で `~/.config/commandinfer/configs/` にコピーして `fallback_gpus: []` にし、`--config` にその名前（別の場所ならパス）を指定します。`--gpu` だけでは代替 GPU は候補から外れません。`concurrency.yaml` の `models` には、コピーのファイル名（拡張子なし）か、設定の `served_model_name` を書きます。
- 時間の目安は「問題数 ÷ 並列度 × 1 問の時間 ＋ 起動時間」です。**上の数値は例です。** 少ない問題数（`--limit`、別の計測名）で 1 問の時間を測ってから決めてください。
- `--max-consecutive-errors`（既定 5）は続けて失敗した回数で止めます。キューでは空パッチとタイムアウトも失敗に数えるため、難しい問題が続くと計測の途中で止まることがあります。
- コンテキスト予算（`--context-budget`、既定 65536）が送り先のコンテキスト長より大きいジョブがあると、Pod を起動せずに終了コード 2 で止まります。たとえば `qwen3.8-27b` の設定は 40960 なので、既定の予算では動きません。取り込み時の予算を下げるか、長いコンテキストの設定を使います。`verify_cmd` を持つイメージのジョブも同じく拒否します。実行中に追加された場合は、そのジョブだけを取り出さずに警告します。
- 上限で止まったときは、残りの問題だけが次の `queue drain` で動きます。途中で切れた問題は自動ではやり直さず、書き出しでは `aborted` になります。やり直すときは `commandinfer queue retry <job_id>` を使います。
- 終了後は `commandinfer queue status --db "$QUEUE_DB"` と RunPod のコンソールで、Pod が残っていないことを確認します。

### 6.6 書き出しと採点（GPU 課金 `$0`）

```bash
OUT="$EVAL_ROOT/export_q38_100"   # 新しい、または空のフォルダ
commandinfer queue export-swebench --db "$QUEUE_DB" --run-name q38_100 --out "$OUT"

python3 scripts/swebench_eval.py score \
  --dataset "$EVAL_ROOT/datasets/swebench_verified.jsonl" \
  --instance-ids "$(sed -E 's/#.*//; s/^[[:space:]]+//; s/[[:space:]]+$//; /^$/d' "$EVAL_ROOT/datasets/ids_100.txt" | paste -sd, -)" \
  --patches-dir "$OUT/patches" \
  --model-name "commandagent-queue__qwen3.8-27b-nvfp4" \
  --run-id q38_100 \
  --report-dir "$EVAL_ROOT/eval_results" \
  --swebench-python "$EVAL_ROOT/.venv/bin/python"

python3 scripts/swebench_eval.py compare \
  --run "Queue=$OUT/batch:$EVAL_ROOT/eval_results/commandagent-queue__qwen3.8-27b-nvfp4.q38_100.json:$OUT/patches"
```

`analyze` には `batch=$OUT/batch,runs=$OUT/runs` を渡します。

| 出力 | 内容 |
| :--- | :--- |
| `patches/<instance_id>.patch` | 安全検査を通った空でない差分。タイムアウトや失敗の問題も含む |
| `batch/results.jsonl` | 1 問 1 行。`status` は `batch` と同じ語（`ok`・`failed`・`timeout`・`aborted`）、`patch` は差分の扱い（`exported`・`empty`・`refused`・`interrupted`・`none`） |
| `batch/summary.json` | 件数・時間・コスト。最後に書くので、これがないフォルダは書き出しの途中 |
| `runs/<instance_id>/events.jsonl` | CommandAgent のイベント |

- 1 問に試行が複数あるときは、終わった試行のうち最後のものを使います。中断した試行しかなければ `aborted` で、失敗には数えず、差分も出しません。始まっていない問題は `summary.json` の `unstarted` の件数だけです。採点では、どちらも空パッチとして扱われます。
- 同じ計測名に同じ問題のジョブが 2 つある、実行中の試行がある、差分が記録と一致しない、のどれかなら、何も書かずに終了コード 2 で止まります。
- コストと時間は、計測に使った drain ごとの値を 1 回ずつ足したものです。他のジョブも動いた drain は `shared_drain_ids` に出て、その分も含みます。分からない値は `null` です。`endpoint` は課金を測らないため、コストは `null` です。
- vLLM のメトリクス（APC、TPS など）は `null` です。
- `--agent-env` を使った計測では、`summary.json` の `agent_env` に設定の名前と値が残ります。`null` は、同じ計測名の中で問題によって設定が違うことを示し、書き出しのときに警告も出ます。使わなかった計測には、このキーはありません。

---

## 7. トラブルシューティング

- **残存コンテナの検査・強制削除**:
  ```bash
  # 確認のみ
  python3 scripts/swebench_eval.py cleanup --dry-run
  # 強制削除して Unstopped containers: 0 を確認
  python3 scripts/swebench_eval.py cleanup
  ```
- **コンテナ内で `commandagent` が `GLIBC_2.xx not found` 等で起動失敗する**:
  - `x86_64-unknown-linux-gnu` ではなく **`x86_64-unknown-linux-musl`** バイナリを指定してください。
- **macOS で Docker Desktop のメモリ不足（OOM Killed / exit 137）が発生する**:
  - `--docker-concurrency` を下げる（例: `12` → `6` または `4`）か、`prepare` 時に `--docker-memory 4g --docker-cpus 2` を指定してください。
- **タスクがタイムアウトした場合**:
  - `swebench_task_runner.py` が `git -C /testbed diff` を自動救出してから `docker rm -f` するため、編集済みパッチは `patches_<run_name>/<instance_id>.patch` に残り、コンテナはリークしません。
