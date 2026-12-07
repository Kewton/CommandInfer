# SWE-bench 評価ガイド（Host モード vs Docker コンテナ実行モード）

CommandInfer の `commandinfer batch` と専用評価パイプライン（`scripts/swebench_eval.py` / `scripts/swebench_task_runner.py`）を使い、**Host 実行モード** と **Docker コンテナ実行モード（公式 `SWE-bench_Verified` `conda testbed` 環境）** の両方で `CommandAgent` を再現可能にベンチマークする手順書です。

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
- **単一エンドポイント HTTP/1.1 + SSE リバースプロキシサイドカー (`scripts/vllm_proxy.py`)**:
  - ネイティブアーキテクチャの軽量イメージ（既定: `python:3.12-slim`、`--proxy-image` で変更可）上に標準ライブラリのみで実装されたプロキシを起動し、`--cap-drop=ALL --read-only --memory 256m` と `:ro` マウントでハードニングします。
  - サイドカーのみが `bridge`（外部 RunPod vLLM 向け）と `--internal` ネットワークの双方に接続し、タスクコンテナには `http://ci-vllm-proxy:8080/v1` のみを公開します。
  - **厳格な許可リスト & SSRF 防御**: 許可ルートは `GET /v1/models`・`POST /v1/chat/completions`・`POST /v1/responses` のみ。`CONNECT`、異種 `Host` ヘッダ、絶対 URL プロキシ要求、`/metrics` や `/v1/../metrics` などの許可外パスはすべて HTTP `403` で拒否し、上流からの `3xx` リダイレクトも決して追従しません。
  - **HTTP/1.1 SSE ストリーミング**: `protocol_version = "HTTP/1.1"`・`TCP_NODELAY`・即時 `flush()` により、`CommandAgent` のツール呼び出し付き `text/event-stream` ストリーミングを低遅延で中継します。
  - **バッチ共有と単独実行**: `commandinfer batch --isolate-network` ではバッチ全体で 1 つの `--internal` ネットワークとサイドカーを共有し（ログは `<output_dir>/logs/vllm_proxy.stderr.log`）、ホスト側の `/v1/models` ヘルスチェックや `/metrics` 収集は実 RunPod エンドポイントへ直接アクセスします。`swebench_task_runner.py --isolate-network` の単独起動時はタスク専用ネットワーク＋サイドカーを自動生成・自動破棄します。

### 2.2 3 重クリーンアップ設計（コンテナ → ネットワーク順序保証）

Docker モードでは、タスクの非ゼロ終了・タイムアウト・`SIGINT` / `SIGTERM`・予算停止・サーキットブレーカー発動のいずれの経路でも **`Unstopped containers: 0`** および **`leftover_networks: []`** を保証するため、**必ず全コンテナを強制削除してから管理ネットワークを削除する** 3 層の安全機構を組み込んでいます。

1. **ランナー内部タイムアウト & シグナルハンドリング (`scripts/swebench_task_runner.py`)**:
   - 各コンテナには一意な名前（`ci-sweb-<instance>-<rand>`）およびラベル（`managed_by=commandinfer`, `commandinfer.mode=swebench`, `commandinfer.instance_id=...`, `commandinfer.batch_id=<COMMANDINFER_BATCH_ID>`）を付与します。
   - `prepare` 時に `--container-timeout` を `task_timeout - 15s` に設定するため、外側の `batch.py` タイムアウトより前にランナー自身が `git -C /testbed diff` を救出し、`finally` で `docker rm -f <container_name>` を実行します（単独 `--isolate-network` 時は続けてプロキシサイドカー削除 → `--internal` ネットワーク削除を実行）。
2. **バッチプール終了時のラベル一掃スイーパー (`batch.py`)**:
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

# 3. 対象タスクの公式 SWE-bench linux/amd64 イメージ（および --isolate-network 用のネイティブプロキシイメージ）を事前 pull
python3 scripts/swebench_eval.py pull \
  --dataset "$EVAL_ROOT/datasets/swebench_24.jsonl" \
  --platform linux/amd64 \
  --isolate-network \
  --workers 4
```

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
python3 cli.py batch \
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

Resolved 率、非空パッチ数、パッチ精度（Resolved / 非空）、wall time、並列数（Docker 枠）、APC / MTP / `num_preemptions` / 実効出力 TPS、推定コスト、`unstopped_containers` を統一フォーマットの Markdown 表（`--json` 指定時は JSON）で出力します。

---

## 5. トラブルシューティング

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
