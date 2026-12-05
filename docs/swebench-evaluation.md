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

## 2. コンテナライフサイクルと 3 重クリーンアップ設計

Docker モードでは、タスクの非ゼロ終了・タイムアウト・`SIGINT` / `SIGTERM`・予算停止・サーキットブレーカー発動のいずれの経路でも **`Unstopped containers: 0`** を保証するため、3 層の安全機構を組み込んでいます。

1. **ランナー内部タイムアウト & シグナルハンドリング (`scripts/swebench_task_runner.py`)**:
   - 各コンテナには一意な名前（`ci-sweb-<instance>-<rand>`）およびラベル（`managed_by=commandinfer`, `commandinfer.mode=swebench`, `commandinfer.instance_id=...`, `commandinfer.batch_id=<COMMANDINFER_BATCH_ID>`）を付与します。
   - `prepare` 時に `--container-timeout` を `task_timeout - 15s` に設定するため、外側の `batch.py` タイムアウトより前にランナー自身が `git -C /testbed diff` を救出し、`finally` で `docker rm -f <container_name>` を実行します。
2. **バッチプール終了時のラベル一掃スイーパー (`batch.py`)**:
   - `commandinfer batch` はバッチごとに予約環境変数 `COMMANDINFER_BATCH_ID` を自動注入し、プール終了時（`finally`）に `docker ps -aq --filter label=commandinfer.batch_id=<id>` を検査して残存コンテナがあれば `docker rm -f` で強制削除します。
   - 掃除結果（`swept_container_ids`, `unstopped_containers`）は `{output_dir}/summary.json` の `docker_cleanup` フィールドおよび stderr サマリーへ自動記録されます。
3. **手動検査・緊急掃除ユーティリティ (`scripts/swebench_eval.py cleanup`)**:
   - 万一のホスト強制再起動後なども `python3 scripts/swebench_eval.py cleanup` で `managed_by=commandinfer` コンテナを一括検査・削除できます。

### 環境変数注入とシークレット保護
- コンテナへは `COMMANDINFER_BASE_URL`, `COMMANDINFER_API_KEY`, `COMMANDINFER_MODEL`, `COMMANDINFER_CONTEXT_BUDGET` に加え、OpenAI 互換クライアント向けの **`OPENAI_BASE_URL` / `OPENAI_API_KEY`** および任意の **`COMMANDAGENT_*`**（例: `COMMANDAGENT_COMPATIBLE_REASONING_EFFORT`）を自動注入します。
- `COMMANDINFER_API_KEY` / `OPENAI_API_KEY` は `docker run -e KEY`（値なし・環境継承形式）で渡すため、`ps aux` やコマンドログへ実値が露出しません。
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

# 3. 対象タスクの公式 SWE-bench linux/amd64 イメージを事前 pull
python3 scripts/swebench_eval.py pull \
  --dataset "$EVAL_ROOT/datasets/swebench_24.jsonl" \
  --platform linux/amd64 \
  --workers 4
```

### Step 1: タスクマニフェスト生成（`prepare`）

#### Docker モード（`conda testbed` 環境あり）

```bash
# 3–4 問スモーク用（--instance-ids 省略時はデータセット全件）
python3 scripts/swebench_eval.py prepare \
  --mode docker \
  --dataset "$EVAL_ROOT/datasets/swebench_24.jsonl" \
  --eval-root "$EVAL_ROOT" \
  --run-name v018_docker_smoke \
  --commandagent-bin "$EVAL_ROOT/bin_v018_linux/commandagent" \
  --reasoning-effort medium \
  --max-iterations 40 \
  --task-timeout 1200 \
  --docker-cpus 2 \
  --docker-memory 4g \
  --instance-ids "django__django-10097,sphinx-doc__sphinx-10323,pydata__xarray-2905,pytest-dev__pytest-10051"
```

> **補足（`/testbed` マウント方針）**: 既定では各 SWE-bench イメージ内蔵の `/testbed`（該当 `base_commit` にチェックアウト済み・完全な `.git` 付き）を直接利用し、終了時に `git -C /testbed diff` をホスト側の `patches_<run_name>/<instance_id>.patch` へ抽出します。macOS ホストの `git worktree` は `.git` ファイルがホスト絶対パスを指すためそのままマウントするとコンテナ内で `git` が失敗します。独立クローン済みディレクトリをマウントしたい場合のみ `--worktrees-dir <dir> --mount-worktree` を指定してください。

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

# Docker モード実行（--docker-concurrency でローカル Docker 同時実行数を制御）
python3 cli.py batch \
  --config qwen3.8-27b-nvfp4-131k \
  --tasks "$EVAL_ROOT/datasets/tasks_v018_docker_smoke.jsonl" \
  --concurrency 16 \
  --docker-concurrency 4 \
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
2. `$EVAL_ROOT/batch_<run_name>/summary.json` の `vllm_metrics`（APC / MTP / `num_preemptions` / TPS）および `docker_cleanup.unstopped_containers == 0`。
3. `python3 scripts/swebench_eval.py cleanup --dry-run` で `found_containers: []` / `unstopped_containers: 0`。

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
