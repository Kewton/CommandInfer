# CommandAgent 連携ガイド

CommandInfer を自律型 AI エージェント基盤 **CommandAgent** の OpenAI 互換推論バックエンドとして安全・確実に利用するための設定と運用ガイドです。実機での E2E 結合・性能検証結果の詳細は以下を参照してください。

- **CommandAgent v0.1.4 × NVFP4 + MTP ON E2E 評価（v2）**: [eval/evaluation_report_v2.md](../eval/evaluation_report_v2.md)（計画: [eval/evaluation_plan_v2.md](../eval/evaluation_plan_v2.md)）
- **Musubi Pack（131k 長コンテキスト 9 段パイプライン）E2E 評価**: [eval/evaluation_report_musubi.md](../eval/evaluation_report_musubi.md)（計画: [eval/evaluation_plan_musubi.md](../eval/evaluation_plan_musubi.md)）
- **初回 E2E 評価（v1: CommandAgent v0.1.3 / MTP OFF）**: [eval/evaluation_report.md](../eval/evaluation_report.md)

---

## 1. クイックスタート（`commandinfer exec` ワンライナー・推奨）

### Step 1: preset テンプレートを配置する

リポジトリ同梱のテンプレート [examples/commandagent/config.toml](../examples/commandagent/config.toml) を、CommandAgent を実行するプロジェクトの `.commandagent/config.toml` へコピーします。CommandAgent v0.1.4 以降で実証済みの `stream = "on"` および `classifier_disable_thinking = true` が既定反映されています。

```bash
mkdir -p .commandagent
cp /path/to/CommandInfer/examples/commandagent/config.toml .commandagent/config.toml
```

### Step 2: RunPod 環境変数を設定する

```bash
export RUNPOD_API_KEY="your-runpod-api-key"
export RUNPOD_VOLUME_ID="<your-volume-id>"   # 事前ダウンロード済み Network Volume ID
```

### Step 3: 疎通確認（`--doctor`）

`commandinfer exec` は GPU Pod 起動 → `/v1/models` 待機 → `COMMANDINFER_*` 環境変数の自動注入 → 子コマンド実行 → **終了／中断時の確実な Terminate** → 推定コスト（USD）の `stderr` 出力を 1 コマンドで行います。

```bash
# 標準主力構成（Blackwell 96GB + NVFP4 + MTP ON / 40k コンテキスト）
commandinfer exec --config qwen3.8-27b-nvfp4 -- \
  commandagent --preset commandinfer-nvfp4 --doctor

# 長コンテキスト構成（Musubi Pack 等 / 131k コンテキスト）
commandinfer exec --config qwen3.8-27b-nvfp4-131k -- \
  commandagent --preset commandinfer-nvfp4-131k --doctor

# FP8 モデルを使う場合（`[preset.commandinfer]` は COMMANDINFER_MODEL を自動参照）
commandinfer exec --config qwen3.8-27b -- \
  commandagent --preset commandinfer --doctor
```

### Step 4: REPL / 非対話バッチ・自律プラン実行・長コンテキスト実行

```bash
# 対話 REPL（TTY をそのまま継承）
commandinfer exec --config qwen3.8-27b-nvfp4 -- \
  commandagent --preset commandinfer-nvfp4

# 非対話の自己修復ループ（隔離ワークスペース前提で --yes を明示）
COMMANDAGENT_COMPATIBLE_REASONING_REPLAY=1 \
commandinfer exec --config qwen3.8-27b-nvfp4 -- \
  commandagent --preset commandinfer-nvfp4 --prompt "テストを実行して失敗箇所を修正してください" --yes

# 自律プラン実行（CommandAgent v0.1.4 + stream="on" + classifier_disable_thinking=true なら --profile 省略可）
COMMANDAGENT_COMPATIBLE_REASONING_REPLAY=1 \
commandinfer exec --config qwen3.8-27b-nvfp4 -- \
  commandagent --preset commandinfer-nvfp4 --plan-run --yes \
  "リポジトリのテストを追加してパスさせてください"

# 長コンテキスト（65k budget + 32k 出力）の Musubi Pack 等を実行（専用設定または CLI 上書き）
COMMANDAGENT_COMPATIBLE_REASONING_REPLAY=1 \
commandinfer exec --config qwen3.8-27b-nvfp4-131k --context-reserve 65536 -- \
  commandagent --preset commandinfer-nvfp4-131k --num-predict 32768 --yes --prompt "..."

# 既存 YAML をそのまま CLI オプションで一時上書きすることも可能
commandinfer exec --config qwen3.8-27b-nvfp4 --max-model-len 131072 --max-num-seqs 32 --context-reserve 65536 -- \
  commandagent --preset commandinfer --doctor
```

> **注意（v0.1.3 以前を利用する場合）**: `stream = "on"` / `classifier_disable_thinking = true` 未対応の古い CommandAgent では、RunPod 外部 Proxy の 100 秒非ストリーミング HTTP 524 タイムアウトや Classifier 64 トークン上限に抵触します。詳細は「[5. 実運用上の必須注意点](#5-実運用上の必須注意点)」を参照してください。

---

## 2. 大規模並列バッチ実行（`commandinfer batch` ワーカープール）

Musubi Pack や大量 Issue の一括実行など、16 並列前後で継続的にタスクを流し続けたい場合は、`commandinfer batch` を使用します。終盤のテール待ちによる GPU 遊休ロスを抑えつつ、予算ガード・サーキットブレーカー・レジューム・vLLM `/metrics` 自動集計をまとめて管理できます。

### タスク定義ファイル（`tasks.jsonl`）

1 行 1 JSON オブジェクトで定義します（コマンドインジェクション防止のため `cmd` は `shell=False` の argv 配列）。

```jsonl
{"id": "P1-r1", "cmd": ["commandagent", "--preset", "commandinfer-nvfp4-131k", "--prompt", "...", "--yes"], "cwd": "./runs/P1-r1", "env": {"COMMANDAGENT_COMPATIBLE_REASONING_REPLAY": "1"}}
{"id": "P7-r1", "cmd": ["commandagent", "--preset", "commandinfer-nvfp4-131k", "--prompt", "...", "--yes"], "cwd": "./runs/P7-r1", "timeout_s": 1800}
```

- `id`（必須・一意・`[A-Za-z0-9._-]+`）、`cmd`（必須・`list[str]`）、`cwd` / `env` / `timeout_s` / `mode`（`"host"` または `"docker"`、任意）。
- タスク個別 `env` は予約キー `COMMANDINFER_*`（`COMMANDINFER_BATCH_ID` 含む）を上書きできず、`RUNPOD_API_KEY` / `HF_TOKEN` は最終段で必ず除去されます。
- Docker コンテナ内タスク（SWE-bench 公式 `conda testbed` 環境等）を実行する場合は `--docker-concurrency <N>` でローカル Docker の同時実行数を `--concurrency` と独立に制御でき、バッチ終了時に `commandinfer.batch_id` ラベルの残存コンテナを自動掃除します（詳細は [docs/swebench-evaluation.md](swebench-evaluation.md) を参照）。

### 実行例

```bash
# Secure Cloud（$2.69/hr）＋ 16 並列ワーカープール＋予算上限 $3.0＋レジューム
commandinfer batch \
  --config qwen3.8-27b-nvfp4-131k \
  --tasks tasks.jsonl \
  --concurrency 16 \
  --task-timeout 2400 \
  --max-budget-usd 3.0 \
  --max-consecutive-errors 5 \
  --cloud-type SECURE \
  --context-reserve 65536 \
  --output-dir ./batch_out \
  --resume

# Community Cloud（$1.69/hr）で単価を抑える場合（Network Volume 非対応のため --no-volume を明示）
commandinfer batch \
  --config qwen3.8-27b-nvfp4-131k \
  --tasks tasks.jsonl \
  --concurrency 16 \
  --cloud community --no-volume \
  --max-budget-usd 2.0 \
  --context-reserve 65536 \
  --output-dir ./batch_out_comm \
  --resume
```

- **レジュームとゼロ課金ガード**: `--resume` 指定時は `{output_dir}/results.jsonl` で `exit_code == 0` の `id` をスキップし、残タスクが 0 件なら Pod を Provision せず即 `exit 0` します。
- **成果物**: `{output_dir}/results.jsonl`, `summary.json`（APC / MTP / `num_preemptions` / 実効 TPS / 単価）, `metrics_start.txt`, `metrics_end.txt`, `logs/<id>.stdout.log`, `logs/<id>.stderr.log`。
- **終了コード**: `0`（全件成功／残 0 件）、`1`（失敗・予算到達・サーキットブレーカー停止）、`2`（設定・スキーマ・`COMMUNITY`＋Volume 併用エラー）、`130`（SIGINT 中断）。

---

## 3. 手動ライフサイクル運用（`up` / `exec --reuse` / `down`）

複数回の CommandAgent 実行で同じ Pod を使い回したい場合は、`up` で起動した Pod を `--reuse`（または `--instance-id`）で再利用し、作業終了後に必ず `down` で Terminate します。

```bash
# 1. Pod を起動（.commandinfer/instances.json に接続情報を保存）
commandinfer up --config qwen3.8-27b-nvfp4-131k --volume-id <your-volume-id>
# ※ --max-model-len / --max-num-seqs での実行時上書きも up 時に保存され、exec --reuse へ引き継がれます

# 2. 起動済み Pod を再利用して実行（終了時に Terminate されない）
commandinfer exec --reuse -- commandagent --preset commandinfer-nvfp4-131k --doctor
commandinfer exec --reuse --context-reserve 65536 -- \
  commandagent --preset commandinfer --prompt "..." --yes

# 3. 稼働状況・推定累積コストの確認
commandinfer status

# 4. 作業完了後は必ず Terminate（Stop ではなく完全削除）
commandinfer down
```

複数台の Pod を起動している場合は `--instance-id <pod_id>` で対象を明示してください。

---

## 4. 環境変数契約（`commandinfer exec` / `batch`）

`commandinfer exec` は `src/commandinfer/configs/<model>.yaml`（および `--max-model-len` / `--max-num-seqs` 上書き値）とプロビジョニング結果から以下の 4 変数を子プロセスへ自動注入します。

| 環境変数 | 値 | 例 |
| :--- | :--- | :--- |
| `COMMANDINFER_BASE_URL` | OpenAI 互換 `/v1` ベース URL | `https://<pod_id>-8000.proxy.runpod.net/v1` |
| `COMMANDINFER_API_KEY` | Pod 起動ごとに自動生成された Bearer キー | `ci-<random>` |
| `COMMANDINFER_MODEL` | `model.served_model_name`（未設定時は `model.id`） | `qwen3.8-27b-nvfp4` |
| `COMMANDINFER_CONTEXT_BUDGET` | 有効な `max_model_len - --context-reserve`（既定余白 `4096`） | `36864`（`40960 - 4096`）、131k 構成で `--context-reserve 65536` 時は `65536` |

---

## 5. 実運用上の必須注意点

E2E 結合評価（[eval/evaluation_report.md](../eval/evaluation_report.md) / [eval/evaluation_report_v2.md](../eval/evaluation_report_v2.md) / [eval/evaluation_report_musubi.md](../eval/evaluation_report_musubi.md)）で確認された制約と対策を含め、実運用時に必ず押さえるべき項目です。

### 1. `--model` には `served_model_name` を指定する
- vLLM は `src/commandinfer/configs/*.yaml` の `model.served_model_name` でモデルを公開します。
- Hugging Face のリポジトリ ID ではなく、以下の `served_model_name` を指定してください（`[preset.commandinfer]` を使えば `COMMANDINFER_MODEL` が自動で注入されます）。

| 設定ファイル | Hugging Face モデル ID | `served_model_name` | 対応 preset 例 |
| :--- | :--- | :--- | :--- |
| `src/commandinfer/configs/qwen4-35b-a3b-fp8.yaml` | `Qwen/Qwen4-35B-A3B-FP8` | **`qwen4-35b-a3b-fp8`** | `commandinfer`（`COMMANDINFER_MODEL` 自動参照） |
| `src/commandinfer/configs/qwen3.8-27b-nvfp4.yaml` | `nvidia/Qwen3.8-27B-NVFP4` | **`qwen3.8-27b-nvfp4`** | `commandinfer-nvfp4` |
| `src/commandinfer/configs/qwen3.8-27b-nvfp4-131k.yaml` | `nvidia/Qwen3.8-27B-NVFP4` | **`qwen3.8-27b-nvfp4`** | `commandinfer-nvfp4-131k` |
| `src/commandinfer/configs/qwen3.8-27b.yaml` | `Qwen/Qwen3.8-27B-FP8` | **`qwen3.8-27b`** | `commandinfer-qwen38` / `commandinfer-qwen38-batch` |
| `src/commandinfer/configs/llm-jp-4.1-33b.yaml` | `InfiniCloud/llm-jp-4.1-33b-thinking-FP8-Dynamic` | **`llm-jp-4.1-33b-thinking`** | `commandinfer-llmjp` |

### 2. `context_budget` を vLLM の `max_model_len` 以下に収める
- CommandAgent の `context_budget`＋出力トークン（`--num-predict`）が vLLM の `max_model_len` を超過すると **HTTP 400** が発生します。
- 用途に応じて設定ファイル（または `--max-model-len` / `--max-num-seqs` 上書き）と `context_budget` を一致させてください。
  - `qwen3.8-27b-nvfp4-131k`（`max_model_len = 131072`, `max_num_seqs = 32`）: **`65536`**（`+ --num-predict 32768 = 98,304 <= 131,072`、`[preset.commandinfer-nvfp4-131k]` で設定済み、Musubi Pack 9 段パイプラインで OOM ゼロ実証済み）
  - `qwen3.8-27b-nvfp4`（`max_model_len = 40960`, `max_num_seqs = 128`）: **`32768`**（`--context-reserve 8192` 相当、`[preset.commandinfer-nvfp4]` で設定済み）または **`36864`**
  - `qwen3.8-27b`（`max_model_len = 40960`, `max_num_seqs = 128`）: **`36864`**（`40960 - 4096`）
  - `llm-jp-4.1-33b`（`max_model_len = 32768`, `max_num_seqs = 24`）: **`28672`**（`32768 - 4096`）

### 3. `chat_timeout_secs` の設定と RunPod/Cloudflare 外部 Proxy の HTTP 524（100 秒タイムアウト）
- `openai-compatible` プロバイダの既定クライアントタイムアウト（`180s`）は長文生成や高並列時に不足するため、通常運用では **`chat_timeout_secs = 300`**、NVFP4・長コンテキスト・高並列バッチでは **`chat_timeout_secs = 600`**（`[preset.commandinfer-nvfp4]` / `[preset.commandinfer-nvfp4-131k]` / `[preset.commandinfer-qwen38-batch]`）を推奨します。
- **CommandAgent v0.1.4 以降（推奨・解消実証済み）**: preset に **`stream = "on"`**（`examples/commandagent/config.toml` に既定反映済み）を設定して SSE ストリーミングを有効化することで、トークン到着ごとに通信が維持され Cloudflare の 100 秒アイドルタイムアウトを根本回避できます（[eval/evaluation_report_v2.md](../eval/evaluation_report_v2.md) で単一ターン `125.6s / 138.2s` 突破、[eval/evaluation_report_musubi.md](../eval/evaluation_report_musubi.md) で最大 `240.5s` ターン含む全 210 リクエスト HTTP 524 ゼロを実証済み）。
- **CommandAgent v0.1.3 以前 / 非ストリーミング（`stream = "off"`）利用時の注意**: `chat_timeout_secs = 300` / `600` を設定していても、非ストリーミング HTTP で単一リクエストが **100 秒を超過すると RunPod 外部 Proxy（Cloudflare）により `HTTP 524` で強制切断** されます（v1 評価 Phase 3B で確認済み）。非ストリーミング環境では以下のいずれかで回避してください。
  1. **Planner の思考量制御／非思考モデル利用**: Planner ターンだけ非思考モデルを使用する、または `max_tokens` / `reasoning_effort` 等で 1 リクエストあたり 100 秒以内に収める。
  2. **Proxy バイパス**: SSH ポートフォワーディング（`ssh -L` 等で Pod 内 `127.0.0.1:8000` へ直結）や RunPod Direct TCP ポート経由で Cloudflare 外部 Proxy をバイパスする。

### 4. Thinking モデルと Tool Calling / Classifier 64 トークン上限への対処
- **推論の引き継ぎ**: `qwen3.8-27b-nvfp4` / `qwen3.8-27b` / `llm-jp-4.1-33b-thinking` などの Thinking モデルで、ツール呼び出しループを跨いで `reasoning_content` を保持したい場合は、**`COMMANDAGENT_COMPATIBLE_REASONING_REPLAY=1`** を設定してください（v2 評価で SSE `stream = "on"` との完全両立・Edit Anchor 厳密一致 100%・マルチターン APC 51〜74% 維持を実証済み）。
- **Classifier の 64 トークン上限問題**: CommandAgent の Classifier ロールには `CLASSIFIER_NUM_PREDICT_CAP = 64` の上限があり、Thinking モデルが Classifier を兼ねると `<think>` ブロックだけで 64 トークンを消費して失敗します。
  1. **CommandAgent v0.1.4 以降（推奨・解消実証済み）**: preset に **`classifier_disable_thinking = true`**（`examples/commandagent/config.toml` に既定反映済み）を設定することで Classifier 呼び出し時のみ思考を無効化でき、Model Probe **12/12（100%）**・`--profile` 省略時のプロファイル自動推論成功を実機確認済みです（[eval/evaluation_report_v2.md](../eval/evaluation_report_v2.md)）。
  2. **CommandAgent v0.1.3 以前での回避策**: `--plan-run` 実行時に **`--profile <profile>`**（例: `--profile python-cli`）を明示指定して Classifier をバイパスするか、preset で Classifier ロールのみローカル非思考モデル（例: Ollama 上の `qwen3.5:4b` 等）を併用してください。
- **Tool Calling フォールバック**: 実験的モデル等でネイティブのツール呼び出し（`tool_protocol = "native"`）が不安定な場合は、`[preset.commandinfer-text-tools]` のように **`tool_protocol = "text"`** へ切り替えてください。

### 5. 非対話バッチ実行時の `--yes`（または `--allow`）指定
- 非 TTY 環境や CI・並列ワーカーから `commandagent --prompt` 等を自動実行する場合は、操作承認待ちで停止しないよう **`--yes`**（または許可範囲を限定した `--allow`）を明示指定してください。
- 自動承認を有効にして並列実行する場合は、ホスト環境や本番リポジトリへの意図しない変更を防ぐため、必ず **隔離されたワークスペース／コンテナ**（タスク専用ディレクトリ・隔離ブランチ等）を前提に運用してください。

### 6. 秘密情報の保護（最小権限の徹底）
- API キーは必ず **`api_key_env = "COMMANDINFER_API_KEY"`** のように環境変数参照で指定し、`.commandagent/config.toml` や CLI 引数へ秘密値を直書きしないでください。
- `commandinfer exec` は子プロセス起動時に **`RUNPOD_API_KEY` と `HF_TOKEN` を環境変数から自動除去** するため、エージェントのシェル実行やツールログへクラウド管理クレデンシャルが漏洩するリスクを防ぎます。

### 7. Automatic Prefix Caching（APC）を最大化するプロンプト配置
- 実測ベンチマーク（[benchmarks/RESULTS.md](../benchmarks/RESULTS.md)）のとおり、`Qwen3.8-27B` のキャッシュブロックサイズは **`1,600` トークン単位** です。
- 先頭に固定のシステムプロンプト・ツール定義・リポジトリ仕様（1,600 トークン以上）を配置し、自己修復ループごとのコード差分・テストエラーを末尾へ追記することで、長文バッチでは **APC ヒット率 95% 前後**、Musubi Pack の 131k 長コンテキスト 9 段エージェント実行でも **APC 91.37%** を維持できます。

### 8. 長時間バッチ実行時の Watchdog（`--max-runtime-seconds`）と起動監視の注意
- **コンテナ側デッドマンズスイッチ（`MAX_RUNTIME_SECONDS`）の上限設定**:
  - CommandInfer は消し忘れによる課金事故を防ぐため、コンテナ側（`runtime/entrypoint.sh`）およびプロバイダ側で既定 **`3600` 秒（60 分）** の `MAX_RUNTIME_SECONDS` Watchdog を設定します。
  - Musubi Pack の 9 本並列評価など **コールドスタート＋複数フェーズで 45〜75 分規模に及ぶ長時間バッチ** を既定の `3600` 秒のまま実行すると、終盤で Watchdog が発火して vLLM が再起動・終了し、進行中ジョブの中断や `/metrics` 累積カウンタのリセットを引き起こします。
  - 長時間バッチ実行時は、想定稼働時間に **+20〜30 分の余裕** を加えた値（推奨: **`--max-runtime-seconds 5400`**［90 分］または **`7200`**［120 分］；短縮形 `--max-runtime` も利用可）を明示指定してください。
  ```bash
  # 長時間バッチ向け Pod 起動（90 分 Watchdog）
  commandinfer up --config qwen3.8-27b-nvfp4-131k --max-runtime-seconds 5400 --volume-id <your-volume-id>

  # ワンショット実行時（終了時に即 Terminate されるため安全に長めの保険を設定可能）
  commandinfer exec --config qwen3.8-27b-nvfp4-131k --max-runtime-seconds 5400 -- \
    commandagent --preset commandinfer-nvfp4-131k --prompt "..." --yes
  ```
- **RunPod 外部 Proxy（Cloudflare）経由の `/v1/models` 疎通監視**:
  - `RunPodProvider.wait_until_ready()` は明示的な `User-Agent` ヘッダ（`CommandInfer/<version>`）を送信し、HTTP `401` / `403` を受信した際は即時警告ログを出力・連続発生時に `AuthenticationError` で早期失敗（自動 Terminate）します。
  - 独自の外部監視スクリプト等から RunPod Proxy URL の `/v1/models` をポーリングする場合も、Python 標準 `urllib` 等の素のクライアントが Cloudflare に HTTP `403` でブロックされて「起動待ち」と誤認（アイドル課金ロス）するのを防ぐため、必ず明示的な `User-Agent` ヘッダを付与し、`401` / `403` を異常終了として扱ってください。

### 9. Qwen3.8 + `qwen3_coder` での空引数 `{}` ツール呼び出し（Issue #8 既知挙動と対策）
- **原因の切り分け結果**（詳細: [docs/investigations/issue-8-empty-tool-args.md](investigations/issue-8-empty-tool-args.md)）:
  - Musubi Pack v2 / v3 実機評価の全 114 run（`submit_*` ツール呼び出し 1,281 ターン）の `events.jsonl` および `trace/provider-*.json` を横断分析した結果、空引数 `{}` 呼び出し（計 9 件）は **トークン上限（`finish_reason: length`）による途切れでも、vLLM `qwen3_coder` パーサの書式崩れドロップでもなく、モデル自身が引数タグ 0 個（`<tool_call><function=submit_...></function></tool_call>`）を生成している** ことが、次ターンとのトークン収支検算（全 8 件で `next_ptok - ptok - ctok = +99〜+101`＝エラー応答単体のトークン数）により確定しています。
  - **主要トリガー（相対リスク 181.8 倍）**: 直前ターンが `schema_violation` で拒否された際、クライアント（CommandAgent）が会話履歴上の直前 `assistant.tool_calls[].arguments` を `{}` に置換して次ターンへ送信すると、モデルが空呼び出しを自己模倣する確率が **`0.08%`（1/1,227）→ `14.81%`（8/54）** へ跳ね上がります。
- **CommandInfer 側の設定・既知挙動**:
  - `src/commandinfer/configs/qwen3.8-27b-nvfp4-131k.yaml`（`max_model_len = 131072`）に対する推奨配分 **`context_budget = 65536` + `num_predict = 32768`**（計 `98,304 <= 131,072`）は十分な余裕があり、本事象の回避のために `num_predict` や `tool_call_parser` を変更する必要はありません。
  - vLLM の `--tool-call-parser qwen3_coder`（`Qwen3CoderToolParser`）は、モデルが `<parameter=...>` タグなしで `<function=name></function>` を出力した場合、仕様通り `arguments: "{}"` として返却します（`required` スキーマ検証・リトライ制御はクライアント側の責務です）。
- **クライアント（CommandAgent）側での推奨対策**:
  1. `schema_violation` で拒否されたツール呼び出しを次ターンの履歴へ積む際、`arguments` を空オブジェクト `{}` に置換してリプレイしないこと（In-Context 自己模倣の遮断）。
  2. 必須引数を持つツールへ `{}` が渡された場合は、全必須トップレベル引数の再出力を明示する専用エラーフィードバックを返すこと。

### 10. `Qwen4-35B-A3B-FP8` 利用時の注意点と Network Volume キャッシュ運用（Issue #11）
- **モデル選定の目安**:
  - SWE-bench や汎用コーディング・262k 超長コンテキストには **`qwen4-35b-a3b-fp8`**、Musubi Pack のような厳密 JSON スキーマワークフローや 50GB 以下の軽量ボリューム運用には **`qwen3.8-27b-nvfp4-131k`** を推奨します。
- **`reasoning_effort` の値互換性**:
  - `qwen4-35b-a3b-fp8` は **`none` / `low` / `high` / `xhigh`** のみ受け付けます（Qwen3.8 向けの `medium` や `off` を送ると **HTTP 400** になります）。CommandAgent 側の preset / CLI オプションで `effort` を指定する際はモデルに合わせて切り替えてください。
- **ハードウェア・Watchdog の前提条件**:
  - **Host RAM >= 48–64GB**: ~20.5GB の N-gram テーブルが Host RAM へオフロードされるため必須です。
  - **Blackwell 専用（`kv_cache_dtype: nvfp4`）**: `NVIDIA RTX PRO 6000 Blackwell` / `NVIDIA B200` のみ対応（Hopper H100 等は非対応）。
  - **Upstream イメージの Watchdog 制約**: `vllm/vllm-openai:qwen4` にはコンテナ側 `MAX_RUNTIME_SECONDS` watchdog（`runtime/entrypoint.sh`）が含まれないため、CommandInfer 派生イメージ公開まではクライアント側タイマー／`atexit` Terminate で保護します。
- **60GB チェックポイントの Network Volume キャッシュ（`SECURE` Cloud 必須）**:
  - `--no-volume` では毎回のバッチで ~10 分（~$0.28–$0.35）の 60GB 再ダウンロードが発生します。100GB 以上の Network Volume を Blackwell データセンターへ作成し、`python3 -m commandinfer.download_models --config qwen4-35b-a3b-fp8` で事前キャッシュした上で、`commandinfer batch --config qwen4-35b-a3b-fp8 --cloud-type SECURE --volume-id <vol_id> ...` を使用してください。

---

## 6. ジョブキューで CommandAgent を無人実行する（`commandinfer queue`）

夜間にジョブを積み、`queue drain` で Docker 隔離されたコンテナ上の
CommandAgent に処理させる運用です。`drain` は 1 回で終了し、変更は検疫された差分として
残ります。適用は自動では行わず、人が `queue show` で確認してから `queue apply` します。
失敗したジョブは `queue retry <job_id>` でやり直します。事前準備（`destinations.yaml`・
手元のイメージ・起動済みサーバーと Docker）と定期実行は
[examples/launchd/README.md](../examples/launchd/README.md) を参照してください。

### 6.1 ジョブを登録する（`queue add`）

`repo` ジョブは、元のリポジトリを変更せずに、指定した ref の複製を作って実行します。
`verify_cmd` を付けると、検疫した差分を別のコンテナで独立に検証してから
`verified_ready` にします。検証が通ってもエージェントの終了コードが 0 でない場合
（CommandAgent が 1 で終わった場合など）は `review_ready` になります（0・1 以外や
異常終了は `failed` です）。

`repo` ジョブの作業用イメージには、`git`（差分抽出に使う）、CommandAgent の実行ファイル
（既定は PATH 上の `commandagent`。別の場所なら `--harness-option bin=<パス>`）、
`--verify-cmd` で使うツール（例: `pytest`）を入れたものを手元で用意します。既定の
`python:3.12-slim` にはこれらは入っていません。イメージは `queue add` の `--image` で
指定するか、省略時に `queue drain` の `--task-image` で指定します。`repo` では
`--agent-bin-host-path` は使えません。CommandAgent は作業フォルダの
`.commandagent/config.toml` を読むので、`repo` では `--base-ref` のコミットに
`.commandagent/config.toml` を含めておきます（未コミットのファイルは複製に入りません）。

```bash
commandinfer queue add --db "$QUEUE_DB" \
  --repo "$REPO" \
  --image "$TASK_IMAGE" \
  --prompt-file "$PROMPT_FILE" \
  --verify-cmd "pytest -q" \
  --harness commandagent \
  --harness-option preset=commandinfer-nvfp4 \
  --harness-option execution_mode=plan-run \
  --max-iterations 40 \
  --timeout 1800 \
  --data-policy local_only \
  --tag nightly
```

- `--prompt` / `--prompt-file` / `--prompt-stdin` のどれか 1 つでプロンプトを渡します。
- `--harness` の既定は `commandagent` です。`--harness-option KEY=VALUE` は
  CommandAgent アダプターの設定で、`KEY=VALUE` の値は JSON として読めれば数値・配列・
  真偽値、読めなければ文字列になります。`preset`・`execution_mode`（`prompt` /
  `plan-run` / `ultra-plan-run`）・`chat_timeout_secs`・`extra_args`（配列）・
  `bin`・`events_path` などが使えます。`config_toml` は image ジョブだけで使え、値は
  `.commandagent/config.toml` として作業フォルダに置かれます（repo ジョブでは使えないので
  リポジトリ側の `.commandagent/config.toml` を使います）。
  `--max-iterations` を指定すると `harness-option` の `max_iterations` より優先されます。
- `--data-policy` は `local_only`（既定、`locality: local` かつ `admin_verified_local: true`
  の `direct` / `proxy` 宛先だけ）・`approved_endpoints`（`--approved-destination` で
  指定し、登録時の `destinations.yaml` に固定）・`cloud_allowed` から選びます。
- `--max-attempts`（`add` の既定は 2）は試行回数の上限、`--timeout` は 1 回の試行の
  時間上限（秒）です。`--priority` と `--tag` も指定できます。

`image` ジョブは、手元にあるイメージの中の作業フォルダで実行します。`--verify-cmd` は
image ジョブでは使えず、独立検証をしないため成功時は `review_ready` になります。
`--base-sha` を指定するとそのコミットを基準に差分を取り（このときイメージに `git` も
必要です）、`--agent-bin-host-path` で Linux 向けの CommandAgent バイナリをコンテナへ
マウントできます。別の CPU 向けに作ったイメージ（例: Apple Silicon で動かす
`linux/amd64` のイメージ）は `--docker-platform linux/amd64` を付けます。
CommandAgent の設定は、設定ファイルの内容（例: `examples/commandagent/config.toml`）を
環境変数 `COMMANDAGENT_CONFIG_TOML` などに入れて
`--harness-option config_toml=...` で渡します。image ランナーがその内容を
`.commandagent/config.toml` として作業フォルダに置きます。`preset` などの切り替えも
`--harness-option` で渡します。

```bash
commandinfer queue add --db "$QUEUE_DB" \
  --image "swebench-image:latest" \
  --docker-platform linux/amd64 \
  --workdir /testbed \
  --base-sha <full-sha> \
  --prompt-file "$PROMPT_FILE" \
  --agent-bin-host-path "$COMMANDAGENT_LINUX_BIN" \
  --harness-option config_toml="$COMMANDAGENT_CONFIG_TOML" \
  --harness-option preset=commandinfer-nvfp4 \
  --data-policy local_only
```

### 6.2 `queue drain` で実行する

`endpoint` は起動済みの推論サーバーへ接続だけします。`--served-model-name` か `--config`
のどちらかが必要で、`--endpoint-url` は `destinations.yaml` に登録した宛先と一致させます。

```bash
commandinfer queue drain --db "$QUEUE_DB" \
  --provider endpoint \
  --endpoint-url "http://127.0.0.1:8000/v1" \
  --destination-id local-inference \
  --served-model-name "$SERVED_MODEL_NAME" \
  --context-length 32768
```

- `queue drain` が対応する provider は `endpoint` と `runpod` だけです（`endpoint` と
  `runpod` で使えるオプションが異なります）。`--concurrency`・`--docker-concurrency`・
  `--proxy-image`・`--task-image`・`--reconcile-policy` も指定できます。
- `endpoint` では、課金専用の `--max-runtime`・`--max-consecutive-errors`・`--timeout`・
  `--termination-grace-seconds`・`--gpu`・`--max-model-len`・`--max-num-seqs`・
  `--idle-timeout` を付けると終了コード 2 になります。`--max-budget-usd` と
  `--fixed-cost-usd` は警告だけで無視されます。
- ジョブがないときはサーバーと Docker を確かめずに終了コード 0、別の drain が同じ DB を
  使っているときは終了コード 3 です。SIGTERM を受けると新しいジョブを取るのをやめ、
  実行中の試行・コンテナ・プロキシ・ネットワークを片付けてから終了コード 143 で終わります。
  中断した試行は `interrupted` と記録されます。`endpoint` では、回数が残り片付けを確認
  でき、既定の `--reconcile-policy requeue` ならジョブは `retry_pending` に戻って次の
  drain が自動でやり直します（それ以外は `failed`）。RunPod の drain では中断した試行の
  ジョブは `failed` になり、自動ではやり直しません。Ctrl-C（SIGINT）は終了コード 130 の
  ままで、中断した試行のジョブは `failed` になります。シャットダウンなどで片付けの途中に
  SIGKILL されたときは、次に実際にジョブを動かす同じ DB の drain が試行と印の付いた古い
  プロキシを回収します（動かすジョブがない drain では消しません）。
  終了コードと、RunPod を手動で使うときの `--max-runtime` / `--max-budget-usd` の違いは
  [examples/launchd/README.md](../examples/launchd/README.md) の表を参照してください。
- 実行後は `commandinfer queue status --db "$QUEUE_DB"`・`queue list`・`queue show` で
  状態と成果物を確認できます。

### 6.3 検疫されたパッチを確認して適用する

```bash
commandinfer queue list --db "$QUEUE_DB" --status verified_ready
commandinfer queue show <job_id> --db "$QUEUE_DB" --diff --verify-log
commandinfer queue apply <job_id> --db "$QUEUE_DB" --create-branch <branch-name>
```

- `verify_cmd` を付けたジョブは、独立検証が通ると `verified_ready` になり、`verify_cmd` の
  ないジョブは `review_ready` になります。ただし独立検証が通っても、エージェントの終了
  コードが 0 でない場合（CommandAgent は 1 で終わることがあります）は `review_ready` に
  なります（0・1 以外や異常終了は `failed` です）。
- `queue show` は `--diff` のほか `--verify-log`・`--result`・`--logs`・`--json` で
  検疫された差分や検証ログを表示します。`queue logs <job_id>` でも試行ログを読めます。
- `queue apply` は人が確認してから実行します。`verified_ready` のジョブはそのまま、
  `review_ready` は `--accept-unverified`、`failed` は `--force` を明示したときだけ
  適用できます。適用先は `--create-branch <branch-name>`（作業ツリーを変えずにブランチと
  コミットを作る）、`--worktree <path>`（コミットせずに worktree へ適用）、
  `--in-place`（作業ツリーのファイルを変更）のどれか 1 つです。自動の `apply` は行いません。
- `--in-place` は、元のリポジトリの `HEAD` がジョブの `base_sha` と一致し、作業ツリーに
  変更（未追跡ファイルを含む）がないときだけ使えます。ファイルを変更し、コミットは
  作りません。`--create-branch` は一時的な worktree でコミットを作るので元の作業ツリーを
  変更しませんが、git の `user.name` と `user.email` が設定されている必要があります
  （既存のブランチ名は使えません）。`--worktree <path>` は適用先がまだ存在せず、親フォルダが
  ある必要があります。
- `apply` できるのは `repo` ジョブだけです。

### 6.4 失敗したジョブをやり直す（`queue retry <job_id>`）

失敗したジョブは、`queue show <job_id> --logs` などで原因を確認してから再実行待ちに
戻します。

```bash
commandinfer queue retry <job_id> --db "$QUEUE_DB"
```

`--extra-attempts <N>` で追加する試行回数を指定できます（既定は 1）。`queue retry` は
`failed` のジョブだけを対象にし、次の `queue drain` で実行されます。`queue cancel <job_id>`
は `queued` / `retry_pending` のジョブを取り消します。
