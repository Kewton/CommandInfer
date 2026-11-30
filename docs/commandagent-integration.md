# CommandAgent 連携ガイド

CommandInfer を自律型 AI エージェント基盤 **CommandAgent** の OpenAI 互換推論バックエンドとして安全・確実に利用するための設定と運用ガイドです。実機での E2E 結合・性能検証結果の詳細は [eval/evaluation_report.md](../eval/evaluation_report.md) を参照してください。

---

## 1. クイックスタート（`commandinfer exec` ワンライナー・推奨）

### Step 1: preset テンプレートを配置する

リポジトリ同梱のテンプレート [examples/commandagent/config.toml](../examples/commandagent/config.toml) を、CommandAgent を実行するプロジェクトの `.commandagent/config.toml` へコピーします。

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
# 推奨主力構成（Blackwell 96GB + NVFP4 + MTP ON）
commandinfer exec --config qwen3.8-27b-nvfp4 -- \
  commandagent --preset commandinfer-nvfp4 --doctor

# FP8 モデルを使う場合（`[preset.commandinfer]` は COMMANDINFER_MODEL を自動参照）
commandinfer exec --config qwen3.8-27b -- \
  commandagent --preset commandinfer --doctor
```

### Step 4: REPL / 非対話バッチ・自律プラン実行

```bash
# 対話 REPL（TTY をそのまま継承）
commandinfer exec --config qwen3.8-27b-nvfp4 -- \
  commandagent --preset commandinfer-nvfp4

# 非対話の自己修復ループ（隔離ワークスペース前提で --yes を明示）
COMMANDAGENT_COMPATIBLE_REASONING_REPLAY=1 \
commandinfer exec --config qwen3.8-27b-nvfp4 -- \
  commandagent --preset commandinfer-nvfp4 --prompt "テストを実行して失敗箇所を修正してください" --yes

# 自律プラン実行（Classifier の 64 トークン上限回避のため --profile を明示指定）
COMMANDAGENT_COMPATIBLE_REASONING_REPLAY=1 \
commandinfer exec --config qwen3.8-27b-nvfp4 -- \
  commandagent --preset commandinfer-nvfp4 --plan-run --profile python-cli --yes \
  "リポジトリのテストを追加してパスさせてください"
```

> **注意**: `--plan-run` のように単一ターンで長大な思考（約 8,000 トークン超 / 100 秒超）が発生する処理では、RunPod 外部 Proxy（Cloudflare）の HTTP 524 タイムアウトに抵触する場合があります。詳細は「[4. 実運用上の必須注意点](#4-実運用上の必須注意点)」のセクション 3 を参照してください。

---

## 2. 手動ライフサイクル運用（`up` / `exec --reuse` / `down`）

複数回の CommandAgent 実行で同じ Pod を使い回したい場合は、`up` で起動した Pod を `--reuse`（または `--instance-id`）で再利用し、作業終了後に必ず `down` で Terminate します。

```bash
# 1. Pod を起動（.commandinfer/instances.json に接続情報を保存）
commandinfer up --config qwen3.8-27b-nvfp4 --volume-id <your-volume-id>

# 2. 起動済み Pod を再利用して実行（終了時に Terminate されない）
commandinfer exec --reuse -- commandagent --preset commandinfer-nvfp4 --doctor
commandinfer exec --reuse --context-reserve 8192 -- \
  commandagent --preset commandinfer --prompt "..." --yes

# 3. 稼働状況・推定累積コストの確認
commandinfer status

# 4. 作業完了後は必ず Terminate（Stop ではなく完全削除）
commandinfer down
```

複数台の Pod を起動している場合は `--instance-id <pod_id>` で対象を明示してください。

---

## 3. 環境変数契約（`commandinfer exec`）

`commandinfer exec` は `configs/<model>.yaml` とプロビジョニング結果から以下の 4 変数を子プロセスへ自動注入します。

| 環境変数 | 値 | 例 |
| :--- | :--- | :--- |
| `COMMANDINFER_BASE_URL` | OpenAI 互換 `/v1` ベース URL | `https://<pod_id>-8000.proxy.runpod.net/v1` |
| `COMMANDINFER_API_KEY` | Pod 起動ごとに自動生成された Bearer キー | `ci-<random>` |
| `COMMANDINFER_MODEL` | `model.served_model_name`（未設定時は `model.id`） | `qwen3.8-27b-nvfp4` |
| `COMMANDINFER_CONTEXT_BUDGET` | `vllm.max_model_len - --context-reserve`（既定余白 `4096`） | `36864`（`40960 - 4096`）、`--context-reserve 8192` 時は `32768` |

---

## 4. 実運用上の必須注意点

E2E 結合評価（[eval/evaluation_report.md](../eval/evaluation_report.md)）で確認された制約を含め、実運用時に必ず押さえるべき項目です。

### 1. `--model` には `served_model_name` を指定する
- vLLM は `configs/*.yaml` の `model.served_model_name` でモデルを公開します。
- Hugging Face のリポジトリ ID ではなく、以下の `served_model_name` を指定してください（`[preset.commandinfer]` を使えば `COMMANDINFER_MODEL` が自動で注入されます）。

| 設定ファイル | Hugging Face モデル ID | `served_model_name` | 対応 preset 例 |
| :--- | :--- | :--- | :--- |
| `configs/qwen3.8-27b-nvfp4.yaml` | `nvidia/Qwen3.8-27B-NVFP4` | **`qwen3.8-27b-nvfp4`** | `commandinfer-nvfp4` |
| `configs/qwen3.8-27b.yaml` | `Qwen/Qwen3.8-27B-FP8` | **`qwen3.8-27b`** | `commandinfer-qwen38` / `commandinfer-qwen38-batch` |
| `configs/llm-jp-4.1-33b.yaml` | `InfiniCloud/llm-jp-4.1-33b-thinking-FP8-Dynamic` | **`llm-jp-4.1-33b-thinking`** | `commandinfer-llmjp` |

### 2. `context_budget` を vLLM の `max_model_len` 以下に収める
- CommandAgent の既定 `context_budget = 65536` のまま送信すると、vLLM の `max_model_len`（`qwen3.8-27b-nvfp4` / `qwen3.8-27b`: `40960`、`llm-jp-4.1-33b`: `32768`）を超過して **HTTP 400** が発生します。
- 出力および Thinking トークン用の安全余白（既定 `4096`、`--context-reserve` で変更可）を差し引いた値を `context_budget` に設定してください。
  - `qwen3.8-27b-nvfp4`: **`32768`**（`--context-reserve 8192` 相当、`[preset.commandinfer-nvfp4]` で設定済み）または **`36864`**
  - `qwen3.8-27b`: **`36864`**（`40960 - 4096`）
  - `llm-jp-4.1-33b`: **`28672`**（`32768 - 4096`）

### 3. `chat_timeout_secs` の設定と RunPod/Cloudflare 外部 Proxy の HTTP 524（100 秒タイムアウト）
- `openai-compatible` プロバイダの既定クライアントタイムアウト（`180s`）は長文生成や高並列時に不足するため、通常運用では **`chat_timeout_secs = 300`**、NVFP4・高並列バッチでは **`chat_timeout_secs = 600`**（`[preset.commandinfer-nvfp4]` / `[preset.commandinfer-qwen38-batch]`）を推奨します。
- **重要（HTTP 524 制約）**: `chat_timeout_secs = 300` / `600` を設定していても、現行の CommandAgent `openai-compatible` プロバイダは **非ストリーミング HTTP** で応答完了まで待機するため、単一リクエストの処理時間が **100 秒を超過すると RunPod 外部 Proxy（Cloudflare）によって `HTTP 524` で強制切断** されます（E2E 評価 Phase 3B で Planner の約 8,000 トークン長考時に実機確認済み）。
- **現行の回避・対策方針**:
  1. **Planner の思考量制御／非思考モデル利用**: Planner ターンだけ非思考モデルを使用する、または `max_tokens` / `reasoning_effort` 等で出力長を抑え、1 リクエストあたり 100 秒以内に収める（`qwen3.8-27b-nvfp4` は MTP ON により低並列時 84〜98 tok/s と高速ですが、長考ターンでは依然 100 秒超過リスクがあります）。
  2. **SSE ストリーミング対応（根本対策）**: CommandAgent の `openai-compatible` プロバイダで SSE ストリーミング（`stream: true`）が有効になれば、トークン到着ごとにデータが流れるため 100 秒アイドルタイムアウトを根本回避できます。
  3. **Proxy バイパス**: SSH ポートフォワーディング（`ssh -L` 等で Pod 内 `127.0.0.1:8000` へ直結）や RunPod Direct TCP ポート経由で Cloudflare 外部 Proxy を経由しない接続経路を利用する。

### 4. Thinking モデルと Tool Calling / Classifier 64 トークン上限への対処
- **推論の引き継ぎ**: `qwen3.8-27b-nvfp4` / `qwen3.8-27b` / `llm-jp-4.1-33b-thinking` などの Thinking モデルで、ツール呼び出しループを跨いで `reasoning_content` を保持したい場合は、**`COMMANDAGENT_COMPATIBLE_REASONING_REPLAY=1`** を設定してください（E2E 評価では Edit Anchor 厳密一致 100%・マルチターン APC 約 50% 維持を確認済み）。
- **Classifier の 64 トークン上限問題**: CommandAgent の Classifier ロールには `CLASSIFIER_NUM_PREDICT_CAP = 64` の上限があり、Thinking モデルが Classifier を兼ねると `<think>` ブロックだけで 64 トークンを消費し、JSON 本文に到達できず失敗します（E2E 評価 Phase 2 で定量確認済み）。以下のいずれかで回避してください。
  1. `--plan-run` 実行時は **`--profile <profile>`**（例: `--profile python-cli`）を明示指定して Classifier の自動判定をバイパスする。
  2. preset 設定で Classifier ロールのみローカルの非思考モデル（例: Ollama 上の `qwen3.5:4b` 等）を併用する。
  3. （将来対応）CommandAgent 側で Classifier 呼び出し時のみ `chat_template_kwargs: {"enable_thinking": false}` を付与する。
- **Tool Calling フォールバック**: 実験的モデル等でネイティブのツール呼び出し（`tool_protocol = "native"`）が不安定な場合は、`[preset.commandinfer-text-tools]` のように **`tool_protocol = "text"`** へ切り替えてください。

### 5. 非対話バッチ実行時の `--yes`（または `--allow`）指定
- 非 TTY 環境や CI・並列ワーカーから `commandagent --prompt` 等を自動実行する場合は、操作承認待ちで停止しないよう **`--yes`**（または許可範囲を限定した `--allow`）を明示指定してください。
- 自動承認を有効にして並列実行する場合は、ホスト環境や本番リポジトリへの意図しない変更を防ぐため、必ず **隔離されたワークスペース／コンテナ**（タスク専用ディレクトリ・隔離ブランチ等）を前提に運用してください。

### 6. 秘密情報の保護（最小権限の徹底）
- API キーは必ず **`api_key_env = "COMMANDINFER_API_KEY"`** のように環境変数参照で指定し、`.commandagent/config.toml` や CLI 引数へ秘密値を直書きしないでください。
- `commandinfer exec` は子プロセス起動時に **`RUNPOD_API_KEY` と `HF_TOKEN` を環境変数から自動除去** するため、エージェントのシェル実行やツールログへクラウド管理クレデンシャルが漏洩するリスクを防ぎます。

### 7. Automatic Prefix Caching（APC）を最大化するプロンプト配置
- 実測ベンチマーク（[benchmarks/RESULTS.md](../benchmarks/RESULTS.md)）のとおり、`Qwen3.8-27B` のキャッシュブロックサイズは **`1,600` トークン単位** です。
- 先頭に固定のシステムプロンプト・ツール定義・リポジトリ仕様（1,600 トークン以上）を配置し、自己修復ループごとのコード差分・テストエラーを末尾へ追記することで、長文バッチでは **APC ヒット率 95% 前後**、実機エージェントループでも **APC 約 38〜50%** を維持できます。
