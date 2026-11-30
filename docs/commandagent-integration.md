# CommandAgent 連携ガイド

CommandInfer を自律型 AI エージェント基盤 **CommandAgent** の OpenAI 互換推論バックエンドとして安全・確実に利用するための設定と運用ガイドです。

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
export RUNPOD_VOLUME_ID="tg8ssv0gya"   # 事前ダウンロード済み Network Volume ID
```

### Step 3: 疎通確認（`--doctor`）

`commandinfer exec` は GPU Pod 起動 → `/v1/models` 待機 → `COMMANDINFER_*` 環境変数の自動注入 → 子コマンド実行 → **終了／中断時の確実な Terminate** → 推定コスト（USD）の `stderr` 出力を 1 コマンドで行います。

```bash
commandinfer exec --config qwen3.8-27b -- \
  commandagent --preset commandinfer --doctor
```

### Step 4: REPL / 自律プラン実行（`--plan-run`）

```bash
# 対話 REPL（TTY をそのまま継承）
commandinfer exec --config qwen3.8-27b -- \
  commandagent --preset commandinfer

# 自律プラン実行（Thinking モデルでツールループ間の推論を保持する場合）
COMMANDAGENT_COMPATIBLE_REASONING_REPLAY=1 \
commandinfer exec --config qwen3.8-27b -- \
  commandagent --preset commandinfer --plan-run "リポジトリのテストを追加してパスさせてください"
```

---

## 2. 手動ライフサイクル運用（`up` / `exec --reuse` / `down`）

複数回の CommandAgent 実行で同じ Pod を使い回したい場合は、`up` で起動した Pod を `--reuse`（または `--instance-id`）で再利用し、作業終了後に必ず `down` で Terminate します。

```bash
# 1. Pod を起動（.commandinfer/instances.json に接続情報を保存）
commandinfer up --config qwen3.8-27b --volume-id tg8ssv0gya

# 2. 起動済み Pod を再利用して実行（終了時に Terminate されない）
commandinfer exec --reuse -- commandagent --preset commandinfer --doctor
commandinfer exec --reuse -- commandagent --preset commandinfer --plan-run "..."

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
| `COMMANDINFER_MODEL` | `model.served_model_name`（未設定時は `model.id`） | `qwen3.8-27b` |
| `COMMANDINFER_CONTEXT_BUDGET` | `vllm.max_model_len - --context-reserve`（既定余白 `4096`） | `36864`（`40960 - 4096`） |

---

## 4. 実運用上の必須注意点

### 1. `--model` には `served_model_name` を指定する
- vLLM は `configs/*.yaml` の `model.served_model_name` でモデルを公開します。
- Hugging Face のリポジトリ ID（`Qwen/Qwen3.8-27B-FP8` 等）ではなく、**`qwen3.8-27b`** または **`llm-jp-4.1-33b-thinking`** を指定してください（`[preset.commandinfer]` を使えば `COMMANDINFER_MODEL` が自動で設定されます）。

### 2. `context_budget` を vLLM の `max_model_len` 以下に収める
- CommandAgent の既定 `context_budget = 65536` のまま送信すると、vLLM の `max_model_len`（`qwen3.8-27b`: `40960`、`llm-jp-4.1-33b`: `32768`）を超過して **HTTP 400** が発生します。
- 出力および Thinking トークン用の安全余白（既定 `4096`、`--context-reserve` で変更可）を差し引いた値（**`36864`** / **`28672`**）を `context_budget` に設定してください。

### 3. `chat_timeout_secs` の設定（非ストリーミング挙動への対策）
- `openai-compatible` プロバイダの既定タイムアウト（`180s`）は、非ストリーミング応答かつ長文生成（Thinking 含む 4k〜7k トークン）や 60〜100 多重の高負荷時に不足する場合があります。
- 通常運用では **`chat_timeout_secs = 300`**、長文出力・高並列バッチでは **`chat_timeout_secs = 600`**（`[preset.commandinfer-qwen38-batch]`）を推奨します。

### 4. Thinking モデルと Tool Calling の調整
- **推論の引き継ぎ**: `Qwen3.8-27B` や `llm-jp-4.1-33b-thinking` などの Thinking モデルで、ツール呼び出しループを跨いで `reasoning_content` を保持したい場合は、**`COMMANDAGENT_COMPATIBLE_REASONING_REPLAY=1`** を設定してください。
- **Tool Calling フォールバック**: 実験的モデル等でネイティブのツール呼び出し（`tool_protocol = "native"`）が不安定な場合は、`[preset.commandinfer-text-tools]` のように **`tool_protocol = "text"`** へ切り替えてください。

### 5. 秘密情報の保護（最小権限の徹底）
- API キーは必ず **`api_key_env = "COMMANDINFER_API_KEY"`** のように環境変数参照で指定し、`.commandagent/config.toml` や CLI 引数へ秘密値を直書きしないでください。
- `commandinfer exec` は子プロセス起動時に **`RUNPOD_API_KEY` と `HF_TOKEN` を環境変数から自動除去** するため、エージェントのシェル実行やツールログへクラウド管理クレデンシャルが漏洩するリスクを防ぎます。

### 6. Automatic Prefix Caching（APC）を最大化するプロンプト配置
- 実測ベンチマーク（[benchmarks/RESULTS.md](../benchmarks/RESULTS.md)）のとおり、`Qwen3.8-27B` のキャッシュブロックサイズは **`1,600` トークン単位** です。
- 先頭に固定のシステムプロンプト・ツール定義・リポジトリ仕様（1,600 トークン以上）を配置し、自己修復ループごとのコード差分・テストエラーを末尾へ追記することで **APC ヒット率 95% 前後** を維持できます。
