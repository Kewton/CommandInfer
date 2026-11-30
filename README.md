# CommandInfer

中規模オープンウェイト LLM をクラウド GPU 上で高並列（20多重）ホスティングし、**遊休課金ゼロ・低コスト**で OpenAI 互換 API（`/v1/chat/completions`）を提供する推論オーケストレーション基盤です。

自律型 AI エージェント基盤 **CommandAgent** の推論バックエンドとして設計されており、プロバイダ・アダプター層とクラウド非依存の推論ランタイム層を分離することで、RunPod を第 1 弾としつつマルチプロバイダへ拡張できる構成になっています。

## 主な特徴

- **オンデマンド起動＆即時 Terminate（遊休時間ゼロ）**
  - バッチ処理・自己修復ループ実行時のみ GPU Pod を自動プロビジョニングし、`/v1/models` のヘルスチェック通過後に推論を実行、完了時は **Stop ではなく必ず Terminate** してコンテナディスク課金の継続を防止します。
  - コンテキストマネージャ（`managed_instance`）、`max_runtime_seconds` / `idle_timeout_seconds` デッドマンズスイッチ、`atexit` クリーンアップ、およびコンテナ側ウォッチドッグの多層安全機構を備えます。
  - 公開 Proxy URL 向けに Pod 起動ごとに `VLLM_API_KEY` を自動生成して Bearer 認証を有効化し、主 GPU 在庫切れ時は `fallback_gpus` へ自動フォールバックします。
- **高並列・低コスト推論（vLLM 最適化）**
  - Automatic Prefix Caching（`--enable-prefix-caching`）、FP8 KV キャッシュ（`--kv-cache-dtype fp8`）、`--max-num-seqs 24`、`--max-model-len 32768` を標準適用。
  - RunPod Network Volume（`/workspace/huggingface`）へ **事前量子化済み FP8 チェックポイント** を永続化し、ディスク肥大化と起動時量子化ロスを排除します（コールドスタート目安：90〜180 秒）。
- **クラウド非依存の推論ランタイム**
  - `runtime/Dockerfile` と `runtime/entrypoint.sh` により、CLI 引数（`dockerArgs`）および環境変数ベースの両方で `vllm serve` を起動可能です。

## 対応モデル設定（L40S 48GB 1枚前提）

| 設定ファイル | モデル（事前量子化 FP8） | VRAM 目安 | 用途・特記事項 |
| :--- | :--- | :--- | :--- |
| `configs/qwen3.8-27b.yaml` | `Qwen/Qwen3.8-27B-FP8` | 約 28GB | 実装・コード生成・CLI 自律操作のメイン基準（`qwen3_coder` / `qwen3` パーサー指定済み） |
| `configs/llm-jp-4.1-33b.yaml` | `InfiniCloud/llm-jp-4.1-33b-thinking-FP8-Dynamic` | 約 33GB | 日本語要件定義・仕様構造化（`llm-jp-vllm` による `llmjp4` 推論・ツール呼び出しパーサー指定済み） |

## リポジトリ構成

```text
CommandInfer/
├── providers/                  # クラウド別ライフサイクル制御（ComputeProvider 実装）
│   ├── base.py                 # ComputeProvider 共通インターフェース・YAML 設定ローダ・vLLM 引数ビルダー
│   └── runpod.py               # RunPod GraphQL API 実装（デッドマンズスイッチ付き）
├── runtime/                    # クラウド非依存の推論エンジン起動定義
│   ├── Dockerfile              # vLLM + hf_transfer + llm-jp-vllm プラグイン入り共通イメージ
│   └── entrypoint.sh           # CLI 引数 / 環境変数から vllm serve を起動
├── configs/                    # モデル別パラメータ定義（YAML）
│   ├── qwen3.8-27b.yaml
│   └── llm-jp-4.1-33b.yaml
├── benchmarks/                 # 20〜100多重スループット・APC ヒット率・コスト計測
│   ├── eval_throughput.py
│   ├── RESULTS.md              # 実機 GPU（RTX PRO 6000 Blackwell 96GB）実測レポート
│   └── results/                # 実測 JSON ログ
├── cli.py                      # CLI エントリポイント（up / exec / status / down / bench）
├── docs/
│   └── commandagent-integration.md  # CommandAgent 連携ガイド
├── examples/
│   └── commandagent/config.toml     # CommandAgent 用 preset テンプレート
├── scripts/
│   └── download_models.py      # Network Volume への事前ダウンロードスクリプト
├── tests/                      # ユニットテスト
│   ├── test_providers.py
│   └── test_runtime.py
├── pyproject.toml
└── LICENSE
```

## セットアップ

Python 3.12 以上が必要です。

```bash
# 依存パッケージのインストール（uv の場合）
uv sync

# または pip の場合
pip install -e .
```

RunPod を利用する場合は環境変数を設定してください。

```bash
export RUNPOD_API_KEY="your-runpod-api-key"
export HF_TOKEN="your-huggingface-token"   # gated モデル利用時
```

## 使い方

### CLI ワンショット実行（`commandinfer exec`・推奨）

Pod 起動 → 接続用環境変数の自動注入 → 任意コマンド実行 → 終了／中断時の自動 Terminate → 推定コスト出力を 1 コマンドで完結できます。

```bash
# オンデマンド起動 → CommandAgent 実行 → 終了時に必ず Terminate
python3 cli.py exec --config qwen3.8-27b --volume-id tg8ssv0gya -- \
  commandagent --preset commandinfer --doctor

# すでに `cli.py up` で起動済みの Pod を再利用（終了時に Terminate しない）
python3 cli.py exec --reuse -- env | grep COMMANDINFER_
```

子プロセスへ自動注入される環境変数（`RUNPOD_API_KEY` と `HF_TOKEN` は最小権限のため自動除去されます）：

| 環境変数 | 内容 |
| :--- | :--- |
| `COMMANDINFER_BASE_URL` | OpenAI 互換 `/v1` ベース URL |
| `COMMANDINFER_API_KEY` | Pod 起動ごとに自動生成された Bearer キー |
| `COMMANDINFER_MODEL` | `model.served_model_name`（未設定時は `model.id`） |
| `COMMANDINFER_CONTEXT_BUDGET` | `vllm.max_model_len - --context-reserve`（既定余白 `4096`） |

## CommandAgent 連携

CommandAgent 側の `.commandagent/config.toml` 設定テンプレートと、`served_model_name` / `context_budget` / `chat_timeout_secs` / `COMMANDAGENT_COMPATIBLE_REASONING_REPLAY=1` / `--doctor` 疎通確認手順は以下を参照してください。

- **連携ガイド**: [docs/commandagent-integration.md](docs/commandagent-integration.md)
- **preset テンプレート**: [examples/commandagent/config.toml](examples/commandagent/config.toml)

### Python からのオンデマンド起動・自動 Terminate

```python
from providers.runpod import RunPodProvider

provider = RunPodProvider(
    max_runtime_seconds=3600,   # 最大稼働時間（デッドマンズスイッチ）
    idle_timeout_seconds=600,   # アイドル自動終了（任意）
)

with provider.managed_instance(
    gpu_type="L40S",
    model_config="qwen3.8-27b",
    volume_id="your-network-volume-id",  # 省略可
) as instance:
    print("OpenAI Base URL:", instance.openai_base_url)
    print("Bearer API Key:", instance.api_key)
    # ここで OpenAI 互換クライアント（base_url=instance.openai_base_url, api_key=instance.api_key）から呼び出す
    print("Estimated cost (USD):", provider.get_cost_estimate(instance.instance_id))
# ブロックを抜けると例外発生時も含め必ず Terminate されます
```

### 推論ランタイムイメージのビルド

```bash
docker build -f runtime/Dockerfile -t commandinfer/vllm-runtime:latest .
```

## テスト

```bash
python3 -m pytest -v
```

## ライセンス

[MIT License](LICENSE)
