# CommandInfer

中規模オープンウェイト LLM をクラウド GPU 上で高並列（20多重）ホスティングし、**遊休課金ゼロ・低コスト**で OpenAI 互換 API（`/v1/chat/completions`）を提供する推論オーケストレーション基盤です。

自律型 AI エージェント基盤 **CommandAgent** の推論バックエンドとして設計されており、プロバイダ・アダプター層とクラウド非依存の推論ランタイム層を分離することで、RunPod を第 1 弾としつつマルチプロバイダへ拡張できる構成になっています。

## 主な特徴

- **オンデマンド起動＆即時 Terminate（遊休時間ゼロ）**
  - バッチ処理・自己修復ループ実行時のみ GPU Pod を自動プロビジョニングし、`/v1/models` のヘルスチェック通過後に推論を実行、完了時は **Stop ではなく必ず Terminate** してコンテナディスク課金の継続を防止します。
  - コンテキストマネージャ（`managed_instance`）、`max_runtime_seconds` / `idle_timeout_seconds` デッドマンズスイッチ、`atexit` クリーンアップ、およびコンテナ側ウォッチドッグの多層安全機構を備えます。
- **高並列・低コスト推論（vLLM 最適化）**
  - Automatic Prefix Caching（`--enable-prefix-caching`）、FP8 KV キャッシュ（`--kv-cache-dtype fp8`）、`--max-num-seqs 24`、`--max-model-len 32768` を標準適用。
  - RunPod Network Volume（`/workspace/huggingface`）への重み永続化により、Pod 起動時のダウンロード課金ロスを排除します。
- **クラウド非依存の推論ランタイム**
  - `runtime/Dockerfile` と `runtime/entrypoint.sh` により、CLI 引数（`dockerArgs`）および環境変数ベースの両方で `vllm serve` を起動可能です。

## 対応モデル設定（L40S 48GB 1枚前提）

| 設定ファイル | モデル | 量子化 / VRAM 目安 | 用途・特記事項 |
| :--- | :--- | :--- | :--- |
| `configs/qwen3.8-27b.yaml` | `Qwen/Qwen3.8-27B` | FP8（約 28GB） | 実装・コード生成・CLI 自律操作のメイン基準 |
| `configs/llm-jp-4.1-33b.yaml` | `llm-jp/llm-jp-4.1-33b-thinking` | FP8（約 34GB） | 日本語要件定義・仕様構造化。`llm-jp-vllm` プラグインによる Harmony（`llmjp4`）推論・ツール呼び出しパーサー指定済み |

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
├── benchmarks/                 # 20多重スループット・APC ヒット率・コスト計測（予定）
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
    # ここで OpenAI 互換クライアントから /v1/chat/completions を呼び出す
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
