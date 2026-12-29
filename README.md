# CommandInfer

中規模オープンウェイト LLM をクラウド GPU 上で高並列（20〜120多重）ホスティングし、**遊休課金ゼロ・低コスト**で OpenAI 互換 API（`/v1/chat/completions`）を提供する推論オーケストレーション基盤です。

自律型 AI エージェント基盤 **CommandAgent** の推論バックエンドとして設計されており、プロバイダ・アダプター層とクラウド非依存の推論ランタイム層を分離することで、RunPod を第 1 弾としつつマルチプロバイダへ拡張できる構成になっています。

## 主な特徴

- **オンデマンド起動＆即時 Terminate（遊休時間ゼロ）**
  - バッチ処理・自己修復ループ実行時のみ GPU Pod を自動プロビジョニングし、`/v1/models` のヘルスチェック通過後に推論を実行、完了時は **Stop ではなく必ず Terminate** してコンテナディスク課金の継続を防止します。
  - コンテキストマネージャ（`managed_instance`）、`max_runtime_seconds` / `idle_timeout_seconds` デッドマンズスイッチ、`atexit` クリーンアップ、およびコンテナ側ウォッチドッグの多層安全機構を備えます。
  - 公開 Proxy URL 向けに Pod 起動ごとに `VLLM_API_KEY` を自動生成して Bearer 認証を有効化し、主 GPU 在庫切れ時は `fallback_gpus` へ自動フォールバックします。
- **高並列・低コスト推論（vLLM 最適化）**
  - Automatic Prefix Caching（`--enable-prefix-caching`）および FP8 KV キャッシュ（`--kv-cache-dtype fp8`）を標準適用し、モデル構成に応じて `max_model_len`（`40960` / `131072` / `32768`）、`max_num_seqs`（`128` / `32` / `24`）、Blackwell 向けネイティブ MTP 投機デコード（`--speculative-config '{"method":"mtp","num_speculative_tokens":2}'`）を最適化します。CLI の `--max-model-len` / `--max-num-seqs` による実行時上書きにも対応しています。
  - RunPod Network Volume（`/workspace/huggingface`）へ **事前量子化済み FP8 / NVFP4 チェックポイント** を永続化し、ディスク肥大化と起動時量子化ロスを排除します（コールドスタート目安：90〜180 秒）。
- **クラウド非依存の推論ランタイム**
  - `runtime/Dockerfile` と `runtime/entrypoint.sh` により、CLI 引数（`dockerArgs`）および環境変数ベースの両方で `vllm serve` を起動可能です。

## 対応モデル設定

全設定ファイルで `enable_prefix_caching: true`、`gpu_memory_utilization: 0.92` を共通適用しています（Qwen3.8 / llm-jp は `kv_cache_dtype: fp8` ＋ `ghcr.io/kewton/commandinfer-vllm:latest`、Qwen4 は Blackwell 専用 `kv_cache_dtype: nvfp4` ＋ Day-0 `vllm/vllm-openai:qwen4` を使用）。

| 設定ファイル | モデル（事前量子化） | VRAM / Disk 目安 | 推奨 GPU（フォールバック） | vLLM 主要設定 | 用途・特記事項 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `src/commandinfer/configs/qwen4-35b-a3b-fp8.yaml` | `Qwen/Qwen4-35B-A3B-FP8`（FP8 MoE 35B/3B active + 20B N-gram / `qwen4-35b-a3b-fp8`） | VRAM ~40GB / Disk ~60GB（+Host RAM ~20.5GB） | `NVIDIA RTX PRO 6000 Blackwell Server Edition` 96GB（`NVIDIA B200` のみ） | `max_model_len: 262144`, `kv_cache_dtype: nvfp4`, **MTP ON**（`num_speculative_tokens=3`）, `qwen4` パーサー | **SWE-bench・汎用コーディング・超長コンテキスト推奨**（24問 50.0% 解決・単体 194.8 tok/s・16並列 1,009.6 tok/s）。Host RAM >= 48–64GB・Blackwell 専用 |
| `src/commandinfer/configs/qwen3.8-27b-nvfp4.yaml` | `nvidia/Qwen3.8-27B-NVFP4`（NVFP4 / `qwen3.8-27b-nvfp4`） | 約 22GB | `NVIDIA RTX PRO 6000 Blackwell Server Edition` 96GB（`NVIDIA B200`） | `max_model_len: 40960`, `max_num_seqs: 128`, **MTP ON**（`num_speculative_tokens=2`） | Blackwell 向けの軽量・高並列構成（40〜120多重バッチ対応、`qwen3_coder` / `qwen3` パーサー指定済み） |
| `src/commandinfer/configs/qwen3.8-27b-nvfp4-131k.yaml` | `nvidia/Qwen3.8-27B-NVFP4`（NVFP4 / `qwen3.8-27b-nvfp4`） | 約 22GB | `NVIDIA RTX PRO 6000 Blackwell Server Edition` 96GB（`NVIDIA B200`） | `max_model_len: 131072`, `max_num_seqs: 32`, **MTP ON**（`num_speculative_tokens=2`） | **Musubi Pack・厳密スキーマワークフロー推奨**（65k budget + 32k 出力対応） |
| `src/commandinfer/configs/qwen3.8-27b.yaml` | `Qwen/Qwen3.8-27B-FP8`（FP8 / `qwen3.8-27b`） | 約 28GB | `NVIDIA RTX PRO 6000 Blackwell Server Edition` 96GB（`L40S` / `RTX 6000 Ada` / `RTX A6000`） | `max_model_len: 40960`, `max_num_seqs: 128` | 実装・コード生成・CLI 自律操作の FP8 基準構成（Ada / Ampere 世代へのフォールバック可、`qwen3_coder` / `qwen3` パーサー指定済み） |
| `src/commandinfer/configs/llm-jp-4.1-33b.yaml` | `InfiniCloud/llm-jp-4.1-33b-thinking-FP8-Dynamic`（FP8-Dynamic / `llm-jp-4.1-33b-thinking`） | 約 34GB | `NVIDIA L40S` 48GB（`RTX 6000 Ada` / `RTX A6000`） | `max_model_len: 32768`, `max_num_seqs: 24`, `trust_remote_code: true` | 日本語要件定義・仕様構造化（`llm-jp-vllm` による `llmjp4` 推論・ツール呼び出しパーサー指定済み） |

### モデル選定と `reasoning_effort` / 運用上の注意点

- **用途別の推奨モデル**:
  - **SWE-bench・汎用コーディング・超長コンテキスト（〜262k）**: `qwen4-35b-a3b-fp8`（SWE-bench Verified 24 問 16 並列で `12/24 (50.0%)` vs Qwen3.8 `8/24 (33.3%)`、解決 1 件あたり純粋バッチ単価 `$0.0485`）。
  - **Musubi Pack・厳密 JSON スキーマ準拠ワークフロー・50GB 以下の軽量ボリューム運用**: `qwen3.8-27b-nvfp4-131k`（22GB チェックポイント）。
- **モデル別の `reasoning_effort` 有効値（要注意）**:
  - **Qwen4 (`qwen4-35b-a3b-fp8`)**: `none` / `low` / `high` / `xhigh` のみ有効（`medium` や `off` を渡すと **HTTP 400** になります）。
  - **Qwen3.8 (`qwen3.8-27b*`)**: `low` / `medium` / `xhigh`。
- **Qwen4 固有のハードウェア・Watchdog 注意点**:
  - **Host RAM >= 48–64GB 必須**: FP8 重み（~39.7GB VRAM）に加え、~20.5GB の N-gram テーブルが Host RAM へオフロードされるため、Host RAM 不足のインスタンスでは OOM Kill されます。
  - **Blackwell 専用（`kv_cache_dtype: nvfp4`）**: `NVIDIA RTX PRO 6000 Blackwell` / `NVIDIA B200` 専用です（Hopper H100 等では起動失敗するため `fallback_gpus` は `NVIDIA B200` のみに限定しています）。
  - **Upstream イメージの Watchdog 制約**: `vllm/vllm-openai:qwen4` は mutable タグの Day-0 upstream イメージであり、`runtime/entrypoint.sh` 由来のコンテナ側 `MAX_RUNTIME_SECONDS` watchdog を含みません。CommandInfer 派生イメージ公開までは、クライアント側のタイマー／`atexit` Terminate による保護に依存します。

## ベンチマーク・E2E 評価ハイライト

- **実機スループット・コストベンチマーク**: [benchmarks/RESULTS.md](benchmarks/RESULTS.md)
  - **`nvidia/Qwen3.8-27B-NVFP4` + MTP ON（RTX PRO 6000 Blackwell 96GB, `$2.69/hr`, 33.8k 入力 / 7.0k 出力）**: **40 多重（スイートスポット）** で出力 **`1,587.1 tok/s`**（総 `9,258.8 tok/s`）、APC ヒット率 **`96.9%`**、完了タスク単価 **`$0.003296/task`**（MTP OFF 比 +40.7% 高速・-28.9% 低コスト）。低並列（5〜10 多重）では単体 **`84〜98.6 tok/s`**。
  - **NVFP4（MTP OFF）vs FP8**: 40〜100 多重全域で NVFP4 が +11〜19% 高速・最大 **120 多重**まで OOM ゼロ（`1,562.6 tok/s`, `$0.003347/task`、出力 100 万トークン換算 `$0.48`・入力込み）。
  - **Blackwell 96GB vs L40S 48GB（FP8）**: 40 多重以上で RTX PRO 6000 Blackwell が速度 **3.6 倍**・完了タスク単価 **31% 安価**（80〜100 多重では L40S の半額）。
- **CommandAgent v0.1.4 × NVFP4 + MTP ON E2E 評価（v2）**: [eval/evaluation_report_v2.md](eval/evaluation_report_v2.md)（計画: [eval/evaluation_plan_v2.md](eval/evaluation_plan_v2.md) / 初回 v1: [eval/evaluation_report.md](eval/evaluation_report.md)）
  - `stream = "on"`（SSE）＋ `classifier_disable_thinking = true` ＋ MTP ON 構成で `--model-probe` **12/12（100%）**・`malformed_tool_call_rate: 0%`・自己修復 **3/3 PASS（16.09s、v1 比 2.34 倍高速）**・>100 秒単一 SSE ターン（`125.6s / 138.2s`）の HTTP 524 突破・6 並列 **6/6 PASS（237 テスト全通過）** を実証（実消費額 `$1.29`・残存 Pod 0 台）。
- **Musubi Pack（131k 長コンテキスト 9 段パイプライン）E2E 評価**: [eval/evaluation_report_musubi.md](eval/evaluation_report_musubi.md)（計画: [eval/evaluation_plan_musubi.md](eval/evaluation_plan_musubi.md)）
  - `src/commandinfer/configs/qwen3.8-27b-nvfp4-131k.yaml` 相当（`--max-model-len 131072`, `--max-num-seqs 32`, MTP ON）にて全 9 本・計 210 リクエスト（入力 1,200 万 / 出力 42.8 万トークン）を **OOM・通信エラーゼロ**（最大 `240.5s` SSE ターン突破）で完走。
  - **APC ヒット率 `91.37%`**・**MTP 採択率 `76.52%`**、外部採点 PASS 率 **`66.7%`**（OpenRouter ベースライン `37.5%` 比 +29.2pt）、実消費額 `$1.66`。

## リポジトリ構成

```text
CommandInfer/
├── .github/
│   └── workflows/
│       └── build-runtime.yml           # GHCR 向け linux/amd64 ランタイムイメージ自動ビルド・公開
├── src/commandinfer/                   # 配布パッケージ本体（`uv build` で wheel / sdist を作成）
│   ├── cli.py                          # CLI エントリポイント（up / exec / batch / status / down / bench / config / provider）
│   ├── config.py                       # 設定 YAML の正規化・探索・単価表・秘密情報の伏字
│   ├── batch.py                        # ワーカープール並列バッチランナー（Docker 並列制御・自動掃除付き）
│   ├── vllm_proxy.py                   # 隔離用リバースプロキシ（標準ライブラリのみ・コンテナへ単体でマウント）
│   ├── package_proxy.py                # パッケージ取得を記録する中継（Harbor コンテナの任意設定向け）
│   ├── jobqueue/                       # ジョブキューの CLI・SQLite ストア・排他ロック・drain・宛先ポリシー・apply・入出力
│   ├── runners/                        # 実行ランナー（Docker 隔離、Harbor、イメージ、ローカルリポジトリ）
│   ├── adapters/                       # エージェントハーネスのアダプター（commandagent / generic）
│   ├── contracts/                      # result.json の契約と試行判定
│   ├── download_models.py              # Network Volume へのモデル事前ダウンロード（python -m commandinfer.download_models）
│   ├── providers/                      # クラウド別ライフサイクル制御（ComputeProvider 実装）
│   │   ├── base.py                     # ComputeProvider 共通インターフェース・YAML 設定ローダ・vLLM 引数ビルダー
│   │   ├── command.py                  # YAML 定義の `command` 実行環境（起動・状態確認・停止を外部コマンドに委譲）
│   │   ├── loader.py                   # 手元の Python ファイルの実行環境を読み込み・検査するローダー
│   │   ├── registry.py                 # プロバイダ登録・名前解決（--provider の選択先）
│   │   └── runpod.py                   # RunPod GraphQL API 実装（デッドマンズスイッチ付き）
│   ├── benchmarks/
│   │   └── eval_throughput.py          # 高並列スループット・APC ヒット率・コスト計測（commandinfer bench）
│   └── configs/                        # モデル別パラメータ定義（YAML・パッケージに同梱）
│       ├── qwen4-35b-a3b-fp8.yaml      # Qwen4-35B-A3B FP8 + MTP ON（Blackwell 専用 / 262k）
│       ├── qwen3.8-27b-nvfp4.yaml      # Qwen3.8-27B NVFP4 + MTP ON（Blackwell 96GB / 40k・128 並列）
│       ├── qwen3.8-27b-nvfp4-131k.yaml # Qwen3.8-27B NVFP4 + MTP ON（Blackwell 96GB / 131k・32 並列・Musubi Pack 向け）
│       ├── qwen3.8-27b.yaml            # Qwen3.8-27B FP8（Blackwell 96GB 推奨 / L40S 等へフォールバック）
│       └── llm-jp-4.1-33b.yaml         # llm-jp-4.1-33b-thinking FP8-Dynamic（L40S 48GB 推奨）
├── runtime/                            # クラウド非依存の推論エンジン起動定義
│   ├── Dockerfile                      # vLLM + hf_transfer + llm-jp-vllm プラグイン入り共通イメージ
│   └── entrypoint.sh                   # CLI 引数 / 環境変数から vllm serve を起動
├── benchmarks/                         # ベンチマークの実測記録（コードは src/commandinfer/benchmarks/）
│   ├── RESULTS.md                      # 実機 GPU（RTX PRO 6000 Blackwell / L40S）実測レポート
│   └── results/                        # 実測 JSON ログ
├── eval/                               # CommandAgent × CommandInfer E2E 結合・性能評価
│   ├── evaluation_plan.md              # v1 評価計画・合格基準
│   ├── evaluation_report.md            # v1 実機 E2E 評価レポート（CommandAgent v0.1.3）
│   ├── evaluation_plan_v2.md           # v2 評価計画（CommandAgent v0.1.4 + MTP ON）
│   ├── evaluation_report_v2.md         # v2 実機 E2E 評価レポート（12/12 PASS・>100s SSE 実証）
│   ├── evaluation_plan_musubi.md       # Musubi Pack 131k 評価計画
│   └── evaluation_report_musubi.md     # Musubi Pack 131k 実機 E2E 評価レポート
├── docs/
│   ├── commandagent-integration.md     # CommandAgent 連携ガイド
│   ├── design-zero-trust-queue.md      # ゼロトラスト・ジョブキューの設計
│   ├── providers.md                    # 実行環境の作り方（4 つの方法・費用の安全装置・契約テスト）
│   ├── swebench-evaluation.md          # SWE-bench 評価ガイド（Host vs Docker コンテナ実行モード）
│   └── terminal-bench-evaluation.md    # Terminal-Bench 評価ガイド（Harbor コンテナ実行）
├── examples/
│   ├── commandagent/config.toml        # CommandAgent 用 preset テンプレート
│   ├── cron/
│   │   └── README.md                   # Linux cron で queue drain を定期実行する手順
│   ├── launchd/
│   │   ├── com.commandinfer.drain.plist # macOS LaunchAgent のひな形
│   │   └── README.md                   # launchd での設定・停止・回収手順
│   └── providers/                      # YAML `command` プロバイダの雛形（example-cloud.yaml / .sh / README.md）
├── scripts/                            # 評価・開発用スクリプト（配布物には含めない）
│   ├── swebench_eval.py                # SWE-bench 評価パイプライン CLI（prepare / pull / score / compare / analyze / cleanup）
│   ├── swebench_analyze.py             # 反復 Run の分析（analyze: タスク別 k/N・対応比較・停止要因・隔離監査）
│   └── swebench_task_runner.py         # SWE-bench タスクランナー（Docker conda testbed / Host 両モード）
├── tests/                              # ユニットテスト
│   ├── test_batch.py
│   ├── test_providers.py
│   ├── test_runtime.py
│   ├── test_cli.py
│   ├── test_config.py                  # 設定の正規化・利用者上書き・rates.yaml・config コマンド
│   ├── conftest.py                     # 全テストを実際の利用者設定フォルダから隔離
│   ├── test_benchmarks.py
│   ├── test_download_models.py
│   ├── test_packaging.py               # wheel / sdist の中身とインストール後の動作確認
│   └── test_swebench.py
├── pyproject.toml
└── LICENSE
```

## セットアップ

Python 3.12 以上が必要です。パッケージをインストールすると `commandinfer` コマンドが利用できるようになります（`uv` 環境では `uv run commandinfer ...` でも実行できます）。

```bash
# 依存パッケージのインストール（uv の場合）
uv sync

# または pip の場合
pip install -e .
```

### PyPI からインストール

公開パッケージは `uv tool` または `pipx` で隔離環境にインストールできます。

```bash
uv tool install commandinfer
# または
pipx install commandinfer
```

### 環境変数

RunPod（既定プロバイダ `runpod`）を利用する場合は以下の環境変数を設定してください。

```bash
export RUNPOD_API_KEY="your-runpod-api-key"       # 必須: RunPod API キー
export RUNPOD_VOLUME_ID="<your-volume-id>"        # 任意: up / exec 時の --volume-id 既定値
export HF_TOKEN="your-huggingface-token"          # 任意: gated モデル利用時
```

### 設定フォルダと `rates.yaml`

同梱設定はパッケージ内にあるため、利用者は `COMMANDINFER_CONFIG_DIR`（未設定時は `~/.config/commandinfer/`）でモデル設定と GPU 単価表を上書きできます。

```text
~/.config/commandinfer/          # または $COMMANDINFER_CONFIG_DIR
├── configs/                     # モデル設定 YAML（同名なら同梱設定より優先）
├── providers/                   # command プロバイダ定義 (<name>.yaml)
├── destinations.yaml            # 承認済みの送り先（queue drain の data_policy 判定に使用）
├── concurrency.yaml             # 送り先・モデルごとの並列度（任意）
└── rates.yaml                   # GPU 単価表の上書き
```

- モデル設定の探索順は「`--config` に渡した実在パス → 利用者の `configs/` → 同梱設定」です。利用者側に同名ファイルがある場合は、内容が壊れていても同梱へ切り替えず終了コード 2 で停止します。
- `destinations.yaml` は `queue drain` が使う承認済みの送り先（`url`・`kind`・`locality`・`owner`・`route`・`admin_verified_local` など）の登録、`concurrency.yaml` は送り先・モデルごとの並列度の設定です。書き方は送り先が [examples/launchd/README.md](examples/launchd/README.md)、送り先と並列度（`concurrency.yaml`）が [docs/swebench-evaluation.md](docs/swebench-evaluation.md) の 6.4 節にあります。
- 読み込み元は `commandinfer config list` / `commandinfer config show <name>`、および `exec`・`batch` の標準エラー出力で確認できます（`batch` は `summary.json` の `config_source` にも記録します）。`config list` / `config show` はプロバイダの生成・コマンド実行・プロバイダモジュールの import を行わず、`env` の値・秘密らしいキー・`extra_args` の秘密オプション値は伏せて表示します。
- モデル設定 YAML は従来形式（`hardware`・`runtime`・`vllm`・`env` が最上位）と新形式の両方に対応します。新形式では `model`、`serving.vllm`（`image`・`port`・`health_check_path`・`startup_timeout_seconds`・vLLM 引数・`env`）、`providers.runpod`（`recommended_gpu`・`fallback_gpus`・`min_vram_gb`・`container_disk_gb`・`volume_mount_path`）に分けて書けます。新旧を混在させる場合、同じ項目に異なる値や型があると矛盾として終了コード 2 になります。

```yaml
model:
  id: "Qwen/Qwen3.8-27B-FP8"
  served_model_name: "qwen3.8-27b"
serving:
  vllm:
    image: "ghcr.io/kewton/commandinfer-vllm:latest"
    port: 8000
    health_check_path: "/v1/models"
    startup_timeout_seconds: 240
    max_model_len: 40960
    max_num_seqs: 128
    env:
      HF_HOME: "/workspace/huggingface"
providers:
  runpod:
    recommended_gpu: "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    fallback_gpus: ["NVIDIA L40S"]
```

`rates.yaml` はプロバイダ・クラウド種別・GPU ごとに時間単価（USD）を上書きします。

```yaml
runpod:
  SECURE:
    "NVIDIA RTX PRO 6000 Blackwell Server Edition": 2.69
    "NVIDIA L40S": 1.09
  COMMUNITY:
    "NVIDIA RTX PRO 6000 Blackwell Server Edition": 1.69
```

- GPU 名は RunPod の別名（`L40S` など）を正規化して扱い、同じ GPU の重複はエラーです。クラウド種別は `SECURE` / `COMMUNITY` のみ指定できます。単価は有限の正数でなければならず、`0`・負数・`NaN`/`Inf`・文字列・`bool` は読み込み時に終了コード 2 で拒否されます。
- 指定した GPU・クラウド種別の単価は `rates.yaml` を優先し、RunPod が返す `costPerHr` では上書きしません（RunPod の実単価の方が高ければ両方の値を標準エラーに警告します）。未指定の GPU は既定表へフォールバックします。
- **注意**: 実際の契約単価より低い値を `rates.yaml` に書くと、`--max-budget-usd` から計算される `MAX_RUNTIME_SECONDS` の上限が緩くなります。実請求額が予算を超えないよう、契約単価に合わせて設定してください。
- 単価が分からない GPU で `--max-budget-usd` を指定すると、起動前に終了コード 2 となり `rates.yaml` へ追加する方法を表示します。予算指定がない場合は起動前に単価不明を警告し、RunPod の `costPerHr` が得られればそれを使います（得られない間は費用を 0 と表示せず不明として扱います）。

### Network Volume へのモデル事前ダウンロード（60GB+ コールドスタート短縮）

コールドスタート時のモデルダウンロード時間を省くため、あらかじめ RunPod Network Volume を `/workspace` にマウントした Pod 内で、CommandInfer をインストールした環境から `python3 -m commandinfer.download_models`（パッケージ同梱の設定を使用）を 1 度実行し、`/workspace/huggingface` へ重みを永続化しておくことを推奨します（内部で `hf_transfer` を有効化して高速ダウンロードします）。

特に **`qwen4-35b-a3b-fp8`（ディスク約 60GB、`estimated_disk_gb: 65`）** は、Network Volume なし（`--no-volume`）だと毎回のバッチ起動で ~10 分（約 `$0.28–$0.35`）の再ダウンロードが発生します。反復バッチ運用では **100GB 以上** の RunPod Network Volume を RTX PRO 6000 Blackwell のデータセンターに作成し、**`--cloud-type SECURE`**（Community Cloud は Network Volume 非対応）＋ `--volume-id <vol_id>` で再利用することで、SWE-bench 24 問の総コストを `$0.86 → ~$0.60` 水準まで圧縮できます。

```bash
# Qwen4-35B-A3B-FP8（~60GB）を 100GB+ の SECURE Network Volume へ事前キャッシュ
python3 -m commandinfer.download_models --config qwen4-35b-a3b-fp8

# キャッシュ済み Volume をマウントして反復バッチ実行（SECURE Cloud 必須）
commandinfer batch \
  --config qwen4-35b-a3b-fp8 \
  --tasks tasks.jsonl \
  --concurrency 16 \
  --cloud-type SECURE \
  --volume-id <your-100gb-volume-id> \
  --output-dir ./batch_out \
  --resume

# その他モデルの事前ダウンロード・一括ダウンロード・ドライラン
python3 -m commandinfer.download_models --config qwen3.8-27b-nvfp4
python3 -m commandinfer.download_models --all
python3 -m commandinfer.download_models --config qwen4-35b-a3b-fp8 --dry-run
```

保存先ディレクトリを変更したい場合は `--hf-home <dir>`（または環境変数 `HF_HOME`、既定値 `/workspace/huggingface`）を指定してください。`commandinfer.download_models` は設定の `model.estimated_disk_gb`（未設定時は `estimated_vram_gb`）に対して空き容量を事前検証し、不足時に警告を出力します。

## 使い方

### CLI サブコマンド一覧

| サブコマンド | 概要 |
| :--- | :--- |
| `commandinfer exec` | オンデマンド起動 → `COMMANDINFER_*` 環境変数注入 → 任意コマンド実行 → 終了／中断時に必ず Terminate（`--reuse` / `--instance-id` で既存 Pod 再利用可、`--max-model-len` / `--max-num-seqs` 上書き対応） |
| `commandinfer batch` | JSONL タスク群を固定並列ワーカープール（`--concurrency` / `--docker-concurrency`）で連続実行し、予算ガード・サーキットブレーカー・`/metrics` 差分集計・Docker 残存コンテナ掃除・自動 Terminate を一括管理 |
| `commandinfer queue` | ローカルのジョブキューを操作（`add`・`import`・`list`・`show`・`logs`・`drain`・`apply`・`retry`・`cancel` など）。`drain` は Docker 隔離でジョブを実行し、検疫した差分を確認してから `apply` で適用 |
| `commandinfer up` | GPU Pod を起動し `/v1/models` の準備完了まで待機、ローカル状態ファイル（`.commandinfer/instances.json`）に記録（`--max-model-len` / `--max-num-seqs` 上書き対応） |
| `commandinfer status` | 追跡中 Pod の GPU 種別・推定累積コスト・OpenAI 互換 URL を表示 |
| `commandinfer down` | 指定した Pod（1 台のみ追跡中なら ID 省略可、または `--all` で全件）を永久 Terminate（Stop しない）して状態から削除 |
| `commandinfer bench` | `commandinfer.benchmarks.eval_throughput`（`src/commandinfer/benchmarks/eval_throughput.py`）による高並列スループット・APC ヒット率・コストベンチマークを実行 |
| `commandinfer config` | `config list` でモデル設定の読み込み元と上書き有無を表示、`config show <name>` で読み込み元と正規化後の内容（秘密情報は伏字）を表示 |
| `commandinfer provider check <name|path.py:Class> [--dry-run]` | `providers/<name>.yaml` の `command` / `python` プロバイダ定義、または `path.py:Class` の Python プロバイダを検査（誤りは終了コード 2）。`command` の `--dry-run` は差し込み後のコマンドを表示し、実行・通信はしない（`env` の値と秘密らしい引数は伏字）。`python` は読み込みとクラス検査のみで、`--dry-run` も同じ動作 |

実行環境はプロバイダ登録制（`src/commandinfer/providers/registry.py`）で、既定は `runpod` です。`up`・`exec`・`batch`・`status`・`down` は `--provider <name>` で実行環境を選択でき、`bench` は `eval_throughput.py` 側で同じく `--provider` を受け付けます（未知の名前は候補一覧つきで終了コード 2）。利用者の `providers/<name>.yaml` に書いた `command` / `python` プロバイダも `--provider <name>` で選べます（同名の組み込みプロバイダがある場合は組み込みが優先され、`command` 定義は `--provider command:<name>` で指定します。`command:<name>` は `command` 定義専用で、`python` 定義には使えず終了コード 2 になります）。手元の Python ファイルは `--provider ./my_provider.py:MyProvider` でも直接指定できます。4 つの拡張方法の選び方と手引きは [docs/providers.md](docs/providers.md) にあります。状態ファイルには各レコードの `provider` を保存し、`status` / `down` はレコードごとにそのプロバイダで処理します（`provider` を持たない旧形式のレコードは `runpod` として扱います）。`exec` / `batch` の実行中レコードにはコマンド名とプロセス番号を残し、そのプロセスが生きている間は ID 省略の `--reuse`・`down` と `down --all` の対象から外して対象外 ID を表示します（ID を明示した `down` は停止し、`status` は使用中と表示します）。

### ジョブキュー（`commandinfer queue`）で隔離実行する

夜間に積んだエージェントのジョブを、Docker 隔離されたコンテナで実行し、検疫した差分を
確認・検証してからリポジトリへ適用するためのローカルキューです。常駐デーモンは持たず、
`queue drain` は 1 回の実行で対象ジョブを処理して終了します。登録は `add`（または
`import`・`import-swebench`・`import-terminal-bench`）、結果の確認は `status`・`list`・
`show`、やり直しは `retry <job_id>`、適用は人が確認してから `apply` で行います。

- `repo` のジョブは、`commandagent`・`git`・`pytest` を入れたローカルイメージを用意し、
  `--image`（または `queue drain` の `--task-image`）で指定します（既定の
  `python:3.12-slim` には入っていません）。`repo` では `--agent-bin-host-path` は使えず、
  `.commandagent/config.toml` は `--base-ref` のコミットに含めます。詳細は
  [docs/commandagent-integration.md](docs/commandagent-integration.md) を参照してください。

```bash
# 1. ジョブを登録する（対象は repo / image / container）
commandinfer queue add --db "$QUEUE_DB" --repo "$REPO" \
  --image "$TASK_IMAGE" \
  --prompt "テストを実行して失敗箇所を修正してください" \
  --verify-cmd "pytest -q" --data-policy local_only

# 2. 既存のローカル推論サーバーに対して drain で実行する
#    （実際の推論サーバーと Docker、手元のイメージが必要）
commandinfer queue drain --db "$QUEUE_DB" --provider endpoint \
  --endpoint-url "http://127.0.0.1:8000/v1" \
  --destination-id local-inference \
  --served-model-name "$SERVED_MODEL_NAME" \
  --context-length 32768

# 3. 結果を確認し、差分を見てから適用する
commandinfer queue list --db "$QUEUE_DB" --status verified_ready
commandinfer queue show <job_id> --db "$QUEUE_DB" --diff
commandinfer queue apply <job_id> --db "$QUEUE_DB" --create-branch <branch-name>
```

- 対象は `repo`（`--repo`、`--base-ref` は既定 `HEAD`）、`image`（`--image`・`--workdir`）、
  `container`（Harbor タスク）の 3 種類です。`apply` でリポジトリへ適用できるのは `repo`
  のジョブだけです。
- `data_policy` は既定の `local_only`（`locality: local` かつ `admin_verified_local: true`
  の `direct` / `proxy` 宛先だけ）、`approved_endpoints`（`--approved-destination` で
  指定した宛先だけ、登録時に承認を固定）、`cloud_allowed`（承認した宛先、指定がなければ
  登録済みすべて）から選びます。送り先は `destinations.yaml` に登録します。
- `queue drain` が対応する provider は `endpoint` と `runpod` だけです。`endpoint` は
  起動済みサーバーへ接続だけし、`runpod` は 1 回の drain で Pod を起動して終了時に
  必ず Terminate します。`runpod` には `--max-runtime`・`--max-budget-usd` などの
  上限があります。定期実行は [examples/launchd/README.md](examples/launchd/README.md) と
  [examples/cron/README.md](examples/cron/README.md)、詳しい手順は
  [docs/commandagent-integration.md](docs/commandagent-integration.md)・
  [docs/swebench-evaluation.md](docs/swebench-evaluation.md)・
  [docs/terminal-bench-evaluation.md](docs/terminal-bench-evaluation.md) を参照してください。

### CLI ワンショット実行（`commandinfer exec`・推奨）

Pod 起動 → 接続用環境変数の自動注入 → 任意コマンド実行 → 終了／中断時の自動 Terminate → 推定コスト出力を 1 コマンドで完結できます。

```bash
# オンデマンド起動 → CommandAgent 実行 → 終了時に必ず Terminate
commandinfer exec --config qwen3.8-27b-nvfp4 --volume-id <your-volume-id> -- \
  commandagent --preset commandinfer-nvfp4 --doctor

# 長コンテキスト（131k）設定で Musubi Pack 等を実行
commandinfer exec --config qwen3.8-27b-nvfp4-131k --context-reserve 65536 -- \
  commandagent --preset commandinfer-nvfp4-131k --doctor

# 既存 YAML の vLLM パラメータを CLI から一時上書きして起動（COMMANDINFER_CONTEXT_BUDGET にも自動反映）
commandinfer exec --config qwen3.8-27b-nvfp4 --max-model-len 131072 --max-num-seqs 32 --context-reserve 65536 -- \
  commandagent --preset commandinfer --doctor

# すでに `commandinfer up` で起動済みの Pod を再利用（終了時に Terminate しない）
commandinfer exec --reuse -- env | grep COMMANDINFER_
```

子プロセスへ自動注入される環境変数（`RUNPOD_API_KEY` と `HF_TOKEN` は最小権限のため自動除去されます）：

| 環境変数 | 内容 |
| :--- | :--- |
| `COMMANDINFER_BASE_URL` | OpenAI 互換 `/v1` ベース URL |
| `COMMANDINFER_API_KEY` | Pod 起動ごとに自動生成された Bearer キー |
| `COMMANDINFER_MODEL` | `model.served_model_name`（未設定時は `model.id`） |
| `COMMANDINFER_CONTEXT_BUDGET` | 有効な `vllm.max_model_len - --context-reserve`（既定余白 `4096`、`--max-model-len` 上書き対応） |

### ワーカープール連続投入バッチ実行（`commandinfer batch`）

大規模評価（Musubi Pack・SWE-bench 等）や大量タスクを **固定並列数（既定 16 並列）** で途切れなく投入し、予算ガード・サーキットブレーカー・レジューム・vLLM `/metrics` 自動集計・確実な Terminate までを 1 コマンドで実行できます。

```bash
# tasks.jsonl の例（1 行 1 タスク、shell=False の argv 配列）
# {"id": "p1-r1", "cmd": ["commandagent", "--preset", "commandinfer-nvfp4-131k", "--prompt", "...", "--yes"], "cwd": "./work/p1-r1"}

# 16 並列ワーカープール実行（予算上限 $3.0・5 連続失敗で自動停止・完了済みスキップ対応）
commandinfer batch \
  --config qwen3.8-27b-nvfp4-131k \
  --tasks tasks.jsonl \
  --concurrency 16 \
  --task-timeout 2400 \
  --max-budget-usd 3.0 \
  --max-consecutive-errors 5 \
  --cloud-type SECURE \
  --output-dir ./batch_out \
  --resume

# Community Cloud（$1.69/hr）で単価最小化する場合（Network Volume 併用不可のため --no-volume を明示）
commandinfer batch \
  --config qwen3.8-27b-nvfp4-131k \
  --tasks tasks.jsonl \
  --concurrency 16 \
  --cloud community --no-volume \
  --max-budget-usd 2.0 \
  --output-dir ./batch_out_comm
```

主な機能と契約:
- **成果物（`--output-dir`）**: `results.jsonl`（排他ロック逐次追記）、`summary.json`（成否・停止理由・APC / MTP / プリエンプション回数・実効 TPS・推定単価）、`metrics_start.txt` / `metrics_end.txt`、`logs/<id>.stdout.log` / `<id>.stderr.log`。シークレットは一切出力されません。
- **環境変数保護**: `COMMANDINFER_*` を自動注入（タスク個別 `env` による上書き不可）、`RUNPOD_API_KEY` / `HF_TOKEN` は最終段で必ず除去。
- **再開（`--resume`）**: 既定（`--resume-mode success`）は `exit_code == 0` のタスクだけを飛ばします。終了コード 1 で終わったタスク（CommandAgent の反復上限など）も「完了」として飛ばすには `--resume-mode completed` を付けます（許可リストは `--resume-completed-exit-codes`、既定 `1`。`aborted`・`timeout`・`spawn_error` とそれ以外の終了コードは常に再実行）。各タスクは最後の記録で判断し、開始時に飛ばす件数と再実行する件数の内訳を表示します。
- **安全停止・ゼロ課金ガード**: `--resume` で残タスク 0 件なら Pod を起動せず即 `exit 0`。`--max-budget-usd` からクラウド種別別レートでコンテナ側 `MAX_RUNTIME_SECONDS` も自動キャップし、正常終了・SIGINT・予算到達・サーキットブレーカー発動のどの経路でも孫プロセスグループ回収後に Pod を Terminate します（`--reuse` / `--instance-id` 指定時は非 Terminate）。
- **Docker 実行モード（SWE-bench `conda testbed` 等）**: タスク定義に `"mode": "docker"` を指定し、`--docker-concurrency <N>` でローカル Docker の並列数を `--concurrency` と独立に制御できます。バッチ終了時には `COMMANDINFER_BATCH_ID` ラベルで残存コンテナを自動掃除し、`summary.json` に `docker_cleanup.unstopped_containers` を記録します。Host vs Docker の再現手順は [docs/swebench-evaluation.md](docs/swebench-evaluation.md) を参照してください。
- **終了コード**: `0`（全件成功または残 0 件）、`1`（タスク失敗・予算到達・サーキットブレーカー停止）、`2`（引数・スキーマ・`COMMUNITY`＋Volume 併用エラー）、`130`（SIGINT 中断）。

### 常駐 Pod の手動管理とベンチマーク（`up` / `status` / `down` / `bench`）

複数コマンドを連続実行したい場合や手動でエンドポイントを確認したい場合は、`up` / `status` / `down` を使用します。作業終了時は必ず `down` で Terminate してください。

```bash
# Pod 起動（GPU は設定ファイルの hardware.recommended_gpu を自動選択、--gpu / --max-model-len / --max-num-seqs で上書き可）
commandinfer up --config qwen3.8-27b-nvfp4-131k --volume-id <your-volume-id>

# 稼働中 Pod の状態・推定累積コスト確認
commandinfer status

# 既存エンドポイントに対して高並列ベンチマークを実行
commandinfer bench --base-url https://<pod-id>-8000.proxy.runpod.net/v1 \
  --api-key <vllm-api-key> --model qwen3.8-27b-nvfp4 --concurrency 40

# あるいはオンデマンド起動〜ベンチマーク〜自動 Terminate を一括実行
# （bench はパッケージ内の commandinfer.benchmarks.eval_throughput を呼ぶ。
#   python -m commandinfer.benchmarks.eval_throughput でも同じ引数で起動できる）
commandinfer bench --provision --config qwen3.8-27b-nvfp4 \
  --volume-id <your-volume-id> --concurrency 40

# 追跡中 Pod を永久 Terminate（複数ある場合は <pod-id> 指定または --all）
commandinfer down
```

## ローカル実行環境（Mac の oMLX・Ollama 向け `endpoint`）

起動済みの OpenAI 互換エンドポイントに「接続だけ」する `endpoint` 実行環境を利用できます。CommandInfer はサーバーの起動・停止・再起動を一切行いません（`up` / `down` / `status --provider endpoint` は管理外のため終了コード 2 で拒否されます）。

```bash
# 例: oMLX を起動（モデルディレクトリとポートは任意）
omlx serve --model-dir <models-dir> --port 8000

# 例: Ollama を起動（別途 ollama pull <model> 済み）
ollama serve

# 起動済みエンドポイントへ接続して exec / batch / bench を実行
commandinfer exec --provider endpoint \
  --endpoint-url http://127.0.0.1:8000/v1 \
  --served-model-name <served-model-name> \
  --context-length 32768 \
  -- commandagent --preset commandinfer --doctor

commandinfer batch --provider endpoint \
  --endpoint-url http://127.0.0.1:8000 \
  --served-model-name <served-model-name> \
  --context-length 32768 \
  --tasks tasks.jsonl --output-dir ./batch_out

commandinfer bench --provider endpoint \
  --endpoint-url http://127.0.0.1:8000/v1 \
  --served-model-name <served-model-name> --concurrency 4 --num-requests 4
```

- `--endpoint-url` は末尾が `/v1`・`/v1/`・なしのいずれでも `/v1/models` と `COMMANDINFER_BASE_URL` を正しく構成します。userinfo・クエリ・フラグメント・不正ポートは拒否し、平文 `http` は `127.0.0.1` / `localhost` / `::1` / `host.docker.internal` の完全一致に限定します。
- `--served-model-name` は `--config` 未明示時に必須です。接続時に `GET /v1/models` で存在を確認し、サーバー停止・認証失敗・モデル不在は分かりやすいメッセージと終了コード 1 で失敗します。
- 認証が要る場合は `--endpoint-api-key-env <VAR_NAME>` で環境変数名を指定します。鍵はその環境変数だけから読み、未設定・空文字なら終了コード 2、子プロセス環境からはその環境変数を除去します（親環境の `VLLM_API_KEY` は使いません）。
- `--concurrency` 未指定時の既定並列数は `endpoint` が 4、`runpod` が 16 です（実行環境の既定を超える指定には警告が出ます）。`--endpoint-api-key-env` と `--context-length` 以外のサーバー起動専用引数（`--vllm-api-key`・`--max-model-len`・`--max-num-seqs`・`--gpu`・`--idle-timeout`）は `endpoint` では終了コード 2 で拒否します。`--max-runtime` は既定値のため明示を見分けられず、`endpoint` では効きません。
- `batch` の `summary.json` と `exec` の標準エラー出力には `provider`・エンドポイント URL（鍵・userinfo なし）・`served_model_name` が残ります。`--max-budget-usd` を指定すると、接続先の外部請求は制御せず費用を `$0` として記録する旨の警告が出ます。連続失敗での停止（`--max-consecutive-errors`）は通常どおり効きます。
- `--isolate-network` では、接続先ホストが上記ローカル許可先に完全一致するときだけ上流ローカル HTTP 許可（`--allow-local-upstream` 相当）を自動で有効にし、上流は `--endpoint-url` のホストとポートに限定します。`169.254.169.254`・`192.168.1.10` などのプライベート IP や `127.0.0.1.evil.com` では自動有効化しません。

## YAML 定義の実行環境（`command` プロバイダ）

RunPod 以外のクラウドでも、起動・状態確認・停止のコマンドを `~/.config/commandinfer/providers/<name>.yaml` に書くだけで `up`・`exec`・`batch`・`status`・`down`・`bench --provision` の実行環境として使えます。待機・費用計算・予算上限・必ず停止すること・状態ファイルへの記録は CommandInfer が引き受けます。

```bash
# 定義を検査（誤りは終了コード 2）と差し込み後のコマンド表示（実行しない）
commandinfer provider check my-cloud --dry-run
commandinfer provider check my-cloud

export MY_CLOUD_TOKEN="..."        # 定義の secret_env
export MY_INFER_API_KEY="..."      # 定義の api_key_env で承認した推論用キー

commandinfer up --provider my-cloud --config qwen3.8-27b
commandinfer exec --provider my-cloud -- <command> [args...]
commandinfer batch --provider my-cloud --tasks tasks.jsonl --output-dir ./batch_out
commandinfer status
commandinfer down --all
```

雛形と定義リファレンスは [examples/providers/README.md](examples/providers/README.md) にあります。

- 定義名は `^[a-z0-9][a-z0-9_-]{0,63}$` の安全な識別子のみ許可し、`/`・`\`・`..`・NUL を含む名前は終了コード 2 で拒否します。拡張子は `.yaml` だけです。`kind` は省略時 `command`、それ以外の値・未知のキー・必須コマンドの欠け・許可されていない差し込み値・不正な `hourly_cost_usd` は実行前に終了コード 2 になります。
- `provision`・`status`・`terminate` は argv 配列（`shell=False`、新しいプロセスグループ、標準入力は閉じる）。差し込みは既知の `{name}` を明示的に置換するだけで、`str.format()` は使いません（`provision`: `{gpu_type}`・`{model_id}`・`{served_model_name}`・`{max_runtime_seconds}`・`{vllm_args_json}`、`status`/`terminate`: `{instance_id}`）。`{{name}}` は既知の名前のときだけリテラル `{name}` になり、JSON や `jq` の `{...}` などそれ以外の波かっこは変更しません。差し込んだ値の中は再置換しません。
- `provision` は標準出力の**最後の非空行**が JSON `{"instance_id", "endpoint_url", "hourly_cost_usd"?, "api_key_env"?}`、`status` は `{"status": "running" | "terminated" | ...}` を返します。生の標準出力・標準エラーや鍵の実値は表示・状態ファイル・dry-run・失敗出力に出しません。`timeout_seconds` は既定 `provision=600` / `status=60` / `terminate=120` 秒で、時間切れ・出力上限超過ではプロセスグループごと止めます。
- `provision` の正当な `instance_id`（空・制御文字・先頭 `-` は拒否）を取得した時点で回収責任を引き受け、`endpoint_url`（`endpoint` と同じ URL 規則: 平文 HTTP はローカル 4 ホストのみ、リモートは HTTPS）・単価・鍵の検証、記録フック、保存、準備待ちのどこで失敗しても停止確認へ進みます。ID 不明（応答喪失・中断 2 回など）のときは成功とせず、定義名と手動照合の案内を出し、起動コマンドを自動再送しません。`provision` 中の最初の Ctrl+C はスクリプトを殺さず残りの制限時間まで ID を待って停止確認し、2 回目で強制停止して ID 不明として扱います。
- `terminate` の後に必ず `status` を呼び、`terminated` / `not_found` だけを確認済みとします。`terminate` が非ゼロ終了しても直後の `status` が確認済みなら成功です。確認できるまで最大 3 回やり直し（待機間隔は既定数秒、テストから注入可能）、確認できなければインスタンス ID・定義名・手動削除手順を含むエラーを表示して終了コード 1 になり、状態ファイルにレコードを残します。
- 状態ファイルは同一ディレクトリの一時ファイルから `0600` で原子的に置き換え、別のロックファイルに `fcntl.flock` をかけます（待つのは最長 30 秒、ロック中に外部コマンドや通信は行いません）。壊れた状態ファイルは空とみなして上書きしません。記録を消して空になったらファイルも消します。状態ファイルに書けないことを起動前に確認し、`command` / `python` プロバイダは起動せず終了コード 2、RunPod の `exec` / `batch` は警告して継続、`up` は従来どおり失敗して停止します。`down` は全種類で、成功した ID を 1 件ごとに状態から消し、一部が失敗しても残りを続けて失敗分を残し終了コード 1 にします。
- 単価は定義の `hourly_cost_usd` だけから読み、`rates.yaml` は使いません（同じ名前の節があれば使われない旨を警告します）。未指定は「課金あり・単価不明」、明示した `0` だけが無償です。単価不明で `--max-budget-usd` を指定すると起動前に終了コード 2、予算指定がなければ警告して起動し `provision` が返した単価があれば使います。応答の単価が定義より高い、または課金の有無が変わる場合はジョブを送らず停止確認して失敗します（定義より低ければ費用見積もりは定義の単価のまま）。
- `secret_env` と定義の `api_key_env`（文字列または配列）で承認した推論用キーを、子プロセスとコンテナから常に除去します。`providers/` にある全定義の同じ変数も対象で、壊れた定義があれば名前を警告します。`provision` の応答が承認していない `api_key_env` を返したら停止確認して失敗とし、定義に 1 つだけあり応答になければそれを使います。指定した環境変数が未設定・空なら明確なエラーで失敗し、鍵の値は出力しません。`--vllm-api-key` は `command` プロバイダでは終了コード 2 で拒否します。制御コマンドには自定義の `secret_env` と `env` だけを渡し、`RUNPOD_API_KEY`・`HF_TOKEN` や他定義の秘密変数は渡しません。`up` の表示・状態ファイルには鍵の実値を残さず、参照名 `api_key_env` だけを記録して再利用時は環境変数から再解決します。
- 時間上限と無操作の停止は RunPod と同じく手元のタイマーでも行いますが、手元のプロセスが強制終了されると止まりません。`{max_runtime_seconds}` を起動スクリプトへ渡し、クラウド側の自動停止も設定してください。鍵がない隔離実行（`batch --isolate-network`）では親環境の `OPENAI_API_KEY` を代わりに使いません（`command` / `python` プロバイダのみ、RunPod は従来どおり）。

## Python ファイルの実行環境（`python` プロバイダ）と手引き

> **試験的な機能（experimental）です。** `python` プロバイダは、今後の版で動きが変わることがあります。

コマンド型では表現しきれない細かい制御は、手元の Python ファイルに `ComputeProvider` の子クラスを書いて実行環境にできます。

```bash
commandinfer provider check ./my_provider.py:MyProvider
commandinfer up --provider ./my_provider.py:MyProvider --config qwen3.8-27b
commandinfer exec --provider ./my_provider.py:MyProvider -- <command> [args...]
```

`$COMMANDINFER_CONFIG_DIR/providers/<name>.yaml` に `kind: python`（または `kind` 省略で `python:`）を置き、`python: {path, class}`（相対 `path` は YAML のあるディレクトリ基準）と `secret_env` を書いて `--provider <name>` で選ぶこともできます。利用者の Python コードを実行する直前に標準エラーへ `WARNING: executing user Python code from <パス> (class <クラス名>)` を 1 行出します。読み込み・検証の失敗は終了コード 2（例外の本文は出さない）で、`provider check` もトップレベルコードを実行します。状態ファイルに `.py:` の直接パスが入っていても、`--provider` で同じ正規化済みパスとクラス名を明示しないかぎり `status` / `down` / 再利用経路は自動で読み込みません（終了コード 2 と指定方法の案内）。事前登録済みの YAML 名は解決を許可し、その際も警告を出します。Python 型は `add_cli_arguments`・`validate_cli_args`・`managed_instance` を上書きできません。

4 つの拡張方法（接続・設定の上書き・コマンド型・Python ファイル）の選び方、費用の安全装置（例外時の停止・冪等な停止・`secret_env` / `secret_env_names()`・課金ありなら `managed_lifecycle=True`）、自分の実装に `commandinfer.providers.contract` の契約テストを当てる手順は [docs/providers.md](docs/providers.md) にまとめています。

### ローカル運用上の注意点

- **メモリの取り合い**: Apple Silicon の Unified Memory は推論サーバー（oMLX / Ollama）と Docker・エージェント・ブラウザ等で共有されます。Docker タスクやエージェントを併走させると競合しやすく、OOM や極端な速度低下を招きます。`--concurrency`（既定 4）を下げる、大きいモデルや長いコンテキストを避ける、`--docker-concurrency` で Docker 並列数を絞る、必要なら他のメモリ消費アプリを閉じてください。
- **モデル追加・差し替え後の oMLX 再起動**: oMLX のモデルディレクトリにモデルを追加・削除・差し替えたら、oMLX を再起動して `/v1/models` に反映させてから `--served-model-name` を更新してください。再起動しないと旧モデル一覧のまま接続確認に失敗します。
- **文脈長 (`--context-length`)**: エンドポイント側の実際の上限に合わせて `--context-length` を指定してください。`--context-length` を省略して `--config` も明示しない場合は、RunPod 用の `qwen3.8-27b` 設定を黙って使わず、警告を出して安全側の既定 `32768`（`--context-reserve` 4096 を引いて `COMMANDINFER_CONTEXT_BUDGET=28672`）を使います。`--config` を明示した場合は YAML の `vllm.max_model_len` を警告付きで使います。指定した `--context-length` と `--context-reserve`（`endpoint` では負の値を拒否）から `max(0, context_length - context_reserve)` を計算します。
- `--max-budget-usd` は接続先の外部請求（ローカルなら実質 0）を制御しません。費用 0 は CommandInfer が管理する起動費のみを表します。

## CommandAgent 連携

CommandAgent 側の `.commandagent/config.toml` 設定テンプレート（v0.1.4 の `stream = "on"`・`classifier_disable_thinking = true` および 131k 長コンテキスト preset 対応）と、`served_model_name` / `context_budget` / `chat_timeout_secs` / `COMMANDAGENT_COMPATIBLE_REASONING_REPLAY=1` / `--doctor` 疎通確認手順、および実機 E2E 評価結果は以下を参照してください。

- **連携ガイド**: [docs/commandagent-integration.md](docs/commandagent-integration.md)
- **preset テンプレート**: [examples/commandagent/config.toml](examples/commandagent/config.toml)
- **E2E 評価レポート（v2: CommandAgent v0.1.4 + MTP ON）**: [eval/evaluation_report_v2.md](eval/evaluation_report_v2.md)
- **E2E 評価レポート（Musubi Pack 131k）**: [eval/evaluation_report_musubi.md](eval/evaluation_report_musubi.md)
- **E2E 評価レポート（v1: CommandAgent v0.1.3）**: [eval/evaluation_report.md](eval/evaluation_report.md)

### Python からのオンデマンド起動・自動 Terminate

```python
from commandinfer.providers.runpod import RunPodProvider

provider = RunPodProvider(
    max_runtime_seconds=3600,   # 最大稼働時間（デッドマンズスイッチ）
    idle_timeout_seconds=600,   # アイドル自動終了（任意）
)

with provider.managed_instance(
    gpu_type="RTX PRO 6000 Blackwell",   # 例: L40S を使う場合は "L40S" / "qwen3.8-27b" 等を指定
    model_config="qwen3.8-27b-nvfp4",
    volume_id="<your-volume-id>",        # 省略可
    vllm_overrides={"max_model_len": 131072, "max_num_seqs": 32},  # 省略可
) as instance:
    print("OpenAI Base URL:", instance.openai_base_url)
    print("Bearer API Key:", instance.api_key)
    # ここで OpenAI 互換クライアント（base_url=instance.openai_base_url, api_key=instance.api_key）から呼び出す
    print("Estimated cost (USD):", provider.get_cost_estimate(instance.instance_id))
# ブロックを抜けると例外発生時も含め必ず Terminate されます
```

### 推論ランタイムイメージの利用・自前ビルド

通常は GitHub Actions（[.github/workflows/build-runtime.yml](.github/workflows/build-runtime.yml)）でビルド・公開されている公式イメージをそのまま利用できます（`src/commandinfer/configs/*.yaml` の既定値に設定済みです）。

- **公開イメージ**: `ghcr.io/kewton/commandinfer-vllm:latest`（`linux/amd64`、vLLM + `hf_transfer` + `llm-jp-vllm` プラグイン入り）

`runtime/Dockerfile` や `runtime/entrypoint.sh` をカスタマイズして自前ビルドする場合は、RunPod の GPU ホストが `linux/amd64` であるため、**Apple Silicon（ARM64）環境などからビルドする際は必ず `--platform linux/amd64` を指定**してください。

```bash
# linux/amd64 向けにビルドして自身のレジストリへプッシュ
docker build --platform linux/amd64 \
  -f runtime/Dockerfile \
  -t ghcr.io/<your-org-or-user>/commandinfer-vllm:latest .

docker push ghcr.io/<your-org-or-user>/commandinfer-vllm:latest
```

自前イメージを使用する場合は、対象となる `src/commandinfer/configs/*.yaml` の `runtime.image` をプッシュ先のイメージ名に差し替えてください。

```yaml
runtime:
  engine: "vllm"
  image: "ghcr.io/<your-org-or-user>/commandinfer-vllm:latest"
```

## テスト

CI（`.github/workflows/ci.yml`）と同じ手順です。

```bash
uv sync --locked
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync pytest -q tests
```

Docker を使う隔離 E2E テストは `COMMANDINFER_RUN_DOCKER_E2E=1` を設定したときだけ実行されます。

開発の進め方（AI エージェントによるチーム開発）は [`AGENTS.md`](AGENTS.md) と [`docs/dev/team-harness.md`](docs/dev/team-harness.md) を参照してください。

## ライセンス

[MIT License](LICENSE)
