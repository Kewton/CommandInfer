# CommandAgent × CommandInfer E2E 結合・性能評価計画

> **関連ドキュメント**: 実測結果レポートは [eval/evaluation_report.md](evaluation_report.md)、単体 GPU スループット・コストベンチマークは [benchmarks/RESULTS.md](../benchmarks/RESULTS.md) を参照してください。

## 1. 評価の目的

`CommandAgent`（`CommandAgent-develop` 最新ビルド・Issue #1103 `reasoning_replay` 対応）と `CommandInfer`（`nvidia/Qwen3.8-27B-NVFP4` / `NVIDIA RTX PRO 6000 Blackwell Server Edition`）を実際に連携させ、以下を実機で実証する。

1. **接続・セキュリティ契約**: `commandinfer exec` による `COMMANDINFER_*` 注入、`RUNPOD_API_KEY` / `HF_TOKEN` 除去、Bearer 認証、`commandagent --doctor` 疎通。
2. **思考ありモデルでの基礎エージェント性能**: `--model-probe`（固定 12 タスク）を `COMMANDAGENT_COMPATIBLE_REASONING_REPLAY=1`（ON / OFF）で A/B 比較し、Tool Calling・思考継続・Classifier（`CLASSIFIER_NUM_PREDICT_CAP=64`）の挙動を定量把握する。
3. **実践コーディング＆自己修復ループ**: Minimal Loop（`--prompt`）および StepPlan（`--plan-run --profile ...`）で、実コード生成→テスト実行→エラー修正→全テスト通過まで完走することを確認する。
4. **実ワークロードでの APC 効率と完了タスク単価**: エージェントのマルチターン／並列実行時における実測 APC ヒット率と **Cost per Completed Task（USD）** を算出する。

---

## 2. 評価環境とコスト見積もり

| 項目 | 構成 |
| :--- | :--- |
| **推論モデル** | `nvidia/Qwen3.8-27B-NVFP4`（`tg8ssv0gya` に格納済み、または在庫状況に応じ 45GB ローカルディスク） |
| **GPU** | `NVIDIA RTX PRO 6000 Blackwell Server Edition`（96GB, `$2.69/hr`, CUDA `13.2`） |
| **推論ランタイム** | `ghcr.io/kewton/commandinfer-vllm:latest`（`--max-model-len 40960`, `--max-num-seqs 128`, `--enable-prefix-caching`, `--kv-cache-dtype fp8`, `--tool-call-parser qwen3_coder`, `--reasoning-parser qwen3`） |
| **CommandAgent** | `CommandAgent-develop` から `cargo build --release` した最新バイナリ（`target/release/commandagent`） |
| **所要時間・費用目安** | **1 Pod で全フェーズを連続実行**: 約 **25〜35 分**（コールドスタート 1 回込み）、約 **`$1.1〜$1.6`** |

> [!IMPORTANT]
> コールドスタートロスを最小化するため、1 台の GPU Pod を起動して `commandinfer exec --reuse` で全フェーズを連続実行し、**評価完了直後に即 Terminate（`list-pods` で残存ゼロ確認）** する。

---

## 3. 評価フェーズ詳細

### Phase 0: 事前準備（ローカル・課金ゼロ）
1. `CommandAgent-develop` の最新バイナリをビルド（`cargo build --release` → `target/release/commandagent`）。
2. 評価用隔離ワークスペース（`/tmp/commandinfer_ca_eval`）を作成し、`.commandagent/config.toml` に NVFP4 用 preset を配置：
   - `[preset.commandinfer-nvfp4]`: `extends = "commandinfer"`, `model = "qwen3.8-27b-nvfp4"`, `context_budget = 32768`（思考トークン余白 8,192 確保）, `chat_timeout_secs = 600`
   - 必要に応じ Ollama ローカル Classifier 併用 preset も用意（Classifier 64-token 制限の切り分け用）
3. `EU-NL-1`（`tg8ssv0gya` あり）の在庫を確認し、Pod を起動（在庫切れ時は他 Secure DC + 45GB ローカルディスクへフォールバック）。
4. **メトリクス前後差分ルール（全 Phase 共通）**: 各 Phase / Task の開始前と終了後に vLLM の `/metrics`（`vllm:prefix_cache_hits_total`, `vllm:prefix_cache_queries_total`, `vllm:prompt_tokens_total`, `vllm:generation_tokens_total`）をスナップショット取得し、差分ベースで正確な APC ヒット率とトークン消費量を算出する。

### Phase 1: 契約＆疎通検証（約 2 分）
- `commandinfer exec --reuse -- env` を実行し、以下を確認：
  - `COMMANDINFER_BASE_URL` / `COMMANDINFER_API_KEY` / `COMMANDINFER_MODEL` / `COMMANDINFER_CONTEXT_BUDGET` が注入されていること
  - `RUNPOD_API_KEY` / `HF_TOKEN` が子プロセスに存在しないこと
- `commandinfer exec --reuse -- target/release/commandagent --preset commandinfer-nvfp4 --doctor` が正常終了することを確認。

### Phase 2: `--model-probe`（固定 12 タスク）A/B 比較（約 8〜10 分）
同一の GPU Pod に対して `--model-probe` を 2 回実行し、思考リプレイの効果を比較する。
※ Run A でシステムプロンプト等の APC キャッシュが温まった状態で Run B が走るため、主評価指標は **正答率・Tool Calling 成功率・消費トークン数・APC ヒット率** とし、レイテンシは参考値として扱う。

| 条件 | 設定 | 確認観点 |
| :--- | :--- | :--- |
| **Run A（思考リプレイ ON）** | `COMMANDAGENT_COMPATIBLE_REASONING_REPLAY=1` | 12 タスクの正答率、Tool Calling 成功率、APC ヒット率、Task 12（Classifier 64 tok 上限で `<think>` が本文を圧迫するか）の定量確認 |
| **Run B（思考リプレイ OFF）** | 未設定 | Run A との正答率・消費トークン数・APC ヒット率の差分 |

### Phase 3: 実践コーディングタスク E2E（約 12〜18 分）
1. **Task 3A（Minimal Loop `--prompt`・自己修復ループ検証）**
   - 意図的に 2〜3 個のバグを仕込んだ小規模 Python プロジェクト＋失敗する `pytest` を用意（専用ディレクトリ `/tmp/commandinfer_ca_eval/task3a`）。
   - `COMMANDAGENT_COMPATIBLE_REASONING_REPLAY=1` で `--prompt` 実行し、コード読解→編集→テスト実行→全テスト通過まで自律完走するかを検証。前後 `/metrics` 差分でマルチターン時の APC 維持を確認。
2. **Task 3B（StepPlan `--plan-run --profile python-cli`・新規生成検証）**
   - 専用ディレクトリ `/tmp/commandinfer_ca_eval/task3b` で `--profile python-cli` を明示指定（Classifier 64-token 制限を回避）し、「JSON 整形・キーソート・スキーマ検証 CLI をユニットテスト付きで作成する」タスクを `--plan-run` で実行。
   - 生成物の `pytest` 通過率、ターン数、総所要時間、前後 `/metrics` 差分の APC ヒット率・トークン数を記録。
3. **Task 3C（並列エージェントバッチ検証・6〜8 並列・ワークスペース完全分離）**
   - ワーカーごとに隔離ディレクトリ `/tmp/commandinfer_ca_eval/worker_{1..N}` を作成（ファイル編集や `.pytest_cache` の競合を防止）し、独立した小タスクを同時並列で `commandagent --prompt` 起動。
   - 実測の所要時間・APC ヒット率・実測単価に加え、**1 タスクあたりの平均入力トークン・平均出力トークン・平均ターン数** を記録し、NVFP4 100〜120 多重実測データ（`1,562.6 tok/s`, `$0.48 / 1M 出力トークン`）と掛け合わせた **本番高並列時の換算タスク単価** も算出する。

### Phase 4: クリーンアップ＆レポート化（約 1 分）
1. GPU Pod を即 Terminate（`delete-pod` → `list-pods` で残存 Pod ゼロを read-back 確認、`get-balance` で実消費額確認）。
2. 全結果（`--model-probe` 12 タスク A/B 表、Task 3A/3B/3C 成功率・所要時間・APC・完了タスク単価、発見した課題と推奨設定）を `eval/evaluation_report.md` へ記録する。

---

## 4. 評価指標と合格基準（Success Criteria）

以下の全項目について、[eval/evaluation_report.md](evaluation_report.md) のサマリー表と 1 対 1 で照合する。

| 項目 | 合格基準 |
| :--- | :--- |
| **契約・セキュリティ（Phase 1）** | `COMMANDINFER_*` 4 変数注入、`RUNPOD_API_KEY` / `HF_TOKEN` 非露出、`--doctor` 成功 |
| **Model Probe（Phase 2・12 タスク）** | Tool Calling 含む主要タスクの通過率を計測（Task 12 Classifier の 64 tok 制約有無を明確化） |
| **実践タスク 3A（Minimal Loop）** | 自己修復後の `pytest` が 100% パス、マルチターン APC を実測 |
| **実践タスク 3B（StepPlan `--plan-run`）** | 新規生成後の `pytest` が 100% パス |
| **並列バッチ 3C（隔離ワーカー並列）** | 全並列タスク完走、実測 APC および完了タスク単価（USD）を算出 |
| **コスト効率（全体）** | 全評価を通じて消費 `$2.0` 以内、完了タスク単価（USD）を実測算出（[benchmarks/RESULTS.md](../benchmarks/RESULTS.md) の高並列実測値による本番換算単価も含む） |
| **終了後クリーンアップ（Phase 4）** | 終了後 Pod 残存ゼロ（`delete-pod` 後の `list-pods` read-back 確認） |
