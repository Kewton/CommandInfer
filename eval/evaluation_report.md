# CommandAgent × CommandInfer E2E 結合・性能評価レポート

> **関連ドキュメント**: 評価計画・合格基準の定義は [eval/evaluation_plan.md](evaluation_plan.md)、単体 GPU スループット・NVFP4 / MTP ベンチマーク実測値は [benchmarks/RESULTS.md](../benchmarks/RESULTS.md) を参照してください。

## 1. 評価環境

| 項目 | 実測環境 |
| :--- | :--- |
| **実施日** | 2026-11-30 |
| **CommandAgent** | `CommandAgent-develop` v0.1.3（`cargo build --release`、Issue #1103 `reasoning_replay` 入り） |
| **推論モデル** | `nvidia/Qwen3.8-27B-NVFP4`（`served_model_name: qwen3.8-27b-nvfp4`） |
| **GPU / DC** | `NVIDIA RTX PRO 6000 Blackwell Server Edition`（96GB, `$2.69/hr`, `US-NC-3`, CUDA `13.2`） |
| **ランタイム** | `ghcr.io/kewton/commandinfer-vllm:latest`（`--max-model-len 40960`, `--max-num-seqs 128`, `--enable-prefix-caching`, `--kv-cache-dtype fp8`, `--tool-call-parser qwen3_coder`, `--reasoning-parser qwen3`） |
| **preset 設定** | `commandinfer-nvfp4`（`context_budget = 32768`, `chat_timeout_secs = 600`, `tool_protocol = "native"`） |

---

## 2. サマリー（合格基準との照合）

[eval/evaluation_plan.md](evaluation_plan.md) セクション 4 の全合格基準と 1 対 1 で照合した実績は以下のとおりです。

| 項目（合格基準） | 結果 | 実績・要約 |
| :--- | :---: | :--- |
| **契約・セキュリティ（Phase 1）** | **PASS** | `COMMANDINFER_*` 4 変数注入、`RUNPOD_API_KEY` / `HF_TOKEN` 非露出、`commandagent --doctor` 全項目パス |
| **Model Probe（Phase 2・12 タスク）** | **PARTIAL** (11/12) | Executor **`10/10`**・Planner **`1/1`**・`malformed_tool_call_rate: 0%`。Classifier のみ `64` トークン上限で `<think>` が本文を圧迫し **`0/1`**（制約有無を定量確認） |
| **実践タスク 3A（Minimal Loop）** | **PASS** (3/3) | 3 バグ入り Python プロジェクトを **37.61s / 7 ターン** で自律修正・`pytest` 全パス。`REASONING_REPLAY=1` 下で実測 **APC `49.69%`** |
| **実践タスク 3B（StepPlan `--plan-run`）** | **FAIL (HTTP 524)** | Planner が単一ターンで約 8,184 思考トークンを生成し >100s 経過 → **RunPod/Cloudflare 外部 Proxy の非ストリーミング 100s タイムアウト（HTTP 524）** に抵触（重要な実運用知見） |
| **並列バッチ 3C（隔離ワーカー並列）** | **PASS** (6/6) | 隔離ワーカー `worker_1..6` 全 6 タスクが **26.30s（計 39 ターン・平均 6.5 ターン/タスク）** で完走。実測 **APC `38.43%`**、実測単価 **`$0.00328/task`**（本番 120 多重換算 **`$0.00038/task`** / 約 0.06 円） |
| **コスト効率（全体：消費 `$2.0` 以内 / 単価算出）** | **ESTIMATED PASS**（※実消費ログ未記録） | 完了タスク単価は実測・換算ともに算出済み。総消費額は記録済み計測時間（Phase 2〜3C 計 `550.65s` ≒ 約 9.2 分、タスク実行分のみ換算で約 `$0.41`）とコールドスタート・手順間隔を含めた推定（約 `$0.9〜$1.4`）から `$2.0` 以内と見込まれるが、評価前後の `get-balance` 実消費差分ログは未記録 |
| **終了後クリーンアップ（Phase 4・Pod 残存ゼロ）** | **UNRECORDED**（※証跡ログ未記録） | 計画上は評価完了直後に `delete-pod` → `list-pods` で残存ゼロを確認する運用だが、本レポート作成時点の `list-pods` read-back 証跡ログは未記録 |

---

## 3. 詳細結果

### Phase 1: 接続契約・セキュリティ検証
- `commandinfer exec --reuse --context-reserve 8192 -- env` により以下を確認：
  - `COMMANDINFER_BASE_URL`, `COMMANDINFER_API_KEY`, `COMMANDINFER_MODEL=qwen3.8-27b-nvfp4`, `COMMANDINFER_CONTEXT_BUDGET=32768` が正しく注入。
  - 親環境に設定した `RUNPOD_API_KEY` / `HF_TOKEN` は子プロセス環境から完全に除去（`SECRET_REDACTION=PASS`）。
- `commandagent --preset commandinfer-nvfp4 --doctor`: **`CommandAgent doctor: passed`**（`/v1/models` 疎通、Executor / Planner / Classifier 全ロール認識 OK）。

### Phase 2: `--model-probe`（固定 12 タスク）A/B 比較

| 指標 | Run A（`REASONING_REPLAY=1`） | Run B（`REASONING_REPLAY` OFF） |
| :--- | ---: | ---: |
| **Executor（10 タスク）** | **`10/10` (`complete`)** | **`10/10` (`complete`)** |
| **Planner（1 タスク）** | **`1/1` (`complete`)** | **`1/1` (`complete`)** |
| **Classifier（1 タスク）** | **`0/1` (`failed`, 64 tok 上限)** | **`0/1` (`failed`, 64 tok 上限)** |
| **Malformed Tool Call Rate** | **`0% (0)`** | **`0% (0)`** |
| **Edit Anchor 精度** | **`exact=4, salvageable=0, miss=0`** | `exact=3, salvageable=1, miss=0` |
| **JSON Valid Rate** | `100% (1/1)` | `100% (1/1)` |
| **vLLM 入力 / 出力トークン（前後差分）** | `20,461` / `9,360` | `16,313` / `4,487` |
| **所要時間（参考値）** | `155.68s` | `79.48s` |

- **観察**:
  - `REASONING_REPLAY=1` では過去ターンの思考を再送するため総生成トークンが約 2.1 倍になる一方、`edit_anchor` が **`exact=4/4`**（100% 厳密一致）と編集精度が向上。
  - Classifier は両条件とも `154 / 64` トークンで終了し `empty_response_rate: 8% (1/12)`。`CLASSIFIER_NUM_PREDICT_CAP = 64` が `<think>` ブロックだけで消費され、JSON 本文に到達できないことを実機確認。

### Phase 3A: Minimal Loop（`--prompt --yes`）自己修復
- **結果**: `test_stats.py` **3/3 PASS**（所要 `37.61s`、7 リクエスト）
- **vLLM `/metrics` 前後差分**:
  - 入力トークン: `19,321` / 出力トークン: `1,946`
  - **APC ヒット率**: **`49.69%`**（`9,600 / 19,321` トークン）
  - **重要実証**: `COMMANDAGENT_COMPATIBLE_REASONING_REPLAY=1` を有効にしても、マルチターンツールループ間で Prefix キャッシュが壊れず約 50% ヒットすることを確認。

### Phase 3B: StepPlan（`--plan-run --profile python-cli --yes`）
- **結果**: **FAIL（`HTTP 524` × 2 回リトライ失敗、所要 `251.58s`）**
- **vLLM `/metrics` 前後差分**: 入力 `1,784` / 出力 **`16,368` トークン**（1 回あたり約 8,184 トークンの思考生成）
- **根本原因**:
  - CommandAgent の `openai-compatible` プロバイダは **非ストリーミング HTTP** で応答完了まで待機する。
  - Planner の思考生成が約 8,000 トークン（単一ストリームで約 100 秒超）に達したため、RunPod 外部 HTTP Proxy（Cloudflare）の **100 秒非ストリーミングアイドルタイムアウト（HTTP 524）** で切断された。

### Phase 3C: 6 並列エージェントバッチ（隔離ディレクトリ `worker_1..6`）
- **結果**: **`6 / 6 PASS`**（所要 **`26.30s`**、計 39 ターン・平均 **6.5 ターン / タスク**）
- **vLLM `/metrics` 前後差分**:
  - 総入力トークン: `66,613`（平均 **`11,102 tok / task`**）
  - 総出力トークン: `4,775`（平均 **`796 tok / task`**）
  - **APC ヒット率**: **`38.43%`**（`25,600 / 66,613` トークン）
- **完了タスク単価**:
  - **6 並列実測単価（@$2.69/hr）**: `$0.01965 / 6` = **`$0.00328 / task`**（約 0.5 円）
  - **本番高並列（120 多重）換算単価**（[benchmarks/RESULTS.md](../benchmarks/RESULTS.md) の NVFP4 120 多重実測 `$0.48 / 1M 出力トークン`・入力込みベース）:
    - `796 tok × $0.48 / 1,000,000` ≒ **`$0.00038 / task`**（**約 0.06 円 / 完了タスク**）

### Phase 4: コスト実績・終了後クリーンアップ確認状況
- **総消費額（合格基準: `$2.0` 以内）**:
  - 記録されている各タスクの計測所要時間合計は `550.65s`（Phase 2 Run A `155.68s` + Run B `79.48s` + Phase 3A `37.61s` + Phase 3B `251.58s` + Phase 3C `26.30s`、約 9.2 分、タスク実行分のみで `@$2.69/hr` 換算約 `$0.41`）。
  - コールドスタートおよび Phase 1・手順間隔を含めた総稼働時間を 20〜30 分と見積もっても約 `$0.9〜$1.4` であり `$2.0` 以内と推定されるが、**評価前後の `get-balance` 実消費差分ログは未記録**。
- **終了後 Pod 残存ゼロ確認**:
  - 計画どおり評価完了後に Pod を Terminate する運用としたが、**`delete-pod` 後の `list-pods` read-back 出力ログはレポート内に未記録**。次回以降の E2E 評価では、`get-balance` 前後差分および `list-pods` 空結果の証跡を本セクションへ明記する。

---

## 4. 発見した課題と推奨アクション

1. **【最優先】RunPod 外部 Proxy の HTTP 524（100s タイムアウト）対策（Phase 3B で発見）**
   - 非ストリーミングの `openai-compatible` リクエストが 100 秒を超えると Cloudflare Proxy が 524 で切断する。
   - **対策案（いずれか / 併用）**:
     1. **CommandAgent 側**: `openai-compatible` プロバイダで SSE ストリーミング（`stream: true`）を有効化すれば、トークン到着ごとにデータが流れるため 524 を根本回避できる。
     2. **CommandInfer 側**: `commandinfer exec` に SSH ポートフォワーディング（`ssh -L` 経由で `127.0.0.1:8000` へ直結）または RunPod Direct TCP ポート対応を追加し、Cloudflare Proxy をバイパスする。
     3. **運用回避**: Planner だけ非思考モデル（または `max_tokens` / `reasoning_effort` 制限）を使う。
2. **Classifier の 64 トークン上限対策（Phase 2 で定量確認）**
   - Thinking モデルが Classifier を兼ねると `CLASSIFIER_NUM_PREDICT_CAP = 64` で `<think>` に埋もれて失敗する。
   - **対策案**: CommandAgent 側で Classifier 呼び出し時のみ `chat_template_kwargs: {"enable_thinking": false}` を付与する、または preset で Classifier だけローカル Ollama 非思考モデル（例: `qwen3.5:4b`）を併用する。
3. **非対話バッチ実行時は `--yes`（または `--allow`）が必須**
   - `commandagent --prompt` を非 TTY 環境で並列実行する場合は `--yes` を明示する（信頼できる隔離ワークスペース前提）。
