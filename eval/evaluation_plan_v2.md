# CommandAgent v0.1.4 × CommandInfer（NVFP4 + MTP ON）E2E 結合・性能評価計画（v2）

> **関連ドキュメント**:
> - 本評価の実測結果レポート: [eval/evaluation_report_v2.md](evaluation_report_v2.md)
> - 前回（v1: 2026-11-30, CommandAgent v0.1.3 / MTP OFF）の評価計画・レポート: [eval/evaluation_plan.md](evaluation_plan.md) / [eval/evaluation_report.md](evaluation_report.md)
> - 単体 GPU スループット・NVFP4 / MTP ベンチマーク実測値: [benchmarks/RESULTS.md](../benchmarks/RESULTS.md)
> - CommandAgent 連携ガイド: [docs/commandagent-integration.md](../docs/commandagent-integration.md)

## 1. 評価の目的と v1 からの変更点

前回（v1: 2026-11-30）の E2E 結合評価で特定した 2 大課題（RunPod/Cloudflare 外部 Proxy の HTTP 524 タイムアウト、Thinking モデル × Classifier の 64 トークン上限失敗）に対する修正が、`CommandAgent` **v0.1.4**（`CommandAgent-develop` commit `c9ebc2cf`）に実装された。さらに `CommandInfer` 側でも `configs/qwen3.8-27b-nvfp4.yaml` に **MTP（Multi-Token Prediction, `num_speculative_tokens=2`）** が既定有効化されている。

本評価（v2）では、最新ビルド同士を実機 GPU Pod 上で連携させ、以下 5 点を定量実証する。

| 検証テーマ | v1（2026-11-30）の結果 | v2（今回）の検証対象・仮説 |
| :--- | :--- | :--- |
| **1. SSE ストリーミング（Issue #1142 / PR #1155）** | 非ストリーミング待機が 100s を超え、StepPlan（Phase 3B）が **HTTP 524 で FAIL** | `stream = "on"` 有効化により、長考ターンでも RunPod/Cloudflare 外部 Proxy の HTTP 524 を回避して StepPlan を完走できること。`COMMANDAGENT_COMPATIBLE_REASONING_REPLAY=1` との併用も正常動作すること |
| **2. Classifier 非思考化（Issue #1143 / PR #1154）** | `--model-probe` Task 12 が 64 tok 上限で `<think>` に埋もれ **`0/1` FAIL**（計 11/12） | `classifier_disable_thinking = true`（`chat_template_kwargs: {"enable_thinking": false}`）により、Task 12 が **`1/1` PASS（計 12/12 完全制覇）** し、`--plan-run` での `--profile` 省略自動判定も機能すること |
| **3. NVFP4 + MTP ON の実エージェント効果** | MTP OFF（単体生成が相対的に低速） | `configs/qwen3.8-27b-nvfp4.yaml` 既定の MTP ON（`num_speculative_tokens=2`）により、Tool Calling / Edit Anchor / JSON 精度を維持したまま、ターン所要時間・バッチ所要時間・完了タスク単価が改善すること |
| **4. 接続・セキュリティ契約の回帰確認** | PASS | v0.1.4 の新 preset キー（`stream = "on"`, `classifier_disable_thinking = true`）を含め、`commandinfer exec` 環境変数注入・秘密情報除去・`--doctor` が全項目 PASS すること |
| **5. コスト実績・クリーンアップ証跡の厳密記録** | `get-balance` 差分・`list-pods` 証跡が未記録 | 評価前後の `get-balance` 実消費差分（`$2.0` 以内）および `delete-pod` 後の `list-pods` 残存ゼロ read-back 証跡を必ずレポートに記録すること |

---

## 2. 評価環境・ライブ在庫確認結果・コスト見積もり

### 2.1. ソフトウェア構成

| 項目 | 構成 |
| :--- | :--- |
| **CommandAgent** | `CommandAgent-develop` **v0.1.4**（`develop` `c9ebc2cf`、PR #1154 `classifier_disable_thinking`・PR #1155 SSE `stream = "on"` 入り）を `cargo build --release` で再ビルド |
| **CommandInfer** | `main` (`2d97c14`)、`configs/qwen3.8-27b-nvfp4.yaml`（`nvidia/Qwen3.8-27B-NVFP4` / `served_model_name: qwen3.8-27b-nvfp4` / **MTP ON** `{"method":"mtp","num_speculative_tokens":2}`） |
| **推論ランタイム** | `ghcr.io/kewton/commandinfer-vllm:latest`（`--max-model-len 40960`, `--max-num-seqs 128`, `--enable-prefix-caching`, `--kv-cache-dtype fp8`, `--tool-call-parser qwen3_coder`, `--reasoning-parser qwen3`, `--speculative-config '{"method":"mtp","num_speculative_tokens":2}'`） |

### 2.2. RunPod 環境確認結果（2026-12-01 時点ライブ読み取り）

- **アカウント残高（`get-balance`）**: **`$15.86`**（`PREPAID`）
- **稼働中 Pod（`list-pods`）**: **0 台**
- **既存 Network Volume（`list-network-volumes`）**: `commandinfer-models`（ID: `tg8ssv0gya`, `EU-NL-1`, 50GB, `STANDARD`、`nvidia/Qwen3.8-27B-NVFP4` 格納済み）
- **GPU 在庫と選定優先順位（`get-capacity` / `get-data-center` `EU-NL-1` より）**:
  1. **第 1 候補**: `NVIDIA RTX PRO 6000 Blackwell Server Edition`（96GB, Secure `$2.69/hr`, CUDA `13.2`）
     - 2026-12-01 12:05 時点は Secure Cloud 全体で `unavailable`（`EU-NL-1` は `B300` と `L40S` のみ）。実行直前に在庫復活していれば最優先（`EU-NL-1` なら `tg8ssv0gya` マウントでコールドスタート最短）。
  2. **第 2 候補（現時点で利用可能・最有力）**: **`NVIDIA RTX PRO 6000 Blackwell Workstation Edition`**（96GB, Secure **`$2.79/hr`**, CUDA `13.2`, 在庫 `Low`）
     - Server Edition と同等の 96GB Blackwell VRAM を持ち、同一 vLLM 設定（`--max-num-seqs 128`, `--max-model-len 40960`, MTP ON）がそのまま動作。`containerDiskInGb: 45` + `HF_XET_HIGH_PERFORMANCE=1` で NVFP4 重み（約 21GB）をダウンロード（目安 30〜90 秒）。
  3. **第 3 候補（低コスト代替）**: `NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb`（48GB, Secure **`$1.39/hr`**, CUDA `13.2`, 在庫 `Low`）
     - 第 1・第 2 候補がいずれも確保できない場合のフォールバック（48GB 枠のため `--max-num-seqs 32` 程度へ調整して実施）。

### 2.3. 所要時間・コスト見積もり

- **1 Pod で全フェーズを連続実行**: 約 **20〜30 分**（コールドスタート 1 回込み）
- **費用目安**:
  - `RTX PRO 6000 Blackwell Workstation Edition`（`$2.79/hr`）利用時: **約 `$0.95〜$1.40`**（合格基準 `$2.0` 以内）
  - `RTX PRO 6000 Blackwell Server Edition`（`$2.69/hr`）利用時: **約 `$0.90〜$1.35`**

> [!IMPORTANT]
> コールドスタートと課金を最小化するため、1 台の GPU Pod を起動して `commandinfer exec --reuse` で全フェーズを連続実行し、**評価完了直後に即 Terminate（`list-pods` で残存ゼロを read-back 確認）** する。

---

## 3. 評価フェーズ詳細

### Phase 0: 事前準備（ローカル・課金ゼロ）

1. **CommandAgent v0.1.4 ビルド**:
   - `/Users/maenokota/share/work/commandmate_repos/CommandAgent-develop` で `cargo build --release` を実行し、`target/release/commandagent --version` が `0.1.4` であることを確認する（既存の release バイナリは 2026-11-30 時点の v0.1.3 のため再ビルド必須）。
2. **隔離ワークスペース・v0.1.4 対応 preset 準備**:
   - `/tmp/commandinfer_ca_eval_v2` を作成し、`.commandagent/config.toml` に以下を配置する：
     ```toml
     [preset.commandinfer]
     provider = "openai-compatible"
     base_url = "${COMMANDINFER_BASE_URL}"
     api_key_env = "COMMANDINFER_API_KEY"
     model = "${COMMANDINFER_MODEL}"
     context_budget = "${COMMANDINFER_CONTEXT_BUDGET}"
     api = "chat_completions"
     tool_protocol = "native"
     chat_timeout_secs = 600
     stream = "on"
     classifier_disable_thinking = true

     [preset.commandinfer-nvfp4-v2]
     extends = "commandinfer"
     model = "qwen3.8-27b-nvfp4"
     context_budget = 32768
     chat_timeout_secs = 600
     stream = "on"
     classifier_disable_thinking = true
     ```
3. **ベースライン証跡取得・Pod 起動**:
   - 起動直前に `get-balance` で **開始前残高** を記録する。
   - GPU 在庫を再確認し、セクション 2.2 の優先順位に従って `configs/qwen3.8-27b-nvfp4.yaml`（MTP ON）で Pod を 1 台起動、`.commandinfer/instances.json` へ接続情報を登録する。
4. **全 Phase 共通のメトリクス・イベント採取ルール**:
   - 各 Phase / Task の前後で vLLM `/metrics` から以下をスナップショット取得し、差分ベースで算出する：
     - `vllm:prefix_cache_hits_total` / `vllm:prefix_cache_queries_total`（APC ヒット率）
     - `vllm:prompt_tokens_total` / `vllm:generation_tokens_total`（入力・出力トークン数）
     - `vllm:spec_decode_num_accepted_tokens_total` / `vllm:spec_decode_num_draft_tokens_total`（MTP 採択率）
   - 各コマンド実行時に `COMMANDAGENT_EVAL_EVENTS=/tmp/commandinfer_ca_eval_v2/events_<phase>.jsonl` を指定し、`classifier_thinking_disabled`, `reasoning_replay_blocks`, `provider_turn_duration`, `provider_finish_reason` 等のイベント証跡を検証する。

---

### Phase 1: 接続契約・v0.1.4 設定・`--doctor` 疎通検証（約 2 分）

1. `commandinfer exec --reuse --context-reserve 8192 -- env` を実行し、以下を確認：
   - `COMMANDINFER_BASE_URL`, `COMMANDINFER_API_KEY`, `COMMANDINFER_MODEL=qwen3.8-27b-nvfp4`, `COMMANDINFER_CONTEXT_BUDGET=32768` が注入されていること。
   - `RUNPOD_API_KEY` / `HF_TOKEN` が子プロセス環境に存在しないこと。
2. `commandinfer exec --reuse --context-reserve 8192 -- <commandagent> --preset commandinfer-nvfp4-v2 --doctor` を実行し、`stream = "on"` および `classifier_disable_thinking = true` を含む preset がエラーなく解釈され、`--doctor` が全項目パスすることを確認。

---

### Phase 2: `--model-probe`（固定 12 タスク）完全制覇・A/B 検証（約 5〜7 分）

同一 Pod に対し `--model-probe` を実行し、`classifier_disable_thinking = true` + `stream = "on"` + MTP ON の効果を定量検証する。

| 条件 | 設定 | 主な確認観点 |
| :--- | :--- | :--- |
| **Run A（v2 推奨フル構成）** | `preset = commandinfer-nvfp4-v2`（`stream = "on"`, `classifier_disable_thinking = true`）+ `COMMANDAGENT_COMPATIBLE_REASONING_REPLAY=1` | ① **Task 12（Classifier）が `1/1` PASS し、総合 `12/12` になるか**<br>② JSONL イベントで Classifier のみ `classifier_thinking_disabled: true` であること<br>③ SSE 下でも `reasoning_replay_blocks > 0`・`malformed_tool_call_rate: 0%`・`edit_anchor exact=4/4` を維持するか<br>④ v1（`155.68s`, MTP OFF）からの所要時間短縮・MTP 採択率 |
| **Run B（思考リプレイ OFF 対照）** | `preset = commandinfer-nvfp4-v2`（`REASONING_REPLAY` 未設定） | SSE + MTP ON 環境下での `REASONING_REPLAY` ON/OFF 比較（正答率・Edit Anchor・消費トークン・所要時間・APC）。v1 の Run B（`79.48s`）との比較 |

---

### Phase 3: 実践コーディングタスク E2E（約 10〜15 分）

#### Task 3A: Minimal Loop（`--prompt --yes`）自己修復ループ（SSE + `REASONING_REPLAY=1` + MTP ON）
- **対象**: v1 と同等の 3 バグ入り Python プロジェクト＋失敗する `pytest`（専用ディレクトリ `/tmp/commandinfer_ca_eval_v2/task3a`）。
- **確認観点**:
  - 自律修正→`pytest` 100% パスまで完走すること。
  - SSE + `REASONING_REPLAY=1` の組み合わせでマルチターン APC が壊れないこと（v1 実績: `37.61s` / 7 ターン / APC `49.69%` との比較）。
  - MTP 採択率と所要時間短縮効果。

#### Task 3B: StepPlan（`--plan-run --yes`）リベンジ検証（**最重点**）
v1 で HTTP 524 失敗した StepPlan に対し、2 つの新機能（Classifier 非思考化＋SSE ストリーミング）を実タスクで同時実証する。

- **Task 3B-1（`--profile` 省略・自動分類＋StepPlan 完走）**:
  - 専用ディレクトリ `/tmp/commandinfer_ca_eval_v2/task3b` で、**あえて `--profile` を指定せず** に `--plan-run --yes` を実行：
    - タスク: 「JSON 整形・キーソート・スキーマ検証 CLI をユニットテスト付きで作成する」
  - **確認観点**:
    1. Classifier（`classifier_disable_thinking = true`）が 64 tok 上限内でプロファイル自動分類を成功させること（`events_3b1.jsonl` で確認）。
    2. Planner・Executor が **HTTP 524 や SSE パースエラーなしで全ステップ完走** すること。
    3. 生成コードの `pytest` 100% パス、所要時間、ターン数、APC ヒット率、MTP 採択率。
- **Task 3B-2（条件付き：100 秒超え単一 SSE ターン耐性確認）**:
  - Task 3B-1 が MTP ON の高速化により単一ターン 100s 未満で完了した場合、**「実際に 100 秒を超える単一リクエストが SSE により Cloudflare 外部 Proxy（HTTP 524）を突破できること」** を実機証明するため、意図的に長文生成／複雑な設計計画を含む単一 SSE ターン（例: 大規模仕様書の詳細ステップ分解や長文コード生成プロンプト、所要 110〜140s 狙い）を 1 回実行し、HTTP 524 ゼロで正常完了することを確認する。

#### Task 3C: 6 並列エージェントバッチ検証（隔離ディレクトリ `worker_1..6`）
- **対象**: v1 と同条件の 6 隔離ワーカー（`/tmp/commandinfer_ca_eval_v2/worker_{1..6}`）で独立した小タスクを `commandagent --preset commandinfer-nvfp4-v2 --prompt ... --yes` で同時並列起動。
- **確認観点**:
  - 6/6 全タスク完走・テスト通過。
  - v1（MTP OFF / 非ストリーミング: `26.30s`, APC `38.43%`, 実測単価 `$0.00328/task`）との直接比較。
  - 1 タスクあたりの平均入力・出力トークン・ターン数、実測 APC、MTP 採択率、6 並列実測単価、および [benchmarks/RESULTS.md](../benchmarks/RESULTS.md) の **NVFP4 + MTP ON 40 多重スイートスポット（`1,587.1 tok/s`, `$0.47 / 1M 出力トークン` 相当）** ベースでの本番換算単価を算出。

---

### Phase 4: クリーンアップ・証跡確定・レポート化（約 2 分）

1. GPU Pod を即 Terminate（`delete-pod` / `commandinfer down`）。
2. **`list-pods` を read-back 実行し、残存 Pod 0 台であることを証跡として記録**。
3. **`get-balance` を実行し、Phase 0 の開始前残高との差分から実消費額（USD）を確定**。
4. 全結果（v1 vs v2 比較表、`--model-probe` 12 タスク詳細、Task 3A/3B/3C 実測値、JSONL イベント証跡、実消費額、Pod 残存ゼロ証跡）を `eval/evaluation_report_v2.md` へ記録する。
5. 結果が良好であれば、`examples/commandagent/config.toml`（`stream = "on"`, `classifier_disable_thinking = true` の追加）および `docs/commandagent-integration.md`（HTTP 524 / Classifier 制約の解決反映）のアップデートを後続タスクとして実施する。

---

## 4. 評価指標と合格基準（Success Criteria）

以下の全項目について、`eval/evaluation_report_v2.md` のサマリー表と 1 対 1 で照合する。

| 項目 | 合格基準 |
| :--- | :--- |
| **契約・セキュリティ（Phase 1）** | `COMMANDINFER_*` 4 変数注入、`RUNPOD_API_KEY` / `HF_TOKEN` 非露出、v0.1.4 preset での `--doctor` 全項目 PASS |
| **Model Probe（Phase 2・12 タスク）** | **12/12（100%）PASS**（Task 12 Classifier `1/1` PASS・`classifier_thinking_disabled: true` 確認、`malformed_tool_call_rate: 0%`） |
| **実践タスク 3A（Minimal Loop）** | 自己修復後の `pytest` 100% パス、SSE + `REASONING_REPLAY=1` 下でのマルチターン APC および MTP 採択率を実測 |
| **実践タスク 3B（StepPlan + SSE 耐性）** | `--profile` 省略での自動分類成功、**HTTP 524 ゼロ** での `--plan-run` 完走および生成物 `pytest` 100% パス（必要に応じて 100s 超え単一 SSE ターン完走も確認） |
| **並列バッチ 3C（6 隔離ワーカー並列）** | 6/6 全タスク完走・テスト通過、実測 APC / MTP 採択率 / 完了タスク単価（実測・MTP 40 多重換算）を算出 |
| **コスト効率（全体）** | `get-balance` 前後実差分で **消費 `$2.0` 以内** を実測証明 |
| **終了後クリーンアップ（Phase 4）** | `delete-pod` 後の `list-pods` read-back で **残存 Pod 0 台** を証跡記録 |
