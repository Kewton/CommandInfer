# CommandAgent v0.1.4 × Musubi Pack（`musubi-ca-pack`）× CommandInfer（NVFP4 + MTP ON）E2E 評価計画

> **関連ドキュメント**:
> - 本評価の実測結果レポート: [eval/evaluation_report_musubi.md](evaluation_report_musubi.md)
> - CommandAgent v0.1.4 単体 E2E 評価（v2）: [eval/evaluation_plan_v2.md](evaluation_plan_v2.md) / [eval/evaluation_report_v2.md](evaluation_report_v2.md)
> - 単体 GPU スループット・NVFP4 / MTP ベンチマーク: [benchmarks/RESULTS.md](../benchmarks/RESULTS.md)
> - 比較対象ベースライン（OpenRouter `qwen38-27b-think`）: `musubi-ca-pack/releases/musubi-light-v2.md`

---

## 1. 評価の目的

CommandAgent **v0.1.4** と **Musubi Pack（`musubi-ca-pack` 9 段構造化仕様生成パイプライン：`musubi-light-p`）** の推論バックエンドとして **CommandInfer（`nvidia/Qwen3.8-27B-NVFP4` + MTP ON on Blackwell 96GB）** を接続し、以下を実機で定量実証する。

1. **9 段構造化パイプラインの完走性と監査通過**: 薄い起動ラッパー＋`run.json` 生成経由で `musubi-ca-pack` の公式監査スクリプト（`bin/check-result.mjs`）を稼働させ、ledger ハッシュ照合・全 9 段の `sealed` / `bound`・`app.spec.yaml` SHA 照合・要件 `coverage.gaps == []` を経た `internal_pass` を実証する。
2. **外部採点（`score-run.mjs`）による仕様品質の実測**: OpenRouter ベースライン（`releases/musubi-light-v2.md`）と同一の外部採点エンジン（`Musunest-measure-db714ab`）で `finalVerdict`（`PASS` / `FAIL` / `NO_OUTPUT`）、要件充足数（`fulfilled / writable_total`）、`false_claim`、`missed` を計測する。
3. **OpenRouter `qwen38-27b-think`（`chutes/fp8`）ベースラインとの直接比較**:
   - OpenRouter ベースライン（in-sample P1/P7/P9・実送 8 本）: `internal_pass` **3/8 (37.5%)**、平均 **581.6 秒/本**（最大 802 秒）、180s タイムアウト・HTTP 502 による脱落あり、実費約 `$0.0616 / run`。
   - CommandInfer（NVFP4 + MTP ON + SSE `stream = "on"` + `chat_timeout_secs = 600` + `--max-model-len 131072`）で、**通信・タイムアウト失敗ゼロ、大幅な所要時間短縮、高い APC / MTP 効率、および 3 並列レーンでの実コスト**を検証する。

---

## 2. 評価環境・固定前提

### 2.1. ローカル資産（すべて配置・ビルド済み、新規 `bin/build.mjs` 不要）

| 項目 | パス / 仕様 |
| :--- | :--- |
| **CommandAgent** | `/Users/maenokota/share/work/commandmate_repos/CommandAgent-develop/target/release/commandagent`（**v0.1.4**, `stream = "on"`, `reasoning_replay` 入り） |
| **musubi-ca-pack** | `/Users/maenokota/share/work/commandmate_repos/musubi-ca-pack`（**本体無改変**、`bin/check-result.mjs` と `bin/verify-install.mjs` のみ参照） |
| **pin Node v24.22.2** | `/Users/maenokota/.local/share/musubi-ca-pack/node/node-v24.22.2-darwin-arm64/bin/node` |
| **operator-root 群** | `/Users/maenokota/share/work/measure-ca-pack-think/operators-r{1,2,3}/{P1,P7,P9}`（ビルド済み・`install.ok` 確認済み、wallet なし実行のため書き換えなし） |
| **外部採点スクリプト** | `/Users/maenokota/share/work/measure-ca-pack-think/tools/score-run.mjs` |
| **Eval / Spec Engine** | `EV=/Users/maenokota/share/work/commandmate_repos/Musunest-measure-db714ab/workspace/mvp/m1/agent/eval`<br>`SE=/Users/maenokota/share/work/commandmate_repos/Musunest-measure-db714ab/packages/spec-engine/dist/index.js` |
| **独立の意味点検** | **なし**（OpenRouter v2 ベースラインと条件統一。本体 9 段監査＋外部採点のみ） |

### 2.2. GPU Pod / vLLM 起動設定（長コンテキスト対応）

`musubi-ca-pack` は標準で `context_budget = 65536` + `--num-predict 32768`（最大合計 98,304 トークン）を要求するため、現行 `configs/qwen3.8-27b-nvfp4.yaml` の `--max-model-len 40960` を本評価用に **`131072`** へ拡張して起動する（Blackwell 96GB + NVFP4 は KV キャッシュ総容量約 150 万トークンのため 3 並列でも余裕をもって収まる）。

| 項目 | 設定 |
| :--- | :--- |
| **GPU（優先順）** | ① `NVIDIA RTX PRO 6000 Blackwell Server Edition`（96GB, Secure `$2.69/hr`, CUDA `13.2`）<br>② 在庫切れ時フォールバック: `NVIDIA RTX PRO 6000 Blackwell Workstation Edition`（96GB, Secure `$2.79/hr`, CUDA `13.2`） |
| **イメージ / モデル** | `ghcr.io/kewton/commandinfer-vllm:latest` / `nvidia/Qwen3.8-27B-NVFP4`（`served_model_name: qwen3.8-27b-nvfp4`, ローカルディスク 45GB） |
| **vLLM オプション** | `--max-model-len 131072`, `--max-num-seqs 32`, `--enable-prefix-caching`, `--kv-cache-dtype fp8`, `--gpu-memory-utilization 0.92`, `--enable-auto-tool-choice`, `--tool-call-parser qwen3_coder`, `--reasoning-parser qwen3`, **`--speculative-config '{"method":"mtp","num_speculative_tokens":2}'`** |
| **安全機構** | 起動ごとランダム `VLLM_API_KEY`、`MAX_RUNTIME_SECONDS=3600`、評価完了直後に即 `delete-pod` → `list-pods` 残存ゼロ確認 |

### 2.3. 実行スコープ選択肢とコスト見積もり（現在残高 `$14.56`）

| 案 | 実行構成 | 合計本数 | 所要目安（起動込み） | 費用目安（@$2.69/hr） | 特徴 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **案 B（推奨・同条件比較）** | Phase 1 単独スモーク（`P1-r1`）→ Phase 2 3 並列レーン（`P1-r2,r3`, `P7-r1..3`, `P9-r1..3`） | **9 本**（P1/P7/P9 × 3） | 約 **25〜40 分** | **`$1.1〜$1.8`**（上限 `$2.5`） | OpenRouter in-sample（P1/P7/P9 × 3）と Wilson 95% 区間含め直接比較可能 |
| **案 A（軽量版）** | Phase 1 単独スモーク（`P1-r1`）→ Phase 2 3 並列レーン（`P7-r1`, `P9-r1`［＋任意で r2］） | **3〜6 本** | 約 **15〜25 分** | **`$0.7〜$1.2`**（上限 `$2.0`） | 最短・最小コストで 9 段完走・外部採点・3 並列効果を確認 |

---

## 3. 薄い起動ラッパーと `run.json` 契約

`musubi-ca-pack` リポジトリ本体は一切変更せず、評価用ラッパー（`/tmp/commandinfer_musubi_eval/run_one.py`）が 1 本ごとに以下を実行する。

1. **ワークスペース構築**:
   - `<workdir>/workspace/inputs/input-bundle.json` へ `<operator-root>/inputs/input-bundle.json` をバイトコピー。
   - `<workdir>/workspace/.commandagent/config.toml` を配置：
     ```toml
     [preset.commandinfer-musubi]
     provider = "openai-compatible"
     planner_provider = "openai-compatible"
     classifier_provider = "openai-compatible"
     model = "qwen3.8-27b-nvfp4"
     planner_model = "qwen3.8-27b-nvfp4"
     classifier_model = "qwen3.8-27b-nvfp4"
     base_url = "${COMMANDINFER_BASE_URL}"
     api_key_env = "COMMANDINFER_API_KEY"
     api = "chat_completions"
     tool_protocol = "native"
     stream = "on"
     classifier_disable_thinking = true
     context_budget = 65536
     chat_timeout_secs = 600
     ```
2. **CommandAgent 起動（`bin/run.mjs` 準拠の引数・最小権限環境）**:
   - 引数:
     `--cwd <workdir>/workspace --preset commandinfer-musubi --profile musubi-light-p --extension-root <operator-root>/extensions --state-dir <workdir>/state --sandbox required --allow read,write --recovery-plan-auto-runs 0 --num-predict 32768 --chat-retries 0 --chat-timeout-secs 600 --max-iterations 60 --trace --fresh-session --summary-json --prompt <prompt.txt の全文>`
   - 環境変数:
     `PATH=/Users/maenokota/.local/share/musubi-ca-pack/node/node-v24.22.2-darwin-arm64/bin:/usr/bin:/bin`, `OPENSSL_CONF=/dev/null`, `LANG=C`, `TZ=UTC`, `COMMANDAGENT_ADAPTER_CONFIG_ROOT=<operator-root>`, `COMMANDAGENT_EVAL_EVENTS=<workdir>/events.jsonl`, `COMMANDAGENT_COMPATIBLE_REASONING_REPLAY=1`, `COMMANDINFER_BASE_URL`, `COMMANDINFER_API_KEY`（`RUNPOD_API_KEY` / `HF_TOKEN` は一切渡さない）。
     ※ `COMMANDAGENT_COMPATIBLE_REASONING_EFFORT=medium` は Phase 1 の最初で vLLM が受理するか疎通確認したうえで、受理されれば付与・拒否（HTTP 400）されれば未指定とする。
   - タイムアウト: 1 run あたり 1,200 秒（`bin/run.mjs` と同じ）。
3. **`<workdir>/run.json` 書き出し**:
   - `schema: "musubi-ca-pack/run/v1"`, `operator_root`, `preset: "commandinfer-musubi"`, `budget: null`, `workspace`, `started_at`, `ended_at`, `duration_secs`, `exit_code`, `signal`, `timed_out`, `interrupted: null`, `cleanup: "empty"`（タイムアウト強制終了時は `"terminated"` / `"killed"`）, `measured: false`, `versions`（`commandagent`, `commandagent_source: "dev-build"`, `model: "qwen3.8-27b-nvfp4"`, `provider: "openai-compatible"`, `api: "chat_completions"`, `effort`）。
4. **公式監査＋外部採点**:
   - pin Node で `node /Users/maenokota/share/work/commandmate_repos/musubi-ca-pack/bin/check-result.mjs <workdir>` を実行し `<workdir>/result.json` を生成。
   - pin Node で `node /Users/maenokota/share/work/measure-ca-pack-think/tools/score-run.mjs <EV> <SE> <P1|P7|P9> <workdir>/workspace` を実行し `<workdir>/score.json` を保存。

---

## 4. 評価フェーズ詳細

### Phase 0: ローカル事前準備（課金ゼロ）
1. pin Node で対象 `operator-root`（`operators-r{1,2,3}/{P1,P7,P9}`）に対し `bin/verify-install.mjs` を実行し全件 `install.ok` を確認。
2. 起動ラッパー（`/tmp/commandinfer_musubi_eval/run_one.py`）と vLLM `/metrics` 集計スクリプトを整備。
3. 評価直前の RunPod 残高（`get-balance`）と GPU 在庫（`get-capacity`）を記録。

### Phase 1: GPU Pod 起動＆単発スモーク（`P1-r1`・約 8〜12 分）
1. Blackwell 96GB で `--max-model-len 131072` + MTP ON の GPU Pod を起動し、`/v1/models` 疎通を確認。
2. vLLM に対し `reasoning_effort: "medium"` の 1 リクエスト疎通確認を行い、受理可否を確定。
3. vLLM `/metrics` スナップショット取得後、**`P1-r1`（単独 1 本）** を実行 → `bin/check-result.mjs` → `score-run.mjs`。
4. **ゲート判定**:
   - `result.json` の `verdict` が `unknown` にならず（`run.json` / `events.jsonl` / ledger / 9 段監査がすべて正規に読まれ）、通信エラーなく完走することを確認してから Phase 2 へ進む。
   - もし設定不備（例: `run.json` スキーマや環境変数不足）による `unknown` が出た場合は即修正して再確認し、無駄な並列実行を防ぐ。

### Phase 2: 並列レーン本評価（3 並列レーン・約 15〜28 分）
1. 残りの題材を **3 レーン同時並列**（`r1` / `r2` / `r3` で各レーンが独立の `operator-root` を参照）で投入：
   - **案 B（9 本）**: レーン1=`P7-r1 → P9-r1`, レーン2=`P1-r2 → P7-r2 → P9-r2`, レーン3=`P1-r3 → P7-r3 → P9-r3`
   - **案 A（3 本 / 6 本）**: 3 本なら `P7-r1`, `P9-r1` を 2 並列（計 3 本）；6 本なら `P1-r2, P7-r1, P7-r2, P9-r1, P9-r2` を 3 並列（計 6 本）
2. 安全停止ルール:
   - プロバイダ・通信起因の失敗（`unknown` / HTTP 4xx・5xx / timeout）が 3 連続した場合、または Pod 経過コストが予算上限（案 B: `$2.5` / 案 A: `$2.0`）に近づいた場合は新規投入を止めて回収する。
3. 全件完了後に vLLM `/metrics` の終了スナップショットを採取し、全体・Phase 別の APC ヒット率・MTP 採択率・総トークン数を算出。

### Phase 3: クリーンアップ＆レポート化（約 2 分）
1. GPU Pod を即 Terminate（`delete-pod`）→ **`list-pods` で残存 Pod 0 台を read-back 確認**。
2. **`get-balance` で終了後残高を取得し、開始前残高との実消費差分（USD）を確定**。
3. 全結果（各 run の `verdict` / `reason` / `coverage.gaps` / 外部採点 `finalVerdict` / `fulfilled` / 所要時間、OpenRouter `qwen38-27b-think` ベースラインとの比較表、APC / MTP 実測値、1 run あたり実質コスト、実消費額、Pod 残存ゼロ証跡）を `eval/evaluation_report_musubi.md` へ記録する。

---

## 5. 合格基準（Success Criteria）

| 項目 | 合格基準 |
| :--- | :--- |
| **監査パイプライン稼働** | 全 run で `bin/check-result.mjs` が `verdict != "unknown"`（`internal_pass` または明確な段理由付き `internal_fail`）を出力し、`score-run.mjs` が正常完了すること |
| **プロバイダ安定性** | HTTP 524 / HTTP 502 / 180s タイムアウト等の通信起因失敗が **0 件** であること |
| **品質・性能比較（対 OpenRouter）** | `internal_pass` 率・外部 `PASS` 率・1 本平均所要時間・1 本実質コストを OpenRouter `qwen38-27b-think`（37.5% / 581.6s / ~$0.062）と定量比較しレポート化すること |
| **APC / MTP 効率** | 9 段マルチターン＆3 並列実行における実測 APC ヒット率と MTP 採択率を算出すること |
| **コスト上限・クリーンアップ** | `get-balance` 実消費差分が予算上限以内（案 B `$2.5` / 案 A `$2.0`）かつ、終了後 `list-pods` で残存 Pod 0 台を確認すること |
