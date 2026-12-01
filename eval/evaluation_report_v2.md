# CommandAgent v0.1.4 × CommandInfer（NVFP4 + MTP ON）E2E 結合・性能評価レポート（v2）

> **関連ドキュメント**:
> - 本評価の計画書・合格基準: [eval/evaluation_plan_v2.md](evaluation_plan_v2.md)
> - 前回（v1: 2026-11-30, CommandAgent v0.1.3 / MTP OFF）の評価レポート: [eval/evaluation_report.md](evaluation_report.md)
> - 単体 GPU スループット・NVFP4 / MTP ベンチマーク実測値: [benchmarks/RESULTS.md](../benchmarks/RESULTS.md)

## 1. 評価環境

| 項目 | 実測環境 |
| :--- | :--- |
| **実施日** | 2026-12-01（13:07〜13:40 JST） |
| **CommandAgent** | `CommandAgent-develop` **v0.1.4**（`develop` `c9ebc2cf`, `cargo build --release`、PR #1154 `classifier_disable_thinking`・PR #1155 SSE `stream = "on"`・Issue #1103 `reasoning_replay` 入り） |
| **CommandInfer** | `main` (`2d97c14`), `configs/qwen3.8-27b-nvfp4.yaml` |
| **推論モデル** | `nvidia/Qwen3.8-27B-NVFP4`（`served_model_name: qwen3.8-27b-nvfp4`） |
| **GPU / DC / Pod** | `NVIDIA RTX PRO 6000 Blackwell Server Edition`（96GB, `$2.69/hr`, `EUR-IS-1`, CUDA `13.2`, Pod ID `m4mlwnppe10f4h`, ローカルディスク 45GB, コールドスタート `279.6s`） |
| **ランタイム** | `ghcr.io/kewton/commandinfer-vllm:latest`（vLLM `0.34.0`, `--max-model-len 40960`, `--max-num-seqs 128`, `--enable-prefix-caching`, `--kv-cache-dtype fp8`, `--tool-call-parser qwen3_coder`, `--reasoning-parser qwen3`, **`--speculative-config '{"method":"mtp","num_speculative_tokens":2}'`**） |
| **preset 設定** | `commandinfer-nvfp4-v2`（`context_budget = 32768`, `chat_timeout_secs = 600`, `tool_protocol = "native"`, **`stream = "on"`**, **`classifier_disable_thinking = true`**） |

---

## 2. サマリー（合格基準との照合・v1 比較）

[eval/evaluation_plan_v2.md](evaluation_plan_v2.md) セクション 4 の全合格基準と 1 対 1 で照合した実績は以下のとおりです。

| 項目（合格基準） | 結果 | 実績・要約（v1 比較含む） |
| :--- | :---: | :--- |
| **契約・セキュリティ（Phase 1）** | **PASS** | `COMMANDINFER_*` 4 変数注入、`RUNPOD_API_KEY`/`HF_TOKEN` 非露出、`commandagent --preset commandinfer-nvfp4-v2 --doctor` 全項目パス（`stream = "on"` / `classifier_disable_thinking = true` 正常解決） |
| **Model Probe（Phase 2・12 タスク）** | **PASS (12/12)** | Run A / Run B ともに **12/12（100%）完全制覇**。v1 で `0/1` 失敗だった **Classifier が `1/1`（29 トークン・1.28s）で成功**、`malformed_tool_call_rate: 0%`、`edit_anchor: exact=4/4`。Run A 所要は v1 `155.68s` → **`61.41s`**（**2.53 倍高速化**）、MTP 採択率 **`78.83%`** |
| **実践タスク 3A（Minimal Loop）** | **PASS (3/3)** | 3 バグ入り Python プロジェクトを **`16.09s` / 7 ターン** で自律修正・`pytest` 全パス（v1 `37.61s` から **2.34 倍高速化**）。SSE + `REASONING_REPLAY=1` 下で **APC `51.42%`**・**MTP 採択率 `81.67%`** |
| **実践タスク 3B（StepPlan + SSE 耐性）** | **PASS (通信/生成)**（※注1） | `--profile` 省略で `python-cli` 自動推論成功、StepPlan 全 25 ターン（46,117 出力トークン・**APC `73.91%`**）を **HTTP 524 ゼロ** で完走し **`pytest` 47/47 PASS**。さらに Task 3B-2b（`--num-predict 16384`）で単一ターン **`125.63s` / `138.23s`**（各 `16,384` tok）の **>100s SSE 突破（`ok: true`）を直接実証** |
| **並列バッチ 3C（6 隔離ワーカー並列）** | **PASS (6/6)** | `worker_1..6` 全 6 タスクが **`106.25s`**（計 37 ターン・総出力 40,931 tok・**計 237 テスト全 PASS**）で完走。**APC `60.10%`**・**MTP 採択率 `79.86%`**、実測単価 `$0.01323/task`（40 多重 MTP スイートスポット換算 **`$0.00321/task`** / 約 0.48 円） |
| **コスト効率（全体：消費 `$2.0` 以内）** | **PASS** | `get-balance` 実差分: 開始前 `$15.8517` → 終了後 `$14.5588` ＝ **実消費額 `$1.2929`**（全 111 リクエスト・入力 522,883 / 出力 147,909 トークン・コールドスタート込みで `$2.0` 以内を大幅クリア） |
| **終了後クリーンアップ（Phase 4）** | **PASS** | `delete-pod m4mlwnppe10f4h`（HTTP 204）→ `list-pods` read-back で **`pods: []`（残存 0 台）** を確認済み |

*(※注1: Task 3B-1 の `commandagent` 終了コードは `1` だったが、原因は通信・モデルエラーではなく、CommandAgent の `python-cli` ビヘイビアプローブが非 JSON の平文を stdin へ送った際に、生成した `jsonfmt` が要件どおり「invalid JSON として exit 2」を返したことによるプローブ仕様の衝突。詳細はセクション 3「Phase 3B」参照。)*

---

## 3. 詳細結果

### Phase 1: 接続契約・v0.1.4 設定・`--doctor` 疎通検証
- `commandinfer exec --reuse --context-reserve 8192 -- env` 相当の検証により以下を確認：
  - `COMMANDINFER_BASE_URL=https://m4mlwnppe10f4h-8000.proxy.runpod.net/v1`, `COMMANDINFER_API_KEY`（設定済み）, `COMMANDINFER_MODEL=qwen3.8-27b-nvfp4`, `COMMANDINFER_CONTEXT_BUDGET=32768` が正しく注入。
  - 親環境に設定したダミー `RUNPOD_API_KEY` / `HF_TOKEN` は子プロセスから完全に除去（`SECRET_REDACTION=PASS`）。
- `commandagent --preset commandinfer-nvfp4-v2 --doctor`: **`CommandAgent doctor: passed`**（`stream = "on"`, `classifier_disable_thinking = true` を含む preset の構文・解決・`/v1/models` 全ロール認識がパス）。

### Phase 2: `--model-probe`（固定 12 タスク）完全制覇・v1 vs v2 比較

| 指標 | v2 Run A (`REPLAY=1`, SSE+MTP) | v2 Run B (`REPLAY` OFF, SSE+MTP) | 参考: v1 Run A (v0.1.3, MTP OFF) | 参考: v1 Run B (v0.1.3, MTP OFF) |
| :--- | ---: | ---: | ---: | ---: |
| **Executor（10 タスク）** | **`10/10` (`complete`)** | **`10/10` (`complete`)** | `10/10` | `10/10` |
| **Planner（1 タスク）** | **`1/1` (`complete`)** | **`1/1` (`complete`)** | `1/1` | `1/1` |
| **Classifier（1 タスク）** | **`1/1` (`complete`, 29 tok)** | **`1/1` (`complete`, 29 tok)** | `0/1` (`failed`, 64 tok 上限) | `0/1` (`failed`, 64 tok 上限) |
| **総合スコア** | **`12/12` (100%)** | **`12/12` (100%)** | `11/12` | `11/12` |
| **Malformed Tool Call Rate** | **`0% (0)`** | **`0% (0)`** | `0%` | `0%` |
| **Edit Anchor 精度** | **`exact=4, salvageable=0, miss=0`** | **`exact=4, salvageable=0, miss=0`** | `exact=4, salvageable=0` | `exact=3, salvageable=1` |
| **Classifier / JSON Valid Rate** | **`100%` / `100%`** | **`100%` / `100%`** | `0%` / `100%` | `0%` / `100%` |
| **Empty Response Rate** | **`0% (0/12)`** | **`0% (0/12)`** | `8% (1/12)` | `8% (1/12)` |
| **vLLM 入力 / 出力トークン** | `23,473` / `5,950`（21 req） | `16,662` / `4,496`（17 req） | `20,461` / `9,360` | `16,313` / `4,487` |
| **MTP 採択率** | **`78.83%`**（`3,642 / 4,620`） | **`75.50%`**（`2,706 / 3,584`） | —（OFF） | —（OFF） |
| **所要時間** | **`61.41s`**（**2.53x 高速**） | **`49.13s`**（**1.62x 高速**） | `155.68s` | `79.48s` |

- **観察**:
  - `classifier_disable_thinking = true` により、Classifier タスクが `118` 入力 / **`29` 出力トークン**・`1.27s` で `<think>` を一切出力せず JSON を返却し、64 トークン上限問題を完全解消した。
  - Run A の `COMMANDAGENT_EVAL_EVENTS`（`provider_response` イベント）において、`reasoning_replay_blocks: 1`, `reasoning_replay_dropped_blocks: 0` を全ターンで確認し、**SSE ストリーミング（`stream = "on"`）と `COMMANDAGENT_COMPATIBLE_REASONING_REPLAY=1` が完全に両立する**ことを実証した。
  - MTP ON（採択率 `75.5〜78.8%`）によるツール呼び出し・Edit Anchor・JSON 精度の劣化は一切なく、Run A の所要時間は `155.68s → 61.41s` と 2.53 倍高速化した。

### Phase 3A: Minimal Loop（`--prompt --yes`）自己修復
- **結果**: `test_stats.py` **3/3 PASS**（所要 **`16.09s`**、7 リクエスト；v1 `37.61s` から **2.34 倍高速化**）
- **vLLM `/metrics` 前後差分**:
  - 入力トークン: `18,671` / 出力トークン: `1,263`
  - **APC ヒット率**: **`51.42%`**（`9,600 / 18,671` トークン；v1 `49.69%` を上回り、SSE 下でも APC が完全に維持）
  - **MTP 採択率**: **`81.67%`**（`784 / 960` トークン）
- **ターン所要時間**: 最長ターン `3,228 ms`（1〜3 秒台で全 7 ターン完走）。

### Phase 3B: StepPlan（`--plan-run --yes`）および >100s 単一 SSE ターン直接実証

#### Task 3B-1: `--profile` 省略 StepPlan（JSON 整形・検証 CLI 新規生成）
- **プロファイル自動推論**: `--profile` 未指定で実行し、`{"event": "profile_inferred", "from": "goal", "profile": "python-cli"}` が正常に動作。
- **通信・生成結果**:
  - 所要 `404.58s`、全 **25 リクエスト**（Planner 合計 `156.7s`、最長単一ターン `69.62s`）、**HTTP 524・SSE パースエラー 0 件**。
  - 入力 `238,122` / 出力 **`46,117` トークン**、**APC ヒット率 `73.91%`**（`176,000 / 238,122`）、**MTP 採択率 `68.33%`**（`26,628 / 38,972`）。
  - 生成物 `test_jsonfmt.py` に対する `pytest -v`: **47 / 47 PASS（`0.03s`）**。
- **終了コード `1` の原因分析（リリースゲート証跡）**:
  - `.commandagent/evidence/python-cli-behavior.json` を確認したところ、`python-cli` の自動ビヘイビアプローブが平文（非 JSON）を stdin に送信し、`src/jsonfmt/main.py` が仕様どおり `jsonfmt: error: invalid JSON in stdin`（exit code `2`）を返したため `python_cli_behavior_probe_failed` となった。通信・モデル・生成コードの不具合ではない。

#### Task 3B-2 / 3B-2b: >100 秒単一 SSE ターンの Cloudflare Proxy（HTTP 524）突破直接実証
- **Task 3B-2（既定 `num_predict=8192`）**:
  - 2 ターンとも出力上限の `8,192` トークン（計 `16,384` tok）を生成したが、MTP ON（採択率 `61.68%`）により単一ターン **70 秒・68 秒（実効 `~117〜120 tok/s`）** で完了。v1（MTP OFF）で HTTP 524 を引き起こした 8,184 トークン規模の長考が、そもそも 100 秒以内に収まる高速化を確認。
- **Task 3B-2b（`--num-predict 16384` 指定による 100 秒超え直接実証）**:
  - 単一ターンで 100 秒を超過させるため `--num-predict 16384` を明示して実行（総出力 `32,768` tok、2 リクエスト、MTP 採択率 `67.15%`）。
  - `COMMANDAGENT_EVAL_EVENTS`（`provider_turn_duration`）の実測証跡：
    - Turn 1 (`executor`): **`duration_ms: 125,630`（125.63 秒）**, `eval_count: 16384`, **`ok: true`**（実効 `130.4 tok/s`）
    - Turn 2 (`repair`): **`duration_ms: 138,231`（138.23 秒）**, `eval_count: 16384`, **`ok: true`**（実効 `118.5 tok/s`）
  - **結論**: RunPod/Cloudflare 外部 Proxy の 100 秒非ストリーミングタイムアウトを、**CommandAgent v0.1.4 の SSE ストリーミング（`stream = "on"`）によって完全に回避できること**を 125.6s / 138.2s の 2 連続実機ターンで直接証明した。

### Phase 3C: 6 並列エージェントバッチ（隔離ディレクトリ `worker_1..6`）
- **結果**: **`6 / 6 PASS`**（全ワーカー CommandAgent `exit=0` かつ独立 `pytest` 通過、所要 **`106.25s`**、計 **37 ターン**・平均 **6.17 ターン / タスク**）

| ワーカー | タスク（新規モジュール＋テスト） | ターン数 | ターン合計 / 最長 (s) | `reasoning_replay` | `pytest` 結果 |
| :--- | :--- | ---: | :---: | ---: | :---: |
| `worker_1` | `slugify.py` | 6 | 36.4 / 20.9 | 6 blocks | **22 passed** |
| `worker_2` | `rle.py` | 6 | 71.0 / 46.5 | 6 blocks | **43 passed** |
| `worker_3` | `semver_util.py` | 3 | 67.8 / 61.2 | 3 blocks | **43 passed** |
| `worker_4` | `csv_stats.py` | 6 | 37.9 / 13.1 | 6 blocks | **20 passed** |
| `worker_5` | `lru.py` | 7 | 63.0 / 20.7 | 7 blocks | **25 passed** |
| `worker_6` | `cron_match.py` | 9 | 103.2 / 58.2 | 9 blocks | **84 passed** |
| **合計** | **6 モジュール同時生成** | **37** | **Wall `106.25s`** | **37 blocks** | **237 / 237 PASS** |

- **vLLM `/metrics` 前後差分**:
  - 総入力トークン: `220,963`（平均 **`36,827 tok / task`**）
  - 総出力トークン: `40,931`（平均 **`6,822 tok / task`**、バッチ出力 TPS **`385.2 tok/s`**、総 TPS **`2,464.9 tok/s`**）
  - **APC ヒット率**: **`60.10%`**（`132,800 / 220,963` トークン；v1 `38.43%` から大幅改善）
  - **MTP 採択率**: **`79.86%`**（`25,173 / 31,520` トークン）
- **完了タスク単価**:
  - **6 並列実測単価（@$2.69/hr）**: `$0.07939 / 6` = **`$0.01323 / task`**（約 2.0 円 / 約 40 テスト付きモジュール丸ごと 1 本）
  - **本番 40 多重 MTP スイートスポット換算単価**（[benchmarks/RESULTS.md](../benchmarks/RESULTS.md) の NVFP4 + MTP ON 40 多重実測 `1,587.1 tok/s`・`$0.4708 / 1M 出力トークン`・入力込みベース）:
    - 今回（平均 6,822 出力トークン・重量新規実装タスク）: `6,822 × $0.4708 / 1,000,000` ≒ **`$0.00321 / task`**（**約 0.48 円 / 完了タスク**）
    - 参考（v1 同等の軽量 796 出力トークンタスク換算）: `796 × $0.4708 / 1,000,000` ≒ **`$0.000375 / task`**（**約 0.056 円 / 完了タスク**）

### Phase 4: 全体総括・コスト実績・クリーンアップ証跡
- **全評価フェーズ合算（vLLM `/metrics` `m0_init` → `task3b2b_after`）**:
  - 総リクエスト数: **111**（HTTP 524 / ネットワークエラー **0 件**）
  - 総入力 / 出力トークン: **`522,883`** / **`147,909`**
  - 全体 APC ヒット率: **`60.89%`** / 全体 MTP 採択率: **`70.94%`**
- **実消費額証跡（RunPod MCP `get-balance`）**:
  - 評価前（2026-12-01 13:08 JST）: `$15.851725`（`PREPAID`）
  - 評価後（2026-12-01 13:40 JST）: `$14.558844`（`PREPAID`）
  - **実消費額**: **`$1.2929`**（Pod 稼働約 29.5 分・コールドスタート `279.6s` 込み；合格基準 `$2.0` 以内を **PASS**）
- **終了後クリーンアップ証跡（RunPod MCP `delete-pod` → `list-pods`）**:
  - `delete-pod`（ID: `m4mlwnppe10f4h`）→ `{"status": 204}`
  - `list-pods` read-back → `{"pods": [], "pagination": {"returned": 0, "hasNextPage": false, "nextCursor": null}}`（**残存 Pod 0 台を確認**）

---

## 4. 結論と次期アクション（推奨設定の反映）

CommandAgent **v0.1.4** と CommandInfer（`nvidia/Qwen3.8-27B-NVFP4` + **MTP ON**）の組み合わせにより、v1 評価で特定された 2 大課題（**HTTP 524 タイムアウト**・**Classifier 64 トークン上限失敗**）はいずれも **実機で完全に解決** された。また MTP ON により実エージェントの体感速度は **2.3〜2.5 倍高速化**（単体実効 `118〜130 tok/s`）し、Tool Calling・Edit Anchor・APC（`51〜74%`）の品質劣化も一切確認されなかった。

今後の推奨アクション：
1. **`examples/commandagent/config.toml` の更新**: `[preset.commandinfer]` および `[preset.commandinfer-nvfp4]` に `stream = "on"` と `classifier_disable_thinking = true` を標準追加する（CommandAgent v0.1.4 以降向け）。
2. **`docs/commandagent-integration.md` の更新**: セクション 4 の HTTP 524 および Classifier 64 トークン上限の記述を「CommandAgent v0.1.4 以降では `stream = "on"` および `classifier_disable_thinking = true` で根本解決済み」へアップデートする。
3. **（参考）`python-cli` ビヘイビアプローブと JSON 専用 CLI の相性**: JSON のみを受理する CLI を `--plan-run` で生成する場合、CommandAgent の `python-cli` プローブが平文 stdin を投入する点に留意する（必要に応じ `--profile generic` を使うかプローブ仕様と整合させる）。
