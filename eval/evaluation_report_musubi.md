# CommandAgent v0.1.4 × Musubi Pack（`musubi-ca-pack`）× CommandInfer（NVFP4 + MTP ON）E2E 評価レポート

> **関連ドキュメント**:
> - 本評価の計画書・合格基準: [eval/evaluation_plan_musubi.md](evaluation_plan_musubi.md)
> - CommandAgent v0.1.4 単体 E2E 評価（v2）: [eval/evaluation_report_v2.md](evaluation_report_v2.md)
> - 単体 GPU スループット・NVFP4 / MTP ベンチマーク: [benchmarks/RESULTS.md](../benchmarks/RESULTS.md)
> - 比較ベースライン（OpenRouter `qwen38-27b-think`）: `musubi-ca-pack/releases/musubi-light-v2.md`

---

## 1. 評価環境

| 項目 | 実測環境 |
| :--- | :--- |
| **実施日** | 2026-12-01（14:27〜15:09 JST） |
| **CommandAgent** | `CommandAgent-develop` **v0.1.4**（`c9ebc2cf`, `stream = "on"`, `classifier_disable_thinking = true`, `COMMANDAGENT_COMPATIBLE_REASONING_REPLAY=1`, `COMMANDAGENT_COMPATIBLE_REASONING_EFFORT=medium`） |
| **musubi-ca-pack** | `main` (`8a19962`, **本体無改変**)、pin Node `v24.22.2`、既存 `install.ok` 確認済み `operators-r{1,2,3}/{P1,P7,P9}`、独立点検なし |
| **外部採点** | `Musunest-measure-db714ab`（`tools/score-run.mjs`、`dev-p1-p10.v2`、OpenRouter ベースラインと完全同一条件） |
| **推論モデル / GPU** | `nvidia/Qwen3.8-27B-NVFP4`（`served_model_name: qwen3.8-27b-nvfp4`） / `NVIDIA RTX PRO 6000 Blackwell Server Edition`（96GB, Secure `$2.69/hr`, CUDA `13.2`, Pod ID `7t6bzs9wk3s9y9`, ローカルディスク 45GB, コールドスタート `245.4s`） |
| **vLLM 起動設定** | `ghcr.io/kewton/commandinfer-vllm:latest`（**`--max-model-len 131072`**, `--max-num-seqs 32`, `--enable-prefix-caching`, `--kv-cache-dtype fp8`, `--gpu-memory-utilization 0.92`, `--tool-call-parser qwen3_coder`, `--reasoning-parser qwen3`, **`--speculative-config '{"method":"mtp","num_speculative_tokens":2}'`**） |
| **実行パラメータ** | `context_budget = 65536`, `--num-predict 32768`, `--chat-timeout-secs 600`, `--max-iterations 60`, `--sandbox required`, `--allow read,write`, `--budget none` 相当（`budget: null`, `measured: false`） |

---

## 2. サマリー（OpenRouter `qwen38-27b-think` ベースライン比較 & 合格基準照合）

### 2.1. OpenRouter `qwen38-27b-think` との直接比較（in-sample: P1 / P7 / P9）

| 指標 | OpenRouter `qwen38-27b-think`<br>(`chutes/fp8`, CA v0.1.2, 非 SSE, 180s) | **CommandInfer（本評価）**<br>(`NVFP4 + MTP ON`, CA v0.1.4, SSE, 600s) | 差分・評価 |
| :--- | :---: | :---: | :--- |
| **実施本数（P1 / P7 / P9）** | 8 本（P9-r3 は打ち切り未送） | **9 本（全件完走）** | 通信・タイムアウト失敗ゼロで全 9 本完走 |
| **`internal_pass`（9 段監査）** | `3/8`（**37.5%**, 95% CI `0.137–0.694`） | **`5/9`（55.6%, 95% CI `0.267–0.811`）** | **+18.1pt 改善**（P1: 2/3, P7: 2/3, P9: 1/3） |
| **外部採点 `PASS`（`score-run.mjs`）** | `3/8`（**37.5%**） | **`6/9`（66.7%, 95% CI `0.354–0.879`）** | **+29.2pt 大幅改善**（P1: 1/3, P7: 2/3, **P9: 3/3 全勝**） |
| **内部・外部 両方 PASS** | `3/8`（37.5%） | **`4/9`（44.4%）** | P1-r1 は内部 PASS / 外部 6/7、P9-r1・r3 は外部 7/7 PASS |
| **通信 / タイムアウト起因の失敗** | 2 件（`provider_turn_timeout`, `HTTP 502`） | **0 件**（全 210 リクエスト） | **>100s ターン 6 回 / >180s ターン 2 回（最大 `240.5s`）を SSE で全突破** |
| **1 本あたり平均 / 最大所要時間** | `581.6s` / `802s` | **`518.4s` / `732s`** | **-10.9% 短縮**（P1 単発: `618s → 334s` で 1.85x 高速） |
| **APC ヒット率 / MTP 採択率** | 非公開（外部 API） | **APC `91.37%` / MTP `76.52%`** | 131k 長コンテキスト 9 段実行で **91.4% キャッシュヒット** |
| **1 本あたりコスト** | 約 **`$0.0616 / run`**（OpenRouter 23 本 `$1.4167`） | 3 並列実稼働: **`$0.160 / run`**<br>40 多重 MTP 換算: **`$0.0224 / run`** | 3 並列では GPU 余力が大きいため、10〜20 並列以上へ束ねると OpenRouter の約 1/3 |

### 2.2. 合格基準との照合（[eval/evaluation_plan_musubi.md](evaluation_plan_musubi.md) セクション 5）

| 項目（合格基準） | 結果 | 実績・証跡 |
| :--- | :---: | :--- |
| **監査パイプライン稼働** | **PASS** | 全 9 本で `bin/check-result.mjs` が `verdict != "unknown"`（`internal_pass` 5 / `internal_fail` 4）を出力、`score-run.mjs` 全件正常完了 |
| **プロバイダ安定性** | **PASS** | 全 210 リクエストで HTTP 524 / HTTP 502 / タイムアウト・通信エラー **0 件** |
| **品質・性能比較（対 OpenRouter）** | **PASS** | 外部 `PASS` 率 `37.5% → 66.7%`、`internal_pass` 率 `37.5% → 55.6%`、平均所要 `581.6s → 518.4s` を定量比較完了 |
| **APC / MTP 効率** | **PASS** | 全体 **APC `91.37%`**（`10,968,000 / 12,003,648` tok）、**MTP 採択率 `76.52%`**（`258,907 / 338,350` tok）を実測 |
| **コスト上限・クリーンアップ** | **PASS** | `get-balance` 実消費差分 **`$1.6587`**（案 B 上限 `$2.5` 以内）、`delete-pod` 後の `list-pods` read-back で **残存 Pod 0 台** 確認済み |

---

## 3. 全 9 本の詳細結果（Phase 1 + Phase 2）

| Run ID | 実行方式 | 内部判定 (`check-result`) | 外部採点 (`score-run`) | 充足 / false_claim / missed | 通過段 | Gaps | 所要 (s) | ターン数 | 最長ターン (s) | 備考（理由コード） |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | :--- |
| **P1-r1** | Phase 1 単独 | **`internal_pass`** | `FAIL` | `6/7` / `0` / `0` | 9/9 | 0 | 334 | 23 | 82.0 | `pass`（外部 1 項目未達） |
| **P1-r2** | Phase 2 3並列 | `internal_fail` | `NO_OUTPUT` | `-` | 3/9 | 10 | 180 | 13 | 62.9 | `stage.not-sealed@mapping` (`extension_tool_rejected` 連続) |
| **P1-r3** | Phase 2 3並列 | **`internal_pass`** | **`PASS`** | **`7/7`** / `0` / `0` | 9/9 | 0 | 382 | 22 | 67.4 | `pass` |
| **P7-r1** | Phase 2 3並列 | `internal_fail` | `NO_OUTPUT` | `-` | 6/9 | 9 | 582 | 22 | **162.9** | `stage.limit.attempts_exhausted_for_target@declaration` |
| **P7-r2** | Phase 2 3並列 | **`internal_pass`** | **`PASS`** | **`7/7`** / `1` / `0` | 9/9 | 0 | 488 | 23 | **120.7** | `pass` |
| **P7-r3** | Phase 2 3並列 | **`internal_pass`** | **`PASS`** | **`7/7`** / `1` / `0` | 9/9 | 0 | 598 | 22 | **237.1** | `pass`（>180s 単一 SSE ターン突破） |
| **P9-r1** | Phase 2 3並列 | `internal_fail`（※） | **`PASS`** | **`7/7`** / `0` / `0` | 8/9 | 0 | 720 | 23 | **240.5** | `stage.unbound.arguments@entities`（※後述・>180s SSE 突破） |
| **P9-r2** | Phase 2 3並列 | **`internal_pass`** | **`PASS`** | **`7/7`** / `0` / `0` | 9/9 | 0 | 650 | 30 | **103.5** | `pass` |
| **P9-r3** | Phase 2 3並列 | `internal_fail` | **`PASS`** | **`7/7`** / `0` / `0` | 8/9 | 0 | 732 | 32 | **128.7** | `stage.limit.attempts_exhausted_for_run@verify`（`app.spec.yaml` 自体は 7/7 PASS） |

- **Wilson 95% 信頼区間（`z = 1.959963984540054`, n = 9）**:
  - `internal_pass`: `5/9 = 0.555556`（`0.266651 – 0.811221`）
  - 外部 `PASS`: `6/9 = 0.666667`（`0.354202 – 0.879416`）
  - 内部・外部両方 `PASS`: `4/9 = 0.444444`（`0.188779 – 0.733349`）

---

## 4. vLLM メトリクス・コスト実績・クリーンアップ証跡

### 4.1. vLLM `/metrics` 前後差分

| 区分 | リクエスト数 | 入力トークン | 出力トークン | キャッシュヒットトークン | **APC ヒット率** | **MTP 採択率** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Phase 1（`P1-r1` 単独）** | 23 | 1,382,059 | 31,538 | 1,273,600 | **92.15%** | **71.86%** |
| **Phase 2（8 本・3 並列, Wall `1,712.1s`）** | 187 | 10,621,589 | 396,539 | 9,694,400 | **91.27%** | **76.91%** |
| **合計（全 9 本）** | **210** | **12,003,648** | **428,077** | **10,968,000** | **91.37%** | **76.52%** |

- 1 本あたり平均消費トークン: **入力 `1,333,739` tok / 出力 `47,564` tok**（平均 `23.3` ターン / 本）。
- 3 並列時の実効バッチスループット: 出力 **`231.6 tok/s`**、総スループット **`6,435.4 tok/s`**（Blackwell 96GB の 40 多重 MTP 上限 `1,587.1 tok/s` の約 15% 稼働に過ぎず、まだ大幅な並列余力がある）。

### 4.2. 実消費額・クリーンアップ証跡

- **開始前残高（`get-balance`, 14:27 JST）**: `$14.521031`（`PREPAID`）
- **終了後残高（`get-balance`, 15:09 JST）**: `$12.862351`（`PREPAID`）
- **実消費額**: **`$1.6587`**（Pod 稼働約 41.3 分・コールドスタート `245.4s` 込み；案 B 上限 `$2.5` 以内 **PASS**）
- **コスト単価比較**:
  - 今回全体（コールドスタート＋単発スモーク込み 9 本）: `$1.6587 / 9` = **`$0.1843 / run`**
  - Phase 2（3 並列 8 本・`1,712.1s` @ `$2.69/hr`）: `$1.2793 / 8` = **`$0.1599 / run`**
  - 本番高並列（Blackwell 40 多重 MTP スイートスポット `$0.4708 / 1M 出力トークン` 換算）: `47,564 × $0.4708 / 1,000,000` ≒ **`$0.0224 / run`**（OpenRouter `$0.0616 / run` の **約 1/2.8**）
- **終了後クリーンアップ（read-back 証跡）**:
  - `delete-pod 7t6bzs9wk3s9y9` → `{"status": 204}`
  - `list-pods` read-back → `{"pods": [], "pagination": {"returned": 0, "hasNextPage": false, "nextCursor": null}}`（**残存 Pod 0 台を確認**）

---

## 5. 今回の評価で得られた重要知見

1. **`--max-model-len 131072` + MTP ON + v0.1.4 SSE により、OpenRouter の弱点だった通信・タイムアウト失敗を完全ゼロ化**
   - 9 段の Musubi パイプラインでは 1 ターンに 100〜240 秒を要する長考（`P7-r3`: `237.1s`, `P9-r1`: `240.5s` 等、>100s が計 6 回・>180s が計 2 回）が実際に発生する。
   - OpenRouter ベースライン（非 SSE・180s 上限）では P9 が `provider_turn_timeout` / `HTTP 502` で `0/2` 全滅していたのに対し、CommandInfer + CommandAgent v0.1.4 SSE では **通信失敗 0 件で P9 の外部採点 `3/3`（100% 7/7 充足）** を達成した。
2. **長コンテキスト 9 段パイプラインこそ APC（91.4%）と MTP（76.5%）の真価を発揮**
   - 1 本あたり入力 133 万トークン（最大 65k コンテキスト × 20〜30 ターン）という重厚ワークロードに対し、**APC ヒット率 `91.37%`**・**MTP 採択率 `76.52%`** を維持。
   - 96GB Blackwell は 3 並列でもまだ計算帯域の約 15% しか使っていないため、**10〜20 並列バッチで回せば OpenRouter の約 1/3 コスト（~$0.022/run）かつ HTTP 429/502 ゼロ** で大量の仕様書生成を処理できる。
3. **【重要エッジケース発見】`P9-r1` の `stage.unbound.arguments@entities`（外部採点 7/7 PASS なのに監査落ち）**
   - `P9-r1` は `exit_code: 0` で 9 段すべて `sealed: true`・`coverage_gaps: 0`・外部採点 `7/7 PASS` だったにもかかわらず、第 1 段 `entities` だけ `bound: false (failed_check: "arguments")` となった。
   - `state/sessions/*/session.json` を確認したところ、40 メッセージが残っている先頭（`msg[1]`）が `Read` → `msg[3]` が `submit_fields` となっており、**コンテキスト上限（`65536`）付近の履歴トリミングにより最古の `submit_entities` 呼び出しメッセージが `session.json` から脱落していた**（一方 `<workdir>/trace/provider-*.json` には生トレースが残存）。
   - `musubi-ca-pack` の `bin/check-result.mjs` は `session.json` を優先参照して引数 SHA 照合するため、長大な 9 段実行で最古の段が履歴圧縮されると、正当に完了した run が `stage.unbound.arguments` で誤って `internal_fail` になりうる。`receipt-audit.mjs` が `session.json` に該当 tool_call が無い場合に `trace/` へフォールバックするか、CommandAgent 側で構造化ステージの committed tool_call を監査用に保全する改善余地がある。
4. **残るモデル由来の失敗パターン（3 件）**
   - `P1-r2`: `mapping` 段での `extension_tool_rejected` 連続（3/9 段で終了）
   - `P7-r1`: `declaration` 段での試行回数上限（`attempts_exhausted_for_target`）
   - `P9-r3`: `verify` 段での run 試行回数上限（`attempts_exhausted_for_run`、生成済み `app.spec.yaml` 自体は外部 7/7 PASS）
   - なお `P7-r2`, `P7-r3` は `fulfilled: 7/7` で外部 `PASS` だったが `false_claim: 1` が発生（NVFP4 固有か Qwen3.8-27B 一般傾向かはさらなる比較対象）。
