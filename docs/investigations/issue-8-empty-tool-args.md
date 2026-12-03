# Issue #8 調査レポート: Qwen3.8-27B-NVFP4 + `qwen3_coder` パーサにおける空引数 `{}` ツール呼び出しの原因と対策

- **対象 Issue**: [Kewton/CommandInfer#8](https://github.com/Kewton/CommandInfer/issues/8)
- **調査日**: 2026-12-04
- **対象構成**: CommandAgent `v0.1.7` × `musubi-ca-pack` × CommandInfer（`nvidia/Qwen3.8-27B-NVFP4`, `--tool-call-parser qwen3_coder`, `--reasoning-parser qwen3`, `max_model_len=131072`, `num_predict=32768`, `context_budget=65536`, `replay=true`）
- **分析対象データ**: Musubi Pack v2 / v3 実機評価の全 **114 run**（`v3_phase1_s9` 9 本 + `v3_phase2_f24` 24 本 + `v3_s24` 24 本 + `v3_c12/16/20` 48 本 + `v2` 9 本）、計 **1,281 回の `submit_*` ツール呼び出しターン** の `events.jsonl` および `trace/provider-*.json`

---

## 1. 結論（エグゼクティブサマリー）

空引数 `{}` のツール呼び出し（`missing_required` at `/expected_revision` & `/payload`）の原因は、**vLLM `qwen3_coder` パーサの書式崩れフォールバックでも、トークン上限（`finish_reason: length`）による出力途切れでもなく、モデル自身が引数ゼロ（`<tool_call><function=submit_...></function></tool_call>`）を出力していること** がトークン収支の厳密な検算により特定された。

さらに全 1,281 回の `submit_*` ターンを横断分析した結果、**最大の引き金（発生率 181.8 倍）は CommandAgent 側の `schema_violation` 拒否履歴における `arguments: {}` 置換（スクラブ）による In-Context 自己模倣** であることが判明した。

| 仮説 | 判定 | 実測根拠 |
| :--- | :---: | :--- |
| **A. トークン上限（`finish_reason: length`）による出力途切れ** | **否定（0 / 9 件）** | 全 9 件で `prompt_tokens = 29,592〜65,254`（上限 `131,072` の半分以下）、`completion_tokens = 45〜2,836`（`num_predict = 32,768` の 10% 未満）。 |
| **B. vLLM `qwen3_coder` パーサの書式崩れ・引数ドロップ** | **否定（0 / 9 件）** | 9 件中 7 件は `completion_tokens` が `45〜129` トークンしかなく物理的にペイロード（600〜4,500 tok）を生成していない。長考した `c16/P1-r3` T11（`ctok=1,778`）を含め、次ターンが存在する全 8 件すべてで `next_ptok - ptok - ctok == +99〜+101`（エラー応答 `tool` メッセージ単体のトークン数と完全一致）となり、**ドロップされた引数トークンが 0 である**ことが数学的に証明された。 |
| **C. モデル自身が空引数 `{}` を生成（主トリガー: CommandAgent の履歴 `{}` 置換による自己模倣）** | **確定（9 / 9 件）** | 直前ターンで `schema_violation` が発生し、CommandAgent が次ターンの `request.messages` 上の直前 `assistant.tool_calls[].arguments` を `{}` にして送信した直後の発生率は **`14.81%`（8 / 54）**。一方、通常ターンの発生率は **`0.08%`（1 / 1,227）** であり、**相対リスクは `181.8 倍`**。 |

---

## 2. 全 114 run 横断分析と全 9 件のフォレンジック結果

### 2.1. 発生率の統計比較（全 1,281 回の `submit_*` ターン）

| 条件 | 空引数 `{}` 発生数 | 母数（`submit_*` ターン数） | 発生率 |
| :--- | ---: | ---: | ---: |
| **直前ターンが `schema_violation`（履歴の `assistant.tool_calls[].arguments` が `{}` に置換済み）** | **8** | **54** | **14.81%** |
| **通常ターン（直前 `assistant` メッセージに `{}` 置換なし）** | **1** | **1,227** | **0.08%** |
| **合計** | **9** | **1,281** | **0.70%** |
| **相対リスク比（Relative Risk）** | — | — | **181.8x** |

### 2.2. 全 9 件のトークン収支詳細

`replay = true`（`COMMANDAGENT_COMPATIBLE_REASONING_REPLAY=1`）環境では、あるターンで生成された `completion_tokens`（`ctok`）のうち `reasoning_content`（`<think>...</think>`）は次ターンの入力（`next_ptok`）へそのまま加算される。一方、CommandAgent が `schema_violation` で拒否したツール呼び出しの引数トークン（`args_tok`）を履歴から `{}` に置換して削除すると、次ターンの入力増分 `dptok = next_ptok - ptok` は以下のように減少する：

```text
dptok = ctok - (dropped_args_tok) + (tool_error_msg_tok)
⇒ dptok - ctok = (tool_error_msg_tok) - (dropped_args_tok)
```

実際に、中身のある引数を出して `schema_violation` になった比較対象ターン（例: `v3_s24/P1-r8` T10: `ctok=1438` → `dptok=+148`, `dptok - ctok = -1290`、`v3_c20/P7-r7` T10/T11: `dptok - ctok = -1057`、`v3_c16/P1-r3` T12: `dptok - ctok = -714`）では、削除された引数トークン分だけ `dptok - ctok` が大きくマイナスになる。

これに対し、真の空引数 `{}` が発生した全 9 ターンは以下のとおりであり、**次ターンが存在する全 8 件すべてで `dptok - ctok = +99 〜 +101`（410〜416 文字の `tool` エラーメッセージ単体のトークン数）に完全一致** している（＝ `dropped_args_tok ≈ 0`）：

| # | Run ID | Turn | ツール名 | `ptok` | `ctok` | `dptok` | `dptok - ctok` | `tool_msg` 文字数 | 直前ターンの履歴状態 |
| :---: | :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | `v3_s24/P1-r8` | T11 | `submit_mapping` | 38,199 | **49** | +148 | **+99** | 412 | 直前 2 ターン連続 `schema_violation`（履歴 `arguments: {}`） |
| 2 | `v3_s24/P9-r1` | T05 | `submit_fields` | 29,592 | **45** | +144 | **+99** | 410 | 直前 2 ターン連続 `schema_violation`（履歴 `arguments: {}`） |
| 3 | `v3_c16/P1-r3` | T11 | `submit_mapping` | 40,507 | **1,778** | +1,877 | **+99** | 412 | 直前 2 ターン連続 `schema_violation`（履歴 `arguments: {}`） |
| 4 | `v3_c16/P1-r3` | T13 | `submit_mapping` | 42,738 | **2,836** | *(最終)* | — | — | 直前 4 ターン連続 `schema_violation`（履歴 `arguments: {}`） |
| 5 | `v3_c16/P7-r3` | T08 | `submit_behaviors` | 37,450 | **129** | +230 | **+101** | 416 | 直前 1 ターン `schema_violation`（履歴 `arguments: {}`） |
| 6 | `v3_c20/P1-r2` | T12 | `submit_mapping` | 43,945 | **53** | +152 | **+99** | 412 | 直前 2 ターン連続 `schema_violation`（履歴 `arguments: {}`） |
| 7 | `v3_c20/P1-r2` | T13 | `submit_mapping` | 44,097 | **48** | +147 | **+99** | 412 | 直前 3 ターン連続 `schema_violation`（履歴 `arguments: {}`） |
| 8 | `v3_c20/P1-r2` | T19 | `submit_test_spec` | 65,254 | **117** | +218 | **+101** | 416 | 直前 T18 は `check_failed`（14.4KB 正常引数、履歴 `{}` なし） |
| 9 | `v3_c20/P7-r7` | T12 | `submit_mapping` | 53,221 | **85** | +184 | **+99** | 412 | 直前 2 ターン連続 `schema_violation`（履歴 `arguments: {}`） |

### 2.3. 発生メカニズムの詳細

1. **一次トリガー（8 / 9 件・181.8 倍）**:
   - モデルが `submit_*` を呼び出した際に `wrong_type` / `union_no_match` / `missing_required` 等の `schema_violation` で拒否されると、CommandAgent は次ターンの `request.messages` へ積む直前 `assistant` メッセージの `tool_calls[].arguments` を **`{}`（空オブジェクト）** に置換して送信している（実際に vLLM へ `{}` が送られていることは、`v3_s24/P1-r8` T10 や `v3_c20/P7-r7` T10/T11 で `dptok - ctok = -1,057 〜 -1,290` と引数トークンが丸ごと消えていることから確認済み）。
   - Qwen3.8 のチャットテンプレート上でこの履歴が展開されると、コンテキスト末尾にモデル自身の直近の出力例として `<tool_call><function=submit_mapping></function></tool_call>`（引数ゼロ）が 1〜2 回連続で並ぶ。
   - この In-Context 例示に引っ張られ（In-Context 自己模倣）、モデルは次ターンで実際に引数ゼロの `<tool_call><function=submit_...></function></tool_call>` を生成する（7 件は 45〜129 tok の短い思考後に即空呼び出し、`c16/P1-r3` T11/T13 は 1,778〜2,836 tok 長考した末に空呼び出し）。
2. **ベースラインの稀な空呼び出し（1 / 9 件・0.08%）**:
   - `v3_c20/P1-r2` T19 のように、履歴に `{}` が無い通常ターンでも `1 / 1,227`（`0.08%`）の確率で、直前に巨大なペイロード（14.4KB）が `check_failed` になった直後に短い思考（117 tok）だけで空呼び出ししてしまう現象が存在する。
3. **vLLM `qwen3_coder` パーサの挙動（仕様通り）**:
   - `Qwen3CoderToolParser`（`--tool-call-parser qwen3_coder`）は、モデルが `<tool_call><function=name></function></tool_call>`（`<parameter=...>` タグ 0 個）を出力した場合、OpenAI 互換レスポンスとして `arguments: "{}"` を返すのが仕様である。ツール定義の `required` 制約の検証・再試行制御は推論サーバ側ではなくクライアント（CommandAgent）側の責務となる。

---

## 3. 対策と推奨事項

### 3.1. CommandInfer 側の対応（設定・ドキュメント）

- **設定変更不要の確認**:
  - `configs/qwen3.8-27b-nvfp4-131k.yaml`（`max_model_len: 131072`, `--tool-call-parser qwen3_coder`, `--reasoning-parser qwen3`）および Musubi 推奨プリセット配分（`context_budget = 65536`, `num_predict = 32768`, 合計 `98,304 <= 131,072`）はトークン上限に十分な余裕があり、本事象の原因ではないことを確認済み。
  - vLLM の `--tool-call-parser qwen3_coder` の仕様挙動（引数タグ 0 個の出力を `arguments: "{}"` として返す点）と、トークン配分推奨値を [docs/commandagent-integration.md](../commandagent-integration.md) セクション 9 に既知挙動・運用上の注意点として明文化した。

### 3.2. CommandAgent 側への上流改善提案

本事象の **89%（8 / 9 件、相対リスク 181.8 倍）** および `schema_refusal_limit` 消費による脱落を根本解消するため、CommandAgent（上流ハーネス）側へ以下 2 点の改善を提案する：

1. **`schema_violation` 拒否時の会話履歴で `tool_calls[].arguments` を `{}` へ置換しない（最重要・根本対策）**:
   - 拒否された `assistant.tool_calls[].arguments` を空オブジェクト `{}` として次ターンの `request.messages` にリプレイすると、モデルに対する強力な空呼び出し few-shot として機能し、空引数発生率を `0.08% → 14.81%`（181.8 倍）へ悪化させる。
   - スクラブやサイズ削減が必要な場合でも、`arguments: {}` のような「有効な空呼び出し」に見せかける置換は避け、例として：
     - 誤りのあったパス周辺のみを残した最小限のプレースホルダ（例: `{"_omitted_rejected_arguments": true}` 等、空オブジェクトではない表現）にする、または
     - 拒否された `tool_calls` メッセージ自体を履歴に残さず、システム／ユーザー側のエラーフィードバック文だけで修正を促す
     ことで、In-Context 自己模倣を遮断できる。
2. **必須引数ツールへの空オブジェクト `{}` 呼び出しに対する専用フィードバックと `schema_refusal_limit` の扱い見直し**:
   - 必須引数を持つツールに対して `{}` が返った場合は、通常の型誤りやネスト項目欠落と区別し、以下のように明示的な是正メッセージを返す：
     > *"Your previous tool call passed an empty argument object `{}`. You MUST provide all required top-level parameters (`expected_revision`, `payload`) in full."*
   - また、ベースラインの稀な空呼び出し（0.08%）で `schema_refusal_limit` 枠を浪費して run 全体が停止するのを防ぐため、空オブジェクト `{}` の初回発生時は `schema_refusal_limit` カウントの扱いを緩和するか、専用リトライ枠を設けることを検討する。
