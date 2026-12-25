# 実行環境（プロバイダ）の作り方と選び方

CommandInfer の実行環境は `ComputeProvider`（`commandinfer.providers.base`）を共通の契約として、
4 つの方法で追加できます。この手引きは、どの方法を選ぶか、費用の安全装置として必ず守ること、
Python ファイルで実行環境を書く方法、そして自分の実装に契約テストを当てる方法をまとめます。

## 4 つの方法の選び方

| 方法 | 用途 | 指定方法 | 特徴 |
| :--- | :--- | :--- | :--- |
| 接続のみ（`endpoint`） | すでに動いている OpenAI 互換サーバーに接続する | `--provider endpoint --endpoint-url ... --served-model-name ...` | 起動・停止を CommandInfer は行わない。費用は `$0` として扱う |
| 設定の上書き | モデル設定・GPU 単価表（`rates.yaml`）だけを変更したい | `$COMMANDINFER_CONFIG_DIR/configs/<name>.yaml`、`rates.yaml`、`--config` | 既存プロバイダ（既定は `runpod`）の設定を上書きする。プロバイダ自体は書かない |
| YAML コマンド型（`command`） | クラウドの CLI やシェルスクリプトで起動・状態確認・停止を行う | `providers/<name>.yaml`（`kind: command`）を `--provider <name>` | パッケージも Python も書かず、外部コマンドの argv だけで完結する |
| Python ファイル（`python`） | コマンド型では表現できない細かい制御を Python で書きたい | `--provider ./my_provider.py:MyProvider`、または `providers/<name>.yaml` の `python` 定義 | `ComputeProvider` の子クラスを直接使う。パッケージ化（entry points）は不要 |

迷ったら、まず「設定の上書き」、次に「YAML コマンド型」を検討し、それでも足りないときに
Python ファイルを使ってください。外部パッケージからの追加（entry points）は保留中です。

## 費用の安全装置として必ず守ること

どの方法でも、次の点を守ってください（5 は Python 型だけの規則です）。CommandInfer はこれらを
前提に、予算上限・時間上限・状態の記録・失敗時の停止確認を行います。

1. **例外時の停止（必ず止める）**
   - `provision` がインスタンス ID を返した時点で回収責任が始まります。待機・子プロセスの実行・
     ツールの呼び出しのどこで失敗しても、例外・中断を含めて必ず `terminate` に到達させます。
   - Python の実装では `ComputeProvider.managed_instance` の既定実装を使うことになります。
     `managed_instance` は上書きできず、CommandInfer が `provision` の直後に `on_provisioned`、
     準備完了後に本体、`finally` で `terminate` を呼びます。自分で `try/finally` を重ねる必要は
     ありません。
   - 停止を確認できないときは `TerminationError` を送出し、インスタンス ID と手動の削除方法を
     メッセージに含めてください。CommandInfer は状態レコードを残したまま終了コード 1 にします。
   - Python の実装では、`provision` は空でない文字列の `instance_id` を返してください。
     CommandInfer はこの ID を `provision` の直後に一度だけ（利用者のプロパティを呼ばずに）読み、
     記録・タイマー・停止・費用の照会まで同じ値を使います。準備完了までに
     `InstanceInfo.instance_id` が書き換わったことを検出すると、確定した ID のインスタンスを止めて
     失敗します。本体（子コマンド・バッチ・ベンチ）が始まった後に書き換わっても、費用の照会と
     停止には確定した ID を使い続けます。ID が空・空白だけ・文字列でないときは停止先を特定
     できないため、CommandInfer は待機・記録・停止のどれも行わず、手で確かめるよう案内して
     終了コード 1 にします。
   - **確保の途中で失敗したときの片付けは実行環境の責任です。** `provision` の中で課金対象を作った
     のに例外を投げる、または正しい ID を返せない場合、CommandInfer にはその対象を止める手段が
     ありません。`provision` の中で失敗したら、作りかけのものを自分で削除してから例外を投げてください。
2. **冪等な停止**
   - `terminate(instance_id)` は同じ ID に対して複数回呼ばれても壊れないようにしてください。
     すでに消えている場合は成功（何もしない）として扱い、二重停止で失敗にしないでください。
   - 停止は「停止（pause/stop）」ではなく「削除（terminate/delete）」です。費用を止める操作を
     行ってください。
3. **秘密情報の宣言（`secret_env` / `secret_env_names()`）**
   - 秘密の値を環境変数で受け取る場合は、クラスの `capabilities.secret_env` に名前を宣言して
     ください。Python 型では `secret_env_names()` を上書きできません（読み込み時に終了コード 2）。
     渡さない変数は、クラスの `capabilities.secret_env` と YAML の宣言だけで、コマンドの開始時に
     決まります。設定によって名前を変えることはできないので、使いうる名前を全て宣言してください。
   - 宣言した名前と `RUNPOD_API_KEY` / `HF_TOKEN` は、子プロセスとコンテナの環境から常に除去
     されます。秘密の値そのものをログ・状態ファイル・エラーメッセージに出力しないでください。
   - YAML の Python 定義では、最上位に `secret_env` を書けます。この場合も読み込まずに変数名を
     収集し、子プロセスとコンテナから除去します。
   - `COMMANDINFER_` で始まる名前は、Python 型では `secret_env`・`capabilities.secret_env` の
     どちらでも拒否されます（子プロセスから除去できないため）。
   - `capabilities.secret_env` は、空でない文字列だけを並べたタプルかリストにしてください。
     文字列そのもの（1 つだけのタプルで末尾のカンマを忘れた `("MY_TOKEN")` など）、ジェネレーター
     などの一度しか読めないもの、文字列以外の要素は、読み込み時に終了コード 2 で拒否されます。
   - 状態ファイルの記録（確保の直後の先行記録と準備完了後の記録）には、選んだ YAML 定義の
     `secret_env` とクラスの `secret_env` を合わせた名前を（空でも）記録します。`--instance-id`
     での `exec`・`batch`・`status`・`down` では、記録の名前・今の選んだ定義の名前・読み込んだ今の
     クラスの名前・全 YAML の名前を合わせて子プロセス（同じコマンドで動く command 型の制御コマンドを
     含む）から除去します。全 YAML の一覧を取れなくても、選んだ定義とクラスの名前は除去されます。`up` の後で宣言を消しても除去は続き、名前が変わったことで
     拒否はしません（`down` も名前の違いでは止めません）。
   - Python 型と `command` 型が同じ秘密の変数名を宣言している場合、その名前を自分の `secret_env` に
     宣言している `command` 型自身の制御コマンド（`status`・`terminate`）には、その名前を渡します
     （`command` 型どうしの既存の動きと同じです）。推論とバッチの子プロセスからは、Python 型の記録・
     定義・クラスが宣言した名前も `command` 型の名前も常に除去されます。
4. **課金ありなら `managed_lifecycle=True`**
   - `capabilities.billing=True`（既定）のときは `managed_lifecycle=True` でなければなりません。
     課金が発生する実行環境が停止を保証しない組み合わせは、読み込み時に終了コード 2 で拒否されます。
   - 無償の実行環境だけ `billing=False` にできます。`hourly_rate()` を上書きする場合は、実際の
     課金に合わせた有限・非負の値を返してください。課金ありの Python 型では、`max_runtime_seconds`・
     `idle_timeout_seconds`・`batch --max-budget-usd` から計算した時間上限が手元のタイマーでも
     効きますが、CLI のプロセスが終了した後（`up` の後）はタイマーが効きません。手動の停止と
     クラウド側の上限も併用してください。
5. **`billing`・`managed_lifecycle`・`secret_env` はクラスに固定値で書く**
   - Python 型では、この 3 つはクラス本体に直接書いた `capabilities` の値だけを読みます（親クラス
     から受け継いだ値は使いません）。`billing` と `managed_lifecycle` は `True` か `False`
     （`0`・`1`・`None`・文字列などは不可）、`secret_env` は上の 3 のとおりです。違えば読み込み時に
     終了コード 2 で、何も確保しません。環境変数などで値を変えず、固定値で書いてください。
   - 停止の責任・状態の記録と ID の衝突確認・課金・タイマー・費用の上限・単価の事前確認・秘密の
     変数の除去は、どのコマンド（`up`・`exec`・`batch`・`bench`・`--reuse`・`status`・`down`）でも
     クラスの値だけで決めます。
   - インスタンスの `capabilities`（`__init__`・`provision()`・`wait_until_ready()` などで差し替えた
     もの）でこの 3 つを変えると、拒否されます。照合はインスタンスの作成直後、確保の直前、確保の
     直後（待機の前）、準備完了後に記録を書く前に行います。起動の前なら終了コード 2 で何も確保せず、
     起動の後なら確保したものを停止してから終了コード 2 になります。`down`（`down --all` を含む）
     では、停止の前に（ほかの実行環境の記録も含めて）何も停止せずに終了コード 2 になり、記録は
     残ります。また、`status` では `endpoint_for_record()` の呼び出し後（例外を送出したときを含む）
     にも照合し、違反していればそのインスタンスを表示せずに終了コード 2 にします（記録は残ります）。
     `exec`・`batch` では `get_cost_estimate()` の呼び出し後（例外を送出したときを含む）にも照合し、
     違反していればインスタンスを停止してから終了コード 2 にします（`batch` では新規タスクの投入を
     ただちに止め、実行中のタスクは `--drain-timeout` まで待ってから停止します。停止自体を確認
     できない場合はほかの停止失敗と同じく記録を残して終了コード 1 です）。`default_concurrency` など
     ほかの項目は、インスタンスで変えても構いません。
   - 記録には、確保したときの `managed_lifecycle`・`billing` も残します。`down`・`status`・
     `--reuse` は、記録の値と今のクラスの値を照合し、違えば（`up` の後でクラスの宣言を変えた
     場合など）何も停止・再利用せずに終了コード 2 になり、記録は残ります。実際のインスタンスを
     プロバイダの管理画面で確かめてから、記録を扱ってください。値のない古い記録は従来どおりです。
   - Python 型の記録には `provider_kind: "python"` も残します。`down`（`--all` を含む）・`status`・
     `--instance-id` での再利用で、その記録の定義が今は Python 型でなくなっていれば（同じ名前の
     YAML を command 型に書き換えた、定義を消したなど）、利用者のコードを読み込まず、何も停止・
     再利用せずに終了コード 2 になり、記録は全て残ります（`down --all` のほかの実行環境の記録も
     止めません）。この情報は拒否にだけ使い、`provider_kind` のない古い記録は従来どおりです。
   - `provider_kind: "python"` の記録で `provider` が欠けている・空・文字列でない場合も、既定の
     runpod として扱わずに同じく終了コード 2 になり、記録は残ります。
   - 同じ名前の定義を command 型などに変えた後の新しい確保で、Python 型の記録と同じ ID が返った
     場合は、衝突として扱い、その記録を上書きしません。
   - YAML で選んだ Python 型の記録には、確保したときの参照先（正規化したファイルのパスとクラス名）
     も残します。`down`・`status`・再利用で、今の YAML がほかのファイルやクラスを指していれば、
     利用者のコードを読み込まずに終了コード 2 になり、記録は残ります。同じファイル・同じクラスの
     中身の更新や秘密の変数名の変更は構いません。記録の参照先から読み込むことはありません。
     状態ファイルにはこのパスが入るので、共有しないでください。参照先のない古い記録は従来どおりです。
   - 新しい確保で同じ ID が返り、その ID の Python 型の記録がほかのファイルやクラスで確保されたもの
     なら、衝突として扱い、元の記録を上書きしません（何も待機・停止しません）。
   - command 型・runpod 型の停止や片付けで記録を消すとき、その間に同じ ID で Python 型の記録が
     作られていれば、その記録は消さずに残します（`down` では警告も出します）。
   - 同じ ID の再確保で、記録に残った `billing`・`managed_lifecycle` と新しい値が違えば、同じ
     ファイル・クラスでも衝突として扱い、元の記録を上書きしません。
   - Python 型の記録には、確保ごとに CommandInfer が生成した `python_provision_id` も残します。
     同じ参照先・同じ ID・同じ作成時刻でも、別の確保の記録と区別するためです。この ID は仮記録から
     準備完了の記録へそのまま引き継ぎます。
   - Python 型の記録を準備完了で更新するときや停止後に消すときは、名前と作成時刻に加えて、
     型・確保したときの参照先・この `python_provision_id` も一致する自分の記録だけを扱います。
     この ID を持たない古い記録どうしは、従来どおり名前と作成時刻などで比較します。

## Python ファイルの実行環境

> **試験的な機能（experimental）です。** Python ファイルの実行環境（`python` プロバイダ）は、
> 今後の版で動きが変わることがあります。

### 直接指定と YAML 定義

手元の Python ファイルに `ComputeProvider` の子クラスを書き、次のどちらかで指定します。

```bash
# 1. ファイルとクラスを直接指定する
commandinfer provider check ./my_provider.py:MyProvider
commandinfer up --provider ./my_provider.py:MyProvider --config qwen3.8-27b
commandinfer exec --provider ./my_provider.py:MyProvider -- <command> [args...]

# 2. 利用者の設定フォルダに登録して名前で選ぶ
#    $COMMANDINFER_CONFIG_DIR/providers/my-python.yaml（既定: ~/.config/commandinfer/providers/）
commandinfer provider check my-python
commandinfer up --provider my-python --config qwen3.8-27b
```

YAML の書き方（`kind: python` が正規の書き方、`kind` を省略して `python:` だけでも可）:

```yaml
kind: python
python:
  path: ./providers/my_provider.py   # 相対パスはこの YAML のあるディレクトリ基準
  class: MyProvider
secret_env:                          # 最上位に書ける（読み込まずに除去対象へ追加）
  - MY_PROVIDER_TOKEN
```

- 定義名は `command` 型と同じ安全な識別子（`^[a-z0-9][a-z0-9_-]{0,63}$`）のみです。
- `python:` とコマンド型のキー（`provision` / `status` / `terminate` / `timeout_seconds` /
  `hourly_cost_usd` / `api_key_env` / `env`）の混在、`kind` と中身の食い違い、`python:` の
  `path`・`class` 以外のキー、`api_key_env`、`command:<name>` で Python 型を指す指定は、
  読み込まずに終了コード 2 で拒否されます。
- `path` の相対パスは、カレントディレクトリではなく **その YAML ファイルのあるディレクトリ** を
  基準に解決します。`~` は展開されます。
- 解決した実体パスは `.py` で終わる通常のファイルでなければなりません（`.pyc`・`.so`・`.txt`
  などやディレクトリは読み込まずに終了コード 2）。シンボリックリンクは実体の絶対パスに解決し、
  その実体パスで記録します。
- 解決の順番は `command:<name>` → `.py:<class>` の直接指定 → 登録済み → 同梱 → 設定フォルダの
  `<name>.yaml` です。
- 直接指定は `rsplit(":", 1)` の左辺が `.py` で終わるときだけファイルを読み込みます。それ以外は
  任意のファイルを読み込みません。
- Python の実行環境には固有の CLI オプションを追加できません。`add_cli_arguments` を実装できない
  ためです。GPU 種別の既定や RunPod の `--volume-id`・`--cloud-type` に当たる設定は、環境変数や
  実行環境自身の設定ファイルから読み込んでください。共通の引数（`max_runtime_seconds`・
  `idle_timeout_seconds`・`vllm_api_key`・`terminate_on_exit` など）は `__init__` が受け取れる
  引数だけが渡されます。

### クラスとファイルに求めること

読み込み前後の検査に失敗すると終了コード 2 になります（モジュールのトップレベルは検査でも
実行されるため、下記の警告と合わせて注意してください）。

- `ComputeProvider` の子クラスであること（`ComputeProvider` 自身、抽象メソッドが残っている
  クラスは不可）。
- `name` を空にしないこと。同梱の実行環境（`runpod` / `endpoint`）と同じ `name` も不可。
- `capabilities` を **指定したクラスの本体に直接** 宣言すること（`ProviderCapabilities(...)`）。
  親から継承した値は使いません。`billing`・`managed_lifecycle` は `True`/`False` の固定値で、
  課金契約（`billing=True` なら `managed_lifecycle=True`）を満たすこと。
- `add_cli_arguments`・`validate_cli_args`・`managed_instance`・`secret_env_names` を上書き（継承を含む）していない
  こと。これらは CommandInfer が費用の安全装置（時間上限、先行記録、使用中の印、停止の確認、
  子プロセスの環境）を必ず効かせるための入口です。継いだクラスも含めて解決後のメソッドが
  `ComputeProvider` のものと違えば終了コード 2 になります。CLI オプションを持つ組み込みの実行
  環境（`runpod` や `command` 型）を継ぐことはできません。組み込みを使いたいときは、継ぐのでは
  なく中で作って委ねてください（たとえば `EndpointProvider(...)` を自分のクラスの `provision`・
  `wait_until_ready`・`terminate` から呼ぶ）。`--volume-id`・`--cloud-type` に当たる設定は
  環境変数などで渡します。
- クラス名が Python の識別子であること、パスが通常のファイルであること。`~`・相対パス・
  シンボリックリンクは実体の絶対パスに直してから使います。
- `capabilities.secret_env` に `COMMANDINFER_` で始まる名前を含めないこと。
- 構文の誤りや実行時の例外は、パスと例外の種類を示して終了コード 2 にします。例外の本文は秘密の
  値を含みうるため表示しません。`Ctrl+C` はそのまま呼び出し側へ伝わります。`sys.path` は変更しません。
- インスタンスを作れないときは、起動前なら終了コード 2 です。`__init__` や `from_cli_args` で
  `ProviderConfigError` を投げると終了コード 2 になり、そのメッセージ（先頭 200 文字）が表示
  されます。それ以外の例外は型だけが表示されるので、秘密の値をメッセージに入れないでください。
- `from_cli_args` が返すインスタンスは、検査したクラスそのもの（またはその子クラスで、禁止されて
  いるメソッドを上書きしていないもの）でなければなりません。子クラスとインスタンスの `name` も
  空でなく、同梱の実行環境（`runpod` / `endpoint`）の名前でもない必要があります。関係のない
  クラスのインスタンスを返した場合は、確保・照会・停止の前に CommandInfer 自身のエラーメッセージを
  出して終了コード 2 で拒否します（`up`・`exec`・`batch`・`status`・`down`・`bench --provision`）。
- `__init__` が受け取れる引数だけが渡されます。引数なしの簡単なクラスでも動きます。
- プロバイダーが `from_cli_args` を上書きしない場合、共通の引数は `__init__` の引数に合わせて
  絞って渡されます。

### 警告と読み込みのタイミング

利用者のコードを実行する直前に、標準エラーへ次の 1 行を出します（読み込みパスとクラス名。
ホームの下は `~` で表します）。

```text
WARNING: executing user Python code from <パス> (class <クラス名>)
```

- 直接指定・YAML 経由のいずれでも出ます。
- 同じ CLI 呼び出しの中では、モジュールの実行は実体のパスごとに 1 回、クラスの検査は記録名ごとに
  1 回で、結果を使い回します（同じファイルを直接指定と YAML 名で参照しても、同じファイルの
  2 つのクラスでも、モジュールの実行は 1 回です）。2 段の引数解析でも二重実行しません。
- ヘルプ・一覧（`available_providers()` など）・秘密の変数の走査・`config` では読み込みません。
  `exec` の引数の区切りを決める処理でも読み込みません。Python 型には固有のオプションがない
  ため、`--provider` の後に実行環境固有のオプションを書く必要はありません。
- `provider check` も読み込みとクラスの検査だけを行い、**トップレベルコードは実行されます**。
  インスタンスの作成・起動・通信はしません。`--dry-run` も同じ動作です。トップレベルに副作用を
  書く場合は安全なものにしてください。
- `provider check` は `command:<name>` で Python 型の YAML を指すと読み込まずに終了コード 2 に
  します。
- 同じプロセスで `main()` を 2 回呼ぶと、呼び出しごとにキャッシュを空にして読み直します。

### 状態ファイルと直接パスの承認

状態ファイル（`.commandinfer/instances.json`）は信頼境界の外になり得ます。そのため、
レコードの `provider` が `.py:` 形式の直接パスであっても、状態ファイルの値だけで Python ファイルを
自動的に読み込んで実行することはありません。

- 直接指定のレコードは `<実体の絶対パス.py>:<クラス>` で記録し、YAML 経由は YAML の名前を記録します
  （クラスの `name` 属性は記録に使いません）。
- `status` / `down` / `down --all` / `exec`・`batch` の再利用で、レコードが直接パスの Python 実行環境を
  指している場合、`--provider` で今回明示した正規化済みパスとクラス名の組がレコードの生の文字列と
  完全に一致するときだけ読み込みます。記録を正規化してから比べることはしません。相対パス・`~`・
  シンボリックリンクの記録、別クラス、`--provider` 無指定のときは、何も読み込まず（停止もせず）
  終了コード 2 にし、正規化した絶対パスを示して明示的に指定する方法を案内します。
- 直接パスの記録が 2 種類以上ある `down --all` は、まとめて読み込まず・停止せず終了コード 2 にし、
  インスタンスごとに指定する方法を案内します。
- 利用者の設定フォルダ（`COMMANDINFER_CONFIG_DIR/providers/<name>.yaml`）に事前登録済みの
  安全な YAML 名は、状態レコードから解決できます。ただし必ず標準エラーへ警告を出し、扱うのは
  その定義だけです。
- `api_key_env` を持つ Python 型の記録は改ざんとみなし、再利用を拒否して終了コード 2 にします。
- `down --all` で、1 件でも承認されない Python 型の記録があれば、何も読み込まず、何も止めずに
  終了コード 2 にします。
- `--provider` を指定せずに Python 型の状態を扱う `--instance-id ""` や空の ID は、Python 型では
  終了コード 2 にします（新規起動へは進みません）。
- #45 の先行記録・使用中の記録・停止の確認は Python 型にも同じく効きます。`exec` / `batch` の
  停止の失敗はコマンド型と同じく、ID と手動の削除方法を示して終了コード 1 にし、記録を残します。
- `exec` / `batch` の再利用・`status` / `down` では、対象の記録を読み込まずに全件照合し、承認されて
  から初めて読み込みます。`--reuse` で ID を指定しない場合も、使用中の記録を除いた候補の全件で
  直接パスの承認を先に行い、1 件でも承認されなければほかの候補を選ばず終了コード 2 にします。

### 時間の上限・秘密情報・検査の順番

- 課金あり（`billing=True`）の Python 型では、`provision` の後に `max_runtime_seconds`・
  `idle_timeout_seconds`、`batch --max-budget-usd` から計算した時間上限のタイマーを張り、時間が
  来たら `terminate` します。タイマーが停止を始めた後は、子コマンド・バッチ・ベンチの本体へ
  進まずに終了コード 1 にします。CLI のプロセスが終わった後はタイマーが効きません。
- 管理対象でない（`managed_lifecycle=False`）実行環境では、CommandInfer は `terminate` を呼びません。
- プロバイダのメソッド（`provision`・`wait_until_ready`・`terminate` など）が投げた例外は、
  `PythonProviderValidationError` なども含めて種類の名前だけを表示し、本文は表示しません（秘密の
  値を含みうるため）。CommandInfer 自身の検査のメッセージはそのまま表示します（インスタンスを
  作るときの `ProviderConfigError` は上のとおりです）。
- `provision` が返した `InstanceInfo.api_key` は、記録・表示・子プロセスへの受け渡し・通信より前に
  管理用の認証情報と照合します。準備完了後にもう一度検査し、その時点の値の写しだけを使います。
- 停止が確定しないまま例外が抜けたときは、記録を残し、ID と
  `commandinfer down <id> --provider <shlex.quote したキー>` を示して終了コード 1 にします。
- `provision` の応答を記録・表示する前の先行記録には、URL とキーを保存しません。準備完了後の検査と
  記録の更新が通ってから再利用できる記録にします。
- 先行記録は `InstanceInfo` の静的な値（インスタンスの属性と `__slots__`）だけで作り、利用者の
  プロパティは呼びません。準備完了の後の記録の単価・GPU・作成時刻などは、その時点の実際の属性から
  取り直します（`metadata["hourly_rate_known"] is False` なら単価は不明として記録します）。
- 準備完了の後に記録を更新・削除するとき（`down` を含む）は、その ID の記録がまだ自分の書いた
  （`down` では承認した）記録かを確かめ、別の記録に置き換わっていれば更新も削除もしません。
- 単価（`hourly_cost_usd`）が負・無限大・NaN・数値でないときは、不明として記録します。
  `batch --reuse --max-budget-usd` は、記録の単価が不明または負なら再利用しません（既知の `0.0` は
  使えます）。

### やってはいけない書き方

Python の実行環境は、利用者が自分で書いて実行を指定するコードです。CommandInfer は、普通の書き方で
起こること（メソッドが例外を投げる、値が空・`None`・型違い、待機中に `InstanceInfo` の値が変わる、
ほかの `commandinfer` コマンドと同時に動く）は、どれも停止・記録・費用の安全装置で守ります。

以下の書き方や操作では、停止・記録・費用の照会・表示を保証できません。**行わないでください。**

- `__dict__`・`__class__`・`__getattribute__`・`__getattr__`・`__float__`・`__index__`・`__str__`・
  `__repr__`・`__eq__`・`__hash__` などの特殊メソッドや、プロパティ・記述子を、組み込みの型
  （`str`・`int`・`float`・`dict`・`datetime` など）と違う振る舞いになるよう上書きすること。
  `InstanceInfo` やその子クラス、そこに入れる値（ID・単価・作成時刻・`metadata` など）が対象です。
- 組み込みの数値に変換できない極端な値（`float` に収まらない巨大な整数など）を単価や時間として
  返すこと。
- コマンド（`up`・`exec`・`batch`・`down`・`--reuse`）の実行中に、別のプログラムやシェルから、
  状態ファイルのあるフォルダ（作業フォルダ、`--state-file` の親フォルダ、設定フォルダ）の名前を
  変えたり、別のフォルダと入れ替えたりすること。した場合、借りたサーバーが止まらなかったり、記録が
  残らなかったりすることがあります。プロバイダの管理画面で確かめて、手で止めてください。
- コマンドの実行中に、設定ファイル（プロバイダの YAML）やプロバイダのファイル（Python のコード）を
  書き換えること。コマンドが読んだ後の書き換えは守る対象の外で、別のクラスの停止処理が使われる
  ことがあります。書き換えは、そのプロバイダのコマンドが動いていないときに行ってください。
- CommandInfer の内部の名前（`_` で始まる関数やクラス）を、プロバイダのコードから使うこと。
- プロバイダのコード（モジュールのトップレベルや各メソッド）の中で、`os.chdir` などで作業フォルダを
  移すこと。CommandInfer は、プロバイダのコードの呼び出しが終わるたびに元のフォルダへ戻します。
  ただし、呼び出しの最中に同時に動いている処理（ほかのスレッドで動く処理など）への影響は
  保証しません。

`InstanceInfo` の子クラスを作るのは構いませんが、属性は普通のフィールド（または `__slots__`）に
置き、値には組み込みの `str`・`int`・`float`・`dict`・`datetime` を使ってください。

## 契約テストを自分の実装に当てる

`commandinfer.providers.contract` は、pytest なしで動く共通の契約テストを同梱しています。
`run_provider_contract(scenario_runner)` に、シナリオ名ごとに用意した実行環境とモックの観測値
（`ScenarioHarness`）を返す関数を渡すと、次の 8 シナリオを実行して違反があれば
`ProviderContractViolation`（`AssertionError` の子クラス）を送出します。

- `body_exception` / `body_keyboard_interrupt`: 本体で起きた例外がそのまま伝わり、必ず 1 回停止される
- `wait_interrupt` / `wait_timeout`: 待機中の中断・時間切れでも停止される
- `terminate_idempotent`: 2 回の停止が成功する
- `terminate_failure`: 停止失敗が呼び出し側へ伝わる
- `cost_estimate`: 費用見積もりが数値・有限で、課金ありなら非負で単調非減少
- `secret_env`: 宣言した秘密の変数が `build_exec_env` / `build_task_env` から消える

自分の実装をファイルに保存して実行してください（終了コード 0 で通ります）。次の例は、この手引きの
テストからそのまま取り出し、別プロセスで実行して終了コード 0 を確認しています。

```python
import time

from commandinfer.providers.base import (
    ComputeProvider,
    InstanceInfo,
    ProviderCapabilities,
    ProviderError,
    TerminationError,
)
from commandinfer.providers.contract import ScenarioHarness, run_provider_contract


class ExampleProvider(ComputeProvider):
    name = "example-python"
    capabilities = ProviderCapabilities(
        billing=True,
        watchdog=True,
        volumes=False,
        managed_lifecycle=True,
        default_concurrency=2,
        secret_env=("EXAMPLE_PROVIDER_SECRET",),
    )

    def __init__(
        self,
        *,
        wait_mode: str = "ready",
        terminate_fails: bool = False,
        mock_terminate=None,
    ) -> None:
        self._wait_mode = wait_mode
        self._terminate_fails = terminate_fails
        self._mock_terminate = mock_terminate

    def provision(self, gpu_type, model_config, volume_id=None, vllm_overrides=None):
        return InstanceInfo(
            instance_id="example-instance-1",
            endpoint_url="https://example.invalid/v1",
            provider=self.name,
            gpu_type=gpu_type,
            model_config=model_config,
            hourly_cost_usd=0.01,
            api_key="example-inference-key",
            volume_id=volume_id,
        )

    def wait_until_ready(self, instance_id: str, timeout: int = 180) -> str:
        if self._wait_mode == "interrupt":
            raise KeyboardInterrupt()
        if self._wait_mode == "never":
            deadline = time.monotonic() + max(0.0, float(timeout))
            while time.monotonic() < deadline:
                time.sleep(0.005)
            raise ProviderError("instance did not become ready before timeout")
        return "https://example.invalid/v1"

    def get_cost_estimate(self, instance_id: str) -> float:
        return 0.01

    def terminate(self, instance_id: str) -> None:
        if self._mock_terminate is not None:
            self._mock_terminate(instance_id)
        if self._terminate_fails:
            raise TerminationError("mock termination failed")


def scenario_runner(scenario: str) -> ScenarioHarness:
    counts = {"terminates": 0, "destructive": 0}

    def mock_terminate(_instance_id: str) -> None:
        counts["terminates"] += 1
        counts["destructive"] += 1

    wait_mode = {"wait_interrupt": "interrupt", "wait_timeout": "never"}.get(
        scenario, "ready"
    )
    provider = ExampleProvider(
        wait_mode=wait_mode,
        terminate_fails=scenario == "terminate_failure",
        mock_terminate=mock_terminate,
    )
    return ScenarioHarness(
        provider=provider,
        mock_terminate_calls=lambda: counts["terminates"],
        destructive_operations=lambda: counts["destructive"],
    )


if __name__ == "__main__":
    run_provider_contract(scenario_runner)
    print("provider contract: passed")
```

実際のクラウド向けに書くときは、`scenario_runner` の中のモックを、そのクラウドの API を
オフラインのモックに差し替えた実行環境へ置き換えてください。テストの外（CI やローカル）でも
`python your_contract_check.py` のように単独で実行できます。
