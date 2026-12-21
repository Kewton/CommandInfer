# Command provider examples

`example-cloud.yaml` and `example-cloud.sh` are a local fake cloud that matches
the contract for a YAML-defined `command` provider. They are a template: replace
the script and the command arguments with your own cloud CLI or shell script.

## Files

- `example-cloud.yaml` — provider definition. Copy it to
  `~/.config/commandinfer/providers/<name>.yaml` (or set
  `COMMANDINFER_CONFIG_DIR`). The extension must be `.yaml`; the file name
  without `.yaml` is the provider name (`^[a-z0-9][a-z0-9_-]{0,63}$`).
- `example-cloud.sh` — example script implementing `provision`, `status`, and
  `terminate` using a local OpenAI-compatible HTTP server and JSON state files
  under `EXAMPLE_CLOUD_STATE_DIR`.

## Install the example

Place both the definition and the script outside the repository so the provider
works from any current directory.

```bash
# 1. Put the definition where CommandInfer reads providers.
mkdir -p ~/.config/commandinfer/providers
cp examples/providers/example-cloud.yaml \
  ~/.config/commandinfer/providers/example-cloud.yaml

# 2. Put the script in a directory on PATH (for example ~/.local/bin).
#    The YAML invokes `example-cloud.sh`; make sure the directory is on PATH,
#    or replace `example-cloud.sh` in the YAML with the script's absolute path.
mkdir -p ~/.local/bin
cp examples/providers/example-cloud.sh ~/.local/bin/example-cloud.sh
chmod +x ~/.local/bin/example-cloud.sh
export PATH="$HOME/.local/bin:$PATH"
```

(`COMMANDINFER_CONFIG_DIR` can replace `~/.config/commandinfer`.) The example
script keeps its fake-cloud JSON state under
`~/.cache/commandinfer/example-cloud` (configurable with
`EXAMPLE_CLOUD_STATE_DIR`) and rejects instance IDs containing `/`, `\`, `..`,
control characters, or a leading `-`.

## Try it

The following commands work from any current directory after the install steps
above:

```bash
export EXAMPLE_INFER_API_KEY="example-inference-key"
commandinfer provider check example-cloud --dry-run
commandinfer provider check example-cloud
commandinfer up --provider example-cloud --config qwen3.8-27b
commandinfer status
commandinfer down --all
```

`--dry-run` prints the substituted commands without running them and masks
`env` values and secret-looking arguments.

## Definition reference

```yaml
kind: command                 # optional; only "command" is accepted
provision: [...]              # argv array; shell=False; no shell quoting
status: [...]                 # argv array; receives {instance_id}
terminate: [...]              # argv array; receives {instance_id}
timeout_seconds:
  provision: 600
  status: 60
  terminate: 120
hourly_cost_usd: 1.0          # optional; finite >= 0; omitted = billed, rate unknown
secret_env: [MY_CLOUD_TOKEN]  # removed from agent children/containers; passed to control scripts
api_key_env: [MY_INFER_KEY]   # approved inference key env var name(s)
env:                          # extra environment variables for control scripts only
  MY_CLOUD_REGION: us-east-1
```

Allowed placeholders:

- `provision`: `{gpu_type}`, `{model_id}`, `{served_model_name}`,
  `{max_runtime_seconds}`, `{vllm_args_json}`
- `status` and `terminate`: `{instance_id}`

Only the known `{name}` placeholders are substituted for the command that
allows them. `{{name}}` for a known name becomes the literal text `{name}`, and
all other braces (such as JSON or `jq` expressions) are left untouched.
Inserted values are never substituted again.

Output contract (last non-empty stdout line is parsed as JSON; earlier output
is ignored and never printed by CommandInfer):

- `provision`: `{"instance_id", "endpoint_url", "hourly_cost_usd"?, "api_key_env"?}`
- `status`: `{"status": "running" | "terminated" | "not_found" | ...}`

`terminate` may exit non-zero when the instance was already gone; CommandInfer
confirms every stop by calling `status` afterwards and retries up to three
times.

## Cost safety

- Set `--max-runtime-seconds` in the cloud-side auto-stop when your provider
  CLI supports it (`{max_runtime_seconds}` is passed to `provision`). CommandInfer
  also arms a local timer, but a killed local process cannot stop the cloud
  resource — configure the cloud-side timeout too.
- If `hourly_cost_usd` is omitted, the rate is unknown. `--max-budget-usd` is
  rejected before provisioning; without a budget CommandInfer warns and uses
  the rate returned by `provision` when available. Set `0` only for a truly free
  resource.
- CommandInfer records the instance in the local state file immediately after a
  valid ID is returned, removes the record only after termination is confirmed,
  and leaves it (with manual cleanup instructions) if termination cannot be
  confirmed.
- Management credentials (`RUNPOD_API_KEY`, `HF_TOKEN`) and all definitions'
  `secret_env`/`api_key_env` variables are stripped from agent child processes
  and containers. Control scripts receive their own `secret_env` and `env` but
  never the management credentials or inference key variables.
