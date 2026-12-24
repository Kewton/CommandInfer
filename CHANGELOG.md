# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.5.0] - 2026-12-25

The first part of the job queue is reachable from the CLI, and the
experimental Python provider gets the follow-ups deferred from 0.4.0. RunPod,
`endpoint` and `command` providers behave as in 0.4.0.

### Added

- `commandinfer queue` with `add`, `import`, `status`, `list`, `show`, `logs`,
  `drain`, `apply`, `retry` and `cancel` over the local job queue (#51).
  `import` validates every row before it changes the database; `--env` refuses
  `COMMANDINFER_*`, `GIT_*`, `KEV_*` and registered secret names. `apply`
  supports `--create-branch`, `--worktree` and `--in-place`. Exit codes: 0,
  1 (a job failed), 2 (arguments, configuration, policy or preconditions),
  3 (lock conflict) and 130 (interrupt).
- `queue drain` accepts only the `endpoint` provider in this phase and refuses
  billing, managed, `command`, `runpod` and Python providers before any claim,
  without loading Python provider code. Network isolation is always on, and an
  endpoint that is not an approved destination is never contacted. No job
  runner is connected to the CLI yet: until one is (Phase 2), `queue drain`
  exits 2 before claiming a job (#51).
- Agent adapters for `commandagent` and a generic CLI (argument lists only, no
  shell), and a `LocalRepoRunner` skeleton that works in an isolated temporary
  clone and never falls back to running on the host (#51).

### Changed

- Experimental Python providers (#75): records carry a per-provision id; the
  capabilities are checked again after `endpoint_for_record()` and
  `get_cost_estimate()`; an instance from `from_cli_args()` that is not of the
  approved class exits 2 before any call; `bench --provision` refuses
  `default_model_config = None` and no longer suggests removing a record it
  never saved; definition files are read once on `status` and `down`.
- The job queue claims a `repo` job with a settled `base_sha` (an image digest
  is required only for `image` and `container` jobs) (#51).
- CI and the release build run on Python 3.13 (`requires-python` stays
  `>=3.12`).

### Fixed

- An interrupt right after a state temp file is created no longer leaves an
  empty file next to the state file (#75).
- A second interrupt during `up`'s cleanup is no longer lost (#75).

## [0.4.0] - 2026-12-24

RunPod stays the default provider, with the defaults, termination and cost
guarantees of 0.3.0. New ways to run on other clouds: a provider written as a
YAML file of commands, and an experimental provider written in Python.

### Added

- A user configuration folder, `COMMANDINFER_CONFIG_DIR` (default
  `~/.config/commandinfer/`), with `configs/` for model configurations,
  `providers/` for provider definitions and `rates.yaml` for GPU hourly rates.
  A model configuration there overrides the bundled one of the same name.
  `commandinfer config list` and `commandinfer config show <name>` show where
  each configuration comes from, with secrets masked; `exec` and `batch` print
  it, and `batch` records it as `config_source` in `summary.json` (#44).
- Model configurations accept a new layout (`model`, `serving.vllm`,
  `providers.runpod`) besides the existing one (#44).
- The `command` provider: write the `provision`, `status` and `terminate`
  commands of any cloud in `providers/<name>.yaml` and use it with `up`,
  `exec`, `batch`, `status`, `down` and `bench --provision`. CommandInfer keeps
  the waiting, cost estimate, budget limit, guaranteed termination and state
  records. Commands run as argv lists without a shell; raw output and key
  values are never printed. A template is in `examples/providers/` (#45).
- `commandinfer provider check <name|path.py:Class> [--dry-run]` validates a
  provider definition without running it (#45, #46).
- **Experimental:** the `python` provider loads a provider class from a local
  Python file, either `--provider path/to/file.py:Class` or a
  `providers/<name>.yaml` with `kind: python`. User code runs only for a
  provider you select, with a warning on stderr. The class declares `billing`,
  `managed_lifecycle` and `secret_env` as fixed values; state records keep
  them, and `down`, `status` and reuse exit 2 without stopping anything when
  the definition changed since `up`. Its behavior may change in later versions
  (#46).
- `docs/providers.md`: how to add a provider (endpoint, configuration
  override, `command` and `python`), the cost-safety rules and how to run the
  contract tests on your own provider (#46).
- `vllm_proxy`: an opt-in, file-based per-attempt token control plane and
  structured audit counters, active only with `--tokens-file`, `--ctrl-dir` or
  `--require-token-auth`. Without them the fixed-key behavior is unchanged
  (#52).
- `commandinfer.contracts`, `commandinfer.adapters` and `commandinfer.jobqueue`:
  the schema, result contract and SQLite queue store of the planned job queue.
  They are not wired to the CLI yet (#49, #50).

### Changed

- GPU hourly rates come from `rates.yaml` first and are not overridden by
  RunPod's `costPerHr`; a higher RunPod rate is warned about. With
  `--max-budget-usd`, a GPU with no known rate exits 2 before launch (#44).
- A user model configuration with the same name as a bundled one is used even
  when it is broken: CommandInfer exits 2 instead of falling back (#44).
- The state file is replaced atomically with mode `0600` under a lock file.
  `down` removes each confirmed ID as it goes; when some fail, the rest are
  still processed, the failed ones are kept and the exit code is 1 (#45).
- `vllm_proxy` parses `Content-Length` strictly and refuses an oversized one
  with 413 before reading the body (#52).

## [0.3.0] - 2026-12-21

RunPod stays the default provider, with the defaults, termination and cost
guarantees of 0.2.0. A few unsafe or ambiguous inputs that 0.2.0 accepted are
now refused; see Changed.

### Added

- `--provider <name>` for `up`, `exec`, `batch`, `status`, `down` and `bench`.
  An unknown name exits 2 and lists the candidates (#41).
- The `endpoint` provider connects `exec`, `batch` and `bench` to an
  OpenAI-compatible server that is already running, such as oMLX or Ollama on a
  Mac. CommandInfer never starts or stops that server. New options:
  `--endpoint-url`, `--endpoint-api-key-env`, `--served-model-name` and
  `--context-length` (#43).
- The batch `summary.json` records `provider`, `endpoint_url` and
  `served_model_name` (#43).
- Shared contract checks for provider authors in
  `commandinfer.providers.contract`. A provider can declare the environment
  variables that hold its credentials, and they are stripped from child
  processes (#42).

### Changed

- An inference key equal to `RUNPOD_API_KEY` or `HF_TOKEN` is refused before
  launch with exit code 2 (#42).
- State records store their provider, and `status` and `down` use it for each
  record. Records without one are read as `runpod`. A record with an empty or
  unknown provider, or one that conflicts with `--provider` on reuse, exits 2
  (#41).
- The isolated proxy checks the upstream URL before it rewrites it for the
  container. Embedded credentials, query strings, fragments, invalid ports and
  control characters are refused before a container starts (#43).
- `batch` warns when `--concurrency` exceeds the provider's default (16 for
  `runpod`, 4 for `endpoint`); the run continues (#43).
- A provider that bills but does not manage the instance lifecycle is refused
  (#42).
- `up` terminates the pod it started when saving the state file fails (#41).

### Fixed

- `InstanceInfo.openai_base_url` no longer adds `/v1` twice (#41).

## [0.2.0] - 2026-12-21

First release published to PyPI.

### Added

- `commandinfer` is an installable package: `uv tool install commandinfer` or
  `pipx install commandinfer` gives the `commandinfer` command with the bundled
  model configurations (#40).
- A GitHub Release workflow that verifies and builds the distributions, then
  publishes `commandinfer` to PyPI through Trusted Publishing. A manual run
  publishes the same artifact to TestPyPI for a rehearsal (#47).

### Changed

- The code moved into `src/commandinfer/` (`cli`, `batch`, `providers`,
  `vllm_proxy`, `download_models`, `benchmarks` and the model `configs`). Run
  the downloader as `python -m commandinfer.download_models` and import the
  provider as `commandinfer.providers.runpod` (#40).
- The version comes from the package metadata only; the RunPod and proxy
  User-Agents follow it (#40).
- The shutdown hint reads `commandinfer down <id>` (#40).

[Unreleased]: https://github.com/Kewton/CommandInfer/compare/v0.5.0...HEAD
[0.5.0]: https://github.com/Kewton/CommandInfer/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/Kewton/CommandInfer/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/Kewton/CommandInfer/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/Kewton/CommandInfer/compare/v0.1.0...v0.2.0
