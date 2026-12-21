# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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

[Unreleased]: https://github.com/Kewton/CommandInfer/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/Kewton/CommandInfer/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/Kewton/CommandInfer/compare/v0.1.0...v0.2.0
