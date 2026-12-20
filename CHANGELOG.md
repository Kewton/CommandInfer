# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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

[Unreleased]: https://github.com/Kewton/CommandInfer/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/Kewton/CommandInfer/compare/v0.1.0...v0.2.0
