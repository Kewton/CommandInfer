# CommandInfer repository instructions

> **Audience.** The "Issue-driven development" section describes the
> maintainers' internal multi-agent workflow. External contributors follow the
> engineering rules and the verification commands below and can skip it.

All paths are relative to the repository root. The package lives in
`src/commandinfer/` (`cli.py`, `batch.py`, `vllm_proxy.py`,
`download_models.py`, `providers/`, `benchmarks/` and the bundled model
`configs/`); `runtime/` holds the vLLM image and `scripts/` the evaluation and
development scripts, which are not shipped. The CLI entry point is
`commandinfer` (`commandinfer.cli:main`); tests are in `tests/`. The project
is managed with `uv` and needs Python 3.12 or later.

## Engineering rules

- **Money and real providers.** Creating, starting or reusing a RunPod pod or
  Network Volume, sending to a real vLLM endpoint or any paid API, and pulling
  images from Docker Hub (a shared, rate-limited quota) are never done to
  develop or test a change. Tests mock providers and HTTP. Real runs
  (`commandinfer up`, `exec`, `batch`, `bench`, SWE-bench runs, model
  downloads) belong to the user.
- **Cost safety stays intact.** A change must not weaken the guarantees that
  stop spending: a managed pod is always terminated on exit (including errors
  and interrupts), `max_runtime_seconds` / idle timeouts, batch budget caps and
  consecutive-failure stops. Such a change names the tests that prove the
  guarantee still holds.
- **Credentials.** `RUNPOD_API_KEY` and `HF_TOKEN` are stripped from every
  child process and container environment, and never printed or logged. Do not
  read, print or edit `.env` or any key file.
- **SWE-bench evaluation integrity.** Changes under `scripts/swebench_*` and
  `src/commandinfer/vllm_proxy.py` keep network isolation, credential
  redaction and the zero-leakage selection: no gold patch, gold test or upstream fix reaches a
  task prompt or a model. Nobody working on an Issue looks up the upstream fix,
  SWE-bench gold data or git history of an evaluated repository to make a
  result better.
- **Kev integration stays opt-in.** Without `KEV_ENABLED` no `KEV_*` variable
  reaches a container and no `/v1/kev/*` route is allowed. A Kev call that fails
  (timeout, connection error, failed session `DELETE`) never changes a task's
  exit code or stops a batch.
- **Backward compatibility.** CLI flags, config YAML keys, batch task files,
  result and summary JSON, and exit codes stay backward compatible unless the
  Issue explicitly authorizes a break.
- **Hygiene.** This repository is public. Do not commit anything under
  `workspace/` or `logs/`, raw evaluation output, trajectories, model weights,
  secrets, or local absolute paths (home directories, mount points).
- **Tests.** Add focused tests under `tests/` for behavior changes. Never
  weaken, skip or delete a test or a gate to make a change pass. Tests that
  need Docker stay opt-in (`COMMANDINFER_RUN_DOCKER_E2E=1`).

## Verification

The gate is `.commandmate/verify.yaml` and mirrors CI
(`.github/workflows/ci.yml`):

```bash
uv sync --locked
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync pytest -q tests
```

A dependency change commits the regenerated `uv.lock`. Change the gate only
with the user's confirmation.

## Issue-driven development

Issues are developed through the chain user → PM → development leader →
workers, with Antigravity as the read-only enabler, reviewer and judge. The
single source for roles, authority and flow is
[`docs/dev/team-harness.md`](docs/dev/team-harness.md); `CLAUDE.md` carries the
team table.

Rules for every session in the chain:

- Run `commandmate whoami` first and find your row in the team table.
- A worker implements exactly one Issue inside its worktree, follows its task
  contract (`.commandmate/tasks/issue-<n>.yaml`) and the
  `cmate-worker-development` skill, does not delegate, and never pushes,
  creates a pull request or merges.
- The development leader runs `cmate-orchestrate` with the
  `.commandmate/profile.json` profile on the PM's approved briefs, supervises
  workers and reports to the PM. It does not implement Issue code, does not ask
  the user, does not create pull requests and does not merge.
- "Done" means `commandmate wait <worktree> --instance <id> --verify` exited 0
  (or `commandmate verify` exited 0 on the same head).
- Nobody starts or stops CommandMate, edits Issues, pushes, creates or merges a
  pull request, publishes a release, starts a pod or sends to a paid provider
  without the authority in `docs/dev/team-harness.md` section 2.
- No session sends to, starts, or enables auto-yes for an `antigravity`
  instance. Antigravity is asked only by the PM through
  `scripts/agy-parallel.py` (harness section 4).
- If a brief conflicts with this file, stop and report the conflict instead of
  choosing.
