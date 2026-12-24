"""Job runners and the runner registry (Phase 1b)."""

from __future__ import annotations

from collections.abc import Iterable

from commandinfer.runners.base import (
    EVENT_AGENT_STARTED,
    EVENT_PATCH_COLLECTED,
    EVENT_VERIFY_FINISHED,
    EVENT_VERIFY_STARTED,
    TARGET_MODES,
    AgentExecution,
    AttemptExecutor,
    AttemptOutcome,
    AttemptRequest,
    ExecutionRequest,
    JobRunner,
    PreparedAttempt,
    RunnerError,
    RunnerExecutionError,
    RunnerFactory,
    RunnerRegistry,
    RunnerStepLog,
    RunnerUnavailableError,
    VerifyExecution,
)
from commandinfer.runners.local_repo import LocalRepoRunner, resolve_base_sha


def default_runner_registry(*, extra_secret_envs: Iterable[str] = ()) -> RunnerRegistry:
    """Build the Phase 1 registry: only an injected LocalRepoRunner can run."""
    registry = RunnerRegistry()
    secrets = tuple(extra_secret_envs)
    registry.register(
        "repo",
        lambda: LocalRepoRunner(extra_secret_envs=secrets),
        name="local_repo",
    )
    return registry


__all__ = [
    "EVENT_AGENT_STARTED",
    "EVENT_PATCH_COLLECTED",
    "EVENT_VERIFY_FINISHED",
    "EVENT_VERIFY_STARTED",
    "TARGET_MODES",
    "AgentExecution",
    "AttemptExecutor",
    "AttemptOutcome",
    "AttemptRequest",
    "ExecutionRequest",
    "JobRunner",
    "LocalRepoRunner",
    "PreparedAttempt",
    "RunnerError",
    "RunnerExecutionError",
    "RunnerFactory",
    "RunnerRegistry",
    "RunnerStepLog",
    "RunnerUnavailableError",
    "VerifyExecution",
    "default_runner_registry",
    "resolve_base_sha",
]
