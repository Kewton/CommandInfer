"""Job runners and the runner registry (Phase 1b)."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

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
from commandinfer.runners.image import ImageRunner
from commandinfer.runners.local_repo import LocalRepoRunner, resolve_base_sha

DEFAULT_TASK_IMAGE = "python:3.12-slim"


def default_runner_registry(
    *,
    extra_secret_envs: Iterable[str] = (),
    docker_config: Any = None,
    proxy_session: Any = None,
    task_image: str | None = None,
    on_runtime_update: Callable[[Any, Mapping[str, Any]], None] | None = None,
) -> RunnerRegistry:
    """Build the default registry of Docker-isolated runners.

    ``repo`` jobs use :class:`LocalRepoRunner`, ``image`` jobs :class:`ImageRunner`.

    Without an attached ``proxy_session`` the default runner stays unavailable
    until a drain runs its isolation preflight and calls ``configure_docker``.
    """
    registry = RunnerRegistry()
    secrets = tuple(extra_secret_envs)
    registry.register(
        "repo",
        lambda: LocalRepoRunner(
            extra_secret_envs=secrets,
            docker_config=docker_config,
            proxy_session=proxy_session,
            task_image=task_image,
            on_runtime_update=on_runtime_update,
        ),
        name="local_repo",
    )
    registry.register(
        "image",
        lambda: ImageRunner(
            extra_secret_envs=secrets,
            docker_config=docker_config,
            proxy_session=proxy_session,
            on_runtime_update=on_runtime_update,
        ),
        name="image",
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
    "DEFAULT_TASK_IMAGE",
    "ExecutionRequest",
    "ImageRunner",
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
