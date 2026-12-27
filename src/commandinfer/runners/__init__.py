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
from commandinfer.runners.harbor import HarborRunner
from commandinfer.runners.image import ImageRunner
from commandinfer.runners.local_repo import LocalRepoRunner, resolve_base_sha

DEFAULT_TASK_IMAGE = "python:3.12-slim"


class _DefaultRunnerRegistry(RunnerRegistry):
    """A registry whose default ``container`` runner gives way to one that is registered."""

    _default_container = False

    def register_default_container(self, runner: Callable[[], JobRunner], *, name: str) -> None:
        self.register("container", runner, name=name)
        self._default_container = True

    def register(
        self,
        target_mode: str,
        runner: JobRunner | Callable[[], JobRunner],
        *,
        name: str | None = None,
    ) -> None:
        if target_mode != "container" or not self._default_container:
            super().register(target_mode, runner, name=name)
            return
        default = self._entries.pop(target_mode)
        try:
            super().register(target_mode, runner, name=name)
        except BaseException:
            self._entries[target_mode] = default
            raise
        self._default_container = False


def default_runner_registry(
    *,
    extra_secret_envs: Iterable[str] = (),
    docker_config: Any = None,
    proxy_session: Any = None,
    task_image: str | None = None,
    on_runtime_update: Callable[[Any, Mapping[str, Any]], None] | None = None,
) -> RunnerRegistry:
    """Build the default registry of Docker-isolated runners.

    ``repo`` jobs use :class:`LocalRepoRunner`, ``image`` jobs :class:`ImageRunner` and
    ``container`` jobs :class:`HarborRunner`, unless the caller registers another runner
    for them.

    Without an attached ``proxy_session`` the default runner stays unavailable
    until a drain runs its isolation preflight and calls ``configure_docker``.
    """
    registry = _DefaultRunnerRegistry()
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
    registry.register_default_container(
        lambda: HarborRunner(
            extra_secret_envs=secrets,
            docker_config=docker_config,
            proxy_session=proxy_session,
            on_runtime_update=on_runtime_update,
        ),
        name="harbor",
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
    "HarborRunner",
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
