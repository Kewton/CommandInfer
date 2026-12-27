"""The part of a Harbor trial that runs inside Harbor's own Python environment.

:class:`commandinfer.runners.harbor.HarborRunner` copies this one file into a folder of its
own and puts that folder on ``PYTHONPATH`` of ``harbor trial start``.  It is never imported by
CommandInfer itself, and it imports nothing but the standard library and ``harbor``.

``ParentAgent`` runs no agent.  It tells the parent process that the container is ready and
waits until the parent says that the grading may begin; in between the parent switches the
network and runs the real agent.  ``LocalDockerEnvironment`` labels what Compose creates,
never pulls or builds, and keeps Harbor away from the container until the parent has released
it, so that no failure or time limit inside Harbor can bring ``tests/`` in early.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

from harbor.agents.base import BaseAgent
from harbor.environments.docker.docker import DockerEnvironment

SOCKET_ENV = "COMMANDINFER_HARBOR_SOCKET"
OWNERSHIP_ENV = "COMMANDINFER_HARBOR_OWNERSHIP"
READY_MESSAGE = b"ready\n"
GRADE_MESSAGE = b"grade\n"

_ALLOWED_COMMANDS = frozenset({"up", "down", "stop", "exec", "cp"})
_REMOVAL_COMMANDS = frozenset({"down", "stop"})


class _Gate:
    """Closed from the moment the agent may run until the parent releases the grading."""

    closed = False


class LocalDockerEnvironment(DockerEnvironment):
    """Harbor's Docker environment for one local image, without pulls and builds."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self._uses_compose:
            raise ValueError("tasks with their own Compose file are not supported")
        labels = {
            "managed_by": "commandinfer",
            "commandinfer.mode": "queue",
            "commandinfer.ownership": os.environ[OWNERSHIP_ENV],
            "commandinfer.role": "harbor",
        }
        self._labels_compose_path = Path(self.trial_paths.trial_dir) / "commandinfer-labels.json"
        self._labels_compose_path.write_text(
            json.dumps(
                {
                    "services": {"main": {"labels": labels}},
                    "networks": {"default": {"labels": labels}},
                }
            ),
            encoding="utf-8",
        )

    @property
    def _docker_compose_paths(self) -> list[Path]:
        return [*super()._docker_compose_paths, self._labels_compose_path]

    @classmethod
    def _egress_control_kernel_support(cls) -> bool:
        # The original runs a container of an image that it would pull.
        raise RuntimeError("tasks with a restricted network are not supported")

    async def _ensure_egress_control_sidecar_image_built(self) -> None:
        raise RuntimeError("images are never built")

    async def _run_docker_compose_command(self, command: list[str], *args: Any, **kwargs: Any):
        verb = command[0] if command else ""
        if verb not in _ALLOWED_COMMANDS:
            raise RuntimeError(f"docker compose {verb} is not allowed")
        if _Gate.closed and verb not in _REMOVAL_COMMANDS:
            raise RuntimeError("the container belongs to the agent; the grading is not released")
        if verb == "up":
            command = ["up", "--pull", "never", "--no-build", *command[1:]]
        elif verb == "down" and "--rmi" in command:
            # Images are never removed, whatever Compose takes for a local one.
            position = command.index("--rmi")
            command = [*command[:position], *command[position + 2 :]]
        return await super()._run_docker_compose_command(command, *args, **kwargs)


class ParentAgent(BaseAgent):
    """Hands the container to the parent process and waits for its release."""

    @staticmethod
    def name() -> str:
        return "commandinfer"

    def version(self) -> str:
        return "1"

    async def setup(self, environment: Any) -> None:
        del environment

    async def run(self, instruction: str, environment: Any, context: Any) -> None:
        del instruction, environment, context
        # Every way out of here except the release leaves the gate closed.
        _Gate.closed = True
        reader, writer = await asyncio.open_unix_connection(os.environ[SOCKET_ENV])
        try:
            writer.write(READY_MESSAGE)
            await writer.drain()
            answer = await reader.readline()
        finally:
            writer.close()
        if answer != GRADE_MESSAGE:
            raise RuntimeError("the parent process did not release the grading")
        _Gate.closed = False
