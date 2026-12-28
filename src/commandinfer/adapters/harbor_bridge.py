"""The part of a Harbor trial that runs inside Harbor's own Python environment.

:class:`commandinfer.runners.harbor.HarborRunner` copies this one file into a folder of its
own and puts that folder on ``PYTHONPATH`` of ``harbor trial start``.  It is never imported by
CommandInfer itself, and it imports nothing but the standard library and ``harbor``.

``ParentAgent`` runs no agent.  It tells the parent process that the container is ready and
waits until the parent says that the grading may begin; in between the parent switches the
network and runs the real agent.  ``LocalDockerEnvironment`` labels what Compose creates,
never pulls or builds, and keeps Harbor away from the container until the parent has released
it, so that no failure or time limit inside Harbor can bring ``tests/`` in early.

The ``Pinned`` classes do the same for a task with several containers and a separate verifier
(Issue #134).  The parent wrote the images and the Compose file of both projects into a plan;
the Compose file of the task itself is never used.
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
PLAN_ENV = "COMMANDINFER_HARBOR_PLAN"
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


class PinnedDockerEnvironment(LocalDockerEnvironment):
    """The containers of a task, or its verifier, from the images that the job recorded."""

    def __init__(self, *args: Any, session_id: str, task_env_config: Any, **kwargs: Any) -> None:
        plan = json.loads(Path(os.environ[PLAN_ENV]).read_text(encoding="utf-8"))
        if session_id.endswith("__env"):
            role = "agent"
        elif session_id.endswith("__verifier__trial"):
            role = "verifier"
        else:
            # Its containers would be in a project that nobody removes.
            raise ValueError("the trial has an unexpected environment")
        self._images: dict[str, str] = plan[role]["images"]
        self._without_network = plan[role].get("network") is False
        # The plan enforces the network; Harbor would build an image for that.
        kwargs.update(network_policy=None, phase_network_policies=None)
        # With an image, Harbor neither builds one nor names one itself.
        config = task_env_config.model_copy(update={"docker_image": plan[role]["image"]})
        DockerEnvironment.__init__(
            self, *args, session_id=session_id, task_env_config=config, **kwargs
        )
        self._plan_compose_path = Path(self.trial_paths.trial_dir) / f"commandinfer-{role}.json"
        self._plan_compose_path.write_text(json.dumps(plan[role]["compose"]), encoding="utf-8")

    @property
    def _docker_compose_paths(self) -> list[Path]:
        paths = list(DockerEnvironment._docker_compose_paths.fget(self))
        own = self._environment_docker_compose_path
        if own in paths:
            # In the same place, because later files of Harbor take precedence over it.
            return [self._plan_compose_path if path == own else path for path in paths]
        return [*paths, self._plan_compose_path]

    def validate_network_policy_support(self, network_policy: Any = None) -> None:
        if (
            self._without_network
            and network_policy is not None
            and network_policy.network_mode.value == "no-network"
        ):
            return
        super().validate_network_policy_support(network_policy)

    async def _run_docker_compose_command(self, command: list[str], *args: Any, **kwargs: Any):
        result = await super()._run_docker_compose_command(command, *args, **kwargs)
        if command and command[0] == "up":
            await self._check_images()
        return result

    async def _docker(self, *args: str) -> str:
        process = await asyncio.create_subprocess_exec(
            "docker", *args, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE
        )
        output, _ = await process.communicate()
        if process.returncode:
            raise RuntimeError(f"docker {args[0]} failed")
        return output.decode("utf-8", errors="replace")

    async def _check_images(self) -> None:
        """Raise unless every container that was started is the one that the plan describes.

        The parent looks at those of the task as well, but only this sees those of the verifier
        before they grade.
        """
        project = f"label=com.docker.compose.project={self.session_id.lower()}"
        containers = (
            await self._docker("ps", "-a", "-q", "--no-trunc", "--filter", project)
        ).split()
        found = {}
        for container in containers:
            data = json.loads(await self._docker("inspect", "--format", "{{json .}}", container))
            labels, host = data["Config"]["Labels"] or {}, data["HostConfig"]
            if (
                labels.get("managed_by") != "commandinfer"
                or labels.get("commandinfer.ownership") != os.environ[OWNERSHIP_ENV]
            ):
                raise RuntimeError("a container does not carry the ownership label")
            service = labels.get("com.docker.compose.service")
            if not isinstance(service, str) or not service:
                raise RuntimeError("a container has no service label")
            found[service] = data["Image"]
            limits = [host.get(name) for name in ("Memory", "NanoCpus", "PidsLimit")]
            if not all(isinstance(limit, int) and limit > 0 for limit in limits):
                raise RuntimeError("a container has no limit of memory, CPUs or processes")
            if self._without_network and host.get("NetworkMode") != "none":
                raise RuntimeError("the verifier has a network that its task does not allow")
        if found != self._images or len(containers) != len(found):
            raise RuntimeError("the containers do not run the recorded images")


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


class PinnedParentAgent(ParentAgent):
    """Accepts tasks with MCP servers and skills, but gives them to no one."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Harbor would refuse the task; that they were not given is in the result.
        self.capabilities = self.capabilities.model_copy(
            update={"mcp_servers": True, "mcp_http_headers": True, "skills": True}
        )
