"""Make the local images of Terminal-Bench 4.1 tasks (``queue prepare-terminal-bench``, Issue #144).

A 4.1 task has no ``docker_image``: its environment, its other Compose services and its verifier
are built from the task folder.  This is the only command that builds or pulls them; the import
and the drain only look them up.

Every image that is built gets a local name that tells the task, the commit of the checkout and
the role::

    commandinfer-terminal-bench/<task id>:<commit>-main
    commandinfer-terminal-bench/<task id>:<commit>-service-<Compose service>
    commandinfer-terminal-bench/<task id>:<commit>-verifier

A service that names an outside image, and a task or verifier with a ``docker_image`` of its own,
use that image, which must name its digest (``name@sha256:...``); it is pulled by that reference.

An image that is already there is neither built nor pulled again, and no image is ever removed.
When one image of a task fails, the task's other images are left alone and the other tasks go on.

Zero leakage: ``solution/`` is never opened or sent.  ``tests/`` is sent to ``docker build`` as
the context of the verifier's image and is not read here; what that build prints is not shown.
No secret reaches Docker: of the environment only what Docker itself, a proxy and the locale
use is passed on, and of that nothing that the other Docker calls of the queue leave out.
"""

from __future__ import annotations

import os
import re
import tomllib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from commandinfer.runners.base import RunnerError
from commandinfer.runners.docker_base import (
    _run_docker_text,
    _safe_child_env,
    inspect_and_pin_image,
)
from commandinfer.runners.harbor import (
    MAIN_SERVICE,
    HarborTask,
    TaskImages,
    _read_task_file,
    compose_image_sources,
    load_task,
)

VERSION = "4.1"
IMAGE_REPOSITORY = "commandinfer-terminal-bench"
ROLE_MAIN = MAIN_SERVICE
ROLE_VERIFIER = "verifier"
SERVICE_ROLE_PREFIX = "service-"

ACTION_BUILD = "build"
ACTION_PULL = "pull"
ACTION_PRESENT = "present"

_PULL_TIMEOUT_SECONDS = 3600.0
_INSPECT_TIMEOUT_SECONDS = 30.0
_PINNED_RE = re.compile(r"[^\s@]+@sha256:[0-9a-f]{64}")
# The rules of Docker for a path component of a repository and for a tag.
_REPOSITORY_RE = re.compile(r"[a-z0-9]+(?:(?:[._]|__|-+)[a-z0-9]+)*")
_TAG_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")
_BUILD_KEYS = frozenset({"context", "dockerfile"})
_MAX_REASON = 300
# All of the environment that Docker gets; keys of a provider have other names.
_KEPT_ENV = frozenset(
    {"PATH", "HOME", "USER", "LOGNAME", "TMPDIR", "LANG", "TZ"}
    | {f"{name}_PROXY" for name in ("HTTP", "HTTPS", "ALL", "NO")}
    | {f"{name}_proxy" for name in ("http", "https", "all", "no")}
)
_KEPT_ENV_PREFIXES = ("DOCKER_", "BUILDKIT_", "LC_", "XDG_")


class TerminalBenchPrepareError(ValueError):
    """The images cannot be made at all, such as when Docker does not answer (exit 2)."""


@dataclass(frozen=True)
class ImageSpec:
    """One image of one task: where it comes from, and the name it has once it is there."""

    task_id: str
    role: str
    # The name that the import looks up.
    name: str
    # A build: the folder sent to Docker and the Dockerfile in it.
    context: Path | None = None
    dockerfile: Path | None = None
    # A pull: the reference with its digest; then ``name`` is the same.
    pull: str | None = None
    timeout: float = 600.0

    @property
    def action(self) -> str:
        return ACTION_PULL if self.pull is not None else ACTION_BUILD


@dataclass(frozen=True)
class TaskPlan:
    """A task, read with the names of its images, and how to make each image."""

    task: HarborTask
    specs: tuple[ImageSpec, ...]
    # Every Compose service besides main.
    services: tuple[str, ...]

    def names(self) -> dict[str, str]:
        return {spec.role: spec.name for spec in self.specs}

    def images(self, digests: Mapping[str, str]) -> TaskImages:
        """Return the images of the job from the digest of each local name."""
        names = self.names()
        return TaskImages(
            main_name=names[ROLE_MAIN],
            main=digests[names[ROLE_MAIN]],
            services={
                service: digests[names[SERVICE_ROLE_PREFIX + service]] for service in self.services
            },
            verifier=digests[names[ROLE_VERIFIER]],
        )


@dataclass
class PrepareReport:
    """What happened to each image; a failed task names its first failure."""

    built: list[str] = field(default_factory=list)
    pulled: list[str] = field(default_factory=list)
    present: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)


def local_image_name(task_id: str, commit: str, role: str) -> str:
    """Return the local name of an image that is built; raise when Docker cannot take it."""
    repository, tag = task_id.lower(), f"{commit}-{role}"
    if not _REPOSITORY_RE.fullmatch(repository) or not _TAG_RE.fullmatch(tag):
        raise ValueError(f"no local image name can be made for the {role} of this task")
    return f"{IMAGE_REPOSITORY}/{repository}:{tag}"


def _inside(root: Path, relative: str, what: str) -> Path:
    """Return ``relative`` below ``root``; refuse a path that leaves it or is not there."""
    if not isinstance(relative, str) or not relative.strip() or os.path.isabs(relative):
        raise ValueError(f"{what} must be a relative path")
    found = Path(os.path.realpath(root / relative))
    if os.path.commonpath([found, root]) != str(root) or not found.exists():
        raise ValueError(f"{what} is not in {root.name}/")
    return found


def _build_source(settings: Any, root: Path, service: str) -> tuple[Path, Path]:
    """Return the context and the Dockerfile of a Compose ``build`` below ``environment/``."""
    if isinstance(settings, str):
        settings = {"context": settings}
    if not isinstance(settings, Mapping) or set(settings) - _BUILD_KEYS:
        raise ValueError(f"the build of the service {service} may only have context and dockerfile")
    context = _inside(root, settings.get("context", "."), f"the build context of {service}")
    if not context.is_dir():
        raise ValueError(f"the build context of {service} is not a folder")
    dockerfile = _inside(
        context, settings.get("dockerfile", "Dockerfile"), f"the Dockerfile of {service}"
    )
    if os.path.commonpath([dockerfile, root]) != str(root) or not dockerfile.is_file():
        raise ValueError(f"the Dockerfile of {service} is not a file in environment/")
    return context, dockerfile


def _pinned(reference: Any, what: str) -> str:
    if not isinstance(reference, str) or not _PINNED_RE.fullmatch(reference.strip()):
        raise ValueError(f"{what} must name its digest (name@sha256:...)")
    return reference.strip()


def plan_task(folder: Path, task_id: str, commit: str) -> TaskPlan:
    """Read a 4.1 task and say how each of its images is made.

    Raise :class:`ValueError` or :class:`RunnerError` for a task that cannot be run.  Neither
    ``tests/`` nor ``solution/`` is opened: only whether ``tests/Dockerfile`` is a file is seen.
    """
    sources = compose_image_sources(folder)
    services = tuple(sorted(name for name in sources if name != MAIN_SERVICE))
    names = {
        role: local_image_name(task_id, commit, role)
        for role in (ROLE_MAIN, ROLE_VERIFIER, *(SERVICE_ROLE_PREFIX + name for name in services))
    }
    # The IDs are only checked for their form later; here the task is read with its names.
    placeholder = TaskImages(
        main_name=names[ROLE_MAIN],
        main="",
        services={name: "" for name in services},
        verifier="",
    )
    task = load_task(folder, placeholder)
    timeout = task.build_timeout
    root = Path(os.path.realpath(folder / "environment"))
    specs: list[ImageSpec] = []

    if task.docker_image != names[ROLE_MAIN]:
        reference = _pinned(task.docker_image, "the docker_image of the task")
        specs.append(ImageSpec(task_id, ROLE_MAIN, reference, pull=reference, timeout=timeout))
    else:
        build = sources[MAIN_SERVICE].get("build", ".")
        context, dockerfile = _build_source(build, root, MAIN_SERVICE)
        specs.append(
            ImageSpec(task_id, ROLE_MAIN, names[ROLE_MAIN], context, dockerfile, timeout=timeout)
        )
    for service in services:
        role = SERVICE_ROLE_PREFIX + service
        settings = sources[service]
        if "build" in settings:
            context, dockerfile = _build_source(settings["build"], root, service)
            specs.append(
                ImageSpec(task_id, role, names[role], context, dockerfile, timeout=timeout)
            )
        elif "image" in settings:
            reference = _pinned(settings["image"], f"the image of the service {service}")
            specs.append(ImageSpec(task_id, role, reference, pull=reference, timeout=timeout))
        else:
            raise ValueError(f"the service {service} has neither build nor image")

    # load_task() has parsed the same file, so it is valid TOML.
    verifier = tomllib.loads(_read_task_file(folder, "task.toml")).get("verifier", {})
    own = verifier.get("environment") if isinstance(verifier, Mapping) else None
    image = own.get("docker_image") if isinstance(own, Mapping) else None
    if image:
        reference = _pinned(image, "the docker_image of the verifier")
        specs.append(ImageSpec(task_id, ROLE_VERIFIER, reference, pull=reference, timeout=timeout))
    else:
        tests = Path(os.path.realpath(folder / "tests"))
        # A link could lead to another folder, such as solution/.
        dockerfile = _inside(tests, "Dockerfile", "the Dockerfile of the verifier")
        if not dockerfile.is_file():
            raise ValueError("the Dockerfile of the verifier is not a file in tests/")
        specs.append(
            ImageSpec(
                task_id, ROLE_VERIFIER, names[ROLE_VERIFIER], tests, dockerfile, timeout=timeout
            )
        )
    return TaskPlan(task=task, specs=tuple(specs), services=services)


def docker_env() -> dict[str, str]:
    """Return the environment of every Docker call of this module."""
    return {
        name: value
        for name, value in _safe_child_env().items()
        if name in _KEPT_ENV or name.startswith(_KEPT_ENV_PREFIXES)
    }


def _left_out() -> list[str]:
    """Name what :func:`docker_env` leaves out, for the calls that build their own environment."""
    kept = docker_env()
    return [name for name in os.environ if name not in kept]


def image_state(name: str, *, docker_bin: str = "docker") -> bool:
    """Say whether a local image of that name is there; raise when Docker does not answer."""
    found = _run_docker_text(
        [docker_bin, "image", "inspect", "--format", "{{json .Id}}", "--", name],
        env=docker_env(),
        timeout=_INSPECT_TIMEOUT_SECONDS,
    )
    if found.ok:
        return True
    if found.missing("no such image"):
        return False
    raise TerminalBenchPrepareError(f"the local images cannot be listed: {found.detail()}")


def _short(text: str) -> str:
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    last = lines[-1] if lines else ""
    return last if len(last) <= _MAX_REASON else last[: _MAX_REASON - 3] + "..."


def _make(spec: ImageSpec, *, platform: str, docker_bin: str) -> str | None:
    """Build or pull one image; return why it failed, or None."""
    if spec.pull is not None:
        args = [docker_bin, "pull", "--platform", platform, spec.pull]
    else:
        assert spec.context is not None and spec.dockerfile is not None
        args = [docker_bin, "build", "--platform", platform, "--tag", spec.name]
        args += ["--file", str(spec.dockerfile), str(spec.context)]
    result = _run_docker_text(args, env=docker_env(), timeout=spec.timeout)
    if result.ok:
        return None
    if result.timed_out:
        return f"docker {spec.action} timed out after {spec.timeout:g} seconds"
    if result.error:
        return f"docker {spec.action} did not start: {result.error}"
    if spec.role == ROLE_VERIFIER and spec.pull is None:
        # Its output may quote the tests.
        return f"docker build exited {result.returncode}"
    detail = _short(result.stderr) or _short(result.stdout)
    return f"docker {spec.action} exited {result.returncode}" + (f": {detail}" if detail else "")


def prepare_images(
    plans: Mapping[str, TaskPlan],
    *,
    platform: str,
    docker_bin: str = "docker",
    progress: Callable[[str], None] = lambda message: None,
) -> PrepareReport:
    """Make every image of every task that is not there yet; go on after a failure."""
    report = PrepareReport()
    done: set[str] = set()
    for task_id, plan in plans.items():
        for spec in plan.specs:
            if spec.name not in done:
                if image_state(spec.name, docker_bin=docker_bin):
                    report.present.append(spec.name)
                else:
                    progress(f"{task_id}: {spec.action} {spec.role} as {spec.name}")
                    reason = _make(spec, platform=platform, docker_bin=docker_bin)
                    if reason is not None:
                        report.failed[task_id] = f"{spec.role}: {reason}"
                        break
                    (report.pulled if spec.pull else report.built).append(spec.name)
                done.add(spec.name)
            try:
                inspect_and_pin_image(
                    spec.name,
                    platform=platform,
                    docker_bin=docker_bin,
                    extra_secret_envs=_left_out(),
                )
            except RunnerError as exc:
                # It is left as it is: nothing is removed or made again.
                report.failed[task_id] = f"{spec.role}: {exc}"
                break
    return report


def list_images(
    plans: Mapping[str, TaskPlan], *, docker_bin: str = "docker"
) -> list[tuple[ImageSpec, str]]:
    """Return each image with what a run would do to it, without building or pulling."""
    seen: dict[str, str] = {}
    result: list[tuple[ImageSpec, str]] = []
    for plan in plans.values():
        for spec in plan.specs:
            if spec.name not in seen:
                present = image_state(spec.name, docker_bin=docker_bin)
                seen[spec.name] = ACTION_PRESENT if present else spec.action
            result.append((spec, seen[spec.name]))
    return result


def describe(spec: ImageSpec, action: str, tasks_dir: Path) -> str:
    """One line of the list: task, role, what happens, name and where a build comes from."""
    source = spec.pull or ""
    if spec.context is not None:
        source = os.path.relpath(spec.context, tasks_dir)
    return "\t".join((spec.task_id, spec.role, action, spec.name, source))


def count(actions: Iterable[str]) -> dict[str, int]:
    values = list(actions)
    return {name: values.count(name) for name in (ACTION_BUILD, ACTION_PULL, ACTION_PRESENT)}


def failures(report: PrepareReport, problems: Sequence[str]) -> list[str]:
    return sorted([*problems, *(f"{task}: {reason}" for task, reason in report.failed.items())])


__all__ = [
    "ACTION_BUILD",
    "ACTION_PRESENT",
    "ACTION_PULL",
    "IMAGE_REPOSITORY",
    "ROLE_MAIN",
    "ROLE_VERIFIER",
    "SERVICE_ROLE_PREFIX",
    "VERSION",
    "ImageSpec",
    "PrepareReport",
    "TaskPlan",
    "TerminalBenchPrepareError",
    "count",
    "describe",
    "failures",
    "image_state",
    "list_images",
    "local_image_name",
    "plan_task",
    "prepare_images",
]
