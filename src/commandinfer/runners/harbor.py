"""Runner for Harbor tasks such as Terminal-Bench (Issue #132).

``HarborRunner`` executes ``target_mode='container'`` jobs.  One attempt is one trial of the
official Harbor, started as an external program (``harbor trial start``): Harbor starts the
task's container and grades it, and CommandInfer runs the agent in between.

``edit``
    copies the task without ``solution/``, starts Harbor and waits until its container is
    ready; moves the container from its own network to the attempt's internal network, where
    only the inference proxy is reachable; registers the token and runs the agent; stops the
    agent and revokes the token.
``verify``
    moves the container back to its own network, lets Harbor grade and reads the reward.

A Terminal-Bench 4.1 task whose job records its images (``harbor.images``, Issue #134) is a set of
containers with a verifier of its own.  Its containers are in the attempt's internal network from
their start, because a later switch would cut the connections between them.  The agent starts when
every container is proven to be there; before the grading only the proxy leaves the network.
Harbor then collects the declared artifacts and grades them in the verifier's own container.

Harbor and the container never receive the token: it goes to the agent's standard input only.
The part that runs inside Harbor (:mod:`commandinfer.adapters.harbor_bridge`) says when the
container is ready and waits for the release over a socket in the attempt's private folder.
``tests/`` stays on the host until that release, because Harbor copies it when it grades.

**Job row.**  No column is added:

- ``target_container``: the absolute path of the task folder;
- ``harness_options_json``: ``{"harbor": {"benchmark": ..., "version": ..., "task": ...}}``; for
  4.1 also ``"images": {"services": {<Compose service>: <image ID>}, "verifier": <image ID>}``
  with every service but ``main``, whose image is in the next two columns;
  With ``"agent_network": {"policy": "package-registries", "list_version": 1}`` and the tag that
  says the same, the agent also reaches Debian, Ubuntu and PyPI (see below);
- ``timeout_seconds``: the agent's time limit; empty means the task's own, at most 1 hour for 4.1;
- ``docker_image`` and ``image_digest``: the pinned local image, never pulled or built;
- ``allow_empty_patch``: 1, because the result is a reward and not a patch.

The prompt is always the task's ``instruction.md``; the job's own prompt is not used.

**Refusals.**  ``check_job`` refuses, without Docker, the excluded tasks of each version and tasks
without ``docker_image``, with a Compose file, several steps, a GPU or TPU, or for Windows.  It also
refuses a restricted network and a separate verifier environment: Harbor would pull or build other
images for these.

With recorded images, a Compose file and a separate verifier are required to be, or may be, there.
The Compose file is not given to Compose: :func:`read_compose` accepts only a list of harmless
settings, and a new file is written from them.  Everything else is refused, such as published
ports, namespaces of the host, privileges, devices, capabilities other than ``SYS_PTRACE``,
variables, and mounts that are writable or lead out of ``environment/``.  The MCP servers and
skills of a task are not given to the agent, which ``task_tools_not_given`` records.

**Result.**  ``result.json`` keeps its shape.  ``harbor_result.json`` and
``runner_metadata_json.harbor`` hold the reward, ``isolated``, the applied and official time limits,
whether the agent timed out, the Harbor version and the ``outcome``:

- ``correct``: a valid reward of 1 or more, also after a timeout of the agent.  ``result.json`` then
  has ``exit_code`` 0 and no exceeded deadline, because the reward decides.  As for every job
  without a patch, ``review_ready`` also needs at least one counted inference request;
- ``incorrect``: a valid reward below 1;
- ``scoring_failed``: no valid reward (verifier timeout, broken result, Harbor failure);
- ``failed``: the attempt broke before the grading.

The agent has no network, unlike in the official setting, so the rewards are not comparable to the
public leaderboard.

**Package registries (Issue #147).**  A second relay without any key joins the network of the
attempt (:mod:`commandinfer.package_proxy`); it knows the agent by its address.  After the agent has
stopped, its address is revoked, the relay confirms that no connection is left, and both proxies
leave the network, before Harbor may grade.  What is not confirmed is never graded.  This happens
on every way out while the containers still have the address, since another attempt could get it.
``isolated`` is false, ``agent_network`` has the counts, and ``package_requests.jsonl`` the requests.

**Cleanup.**  All that Compose creates carries the attempt's ownership label, which is recorded
before Harbor starts.  Every way out ends Harbor's process group, revokes the token and removes only
what carries the label; ``reclaim_owned_docker_resources`` does the same after a killed drain.  What
cannot be proven to be gone is reported as not confirmed.
"""

from __future__ import annotations

import json
import math
import os
import re
import secrets
import shutil
import socket
import stat
import subprocess
import tempfile
import time
import tomllib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from importlib import resources
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

import yaml

from commandinfer import vllm_proxy
from commandinfer.jobqueue.lock import (
    RUNNER_METADATA_COMPOSE_PROJECT,
    RUNNER_METADATA_HARBOR_PROCESS,
)
from commandinfer.jobqueue.policy import check_job_agent_network, package_registries_setting
from commandinfer.jobqueue.store import JobRecord, PolicyViolationError
from commandinfer.package_proxy import DEFAULT_PACKAGE_PROXY_ALIAS
from commandinfer.providers.registry import child_secret_env_names
from commandinfer.runners.base import (
    AgentExecution,
    AttemptExecutor,
    AttemptOutcome,
    AttemptRequest,
    ExecutionRequest,
    PreparedAttempt,
    RunnerExecutionError,
    RunnerUnavailableError,
    VerifyExecution,
)
from commandinfer.runners.docker_base import (
    _SENSITIVE_ENV_SUFFIXES,
    AGENT_BIN_CONTAINER_DIR,
    COMPOSE_PROJECT_LABEL_KEY,
    CONFIG_CONTAINER_DIR,
    KILLED_COMPOSE_WAIT_SECONDS,
    OUT_CONTAINER_DIR,
    RUNNER_METADATA_PACKAGE_PROXY,
    AttemptInterruptedError,
    DockerIsolationConfig,
    _AgentExecResult,
    _container_ip,
    _EditState,
    _labels_match,
    _process_start_time,
    _read_agent_report,
    _run_docker_text,
    _truncate,
    harbor_compose_projects,
    inspect_and_pin_image,
    remove_owned_compose_project,
    resolve_agent_assets,
    stop_process_group,
)
from commandinfer.runners.image import (
    MAX_EVENTS_BYTES,
    SYSTEM_PATH,
    ImageAttemptExecutor,
    ImageRunner,
    _container_workdir,
    _read_events,
    _script,
)
from commandinfer.runners.local_repo import (
    ARTIFACT_EVENTS_FILENAME,
    _load_json_object,
    _prepare_attempt_dir,
    _QuarantinedPatch,
    _write_private_file,
)

HARBOR_VERSION = "0.31.0"
HARBOR_BIN_ENV = "COMMANDINFER_HARBOR_BIN"
HARBOR_OPTION = "harbor"
ARTIFACT_HARBOR_RESULT_FILENAME = "harbor_result.json"
ARTIFACT_PACKAGE_LOG_FILENAME = "package_requests.jsonl"
# The final counts of the package-registry relay that harbor_result.json keeps.
PACKAGE_COUNTS = (
    *("requests", "allowed", "refused", "failed", "cut", "reasons", "bytes_down"),
    *("log_truncated", "log_write_errors"),
)

# Tasks that never run here: the first two need an emulated machine, the others a GPU.
EXCLUDED_TASKS: Mapping[str, frozenset[str]] = {
    "2.1": frozenset({"qemu-startup", "qemu-alpine-ssh"}),
    "4.1": frozenset({"fp8-rmsnorm-gemm", "jax-speedrun-gpu", "math-eval-grader"}),
}
# Upper bound for jobs without ``timeout_seconds``.  Terminal-Bench 4.1 allows 8 hours.
DEFAULT_AGENT_TIMEOUT_SECONDS: Mapping[str, int] = {"4.1": 3600}

OUTCOME_CORRECT = "correct"
OUTCOME_INCORRECT = "incorrect"
OUTCOME_SCORING_FAILED = "scoring_failed"
OUTCOME_FAILED = "failed"

# Time that Harbor may need besides the time limits of the task.
HARBOR_MARGIN_SECONDS = 600.0
HARBOR_VERSION_TIMEOUT_SECONDS = 60.0
# Harbor's own agent limit must never end the wait before the limit of this runner does.
AGENT_TIMEOUT_SLACK_SECONDS = 24 * 3600
POLL_SECONDS = 0.2
MAX_RESULT_BYTES = 16 * 1024 * 1024
MAX_SOCKET_PATH_BYTES = 100
MAX_LINKS = 40
MAX_COMPOSE_BYTES = 1024 * 1024
# Of a Compose file, with every alias written out.
MAX_COMPOSE_NODES = 100_000
MAX_COMPOSE_DEPTH = 50
# For every container of a task with recorded images; memory and CPUs have defaults only.
CONTAINER_PIDS_LIMIT = 4096
# Versions whose jobs may record the images of their tasks.
PINNED_IMAGE_VERSIONS = frozenset({"4.1"})
MAIN_SERVICE = "main"

_WORK_DIR = "harbor"
_TASK_DIR = "task"
_SOCKET_NAME = "bridge.sock"
_BRIDGE_MODULE = "harbor_bridge"
_READY_MESSAGE = b"ready\n"
_GRADE_MESSAGE = b"grade\n"
_PID_FILE = f"{OUT_CONTAINER_DIR}/agent.pid"
_PLAN_NAME = "plan.json"
_COMPOSE_SERVICE_LABEL_KEY = "com.docker.compose.service"
_IMAGE_ID_RE = re.compile(r"sha256:[0-9a-f]{64}")
_DOCKER_CONNECTION_ENV = ("DOCKER_TLS_VERIFY", "DOCKER_CERT_PATH", "DOCKER_API_VERSION")
_CANARY_RE = re.compile(r"(<!--.*canary.*-->|#.*canary.*)", re.IGNORECASE)
_MIN_SECRET_LENGTH = 6
_REDACTED = "[redacted]"

# Kill the process whose /proc/<pid>/stat line is in the file $1, and its descendants.
# Servers that the agent left behind belong to process 1 and keep running.
STOP_AGENT_SCRIPT = """
field() {
  read -r line < "/proc/$1/stat" || return 1
  line=${line##*) }
  n=$2
  set -- $line
  shift "$n"
  echo "$1"
} 2> /dev/null
read -r noted < "$1" || exit 1
root=${noted%% *}
rest=${noted##*) }
set -- $rest
[ $# -ge 20 ] || exit 1
shift 19
[ "$(field "$root" 19)" = "$1" ] || exit 0
kill -STOP "$root" 2> /dev/null
tree=" $root "
found=1
while [ -n "$found" ]; do
  found=
  for entry in /proc/[0-9]*; do
    pid=${entry#/proc/}
    case $tree in *" $pid "*) continue ;; esac
    parent=$(field "$pid" 1) || continue
    case $tree in
      *" $parent "*)
        kill -STOP "$pid" 2> /dev/null
        tree="$tree$pid "
        found=1
        ;;
    esac
  done
done
kill -KILL $tree 2> /dev/null
tries=0
for pid in $tree; do
  while state=$(field "$pid" 0) && [ "$state" != Z ]; do
    tries=$((tries + 1))
    [ "$tries" -le 10 ] || exit 1
    sleep 1
  done
done
exit 0
"""


@dataclass(frozen=True)
class TaskImages:
    """The local images that a job recorded: IDs, and the name of the main one."""

    main_name: str
    main: str
    services: Mapping[str, str]
    verifier: str

    def by_service(self) -> dict[str, str]:
        return {MAIN_SERVICE: self.main, **self.services}

    def others(self) -> list[str]:
        """Return the images besides the main one, which the job row names itself."""
        return sorted({*self.services.values(), self.verifier})


@dataclass(frozen=True)
class HarborJob:
    """What ``harness_options_json`` says about the task."""

    benchmark: str
    version: str
    task: str
    images: TaskImages | None = None
    # Whether the agent reaches the package registries besides the inference proxy.
    package_registries: bool = False


@dataclass(frozen=True)
class SeparateTask:
    """What a task has besides one container: more services and a verifier of its own."""

    # Checked settings of every service, ``main`` included, without images and mounts.
    services: Mapping[str, Mapping[str, Any]]
    # Mounts of the services; the source of a bind mount is relative to ``environment/``.
    mounts: Mapping[str, tuple[Mapping[str, Any], ...]]
    volumes: tuple[str, ...]
    # Limits that neither task.toml nor the Compose file states.
    main_unlimited: frozenset[str]
    verifier_unlimited: frozenset[str]
    verifier_has_network: bool
    collect_timeout: float
    mcp_servers: tuple[str, ...]
    skills: bool
    # The memory that each service and the verifier states (Docker sizes); None for none.
    service_memory: Mapping[str, str | None] = field(default_factory=dict)
    verifier_memory: str | None = None


@dataclass(frozen=True)
class HarborTask:
    """The parts of one task folder that the runner uses."""

    prompt: str
    docker_image: str
    workdir: str | None
    agent_user: str | None
    agent_timeout: float | None
    verifier_timeout: float
    build_timeout: float
    separate: SeparateTask | None = None


@dataclass
class _PackageAccess:
    """How far the access of one attempt to the package-registry relay has come."""

    session: Any
    connected: bool = False
    # Set before the registration, which may have happened even when it failed.
    address: str | None = None
    closed: bool = False
    agent_may_run: bool = False


@dataclass
class _HarborRun:
    """What one running trial holds."""

    state: _EditState
    request: ExecutionRequest
    task: HarborTask
    project: str
    trial_name: str
    metadata: dict[str, Any]
    work_dir: Path
    images: TaskImages | None = None
    # The container whose address the main one has: itself unless they share a network.
    address_container: str = ""
    # The IDs of all containers of a task with recorded images, or whose agent has the relay.
    containers: frozenset[str] = frozenset()
    package: _PackageAccess | None = None
    listener: socket.socket | None = None
    connection: socket.socket | None = None
    process: subprocess.Popen[bytes] | None = None
    ready: bool = False
    adopted: bool = False
    opened: bool = False
    task_networks: dict[str, tuple[str, ...]] = field(default_factory=dict)
    released: bool | None = None


@dataclass
class _Record:
    """What is remembered of an attempt after its resources are gone."""

    metadata: dict[str, Any] = field(default_factory=dict)
    facts: dict[str, Any] = field(default_factory=dict)
    token: str = field(default="", repr=False)
    # The redacted request log of the package-registry relay.
    package_log: bytes | None = None


class _JobView:
    """A job row with some columns replaced."""

    def __init__(self, job: Any, **changes: Any) -> None:
        self._job = job
        self.__dict__.update(changes)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.__dict__["_job"], name)


# The task folder


def _refuse_excluded(task: str, version: str) -> None:
    """Raise when the last name of an ID or a path is excluded, however it is spelled."""
    names = [part.partition("@")[0].strip() for part in re.split(r"[/\\]", task)]
    names = [name.casefold() for name in names if name not in ("", ".")]
    if not names or names[-1] == "..":
        raise RunnerExecutionError(f"{task!r} does not name a task")
    if names[-1] in EXCLUDED_TASKS[version]:
        raise RunnerUnavailableError(f"task {task!r} is excluded from version {version}")


def harbor_job(job: Any) -> HarborJob:
    """Return the validated ``harbor`` harness option of a job."""
    options = _load_json_object(getattr(job, "harness_options_json", None), "harness_options")
    raw = options.get(HARBOR_OPTION)
    if not isinstance(raw, Mapping):
        raise RunnerExecutionError(f"container job requires the harness option {HARBOR_OPTION!r}")
    values = [raw.get(name) for name in ("benchmark", "version", "task")]
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise RunnerExecutionError(
            f"harness option {HARBOR_OPTION!r} requires the strings benchmark, version and task"
        )
    result = HarborJob(*(str(value).strip() for value in values))
    if result.version not in EXCLUDED_TASKS:
        raise RunnerUnavailableError(f"benchmark version {result.version!r} is not supported")
    _refuse_excluded(result.task, result.version)
    try:
        result = replace(result, package_registries=check_job_agent_network(job))
    except PolicyViolationError as exc:
        raise RunnerUnavailableError(str(exc)) from None
    if raw.get("images") is None:
        return result
    if result.version not in PINNED_IMAGE_VERSIONS:
        raise RunnerUnavailableError(f"version {result.version} has no recorded images")
    return replace(result, images=_task_images(job, raw["images"]))


def _task_images(job: Any, raw: Any) -> TaskImages:
    services = raw.get("services", {}) if isinstance(raw, Mapping) else None
    if not isinstance(services, Mapping) or set(raw) - {"services", "verifier"}:
        raise RunnerExecutionError("harbor.images must have the fields services and verifier")
    name = getattr(job, "docker_image", None)
    if not isinstance(name, str) or not name.strip():
        raise RunnerExecutionError("a job with harbor.images requires docker_image")
    if MAIN_SERVICE in services:
        raise RunnerExecutionError("the image of main belongs in docker_image and image_digest")
    found = {**services, MAIN_SERVICE: getattr(job, "image_digest", None)}
    found["the verifier"] = raw.get("verifier")
    for owner, digest in found.items():
        if not isinstance(digest, str) or not _IMAGE_ID_RE.fullmatch(digest):
            raise RunnerExecutionError(f"the recorded image of {owner} is not an image ID")
    return TaskImages(name.strip(), found[MAIN_SERVICE], dict(services), found["the verifier"])


def other_task_images(job: Any) -> list[str]:
    """Return the IDs of the images that a ``container`` job needs besides its main one."""
    images = harbor_job(job).images
    return [] if images is None else images.others()


def _table(data: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = data.get(name, {})
    if not isinstance(value, Mapping):
        raise RunnerExecutionError(f"task.toml: {name} must be a table")
    return value


def _seconds(table: Mapping[str, Any], name: str, default: float | None) -> float | None:
    value = table.get(name, default)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RunnerExecutionError(f"task.toml: {name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise RunnerExecutionError(f"task.toml: {name} must be positive")
    return float(value)


def _read_task_file(folder: Path, name: str) -> str:
    path = folder / name
    try:
        if not stat.S_ISREG(os.lstat(path).st_mode):
            raise RunnerExecutionError(f"{name} of the task is not a regular file")
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise RunnerExecutionError(f"{name} of the task cannot be read: {exc}") from None


def _strip_canary(text: str) -> str:
    """Drop the marker lines at the top, as Harbor does before it shows an instruction."""
    lines = text.split("\n")
    start = 0
    while start < len(lines) and _CANARY_RE.fullmatch(lines[start].strip()):
        start += 1
    while start < len(lines) and not lines[start].strip():
        start += 1
    return "\n".join(lines[start:])


# The Compose file of a task


_KEPT_TAGS = ("tag:yaml.org,2002:null", "tag:yaml.org,2002:merge")


class _ComposeLoader(yaml.SafeLoader):
    """Reads every scalar but null as text, so that no value changes on its way to Compose."""

    yaml_implicit_resolvers = {
        first: [item for item in resolvers if item[0] in _KEPT_TAGS]
        for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
    }

    def fetch_tag(self) -> None:
        # A tag such as ``!!int`` would make another type than the checks expect.
        raise ValueError("uses a tag")


def _load_yaml(text: str) -> Any:
    """Return the one document of ``text``; raise when its aliases make it too large."""
    loader = _ComposeLoader(text)
    try:
        root = loader.get_single_node()
        # Before the values are made, because merge keys already copy what they refer to.
        pending = [] if root is None else [(root, 1)]
        count = 0
        while pending:
            node, depth = pending.pop()
            count += 1
            if count > MAX_COMPOSE_NODES or depth > MAX_COMPOSE_DEPTH:
                raise ValueError("is too large or too deep")
            if isinstance(node, yaml.MappingNode):
                pending.extend((item, depth + 1) for pair in node.value for item in pair)
            elif isinstance(node, yaml.SequenceNode):
                pending.extend((item, depth + 1) for item in node.value)
        return None if root is None else loader.construct_document(root)
    finally:
        loader.dispose()


# What ``$`` starts in Compose: an escaped ``$``, or a variable, which is refused.
_VARIABLE_RE = re.compile(r"\$(\$|\{|[A-Za-z_])")
_SERVICE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_SIZE_RE = re.compile(r"([0-9]+)(\.[0-9]+)?\s*([bkmg]b?)?", re.IGNORECASE)
_PORT_RE = re.compile(r"[0-9]+(-[0-9]+)?(/(tcp|udp))?")
_CONDITIONS = frozenset({"service_started", "service_healthy", "service_completed_successfully"})
_HEALTHCHECK_TEXTS = frozenset({"interval", "timeout", "start_period", "start_interval"})
# Folders of the main container that the runner or Harbor fills.
_RESERVED_TARGETS = (
    OUT_CONTAINER_DIR,
    AGENT_BIN_CONTAINER_DIR,
    CONFIG_CONTAINER_DIR,
    "/logs",
    "/tests",
    "/solution",
)


def _plain(value: Any) -> Any:
    """Return a value as Compose would see it: ``$$`` is ``$``, and variables are refused."""

    def replaced(match: re.Match[str]) -> str:
        if match.group(1) != "$":
            raise ValueError("uses a variable")
        return "$"

    if isinstance(value, str):
        return _VARIABLE_RE.sub(replaced, value)
    if isinstance(value, list):
        return [_plain(item) for item in value]
    if isinstance(value, Mapping):
        return {_plain(key): _plain(item) for key, item in value.items()}
    return value


def _escaped(value: Any) -> Any:
    """Undo :func:`_plain` for a file that Compose reads."""
    if isinstance(value, str):
        return value.replace("$", "$$")
    if isinstance(value, (list, tuple)):
        return [_escaped(item) for item in value]
    if isinstance(value, Mapping):
        return {_escaped(key): _escaped(item) for key, item in value.items()}
    return value


def _text(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("must be a text")
    return value


def _texts(value: Any) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError("must be a list of texts")
    return value


def _command(value: Any) -> str | list[str]:
    return value if isinstance(value, str) else _texts(value)


def _boolean(value: Any) -> bool:
    if value not in ("true", "false"):
        raise ValueError("must be true or false")
    return value == "true"


def _positive_integer(value: Any) -> int:
    if not isinstance(value, str) or not re.fullmatch("[0-9]+", value) or int(value) <= 0:
        raise ValueError("must be a positive integer")
    return int(value)


def _positive_number(value: Any) -> float:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]+(\.[0-9]+)?", value):
        raise ValueError("must be a positive number")
    if not 0 < float(value) < math.inf:
        raise ValueError("must be a positive number")
    return float(value)


def _size(value: Any) -> str:
    found = _SIZE_RE.fullmatch(value) if isinstance(value, str) else None
    # Docker takes less than one byte, like 0, as no limit.
    if found is None or int(found.group(1)) <= 0:
        raise ValueError("must be a positive size")
    return value


def _environment(value: Any) -> dict[str, str]:
    if isinstance(value, list):
        pairs = [item.partition("=") for item in _texts(value)]
        if not all(name and separator for name, separator, _ in pairs):
            raise ValueError("must give every variable a value")
        value = {name: text for name, _, text in pairs}
    if not isinstance(value, Mapping) or not all(
        isinstance(name, str) and name and isinstance(text, str) for name, text in value.items()
    ):
        # Compose would take a missing value from its own environment.
        raise ValueError("must give every variable a value")
    return dict(value)


def _ports(value: Any) -> list[str]:
    if not all(_PORT_RE.fullmatch(item) for item in _texts(value)):
        raise ValueError("must be a list of ports")
    return value


def _added_capabilities(value: Any) -> list[str]:
    names = {item.upper().removeprefix("CAP_") for item in _texts(value)}
    if names - {"SYS_PTRACE"}:
        raise ValueError("may add no capability but SYS_PTRACE")
    return sorted(names)


def _depends_on(value: Any) -> dict[str, dict[str, str]]:
    if isinstance(value, list):
        return {name: {"condition": "service_started"} for name in _texts(value)}
    if not isinstance(value, Mapping):
        raise ValueError("must be a list or a table")
    for name, options in value.items():
        if (
            not isinstance(name, str)
            or not isinstance(options, Mapping)
            or set(options) != {"condition"}
            or not isinstance(options["condition"], str)
            or options["condition"] not in _CONDITIONS
        ):
            raise ValueError("may only have a known condition for each service")
    return {name: dict(options) for name, options in value.items()}


def _healthcheck(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("must be a table")
    result: dict[str, Any] = {}
    for name, item in value.items():
        if name == "test":
            result[name] = _command(item)
        elif name == "retries":
            result[name] = _positive_integer(item)
        elif name == "disable":
            result[name] = _boolean(item)
        elif name in _HEALTHCHECK_TEXTS:
            result[name] = _text(item)
        else:
            raise ValueError(f"has the unsupported setting {name}")
    return result


# Every setting that a service may have, and what checks it.  ``network_mode`` and ``volumes``
# depend on the rest of the file.
_SERVICE_SETTINGS: Mapping[str, Callable[[Any], Any]] = {
    "cap_add": _added_capabilities,
    "cap_drop": _texts,
    "command": _command,
    "cpus": _positive_number,
    "depends_on": _depends_on,
    "entrypoint": _command,
    "environment": _environment,
    "expose": _ports,
    "healthcheck": _healthcheck,
    "init": _boolean,
    "mem_limit": _size,
    "pids_limit": _positive_integer,
    "read_only": _boolean,
    "shm_size": _size,
    "stop_grace_period": _text,
    "stop_signal": _text,
    "user": _text,
    "working_dir": _text,
}
# The recorded image takes their place.
_IMAGE_SETTINGS = frozenset({"build", "image", "pull_policy"})


def _mount(value: Any, volumes: Iterable[str], root: str) -> dict[str, Any]:
    """Check one mount; the source of a bind mount becomes relative to ``root``."""
    if isinstance(value, str):
        parts = value.split(":")
        if len(parts) == 1:
            parts = ["", *parts]
        if len(parts) > 3 or (len(parts) == 3 and parts[2] not in ("ro", "rw")):
            raise ValueError("has an unsupported mount")
        source, target, read_only = parts[0], parts[1], parts[2:] == ["ro"]
        kind = "bind" if source.startswith((".", "/", "~")) else "volume"
    elif isinstance(value, Mapping) and not set(value) - {"type", "source", "target", "read_only"}:
        kind, source, target = (value.get(name, "") for name in ("type", "source", "target"))
        read_only = _boolean(value.get("read_only", "false"))
    else:
        raise ValueError("has an unsupported mount")
    if not isinstance(source, str) or not isinstance(target, str) or not target.startswith("/"):
        raise ValueError("has a mount without an absolute target")
    target = os.path.normpath("/" + target.lstrip("/"))
    for reserved in _RESERVED_TARGETS:
        if os.path.commonpath([target, reserved]) in (target, reserved):
            raise ValueError(f"has a mount over {reserved}")
    result: dict[str, Any] = {"type": kind, "target": target}
    if kind == "volume":
        if source and source not in volumes:
            raise ValueError("has a mount of an undeclared volume")
        if source:
            result["source"] = source
    elif kind == "bind":
        if not source or source.startswith(("/", "~")):
            raise ValueError("has a mount of a folder of the host")
        if not read_only:
            raise ValueError("has a writable mount of a file of the task")
        found = os.path.realpath(os.path.join(root, source))
        if os.path.commonpath([found, root]) != root or not os.path.exists(found):
            raise ValueError("has a mount that is not in environment/")
        result["source"] = os.path.relpath(found, root)
    else:
        raise ValueError("has an unsupported mount")
    if read_only:
        result["read_only"] = True
    return result


def read_compose(
    folder: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, tuple[dict[str, Any], ...]], tuple[str, ...]]:
    """Return the services, their mounts and the named volumes of ``environment/``.

    Only settings of the lists above are accepted; without a file there is only ``main``.
    """

    def refuse(reason: str) -> RunnerUnavailableError:
        return RunnerUnavailableError(f"task is not supported: its Compose file {reason}")

    path = folder / "environment" / "docker-compose.yaml"
    if not os.path.lexists(path):
        return {MAIN_SERVICE: {}}, {}, ()
    text = _read_task_file(folder, "environment/docker-compose.yaml")
    if len(text) > MAX_COMPOSE_BYTES:
        raise refuse("is too large")
    try:
        data = _plain(_load_yaml(text))
    except (yaml.YAMLError, RecursionError, TypeError, OverflowError):
        raise refuse("is not valid YAML") from None
    except ValueError as exc:
        raise refuse(str(exc)) from None
    if not isinstance(data, Mapping) or not isinstance(data.get("services"), Mapping):
        raise refuse("has no services")
    if unknown := set(data) - {"services", "version", "volumes"}:
        raise refuse(f"has the unsupported part {sorted(map(str, unknown))[0]}")
    volumes = data.get("volumes") or {}
    if not isinstance(volumes, Mapping) or any(volumes.values()):
        raise refuse("has a volume with settings")
    if not all(isinstance(name, str) and _SERVICE_RE.fullmatch(name) for name in volumes):
        raise refuse("has a volume with an unusable name")

    raw = {MAIN_SERVICE: {}, **data["services"]}
    root = os.path.realpath(folder / "environment")
    services: dict[str, dict[str, Any]] = {}
    mounts: dict[str, tuple[dict[str, Any], ...]] = {}
    for service, settings in raw.items():
        if not isinstance(service, str) or not _SERVICE_RE.fullmatch(service):
            raise refuse("has a service with an unusable name")
        settings = {} if settings is None else settings
        if not isinstance(settings, Mapping):
            raise refuse(f"has no table for the service {service}")
        services[service] = checked = {}
        for name, value in settings.items():
            try:
                if name in _IMAGE_SETTINGS:
                    continue
                if name == "network_mode":
                    other = _text(value).removeprefix("service:")
                    if other == value or other == service or other not in raw:
                        raise ValueError("may only be service:<another service>")
                    if "network_mode" in (raw[other] or {}):
                        raise ValueError("leads to a service without a network of its own")
                    checked[name] = value
                elif name == "volumes":
                    if not isinstance(value, list):
                        raise ValueError("must be a list")
                    mounts[service] = tuple(_mount(item, volumes, root) for item in value)
                elif name in _SERVICE_SETTINGS:
                    checked[name] = _SERVICE_SETTINGS[name](value)
                else:
                    raise ValueError("is not supported")
            except ValueError as exc:
                raise refuse(f"is refused: {name} of the service {service} {exc}") from None
        if missing := set(checked.get("depends_on", ())) - set(raw):
            raise refuse(f"depends on the unknown service {sorted(missing)[0]}")
    return services, mounts, tuple(volumes)


def _unlimited(table: Mapping[str, Any], service: Mapping[str, Any]) -> frozenset[str]:
    """Return which of ``mem_limit`` and ``cpus`` Harbor and Compose would leave open."""
    names = set()
    if not (table.get("memory_mb") or table.get("memory") or "mem_limit" in service):
        names.add("mem_limit")
    if not (table.get("cpus") or "cpus" in service):
        names.add("cpus")
    return frozenset(names)


def _stated_memory(table: Mapping[str, Any], service: Mapping[str, Any]) -> str | None:
    """Return the memory that the Compose service or the table of task.toml states."""
    if "mem_limit" in service:
        return str(service["mem_limit"])
    size = table.get("memory_mb")
    if isinstance(size, (int, float)) and not isinstance(size, bool) and 0 < size < math.inf:
        return f"{math.ceil(size)}m"
    size = table.get("memory")
    return size.strip() if isinstance(size, str) and size.strip() else None


def compose_image_sources(folder: Path) -> dict[str, dict[str, Any]]:
    """Return ``build`` and ``image`` of each service of ``environment/docker-compose.yaml``.

    :func:`read_compose` leaves them out; the file must pass it first.  Without a file there is
    only ``main``, with nothing stated.
    """
    services, _, _ = read_compose(folder)
    path = folder / "environment" / "docker-compose.yaml"
    raw: Any = {}
    if os.path.lexists(path):
        raw = _plain(_load_yaml(_read_task_file(folder, "environment/docker-compose.yaml")))
        raw = raw["services"]
    return {
        name: {
            key: value for key, value in (raw.get(name) or {}).items() if key in ("build", "image")
        }
        for name in services
    }


def _is_folder(path: Path) -> bool:
    """Whether ``path`` is a folder and not a link to one."""
    try:
        return stat.S_ISDIR(os.lstat(path).st_mode)
    except OSError:
        return False


def _load_separate(
    folder: Path, data: Mapping[str, Any], images: TaskImages, refuse: Callable[[str], None]
) -> SeparateTask:
    """Read what a task with recorded images has besides its main container."""
    for name in ("environment", "tests"):
        # Behind a link, "inside environment/" would mean another folder.
        if not _is_folder(folder / name):
            refuse(f"{name}/ is not a folder of its own")
    environment, verifier = _table(data, "environment"), _table(data, "verifier")
    # Harbor itself would take the environment of the task for an absent table.
    own = _table(verifier, "environment") if "environment" in verifier else environment
    if verifier.get("environment_mode", "separate") != "separate" or (
        "environment_mode" not in verifier and "environment" not in verifier
    ):
        refuse("its verifier has no environment of its own")
    if own.get("gpus") or own.get("tpu"):
        refuse("its verifier needs a GPU or TPU")
    if str(own.get("os", "linux")).lower() != "linux":
        refuse("its verifier does not run on Linux")
    if own.get("network_mode") not in (None, "public", "no-network") or (
        own.get("allowed_hosts") is not None
    ):
        refuse("its verifier restricts the network to some hosts")
    for table in (environment, own):
        if not isinstance(table.get("allow_internet", True), bool):
            raise RunnerExecutionError("task.toml: allow_internet must be true or false")
    mode, internet = own.get("network_mode"), own.get("allow_internet")
    if mode is not None and internet is not None and internet != (mode == "public"):
        refuse("allow_internet and network_mode of its verifier contradict each other")
    has_network = mode != "no-network" and internet is not False
    if not has_network and verifier.get("network_mode") is not None:
        refuse("its verifier changes the network while it runs")
    for name in ("environment/.env", "tests/.env"):
        if os.path.lexists(folder / name):
            refuse(f"it has {name}, which Compose would read")
    for suffix in ("yaml", "yml"):
        if os.path.lexists(folder / "tests" / f"docker-compose.{suffix}"):
            refuse("its verifier uses Docker Compose")
    if not own.get("docker_image") and not (folder / "tests" / "Dockerfile").is_file():
        refuse("its verifier has no image of its own")

    services, mounts, volumes = read_compose(folder)
    if set(images.services) != set(services) - {MAIN_SERVICE}:
        refuse("the job does not record exactly the images of its Compose services")
    collect = verifier.get("collect", [])
    artifacts = data.get("artifacts", [])
    if not isinstance(collect, list) or not isinstance(artifacts, list):
        raise RunnerExecutionError("task.toml: collect and artifacts must be lists")
    if not all(isinstance(item, Mapping) for item in collect):
        raise RunnerExecutionError("task.toml: collect must be a list of tables")
    for item in (*collect, *artifacts):
        service = item.get("service") if isinstance(item, Mapping) else None
        if service is not None and (not isinstance(service, str) or service not in services):
            refuse("it collects files of a service that it does not have")
    servers = environment.get("mcp_servers", [])
    if not isinstance(servers, list) or not all(isinstance(item, Mapping) for item in servers):
        raise RunnerExecutionError("task.toml: mcp_servers must be a list of tables")
    return SeparateTask(
        services=services,
        mounts=mounts,
        volumes=volumes,
        main_unlimited=_unlimited(environment, services[MAIN_SERVICE]),
        verifier_unlimited=_unlimited(own, {}),
        verifier_has_network=has_network,
        collect_timeout=sum(_seconds(item, "timeout_sec", 60.0) or 60.0 for item in collect),
        mcp_servers=tuple(str(item.get("name")) for item in servers),
        skills=bool(environment.get("skills_dir")),
        service_memory={
            name: _stated_memory(environment if name == MAIN_SERVICE else {}, settings)
            for name, settings in services.items()
        },
        verifier_memory=_stated_memory(own, {}),
    )


def load_task(folder: Path, images: TaskImages | None = None) -> HarborTask:
    """Read a task folder; raise when this runner cannot run it as Harbor would.

    With the ``images`` that the job records, the task may use Compose, and it must have a
    separate verifier.
    """
    try:
        data = tomllib.loads(_read_task_file(folder, "task.toml"))
    except tomllib.TOMLDecodeError:
        # The message may quote the file, and the file may hold grading fields.
        raise RunnerExecutionError("task.toml is not valid TOML") from None
    environment = _table(data, "environment")
    agent = _table(data, "agent")
    verifier = _table(data, "verifier")

    def refuse(reason: str) -> None:
        raise RunnerUnavailableError(f"task is not supported: {reason}")

    if data.get("steps"):
        refuse("it has several steps")
    if any(
        os.path.lexists(folder / "environment" / f"docker-compose.{suffix}")
        # Harbor does not read a file with the other ending.
        for suffix in (("yaml", "yml") if images is None else ("yml",))
    ):
        refuse("it uses Docker Compose")
    image = environment.get("docker_image")
    if image is None and images is not None:
        image = images.main_name
    if not isinstance(image, str) or not image.strip():
        refuse("it has no docker_image, and images are never built")
    gpus = environment.get("gpus")
    if (gpus is not None and gpus != 0) or environment.get("tpu"):
        refuse("it needs a GPU or TPU")
    if str(environment.get("os", "linux")).lower() != "linux":
        refuse("it does not run on Linux")
    # Harbor would run and build further images for these.
    if images is None and (
        verifier.get("environment") is not None or verifier.get("environment_mode") == "separate"
    ):
        refuse("its verifier has an environment of its own")
    for table in (environment, agent, verifier):
        if (
            table.get("network_mode") not in (None, "public")
            or table.get("allowed_hosts") is not None
            or table.get("allow_internet") is False
        ):
            refuse("it restricts the network")

    workdir = environment.get("workdir")
    user = agent.get("user")
    if workdir is not None and not isinstance(workdir, str):
        raise RunnerExecutionError("task.toml: workdir must be a string")
    if user is not None and (
        isinstance(user, bool) or not isinstance(user, (int, str)) or not str(user).strip()
    ):
        raise RunnerExecutionError("task.toml: user must be a name or a number")
    separate = None if images is None else _load_separate(folder, data, images, refuse)
    prompt = _strip_canary(_read_task_file(folder, "instruction.md"))
    if not prompt.strip():
        raise RunnerExecutionError("instruction.md of the task is empty")
    return HarborTask(
        prompt=prompt,
        docker_image=str(image).strip(),
        workdir=workdir,
        agent_user=None if user is None else str(user).strip(),
        agent_timeout=_seconds(agent, "timeout_sec", None),
        verifier_timeout=_seconds(verifier, "timeout_sec", 600.0) or 600.0,
        build_timeout=_seconds(environment, "build_timeout_sec", 600.0) or 600.0,
        separate=separate,
    )


def _is_solution(relative: str) -> bool:
    return relative.split("/", 1)[0].casefold() == "solution"


def _link_stays_inside(root: str, folder: str, link: str) -> bool:
    """Follow a link of ``folder`` (relative to ``root``) one name at a time.

    No step may touch anything outside ``root`` or in ``solution/``, not even on the way to a
    harmless end: the same steps can end elsewhere in a copy of the folder.
    """
    if os.path.isabs(link):
        return False
    place = [part for part in folder.split("/") if part]
    pending = link.split("/")[::-1]
    links = 0
    while pending:
        part = pending.pop()
        if part in ("", "."):
            continue
        if part == "..":
            if not place:
                return False
            place.pop()
            continue
        place.append(part)
        if _is_solution(place[0]):
            return False
        path = os.path.join(root, *place)
        if os.path.islink(path):
            links += 1
            target = os.readlink(path)
            if links > MAX_LINKS or os.path.isabs(target):
                return False
            place.pop()
            pending.extend(target.split("/")[::-1])
    return True


def _check_link(root: str, relative: str) -> str:
    """Return the target of a link below ``root``; raise when it leads out of there."""
    link = os.readlink(os.path.join(root, relative))
    folder = os.path.dirname(relative)
    # The path must stay inside as it is written, too.
    written = os.path.normpath(os.path.join(folder, link))
    if (
        written.split("/", 1)[0] == ".."
        or _is_solution(written)
        or not _link_stays_inside(root, folder, link)
    ):
        raise RunnerExecutionError(f"task has a link that leaves its folder: {relative}")
    return link


def copy_task(source: Path, target: Path) -> None:
    """Copy a task folder without ``solution/``; refuse links that lead out of it."""
    root = os.path.realpath(source)

    def copy(relative: str) -> None:
        folder = os.path.join(root, relative)
        os.mkdir(target / relative, 0o700)
        for entry in sorted(os.scandir(folder), key=lambda item: item.name):
            name = os.path.join(relative, entry.name)
            if _is_solution(name):
                continue
            if entry.is_symlink():
                os.symlink(_check_link(root, name), target / name)
            elif entry.is_dir(follow_symlinks=False):
                copy(name)
            elif entry.is_file(follow_symlinks=False):
                shutil.copy2(entry.path, target / name, follow_symlinks=False)
            else:
                raise RunnerExecutionError(f"task has a special file: {name}")
        shutil.copystat(folder, target / relative)
        os.chmod(target / relative, os.stat(target / relative).st_mode | 0o700)

    def fail(exc: OSError) -> None:
        raise exc

    try:
        copy("")
        # The source may have changed meanwhile, so what counts is where the copy leads.
        copied = os.path.realpath(target)
        for folder, folders, files in os.walk(copied, onerror=fail):
            for name in (*folders, *files):
                path = os.path.join(folder, name)
                if os.path.islink(path):
                    _check_link(copied, os.path.relpath(path, copied))
    except OSError as exc:
        raise RunnerExecutionError(f"failed to copy the task: {exc.strerror or exc}") from None


# Harbor


def _harbor_env(work_dir: Path) -> dict[str, str]:
    """Return the whole environment of a Harbor process; nothing else is inherited."""
    home, temporary = work_dir / "home", work_dir / "tmp"
    for folder in (home, temporary):
        folder.mkdir(mode=0o700, exist_ok=True)
    return {
        "PATH": os.environ.get("PATH", os.defpath),
        "HOME": str(home),
        "TMPDIR": str(temporary),
        "LANG": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        # Harbor reports every trial to its makers unless this is 0.
        "HARBOR_TELEMETRY": "0",
    }


def find_harbor() -> str:
    """Return the path of the Harbor program; raise when its version is not the pinned one."""
    configured = os.environ.get(HARBOR_BIN_ENV, "").strip()
    found = shutil.which(os.path.expanduser(configured) if configured else "harbor")
    if found is None:
        raise RunnerUnavailableError(
            f"Harbor {HARBOR_VERSION} was not found; install it or set {HARBOR_BIN_ENV}"
        )
    program = os.path.abspath(found)
    with tempfile.TemporaryDirectory(prefix="commandinfer-harbor-") as folder:
        result = _run_docker_text(
            [program, "--version"],
            env=_harbor_env(Path(folder)),
            timeout=HARBOR_VERSION_TIMEOUT_SECONDS,
        )
    if not result.ok:
        raise RunnerUnavailableError(f"Harbor did not report its version: {result.detail()}")
    version = result.stdout.strip()
    if version != HARBOR_VERSION:
        raise RunnerUnavailableError(
            f"Harbor {HARBOR_VERSION} is required, not {_truncate(version, 40)!r}"
        )
    return program


def _listen(path: Path) -> socket.socket:
    """Listen on a Unix socket at ``path``, which may be too long to be bound directly."""
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        if len(os.fsencode(path)) <= MAX_SOCKET_PATH_BYTES:
            listener.bind(str(path))
        else:
            with tempfile.TemporaryDirectory(prefix="ci-") as short:
                link = Path(short) / "d"
                link.symlink_to(path.parent)
                listener.bind(str(link / path.name))
        os.chmod(path, 0o600)
        listener.listen(1)
    except OSError as exc:
        listener.close()
        raise RunnerExecutionError(f"failed to open the Harbor socket: {exc}") from None
    return listener


def _open_without_links(root: Path) -> Callable[[str, int], int]:
    """Return an ``open()`` opener for regular files below ``root`` that follows no link."""

    def opener(path: str, flags: int) -> int:
        safe = os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
        *folders, name = Path(path).relative_to(root).parts
        folder = os.open(root, os.O_RDONLY | os.O_DIRECTORY | safe)
        try:
            for part in folders:
                inner = os.open(part, os.O_RDONLY | os.O_DIRECTORY | safe, dir_fd=folder)
                os.close(folder)
                folder = inner
            found = os.open(name, flags | safe, dir_fd=folder)
        finally:
            os.close(folder)
        if not stat.S_ISREG(os.fstat(found).st_mode):
            os.close(found)
            raise OSError("not a regular file")
        return found

    return opener


def _reward(result: Mapping[str, Any]) -> tuple[float | None, dict[str, Any]]:
    """Return the valid reward of a ``result.json`` or ``None``, and all its rewards."""
    verifier = result.get("verifier_result")
    rewards = verifier.get("rewards") if isinstance(verifier, Mapping) else None
    if not isinstance(rewards, Mapping):
        return None, {}
    numbers = {
        str(name): value
        for name, value in rewards.items()
        if not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)
    }
    if result.get("reward_valid", True) is not True:
        # Harbor says so when the trial broke in a way that makes the number meaningless.
        value = None
    elif "reward" in rewards:
        value = numbers.get("reward")
    else:
        value = next(iter(numbers.values())) if len(rewards) == len(numbers) == 1 else None
    return (None if value is None else float(value)), numbers


class HarborAttemptExecutor(ImageAttemptExecutor):
    """Run the agent in the container of a Harbor trial, and let Harbor grade it."""

    def __init__(self, *args: Any, package_session: Any = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._package = package_session
        self._runs: dict[tuple[int, int], _HarborRun] = {}
        self._records: dict[tuple[int, int], _Record] = {}

    # What the runner keeps of an attempt

    @staticmethod
    def _key(request: Any) -> tuple[int, int]:
        return int(request.job.id), int(request.attempt.attempt_no)

    def record(self, request: Any) -> _Record:
        with self._lock:
            return self._records.setdefault(self._key(request), _Record())

    def forget(self, request: Any) -> None:
        with self._lock:
            self._records.pop(self._key(request), None)

    def publish(self, request: Any) -> None:
        """Store the facts next to the ownership record, which the update replaces."""
        record = self.record(request)
        self._emit_runtime(
            request, {"runner_metadata_json": {**record.metadata, "harbor": dict(record.facts)}}
        )

    def redact(self, request: Any, text: str) -> str:
        """Replace the attempt's token and every secret of this process."""
        names = {"RUNPOD_API_KEY", "HF_TOKEN", *child_secret_env_names(self._extra_secret_envs)}
        names.update(self._extra_secret_envs)
        values = {self.record(request).token}
        for name, value in os.environ.items():
            if name in names or name.upper().endswith(_SENSITIVE_ENV_SUFFIXES):
                values.add(value.strip())
        for value in sorted(values, key=len, reverse=True):
            if len(value) >= _MIN_SECRET_LENGTH:
                text = text.replace(value, _REDACTED)
        return text

    def redact_exception(self, request: Any, error: BaseException) -> None:
        """Redact an exception and what caused it in place, so that its type stays."""

        def clean(value: Any) -> Any:
            if isinstance(value, str):
                return self.redact(request, value)
            if isinstance(value, bytes):
                text = value.decode("utf-8", errors="surrogateescape")
                return self.redact(request, text).encode("utf-8", errors="surrogateescape")
            if type(value) in (list, tuple):
                return type(value)(clean(item) for item in value)
            return value

        pending: list[BaseException | None] = [error]
        seen: set[int] = set()
        while pending:
            current = pending.pop()
            if current is None or id(current) in seen:
                continue
            seen.add(id(current))
            pending.extend((current.__cause__, current.__context__))
            current.args = clean(current.args)
            # An OSError shows these instead of its arguments; notes are in vars().
            names = ("strerror", "filename", "filename2") if isinstance(current, OSError) else ()
            for name in (*names, *vars(current)):
                value = getattr(current, name, None)
                cleaned = clean(value)
                if cleaned != value:
                    setattr(current, name, cleaned)

    # Docker

    def _docker(self, *args: str, timeout: float | None = None) -> Any:
        return _run_docker_text(
            [self.config.docker_bin, *args],
            env=self._control_env(),
            timeout=self.config.cleanup_timeout_s if timeout is None else timeout,
        )

    def _docker_json(self, label: str, *args: str) -> Any:
        result = self._docker(*args)
        if not result.ok:
            raise RunnerExecutionError(f"{label} failed: {result.detail()}")
        try:
            return json.loads(result.stdout.strip() or "null")
        except ValueError:
            raise RunnerExecutionError(f"{label} returned no valid JSON") from None

    def image_workdir(self, image_ref: str) -> str:
        result = self._docker(
            "image", "inspect", "--format", "{{json .Config.WorkingDir}}", image_ref
        )
        if not result.ok:
            raise RunnerUnavailableError(
                f"local image {image_ref!r} is not available (no pull is attempted): "
                f"{result.detail()}"
            )
        try:
            value = json.loads(result.stdout.strip() or "null")
        except ValueError:
            value = None
        return value if isinstance(value, str) and value.strip() else "/"

    def _networks(self, container: str) -> dict[str, tuple[str, ...]]:
        """Return the networks of a container and its names in each."""
        data = self._docker_json(
            "network inspection",
            "inspect",
            "--format",
            "{{json .NetworkSettings.Networks}}",
            container,
        )
        if not isinstance(data, Mapping):
            raise RunnerExecutionError("network inspection returned no networks")
        networks: dict[str, tuple[str, ...]] = {}
        for name, settings in data.items():
            aliases = settings.get("Aliases") if isinstance(settings, Mapping) else None
            networks[str(name)] = tuple(item for item in aliases or () if isinstance(item, str))
        return networks

    def _change_networks(
        self,
        container: str,
        *,
        join: Mapping[str, Sequence[str]],
        leave: Iterable[str],
    ) -> None:
        """Move a container between networks and prove that it is in ``join`` only."""
        for name, aliases in join.items():
            options = [part for alias in aliases for part in ("--alias", alias)]
            result = self._docker("network", "connect", *options, name, container)
            if not result.ok:
                raise RunnerExecutionError(f"failed to connect the container: {result.detail()}")
        for name in leave:
            result = self._docker("network", "disconnect", name, container)
            if not result.ok:
                raise RunnerExecutionError(f"failed to disconnect the container: {result.detail()}")
        if set(self._networks(container)) != set(join):
            raise RunnerExecutionError("the container is not in the expected networks")

    # Harbor

    def _docker_access(self, run: _HarborRun) -> dict[str, str]:
        """Give Harbor the same Docker daemon and Compose, without the user's Docker folder."""
        program = shutil.which(self.config.docker_bin)
        if program is None:
            raise RunnerUnavailableError("the docker program was not found")
        host = self._docker("context", "inspect", "--format", "{{.Endpoints.docker.Host}}")
        if not host.ok or not host.stdout.strip():
            raise RunnerUnavailableError(f"the Docker address is unknown: {host.detail()}")
        plugins = self._docker_json(
            "Docker plugin search", "info", "--format", "{{json .ClientInfo.Plugins}}"
        )
        folders = [
            os.path.dirname(plugin["Path"])
            for plugin in (plugins if isinstance(plugins, list) else ())
            if isinstance(plugin, Mapping)
            and plugin.get("Name") == "compose"
            and isinstance(plugin.get("Path"), str)
        ]
        if not folders:
            raise RunnerUnavailableError("the Docker Compose plugin was not found")
        config_dir, path_dir = run.work_dir / "docker", run.work_dir / "path"
        config_dir.mkdir(mode=0o700)
        path_dir.mkdir(mode=0o700)
        (config_dir / "config.json").write_text(
            json.dumps({"cliPluginsExtraDirs": folders}), encoding="utf-8"
        )
        # Harbor always runs a program with the name "docker".
        (path_dir / "docker").symlink_to(os.path.abspath(program))
        access = {name: os.environ[name] for name in _DOCKER_CONNECTION_ENV if os.environ.get(name)}
        return {
            **access,
            "DOCKER_HOST": host.stdout.strip(),
            "DOCKER_CONFIG": str(config_dir),
            "DOCKER_DEFAULT_PLATFORM": run.state.image.platform,
            "PATH": f"{path_dir}{os.pathsep}{os.environ.get('PATH', os.defpath)}",
        }

    def _write_plan(self, run: _HarborRun, images: TaskImages, separate: SeparateTask) -> Path:
        """Write the images and the Compose files that the bridge uses for both projects."""
        labels = {
            "managed_by": "commandinfer",
            "commandinfer.mode": "queue",
            "commandinfer.ownership": run.state.ownership,
            "commandinfer.role": "harbor",
        }
        defaults = {"mem_limit": self.config.memory, "cpus": self.config.cpus}
        root = os.path.realpath(run.work_dir / _TASK_DIR / "environment")
        services: dict[str, dict[str, Any]] = {}
        for name, digest in images.by_service().items():
            settings = separate.services[name]
            unlimited = separate.main_unlimited if name == MAIN_SERVICE else defaults
            services[name] = {
                **{key: defaults[key] for key in unlimited},
                "pids_limit": CONTAINER_PIDS_LIMIT,
                **settings,
                "image": digest,
                "labels": labels,
            }
            if name in separate.mounts:
                services[name]["volumes"] = [
                    {**mount, "source": os.path.normpath(os.path.join(root, mount["source"]))}
                    if mount["type"] == "bind"
                    else dict(mount)
                    for mount in separate.mounts[name]
                ]
        verifier: dict[str, Any] = {
            **{key: defaults[key] for key in separate.verifier_unlimited},
            "pids_limit": CONTAINER_PIDS_LIMIT,
            "image": images.verifier,
            "labels": labels,
        }
        if not separate.verifier_has_network:
            verifier["network_mode"] = "none"
        plan = {
            "agent": {
                "image": images.main,
                "images": images.by_service(),
                "compose": _escaped(
                    {
                        "services": services,
                        "networks": {"default": {"name": run.state.network_name, "external": True}},
                        "volumes": {name: {"labels": labels} for name in separate.volumes},
                    }
                ),
            },
            "verifier": {
                "image": images.verifier,
                "images": {MAIN_SERVICE: images.verifier},
                "network": separate.verifier_has_network,
                "compose": _escaped(
                    {
                        "services": {MAIN_SERVICE: verifier},
                        "networks": {"default": {"labels": labels}},
                    }
                ),
            },
        }
        path = run.work_dir / _PLAN_NAME
        path.write_text(json.dumps(plan), encoding="utf-8")
        return path

    def _start_harbor(self, run: _HarborRun, program: str) -> None:
        work_dir = run.work_dir
        bridge_dir = work_dir / "bridge"
        bridge_dir.mkdir(mode=0o700)
        bridge = resources.files("commandinfer.adapters") / f"{_BRIDGE_MODULE}.py"
        (bridge_dir / f"{_BRIDGE_MODULE}.py").write_bytes(bridge.read_bytes())
        trials_dir = work_dir / "trials"
        trials_dir.mkdir(mode=0o700)
        limit = run.request.timeout_seconds or self.config.edit_timeout_s
        plan: dict[str, str] = {}
        kind = ""
        if run.images is not None and run.task.separate is not None:
            path = self._write_plan(run, run.images, run.task.separate)
            plan = {"COMMANDINFER_HARBOR_PLAN": str(path)}
            kind = "Pinned"
        config = {
            "task": {"path": str(work_dir / _TASK_DIR)},
            "trial_name": run.trial_name,
            "trials_dir": str(trials_dir),
            "agent": {
                "import_path": f"{_BRIDGE_MODULE}:{kind}ParentAgent",
                "override_timeout_sec": math.ceil(limit) + AGENT_TIMEOUT_SLACK_SECONDS,
            },
            "environment": {
                "import_path": f"{_BRIDGE_MODULE}:{kind or 'Local'}DockerEnvironment",
                "force_build": False,
                "delete": True,
                "mounts": [
                    {
                        "type": "bind",
                        "source": str(mount.source),
                        "target": mount.target,
                        **({"read_only": True} if mount.read_only else {}),
                    }
                    for mount in self._edit_mounts(run.state)
                ],
            },
        }
        config_path = work_dir / "config.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        env = {
            **_harbor_env(work_dir),
            **self._docker_access(run),
            "PYTHONPATH": str(bridge_dir),
            # Relative to the working folder: an absolute path may be too long.
            "COMMANDINFER_HARBOR_SOCKET": _SOCKET_NAME,
            "COMMANDINFER_HARBOR_OWNERSHIP": run.state.ownership,
            **plan,
        }
        run.listener = _listen(work_dir / _SOCKET_NAME)
        self._canceller.raise_if_cancelled()
        with (work_dir / "harbor.log").open("xb") as log:
            try:
                run.process = subprocess.Popen(
                    [program, "trial", "start", "-c", str(config_path)],
                    cwd=work_dir,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            except OSError as exc:
                raise RunnerExecutionError(f"failed to start Harbor: {exc}") from None
        run.metadata[RUNNER_METADATA_HARBOR_PROCESS] = {
            "host": run.metadata["host"],
            "pid": run.process.pid,
            "start_time": _process_start_time(run.process.pid, self._extra_secret_envs),
        }
        self._emit_runtime(run.request, {"runner_metadata_json": dict(run.metadata)})

    def _harbor_running(self, run: _HarborRun) -> bool:
        return run.process is not None and run.process.poll() is None

    def _wait_until_ready(self, run: _HarborRun) -> None:
        assert run.listener is not None
        deadline = time.monotonic() + run.task.build_timeout + HARBOR_MARGIN_SECONDS
        received = b""
        while received != _READY_MESSAGE:
            self._canceller.raise_if_cancelled()
            if not self._harbor_running(run):
                raise RunnerExecutionError(
                    f"Harbor ended before the container was ready: {self._harbor_error(run)}"
                )
            if time.monotonic() >= deadline:
                raise RunnerExecutionError("Harbor did not start the container in time")
            source = run.connection or run.listener
            source.settimeout(POLL_SECONDS)
            try:
                if run.connection is None:
                    run.connection, _ = run.listener.accept()
                    continue
                part = run.connection.recv(len(_READY_MESSAGE) - len(received))
            except TimeoutError:
                continue
            except OSError as exc:
                raise RunnerExecutionError(f"the Harbor socket failed: {exc}") from None
            received += part
            if not part or not _READY_MESSAGE.startswith(received):
                raise RunnerExecutionError("Harbor sent an unexpected message")
        run.ready = True

    def _adopt_container(self, run: _HarborRun) -> None:
        """Find the trial's container and prove that it is ours and runs the pinned image."""
        listed = self._docker(
            "ps",
            "-q",
            "--no-trunc",
            "--filter",
            f"label={COMPOSE_PROJECT_LABEL_KEY}={run.project}",
        )
        if not listed.ok:
            raise RunnerExecutionError(f"container search failed: {listed.detail()}")
        found = listed.stdout.split()
        if len(found) != 1:
            raise RunnerExecutionError(f"Harbor started {len(found)} containers instead of one")
        data = self._docker_json(
            "container inspection", "inspect", "--format", "{{json .}}", found[0]
        )
        config = data.get("Config") if isinstance(data, Mapping) else None
        labels = config.get("Labels") if isinstance(config, Mapping) else None
        if not _labels_match(labels, run.state.ownership):
            raise RunnerExecutionError("the container does not carry the attempt's ownership label")
        if data.get("Image") != run.state.image.digest:
            raise RunnerExecutionError("the container does not run the pinned image")
        run.state.edit_container = found[0]
        run.adopted = True

    def _adopt_services(self, run: _HarborRun, images: Mapping[str, str]) -> None:
        """Prove of every container of the task that it is ours and only in our network."""
        listed = self._docker(
            *("ps", "-a", "-q", "--no-trunc"),
            *("--filter", f"label={COMPOSE_PROJECT_LABEL_KEY}={run.project}"),
        )
        if not listed.ok:
            raise RunnerExecutionError(f"container search failed: {listed.detail()}")
        services: dict[str, Mapping[str, Any]] = {}
        for container in listed.stdout.split():
            data = self._docker_json(
                "container inspection", "inspect", "--format", "{{json .}}", container
            )
            config = data.get("Config") if isinstance(data, Mapping) else None
            labels = config.get("Labels") if isinstance(config, Mapping) else None
            if not _labels_match(labels, run.state.ownership):
                raise RunnerExecutionError("a container does not carry the ownership label")
            service = labels.get(_COMPOSE_SERVICE_LABEL_KEY)
            if not isinstance(service, str):
                raise RunnerExecutionError("a container does not name its service")
            if service in services:
                raise RunnerExecutionError(f"the service {service} has several containers")
            services[service] = {**data, "Id": container}
        if set(services) != set(images):
            raise RunnerExecutionError("the containers are not those of the services of the task")
        assert run.task.separate is not None
        for service, data in services.items():
            if data.get("Image") != images[service]:
                raise RunnerExecutionError(f"the service {service} does not run the pinned image")
            host = data.get("HostConfig")
            if not isinstance(host, Mapping) or not _is_harmless(host):
                raise RunnerExecutionError(f"the service {service} has rights it must not have")
            wanted = run.task.separate.services[service].get("network_mode")
            networks = (data.get("NetworkSettings") or {}).get("Networks") or {}
            mode = str(host.get("NetworkMode"))
            if wanted is None:
                owner = data
                fits = set(networks) == {run.state.network_name} and ":" not in mode
            else:
                owner = services[wanted.removeprefix("service:")]
                fits = not networks and mode == f"container:{owner['Id']}"
            if not fits:
                raise RunnerExecutionError(f"the service {service} is not in the expected network")
            if service == MAIN_SERVICE:
                run.address_container = str(owner["Id"])
        run.containers = frozenset(str(data["Id"]) for data in services.values())
        run.state.edit_container = str(services[MAIN_SERVICE]["Id"])
        run.adopted = True

    def _open_task_network(self, run: _HarborRun, images: TaskImages) -> None:
        """Create the network in which the containers of the task will start."""
        proxy_names = {str(urlsplit(str(self._proxy.proxy_url)).hostname).casefold()}
        if run.package is not None:
            proxy_names.add(DEFAULT_PACKAGE_PROXY_ALIAS)
        if proxy_names & {name.casefold() for name in images.by_service()}:
            # It would receive the requests of the agent, and the token with them.
            raise RunnerExecutionError("a service of the task has the name of the proxy")
        run.state.network_created = True
        self._create_attempt_network(run.state)

    def _connect_proxy(self, run: _HarborRun) -> None:
        run.state.proxy_connected = True
        self._proxy.connect_attempt_network(run.state.network_name)
        if run.package is not None:
            run.package.connected = True
            run.package.session.connect_attempt_network(run.state.network_name)

    def _disconnect_proxy(self, run: _HarborRun) -> None:
        """Take the proxies, and nothing else, out of the network of the task."""
        # The one is disconnected even when the other cannot be.
        package_gone = self._disconnect_package(run)
        if not self._proxy.disconnect_attempt_network(
            run.state.network_name, force=True, timeout=self.config.cleanup_timeout_s
        ):
            raise RunnerExecutionError("the proxy could not be disconnected before the grading")
        if not package_gone:
            raise RunnerExecutionError(
                "the package proxy could not be disconnected before the grading"
            )
        left = self._docker_json(
            "network inspection",
            *("network", "inspect", "--format", "{{json .Containers}}", run.state.network_name),
        )
        # Whoever is not a container of the task may be the proxy under any name.
        if not isinstance(left, Mapping) or not set(left) <= run.containers:
            raise RunnerExecutionError("the network of the task is not free of the proxy")
        run.state.proxy_connected = False

    # The package-registry relay (Issue #147)

    def _disconnect_package(self, run: _HarborRun) -> bool:
        access, network = getattr(run, "package", None), run.state.network_name
        if access is None or not access.connected:
            return True
        try:
            gone = bool(access.session.disconnect_attempt_network(network))
        except Exception:
            gone = False
        if gone:
            access.connected = False
        else:
            # Docker cannot remove it before the relay is gone.
            access.session.keep_network(network)
        return gone

    def _open_package(self, run: _HarborRun, address: str) -> None:
        """Let the address of the agent use the relay."""
        assert run.package is not None
        run.package.address = address
        run.package.session.register_attempt(
            job_id=run.state.key[0],
            attempt_no=run.state.key[1],
            container_ip=address,
            network_name=run.state.network_name,
        )

    def _close_package(self, run: _HarborRun) -> None:
        """Revoke the address and record what was fetched; raise when that is not certain."""
        access = run.package
        if access is None or access.address is None or access.closed:
            return
        row = access.session.close_attempt(
            job_id=run.state.key[0],
            attempt_no=run.state.key[1],
            container_ip=access.address,
            network_name=run.state.network_name,
        )
        access.closed = True
        if row is None:
            return  # the registration failed, so the agent never started
        record = self.record(run.request)
        text = access.session.read_log(row).decode("utf-8", errors="replace")
        record.package_log = self.redact(run.request, text).encode("utf-8")
        record.facts["agent_network"] = {
            **record.facts.get("agent_network", {}),
            **{name: row[name] for name in PACKAGE_COUNTS},
        }

    def _stop_agent_quietly(self, run: _HarborRun) -> None:
        """Stop an agent that a failure left running, before its address is revoked."""
        if run.package is None or not run.package.agent_may_run:
            return
        self._docker(
            *("exec", "-u", "0", run.state.edit_container),
            *_script(STOP_AGENT_SCRIPT, _PID_FILE),
        )
        run.package.agent_may_run = False

    def _release_proxies(self, run: _HarborRun) -> bool:
        """Revoke, then disconnect both proxies, while the containers still have the address.

        Every step is tried.  Does nothing for a task without the relay.
        """
        if run.package is None:
            return True
        clean = True
        try:
            self._close_package(run)
        except Exception:
            clean = False
        clean = self._disconnect_package(run) and clean
        if run.state.proxy_connected:
            try:
                gone = bool(
                    self._proxy.disconnect_attempt_network(
                        run.state.network_name, force=True, timeout=self.config.cleanup_timeout_s
                    )
                )
            except Exception:
                gone = False
            run.state.proxy_connected = not gone
            clean = clean and gone
        return clean

    def _isolate(self, run: _HarborRun) -> None:
        """Move the container from its own network to the attempt's internal network."""
        state = run.state
        run.task_networks = self._networks(state.edit_container)
        if not run.task_networks:
            raise RunnerExecutionError("the container has no network to return to")
        state.network_created = True
        self._create_attempt_network(state)
        self._connect_proxy(run)
        self._change_networks(
            state.edit_container, join={state.network_name: ()}, leave=run.task_networks
        )
        run.containers = frozenset({state.edit_container})
        self.record(run.request).facts["isolated"] = run.package is None

    def _stop_agent(self, run: _HarborRun) -> None:
        """Stop the agent and what it is running; servers it left behind are kept."""
        result = self._exec_streaming(
            [
                self.config.docker_bin,
                "exec",
                "-u",
                "0",
                run.state.edit_container,
                *_script(STOP_AGENT_SCRIPT, _PID_FILE),
            ],
            env=self._control_env(),
            timeout=self.config.git_timeout_s,
            max_stdout=65536,
        )
        if result.returncode != 0 or result.timed_out:
            detail = result.error or result.stderr.decode("utf-8", errors="replace")
            detail = _truncate(self.redact(run.request, detail))
            raise RunnerExecutionError(f"the agent could not be stopped: {detail}")

    def _open_output(self, state: _EditState) -> bool:
        """Let the host read and delete what the agent wrote, whoever it ran as."""
        if super()._open_output(state):
            return True
        # The user of the image may not own the files of the task's agent user.
        return self._docker(
            "exec",
            "-u",
            "0",
            "-e",
            f"PATH={SYSTEM_PATH}",
            state.edit_container,
            *_script('chmod -R a+rwX "$1"', OUT_CONTAINER_DIR),
        ).ok

    def _revoke_with_proof(self, state: _EditState, registration: Any) -> Mapping[str, int | None]:
        """Revoke the token and return the final usage; raise when either is not certain."""
        counters = self._revoke_and_finalize(registration)
        with self._proxy_token_lock:
            revoked = state.token_id in self._revoked_generations
        # The proxy writes final counters only after it has dropped the token.
        if not revoked or not counters or counters.get("inference_requests") is None:
            raise RunnerExecutionError(
                "the revocation of the token and its final usage were not confirmed"
            )
        return counters

    @staticmethod
    def _require_started(result: _AgentExecResult) -> None:
        """An agent that never ran is a failure of the attempt, not a wrong answer."""
        if result.timed_out or result.last_error is None:
            return
        # 125 to 127 come from docker exec and the shell; below 0 the client was killed.
        ran = result.last_error == f"agent exited {result.exit_code}"
        if not ran or result.exit_code < 0 or result.exit_code in (125, 126, 127):
            raise RunnerExecutionError(
                f"the agent did not run: {result.last_error}: {_truncate(result.logs)}"
            )

    def run_agent(self, request: ExecutionRequest) -> AgentExecution:
        self._canceller.raise_if_cancelled()
        program = find_harbor()
        job, key = request.job, self._key(request)
        record = self.record(request)
        workspace = Path(request.workspace)
        work_dir = workspace / _WORK_DIR
        info = harbor_job(job)
        images = info.images
        package = None
        if info.package_registries:
            if self._package is None:
                raise RunnerUnavailableError("this drain has no package proxy")
            package = _PackageAccess(self._package)
        task = load_task(work_dir / _TASK_DIR, images)
        image = inspect_and_pin_image(
            task.docker_image,
            platform=self._container_platform(job),
            docker_bin=self.config.docker_bin,
            expected_digest=getattr(job, "image_digest", None),
            extra_secret_envs=self._extra_secret_envs,
        )
        record.facts["image_id"] = image.digest
        for digest in () if images is None else images.others():
            inspect_and_pin_image(
                digest,
                platform=self._container_platform(job),
                docker_bin=self.config.docker_bin,
                expected_digest=digest,
                extra_secret_envs=self._extra_secret_envs,
            )
        assets = resolve_agent_assets(job, request.invocation, image)
        agent_env = self._build_agent_env(request, str(self._proxy.proxy_url))
        if package is not None:
            # Last, over the values of the user; "docker exec -e" puts them over the image's.
            agent_env.update(package.session.environment(str(self._proxy.proxy_url)))
        out_dir, config_dir, _ = self._create_temp_dirs(workspace, assets, *key)

        suffix = secrets.token_hex(8)
        ownership = secrets.token_hex(16)
        trial_name = f"ci-{key[0]}-a{key[1]}-{suffix}"
        # Harbor names the Compose project after the trial.
        project = f"{trial_name}__env"
        state = _EditState(
            key=key,
            image=image,
            assets=assets,
            ownership=ownership,
            network_name=vllm_proxy.build_attempt_network_name(
                f"job-{key[0]}-a{key[1]}", unique_suffix=suffix
            ),
            edit_container=f"{project}-main-1",
            verify_container="",
            workspace=workspace,
            out_dir=out_dir,
            config_dir=config_dir,
            temp_dirs=(),
        )
        record.metadata = {
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "start_time": _process_start_time(os.getpid(), self._extra_secret_envs),
            "ownership": ownership,
            "drain_id": getattr(request.attempt, "drain_id", None),
            "edit_container": state.edit_container,
            "network_name": state.network_name,
            RUNNER_METADATA_COMPOSE_PROJECT: project,
            "workspaces": [str(workspace.resolve())],
        }
        if package is not None:
            record.metadata[RUNNER_METADATA_PACKAGE_PROXY] = package.session.proxy_container_name
        run = _HarborRun(
            state=state,
            request=request,
            task=task,
            project=project,
            trial_name=trial_name,
            metadata=record.metadata,
            work_dir=work_dir,
            images=images,
            package=package,
        )
        with self._lock:
            self._runs[key] = run
        counters: Mapping[str, int | None] | None = None
        try:
            self._emit_runtime(
                request,
                {"runner_metadata_json": dict(run.metadata), "container_owned": True},
            )
            if images is not None:
                self._open_task_network(run, images)
            self._start_harbor(run, program)
            self._wait_until_ready(run)
            if images is None:
                self._adopt_container(run)
                self._isolate(run)
            else:
                self._adopt_services(run, images.by_service())
                record.facts["isolated"] = package is None
                self._connect_proxy(run)
            workdir = str(request.adapter_workdir)
            self._checked(state, ["test", "-d", workdir], "working folder check")
            for relative in assets.config_files:
                self._place_config_file(state, workdir, relative)
            address = _container_ip(
                self.config.docker_bin,
                run.address_container or state.edit_container,
                state.network_name,
                env=self._control_env(),
                timeout=self.config.cleanup_timeout_s,
            )
            if address is None:
                raise RunnerExecutionError("the container did not receive an IP address")
            registration = self._register_attempt_token(state, request, address)
            record.token = str(getattr(registration, "token", ""))
            if package is not None:
                self._open_package(run, address)
                package.agent_may_run = True
            result = self._exec_agent(
                state,
                request,
                agent_env,
                registration,
                user=task.agent_user,
                pid_file=_PID_FILE,
            )
            result = replace(result, logs=self.redact(request, result.logs))
            self._require_started(result)
            self._stop_agent(run)
            if package is not None:
                package.agent_may_run = False
            run.opened = self._open_output(state)
            counters = self._revoke_with_proof(state, registration)
            self._close_package(run)
            for relative in assets.config_files:
                target = f"{workdir.rstrip('/')}/{relative}"
                self._checked(state, ["rm", "-f", target], "config file removal")
            record.facts.update(
                agent_exit_code=result.exit_code,
                agent_timed_out=result.timed_out,
                oom=self._inspect_oom(state.edit_container),
            )
        except BaseException as exc:
            if state.registration is not None:
                # For redact(): the registration itself may be what failed.
                record.token = str(getattr(state.registration, "token", ""))
            self._stop_agent_quietly(run)
            if counters is None:
                self._revoke_after_failure(state)
            confirmed = self._release(run)
            if not confirmed and isinstance(exc, (RunnerExecutionError, RunnerUnavailableError)):
                raise type(exc)(f"{exc}; {self._unconfirmed(run)}") from exc
            raise
        finally:
            self._forget_active_token(state)
        return self._agent_execution(
            state, result, counters, _read_agent_report(out_dir), oom=record.facts["oom"]
        )

    def collect_patch(self, request: ExecutionRequest) -> bytes:
        """The result of a Harbor task is its reward; there is no patch."""
        del request
        return b""

    def run_verify(self, request: ExecutionRequest, patch: bytes) -> VerifyExecution:
        """Give the container its network back, let Harbor grade and read the reward."""
        del patch
        facts = self.record(request).facts
        with self._lock:
            run = self._runs.get(self._key(request))
        if run is None:
            raise RunnerExecutionError("the attempt has no running Harbor trial")
        reward: float | None = None
        error: str | None = None
        try:
            self._canceller.raise_if_cancelled()
            if run.package is not None and run.images is None:
                self._disconnect_proxy(run)
            if run.images is None:
                self._change_networks(
                    run.state.edit_container,
                    join=run.task_networks,
                    leave=(run.state.network_name,),
                )
            else:
                self._disconnect_proxy(run)
            self._grade(run)
            result = self._read_result(run)
            reward, facts["rewards"] = _reward(result)
            exception = result.get("exception_info")
            if isinstance(exception, Mapping):
                facts["harbor_exception"] = str(exception.get("exception_type"))
            if reward is None:
                error = f"Harbor reported no valid reward ({facts.get('harbor_exception')})"
        except RunnerExecutionError as exc:
            error = str(exc)
        finally:
            confirmed = self._release(run)
        if not confirmed:
            facts["cleanup"] = self._unconfirmed(run)
        if reward is None:
            facts.update(outcome=OUTCOME_SCORING_FAILED, error=self.redact(request, error or ""))
        else:
            correct = reward >= 1
            facts.update(outcome=OUTCOME_CORRECT if correct else OUTCOME_INCORRECT, reward=reward)
        logs = self._harbor_logs(run)
        if reward is None:
            return VerifyExecution(
                verify_start_failed=True, logs=self.redact(request, f"{error}\n{logs}")
            )
        return VerifyExecution(
            verify_executed=True,
            verify_passed=correct,
            verify_exit_code=0 if correct else 1,
            logs=logs,
        )

    def _grade(self, run: _HarborRun) -> None:
        if run.connection is None or not self._harbor_running(run):
            raise RunnerExecutionError("Harbor ended before the grading")
        self._canceller.raise_if_cancelled()
        try:
            run.connection.settimeout(self.config.cleanup_timeout_s)
            run.connection.sendall(_GRADE_MESSAGE)
        except OSError as exc:
            raise RunnerExecutionError(f"the Harbor socket failed: {exc}") from None
        assert run.process is not None
        deadline = time.monotonic() + run.task.verifier_timeout + HARBOR_MARGIN_SECONDS
        if run.task.separate is not None:
            # Harbor collects the files and starts another container before it grades.
            deadline += run.task.separate.collect_timeout + run.task.build_timeout
        while True:
            self._canceller.raise_if_cancelled()
            try:
                code = run.process.wait(timeout=POLL_SECONDS)
            except subprocess.TimeoutExpired:
                if time.monotonic() >= deadline:
                    raise RunnerExecutionError("Harbor did not finish the grading in time")
                continue
            # The code is 0 for failed trials too, so it is only noted.
            self.record(run.request).facts["harbor_exit_code"] = code
            return

    @staticmethod
    def _read_result(run: _HarborRun) -> Mapping[str, Any]:
        path = run.work_dir / "trials" / run.trial_name / "result.json"
        read = _read_events(path, MAX_RESULT_BYTES)
        if read is None or read[1]:
            raise RunnerExecutionError("Harbor left no readable result.json")
        try:
            data = json.loads(read[0])
        except (ValueError, RecursionError):
            data = None
        if not isinstance(data, Mapping):
            raise RunnerExecutionError("result.json of Harbor is not a JSON object")
        return data

    def _tail(self, path: Path, *, opener: Any = None) -> str:
        try:
            with open(path, "rb", opener=opener) as handle:
                size = handle.seek(0, os.SEEK_END)
                handle.seek(max(0, size - self.config.max_log_bytes))
                return handle.read().decode("utf-8", errors="replace")
        except OSError:
            return ""

    def _harbor_error(self, run: _HarborRun) -> str:
        lines = [line for line in self._tail(run.work_dir / "harbor.log").splitlines() if line]
        return self.redact(run.request, _truncate(" ".join(lines[-3:])))

    def _harbor_logs(self, run: _HarborRun) -> str:
        trials = run.work_dir / "trials"
        relative = f"{run.trial_name}/verifier/test-stdout.txt"
        parts = [
            ("harbor", self._tail(run.work_dir / "harbor.log")),
            # What is in there comes from the container.
            ("verifier", self._tail(trials / relative, opener=_open_without_links(trials))),
        ]
        text = "\n".join(f"[{title}]\n{log}" for title, log in parts if log)
        return self.redact(run.request, text)

    # Cleanup

    @staticmethod
    def _unconfirmed(run: _HarborRun) -> str:
        return f"Docker cleanup was not confirmed (project {run.project})"

    def _release(self, run: _HarborRun) -> bool:
        """Stop Harbor and remove everything of the trial; return whether that is proven."""
        if run.released is not None:
            return run.released
        confirmed = True
        started = run.process is not None
        killed = self._harbor_running(run)
        if run.adopted and not run.opened:
            run.opened = self._open_output(run.state)
        # Before the containers go: another attempt may get their address.
        confirmed = self._release_proxies(run)
        if run.process is not None:
            stopped = stop_process_group(
                run.process.pid, timeout=self.config.cleanup_timeout_s, leader=run.process
            )
            confirmed = stopped and confirmed
        for connection in (run.connection, run.listener):
            if connection is not None:
                connection.close()
        if started:
            separate = run.images is not None
            projects = harbor_compose_projects(run.project) if separate else (run.project,)
            anonymous_by_project: dict[str, set[str]] = {name: set() for name in projects}
            for final in (False, True):
                results = [
                    remove_owned_compose_project(
                        project,
                        run.state.ownership,
                        docker_bin=self.config.docker_bin,
                        env=self._control_env(),
                        timeout=self.config.cleanup_timeout_s,
                        anonymous_volumes=anonymous_by_project[project],
                    )
                    for project in projects
                ]
                removed = all(results)
                # A separate verifier starts after the container was ready.
                if final or not killed or (run.ready and not separate):
                    break
                time.sleep(KILLED_COMPOSE_WAIT_SECONDS)
            confirmed = removed and confirmed
        if run.package is not None and run.package.session.keeps_network(run.state.network_name):
            # The relay may still know the address: the network goes after the relay.
            run.state.network_created = confirmed = False
        self._cleanup_edit_state(run.state)
        if run.state.network_created:
            # Without the network, the proxy cannot be connected to it any more either.
            left = self._docker("network", "inspect", run.state.network_name)
            confirmed = left.missing("no such network", "not found") and confirmed
        run.released = confirmed
        self.record(run.request).facts["cleanup_confirmed"] = confirmed
        with self._lock:
            self._runs.pop(run.state.key, None)
        return confirmed

    def cleanup_attempt(self, request: Any) -> None:
        with self._lock:
            run = self._runs.get(self._key(request))
        if run is not None:
            self._release(run)


# Empty for a container without them.
_RIGHTS_ON_THE_HOST = (
    "DeviceRequests",
    "Devices",
    "PidMode",
    "PortBindings",
    "Privileged",
    "PublishAllPorts",
    "SecurityOpt",
    "UTSMode",
    "UsernsMode",
)


def _is_harmless(host: Mapping[str, Any]) -> bool:
    """Whether Docker gave a container limits and no rights on the host."""
    added = {str(name).upper().removeprefix("CAP_") for name in host.get("CapAdd") or ()}
    restart = host.get("RestartPolicy") or {}
    # Docker states one of these unless the container shares the memory of another.
    own_ipc = host.get("IpcMode") in (None, "", "none", "private", "shareable")
    limits = [host.get(name) for name in ("Memory", "NanoCpus", "PidsLimit")]
    return (
        not any(host.get(name) for name in _RIGHTS_ON_THE_HOST)
        and not added - {"SYS_PTRACE"}
        and host.get("NetworkMode") != "host"
        and own_ipc
        # A container that starts again would not be the one that was checked.
        and (restart.get("Name") or "no") == "no"
        and all(isinstance(limit, int) and limit > 0 for limit in limits)
    )


class HarborRunner(ImageRunner):
    """Run ``container`` jobs: one trial of one Harbor task per attempt."""

    runner_name = "harbor"
    target_modes = frozenset({"container"})

    def _build_docker_executor(self) -> AttemptExecutor:
        if self._proxy_session is None:
            raise RunnerUnavailableError("HarborRunner requires a proxy session")
        config = self._docker_config if self._docker_config is not None else DockerIsolationConfig()
        if not isinstance(config, DockerIsolationConfig):
            raise TypeError("docker_config must be a DockerIsolationConfig")
        self._docker_config = config
        self._executor = HarborAttemptExecutor(
            self._proxy_session,
            config=config,
            extra_secret_envs=self._extra_secret_envs,
            on_runtime_update=self._on_runtime_update,
            package_session=self._package_session,
        )
        self._pending_docker = False
        return self._executor

    def _harbor_executor(self) -> HarborAttemptExecutor:
        executor = self._require_executor()
        if not isinstance(executor, HarborAttemptExecutor):
            raise RunnerUnavailableError("HarborRunner requires its own executor")
        return executor

    @staticmethod
    def check_job(job: JobRecord | Any) -> None:
        """Raise for a job this runner never executes; needs neither Docker nor a claim."""
        if job.target_mode != "container":
            raise RunnerUnavailableError(
                f"HarborRunner does not support target_mode {job.target_mode!r}"
            )
        if getattr(job, "isolation_policy", None) != "strict":
            raise RunnerUnavailableError("container jobs require isolation_policy 'strict'")
        verify_cmd = getattr(job, "verify_cmd", None)
        if isinstance(verify_cmd, str) and verify_cmd.strip():
            raise RunnerUnavailableError("verify_cmd is not supported for container jobs")
        if not getattr(job, "allow_empty_patch", 0):
            raise RunnerUnavailableError(
                "container jobs require allow_empty_patch: their result is a reward, not a patch"
            )
        info = harbor_job(job)
        folder = HarborRunner._task_folder(job)
        _refuse_excluded(os.path.basename(os.path.realpath(folder)), info.version)
        task = load_task(folder, info.images)
        image = getattr(job, "docker_image", None)
        if isinstance(image, str) and image.strip() and image.strip() != task.docker_image:
            raise RunnerExecutionError("docker_image differs between the job and task.toml")

    @staticmethod
    def _task_folder(job: Any) -> Path:
        raw = getattr(job, "target_container", None)
        folder = Path(raw) if isinstance(raw, str) and raw.strip() else None
        if folder is None or not folder.is_absolute() or not folder.is_dir():
            raise RunnerExecutionError("target_container must be the absolute path of a task")
        return folder

    def prepare(self, request: AttemptRequest) -> PreparedAttempt:
        executor = self._harbor_executor()
        job = request.job
        self.check_job(job)
        info = harbor_job(job)
        folder = self._task_folder(job)
        task = load_task(folder, info.images)
        limit = getattr(job, "timeout_seconds", None)
        if limit is None:
            limits = (task.agent_timeout, DEFAULT_AGENT_TIMEOUT_SECONDS.get(info.version))
            limit = min(
                (value for value in limits if value is not None),
                default=executor.config.edit_timeout_s,
            )
            limit = math.ceil(limit)
        executor.record(request).facts.update(
            benchmark=info.benchmark,
            benchmark_version=info.version,
            task_id=info.task,
            agent_timeout_seconds=limit,
            official_agent_timeout_seconds=task.agent_timeout,
            agent_timeout_shortened=task.agent_timeout is not None and limit < task.agent_timeout,
            verifier_timeout_seconds=task.verifier_timeout,
            harbor_version=HARBOR_VERSION,
        )
        if info.package_registries:
            executor.record(request).facts["agent_network"] = package_registries_setting()
        if info.images is not None and task.separate is not None:
            executor.record(request).facts.update(
                verifier_environment="separate",
                service_image_ids=info.images.by_service(),
                verifier_image_id=info.images.verifier,
                task_tools_not_given={
                    "mcp_servers": list(task.separate.mcp_servers),
                    "skills": task.separate.skills,
                },
            )
        own_workdir = getattr(job, "workdir_in_container", None)
        workdir = _container_workdir(
            SimpleNamespace(
                workdir_in_container=own_workdir
                or task.workdir
                or executor.image_workdir(task.docker_image)
            )
        )
        prepared = super().prepare(
            replace(
                request,
                job=_JobView(
                    job,
                    prompt=task.prompt,
                    retry_meta_prompt=None,
                    workdir_in_container=workdir,
                    timeout_seconds=limit,
                    base_sha=None,
                ),
            )
        )
        try:
            work_dir = prepared.workspace / _WORK_DIR
            work_dir.mkdir(mode=0o700)
            copy_task(folder, work_dir / _TASK_DIR)
            if load_task(work_dir / _TASK_DIR, info.images) != task:
                raise RunnerExecutionError("the task changed while it was copied")
        except BaseException:
            self._remove_workspace(prepared.workspace)
            raise
        return prepared

    def verify(
        self,
        prepared: PreparedAttempt,
        edit: AgentExecution,
        patch: bytes | None = None,
    ) -> VerifyExecution:
        del edit, patch
        return self._harbor_executor().run_verify(prepared.execution_request, b"")

    def _save_events(self, prepared: PreparedAttempt) -> bool:
        request = prepared.request
        target = (
            self._attempt_dir(request.paths, request.job, request.attempt)
            / ARTIFACT_EVENTS_FILENAME
        )
        if os.path.lexists(target):
            return False
        events = _read_events(
            prepared.workspace / "out" / ARTIFACT_EVENTS_FILENAME, MAX_EVENTS_BYTES
        )
        if events is None:
            return False
        text = events[0].decode("utf-8", errors="surrogateescape")
        text = self._harbor_executor().redact(request, text)
        try:
            _write_private_file(target, text.encode("utf-8", errors="surrogateescape"))
        except OSError as exc:
            raise RunnerExecutionError(f"failed to write attempt artifacts: {exc}") from exc
        return events[1]

    def _save_facts(self, request: AttemptRequest) -> None:
        """Write ``harbor_result.json`` and the same facts into the attempt's metadata."""
        executor = self._harbor_executor()
        facts = executor.record(request).facts
        facts.setdefault("isolated", False)
        # The agent had no network, or only the package registries, so the reward says nothing
        # about the public ranking.
        facts["comparable_to_official_leaderboard"] = False
        data = json.dumps({"schema_version": 1, **facts}, sort_keys=True, indent=2) + "\n"
        attempt_dir = self._attempt_dir(request.paths, request.job, request.attempt)
        try:
            _prepare_attempt_dir(attempt_dir)
            log = executor.record(request).package_log
            if log is not None:
                _write_private_file(attempt_dir / ARTIFACT_PACKAGE_LOG_FILENAME, log)
            _write_private_file(attempt_dir / ARTIFACT_HARBOR_RESULT_FILENAME, data.encode("utf-8"))
        except OSError as exc:
            raise RunnerExecutionError(f"failed to write attempt artifacts: {exc}") from exc
        executor.publish(request)

    def _assemble_outcome(
        self,
        prepared: PreparedAttempt,
        edit: AgentExecution,
        quarantine: _QuarantinedPatch,
        verify: VerifyExecution,
    ) -> AttemptOutcome:
        facts = self._harbor_executor().record(prepared.request).facts
        if verify.verify_passed is True:
            # The reward decides.  How the agent ended is in harbor_result.json; here it
            # would turn a solved task into a failed one.
            edit = replace(edit, exit_code=0, deadline_exceeded=False, oom=False, last_error=None)
        outcome = super()._assemble_outcome(prepared, edit, quarantine, verify)
        notes = []
        if verify.verify_start_failed:
            notes.append(f"scoring failed: {facts.get('error')}")
        elif verify.verify_passed is False:
            notes.append(f"incorrect: reward {facts.get('reward')}")
        if notes and facts.get("agent_timed_out"):
            notes.append("agent execution timed out")
        if facts.get("cleanup"):
            notes.append(facts["cleanup"])
        self._save_facts(prepared.request)
        return replace(outcome, last_error="; ".join(notes) or outcome.last_error)

    def run_attempt(self, request: AttemptRequest) -> AttemptOutcome:
        executor = self._harbor_executor()
        try:
            return super().run_attempt(request)
        except BaseException as exc:
            executor.redact_exception(request, exc)
            if isinstance(exc, Exception) and not isinstance(exc, AttemptInterruptedError):
                executor.record(request).facts.update(
                    outcome=OUTCOME_FAILED, error=executor.redact(request, str(exc))
                )
                try:
                    self._save_facts(request)
                except Exception:
                    pass  # the failure itself is what the queue records
            raise
        finally:
            executor.forget(request)


__all__ = [
    "ARTIFACT_HARBOR_RESULT_FILENAME",
    "ARTIFACT_PACKAGE_LOG_FILENAME",
    "DEFAULT_AGENT_TIMEOUT_SECONDS",
    "EXCLUDED_TASKS",
    "HARBOR_BIN_ENV",
    "HARBOR_OPTION",
    "HARBOR_VERSION",
    "HarborAttemptExecutor",
    "HarborRunner",
    "MAIN_SERVICE",
    "PACKAGE_COUNTS",
    "PINNED_IMAGE_VERSIONS",
    "SeparateTask",
    "TaskImages",
    "compose_image_sources",
    "copy_task",
    "find_harbor",
    "load_task",
    "other_task_images",
    "read_compose",
]
