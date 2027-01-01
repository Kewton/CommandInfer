"""Import SWE-bench tasks as ``image`` jobs (``queue import-swebench``, Issue #55).

Zero leakage: of a dataset record only :data:`DATASET_FIELDS` exist after it is parsed.
Everything else (gold patch, gold tests, scoring lists, hints, unknown columns) is dropped
by the JSON parser hook, so it cannot reach the database, a mount, a prompt or an error
message.

The prompt, ``config.toml`` and the defaults equal those of ``scripts/swebench_eval.py``
(Docker mode), which is not part of the package and is not imported;
``tests/test_queue_swebench.py`` compares them byte by byte.
"""

from __future__ import annotations

import json
import re
import secrets
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from commandinfer.adapters.commandagent import CONFIG_TOML_OPTION, DEFAULT_EXECUTION_MODE
from commandinfer.jobqueue.provider_session import SignalGuard, WakeSignal
from commandinfer.jobqueue.store import JobRecord, SqliteQueueStore
from commandinfer.runners.base import RunnerError, RunnerExecutionError
from commandinfer.runners.docker_base import (
    DockerIsolationConfig,
    _container_create_command,
    _normalize_platform,
    _run_docker_text,
    _run_streaming,
    _safe_child_env,
    _truncate,
    inspect_and_pin_image,
    validate_elf_binary,
)
from commandinfer.runners.image import INCLUDE_UNTRACKED_OPTION, ImageAttemptExecutor
from commandinfer.runners.local_repo import FULL_SHA_RE

DATASET_FIELDS = ("instance_id", "repo", "base_commit", "problem_statement", "image")
WORKDIR = "/testbed"
DEFAULT_PLATFORM = "linux/amd64"
PRESET = "commandinfer-swebench"
PROMPT_STYLES = ("minimal", "thorough")
REASONING_EFFORT_ENV = "COMMANDAGENT_COMPATIBLE_REASONING_EFFORT"
RETRY_REASONING_EFFORT_ENV = "COMMANDAGENT_COMPATIBLE_RETRY_REASONING_EFFORT"
RETRY_REASONING_EFFORT_VALUES = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
# The CommandAgent settings that ``--agent-env`` may pass.  None of them holds a key, chooses a
# destination or changes the isolation; a new name must meet the same condition.
AGENT_ENV_NAMES = (
    "COMMANDAGENT_EARLY_LOW_BUDGET_NOTICE",
    "COMMANDAGENT_BUDGET_CLOSING",
    "COMMANDAGENT_COMPLETION_OBLIGATION_REVIEW",
    "COMMANDAGENT_REQUIREMENT_PLAN",
    "COMMANDAGENT_STEP_WALL_CLOCK_CAP_MS",
    RETRY_REASONING_EFFORT_ENV,
)
# What scripts/swebench_task_runner.py sets in every task container.
CONTAINER_ENV: Mapping[str, str] = {
    "CONDA_DEFAULT_ENV": "testbed",
    "CONDA_PREFIX": "/opt/miniconda3/envs/testbed",
    "PATH": (
        "/opt/miniconda3/envs/testbed/bin:/opt/miniconda3/bin:"
        "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
    ),
    "PYTHONUNBUFFERED": "1",
}
# ``batch`` stops the agent this long before the task timeout, to save the patch.
TASK_TIMEOUT_RESERVE_SECONDS = 15
MIN_AGENT_TIMEOUT_SECONDS = 30

INSTANCE_TAG = "swebench:instance="
DATASET_TAG = "swebench:dataset="
RUN_TAG = "swebench:run="

# Both become file names.
_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,199}")
# The container that reads HEAD ends by itself, even if this process is killed.
_HEAD_TIMEOUT_SECONDS = 120.0
_MAX_OUTPUT_BYTES = 1024 * 1024

_ENVIRONMENT_HINT = (
    "- You are running inside the repository's preconfigured test environment "
    "(`conda testbed` on PATH). Run targeted tests to verify your diagnosis and fix.\n"
)
_NETWORK_NOTICE = (
    "- This environment has no network access. Do not try `curl`, `wget`, `pip download`, "
    "`git fetch` or `git clone`; work only with the files in this repository.\n"
)
_THOROUGH_INSTRUCTIONS = (
    "- Before finalizing, search the repository for sibling implementations, parallel code "
    "paths, or other files handling the same construct so you do not fix only one of multiple "
    "affected locations.\n"
    "- Verify your fix end-to-end through the public API or CLI entry point described in the "
    "issue (including exact return values, stdout/stderr output, and exceptions), not only "
    "internal helper functions.\n"
)


class SwebenchImportError(ValueError):
    """The import is refused and nothing was registered (exit 2)."""


@dataclass(frozen=True)
class SwebenchTask:
    """The part of a dataset record that may be used."""

    instance_id: str
    repo: str
    base_commit: str
    problem_statement: str
    image: str


@dataclass(frozen=True)
class AgentSettings:
    """How CommandAgent runs; the defaults are those of ``swebench_eval.py prepare``."""

    context_budget: int = 65536
    num_predict: int = 16384
    max_iterations: int = 40
    chat_timeout_secs: int = 600
    task_timeout: int = 1800
    execution_mode: str = DEFAULT_EXECUTION_MODE
    prompt_style: str = PROMPT_STYLES[0]
    network_notice: bool = False
    reasoning_effort: str | None = None
    extra_args: tuple[str, ...] = ()
    # Name and value, as check_agent_env() returns them.
    agent_env: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class ImageHead:
    """The commit that a pinned local image has checked out."""

    digest: str
    commit: str


def valid_name(value: str) -> bool:
    return _NAME_RE.fullmatch(value) is not None


def tag_value(job: JobRecord, prefix: str) -> str | None:
    """Return the value of the job's only tag with ``prefix``; raise if there are more."""
    tags = json.loads(job.tags_json) if job.tags_json else []
    values = [tag[len(prefix) :] for tag in tags if isinstance(tag, str) and tag.startswith(prefix)]
    if len(values) > 1:
        raise ValueError(f"job {job.id} has more than one {prefix!r} tag")
    return values[0] if values else None


def derive_image(instance_id: str) -> str:
    """Return the name of the official image, as ``scripts/swebench_task_runner.py`` does."""
    slug = instance_id.lower().replace("__", "_1776_")
    return f"swebench/sweb.eval.x86_64.{slug}:latest"


def read_instance_ids(path: Path) -> list[str]:
    """Read one id per line; blank lines and ``#`` comments are ignored."""
    try:
        lines = path.expanduser().read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise SwebenchImportError(f"cannot read the instance id file: {exc}") from None
    return [item for line in lines if (item := line.split("#", 1)[0].strip())]


def _repeated(names: Iterable[str]) -> list[str]:
    """Return the names that stand for one task; ids become file names, which may ignore case."""
    spellings: dict[str, list[str]] = {}
    for name in names:
        spellings.setdefault(name.casefold(), []).append(name)
    return [name for same in spellings.values() if len(same) > 1 for name in dict.fromkeys(same)]


def _allowed_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    return {key: value for key, value in pairs if key in DATASET_FIELDS}


def _read_records(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    names: list[str] = []
    try:
        with path.expanduser().open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line, object_pairs_hook=_allowed_fields)
                except json.JSONDecodeError as exc:
                    raise SwebenchImportError(f"dataset line {line_no}: {exc.msg}") from None
                instance_id = record.get("instance_id") if isinstance(record, dict) else None
                if not isinstance(instance_id, str) or not valid_name(instance_id):
                    raise SwebenchImportError(f"dataset line {line_no}: no usable instance_id")
                names.append(instance_id)
                records[instance_id] = record
    except UnicodeDecodeError:
        raise SwebenchImportError("the dataset is not UTF-8 text") from None
    except OSError as exc:
        raise SwebenchImportError(f"cannot read the dataset: {exc.strerror}") from None
    if duplicates := _repeated(names):
        raise SwebenchImportError(f"the dataset repeats: {', '.join(duplicates)}")
    return records


def _task(record: Mapping[str, Any]) -> SwebenchTask:
    instance_id = record["instance_id"]
    for name in ("repo", "base_commit", "problem_statement"):
        value = record.get(name)
        if not isinstance(value, str) or not value.strip():
            raise SwebenchImportError(f"{instance_id}: {name} must be a non-blank string")
    if not FULL_SHA_RE.fullmatch(record["base_commit"]):
        raise SwebenchImportError(f"{instance_id}: base_commit must be a full 40-character SHA")
    image = record.get("image")
    return SwebenchTask(
        instance_id=instance_id,
        repo=record["repo"],
        base_commit=record["base_commit"],
        problem_statement=record["problem_statement"],
        image=image.strip()
        if isinstance(image, str) and image.strip()
        else derive_image(instance_id),
    )


def load_tasks(
    path: Path, *, instance_ids: Sequence[str] | None = None, limit: int | None = None
) -> list[SwebenchTask]:
    """Choose the tasks: ``instance_ids`` in the order given, then the first ``limit``."""
    records = _read_records(path)
    wanted = list(records) if instance_ids is None else list(instance_ids)
    if repeated := sorted(_repeated(wanted)):
        raise SwebenchImportError(f"instance ids given more than once: {', '.join(repeated)}")
    missing = [item for item in wanted if item not in records]
    if missing:
        raise SwebenchImportError(f"instance ids not in the dataset: {', '.join(missing)}")
    chosen = wanted[:limit]
    if not chosen:
        raise SwebenchImportError("no task was selected")
    return [_task(records[item]) for item in chosen]


def build_prompt(task: SwebenchTask, settings: AgentSettings) -> str:
    """``build_issue_prompt(mode="docker")`` of ``scripts/swebench_eval.py``."""
    return (
        "You are fixing a real bug/issue in this repository.\n"
        "Instructions:\n"
        "- Explore the repository to locate the root cause and all affected files.\n"
        f"{_ENVIRONMENT_HINT}"
        f"{_NETWORK_NOTICE if settings.network_notice else ''}"
        f"{_THOROUGH_INSTRUCTIONS if settings.prompt_style == 'thorough' else ''}"
        "- Apply minimal, accurate edits directly to the working tree to resolve the issue.\n"
        "- Do NOT run `git commit` or `git reset`; leave your final changes as unstaged "
        "modifications in the working tree.\n"
        "- Do NOT edit files outside this repository.\n\n"
        f"Repository: {task.repo}\n"
        f"Base commit: {task.base_commit}\n\n"
        "Issue description:\n"
        f"{task.problem_statement}\n"
    )


def build_config_toml(
    settings: AgentSettings, *, step_wall_clock_cap_secs: int | None = None
) -> str:
    """``render_config_toml`` of ``scripts/swebench_eval.py`` as ``prepare`` calls it."""
    planner = (
        []
        if settings.execution_mode == DEFAULT_EXECUTION_MODE
        else ['planner_provider = "openai-compatible"', 'planner_model = "${COMMANDINFER_MODEL}"']
    )
    lines = [
        f"[preset.{PRESET}]",
        'provider = "openai-compatible"',
        'base_url = "${COMMANDINFER_BASE_URL}"',
        'api_key_env = "COMMANDINFER_API_KEY"',
        'model = "${COMMANDINFER_MODEL}"',
        *planner,
        f"context_budget = {settings.context_budget}",
        'api = "chat_completions"',
        'tool_protocol = "native"',
        'stream = "on"',
        "classifier_disable_thinking = true",
        "compatible_reasoning_replay = true",
        f"num_predict = {settings.num_predict}",
        f"chat_timeout_secs = {settings.chat_timeout_secs}",
    ]
    if step_wall_clock_cap_secs is not None:
        lines.append(f"step_wall_clock_cap_secs = {int(step_wall_clock_cap_secs)}")
    return "\n".join(lines) + "\n"


def check_agent_binary(path: Path, *, platform: str) -> Path:
    """Return the real path of an ELF binary for ``platform``."""
    resolved = path.expanduser().resolve()
    if ":" in str(resolved):
        raise SwebenchImportError("the path of --commandagent-bin must not contain ':'")
    validate_elf_binary(resolved, expected_arch=_normalize_platform(platform)[1])
    return resolved


def check_extra_args(values: Sequence[str]) -> tuple[str, ...]:
    """Return the extra CommandAgent arguments in the order given, or refuse them all."""
    for number, value in enumerate(values, start=1):
        if not value.strip():
            raise SwebenchImportError(f"--extra-arg number {number} is blank")
        if any(char in value for char in "\n\r\0"):
            raise SwebenchImportError(
                f"--extra-arg number {number} must not contain a line break or NUL"
            )
    return tuple(values)


def check_agent_env(items: Sequence[str]) -> tuple[tuple[str, str], ...]:
    """Return the ``NAME=VALUE`` settings, or refuse them all; no message shows a value."""
    settings: dict[str, str] = {}
    for number, item in enumerate(items, start=1):
        name, separator, value = item.partition("=")
        if not separator:
            raise SwebenchImportError(f"--agent-env number {number} is not NAME=VALUE")
        if name == REASONING_EFFORT_ENV:
            raise SwebenchImportError(f"--agent-env: use --reasoning-effort instead of {name}")
        if name not in AGENT_ENV_NAMES:
            raise SwebenchImportError(
                f"--agent-env does not accept {name!r}; accepted: {', '.join(AGENT_ENV_NAMES)}"
            )
        if name in settings:
            raise SwebenchImportError(f"--agent-env gives {name} more than once")
        if name == RETRY_REASONING_EFFORT_ENV and value not in RETRY_REASONING_EFFORT_VALUES:
            raise SwebenchImportError(
                f"--agent-env: {name} must be one of: {', '.join(RETRY_REASONING_EFFORT_VALUES)}"
            )
        if not value.strip():
            raise SwebenchImportError(f"--agent-env: the value of {name} is blank")
        # Refuses line breaks and other control characters, and bytes that are not UTF-8.
        if not value.isprintable():
            raise SwebenchImportError(
                f"--agent-env: the value of {name} has a character that is not printable"
            )
        settings[name] = value
    return tuple(settings.items())


def _parents(commit: bytes) -> list[str]:
    """Return the parents in a raw commit object.

    ``git log`` would apply grafts and the boundary of a shallow clone.
    """
    header = commit.partition(b"\n\n")[0]
    return [
        line.removeprefix(b"parent ").decode("ascii", errors="replace")
        for line in header.split(b"\n")
        if line.startswith(b"parent ")
    ]


def read_image_head(
    task: SwebenchTask, *, platform: str, config: DockerIsolationConfig, guard: SignalGuard
) -> ImageHead:
    """Read ``HEAD`` in a container of the pinned local image and check it against the task.

    The runner's own check of the repositories in the working folder is made as well, so that
    a job whose agent would never start is refused here.
    The container has the limits of an attempt, no network and no mount, and it is removed on
    every way out.
    """
    pinned = inspect_and_pin_image(task.image, platform=platform, docker_bin=config.docker_bin)
    env = _safe_child_env()
    name = f"ci-swebench-head-{secrets.token_hex(8)}"
    create = _container_create_command(
        config,
        role="swebench-head",
        name=name,
        image_id=pinned.digest,
        network="none",
        mounts=(),
        ownership=secrets.token_hex(16),
        shell_command=f"exec sleep {int(3 * _HEAD_TIMEOUT_SECONDS)}",
        platform=platform,
    )

    def run(argv: Sequence[str], label: str) -> bytes:
        result = _run_streaming(
            [config.docker_bin, "exec", name, *argv],
            env=env,
            timeout=_HEAD_TIMEOUT_SECONDS,
            max_stdout=_MAX_OUTPUT_BYTES,
        )
        if result.returncode != 0 or result.timed_out or result.error:
            detail = result.error or result.stderr.decode("utf-8", errors="replace").strip()
            raise RunnerExecutionError(f"{label} failed: {_truncate(detail or 'no answer', 300)}")
        if len(result.stdout) >= _MAX_OUTPUT_BYTES:
            raise RunnerExecutionError(f"{label} exceeded the size limit")
        return result.stdout

    def git(*args: str) -> bytes:
        return run([*ImageAttemptExecutor._git(WORKDIR), *args], "reading HEAD of the image")

    try:
        # An interrupt waits until Docker has answered: before that the container may
        # appear after its removal was tried.
        with guard.shield():
            created = _run_docker_text(create, env=env, timeout=_HEAD_TIMEOUT_SECONDS)
        if not created.ok:
            raise RunnerExecutionError(f"cannot create a container: {created.detail()}")
        started = _run_docker_text(
            [config.docker_bin, "start", name], env=env, timeout=_HEAD_TIMEOUT_SECONDS
        )
        if not started.ok:
            raise RunnerExecutionError(f"cannot start a container: {started.detail()}")
        head = git("rev-parse", "--verify", "HEAD^{commit}").decode("ascii", "replace").strip()
        if not FULL_SHA_RE.fullmatch(head):
            raise RunnerExecutionError("HEAD of the image is not a commit")
        parents = [] if head == task.base_commit else _parents(git("cat-file", "commit", head))
        fits = head == task.base_commit or parents == [task.base_commit]
        if fits:
            ImageAttemptExecutor.inspect_repositories(run, WORKDIR, head)
    finally:
        with guard.shield():
            removed = _run_docker_text(
                [config.docker_bin, "rm", "-f", name], env=env, timeout=_HEAD_TIMEOUT_SECONDS
            )
            # Inside the shield, so that an interrupt cannot take the place of the name.
            if not removed.ok and not removed.missing("no such container"):
                raise SwebenchImportError(f"container {name} was not removed: {removed.detail()}")
    if not fits:
        raise RunnerExecutionError(
            f"HEAD of the image ({head}) is neither base_commit nor a commit whose only parent "
            "is base_commit"
        )
    return ImageHead(digest=pinned.digest, commit=head)


def inspect_images(
    tasks: Sequence[SwebenchTask],
    *,
    platform: str,
    config: DockerIsolationConfig | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> list[ImageHead]:
    """Check the image of every task; name all that do not fit in one error."""
    effective = DockerIsolationConfig() if config is None else config
    heads: list[ImageHead] = []
    problems: list[str] = []
    guard = SignalGuard(WakeSignal())
    guard.install()
    try:
        for number, task in enumerate(tasks, start=1):
            try:
                heads.append(
                    read_image_head(task, platform=platform, config=effective, guard=guard)
                )
            except RunnerError as exc:
                problems.append(f"{task.instance_id}: {exc}")
            if guard.sigterm:
                raise SystemExit(143)
            if on_progress is not None:
                on_progress(number, len(tasks))
    finally:
        guard.restore()
    if problems:
        raise SwebenchImportError(
            f"nothing was imported; {len(problems)} of {len(tasks)} images do not fit:\n  "
            + "\n  ".join(problems)
        )
    return heads


def build_job_fields(
    task: SwebenchTask,
    head: ImageHead,
    settings: AgentSettings,
    *,
    run_name: str,
    dataset_name: str,
    agent_bin: Path,
    platform: str,
) -> dict[str, Any]:
    """Return the fields of one job; the caller adds policy, priority and attempts."""
    env = dict(CONTAINER_ENV)
    if settings.reasoning_effort:
        env[REASONING_EFFORT_ENV] = settings.reasoning_effort
    env.update(settings.agent_env)
    return {
        "target_mode": "image",
        "isolation_policy": "strict",
        "docker_image": task.image,
        "image_digest": head.digest,
        "docker_platform": platform,
        "workdir_in_container": WORKDIR,
        "base_sha": head.commit,
        "prompt": build_prompt(task, settings),
        "agent_harness": "commandagent",
        "agent_bin_mode": "mount",
        "agent_bin_host_path": str(agent_bin),
        "agent_config_mode": "inject",
        "harness_options_json": {
            "execution_mode": settings.execution_mode,
            "preset": PRESET,
            "chat_timeout_secs": settings.chat_timeout_secs,
            CONFIG_TOML_OPTION: build_config_toml(settings),
            INCLUDE_UNTRACKED_OPTION: False,
            **({"extra_args": list(settings.extra_args)} if settings.extra_args else {}),
        },
        "extra_env_json": env,
        "tags_json": [
            INSTANCE_TAG + task.instance_id,
            DATASET_TAG + dataset_name,
            RUN_TAG + run_name,
        ],
        "max_iterations": settings.max_iterations,
        "timeout_seconds": max(
            MIN_AGENT_TIMEOUT_SECONDS, settings.task_timeout - TASK_TIMEOUT_RESERVE_SECONDS
        ),
    }


def register_jobs(
    store: SqliteQueueStore,
    jobs: Sequence[Mapping[str, Any]],
    *,
    run_name: str,
    run_tag: str = RUN_TAG,
    task_tag: str = INSTANCE_TAG,
) -> list[int]:
    """Register every job in one transaction, or none.

    A task that the run already has is refused: the run could not be exported any more.
    """
    with store.write_transaction():
        # Compared without case, as the export does.
        known = {
            (tag_value(job, task_tag) or "").casefold()
            for job in store.list_jobs()
            if tag_value(job, run_tag) == run_name
        }
        names = [
            tag.removeprefix(task_tag)
            for job in jobs
            for tag in job["tags_json"]
            if tag.startswith(task_tag)
        ]
        if repeated := _repeated(names):
            raise SwebenchImportError(
                f"nothing was imported; given more than once: {', '.join(repeated)}"
            )
        repeated = [name for name in names if name.casefold() in known]
        if repeated:
            raise SwebenchImportError(
                f"nothing was imported; run {run_name!r} already has: {', '.join(repeated)}"
            )
        return [store.create_job(**job) for job in jobs]


__all__ = [
    "AGENT_ENV_NAMES",
    "DATASET_TAG",
    "DEFAULT_PLATFORM",
    "INSTANCE_TAG",
    "PROMPT_STYLES",
    "RUN_TAG",
    "AgentSettings",
    "ImageHead",
    "SwebenchImportError",
    "SwebenchTask",
    "build_config_toml",
    "build_job_fields",
    "build_prompt",
    "check_agent_binary",
    "check_agent_env",
    "check_extra_args",
    "inspect_images",
    "load_tasks",
    "read_image_head",
    "read_instance_ids",
    "register_jobs",
    "tag_value",
    "valid_name",
]
