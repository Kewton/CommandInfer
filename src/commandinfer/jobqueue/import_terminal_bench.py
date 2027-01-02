"""Import Terminal-Bench tasks as ``container`` jobs (``queue import-terminal-bench``, Issue #133).

The tasks are the folders of a local, unchanged Git checkout.  Nothing is fetched: a missing
image is reported, never pulled.  Either every chosen task fits and is registered, or none is.

Version 4.1 (Issue #144): the images of a task are those that ``queue prepare-terminal-bench``
made, found by their local names.  The digest of each, the services' and the verifier's
included, goes into the job.  The agent's time limit is the shorter of the task's own and
:data:`~commandinfer.runners.harbor.DEFAULT_AGENT_TIMEOUT_SECONDS`; the task's own is kept in a
tag, so that the export can say which tasks were shortened.

With ``package_registries`` (Issue #147) the agent of every job also reaches Debian, Ubuntu and
PyPI.  The harness option and a tag say so; without it neither exists.

Zero leakage: ``solution/`` and ``tests/`` are never opened here.  Of ``task.toml`` only the
fields that :func:`commandinfer.runners.harbor.load_task` returns and ``[task] name`` are used,
and no message quotes the file, so its grading fields reach neither the database nor the output.
What a task must look like is decided by ``HarborRunner.check_job`` alone.
"""

from __future__ import annotations

import json
import math
import os
import tomllib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from commandinfer.adapters.commandagent import CONFIG_TOML_OPTION
from commandinfer.jobqueue.import_swebench import (
    PRESET,
    REASONING_EFFORT_ENV,
    AgentSettings,
    _repeated,
    build_config_toml,
    register_jobs,
    tag_value,
    valid_name,
)
from commandinfer.jobqueue.policy import (
    AGENT_NETWORK_OPTION,
    AGENT_NETWORK_TAG,
    check_agent_network,
    package_registries_setting,
    package_registries_tag,
)
from commandinfer.jobqueue.store import PolicyViolationError, SqliteQueueStore
from commandinfer.runners.base import RunnerError
from commandinfer.runners.docker_base import (
    _run_docker_text,
    _safe_child_env,
    inspect_and_pin_image,
)
from commandinfer.jobqueue.prepare_terminal_bench import TaskPlan, plan_task
from commandinfer.runners.harbor import (
    DEFAULT_AGENT_TIMEOUT_SECONDS,
    EXCLUDED_TASKS,
    HARBOR_OPTION,
    PINNED_IMAGE_VERSIONS,
    HarborRunner,
    HarborTask,
    TaskImages,
    _read_task_file,
    load_task,
)
from commandinfer.runners.local_repo import FULL_SHA_RE, _run_git

BENCHMARK = "terminal-bench"
DEFAULT_VERSION = "2.1"
# All tasks of a version, the excluded ones included.
TOTAL_TASKS: Mapping[str, int] = {"2.1": 89, "4.1": 66}

TASK_TAG = "terminal-bench:task="
VERSION_TAG = "terminal-bench:version="
COMMIT_TAG = "terminal-bench:commit="
RUN_TAG = "terminal-bench:run="
SCOPE_TAG = "terminal-bench:scope="
# Only for versions whose limit may be shortened: the task's own limit, rounded up.
OFFICIAL_TIMEOUT_TAG = "terminal-bench:official-agent-timeout="
# Also for those versions: the MCP servers and skills of the task that the agent is not given,
# as JSON ``{"mcp_servers": [...], "skills": bool}``.
TOOLS_TAG = "terminal-bench:tools-not-given="
SCOPE_FULL = "full"
SCOPE_PARTIAL = "partial"

_DOCKER_TIMEOUT_SECONDS = 30.0
_MAX_SHOWN_PATHS = 10


class TerminalBenchImportError(ValueError):
    """The import is refused and nothing was registered (exit 2)."""


@dataclass(frozen=True)
class Selection:
    """The chosen tasks of a folder, in the order of their IDs."""

    tasks_dir: Path
    version: str
    task_ids: tuple[str, ...]
    # Tasks of the folder that were left out because the version excludes them.
    excluded: tuple[str, ...]
    scope: str


def check_version(version: str) -> str:
    if version not in TOTAL_TASKS:
        raise TerminalBenchImportError(
            f"version {version!r} is not supported; supported: {', '.join(TOTAL_TASKS)}"
        )
    return version


def _refuse(problems: Sequence[str]) -> None:
    if problems:
        raise TerminalBenchImportError("nothing was imported:\n  " + "\n  ".join(problems))


def select_tasks(
    tasks_dir: Path,
    *,
    version: str,
    task_ids: Sequence[str] | None = None,
    limit: int | None = None,
) -> Selection:
    """Choose the tasks: all or ``task_ids``, without the excluded ones, then the first ``limit``.

    An excluded task is left out of a whole folder, but refused when it is named.
    """
    excluded_names = EXCLUDED_TASKS[check_version(version)]
    try:
        folder = tasks_dir.expanduser().resolve(strict=True)
        with os.scandir(folder) as entries:
            present = sorted(
                item.name for item in entries if item.is_dir() and not item.name.startswith(".")
            )
    except OSError as exc:
        raise TerminalBenchImportError(f"cannot read --tasks-dir: {exc.strerror}") from None

    excluded = [name for name in present if name.casefold() in excluded_names]
    eligible = [name for name in present if name not in excluded]
    problems: list[str] = []
    if task_ids is None:
        wanted = eligible
    else:
        wanted = sorted(dict.fromkeys(task_ids))
        counts = {name: list(task_ids).count(name) for name in wanted}
        for name in wanted:
            if name.casefold() in excluded_names:
                problems.append(f"{name}: excluded from version {version}")
            elif name not in present:
                problems.append(f"{name}: not in --tasks-dir")
            if counts[name] > 1:
                problems.append(f"{name}: given more than once")
    # IDs become file names, which may ignore the case.
    problems += [f"{name}: differs from another ID only in case" for name in _repeated(wanted)]
    _refuse(problems)
    chosen = wanted[:limit]
    if not chosen:
        raise TerminalBenchImportError("no task was selected")
    total = TOTAL_TASKS[version]
    full = len(present) == total and len(chosen) == total - len(excluded_names)
    return Selection(
        tasks_dir=folder,
        version=version,
        task_ids=tuple(chosen),
        excluded=tuple(excluded),
        scope=SCOPE_FULL if full else SCOPE_PARTIAL,
    )


def pinned_images(version: str) -> bool:
    """Whether the tasks of ``version`` run from images that prepare-terminal-bench made."""
    return version in PINNED_IMAGE_VERSIONS


def _load_one(selection: Selection, task_id: str, commit: str | None = None) -> TaskPlan:
    if not valid_name(task_id):
        raise TerminalBenchImportError("the folder name is not a usable ID")
    folder = selection.tasks_dir / task_id
    if folder.is_symlink():
        raise TerminalBenchImportError("the folder is a link")
    if commit is None:
        plan = TaskPlan(task=load_task(folder), specs=(), services=())
    else:
        try:
            plan = plan_task(folder, task_id, commit)
        except ValueError as exc:
            raise TerminalBenchImportError(str(exc)) from None
    task = plan.task
    # load_task() has parsed the same file, so it is valid TOML.
    table = tomllib.loads(_read_task_file(folder, "task.toml")).get("task")
    if not isinstance(table, Mapping) or table.get("name") != f"{BENCHMARK}/{task_id}":
        raise TerminalBenchImportError(f"[task] name is not '{BENCHMARK}/{task_id}'")
    if task.agent_timeout is None:
        raise TerminalBenchImportError("[agent] timeout_sec is missing")
    return plan


def load_tasks(selection: Selection) -> tuple[dict[str, HarborTask], list[str]]:
    """Read the chosen tasks; return those that can be read, and what is wrong with the others."""
    tasks: dict[str, HarborTask] = {}
    problems: list[str] = []
    for task_id in selection.task_ids:
        try:
            tasks[task_id] = _load_one(selection, task_id).task
        except (RunnerError, TerminalBenchImportError) as exc:
            problems.append(f"{task_id}: {exc}")
    return tasks, problems


def load_plans(selection: Selection, commit: str) -> tuple[dict[str, TaskPlan], list[str]]:
    """Read the chosen tasks of a version with made images, and how each image is made."""
    plans: dict[str, TaskPlan] = {}
    problems: list[str] = []
    for task_id in selection.task_ids:
        try:
            plans[task_id] = _load_one(selection, task_id, commit)
        except (RunnerError, TerminalBenchImportError) as exc:
            problems.append(f"{task_id}: {exc}")
    return plans, problems


def read_commit(tasks_dir: Path) -> str:
    """Return the commit of the checkout; refuse a folder that is not exactly that commit."""
    env = _safe_child_env()

    def git(*args: str) -> str:
        options = ["--no-optional-locks", "--no-replace-objects"]
        for setting in ("core.fsmonitor=false", "core.hooksPath=/dev/null", "core.quotePath=true"):
            options += ["-c", setting]
        try:
            result = _run_git([*options, *args], cwd=tasks_dir, env=env)
        except RunnerError as exc:
            raise TerminalBenchImportError(
                f"cannot read the commit of --tasks-dir: {exc}"
            ) from None
        if result.returncode != 0:
            detail = result.stderr.decode("utf-8", errors="replace").strip()
            raise TerminalBenchImportError(
                f"--tasks-dir must be in a Git checkout with a commit: {detail}"
            )
        return result.stdout.decode("utf-8", errors="replace")

    commit = git("rev-parse", "--verify", "HEAD^{commit}").strip()
    if not FULL_SHA_RE.fullmatch(commit):
        raise TerminalBenchImportError("HEAD of --tasks-dir is not a full 40-character commit")
    # Ignored files count too: Harbor would copy them like the others.
    status = git(
        *("status", "--porcelain", "--untracked-files=all", "--ignored=traditional"),
        *("--ignore-submodules=none", "--", "."),
    )
    changed = [line[3:] for line in status.splitlines()]
    # Files that Git was told not to compare, such as those a sparse checkout leaves out.
    changed += [
        line[2:]
        for line in git("ls-files", "-v", "--full-name", "--", ".").splitlines()
        if line[0] != "H"
    ]
    if changed:
        shown = ", ".join(changed[:_MAX_SHOWN_PATHS])
        more = f" and {len(changed) - _MAX_SHOWN_PATHS} more" * (len(changed) > _MAX_SHOWN_PATHS)
        raise TerminalBenchImportError(
            "--tasks-dir must not have changed, untracked, ignored or left-out files: "
            f"{shown}{more}"
        )
    return commit


def pin_images(
    tasks: Mapping[str, HarborTask], *, platform: str, docker_bin: str = "docker"
) -> tuple[dict[str, str], list[str]]:
    """Return the digest of each usable local image, and the tasks whose image does not fit."""
    answers: dict[str, tuple[str | None, str]] = {}
    problems: list[str] = []
    for task_id, task in tasks.items():
        image = task.docker_image
        if image not in answers:
            try:
                pinned = inspect_and_pin_image(image, platform=platform, docker_bin=docker_bin)
                answers[image] = (pinned.digest, "")
            except RunnerError as exc:
                answers[image] = (None, str(exc))
        digest, reason = answers[image]
        if digest is None:
            problems.append(f"{task_id}: {reason}")
    return {image: digest for image, (digest, _) in answers.items() if digest}, problems


def pin_task_images(
    plans: Mapping[str, TaskPlan], *, platform: str, docker_bin: str = "docker"
) -> tuple[dict[str, TaskImages], list[str]]:
    """Return the images of each task whose images are all there, and every one that is not."""
    answers: dict[str, tuple[str | None, str]] = {}
    images: dict[str, TaskImages] = {}
    problems: list[str] = []
    for task_id, plan in plans.items():
        complete = True
        for spec in plan.specs:
            if spec.name not in answers:
                try:
                    pinned = inspect_and_pin_image(
                        spec.name, platform=platform, docker_bin=docker_bin
                    )
                    answers[spec.name] = (pinned.digest, "")
                except RunnerError as exc:
                    answers[spec.name] = (None, str(exc))
            digest, reason = answers[spec.name]
            if digest is None:
                complete = False
                problems.append(f"{task_id}: the image of {spec.role} does not fit: {reason}")
        if complete:
            digests = {name: digest for name, (digest, _) in answers.items() if digest}
            images[task_id] = plan.images(digests)
    return images, problems


def tools_not_given(task: HarborTask) -> str:
    """Return the value of :data:`TOOLS_TAG`, in the form that the runner records."""
    separate = task.separate
    value = {
        "mcp_servers": [] if separate is None else list(separate.mcp_servers),
        "skills": False if separate is None else separate.skills,
    }
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def agent_timeout(task: HarborTask, version: str) -> int:
    """Return the agent's limit of a job: the task's own, at most the version's default."""
    assert task.agent_timeout is not None
    limit = math.ceil(task.agent_timeout)
    cap = DEFAULT_AGENT_TIMEOUT_SECONDS.get(version)
    return limit if cap is None else min(limit, cap)


def missing_images(
    tasks: Iterable[HarborTask], *, platform: str, docker_bin: str = "docker"
) -> dict[str, str]:
    """Return the images to pull for ``platform`` and why; raise when Docker does not answer."""
    missing: dict[str, str] = {}
    for image in sorted({task.docker_image for task in tasks}):
        try:
            inspect_and_pin_image(image, platform=platform, docker_bin=docker_bin)
        except RunnerError as exc:
            # A Docker that is not running must not look like 87 missing images.
            found = _run_docker_text(
                [docker_bin, "image", "inspect", "--format", "{{json .Id}}", "--", image],
                env=_safe_child_env(),
                timeout=_DOCKER_TIMEOUT_SECONDS,
            )
            if not found.ok and not found.missing("no such image"):
                raise TerminalBenchImportError(
                    f"the local images cannot be listed: {found.detail()}"
                ) from None
            missing[image] = str(exc) if found.ok else "not local"
    return missing


def build_job_fields(
    task_id: str,
    task: HarborTask,
    settings: AgentSettings,
    selection: Selection,
    *,
    digest: str,
    commit: str,
    run_name: str,
    agent_bin: Path,
    platform: str,
    images: TaskImages | None = None,
    package_registries: bool = False,
) -> dict[str, Any]:
    """Return the fields of one job; the caller adds policy, priority and attempts."""
    assert task.agent_timeout is not None
    timeout = agent_timeout(task, selection.version)
    env = dict(settings.agent_env)
    harbor: dict[str, Any] = {
        "benchmark": BENCHMARK,
        "version": selection.version,
        "task": task_id,
    }
    tags = [
        TASK_TAG + task_id,
        VERSION_TAG + selection.version,
        COMMIT_TAG + commit,
        RUN_TAG + run_name,
        SCOPE_TAG + selection.scope,
    ]
    if images is not None:
        harbor["images"] = {"services": dict(images.services), "verifier": images.verifier}
        tags.append(OFFICIAL_TIMEOUT_TAG + str(math.ceil(task.agent_timeout)))
        tags.append(TOOLS_TAG + tools_not_given(task))
    if package_registries:
        harbor[AGENT_NETWORK_OPTION] = package_registries_setting()
        tags.append(package_registries_tag())
    if settings.reasoning_effort:
        env[REASONING_EFFORT_ENV] = settings.reasoning_effort
    return {
        "target_mode": "container",
        "target_container": str(selection.tasks_dir / task_id),
        "isolation_policy": "strict",
        "docker_image": task.docker_image,
        "image_digest": digest,
        "docker_platform": platform,
        "prompt": task.prompt,
        # The result is a reward, not a patch.
        "allow_empty_patch": True,
        "agent_harness": "commandagent",
        "agent_bin_mode": "mount",
        "agent_bin_host_path": str(agent_bin),
        "agent_config_mode": "inject",
        "harness_options_json": {
            HARBOR_OPTION: harbor,
            "execution_mode": settings.execution_mode,
            "preset": PRESET,
            "chat_timeout_secs": settings.chat_timeout_secs,
            CONFIG_TOML_OPTION: build_config_toml(settings, step_wall_clock_cap_secs=timeout),
            **({"extra_args": list(settings.extra_args)} if settings.extra_args else {}),
        },
        "extra_env_json": env or None,
        "tags_json": tags,
        "max_iterations": settings.max_iterations,
        "timeout_seconds": timeout,
    }


def prepare_jobs(
    selection: Selection,
    settings: AgentSettings,
    *,
    run_name: str,
    agent_bin: Path,
    platform: str,
    docker_bin: str = "docker",
    package_registries: bool = False,
    data_policy: str = "local_only",
) -> list[dict[str, Any]]:
    """Check every chosen task and its image; name all that do not fit in one error."""
    if package_registries:
        # Once, before any task is read; the check of each job says the same again.
        try:
            check_agent_network(
                target_mode="container",
                data_policy=data_policy,
                harness_options={
                    HARBOR_OPTION: {AGENT_NETWORK_OPTION: package_registries_setting()},
                    "extra_args": list(settings.extra_args),
                },
                tags=[package_registries_tag()],
            )
        except PolicyViolationError as exc:
            raise TerminalBenchImportError(f"nothing was imported: {exc}") from None
    if pinned_images(selection.version):
        return _prepare_pinned_jobs(
            selection,
            settings,
            run_name=run_name,
            agent_bin=agent_bin,
            platform=platform,
            docker_bin=docker_bin,
            package_registries=package_registries,
            data_policy=data_policy,
        )
    tasks, problems = load_tasks(selection)
    # After the tasks were read, so that what was read is what the commit holds.
    commit = read_commit(selection.tasks_dir)
    digests, image_problems = pin_images(tasks, platform=platform, docker_bin=docker_bin)
    problems += image_problems
    jobs: list[dict[str, Any]] = []
    for task_id, task in tasks.items():
        fields = build_job_fields(
            task_id,
            task,
            settings,
            selection,
            digest=digests.get(task.docker_image, ""),
            commit=commit,
            run_name=run_name,
            agent_bin=agent_bin,
            platform=platform,
            package_registries=package_registries,
        )
        _check(task_id, fields, problems, data_policy)
        jobs.append(fields)
    _refuse(sorted(problems))
    return _longest_first(jobs)


def _longest_first(jobs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The order of registration, and so of the start: the longest time limit first, then the ID.

    A long task that starts last would keep the pod up for itself alone.
    """
    return sorted(
        jobs,
        key=lambda job: (
            -job["timeout_seconds"],
            job["harness_options_json"][HARBOR_OPTION]["task"],
        ),
    )


def _check(task_id: str, fields: Mapping[str, Any], problems: list[str], data_policy: str) -> None:
    row = {
        **fields,
        "harness_options_json": json.dumps(fields["harness_options_json"]),
        "data_policy": data_policy,
    }
    try:
        HarborRunner.check_job(SimpleNamespace(**row))
    except RunnerError as exc:
        problems.append(f"{task_id}: {exc}")


def _prepare_pinned_jobs(
    selection: Selection,
    settings: AgentSettings,
    *,
    run_name: str,
    agent_bin: Path,
    platform: str,
    docker_bin: str,
    package_registries: bool,
    data_policy: str,
) -> list[dict[str, Any]]:
    """The jobs of a version whose images prepare-terminal-bench made, named by the commit."""
    commit = read_commit(selection.tasks_dir)
    plans, problems = load_plans(selection, commit)
    # The names hold the commit, and what was read must be what the commit holds.
    if read_commit(selection.tasks_dir) != commit:
        raise TerminalBenchImportError("nothing was imported: --tasks-dir changed its commit")
    images, image_problems = pin_task_images(plans, platform=platform, docker_bin=docker_bin)
    problems += image_problems
    jobs: list[dict[str, Any]] = []
    for task_id, plan in plans.items():
        found = images.get(task_id)
        if found is None:
            continue
        fields = build_job_fields(
            task_id,
            plan.task,
            settings,
            selection,
            digest=found.main,
            commit=commit,
            run_name=run_name,
            agent_bin=agent_bin,
            platform=platform,
            images=found,
            package_registries=package_registries,
        )
        _check(task_id, fields, problems, data_policy)
        jobs.append(fields)
    hint = ["make the missing images with queue prepare-terminal-bench"] * bool(image_problems)
    _refuse([*sorted(problems), *hint])
    return _longest_first(jobs)


def register_run(
    store: SqliteQueueStore, jobs: Sequence[Mapping[str, Any]], *, run_name: str
) -> list[int]:
    """Register every job in one transaction, or none.

    A run holds one commit of one version with one network of the agent, and each task once;
    else it could not be exported.
    """
    with store.write_transaction():
        known = [job for job in store.list_jobs() if tag_value(job, RUN_TAG) == run_name]
        for prefix, what in ((VERSION_TAG, "version"), (COMMIT_TAG, "commit")):
            new = {tag for job in jobs for tag in job["tags_json"] if tag.startswith(prefix)}
            old = {f"{prefix}{tag_value(job, prefix)}" for job in known}
            if old and old != new:
                raise TerminalBenchImportError(
                    f"nothing was imported; run {run_name!r} has tasks of another {what}"
                )
        networks = {
            next((tag for tag in job["tags_json"] if tag.startswith(AGENT_NETWORK_TAG)), None)
            for job in jobs
        }
        old_networks = {tag_value(job, AGENT_NETWORK_TAG) for job in known}
        if old_networks and networks != {
            None if value is None else AGENT_NETWORK_TAG + value for value in old_networks
        }:
            raise TerminalBenchImportError(
                f"nothing was imported; run {run_name!r} has tasks with another --agent-network"
            )
        return register_jobs(store, jobs, run_name=run_name, run_tag=RUN_TAG, task_tag=TASK_TAG)


__all__ = [
    "BENCHMARK",
    "COMMIT_TAG",
    "DEFAULT_VERSION",
    "OFFICIAL_TIMEOUT_TAG",
    "RUN_TAG",
    "SCOPE_FULL",
    "SCOPE_PARTIAL",
    "SCOPE_TAG",
    "TASK_TAG",
    "TOOLS_TAG",
    "TOTAL_TASKS",
    "VERSION_TAG",
    "Selection",
    "TerminalBenchImportError",
    "agent_timeout",
    "build_job_fields",
    "check_version",
    "load_plans",
    "load_tasks",
    "missing_images",
    "pin_images",
    "pin_task_images",
    "pinned_images",
    "prepare_jobs",
    "read_commit",
    "register_run",
    "select_tasks",
    "tools_not_given",
]
