"""Self-contained local repository runner for the zero-trust job queue (Phase 1b)."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import secrets
import shutil
import stat
import subprocess
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from commandinfer.adapters import get_adapter
from commandinfer.adapters.base import AgentAdapter, Invocation, InvocationRequest
from commandinfer.contracts.agent_result import (
    RESULT_SCHEMA_VERSION,
    AgentReport,
    AgentResult,
    MeasuredOutcome,
)
from commandinfer.jobqueue.apply import PatchInspectionError, inspect_patch_bytes
from commandinfer.jobqueue.lock import QueuePaths, sanitized_child_environment
from commandinfer.jobqueue.policy import check_job_agent_network, kev_enabled_from_env
from commandinfer.jobqueue.store import AttemptRecord, JobRecord, PolicyViolationError
from commandinfer.providers.registry import child_secret_env_names
from commandinfer.runners.base import (
    AUDIT_COUNTER_FIELDS,
    OPTIONAL_ATTEMPT_FIELDS,
    CONTAINER_EVENTS_PATH,
    CONTAINER_WORKDIR,
    AgentExecution,
    AttemptExecutor,
    AttemptOutcome,
    AttemptRequest,
    ExecutionRequest,
    PatchExtractionError,
    PreparedAttempt,
    RunnerExecutionError,
    RunnerUnavailableError,
    VerifyExecution,
)

FULL_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
GIT_TIMEOUT_SECONDS = 120.0
ARTIFACT_RESULT_FILENAME = "result.json"
ARTIFACT_PATCH_FILENAME = "patch.diff"
ARTIFACT_AGENT_LOG_FILENAME = "agent.log"
ARTIFACT_VERIFY_LOG_FILENAME = "verify.log"
ARTIFACT_EVENTS_FILENAME = "events.jsonl"
_FORBIDDEN_ENV_PREFIXES = ("COMMANDINFER_", "GIT_", "KEV_")
MODEL_ENV_NAME = "COMMANDINFER_MODEL"
CONTEXT_BUDGET_ENV_NAME = "COMMANDINFER_CONTEXT_BUDGET"
# The only reserved names a job's extra_env may set itself.
JOB_OVERRIDABLE_ENV_NAMES = frozenset({MODEL_ENV_NAME, CONTEXT_BUDGET_ENV_NAME})


def _safe_env(
    extra_secret_envs: Iterable[str] = (),
    *,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return a child environment without provider secrets, GIT_* or inactive KEV_*."""
    env = sanitized_child_environment(base_env)
    for name in child_secret_env_names(tuple(extra_secret_envs)):
        env.pop(name, None)
    if not kev_enabled_from_env(env):
        for key in list(env):
            if key.startswith("KEV_"):
                env.pop(key, None)
    return env


def _run_git(
    args: list[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    input_bytes: bytes | None = None,
) -> subprocess.CompletedProcess[bytes]:
    try:
        return subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            input=input_bytes,
            capture_output=True,
            env=dict(env),
            shell=False,
            check=False,
            timeout=GIT_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RunnerExecutionError(f"failed to run git {args[0]}: {exc}") from exc


def _stderr_text(result: subprocess.CompletedProcess[bytes]) -> str:
    return result.stderr.decode("utf-8", errors="replace").strip()


def _stdout_text(result: subprocess.CompletedProcess[bytes]) -> str:
    return result.stdout.decode("utf-8", errors="replace").strip()


def resolve_base_sha(
    repo_path: str | os.PathLike[str],
    ref: str = "HEAD",
    *,
    extra_secret_envs: Iterable[str] = (),
) -> str:
    """Resolve ``ref`` in ``repo_path`` to a fixed full 40-character commit SHA."""
    if not isinstance(repo_path, (str, os.PathLike)):
        raise ValueError("repository path must be a path")
    raw_path = os.fspath(repo_path)
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError("repository path must be non-empty")
    if not isinstance(ref, str) or not ref.strip():
        raise ValueError("base ref must be a non-empty string")
    ref_value = ref.strip()
    if ref_value.startswith("-"):
        raise ValueError(f"base ref {ref!r} must not start with '-'")
    repo = Path(raw_path).expanduser()
    if not repo.is_dir():
        raise ValueError(f"repository path {raw_path!r} is not a directory")
    env = _safe_env(extra_secret_envs)
    try:
        inside = _run_git(["rev-parse", "--is-inside-work-tree"], cwd=repo, env=env)
    except RunnerExecutionError as exc:
        raise ValueError(str(exc)) from exc
    if inside.returncode != 0 or _stdout_text(inside) != "true":
        raise ValueError(f"path {raw_path!r} is not a git working tree")
    try:
        resolved = _run_git(["rev-parse", "--verify", f"{ref_value}^{{commit}}"], cwd=repo, env=env)
    except RunnerExecutionError as exc:
        raise ValueError(str(exc)) from exc
    if resolved.returncode != 0:
        detail = _stderr_text(resolved)
        suffix = f": {detail}" if detail else ""
        raise ValueError(f"base ref {ref!r} could not be resolved to a commit{suffix}")
    sha = _stdout_text(resolved)
    if not FULL_SHA_RE.fullmatch(sha):
        raise ValueError(f"base ref {ref!r} did not resolve to a full commit SHA")
    return sha


def _remove_path(path: Path) -> None:
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return
    if not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode):
        os.unlink(path)
        return
    root = path
    mode = stat.S_IMODE(info.st_mode)
    if mode & 0o700 != 0o700:
        os.chmod(root, mode | 0o700)

    def _chmod_real_dir(candidate: Path) -> bool:
        try:
            relative = candidate.relative_to(root)
        except ValueError:
            return False
        current = root
        try:
            current_info = os.lstat(current)
        except OSError:
            return False
        if not stat.S_ISDIR(current_info.st_mode):
            return False
        for part in relative.parts:
            current = current / part
            try:
                current_info = os.lstat(current)
            except OSError:
                return False
            if not stat.S_ISDIR(current_info.st_mode):
                return False
        current_mode = stat.S_IMODE(current_info.st_mode)
        if current_mode & 0o700 != 0o700:
            os.chmod(current, current_mode | 0o700)
        return True

    def _on_remove_error(func: Any, failed_path: Any, exc: BaseException) -> None:
        if isinstance(exc, FileNotFoundError):
            if func in (os.rmdir, os.lstat):
                return
            raise exc
        if not isinstance(exc, PermissionError):
            raise exc
        failed = Path(failed_path)
        _chmod_real_dir(failed.parent)
        if func is os.lstat:
            try:
                info = os.lstat(failed)
            except FileNotFoundError:
                return
            if stat.S_ISDIR(info.st_mode):
                _chmod_real_dir(failed)
                try:
                    shutil.rmtree(failed, onexc=_on_remove_error)
                except FileNotFoundError:
                    pass
            else:
                try:
                    os.unlink(failed)
                except FileNotFoundError:
                    pass
            return
        target_is_dir = _chmod_real_dir(failed)
        if func in (os.unlink, os.remove, os.rmdir):
            try:
                func(failed_path)
            except FileNotFoundError:
                if func is not os.rmdir:
                    raise
            return
        if func in (os.open, os.scandir, os.listdir) and target_is_dir:
            try:
                shutil.rmtree(failed, onexc=_on_remove_error)
            except FileNotFoundError:
                pass
            return
        raise exc

    shutil.rmtree(root, onexc=_on_remove_error)


def _load_json_object(raw: Any, label: str) -> dict[str, Any]:
    if raw is None:
        return {}
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError) as exc:
            raise RunnerExecutionError(f"{label} is not valid JSON: {exc}") from exc
    elif isinstance(raw, Mapping):
        parsed = dict(raw)
    else:
        raise RunnerExecutionError(f"{label} must be a JSON object")
    if not isinstance(parsed, dict):
        raise RunnerExecutionError(f"{label} must be a JSON object")
    return parsed


def _validate_env_mapping(
    env: Mapping[str, Any] | None,
    *,
    forbidden_secrets: frozenset[str],
    label: str,
    allowed: frozenset[str] = frozenset(),
) -> dict[str, str]:
    if env is None:
        return {}
    if not isinstance(env, Mapping):
        raise RunnerExecutionError(f"{label} must map names to strings")
    result: dict[str, str] = {}
    for key, value in env.items():
        if not isinstance(key, str) or not _ENV_NAME_RE.fullmatch(key):
            raise RunnerExecutionError(f"{label} contains invalid variable name {key!r}")
        if not isinstance(value, str):
            raise RunnerExecutionError(f"{label} value for {key!r} must be a string")
        reserved = key.startswith(_FORBIDDEN_ENV_PREFIXES) and key not in allowed
        if reserved or key in forbidden_secrets:
            raise RunnerExecutionError(f"{label} variable {key!r} is reserved or a provider secret")
        result[key] = value
    return result


@dataclass(frozen=True)
class _QuarantinedPatch:
    extracted: bool
    data: bytes
    sha256: str | None
    size: int
    path: Path | None
    safety_passed: bool
    violations: tuple[str, ...]
    error: str | None = None


def _write_private_file(path: Path, data: bytes) -> None:
    """Atomically store an artifact with 0600 permissions.

    A unique temporary file is created next to ``path`` with
    ``O_CREAT | O_EXCL | O_NOFOLLOW``, fsynced and renamed into place.  An
    existing hard link at ``path`` is replaced as a directory entry rather than
    written through, and a non-regular destination (for example a symlink) is
    refused before anything is written.
    """
    try:
        existing = os.lstat(path)
    except FileNotFoundError:
        existing = None
    if existing is not None and not stat.S_ISREG(existing.st_mode):
        raise OSError(f"refusing to write through non-regular artifact path {path.name!r}")
    parent = path.parent
    fd: int | None = None
    temp_path: Path | None = None
    try:
        for _ in range(32):
            candidate = parent / f".{path.name}.{secrets.token_hex(8)}.tmp"
            flags = (
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
            )
            try:
                fd = os.open(candidate, flags, 0o600)
            except FileExistsError:
                continue
            temp_path = candidate
            break
        if fd is None or temp_path is None:
            raise OSError("failed to allocate a temporary artifact file")
        os.fchmod(fd, 0o600)
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            if written <= 0:
                raise OSError("short write while storing attempt artifact")
            view = view[written:]
        os.fsync(fd)
        os.close(fd)
        fd = None
        os.replace(temp_path, path)
        temp_path = None
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        if temp_path is not None:
            try:
                os.unlink(temp_path)
            except OSError:
                pass


def _prepare_attempt_dir(path: Path) -> None:
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        try:
            path.mkdir(parents=True, mode=0o700)
        except FileExistsError:
            info = os.lstat(path)
        except OSError as exc:
            raise RunnerExecutionError(f"failed to create attempt directory: {exc}") from exc
        else:
            os.chmod(path, 0o700)
            return
    if not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode):
        raise RunnerExecutionError("attempt directory must be a real directory")
    if stat.S_IMODE(info.st_mode) & 0o077:
        os.chmod(path, 0o700)


def _resolve_audit_counters(edit: AgentExecution) -> dict[str, int | None]:
    mapping = edit.audit_counters if isinstance(edit.audit_counters, Mapping) else {}
    resolved: dict[str, int | None] = {}
    for field in AUDIT_COUNTER_FIELDS:
        explicit = getattr(edit, field, None)
        mapped = mapping.get(field)
        if explicit is not None and mapped is not None and explicit != mapped:
            raise RunnerExecutionError(
                f"{field} disagrees between AgentExecution and audit_counters"
            )
        value = explicit if explicit is not None else mapped
        if value is not None:
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise RunnerExecutionError(f"{field} must be a non-negative integer or null")
        resolved[field] = value
    return resolved


def _resolve_optional_counters(edit: AgentExecution) -> dict[str, int] | None:
    mapping = edit.optional_counters
    if not isinstance(mapping, Mapping):
        return None
    resolved: dict[str, int] = {}
    for field in OPTIONAL_ATTEMPT_FIELDS:
        value = mapping.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            continue
        resolved[field] = value
    return resolved or None


def _refuse_agent_network(job: Any) -> None:
    """Raise when a job without a Harbor task asks for another network for its agent."""
    try:
        check_job_agent_network(job)
    except PolicyViolationError as exc:
        raise RunnerUnavailableError(str(exc)) from None


class _PendingDockerProxy:
    """Placeholder proxy used before a drain attaches its Docker proxy session."""

    def add_extra_secret_envs(self, names: Iterable[str]) -> None:
        del names


class LocalRepoRunner:
    """Run one attempt in a disposable, hook-free local clone.

    Without an explicitly injected :class:`AttemptExecutor`, the runner is
    Docker-backed by default through :class:`DockerAttemptExecutor`.  A
    drain attaches its :class:`DrainProxySession` with
    :meth:`configure_docker`; until then the default runner is unavailable so
    a bare runner can never fall back to host execution.  Tests may still
    inject any executor implementation.  The clone lives under the state
    root's ``workspaces/`` and is always removed in ``finally``.
    """

    runner_name = "local_repo"
    target_modes = frozenset({"repo"})

    def __init__(
        self,
        executor: AttemptExecutor | None = None,
        *,
        extra_secret_envs: Iterable[str] = (),
        container_paths: bool = False,
        workdir_in_container: str | None = None,
        events_path_in_container: str | None = None,
        adapter_workdir: str | None = None,
        adapter_events_path: str | None = None,
        docker_config: Any = None,
        proxy_session: Any = None,
        task_image: str | None = None,
        on_runtime_update: Callable[[ExecutionRequest, Mapping[str, Any]], None] | None = None,
    ) -> None:
        if executor is not None and not isinstance(executor, AttemptExecutor):
            raise TypeError("executor must implement AttemptExecutor")
        if task_image is not None and (not isinstance(task_image, str) or not task_image.strip()):
            raise ValueError("task_image must be a non-empty string or null")
        self._executor = executor
        self._extra_secret_envs = tuple(str(name) for name in extra_secret_envs)
        self._container_paths = bool(container_paths)
        for label, value in (
            ("workdir_in_container", workdir_in_container),
            ("events_path_in_container", events_path_in_container),
            ("adapter_workdir", adapter_workdir),
            ("adapter_events_path", adapter_events_path),
        ):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{label} must be a non-empty string or null")
        self._workdir_in_container = (
            adapter_workdir if adapter_workdir is not None else workdir_in_container
        )
        self._events_path_in_container = (
            adapter_events_path if adapter_events_path is not None else events_path_in_container
        )
        self._docker_config = docker_config
        self._proxy_session = proxy_session
        self._package_session: Any = None
        self._task_image = task_image.strip() if isinstance(task_image, str) else None
        self._on_runtime_update = on_runtime_update
        self._pending_docker = False
        self._requires_docker = executor is None
        if executor is None:
            if proxy_session is None:
                self._pending_docker = True
                from commandinfer.runners.docker_base import (
                    DockerAttemptExecutor,
                    DockerIsolationConfig,
                )

                base_config = (
                    docker_config if docker_config is not None else DockerIsolationConfig()
                )
                if not isinstance(base_config, DockerIsolationConfig):
                    raise TypeError("docker_config must be a DockerIsolationConfig")
                if self._task_image is not None:
                    base_config = replace(base_config, default_task_image=self._task_image)
                self._docker_config = base_config
                self._executor = DockerAttemptExecutor(
                    _PendingDockerProxy(),
                    config=base_config,
                    extra_secret_envs=self._extra_secret_envs,
                    on_runtime_update=on_runtime_update,
                )
            else:
                self._build_docker_executor()

    def _build_docker_executor(self) -> AttemptExecutor:
        from commandinfer.runners.docker_base import (
            DockerAttemptExecutor,
            DockerIsolationConfig,
        )

        if self._proxy_session is None:
            raise RunnerUnavailableError("LocalRepoRunner Docker executor requires a proxy session")
        config = self._docker_config if self._docker_config is not None else DockerIsolationConfig()
        if not isinstance(config, DockerIsolationConfig):
            raise TypeError("docker_config must be a DockerIsolationConfig")
        if self._task_image is not None:
            config = replace(config, default_task_image=self._task_image)
        self._docker_config = config
        self._executor = DockerAttemptExecutor(
            self._proxy_session,
            config=config,
            extra_secret_envs=self._extra_secret_envs,
            on_runtime_update=self._on_runtime_update,
        )
        self._pending_docker = False
        return self._executor

    def configure_docker(
        self,
        proxy_session: Any,
        *,
        docker_config: Any = None,
        task_image: str | None = None,
        on_runtime_update: Callable[[ExecutionRequest, Mapping[str, Any]], None] | None = None,
        package_session: Any = None,
    ) -> LocalRepoRunner:
        """Attach a drain's proxy session and build the default Docker executor."""
        if not self._requires_docker:
            return self
        if proxy_session is None:
            raise ValueError("proxy_session is required")
        if task_image is not None:
            if not isinstance(task_image, str) or not task_image.strip():
                raise ValueError("task_image must be a non-empty string or null")
            self._task_image = task_image.strip()
        if docker_config is not None:
            from commandinfer.runners.docker_base import DockerIsolationConfig

            if not isinstance(docker_config, DockerIsolationConfig):
                raise TypeError("docker_config must be a DockerIsolationConfig")
            self._docker_config = docker_config
        if on_runtime_update is not None:
            self._on_runtime_update = on_runtime_update
        self._proxy_session = proxy_session
        # Only HarborRunner uses it; a drain without a job that needs it has none.
        self._package_session = package_session
        self._build_docker_executor()
        return self

    @property
    def executor(self) -> AttemptExecutor | None:
        return self._executor

    @property
    def docker_config(self) -> Any:
        return self._docker_config

    @property
    def requires_docker(self) -> bool:
        return self._requires_docker

    def add_extra_secret_envs(self, names: Iterable[str]) -> None:
        """Add provider secret variable names to strip from future child environments."""
        combined = list(self._extra_secret_envs)
        added: list[str] = []
        for name in names:
            if isinstance(name, str) and name and name not in combined:
                combined.append(name)
                added.append(name)
        self._extra_secret_envs = tuple(combined)
        if added and self._executor is not None:
            updater = getattr(self._executor, "add_extra_secret_envs", None)
            if callable(updater):
                updater(added)

    def is_available(self) -> bool:
        return self._executor is not None and not self._pending_docker

    def _require_executor(self) -> AttemptExecutor:
        executor = self._executor
        if executor is None or self._pending_docker:
            raise RunnerUnavailableError(
                "LocalRepoRunner has no configured Docker isolation session or injected "
                "executor; refusing host direct execution"
            )
        return executor

    def _child_env(self, extra_env: Mapping[str, str] | None = None) -> dict[str, str]:
        env = _safe_env(self._extra_secret_envs)
        extra = _validate_env_mapping(
            extra_env,
            forbidden_secrets=frozenset(child_secret_env_names(self._extra_secret_envs)),
            label="extra env",
            allowed=JOB_OVERRIDABLE_ENV_NAMES,
        )
        env.update(extra)
        return env

    def _attempt_dir(self, paths: QueuePaths, job: JobRecord, attempt: AttemptRecord) -> Path:
        return paths.jobs_dir / str(job.id) / f"attempt-{attempt.attempt_no}"

    def _adapter_paths(
        self,
        executor: AttemptExecutor,
        workspace: Path,
        attempt_dir: Path,
        job: JobRecord | None = None,
    ) -> tuple[str, str]:
        workdir = self._workdir_in_container
        events_path = self._events_path_in_container
        job_workdir = getattr(job, "workdir_in_container", None) if job is not None else None
        job_workdir = (
            job_workdir.strip() if isinstance(job_workdir, str) and job_workdir.strip() else None
        )
        container_mode = (
            self._container_paths
            or job_workdir is not None
            or bool(
                getattr(executor, "container_paths", False)
                or getattr(executor, "use_container_paths", False)
            )
        )
        if workdir is None:
            workdir = (
                job_workdir
                or getattr(executor, "adapter_workdir", None)
                or getattr(executor, "workdir_in_container", None)
            )
        if events_path is None:
            events_path = getattr(executor, "adapter_events_path", None) or getattr(
                executor, "events_path_in_container", None
            )
        if container_mode:
            if not workdir:
                workdir = CONTAINER_WORKDIR
            if not events_path:
                events_path = CONTAINER_EVENTS_PATH
        if not isinstance(workdir, str) or not workdir.strip():
            workdir = str(workspace)
        if not isinstance(events_path, str) or not events_path.strip():
            events_path = str(attempt_dir / ARTIFACT_EVENTS_FILENAME)
        return workdir, events_path

    def _relative_artifact(self, paths: QueuePaths, path: Path) -> str:
        try:
            return path.relative_to(paths.state_root).as_posix()
        except ValueError as exc:
            raise RunnerExecutionError("artifact path escaped the state root") from exc

    def _clone_workspace(
        self, repo_path: Path, workspace: Path, base_sha: str, env: Mapping[str, str]
    ) -> None:
        clone = _run_git(
            [
                "-c",
                "core.hooksPath=/dev/null",
                "-c",
                "core.fsmonitor=false",
                "clone",
                "--local",
                "--no-hardlinks",
                "--no-checkout",
                str(repo_path),
                str(workspace),
            ],
            cwd=workspace.parent,
            env=env,
        )
        if clone.returncode != 0:
            raise RunnerExecutionError(f"git clone failed: {_stderr_text(clone)}")
        for key, value in (("core.hooksPath", "/dev/null"), ("core.fsmonitor", "false")):
            configured = _run_git(["config", key, value], cwd=workspace, env=env)
            if configured.returncode != 0:
                raise RunnerExecutionError(f"git config {key} failed: {_stderr_text(configured)}")
        checkout = _run_git(
            [
                "-c",
                "core.hooksPath=/dev/null",
                "-c",
                "core.fsmonitor=false",
                "checkout",
                "--detach",
                base_sha,
            ],
            cwd=workspace,
            env=env,
        )
        if checkout.returncode != 0:
            raise RunnerExecutionError(f"git checkout failed: {_stderr_text(checkout)}")
        remote = _run_git(["remote", "remove", "origin"], cwd=workspace, env=env)
        if remote.returncode != 0:
            raise RunnerExecutionError(f"git remote remove origin failed: {_stderr_text(remote)}")
        _remove_path(workspace / ".git" / "hooks")

    def _remove_workspace(self, workspace: Path) -> None:
        try:
            _remove_path(workspace)
        except OSError as exc:
            raise RunnerExecutionError(f"failed to remove workspace clone: {exc}") from exc

    def prepare(self, request: AttemptRequest) -> PreparedAttempt:
        self._require_executor()
        job = request.job
        attempt = request.attempt
        if job.target_mode not in self.target_modes:
            raise RunnerUnavailableError(
                f"LocalRepoRunner does not support target_mode {job.target_mode!r}"
            )
        if not isinstance(job.repo_path, str) or not job.repo_path.strip():
            raise RunnerExecutionError("repo job is missing repo_path")
        if not isinstance(job.base_sha, str) or not FULL_SHA_RE.fullmatch(job.base_sha):
            raise RunnerExecutionError("repo job base_sha must be a full 40-character SHA")
        _refuse_agent_network(job)

        workspace = request.paths.workspaces_dir / f"{job.id}-a{attempt.attempt_no}"
        if os.path.lexists(workspace):
            raise RunnerExecutionError(f"workspace {workspace.name!r} already exists")
        parent = workspace.parent
        if not parent.exists():
            parent.mkdir(parents=True, mode=0o700, exist_ok=True)

        attempt_dir = self._attempt_dir(request.paths, job, attempt)
        executor = self._require_executor()
        adapter_workdir, adapter_events_path = self._adapter_paths(
            executor, workspace, attempt_dir, job
        )
        options = _load_json_object(getattr(job, "harness_options_json", None), "harness_options")
        max_iterations = getattr(job, "max_iterations", None)
        if max_iterations is not None:
            if isinstance(max_iterations, bool) or not isinstance(max_iterations, int):
                raise RunnerExecutionError("max_iterations must be a positive integer")
            options["max_iterations"] = max_iterations
        options.setdefault("events_path", adapter_events_path)

        prompt = job.prompt
        if not isinstance(prompt, str) or not prompt.strip():
            raise RunnerExecutionError("job prompt must be a non-blank string")
        retry_meta_prompt = getattr(job, "retry_meta_prompt", None)
        if isinstance(retry_meta_prompt, str) and retry_meta_prompt.strip():
            prompt = f"{prompt}\n\n{retry_meta_prompt}"
        else:
            retry_meta_prompt = None

        try:
            adapter: AgentAdapter = get_adapter(job.agent_harness)
            invocation: Invocation = adapter.build_invocation(
                InvocationRequest(
                    prompt=prompt,
                    workdir=adapter_workdir,
                    options=options,
                )
            )
        except Exception as exc:
            raise RunnerExecutionError(
                f"adapter {job.agent_harness!r} rejected the invocation: {exc}"
            ) from exc

        _validate_env_mapping(
            getattr(invocation, "env", None),
            forbidden_secrets=frozenset(child_secret_env_names(self._extra_secret_envs)),
            label="invocation env",
        )
        extra_env = _load_json_object(getattr(job, "extra_env_json", None), "extra_env")
        env = self._child_env(extra_env)
        verify_cmd_raw = getattr(job, "verify_cmd", None)
        verify_cmd = (
            verify_cmd_raw if isinstance(verify_cmd_raw, str) and verify_cmd_raw.strip() else None
        )
        timeout_seconds = getattr(job, "timeout_seconds", None)
        if timeout_seconds is not None and (
            isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, int)
        ):
            raise RunnerExecutionError("timeout_seconds must be a positive integer or null")

        attempt_dir_existed = os.path.lexists(attempt_dir)
        try:
            self._clone_workspace(Path(job.repo_path).expanduser(), workspace, job.base_sha, env)
            _prepare_attempt_dir(attempt_dir)
        except BaseException:
            self._remove_workspace(workspace)
            if not attempt_dir_existed:
                shutil.rmtree(attempt_dir, ignore_errors=True)
            raise

        execution_request = ExecutionRequest(
            job=job,
            attempt=attempt,
            workspace=workspace,
            invocation=invocation,
            base_sha=job.base_sha,
            verify_cmd=verify_cmd,
            timeout_seconds=timeout_seconds,
            env=env,
            state_root=request.paths.state_root,
            target_mode=job.target_mode,
            prompt=prompt,
            retry_meta_prompt=retry_meta_prompt,
            adapter_workdir=adapter_workdir,
            adapter_events_path=adapter_events_path,
        )
        return PreparedAttempt(
            request=request,
            workspace=workspace,
            adapter=adapter,
            invocation=invocation,
            prompt=prompt,
            execution_request=execution_request,
        )

    def edit(self, prepared: PreparedAttempt) -> AgentExecution:
        executor = self._require_executor()
        execution = executor.run_agent(prepared.execution_request)
        if not isinstance(execution, AgentExecution):
            raise RunnerExecutionError("executor.run_agent must return AgentExecution")
        if isinstance(execution.exit_code, bool) or not isinstance(execution.exit_code, int):
            raise RunnerExecutionError("executor.run_agent must return an integer exit_code")
        return execution

    def collect_candidates(self, prepared: PreparedAttempt) -> bytes:
        executor = self._require_executor()
        patch = executor.collect_patch(prepared.execution_request)
        if patch is None:
            raise PatchExtractionError("patch extraction failed")
        if isinstance(patch, (bytearray, memoryview)):
            patch = bytes(patch)
        if not isinstance(patch, bytes):
            raise RunnerExecutionError("executor.collect_patch must return bytes")
        return patch

    def _collect_patch_for_attempt(
        self, prepared: PreparedAttempt, edit: AgentExecution
    ) -> tuple[bool, bytes, str | None]:
        if edit.patch_extracted is False:
            return False, b"", "patch extraction failed"
        executor = self._require_executor()
        try:
            patch = executor.collect_patch(prepared.execution_request)
        except PatchExtractionError as exc:
            detail = str(exc).strip() or "patch extraction failed"
            return False, b"", detail
        except RunnerExecutionError as exc:
            detail = str(exc).strip() or "patch extraction failed"
            return False, b"", detail
        if patch is None:
            return False, b"", "patch extraction failed"
        if isinstance(patch, (bytearray, memoryview)):
            patch = bytes(patch)
        if not isinstance(patch, bytes):
            raise RunnerExecutionError("executor.collect_patch must return bytes")
        return True, patch, None

    def _quarantine_patch(self, prepared: PreparedAttempt, patch: bytes) -> _QuarantinedPatch:
        if not patch:
            return _QuarantinedPatch(
                extracted=True,
                data=b"",
                sha256=None,
                size=0,
                path=None,
                safety_passed=True,
                violations=(),
            )
        try:
            inspected = inspect_patch_bytes(patch)
        except PatchInspectionError as exc:
            detail = str(exc).strip() or "patch failed safety inspection"
            return _QuarantinedPatch(
                extracted=True,
                data=patch,
                sha256=hashlib.sha256(patch).hexdigest(),
                size=len(patch),
                path=None,
                safety_passed=False,
                violations=(detail,),
                error=detail,
            )
        attempt_dir = self._attempt_dir(
            prepared.request.paths, prepared.request.job, prepared.request.attempt
        )
        patch_path = attempt_dir / ARTIFACT_PATCH_FILENAME
        try:
            _write_private_file(patch_path, inspected.data)
        except OSError as exc:
            detail = f"failed to quarantine patch: {exc.strerror or exc}"
            return _QuarantinedPatch(
                extracted=True,
                data=inspected.data,
                sha256=inspected.sha256,
                size=inspected.size,
                path=None,
                safety_passed=False,
                violations=(detail,),
                error=detail,
            )
        return _QuarantinedPatch(
            extracted=True,
            data=inspected.data,
            sha256=inspected.sha256,
            size=inspected.size,
            path=patch_path,
            safety_passed=True,
            violations=(),
        )

    def _call_run_verify(
        self, executor: AttemptExecutor, request: ExecutionRequest, patch: bytes
    ) -> VerifyExecution:
        method = executor.run_verify
        try:
            signature = inspect.signature(method)
        except (TypeError, ValueError):
            return method(request, patch)
        try:
            signature.bind(request, patch)
        except TypeError:
            for keyword in ("patch", "patch_bytes", "quarantined_patch"):
                if keyword not in signature.parameters:
                    continue
                try:
                    signature.bind(request, **{keyword: patch})
                except TypeError:
                    continue
                return method(request, **{keyword: patch})
            try:
                signature.bind(request)
            except TypeError:
                return method(request, patch)
            return method(request)
        return method(request, patch)

    def verify(
        self,
        prepared: PreparedAttempt,
        edit: AgentExecution,
        patch: bytes | None = None,
    ) -> VerifyExecution:
        del edit
        if prepared.execution_request.verify_cmd is None:
            return VerifyExecution(verify_executed=False)
        executor = self._require_executor()
        quarantined = b"" if patch is None else patch
        if isinstance(quarantined, (bytearray, memoryview)):
            quarantined = bytes(quarantined)
        if not isinstance(quarantined, bytes):
            raise RunnerExecutionError("verify patch must be bytes")
        if quarantined:
            try:
                inspect_patch_bytes(quarantined)
            except PatchInspectionError as exc:
                return VerifyExecution(
                    verify_start_failed=True,
                    logs=f"patch failed safety inspection before verify: {exc}",
                )
        verify = self._call_run_verify(executor, prepared.execution_request, quarantined)
        if not isinstance(verify, VerifyExecution):
            raise RunnerExecutionError("executor.run_verify must return VerifyExecution")
        return verify

    def _assemble_outcome(
        self,
        prepared: PreparedAttempt,
        edit: AgentExecution,
        quarantine: _QuarantinedPatch,
        verify: VerifyExecution,
    ) -> AttemptOutcome:
        paths = prepared.request.paths
        job = prepared.request.job
        attempt = prepared.request.attempt
        attempt_dir = self._attempt_dir(paths, job, attempt)

        patch_sha256 = quarantine.sha256
        patch_bytes = quarantine.size
        patch_path = quarantine.path
        security_passed = quarantine.safety_passed
        security_violations = quarantine.violations
        patch_extracted = quarantine.extracted

        report = edit.report
        if report is None:
            report = AgentReport(
                schema_version=RESULT_SCHEMA_VERSION,
                stop_reason=edit.stop_reason,
            )
        audit_counters = _resolve_audit_counters(edit)
        optional_counters = _resolve_optional_counters(edit)
        measured = MeasuredOutcome(
            exit_code=edit.exit_code,
            patch_extracted=patch_extracted,
            patch_bytes=patch_bytes,
            patch_sha256=patch_sha256,
            verify_executed=verify.verify_executed,
            verify_passed=verify.verify_passed,
            verify_exit_code=verify.verify_exit_code,
            verify_start_failed=verify.verify_start_failed,
            security_passed=security_passed,
            security_violations=security_violations,
            inference_requests=audit_counters.get("inference_requests"),
            agent_executed_after_last_edit=edit.agent_executed_after_last_edit,
            interrupted=edit.interrupted,
            deadline_exceeded=edit.deadline_exceeded,
            config_error=edit.config_error,
            oom=edit.oom,
        )
        result: AgentResult = prepared.adapter.normalize_result(report, measured=measured)
        result_path = attempt_dir / ARTIFACT_RESULT_FILENAME
        try:
            _write_private_file(result_path, result.to_json().encode("utf-8"))
            _write_private_file(
                attempt_dir / ARTIFACT_AGENT_LOG_FILENAME, edit.logs.encode("utf-8")
            )
            _write_private_file(
                attempt_dir / ARTIFACT_VERIFY_LOG_FILENAME, verify.logs.encode("utf-8")
            )
        except OSError as exc:
            raise RunnerExecutionError(f"failed to write attempt artifacts: {exc}") from exc

        if not patch_extracted:
            last_error = quarantine.error or "patch extraction failed"
        elif not security_passed:
            last_error = security_violations[0] if security_violations else "patch failed safety"
        elif verify.verify_start_failed:
            last_error = "independent verify failed to start"
        elif edit.last_error:
            last_error = edit.last_error
        elif verify.verify_executed is True and verify.verify_passed is False:
            last_error = f"independent verify failed with exit code {verify.verify_exit_code}"
        else:
            last_error = None
        return AttemptOutcome(
            result=result,
            result_path=self._relative_artifact(paths, result_path),
            patch_path=(
                self._relative_artifact(paths, patch_path) if patch_path is not None else None
            ),
            patch_sha256=patch_sha256 if patch_bytes > 0 else None,
            patch_bytes=patch_bytes,
            patch_safety_passed=security_passed,
            last_error=last_error,
            patch_extracted=patch_extracted,
            proxy_token_id=edit.proxy_token_id,
            inference_requests=audit_counters.get("inference_requests"),
            prompt_tokens=audit_counters.get("prompt_tokens"),
            completion_tokens=audit_counters.get("completion_tokens"),
            allowed_requests=audit_counters.get("allowed_requests"),
            rejected_403=audit_counters.get("rejected_403"),
            rejected_redirect=audit_counters.get("rejected_redirect"),
            upstream_timeout=audit_counters.get("upstream_timeout"),
            upstream_error=audit_counters.get("upstream_error"),
            client_disconnect=audit_counters.get("client_disconnect"),
            kev_requests=audit_counters.get("kev_requests"),
            bytes_in=audit_counters.get("bytes_in"),
            bytes_out=audit_counters.get("bytes_out"),
            container_owned=edit.container_owned,
            audit_counters=audit_counters,
            optional_counters=optional_counters,
        )

    def collect_verify(
        self,
        prepared: PreparedAttempt,
        edit: AgentExecution,
        patch: bytes | _QuarantinedPatch,
        verify: VerifyExecution,
    ) -> AttemptOutcome:
        if isinstance(patch, _QuarantinedPatch):
            quarantine = patch
        else:
            quarantine = self._quarantine_patch(prepared, bytes(patch))
        return self._assemble_outcome(prepared, edit, quarantine, verify)

    def _cleanup_executor_state(self, prepared: PreparedAttempt) -> None:
        if self._pending_docker:
            return
        cleanup_attempt = getattr(self._executor, "cleanup_attempt", None)
        if not callable(cleanup_attempt):
            return
        try:
            cleanup_attempt(prepared.execution_request)
        except Exception:
            pass

    def cleanup(self, prepared: PreparedAttempt) -> None:
        # Containers bind-mount the workspace, so they go first.
        try:
            self._cleanup_executor_state(prepared)
        finally:
            self._remove_workspace(prepared.workspace)

    def run_attempt(self, request: AttemptRequest) -> AttemptOutcome:
        prepared = self.prepare(request)
        try:
            execution = self.edit(prepared)
            extracted, patch, extraction_error = self._collect_patch_for_attempt(
                prepared, execution
            )
            if extracted:
                quarantine = self._quarantine_patch(prepared, patch)
            else:
                detail = extraction_error or "patch extraction failed"
                quarantine = _QuarantinedPatch(
                    extracted=False,
                    data=b"",
                    sha256=None,
                    size=0,
                    path=None,
                    safety_passed=False,
                    violations=(detail,),
                    error=detail,
                )
            if quarantine.extracted and quarantine.safety_passed:
                verify = self.verify(prepared, execution, quarantine.data)
            else:
                verify = VerifyExecution(verify_executed=False)
            return self._assemble_outcome(prepared, execution, quarantine, verify)
        finally:
            self.cleanup(prepared)


__all__ = [
    "ARTIFACT_AGENT_LOG_FILENAME",
    "ARTIFACT_EVENTS_FILENAME",
    "ARTIFACT_PATCH_FILENAME",
    "ARTIFACT_RESULT_FILENAME",
    "ARTIFACT_VERIFY_LOG_FILENAME",
    "FULL_SHA_RE",
    "GIT_TIMEOUT_SECONDS",
    "LocalRepoRunner",
    "resolve_base_sha",
]
