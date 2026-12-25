"""Self-contained local repository runner for the zero-trust job queue (Phase 1b)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
from collections.abc import Iterable, Mapping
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
from commandinfer.jobqueue.policy import kev_enabled_from_env
from commandinfer.jobqueue.store import AttemptRecord, JobRecord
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

FULL_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
GIT_TIMEOUT_SECONDS = 120.0
ARTIFACT_RESULT_FILENAME = "result.json"
ARTIFACT_PATCH_FILENAME = "patch.diff"
ARTIFACT_AGENT_LOG_FILENAME = "agent.log"
ARTIFACT_VERIFY_LOG_FILENAME = "verify.log"
ARTIFACT_EVENTS_FILENAME = "events.jsonl"
_FORBIDDEN_ENV_PREFIXES = ("COMMANDINFER_", "GIT_", "KEV_")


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
        if key.startswith(_FORBIDDEN_ENV_PREFIXES) or key in forbidden_secrets:
            raise RunnerExecutionError(f"{label} variable {key!r} is reserved or a provider secret")
        result[key] = value
    return result


class LocalRepoRunner:
    """Run one attempt in a disposable, hook-free local clone.

    The runner never falls back to host execution: it is available only when an
    :class:`AttemptExecutor` is injected (a test fixture in Phase 1, a Docker-backed
    executor in Phase 2).  The clone lives under the state root's ``workspaces/``
    and is always removed in ``finally``.
    """

    runner_name = "local_repo"
    target_modes = frozenset({"repo"})

    def __init__(
        self,
        executor: AttemptExecutor | None = None,
        *,
        extra_secret_envs: Iterable[str] = (),
    ) -> None:
        if executor is not None and not isinstance(executor, AttemptExecutor):
            raise TypeError("executor must implement AttemptExecutor")
        self._executor = executor
        self._extra_secret_envs = tuple(str(name) for name in extra_secret_envs)

    @property
    def executor(self) -> AttemptExecutor | None:
        return self._executor

    def add_extra_secret_envs(self, names: Iterable[str]) -> None:
        """Add provider secret variable names to strip from future child environments."""
        combined = list(self._extra_secret_envs)
        for name in names:
            if isinstance(name, str) and name and name not in combined:
                combined.append(name)
        self._extra_secret_envs = tuple(combined)

    def is_available(self) -> bool:
        return self._executor is not None

    def _require_executor(self) -> AttemptExecutor:
        executor = self._executor
        if executor is None:
            raise RunnerUnavailableError(
                "LocalRepoRunner has no injected executor; refusing host direct execution"
            )
        return executor

    def _child_env(self, extra_env: Mapping[str, str] | None = None) -> dict[str, str]:
        env = _safe_env(self._extra_secret_envs)
        extra = _validate_env_mapping(
            extra_env,
            forbidden_secrets=frozenset(child_secret_env_names(self._extra_secret_envs)),
            label="extra env",
        )
        env.update(extra)
        return env

    def _attempt_dir(self, paths: QueuePaths, job: JobRecord, attempt: AttemptRecord) -> Path:
        return paths.jobs_dir / str(job.id) / f"attempt-{attempt.attempt_no}"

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

        workspace = request.paths.workspaces_dir / f"{job.id}-a{attempt.attempt_no}"
        if os.path.lexists(workspace):
            raise RunnerExecutionError(f"workspace {workspace.name!r} already exists")
        parent = workspace.parent
        if not parent.exists():
            parent.mkdir(parents=True, mode=0o700, exist_ok=True)

        attempt_dir = self._attempt_dir(request.paths, job, attempt)
        options = _load_json_object(getattr(job, "harness_options_json", None), "harness_options")
        max_iterations = getattr(job, "max_iterations", None)
        if max_iterations is not None:
            if isinstance(max_iterations, bool) or not isinstance(max_iterations, int):
                raise RunnerExecutionError("max_iterations must be a positive integer")
            options["max_iterations"] = max_iterations
        options.setdefault("events_path", str(attempt_dir / ARTIFACT_EVENTS_FILENAME))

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
                    workdir=str(workspace),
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

        created_attempt_dir = False
        try:
            self._clone_workspace(Path(job.repo_path).expanduser(), workspace, job.base_sha, env)
            attempt_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
            os.chmod(attempt_dir, 0o700)
            created_attempt_dir = True
        except BaseException:
            self._remove_workspace(workspace)
            if created_attempt_dir:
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
        if isinstance(patch, (bytearray, memoryview)):
            patch = bytes(patch)
        if not isinstance(patch, bytes):
            raise RunnerExecutionError("executor.collect_patch must return bytes")
        return patch

    def verify(self, prepared: PreparedAttempt, edit: AgentExecution) -> VerifyExecution:
        del edit
        if prepared.execution_request.verify_cmd is None:
            return VerifyExecution(verify_executed=False)
        executor = self._require_executor()
        verify = executor.run_verify(prepared.execution_request)
        if not isinstance(verify, VerifyExecution):
            raise RunnerExecutionError("executor.run_verify must return VerifyExecution")
        return verify

    def collect_verify(
        self,
        prepared: PreparedAttempt,
        edit: AgentExecution,
        patch: bytes,
        verify: VerifyExecution,
    ) -> AttemptOutcome:
        paths = prepared.request.paths
        job = prepared.request.job
        attempt = prepared.request.attempt
        attempt_dir = self._attempt_dir(paths, job, attempt)

        patch_sha256: str | None = None
        patch_bytes = 0
        patch_path: Path | None = None
        security_passed = True
        security_violations: tuple[str, ...] = ()
        patch_extracted = True

        if patch:
            patch_bytes = len(patch)
            try:
                inspected = inspect_patch_bytes(patch)
            except PatchInspectionError as exc:
                security_passed = False
                security_violations = (str(exc),)
                patch_sha256 = hashlib.sha256(patch).hexdigest()
            else:
                patch_sha256 = inspected.sha256
                patch_path = attempt_dir / ARTIFACT_PATCH_FILENAME
                patch_path.write_bytes(patch)
        else:
            patch_bytes = 0

        report = edit.report
        if report is None:
            report = AgentReport(
                schema_version=RESULT_SCHEMA_VERSION,
                stop_reason=edit.stop_reason,
            )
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
            inference_requests=edit.inference_requests,
            agent_executed_after_last_edit=edit.agent_executed_after_last_edit,
            interrupted=edit.interrupted,
            deadline_exceeded=edit.deadline_exceeded,
            config_error=edit.config_error,
            oom=edit.oom,
        )
        result: AgentResult = prepared.adapter.normalize_result(report, measured=measured)
        result_path = attempt_dir / ARTIFACT_RESULT_FILENAME
        try:
            result_path.write_text(result.to_json(), encoding="utf-8")
            (attempt_dir / ARTIFACT_AGENT_LOG_FILENAME).write_text(edit.logs, encoding="utf-8")
            (attempt_dir / ARTIFACT_VERIFY_LOG_FILENAME).write_text(verify.logs, encoding="utf-8")
        except OSError as exc:
            raise RunnerExecutionError(f"failed to write attempt artifacts: {exc}") from exc

        if not security_passed:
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
        )

    def cleanup(self, prepared: PreparedAttempt) -> None:
        self._remove_workspace(prepared.workspace)

    def run_attempt(self, request: AttemptRequest) -> AttemptOutcome:
        prepared = self.prepare(request)
        try:
            execution = self.edit(prepared)
            patch = self.collect_candidates(prepared)
            verify = self.verify(prepared, execution)
            return self.collect_verify(prepared, execution, patch, verify)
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
