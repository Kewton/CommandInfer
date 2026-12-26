"""Tests for LocalRepoRunner and resolve_base_sha (Issue #51)."""

from __future__ import annotations

import hashlib
import os
import stat
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from commandinfer.contracts.agent_result import (
    AgentReport,
    MeasuredOutcome,
    parse_result_json,
)
from commandinfer.jobqueue.drain import preflight_runners
from commandinfer.jobqueue.lock import QueuePaths, resolve_queue_paths
from commandinfer.jobqueue.store import (
    AttemptRecord,
    JobRecord,
    SqliteQueueStore,
    utc_now,
)
from commandinfer.runners.base import (
    AgentExecution,
    AttemptExecutor,
    AttemptOutcome,
    AttemptRequest,
    ExecutionRequest,
    RunnerExecutionError,
    RunnerUnavailableError,
    VerifyExecution,
)
from commandinfer.runners.local_repo import LocalRepoRunner, resolve_base_sha
from commandinfer.runners import local_repo as local_repo_module


def _test_git_env() -> dict[str, str]:
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("GIT_") or key in (
            "RUNPOD_API_KEY",
            "HF_TOKEN",
            "MY_TEST_SECRET",
            "KEV_TOKEN",
        ):
            env.pop(key, None)
    return env


def run_git(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
        env=_test_git_env(),
    )
    if completed.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} failed: {completed.stderr}")
    return completed


def init_repo(path: Path) -> str:
    path.mkdir(parents=True)
    run_git(path, "init", "-q", "-b", "main")
    run_git(path, "config", "user.name", "Test Author")
    run_git(path, "config", "user.email", "test@example.com")
    (path / "README.md").write_text("hello\n", encoding="utf-8")
    (path / "tests").mkdir()
    (path / "tests" / "test_old.py").write_text("def test_old():\n    pass\n", encoding="utf-8")
    run_git(path, "add", "-A")
    run_git(path, "commit", "-q", "--no-verify", "-m", "base")
    return run_git(path, "rev-parse", "HEAD").stdout.strip()


def valid_patch() -> bytes:
    return (
        "diff --git a/README.md b/README.md\n"
        "--- a/README.md\n"
        "+++ b/README.md\n"
        "@@ -1 +1 @@\n"
        "-hello\n"
        "+hello changed\n"
    ).encode("utf-8")


def unsafe_patch() -> bytes:
    return (
        "diff --git a/link b/link\n"
        "new file mode 120000\n"
        "--- /dev/null\n"
        "+++ b/link\n"
        "@@ -0,0 +1 @@\n"
        "+target\n"
    ).encode("utf-8")


def make_records(
    tmp_path: Path,
    repo: Path,
    *,
    base_sha: str,
    prompt: str = "fix the bug",
    verify_cmd: str | None = "pytest -q",
    harness_options: dict[str, Any] | None = None,
    max_iterations: int | None = None,
    retry_meta_prompt: str | None = None,
    extra_env: dict[str, str] | None = None,
    agent_harness: str = "commandagent",
) -> tuple[QueuePaths, SqliteQueueStore, JobRecord, AttemptRecord]:
    paths = resolve_queue_paths(tmp_path / "queue.db")
    store = SqliteQueueStore(paths.db_path)
    job_id = store.create_job(
        target_mode="repo",
        repo_path=str(repo),
        base_ref="HEAD",
        base_sha=base_sha,
        prompt=prompt,
        verify_cmd=verify_cmd,
        agent_harness=agent_harness,
        harness_options_json=harness_options,
        max_iterations=max_iterations,
        retry_meta_prompt=retry_meta_prompt,
        extra_env_json=extra_env,
        created_at=utc_now(),
        updated_at=utc_now(),
    )
    drain_id = store.record_drain_run(
        status="running", resource_status="none", started_at=utc_now()
    )
    attempt = store.claim_next_job(
        drain_id=drain_id,
        policy_checker=lambda job: (True, ("local-inference",)),
    )
    assert attempt is not None and attempt.job_id == job_id
    return paths, store, store.get_job(job_id), attempt


@dataclass
class RecordingExecutor:
    patch: bytes
    verify: VerifyExecution
    agent: AgentExecution
    raise_in: str | None = None
    seen_request: ExecutionRequest | None = None
    seen: dict[str, Any] | None = None

    def run_agent(self, request: ExecutionRequest) -> AgentExecution:
        self.seen_request = request
        workspace = request.workspace
        self.seen = {
            "head": run_git(workspace, "rev-parse", "HEAD").stdout.strip(),
            "remotes": run_git(workspace, "remote").stdout.strip(),
            "hooks_exists": (workspace / ".git" / "hooks").exists(),
            "hooks_path": run_git(workspace, "config", "core.hooksPath").stdout.strip(),
            "fsmonitor": run_git(workspace, "config", "core.fsmonitor").stdout.strip(),
            "workspace": workspace,
        }
        if self.raise_in == "run_agent":
            raise RuntimeError("boom agent")
        return self.agent

    def collect_patch(self, request: ExecutionRequest) -> bytes:
        del request
        if self.raise_in == "collect_patch":
            raise RuntimeError("boom collect")
        return self.patch

    def run_verify(self, request: ExecutionRequest) -> VerifyExecution:
        del request
        if self.raise_in == "run_verify":
            raise RuntimeError("boom verify")
        return self.verify


def default_agent() -> AgentExecution:
    return AgentExecution(
        exit_code=0,
        report=AgentReport(schema_version="1.0", stop_reason="completed", summary="done"),
        stop_reason="completed",
        inference_requests=2,
        agent_executed_after_last_edit=True,
        logs="agent ok\n",
    )


def default_verify() -> VerifyExecution:
    return VerifyExecution(
        verify_executed=True,
        verify_passed=True,
        verify_exit_code=0,
        logs="verify ok\n",
    )


def test_resolve_base_sha_returns_full_sha_and_validates_inputs(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = init_repo(repo)
    assert resolve_base_sha(repo, "HEAD") == sha
    assert resolve_base_sha(str(repo), "main") == sha
    with pytest.raises(ValueError):
        resolve_base_sha(repo, "missing-ref")
    with pytest.raises(ValueError):
        resolve_base_sha(repo, "--help")
    with pytest.raises(ValueError):
        resolve_base_sha(tmp_path / "not-a-repo", "HEAD")
    with pytest.raises(ValueError):
        resolve_base_sha("", "HEAD")


def test_local_repo_runner_unavailable_preflight_rejects_before_claim(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = init_repo(repo)
    paths = resolve_queue_paths(tmp_path / "queue.db")
    store = SqliteQueueStore(paths.db_path)
    try:
        job_id = store.create_job(
            target_mode="repo",
            repo_path=str(repo),
            base_ref="HEAD",
            base_sha=sha,
            prompt="fix the bug",
            agent_harness="commandagent",
            created_at=utc_now(),
            updated_at=utc_now(),
        )
        with pytest.raises(RunnerUnavailableError):
            preflight_runners(store, None)
        job = store.get_job(job_id)
        assert job.status == "queued"
        assert job.attempt_count == 0
        assert store.list_attempts(job_id) == []
        assert list(paths.workspaces_dir.iterdir()) == []
    finally:
        store.close()


def test_local_repo_runner_unavailable_without_injected_executor(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = init_repo(repo)
    paths, store, job, attempt = make_records(tmp_path, repo, base_sha=sha)
    try:
        runner = LocalRepoRunner()
        assert runner.is_available() is False
        request = AttemptRequest(job=job, attempt=attempt, paths=paths)
        with pytest.raises(RunnerUnavailableError):
            runner.run_attempt(request)
        assert list(paths.workspaces_dir.iterdir()) == []
    finally:
        store.close()


def test_local_repo_runner_clone_invariants_and_artifacts(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = init_repo(repo)
    marker = tmp_path / "hook-ran"
    hook = repo / ".git" / "hooks" / "post-checkout"
    hook.write_text(f"#!/bin/sh\necho ran > {marker}\n", encoding="utf-8")
    hook.chmod(0o755)

    patch = valid_patch()
    paths, store, job, attempt = make_records(
        tmp_path,
        repo,
        base_sha=sha,
        prompt="fix the bug",
        harness_options={"preset": "preset-x", "execution_mode": "plan-run"},
        max_iterations=7,
        retry_meta_prompt="Please retry.",
        extra_env={"EXTRA_FLAG": "1"},
    )
    try:
        executor = RecordingExecutor(patch=patch, verify=default_verify(), agent=default_agent())
        assert isinstance(executor, AttemptExecutor)
        runner = LocalRepoRunner(executor=executor)
        assert runner.is_available() is True
        outcome = runner.run_attempt(AttemptRequest(job=job, attempt=attempt, paths=paths))
        assert executor.seen is not None
        workspace = Path(executor.seen["workspace"])
        assert workspace.parent == paths.workspaces_dir
        assert workspace.name == f"{job.id}-a{attempt.attempt_no}"
        assert executor.seen["head"] == sha
        assert executor.seen["remotes"] == ""
        assert executor.seen["hooks_exists"] is False
        assert executor.seen["hooks_path"] == "/dev/null"
        assert executor.seen["fsmonitor"] == "false"
        assert marker.exists() is False

        request = executor.seen_request
        assert request is not None
        assert request.workspace == workspace
        assert request.prompt == "fix the bug\n\nPlease retry."
        assert request.verify_cmd == "pytest -q"
        assert request.timeout_seconds is None
        assert request.env["EXTRA_FLAG"] == "1"
        assert request.env.get("RUNPOD_API_KEY") is None
        assert request.env.get("HF_TOKEN") is None
        assert request.invocation.argv[0] == "commandagent"
        assert "--plan-run" in request.invocation.argv
        assert request.invocation.argv[request.invocation.argv.index("--max-iterations") + 1] == "7"
        assert request.invocation.argv[-2:] == ("--", "fix the bug\n\nPlease retry.")
        events_path = request.invocation.env["COMMANDAGENT_EVAL_EVENTS"]
        assert events_path.startswith(str(paths.state_root))
        assert events_path.endswith("events.jsonl")

        assert outcome.result_path == f"jobs/{job.id}/attempt-1/result.json"
        assert outcome.patch_path == f"jobs/{job.id}/attempt-1/patch.diff"
        assert outcome.patch_sha256 == hashlib.sha256(patch).hexdigest()
        assert outcome.patch_bytes == len(patch)
        assert outcome.patch_safety_passed is True
        assert outcome.last_error is None
        result_artifact = paths.state_root / outcome.result_path
        assert result_artifact.is_file()
        parsed = parse_result_json(result_artifact.read_text(encoding="utf-8"))
        assert parsed == outcome.result
        assert parsed.measured.exit_code == 0
        assert parsed.measured.inference_requests == 2
        assert parsed.measured.verify_executed is True
        assert parsed.measured.verify_passed is True
        assert (paths.state_root / outcome.patch_path).read_bytes() == patch
        attempt_dir = paths.state_root / "jobs" / str(job.id) / "attempt-1"
        assert (attempt_dir / "agent.log").read_text(encoding="utf-8") == "agent ok\n"
        assert (attempt_dir / "verify.log").read_text(encoding="utf-8") == "verify ok\n"

        assert list(paths.workspaces_dir.iterdir()) == []
        assert run_git(repo, "rev-parse", "HEAD").stdout.strip() == sha
        assert run_git(repo, "branch", "--show-current").stdout.strip() == "main"
        assert run_git(repo, "status", "--porcelain").stdout == ""
        assert (repo / "README.md").read_text(encoding="utf-8") == "hello\n"
        assert not marker.exists()
    finally:
        store.close()


@pytest.mark.parametrize("raise_in", ["run_agent", "collect_patch", "run_verify"])
def test_local_repo_runner_cleans_clone_on_executor_failure(tmp_path: Path, raise_in: str) -> None:
    repo = tmp_path / "repo"
    sha = init_repo(repo)
    paths, store, job, attempt = make_records(tmp_path, repo, base_sha=sha)
    try:
        executor = RecordingExecutor(
            patch=valid_patch(),
            verify=default_verify(),
            agent=default_agent(),
            raise_in=raise_in,
        )
        runner = LocalRepoRunner(executor=executor)
        with pytest.raises(RuntimeError):
            runner.run_attempt(AttemptRequest(job=job, attempt=attempt, paths=paths))
        assert list(paths.workspaces_dir.iterdir()) == []
    finally:
        store.close()


def test_local_repo_runner_cleans_clone_when_checkout_fails(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    init_repo(repo)
    paths, store, job, attempt = make_records(tmp_path, repo, base_sha="f" * 40)
    try:
        executor = RecordingExecutor(
            patch=valid_patch(), verify=default_verify(), agent=default_agent()
        )
        runner = LocalRepoRunner(executor=executor)
        with pytest.raises(RunnerExecutionError):
            runner.run_attempt(AttemptRequest(job=job, attempt=attempt, paths=paths))
        assert list(paths.workspaces_dir.iterdir()) == []
    finally:
        store.close()


def test_local_repo_runner_quarantines_unsafe_patch(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = init_repo(repo)
    paths, store, job, attempt = make_records(tmp_path, repo, base_sha=sha, verify_cmd=None)
    try:
        executor = RecordingExecutor(
            patch=unsafe_patch(),
            verify=VerifyExecution(verify_executed=False),
            agent=default_agent(),
        )
        runner = LocalRepoRunner(executor=executor)
        outcome = runner.run_attempt(AttemptRequest(job=job, attempt=attempt, paths=paths))
        measured: MeasuredOutcome = outcome.result.measured
        assert measured.security_passed is False
        assert measured.security_violations
        assert measured.patch_extracted is True
        assert outcome.patch_path is None
        assert outcome.patch_safety_passed is False
        assert outcome.last_error is not None
        attempt_dir = paths.state_root / "jobs" / str(job.id) / "attempt-1"
        assert (attempt_dir / "result.json").is_file()
        assert not (attempt_dir / "patch.diff").exists()
        assert measured.verify_executed is False
        assert list(paths.workspaces_dir.iterdir()) == []
    finally:
        store.close()


def test_local_repo_runner_does_not_inherit_secrets_or_git_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    sha = init_repo(repo)
    monkeypatch.setenv("RUNPOD_API_KEY", "secret-runpod")
    monkeypatch.setenv("HF_TOKEN", "secret-hf")
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "fake-git-dir"))
    monkeypatch.setenv("GIT_AUTHOR_NAME", "leaked")
    monkeypatch.setenv("MY_TEST_SECRET", "secret-custom")
    monkeypatch.setenv("KEV_TOKEN", "secret-kev")
    monkeypatch.delenv("KEV_ENABLED", raising=False)

    seen_envs: list[dict[str, str]] = []
    real_run = local_repo_module.subprocess.run

    def recording_run(cmd: list[str], *args: Any, **kwargs: Any) -> Any:
        env = kwargs.get("env")
        if isinstance(env, dict):
            seen_envs.append(dict(env))
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(local_repo_module.subprocess, "run", recording_run)
    assert resolve_base_sha(repo, "HEAD", extra_secret_envs=("MY_TEST_SECRET",)) == sha

    paths, store, job, attempt = make_records(
        tmp_path, repo, base_sha=sha, extra_env={"ALLOWED_FLAG": "yes"}
    )
    try:
        executor = RecordingExecutor(
            patch=valid_patch(), verify=default_verify(), agent=default_agent()
        )
        runner = LocalRepoRunner(executor=executor, extra_secret_envs=("MY_TEST_SECRET",))
        runner.run_attempt(AttemptRequest(job=job, attempt=attempt, paths=paths))
        assert executor.seen_request is not None
        request_env = executor.seen_request.env
        for key in (
            "RUNPOD_API_KEY",
            "HF_TOKEN",
            "GIT_DIR",
            "GIT_AUTHOR_NAME",
            "MY_TEST_SECRET",
            "KEV_TOKEN",
        ):
            assert key not in request_env
        assert request_env["ALLOWED_FLAG"] == "yes"
        assert seen_envs
        for env in seen_envs:
            for key in (
                "RUNPOD_API_KEY",
                "HF_TOKEN",
                "GIT_DIR",
                "GIT_AUTHOR_NAME",
                "MY_TEST_SECRET",
                "KEV_TOKEN",
            ):
                assert key not in env
    finally:
        store.close()


def test_local_repo_runner_rejects_reserved_extra_env(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = init_repo(repo)
    paths, store, job, attempt = make_records(
        tmp_path, repo, base_sha=sha, extra_env={"GIT_DIR": "/tmp/escape"}
    )
    try:
        executor = RecordingExecutor(
            patch=valid_patch(), verify=default_verify(), agent=default_agent()
        )
        runner = LocalRepoRunner(executor=executor)
        with pytest.raises(RunnerExecutionError):
            runner.run_attempt(AttemptRequest(job=job, attempt=attempt, paths=paths))
        assert list(paths.workspaces_dir.iterdir()) == []
    finally:
        store.close()


def test_local_repo_runner_empty_patch_is_extracted(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = init_repo(repo)
    paths, store, job, attempt = make_records(tmp_path, repo, base_sha=sha)
    try:
        executor = RecordingExecutor(patch=b"", verify=default_verify(), agent=default_agent())
        runner = LocalRepoRunner(executor=executor)
        outcome: AttemptOutcome = runner.run_attempt(
            AttemptRequest(job=job, attempt=attempt, paths=paths)
        )
        assert outcome.result.measured.patch_extracted is True
        assert outcome.result.measured.patch_bytes == 0
        assert outcome.result.measured.patch_sha256 is None
        assert outcome.patch_path is None
        assert outcome.patch_safety_passed is True
        assert list(paths.workspaces_dir.iterdir()) == []
    finally:
        store.close()


@pytest.mark.parametrize(
    "bad_env",
    [
        {"GIT_DIR": "/tmp/escape"},
        {"COMMANDINFER_X": "1"},
        {"KEV_TOKEN": "1"},
        {"RUNPOD_API_KEY": "secret"},
        {"HF_TOKEN": "secret"},
        {"MY_TEST_SECRET": "secret"},
    ],
)
def test_local_repo_runner_rejects_reserved_harness_option_env(
    tmp_path: Path, bad_env: dict[str, str]
) -> None:
    repo = tmp_path / "repo"
    sha = init_repo(repo)
    paths, store, job, attempt = make_records(
        tmp_path,
        repo,
        base_sha=sha,
        harness_options={"command": ["tool"], "env": bad_env},
        agent_harness="generic",
    )
    try:
        executor = RecordingExecutor(
            patch=valid_patch(), verify=default_verify(), agent=default_agent()
        )
        runner = LocalRepoRunner(executor=executor, extra_secret_envs=("MY_TEST_SECRET",))
        with pytest.raises(RunnerExecutionError):
            runner.run_attempt(AttemptRequest(job=job, attempt=attempt, paths=paths))
        assert executor.seen_request is None
        assert list(paths.workspaces_dir.iterdir()) == []
    finally:
        store.close()


class ReadOnlyWorkspaceExecutor:
    def __init__(self, outside: Path, *, fail_in_run_agent: bool = False) -> None:
        self.outside = outside
        self.fail_in_run_agent = fail_in_run_agent

    def run_agent(self, request: ExecutionRequest) -> AgentExecution:
        workspace = request.workspace
        nested = workspace / "ro_dir" / "nested"
        nested.mkdir(parents=True)
        nested_file = nested / "file.txt"
        nested_file.write_text("read-only\n", encoding="utf-8")
        nested_file.chmod(0o444)
        top_file = workspace / "ro_dir" / "top.txt"
        top_file.write_text("read-only too\n", encoding="utf-8")
        top_file.chmod(0o444)
        nested.chmod(0o555)
        (workspace / "ro_dir").chmod(0o555)
        (workspace / "outside_link").symlink_to(self.outside, target_is_directory=True)
        if self.fail_in_run_agent:
            raise RuntimeError("executor boom")
        return default_agent()

    def collect_patch(self, request: ExecutionRequest) -> bytes:
        del request
        return valid_patch()

    def run_verify(self, request: ExecutionRequest) -> VerifyExecution:
        del request
        return default_verify()


@pytest.mark.parametrize("fail_in_run_agent", [False, True])
def test_local_repo_runner_removes_read_only_workspace_directories_without_following_symlinks(
    tmp_path: Path, fail_in_run_agent: bool
) -> None:
    repo = tmp_path / "repo"
    sha = init_repo(repo)
    outside = tmp_path / "outside"
    outside.mkdir()
    outside.chmod(0o555)
    outside_mode = os.stat(outside).st_mode & 0o777
    paths, store, job, attempt = make_records(tmp_path, repo, base_sha=sha)
    try:
        executor = ReadOnlyWorkspaceExecutor(outside, fail_in_run_agent=fail_in_run_agent)
        runner = LocalRepoRunner(executor=executor)
        if fail_in_run_agent:
            with pytest.raises(RuntimeError, match="executor boom"):
                runner.run_attempt(AttemptRequest(job=job, attempt=attempt, paths=paths))
        else:
            outcome = runner.run_attempt(AttemptRequest(job=job, attempt=attempt, paths=paths))
            assert outcome.result.measured.exit_code == 0
        assert list(paths.workspaces_dir.iterdir()) == []
        assert os.stat(outside).st_mode & 0o777 == outside_mode
    finally:
        store.close()


class NoSearchReadOnlyWorkspaceExecutor:
    def __init__(self, outside: Path) -> None:
        self.outside = outside

    def run_agent(self, request: ExecutionRequest) -> AgentExecution:
        workspace = request.workspace
        ro_444 = workspace / "ro_444"
        sub = ro_444 / "sub"
        sub.mkdir(parents=True)
        target = sub / "f.txt"
        target.write_text("hidden\n", encoding="utf-8")
        target.chmod(0o444)
        ro_444.chmod(0o444)
        ro_555 = workspace / "ro_555"
        ro_555.mkdir()
        (ro_555 / "outside_link").symlink_to(self.outside, target_is_directory=True)
        ro_555.chmod(0o555)
        return default_agent()

    def collect_patch(self, request: ExecutionRequest) -> bytes:
        del request
        return valid_patch()

    def run_verify(self, request: ExecutionRequest) -> VerifyExecution:
        del request
        return default_verify()


def test_local_repo_runner_removes_read_only_directory_without_search_permission(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    sha = init_repo(repo)
    outside = tmp_path / "outside"
    outside.mkdir()
    outside.chmod(0o555)
    outside_mode = os.stat(outside).st_mode & 0o777
    paths, store, job, attempt = make_records(tmp_path, repo, base_sha=sha)
    try:
        executor = NoSearchReadOnlyWorkspaceExecutor(outside)
        runner = LocalRepoRunner(executor=executor)
        outcome = runner.run_attempt(AttemptRequest(job=job, attempt=attempt, paths=paths))
        assert outcome.result.measured.exit_code == 0
        assert list(paths.workspaces_dir.iterdir()) == []
        assert os.stat(outside).st_mode & 0o777 == outside_mode
    finally:
        store.close()


class QuarantineProbeExecutor:
    def __init__(
        self,
        *,
        patch: bytes | None = None,
        extraction_error: BaseException | None = None,
        agent: AgentExecution | None = None,
    ) -> None:
        self.patch = valid_patch() if patch is None else patch
        self.extraction_error = extraction_error
        self.agent = default_agent() if agent is None else agent
        self.verify_calls: list[tuple[ExecutionRequest, tuple[Any, ...], dict[str, Any]]] = []
        self.collect_calls = 0
        self.verify_seen_patch_file: tuple[bool, bytes, int | None] | None = None

    def run_agent(self, request: ExecutionRequest) -> AgentExecution:
        del request
        return self.agent

    def collect_patch(self, request: ExecutionRequest) -> bytes:
        self.collect_calls += 1
        request_patch = request.workspace / "untrusted.patch"
        request_patch.write_bytes(self.patch)
        if self.extraction_error is not None:
            raise self.extraction_error
        return self.patch

    def run_verify(self, request: ExecutionRequest, patch: bytes) -> VerifyExecution:
        self.verify_calls.append((request, (patch,), {}))
        patch_file = (
            request.state_root
            / "jobs"
            / str(request.job.id)
            / (f"attempt-{request.attempt.attempt_no}/patch.diff")
        )
        exists = patch_file.is_file()
        content = patch_file.read_bytes() if exists else b""
        mode = stat.S_IMODE(os.stat(patch_file).st_mode) if exists else None
        self.verify_seen_patch_file = (exists, content, mode)
        return default_verify()


def test_local_repo_runner_malicious_patch_never_calls_run_verify(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = init_repo(repo)
    paths, store, job, attempt = make_records(tmp_path, repo, base_sha=sha)
    try:
        executor = QuarantineProbeExecutor(patch=unsafe_patch())
        runner = LocalRepoRunner(executor=executor)
        outcome = runner.run_attempt(AttemptRequest(job=job, attempt=attempt, paths=paths))
        assert executor.verify_calls == []
        assert outcome.result.measured.security_passed is False
        assert outcome.result.measured.verify_executed is False
        assert outcome.patch_path is None
        assert outcome.patch_safety_passed is False
        assert outcome.last_error is not None
        attempt_dir = paths.jobs_dir / str(job.id) / "attempt-1"
        assert not (attempt_dir / "patch.diff").exists()
        assert list(paths.workspaces_dir.iterdir()) == []
    finally:
        store.close()


@pytest.mark.parametrize("mode", ["none", "extraction_error", "agent_flag"])
def test_local_repo_runner_failed_extraction_records_flag_and_skips_verify(
    tmp_path: Path, mode: str
) -> None:
    repo = tmp_path / "repo"
    sha = init_repo(repo)
    paths, store, job, attempt = make_records(tmp_path, repo, base_sha=sha)
    try:
        if mode == "none":

            class NonePatchExecutor(QuarantineProbeExecutor):
                def collect_patch(self, request: ExecutionRequest) -> bytes:
                    del request
                    self.collect_calls += 1
                    return None  # type: ignore[return-value]

            executor: QuarantineProbeExecutor = NonePatchExecutor()
        elif mode == "extraction_error":
            executor = QuarantineProbeExecutor(
                extraction_error=local_repo_module.PatchExtractionError("git diff failed")
            )
        else:
            executor = QuarantineProbeExecutor(
                agent=AgentExecution(
                    exit_code=0,
                    report=AgentReport(
                        schema_version="1.0", stop_reason="completed", summary="done"
                    ),
                    stop_reason="completed",
                    inference_requests=2,
                    patch_extracted=False,
                )
            )
        runner = LocalRepoRunner(executor=executor)
        outcome = runner.run_attempt(AttemptRequest(job=job, attempt=attempt, paths=paths))
        assert executor.verify_calls == []
        measured = outcome.result.measured
        assert measured.patch_extracted is False
        assert measured.patch_bytes == 0
        assert measured.patch_sha256 is None
        assert measured.verify_executed is False
        assert outcome.patch_extracted is False
        assert outcome.patch_path is None
        assert outcome.patch_safety_passed is False
        assert outcome.last_error is not None
        attempt_dir = paths.jobs_dir / str(job.id) / "attempt-1"
        assert not (attempt_dir / "patch.diff").exists()
        if mode == "agent_flag":
            assert executor.collect_calls == 0
    finally:
        store.close()


def test_local_repo_runner_verify_receives_quarantined_patch_bytes(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = init_repo(repo)
    patch = valid_patch()
    paths, store, job, attempt = make_records(tmp_path, repo, base_sha=sha)
    try:
        executor = QuarantineProbeExecutor(patch=patch)
        runner = LocalRepoRunner(executor=executor)
        outcome = runner.run_attempt(AttemptRequest(job=job, attempt=attempt, paths=paths))
        assert len(executor.verify_calls) == 1
        request, args, kwargs = executor.verify_calls[0]
        assert kwargs == {}
        assert args == (patch,)
        assert request.workspace == paths.workspaces_dir / f"{job.id}-a1"
        assert executor.verify_seen_patch_file == (True, patch, 0o600)
        assert outcome.patch_path == f"jobs/{job.id}/attempt-1/patch.diff"
        assert outcome.patch_safety_passed is True
        assert outcome.result.measured.verify_executed is True
    finally:
        store.close()


def test_local_repo_runner_patch_quarantine_refuses_symlink_and_skips_verify(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    sha = init_repo(repo)
    paths, store, job, attempt = make_records(tmp_path, repo, base_sha=sha)
    try:
        attempt_dir = paths.jobs_dir / str(job.id) / "attempt-1"
        attempt_dir.mkdir(parents=True, mode=0o700)
        outside = tmp_path / "outside-patch.diff"
        outside.write_bytes(b"leave me alone\n")
        (attempt_dir / "patch.diff").symlink_to(outside)
        executor = QuarantineProbeExecutor(patch=valid_patch())
        runner = LocalRepoRunner(executor=executor)
        outcome = runner.run_attempt(AttemptRequest(job=job, attempt=attempt, paths=paths))
        assert executor.verify_calls == []
        assert outcome.patch_safety_passed is False
        assert outcome.patch_path is None
        assert outcome.result.measured.verify_executed is False
        assert outside.read_bytes() == b"leave me alone\n"
    finally:
        store.close()


def test_local_repo_runner_can_pass_container_paths_to_adapter(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = init_repo(repo)
    paths, store, job, attempt = make_records(tmp_path, repo, base_sha=sha)
    try:
        executor = QuarantineProbeExecutor(patch=valid_patch())
        runner = LocalRepoRunner(executor=executor, container_paths=True)
        outcome = runner.run_attempt(AttemptRequest(job=job, attempt=attempt, paths=paths))
        assert outcome.patch_safety_passed is True
        request = executor.verify_calls[0][0]
        invocation = request.invocation
        assert invocation.argv[invocation.argv.index("--cwd") + 1] == "/workspace"
        assert invocation.env["COMMANDAGENT_EVAL_EVENTS"] == "/out/events.jsonl"
        assert request.adapter_workdir == "/workspace"
        assert request.adapter_events_path == "/out/events.jsonl"
        assert request.workspace.parent == paths.workspaces_dir
    finally:
        store.close()


@pytest.mark.parametrize("cleanup_error", [None, RuntimeError("cleanup failed")])
def test_local_repo_runner_releases_containers_before_removing_the_workspace(
    tmp_path: Path, cleanup_error: Exception | None
) -> None:
    repo = tmp_path / "repo"
    base_sha = init_repo(repo)
    events: list[tuple[int, int, bool]] = []

    class CleanupExecutor(RecordingExecutor):
        def cleanup_attempt(self, request: Any) -> None:
            events.append(
                (request.job.id, request.attempt.attempt_no, Path(request.workspace).is_dir())
            )
            if cleanup_error is not None:
                raise cleanup_error

    paths, store, job, attempt = make_records(tmp_path, repo, base_sha=base_sha)
    store.close()
    runner = LocalRepoRunner(
        CleanupExecutor(patch=b"", verify=default_verify(), agent=default_agent())
    )
    prepared = runner.prepare(AttemptRequest(job=job, attempt=attempt, paths=paths))
    runner.cleanup(prepared)
    assert events == [(job.id, attempt.attempt_no, True)]
    assert not prepared.workspace.exists()
