"""Tests for LocalRepoRunner defaults, atomic artifacts and apply safety (Issues #90/#92)."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from commandinfer import cli
from commandinfer.contracts.agent_result import RESULT_SCHEMA_VERSION, AgentReport
from commandinfer.jobqueue.lock import resolve_queue_paths
from commandinfer.jobqueue.store import SqliteQueueStore, utc_now
from commandinfer.runners.base import (
    AgentExecution,
    AttemptRequest,
    ExecutionRequest,
    PatchExtractionError,
    VerifyExecution,
)
from commandinfer.runners.docker_base import (
    DockerAttemptExecutor,
    DockerIsolationConfig,
)
from commandinfer.runners.local_repo import LocalRepoRunner

DEST_URL = "http://127.0.0.1:8000"


def _git_env() -> dict[str, str]:
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("GIT_"):
            env.pop(key, None)
    return env


def run_git(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
        env=_git_env(),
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


def write_destinations(config_dir: Path) -> None:
    payload = {
        "version": 1,
        "destinations": {
            "local-inference": {
                "url": DEST_URL,
                "kind": "inference",
                "locality": "local",
                "owner": "admin",
                "route": "direct",
                "admin_verified_local": True,
            }
        },
    }
    (config_dir / "destinations.yaml").write_text(json.dumps(payload), encoding="utf-8")


def make_records(
    tmp_path: Path,
    repo: Path,
    *,
    base_sha: str,
    verify_cmd: str | None = "true",
) -> tuple[Any, SqliteQueueStore, Any, Any]:
    paths = resolve_queue_paths(tmp_path / "queue.db")
    store = SqliteQueueStore(paths.db_path)
    job_id = store.create_job(
        target_mode="repo",
        repo_path=str(repo),
        base_ref="HEAD",
        base_sha=base_sha,
        prompt="fix the bug",
        verify_cmd=verify_cmd,
        agent_harness="commandagent",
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


def default_report() -> AgentReport:
    return AgentReport(schema_version=RESULT_SCHEMA_VERSION, stop_reason="completed", summary="ok")


def reporting_execution() -> AgentExecution:
    return AgentExecution(
        exit_code=0,
        report=default_report(),
        stop_reason="completed",
        inference_requests=1,
        agent_executed_after_last_edit=True,
        logs="agent log\n",
    )


class StaticExecutor:
    def __init__(
        self,
        *,
        patch: bytes | None = None,
        extraction_error: BaseException | None = None,
        verify: VerifyExecution | None = None,
    ) -> None:
        self.patch = valid_patch() if patch is None else patch
        self.extraction_error = extraction_error
        self.verify = (
            verify
            if verify is not None
            else VerifyExecution(
                verify_executed=True,
                verify_passed=True,
                verify_exit_code=0,
                logs="verify log\n",
            )
        )
        self.run_verify_calls = 0
        self.seen_workspace: Path | None = None
        self.seen_result: dict[str, Any] | None = None

    def run_agent(self, request: ExecutionRequest) -> AgentExecution:
        self.seen_workspace = request.workspace
        (request.workspace / "result.json").write_text(
            json.dumps(
                {
                    "schema_version": "1.0",
                    "stop_reason": "completed",
                    "summary": "self-reported",
                    "trusted": {"exit_code": 0, "security_passed": True},
                }
            ),
            encoding="utf-8",
        )
        return reporting_execution()

    def collect_patch(self, request: ExecutionRequest) -> bytes:
        del request
        if self.extraction_error is not None:
            raise self.extraction_error
        return self.patch

    def run_verify(self, request: ExecutionRequest, patch: bytes) -> VerifyExecution:
        del request, patch
        self.run_verify_calls += 1
        return self.verify


def test_local_repo_runner_atomic_patch_write_does_not_write_through_hard_link(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    sha = init_repo(repo)
    paths, store, job, attempt = make_records(tmp_path, repo, base_sha=sha)
    try:
        attempt_dir = paths.jobs_dir / str(job.id) / "attempt-1"
        attempt_dir.mkdir(parents=True, mode=0o700)
        outside = tmp_path / "outside-patch.diff"
        outside.write_bytes(b"outside content\n")
        os.link(outside, attempt_dir / "patch.diff")
        executor = StaticExecutor(patch=valid_patch())
        runner = LocalRepoRunner(executor=executor)
        outcome = runner.run_attempt(AttemptRequest(job=job, attempt=attempt, paths=paths))
        assert outcome.patch_safety_passed is True
        assert outcome.patch_path == f"jobs/{job.id}/attempt-1/patch.diff"
        patch_path = paths.state_root / outcome.patch_path
        assert patch_path.read_bytes() == valid_patch()
        assert outside.read_bytes() == b"outside content\n"
        assert os.stat(outside).st_ino != os.stat(patch_path).st_ino
    finally:
        store.close()


def test_local_repo_runner_verify_inspects_patch_before_calling_executor(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = init_repo(repo)
    paths, store, job, attempt = make_records(tmp_path, repo, base_sha=sha)
    unsafe = (
        "diff --git a/link b/link\n"
        "new file mode 120000\n"
        "--- /dev/null\n"
        "+++ b/link\n"
        "@@ -0,0 +1 @@\n"
        "+target\n"
    ).encode("utf-8")
    try:
        executor = StaticExecutor()
        runner = LocalRepoRunner(executor=executor)
        prepared = runner.prepare(AttemptRequest(job=job, attempt=attempt, paths=paths))
        try:
            verify = runner.verify(prepared, reporting_execution(), unsafe)
        finally:
            runner.cleanup(prepared)
        assert verify.verify_start_failed is True
        assert verify.verify_executed is None
        assert verify.verify_passed is None
        assert executor.run_verify_calls == 0
    finally:
        store.close()


def test_local_repo_runner_default_is_docker_backed_and_propagates_secrets(tmp_path: Path) -> None:
    class FakeProxy:
        def __init__(self) -> None:
            self.secret_updates: list[tuple[str, ...]] = []

        def add_extra_secret_envs(self, names: Any) -> None:
            self.secret_updates.append(tuple(names))

    runner = LocalRepoRunner()
    assert isinstance(runner.executor, DockerAttemptExecutor)
    assert runner.requires_docker is True
    assert runner.is_available() is False
    proxy = FakeProxy()
    runner.configure_docker(
        proxy,
        docker_config=DockerIsolationConfig(docker_bin="docker"),
        task_image="test-image:tag",
    )
    assert runner.is_available() is True
    assert isinstance(runner.executor, DockerAttemptExecutor)
    assert runner.executor.proxy_session is proxy
    assert runner.executor.config.default_task_image == "test-image:tag"
    runner.add_extra_secret_envs(["NEW_SECRET"])
    assert "NEW_SECRET" in proxy.secret_updates[-1]


def test_local_repo_runner_propagates_secrets_and_cleans_executor_on_interrupt(
    tmp_path: Path,
) -> None:
    class InterruptExecutor(StaticExecutor):
        def __init__(self) -> None:
            super().__init__()
            self.extra_secrets: list[tuple[str, ...]] = []
            self.cleaned: list[ExecutionRequest | None] = []

        def add_extra_secret_envs(self, names: Any) -> None:
            self.extra_secrets.append(tuple(names))

        def cleanup_attempt(self, request: ExecutionRequest | None) -> None:
            self.cleaned.append(request)

    repo = tmp_path / "repo"
    sha = init_repo(repo)
    paths, store, job, attempt = make_records(tmp_path, repo, base_sha=sha)
    try:
        executor = InterruptExecutor()
        runner = LocalRepoRunner(executor=executor)
        runner.add_extra_secret_envs(["A_SECRET", "B_SECRET"])
        assert executor.extra_secrets == [("A_SECRET", "B_SECRET")]

        def interrupt(prepared: Any, edit: Any) -> Any:
            del prepared, edit
            raise KeyboardInterrupt

        runner._collect_patch_for_attempt = interrupt  # type: ignore[method-assign]
        with pytest.raises(KeyboardInterrupt):
            runner.run_attempt(AttemptRequest(job=job, attempt=attempt, paths=paths))
        assert len(executor.cleaned) == 1
        assert list(paths.workspaces_dir.iterdir()) == []
    finally:
        store.close()


@pytest.mark.parametrize(
    "case",
    [
        "extraction_failure",
        "parent_path",
        "git_path",
        "binary",
        "symlink_mode",
        "change_before_apply",
    ],
)
def test_local_repo_runner_and_queue_apply_force_rejects_unsafe_attempt(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    case: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    write_destinations(isolate_commandinfer_config_dir)
    repo = tmp_path / "repo"
    base_sha = init_repo(repo)
    paths, store, job, attempt = make_records(tmp_path, repo, base_sha=base_sha)
    db = paths.db_path
    try:
        extraction_error = None
        if case == "extraction_failure":
            extraction_error = PatchExtractionError("git diff failed")
            executor = StaticExecutor(extraction_error=extraction_error)
        elif case == "parent_path":
            executor = StaticExecutor(
                patch=(
                    b"diff --git a/../evil b/../evil\n"
                    b"--- a/../evil\n+++ b/../evil\n@@ -1 +1 @@\n-a\n+b\n"
                )
            )
        elif case == "git_path":
            executor = StaticExecutor(
                patch=(
                    b"diff --git a/.git/config b/.git/config\n"
                    b"--- a/.git/config\n+++ b/.git/config\n"
                    b"@@ -1 +1 @@\n-a\n+b\n"
                )
            )
        elif case == "binary":
            executor = StaticExecutor(patch=b"diff --git a/x b/x\nGIT binary patch\nliteral 4\n")
        elif case == "symlink_mode":
            executor = StaticExecutor(
                patch=(
                    b"diff --git a/x b/x\nnew file mode 120000\n--- /dev/null\n"
                    b"+++ b/x\n@@ -0,0 +1 @@\n+target\n"
                )
            )
        else:
            executor = StaticExecutor(patch=valid_patch())
        runner = LocalRepoRunner(executor=executor)
        outcome = runner.run_attempt(AttemptRequest(job=job, attempt=attempt, paths=paths))
        store.complete_attempt(
            job.id,
            attempt.attempt_no,
            target_status="failed",
            drain_id=attempt.drain_id,
            attempt_status="failed",
            result=outcome.result,
            result_path=outcome.result_path,
            patch_path=outcome.patch_path,
            last_error=outcome.last_error,
        )
        if case == "change_before_apply":
            assert outcome.patch_path is not None
            patch_file = paths.state_root / outcome.patch_path
            patch_file.write_bytes(
                b"diff --git a/README.md b/README.md\n"
                b"--- a/README.md\n+++ b/README.md\n@@ -1 +1 @@\n"
                b"-hello\n+tampered before apply\n"
            )
        rc = cli.main(
            [
                "queue",
                "apply",
                str(job.id),
                "--db",
                str(db),
                "--force",
                "--create-branch",
                "evil-apply",
            ]
        )
        assert rc == 2
        capsys.readouterr()
        assert run_git(repo, "status", "--porcelain").stdout == ""
        assert run_git(repo, "rev-parse", "HEAD").stdout.strip() == base_sha
        assert (repo / "README.md").read_text(encoding="utf-8") == "hello\n"
        branch = subprocess.run(
            ["git", "rev-parse", "--verify", "refs/heads/evil-apply"],
            cwd=str(repo),
            capture_output=True,
            text=True,
            check=False,
            env=_git_env(),
        )
        assert branch.returncode != 0
    finally:
        store.close()
