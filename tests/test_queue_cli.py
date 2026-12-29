"""Vertical CLI tests for ``commandinfer queue`` (Issue #51)."""

from __future__ import annotations

import hashlib
import inspect
import io
import json
import os
import re
import signal
import subprocess
import sys
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from commandinfer import cli
from commandinfer.contracts.agent_result import (
    RESULT_SCHEMA_VERSION,
    AgentReport,
    MeasuredOutcome,
    build_result,
)
from commandinfer.jobqueue import cli as jobqueue_cli
from commandinfer.jobqueue.apply import inspect_patch_bytes
from commandinfer.jobqueue.lock import QueueLock, resolve_queue_paths
from commandinfer.jobqueue.store import SqliteQueueStore, utc_now
from commandinfer.providers.base import (
    ComputeProvider,
    InstanceInfo,
    InstanceStatus,
    ProviderCapabilities,
)
from commandinfer.providers.registry import register_provider, unregister_provider
from commandinfer.runners.base import (
    AgentExecution,
    AttemptOutcome,
    AttemptRequest,
    ExecutionRequest,
    VerifyExecution,
)
from commandinfer.runners.docker_base import AttemptInterruptedError
from commandinfer.runners.local_repo import LocalRepoRunner

DEST_URL = "http://127.0.0.1:8000"


def _test_git_env() -> dict[str, str]:
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("GIT_"):
            env.pop(key, None)
    return env


def run_git(cwd: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
        env=_test_git_env(),
    )
    if check and completed.returncode != 0:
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


def queue_patch() -> bytes:
    return (
        "diff --git a/tests/test_old.py b/tests/test_old.py\n"
        "deleted file mode 100644\n"
        "--- a/tests/test_old.py\n"
        "+++ /dev/null\n"
        "@@ -1,2 +0,0 @@\n"
        "-def test_old():\n"
        "-    pass\n"
        "diff --git a/README.md b/README.md\n"
        "--- a/README.md\n"
        "+++ b/README.md\n"
        "@@ -1 +1 @@\n"
        "-hello\n"
        "+hello queue\n"
    ).encode("utf-8")


def write_destinations(
    config_dir: Path,
    *,
    url: str = DEST_URL,
    destination_id: str = "local-inference",
    extra: dict[str, Any] | None = None,
) -> Path:
    payload: dict[str, Any] = {
        "version": 1,
        "destinations": {
            destination_id: {
                "url": url,
                "kind": "inference",
                "locality": "local",
                "owner": "admin",
                "route": "direct",
                "admin_verified_local": True,
            }
        },
    }
    if extra:
        payload["destinations"].update(extra)
    path = config_dir / "destinations.yaml"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class FakeEndpointProvider(ComputeProvider):
    name = "endpoint"
    capabilities = ProviderCapabilities(
        billing=False,
        watchdog=False,
        volumes=False,
        managed_lifecycle=False,
        default_concurrency=4,
        secret_env=(),
    )

    def __init__(self, endpoint_url: str = DEST_URL, *, secret_envs: tuple[str, ...] = ()) -> None:
        normalized = endpoint_url.rstrip("/")
        if not normalized.endswith("/v1"):
            normalized += "/v1"
        self._endpoint_url = normalized
        self._secret_envs = tuple(secret_envs)
        self.provision_calls: list[tuple[Any, ...]] = []
        self.ready_calls: list[tuple[Any, ...]] = []
        self.terminate_calls: list[str] = []

    def secret_env_names(self) -> tuple[str, ...]:
        return self._secret_envs

    def provision(
        self,
        gpu_type: str,
        model_config: str,
        volume_id: str | None = None,
        vllm_overrides: dict[str, Any] | None = None,
    ) -> InstanceInfo:
        del vllm_overrides
        self.provision_calls.append((gpu_type, model_config, volume_id))
        return InstanceInfo(
            instance_id="endpoint",
            endpoint_url=self._endpoint_url,
            provider="endpoint",
            gpu_type=gpu_type,
            model_config=model_config or "test-model",
            hourly_cost_usd=0.0,
            volume_id=volume_id,
            api_key=None,
            status=InstanceStatus.STARTING,
        )

    def wait_until_ready(self, instance_id: str, timeout: int = 180) -> str:
        self.ready_calls.append((instance_id, timeout))
        return self._endpoint_url

    def get_cost_estimate(self, instance_id: str) -> float:
        del instance_id
        return 0.0

    def terminate(self, instance_id: str) -> None:
        self.terminate_calls.append(instance_id)


class FakeJobRunner:
    """A mock JobRunner that writes deterministic artifacts for each attempt."""

    runner_name = "fake_runner"
    target_modes = frozenset({"repo"})

    def __init__(self, *, available: bool = True) -> None:
        self.available = available
        self.calls: list[tuple[int, int, str]] = []

    def is_available(self) -> bool:
        return self.available

    def prepare(self, request: AttemptRequest) -> Any:
        raise NotImplementedError

    def edit(self, prepared: Any) -> AgentExecution:
        raise NotImplementedError

    def collect_candidates(self, prepared: Any) -> bytes:
        raise NotImplementedError

    def verify(self, prepared: Any, edit: AgentExecution) -> VerifyExecution:
        raise NotImplementedError

    def collect_verify(
        self,
        prepared: Any,
        edit: AgentExecution,
        patch: bytes,
        verify: VerifyExecution,
    ) -> AttemptOutcome:
        raise NotImplementedError

    def cleanup(self, prepared: Any) -> None:
        raise NotImplementedError

    def run_attempt(self, request: AttemptRequest) -> AttemptOutcome:
        job = request.job
        attempt = request.attempt
        self.calls.append((job.id, attempt.attempt_no, job.prompt))
        prompt = job.prompt
        if "empty" in prompt:
            mode = "empty"
        elif "review" in prompt:
            mode = "review"
        elif "retryme" in prompt:
            mode = "fail" if attempt.attempt_no == 1 else "verified"
        elif "fail" in prompt:
            mode = "fail"
        else:
            mode = "verified"

        patch = b"" if mode == "empty" else queue_patch()
        attempt_dir = (
            request.paths.state_root / "jobs" / str(job.id) / f"attempt-{attempt.attempt_no}"
        )
        attempt_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(attempt_dir, 0o700)
        patch_path: Path | None = None
        patch_sha: str | None = None
        if patch:
            inspected = inspect_patch_bytes(patch)
            patch_sha = inspected.sha256
            patch_path = attempt_dir / "patch.diff"
            patch_path.write_bytes(patch)
        if mode == "verified":
            verify_executed: bool | None = True
            verify_passed: bool | None = True
            verify_exit_code: int | None = 0
            last_error = None
            verify_log = f"verify ok for job {job.id} attempt {attempt.attempt_no}\n"
        elif mode == "review":
            verify_executed = False
            verify_passed = None
            verify_exit_code = None
            last_error = None
            verify_log = ""
        elif mode == "fail":
            verify_executed = True
            verify_passed = False
            verify_exit_code = 1
            last_error = "independent verify failed with exit code 1"
            verify_log = f"verify failed for job {job.id} attempt {attempt.attempt_no}\n"
        else:
            verify_executed = None
            verify_passed = None
            verify_exit_code = None
            last_error = None
            verify_log = ""
        measured = MeasuredOutcome(
            exit_code=0,
            patch_extracted=True,
            patch_bytes=len(patch),
            patch_sha256=patch_sha,
            verify_executed=verify_executed,
            verify_passed=verify_passed,
            verify_exit_code=verify_exit_code,
            security_passed=True,
            security_violations=(),
            inference_requests=1,
            agent_executed_after_last_edit=True,
        )
        report = AgentReport(
            schema_version=RESULT_SCHEMA_VERSION,
            stop_reason="completed",
            summary=f"fake {mode}",
        )
        result = build_result(report, measured)
        result_path = attempt_dir / "result.json"
        result_path.write_text(result.to_json(), encoding="utf-8")
        (attempt_dir / "agent.log").write_text(
            f"agent log for job {job.id} attempt {attempt.attempt_no}\n", encoding="utf-8"
        )
        (attempt_dir / "verify.log").write_text(verify_log, encoding="utf-8")
        return AttemptOutcome(
            result=result,
            result_path=result_path.relative_to(request.paths.state_root).as_posix(),
            patch_path=(
                patch_path.relative_to(request.paths.state_root).as_posix()
                if patch_path is not None
                else None
            ),
            patch_sha256=patch_sha,
            patch_bytes=len(patch),
            patch_safety_passed=True,
            last_error=last_error,
        )


class FakeLocalExecutor:
    """AttemptExecutor fixture for LocalRepoRunner through the CLI."""

    def __init__(self) -> None:
        self.requests: list[ExecutionRequest] = []

    def run_agent(self, request: ExecutionRequest) -> AgentExecution:
        assert request.workspace.is_dir()
        self.requests.append(request)
        return AgentExecution(
            exit_code=0,
            report=AgentReport(
                schema_version=RESULT_SCHEMA_VERSION,
                stop_reason="completed",
                summary="executor done",
            ),
            stop_reason="completed",
            inference_requests=4,
            agent_executed_after_last_edit=True,
            logs="local executor agent log\n",
        )

    def collect_patch(self, request: ExecutionRequest) -> bytes:
        del request
        return queue_patch()

    def run_verify(self, request: ExecutionRequest) -> VerifyExecution:
        del request
        return VerifyExecution(
            verify_executed=True,
            verify_passed=True,
            verify_exit_code=0,
            logs="local executor verify log\n",
        )


def run_queue(
    args: Sequence[str],
    *,
    runner_factory: Any = None,
    provider_factory: Any = None,
) -> int:
    return cli.main(
        ["queue", *args],
        runner_factory=runner_factory,
        provider_factory=provider_factory,
    )


def drain_args(db: Path, *, destination_id: str | None = None) -> list[str]:
    args = [
        "drain",
        "--db",
        str(db),
        "--provider",
        "endpoint",
        "--endpoint-url",
        DEST_URL,
        "--served-model-name",
        "test-model",
    ]
    if destination_id is not None:
        args += ["--destination-id", destination_id]
    return args


def job_ids_from_stdout(text: str, prefix: str) -> list[int]:
    return [int(value) for value in re.findall(rf"{re.escape(prefix)} (\d+)", text)]


def jobs_by_id(db: Path) -> dict[int, Any]:
    paths = resolve_queue_paths(db)
    with SqliteQueueStore(paths.db_path) as store:
        return {job.id: job for job in store.list_jobs()}


def test_queue_cli_full_flow_and_other_cwd(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "repo"
    base_sha = init_repo(repo)
    db = tmp_path / "queue.db"
    write_destinations(isolate_commandinfer_config_dir)
    work_cwd = tmp_path / "elsewhere"
    work_cwd.mkdir()
    monkeypatch.chdir(work_cwd)

    rc = run_queue(
        [
            "add",
            "--db",
            str(db),
            "--repo",
            str(repo),
            "--prompt",
            "verified job\nwith newline & $(echo nope) ; `x`",
            "--verify-cmd",
            "pytest -q",
            "--tag",
            "flow",
            "--env",
            "FOO=bar",
            "--harness-option",
            "preset=custom-preset",
            "--harness-option",
            "execution_mode=plan-run",
            "--max-iterations",
            "5",
            "--priority",
            "5",
        ]
    )
    assert rc == 0
    verified_id = job_ids_from_stdout(capsys.readouterr().out, "Added job")[0]

    monkeypatch.setattr(sys, "stdin", io.StringIO("review prompt\nwith 'quotes' and $HOME\n"))
    rc = run_queue(
        [
            "add",
            "--db",
            str(db),
            "--repo",
            str(repo),
            "--prompt-stdin",
            "--tag",
            "review",
        ]
    )
    assert rc == 0
    review_id = job_ids_from_stdout(capsys.readouterr().out, "Added job")[0]

    import_path = tmp_path / "tasks.jsonl"
    import_lines = [
        {
            "repo": str(repo),
            "prompt": "fail job",
            "verify_cmd": "pytest -q",
            "tags": ["imported"],
            "priority": 1,
            "max_attempts": 2,
            "timeout": 30,
            "env": {"IMPORTED_ENV": "1"},
        },
        {"repo": str(repo), "prompt": "retryme job", "verify_cmd": "pytest -q"},
    ]
    import_path.write_text(
        "\n".join(json.dumps(line) for line in import_lines) + "\n", encoding="utf-8"
    )
    rc = run_queue(["import", "--db", str(db), str(import_path)])
    assert rc == 0
    assert "Imported jobs" in capsys.readouterr().out

    jobs = jobs_by_id(db)
    assert len(jobs) == 4
    verified = jobs[verified_id]
    assert verified.prompt == "verified job\nwith newline & $(echo nope) ; `x`"
    assert verified.repo_path == str(repo.resolve())
    assert verified.base_ref == "HEAD"
    assert verified.base_sha == base_sha
    assert verified.verify_cmd == "pytest -q"
    assert json.loads(verified.tags_json or "[]") == ["flow"]
    assert json.loads(verified.extra_env_json or "{}") == {"FOO": "bar"}
    options = json.loads(verified.harness_options_json or "{}")
    assert options["preset"] == "custom-preset"
    assert options["execution_mode"] == "plan-run"
    assert verified.max_iterations == 5
    assert verified.priority == 5
    assert verified.data_policy == "local_only"
    assert verified.agent_harness == "commandagent"
    assert jobs[review_id].prompt == "review prompt\nwith 'quotes' and $HOME\n"
    fail_id = next(job_id for job_id, job in jobs.items() if job.prompt == "fail job")
    retry_id = next(job_id for job_id, job in jobs.items() if job.prompt == "retryme job")
    assert json.loads(jobs[fail_id].extra_env_json or "{}") == {"IMPORTED_ENV": "1"}
    assert jobs[fail_id].timeout_seconds == 30
    assert json.loads(jobs[fail_id].tags_json or "[]") == ["imported"]

    rc = run_queue(["status", "--db", str(db), "--json"])
    assert rc == 0
    status = json.loads(capsys.readouterr().out)
    paths = resolve_queue_paths(db)
    assert status["db_path"] == str(paths.db_path)
    assert status["state_root"] == str(paths.state_root)
    assert status["total_jobs"] == 4
    assert status["jobs_by_status"]["queued"] == 4
    assert status["drains"] == []

    rc = run_queue(["list", "--db", str(db), "--status", "queued", "--tag", "flow", "--json"])
    assert rc == 0
    listed = json.loads(capsys.readouterr().out)
    assert [item["id"] for item in listed] == [verified_id]
    rc = run_queue(["list", "--db", str(db)])
    assert rc == 0
    assert "queued" in capsys.readouterr().out

    # Lock conflict is rejected with exit code 3 before any provider/runner call.
    lock = QueueLock(resolve_queue_paths(db))
    lock.acquire()
    try:
        provider = FakeEndpointProvider()
        runner = FakeJobRunner()
        rc = run_queue(
            drain_args(db),
            runner_factory=lambda mode: runner,
            provider_factory=lambda **_: provider,
        )
        assert rc == 3
        assert provider.provision_calls == []
        assert provider.ready_calls == []
        assert runner.calls == []
        assert all(job.attempt_count == 0 for job in jobs_by_id(db).values())
    finally:
        lock.release()

    # Unconnected runner is rejected before claim with exit code 2 and zero provider calls.
    provider = FakeEndpointProvider()
    rc = run_queue(
        drain_args(db),
        runner_factory=lambda mode: FakeJobRunner(available=False),
        provider_factory=lambda **_: provider,
    )
    assert rc == 2
    assert provider.provision_calls == []
    assert provider.ready_calls == []
    assert all(job.attempt_count == 0 for job in jobs_by_id(db).values())
    assert list(paths.workspaces_dir.iterdir()) == []

    # Full drain with mock endpoint provider and mock JobRunner.
    provider = FakeEndpointProvider()
    runner = FakeJobRunner()
    rc = run_queue(
        drain_args(db),
        runner_factory=lambda mode: runner,
        provider_factory=lambda **_: provider,
    )
    assert rc == 1
    assert len(provider.provision_calls) == 1
    assert len(provider.ready_calls) == 1
    out = capsys.readouterr().out
    assert "processed=4" in out and "failed=2" in out
    jobs = jobs_by_id(db)
    assert jobs[verified_id].status == "verified_ready"
    assert jobs[review_id].status == "review_ready"
    assert jobs[fail_id].status == "failed"
    assert jobs[retry_id].status == "failed"
    assert all(job.attempt_count == 1 for job in jobs.values())
    assert len(runner.calls) == 4
    with SqliteQueueStore(paths.db_path) as store:
        attempts = store.list_attempts(verified_id)
        assert len(attempts) == 1
        attempt = attempts[0]
        assert attempt.status == "succeeded"
        assert attempt.verify_executed == 1
        assert attempt.verify_passed == 1
        assert attempt.verify_exit_code == 0
        assert json.loads(attempt.destination_ids_json or "[]") == ["local-inference"]
        assert attempt.result_path == f"jobs/{verified_id}/attempt-1/result.json"
        assert attempt.patch_path == f"jobs/{verified_id}/attempt-1/patch.diff"
        assert store.get_attempt(fail_id, 1).status == "failed"
        drains = store.list_drain_runs()
        assert len(drains) == 1
        assert drains[0].provider_name == "endpoint"
        assert drains[0].status == "failed"
        assert json.loads(drains[0].summary_json or "{}")["processed"] == 4

    # show --diff/--verify-log/--result/--logs/--json reads the same artifacts.
    rc = run_queue(
        [
            "show",
            str(verified_id),
            "--db",
            str(db),
            "--diff",
            "--verify-log",
            "--result",
            "--logs",
            "--json",
        ]
    )
    assert rc == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["job"]["id"] == verified_id
    assert "README.md" in shown["changed_files"]
    assert "tests/test_old.py" in shown["changed_files"]
    assert shown["test_deletions"] == ["tests/test_old.py"]
    assert shown["verify"]["cmd"] == "pytest -q"
    assert bool(shown["verify"]["executed"]) is True
    assert bool(shown["verify"]["passed"]) is True
    assert shown["verify"]["exit_code"] == 0
    assert shown["hashes"]["patch_sha256"] == hashlib.sha256(queue_patch()).hexdigest()
    assert shown["hashes"]["patch_bytes"] == len(queue_patch())
    assert "-hello" in shown["diff"] and "+hello queue" in shown["diff"]
    assert "verify ok for job" in shown["verify_log"]
    assert shown["result"]["schema_version"] == "1.0"
    assert shown["result"]["trusted"]["exit_code"] == 0
    assert "agent log for job" in shown["logs"]["agent"]
    assert "verify ok for job" in shown["logs"]["verify"]

    rc = run_queue(
        ["show", str(verified_id), "--db", str(db), "--diff", "--verify-log", "--result"]
    )
    assert rc == 0
    human = capsys.readouterr().out
    assert "test_deletions: tests/test_old.py" in human
    assert "--- diff ---" in human
    assert "--- verify log ---" in human
    assert "--- result ---" in human

    rc = run_queue(["logs", str(verified_id), "--db", str(db)])
    assert rc == 0
    logs_out = capsys.readouterr().out
    assert "agent log for job" in logs_out
    assert "verify ok for job" in logs_out

    # apply: verified_ready accepted; review_ready/failed require explicit flags.
    rc = run_queue(
        [
            "apply",
            str(verified_id),
            "--db",
            str(db),
            "--create-branch",
            "feature/queue-verified",
        ]
    )
    assert rc == 0
    applied_out = capsys.readouterr().out
    assert "Applied job" in applied_out
    assert run_git(repo, "show", "feature/queue-verified:README.md").stdout == "hello queue\n"
    assert (
        run_git(repo, "show", "feature/queue-verified:tests/test_old.py", check=False).returncode
        != 0
    )
    applied_job = jobs_by_id(db)[verified_id]
    assert applied_job.status == "applied"
    assert applied_job.applied_commit is not None

    rc = run_queue(
        [
            "apply",
            str(review_id),
            "--db",
            str(db),
            "--create-branch",
            "feature/should-not-exist",
        ]
    )
    assert rc == 2
    assert jobs_by_id(db)[review_id].status == "review_ready"
    assert (
        run_git(
            repo,
            "rev-parse",
            "--verify",
            "refs/heads/feature/should-not-exist",
            check=False,
        ).returncode
        != 0
    )

    worktree_review = tmp_path / "wt-review"
    rc = run_queue(
        [
            "apply",
            str(review_id),
            "--db",
            str(db),
            "--accept-unverified",
            "--worktree",
            str(worktree_review),
        ]
    )
    assert rc == 0
    assert (worktree_review / "README.md").read_text(encoding="utf-8") == "hello queue\n"
    assert not (worktree_review / "tests" / "test_old.py").exists()
    assert jobs_by_id(db)[review_id].status == "applied"
    assert jobs_by_id(db)[review_id].applied_commit is None

    rc = run_queue(
        [
            "apply",
            str(fail_id),
            "--db",
            str(db),
            "--create-branch",
            "feature/fail-noforce",
        ]
    )
    assert rc == 2
    assert jobs_by_id(db)[fail_id].status == "failed"
    worktree_fail = tmp_path / "wt-failed"
    rc = run_queue(
        [
            "apply",
            str(fail_id),
            "--db",
            str(db),
            "--force",
            "--worktree",
            str(worktree_fail),
        ]
    )
    assert rc == 0
    assert (worktree_fail / "README.md").read_text(encoding="utf-8") == "hello queue\n"
    assert jobs_by_id(db)[fail_id].status == "applied"

    # apply target validation: none or multiple is rejected (exit 2).
    rc = run_queue(["apply", str(verified_id), "--db", str(db)])
    assert rc == 2
    rc = run_queue(
        [
            "apply",
            str(verified_id),
            "--db",
            str(db),
            "--in-place",
            "--create-branch",
            "feature/conflict",
        ]
    )
    assert rc == 2

    # cancel a queued job; cancel is rejected from a non-cancellable state.
    rc = run_queue(
        [
            "add",
            "--db",
            str(db),
            "--repo",
            str(repo),
            "--prompt",
            "cancel me",
        ]
    )
    assert rc == 0
    cancel_id = job_ids_from_stdout(capsys.readouterr().out, "Added job")[0]
    rc = run_queue(["cancel", str(cancel_id), "--db", str(db)])
    assert rc == 0
    assert jobs_by_id(db)[cancel_id].status == "cancelled"
    rc = run_queue(["cancel", str(cancel_id), "--db", str(db)])
    assert rc == 2

    # in-place on a separate repository leaves HEAD unchanged but edits its working tree.
    repo_inplace = tmp_path / "repo-inplace"
    inplace_sha = init_repo(repo_inplace)
    rc = run_queue(
        [
            "add",
            "--db",
            str(db),
            "--repo",
            str(repo_inplace),
            "--prompt",
            "verified inplace",
            "--verify-cmd",
            "pytest -q",
        ]
    )
    assert rc == 0
    inplace_id = job_ids_from_stdout(capsys.readouterr().out, "Added job")[0]
    provider = FakeEndpointProvider()
    runner = FakeJobRunner()
    rc = run_queue(
        drain_args(db),
        runner_factory=lambda mode: runner,
        provider_factory=lambda **_: provider,
    )
    assert rc == 0
    assert jobs_by_id(db)[inplace_id].status == "verified_ready"
    rc = run_queue(["apply", str(inplace_id), "--db", str(db), "--in-place"])
    assert rc == 0
    assert (repo_inplace / "README.md").read_text(encoding="utf-8") == "hello queue\n"
    assert not (repo_inplace / "tests" / "test_old.py").exists()
    assert run_git(repo_inplace, "rev-parse", "HEAD").stdout.strip() == inplace_sha
    assert jobs_by_id(db)[inplace_id].status == "applied"

    rc = run_queue(["retry", str(retry_id), "--db", str(db), "--extra-attempts", "2"])
    assert rc == 0
    retried = jobs_by_id(db)[retry_id]
    assert retried.status == "queued"
    assert retried.max_attempts == 3
    assert retried.attempt_count == 1

    provider = FakeEndpointProvider()
    runner = FakeJobRunner()
    rc = run_queue(
        drain_args(db),
        runner_factory=lambda mode: runner,
        provider_factory=lambda **_: provider,
    )
    assert rc == 0
    assert jobs_by_id(db)[retry_id].status == "verified_ready"
    assert jobs_by_id(db)[retry_id].attempt_count == 2
    assert len(runner.calls) == 1 and runner.calls[0][:2] == (retry_id, 2)
    rc = run_queue(
        [
            "apply",
            str(retry_id),
            "--db",
            str(db),
            "--worktree",
            str(tmp_path / "wt-retry"),
        ]
    )
    assert rc == 0
    assert jobs_by_id(db)[retry_id].status == "applied"

    rc = run_queue(["retry", str(verified_id), "--db", str(db)])
    assert rc == 2

    # Every command ran from another cwd, and status/show still see the same DB/artifacts.
    capsys.readouterr()
    monkeypatch.chdir(tmp_path)
    rc = run_queue(["status", "--db", str(db), "--json"])
    assert rc == 0
    same_status = json.loads(capsys.readouterr().out)
    assert same_status["db_path"] == str(paths.db_path)
    assert same_status["total_jobs"] == 6
    rc = run_queue(["show", str(verified_id), "--db", str(db), "--json"])
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["job"]["id"] == verified_id

    # The original repository branch is untouched and still clean.
    assert run_git(repo, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip() == "main"
    assert run_git(repo, "rev-parse", "HEAD").stdout.strip() == base_sha
    assert run_git(repo, "status", "--porcelain").stdout == ""
    assert (repo / "README.md").read_text(encoding="utf-8") == "hello\n"
    assert (repo / "tests" / "test_old.py").is_file()


def test_queue_add_rejects_invalid_and_reserved_inputs(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "repo"
    init_repo(repo)
    db = tmp_path / "queue.db"
    providers_dir = isolate_commandinfer_config_dir / "providers"
    providers_dir.mkdir()
    (providers_dir / "custom.yaml").write_text(
        "kind: command\n"
        "provision: ['true']\n"
        "status: ['true']\n"
        "terminate: ['true']\n"
        "secret_env: ['CUSTOM_PROVIDER_SECRET']\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(sys, "stdin", io.StringIO("stdin prompt"))
    invalid_cases: list[list[str]] = [
        ["add", "--db", str(db), "--prompt", "p"],
        ["add", "--db", str(db), "--repo", str(repo), "--container", "ctr", "--prompt", "p"],
        ["add", "--db", str(db), "--repo", str(repo), "--prompt", "p", "--prompt-stdin"],
        ["add", "--db", str(db), "--repo", str(repo), "--prompt", "   "],
        ["add", "--db", str(db), "--repo", str(repo), "--prompt-file", str(tmp_path / "missing")],
        ["add", "--db", str(db), "--base-ref", "HEAD", "--prompt", "p"],
        ["add", "--db", str(db), "--repo", str(repo), "--prompt", "p", "--max-attempts", "0"],
        ["add", "--db", str(db), "--repo", str(repo), "--prompt", "p", "--max-iterations", "0"],
        ["add", "--db", str(db), "--repo", str(repo), "--prompt", "p", "--timeout", "0"],
        ["add", "--db", str(db), "--repo", str(repo), "--prompt", "p", "--harness", "missing"],
        [
            "add",
            "--db",
            str(db),
            "--repo",
            str(repo),
            "--prompt",
            "p",
            "--env",
            "COMMANDINFER_X=1",
        ],
        ["add", "--db", str(db), "--repo", str(repo), "--prompt", "p", "--env", "GIT_DIR=/tmp"],
        ["add", "--db", str(db), "--repo", str(repo), "--prompt", "p", "--env", "KEV_X=1"],
        [
            "add",
            "--db",
            str(db),
            "--repo",
            str(repo),
            "--prompt",
            "p",
            "--env",
            "RUNPOD_API_KEY=secret",
        ],
        ["add", "--db", str(db), "--repo", str(repo), "--prompt", "p", "--env", "HF_TOKEN=secret"],
        [
            "add",
            "--db",
            str(db),
            "--repo",
            str(repo),
            "--prompt",
            "p",
            "--env",
            "CUSTOM_PROVIDER_SECRET=secret",
        ],
        [
            "add",
            "--db",
            str(db),
            "--repo",
            str(repo),
            "--prompt",
            "p",
            "--env",
            "NOT_A_PAIR",
        ],
        [
            "add",
            "--db",
            str(db),
            "--repo",
            str(repo),
            "--prompt",
            "p",
            "--data-policy",
            "approved_endpoints",
        ],
    ]
    for args in invalid_cases:
        rc = run_queue(args)
        assert rc == 2, args
        capsys.readouterr()
    assert jobs_by_id(db) == {}

    rc = run_queue(
        [
            "add",
            "--db",
            str(db),
            "--image",
            "img:latest",
            "--prompt",
            "image job",
        ]
    )
    assert rc == 0
    capsys.readouterr()
    image_job = next(iter(jobs_by_id(db).values()))
    assert image_job.target_mode == "image"
    assert image_job.docker_image == "img:latest"


def test_queue_import_validates_all_lines_before_writing(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "repo"
    init_repo(repo)
    db = tmp_path / "queue.db"
    write_destinations(isolate_commandinfer_config_dir)
    rc = run_queue(
        [
            "add",
            "--db",
            str(db),
            "--repo",
            str(repo),
            "--prompt",
            "existing",
        ]
    )
    assert rc == 0
    capsys.readouterr()
    assert len(jobs_by_id(db)) == 1

    valid_line = {"repo": str(repo), "prompt": "would be inserted"}
    bad_lines: list[str] = [
        "{not json",
        json.dumps(["not", "an", "object"]),
        json.dumps({"repo": str(repo), "prompt": "p", "data_policy": "cloud_allowed"}),
        json.dumps({"repo": str(repo), "prompt": "p", "data_policy": "approved_endpoints"}),
        json.dumps({"repo": str(repo), "prompt": "p", "env": {"GIT_DIR": "/tmp"}}),
        json.dumps({"repo": str(repo), "prompt": "p", "env": {"RUNPOD_API_KEY": "x"}}),
        json.dumps({"id": 99, "status": "running", "repo": str(repo), "prompt": "p"}),
        json.dumps({"repo": str(repo), "prompt": "p", "provider": "runpod"}),
        json.dumps({"repo": str(repo), "prompt": "p", "mounts": [{"host": "/etc"}]}),
        json.dumps({"repo": str(repo), "prompt": "p", "result_path": "x", "patch_path": "y"}),
        json.dumps({"repo": str(repo), "prompt": "p", "prompt_file": "/etc/passwd"}),
        json.dumps({"repo": str(repo), "container": "ctr", "prompt": "p"}),
        json.dumps({"repo": str(repo), "prompt": "p", "base_ref": "missing-ref"}),
        json.dumps({"repo": str(repo), "prompt": "p", "allow_empty_patch": 1}),
        json.dumps({"repo": str(repo), "prompt": "p", "max_attempts": 0}),
    ]
    for bad in bad_lines:
        path = tmp_path / "bad.jsonl"
        path.write_text(json.dumps(valid_line) + "\n" + bad + "\n", encoding="utf-8")
        rc = run_queue(["import", "--db", str(db), str(path)])
        assert rc == 2, bad
        capsys.readouterr()
        jobs = jobs_by_id(db)
        assert len(jobs) == 1
        existing = next(iter(jobs.values()))
        assert existing.prompt == "existing"
        assert existing.attempt_count == 0
        assert existing.status == "queued"

    # A valid import adds all lines in order and preserves default local_only policy.
    path = tmp_path / "good.jsonl"
    path.write_text(
        json.dumps({"repo": str(repo), "prompt": "import one"})
        + "\n"
        + json.dumps(
            {
                "repo": str(repo),
                "prompt": "import two",
                "data_policy": "local_only",
                "allow_empty_patch": True,
                "tags": ["a", "b"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    rc = run_queue(["import", "--db", str(db), str(path)])
    assert rc == 0
    capsys.readouterr()
    jobs = jobs_by_id(db)
    assert len(jobs) == 3
    prompts = {job.prompt: job for job in jobs.values()}
    assert prompts["import one"].data_policy == "local_only"
    assert prompts["import two"].allow_empty_patch == 1
    assert json.loads(prompts["import two"].tags_json or "[]") == ["a", "b"]


def test_queue_drain_rejects_unavailable_runner_and_unsupported_providers(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "repo"
    init_repo(repo)
    db = tmp_path / "queue.db"
    write_destinations(isolate_commandinfer_config_dir)
    rc = run_queue(
        [
            "add",
            "--db",
            str(db),
            "--repo",
            str(repo),
            "--prompt",
            "verified queued",
            "--verify-cmd",
            "pytest -q",
        ]
    )
    assert rc == 0
    job_id = job_ids_from_stdout(capsys.readouterr().out, "Added job")[0]

    marker = tmp_path / "python-provider-loaded"
    python_provider = tmp_path / "provider.py"
    python_provider.write_text(
        "from pathlib import Path\n"
        f"Path({str(marker)!r}).write_text('loaded', encoding='utf-8')\n"
        "class Provider:\n"
        "    pass\n",
        encoding="utf-8",
    )
    providers_dir = isolate_commandinfer_config_dir / "providers"
    providers_dir.mkdir()
    (providers_dir / "cmd.yaml").write_text(
        "kind: command\nprovision: ['true']\nstatus: ['true']\nterminate: ['true']\n",
        encoding="utf-8",
    )

    factory_called = {"count": 0}

    def recording_provider_factory(**_: Any) -> FakeEndpointProvider:
        factory_called["count"] += 1
        return FakeEndpointProvider()

    runner = FakeJobRunner()
    base_drain = drain_args(db)
    provider_cases: list[list[str]] = [
        base_drain,
        [
            "drain",
            "--db",
            str(db),
            "--endpoint-url",
            DEST_URL,
        ],
        [
            "drain",
            "--db",
            str(db),
            "--provider",
            "runpod",
            "--endpoint-url",
            DEST_URL,
        ],
        [
            "drain",
            "--db",
            str(db),
            "--provider",
            f"{python_provider}:Provider",
            "--endpoint-url",
            DEST_URL,
        ],
        [
            "drain",
            "--db",
            str(db),
            "--provider",
            "command:cmd",
            "--endpoint-url",
            DEST_URL,
        ],
    ]
    # First case: endpoint provider without a connected runner (injected unavailable runner).
    rc = run_queue(
        provider_cases[0],
        runner_factory=lambda mode: FakeJobRunner(available=False),
        provider_factory=recording_provider_factory,
    )
    assert rc == 2
    capsys.readouterr()
    assert factory_called["count"] == 0
    # Remaining cases: omitted/runpod/python/command provider rejected before claim.
    for args in provider_cases[1:]:
        rc = run_queue(
            args,
            runner_factory=lambda mode: runner,
            provider_factory=recording_provider_factory,
        )
        assert rc == 2, args
        capsys.readouterr()
    assert factory_called["count"] == 0
    assert marker.exists() is False
    assert runner.calls == []
    jobs = jobs_by_id(db)
    assert jobs[job_id].status == "queued"
    assert jobs[job_id].attempt_count == 0
    paths = resolve_queue_paths(db)
    assert list(paths.workspaces_dir.iterdir()) == []


def test_queue_drain_accepts_registered_billing_free_mock_provider(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: dict[str, list[Any]] = {"provision": [], "ready": [], "terminate": []}

    class MockProvider(FakeEndpointProvider):
        name = "queue-mock"
        capabilities = ProviderCapabilities(
            billing=False,
            watchdog=False,
            volumes=False,
            managed_lifecycle=False,
            default_concurrency=1,
            secret_env=(),
        )

        def provision(
            self,
            gpu_type: str,
            model_config: str,
            volume_id: str | None = None,
            vllm_overrides: dict[str, Any] | None = None,
        ) -> InstanceInfo:
            calls["provision"].append((gpu_type, model_config, volume_id, vllm_overrides))
            return super().provision(gpu_type, model_config, volume_id, vllm_overrides)

        def wait_until_ready(self, instance_id: str, timeout: int = 180) -> str:
            calls["ready"].append((instance_id, timeout))
            return super().wait_until_ready(instance_id, timeout)

        def terminate(self, instance_id: str) -> None:
            calls["terminate"].append(instance_id)

    repo = tmp_path / "repo"
    init_repo(repo)
    db = tmp_path / "queue.db"
    write_destinations(isolate_commandinfer_config_dir)
    rc = run_queue(
        [
            "add",
            "--db",
            str(db),
            "--repo",
            str(repo),
            "--prompt",
            "verified mock",
            "--verify-cmd",
            "pytest -q",
        ]
    )
    assert rc == 0
    job_id = job_ids_from_stdout(capsys.readouterr().out, "Added job")[0]
    register_provider("queue-mock", MockProvider)
    try:
        runner = FakeJobRunner()
        rc = run_queue(
            [
                "drain",
                "--db",
                str(db),
                "--provider",
                "queue-mock",
                "--endpoint-url",
                DEST_URL,
            ],
            runner_factory=lambda mode: runner,
        )
        assert rc == 0
        capsys.readouterr()
    finally:
        unregister_provider("queue-mock")
    assert len(calls["provision"]) == 1
    assert len(calls["ready"]) == 1
    assert calls["terminate"] == []
    assert jobs_by_id(db)[job_id].status == "verified_ready"


def test_queue_drain_destination_policy_gates_before_provider_and_claim(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "repo"
    init_repo(repo)
    db = tmp_path / "queue.db"
    rc = run_queue(
        [
            "add",
            "--db",
            str(db),
            "--repo",
            str(repo),
            "--prompt",
            "verified policy",
            "--verify-cmd",
            "pytest -q",
        ]
    )
    assert rc == 0
    job_id = job_ids_from_stdout(capsys.readouterr().out, "Added job")[0]
    destinations_path = isolate_commandinfer_config_dir / "destinations.yaml"
    if destinations_path.exists():
        destinations_path.unlink()

    provider = FakeEndpointProvider()
    runner = FakeJobRunner()
    rc = run_queue(
        drain_args(db),
        runner_factory=lambda mode: runner,
        provider_factory=lambda **_: provider,
    )
    assert rc == 0
    capsys.readouterr()
    assert provider.provision_calls == []
    assert provider.ready_calls == []
    assert runner.calls == []
    assert jobs_by_id(db)[job_id].attempt_count == 0
    assert jobs_by_id(db)[job_id].status == "queued"

    write_destinations(isolate_commandinfer_config_dir, url="http://127.0.0.1:9999")
    provider = FakeEndpointProvider()
    runner = FakeJobRunner()
    rc = run_queue(
        drain_args(db),
        runner_factory=lambda mode: runner,
        provider_factory=lambda **_: provider,
    )
    assert rc == 0
    capsys.readouterr()
    assert provider.provision_calls == []
    assert runner.calls == []
    assert jobs_by_id(db)[job_id].attempt_count == 0

    # Explicit destination id that is unknown or URL-mismatched is rejected before claim.
    for destination_id, url in (
        ("missing-destination", DEST_URL),
        ("local-inference", "http://127.0.0.1:9999"),
    ):
        write_destinations(isolate_commandinfer_config_dir, url=url)
        provider = FakeEndpointProvider()
        runner = FakeJobRunner()
        rc = run_queue(
            drain_args(db, destination_id=destination_id),
            runner_factory=lambda mode: runner,
            provider_factory=lambda **_: provider,
        )
        assert rc == 2
        capsys.readouterr()
        assert provider.provision_calls == []
        assert runner.calls == []
        assert jobs_by_id(db)[job_id].attempt_count == 0

    write_destinations(isolate_commandinfer_config_dir)
    provider = FakeEndpointProvider()
    runner = FakeJobRunner()
    rc = run_queue(
        drain_args(db, destination_id="local-inference"),
        runner_factory=lambda mode: runner,
        provider_factory=lambda **_: provider,
    )
    assert rc == 0
    capsys.readouterr()
    assert len(provider.provision_calls) == 1
    assert jobs_by_id(db)[job_id].status == "verified_ready"
    paths = resolve_queue_paths(db)
    with SqliteQueueStore(paths.db_path) as store:
        attempt = store.get_attempt(job_id, 1)
        assert json.loads(attempt.destination_ids_json or "[]") == ["local-inference"]


def test_queue_drain_unsupported_target_mode_is_rejected_before_claim(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "repo"
    init_repo(repo)
    db = tmp_path / "queue.db"
    write_destinations(isolate_commandinfer_config_dir)
    rc = run_queue(
        [
            "add",
            "--db",
            str(db),
            "--image",
            "img:latest",
            "--prompt",
            "image job",
        ]
    )
    assert rc == 0
    job_id = job_ids_from_stdout(capsys.readouterr().out, "Added job")[0]
    provider = FakeEndpointProvider()
    runner = FakeJobRunner()
    rc = run_queue(
        drain_args(db),
        runner_factory=lambda mode: runner,
        provider_factory=lambda **_: provider,
    )
    assert rc == 2
    capsys.readouterr()
    assert provider.provision_calls == []
    assert provider.ready_calls == []
    assert runner.calls == []
    jobs = jobs_by_id(db)
    assert jobs[job_id].status == "queued"
    assert jobs[job_id].attempt_count == 0


def test_queue_cli_with_local_repo_runner_and_executor(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "repo"
    base_sha = init_repo(repo)
    db = tmp_path / "queue.db"
    write_destinations(isolate_commandinfer_config_dir)
    rc = run_queue(
        [
            "add",
            "--db",
            str(db),
            "--repo",
            str(repo),
            "--prompt",
            "local runner job",
            "--verify-cmd",
            "pytest -q",
        ]
    )
    assert rc == 0
    job_id = job_ids_from_stdout(capsys.readouterr().out, "Added job")[0]
    monkeypatch.setenv("ENDPOINT_SECRET", "secret-endpoint-key")
    provider = FakeEndpointProvider(secret_envs=("ENDPOINT_SECRET",))
    executor = FakeLocalExecutor()
    runner = LocalRepoRunner(executor=executor)
    rc = run_queue(
        drain_args(db),
        runner_factory=lambda mode: runner,
        provider_factory=lambda **_: provider,
    )
    assert rc == 0
    capsys.readouterr()
    assert executor.requests
    assert "ENDPOINT_SECRET" not in executor.requests[0].env
    paths = resolve_queue_paths(db)
    jobs = jobs_by_id(db)
    assert jobs[job_id].status == "verified_ready"
    assert jobs[job_id].attempt_count == 1
    attempt_dir = paths.state_root / "jobs" / str(job_id) / "attempt-1"
    assert (attempt_dir / "result.json").is_file()
    assert (attempt_dir / "patch.diff").read_bytes() == queue_patch()
    assert (attempt_dir / "agent.log").read_text(encoding="utf-8") == "local executor agent log\n"
    assert (attempt_dir / "verify.log").read_text(encoding="utf-8") == "local executor verify log\n"
    assert list(paths.workspaces_dir.iterdir()) == []
    rc = run_queue(["show", str(job_id), "--db", str(db), "--diff", "--verify-log", "--json"])
    assert rc == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["test_deletions"] == ["tests/test_old.py"]
    assert "local executor verify log" in shown["verify_log"]
    rc = run_queue(
        [
            "apply",
            str(job_id),
            "--db",
            str(db),
            "--create-branch",
            "feature/local-runner",
        ]
    )
    assert rc == 0
    capsys.readouterr()
    assert run_git(repo, "show", "feature/local-runner:README.md").stdout == "hello queue\n"
    assert run_git(repo, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip() == "main"
    assert run_git(repo, "rev-parse", "HEAD").stdout.strip() == base_sha
    assert run_git(repo, "status", "--porcelain").stdout == ""


def test_queue_drain_interrupt_records_interrupted_attempt_and_next_drain_proceeds(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "repo"
    init_repo(repo)
    db = tmp_path / "queue.db"
    write_destinations(isolate_commandinfer_config_dir)
    for prompt in ("interrupted job", "verified job"):
        rc = run_queue(
            [
                "add",
                "--db",
                str(db),
                "--repo",
                str(repo),
                "--prompt",
                prompt,
                "--verify-cmd",
                "pytest -q",
            ]
        )
        assert rc == 0
    capsys.readouterr()
    jobs = jobs_by_id(db)
    assert len(jobs) == 2
    first_id, second_id = sorted(jobs)

    class InterruptOnceRunner(FakeJobRunner):
        def __init__(self) -> None:
            super().__init__()
            self.interrupted = False

        def run_attempt(self, request: AttemptRequest) -> AttemptOutcome:
            if not self.interrupted:
                self.interrupted = True
                self.calls.append((request.job.id, request.attempt.attempt_no, request.job.prompt))
                raise KeyboardInterrupt
            return super().run_attempt(request)

    provider = FakeEndpointProvider()
    interrupting = InterruptOnceRunner()
    rc = run_queue(
        drain_args(db),
        runner_factory=lambda mode: interrupting,
        provider_factory=lambda **_: provider,
    )
    assert rc == 130
    capsys.readouterr()
    paths = resolve_queue_paths(db)
    with SqliteQueueStore(paths.db_path) as store:
        first_job = store.get_job(first_id)
        assert first_job.status == "failed"
        assert first_job.last_error == "interrupted"
        assert store.get_attempt(first_id, 1).status == "interrupted"
        second_job = store.get_job(second_id)
        assert second_job.status == "queued"
        assert second_job.attempt_count == 0
        drains = store.list_drain_runs()
        assert len(drains) == 1
        assert drains[0].status == "interrupted"
        assert json.loads(drains[0].summary_json or "{}") == {
            "processed": 0,
            "failed": 0,
            "claimed": 1,
        }

    runner = FakeJobRunner()
    rc = run_queue(
        drain_args(db),
        runner_factory=lambda mode: runner,
        provider_factory=lambda **_: FakeEndpointProvider(),
    )
    assert rc == 0
    capsys.readouterr()
    assert jobs_by_id(db)[second_id].status == "verified_ready"
    assert jobs_by_id(db)[first_id].status == "failed"
    assert len(runner.calls) == 1 and runner.calls[0][0] == second_id

    rc = run_queue(["retry", str(first_id), "--db", str(db)])
    assert rc == 0
    capsys.readouterr()
    assert jobs_by_id(db)[first_id].status == "queued"


def test_queue_add_and_import_reject_reserved_harness_options_env(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "repo"
    init_repo(repo)
    db = tmp_path / "queue.db"
    providers_dir = isolate_commandinfer_config_dir / "providers"
    providers_dir.mkdir(exist_ok=True)
    (providers_dir / "custom.yaml").write_text(
        "kind: command\n"
        "provision: ['true']\n"
        "status: ['true']\n"
        "terminate: ['true']\n"
        "secret_env: ['CUSTOM_PROVIDER_SECRET']\n",
        encoding="utf-8",
    )

    bad_envs: list[Any] = [
        {"COMMANDINFER_X": "1"},
        {"GIT_DIR": "/tmp/escape"},
        {"KEV_TOKEN": "1"},
        {"RUNPOD_API_KEY": "secret"},
        {"HF_TOKEN": "secret"},
        {"CUSTOM_PROVIDER_SECRET": "secret"},
        "not-a-mapping",
    ]
    for bad_env in bad_envs:
        rc = run_queue(
            [
                "add",
                "--db",
                str(db),
                "--repo",
                str(repo),
                "--prompt",
                "p",
                "--harness",
                "generic",
                "--harness-option",
                'command=["tool"]',
                "--harness-option",
                f"env={json.dumps(bad_env)}",
            ]
        )
        assert rc == 2, bad_env
        capsys.readouterr()
        assert jobs_by_id(db) == {}

    for bad_env in bad_envs:
        valid = {
            "repo": str(repo),
            "prompt": "valid line",
            "harness": "generic",
            "harness_options": {"command": ["tool"]},
        }
        bad = {
            "repo": str(repo),
            "prompt": "bad line",
            "harness": "generic",
            "harness_options": {"command": ["tool"], "env": bad_env},
        }
        path = tmp_path / "import.jsonl"
        path.write_text(json.dumps(valid) + "\n" + json.dumps(bad) + "\n", encoding="utf-8")
        rc = run_queue(["import", "--db", str(db), str(path)])
        assert rc == 2, bad_env
        capsys.readouterr()
        assert jobs_by_id(db) == {}


def _store_patch_job(db: Path, repo: Path, patch: bytes) -> int:
    paths = resolve_queue_paths(db)
    base_sha = run_git(repo, "rev-parse", "HEAD").stdout.strip()
    with SqliteQueueStore(paths.db_path) as store:
        job_id = store.create_job(
            target_mode="repo",
            repo_path=str(repo),
            base_ref="HEAD",
            base_sha=base_sha,
            prompt="patch inspection",
            agent_harness="commandagent",
        )
        drain_id = store.record_drain_run(
            status="running", resource_status="none", started_at=utc_now()
        )
        attempt = store.claim_next_job(
            drain_id=drain_id,
            policy_checker=lambda job: (True, ("local-inference",)),
        )
        assert attempt is not None
        attempt_dir = paths.state_root / "jobs" / str(job_id) / "attempt-1"
        attempt_dir.mkdir(parents=True, exist_ok=True)
        (attempt_dir / "patch.diff").write_bytes(patch)
        store.complete_attempt(
            job_id,
            attempt.attempt_no,
            target_status="failed",
            drain_id=drain_id,
            attempt_status="failed",
            patch_path=f"jobs/{job_id}/attempt-1/patch.diff",
            patch_sha256=hashlib.sha256(patch).hexdigest(),
            patch_bytes=len(patch),
            patch_safety_passed=True,
            last_error="stored for inspection",
        )
    return job_id


def test_queue_show_detects_test_deletions_from_inspected_patch(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "repo"
    init_repo(repo)
    db = tmp_path / "queue.db"
    write_destinations(isolate_commandinfer_config_dir)
    cases: list[tuple[bytes, list[str]]] = [
        (
            (
                "diff --git a/tests/test_empty.py b/tests/test_empty.py\n"
                "deleted file mode 100644\n"
                "index e69de29..0000000\n"
            ).encode("utf-8"),
            ["tests/test_empty.py"],
        ),
        (
            (
                'diff --git "a/tests/test_caf\\303\\251.py" "b/tests/test_caf\\303\\251.py"\n'
                "deleted file mode 100644\n"
                "index e69de29..0000000\n"
                '--- "a/tests/test_caf\\303\\251.py"\n'
                "+++ /dev/null\n"
            ).encode("utf-8"),
            ["tests/test_café.py"],
        ),
        (
            (
                "diff --git a/tests/test_fake.py b/tests/test_fake.py\n"
                "--- a/tests/test_fake.py\n"
                "+++ b/tests/test_fake.py\n"
                "@@ -1 +1,2 @@\n"
                " keep\n"
                "+++ /dev/null\n"
                "diff --git a/README.md b/README.md\n"
                "--- a/README.md\n"
                "+++ b/README.md\n"
                "@@ -1,2 +1,2 @@\n"
                " hello\n"
                "--- a/tests/test_fake.py\n"
                "+++ /dev/null\n"
            ).encode("utf-8"),
            [],
        ),
    ]
    for patch, expected in cases:
        job_id = _store_patch_job(db, repo, patch)
        rc = run_queue(["show", str(job_id), "--db", str(db), "--json"])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["test_deletions"] == expected
        inspected = inspect_patch_bytes(patch)
        assert list(inspected.deleted_paths) == expected


def test_queue_logs_follow_flushes_tail_with_split_multibyte_utf8(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "repo"
    base_sha = init_repo(repo)
    db = tmp_path / "queue.db"
    paths = resolve_queue_paths(db)
    completion_text = "日本語ログ完了\n"
    completion_bytes = completion_text.encode("utf-8")
    initial = b"start\n" + completion_bytes[:2]
    tail = completion_bytes[2:]
    with SqliteQueueStore(paths.db_path) as store:
        job_id = store.create_job(
            target_mode="repo",
            repo_path=str(repo),
            base_ref="HEAD",
            base_sha=base_sha,
            prompt="follow logs",
            agent_harness="commandagent",
        )
        drain_id = store.record_drain_run(
            status="running", resource_status="none", started_at=utc_now()
        )
        attempt = store.claim_next_job(
            drain_id=drain_id,
            policy_checker=lambda job: (True, ("local-inference",)),
        )
        assert attempt is not None
        attempt_no = attempt.attempt_no
        attempt_dir = paths.state_root / "jobs" / str(job_id) / f"attempt-{attempt_no}"
        attempt_dir.mkdir(parents=True, exist_ok=True)
        agent_log_path = attempt_dir / "agent.log"
        agent_log_path.write_bytes(initial)

    real_read = jobqueue_cli._read_optional_artifact
    triggered = False
    agent_ref = f"jobs/{job_id}/attempt-{attempt_no}/agent.log"

    def hooked_read(queue_paths: Any, relative_ref: str) -> bytes | None:
        nonlocal triggered
        data = real_read(queue_paths, relative_ref)
        if not triggered and relative_ref == agent_ref:
            triggered = True
            with agent_log_path.open("ab") as handle:
                handle.write(tail)
            with SqliteQueueStore(paths.db_path) as writer:
                writer.complete_attempt(
                    job_id,
                    attempt_no,
                    target_status="failed",
                    drain_id=drain_id,
                    attempt_status="failed",
                    last_error="completed just before tail read",
                )
        return data

    monkeypatch.setattr(jobqueue_cli, "_read_optional_artifact", hooked_read)
    rc = run_queue(["logs", str(job_id), "--db", str(db), "-f"])
    assert rc == 0
    out = capsys.readouterr().out
    assert triggered is True
    assert "\ufffd" not in out
    assert "start\n" in out
    assert completion_text in out


def test_queue_logs_follow_separates_agent_and_verify_without_trailing_newline(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "repo"
    base_sha = init_repo(repo)
    db = tmp_path / "queue.db"
    paths = resolve_queue_paths(db)
    with SqliteQueueStore(paths.db_path) as store:
        job_id = store.create_job(
            target_mode="repo",
            repo_path=str(repo),
            base_ref="HEAD",
            base_sha=base_sha,
            prompt="follow logs without newline",
            agent_harness="commandagent",
        )
        drain_id = store.record_drain_run(
            status="running", resource_status="none", started_at=utc_now()
        )
        attempt = store.claim_next_job(
            drain_id=drain_id,
            policy_checker=lambda job: (True, ("local-inference",)),
        )
        assert attempt is not None
        attempt_dir = paths.state_root / "jobs" / str(job_id) / f"attempt-{attempt.attempt_no}"
        attempt_dir.mkdir(parents=True, exist_ok=True)
        (attempt_dir / "agent.log").write_bytes(b"agent without newline")
        (attempt_dir / "verify.log").write_bytes(b"verify line\n")
        store.complete_attempt(
            job_id,
            attempt.attempt_no,
            target_status="failed",
            drain_id=drain_id,
            attempt_status="failed",
            last_error="finished",
        )
    rc = run_queue(["logs", str(job_id), "--db", str(db), "-f"])
    assert rc == 0
    assert capsys.readouterr().out == "agent without newline\nverify line\n"


@pytest.mark.parametrize(
    ("agent_bytes", "expected"),
    [
        (b"agent\xe3\x81", "agent\ufffd\nverify line\n"),
        (b"agent\n\xe3\x81", "agent\n\ufffd\nverify line\n"),
    ],
)
def test_queue_logs_follow_flushes_incomplete_utf8_before_separating_newline(
    agent_bytes: bytes,
    expected: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "repo"
    base_sha = init_repo(repo)
    db = tmp_path / "queue.db"
    paths = resolve_queue_paths(db)
    with SqliteQueueStore(paths.db_path) as store:
        job_id = store.create_job(
            target_mode="repo",
            repo_path=str(repo),
            base_ref="HEAD",
            base_sha=base_sha,
            prompt="follow logs incomplete utf8",
            agent_harness="commandagent",
        )
        drain_id = store.record_drain_run(
            status="running", resource_status="none", started_at=utc_now()
        )
        attempt = store.claim_next_job(
            drain_id=drain_id,
            policy_checker=lambda job: (True, ("local-inference",)),
        )
        assert attempt is not None
        attempt_dir = paths.state_root / "jobs" / str(job_id) / f"attempt-{attempt.attempt_no}"
        attempt_dir.mkdir(parents=True, exist_ok=True)
        (attempt_dir / "agent.log").write_bytes(agent_bytes)
        (attempt_dir / "verify.log").write_bytes(b"verify line\n")
        store.complete_attempt(
            job_id,
            attempt.attempt_no,
            target_status="failed",
            drain_id=drain_id,
            attempt_status="failed",
            last_error="finished",
        )
    rc = run_queue(["logs", str(job_id), "--db", str(db)])
    assert rc == 0
    assert capsys.readouterr().out == expected
    rc = run_queue(["logs", str(job_id), "--db", str(db), "-f"])
    assert rc == 0
    assert capsys.readouterr().out == expected


def test_queue_logs_follow_flushes_later_incomplete_utf8_after_verify_started(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "repo"
    base_sha = init_repo(repo)
    db = tmp_path / "queue.db"
    paths = resolve_queue_paths(db)
    with SqliteQueueStore(paths.db_path) as store:
        job_id = store.create_job(
            target_mode="repo",
            repo_path=str(repo),
            base_ref="HEAD",
            base_sha=base_sha,
            prompt="follow logs appended incomplete utf8",
            agent_harness="commandagent",
        )
        drain_id = store.record_drain_run(
            status="running", resource_status="none", started_at=utc_now()
        )
        attempt = store.claim_next_job(
            drain_id=drain_id,
            policy_checker=lambda job: (True, ("local-inference",)),
        )
        assert attempt is not None
        attempt_no = attempt.attempt_no
        attempt_dir = paths.state_root / "jobs" / str(job_id) / f"attempt-{attempt_no}"
        attempt_dir.mkdir(parents=True, exist_ok=True)
        agent_log_path = attempt_dir / "agent.log"
        agent_log_path.write_bytes(b"agent\n")
        (attempt_dir / "verify.log").write_bytes(b"verify line\n")
    sleep_calls = 0

    def fake_sleep(delay: float) -> None:
        nonlocal sleep_calls
        sleep_calls += 1
        if sleep_calls == 1:
            with agent_log_path.open("ab") as handle:
                handle.write(b"more\xe3\x81")
        elif sleep_calls == 2:
            with SqliteQueueStore(paths.db_path) as writer:
                writer.complete_attempt(
                    job_id,
                    attempt_no,
                    target_status="failed",
                    drain_id=drain_id,
                    attempt_status="failed",
                    last_error="finished",
                )
        else:
            raise AssertionError("follow loop did not stop")

    monkeypatch.setattr(jobqueue_cli.time, "sleep", fake_sleep)
    rc = run_queue(["logs", str(job_id), "--db", str(db), "-f"])
    assert rc == 0
    out = capsys.readouterr().out
    assert sleep_calls == 2
    assert out.count("more") == 1
    assert out.count("\ufffd") == 1


@pytest.mark.parametrize(
    ("prompt", "expected_job_status", "expected_attempt_status", "expected_failed"),
    [
        ("verified job", "verified_ready", "succeeded", 0),
        ("fail job", "failed", "failed", 1),
    ],
)
def test_queue_drain_interrupt_between_attempt_commit_and_counters_records_once(
    prompt: str,
    expected_job_status: str,
    expected_attempt_status: str,
    expected_failed: int,
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from commandinfer.jobqueue import drain as drain_module

    repo = tmp_path / "repo"
    init_repo(repo)
    db = tmp_path / "queue.db"
    write_destinations(isolate_commandinfer_config_dir)
    rc = run_queue(
        [
            "add",
            "--db",
            str(db),
            "--repo",
            str(repo),
            "--prompt",
            prompt,
            "--verify-cmd",
            "pytest -q",
        ]
    )
    assert rc == 0
    capsys.readouterr()
    job_id = sorted(jobs_by_id(db))[0]
    original_complete = SqliteQueueStore.complete_attempt
    armed = False
    interrupted = False

    source_lines, start_line = inspect.getsourcelines(drain_module.run_drain)
    counter_lines = {
        start_line + offset
        for offset, text in enumerate(source_lines)
        if text.lstrip().startswith(("processed,", "processed +="))
    }

    def complete_and_arm(
        self: SqliteQueueStore, job_id_arg: int, attempt_no: int, **kwargs: Any
    ) -> Any:
        nonlocal armed
        result = original_complete(self, job_id_arg, attempt_no, **kwargs)
        armed = True
        return result

    def trace(frame: Any, event: str, arg: Any) -> Any:
        nonlocal armed, interrupted
        if (
            event == "line"
            and armed
            and frame.f_code is drain_module.run_drain.__code__
            and frame.f_lineno in counter_lines
        ):
            armed = False
            interrupted = True
            raise KeyboardInterrupt
        return trace

    monkeypatch.setattr(SqliteQueueStore, "complete_attempt", complete_and_arm)
    previous_trace = sys.gettrace()
    sys.settrace(trace)
    try:
        rc = run_queue(
            drain_args(db),
            runner_factory=lambda mode: FakeJobRunner(),
            provider_factory=lambda **_: FakeEndpointProvider(),
        )
    finally:
        sys.settrace(previous_trace)
    assert interrupted is True
    assert rc == 130
    capsys.readouterr()
    paths = resolve_queue_paths(db)
    with SqliteQueueStore(paths.db_path) as store:
        job = store.get_job(job_id)
        assert job.status == expected_job_status
        attempt = store.get_attempt(job_id, 1)
        assert attempt.status == expected_attempt_status
        drains = store.list_drain_runs()
        assert len(drains) == 1
        assert drains[0].status == "interrupted"
        assert json.loads(drains[0].summary_json or "{}") == {
            "processed": 1,
            "failed": expected_failed,
            "claimed": 1,
        }


@pytest.mark.parametrize(
    ("prompt", "expected_job_status", "expected_attempt_status", "expected_failed"),
    [
        ("verified job", "verified_ready", "succeeded", 0),
        ("fail job", "failed", "failed", 1),
    ],
)
def test_queue_drain_interrupt_after_attempt_commit_records_it_once(
    prompt: str,
    expected_job_status: str,
    expected_attempt_status: str,
    expected_failed: int,
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "repo"
    init_repo(repo)
    db = tmp_path / "queue.db"
    write_destinations(isolate_commandinfer_config_dir)
    rc = run_queue(
        [
            "add",
            "--db",
            str(db),
            "--repo",
            str(repo),
            "--prompt",
            prompt,
            "--verify-cmd",
            "pytest -q",
        ]
    )
    assert rc == 0
    capsys.readouterr()
    job_id = sorted(jobs_by_id(db))[0]
    original_complete = SqliteQueueStore.complete_attempt
    interrupted = False

    def complete_then_interrupt(
        self: SqliteQueueStore, job_id_arg: int, attempt_no: int, **kwargs: Any
    ) -> Any:
        nonlocal interrupted
        result = original_complete(self, job_id_arg, attempt_no, **kwargs)
        if not interrupted:
            interrupted = True
            raise KeyboardInterrupt
        return result

    monkeypatch.setattr(SqliteQueueStore, "complete_attempt", complete_then_interrupt)
    rc = run_queue(
        drain_args(db),
        runner_factory=lambda mode: FakeJobRunner(),
        provider_factory=lambda **_: FakeEndpointProvider(),
    )
    assert rc == 130
    capsys.readouterr()
    paths = resolve_queue_paths(db)
    with SqliteQueueStore(paths.db_path) as store:
        job = store.get_job(job_id)
        assert job.status == expected_job_status
        attempt = store.get_attempt(job_id, 1)
        assert attempt.status == expected_attempt_status
        drains = store.list_drain_runs()
        assert len(drains) == 1
        assert drains[0].status == "interrupted"
        assert json.loads(drains[0].summary_json or "{}") == {
            "processed": 1,
            "failed": expected_failed,
            "claimed": 1,
        }


def test_queue_drain_mocked_docker_vertical_default_runner_wiring(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from types import SimpleNamespace

    from test_docker_runner import DIGEST_A, FakeProxySession, write_fake_docker

    from commandinfer.jobqueue import drain as drain_module

    repo = tmp_path / "repo"
    init_repo(repo)
    db = tmp_path / "queue.db"
    write_destinations(isolate_commandinfer_config_dir)
    fake_docker, state_path, record_path = write_fake_docker(tmp_path / "fake-docker")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "docker").symlink_to(fake_docker)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ.get('PATH', '')}")
    monkeypatch.setattr(
        drain_module,
        "_resolve_host_addresses",
        lambda host, port: (
            ("127.0.0.1",)
            if host == "127.0.0.1"
            else ("192.0.2.10",)
            if host == "host.docker.internal"
            else ()
        ),
    )

    sessions: list[Any] = []

    class RecordingSession(FakeProxySession):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(record_path)
            self.init_kwargs = dict(kwargs)
            self.config = kwargs.get("config")
            self.extra_secret_envs = tuple(kwargs.get("extra_secret_envs") or ())
            self.proxy_container_name = "ci-proxy-test"
            self.started = False
            self.stopped = False
            sessions.append(self)

        def start(self) -> Any:
            self.started = True
            return SimpleNamespace(container_name=self.proxy_container_name)

        def stop(self) -> dict[str, Any]:
            self.stopped = True
            return {
                "container_removed": True,
                "network_removed": True,
                "dirs_removed": True,
            }

        def add_extra_secret_envs(self, names: Any) -> None:
            combined = list(self.extra_secret_envs)
            for name in names:
                if isinstance(name, str) and name and name not in combined:
                    combined.append(name)
            self.extra_secret_envs = tuple(combined)

    monkeypatch.setattr(drain_module, "DrainProxySession", RecordingSession)

    agent_script = "printf 'hello from container\\n' >> /workspace/README.md"
    harness_option = "command=" + json.dumps(["sh", "-c", agent_script])
    rc = run_queue(
        [
            "add",
            "--db",
            str(db),
            "--repo",
            str(repo),
            "--prompt",
            "vertical docker drain",
            "--verify-cmd",
            "test -f README.md && grep -q 'hello from container' README.md",
            "--harness",
            "generic",
            "--harness-option",
            harness_option,
        ]
    )
    assert rc == 0
    job_id = job_ids_from_stdout(capsys.readouterr().out, "Added job")[0]

    provider = FakeEndpointProvider()
    rc = run_queue(
        [*drain_args(db), "--task-image", "test-image:tag"],
        provider_factory=lambda **_: provider,
    )
    assert rc == 0, capsys.readouterr().err
    capsys.readouterr()

    paths = resolve_queue_paths(db)
    job = jobs_by_id(db)[job_id]
    assert job.status == "verified_ready"
    assert job.attempt_count == 1
    assert job.image_digest == DIGEST_A
    with SqliteQueueStore(paths.db_path) as store:
        attempt = store.get_attempt(job_id, 1)
    assert attempt.status == "succeeded"
    assert attempt.proxy_token_id == f"{job_id}:1"
    assert attempt.container_owned == 1
    assert attempt.inference_requests == 2
    assert attempt.rejected_403 == 1
    assert attempt.allowed_requests == 3
    assert attempt.prompt_tokens == 11
    assert attempt.completion_tokens == 7
    assert attempt.bytes_in == 100
    assert attempt.bytes_out == 200
    assert sessions
    session = sessions[0]
    assert session.started is True
    assert session.stopped is True
    assert session.init_kwargs["allow_local_upstream"] is True
    assert session.init_kwargs["approved_upstream_addrs"] is None
    assert session.init_kwargs["approved_kev_upstream_addrs"] is None
    assert session.init_kwargs["kev_upstream_url"] is None
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["containers"] == {}
    assert state["networks"] == {}
    assert list(paths.workspaces_dir.iterdir()) == []

    worktree = tmp_path / "vertical-worktree"
    rc = run_queue(
        [
            "apply",
            str(job_id),
            "--db",
            str(db),
            "--worktree",
            str(worktree),
        ]
    )
    assert rc == 0
    assert "hello from container" in (worktree / "README.md").read_text(encoding="utf-8")
    assert (repo / "README.md").read_text(encoding="utf-8") == "hello\n"


def test_queue_drain_endpoint_sigterm_returns_143_and_requeues_the_attempt(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from commandinfer.jobqueue import drain as drain_module

    repo = tmp_path / "repo"
    init_repo(repo)
    db = tmp_path / "queue.db"
    write_destinations(isolate_commandinfer_config_dir)
    for prompt in ("interrupted job", "second job"):
        rc = run_queue(
            [
                "add",
                "--db",
                str(db),
                "--repo",
                str(repo),
                "--prompt",
                prompt,
                "--verify-cmd",
                "pytest -q",
            ]
        )
        assert rc == 0
    capsys.readouterr()
    jobs = jobs_by_id(db)
    first_id, second_id = sorted(jobs)

    class SigtermOnceRunner(FakeJobRunner):
        def __init__(self) -> None:
            super().__init__()
            self.stop_requested = threading.Event()
            self.sent = False

        def request_stop(self) -> None:
            self.stop_requested.set()

        def run_attempt(self, request: AttemptRequest) -> AttemptOutcome:
            if not self.sent:
                self.sent = True
                os.kill(os.getpid(), signal.SIGTERM)
                if not self.stop_requested.wait(2.0):
                    raise AssertionError("the drain did not stop the attempt")
                raise AttemptInterruptedError("cut")
            return super().run_attempt(request)

    previous = signal.getsignal(signal.SIGTERM)
    received: list[int] = []

    def sentinel(signum: int, frame: Any) -> None:
        del frame
        received.append(signum)

    signal.signal(signal.SIGTERM, sentinel)
    monkeypatch.setattr(drain_module, "WORKER_STOP_TIMEOUT_SECONDS", 1.0)
    try:
        runner = SigtermOnceRunner()
        rc = run_queue(
            drain_args(db),
            runner_factory=lambda mode: runner,
            provider_factory=lambda **_: FakeEndpointProvider(),
        )
        assert rc == 143
        assert received == []
        assert signal.getsignal(signal.SIGTERM) is sentinel
    finally:
        signal.signal(signal.SIGTERM, previous)
    capsys.readouterr()
    paths = resolve_queue_paths(db)
    with SqliteQueueStore(paths.db_path) as store:
        first = store.get_job(first_id)
        assert (first.status, first.attempt_count) == ("retry_pending", 1)
        assert store.get_attempt(first_id, 1).status == "interrupted"
        second = store.get_job(second_id)
        assert (second.status, second.attempt_count) == ("queued", 0)
        (record,) = store.list_drain_runs()
        assert (record.status, record.stop_reason) == ("interrupted", "sigterm")
        summary = json.loads(
            (paths.drains_dir / str(record.id) / "summary.json").read_text(encoding="utf-8")
        )
        assert (summary["status"], summary["stop_reason"]) == ("interrupted", "sigterm")

    runner = FakeJobRunner()
    rc = run_queue(
        drain_args(db),
        runner_factory=lambda mode: runner,
        provider_factory=lambda **_: FakeEndpointProvider(),
    )
    assert rc == 0
    capsys.readouterr()
    assert sorted(runner.calls[:2]) == [
        (first_id, 2, "interrupted job"),
        (second_id, 1, "second job"),
    ]
    assert jobs_by_id(db)[first_id].status == "verified_ready"
    assert jobs_by_id(db)[second_id].status == "verified_ready"
