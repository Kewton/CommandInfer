"""Tests for the database drain lock and crash reconciliation (Issue #50)."""

from __future__ import annotations

import fcntl
import json
import os
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from commandinfer import cli as cli_module
from commandinfer.jobqueue import drain as drain_module
from commandinfer.jobqueue import lock as lock_module, store as store_module
from commandinfer.jobqueue import provider_session
from commandinfer.jobqueue.cli import cmd_queue
from commandinfer.jobqueue.drain import DrainExecutionError, DrainOutcome, run_drain
from commandinfer.jobqueue.lock import (
    IDENTITY_FILENAME,
    QueueLock,
    QueueLockError,
    QueuePathError,
    default_process_probe,
    reconcile,
    resolve_queue_paths,
)
from commandinfer.jobqueue.provider_session import (
    DrainClock,
    LaunchOptions,
    ManagedSession,
    WakeSignal,
    collect_orphans,
    plan_launch,
)
from commandinfer.jobqueue.store import (
    ORPHAN_STOP_UNCONFIRMED,
    PROCESS_RUNNING,
    PROCESS_STOPPED,
    PROCESS_UNKNOWN,
    RECONCILED_AFTER_CRASH,
    RECONCILED_ORPHAN_RUNNING,
    SqliteQueueStore,
)
from commandinfer.providers.base import (
    InstanceInfo,
    OwnershipLookup,
    OwnershipLookupRoute,
    ProviderError,
    TerminationConfirmation,
)
from commandinfer.runners import docker_base
from commandinfer.runners.base import AttemptOutcome, AttemptRequest
from commandinfer.runners.docker_base import (
    RUNNER_METADATA_PACKAGE_PROXY,
    AttemptInterruptedError,
    DockerIsolationConfig,
    IsolationPreflight,
    PinnedImage,
)
from test_drain import FailingRunner
from test_drain_concurrency import success
from test_runpod_recovery import (
    FakeRunPod,
    gql_list,
    make_provider,
    pod_response,
    rest_page,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
NOW = "2026-01-01T00:00:00Z"
SHA = "a" * 40
DIGEST = "sha256:" + "b" * 64

CHILD_LOCK_SCRIPT = """
import sys
from commandinfer.jobqueue.lock import QueueLock, QueueLockError

target = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] != "" else None
try:
    lock = QueueLock.for_database(target)
    lock.acquire()
except QueueLockError as exc:
    print(f"lock_error:{exc.exit_code}")
    raise SystemExit(0)
except Exception as exc:  # pragma: no cover - diagnostic path
    print(f"other_error:{type(exc).__name__}:{exc}")
    raise SystemExit(0)
lock.release()
print("acquired")
"""


def ts(second: int) -> str:
    return f"2026-01-01T00:00:{second:02d}Z"


def write_registry(config_dir: Path) -> Path:
    payload = {
        "version": 1,
        "destinations": {
            "local-inference": {
                "url": "http://127.0.0.1:8000",
                "kind": "inference",
                "locality": "local",
                "owner": "admin",
                "route": "direct",
                "admin_verified_local": True,
            }
        },
    }
    path = config_dir / "destinations.yaml"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.fixture
def config_dir(isolate_commandinfer_config_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.delenv("KEV_ENABLED", raising=False)
    write_registry(isolate_commandinfer_config_dir)
    return isolate_commandinfer_config_dir


def create_job(store: SqliteQueueStore, **overrides: object) -> int:
    fields: dict[str, object] = {
        "target_mode": "repo",
        "repo_path": "/repo",
        "prompt": "p",
        "agent_harness": "cmd",
        "base_sha": SHA,
        "image_digest": DIGEST,
        "created_at": NOW,
        "updated_at": NOW,
    }
    fields.update(overrides)
    return store.create_job(**fields)


def new_running_drain(store: SqliteQueueStore, **overrides: object) -> int:
    fields: dict[str, object] = {
        "status": "running",
        "resource_status": "none",
        "started_at": NOW,
    }
    fields.update(overrides)
    return store.record_drain_run(**fields)


def _try_lock_in_child(arg: str | None, cwd: Path, extra_env: dict[str, str] | None = None) -> str:
    env = os.environ.copy()
    env.pop("COMMANDINFER_QUEUE_DB", None)
    env.pop("RUNPOD_API_KEY", None)
    env.pop("HF_TOKEN", None)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    if extra_env:
        env.update(extra_env)
    command = [sys.executable, "-c", CHILD_LOCK_SCRIPT]
    if arg is not None:
        command.append(arg)
    completed = subprocess.run(
        command,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    return completed.stdout.strip()


def test_lock_conflict_from_relative_absolute_and_symlink_paths(
    tmp_path: Path, config_dir: Path
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    db_path = project / ".commandinfer" / "queue.db"
    with SqliteQueueStore(db_path) as store:
        drain_id = new_running_drain(store)
        job_id = create_job(store)
        attempt = store.claim_next_job(drain_id=drain_id, now=ts(1))
        assert attempt is not None and attempt.job_id == job_id

    paths = resolve_queue_paths(db_path)
    assert paths.db_path == db_path.resolve()
    assert paths.state_root == project / ".commandinfer"
    assert paths.jobs_dir == paths.state_root / "jobs"
    assert paths.workspaces_dir == paths.state_root / "workspaces"
    assert paths.drains_dir == paths.state_root / "drains"
    assert paths.lock_path == paths.state_root / "queue.drain.lock"
    assert paths.instances_path == paths.state_root / "instances.json"

    link_file = tmp_path / "link_to_db"
    link_file.symlink_to(db_path)
    link_dir = tmp_path / "link_to_project"
    link_dir.symlink_to(project)
    for alias in (
        db_path,
        tmp_path / "project" / ".commandinfer" / "queue.db",
        link_file,
        link_dir / ".commandinfer" / "queue.db",
    ):
        resolved = resolve_queue_paths(alias, cwd=tmp_path)
        assert resolved.db_path == paths.db_path
        assert resolved.state_root == paths.state_root
        assert resolved.lock_path == paths.lock_path

    lock = QueueLock(paths)
    lock.acquire()
    try:
        assert lock.fd is not None
        assert fcntl.fcntl(lock.fd, fcntl.F_GETFD) & fcntl.FD_CLOEXEC
        lock_inode = os.stat(paths.lock_path).st_ino
        assert stat.S_IMODE(os.stat(paths.lock_path).st_mode) == 0o600
        assert os.stat(paths.identity_path).st_ino > 0
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        attempts = [
            ("project/.commandinfer/queue.db", tmp_path),
            (str(db_path), elsewhere),
            (str(link_file), elsewhere),
            (str(link_dir / ".commandinfer" / "queue.db"), elsewhere),
        ]
        for arg, cwd in attempts:
            assert _try_lock_in_child(arg, cwd) == "lock_error:3", arg
        assert os.stat(paths.lock_path).st_ino == lock_inode
        assert paths.lock_path.exists()
        with SqliteQueueStore(db_path) as store:
            job = store.get_job(job_id)
            assert job.status == "running"
            assert job.current_drain_id == drain_id
            assert job.attempt_count == 1
            attempt_row = store.get_attempt(job_id, 1)
            assert attempt_row.status == "running"
            assert attempt_row.finished_at is None
    finally:
        lock.release()
    assert not lock.is_held
    assert paths.lock_path.exists()
    assert os.stat(paths.lock_path).st_ino == lock_inode
    with QueueLock(paths) as reacquired:
        assert reacquired.is_held
    assert _try_lock_in_child(str(db_path), tmp_path / "elsewhere") == "acquired"
    assert os.stat(paths.lock_path).st_ino == lock_inode


def test_hardlink_alias_is_rejected(tmp_path: Path, config_dir: Path) -> None:
    db_path = tmp_path / "queue.db"
    with SqliteQueueStore(db_path) as store:
        new_running_drain(store)
    alias = tmp_path / "alias.db"
    os.link(db_path, alias)
    with pytest.raises(QueuePathError) as excinfo:
        resolve_queue_paths(alias)
    assert excinfo.value.exit_code == 3
    assert "hardlink" in str(excinfo.value)
    with pytest.raises(QueuePathError):
        QueueLock.for_database(alias)


def test_state_roots_and_locks_are_isolated_and_correct(tmp_path: Path, config_dir: Path) -> None:
    base = tmp_path / "data"
    shared_root = base / ".commandinfer"
    shared_root.mkdir(parents=True)
    os.chmod(shared_root, 0o755)
    default_db = shared_root / "queue.db"
    paths_default = resolve_queue_paths(default_db)
    assert paths_default.state_root == shared_root
    assert stat.S_IMODE(os.stat(shared_root).st_mode) == 0o755
    for directory in (
        paths_default.jobs_dir,
        paths_default.workspaces_dir,
        paths_default.drains_dir,
    ):
        assert stat.S_IMODE(os.stat(directory).st_mode) == 0o700
    assert stat.S_IMODE(os.stat(paths_default.identity_path).st_mode) == 0o600

    identity = json.loads(paths_default.identity_path.read_text(encoding="utf-8"))
    stat_result = os.stat(default_db)
    assert identity == {
        "db_path": str(default_db.resolve()),
        "st_dev": stat_result.st_dev,
        "st_ino": stat_result.st_ino,
    }

    other_db = base / "other.db"
    paths_other = resolve_queue_paths(other_db)
    assert paths_other.state_root == base / "other.db.state"
    assert stat.S_IMODE(os.stat(paths_other.state_root).st_mode) == 0o700
    assert paths_other.state_root != paths_default.state_root
    assert paths_other.lock_path != paths_default.lock_path
    other_identity = json.loads(paths_other.identity_path.read_text(encoding="utf-8"))
    assert other_identity["db_path"] == str(other_db.resolve())
    assert other_identity["st_ino"] != stat_result.st_ino

    lock_a = QueueLock(paths_default).acquire()
    try:
        lock_b = QueueLock(paths_other).acquire()
        try:
            assert lock_a.is_held and lock_b.is_held
        finally:
            lock_b.release()
    finally:
        lock_a.release()

    shared_db = base / "shared.db"
    shared_state = base / "shared.db.state"
    shared_state.mkdir()
    os.chmod(shared_state, 0o755)
    with pytest.raises(QueuePathError):
        resolve_queue_paths(shared_db)
    assert stat.S_IMODE(os.stat(shared_state).st_mode) == 0o755

    symlink_db = base / "sym.db"
    (base / "sym.db.state").symlink_to(shared_state)
    with pytest.raises(QueuePathError):
        resolve_queue_paths(symlink_db)

    outside = base / "outside"
    outside.mkdir()
    subdir_db = base / "subdir.db"
    subdir_paths = resolve_queue_paths(subdir_db)
    subdir_paths.jobs_dir.rmdir()
    subdir_paths.jobs_dir.symlink_to(outside)
    with pytest.raises(QueuePathError):
        resolve_queue_paths(subdir_db)

    tamper_db = base / "tamper.db"
    tamper_paths = resolve_queue_paths(tamper_db)
    tampered = json.loads(tamper_paths.identity_path.read_text(encoding="utf-8"))
    tampered["st_ino"] += 1
    tamper_paths.identity_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(QueuePathError):
        resolve_queue_paths(tamper_db)

    lock_symlink_db = base / "locksym.db"
    lock_symlink_paths = resolve_queue_paths(lock_symlink_db)
    victim = base / "victim.txt"
    victim.write_text("keep", encoding="utf-8")
    lock_symlink_paths.lock_path.symlink_to(victim)
    with pytest.raises(QueueLockError):
        QueueLock(lock_symlink_paths).acquire()
    assert victim.read_text(encoding="utf-8") == "keep"


def test_reconcile_requires_lock_and_recovers_orphans_keeping_resources(
    tmp_path: Path, config_dir: Path
) -> None:
    db_path = tmp_path / "queue.db"
    with SqliteQueueStore(db_path) as store:
        drain_id = new_running_drain(store)
        job_id = create_job(store)
        attempt = store.claim_next_job(drain_id=drain_id, now=ts(1))
        assert attempt is not None and attempt.job_id == job_id
        provisioning_drain = new_running_drain(
            store, status="running", resource_status="provisioning", ownership_ref="owner-prov"
        )
        active_drain = store.record_drain_run(
            status="completed",
            finished_at=ts(1),
            resource_status="active",
            ownership_ref="owner-active",
        )
        cleanup_drain = store.record_drain_run(
            status="completed",
            finished_at=ts(1),
            resource_status="cleanup_failed",
            ownership_ref="owner-cleanup",
            cleanup_error="terminate failed",
        )
        terminating_drain = store.record_drain_run(
            status="completed",
            finished_at=ts(1),
            resource_status="terminating",
            ownership_ref="owner-terminating",
        )
        terminated_drain = store.record_drain_run(
            status="completed",
            finished_at=ts(1),
            resource_status="terminated",
            ownership_ref="owner-term",
            termination_confirmed_at=ts(1),
        )

        paths = resolve_queue_paths(db_path)
        unheld = QueueLock(paths)
        with pytest.raises(QueueLockError) as excinfo:
            reconcile(store, unheld, process_probe=lambda metadata: PROCESS_STOPPED, now=ts(5))
        assert excinfo.value.exit_code == 3
        assert store.get_job(job_id).status == "running"

        other_db = tmp_path / "other.db"
        other_lock = QueueLock(resolve_queue_paths(other_db)).acquire()
        try:
            with pytest.raises(QueueLockError):
                reconcile(
                    store, other_lock, process_probe=lambda metadata: PROCESS_STOPPED, now=ts(5)
                )
        finally:
            other_lock.release()
        assert store.get_job(job_id).status == "running"

        lock = QueueLock(paths)
        lock.acquire()
        try:
            result = reconcile(
                store, lock, process_probe=lambda metadata: PROCESS_STOPPED, now=ts(5)
            )
        finally:
            lock.release()

    assert set(result.reconciled_drain_ids) == {drain_id, provisioning_drain}
    assert result.requeued_job_ids == (job_id,)
    assert result.failed_job_ids == ()
    assert result.unconfirmed_job_ids == ()
    expected_unreclaimed = sorted(
        [provisioning_drain, active_drain, cleanup_drain, terminating_drain]
    )
    assert [item.id for item in result.unreclaimed_resources] == expected_unreclaimed
    assert {item.resource_status for item in result.unreclaimed_resources} == {
        "provisioning",
        "active",
        "terminating",
        "cleanup_failed",
    }

    with SqliteQueueStore(db_path) as store:
        job = store.get_job(job_id)
        assert job.status == "queued"
        assert job.current_drain_id is None
        assert job.last_error == RECONCILED_ORPHAN_RUNNING
        assert job.updated_at == ts(5)
        attempt_row = store.get_attempt(job_id, 1)
        assert attempt_row.status == "failed"
        assert attempt_row.finished_at == ts(5)
        assert attempt_row.stop_reason == RECONCILED_ORPHAN_RUNNING
        old_drain = store.get_drain_run(drain_id)
        assert old_drain.status == "failed"
        assert old_drain.finished_at == ts(5)
        assert old_drain.stop_reason == RECONCILED_AFTER_CRASH
        prov = store.get_drain_run(provisioning_drain)
        assert prov.status == "failed"
        assert prov.stop_reason == RECONCILED_AFTER_CRASH
        assert prov.resource_status == "provisioning"
        assert store.get_drain_run(active_drain).resource_status == "active"
        assert store.get_drain_run(cleanup_drain).resource_status == "cleanup_failed"
        assert store.get_drain_run(terminating_drain).resource_status == "terminating"
        assert store.get_drain_run(terminated_drain).resource_status == "terminated"
        assert [item.id for item in store.list_unreclaimed_resources()] == expected_unreclaimed


def test_reconcile_policy_and_exhausted_attempts(tmp_path: Path, config_dir: Path) -> None:
    db_path = tmp_path / "queue.db"
    with SqliteQueueStore(db_path) as store:
        drain_id = new_running_drain(store)
        exhausted = create_job(store, max_attempts=1)
        retryable = create_job(store, max_attempts=2)
        first = store.claim_next_job(drain_id=drain_id, now=ts(1))
        second = store.claim_next_job(drain_id=drain_id, now=ts(1))
        assert {first.job_id, second.job_id} == {exhausted, retryable}

        paths = resolve_queue_paths(db_path)
        with QueueLock(paths) as lock:
            result = reconcile(
                store, lock, process_probe=lambda metadata: PROCESS_STOPPED, now=ts(2)
            )
        assert result.requeued_job_ids == (retryable,)
        assert result.failed_job_ids == (exhausted,)
        assert store.get_job(retryable).status == "queued"
        failed_job = store.get_job(exhausted)
        assert failed_job.status == "failed"
        assert failed_job.current_drain_id is None
        assert failed_job.last_error == RECONCILED_ORPHAN_RUNNING

    db_path2 = tmp_path / "queue2.db"
    with SqliteQueueStore(db_path2) as store:
        drain_id = new_running_drain(store)
        job_id = create_job(store, max_attempts=5)
        claimed = store.claim_next_job(drain_id=drain_id, now=ts(1))
        assert claimed is not None and claimed.job_id == job_id
        paths = resolve_queue_paths(db_path2)
        with QueueLock(paths) as lock:
            with pytest.raises(ValueError):
                reconcile(
                    store,
                    lock,
                    process_probe=lambda metadata: PROCESS_STOPPED,
                    reconcile_policy="bogus",
                    now=ts(2),
                )
            result = reconcile(
                store,
                lock,
                process_probe=lambda metadata: PROCESS_STOPPED,
                reconcile_policy="fail",
                now=ts(3),
            )
        assert result.failed_job_ids == (job_id,)
        assert result.requeued_job_ids == ()
        job = store.get_job(job_id)
        assert job.status == "failed"
        assert job.current_drain_id is None
        attempt_row = store.get_attempt(job_id, 1)
        assert attempt_row.status == "failed"
        assert attempt_row.stop_reason == RECONCILED_ORPHAN_RUNNING


def test_unconfirmed_stop_keeps_orphan_and_records_reason(tmp_path: Path, config_dir: Path) -> None:
    db_path = tmp_path / "queue.db"
    with SqliteQueueStore(db_path) as store:
        drain_id = new_running_drain(store)
        job_id = create_job(store)
        attempt = store.claim_next_job(drain_id=drain_id, now=ts(1))
        assert attempt is not None
        paths = resolve_queue_paths(db_path)
        with QueueLock(paths) as lock:
            first = reconcile(
                store, lock, process_probe=lambda metadata: PROCESS_RUNNING, now=ts(2)
            )
            assert first.unconfirmed_job_ids == (job_id,)
            assert first.requeued_job_ids == ()
            assert first.failed_job_ids == ()
            job = store.get_job(job_id)
            assert job.status == "running"
            assert job.current_drain_id == drain_id
            assert job.last_error is not None
            assert ORPHAN_STOP_UNCONFIRMED in job.last_error
            assert store.get_attempt(job_id, 1).status == "running"
            assert store.get_attempt(job_id, 1).finished_at is None
            assert store.get_drain_run(drain_id).status == "failed"

            second = reconcile(
                store, lock, process_probe=lambda metadata: PROCESS_UNKNOWN, now=ts(3)
            )
            assert second.unconfirmed_job_ids == (job_id,)
            assert store.get_job(job_id).status == "running"

            third = reconcile(
                store, lock, process_probe=lambda metadata: PROCESS_STOPPED, now=ts(4)
            )
            assert third.requeued_job_ids == (job_id,)
            final = store.get_job(job_id)
            assert final.status == "queued"
            assert final.current_drain_id is None
            assert final.last_error == RECONCILED_ORPHAN_RUNNING

    db_path2 = tmp_path / "queue2.db"
    with SqliteQueueStore(db_path2) as store:
        drain_id = new_running_drain(store)
        job_id = create_job(store)
        store.claim_next_job(drain_id=drain_id, now=ts(1))
        paths = resolve_queue_paths(db_path2)
        with QueueLock(paths) as lock:
            result = reconcile(store, lock, now=ts(2))
        assert result.unconfirmed_job_ids == (job_id,)
        assert ORPHAN_STOP_UNCONFIRMED in (store.get_job(job_id).last_error or "")


def test_default_process_probe_matches_host_pid_and_start_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    local_host = socket.gethostname()
    pid = os.getpid()
    started = "Mon Jan  1 00:00:00 2026"
    metadata = {"host": local_host, "pid": pid, "start_time": started}
    assert (
        default_process_probe(metadata, start_time_reader=lambda value: started) == PROCESS_RUNNING
    )
    assert (
        default_process_probe(metadata, start_time_reader=lambda value: "Tue Jan  2 00:00:00 2026")
        == PROCESS_STOPPED
    )
    assert (
        default_process_probe(
            metadata, hostname="other-host", start_time_reader=lambda value: started
        )
        == PROCESS_UNKNOWN
    )
    assert default_process_probe({"host": "other-host", "pid": pid, "start_time": started}) == (
        PROCESS_UNKNOWN
    )
    assert default_process_probe({"host": local_host}) == PROCESS_UNKNOWN
    assert default_process_probe({"host": local_host, "pid": True, "start_time": started}) == (
        PROCESS_UNKNOWN
    )
    assert (
        default_process_probe(
            {"host": local_host, "pid": pid, "start_time": started},
            start_time_reader=lambda value: None,
        )
        == PROCESS_UNKNOWN
    )
    assert default_process_probe(None) == PROCESS_UNKNOWN

    def missing_pid(signum: int, sig: int) -> None:
        raise ProcessLookupError

    monkeypatch.setattr(lock_module.os, "kill", missing_pid)
    assert default_process_probe(metadata) == PROCESS_STOPPED


def test_reconcile_never_auto_loads_python_from_db_or_json(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = tmp_path / "loaded.marker"
    evil_module = tmp_path / "evil_autoload.py"
    evil_module.write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('loaded', encoding='utf-8')\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "evil_autoload", raising=False)

    db_path = tmp_path / "queue.db"
    metadata = {
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "start_time": "now",
        "directive": ".py:evil_autoload",
        "module_file": str(evil_module),
    }
    drain_summary = {"directive": ".py:evil_autoload", "module": "evil_autoload"}
    with SqliteQueueStore(db_path) as store:
        drain_id = new_running_drain(store)
        job_id = create_job(store)
        attempt = store.claim_next_job(drain_id=drain_id, now=ts(1))
        assert attempt is not None
        with store.write_transaction() as conn:
            conn.execute(
                "UPDATE job_attempts SET runner_metadata_json = ?"
                " WHERE job_id = ? AND attempt_no = 1",
                (json.dumps(metadata), job_id),
            )
            conn.execute(
                "UPDATE drain_runs SET summary_json = ? WHERE id = ?",
                (json.dumps(drain_summary), drain_id),
            )
        paths = resolve_queue_paths(db_path)
        with QueueLock(paths) as lock:
            result = reconcile(store, lock, process_probe=lambda value: PROCESS_STOPPED, now=ts(2))
        assert result.requeued_job_ids == (job_id,)
        attempt_row = store.get_attempt(job_id, 1)
        assert attempt_row.runner_metadata_json == json.dumps(metadata)
        assert store.get_drain_run(drain_id).summary_json == json.dumps(drain_summary)
    assert not marker.exists()
    assert "evil_autoload" not in sys.modules
    assert IDENTITY_FILENAME in {path.name for path in paths.state_root.iterdir()}


def test_env_and_default_database_paths_share_the_same_lock(
    tmp_path: Path, config_dir: Path
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    db_path = project / ".commandinfer" / "queue.db"
    with SqliteQueueStore(db_path) as store:
        new_running_drain(store)

    default_paths = resolve_queue_paths(None, cwd=project, env={})
    env_abs_paths = resolve_queue_paths(
        None, cwd=tmp_path, env={"COMMANDINFER_QUEUE_DB": str(db_path)}
    )
    env_rel_paths = resolve_queue_paths(
        None, cwd=project, env={"COMMANDINFER_QUEUE_DB": ".commandinfer/queue.db"}
    )
    for paths in (env_abs_paths, env_rel_paths):
        assert paths.db_path == default_paths.db_path
        assert paths.state_root == default_paths.state_root
        assert paths.lock_path == default_paths.lock_path

    lock = QueueLock(default_paths)
    lock.acquire()
    try:
        with pytest.raises(QueueLockError) as excinfo:
            QueueLock(env_abs_paths).acquire()
        assert excinfo.value.exit_code == 3
        with pytest.raises(QueueLockError) as rel_excinfo:
            QueueLock(env_rel_paths).acquire()
        assert rel_excinfo.value.exit_code == 3
        assert _try_lock_in_child(None, project) == "lock_error:3"
        assert (
            _try_lock_in_child(None, tmp_path, {"COMMANDINFER_QUEUE_DB": str(db_path)})
            == "lock_error:3"
        )
        assert (
            _try_lock_in_child(
                None, tmp_path, {"COMMANDINFER_QUEUE_DB": "project/.commandinfer/queue.db"}
            )
            == "lock_error:3"
        )
    finally:
        lock.release()


def test_ps_child_environment_strips_secrets_and_git_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured["cmd"] = cmd
        captured.update(kwargs)
        return subprocess.CompletedProcess(cmd, 0, stdout="Mon Jan  1 00:00:00 2026\n", stderr="")

    monkeypatch.setattr(lock_module.subprocess, "run", fake_run)
    monkeypatch.setenv("RUNPOD_API_KEY", "secret")
    monkeypatch.setenv("HF_TOKEN", "token")
    monkeypatch.setenv("GIT_DIR", "/bad")
    monkeypatch.setenv("GIT_WORK_TREE", "/bad")
    assert lock_module._read_process_start_time(123) == "Mon Jan 1 00:00:00 2026"
    assert captured["cmd"][0] == "ps"
    assert captured["shell"] is False
    env = captured["env"]
    assert "RUNPOD_API_KEY" not in env
    assert "HF_TOKEN" not in env
    assert "GIT_DIR" not in env
    assert "GIT_WORK_TREE" not in env
    assert env["HOME"] == os.environ["HOME"]


def test_identity_file_is_published_atomically(
    tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "atomic.db"
    expected_db = Path(os.path.realpath(db_path))
    expected_identity = expected_db.parent / "atomic.db.state" / IDENTITY_FILENAME
    recorded: list[tuple[Path, Path, dict[str, Any]]] = []
    real_link = os.link

    def recording_link(src: Any, dst: Any, *args: Any, **kwargs: Any) -> Any:
        source = Path(src)
        destination = Path(dst)
        payload = json.loads(source.read_text(encoding="utf-8"))
        recorded.append((source, destination, payload))
        return real_link(src, dst, *args, **kwargs)

    monkeypatch.setattr(lock_module.os, "link", recording_link)
    paths = resolve_queue_paths(db_path)
    assert len(recorded) == 1
    assert recorded[0][0].parent == paths.state_root
    assert recorded[0][1] == expected_identity
    assert recorded[0][2]["db_path"] == str(expected_db)
    assert {path.name for path in paths.state_root.iterdir()} == {
        "jobs",
        "workspaces",
        "drains",
        IDENTITY_FILENAME,
    }


def test_concurrent_first_startup_publishes_identity(tmp_path: Path, config_dir: Path) -> None:
    db_path = tmp_path / "concurrent.db"
    script = (
        "import sys\n"
        "from commandinfer.jobqueue.lock import resolve_queue_paths\n"
        "paths = resolve_queue_paths(sys.argv[1])\n"
        "print(paths.identity_path.name)\n"
    )
    env = os.environ.copy()
    env.pop("COMMANDINFER_QUEUE_DB", None)
    env.pop("RUNPOD_API_KEY", None)
    env.pop("HF_TOKEN", None)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", script, str(db_path)],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(4)
    ]
    results = [process.communicate(timeout=30) for process in processes]
    assert [process.returncode for process in processes] == [0, 0, 0, 0], results
    assert all(stdout.strip() == IDENTITY_FILENAME for stdout, _stderr in results)


def test_reconcile_failed_job_clears_stale_patch_artifacts(
    tmp_path: Path, config_dir: Path
) -> None:
    db_path = tmp_path / "queue.db"
    old_sha = "d" * 64
    old_result = {
        "schema_version": "1.0",
        "stop_reason": "completed",
        "stop_class": "completed",
        "summary": "old",
        "notes": [],
        "trusted": {
            "exit_code": 1,
            "patch_extracted": True,
            "patch_bytes": 12,
            "patch_sha256": old_sha,
            "verify_executed": False,
            "verify_passed": None,
            "verify_exit_code": None,
            "verify_start_failed": False,
            "security_passed": True,
            "security_violations": [],
            "inference_requests": 1,
            "agent_executed_after_last_edit": True,
            "interrupted": False,
            "deadline_exceeded": False,
            "config_error": False,
            "oom": False,
        },
    }
    with SqliteQueueStore(db_path) as store:
        drain_id = new_running_drain(store)
        job_id = create_job(store, max_attempts=2)
        first = store.claim_next_job(drain_id=drain_id, now=ts(1))
        assert first is not None and first.job_id == job_id
        store.complete_attempt(
            job_id,
            1,
            target_status="failed",
            result=old_result,
            patch_path="drains/old.diff",
            result_path="drains/old.json",
            now=ts(2),
        )
        stale = store.get_job(job_id)
        assert stale.patch_sha256 == old_sha
        assert stale.patch_path == "drains/old.diff"
        assert stale.result_json is not None
        assert stale.result_path == "drains/old.json"
        store.retry_job(job_id, extra_attempts=1, now=ts(3))
        second = store.claim_next_job(drain_id=drain_id, now=ts(4))
        assert second is not None and second.attempt_no == 2

        paths = resolve_queue_paths(db_path)
        with QueueLock(paths) as lock:
            outcome = reconcile(
                store, lock, process_probe=lambda metadata: PROCESS_STOPPED, now=ts(5)
            )
        assert outcome.failed_job_ids == (job_id,)
        final = store.get_job(job_id)
        assert final.status == "failed"
        assert final.patch_sha256 is None
        assert final.patch_path is None
        assert final.patch_bytes is None
        assert final.result_json is None
        assert final.result_path is None
        first_row = store.get_attempt(job_id, 1)
        assert first_row.patch_sha256 == old_sha
        assert first_row.patch_path == "drains/old.diff"
        assert first_row.result_path == "drains/old.json"


def test_reconcile_stopped_orphan_triggers_reclaim_hook(tmp_path: Path, config_dir: Path) -> None:
    db_path = tmp_path / "queue.db"
    metadata = {
        "host": socket.gethostname(),
        "pid": 1234,
        "start_time": "Mon Jan  1 00:00:00 2026",
        "ownership": "owner-90",
        "drain_id": 1,
        "edit_container": "ci-edit-90",
        "verify_container": "ci-verify-90",
        "network_name": "ci-net-90",
        "workspaces": ["/state/workspaces/1-a1"],
    }
    with SqliteQueueStore(db_path) as store:
        drain_id = new_running_drain(store)
        job_id = create_job(store)
        attempt = store.claim_next_job(drain_id=drain_id, now=ts(1))
        assert attempt is not None and attempt.job_id == job_id
        store.update_attempt_runtime(
            job_id,
            1,
            runner_metadata_json=metadata,
            proxy_token_id="job-90:1",
            container_owned=True,
        )
        calls: list[dict[str, Any]] = []

        def reclaim(metadata_arg: dict[str, Any]) -> bool:
            calls.append(dict(metadata_arg))
            return True

        paths = resolve_queue_paths(db_path)
        with QueueLock(paths) as lock:
            result = reconcile(
                store,
                lock,
                process_probe=lambda value: PROCESS_STOPPED,
                now=ts(2),
                reclaim_hook=reclaim,
            )
        assert calls == [metadata]
        assert result.requeued_job_ids == (job_id,)
        assert result.unconfirmed_job_ids == ()
        job = store.get_job(job_id)
        assert job.status == "queued"
        assert job.current_drain_id is None
        assert job.last_error == RECONCILED_ORPHAN_RUNNING
        attempt_row = store.get_attempt(job_id, 1)
        assert attempt_row.status == "failed"
        assert attempt_row.stop_reason == RECONCILED_ORPHAN_RUNNING


def _one_param_reclaim_hook(calls: list[tuple[Any, ...]]) -> Any:
    def hook(attempt_metadata: dict[str, Any]) -> bool:
        calls.append((attempt_metadata,))
        return True

    return hook


def _two_param_reclaim_hook(calls: list[tuple[Any, ...]]) -> Any:
    def hook(attempt_arg: Any, attempt_metadata: dict[str, Any]) -> bool:
        calls.append((attempt_arg, attempt_metadata))
        return True

    return hook


def _three_param_reclaim_hook(calls: list[tuple[Any, ...]]) -> Any:
    def hook(job_arg: Any, attempt_arg: Any, attempt_metadata: dict[str, Any]) -> bool:
        calls.append((job_arg, attempt_arg, attempt_metadata))
        return True

    return hook


def _one_param_varargs_reclaim_hook(calls: list[tuple[Any, ...]]) -> Any:
    def hook(attempt_metadata: dict[str, Any], *extra: Any) -> bool:
        calls.append((attempt_metadata, extra))
        return True

    return hook


def _two_param_varargs_reclaim_hook(calls: list[tuple[Any, ...]]) -> Any:
    def hook(attempt_arg: Any, attempt_metadata: dict[str, Any], *extra: Any) -> bool:
        calls.append((attempt_arg, attempt_metadata, extra))
        return True

    return hook


def _three_param_varargs_reclaim_hook(calls: list[tuple[Any, ...]]) -> Any:
    def hook(job_arg: Any, attempt_arg: Any, attempt_metadata: dict[str, Any], *extra: Any) -> bool:
        calls.append((job_arg, attempt_arg, attempt_metadata, extra))
        return True

    return hook


def _varargs_only_reclaim_hook(calls: list[tuple[Any, ...]]) -> Any:
    def hook(*args: Any) -> bool:
        calls.append(args)
        return True

    return hook


@pytest.mark.parametrize("hook_kind", ["one", "two", "three"])
def test_reconcile_reclaim_hook_binds_by_positional_count(
    tmp_path: Path, config_dir: Path, hook_kind: str
) -> None:
    db_path = tmp_path / "queue.db"
    metadata = {
        "host": socket.gethostname(),
        "pid": 1234,
        "start_time": "Mon Jan  1 00:00:00 2026",
        "ownership": "owner-94",
        "drain_id": 1,
        "edit_container": "ci-edit-94",
        "verify_container": "ci-verify-94",
        "network_name": "ci-net-94",
        "workspaces": ["/state/workspaces/1-a1"],
    }
    with SqliteQueueStore(db_path) as store:
        drain_id = new_running_drain(store)
        job_id = create_job(store)
        attempt = store.claim_next_job(drain_id=drain_id, now=ts(1))
        assert attempt is not None and attempt.job_id == job_id
        store.update_attempt_runtime(
            job_id,
            1,
            runner_metadata_json=metadata,
            container_owned=True,
        )
        calls: list[tuple[Any, ...]] = []
        factories = {
            "one": _one_param_reclaim_hook,
            "two": _two_param_reclaim_hook,
            "three": _three_param_reclaim_hook,
        }
        hook = factories[hook_kind](calls)

        paths = resolve_queue_paths(db_path)
        with QueueLock(paths) as lock:
            result = reconcile(
                store,
                lock,
                process_probe=lambda value: PROCESS_STOPPED,
                now=ts(2),
                reclaim_hook=hook,
            )
        assert result.requeued_job_ids == (job_id,)
        assert len(calls) == 1
        if hook_kind == "one":
            assert calls[0] == (metadata,)
        elif hook_kind == "two":
            assert calls[0][0].job_id == job_id
            assert calls[0][0].attempt_no == 1
            assert calls[0][1] == metadata
        else:
            assert calls[0][0].id == job_id
            assert calls[0][1].job_id == job_id
            assert calls[0][1].attempt_no == 1
            assert calls[0][2] == metadata


@pytest.mark.parametrize(
    "hook_kind",
    [
        "one",
        "two",
        "three",
        "one_varargs",
        "two_varargs",
        "three_varargs",
        "varargs_only",
    ],
)
@pytest.mark.parametrize("invoker", ["lock", "store"])
def test_reclaim_hook_binders_bind_positional_count_before_varargs(
    hook_kind: str, invoker: str
) -> None:
    job = SimpleNamespace(id=7)
    attempt = SimpleNamespace(job_id=7, attempt_no=1)
    metadata = {"ownership": "owner-varargs"}
    calls: list[tuple[Any, ...]] = []
    factories = {
        "one": _one_param_reclaim_hook,
        "two": _two_param_reclaim_hook,
        "three": _three_param_reclaim_hook,
        "one_varargs": _one_param_varargs_reclaim_hook,
        "two_varargs": _two_param_varargs_reclaim_hook,
        "three_varargs": _three_param_varargs_reclaim_hook,
        "varargs_only": _varargs_only_reclaim_hook,
    }
    hook = factories[hook_kind](calls)
    if invoker == "lock":
        result = lock_module._invoke_reclaim_hook(hook, job=job, attempt=attempt, metadata=metadata)
    else:
        result = store_module._call_reclaim_hook(hook, job, attempt, metadata)
    assert result is True
    assert len(calls) == 1
    if hook_kind == "one":
        expected: tuple[Any, ...] = (metadata,)
    elif hook_kind == "two":
        expected = (attempt, metadata)
    elif hook_kind == "three":
        expected = (job, attempt, metadata)
    elif hook_kind == "one_varargs":
        expected = (metadata, ())
    elif hook_kind == "two_varargs":
        expected = (attempt, metadata, ())
    elif hook_kind == "three_varargs":
        expected = (job, attempt, metadata, ())
    elif invoker == "lock":
        expected = (metadata,)
    else:
        expected = (job, attempt, metadata)
    assert calls[0] == expected


def test_reconcile_rejects_unknown_keyword_and_non_callable_reclaim_hook(
    tmp_path: Path, config_dir: Path
) -> None:
    db_path = tmp_path / "queue.db"
    with SqliteQueueStore(db_path) as store:
        paths = resolve_queue_paths(db_path)
        with QueueLock(paths) as lock:
            with pytest.raises(TypeError):
                reconcile(
                    store,
                    lock,
                    process_probe=lambda value: PROCESS_STOPPED,
                    now=ts(1),
                    metadata_hook=lambda value: True,
                )
            with pytest.raises(TypeError):
                lock.reconcile(
                    store,
                    process_probe=lambda value: PROCESS_STOPPED,
                    now=ts(1),
                    metadata_hook=lambda value: True,
                )
            with pytest.raises(QueueLockError):
                reconcile(
                    store,
                    lock,
                    process_probe=lambda value: PROCESS_STOPPED,
                    now=ts(1),
                    reclaim_hook="not callable",
                )
            with pytest.raises(QueueLockError):
                lock.reconcile(
                    store,
                    process_probe=lambda value: PROCESS_STOPPED,
                    now=ts(1),
                    reclaim_hook=123,
                )


@pytest.mark.parametrize("failure", ["raise", "false"])
def test_reconcile_failed_reclaim_leaves_orphan_unconfirmed(
    tmp_path: Path, config_dir: Path, failure: str
) -> None:
    db_path = tmp_path / "queue.db"
    metadata = {
        "host": socket.gethostname(),
        "pid": 1234,
        "start_time": "Mon Jan  1 00:00:00 2026",
        "ownership": "owner-90-fail",
        "edit_container": "ci-edit-90-fail",
        "workspaces": ["/state/workspaces/1-a1"],
    }
    with SqliteQueueStore(db_path) as store:
        drain_id = new_running_drain(store)
        job_id = create_job(store)
        attempt = store.claim_next_job(drain_id=drain_id, now=ts(1))
        assert attempt is not None and attempt.job_id == job_id
        store.update_attempt_runtime(
            job_id,
            1,
            runner_metadata_json=metadata,
            container_owned=True,
        )

        def reclaim(value: dict[str, Any]) -> bool:
            del value
            if failure == "raise":
                raise RuntimeError("ownership mismatch")
            return False

        paths = resolve_queue_paths(db_path)
        with QueueLock(paths) as lock:
            result = reconcile(
                store,
                lock,
                process_probe=lambda value: PROCESS_STOPPED,
                now=ts(2),
                reclaim_hook=reclaim,
            )
        assert result.unconfirmed_job_ids == (job_id,)
        assert result.requeued_job_ids == ()
        assert result.failed_job_ids == ()
        job = store.get_job(job_id)
        assert job.status == "running"
        assert job.current_drain_id == drain_id
        assert ORPHAN_STOP_UNCONFIRMED in (job.last_error or "")
        attempt_row = store.get_attempt(job_id, 1)
        assert attempt_row.status == "running"
        assert attempt_row.finished_at is None
        assert store.get_drain_run(drain_id).status == "failed"


def test_reconcile_owned_orphan_without_hook_fails_closed(tmp_path: Path, config_dir: Path) -> None:
    db_path = tmp_path / "queue.db"
    with SqliteQueueStore(db_path) as store:
        drain_id = new_running_drain(store)
        job_id = create_job(store)
        attempt = store.claim_next_job(drain_id=drain_id, now=ts(1))
        assert attempt is not None and attempt.job_id == job_id
        store.update_attempt_runtime(
            job_id,
            1,
            runner_metadata_json={"ownership": "owner-no-hook"},
            container_owned=True,
        )
        paths = resolve_queue_paths(db_path)
        with QueueLock(paths) as lock:
            result = reconcile(
                store,
                lock,
                process_probe=lambda value: PROCESS_STOPPED,
                now=ts(2),
            )
        assert result.unconfirmed_job_ids == (job_id,)
        assert store.get_job(job_id).status == "running"
        assert store.get_attempt(job_id, 1).status == "running"


# --- pods of earlier billed drains (Issue #117) --------------------------------------------
# No request leaves this machine: the pods are entries of a JSON file or mocked answers.

OLD_REF = "commandinfer-queue-old"
LAUNCHED = datetime(2027, 1, 1, tzinfo=timezone.utc)


class VirtualClock(DrainClock):
    def __init__(self, seconds: float) -> None:
        self.now = seconds

    def monotonic(self) -> float:
        return self.now

    def utc(self) -> datetime:
        return LAUNCHED + timedelta(seconds=self.now)

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class FilePods:
    """A cloud whose pods (ID -> ownership_ref) outlive the process that started them."""

    def __init__(self, path: Path, **options: Any) -> None:
        self.path = path
        self.account_id: str | None = "account-1"
        self.routes: dict[str, dict[str, Any]] = {"rest": {}, "graphql": {}}
        self.lookup_error: Exception | None = None
        self.terminate_error: Exception | None = None
        self.on_provision: Any = lambda place: None
        self.on_terminate: Any = lambda: None
        self.clock: VirtualClock | None = None
        self.calls: list[str] = []
        self.__dict__.update(options)

    @property
    def pods(self) -> dict[str, str]:
        return json.loads(self.path.read_text()) if self.path.exists() else {}

    def write(self, pods: dict[str, str]) -> None:
        self.path.write_text(json.dumps(pods), encoding="utf-8")

    def find_instances_by_ownership_ref(self, ref: str) -> OwnershipLookup:
        self.calls.append("lookup")
        if self.lookup_error is not None:
            raise self.lookup_error
        ids = tuple(pod for pod, owner in self.pods.items() if owner == ref)
        routes = tuple(
            OwnershipLookupRoute(
                **({"name": name, "ok": True, "has_more": False, "instance_ids": ids} | changes)
            )
            for name, changes in self.routes.items()
        )
        return OwnershipLookup(
            ownership_ref=ref, supported=True, account_id=self.account_id, routes=routes
        )

    def provision(self, **kwargs: Any) -> InstanceInfo:
        self.on_provision("before the request")
        self.write(self.pods | {"pod1": kwargs["ownership_ref"]})
        self.on_provision("after the request")
        return InstanceInfo(
            instance_id="pod1",
            endpoint_url="https://pod1-8000.proxy.runpod.net",
            provider="runpod",
            gpu_type=kwargs["gpu_type"],
            model_config="test",
            api_key="pod-inference-key",
            metadata={"port": 8000},
        )

    def terminate(self, instance_id: str) -> None:
        self.calls.append(f"terminate {instance_id}")
        self.on_terminate()
        if self.terminate_error is not None:
            raise self.terminate_error
        self.write({pod: ref for pod, ref in self.pods.items() if pod != instance_id})

    def confirm_terminated(self, instance_id: str, *, timeout: float) -> TerminationConfirmation:
        assert 0 < timeout <= 30
        self.calls.append(f"confirm {instance_id}")
        gone = instance_id not in self.pods
        return TerminationConfirmation(confirmed=gone, supported=True, detail="asked")


def killed_drain(db: str, cloud: str, place: str) -> None:
    """Runs in a child process: launch a pod, then SIGKILL this process at ``place``."""

    def reached(current: str) -> None:
        if current == place:
            os.kill(os.getpid(), signal.SIGKILL)

    real_update = SqliteQueueStore.update_drain_resource_status
    real_state = cli_module.update_state

    def update(self: Any, drain_id: int, **fields: Any) -> Any:
        reached(f"before {fields['resource_status']}")
        row = real_update(self, drain_id, **fields)
        reached(f"after {fields['resource_status']}")
        return row

    def update_state(path: Path, mutator: Any) -> Any:
        step = "add" if not path.exists() or "pod1" not in path.read_text() else "remove"
        reached(f"before the JSON {step}")
        result = real_state(path, mutator)
        reached(f"after the JSON {step}")
        return result

    SqliteQueueStore.update_drain_resource_status = update  # type: ignore[method-assign]
    cli_module.update_state = update_state
    paths = resolve_queue_paths(db)
    with QueueLock(paths), SqliteQueueStore(paths.db_path) as store:
        session = ManagedSession(
            plan=plan_launch(LaunchOptions(model_config="qwen3.8-27b")),
            provider=FilePods(Path(cloud), on_provision=reached),
            provider_key="runpod",
            store=store,
            paths=paths,
        )
        session.launch()
        session.close()
    raise SystemExit("the place was not reached")


@pytest.fixture
def cloud(tmp_path: Path, config_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    paths = resolve_queue_paths(tmp_path / "queue.db")
    pods = FilePods(tmp_path / "cloud.json")
    pods.write({"foreign": "commandinfer-queue-foreign"})
    with SqliteQueueStore(paths.db_path) as store:
        yield SimpleNamespace(paths=paths, store=store, pods=pods, warnings=[])


def billed_drain(cloud: Any, *, collect: bool, age: float = 200.0, **kwargs: Any) -> DrainOutcome:
    """A billed drain ``age`` seconds after ``LAUNCHED``; the queue is empty."""
    return run_drain(
        paths=cloud.paths,
        store=cloud.store,
        provider_key="runpod",
        provider_name="runpod",
        build_provider=lambda **common: cloud.pods,
        launch=LaunchOptions(model_config="qwen3.8-27b"),
        reconcile_terminate_orphans=collect,
        on_warning=cloud.warnings.append,
        **({"clock": VirtualClock(age)} | kwargs),
    )


def old_drain(cloud: Any, **overrides: Any) -> int:
    fields: dict[str, Any] = {
        "resource_status": "provisioning",
        "ownership_ref": OLD_REF,
        "provider_name": "runpod",
        "provider_billing": "hourly",
        "billing_start_at": "2027-01-01T00:00:00.000000Z",
        "summary_json": {"provider": {"account_id": "account-1"}},
    }
    return new_running_drain(cloud.store, **(fields | overrides))


def assert_open(cloud: Any, drain_id: int, reason: str, **kwargs: Any) -> None:
    """The collecting drain fails, keeps the row open with ``reason`` and names it."""
    with pytest.raises(DrainExecutionError, match="may still be billing") as caught:
        billed_drain(cloud, collect=True, **kwargs)
    row = cloud.store.get_drain_run(drain_id)
    assert (row.resource_status, row.termination_confirmed_at) == ("cleanup_failed", None)
    assert reason in row.cleanup_error
    assert reason in str(caught.value)


@pytest.mark.parametrize(
    ("place", "status", "known", "alive"),
    [
        ("before the request", "provisioning", None, False),
        ("after the request", "provisioning", None, True),
        ("before active", "provisioning", None, True),
        ("after active", "active", "pod1", True),
        ("before the JSON add", "active", "pod1", True),
        ("after the JSON add", "active", "pod1", True),
        ("before terminating", "active", "pod1", False),
        ("before terminated", "terminating", "pod1", False),
        ("before the JSON remove", "terminated", "pod1", False),
    ],
)
def test_a_killed_drain_is_collected_only_on_request(
    cloud: Any, place: str, status: str, known: str | None, alive: bool
) -> None:
    child = subprocess.run(
        [sys.executable, "-c"]
        + ["import sys, test_queue_reconcile as t; t.killed_drain(*sys.argv[1:])"]
        + [str(cloud.paths.db_path), str(cloud.pods.path), place],
        env=os.environ | {"PYTHONPATH": str(REPO_ROOT / "tests")},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert child.returncode == -signal.SIGKILL, child.stderr
    (row,) = cloud.store.list_drain_runs()
    assert (row.status, row.resource_status) == ("running", status)
    assert row.provider_instance_id == known
    assert ("pod1" in cloud.pods.pods) is alive
    has_entry = place in ("after the JSON add", "before terminating", "before terminated")
    assert cloud.paths.instances_path.exists() is (has_entry or status == "terminated")

    launched = datetime.fromisoformat(row.billing_start_at)
    late = VirtualClock((launched - LAUNCHED).total_seconds() + 200)
    if status == "terminated":
        # Nothing bills any more: every billed drain tidies the entry, without a request.
        assert billed_drain(cloud, collect=False, clock=late).exit_code == 0
        assert cloud.pods.calls == []
    else:
        with pytest.raises(DrainExecutionError, match="--reconcile-terminate-orphans"):
            billed_drain(cloud, collect=False, clock=late)
        assert cloud.pods.calls == []
        assert cloud.store.get_drain_run(row.id).resource_status == status
        assert billed_drain(cloud, collect=True, clock=late).no_candidates
        ended = [] if place == "before the request" else ["terminate pod1", "confirm pod1"]
        assert cloud.pods.calls == ["lookup", *ended]
    row = cloud.store.get_drain_run(row.id)
    assert (row.status, row.resource_status, row.cleanup_error) == ("failed", "terminated", None)
    assert row.termination_confirmed_at is not None
    assert row.provider_instance_id == (None if place == "before the request" else "pod1")
    assert cloud.pods.pods == {"foreign": "commandinfer-queue-foreign"}
    assert not cloud.paths.instances_path.exists()


@pytest.mark.parametrize("status", ["provisioning", "active", "terminating", "cleanup_failed"])
def test_without_the_option_an_old_pod_gets_no_request(cloud: Any, status: str) -> None:
    drain_id = old_drain(
        cloud, resource_status=status, provider_instance_id="oldpod", cleanup_error="lost"
    )
    cloud.pods.write({"oldpod": OLD_REF})
    with pytest.raises(DrainExecutionError, match="oldpod"):
        billed_drain(cloud, collect=False)
    assert cloud.pods.calls == []
    assert cloud.store.get_drain_run(drain_id).resource_status == status


FAILED = {"ok": False, "has_more": True, "instance_ids": (), "error": "HTTP 500"}


@pytest.mark.parametrize("known", [None, "oldpod"])
@pytest.mark.parametrize(
    ("options", "row", "reason"),
    [
        ({"account_id": "account-2"}, {}, "another account than account-1"),
        ({"account_id": None}, {}, "could not be identified"),
        ({"account_id": None, "routes": {"graphql": FAILED}}, {}, "graphql: HTTP 500"),
        ({"lookup_error": ProviderError("busy")}, {}, "the lookup failed: busy"),
        ({}, {"summary_json": None}, "account that started it is not recorded"),
        ({}, {"summary_json": {"provider": None}}, "account that started it is not recorded"),
    ],
)
def test_nothing_is_believed_or_terminated_without_the_same_account(
    cloud: Any, known: str | None, options: dict[str, Any], row: dict[str, Any], reason: str
) -> None:
    drain_id = old_drain(cloud, provider_instance_id=known, **row)
    # Such an account does not see the pod: a termination would look confirmed.
    cloud.pods.__dict__.update(options)
    assert_open(cloud, drain_id, reason)
    assert set(cloud.pods.calls) <= {"lookup"}


@pytest.mark.parametrize(
    ("routes", "row", "age", "reason"),
    [
        ({"rest": FAILED, "graphql": {}}, {}, 200, "rest: HTTP 500"),
        ({"rest": {"has_more": True}, "graphql": {}}, {}, 200, "incomplete"),
        ({"rest": {}, "graphql": {"has_more": True}}, {}, 200, "incomplete"),
        ({"rest": {}}, {}, 200, "incomplete"),
        ({"graphql": {}}, {}, 200, "incomplete"),
        (None, {}, 119.9, "try again"),
        (None, {}, -500, "try again"),
        (None, {"billing_start_at": None}, 200, "time of the create request"),
    ],
)
def test_an_empty_list_needs_every_proof(
    cloud: Any, routes: Any, row: dict[str, Any], age: float, reason: str
) -> None:
    drain_id = old_drain(cloud, **row)
    proven = cloud.pods.routes
    cloud.pods.routes = routes or proven
    assert_open(cloud, drain_id, reason, age=age)
    assert cloud.pods.calls == ["lookup"]
    if not row:
        cloud.pods.routes = proven
        assert billed_drain(cloud, collect=True, age=120).exit_code == 0
        assert cloud.store.get_drain_run(drain_id).resource_status == "terminated"


def test_an_empty_list_is_no_proof_for_a_known_id(
    cloud: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RUNPOD_API_KEY", "rp-secret-key")
    drain_id = old_drain(cloud, resource_status="active", provider_instance_id="oldpod")
    cloud.pods.write({"oldpod": "a reference that the list does not show"})
    cloud.pods.terminate_error = ProviderError("HTTP 503 rp-secret-key")
    clock = VirtualClock(200)
    assert_open(cloud, drain_id, "HTTP 503 [REDACTED]; asked", clock=clock)
    assert 300 <= clock.now <= 330  # it was repeated, but not for ever
    assert cloud.pods.calls.count("terminate oldpod") > 1
    cloud.pods.terminate_error = None
    assert billed_drain(cloud, collect=True).exit_code == 0
    assert cloud.store.get_drain_run(drain_id).resource_status == "terminated"


@pytest.mark.parametrize("age", [5, 200])
def test_one_exact_match_is_recorded_before_it_is_terminated(cloud: Any, age: float) -> None:
    drain_id = old_drain(cloud)
    cloud.pods.write({"found": OLD_REF, "longer": f"{OLD_REF}-2", "foreign": "x"})
    cloud.pods.routes["rest"] = FAILED
    seen: list[Any] = []
    cloud.pods.on_terminate = lambda: seen.append(cloud.store.get_drain_run(drain_id))
    assert billed_drain(cloud, collect=True, age=age).exit_code == 0
    assert [(row.resource_status, row.provider_instance_id) for row in seen] == [
        ("terminating", "found")
    ]
    assert set(cloud.pods.pods) == {"longer", "foreign"}
    assert any("found" in message for message in cloud.warnings)


def test_two_matches_terminate_nothing(cloud: Any) -> None:
    drain_id = old_drain(cloud)
    cloud.pods.write({"a1": OLD_REF, "b2": OLD_REF})
    assert_open(cloud, drain_id, "a1, b2")
    assert cloud.pods.calls == ["lookup"]


def test_another_pod_with_the_same_reference_keeps_the_row_open(cloud: Any) -> None:
    drain_id = old_drain(cloud, resource_status="active", provider_instance_id="a1")
    cloud.pods.write({"a1": OLD_REF, "b2": OLD_REF})
    assert_open(cloud, drain_id, "b2")
    assert set(cloud.pods.pods) == {"b2"}


def test_one_open_row_does_not_stop_the_others(cloud: Any, tmp_path: Path) -> None:
    evil = tmp_path / "evil.py"
    marker = tmp_path / "loaded"
    evil.write_text(f"open({str(marker)!r}, 'w').close()\n", encoding="utf-8")
    python = old_drain(cloud, provider_name=f"{evil}:Provider", provider_instance_id="mine")
    good = old_drain(cloud, ownership_ref="good", provider_instance_id="oldpod")
    cloud.pods.write({"mine": OLD_REF, "oldpod": "good"})
    assert_open(cloud, python, "it was started by provider")
    assert cloud.store.get_drain_run(good).resource_status == "terminated"
    assert set(cloud.pods.pods) == {"mine"}
    assert not marker.exists()


def test_only_the_entry_of_a_closed_drain_leaves_instances_json(cloud: Any) -> None:
    closed = {
        "resource_status": "terminated",
        "termination_confirmed_at": "2027-01-01T00:01:00Z",
        "provider_instance_id": "oldpod",
    }
    drain_id = old_drain(cloud, **closed)
    entry = {"drain_id": drain_id, "ownership_ref": OLD_REF}
    others = {
        "other-id": entry,
        "no-drain": {"provider": "runpod"},
        "odd": {"drain_id": [drain_id], "ownership_ref": OLD_REF},
    }
    path = cloud.paths.instances_path
    for wrong in ({"ownership_ref": "someone"}, {"drain_id": 99}, {"drain_id": True}):
        path.write_text(json.dumps({"oldpod": entry | wrong} | others), encoding="utf-8")
        assert billed_drain(cloud, collect=True).exit_code == 0
        assert set(json.loads(path.read_text())) == {"oldpod", *others}
    path.write_text(json.dumps({"oldpod": entry} | others), encoding="utf-8")
    assert billed_drain(cloud, collect=True).exit_code == 0
    assert json.loads(path.read_text()) == others
    assert cloud.pods.calls == []
    path.write_text("broken", encoding="utf-8")
    assert billed_drain(cloud, collect=True).exit_code == 0
    assert path.read_text() == "broken"
    assert "not updated" in cloud.warnings[-1]


def test_ctrl_c_during_the_collection_can_be_resumed(cloud: Any) -> None:
    drain_id = old_drain(cloud)
    cloud.pods.write({"found": OLD_REF})

    def cut() -> None:
        raise KeyboardInterrupt

    cloud.pods.on_terminate = cut
    with pytest.raises(KeyboardInterrupt):
        billed_drain(cloud, collect=True)
    row = cloud.store.get_drain_run(drain_id)
    assert (row.resource_status, row.provider_instance_id) == ("terminating", "found")
    cloud.pods.on_terminate = lambda: None
    assert billed_drain(cloud, collect=True).exit_code == 0
    assert cloud.pods.pods == {}


def test_the_collection_needs_the_lock(cloud: Any) -> None:
    old_drain(cloud, provider_instance_id="oldpod")
    with pytest.raises(QueueLockError):
        collect_orphans(
            lock=QueueLock(cloud.paths),
            store=cloud.store,
            provider=cloud.pods,
            provider_key="runpod",
        )
    assert cloud.pods.calls == []


@pytest.mark.parametrize("collected", [True, False])
def test_the_cli_collects_with_the_real_provider_and_shows_no_key(
    cloud: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    collected: bool,
) -> None:
    keys = {
        "RUNPOD_API_KEY": "rp-secret-key",
        "HF_TOKEN": "hf-secret-token",
        "VLLM_API_KEY": "vllm-secret-key",
    }
    for name, value in keys.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(provider_session, "DrainClock", lambda: VirtualClock(200))
    drain_id = old_drain(cloud, resource_status="active", provider_instance_id="oldpod")
    # An attempt of the old drain, so that a child process (``ps``) is started.
    job_id = create_job(cloud.store)
    cloud.store.claim_next_job(drain_id=drain_id, now=ts(1))
    metadata = {"host": socket.gethostname(), "pid": os.getpid(), "start_time": "long ago"}
    cloud.store.update_attempt_runtime(job_id, 1, runner_metadata_json=metadata)
    entry = {"oldpod": {"drain_id": drain_id, "ownership_ref": OLD_REF, "api_key": None}}
    cloud.paths.instances_path.write_text(json.dumps(entry), encoding="utf-8")
    environments: list[Any] = []
    real_init = subprocess.Popen.__init__

    def popen(self: Any, *args: Any, **kwargs: Any) -> None:
        environments.append(kwargs.get("env"))
        real_init(self, *args, **kwargs)

    monkeypatch.setattr(subprocess.Popen, "__init__", popen)
    echo = " ".join(keys.values())
    api = FakeRunPod(
        rest_list=rest_page([]),
        gql_list=gql_list([]),
        terminate=httpx.Response(200, json={"data": {"podTerminate": None}})
        if collected
        else httpx.Response(401, text=echo),
        gql_pod=pod_response(None) if collected else httpx.Response(401, text=echo),
    )
    account = json.loads(api.answers["gql_list"].content)["data"]["myself"]["id"]
    with cloud.store.write_transaction() as conn:
        conn.execute(
            "UPDATE drain_runs SET summary_json = ?",
            (json.dumps({"provider": {"account_id": account}}),),
        )
    rc = cmd_queue(
        ["drain", "--db", str(cloud.paths.db_path), "--provider", "runpod"]
        + ["--reconcile-terminate-orphans"],
        provider_factory=lambda: make_provider(api),
    )
    assert api.calls[:3] == ["rest_list", "gql_list", "terminate"]
    assert "create" not in api.calls
    row = cloud.store.get_drain_run(drain_id)
    assert (rc, row.resource_status) == ((0, "terminated") if collected else (1, "cleanup_failed"))
    assert cloud.paths.instances_path.exists() is not collected
    assert cmd_queue(["status", "--db", str(cloud.paths.db_path), "--json"]) == 0
    captured = capsys.readouterr()
    (shown,) = json.loads(captured.out.splitlines()[-1])["drains"]
    assert (shown["provider_instance_id"], shown["ownership_ref"]) == ("oldpod", OLD_REF)
    assert shown["cleanup_error"] == row.cleanup_error
    assert "oldpod" in captured.err

    assert environments
    leaked = [env is None or bool(set(keys) & set(env)) for env in environments]
    assert not any(leaked)  # an environment is not printed
    cloud.store.close()
    texts = [captured.out, captured.err, caplog.text]
    texts += [
        path.read_bytes().decode("utf-8", "replace")
        for path in tmp_path.rglob("*")
        if path.is_file() and "queue.db" in str(path)
    ]
    for value in keys.values():
        assert not any(value in text for text in texts)


def test_the_option_warns_without_billing(cloud: Any) -> None:
    outcome = run_drain(
        paths=cloud.paths,
        store=cloud.store,
        provider_key="endpoint",
        provider_name="endpoint",
        build_provider=lambda **common: cloud.pods,
        endpoint_url="http://127.0.0.1:8000",
        reconcile_terminate_orphans=True,
        on_warning=cloud.warnings.append,
    )
    assert outcome.no_candidates
    assert "--reconcile-terminate-orphans has no effect" in cloud.warnings[0]
    assert cloud.pods.calls == []


# --- endpoint SIGTERM, interrupted attempts, and old inference proxies (Issue #155) ---

ENDPOINT_URL = "http://127.0.0.1:8000"


@pytest.fixture
def sigterm_sentinel() -> Any:
    previous = signal.getsignal(signal.SIGTERM)
    received: list[int] = []

    def sentinel(signum: int, frame: Any) -> None:
        del frame
        received.append(signum)

    signal.signal(signal.SIGTERM, sentinel)
    try:
        yield received, sentinel
    finally:
        signal.signal(signal.SIGTERM, previous)


class SignalRunner(FailingRunner):
    """A repo runner whose attempt stops when the drain asks it to."""

    def __init__(self, body: Any) -> None:
        self.body = body
        self.stop_requested = threading.Event()
        self.keys: list[tuple[int, int]] = []
        self.lock = threading.Lock()

    def request_stop(self) -> None:
        self.stop_requested.set()

    def run_attempt(self, request: AttemptRequest) -> AttemptOutcome:
        with self.lock:
            self.keys.append((request.job.id, request.attempt.attempt_no))
        return self.body(request)


class DockerRunner(SignalRunner):
    """A runner that makes the drain take the Docker-isolated path."""

    requires_docker = True

    def configure_docker(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs


class FakeProxySession:
    """Stands in for the real inference proxy session without Docker."""

    created: list[FakeProxySession] = []

    def __init__(self, **kwargs: Any) -> None:
        self.init_kwargs = dict(kwargs)
        self.config = kwargs.get("config")
        self.extra_secret_envs = tuple(kwargs.get("extra_secret_envs") or ())
        self.proxy_container_name = "ci-proxy-test"
        self.started = False
        self.stopped = False
        type(self).created.append(self)

    def start(self) -> Any:
        self.started = True
        return SimpleNamespace(container_name=self.proxy_container_name)

    def stop(self) -> dict[str, bool]:
        self.stopped = True
        return {"container_removed": True, "network_removed": True}

    def add_extra_secret_envs(self, names: Any) -> None:
        del names


def _endpoint_provider() -> Any:
    return SimpleNamespace()


def run_endpoint(paths: Any, store: SqliteQueueStore, runner: Any, **kwargs: Any) -> DrainOutcome:
    return run_drain(
        paths=paths,
        store=store,
        provider_key="endpoint",
        provider_name="endpoint",
        build_provider=_endpoint_provider,
        runner_factory=lambda mode: runner,
        endpoint_url=ENDPOINT_URL,
        **kwargs,
    )


def _install_docker_drain(monkeypatch: pytest.MonkeyPatch) -> None:
    pinned = PinnedImage(
        image_ref="test-image:tag",
        image_id="sha256:" + "a" * 64,
        architecture="amd64",
        os="linux",
    )
    FakeProxySession.created = []
    monkeypatch.setattr(drain_module, "inspect_and_pin_image", lambda *a, **k: pinned)
    monkeypatch.setattr(
        drain_module,
        "preflight_strict_isolation",
        lambda **kwargs: IsolationPreflight(
            method="gateway_mode_ipv4_isolated", gateway_mode_ipv4_isolated=True
        ),
    )
    monkeypatch.setattr(drain_module, "_docker_total_memory", lambda config, secrets: None)
    monkeypatch.setattr(drain_module, "_resolve_host_addresses", lambda host, port: ("127.0.0.1",))
    monkeypatch.setattr(drain_module, "DrainProxySession", FakeProxySession)
    monkeypatch.setattr(drain_module, "_remove_marked_proxies", lambda *a, **k: True)
    monkeypatch.setattr(
        docker_base,
        "_run_docker_text",
        lambda *a, **k: pytest.fail("unexpected Docker call"),
    )


def _stopped_after_signal(
    runner: SignalRunner,
    number: int,
    *,
    before_stop: Any = None,
) -> Any:
    def body(request: AttemptRequest) -> AttemptOutcome:
        if before_stop is not None:
            before_stop(request)
        os.kill(os.getpid(), number)
        if not runner.stop_requested.wait(2.0):
            raise AssertionError("the drain did not stop the attempt")
        raise AttemptInterruptedError("cut")

    runner.body = body
    return body


def test_endpoint_sigterm_stops_claiming_and_requeues_the_interrupted_job(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    sigterm_sentinel: Any,
) -> None:
    received, sentinel = sigterm_sentinel
    monkeypatch.setattr(drain_module, "WORKER_STOP_TIMEOUT_SECONDS", 1.0)
    paths = resolve_queue_paths(tmp_path / "queue.db")
    reclaimed: list[str] = []
    monkeypatch.setattr(
        drain_module,
        "reclaim_owned_docker_resources",
        lambda metadata, **kwargs: reclaimed.append(metadata["ownership"]) or True,
    )
    with SqliteQueueStore(paths.db_path) as store:
        first = create_job(store)
        second = create_job(store)
        runner = SignalRunner(lambda request: success(request))

        def before_stop(request: AttemptRequest) -> None:
            store.update_attempt_runtime(
                request.job.id,
                request.attempt.attempt_no,
                runner_metadata_json={
                    "ownership": "own-1",
                    "edit_container": "ci-edit-1",
                    "network_name": "ci-net-1",
                },
            )

        _stopped_after_signal(runner, signal.SIGTERM, before_stop=before_stop)
        outcome = run_endpoint(paths, store, runner)
        assert (outcome.exit_code, outcome.stop_reason) == (143, "sigterm")
        assert (outcome.processed, outcome.failed, outcome.claimed) == (0, 0, 1)
        assert runner.keys == [(first, 1)]
        job = store.get_job(first)
        assert (job.status, job.attempt_count) == ("retry_pending", 1)
        assert store.get_attempt(first, 1).status == "interrupted"
        assert store.get_job(second).status == "queued"
        assert store.get_job(second).attempt_count == 0
        assert reclaimed == ["own-1"]
        (record,) = store.list_drain_runs()
        assert (record.status, record.stop_reason) == ("interrupted", "sigterm")
        summary = json.loads(
            (paths.drains_dir / str(record.id) / "summary.json").read_text(encoding="utf-8")
        )
        assert (summary["status"], summary["stop_reason"]) == ("interrupted", "sigterm")
        assert signal.getsignal(signal.SIGTERM) is sentinel
        assert received == []

        next_runner = SignalRunner(success)
        next_outcome = run_endpoint(paths, store, next_runner)
        assert next_outcome.exit_code == 0
        assert sorted(next_runner.keys) == [(first, 2), (second, 1)]
        assert store.get_job(first).status == "review_ready"
        assert store.get_job(second).status == "review_ready"


@pytest.mark.parametrize("case", ["spent", "cleanup", "policy"])
def test_endpoint_sigterm_fails_the_interrupted_job_in_three_cases(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    sigterm_sentinel: Any,
    case: str,
) -> None:
    _, sentinel = sigterm_sentinel
    monkeypatch.setattr(drain_module, "WORKER_STOP_TIMEOUT_SECONDS", 1.0)
    paths = resolve_queue_paths(tmp_path / "queue.db")
    if case == "cleanup":
        monkeypatch.setattr(
            drain_module, "reclaim_owned_docker_resources", lambda *args, **kwargs: False
        )
    with SqliteQueueStore(paths.db_path) as store:
        job_id = create_job(store, max_attempts=1 if case == "spent" else 2)
        runner = SignalRunner(lambda request: success(request))

        def before_stop(request: AttemptRequest) -> None:
            if case == "cleanup":
                store.update_attempt_runtime(
                    request.job.id,
                    request.attempt.attempt_no,
                    runner_metadata_json={
                        "ownership": "own-1",
                        "edit_container": "ci-edit-1",
                        "network_name": "ci-net-1",
                    },
                )

        _stopped_after_signal(runner, signal.SIGTERM, before_stop=before_stop)
        outcome = run_endpoint(
            paths,
            store,
            runner,
            reconcile_policy="fail" if case == "policy" else "requeue",
        )
        assert (outcome.exit_code, outcome.stop_reason) == (143, "sigterm")
        job = store.get_job(job_id)
        assert (job.status, job.attempt_count) == ("failed", 1)
        assert store.get_attempt(job_id, 1).status == "interrupted"
        if case == "cleanup":
            assert "Docker cleanup was not confirmed" in (job.last_error or "")
        (record,) = store.list_drain_runs()
        assert (record.status, record.stop_reason) == ("interrupted", "sigterm")
        assert signal.getsignal(signal.SIGTERM) is sentinel


def test_endpoint_ctrl_c_still_fails_and_keeps_sigint(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    sigterm_sentinel: Any,
) -> None:
    _, sentinel = sigterm_sentinel
    previous_int = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    monkeypatch.setattr(drain_module, "WORKER_STOP_TIMEOUT_SECONDS", 1.0)
    paths = resolve_queue_paths(tmp_path / "queue.db")
    try:
        with SqliteQueueStore(paths.db_path) as store:
            job_id = create_job(store, max_attempts=2)
            runner = SignalRunner(lambda request: success(request))
            during: list[Any] = []

            def body(request: AttemptRequest) -> AttemptOutcome:
                during.append(signal.getsignal(signal.SIGINT))
                os.kill(os.getpid(), signal.SIGINT)
                if not runner.stop_requested.wait(2.0):
                    raise AssertionError("the drain did not stop the attempt")
                raise AttemptInterruptedError("cut")

            runner.body = body
            with pytest.raises(KeyboardInterrupt):
                run_endpoint(paths, store, runner)
            assert during == [signal.default_int_handler]
            job = store.get_job(job_id)
            assert (job.status, job.attempt_count) == ("failed", 1)
            assert store.get_attempt(job_id, 1).status == "interrupted"
            assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
            assert signal.getsignal(signal.SIGTERM) is sentinel
    finally:
        signal.signal(signal.SIGINT, previous_int)


def test_endpoint_sigterm_just_before_waiting_is_not_missed(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    sigterm_sentinel: Any,
) -> None:
    _, sentinel = sigterm_sentinel
    monkeypatch.setattr(drain_module, "WORKER_STOP_TIMEOUT_SECONDS", 1.0)
    sent: list[bool] = []
    wait_calls: list[bool] = []
    real_wait = WakeSignal.wait

    def wait(self: WakeSignal, timeout: float | None = None) -> bool:
        wait_calls.append(True)
        if not sent:
            sent.append(True)
            signal.raise_signal(signal.SIGTERM)
        return real_wait(self, timeout)

    monkeypatch.setattr(WakeSignal, "wait", wait)
    paths = resolve_queue_paths(tmp_path / "queue.db")
    with SqliteQueueStore(paths.db_path) as store:
        job_id = create_job(store, max_attempts=2)
        runner = SignalRunner(lambda request: success(request))

        def body(request: AttemptRequest) -> AttemptOutcome:
            if not runner.stop_requested.wait(2.0):
                raise AssertionError("the drain did not stop the attempt")
            raise AttemptInterruptedError("cut")

        runner.body = body
        outcome = run_endpoint(paths, store, runner)
        assert sent == [True] and wait_calls == [True]
        assert (outcome.exit_code, outcome.stop_reason) == (143, "sigterm")
        assert store.get_job(job_id).status == "retry_pending"
        assert signal.getsignal(signal.SIGTERM) is sentinel


def test_endpoint_sigterm_fails_a_worker_that_does_not_stop_before_the_deadline(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    sigterm_sentinel: Any,
) -> None:
    _, sentinel = sigterm_sentinel
    monkeypatch.setattr(drain_module, "WORKER_STOP_TIMEOUT_SECONDS", 0.1)
    paths = resolve_queue_paths(tmp_path / "queue.db")
    with SqliteQueueStore(paths.db_path) as store:
        job_id = create_job(store, max_attempts=2)
        release = threading.Event()
        finished = threading.Event()
        runner = SignalRunner(lambda request: success(request))

        def body(request: AttemptRequest) -> AttemptOutcome:
            try:
                os.kill(os.getpid(), signal.SIGTERM)
                release.wait(5.0)
                raise AttemptInterruptedError("late")
            finally:
                finished.set()

        runner.body = body
        try:
            outcome = run_endpoint(paths, store, runner)
        finally:
            release.set()
        assert finished.wait(2.0)
        assert (outcome.exit_code, outcome.stop_reason) == (143, "sigterm")
        job = store.get_job(job_id)
        assert (job.status, job.attempt_count) == ("failed", 1)
        assert "did not stop" in (job.last_error or "")
        assert store.get_attempt(job_id, 1).status == "interrupted"
        assert signal.getsignal(signal.SIGTERM) is sentinel


def test_endpoint_sigterm_fails_when_ctrl_c_cuts_the_stop_deadline(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    sigterm_sentinel: Any,
) -> None:
    _, sentinel = sigterm_sentinel
    previous_int = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    monkeypatch.setattr(drain_module, "WORKER_STOP_TIMEOUT_SECONDS", 30.0)
    in_finish_stop = threading.Event()
    real_finish = drain_module._AttemptScheduler.finish_stop

    def finish_stop(self: Any, timeout: float) -> None:
        in_finish_stop.set()
        real_finish(self, timeout)

    monkeypatch.setattr(drain_module._AttemptScheduler, "finish_stop", finish_stop)
    paths = resolve_queue_paths(tmp_path / "queue.db")
    try:
        with SqliteQueueStore(paths.db_path) as store:
            job_id = create_job(store, max_attempts=2)
            release = threading.Event()
            finished = threading.Event()
            runner = SignalRunner(lambda request: success(request))

            def body(request: AttemptRequest) -> AttemptOutcome:
                try:
                    os.kill(os.getpid(), signal.SIGTERM)
                    if not in_finish_stop.wait(5.0):
                        raise AssertionError("finish_stop was not reached")
                    time.sleep(0.1)
                    os.kill(os.getpid(), signal.SIGINT)
                    release.wait(5.0)
                    raise AttemptInterruptedError("late")
                finally:
                    finished.set()

            runner.body = body
            try:
                outcome = run_endpoint(paths, store, runner)
            finally:
                release.set()
            assert finished.wait(2.0)
            assert (outcome.exit_code, outcome.stop_reason) == (143, "sigterm")
            job = store.get_job(job_id)
            assert (job.status, job.attempt_count) == ("failed", 1)
            assert "did not stop" in (job.last_error or "")
            assert store.get_attempt(job_id, 1).status == "interrupted"
            assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
            assert signal.getsignal(signal.SIGTERM) is sentinel
    finally:
        signal.signal(signal.SIGINT, previous_int)


def test_container_gate_does_not_refuse_a_late_job_when_old_proxies_are_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job = SimpleNamespace(
        id=1,
        target_mode="container",
        image_digest="sha256:" + "a" * 64,
    )
    monkeypatch.setattr(drain_module, "_job_refusal", lambda job, length: None)
    monkeypatch.setattr(drain_module, "check_job_agent_network", lambda job: False)

    def gate(old_proxies_gone: bool | None) -> Any:
        return drain_module._ContainerJobGate(
            store=SimpleNamespace(),
            policy_checker=lambda job: (True, ("x",)),
            context_length=None,
            harbor_checked=True,
            accepted=(),
            package_proxy=True,
            old_proxies_gone=old_proxies_gone,
        )

    assert gate(None)._check(job) is None
    assert gate(True)._check(job) is None
    assert gate(False)._check(job) == drain_module.OLD_PROXY_LEFT


def test_endpoint_sigterm_after_all_jobs_finished_is_143(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    sigterm_sentinel: Any,
) -> None:
    _, sentinel = sigterm_sentinel
    real_run = drain_module._AttemptScheduler.run

    def run(self: Any) -> None:
        real_run(self)
        signal.raise_signal(signal.SIGTERM)

    monkeypatch.setattr(drain_module._AttemptScheduler, "run", run)
    paths = resolve_queue_paths(tmp_path / "queue.db")
    with SqliteQueueStore(paths.db_path) as store:
        job_id = create_job(store)
        runner = SignalRunner(success)
        outcome = run_endpoint(paths, store, runner)
        assert (outcome.exit_code, outcome.stop_reason) == (143, "sigterm")
        assert (outcome.processed, outcome.failed, outcome.claimed) == (1, 0, 1)
        assert store.get_job(job_id).status == "review_ready"
        (record,) = store.list_drain_runs()
        assert (record.status, record.stop_reason) == ("interrupted", "sigterm")
        assert signal.getsignal(signal.SIGTERM) is sentinel


def test_endpoint_sigterm_during_proxy_cleanup_is_not_cut(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    sigterm_sentinel: Any,
) -> None:
    _, sentinel = sigterm_sentinel
    _install_docker_drain(monkeypatch)
    real_stop = FakeProxySession.stop

    def stop(self: FakeProxySession) -> dict[str, bool]:
        result = real_stop(self)
        os.kill(os.getpid(), signal.SIGTERM)
        return result

    monkeypatch.setattr(FakeProxySession, "stop", stop)
    monkeypatch.setattr(drain_module, "WORKER_STOP_TIMEOUT_SECONDS", 1.0)
    paths = resolve_queue_paths(tmp_path / "queue.db")
    with SqliteQueueStore(paths.db_path) as store:
        job_id = create_job(store, docker_image="test-image:tag", max_attempts=2)
        runner = DockerRunner(lambda request: success(request))
        _stopped_after_signal(runner, signal.SIGTERM)
        outcome = run_endpoint(
            paths,
            store,
            runner,
            docker_config=DockerIsolationConfig(docker_bin="missing-docker"),
            proxy_image="test-image:tag",
        )
        assert (outcome.exit_code, outcome.stop_reason) == (143, "sigterm")
        (session,) = FakeProxySession.created
        assert session.started and session.stopped
        assert store.get_job(job_id).status == "retry_pending"
        assert store.get_attempt(job_id, 1).status == "interrupted"
        (record,) = store.list_drain_runs()
        assert (record.status, record.stop_reason) == ("interrupted", "sigterm")
        assert signal.getsignal(signal.SIGTERM) is sentinel


def test_endpoint_startup_sigterm_after_reconcile_stops_before_claim(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    sigterm_sentinel: Any,
) -> None:
    _, sentinel = sigterm_sentinel
    real_reconcile = QueueLock.reconcile

    def reconcile_after(self: QueueLock, store: SqliteQueueStore, **kwargs: Any) -> Any:
        result = real_reconcile(self, store, **kwargs)
        signal.raise_signal(signal.SIGTERM)
        return result

    monkeypatch.setattr(QueueLock, "reconcile", reconcile_after)
    paths = resolve_queue_paths(tmp_path / "queue.db")
    with SqliteQueueStore(paths.db_path) as store:
        job_id = create_job(store)
        runner = SignalRunner(success)
        outcome = run_endpoint(paths, store, runner)
        assert (outcome.exit_code, outcome.stop_reason) == (143, "sigterm")
        assert runner.keys == []
        job = store.get_job(job_id)
        assert (job.status, job.attempt_count) == ("queued", 0)
        assert store.list_drain_runs() == []
        assert signal.getsignal(signal.SIGTERM) is sentinel


def test_endpoint_startup_sigterm_during_proxy_start_cleans_the_proxy(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    sigterm_sentinel: Any,
) -> None:
    _, sentinel = sigterm_sentinel
    _install_docker_drain(monkeypatch)
    real_start = FakeProxySession.start

    def start(self: FakeProxySession) -> Any:
        result = real_start(self)
        signal.raise_signal(signal.SIGTERM)
        return result

    monkeypatch.setattr(FakeProxySession, "start", start)
    paths = resolve_queue_paths(tmp_path / "queue.db")
    with SqliteQueueStore(paths.db_path) as store:
        job_id = create_job(store, docker_image="test-image:tag")
        runner = DockerRunner(success)
        outcome = run_endpoint(
            paths,
            store,
            runner,
            docker_config=DockerIsolationConfig(docker_bin="missing-docker"),
            proxy_image="test-image:tag",
        )
        assert (outcome.exit_code, outcome.stop_reason) == (143, "sigterm")
        (session,) = FakeProxySession.created
        assert session.started and session.stopped
        assert runner.keys == []
        assert store.get_job(job_id).status == "queued"
        assert store.list_drain_runs() == []
        assert signal.getsignal(signal.SIGTERM) is sentinel


def test_endpoint_startup_sigterm_before_the_drain_row_cleans_the_proxy(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    sigterm_sentinel: Any,
) -> None:
    _, sentinel = sigterm_sentinel
    _install_docker_drain(monkeypatch)
    real_update = SqliteQueueStore.update_job

    def update_job(self: SqliteQueueStore, job_id: int, **fields: Any) -> Any:
        result = real_update(self, job_id, **fields)
        if "image_digest" in fields:
            signal.raise_signal(signal.SIGTERM)
        return result

    monkeypatch.setattr(SqliteQueueStore, "update_job", update_job)
    paths = resolve_queue_paths(tmp_path / "queue.db")
    with SqliteQueueStore(paths.db_path) as store:
        job_id = create_job(store, docker_image="test-image:tag", image_digest=None)
        runner = DockerRunner(success)
        outcome = run_endpoint(
            paths,
            store,
            runner,
            docker_config=DockerIsolationConfig(docker_bin="missing-docker"),
            proxy_image="test-image:tag",
        )
        assert (outcome.exit_code, outcome.stop_reason) == (143, "sigterm")
        (session,) = FakeProxySession.created
        assert session.started and session.stopped
        assert runner.keys == []
        job = store.get_job(job_id)
        assert (job.status, job.attempt_count) == ("queued", 0)
        assert store.list_drain_runs() == []
        assert signal.getsignal(signal.SIGTERM) is sentinel


def test_endpoint_signal_is_not_installed_in_other_threads_or_when_ignored(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous = signal.getsignal(signal.SIGTERM)
    sentinel = lambda signum, frame: None  # noqa: E731
    signal.signal(signal.SIGTERM, sentinel)
    try:
        paths = resolve_queue_paths(tmp_path / "queue.db")
        with SqliteQueueStore(paths.db_path) as store:
            create_job(store)
            seen: list[Any] = []

            def body(request: AttemptRequest) -> AttemptOutcome:
                seen.append(signal.getsignal(signal.SIGTERM))
                return success(request)

            runner = SignalRunner(body)
            outcomes: list[DrainOutcome] = []
            errors: list[BaseException] = []

            def run_in_thread() -> None:
                try:
                    outcomes.append(run_endpoint(paths, store, runner))
                except BaseException as exc:  # pragma: no cover - diagnostic path
                    errors.append(exc)

            thread = threading.Thread(target=run_in_thread)
            thread.start()
            thread.join(10.0)
            assert not thread.is_alive() and not errors
            assert outcomes[0].exit_code == 0
            assert seen == [sentinel]
            assert signal.getsignal(signal.SIGTERM) is sentinel
    finally:
        signal.signal(signal.SIGTERM, previous)

    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        paths = resolve_queue_paths(tmp_path / "ignored.db")
        with SqliteQueueStore(paths.db_path) as store:
            create_job(store)
            in_runner: list[Any] = []

            def body_ignored(request: AttemptRequest) -> AttemptOutcome:
                in_runner.append(signal.getsignal(signal.SIGTERM))
                return success(request)

            assert run_endpoint(paths, store, SignalRunner(body_ignored)).exit_code == 0
            assert in_runner == [signal.SIG_IGN]
            assert signal.getsignal(signal.SIGTERM) is signal.SIG_IGN
    finally:
        signal.signal(signal.SIGTERM, previous)


def test_remove_marked_proxies_removes_only_the_same_mark_and_managed_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mark = "queue-same"
    managed = {"managed_by": "commandinfer"}
    containers = {
        "same": {**managed, "commandinfer.batch_id": mark},
        "other": {**managed, "commandinfer.batch_id": "queue-other"},
        "plain": {**managed},
    }
    networks = {
        "net-same": {**managed, "commandinfer.batch_id": mark},
        "net-other": {**managed, "commandinfer.batch_id": "queue-other"},
        "net-plain": {**managed},
    }

    def run(argv: Any, *, env: Any, timeout: Any) -> Any:
        del env, timeout
        args = list(argv[1:])
        if args[:2] == ["ps", "-a"]:
            key, _, value = args[-1].removeprefix("label=").partition("=")
            return docker_base._DockerResult(
                0,
                "\n".join(name for name, labels in containers.items() if labels.get(key) == value)
                + "\n",
            )
        if args[:2] == ["network", "ls"]:
            key, _, value = args[-1].removeprefix("label=").partition("=")
            return docker_base._DockerResult(
                0,
                "\n".join(name for name, labels in networks.items() if labels.get(key) == value)
                + "\n",
            )
        if args[0] == "inspect":
            return docker_base._DockerResult(0, json.dumps(containers[args[-1]]) + "\n")
        if args[:2] == ["network", "inspect"]:
            return docker_base._DockerResult(0, json.dumps(networks[args[-1]]) + "\n")
        if args[0] == "rm":
            containers.pop(args[-1])
            return docker_base._DockerResult(0, "")
        if args[:2] == ["network", "rm"]:
            networks.pop(args[-1])
            return docker_base._DockerResult(0, "")
        raise AssertionError(f"unexpected docker call: {argv}")

    monkeypatch.setattr(docker_base, "_run_docker_text", run)
    assert drain_module._remove_marked_proxies(mark, docker_bin="docker", env={}, timeout=1.0)
    assert set(containers) == {"other", "plain"}
    assert set(networks) == {"net-other", "net-plain"}


def test_repo_only_drain_removes_old_proxies_once_before_its_own_proxy(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_docker_drain(monkeypatch)
    events: list[tuple[str, int]] = []

    def remove(mark: str, **kwargs: Any) -> bool:
        del kwargs
        assert mark == drain_module._proxy_mark(paths)
        assert FakeProxySession.created == []
        events.append((mark, len(FakeProxySession.created)))
        return True

    paths = resolve_queue_paths(tmp_path / "queue.db")
    monkeypatch.setattr(drain_module, "_remove_marked_proxies", remove)
    with SqliteQueueStore(paths.db_path) as store:
        job_id = create_job(store, docker_image="test-image:tag")
        runner = DockerRunner(success)
        outcome = run_endpoint(
            paths,
            store,
            runner,
            docker_config=DockerIsolationConfig(docker_bin="missing-docker"),
            proxy_image="test-image:tag",
        )
        assert outcome.exit_code == 0
        assert events == [(drain_module._proxy_mark(paths), 0)]
        (session,) = FakeProxySession.created
        assert session.init_kwargs["batch_id"] == events[0][0]
        assert session.started and session.stopped
        assert store.get_job(job_id).status == "review_ready"


@pytest.mark.parametrize("failure", ["false", "error"])
def test_repo_only_drain_warns_and_continues_when_removal_is_unconfirmed(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    _install_docker_drain(monkeypatch)
    calls: list[str] = []

    def remove(mark: str, **kwargs: Any) -> bool:
        del kwargs
        calls.append(mark)
        if failure == "error":
            raise OSError("no docker")
        return False

    monkeypatch.setattr(drain_module, "_remove_marked_proxies", remove)
    paths = resolve_queue_paths(tmp_path / "queue.db")
    warnings: list[str] = []
    with SqliteQueueStore(paths.db_path) as store:
        job_id = create_job(store, docker_image="test-image:tag")
        runner = DockerRunner(success)
        outcome = run_endpoint(
            paths,
            store,
            runner,
            docker_config=DockerIsolationConfig(docker_bin="missing-docker"),
            proxy_image="test-image:tag",
            on_warning=warnings.append,
        )
        assert outcome.exit_code == 0
        assert calls == [drain_module._proxy_mark(paths)]
        assert sum("proxy of an earlier drain" in message for message in warnings) == 1
        assert store.get_job(job_id).status == "review_ready"
        (session,) = FakeProxySession.created
        assert session.started and session.stopped


def test_a_drain_with_no_jobs_does_not_call_docker_for_old_proxies(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        drain_module,
        "_remove_marked_proxies",
        lambda *args, **kwargs: pytest.fail("Docker was called for an empty queue"),
    )
    monkeypatch.setattr(
        docker_base,
        "_run_docker_text",
        lambda *args, **kwargs: pytest.fail("Docker was called for an empty queue"),
    )
    paths = resolve_queue_paths(tmp_path / "queue.db")
    with SqliteQueueStore(paths.db_path) as store:
        runner = SignalRunner(success)
        outcome = run_endpoint(paths, store, runner)
        assert outcome.exit_code == 0
        assert outcome.no_candidates
        assert store.list_drain_runs() == []


def test_reclaim_hook_does_not_remove_proxies_after_own_proxy_started(
    tmp_path: Path,
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_docker_drain(monkeypatch)
    removals: list[str] = []
    cleaned: list[str] = []
    monkeypatch.setattr(
        drain_module,
        "_remove_marked_proxies",
        lambda mark, **kwargs: removals.append(mark) or True,
    )
    monkeypatch.setattr(
        drain_module,
        "reclaim_owned_docker_resources",
        lambda metadata, **kwargs: cleaned.append(metadata["ownership"]) or True,
    )
    monkeypatch.setattr(
        drain_module.vllm_proxy,
        "disconnect_container_from_network",
        lambda *args, **kwargs: True,
    )
    paths = resolve_queue_paths(tmp_path / "queue.db")
    with SqliteQueueStore(paths.db_path) as store:
        create_job(store, docker_image="test-image:tag")
        runner = DockerRunner(success)

        def body(request: AttemptRequest) -> AttemptOutcome:
            store.update_attempt_runtime(
                request.job.id,
                request.attempt.attempt_no,
                runner_metadata_json={
                    "ownership": "own-1",
                    "proxy_container": "ci-proxy-test",
                    "network_name": "ci-net-1",
                    RUNNER_METADATA_PACKAGE_PROXY: "pkg-1",
                },
            )
            raise KeyboardInterrupt

        runner.body = body
        with pytest.raises(KeyboardInterrupt):
            run_endpoint(
                paths,
                store,
                runner,
                docker_config=DockerIsolationConfig(docker_bin="missing-docker"),
                proxy_image="test-image:tag",
            )
        assert removals == [drain_module._proxy_mark(paths)]
        assert cleaned == ["own-1"]
        (session,) = FakeProxySession.created
        assert session.init_kwargs["batch_id"] == removals[0]
        assert session.stopped
