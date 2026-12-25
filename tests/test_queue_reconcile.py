"""Tests for the database drain lock and crash reconciliation (Issue #50)."""

from __future__ import annotations

import fcntl
import json
import os
import socket
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from commandinfer.jobqueue import lock as lock_module, store as store_module
from commandinfer.jobqueue.lock import (
    IDENTITY_FILENAME,
    QueueLock,
    QueueLockError,
    QueuePathError,
    default_process_probe,
    reconcile,
    resolve_queue_paths,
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
