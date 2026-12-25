"""Tests for the SQLite QueueStore (Issue #50, Phase 1a)."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

import pytest

from commandinfer.jobqueue.store import (
    ConflictError,
    InvalidTransitionError,
    JobNotFoundError,
    QueueStore,
    QueueStoreError,
    SqliteQueueStore,
)

NOW = "2026-01-01T00:00:00Z"
SHA = "a" * 40
DIGEST = "sha256:" + "b" * 64
PATCH_SHA = "c" * 64
PATCH_BYTES = 12


def ts(second: int) -> str:
    return f"2026-01-01T00:00:{second:02d}Z"


def write_registry(
    config_dir: Path,
    *,
    version: int = 1,
    url: str = "http://127.0.0.1:8000",
    admin_verified_local: bool = True,
    extra: dict[str, Any] | None = None,
) -> Path:
    payload: dict[str, Any] = {
        "version": version,
        "destinations": {
            "local-inference": {
                "url": url,
                "kind": "inference",
                "locality": "local",
                "owner": "admin",
                "route": "direct",
                "admin_verified_local": admin_verified_local,
            }
        },
    }
    if extra:
        payload["destinations"].update(extra)
    path = config_dir / "destinations.yaml"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.fixture
def registry(isolate_commandinfer_config_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.delenv("KEV_ENABLED", raising=False)
    write_registry(isolate_commandinfer_config_dir)
    return isolate_commandinfer_config_dir


@pytest.fixture
def store(tmp_path: Path, registry: Path) -> SqliteQueueStore:
    with SqliteQueueStore(tmp_path / "queue.db") as opened:
        yield opened


def create_job(store: SqliteQueueStore, **overrides: Any) -> int:
    fields: dict[str, Any] = {
        "target_mode": "repo",
        "repo_path": "/repo",
        "prompt": "fix the bug",
        "agent_harness": "cmd",
        "base_sha": SHA,
        "image_digest": DIGEST,
        "created_at": NOW,
        "updated_at": NOW,
    }
    fields.update(overrides)
    return store.create_job(**fields)


def new_drain(store: SqliteQueueStore, **overrides: Any) -> int:
    fields: dict[str, Any] = {
        "status": "running",
        "resource_status": "none",
        "started_at": NOW,
    }
    fields.update(overrides)
    return store.record_drain_run(**fields)


def result_doc(**trusted_overrides: Any) -> dict[str, Any]:
    trusted: dict[str, Any] = {
        "exit_code": 0,
        "patch_extracted": True,
        "patch_bytes": PATCH_BYTES,
        "patch_sha256": PATCH_SHA,
        "verify_executed": True,
        "verify_passed": True,
        "verify_exit_code": 0,
        "verify_start_failed": False,
        "security_passed": True,
        "security_violations": [],
        "inference_requests": 1,
        "agent_executed_after_last_edit": True,
        "interrupted": False,
        "deadline_exceeded": False,
        "config_error": False,
        "oom": False,
    }
    trusted.update(trusted_overrides)
    return {
        "schema_version": "1.0",
        "stop_reason": "completed",
        "stop_class": "completed",
        "summary": "ok",
        "notes": [],
        "trusted": trusted,
    }


def test_queue_store_protocol_and_crud(store: SqliteQueueStore) -> None:
    assert isinstance(store, QueueStore)
    first = create_job(store, priority=1, tags_json=["a"])
    second = create_job(store, priority=5, prompt="another")
    job = store.get_job(first)
    assert job.status == "queued"
    assert job.data_policy == "local_only"
    assert job.attempt_count == 0
    assert job.max_attempts == 2
    assert job.tags_json == '["a"]'
    assert [item.id for item in store.list_jobs()] == [second, first]
    assert [item.id for item in store.list_jobs(status="queued")] == [second, first]
    assert store.list_jobs(status="failed") == []

    updated = store.update_job(first, now=ts(1), priority=10, prompt="updated")
    assert updated.priority == 10
    assert updated.prompt == "updated"
    assert updated.updated_at == ts(1)
    with pytest.raises(QueueStoreError):
        store.update_job(first, unknown_field=1)
    with pytest.raises(QueueStoreError):
        store.update_job(first, status="failed")
    with pytest.raises(QueueStoreError):
        store.update_job(first, applied_commit="abc")
    with pytest.raises(QueueStoreError):
        store.update_job(first, now=NOW, priority=11)
    with pytest.raises(QueueStoreError):
        store.update_job(first, now=ts(2), data_policy="nope")
    with pytest.raises(JobNotFoundError):
        store.get_job(999)

    with pytest.raises(InvalidTransitionError):
        store.create_job(
            prompt="p",
            agent_harness="cmd",
            target_mode="repo",
            repo_path="/repo",
            base_sha=SHA,
            image_digest=DIGEST,
            status="failed",
        )
    with pytest.raises(QueueStoreError):
        store.create_job(
            prompt="p",
            agent_harness="cmd",
            target_mode="repo",
            base_sha=SHA,
            image_digest=DIGEST,
        )


def test_drain_run_and_resource_status_persistence(store: SqliteQueueStore) -> None:
    drain_id = new_drain(store)
    drain = store.get_drain_run(drain_id)
    assert drain.status == "running"
    assert drain.resource_status == "none"

    provisioning = store.update_drain_resource_status(
        drain_id, resource_status="provisioning", ownership_ref="owner-1"
    )
    assert provisioning.resource_status == "provisioning"
    assert provisioning.ownership_ref == "owner-1"
    active = store.update_drain_resource_status(
        drain_id, resource_status="active", provider_instance_id="pod-1"
    )
    assert active.resource_status == "active"
    assert active.provider_instance_id == "pod-1"
    assert [item.id for item in store.list_unreclaimed_resources()] == [drain_id]

    with pytest.raises(InvalidTransitionError):
        store.update_drain_resource_status(drain_id, resource_status="none")
    with pytest.raises(QueueStoreError):
        store.update_drain_resource_status(drain_id, resource_status="cleanup_failed")
    cleanup = store.update_drain_resource_status(
        drain_id, resource_status="cleanup_failed", cleanup_error="terminate timed out"
    )
    assert cleanup.cleanup_error == "terminate timed out"
    terminating = store.update_drain_resource_status(drain_id, resource_status="terminating")
    assert terminating.resource_status == "terminating"
    with pytest.raises(QueueStoreError):
        store.update_drain_resource_status(drain_id, resource_status="terminated")
    terminated = store.update_drain_resource_status(
        drain_id, resource_status="terminated", termination_confirmed_at=ts(1)
    )
    assert terminated.resource_status == "terminated"
    assert terminated.termination_confirmed_at == ts(1)
    assert store.list_unreclaimed_resources() == []
    with pytest.raises(InvalidTransitionError):
        store.update_drain_resource_status(drain_id, resource_status="active")

    fresh = new_drain(store, started_at=ts(1))
    with pytest.raises(InvalidTransitionError):
        store.update_drain_resource_status(fresh, resource_status="active", ownership_ref="owner-2")
    with pytest.raises(QueueStoreError):
        store.record_drain_run(status="running", resource_status="none", provider_instance_id="pod")
    with pytest.raises(QueueStoreError):
        store.record_drain_run(status="completed")
    with pytest.raises(QueueStoreError):
        store.record_drain_run(status="running", resource_status="active")
    with pytest.raises(QueueStoreError):
        store.record_drain_run(
            status="running",
            resource_status="active",
            ownership_ref="owner-3",
            termination_confirmed_at=ts(2),
        )

    finished = store.finish_drain_run(fresh, status="failed", finished_at=ts(2), stop_reason="boom")
    assert finished.status == "failed"
    assert finished.stop_reason == "boom"
    assert finished.finished_at == ts(2)
    with pytest.raises(InvalidTransitionError):
        store.finish_drain_run(fresh, status="failed", finished_at=ts(3))

    retained = new_drain(
        store,
        status="completed",
        finished_at=ts(3),
        resource_status="active",
        ownership_ref="owner-4",
    )
    assert [item.id for item in store.list_unreclaimed_resources()] == [retained]
    assert store.get_drain_run(retained).resource_status == "active"


def test_cancel_transitions(store: SqliteQueueStore) -> None:
    drain_id = new_drain(store)
    job_id = create_job(store)
    cancelled = store.cancel_job(job_id, now=ts(1), reason="user cancel")
    assert cancelled.status == "cancelled"
    assert cancelled.last_error == "user cancel"
    with pytest.raises(InvalidTransitionError):
        store.cancel_job(job_id, now=ts(2))
    assert store.claim_next_job(drain_id=drain_id, now=ts(2)) is None

    retry_job = create_job(store)
    attempt = store.claim_next_job(drain_id=drain_id, now=ts(3))
    assert attempt is not None and attempt.job_id == retry_job
    store.complete_attempt(
        retry_job, 1, target_status="retry_pending", retry_reason="empty_patch", now=ts(4)
    )
    assert store.get_job(retry_job).status == "retry_pending"
    cancelled2 = store.cancel_job(retry_job, now=ts(5))
    assert cancelled2.status == "cancelled"

    running_job = create_job(store)
    store.claim_next_job(drain_id=drain_id, now=ts(6))
    assert store.get_job(running_job).status == "running"
    with pytest.raises(InvalidTransitionError):
        store.cancel_job(running_job, now=ts(7))


def test_retry_job_raises_max_attempts_without_resetting_attempt_count(
    store: SqliteQueueStore,
) -> None:
    drain_id = new_drain(store)
    job_id = create_job(store, max_attempts=2)
    attempt = store.claim_next_job(drain_id=drain_id, now=ts(1))
    assert attempt is not None and attempt.attempt_no == 1
    store.complete_attempt(job_id, 1, target_status="failed", last_error="nope", now=ts(2))
    for bad in (True, False, 0, -1, 1.5, "1"):
        with pytest.raises(ValueError):
            store.retry_job(job_id, extra_attempts=bad, now=ts(2))
    retried = store.retry_job(job_id, extra_attempts=1, now=ts(3))
    assert retried.status == "queued"
    assert retried.attempt_count == 1
    assert retried.max_attempts == 2
    with pytest.raises(InvalidTransitionError):
        store.retry_job(job_id, now=ts(3))

    attempt2 = store.claim_next_job(drain_id=drain_id, now=ts(4))
    assert attempt2 is not None and attempt2.attempt_no == 2 and attempt2.job_id == job_id
    store.complete_attempt(job_id, 2, target_status="failed", now=ts(5))
    retried2 = store.retry_job(job_id, extra_attempts=2, now=ts(6))
    assert retried2.status == "queued"
    assert retried2.attempt_count == 2
    assert retried2.max_attempts == 4
    assert store.get_attempt(job_id, 1).finished_at == ts(2)
    assert store.get_attempt(job_id, 2).finished_at == ts(5)


def test_claim_settles_immutable_inputs_and_attempts(store: SqliteQueueStore) -> None:
    drain_id = new_drain(store)
    job_id = create_job(store)
    before_claim = store.update_job(job_id, now=ts(1), base_sha="d" * 40)
    assert before_claim.base_sha == "d" * 40
    attempt = store.claim_next_job(drain_id=drain_id, now=ts(2))
    assert attempt is not None and attempt.attempt_no == 1
    job = store.get_job(job_id)
    assert job.status == "running"
    assert job.current_drain_id == drain_id
    assert job.attempt_count == 1
    assert attempt.base_sha == job.base_sha == "d" * 40
    assert attempt.image_digest == job.image_digest == DIGEST
    assert attempt.destination_ids_json == '["local-inference"]'
    assert attempt.agent_harness == "cmd"
    assert attempt.data_policy == "local_only"
    assert attempt.isolation_level == "strict"
    assert len(store.list_attempts(job_id)) == 1
    with pytest.raises(ConflictError):
        store.update_job(job_id, base_sha="e" * 40, now=ts(3))
    with pytest.raises(ConflictError):
        store.update_job(job_id, image_digest="sha256:" + "f" * 64, now=ts(3))

    bad_job = store.create_job(
        target_mode="repo",
        repo_path="/repo",
        prompt="p",
        agent_harness="cmd",
        created_at=ts(3),
        updated_at=ts(3),
    )
    with pytest.raises(InvalidTransitionError):
        store.claim_next_job(drain_id=drain_id, now=ts(4))
    assert store.get_job(bad_job).status == "queued"
    assert store.list_attempts(bad_job) == []


def test_claim_skips_policy_denied_jobs_without_consuming_attempts(
    store: SqliteQueueStore,
) -> None:
    drain_id = new_drain(store)
    denied = create_job(
        store,
        priority=10,
        data_policy="approved_endpoints",
        approved_destination_ids_json=["missing-dest"],
        destination_policy_version="1:bogus",
    )
    allowed = create_job(store)
    attempt = store.claim_next_job(drain_id=drain_id, now=ts(1))
    assert attempt is not None and attempt.job_id == allowed and attempt.attempt_no == 1
    denied_job = store.get_job(denied)
    assert denied_job.status == "queued"
    assert denied_job.attempt_count == 0
    assert store.list_attempts(denied) == []
    assert store.claim_next_job(drain_id=drain_id, now=ts(2)) is None
    assert store.get_job(denied).attempt_count == 0

    with pytest.raises(JobNotFoundError):
        store.claim_next_job(drain_id=999, now=ts(3))
    finished_drain = store.record_drain_run(status="completed", finished_at=ts(3))
    with pytest.raises(InvalidTransitionError):
        store.claim_next_job(drain_id=finished_drain, now=ts(4))


def test_claim_respects_attempt_limit_and_retry_pending(store: SqliteQueueStore) -> None:
    drain_id = new_drain(store)
    job_id = create_job(store, max_attempts=1)
    attempt = store.claim_next_job(drain_id=drain_id, now=ts(1))
    assert attempt is not None and attempt.attempt_no == 1
    store.complete_attempt(
        job_id, 1, target_status="retry_pending", retry_reason="empty_patch", now=ts(2)
    )
    job = store.get_job(job_id)
    assert job.status == "retry_pending"
    assert job.attempt_count == 1
    assert job.max_attempts == 1
    assert job.retry_meta_prompt is not None
    assert store.claim_next_job(drain_id=drain_id, now=ts(3)) is None
    assert store.get_job(job_id).attempt_count == 1
    assert store.get_job(job_id).status == "retry_pending"


def test_verified_ready_requires_all_conditions_and_separates_review_ready(
    store: SqliteQueueStore,
) -> None:
    drain_id = new_drain(store)
    job_id = create_job(store, verify_cmd="pytest -q")
    attempt = store.claim_next_job(drain_id=drain_id, now=ts(1))
    assert attempt is not None and attempt.attempt_no == 1
    updated = store.complete_attempt(
        job_id, 1, target_status="verified_ready", result=result_doc(), now=ts(2)
    )
    assert updated.status == "verified_ready"
    assert updated.current_drain_id is None
    assert updated.result_json is not None
    assert updated.patch_sha256 == PATCH_SHA
    assert updated.patch_bytes == PATCH_BYTES
    attempt_row = store.get_attempt(job_id, 1)
    assert attempt_row.status == "succeeded"
    assert attempt_row.finished_at == ts(2)
    assert attempt_row.verify_executed == 1
    assert attempt_row.verify_passed == 1
    assert attempt_row.verify_exit_code == 0
    assert attempt_row.patch_safety_passed == 1
    assert attempt_row.patch_sha256 == PATCH_SHA
    assert attempt_row.exit_code == 0

    applied = store.mark_applied(
        job_id,
        expected_attempt_no=1,
        expected_patch_sha256=PATCH_SHA,
        applied_commit="commit-sha",
        now=ts(3),
    )
    assert applied.status == "applied"
    assert applied.applied_at == ts(3)
    assert applied.applied_commit == "commit-sha"
    with pytest.raises(ConflictError):
        store.mark_applied(job_id, now=ts(4))

    reviewed_job = create_job(store, verify_cmd="pytest -q")
    reviewed_attempt = store.claim_next_job(drain_id=drain_id, now=ts(4))
    assert reviewed_attempt is not None and reviewed_attempt.job_id == reviewed_job
    reviewed = store.complete_attempt(
        reviewed_job, 1, target_status="review_ready", result=result_doc(), now=ts(5)
    )
    assert reviewed.status == "review_ready"
    assert reviewed.status != "verified_ready"
    applied_review = store.mark_applied(reviewed_job, applied_commit=None, now=ts(6))
    assert applied_review.status == "applied"
    assert applied_review.applied_commit is None


@pytest.mark.parametrize(
    "case",
    [
        "missing_result",
        "exit_nonzero",
        "safety_failed",
        "verify_not_executed",
        "verify_failed",
        "empty_patch",
        "missing_hash",
        "zero_inference",
        "job_without_verify_cmd",
        "patch_not_extracted",
        "deadline_exceeded",
        "interrupted",
        "config_error",
        "oom",
        "verify_start_failed",
    ],
)
def test_verified_ready_rejections_leave_no_side_effects(
    store: SqliteQueueStore, case: str
) -> None:
    drain_id = new_drain(store)
    overrides: dict[str, Any] = {}
    if case != "job_without_verify_cmd":
        overrides["verify_cmd"] = "pytest -q"
    job_id = create_job(store, **overrides)
    attempt = store.claim_next_job(drain_id=drain_id, now=ts(1))
    assert attempt is not None and attempt.job_id == job_id
    kwargs: dict[str, Any] = {"target_status": "verified_ready", "now": ts(2)}
    if case == "missing_result":
        kwargs.update(
            exit_code=0,
            patch_safety_passed=True,
            patch_sha256=PATCH_SHA,
            patch_bytes=PATCH_BYTES,
            verify_executed=True,
            verify_passed=True,
            verify_exit_code=0,
            inference_requests=1,
        )
    elif case == "exit_nonzero":
        kwargs["result"] = result_doc(exit_code=1)
    elif case == "safety_failed":
        kwargs["result"] = result_doc(security_passed=False, security_violations=["danger"])
    elif case == "verify_not_executed":
        kwargs["result"] = result_doc(
            verify_executed=False, verify_passed=None, verify_exit_code=None
        )
    elif case == "verify_failed":
        kwargs["result"] = result_doc(verify_passed=False, verify_exit_code=1)
    elif case == "empty_patch":
        kwargs["result"] = result_doc(patch_bytes=0)
    elif case == "missing_hash":
        kwargs["result"] = result_doc(patch_sha256=None)
    elif case == "zero_inference":
        kwargs["result"] = result_doc(inference_requests=0)
    elif case == "patch_not_extracted":
        kwargs["result"] = result_doc(patch_extracted=False)
    elif case == "deadline_exceeded":
        kwargs["result"] = result_doc(deadline_exceeded=True)
    elif case == "interrupted":
        kwargs["result"] = result_doc(interrupted=True)
    elif case == "config_error":
        kwargs["result"] = result_doc(config_error=True)
    elif case == "oom":
        kwargs["result"] = result_doc(oom=True)
    elif case == "verify_start_failed":
        kwargs["result"] = result_doc(
            verify_start_failed=True,
            verify_executed=False,
            verify_passed=None,
            verify_exit_code=None,
        )
    else:
        kwargs["result"] = result_doc()

    with pytest.raises(InvalidTransitionError):
        store.complete_attempt(job_id, 1, **kwargs)
    job = store.get_job(job_id)
    assert job.status == "running"
    assert job.current_drain_id == drain_id
    assert job.attempt_count == 1
    assert job.result_json is None
    assert job.patch_sha256 is None
    row = store.get_attempt(job_id, 1)
    assert row.status == "running"
    assert row.finished_at is None
    assert row.patch_sha256 is None
    assert row.verify_executed is None
    assert row.patch_safety_passed is None


def test_stale_completion_and_unrelated_attempt_verify_cannot_promote(
    store: SqliteQueueStore,
) -> None:
    drain_id = new_drain(store)
    job_id = create_job(store, verify_cmd="pytest -q", max_attempts=2)
    attempt1 = store.claim_next_job(drain_id=drain_id, now=ts(1))
    assert attempt1 is not None and attempt1.attempt_no == 1
    store.complete_attempt(
        job_id,
        1,
        target_status="failed",
        result=result_doc(inference_requests=0),
        now=ts(2),
    )
    row1 = store.get_attempt(job_id, 1)
    assert row1.verify_executed == 1
    assert row1.verify_passed == 1
    assert row1.status == "failed"

    store.retry_job(job_id, extra_attempts=1, now=ts(3))
    attempt2 = store.claim_next_job(drain_id=drain_id, now=ts(4))
    assert attempt2 is not None and attempt2.attempt_no == 2 and attempt2.job_id == job_id
    job_before_stale = store.get_job(job_id).to_dict()

    with pytest.raises(ConflictError):
        store.complete_attempt(
            job_id, 1, target_status="verified_ready", result=result_doc(), now=ts(5)
        )
    assert store.get_job(job_id).to_dict() == job_before_stale
    assert store.get_attempt(job_id, 1).to_dict() == row1.to_dict()

    no_verify_result = result_doc(verify_executed=False, verify_passed=None, verify_exit_code=None)
    with pytest.raises(InvalidTransitionError):
        store.complete_attempt(
            job_id, 2, target_status="verified_ready", result=no_verify_result, now=ts(5)
        )
    assert store.get_job(job_id).to_dict() == job_before_stale
    row2 = store.get_attempt(job_id, 2)
    assert row2.status == "running"
    assert row2.patch_sha256 is None

    with pytest.raises(ConflictError):
        store.complete_attempt(
            job_id,
            2,
            target_status="review_ready",
            result=result_doc(),
            drain_id=999,
            now=ts(5),
        )
    reviewed = store.complete_attempt(
        job_id, 2, target_status="review_ready", result=no_verify_result, now=ts(6)
    )
    assert reviewed.status == "review_ready"
    with pytest.raises(ConflictError):
        store.complete_attempt(
            job_id, 2, target_status="review_ready", result=no_verify_result, now=ts(7)
        )


def test_invalid_transitions_are_rejected(store: SqliteQueueStore) -> None:
    drain_id = new_drain(store)
    job_id = create_job(store, verify_cmd="pytest -q")
    with pytest.raises(InvalidTransitionError):
        store.mark_applied(job_id, now=ts(1))
    with pytest.raises(InvalidTransitionError):
        store.retry_job(job_id, now=ts(1))
    with pytest.raises(ConflictError):
        store.complete_attempt(
            job_id, 1, target_status="review_ready", result=result_doc(), now=ts(1)
        )
    attempt = store.claim_next_job(drain_id=drain_id, now=ts(2))
    assert attempt is not None
    with pytest.raises(InvalidTransitionError):
        store.cancel_job(job_id, now=ts(3))
    with pytest.raises(InvalidTransitionError):
        store.retry_job(job_id, now=ts(3))
    with pytest.raises(InvalidTransitionError):
        store.mark_applied(job_id, now=ts(3))
    completed = store.complete_attempt(
        job_id, 1, target_status="review_ready", result=result_doc(), now=ts(4)
    )
    assert completed.status == "review_ready"
    with pytest.raises(ConflictError):
        store.mark_applied(job_id, expected_attempt_no=2, now=ts(5))
    with pytest.raises(ConflictError):
        store.mark_applied(job_id, expected_patch_sha256="0" * 64, now=ts(5))
    with pytest.raises(InvalidTransitionError):
        store.cancel_job(job_id, now=ts(5))
    with pytest.raises(InvalidTransitionError):
        store.retry_job(job_id, now=ts(5))


def test_begin_immediate_parallel_claims(tmp_path: Path, registry: Path) -> None:
    db_path = tmp_path / "parallel.db"
    with SqliteQueueStore(db_path) as setup:
        drain_id = new_drain(setup)
        job_ids = [create_job(setup) for _ in range(8)]

    claimed: list[tuple[int, int, int]] = []
    errors: list[BaseException] = []
    guard = threading.Lock()
    barrier = threading.Barrier(4)

    def worker() -> None:
        try:
            with SqliteQueueStore(db_path) as local_store:
                barrier.wait(timeout=10)
                while True:
                    attempt = local_store.claim_next_job(drain_id=drain_id, now=ts(1))
                    if attempt is None:
                        break
                    with guard:
                        claimed.append((attempt.job_id, attempt.attempt_no, attempt.id))
        except BaseException as exc:
            with guard:
                errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not errors
    assert all(not thread.is_alive() for thread in threads)
    assert sorted(job_id for job_id, _, _ in claimed) == sorted(job_ids)
    assert len(claimed) == len(job_ids)
    assert len({(job_id, attempt_no) for job_id, attempt_no, _ in claimed}) == len(job_ids)
    with SqliteQueueStore(db_path) as check:
        for job_id in job_ids:
            job = check.get_job(job_id)
            assert job.status == "running"
            assert job.attempt_count == 1
            attempts = check.list_attempts(job_id)
            assert len(attempts) == 1
            assert attempts[0].attempt_no == 1


def test_complete_attempt_records_exit_code_on_attempt(store: SqliteQueueStore) -> None:
    drain_id = new_drain(store)
    job_id = create_job(store)
    attempt = store.claim_next_job(drain_id=drain_id, now=ts(1))
    assert attempt is not None
    store.complete_attempt(
        job_id, 1, target_status="review_ready", result=result_doc(exit_code=1), now=ts(2)
    )
    row = store.get_attempt(job_id, 1)
    assert row.exit_code == 1
    assert row.status == "failed"


@pytest.mark.parametrize("bad_attempt_status", ["failed", "aborted", "timed_out", "interrupted"])
def test_verified_ready_rejects_non_succeeded_attempt_status(
    store: SqliteQueueStore, bad_attempt_status: str
) -> None:
    drain_id = new_drain(store)
    job_id = create_job(store, verify_cmd="pytest -q")
    attempt = store.claim_next_job(drain_id=drain_id, now=ts(1))
    assert attempt is not None
    with pytest.raises(InvalidTransitionError):
        store.complete_attempt(
            job_id,
            1,
            target_status="verified_ready",
            result=result_doc(),
            attempt_status=bad_attempt_status,
            now=ts(2),
        )
    job = store.get_job(job_id)
    assert job.status == "running"
    assert job.result_json is None
    assert job.patch_sha256 is None
    row = store.get_attempt(job_id, 1)
    assert row.status == "running"
    assert row.finished_at is None
    assert row.exit_code is None


def test_complete_attempt_wraps_integrity_error_from_update(store: SqliteQueueStore) -> None:
    drain_id = new_drain(store)
    job_id = create_job(store, verify_cmd="pytest -q")
    attempt = store.claim_next_job(drain_id=drain_id, now=ts(1))
    assert attempt is not None
    with store.write_transaction() as conn:
        conn.execute(
            "CREATE TRIGGER fail_job_attempt_update BEFORE UPDATE ON job_attempts"
            " BEGIN SELECT RAISE(ABORT, 'forced integrity'); END"
        )
    with pytest.raises(QueueStoreError):
        store.complete_attempt(
            job_id, 1, target_status="review_ready", result=result_doc(), now=ts(2)
        )
    job = store.get_job(job_id)
    assert job.status == "running"
    assert job.result_json is None
    row = store.get_attempt(job_id, 1)
    assert row.status == "running"
    assert row.finished_at is None


def test_single_store_shared_across_threads_and_closed(tmp_path: Path, registry: Path) -> None:
    store = SqliteQueueStore(tmp_path / "shared.db")
    try:
        drain_id = new_drain(store)
        job_ids = [create_job(store) for _ in range(8)]
        claimed: list[int] = []
        errors: list[BaseException] = []
        guard = threading.Lock()
        barrier = threading.Barrier(4)

        def worker() -> None:
            try:
                barrier.wait(timeout=10)
                while True:
                    attempt = store.claim_next_job(drain_id=drain_id, now=ts(1))
                    if attempt is None:
                        break
                    with guard:
                        claimed.append(attempt.job_id)
            except BaseException as exc:
                with guard:
                    errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        assert not errors
        assert all(not thread.is_alive() for thread in threads)
        assert sorted(claimed) == sorted(job_ids)
        connections = list(store._connections)
        assert len(connections) >= 2
        store.close()
        assert store._connections == []
        for connection in connections:
            try:
                connection.execute("SELECT 1")
            except sqlite3.ProgrammingError as exc:
                assert "closed" in str(exc).lower()
            else:
                pytest.fail("connection remained usable after store.close()")
        with pytest.raises(QueueStoreError):
            store.get_job(1)
    finally:
        store.close()


def test_claim_repo_mode_requires_base_sha_not_image_digest(store: SqliteQueueStore) -> None:
    drain_id = new_drain(store)
    job_id = create_job(store, image_digest=None)
    attempt = store.claim_next_job(drain_id=drain_id, now=ts(1))
    assert attempt is not None and attempt.job_id == job_id
    assert attempt.base_sha == SHA
    assert attempt.image_digest is None
    completed = store.complete_attempt(
        job_id, 1, target_status="review_ready", result=result_doc(), now=ts(2)
    )
    assert completed.status == "review_ready"
    assert completed.attempt_count == 1

    bad_job = create_job(store, base_sha=None, image_digest=DIGEST)
    with pytest.raises(InvalidTransitionError):
        store.claim_next_job(drain_id=drain_id, now=ts(3))
    assert store.get_job(bad_job).status == "queued"
    assert store.get_job(bad_job).attempt_count == 0
    assert store.list_attempts(bad_job) == []


@pytest.mark.parametrize("target_mode", ["image", "container"])
def test_claim_image_and_container_modes_require_image_digest(
    store: SqliteQueueStore, target_mode: str
) -> None:
    drain_id = new_drain(store)
    target_fields: dict[str, Any] = {
        "target_mode": target_mode,
        "repo_path": None,
        "base_sha": None,
        "docker_image": "img:latest" if target_mode == "image" else None,
        "target_container": "ctr" if target_mode == "container" else None,
        "image_digest": DIGEST,
    }
    job_id = create_job(store, **target_fields)
    attempt = store.claim_next_job(drain_id=drain_id, now=ts(1))
    assert attempt is not None and attempt.job_id == job_id
    assert attempt.image_digest == DIGEST
    assert attempt.base_sha is None

    bad_fields = dict(target_fields)
    bad_fields["image_digest"] = None
    bad_job = create_job(store, **bad_fields)
    with pytest.raises(InvalidTransitionError):
        store.claim_next_job(drain_id=drain_id, now=ts(2))
    assert store.get_job(bad_job).status == "queued"
    assert store.get_job(bad_job).attempt_count == 0
    assert store.list_attempts(bad_job) == []


def test_update_attempt_runtime_records_metadata_token_and_ownership(
    store: SqliteQueueStore,
) -> None:
    drain_id = new_drain(store)
    job_id = create_job(store)
    attempt = store.claim_next_job(drain_id=drain_id, now=ts(1))
    assert attempt is not None and attempt.job_id == job_id
    metadata = {
        "host": "worker-host",
        "pid": 4321,
        "start_time": "Mon Jan  1 00:00:00 2026",
        "ownership": "owner-abc",
        "drain_id": drain_id,
        "edit_container": "ci-edit-1",
        "verify_container": "ci-verify-1",
        "network_name": "ci-net-1",
        "workspaces": ["/state/workspaces/1-a1"],
    }
    updated = store.update_attempt_runtime(
        job_id,
        1,
        runner_metadata_json=metadata,
        proxy_token_id=f"job-{job_id}:1",
        container_owned=True,
    )
    assert json.loads(updated.runner_metadata_json) == metadata
    assert updated.proxy_token_id == f"job-{job_id}:1"
    assert updated.container_owned == 1
    assert updated.status == "running"
    stored = store.get_attempt(job_id, 1)
    assert json.loads(stored.runner_metadata_json) == metadata
    assert stored.proxy_token_id == f"job-{job_id}:1"
    assert stored.container_owned == 1

    partial = store.update_attempt_runtime(job_id, 1, container_owned=False)
    assert partial.container_owned == 0
    assert partial.proxy_token_id == f"job-{job_id}:1"
    assert json.loads(partial.runner_metadata_json) == metadata

    with pytest.raises(QueueStoreError):
        store.update_attempt_runtime(job_id, 1, runner_metadata_json="[]")
    with pytest.raises(QueueStoreError):
        store.update_attempt_runtime(job_id, 1, proxy_token_id="   ")
    with pytest.raises(QueueStoreError):
        store.update_attempt_runtime(job_id, 1, container_owned="yes")

    store.complete_attempt(job_id, 1, target_status="review_ready", result=result_doc(), now=ts(2))
    with pytest.raises(InvalidTransitionError):
        store.update_attempt_runtime(job_id, 1, proxy_token_id="late-token")


def test_complete_attempt_validates_proxy_token_and_container_owned(
    store: SqliteQueueStore,
) -> None:
    drain_id = new_drain(store)
    job_id = create_job(store)
    attempt = store.claim_next_job(drain_id=drain_id, now=ts(1))
    assert attempt is not None and attempt.job_id == job_id
    store.update_attempt_runtime(
        job_id,
        1,
        proxy_token_id="job-1:1",
        container_owned=True,
    )
    job_before = store.get_job(job_id).to_dict()
    attempt_before = store.get_attempt(job_id, 1).to_dict()
    for invalid in (
        {"proxy_token_id": 123},
        {"proxy_token_id": True},
        {"proxy_token_id": "   "},
        {"container_owned": 1.0},
        {"container_owned": "yes"},
    ):
        with pytest.raises(QueueStoreError):
            store.complete_attempt(
                job_id,
                1,
                target_status="review_ready",
                result=result_doc(),
                now=ts(2),
                **invalid,
            )
        assert store.get_job(job_id).to_dict() == job_before
        assert store.get_attempt(job_id, 1).to_dict() == attempt_before

    completed = store.complete_attempt(
        job_id,
        1,
        target_status="review_ready",
        result=result_doc(),
        container_owned=None,
        now=ts(2),
    )
    assert completed.status == "review_ready"
    row = store.get_attempt(job_id, 1)
    assert row.proxy_token_id == "job-1:1"
    assert row.container_owned == 1


def test_complete_attempt_container_owned_false_overrides_recorded_true(
    store: SqliteQueueStore,
) -> None:
    drain_id = new_drain(store)
    job_id = create_job(store)
    attempt = store.claim_next_job(drain_id=drain_id, now=ts(1))
    assert attempt is not None and attempt.job_id == job_id
    updated = store.update_attempt_runtime(job_id, 1, container_owned=True)
    assert updated.container_owned == 1
    completed = store.complete_attempt(
        job_id,
        1,
        target_status="review_ready",
        result=result_doc(),
        container_owned=False,
        now=ts(2),
    )
    assert completed.status == "review_ready"
    row = store.get_attempt(job_id, 1)
    assert row.container_owned == 0


AUDIT_COUNTER_COLUMNS = (
    "prompt_tokens",
    "completion_tokens",
    "allowed_requests",
    "rejected_403",
    "rejected_redirect",
    "upstream_timeout",
    "upstream_error",
    "client_disconnect",
    "kev_requests",
    "bytes_in",
    "bytes_out",
)


def test_complete_attempt_stores_finalized_audit_counters_exactly(
    store: SqliteQueueStore,
) -> None:
    drain_id = new_drain(store)
    job_id = create_job(store)
    store.claim_next_job(drain_id=drain_id, now=ts(1))
    expected = {
        "prompt_tokens": 11,
        "completion_tokens": 7,
        "allowed_requests": 3,
        "rejected_403": 1,
        "rejected_redirect": 2,
        "upstream_timeout": 0,
        "upstream_error": 4,
        "client_disconnect": 5,
        "kev_requests": 6,
        "bytes_in": 100,
        "bytes_out": 200,
    }
    store.complete_attempt(
        job_id,
        1,
        target_status="review_ready",
        result=result_doc(inference_requests=1),
        proxy_token_id="job-token-1",
        container_owned=True,
        audit_counters={**expected, "inference_requests": 1},
        now=ts(2),
    )
    row = store.get_attempt(job_id, 1)
    assert row.inference_requests == 1
    for column, value in expected.items():
        assert getattr(row, column) == value
    assert row.proxy_token_id == "job-token-1"
    assert row.container_owned == 1


def test_complete_attempt_stores_null_for_unfinalized_audit_counters(
    store: SqliteQueueStore,
) -> None:
    drain_id = new_drain(store)
    first_job = create_job(store)
    store.claim_next_job(drain_id=drain_id, now=ts(1))
    store.complete_attempt(
        first_job,
        1,
        target_status="review_ready",
        result=result_doc(inference_requests=None),
        now=ts(2),
    )
    row = store.get_attempt(first_job, 1)
    assert row.inference_requests is None
    for column in AUDIT_COUNTER_COLUMNS:
        assert getattr(row, column) is None
    assert row.proxy_token_id is None

    second_job = create_job(store)
    store.claim_next_job(drain_id=drain_id, now=ts(3))
    store.complete_attempt(
        second_job,
        1,
        target_status="review_ready",
        result=result_doc(inference_requests=None),
        allowed_requests=2,
        prompt_tokens=5,
        now=ts(4),
    )
    partial = store.get_attempt(second_job, 1)
    assert partial.allowed_requests == 2
    assert partial.prompt_tokens == 5
    assert partial.inference_requests is None
    for column in AUDIT_COUNTER_COLUMNS:
        if column not in ("allowed_requests", "prompt_tokens"):
            assert getattr(partial, column) is None
