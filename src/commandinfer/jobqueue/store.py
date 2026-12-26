"""SQLite-backed QueueStore for the zero-trust job queue (Phase 1a)."""

from __future__ import annotations

import inspect
import itertools
import json
import math
import os
import sqlite3
import threading
import weakref
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from commandinfer.contracts.agent_result import (
    RETRY_REASONS,
    STOP_CLASSES,
    AgentResult,
    ResultContractError,
    build_suffix_meta_instruction,
    classify_stop_reason,
    parse_result_json,
)
from commandinfer.jobqueue.schema import initialize_schema

DATA_POLICIES = ("local_only", "approved_endpoints", "cloud_allowed")
JOB_STATUSES = (
    "queued",
    "running",
    "retry_pending",
    "verified_ready",
    "review_ready",
    "failed",
    "applied",
    "cancelled",
)
ATTEMPT_STATUSES = ("running", "succeeded", "failed", "timed_out", "interrupted", "aborted")
DRAIN_STATUSES = ("running", "completed", "stopped", "interrupted", "failed")
RESOURCE_STATUSES = (
    "none",
    "provisioning",
    "active",
    "terminating",
    "terminated",
    "cleanup_failed",
)
UNRECLAIMED_RESOURCE_STATUSES = ("provisioning", "active", "terminating", "cleanup_failed")
RECONCILE_POLICIES = ("requeue", "fail")
TARGET_MODES = ("repo", "image", "container")
ISOLATION_POLICIES = ("strict", "proxy_only")
AGENT_BIN_MODES = ("auto", "image", "mount")
AGENT_CONFIG_MODES = ("inject", "image", "merge")

RECONCILED_AFTER_CRASH = "reconciled_after_crash"
RECONCILED_ORPHAN_RUNNING = "reconciled_orphan_running"
ORPHAN_STOP_UNCONFIRMED = "orphan_stop_unconfirmed"
PROCESS_STOPPED = "stopped"
PROCESS_RUNNING = "running"
PROCESS_UNKNOWN = "unknown"


class QueueStoreError(RuntimeError):
    """Base exception for QueueStore contract violations."""


class JobNotFoundError(QueueStoreError):
    """Raised when a job, attempt or drain row does not exist."""


class InvalidTransitionError(QueueStoreError):
    """Raised when a state transition is not allowed."""


class ConflictError(QueueStoreError):
    """Raised when a conditional transition loses a race or sees stale input."""


class PolicyViolationError(QueueStoreError):
    """Raised when a destination policy or safety policy forbids the action."""


_UNSET = object()


class _RowRecord:
    __slots__ = ("_data",)

    def __init__(self, row: sqlite3.Row | Mapping[str, Any]) -> None:
        self._data = dict(row)

    def __getattr__(self, name: str) -> Any:
        try:
            return self._data[name]
        except KeyError:
            raise AttributeError(name) from None

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def to_dict(self) -> dict[str, Any]:
        return dict(self._data)

    def __repr__(self) -> str:
        identifier = self._data.get("id", self._data.get("attempt_no"))
        return f"{type(self).__name__}(id={identifier!r}, status={self._data.get('status')!r})"


class JobRecord(_RowRecord):
    """One row of the ``jobs`` table."""


class AttemptRecord(_RowRecord):
    """One row of the ``job_attempts`` table."""


class DrainRecord(_RowRecord):
    """One row of the ``drain_runs`` table."""


@dataclass(frozen=True)
class ReconcileOutcome:
    """Result of reconciling orphaned running rows."""

    reconciled_drain_ids: tuple[int, ...] = ()
    requeued_job_ids: tuple[int, ...] = ()
    failed_job_ids: tuple[int, ...] = ()
    unconfirmed_job_ids: tuple[int, ...] = ()


def utc_now() -> str:
    """Return the current UTC timestamp in ISO-8601 form."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _parse_timestamp(value: Any, label: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise QueueStoreError(f"{label} must be a non-blank timestamp")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        raise QueueStoreError(f"{label} is not a valid ISO-8601 timestamp: {value!r}") from None
    if parsed.tzinfo is None:
        raise QueueStoreError(f"{label} must include a timezone")
    return parsed


def _require_same(field: str, explicit: Any, from_result: Any) -> Any:
    if explicit is not None and from_result is not None and explicit != from_result:
        raise QueueStoreError(
            f"{field} disagrees with result.json ({explicit!r} != {from_result!r})"
        )
    return from_result if explicit is None else explicit


def _non_blank(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise QueueStoreError(f"{field} must be a non-blank string")
    return value


def _int_value(value: Any, field: str, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise QueueStoreError(f"{field} must be an integer")
    if minimum is not None and value < minimum:
        raise QueueStoreError(f"{field} must be >= {minimum}")
    return value


def _float_value(value: Any, field: str, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise QueueStoreError(f"{field} must be a number")
    if not math.isfinite(float(value)):
        raise QueueStoreError(f"{field} must be finite")
    if minimum is not None and float(value) < minimum:
        raise QueueStoreError(f"{field} must be >= {minimum}")
    return float(value)


def _flag_value(value: Any, field: str) -> int:
    if isinstance(value, bool):
        return 1 if value else 0
    if isinstance(value, int) and value in (0, 1):
        return value
    raise QueueStoreError(f"{field} must be a boolean")


def _optional_bool(value: Any, field: str) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise QueueStoreError(f"{field} must be a boolean or null")


def _optional_int(value: Any, field: str, minimum: int | None = None) -> int | None:
    if value is None:
        return None
    return _int_value(value, field, minimum)


def _canonical_json(value: Any, field: str, kind: str) -> str:
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError):
            raise QueueStoreError(f"{field} must be valid JSON") from None
    else:
        parsed = value
    if kind == "object" and not isinstance(parsed, dict):
        raise QueueStoreError(f"{field} must be a JSON object")
    if kind == "array" and not isinstance(parsed, list):
        raise QueueStoreError(f"{field} must be a JSON array")
    try:
        return json.dumps(
            parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        )
    except (TypeError, ValueError) as exc:
        raise QueueStoreError(f"{field} cannot be serialized: {exc}") from exc


def _bool_to_db(value: bool | None) -> int | None:
    if value is None:
        return None
    return 1 if value else 0


_JOB_COLUMNS = frozenset(
    {
        "id",
        "status",
        "data_policy",
        "approved_destination_ids_json",
        "destination_policy_version",
        "target_mode",
        "repo_path",
        "base_ref",
        "base_sha",
        "docker_image",
        "image_digest",
        "target_container",
        "workdir_in_container",
        "resolve_at_runtime",
        "isolation_policy",
        "prompt",
        "verify_cmd",
        "allow_empty_patch",
        "agent_harness",
        "agent_bin_mode",
        "agent_bin_path",
        "agent_bin_host_path",
        "agent_config_mode",
        "harness_options_json",
        "docker_platform",
        "extra_env_json",
        "tags_json",
        "priority",
        "attempt_count",
        "max_attempts",
        "max_iterations",
        "timeout_seconds",
        "current_drain_id",
        "retry_meta_prompt",
        "last_error",
        "result_json",
        "result_path",
        "patch_path",
        "patch_sha256",
        "patch_bytes",
        "applied_commit",
        "applied_at",
        "created_at",
        "updated_at",
    }
)
_JOB_TEXT_COLUMNS = frozenset(
    {
        "destination_policy_version",
        "repo_path",
        "base_ref",
        "base_sha",
        "docker_image",
        "image_digest",
        "target_container",
        "workdir_in_container",
        "prompt",
        "verify_cmd",
        "agent_harness",
        "agent_bin_path",
        "agent_bin_host_path",
        "docker_platform",
        "retry_meta_prompt",
        "last_error",
        "result_path",
        "patch_path",
        "patch_sha256",
        "applied_commit",
    }
)
_JOB_TRANSITION_COLUMNS = frozenset(
    {
        "id",
        "status",
        "current_drain_id",
        "attempt_count",
        "applied_commit",
        "applied_at",
        "created_at",
        "updated_at",
    }
)
_JOB_IMMUTABLE_AFTER_CLAIM = ("base_sha", "image_digest")
_DRAIN_TEXT_COLUMNS = frozenset(
    {
        "ownership_ref",
        "provider_instance_id",
        "termination_confirmed_at",
        "cleanup_error",
        "billing_start_at",
        "deadline_at",
        "provider_name",
        "provider_billing",
        "stop_reason",
        "started_at",
        "finished_at",
    }
)
_DRAIN_TIMESTAMP_COLUMNS = (
    "termination_confirmed_at",
    "billing_start_at",
    "deadline_at",
    "started_at",
    "finished_at",
)
_DRAIN_REAL_COLUMNS = frozenset(
    {
        "hourly_rate_usd",
        "budget_usd",
        "fixed_cost_usd",
        "total_cost_usd",
    }
)
_DRAIN_INT_COLUMNS = frozenset(
    {
        "termination_grace_seconds",
        "max_runtime_seconds",
        "idle_timeout_seconds",
        "max_consecutive_errors",
    }
)
_RESOURCE_TRANSITIONS: dict[str, frozenset[str]] = {
    "none": frozenset({"provisioning"}),
    "provisioning": frozenset({"active", "terminating", "cleanup_failed"}),
    "active": frozenset({"terminating", "cleanup_failed"}),
    "terminating": frozenset({"terminated", "cleanup_failed"}),
    "cleanup_failed": frozenset({"terminating"}),
    "terminated": frozenset(),
}
_COMPLETION_TARGET_STATUSES = ("verified_ready", "review_ready", "retry_pending", "failed")
_ATTEMPT_FINISHED_STATUSES = tuple(s for s in ATTEMPT_STATUSES if s != "running")
_ATTEMPT_AUDIT_COUNTER_COLUMNS = (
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
_ALL_AUDIT_COUNTER_NAMES = frozenset(_ATTEMPT_AUDIT_COUNTER_COLUMNS) | {"inference_requests"}
_ATTEMPT_RUNTIME_FIELDS = frozenset({"runner_metadata_json", "proxy_token_id", "container_owned"})
_ORPHAN_RECLAIM_FAILED = "orphan_stop_unconfirmed:reclaim_failed"


def _call_reclaim_hook(
    hook: Any, job: JobRecord, attempt: AttemptRecord, metadata: Mapping[str, Any]
) -> Any:
    try:
        signature = inspect.signature(hook)
    except (TypeError, ValueError):
        return hook(job, attempt, metadata)
    positional = [
        parameter
        for parameter in signature.parameters.values()
        if parameter.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    if len(positional) == 1:
        return hook(metadata)
    if len(positional) == 2:
        return hook(attempt, metadata)
    if len(positional) >= 3:
        return hook(job, attempt, metadata)
    if any(
        parameter.kind == inspect.Parameter.VAR_POSITIONAL
        for parameter in signature.parameters.values()
    ):
        return hook(job, attempt, metadata)
    return hook()


def _validate_audit_counter(value: Any, field: str) -> int | None:
    if value is None:
        return None
    return _int_value(value, field, 0)


def _validate_job_field(field: str, value: Any) -> Any:
    if field in _JOB_TEXT_COLUMNS:
        return None if value is None else _non_blank(value, field)
    if field == "data_policy":
        if value not in DATA_POLICIES:
            raise QueueStoreError(f"data_policy must be one of {DATA_POLICIES}")
        return value
    if field == "target_mode":
        if value not in TARGET_MODES:
            raise QueueStoreError(f"target_mode must be one of {TARGET_MODES}")
        return value
    if field == "isolation_policy":
        if value not in ISOLATION_POLICIES:
            raise QueueStoreError(f"isolation_policy must be one of {ISOLATION_POLICIES}")
        return value
    if field == "agent_bin_mode":
        if value not in AGENT_BIN_MODES:
            raise QueueStoreError(f"agent_bin_mode must be one of {AGENT_BIN_MODES}")
        return value
    if field == "agent_config_mode":
        if value not in AGENT_CONFIG_MODES:
            raise QueueStoreError(f"agent_config_mode must be one of {AGENT_CONFIG_MODES}")
        return value
    if field == "status":
        if value not in JOB_STATUSES:
            raise QueueStoreError(f"status must be one of {JOB_STATUSES}")
        return value
    if field in ("resolve_at_runtime", "allow_empty_patch"):
        return _flag_value(value, field)
    if field in ("harness_options_json", "extra_env_json", "result_json"):
        return None if value is None else _canonical_json(value, field, "object")
    if field in ("approved_destination_ids_json", "tags_json"):
        return None if value is None else _canonical_json(value, field, "array")
    if field == "priority":
        return _int_value(value, field)
    if field == "attempt_count":
        return _int_value(value, field, 0)
    if field == "max_attempts":
        return _int_value(value, field, 1)
    if field in ("max_iterations", "timeout_seconds"):
        return _optional_int(value, field, 1)
    if field == "patch_bytes":
        return _optional_int(value, field, 0)
    if field == "current_drain_id":
        return None if value is None else _int_value(value, field, 1)
    if field == "applied_at":
        if value is not None:
            _parse_timestamp(value, field)
        return value
    if field in ("created_at", "updated_at"):
        _parse_timestamp(value, field)
        return value
    return value


def _validate_drain_field(field: str, value: Any) -> Any:
    if field in _DRAIN_TEXT_COLUMNS:
        if value is None:
            return None
        value = _non_blank(value, field)
        if field in _DRAIN_TIMESTAMP_COLUMNS:
            _parse_timestamp(value, field)
        return value
    if field in _DRAIN_REAL_COLUMNS:
        return None if value is None else _float_value(value, field, 0.0)
    if field in _DRAIN_INT_COLUMNS:
        return _optional_int(value, field, 0)
    if field == "summary_json":
        return None if value is None else _canonical_json(value, field, "object")
    if field == "status":
        if value not in DRAIN_STATUSES:
            raise QueueStoreError(f"drain status must be one of {DRAIN_STATUSES}")
        return value
    if field == "resource_status":
        if value not in RESOURCE_STATUSES:
            raise QueueStoreError(f"resource_status must be one of {RESOURCE_STATUSES}")
        return value
    return value


def _validate_drain_row(row: Mapping[str, Any]) -> None:
    status = row.get("status")
    resource_status = row.get("resource_status")
    if row.get("finished_at") is None:
        if status != "running":
            raise QueueStoreError("a finished drain must have finished_at")
    elif status == "running":
        raise QueueStoreError("a running drain must not have finished_at")
    terminated = resource_status == "terminated"
    confirmed = row.get("termination_confirmed_at") is not None
    if terminated != confirmed:
        raise QueueStoreError(
            "termination_confirmed_at must be set exactly when resource_status is terminated"
        )
    if resource_status == "cleanup_failed" and row.get("cleanup_error") is None:
        raise QueueStoreError("cleanup_failed requires cleanup_error")
    if resource_status == "none":
        if row.get("provider_instance_id") is not None:
            raise QueueStoreError("resource_status none cannot carry provider_instance_id")
    elif row.get("ownership_ref") is None and row.get("provider_instance_id") is None:
        raise QueueStoreError("a tracked resource requires ownership_ref or provider_instance_id")


def _coerce_result(result: AgentResult | Mapping[str, Any] | str | None) -> AgentResult | None:
    if result is None:
        return None
    if isinstance(result, AgentResult):
        return result
    if isinstance(result, str):
        text = result
    elif isinstance(result, Mapping):
        try:
            text = json.dumps(dict(result), sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise QueueStoreError(f"result.json cannot be serialized: {exc}") from exc
    else:
        raise QueueStoreError("result must be an AgentResult, mapping or JSON string")
    try:
        return parse_result_json(text)
    except ResultContractError as exc:
        raise QueueStoreError(f"invalid result.json: {exc}") from exc


def _load_json_object(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        loaded = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(loaded, dict):
        return None
    return loaded


_PROCESS_PROBE = Callable[[Mapping[str, Any]], str]
_POLICY_CHECKER = Callable[[JobRecord], Any]


@runtime_checkable
class QueueStore(Protocol):
    """Backend-independent contract for the job queue store."""

    db_path: Path

    def create_job(self, **fields: Any) -> int: ...

    def get_job(self, job_id: int) -> JobRecord: ...

    def list_jobs(self, *, status: str | None = None) -> list[JobRecord]: ...

    def update_job(self, job_id: int, *, now: str | None = None, **fields: Any) -> JobRecord: ...

    def cancel_job(
        self, job_id: int, *, now: str | None = None, reason: str | None = None
    ) -> JobRecord: ...

    def claim_next_job(
        self,
        *,
        drain_id: int,
        now: str | None = None,
        policy_checker: _POLICY_CHECKER | None = None,
        kev_enabled: bool | None = None,
        model_name: str | None = None,
    ) -> AttemptRecord | None: ...

    def complete_attempt(self, job_id: int, attempt_no: int, **kwargs: Any) -> JobRecord: ...

    def update_attempt_runtime(
        self, job_id: int, attempt_no: int, **kwargs: Any
    ) -> AttemptRecord: ...

    def retry_job(
        self, job_id: int, *, extra_attempts: int = 1, now: str | None = None
    ) -> JobRecord: ...

    def mark_applied(
        self,
        job_id: int,
        *,
        expected_attempt_no: int | None = None,
        expected_patch_sha256: str | None = None,
        applied_commit: str | None = None,
        now: str | None = None,
    ) -> JobRecord: ...

    def record_drain_run(self, **fields: Any) -> int: ...

    def get_drain_run(self, drain_id: int) -> DrainRecord: ...

    def list_drain_runs(
        self, *, status: str | None = None, resource_status: str | None = None
    ) -> list[DrainRecord]: ...

    def update_drain_resource_status(
        self,
        drain_id: int,
        *,
        resource_status: str,
        ownership_ref: Any = ...,
        provider_instance_id: Any = ...,
        termination_confirmed_at: Any = ...,
        cleanup_error: Any = ...,
    ) -> DrainRecord: ...

    def finish_drain_run(
        self,
        drain_id: int,
        *,
        status: str,
        finished_at: str | None = None,
        stop_reason: Any = ...,
        summary_json: Any = ...,
        total_cost_usd: Any = ...,
    ) -> DrainRecord: ...

    def list_unreclaimed_resources(self) -> list[DrainRecord]: ...

    def get_attempt(self, job_id: int, attempt_no: int) -> AttemptRecord: ...

    def list_attempts(self, job_id: int) -> list[AttemptRecord]: ...

    def reconcile_orphans(
        self,
        *,
        process_probe: _PROCESS_PROBE,
        reconcile_policy: str = "requeue",
        now: str | None = None,
        reclaim_hook: Any = None,
    ) -> ReconcileOutcome: ...


_WRITE_LOCKS: weakref.WeakValueDictionary[str, Any] = weakref.WeakValueDictionary()
_WRITE_LOCKS_GUARD = threading.Lock()


def _write_lock_for(db_path: Path) -> Any:
    """Return the one lock that serializes this process's writers of ``db_path``."""
    with _WRITE_LOCKS_GUARD:
        lock = _WRITE_LOCKS.get(str(db_path))
        if lock is None:
            lock = threading.RLock()
            _WRITE_LOCKS[str(db_path)] = lock
        return lock


class SqliteQueueStore:
    """SQLite implementation of :class:`QueueStore`.

    Every thread uses its own connection.  Writers of one process are serialized
    by a lock, so they never wait on SQLite's busy timeout; other processes are
    still excluded by ``BEGIN IMMEDIATE``.
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(os.path.realpath(Path(db_path).expanduser()))
        self._write_lock = _write_lock_for(self.db_path)
        self._local = threading.local()
        self._owner_lock = threading.Lock()
        self._connections: list[sqlite3.Connection] = []
        self._savepoints = itertools.count()
        self._closed = False

    def __enter__(self) -> SqliteQueueStore:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        with self._owner_lock:
            connections = list(self._connections)
            self._connections.clear()
            self._closed = True
        for conn in connections:
            try:
                conn.close()
            except sqlite3.Error:
                pass
        self._local = threading.local()

    def close_thread_connection(self) -> None:
        """Close the calling thread's connection; a later call opens a new one."""
        conn = getattr(self._local, "conn", None)
        if conn is None:
            return
        self._local.conn = None
        with self._owner_lock:
            self._connections = [item for item in self._connections if item is not conn]
        try:
            conn.close()
        except sqlite3.Error:
            pass

    def _connection(self) -> sqlite3.Connection:
        if self._closed:
            raise QueueStoreError("QueueStore is closed")
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            return conn
        parent = self.db_path.parent
        if not parent.exists():
            parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=5.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        try:
            with self._write_lock:
                initialize_schema(conn)
        except BaseException:
            conn.close()
            raise
        with self._owner_lock:
            if self._closed:
                conn.close()
                raise QueueStoreError("QueueStore is closed")
            self._connections.append(conn)
        self._local.conn = conn
        return conn

    @contextmanager
    def write_transaction(self) -> Iterator[sqlite3.Connection]:
        """Run in one ``BEGIN IMMEDIATE`` transaction; nested calls use savepoints."""
        with self._write_lock, self._write_transaction_locked() as conn:
            yield conn

    @contextmanager
    def _write_transaction_locked(self) -> Iterator[sqlite3.Connection]:
        conn = self._connection()
        if conn.in_transaction:
            name = f"cmdq_sp_{threading.get_ident()}_{next(self._savepoints)}"
            conn.execute(f"SAVEPOINT {name}")
            try:
                yield conn
            except BaseException:
                try:
                    conn.execute(f"ROLLBACK TO SAVEPOINT {name}")
                    conn.execute(f"RELEASE SAVEPOINT {name}")
                except sqlite3.Error:
                    pass
                raise
            else:
                conn.execute(f"RELEASE SAVEPOINT {name}")
            return
        # BEGIN and COMMIT are inside the try: a Ctrl-C next to them must not leave the
        # transaction open.
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.execute("COMMIT")
        except BaseException:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise

    def _fetch_job(self, conn: sqlite3.Connection, job_id: int) -> JobRecord:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise JobNotFoundError(f"job {job_id} not found")
        return JobRecord(row)

    def _fetch_drain(self, conn: sqlite3.Connection, drain_id: int) -> DrainRecord:
        row = conn.execute("SELECT * FROM drain_runs WHERE id = ?", (drain_id,)).fetchone()
        if row is None:
            raise JobNotFoundError(f"drain run {drain_id} not found")
        return DrainRecord(row)

    def _fetch_attempt(
        self, conn: sqlite3.Connection, job_id: int, attempt_no: int
    ) -> AttemptRecord | None:
        row = conn.execute(
            "SELECT * FROM job_attempts WHERE job_id = ? AND attempt_no = ?",
            (job_id, attempt_no),
        ).fetchone()
        return None if row is None else AttemptRecord(row)

    def create_job(self, **fields: Any) -> int:
        unknown = set(fields) - _JOB_COLUMNS
        if unknown:
            raise QueueStoreError(f"unknown job fields: {sorted(unknown)}")
        if "id" in fields:
            raise QueueStoreError("id is assigned by the store")
        status = fields.get("status", "queued")
        if status != "queued":
            raise InvalidTransitionError("jobs must be created in the queued status")
        fields["status"] = "queued"
        attempt_count = fields.get("attempt_count", 0)
        if _int_value(attempt_count, "attempt_count", 0) != 0:
            raise InvalidTransitionError("a new job must start with attempt_count 0")
        fields["attempt_count"] = 0
        if fields.get("current_drain_id") is not None:
            raise InvalidTransitionError("a new job cannot have current_drain_id")
        if fields.get("applied_commit") is not None or fields.get("applied_at") is not None:
            raise InvalidTransitionError("a new job cannot carry apply records")
        created_at = fields.pop("created_at", None)
        if created_at is None:
            created_at = utc_now()
        updated_at = fields.pop("updated_at", None)
        if updated_at is None:
            updated_at = created_at
        _parse_timestamp(created_at, "created_at")
        _parse_timestamp(updated_at, "updated_at")
        if _parse_timestamp(updated_at, "updated_at") < _parse_timestamp(created_at, "created_at"):
            raise QueueStoreError("updated_at must not precede created_at")
        values: dict[str, Any] = {
            "created_at": created_at,
            "updated_at": updated_at,
            "status": "queued",
            "attempt_count": 0,
        }
        for key, value in fields.items():
            if key in ("created_at", "updated_at", "status", "attempt_count"):
                continue
            values[key] = _validate_job_field(key, value)
        columns = ", ".join(values)
        placeholders = ", ".join("?" for _ in values)
        try:
            with self.write_transaction() as conn:
                cursor = conn.execute(
                    f"INSERT INTO jobs ({columns}) VALUES ({placeholders})",
                    tuple(values.values()),
                )
                job_id = int(cursor.lastrowid)
        except sqlite3.IntegrityError as exc:
            raise QueueStoreError(f"invalid job row: {exc}") from exc
        return job_id

    def get_job(self, job_id: int) -> JobRecord:
        _int_value(job_id, "job_id", 1)
        return self._fetch_job(self._connection(), job_id)

    def list_jobs(self, *, status: str | None = None) -> list[JobRecord]:
        conn = self._connection()
        if status is not None:
            if status not in JOB_STATUSES:
                raise QueueStoreError(f"status must be one of {JOB_STATUSES}")
            rows = conn.execute(
                "SELECT * FROM jobs WHERE status = ? ORDER BY priority DESC, id ASC", (status,)
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM jobs ORDER BY priority DESC, id ASC").fetchall()
        return [JobRecord(row) for row in rows]

    def update_job(self, job_id: int, *, now: str | None = None, **fields: Any) -> JobRecord:
        if not fields:
            return self.get_job(job_id)
        unknown = set(fields) - _JOB_COLUMNS
        if unknown:
            raise QueueStoreError(f"unknown job fields: {sorted(unknown)}")
        forbidden = set(fields) & _JOB_TRANSITION_COLUMNS
        if forbidden:
            raise QueueStoreError(
                f"fields managed by transitions cannot be edited: {sorted(forbidden)}"
            )
        with self.write_transaction() as conn:
            job = self._fetch_job(conn, job_id)
            if job.attempt_count > 0:
                for name in _JOB_IMMUTABLE_AFTER_CLAIM:
                    if name in fields and fields[name] != job[name]:
                        raise ConflictError(f"{name} is immutable after the first claim")
            values: dict[str, Any] = {}
            for key, value in fields.items():
                values[key] = _validate_job_field(key, value)
            timestamp = now if now is not None else utc_now()
            parsed_now = _parse_timestamp(timestamp, "updated_at")
            if parsed_now < _parse_timestamp(job.created_at, "created_at"):
                raise QueueStoreError("updated_at must not precede created_at")
            if parsed_now < _parse_timestamp(job.updated_at, "updated_at"):
                raise QueueStoreError("updated_at must not move backwards")
            values["updated_at"] = timestamp
            assignments = ", ".join(f"{column} = ?" for column in values)
            try:
                conn.execute(
                    f"UPDATE jobs SET {assignments} WHERE id = ?",
                    (*values.values(), job_id),
                )
            except sqlite3.IntegrityError as exc:
                raise QueueStoreError(f"invalid job update: {exc}") from exc
            return self._fetch_job(conn, job_id)

    def cancel_job(
        self, job_id: int, *, now: str | None = None, reason: str | None = None
    ) -> JobRecord:
        timestamp = now if now is not None else utc_now()
        _parse_timestamp(timestamp, "updated_at")
        with self.write_transaction() as conn:
            job = self._fetch_job(conn, job_id)
            if job.status not in ("queued", "retry_pending"):
                raise InvalidTransitionError(f"cannot cancel a job in status {job.status!r}")
            if _parse_timestamp(timestamp, "updated_at") < _parse_timestamp(
                job.updated_at, "updated_at"
            ):
                raise QueueStoreError("updated_at must not move backwards")
            if reason is not None:
                _non_blank(reason, "last_error")
            cursor = conn.execute(
                "UPDATE jobs SET status = 'cancelled', updated_at = ?, last_error = COALESCE(?, last_error)"
                " WHERE id = ? AND status = ?",
                (timestamp, reason, job_id, job.status),
            )
            if cursor.rowcount != 1:
                raise ConflictError("cancel lost a concurrent transition")
            return self._fetch_job(conn, job_id)

    def _default_policy_check(
        self, job: JobRecord, *, kev_enabled: bool
    ) -> tuple[bool, tuple[str, ...]]:
        from commandinfer.jobqueue import policy

        registry = policy.load_destination_registry()
        decision = policy.evaluate_job_policy(
            data_policy=job.data_policy,
            approved_destination_ids=job.approved_destination_ids_json,
            destination_policy_version=job.destination_policy_version,
            registry=registry,
            kev_enabled=kev_enabled,
        )
        return decision.allowed, decision.destination_ids

    def _policy_check(
        self,
        job: JobRecord,
        *,
        checker: _POLICY_CHECKER | None,
        kev_enabled: bool,
    ) -> tuple[bool, tuple[str, ...]]:
        if checker is None:
            return self._default_policy_check(job, kev_enabled=kev_enabled)
        outcome = checker(job)
        if hasattr(outcome, "allowed") and hasattr(outcome, "destination_ids"):
            return bool(outcome.allowed), tuple(str(x) for x in outcome.destination_ids)
        if isinstance(outcome, tuple) and len(outcome) == 2:
            return bool(outcome[0]), tuple(str(x) for x in outcome[1])
        return bool(outcome), ()

    def claim_next_job(
        self,
        *,
        drain_id: int,
        now: str | None = None,
        policy_checker: _POLICY_CHECKER | None = None,
        kev_enabled: bool | None = None,
        model_name: str | None = None,
    ) -> AttemptRecord | None:
        if model_name is not None:
            _non_blank(model_name, "model_name")
        timestamp = now if now is not None else utc_now()
        _parse_timestamp(timestamp, "updated_at")
        if kev_enabled is None:
            from commandinfer.jobqueue import policy

            effective_kev = policy.kev_enabled_from_env()
        else:
            effective_kev = bool(kev_enabled)
        with self.write_transaction() as conn:
            drain = self._fetch_drain(conn, drain_id)
            if drain.status != "running":
                raise InvalidTransitionError(
                    f"cannot claim a job for drain {drain_id} in status {drain.status!r}"
                )
            candidates = conn.execute(
                "SELECT * FROM jobs WHERE status IN ('queued', 'retry_pending')"
                " AND attempt_count < max_attempts ORDER BY priority DESC, id ASC"
            ).fetchall()
            for row in candidates:
                job = JobRecord(row)
                allowed, destination_ids = self._policy_check(
                    job, checker=policy_checker, kev_enabled=effective_kev
                )
                if not allowed:
                    continue
                if job.target_mode == "repo":
                    if job.base_sha is None:
                        raise InvalidTransitionError(
                            f"job {job.id} must settle base_sha before claim"
                        )
                elif job.image_digest is None:
                    raise InvalidTransitionError(
                        f"job {job.id} must settle image_digest before claim"
                    )
                if job.attempt_count > 0:
                    previous = self._fetch_attempt(conn, job.id, job.attempt_count)
                    if previous is not None and (
                        previous.base_sha != job.base_sha
                        or previous.image_digest != job.image_digest
                    ):
                        raise ConflictError(f"job {job.id} inputs changed after the first claim")
                if _parse_timestamp(timestamp, "updated_at") < _parse_timestamp(
                    job.updated_at, "updated_at"
                ):
                    raise QueueStoreError("updated_at must not move backwards")
                new_attempt_no = job.attempt_count + 1
                cursor = conn.execute(
                    "UPDATE jobs SET status = 'running', current_drain_id = ?,"
                    " attempt_count = ?, updated_at = ?"
                    " WHERE id = ? AND status IN ('queued', 'retry_pending')"
                    " AND attempt_count = ? AND attempt_count < max_attempts",
                    (drain_id, new_attempt_no, timestamp, job.id, job.attempt_count),
                )
                if cursor.rowcount != 1:
                    raise ConflictError(f"claim for job {job.id} lost a concurrent update")
                destination_json = json.dumps(
                    list(destination_ids), sort_keys=True, separators=(",", ":"), ensure_ascii=False
                )
                try:
                    conn.execute(
                        "INSERT INTO job_attempts (job_id, attempt_no, drain_id, status,"
                        " agent_harness, model_name, data_policy, destination_ids_json,"
                        " base_sha, image_digest, isolation_level, started_at)"
                        " VALUES (?, ?, ?, 'running', ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            job.id,
                            new_attempt_no,
                            drain_id,
                            job.agent_harness,
                            model_name,
                            job.data_policy,
                            destination_json,
                            job.base_sha,
                            job.image_digest,
                            job.isolation_policy,
                            timestamp,
                        ),
                    )
                except sqlite3.IntegrityError as exc:
                    raise QueueStoreError(f"invalid attempt row: {exc}") from exc
                attempt = self._fetch_attempt(conn, job.id, new_attempt_no)
                if attempt is None:
                    raise QueueStoreError("claimed attempt row disappeared")
                return attempt
            return None

    def complete_attempt(
        self,
        job_id: int,
        attempt_no: int,
        *,
        target_status: str,
        drain_id: int | None = None,
        attempt_status: str | None = None,
        result: AgentResult | Mapping[str, Any] | str | None = None,
        exit_code: int | None = None,
        patch_sha256: str | None = None,
        patch_bytes: int | None = None,
        patch_safety_passed: bool | None = None,
        verify_executed: bool | None = None,
        verify_passed: bool | None = None,
        verify_exit_code: int | None = None,
        inference_requests: int | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        allowed_requests: int | None = None,
        rejected_403: int | None = None,
        rejected_redirect: int | None = None,
        upstream_timeout: int | None = None,
        upstream_error: int | None = None,
        client_disconnect: int | None = None,
        kev_requests: int | None = None,
        bytes_in: int | None = None,
        bytes_out: int | None = None,
        audit_counters: Mapping[str, int | None] | None = None,
        proxy_token_id: Any = _UNSET,
        container_owned: bool | int | None = None,
        stop_reason: str | None = None,
        stop_class: str | None = None,
        retry_reason: str | None = None,
        result_path: str | None = None,
        patch_path: str | None = None,
        last_error: str | None = None,
        retry_meta_prompt: str | None = None,
        now: str | None = None,
    ) -> JobRecord:
        if target_status not in _COMPLETION_TARGET_STATUSES:
            raise InvalidTransitionError(
                f"completion target must be one of {_COMPLETION_TARGET_STATUSES}"
            )
        if attempt_status is None:
            attempt_status = "succeeded" if target_status == "verified_ready" else "failed"
        if attempt_status not in _ATTEMPT_FINISHED_STATUSES:
            raise InvalidTransitionError(
                f"attempt_status must be one of {_ATTEMPT_FINISHED_STATUSES}"
            )
        if target_status == "verified_ready" and attempt_status != "succeeded":
            raise InvalidTransitionError("verified_ready requires attempt_status 'succeeded'")
        timestamp = now if now is not None else utc_now()
        _parse_timestamp(timestamp, "updated_at")
        parsed = _coerce_result(result)
        result_json = parsed.to_json() if parsed is not None else None
        if parsed is not None:
            measured = parsed.measured
            exit_code = _require_same("exit_code", exit_code, measured.exit_code)
            patch_sha256 = _require_same("patch_sha256", patch_sha256, measured.patch_sha256)
            patch_bytes = _require_same("patch_bytes", patch_bytes, measured.patch_bytes)
            patch_safety_passed = _require_same(
                "patch_safety_passed", patch_safety_passed, measured.security_passed
            )
            verify_executed = _require_same(
                "verify_executed", verify_executed, measured.verify_executed
            )
            verify_passed = _require_same("verify_passed", verify_passed, measured.verify_passed)
            verify_exit_code = _require_same(
                "verify_exit_code", verify_exit_code, measured.verify_exit_code
            )
            inference_requests = _require_same(
                "inference_requests", inference_requests, measured.inference_requests
            )
            stop_reason = _require_same("stop_reason", stop_reason, parsed.stop_reason)
            stop_class = _require_same("stop_class", stop_class, parsed.stop_class)
        if exit_code is not None:
            _int_value(exit_code, "exit_code")
        if patch_sha256 is not None:
            _non_blank(patch_sha256, "patch_sha256")
        if patch_bytes is not None:
            _int_value(patch_bytes, "patch_bytes", 0)
        if patch_safety_passed is not None:
            patch_safety_passed = _optional_bool(patch_safety_passed, "patch_safety_passed")
        if verify_executed is not None:
            verify_executed = _optional_bool(verify_executed, "verify_executed")
        if verify_passed is not None:
            verify_passed = _optional_bool(verify_passed, "verify_passed")
        if verify_exit_code is not None:
            _int_value(verify_exit_code, "verify_exit_code")
        counter_values: dict[str, Any] = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "allowed_requests": allowed_requests,
            "rejected_403": rejected_403,
            "rejected_redirect": rejected_redirect,
            "upstream_timeout": upstream_timeout,
            "upstream_error": upstream_error,
            "client_disconnect": client_disconnect,
            "kev_requests": kev_requests,
            "bytes_in": bytes_in,
            "bytes_out": bytes_out,
        }
        if audit_counters is not None:
            if not isinstance(audit_counters, Mapping):
                raise QueueStoreError("audit_counters must be a mapping")
            unknown_counters = set(audit_counters) - _ALL_AUDIT_COUNTER_NAMES
            if unknown_counters:
                raise QueueStoreError(f"unknown audit counters: {sorted(unknown_counters)}")
            for name, value in audit_counters.items():
                if name == "inference_requests":
                    if inference_requests is None:
                        inference_requests = value
                    elif value is not None and value != inference_requests:
                        raise QueueStoreError("inference_requests disagrees with audit_counters")
                    continue
                current = counter_values[name]
                if current is None:
                    counter_values[name] = value
                elif value is not None and value != current:
                    raise QueueStoreError(f"{name} disagrees with audit_counters")
        if inference_requests is not None:
            _int_value(inference_requests, "inference_requests", 0)
        counters = {
            name: _validate_audit_counter(value, name) for name, value in counter_values.items()
        }
        if verify_executed is True:
            if verify_passed is None or verify_exit_code is None:
                raise QueueStoreError("an executed verify must report passed and exit_code")
            if verify_passed and verify_exit_code != 0:
                raise QueueStoreError("a passed verify must exit 0")
        elif verify_passed is not None or verify_exit_code is not None:
            raise QueueStoreError("verify results require verify_executed=true")
        if stop_reason is not None:
            _non_blank(stop_reason, "stop_reason")
        if stop_class is not None and stop_class not in STOP_CLASSES:
            raise QueueStoreError(f"stop_class must be one of {STOP_CLASSES}")
        if stop_class is None and stop_reason is not None:
            stop_class = classify_stop_reason(stop_reason)
        if stop_reason is not None and stop_class != classify_stop_reason(stop_reason):
            raise QueueStoreError("stop_class does not match stop_reason")
        if retry_reason is not None and retry_reason not in RETRY_REASONS:
            raise QueueStoreError(f"retry_reason must be one of {RETRY_REASONS}")
        if result_path is not None:
            _non_blank(result_path, "result_path")
        if patch_path is not None:
            _non_blank(patch_path, "patch_path")
        if last_error is not None:
            _non_blank(last_error, "last_error")
        if retry_meta_prompt is not None:
            _non_blank(retry_meta_prompt, "retry_meta_prompt")
        if proxy_token_id is not _UNSET and proxy_token_id is not None:
            proxy_token_id = _non_blank(proxy_token_id, "proxy_token_id")
        if container_owned is not None:
            container_owned = _flag_value(container_owned, "container_owned")
        if target_status == "retry_pending":
            if retry_reason is None:
                raise InvalidTransitionError("retry_pending requires a retry_reason")
            if retry_meta_prompt is None:
                retry_meta_prompt = build_suffix_meta_instruction(retry_reason)
        with self.write_transaction() as conn:
            job = self._fetch_job(conn, job_id)
            if job.status != "running" or job.current_drain_id is None:
                raise ConflictError("job is not running; completion is stale")
            if attempt_no != job.attempt_count:
                raise ConflictError("completion is not for the latest attempt")
            if drain_id is not None and drain_id != job.current_drain_id:
                raise ConflictError("completion drain does not match the job's current drain")
            attempt = self._fetch_attempt(conn, job_id, attempt_no)
            if attempt is None:
                raise ConflictError("adopted attempt row is missing")
            if attempt.status != "running" or attempt.finished_at is not None:
                raise ConflictError("attempt is already complete")
            if attempt.drain_id is not None and attempt.drain_id != job.current_drain_id:
                raise ConflictError("attempt drain does not match the job's current drain")
            if attempt.base_sha != job.base_sha or attempt.image_digest != job.image_digest:
                raise ConflictError("attempt inputs no longer match the job")
            parsed_now = _parse_timestamp(timestamp, "updated_at")
            if parsed_now < _parse_timestamp(attempt.started_at, "started_at"):
                raise QueueStoreError("attempt finish must not precede its start")
            if parsed_now < _parse_timestamp(job.updated_at, "updated_at"):
                raise QueueStoreError("updated_at must not move backwards")
            if target_status == "verified_ready":
                self._validate_verified_ready(
                    job=job,
                    parsed_result=parsed,
                    exit_code=exit_code,
                    patch_safety_passed=patch_safety_passed,
                    patch_sha256=patch_sha256,
                    patch_bytes=patch_bytes,
                    verify_executed=verify_executed,
                    verify_passed=verify_passed,
                    verify_exit_code=verify_exit_code,
                    inference_requests=inference_requests,
                )
            attempt_proxy_token_id = (
                attempt.proxy_token_id if proxy_token_id is _UNSET else proxy_token_id
            )
            attempt_container_owned = (
                attempt.container_owned if container_owned is None else container_owned
            )
            try:
                updated_attempt = conn.execute(
                    "UPDATE job_attempts SET status = ?, finished_at = ?, exit_code = ?,"
                    " patch_safety_passed = ?, patch_sha256 = ?, patch_bytes = ?,"
                    " result_path = ?, patch_path = ?, verify_executed = ?, verify_passed = ?,"
                    " verify_exit_code = ?, inference_requests = ?, prompt_tokens = ?,"
                    " completion_tokens = ?, allowed_requests = ?, rejected_403 = ?,"
                    " rejected_redirect = ?, upstream_timeout = ?, upstream_error = ?,"
                    " client_disconnect = ?, kev_requests = ?, bytes_in = ?, bytes_out = ?,"
                    " proxy_token_id = ?, container_owned = ?, stop_reason = ?,"
                    " stop_class = ?, retry_reason = ?"
                    " WHERE job_id = ? AND attempt_no = ? AND status = 'running'"
                    " AND finished_at IS NULL",
                    (
                        attempt_status,
                        timestamp,
                        exit_code,
                        _bool_to_db(patch_safety_passed),
                        patch_sha256,
                        patch_bytes,
                        result_path,
                        patch_path,
                        _bool_to_db(verify_executed),
                        _bool_to_db(verify_passed),
                        verify_exit_code,
                        inference_requests,
                        counters["prompt_tokens"],
                        counters["completion_tokens"],
                        counters["allowed_requests"],
                        counters["rejected_403"],
                        counters["rejected_redirect"],
                        counters["upstream_timeout"],
                        counters["upstream_error"],
                        counters["client_disconnect"],
                        counters["kev_requests"],
                        counters["bytes_in"],
                        counters["bytes_out"],
                        attempt_proxy_token_id,
                        attempt_container_owned,
                        stop_reason,
                        stop_class,
                        retry_reason,
                        job_id,
                        attempt_no,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise QueueStoreError(f"invalid attempt completion: {exc}") from exc
            if updated_attempt.rowcount != 1:
                raise ConflictError("attempt completion lost a concurrent update")
            try:
                updated_job = conn.execute(
                    "UPDATE jobs SET status = ?, current_drain_id = NULL, updated_at = ?,"
                    " result_json = ?, result_path = ?, patch_path = ?, patch_sha256 = ?,"
                    " patch_bytes = ?, last_error = ?, retry_meta_prompt = ?"
                    " WHERE id = ? AND status = 'running' AND current_drain_id = ?"
                    " AND attempt_count = ?",
                    (
                        target_status,
                        timestamp,
                        result_json,
                        result_path,
                        patch_path,
                        patch_sha256,
                        patch_bytes,
                        last_error,
                        retry_meta_prompt,
                        job_id,
                        job.current_drain_id,
                        attempt_no,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise QueueStoreError(f"invalid job completion: {exc}") from exc
            if updated_job.rowcount != 1:
                raise ConflictError("job completion lost a concurrent update")
            try:
                return self._fetch_job(conn, job_id)
            except sqlite3.IntegrityError as exc:
                raise QueueStoreError(f"invalid completion: {exc}") from exc

    def update_attempt_runtime(
        self,
        job_id: int,
        attempt_no: int,
        *,
        runner_metadata_json: Any = _UNSET,
        proxy_token_id: Any = _UNSET,
        container_owned: Any = _UNSET,
        now: str | None = None,
    ) -> AttemptRecord:
        """Record runner metadata while an attempt is still running."""
        _int_value(job_id, "job_id", 1)
        _int_value(attempt_no, "attempt_no", 1)
        if now is not None:
            _parse_timestamp(now, "updated_at")
        unknown = {
            name
            for name, value in (
                ("runner_metadata_json", runner_metadata_json),
                ("proxy_token_id", proxy_token_id),
                ("container_owned", container_owned),
            )
            if value is not _UNSET and name not in _ATTEMPT_RUNTIME_FIELDS
        }
        if unknown:
            raise QueueStoreError(f"unknown attempt runtime fields: {sorted(unknown)}")
        values: dict[str, Any] = {}
        if runner_metadata_json is not _UNSET:
            if runner_metadata_json is None:
                values["runner_metadata_json"] = None
            else:
                values["runner_metadata_json"] = _canonical_json(
                    runner_metadata_json, "runner_metadata_json", "object"
                )
        if proxy_token_id is not _UNSET:
            values["proxy_token_id"] = (
                None if proxy_token_id is None else _non_blank(proxy_token_id, "proxy_token_id")
            )
        if container_owned is not _UNSET:
            values["container_owned"] = _flag_value(container_owned, "container_owned")
        with self.write_transaction() as conn:
            job = self._fetch_job(conn, job_id)
            attempt = self._fetch_attempt(conn, job_id, attempt_no)
            if attempt is None:
                raise JobNotFoundError(f"attempt {attempt_no} for job {job_id} not found")
            if job.status != "running" or job.current_drain_id is None:
                raise InvalidTransitionError("job is not running; runtime update is stale")
            if job.attempt_count != attempt_no:
                raise ConflictError("runtime update is not for the latest attempt")
            if attempt.status != "running" or attempt.finished_at is not None:
                raise InvalidTransitionError("attempt is not running")
            if (
                attempt.drain_id is not None
                and job.current_drain_id is not None
                and attempt.drain_id != job.current_drain_id
            ):
                raise ConflictError("attempt drain does not match the job's current drain")
            if not values:
                return attempt
            assignments = ", ".join(f"{column} = ?" for column in values)
            try:
                cursor = conn.execute(
                    f"UPDATE job_attempts SET {assignments}"
                    " WHERE job_id = ? AND attempt_no = ? AND status = 'running'"
                    " AND finished_at IS NULL",
                    (*values.values(), job_id, attempt_no),
                )
            except sqlite3.IntegrityError as exc:
                raise QueueStoreError(f"invalid attempt runtime update: {exc}") from exc
            if cursor.rowcount != 1:
                raise ConflictError("attempt runtime update lost a concurrent update")
            updated = self._fetch_attempt(conn, job_id, attempt_no)
            if updated is None:
                raise QueueStoreError("updated attempt row disappeared")
            return updated

    record_attempt_runtime = update_attempt_runtime

    def _validate_verified_ready(
        self,
        *,
        job: JobRecord,
        parsed_result: AgentResult | None,
        exit_code: int | None,
        patch_safety_passed: bool | None,
        patch_sha256: str | None,
        patch_bytes: int | None,
        verify_executed: bool | None,
        verify_passed: bool | None,
        verify_exit_code: int | None,
        inference_requests: int | None,
    ) -> None:
        if parsed_result is None:
            raise InvalidTransitionError("verified_ready requires a validated result.json")
        measured = parsed_result.measured
        if not measured.patch_extracted:
            raise InvalidTransitionError("verified_ready requires patch_extracted=true")
        if (
            measured.deadline_exceeded
            or measured.interrupted
            or measured.config_error
            or measured.oom
            or measured.verify_start_failed
        ):
            raise InvalidTransitionError("verified_ready rejects measured anomaly flags")
        if measured.security_passed is not True:
            raise InvalidTransitionError("verified_ready requires a safety-passed patch")
        if job.verify_cmd is None or job.base_sha is None:
            raise InvalidTransitionError("verified_ready requires verify_cmd and base_sha")
        if exit_code != 0:
            raise InvalidTransitionError("verified_ready requires exit_code 0")
        if patch_safety_passed is not True:
            raise InvalidTransitionError("verified_ready requires a safety-passed patch")
        if patch_bytes is None or patch_bytes <= 0:
            raise InvalidTransitionError("verified_ready requires a non-empty patch")
        if patch_sha256 is None:
            raise InvalidTransitionError("verified_ready requires patch_sha256")
        if verify_executed is not True or verify_passed is not True or verify_exit_code != 0:
            raise InvalidTransitionError(
                "verified_ready requires an executed, passed independent verify"
            )
        if inference_requests == 0:
            raise InvalidTransitionError("verified_ready requires inference_requests != 0")

    def retry_job(
        self, job_id: int, *, extra_attempts: int = 1, now: str | None = None
    ) -> JobRecord:
        if isinstance(extra_attempts, bool) or not isinstance(extra_attempts, int):
            raise ValueError("extra_attempts must be a positive integer")
        if extra_attempts <= 0:
            raise ValueError("extra_attempts must be a positive integer")
        timestamp = now if now is not None else utc_now()
        _parse_timestamp(timestamp, "updated_at")
        with self.write_transaction() as conn:
            job = self._fetch_job(conn, job_id)
            if job.status != "failed":
                raise InvalidTransitionError(
                    f"retry is allowed only from failed, not {job.status!r}"
                )
            if _parse_timestamp(timestamp, "updated_at") < _parse_timestamp(
                job.updated_at, "updated_at"
            ):
                raise QueueStoreError("updated_at must not move backwards")
            new_max = max(job.max_attempts, job.attempt_count + extra_attempts)
            cursor = conn.execute(
                "UPDATE jobs SET status = 'queued', max_attempts = ?, updated_at = ?"
                " WHERE id = ? AND status = 'failed'",
                (new_max, timestamp, job_id),
            )
            if cursor.rowcount != 1:
                raise ConflictError("retry lost a concurrent transition")
            return self._fetch_job(conn, job_id)

    def mark_applied(
        self,
        job_id: int,
        *,
        expected_attempt_no: int | None = None,
        expected_patch_sha256: str | None = None,
        applied_commit: str | None = None,
        now: str | None = None,
    ) -> JobRecord:
        if applied_commit is not None:
            _non_blank(applied_commit, "applied_commit")
        timestamp = now if now is not None else utc_now()
        _parse_timestamp(timestamp, "applied_at")
        with self.write_transaction() as conn:
            job = self._fetch_job(conn, job_id)
            if job.status == "applied":
                raise ConflictError(f"job {job_id} is already applied")
            if job.status not in ("verified_ready", "review_ready", "failed"):
                raise InvalidTransitionError(f"apply is not allowed from status {job.status!r}")
            if expected_attempt_no is not None and job.attempt_count != expected_attempt_no:
                raise ConflictError("job attempt changed before apply was recorded")
            if expected_patch_sha256 is not None and job.patch_sha256 != expected_patch_sha256:
                raise ConflictError("job patch changed before apply was recorded")
            if _parse_timestamp(timestamp, "applied_at") < _parse_timestamp(
                job.updated_at, "updated_at"
            ):
                raise QueueStoreError("applied_at must not precede the last update")
            cursor = conn.execute(
                "UPDATE jobs SET status = 'applied', applied_at = ?, applied_commit = ?,"
                " updated_at = ? WHERE id = ? AND status = ? AND attempt_count = ?",
                (timestamp, applied_commit, timestamp, job_id, job.status, job.attempt_count),
            )
            if cursor.rowcount != 1:
                raise ConflictError("apply lost a concurrent transition")
            return self._fetch_job(conn, job_id)

    def record_drain_run(self, **fields: Any) -> int:
        allowed = frozenset(
            {
                "status",
                "resource_status",
                "ownership_ref",
                "provider_instance_id",
                "termination_confirmed_at",
                "cleanup_error",
                "billing_start_at",
                "hourly_rate_usd",
                "deadline_at",
                "termination_grace_seconds",
                "provider_name",
                "provider_billing",
                "budget_usd",
                "max_runtime_seconds",
                "idle_timeout_seconds",
                "max_consecutive_errors",
                "fixed_cost_usd",
                "stop_reason",
                "total_cost_usd",
                "started_at",
                "finished_at",
                "summary_json",
            }
        )
        unknown = set(fields) - allowed
        if unknown:
            raise QueueStoreError(f"unknown drain fields: {sorted(unknown)}")
        row: dict[str, Any] = {
            "status": "running",
            "resource_status": "none",
        }
        for key, value in fields.items():
            row[key] = _validate_drain_field(key, value)
        _validate_drain_row(row)
        columns = ", ".join(row)
        placeholders = ", ".join("?" for _ in row)
        try:
            with self.write_transaction() as conn:
                cursor = conn.execute(
                    f"INSERT INTO drain_runs ({columns}) VALUES ({placeholders})",
                    tuple(row.values()),
                )
                drain_id = int(cursor.lastrowid)
        except sqlite3.IntegrityError as exc:
            raise QueueStoreError(f"invalid drain row: {exc}") from exc
        return drain_id

    def get_drain_run(self, drain_id: int) -> DrainRecord:
        _int_value(drain_id, "drain_id", 1)
        return self._fetch_drain(self._connection(), drain_id)

    def list_drain_runs(
        self, *, status: str | None = None, resource_status: str | None = None
    ) -> list[DrainRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            if status not in DRAIN_STATUSES:
                raise QueueStoreError(f"drain status must be one of {DRAIN_STATUSES}")
            clauses.append("status = ?")
            params.append(status)
        if resource_status is not None:
            if resource_status not in RESOURCE_STATUSES:
                raise QueueStoreError(f"resource_status must be one of {RESOURCE_STATUSES}")
            clauses.append("resource_status = ?")
            params.append(resource_status)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = (
            self._connection()
            .execute(f"SELECT * FROM drain_runs{where} ORDER BY id ASC", tuple(params))
            .fetchall()
        )
        return [DrainRecord(row) for row in rows]

    def update_drain_resource_status(
        self,
        drain_id: int,
        *,
        resource_status: str,
        ownership_ref: Any = _UNSET,
        provider_instance_id: Any = _UNSET,
        termination_confirmed_at: Any = _UNSET,
        cleanup_error: Any = _UNSET,
    ) -> DrainRecord:
        with self.write_transaction() as conn:
            drain = self._fetch_drain(conn, drain_id)
            if resource_status not in RESOURCE_STATUSES:
                raise QueueStoreError(f"resource_status must be one of {RESOURCE_STATUSES}")
            old_status = drain.resource_status
            if resource_status != old_status:
                if resource_status not in _RESOURCE_TRANSITIONS[old_status]:
                    raise InvalidTransitionError(
                        f"resource_status cannot move from {old_status!r} to {resource_status!r}"
                    )
            row = drain.to_dict()
            row["resource_status"] = resource_status
            overrides = {
                "ownership_ref": ownership_ref,
                "provider_instance_id": provider_instance_id,
                "termination_confirmed_at": termination_confirmed_at,
                "cleanup_error": cleanup_error,
            }
            for key, value in overrides.items():
                if value is not _UNSET:
                    row[key] = _validate_drain_field(key, value)
            _validate_drain_row(row)
            try:
                conn.execute(
                    "UPDATE drain_runs SET resource_status = ?, ownership_ref = ?,"
                    " provider_instance_id = ?, termination_confirmed_at = ?, cleanup_error = ?"
                    " WHERE id = ?",
                    (
                        row["resource_status"],
                        row["ownership_ref"],
                        row["provider_instance_id"],
                        row["termination_confirmed_at"],
                        row["cleanup_error"],
                        drain_id,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise QueueStoreError(f"invalid resource update: {exc}") from exc
            return self._fetch_drain(conn, drain_id)

    def finish_drain_run(
        self,
        drain_id: int,
        *,
        status: str,
        finished_at: str | None = None,
        stop_reason: Any = _UNSET,
        summary_json: Any = _UNSET,
        total_cost_usd: Any = _UNSET,
    ) -> DrainRecord:
        if status not in ("completed", "stopped", "interrupted", "failed"):
            raise InvalidTransitionError(f"a drain cannot finish in status {status!r}")
        timestamp = finished_at if finished_at is not None else utc_now()
        _parse_timestamp(timestamp, "finished_at")
        with self.write_transaction() as conn:
            drain = self._fetch_drain(conn, drain_id)
            if drain.status != "running":
                raise InvalidTransitionError(
                    f"drain {drain_id} is already in status {drain.status!r}"
                )
            row = drain.to_dict()
            row["status"] = status
            row["finished_at"] = timestamp
            if stop_reason is not _UNSET:
                row["stop_reason"] = _validate_drain_field("stop_reason", stop_reason)
            if summary_json is not _UNSET:
                row["summary_json"] = _validate_drain_field("summary_json", summary_json)
            if total_cost_usd is not _UNSET:
                row["total_cost_usd"] = _validate_drain_field("total_cost_usd", total_cost_usd)
            _validate_drain_row(row)
            try:
                conn.execute(
                    "UPDATE drain_runs SET status = ?, finished_at = ?, stop_reason = ?,"
                    " summary_json = ?, total_cost_usd = ? WHERE id = ? AND status = 'running'",
                    (
                        row["status"],
                        row["finished_at"],
                        row["stop_reason"],
                        row["summary_json"],
                        row["total_cost_usd"],
                        drain_id,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise QueueStoreError(f"invalid drain finish: {exc}") from exc
            return self._fetch_drain(conn, drain_id)

    def list_unreclaimed_resources(self) -> list[DrainRecord]:
        placeholders = ", ".join("?" for _ in UNRECLAIMED_RESOURCE_STATUSES)
        rows = (
            self._connection()
            .execute(
                f"SELECT * FROM drain_runs WHERE resource_status IN ({placeholders}) ORDER BY id ASC",
                UNRECLAIMED_RESOURCE_STATUSES,
            )
            .fetchall()
        )
        return [DrainRecord(row) for row in rows]

    def get_attempt(self, job_id: int, attempt_no: int) -> AttemptRecord:
        _int_value(job_id, "job_id", 1)
        _int_value(attempt_no, "attempt_no", 1)
        attempt = self._fetch_attempt(self._connection(), job_id, attempt_no)
        if attempt is None:
            raise JobNotFoundError(f"attempt {attempt_no} for job {job_id} not found")
        return attempt

    def list_attempts(self, job_id: int) -> list[AttemptRecord]:
        _int_value(job_id, "job_id", 1)
        rows = (
            self._connection()
            .execute(
                "SELECT * FROM job_attempts WHERE job_id = ? ORDER BY attempt_no ASC", (job_id,)
            )
            .fetchall()
        )
        return [AttemptRecord(row) for row in rows]

    def reconcile_orphans(
        self,
        *,
        process_probe: _PROCESS_PROBE,
        reconcile_policy: str = "requeue",
        now: str | None = None,
        reclaim_hook: Any = None,
    ) -> ReconcileOutcome:
        if reconcile_policy not in RECONCILE_POLICIES:
            raise ValueError(f"reconcile_policy must be one of {RECONCILE_POLICIES}")
        if not callable(process_probe):
            raise QueueStoreError("process_probe must be callable")
        timestamp = now if now is not None else utc_now()
        _parse_timestamp(timestamp, "updated_at")
        reconciled_drains: list[int] = []
        requeued_jobs: list[int] = []
        failed_jobs: list[int] = []
        unconfirmed_jobs: list[int] = []
        with self.write_transaction() as conn:
            running_drains = conn.execute(
                "SELECT id FROM drain_runs WHERE status = 'running' ORDER BY id ASC"
            ).fetchall()
            for row in running_drains:
                drain_id = int(row[0])
                conn.execute(
                    "UPDATE drain_runs SET status = 'failed', finished_at = ?, stop_reason = ?"
                    " WHERE id = ? AND status = 'running'",
                    (timestamp, RECONCILED_AFTER_CRASH, drain_id),
                )
                reconciled_drains.append(drain_id)
            orphan_rows = conn.execute(
                "SELECT * FROM jobs WHERE status = 'running' ORDER BY id ASC"
            ).fetchall()
            for row in orphan_rows:
                job = JobRecord(row)
                attempt = self._fetch_attempt(conn, job.id, job.attempt_count)
                metadata = (
                    _load_json_object(attempt.runner_metadata_json)
                    if attempt is not None and attempt.runner_metadata_json is not None
                    else None
                )
                try:
                    outcome = process_probe(metadata or {})
                except Exception:
                    outcome = PROCESS_UNKNOWN
                if outcome == PROCESS_STOPPED:
                    if attempt is not None and reclaim_hook is not None:
                        try:
                            reclaimed = _call_reclaim_hook(
                                reclaim_hook, job, attempt, metadata or {}
                            )
                        except Exception:
                            reclaimed = False
                        if reclaimed is False:
                            conn.execute(
                                "UPDATE jobs SET last_error = ?, updated_at = ?"
                                " WHERE id = ? AND status = 'running' AND attempt_count = ?",
                                (_ORPHAN_RECLAIM_FAILED, timestamp, job.id, job.attempt_count),
                            )
                            unconfirmed_jobs.append(job.id)
                            continue
                    if attempt is not None:
                        conn.execute(
                            "UPDATE job_attempts SET status = 'failed', finished_at = ?,"
                            " stop_reason = ? WHERE job_id = ? AND attempt_no = ?"
                            " AND status = 'running'",
                            (timestamp, RECONCILED_ORPHAN_RUNNING, job.id, attempt.attempt_no),
                        )
                    remaining = job.max_attempts - job.attempt_count
                    if reconcile_policy == "requeue" and remaining > 0:
                        new_status = "queued"
                        requeued_jobs.append(job.id)
                    else:
                        new_status = "failed"
                        failed_jobs.append(job.id)
                    conn.execute(
                        "UPDATE jobs SET status = ?, current_drain_id = NULL, last_error = ?,"
                        " updated_at = ?, result_json = NULL, result_path = NULL,"
                        " patch_path = NULL, patch_sha256 = NULL, patch_bytes = NULL"
                        " WHERE id = ? AND status = 'running' AND attempt_count = ?",
                        (
                            new_status,
                            RECONCILED_ORPHAN_RUNNING,
                            timestamp,
                            job.id,
                            job.attempt_count,
                        ),
                    )
                else:
                    reason = (
                        f"{ORPHAN_STOP_UNCONFIRMED}:{outcome}"
                        if isinstance(outcome, str) and outcome
                        else ORPHAN_STOP_UNCONFIRMED
                    )
                    conn.execute(
                        "UPDATE jobs SET last_error = ?, updated_at = ?"
                        " WHERE id = ? AND status = 'running' AND attempt_count = ?",
                        (reason, timestamp, job.id, job.attempt_count),
                    )
                    unconfirmed_jobs.append(job.id)
        return ReconcileOutcome(
            reconciled_drain_ids=tuple(reconciled_drains),
            requeued_job_ids=tuple(requeued_jobs),
            failed_job_ids=tuple(failed_jobs),
            unconfirmed_job_ids=tuple(unconfirmed_jobs),
        )


__all__ = [
    "AGENT_BIN_MODES",
    "AGENT_CONFIG_MODES",
    "ATTEMPT_STATUSES",
    "DATA_POLICIES",
    "DRAIN_STATUSES",
    "ISOLATION_POLICIES",
    "JOB_STATUSES",
    "ORPHAN_STOP_UNCONFIRMED",
    "PROCESS_RUNNING",
    "PROCESS_STOPPED",
    "PROCESS_UNKNOWN",
    "RECONCILE_POLICIES",
    "RECONCILED_AFTER_CRASH",
    "RECONCILED_ORPHAN_RUNNING",
    "RESOURCE_STATUSES",
    "TARGET_MODES",
    "UNRECLAIMED_RESOURCE_STATUSES",
    "AttemptRecord",
    "ConflictError",
    "DrainRecord",
    "InvalidTransitionError",
    "JobNotFoundError",
    "JobRecord",
    "PolicyViolationError",
    "QueueStore",
    "QueueStoreError",
    "ReconcileOutcome",
    "SqliteQueueStore",
    "utc_now",
]
