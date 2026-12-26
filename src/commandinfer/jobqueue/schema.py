"""SQLite schema for the zero-trust job queue (Phase 0, Issue #49).

This module defines the DDL and the connection settings only.  It does not
implement the QueueStore CRUD, leases or state transitions; those arrive in a
later Issue.  Crucially, row-level conditions that need another table or a
timestamp ordering (state-transition order, ``destinations.yaml`` agreement,
date formats and ordering, raw-key absence) are *not* row CHECKs: the future
QueueStore verifies them in the same transaction.  See
``docs/design-zero-trust-queue.md``.

Initialization is atomic and concurrency-safe: ``busy_timeout`` is set first, a
call from inside an open transaction is refused, and checking, creating the
four tables and recording the version all happen inside ``BEGIN IMMEDIATE``.
A database that already holds another application's tables is refused.
"""

from __future__ import annotations

import sqlite3
import time
from typing import Any

from commandinfer.contracts.agent_result import STOP_CLASSES

SCHEMA_VERSION = 1
TABLE_NAMES = ("schema_meta", "drain_runs", "jobs", "job_attempts")

_BUSY_TIMEOUT_MS = 5000
_SYNCHRONOUS_FULL = 2
_WAL_ATTEMPTS = 20
_WAL_RETRY_SECONDS = 0.05
# Trim spaces, tabs, newlines, vertical tab and form feed; ``trim(x)`` alone
# strips only spaces.
_WHITESPACE = "' ' || char(9) || char(10) || char(11) || char(12) || char(13)"


class SchemaInitializationError(RuntimeError):
    """Raised when an existing database cannot be initialized safely."""


def _not_blank(column: str) -> str:
    return f"{column} IS NULL OR trim({column}, {_WHITESPACE}) <> ''"


def _non_blank(column: str) -> str:
    return f"{column} IS NOT NULL AND trim({column}, {_WHITESPACE}) <> ''"


def _json_shape(column: str, kind: str) -> str:
    return (
        f"{column} IS NULL OR (trim({column}, {_WHITESPACE}) <> '' AND "
        f"CASE WHEN json_valid({column}) THEN json_type({column}) = '{kind}' ELSE 0 END)"
    )


def _json_nonempty_array(column: str) -> str:
    return (
        f"{column} IS NOT NULL AND trim({column}, {_WHITESPACE}) <> '' AND "
        f"CASE WHEN json_valid({column}) THEN "
        f"CASE WHEN json_type({column}) = 'array' THEN json_array_length({column}) > 0 "
        f"ELSE 0 END ELSE 0 END"
    )


def _integer(column: str, *, nullable: bool, minimum: int | None = None) -> str:
    expression = f"typeof({column}) = 'integer'"
    if minimum is not None:
        expression += f" AND {column} >= {minimum}"
    return f"{column} IS NULL OR ({expression})" if nullable else f"({expression})"


def _real(column: str, *, nullable: bool, minimum: int | None = None) -> str:
    expression = f"typeof({column}) IN ('integer', 'real')"
    if minimum is not None:
        expression += f" AND {column} >= {minimum}"
    return f"{column} IS NULL OR ({expression})" if nullable else f"({expression})"


def _flag(column: str, *, nullable: bool) -> str:
    expression = f"typeof({column}) = 'integer' AND {column} IN (0, 1)"
    return f"{column} IS NULL OR ({expression})" if nullable else f"({expression})"


def _render_table(name: str, entries: list[str]) -> str:
    body = ",\n".join(f"    {entry}" for entry in entries)
    return f"CREATE TABLE {name} (\n{body}\n)"


def _schema_meta_sql() -> str:
    return _render_table(
        "schema_meta",
        [
            "key TEXT PRIMARY KEY NOT NULL",
            "value TEXT NOT NULL",
            f"CHECK ({_not_blank('key')})",
            f"CHECK ({_not_blank('value')})",
        ],
    )


def _drain_runs_sql() -> str:
    columns = [
        "id INTEGER PRIMARY KEY AUTOINCREMENT",
        "status TEXT NOT NULL",
        "resource_status TEXT NOT NULL DEFAULT 'none'",
        "ownership_ref TEXT",
        "provider_instance_id TEXT",
        "termination_confirmed_at TEXT",
        "cleanup_error TEXT",
        "billing_start_at TEXT",
        "hourly_rate_usd REAL",
        "deadline_at TEXT",
        "termination_grace_seconds INTEGER",
        "provider_name TEXT",
        "provider_billing TEXT",
        "budget_usd REAL",
        "max_runtime_seconds INTEGER",
        "idle_timeout_seconds INTEGER",
        "max_consecutive_errors INTEGER",
        "fixed_cost_usd REAL",
        "stop_reason TEXT",
        "total_cost_usd REAL",
        "started_at TEXT",
        "finished_at TEXT",
        "summary_json TEXT",
    ]
    checks = [
        "status IN ('running', 'completed', 'stopped', 'interrupted', 'failed')",
        "resource_status IN ('none', 'provisioning', 'active', 'terminating', "
        "'terminated', 'cleanup_failed')",
        "(resource_status = 'terminated') = (termination_confirmed_at IS NOT NULL)",
        "resource_status = 'none' OR ownership_ref IS NOT NULL OR provider_instance_id IS NOT NULL",
        "resource_status <> 'none' OR provider_instance_id IS NULL",
        "resource_status <> 'cleanup_failed' OR cleanup_error IS NOT NULL",
        "(status = 'running') = (finished_at IS NULL)",
        _real("hourly_rate_usd", nullable=True, minimum=0),
        _integer("termination_grace_seconds", nullable=True, minimum=0),
        _real("budget_usd", nullable=True, minimum=0),
        _integer("max_runtime_seconds", nullable=True, minimum=0),
        _integer("idle_timeout_seconds", nullable=True, minimum=0),
        _integer("max_consecutive_errors", nullable=True, minimum=0),
        _real("fixed_cost_usd", nullable=True, minimum=0),
        _real("total_cost_usd", nullable=True, minimum=0),
        _json_shape("summary_json", "object"),
    ]
    for column in (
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
        "summary_json",
    ):
        checks.append(_not_blank(column))
    entries = columns + [f"CHECK ({check})" for check in checks]
    return _render_table("drain_runs", entries)


def _jobs_sql() -> str:
    columns = [
        "id INTEGER PRIMARY KEY AUTOINCREMENT",
        "status TEXT NOT NULL DEFAULT 'queued'",
        "data_policy TEXT NOT NULL DEFAULT 'local_only'",
        "approved_destination_ids_json TEXT",
        "destination_policy_version TEXT",
        "target_mode TEXT NOT NULL",
        "repo_path TEXT",
        "base_ref TEXT",
        "base_sha TEXT",
        "docker_image TEXT",
        "image_digest TEXT",
        "target_container TEXT",
        "workdir_in_container TEXT",
        "resolve_at_runtime INTEGER NOT NULL DEFAULT 0",
        "isolation_policy TEXT NOT NULL DEFAULT 'strict'",
        "prompt TEXT NOT NULL",
        "verify_cmd TEXT",
        "allow_empty_patch INTEGER NOT NULL DEFAULT 0",
        "agent_harness TEXT NOT NULL",
        "agent_bin_mode TEXT NOT NULL DEFAULT 'auto'",
        "agent_bin_path TEXT",
        "agent_bin_host_path TEXT",
        "agent_config_mode TEXT NOT NULL DEFAULT 'inject'",
        "harness_options_json TEXT",
        "docker_platform TEXT",
        "extra_env_json TEXT",
        "tags_json TEXT",
        "priority INTEGER NOT NULL DEFAULT 0",
        "attempt_count INTEGER NOT NULL DEFAULT 0",
        "max_attempts INTEGER NOT NULL DEFAULT 2",
        "max_iterations INTEGER",
        "timeout_seconds INTEGER",
        "current_drain_id INTEGER REFERENCES drain_runs(id) ON DELETE RESTRICT",
        "retry_meta_prompt TEXT",
        "last_error TEXT",
        "result_json TEXT",
        "result_path TEXT",
        "patch_path TEXT",
        "patch_sha256 TEXT",
        "patch_bytes INTEGER",
        "applied_commit TEXT",
        "applied_at TEXT",
        "created_at TEXT NOT NULL",
        "updated_at TEXT NOT NULL",
    ]
    checks = [
        "status IN ('queued', 'running', 'retry_pending', 'verified_ready', "
        "'review_ready', 'failed', 'applied', 'cancelled')",
        "data_policy IN ('local_only', 'approved_endpoints', 'cloud_allowed')",
        "target_mode IN ('repo', 'image', 'container')",
        "isolation_policy IN ('strict', 'proxy_only')",
        "agent_bin_mode IN ('auto', 'image', 'mount')",
        "agent_config_mode IN ('inject', 'image', 'merge')",
        _flag("allow_empty_patch", nullable=False),
        _flag("resolve_at_runtime", nullable=False),
        "(status = 'running') = (current_drain_id IS NOT NULL)",
        f"target_mode <> 'repo' OR ({_non_blank('repo_path')})",
        f"target_mode <> 'image' OR ({_non_blank('docker_image')})",
        f"target_mode <> 'container' OR ({_non_blank('target_container')})",
        "isolation_policy <> 'proxy_only' OR "
        "(target_mode = 'container' AND data_policy = 'cloud_allowed')",
        f"status <> 'verified_ready' OR ({_non_blank('verify_cmd')} AND {_non_blank('base_sha')})",
        "data_policy <> 'approved_endpoints' OR ("
        + _json_nonempty_array("approved_destination_ids_json")
        + f" AND {_non_blank('destination_policy_version')})",
        _json_shape("approved_destination_ids_json", "array"),
        _json_shape("harness_options_json", "object"),
        _json_shape("extra_env_json", "object"),
        _json_shape("tags_json", "array"),
        _json_shape("result_json", "object"),
        _integer("priority", nullable=False),
        _integer("attempt_count", nullable=False, minimum=0),
        _integer("max_attempts", nullable=False, minimum=1),
        _integer("max_iterations", nullable=True, minimum=1),
        _integer("timeout_seconds", nullable=True, minimum=1),
        _integer("patch_bytes", nullable=True, minimum=0),
    ]
    for column in (
        "approved_destination_ids_json",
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
        "harness_options_json",
        "docker_platform",
        "extra_env_json",
        "tags_json",
        "retry_meta_prompt",
        "last_error",
        "result_json",
        "result_path",
        "patch_path",
        "patch_sha256",
        "applied_commit",
        "applied_at",
        "created_at",
        "updated_at",
    ):
        checks.append(_not_blank(column))
    entries = columns + [f"CHECK ({check})" for check in checks]
    return _render_table("jobs", entries)


def _job_attempts_sql() -> str:
    stop_classes = ", ".join(f"'{stop}'" for stop in STOP_CLASSES)
    columns = [
        "id INTEGER PRIMARY KEY AUTOINCREMENT",
        "job_id INTEGER NOT NULL REFERENCES jobs(id) ON DELETE RESTRICT",
        "attempt_no INTEGER NOT NULL",
        "drain_id INTEGER REFERENCES drain_runs(id) ON DELETE RESTRICT",
        "status TEXT NOT NULL",
        "agent_harness TEXT",
        "model_name TEXT",
        "data_policy TEXT NOT NULL",
        "destination_ids_json TEXT",
        "base_sha TEXT",
        "image_digest TEXT",
        "container_owned INTEGER NOT NULL DEFAULT 0",
        "isolation_level TEXT NOT NULL DEFAULT 'strict'",
        "proxy_token_id TEXT",
        "patch_safety_passed INTEGER",
        "patch_sha256 TEXT",
        "patch_bytes INTEGER",
        "result_path TEXT",
        "patch_path TEXT",
        "verify_executed INTEGER",
        "verify_passed INTEGER",
        "verify_exit_code INTEGER",
        "inference_requests INTEGER",
        "prompt_tokens INTEGER",
        "completion_tokens INTEGER",
        "allowed_requests INTEGER",
        "rejected_403 INTEGER",
        "rejected_redirect INTEGER",
        "upstream_timeout INTEGER",
        "upstream_error INTEGER",
        "client_disconnect INTEGER",
        "kev_requests INTEGER",
        "bytes_in INTEGER",
        "bytes_out INTEGER",
        "stop_reason TEXT",
        "stop_class TEXT",
        "exit_code INTEGER",
        "retry_reason TEXT",
        "runner_metadata_json TEXT",
        "lease_expires_at TEXT",
        "started_at TEXT",
        "finished_at TEXT",
    ]
    checks = [
        "status IN ('running', 'succeeded', 'failed', 'timed_out', 'interrupted', 'aborted')",
        "data_policy IN ('local_only', 'approved_endpoints', 'cloud_allowed')",
        "isolation_level IN ('strict', 'proxy_only')",
        "retry_reason IS NULL OR retry_reason IN ('empty_patch', 'unverified_turn_limit')",
        f"stop_class IS NULL OR stop_class IN ({stop_classes})",
        _integer("attempt_no", nullable=False, minimum=1),
        _flag("container_owned", nullable=False),
        _flag("patch_safety_passed", nullable=True),
        _integer("patch_bytes", nullable=True, minimum=0),
        _flag("verify_executed", nullable=True),
        _flag("verify_passed", nullable=True),
        _integer("verify_exit_code", nullable=True),
        _integer("inference_requests", nullable=True, minimum=0),
        _integer("prompt_tokens", nullable=True, minimum=0),
        _integer("completion_tokens", nullable=True, minimum=0),
        _integer("allowed_requests", nullable=True, minimum=0),
        _integer("rejected_403", nullable=True, minimum=0),
        _integer("rejected_redirect", nullable=True, minimum=0),
        _integer("upstream_timeout", nullable=True, minimum=0),
        _integer("upstream_error", nullable=True, minimum=0),
        _integer("client_disconnect", nullable=True, minimum=0),
        _integer("kev_requests", nullable=True, minimum=0),
        _integer("bytes_in", nullable=True, minimum=0),
        _integer("bytes_out", nullable=True, minimum=0),
        _integer("exit_code", nullable=True),
        "(status = 'running') = (finished_at IS NULL)",
        "COALESCE(verify_executed, 0) = 1 OR (verify_passed IS NULL AND verify_exit_code IS NULL)",
        "verify_executed IS NOT 1 OR verify_passed IS NOT NULL",
        "verify_executed IS NOT 1 OR verify_exit_code IS NOT NULL",
        "verify_passed IS NOT 1 OR verify_exit_code IS 0",
        _json_shape("destination_ids_json", "array"),
        _json_shape("runner_metadata_json", "object"),
    ]
    for column in (
        "agent_harness",
        "model_name",
        "destination_ids_json",
        "base_sha",
        "image_digest",
        "proxy_token_id",
        "patch_sha256",
        "result_path",
        "patch_path",
        "stop_reason",
        "runner_metadata_json",
        "lease_expires_at",
        "started_at",
        "finished_at",
    ):
        checks.append(_not_blank(column))
    entries = columns + [f"CHECK ({check})" for check in checks]
    entries.append("UNIQUE (job_id, attempt_no)")
    return _render_table("job_attempts", entries)


def ddl_statements() -> tuple[str, ...]:
    """Return the CREATE TABLE statements in dependency order."""
    return (
        _schema_meta_sql(),
        _drain_runs_sql(),
        _jobs_sql(),
        _job_attempts_sql(),
    )


def _enable_wal(conn: sqlite3.Connection) -> None:
    """Switch to WAL, retrying while another initializer holds the database.

    ``PRAGMA journal_mode=WAL`` needs an exclusive lock and can return
    ``database is locked`` without waiting on the busy handler, so a concurrent
    first initialization is retried a few times.  WAL is persistent, so a database
    that already uses it is only read: parallel workers that open their own
    connection never compete for that exclusive lock.
    """
    last_error: sqlite3.OperationalError | None = None
    for _ in range(_WAL_ATTEMPTS):
        try:
            if str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal":
                return
            conn.execute("PRAGMA journal_mode=WAL")
            return
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc).lower():
                raise
            last_error = exc
            time.sleep(_WAL_RETRY_SECONDS)
    raise SchemaInitializationError(f"could not enable WAL: {last_error}")


def _apply_busy_timeout(conn: sqlite3.Connection) -> None:
    conn.execute(f"PRAGMA busy_timeout={_BUSY_TIMEOUT_MS}")


def _apply_final_pragmas(conn: sqlite3.Connection) -> dict[str, Any]:
    _enable_wal(conn)
    conn.execute("PRAGMA synchronous=FULL")
    conn.execute("PRAGMA foreign_keys=ON")
    applied = {
        "journal_mode": str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower(),
        "synchronous": int(conn.execute("PRAGMA synchronous").fetchone()[0]),
        "foreign_keys": int(conn.execute("PRAGMA foreign_keys").fetchone()[0]),
        "busy_timeout": int(conn.execute("PRAGMA busy_timeout").fetchone()[0]),
    }
    if applied["journal_mode"] not in ("wal", "memory"):
        raise SchemaInitializationError(f"journal_mode is {applied['journal_mode']!r}")
    if applied["synchronous"] != _SYNCHRONOUS_FULL:
        raise SchemaInitializationError("synchronous is not FULL")
    if applied["foreign_keys"] != 1:
        raise SchemaInitializationError("foreign_keys is not ON")
    if applied["busy_timeout"] != _BUSY_TIMEOUT_MS:
        raise SchemaInitializationError("busy_timeout is not set")
    return applied


def configure_connection(conn: sqlite3.Connection) -> dict[str, Any]:
    """Set the required pragmas outside a transaction and verify they applied.

    ``busy_timeout`` is set first so a concurrent initializer waits instead of
    failing.  ``:memory:`` databases cannot use WAL, so ``memory`` is accepted
    there.  ``initialize_schema`` applies the file-changing pragmas only after it
    has accepted the database, so a refused database is not touched.
    """
    _apply_busy_timeout(conn)
    return _apply_final_pragmas(conn)


def _rollback_quietly(conn: sqlite3.Connection) -> None:
    try:
        conn.execute("ROLLBACK")
    except sqlite3.OperationalError:
        pass


def _table_names(conn: sqlite3.Connection) -> set[str]:
    return {
        str(row[0])
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        )
    }


def initialize_schema(conn: sqlite3.Connection) -> dict[str, Any]:
    """Create the schema on a fresh database, or validate an existing one.

    A call from inside an open transaction is refused.  Checking, creating and
    recording the version happen inside one ``BEGIN IMMEDIATE`` transaction,
    ended with SQL ``COMMIT``/``ROLLBACK`` so an ``autocommit=True`` connection
    behaves the same: a failure leaves no table behind and no open transaction.
    Two concurrent initializers serialize.  The database is accepted (or created)
    before WAL is enabled, so a foreign, partial or wrong-version database keeps
    its journal mode and content.
    """
    if conn.in_transaction:
        raise SchemaInitializationError("cannot initialize schema inside an open transaction")
    _apply_busy_timeout(conn)
    conn.execute("BEGIN IMMEDIATE")
    try:
        existing = _table_names(conn)
        present = set(TABLE_NAMES) & existing
        foreign = existing - set(TABLE_NAMES)
        if not present:
            if foreign:
                raise SchemaInitializationError(
                    f"database holds other application tables {sorted(foreign)}; refusing"
                )
            for statement in ddl_statements():
                conn.execute(statement)
            conn.execute(
                "INSERT INTO schema_meta (key, value) VALUES ('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )
        elif present != set(TABLE_NAMES):
            missing = sorted(set(TABLE_NAMES) - present)
            raise SchemaInitializationError(
                f"partial schema: missing tables {missing}; refusing to migrate or drop"
            )
        else:
            row = conn.execute(
                "SELECT value FROM schema_meta WHERE key = 'schema_version'"
            ).fetchone()
            if row is None or str(row[0]) != str(SCHEMA_VERSION):
                found = None if row is None else row[0]
                raise SchemaInitializationError(
                    f"unsupported schema_version {found!r}; expected {SCHEMA_VERSION}"
                )
        conn.execute("COMMIT")
    except BaseException:
        _rollback_quietly(conn)
        raise
    return _apply_final_pragmas(conn)


__all__ = [
    "SCHEMA_VERSION",
    "TABLE_NAMES",
    "SchemaInitializationError",
    "configure_connection",
    "ddl_statements",
    "initialize_schema",
]
