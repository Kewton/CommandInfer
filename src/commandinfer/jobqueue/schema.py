"""SQLite schema for the zero-trust job queue (Phase 0, Issue #49).

This module defines the DDL and the connection settings only.  It does not
implement the QueueStore CRUD, leases or state transitions; those arrive in a
later Issue.  Crucially, row-level conditions that need another table or a
timestamp ordering (state-transition order, ``destinations.yaml`` agreement,
date formats and ordering, raw-key absence) are *not* row CHECKs: the future
QueueStore verifies them in the same transaction.  See
``docs/design-zero-trust-queue.md``.
"""

from __future__ import annotations

import sqlite3
from typing import Any

from commandinfer.contracts.agent_result import STOP_CLASSES

SCHEMA_VERSION = 1
TABLE_NAMES = ("schema_meta", "drain_runs", "jobs", "job_attempts")

_BUSY_TIMEOUT_MS = 5000
_SYNCHRONOUS_FULL = 2


class SchemaInitializationError(RuntimeError):
    """Raised when an existing database cannot be initialized safely."""


def _not_blank(column: str) -> str:
    return f"{column} IS NULL OR trim({column}) <> ''"


def _json_shape(column: str, kind: str) -> str:
    return (
        f"{column} IS NULL OR (trim({column}) <> '' AND "
        f"CASE WHEN json_valid({column}) THEN json_type({column}) = '{kind}' ELSE 0 END)"
    )


def _json_nonempty_array(column: str) -> str:
    return (
        f"{column} IS NOT NULL AND trim({column}) <> '' AND "
        f"CASE WHEN json_valid({column}) THEN "
        f"CASE WHEN json_type({column}) = 'array' THEN json_array_length({column}) > 0 "
        f"ELSE 0 END ELSE 0 END"
    )


def _render_table(name: str, entries: list[str]) -> str:
    body = ",\n".join(f"    {entry}" for entry in entries)
    return f"CREATE TABLE {name} (\n{body}\n)"


def _schema_meta_sql() -> str:
    return _render_table(
        "schema_meta",
        [
            "key TEXT PRIMARY KEY",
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
        "hourly_rate_usd IS NULL OR hourly_rate_usd >= 0",
        "termination_grace_seconds IS NULL OR termination_grace_seconds >= 0",
        "budget_usd IS NULL OR budget_usd >= 0",
        "max_runtime_seconds IS NULL OR max_runtime_seconds >= 0",
        "total_cost_usd IS NULL OR total_cost_usd >= 0",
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
        "max_attempts INTEGER NOT NULL DEFAULT 1",
        "max_iterations INTEGER",
        "timeout_seconds INTEGER",
        "current_drain_id INTEGER REFERENCES drain_runs(id) ON DELETE RESTRICT",
        "retry_meta_prompt TEXT",
        "last_error TEXT",
        "result_json TEXT",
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
        "allow_empty_patch IN (0, 1)",
        "resolve_at_runtime IN (0, 1)",
        "(status = 'running') = (current_drain_id IS NOT NULL)",
        "target_mode <> 'repo' OR (repo_path IS NOT NULL AND trim(repo_path) <> '')",
        "target_mode <> 'image' OR (docker_image IS NOT NULL AND trim(docker_image) <> '')",
        "target_mode <> 'container' OR "
        "(target_container IS NOT NULL AND trim(target_container) <> '')",
        "isolation_policy <> 'proxy_only' OR "
        "(target_mode = 'container' AND data_policy = 'cloud_allowed')",
        "status <> 'verified_ready' OR (verify_cmd IS NOT NULL AND trim(verify_cmd) <> '' "
        "AND base_sha IS NOT NULL AND trim(base_sha) <> '')",
        "data_policy <> 'approved_endpoints' OR ("
        + _json_nonempty_array("approved_destination_ids_json")
        + " AND destination_policy_version IS NOT NULL "
        "AND trim(destination_policy_version) <> '')",
        _json_shape("approved_destination_ids_json", "array"),
        _json_shape("harness_options_json", "object"),
        _json_shape("extra_env_json", "object"),
        _json_shape("tags_json", "array"),
        _json_shape("result_json", "object"),
        "attempt_count >= 0",
        "max_attempts >= 1",
        "max_iterations IS NULL OR max_iterations >= 1",
        "timeout_seconds IS NULL OR timeout_seconds > 0",
        "patch_bytes IS NULL OR patch_bytes >= 0",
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
        "verify_executed INTEGER",
        "verify_passed INTEGER",
        "verify_exit_code INTEGER",
        "inference_requests INTEGER",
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
        "attempt_no >= 1",
        "container_owned IN (0, 1)",
        "patch_safety_passed IS NULL OR patch_safety_passed IN (0, 1)",
        "verify_executed IS NULL OR verify_executed IN (0, 1)",
        "verify_passed IS NULL OR verify_passed IN (0, 1)",
        "(status = 'running') = (finished_at IS NULL)",
        "COALESCE(verify_executed, 0) = 1 OR (verify_passed IS NULL AND verify_exit_code IS NULL)",
        "verify_passed IS NOT 1 OR verify_exit_code = 0",
        _json_shape("destination_ids_json", "array"),
        _json_shape("runner_metadata_json", "object"),
        "patch_bytes IS NULL OR patch_bytes >= 0",
        "inference_requests IS NULL OR inference_requests >= 0",
    ]
    for column in (
        "agent_harness",
        "model_name",
        "destination_ids_json",
        "base_sha",
        "image_digest",
        "proxy_token_id",
        "patch_sha256",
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


def configure_connection(conn: sqlite3.Connection) -> dict[str, Any]:
    """Set the required pragmas outside a transaction and verify they applied.

    ``:memory:`` databases cannot use WAL, so ``memory`` is accepted there.
    """
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=FULL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute(f"PRAGMA busy_timeout={_BUSY_TIMEOUT_MS}")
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


def initialize_schema(conn: sqlite3.Connection) -> dict[str, Any]:
    """Create the schema on a fresh database, or validate an existing one.

    Only a database with none of the four tables is initialized.  A partial
    schema or a different ``schema_version`` is an error: nothing is migrated
    or dropped.
    """
    applied = configure_connection(conn)
    existing = {
        str(row[0])
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        )
    }
    present = set(TABLE_NAMES) & existing
    if not present:
        with conn:
            for statement in ddl_statements():
                conn.execute(statement)
            conn.execute(
                "INSERT INTO schema_meta (key, value) VALUES ('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )
        return applied
    if present != set(TABLE_NAMES):
        missing = sorted(set(TABLE_NAMES) - present)
        raise SchemaInitializationError(
            f"partial schema: missing tables {missing}; refusing to migrate or drop"
        )
    row = conn.execute("SELECT value FROM schema_meta WHERE key = 'schema_version'").fetchone()
    if row is None or str(row[0]) != str(SCHEMA_VERSION):
        found = None if row is None else row[0]
        raise SchemaInitializationError(
            f"unsupported schema_version {found!r}; expected {SCHEMA_VERSION}"
        )
    return applied


__all__ = [
    "SCHEMA_VERSION",
    "TABLE_NAMES",
    "SchemaInitializationError",
    "configure_connection",
    "ddl_statements",
    "initialize_schema",
]
