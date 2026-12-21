"""Schema tests for the zero-trust job queue (Phase 0, Issue #49).

Every case uses a synthetic database; nothing here starts a provider, a
container or an evaluation.
"""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

import pytest

from commandinfer.jobqueue import schema

REPO_ROOT = Path(__file__).resolve().parent.parent
DESIGN_DOC = REPO_ROOT / "docs" / "design-zero-trust-queue.md"

JOB_DEFAULTS = {
    "status": "queued",
    "data_policy": "local_only",
    "target_mode": "repo",
    "repo_path": "/repo",
    "prompt": "fix the bug",
    "agent_harness": "cmd",
    "created_at": "2026-01-01T00:00:00Z",
    "updated_at": "2026-01-01T00:00:00Z",
}
DRAIN_DEFAULTS = {"status": "running", "resource_status": "none"}
ATTEMPT_DEFAULTS = {"attempt_no": 1, "status": "running", "data_policy": "local_only"}


@pytest.fixture
def conn() -> sqlite3.Connection:
    connection = sqlite3.connect(":memory:")
    schema.initialize_schema(connection)
    try:
        yield connection
    finally:
        connection.close()


def _insert(connection: sqlite3.Connection, table: str, row: dict[str, object]) -> int:
    columns = ", ".join(row)
    placeholders = ", ".join("?" for _ in row)
    cursor = connection.execute(
        f"INSERT INTO {table} ({columns}) VALUES ({placeholders})", tuple(row.values())
    )
    return int(cursor.lastrowid)


def insert_job(connection: sqlite3.Connection, **overrides: object) -> int:
    return _insert(connection, "jobs", {**JOB_DEFAULTS, **overrides})


def insert_drain(connection: sqlite3.Connection, **overrides: object) -> int:
    return _insert(connection, "drain_runs", {**DRAIN_DEFAULTS, **overrides})


def insert_attempt(connection: sqlite3.Connection, job_id: int, **overrides: object) -> int:
    return _insert(connection, "job_attempts", {"job_id": job_id, **ATTEMPT_DEFAULTS, **overrides})


# ---------------------------------------------------------------------------
# DDL generation and initialization
# ---------------------------------------------------------------------------


def test_ddl_statements_define_all_tables_in_order() -> None:
    statements = schema.ddl_statements()
    assert len(statements) == 4
    positions = []
    for table in schema.TABLE_NAMES:
        marker = f"CREATE TABLE {table} "
        match = next((i for i, sql in enumerate(statements) if marker in sql), None)
        assert match is not None, table
        positions.append(match)
    assert positions == sorted(positions)
    assert all("CHECK" in sql for sql in statements)


def test_initialize_schema_creates_tables_and_version(conn: sqlite3.Connection) -> None:
    tables = {
        str(row[0])
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        )
    }
    assert set(schema.TABLE_NAMES) <= tables
    version = conn.execute("SELECT value FROM schema_meta WHERE key = 'schema_version'").fetchone()
    assert version == (str(schema.SCHEMA_VERSION),)


def test_initialize_schema_sets_pragmas_on_file_database(tmp_path: Path) -> None:
    connection = sqlite3.connect(tmp_path / "queue.db")
    try:
        applied = schema.initialize_schema(connection)
    finally:
        connection.close()
    assert applied == {
        "journal_mode": "wal",
        "synchronous": 2,
        "foreign_keys": 1,
        "busy_timeout": 5000,
    }


def test_initialize_schema_allows_memory_journal_mode() -> None:
    connection = sqlite3.connect(":memory:")
    try:
        applied = schema.initialize_schema(connection)
    finally:
        connection.close()
    assert applied["journal_mode"] == "memory"
    assert applied["foreign_keys"] == 1


def test_initialize_schema_is_idempotent(conn: sqlite3.Connection) -> None:
    schema.initialize_schema(conn)
    version = conn.execute("SELECT value FROM schema_meta WHERE key = 'schema_version'").fetchone()
    assert version == (str(schema.SCHEMA_VERSION),)


def test_initialize_schema_rejects_partial_schema() -> None:
    connection = sqlite3.connect(":memory:")
    connection.execute("CREATE TABLE schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    with pytest.raises(schema.SchemaInitializationError, match="partial schema"):
        schema.initialize_schema(connection)
    connection.close()


def test_initialize_schema_rejects_unknown_version(tmp_path: Path) -> None:
    connection = sqlite3.connect(tmp_path / "queue.db")
    schema.initialize_schema(connection)
    connection.execute("UPDATE schema_meta SET value = '99' WHERE key = 'schema_version'")
    connection.commit()
    with pytest.raises(schema.SchemaInitializationError, match="schema_version"):
        schema.initialize_schema(connection)
    connection.close()


# ---------------------------------------------------------------------------
# jobs: data policy and approved destinations
# ---------------------------------------------------------------------------


def test_jobs_default_data_policy_is_local_only(conn: sqlite3.Connection) -> None:
    conn.execute(
        "INSERT INTO jobs (status, target_mode, repo_path, prompt, agent_harness, "
        "created_at, updated_at) VALUES ('queued', 'repo', '/repo', 'p', 'h', 'a', 'b')"
    )
    assert conn.execute("SELECT data_policy FROM jobs").fetchone() == ("local_only",)


def test_approved_endpoints_requires_ids_and_policy_version(conn: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        insert_job(conn, data_policy="approved_endpoints")
    with pytest.raises(sqlite3.IntegrityError):
        insert_job(
            conn,
            data_policy="approved_endpoints",
            approved_destination_ids_json="[]",
            destination_policy_version="v1",
        )
    with pytest.raises(sqlite3.IntegrityError):
        insert_job(
            conn,
            data_policy="approved_endpoints",
            approved_destination_ids_json='["dest-1"]',
        )
    with pytest.raises(sqlite3.IntegrityError):
        insert_job(
            conn,
            data_policy="approved_endpoints",
            approved_destination_ids_json='["dest-1"]',
            destination_policy_version="   ",
        )
    insert_job(
        conn,
        data_policy="approved_endpoints",
        approved_destination_ids_json='["dest-1"]',
        destination_policy_version="v1",
    )


def test_proxy_only_rejects_invalid_combinations(conn: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        insert_job(conn, isolation_policy="proxy_only")
    with pytest.raises(sqlite3.IntegrityError):
        insert_job(
            conn,
            isolation_policy="proxy_only",
            target_mode="container",
            repo_path=None,
            target_container="c",
            data_policy="local_only",
        )
    with pytest.raises(sqlite3.IntegrityError):
        insert_job(conn, isolation_policy="proxy_only", data_policy="cloud_allowed")
    insert_job(
        conn,
        isolation_policy="proxy_only",
        target_mode="container",
        repo_path=None,
        target_container="c",
        data_policy="cloud_allowed",
    )


def test_verified_ready_requires_verify_cmd_and_base_sha(conn: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        insert_job(conn, status="verified_ready")
    with pytest.raises(sqlite3.IntegrityError):
        insert_job(conn, status="verified_ready", base_sha="sha1")
    with pytest.raises(sqlite3.IntegrityError):
        insert_job(conn, status="verified_ready", verify_cmd="pytest -q")
    with pytest.raises(sqlite3.IntegrityError):
        insert_job(
            conn,
            status="verified_ready",
            base_sha="sha1",
            verify_cmd="   ",
        )
    insert_job(conn, status="verified_ready", base_sha="sha1", verify_cmd="pytest -q")


def test_target_mode_requires_its_column(conn: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        insert_job(conn, repo_path=None)
    with pytest.raises(sqlite3.IntegrityError):
        insert_job(conn, target_mode="image")
    with pytest.raises(sqlite3.IntegrityError):
        insert_job(conn, target_mode="container")
    insert_job(conn, target_mode="image", repo_path=None, docker_image="img:tag")
    insert_job(conn, target_mode="container", repo_path=None, target_container="c")


def test_running_job_and_current_drain_are_consistent(conn: sqlite3.Connection) -> None:
    drain_id = insert_drain(conn)
    with pytest.raises(sqlite3.IntegrityError):
        insert_job(conn, status="running")
    insert_job(conn, status="running", current_drain_id=drain_id)
    with pytest.raises(sqlite3.IntegrityError):
        insert_job(conn, status="queued", current_drain_id=drain_id)


# ---------------------------------------------------------------------------
# drain_runs: resource recovery state
# ---------------------------------------------------------------------------


def test_terminated_requires_confirmation_in_both_directions(conn: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        insert_drain(conn, status="completed", resource_status="terminated", finished_at="t")
    with pytest.raises(sqlite3.IntegrityError):
        insert_drain(
            conn,
            status="running",
            resource_status="active",
            termination_confirmed_at="2026-01-01T00:00:00Z",
        )
    insert_drain(
        conn,
        status="completed",
        resource_status="terminated",
        ownership_ref="owner-1",
        termination_confirmed_at="2026-01-01T00:00:00Z",
        finished_at="2026-01-01T00:00:00Z",
    )


def test_unconfirmed_resources_are_kept_trackable(conn: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        insert_drain(conn, resource_status="active")
    with pytest.raises(sqlite3.IntegrityError):
        insert_drain(conn, resource_status="none", provider_instance_id="pod-1")
    with pytest.raises(sqlite3.IntegrityError):
        insert_drain(conn, resource_status="cleanup_failed", ownership_ref="owner-1")
    insert_drain(conn, resource_status="active", ownership_ref="owner-1")
    insert_drain(conn, resource_status="active", provider_instance_id="pod-1")
    insert_drain(
        conn,
        resource_status="cleanup_failed",
        ownership_ref="owner-1",
        cleanup_error="terminate timed out",
    )


def test_running_rows_must_not_carry_finished_at(conn: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        insert_drain(conn, status="running", finished_at="t")
    with pytest.raises(sqlite3.IntegrityError):
        insert_drain(conn, status="completed")
    insert_drain(conn, status="completed", finished_at="t")
    job_id = insert_job(conn)
    with pytest.raises(sqlite3.IntegrityError):
        insert_attempt(conn, job_id, status="running", finished_at="t")
    with pytest.raises(sqlite3.IntegrityError):
        insert_attempt(conn, job_id, status="succeeded")
    insert_attempt(conn, job_id, status="succeeded", finished_at="t")


# ---------------------------------------------------------------------------
# job_attempts: uniqueness, foreign keys, verify consistency
# ---------------------------------------------------------------------------


def test_same_attempt_number_is_unique(conn: sqlite3.Connection) -> None:
    job_id = insert_job(conn)
    insert_attempt(conn, job_id, attempt_no=1)
    with pytest.raises(sqlite3.IntegrityError):
        insert_attempt(conn, job_id, attempt_no=1)
    insert_attempt(conn, job_id, attempt_no=2)


def test_foreign_key_violations_are_rejected(conn: sqlite3.Connection) -> None:
    job_id = insert_job(conn)
    with pytest.raises(sqlite3.IntegrityError):
        insert_attempt(conn, job_id, drain_id=999)
    with pytest.raises(sqlite3.IntegrityError):
        insert_attempt(conn, 999)
    with pytest.raises(sqlite3.IntegrityError):
        insert_job(conn, status="running", current_drain_id=999)


def test_verify_columns_are_consistent(conn: sqlite3.Connection) -> None:
    job_id = insert_job(conn)
    with pytest.raises(sqlite3.IntegrityError):
        insert_attempt(conn, job_id, verify_executed=0, verify_passed=1)
    with pytest.raises(sqlite3.IntegrityError):
        insert_attempt(conn, job_id, verify_passed=1)
    with pytest.raises(sqlite3.IntegrityError):
        insert_attempt(
            conn,
            job_id,
            verify_executed=1,
            verify_passed=1,
            verify_exit_code=1,
            status="succeeded",
            finished_at="t",
        )
    insert_attempt(
        conn,
        job_id,
        attempt_no=2,
        verify_executed=1,
        verify_passed=1,
        verify_exit_code=0,
        status="succeeded",
        finished_at="t",
    )
    insert_attempt(conn, job_id, attempt_no=3, verify_executed=0)


def test_retry_reason_and_stop_class_are_constrained(conn: sqlite3.Connection) -> None:
    job_id = insert_job(conn)
    with pytest.raises(sqlite3.IntegrityError):
        insert_attempt(conn, job_id, retry_reason="bogus")
    with pytest.raises(sqlite3.IntegrityError):
        insert_attempt(conn, job_id, stop_class="bogus")
    insert_attempt(conn, job_id, retry_reason="empty_patch", stop_class="budget")


# ---------------------------------------------------------------------------
# NULL, empty strings and JSON shapes
# ---------------------------------------------------------------------------


def test_required_strings_reject_null_and_blank(conn: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        insert_job(conn, prompt="   ")
    with pytest.raises(sqlite3.IntegrityError):
        insert_job(conn, repo_path="")
    with pytest.raises(sqlite3.IntegrityError):
        insert_job(conn, created_at="")
    with pytest.raises(sqlite3.IntegrityError):
        insert_job(conn, agent_harness=None)
    insert_job(conn, base_ref=None, verify_cmd=None)


def test_json_columns_check_shape(conn: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        insert_job(conn, tags_json=json.dumps({"a": 1}))
    with pytest.raises(sqlite3.IntegrityError):
        insert_job(conn, tags_json="not json")
    insert_job(conn, tags_json=json.dumps(["a"]))
    with pytest.raises(sqlite3.IntegrityError):
        insert_job(conn, extra_env_json=json.dumps([]))
    insert_job(conn, extra_env_json=json.dumps({"A": "1"}))
    with pytest.raises(sqlite3.IntegrityError):
        insert_job(conn, harness_options_json=json.dumps([]))
    with pytest.raises(sqlite3.IntegrityError):
        insert_job(conn, result_json=json.dumps([]))
    with pytest.raises(sqlite3.IntegrityError):
        insert_job(conn, approved_destination_ids_json=json.dumps({"a": 1}))


def test_drain_summary_json_must_be_object(conn: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        insert_drain(conn, summary_json=json.dumps([]))
    insert_drain(conn, summary_json=json.dumps({"total": 1}))


def test_attempt_json_columns_check_shape(conn: sqlite3.Connection) -> None:
    job_id = insert_job(conn)
    with pytest.raises(sqlite3.IntegrityError):
        insert_attempt(conn, job_id, destination_ids_json=json.dumps({"a": 1}))
    insert_attempt(conn, job_id, destination_ids_json=json.dumps(["dest-1"]))
    with pytest.raises(sqlite3.IntegrityError):
        insert_attempt(conn, job_id, attempt_no=2, runner_metadata_json=json.dumps([]))
    insert_attempt(conn, job_id, attempt_no=3, runner_metadata_json=json.dumps({"k": 1}))


def test_enum_columns_reject_unknown_values(conn: sqlite3.Connection) -> None:
    job_id = insert_job(conn)
    with pytest.raises(sqlite3.IntegrityError):
        insert_job(conn, status="unknown")
    with pytest.raises(sqlite3.IntegrityError):
        insert_job(conn, data_policy="anywhere")
    with pytest.raises(sqlite3.IntegrityError):
        insert_attempt(conn, job_id, status="unknown")
    with pytest.raises(sqlite3.IntegrityError):
        insert_drain(conn, resource_status="unknown")


# ---------------------------------------------------------------------------
# Design document: self-contained, no dangling or local references
# ---------------------------------------------------------------------------

_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


def test_design_document_is_self_contained() -> None:
    assert DESIGN_DOC.is_file()
    text = DESIGN_DOC.read_text(encoding="utf-8")
    for topic in (
        "QueueStore",
        "JobRunner",
        "AgentAdapter",
        "drain_runs",
        "job_attempts",
        "local_only",
        "approved_endpoints",
        "cloud_allowed",
        "result.json",
        "Selective Retry",
        "isolated",
        "PostgreSQL",
    ):
        assert topic in text, topic
    line_count = len(text.splitlines())
    assert 350 <= line_count <= 550, line_count


def test_design_document_has_no_local_or_scratch_references() -> None:
    text = DESIGN_DOC.read_text(encoding="utf-8")
    for marker in ("/Users/", "/home/", "/private/", "/mnt/", "/tmp/", "workspace/", "logs/"):
        assert marker not in text, marker


def test_design_document_links_resolve_inside_the_repository() -> None:
    text = DESIGN_DOC.read_text(encoding="utf-8")
    targets = _LINK_RE.findall(text)
    assert targets
    for target in targets:
        assert not target.startswith(("http://", "https://")), target
        path_text = target.split("#", 1)[0]
        if not path_text:
            continue
        resolved = (DESIGN_DOC.parent / path_text).resolve()
        assert resolved.is_relative_to(REPO_ROOT.resolve()), target
        assert resolved.exists(), target
