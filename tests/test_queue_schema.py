"""Schema tests for the zero-trust job queue (Phase 0, Issue #49).

Every case uses a synthetic database; nothing here starts a provider, a
container or an evaluation.
"""

from __future__ import annotations

import json
import re
import sqlite3
import subprocess
import sys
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


def _columns(connection: sqlite3.Connection, table: str) -> set[str]:
    return {str(row[1]) for row in connection.execute(f"PRAGMA table_info({table})")}


def _tables(connection: sqlite3.Connection) -> set[str]:
    return {
        str(row[0])
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        )
    }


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
    assert set(schema.TABLE_NAMES) <= _tables(conn)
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


def test_initialize_schema_rejects_another_application_database() -> None:
    connection = sqlite3.connect(":memory:")
    connection.execute("CREATE TABLE other_app (x INTEGER)")
    connection.commit()
    with pytest.raises(schema.SchemaInitializationError, match="other application"):
        schema.initialize_schema(connection)
    connection.close()


def test_initialize_schema_rejects_an_open_transaction() -> None:
    connection = sqlite3.connect(":memory:")
    connection.execute("BEGIN IMMEDIATE")
    try:
        with pytest.raises(schema.SchemaInitializationError, match="transaction"):
            schema.initialize_schema(connection)
    finally:
        connection.rollback()
        connection.close()


def test_initialize_schema_rolls_back_a_failed_creation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection = sqlite3.connect(":memory:")
    original = schema.ddl_statements()
    monkeypatch.setattr(schema, "ddl_statements", lambda: (original[0], "CREATE TABLE broken ("))
    try:
        with pytest.raises(sqlite3.OperationalError):
            schema.initialize_schema(connection)
        assert _tables(connection) == set()
    finally:
        connection.close()


def test_initialize_schema_rolls_back_on_autocommit_connection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = tmp_path / "autocommit-fail.db"
    connection = sqlite3.connect(database, autocommit=True)
    original = schema.ddl_statements()
    monkeypatch.setattr(schema, "ddl_statements", lambda: (original[0], "CREATE TABLE broken ("))
    try:
        with pytest.raises(sqlite3.OperationalError):
            schema.initialize_schema(connection)
        assert _tables(connection) == set()
        assert connection.in_transaction is False
    finally:
        connection.close()


def test_initialize_schema_rejects_a_missing_version_row(conn: sqlite3.Connection) -> None:
    conn.execute("DELETE FROM schema_meta")
    conn.commit()
    with pytest.raises(schema.SchemaInitializationError, match="schema_version"):
        schema.initialize_schema(conn)


def test_initialize_schema_rejects_unknown_version(tmp_path: Path) -> None:
    connection = sqlite3.connect(tmp_path / "queue.db")
    schema.initialize_schema(connection)
    connection.execute("UPDATE schema_meta SET value = '99' WHERE key = 'schema_version'")
    connection.commit()
    with pytest.raises(schema.SchemaInitializationError, match="schema_version"):
        schema.initialize_schema(connection)
    connection.close()


def test_concurrent_initialization_from_two_processes(tmp_path: Path) -> None:
    database = tmp_path / "queue.db"
    code = (
        "import sqlite3, sys\n"
        "from commandinfer.jobqueue import schema\n"
        "connection = sqlite3.connect(sys.argv[1])\n"
        "schema.initialize_schema(connection)\n"
        "connection.close()\n"
    )
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", code, str(database)],
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(2)
    ]
    results = [process.communicate() for process in processes]
    assert [process.returncode for process in processes] == [0, 0], [
        result[1] for result in results
    ]
    connection = sqlite3.connect(database)
    try:
        assert _tables(connection) == set(schema.TABLE_NAMES)
        version = connection.execute(
            "SELECT value FROM schema_meta WHERE key = 'schema_version'"
        ).fetchone()
        assert version == (str(schema.SCHEMA_VERSION),)
    finally:
        connection.close()


# ---------------------------------------------------------------------------
# Added columns and defaults
# ---------------------------------------------------------------------------


def test_initialize_schema_with_autocommit_connection(tmp_path: Path) -> None:
    database = tmp_path / "autocommit.db"
    connection = sqlite3.connect(database, autocommit=True)
    try:
        applied = schema.initialize_schema(connection)
        assert applied["journal_mode"] == "wal"
        assert _tables(connection) == set(schema.TABLE_NAMES)
        assert connection.in_transaction is False
    finally:
        connection.close()


def test_refused_foreign_database_keeps_journal_mode_and_content(tmp_path: Path) -> None:
    database = tmp_path / "foreign.db"
    connection = sqlite3.connect(database)
    connection.execute("CREATE TABLE other_app (x INTEGER)")
    connection.execute("INSERT INTO other_app VALUES (7)")
    connection.commit()
    before_mode = connection.execute("PRAGMA journal_mode").fetchone()[0]
    before_bytes = database.read_bytes()
    try:
        with pytest.raises(schema.SchemaInitializationError, match="other application"):
            schema.initialize_schema(connection)
        assert before_mode == "delete"
        assert connection.execute("PRAGMA journal_mode").fetchone()[0] == before_mode
        assert connection.execute("SELECT x FROM other_app").fetchone() == (7,)
        assert database.read_bytes() == before_bytes
    finally:
        connection.close()


def test_wrong_version_database_keeps_journal_mode(tmp_path: Path) -> None:
    database = tmp_path / "old.db"
    connection = sqlite3.connect(database)
    for statement in schema.ddl_statements():
        connection.execute(statement)
    connection.execute("INSERT INTO schema_meta (key, value) VALUES ('schema_version', '99')")
    connection.commit()
    before_mode = connection.execute("PRAGMA journal_mode").fetchone()[0]
    before_bytes = database.read_bytes()
    try:
        with pytest.raises(schema.SchemaInitializationError, match="schema_version"):
            schema.initialize_schema(connection)
        assert before_mode == "delete"
        assert connection.execute("PRAGMA journal_mode").fetchone()[0] == before_mode
        assert database.read_bytes() == before_bytes
    finally:
        connection.close()


def test_added_columns_exist(conn: sqlite3.Connection) -> None:
    assert {"result_path", "patch_path"} <= _columns(conn, "jobs")
    assert {
        "idle_timeout_seconds",
        "max_consecutive_errors",
        "fixed_cost_usd",
    } <= _columns(conn, "drain_runs")
    assert {
        "result_path",
        "patch_path",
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
    } <= _columns(conn, "job_attempts")


def test_usage_and_audit_counters_are_non_negative_integers(conn: sqlite3.Connection) -> None:
    job_id = insert_job(conn)
    for column in (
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
    ):
        with pytest.raises(sqlite3.IntegrityError):
            insert_attempt(conn, job_id, **{column: -1})
        with pytest.raises(sqlite3.IntegrityError):
            insert_attempt(conn, job_id, **{column: "many"})
    insert_attempt(
        conn,
        job_id,
        prompt_tokens=1,
        completion_tokens=2,
        bytes_in=3,
        bytes_out=4,
    )


def test_jobs_default_max_attempts_is_two(conn: sqlite3.Connection) -> None:
    conn.execute(
        "INSERT INTO jobs (status, target_mode, repo_path, prompt, agent_harness, "
        "created_at, updated_at) VALUES ('queued', 'repo', '/repo', 'p', 'h', 'a', 'b')"
    )
    assert conn.execute("SELECT max_attempts FROM jobs").fetchone() == (2,)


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
            verify_cmd="\t\n ",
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


def test_terminated_requires_confirmation_in_both_directions(
    conn: sqlite3.Connection,
) -> None:
    # One violation only: the resource is retained and owned, but not confirmed.
    with pytest.raises(sqlite3.IntegrityError):
        insert_drain(
            conn,
            status="completed",
            resource_status="terminated",
            ownership_ref="owner-1",
            finished_at="t",
        )
    # One violation only: a confirmation on a resource that is not terminated.
    with pytest.raises(sqlite3.IntegrityError):
        insert_drain(
            conn,
            status="running",
            resource_status="active",
            ownership_ref="owner-1",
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


def test_parent_rows_cannot_be_deleted(conn: sqlite3.Connection) -> None:
    drain_id = insert_drain(conn)
    job_id = insert_job(conn, status="running", current_drain_id=drain_id)
    insert_attempt(conn, job_id)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("DELETE FROM drain_runs WHERE id = ?", (drain_id,))
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
    conn.execute("DELETE FROM job_attempts WHERE job_id = ?", (job_id,))
    conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
    conn.execute("DELETE FROM drain_runs WHERE id = ?", (drain_id,))


def test_drain_referenced_only_by_an_attempt_cannot_be_deleted(
    conn: sqlite3.Connection,
) -> None:
    drain_id = insert_drain(conn)
    job_id = insert_job(conn)
    insert_attempt(conn, job_id, drain_id=drain_id)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("DELETE FROM drain_runs WHERE id = ?", (drain_id,))


def test_verify_columns_are_consistent(conn: sqlite3.Connection) -> None:
    job_id = insert_job(conn)
    with pytest.raises(sqlite3.IntegrityError):
        insert_attempt(conn, job_id, attempt_no=1, verify_executed=1, verify_passed=1)
    with pytest.raises(sqlite3.IntegrityError):
        insert_attempt(conn, job_id, attempt_no=2, verify_executed=1, verify_exit_code=0)
    with pytest.raises(sqlite3.IntegrityError):
        insert_attempt(conn, job_id, attempt_no=3, verify_executed=0, verify_passed=1)
    with pytest.raises(sqlite3.IntegrityError):
        insert_attempt(conn, job_id, attempt_no=4, verify_executed=0, verify_exit_code=5)
    with pytest.raises(sqlite3.IntegrityError):
        insert_attempt(
            conn,
            job_id,
            attempt_no=5,
            verify_executed=1,
            verify_passed=1,
            verify_exit_code=1,
            status="succeeded",
            finished_at="t",
        )
    insert_attempt(
        conn,
        job_id,
        attempt_no=6,
        verify_executed=1,
        verify_passed=1,
        verify_exit_code=0,
        status="succeeded",
        finished_at="t",
    )
    insert_attempt(conn, job_id, attempt_no=7, verify_executed=0)


def test_retry_reason_and_stop_class_are_constrained(conn: sqlite3.Connection) -> None:
    job_id = insert_job(conn)
    with pytest.raises(sqlite3.IntegrityError):
        insert_attempt(conn, job_id, retry_reason="bogus")
    with pytest.raises(sqlite3.IntegrityError):
        insert_attempt(conn, job_id, stop_class="bogus")
    insert_attempt(conn, job_id, retry_reason="empty_patch", stop_class="budget")


# ---------------------------------------------------------------------------
# NULL, empty strings, numeric typing and JSON shapes
# ---------------------------------------------------------------------------


def test_required_strings_reject_null_and_blank(conn: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        insert_job(conn, prompt="   ")
    with pytest.raises(sqlite3.IntegrityError):
        insert_job(conn, prompt="\t\n ")
    with pytest.raises(sqlite3.IntegrityError):
        insert_job(conn, repo_path="")
    with pytest.raises(sqlite3.IntegrityError):
        insert_job(conn, repo_path="\t")
    with pytest.raises(sqlite3.IntegrityError):
        insert_job(conn, created_at="")
    with pytest.raises(sqlite3.IntegrityError):
        insert_job(conn, agent_harness=None)
    insert_job(conn, base_ref=None, verify_cmd=None)


def test_schema_meta_key_rejects_null_and_blank(conn: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO schema_meta (key, value) VALUES (NULL, 'x')")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO schema_meta (key, value) VALUES (?, 'x')", (" \t\n",))


def test_numeric_columns_reject_text(conn: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        insert_job(conn, priority="high")
    with pytest.raises(sqlite3.IntegrityError):
        insert_job(conn, attempt_count="many")
    with pytest.raises(sqlite3.IntegrityError):
        insert_drain(conn, hourly_rate_usd="cheap")
    with pytest.raises(sqlite3.IntegrityError):
        insert_drain(conn, idle_timeout_seconds="soon")
    job_id = insert_job(conn)
    with pytest.raises(sqlite3.IntegrityError):
        insert_attempt(conn, job_id, allowed_requests="many")
    insert_drain(conn, hourly_rate_usd=1)
    insert_drain(conn, fixed_cost_usd=0.5)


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


def test_design_document_marks_unimplemented_chapters_planned() -> None:
    lines = DESIGN_DOC.read_text(encoding="utf-8").splitlines()
    for prefix in ("## 4.", "## 5.", "## 8.", "## 10.", "## 11.", "## 12."):
        heading = next(line for line in lines if line.startswith(prefix))
        assert "(Planned)" in heading, heading


def test_design_document_decision_table_is_in_code_order() -> None:
    text = DESIGN_DOC.read_text(encoding="utf-8")
    markers = [
        "| Independent Verify could not start |",
        "| Independent Verify executed and failed |",
        "| Verify passed, empty patch, `allow_empty_patch = 1`",
        "| Verify passed, empty patch, otherwise |",
        "| Verify passed, `inference_requests = 0` |",
        "| Verify passed, agent exit 0, non-empty patch",
        "| Empty patch, extraction ok",
    ]
    positions = [text.index(marker) for marker in markers]
    assert positions == sorted(positions)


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
