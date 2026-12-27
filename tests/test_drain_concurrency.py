"""Parallel ``queue drain`` tests (Issue #104).

Threads meet at barriers and events; every timeout here only bounds a failure.
"""

from __future__ import annotations

import json
import os
import signal
import sqlite3
import subprocess
import sys
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from commandinfer import vllm_proxy
from commandinfer.cli import build_exec_env
from commandinfer.config import load_model_config
from commandinfer.contracts.agent_result import (
    RESULT_SCHEMA_VERSION,
    AgentReport,
    MeasuredOutcome,
    build_result,
)
from commandinfer.jobqueue import drain as drain_module
from commandinfer.jobqueue.cli import cmd_queue
from commandinfer.jobqueue.drain import (
    DrainExecutionError,
    DrainOutcome,
    effective_concurrency,
    proxy_pids_limit_for,
    run_drain,
)
from commandinfer.jobqueue.lock import QueuePaths, resolve_queue_paths
from commandinfer.jobqueue.store import SqliteQueueStore, utc_now
from commandinfer.runners.base import AttemptOutcome, AttemptRequest
from commandinfer.runners.docker_base import AttemptInterruptedError, DockerAttemptExecutor
from commandinfer.runners.local_repo import JOB_OVERRIDABLE_ENV_NAMES
from test_docker_runner import PASS_PROBE, read_state
from test_drain import (
    DEST_URL,
    FailingRunner,
    RecordingDrainSession,
    RecordingProvider,
    configure_recording_session,
    init_repo,
    install_fake_docker,
    write_destinations,
)

GUARD = 30.0


def success(request: AttemptRequest) -> AttemptOutcome:
    measured = MeasuredOutcome(
        exit_code=0,
        patch_extracted=True,
        patch_bytes=1,
        patch_sha256="0" * 64,
        verify_executed=False,
        security_passed=True,
        security_violations=(),
    )
    report = AgentReport(schema_version=RESULT_SCHEMA_VERSION, stop_reason="completed")
    return AttemptOutcome(
        result=build_result(report, measured),
        result_path=f"jobs/{request.job.id}/attempt-{request.attempt.attempt_no}/result.json",
    )


class CallbackRunner(FailingRunner):
    """Runs ``body`` for each attempt and records what ran at the same time."""

    def __init__(self, body: Callable[[AttemptRequest], AttemptOutcome]) -> None:
        self.body = body
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0
        self.keys: list[tuple[int, int]] = []
        self.cleaned: list[int] = []
        self.stop_requested = threading.Event()

    def request_stop(self) -> None:
        self.stop_requested.set()

    def run_attempt(self, request: AttemptRequest) -> AttemptOutcome:
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.keys.append((request.job.id, request.attempt.attempt_no))
        try:
            return self.body(request)
        finally:
            with self.lock:
                self.active -= 1
                self.cleaned.append(request.job.id)


@pytest.fixture
def queue(tmp_path: Path, isolate_commandinfer_config_dir: Path) -> Any:
    write_destinations(isolate_commandinfer_config_dir)
    paths = resolve_queue_paths(tmp_path / "queue.db")
    with SqliteQueueStore(paths.db_path) as store:
        yield paths, store


class ServedModelProvider(RecordingProvider):
    def provision(self, *args: Any, **kwargs: Any) -> Any:
        return SimpleNamespace(
            instance_id="endpoint", metadata={"served_model_name": "served-model"}
        )


def add_jobs(store: SqliteQueueStore, count: int, **fields: Any) -> list[int]:
    defaults: dict[str, Any] = {
        "target_mode": "repo",
        "repo_path": "/nonexistent",
        "base_ref": "HEAD",
        "base_sha": "a" * 40,
        "data_policy": "local_only",
        "prompt": "fix the bug",
        "agent_harness": "commandagent",
    }
    return [
        store.create_job(**(defaults | fields), created_at=utc_now(), updated_at=utc_now())
        for _ in range(count)
    ]


def drain(queue: Any, runner: Any, **kwargs: Any) -> DrainOutcome:
    paths, store = queue
    provider = kwargs.pop("provider", None) or RecordingProvider()
    return run_drain(
        paths=paths,
        store=store,
        provider_key="endpoint",
        provider_name="endpoint",
        build_provider=lambda: provider,
        runner_factory=lambda mode: runner,
        endpoint_url=DEST_URL,
        **kwargs,
    )


def read_summary(paths: QueuePaths, drain_id: int) -> dict[str, Any]:
    path = paths.drains_dir / str(drain_id) / "summary.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def _sigint_raises() -> Any:
    """A shell's background job starts with SIGINT ignored; these tests need it."""
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, previous)


def press_ctrl_c() -> None:
    signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({"concurrency": 3}, 3),
        ({"concurrency": 6, "docker_concurrency": 2}, 2),
        ({"concurrency": 2, "docker_concurrency": 6}, 2),
    ],
)
def test_exactly_the_effective_number_of_attempts_run_at_once(
    queue: Any, options: dict[str, int], expected: int
) -> None:
    paths, store = queue
    job_ids = add_jobs(store, 6)
    running: list[int] = []
    # Passes only if `expected` attempts are inside the runner together.
    barrier = threading.Barrier(
        expected, action=lambda: running.append(len(store.list_jobs(status="running")))
    )

    def body(request: AttemptRequest) -> AttemptOutcome:
        barrier.wait(GUARD)
        store.get_job(request.job.id)  # gives this worker its own connection
        return success(request)

    runner = CallbackRunner(body)
    outcome = drain(queue, runner, **options)
    assert len(store._connections) == 1  # the workers closed theirs
    assert (outcome.exit_code, outcome.claimed, outcome.processed) == (0, 6, 6)
    assert outcome.concurrency == expected
    assert runner.max_active == expected
    assert max(running) == expected
    assert sorted(runner.keys) == [(job_id, 1) for job_id in job_ids]
    record = store.get_drain_run(outcome.drain_id)
    assert json.loads(record.summary_json)["concurrency"] == expected
    assert read_summary(paths, outcome.drain_id)["concurrency"] == expected


def test_default_is_sequential_and_keeps_the_stored_summary_shape(queue: Any) -> None:
    paths, store = queue
    job_ids = add_jobs(store, 3)
    runner = CallbackRunner(success)
    outcome = drain(queue, runner)
    assert runner.max_active == 1
    assert runner.keys == [(job_id, 1) for job_id in job_ids]
    assert json.loads(store.get_drain_run(outcome.drain_id).summary_json) == {
        "processed": 3,
        "failed": 0,
        "claimed": 3,
    }
    summary = read_summary(paths, outcome.drain_id)
    assert (summary["concurrency"], summary["status"]) == (1, "completed")
    assert (paths.drains_dir / str(outcome.drain_id) / "summary.json").stat().st_mode & 0o077 == 0


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ([], None),
        (["--context-length", "8192"], 4096),
        (["--context-length", "4097"], 1),
        (["--context-length", "4096"], None),
        (["--config", "qwen3.8-27b"], "config"),
        (["--config", "no-context"], None),
    ],
)
def test_only_a_known_context_length_is_passed_on(
    queue: Any, tmp_path: Path, options: list[str], expected: Any
) -> None:
    paths, store = queue
    if "no-context" in options:
        path = tmp_path / "no-context.yaml"
        path.write_text("model:\n  id: some-model\n", encoding="utf-8")
        options = ["--config", str(path)]
    if expected == "config":
        expected = load_model_config("qwen3.8-27b")["vllm"]["max_model_len"] - 4096
    add_jobs(store, 1)
    rc = cmd_queue(
        ["drain", "--db", str(paths.db_path), "--provider", "endpoint"]
        + ["--endpoint-url", DEST_URL, "--served-model-name", "m", *options],
        runner_factory=lambda mode: CallbackRunner(success),
        provider_factory=RecordingProvider,
    )
    assert rc == 0
    (record,) = store.list_drain_runs()
    assert read_summary(paths, record.id)["context_budget"] == expected


def test_limits() -> None:
    assert effective_concurrency(None, None) == 1
    assert effective_concurrency(None, 8) == 1
    assert effective_concurrency(8, 3) == 3
    assert proxy_pids_limit_for(1) == vllm_proxy.DEFAULT_PIDS_LIMIT
    assert proxy_pids_limit_for(16) > proxy_pids_limit_for(8) > vllm_proxy.DEFAULT_PIDS_LIMIT


def test_a_failed_attempt_does_not_stop_the_others(queue: Any) -> None:
    _, store = queue
    job_ids = add_jobs(store, 4)
    barrier = threading.Barrier(2)

    def body(request: AttemptRequest) -> AttemptOutcome:
        barrier.wait(GUARD)
        if request.job.id == job_ids[0]:
            raise RuntimeError("one attempt failed")
        return success(request)

    outcome = drain(queue, CallbackRunner(body), concurrency=2)
    assert (outcome.exit_code, outcome.processed, outcome.failed) == (1, 4, 1)
    assert store.get_job(job_ids[0]).last_error == "one attempt failed"


def test_interrupt_stops_claims_and_records_every_attempt_once(queue: Any) -> None:
    paths, store = queue
    first, late, cut_a, cut_b, never = add_jobs(store, 5)
    # `first` is recorded before the others meet, because `cut_b` is claimed after it.
    meeting = threading.Barrier(3, action=press_ctrl_c)

    def body(request: AttemptRequest) -> AttemptOutcome:
        if request.job.id == first:
            return success(request)
        meeting.wait(GUARD)
        assert runner.stop_requested.wait(GUARD)
        if request.job.id == late:
            return success(request)
        raise AttemptInterruptedError("cut")

    runner = CallbackRunner(body)
    rc = cmd_queue(
        ["drain", "--db", str(paths.db_path), "--provider", "endpoint"]
        + ["--endpoint-url", DEST_URL, "--served-model-name", "m", "--concurrency", "3"],
        runner_factory=lambda mode: runner,
        provider_factory=RecordingProvider,
    )
    assert rc == 130
    assert sorted(runner.cleaned) == [first, late, cut_a, cut_b]
    assert store.get_job(never).status == "queued"
    for job_id in (first, late):
        assert store.get_attempt(job_id, 1).status == "succeeded"
    for job_id in (cut_a, cut_b):
        assert store.get_attempt(job_id, 1).status == "interrupted"
        assert store.get_job(job_id).last_error == "interrupted"
    (record,) = store.list_drain_runs()
    assert record.status == "interrupted"
    assert json.loads(record.summary_json) == {
        "processed": 2,
        "failed": 0,
        "claimed": 4,
        "concurrency": 3,
    }


def test_provider_is_released_before_stuck_workers_are_waited_for(queue: Any) -> None:
    _, store = queue
    job_ids = add_jobs(store, 2)
    meeting = threading.Barrier(2, action=press_ctrl_c)
    provider = RecordingProvider()
    released = threading.Event()
    seen: list[tuple[Any, bool, int, set[str]]] = []

    def body(request: AttemptRequest) -> AttemptOutcome:
        meeting.wait(GUARD)
        # The cleanup hangs until the provider is gone: waiting first would deadlock.
        assert released.wait(GUARD)
        raise AttemptInterruptedError("cut")

    runner = CallbackRunner(body)

    def on_provider_stop(stopped: Any) -> None:
        recorded = {store.get_attempt(job_id, 1).status for job_id in job_ids}
        seen.append((stopped, runner.stop_requested.is_set(), runner.active, recorded))
        released.set()

    with pytest.raises(KeyboardInterrupt):
        drain(queue, runner, provider=provider, concurrency=2, on_provider_stop=on_provider_stop)
    assert seen == [(provider, True, 2, {"running"})]
    assert sorted(runner.cleaned) == job_ids
    assert {store.get_attempt(job_id, 1).status for job_id in job_ids} == {"interrupted"}


@pytest.mark.parametrize("reclaimed", [True, False])
def test_a_worker_past_the_deadline_is_reclaimed_and_recorded(
    queue: Any, monkeypatch: pytest.MonkeyPatch, reclaimed: bool
) -> None:
    _, store = queue
    (job_id,) = add_jobs(store, 1)
    monkeypatch.setattr(drain_module, "WORKER_STOP_TIMEOUT_SECONDS", 0.0)
    calls: list[Any] = []

    def reclaim(metadata: Any, **kwargs: Any) -> bool:
        calls.append(metadata["ownership"])
        return reclaimed

    monkeypatch.setattr(drain_module, "reclaim_owned_docker_resources", reclaim)
    let_go = threading.Event()

    def body(request: AttemptRequest) -> AttemptOutcome:
        store.update_attempt_runtime(
            job_id,
            1,
            runner_metadata_json={"ownership": "own-1", "edit_container": "ci-edit-1"},
        )
        press_ctrl_c()
        let_go.wait(GUARD)
        return success(request)

    try:
        with pytest.raises(KeyboardInterrupt):
            drain(queue, CallbackRunner(body), concurrency=1)
        assert calls == ["own-1"]
        assert store.get_attempt(job_id, 1).status == "interrupted"
        last_error = store.get_job(job_id).last_error
        assert ("not confirmed" in last_error) is not reclaimed
        assert ("ci-edit-1" in last_error) is not reclaimed
    finally:
        let_go.set()


def test_provider_hook_runs_once_on_success_and_on_failed_preparation(queue: Any) -> None:
    _, store = queue
    calls: list[Any] = []
    add_jobs(store, 1)
    with pytest.raises(DrainExecutionError, match="provision refused"):
        drain(
            queue,
            CallbackRunner(success),
            provider=RecordingProvider(fail_in_provision=True),
            on_provider_stop=calls.append,
        )
    assert len(calls) == 1
    assert drain(queue, CallbackRunner(success), on_provider_stop=calls.append).exit_code == 0
    assert len(calls) == 2


@pytest.mark.parametrize("fallback_preflight", [False, True])
def test_proxy_starts_after_the_provider_with_a_pids_limit_for_the_concurrency(
    queue: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fallback_preflight: bool,
) -> None:
    _, store = queue
    docker_bin, _, _ = install_fake_docker(
        tmp_path,
        gateway_supported=not fallback_preflight,
        probe={"rc": 0, "stdout": json.dumps(PASS_PROBE) + "\n", "stderr": ""},
    )
    monkeypatch.setenv("PATH", f"{Path(docker_bin).parent}:{os.environ.get('PATH', '')}")
    configure_recording_session(monkeypatch, tmp_path)
    events: list[Any] = []

    def start(session: Any) -> Any:
        events.append(getattr(session, "proxy_pids_limit", vllm_proxy.DEFAULT_PIDS_LIMIT))
        return SimpleNamespace(container_name=session.proxy_container_name)

    monkeypatch.setattr(RecordingDrainSession, "start", start)

    class Provider(RecordingProvider):
        def wait_until_ready(self, instance_id: str, timeout: int = 180) -> str:
            events.append("ready")
            return super().wait_until_ready(instance_id, timeout)

    add_jobs(store, 1, docker_image="test-image:tag")
    run_drain(
        paths=queue[0],
        store=store,
        provider_key="endpoint",
        provider_name="endpoint",
        build_provider=Provider,
        endpoint_url=DEST_URL,
        proxy_image="test-image:tag",
        concurrency=16,
    )
    # A host without isolated gateways needs a proxy for its preflight only.
    preflight = [vllm_proxy.DEFAULT_PIDS_LIMIT] if fallback_preflight else []
    assert events == [*preflight, "ready", proxy_pids_limit_for(16)]


def test_sixteen_threads_write_without_sqlite_errors(tmp_path: Path) -> None:
    paths = resolve_queue_paths(tmp_path / "queue.db")
    errors: list[BaseException] = []
    barrier = threading.Barrier(16)
    # Two stores on one file: the write lock belongs to the file, not to the store.
    with SqliteQueueStore(paths.db_path) as one, SqliteQueueStore(paths.db_path) as two:

        def write(index: int) -> None:
            store = (one, two)[index % 2]
            try:
                barrier.wait(GUARD)
                (job_id,) = add_jobs(store, 1)
                for priority in range(10):
                    store.update_job(job_id, priority=priority)
                store.close_thread_connection()
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=write, args=(index,)) for index in range(16)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(GUARD)
        assert errors == []
        assert one._connections == [] and two._connections == []
        assert [job.priority for job in one.list_jobs()] == [9] * 16


def test_a_wal_database_is_not_switched_to_wal_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    statements: list[str] = []
    real_connect = sqlite3.connect

    def connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        conn = real_connect(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(sqlite3, "connect", connect)
    path = tmp_path / "queue.db"
    with SqliteQueueStore(path) as store:
        store.list_jobs()
        assert "PRAGMA journal_mode=WAL" in statements
        statements.clear()
        store.close_thread_connection()
        store.list_jobs()
        assert statements and "PRAGMA journal_mode=WAL" not in statements


ATTEMPTS = 4
AGENT_SCRIPT = r"""
import json, os, urllib.error, urllib.request
number = int(os.environ["JOB_NUMBER"])
state = json.load(open(os.environ["FAKE_STATE"]))
edits = {c["ip"]: c for c in state["containers"].values() if c["role"] == "edit"}
own = next(ip for ip, c in edits.items() if any(m["host"] == "/workspace" for m in c["mounts"]))

def send(ip, sync=None):
    request = urllib.request.Request(
        os.environ["OPENAI_BASE_URL"] + "/chat/completions",
        data=json.dumps({"model": "m", "messages": [], "sync": sync}).encode(),
        headers={
            "Content-Type": "application/json",
            "X-Test-Ip": ip,
            "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
        },
    )
    try:
        return urllib.request.urlopen(request, timeout=30).status
    except urllib.error.HTTPError as exc:
        return exc.code

assert send(own, "all-running") == 200
state = json.load(open(os.environ["FAKE_STATE"]))
ips = sorted(c["ip"] for c in state["containers"].values() if c["role"] == "edit")
assert send(ips[(ips.index(own) + 1) % len(ips)]) == 403
assert send(own, "all-refused") == 200
for _ in range(number):
    assert send(own) == 200
with open("/workspace/README.md", "a") as handle:
    handle.write(f"job {number} {os.environ['COMMANDINFER_MODEL']}")
    handle.write(f" {os.environ['COMMANDINFER_CONTEXT_BUDGET']}\n")
"""


class _MeetingUpstream(ThreadingHTTPServer):
    """Answers a ``sync`` request only when all attempts have sent theirs."""

    daemon_threads = True

    def __init__(self) -> None:
        self.meetings = {
            name: threading.Barrier(ATTEMPTS) for name in ("all-running", "all-refused")
        }
        super().__init__(("127.0.0.1", 0), _MeetingHandler)


class _MeetingHandler(BaseHTTPRequestHandler):
    server: _MeetingUpstream

    def log_message(self, format: str, *args: Any) -> None:
        del format, args

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if body["sync"]:
            self.server.meetings[body["sync"]].wait(GUARD)
        payload = b'{"choices": []}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def test_parallel_attempts_share_nothing(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real session, executor and proxy code; only Docker and the client IPs are faked."""
    docker_bin, state_path, _ = install_fake_docker(tmp_path)
    monkeypatch.setenv("PATH", f"{Path(docker_bin).parent}:{os.environ.get('PATH', '')}")
    upstream = _MeetingUpstream()
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{upstream.server_address[1]}"
    write_destinations(isolate_commandinfer_config_dir, url=url)
    monkeypatch.setattr(
        vllm_proxy.VLLMProxyRequestHandler,
        "_client_ip",
        lambda self: self.headers.get("X-Test-Ip") or "0.0.0.0",
    )

    def start_in_process(**kwargs: Any) -> Any:
        server = vllm_proxy.create_proxy_server(
            listen_host="127.0.0.1",
            listen_port=0,
            upstream=vllm_proxy.parse_upstream_url(
                kwargs["upstream_url"], api_key="k", allow_local_http=True
            ),
            allowed_hosts=["127.0.0.1"],
            audit=vllm_proxy.ProxyAuditConfig(
                tokens_file=kwargs["ctrl_dir"] / "tokens.json",
                stats_dir=kwargs["stats_dir"],
                table_poll_seconds=0.02,
                approved_upstream_addrs=["127.0.0.1"],
            ),
        )
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return SimpleNamespace(
            proxy_url=f"http://127.0.0.1:{server.server_address[1]}/v1",
            container_name="ci-proxy-test",
            server=server,
        )

    def stop_in_process(handle: Any, **kwargs: Any) -> dict[str, Any]:
        handle.server.shutdown()
        handle.server.server_close()
        return {}

    monkeypatch.setattr(vllm_proxy, "start_isolated_proxy", start_in_process)
    monkeypatch.setattr(vllm_proxy, "teardown_isolated_proxy", stop_in_process)

    repo = tmp_path / "repo"
    base_sha = init_repo(repo)
    paths = resolve_queue_paths(tmp_path / "queue.db")
    try:
        with SqliteQueueStore(paths.db_path) as store:
            job_ids = [
                add_jobs(
                    store,
                    1,
                    repo_path=str(repo),
                    base_sha=base_sha,
                    docker_image="test-image:tag",
                    agent_harness="generic",
                    harness_options_json={"command": [sys.executable, "-c", AGENT_SCRIPT]},
                    extra_env_json={"JOB_NUMBER": str(number), "FAKE_STATE": str(state_path)},
                )[0]
                for number in range(ATTEMPTS)
            ]
            outcome = run_drain(
                paths=paths,
                store=store,
                provider_key="endpoint",
                provider_name="endpoint",
                build_provider=ServedModelProvider,
                endpoint_url=url,
                proxy_image="test-image:tag",
                concurrency=ATTEMPTS,
                context_budget=4096,
            )
            logs = {
                str(path.parent): path.read_text() for path in paths.jobs_dir.rglob("agent.log")
            }
            assert (outcome.exit_code, outcome.processed) == (0, ATTEMPTS), logs
            for number, job_id in enumerate(job_ids):
                attempt = store.get_attempt(job_id, 1)
                requests = number + 2
                assert attempt.status == "succeeded"
                assert attempt.model_name == "served-model"
                assert attempt.inference_requests == requests
                assert attempt.allowed_requests == requests
                # The neighbour's token was refused at this attempt's address.
                assert attempt.rejected_403 == 1
                patch = (paths.state_root / attempt.patch_path).read_text(encoding="utf-8")
                added = [line for line in patch.splitlines() if line.startswith("+job")]
                assert added == [f"+job {number} served-model 4096"]
    finally:
        upstream.shutdown()
        upstream.server_close()
    state = read_state(state_path)
    assert (state["containers"], state["networks"]) == ({}, {})
    assert list(paths.workspaces_dir.iterdir()) == []


@pytest.fixture
def docker_queue(
    tmp_path: Path, isolate_commandinfer_config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> Any:
    """A repository and a queue whose drain uses the fake ``docker``."""
    write_destinations(isolate_commandinfer_config_dir)
    docker_bin, state_path, _ = install_fake_docker(tmp_path)
    monkeypatch.setenv("PATH", f"{Path(docker_bin).parent}:{os.environ.get('PATH', '')}")
    repo = tmp_path / "repo"
    init_repo(repo)
    return SimpleNamespace(
        repo=repo, paths=resolve_queue_paths(tmp_path / "queue.db"), state_path=state_path
    )


def queue_add(docker_queue: Any, *options: str) -> int:
    script = 'echo "env $COMMANDINFER_MODEL $COMMANDINFER_CONTEXT_BUDGET" >> README.md'
    return cmd_queue(
        ["add", "--db", str(docker_queue.paths.db_path), "--repo", str(docker_queue.repo)]
        + ["--prompt", "p", "--image", "test-image:tag", "--harness", "generic"]
        + ["--harness-option", "command=" + json.dumps(["sh", "-c", script]), *options]
    )


def queue_drain(docker_queue: Any, *options: str) -> int:
    return cmd_queue(
        ["drain", "--db", str(docker_queue.paths.db_path), "--provider", "endpoint"]
        + ["--endpoint-url", DEST_URL, "--served-model-name", "served-model"]
        + ["--proxy-image", "test-image:tag", *options],
        provider_factory=ServedModelProvider,
    )


def agent_env_line(docker_queue: Any, job_id: int = 1) -> str:
    """The model and context budget that the agent found in its environment."""
    with SqliteQueueStore(docker_queue.paths.db_path) as store:
        attempt = store.get_attempt(job_id, 1)
        assert attempt.model_name == "served-model"  # always the model really served
        patch = (docker_queue.paths.state_root / attempt.patch_path).read_text(encoding="utf-8")
    (line,) = [line for line in patch.splitlines() if line.startswith("+env")]
    return line.removeprefix("+env").strip()


@pytest.mark.parametrize(
    ("options", "model_config"),
    [
        (["--context-length", "65536"], {"vllm": {"max_model_len": 65536}}),
        (["--config", "qwen3.8-27b"], None),
    ],
)
def test_container_gets_the_same_context_budget_as_batch(
    docker_queue: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    options: list[str],
    model_config: dict[str, Any] | None,
) -> None:
    configure_recording_session(monkeypatch, tmp_path)
    batch_env = build_exec_env(
        model_config or load_model_config("qwen3.8-27b"),
        openai_base_url=DEST_URL,
        api_key=None,
        base_env={},
    )
    assert queue_add(docker_queue) == 0
    assert queue_drain(docker_queue, *options) == 0
    budget = batch_env["COMMANDINFER_CONTEXT_BUDGET"]
    assert agent_env_line(docker_queue) == f"served-model {budget}"


@pytest.mark.parametrize("command", ["add", "import"])
def test_job_sets_model_and_context_from_queue_to_container(
    docker_queue: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    configure_recording_session(monkeypatch, tmp_path)
    env = {"COMMANDINFER_MODEL": "job-model", "COMMANDINFER_CONTEXT_BUDGET": "1234"}
    assert set(env) == JOB_OVERRIDABLE_ENV_NAMES
    if command == "add":
        assert queue_add(docker_queue, *(f"--env={key}={env[key]}" for key in env)) == 0
    else:
        script = 'echo "env $COMMANDINFER_MODEL $COMMANDINFER_CONTEXT_BUDGET" >> README.md'
        jobs = tmp_path / "jobs.jsonl"
        job = {
            "repo": str(docker_queue.repo),
            "prompt": "p",
            "image": "test-image:tag",
            "harness": "generic",
            "harness_options": {"command": ["sh", "-c", script]},
            "env": env,
        }
        jobs.write_text(json.dumps(job) + "\n", encoding="utf-8")
        assert cmd_queue(["import", "--db", str(docker_queue.paths.db_path), str(jobs)]) == 0
    assert queue_drain(docker_queue, "--context-length", "65536") == 0
    assert agent_env_line(docker_queue) == "job-model 1234"


@pytest.mark.parametrize(
    "name",
    ["COMMANDINFER_API_KEY", "COMMANDINFER_BASE_URL", "COMMANDINFER_MODEL_X"]
    + ["GIT_DIR", "KEV_ENABLED", "RUNPOD_API_KEY", "HF_TOKEN"],
)
def test_other_reserved_names_stay_refused(docker_queue: Any, name: str) -> None:
    assert queue_add(docker_queue, f"--env={name}=x") == 2


@pytest.mark.parametrize("name", sorted(JOB_OVERRIDABLE_ENV_NAMES))
def test_harness_option_env_may_not_set_the_job_names(
    docker_queue: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    assert queue_add(docker_queue, "--harness-option", "env=" + json.dumps({name: "x"})) == 2
    # A row that did not come through `queue add` is refused by the runner.
    configure_recording_session(monkeypatch, tmp_path)
    assert queue_add(docker_queue) == 0
    with SqliteQueueStore(docker_queue.paths.db_path) as store:
        options = json.loads(store.get_job(1).harness_options_json)
        store.update_job(1, harness_options_json=options | {"env": {name: "x"}})
        assert queue_drain(docker_queue) == 1
        assert name in store.get_job(1).last_error


def cut_once(
    monkeypatch: pytest.MonkeyPatch, owner: Any, name: str, *, after: bool, times: int = 1
) -> list[int]:
    """Make ``owner.name`` raise KeyboardInterrupt ``times`` times, before or after its work."""
    real = getattr(owner, name)
    cuts: list[int] = []

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if len(cuts) >= times:
            return real(*args, **kwargs)
        cuts.append(1)
        if after:
            real(*args, **kwargs)
        raise KeyboardInterrupt

    monkeypatch.setattr(owner, name, wrapper)
    return cuts


@pytest.mark.parametrize("after", [False, True])
@pytest.mark.parametrize("first_ctrl_c", [False, True])
def test_second_ctrl_c_does_not_leave_the_drain_running(
    queue: Any, monkeypatch: pytest.MonkeyPatch, first_ctrl_c: bool, after: bool
) -> None:
    paths, store = queue
    (job_id,) = add_jobs(store, 1)
    # More often than anybody presses by accident.
    cuts = cut_once(
        monkeypatch, SqliteQueueStore, "finish_drain_run", after=after, times=1 if after else 5
    )

    def body(request: AttemptRequest) -> AttemptOutcome:
        if first_ctrl_c:
            press_ctrl_c()
            assert runner.stop_requested.wait(GUARD)
            raise AttemptInterruptedError("cut")
        return success(request)

    runner = CallbackRunner(body)
    rc = cmd_queue(
        ["drain", "--db", str(paths.db_path), "--provider", "endpoint"]
        + ["--endpoint-url", DEST_URL, "--served-model-name", "m"],
        runner_factory=lambda mode: runner,
        provider_factory=RecordingProvider,
    )
    assert rc == 130
    assert cuts
    (record,) = store.list_drain_runs()
    status = "interrupted" if first_ctrl_c else "completed"
    assert record.status == status
    assert read_summary(paths, record.id)["status"] == status
    assert store.get_attempt(job_id, 1).status == ("interrupted" if first_ctrl_c else "succeeded")


@pytest.mark.parametrize("after", [False, True])
def test_second_ctrl_c_while_recording_an_attempt_counts_it_right(
    queue: Any, monkeypatch: pytest.MonkeyPatch, after: bool
) -> None:
    _, store = queue
    job_ids = add_jobs(store, 2)
    meeting = threading.Barrier(2, action=press_ctrl_c)
    cut_once(monkeypatch, SqliteQueueStore, "complete_attempt", after=after)

    def body(request: AttemptRequest) -> AttemptOutcome:
        meeting.wait(GUARD)
        assert runner.stop_requested.wait(GUARD)
        raise AttemptInterruptedError("cut")

    runner = CallbackRunner(body)
    with pytest.raises(KeyboardInterrupt):
        drain(queue, runner, concurrency=2)
    assert {store.get_attempt(job_id, 1).status for job_id in job_ids} == {"interrupted"}
    (record,) = store.list_drain_runs()
    assert json.loads(record.summary_json) == {
        "processed": 0,
        "failed": 0,
        "claimed": 2,
        "concurrency": 2,
    }


@pytest.mark.parametrize("statement", ["BEGIN IMMEDIATE", "COMMIT"])
@pytest.mark.parametrize("after", [False, True])
def test_ctrl_c_next_to_begin_or_commit_leaves_no_open_transaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, statement: str, after: bool
) -> None:
    armed: list[str] = []

    class Connection(sqlite3.Connection):
        def execute(self, sql: str, *args: Any) -> sqlite3.Cursor:
            cut = sql in armed
            if cut:
                armed.clear()
                if not after:
                    raise KeyboardInterrupt
            cursor = super().execute(sql, *args)
            if cut:
                raise KeyboardInterrupt
            return cursor

    real_connect = sqlite3.connect
    monkeypatch.setattr(
        sqlite3, "connect", lambda *a, **kw: real_connect(*a, **(kw | {"factory": Connection}))
    )
    with SqliteQueueStore(tmp_path / "queue.db") as store:
        (job_id,) = add_jobs(store, 1)
        armed.append(statement)
        with pytest.raises(KeyboardInterrupt):
            store.update_job(job_id, priority=7)
        assert armed == []
        assert not store._connection().in_transaction
        committed = statement == "COMMIT" and after
        assert store.get_job(job_id).priority == (7 if committed else 0)


@pytest.mark.parametrize("step", ["stop", "rm", "network rm"])
@pytest.mark.parametrize("first_ctrl_c", [False, True])
def test_second_ctrl_c_does_not_leave_the_proxy(
    docker_queue: Any, monkeypatch: pytest.MonkeyPatch, step: str, first_ctrl_c: bool
) -> None:
    """The real session and teardown against the fake docker."""
    proxies: list[Any] = []
    cuts: list[list[str]] = []
    real_start, real_run = vllm_proxy.start_isolated_proxy, subprocess.run
    monkeypatch.setattr(vllm_proxy, "_wait_for_proxy_ready", lambda *args, **kwargs: None)
    state = read_state(docker_queue.state_path)
    state["networks"]["bridge"] = {"Name": "bridge"}  # the proxy's way out
    docker_queue.state_path.write_text(json.dumps(state), encoding="utf-8")

    def start(**kwargs: Any) -> Any:
        proxies.append(real_start(**kwargs))
        return proxies[-1]

    def run(cmd: Any, *args: Any, **kwargs: Any) -> Any:
        names = (proxies[-1].container_name, proxies[-1].network_name) if proxies else ()
        if names and cmd[-1] in names and " ".join(cmd[1:]).startswith(step) and len(cuts) < 3:
            cuts.append(cmd)
            raise KeyboardInterrupt
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(vllm_proxy, "start_isolated_proxy", start)
    monkeypatch.setattr(subprocess, "run", run)
    stopped = threading.Event()

    def run_agent(self: Any, request: Any) -> Any:
        if not first_ctrl_c:
            raise RuntimeError("the agent failed")
        press_ctrl_c()
        assert stopped.wait(GUARD)
        raise AttemptInterruptedError("cut")

    monkeypatch.setattr(DockerAttemptExecutor, "run_agent", run_agent)
    monkeypatch.setattr(DockerAttemptExecutor, "request_stop", lambda self: stopped.set())
    assert queue_add(docker_queue) == 0
    assert queue_drain(docker_queue) == 130
    assert len(cuts) == 3
    state = read_state(docker_queue.state_path)
    assert (state["containers"], list(state["networks"])) == ({}, ["bridge"])
    with SqliteQueueStore(docker_queue.paths.db_path) as store:
        (record,) = store.list_drain_runs()
        assert record.status == ("interrupted" if first_ctrl_c else "failed")


@pytest.mark.parametrize(
    ("concurrency", "warned", "scale"),
    [(1, False, 1), (2, True, 1), (2, False, 10**400)],
    ids=["one-at-a-time", "warned", "too-large-to-show"],
)
def test_the_memory_of_parallel_tasks_is_warned_about(
    queue: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    concurrency: int,
    warned: bool,
    scale: int,
) -> None:
    """The drain adds up the largest tasks for its concurrency (Issue #144)."""
    _, store = queue
    docker_bin, _, _ = install_fake_docker(
        tmp_path, probe={"rc": 0, "stdout": json.dumps(PASS_PROBE) + "\n", "stderr": ""}
    )
    monkeypatch.setenv("PATH", f"{Path(docker_bin).parent}:{os.environ.get('PATH', '')}")
    configure_recording_session(monkeypatch, tmp_path)
    monkeypatch.setattr(
        RecordingDrainSession,
        "start",
        lambda session: SimpleNamespace(container_name=session.proxy_container_name),
    )
    gib = 1024**3
    monkeypatch.setattr(drain_module, "_docker_total_memory", lambda config, secrets: 10 * gib)
    ids = add_jobs(store, 3, docker_image="test-image:tag")
    # A number too large to show leaves the warning out, and the drain goes on.
    sizes = dict(zip(ids, (6 * gib * scale, 5 * gib, 1 * gib), strict=True))
    monkeypatch.setattr(drain_module, "_task_memory", lambda job, default: sizes[int(job.id)])
    seen: list[str] = []
    outcome = run_drain(
        paths=queue[0],
        store=store,
        provider_key="endpoint",
        provider_name="endpoint",
        build_provider=RecordingProvider,
        endpoint_url=DEST_URL,
        proxy_image="test-image:tag",
        concurrency=concurrency,
        on_warning=seen.append,
    )
    assert outcome.processed == 3
    found = [message for message in seen if "tasks at once" in message]
    if not warned:
        assert found == []
    else:
        (message,) = found
        assert "2 tasks at once may need 11.0 GiB" in message and "Docker has 10.0 GiB" in message
