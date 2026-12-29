"""``queue drain`` with a billed provider (Issue #54). No request leaves this machine.

The clock is virtual: it moves only when a test, or a sleep of the drain, moves it. Waits in
real time only bound a failure.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import signal
import socket
import socketserver
import ssl
import subprocess
import threading
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from commandinfer import DEFAULT_USER_AGENT, vllm_proxy
from commandinfer.jobqueue import drain as drain_module
from commandinfer.jobqueue import provider_session
from commandinfer.jobqueue.cli import cmd_queue
from commandinfer.jobqueue.drain import (
    DrainConfigError,
    DrainExecutionError,
    DrainOutcome,
    run_drain,
)
from commandinfer.jobqueue.lock import resolve_queue_paths
from commandinfer.jobqueue.provider_session import (
    DrainClock,
    LaunchOptions,
    ManagedSession,
    WakeSignal,
)
from commandinfer.jobqueue.store import SqliteQueueStore, utc_now
from commandinfer.providers.base import (
    AuthenticationError,
    HealthCheckTimeoutError,
    InstanceInfo,
    InstanceStatus,
    OwnershipLookup,
    OwnershipLookupRoute,
    ProviderCapabilities,
    ProviderError,
    ProvisionError,
    ProvisionOutcomeUnknownError,
    TerminationConfirmation,
    TerminationError,
)
from commandinfer.providers.registry import register_provider, unregister_provider
from commandinfer.runners import local_repo
from commandinfer.runners.base import AttemptOutcome, AttemptRequest
from commandinfer.runners.docker_base import AttemptInterruptedError
from test_docker_runner import PASS_PROBE
from test_drain import (
    RecordingDrainSession,
    RecordingProvider,
    configure_recording_session,
    init_repo,
    install_fake_docker,
    write_destinations,
)
from test_drain_concurrency import CallbackRunner, add_jobs, read_summary, success
from test_drain_concurrency import drain as endpoint_drain
from test_runpod_recovery import (
    FakeRunPod,
    gql_list,
    make_provider,
    pod_response,
    rest_page,
)

GUARD = 30.0
REAL_REQUEST_STATUS = provider_session.request_status
GPU = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
CHEAP_GPU = "NVIDIA L40S"
ADDRESS = "104.16.1.1"
POD_KEY = "pod-inference-key"
RUNPOD_DESTINATION = {
    "runpod-cloud": {
        "provider": "runpod",
        "kind": "inference",
        "locality": "cloud",
        "owner": "admin",
        "route": "provider",
        "admin_verified_local": False,
    }
}
CONFIG = """
name: test-model
model: {id: org/test-model, served_model_name: served-test}
hardware: {recommended_gpu: "%s", fallback_gpus: ["%s"]}
runtime: {port: 8000, startup_timeout_seconds: 300}
""" % (GPU, CHEAP_GPU)


class FakeClock(DrainClock):
    """Virtual time. A waiting thread sleeps until its signal is set or time is moved."""

    def __init__(self) -> None:
        self.now = 0.0
        self.utc_offset = 0.0
        self.changed = threading.Condition()
        # One [end, signal] for each waiting thread.
        self.waiting: list[tuple[float, WakeSignal]] = []

    def monotonic(self) -> float:
        return self.now

    def utc(self) -> datetime:
        start = datetime(2027, 1, 1, tzinfo=timezone.utc)
        return start + timedelta(seconds=self.now + self.utc_offset)

    def elapsed(self) -> float:
        return self.now + self.utc_offset

    def sleep(self, seconds: float) -> None:
        with self.changed:
            self._advance(seconds)

    def _advance(self, seconds: float) -> None:
        self.now += seconds
        for entry in [item for item in self.waiting if item[0] <= self.now]:
            self.waiting.remove(entry)
            entry[1].set()

    def wait(self, wake: WakeSignal, timeout: float | None) -> bool:
        assert timeout is not None
        entry = (self.now + timeout, wake)
        try:
            with self.changed:
                self.waiting.append(entry)
                self.changed.notify_all()
            assert wake.wait(GUARD), "nothing moved the time or set the signal"
        finally:
            with self.changed:
                if entry in self.waiting:
                    self.waiting.remove(entry)
        return True

    def flag(self) -> threading.Event:
        """An event that also ends :meth:`run_until`."""
        clock = self

        class Flag(threading.Event):
            def set(self) -> None:
                super().set()
                with clock.changed:
                    clock.changed.notify_all()

        return Flag()

    def run_until(self, done: threading.Event, *, waiters: int, step: float = 1.0) -> None:
        """Move the time until ``done``, whenever ``waiters`` threads of the drain wait."""
        while True:
            with self.changed:
                assert self.changed.wait_for(
                    lambda: done.is_set() or len(self.waiting) >= waiters, GUARD
                ), "the drain did not stop"
                if done.is_set():
                    return
                self._advance(step)

    def wait_for_waiters(self, waiters: int) -> None:
        with self.changed:
            assert self.changed.wait_for(lambda: len(self.waiting) >= waiters, GUARD)


class FakePods:
    """A provider with at most one pod, which bills until ``terminate``."""

    name = "runpod"

    def __init__(self, clock: FakeClock, **options: Any) -> None:
        self.clock = clock
        self.gpu_type = GPU
        self.actual_rate: float | None = None
        self.url: str | None = None
        self.on_provision: Callable[[], None] = lambda: None
        # The HTTP status of the readiness check and of the later health checks.
        self.on_ready: Callable[[], int] = lambda: 200
        self.on_health: Callable[[], int] = lambda: 200
        self.on_terminate: Callable[[], None] = lambda: None
        self.lookups: list[Any] = []
        self.account_id: str | None = "account-1"
        # Confirmations that answer "still there" before the true answer.
        self.unconfirmed = 0
        self.__dict__.update(options)
        self.calls: list[str] = []
        self.provisions: list[dict[str, Any]] = []
        self.alive: set[str] = set()
        self.confirmed = clock.flag()
        self.confirmed_after: float | None = None
        self.common: dict[str, Any] = {}

    def build(self, **common: Any) -> FakePods:
        self.common = common
        return self

    def secret_env_names(self) -> tuple[str, ...]:
        return ("RUNPOD_API_KEY", "HF_TOKEN")

    def find_instances_by_ownership_ref(self, ref: str) -> OwnershipLookup:
        self.calls.append("lookup")
        ids: tuple[str, ...] = ()
        route = {"ok": True, "has_more": False}
        if self.provisions and self.lookups:
            answer = self.lookups.pop(0)
            if isinstance(answer, Exception):
                raise answer
            ids = answer
        return OwnershipLookup(
            ownership_ref=ref,
            supported=True,
            account_id=self.account_id,
            routes=(OwnershipLookupRoute(name="rest", instance_ids=ids, **route),),
        )

    def provision(self, **kwargs: Any) -> InstanceInfo:
        self.calls.append("provision")
        self.provisions.append(kwargs)
        self.started = self.clock.elapsed()
        self.on_provision()
        self.alive.add("pod1")
        return InstanceInfo(
            instance_id="pod1",
            endpoint_url=self.url or "https://pod1-8000.proxy.runpod.net",
            provider="runpod",
            gpu_type=self.gpu_type,
            model_config="test",
            api_key=POD_KEY,
            metadata={"port": 8000, "actual_hourly_rate_usd": self.actual_rate},
        )

    def answer(self, target: Any, path: str, headers: Any, *, timeout: float) -> int:
        """Stands in for ``request_status``."""
        assert 0 < timeout <= 10
        assert (target.host, target.port) == ("pod1-8000.proxy.runpod.net", 443)
        assert target.allowed_ips == (ADDRESS,)
        ready = threading.current_thread() is not threading.main_thread()
        self.calls.append("ready" if ready else "health")
        return self.on_ready() if ready else self.on_health()

    def terminate(self, instance_id: str) -> None:
        self.calls.append("terminate")
        self.on_terminate()
        self.alive.discard(instance_id)

    def confirm_terminated(self, instance_id: str, *, timeout: float) -> TerminationConfirmation:
        assert 0 < timeout <= 30
        self.calls.append("confirm")
        if self.unconfirmed > 0:
            self.unconfirmed -= 1
            self.clock.sleep(timeout)
            return TerminationConfirmation(supported=True, detail="still listed")
        if instance_id in self.alive:
            return TerminationConfirmation(supported=True, detail="still listed")
        self.confirmed_after = self.clock.elapsed() - self.started
        self.confirmed.set()
        return TerminationConfirmation(confirmed=True, supported=True, detail="gone")


@pytest.fixture(autouse=True)
def _signals() -> Any:
    """A shell's background job starts with SIGINT ignored; every drain must restore both."""
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    sigterm = signal.getsignal(signal.SIGTERM)
    yield
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
    assert signal.getsignal(signal.SIGTERM) is sigterm
    signal.signal(signal.SIGINT, previous)


@pytest.fixture
def env(
    tmp_path: Path, isolate_commandinfer_config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> Any:
    write_destinations(isolate_commandinfer_config_dir, extra=RUNPOD_DESTINATION)
    config = tmp_path / "test-model.yaml"
    config.write_text(CONFIG, encoding="utf-8")
    monkeypatch.setattr(drain_module, "_resolve_host_addresses", lambda host, port: (ADDRESS,))
    monkeypatch.setattr(drain_module, "WORKER_STOP_TIMEOUT_SECONDS", GUARD)
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    monkeypatch.delenv("RUNPOD_VOLUME_ID", raising=False)
    paths = resolve_queue_paths(tmp_path / "queue.db")
    clock = FakeClock()
    monkeypatch.setattr(provider_session, "DrainClock", lambda: clock)
    with SqliteQueueStore(paths.db_path) as store:
        env = SimpleNamespace(
            paths=paths,
            store=store,
            clock=clock,
            pods=FakePods(clock),
            config=str(config),
            config_dir=isolate_commandinfer_config_dir,
            warnings=[],
        )
        monkeypatch.setattr(
            provider_session, "request_status", lambda *args, **kw: env.pods.answer(*args, **kw)
        )
        yield env
        for thread in threading.enumerate():
            if thread.name.startswith("commandinfer-"):
                thread.join(GUARD)
                assert not thread.is_alive(), thread.name


def add(env: Any, count: int = 1, **fields: Any) -> list[int]:
    return add_jobs(env.store, count, **({"data_policy": "cloud_allowed"} | fields))


def drain(env: Any, runner: Any = None, *, options: Any = None, **kwargs: Any) -> DrainOutcome:
    launch = LaunchOptions(**({"model_config": env.config} | (options or {})))
    factory = (
        {}
        if runner == "docker"
        else {"runner_factory": lambda mode: runner or CallbackRunner(success)}
    )
    return run_drain(
        paths=env.paths,
        store=env.store,
        provider_key="runpod",
        provider_name="runpod",
        build_provider=env.pods.build,
        launch=launch,
        clock=env.clock,
        on_warning=env.warnings.append,
        **(factory | kwargs),
    )


def callback(env: Any, body: Callable[[AttemptRequest], AttemptOutcome]) -> CallbackRunner:
    runner = CallbackRunner(body)
    runner.stop_requested = env.clock.flag()
    return runner


def blocked(env: Any, *, before: Callable[[], None] = lambda: None) -> CallbackRunner:
    """A runner whose attempt lasts, in virtual time, until the drain tells it to stop."""

    def body(request: AttemptRequest) -> AttemptOutcome:
        before()
        env.clock.run_until(runner.stop_requested, waiters=2)
        raise AttemptInterruptedError("cut")

    runner = callback(env, body)
    return runner


def last_row(env: Any) -> Any:
    return env.store.list_drain_runs()[-1]


def assert_gone(env: Any, limit: float) -> None:
    """The pod was terminated and confirmed gone inside the limit, and it is recorded."""
    assert env.pods.alive == set()
    assert env.pods.calls.count("provision") == 1
    assert env.pods.confirmed_after is not None and env.pods.confirmed_after <= limit
    row = last_row(env)
    assert (row.resource_status, row.provider_instance_id) == ("terminated", "pod1")
    assert row.termination_confirmed_at is not None and row.cleanup_error is None
    assert row.status != "running"
    assert not env.paths.instances_path.exists()


# --- a complete run ----------------------------------------------------------------------


def test_a_drain_launches_once_and_records_everything(env: Any) -> None:
    (env.config_dir / "concurrency.yaml").write_text(
        f"version: 1\nproviders: {{runpod: {{default: 1, gpus: {{'{CHEAP_GPU}': {{default: 2}}}}}}}}\n",
        encoding="utf-8",
    )
    env.pods.gpu_type = CHEAP_GPU  # not the first choice: the limits are looked up again
    other = {"other-pod": {"instance_id": "other-pod", "provider": "runpod"}}
    env.paths.instances_path.write_text(json.dumps(other), encoding="utf-8")
    seen: list[Any] = []

    def body(request: AttemptRequest) -> AttemptOutcome:
        seen.append((last_row(env), json.loads(env.paths.instances_path.read_text())))
        env.store.close_thread_connection()
        return success(request)

    add(env, 3)
    env.pods.on_provision = lambda: seen.append(last_row(env))
    outcome = drain(env, CallbackRunner(body), options={"max_budget_usd": 100.0})
    assert (outcome.exit_code, outcome.processed, outcome.concurrency) == (0, 3, 2)
    assert env.pods.common == {"max_runtime_seconds": 3600.0}

    intent, (active, instances) = seen[0], seen[1]
    assert (intent.id, intent.resource_status) == (outcome.drain_id, "provisioning")
    assert intent.provider_instance_id is None
    assert json.loads(intent.summary_json) == {"provider": {"account_id": "account-1"}}
    started, deadline = (
        datetime.fromisoformat(value) for value in (intent.billing_start_at, intent.deadline_at)
    )
    assert (deadline - started).total_seconds() == 3600
    (request,) = env.pods.provisions
    assert request["ownership_ref"] == intent.ownership_ref
    assert (request["gpu_type"], request["fallback_gpus"]) == (GPU, [CHEAP_GPU])
    assert (active.resource_status, active.provider_instance_id) == ("active", "pod1")
    assert set(instances) == {"other-pod", "pod1"}
    assert instances["pod1"]["drain_id"] == outcome.drain_id
    assert instances["pod1"]["api_key"] is None

    row = last_row(env)
    assert (row.status, row.resource_status, row.stop_reason) == ("completed", "terminated", None)
    assert json.loads(env.paths.instances_path.read_text()) == other
    summary = read_summary(env.paths, outcome.drain_id)["provider"]
    assert summary == json.loads(row.summary_json)["provider"]
    assert (summary["account_id"], summary["gpu_type"]) == ("account-1", CHEAP_GPU)
    assert (summary["hourly_rate_usd"], summary["hourly_rate_source"]) == (1.09, "built-in")
    assert summary["termination_confirmed_at"] == row.termination_confirmed_at
    assert env.store.get_attempt(1, 1).model_name == "served-test"


def real_provider(env: Any) -> FakeRunPod:
    """Let the drain build a RunPodProvider; its API is mocked, the pod is ``podreal``."""
    pod = {"id": "podreal", "name": "n", "costPerHr": 3.5}
    api = FakeRunPod(
        rest_list=rest_page([]),
        gql_list=gql_list([]),
        create=httpx.Response(200, json={"data": {"podFindAndDeployOnDemand": pod}}),
        terminate=httpx.Response(200, json={"data": {"podTerminate": None}}),
        gql_pod=pod_response(None),
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "podreal-8000.proxy.runpod.net":
            api.calls.append("models")
            return httpx.Response(200, json={"data": []})
        return api(request)

    env.pods.build = lambda **common: make_provider(handler, **common)
    return api


def test_the_real_provider_class_works_with_the_drain(
    env: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    add(env)
    api = real_provider(env)
    asked: list[Any] = []

    def request_status(target: Any, path: str, headers: Any, *, timeout: float) -> int:
        asked.append((target.host, target.port, target.allowed_ips, path, headers["User-Agent"]))
        return 200

    monkeypatch.setattr(provider_session, "request_status", request_status)
    outcome = drain(env)
    assert (outcome.exit_code, outcome.processed) == (0, 1)
    # No "models": the provider's own client, which asks the DNS again, never sees the key.
    assert api.calls == ["rest_list", "gql_list", "create", "terminate", "gql_pod"]
    host = "podreal-8000.proxy.runpod.net"
    assert asked == [(host, 443, (ADDRESS,), "/v1/models", DEFAULT_USER_AGENT)]
    summary = read_summary(env.paths, outcome.drain_id)["provider"]
    # RunPod charges more than the built-in table says: the higher rate counts.
    assert (summary["hourly_rate_usd"], summary["hourly_rate_source"]) == (3.5, "provider")


# --- nothing is started ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"gpu_type": "Unknown GPU"}, "hourly rate"),
        ({"max_runtime_seconds": 120}, "termination grace"),
        ({"max_runtime_seconds": float("inf")}, "finite"),
        ({"max_runtime_seconds": 0}, "positive"),
        ({"max_runtime_seconds": 10**12}, "--max-runtime must be at most"),
        ({"max_runtime_seconds": 10**400}, "finite"),
        ({"idle_timeout_seconds": 10**20}, "--idle-timeout must be at most"),
        ({"max_consecutive_errors": 10**20}, "--max-consecutive-errors must be at most"),
        ({"max_budget_usd": 0.05}, "termination grace"),
        ({"max_budget_usd": 2.0, "fixed_cost_usd": 2.0}, "higher than --fixed-cost-usd"),
        ({"termination_grace_seconds": 5}, "at least"),
        ({"model_config": "no-such-config"}, "no-such-config"),
    ],
)
def test_unusable_limits_start_nothing(env: Any, options: dict[str, Any], message: str) -> None:
    add(env)
    with pytest.raises(DrainConfigError, match=message) as caught:
        drain(env, options=options)
    assert caught.value.exit_code == 2
    assert env.pods.calls == []
    assert env.store.list_drain_runs() == []


def test_the_rate_of_every_fallback_gpu_must_be_known(env: Any) -> None:
    add(env)
    config = Path(env.config)
    config.write_text(config.read_text().replace(CHEAP_GPU, "Odd GPU"), encoding="utf-8")
    with pytest.raises(DrainConfigError, match="'Odd GPU'"):
        drain(env)
    assert env.pods.calls == []


@pytest.mark.parametrize("jobs", [0, 1])
def test_without_a_job_for_the_cloud_nothing_is_started(env: Any, jobs: int) -> None:
    add(env, jobs, data_policy="local_only")
    outcome = drain(env)
    assert (outcome.exit_code, outcome.no_candidates) == (0, True)
    assert env.pods.calls == []


@pytest.mark.parametrize("status", ["provisioning", "active", "terminating", "cleanup_failed"])
def test_an_uncollected_instance_refuses_a_new_launch(env: Any, status: str) -> None:
    add(env)
    env.store.record_drain_run(
        status="running",
        resource_status=status,
        ownership_ref="old-ref",
        provider_instance_id="oldpod",
        cleanup_error="lost" if status == "cleanup_failed" else None,
    )
    with pytest.raises(DrainExecutionError) as caught:
        drain(env, options={"gpu_type": "Unknown GPU"})  # found before the options are checked
    assert all(text in str(caught.value) for text in ("oldpod", "old-ref", str(env.paths.db_path)))
    assert env.pods.calls == []


def test_an_unknown_account_starts_nothing(env: Any) -> None:
    add(env)
    env.pods.account_id = None
    with pytest.raises(DrainExecutionError, match="account"):
        drain(env)
    assert env.pods.calls == ["lookup"]
    assert env.store.list_drain_runs() == []


# --- the create request ------------------------------------------------------------------


@pytest.mark.parametrize("error", [ProvisionError("no stock"), AuthenticationError("denied")])
def test_a_proven_non_creation_is_closed_and_does_not_block(env: Any, error: Exception) -> None:
    add(env)

    def refuse() -> None:
        raise error

    env.pods.on_provision = refuse
    with pytest.raises(DrainExecutionError, match="no instance was created"):
        drain(env)
    row = last_row(env)
    assert (row.status, row.resource_status, row.total_cost_usd) == ("failed", "terminated", 0)
    assert row.provider_instance_id is None
    assert "terminate" not in env.pods.calls
    env.pods.on_provision = lambda: None
    assert drain(env).exit_code == 0


@pytest.mark.parametrize(
    "error",
    [ProvisionOutcomeUnknownError("lost"), ProviderError("odd"), KeyError("bug")],
)
def test_after_a_lost_response_one_exact_match_is_terminated(env: Any, error: Exception) -> None:
    add(env)

    def lose() -> None:
        env.pods.alive.add("found1")
        raise error

    env.pods.on_provision = lose
    env.pods.lookups = [(), ProviderError("busy"), ("found1",)]
    with pytest.raises(DrainExecutionError, match="found1"):
        drain(env)
    assert env.pods.calls == ["lookup", "provision", *["lookup"] * 3, "terminate", "confirm"]
    assert env.pods.alive == set()
    row = last_row(env)
    assert (row.resource_status, row.provider_instance_id) == ("terminated", "found1")


@pytest.mark.parametrize(
    "lookups", [[(), (), ()], [("a1", "b2")], [ProviderError("busy")] * 3], ids=str
)
def test_after_a_lost_response_nothing_else_is_terminated(env: Any, lookups: list[Any]) -> None:
    add(env)

    def lose() -> None:
        raise ProvisionOutcomeUnknownError("lost")

    env.pods.on_provision = lose
    env.pods.lookups = lookups
    with pytest.raises(DrainExecutionError, match="NOT CONFIRMED"):
        drain(env)
    assert env.pods.calls.count("provision") == 1
    assert env.pods.calls.count("lookup") <= 4
    assert "terminate" not in env.pods.calls
    row = last_row(env)
    assert row.resource_status == "cleanup_failed" and "lost" in row.cleanup_error
    with pytest.raises(DrainExecutionError, match=row.ownership_ref):
        drain(env)
    assert env.pods.calls.count("provision") == 1


@pytest.mark.parametrize("error", [RuntimeError("disk full"), KeyboardInterrupt()], ids=repr)
@pytest.mark.parametrize("place", ["before the ID", "after the ID", "file"])
def test_an_error_while_the_id_is_saved_terminates_the_instance(
    env: Any, monkeypatch: pytest.MonkeyPatch, place: str, error: BaseException
) -> None:
    from commandinfer import cli

    add(env)
    real = SqliteQueueStore.update_drain_resource_status

    def update(self: Any, drain_id: int, **fields: Any) -> Any:
        if fields["resource_status"] != "active" or place == "file":
            return real(self, drain_id, **fields)
        if place == "after the ID":
            real(self, drain_id, **fields)
        raise error

    def update_state(path: Path, mutate: Any) -> None:
        raise error

    monkeypatch.setattr(SqliteQueueStore, "update_drain_resource_status", update)
    if place == "file":
        monkeypatch.setattr(cli, "update_state", update_state)
    with pytest.raises(type(error)):
        drain(env)
    assert env.pods.calls == ["lookup", "provision", "terminate", "confirm"]
    assert_gone(env, 3600)


def test_ctrl_c_during_the_create_request_does_not_lose_the_instance(env: Any) -> None:
    add(env)
    env.pods.on_provision = lambda: signal.raise_signal(signal.SIGINT)
    with pytest.raises(KeyboardInterrupt):
        drain(env)
    assert_gone(env, 3600)
    assert last_row(env).status == "interrupted"
    assert "ready" not in env.pods.calls


# --- the started instance ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("url", "addresses"),
    [
        ("https://other-8000.proxy.runpod.net", (ADDRESS,)),
        ("https://pod1-8001.proxy.runpod.net", (ADDRESS,)),
        ("http://pod1-8000.proxy.runpod.net", (ADDRESS,)),
        ("https://pod1-8000.proxy.runpod.net.example.com", (ADDRESS,)),
        (None, ()),
        (None, (ADDRESS, "10.0.0.1")),
    ],
)
def test_a_wrong_destination_claims_nothing(
    env: Any, monkeypatch: pytest.MonkeyPatch, url: str | None, addresses: tuple[str, ...]
) -> None:
    (job_id,) = add(env)
    env.pods.url = url
    resolved: list[str] = []

    def resolve(host: str, port: int) -> tuple[str, ...]:
        resolved.append(host)
        return addresses

    monkeypatch.setattr(drain_module, "_resolve_host_addresses", resolve)
    with pytest.raises(DrainExecutionError, match="does not match destination"):
        drain(env)
    # A host that is not the one of this pod is not even looked up.
    assert resolved == ([] if url else ["pod1-8000.proxy.runpod.net"])
    # Not even the readiness check, which sends the key, is made.
    assert env.pods.calls == ["lookup", "provision", "terminate", "confirm"]
    assert_gone(env, 3600)
    assert env.store.get_job(job_id).attempt_count == 0


def test_a_slow_start_ends_before_the_deadline(env: Any) -> None:
    add(env)

    def never() -> int:
        env.clock.run_until(env.pods.confirmed, waiters=2)
        raise OSError("closed")

    env.pods.on_ready = never
    outcome = drain(env, options={"max_runtime_seconds": 400, "startup_timeout_seconds": 5000})
    assert (outcome.exit_code, outcome.stop_reason, outcome.claimed) == (1, "max_runtime", 0)
    assert 280 <= env.pods.confirmed_after <= 285  # the limit minus the grace
    assert_gone(env, 400)
    assert last_row(env).status == "stopped"


def move_time(env: Any, *, waiters: int, until: threading.Event | None = None) -> None:
    """Let the time pass in the background, by default until the pod is gone."""
    threading.Thread(
        target=env.clock.run_until,
        args=(until or env.pods.confirmed,),
        kwargs={"waiters": waiters},
        name="commandinfer-test-time",
        daemon=True,
    ).start()


def test_the_model_may_need_several_checks_to_become_ready(env: Any) -> None:
    add(env)
    answers = iter([503, 302, 401, 401, 200])
    asked: list[float] = []

    def on_ready() -> int:
        asked.append(env.clock.now)
        return next(answers)

    env.pods.on_ready = on_ready
    move_time(env, waiters=3)
    assert drain(env).exit_code == 0
    assert [int(b - a) for a, b in zip(asked, asked[1:])] == [5, 5, 5, 5]
    assert_gone(env, 3600)


def test_a_start_that_takes_too_long_terminates_the_instance(env: Any) -> None:
    add(env)

    def on_ready() -> int:
        raise OSError(f"refused {POD_KEY}")

    env.pods.on_ready = on_ready
    move_time(env, waiters=3)
    with pytest.raises(DrainExecutionError, match=r"within 60s .*refused \[REDACTED\]"):
        drain(env, options={"startup_timeout_seconds": 60})
    assert_gone(env, 70)


@pytest.mark.parametrize("status", [401, 403])
def test_a_refused_key_ends_the_start_early(env: Any, status: int) -> None:
    add(env)
    env.pods.on_ready = lambda: status
    move_time(env, waiters=3)
    with pytest.raises(DrainExecutionError, match=f"3 times in a row: HTTP {status}"):
        drain(env)
    assert env.pods.calls.count("ready") == 3
    assert_gone(env, 30)


@pytest.fixture
def pod_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """A TLS server on this machine that stands in for the pod behind the pinned address."""
    requests: list[dict[str, str]] = []
    statuses: list[int] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requests.append({"path": self.path, **self.headers})
            self.send_response(statuses.pop(0))
            self.send_header("Location", "https://elsewhere.example.com/")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args: Any) -> None:
            pass

    class Server(socketserver.TCPServer):
        def handle_error(self, *args: Any) -> None:
            pass  # a client that refuses the certificate

    def serve(host: str) -> None:
        subprocess.run(
            ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2"]
            + ["-subj", "/CN=test", "-addext", f"subjectAltName=DNS:{host}"]
            + ["-keyout", str(tmp_path / "key.pem"), "-out", str(tmp_path / "cert.pem")],
            check=True,
            capture_output=True,
        )
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(tmp_path / "cert.pem", tmp_path / "key.pem")
        server.socket = context.wrap_socket(server.socket, server_side=True)
        monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "cert.pem"))
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        started.append(True)

    connected: list[Any] = []

    def connect(addrs: Any, timeout: float, *, lease: Any = None) -> socket.socket:
        connected.append(addrs)
        return socket.create_connection(server.server_address, timeout)

    def no_dns(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the DNS was asked again")

    started: list[bool] = []
    server = Server(("127.0.0.1", 0), Handler)
    monkeypatch.setattr(vllm_proxy, "_connect_pinned_socket", connect)
    monkeypatch.setattr(
        socket, "create_connection", _loopback_only(socket.create_connection, server)
    )
    monkeypatch.setattr(socket, "getaddrinfo", no_dns)
    for name in ("HTTPS_PROXY", "https_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:1")
    yield SimpleNamespace(serve=serve, requests=requests, statuses=statuses, connected=connected)
    if started:
        server.shutdown()
    server.server_close()


def _loopback_only(real: Any, server: Any) -> Any:
    def connect(address: Any, timeout: Any = None) -> socket.socket:
        assert address == server.server_address
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        sock.connect(address)
        return sock

    return connect


def test_health_checks_use_only_the_verified_address(
    env: Any, pod_server: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The whole way: RunPodProvider, the drain and the real pinned TLS connection."""
    monkeypatch.setattr(provider_session, "request_status", REAL_REQUEST_STATUS)
    add(env)
    api = real_provider(env)
    pod_server.serve("podreal-8000.proxy.runpod.net")
    pod_server.statuses += [302, 200, 200]

    def body(request: AttemptRequest) -> AttemptOutcome:
        while len(pod_server.requests) < 3:  # until the first check on a ready pod
            env.clock.wait_for_waiters(2)
            env.clock.sleep(1.0)
        ready.set()
        return success(request)

    ready = env.clock.flag()
    move_time(env, waiters=3, until=ready)
    try:
        assert drain(env, callback(env, body)).exit_code == 0
    finally:
        ready.set()
    assert "models" not in api.calls
    assert len(pod_server.requests) == 3  # the redirect was not followed
    assert set(pod_server.connected) == {((ADDRESS, 443),)}
    for request in pod_server.requests:
        assert request["path"] == "/v1/models"
        assert request["Host"] == "podreal-8000.proxy.runpod.net"
        assert request["User-Agent"] == DEFAULT_USER_AGENT
        assert request["Authorization"].startswith("Bearer ")


def test_no_key_is_sent_to_a_server_with_another_name(pod_server: Any) -> None:
    pod_server.serve("other-8000.proxy.runpod.net")
    target = SimpleNamespace(
        host="pod1-8000.proxy.runpod.net", port=443, allowed_ips=(ADDRESS, "104.16.1.2")
    )
    with pytest.raises(OSError):
        REAL_REQUEST_STATUS(target, "/v1/models", {"Authorization": "Bearer k"}, timeout=10)
    assert len(pod_server.connected) == 1 and pod_server.requests == []


# --- every reason to stop ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("options", "reason", "limit"),
    [
        ({"max_runtime_seconds": 600}, "max_runtime", 600),
        ({"max_budget_usd": 1.0}, "max_budget_usd", 3600 / 2.69),
        ({"max_budget_usd": 2.0, "fixed_cost_usd": 1.0}, "max_budget_usd", 3600 / 2.69),
    ],
)
def test_time_and_budget_stop_a_running_attempt(
    env: Any, options: dict[str, Any], reason: str, limit: float
) -> None:
    job_id, never = add(env, 2)
    outcome = drain(env, blocked(env), options=options)
    assert (outcome.exit_code, outcome.stop_reason, outcome.claimed) == (1, reason, 1)
    assert_gone(env, limit)
    assert env.pods.confirmed_after >= limit - 130  # not much earlier than needed either
    row = last_row(env)
    assert (row.status, row.stop_reason) == ("stopped", reason)
    assert row.total_cost_usd <= options.get("max_budget_usd", 1.0)
    # A cut attempt is not an ordinary failure.
    assert env.store.get_attempt(job_id, 1).status == "interrupted"
    assert env.store.get_job(job_id).last_error == f"interrupted: {reason}"
    assert env.store.get_job(never).status == "queued"


@pytest.mark.parametrize(("actual", "rate"), [(5.38, 5.38), (0.5, 2.69), (None, 2.69)])
def test_the_real_rate_only_shortens_the_time(env: Any, actual: float | None, rate: float) -> None:
    add(env)
    env.pods.actual_rate = actual
    drain(env, blocked(env), options={"max_budget_usd": 2.0})
    assert_gone(env, 2.0 / rate * 3600)
    assert env.pods.confirmed_after >= 2.0 / rate * 3600 - 130


def test_utc_ends_the_drain_after_the_machine_slept(env: Any) -> None:
    add(env)

    def sleep() -> None:
        env.clock.wait_for_waiters(2)
        env.clock.utc_offset = 3450.0  # the monotonic clock stood still

    outcome = drain(env, blocked(env, before=sleep))
    assert outcome.stop_reason == "max_runtime"
    assert env.clock.now < 60
    assert_gone(env, 3600)


def test_after_a_sleep_past_the_deadline_termination_is_still_repeated(env: Any) -> None:
    add(env)
    env.pods.unconfirmed = 1

    def sleep() -> None:
        env.clock.wait_for_waiters(2)
        env.clock.utc_offset = 9000.0

    assert drain(env, blocked(env, before=sleep)).exit_code == 1
    assert_gone(env, 9100)


def test_idle_time_stops_the_drain(env: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """No attempt runs, because the first claim does not come back."""
    add(env)
    real = SqliteQueueStore.claim_next_job

    def claim(self: Any, **kwargs: Any) -> Any:
        env.clock.run_until(env.pods.confirmed, waiters=1)
        return None

    monkeypatch.setattr(SqliteQueueStore, "claim_next_job", claim)
    drain(env, options={"idle_timeout_seconds": 90})
    assert env.pods.confirmed_after <= 90 + 30 + 5  # and a quarter of the grace
    assert_gone(env, 3600)

    # A long attempt is not idle.
    monkeypatch.setattr(SqliteQueueStore, "claim_next_job", real)
    env.pods = FakePods(env.clock)
    outcome = drain(
        env, blocked(env), options={"idle_timeout_seconds": 90, "max_runtime_seconds": 600}
    )
    assert outcome.stop_reason == "max_runtime"


@pytest.mark.parametrize("raises", [True, False])
def test_consecutive_errors_stop_the_drain(env: Any, raises: bool) -> None:
    add(env, 9, max_attempts=9)
    attempts: list[int] = []

    def body(request: AttemptRequest) -> AttemptOutcome:
        attempts.append(request.job.id)
        outcome = success(request)
        if len(attempts) == 2:
            return outcome
        if raises:
            raise RuntimeError("bad attempt")
        measured = replace(
            outcome.result.measured, patch_bytes=0, patch_sha256=None, inference_requests=1
        )
        return replace(outcome, result=replace(outcome.result, measured=measured))

    outcome = drain(env, CallbackRunner(body), options={"max_consecutive_errors": 3})
    # One bad, one good (starts the count again), three bad.
    assert outcome.stop_reason == "max_consecutive_errors"
    assert (len(attempts), outcome.exit_code) == (5, 1)
    statuses = [env.store.get_job(job_id).status for job_id in set(attempts)]
    assert statuses.count("failed" if raises else "retry_pending") >= 1
    assert ("failed" in statuses) is raises
    assert_gone(env, 3600)


@pytest.mark.parametrize("broken", [2, 3])
def test_three_failed_health_checks_stop_the_drain(env: Any, broken: int) -> None:
    add(env)
    checks: list[int] = []

    def health() -> int:
        checks.append(1)
        return 502 if len(checks) % (broken + 1) else 200

    env.pods.on_health = health
    outcome = drain(env, blocked(env), options={"max_runtime_seconds": 600})
    if broken == 3:
        assert (outcome.stop_reason, len(checks)) == ("health_check", 3)
        assert env.pods.confirmed_after < 120
    else:
        assert outcome.stop_reason == "max_runtime"
    assert_gone(env, 600)


@pytest.mark.parametrize("place", ["ready", "attempt"])
@pytest.mark.parametrize(
    ("number", "code"), [(signal.SIGINT, 130), (signal.SIGTERM, 143)], ids=["int", "term"]
)
def test_signals_end_the_drain_with_their_exit_code(
    env: Any,
    capsys: pytest.CaptureFixture[str],
    number: int,
    code: int,
    place: str,
) -> None:
    (job_id,) = add(env)

    def press() -> None:
        signal.pthread_kill(threading.main_thread().ident, number)

    def on_ready() -> int:
        press()
        assert env.pods.confirmed.wait(GUARD)
        return 503

    if place == "ready":
        env.pods.on_ready = on_ready
    runner = blocked(env, before=press)
    rc = cmd_queue(
        ["drain", "--db", str(env.paths.db_path), "--provider", "runpod", "--config", env.config],
        runner_factory=lambda mode: runner,
        provider_factory=lambda: env.pods,
    )
    assert rc == code, capsys.readouterr().err
    assert_gone(env, 60)
    assert last_row(env).status == "interrupted"
    if place == "attempt":
        assert env.store.get_attempt(job_id, 1).status == "interrupted"


def test_an_unexpected_error_terminates_the_instance(
    env: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    add(env)

    def fail(self: Any, **kwargs: Any) -> Any:
        raise OSError("disk full")

    monkeypatch.setattr(SqliteQueueStore, "claim_next_job", fail)
    with pytest.raises(OSError, match="disk full"):
        drain(env)
    assert_gone(env, 3600)
    assert last_row(env).status == "failed"


# --- calls that never return -------------------------------------------------------------


@pytest.mark.parametrize("name", ["get_job", "complete_attempt", "claim_next_job"])
def test_the_watchdog_ends_billing_while_sqlite_hangs(
    env: Any, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    add(env)
    real = getattr(SqliteQueueStore, name)
    hung: list[int] = []

    def hang(self: Any, *args: Any, **kwargs: Any) -> Any:
        if env.pods.alive and not hung and threading.current_thread() is threading.main_thread():
            hung.append(1)
            # Only the watchdog is left to notice the time; it alone can end this.
            env.clock.run_until(env.pods.confirmed, waiters=1, step=2.0)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(SqliteQueueStore, name, hang)
    drain(env, options={"max_runtime_seconds": 600})
    assert hung
    assert_gone(env, 600)
    assert read_summary(env.paths, last_row(env).id)["provider"]["terminated_by"] == "watchdog"


@pytest.fixture
def docker_env(env: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    docker_bin, _, env.docker_record = install_fake_docker(
        tmp_path,
        gateway_supported=getattr(env, "gateway", True),
        probe={"rc": 0, "stdout": json.dumps(PASS_PROBE) + "\n", "stderr": ""},
    )
    monkeypatch.setenv("PATH", f"{Path(docker_bin).parent}:{os.environ.get('PATH', '')}")
    configure_recording_session(monkeypatch, tmp_path)
    add(env, docker_image="test-image:tag")
    return env


def test_the_watchdog_ends_billing_while_docker_hangs(
    docker_env: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = docker_env

    def start(session: Any) -> Any:
        env.clock.run_until(env.pods.confirmed, waiters=1, step=2.0)
        return SimpleNamespace(container_name=session.proxy_container_name)

    monkeypatch.setattr(RecordingDrainSession, "start", start)
    outcome = drain(
        env, "docker", options={"max_runtime_seconds": 600}, proxy_image="test-image:tag"
    )
    assert (outcome.exit_code, outcome.claimed) == (1, 0)
    assert_gone(env, 600)


def test_a_docker_cleanup_that_never_ends_does_not_delay_termination(
    env: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    (job_id,) = add(env)
    release = threading.Event()
    gone_first: list[bool] = []
    real = drain_module._AttemptScheduler.finish_stop

    def finish_stop(self: Any, timeout: float) -> None:
        # The only step that waits for workers and their cleanup.
        gone_first.append(env.pods.confirmed.is_set())
        real(self, timeout)

    monkeypatch.setattr(drain_module._AttemptScheduler, "finish_stop", finish_stop)
    monkeypatch.setattr(drain_module, "WORKER_STOP_TIMEOUT_SECONDS", 0.0)

    def body(request: AttemptRequest) -> AttemptOutcome:
        try:
            env.clock.run_until(runner.stop_requested, waiters=2)
        finally:
            release.wait(GUARD)  # the cleanup of the container hangs
        raise AttemptInterruptedError("cut")

    runner = callback(env, body)
    try:
        outcome = drain(env, runner, options={"max_runtime_seconds": 600})
        assert runner.active == 1  # still hanging, although the drain has ended
    finally:
        release.set()
    assert gone_first == [True]
    assert outcome.stop_reason == "max_runtime"
    assert_gone(env, 600)
    assert env.store.get_attempt(job_id, 1).status == "interrupted"


# --- termination that is not confirmed ---------------------------------------------------


def test_termination_is_repeated_until_it_is_confirmed(env: Any) -> None:
    add(env)
    env.pods.unconfirmed = 2
    assert drain(env).exit_code == 0
    assert env.pods.calls[-6:] == ["terminate", "confirm"] * 3
    assert_gone(env, 3600)


@pytest.mark.parametrize("how", ["done", "sigint", "sigterm", "limit", "error"])
def test_an_unconfirmed_termination_is_reported_and_blocks_the_next_launch(
    env: Any, how: str
) -> None:
    add(env)

    def fail() -> None:
        raise TerminationError(f"HTTP 503 {POD_KEY}")

    env.pods.on_terminate = fail

    def body(request: AttemptRequest) -> AttemptOutcome:
        if how == "done":
            return success(request)
        if how == "error":
            raise SystemExit("odd")
        if how != "limit":
            number = signal.SIGINT if how == "sigint" else signal.SIGTERM
            signal.pthread_kill(threading.main_thread().ident, number)
        env.clock.run_until(runner.stop_requested, waiters=2)
        raise AttemptInterruptedError("cut")

    runner = callback(env, body)
    with pytest.raises(DrainExecutionError, match="TERMINATION NOT CONFIRMED: pod pod1") as caught:
        drain(env, runner)
    assert caught.value.exit_code == 1
    assert str(env.paths.db_path) in str(caught.value)
    assert any("NOT CONFIRMED" in message for message in env.warnings)
    row = last_row(env)
    assert (row.resource_status, row.provider_instance_id) == ("cleanup_failed", "pod1")
    assert "HTTP 503 [REDACTED]" in row.cleanup_error
    assert row.status != "completed"
    assert "pod1" in json.loads(env.paths.instances_path.read_text())
    assert env.clock.now <= 3600
    with pytest.raises(DrainExecutionError, match="pod1"):
        drain(env)
    assert env.pods.calls.count("provision") == 1


@pytest.mark.parametrize("raised", [False, True])
@pytest.mark.parametrize("confirmed", [True, False])
def test_ctrl_c_does_not_cut_the_termination(env: Any, confirmed: bool, raised: bool) -> None:
    add(env)
    presses: list[int] = []

    def press() -> None:
        presses.append(1)
        if len(presses) <= 3:
            if raised:
                raise KeyboardInterrupt
            signal.raise_signal(signal.SIGINT)
            raise TerminationError("not yet")
        if not confirmed:
            raise TerminationError("HTTP 503")

    env.pods.on_terminate = press
    with pytest.raises(KeyboardInterrupt if confirmed else DrainExecutionError):
        drain(env)
    assert len(presses) > 3
    if confirmed:
        assert_gone(env, 3600)
    else:
        assert last_row(env).resource_status == "cleanup_failed"


def test_sigterm_during_the_termination_keeps_its_exit_code(env: Any) -> None:
    add(env)
    env.pods.on_terminate = lambda: signal.raise_signal(signal.SIGTERM)
    assert drain(env).exit_code == 143
    assert_gone(env, 3600)


def test_a_failed_shutdown_is_not_replaced_by_ctrl_c(
    env: Any, monkeypatch: pytest.MonkeyPatch, docker_env: Any
) -> None:
    def stop(session: Any) -> None:
        if not session.stopped:
            session.stopped = True
            raise KeyboardInterrupt

    def fail() -> None:
        raise TerminationError("HTTP 503")

    monkeypatch.setattr(RecordingDrainSession, "stop", stop)
    env.pods.on_terminate = fail
    with pytest.raises(DrainExecutionError, match="NOT CONFIRMED"):
        drain(env, "docker", proxy_image="test-image:tag")


@pytest.mark.parametrize("cuts", [0, 5])
def test_the_provider_hook_is_repeated_and_its_failure_is_raised(env: Any, cuts: int) -> None:
    add_jobs(env.store, 1)
    calls: list[int] = []

    def hook(provider: Any) -> None:
        calls.append(1)
        if len(calls) <= cuts:
            raise KeyboardInterrupt
        raise RuntimeError("still running")

    def body(request: AttemptRequest) -> AttemptOutcome:
        raise KeyboardInterrupt

    with pytest.raises(DrainExecutionError, match="still running"):
        endpoint_drain(
            (env.paths, env.store),
            CallbackRunner(body),
            provider=RecordingProvider(),
            on_provider_stop=hook,
        )
    assert len(calls) == cuts + 1


def test_a_database_error_after_the_termination_is_an_error(
    env: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    add(env)
    real = SqliteQueueStore.update_drain_resource_status

    def update(self: Any, drain_id: int, **fields: Any) -> Any:
        if fields["resource_status"] == "terminated":
            raise OSError("disk full")
        return real(self, drain_id, **fields)

    monkeypatch.setattr(SqliteQueueStore, "update_drain_resource_status", update)
    with pytest.raises(DrainExecutionError, match="disk full"):
        drain(env)
    assert env.pods.alive == set()


def test_a_warning_that_cannot_be_shown_does_not_lose_the_record(env: Any) -> None:
    add(env)

    def broken(message: str) -> None:
        raise BrokenPipeError("stderr is closed")

    def fail() -> None:
        raise TerminationError("HTTP 503")

    env.warnings = SimpleNamespace(append=broken)
    env.pods.on_terminate = fail
    with pytest.raises(DrainExecutionError, match="NOT CONFIRMED"):
        drain(env)
    row = last_row(env)
    assert (row.resource_status, row.provider_instance_id) == ("cleanup_failed", "pod1")


def test_the_signal_handlers_come_back_when_the_last_close_fails(
    env: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    add(env)
    real = provider_session.ManagedSession.close
    before = signal.getsignal(signal.SIGTERM)

    def close(self: Any) -> None:
        real(self)
        if last_row(env).status != "running":  # the one after everything is recorded
            raise RuntimeError("bug")

    monkeypatch.setattr(provider_session.ManagedSession, "close", close)
    with pytest.raises(RuntimeError, match="bug"):
        drain(env)
    assert signal.getsignal(signal.SIGTERM) is before
    assert_gone(env, 3600)


def test_the_watchdog_survives_a_failing_wait(env: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    add(env)
    monkeypatch.setattr(provider_session, "POLL_SECONDS", 0.01)
    real_wait, real_claim = env.clock.wait, SqliteQueueStore.claim_next_job
    failed: list[int] = []

    def wait(wake: WakeSignal, timeout: float | None) -> bool:
        if threading.current_thread().name.endswith("watchdog") and not failed:
            failed.append(1)
            raise RuntimeError("bug")
        return real_wait(wake, timeout)

    def claim(self: Any, **kwargs: Any) -> Any:
        env.clock.run_until(env.pods.confirmed, waiters=1, step=2.0)
        return real_claim(self, **kwargs)

    monkeypatch.setattr(env.clock, "wait", wait)
    monkeypatch.setattr(SqliteQueueStore, "claim_next_job", claim)
    drain(env, options={"max_runtime_seconds": 600})
    assert failed
    assert_gone(env, 600)
    assert read_summary(env.paths, 1)["provider"]["terminated_by"] == "watchdog"


def test_the_stop_time_is_set_before_the_reason(env: Any) -> None:
    session = provider_session.ManagedSession(
        plan=provider_session.plan_launch(LaunchOptions(env.config)),
        provider=env.pods,
        provider_key="runpod",
        store=env.store,
        paths=env.paths,
    )
    seen: list[Any] = []

    def elapsed() -> float:
        seen.append(session.stop_reason)
        return 7.0

    session.deadline = SimpleNamespace(elapsed=elapsed)
    session.request_stop("idle_timeout")
    # The watchdog must never see a reason together with the time 0.
    assert (seen, session.stop_reason, session._stop_elapsed) == ([None], "idle_timeout", 7.0)


def test_an_entry_of_another_drain_stays_in_instances_json(env: Any) -> None:
    add(env)

    def body(request: AttemptRequest) -> AttemptOutcome:
        records = json.loads(env.paths.instances_path.read_text())
        records["pod1"]["drain_id"] = 99
        env.paths.instances_path.write_text(json.dumps(records), encoding="utf-8")
        return success(request)

    assert drain(env, CallbackRunner(body)).exit_code == 0
    assert set(json.loads(env.paths.instances_path.read_text())) == {"pod1"}


def test_the_lookup_error_names_the_last_result(env: Any) -> None:
    add(env)

    def lose() -> None:
        raise ProvisionOutcomeUnknownError("lost")

    env.pods.on_provision = lose
    env.pods.lookups = [ProviderError("busy"), (), ()]
    with pytest.raises(DrainExecutionError, match="no instance with this ownership_ref") as caught:
        drain(env)
    assert "busy" not in str(caught.value)


# --- wiring, keys and options ------------------------------------------------------------


@pytest.mark.parametrize("gateway", [True, False])
def test_the_proxy_gets_only_the_verified_target_and_no_key_leaks(
    env: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    gateway: bool,
    request: pytest.FixtureRequest,
) -> None:
    env.gateway = gateway
    request.getfixturevalue("docker_env")
    secrets = {"RUNPOD_API_KEY": "rp-secret-key", "HF_TOKEN": "hf-secret-token"}
    for name, value in secrets.items():
        monkeypatch.setenv(name, value)
    order: list[str] = []
    monkeypatch.setattr(
        RecordingDrainSession,
        "start",
        lambda session: order.append(session.init_kwargs["upstream_url"]),
    )
    env.pods.on_provision = lambda: order.append("provision")
    rc = cmd_queue(
        ["drain", "--db", str(env.paths.db_path), "--provider", "runpod", "--config", env.config]
        + ["--proxy-image", "test-image:tag", "--max-model-len", "8192"],
        provider_factory=lambda: env.pods,
    )
    captured = capsys.readouterr()
    assert rc == 1, captured.err  # the repository of the job does not exist
    assert env.pods.alive == set()
    # A host without isolated gateways needs a proxy for its preflight: it leads nowhere.
    before = [] if gateway else ["https://preflight.invalid/v1"]
    assert order == [*before, "provision", "https://pod1-8000.proxy.runpod.net/v1"]
    session = RecordingDrainSession.created[-1]
    assert session.init_kwargs["approved_upstream_addrs"] == (f"{ADDRESS}:443",)
    assert session.init_kwargs["api_key"] == POD_KEY
    assert session.init_kwargs["allow_local_upstream"] is False
    assert set(secrets) <= set(session.extra_secret_envs)
    if not gateway:
        first = RecordingDrainSession.created[0]
        assert (first.init_kwargs["api_key"], first.stopped) == ("", True)
    assert env.pods.provisions[0]["vllm_overrides"] == {"max_model_len": 8192}
    assert read_summary(env.paths, 1)["context_budget"] == 4096

    texts = [captured.out, captured.err, env.docker_record.read_text(encoding="utf-8")]
    env.store.close()
    texts += [
        path.read_bytes().decode("utf-8", "replace")
        for path in tmp_path.rglob("*")
        if path.is_file() and ("queue.db" in str(path))
    ]
    for value in (*secrets.values(), POD_KEY):
        assert not any(value in text for text in texts)


def _record_children(bin_dir: Path, record: Path) -> None:
    """Put a ``git`` and a ``ps`` into ``bin_dir`` that record their use and a leaked key."""
    for name in ("git", "ps"):
        real = shutil.which(name)
        assert real is not None
        script = bin_dir / name
        script.write_text(
            f'#!/bin/sh\necho "RUN {name} $*${{VLLM_API_KEY+ VLLM_API_KEY}}" >> "{record}"\n'
            f'exec "{real}" "$@"\n',
            encoding="utf-8",
        )
        script.chmod(0o755)


@pytest.mark.parametrize("launch", [True, False])
def test_no_child_process_gets_the_inference_key(
    env: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    launch: bool,
) -> None:
    repo = tmp_path / "repo"
    sha = init_repo(repo)
    policy = "cloud_allowed" if launch else "local_only"
    # An attempt that an earlier drain left behind: ``ps`` is asked before anything else.
    old_job = make_orphan(env, repo, sha, policy)
    docker_bin, _, docker_record = install_fake_docker(
        tmp_path, probe={"rc": 0, "stdout": json.dumps(PASS_PROBE) + "\n", "stderr": ""}
    )
    record = tmp_path / "children.txt"
    _record_children(Path(docker_bin).parent, record)
    monkeypatch.setenv("PATH", f"{Path(docker_bin).parent}:{os.environ.get('PATH', '')}")
    configure_recording_session(monkeypatch, tmp_path)
    monkeypatch.setenv("VLLM_API_KEY", "inference-secret-key")
    job_envs: list[Any] = []
    real_request = local_repo.ExecutionRequest

    def request(**kwargs: Any) -> Any:
        job_envs.append(kwargs["env"])
        return real_request(**kwargs)

    monkeypatch.setattr(local_repo, "ExecutionRequest", request)
    drain(env, "docker", proxy_image="test-image:tag")
    assert env.pods.calls.count("provision") == int(launch)
    children = record.read_text(encoding="utf-8")
    assert "RUN ps" in children
    if launch:
        assert env.store.get_job(old_job).attempt_count >= 2  # it ran again
        assert " clone " in children and "RUN git" in children
        leaked = ["VLLM_API_KEY" in item for item in job_envs]
        assert leaked and not any(leaked)
        assert docker_record.exists()
    else:
        assert "RUN git" not in children
    docker_calls = docker_record.read_text(encoding="utf-8") if docker_record.exists() else ""
    leaked = [
        name in text
        for text in (children, docker_calls)
        for name in ("VLLM_API_KEY", "inference-secret-key")
    ]
    assert not any(leaked)  # the texts hold a whole environment: do not print them


def make_orphan(env: Any, repo: Path, sha: str, policy: str) -> int:
    (job_id,) = add(
        env,
        repo_path=str(repo),
        base_sha=sha,
        data_policy=policy,
        docker_image="test-image:tag",
        max_attempts=3,
    )
    old = env.store.record_drain_run(
        status="running", resource_status="none", started_at=utc_now(), provider_name="endpoint"
    )
    attempt = env.store.claim_next_job(
        drain_id=old, policy_checker=lambda job: (True, ("runpod-cloud",))
    )
    metadata = {"host": socket.gethostname(), "pid": os.getpid(), "start_time": "long ago"}
    env.store.update_attempt_runtime(job_id, attempt.attempt_no, runner_metadata_json=metadata)
    return job_id


def test_cli_refuses_options_that_do_not_fit(
    env: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    add(env)
    base = ["drain", "--db", str(env.paths.db_path), "--provider", "runpod"]
    base += ["--config", env.config]
    built: list[int] = []

    def rc(*options: str) -> int:
        return cmd_queue(
            [*base, *options],
            runner_factory=lambda mode: CallbackRunner(success),
            provider_factory=lambda: built.append(1),
        )

    assert rc("--endpoint-url", "https://pod1-8000.proxy.runpod.net") == 2
    assert "--endpoint-url" in capsys.readouterr().err
    assert rc("--max-budget-usd", "nan") == 2
    assert rc("--fixed-cost-usd", "-1") == 2
    assert rc("--max-runtime", "60") == 2
    assert rc("--max-runtime", "9" * 30) == 2
    for option in ("--config", "--gpu", "--volume-id"):
        for blank in ("", "  "):
            assert rc(option, blank) == 2
            assert f"{option} must not be empty" in capsys.readouterr().err
    assert rc("--no-volume", "--volume-id", "") == 2
    assert rc("--cloud-type", "COMMUNITY", "--volume-id", "v1") == 2
    assert rc("--destination-id", "local-inference") == 2
    monkeypatch.setenv("RUNPOD_API_KEY", "same-key")
    monkeypatch.setenv("VLLM_API_KEY", "same-key")
    assert rc() == 2
    assert "same-key" not in capsys.readouterr().err
    assert built == []


@pytest.fixture(params=["endpoint", "unbilled-mock"])
def unbilled(env: Any, request: pytest.FixtureRequest) -> Any:
    """Run ``queue drain`` through the CLI with a provider that costs nothing."""
    add_jobs(env.store, 1)
    mock = type(
        "UnbilledMock",
        (RecordingProvider,),
        {"capabilities": ProviderCapabilities(billing=False, managed_lifecycle=False)},
    )
    register_provider("unbilled-mock", mock)

    def rc(*options: str) -> int:
        base = ["drain", "--db", str(env.paths.db_path), "--provider", request.param]
        return cmd_queue(
            [*base, "--endpoint-url", "http://127.0.0.1:8000", "--config", env.config, *options],
            runner_factory=lambda mode: CallbackRunner(success),
            provider_factory=RecordingProvider,
        )

    yield rc
    unregister_provider("unbilled-mock")


def test_a_budget_only_warns_without_billing(
    env: Any, unbilled: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    assert unbilled("--max-budget-usd", "0.01", "--fixed-cost-usd", "1") == 0
    err = capsys.readouterr().err
    assert "--max-budget-usd is ignored" in err and "--fixed-cost-usd is ignored" in err
    assert (last_row(env).resource_status, last_row(env).deadline_at) == ("none", None)


@pytest.mark.parametrize(
    "option",
    ["--max-runtime", "--max-consecutive-errors", "--termination-grace-seconds", "--timeout"]
    + ["--idle-timeout", "--gpu", "--max-model-len", "--max-num-seqs"],
)
def test_a_limit_that_does_not_work_is_refused_without_billing(
    env: Any, unbilled: Any, capsys: pytest.CaptureFixture[str], option: str
) -> None:
    assert unbilled(option, "100") == 2
    assert f"{option} has no effect with" in capsys.readouterr().err
    assert env.store.list_drain_runs() == []


def test_the_concurrency_warning_names_the_value_really_used(env: Any) -> None:
    (env.config_dir / "concurrency.yaml").write_text(
        "version: 1\nproviders: {runpod: {default: 2}}\n", encoding="utf-8"
    )
    add(env)
    assert drain(env, concurrency=8, docker_concurrency=3).concurrency == 3
    assert drain_warning(env).endswith("; 3 is used (--docker-concurrency)")
    add(env)
    env.pods = FakePods(env.clock)
    assert drain(env, concurrency=8).concurrency == 8
    assert drain_warning(env).endswith("; the option is used")


def drain_warning(env: Any) -> str:
    (message,) = env.warnings
    env.warnings.clear()
    return message


# --- RunPodProvider ----------------------------------------------------------------------


@pytest.mark.parametrize("route", ["graphql", "rest"])
def test_an_interrupted_terminate_is_repeated_at_exit(route: str) -> None:
    interrupted: list[int] = []

    def cut() -> httpx.Response:
        if not interrupted:
            interrupted.append(1)
            raise KeyboardInterrupt
        return httpx.Response(200, json={"data": {"podTerminate": None}})

    created = {"data": {"podFindAndDeployOnDemand": {"id": "pod1", "costPerHr": 9.5}}}

    def handler(request: httpx.Request) -> httpx.Response:
        if b"podFindAndDeployOnDemand" in request.content:
            return httpx.Response(200, json=created)
        if route == "rest" and request.method == "POST" and not interrupted:
            return httpx.Response(503, text="busy")
        return cut()

    provider = make_provider(handler)
    instance = provider.provision("L40S", "qwen3.8-27b", fallback_gpus=[])
    assert instance.metadata["actual_hourly_rate_usd"] == 9.5
    with pytest.raises(KeyboardInterrupt):
        provider.terminate("pod1")
    assert instance.status == InstanceStatus.ERROR
    provider.terminate_all()
    assert instance.status == InstanceStatus.TERMINATED


def test_a_blank_key_does_not_hide_the_message(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", " ")
    provider = make_provider(lambda request: httpx.Response(500))
    assert provider._redact("two words rp-secret-key") == "two words [REDACTED]"


# --- the deadline of one health check and its callers ------------------------------------


class _FakeMonotonic:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now


class _FakeSSLContext:
    def __init__(self) -> None:
        self.server_hostnames: list[str | None] = []

    def wrap_socket(
        self,
        sock: Any,
        *,
        server_hostname: str | None = None,
        do_handshake_on_connect: bool = True,
    ) -> Any:
        del do_handshake_on_connect
        self.server_hostnames.append(server_hostname)
        return sock


class _FakeEndpoint:
    def __init__(
        self,
        clock: _FakeMonotonic,
        *,
        handshake_delay: float = 0.0,
        send_delay: float = 0.0,
        byte_delay: float = 0.0,
        response: bytes = b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n",
    ) -> None:
        self.clock = clock
        self.handshake_delay = handshake_delay
        self.send_delay = send_delay
        self.byte_delay = byte_delay
        self.response = response
        self.timeout = 0.0
        self.timeouts: list[float] = []
        self.connect_timeouts: list[float] = []
        self.handshake_timeouts: list[float] = []
        self.send_timeouts: list[float] = []
        self.recv_timeouts: list[float] = []
        self.sent = b""
        self.closed = False
        self._pos = 0

    def settimeout(self, value: float | None) -> None:
        self.timeout = float(value or 0.0)
        self.timeouts.append(self.timeout)

    def gettimeout(self) -> float:
        return self.timeout

    def _wait(self, delay: float, recorded: list[float]) -> None:
        recorded.append(self.timeout)
        if delay > self.timeout:
            self.clock.now += self.timeout
            raise TimeoutError("the health check timed out")
        self.clock.now += delay

    def do_handshake(self) -> None:
        self._wait(self.handshake_delay, self.handshake_timeouts)

    def sendall(self, data: Any, flags: int = 0) -> None:
        del flags
        self._wait(self.send_delay, self.send_timeouts)
        self.sent += bytes(data)

    def recv_into(self, buffer: Any, nbytes: int = 0, flags: int = 0) -> int:
        del flags
        return self._read_one(buffer, nbytes or None)

    def recv(self, bufsize: int, flags: int = 0) -> bytes:
        del flags
        holder = bytearray(min(1, bufsize))
        return bytes(holder[: self._read_one(holder, None)])

    def _read_one(self, buffer: Any, nbytes: int | None) -> int:
        if self._pos >= len(self.response):
            return 0
        self.recv_timeouts.append(self.timeout)
        if self.byte_delay > self.timeout:
            self.clock.now += self.timeout
            raise TimeoutError("the health check timed out")
        self.clock.now += self.byte_delay
        size = len(buffer) if nbytes is None else min(nbytes, len(buffer))
        take = min(1, size, len(self.response) - self._pos)
        memoryview(buffer)[:take] = self.response[self._pos : self._pos + take]
        self._pos += take
        return take

    def makefile(self, mode: str = "rb", *args: Any, **kwargs: Any) -> Any:
        del mode, args, kwargs
        endpoint = self

        class Raw(io.RawIOBase):
            def readable(self) -> bool:
                return True

            def readinto(self, buffer: Any) -> int:
                return endpoint._read_one(buffer, None)

        return io.BufferedReader(Raw())

    def close(self) -> None:
        self.closed = True


def _fake_request_status(
    monkeypatch: pytest.MonkeyPatch,
    clock: _FakeMonotonic,
    endpoint: _FakeEndpoint,
    connect: Callable[..., Any],
) -> _FakeSSLContext:
    context = _FakeSSLContext()
    monkeypatch.setattr(provider_session, "time", SimpleNamespace(monotonic=clock.monotonic))
    monkeypatch.setattr(provider_session.httpx, "create_ssl_context", lambda: context)
    monkeypatch.setattr(vllm_proxy, "_connect_pinned_socket", connect)

    def handshake(sock: Any, timeout: float, lease: Any = None) -> None:
        del lease
        sock.settimeout(timeout)
        sock.do_handshake()

    monkeypatch.setattr(vllm_proxy, "_tls_handshake_interruptible", handshake)
    return context


def test_request_status_keeps_the_remaining_time_for_the_first_address(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _FakeMonotonic()
    endpoint = _FakeEndpoint(clock)
    calls: list[tuple[tuple[tuple[str, int], ...], float]] = []

    def connect(
        pinned_addrs: tuple[tuple[str, int], ...], timeout: float, *, lease: Any = None
    ) -> Any:
        del lease
        calls.append((tuple(pinned_addrs), timeout))
        assert len(pinned_addrs) == 1, "each verified address is tried with the time left"
        return endpoint

    context = _fake_request_status(monkeypatch, clock, endpoint, connect)
    target = SimpleNamespace(
        host="pod1-8000.proxy.runpod.net",
        port=443,
        allowed_ips=("192.0.2.1", "192.0.2.2"),
    )
    assert provider_session.request_status(target, "/v1/models", {"X": "y"}, timeout=1.0) == 200
    assert len(calls) == 1
    assert calls[0][0] == (("192.0.2.1", 443),)
    assert calls[0][1] == pytest.approx(1.0)
    assert context.server_hostnames == ["pod1-8000.proxy.runpod.net"]


def test_request_status_shares_one_deadline_across_every_phase(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _FakeMonotonic()
    endpoint = _FakeEndpoint(clock, handshake_delay=0.2, send_delay=0.1, byte_delay=0.5)

    def connect(
        pinned_addrs: tuple[tuple[str, int], ...], timeout: float, *, lease: Any = None
    ) -> Any:
        del pinned_addrs, lease
        endpoint.connect_timeouts.append(timeout)
        if 0.4 > timeout:
            clock.now += timeout
            raise TimeoutError("the health check timed out")
        clock.now += 0.4
        return endpoint

    _fake_request_status(monkeypatch, clock, endpoint, connect)
    target = SimpleNamespace(
        host="pod1-8000.proxy.runpod.net", port=443, allowed_ips=("192.0.2.1",)
    )
    with pytest.raises(OSError):
        provider_session.request_status(target, "/v1/models", {"X": "y"}, timeout=1.0)
    assert clock.now == pytest.approx(1.0, abs=1e-6)
    assert endpoint.connect_timeouts[0] == pytest.approx(1.0)
    assert endpoint.handshake_timeouts[0] <= 0.6 + 1e-6
    assert endpoint.send_timeouts[0] <= 0.4 + 1e-6
    assert endpoint.recv_timeouts and endpoint.recv_timeouts[0] <= 0.3 + 1e-6


def test_health_check_is_limited_by_the_stop_deadline() -> None:
    timeouts: list[float] = []
    clock = SimpleNamespace(now=0.0)
    session = SimpleNamespace(
        deadline=SimpleNamespace(remaining=lambda: 123.0),
        plan=SimpleNamespace(options=SimpleNamespace(termination_grace_seconds=120)),
        _health_failures=0,
        _next_health=None,
        _stop_reason=None,
        instance_id="pod1",
        _elapsed=lambda: clock.now,
        _request_health=lambda timeout: timeouts.append(timeout) or (200, "HTTP 200"),
    )
    ManagedSession._check_health(session)
    assert timeouts == [pytest.approx(3.0)]


def test_a_third_health_failure_at_the_deadline_keeps_the_time_reason() -> None:
    clock = SimpleNamespace(now=0.0)

    class Deadline:
        def elapsed(self) -> float:
            return clock.now

        def remaining(self) -> float:
            return 121.0 - clock.now

    def request_health(timeout: float) -> tuple[None, str]:
        clock.now += timeout
        return None, "timed out"

    session = SimpleNamespace(
        deadline=Deadline(),
        plan=SimpleNamespace(
            options=SimpleNamespace(termination_grace_seconds=120, idle_timeout_seconds=None)
        ),
        signals=SimpleNamespace(sigterm=False, sigint=False),
        _idle_since=None,
        _stop_reason=None,
        _stop_elapsed=0.0,
        _state_lock=threading.Lock(),
        _health_failures=2,
        _next_health=None,
        instance_id="pod1",
        limit_source="max_runtime",
        _elapsed=lambda: clock.now,
        _request_health=request_health,
        _due_reason=lambda: ManagedSession._due_reason(session),
        evaluate=lambda: ManagedSession.evaluate(session),
        request_stop=lambda reason: ManagedSession.request_stop(session, reason),
    )
    ManagedSession._check_health(session)
    assert (session._health_failures, session._stop_reason) == (3, "max_runtime")


def test_poll_ready_recomputes_the_remaining_time_after_a_wait() -> None:
    class WaitClock:
        def __init__(self) -> None:
            self.now = 0.0
            self.waits: list[float] = []

        def wait(self, wake: Any, timeout: float) -> bool:
            del wake
            self.waits.append(timeout)
            self.now += timeout
            return False

    clock = WaitClock()
    requests: list[tuple[float, float]] = []

    def request_health(timeout: float) -> tuple[int, str]:
        requests.append((clock.now, timeout))
        return 503, "HTTP 503"

    session = SimpleNamespace(
        clock=clock,
        deadline=SimpleNamespace(remaining=lambda: 1000.0),
        plan=SimpleNamespace(options=SimpleNamespace(termination_grace_seconds=0.0)),
        _stop_reason=None,
        _closing=threading.Event(),
        _ready_wake=WakeSignal(),
        instance_id="pod1",
        _elapsed=lambda: clock.now,
        _request_health=request_health,
    )
    with pytest.raises(HealthCheckTimeoutError):
        ManagedSession._poll_ready(session, 12.0)
    end = 12.0
    assert requests[:-1] == [
        (pytest.approx(0.0), pytest.approx(10.0)),
        (pytest.approx(5.0), pytest.approx(7.0)),
        (pytest.approx(10.0), pytest.approx(2.0)),
    ]
    assert requests[-1][0] == pytest.approx(end)
    assert requests[-1][1] == pytest.approx(1.0)
    assert clock.now == pytest.approx(end)


def test_poll_ready_checks_once_more_when_a_pod_starts_during_the_last_wait() -> None:
    class WaitClock:
        def __init__(self) -> None:
            self.now = 0.0
            self.ready = False
            self.waits: list[float] = []

        def wait(self, wake: Any, timeout: float) -> bool:
            del wake
            self.waits.append(timeout)
            self.now += timeout
            if self.now >= 8.0 - 1e-9:
                self.ready = True
            return False

    clock = WaitClock()
    requests: list[tuple[float, float]] = []

    def request_health(timeout: float) -> tuple[int, str]:
        requests.append((clock.now, timeout))
        if clock.ready:
            return 200, "HTTP 200"
        return 503, "HTTP 503"

    session = SimpleNamespace(
        clock=clock,
        deadline=SimpleNamespace(remaining=lambda: 1000.0),
        plan=SimpleNamespace(options=SimpleNamespace(termination_grace_seconds=0.0)),
        _stop_reason=None,
        _closing=threading.Event(),
        _ready_wake=WakeSignal(),
        instance_id="pod1",
        _elapsed=lambda: clock.now,
        _request_health=request_health,
    )
    assert ManagedSession._poll_ready(session, 8.0) is None
    assert clock.waits == [pytest.approx(5.0), pytest.approx(3.0)]
    assert requests[-1][0] == pytest.approx(8.0)
    assert requests[-1][1] == pytest.approx(1.0)


def test_poll_ready_is_limited_by_the_stop_deadline() -> None:
    class WaitClock:
        def __init__(self) -> None:
            self.now = 0.0

        def wait(self, wake: Any, timeout: float) -> bool:
            del wake
            self.now += timeout
            return False

    clock = WaitClock()
    requests: list[tuple[float, float]] = []

    def request_health(timeout: float) -> tuple[int, str]:
        requests.append((clock.now, timeout))
        return 503, "HTTP 503"

    session = SimpleNamespace(
        clock=clock,
        deadline=SimpleNamespace(remaining=lambda: max(8.0 - clock.now, 0.0)),
        plan=SimpleNamespace(options=SimpleNamespace(termination_grace_seconds=0.0)),
        _stop_reason=None,
        _closing=threading.Event(),
        _ready_wake=WakeSignal(),
        instance_id="pod1",
        _elapsed=lambda: clock.now,
        _request_health=request_health,
    )
    with pytest.raises(HealthCheckTimeoutError):
        ManagedSession._poll_ready(session, 50.0)
    assert requests
    for started, timeout in requests:
        assert started + timeout <= 8.0 + 1e-9


def test_wait_ready_limits_the_startup_wait_to_the_stop_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timeouts: list[float] = []

    class ImmediateThread:
        def __init__(self, *, target: Any, name: Any = None, daemon: Any = None) -> None:
            del name, daemon
            self._target = target

        def start(self) -> None:
            self._target()

    session = SimpleNamespace(
        deadline=SimpleNamespace(remaining=lambda: 120.5),
        plan=SimpleNamespace(
            startup_timeout_seconds=300.0,
            options=SimpleNamespace(termination_grace_seconds=120.0),
        ),
        _target=None,
        _next_health=None,
        check=lambda: None,
        _poll_ready=lambda timeout: timeouts.append(timeout),
        _raise_if_stopped=lambda: None,
        wait=lambda: None,
        _elapsed=lambda: 0.0,
        note_running=lambda count: None,
        wake=WakeSignal(),
    )
    monkeypatch.setattr(provider_session, "threading", SimpleNamespace(Thread=ImmediateThread))
    ManagedSession.wait_ready(session, SimpleNamespace())
    assert timeouts == [pytest.approx(0.5)]


@pytest.mark.parametrize("shape", ["repr", "bytes", "json"])
def test_redact_hides_escaped_secret_forms(shape: str) -> None:
    secret = 'line one\n"quoted"\\key'
    escaped = {
        "repr": repr(secret),
        "bytes": repr(secret.encode("utf-8")),
        "json": json.dumps(secret),
    }[shape]
    expected = {
        "repr": "header failed: '[REDACTED]'",
        "bytes": "header failed: b'[REDACTED]'",
        "json": 'header failed: "[REDACTED]"',
    }[shape]
    assert provider_session._redact(f"header failed: {escaped}", secret) == expected


@pytest.mark.parametrize("found", [False, True], ids=["none", "one"])
def test_a_lost_response_does_not_chain_the_original_error(found: bool) -> None:
    cause = ProvisionOutcomeUnknownError("lost")
    answers = iter([("found1",)] if found else [(), (), ()])

    class Provider:
        def find_instances_by_ownership_ref(self, ownership_ref: str) -> OwnershipLookup:
            return OwnershipLookup(
                ownership_ref=ownership_ref,
                supported=True,
                account_id="account-1",
                routes=(
                    OwnershipLookupRoute(
                        name="rest", instance_ids=next(answers), ok=True, has_more=False
                    ),
                ),
            )

    adopted: list[str] = []
    session = SimpleNamespace(
        deadline=SimpleNamespace(remaining=lambda: 100.0),
        clock=SimpleNamespace(sleep=lambda _seconds: None),
        provider=Provider(),
        ownership_ref="ref",
        redact=lambda value: str(value),
        _adopt=adopted.append,
        _cleanup_error=None,
    )
    try:
        raise cause
    except ProvisionOutcomeUnknownError as raised:
        with pytest.raises(DrainExecutionError) as caught:
            ManagedSession._resolve_lost_response(session, raised)
    assert caught.value.__suppress_context__ is True
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is cause


def test_a_late_job_without_a_runner_is_not_a_candidate(
    env: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_plan_launch = drain_module.plan_launch
    added: list[int] = []

    def plan_launch(options: Any) -> Any:
        if not added:
            (job_id,) = add(
                env, target_mode="image", docker_image="i:t", workdir_in_container="/testbed"
            )
            added.append(job_id)
        return real_plan_launch(options)

    monkeypatch.setattr(drain_module, "plan_launch", plan_launch)
    outcome = drain(env)
    assert (outcome.exit_code, outcome.no_candidates, outcome.processed) == (0, True, 0)
    assert env.pods.calls == []
    assert env.warnings == [
        f"job {added[0]} is not claimed: this drain started without a runner for image jobs; "
        "it waits for the next drain"
    ]
    job = env.store.get_job(added[0])
    assert (job.status, job.attempt_count) == ("queued", 0)


def test_request_status_tries_the_next_address_when_the_first_does_not_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _FakeMonotonic()
    endpoint = _FakeEndpoint(clock)
    calls: list[tuple[str, float]] = []

    def connect(
        pinned_addrs: tuple[tuple[str, int], ...], timeout: float, *, lease: Any = None
    ) -> Any:
        del lease
        ((address, _port),) = pinned_addrs
        calls.append((address, timeout))
        if address == "192.0.2.1":
            clock.now += timeout
            raise TimeoutError("connect timed out")
        return endpoint

    _fake_request_status(monkeypatch, clock, endpoint, connect)
    target = SimpleNamespace(
        host="pod1-8000.proxy.runpod.net",
        port=443,
        allowed_ips=("192.0.2.1", "192.0.2.2"),
    )
    assert provider_session.request_status(target, "/v1/models", {"X": "y"}, timeout=10.0) == 200
    assert [address for address, _timeout in calls] == ["192.0.2.1", "192.0.2.2"]
    assert calls[0][1] <= 5.0 + 1e-9
    assert clock.now <= 10.0 + 1e-9


def test_request_status_gives_the_first_address_the_time_left_when_it_is_short(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _FakeMonotonic()
    endpoint = _FakeEndpoint(clock)
    calls: list[float] = []

    def connect(
        pinned_addrs: tuple[tuple[str, int], ...], timeout: float, *, lease: Any = None
    ) -> Any:
        del lease
        ((address, _port),) = pinned_addrs
        calls.append(timeout)
        assert address == "192.0.2.1", "the healthy first address must be used"
        if timeout < 0.75:
            clock.now += timeout
            raise TimeoutError("connect timed out")
        clock.now += 0.75
        return endpoint

    _fake_request_status(monkeypatch, clock, endpoint, connect)
    target = SimpleNamespace(
        host="pod1-8000.proxy.runpod.net",
        port=443,
        allowed_ips=("192.0.2.1", "192.0.2.2"),
    )
    assert provider_session.request_status(target, "/v1/models", {"X": "y"}, timeout=1.0) == 200
    assert calls == [pytest.approx(1.0)]
    assert clock.now <= 1.0 + 1e-9


def test_a_late_job_without_a_runner_is_warned_once_beside_a_runnable_job(
    env: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_plan_launch = drain_module.plan_launch
    jobs: dict[str, int] = {}

    def plan_launch(options: Any) -> Any:
        if not jobs:
            (jobs["repo"],) = add(env)
            (jobs["image"],) = add(
                env, target_mode="image", docker_image="i:t", workdir_in_container="/testbed"
            )
        return real_plan_launch(options)

    monkeypatch.setattr(drain_module, "plan_launch", plan_launch)
    outcome = drain(env)
    assert (outcome.exit_code, outcome.processed) == (0, 1)
    warnings = [
        message for message in env.warnings if f"job {jobs['image']} is not claimed" in message
    ]
    assert len(warnings) == 1


def test_redact_handles_an_unescapable_surrogate() -> None:
    secret = "key-" + chr(0xD800) + "-end"
    assert provider_session._redact(f"failed: {secret!r}", secret) == "failed: '[REDACTED]'"
    assert provider_session._redact(f"raw: {secret}", secret) == "raw: [REDACTED]"


def test_redact_hides_a_surrogateescape_byte_form() -> None:
    secret = "key-" + chr(0xDCFF) + "-end"
    encoded = secret.encode("utf-8", "surrogateescape")
    assert provider_session._redact(f"failed: {encoded!r}", secret) == "failed: b'[REDACTED]'"
