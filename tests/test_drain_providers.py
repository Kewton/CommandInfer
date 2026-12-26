"""``queue drain`` with a billed provider (Issue #54). No request leaves this machine.

The clock is virtual: it moves only when a test, or a sleep of the drain, moves it. Waits in
real time only bound a failure.
"""

from __future__ import annotations

import json
import os
import signal
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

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
from commandinfer.jobqueue.provider_session import DrainClock, LaunchOptions, WakeSignal
from commandinfer.jobqueue.store import SqliteQueueStore
from commandinfer.providers.base import (
    AuthenticationError,
    InstanceInfo,
    InstanceStatus,
    OwnershipLookup,
    OwnershipLookupRoute,
    ProviderError,
    ProvisionError,
    ProvisionOutcomeUnknownError,
    TerminationConfirmation,
    TerminationError,
)
from commandinfer.runners.base import AttemptOutcome, AttemptRequest
from commandinfer.runners.docker_base import AttemptInterruptedError
from test_docker_runner import PASS_PROBE
from test_drain import (
    RecordingDrainSession,
    RecordingProvider,
    configure_recording_session,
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
    """Virtual time. ``tick`` first waits until the expected threads are really waiting."""

    def __init__(self) -> None:
        self.now = 0.0
        self.utc_offset = 0.0
        self.changed = threading.Condition()
        self.waiting: dict[int, float] = {}

    def monotonic(self) -> float:
        return self.now

    def utc(self) -> datetime:
        start = datetime(2027, 1, 1, tzinfo=timezone.utc)
        return start + timedelta(seconds=self.now + self.utc_offset)

    def elapsed(self) -> float:
        return self.now + self.utc_offset

    def sleep(self, seconds: float) -> None:
        with self.changed:
            self.now += seconds
            self.changed.notify_all()

    def wait(self, wake: WakeSignal, timeout: float | None) -> bool:
        assert timeout is not None
        me = threading.get_ident()
        with self.changed:
            end = self.now + timeout
            self.waiting[me] = end
            self.changed.notify_all()
            try:
                while not wake.wait(0):
                    if self.now >= end:
                        return False
                    self.changed.wait(0.001)
                return True
            finally:
                del self.waiting[me]

    def tick(self, seconds: float, *, waiters: int) -> bool:
        with self.changed:
            ready = self.changed.wait_for(
                lambda: sum(end > self.now for end in self.waiting.values()) >= waiters, 0.5
            )
            if ready:
                self.now += seconds
                self.changed.notify_all()
            return ready

    def run_until(self, done: threading.Event, *, waiters: int, step: float = 1.0) -> None:
        """Let time pass until ``done``; ``waiters`` drain threads see every step."""
        limit = time.monotonic() + GUARD
        while not done.is_set():
            assert time.monotonic() < limit, "the drain did not stop"
            self.tick(step, waiters=waiters)


class FakePods:
    """A provider with at most one pod, which bills until ``terminate``."""

    name = "runpod"

    def __init__(self, clock: FakeClock, **options: Any) -> None:
        self.clock = clock
        self.gpu_type = GPU
        self.actual_rate: float | None = None
        self.url: str | None = None
        self.on_provision: Callable[[], None] = lambda: None
        self.on_ready: Callable[[int], None] = lambda timeout: None
        self.on_terminate: Callable[[], None] = lambda: None
        self.lookups: list[Any] = []
        self.account_id: str | None = "account-1"
        # Confirmations that answer "still there" before the true answer.
        self.unconfirmed = 0
        self.__dict__.update(options)
        self.calls: list[str] = []
        self.provisions: list[dict[str, Any]] = []
        self.alive: set[str] = set()
        self.confirmed = threading.Event()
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

    def wait_until_ready(self, instance_id: str, timeout: int = 180) -> str:
        self.calls.append("health" if timeout == 0 else "ready")
        self.on_ready(timeout)
        return "https://pod1-8000.proxy.runpod.net"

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
    monkeypatch.setattr(drain_module, "WORKER_STOP_TIMEOUT_SECONDS", 0.2)
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    monkeypatch.delenv("RUNPOD_VOLUME_ID", raising=False)
    paths = resolve_queue_paths(tmp_path / "queue.db")
    clock = FakeClock()
    with SqliteQueueStore(paths.db_path) as store:
        yield SimpleNamespace(
            paths=paths,
            store=store,
            clock=clock,
            pods=FakePods(clock),
            config=str(config),
            config_dir=isolate_commandinfer_config_dir,
            warnings=[],
        )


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


def blocked(env: Any, *, before: Callable[[], None] = lambda: None) -> CallbackRunner:
    """A runner whose attempt lasts, in virtual time, until the drain tells it to stop."""

    def body(request: AttemptRequest) -> AttemptOutcome:
        before()
        env.clock.run_until(runner.stop_requested, waiters=2)
        raise AttemptInterruptedError("cut")

    runner = CallbackRunner(body)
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


def test_the_real_provider_class_works_with_the_drain(env: Any) -> None:
    add(env)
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
    outcome = drain(env)
    assert (outcome.exit_code, outcome.processed) == (0, 1)
    assert api.calls == ["rest_list", "gql_list", "create", "models", "terminate", "gql_pod"]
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
        (None, ()),
        (None, (ADDRESS, "10.0.0.1")),
    ],
)
def test_a_wrong_destination_claims_nothing(
    env: Any, monkeypatch: pytest.MonkeyPatch, url: str | None, addresses: tuple[str, ...]
) -> None:
    (job_id,) = add(env)
    env.pods.url = url
    monkeypatch.setattr(drain_module, "_resolve_host_addresses", lambda host, port: addresses)
    with pytest.raises(DrainExecutionError, match="does not match destination"):
        drain(env)
    # Not even the readiness check, which sends the key, is made.
    assert env.pods.calls == ["lookup", "provision", "terminate", "confirm"]
    assert_gone(env, 3600)
    assert env.store.get_job(job_id).attempt_count == 0


def test_a_slow_start_ends_before_the_deadline(env: Any) -> None:
    add(env)
    timeouts: list[int] = []

    def never(timeout: int) -> None:
        timeouts.append(timeout)
        env.clock.run_until(env.pods.confirmed, waiters=1)

    env.pods.on_ready = never
    outcome = drain(env, options={"max_runtime_seconds": 400, "startup_timeout_seconds": 5000})
    assert (outcome.exit_code, outcome.stop_reason, outcome.claimed) == (1, "max_runtime", 0)
    assert timeouts == [280]  # the limit minus the grace
    assert_gone(env, 400)
    assert last_row(env).status == "stopped"


def test_a_failed_start_terminates_the_instance(env: Any) -> None:
    add(env)

    def fail(timeout: int) -> None:
        raise AuthenticationError(f"refused {POD_KEY}")

    env.pods.on_ready = fail
    with pytest.raises(DrainExecutionError, match=r"refused \[REDACTED\]"):
        drain(env)
    assert_gone(env, 3600)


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
        assert env.clock.tick(0, waiters=2)
        env.clock.utc_offset = 3450.0  # the monotonic clock stood still

    outcome = drain(env, blocked(env, before=sleep))
    assert outcome.stop_reason == "max_runtime"
    assert env.clock.now < 60
    assert_gone(env, 3600)


def test_after_a_sleep_past_the_deadline_termination_is_still_repeated(env: Any) -> None:
    add(env)
    env.pods.unconfirmed = 1

    def sleep() -> None:
        assert env.clock.tick(0, waiters=2)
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

    def health(timeout: int) -> None:
        if timeout == 0:
            checks.append(1)
            if len(checks) % (broken + 1):
                raise ProviderError("HTTP 502")

    env.pods.on_ready = health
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
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    number: int,
    code: int,
    place: str,
) -> None:
    (job_id,) = add(env)
    monkeypatch.setattr(provider_session, "DrainClock", lambda: env.clock)

    def press() -> None:
        signal.pthread_kill(threading.main_thread().ident, number)

    def on_ready(timeout: int) -> None:
        press()
        assert env.pods.confirmed.wait(GUARD)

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


def test_a_docker_cleanup_that_never_ends_does_not_delay_termination(env: Any) -> None:
    (job_id,) = add(env)
    release = threading.Event()
    noted = threading.Event()
    gone_first: list[bool] = []

    def body(request: AttemptRequest) -> AttemptOutcome:
        try:
            env.clock.run_until(runner.stop_requested, waiters=2)
        finally:
            # The cleanup of the container hangs; time stands still, so the watchdog rests.
            gone_first.append(env.pods.confirmed.wait(5))
            noted.set()
            release.wait(GUARD)
        raise AttemptInterruptedError("cut")

    runner = CallbackRunner(body)
    try:
        outcome = drain(env, runner, options={"max_runtime_seconds": 600})
        assert noted.wait(GUARD)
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

    runner = CallbackRunner(body)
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
    assert rc("--cloud-type", "COMMUNITY", "--volume-id", "v1") == 2
    assert rc("--destination-id", "local-inference") == 2
    monkeypatch.setenv("RUNPOD_API_KEY", "same-key")
    monkeypatch.setenv("VLLM_API_KEY", "same-key")
    assert rc() == 2
    assert "same-key" not in capsys.readouterr().err
    assert built == []


def test_limits_only_warn_for_the_endpoint_provider(
    env: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    add_jobs(env.store, 1)
    rc = cmd_queue(
        ["drain", "--db", str(env.paths.db_path), "--provider", "endpoint"]
        + ["--endpoint-url", "http://127.0.0.1:8000", "--served-model-name", "m"]
        + ["--max-budget-usd", "0.01"],
        runner_factory=lambda mode: CallbackRunner(success),
        provider_factory=RecordingProvider,
    )
    assert rc == 0
    assert "--max-budget-usd is ignored" in capsys.readouterr().err
    assert (last_row(env).resource_status, last_row(env).deadline_at) == ("none", None)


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
