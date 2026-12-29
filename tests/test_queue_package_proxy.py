"""The package-registry relay in Harbor attempts and in ``queue drain`` (Issue #147).

The relay is the real one in a thread of this process, with a loopback server in place of every
registry.  Docker and Harbor are the fakes of ``test_harbor_runner``.
"""

from __future__ import annotations

import json
import socket
import sys
import threading
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import test_harbor
from commandinfer import package_proxy as pp
from commandinfer.jobqueue import drain as drain_module
from commandinfer.jobqueue import policy, provider_session
from commandinfer.jobqueue.cli import cmd_queue
from commandinfer.jobqueue.drain import DrainExecutionError
from commandinfer.jobqueue.store import PolicyViolationError, SqliteQueueStore, utc_now
from commandinfer.runners import RunnerUnavailableError, docker_base
from commandinfer.runners import harbor as harbor_module
from commandinfer.runners.base import RunnerExecutionError
from commandinfer.runners.docker_base import (
    DockerIsolationConfig,
    PackageProxySession,
    _DockerResult,
)
from commandinfer.runners.harbor import HarborRunner
from commandinfer.runners.image import ImageRunner
from commandinfer.runners.local_repo import LocalRepoRunner
from test_docker_runner import DIGEST_A
from test_drain import RecordingDrainSession
from test_drain_providers import _signals  # noqa: F401  (autouse)
from test_drain_providers import env as billed  # noqa: F401  (fixture)
from test_drain_concurrency import success
from test_harbor_runner import IMAGE, RAW_TOKEN, SECRETS, Env, leave_behind
from test_harbor_runner import env as fake  # noqa: F401  (fixture)
from test_package_proxy import FakeRegistry, Relay, registry  # noqa: F401  (fixture)
from test_queue_harbor import HARBOR, Bench, during_first_attempt, proxy_container
from test_queue_harbor import bench as harbor  # noqa: F401  (fixture)

DEB_URL = "http://deb.debian.org/debian/pool/main/d/demo/demo_1%2b2%7e1_all.deb"
SETTING = {"policy": "package-registries", "list_version": 1}
TAG = "terminal-bench:agent-network=package-registries@1"
SELECTED = {**HARBOR, "agent_network": SETTING}

# Asks the relay for one allowed file and one refused address, as apt or curl would.
FETCH = f"""
import http.client, os
host = os.environ["http_proxy"].removeprefix("http://")
for url in ({DEB_URL!r}, "http://user:pw@example.com/secret?token=1"):
    connection = http.client.HTTPConnection(host, timeout=10)
    connection.request("GET", url)
    response = connection.getresponse()
    print(response.status)
    response.read()
    connection.close()
"""
AGENT = f"\"{sys.executable}\" -c '{FETCH.replace(chr(39), chr(34))}'"


class LocalSession(PackageProxySession):
    """The session of the product, whose container is a relay in this process."""

    created: list[LocalSession] = []
    upstream: FakeRegistry
    records_path: Path
    refuse: tuple[str, ...] = ()
    on_stop: Callable[[], None] = staticmethod(lambda: None)

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.relay: Relay | None = None
        self.networks: set[str] = set()
        type(self).created.append(self)

    def start(self) -> None:
        self._note("start")
        # The drain and the fakes use timeouts that are too short for a real relay.
        self.config = replace(self.config, register_timeout_s=5.0, stats_timeout_s=5.0)
        self._base = Path(self.records_path.parent) / f"relay-{len(self.created)}"
        self.relay = Relay(self._base, self.upstream)
        self._name, self._started = "ci-package-test", True

    def _note(self, action: str) -> None:
        with self.records_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"kind": "step", "name": f"package-{action}"}) + "\n")

    def environment(self, inference_url: str) -> dict[str, str]:
        assert self.relay is not None
        relay = f"127.0.0.1:{self.relay.port}"
        return {
            name: value.replace(f"{self.alias}:{pp.DEFAULT_PACKAGE_PROXY_PORT}", relay)
            for name, value in super().environment(inference_url).items()
        }

    def register_attempt(self, **who: Any) -> None:
        self._note("register")
        super().register_attempt(**who)

    def close_attempt(self, **who: Any) -> Any:
        self._note("revoke")
        if "revoke" in self.refuse:
            raise RunnerExecutionError("the package proxy did not confirm the revocation")
        return super().close_attempt(**who)

    def _docker(self, *args: str, timeout: float | None = None) -> _DockerResult:
        action = args[1] if args[0] == "network" else args[0]
        if args[:2] == ("network", "rm"):
            return super()._docker(*args, timeout=timeout)
        self._note(action)
        if action in self.refuse:
            return _DockerResult(1, stderr="daemon refused")
        if action == "connect":
            self.networks.add(args[-2])
        elif action == "disconnect":
            self.networks.discard(args[-2])
        elif action == "rm":
            type(self).on_stop()
            self.networks.clear()
            self.close_relay()
        return _DockerResult(0)

    def close_relay(self) -> None:
        if self.relay is not None:
            self.relay.close()
            self.relay = None


@pytest.fixture
def local(
    fake: Env,  # noqa: F811
    registry: FakeRegistry,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[type[LocalSession]]:
    monkeypatch.setattr(pp, "POLL_SECONDS", 0.02)
    monkeypatch.setattr(LocalSession, "created", [])
    monkeypatch.setattr(LocalSession, "upstream", registry, raising=False)
    monkeypatch.setattr(LocalSession, "records_path", fake.here / "records.jsonl", raising=False)
    # The agent of the fake Docker runs on this host.
    monkeypatch.setattr(harbor_module, "_container_ip", lambda *_args, **_kwargs: "127.0.0.1")
    yield LocalSession
    for session in LocalSession.created:
        session.close_relay()


def fail_at(monkeypatch: pytest.MonkeyPatch, *steps: str) -> None:
    monkeypatch.setattr(LocalSession, "refuse", steps)


# One attempt


class Attempts:
    """The runner of ``test_harbor_runner`` with a started relay."""

    def __init__(self, env: Env, version: str) -> None:
        self.env, self.version = env, version
        config = DockerIsolationConfig(docker_bin=str(env.here / "fake-docker"))
        self.session = LocalSession(proxy_image="proxy", config=config)
        self.session.start()
        executor: Any = env.runner.executor
        executor._package = self.session
        if version != "2.1":
            compose = test_harbor.SHARED if version == "4.1-shared" else test_harbor.COMPOSE
            test_harbor.separate_task(env.task, compose)
            env.docker(images=test_harbor.ALL_IMAGES)
            env.set(network="public", collect=["api"])

    def options(self) -> dict[str, Any]:
        info = HARBOR if self.version == "2.1" else test_harbor.options()["harbor"]
        return {"harbor": {**info, "agent_network": SETTING}}

    def run(self, script: str = AGENT, **overrides: Any) -> Any:
        fields = {
            "options": self.options(),
            "data_policy": "cloud_allowed",
            "tags_json": json.dumps([TAG]),
            **overrides,
        }
        return self.env.run(script, **fields)

    def fail(self, script: str = AGENT, **overrides: Any) -> str:
        """Run an attempt that ends with an exception, as one before the grading does."""
        with pytest.raises((RunnerExecutionError, docker_base.AttemptInterruptedError)) as failed:
            self.run(script, **overrides)
        return str(failed.value)

    def steps(self) -> list[str]:
        return [step for step in self.env.steps() if step != "package-start"]

    def assert_gone(self) -> None:
        """No attempt is known to the relay, and nothing of Docker is left."""
        assert pp.read_attempt_table(self.session.control_dir).entries == ()
        assert self.session.networks == set() and not self.session._kept_networks
        state = self.env.state()
        assert (state["containers"], state["networks"]) == ({}, {})


@pytest.fixture
def attempts(fake: Env, local: type[LocalSession]) -> Attempts:  # noqa: F811
    return Attempts(fake, "2.1")


@pytest.mark.parametrize("version", ["2.1", "4.1-shared"])
def test_the_relay_is_open_only_while_the_agent_runs(
    fake: Env,  # noqa: F811
    local: type[LocalSession],
    monkeypatch: pytest.MonkeyPatch,
    version: str,
) -> None:
    attempts = Attempts(fake, version)
    asked: list[str] = []

    def address(_docker: str, container: str, _network: str, **_kwargs: Any) -> str:
        for item in fake.state()["containers"].values():
            if container in (item["Id"], item["Name"]):
                asked.append(item["Config"]["Labels"]["com.docker.compose.service"])
        return "127.0.0.1"

    monkeypatch.setattr(harbor_module, "_container_ip", address)
    outcome = attempts.run(
        extra_env_json=json.dumps({"PIP_INDEX_URL": "http://elsewhere.example/simple"})
    )

    assert outcome.last_error is None, outcome.last_error
    steps = attempts.steps()
    for earlier, later in (
        ("connect_attempt_network", "package-connect"),
        ("package-connect", "package-register"),
        ("package-register", "agent"),
        ("agent", "stop-agent"),
        ("stop-agent", "package-revoke"),
        ("package-revoke", "package-disconnect"),
        ("package-disconnect", "disconnect_attempt_network"),
        ("disconnect_attempt_network", "grade"),
    ):
        assert steps.index(earlier) < steps.index(later), (earlier, later, steps)
    # With a shared network the relay sees the address of the other service.
    assert asked == ["api" if version == "4.1-shared" else "main"]
    env = fake.step("agent")["env"]
    assert env["PIP_INDEX_URL"].startswith("http://127.0.0.1:")
    assert "ci-vllm-proxy" in env["no_proxy"].split(",")

    facts = fake.facts()
    assert (facts["outcome"], facts["isolated"]) == ("correct", False)
    network = facts["agent_network"]
    assert {name: network[name] for name in SETTING} == SETTING
    assert (network["requests"], network["allowed"], network["refused"]) == (2, 1, 1)
    assert (network["cut"], network["failed"], sum(network["reasons"].values())) == (0, 0, 1)
    assert fake.metadata()["harbor"]["agent_network"] == network
    lines = [json.loads(line) for line in fake.artifact("package_requests.jsonl").splitlines()]
    assert [line["outcome"] for line in lines] == ["allowed", "refused"]
    assert lines[0]["url"] == DEB_URL and len(lines[0]["sha256"]) == 64
    text = fake.artifact("package_requests.jsonl")
    assert not [value for value in (*SECRETS.values(), RAW_TOKEN, "user:pw") if value in text]
    attempts.assert_gone()


@pytest.mark.parametrize(("broken", "version"), [("revoke", "2.1"), ("disconnect", "4.1")])
def test_what_is_not_confirmed_is_not_graded(
    fake: Env,  # noqa: F811
    local: type[LocalSession],
    monkeypatch: pytest.MonkeyPatch,
    broken: str,
    version: str,
) -> None:
    attempts = Attempts(fake, version)
    fail_at(monkeypatch, broken)
    if broken == "revoke":
        attempts.fail()
    else:
        attempts.run()
    steps = attempts.steps()
    assert "agent" in steps and not {"grade", "collect", "tests-arrive"} & set(steps)
    facts = fake.facts()
    assert facts["outcome"] in ("failed", "scoring_failed") and "reward" not in facts
    assert facts["cleanup_confirmed"] is False
    # The other proxy left all the same, and its token is revoked.
    assert "disconnect_attempt_network" in steps and "revoke_token" in steps
    # The address may still be known: its network goes only after the relay.
    assert fake.state()["containers"] == {}
    (network,) = fake.state()["networks"]
    assert attempts.session.keeps_network(network)
    fail_at(monkeypatch)
    assert attempts.session.stop() == {
        "container_removed": True,
        "networks_removed": True,
        "dirs_removed": True,
    }
    assert fake.state()["networks"] == {}


def test_the_relay_is_revoked_when_the_inference_proxy_cannot_be_disconnected(
    attempts: Attempts,
) -> None:
    attempts.env.session.disconnect_ok = False
    attempts.run()
    assert "grade" not in attempts.steps()
    assert attempts.env.facts()["cleanup_confirmed"] is False
    assert pp.read_attempt_table(attempts.session.control_dir).entries == ()
    assert attempts.session.networks == set()


@pytest.mark.parametrize("cause", ["agent", "register", "connect", "timeout", "stop"])
def test_every_way_out_revokes_before_the_container_goes(
    attempts: Attempts, monkeypatch: pytest.MonkeyPatch, cause: str
) -> None:
    env = attempts.env
    executor: Any = env.runner.executor
    present: list[bool] = []
    original = PackageProxySession.close_attempt

    def close(self: Any, **who: Any) -> Any:
        present.append(bool(env.state()["containers"]))
        return original(self, **who)

    monkeypatch.setattr(PackageProxySession, "close_attempt", close)
    script, fields = "true", {}
    if cause == "agent":
        env.docker(agent_exit=126)
    elif cause == "register":
        # The relay never loads the table.
        monkeypatch.setattr(pp, "wait_for_attempt_registered", _never)
    elif cause == "connect":
        fail_at(monkeypatch, "connect")
    elif cause == "timeout":
        script, fields = "sleep 30", {"timeout_seconds": 1}
    else:
        script = "sleep 30"
        original_exec = executor._exec_agent

        def exec_agent(*args: Any, **kwargs: Any) -> Any:
            timer = threading.Timer(0.3, executor.request_stop)
            timer.start()
            try:
                return original_exec(*args, **kwargs)
            finally:
                timer.join()

        monkeypatch.setattr(executor, "_exec_agent", exec_agent)
    if cause == "timeout":
        attempts.run(script, **fields)
    else:
        attempts.fail(script, **fields)
    graded = "grade" in attempts.steps()
    # Only a timeout is graded, as without the relay.
    assert graded is (cause == "timeout")
    assert ("agent" in attempts.steps()) is (cause not in ("register", "connect"))
    assert present == ([] if cause == "connect" else [True])
    attempts.assert_gone()


def _never(*_args: Any, **_kwargs: Any) -> None:
    raise TimeoutError("not loaded")


def test_an_attempt_that_does_not_ask_for_it_does_not_meet_the_relay(attempts: Attempts) -> None:
    attempts.env.run("true")
    assert not [step for step in attempts.steps() if step.startswith("package-")]
    facts = attempts.env.facts()
    assert facts["isolated"] is True and "agent_network" not in facts
    assert "http_proxy" not in attempts.env.step("agent")["env"]
    assert "package_proxy_container" not in attempts.env.metadata()
    folder = attempts.env.paths.jobs_dir / "1" / "attempt-1"
    assert not (folder / "package_requests.jsonl").exists()


def test_a_service_cannot_take_the_name_of_the_relay(
    fake: Env,  # noqa: F811
    local: type[LocalSession],
) -> None:
    attempts = Attempts(fake, "4.1")
    compose = test_harbor.SHARED.replace("  db:", f"  {pp.DEFAULT_PACKAGE_PROXY_ALIAS}:")
    test_harbor.separate_task(fake.task, compose)
    services = {"api": test_harbor.API, pp.DEFAULT_PACKAGE_PROXY_ALIAS: test_harbor.DB}
    options = test_harbor.options(services)
    options["harbor"]["agent_network"] = SETTING
    assert "name of the proxy" in attempts.fail(options=options)
    assert "agent" not in attempts.steps()
    assert fake.facts()["outcome"] == "failed"
    attempts.assert_gone()


# What a job may say


def test_no_setting_and_no_tag_is_the_default() -> None:
    options = {"harbor": HARBOR, "extra_args": ["--offline"]}
    for values in ({}, {"harness_options": options, "tags": ["x"]}):
        fields = {"harness_options": None, "tags": None, **values}
        assert not policy.check_agent_network(
            target_mode="container", data_policy="local_only", **fields
        )


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"target_mode": "repo"}, "only for container"),
        ({"target_mode": "image"}, "only for container"),
        ({"data_policy": "local_only"}, "cloud_allowed"),
        ({"tags": []}, "must be given together"),
        ({"tags": [TAG, TAG]}, "must be given together"),
        ({"tags": [TAG.replace("@1", "@2")]}, "must be given together"),
        ({"network": None}, "must be given together"),
        ({"network": {**SETTING, "list_version": 2}}, "must be {"),
        ({"network": {**SETTING, "list_version": True}}, "must be {"),
        ({"network": {**SETTING, "hosts": ["x"]}}, "must be {"),
        ({"network": "package-registries"}, "must be {"),
        ({"extra": ["--offline"]}, "--offline"),
        ({"extra": ["-v", "--offline=true"]}, "--offline"),
        ({"extra": "--offline"}, "--offline"),
    ],
)
def test_every_entry_refuses_another_form(
    fake: Env,  # noqa: F811
    changes: dict[str, Any],
    message: str,
) -> None:
    network = changes.get("network", SETTING)
    harbor_options = {**HARBOR, **({} if network is None else {"agent_network": network})}
    options = {"command": ["true"], "harbor": harbor_options}
    options |= {"extra_args": changes["extra"]} if "extra" in changes else {}
    fields = {
        "target_mode": changes.get("target_mode", "container"),
        "data_policy": changes.get("data_policy", "cloud_allowed"),
    }
    tags = changes.get("tags", [TAG])
    with pytest.raises(PolicyViolationError) as refused:
        policy.check_agent_network(harness_options=options, tags=tags, **fields)
    assert message in str(refused.value)
    if fields["target_mode"] == "container":
        job = fake.job(options=options, tags_json=json.dumps(tags), **fields)
        with pytest.raises(RunnerUnavailableError) as unavailable:
            HarborRunner.check_job(job)
        assert message in str(unavailable.value)


@pytest.mark.parametrize("form", ["setting", "tag"])
def test_the_other_runners_refuse_the_setting(monkeypatch: pytest.MonkeyPatch, form: str) -> None:
    job = SimpleNamespace(
        target_mode="image",
        data_policy="cloud_allowed",
        harness_options_json=json.dumps({"harbor": SELECTED} if form == "setting" else {}),
        tags_json=json.dumps([TAG] if form == "tag" else []),
        docker_image="image:tag",
        image_digest=DIGEST_A,
        base_sha="a" * 40,
        workdir_in_container="/work",
        docker_platform="linux/amd64",
        isolation_policy="strict",
        repo_path=None,
        target_container=None,
    )
    with pytest.raises(RunnerUnavailableError, match="only for container jobs"):
        ImageRunner.check_job(job)
    job.target_mode, job.repo_path = "repo", "/nonexistent"
    assert "only for container jobs" in str(drain_module._job_refusal(job, None))
    runner = LocalRepoRunner()
    monkeypatch.setattr(runner, "_require_executor", lambda: None)
    request: Any = SimpleNamespace(job=job, attempt=SimpleNamespace(attempt_no=1), paths=None)
    with pytest.raises(RunnerUnavailableError, match="only for container jobs"):
        runner.prepare(request)


@pytest.mark.parametrize("good", [True, False])
def test_add_and_import_check_the_setting(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], good: bool
) -> None:
    db = ["--db", str(tmp_path / "queue.db")]
    add = ["add", *db, "--container", "/tasks/a", "--prompt", "p"]
    add += ["--data-policy", "cloud_allowed", "--harness-option", f"harbor={json.dumps(SELECTED)}"]
    line: dict[str, Any] = {"container": "/tasks/a", "prompt": "p"}
    line["harness_options"] = {"harbor": SELECTED}
    if good:
        add += ["--tag", TAG]
        line["tags"] = [TAG]
    lines = tmp_path / "jobs.jsonl"
    lines.write_text(json.dumps(line), encoding="utf-8")
    for command in (add, ["import", *db, "--data-policy", "cloud_allowed", str(lines)]):
        code = cmd_queue(command)
        error = capsys.readouterr().err
        assert code == (0 if good else 2), error
        assert good or "must be given together" in error
    if good:
        with SqliteQueueStore(tmp_path / "queue.db") as store:
            assert len(store.list_jobs()) == 2


# The container of the relay


def test_the_container_is_hardened_and_holds_no_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[list[str], dict[str, str]]] = []

    def docker(command: list[str], *, env: Any, timeout: float) -> _DockerResult:
        calls.append((command[1:], dict(env)))
        return _DockerResult(0)

    for name, value in SECRETS.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(docker_base, "_run_docker_text", docker)
    monkeypatch.setattr(docker_base.vllm_proxy, "_wait_for_proxy_ready", lambda *a, **k: None)
    session = PackageProxySession(
        proxy_image=DIGEST_A,
        batch_id="mark",
        max_attempts=3,
        extra_secret_envs=("MY_PROVIDER_CODE", "OPENAI_API_KEY"),
    )
    session.start()
    base = session.control_dir.parent
    try:
        create, start = (command for command, _env in calls)
        limits = pp.container_limits(3)
        for expected in (
            ["create", "--pull=never"],
            ["--cap-drop=ALL", "--read-only", "--security-opt", "no-new-privileges:true"],
            ["--label", "commandinfer.batch_id=mark"],
            ["--label", "commandinfer.role=package-proxy"],
            ["--memory", f"{limits['memory_mb']}m"],
            ["--pids-limit", str(limits["pids_limit"])],
            ["--max-attempts", "3"],
        ):
            size = len(expected)
            assert expected in [create[i : i + size] for i in range(len(create))], expected
        assert start == ["start", session.proxy_container_name]
        assert not {"-p", "--publish", "--env-file", "--privileged"} & set(create)
        mounts = [create[i + 1] for i, part in enumerate(create) if part == "-v"]
        assert [mount.rsplit(":", 1)[1] for mount in mounts] == ["ro", "rw", "ro", "ro"]
        shown = json.dumps([command for command, _env in calls]) + "".join(
            path.read_text(encoding="utf-8") for path in base.rglob("*") if path.is_file()
        )
        for value in SECRETS.values():
            assert value not in shown
        for _command, env in calls:
            assert not set(SECRETS) & set(env)
        # No key is needed to talk to the relay either.
        given = session.environment("http://ci-vllm-proxy:8080/v1")
        assert not [name for name in given if "KEY" in name or "TOKEN" in name]
        session.keep_network("net-1")
    finally:
        result = session.stop()
    assert all(result.values()) and not base.exists()
    assert [command[:2] for command, _env in calls[2:]] == [
        ["stop", "--time"],
        ["rm", "-f"],
        ["network", "rm"],
    ]


# The drain


class Queue:
    def __init__(self, bench: Bench) -> None:
        self.bench = bench

    def fields(self, **fields: Any) -> dict[str, Any]:
        options = {"command": ["sh", "-c", AGENT], "harbor": SELECTED}
        return {"harness_options_json": options, "tags_json": [TAG], **fields}

    def add(self, store: Any = None, **fields: Any) -> int:
        return self.bench.add(store, **self.fields(**fields))


@pytest.fixture
def queue(
    harbor: Bench,  # noqa: F811
    local: type[LocalSession],
    monkeypatch: pytest.MonkeyPatch,
) -> Queue:
    monkeypatch.setattr(drain_module, "PackageProxySession", LocalSession)
    return Queue(harbor)


def test_a_drain_shares_one_relay_and_stops_it_after_the_pod(
    queue: Queue, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    bench = queue.bench
    selected, plain = queue.add(), bench.add()
    alive: list[Any] = []

    def stopped() -> None:
        alive.append((set(bench.billed.pods.alive), RecordingDrainSession.created[0].stopped))

    monkeypatch.setattr(LocalSession, "on_stop", staticmethod(stopped))
    outcome = bench.drain()
    assert (outcome.exit_code, outcome.processed) == (0, 2), bench.warnings
    (session,) = LocalSession.created
    assert session.batch_id == drain_module._proxy_mark(bench.billed.paths)
    assert session.proxy_image == RecordingDrainSession.created[0].init_kwargs["proxy_image"]
    assert session.max_attempts == 1
    # The pod, then the inference proxy, then the relay.
    assert alive == [(set(), True)]
    metadata = json.loads(bench.store.get_attempt(selected, 1).runner_metadata_json)
    assert metadata["package_proxy_container"] == "ci-package-test"
    assert metadata["harbor"]["agent_network"]["requests"] == 2
    assert metadata["harbor"]["isolated"] is False
    metadata = json.loads(bench.store.get_attempt(plain, 1).runner_metadata_json)
    assert "package_proxy_container" not in metadata and metadata["harbor"]["isolated"] is True
    state = bench.fake.state()
    assert (state["containers"], state["networks"]) == ({}, {})


def test_a_drain_without_such_a_job_starts_no_relay_and_leaves_a_late_one(
    queue: Queue, monkeypatch: pytest.MonkeyPatch
) -> None:
    bench = queue.bench

    def add_late() -> None:
        with SqliteQueueStore(bench.store.db_path) as other:
            queue.add(other, priority=9)

    during_first_attempt(monkeypatch, add_late)
    bench.add()
    outcome = bench.drain()
    assert (outcome.exit_code, outcome.processed) == (0, 1)
    assert LocalSession.created == []
    late = bench.job(2)
    assert (late.status, late.attempt_count, late.image_digest) == ("queued", 0, None)
    (warning,) = bench.warnings
    assert "job 2 is not claimed" in warning and "this drain cannot run it" in warning


def test_the_relay_stops_although_a_ctrl_c_cuts_the_stop_of_the_inference_proxy(
    queue: Queue, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = RecordingDrainSession.stop

    def stop(self: Any) -> Any:
        if not self.stopped:
            original(self)
            raise KeyboardInterrupt
        return original(self)

    monkeypatch.setattr(RecordingDrainSession, "stop", stop)
    queue.add()
    with pytest.raises(KeyboardInterrupt):
        queue.bench.drain()
    (session,) = LocalSession.created
    assert session.relay is None and session._base is None
    assert queue.bench.billed.pods.alive == set()


def test_both_proxies_stop_after_the_pod_when_the_provider_release_hits_the_limit(
    queue: Queue, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    queue.bench.billed.pods.on_terminate = lambda: events.append("pod")

    def cut(self: HarborRunner, request: Any) -> Any:
        raise KeyboardInterrupt

    monkeypatch.setattr(HarborRunner, "run_attempt", cut)
    proxy_stop = RecordingDrainSession.stop

    def stop_proxy(self: Any) -> Any:
        events.append("proxy")
        return proxy_stop(self)

    monkeypatch.setattr(RecordingDrainSession, "stop", stop_proxy)
    relay_stop = LocalSession.stop

    def stop_relay(self: LocalSession) -> Any:
        events.append("relay")
        return relay_stop(self)

    monkeypatch.setattr(LocalSession, "stop", stop_relay)
    limit = 3
    monkeypatch.setattr(drain_module, "MAX_INTERRUPTED_STEP_RUNS", limit)
    real_close = provider_session.ManagedSession.close
    calls = 0

    def close(self: Any) -> None:
        nonlocal calls
        calls += 1
        if calls <= limit + 1:
            raise KeyboardInterrupt
        real_close(self)

    monkeypatch.setattr(provider_session.ManagedSession, "close", close)
    queue.add()
    with pytest.raises(KeyboardInterrupt):
        queue.bench.drain()
    assert events == ["pod", "proxy", "relay"]


@pytest.mark.parametrize(
    "error", [RunnerUnavailableError("the package proxy"), KeyboardInterrupt()]
)
def test_a_relay_that_does_not_start_ends_the_pod_before_it_is_stopped(
    queue: Queue, monkeypatch: pytest.MonkeyPatch, error: BaseException
) -> None:
    alive: list[set[str]] = []

    def start(self: LocalSession) -> None:
        assert queue.bench.billed.pods.alive
        self._name = "ci-package-test"
        raise error

    monkeypatch.setattr(LocalSession, "start", start)
    monkeypatch.setattr(
        LocalSession,
        "on_stop",
        staticmethod(lambda: alive.append(set(queue.bench.billed.pods.alive))),
    )
    job_id = queue.add()
    with pytest.raises(type(error)):
        queue.bench.drain()
    assert alive == [set()]
    assert (queue.bench.job(job_id).attempt_count, queue.bench.billed.pods.alive) == (0, set())
    assert RecordingDrainSession.created[0].stopped


def test_a_relay_that_dies_fails_the_attempts_that_need_it(
    queue: Queue, monkeypatch: pytest.MonkeyPatch
) -> None:
    during_first_attempt(monkeypatch, lambda: LocalSession.created[0].close_relay())
    original = LocalSession.start

    def start(self: LocalSession) -> None:
        original(self)
        self.config = replace(self.config, register_timeout_s=0.2, stats_timeout_s=0.2)
        port = self.relay.port if self.relay else 0
        values = PackageProxySession.environment(self, "http://ci-vllm-proxy:8080/v1")
        self.environment = lambda _url: {**values, "http_proxy": f"http://127.0.0.1:{port}"}  # type: ignore[method-assign]

    monkeypatch.setattr(LocalSession, "start", start)
    job_id = queue.add(max_attempts=1)
    outcome = queue.bench.drain()
    assert (outcome.failed, queue.bench.job(job_id).status) == (1, "failed")
    assert "agent" not in queue.bench.fake.steps() and "grade" not in queue.bench.fake.steps()
    assert queue.bench.billed.pods.alive == set()
    assert queue.bench.fake.state()["networks"] == {}


# What a killed drain left


def leave_a_pod(queue: Queue) -> None:
    queue.bench.store.record_drain_run(
        status="running",
        resource_status="active",
        ownership_ref="old-ref",
        provider_instance_id="oldpod",
    )


def killed(queue: Queue, **fail: Any) -> int:
    """An attempt of a killed drain whose two proxies are still in its network."""
    bench = queue.bench
    job_id = queue.add(image_digest=DIGEST_A)
    dead = bench.store.record_drain_run(
        status="running", resource_status="none", started_at=utc_now()
    )
    bench.store.claim_next_job(drain_id=dead, policy_checker=lambda job: (True, ("runpod-cloud",)))
    metadata = {
        **leave_behind(bench.fake),
        "host": socket.gethostname(),
        "pid": 999999,
        "start_time": "Mon Jan  1 00:00:00 2026",
        "proxy_container": "proxy-1",
        "package_proxy_container": "proxy-2",
    }
    bench.store.update_attempt_runtime(
        job_id, 1, runner_metadata_json=metadata, container_owned=True
    )
    state = bench.fake.state()
    mark = drain_module._proxy_mark(bench.billed.paths)
    for name in ("proxy-1", "proxy-2"):
        state["containers"][name] = proxy_container(name, mark)
        state["containers"][name]["NetworkSettings"]["Networks"] = {"attempt-net": {}}
    bench.fake.docker(**state, **fail)
    return job_id


def test_the_next_drain_removes_both_proxies_and_the_attempt(queue: Queue) -> None:
    job_id = killed(queue)
    outcome = queue.bench.drain(reconcile_policy="requeue")
    left = queue.bench.fake.state()
    assert (set(left["containers"]), set(left["networks"])) == ({"foreign"}, {"f-net"})
    assert (outcome.processed, queue.bench.job(job_id).status) == (1, "review_ready")
    assert queue.bench.warnings == []


@pytest.mark.parametrize("error", [None, OSError("no docker"), RuntimeError("broken")])
def test_a_relay_that_cannot_be_removed_stops_the_next_drain(
    queue: Queue, monkeypatch: pytest.MonkeyPatch, error: Exception | None
) -> None:
    job_id = killed(queue)
    leave_a_pod(queue)
    tried: list[bool] = []

    def remove(*_args: Any, **_kwargs: Any) -> bool:
        tried.append(True)
        if error is not None:
            raise error
        return False

    monkeypatch.setattr(drain_module, "_remove_marked_proxies", remove)
    collected: list[bool] = []
    original = drain_module.collect_orphans

    def collect(*args: Any, **kwargs: Any) -> Any:
        collected.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(drain_module, "collect_orphans", collect)
    with pytest.raises(DrainExecutionError):
        queue.bench.drain(reconcile_policy="requeue", reconcile_terminate_orphans=True)
    # What an earlier drain may still pay for is looked for all the same.
    assert collected and tried == [True]
    # Its address may still be known, so nothing of the attempt was removed.
    left = queue.bench.fake.state()
    assert "attempt-net" in left["networks"] and "ci-1__env-main-1" in left["containers"]
    assert queue.bench.job(job_id).attempt_count == 1
    assert LocalSession.created == [] and "provision" not in queue.bench.billed.pods.calls
    assert sum("proxy of an earlier drain" in item for item in queue.bench.warnings) == 1


def test_a_left_pod_is_collected_before_docker_is_asked(
    queue: Queue, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue.add()
    leave_a_pod(queue)
    order: list[str] = []
    collect = drain_module.collect_orphans

    def first(*args: Any, **kwargs: Any) -> Any:
        order.append("collect")
        return collect(*args, **kwargs)

    def docker(*_args: Any, **_kwargs: Any) -> Any:
        order.append("docker")
        raise KeyboardInterrupt

    monkeypatch.setattr(drain_module, "collect_orphans", first)
    monkeypatch.setattr(docker_base, "_run_docker_text", docker)
    with pytest.raises(KeyboardInterrupt):
        queue.bench.drain(reconcile_terminate_orphans=True)
    assert order == ["collect", "docker"]


def test_a_late_task_waits_when_an_old_proxy_is_left(
    queue: Queue, monkeypatch: pytest.MonkeyPatch
) -> None:
    bench = queue.bench
    monkeypatch.setattr(drain_module, "_remove_marked_proxies", lambda *_a, **_k: False)
    bench.add(data_policy="local_only")  # not a candidate, but this drain has a runner for it
    fields = {"target_mode": "repo", "repo_path": "/nonexistent", "base_sha": "a" * 40}
    repo = bench.add(target_container=None, docker_image=IMAGE, **fields)
    ran: list[int] = []

    def run_attempt(_self: Any, request: Any) -> Any:
        if not ran:
            with SqliteQueueStore(bench.store.db_path) as other:
                bench.add(other, priority=9)
        ran.append(request.job.id)
        return success(request)

    monkeypatch.setattr(LocalRepoRunner, "run_attempt", run_attempt)
    bench.drain()
    assert ran == [repo]
    late = bench.job(3)
    assert (late.status, late.attempt_count, late.image_digest) == ("queued", 0, None)
    (warning,) = (item for item in bench.warnings if "is not claimed" in item)
    assert "job 3" in warning and "a proxy of an earlier drain could not be removed" in warning


def test_a_reclaimed_attempt_leaves_its_network_to_a_relay_that_keeps_it(
    queue: Queue, monkeypatch: pytest.MonkeyPatch
) -> None:
    hooks: list[Any] = []
    scheduler = drain_module._AttemptScheduler

    def capture(**kwargs: Any) -> Any:
        hooks.append(kwargs["reclaim"])
        return scheduler(**kwargs)

    seen: list[Any] = []
    answers: list[bool] = []

    def reclaim() -> None:
        LocalSession.created[0].keep_network("net-x")
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(
                drain_module,
                "reclaim_owned_docker_resources",
                lambda metadata, **_kwargs: seen.append(metadata.get("network_name")) or True,
            )
            for name in (" net-x ", ["net-x"]):
                metadata = {"network_name": name, "package_proxy_container": "ci-package-test"}
                answers.append(hooks[0](metadata))

    monkeypatch.setattr(drain_module, "_AttemptScheduler", capture)
    during_first_attempt(monkeypatch, reclaim)
    queue.add()
    queue.bench.drain()
    assert (answers, seen) == ([False, True], [None, ["net-x"]])


def test_a_proxy_that_is_left_stops_a_drain_with_tasks_before_the_paid_start(
    queue: Queue,
) -> None:
    mark = drain_module._proxy_mark(queue.bench.billed.paths)
    queue.bench.fake.docker(
        containers={"p": proxy_container("p", mark)},
        networks={"net-p": {"Labels": {}}},
        fail=["rm"],
    )
    queue.bench.billed.pods.on_provision = lambda: pytest.fail("a pod was started")
    queue.bench.add()
    with pytest.raises(DrainExecutionError, match="proxy of an earlier drain"):
        queue.bench.drain()
    assert queue.bench.job(1).attempt_count == 0
