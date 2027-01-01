"""``queue add``, ``import`` and ``drain`` with Harbor tasks (Issue #135).

The drain is the real one with a billed fake provider.  Harbor and Docker are the fakes of
``test_harbor_runner``; no request leaves this machine.
"""

from __future__ import annotations

import json
import socket
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import test_harbor
from commandinfer.contracts.agent_result import (
    RESULT_SCHEMA_VERSION,
    AgentReport,
    MeasuredOutcome,
    build_result,
)
from commandinfer.jobqueue import drain as drain_module
from commandinfer.jobqueue.cli import cmd_queue
from commandinfer.jobqueue.drain import (
    DrainConfigError,
    DrainExecutionError,
    DrainOutcome,
    run_drain,
)
from commandinfer.jobqueue.store import ConflictError, JobRecord, SqliteQueueStore, utc_now
from commandinfer.runners import (
    AttemptOutcome,
    AttemptRequest,
    HarborRunner,
    RunnerUnavailableError,
    default_runner_registry,
)
from commandinfer.runners import harbor as harbor_module
from commandinfer.runners.docker_base import DockerIsolationConfig
from test_docker_runner import DIGEST_A, DIGEST_B, make_elf, make_stats
from test_drain import (
    DEST_URL,
    RecordingDrainSession,
    RecordingProvider,
    configure_recording_session,
)
from test_drain_concurrency import CallbackRunner, success
from test_drain_providers import _signals  # noqa: F401  (autouse)
from test_drain_providers import drain as billed_drain
from test_drain_providers import env as billed  # noqa: F401  (fixture)
from test_harbor_runner import (
    IMAGE,
    IMAGES,
    SOLUTION_SENTINEL,
    TASK_TOML,
    TESTS_SENTINEL,
    Env,
    leave_behind,
    write_task,
)
from test_harbor_runner import env as fake  # noqa: F401  (fixture)

PROXY_IMAGE = "proxy-image:tag"
HARBOR = {"benchmark": "terminal-bench", "version": "2.1", "task": "answer"}


@dataclass
class Bench:
    """A queue whose drains use a billed fake pod, the fake Docker and the fake Harbor."""

    billed: Any
    fake: Env

    @property
    def store(self) -> SqliteQueueStore:
        return self.billed.store

    @property
    def warnings(self) -> list[str]:
        return self.billed.warnings

    def add(self, store: SqliteQueueStore | None = None, **fields: Any) -> int:
        values = {
            "target_mode": "container",
            "target_container": str(self.fake.task),
            "data_policy": "cloud_allowed",
            "prompt": "not used",
            "allow_empty_patch": True,
            "agent_harness": "generic",
            "agent_bin_mode": "image",
            "harness_options_json": {"command": ["true"], "harbor": HARBOR},
            "docker_platform": "linux/amd64",
        }
        now = utc_now()
        return (store or self.store).create_job(**{**values, **fields}, created_at=now)

    def job(self, job_id: int) -> JobRecord:
        return self.store.get_job(job_id)

    def drain(self, **kwargs: Any) -> DrainOutcome:
        config = DockerIsolationConfig(
            docker_bin=str(self.fake.here / "fake-docker"),
            register_timeout_s=0.05,
            stats_timeout_s=0.05,
            cleanup_timeout_s=20.0,
            git_timeout_s=20.0,
        )
        options = {"docker_config": config, "proxy_image": PROXY_IMAGE, **kwargs}
        return billed_drain(self.billed, "docker", **options)

    def assert_nothing_was_started(self) -> None:
        assert self.billed.pods.calls == []
        assert RecordingDrainSession.created == []
        assert self.fake.steps() == []
        assert self.store.list_drain_runs() == []
        assert {job.attempt_count for job in self.store.list_jobs()} == {0}


@pytest.fixture
def bench(
    billed: Any,  # noqa: F811
    fake: Env,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Bench:
    configure_recording_session(monkeypatch, tmp_path)
    fake.docker(images={**IMAGES, PROXY_IMAGE: {**IMAGES[IMAGE], "Id": DIGEST_B}})
    return Bench(billed, fake)


def during_first_attempt(monkeypatch: pytest.MonkeyPatch, action: Callable[[], None]) -> None:
    original = HarborRunner.run_attempt

    def run_attempt(self: HarborRunner, request: AttemptRequest) -> AttemptOutcome:
        if request.job.id == 1:
            action()
        return original(self, request)

    monkeypatch.setattr(HarborRunner, "run_attempt", run_attempt)


# The registry


def test_the_default_registry_serves_container_jobs() -> None:
    registry = default_runner_registry()
    assert registry.registered_names("container") == ("harbor",)
    assert isinstance(registry.resolve("container"), HarborRunner)
    # A refused registration does not take the default away.
    with pytest.raises(ValueError, match="non-empty name"):
        registry.register("container", HarborRunner(), name=" ")
    assert registry.registered_names("container") == ("harbor",)
    own = HarborRunner()
    registry.register("container", own, name="own")
    assert registry.resolve("container") is own
    for mode, name in (("container", "own"), ("repo", "local_repo")):
        with pytest.raises(ValueError, match="already registered"):
            registry.register(mode, own, name=name)


# queue add and queue import


def test_add_and_import_take_the_agent_binary_of_a_harbor_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    db = ["--db", str(tmp_path / "queue.db")]
    binary = ["--agent-bin-host-path", "commandagent"]
    line = {"container": "/tasks/a", "prompt": "p", "harness_options": {"harbor": HARBOR}}
    lines = tmp_path / "jobs.jsonl"
    lines.write_text(json.dumps(line) + "\n" + json.dumps({**line, "agent_bin_path": "/bin/a"}))
    add = ["add", *db, "--container", "/tasks/a", "--prompt", "p", *binary]
    assert cmd_queue([*add, "--harness-option", f"harbor={json.dumps(HARBOR)}"]) == 0
    assert cmd_queue(["import", *db, *binary, str(lines)]) == 0
    with SqliteQueueStore(tmp_path / "queue.db") as store:
        jobs = store.list_jobs()
    host = str(tmp_path / "commandagent")
    assert [(j.agent_bin_host_path, j.agent_bin_path) for j in jobs] == [
        (host, None),
        (host, None),
        (host, "/bin/a"),
    ]
    assert {json.loads(j.harness_options_json)["harbor"]["task"] for j in jobs} == {"answer"}


@pytest.mark.parametrize(
    ("harbor", "option"),
    [(True, "--base-sha"), (False, "--agent-bin-host-path"), (False, "--agent-bin-path")],
)
def test_other_image_arguments_stay_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], harbor: bool, option: str
) -> None:
    argv = ["add", "--db", str(tmp_path / "queue.db"), "--container", "/tasks/a", "--prompt", "p"]
    argv += [option, "a" * 40]
    if harbor:
        argv += ["--harness-option", f"harbor={json.dumps(HARBOR)}"]
    assert cmd_queue(argv) == 2
    assert "only for image jobs" in capsys.readouterr().err


# Before the paid start


def test_harbor_tasks_run_and_are_graded(bench: Bench) -> None:
    first, second = bench.add(), bench.add()
    outcome = bench.drain()
    assert (outcome.exit_code, outcome.processed, outcome.failed) == (0, 2, 0)
    for job_id in (first, second):
        job, attempt = bench.job(job_id), bench.store.get_attempt(job_id, 1)
        assert (job.status, job.image_digest) == ("review_ready", DIGEST_A)
        assert attempt.image_digest == DIGEST_A
        metadata = json.loads(attempt.runner_metadata_json)
        assert metadata["harbor"]["outcome"] == "correct" and metadata["harbor"]["isolated"]
    assert bench.billed.pods.alive == set()
    state = bench.fake.state()
    assert (state["containers"], state["networks"], state["volumes"]) == ({}, {}, {})
    agent = json.dumps(bench.fake.step("agent"))
    assert SOLUTION_SENTINEL not in agent and TESTS_SENTINEL not in agent


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("task", "uses Docker Compose"),
        ("excluded", "excluded"),
        ("budget", "context budget of 1001"),
        ("no-harbor", "was not found"),
        ("version", "0.31.0 is required"),
        ("image", "no pull is attempted"),
        ("digest", "tag moved"),
        ("binary", "agent binary"),
        ("architecture", "architecture"),
    ],
)
def test_what_does_not_fit_stops_the_drain_before_the_paid_start(
    bench: Bench,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    case: str,
    message: str,
) -> None:
    good = bench.add()
    fields: dict[str, Any] = {}
    if case == "task":
        folder = write_task(tmp_path / "compose")
        (folder / "environment/docker-compose.yaml").write_text("services: {}\n")
        fields = {"target_container": str(folder)}
    elif case == "excluded":
        options = {"command": ["true"], "harbor": {**HARBOR, "task": "qemu-startup"}}
        fields = {"harness_options_json": options}
    elif case == "budget":
        fields = {"extra_env_json": {"COMMANDINFER_CONTEXT_BUDGET": "1001"}}
    elif case == "no-harbor":
        monkeypatch.setenv(harbor_module.HARBOR_BIN_ENV, str(tmp_path / "missing"))
    elif case == "version":
        bench.fake.set(version="0.32.0")
    elif case == "image":
        folder = write_task(tmp_path / "other", TASK_TOML.replace(IMAGE, "absent:tag"))
        fields = {"target_container": str(folder)}
    elif case == "digest":
        fields = {"image_digest": DIGEST_B}
    else:
        binary = tmp_path / "commandagent"
        binary.write_bytes(b"#!/bin/sh\n" if case == "binary" else make_elf("aarch64"))
        fields = {"agent_bin_mode": "mount", "agent_bin_host_path": str(binary)}
    bench.add(**fields)
    with pytest.raises((DrainConfigError, RunnerUnavailableError), match=message) as refused:
        bench.drain(context_length=1000)
    assert refused.value.exit_code == 2
    bench.assert_nothing_was_started()
    assert bench.job(good).status == "queued"
    capsys.readouterr()


def pinned_job(bench: Bench, folder: Path) -> dict[str, Any]:
    """The fields of a 4.1 job, whose other images are not the default ones of the fake."""
    bench.fake.docker(images={**test_harbor.ALL_IMAGES, **bench.fake.state()["images"]})
    bench.fake.set(network="public", collect=["api"])
    return {
        "target_container": str(test_harbor.separate_task(folder)),
        "docker_image": IMAGE,
        "image_digest": DIGEST_A,
        "harness_options_json": {"command": ["true"], **test_harbor.options()},
    }


def test_a_task_with_recorded_images_runs_and_is_graded(bench: Bench, tmp_path: Path) -> None:
    job_id = bench.add(**pinned_job(bench, tmp_path / "separate"))
    bench.drain()
    assert bench.job(job_id).status == "review_ready", bench.job(job_id).last_error
    metadata = json.loads(bench.store.get_attempt(job_id, 1).runner_metadata_json or "{}")
    assert metadata["harbor"]["verifier_environment"] == "separate"
    assert metadata["harbor"]["outcome"] == "correct"
    assert bench.fake.state()["containers"] == {}


@pytest.mark.parametrize("missing", [test_harbor.DB, test_harbor.VERIFIER])
def test_a_missing_service_or_verifier_image_stops_the_drain_before_the_paid_start(
    bench: Bench, tmp_path: Path, missing: str
) -> None:
    bench.add(**pinned_job(bench, tmp_path / "separate"))
    images = bench.fake.state()["images"]
    del images[missing]
    bench.fake.docker(images=images)
    with pytest.raises(RunnerUnavailableError, match="no pull is attempted") as refused:
        bench.drain()
    assert refused.value.exit_code == 2
    bench.assert_nothing_was_started()


def test_a_late_task_without_its_verifier_image_waits(
    bench: Bench, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    bench.add()
    late: list[int] = []

    def add_late() -> None:
        fields = pinned_job(bench, tmp_path / "separate")
        images = bench.fake.state()["images"]
        del images[test_harbor.VERIFIER]
        bench.fake.docker(images=images)
        with SqliteQueueStore(bench.billed.paths.db_path) as store:
            late.append(bench.add(store, **fields))

    during_first_attempt(monkeypatch, add_late)
    bench.drain()
    job = bench.job(late[0])
    assert (job.status, job.attempt_count) == ("queued", 0)
    assert any("no pull is attempted" in warning for warning in bench.warnings)


def test_the_command_line_ends_with_2_without_harbor(
    bench: Bench,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv(harbor_module.HARBOR_BIN_ENV, str(tmp_path / "missing"))
    bench.add()
    argv = ["drain", "--db", str(bench.billed.paths.db_path), "--provider", "runpod"]
    argv += ["--config", bench.billed.config]
    assert cmd_queue(argv, provider_factory=lambda: pytest.fail("a provider was built")) == 2
    assert "Harbor 0.31.0 was not found" in capsys.readouterr().err
    bench.assert_nothing_was_started()


@pytest.mark.parametrize("mode", ["repo", "image"])
def test_other_jobs_need_no_harbor(
    bench: Bench, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    monkeypatch.setattr(drain_module, "find_harbor", lambda: pytest.fail("Harbor was looked for"))
    job = {"base_sha": "a" * 40, "image_digest": DIGEST_A, "docker_image": IMAGE}
    if mode == "repo":
        job |= {"repo_path": "/nonexistent", "base_ref": "HEAD"}
    else:
        job |= {"workdir_in_container": "/work"}
    bench.add(target_mode=mode, target_container=None, **job)
    # A task that this drain may not send anywhere needs none either.
    denied = bench.add(data_policy="local_only")
    runner = CallbackRunner(success)
    runner.target_modes = frozenset({mode, "container"})  # type: ignore[misc]
    outcome = billed_drain(bench.billed, runner)
    assert (outcome.exit_code, outcome.processed) == (0, 1)
    assert bench.job(denied).attempt_count == 0


def test_the_images_of_tasks_do_not_become_the_default_image(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str | None] = []
    original = drain_module.preflight_strict_isolation

    def preflight(**kwargs: Any) -> Any:
        seen.append(kwargs["config"].default_task_image)
        return original(**kwargs)

    monkeypatch.setattr(drain_module, "preflight_strict_isolation", preflight)
    bench.add()
    assert bench.drain().exit_code == 0
    # The isolation probe needs Python, which only the proxy image is known to have.
    assert seen == [PROXY_IMAGE]


# Jobs that are added while the drain runs


def test_a_task_added_during_the_drain_gets_the_same_checks(
    bench: Bench, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    compose = write_task(tmp_path / "compose")
    (compose / "environment/docker-compose.yaml").write_text("services: {}\n")
    absent = write_task(tmp_path / "other", TASK_TOML.replace(IMAGE, "absent:tag"))
    script = tmp_path / "commandagent"
    script.write_bytes(b"#!/bin/sh\n")

    def add_late() -> None:
        with SqliteQueueStore(bench.store.db_path) as other:
            bench.add(other, target_container=str(compose), priority=9)
            bench.add(other, target_container=str(absent), priority=8)
            bench.add(other, agent_bin_mode="mount", agent_bin_host_path=str(script), priority=7)
            bench.add(other)
            bench.add(other)

    during_first_attempt(monkeypatch, add_late)
    bench.add()
    outcome = bench.drain()
    assert (outcome.exit_code, outcome.processed, outcome.stop_reason) == (0, 3, None)
    assert [bench.job(n).status for n in range(1, 7)] == [
        "review_ready", "queued", "queued", "queued", "review_ready", "review_ready",
    ]  # fmt: skip
    # Pinned like the jobs of the start, before the claim.
    assert bench.store.get_attempt(5, 1).image_digest == DIGEST_A
    late = [message for message in bench.warnings if "is not claimed" in message]
    # One warning for each, however often the queue was looked at.
    assert [message.split(" is not")[0] for message in late] == ["job 2", "job 3", "job 4"]
    for message, reason in zip(late, ("Compose", "no pull is attempted", "agent binary")):
        assert reason in message


def test_a_task_that_cannot_be_pinned_does_not_end_the_drain(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    def add_late() -> None:
        with SqliteQueueStore(bench.store.db_path) as other:
            bench.add(other)

    during_first_attempt(monkeypatch, add_late)
    original = bench.store.update_job

    def update_job(job_id: int, **fields: Any) -> JobRecord:
        if job_id == 2:
            raise ConflictError("changed by someone else")
        return original(job_id, **fields)

    monkeypatch.setattr(bench.store, "update_job", update_job)
    bench.add()
    outcome = bench.drain()
    assert (outcome.exit_code, outcome.processed, bench.job(2).status) == (0, 1, "queued")
    assert bench.warnings == ["job 2 is not claimed: changed by someone else"]


@pytest.mark.parametrize("prepared", [True, False])
def test_a_task_added_without_harbor_waits(
    bench: Bench, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prepared: bool
) -> None:
    """``prepared``: the drain has a runner for tasks, but had none to check at its start."""
    monkeypatch.setenv(harbor_module.HARBOR_BIN_ENV, str(tmp_path / "missing"))
    if prepared:
        bench.add(data_policy="local_only")
    fields = {"target_mode": "repo", "repo_path": "/nonexistent", "base_sha": "a" * 40}
    repo = bench.add(target_container=None, **fields)
    late: list[int] = []

    def body(request: AttemptRequest) -> AttemptOutcome:
        if not late:
            with SqliteQueueStore(bench.store.db_path) as other:
                late.append(bench.add(other, image_digest=DIGEST_A, priority=9))
        return success(request)

    runner = CallbackRunner(body)
    runner.target_modes = frozenset({"repo", "container"})  # type: ignore[misc]
    outcome = billed_drain(bench.billed, runner)
    assert (outcome.exit_code, runner.keys) == (0, [(repo, 1)])
    assert (bench.job(late[0]).status, bench.job(late[0]).attempt_count) == ("queued", 0)
    (warning,) = bench.warnings
    assert warning.startswith(f"job {late[0]} is not claimed: ")
    assert ("was not found" if prepared else "without a runner") in warning


def test_a_repo_job_added_to_a_drain_of_tasks_waits(bench: Bench) -> None:
    late: list[int] = []

    def body(request: AttemptRequest) -> AttemptOutcome:
        with SqliteQueueStore(bench.store.db_path) as other:
            fields = {"target_mode": "repo", "repo_path": "/nonexistent", "base_sha": "a" * 40}
            late.append(bench.add(other, target_container=None, **fields))
        return success(request)

    task = bench.add(image_digest=DIGEST_A)
    runner = CallbackRunner(body)
    runner.target_modes = frozenset({"container"})  # type: ignore[misc]
    outcome = billed_drain(bench.billed, runner)
    assert (outcome.exit_code, runner.keys) == (0, [(task, 1)])
    assert (bench.job(late[0]).status, bench.job(late[0]).attempt_count) == ("queued", 0)
    (warning,) = bench.warnings
    assert "without a runner for repo jobs" in warning


def test_a_mode_without_a_runner_is_refused_before_the_job_is_looked_at(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(drain_module, "_job_refusal", lambda *a: pytest.fail("looked at"))
    warnings: list[str] = []
    checker = drain_module._skip_refused_jobs(
        lambda job: (True, ("x",)), None, frozenset({"repo"}), None, warnings.append
    )
    for number, mode in enumerate(("image", "container"), 1):
        job: Any = SimpleNamespace(id=number, target_mode=mode, image_digest=None)
        assert checker(job)[0] is False
        assert f"without a runner for {mode} jobs" in warnings[-1]


def test_a_task_that_cannot_be_read_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    def check(job: JobRecord) -> None:
        raise PermissionError(13, "Permission denied", "/secret/path")

    monkeypatch.setattr(drain_module, "_JOB_CHECKS", {"container": check})
    job: Any = SimpleNamespace(target_mode="container")
    assert drain_module._job_refusal(job, None) == "it cannot be checked: Permission denied"


def test_a_drain_after_a_kill_prepares_only_the_runner_of_the_task(bench: Bench) -> None:
    bench.add(image_digest=DIGEST_A)
    dead = bench.store.record_drain_run(
        status="running", resource_status="none", started_at=utc_now()
    )
    bench.store.claim_next_job(drain_id=dead, policy_checker=lambda job: (True, ("runpod-cloud",)))
    runners = drain_module.preflight_runners(bench.store, None, allow_pending_docker=True)
    assert set(runners) == {"container"}


def test_the_checks_of_an_added_task_run_outside_the_claim(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    """They take seconds, and a claim keeps every other writer out of the database."""

    def add_late() -> None:
        with SqliteQueueStore(bench.store.db_path) as other:
            bench.add(other)

    during_first_attempt(monkeypatch, add_late)
    original = drain_module.inspect_and_pin_image
    in_claim: list[bool] = []

    def inspect(*args: Any, **kwargs: Any) -> Any:
        in_claim.append(bench.store._connection().in_transaction)
        return original(*args, **kwargs)

    monkeypatch.setattr(drain_module, "inspect_and_pin_image", inspect)
    bench.add(docker_image=IMAGE, image_digest=DIGEST_A)
    assert bench.drain().processed == 2
    # The task of the start, the proxy and the added task.
    assert in_claim == [False] * 3


# Consecutive errors


def test_wrong_answers_do_not_stop_the_drain(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    # The proxy of the fake refuses a request of each attempt unless told otherwise.
    monkeypatch.setattr(
        RecordingDrainSession,
        "finalize_stats",
        lambda self, token_id, *a, **k: make_stats(token_id, counts={"inference_requests": 2}),
    )
    bench.fake.set(rewards={"reward": 0})
    jobs = [bench.add() for _ in range(3)]
    outcome = bench.drain(options={"max_consecutive_errors": 2})
    assert (outcome.stop_reason, outcome.processed, outcome.failed) == (None, 3, 3)
    assert outcome.exit_code == 1
    assert {bench.job(job_id).status for job_id in jobs} == {"failed"}


def _wrong_answer_stats_with_keyless_probe(token_id: str) -> dict[str, Any]:
    stats = make_stats(token_id, counts={"inference_requests": 2, "rejected_403": 1})
    attempt = stats["attempts"][token_id]
    attempt["keyless_models_rejected"] = 1
    attempt["inference_completed"] = 1
    return stats


def test_a_keyless_models_probe_with_completed_inference_does_not_stop_wrong_answers(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        RecordingDrainSession,
        "finalize_stats",
        lambda self, token_id, *a, **k: _wrong_answer_stats_with_keyless_probe(token_id),
    )
    bench.fake.set(rewards={"reward": 0})
    jobs = [bench.add() for _ in range(4)]
    outcome = bench.drain(options={"max_consecutive_errors": 2})
    assert (outcome.stop_reason, outcome.processed, outcome.failed) == (None, 4, 4)
    assert outcome.exit_code == 1
    assert {bench.job(job_id).status for job_id in jobs} == {"failed"}
    assert bench.billed.pods.alive == set()


@pytest.mark.parametrize("mode", ["verifier-timeout", "crash", "broken-result"])
def test_failures_of_harbor_and_of_the_grading_stop_the_drain(bench: Bench, mode: str) -> None:
    bench.fake.set(mode=mode)
    for _ in range(4):
        bench.add()
    outcome = bench.drain(options={"max_consecutive_errors": 2})
    assert (outcome.stop_reason, outcome.processed) == ("max_consecutive_errors", 2)
    assert bench.billed.pods.alive == set()


def wrong(request: AttemptRequest, **changes: Any) -> AttemptOutcome:
    counters = dict.fromkeys(
        ("upstream_error", "upstream_timeout", "rejected_redirect", "rejected_403"), 0
    )
    counters.update({name: changes.pop(name) for name in list(changes) if name in counters})
    optional: dict[str, Any] = {}
    for name in ("keyless_models_rejected", "inference_completed"):
        if name in changes:
            value = changes.pop(name)
            if value is not None:
                optional[name] = value
    stop_reason = changes.pop("stop_reason", None)
    outcome = success(request)
    measured = MeasuredOutcome(
        **{
            "exit_code": 1,
            "patch_extracted": True,
            "patch_bytes": 0,
            "verify_executed": True,
            "verify_passed": False,
            "verify_exit_code": 1,
            "inference_requests": 3,
            **changes,
        }
    )
    if stop_reason is None:
        result = replace(outcome.result, measured=measured)
    else:
        report = AgentReport(schema_version=RESULT_SCHEMA_VERSION, stop_reason=stop_reason)
        result = build_result(report, measured)
    return replace(
        outcome,
        result=result,
        optional_counters=optional or None,
        **counters,
    )


@pytest.mark.parametrize(
    ("mode", "changes", "counted"),
    [
        ("container", {}, False),
        ("container", {"exit_code": 0}, False),
        ("container", {"deadline_exceeded": True}, False),
        ("container", {"inference_requests": 0}, True),
        ("container", {"inference_requests": None}, True),
        ("container", {"upstream_error": 1}, True),
        ("container", {"upstream_timeout": 1}, True),
        ("container", {"rejected_redirect": 1}, True),
        ("container", {"upstream_error": None}, True),
        (
            "container",
            {
                "verify_executed": None,
                "verify_passed": None,
                "verify_exit_code": None,
                "verify_start_failed": True,
            },
            True,
        ),
        # A failed verification of these jobs counts as it always did.
        ("repo", {}, True),
        ("image", {}, True),
    ],
)
def test_what_counts_as_a_consecutive_error(
    bench: Bench, mode: str, changes: dict[str, Any], counted: bool
) -> None:
    fields: dict[str, Any] = {"image_digest": DIGEST_A}
    if mode != "container":
        fields |= {"target_mode": mode, "target_container": None, "base_sha": "a" * 40}
        fields |= {"repo_path": "/nonexistent"} if mode == "repo" else {"docker_image": IMAGE}
        fields |= {"workdir_in_container": "/work"} if mode == "image" else {}
    for _ in range(4):
        bench.add(**fields)
    runner = CallbackRunner(lambda request: wrong(request, **changes))
    runner.target_modes = frozenset({mode})  # type: ignore[misc]
    outcome = billed_drain(bench.billed, runner, options={"max_consecutive_errors": 3})
    expected = ("max_consecutive_errors", 3) if counted else (None, 4)
    assert (outcome.stop_reason, outcome.processed) == expected
    assert outcome.failed == outcome.processed


CRASHED, TIMED_OUT, WRONG = {"exit_code": 137}, {"exit_code": 124, "deadline_exceeded": True}, {}


@pytest.mark.parametrize(
    ("attempts", "processed", "stopped"),
    [
        # Only a wrong answer of an agent that ended by itself starts the count again.
        ([CRASHED, WRONG, CRASHED, CRASHED], 4, False),
        ([CRASHED, TIMED_OUT, CRASHED, WRONG, CRASHED, CRASHED], 6, False),
        ([CRASHED, TIMED_OUT, CRASHED, TIMED_OUT, CRASHED, WRONG], 5, True),
        ([TIMED_OUT] * 5, 5, False),
    ],
)
def test_a_timeout_leaves_the_count_of_consecutive_errors(
    bench: Bench, attempts: list[dict[str, Any]], processed: int, stopped: bool
) -> None:
    for _ in attempts:
        bench.add(image_digest=DIGEST_A)
    runner = CallbackRunner(lambda request: wrong(request, **attempts[request.job.id - 1]))
    runner.target_modes = frozenset({"container"})  # type: ignore[misc]
    outcome = billed_drain(bench.billed, runner, options={"max_consecutive_errors": 3})
    assert outcome.stop_reason == ("max_consecutive_errors" if stopped else None)
    assert (outcome.processed, outcome.failed) == (processed, processed)


@pytest.mark.parametrize(
    ("changes", "stop_reason", "expected"),
    [
        ({"exit_code": 0}, "completed", True),
        ({"exit_code": 1}, "budget_exhausted", True),
        ({}, None, True),
        (TIMED_OUT, None, None),
        ({}, "wall_clock", None),
        # Broken, whether or not the time ran out as well.
        *(
            ({**changes, **late}, stop_reason, False)
            for late in ({}, TIMED_OUT)
            for changes, stop_reason in (
                ({"oom": True}, None),
                ({"rejected_403": 1}, None),
                ({"rejected_403": None}, None),
                ({"upstream_error": 1}, None),
                ({"inference_requests": 0}, None),
                ({}, "offline"),
                ({}, "stream_error"),
            )
        ),
        *(({"exit_code": code}, None, False) for code in (-9, 2, 125, 126, 127, 137, 143)),
    ],
)
def test_what_a_graded_wrong_answer_means_for_the_count(
    changes: dict[str, Any], stop_reason: str | None, expected: bool | None
) -> None:
    key = SimpleNamespace(id=1, attempt_no=1)
    outcome = wrong(SimpleNamespace(job=key, attempt=key), **changes)  # type: ignore[arg-type]
    report = AgentReport(schema_version=RESULT_SCHEMA_VERSION, stop_reason=stop_reason)
    outcome = replace(outcome, result=build_result(report, outcome.result.measured))
    for mode, meaning in (("container", expected), ("repo", False), ("image", False)):
        job: Any = SimpleNamespace(target_mode=mode)
        assert drain_module._attempt_succeeded(job, outcome, "failed") is meaning
        assert drain_module._attempt_succeeded(job, outcome, "review_ready") is True


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        # One keyless GET /v1/models probe is allowed when inference was completed.
        (
            {
                "rejected_403": 1,
                "keyless_models_rejected": 1,
                "inference_completed": 1,
                "exit_code": 0,
            },
            True,
        ),
        (
            {
                "rejected_403": 1,
                "keyless_models_rejected": 1,
                "inference_completed": 2,
                "exit_code": 1,
            },
            True,
        ),
        # Only a timeout measured by the runner leaves the count alone.
        (
            {
                "rejected_403": 1,
                "keyless_models_rejected": 1,
                "inference_completed": 1,
                "deadline_exceeded": True,
                "exit_code": 124,
            },
            None,
        ),
        (TIMED_OUT, None),
        # Either value unknown, or not the one keyless rejection, counts as an error.
        ({"rejected_403": 1, "inference_completed": 1}, False),
        ({"rejected_403": 1, "keyless_models_rejected": 1}, False),
        (
            {"rejected_403": 1, "keyless_models_rejected": True, "inference_completed": 1},
            False,
        ),
        (
            {"rejected_403": 1, "keyless_models_rejected": 1, "inference_completed": True},
            False,
        ),
        (
            {
                "rejected_403": 2,
                "keyless_models_rejected": 2,
                "inference_completed": 1,
            },
            False,
        ),
        (
            {
                "rejected_403": 2,
                "keyless_models_rejected": 1,
                "inference_completed": 1,
            },
            False,
        ),
        (
            {
                "rejected_403": 1,
                "keyless_models_rejected": 0,
                "inference_completed": 1,
            },
            False,
        ),
        (
            {
                "rejected_403": 1,
                "keyless_models_rejected": 1,
                "inference_completed": 0,
            },
            False,
        ),
        # A completed inference does not hide another failure or an abnormal end.
        (
            {
                "rejected_403": 1,
                "keyless_models_rejected": 1,
                "inference_completed": 1,
                "upstream_error": 1,
            },
            False,
        ),
        (
            {
                "rejected_403": 1,
                "keyless_models_rejected": 1,
                "inference_completed": 1,
                "upstream_timeout": 1,
            },
            False,
        ),
        (
            {
                "rejected_403": 1,
                "keyless_models_rejected": 1,
                "inference_completed": 1,
                "rejected_redirect": 1,
            },
            False,
        ),
        (
            {
                "rejected_403": 1,
                "keyless_models_rejected": 1,
                "inference_completed": 1,
                "oom": True,
            },
            False,
        ),
        (
            {
                "rejected_403": 1,
                "keyless_models_rejected": 1,
                "inference_completed": 1,
                "exit_code": 2,
            },
            False,
        ),
        (
            {
                "rejected_403": 1,
                "keyless_models_rejected": 1,
                "inference_completed": 1,
                "exit_code": 137,
            },
            False,
        ),
        (
            {
                "rejected_403": 1,
                "keyless_models_rejected": 1,
                "inference_completed": 1,
                "exit_code": 137,
                "stop_reason": "wall_clock",
            },
            False,
        ),
        (
            {
                "rejected_403": 1,
                "keyless_models_rejected": 1,
                "inference_completed": 1,
                "exit_code": 137,
                "deadline_exceeded": True,
            },
            None,
        ),
    ],
)
def test_the_keyless_probe_exception_for_a_graded_wrong_answer(
    changes: dict[str, Any], expected: bool | None
) -> None:
    key = SimpleNamespace(id=1, attempt_no=1)
    outcome = wrong(SimpleNamespace(job=key, attempt=key), **changes)  # type: ignore[arg-type]
    job: Any = SimpleNamespace(target_mode="container")
    assert drain_module._attempt_succeeded(job, outcome, "failed") is expected


FAILURES_WITH_KEYLESS_PROBE = [
    {
        "rejected_403": 1,
        "keyless_models_rejected": 1,
        "inference_completed": 0,
    },
    {
        "rejected_403": 1,
        "keyless_models_rejected": 1,
        "inference_completed": 1,
        "upstream_error": 1,
    },
    {
        "rejected_403": 1,
        "keyless_models_rejected": 1,
        "inference_completed": 1,
        "exit_code": 2,
    },
    {
        "rejected_403": 1,
        "keyless_models_rejected": 1,
        "inference_completed": 1,
        "exit_code": 137,
        "stop_reason": "wall_clock",
    },
]


@pytest.mark.parametrize("failure", FAILURES_WITH_KEYLESS_PROBE)
def test_real_failures_with_a_keyless_probe_still_stop_the_drain(
    bench: Bench, failure: dict[str, Any]
) -> None:
    for _ in range(4):
        bench.add(image_digest=DIGEST_A)
    runner = CallbackRunner(lambda request: wrong(request, **failure))
    runner.target_modes = frozenset({"container"})  # type: ignore[misc]
    outcome = billed_drain(bench.billed, runner, options={"max_consecutive_errors": 2})
    assert (outcome.stop_reason, outcome.processed, outcome.failed) == (
        "max_consecutive_errors",
        2,
        2,
    )
    assert bench.billed.pods.alive == set()


def test_a_timeout_between_keyless_failures_keeps_the_failure_count(bench: Bench) -> None:
    failure = {
        "rejected_403": 1,
        "keyless_models_rejected": 1,
        "inference_completed": 1,
        "upstream_error": 1,
    }
    timeout = {
        **TIMED_OUT,
        "rejected_403": 1,
        "keyless_models_rejected": 1,
        "inference_completed": 1,
    }
    for _ in range(5):
        bench.add(image_digest=DIGEST_A)
    runner = CallbackRunner(
        lambda request: wrong(request, **(timeout if request.job.id == 2 else failure))
    )
    runner.target_modes = frozenset({"container"})  # type: ignore[misc]
    outcome = billed_drain(bench.billed, runner, options={"max_consecutive_errors": 3})
    assert (outcome.stop_reason, outcome.processed, outcome.failed) == (
        "max_consecutive_errors",
        4,
        4,
    )
    assert bench.billed.pods.alive == set()


# What a killed drain left


def leave_proxy(bench: Bench) -> None:
    proxy = proxy_container("p", drain_module._proxy_mark(bench.billed.paths))
    networks = {"net-p": {"Labels": proxy["Config"]["Labels"]}}
    bench.fake.docker(containers={"p": proxy}, networks=networks)


@pytest.mark.parametrize("case", ["done", "unreclaimed", "unconfirmed"])
def test_the_old_proxy_is_removed_whatever_else_stops_the_drain(bench: Bench, case: str) -> None:
    job_id = bench.add(image_digest=DIGEST_A)
    if case == "unconfirmed":
        dead = bench.store.record_drain_run(
            status="running", resource_status="none", started_at=utc_now()
        )
        allow = lambda job: (True, ("runpod-cloud",))  # noqa: E731
        bench.store.claim_next_job(drain_id=dead, policy_checker=allow)
    else:
        bench.store.cancel_job(job_id)
        if case == "unreclaimed":
            bench.store.record_drain_run(
                status="running",
                resource_status="active",
                ownership_ref="old-ref",
                provider_instance_id="oldpod",
            )
    leave_proxy(bench)
    if case == "done":
        assert bench.drain().no_candidates
    else:
        with pytest.raises(DrainExecutionError):
            bench.drain()
    assert (bench.fake.state()["containers"], bench.fake.state()["networks"]) == ({}, {})
    assert bench.billed.pods.alive == set() and "provision" not in bench.billed.pods.calls


def test_a_runner_without_docker_looks_for_no_proxy(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(drain_module, "_remove_marked_proxies", lambda *a, **k: pytest.fail("ran"))
    bench.add(data_policy="local_only")
    runner = CallbackRunner(success)
    runner.target_modes = frozenset({"container"})  # type: ignore[misc]
    assert billed_drain(bench.billed, runner).no_candidates


def proxy_container(name: str, mark: str) -> dict[str, Any]:
    return {
        "Id": f"id-{name}",
        "Name": name,
        "Config": {"Labels": {"managed_by": "commandinfer", "commandinfer.batch_id": mark}},
        "Mounts": [],
        "NetworkSettings": {"Networks": {f"net-{name}": {}}},
    }


@pytest.mark.parametrize("policy", ["requeue", "fail"])
def test_the_next_drain_collects_what_a_killed_one_left(bench: Bench, policy: str) -> None:
    job_id = bench.add(image_digest=DIGEST_A)
    dead = bench.store.record_drain_run(
        status="running", resource_status="none", started_at=utc_now()
    )
    bench.store.claim_next_job(drain_id=dead, policy_checker=lambda job: (True, ("runpod-cloud",)))
    metadata = {
        **leave_behind(bench.fake),
        "host": socket.gethostname(),
        "pid": 999999,
        "start_time": "Mon Jan  1 00:00:00 2026",
        "proxy_container": "proxy-mine",
    }
    bench.store.update_attempt_runtime(
        job_id, 1, runner_metadata_json=metadata, container_owned=True
    )
    state = bench.fake.state()
    mark = drain_module._proxy_mark(bench.billed.paths)
    for name, value in (("proxy-mine", mark), ("proxy-other", "queue-of-another-database")):
        proxy = proxy_container(name, value)
        state["containers"][name] = proxy
        state["networks"][f"net-{name}"] = {"Labels": proxy["Config"]["Labels"]}
    # While it is connected, the network of the attempt cannot be removed.
    state["containers"]["proxy-mine"]["NetworkSettings"]["Networks"]["attempt-net"] = {}
    bench.fake.docker(**state)

    outcome = bench.drain(reconcile_policy=policy)
    left = bench.fake.state()
    assert set(left["containers"]) == {"foreign", "proxy-other"}
    assert set(left["networks"]) == {"f-net", "net-proxy-other"}
    assert set(left["volumes"]) == {"f-vol"}
    assert list(bench.billed.paths.workspaces_dir.iterdir()) == []
    assert bench.store.get_attempt(job_id, 1).status == "failed"
    if policy == "requeue":
        assert (outcome.processed, bench.job(job_id).status) == (1, "review_ready")
        # The proxy of this drain can be found by the next one.
        assert RecordingDrainSession.created[-1].init_kwargs["batch_id"] == mark
    else:
        assert outcome.no_candidates and bench.job(job_id).status == "failed"
    assert bench.warnings == []


def test_a_proxy_that_cannot_be_removed_is_reported(bench: Bench) -> None:
    mark = drain_module._proxy_mark(bench.billed.paths)
    bench.fake.docker(
        containers={"p": proxy_container("p", mark)},
        networks={"net-p": {"Labels": {}}},
        fail=["rm"],
    )
    bench.add(data_policy="local_only")
    assert bench.drain().no_candidates
    (warning,) = bench.warnings
    assert "proxy of an earlier drain" in warning


def test_an_image_drain_marks_and_removes_old_marked_proxies_before_start(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    marks: list[str] = []
    real_remove = drain_module._remove_marked_proxies

    def remove(mark: str, **kwargs: Any) -> bool:
        assert RecordingDrainSession.created == []
        events.append("remove")
        marks.append(mark)
        return real_remove(mark, **kwargs)

    monkeypatch.setattr(drain_module, "_remove_marked_proxies", remove)
    start = RecordingDrainSession.start

    def record_start(session: RecordingDrainSession) -> Any:
        events.append("start")
        return start(session)

    monkeypatch.setattr(RecordingDrainSession, "start", record_start)
    fields = {"target_mode": "image", "docker_image": IMAGE, "workdir_in_container": "/work"}
    bench.add(target_container=None, data_policy="local_only", **fields)
    destinations = bench.billed.config_dir / "destinations.yaml"
    assert DEST_URL in destinations.read_text(encoding="utf-8")
    monkeypatch.setattr(drain_module, "_resolve_host_addresses", lambda _h, _p: ("127.0.0.1",))
    run_drain(
        paths=bench.billed.paths,
        store=bench.store,
        provider_key="endpoint",
        provider_name="endpoint",
        build_provider=RecordingProvider,
        endpoint_url=DEST_URL,
        proxy_image=PROXY_IMAGE,
        docker_config=DockerIsolationConfig(docker_bin=str(bench.fake.here / "fake-docker")),
    )
    assert events == ["remove", "start"]
    assert marks == [drain_module._proxy_mark(bench.billed.paths)]
    assert RecordingDrainSession.created[-1].init_kwargs["batch_id"] == marks[0]
