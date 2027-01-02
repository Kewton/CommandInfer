"""Terminal-Bench import and export through the queue (Issue #133).

The tasks are synthetic.  Harbor and Docker are the fakes of ``test_harbor_runner``, and the
drain is the real one with a billed fake provider.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from commandinfer.jobqueue import export_swebench, import_terminal_bench, prepare_terminal_bench
from commandinfer.jobqueue.cli import cmd_queue
from commandinfer.jobqueue.store import PROCESS_STOPPED, SqliteQueueStore
from commandinfer.package_proxy import RelayLimits
from commandinfer.runners.harbor import EXCLUDED_TASKS, HARBOR_VERSION, HarborRunner
from commandinfer.runners.image import MAX_EVENTS_BYTES
from test_docker_runner import DIGEST_A, make_elf, run_git
from test_drain_providers import _signals  # noqa: F401  (autouse)
from test_drain_providers import env as billed  # noqa: F401  (fixture)
from test_harbor_runner import (
    GRADING_SENTINEL,
    IMAGE,
    IMAGES,
    SECRETS,
    SOLUTION_SENTINEL,
    TASK_TOML,
    TESTS_SENTINEL,
    write_task,
)
from test_harbor_runner import env as fake  # noqa: F401  (fixture)
from test_prepare_terminal_bench import DB_IMAGE, TOML_41, images_of, write_41
from test_queue_harbor import Bench as HarborBench
from test_queue_harbor import bench as harbor  # noqa: F401  (fixture)

RUN = "tb-1"
RETRY = "COMMANDAGENT_COMPATIBLE_RETRY_REASONING_EFFORT"
RETRY_VALUES = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
SENTINELS = (SOLUTION_SENTINEL, TESTS_SENTINEL, GRADING_SENTINEL)
EXCLUDED = sorted(EXCLUDED_TASKS["2.1"])
TURN = {"event": "provider_turn_duration", "prompt_eval_count": 100, "eval_count": 7}
EVENTS = "".join(
    json.dumps(event) + "\n" for event in ({"event": "session_start"}, TURN, TURN, {"event": "end"})
)

# Runs in place of the CommandAgent binary.
AGENT = """
import json, os, sys
from pathlib import Path

work = Path(sys.argv[sys.argv.index("--cwd") + 1])
seen = {
    "argv": sys.argv[1:],
    "env": dict(os.environ),
    "config": (work / ".commandagent" / "config.toml").read_text(encoding="utf-8"),
    "files": {str(p): p.read_text("utf-8", "replace") for p in work.rglob("*") if p.is_file()},
}
with open(%r, "a", encoding="utf-8") as handle:
    handle.write(json.dumps(seen) + "\\n")
Path(os.environ["COMMANDAGENT_EVAL_EVENTS"]).write_text(%r, encoding="utf-8")
"""


class Bench:
    """A checkout of synthetic tasks, the fake Docker on ``PATH`` and a queue."""

    def __init__(self, tmp_path: Path, harbor: HarborBench) -> None:  # noqa: F811
        self.tmp_path = tmp_path
        self.harbor = harbor
        self.fake = harbor.fake
        self.store: SqliteQueueStore = harbor.store
        self.paths = harbor.billed.paths
        self.repo = tmp_path / "checkout"
        self.tasks = self.repo / "tasks"
        self.tasks.mkdir(parents=True)
        run_git(self.repo, "init", "-q", "-b", "main")
        run_git(self.repo, "config", "user.name", "Test Author")
        run_git(self.repo, "config", "user.email", "test@example.com")
        self.binary = tmp_path / "commandagent"
        self.binary.write_bytes(make_elf())
        self.binary.chmod(0o755)
        self.out = tmp_path / "export"

    def write(self, *names: str, toml: str = TASK_TOML, name: str | None = None) -> None:
        for item in names:
            table = f'[task]\nname = "{name or "terminal-bench/" + item}"\n'
            write_task(self.tasks / item, toml + table)

    def commit(self) -> str:
        run_git(self.repo, "add", "-A", "-f")
        run_git(self.repo, "commit", "-q", "--no-verify", "--allow-empty", "-m", "tasks")
        return run_git(self.repo, "rev-parse", "HEAD").stdout.strip()

    def command(self, *options: str) -> int:
        return cmd_queue(
            ["import-terminal-bench", "--db", str(self.paths.db_path)]
            + ["--tasks-dir", str(self.tasks), *options]
        )

    def run_import(self, *options: str, run: str = RUN) -> int:
        required = ["--run-name", run, "--commandagent-bin", str(self.binary)]
        return self.command(*required, "--data-policy", "cloud_allowed", *options)

    def run_export(self, run: str = RUN) -> int:
        return cmd_queue(
            ["export-terminal-bench", "--db", str(self.paths.db_path)]
            + ["--run-name", run, "--out", str(self.out)]
        )

    def exported(self) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
        lines = (self.out / "batch" / "results.jsonl").read_text(encoding="utf-8").splitlines()
        summary = json.loads((self.out / "batch" / "summary.json").read_text(encoding="utf-8"))
        return {row["id"]: row for row in map(json.loads, lines)}, summary

    def ids(self) -> list[str]:
        prefix = import_terminal_bench.TASK_TAG
        return [
            tag.removeprefix(prefix)
            for job in self.store.list_jobs()
            for tag in json.loads(job.tags_json)
            if tag.startswith(prefix)
        ]

    # Attempts, recorded as a drain and the runner would

    def start_drain(self, **fields: Any) -> int:
        return self.store.record_drain_run(
            status="running",
            started_at="2027-01-01T00:00:00.000000Z",
            provider_name="runpod",
            **fields,
        )

    def finish_drain(self, drain_id: int, **summary: Any) -> None:
        self.store.finish_drain_run(
            drain_id,
            status="completed",
            finished_at="2027-01-01T00:01:00.000000Z",
            total_cost_usd=1.5,
            summary_json=summary,
        )

    def claim(self, drain_id: int, job_id: int) -> Any:
        return self.store.claim_next_job(
            drain_id=drain_id,
            policy_checker=lambda job: (job.id == job_id, ("local-inference",)),
            kev_enabled=False,
            model_name="served",
        )

    def attempt(
        self,
        drain_id: int,
        job_id: int,
        outcome: str,
        *,
        timed_out: bool = False,
        events: str | None = EVENTS,
        log: str = "agent log\n",
        changes: dict[str, Any] | None = None,
    ) -> Path:
        """Record a finished attempt; ``changes`` go to its harbor_result.json."""
        attempt = self.claim(drain_id, job_id)
        folder = self.paths.jobs_dir / str(job_id) / f"attempt-{attempt.attempt_no}"
        folder.mkdir(parents=True)
        finished = outcome != "failed"
        facts: dict[str, Any] = {
            "benchmark": "terminal-bench",
            "benchmark_version": "2.1",
            "task_id": self.ids()[job_id - 1],
            "harbor_version": HARBOR_VERSION,
            "isolated": True,
            "agent_timed_out": timed_out,
            "agent_exit_code": 124 if timed_out else 0,
            "agent_timeout_seconds": 900,
            "official_agent_timeout_seconds": 900.0,
            "outcome": outcome,
            "error": GRADING_SENTINEL,
        }
        facts |= {"correct": {"reward": 1.0}, "incorrect": {"reward": 0.0}}.get(outcome, {})
        facts |= changes or {}
        (folder / "harbor_result.json").write_text(json.dumps({"schema_version": 1, **facts}))
        (folder / "verify.log").write_text(GRADING_SENTINEL)
        if events is not None:
            (folder / "events.jsonl").write_text(events, encoding="utf-8")
        self.store.update_attempt_runtime(
            job_id, attempt.attempt_no, runner_metadata_json={"harbor": facts}
        )
        recorded: dict[str, Any] = {}
        if finished:
            (folder / "agent.log").write_text(log, encoding="utf-8")
            recorded = {"result_path": f"jobs/{job_id}/attempt-{attempt.attempt_no}/result.json"}
            recorded |= {"exit_code": 0 if outcome == "correct" else facts["agent_exit_code"]}
            recorded |= {"stop_reason": "completed", "verify_executed": False}
        if outcome in ("correct", "incorrect"):
            passed = outcome == "correct"
            recorded |= {"verify_executed": True, "verify_passed": passed}
            recorded |= {"verify_exit_code": 0 if passed else 1}
        late = timed_out and outcome != "correct"
        self.store.complete_attempt(
            job_id,
            attempt.attempt_no,
            target_status="review_ready" if outcome == "correct" else "failed",
            attempt_status=(
                "succeeded" if outcome == "correct" else "timed_out" if late else "failed"
            ),
            last_error=GRADING_SENTINEL,
            **recorded,
        )
        return folder


@pytest.fixture
def bench(tmp_path: Path, harbor: HarborBench, monkeypatch: pytest.MonkeyPatch) -> Bench:  # noqa: F811
    folder = tmp_path / "docker-on-path"
    folder.mkdir()
    (folder / "docker").symlink_to(harbor.fake.here / "fake-docker")
    monkeypatch.setenv("PATH", f"{folder}:{os.environ['PATH']}")
    return Bench(tmp_path, harbor)


@pytest.fixture
def three(bench: Bench) -> Bench:
    bench.write("alpha", "beta", "gamma")
    bench.commit()
    return bench


def refused(bench: Bench, capsys: pytest.CaptureFixture[str], *options: str) -> str:
    """Import, expect a refusal without a new job, and return the message."""
    before = len(bench.store.list_jobs())
    capsys.readouterr()
    assert bench.run_import(*options) == 2
    assert len(bench.store.list_jobs()) == before
    return capsys.readouterr().err


# --- import ------------------------------------------------------------------------------


def test_registered_fields(bench: Bench) -> None:
    bench.write("alpha", toml=TASK_TOML.replace("900.0", "900.5"))
    commit = bench.commit()
    assert bench.run_import("--reasoning-effort", "medium", "--extra-arg=--offline") == 0
    (job,) = bench.store.list_jobs()
    expected = {
        "target_mode": "container",
        "target_container": str((bench.tasks / "alpha").resolve()),
        "isolation_policy": "strict",
        "docker_image": IMAGE,
        "image_digest": DIGEST_A,
        "docker_platform": "linux/amd64",
        "prompt": "Write the answer file.\n",
        "verify_cmd": None,
        "allow_empty_patch": 1,
        "timeout_seconds": 901,
        "max_attempts": 1,
        "data_policy": "cloud_allowed",
        "agent_bin_host_path": str(bench.binary.resolve()),
    }
    assert {name: job[name] for name in expected} == expected
    options = json.loads(job.harness_options_json)
    assert options["harbor"] == {
        "benchmark": "terminal-bench",
        "version": "2.1",
        "task": "alpha",
    }
    assert "context_budget = 65536" in options["config_toml"]
    assert options["extra_args"] == ["--offline"]
    assert json.loads(job.extra_env_json) == {"COMMANDAGENT_COMPATIBLE_REASONING_EFFORT": "medium"}
    assert json.loads(job.tags_json) == [
        "terminal-bench:task=alpha",
        "terminal-bench:version=2.1",
        f"terminal-bench:commit={commit}",
        f"terminal-bench:run={RUN}",
        "terminal-bench:scope=partial",
    ]
    HarborRunner.check_job(job)


def test_excluded_tasks_and_selection(bench: Bench, capsys: pytest.CaptureFixture[str]) -> None:
    bench.write("alpha", "beta", "zeta", *EXCLUDED)
    bench.commit()
    assert bench.run_import(run="all") == 0
    assert bench.ids() == ["alpha", "beta", "zeta"]
    assert ", ".join(EXCLUDED) in capsys.readouterr().err
    # The limit counts what is left, in the order of the IDs.
    ids = bench.tmp_path / "ids.txt"
    ids.write_text("zeta # last\n\nbeta\nalpha\n", encoding="utf-8")
    assert bench.run_import("--task-ids-file", str(ids), "--limit", "2", run="two") == 0
    assert bench.ids()[3:] == ["alpha", "beta"]
    error = refused(bench, capsys, "--task-ids", f"alpha,{EXCLUDED[0]},Qemu-Startup,nope,beta,beta")
    for text in (
        f"{EXCLUDED[0]}: excluded",
        "Qemu-Startup: excluded",
        "nope: not in",
        "beta: given",
    ):
        assert text in error
    assert "no task was selected" in refused(bench, capsys, "--task-ids", ",")


def test_only_versions_2_1_and_4_1(three: Bench, capsys: pytest.CaptureFixture[str]) -> None:
    assert "'4.0' is not supported" in refused(three, capsys, "--version", "4.0")


# --- version 4.1 (Issue #144) --------------------------------------------------------------


def write_41_tasks(bench: Bench, *names: str, toml: str = TOML_41) -> None:
    for name in names:
        write_41(bench.tasks / name, toml=toml)


def test_41_jobs_record_every_digest_and_the_shorter_limit(
    bench: Bench, capsys: pytest.CaptureFixture[str]
) -> None:
    write_41_tasks(bench, "alpha")
    write_41_tasks(bench, "beta", toml=TOML_41.replace("28800.0", "1800.5"))
    commit = bench.commit()
    images = {**images_of("alpha", commit), **images_of("beta", commit)}
    bench.fake.docker(images=images)
    assert bench.run_import("--version", "4.1") == 0
    assert "Terminal-Bench 4.1 jobs" in capsys.readouterr().out
    alpha, beta = bench.store.list_jobs()
    main = prepare_terminal_bench.local_image_name("alpha", commit, "main")
    assert (alpha.docker_image, alpha.image_digest) == (main, images[main]["Id"])
    options = json.loads(alpha.harness_options_json)
    assert options["harbor"] == {
        "benchmark": "terminal-bench",
        "version": "4.1",
        "task": "alpha",
        "images": {
            "services": {
                "api": images[f"commandinfer-terminal-bench/alpha:{commit}-service-api"]["Id"],
                "db": images[DB_IMAGE]["Id"],
            },
            "verifier": images[f"commandinfer-terminal-bench/alpha:{commit}-verifier"]["Id"],
        },
    }
    # The task's own limit is 8 hours; the job gets 1 hour, and the tag keeps the official one.
    assert (alpha.timeout_seconds, beta.timeout_seconds) == (3600, 1801)
    assert json.loads(alpha.tags_json)[1:] == [
        "terminal-bench:version=4.1",
        f"terminal-bench:commit={commit}",
        f"terminal-bench:run={RUN}",
        "terminal-bench:scope=partial",
        "terminal-bench:official-agent-timeout=28800",
        'terminal-bench:tools-not-given={"mcp_servers":[],"skills":false}',
    ]
    assert json.loads(beta.tags_json)[-2] == "terminal-bench:official-agent-timeout=1801"
    for job in (alpha, beta):
        HarborRunner.check_job(job)
    # Nothing was built or pulled.
    commands = {tuple(e["argv"][:2]) for e in bench.fake.records() if e["kind"] == "docker"}
    assert commands == {("image", "inspect")}


def test_41_missing_images_are_listed_and_nothing_is_registered(
    bench: Bench, capsys: pytest.CaptureFixture[str]
) -> None:
    write_41_tasks(bench, "alpha", "beta", "gamma")
    commit = bench.commit()
    images = {
        **images_of("alpha", commit),
        **images_of("beta", commit),
        **images_of("gamma", commit),
    }
    del images[f"commandinfer-terminal-bench/beta:{commit}-service-api"]
    del images[f"commandinfer-terminal-bench/beta:{commit}-verifier"]
    images[f"commandinfer-terminal-bench/gamma:{commit}-main"]["Architecture"] = "arm64"
    bench.fake.docker(images=images)
    error = refused(bench, capsys, "--version", "4.1")
    lines = [line.strip() for line in error.splitlines()[1:]]
    assert [line.partition(" does not fit")[0] for line in lines[:-1]] == [
        "beta: the image of service-api",
        "beta: the image of verifier",
        "gamma: the image of main",
    ]
    assert lines[-1] == "make the missing images with queue prepare-terminal-bench"
    assert "linux/arm64" in lines[2]
    assert not any(sentinel in error for sentinel in SENTINELS)
    # Version 4.1 has no images to pull by name: the list is prepare's.
    assert bench.command("--list-missing-images", "--version", "4.1") == 2
    assert "prepare-terminal-bench --list-only" in capsys.readouterr().err


TOOLS = {"mcp_servers": ["claims-db"], "skills": True}
NO_TOOLS = {"mcp_servers": [], "skills": False}
TOML_41_TOOLS = TOML_41 + 'skills_dir = "skills"\n[[environment.mcp_servers]]\nname = "claims-db"\n'


def facts_41(**changes: Any) -> dict[str, Any]:
    return {
        "benchmark_version": "4.1",
        "agent_timeout_seconds": 3600,
        "official_agent_timeout_seconds": 28800.0,
        "agent_timeout_shortened": True,
        "task_tools_not_given": NO_TOOLS,
        **changes,
    }


def test_41_export_has_both_denominators_the_limits_and_what_was_not_given(
    bench: Bench,
) -> None:
    names = [f"task-{number:02}" for number in range(63)]
    write_41_tasks(bench, names[0], names[1], toml=TOML_41_TOOLS)
    write_41_tasks(bench, *names[2:-1])
    write_41_tasks(bench, names[-1], toml=TOML_41.replace("28800.0", "1200.0"))
    write_41_tasks(bench, *sorted(EXCLUDED_TASKS["4.1"]))
    commit = bench.commit()
    bench.fake.docker(images={k: v for name in names for k, v in images_of(name, commit).items()})
    assert bench.run_import("--version", "4.1") == 0
    drain_id = bench.start_drain()
    bench.attempt(drain_id, 1, "correct", changes=facts_41(task_tools_not_given=TOOLS))
    bench.attempt(drain_id, 3, "incorrect", changes=facts_41())
    short = facts_41(
        agent_timeout_seconds=1200,
        official_agent_timeout_seconds=1200.0,
        agent_timeout_shortened=False,
    )
    bench.attempt(drain_id, 63, "incorrect", changes=short)
    bench.finish_drain(drain_id)
    assert bench.run_export() == 0
    rows, summary = bench.exported()
    assert summary["scope"] == "full"
    assert summary["excluded_tasks"] == sorted(EXCLUDED_TASKS["4.1"])
    assert summary["score_without_excluded"] == {"correct": 1, "tasks": 63, "score": 0.015873}
    assert summary["score_all_tasks"] == {"correct": 1, "tasks": 66, "score": 0.015152}
    assert summary["agent_timeout_policy"] == "official_capped"
    assert summary["agent_timeout_cap_seconds"] == 3600
    assert summary["agent_timeout_seconds"] == {"min": 1200, "max": 3600}
    assert summary["official_agent_timeout_seconds"] == {"min": 1200, "max": 28800}
    assert summary["agent_timeout_shortened_tasks"] == names[:-1]
    # From what the import recorded: task-01 has not run, and still counts.
    assert summary["task_tools_not_given"] == {"task-00": TOOLS, "task-01": TOOLS}
    assert rows["task-00"]["agent_timeout_shortened"] is True
    assert rows["task-00"]["official_agent_timeout_seconds"] == 28800.0
    assert rows["task-00"]["agent_timeout_seconds"] == 3600
    assert rows["task-00"]["task_tools_not_given"] == TOOLS
    assert rows["task-02"]["task_tools_not_given"] == NO_TOOLS
    assert rows["task-62"]["agent_timeout_shortened"] is False


def test_41_export_refuses_a_limit_that_contradicts_the_job(
    bench: Bench, capsys: pytest.CaptureFixture[str]
) -> None:
    write_41_tasks(bench, "alpha", "beta")
    commit = bench.commit()
    bench.fake.docker(images={**images_of("alpha", commit), **images_of("beta", commit)})
    assert bench.run_import("--version", "4.1") == 0
    drain_id = bench.start_drain()
    bench.attempt(drain_id, 1, "correct", changes=facts_41(agent_timeout_shortened=False))
    bench.attempt(drain_id, 2, "correct", changes=facts_41(official_agent_timeout_seconds=7200.0))
    bench.finish_drain(drain_id)
    capsys.readouterr()
    assert bench.run_export() == 2
    error = capsys.readouterr().err
    assert "alpha (job 1): agent_timeout_shortened" in error
    assert "beta (job 2): official_agent_timeout_seconds" in error
    assert not bench.out.exists() or not any(bench.out.iterdir())


def retag(bench: Bench, job_id: int, prefix: str, value: str | None) -> None:
    """Replace (or with None remove) a tag of a job in the database, as a hand edit would."""
    job = bench.store.get_job(job_id)
    tags = [tag for tag in json.loads(job.tags_json) if not tag.startswith(prefix)]
    tags += [] if value is None else [prefix + value]
    with sqlite3.connect(bench.paths.db_path) as connection:
        connection.execute("UPDATE jobs SET tags_json = ? WHERE id = ?", (json.dumps(tags), job_id))


def test_41_export_refuses_what_the_import_did_not_record(
    bench: Bench, capsys: pytest.CaptureFixture[str]
) -> None:
    names = ["a1", "a2", "a3", "a4", "a5", "a6", "a7", "a8"]
    write_41_tasks(bench, *names)
    commit = bench.commit()
    bench.fake.docker(images={k: v for name in names for k, v in images_of(name, commit).items()})
    assert bench.run_import("--version", "4.1") == 0
    official, tools = import_terminal_bench.OFFICIAL_TIMEOUT_TAG, import_terminal_bench.TOOLS_TAG
    retag(bench, 1, official, None)
    retag(bench, 2, official, "8h")
    retag(bench, 3, official, "0")
    retag(bench, 4, official, "1800")  # the job's limit is 3600, not min(1800, 3600)
    retag(bench, 5, tools, None)
    retag(bench, 6, tools, '{"mcp_servers": "x", "skills": false}')
    drain_id = bench.start_drain()
    # A shortening that is not a boolean, and settings that differ from the record.
    bench.attempt(drain_id, 7, "correct", changes=facts_41(agent_timeout_shortened=1))
    bench.attempt(drain_id, 8, "correct", changes=facts_41(task_tools_not_given=TOOLS))
    bench.finish_drain(drain_id)
    capsys.readouterr()
    assert bench.run_export() == 2
    lines = [line.strip() for line in capsys.readouterr().err.splitlines()[1:]]
    assert [line.partition(" (job")[0] for line in lines] == names
    for line in lines[:3]:
        assert "does not record a valid official time limit" in line
    assert "is not the shorter of its official one and 3600" in lines[3]
    for line in lines[4:6]:
        assert "does not record the settings it was not given" in line
    assert "agent_timeout_shortened" in lines[6] and "task_tools_not_given" in lines[7]
    assert not bench.out.exists() or not any(bench.out.iterdir())


def test_2_1_does_not_read_the_tags_of_4_1(run: Bench) -> None:
    retag(run, 1, import_terminal_bench.OFFICIAL_TIMEOUT_TAG, "nonsense")
    drain_id = run.start_drain()
    run.attempt(drain_id, 1, "correct")
    run.finish_drain(drain_id)
    assert run.run_export() == 0


def test_every_task_that_does_not_fit_is_named(
    bench: Bench, capsys: pytest.CaptureFixture[str]
) -> None:
    bench.fake.docker(images={**IMAGES, "arm:1": {**IMAGES[IMAGE], "Architecture": "arm64"}})
    bench.write("good")
    bench.write("absent", toml=TASK_TOML.replace(IMAGE, "absent:1"))
    bench.write("arm", toml=TASK_TOML.replace(IMAGE, "arm:1"))
    bench.write("gpu", toml=TASK_TOML + "gpus = 1\n")
    bench.write("no-limit", toml=TASK_TOML.replace("[agent]\ntimeout_sec = 900.0\n", ""))
    bench.write("renamed", name="terminal-bench/other")
    bench.write("broken", toml=f"x = {GRADING_SENTINEL}\n")
    (bench.tasks / "empty").mkdir()
    (bench.tasks / "empty" / "notes.txt").write_text("no task\n", encoding="utf-8")
    (bench.tasks / "link").symlink_to("good")
    bench.commit()
    error = refused(bench, capsys)
    lines = [line.strip().partition(":")[0] for line in error.splitlines()[1:]]
    assert lines == ["absent", "arm", "broken", "empty", "gpu", "link", "no-limit", "renamed"]
    assert not any(sentinel in error for sentinel in SENTINELS)


def test_a_task_is_registered_once_for_each_run(
    three: Bench, capsys: pytest.CaptureFixture[str]
) -> None:
    assert three.run_import("--task-ids", "alpha,beta") == 0
    error = refused(three, capsys)
    assert "already has: alpha, beta" in error
    assert three.run_import("--task-ids", "gamma") == 0
    assert three.run_import(run="tb-2") == 0
    three.commit()
    three.write("delta")
    three.commit()
    assert "another commit" in refused(three, capsys, "--task-ids", "delta")


def test_ids_that_differ_only_in_case_are_refused(
    three: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Entry:
        def __init__(self, name: str) -> None:
            self.name = name

        def is_dir(self) -> bool:
            return True

    class Listing(list):  # type: ignore[type-arg]
        def __enter__(self) -> Listing:
            return self

        def __exit__(self, *_exc: object) -> None: ...

    # The file system of this machine may not hold both.
    monkeypatch.setattr(
        import_terminal_bench.os, "scandir", lambda _path: Listing([Entry("beta"), Entry("Beta")])
    )
    with pytest.raises(
        import_terminal_bench.TerminalBenchImportError, match="only in case"
    ) as info:
        import_terminal_bench.select_tasks(three.tasks, version="2.1")
    assert "Beta:" in str(info.value) and "beta:" in str(info.value)


def _modify(bench: Bench) -> None:
    (bench.tasks / "alpha" / "tests" / "test.sh").write_text("true\n", encoding="utf-8")


def _add(bench: Bench) -> None:
    (bench.tasks / "alpha" / "extra.txt").write_text("x\n", encoding="utf-8")


def _ignore(bench: Bench) -> None:
    (bench.repo / ".gitignore").write_text("*.tmp\n", encoding="utf-8")
    bench.commit()
    (bench.tasks / "alpha" / "extra.tmp").write_text("x\n", encoding="utf-8")


def _hide(bench: Bench) -> None:
    run_git(bench.repo, "update-index", "--assume-unchanged", "tasks/alpha/tests/test.sh")
    _modify(bench)


def _no_git(bench: Bench) -> None:
    shutil.rmtree(bench.repo / ".git")


@pytest.mark.parametrize("change", [_modify, _add, _ignore, _hide, _no_git])
def test_only_an_unchanged_checkout_is_imported(
    three: Bench, capsys: pytest.CaptureFixture[str], change: Callable[[Bench], None]
) -> None:
    change(three)
    error = refused(three, capsys)
    assert ("Git checkout" if change is _no_git else "tasks/alpha/") in error


def test_git_runs_no_program_of_the_user(three: Bench) -> None:
    mark = three.tmp_path / "ran"
    program = three.tmp_path / "program"
    program.write_text(f"#!/bin/sh\nenv >> {mark}\n", encoding="utf-8")
    program.chmod(0o755)
    run_git(three.repo, "config", "core.fsmonitor", str(program))
    assert three.run_import() == 0
    assert not mark.exists()


def test_missing_images_are_listed_and_nothing_else_happens(
    bench: Bench, capsys: pytest.CaptureFixture[str]
) -> None:
    bench.fake.docker(images={**IMAGES, "arm:1": {**IMAGES[IMAGE], "Architecture": "arm64"}})
    bench.write("alpha")
    bench.write("beta", "gamma", toml=TASK_TOML.replace(IMAGE, "absent:1"))
    bench.write("delta", toml=TASK_TOML.replace(IMAGE, "arm:1"))
    bench.write(EXCLUDED[0], toml=TASK_TOML.replace(IMAGE, "excluded:1"))
    assert bench.command("--list-missing-images") == 0
    output = capsys.readouterr()
    assert output.out.splitlines() == ["absent:1", "arm:1"]
    assert "linux/arm64" in output.err
    commands = {tuple(e["argv"][:2]) for e in bench.fake.records() if e["kind"] == "docker"}
    assert commands == {("image", "inspect")}
    assert bench.store.list_jobs() == []


def test_a_silent_docker_does_not_look_like_missing_images(
    three: Bench, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = three.tmp_path / "broken"
    broken.mkdir()
    (broken / "docker").write_text("#!/bin/sh\necho 'Cannot connect' >&2\nexit 1\n")
    (broken / "docker").chmod(0o755)
    monkeypatch.setenv("PATH", f"{broken}:{os.environ['PATH']}")
    assert three.command("--list-missing-images") == 2
    output = capsys.readouterr()
    assert output.out == "" and "Cannot connect" in output.err


# --- from the tasks to the export ----------------------------------------------------------


def test_import_drain_export_without_a_leak(
    three: Bench, capsys: pytest.CaptureFixture[str]
) -> None:
    agent, seen_path = three.tmp_path / "agent.py", three.tmp_path / "seen.jsonl"
    agent.write_text(AGENT % (str(seen_path), EVENTS), encoding="utf-8")
    script = three.fake.here / "fake-docker"
    text, last = script.read_text(encoding="utf-8"), "    os.execvpe(args[0], args, env)\n"
    assert text.count(last) == 1
    swap = (
        '    at = [i for i, arg in enumerate(args) if arg.endswith("/commandagent")]\n'
        f"    if at:\n        args[at[0] : at[0] + 1] = [sys.executable, {str(agent)!r}]\n"
    )
    script.write_text(text.replace(last, swap + last), encoding="utf-8")

    assert three.run_import("--task-ids", "alpha,beta") == 0
    outcome = three.harbor.drain()
    assert outcome.processed == 2, [job.last_error for job in three.store.list_jobs()]
    assert three.run_export() == 0
    rows, summary = three.exported()
    for name in ("alpha", "beta"):
        row = rows[name]
        assert (row["status"], row["outcome"], row["reward"]) == ("ok", "correct", 1.0)
        assert row["isolated"] is True and row["harbor_version"] == HARBOR_VERSION
        assert row["agent_reported_prompt_tokens"] == 200
        attempt = three.store.get_attempt(row["job_id"], 1)
        assert row["prompt_tokens"] == attempt.prompt_tokens
        assert (three.out / "runs" / name / "events.jsonl").read_text("utf-8") == EVENTS
    assert summary["isolated"] is True

    # What the agent could see, the database, the artifacts and the export.
    seen = [json.loads(line) for line in seen_path.read_text(encoding="utf-8").splitlines()]
    assert len(seen) == 2
    # The fake containers share one folder, so the second agent finds what the grading of the
    # first task left there.  That, and nothing else, is taken out.
    left = [name for name in seen[1]["files"] if "/work/tests/" in name]
    assert [name for name in seen[0]["files"] if "/work/tests/" in name] == []
    for name in left:
        del seen[1]["files"][name]
    assert all("--prompt=Write the answer file.\n" in item["argv"] for item in seen)
    texts = {"output": "".join(capsys.readouterr()), "agent": json.dumps(seen)}
    for entry in three.fake.records():
        if entry["kind"] == "step" and entry["name"] in ("agent", "harbor"):
            texts[f"step {entry['name']}"] = json.dumps(entry)
    for folder in (three.paths.state_root, three.out):
        for path in folder.rglob("*"):
            if path.is_file():
                texts[str(path)] = path.read_bytes().decode("utf-8", errors="replace")
    for path in three.paths.db_path.parent.glob("queue.db*"):
        if path.is_file():
            texts[str(path)] = path.read_bytes().decode("utf-8", errors="replace")
    hidden = (*SENTINELS, *SECRETS.values())
    assert [name for name, text in texts.items() if any(item in text for item in hidden)] == []


def test_agent_env_is_registered_and_recorded(
    three: Bench, capsys: pytest.CaptureFixture[str]
) -> None:
    name = "COMMANDAGENT_EARLY_LOW_BUDGET_NOTICE"
    assert "accepted: " + name in refused(three, capsys, "--agent-env=HF_TOKEN=x")
    assert three.run_import("--task-ids=alpha", f"--agent-env={name}=once") == 0
    outcome = three.harbor.drain()
    assert outcome.processed == 1, [job.last_error for job in three.store.list_jobs()]
    steps = [
        json.dumps(entry)
        for entry in three.fake.records()
        if entry["kind"] == "step" and entry["name"] == "agent"
    ]
    assert len(steps) == 1 and name in steps[0]

    assert three.run_import("--task-ids=beta", run="tb-2") == 0
    given, plain = three.store.list_jobs()
    assert json.loads(given.extra_env_json) == {name: "once"}
    assert plain.extra_env_json is None

    assert three.run_export() == 0
    _rows, summary = three.exported()
    assert summary["agent_env"] == {name: "once"}
    three.out = three.tmp_path / "export-2"
    assert three.run_export("tb-2") == 0
    assert "agent_env" not in three.exported()[1]


@pytest.mark.parametrize("value", RETRY_VALUES)
def test_retry_reasoning_effort_reaches_the_job(three: Bench, value: str) -> None:
    assert three.run_import("--task-ids=alpha", f"--agent-env={RETRY}={value}") == 0
    (job,) = three.store.list_jobs()
    assert json.loads(job.extra_env_json) == {RETRY: value}


@pytest.mark.parametrize(
    "value", ["LOW", " low", "low ", " low ", "", " \t ", "hidden-level", "low\x1b"]
)
def test_retry_reasoning_effort_refuses_other_values(
    three: Bench, capsys: pytest.CaptureFixture[str], value: str
) -> None:
    before = len(three.store.list_jobs())
    capsys.readouterr()
    assert three.run_import("--task-ids=alpha", f"--agent-env={RETRY}={value}") == 2
    output = capsys.readouterr()
    # The whole message: a part of it such as ", low" would hide a value that was echoed.
    assert output.err == (
        f"[queue import-terminal-bench] ERROR: --agent-env: {RETRY} must be one of: "
        "none, minimal, low, medium, high, xhigh, max\n"
    )
    assert output.out == ""
    assert len(three.store.list_jobs()) == before


def test_retry_reasoning_effort_is_recorded_in_the_summary(three: Bench) -> None:
    assert three.run_import("--task-ids=alpha", f"--agent-env={RETRY}=xhigh") == 0
    drain_id = three.start_drain()
    three.attempt(drain_id, 1, "correct")
    three.finish_drain(drain_id)
    assert three.run_export() == 0
    assert three.exported()[1]["agent_env"] == {RETRY: "xhigh"}


# --- export ------------------------------------------------------------------------------


@pytest.fixture
def run(bench: Bench) -> Bench:
    bench.write(*(f"task-{number}" for number in range(1, 9)))
    bench.commit()
    assert bench.run_import("--max-attempts", "3") == 0
    return bench


def test_export_tells_the_outcomes_apart(run: Bench) -> None:
    drain_id = run.start_drain()
    run.attempt(drain_id, 1, "correct")
    run.attempt(drain_id, 2, "correct", timed_out=True)
    run.attempt(drain_id, 3, "incorrect")
    run.attempt(drain_id, 4, "incorrect", timed_out=True)
    run.attempt(drain_id, 5, "scoring_failed")
    run.attempt(drain_id, 6, "failed", changes={"isolated": False})
    run.claim(drain_id, 7)
    run.store.complete_attempt(
        7, 1, target_status="failed", attempt_status="interrupted", last_error="interrupted"
    )
    run.finish_drain(drain_id, concurrency=4)
    assert run.run_export() == 0
    rows, summary = run.exported()
    assert {
        name: (row["status"], row["outcome"], row["agent_timed_out"], row["reward"])
        for name, row in rows.items()
    } == {
        "task-1": ("ok", "correct", False, 1.0),
        "task-2": ("ok", "correct", True, 1.0),
        "task-3": ("failed", "incorrect", False, 0.0),
        "task-4": ("timeout", "incorrect", True, 0.0),
        "task-5": ("failed", "scoring_failed", False, None),
        "task-6": ("failed", "failed", False, None),
        "task-7": ("aborted", "aborted", None, None),
    }
    assert (rows["task-1"]["stop_reason"], rows["task-7"]["stop_reason"]) == ("completed", None)
    limits = ("agent_timeout_seconds", "official_agent_timeout_seconds")
    assert [rows["task-1"][name] for name in limits] == [900, 900.0]
    expected = {
        "batch_id": RUN,
        "total_manifest_tasks": 8,
        "completed_tasks": 7,
        "succeeded": 2,
        "failed": 4,
        "timed_out": 1,
        "aborted": 1,
        "unstarted": 1,
        "concurrency": 4,
        "estimated_cost_usd": 1.5,
        "wall_s": 60.0,
        "benchmark": "terminal-bench",
        "benchmark_version": "2.1",
        "benchmark_commit": run_git(run.repo, "rev-parse", "HEAD").stdout.strip(),
        "harbor_version": HARBOR_VERSION,
        "excluded_tasks": EXCLUDED,
        "scope": "partial",
        "ungraded": 4,
        "outcomes": {
            **{"correct": 2, "incorrect": 2, "scoring_failed": 1},
            **{"failed": 1, "aborted": 1},
        },
        "score_without_excluded": {"correct": 2, "tasks": 8, "score": 0.25},
        "score_all_tasks": {"correct": None, "tasks": None, "score": None},
        "isolated": False,  # not every attempt came to the isolation
        "comparable_to_official_leaderboard": False,
        "agent_timeout_seconds": {"min": 900, "max": 900},
    }
    assert {name: summary[name] for name in expected} == expected
    for path in run.out.rglob("*"):
        assert not path.is_file() or GRADING_SENTINEL not in path.read_text(encoding="utf-8")
    assert not (run.out / "patches").exists()


def test_the_keys_of_the_other_export_stay(run: Bench) -> None:
    drain_id = run.start_drain()
    run.attempt(drain_id, 1, "correct")
    run.finish_drain(drain_id)
    loaded = export_swebench._load_run(
        run.store,
        RUN,
        run_tag=import_terminal_bench.RUN_TAG,
        task_tag=import_terminal_bench.TASK_TAG,
    )
    other = export_swebench._summary(loaded, RUN, [])
    assert run.run_export() == 0
    _rows, summary = run.exported()
    assert list(summary)[: len(other)] == list(other)
    assert {name: type(summary[name]) for name in ("patches", "drains", "datasets")} == {
        "patches": dict,
        "drains": list,
        "datasets": list,
    }


@pytest.mark.parametrize(("missing", "excluded"), [(0, 2), (1, 2), (0, 1)])
def test_both_denominators(bench: Bench, missing: int, excluded: int) -> None:
    """Only all 89 tasks of the version give a score over all tasks."""
    bench.write(*(f"task-{number:02}" for number in range(87 - missing)), *EXCLUDED[:excluded])
    bench.commit()
    assert bench.run_import() == 0
    drain_id = bench.start_drain()
    bench.attempt(drain_id, 1, "correct")
    bench.finish_drain(drain_id)
    assert bench.run_export() == 0
    _rows, summary = bench.exported()
    tasks = 87 - missing
    assert summary["score_without_excluded"] == {
        **{"correct": 1, "tasks": tasks, "score": round(1 / tasks, 6)}
    }
    complete = (missing, excluded) == (0, 2)
    full = {"correct": 1, "tasks": 89, "score": round(1 / 89, 6)}
    part = {"correct": None, "tasks": None, "score": None}
    assert summary["score_all_tasks"] == (full if complete else part)
    assert summary["scope"] == ("full" if complete else "partial")
    assert (summary["isolated"], summary["concurrency"]) == (True, None)


def test_the_latest_finished_attempt_counts(run: Bench) -> None:
    drain_id = run.start_drain()
    run.attempt(drain_id, 1, "incorrect")
    run.store.retry_job(1)
    run.attempt(drain_id, 1, "correct")
    # An attempt that a crash cut is not a wrong answer.
    run.claim(drain_id, 2)
    run.store.reconcile_orphans(process_probe=lambda _metadata: PROCESS_STOPPED)
    assert run.run_export() == 0
    rows, summary = run.exported()
    assert (rows["task-1"]["attempt"], rows["task-1"]["outcome"]) == (2, "correct")
    assert (rows["task-2"]["status"], summary["retried_tasks"]) == ("aborted", 1)


def test_an_attempt_that_failed_before_its_preparation_needs_no_result(run: Bench) -> None:
    drain_id = run.start_drain()
    run.claim(drain_id, 1)
    run.store.complete_attempt(1, 1, target_status="failed", last_error="no runner")
    run.finish_drain(drain_id)
    assert run.run_export() == 0
    rows, summary = run.exported()
    assert (rows["task-1"]["outcome"], rows["task-1"]["isolated"]) == ("failed", None)
    assert summary["isolated"] is False


def test_a_reward_of_an_attempt_that_failed_after_the_grading_does_not_count(run: Bench) -> None:
    drain_id = run.start_drain()
    run.attempt(drain_id, 1, "failed", changes={"reward": 1.0})
    run.finish_drain(drain_id)
    assert run.run_export() == 0
    rows, summary = run.exported()
    row = rows["task-1"]
    assert (row["status"], row["outcome"], row["reward"]) == ("failed", "failed", None)
    assert (summary["outcomes"]["correct"], summary["ungraded"]) == (0, 8)


def test_tokens_are_what_the_agent_reported_or_unknown(run: Bench) -> None:
    cases: list[tuple[str | None, str, tuple[int | None, int | None]]] = [
        (EVENTS, "log\n", (200, 14)),
        (None, "log\n", (None, None)),
        (EVENTS + '{"event": "provi', "log\n", (None, None)),
        (EVENTS + "not json\n", "log\n", (None, None)),
        (EVENTS, "log\n[events.jsonl truncated to 67108864 bytes]\n", (None, None)),
        (EVENTS + json.dumps({**TURN, "eval_count": None}) + "\n", "log\n", (300, None)),
        ('{"event": "end"}\n', "log\n", (None, None)),
    ]
    drain_id = run.start_drain()
    for job_id, (events, log, _expected) in enumerate(cases, start=1):
        run.attempt(drain_id, job_id, "correct", events=events, log=log)
    run.finish_drain(drain_id)
    assert run.run_export() == 0
    rows, summary = run.exported()
    names = ("agent_reported_prompt_tokens", "agent_reported_completion_tokens")
    found = [tuple(row[name] for name in names) for row in rows.values()]
    assert found == [expected for *_, expected in cases]
    assert {(row["prompt_tokens"], row["completion_tokens"]) for row in rows.values()} == {
        (None, None)
    }
    # One unknown value makes the sum unknown.
    assert summary["agent_reported_tokens"] == {"prompt": None, "completion": None}


def _remove(path: Path) -> None:
    path.unlink()


def _break(path: Path) -> None:
    path.write_text("{", encoding="utf-8")


def _link(path: Path) -> None:
    path.rename(path.with_name("other.json"))
    path.symlink_to("other.json")


def _edit(**changes: Any) -> Callable[[Path], None]:
    def edit(path: Path) -> None:
        path.write_text(json.dumps({**json.loads(path.read_text()), **changes}), encoding="utf-8")

    return edit


def refused_export(run: Bench, capsys: pytest.CaptureFixture[str]) -> dict[str, str]:
    """Export, expect that nothing is written, and return the reason for each task."""
    capsys.readouterr()
    assert run.run_export() == 2
    error = capsys.readouterr().err
    assert GRADING_SENTINEL not in error
    assert not run.out.exists()
    reasons = (line.strip().partition(" (job ") for line in error.splitlines()[1:])
    return {name: reason for name, _, reason in reasons}


def test_nothing_is_written_when_a_result_is_not_as_recorded(
    run: Bench, capsys: pytest.CaptureFixture[str]
) -> None:
    damages = [_remove, _break, _link, _edit(reward=2.0), _edit(isolated=False), _edit(outcome="x")]
    drain_id = run.start_drain()
    for job_id, damage in enumerate(damages, start=1):
        damage(run.attempt(drain_id, job_id, "correct") / "harbor_result.json")
    _remove(run.attempt(drain_id, 7, "failed") / "harbor_result.json")
    run.attempt(drain_id, 8, "incorrect")
    run.finish_drain(drain_id)
    assert list(refused_export(run, capsys)) == [f"task-{number}" for number in range(1, 8)]


def test_a_result_that_contradicts_the_attempt_is_refused(
    bench: Bench, capsys: pytest.CaptureFixture[str]
) -> None:
    cases: list[tuple[str, dict[str, Any], str]] = [
        ("correct", {"reward": 0.5}, "reward"),
        ("incorrect", {"reward": 1}, "reward"),
        ("incorrect", {"reward": None}, "reward"),
        ("scoring_failed", {"reward": 1}, "reward"),
        ("correct", {"outcome": "incorrect", "reward": 0}, "outcome"),
        ("incorrect", {"outcome": "failed", "reward": None}, "outcome"),
        ("failed", {"outcome": "scoring_failed"}, "outcome"),
        ("incorrect", {"agent_timed_out": True}, "agent_timed_out"),
        ("correct", {"task_id": "case-00"}, "task_id"),
        ("correct", {"benchmark_version": "4.1"}, "benchmark_version"),
        ("correct", {"isolated": None}, "isolated"),
        ("correct", {"agent_timeout_seconds": 60}, "agent_timeout_seconds"),
        # The task was changed between the import and the drain.
        (
            "correct",
            {"official_agent_timeout_seconds": 1800.0},
            "official_agent_timeout_seconds",
        ),
    ]
    names = [f"case-{number:02}" for number in range(1, len(cases) + 1)]
    bench.write(*names)
    bench.commit()
    assert bench.run_import() == 0
    drain_id = bench.start_drain()
    for job_id, (outcome, changes, _fact) in enumerate(cases, start=1):
        bench.attempt(drain_id, job_id, outcome, changes=changes)
    bench.finish_drain(drain_id)
    reasons = refused_export(bench, capsys)
    assert list(reasons) == names
    for reason, (*_, fact) in zip(reasons.values(), cases, strict=True):
        assert f": {fact} in harbor_result.json contradicts the attempt" in reason


def test_a_run_has_one_commit_and_each_task_once(
    run: Bench, capsys: pytest.CaptureFixture[str]
) -> None:
    job = run.store.get_job(1)
    names = ("target_mode", "target_container", "data_policy", "prompt", "agent_harness")
    fields = {name: job[name] for name in (*names, "timeout_seconds")}
    tags = json.loads(job.tags_json)
    twin = run.store.create_job(**fields, tags_json=tags)
    assert run.run_export() == 2
    assert f"task-1 (job 1), task-1 (job {twin})" in capsys.readouterr().err
    changed = [tag if "commit=" not in tag else "terminal-bench:commit=" + "0" * 40 for tag in tags]
    changed[0] = "terminal-bench:task=other"
    run.store.update_job(twin, tags_json=changed)
    assert run.run_export() == 2
    assert "exactly one commit" in capsys.readouterr().err
    assert run.run_export("nothing") == 2


def test_2_1_rows_and_summary_keep_their_keys(run: Bench) -> None:
    drain_id = run.start_drain()
    run.attempt(drain_id, 1, "correct")
    run.finish_drain(drain_id)
    assert run.run_export() == 0
    rows, summary = run.exported()
    assert not {"agent_timeout_shortened", "task_tools_not_given"} & set(rows["task-1"])
    assert summary["agent_timeout_policy"] == "official"
    for name in ("agent_timeout_cap_seconds", "agent_timeout_shortened_tasks"):
        assert name not in summary
    job = run.store.list_jobs()[0]
    assert not any("official-agent-timeout" in tag for tag in json.loads(job.tags_json))


# --- the package registries (Issue #147) -----------------------------------------------------

NETWORK = ("--agent-network", "package-registries")
NETWORK_TAG = "terminal-bench:agent-network=package-registries@1"
SETTING = {"policy": "package-registries", "list_version": 1}


def request_line(outcome: str = "allowed", reason: str | None = None) -> dict[str, Any]:
    return {
        "time": "2027-01-01T00:00:01Z",
        "method": "GET",
        "url": "http://name:pw@deb.debian.org/debian/pool/x.deb?token=1",
        "redirects": ["http://deb.debian.org/debian/y.deb#token=2"],
        "status": 200,
        "bytes": 10,
        "sha256": "0" * 64,
        "outcome": outcome,
        "reason": reason,
        "client_note": GRADING_SENTINEL,
    }


def fetched(
    bench: Bench, drain_id: int, job_id: int, outcome: str = "correct", **counts: Any
) -> Path:
    """Record an attempt with one allowed and one refused request."""
    network = {
        **SETTING,
        **{"requests": 2, "allowed": 1, "refused": 1, "failed": 0, "cut": 0},
        **{"reasons": {"host": 1}, "bytes_down": 10, "log_truncated": False, "log_write_errors": 0},
        **counts,
    }
    changes = {"isolated": False, "agent_network": network}
    folder = bench.attempt(drain_id, job_id, outcome, changes=changes)
    lines = [request_line(), request_line("refused", "host")]
    (folder / "package_requests.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    return folder


def test_the_agent_network_is_recorded_in_the_row_and_a_tag(three: Bench) -> None:
    assert three.run_import(*NETWORK) == 0
    for job in three.store.list_jobs():
        assert json.loads(job.harness_options_json)["harbor"]["agent_network"] == SETTING
        assert json.loads(job.tags_json)[-1] == NETWORK_TAG
        HarborRunner.check_job(job)


@pytest.mark.parametrize("extra", ["--extra-arg=--offline", "--extra-arg=--offline=true"])
def test_the_agent_network_needs_the_cloud_policy_and_no_offline(
    three: Bench, capsys: pytest.CaptureFixture[str], extra: str
) -> None:
    assert "--offline" in refused(three, capsys, *NETWORK, extra)
    required = ["--run-name", RUN, "--commandagent-bin", str(three.binary)]
    assert three.command(*required, *NETWORK) == 2
    assert "cloud_allowed" in capsys.readouterr().err
    assert three.store.list_jobs() == []


@pytest.mark.parametrize("first", [(), NETWORK])
def test_one_run_has_one_agent_network(
    three: Bench, capsys: pytest.CaptureFixture[str], first: tuple[str, ...]
) -> None:
    second = () if first else NETWORK
    assert three.run_import("--task-ids", "alpha", *first) == 0
    assert "another --agent-network" in refused(three, capsys, "--task-ids", "beta", *second)
    assert three.run_import("--task-ids", "beta", *first) == 0
    assert three.run_import("--task-ids", "beta", *second, run="other") == 0


def test_the_export_has_the_counts_and_a_redacted_list(three: Bench) -> None:
    assert three.run_import(*NETWORK) == 0
    drain_id = three.start_drain()
    fetched(three, drain_id, 1)
    # The attempt broke before the relay gave its counts.
    changes = {"isolated": False, "agent_network": SETTING}
    three.attempt(drain_id, 2, "failed", changes=changes)
    three.finish_drain(drain_id)
    assert three.run_export() == 0
    rows, summary = three.exported()
    assert rows["alpha"]["isolated"] is False
    assert rows["alpha"]["agent_network"]["refused"] == 1
    assert {row["agent_network"]["list_version"] for row in rows.values()} == {1}
    assert rows["beta"]["agent_network"]["requests"] is None
    network = summary["agent_network"]
    assert {name: network[name] for name in SETTING} == SETTING
    assert (network["requests"], network["allowed"], network["reasons"]) == (2, 1, {"host": 1})
    assert network["tasks_with_requests"] == 1
    assert network["tasks_without_counts"] == ["beta"]
    assert summary["comparable_to_default_agent_network"] is False
    (path,) = three.out.rglob("package_requests.jsonl")
    assert (path.parent.name, path.parent.parent.name) == ("alpha", "runs")
    text = path.read_text(encoding="utf-8")
    assert [json.loads(line)["outcome"] for line in text.splitlines()] == ["allowed", "refused"]
    assert "deb.debian.org/debian/pool/x.deb" in text
    for hidden in ("token", "name", "w@", GRADING_SENTINEL):
        assert hidden not in text
    assert (path.parent / "events.jsonl").read_text(encoding="utf-8") == EVENTS


def test_an_export_refuses_counts_that_the_records_do_not_show(
    bench: Bench, capsys: pytest.CaptureFixture[str]
) -> None:
    names = [f"case-{number}" for number in range(1, 10)]
    bench.write(*names)
    bench.commit()
    assert bench.run_import(*NETWORK) == 0
    drain_id = bench.start_drain()
    fetched(bench, drain_id, 1, requests=3, allowed=2)
    fetched(bench, drain_id, 2, reasons={"other": 1})
    _remove(fetched(bench, drain_id, 3) / "package_requests.jsonl")
    fetched(bench, drain_id, 4, list_version=2)
    bench.attempt(drain_id, 5, "correct")  # says that the agent was isolated
    changes = {"isolated": False, "agent_network": SETTING}
    bench.attempt(drain_id, 6, "correct", changes=changes)  # graded without counts
    _edit(isolated=True)(fetched(bench, drain_id, 7) / "harbor_result.json")
    fetched(bench, drain_id, 8, list_version=True)
    fetched(bench, drain_id, 9, list_version=1.0)
    bench.finish_drain(drain_id)
    assert list(refused_export(bench, capsys)) == names


def test_an_export_refuses_two_agent_networks_in_one_run(
    three: Bench, capsys: pytest.CaptureFixture[str]
) -> None:
    assert three.run_import() == 0
    job = three.store.get_job(1)
    options = json.loads(job.harness_options_json)
    options["harbor"]["agent_network"] = SETTING
    tags = [*json.loads(job.tags_json), NETWORK_TAG]
    three.store.update_job(1, tags_json=tags)
    assert three.run_export() == 2
    assert "in one way" in capsys.readouterr().err
    three.store.update_job(1, harness_options_json=options)
    assert three.run_export() == 2
    assert "exactly one network" in capsys.readouterr().err
    assert not three.out.exists()


def test_a_full_request_list_can_be_exported() -> None:
    # The shortest secret has 6 characters and becomes "[redacted]", which has 10.
    assert RelayLimits().max_log_bytes * 10 / 6 < MAX_EVENTS_BYTES


def test_an_export_without_the_registries_has_nothing_of_them(run: Bench) -> None:
    drain_id = run.start_drain()
    run.attempt(drain_id, 1, "correct")
    run.finish_drain(drain_id)
    assert run.run_export() == 0
    rows, summary = run.exported()
    assert "agent_network" not in {*rows["task-1"], *summary}
    assert "comparable_to_default_agent_network" not in summary
    assert not list(run.out.rglob("package_requests.jsonl"))


# --- review leftovers (Issue #151) -----------------------------------------------------------


@pytest.mark.parametrize(
    ("toml", "skills"),
    [(TOML_41, 0), (TOML_41_TOOLS, 1)],
)
def test_41_export_refuses_tools_whose_skills_is_an_int(
    bench: Bench, capsys: pytest.CaptureFixture[str], toml: str, skills: int
) -> None:
    write_41_tasks(bench, "alpha", toml=toml)
    commit = bench.commit()
    bench.fake.docker(images=images_of("alpha", commit))
    assert bench.run_import("--version", "4.1") == 0
    drain_id = bench.start_drain()
    tools = {"mcp_servers": ["claims-db"] if skills else [], "skills": skills}
    bench.attempt(drain_id, 1, "correct", changes=facts_41(task_tools_not_given=tools))
    bench.finish_drain(drain_id)
    reasons = refused_export(bench, capsys)
    assert list(reasons) == ["alpha"]
    assert "task_tools_not_given" in reasons["alpha"]


@pytest.mark.parametrize(
    ("toml", "skills"),
    [(TOML_41, 0), (TOML_41_TOOLS, 1)],
)
def test_41_export_compares_the_tools_of_the_record_and_the_result_by_type(
    bench: Bench, capsys: pytest.CaptureFixture[str], toml: str, skills: int
) -> None:
    write_41_tasks(bench, "alpha", toml=toml)
    commit = bench.commit()
    bench.fake.docker(images=images_of("alpha", commit))
    assert bench.run_import("--version", "4.1") == 0
    drain_id = bench.start_drain()
    recorded_tools = TOOLS if skills else NO_TOOLS
    folder = bench.attempt(
        drain_id, 1, "correct", changes=facts_41(task_tools_not_given=recorded_tools)
    )
    tools = {"mcp_servers": ["claims-db"] if skills else [], "skills": skills}
    _edit(task_tools_not_given=tools)(folder / "harbor_result.json")
    bench.finish_drain(drain_id)
    reasons = refused_export(bench, capsys)
    assert list(reasons) == ["alpha"]
    assert "not what the attempt recorded" in reasons["alpha"]


def test_41_export_reports_too_many_digits_in_the_official_time_limit(
    bench: Bench, capsys: pytest.CaptureFixture[str]
) -> None:
    write_41_tasks(bench, "alpha")
    commit = bench.commit()
    bench.fake.docker(images=images_of("alpha", commit))
    assert bench.run_import("--version", "4.1") == 0
    retag(bench, 1, import_terminal_bench.OFFICIAL_TIMEOUT_TAG, "9" * 5000)
    drain_id = bench.start_drain()
    bench.attempt(drain_id, 1, "correct", changes=facts_41())
    bench.finish_drain(drain_id)
    reasons = refused_export(bench, capsys)
    assert list(reasons) == ["alpha"]
    assert "does not record a valid official time limit" in reasons["alpha"]


def test_export_reports_too_many_digits_in_the_package_list_version(
    three: Bench, capsys: pytest.CaptureFixture[str]
) -> None:
    assert three.run_import(*NETWORK) == 0
    retag(three, 1, "terminal-bench:agent-network=", "package-registries@" + "9" * 5000)
    capsys.readouterr()
    assert three.run_export() == 2
    err = capsys.readouterr().err
    assert "does not state the network of its agent in one way" in err
    assert not three.out.exists()


# --- the time limit passed to CommandAgent (Issue #161) ---------------------------------------


def config_cap(job: Any) -> int:
    options = json.loads(job.harness_options_json)
    preset = tomllib.loads(options["config_toml"])["preset"][options["preset"]]
    return preset["step_wall_clock_cap_secs"]


def capture_agent(bench: Bench) -> Path:
    """Put the recording agent in place of the CommandAgent binary of ``bench``."""
    agent, seen = bench.tmp_path / "agent.py", bench.tmp_path / "seen.jsonl"
    agent.write_text(AGENT % (str(seen), EVENTS), encoding="utf-8")
    script = bench.fake.here / "fake-docker"
    text, last = script.read_text(encoding="utf-8"), "    os.execvpe(args[0], args, env)\n"
    assert text.count(last) == 1
    swap = (
        '    at = [i for i, arg in enumerate(args) if arg.endswith("/commandagent")]\n'
        f"    if at:\n        args[at[0] : at[0] + 1] = [sys.executable, {str(agent)!r}]\n"
    )
    script.write_text(text.replace(last, swap + last), encoding="utf-8")
    return seen


def test_2_1_config_gives_each_task_its_own_limit(bench: Bench) -> None:
    bench.write("alpha")
    bench.write("beta", toml=TASK_TOML.replace("900.0", "1800.5"))
    bench.commit()
    assert bench.run_import() == 0
    beta, alpha = bench.store.list_jobs()
    assert (alpha.timeout_seconds, beta.timeout_seconds) == (900, 1801)
    assert [config_cap(job) for job in (alpha, beta)] == [900, 1801]


def test_41_config_gives_each_task_its_capped_limit(bench: Bench) -> None:
    write_41_tasks(bench, "alpha")
    write_41_tasks(bench, "beta", toml=TOML_41.replace("28800.0", "1800.5"))
    commit = bench.commit()
    bench.fake.docker(images={**images_of("alpha", commit), **images_of("beta", commit)})
    assert bench.run_import("--version", "4.1") == 0
    alpha, beta = bench.store.list_jobs()
    assert (alpha.timeout_seconds, beta.timeout_seconds) == (3600, 1801)
    assert [config_cap(job) for job in (alpha, beta)] == [3600, 1801]


def test_extra_arg_and_agent_env_keep_the_task_limit(bench: Bench) -> None:
    bench.write("alpha")
    bench.write("beta", toml=TASK_TOML.replace("900.0", "1800.5"))
    bench.commit()
    seen_path = capture_agent(bench)
    cap_arg = "--step-wall-clock-cap-secs=120"
    cap_env = "COMMANDAGENT_STEP_WALL_CLOCK_CAP_MS"
    assert (
        bench.run_import(
            "--task-ids", "alpha,beta", f"--extra-arg={cap_arg}", f"--agent-env={cap_env}=120000"
        )
        == 0
    )
    jobs = bench.store.list_jobs()
    assert [job.timeout_seconds for job in jobs] == [1801, 900]
    assert [config_cap(job) for job in jobs] == [1801, 900]
    outcome = bench.harbor.drain()
    assert outcome.processed == 2, [job.last_error for job in jobs]
    seen = [json.loads(line) for line in seen_path.read_text(encoding="utf-8").splitlines()]
    assert len(seen) == 2
    for item, limit in zip(seen, (1801, 900), strict=True):
        config = tomllib.loads(item["config"])
        assert config["preset"]["commandinfer-swebench"]["step_wall_clock_cap_secs"] == limit
        argv = item["argv"]
        assert argv[argv.index("--summary-json") + 1 :] == [cap_arg]
        assert item["env"][cap_env] == "120000"


@pytest.mark.parametrize("agent_env", [None, "once"])
def test_a_full_2_1_run_with_different_limits_exports(
    bench: Bench, capsys: pytest.CaptureFixture[str], agent_env: str | None
) -> None:
    names = [f"task-{number:02}" for number in range(87)]
    bench.write(*names[:44])
    bench.write(*names[44:], toml=TASK_TOML.replace("900.0", "1200.5"))
    bench.write(*EXCLUDED)
    bench.commit()
    notice = "COMMANDAGENT_EARLY_LOW_BUDGET_NOTICE"
    options = [] if agent_env is None else ["--agent-env", f"{notice}={agent_env}"]
    assert bench.run_import(*options) == 0
    jobs = bench.store.list_jobs()
    assert {config_cap(job) for job in jobs} == {900, 1201}
    assert all(config_cap(job) == job.timeout_seconds for job in jobs)
    drain_id = bench.start_drain()
    bench.attempt(drain_id, next(j.id for j in jobs if j.timeout_seconds == 900), "correct")
    bench.finish_drain(drain_id)
    capsys.readouterr()
    assert bench.run_export() == 0
    error = capsys.readouterr().err
    _rows, summary = bench.exported()
    assert summary["scope"] == "full"
    if agent_env is None:
        assert "agent_env" not in summary
    else:
        assert summary["agent_env"] == {notice: agent_env}
        assert "do not have the same --agent-env settings" not in error


# --- the order of the jobs: longest time limit first (Issue #164) -----------------------------


def claim_order(bench: Bench) -> list[str]:
    """The tasks in the order in which the store gives them to a drain."""
    drain_id = bench.start_drain()
    names = []
    while attempt := bench.store.claim_next_job(
        drain_id=drain_id,
        policy_checker=lambda job: (True, ("local-inference",)),
        kev_enabled=False,
        model_name="served",
    ):
        job = bench.store.get_job(attempt.job_id)
        names.append(json.loads(job.harness_options_json)["harbor"]["task"])
    return names


def write_limits(bench: Bench, **limits: float) -> None:
    for name, limit in limits.items():
        bench.write(name, toml=TASK_TOML.replace("900.0", str(limit)))
    bench.commit()


def test_2_1_jobs_start_with_the_longest_limit_then_by_id(bench: Bench) -> None:
    write_limits(bench, alpha=900.0, beta=1800.0, delta=1800.0, gamma=3600.0)
    assert bench.run_import("--priority", "7") == 0
    assert {job.priority for job in bench.store.list_jobs()} == {7}
    assert claim_order(bench) == ["gamma", "beta", "delta", "alpha"]


def test_41_jobs_are_ordered_by_the_capped_limit(bench: Bench) -> None:
    for name, limit in (("alpha", "1800.0"), ("beta", "7200.0"), ("gamma", "28800.0")):
        write_41_tasks(bench, name, toml=TOML_41.replace("28800.0", limit))
    commit = bench.commit()
    names = ("alpha", "beta", "gamma")
    bench.fake.docker(images={k: v for name in names for k, v in images_of(name, commit).items()})
    assert bench.run_import("--version", "4.1", "--priority", "7") == 0
    assert {job.priority for job in bench.store.list_jobs()} == {7}
    # beta and gamma are both cut to the cap, so their own limits do not count.
    assert claim_order(bench) == ["beta", "gamma", "alpha"]


def test_the_limit_counts_by_id_before_the_jobs_are_ordered(bench: Bench) -> None:
    write_limits(bench, alpha=900.0, beta=1200.0, gamma=3600.0)
    assert bench.run_import("--limit", "2") == 0
    assert claim_order(bench) == ["beta", "alpha"]


def test_the_export_does_not_depend_on_the_order_of_registration(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_limits(bench, alpha=900.0, beta=900.0, gamma=900.0)
    assert bench.run_import(run="forward") == 0
    register = import_terminal_bench.register_run
    monkeypatch.setattr(
        import_terminal_bench,
        "register_run",
        lambda store, jobs, **kwargs: register(store, jobs[::-1], **kwargs),
    )
    assert bench.run_import(run="backward") == 0
    assert bench.ids()[3:] == bench.ids()[:3][::-1]
    drain_id = bench.start_drain()
    for job_id, task_id in enumerate(bench.ids(), start=1):
        bench.attempt(drain_id, job_id, "correct" if task_id == "beta" else "incorrect")
    bench.finish_drain(drain_id)
    found = []
    for run_name in ("forward", "backward"):
        bench.out = bench.tmp_path / f"export-{run_name}"
        assert bench.run_export(run_name) == 0
        rows, summary = bench.exported()
        names = ("scope", "total_manifest_tasks", "completed_tasks", "succeeded", "failed")
        scores = ("score_without_excluded", "score_all_tasks")
        found.append((list(rows), {name: summary[name] for name in (*names, *scores)}))
    assert found[0][0] == ["alpha", "beta", "gamma"]
    assert found[0] == found[1]
