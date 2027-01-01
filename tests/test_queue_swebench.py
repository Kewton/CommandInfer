"""SWE-bench import, drain and export through the queue (Issue #55).

Everything is synthetic: temporary Git repositories stand in for the images and the fake
``docker`` of ``test_docker_runner`` runs the commands on this host.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import threading
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from commandinfer.jobqueue import drain as drain_module
from commandinfer.jobqueue import export_swebench, import_swebench
from commandinfer.jobqueue.cli import cmd_queue
from commandinfer.jobqueue.drain import DrainConfigError, run_drain
from commandinfer.jobqueue.lock import QueuePaths, resolve_queue_paths
from commandinfer.jobqueue.provider_session import LaunchOptions
from commandinfer.jobqueue.store import (
    PROCESS_STOPPED,
    RECONCILED_ORPHAN_RUNNING,
    QueueStoreError,
    SqliteQueueStore,
    utc_now,
)
from commandinfer.runners import ImageRunner, RunnerUnavailableError, docker_base
from scripts import swebench_analyze, swebench_eval, swebench_task_runner
from test_docker_runner import (
    docker_argvs,
    init_repo,
    make_elf,
    read_state,
    run_git,
    write_state,
)
from test_drain import (
    DEST_URL,
    RecordingDrainSession,
    RecordingProvider,
    configure_recording_session,
    install_fake_docker,
    write_destinations,
)
from test_drain_concurrency import CallbackRunner, success
from test_drain_providers import CONFIG, RUNPOD_DESTINATION
from test_image_runner import SUBMODULE, add_submodule


class ImageCallbackRunner(CallbackRunner):
    target_modes = frozenset({"repo", "image"})


GOLD = "GOLD-SENTINEL"
# Every column that must not survive, the last two unknown to SWE-bench.
DISCARDED: dict[str, Any] = {
    "patch": f"{GOLD}-patch",
    "test_patch": f"{GOLD}-test-patch",
    "FAIL_TO_PASS": [f"{GOLD}-f2p"],
    "PASS_TO_PASS": json.dumps([f"{GOLD}-p2p"]),
    "hints_text": f"{GOLD}-hints",
    "version": f"{GOLD}-version",
    "environment_setup_commit": f"{GOLD}-setup",
    "created_at": f"{GOLD}-created",
    "unknown_column": {"instance_id": f"{GOLD}-nested", "deep": [f"{GOLD}-deep"]},
    f"{GOLD}-column": 1,
}
ONE, TWO, THREE = "org__one-1", "org__Two-2", "org__three-3"
RUN = "run-1"
PATCH = b"diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-old\n+new\n"
EVENTS = '{"event":"run_stop","stop_reason":"completed"}\n'

# Runs in place of the CommandAgent binary, with the paths of the fake container.
AGENT = """
import json, os, sys
from pathlib import Path

work = Path(sys.argv[sys.argv.index("--cwd") + 1])
seen = {
    "argv": sys.argv[1:],
    "env": dict(os.environ),
    "config": (work / ".commandagent" / "config.toml").read_text(encoding="utf-8"),
    "files": sorted(path.name for path in Path(os.environ["COMMANDAGENT_EVAL_EVENTS"]).parent.iterdir()),
}
with open(%r, "a", encoding="utf-8") as handle:
    handle.write(json.dumps(seen) + "\\n")
with open(work / "README.md", "a", encoding="utf-8") as handle:
    handle.write("fixed\\n")
(work / "scratch.py").write_text("untracked = 1\\n", encoding="utf-8")
Path(os.environ["COMMANDAGENT_EVAL_EVENTS"]).write_text(%r, encoding="utf-8")
"""


def commit(repo: Path, name: str) -> str:
    (repo / name).write_text(name + "\n", encoding="utf-8")
    run_git(repo, "add", "-A")
    run_git(repo, "commit", "-q", "--no-verify", "-m", "SWE-bench")
    return run_git(repo, "rev-parse", "HEAD").stdout.strip()


class Bench:
    """A dataset, its images in the fake Docker, and a queue."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.docker, self.state_path, self.record_path = install_fake_docker(tmp_path)
        self.agent_log = tmp_path / "agent-seen.jsonl"
        agent = tmp_path / "agent.py"
        agent.write_text(AGENT % (str(self.agent_log), EVENTS), encoding="utf-8")
        script = Path(self.docker).resolve()
        text = script.read_text(encoding="utf-8")
        for old, new in (
            (
                'mounts = {m["container"]: m["host"] for m in container.get("mounts", [])}\n',
                '        mounts.update(state.get("rootfs", {}).get(container["image"], {}))\n',
            ),
            (
                "translated = [translate(str(part), mounts) for part in command]\n",
                '        if translated[-1].endswith("\\n") or "--preset" in translated:\n'
                "            at = [i for i, part in enumerate(translated)"
                ' if part.endswith("/commandagent")]\n'
                "            if at:\n"
                f"                translated[at[0] : at[0] + 1] = [sys.executable, {str(agent)!r}]\n",
            ),
        ):
            assert text.count(old) == 1
            text = text.replace(old, old + new)
        script.write_text(text, encoding="utf-8")
        self.binary = tmp_path / "commandagent"
        self.binary.write_bytes(make_elf())
        self.binary.chmod(0o755)
        self.dataset = tmp_path / "tasks.jsonl"
        self.records: list[dict[str, Any]] = []
        self.repos: dict[str, Path] = {}
        self.heads: dict[str, str] = {}
        self.db = tmp_path / "queue.db"

    @property
    def paths(self) -> QueuePaths:
        return resolve_queue_paths(self.db)

    def add_task(self, instance_id: str, *, above: int = 1, image: str | None = None) -> str:
        """Add a task whose image has ``above`` commits on top of ``base_commit``."""
        repo = self.tmp_path / "images" / instance_id
        base = init_repo(repo, extra_files={"id.txt": instance_id})
        head = base
        for number in range(above):
            head = commit(repo, f"setup-{number}.cfg")
        ref = image or swebench_task_runner.derive_swebench_image(instance_id)
        digest = "sha256:" + hashlib.sha256(instance_id.encode()).hexdigest()
        state = read_state(self.state_path)
        state["images"][ref] = {"Id": digest, "Architecture": "amd64", "Os": "linux"}
        state.setdefault("rootfs", {})[digest] = {"/testbed": str(repo)}
        write_state(self.state_path, state)
        record = {
            "instance_id": instance_id,
            "repo": "org/project",
            "base_commit": base,
            "problem_statement": f"Bug \u2028 in {instance_id}\n\n  indented `code` -- ünïcode\n",
            **DISCARDED,
        }
        if image is not None:
            record["image"] = image
        self.records.append(record)
        self.repos[instance_id], self.heads[instance_id] = repo, head
        self.write_dataset()
        return base

    def write_dataset(self) -> None:
        lines = (json.dumps(record, ensure_ascii=False) for record in self.records)
        self.dataset.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def run_import(self, *options: str, run: str = RUN) -> int:
        return cmd_queue(
            ["import-swebench", "--db", str(self.db), "--dataset", str(self.dataset)]
            + ["--run-name", run, "--commandagent-bin", str(self.binary), *options]
        )

    def run_export(self, out: Path, run: str = RUN) -> int:
        return cmd_queue(
            ["export-swebench", "--db", str(self.db), "--run-name", run, "--out", str(out)]
        )

    def jobs(self) -> list[Any]:
        with SqliteQueueStore(self.paths.db_path) as store:
            return store.list_jobs()

    def containers(self) -> dict[str, Any]:
        return read_state(self.state_path)["containers"]


@pytest.fixture
def bench(
    tmp_path: Path, isolate_commandinfer_config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> Bench:
    write_destinations(isolate_commandinfer_config_dir)
    made = Bench(tmp_path)
    monkeypatch.setenv("PATH", f"{Path(made.docker).parent}:{os.environ['PATH']}")
    return made


# --- import ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("options", "prompt", "config"),
    [
        ([], {}, {}),
        (
            ["--prompt-style", "thorough", "--network-notice", "--context-budget", "40000"]
            + ["--num-predict", "8000", "--chat-timeout-secs", "77"],
            {"prompt_style": "thorough", "network_notice": True},
            {"context_budget": 40000, "num_predict": 8000, "chat_timeout_secs": 77},
        ),
        (
            ["--execution-mode", "plan-run"],
            {},
            {"planner_model": "${COMMANDINFER_MODEL}", "planner_provider": "openai-compatible"},
        ),
    ],
)
def test_prompt_and_config_are_those_of_the_batch_scripts(
    bench: Bench, options: list[str], prompt: dict[str, Any], config: dict[str, Any]
) -> None:
    bench.add_task(ONE)
    assert bench.run_import(*options) == 0
    (job,) = bench.jobs()
    (item,) = swebench_eval.load_dataset_items(bench.dataset)
    expected = swebench_eval.build_issue_prompt(item, mode="docker", **prompt)
    assert job.prompt.encode() == expected.encode()
    harness = json.loads(job.harness_options_json)
    rendered = swebench_eval.render_config_toml(preset=swebench_eval.DEFAULT_PRESET, **config)
    assert harness["config_toml"].encode() == rendered.encode()


def test_defaults_are_those_of_prepare(bench: Bench) -> None:
    """Compare with the manifest that ``prepare`` writes, not with copied numbers."""
    bench.add_task(ONE)
    assert bench.run_import("--reasoning-effort", "medium") == 0
    info = swebench_eval.prepare_run(
        dataset_path=bench.dataset,
        mode="docker",
        eval_root=bench.tmp_path / "eval",
        run_name=RUN,
        commandagent_bin=bench.binary,
        reasoning_effort="medium",
        isolate_network=True,
    )
    task = json.loads(Path(info["tasks_path"]).read_text(encoding="utf-8"))
    cmd = task["cmd"]

    def given(option: str) -> str:
        return cmd[cmd.index(option) + 1]

    (job,) = bench.jobs()
    harness = json.loads(job.harness_options_json)
    env = json.loads(job.extra_env_json)
    assert job.docker_image == given("--image")
    assert job.docker_platform == given("--platform") == "linux/amd64"
    assert job.agent_bin_host_path == given("--commandagent-bin")
    assert str(job.max_iterations) == given("--max-iterations")
    assert str(job.timeout_seconds) == given("--container-timeout")
    assert harness["preset"] == given("--preset")
    assert str(harness["chat_timeout_secs"]) == given("--chat-timeout-secs")
    assert harness["execution_mode"] == info["execution_mode"]
    assert harness["config_toml"] == Path(info["config_toml"]).read_text(encoding="utf-8")
    batch_env = swebench_task_runner.collect_container_env(host_env=task["env"])
    batch_env.pop("COMMANDAGENT_EVAL_EVENTS")  # the adapter sets it
    assert env == batch_env


EXTRA = ["--offline", "--profile", "generic", "two words", "--offline"]


def test_extra_args_are_the_only_difference(bench: Bench) -> None:
    bench.add_task(ONE)
    assert bench.run_import() == 0
    assert bench.run_import(*(f"--extra-arg={item}" for item in EXTRA), run="run-2") == 0
    plain, extra = (job.to_dict() for job in bench.jobs())
    options = json.loads(plain.pop("harness_options_json"))
    # Without the option nothing is registered that was not registered before.
    assert sorted(options) == [
        "chat_timeout_secs",
        "config_toml",
        "execution_mode",
        "include_untracked",
        "preset",
    ]
    assert json.loads(extra.pop("harness_options_json")) == {**options, "extra_args": EXTRA}
    # The prompt (no network notice), the environment and the isolation among them.
    different = {name for name in plain if plain[name] != extra[name]}
    assert different <= {"id", "tags_json", "created_at", "updated_at"}


def batch_argv(tmp_path: Path, mode: str, extra: list[str], prompt: str) -> list[str]:
    """Run the container script of ``swebench_task_runner.py`` and return the agent's argv."""
    root = tmp_path / "batch-container"
    for name in ("in", "out/run", "out/patches", "testbed"):
        (root / name).mkdir(parents=True)
    (root / "in" / "prompt.txt").write_text(prompt, encoding="utf-8")
    (root / "in" / "config.toml").touch()
    agent = root / "agent"
    agent.write_text(
        f"#!{sys.executable}\nimport json, sys\n"
        f"open({str(root / 'argv.json')!r}, 'w').write(json.dumps(sys.argv[1:]))\n",
        encoding="utf-8",
    )
    agent.chmod(0o755)
    script = swebench_task_runner.CONTAINER_ENTRYPOINT_SCRIPT
    for old, new in (
        ("/usr/local/bin/commandagent", agent),
        ("/testbed", root / "testbed"),
        ("/in/", f"{root}/in/"),
        ("/out/", f"{root}/out/"),
    ):
        assert old in script
        script = script.replace(old, str(new))
    command = ["bash", "-c", script, "--", "preset", "40", "600", "a.patch", mode, *extra]
    subprocess.run(command, check=True, capture_output=True)
    return json.loads((root / "argv.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("mode", ["prompt", "plan-run", "ultra-plan-run"])
def test_extra_args_reach_the_agent_as_in_batch(
    bench: Bench, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    configure_recording_session(monkeypatch, bench.tmp_path)
    monkeypatch.setattr(drain_module, "_resolve_host_addresses", lambda _h, _p: ("127.0.0.1",))
    bench.add_task(ONE)
    options = [f"--extra-arg={item}" for item in EXTRA]
    assert bench.run_import("--execution-mode", mode, *options) == 0
    argv = ["drain", "--db", str(bench.db), "--provider", "endpoint", "--endpoint-url", DEST_URL]
    argv += ["--served-model-name", "m", "--context-length", "65536"]
    argv += ["--proxy-image", "test-image:tag"]
    code = cmd_queue(argv, provider_factory=RecordingProvider)
    (job,) = bench.jobs()
    assert code == 0, job.last_error
    (line,) = bench.agent_log.read_text(encoding="utf-8").splitlines()

    def tail(args: list[str]) -> list[str]:
        # The shell drops the line breaks at the end of the prompt (known difference).
        return [arg.rstrip("\n") for arg in args[args.index("--summary-json") :]]

    queued = tail(json.loads(line)["argv"])
    assert queued == tail(batch_argv(bench.tmp_path, mode, EXTRA, job.prompt))
    after = [] if mode == "prompt" else ["--", job.prompt.rstrip("\n")]
    assert queued == ["--summary-json", *EXTRA, *after]


NOTICE, CAP = "COMMANDAGENT_EARLY_LOW_BUDGET_NOTICE", "COMMANDAGENT_STEP_WALL_CLOCK_CAP_MS"
RETRY = "COMMANDAGENT_COMPATIBLE_RETRY_REASONING_EFFORT"
RETRY_VALUES = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def test_agent_env_reaches_the_agent_and_the_summary(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Only what the import was given is passed, not what this process has.
    monkeypatch.setenv("COMMANDAGENT_BUDGET_CLOSING", "once")
    configure_recording_session(monkeypatch, bench.tmp_path)
    monkeypatch.setattr(drain_module, "_resolve_host_addresses", lambda _h, _p: ("127.0.0.1",))
    bench.add_task(ONE)
    given = {NOTICE: "once", CAP: "600000"}
    assert bench.run_import(*(f"--agent-env={name}={given[name]}" for name in given)) == 0
    argv = ["drain", "--db", str(bench.db), "--provider", "endpoint", "--endpoint-url", DEST_URL]
    argv += ["--served-model-name", "m", "--context-length", "65536"]
    argv += ["--proxy-image", "test-image:tag"]
    code = cmd_queue(argv, provider_factory=RecordingProvider)
    assert code == 0, [job.last_error for job in bench.jobs()]
    (line,) = bench.agent_log.read_text(encoding="utf-8").splitlines()
    seen = json.loads(line)["env"]
    names = import_swebench.AGENT_ENV_NAMES
    assert {name: seen[name] for name in names if name in seen} == given

    assert bench.run_import(run="run-2") == 0
    extra, plain = (job.to_dict() for job in bench.jobs())
    # Without the option nothing is registered that was not registered before.
    env = json.loads(plain["extra_env_json"])
    assert env == dict(import_swebench.CONTAINER_ENV)
    assert json.loads(extra["extra_env_json"]) == {**env, **given}
    settings = ("harness_options_json", "prompt", "base_sha", "timeout_seconds", "max_iterations")
    assert [plain[name] for name in settings] == [extra[name] for name in settings]

    summaries = []
    for run in (RUN, "run-2"):
        assert bench.run_export(bench.tmp_path / run, run) == 0
        summaries.append(read_export(bench.tmp_path / run)[1])
    assert summaries[0]["agent_env"] == given
    assert list(summaries[0]) == [*summaries[1], "agent_env"]


def test_different_agent_env_in_one_run_is_null_with_a_warning(
    bench: Bench, capsys: pytest.CaptureFixture[str]
) -> None:
    bench.add_task(ONE)
    bench.add_task(TWO)
    assert bench.run_import("--instance-ids", ONE, "--agent-env", f"{NOTICE}=once") == 0
    assert bench.run_import("--instance-ids", TWO) == 0
    out = bench.tmp_path / "export"
    assert bench.run_export(out) == 0
    assert read_export(out)[1]["agent_env"] is None
    assert "do not have the same --agent-env settings" in capsys.readouterr().err


def test_agent_env_is_checked_before_docker(
    bench: Bench, capsys: pytest.CaptureFixture[str]
) -> None:
    bench.add_task(ONE)
    before = bench.record_path.read_bytes()
    cases = [
        (["RUNPOD_API_KEY=hidden"], f"accepted: {NOTICE}, "),
        (["COMMANDAGENT_EVAL_EVENTS=hidden"], f"accepted: {NOTICE}, "),
        ([f" {NOTICE}=hidden"], f"accepted: {NOTICE}, "),
        (["COMMANDAGENT_COMPATIBLE_REASONING_EFFORT=hidden"], "use --reasoning-effort"),
        (["hidden"], "number 1 is not NAME=VALUE"),
        ([f"{NOTICE}=hidden", f"{NOTICE}=hidden"], "more than once"),
        ([f"{NOTICE}="], "is blank"),
        ([f"{NOTICE}= "], "is blank"),
        ([f"{NOTICE}=hidden\n"], "not printable"),
        ([f"{NOTICE}=hidden\x1b"], "not printable"),
        ([f"{NOTICE}=hidden\udcff"], "not printable"),
    ]
    for items, message in cases:
        assert bench.run_import(*(f"--agent-env={item}" for item in items)) == 2, items
        error = capsys.readouterr().err
        assert message in error and "hidden" not in error
    assert bench.record_path.read_bytes() == before and not bench.db.exists()


@pytest.mark.parametrize("value", RETRY_VALUES)
def test_retry_reasoning_effort_reaches_the_job(bench: Bench, value: str) -> None:
    bench.add_task(ONE)
    assert bench.run_import(f"--agent-env={RETRY}={value}") == 0
    (job,) = bench.jobs()
    assert json.loads(job.extra_env_json)[RETRY] == value


@pytest.mark.parametrize(
    ("value", "echoed"),
    [
        ("LOW", "LOW"),
        (" low", None),
        ("low ", "low "),
        (" low ", " low "),
        ("", None),
        (" \t ", "\t"),
        ("hidden-level", "hidden-level"),
        ("low\x1b", "low\x1b"),
    ],
)
def test_retry_reasoning_effort_refuses_other_values(
    bench: Bench, capsys: pytest.CaptureFixture[str], value: str, echoed: str | None
) -> None:
    bench.add_task(ONE)
    before = bench.record_path.read_bytes()
    assert bench.run_import(f"--agent-env={RETRY}={value}") == 2
    error = capsys.readouterr().err
    assert RETRY in error
    for accepted in RETRY_VALUES:
        assert accepted in error
    if echoed is not None:
        assert echoed not in error
    assert bench.record_path.read_bytes() == before and not bench.db.exists()


def test_retry_reasoning_effort_is_recorded_in_the_summary(bench: Bench) -> None:
    bench.add_task(ONE)
    assert bench.run_import(f"--agent-env={RETRY}=xhigh") == 0
    out = bench.tmp_path / "export"
    assert bench.run_export(out) == 0
    assert read_export(out)[1]["agent_env"] == {RETRY: "xhigh"}


def test_registered_fields(bench: Bench) -> None:
    base = bench.add_task(ONE)
    bench.add_task(TWO, image="local/two:v1")
    assert bench.run_import("--data-policy", "cloud_allowed", "--priority", "3") == 0
    one, two = bench.jobs()
    assert (one.target_mode, one.isolation_policy, one.verify_cmd) == ("image", "strict", None)
    assert (one.max_attempts, one.attempt_count, one.priority) == (1, 0, 3)
    assert (one.data_policy, one.workdir_in_container) == ("cloud_allowed", "/testbed")
    # The patch is the difference to HEAD; the prompt names the commit of the dataset.
    assert one.base_sha == bench.heads[ONE] != base
    assert f"Base commit: {base}\n" in one.prompt and one.base_sha not in one.prompt
    assert one.image_digest == read_state(bench.state_path)["images"][one.docker_image]["Id"]
    assert json.loads(one.harness_options_json)["include_untracked"] is False
    assert json.loads(one.tags_json) == [
        f"swebench:instance={ONE}",
        "swebench:dataset=tasks.jsonl",
        f"swebench:run={RUN}",
    ]
    assert two.docker_image == "local/two:v1"
    ImageRunner.check_job(one)


def test_head_is_read_in_an_isolated_container(bench: Bench) -> None:
    bench.add_task(ONE)
    assert bench.run_import() == 0
    argvs = docker_argvs(bench.record_path)
    assert {argv[0] for argv in argvs} == {"image", "create", "start", "exec", "rm"}
    (create,) = [argv for argv in argvs if argv[0] == "create"]
    assert create[create.index("--network") + 1] == "none"
    assert "-v" not in create and "--mount" not in create
    for flag in ("--pull=never", "--cap-drop=ALL", "--platform=linux/amd64", "--memory"):
        assert flag in create
    (job,) = bench.jobs()
    assert job.image_digest in create and job.docker_image not in create
    assert bench.containers() == {}


def test_three_positions_of_head(bench: Bench, capsys: pytest.CaptureFixture[str]) -> None:
    base = bench.add_task(ONE, above=0)
    bench.add_task(TWO, above=1)
    assert bench.run_import() == 0
    assert [job.base_sha for job in bench.jobs()] == [base, bench.heads[TWO]]

    bench.add_task(THREE, above=2)
    merged = bench.add_task("org__merge-4", above=0)
    repo = bench.repos["org__merge-4"]
    run_git(repo, "checkout", "-q", "-b", "side")
    commit(repo, "side.txt")
    run_git(repo, "checkout", "-q", "main")
    run_git(repo, "merge", "-q", "--no-ff", "--no-verify", "-m", "merge", "side")
    assert run_git(repo, "rev-parse", "HEAD^").stdout.strip() == merged
    bench.records.append({**bench.records[0], "instance_id": "org__absent-5"})
    bench.write_dataset()
    capsys.readouterr()
    assert bench.run_import(run="run-2") == 2
    error = capsys.readouterr().err
    # Every problem is named at once, and the good tasks are not registered either.
    for instance_id in (THREE, "org__merge-4", "org__absent-5"):
        assert f"\n  {instance_id}: " in error
    assert f"\n  {ONE}: " not in error and "3 of 5 images" in error
    assert len(bench.jobs()) == 2
    assert bench.containers() == {}


def test_images_with_repositories_that_cannot_be_cleaned_are_refused_together(
    bench: Bench, capsys: pytest.CaptureFixture[str]
) -> None:
    for instance_id in (ONE, TWO, THREE):
        bench.add_task(instance_id, above=0)
        add_submodule(bench.repos[instance_id], bench.tmp_path / "upstream" / instance_id)
    bench.add_task("org__nested-4")
    run_git(bench.repos[TWO] / SUBMODULE, "checkout", "-q", "origin/main")
    (bench.repos[THREE] / ".git/modules" / SUBMODULE / "shallow").touch()
    init_repo(bench.repos["org__nested-4"] / "lib")
    before = {name: tree(repo) for name, repo in bench.repos.items()}
    assert bench.run_import() == 2
    error = capsys.readouterr().err
    assert "3 of 4 images" in error and f"\n  {ONE}: " not in error
    for instance_id in (TWO, THREE, "org__nested-4"):
        assert f"\n  {instance_id}: the working folder contains another repository" in error
    assert bench.jobs() == [] and bench.containers() == {}
    # One container for each image, and nothing in it is changed.
    assert len([argv for argv in docker_argvs(bench.record_path) if argv[0] == "create"]) == 4
    assert {name: tree(repo) for name, repo in bench.repos.items()} == before

    assert bench.run_import("--instance-ids", ONE) == 0
    assert len(bench.jobs()) == 1


def test_a_graft_does_not_make_a_commit_fit(bench: Bench) -> None:
    """Git shows other parents than the commit has; only the commit itself counts."""
    base = bench.add_task(ONE, above=2)
    repo = bench.repos[ONE]
    grafts = repo / ".git" / "info" / "grafts"
    grafts.parent.mkdir(exist_ok=True)
    grafts.write_text(f"{bench.heads[ONE]} {base}\n", encoding="utf-8")
    shown = run_git(repo, "rev-list", "--parents", "-n1", "HEAD").stdout.split()
    assert shown == [bench.heads[ONE], base]
    assert bench.run_import() == 2
    assert bench.jobs() == []


@pytest.mark.parametrize("step", ["create", "start", "exec"])
def test_no_container_is_left_when_a_step_fails(bench: Bench, step: str) -> None:
    bench.add_task(ONE)
    write_state(bench.state_path, {**read_state(bench.state_path), "fail": {step: "swebench-head"}})
    assert bench.run_import() == 2
    assert bench.jobs() == [] and bench.containers() == {}


@pytest.mark.parametrize(("number", "code"), [(signal.SIGINT, 130), (signal.SIGTERM, 143)])
@pytest.mark.parametrize("step", ["_run_docker_text", "_run_streaming"])
def test_no_container_is_left_after_a_signal(
    bench: Bench, monkeypatch: pytest.MonkeyPatch, number: int, code: int, step: str
) -> None:
    bench.add_task(ONE)
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    original = getattr(import_swebench, step)
    sent: list[int] = []

    def cut(*args: Any, **kwargs: Any) -> Any:
        # Before the call: "docker create" must still be sent and answered.
        if not sent:
            sent.append(number)
            os.kill(os.getpid(), number)
        return original(*args, **kwargs)

    monkeypatch.setattr(import_swebench, step, cut)
    try:
        if number == signal.SIGTERM:
            with pytest.raises(SystemExit) as stopped:
                bench.run_import()
            assert stopped.value.code == code
        else:
            assert bench.run_import() == code
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
    finally:
        signal.signal(signal.SIGINT, previous)
    assert sent and bench.containers() == {}
    assert any(argv[0] == "create" for argv in docker_argvs(bench.record_path))
    assert bench.jobs() == []


@pytest.mark.parametrize("step", ["create", "start", "exec"])
def test_no_container_is_left_after_a_timeout(
    bench: Bench, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], step: str
) -> None:
    """Docker did the work, but its answer came too late."""
    bench.add_task(ONE)
    cut: list[str] = []
    for name, late in (
        ("_run_docker_text", docker_base._DockerResult(None, timed_out=True)),
        ("_run_streaming", docker_base._StreamResult(None, b"", b"", timed_out=True)),
    ):

        def run(
            argv: Any,
            *,
            original: Any = getattr(import_swebench, name),
            late: Any = late,
            **kwargs: Any,
        ) -> Any:
            result = original(argv, **kwargs)
            if argv[1] != step:
                return result
            cut.append(step)
            return late

        monkeypatch.setattr(import_swebench, name, run)
    assert bench.run_import() == 2
    assert cut == [step] and f"{ONE}: " in capsys.readouterr().err
    assert [argv[0] for argv in docker_argvs(bench.record_path)][-1] == "rm"
    assert bench.jobs() == [] and bench.containers() == {}


@pytest.mark.parametrize("number", [signal.SIGINT, signal.SIGTERM])
def test_a_container_that_stays_is_named_despite_a_signal(
    bench: Bench, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], number: int
) -> None:
    bench.add_task(ONE)
    write_state(bench.state_path, {**read_state(bench.state_path), "fail": {"rm": "swebench-head"}})
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    original = import_swebench._run_docker_text

    def cut(argv: Any, **kwargs: Any) -> Any:
        if argv[1] == "rm":
            os.kill(os.getpid(), number)
        return original(argv, **kwargs)

    monkeypatch.setattr(import_swebench, "_run_docker_text", cut)
    try:
        assert bench.run_import() == 2
    finally:
        signal.signal(signal.SIGINT, previous)
    (left,) = bench.containers()
    assert f"container {left} was not removed" in capsys.readouterr().err
    assert bench.jobs() == []


def test_other_columns_do_not_outlive_the_parser(bench: Bench) -> None:
    bench.add_task(ONE)
    records = import_swebench._read_records(bench.dataset)
    assert set(records[ONE]) == {"instance_id", "repo", "base_commit", "problem_statement"}
    assert GOLD in bench.dataset.read_text(encoding="utf-8") and GOLD not in repr(records)


def test_selection(bench: Bench) -> None:
    for instance_id in (ONE, TWO, THREE):
        bench.add_task(instance_id)
    ids = bench.tmp_path / "ids.txt"
    ids.write_text(f"# chosen\n{THREE}  # last\n\n{ONE}\n", encoding="utf-8")

    def imported(run: str, *options: str) -> list[str]:
        assert bench.run_import(*options, run=run) == 0
        tags = [json.loads(job.tags_json) for job in bench.jobs()]
        return [tag[0].partition("=")[2] for tag in tags if tag[2] == f"swebench:run={run}"]

    assert imported("all") == [ONE, TWO, THREE]
    assert imported("limit", "--limit", "2") == [ONE, TWO]
    assert imported("ids", "--instance-ids", f"{THREE}, {TWO}") == [THREE, TWO]
    assert imported("file", "--instance-ids-file", str(ids)) == [THREE, ONE]
    assert imported("both", "--instance-ids-file", str(ids), "--limit", "1") == [THREE]


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--instance-ids", f"{ONE},org__missing-9"], "org__missing-9"),
        (["--instance-ids", f"{ONE},{ONE}"], "more than once"),
        (["--instance-ids", " , "], "no task was selected"),
        (["--run-name", "../run"], "--run-name"),
        (["--isolation-policy", "proxy_only"], "unrecognized arguments"),
        (["--data-policy", "approved_endpoints"], "at least one approved destination"),
        (["--docker-platform", "linux/arm64"], "x86_64"),
        (["--extra-arg="], "--extra-arg number 1 is blank"),
        (["--extra-arg=--offline", "--extra-arg= \t"], "--extra-arg number 2 is blank"),
        (["--extra-arg=a\nb"], "--extra-arg number 1 must not contain"),
        (["--extra-arg=a\r"], "--extra-arg number 1 must not contain"),
        (["--extra-arg=a\0b"], "--extra-arg number 1 must not contain"),
    ],
)
def test_bad_input_is_refused_before_docker(
    bench: Bench, capsys: pytest.CaptureFixture[str], options: list[str], message: str
) -> None:
    bench.add_task(ONE)
    assert bench.run_import(*options) == 2
    assert message in capsys.readouterr().err
    assert docker_argvs(bench.record_path) == []
    assert bench.jobs() == []


@pytest.mark.parametrize(
    "change",
    [
        {"instance_id": "../../escape"},
        {"instance_id": ONE},  # repeated
        {"base_commit": "abc"},
        {"problem_statement": " "},
        {"repo": None},
    ],
)
def test_a_bad_record_is_refused(
    bench: Bench, capsys: pytest.CaptureFixture[str], change: dict[str, Any]
) -> None:
    bench.add_task(ONE)
    bench.records.append({**bench.records[0], "instance_id": TWO, **change})
    bench.write_dataset()
    assert bench.run_import() == 2
    assert GOLD not in capsys.readouterr().err
    assert docker_argvs(bench.record_path) == [] and bench.jobs() == []


def test_a_broken_line_is_not_shown(bench: Bench, capsys: pytest.CaptureFixture[str]) -> None:
    bench.add_task(ONE)
    with bench.dataset.open("a", encoding="utf-8") as handle:
        handle.write(f'{{"instance_id": "x", "patch": "{GOLD}\n')
    assert bench.run_import() == 2
    error = capsys.readouterr().err
    assert "line 2" in error and GOLD not in error


def test_the_agent_binary_is_required_and_checked(
    bench: Bench, capsys: pytest.CaptureFixture[str]
) -> None:
    bench.add_task(ONE)
    argv = ["import-swebench", "--db", str(bench.db), "--dataset", str(bench.dataset)]
    assert cmd_queue([*argv, "--run-name", RUN]) == 2
    assert "--commandagent-bin" in capsys.readouterr().err
    bench.binary.write_text("#!/bin/sh\n", encoding="utf-8")
    assert bench.run_import() == 2
    assert "ELF" in capsys.readouterr().err
    assert docker_argvs(bench.record_path) == []


def test_a_task_is_imported_once_for_each_run(
    bench: Bench, capsys: pytest.CaptureFixture[str]
) -> None:
    bench.add_task(ONE)
    assert bench.run_import() == 0
    bench.add_task(TWO)
    assert bench.run_import() == 2
    assert f"already has: {ONE}" in capsys.readouterr().err
    assert len(bench.jobs()) == 1
    assert bench.run_import("--instance-ids", TWO) == 0
    assert bench.run_import(run="run-2") == 0


def test_names_that_differ_only_in_case_are_one_task(
    bench: Bench, capsys: pytest.CaptureFixture[str]
) -> None:
    """The export writes one file for each name, and file names may ignore the case."""
    bench.add_task(TWO)
    lower = TWO.lower()
    assert bench.run_import("--instance-ids", f"{TWO},{lower}") == 2
    assert f"more than once: {TWO}, {lower}" in capsys.readouterr().err
    bench.records.append({**bench.records[0], "instance_id": lower})
    bench.write_dataset()
    assert bench.run_import("--instance-ids", TWO) == 2
    assert f"the dataset repeats: {TWO}, {lower}" in capsys.readouterr().err
    assert docker_argvs(bench.record_path) == [] and bench.jobs() == []

    del bench.records[1]
    bench.write_dataset()
    assert bench.run_import() == 0
    (job,) = bench.jobs()
    assert f"swebench:instance={TWO}" in json.loads(job.tags_json)  # as it was written
    bench.records[0]["instance_id"] = lower
    bench.write_dataset()
    assert bench.run_import() == 2
    assert f"already has: {lower}" in capsys.readouterr().err
    assert len(bench.jobs()) == 1


def test_two_imports_at_once_register_a_task_once(bench: Bench) -> None:
    bench.add_task(TWO)
    (task,) = import_swebench.load_tasks(bench.dataset)
    head = import_swebench.ImageHead(digest="sha256:" + "a" * 64, commit=SHA)
    barrier = threading.Barrier(2)
    results: list[Any] = []

    def register(name: str) -> None:
        fields = import_swebench.build_job_fields(
            replace(task, instance_id=name),
            head,
            import_swebench.AgentSettings(),
            run_name=RUN,
            dataset_name="d",
            agent_bin=bench.binary,
            platform="linux/amd64",
        )
        with SqliteQueueStore(bench.paths.db_path) as store:
            store.list_jobs()  # both are connected before one of them writes
            barrier.wait(30)
            try:
                results.append(import_swebench.register_jobs(store, [fields], run_name=RUN))
            except import_swebench.SwebenchImportError as exc:
                results.append(str(exc))

    with SqliteQueueStore(bench.paths.db_path):
        pass  # the schema exists
    threads = [threading.Thread(target=register, args=(name,)) for name in (TWO, TWO.lower())]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert len(bench.jobs()) == 1
    assert len(results) == 2 and [1] in results
    assert any("already has" in item for item in results if isinstance(item, str))


def test_only_strict_isolation_is_possible(bench: Bench) -> None:
    bench.add_task(ONE)
    assert bench.run_import() == 0
    (job,) = bench.jobs()
    values = {**job.to_dict(), "isolation_policy": "proxy_only"}
    with pytest.raises(RunnerUnavailableError, match="strict"):
        ImageRunner.check_job(SimpleNamespace(**values))
    with SqliteQueueStore(bench.paths.db_path) as store, pytest.raises(QueueStoreError):
        store.update_job(job.id, isolation_policy="proxy_only", data_policy="cloud_allowed")


# --- queue add / queue import ------------------------------------------------------------

SHA = "0123456789abcdef0123456789abcdef01234567"


def test_image_arguments_of_add_and_import(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(bench.tmp_path)
    db = ["--db", str(bench.db)]
    options = ["--agent-bin-host-path", "commandagent", "--agent-bin-path", "/bin/agent"]
    options += ["--base-sha", SHA]
    assert cmd_queue(["add", *db, "--image", "i:t", "--prompt", "p", *options]) == 0
    assert cmd_queue(["add", *db, "--image", "i:t", "--prompt", "p"]) == 0
    lines = bench.tmp_path / "jobs.jsonl"
    line = {"image": "i:t", "prompt": "p"}
    lines.write_text(json.dumps(line) + "\n" + json.dumps({**line, "base_sha": "f" * 40}) + "\n")
    assert cmd_queue(["import", *db, *options, str(lines)]) == 0
    full = (str(bench.binary), "/bin/agent", SHA)
    assert [(j.agent_bin_host_path, j.agent_bin_path, j.base_sha) for j in bench.jobs()] == [
        full,
        (None, None, None),
        full,
        (*full[:2], "f" * 40),
    ]


@pytest.mark.parametrize("sha", ["HEAD", SHA[:12], SHA.upper(), SHA + "0", SHA + "\n", ""])
@pytest.mark.parametrize("command", ["add", "import"])
def test_base_sha_must_be_a_full_sha(bench: Bench, command: str, sha: str) -> None:
    db = ["--db", str(bench.db)]
    if command == "add":
        argv = ["add", *db, "--image", "i:t", "--prompt", "p", f"--base-sha={sha}"]
    else:
        lines = bench.tmp_path / "jobs.jsonl"
        lines.write_text(json.dumps({"image": "i:t", "prompt": "p", "base_sha": sha}) + "\n")
        argv = ["import", *db, str(lines)]
    assert cmd_queue(argv) == 2
    assert bench.jobs() == []


@pytest.mark.parametrize("target", ["repo", "container"])
@pytest.mark.parametrize(
    "option", [("--base-sha", SHA), ("--agent-bin-path", "/x"), ("--agent-bin-host-path", "/x")]
)
def test_image_arguments_are_refused_for_other_targets(
    bench: Bench, capsys: pytest.CaptureFixture[str], target: str, option: tuple[str, str]
) -> None:
    bench.add_task(ONE)
    value = str(bench.repos[ONE]) if target == "repo" else "box"
    argv = ["add", "--db", str(bench.db), f"--{target}", value, "--prompt", "p", *option]
    assert cmd_queue(argv) == 2
    assert "only for image jobs" in capsys.readouterr().err


# --- drain -------------------------------------------------------------------------------


def drain_queue(bench: Bench, runner: Any, **kwargs: Any) -> Any:
    with SqliteQueueStore(bench.paths.db_path) as store:
        return run_drain(
            paths=bench.paths,
            store=store,
            provider_key="endpoint",
            provider_name="endpoint",
            build_provider=RecordingProvider,
            runner_factory=lambda mode: runner,
            endpoint_url=DEST_URL,
            **kwargs,
        )


def add_image_job(store: SqliteQueueStore, **fields: Any) -> int:
    values = {
        "target_mode": "image",
        "docker_image": "i:t",
        "image_digest": "sha256:" + "a" * 64,
        "workdir_in_container": "/testbed",
        "base_sha": SHA,
        "data_policy": "local_only",
        "prompt": "p",
        "agent_harness": "commandagent",
    }
    return store.create_job(**{**values, **fields}, created_at=utc_now(), updated_at=utc_now())


def budget(value: int) -> dict[str, Any]:
    """Harness options with the context budget in config.toml."""
    return {
        "preset": "p",
        "config_toml": f'[preset.p]\nmodel = "${{X}}"\ncontext_budget = {value}\n',
    }


@pytest.mark.parametrize(
    ("fields", "length", "message"),
    [
        ({"verify_cmd": "pytest"}, None, "verify_cmd is not supported"),
        ({"harness_options_json": budget(1001)}, 1000, "context budget of 1001"),
        ({"extra_env_json": {"COMMANDINFER_CONTEXT_BUDGET": "1001"}}, 1000, "budget of 1001"),
    ],
)
def test_a_refused_image_job_stops_the_drain_before_anything_starts(
    bench: Bench,
    monkeypatch: pytest.MonkeyPatch,
    isolate_commandinfer_config_dir: Path,
    fields: dict[str, Any],
    length: int | None,
    message: str,
) -> None:
    write_destinations(isolate_commandinfer_config_dir, extra=RUNPOD_DESTINATION)
    config = bench.tmp_path / "test-model.yaml"
    config.write_text(CONFIG, encoding="utf-8")
    configure_recording_session(monkeypatch, bench.tmp_path)

    def no_provider(**_common: Any) -> Any:
        raise AssertionError("the provider must not be created")

    with SqliteQueueStore(bench.paths.db_path) as store:
        good = add_image_job(store, data_policy="cloud_allowed")
        bad = add_image_job(store, data_policy="cloud_allowed", **fields)
        # Default runners and a billed provider: neither Docker nor a pod is touched.
        with pytest.raises(DrainConfigError, match=f"job {bad}: .*{message}") as refused:
            run_drain(
                paths=bench.paths,
                store=store,
                provider_key="runpod",
                provider_name="runpod",
                build_provider=no_provider,
                launch=LaunchOptions(model_config=str(config)),
                context_length=length,
            )
        assert f"job {good}:" not in str(refused.value)
        assert [job.attempt_count for job in store.list_jobs()] == [0, 0]
        assert store.list_drain_runs() == []
    assert docker_argvs(bench.record_path) == [] and RecordingDrainSession.created == []


@pytest.mark.parametrize(
    ("fields", "length"),
    [
        ({"harness_options_json": budget(1000)}, 1000),
        ({"harness_options_json": budget(5000)}, None),  # unknown length
        ({"harness_options_json": {**budget(5000), "preset": "other"}}, 1000),
        ({"harness_options_json": {"config_toml": "[broken"}}, 1000),
        ({}, 1000),
    ],
)
def test_an_image_job_that_fits_or_is_unknown_runs(
    bench: Bench, fields: dict[str, Any], length: int | None
) -> None:
    with SqliteQueueStore(bench.paths.db_path) as store:
        add_image_job(store, **fields)
    outcome = drain_queue(bench, ImageCallbackRunner(success), context_length=length)
    assert (outcome.exit_code, outcome.processed) == (0, 1)


@pytest.mark.parametrize(
    ("text", "preset"),
    [
        ("[[preset]]\ncontext_budget = 5000\n", 0),
        ("[[preset]]\ncontext_budget = 5000\n", 7),
        ("preset = [1]\n", 7),
        ('preset = "text"\n', 7),
        ("preset = 1\n", "p"),
        ("[preset]\np = 1\n", "p"),
        ("[preset.p]\ncontext_budget = 5000\n", ["p"]),
        ("[preset.p]\ncontext_budget = 5000\n", {"p": 1}),
    ],
)
def test_an_unusable_preset_states_no_context_budget(
    bench: Bench, text: str, preset: object
) -> None:
    options = {"config_toml": text, "preset": preset}
    with SqliteQueueStore(bench.paths.db_path) as store:
        add_image_job(store, harness_options_json=options)
    outcome = drain_queue(bench, ImageCallbackRunner(success), context_length=1000)
    assert (outcome.exit_code, outcome.processed) == (0, 1)


def test_repo_jobs_are_not_checked(bench: Bench) -> None:
    fields = {"verify_cmd": "true", "extra_env_json": {"COMMANDINFER_CONTEXT_BUDGET": "9999"}}
    with SqliteQueueStore(bench.paths.db_path) as store:
        add_image_job(store, target_mode="repo", repo_path="/nonexistent", **fields)
    outcome = drain_queue(bench, ImageCallbackRunner(success), context_length=1000)
    assert outcome.processed == 1


def test_a_job_added_during_the_drain_is_checked_before_its_claim(bench: Bench) -> None:
    bad: list[int] = []

    def body(request: Any) -> Any:
        if request.job.id == 1:
            with SqliteQueueStore(bench.paths.db_path) as other:
                bad.append(add_image_job(other, verify_cmd="pytest", priority=9))
                bad.append(add_image_job(other, harness_options_json=budget(1001), priority=8))
                add_image_job(other)
        return success(request)

    with SqliteQueueStore(bench.paths.db_path) as store:
        add_image_job(store)
    runner = ImageCallbackRunner(body)
    warnings: list[str] = []
    outcome = drain_queue(bench, runner, context_length=1000, on_warning=warnings.append)
    # The jobs that were running or fit are not disturbed.
    assert (outcome.exit_code, outcome.processed) == (0, 2)
    assert sorted(runner.keys) == [(1, 1), (4, 1)]
    with SqliteQueueStore(bench.paths.db_path) as store:
        for job_id in bad:
            job = store.get_job(job_id)
            assert (job.status, job.attempt_count) == ("queued", 0)
    assert [message.split(" is not claimed")[0] for message in warnings] == ["job 2", "job 3"]


def test_an_image_job_added_to_a_drain_of_repo_jobs_waits(bench: Bench) -> None:
    repo_job = {"target_mode": "repo", "repo_path": "/nonexistent"}

    def body(request: Any) -> Any:
        if request.job.id == 1:
            with SqliteQueueStore(bench.paths.db_path) as other:
                add_image_job(other, priority=9)
                add_image_job(other, **repo_job)
                add_image_job(other, **repo_job)
        return success(request)

    with SqliteQueueStore(bench.paths.db_path) as store:
        add_image_job(store, **repo_job)
    runner, warnings = ImageCallbackRunner(body), []
    outcome = drain_queue(bench, runner, on_warning=warnings.append)
    assert (outcome.exit_code, outcome.processed) == (0, 3)
    assert sorted(runner.keys) == [(1, 1), (3, 1), (4, 1)]
    (warning,) = warnings
    assert warning.startswith("job 2 is not claimed: ") and "without a runner" in warning
    (waiting,) = [job for job in bench.jobs() if job.id == 2]
    assert (waiting.status, waiting.attempt_count) == ("queued", 0)

    outcome = drain_queue(bench, runner, on_warning=warnings.append)
    assert (outcome.exit_code, outcome.processed, len(warnings)) == (0, 1, 1)
    assert runner.keys[-1] == (2, 1)


class DockerCallbackRunner(ImageCallbackRunner):
    """Makes the drain pin the images, as it does for the real runners."""

    requires_docker = True

    def configure_docker(self, *_args: Any, **_kwargs: Any) -> None:
        pass


def test_an_image_job_added_without_a_digest_waits(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_recording_session(monkeypatch, bench.tmp_path)
    monkeypatch.setattr(drain_module, "_resolve_host_addresses", lambda _h, _p: ("127.0.0.1",))
    bench.add_task(ONE, image="i:t")
    digest = read_state(bench.state_path)["images"]["i:t"]["Id"]
    fields = {"agent_bin_mode": "image", "agent_bin_path": "/bin/agent"}

    def body(request: Any) -> Any:
        assert request.job.image_digest == digest
        if request.job.id == 1:
            with SqliteQueueStore(bench.paths.db_path) as other:
                add_image_job(other, image_digest=None, priority=9, **fields)
                add_image_job(other, image_digest=digest, **fields)
                add_image_job(other, image_digest=digest, **fields)
        return success(request)

    with SqliteQueueStore(bench.paths.db_path) as store:
        add_image_job(store, image_digest=None, **fields)  # waits from the start: pinned
    runner, warnings = DockerCallbackRunner(body), []
    options = {"on_warning": warnings.append, "proxy_image": "test-image:tag"}
    outcome = drain_queue(bench, runner, **options)
    assert (outcome.exit_code, outcome.processed) == (0, 3)
    late = [message for message in warnings if "is not claimed" in message]
    assert len(late) == 1 and late[0].startswith("job 2 ") and "image_digest" in late[0]
    (waiting,) = [job for job in bench.jobs() if job.id == 2]
    assert (waiting.status, waiting.attempt_count, waiting.image_digest) == ("queued", 0, None)

    outcome = drain_queue(bench, runner, **options)
    assert (outcome.exit_code, outcome.processed) == (0, 1)
    assert runner.keys[-1] == (2, 1)


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (["--config", "MODEL"], 32768),
        (["--config", "MODEL", "--max-model-len", "65536"], 65536),
    ],
)
def test_the_cli_compares_with_the_length_before_the_reserve(
    bench: Bench,
    capsys: pytest.CaptureFixture[str],
    isolate_commandinfer_config_dir: Path,
    options: list[str],
    expected: int,
) -> None:
    write_destinations(isolate_commandinfer_config_dir, extra=RUNPOD_DESTINATION)
    config = bench.tmp_path / "test-model.yaml"
    config.write_text(CONFIG + "vllm: {max_model_len: 32768}\n", encoding="utf-8")
    argv = ["drain", "--db", str(bench.db), "--provider", "runpod"]
    argv += [str(config) if item == "MODEL" else item for item in options]
    with SqliteQueueStore(bench.paths.db_path) as store:
        job_id = add_image_job(
            store, data_policy="cloud_allowed", harness_options_json=budget(expected + 1)
        )

    def no_provider() -> Any:
        raise RuntimeError("reached the provider")

    def run() -> tuple[int, str]:
        code = cmd_queue(
            argv,
            provider_factory=no_provider,
            runner_factory=lambda mode: ImageCallbackRunner(success),
        )
        return code, capsys.readouterr().err

    code, error = run()
    assert code == 2 and f"the destination ({expected})" in error
    with SqliteQueueStore(bench.paths.db_path) as store:
        store.update_job(job_id, harness_options_json=budget(expected))
    code, error = run()
    assert code == 1 and "reached the provider" in error


# --- from the dataset to the scoring scripts -----------------------------------------------


def test_import_drain_export_without_a_leak(
    bench: Bench, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_recording_session(monkeypatch, bench.tmp_path)
    monkeypatch.setattr(drain_module, "_resolve_host_addresses", lambda _h, _p: ("127.0.0.1",))
    for instance_id in (ONE, TWO):
        bench.add_task(instance_id)
    assert bench.run_import("--reasoning-effort", "medium") == 0
    code = cmd_queue(
        ["drain", "--db", str(bench.db), "--provider", "endpoint", "--endpoint-url", DEST_URL]
        + [
            "--served-model-name",
            "m",
            "--context-length",
            "65536",
            "--concurrency",
            "2",
            "--proxy-image",
            "test-image:tag",
        ],
        provider_factory=RecordingProvider,
    )
    jobs = bench.jobs()
    assert code == 0, [job.last_error for job in jobs]
    out = bench.tmp_path / "export"
    assert bench.run_export(out) == 0

    seen = [json.loads(line) for line in bench.agent_log.read_text(encoding="utf-8").splitlines()]
    assert len(seen) == 2
    configs = {json.loads(job.harness_options_json)["config_toml"] for job in jobs}
    assert {item["config"] for item in seen} == configs
    for item in seen:
        assert item["env"]["COMMANDAGENT_COMPATIBLE_REASONING_EFFORT"] == "medium"
        assert item["env"]["CONDA_DEFAULT_ENV"] == "testbed"
        assert item["env"]["PATH"].startswith("/opt/miniconda3/envs/")
        assert item["argv"][item["argv"].index("--preset") + 1] == "commandinfer-swebench"
    prompts = {arg.partition("=")[2] for item in seen for arg in item["argv"] if "Issue d" in arg}
    assert len(prompts) == 2

    for instance_id in (ONE, TWO):
        patch = (out / "patches" / f"{instance_id}.patch").read_text(encoding="utf-8")
        assert "+fixed" in patch and "scratch.py" not in patch and "setup-0" not in patch
        assert (out / "runs" / instance_id / "events.jsonl").read_text("utf-8") == EVENTS

    # Neither the database, the containers, the agent, the artifacts nor the export.
    dataset = bench.dataset.read_text(encoding="utf-8")
    assert all(json.dumps(value)[1:-1] in dataset for value in DISCARDED.values())
    output = "".join(capsys.readouterr())
    texts = {"output": output, "agent": json.dumps(seen)}
    for folder in (bench.paths.state_root, out):
        for path in folder.rglob("*"):
            if path.is_file():
                texts[str(path)] = path.read_bytes().decode("utf-8", errors="replace")
    for path in (bench.db, bench.db.with_name("queue.db-wal"), bench.record_path):
        if path.exists():
            texts[str(path)] = path.read_bytes().decode("utf-8", errors="replace")
    assert len(texts) > 10
    assert [name for name, text in texts.items() if GOLD in text] == []
    assert bench.containers() == {} and read_state(bench.state_path)["networks"] == {}


class Run:
    """Attempts of an imported run, recorded as a drain would."""

    def __init__(self, bench: Bench, store: SqliteQueueStore) -> None:
        self.paths = bench.paths
        self.store = store

    def drain(self) -> int:
        return self.store.record_drain_run(
            status="running", started_at="2027-01-01T00:00:00.000000Z", provider_name="runpod"
        )

    def finish(self, drain_id: int, *, seconds: int = 60, cost: float | None = 1.5) -> None:
        self.store.finish_drain_run(
            drain_id,
            status="completed",
            finished_at=f"2027-01-01T00:{seconds // 60:02}:{seconds % 60:02}.000000Z",
            total_cost_usd=cost,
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
        status: str,
        *,
        patch: bytes | None = PATCH,
        exit_code: int | None = 0,
        safe: bool = True,
        retry: bool = False,
        **recorded: Any,
    ) -> Any:
        attempt = self.claim(drain_id, job_id)
        folder = self.paths.jobs_dir / str(job_id) / f"attempt-{attempt.attempt_no}"
        folder.mkdir(parents=True)
        (folder / "events.jsonl").write_text(EVENTS, encoding="utf-8")
        fields: dict[str, Any] = {}
        if patch:
            (folder / "patch.diff").write_bytes(patch)
            fields = {
                "patch_path": f"jobs/{job_id}/attempt-{attempt.attempt_no}/patch.diff",
                "patch_sha256": hashlib.sha256(patch).hexdigest(),
            }
        if patch is not None:
            fields |= {"patch_bytes": len(patch), "patch_safety_passed": safe}
        target = "review_ready" if status == "succeeded" else "failed"
        self.store.complete_attempt(
            job_id,
            attempt.attempt_no,
            target_status="retry_pending" if retry else target,
            retry_reason="empty_patch" if retry else None,
            attempt_status=status,
            exit_code=exit_code,
            **fields,
            **recorded,
        )
        return folder


@pytest.fixture
def run(bench: Bench) -> Any:
    """Six tasks of one run; every image is the same repository."""
    bench.add_task(ONE, image="local/one:v1")
    for number in range(2, 7):
        bench.records.append({**bench.records[0], "instance_id": f"org__task-{number}"})
    bench.write_dataset()
    assert bench.run_import("--max-attempts", "3") == 0
    with SqliteQueueStore(bench.paths.db_path) as store:
        yield Run(bench, store)


def read_export(out: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    lines = (out / "batch" / "results.jsonl").read_text(encoding="utf-8").splitlines()
    summary = json.loads((out / "batch" / "summary.json").read_text(encoding="utf-8"))
    return {row["id"]: row for row in map(json.loads, lines)}, summary


def test_export_tells_the_outcomes_apart_and_the_scripts_read_it(bench: Bench, run: Run) -> None:
    drain_id = run.drain()
    run.attempt(drain_id, 1, "succeeded")
    run.attempt(drain_id, 2, "timed_out", exit_code=124)
    run.attempt(drain_id, 3, "failed", patch=b"")
    run.attempt(drain_id, 4, "interrupted", patch=None, exit_code=None)
    run.attempt(drain_id, 5, "failed", exit_code=0, safe=False)
    run.finish(drain_id)
    out = bench.tmp_path / "export"
    assert bench.run_export(out) == 0

    rows, summary = read_export(out)
    assert {name: (row["status"], row["patch"]) for name, row in rows.items()} == {
        ONE: ("ok", "exported"),
        "org__task-2": ("timeout", "exported"),
        "org__task-3": ("ok", "empty"),  # as in batch: the agent exited 0
        "org__task-4": ("aborted", "interrupted"),
        "org__task-5": ("failed", "refused"),
    }
    expected = {"total_manifest_tasks": 6, "completed_tasks": 5, "succeeded": 2, "failed": 2}
    expected |= {"timed_out": 1, "aborted": 1, "unstarted": 1, "estimated_cost_usd": 1.5}
    expected |= {"wall_s": 60.0, "shared_drain_ids": [], "stop_reason": "completed"}
    assert {key: summary[key] for key in expected} == expected
    patches = out / "patches"
    assert sorted(path.name for path in patches.iterdir()) == [f"{ONE}.patch", "org__task-2.patch"]
    assert (patches / "org__task-2.patch").read_bytes() == PATCH

    items = swebench_eval.load_dataset_items(bench.dataset)
    predictions = bench.tmp_path / "predictions.jsonl"
    info = swebench_eval.build_predictions_jsonl(
        items, patches_dir=patches, predictions_path=predictions, model_name="m"
    )
    assert (info["total"], info["non_empty_ids"]) == (6, [ONE, "org__task-2"])
    first = json.loads(predictions.read_text(encoding="utf-8").splitlines()[0])
    assert first["model_patch"].encode() == PATCH

    batch_dir = out / "batch"
    compared = swebench_eval.summarize_run(label="q", batch_dir=batch_dir, patches_dir=patches)
    assert (compared["total_instances"], compared["wall_s"]) == (6, 60.0)
    spec = swebench_analyze.parse_run_spec(f"label=q,batch={batch_dir},runs={out / 'runs'}")
    data = swebench_analyze.load_run(spec)
    assert data.finished == {ONE, "org__task-2", "org__task-3", "org__task-5"}
    assert data.status_counts == {"ok": 2, "timeout": 1, "aborted": 1, "failed": 1}
    assert data.batch_metrics["estimated_cost_usd"] == 1.5
    assert {item["stop_reason"] for item in data.events.values()} == {"completed"}


def test_the_latest_finished_attempt_is_adopted(bench: Bench, run: Run) -> None:
    first, second = run.drain(), run.drain()
    run.attempt(first, 1, "failed", patch=b"", retry=True)
    run.attempt(first, 1, "timed_out", exit_code=124)
    run.store.retry_job(1, extra_attempts=1)
    run.attempt(second, 1, "interrupted", patch=None, exit_code=None)
    # After a crash the next drain records "failed", but the attempt was interrupted.
    run.claim(second, 2)
    run.finish(first, seconds=60, cost=1.0)
    run.store.reconcile_orphans(process_probe=lambda _metadata: PROCESS_STOPPED)
    out = bench.tmp_path / "export"
    assert bench.run_export(out) == 0
    rows, summary = read_export(out)
    assert (rows[ONE]["attempt"], rows[ONE]["status"]) == (2, "timeout")
    assert (rows["org__task-2"]["status"], rows["org__task-2"]["patch"]) == (
        "aborted",
        "interrupted",
    )
    # Three attempts, two drains; the crashed one has neither a known end nor a cost.
    assert [(item["wall_s"], item["cost_usd"]) for item in summary["drains"]] == [
        (60.0, 1.0),
        (None, None),
    ]
    assert summary["wall_s"] is None and summary["estimated_cost_usd"] is None


def test_the_agent_cannot_call_its_attempt_interrupted(bench: Bench, run: Run) -> None:
    drain_id = run.drain()
    reason = {"stop_reason": RECONCILED_ORPHAN_RUNNING}
    run.attempt(drain_id, 1, "succeeded", result_path="jobs/1/attempt-1/result.json", **reason)
    run.finish(drain_id)
    out = bench.tmp_path / "export"
    assert bench.run_export(out) == 0
    rows, summary = read_export(out)
    assert (rows[ONE]["status"], rows[ONE]["patch"]) == ("ok", "exported")
    assert (summary["succeeded"], summary["aborted"]) == (1, 0)


def test_each_drain_is_counted_once(
    bench: Bench, run: Run, capsys: pytest.CaptureFixture[str]
) -> None:
    first, second = run.drain(), run.drain()
    run.attempt(first, 1, "succeeded")
    run.attempt(first, 2, "succeeded")
    run.attempt(second, 3, "succeeded")
    other = add_image_job(run.store)
    run.attempt(second, other, "succeeded")
    run.finish(first, seconds=60, cost=1.0)
    run.finish(second, seconds=90, cost=0.25)
    out = bench.tmp_path / "export"
    assert bench.run_export(out) == 0
    _rows, summary = read_export(out)
    assert (summary["wall_s"], summary["estimated_cost_usd"]) == (150.0, 1.25)
    assert summary["shared_drain_ids"] == [second]
    assert "do not belong to the run" in capsys.readouterr().err


def refused(bench: Bench, capsys: pytest.CaptureFixture[str], out: Path | None = None) -> str:
    target = out or bench.tmp_path / "export"
    before = sorted(target.rglob("*")) if target.exists() else None
    capsys.readouterr()
    assert bench.run_export(target) == 2
    assert (sorted(target.rglob("*")) if target.exists() else None) == before
    return capsys.readouterr().err


def test_a_duplicate_or_a_running_attempt_is_refused(
    bench: Bench, run: Run, capsys: pytest.CaptureFixture[str]
) -> None:
    drain_id = run.drain()
    run.attempt(drain_id, 1, "succeeded")
    run.claim(drain_id, 2)
    assert "still running: org__task-2 (job 2)" in refused(bench, capsys)
    # An unstarted job counts too.
    tags = [f"swebench:instance={ONE}", f"swebench:run={RUN}"]
    add_image_job(run.store, tags_json=tags)
    error = refused(bench, capsys)
    assert f"{ONE} (job 1), {ONE} (job 7)" in error


def _tamper(folder: Path) -> None:
    (folder / "patch.diff").write_bytes(PATCH.replace(b"new", b"bad"))


def _link_patch(folder: Path) -> None:
    (folder / "patch.diff").rename(folder / "real.diff")
    (folder / "patch.diff").symlink_to("real.diff")


def _link_events(folder: Path) -> None:
    (folder / "events.jsonl").unlink()
    (folder / "events.jsonl").symlink_to("/etc/hosts")


def _remove_patch(folder: Path) -> None:
    (folder / "patch.diff").unlink()


@pytest.mark.parametrize("damage", [_tamper, _link_patch, _link_events, _remove_patch])
def test_nothing_is_written_when_one_artifact_is_not_as_recorded(
    bench: Bench, run: Run, capsys: pytest.CaptureFixture[str], damage: Callable[[Path], None]
) -> None:
    drain_id = run.drain()
    run.attempt(drain_id, 1, "succeeded")
    damage(run.attempt(drain_id, 2, "succeeded"))
    run.finish(drain_id)
    assert "org__task-2 (job 2)" in refused(bench, capsys)


def test_the_patch_is_inspected_again(
    bench: Bench, run: Run, capsys: pytest.CaptureFixture[str]
) -> None:
    """The record says that it is safe, and hash and size match."""
    drain_id = run.drain()
    run.attempt(drain_id, 1, "succeeded", patch=PATCH.replace(b"a.py", b"../x"))
    run.finish(drain_id)
    assert f"{ONE} (job 1)" in refused(bench, capsys)


def test_the_output_folder_must_be_empty_and_real(
    bench: Bench, run: Run, capsys: pytest.CaptureFixture[str]
) -> None:
    used, real, link = (bench.tmp_path / name for name in ("used", "real", "link"))
    used.mkdir()
    (used / "old.patch").touch()
    assert "empty folder" in refused(bench, capsys, used)
    real.mkdir()
    link.symlink_to(real)
    assert "real folder" in refused(bench, capsys, link)
    assert "no job belongs" in (
        bench.run_export(real, run="other") == 2 and capsys.readouterr().err
    )
    # Nothing has started yet: that is a valid, empty result.
    assert bench.run_export(real) == 0
    rows, summary = read_export(real)
    assert rows == {} and summary["unstarted"] == 6
    assert summary["estimated_cost_usd"] is None and summary["wall_s"] is None


@pytest.mark.parametrize("shape", ["link", "missing"])
def test_an_out_with_a_missing_part_before_parent_reference_is_refused(
    bench: Bench,
    run: Run,
    capsys: pytest.CaptureFixture[str],
    shape: str,
) -> None:
    drain_id = run.drain()
    run.attempt(drain_id, 1, "succeeded")
    run.finish(drain_id)
    if shape == "link":
        target = bench.tmp_path / "elsewhere"
        target.mkdir()
        link = bench.tmp_path / "link"
        link.symlink_to("elsewhere")
        out = link / "missing" / ".."
        before = sorted(path.name for path in bench.tmp_path.iterdir())
        assert bench.run_export(out) == 2
        error = capsys.readouterr().err
        assert "--out" in error and ".." in error
        assert list(target.iterdir()) == []
        assert sorted(path.name for path in bench.tmp_path.iterdir()) == before
    else:
        parent = bench.tmp_path / "out"
        parent.mkdir()
        out = parent / "missing" / ".." / "export"
        assert bench.run_export(out) == 2
        error = capsys.readouterr().err
        assert "--out" in error and ".." in error
        assert list(parent.iterdir()) == []


def test_parent_references_from_an_existing_folder_work(
    bench: Bench, run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    drain_id = run.drain()
    run.attempt(drain_id, 1, "succeeded")
    run.finish(drain_id)

    above = bench.tmp_path / "above" / "work"
    above.mkdir(parents=True)
    monkeypatch.chdir(above)
    assert bench.run_export(Path("../results")) == 0
    rows, summary = read_export(bench.tmp_path / "above" / "results")
    assert (set(rows), summary["completed_tasks"]) == ({ONE}, 1)

    work = bench.tmp_path / "inside" / "work"
    (work / "sub").mkdir(parents=True)
    monkeypatch.chdir(work)
    assert bench.run_export(Path("sub/../results")) == 0
    rows, summary = read_export(work / "results")
    assert (set(rows), summary["completed_tasks"]) == ({ONE}, 1)


@pytest.fixture
def two_done(bench: Bench, run: Run) -> list[Path]:
    """Two finished tasks; returns the folders of their attempts."""
    drain_id = run.drain()
    folders = [run.attempt(drain_id, number, "succeeded") for number in (1, 2)]
    run.finish(drain_id)
    return folders


def tree(folder: Path) -> dict[str, tuple[int, bytes | None]]:
    return {
        str(path.relative_to(folder)): (
            stat.S_IMODE(path.lstat().st_mode),
            path.read_bytes() if path.is_file() else None,
        )
        for path in (folder, *folder.rglob("*"))
    }


def test_the_export_is_the_same_in_a_new_and_in_an_empty_folder(
    bench: Bench, two_done: list[Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    new, empty, here = (bench.tmp_path / "out" / name for name in ("new", "empty", "here"))
    assert bench.run_export(new) == 0
    names = ["", "batch", "patches", "runs", f"runs/{ONE}", "runs/org__task-2"]
    files = ["batch/results.jsonl", "batch/summary.json", f"patches/{ONE}.patch"]
    files += ["patches/org__task-2.patch", f"runs/{ONE}/events.jsonl"]
    files += ["runs/org__task-2/events.jsonl"]
    expected = {name or ".": 0o700 for name in names} | dict.fromkeys(files, 0o600)
    assert {name: mode for name, (mode, _data) in tree(new).items()} == expected
    for folder in (empty, here):
        folder.mkdir()
        folder.chmod(0o750)
    assert bench.run_export(empty) == 0
    monkeypatch.chdir(here)
    assert bench.run_export(Path(".")) == 0
    # The folder that existed keeps its permissions.
    wanted = tree(new) | {".": (0o750, None)}
    assert tree(empty) == wanted and tree(here) == wanted
    assert sorted(path.name for path in new.parent.iterdir()) == ["empty", "here", "new"]


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("cut", ["error", "interrupt", "SIGINT", "SIGTERM"])
def test_a_cut_export_leaves_nothing(
    bench: Bench,
    two_done: list[Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    cut: str,
    existing: bool,
) -> None:
    parent = bench.tmp_path / "out"
    out = parent / "export"
    parent.mkdir()
    (parent / ".export-swebench-other").mkdir()  # not made by this export
    if existing:
        out.mkdir(mode=0o750)
    before = tree(parent)
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    original = export_swebench._Folder.write
    seen: list[str] = []

    def write(self: Any, name: str, data: bytes) -> None:
        original(self, name, data)
        if name != "events.jsonl" or seen:
            return
        seen.extend(path.name for path in parent.iterdir())
        assert not out.exists() or list(out.iterdir()) == []
        (temporary,) = set(seen) - {"export", ".export-swebench-other"}
        assert stat.S_IMODE((parent / temporary).stat().st_mode) == 0o700
        if cut == "error":
            raise OSError(28, "No space left on device")
        if cut == "interrupt":
            raise KeyboardInterrupt
        os.kill(os.getpid(), getattr(signal, cut))

    monkeypatch.setattr(export_swebench._Folder, "write", write)
    try:
        if cut == "SIGTERM":
            with pytest.raises(SystemExit) as stopped:
                bench.run_export(out)
            assert stopped.value.code == 143
        else:
            assert bench.run_export(out) == (2 if cut == "error" else 130)
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
    finally:
        signal.signal(signal.SIGINT, previous)
    assert seen and tree(parent) == before
    if cut == "error":
        assert "No space left" in capsys.readouterr().err
    monkeypatch.undo()
    assert bench.run_export(out) == 0


@pytest.mark.parametrize("kind", ["used", "link", "file"])
def test_an_output_folder_that_changes_meanwhile_is_not_touched(
    bench: Bench,
    two_done: list[Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    kind: str,
) -> None:
    parent, other = bench.tmp_path / "out", bench.tmp_path / "other"
    out = parent / "export"
    parent.mkdir()
    other.mkdir()
    original = export_swebench._put_in_place

    def put(*args: Any) -> None:
        if kind == "used":
            out.mkdir()
            (out / "mine").write_text("mine", encoding="utf-8")
        elif kind == "link":
            out.symlink_to(other)
        else:
            out.write_text("mine", encoding="utf-8")
        original(*args)

    monkeypatch.setattr(export_swebench, "_put_in_place", put)
    assert bench.run_export(out) == 2
    assert "was not written" in capsys.readouterr().err
    assert [path.name for path in parent.iterdir()] == ["export"] and list(other.iterdir()) == []
    if kind == "used":
        assert [path.name for path in out.iterdir()] == ["mine"]
    else:
        assert out.is_symlink() if kind == "link" else out.read_text("utf-8") == "mine"


def _link_folder(folder: Path) -> None:
    folder.rename(folder.with_name("elsewhere"))
    folder.symlink_to("elsewhere")


def _link_to_nothing(folder: Path) -> None:
    shutil.rmtree(folder)
    folder.symlink_to("nowhere")


def _file_for_folder(folder: Path) -> None:
    shutil.rmtree(folder)
    folder.touch()


@pytest.mark.parametrize(
    "damage", [_link_folder, _link_to_nothing, _file_for_folder, shutil.rmtree]
)
@pytest.mark.parametrize("above", [False, True])
def test_events_below_an_unsafe_folder_are_refused(
    bench: Bench,
    run: Run,
    capsys: pytest.CaptureFixture[str],
    damage: Callable[[Path], None],
    above: bool,
) -> None:
    drain_id = run.drain()
    # An empty patch: only the events are read from the folder.
    folder = run.attempt(drain_id, 1, "failed", patch=b"")
    run.finish(drain_id)
    (folder / "events.jsonl").unlink()
    if above:
        folder = folder.parent
    damage(folder)
    assert f"{ONE} (job 1)" in refused(bench, capsys)


def test_an_attempt_without_events_or_without_a_folder_is_exported(bench: Bench, run: Run) -> None:
    drain_id = run.drain()
    (run.attempt(drain_id, 1, "succeeded") / "events.jsonl").unlink()
    # The runner failed before it made the folder.
    shutil.rmtree(run.attempt(drain_id, 2, "failed", patch=None, exit_code=None))
    run.finish(drain_id)
    out = bench.tmp_path / "export"
    assert bench.run_export(out) == 0
    rows, _summary = read_export(out)
    assert [rows[name]["patch"] for name in (ONE, "org__task-2")] == ["exported", "none"]
    assert list((out / "runs").iterdir()) == []


@pytest.mark.parametrize("change", ["removed", "changed", "linked"])
def test_events_that_change_during_the_export_are_refused(
    bench: Bench,
    two_done: list[Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    change: str,
) -> None:
    original = export_swebench._summary
    events = two_done[1] / "events.jsonl"

    def summary(*args: Any) -> Any:
        # Between the first and the second read.
        if change == "changed":
            events.write_text(EVENTS.replace("completed", "other"), encoding="utf-8")
        else:
            events.unlink()
        if change == "linked":
            events.symlink_to("/etc/hosts")
        return original(*args)

    monkeypatch.setattr(export_swebench, "_summary", summary)
    assert "org__task-2" in refused(bench, capsys)
    assert not (bench.tmp_path / "export").exists()
    assert list(bench.tmp_path.glob(".export-swebench-*")) == []


def test_an_unsafe_name_in_a_tag_is_refused(
    bench: Bench, capsys: pytest.CaptureFixture[str]
) -> None:
    with SqliteQueueStore(bench.paths.db_path) as store:
        add_image_job(store, tags_json=["swebench:instance=../../x", f"swebench:run={RUN}"])
    assert "no usable" in refused(bench, capsys)


def test_the_package_does_not_need_the_scripts(tmp_path: Path) -> None:
    code = (
        "import sys, commandinfer.jobqueue.cli;"
        "assert not [name for name in sys.modules if name.split('.')[0] == 'scripts']"
    )
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, check=True)
