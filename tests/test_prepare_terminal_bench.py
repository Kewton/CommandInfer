"""``queue prepare-terminal-bench`` with synthetic 4.1 tasks and a fake Docker (Issue #144).

Nothing is built or pulled for real: the fake ``docker`` on ``PATH`` records each call and adds
the image that a build or a pull would have made.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from commandinfer.jobqueue import prepare_terminal_bench as prepare
from commandinfer.jobqueue.cli import cmd_queue
from test_docker_runner import run_git
from test_harbor import SEPARATE_TOML
from test_harbor_runner import (
    GRADING_SENTINEL,
    SECRETS,
    SOLUTION_SENTINEL,
    TESTS_SENTINEL,
    write_task,
)

DB_IMAGE = "example/db:1@sha256:" + "c" * 64
COMPOSE_41 = f"""
services:
  main:
    build: {{context: .}}
    depends_on:
      api: {{condition: service_started}}
  api:
    build: ./api
    mem_limit: 2g
  db:
    image: {DB_IMAGE}
"""
# A task of 4.1: no docker_image, a verifier of its own and the official limit of 8 hours.
TOML_41 = SEPARATE_TOML.replace("timeout_sec = 900.0", "timeout_sec = 28800.0")

FAKE_DOCKER = r"""#!__PYTHON__
import json, os, sys
from pathlib import Path

HERE = Path(__HERE__)
state = json.loads((HERE / "state.json").read_text())
argv = sys.argv[1:]
with (HERE / "records.jsonl").open("a") as handle:
    handle.write(json.dumps({"argv": argv, "env": dict(os.environ)}) + "\n")


def end(code=0, out="", err=""):
    (HERE / "state.json").write_text(json.dumps(state))
    sys.stdout.write(out)
    sys.stdout.flush()
    sys.stderr.write(err)
    raise SystemExit(code)


if state.get("down"):
    end(1, "", "Cannot connect to the Docker daemon\n")
if argv[:2] == ["image", "inspect"]:
    image = state["images"].get(argv[-1])
    if image is None:
        end(1, "[]\n", "Error: No such image: " + argv[-1] + "\n")
    end(0, json.dumps(image["Id"] if "Id" in argv[3] else image) + "\n")
if argv[0] in ("build", "pull"):
    platform = argv[argv.index("--platform") + 1]
    name = argv[argv.index("--tag") + 1] if argv[0] == "build" else argv[-1]
    if argv[0] == "build":
        context = Path(argv[-1])
        files = sorted(str(p.relative_to(context)) for p in context.rglob("*") if p.is_file())
        with (HERE / "contexts.jsonl").open("a") as handle:
            handle.write(json.dumps({"name": name, "context": str(context), "files": files}) + "\n")
    for marker, path in state.get("touch", {}).items():
        if marker in name:
            Path(path).write_text("changed while built\n")
    for marker, path in state.get("transient", {}).items():
        if marker in name:
            import time
            target = Path(path)
            original = target.read_bytes() if target.exists() else None
            target.write_text("changed while built\n")
            time.sleep(0.01)
            if original is None:
                target.unlink()
            else:
                target.write_bytes(original)
    if any(marker in name for marker in state.get("hang", [])):
        import subprocess, time
        # Like buildx: a child of docker, in its process group.
        child = subprocess.Popen(["sleep", "60"])
        (HERE / "pids.json").write_text(json.dumps([os.getpid(), child.pid]))
        time.sleep(60)
    for marker, reason in state["fail"].items():
        if marker in name:
            end(1, "step 1 output\n", reason + "\n")
    arch = state.get("arch", platform.split("/")[-1])
    number = len(state["images"]) + 1
    state["images"][name] = {"Id": "sha256:" + f"{number:064x}", "Architecture": arch, "Os": "linux"}
    end(0, "built\n", "")
end(2, "", "unexpected docker call: " + " ".join(argv) + "\n")
"""


class FakeDocker:
    def __init__(self, here: Path) -> None:
        self.here = here
        script = FAKE_DOCKER.replace("__PYTHON__", sys.executable).replace(
            "__HERE__", repr(str(here))
        )
        (here / "docker").write_text(script, encoding="utf-8")
        (here / "docker").chmod(0o755)
        self.set(images={}, fail={})

    def set(self, **changes: Any) -> None:
        path = self.here / "state.json"
        old = json.loads(path.read_text()) if path.exists() else {}
        path.write_text(json.dumps({**old, **changes}), encoding="utf-8")

    def images(self) -> dict[str, Any]:
        return json.loads((self.here / "state.json").read_text())["images"]

    def records(self) -> list[dict[str, Any]]:
        path = self.here / "records.jsonl"
        lines = path.read_text().splitlines() if path.exists() else []
        return [json.loads(line) for line in lines]

    def commands(self) -> list[str]:
        return [record["argv"][0] for record in self.records() if record["argv"][0] != "image"]

    def contexts(self) -> list[dict[str, Any]]:
        path = self.here / "contexts.jsonl"
        lines = path.read_text().splitlines() if path.exists() else []
        return [json.loads(line) for line in lines]


def write_41(folder: Path, compose: str = COMPOSE_41, toml: str = TOML_41) -> Path:
    """A synthetic 4.1 task, with ``[task] name``, an API service to build and a database."""
    write_task(folder, toml + f'[task]\nname = "terminal-bench/{folder.name}"\n')
    (folder / "tests/Dockerfile").write_text("FROM scratch\nCOPY test.sh /\n", encoding="utf-8")
    (folder / "environment/api").mkdir(exist_ok=True)
    (folder / "environment/api/Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
    (folder / "environment/docker-compose.yaml").write_text(compose, encoding="utf-8")
    return folder


def images_of(task_id: str, commit: str, architecture: str = "amd64") -> dict[str, Any]:
    """The images that prepare makes for a task of :func:`write_41`, as the fake Docker has them."""
    names = [
        prepare.local_image_name(task_id, commit, role)
        for role in ("main", "service-api", "verifier")
    ]
    found = {name: "sha256:" + hashlib.sha256(name.encode()).hexdigest() for name in names}
    found[DB_IMAGE] = "sha256:" + "d" * 64
    return {
        name: {"Id": digest, "Architecture": architecture, "Os": "linux", "WorkingDir": "/work"}
        for name, digest in found.items()
    }


class Checkout:
    def __init__(self, tmp_path: Path) -> None:
        self.repo = tmp_path / "checkout"
        self.tasks = self.repo / "tasks"
        self.tasks.mkdir(parents=True)
        run_git(self.repo, "init", "-q", "-b", "main")
        run_git(self.repo, "config", "user.name", "Test Author")
        run_git(self.repo, "config", "user.email", "test@example.com")

    def commit(self) -> str:
        run_git(self.repo, "add", "-A", "-f")
        run_git(self.repo, "commit", "-q", "--no-verify", "--allow-empty", "-m", "tasks")
        return run_git(self.repo, "rev-parse", "HEAD").stdout.strip()


@pytest.fixture
def docker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeDocker:
    here = tmp_path / "fake-docker"
    here.mkdir()
    monkeypatch.setenv("PATH", f"{here}:{os.environ['PATH']}")
    for name, value in SECRETS.items():
        monkeypatch.setenv(name, value)
    return FakeDocker(here)


@pytest.fixture
def checkout(tmp_path: Path) -> Checkout:
    return Checkout(tmp_path)


def run(checkout: Checkout, *options: str) -> int:
    return cmd_queue(["prepare-terminal-bench", "--tasks-dir", str(checkout.tasks), *options])


def test_list_only_then_create_then_nothing_again(
    docker: FakeDocker, checkout: Checkout, capsys: pytest.CaptureFixture[str]
) -> None:
    write_41(checkout.tasks / "alpha")
    write_41(checkout.tasks / "fp8-rmsnorm-gemm")  # excluded: a GPU task
    commit = checkout.commit()
    main, api, verifier = (
        prepare.local_image_name("alpha", commit, role)
        for role in ("main", "service-api", "verifier")
    )
    assert main == f"commandinfer-terminal-bench/alpha:{commit}-main"

    # The list builds and pulls nothing.
    assert run(checkout, "--list-only") == 0
    output = capsys.readouterr()
    assert [line.split("\t") for line in output.out.splitlines()] == [
        ["alpha", "main", "build", main, "alpha/environment"],
        ["alpha", "service-api", "build", api, "alpha/environment/api"],
        ["alpha", "service-db", "pull", DB_IMAGE, DB_IMAGE],
        ["alpha", "verifier", "build", verifier, "alpha/tests"],
    ]
    assert "1 tasks: 3 to build, 1 to pull, 0 present" in output.err
    assert "excluded from version 4.1: fp8-rmsnorm-gemm" in output.err
    assert docker.commands() == [] and docker.images() == {}

    # Creation.
    assert run(checkout) == 0
    output = capsys.readouterr()
    assert "3 built, 1 pulled, 0 present; 0 tasks failed" in output.out
    assert set(docker.images()) == {main, api, verifier, DB_IMAGE}
    builds = [r["argv"] for r in docker.records() if r["argv"][0] in ("build", "pull")]
    assert ["pull", "--platform", "linux/amd64", DB_IMAGE] in builds
    for argv in builds:
        assert argv[argv.index("--platform") + 1] == "linux/amd64"
    # tests/ goes to Docker as the context of the verifier only; solution/ never does.
    contexts = {item["name"]: item for item in docker.contexts()}
    assert contexts[verifier]["files"] == ["Dockerfile", "test.sh"]
    assert all("test.sh" not in contexts[name]["files"] for name in (main, api))
    assert all("solution" not in json.dumps(item) for item in contexts.values())
    for record in docker.records():
        assert not set(SECRETS) & set(record["env"])
    text = json.dumps(capsys.readouterr()) + output.out + output.err
    assert not any(s in text for s in (SOLUTION_SENTINEL, TESTS_SENTINEL, GRADING_SENTINEL))

    # Again: everything is there, nothing is built, pulled or removed.
    before = len(docker.records())
    assert run(checkout) == 0
    assert "0 built, 0 pulled, 4 present; 0 tasks failed" in capsys.readouterr().out
    assert [r["argv"][:2] for r in docker.records()[before:]] == [["image", "inspect"]] * 8
    assert run(checkout, "--list-only") == 0
    assert "0 to build, 0 to pull, 4 present" in capsys.readouterr().err


def test_a_failure_does_not_stop_the_other_tasks(
    docker: FakeDocker, checkout: Checkout, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in ("alpha", "beta", "gamma", "delta"):
        write_41(checkout.tasks / name)
    # beta: a service that names an image without its digest; gamma: a broken verifier build;
    # delta: an image that was already there, for another platform.
    write_41(checkout.tasks / "beta", compose=COMPOSE_41.replace(DB_IMAGE, "example/db:1"))
    commit = checkout.commit()
    docker.set(fail={f"gamma:{commit}-verifier": f"tests say {TESTS_SENTINEL}"})
    arm = prepare.local_image_name("delta", commit, "main")
    old = {"Id": "sha256:" + "e" * 64, "Architecture": "arm64", "Os": "linux"}
    docker.set(images={arm: old})

    assert run(checkout) == 1
    output = capsys.readouterr()
    errors = [line for line in output.err.splitlines() if "ERROR" in line]
    assert len(errors) == 3
    assert "beta: the image of the service db must name its digest" in errors[0]
    assert f"delta: main: local image '{arm}'" in errors[1] and "linux/arm64" in errors[1]
    assert "gamma: verifier: docker build exited 1" in errors[2]
    assert TESTS_SENTINEL not in output.out + output.err
    assert "3 tasks failed" in output.out
    images = docker.images()
    # alpha is complete; gamma's other images were made; the old image is kept as it was.
    assert {prepare.local_image_name("alpha", commit, r) for r in ("main", "verifier")} <= set(
        images
    )
    assert prepare.local_image_name("gamma", commit, "service-api") in images
    assert images[arm] == old
    assert not any(
        r["argv"][0] in ("rmi", "tag") or r["argv"][:2] == ["image", "rm"] for r in docker.records()
    )
    # A second run makes only what is still missing.
    docker.set(fail={})
    before = len(docker.records())
    assert run(checkout, "--task-ids", "alpha,gamma") == 0
    made = [r["argv"] for r in docker.records()[before:] if r["argv"][0] == "build"]
    assert [argv[argv.index("--tag") + 1] for argv in made] == [
        f"commandinfer-terminal-bench/gamma:{commit}-verifier"
    ]


def test_a_task_that_cannot_run_or_leaves_its_folder_is_named(
    docker: FakeDocker, checkout: Checkout, capsys: pytest.CaptureFixture[str]
) -> None:
    write_41(checkout.tasks / "good")
    write_41(checkout.tasks / "outside", compose=COMPOSE_41.replace("./api", "../solution"))
    write_41(
        checkout.tasks / "nothing",
        compose=COMPOSE_41.replace(f"image: {DB_IMAGE}", "expose: ['1']"),
    )
    write_41(checkout.tasks / "shared", toml=TOML_41.replace('environment_mode = "separate"', ""))
    checkout.commit()
    assert run(checkout) == 1
    errors = [line for line in capsys.readouterr().err.splitlines() if "ERROR" in line]
    assert [line.split("ERROR: ")[1].partition(":")[0] for line in errors] == [
        "nothing",
        "outside",
        "shared",
    ]
    assert "neither build nor image" in errors[0]
    assert "is not in environment/" in errors[1]
    built = {item["name"].split("/")[1].partition(":")[0] for item in docker.contexts()}
    assert built == {"good"}


def test_refusals_before_anything_is_made(
    docker: FakeDocker, checkout: Checkout, capsys: pytest.CaptureFixture[str]
) -> None:
    write_41(checkout.tasks / "alpha")
    checkout.commit()
    assert run(checkout, "--version", "2.1") == 2
    assert "needs no prepared images" in capsys.readouterr().err
    # The commit names the images, so the checkout must be unchanged.
    (checkout.tasks / "alpha" / "notes.txt").write_text("new\n", encoding="utf-8")
    assert run(checkout) == 2
    assert "must not have changed" in capsys.readouterr().err
    (checkout.tasks / "alpha" / "notes.txt").unlink()
    docker.set(down=True)
    assert run(checkout) == 2
    assert "Cannot connect" in capsys.readouterr().err
    assert docker.commands() == []


def test_local_names() -> None:
    commit = "a" * 40
    assert (
        prepare.local_image_name("Some-Task", commit, "service-Api")
        == f"commandinfer-terminal-bench/some-task:{commit}-service-Api"
    )
    for task_id in ("ends-", "a..b", "_x"):
        with pytest.raises(ValueError):
            prepare.local_image_name(task_id, commit, "main")


# --- fix 1 (Issue #144 review) ---------------------------------------------------------------


def builds(docker: FakeDocker) -> dict[str, list[str]]:
    """The argv of every build, by the name it tags."""
    found = {}
    for record in docker.records():
        argv = record["argv"]
        if argv[0] == "build":
            found[argv[argv.index("--tag") + 1]] = argv
    return found


def test_build_settings_of_compose_are_passed_on(
    docker: FakeDocker, checkout: Checkout, capsys: pytest.CaptureFixture[str]
) -> None:
    compose = COMPOSE_41.replace(
        "    build: ./api\n",
        "    build:\n      context: ./api\n      dockerfile: ../Dockerfile.api\n"
        "      no_cache: true\n      target: dev\n"
        "      args: {LEVEL: 3, MODE: fast, ON: 'true'}\n",
    )
    folder = write_41(checkout.tasks / "alpha", compose=compose)
    (folder / "environment/Dockerfile.api").write_text("FROM scratch\n", encoding="utf-8")
    listed = compose.replace("args: {LEVEL: 3, MODE: fast, ON: 'true'}", "args: [LEVEL=3, X=]")
    write_41(checkout.tasks / "beta", compose=listed)
    (checkout.tasks / "beta/environment/Dockerfile.api").write_text("FROM scratch\n")
    for name, args in (("gamma", "[LEVEL]"), ("delta", "{LEVEL: null}")):
        write_41(
            checkout.tasks / name,
            compose=compose.replace("{LEVEL: 3, MODE: fast, ON: 'true'}", args),
        )
    write_41(checkout.tasks / "epsilon", compose=compose.replace("target: dev", "network: host"))
    write_41(
        checkout.tasks / "zeta",
        compose=compose.replace("../Dockerfile.api", "../../tests/Dockerfile"),
    )
    for name in ("gamma", "delta", "epsilon", "zeta"):
        (checkout.tasks / name / "environment/Dockerfile.api").write_text("FROM scratch\n")
    commit = checkout.commit()
    assert run(checkout) == 1
    errors = [line for line in capsys.readouterr().err.splitlines() if "ERROR" in line]
    assert [line.split("ERROR: ")[1].partition(":")[0] for line in errors] == [
        "delta",
        "epsilon",
        "gamma",
        "zeta",
    ]
    assert "has no value" in errors[0] and "has no value" in errors[2]
    assert "may only have context, dockerfile, args, target and no_cache" in errors[1]
    assert "is not a file in environment/" in errors[3]
    found = builds(docker)
    api = found[f"commandinfer-terminal-bench/alpha:{commit}-service-api"]
    # The Dockerfile is relative to the context, and may lie beside it in environment/.
    assert api[api.index("--file") + 1].endswith("alpha/environment/Dockerfile.api")
    assert api[-1].endswith("alpha/environment/api")
    pairs = [api[i + 1] for i, item in enumerate(api) if item == "--build-arg"]
    assert pairs == ["LEVEL=3", "MODE=fast", "ON=true"]
    assert api[api.index("--target") + 1] == "dev" and "--no-cache" in api
    beta = found[f"commandinfer-terminal-bench/beta:{commit}-service-api"]
    assert [beta[i + 1] for i, item in enumerate(beta) if item == "--build-arg"] == [
        "LEVEL=3",
        "X=",
    ]
    main = found[f"commandinfer-terminal-bench/alpha:{commit}-main"]
    assert "--no-cache" not in main and "--target" not in main and "--build-arg" not in main


def test_time_limits_of_builds_and_pulls(checkout: Checkout) -> None:
    folder = write_41(
        checkout.tasks / "alpha",
        toml=TOML_41.replace('workdir = "/work"', 'workdir = "/work"\nbuild_timeout_sec = 100.0'),
    )
    plan = prepare.plan_task(folder, "alpha", "a" * 40)
    limits = {spec.role: spec.timeout for spec in plan.specs}
    # Three times the task's limit for a build; the pull limit for a pull.
    assert limits == {"main": 300.0, "service-api": 300.0, "service-db": 3600.0, "verifier": 300.0}


def test_main_without_build_uses_its_pinned_image(
    docker: FakeDocker, checkout: Checkout, capsys: pytest.CaptureFixture[str]
) -> None:
    pinned = "example/main:2@sha256:" + "f" * 64
    write_41(
        checkout.tasks / "alpha",
        compose=COMPOSE_41.replace("    build: {context: .}\n", f"    image: {pinned}\n"),
    )
    write_41(
        checkout.tasks / "beta",
        compose=COMPOSE_41.replace("    build: {context: .}\n", "    image: example/main:2\n"),
    )
    write_41(
        checkout.tasks / "gamma", compose=COMPOSE_41.replace(DB_IMAGE, "-x@sha256:" + "c" * 64)
    )
    commit = checkout.commit()
    assert run(checkout, "--list-only") == 1
    output = capsys.readouterr()
    lines = [line.split("\t") for line in output.out.splitlines()]
    assert lines[0] == ["alpha", "main", "pull", pinned, pinned]
    assert "beta: the image of the service main must name its digest" in output.err
    assert "gamma: the image of the service db must name its digest" in output.err
    plan = prepare.plan_task(checkout.tasks / "alpha", "alpha", commit)
    assert plan.task.docker_image == pinned


def test_the_last_lines_of_a_failed_build_are_shown(
    docker: FakeDocker, checkout: Checkout, capsys: pytest.CaptureFixture[str]
) -> None:
    write_41(checkout.tasks / "alpha")
    write_41(checkout.tasks / "beta")
    commit = checkout.commit()
    output = "\n".join(f"output line {number:02}" for number in range(1, 31))
    docker.set(
        fail={
            f"alpha:{commit}-service-api": output,
            f"beta:{commit}-verifier": f"{output}\n{TESTS_SENTINEL}",
        }
    )
    assert run(checkout) == 1
    err = capsys.readouterr().err
    assert "alpha: service-api: docker build exited 1" in err
    shown = [line.strip() for line in err.splitlines() if "| output line" in line]
    assert shown == [f"| output line {number:02}" for number in range(11, 31)]
    assert "beta: verifier: docker build exited 1\n" in err
    assert TESTS_SENTINEL not in err


def test_a_commit_that_changes_during_a_build_stops_the_run(
    docker: FakeDocker, checkout: Checkout, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in ("alpha", "beta", "gamma"):
        write_41(checkout.tasks / name)
    commit = checkout.commit()
    docker.set(touch={f"beta:{commit}-service-api": str(checkout.tasks / "beta" / "new.txt")})
    assert run(checkout) == 1
    err = capsys.readouterr().err
    assert "beta: the commit of --tasks-dir changed while it was built" in err
    stopped = next(line for line in err.splitlines() if "stopped before the remaining" in line)
    assert f"commandinfer-terminal-bench/beta:{commit}-main" in stopped
    assert f"commandinfer-terminal-bench/beta:{commit}-service-api" in stopped
    assert f"commandinfer-terminal-bench/beta:{commit}-verifier" in stopped
    assert "alpha" not in stopped
    # gamma is not built; nothing is removed.
    assert not any("gamma" in name for name in builds(docker))
    assert not any(r["argv"][0] == "rmi" for r in docker.records())


@pytest.mark.parametrize("changed", ["task.toml", "tests/test.sh"])
def test_a_task_folder_that_changes_and_returns_during_a_build_stops_the_run(
    docker: FakeDocker, checkout: Checkout, capsys: pytest.CaptureFixture[str], changed: str
) -> None:
    for name in ("alpha", "beta"):
        write_41(checkout.tasks / name)
    commit = checkout.commit()
    target = checkout.tasks / "alpha" / changed
    docker.set(transient={f"alpha:{commit}-main": str(target)})
    assert run(checkout) == 1
    err = capsys.readouterr().err
    assert "alpha: the task folder changed while it was built" in err
    stopped = next(line for line in err.splitlines() if "stopped before the remaining" in line)
    assert f"commandinfer-terminal-bench/alpha:{commit}-main" in stopped
    assert f"commandinfer-terminal-bench/alpha:{commit}-service-api" in stopped
    assert f"commandinfer-terminal-bench/alpha:{commit}-verifier" in stopped
    assert not any("beta" in name for name in builds(docker))
    assert not any(r["argv"][0] == "rmi" for r in docker.records())


def test_a_change_inside_solution_does_not_stop_the_run(
    docker: FakeDocker, checkout: Checkout
) -> None:
    write_41(checkout.tasks / "alpha")
    commit = checkout.commit()
    target = checkout.tasks / "alpha" / "solution" / "solve.sh"
    docker.set(transient={f"alpha:{commit}-main": str(target)})
    assert run(checkout) == 0


def test_docker_gets_only_listed_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("DOCKER_HOST", "DOCKER_CONFIG", "BUILDKIT_PROGRESS", "XDG_RUNTIME_DIR"):
        monkeypatch.setenv(name, "kept")
    for name in ("DOCKER_AUTH_CONFIG", "DOCKER_SOMETHING", "BUILDKIT_SECRET", "XDG_DATA_HOME"):
        monkeypatch.setenv(name, "left out")
    env = prepare.docker_env()
    assert {"DOCKER_HOST", "DOCKER_CONFIG", "BUILDKIT_PROGRESS", "XDG_RUNTIME_DIR"} <= set(env)
    assert not {"DOCKER_AUTH_CONFIG", "DOCKER_SOMETHING", "BUILDKIT_SECRET", "XDG_DATA_HOME"} & set(
        env
    )


def test_list_only_shows_an_image_of_another_platform(
    docker: FakeDocker, checkout: Checkout, capsys: pytest.CaptureFixture[str]
) -> None:
    write_41(checkout.tasks / "alpha")
    commit = checkout.commit()
    main = prepare.local_image_name("alpha", commit, "main")
    docker.set(images={main: {"Id": "sha256:" + "e" * 64, "Architecture": "arm64", "Os": "linux"}})
    assert run(checkout, "--list-only") == 1
    output = capsys.readouterr()
    assert output.out.splitlines()[0].split("\t")[2] == "other-platform"
    assert "1 present for another platform than linux/amd64" in output.err


# --- ending the process group of docker ------------------------------------------------------


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.fixture
def hang(docker: FakeDocker) -> Any:
    """Make builds of a name hang with a child; return the pids, and end what is left at the end."""
    pids_file = docker.here / "pids.json"

    def pids(wait: float = 10.0) -> list[int]:
        deadline = time.monotonic() + wait
        while not pids_file.exists():
            assert time.monotonic() < deadline, "the fake docker did not start"
            time.sleep(0.02)
        time.sleep(0.05)
        return json.loads(pids_file.read_text())

    yield pids
    if pids_file.exists():
        for pid in json.loads(pids_file.read_text()):
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(pid, signal.SIGKILL)


def gone(pids: list[int]) -> bool:
    deadline = time.monotonic() + 3
    while any(alive(pid) for pid in pids) and time.monotonic() < deadline:
        time.sleep(0.02)
    return not any(alive(pid) for pid in pids)


def test_a_build_that_takes_too_long_is_ended_with_its_children(
    docker: FakeDocker, checkout: Checkout, hang: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    quick = TOML_41.replace('workdir = "/work"', 'workdir = "/work"\nbuild_timeout_sec = 0.3')
    write_41(checkout.tasks / "alpha", toml=quick)
    write_41(checkout.tasks / "beta", toml=quick)
    commit = checkout.commit()
    docker.set(hang=[f"alpha:{commit}-service-api"])
    assert run(checkout) == 1
    assert gone(hang())
    err = capsys.readouterr().err
    assert "alpha: service-api: docker build timed out after 0.9 seconds" in err
    # A timeout fails the task only.
    assert f"commandinfer-terminal-bench/beta:{commit}-verifier" in builds(docker)


@pytest.mark.parametrize("number", [signal.SIGINT, signal.SIGTERM])
def test_an_interruption_ends_the_build_with_its_children_and_the_run(
    docker: FakeDocker,
    checkout: Checkout,
    hang: Any,
    number: signal.Signals,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    sigterm = signal.getsignal(signal.SIGTERM)
    try:
        write_41(checkout.tasks / "alpha")
        write_41(checkout.tasks / "beta")
        commit = checkout.commit()
        docker.set(hang=[f"alpha:{commit}-service-api"])
        found: list[list[int]] = []

        def send() -> None:
            found.append(hang())
            os.kill(os.getpid(), number)

        thread = threading.Thread(target=send)
        thread.start()
        assert run(checkout) == 130
        thread.join()
        assert gone(found[0])
        assert not any("beta" in name for name in builds(docker))
        # SIGTERM has its handler back.
        assert signal.getsignal(signal.SIGTERM) == sigterm
    finally:
        signal.signal(signal.SIGINT, previous)


# --- repeated interruption while stopping and output after it (Issue #151) --------------------


@pytest.mark.parametrize("number", [signal.SIGINT, signal.SIGTERM])
def test_repeated_signals_do_not_cut_the_stop_of_the_group(
    docker: FakeDocker,
    checkout: Checkout,
    hang: Any,
    number: signal.Signals,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous_int = signal.getsignal(signal.SIGINT)
    previous_term = signal.getsignal(signal.SIGTERM)
    real_stop = prepare.stop_process_group
    calls: list[int] = []

    def stopping(pid: int, *, timeout: float = 5.0, leader: Any = None) -> bool:
        calls.append(pid)
        if len(calls) == 1:
            os.kill(os.getpid(), number)
            time.sleep(0.05)
            os.kill(os.getpid(), number)
        return real_stop(pid, timeout=timeout, leader=leader)

    monkeypatch.setattr(prepare, "stop_process_group", stopping)
    try:
        write_41(checkout.tasks / "alpha")
        write_41(checkout.tasks / "beta")
        commit = checkout.commit()
        docker.set(hang=[f"alpha:{commit}-service-api"])
        found: list[list[int]] = []

        def send() -> None:
            found.append(hang())
            os.kill(os.getpid(), number)

        thread = threading.Thread(target=send)
        thread.start()
        assert run(checkout) == 130
        thread.join()
        assert calls
        assert gone(found[0])
        assert not any("beta" in name for name in builds(docker))
        assert signal.getsignal(signal.SIGINT) == previous_int
        assert signal.getsignal(signal.SIGTERM) == previous_term
    finally:
        signal.signal(signal.SIGINT, previous_int)
        signal.signal(signal.SIGTERM, previous_term)


@pytest.mark.parametrize("gone", [False, True])
def test_a_stopped_group_does_not_wait_without_a_limit_for_its_output(
    monkeypatch: pytest.MonkeyPatch, gone: bool
) -> None:
    events: list[str] = []

    class Pipe:
        closed = False

        def close(self) -> None:
            self.closed = True

    class Process:
        pid = 4242
        stdin = stderr = None
        stdout = Pipe()

        def communicate(self, timeout: float | None = None) -> Any:
            if timeout is None:
                events.append("unbounded")
                raise AssertionError("communicate without a limit")
            if not events:
                events.append("initial")
                raise subprocess.TimeoutExpired(["docker"], timeout)
            events.append("after-stop")
            if gone:
                raise subprocess.TimeoutExpired(["docker"], timeout)
            return b"", None

    process = Process()
    monkeypatch.setattr(prepare.subprocess, "Popen", lambda *args, **kwargs: process)
    monkeypatch.setattr(prepare, "stop_process_group", lambda *args, **kwargs: gone)
    with pytest.raises(prepare.TerminalBenchPrepareError, match="timed out and could not be ended"):
        prepare._run_group(["docker", "build"], timeout=0.1)
    assert "unbounded" not in events
    assert process.stdout.closed
    if not gone:
        assert events == ["initial"]
    else:
        assert events == ["initial", "after-stop"]


# --- review leftovers (Issue #151) -----------------------------------------------------------


def send_to_main_thread(number: int) -> None:
    ident = threading.main_thread().ident
    assert ident is not None
    signal.pthread_kill(ident, number)


@pytest.mark.parametrize(
    "ignored",
    [
        (signal.SIGINT,),
        (signal.SIGTERM,),
        (signal.SIGINT, signal.SIGTERM),
    ],
)
def test_ignored_signals_are_not_replaced_or_restored(ignored: tuple[signal.Signals, ...]) -> None:
    previous_int = signal.getsignal(signal.SIGINT)
    previous_term = signal.getsignal(signal.SIGTERM)

    def int_handler(signum: int, frame: Any) -> None:
        return None

    def term_handler(signum: int, frame: Any) -> None:
        return None

    starting: dict[signal.Signals, Any] = {
        signal.SIGINT: int_handler,
        signal.SIGTERM: term_handler,
    }
    for number in ignored:
        starting[number] = signal.SIG_IGN
    signal.signal(signal.SIGINT, starting[signal.SIGINT])
    signal.signal(signal.SIGTERM, starting[signal.SIGTERM])
    interrupted = False
    try:
        try:
            with prepare._sigterm_interrupts():
                for number in ignored:
                    assert signal.getsignal(number) is signal.SIG_IGN
                for number in (signal.SIGINT, signal.SIGTERM):
                    if number not in ignored:
                        assert signal.getsignal(number) is not starting[number]
                for number in ignored:
                    send_to_main_thread(number)
                time.sleep(0.02)
        except KeyboardInterrupt:
            interrupted = True
        assert not interrupted
        assert signal.getsignal(signal.SIGINT) is starting[signal.SIGINT]
        assert signal.getsignal(signal.SIGTERM) is starting[signal.SIGTERM]
    finally:
        signal.signal(signal.SIGINT, previous_int)
        signal.signal(signal.SIGTERM, previous_term)


@pytest.mark.parametrize(
    ("first", "second", "raised"),
    [
        (signal.SIGINT, signal.SIGINT, KeyboardInterrupt),
        (signal.SIGINT, signal.SIGTERM, KeyboardInterrupt),
        (signal.SIGTERM, signal.SIGINT, prepare.PrepareTerminated),
        (signal.SIGTERM, signal.SIGTERM, prepare.PrepareTerminated),
    ],
)
def test_the_first_signal_interrupts_and_later_signals_do_nothing(
    first: signal.Signals, second: signal.Signals, raised: type[BaseException]
) -> None:
    previous_int = signal.getsignal(signal.SIGINT)
    previous_term = signal.getsignal(signal.SIGTERM)

    def int_handler(signum: int, frame: Any) -> None:
        raise AssertionError("the old SIGINT handler ran")

    def term_handler(signum: int, frame: Any) -> None:
        raise AssertionError("the old SIGTERM handler ran")

    signal.signal(signal.SIGINT, int_handler)
    signal.signal(signal.SIGTERM, term_handler)
    try:
        with prepare._sigterm_interrupts():
            caught: BaseException | None = None
            try:
                send_to_main_thread(first)
                time.sleep(0.02)
            except BaseException as exc:
                caught = exc
            assert type(caught) is raised
            send_to_main_thread(second)
            time.sleep(0.02)
        assert signal.getsignal(signal.SIGINT) is int_handler
        assert signal.getsignal(signal.SIGTERM) is term_handler
    finally:
        signal.signal(signal.SIGINT, previous_int)
        signal.signal(signal.SIGTERM, previous_term)


@pytest.mark.parametrize("outcome", ["normal", "failure"])
def test_handlers_return_after_normal_or_failed_work(outcome: str) -> None:
    previous_int = signal.getsignal(signal.SIGINT)
    previous_term = signal.getsignal(signal.SIGTERM)

    def int_handler(signum: int, frame: Any) -> None:
        return None

    def term_handler(signum: int, frame: Any) -> None:
        return None

    signal.signal(signal.SIGINT, int_handler)
    signal.signal(signal.SIGTERM, term_handler)
    try:
        if outcome == "normal":
            with prepare._sigterm_interrupts():
                assert signal.getsignal(signal.SIGINT) is not int_handler
                assert signal.getsignal(signal.SIGTERM) is not term_handler
        else:
            with pytest.raises(RuntimeError, match="boom"):
                with prepare._sigterm_interrupts():
                    assert signal.getsignal(signal.SIGINT) is not int_handler
                    assert signal.getsignal(signal.SIGTERM) is not term_handler
                    raise RuntimeError("boom")
        assert signal.getsignal(signal.SIGINT) is int_handler
        assert signal.getsignal(signal.SIGTERM) is term_handler
    finally:
        signal.signal(signal.SIGINT, previous_int)
        signal.signal(signal.SIGTERM, previous_term)


@pytest.mark.parametrize("first", [signal.SIGINT, signal.SIGTERM])
def test_signals_during_the_stop_after_an_interruption_do_not_cut_it(
    docker: FakeDocker,
    checkout: Checkout,
    hang: Any,
    monkeypatch: pytest.MonkeyPatch,
    first: signal.Signals,
) -> None:
    previous_int = signal.getsignal(signal.SIGINT)
    previous_term = signal.getsignal(signal.SIGTERM)

    def term_handler(signum: int, frame: Any) -> None:
        raise prepare.PrepareTerminated

    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, term_handler)
    real_stop = prepare.stop_process_group
    calls: list[int] = []

    def stopping(pid: int, *, timeout: float = 5.0, leader: Any = None) -> bool:
        calls.append(pid)
        if len(calls) == 1:
            for number in (signal.SIGINT, signal.SIGTERM, signal.SIGTERM, signal.SIGINT):
                send_to_main_thread(number)
                time.sleep(0.02)
        return real_stop(pid, timeout=timeout, leader=leader)

    monkeypatch.setattr(prepare, "stop_process_group", stopping)
    try:
        write_41(checkout.tasks / "alpha")
        write_41(checkout.tasks / "beta")
        commit = checkout.commit()
        docker.set(hang=[f"alpha:{commit}-service-api"])
        found: list[list[int]] = []

        def send() -> None:
            found.append(hang())
            send_to_main_thread(first)

        thread = threading.Thread(target=send)
        thread.start()
        assert run(checkout) == 130
        thread.join()
        assert calls
        assert gone(found[0])
        assert not any("beta" in name for name in builds(docker))
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
        assert signal.getsignal(signal.SIGTERM) is term_handler
    finally:
        signal.signal(signal.SIGINT, previous_int)
        signal.signal(signal.SIGTERM, previous_term)


@pytest.mark.parametrize("number", [signal.SIGINT, signal.SIGTERM])
def test_a_signal_during_a_timeout_stop_still_ends_the_group_and_interrupts(
    docker: FakeDocker,
    checkout: Checkout,
    hang: Any,
    monkeypatch: pytest.MonkeyPatch,
    number: signal.Signals,
) -> None:
    previous_int = signal.getsignal(signal.SIGINT)
    previous_term = signal.getsignal(signal.SIGTERM)

    def term_handler(signum: int, frame: Any) -> None:
        raise prepare.PrepareTerminated

    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, term_handler)
    real_stop = prepare.stop_process_group
    calls: list[int] = []

    def stopping(pid: int, *, timeout: float = 5.0, leader: Any = None) -> bool:
        calls.append(pid)
        if len(calls) == 1:
            send_to_main_thread(number)
            time.sleep(0.05)
        return real_stop(pid, timeout=timeout, leader=leader)

    monkeypatch.setattr(prepare, "stop_process_group", stopping)
    try:
        quick = TOML_41.replace('workdir = "/work"', 'workdir = "/work"\nbuild_timeout_sec = 0.1')
        write_41(checkout.tasks / "alpha", toml=quick)
        write_41(checkout.tasks / "beta", toml=quick)
        commit = checkout.commit()
        docker.set(hang=[f"alpha:{commit}-service-api"])
        assert run(checkout) == 130
        assert len(calls) >= 2
        assert gone(hang())
        assert not any("beta" in name for name in builds(docker))
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
        assert signal.getsignal(signal.SIGTERM) is term_handler
    finally:
        signal.signal(signal.SIGINT, previous_int)
        signal.signal(signal.SIGTERM, previous_term)


def test_a_failed_stop_after_a_signal_closes_the_pipe_and_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous_int = signal.getsignal(signal.SIGINT)
    previous_term = signal.getsignal(signal.SIGTERM)

    def term_handler(signum: int, frame: Any) -> None:
        raise prepare.PrepareTerminated

    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, term_handler)

    class Pipe:
        closed = False

        def close(self) -> None:
            self.closed = True

    class Process:
        pid = 4242
        stdin = stderr = None
        stdout = Pipe()

        def communicate(self, timeout: float | None = None) -> Any:
            raise subprocess.TimeoutExpired(["docker"], timeout or 0.01)

    process = Process()
    calls: list[int] = []

    def stopping(pid: int, *, timeout: float = 5.0, leader: Any = None) -> bool:
        calls.append(pid)
        if len(calls) == 1:
            send_to_main_thread(signal.SIGINT)
            time.sleep(0.05)
        return False

    monkeypatch.setattr(prepare.subprocess, "Popen", lambda *args, **kwargs: process)
    monkeypatch.setattr(prepare, "stop_process_group", stopping)
    try:
        with pytest.raises(
            prepare.TerminalBenchPrepareError, match="timed out and could not be ended"
        ):
            with prepare._sigterm_interrupts():
                prepare._run_group(["docker", "build"], timeout=0.01)
        assert len(calls) >= 2
        assert process.stdout.closed
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
        assert signal.getsignal(signal.SIGTERM) is term_handler
    finally:
        signal.signal(signal.SIGINT, previous_int)
        signal.signal(signal.SIGTERM, previous_term)


def test_a_folder_change_keeps_the_failure_of_the_same_task(
    docker: FakeDocker, checkout: Checkout, capsys: pytest.CaptureFixture[str]
) -> None:
    write_41(checkout.tasks / "alpha")
    commit = checkout.commit()
    target = checkout.tasks / "alpha" / "task.toml"
    docker.set(
        transient={f"alpha:{commit}-main": str(target)},
        fail={f"alpha:{commit}-service-api": "boom"},
    )
    assert run(checkout) == 1
    err = capsys.readouterr().err
    assert "alpha: service-api: docker build exited 1" in err
    assert "the task folder changed while it was built" in err


def _plan_for_folder(tmp_path: Path, name: str = "alpha") -> tuple[Path, prepare.TaskPlan, str]:
    task = write_41(tmp_path / name)
    commit = "a" * 40
    return task, prepare.plan_task(task, name, commit), commit


@pytest.mark.parametrize("error_type", [KeyboardInterrupt, RuntimeError])
def test_a_folder_change_announces_built_images_before_reraising(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error_type: type[BaseException]
) -> None:
    task, plan, commit = _plan_for_folder(tmp_path)
    target = task / "task.toml"
    messages: list[str] = []
    error = error_type("stop")

    def fake_make(spec: prepare.ImageSpec, *, platform: str, docker_bin: str) -> str | None:
        if spec.role == prepare.ROLE_MAIN:
            target.write_text(
                target.read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8"
            )
            return None
        raise error

    monkeypatch.setattr(prepare, "image_state", lambda *args, **kwargs: False)
    monkeypatch.setattr(prepare, "_make", fake_make)
    monkeypatch.setattr(prepare, "_pin", lambda *args, **kwargs: None)
    with pytest.raises(error_type) as raised:
        prepare.prepare_images(
            {"alpha": plan},
            platform="linux/amd64",
            commit=commit,
            read_commit=lambda: commit,
            progress=messages.append,
        )
    assert raised.value is error
    changed = [
        message for message in messages if "the task folder changed while it was built" in message
    ]
    assert len(changed) == 1
    main_name = prepare.local_image_name("alpha", commit, "main")
    assert main_name in changed[0]
    assert prepare.local_image_name("alpha", commit, "service-api") not in changed[0]


def test_a_folder_change_on_the_normal_path_is_only_in_the_final_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task, plan, commit = _plan_for_folder(tmp_path)
    target = task / "task.toml"
    messages: list[str] = []

    def fake_make(spec: prepare.ImageSpec, *, platform: str, docker_bin: str) -> str | None:
        if spec.role == prepare.ROLE_MAIN:
            target.write_text(
                target.read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8"
            )
        return None

    monkeypatch.setattr(prepare, "image_state", lambda *args, **kwargs: False)
    monkeypatch.setattr(prepare, "_make", fake_make)
    monkeypatch.setattr(prepare, "_pin", lambda *args, **kwargs: None)
    report = prepare.prepare_images(
        {"alpha": plan},
        platform="linux/amd64",
        commit=commit,
        read_commit=lambda: commit,
        progress=messages.append,
    )
    assert not any("the task folder changed while it was built" in message for message in messages)
    assert report.failed == {"alpha": "the task folder changed while it was built"}
    assert report.stopped is not None
    for role in ("main", "service-api", "verifier"):
        name = prepare.local_image_name("alpha", commit, role)
        assert report.stopped.count(name) == 1


def test_a_commit_change_keeps_the_failure_of_the_same_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, plan, commit = _plan_for_folder(tmp_path)
    later = "b" * 40
    commits = iter((commit, later))

    def fake_prepare(
        task_id: str,
        plan: prepare.TaskPlan,
        report: prepare.PrepareReport,
        done: set[str],
        platform: str,
        docker_bin: str,
        progress: Any,
    ) -> list[str]:
        report.failed[task_id] = "service-api: docker build exited 1"
        return []

    monkeypatch.setattr(prepare, "_prepare_task", fake_prepare)
    report = prepare.prepare_images(
        {"alpha": plan},
        platform="linux/amd64",
        commit=commit,
        read_commit=lambda: next(commits),
        progress=lambda message: None,
    )
    reason = report.failed["alpha"]
    assert "service-api: docker build exited 1" in reason
    assert "the commit of --tasks-dir changed while it was built" in reason
    assert report.stopped is not None and commit in report.stopped


def test_the_folder_fingerprint_does_not_follow_links_or_read_tests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = tmp_path / "alpha"
    (task / "tests").mkdir(parents=True)
    test_file = task / "tests" / "test.sh"
    test_file.write_text("secret tests\n", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_file = outside / "data.txt"
    outside_file.write_text("one\n", encoding="utf-8")
    (task / "link").symlink_to(outside, target_is_directory=True)
    (task / "tests-link").symlink_to(task / "tests", target_is_directory=True)
    (task / "solution").mkdir()
    (task / "solution" / "solve.sh").write_text("gold\n", encoding="utf-8")
    test_file.chmod(0)
    reads: list[str] = []
    real_open = open

    def opened(file: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(file, (str, bytes, os.PathLike)):
            target = Path(os.fsdecode(file))
            if target.is_relative_to(task / "tests"):
                reads.append(str(target))
                raise AssertionError("tests/ content was read")
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr("builtins.open", opened)
    try:
        before = prepare._folder_fingerprint(task)
        names = {entry[0] for entry in before}
        assert "link" in names and "tests-link" in names
        assert "tests/test.sh" in names
        assert not any(name.startswith(("link/", "tests-link/", "solution")) for name in names)
        outside_file.write_text("two\n", encoding="utf-8")
        assert prepare._folder_fingerprint(task) == before
        assert reads == []
    finally:
        test_file.chmod(0o600)
