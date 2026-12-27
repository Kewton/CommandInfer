"""``queue prepare-terminal-bench`` with synthetic 4.1 tasks and a fake Docker (Issue #144).

Nothing is built or pulled for real: the fake ``docker`` on ``PATH`` records each call and adds
the image that a build or a pull would have made.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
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
