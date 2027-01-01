"""Tests for Harbor tasks with recorded images: Compose and a separate verifier (Issue #134).

Harbor and Docker are the fakes of ``test_harbor_runner``; the tasks are synthetic.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from commandinfer.runners import docker_base
from commandinfer.runners import harbor as harbor_module
from commandinfer.runners.base import RunnerExecutionError, RunnerUnavailableError
from commandinfer.runners.docker_base import AttemptInterruptedError, _process_start_time
from commandinfer.runners.harbor import HarborRunner, TaskImages, load_task, read_compose
from test_docker_runner import DIGEST_A, RAW_TOKEN
from test_harbor_runner import (
    GRADING_SENTINEL,
    IMAGE,
    IMAGES,
    SECRETS,
    SOLUTION_SENTINEL,
    TASK_TOML,
    TESTS_SENTINEL,
    Env,
    decide,
    leave_behind,
    reclaim,
    write_task,
)
from test_harbor_runner import env as fake  # noqa: F401  (fixture)

API, DB, VERIFIER, OTHER = ("sha256:" + digit * 64 for digit in "6789")
ALL_IMAGES = {
    **IMAGES,
    **{name: {**IMAGES[IMAGE], "Id": name} for name in (API, DB, VERIFIER, OTHER)},
}
SEPARATE_TOML = (
    'artifacts = ["/work/answer.txt", { source = "/log", service = "api" }]\n'
    + TASK_TOML.replace(f'docker_image = "{IMAGE}"\n', "").replace(
        "[verifier]", '[verifier]\nenvironment_mode = "separate"'
    )
)
COMPOSE = """
services:
  main:
    build: {context: .}
    depends_on:
      api: {condition: service_healthy}
    environment:
      - API=http://api:5000
    cap_add: [SYS_PTRACE]
  api:
    build: ./api
    pull_policy: build
    expose: ["5000"]
    cpus: 1.5
    healthcheck:
      test: ["CMD-SHELL", "for p in 1 2; do nc -z localhost $$p || [ $? -eq 28 ]; done"]
      retries: 3
      interval: 2s
  db:
    image: example/db:1@sha256:0000
    environment: {FAST: yes, SIZE: 010, RATIO: 1.0}
    volumes: ["data:/var/lib/db", "./seed:/seed:ro"]
volumes:
  data:
"""
SHARED = """
services:
  main: {network_mode: "service:api"}
  api: {build: .}
  db: {build: .}
"""


def separate_task(folder: Path, compose: str | None = COMPOSE, toml: str = SEPARATE_TOML) -> Path:
    write_task(folder, toml)
    (folder / "tests/Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
    (folder / "environment/seed").mkdir(exist_ok=True)
    (folder / "environment/seed/rows.sql").write_text("rows\n", encoding="utf-8")
    if compose is not None:
        (folder / "environment/docker-compose.yaml").write_text(compose, encoding="utf-8")
    return folder


def options(services: dict[str, Any] | None = None, version: str = "4.1", **images: Any) -> Any:
    services = {"api": API, "db": DB} if services is None else services
    images = {"services": services, "verifier": VERIFIER, **images}
    info = {"benchmark": "terminal-bench", "version": version, "task": "answer", "images": images}
    return {"harbor": info}


@pytest.fixture
def env(fake: Env) -> Env:  # noqa: F811
    separate_task(fake.task)
    fake.docker(images=ALL_IMAGES)
    fake.set(network="public", collect=["api"])
    original = fake.job

    def job(script: str = "true", **overrides: Any) -> Any:
        return original(script, **{"options": options(), **overrides})

    fake.job = job  # type: ignore[method-assign]
    return fake


def assert_nothing_left(env: Env) -> None:
    assert env.state()["images"] == ALL_IMAGES
    env.docker(images=IMAGES)
    env.assert_nothing_left()


def plans(env: Env) -> list[dict[str, Any]]:
    """Keep the plan of every attempt, which is removed with its folder."""
    seen: list[dict[str, Any]] = []
    executor: Any = env.runner.executor
    original = executor._write_plan

    def write(*args: Any) -> Path:
        path = original(*args)
        seen.append(json.loads(path.read_text(encoding="utf-8")))
        return path

    executor._write_plan = write
    return seen


def at_the_start_of_the_agent(env: Env) -> list[dict[str, Any]]:
    seen: list[dict[str, Any]] = []
    executor: Any = env.runner.executor
    original = executor._register_attempt_token

    def register(*args: Any) -> Any:
        seen.append(env.state())
        return original(*args)

    executor._register_attempt_token = register
    return seen


# A whole attempt


def test_the_steps_come_in_order(env: Env) -> None:
    outcome = env.run('echo \'{"stop_reason":"completed"}\' > /out/events.jsonl')

    assert outcome.last_error is None
    assert decide(outcome).status == "review_ready"
    # No container changes its network, and only the proxy leaves before the grading.
    assert env.steps() == [
        "harbor",
        "connect_attempt_network",
        "register_token",
        "wait_for_generation",
        "agent",
        "stop-agent",
        "revoke_token",
        "finalize_stats",
        "disconnect_attempt_network",
        "collect",
        "grade",
    ]
    records = env.records()
    created = next(
        i for i, e in enumerate(records) if e.get("argv", [])[:2] == ["network", "create"]
    )
    started = next(i for i, e in enumerate(records) if e.get("name") == "harbor")
    assert created < started and "--internal" in records[created]["argv"]
    facts = env.facts()
    assert (facts["outcome"], facts["isolated"]) == ("correct", True)
    assert facts["verifier_environment"] == "separate"
    assert facts["service_image_ids"] == {"main": DIGEST_A, "api": API, "db": DB}
    assert facts["verifier_image_id"] == VERIFIER
    assert facts["task_tools_not_given"] == {"mcp_servers": [], "skills": False}
    assert facts["cleanup_confirmed"] is True
    assert_nothing_left(env)


def test_every_service_starts_in_the_internal_network(env: Env) -> None:
    seen = at_the_start_of_the_agent(env)
    env.run()
    network = env.metadata()["network_name"]
    (state,) = seen
    assert set(state["networks"]) == {network} and state["networks"][network]["Internal"]
    containers = {
        item["Config"]["Labels"]["com.docker.compose.service"]: item
        for item in state["containers"].values()
    }
    assert set(containers) == {"main", "api", "db"}
    for service, item in containers.items():
        networks = item["NetworkSettings"]["Networks"]
        assert set(networks) == {network}
        # The name of the service is what the others reach it by.
        assert service in networks[network]["Aliases"]
        assert item["Config"]["Labels"]["commandinfer.ownership"] == env.metadata()["ownership"]
    (address,) = [reg.container_ip for reg in env.session.registered]
    assert address == containers["main"]["NetworkSettings"]["Networks"][network]["IPAddress"]


def test_main_may_share_the_network_of_a_service(env: Env) -> None:
    separate_task(env.task, SHARED)
    seen = at_the_start_of_the_agent(env)
    env.run()
    assert env.facts()["outcome"] == "correct"
    network = env.metadata()["network_name"]
    api = next(i for name, i in seen[0]["containers"].items() if name.endswith("-api-1"))
    # The proxy sees the address of the service, so the token belongs to that one.
    (registered,) = env.session.registered
    assert registered.container_ip == api["NetworkSettings"]["Networks"][network]["IPAddress"]
    assert_nothing_left(env)


def test_only_recorded_images_with_limits_and_labels_are_started(env: Env) -> None:
    seen = plans(env)
    env.run()
    (plan,) = seen
    services = plan["agent"]["compose"]["services"]
    ownership = env.metadata()["ownership"]
    assert {name: item["image"] for name, item in services.items()} == {
        "main": DIGEST_A,
        "api": API,
        "db": DB,
    }
    verifier = plan["verifier"]["compose"]["services"]["main"]
    assert verifier["image"] == VERIFIER and "network_mode" not in verifier
    for item in (*services.values(), verifier):
        assert item["labels"]["commandinfer.ownership"] == ownership
        assert item["pids_limit"] > 0 and item["mem_limit"] and item["cpus"] > 0
        assert not {"build", "pull_policy"} & set(item)
    assert services["api"]["cpus"] == 1.5
    compose = plan["agent"]["compose"]
    assert compose["networks"] == {
        "default": {"name": env.metadata()["network_name"], "external": True}
    }
    for labelled in (
        compose["volumes"]["data"],
        plan["verifier"]["compose"]["networks"]["default"],
    ):
        assert labelled["labels"]["commandinfer.ownership"] == ownership
    data, seed = services["db"]["volumes"]
    assert data == {"type": "volume", "source": "data", "target": "/var/lib/db"}
    assert seed["read_only"] is True and seed["source"].endswith("/harbor/task/environment/seed")
    # Compose reads its own signs in the new file as it did in the old one.
    assert "$$p || [ $$? -eq 28 ]" in services["api"]["healthcheck"]["test"][1]
    commands = [e["args"] for e in env.records() if e["kind"] == "compose"]
    ups = [args for args in commands if args[0] == "up"]
    assert len(ups) == 2 and all(a[1:4] == ["--pull", "never", "--no-build"] for a in ups)
    assert not any("--rmi" in args or args[0] in ("build", "pull") for args in commands)


def test_the_limits_of_the_task_are_kept(env: Env) -> None:
    toml = SEPARATE_TOML.replace("[environment]", "[environment]\ncpus = 8\nmemory_mb = 4096")
    separate_task(env.task, toml=toml)
    seen = plans(env)
    # Harbor states them itself, for the verifier too; the fake one does not.
    env.docker(host_config={"Memory": 1, "NanoCpus": 1})
    env.run()
    for role in ("agent", "verifier"):
        main = seen[0][role]["compose"]["services"]["main"]
        assert not {"cpus", "mem_limit"} & set(main)


def test_values_reach_compose_as_they_were_written(tmp_path: Path) -> None:
    services, _mounts, volumes = read_compose(separate_task(tmp_path / "task"))
    assert services["db"]["environment"] == {"FAST": "yes", "SIZE": "010", "RATIO": "1.0"}
    assert services["main"]["environment"] == {"API": "http://api:5000"}
    assert services["api"]["healthcheck"]["retries"] == 3
    assert volumes == ("data",)


def test_a_task_without_compose_has_only_main(env: Env) -> None:
    toml = SEPARATE_TOML.replace(', { source = "/log", service = "api" }', "")
    separate_task(env.task, toml=toml)
    (env.task / "environment/docker-compose.yaml").unlink()
    env.set(collect=["main"])
    env.run(options=options({}))
    assert env.facts()["outcome"] == "correct"
    assert_nothing_left(env)


# What the agent may see


def test_grading_material_and_secrets_stay_away(env: Env) -> None:
    toml = SEPARATE_TOML.replace(
        "[environment]",
        '[environment]\nskills_dir = "/skills-of-the-task"\n'
        'mcp_servers = [{ name = "browser", url = "http://api:3080/sse" }]',
    )
    separate_task(env.task, toml=toml)
    seen = plans(env)
    env.run("env; ls -R; cat /out/* 2> /dev/null; echo {prompt}")
    agent = json.dumps(env.step("agent")) + env.artifact("agent.log")
    harbor = json.dumps(env.step("harbor")) + json.dumps(seen)
    sentinels = (SOLUTION_SENTINEL, TESTS_SENTINEL, GRADING_SENTINEL)
    for text in (*sentinels, *SECRETS.values(), RAW_TOKEN):
        assert text not in agent and text not in harbor
    assert VERIFIER not in agent
    # The tools of the task are not given to the agent, and the result says so.
    assert "api:3080" not in agent and "skills-of-the-task" not in agent
    assert env.facts()["task_tools_not_given"] == {"mcp_servers": ["browser"], "skills": True}
    assert not any(name.startswith("solution") for name in env.step("harbor")["task"])


@pytest.mark.parametrize("network", ["public", "no-network"])
def test_the_verifier_has_the_network_of_the_task(env: Env, network: str) -> None:
    toml = SEPARATE_TOML
    if network == "no-network":
        toml += "[verifier.environment]\nallow_internet = false\n"
    separate_task(env.task, toml=toml)
    env.set(network=network)
    seen = plans(env)
    env.run()
    assert env.facts()["outcome"] == "correct"
    verifier = seen[0]["verifier"]["compose"]["services"]["main"]
    assert verifier.get("network_mode") == ("none" if network == "no-network" else None)
    assert_nothing_left(env)


# Timeouts, failures and cleanup


@pytest.mark.parametrize(("reward", "status"), [(1, "review_ready"), (0, "failed")])
def test_a_timed_out_agent_is_graded_with_its_services(env: Env, reward: int, status: str) -> None:
    env.set(rewards={"reward": reward})
    outcome = env.run("exec sleep 60", timeout_seconds=2)
    assert decide(outcome).status == status
    assert env.facts()["agent_timed_out"] is True
    steps = env.steps()
    assert steps.index("stop-agent") < steps.index("revoke_token") < steps.index("collect")
    left = env.step("collect")["left"]
    assert [name.rsplit("-", 2)[1] for name in left] == ["api", "db", "main"]
    assert_nothing_left(env)


@pytest.mark.parametrize(
    ("state", "message"),
    [
        ({"running_images": {"db": OTHER}}, "does not run the pinned image"),
        ({"running_images": {"main": OTHER}}, "does not run the pinned image"),
        ({"fail": ["labels"]}, "ownership label"),
        ({"fail": ["lost-service"]}, "not those of the services"),
        ({"more_networks": {"bridge": {}}}, "expected network"),
        ({"host_config": {"NetworkMode": "host"}}, "rights it must not have"),
        ({"host_config": {"Privileged": True}}, "rights it must not have"),
        ({"host_config": {"CapAdd": ["CAP_SYS_ADMIN"]}}, "rights it must not have"),
        ({"host_config": {"PortBindings": {"80/tcp": [{}]}}}, "rights it must not have"),
        ({"host_config": {"PidsLimit": None}}, "rights it must not have"),
    ],
)
def test_containers_that_do_not_fit_never_see_an_agent(
    env: Env, state: dict[str, Any], message: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The bridge looks at the images too; here the check of the runner is meant.
    bridge = Path(harbor_module.__file__).parents[1] / "adapters/harbor_bridge.py"
    text = bridge.read_text(encoding="utf-8").replace("await self._check_images()", "pass")
    monkeypatch.setattr(harbor_module.resources, "files", lambda _name: env.here / "adapters")
    (env.here / "adapters").mkdir()
    (env.here / "adapters/harbor_bridge.py").write_text(text, encoding="utf-8")
    env.docker(**state)
    with pytest.raises(RunnerExecutionError, match=message):
        env.run()
    assert not {"connect_attempt_network", "register_token", "agent", "grade"} & set(env.steps())
    assert env.facts()["isolated"] is False
    if state != {"fail": ["labels"]}:
        assert_nothing_left(env)


def test_the_bridge_refuses_another_image_of_a_service(env: Env) -> None:
    env.docker(running_images={"db": OTHER})
    with pytest.raises(RunnerExecutionError, match="ended before the container was ready"):
        env.run()
    assert_nothing_left(env)


def test_another_image_of_the_verifier_is_never_graded(env: Env) -> None:
    executor: Any = env.runner.executor
    stop = executor._stop_agent
    executor._stop_agent = lambda run: (stop(run), env.docker(running_images={"main": OTHER}))
    outcome = env.run()
    assert decide(outcome).status == "failed"
    assert env.facts()["outcome"] == "scoring_failed" and "grade" not in env.steps()
    assert_nothing_left(env)


def test_a_proxy_that_stays_connected_prevents_the_grading(env: Env) -> None:
    env.session.disconnect_ok = False
    env.run()
    assert env.facts()["outcome"] == "scoring_failed"
    assert not {"collect", "grade"} & set(env.steps())


def test_harbor_cannot_collect_or_grade_before_the_release(env: Env) -> None:
    env.set(mode="agent-timeout")
    with pytest.raises(RunnerExecutionError):
        env.run("sleep 3")
    assert "agent-phase-failed" in env.steps()
    assert not {"collect", "grade"} & set(env.steps())


def test_a_service_may_not_have_the_name_of_the_proxy(env: Env) -> None:
    name = "CI-vllm-proxy"
    separate_task(env.task, COMPOSE + f"\n# {name}\n")
    path = env.task / "environment/docker-compose.yaml"
    path.write_text(f"services:\n  api: {{build: .}}\n  {name}: {{build: .}}\n", encoding="utf-8")
    with pytest.raises(RunnerExecutionError, match="name of the proxy"):
        env.run(options=options({"api": API, name: DB}))
    assert "harbor" not in env.steps()


@pytest.mark.parametrize("missing", [DB, VERIFIER])
def test_a_missing_image_is_refused_before_harbor(env: Env, missing: str) -> None:
    env.docker(images={name: image for name, image in ALL_IMAGES.items() if name != missing})
    with pytest.raises(RunnerUnavailableError, match="no pull is attempted"):
        env.run()
    assert "harbor" not in env.steps()


@pytest.mark.parametrize("during", ["agent", "hang-in-grading"])
def test_a_stop_request_removes_both_projects(env: Env, during: str) -> None:
    waited_for = "agent"
    if during != "agent":
        env.set(mode=during)
        waited_for = "grade"
    errors: list[BaseException] = []

    def work() -> None:
        try:
            env.run("sleep 60" if during == "agent" else "true")
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    deadline = time.monotonic() + 60
    while waited_for not in env.steps():
        assert time.monotonic() < deadline and thread.is_alive()
        time.sleep(0.02)
    if waited_for == "grade":
        assert any("__verifier__trial" in name for name in env.state()["containers"])
    env.runner.executor.request_stop()  # type: ignore[union-attr]
    thread.join(60)
    assert isinstance(errors[0], AttemptInterruptedError)
    env.session.revoked = [reg.token_id for reg in env.session.registered]
    assert_nothing_left(env)


def test_a_cleanup_keeps_the_anonymous_volume_found_in_the_first_round(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(harbor_module, "KILLED_COMPOSE_WAIT_SECONDS", 0.0)
    monkeypatch.setattr(harbor_module, "HARBOR_MARGIN_SECONDS", 0.0)
    separate_task(
        env.task,
        toml=SEPARATE_TOML.replace("timeout_sec = 77.0", "timeout_sec = 1.0").replace(
            'workdir = "/work"', 'workdir = "/work"\nbuild_timeout_sec = 5.0'
        ),
    )
    env.docker(keep_volume=True)
    env.set(mode="hang-in-grading")
    outcome = env.run()
    assert outcome.result.measured.verify_start_failed
    assert env.facts()["cleanup_confirmed"] is False
    assert "a" * 64 in env.state()["volumes"]


def test_reclaim_removes_the_project_of_the_verifier(env: Env) -> None:
    metadata = leave_behind(env)
    state = env.state()
    labels = {
        **state["networks"]["ci-1__env_default"]["Labels"],
        "com.docker.compose.project": "ci-1__verifier__trial",
    }
    container = json.loads(json.dumps(state["containers"]["ci-1__env-db-1"]))
    name = "ci-1__verifier__trial-main-1"
    network = "ci-1__verifier__trial_default"
    container.update(Id="id-verifier", Name=name, Config={"Labels": labels})
    container["NetworkSettings"]["Networks"] = {network: {}}
    env.docker(
        containers={**state["containers"], name: container},
        networks={**state["networks"], network: {"Labels": labels}},
    )
    assert reclaim(env, metadata) is True
    assert set(env.state()["containers"]) == {"foreign"}
    assert set(env.state()["networks"]) == {"f-net"}


# Refusals


def service(text: str) -> str:
    return f"services:\n  main: {{}}\n  api: {{{text}}}\n  db: {{build: .}}\n"


@pytest.mark.parametrize(
    "compose",
    [
        service("ports: ['80:80']"),
        service("network_mode: host"),
        service("network_mode: bridge"),
        service("network_mode: 'container:other'"),
        service("network_mode: 'service:api'"),
        service("network_mode: 'service:unknown'"),
        service("networks: [other]"),
        service("pid: host"),
        service("ipc: host"),
        service("uts: host"),
        service("userns_mode: host"),
        service("cgroup_parent: x"),
        service("privileged: true"),
        service("devices: ['/dev/kvm']"),
        service("gpus: all"),
        service("cap_add: [SYS_ADMIN]"),
        service("cap_add: [SYS_PTRACE, NET_ADMIN]"),
        service("cap_add: [ALL]"),
        service("security_opt: ['seccomp:unconfined']"),
        service("extra_hosts: ['h:host-gateway']"),
        service("container_name: x"),
        service("hostname: x"),
        service("env_file: .env"),
        service("extends: {service: main}"),
        service("restart: always"),
        service("deploy: {replicas: 2}"),
        service("something_new: 1"),
        service("environment: [FROM_THE_HOST]"),
        service("environment: {FROM_THE_HOST: }"),
        service("command: 'echo ${HOME}'"),
        service("command: 'echo $HOME'"),
        service("cpus: 0"),
        service("mem_limit: 0"),
        service("mem_limit: 0.5"),
        service("pids_limit: -1"),
        service("depends_on: [unknown]"),
        service("volumes: ['/var/run/docker.sock:/var/run/docker.sock:ro']"),
        service("volumes: ['/etc:/etc:ro']"),
        service("volumes: ['~/x:/x:ro']"),
        service("volumes: ['../solution:/x:ro']"),
        service("volumes: ['../tests:/x:ro']"),
        service("volumes: ['./linked:/x:ro']"),
        service("volumes: ['./seed/../../tests:/x:ro']"),
        service("volumes: ['./missing:/x:ro']"),
        service("volumes: ['./seed:/x']"),
        service("volumes: ['./seed:/x:rw']"),
        service("volumes: ['./seed:/logs/verifier:ro']"),
        service("volumes: ['./seed:/:ro']"),
        service("volumes: ['./seed://out/x:ro']"),
        service("volumes: ['undeclared:/x']"),
        service("volumes: [{type: bind, source: ./seed, target: /x}]"),
        service("volumes: [{type: npipe, source: ./seed, target: /x}]"),
        service("volumes: [{type: bind, source: ./seed, target: /x, bind: {}}]"),
        service("build: .") + "networks: {default: {driver: host}}\n",
        service("build: .") + "volumes: {data: {driver_opts: {device: /etc}}}\n",
        service("build: .") + "volumes: {data: {external: true}}\n",
        service("build: .") + "include: [other.yaml]\n",
        service("build: .") + "name: other\n",
        "services: [",
        "services: {}\n---\nservices: {}\n",
        "[]",
    ],
)
def test_compose_settings_that_are_not_listed_are_refused(env: Env, compose: str) -> None:
    separate_task(env.task, compose)
    (env.task / "environment/linked").symlink_to("../tests")
    with pytest.raises(RunnerUnavailableError, match="its Compose file"):
        HarborRunner.check_job(env.job())
    assert env.records() == []


def test_a_chain_of_shared_networks_is_refused(env: Env) -> None:
    text = "services:\n  main: {network_mode: 'service:api'}\n"
    separate_task(env.task, text + "  api: {network_mode: 'service:db'}\n  db: {build: .}\n")
    with pytest.raises(RunnerUnavailableError, match="network_mode of the service main"):
        HarborRunner.check_job(env.job())


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('environment_mode = "separate"', "", "no environment of its own"),
        ('environment_mode = "separate"', 'environment_mode = "shared"', "no environment"),
        ("[environment]", "[environment]\ngpus = 1", "GPU"),
        ("[environment]", '[environment]\nnetwork_mode = "no-network"', "restricts the network"),
        ("[agent]", "[verifier.environment]\ngpus = 1\n[agent]", "GPU"),
        ("[agent]", '[verifier.environment]\nos = "windows"\n[agent]', "Linux"),
        ("[agent]", '[verifier.environment]\nallowed_hosts = ["a.b"]\n[agent]', "some hosts"),
        ('service = "api"', 'service = "gone"', "does not have"),
        ("[metadata]", '[[steps]]\nname = "one"\n[metadata]', "several steps"),
    ],
)
def test_unsupported_tasks_are_refused(env: Env, old: str, new: str, message: str) -> None:
    assert old in SEPARATE_TOML
    separate_task(env.task, toml=SEPARATE_TOML.replace(old, new, 1))
    with pytest.raises(RunnerUnavailableError, match=message):
        HarborRunner.check_job(env.job())
    assert env.records() == []


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("tests/docker-compose.yaml", "verifier uses Docker Compose"),
        ("environment/docker-compose.yml", "uses Docker Compose"),
        ("environment/.env", "Compose would read"),
        ("tests/.env", "Compose would read"),
    ],
)
def test_files_that_compose_would_find_are_refused(env: Env, name: str, message: str) -> None:
    (env.task / name).write_text("{}", encoding="utf-8")
    with pytest.raises(RunnerUnavailableError, match=message):
        HarborRunner.check_job(env.job())


def test_a_verifier_without_an_image_of_its_own_is_refused(env: Env) -> None:
    (env.task / "tests/Dockerfile").unlink()
    with pytest.raises(RunnerUnavailableError, match="no image of its own"):
        HarborRunner.check_job(env.job())


@pytest.mark.parametrize(
    "overrides",
    [
        {"options": options({"api": API})},
        {"options": options({"api": API, "db": DB, "more": OTHER})},
        {"options": options({"api": API, "db": "example/db:1"})},
        {"options": options({"api": API, "db": DB, "main": OTHER})},
        {"options": options(verifier=None)},
        {"options": options(verifier="sha256:short")},
        {"options": options(more={})},
        {"options": options(version="2.1")},
        {"options": {"harbor": {**options()["harbor"], "images": "all"}}},
        {"image_digest": None},
        {"docker_image": None},
    ],
)
def test_images_that_are_not_recorded_exactly_are_refused(
    env: Env, overrides: dict[str, Any]
) -> None:
    HarborRunner.check_job(env.job())
    with pytest.raises((RunnerUnavailableError, RunnerExecutionError)):
        HarborRunner.check_job(env.job(**overrides))
    assert env.records() == []


def test_without_recorded_images_the_task_stays_refused(env: Env) -> None:
    info = {"benchmark": "terminal-bench", "version": "4.1", "task": "answer"}
    with pytest.raises(RunnerUnavailableError, match="Docker Compose"):
        HarborRunner.check_job(env.job(options={"harbor": info}))


def test_the_time_to_collect_is_part_of_the_task(tmp_path: Path) -> None:
    hooks = '[[verifier.collect]]\ncommand = "a"\ntimeout_sec = 300\n'
    hooks += '[[verifier.collect]]\ncommand = "b"\nservice = "db"\n'
    folder = separate_task(tmp_path / "task", toml=SEPARATE_TOML + hooks)
    images = TaskImages(IMAGE, DIGEST_A, {"api": API, "db": DB}, VERIFIER)
    task = load_task(folder, images)
    assert task.separate is not None and task.separate.collect_timeout == 360.0


# What the review of the first version found


def when_the_agent_has_stopped(env: Env, **changes: Any) -> None:
    """Change the fake Docker between the containers of the task and that of the verifier."""
    executor: Any = env.runner.executor
    stop = executor._stop_agent
    executor._stop_agent = lambda run: (stop(run), env.docker(**changes))


def test_a_task_whose_environment_is_a_link_is_refused(env: Env) -> None:
    compose = "services:\n  main: {volumes: ['./tests:/x:ro']}\n"
    (env.task / "docker-compose.yaml").write_text(compose, encoding="utf-8")
    (env.task / "environment").rename(env.task / "other")
    (env.task / "environment").symlink_to(".")
    with pytest.raises(RunnerUnavailableError, match="environment/ is not a folder"):
        HarborRunner.check_job(env.job(options=options({})))


def test_a_task_whose_tests_are_a_link_is_refused(env: Env) -> None:
    separate_task(env.task, "services:\n  main: {volumes: ['./grading:/x:ro']}\n")
    (env.task / "tests").rename(env.task / "environment/grading")
    (env.task / "tests").symlink_to("environment/grading")
    with pytest.raises(RunnerUnavailableError, match="tests/ is not a folder"):
        HarborRunner.check_job(env.job(options=options({})))


def doubled(first: str, following: str, levels: int = 17) -> str:
    lines = [f"a0: &a0 {first}"]
    lines += [f"a{n}: &a{n} {following.format(f'*a{n - 1}')}" for n in range(1, levels + 1)]
    return "\n".join(lines) + "\nservices: {}\n"


@pytest.mark.parametrize(
    "compose",
    [
        doubled("[x]", "[{0}, {0}]"),
        doubled("{k: v}", "{{<<: [{0}, {0}]}}"),
        doubled("[x]", "[{0}]", levels=60),
        "services: " + "[" * 60 + "]" * 60,
        "services: &loop [*loop]\n",
    ],
)
def test_a_compose_file_that_grows_is_refused(env: Env, compose: str) -> None:
    separate_task(env.task, compose)
    with pytest.raises(RunnerUnavailableError, match="too large or too deep"):
        HarborRunner.check_job(env.job())


@pytest.mark.parametrize(
    "compose",
    [
        service("cpus: !!int '1'"),
        service("cpus: !!float '1.5'"),
        service("command: !!str echo"),
        service("command: ! echo"),
        service("environment: !!set {A, B}"),
        service("depends_on: {db: {condition: service_started}, ~: {condition: service_started}}"),
        service("depends_on: {db: {condition: [service_started]}}"),
        service(f"cpus: {'9' * 400}"),
        service('command: "\\UFFFFFFFF"'),
    ],
)
def test_unusual_yaml_values_end_as_a_refusal(env: Env, compose: str) -> None:
    separate_task(env.task, compose)
    with pytest.raises(RunnerUnavailableError, match="its Compose file"):
        HarborRunner.check_job(env.job())


@pytest.mark.parametrize(
    ("mode", "label", "message"),
    [
        ("container:" + "1" * 64, "None", None),
        ("container:" + "f" * 64, "None", "expected network"),
        ("container:None", "None", "expected network"),
        ("container:" + "1" * 64, None, "does not name its service"),
        ("container:" + "1" * 64, 7, "does not name its service"),
    ],
)
def test_a_service_with_the_name_none_proves_nothing(
    env: Env, monkeypatch: pytest.MonkeyPatch, mode: str, label: Any, message: str | None
) -> None:
    executor: Any = env.runner.executor
    owned = {"managed_by": "commandinfer", "commandinfer.ownership": "mine"}

    def container(name: Any, image: str, mode: str, networks: dict[str, Any]) -> dict[str, Any]:
        labels = {**owned, "com.docker.compose.service": name}
        return {
            "Image": image,
            "Config": {"Labels": labels},
            "HostConfig": {**USUAL_HOST_CONFIG, "NetworkMode": mode},
            "NetworkSettings": {"Networks": networks},
        }

    found = {
        "0" * 64: container("main", DIGEST_A, mode, {}),
        "1" * 64: container(label, API, "ci-net", {"ci-net": {}}),
    }
    listed = SimpleNamespace(ok=True, stdout="\n".join(found))
    monkeypatch.setattr(executor, "_docker", lambda *_args: listed)
    monkeypatch.setattr(executor, "_docker_json", lambda _label, *args: found[args[-1]])
    services = {"main": {"network_mode": "service:None"}, "None": {}}
    run = SimpleNamespace(
        project="ci-1__env",
        state=SimpleNamespace(ownership="mine", network_name="ci-net"),
        task=SimpleNamespace(separate=SimpleNamespace(services=services)),
    )
    if message is None:
        executor._adopt_services(run, {"main": DIGEST_A, "None": API})
        assert run.address_container == "1" * 64 and run.containers == set(found)
    else:
        with pytest.raises(RunnerExecutionError, match=message):
            executor._adopt_services(run, {"main": DIGEST_A, "None": API})


# What Docker itself states for a container that asked for nothing.
USUAL_HOST_CONFIG = {
    "NetworkMode": "ci-net",
    "PidMode": "",
    "IpcMode": "private",
    "UTSMode": "",
    "UsernsMode": "",
    "CgroupnsMode": "private",
    "Privileged": False,
    "PublishAllPorts": False,
    "PortBindings": {},
    "Devices": [],
    "DeviceRequests": None,
    "SecurityOpt": None,
    "CapAdd": None,
    "RestartPolicy": {"Name": "no", "MaximumRetryCount": 0},
    "Memory": 1,
    "NanoCpus": 1,
    "PidsLimit": 1,
}


@pytest.mark.parametrize(
    "usual",
    [
        {},
        {"CapAdd": ["CAP_SYS_PTRACE"]},
        {"DeviceRequests": [], "SecurityOpt": [], "PortBindings": None, "Devices": None},
        {"RestartPolicy": {"Name": "", "MaximumRetryCount": 0}, "IpcMode": "shareable"},
        {"RestartPolicy": None, "IpcMode": ""},
    ],
)
def test_the_usual_settings_of_docker_are_harmless(usual: dict[str, Any]) -> None:
    assert harbor_module._is_harmless({**USUAL_HOST_CONFIG, **usual})


@pytest.mark.parametrize(
    "right",
    [
        {"RestartPolicy": {"Name": "always"}},
        {"RestartPolicy": {"Name": "unless-stopped"}},
        {"RestartPolicy": {"Name": "on-failure", "MaximumRetryCount": 1}},
        {"PidMode": "container:abc"},
        {"PidMode": "host"},
        {"IpcMode": "container:abc"},
        {"IpcMode": "host"},
        {"UTSMode": "host"},
        {"UsernsMode": "host"},
        {"PublishAllPorts": True},
        {"DeviceRequests": [{"Driver": "", "Count": -1, "Capabilities": [["gpu"]]}]},
        {"SecurityOpt": ["seccomp=unconfined"]},
    ],
)
def test_rights_on_the_host_are_not_harmless(right: dict[str, Any]) -> None:
    assert not harbor_module._is_harmless({**USUAL_HOST_CONFIG, **right})


def test_reclaim_looks_again_after_it_stopped_a_running_harbor(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    metadata = leave_behind(env)
    process = subprocess.Popen(["sleep", "60"], start_new_session=True)
    metadata["harbor_process"] = {
        "host": socket.gethostname(),
        "pid": process.pid,
        "start_time": _process_start_time(process.pid),
    }
    threading.Thread(target=process.wait, daemon=True).start()
    late = env.state()["containers"]["ci-1__env-db-1"]
    waits: list[float] = []

    def wait(seconds: float) -> None:
        # The daemon finishes what the killed Harbor had asked for.
        waits.append(seconds)
        env.docker(containers={**env.state()["containers"], "ci-1__env-db-1": late})

    clock = type("Clock", (), {"sleep": staticmethod(wait), "monotonic": time.monotonic})
    stop = docker_base.stop_process_group

    def stopped(pid: int) -> bool:
        result = stop(pid)
        monkeypatch.setattr(docker_base, "time", clock)
        return result

    monkeypatch.setattr(docker_base, "stop_process_group", stopped)
    assert reclaim(env, metadata) is True
    assert waits == [1.0]
    assert set(env.state()["containers"]) == {"foreign"}


def test_a_verifier_with_another_network_never_grades(env: Env) -> None:
    toml = SEPARATE_TOML + "[verifier.environment]\nallow_internet = false\n"
    separate_task(env.task, toml=toml)
    env.set(network="no-network")
    when_the_agent_has_stopped(env, host_config={"NetworkMode": "bridge"})
    env.run()
    assert env.facts()["outcome"] == "scoring_failed"
    assert "collect" in env.steps() and "grade" not in env.steps()
    assert_nothing_left(env)


@pytest.fixture
def pinned(env: Env, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Return a maker of the bridge's environment, in this process and without Harbor."""
    monkeypatch.syspath_prepend(str(env.here / "stubs"))
    for name in ("agents.base", "environments.docker.docker"):
        monkeypatch.setitem(
            sys.modules, f"harbor.{name}", importlib.import_module(f"harbor.{name}")
        )
    path = Path(harbor_module.__file__).parents[1] / "adapters/harbor_bridge.py"
    spec = importlib.util.spec_from_file_location("harbor_bridge_under_test", path)
    assert spec is not None and spec.loader is not None
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)
    role = {"image": VERIFIER, "images": {"main": VERIFIER}, "compose": {}}
    plan = {"agent": role, "verifier": {**role, "network": False}}
    (env.here / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    monkeypatch.setenv(bridge.PLAN_ENV, str(env.here / "plan.json"))
    monkeypatch.setenv(bridge.OWNERSHIP_ENV, "mine")
    monkeypatch.setenv("TMPDIR", str(env.here))
    config = SimpleNamespace(docker_image=None, model_copy=lambda update: SimpleNamespace(**update))
    return lambda session: bridge.PinnedDockerEnvironment(
        environment_dir=env.task / "tests",
        session_id=session,
        trial_paths=SimpleNamespace(trial_dir=env.here),
        task_env_config=config,
    )


@pytest.mark.parametrize(
    ("labels", "host", "message"),
    [
        ({}, {}, None),
        ({"managed_by": None}, {}, "ownership label"),
        ({"commandinfer.ownership": "someone-else"}, {}, "ownership label"),
        ({}, {"Memory": 0}, "no limit"),
        ({}, {"NanoCpus": 0}, "no limit"),
        ({}, {"PidsLimit": None}, "no limit"),
        ({}, {"NetworkMode": "bridge"}, "network"),
    ],
)
def test_the_bridge_checks_the_container_of_the_verifier(
    pinned: Any, labels: dict[str, Any], host: dict[str, Any], message: str | None
) -> None:
    owned = {"managed_by": "commandinfer", "commandinfer.ownership": "mine"}
    data = {
        "Image": VERIFIER,
        "Config": {"Labels": {**owned, "com.docker.compose.service": "main", **labels}},
        "HostConfig": {**USUAL_HOST_CONFIG, "NetworkMode": "none", **host},
    }
    environment = pinned("ci-1__verifier__trial")

    async def docker(*args: str) -> str:
        return "the-container\n" if args[0] == "ps" else json.dumps(data)

    environment._docker = docker
    if message is None:
        asyncio.run(environment._check_images())
    else:
        with pytest.raises(RuntimeError, match=message):
            asyncio.run(environment._check_images())


@pytest.mark.parametrize("session", ["ci-1__verifier__other", "ci-1", "ci-1__env__2"])
def test_the_bridge_refuses_an_unexpected_environment(pinned: Any, session: str) -> None:
    pinned("ci-1__env")
    with pytest.raises(ValueError, match="unexpected environment"):
        pinned(session)


def test_a_proxy_that_is_still_in_the_network_prevents_the_grading(env: Env) -> None:
    # The proxy session says that it left.
    env.docker(strangers={"e" * 64: {"Name": "ci-vllm-proxy"}})
    env.run()
    assert env.facts()["outcome"] == "scoring_failed"
    assert "not free of the proxy" in env.facts()["error"]
    assert not {"collect", "grade"} & set(env.steps())


@pytest.mark.parametrize("left", [None, ["x"], {"main-id": {}, "other-id": {}}])
def test_the_network_must_be_proven_to_be_free_of_the_proxy(
    env: Env, monkeypatch: pytest.MonkeyPatch, left: Any
) -> None:
    executor: Any = env.runner.executor
    state = SimpleNamespace(network_name="ci-net", proxy_connected=True)
    run = SimpleNamespace(state=state, containers=frozenset({"main-id", "db-id"}))
    monkeypatch.setattr(executor, "_docker_json", lambda *_args: left)
    with pytest.raises(RunnerExecutionError, match="not free of the proxy"):
        executor._disconnect_proxy(run)
    assert state.proxy_connected is True
    monkeypatch.setattr(executor, "_docker_json", lambda *_args: {"main-id": {}})
    executor._disconnect_proxy(run)
    assert state.proxy_connected is False


def test_a_stop_request_before_the_release_sends_no_release(env: Env) -> None:
    executor: Any = env.runner.executor
    sent: list[bytes] = []
    run = SimpleNamespace(
        connection=SimpleNamespace(settimeout=lambda _seconds: None, sendall=sent.append),
        process=SimpleNamespace(poll=lambda: None),
        task=SimpleNamespace(verifier_timeout=1.0, separate=None),
    )
    executor.request_stop()
    with pytest.raises(AttemptInterruptedError):
        executor._grade(run)
    assert sent == []


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[verifier.environment]\nallow_internet = 0", "true or false"),
        ('[verifier.environment]\nallow_internet = "false"', "true or false"),
        (
            '[verifier.environment]\nallow_internet = false\nnetwork_mode = "public"',
            "contradict",
        ),
        (
            '[verifier.environment]\nallow_internet = true\nnetwork_mode = "no-network"',
            "contradict",
        ),
        ("[verifier]\ncollect = ['a command']", "list of tables"),
        ("[verifier]\ncollect = [{ command = 'a', service = ['api'] }]", "does not have"),
        ("[environment]\nallow_internet = 0", "true or false"),
    ],
)
def test_ambiguous_settings_of_the_grading_are_refused(env: Env, text: str, message: str) -> None:
    table, _, settings = text.partition("\n")
    if table + "\n" in SEPARATE_TOML:
        toml = SEPARATE_TOML.replace(table + "\n", f"{table}\n{settings}\n", 1)
    else:
        toml = f"{SEPARATE_TOML}{text}\n"
    separate_task(env.task, toml=toml)
    with pytest.raises((RunnerUnavailableError, RunnerExecutionError), match=message):
        HarborRunner.check_job(env.job())


@pytest.mark.parametrize(("internet", "mode"), [("true", "public"), ("false", "no-network")])
def test_settings_that_agree_are_accepted(env: Env, internet: str, mode: str) -> None:
    text = f'[verifier.environment]\nallow_internet = {internet}\nnetwork_mode = "{mode}"\n'
    separate_task(env.task, toml=SEPARATE_TOML + text)
    HarborRunner.check_job(env.job())


def test_the_memory_of_all_containers_of_a_task(env: Env) -> None:
    """What the drain adds up for its warning (Issue #144).

    The containers of the task run together; the verifier runs after them, so the larger counts.
    """
    from commandinfer.jobqueue.drain import _task_memory

    gib = 1024**3
    # main, api and db state nothing: each gets the default, as the runner gives it.
    assert _task_memory(env.job(), "4g") == 12 * gib
    compose = COMPOSE.replace("    cpus: 1.5\n", "    cpus: 1.5\n    mem_limit: 1g\n")
    toml = SEPARATE_TOML.replace('workdir = "/work"', 'workdir = "/work"\nmemory_mb = 2048')
    separate_task(env.task, compose=compose, toml=toml)
    # main 2 GiB, api 1 GiB, db the default; the verifier (the task's environment) 2 GiB.
    assert _task_memory(env.job(), "4g") == 7 * gib
    separate_task(
        env.task, compose=compose, toml=toml + "[verifier.environment]\nmemory_mb = 20480\n"
    )
    assert _task_memory(env.job(), "4g") == 20 * gib
    assert _task_memory(env.job(), "lots") is None
    assert (
        _task_memory(env.job(options={"harbor": {**options()["harbor"], "images": None}}), "4g")
        is None
    )
    # A number that cannot be computed leaves the warning out.
    huge = COMPOSE.replace("    cpus: 1.5\n", "    cpus: 1.5\n    mem_limit: " + "9" * 400 + "g\n")
    separate_task(env.task, compose=huge, toml=toml)
    assert _task_memory(env.job(), "4g") is None


# --- review leftovers (Issue #151) -----------------------------------------------------------


def test_the_bridge_refuses_a_container_without_a_service_label(pinned: Any) -> None:
    owned = {"managed_by": "commandinfer", "commandinfer.ownership": "mine"}
    data = {
        "Image": VERIFIER,
        "Config": {"Labels": owned},
        "HostConfig": USUAL_HOST_CONFIG,
    }
    environment = pinned("ci-1__verifier__trial")

    async def docker(*args: str) -> str:
        return "the-container\n" if args[0] == "ps" else json.dumps(data)

    environment._docker = docker
    with pytest.raises(RuntimeError, match="service label"):
        asyncio.run(environment._check_images())


def test_the_bridge_checks_ownership_before_the_service_label(pinned: Any) -> None:
    data = {"Image": VERIFIER, "Config": {"Labels": {}}, "HostConfig": USUAL_HOST_CONFIG}
    environment = pinned("ci-1__verifier__trial")

    async def docker(*args: str) -> str:
        return "the-container\n" if args[0] == "ps" else json.dumps(data)

    environment._docker = docker
    with pytest.raises(RuntimeError, match="ownership label"):
        asyncio.run(environment._check_images())
