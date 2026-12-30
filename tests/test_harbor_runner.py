"""Tests for HarborRunner with a fake Harbor, a fake Docker and synthetic tasks (Issue #132).

The fake Harbor loads the real bridge (``commandinfer.adapters.harbor_bridge``) with stand-ins
for the two Harbor classes it extends, and goes through the steps of a real trial.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from commandinfer.contracts.agent_result import AttemptDecision, decide_attempt, parse_result_json
from commandinfer.jobqueue.lock import RUNNER_METADATA_RECLAIM_KEYS, QueuePaths, resolve_queue_paths
from commandinfer.runners import default_runner_registry, docker_base
from commandinfer.runners import harbor as harbor_module
from commandinfer.runners.base import (
    AttemptOutcome,
    PatchExtractionError,
    RunnerExecutionError,
    RunnerUnavailableError,
)
from commandinfer.runners.docker_base import (
    AGENT_BIN_CONTAINER_DIR,
    CONFIG_CONTAINER_DIR,
    AttemptInterruptedError,
    DockerIsolationConfig,
    _process_start_time,
    reclaim_owned_docker_resources,
)
from commandinfer.runners.harbor import HarborRunner, copy_task, find_harbor, load_task
from test_docker_runner import DIGEST_A, DIGEST_B, RAW_TOKEN, FakeProxySession, make_elf

SOLUTION_SENTINEL = "SOLUTION-SENTINEL-7f3a"
TESTS_SENTINEL = "TESTS-SENTINEL-91bc"
GRADING_SENTINEL = "GRADING-SENTINEL-c02d"
IMAGE = "task-image:tag"
SECRETS = {
    "RUNPOD_API_KEY": "runpod-secret-value",
    "HF_TOKEN": "hf-secret-value",
    "OPENAI_API_KEY": "endpoint-secret-value",
    "MY_PROVIDER_CODE": "provider-secret-value",
}
TASK_TOML = f"""
version = "1.0"
[metadata]
note = "{GRADING_SENTINEL}"
[verifier]
timeout_sec = 77.0
[verifier.env]
EXPECTED = "{GRADING_SENTINEL}"
[agent]
timeout_sec = 900.0
[environment]
docker_image = "{IMAGE}"
workdir = "/work"
"""

FAKE_DOCKER = r"""#!__PYTHON__
import fcntl, hashlib, json, os, re, shutil, subprocess, sys
from pathlib import Path

HERE = Path(__HERE__)
STATE, RECORDS, ROOT = HERE / "state.json", HERE / "records.jsonl", HERE / "root"
argv = sys.argv[1:]
lock = open(HERE / "lock", "a+")
fcntl.flock(lock, fcntl.LOCK_EX)
state = json.loads(STATE.read_text())


def record(**entry):
    with RECORDS.open("a") as handle:
        handle.write(json.dumps(entry) + "\n")


def save():
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state), encoding="utf-8")
    os.replace(tmp, STATE)


def end(code=0, out="", err=""):
    save()
    sys.stdout.write(out)
    sys.stderr.write(err)
    raise SystemExit(code)


def fails(name):
    return name in state["fail"]


def missing(kind, name):
    end(1, "[]\n", {
        "network": f"Error response from daemon: network {name} not found\n",
        "volume": f"Error response from daemon: get {name}: no such volume\n",
    }.get(kind, f"error: no such object: {name}\n"))


def container(name):
    for item in state["containers"].values():
        if name in (item["Id"], item["Name"]):
            return item
    missing("container", name)


def find_image(ref):
    images = state["images"]
    return images.get(ref) or next((i for i in images.values() if i["Id"] == ref), None)


def host_paths(text, item):
    places = {m["Destination"]: m["Source"] for m in item["Mounts"] if m.get("Source")}
    places["/work"] = str(ROOT / "work")
    names = "|".join(re.escape(name) for name in sorted(places, key=len, reverse=True))
    return re.sub(rf"(?<![\w/])({names})(?!\w)", lambda found: places[found.group(1)], text)


def options(args, flags):
    values = []
    while args and args[0].startswith("-"):
        flag = args.pop(0)
        values.append((flag, args.pop(0) if flag in flags else None))
    return values


record(kind="docker", argv=argv, env=dict(os.environ))
if argv[0] == "context":
    end(0, "unix:///fake/docker.sock\n")
if argv[0] == "info":
    plugins = [] if fails("plugin") else [{"Name": "compose", "Path": "/fake/plugins/docker-compose"}]
    end(0, json.dumps(plugins) + "\n")
if argv[:2] == ["image", "inspect"]:
    image = find_image(argv[-1])
    if image is None:
        end(1, "[]\n", "Error: No such image\n")
    end(0, json.dumps(image["WorkingDir"] if "WorkingDir" in argv[3] else image) + "\n")

if argv[0] == "compose":
    args = argv[1:]
    parsed = options(args, {"--project-name", "--project-directory", "--env-file", "-f"})
    project = dict(parsed)["--project-name"]
    files = [json.loads(Path(value).read_text()) for flag, value in parsed if flag == "-f"]
    verb = args[0]
    record(kind="compose", verb=verb, args=args)
    if fails("compose-" + verb):
        end(1, err="compose failed\n")
    name = project + "-main-1"
    if verb == "up":
        assert os.environ["DOCKER_HOST"] == "unix:///fake/docker.sock"
        services, network = {}, {}
        for data in files:
            network.update(data.get("networks", {}).get("default", {}))
            for service, settings in data["services"].items():
                known = services.setdefault(service, {"labels": {}})
                known["labels"].update(settings.get("labels", {}))
                known.setdefault("mounts", []).extend(settings.get("volumes", []))
                known.update({k: v for k, v in settings.items() if k not in ("labels", "volumes")})
        own = {"com.docker.compose.project": project}
        volume = "a" * 64
        state["volumes"][volume] = {"Name": volume, "Labels": {"com.docker.volume.anonymous": ""}}
        if network.get("external"):
            joined = network["name"]
            assert joined in state["networks"]
        else:
            joined = project + "_default"
            state["networks"][joined] = {"Labels": {**own, **network.get("labels", {})}}
        ids = {
            service: "c0ffee" + project.encode().hex()[:58] if service == "main"
            else hashlib.sha256((project + service).encode()).hexdigest()
            for service in services
        }
        if fails("lost-service"):
            services.popitem()
        for number, (service, settings) in enumerate(sorted(services.items())):
            name = f"{project}-{service}-1"
            shared = settings.get("network_mode", "")
            address = "172.30.0.2" if len(services) == 1 else f"172.30.0.{10 + number}"
            networks = {joined: {"Aliases": [name, service], "IPAddress": address}}
            if shared:
                networks = {"none": {}} if shared == "none" else {}
            wrong = state.get("running_images", {}).get(service)
            labels = {} if fails("labels") else settings["labels"]
            state["containers"][name] = {
                "Id": ids[service],
                "Name": name,
                "Image": wrong or state.get("running_image") or find_image(settings["image"])["Id"],
                "Config": {"Labels": {**own, "com.docker.compose.service": service, **labels}},
                "HostConfig": {
                    "NetworkMode": "container:" + ids[shared[8:]] if shared.startswith("service:")
                    else shared or joined,
                    "Memory": 1 if settings.get("mem_limit") else 0,
                    "NanoCpus": 1 if settings.get("cpus") else 0,
                    "PidsLimit": settings.get("pids_limit"),
                    "CapAdd": settings.get("cap_add"),
                    **state.get("host_config", {}),
                },
                "Mounts": [
                    {"Source": m["source"], "Destination": m["target"], "RW": not m.get("read_only")}
                    for m in settings["mounts"]
                ] + [{"Type": "volume", "Name": volume, "Destination": "/data"}] * (service == "main"),
                "State": {"OOMKilled": state["oom"]},
                "NetworkSettings": {"Networks": {**networks, **state.get("more_networks", {})}},
            }
        end()
    if verb == "down":
        for name, item in list(state["containers"].items()):
            if item["Config"]["Labels"].get("com.docker.compose.project") == project:
                del state["containers"][name]
                state["volumes"].pop("a" * 64, None)
        state["networks"].pop(project + "_default", None)
        end()
    if verb == "exec":
        record(kind="step", name="collect", service=args[1], left=sorted(state["containers"]))
    item = container(name)
    if verb == "cp":
        record(kind="step", name="tests-arrive")
        shutil.copytree(args[1], ROOT / "work" / "tests", dirs_exist_ok=True)
        end()
    end()

if argv[0] == "ps":
    wanted = argv[-1].removeprefix("label=").split("=", 1)
    end(0, "".join(
        item["Id"] + "\n" for item in state["containers"].values()
        if item["Config"]["Labels"].get(wanted[0]) == wanted[1]
    ))
if argv[0] in ("network", "volume"):
    kind, verb, args = argv[0], argv[1], argv[2:]
    table = state[kind + "s"]
    name = args[-1]
    if verb == "ls":
        wanted = name.removeprefix("label=").split("=", 1)
        end(0, "".join(
            key + "\n" for key, item in table.items()
            if (item.get("Labels") or {}).get(wanted[0]) == wanted[1]
        ))
    if fails(kind + "-" + verb):
        end(1, err="daemon refused\n")
    if verb == "create":
        labels = dict(a.split("=", 1) for f, a in zip(args, args[1:]) if f == "--label")
        internal = "--internal" in args
        table[name] = {"Internal": internal, "EnableIPv6": False, "Labels": labels, "Options": {
            "com.docker.network.bridge.gateway_mode_ipv4": "isolated"
        }}
        end(0, name + "\n")
    if verb in ("connect", "disconnect"):
        target, item = args[-2], container(name)
        if target not in table:
            missing("network", target)
        if fails(verb + ("-attempt" if table[target].get("Internal") else "-task")):
            end(1, err="daemon refused\n")
        if fails("silent-" + verb):
            end()
        networks = item["NetworkSettings"]["Networks"]
        record(kind="step", name=verb + ("-attempt" if table[target].get("Internal") else "-task"))
        if verb == "connect":
            aliases = [a for f, a in zip(args, args[1:]) if f == "--alias"]
            networks[target] = {"Aliases": aliases, "IPAddress": "172.31.0.9"}
        else:
            networks.pop(target)
        end()
    if name not in table:
        missing(kind, name)
    if verb == "inspect":
        value = table[name]
        text = args[args.index("--format") + 1] if "--format" in args else ""
        value = value.get("Labels") if ".Labels" in text else value
        if ".Containers" in text:
            value = {
                c["Id"]: {"Name": c["Name"]} for c in state["containers"].values()
                if name in c["NetworkSettings"]["Networks"]
            } | state.get("strangers", {})
        end(0, json.dumps(value) + "\n")
    if verb == "rm":
        if any(name in c["NetworkSettings"]["Networks"] for c in state["containers"].values()):
            end(1, err="network has active endpoints\n")
        del table[name]
        end()
if argv[0] == "inspect":
    value = container(argv[-1])
    path = re.search(r"json \.([\w.]*)", argv[2]).group(1)
    for part in filter(None, path.split(".")):
        value = value[part]
    end(0, json.dumps(value) + "\n")
if argv[0] == "rm":
    if fails("rm"):
        end(1, err="daemon refused\n")
    item = container(argv[-1])
    del state["containers"][item["Name"]]
    if "-v" in argv and not state.get("keep_volume"):
        state["volumes"].pop("a" * 64, None)
    end()
if argv[0] == "exec":
    args = argv[1:]
    parsed = options(args, {"-w", "-u", "-e"})
    item = container(args.pop(0))
    save()
    if any("kill -STOP" in arg for arg in args):
        record(kind="step", name="stop-agent", user=dict(parsed).get("-u"))
        if fails("stop-agent"):
            end(1, err="still there\n")
        noted = Path(host_paths(args[-1], item)).read_text().split()[0]
        subprocess.run(["kill", "-TERM", noted], capture_output=True)
        end()
    env = {"PATH": os.environ["PATH"]}
    agent = False
    for flag, value in parsed:
        if flag == "-e":
            name, has_value, text = value.partition("=")
            env[name] = host_paths(text, item) if has_value else os.environ[name]
            agent = agent or not has_value
    if any("chmod -R" in arg for arg in args):
        record(kind="open-output", user=dict(parsed).get("-u"))
        if fails("open-output") and "-u" not in dict(parsed):
            end(1, err="Operation not permitted\n")
    if agent:
        record(
            kind="step", name="agent", argv=args, env=env, user=dict(parsed).get("-u"),
            networks=sorted(item["NetworkSettings"]["Networks"]),
            files=sorted(str(p.relative_to(ROOT)) for p in ROOT.rglob("*")),
        )
        if state["agent_exit"] is not None:
            end(state["agent_exit"], err="exec failed\n")
    fcntl.flock(lock, fcntl.LOCK_UN)
    args = [host_paths(arg, item) for arg in args]
    # There is no /proc on macOS.
    args = [a.replace('read -r __commandinfer_stat < "/proc/$$/stat"',
                      '__commandinfer_stat="$$ (sh) S 0"') for a in args]
    cwd = dict(parsed).get("-w")
    os.chdir(host_paths(cwd, item) if cwd else ROOT)
    os.execvpe(args[0], args, env)
end(1, err="unknown command\n")
"""

# The parts of Harbor 0.31.0 that the bridge extends or relies on.
STUB_AGENT = """
class Capabilities:
    skills = mcp_servers = mcp_http_headers = False

    def model_copy(self, update):
        copy = Capabilities()
        copy.__dict__.update(update)
        return copy


class BaseAgent:
    capabilities = Capabilities()

    def __init__(self, logs_dir=None, **kwargs):
        pass
"""
STUB_ENVIRONMENT = r"""
import asyncio, json, os
from pathlib import Path


class DockerEnvironment:
    def __init__(self, environment_dir, session_id, trial_paths, image=None, mounts=(), restricted=False,
                 task_env_config=None, network_policy=None, phase_network_policies=None):
        assert network_policy is None and phase_network_policies is None
        if task_env_config is not None:
            image = task_env_config.docker_image
        if restricted:
            self._egress_control_kernel_support()
        self.environment_dir, self.session_id = environment_dir, session_id
        self.trial_paths = trial_paths
        self._base = Path(os.environ["TMPDIR"]) / "base.json"
        self._base.write_text(
            json.dumps({"services": {"main": {"image": image, "volumes": list(mounts)}}})
        )

    @property
    def _environment_docker_compose_path(self):
        return self.environment_dir / "docker-compose.yaml"

    def validate_network_policy_support(self, network_policy=None):
        if network_policy is not None and network_policy.network_mode.value != "public":
            raise ValueError("the network policy is not supported")

    @property
    def _uses_compose(self):
        return (self.environment_dir / "docker-compose.yaml").exists()

    @property
    def _docker_compose_paths(self):
        own = self._environment_docker_compose_path
        return [self._base, own] if own.exists() else [self._base]

    async def _run_docker_compose_command(self, command, check=True, timeout_sec=None,
                                          stdin_data=None, on_output=None):
        files = [part for path in self._docker_compose_paths for part in ("-f", str(path))]
        process = await asyncio.create_subprocess_exec(
            "docker", "compose", "--project-name", self.session_id.lower(), *files, *command
        )
        code = await process.wait()
        if check and code:
            raise RuntimeError(f"Docker compose command failed: {command}")
        return code

    async def start(self):
        await self._run_docker_compose_command(["down", "--remove-orphans"], check=False)
        await self._run_docker_compose_command(["up", "--detach", "--wait"])

    async def stop(self):
        try:
            await self._run_docker_compose_command(
                ["down", "--rmi", "local", "--volumes", "--remove-orphans"]
            )
        except Exception as exc:
            print("Docker compose down failed:", exc)
"""
FAKE_HARBOR = r"""#!__PYTHON__
import asyncio, importlib, json, os, sys, time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__HERE__)
behavior = json.loads((HERE / "behavior.json").read_text())


def step(name, **fields):
    with (HERE / "records.jsonl").open("a") as handle:
        handle.write(json.dumps({"kind": "step", "name": name, **fields}) + "\n")


if sys.argv[1:] == ["--version"]:
    print(behavior["version"])
    raise SystemExit
assert sys.argv[1:4] == ["trial", "start", "-c"]
sys.path.insert(0, str(HERE / "stubs"))
config = json.loads(Path(sys.argv[4]).read_text())
task = Path(config["task"]["path"])
step(
    "harbor", config=config, env=dict(os.environ), pid=os.getpid(),
    task=sorted(str(p.relative_to(task)) for p in task.rglob("*")),
    bridge=os.listdir(os.environ["PYTHONPATH"]),
    socket_mode=os.stat(os.environ["COMMANDINFER_HARBOR_SOCKET"]).st_mode & 0o777,
)
print("log line with", behavior["log"])
trial_dir = Path(config["trials_dir"]) / config["trial_name"]
trial_dir.mkdir()
result = {"trial_name": config["trial_name"], "verifier_result": None, "exception_info": None}


def load(path):
    module, name = path.split(":")
    return getattr(importlib.import_module(module), name)


def note(exc):
    if result["exception_info"] is None:
        result["exception_info"] = {"exception_type": type(exc).__name__}


class VerifierTimeoutError(Exception):
    pass


async def trial():
    if behavior["mode"] == "hang":
        await asyncio.sleep(600)
    if behavior["mode"] == "crash":
        raise SystemExit(3)
    environment = load(config["environment"]["import_path"])(
        task / "environment", config["trial_name"] + "__env",
        SimpleNamespace(trial_dir=trial_dir), "task-image:tag", config["environment"]["mounts"],
    )
    agent = load(config["agent"]["import_path"])()
    try:
        await environment.start()
        await agent.setup(environment)
        if behavior["mode"] == "no-agent":
            return
        try:
            await asyncio.wait_for(
                agent.run("text", environment, None),
                0.5 if behavior["mode"] == "agent-timeout"
                else config["agent"]["override_timeout_sec"],
            )
        except Exception as exc:
            note(exc)
            step("agent-phase-failed", error=type(exc).__name__)
        if behavior["mode"] == "crash-before-grading":
            os._exit(4)
        await environment._run_docker_compose_command(["cp", str(task / "tests"), "main:/tests"])
        step("grade")
        if behavior["mode"] == "verifier-timeout":
            raise VerifierTimeoutError
        if behavior["mode"] == "hang-in-grading":
            await asyncio.sleep(600)
        result["verifier_result"] = {"rewards": behavior["rewards"]}
        (trial_dir / "verifier").mkdir()
        (trial_dir / "verifier" / "test-stdout.txt").write_text("verifier output\n")
    except Exception as exc:
        note(exc)
    finally:
        await environment.stop()
        if behavior["mode"] != "no-result":
            text = json.dumps(result) if behavior["mode"] != "broken-result" else "{"
            (trial_dir / "result.json").write_text(text)


class Config:
    docker_image = None

    def model_copy(self, update):
        copy = Config()
        copy.__dict__.update(update)
        return copy


async def separate_trial():
    # The steps of a trial whose verifier has a container of its own.
    def make(folder, name, mounts):
        environment = load(config["environment"]["import_path"])(
            environment_dir=task / folder, session_id=config["trial_name"] + name,
            trial_paths=SimpleNamespace(trial_dir=trial_dir), task_env_config=Config(),
            mounts=mounts, network_policy="Harbor's", phase_network_policies=["Harbor's"],
        )
        policy = SimpleNamespace(network_mode=SimpleNamespace(value=behavior["network"]))
        environment.validate_network_policy_support(policy if folder == "tests" else None)
        return environment

    environment = make("environment", "__env", config["environment"]["mounts"])
    agent = load(config["agent"]["import_path"])()
    assert agent.capabilities.skills and agent.capabilities.mcp_servers
    verifier = None
    try:
        await environment.start()
        limit = 0.5 if behavior["mode"] == "agent-timeout" else None
        try:
            await asyncio.wait_for(agent.run("text", environment, None), limit)
        except Exception as exc:
            note(exc)
            step("agent-phase-failed", error=type(exc).__name__)
        for service in behavior["collect"]:
            await environment._run_docker_compose_command(["exec", service, "true"])
        await environment.stop()
        verifier = make("tests", "__verifier__trial", [])
        await verifier.start()
        step("grade")
        if behavior["mode"] == "hang-in-grading":
            await asyncio.sleep(600)
        result["verifier_result"] = {"rewards": behavior["rewards"]}
    except Exception as exc:
        note(exc)
        print("trial failed:", exc)
    finally:
        await environment.stop()
        if verifier is not None:
            await verifier.stop()
        (trial_dir / "result.json").write_text(json.dumps(result))


pinned = config["agent"]["import_path"].endswith(":PinnedParentAgent")
asyncio.run(separate_trial() if pinned else trial())
"""


def write_program(path: Path, text: str, here: Path) -> None:
    text = text.replace("__PYTHON__", sys.executable).replace("__HERE__", repr(str(here)))
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)


def write_task(folder: Path, toml: str = TASK_TOML) -> Path:
    files = {
        "task.toml": toml,
        "instruction.md": "<!-- canary 1234 -->\n\nWrite the answer file.\n",
        "solution/solve.sh": f"echo {SOLUTION_SENTINEL}\n",
        "tests/test.sh": f"echo {TESTS_SENTINEL}\n",
        "environment/Dockerfile": "FROM scratch\n",
    }
    for name, content in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(content, encoding="utf-8")
    return folder


@dataclass
class Env:
    here: Path
    task: Path
    paths: QueuePaths
    session: FakeProxySession
    runner: HarborRunner
    updates: list[dict[str, Any]] = field(default_factory=list)

    def set(self, **behavior: Any) -> None:
        path = self.here / "behavior.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), **behavior}), encoding="utf-8")

    def docker(self, **changes: Any) -> None:
        path = self.here / "state.json"
        path.write_text(json.dumps({**self.state(), **changes}), encoding="utf-8")

    def state(self) -> dict[str, Any]:
        return json.loads((self.here / "state.json").read_text(encoding="utf-8"))

    def job(self, script: str = "true", **overrides: Any) -> SimpleNamespace:
        options = {
            "command": ["sh", "-c", script],
            "harbor": {"benchmark": "terminal-bench", "version": "2.1", "task": "answer"},
            **overrides.pop("options", {}),
        }
        values: dict[str, Any] = {
            "id": 1,
            "target_mode": "container",
            "target_container": str(self.task),
            "repo_path": None,
            "base_sha": None,
            "docker_image": IMAGE,
            "image_digest": DIGEST_A,
            "docker_platform": "linux/amd64",
            "workdir_in_container": None,
            "isolation_policy": "strict",
            "prompt": "the prompt of the job row",
            "verify_cmd": None,
            "allow_empty_patch": 1,
            "agent_harness": "generic",
            "agent_bin_mode": "image",
            "agent_bin_path": None,
            "agent_bin_host_path": None,
            "agent_config_mode": "inject",
            "harness_options_json": json.dumps(options),
            "extra_env_json": None,
            "max_iterations": None,
            "retry_meta_prompt": None,
            "timeout_seconds": None,
        }
        return SimpleNamespace(**{**values, **overrides})

    def request(self, script: str = "true", **overrides: Any) -> Any:
        attempt = SimpleNamespace(attempt_no=1, job_id=1, drain_id=1)
        return SimpleRequest(self.job(script, **overrides), attempt, self.paths)

    def run(self, script: str = "true", **overrides: Any) -> AttemptOutcome:
        return self.runner.run_attempt(self.request(script, **overrides))

    def records(self) -> list[dict[str, Any]]:
        text = (self.here / "records.jsonl").read_text(encoding="utf-8")
        # The fake Docker may be writing its last line; only a finished line counts.  A finished
        # line that is broken still fails.
        lines = text.split("\n")[:-1]
        return [json.loads(line) for line in lines if line]

    def steps(self) -> list[str]:
        names = []
        for entry in self.records():
            if entry["kind"] == "step":
                names.append(entry["name"])
            elif entry["kind"] == "proxy":
                names.append(entry["action"])
        return names

    def step(self, name: str) -> dict[str, Any]:
        return next(e for e in self.records() if e["kind"] == "step" and e["name"] == name)

    def artifact(self, name: str) -> str:
        return (self.paths.jobs_dir / "1" / "attempt-1" / name).read_text(encoding="utf-8")

    def facts(self) -> dict[str, Any]:
        return json.loads(self.artifact("harbor_result.json"))

    def metadata(self) -> dict[str, Any]:
        return [u["runner_metadata_json"] for u in self.updates if "runner_metadata_json" in u][-1]

    def assert_nothing_left(self) -> None:
        state = self.state()
        assert state["containers"] == {}
        assert state["networks"] == {}
        assert state["volumes"] == {}
        assert state["images"] == IMAGES
        assert list(self.paths.workspaces_dir.iterdir()) == []
        assert self.session.revoked == [reg.token_id for reg in self.session.registered]
        for entry in self.records():
            if entry["kind"] == "step" and entry["name"] == "harbor":
                with pytest.raises(ProcessLookupError):
                    os.killpg(entry["pid"], 0)


IMAGES = {
    IMAGE: {"Id": DIGEST_A, "Architecture": "amd64", "Os": "linux", "WorkingDir": "/work"},
}


def SimpleRequest(job: Any, attempt: Any, paths: QueuePaths) -> Any:  # noqa: N802
    from commandinfer.runners.base import AttemptRequest

    return AttemptRequest(job=job, attempt=attempt, paths=paths)


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Env]:
    here = tmp_path / "fake"
    (here / "root" / "work").mkdir(parents=True)
    (here / "stubs/harbor/agents").mkdir(parents=True)
    (here / "stubs/harbor/environments/docker").mkdir(parents=True)
    (here / "stubs/harbor/agents/base.py").write_text(STUB_AGENT, encoding="utf-8")
    (here / "stubs/harbor/environments/docker/docker.py").write_text(
        STUB_ENVIRONMENT, encoding="utf-8"
    )
    state = {
        "images": IMAGES,
        "containers": {},
        "networks": {},
        "volumes": {},
        "fail": [],
        "oom": False,
        "agent_exit": None,
    }
    (here / "state.json").write_text(json.dumps(state), encoding="utf-8")
    (here / "records.jsonl").write_text("", encoding="utf-8")
    (here / "behavior.json").write_text(
        json.dumps({"version": "0.31.0", "mode": "", "rewards": {"reward": 1}, "log": RAW_TOKEN}),
        encoding="utf-8",
    )
    write_program(here / "fake-docker", FAKE_DOCKER, here)
    write_program(here / "fake-harbor", FAKE_HARBOR, here)
    monkeypatch.setenv(harbor_module.HARBOR_BIN_ENV, str(here / "fake-harbor"))
    for name, value in SECRETS.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(harbor_module, "POLL_SECONDS", 0.02)
    session = FakeProxySession(here / "records.jsonl")
    updates: list[dict[str, Any]] = []
    runner = HarborRunner(
        proxy_session=session,
        extra_secret_envs=("MY_PROVIDER_CODE",),
        docker_config=DockerIsolationConfig(
            docker_bin=str(here / "fake-docker"),
            register_timeout_s=0.05,
            stats_timeout_s=0.05,
            cleanup_timeout_s=20.0,
            git_timeout_s=20.0,
        ),
        on_runtime_update=lambda _request, update: updates.append(json.loads(json.dumps(update))),
    )
    paths = resolve_queue_paths(tmp_path / "queue.db")
    paths.workspaces_dir.mkdir(parents=True, exist_ok=True)
    result = Env(here, write_task(tmp_path / "answer"), paths, session, runner, updates)
    yield result
    for entry in result.records():
        if entry["kind"] == "step" and entry["name"] == "harbor":
            try:
                os.killpg(entry["pid"], signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass


def decide(outcome: AttemptOutcome) -> AttemptDecision:
    return decide_attempt(
        outcome.result, allow_empty_patch=True, attempt_count=1, max_attempts=3, verify_cmd=None
    )


# A whole attempt


def test_the_steps_of_a_correct_attempt_come_in_order(env: Env) -> None:
    outcome = env.run(
        'echo done > answer.txt; echo \'{"stop_reason":"completed"}\' > /out/events.jsonl'
    )

    assert outcome.last_error is None
    assert decide(outcome).status == "review_ready"
    assert env.steps() == [
        "harbor",
        "connect_attempt_network",
        "connect-attempt",
        "disconnect-task",
        "register_token",
        "wait_for_generation",
        "agent",
        "stop-agent",
        "revoke_token",
        "finalize_stats",
        "connect-task",
        "disconnect-attempt",
        "tests-arrive",
        "grade",
        "disconnect_attempt_network",
    ]
    env.assert_nothing_left()
    # The shape of result.json is the one every other job has.
    result = parse_result_json(env.artifact("result.json"))
    assert (result.measured.verify_executed, result.measured.verify_passed) == (True, True)
    assert result.stop_reason == "completed"
    facts = env.facts()
    expected = {
        "schema_version": 1,
        "outcome": "correct",
        "reward": 1.0,
        "rewards": {"reward": 1},
        "isolated": True,
        "comparable_to_official_leaderboard": False,
        "benchmark": "terminal-bench",
        "benchmark_version": "2.1",
        "task_id": "answer",
        "agent_timeout_seconds": 900,
        "official_agent_timeout_seconds": 900.0,
        "agent_timeout_shortened": False,
        "agent_timed_out": False,
        "agent_exit_code": 0,
        "verifier_timeout_seconds": 77.0,
        "harbor_version": "0.31.0",
        "harbor_exit_code": 0,
        "image_id": DIGEST_A,
        "oom": False,
        "cleanup_confirmed": True,
    }
    assert facts == expected
    metadata = env.metadata()
    assert metadata["harbor"] == {k: v for k, v in expected.items() if k != "schema_version"}
    assert metadata["ownership"] and metadata["compose_project"]


def test_ownership_is_recorded_before_harbor_starts(env: Env) -> None:
    seen: list[tuple[dict[str, Any], bool]] = []
    executor = env.runner.executor
    original = executor._emit_runtime  # type: ignore[union-attr]

    def emit(request: Any, update: Any) -> None:
        if "runner_metadata_json" in update:
            seen.append((update, bool(env.steps())))
        original(request, update)

    executor._emit_runtime = emit  # type: ignore[union-attr,method-assign]
    env.run()
    first, started = seen[0]
    assert not started and first["container_owned"] is True
    metadata = first["runner_metadata_json"]
    project = metadata["compose_project"]
    assert "compose_project" in RUNNER_METADATA_RECLAIM_KEYS
    assert metadata["workspaces"] == [str((env.paths.workspaces_dir / "1-a1").resolve())]
    assert metadata["network_name"] and metadata["ownership"]
    harbor = env.step("harbor")
    assert harbor["config"]["trial_name"] + "__env" == project
    assert env.metadata()["harbor_process"]["pid"] == harbor["pid"]
    first_project = project
    env.run()
    assert env.metadata()["compose_project"] != first_project


def test_everything_compose_creates_carries_the_labels(env: Env) -> None:
    seen: list[dict[str, Any]] = []
    executor = env.runner.executor
    original = executor._isolate  # type: ignore[union-attr]
    executor._isolate = lambda run: (seen.append(env.state()), original(run))  # type: ignore
    env.run()
    ownership = env.metadata()["ownership"]
    (container,) = seen[0]["containers"].values()
    (network,) = seen[0]["networks"].values()
    for labels in (container["Config"]["Labels"], network["Labels"]):
        assert labels["managed_by"] == "commandinfer"
        assert labels["commandinfer.ownership"] == ownership


def test_nothing_is_pulled_built_or_removed_from_the_images(env: Env) -> None:
    env.run()
    commands = [entry["args"] for entry in env.records() if entry["kind"] == "compose"]
    (up,) = [args for args in commands if args[0] == "up"]
    assert up[1:4] == ["--pull", "never", "--no-build"]
    assert not any("--rmi" in args or args[0] in ("build", "pull") for args in commands)
    assert ["down", "--volumes", "--remove-orphans"] in commands
    for entry in env.records():
        if entry["kind"] == "docker":
            assert entry["argv"][0] not in ("pull", "build", "run", "rmi", "login")


# What the agent and Harbor may see


def test_grading_material_and_secrets_stay_away_from_the_agent(env: Env) -> None:
    script = "env; ls -R; cat /out/* 2> /dev/null; echo {prompt}"
    outcome = env.run(script)
    assert decide(outcome).status == "review_ready"
    agent = env.step("agent")
    text = json.dumps(agent) + env.artifact("agent.log")
    for sentinel in (SOLUTION_SENTINEL, TESTS_SENTINEL, GRADING_SENTINEL, "tests", "solve.sh"):
        assert sentinel not in text
    for value in SECRETS.values():
        assert value not in text
    # The token is given on stdin only, and the log is saved without it.
    assert RAW_TOKEN not in text
    assert "Write the answer file." in text
    assert "canary" not in text and "the prompt of the job row" not in text
    # Only the attempt's internal network is left while the agent runs.
    assert agent["networks"] == [env.metadata()["network_name"]]
    # Until the release, no container could have seen the tests.
    steps = env.steps()
    assert steps.index("tests-arrive") > steps.index("revoke_token") > steps.index("stop-agent")


def test_harbor_gets_an_explicit_environment(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SOMETHING_ELSE", "unlisted")
    env.run()
    harbor = env.step("harbor")
    allowed = {
        "PATH", "HOME", "TMPDIR", "LANG", "PYTHONDONTWRITEBYTECODE", "PYTHONNOUSERSITE",
        "HARBOR_TELEMETRY", "DOCKER_HOST", "DOCKER_CONFIG", "DOCKER_DEFAULT_PLATFORM",
        "PYTHONPATH", "COMMANDINFER_HARBOR_SOCKET", "COMMANDINFER_HARBOR_OWNERSHIP",
    }  # fmt: skip
    added_by_the_system = {"LC_CTYPE", "__CF_USER_TEXT_ENCODING", "PWD", "SHLVL", "_"}
    assert set(harbor["env"]) - added_by_the_system == allowed
    assert harbor["env"]["HARBOR_TELEMETRY"] == "0"
    assert harbor["env"]["DOCKER_HOST"] == "unix:///fake/docker.sock"
    workspace = str(env.paths.workspaces_dir)
    for name in ("HOME", "TMPDIR", "DOCKER_CONFIG", "PYTHONPATH"):
        assert harbor["env"][name].startswith(workspace)
    assert harbor["bridge"] == ["harbor_bridge.py"]
    assert harbor["socket_mode"] == 0o600
    text = json.dumps(harbor)
    for value in (*SECRETS.values(), RAW_TOKEN, SOLUTION_SENTINEL):
        assert value not in text
    assert not any(name.startswith("solution") for name in harbor["task"])
    assert "tests/test.sh" in harbor["task"]


def test_no_docker_command_line_or_environment_has_the_token(env: Env) -> None:
    env.run()
    for entry in env.records():
        if entry["kind"] == "docker":
            assert RAW_TOKEN not in json.dumps(entry)
            for name in ("RUNPOD_API_KEY", "HF_TOKEN", "MY_PROVIDER_CODE"):
                assert name not in entry["env"]


def test_secrets_are_removed_from_every_saved_log(env: Env) -> None:
    secret = SECRETS["RUNPOD_API_KEY"]
    env.set(log=f"{RAW_TOKEN} {secret}")
    env.run(
        f'echo "$OPENAI_API_KEY {secret}"; echo "{{\\"key\\":\\"$OPENAI_API_KEY\\"}}" > /out/events.jsonl'
    )
    folder = env.paths.jobs_dir / "1" / "attempt-1"
    saved = {path.name: path.read_text(encoding="utf-8") for path in folder.iterdir()}
    assert {"agent.log", "verify.log", "events.jsonl", "harbor_result.json"} <= set(saved)
    for name, text in saved.items():
        assert RAW_TOKEN not in text and secret not in text, name
    for name in ("agent.log", "verify.log", "events.jsonl"):
        assert "[redacted]" in saved[name]
    assert "verifier output" in saved["verify.log"]


def test_the_agent_runs_as_the_user_and_in_the_folder_of_the_task(env: Env) -> None:
    write_task(env.task, TASK_TOML.replace("[agent]", '[agent]\nuser = "worker"'))
    env.run("pwd")
    assert env.step("agent")["user"] == "worker"
    assert env.step("stop-agent")["user"] == "0"
    assert env.artifact("agent.log").strip().endswith("/root/work")


def test_binary_and_config_are_mounted_and_the_config_is_removed(env: Env, tmp_path: Path) -> None:
    binary = tmp_path / "commandagent"
    binary.write_bytes(make_elf())
    binary.chmod(0o755)
    env.docker(agent_exit=1)
    seen: list[bool] = []
    executor = env.runner.executor
    placed = env.here / "root/work/.commandagent/config.toml"

    def fake_stop(run: Any) -> None:
        seen.append(placed.is_file())

    executor._stop_agent = fake_stop  # type: ignore[union-attr,method-assign]
    env.run(
        agent_harness="commandagent",
        agent_bin_mode="mount",
        agent_bin_host_path=str(binary),
        options={"config_toml": "model = 'x'\n"},
    )
    mounts = {m["target"]: m for m in env.step("harbor")["config"]["environment"]["mounts"]}
    assert mounts[f"{AGENT_BIN_CONTAINER_DIR}/commandagent"]["read_only"] is True
    assert set(mounts) == {
        "/out",
        f"{AGENT_BIN_CONTAINER_DIR}/commandagent",
        CONFIG_CONTAINER_DIR,
    }
    assert "read_only" not in mounts["/out"]
    assert seen == [True]
    assert not placed.exists()


# The outcome


@pytest.mark.parametrize(
    ("rewards", "outcome", "status"),
    [
        ({"reward": 1}, "correct", "review_ready"),
        ({"reward": 1.5, "speed": 0.1}, "correct", "review_ready"),
        ({"score": 1}, "correct", "review_ready"),
        ({"reward": 0}, "incorrect", "failed"),
        ({"reward": 0.99}, "incorrect", "failed"),
        ({"reward": -1}, "incorrect", "failed"),
        ({"reward": None}, "scoring_failed", "failed"),
        ({"reward": True}, "scoring_failed", "failed"),
        ({"reward": "1"}, "scoring_failed", "failed"),
        ({"reward": float("nan")}, "scoring_failed", "failed"),
        ({"a": 1, "b": 1}, "scoring_failed", "failed"),
        ({}, "scoring_failed", "failed"),
        (None, "scoring_failed", "failed"),
    ],
)
def test_the_reward_decides(env: Env, rewards: Any, outcome: str, status: str) -> None:
    env.set(rewards=rewards)
    result = env.run("exit 1")
    decision = decide(result)
    assert (decision.status, decision.retry) == (status, False)
    assert env.facts()["outcome"] == outcome
    assert env.facts()["agent_exit_code"] == 1
    measured = result.result.measured
    if outcome == "scoring_failed":
        assert measured.verify_start_failed and measured.verify_executed is not True
        assert "scoring failed" in str(result.last_error)
    elif outcome == "incorrect":
        assert (measured.verify_executed, measured.verify_passed) == (True, False)
        assert str(result.last_error).startswith("incorrect: reward")
    else:
        assert result.last_error is None
    env.assert_nothing_left()


@pytest.mark.parametrize(
    "mode",
    ["verifier-timeout", "no-result", "broken-result", "crash-before-grading"],
)
def test_a_failed_grading_is_not_a_wrong_answer(env: Env, mode: str) -> None:
    env.set(mode=mode)
    outcome = env.run()
    assert decide(outcome).status == "failed"
    facts = env.facts()
    assert facts["outcome"] == "scoring_failed" and "reward" not in facts
    assert outcome.result.measured.verify_start_failed
    if mode == "verifier-timeout":
        assert facts["harbor_exception"] == "VerifierTimeoutError"
    env.assert_nothing_left()


def test_harbor_cannot_grade_before_the_release(env: Env) -> None:
    """Harbor grades after its own agent limit; the bridge has to refuse that."""
    env.set(mode="agent-timeout")
    with pytest.raises(RunnerExecutionError):
        env.run("sleep 3")
    steps = env.steps()
    assert "agent-phase-failed" in steps
    assert "tests-arrive" not in steps and "grade" not in steps
    assert not (env.here / "root/work/tests").exists()


@pytest.mark.parametrize(("reward", "status"), [(1, "review_ready"), (0, "failed")])
def test_a_timed_out_agent_is_graded(env: Env, reward: int, status: str) -> None:
    env.set(rewards={"reward": reward})
    outcome = env.run("echo $$ > pid; exec sleep 60", timeout_seconds=3)
    assert decide(outcome).status == status
    facts = env.facts()
    assert facts["agent_timed_out"] is True and facts["agent_exit_code"] == 124
    assert (facts["agent_timeout_seconds"], facts["agent_timeout_shortened"]) == (3, True)
    steps = env.steps()
    assert steps.index("agent") < steps.index("stop-agent") < steps.index("revoke_token")
    assert steps.index("revoke_token") < steps.index("grade")
    pid = int((env.here / "root/work/pid").read_text())
    deadline = time.monotonic() + 5
    while _process_start_time(pid) is not None and time.monotonic() < deadline:
        time.sleep(0.05)
    assert _process_start_time(pid) is None
    env.assert_nothing_left()


@pytest.mark.parametrize(
    ("version", "timeout", "official", "applied"),
    [("2.1", None, 900.0, 900), ("4.1", None, 28800.0, 3600), ("4.1", 7200, 28800.0, 7200)],
)
def test_the_applied_and_the_official_limit_are_recorded(
    env: Env, version: str, timeout: int | None, official: float, applied: int
) -> None:
    write_task(env.task, TASK_TOML.replace("900.0", str(official)))
    options = {"harbor": {"benchmark": "terminal-bench", "version": version, "task": "answer"}}
    env.run(options=options, timeout_seconds=timeout)
    facts = env.facts()
    assert facts["agent_timeout_seconds"] == applied
    assert facts["official_agent_timeout_seconds"] == official
    assert facts["agent_timeout_shortened"] is (applied < official)


# Failures and cleanup


@pytest.mark.parametrize("fail", ["compose-up", "labels", "network-create", "network-connect"])
def test_a_failure_before_the_agent_never_starts_it(env: Env, fail: str) -> None:
    env.docker(fail=[fail])
    with pytest.raises((RunnerExecutionError, RunnerUnavailableError)):
        env.run()
    assert not {"register_token", "agent", "tests-arrive", "grade"} & set(env.steps())
    assert env.facts()["outcome"] == "failed"
    if fail == "labels":
        # Without the label nothing proves that the container is ours: it is kept.
        assert env.facts()["cleanup_confirmed"] is False
        assert "Docker cleanup was not confirmed" in env.facts()["error"]
        assert env.state()["containers"]
    else:
        env.assert_nothing_left()


@pytest.mark.parametrize("fail", ["connect-attempt", "disconnect-task", "silent-disconnect"])
def test_a_failed_switch_never_starts_the_agent(env: Env, fail: str) -> None:
    env.docker(fail=[fail])
    with pytest.raises(
        RunnerExecutionError, match="connect the container|not in the expected networks"
    ):
        env.run()
    assert not {"register_token", "agent", "tests-arrive", "grade"} & set(env.steps())
    assert env.facts()["isolated"] is False
    env.assert_nothing_left()


@pytest.mark.parametrize("fail", ["connect-task", "disconnect-attempt", "silent-connect"])
def test_a_failed_way_back_is_never_graded(env: Env, fail: str) -> None:
    if fail == "silent-connect":
        # Docker says yes from now on, but does nothing.
        executor = env.runner.executor
        stop = executor._stop_agent  # type: ignore[union-attr]
        executor._stop_agent = lambda run: (stop(run), env.docker(fail=[fail]))  # type: ignore
    else:
        env.docker(fail=[fail])
    outcome = env.run()
    assert decide(outcome).status == "failed"
    assert env.facts()["outcome"] == "scoring_failed"
    assert not {"tests-arrive", "grade"} & set(env.steps())
    env.assert_nothing_left()


def test_an_agent_that_cannot_be_stopped_is_never_graded(env: Env) -> None:
    env.docker(fail=["stop-agent"])
    with pytest.raises(RunnerExecutionError, match="could not be stopped"):
        env.run()
    assert not {"connect-task", "tests-arrive", "grade"} & set(env.steps())
    env.assert_nothing_left()


@pytest.mark.parametrize("code", [125, 126, 127])
def test_an_agent_that_did_not_run_is_a_failure(env: Env, code: int) -> None:
    env.docker(agent_exit=code)
    with pytest.raises(RunnerExecutionError, match="the agent did not run"):
        env.run()
    assert env.facts()["outcome"] == "failed"
    assert "grade" not in env.steps()
    env.assert_nothing_left()


def test_a_token_that_is_not_loaded_never_starts_the_agent(env: Env) -> None:
    env.session.loaded = False
    with pytest.raises(RunnerExecutionError, match="token generation"):
        env.run()
    assert "agent" not in env.steps()
    env.assert_nothing_left()


@pytest.mark.parametrize("mode", ["crash", "no-agent", "hang"])
def test_harbor_that_never_gets_ready_is_cleaned_up(
    env: Env, mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    env.set(mode=mode)
    monkeypatch.setattr(harbor_module, "HARBOR_MARGIN_SECONDS", 0.0)
    if mode == "hang":
        toml = TASK_TOML.replace("[environment]", "[environment]\nbuild_timeout_sec = 0.5")
        write_task(env.task, toml)
    with pytest.raises(RunnerExecutionError, match="in time" if mode == "hang" else "ended before"):
        env.run()
    assert "agent" not in env.steps()
    env.assert_nothing_left()


def test_a_grading_that_never_ends_is_cut(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    env.set(mode="hang-in-grading")
    monkeypatch.setattr(harbor_module, "HARBOR_MARGIN_SECONDS", 0.0)
    write_task(env.task, TASK_TOML.replace("77.0", "1"))
    outcome = env.run()
    assert "in time" in str(outcome.last_error)
    assert env.facts()["outcome"] == "scoring_failed"
    env.assert_nothing_left()


def test_another_image_behind_the_tag_is_refused(env: Env) -> None:
    env.docker(running_image=DIGEST_B)
    with pytest.raises(RunnerExecutionError, match="pinned image"):
        env.run()
    assert "agent" not in env.steps()
    env.assert_nothing_left()


@pytest.mark.parametrize("case", ["missing", "moved"])
def test_a_missing_or_moved_image_is_refused_before_harbor(env: Env, case: str) -> None:
    images = {} if case == "missing" else {IMAGE: {**IMAGES[IMAGE], "Id": DIGEST_B}}
    env.docker(images=images)
    with pytest.raises(RunnerUnavailableError):
        env.run()
    assert "harbor" not in env.steps()
    assert list(env.paths.workspaces_dir.iterdir()) == []


@pytest.mark.parametrize("during", ["hang", "agent", "hang-in-grading"])
def test_a_stop_request_cleans_up_at_every_stage(env: Env, during: str) -> None:
    if during != "agent":
        env.set(mode=during)
    waited_for = {"hang": "harbor", "agent": "agent", "hang-in-grading": "grade"}[during]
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
    env.runner.executor.request_stop()  # type: ignore[union-attr]
    thread.join(60)
    assert not thread.is_alive()
    assert isinstance(errors[0], AttemptInterruptedError)
    if during != "hang-in-grading":
        assert "grade" not in env.steps()
    assert set(env.session.revoked) == {reg.token_id for reg in env.session.registered}
    env.session.revoked = [reg.token_id for reg in env.session.registered]
    env.assert_nothing_left()


def test_what_cannot_be_removed_is_reported(env: Env) -> None:
    env.set(mode="crash-before-grading")
    env.docker(fail=["rm"])
    outcome = env.run()
    assert "Docker cleanup was not confirmed" in str(outcome.last_error)
    assert env.facts()["cleanup_confirmed"] is False


# Reclaiming what a killed drain left


def leave_behind(env: Env, ownership: str = "owner-1") -> dict[str, Any]:
    """Put an attempt's resources and some of other owners into the fake Docker."""
    mine = {"managed_by": "commandinfer", "commandinfer.ownership": ownership}
    project = {"com.docker.compose.project": "ci-1__env"}
    other = {"managed_by": "commandinfer", "commandinfer.ownership": "someone-else"}

    def container(name: str, labels: dict[str, str], network: str) -> dict[str, Any]:
        return {
            "Id": f"id-{name}",
            "Name": name,
            "Image": DIGEST_A,
            "Config": {"Labels": labels},
            "Mounts": [],
            "State": {"OOMKilled": False},
            "NetworkSettings": {"Networks": {network: {}}},
        }

    first = container("ci-1__env-main-1", {**mine, **project}, "attempt-net")
    first["Mounts"] = [{"Type": "volume", "Name": "a" * 64, "Destination": "/data"}]
    env.docker(
        containers={
            "ci-1__env-main-1": first,
            "ci-1__env-db-1": container("ci-1__env-db-1", {**mine, **project}, "ci-1__env_default"),
            "foreign": container("foreign", {**other, "com.docker.compose.project": "x"}, "f-net"),
        },
        networks={
            "attempt-net": {"Labels": mine},
            "ci-1__env_default": {"Labels": {**mine, **project}},
            "f-net": {"Labels": other},
        },
        volumes={
            "a" * 64: {"Labels": {}},
            "ci-1__env_data": {"Labels": {**mine, **project}},
            "f-vol": {"Labels": other},
        },
    )
    workspace = env.paths.workspaces_dir / "1-a1"
    workspace.mkdir()
    return {
        "ownership": ownership,
        "compose_project": "ci-1__env",
        "edit_container": "ci-1__env-main-1",
        "network_name": "attempt-net",
        "workspaces": [str(workspace.resolve())],
    }


def reclaim(env: Env, metadata: dict[str, Any]) -> bool:
    return reclaim_owned_docker_resources(
        metadata,
        docker_bin=str(env.here / "fake-docker"),
        workspaces_dir=env.paths.workspaces_dir,
        cleanup_timeout_s=20.0,
    )


def test_reclaim_removes_all_of_the_project_and_nothing_else(env: Env) -> None:
    metadata = leave_behind(env)
    process = subprocess.Popen(["sleep", "60"], start_new_session=True)
    metadata["harbor_process"] = {
        "host": socket.gethostname(),
        "pid": process.pid,
        "start_time": _process_start_time(process.pid),
    }
    # In real life init reaps the orphan.
    threading.Thread(target=process.wait, daemon=True).start()
    assert reclaim(env, metadata) is True
    assert process.wait(10) == -signal.SIGKILL
    state = env.state()
    assert set(state["containers"]) == {"foreign"}
    assert set(state["networks"]) == {"f-net"}
    assert set(state["volumes"]) == {"f-vol"}
    assert state["images"] == IMAGES
    assert list(env.paths.workspaces_dir.iterdir()) == []
    # A second run finds nothing and says so.
    assert reclaim(env, metadata) is True


def test_reclaim_keeps_a_process_with_a_reused_id(env: Env) -> None:
    process = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        metadata = leave_behind(env)
        metadata["harbor_process"] = {
            "host": socket.gethostname(),
            "pid": process.pid,
            "start_time": "Thu Jan 1 00:00:00 1970",
        }
        assert reclaim(env, metadata) is True
        assert process.poll() is None
    finally:
        process.kill()
        process.wait()


def test_reclaim_keeps_the_anonymous_volume_found_in_the_first_round(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(docker_base, "KILLED_COMPOSE_WAIT_SECONDS", 0.0)
    metadata = leave_behind(env)
    env.docker(keep_volume=True)
    process = subprocess.Popen(["sleep", "60"], start_new_session=True)
    threading.Thread(target=process.wait, daemon=True).start()
    try:
        metadata["harbor_process"] = {
            "host": socket.gethostname(),
            "pid": process.pid,
            "start_time": _process_start_time(process.pid),
        }
        assert reclaim(env, metadata) is False
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()
    assert "a" * 64 in env.state()["volumes"]


@pytest.mark.parametrize("case", ["owner", "rm", "process"])
def test_reclaim_is_unconfirmed_when_something_may_be_left(env: Env, case: str) -> None:
    metadata = leave_behind(env)
    if case == "owner":
        metadata["ownership"] = "wrong"
    elif case == "rm":
        env.docker(fail=["rm"])
    else:
        metadata["harbor_process"] = {"host": "another-host", "pid": 4242, "start_time": "x"}
    assert reclaim(env, metadata) is False
    if case == "owner":
        assert len(env.state()["containers"]) == 3
        assert len(env.state()["networks"]) == 3
        assert len(env.state()["volumes"]) == 3


def test_attempts_without_a_compose_record_are_reclaimed_as_before(env: Env) -> None:
    metadata = leave_behind(env)
    del metadata["compose_project"]
    assert reclaim(env, metadata) is True
    commands = [e["argv"][:2] for e in env.records() if e["kind"] == "docker"]
    assert not any(c[0] in ("ps", "volume") or c == ["network", "ls"] for c in commands)
    assert "ci-1__env-db-1" in env.state()["containers"]


# Jobs and tasks that are refused


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (f'docker_image = "{IMAGE}"', ""),
        ("[environment]", "[environment]\ngpus = 1"),
        ("[environment]", '[environment]\ntpu = { type = "v4", topology = "2x2" }'),
        ("[environment]", '[environment]\nos = "windows"'),
        ("[environment]", '[environment]\nnetwork_mode = "no-network"'),
        ("[environment]", "[environment]\nallow_internet = false"),
        ("[agent]", '[agent]\nallowed_hosts = ["example.com"]'),
        ("[verifier]", '[verifier]\nenvironment_mode = "separate"'),
        ("[agent]", '[verifier.environment]\ndocker_image = "x"\n[agent]'),
        ("[metadata]", '[[steps]]\nname = "one"\n[metadata]'),
    ],
)
def test_unsupported_tasks_are_refused_without_docker(env: Env, old: str, new: str) -> None:
    assert old in TASK_TOML
    write_task(env.task, TASK_TOML.replace(old, new, 1))
    with pytest.raises(RunnerUnavailableError, match="not supported"):
        HarborRunner.check_job(env.job())
    assert env.records() == []


def test_compose_tasks_are_refused(env: Env) -> None:
    (env.task / "environment/docker-compose.yaml").write_text("services: {}\n", encoding="utf-8")
    with pytest.raises(RunnerUnavailableError, match="Compose"):
        HarborRunner.check_job(env.job())


@pytest.mark.parametrize(
    "overrides",
    [
        {"target_mode": "image"},
        {"isolation_policy": "none"},
        {"verify_cmd": "true"},
        {"allow_empty_patch": 0},
        {"docker_image": "other:tag"},
        {"target_container": "relative/task"},
        {"target_container": None},
        {"options": {"harbor": None}},
        {"options": {"harbor": {"benchmark": "terminal-bench", "version": "9", "task": "a"}}},
    ],
)
def test_unsupported_jobs_are_refused_without_docker(env: Env, overrides: dict[str, Any]) -> None:
    HarborRunner.check_job(env.job())
    with pytest.raises((RunnerUnavailableError, RunnerExecutionError)):
        HarborRunner.check_job(env.job(**overrides))
    assert env.records() == []


@pytest.mark.parametrize(
    ("version", "tasks"),
    [
        ("2.1", {"qemu-startup", "qemu-alpine-ssh"}),
        ("4.1", {"fp8-rmsnorm-gemm", "jax-speedrun-gpu", "math-eval-grader"}),
    ],
)
def test_the_excluded_tasks_are_fixed_per_version(env: Env, version: str, tasks: set[str]) -> None:
    assert harbor_module.EXCLUDED_TASKS[version] == tasks
    for task in tasks:
        info = {"benchmark": "terminal-bench", "version": version, "task": f"terminal-bench/{task}"}
        with pytest.raises(RunnerUnavailableError, match="excluded"):
            HarborRunner.check_job(env.job(options={"harbor": info}))


def test_the_runner_can_be_registered_for_container_jobs() -> None:
    registry = default_runner_registry()
    registry.register("container", HarborRunner())
    runner = registry.resolve("container")
    assert isinstance(runner, HarborRunner)
    assert runner.requires_docker and not runner.is_available()


# The copy of the task


def test_the_copy_has_no_solution_and_keeps_inner_links_and_modes(tmp_path: Path) -> None:
    source = write_task(tmp_path / "task")
    (source / "tests/run.sh").write_text("true\n", encoding="utf-8")
    (source / "tests/run.sh").chmod(0o755)
    (source / "tests/link").symlink_to("../environment/Dockerfile")
    copy_task(source, tmp_path / "copy")
    names = {str(p.relative_to(tmp_path / "copy")) for p in (tmp_path / "copy").rglob("*")}
    assert not any(name.casefold().startswith("solution") for name in names)
    assert {"task.toml", "tests/test.sh", "tests/link"} <= names
    assert os.readlink(tmp_path / "copy/tests/link") == "../environment/Dockerfile"
    assert os.stat(tmp_path / "copy/tests/run.sh").st_mode & 0o777 == 0o755
    assert load_task(tmp_path / "copy").prompt == "Write the answer file.\n"


@pytest.mark.parametrize(
    "target",
    ["/etc/passwd", "../../outside", "../solution/solve.sh", "../../task/task.toml", "hop"],
)
def test_links_that_leave_the_task_are_refused(tmp_path: Path, target: str) -> None:
    source = write_task(tmp_path / "task")
    (tmp_path / "outside").write_text("x", encoding="utf-8")
    if target == "hop":
        (source / "a").symlink_to("environment")
        (source / "environment/up").symlink_to("..")
        target = "../a/up/solution"
    (source / "tests/link").symlink_to(target)
    with pytest.raises(RunnerExecutionError, match="leaves its folder"):
        copy_task(source, tmp_path / "copy")


def test_special_files_are_refused(tmp_path: Path) -> None:
    source = write_task(tmp_path / "task")
    os.mkfifo(source / "tests/pipe")
    with pytest.raises(RunnerExecutionError, match="special file"):
        copy_task(source, tmp_path / "copy")


def test_a_refused_copy_leaves_no_folder(env: Env) -> None:
    (env.task / "tests/link").symlink_to("/etc/passwd")
    with pytest.raises(RunnerExecutionError, match="leaves its folder"):
        env.run()
    assert list(env.paths.workspaces_dir.iterdir()) == []
    assert "harbor" not in env.steps()


# Harbor's version, the socket and the bridge


def test_harbor_is_found_and_its_version_is_checked(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    program = str(env.here / "fake-harbor")
    assert find_harbor() == program
    env.set(version="0.32.0")
    with pytest.raises(RunnerUnavailableError, match=r"0\.31\.0 is required"):
        find_harbor()
    with pytest.raises(RunnerUnavailableError, match=r"0\.31\.0 is required"):
        env.run()
    assert "harbor" not in env.steps()
    monkeypatch.setenv(harbor_module.HARBOR_BIN_ENV, str(env.here / "nothing"))
    with pytest.raises(RunnerUnavailableError, match="was not found"):
        find_harbor()
    env.set(version="0.31.0")
    monkeypatch.delenv(harbor_module.HARBOR_BIN_ENV)
    (env.here / "path").mkdir()
    (env.here / "path/harbor").symlink_to(program)
    monkeypatch.setenv("PATH", f"{env.here / 'path'}:{os.environ['PATH']}")
    assert find_harbor() == str(env.here / "path/harbor")


def test_the_socket_works_below_a_long_path(tmp_path: Path) -> None:
    folder = tmp_path / ("long" * 30)
    folder.mkdir()
    listener = harbor_module._listen(folder / "s.sock")
    try:
        client = subprocess.run(
            [sys.executable, "-c", "import socket; s=socket.socket(socket.AF_UNIX);"
             "s.connect('s.sock'); s.sendall(b'x')"],
            cwd=folder,
        )  # fmt: skip
        assert client.returncode == 0
        connection, _ = listener.accept()
        assert connection.recv(1) == b"x"
        connection.close()
    finally:
        listener.close()


def test_the_bridge_needs_only_the_standard_library_and_harbor() -> None:
    import ast

    source = Path(harbor_module.__file__).parents[1] / "adapters" / "harbor_bridge.py"
    imported = set()
    for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(str(node.module).split(".")[0])
    assert imported - set(sys.stdlib_module_names) == {"harbor"}


@pytest.mark.parametrize("case", ["build", "compose", "restricted"])
def test_the_bridge_refuses_what_would_need_other_images(env: Env, case: str) -> None:
    code = (
        "import asyncio, harbor_bridge as b\n"
        "from pathlib import Path\nfrom types import SimpleNamespace as N\n"
        f"e = b.LocalDockerEnvironment(Path({str(env.task / 'environment')!r}), 's',"
        f" N(trial_dir=Path({str(env.here)!r})), 'i', [], restricted={case == 'restricted'})\n"
        "asyncio.run(e._run_docker_compose_command(['build']))\n"
    )
    if case == "compose":
        (env.task / "environment/docker-compose.yaml").write_text("{}", encoding="utf-8")
    bridge = Path(harbor_module.__file__).parents[1] / "adapters" / "harbor_bridge.py"
    (env.here / "bridge").mkdir()
    (env.here / "bridge/harbor_bridge.py").symlink_to(bridge)
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={
            "PATH": os.environ["PATH"],
            "TMPDIR": str(env.here),
            "PYTHONPATH": f"{env.here / 'stubs'}:{env.here / 'bridge'}",
            "COMMANDINFER_HARBOR_OWNERSHIP": "o",
        },
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    expected = {
        "build": "docker compose build is not allowed",
        "compose": "Compose file are not supported",
        "restricted": "restricted network are not supported",
    }[case]
    assert expected in result.stderr
    assert env.records() == []


# Findings of the review of the first version


def upward_link_task(parent: Path) -> Path:
    """A task whose link leaves the folder half way and comes back into it by its name."""
    source = write_task(parent / "task")
    (source / "environment/up").symlink_to("..")
    return source


@pytest.mark.parametrize(
    "target",
    [
        "../environment/up/../task/solution/solve.sh",
        "../environment/up/../task/instruction.md",
        "../environment/up/../../elsewhere/file",
        "../environment/up/solution/../instruction.md",
        "../environment/up/SOLUTION/solve.sh",
    ],
)
def test_a_link_may_not_leave_the_task_even_half_way(tmp_path: Path, target: str) -> None:
    source = upward_link_task(tmp_path)
    (source / "tests/link").symlink_to(target)
    with pytest.raises(RunnerExecutionError, match="leaves its folder"):
        copy_task(source, tmp_path / "copy")


def test_a_link_can_never_reach_the_original_from_the_copy(tmp_path: Path) -> None:
    """In the copy, the way through the parent folder would end in the original task."""
    source = upward_link_task(tmp_path)
    (tmp_path / "work").mkdir()
    (source / "tests/link").symlink_to("../environment/up/../task/tests/test.sh")
    with pytest.raises(RunnerExecutionError, match="leaves its folder"):
        copy_task(source, tmp_path / "copy")


def test_links_in_a_circle_are_refused(tmp_path: Path) -> None:
    source = write_task(tmp_path / "task")
    (source / "tests/one").symlink_to("two")
    (source / "tests/two").symlink_to("one")
    with pytest.raises(RunnerExecutionError, match="leaves its folder"):
        copy_task(source, tmp_path / "copy")


def test_harmless_links_through_other_links_are_kept(tmp_path: Path) -> None:
    source = upward_link_task(tmp_path)
    (source / "tests/link").symlink_to("../environment/up/instruction.md")
    copy_task(source, tmp_path / "copy")
    text = (tmp_path / "copy/tests/link").read_text(encoding="utf-8")
    assert "Write the answer file." in text


def test_the_links_of_the_finished_copy_are_checked_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = write_task(tmp_path / "task")
    (source / "tests/link").symlink_to("test.sh")
    symlink = os.symlink
    monkeypatch.setattr(
        harbor_module.os,
        "symlink",
        lambda _link, path: symlink(str(source / "solution/solve.sh"), path),
    )
    with pytest.raises(RunnerExecutionError, match="leaves its folder"):
        copy_task(source, tmp_path / "copy")


@pytest.mark.parametrize(
    "task",
    ["qemu-startup/", "terminal-bench/qemu-startup//", "qemu-startup/.", " qemu-startup / ",
     "QEMU-Startup", "terminal-bench/qemu-startup@1.0"],
)  # fmt: skip
def test_the_spelling_of_the_id_does_not_avoid_the_exclusion(env: Env, task: str) -> None:
    info = {"benchmark": "terminal-bench", "version": "2.1", "task": task}
    with pytest.raises(RunnerUnavailableError, match="excluded"):
        HarborRunner.check_job(env.job(options={"harbor": info}))


@pytest.mark.parametrize("linked", [False, True])
def test_the_name_of_the_task_folder_is_checked_too(env: Env, tmp_path: Path, linked: bool) -> None:
    folder = write_task(tmp_path / "tasks" / "qemu-startup")
    if linked:
        (tmp_path / "harmless").symlink_to(folder)
        folder = tmp_path / "harmless"
    with pytest.raises(RunnerUnavailableError, match="excluded"):
        HarborRunner.check_job(env.job(target_container=str(folder)))
    assert env.records() == []


@pytest.mark.parametrize("reward", [0, 1])
@pytest.mark.parametrize(
    ("fields", "valid"),
    [({}, True), ({"reward_valid": True}, True), ({"reward_valid": False}, False),
     ({"reward_valid": None}, False)],
)  # fmt: skip
def test_a_reward_that_harbor_calls_invalid_is_not_used(
    env: Env, fields: dict[str, Any], valid: bool, reward: int
) -> None:
    env.set(rewards={"reward": reward})
    executor = env.runner.executor
    read = executor._read_result  # type: ignore[union-attr]
    executor._read_result = lambda run: {**read(run), **fields}  # type: ignore
    outcome = env.run()
    expected = ("correct" if reward else "incorrect") if valid else "scoring_failed"
    assert env.facts()["outcome"] == expected
    assert ("reward" in env.facts()) is valid
    assert decide(outcome).status == ("review_ready" if expected == "correct" else "failed")
    env.assert_nothing_left()


def test_the_error_of_the_base_class_is_kept(env: Env) -> None:
    def broken(request: Any) -> bytes:
        raise PatchExtractionError("the patch could not be read")

    env.runner.executor.collect_patch = broken  # type: ignore[union-attr,method-assign]
    outcome = env.run()
    assert "the patch could not be read" in str(outcome.last_error)
    assert "grade" not in env.steps()
    env.assert_nothing_left()


@pytest.mark.parametrize("case", ["revoke-fails", "revoke-none", "no-stats", "none"])
def test_an_unconfirmed_revocation_is_never_graded(env: Env, case: str) -> None:
    def fail(**_: Any) -> int:
        raise OSError("the token table cannot be written")

    if case == "revoke-fails":
        env.session.revoke_token = fail  # type: ignore[method-assign]
    elif case == "revoke-none":
        env.session.revoke_token = lambda **_: None  # type: ignore
    elif case == "no-stats":
        env.session.stats = None
    else:
        env.runner.executor._revoke_and_finalize = lambda _reg: None  # type: ignore
    with pytest.raises(RunnerExecutionError, match="revo.*not confirmed"):
        env.run()
    assert not {"connect-task", "tests-arrive", "grade"} & set(env.steps())
    assert env.facts()["outcome"] == "failed"
    state = env.state()
    assert (state["containers"], state["networks"], state["volumes"]) == ({}, {}, {})
    assert list(env.paths.workspaces_dir.iterdir()) == []


@pytest.mark.parametrize("padding", [0, 160])
def test_the_token_is_not_in_the_error_of_an_agent_that_did_not_run(env: Env, padding: int) -> None:
    script = f"printf '%{padding}s%s' '' \"$OPENAI_API_KEY\"; exit 126"
    with pytest.raises(RunnerExecutionError, match="did not run") as caught:
        env.run(script)
    # Not even the start of a token that the limit of the message cut.
    assert RAW_TOKEN[:8] not in str(caught.value)
    assert "[redacted]" in str(caught.value)
    assert RAW_TOKEN not in json.dumps(env.facts())


@pytest.mark.parametrize("kind", [RunnerExecutionError, AttemptInterruptedError, OSError])
def test_errors_leave_the_runner_without_the_token(env: Env, kind: type[Exception]) -> None:
    text = f"broken {RAW_TOKEN} {SECRETS['HF_TOKEN']}"
    error = OSError(5, text, text) if kind is OSError else kind(text)
    error.add_note(text)

    def broken(run: Any) -> None:
        raise error from ValueError(text)

    env.runner.executor._stop_agent = broken  # type: ignore[union-attr,method-assign]
    with pytest.raises(kind) as caught:
        env.run()
    assert type(caught.value) is type(error)
    shown = "".join(traceback.format_exception(caught.value))
    assert "broken [redacted]" in str(caught.value)
    # The traceback shows source lines too, but never a value.
    assert RAW_TOKEN not in shown and SECRETS["HF_TOKEN"] not in shown
    env.assert_nothing_left()


@pytest.mark.parametrize("case", ["folder", "file", "fifo", "none"])
def test_logs_of_the_verifier_are_read_without_following_links(
    env: Env, tmp_path: Path, case: str
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "test-stdout.txt").write_text("HOST-FILE-SENTINEL", encoding="utf-8")
    executor = env.runner.executor
    read = executor._read_result  # type: ignore[union-attr]

    def replace_log(run: Any) -> Any:
        result = read(run)
        folder = run.work_dir / "trials" / run.trial_name / "verifier"
        log = folder / "test-stdout.txt"
        if case != "none":
            log.unlink()
        if case == "folder":
            folder.rmdir()
            folder.symlink_to(outside)
        elif case == "file":
            log.symlink_to(outside / "test-stdout.txt")
        elif case == "fifo":
            os.mkfifo(log)
        return result

    executor._read_result = replace_log  # type: ignore[union-attr,method-assign]
    env.run()
    log = env.artifact("verify.log")
    assert "[harbor]" in log and "HOST-FILE-SENTINEL" not in log
    assert ("verifier output" in log) is (case == "none")


@pytest.mark.parametrize("start_time", [None, "", "  ", "missing"])
def test_a_process_without_a_start_time_is_never_stopped(env: Env, start_time: Any) -> None:
    metadata = leave_behind(env)
    process = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        record = {"host": socket.gethostname(), "pid": process.pid, "start_time": start_time}
        if start_time == "missing":
            del record["start_time"]
        metadata["harbor_process"] = record
        assert reclaim(env, metadata) is False
        assert process.poll() is None
    finally:
        process.kill()
        process.wait()
    # The process is known to be gone now.
    assert reclaim(env, metadata) is True


@pytest.mark.parametrize("case", ["success", "failure", "other-user"])
def test_the_host_can_read_and_remove_what_the_agent_wrote(env: Env, case: str) -> None:
    script = (
        "echo '{\"event\": 1}' > /out/events.jsonl; mkdir -p /out/deep/er; touch /out/deep/er/f;"
        " chmod 000 /out/events.jsonl /out/deep/er /out/deep"
    )
    if case == "failure":
        env.docker(fail=["stop-agent"])
        with pytest.raises(RunnerExecutionError, match="could not be stopped"):
            env.run(script)
    else:
        env.docker(fail=["open-output"] if case == "other-user" else [])
        env.run(script)
        assert '{"event": 1}' in env.artifact("events.jsonl")
    opened = [entry["user"] for entry in env.records() if entry["kind"] == "open-output"]
    assert opened == ([None, "0"] if case == "other-user" else [None])
    env.assert_nothing_left()


# The fake Docker


def test_a_kill_in_the_middle_of_save_keeps_the_previous_state(env: Env) -> None:
    before = env.state()
    script = FAKE_DOCKER.replace(
        "state = json.loads(STATE.read_text())",
        "import signal\n"
        "def empty_and_die(self, *args, **kwargs):\n"
        "    with open(self, 'w'):\n"
        "        pass\n"
        "    os.kill(os.getpid(), signal.SIGKILL)\n"
        "Path.write_text = empty_and_die\n"
        "state = json.loads(STATE.read_text())",
    )
    write_program(env.here / "fake-docker-killed", script, env.here)
    result = subprocess.run(
        [str(env.here / "fake-docker-killed"), "info"], capture_output=True, check=False
    )
    assert result.returncode == -signal.SIGKILL
    assert env.state() == before


# The script that stops the agent


STOP_CASE = r"""
note() { read -r line < "/proc/$1/stat"; echo "$line" > /tmp/pid; }
alive() {
  for p in /proc/[0-9]*; do
    [ "$(tr '\000' ' ' < "$p/cmdline" 2> /dev/null)" != "sleep $1 " ] || return 0
  done
  return 1
}
sh -c 'sleep 301 & sleep 302 & wait' &
agent=$!
sh -c 'sleep 303 &'
sleep 1
note "$agent"
alive 301 && alive 302 && alive 303 || exit 10
sh -c "$SCRIPT" sh /tmp/pid || exit 11
alive 301 && exit 12
alive 302 && exit 12
alive 303 || exit 13
sh -c "$SCRIPT" sh /tmp/pid || exit 14
sleep 304 & other=$!
sed "s/^[0-9]* /$other /" /tmp/pid > /tmp/reused
sh -c "$SCRIPT" sh /tmp/reused || exit 15
kill -0 "$other" || exit 16
sh -c "$SCRIPT" sh /tmp/missing && exit 17
kill "$other"
echo stopped
"""


@pytest.mark.skipif(
    os.environ.get("COMMANDINFER_RUN_DOCKER_E2E") != "1",
    reason="Set COMMANDINFER_RUN_DOCKER_E2E=1 to run the script in a real container",
)
def test_the_stop_script_in_a_container() -> None:
    """The script needs Linux' /proc; a local image with sh, tr and sed is enough."""
    image = os.environ.get("COMMANDINFER_E2E_TASK_IMAGE", "ubuntu:24.04")
    result = subprocess.run(
        ["docker", "run", "--rm", "--pull", "never", "--network", "none", "-i",
         "-e", f"SCRIPT={harbor_module.STOP_AGENT_SCRIPT}", image, "sh", "-c", STOP_CASE],
        capture_output=True, text=True, timeout=120,
    )  # fmt: skip
    assert (result.returncode, result.stdout.strip()) == (0, "stopped"), result.stderr
