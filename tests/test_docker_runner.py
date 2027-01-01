"""Unit tests for the Docker isolation executor (Issue #91)."""

from __future__ import annotations

import json
import os
import shutil
import socket
import stat
import struct
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from commandinfer import vllm_proxy
from commandinfer.adapters.base import Invocation
from commandinfer.contracts.agent_result import MeasuredOutcome, build_result, parse_result_json
from commandinfer.jobqueue.lock import resolve_queue_paths
from commandinfer.runners.base import (
    AUDIT_COUNTER_FIELDS,
    AgentExecution,
    ExecutionRequest,
    PatchExtractionError,
    RunnerExecutionError,
    RunnerUnavailableError,
)
from commandinfer.runners import docker_base
from commandinfer.runners.docker_base import (
    DEFAULT_PROBE_IMAGE,
    PREFLIGHT_LISTENER_PORT,
    DockerAttemptExecutor,
    DockerIsolationConfig,
    DrainProxySession,
    _read_agent_report,
    inspect_and_pin_image,
    preflight_strict_isolation,
    reclaim_owned_docker_resources,
    resolve_agent_assets,
    validate_elf_binary,
)
from commandinfer.runners.local_repo import LocalRepoRunner

DIGEST_A = "sha256:" + "a" * 64
DIGEST_B = "sha256:" + "b" * 64
RAW_TOKEN = "ephemeral-proxy-token-91"
PASS_PROBE = {
    "host_gateway_reachable": False,
    "host_docker_internal_reachable": False,
    "external_dns_resolved": False,
    "external_ip_reachable": False,
    "proxy_reachable": True,
    "other_attempt_reachable": False,
}

FAKE_DOCKER_SCRIPT = r"""#!/usr/bin/env python3
import fcntl
import json
import os
import subprocess
import sys
from pathlib import Path

STATE_PATH = Path(__STATE__)
RECORD_PATH = Path(__RECORD__)


def load_state():
    return json.loads(STATE_PATH.read_text(encoding="utf-8"))


def save_state(state):
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state), encoding="utf-8")
    os.replace(tmp, STATE_PATH)


def record(entry):
    with RECORD_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


def failing(state, name, target=None):
    value = state.get("fail", {}).get(name)
    if not value:
        return False
    if value is True:
        return True
    if isinstance(value, str):
        return target == value
    if isinstance(value, list):
        return target in value or (target is None and true_in_list(value))
    return False


def true_in_list(value):
    return True in value


def emit(rc, stdout="", stderr=""):
    if stdout:
        sys.stdout.write(stdout)
    if stderr:
        sys.stderr.write(stderr)
    raise SystemExit(rc)


def parse_create(args):
    info = {
        "name": None,
        "network": None,
        "labels": {},
        "mounts": [],
        "env": {},
        "entrypoint": None,
        "image": None,
        "command": [],
        "flags": {},
    }
    takes_value = {
        "--name",
        "--network",
        "--memory",
        "--cpus",
        "--pids-limit",
        "--security-opt",
        "--sysctl",
        "-v",
        "-e",
        "--label",
        "--entrypoint",
        "--user",
        "--add-host",
        "--workdir",
        "--hostname",
    }
    i = 0
    while i < len(args):
        tok = args[i]
        if tok in takes_value:
            if i + 1 >= len(args):
                emit(125, stderr="missing value for " + tok + "\n")
            val = args[i + 1]
            i += 2
            if tok == "--name":
                info["name"] = val
            elif tok == "--network":
                info["network"] = val
            elif tok == "--label":
                key, _, lval = val.partition("=")
                info["labels"][key] = lval
            elif tok == "-v":
                parts = val.split(":")
                if len(parts) < 2:
                    emit(125, stderr="bad mount " + val + "\n")
                mode = parts[2] if len(parts) > 2 else "rw"
                info["mounts"].append({"host": parts[0], "container": parts[1], "mode": mode})
            elif tok == "-e":
                if "=" in val:
                    key, _, eval_ = val.partition("=")
                    info["env"][key] = eval_
                else:
                    info["env"][val] = os.environ.get(val, "")
            elif tok == "--entrypoint":
                info["entrypoint"] = val
            else:
                info["flags"][tok] = val
            continue
        if tok.startswith("--") and "=" in tok:
            key, _, val = tok.partition("=")
            if key == "--label":
                lk, _, lv = val.partition("=")
                info["labels"][lk] = lv
            else:
                info["flags"][tok] = True
            i += 1
            continue
        if tok.startswith("-"):
            info["flags"][tok] = True
            i += 1
            continue
        info["image"] = tok
        info["command"] = args[i + 1 :]
        break
    return info


def translate(text, mounts):
    result = text
    for cpath, hpath in sorted(mounts.items(), key=lambda item: -len(item[0])):
        result = result.replace(cpath, hpath)
    return result


def main():
    argv = sys.argv[1:]
    lock_handle = open(str(STATE_PATH) + ".lock", "a+", encoding="utf-8")
    fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
    record({"kind": "docker", "argv": argv, "env": dict(os.environ)})
    state = load_state()
    if not argv:
        emit(1, stderr="no docker command\n")

    if argv[0] == "info":
        if not state.get("daemon_up", True):
            emit(1, stderr="Cannot connect to the Docker daemon\n")
        emit(0, stdout=json.dumps(state.get("info", {})) + "\n")

    if argv[0] == "pull":
        emit(1, stderr="pull is forbidden in tests\n")

    if argv[0] == "image" and len(argv) >= 2 and argv[1] == "inspect":
        ref = argv[-1]
        if failing(state, "image_inspect", ref):
            emit(1, stderr="Error response from daemon: inspect failed\n")
        image = state.get("images", {}).get(ref)
        if image is None:
            emit(1, stderr="Error response from daemon: No such image: " + ref + "\n")
        emit(0, stdout=json.dumps(image) + "\n")

    if argv[0] == "network":
        sub = argv[1] if len(argv) > 1 else ""
        if sub == "create":
            opts = {}
            labels = {}
            internal = False
            name = None
            i = 2
            while i < len(argv):
                tok = argv[i]
                if tok in ("-o", "--opt"):
                    key, _, val = argv[i + 1].partition("=")
                    opts[key] = val
                    i += 2
                    continue
                if tok == "--label":
                    key, _, val = argv[i + 1].partition("=")
                    labels[key] = val
                    i += 2
                    continue
                if tok == "--internal":
                    internal = True
                    i += 1
                    continue
                if tok.startswith("-"):
                    i += 1
                    continue
                name = tok
                i += 1
            has_v4 = "com.docker.network.bridge.gateway_mode_ipv4" in opts
            has_v6 = "com.docker.network.bridge.gateway_mode_ipv6" in opts
            if has_v4 and not state.get("gateway_supported", True):
                emit(
                    1,
                    stderr=(
                        "Error response from daemon: unknown or invalid runtime option: "
                        "com.docker.network.bridge.gateway_mode_ipv4\n"
                    ),
                )
            if has_v6 and not state.get("gateway_v6_supported", True):
                emit(
                    1,
                    stderr=(
                        "Error response from daemon: unknown or invalid runtime option: "
                        "com.docker.network.bridge.gateway_mode_ipv6\n"
                    ),
                )
            if failing(state, "network_create", name):
                emit(1, stderr="Error response from daemon: network create failed\n")
            if name in state.setdefault("networks", {}):
                emit(1, stderr="network with name " + name + " already exists\n")
            ipam_config = state.get("network_ipam_config")
            if not isinstance(ipam_config, list):
                ipam_config = [{"Gateway": "172.20.0.1"}]
            network = {
                "Name": name,
                "Internal": internal,
                "EnableIPv6": bool(state.get("network_enable_ipv6", False)),
                "Options": opts,
                "Labels": labels,
                "IPAM": {"Config": [dict(item) for item in ipam_config if isinstance(item, dict)]},
            }
            state.setdefault("networks", {})[name] = network
            save_state(state)
            emit(0, stdout=name + "\n")
        if sub == "inspect":
            fmt = ""
            name = None
            i = 2
            while i < len(argv):
                if argv[i] == "--format":
                    fmt = argv[i + 1]
                    i += 2
                    continue
                if argv[i].startswith("-"):
                    i += 1
                    continue
                name = argv[i]
                i += 1
            network = state.get("networks", {}).get(name)
            if network is None:
                emit(1, stderr="Error response from daemon: No such network: " + str(name) + "\n")
            if "{{json .Labels}}" in fmt:
                emit(0, stdout=json.dumps(network["Labels"]) + "\n")
            if "{{.Internal}}" in fmt:
                emit(0, stdout=("true" if network["Internal"] else "false") + "\n")
            emit(0, stdout=json.dumps(network) + "\n")
        if sub == "connect":
            network = None
            container = None
            i = 2
            while i < len(argv):
                if argv[i] in ("--alias", "--ip"):
                    i += 2
                    continue
                if argv[i].startswith("-"):
                    i += 1
                    continue
                if network is None:
                    network = argv[i]
                else:
                    container = argv[i]
                i += 1
            if failing(state, "network_connect", network):
                emit(1, stderr="Error response from daemon: connect failed\n")
            emit(0)
        if sub == "disconnect":
            name = None
            i = 2
            while i < len(argv):
                if argv[i] in ("-f", "--force"):
                    i += 1
                    continue
                if argv[i].startswith("-"):
                    i += 1
                    continue
                name = argv[i]
                i += 1
            if failing(state, "network_disconnect", name):
                emit(1, stderr="Error response from daemon: disconnect failed\n")
            emit(0)
        if sub == "rm":
            name = argv[-1]
            if failing(state, "network_rm", name):
                emit(1, stderr="Error response from daemon: network has active endpoints\n")
            if name not in state.get("networks", {}):
                emit(1, stderr="Error response from daemon: No such network: " + name + "\n")
            del state["networks"][name]
            save_state(state)
            emit(0, stdout=name + "\n")
        emit(1, stderr="unsupported network command\n")

    if argv[0] == "create":
        info = parse_create(argv[1:])
        role = info["labels"].get("commandinfer.role", "")
        name = info["name"]
        if failing(state, "create", role) or failing(state, "create", name):
            emit(1, stderr="Error response from daemon: create failed\n")
        if info["network"] not in ("none", None) and info["network"] not in state.get(
            "networks", {}
        ):
            emit(1, stderr="Error response from daemon: No such network: " + str(info["network"]))
        counter = int(state.get("ip_counter", 10)) + 1
        state["ip_counter"] = counter
        ip = None if info["network"] == "none" else "172.20.0." + str(counter)
        container = {
            "name": name,
            "image": info["image"],
            "network": info["network"],
            "labels": info["labels"],
            "mounts": info["mounts"],
            "env": info["env"],
            "entrypoint": info["entrypoint"],
            "role": role,
            "ip": ip,
            "running": False,
            "command": info["command"],
            "flags": info["flags"],
        }
        state.setdefault("containers", {})[name] = container
        save_state(state)
        record(
            {
                "kind": "fake_container",
                "name": name,
                "role": role,
                "network": info["network"],
                "ip": ip,
            }
        )
        emit(0, stdout="ctr-" + name + "\n")

    if argv[0] == "start":
        name = argv[-1]
        container = state.get("containers", {}).get(name)
        if container is None:
            emit(1, stderr="Error response from daemon: No such container: " + name + "\n")
        role = container.get("role", "")
        if failing(state, "start", role) or failing(state, "start", name):
            emit(1, stderr="Error response from daemon: start failed\n")
        container["running"] = True
        save_state(state)
        emit(0, stdout=name + "\n")

    if argv[0] == "inspect":
        fmt = ""
        name = None
        i = 1
        while i < len(argv):
            if argv[i] == "--format":
                fmt = argv[i + 1]
                i += 2
                continue
            if argv[i].startswith("-"):
                i += 1
                continue
            name = argv[i]
            i += 1
        container = state.get("containers", {}).get(name)
        if container is None:
            emit(1, stderr="Error response from daemon: No such object: " + str(name) + "\n")
        if "NetworkSettings.Networks" in fmt:
            nets = {}
            if container.get("ip"):
                gateway = None
                network_obj = state.get("networks", {}).get(container.get("network"), {})
                configs = network_obj.get("IPAM", {}).get("Config", [])
                for item in configs:
                    if not isinstance(item, dict):
                        continue
                    raw_gateway = item.get("Gateway")
                    if isinstance(raw_gateway, str) and ":" not in raw_gateway:
                        gateway = raw_gateway
                        break
                nets[container.get("network")] = {
                    "IPAddress": container["ip"],
                    "Gateway": gateway,
                }
            emit(0, stdout=json.dumps(nets) + "\n")
        if "State.OOMKilled" in fmt:
            oom = bool(state.get("oom", {}).get(name, False))
            emit(0, stdout=("true" if oom else "false") + "\n")
        if "Config.Labels" in fmt:
            emit(0, stdout=json.dumps(container.get("labels", {})) + "\n")
        if "Config.Env" in fmt:
            env = [k + "=" + v for k, v in container.get("env", {}).items()]
            emit(0, stdout=json.dumps(env) + "\n")
        emit(0, stdout=json.dumps(container) + "\n")

    if argv[0] == "rm":
        name = argv[-1]
        container = state.get("containers", {}).get(name)
        if container is None:
            emit(1, stderr="Error response from daemon: No such container: " + name + "\n")
        role = container.get("role", "")
        if failing(state, "rm", name) or failing(state, "rm", role):
            emit(1, stderr="Error response from daemon: cannot remove container\n")
        del state["containers"][name]
        save_state(state)
        emit(0, stdout=name + "\n")

    if argv[0] == "stop":
        emit(0)

    if argv[0] == "logs":
        emit(0)

    if argv[0] == "exec":
        workdir = "/"
        env_specs = []
        i = 1
        container_name = None
        command = []
        while i < len(argv):
            tok = argv[i]
            if tok in ("-i", "-t", "-it"):
                i += 1
                continue
            if tok in ("-w", "--workdir"):
                workdir = argv[i + 1]
                i += 2
                continue
            if tok in ("-e", "--env"):
                env_specs.append(argv[i + 1])
                i += 2
                continue
            if tok.startswith("--") and "=" in tok:
                i += 1
                continue
            if tok.startswith("-"):
                i += 1
                continue
            container_name = tok
            command = argv[i + 1 :]
            break
        container = state.get("containers", {}).get(container_name)
        if container is None:
            emit(1, stderr="Error response from daemon: No such container: " + str(container_name) + "\n")
        if failing(state, "exec", container.get("role")):
            emit(1, stderr="Error response from daemon: exec failed\n")
        if container.get("role") == "preflight":
            probe = state.get("probe", {})
            emit(int(probe.get("rc", 0)), stdout=probe.get("stdout", ""), stderr=probe.get("stderr", ""))
        if container.get("role") == "preflight-listener":
            emit(0, stdout="ready\n")
        mounts = {m["container"]: m["host"] for m in container.get("mounts", [])}
        child_env = {"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", "/tmp")}
        for spec in env_specs:
            if "=" in spec:
                key, _, val = spec.partition("=")
                child_env[key] = translate(val, mounts)
            else:
                key = spec
                child_env[key] = translate(os.environ.get(key, ""), mounts)
        translated = [translate(str(part), mounts) for part in command]
        translated_workdir = translate(workdir, mounts)
        cwd = translated_workdir if os.path.isdir(translated_workdir) else os.getcwd()
        # Containers run in parallel; only the state file needs the lock.
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
        try:
            completed = subprocess.run(
                translated,
                cwd=cwd,
                env=child_env,
                capture_output=True,
                check=False,
            )
        except OSError as exc:
            emit(127, stderr=str(exc) + "\n")
        sys.stdout.buffer.write(completed.stdout)
        sys.stderr.buffer.write(completed.stderr)
        sys.exit(completed.returncode)

    emit(1, stderr="unsupported fake docker command: " + " ".join(argv) + "\n")


if __name__ == "__main__":
    main()
"""


def write_fake_docker(
    tmp_path: Path,
    *,
    images: dict[str, dict[str, Any]] | None = None,
    gateway_supported: bool = True,
    network_enable_ipv6: bool = False,
    probe: dict[str, Any] | None = None,
    fail: dict[str, Any] | None = None,
) -> tuple[Path, Path, Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    state_path = tmp_path / "fake-docker-state.json"
    record_path = tmp_path / "fake-docker-record.jsonl"
    script_path = tmp_path / "fake-docker"
    state: dict[str, Any] = {
        "daemon_up": True,
        "gateway_supported": gateway_supported,
        "gateway_v6_supported": True,
        "network_enable_ipv6": network_enable_ipv6,
        "images": images
        if images is not None
        else {
            "test-image:tag": {
                "Id": DIGEST_A,
                "Architecture": "amd64",
                "Os": "linux",
            },
            DEFAULT_PROBE_IMAGE: {
                "Id": DIGEST_B,
                "Architecture": "amd64",
                "Os": "linux",
            },
        },
        "networks": {},
        "containers": {},
        "ip_counter": 10,
        "fail": fail or {},
        "probe": probe
        or {
            "rc": 0,
            "stdout": json.dumps(PASS_PROBE) + "\n",
            "stderr": "",
        },
    }
    state_path.write_text(json.dumps(state), encoding="utf-8")
    record_path.write_text("", encoding="utf-8")
    script_text = FAKE_DOCKER_SCRIPT.replace("__STATE__", repr(str(state_path))).replace(
        "__RECORD__", repr(str(record_path))
    )
    script_path.write_text(script_text, encoding="utf-8")
    script_path.chmod(0o755)
    script_path.write_text(
        "#!" + sys.executable + "\n" + "\n".join(script_text.splitlines()[1:]) + "\n",
        encoding="utf-8",
    )
    script_path.chmod(0o755)
    return script_path, state_path, record_path


def read_records(record_path: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for line in record_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            entries.append(json.loads(line))
    return entries


def docker_records(record_path: Path) -> list[dict[str, Any]]:
    return [entry for entry in read_records(record_path) if entry.get("kind") == "docker"]


def docker_argvs(record_path: Path) -> list[list[str]]:
    return [entry["argv"] for entry in docker_records(record_path)]


def write_state(state_path: Path, state: dict[str, Any]) -> None:
    state_path.write_text(json.dumps(state), encoding="utf-8")


def read_state(state_path: Path) -> dict[str, Any]:
    return json.loads(state_path.read_text(encoding="utf-8"))


def _safe_git_env() -> dict[str, str]:
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("GIT_") or key in (
            "RUNPOD_API_KEY",
            "HF_TOKEN",
            "MY_PROVIDER_SECRET",
            "OPENAI_API_KEY",
        ):
            env.pop(key, None)
    return env


def run_git(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
        env=_safe_git_env(),
    )
    if completed.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} failed: {completed.stderr}")
    return completed


def init_repo(path: Path, *, extra_files: dict[str, str] | None = None) -> str:
    path.mkdir(parents=True)
    run_git(path, "init", "-q", "-b", "main")
    run_git(path, "config", "user.name", "Test Author")
    run_git(path, "config", "user.email", "test@example.com")
    (path / "README.md").write_text("hello\n", encoding="utf-8")
    (path / "tests").mkdir()
    (path / "tests" / "test_old.py").write_text(
        "import unittest\n\nclass OldTest(unittest.TestCase):\n    def test_old(self):\n        self.assertTrue(True)\n",
        encoding="utf-8",
    )
    (path / "tests" / "__init__.py").write_text("", encoding="utf-8")
    if extra_files:
        for relative, content in extra_files.items():
            target = path / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
    run_git(path, "add", "-A")
    run_git(path, "commit", "-q", "--no-verify", "-m", "base")
    return run_git(path, "rev-parse", "HEAD").stdout.strip()


def clone_workspace(repo: Path, dest: Path, base_sha: str) -> None:
    run_git(
        dest.parent,
        "-c",
        "core.hooksPath=/dev/null",
        "-c",
        "core.fsmonitor=false",
        "clone",
        "--local",
        "--no-hardlinks",
        "--no-checkout",
        str(repo),
        str(dest),
    )
    run_git(dest, "config", "core.hooksPath", "/dev/null")
    run_git(dest, "config", "core.fsmonitor", "false")
    run_git(dest, "checkout", "--detach", base_sha)
    run_git(dest, "remote", "remove", "origin")
    shutil.rmtree(dest / ".git" / "hooks", ignore_errors=True)


def make_elf(architecture: str = "x86_64") -> bytes:
    machine = {"x86_64": 62, "aarch64": 183}[architecture]
    header = bytearray(64)
    header[0:4] = b"\x7fELF"
    header[4] = 2
    header[5] = 1
    header[6] = 1
    header[16:18] = struct.pack("<H", 2)
    header[18:20] = struct.pack("<H", machine)
    return bytes(header)


class FakeProxySession:
    """In-process proxy session with the same methods DrainProxySession exposes."""

    def __init__(
        self,
        record_path: Path,
        *,
        loaded: bool = True,
        stats: dict[str, Any] | None = "default",
        raw_token: str = RAW_TOKEN,
    ) -> None:
        self.record_path = record_path
        self.loaded = loaded
        self.raw_token = raw_token
        self.stats = stats
        self.generation = 0
        self.registered: list[Any] = []
        self.revoked: list[str] = []
        self.finalized: list[tuple[str, int | None]] = []
        self.connected: list[str] = []
        self.disconnected: list[str] = []
        self.proxy_url = "http://ci-vllm-proxy:8080/v1"
        self.disconnect_ok = True

    def _record(self, action: str, **fields: Any) -> None:
        with self.record_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"kind": "proxy", "action": action, **fields}) + "\n")

    def connect_attempt_network(self, network_name: str, *, timeout: float | None = None) -> None:
        self.connected.append(network_name)
        self._record("connect_attempt_network", network=network_name)

    def disconnect_attempt_network(
        self, network_name: str, *, force: bool = True, timeout: float | None = None
    ) -> bool:
        del force, timeout
        self.disconnected.append(network_name)
        self._record("disconnect_attempt_network", network=network_name)
        return self.disconnect_ok

    def register_token(
        self,
        *,
        job_id: str,
        attempt: int,
        container_ip: str,
        token_id: str | None = None,
    ) -> Any:
        resolved = token_id or f"{job_id}:{attempt}"
        self.generation += 1
        reg = SimpleNamespace(
            token=self.raw_token,
            token_id=resolved,
            generation=self.generation,
            job_id=str(job_id),
            attempt=attempt,
            container_ip=container_ip,
        )
        self.registered.append(reg)
        self._record(
            "register_token",
            token_id=resolved,
            generation=reg.generation,
            container_ip=container_ip,
        )
        return reg

    def wait_for_generation(
        self,
        generation: int,
        *,
        token_id: str,
        container_ip: str,
        timeout: float | None = None,
        poll_interval: float = 0.02,
    ) -> bool:
        del poll_interval
        result = (
            self.loaded(generation, token_id, container_ip)
            if callable(self.loaded)
            else self.loaded
        )
        self._record(
            "wait_for_generation",
            generation=generation,
            token_id=token_id,
            container_ip=container_ip,
            timeout=timeout,
            loaded=bool(result),
        )
        return bool(result)

    def revoke_token(self, *, token: str | None = None, token_id: str | None = None) -> int:
        resolved = token_id or ""
        self.revoked.append(resolved)
        self.generation += 1
        self._record("revoke_token", token_id=resolved, token_present=token is not None)
        return self.generation

    def finalize_stats(
        self, token_id: str, expected_generation: int | None, *, timeout: float | None = None
    ) -> dict[str, Any] | None:
        del timeout
        self.finalized.append((token_id, expected_generation))
        self._record("finalize_stats", token_id=token_id, expected_generation=expected_generation)
        if self.stats == "default":
            return make_stats(token_id)
        return self.stats


def make_stats(
    token_id: str,
    *,
    container_ip: str = "172.20.0.11",
    counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    values = (
        counts
        if counts is not None
        else {
            "inference_requests": 2,
            "prompt_tokens": 11,
            "completion_tokens": 7,
            "allowed_requests": 3,
            "rejected_403": 1,
            "rejected_redirect": 0,
            "upstream_timeout": 0,
            "upstream_error": 0,
            "client_disconnect": 0,
            "kev_requests": 0,
            "bytes_in": 100,
            "bytes_out": 200,
        }
    )
    attempt: dict[str, Any] = {
        "token_id": token_id,
        "job_id": "1",
        "attempt": 1,
        "container_ip": container_ip,
        "generation": 1,
        "finalized": True,
        "finalized_generation": 1,
    }
    for field_name in AUDIT_COUNTER_FIELDS:
        attempt[field_name] = int(values.get(field_name, 0))
    attempt["inference_requests_provisional"] = attempt["inference_requests"]
    return {
        "schema_version": 1,
        "loaded_generation": 1,
        "table_state": "ok",
        "totals": {name: attempt[name] for name in AUDIT_COUNTER_FIELDS},
        "unattributed": {name: 0 for name in AUDIT_COUNTER_FIELDS},
        "attempts": {token_id: attempt},
        "finalized": True,
        "finalized_generation": 1,
    }


def make_job(
    repo: Path,
    base_sha: str,
    *,
    job_id: int = 1,
    agent_bin_mode: str = "image",
    agent_bin_path: str | None = None,
    agent_bin_host_path: str | None = None,
    agent_config_mode: str = "inject",
    docker_image: str | None = "test-image:tag",
    image_digest: str | None = None,
    docker_platform: str | None = None,
    verify_cmd: str | None = None,
    extra_env: dict[str, str] | None = None,
    script: str = "true",
    timeout_seconds: int | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        id=job_id,
        status="running",
        target_mode="repo",
        repo_path=str(repo),
        base_ref="HEAD",
        base_sha=base_sha,
        docker_image=docker_image,
        image_digest=image_digest,
        docker_platform=docker_platform,
        workdir_in_container=None,
        isolation_policy="strict",
        prompt="fix the bug",
        verify_cmd=verify_cmd,
        allow_empty_patch=0,
        agent_harness="generic",
        agent_bin_mode=agent_bin_mode,
        agent_bin_path=agent_bin_path,
        agent_bin_host_path=agent_bin_host_path,
        agent_config_mode=agent_config_mode,
        harness_options_json={"command": ["sh", "-c", script]},
        extra_env_json=extra_env,
        max_iterations=None,
        retry_meta_prompt=None,
        timeout_seconds=timeout_seconds,
        max_attempts=2,
        attempt_count=1,
    )


def make_execution_request(
    tmp_path: Path,
    repo: Path,
    base_sha: str,
    *,
    script: str = "true",
    verify_cmd: str | None = None,
    job: SimpleNamespace | None = None,
    extra_env: dict[str, str] | None = None,
    timeout_seconds: int | None = None,
) -> tuple[ExecutionRequest, Any]:
    paths = resolve_queue_paths(tmp_path / "queue.db")
    workspace = paths.workspaces_dir / "1-a1"
    if workspace.exists():
        shutil.rmtree(workspace)
    clone_workspace(repo, workspace, base_sha)
    if job is None:
        job = make_job(
            repo,
            base_sha,
            script=script,
            verify_cmd=verify_cmd,
            extra_env=extra_env,
            timeout_seconds=timeout_seconds,
        )
    attempt = SimpleNamespace(attempt_no=1, job_id=job.id, drain_id=1)
    invocation = Invocation(
        argv=("sh", "-c", script),
        env={"COMMANDAGENT_EVAL_EVENTS": "/out/events.jsonl"},
    )
    request = ExecutionRequest(
        job=job,
        attempt=attempt,
        workspace=workspace,
        invocation=invocation,
        base_sha=base_sha,
        verify_cmd=verify_cmd,
        timeout_seconds=timeout_seconds,
        env={},
        state_root=paths.state_root,
        target_mode="repo",
        prompt="fix the bug",
        adapter_workdir="/workspace",
        adapter_events_path="/out/events.jsonl",
    )
    return request, paths


def make_runner(
    tmp_path: Path,
    *,
    gateway_supported: bool = True,
    images: dict[str, dict[str, Any]] | None = None,
    fail: dict[str, Any] | None = None,
    config: DockerIsolationConfig | None = None,
    loaded: Any = True,
    stats: dict[str, Any] | None = "default",
    probe: dict[str, Any] | None = None,
    extra_secret_envs: tuple[str, ...] = (),
) -> tuple[DockerAttemptExecutor, FakeProxySession, Path, Path, Path]:
    docker_bin, state_path, record_path = write_fake_docker(
        tmp_path,
        images=images,
        gateway_supported=gateway_supported,
        fail=fail,
        probe=probe,
    )
    session = FakeProxySession(record_path, loaded=loaded, stats=stats)
    effective = config or DockerIsolationConfig(
        docker_bin=str(docker_bin),
        register_timeout_s=0.05,
        stats_timeout_s=0.05,
        cleanup_timeout_s=30.0,
        edit_timeout_s=30.0,
        verify_timeout_s=30.0,
        git_timeout_s=30.0,
    )
    if config is not None:
        effective = DockerIsolationConfig(
            docker_bin=str(docker_bin),
            memory=config.memory,
            cpus=config.cpus,
            pids_limit=config.pids_limit,
            register_timeout_s=config.register_timeout_s,
            stats_timeout_s=config.stats_timeout_s,
            cleanup_timeout_s=config.cleanup_timeout_s,
            disable_ipv6=config.disable_ipv6,
            default_task_image=config.default_task_image,
            edit_timeout_s=config.edit_timeout_s,
            verify_timeout_s=config.verify_timeout_s,
            git_timeout_s=config.git_timeout_s,
            gateway_mode_ipv4_isolated=config.gateway_mode_ipv4_isolated,
            max_patch_bytes=config.max_patch_bytes,
            max_log_bytes=config.max_log_bytes,
        )
    executor = DockerAttemptExecutor(
        session,
        config=effective,
        extra_secret_envs=extra_secret_envs,
    )
    return executor, session, docker_bin, state_path, record_path


def create_argv(records: list[dict[str, Any]], role: str) -> list[list[str]]:
    matches: list[list[str]] = []
    for entry in records:
        if entry.get("kind") != "docker":
            continue
        argv = entry["argv"]
        if argv[:1] != ["create"]:
            continue
        if f"commandinfer.role={role}" in argv:
            matches.append(argv)
    return matches


def find_create(records: list[dict[str, Any]], role: str) -> list[str]:
    found = create_argv(records, role)
    assert len(found) == 1, f"expected one {role} create, got {len(found)}"
    return found[0]


def test_inspect_and_pin_image_pins_id_without_pull_and_detects_tag_change(tmp_path: Path) -> None:
    docker_bin, state_path, record_path = write_fake_docker(tmp_path)
    pinned = inspect_and_pin_image(
        "test-image:tag", platform="linux/amd64", docker_bin=str(docker_bin)
    )
    assert pinned.image_id == DIGEST_A
    assert pinned.digest == DIGEST_A
    assert pinned.platform == "linux/amd64"
    assert all("pull" not in argv for argv in docker_argvs(record_path))

    with pytest.raises(RunnerUnavailableError) as excinfo:
        inspect_and_pin_image("missing:tag", docker_bin=str(docker_bin))
    assert excinfo.value.exit_code == 2
    assert all("pull" not in argv for argv in docker_argvs(record_path))

    with pytest.raises(RunnerUnavailableError):
        inspect_and_pin_image(
            "test-image:tag",
            platform="linux/arm64",
            docker_bin=str(docker_bin),
        )

    state = read_state(state_path)
    state["images"]["test-image:tag"]["Id"] = DIGEST_B
    write_state(state_path, state)
    with pytest.raises(RunnerUnavailableError, match="tag moved"):
        inspect_and_pin_image(
            "test-image:tag",
            docker_bin=str(docker_bin),
            expected_digest=DIGEST_A,
        )


def test_validate_elf_binary_rejects_macho_script_symlink_and_wrong_arch(tmp_path: Path) -> None:
    elf = tmp_path / "tool-x86_64"
    elf.write_bytes(make_elf("x86_64"))
    assert validate_elf_binary(elf, expected_arch="amd64") == "x86_64"
    assert validate_elf_binary(str(elf), expected_arch="x86_64") == "x86_64"
    with pytest.raises(RunnerUnavailableError) as excinfo:
        validate_elf_binary(elf, expected_arch="arm64")
    assert excinfo.value.exit_code == 2

    arm = tmp_path / "tool-arm64"
    arm.write_bytes(make_elf("aarch64"))
    assert validate_elf_binary(arm, expected_arch="aarch64") == "aarch64"

    macho = tmp_path / "macho"
    macho.write_bytes(b"\xcf\xfa\xed\xfe" + b"\x00" * 60)
    with pytest.raises(RunnerUnavailableError, match="Mach-O"):
        validate_elf_binary(macho, expected_arch="amd64")

    script = tmp_path / "script"
    script.write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
    with pytest.raises(RunnerUnavailableError, match="shebang"):
        validate_elf_binary(script, expected_arch="amd64")

    link = tmp_path / "link"
    link.symlink_to(elf)
    with pytest.raises(RunnerUnavailableError):
        validate_elf_binary(link, expected_arch="amd64")

    truncated = tmp_path / "truncated"
    truncated.write_bytes(b"\x7fELF\x02\x01")
    with pytest.raises(RunnerUnavailableError):
        validate_elf_binary(truncated, expected_arch="amd64")

    wrong_bits = tmp_path / "elf32"
    header = bytearray(make_elf("x86_64"))
    header[4] = 1
    wrong_bits.write_bytes(bytes(header))
    with pytest.raises(RunnerUnavailableError, match="64-bit"):
        validate_elf_binary(wrong_bits, expected_arch="amd64")


def test_macho_and_wrong_arch_exit_2_before_any_container_is_created(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    base_sha = init_repo(repo)
    macho = tmp_path / "agent-macho"
    macho.write_bytes(b"\xcf\xfa\xed\xfe" + b"\x00" * 60)
    arm = tmp_path / "agent-arm64"
    arm.write_bytes(make_elf("aarch64"))

    for host_bin in (macho, arm):
        execution, paths = make_execution_request(
            tmp_path / f"case-{host_bin.name}",
            repo,
            base_sha,
            script="true",
        )
        job = make_job(
            repo,
            base_sha,
            agent_bin_mode="auto",
            agent_bin_host_path=str(host_bin),
        )
        execution = ExecutionRequest(
            job=job,
            attempt=execution.attempt,
            workspace=execution.workspace,
            invocation=execution.invocation,
            base_sha=base_sha,
            verify_cmd=None,
            timeout_seconds=None,
            env={},
            state_root=paths.state_root,
            target_mode="repo",
            prompt="fix",
            adapter_workdir="/workspace",
            adapter_events_path="/out/events.jsonl",
        )
        docker_bin, _, record_path = write_fake_docker(tmp_path / f"docker-{host_bin.name}")
        session = FakeProxySession(record_path)
        executor = DockerAttemptExecutor(
            session,
            config=DockerIsolationConfig(
                docker_bin=str(docker_bin),
                register_timeout_s=0.05,
                stats_timeout_s=0.05,
                cleanup_timeout_s=1.0,
                git_timeout_s=5.0,
            ),
        )
        with pytest.raises(RunnerUnavailableError) as excinfo:
            executor.run_agent(execution)
        assert excinfo.value.exit_code == 2
        assert docker_argvs(record_path) == [
            [
                "image",
                "inspect",
                "--format",
                "{{json .}}",
                "test-image:tag",
            ]
        ]


def test_resolve_agent_assets_modes_and_config(tmp_path: Path) -> None:
    pinned = inspect_and_pin_image("test-image:tag", docker_bin=str(write_fake_docker(tmp_path)[0]))
    elf = tmp_path / "agent-bin"
    elf.write_bytes(make_elf("x86_64"))
    invocation = Invocation(
        argv=("/bin/agent", "--run"),
        env={"TOKEN": "not-secret"},
        config_files={"config.toml": "key = 1\n"},
    )
    mount_job = SimpleNamespace(
        agent_bin_mode="mount",
        agent_bin_path=None,
        agent_bin_host_path=str(elf),
        agent_config_mode="inject",
    )
    assets = resolve_agent_assets(mount_job, invocation, pinned)
    assert assets.container_argv[0] == f"/opt/commandinfer/agent/{elf.name}"
    assert assets.container_argv[1:] == ("--run",)
    assert len(assets.mounts) == 1
    assert assets.mounts[0].source == elf.resolve()
    assert assets.mounts[0].read_only is True
    assert assets.config_files == {"config.toml": "key = 1\n"}

    image_job = SimpleNamespace(
        agent_bin_mode="image",
        agent_bin_path="/usr/local/bin/agent",
        agent_bin_host_path=None,
        agent_config_mode="image",
    )
    image_invocation = Invocation(argv=("/bin/agent", "arg"), env={})
    image_assets = resolve_agent_assets(image_job, image_invocation, pinned)
    assert image_assets.container_argv == ("/usr/local/bin/agent", "arg")
    assert image_assets.mounts == ()

    with pytest.raises(RunnerUnavailableError):
        resolve_agent_assets(
            SimpleNamespace(
                agent_bin_mode="image",
                agent_bin_path=None,
                agent_bin_host_path=None,
                agent_config_mode="image",
            ),
            invocation,
            pinned,
        )

    auto_image_job = SimpleNamespace(
        agent_bin_mode="auto",
        agent_bin_path="/usr/local/bin/agent",
        agent_bin_host_path=str(elf),
        agent_config_mode="merge",
    )
    auto_assets = resolve_agent_assets(auto_image_job, invocation, pinned)
    assert auto_assets.container_argv[0] == "/usr/local/bin/agent"
    assert auto_assets.mounts == ()


def test_resolve_agent_assets_expands_home_and_rejects_colon_host_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pinned = inspect_and_pin_image(
        "test-image:tag", docker_bin=str(write_fake_docker(tmp_path / "docker")[0])
    )
    home = tmp_path / "home"
    agent_dir = home / "bin"
    agent_dir.mkdir(parents=True)
    elf = agent_dir / "agent"
    elf.write_bytes(make_elf("x86_64"))
    monkeypatch.setenv("HOME", str(home))
    invocation = Invocation(argv=("/bin/agent",), env={})
    home_job = SimpleNamespace(
        agent_bin_mode="mount",
        agent_bin_path=None,
        agent_bin_host_path="~/bin/agent",
        agent_config_mode="inject",
    )
    home_assets = resolve_agent_assets(home_job, invocation, pinned)
    assert home_assets.mounts[0].source == elf.resolve()
    assert home_assets.container_argv[0] == f"/opt/commandinfer/agent/{elf.name}"

    colon_dir = tmp_path / "bad:dir"
    colon_dir.mkdir()
    colon_elf = colon_dir / "agent"
    colon_elf.write_bytes(make_elf("x86_64"))
    colon_job = SimpleNamespace(
        agent_bin_mode="mount",
        agent_bin_path=None,
        agent_bin_host_path=str(colon_elf),
        agent_config_mode="inject",
    )
    with pytest.raises(RunnerUnavailableError, match="must not contain"):
        resolve_agent_assets(colon_job, invocation, pinned)


def test_preflight_gateway_isolated_success_and_cleanup(tmp_path: Path) -> None:
    docker_bin, state_path, record_path = write_fake_docker(tmp_path)
    result = preflight_strict_isolation(
        config=DockerIsolationConfig(docker_bin=str(docker_bin)),
    )
    assert result.ok is True
    assert result.method == "gateway_mode_ipv4_isolated"
    assert result.gateway_mode_ipv4_isolated is True
    argvs = docker_argvs(record_path)
    creates = [argv for argv in argvs if argv[:2] == ["network", "create"]]
    assert len(creates) == 1
    assert "--internal" in creates[0]
    assert "com.docker.network.bridge.gateway_mode_ipv4=isolated" in creates[0]
    assert read_state(state_path)["networks"] == {}


def test_preflight_daemon_unavailable_exits_2(tmp_path: Path) -> None:
    docker_bin, state_path, _ = write_fake_docker(tmp_path)
    state = read_state(state_path)
    state["daemon_up"] = False
    write_state(state_path, state)
    with pytest.raises(RunnerUnavailableError) as excinfo:
        preflight_strict_isolation(
            config=DockerIsolationConfig(docker_bin=str(docker_bin)),
        )
    assert excinfo.value.exit_code == 2
    assert "not available" in str(excinfo.value)


def test_preflight_gateway_unsupported_and_probe_failing_refused_fail_closed(
    tmp_path: Path,
) -> None:
    failing_probe = dict(PASS_PROBE, host_gateway_reachable=True)
    docker_bin, state_path, record_path = write_fake_docker(
        tmp_path,
        gateway_supported=False,
        probe={"rc": 0, "stdout": json.dumps(failing_probe) + "\n", "stderr": ""},
    )
    with pytest.raises(RunnerUnavailableError) as excinfo:
        preflight_strict_isolation(
            config=DockerIsolationConfig(docker_bin=str(docker_bin)),
            proxy_container="ci-proxy-test",
        )
    assert excinfo.value.exit_code == 2
    assert "refused" in str(excinfo.value)
    argvs = docker_argvs(record_path)
    assert any(argv[:2] == ["network", "create"] for argv in argvs)
    assert any("--pull=never" in argv for argv in argvs if argv[0] == "create")
    assert any(argv[0] == "rm" for argv in argvs)
    assert read_state(state_path)["networks"] == {}


def test_preflight_gateway_unsupported_without_proxy_is_refused(tmp_path: Path) -> None:
    docker_bin, _, _ = write_fake_docker(tmp_path, gateway_supported=False)
    with pytest.raises(RunnerUnavailableError) as excinfo:
        preflight_strict_isolation(
            config=DockerIsolationConfig(docker_bin=str(docker_bin)),
        )
    assert excinfo.value.exit_code == 2


def test_preflight_gateway_unsupported_probe_failure_to_run_refused(tmp_path: Path) -> None:
    docker_bin, _, _ = write_fake_docker(
        tmp_path,
        gateway_supported=False,
        probe={"rc": 1, "stdout": "", "stderr": "probe crashed\n"},
    )
    with pytest.raises(RunnerUnavailableError) as excinfo:
        preflight_strict_isolation(
            config=DockerIsolationConfig(docker_bin=str(docker_bin)),
            proxy_container="ci-proxy-test",
        )
    assert excinfo.value.exit_code == 2


def test_preflight_gateway_unsupported_probe_success_allows_fallback(
    tmp_path: Path,
) -> None:
    docker_bin, state_path, record_path = write_fake_docker(
        tmp_path,
        gateway_supported=False,
        probe={"rc": 0, "stdout": json.dumps(PASS_PROBE) + "\n", "stderr": ""},
    )
    result = preflight_strict_isolation(
        config=DockerIsolationConfig(docker_bin=str(docker_bin)),
        proxy_container="ci-proxy-test",
    )
    assert result.ok is True
    assert result.method == "fallback_probe"
    assert result.gateway_mode_ipv4_isolated is False
    assert result.probe is not None
    assert result.probe["proxy_reachable"] is True
    argvs = docker_argvs(record_path)
    probe_creates = [
        argv for argv in argvs if argv[:1] == ["create"] and "commandinfer.role=preflight" in argv
    ]
    assert probe_creates
    assert "--pull=never" in probe_creates[0]
    assert "--no-healthcheck" in probe_creates[0]
    assert "--entrypoint" in probe_creates[0]
    assert read_state(state_path)["networks"] == {}


def test_preflight_fallback_probes_other_attempt_network_ip_and_cleans_both(
    tmp_path: Path,
) -> None:
    docker_bin, state_path, record_path = write_fake_docker(
        tmp_path,
        gateway_supported=False,
        probe={"rc": 0, "stdout": json.dumps(PASS_PROBE) + "\n", "stderr": ""},
    )
    state = read_state(state_path)
    state["network_ipam_config"] = [{"Gateway": "fd00::1"}, {"Gateway": "172.20.0.1"}]
    write_state(state_path, state)
    result = preflight_strict_isolation(
        config=DockerIsolationConfig(docker_bin=str(docker_bin)),
        proxy_container="ci-proxy-test",
    )
    assert result.ok is True
    assert result.method == "fallback_probe"
    records = read_records(record_path)
    containers = [entry for entry in records if entry.get("kind") == "fake_container"]
    probe_container = next(entry for entry in containers if entry.get("role") == "preflight")
    listener_container = next(
        entry for entry in containers if entry.get("role") == "preflight-listener"
    )
    assert probe_container["network"] != listener_container["network"]
    assert listener_container["ip"]
    probe_execs = [
        entry["argv"]
        for entry in records
        if entry.get("kind") == "docker"
        and entry["argv"][:2] == ["exec", "-i"]
        and probe_container["name"] in entry["argv"]
        and "python3" in entry["argv"]
    ]
    assert len(probe_execs) == 1
    probe_args = json.loads(probe_execs[0][-1])
    assert probe_args["gateway_ip"] == "172.20.0.1"
    assert (
        probe_args["other_attempt_target"]
        == f"{listener_container['ip']}:{PREFLIGHT_LISTENER_PORT}"
    )
    assert {probe_container["network"], listener_container["network"]} and (
        probe_container["network"] != listener_container["network"]
    )
    argvs = [entry["argv"] for entry in records if entry.get("kind") == "docker"]
    assert len([argv for argv in argvs if argv[:2] == ["network", "create"]]) == 3
    assert len([argv for argv in argvs if argv[:2] == ["network", "rm"]]) == 2
    assert len([argv for argv in argvs if argv[:1] == ["rm"]]) >= 2
    final_state = read_state(state_path)
    assert final_state["networks"] == {}
    assert final_state["containers"] == {}


@pytest.mark.parametrize(
    "probe_payload",
    [
        dict(PASS_PROBE, other_attempt_reachable=True),
        {key: value for key, value in PASS_PROBE.items() if key != "other_attempt_reachable"},
    ],
    ids=["reachable", "missing"],
)
def test_preflight_fallback_rejects_reachable_or_missing_other_attempt_network(
    tmp_path: Path, probe_payload: dict[str, Any]
) -> None:
    docker_bin, state_path, record_path = write_fake_docker(
        tmp_path,
        gateway_supported=False,
        probe={"rc": 0, "stdout": json.dumps(probe_payload) + "\n", "stderr": ""},
    )
    with pytest.raises(RunnerUnavailableError) as excinfo:
        preflight_strict_isolation(
            config=DockerIsolationConfig(docker_bin=str(docker_bin)),
            proxy_container="ci-proxy-test",
        )
    assert excinfo.value.exit_code == 2
    assert "other_attempt_reachable" in str(excinfo.value)
    records = read_records(record_path)
    containers = [entry for entry in records if entry.get("kind") == "fake_container"]
    assert any(entry.get("role") == "preflight-listener" for entry in containers)
    assert len({entry["network"] for entry in containers}) == 2
    argvs = [entry["argv"] for entry in records if entry.get("kind") == "docker"]
    assert len([argv for argv in argvs if argv[:2] == ["network", "create"]]) == 3
    final_state = read_state(state_path)
    assert final_state["networks"] == {}
    assert final_state["containers"] == {}


def test_preflight_listener_exec_failure_is_bounded_by_timeout_and_cleans_up(
    tmp_path: Path,
) -> None:
    docker_bin, state_path, record_path = write_fake_docker(
        tmp_path,
        gateway_supported=False,
        fail={"exec": ["preflight-listener"]},
    )
    started = time.monotonic()
    with pytest.raises(RunnerUnavailableError, match="listener container did not become ready"):
        preflight_strict_isolation(
            config=DockerIsolationConfig(docker_bin=str(docker_bin)),
            proxy_container="ci-proxy-test",
            timeout=1.0,
        )
    assert time.monotonic() - started < 4.0
    state = read_state(state_path)
    assert state["networks"] == {}
    assert state["containers"] == {}
    argvs = docker_argvs(record_path)
    assert any(argv[:2] == ["network", "disconnect"] for argv in argvs)
    assert len([argv for argv in argvs if argv[:1] == ["rm"]]) >= 2


@pytest.mark.parametrize("corruption", ["internal", "gateway_ipv4"])
def test_preflight_ipv6_recreate_rechecks_internal_and_gateway_mode_ipv4(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    corruption: str,
) -> None:
    docker_bin, state_path, record_path = write_fake_docker(tmp_path, network_enable_ipv6=True)
    real_inspect = docker_base._inspect_network
    inspect_calls: list[dict[str, Any]] = []

    def _corrupted_inspect(
        docker_bin_arg: str,
        name: str,
        *,
        env: Any,
        timeout: float,
    ) -> tuple[Any, dict[str, Any] | None]:
        result, data = real_inspect(docker_bin_arg, name, env=env, timeout=timeout)
        if data is not None:
            inspect_calls.append(dict(data))
        if len(inspect_calls) == 2 and data is not None:
            data = dict(data)
            if corruption == "internal":
                data["Internal"] = False
            else:
                options = dict(data.get("Options") or {})
                options.pop("com.docker.network.bridge.gateway_mode_ipv4", None)
                data["Options"] = options
        return result, data

    monkeypatch.setattr(docker_base, "_inspect_network", _corrupted_inspect)
    with pytest.raises(RunnerUnavailableError) as excinfo:
        preflight_strict_isolation(
            config=DockerIsolationConfig(docker_bin=str(docker_bin)),
        )
    assert excinfo.value.exit_code == 2
    expected = "not --internal" if corruption == "internal" else "gateway_mode_ipv4=isolated"
    assert expected in str(excinfo.value)
    assert len(inspect_calls) == 2
    creates = [argv for argv in docker_argvs(record_path) if argv[:2] == ["network", "create"]]
    assert len(creates) == 2
    assert "com.docker.network.bridge.gateway_mode_ipv6=isolated" in creates[1]
    assert read_state(state_path)["networks"] == {}


def test_extra_secret_envs_without_secret_suffix_are_stripped_from_all_docker_children(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OMLX_KEY", "omlx-secret-value")
    monkeypatch.setenv("CUSTOM_ENDPOINT_AUTH", "custom-auth-value")
    extra = ("OMLX_KEY", "CUSTOM_ENDPOINT_AUTH")
    docker_bin, state_path, record_path = write_fake_docker(tmp_path)
    pinned = inspect_and_pin_image(
        "test-image:tag", docker_bin=str(docker_bin), extra_secret_envs=extra
    )
    assert pinned.image_id == DIGEST_A
    preflight = preflight_strict_isolation(
        config=DockerIsolationConfig(docker_bin=str(docker_bin)),
        extra_secret_envs=extra,
    )
    assert preflight.ok is True

    handle = SimpleNamespace(
        network_name="ci-net-session",
        container_name="ci-proxy-session",
        proxy_alias="ci-vllm-proxy",
        proxy_url="http://ci-vllm-proxy:8080/v1",
        stats_mounted=True,
        shutdown_grace_seconds=10.0,
        docker_bin=str(docker_bin),
    )
    captured: dict[str, Any] = {}

    def fake_start(**kwargs: Any) -> Any:
        captured["start"] = dict(kwargs)
        return handle

    def fake_teardown(handle_arg: Any, **kwargs: Any) -> dict[str, Any]:
        captured["teardown"] = (handle_arg, kwargs)
        return {"container_removed": True, "network_removed": True}

    monkeypatch.setattr(vllm_proxy, "start_isolated_proxy", fake_start)
    monkeypatch.setattr(vllm_proxy, "teardown_isolated_proxy", fake_teardown)
    session = DrainProxySession(
        upstream_url="http://127.0.0.1:8000/v1",
        config=DockerIsolationConfig(docker_bin=str(docker_bin)),
    )
    session.add_extra_secret_envs(extra)
    session.start()
    try:
        host_env = captured["start"]["host_env"]
        for name in extra:
            assert name not in host_env
        for value in ("omlx-secret-value", "custom-auth-value"):
            assert value not in host_env.values()
        session.connect_attempt_network("ci-net-session")
        assert session.disconnect_attempt_network("ci-net-session") is True
        assert session.remove_attempt_network("ci-net-session") is True
    finally:
        session.stop()

    state = read_state(state_path)
    ownership = "owner-extra"
    state["networks"]["ci-net-extra"] = {
        "Name": "ci-net-extra",
        "Internal": True,
        "EnableIPv6": False,
        "Options": {},
        "Labels": {"managed_by": "commandinfer", "commandinfer.ownership": ownership},
        "IPAM": {"Config": [{"Gateway": "172.20.0.1"}]},
    }
    state["containers"]["ci-edit-extra"] = {
        "name": "ci-edit-extra",
        "image": DIGEST_A,
        "network": "ci-net-extra",
        "labels": {"managed_by": "commandinfer", "commandinfer.ownership": ownership},
        "mounts": [],
        "env": {},
        "entrypoint": "/bin/sh",
        "role": "edit",
        "ip": "172.20.0.11",
        "running": True,
    }
    write_state(state_path, state)
    assert (
        reclaim_owned_docker_resources(
            {
                "ownership": ownership,
                "edit_container": "ci-edit-extra",
                "network_name": "ci-net-extra",
            },
            docker_bin=str(docker_bin),
            extra_secret_envs=extra,
        )
        is True
    )
    records = docker_records(record_path)
    assert any(entry["argv"][:2] == ["image", "inspect"] for entry in records)
    assert any(entry["argv"][:1] == ["info"] for entry in records)
    assert any(entry["argv"][:2] == ["network", "connect"] for entry in records)
    assert any(entry["argv"][:1] == ["rm"] for entry in records)
    markers = (
        "OMLX_KEY",
        "CUSTOM_ENDPOINT_AUTH",
        "omlx-secret-value",
        "custom-auth-value",
    )
    fallback_bin, _, fallback_record_path = write_fake_docker(
        tmp_path / "fallback",
        gateway_supported=False,
        probe={"rc": 0, "stdout": json.dumps(PASS_PROBE) + "\n", "stderr": ""},
    )
    fallback_result = preflight_strict_isolation(
        config=DockerIsolationConfig(docker_bin=str(fallback_bin)),
        proxy_container="ci-proxy-test",
        extra_secret_envs=extra,
    )
    assert fallback_result.method == "fallback_probe"
    for entry in records + docker_records(fallback_record_path):
        argv_text = " ".join(entry["argv"])
        env_text = "\n".join(f"{key}={value}" for key, value in entry["env"].items())
        for marker in markers:
            assert marker not in argv_text
            assert marker not in env_text


def test_drain_proxy_session_uses_proxy_functions_and_handles_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: dict[str, Any] = {}
    handle = SimpleNamespace(
        network_name="ci-net-test",
        container_name="ci-proxy-test",
        proxy_alias="ci-vllm-proxy",
        proxy_url="http://ci-vllm-proxy:8080/v1",
        stats_mounted=True,
        shutdown_grace_seconds=10.0,
        docker_bin="docker",
    )

    def fake_start(**kwargs: Any) -> Any:
        calls["start"] = dict(kwargs)
        return handle

    def fake_teardown(handle_arg: Any, **kwargs: Any) -> dict[str, Any]:
        calls["teardown"] = {"handle": handle_arg, **kwargs}
        return {"container_removed": True, "network_removed": True}

    monkeypatch.setattr(vllm_proxy, "start_isolated_proxy", fake_start)
    monkeypatch.setattr(vllm_proxy, "teardown_isolated_proxy", fake_teardown)
    session = DrainProxySession(
        upstream_url="http://127.0.0.1:8000/v1",
        api_key="upstream-secret-key",
        drain_id="drain-1",
        config=DockerIsolationConfig(docker_bin="docker"),
        approved_upstream_addrs=["127.0.0.1:8000"],
        allow_local_upstream=True,
    )
    with session as started:
        assert started is session
        start_kwargs = calls["start"]
        assert start_kwargs["mode"] == "queue"
        assert start_kwargs["require_token_auth"] is True
        assert start_kwargs["drain_id"] == "drain-1"
        assert start_kwargs["ctrl_dir"] == session.control_dir
        assert start_kwargs["stats_dir"] == session.stats_dir_actual
        assert start_kwargs["approved_upstream_addrs"] == ["127.0.0.1:8000"]
        assert stat.S_IMODE(os.stat(session.control_dir).st_mode) == 0o700
        assert stat.S_IMODE(os.stat(session.stats_dir_actual).st_mode) == 0o700
        assert "upstream-secret-key" not in json.dumps(
            {k: str(v) for k, v in start_kwargs.items() if k != "api_key"}
        )

        reg = session.register_token(job_id="7", attempt=2, container_ip="172.20.0.11")
        tokens_data = json.loads(session.tokens_file.read_text(encoding="utf-8"))
        assert reg.token in tokens_data["tokens"]
        assert stat.S_IMODE(os.stat(session.tokens_file).st_mode) == 0o600
        assert (
            session.wait_for_generation(
                0,
                token_id=reg.token_id,
                container_ip="172.20.0.11",
                timeout=0.02,
            )
            is False
        )

        stats = make_stats(reg.token_id, container_ip="172.20.0.11")
        stats["loaded_generation"] = reg.generation
        stats["finalized"] = False
        stats["finalized_generation"] = None
        attempt = stats["attempts"][reg.token_id]
        attempt["finalized"] = False
        attempt["finalized_generation"] = None
        attempt["inference_requests"] = None
        attempt["inference_requests_provisional"] = 2
        # The stats.json written after loading the token table is still
        # unfinalized while the agent is running.
        session.stats_file.write_text(json.dumps(stats), encoding="utf-8")
        assert (
            session.wait_for_generation(
                reg.generation,
                token_id=reg.token_id,
                container_ip="172.20.0.11",
                timeout=0.02,
            )
            is True
        )
        assert (
            session.wait_for_generation(
                reg.generation,
                token_id=reg.token_id,
                container_ip="172.20.0.99",
                timeout=0.01,
            )
            is False
        )
        assert (
            session.wait_for_generation(
                reg.generation + 5,
                token_id=reg.token_id,
                container_ip="172.20.0.11",
                timeout=0.01,
            )
            is False
        )

        finalized_stats = make_stats(reg.token_id, container_ip="172.20.0.11")
        finalized_stats["loaded_generation"] = reg.generation
        session.stats_file.write_text(json.dumps(finalized_stats), encoding="utf-8")
        finalized = session.finalize_stats(reg.token_id, reg.generation, timeout=0.02)
        assert finalized is not None
        assert finalized["attempts"][reg.token_id]["inference_requests"] == 2
        generation = session.revoke_token(token=reg.token, token_id=reg.token_id)
        assert generation > reg.generation
        tokens_after = json.loads(session.tokens_file.read_text(encoding="utf-8"))
        assert reg.token not in tokens_after["tokens"]
    assert calls["teardown"]["handle"] is handle


def _started_session(tmp_path: Path) -> DrainProxySession:
    session = DrainProxySession(
        upstream_url="http://127.0.0.1:8000/v1",
        config=DockerIsolationConfig(docker_bin="docker"),
    )
    session._control_dir = tmp_path / "ctrl"  # type: ignore[attr-defined]
    session._stats_dir = tmp_path / "stats"  # type: ignore[attr-defined]
    session._control_dir.mkdir()
    session._stats_dir.mkdir()
    session._started = True  # type: ignore[attr-defined]
    return session


@pytest.mark.parametrize("operation", ["register", "revoke"])
@pytest.mark.parametrize("stale", ["old_content", "truncated", "regressed"])
def test_drain_proxy_session_recovers_from_stale_proxy_read_without_rewriting_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str, stale: str
) -> None:
    session = _started_session(tmp_path)
    tokens_file = session.tokens_file
    reg_a = session.register_token(
        job_id="1", attempt=1, container_ip="172.20.0.11", token_id="1:1"
    )
    regressed = tokens_file.read_bytes()
    reg_b = session.register_token(
        job_id="2", attempt=1, container_ip="172.20.0.12", token_id="2:1"
    )
    old_content = tokens_file.read_bytes()
    controller = vllm_proxy.ProxyAuditController(
        tokens_file=tokens_file,
        stats_dir=session.stats_dir_actual,
        table_poll_seconds=0.02,
    )
    if operation == "register":
        generation = session.register_token(
            job_id="3", attempt=1, container_ip="172.20.0.13", token_id="3:1"
        ).generation
    else:
        generation = session.revoke_token(token=reg_a.token, token_id=reg_a.token_id)
    on_disk = tokens_file.read_bytes()
    replaced = tokens_file.stat()
    content = {
        "old_content": old_content,
        "truncated": on_disk[:20],
        "regressed": regressed,
    }[stale]
    real_read_bytes = Path.read_bytes
    pending = [content]

    def read_bytes(path: Path) -> bytes:
        if path == tokens_file and pending:
            return pending.pop()
        return real_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    controller.refresh_table()
    assert pending == []
    controller.start()
    try:
        if operation == "register":
            assert session.wait_for_generation(
                generation, token_id="3:1", container_ip="172.20.0.13", timeout=2.0
            )
        else:
            finalized = session.finalize_stats(reg_a.token_id, generation, timeout=2.0)
            assert finalized is not None
            assert finalized["attempts"][reg_a.token_id]["finalized_generation"] == generation
            assert finalized["attempts"][reg_b.token_id]["finalized"] is False
    finally:
        controller.stop()
    assert tokens_file.read_bytes() == on_disk
    assert tokens_file.stat().st_ino == replaced.st_ino


def test_drain_proxy_session_missing_stats_returns_none(tmp_path: Path) -> None:
    session = DrainProxySession(
        upstream_url="http://127.0.0.1:8000/v1",
        config=DockerIsolationConfig(docker_bin="docker"),
    )
    session._started = True  # type: ignore[attr-defined]
    session._control_dir = tmp_path / "ctrl"  # type: ignore[attr-defined]
    session._stats_dir = tmp_path / "stats"  # type: ignore[attr-defined]
    session._control_dir.mkdir()
    session._stats_dir.mkdir()
    reg = session.register_token(job_id="1", attempt=1, container_ip="172.20.0.11")
    assert session.finalize_stats(reg.token_id, reg.generation, timeout=0.01) is None
    assert session.revoke_token(token=reg.token, token_id=reg.token_id) >= reg.generation


def test_executor_end_to_end_call_order_patch_extraction_and_secret_hygiene(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    base_sha = init_repo(repo)
    monkeypatch.setenv("RUNPOD_API_KEY", "secret-runpod-value")
    monkeypatch.setenv("HF_TOKEN", "secret-hf-value")
    monkeypatch.setenv("MY_PROVIDER_SECRET", "provider-secret-value")
    monkeypatch.setenv("OMLX_KEY", "omlx-secret-value")
    monkeypatch.setenv("CUSTOM_ENDPOINT_AUTH", "custom-auth-value")

    agent_script = (
        "set -e\n"
        "printf 'changed\\n' > /workspace/README.md\n"
        "mkdir -p /workspace/.pytest_cache /workspace/__pycache__ /workspace/.commandagent\n"
        "printf 'cache\\n' > /workspace/.pytest_cache/cache\n"
        "printf 'cache\\n' > /workspace/__pycache__/committed.pyc\n"
        "printf 'cache\\n' > /workspace/.commandagent/state\n"
        "git -C /workspace -c user.name=T -c user.email=t@example.com "
        "-c core.hooksPath=/dev/null add -A\n"
        "git -C /workspace -c user.name=T -c user.email=t@example.com "
        "-c core.hooksPath=/dev/null commit -q -m auto\n"
        "mkdir -p /workspace/tests\n"
        "printf 'import unittest\\n\\nclass NewTest(unittest.TestCase):\\n"
        "    def test_new(self):\\n        self.assertTrue(True)\\n' "
        "> /workspace/tests/test_new.py\n"
        "mkdir -p /workspace/.mypy_cache\n"
        "printf 'cache\\n' > /workspace/.mypy_cache/untracked\n"
        'printf \'{"event":"stop","stop_reason":"completed"}\\n\' '
        '> "$COMMANDAGENT_EVAL_EVENTS"\n'
        'echo "TOKEN_LEN=${#OPENAI_API_KEY}"\n'
    )
    runner_path = tmp_path / "runner"
    runner_path.mkdir()
    docker_bin, state_path, record_path = write_fake_docker(runner_path)
    session = FakeProxySession(
        record_path,
        stats=make_stats(
            "1:1",
            container_ip="172.20.0.11",
            counts={"inference_requests": 4, "prompt_tokens": 21, "completion_tokens": 13},
        ),
    )
    runtime_updates: list[dict[str, Any]] = []
    config = DockerIsolationConfig(
        docker_bin=str(docker_bin),
        register_timeout_s=0.05,
        stats_timeout_s=0.05,
        cleanup_timeout_s=1.0,
        edit_timeout_s=5.0,
        verify_timeout_s=5.0,
        git_timeout_s=5.0,
    )
    executor = DockerAttemptExecutor(
        session,
        config=config,
        extra_secret_envs=("MY_PROVIDER_SECRET",),
        on_runtime_update=lambda request, update: runtime_updates.append(dict(update)),
    )
    executor.add_extra_secret_envs(("OMLX_KEY", "CUSTOM_ENDPOINT_AUTH"))
    job = make_job(
        repo,
        base_sha,
        verify_cmd="python3 -m unittest discover -s tests -q",
        script=agent_script,
        extra_env={
            "COMMANDAGENT_EVAL_EVENTS": "/out/events.jsonl",
            "ALLOWED_FLAG": "yes",
            "MY_PROVIDER_SECRET": "provider-secret-value",
            "OMLX_KEY": "omlx-secret-value",
            "CUSTOM_ENDPOINT_AUTH": "custom-auth-value",
        },
    )
    paths = resolve_queue_paths(tmp_path / "queue.db")
    attempt = SimpleNamespace(attempt_no=1, job_id=1, drain_id=1)
    runner = LocalRepoRunner(executor=executor)
    outcome = runner.run_attempt(
        SimpleNamespace(job=job, attempt=attempt, paths=paths)  # type: ignore[arg-type]
    )
    assert outcome.result.measured.exit_code == 0
    assert outcome.result.measured.patch_extracted is True
    assert outcome.result.measured.security_passed is True
    assert outcome.result.measured.verify_executed is True
    assert outcome.result.measured.verify_passed is True
    assert outcome.result.measured.verify_exit_code == 0
    assert outcome.result.measured.inference_requests == 4
    assert outcome.prompt_tokens == 21
    assert outcome.completion_tokens == 13
    assert outcome.last_error is None
    assert outcome.patch_path is not None
    patch_bytes = (paths.state_root / outcome.patch_path).read_text(encoding="utf-8")
    assert "README.md" in patch_bytes
    assert "changed" in patch_bytes
    assert "tests/test_new.py" in patch_bytes
    assert ".pytest_cache" not in patch_bytes
    assert "__pycache__" not in patch_bytes
    assert ".commandagent" not in patch_bytes
    assert ".mypy_cache" not in patch_bytes
    assert f"TOKEN_LEN={len(RAW_TOKEN)}" in (
        paths.state_root / "jobs" / "1" / "attempt-1" / "agent.log"
    ).read_text(encoding="utf-8")
    assert list(paths.workspaces_dir.iterdir()) == []

    records = read_records(record_path)
    docker_entries = [entry for entry in records if entry.get("kind") == "docker"]
    argvs = [entry["argv"] for entry in docker_entries]
    edit_create = find_create(records, "edit")
    verify_create = find_create(records, "verify")
    for create in (edit_create, verify_create):
        assert "--pull=never" in create
        assert "--no-healthcheck" in create
        assert "--entrypoint" in create
        assert create[create.index("--entrypoint") + 1] == "/bin/sh"
        assert create[create.index("--memory") + 1] == "4g"
        assert create[create.index("--cpus") + 1] == "2.0"
        assert create[create.index("--pids-limit") + 1] == "256"
        assert "--cap-drop=ALL" in create
        assert "no-new-privileges:true" in create
        assert create[create.index("--sysctl") + 1] == "net.ipv6.conf.all.disable_ipv6=1"
        assert "commandinfer.mode=queue" in create
        assert any(label.startswith("managed_by=commandinfer") for label in create)
        assert any(label.startswith("commandinfer.ownership=") for label in create)
        assert DIGEST_A in create
        assert "test-image:tag" not in create
    assert edit_create[edit_create.index("--network") + 1] != "none"
    assert verify_create[verify_create.index("--network") + 1] == "none"
    assert "-e" not in verify_create
    assert all(RAW_TOKEN not in " ".join(argv) for argv in argvs)

    wait_index = next(
        index
        for index, entry in enumerate(records)
        if entry.get("kind") == "proxy" and entry.get("action") == "wait_for_generation"
    )
    assert records[wait_index]["loaded"] is True
    edit_container_name = edit_create[edit_create.index("--name") + 1]
    agent_exec_indexes = [
        index
        for index, entry in enumerate(records)
        if entry.get("kind") == "docker"
        and entry["argv"][:1] == ["exec"]
        and edit_container_name in entry["argv"]
        and "git" not in entry["argv"]
    ]
    assert agent_exec_indexes
    assert all(index > wait_index for index in agent_exec_indexes)

    network_create_index = next(
        index
        for index, entry in enumerate(records)
        if entry.get("kind") == "docker" and entry["argv"][:2] == ["network", "create"]
    )
    assert network_create_index < wait_index < agent_exec_indexes[0]
    assert any(
        entry.get("kind") == "proxy" and entry["action"] == "connect_attempt_network"
        for entry in records
    )
    assert session.revoked == ["1:1"]
    assert session.finalized == [("1:1", 2)]

    metadata_update = runtime_updates[0]
    assert metadata_update["container_owned"] is True
    metadata = metadata_update["runner_metadata_json"]
    assert metadata["edit_container"] == edit_container_name
    assert metadata["verify_container"] == verify_create[verify_create.index("--name") + 1]
    assert metadata["network_name"]
    assert metadata["ownership"]
    assert metadata["workspaces"]
    assert runtime_updates[1] == {"proxy_token_id": "1:1"}
    assert all(RAW_TOKEN not in json.dumps(update) for update in runtime_updates)

    secret_names = {
        "RUNPOD_API_KEY",
        "HF_TOKEN",
        "MY_PROVIDER_SECRET",
        "OMLX_KEY",
        "CUSTOM_ENDPOINT_AUTH",
    }
    secret_values = {
        "secret-runpod-value",
        "secret-hf-value",
        "provider-secret-value",
        "omlx-secret-value",
        "custom-auth-value",
    }
    for entry in docker_entries:
        argv_text = " ".join(entry["argv"])
        env_text = "\n".join(f"{k}={v}" for k, v in entry["env"].items())
        for name in secret_names:
            assert name not in argv_text
            assert name not in env_text
        for value in secret_values:
            assert value not in argv_text
            assert value not in env_text
        assert RAW_TOKEN not in argv_text
        assert RAW_TOKEN not in env_text
    agent_exec_argvs = [
        entry["argv"]
        for entry in docker_entries
        if entry["argv"][:1] == ["exec"]
        and edit_container_name in entry["argv"]
        and "git" not in entry["argv"]
    ]
    assert agent_exec_argvs
    for argv in agent_exec_argvs:
        for token_name in ("COMMANDINFER_API_KEY", "OPENAI_API_KEY"):
            assert any(
                argv[index] == "-e" and argv[index + 1] == token_name
                for index in range(len(argv) - 1)
            )
        assert RAW_TOKEN not in " ".join(argv)
    # The token is never persisted anywhere under the queue state root.
    for path in paths.state_root.rglob("*"):
        if path.is_file():
            assert RAW_TOKEN not in path.read_text(encoding="utf-8", errors="ignore")
    assert not any("pull" in argv for argv in argvs)
    # Edit container, network and temporary directories were all cleaned up.
    final_state = read_state(state_path)
    assert final_state["containers"] == {}
    assert final_state["networks"] == {}


def test_executor_patch_extraction_failure_is_not_an_empty_patch(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    base_sha = init_repo(repo)
    script = "rm -rf /workspace/.git\n"
    request, paths = make_execution_request(tmp_path, repo, base_sha, script=script)
    executor, session, _, state_path, record_path = make_runner(tmp_path)
    execution = executor.run_agent(request)
    assert execution.exit_code == 0
    with pytest.raises(PatchExtractionError) as excinfo:
        executor.collect_patch(request)
    assert (
        "extraction" in str(excinfo.value) or "verify" in str(excinfo.value) or str(excinfo.value)
    )
    assert read_state(state_path)["containers"] == {}
    assert read_state(state_path)["networks"] == {}
    assert session.revoked == ["1:1"]
    assert list(paths.workspaces_dir.iterdir()) == [request.workspace]


def test_extract_patch_rejects_truncated_untracked_listing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    base_sha = init_repo(repo)
    request, paths = make_execution_request(tmp_path, repo, base_sha, script="true\n")
    executor, _, _, _, _ = make_runner(tmp_path)
    calls: list[list[str]] = []

    def fake_run_in_edit(state: Any, argv: list[str], *, timeout: float, max_stdout: int) -> Any:
        del state, timeout, max_stdout
        calls.append(list(argv))
        if "rev-parse" in argv:
            return SimpleNamespace(
                timed_out=False,
                error=None,
                returncode=0,
                stdout=(base_sha + "\n").encode(),
            )
        if "ls-files" in argv:
            return SimpleNamespace(
                timed_out=False,
                error=None,
                returncode=0,
                stdout=b"new.py\x00",
                truncated=True,
                stderr=b"",
            )
        raise AssertionError(f"unexpected git command after truncated listing: {argv}")

    monkeypatch.setattr(executor, "_run_in_edit", fake_run_in_edit)
    with pytest.raises(PatchExtractionError, match="untracked file listing exceeded"):
        executor._extract_patch_from_container(
            SimpleNamespace(edit_container="ci-edit-truncated"), request
        )
    assert not any("add" in argv for argv in calls)
    assert list(paths.workspaces_dir.iterdir()) == [request.workspace]


def test_executor_delayed_registration_never_execs_and_revokes_cleans_up(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    base_sha = init_repo(repo)
    request, paths = make_execution_request(tmp_path, repo, base_sha, script="echo ran\n")
    executor, session, _, state_path, record_path = make_runner(tmp_path, loaded=False)
    with pytest.raises(RunnerExecutionError, match="generation was not loaded"):
        executor.run_agent(request)
    argvs = docker_argvs(record_path)
    assert not any(argv[:1] == ["exec"] for argv in argvs)
    assert session.revoked == ["1:1"]
    assert session.finalized == [("1:1", 2)]
    assert read_state(state_path)["containers"] == {}
    assert read_state(state_path)["networks"] == {}
    assert session.disconnected
    assert list(paths.workspaces_dir.iterdir()) == [request.workspace]


def test_executor_missing_stats_records_null_counters(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    base_sha = init_repo(repo)
    request, paths = make_execution_request(tmp_path, repo, base_sha, script="echo ok\n")
    executor, session, _, _, record_path = make_runner(tmp_path, stats=None)
    execution = executor.run_agent(request)
    assert execution.exit_code == 0
    assert execution.proxy_token_id == "1:1"
    assert execution.inference_requests is None
    assert execution.prompt_tokens is None
    assert execution.bytes_in is None
    assert execution.audit_counters is not None
    assert all(value is None for value in execution.audit_counters.values())
    assert session.revoked == ["1:1"]
    assert session.finalized == [("1:1", 2)]
    patch = executor.collect_patch(request)
    assert patch == b""


def test_executor_long_stop_reason_yields_valid_truncated_result_json(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    base_sha = init_repo(repo)
    agent_script = (
        "python3 - <<'PY'\n"
        "import json, os\n"
        'with open(os.environ["COMMANDAGENT_EVAL_EVENTS"], "w", encoding="utf-8") as handle:\n'
        '    handle.write(json.dumps({"stop_reason": "x" * 2048}) + "\\n")\n'
        "PY\n"
    )
    job = make_job(
        repo,
        base_sha,
        script=agent_script,
        extra_env={"COMMANDAGENT_EVAL_EVENTS": "/out/events.jsonl"},
    )
    paths = resolve_queue_paths(tmp_path / "queue.db")
    attempt = SimpleNamespace(attempt_no=1, job_id=1, drain_id=1)
    executor, session, _, state_path, _ = make_runner(tmp_path)
    runner = LocalRepoRunner(executor=executor)
    outcome = runner.run_attempt(
        SimpleNamespace(job=job, attempt=attempt, paths=paths)  # type: ignore[arg-type]
    )
    expected = "x" * 1024
    assert outcome.result.stop_reason == expected
    assert len(outcome.result.stop_reason.encode("utf-8")) == 1024
    result_text = (paths.state_root / "jobs" / "1" / "attempt-1" / "result.json").read_text(
        encoding="utf-8"
    )
    parsed = parse_result_json(result_text)
    assert parsed.stop_reason == expected
    assert session.revoked == ["1:1"]
    assert read_state(state_path)["containers"] == {}
    assert read_state(state_path)["networks"] == {}
    assert list(paths.workspaces_dir.iterdir()) == []


def test_read_agent_report_rejects_symlinked_and_hard_linked_events(tmp_path: Path) -> None:
    target = tmp_path / "events-target.jsonl"
    target.write_text('{"stop_reason": "completed"}\n', encoding="utf-8")

    symlink_dir = tmp_path / "symlink-out"
    symlink_dir.mkdir()
    (symlink_dir / "events.jsonl").symlink_to(target)
    assert _read_agent_report(symlink_dir).stop_reason is None

    hardlink_dir = tmp_path / "hardlink-out"
    hardlink_dir.mkdir()
    os.link(target, hardlink_dir / "events.jsonl")
    assert _read_agent_report(hardlink_dir).stop_reason is None

    regular_dir = tmp_path / "regular-out"
    regular_dir.mkdir()
    (regular_dir / "events.jsonl").write_text('{"stop_reason": "completed"}\n', encoding="utf-8")
    assert _read_agent_report(regular_dir).stop_reason == "completed"


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_read_agent_report_fifo_returns_no_stop_reason_without_blocking(tmp_path: Path) -> None:
    out_dir = tmp_path / "fifo-out"
    out_dir.mkdir()
    os.mkfifo(out_dir / "events.jsonl")
    reports: list[Any] = []
    failures: list[BaseException] = []

    def read_report() -> None:
        try:
            reports.append(_read_agent_report(out_dir))
        except BaseException as exc:  # pragma: no cover - diagnostic path
            failures.append(exc)

    reader = threading.Thread(target=read_report, daemon=True)
    reader.start()
    reader.join(timeout=5.0)
    assert not reader.is_alive(), "_read_agent_report blocked on a FIFO events.jsonl"
    assert failures == []
    assert len(reports) == 1
    assert reports[0].stop_reason is None


@pytest.mark.parametrize(
    ("raw_stop_reason", "expected_stop_reason"),
    [
        ("\ud800", "?"),
        ("\ud800" + "x" * 1024, "?" + "x" * 1023),
    ],
)
def test_read_agent_report_replaces_lone_surrogate_in_stop_reason(
    tmp_path: Path, raw_stop_reason: str, expected_stop_reason: str
) -> None:
    out_dir = tmp_path / "surrogate-out"
    out_dir.mkdir()
    (out_dir / "events.jsonl").write_text(
        json.dumps({"stop_reason": raw_stop_reason}) + "\n", encoding="utf-8"
    )
    report = _read_agent_report(out_dir)
    assert report.stop_reason == expected_stop_reason
    encoded = report.stop_reason.encode("utf-8")
    assert len(encoded) <= 1024
    result = build_result(
        report,
        MeasuredOutcome(exit_code=0, patch_extracted=True, patch_bytes=0),
    )
    assert json.loads(result.to_json())["stop_reason"] == expected_stop_reason


def test_executor_verify_start_failure_is_reported(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    base_sha = init_repo(repo)
    agent_script = "printf 'x\\n' >> /workspace/README.md\n"
    request, paths = make_execution_request(
        tmp_path,
        repo,
        base_sha,
        script=agent_script,
        verify_cmd="true",
    )
    executor, session, _, state_path, record_path = make_runner(
        tmp_path, fail={"start": ["verify"]}
    )
    executor.run_agent(request)
    patch = executor.collect_patch(request)
    verify = executor.run_verify(request, patch)
    assert verify.verify_start_failed is True
    assert verify.verify_executed is None
    assert verify.verify_passed is None
    assert verify.verify_exit_code is None
    assert "failed to start verify container" in verify.logs
    assert read_state(state_path)["containers"] == {}
    assert list(paths.workspaces_dir.iterdir()) == [request.workspace]
    assert session.revoked == ["1:1"]


def test_local_repo_runner_verify_start_failure_is_failed_and_cleans_verify_clone(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    base_sha = init_repo(repo)
    job = make_job(
        repo,
        base_sha,
        verify_cmd="true",
        script="printf 'x\\n' >> /workspace/README.md\n",
    )
    paths = resolve_queue_paths(tmp_path / "queue.db")
    attempt = SimpleNamespace(attempt_no=1, job_id=1, drain_id=1)
    executor, session, _, state_path, _ = make_runner(tmp_path, fail={"start": ["verify"]})
    runner = LocalRepoRunner(executor=executor)
    outcome = runner.run_attempt(
        SimpleNamespace(job=job, attempt=attempt, paths=paths)  # type: ignore[arg-type]
    )
    measured = outcome.result.measured
    assert measured.verify_start_failed is True
    assert measured.verify_executed is None
    assert measured.verify_passed is None
    assert outcome.last_error == "independent verify failed to start"
    assert list(paths.workspaces_dir.iterdir()) == []
    assert read_state(state_path)["containers"] == {}
    assert session.revoked == ["1:1"]


def test_executor_verify_cleanup_failure_still_removes_temp_clone(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    base_sha = init_repo(repo)
    job = make_job(
        repo,
        base_sha,
        verify_cmd="true",
        script="printf 'x\\n' >> /workspace/README.md\n",
    )
    request, paths = make_execution_request(tmp_path, repo, base_sha, job=job, verify_cmd="true")
    executor, session, _, state_path, _ = make_runner(tmp_path, fail={"rm": ["verify"]})
    executor.run_agent(request)
    patch = executor.collect_patch(request)
    verify = executor.run_verify(request, patch)
    assert verify.verify_executed is True
    assert verify.verify_passed is True
    assert list(paths.workspaces_dir.iterdir()) == [request.workspace]
    assert "verify" in json.dumps(read_state(state_path)["containers"])


def test_executor_image_tag_change_refused_before_container(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    base_sha = init_repo(repo)
    job = make_job(repo, base_sha, image_digest=DIGEST_A)
    request, paths = make_execution_request(tmp_path, repo, base_sha, job=job)
    docker_bin, state_path, record_path = write_fake_docker(tmp_path)
    state = read_state(state_path)
    state["images"]["test-image:tag"]["Id"] = DIGEST_B
    write_state(state_path, state)
    session = FakeProxySession(record_path)
    executor = DockerAttemptExecutor(
        session,
        config=DockerIsolationConfig(
            docker_bin=str(docker_bin),
            register_timeout_s=0.05,
            stats_timeout_s=0.05,
            cleanup_timeout_s=1.0,
            git_timeout_s=5.0,
        ),
    )
    with pytest.raises(RunnerUnavailableError) as excinfo:
        executor.run_agent(request)
    assert excinfo.value.exit_code == 2
    assert all(argv[:1] == ["image"] for argv in docker_argvs(record_path))
    assert read_state(state_path)["containers"] == {}
    assert list(paths.workspaces_dir.iterdir()) == [request.workspace]


def test_executor_partial_cleanup_failure_continues(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    base_sha = init_repo(repo)
    request, paths = make_execution_request(
        tmp_path,
        repo,
        base_sha,
        script="printf 'x\\n' >> /workspace/README.md\n",
    )
    executor, session, _, state_path, record_path = make_runner(
        tmp_path, fail={"rm": ["edit"], "network_disconnect": True}
    )
    execution = executor.run_agent(request)
    assert execution.exit_code == 0
    patch = executor.collect_patch(request)
    assert b"README.md" in patch
    argvs = docker_argvs(record_path)
    assert session.disconnected
    assert any(
        entry.get("kind") == "proxy" and entry.get("action") == "disconnect_attempt_network"
        for entry in read_records(record_path)
    )
    assert any(argv[:2] == ["network", "rm"] for argv in argvs)
    assert session.revoked == ["1:1"]
    assert list(paths.workspaces_dir.iterdir()) == [request.workspace]
    # The edit container removal failed, so it is left for reconcile.
    assert (
        "edit" in json.dumps(read_state(state_path)["containers"]).lower()
        or read_state(state_path)["containers"]
    )


def test_executor_independent_verify_fails_for_dependency_outside_patch(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    base_sha = init_repo(repo, extra_files={".gitignore": "local_helper.py\n"})
    agent_script = (
        "set -e\n"
        "printf 'VALUE = 41\\n' > /workspace/local_helper.py\n"
        "printf 'import unittest\\n\\nimport local_helper\\n\\n"
        "class NewTest(unittest.TestCase):\\n"
        "    def test_new(self):\\n"
        "        self.assertEqual(local_helper.VALUE + 1, 42)\\n' "
        "> /workspace/tests/test_new.py\n"
    )
    job = make_job(
        repo,
        base_sha,
        verify_cmd="python3 -m unittest discover -s tests -q",
        script=agent_script,
    )
    paths = resolve_queue_paths(tmp_path / "queue.db")
    attempt = SimpleNamespace(attempt_no=1, job_id=1, drain_id=1)
    executor, session, _, _, record_path = make_runner(tmp_path)
    runner = LocalRepoRunner(executor=executor)
    outcome = runner.run_attempt(
        SimpleNamespace(job=job, attempt=attempt, paths=paths)  # type: ignore[arg-type]
    )
    assert outcome.patch_path is not None
    patch_text = (paths.state_root / outcome.patch_path).read_text(encoding="utf-8")
    assert "tests/test_new.py" in patch_text
    assert "local_helper.py" not in patch_text
    assert outcome.result.measured.verify_executed is True
    assert outcome.result.measured.verify_passed is False
    assert outcome.result.measured.verify_exit_code not in (0, None)
    verify_log = (paths.state_root / "jobs" / "1" / "attempt-1" / "verify.log").read_text(
        encoding="utf-8"
    )
    assert "local_helper" in verify_log
    assert list(paths.workspaces_dir.iterdir()) == []
    assert session.revoked == ["1:1"]


def test_reclaim_removes_verify_root_recorded_at_run_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    base_sha = init_repo(repo)
    request, paths = make_execution_request(
        tmp_path,
        repo,
        base_sha,
        script="printf 'x\\n' >> /workspace/README.md\n",
        verify_cmd="true",
    )
    executor, session, _, state_path, _ = make_runner(tmp_path)
    runtime_updates: list[dict[str, Any]] = []
    executor._on_runtime_update = lambda _request, update: runtime_updates.append(dict(update))
    execution = executor.run_agent(request)
    assert execution.exit_code == 0
    metadata = runtime_updates[0]["runner_metadata_json"]
    patch = executor.collect_patch(request)
    assert patch
    monkeypatch.setattr(executor, "_cleanup_verify", lambda *_args, **_kwargs: None)
    verify = executor.run_verify(request, patch)
    assert verify.verify_executed is True
    leftovers = [path for path in paths.workspaces_dir.iterdir() if path != request.workspace]
    assert len(leftovers) == 1
    verify_root = leftovers[0]
    assert str(verify_root.resolve()) in metadata["workspaces"]
    assert (
        reclaim_owned_docker_resources(
            metadata,
            docker_bin=str(executor.config.docker_bin),
            workspaces_dir=paths.workspaces_dir,
            cleanup_timeout_s=1.0,
        )
        is True
    )
    assert not verify_root.exists()
    assert list(paths.workspaces_dir.iterdir()) == []
    assert session.revoked == ["1:1"]
    assert read_state(state_path)["containers"] == {}


def test_reclaim_owned_docker_resources_matches_labels_and_continues(tmp_path: Path) -> None:
    docker_bin, state_path, record_path = write_fake_docker(tmp_path)
    workspaces_dir = tmp_path / "workspaces"
    workspaces_dir.mkdir()
    edit_ws = workspaces_dir / "1-a1"
    temp_ws = workspaces_dir / "1-a1-out"
    edit_ws.mkdir()
    temp_ws.mkdir()
    (temp_ws / "file").write_text("x", encoding="utf-8")
    ownership = "owner-1"
    state = read_state(state_path)
    state["networks"]["ci-net-1"] = {
        "Name": "ci-net-1",
        "Internal": True,
        "EnableIPv6": False,
        "Options": {"com.docker.network.bridge.gateway_mode_ipv4": "isolated"},
        "Labels": {"managed_by": "commandinfer", "commandinfer.ownership": ownership},
        "IPAM": {"Config": [{"Gateway": "172.20.0.1"}]},
    }
    state["containers"]["ci-edit-1"] = {
        "name": "ci-edit-1",
        "image": DIGEST_A,
        "network": "ci-net-1",
        "labels": {"managed_by": "commandinfer", "commandinfer.ownership": ownership},
        "mounts": [],
        "env": {},
        "entrypoint": "/bin/sh",
        "role": "edit",
        "ip": "172.20.0.11",
        "running": True,
    }
    state["containers"]["foreign"] = {
        "name": "foreign",
        "image": DIGEST_A,
        "network": "ci-net-1",
        "labels": {"managed_by": "commandinfer", "commandinfer.ownership": "other-owner"},
        "mounts": [],
        "env": {},
        "entrypoint": "/bin/sh",
        "role": "edit",
        "ip": "172.20.0.12",
        "running": True,
    }
    write_state(state_path, state)
    metadata = {
        "ownership": ownership,
        "edit_container": "ci-edit-1",
        "verify_container": "ci-verify-1",
        "network_name": "ci-net-1",
        "workspaces": [str(edit_ws), str(temp_ws), str(tmp_path / "outside")],
    }
    assert (
        reclaim_owned_docker_resources(
            metadata,
            docker_bin=str(docker_bin),
            workspaces_dir=workspaces_dir,
            cleanup_timeout_s=1.0,
        )
        is True
    )
    after = read_state(state_path)
    assert "ci-edit-1" not in after["containers"]
    assert "foreign" in after["containers"]
    assert "ci-net-1" not in after["networks"]
    assert not edit_ws.exists()
    assert not temp_ws.exists()
    argvs = docker_argvs(record_path)
    assert any(argv[0] == "rm" for argv in argvs)

    # Partial failure: continues to remove directories and returns False.
    workspaces_dir2 = tmp_path / "workspaces-2"
    workspaces_dir2.mkdir()
    ws2 = workspaces_dir2 / "1-a2"
    ws2.mkdir()
    state = read_state(state_path)
    state["networks"]["ci-net-2"] = {
        "Name": "ci-net-2",
        "Internal": True,
        "EnableIPv6": False,
        "Options": {},
        "Labels": {"managed_by": "commandinfer", "commandinfer.ownership": "owner-2"},
        "IPAM": {},
    }
    state["containers"]["ci-edit-2"] = {
        "name": "ci-edit-2",
        "image": DIGEST_A,
        "network": "ci-net-2",
        "labels": {"managed_by": "commandinfer", "commandinfer.ownership": "owner-2"},
        "mounts": [],
        "env": {},
        "entrypoint": "/bin/sh",
        "role": "edit",
        "ip": "172.20.0.13",
        "running": True,
    }
    state["fail"] = {"rm": ["ci-edit-2"], "network_rm": True}
    write_state(state_path, state)
    assert (
        reclaim_owned_docker_resources(
            {
                "ownership": "owner-2",
                "edit_container": "ci-edit-2",
                "network_name": "ci-net-2",
                "workspaces": [str(ws2)],
            },
            docker_bin=str(docker_bin),
            workspaces_dir=workspaces_dir2,
            cleanup_timeout_s=1.0,
        )
        is False
    )
    assert not ws2.exists()
    assert "ci-edit-2" in read_state(state_path)["containers"]
    # Ownership mismatch never deletes anything.
    assert (
        reclaim_owned_docker_resources(
            {"ownership": "wrong-owner", "edit_container": "ci-edit-2", "network_name": "ci-net-2"},
            docker_bin=str(docker_bin),
            workspaces_dir=workspaces_dir2,
        )
        is True
    )
    assert "ci-edit-2" in read_state(state_path)["containers"]


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Error response from daemon: network ci-net-1 not found\n", True),
        ("Error response from daemon: No such network: ci-net-1\n", True),
        ('Error response from daemon: context "other" not found\n', False),
        (
            "Cannot connect to the Docker daemon at unix:///var/run/docker.sock. "
            "Is the docker daemon running?\n",
            False,
        ),
        ("Error response from daemon: network other-net not found\n", False),
    ],
)
def test_reclaim_treats_only_the_own_network_not_found_as_gone(
    monkeypatch: pytest.MonkeyPatch, message: str, expected: bool
) -> None:
    calls: list[list[str]] = []

    def run(args: Any, *, env: Any, timeout: Any) -> Any:
        del env, timeout
        calls.append(list(args))
        return docker_base._DockerResult(1, "", message)

    monkeypatch.setattr(docker_base, "_run_docker_text", run)
    assert (
        reclaim_owned_docker_resources(
            {"ownership": "owner-1", "network_name": "ci-net-1"},
            docker_bin="docker",
            cleanup_timeout_s=1.0,
        )
        is expected
    )
    assert calls[0][:3] == ["docker", "network", "inspect"]


def test_executor_network_ipv6_requires_gateway_isolated_or_fails(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    base_sha = init_repo(repo)
    request, paths = make_execution_request(
        tmp_path,
        repo,
        base_sha,
        script="printf 'x\\n' >> /workspace/README.md\n",
    )
    docker_bin, state_path, record_path = write_fake_docker(tmp_path, network_enable_ipv6=True)
    session = FakeProxySession(record_path)
    executor = DockerAttemptExecutor(
        session,
        config=DockerIsolationConfig(
            docker_bin=str(docker_bin),
            register_timeout_s=0.05,
            stats_timeout_s=0.05,
            cleanup_timeout_s=1.0,
            git_timeout_s=5.0,
        ),
    )
    execution = executor.run_agent(request)
    assert execution.exit_code == 0
    argvs = docker_argvs(record_path)
    creates = [argv for argv in argvs if argv[:2] == ["network", "create"]]
    assert any("com.docker.network.bridge.gateway_mode_ipv6=isolated" in argv for argv in creates)
    executor.collect_patch(request)
    assert list(paths.workspaces_dir.iterdir()) == [request.workspace]

    # If the IPv6 gateway option is unsupported, fail closed before a container exists.
    repo2 = tmp_path / "repo2"
    base_sha2 = init_repo(repo2)
    request2, paths2 = make_execution_request(
        tmp_path / "case2",
        repo2,
        base_sha2,
        script="true\n",
    )
    docker_bin2, state_path2, record_path2 = write_fake_docker(
        tmp_path / "docker2",
        network_enable_ipv6=True,
    )
    state = read_state(state_path2)
    state["gateway_v6_supported"] = False
    write_state(state_path2, state)
    session2 = FakeProxySession(record_path2)
    executor2 = DockerAttemptExecutor(
        session2,
        config=DockerIsolationConfig(
            docker_bin=str(docker_bin2),
            register_timeout_s=0.05,
            stats_timeout_s=0.05,
            cleanup_timeout_s=1.0,
            git_timeout_s=5.0,
        ),
    )
    with pytest.raises(RunnerUnavailableError):
        executor2.run_agent(request2)
    argvs2 = docker_argvs(record_path2)
    assert not any(argv[0] == "create" for argv in argvs2)
    assert read_state(state_path2)["containers"] == {}
    assert list(paths2.workspaces_dir.iterdir()) == [request2.workspace]


def _make_parallel_execution_request(
    tmp_path: Path,
    repo: Path,
    base_sha: str,
    *,
    job_id: int,
) -> ExecutionRequest:
    request, _paths = make_execution_request(
        tmp_path / f"case-{job_id}",
        repo,
        base_sha,
        script="printf 'parallel\\n' >> /workspace/README.md\n",
    )
    request.job.id = job_id  # type: ignore[attr-defined]
    request.attempt.job_id = job_id  # type: ignore[attr-defined]
    return request


def test_executor_serializes_parallel_token_registration_and_generation_wait(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    base_sha = init_repo(repo)
    docker_bin, state_path, record_path = write_fake_docker(tmp_path)

    class OverlapTrackingSession(FakeProxySession):
        def __init__(self, path: Path) -> None:
            super().__init__(path, loaded=True)
            self.tracking_lock = threading.Lock()
            self.active = 0
            self.max_active = 0
            self.latest_registered_generation = 0

        def register_token(self, **kwargs: Any) -> Any:
            with self.tracking_lock:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            time.sleep(0.1)
            try:
                with self.tracking_lock:
                    reg = super().register_token(**kwargs)
                    self.latest_registered_generation = reg.generation
                    return reg
            except BaseException:
                with self.tracking_lock:
                    self.active -= 1
                raise

        def wait_for_generation(
            self,
            generation: int,
            *args: Any,
            **kwargs: Any,
        ) -> bool:
            time.sleep(0.1)
            try:
                with self.tracking_lock:
                    overtaken = generation != self.latest_registered_generation
                if overtaken:
                    return False
                return super().wait_for_generation(generation, *args, **kwargs)
            finally:
                with self.tracking_lock:
                    self.active -= 1

    session = OverlapTrackingSession(record_path)
    executor = DockerAttemptExecutor(
        session,
        config=DockerIsolationConfig(
            docker_bin=str(docker_bin),
            register_timeout_s=1.0,
            stats_timeout_s=0.5,
            cleanup_timeout_s=1.0,
            edit_timeout_s=5.0,
            verify_timeout_s=5.0,
            git_timeout_s=5.0,
        ),
    )
    requests = [
        _make_parallel_execution_request(tmp_path, repo, base_sha, job_id=job_id)
        for job_id in (101, 102)
    ]
    results: dict[int, AgentExecution] = {}
    errors: list[BaseException] = []
    barrier = threading.Barrier(2)

    def worker(request: ExecutionRequest) -> None:
        barrier.wait()
        try:
            results[request.job.id] = executor.run_agent(request)
        except BaseException as exc:  # pragma: no cover - diagnostic path
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(request,)) for request in requests]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not errors, errors
    assert set(results) == {101, 102}
    assert results[101].proxy_token_id == "101:1"
    assert results[102].proxy_token_id == "102:1"
    assert session.max_active == 1
    for request in requests:
        executor.collect_patch(request)
    state = read_state(state_path)
    assert state["containers"] == {}
    assert state["networks"] == {}


def test_executor_pre_exec_container_failure_cleans_container_network_and_temp_dirs(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    base_sha = init_repo(repo)
    request, paths = make_execution_request(
        tmp_path,
        repo,
        base_sha,
        script="echo should-not-run\n",
    )
    executor, session, _, state_path, record_path = make_runner(tmp_path)
    original_create = executor._create_idle_container  # type: ignore[attr-defined]

    def create_then_fail(*args: Any, **kwargs: Any) -> bool:
        assert original_create(*args, **kwargs) is True
        return False

    executor._create_idle_container = create_then_fail  # type: ignore[method-assign]
    with pytest.raises(RunnerExecutionError, match="failed to create edit container"):
        executor.run_agent(request)
    argvs = docker_argvs(record_path)
    assert not any(argv[:1] == ["exec"] for argv in argvs)
    state = read_state(state_path)
    assert state["containers"] == {}
    assert state["networks"] == {}
    assert session.registered == []
    assert list(paths.workspaces_dir.iterdir()) == [request.workspace]


def test_executor_pre_exec_network_failure_cleans_created_network_and_temp_dirs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from commandinfer.runners import docker_base as docker_base_module

    repo = tmp_path / "repo"
    base_sha = init_repo(repo)
    request, paths = make_execution_request(
        tmp_path,
        repo,
        base_sha,
        script="echo should-not-run\n",
    )
    executor, session, _, state_path, record_path = make_runner(tmp_path)
    original_create_network = docker_base_module._create_verified_internal_network

    def create_then_raise(*args: Any, **kwargs: Any) -> Any:
        original_create_network(*args, **kwargs)
        raise docker_base_module.RunnerExecutionError("simulated late network failure")

    monkeypatch.setattr(
        docker_base_module,
        "_create_verified_internal_network",
        create_then_raise,
    )
    with pytest.raises(RunnerUnavailableError):
        executor.run_agent(request)
    argvs = docker_argvs(record_path)
    assert not any(argv[:1] == ["create"] for argv in argvs)
    state = read_state(state_path)
    assert state["containers"] == {}
    assert state["networks"] == {}
    assert session.registered == []
    assert list(paths.workspaces_dir.iterdir()) == [request.workspace]


def test_executor_retries_stats_finalization_before_recording_null_counters(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    base_sha = init_repo(repo)
    request, _paths = make_execution_request(tmp_path, repo, base_sha, script="echo ok\n")
    docker_bin, _state_path, record_path = write_fake_docker(tmp_path)

    class FirstReadUnfinalizedSession(FakeProxySession):
        def __init__(self, path: Path) -> None:
            super().__init__(path, loaded=True)
            self.finalize_calls = 0
            self.finalize_lock = threading.Lock()

        def finalize_stats(
            self,
            token_id: str,
            expected_generation: int | None,
            *,
            timeout: float | None = None,
        ) -> dict[str, Any] | None:
            with self.finalize_lock:
                self.finalize_calls += 1
                first = self.finalize_calls == 1
            if first:
                unfinalized = make_stats(token_id)
                unfinalized["finalized"] = False
                unfinalized["finalized_generation"] = None
                attempt = unfinalized["attempts"][token_id]
                attempt["finalized"] = False
                attempt["finalized_generation"] = None
                attempt["inference_requests"] = None
                return unfinalized
            return super().finalize_stats(
                token_id,
                expected_generation,
                timeout=timeout,
            )

    session = FirstReadUnfinalizedSession(record_path)
    executor = DockerAttemptExecutor(
        session,
        config=DockerIsolationConfig(
            docker_bin=str(docker_bin),
            register_timeout_s=1.0,
            stats_timeout_s=0.5,
            cleanup_timeout_s=1.0,
            edit_timeout_s=5.0,
            verify_timeout_s=5.0,
            git_timeout_s=5.0,
        ),
    )
    execution = executor.run_agent(request)
    assert session.finalize_calls >= 2
    assert execution.inference_requests == 2
    assert execution.allowed_requests == 3
    assert execution.rejected_403 == 1
    assert execution.prompt_tokens == 11
    assert execution.completion_tokens == 7
    assert execution.bytes_in == 100
    assert execution.bytes_out == 200
    executor.collect_patch(request)


def test_executor_pre_exec_failure_cleans_up_even_when_revoke_raises_base_exception(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    base_sha = init_repo(repo)
    request, paths = make_execution_request(
        tmp_path,
        repo,
        base_sha,
        script="echo should-not-run\n",
    )
    executor, session, _, state_path, record_path = make_runner(tmp_path, loaded=False)

    def raise_base_exception(**kwargs: Any) -> int:
        del kwargs
        raise KeyboardInterrupt

    session.revoke_token = raise_base_exception  # type: ignore[method-assign]
    with pytest.raises(RunnerExecutionError, match="generation was not loaded"):
        executor.run_agent(request)
    argvs = docker_argvs(record_path)
    assert not any(argv[:1] == ["exec"] for argv in argvs)
    state = read_state(state_path)
    assert state["containers"] == {}
    assert state["networks"] == {}
    assert list(paths.workspaces_dir.iterdir()) == [request.workspace]


def test_executor_revoke_waits_for_a_registration_that_is_being_loaded(tmp_path: Path) -> None:
    executor, session, _, _, _ = make_runner(tmp_path, stats=None)
    finalize_timeouts: list[float | None] = []
    original_finalize = session.finalize_stats

    def finalize(token_id: str, generation: int | None, *, timeout: float | None = None) -> Any:
        assert not executor._proxy_token_lock.locked()  # the long wait stays outside
        finalize_timeouts.append(timeout)
        return original_finalize(token_id, generation, timeout=timeout)

    session.finalize_stats = finalize  # type: ignore[method-assign]
    reg = SimpleNamespace(token=RAW_TOKEN, token_id="1:1")
    thread = threading.Thread(target=executor._revoke_and_finalize, args=(reg,))
    with executor._proxy_token_lock:
        thread.start()
        time.sleep(0.1)  # longer than stats_timeout_s
        assert session.revoked == []
    thread.join(timeout=10)
    assert not thread.is_alive()
    assert session.revoked == ["1:1"]
    # Waiting for the lock did not use up the stats timeout.
    assert finalize_timeouts[0] is not None and finalize_timeouts[0] > 0.02


def test_executor_extends_stats_wait_once_when_first_finalize_returns_none(
    tmp_path: Path,
) -> None:
    executor, session, _, _, _ = make_runner(tmp_path)
    session.stats_file = tmp_path / "stats.json"  # type: ignore[attr-defined]
    timeouts: list[float] = []

    def finalize(token_id: str, generation: int | None, *, timeout: float) -> Any:
        assert generation == 1
        timeouts.append(timeout)
        if len(timeouts) == 1:
            time.sleep(timeout)
            return None
        return make_stats(token_id)

    session.finalize_stats = finalize  # type: ignore[method-assign,assignment]
    counters = executor._revoke_and_finalize(SimpleNamespace(token=RAW_TOKEN, token_id="1:1"))
    assert counters["inference_requests"] == 2
    assert counters["allowed_requests"] == 3
    assert len(timeouts) == 2
    assert timeouts[0] <= 0.05 < timeouts[1] <= 1.0
    assert session.revoked == ["1:1"]


def test_cleanup_attempt_releases_the_edit_environment_under_the_lock(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    base_sha = init_repo(repo)
    request, paths = make_execution_request(tmp_path, repo, base_sha)
    executor, _, _, state_path, _ = make_runner(tmp_path)
    executor.run_agent(request)
    assert read_state(state_path)["containers"] != {}
    thread = threading.Thread(target=executor.cleanup_attempt, args=(request,))
    with executor._lock:
        thread.start()
        thread.join(timeout=0.1)
        assert thread.is_alive()
        assert set(executor._states) == {(1, 1)}
    thread.join(timeout=10)
    assert executor._states == {}
    assert executor._attempt_info == {}
    assert read_state(state_path)["containers"] == {}
    assert read_state(state_path)["networks"] == {}
    assert list(paths.workspaces_dir.iterdir()) == [request.workspace]
    executor.cleanup_attempt(request)


ROOTFUL_LINUX_INFO = {
    "OperatingSystem": "Ubuntu 24.04.1 LTS",
    "SecurityOptions": ["name=apparmor", "name=seccomp,profile=builtin", "name=cgroupns"],
    "DockerRootDir": "/var/lib/docker",
}


@pytest.fixture(scope="module")
def repo_template(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    repo = tmp_path_factory.mktemp("repo-template") / "repo"
    return repo, init_repo(repo)


def _create_argvs_with_info(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    info: Any,
    *,
    platform: str = "linux",
    euid: int = 1000,
    template: tuple[Path, str] | None = None,
) -> tuple[list[str], list[str], list[list[str]], Path]:
    repo = tmp_path / "repo"
    if template is None:
        base_sha = init_repo(repo)
    else:
        template_repo, base_sha = template
        shutil.copytree(template_repo, repo)
    request, _ = make_execution_request(tmp_path, repo, base_sha, verify_cmd="true")
    executor, _, _, state_path, record_path = make_runner(tmp_path)
    state = read_state(state_path)
    state["info"] = info
    write_state(state_path, state)
    monkeypatch.setattr(docker_base, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(docker_base.os, "geteuid", lambda: euid)
    executor.run_agent(request)
    patch = executor.collect_patch(request)
    assert executor.run_verify(request, patch).verify_passed is True
    records = docker_records(record_path)
    argvs = [entry["argv"] for entry in records]
    return find_create(records, "edit"), find_create(records, "verify"), argvs, request.workspace


@pytest.mark.skipif(os.geteuid() == 0, reason="needs a workspace owned by a non-root user")
def test_rootful_linux_docker_containers_run_as_the_workspace_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    edit, verify, argvs, workspace = _create_argvs_with_info(
        tmp_path, monkeypatch, ROOTFUL_LINUX_INFO
    )
    owner = os.stat(workspace)
    for argv in (edit, verify):
        assert argv[argv.index("--user") + 1] == f"{owner.st_uid}:{owner.st_gid}"
        env = [argv[index + 1] for index, item in enumerate(argv) if item == "-e"]
        assert env == ["HOME=/tmp", "USER=commandinfer", "LOGNAME=commandinfer"]
        assert argv.index("--user") < argv.index(DIGEST_A)
        assert "--cap-drop=ALL" in argv
        assert "no-new-privileges:true" in argv
    # docker info is read once, and only after the image was pinned.
    info_calls = [index for index, argv in enumerate(argvs) if argv[:1] == ["info"]]
    assert len(info_calls) == 1
    assert argvs[0][:2] == ["image", "inspect"]


@pytest.mark.parametrize(
    ("info", "platform", "euid"),
    [
        (ROOTFUL_LINUX_INFO, "darwin", 1000),
        (ROOTFUL_LINUX_INFO, "linux", 0),
        ({**ROOTFUL_LINUX_INFO, "OperatingSystem": "Docker Desktop"}, "linux", 1000),
        ({**ROOTFUL_LINUX_INFO, "SecurityOptions": ["name=rootless"]}, "linux", 1000),
        ({**ROOTFUL_LINUX_INFO, "SecurityOptions": ["name=userns"]}, "linux", 1000),
        ({**ROOTFUL_LINUX_INFO, "SecurityOptions": None}, "linux", 1000),
        ({"OperatingSystem": "Ubuntu"}, "linux", 1000),
        ({"SecurityOptions": []}, "linux", 1000),
        ({"host": {"security": {"rootless": False}}, "store": {}}, "linux", 1000),
        (
            {**ROOTFUL_LINUX_INFO, "DockerRootDir": "/var/lib/containers/storage"},
            "linux",
            1000,
        ),
        ([], "linux", 1000),
    ],
    ids=[
        "macos",
        "root-host",
        "docker-desktop",
        "rootless",
        "userns-remap",
        "null-security-options",
        "no-security-options",
        "no-operating-system",
        "podman-info",
        "podman-api",
        "not-an-object",
    ],
)
def test_other_docker_hosts_keep_the_create_arguments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    info: Any,
    platform: str,
    euid: int,
    repo_template: tuple[Path, str],
) -> None:
    edit, verify, argvs, _ = _create_argvs_with_info(
        tmp_path, monkeypatch, info, platform=platform, euid=euid, template=repo_template
    )
    for argv in (edit, verify):
        assert "--user" not in argv
        assert "-e" not in argv
    if platform != "linux" or euid == 0:
        assert not any(argv[:1] == ["info"] for argv in argvs)


def test_unavailable_docker_info_keeps_the_default_user(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor, _, _, state_path, _ = make_runner(tmp_path)
    state = read_state(state_path)
    state["info"] = ROOTFUL_LINUX_INFO
    state["daemon_up"] = False
    write_state(state_path, state)
    monkeypatch.setattr(docker_base, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(docker_base.os, "geteuid", lambda: 1000)
    assert executor._container_user(tmp_path) is None


def test_explicit_secret_name_with_reserved_prefix_is_stripped_from_docker_children() -> None:
    env = docker_base._safe_child_env(
        ("COMMANDINFER_UPSTREAM_AUTH",),
        base_env={"COMMANDINFER_UPSTREAM_AUTH": "value", "COMMANDINFER_OTHER": "kept"},
    )
    assert env == {"COMMANDINFER_OTHER": "kept"}


def test_e2e_home_isolation_keeps_the_docker_cli_configuration(tmp_path: Path) -> None:
    from conftest import isolate_home

    home = tmp_path / "real-home"
    isolated = tmp_path / "isolated"
    for enabled, preset, expected in (
        ("1", None, str(home / ".docker")),
        ("1", "/custom/docker", "/custom/docker"),
        (None, None, None),
    ):
        with pytest.MonkeyPatch.context() as patch:
            patch.setenv("HOME", str(home))
            for name, value in (
                ("COMMANDINFER_RUN_DOCKER_E2E", enabled),
                ("DOCKER_CONFIG", preset),
            ):
                if value is None:
                    patch.delenv(name, raising=False)
                else:
                    patch.setenv(name, value)
            isolate_home(patch, isolated)
            assert os.environ["HOME"] == str(isolated)
            assert os.environ.get("DOCKER_CONFIG") == expected


def test_request_stop_cuts_a_running_agent_and_cleans_up(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    base_sha = init_repo(repo)
    started = tmp_path / "started"
    os.mkfifo(started)
    request, paths = make_execution_request(
        tmp_path, repo, base_sha, script=f"echo run > {started}\nexec sleep 60\n"
    )
    request = replace(request, timeout_seconds=60)  # only request_stop() ends it in time
    executor, session, _, state_path, record_path = make_runner(tmp_path)
    errors: list[BaseException] = []

    def run() -> None:
        try:
            executor.run_agent(request)
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    assert started.read_text() == "run\n"  # blocks until the agent runs
    with executor._proxy_token_lock:
        executor.request_stop()  # returns although the token lock is taken
        assert session.revoked == []
    thread.join(timeout=20)
    assert not thread.is_alive()
    assert [type(exc) for exc in errors] == [docker_base.AttemptInterruptedError]
    assert session.revoked == ["1:1"]  # once, although both sides revoke
    assert session.finalized == []
    state = read_state(state_path)
    assert (state["containers"], state["networks"]) == ({}, {})
    assert list(paths.workspaces_dir.iterdir()) == [request.workspace]

    creates = len(create_argv(read_records(record_path), "edit"))
    with pytest.raises(docker_base.AttemptInterruptedError):
        executor.run_agent(request)
    assert len(create_argv(read_records(record_path), "edit")) == creates


def test_an_interrupted_stage_is_not_reported_as_a_finished_result(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    base_sha = init_repo(repo)
    request, _ = make_execution_request(tmp_path, repo, base_sha, verify_cmd="true")
    executor, _, _, state_path, _ = make_runner(tmp_path)
    executor.run_agent(request)
    executor.request_stop()
    with pytest.raises(docker_base.AttemptInterruptedError):
        executor.collect_patch(request)
    with pytest.raises(docker_base.AttemptInterruptedError):
        executor.run_verify(request, b"")
    state = read_state(state_path)
    assert (state["containers"], state["networks"]) == ({}, {})


def test_model_and_context_reach_the_agent_unless_the_job_sets_them(tmp_path: Path) -> None:
    session = FakeProxySession(tmp_path / "record.jsonl")

    def agent_env(extra_env: dict[str, str] | None, **config: Any) -> dict[str, str]:
        executor = DockerAttemptExecutor(session, config=DockerIsolationConfig(**config))
        request = SimpleNamespace(
            invocation=SimpleNamespace(env={}), job=SimpleNamespace(extra_env_json=extra_env)
        )
        env = executor._build_agent_env(request, "http://proxy/v1")  # type: ignore[arg-type]
        return {key: value for key, value in env.items() if not key.endswith("BASE_URL")}

    known = {"model_name": "served", "context_budget": 4096}
    assert agent_env(None, **known) == {
        "COMMANDINFER_MODEL": "served",
        "COMMANDINFER_CONTEXT_BUDGET": "4096",
    }
    assert agent_env(None, model_name="served") == {"COMMANDINFER_MODEL": "served"}
    assert agent_env(None) == {}
    job_env = {"COMMANDINFER_MODEL": "mine", "COMMANDINFER_OTHER": "x", "KEV_URL": "x"}
    assert agent_env(job_env, **known) == {
        "COMMANDINFER_MODEL": "mine",
        "COMMANDINFER_CONTEXT_BUDGET": "4096",
    }


def test_session_serializes_proxy_network_changes_and_owns_the_token_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = DrainProxySession(upstream_url="http://127.0.0.1:1/v1")
    session._handle = SimpleNamespace(container_name="ci-proxy", proxy_alias="proxy")
    executors = [DockerAttemptExecutor(session) for _ in range(2)]
    assert {id(executor._proxy_token_lock) for executor in executors} == {id(session.token_lock)}

    held: list[bool] = []

    def docker(args: Any, **kwargs: Any) -> docker_base._DockerResult:
        held.append(session.network_lock.locked())
        return docker_base._DockerResult(0)

    monkeypatch.setattr(docker_base, "_run_docker_text", docker)
    session.connect_attempt_network("net-1")
    assert session.disconnect_attempt_network("net-1") is True
    assert held == [True, True]
    assert not session.network_lock.locked()


def test_host_probe_listener_starts_without_a_reverse_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*args: object) -> None:
        raise AssertionError("reverse lookup while binding")

    monkeypatch.setattr(socket, "getfqdn", fail)
    monkeypatch.setattr(socket, "gethostbyaddr", fail)
    server, port = docker_base._start_host_probe_listener()
    try:
        assert server.server_address == ("0.0.0.0", port)
        assert (server.server_name, server.server_port) == ("0.0.0.0", port)
        with socket.create_connection(("127.0.0.1", port), timeout=5) as conn:
            conn.sendall(b"GET / HTTP/1.0\r\n\r\n")
            with conn.makefile("rb") as reply:
                assert reply.read().endswith(b"\r\n\r\nok")
    finally:
        server.shutdown()
        server.server_close()


def _stats_with_optional_values(token_id: str, **optional: Any) -> dict[str, Any]:
    stats = make_stats(token_id)
    attempt = stats["attempts"][token_id]
    for name, value in optional.items():
        attempt[name] = value
    return stats


def test_executor_carries_finalized_optional_counters_to_agent_execution(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    base_sha = init_repo(repo)
    request, _paths = make_execution_request(tmp_path, repo, base_sha, script="echo ok\n")
    stats = _stats_with_optional_values(
        "1:1",
        keyless_models_rejected=1,
        inference_completed=2,
    )
    executor, _session, _, _, _ = make_runner(tmp_path, stats=stats)
    execution = executor.run_agent(request)
    assert execution.optional_counters == {
        "keyless_models_rejected": 1,
        "inference_completed": 2,
    }
    assert execution.audit_counters is not None
    assert set(execution.audit_counters) == set(AUDIT_COUNTER_FIELDS)
    assert "keyless_models_rejected" not in execution.audit_counters
    assert "inference_completed" not in execution.audit_counters
    assert execution.inference_requests == 2
    assert execution.rejected_403 == 1
    executor.collect_patch(request)


def test_revoke_and_finalize_stays_a_mapping_with_optional_counters(tmp_path: Path) -> None:
    stats = _stats_with_optional_values(
        "1:1",
        keyless_models_rejected=1,
        inference_completed=2,
    )
    executor, _session, _, _, _ = make_runner(tmp_path, stats=stats)
    counters = executor._revoke_and_finalize(SimpleNamespace(token=RAW_TOKEN, token_id="1:1"))
    assert counters.get("inference_requests") == 2
    assert counters.get("keyless_models_rejected") == 1
    assert counters.get("inference_completed") == 2


@pytest.mark.parametrize(
    ("case", "optional", "expected"),
    [
        ("missing", {}, None),
        ("bool", {"keyless_models_rejected": True, "inference_completed": True}, None),
        ("negative", {"keyless_models_rejected": -1, "inference_completed": -2}, None),
        ("string", {"keyless_models_rejected": "1", "inference_completed": "2"}, None),
        (
            "mixed",
            {"keyless_models_rejected": 1, "inference_completed": "bad"},
            {"keyless_models_rejected": 1},
        ),
    ],
)
def test_executor_treats_missing_or_invalid_optional_counters_as_unknown(
    tmp_path: Path,
    case: str,
    optional: dict[str, Any],
    expected: dict[str, int] | None,
) -> None:
    del case
    repo = tmp_path / "repo"
    base_sha = init_repo(repo)
    request, _paths = make_execution_request(tmp_path, repo, base_sha, script="echo ok\n")
    stats = _stats_with_optional_values("1:1", **optional)
    executor, _session, _, _, _ = make_runner(tmp_path, stats=stats)
    execution = executor.run_agent(request)
    assert execution.optional_counters == expected
    assert execution.audit_counters is not None
    assert "keyless_models_rejected" not in execution.audit_counters
    assert "inference_completed" not in execution.audit_counters
    executor.collect_patch(request)


def test_executor_treats_unfinalized_optional_counters_as_unknown(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    base_sha = init_repo(repo)
    request, _paths = make_execution_request(tmp_path, repo, base_sha, script="echo ok\n")
    stats = _stats_with_optional_values(
        "1:1",
        keyless_models_rejected=1,
        inference_completed=2,
    )
    attempt = stats["attempts"]["1:1"]
    attempt["finalized"] = False
    attempt["finalized_generation"] = None
    attempt["inference_requests"] = None
    executor, _session, _, _, _ = make_runner(tmp_path, stats=stats)
    execution = executor.run_agent(request)
    assert execution.optional_counters is None
    assert execution.audit_counters is not None
    assert "keyless_models_rejected" not in execution.audit_counters
    assert "inference_completed" not in execution.audit_counters
    executor.collect_patch(request)
