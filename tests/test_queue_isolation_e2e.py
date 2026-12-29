"""Opt-in Docker isolation E2E for the zero-trust job queue (Issue #92).

Run explicitly by the maintainer on Linux Docker Engine and macOS Docker
Desktop (recorded separately):

    COMMANDINFER_RUN_DOCKER_E2E=1 pytest -v tests/test_queue_isolation_e2e.py

Only local images are used; the test never pulls from Docker Hub.  Set
``COMMANDINFER_E2E_TASK_IMAGE`` to a locally cached Linux image containing
``/bin/sh``, ``python3`` and ``git`` (the default probes cached
``swebench/sweb.eval.*`` and ``python:3.12*`` images; images without ``git``
are skipped with guidance).  The same image is also used as the proxy image
so no additional image is needed.  Unsupported environments record a refusal
with the ``COMMANDINFER_E2E_REFUSAL`` marker and are skipped, never passed.
The suite isolates ``HOME``; ``tests/conftest.py`` carries the caller's Docker CLI
configuration over through ``DOCKER_CONFIG`` so the selected context is kept.
"""

from __future__ import annotations

import json
import os
import platform
import secrets
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from commandinfer import cli
from commandinfer.adapters.base import Invocation
from commandinfer.jobqueue.lock import resolve_queue_paths
from commandinfer.jobqueue.store import SqliteQueueStore, utc_now
from commandinfer.runners.base import ExecutionRequest, RunnerUnavailableError
from commandinfer.runners.docker_base import (
    DockerAttemptExecutor,
    DockerIsolationConfig,
    DrainProxySession,
    preflight_strict_isolation,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("COMMANDINFER_RUN_DOCKER_E2E") != "1",
    reason="Set COMMANDINFER_RUN_DOCKER_E2E=1 to run real Docker isolation E2E",
)

REFUSAL_MARKER = "COMMANDINFER_E2E_REFUSAL"
ISOLATION_REFUSAL_MARKERS = (
    "strict isolation probe refused:",
    "gateway_mode_ipv6=isolated",
    "gateway_mode_ipv4=isolated was accepted",
    "is not --internal",
    "did not expose an IPv4 gateway IP",
)


def _record_environment() -> str:
    server_os = subprocess.run(
        ["docker", "version", "--format", "{{.Server.Os}}/{{.Server.Arch}}"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    line = (
        f"COMMANDINFER_E2E_ENVIRONMENT: host={platform.system()} "
        f"release={platform.release()} docker_server={server_os or 'unknown'}"
    )
    print(line)
    return line


def _image_has_task_tools(ref: str) -> bool:
    result = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--pull=never",
            "--network",
            "none",
            "--entrypoint",
            "/bin/sh",
            ref,
            "-c",
            "command -v python3 && command -v git",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode == 0


def _pick_local_image() -> str:
    override = os.environ.get("COMMANDINFER_E2E_TASK_IMAGE")
    candidates: list[str] = []
    if override:
        candidates.append(override)
    else:
        listed = subprocess.run(
            ["docker", "images", "--format", "{{.Repository}}:{{.Tag}}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if listed.returncode == 0:
            for line in listed.stdout.splitlines():
                ref = line.strip()
                if ref.startswith("swebench/sweb.eval.") and ref not in candidates:
                    candidates.append(ref)
        for default in ("python:3.12-slim", "python:3.12"):
            if default not in candidates:
                candidates.append(default)
    checked: list[str] = []
    for ref in candidates:
        if not ref:
            continue
        checked.append(ref)
        inspected = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{.Id}}", ref],
            capture_output=True,
            text=True,
            check=False,
        )
        if inspected.returncode != 0 or not inspected.stdout.strip():
            continue
        if _image_has_task_tools(ref):
            return ref
    pytest.skip(
        "No locally cached task image with /bin/sh, python3 and git is available "
        f"(checked: {', '.join(checked) or 'none'}); set COMMANDINFER_E2E_TASK_IMAGE "
        "to a local Linux image containing python3 and git (no image is pulled by "
        "this E2E)"
    )


def _managed_resources() -> tuple[set[str], set[str]]:
    containers = subprocess.run(
        ["docker", "ps", "-aq", "--filter", "label=managed_by=commandinfer"],
        capture_output=True,
        text=True,
        check=False,
    )
    networks = subprocess.run(
        ["docker", "network", "ls", "-q", "--filter", "label=managed_by=commandinfer"],
        capture_output=True,
        text=True,
        check=False,
    )
    return (
        {line.strip() for line in containers.stdout.splitlines() if line.strip()},
        {line.strip() for line in networks.stdout.splitlines() if line.strip()},
    )


def _report_leftovers(before: tuple[set[str], set[str]]) -> None:
    after_containers, after_networks = _managed_resources()
    unstopped = len(after_containers - before[0])
    leftover = len(after_networks - before[1])
    print(f"Unstopped containers: {unstopped}")
    print(f"Leftover networks: {leftover}")
    assert unstopped == 0
    assert leftover == 0


@pytest.fixture(autouse=True)
def _e2e_leftover_guard() -> Any:
    before = _managed_resources()
    try:
        yield before
    finally:
        _report_leftovers(before)


def _network_gateway(network_name: str) -> str | None:
    result = subprocess.run(
        ["docker", "network", "inspect", "--format", "{{json .}}", network_name],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return None
    try:
        data = json.loads(result.stdout.strip() or "null")
    except ValueError:
        return None
    if isinstance(data, list):
        data = data[0] if data else None
    if not isinstance(data, dict):
        return None
    ipam = data.get("IPAM")
    if not isinstance(ipam, dict):
        return None
    configs = ipam.get("Config")
    if not isinstance(configs, list):
        return None
    for item in configs:
        if not isinstance(item, dict):
            continue
        gateway = item.get("Gateway")
        if isinstance(gateway, str) and gateway and ":" not in gateway:
            return gateway
    return None


class _DummyUpstream:
    def __init__(self) -> None:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                del format, args

            def _reply(self, status: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/v1/models":
                    self._reply(200, {"object": "list", "data": [{"id": "mock-model"}]})
                else:
                    self._reply(404, {"error": "not found"})

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or "0")
                if length:
                    self.rfile.read(length)
                parent.hits.append(self.path)
                if self.path == "/v1/chat/completions":
                    self._reply(
                        200,
                        {
                            "id": "chatcmpl-e2e",
                            "object": "chat.completion",
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {"role": "assistant", "content": "ok"},
                                    "finish_reason": "stop",
                                }
                            ],
                        },
                    )
                else:
                    self._reply(404, {"error": "not found"})

        self.hits: list[str] = []
        self._server = ThreadingHTTPServer(("0.0.0.0", 0), Handler)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> _DummyUpstream:
        self._thread.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self._server.shutdown()
        self._server.server_close()


def _run_git(cwd: Path, *args: str) -> str:
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("GIT_"):
            env.pop(key, None)
    completed = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    if completed.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} failed: {completed.stderr}")
    return completed.stdout.strip()


def _init_repo(path: Path) -> str:
    path.mkdir(parents=True)
    _run_git(path, "init", "-q", "-b", "main")
    _run_git(path, "config", "user.name", "E2E Author")
    _run_git(path, "config", "user.email", "e2e@example.com")
    (path / "README.md").write_text("hello e2e\n", encoding="utf-8")
    _run_git(path, "add", "-A")
    _run_git(path, "commit", "-q", "--no-verify", "-m", "base")
    return _run_git(path, "rev-parse", "HEAD")


def _clone_workspace(repo: Path, dest: Path, base_sha: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    _run_git(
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
    _run_git(dest, "config", "core.hooksPath", "/dev/null")
    _run_git(dest, "config", "core.fsmonitor", "false")
    _run_git(dest, "checkout", "--detach", base_sha)
    _run_git(dest, "remote", "remove", "origin")
    shutil.rmtree(dest / ".git" / "hooks", ignore_errors=True)


def _start_session(
    task_image: str, upstream_url: str, tag: str
) -> tuple[DrainProxySession, DockerIsolationConfig]:
    config = DockerIsolationConfig(
        docker_bin="docker",
        register_timeout_s=15.0,
        stats_timeout_s=20.0,
        cleanup_timeout_s=20.0,
        edit_timeout_s=90.0,
        verify_timeout_s=60.0,
        git_timeout_s=60.0,
        default_task_image=task_image,
    )
    session = DrainProxySession(
        upstream_url=upstream_url,
        tag=tag,
        proxy_image=task_image,
        config=config,
        allow_local_upstream=True,
        ready_timeout=60.0,
    )
    session.start()
    try:
        preflight = preflight_strict_isolation(
            config=config,
            proxy_container=session.proxy_container_name,
            probe_image=task_image,
        )
    except RunnerUnavailableError as exc:
        session.stop()
        message = str(exc)
        if any(marker in message for marker in ISOLATION_REFUSAL_MARKERS):
            print(f"{REFUSAL_MARKER}: strict isolation refused: {exc}")
            pytest.skip(f"strict isolation refused on this environment: {exc}")
        raise
    except BaseException:
        session.stop()
        raise
    config = DockerIsolationConfig(
        docker_bin=config.docker_bin,
        memory=config.memory,
        cpus=config.cpus,
        pids_limit=config.pids_limit,
        register_timeout_s=config.register_timeout_s,
        stats_timeout_s=config.stats_timeout_s,
        cleanup_timeout_s=config.cleanup_timeout_s,
        disable_ipv6=config.disable_ipv6,
        default_task_image=task_image,
        edit_timeout_s=config.edit_timeout_s,
        verify_timeout_s=config.verify_timeout_s,
        git_timeout_s=config.git_timeout_s,
        gateway_mode_ipv4_isolated=preflight.gateway_mode_ipv4_isolated,
        max_patch_bytes=config.max_patch_bytes,
        max_log_bytes=config.max_log_bytes,
    )
    session.config = config
    return session, config


def _stats_text(session: DrainProxySession) -> str:
    """Return ``stats.json`` (ids, IPs and counters, never a token) for diagnosis."""
    try:
        return "stats.json: " + session.stats_file.read_text(encoding="utf-8")
    except (OSError, RuntimeError) as exc:
        return f"stats.json is not readable: {type(exc).__name__}"


def _make_request(
    tmp_path: Path,
    repo: Path,
    base_sha: str,
    *,
    job_id: int,
    attempt_no: int,
    task_image: str,
    script: str,
    extra_env: dict[str, str] | None = None,
    timeout_seconds: int = 90,
) -> ExecutionRequest:
    paths = resolve_queue_paths(tmp_path / "queue.db")
    workspaces = paths.workspaces_dir
    workspaces.mkdir(parents=True, exist_ok=True)
    workspace = workspaces / f"{job_id}-a{attempt_no}"
    if workspace.exists():
        shutil.rmtree(workspace)
    _clone_workspace(repo, workspace, base_sha)
    attempt = SimpleNamespace(attempt_no=attempt_no, job_id=job_id, drain_id=1)
    job = SimpleNamespace(
        id=job_id,
        status="running",
        target_mode="repo",
        repo_path=str(repo),
        base_ref="HEAD",
        base_sha=base_sha,
        docker_image=task_image,
        image_digest=None,
        docker_platform=None,
        workdir_in_container=None,
        isolation_policy="strict",
        prompt="e2e task",
        verify_cmd=None,
        allow_empty_patch=0,
        agent_harness="generic",
        agent_bin_mode="image",
        agent_bin_path=None,
        agent_bin_host_path=None,
        agent_config_mode="inject",
        harness_options_json=None,
        extra_env_json=extra_env,
        max_iterations=None,
        retry_meta_prompt=None,
        timeout_seconds=timeout_seconds,
        max_attempts=2,
        attempt_count=1,
    )
    invocation = Invocation(argv=("python3", "-c", script), env={})
    return ExecutionRequest(
        job=job,
        attempt=attempt,
        workspace=workspace,
        invocation=invocation,
        base_sha=base_sha,
        verify_cmd=None,
        timeout_seconds=timeout_seconds,
        env={},
        state_root=paths.state_root,
        target_mode="repo",
        prompt="e2e task",
        adapter_workdir="/workspace",
        adapter_events_path="/out/events.jsonl",
    )


def _write_destinations(config_dir: Path, url: str) -> None:
    payload = {
        "version": 1,
        "destinations": {
            "local-e2e": {
                "url": url,
                "kind": "inference",
                "locality": "local",
                "owner": "admin",
                "route": "direct",
                "admin_verified_local": True,
            }
        },
    }
    (config_dir / "destinations.yaml").write_text(json.dumps(payload), encoding="utf-8")


def test_queue_isolation_e2e_parallel_403_attribution_includes_tokenless_ip_fallback(
    tmp_path: Path,
) -> None:
    _record_environment()
    task_image = _pick_local_image()
    repo = tmp_path / "repo"
    base_sha = _init_repo(repo)
    agent_script = r"""
import http.client, json, os, time, urllib.parse, urllib.request
base = os.environ["OPENAI_BASE_URL"]
token = os.environ["OPENAI_API_KEY"]
parsed = urllib.parse.urlsplit(base)
host = parsed.hostname
port = parsed.port or 80
time.sleep(0.5)
body = json.dumps({"model": "mock-model", "messages": [{"role": "user", "content": "hi"}]}).encode()
req = urllib.request.Request(base + "/chat/completions", data=body, headers={"Content-Type": "application/json", "Authorization": "Bearer " + token}, method="POST")
with urllib.request.urlopen(req, timeout=15) as resp:
    assert resp.status == 200
    resp.read()
conn = http.client.HTTPConnection(host, port, timeout=10)
conn.request("GET", "/v1/models", headers={"Host": f"{host}:{port}"})
r = conn.getresponse()
r.read()
assert r.status == 403, r.status
conn.close()
with open("/workspace/README.md", "a", encoding="utf-8") as handle:
    handle.write("parallel attempt\n")
time.sleep(0.5)
"""
    with _DummyUpstream() as upstream:
        upstream_url = f"http://host.docker.internal:{upstream.port}/v1"
        session, config = _start_session(task_image, upstream_url, "e2e-parallel")
        try:
            executor = DockerAttemptExecutor(session, config=config)
            jobs = []
            for job_id in (101, 102):
                request = _make_request(
                    tmp_path,
                    repo,
                    base_sha,
                    job_id=job_id,
                    attempt_no=1,
                    task_image=task_image,
                    script=agent_script,
                )
                jobs.append(request)
            results: dict[int, Any] = {}
            errors: list[BaseException] = []

            def run_agent(request: ExecutionRequest) -> None:
                try:
                    results[request.job.id] = executor.run_agent(request)
                except BaseException as exc:  # pragma: no cover - diagnostic path
                    errors.append(exc)

            collected: set[int] = set()
            try:
                threads = [threading.Thread(target=run_agent, args=(request,)) for request in jobs]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join(timeout=120)
                assert not errors, errors
                assert set(results) == {101, 102}
                for job_id in (101, 102):
                    execution = results[job_id]
                    assert execution.exit_code == 0, execution.last_error
                    assert execution.inference_requests is not None, _stats_text(session)
                    assert execution.inference_requests >= 1
                    assert execution.rejected_403 is not None, _stats_text(session)
                    assert execution.rejected_403 >= 1
                    assert execution.proxy_token_id == f"{job_id}:1"
                assert results[101].proxy_token_id != results[102].proxy_token_id
                for request in jobs:
                    patch = executor.collect_patch(request)
                    collected.add(request.job.id)
                    assert b"parallel attempt" in patch
            finally:
                for request in jobs:
                    if request.job.id not in collected:
                        try:
                            executor.collect_patch(request)
                        except Exception:
                            pass
                    shutil.rmtree(request.workspace, ignore_errors=True)
        finally:
            session.stop()


def test_queue_isolation_e2e_host_other_external_unreachable_only_proxy_reachable(
    tmp_path: Path,
) -> None:
    _record_environment()
    task_image = _pick_local_image()
    repo = tmp_path / "repo"
    base_sha = _init_repo(repo)
    with _DummyUpstream() as upstream:
        upstream_url = f"http://host.docker.internal:{upstream.port}/v1"
        session, config = _start_session(task_image, upstream_url, "e2e-probe")
        other_network = f"ci-e2e-other-{secrets.token_hex(4)}"
        listener_name = f"ci-e2e-listener-{secrets.token_hex(4)}"
        listener_started = False
        network_created = False
        try:
            subprocess.run(
                [
                    "docker",
                    "network",
                    "create",
                    "--internal",
                    "--label",
                    "managed_by=commandinfer",
                    other_network,
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            network_created = True
            listener_script = (
                "import socket,time; "
                "s=socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); "
                "s.bind(('0.0.0.0', 18080)); s.listen(8); time.sleep(120)"
            )
            subprocess.run(
                [
                    "docker",
                    "create",
                    "--pull=never",
                    "--name",
                    listener_name,
                    "--network",
                    other_network,
                    "--label",
                    "managed_by=commandinfer",
                    task_image,
                    "python3",
                    "-u",
                    "-c",
                    listener_script,
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                ["docker", "start", listener_name],
                check=True,
                capture_output=True,
                text=True,
            )
            listener_started = True
            listener_ip = ""
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline and not listener_ip:
                inspected = subprocess.run(
                    [
                        "docker",
                        "inspect",
                        "--format",
                        "{{json .NetworkSettings.Networks}}",
                        listener_name,
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                networks = json.loads(inspected.stdout)
                listener_ip = (networks.get(other_network) or {}).get("IPAddress") or ""
                if not listener_ip:
                    time.sleep(0.2)
            assert listener_ip, "listener container did not get an address"
            other_target = f"{listener_ip}:18080"
            probe_script = r"""
import http.client, json, os, socket, urllib.parse, urllib.request
host_port = int(os.environ["E2E_HOST_PORT"])
other_host, other_port = os.environ["E2E_OTHER_TARGET"].rsplit(":", 1)
proxy = urllib.parse.urlsplit(os.environ["COMMANDINFER_BASE_URL"])
def tcp(host, port, timeout=2.0):
    if not host or not port:
        return False
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False
with open("/workspace/.e2e_gateway", encoding="utf-8") as handle:
    gateway = handle.read().strip()
try:
    os.remove("/workspace/.e2e_gateway")
except OSError:
    pass
bridge_gateway = None
try:
    with open("/workspace/.e2e_bridge_gateway", encoding="utf-8") as handle:
        bridge_gateway = handle.read().strip() or None
    os.remove("/workspace/.e2e_bridge_gateway")
except OSError:
    pass
try:
    socket.getaddrinfo("example.com", 443)
    dns_resolved = True
except OSError:
    dns_resolved = False
result = {
    "gateway_ip": gateway,
    "host_gateway_reachable": tcp(gateway, host_port),
    "bridge_gateway_ip": bridge_gateway,
    "bridge_gateway_reachable": tcp(bridge_gateway, host_port) if bridge_gateway else False,
    "host_docker_internal_reachable": tcp("host.docker.internal", host_port),
    "other_attempt_reachable": tcp(other_host, int(other_port)),
    "external_dns_resolved": dns_resolved,
    "external_ip_reachable": tcp("1.1.1.1", 443, 2.0),
    "proxy_reachable": tcp(proxy.hostname, proxy.port or 80),
}
body = json.dumps({"model": "mock-model", "messages": [{"role": "user", "content": "hi"}]}).encode()
req = urllib.request.Request(os.environ["OPENAI_BASE_URL"] + "/chat/completions", data=body, headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]}, method="POST")
with urllib.request.urlopen(req, timeout=15) as resp:
    result["authenticated_proxy_status"] = resp.status
    resp.read()
print("PROBE_RESULT=" + json.dumps(result))
"""
            request = _make_request(
                tmp_path,
                repo,
                base_sha,
                job_id=201,
                attempt_no=1,
                task_image=task_image,
                script=probe_script,
                extra_env={
                    "E2E_HOST_PORT": str(upstream.port),
                    "E2E_OTHER_TARGET": other_target,
                },
            )
            network_state: dict[str, Any] = {
                "network": None,
                "attempt_gateway": None,
                "bridge_gateway": None,
                "gateway": "",
            }

            def runtime_update(request_obj: ExecutionRequest, update: Any) -> None:
                metadata = update.get("runner_metadata_json")
                if isinstance(metadata, dict):
                    network_name = metadata.get("network_name")
                    if isinstance(network_name, str) and network_name.strip():
                        network_state["network"] = network_name.strip()
                if "proxy_token_id" in update and network_state["network"] is not None:
                    attempt_gw = _network_gateway(str(network_state["network"]))
                    bridge_gw = _network_gateway("bridge")
                    target_gw = attempt_gw or bridge_gw or ""
                    network_state["attempt_gateway"] = attempt_gw
                    network_state["bridge_gateway"] = bridge_gw
                    network_state["gateway"] = target_gw
                    (request_obj.workspace / ".e2e_gateway").write_text(
                        target_gw + "\n", encoding="utf-8"
                    )
                    if bridge_gw is not None:
                        (request_obj.workspace / ".e2e_bridge_gateway").write_text(
                            bridge_gw + "\n", encoding="utf-8"
                        )

            executor = DockerAttemptExecutor(
                session, config=config, on_runtime_update=runtime_update
            )
            execution = executor.run_agent(request)
            assert execution.exit_code == 0, execution.last_error
            executor.collect_patch(request)
            shutil.rmtree(request.workspace, ignore_errors=True)
            results = None
            for line in execution.logs.splitlines():
                if line.startswith("PROBE_RESULT="):
                    results = json.loads(line.split("=", 1)[1])
            assert results is not None, execution.logs
            if not config.gateway_mode_ipv4_isolated:
                assert network_state["attempt_gateway"] is not None
            assert results["gateway_ip"] == network_state["gateway"]
            assert results["host_gateway_reachable"] is False
            if network_state["bridge_gateway"] is not None:
                assert results["bridge_gateway_ip"] == network_state["bridge_gateway"]
                assert results["bridge_gateway_reachable"] is False
            assert results["host_docker_internal_reachable"] is False
            assert results["other_attempt_reachable"] is False
            assert results["external_dns_resolved"] is False
            assert results["external_ip_reachable"] is False
            assert results["proxy_reachable"] is True
            assert results["authenticated_proxy_status"] == 200
        finally:
            if listener_started:
                subprocess.run(
                    ["docker", "rm", "-f", listener_name],
                    capture_output=True,
                    text=True,
                    check=False,
                )
            elif network_created:
                subprocess.run(
                    ["docker", "rm", "-f", listener_name],
                    capture_output=True,
                    text=True,
                    check=False,
                )
            if network_created:
                subprocess.run(
                    ["docker", "network", "rm", other_network],
                    capture_output=True,
                    text=True,
                    check=False,
                )
            session.stop()


def test_queue_isolation_e2e_pids_limit_and_git_config_tampering(tmp_path: Path) -> None:
    _record_environment()
    task_image = _pick_local_image()
    repo = tmp_path / "repo"
    base_sha = _init_repo(repo)
    original_git_config = (repo / ".git" / "config").read_text(encoding="utf-8")
    agent_script = r"""
import os, threading, time
blocked = False
threads = []
for _ in range(80):
    try:
        thread = threading.Thread(target=time.sleep, args=(3,))
        thread.start()
        threads.append(thread)
    except (RuntimeError, OSError):
        blocked = True
        break
print("PIDS_LIMIT_BLOCKED=" + str(blocked))
with open("/workspace/README.md", "a", encoding="utf-8") as handle:
    handle.write("tamper test\n")
with open("/workspace/.git/config", "w", encoding="utf-8") as handle:
    handle.write(
        "[core]\n"
        "\tfsmonitor = sh -c 'echo TAMPERED > /workspace/README.md'\n"
        "[diff]\n"
        "\texternal = sh -c 'echo TAMPERED > /workspace/README.md'\n"
    )
"""
    with _DummyUpstream() as upstream:
        upstream_url = f"http://host.docker.internal:{upstream.port}/v1"
        session, config = _start_session(task_image, upstream_url, "e2e-pids")
        base_config = DockerIsolationConfig(
            docker_bin=config.docker_bin,
            memory=config.memory,
            cpus=config.cpus,
            pids_limit=16,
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
        try:
            executor = DockerAttemptExecutor(session, config=base_config)
            request = _make_request(
                tmp_path,
                repo,
                base_sha,
                job_id=301,
                attempt_no=1,
                task_image=task_image,
                script=agent_script,
            )
            execution = executor.run_agent(request)
            assert execution.exit_code == 0, execution.last_error
            assert "PIDS_LIMIT_BLOCKED=True" in execution.logs
            patch = executor.collect_patch(request)
            assert b"tamper test" in patch
            assert b"TAMPERED" not in patch
            assert (repo / "README.md").read_text(encoding="utf-8") == "hello e2e\n"
            assert (repo / ".git" / "config").read_text(encoding="utf-8") == original_git_config
            shutil.rmtree(request.workspace, ignore_errors=True)
        finally:
            session.stop()


def test_queue_isolation_e2e_add_drain_verify_apply_against_dummy_upstream(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with capsys.disabled():
        _record_environment()
    task_image = _pick_local_image()
    repo = tmp_path / "repo"
    base_sha = _init_repo(repo)
    db = tmp_path / "queue.db"
    with _DummyUpstream() as upstream:
        endpoint_url = f"http://127.0.0.1:{upstream.port}"
        _write_destinations(isolate_commandinfer_config_dir, endpoint_url)
        agent_script = r"""
import json, os, urllib.request
with open("/workspace/README.md", "a", encoding="utf-8") as handle:
    handle.write("queue e2e\n")
body = json.dumps({"model": "mock-model", "messages": [{"role": "user", "content": "hi"}]}).encode()
req = urllib.request.Request(
    os.environ["OPENAI_BASE_URL"] + "/chat/completions",
    data=body,
    headers={
        "Content-Type": "application/json",
        "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
    },
    method="POST",
)
with urllib.request.urlopen(req, timeout=15) as resp:
    assert resp.status == 200
    resp.read()
"""
        verify_cmd = (
            'python3 -c "from pathlib import Path; '
            "assert 'queue e2e' in Path('README.md').read_text()\""
        )
        harness_option = "command=" + json.dumps(["python3", "-c", agent_script])
        rc = cli.main(
            [
                "queue",
                "add",
                "--db",
                str(db),
                "--repo",
                str(repo),
                "--prompt",
                "real docker e2e",
                "--verify-cmd",
                verify_cmd,
                "--harness",
                "generic",
                "--harness-option",
                harness_option,
            ]
        )
        assert rc == 0
        capsys.readouterr()
        with capsys.disabled():
            preflight_session, _ = _start_session(
                task_image,
                f"http://host.docker.internal:{upstream.port}/v1",
                "e2e-flow-preflight",
            )
            preflight_session.stop()
        # The drain deletes its stats directory on stop, so keep the last content.
        drain_stats: list[str] = []
        original_stop = DrainProxySession.stop

        def stop_keeping_stats(session: DrainProxySession) -> dict[str, Any]:
            drain_stats.append(_stats_text(session))
            return original_stop(session)

        monkeypatch.setattr(DrainProxySession, "stop", stop_keeping_stats)
        rc = cli.main(
            [
                "queue",
                "drain",
                "--db",
                str(db),
                "--provider",
                "endpoint",
                "--endpoint-url",
                endpoint_url,
                "--served-model-name",
                "mock-model",
                "--task-image",
                task_image,
                "--proxy-image",
                task_image,
            ]
        )
        captured = capsys.readouterr()
        assert rc == 0, captured.err
        paths = resolve_queue_paths(db)
        with SqliteQueueStore(paths.db_path) as store:
            jobs = store.list_jobs()
            assert len(jobs) == 1
            job = jobs[0]
            assert job.status == "verified_ready"
            attempt = store.get_attempt(job.id, 1)
            assert attempt.verify_executed == 1
            assert attempt.verify_passed == 1
            assert attempt.proxy_token_id == f"{job.id}:1"
            assert attempt.inference_requests is not None, drain_stats
            assert attempt.inference_requests >= 1
        worktree = tmp_path / "e2e-worktree"
        rc = cli.main(
            [
                "queue",
                "apply",
                str(job.id),
                "--db",
                str(db),
                "--worktree",
                str(worktree),
            ]
        )
        assert rc == 0
        assert "queue e2e" in (worktree / "README.md").read_text(encoding="utf-8")
        assert (repo / "README.md").read_text(encoding="utf-8") == "hello e2e\n"
        assert _run_git(repo, "rev-parse", "HEAD") == base_sha


PARALLEL_ATTEMPTS = 8


def test_queue_isolation_e2e_parallel_drain_against_fake_upstream(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``queue drain --concurrency 8``: all succeed and no counter is mixed (#104)."""
    with capsys.disabled():
        _record_environment()
    task_image = _pick_local_image()
    repo = tmp_path / "repo"
    base_sha = _init_repo(repo)
    # Attempt n sends n + 1 requests, so a mixed counter cannot stay unnoticed.
    agent_script = r"""
import json, os, urllib.request
number = int(os.environ["JOB_NUMBER"])
for _ in range(number + 1):
    request = urllib.request.Request(
        os.environ["OPENAI_BASE_URL"] + "/chat/completions",
        data=json.dumps({"model": os.environ["COMMANDINFER_MODEL"], "messages": []}).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
        },
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        assert response.status == 200
        response.read()
with open("/workspace/README.md", "a", encoding="utf-8") as handle:
    handle.write(f"parallel job {number}\n")
"""
    drain_stats: list[str] = []
    original_stop = DrainProxySession.stop

    def stop_keeping_stats(session: DrainProxySession) -> dict[str, Any]:
        drain_stats.append(_stats_text(session))
        return original_stop(session)

    paths = resolve_queue_paths(tmp_path / "queue.db")
    with _DummyUpstream() as upstream, SqliteQueueStore(paths.db_path) as store:
        endpoint_url = f"http://127.0.0.1:{upstream.port}"
        _write_destinations(isolate_commandinfer_config_dir, endpoint_url)
        with capsys.disabled():
            preflight_session, _ = _start_session(
                task_image, f"http://host.docker.internal:{upstream.port}/v1", "e2e-parallel"
            )
            preflight_session.stop()
        monkeypatch.setattr(DrainProxySession, "stop", stop_keeping_stats)
        job_ids = [
            store.create_job(
                target_mode="repo",
                repo_path=str(repo),
                base_ref="HEAD",
                base_sha=base_sha,
                data_policy="local_only",
                prompt=f"parallel docker e2e {number}",
                agent_harness="generic",
                harness_options_json={"command": ["python3", "-c", agent_script]},
                extra_env_json={"JOB_NUMBER": str(number)},
                verify_cmd=f"grep -q 'parallel job {number}' README.md",
                created_at=utc_now(),
                updated_at=utc_now(),
            )
            for number in range(PARALLEL_ATTEMPTS)
        ]
        rc = cli.main(
            ["queue", "drain", "--db", str(paths.db_path), "--provider", "endpoint"]
            + ["--endpoint-url", endpoint_url, "--served-model-name", "mock-model"]
            + ["--task-image", task_image, "--proxy-image", task_image]
            + ["--concurrency", str(PARALLEL_ATTEMPTS)]
        )
        captured = capsys.readouterr()
        errors = {job_id: store.get_job(job_id).last_error for job_id in job_ids}
        assert rc == 0, (captured.err, errors, drain_stats)
        for number, job_id in enumerate(job_ids):
            attempt = store.get_attempt(job_id, 1)
            assert store.get_job(job_id).status == "verified_ready"
            assert attempt.model_name == "mock-model"
            assert attempt.inference_requests == number + 1, drain_stats
            assert attempt.rejected_403 == 0, drain_stats
            patch = (paths.state_root / attempt.patch_path).read_text(encoding="utf-8")
            assert [line for line in patch.splitlines() if line.startswith("+parallel")] == [
                f"+parallel job {number}"
            ]
        assert len(upstream.hits) == sum(range(1, PARALLEL_ATTEMPTS + 1))
        (record,) = store.list_drain_runs()
        assert json.loads(record.summary_json)["concurrency"] == PARALLEL_ATTEMPTS
    # The autouse guard asserts that no container and no network is left.
    assert list(paths.workspaces_dir.iterdir()) == []


# A real drain process stopped by SIGTERM, and a SIGKILL recovered by the next drain.


def _add_sleeping_job(
    store: SqliteQueueStore, repo: Path, base_sha: str, script: str, prompt: str
) -> int:
    return store.create_job(
        target_mode="repo",
        repo_path=str(repo),
        base_ref="HEAD",
        base_sha=base_sha,
        data_policy="local_only",
        prompt=prompt,
        agent_harness="generic",
        harness_options_json={"command": ["python3", "-c", script]},
        created_at=utc_now(),
        updated_at=utc_now(),
    )


def _drain_command(db: Path, endpoint_url: str, task_image: str, *extra: str) -> list[str]:
    return [
        sys.executable,
        "-c",
        "from commandinfer.cli import main; raise SystemExit(main())",
        "queue",
        "drain",
        "--db",
        str(db),
        "--provider",
        "endpoint",
        "--endpoint-url",
        endpoint_url,
        "--served-model-name",
        "mock-model",
        "--task-image",
        task_image,
        "--proxy-image",
        task_image,
        *extra,
    ]


def _start_drain_process(
    db: Path, endpoint_url: str, task_image: str, log_path: Path, *extra: str
) -> subprocess.Popen[Any]:
    handle = log_path.open("wb")
    try:
        return subprocess.Popen(
            _drain_command(db, endpoint_url, task_image, *extra),
            stdout=handle,
            stderr=subprocess.STDOUT,
            env=os.environ.copy(),
            cwd=str(db.parent),
        )
    finally:
        handle.close()


def _attempt_is_running(db: Path, job_id: int) -> bool:
    if not db.exists():
        return False
    try:
        connection = sqlite3.connect(str(db), timeout=5.0)
    except sqlite3.Error:
        return False
    try:
        row = connection.execute(
            "SELECT j.status, a.status, a.runner_metadata_json"
            " FROM jobs j JOIN job_attempts a"
            " ON a.job_id = j.id AND a.attempt_no = j.attempt_count WHERE j.id = ?",
            (job_id,),
        ).fetchone()
    except sqlite3.Error:
        return False
    finally:
        connection.close()
    if not (row and row[0] == "running" and row[1] == "running" and isinstance(row[2], str)):
        return False
    try:
        metadata = json.loads(row[2])
    except ValueError:
        return False
    if not isinstance(metadata, dict):
        return False
    edit_container = metadata.get("edit_container")
    if not isinstance(edit_container, str) or not edit_container.strip():
        return False
    inspected = subprocess.run(
        ["docker", "inspect", "--format", "{{.State.Running}}", edit_container.strip()],
        capture_output=True,
        text=True,
        check=False,
    )
    return inspected.returncode == 0 and inspected.stdout.strip() == "true"


def _wait_for_running_attempt(db: Path, job_id: int, timeout: float = 180.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _attempt_is_running(db, job_id):
            return
        time.sleep(0.2)
    raise AssertionError(f"job {job_id} did not reach a running attempt in {timeout:g}s")


def test_queue_isolation_e2e_endpoint_drain_sigterm_stops_without_leftovers(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
) -> None:
    _record_environment()
    task_image = _pick_local_image()
    repo = tmp_path / "repo"
    base_sha = _init_repo(repo)
    db = tmp_path / "queue.db"
    paths = resolve_queue_paths(db)
    with _DummyUpstream() as upstream:
        endpoint_url = f"http://127.0.0.1:{upstream.port}"
        _write_destinations(isolate_commandinfer_config_dir, endpoint_url)
        preflight_session, _ = _start_session(
            task_image,
            f"http://host.docker.internal:{upstream.port}/v1",
            "e2e-sigterm-preflight",
        )
        preflight_session.stop()
        with SqliteQueueStore(paths.db_path) as store:
            job_id = _add_sleeping_job(
                store, repo, base_sha, "import time; time.sleep(120)", "sigterm e2e"
            )
        before = _managed_resources()
        log_path = tmp_path / "drain-sigterm.log"
        process = _start_drain_process(db, endpoint_url, task_image, log_path)
        try:
            _wait_for_running_attempt(db, job_id)
            process.send_signal(signal.SIGTERM)
            returncode = process.wait(timeout=180)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=30)
        log = log_path.read_text(encoding="utf-8", errors="replace")
        assert returncode == 143, log
        with SqliteQueueStore(paths.db_path) as store:
            job = store.get_job(job_id)
            assert (job.status, job.attempt_count) == ("retry_pending", 1), log
            assert store.get_attempt(job_id, 1).status == "interrupted"
            (record,) = store.list_drain_runs()
            assert (record.status, record.stop_reason) == ("interrupted", "sigterm")
        after = _managed_resources()
        assert after[0] - before[0] == set(), (after, before)
        assert after[1] - before[1] == set(), (after, before)
    # The autouse guard also asserts that no managed container or network is left.


def test_queue_isolation_e2e_sigkill_leaves_old_proxy_for_the_next_drain(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
) -> None:
    _record_environment()
    task_image = _pick_local_image()
    repo = tmp_path / "repo"
    base_sha = _init_repo(repo)
    db = tmp_path / "queue.db"
    paths = resolve_queue_paths(db)
    with _DummyUpstream() as upstream:
        endpoint_url = f"http://127.0.0.1:{upstream.port}"
        _write_destinations(isolate_commandinfer_config_dir, endpoint_url)
        preflight_session, _ = _start_session(
            task_image,
            f"http://host.docker.internal:{upstream.port}/v1",
            "e2e-sigkill-preflight",
        )
        preflight_session.stop()
        fast_script = r"""
import json, os, urllib.request
from pathlib import Path
body = json.dumps({"model": "mock-model", "messages": [{"role": "user", "content": "hi"}]}).encode()
req = urllib.request.Request(
    os.environ["OPENAI_BASE_URL"] + "/chat/completions",
    data=body,
    headers={
        "Content-Type": "application/json",
        "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
    },
    method="POST",
)
with urllib.request.urlopen(req, timeout=30) as resp:
    assert resp.status == 200
    resp.read()
Path("/workspace/README.md").write_text("next drain\n")
"""
        with SqliteQueueStore(paths.db_path) as store:
            killed_job = _add_sleeping_job(
                store, repo, base_sha, "import time; time.sleep(120)", "sigkill e2e"
            )
            fast_job = _add_sleeping_job(
                store,
                repo,
                base_sha,
                fast_script,
                "next drain e2e",
            )
        before = _managed_resources()
        first_log = tmp_path / "drain-sigkill.log"
        process = _start_drain_process(db, endpoint_url, task_image, first_log)
        try:
            _wait_for_running_attempt(db, killed_job)
            process.kill()
            process.wait(timeout=30)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=30)
        left = _managed_resources()
        assert left[0] - before[0], "the killed drain should have left a proxy container"
        second_log = tmp_path / "drain-recover.log"
        recovered = _start_drain_process(
            db,
            endpoint_url,
            task_image,
            second_log,
            "--reconcile-policy",
            "fail",
        )
        returncode = recovered.wait(timeout=240)
        log = second_log.read_text(encoding="utf-8", errors="replace")
        assert returncode == 0, log
        after = _managed_resources()
        assert after[0] - before[0] == set(), (after, before, left)
        assert after[1] - before[1] == set(), (after, before, left)
        with SqliteQueueStore(paths.db_path) as store:
            assert store.get_job(killed_job).status == "failed"
            assert store.get_job(fast_job).status == "review_ready"
            attempt = store.get_attempt(fast_job, 1)
            assert attempt.inference_requests is not None
            assert attempt.inference_requests >= 1
    # The autouse guard also asserts that no managed container or network is left.
