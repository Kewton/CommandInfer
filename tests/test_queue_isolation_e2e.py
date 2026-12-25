"""Opt-in Docker isolation E2E for the zero-trust job queue (Issue #92).

Run explicitly by the maintainer on Linux Docker Engine and macOS Docker
Desktop (recorded separately):

    COMMANDINFER_RUN_DOCKER_E2E=1 pytest -v tests/test_queue_isolation_e2e.py

Only local images are used; the test never pulls from Docker Hub.  Set
``COMMANDINFER_E2E_TASK_IMAGE`` to pick a cached local Python 3 image (the
default is ``python:3.12-slim``).  Unsupported environments record a refusal
with the ``COMMANDINFER_E2E_REFUSAL`` marker and are skipped, never passed.
"""

from __future__ import annotations

import json
import os
import platform
import secrets
import shutil
import subprocess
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
from commandinfer.jobqueue.store import SqliteQueueStore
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


def _pick_local_image() -> str:
    override = os.environ.get("COMMANDINFER_E2E_TASK_IMAGE")
    candidates = [override] if override else ["python:3.12-slim"]
    for ref in candidates:
        if not ref:
            continue
        result = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{.Id}}", ref],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            return ref
    pytest.skip(
        "No local Python 3 task image is cached; set COMMANDINFER_E2E_TASK_IMAGE "
        "(no image is pulled by this E2E)"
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
        )
    except RunnerUnavailableError as exc:
        session.stop()
        print(f"{REFUSAL_MARKER}: strict isolation refused: {exc}")
        pytest.skip(f"strict isolation refused on this environment: {exc}")
    config = DockerIsolationConfig(
        docker_bin=config.docker_bin,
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
        gateway_mode_ipv4_isolated=preflight.gateway_mode_ipv4_isolated,
        max_patch_bytes=config.max_patch_bytes,
        max_log_bytes=config.max_log_bytes,
    )
    session.config = config
    return session, config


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
    before = _managed_resources()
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
                assert execution.inference_requests is not None
                assert execution.inference_requests >= 1
                assert execution.rejected_403 is not None
                assert execution.rejected_403 >= 1
                assert execution.proxy_token_id == f"{job_id}:1"
            assert results[101].proxy_token_id != results[102].proxy_token_id
            for request in jobs:
                patch = executor.collect_patch(request)
                assert b"parallel attempt" in patch
                shutil.rmtree(request.workspace, ignore_errors=True)
        finally:
            session.stop()
    _report_leftovers(before)


def test_queue_isolation_e2e_host_other_external_unreachable_only_proxy_reachable(
    tmp_path: Path,
) -> None:
    _record_environment()
    before = _managed_resources()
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
def gateway_ip():
    try:
        lines = open("/proc/net/route", encoding="utf-8").read().splitlines()[1:]
    except OSError:
        return None
    for line in lines:
        parts = line.split()
        if len(parts) > 2 and parts[1] == "00000000" and parts[2] != "00000000":
            raw = bytes.fromhex(parts[2])
            return ".".join(str(b) for b in reversed(raw))
    for line in lines:
        parts = line.split()
        if len(parts) > 2 and parts[2] != "00000000":
            raw = bytes.fromhex(parts[2])
            return ".".join(str(b) for b in reversed(raw))
    return None
gateway = gateway_ip()
try:
    socket.getaddrinfo("example.com", 443)
    dns_resolved = True
except OSError:
    dns_resolved = False
result = {
    "host_gateway_reachable": tcp(gateway, host_port),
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
            executor = DockerAttemptExecutor(session, config=config)
            execution = executor.run_agent(request)
            assert execution.exit_code == 0, execution.last_error
            executor.collect_patch(request)
            shutil.rmtree(request.workspace, ignore_errors=True)
            results = None
            for line in execution.logs.splitlines():
                if line.startswith("PROBE_RESULT="):
                    results = json.loads(line.split("=", 1)[1])
            assert results is not None, execution.logs
            assert results["host_gateway_reachable"] is False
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
    _report_leftovers(before)


def test_queue_isolation_e2e_pids_limit_and_git_config_tampering(tmp_path: Path) -> None:
    _record_environment()
    before = _managed_resources()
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
    _report_leftovers(before)


def test_queue_isolation_e2e_add_drain_verify_apply_against_dummy_upstream(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _record_environment()
    before = _managed_resources()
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
            ]
        )
        captured = capsys.readouterr()
        if rc == 2:
            print(f"{REFUSAL_MARKER}: drain refused: {captured.err.strip()}")
            pytest.skip(f"environment refused strict drain: {captured.err.strip()}")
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
            assert attempt.inference_requests is not None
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
    _report_leftovers(before)
