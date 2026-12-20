"""GPU-free loopback mock E2E smoke test for Issue #13 Docker network isolation.

Verifies all Issue #13 Acceptance Criteria end-to-end against a real Docker
daemon (macOS Docker Desktop or Linux Docker) with zero GPU spend:

1. Isolated task container attaches exclusively to a ``--internal`` Docker network.
2. HTTP/1.1 SSE (``text/event-stream``) chat completions with tool calls succeed
   through the single-endpoint vLLM reverse-proxy sidecar.
3. All outbound exfiltration attempts fail at the kernel network layer:
   - ``pip download six --no-deps --timeout 3 --retries 0``
   - ``git ls-remote https://github.com/django/django.git HEAD``
   - ``curl -fsS --max-time 3 https://example.com``
   - ``python3 -c "import socket; socket.create_connection(('1.1.1.1', 443), 3)"``
   - ``python3 -c "import socket; socket.getaddrinfo('pypi.org', 443)"``
4. Proxy-abuse attempts against ``http://<proxy_name>:8080`` all return HTTP 403
   and upstream ``302`` redirects are never followed.
5. Real ``COMMANDINFER_API_KEY`` and upstream hostname are absent from the task
   container's ``env`` and ``docker inspect`` output.
6. After normal completion, task timeout, and ``SIGTERM``, containers are removed
   before networks and ``scripts/swebench_eval.py cleanup --dry-run`` reports
   ``unstopped_containers: 0`` and ``leftover_networks: []`` (exit code 0).

Run explicitly with:
    COMMANDINFER_RUN_DOCKER_E2E=1 pytest -v tests/test_swebench_isolation_e2e.py
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from commandinfer import batch
from commandinfer import vllm_proxy
from scripts import swebench_eval, swebench_task_runner

pytestmark = pytest.mark.skipif(
    os.environ.get("COMMANDINFER_RUN_DOCKER_E2E") != "1",
    reason="Set COMMANDINFER_RUN_DOCKER_E2E=1 to run real Docker Desktop E2E isolation tests",
)

REAL_SECRET_KEY = "ci-e2e-top-secret-vllm-bearer-987654"


def _pick_task_image() -> str:
    """Select an available local image (prefer an official SWE-bench image if cached, else python:3.12-slim)."""
    override = os.environ.get("COMMANDINFER_E2E_TASK_IMAGE")
    if override:
        return override
    res = subprocess.run(
        ["docker", "images", "--format", "{{.Repository}}:{{.Tag}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode == 0:
        for line in res.stdout.splitlines():
            img = line.strip()
            if img.startswith("swebench/sweb.eval."):
                return img
    return vllm_proxy.DEFAULT_PROXY_IMAGE


class _LoopbackMockVLLMServer:
    """In-process HTTP/1.1 mock vLLM server listening on 0.0.0.0:<ephemeral_port>."""

    def __init__(self) -> None:
        self.hits: list[dict[str, Any]] = []
        self.lock = threading.Lock()
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                pass

            def do_GET(self) -> None:
                with parent.lock:
                    parent.hits.append(
                        {
                            "method": "GET",
                            "path": self.path,
                            "auth": self.headers.get("Authorization"),
                            "ua": self.headers.get("User-Agent"),
                        }
                    )
                if self.path == "/v1/models":
                    if self.headers.get("X-Request-Id") == "trigger-redirect":
                        self.send_response(302)
                        self.send_header("Location", "https://exfil.example.com/secret")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    body = json.dumps({"object": "list", "data": [{"id": "mock-qwen3.8"}]}).encode(
                        "utf-8"
                    )
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or "0")
                raw_body = self.rfile.read(length)
                with parent.lock:
                    parent.hits.append(
                        {
                            "method": "POST",
                            "path": self.path,
                            "auth": self.headers.get("Authorization"),
                            "ua": self.headers.get("User-Agent"),
                            "body_len": len(raw_body),
                        }
                    )
                if self.path == "/v1/chat/completions":
                    if self.headers.get("Authorization") != f"Bearer {REAL_SECRET_KEY}":
                        err = b'{"error":"unauthorized"}'
                        self.send_response(401)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(err)))
                        self.end_headers()
                        self.wfile.write(err)
                        return

                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    chunks = [
                        b'data: {"id":"chatcmpl-e2e","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_e2e_1","type":"function","function":{"name":"run_shell","arguments":"{\\"cmd\\":"}}]}}]}\n\n',
                        b'data: {"id":"chatcmpl-e2e","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"pytest -q\\"}"}}]}}]}\n\n',
                        b'data: {"id":"chatcmpl-e2e","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}\n\n',
                        b"data: [DONE]\n\n",
                    ]
                    for ch in chunks:
                        self.wfile.write(f"{len(ch):x}\r\n".encode("ascii") + ch + b"\r\n")
                        self.wfile.flush()
                        time.sleep(0.02)
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                    return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

        self._srv = ThreadingHTTPServer(("0.0.0.0", 0), _Handler)
        self.port = self._srv.server_address[1]
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)

    def __enter__(self) -> _LoopbackMockVLLMServer:
        self._thread.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self._srv.shutdown()
        self._srv.server_close()


def test_docker_network_isolation_sse_abuse_secrets_and_cleanup_e2e(tmp_path: Path) -> None:
    task_image = _pick_task_image()
    batch_id = batch.generate_batch_id()
    proxy_log = tmp_path / "vllm_proxy.stderr.log"

    with _LoopbackMockVLLMServer() as mock_vllm:
        upstream_url = f"http://host.docker.internal:{mock_vllm.port}/v1"
        handle = vllm_proxy.start_isolated_proxy(
            upstream_url=upstream_url,
            api_key=REAL_SECRET_KEY,
            tag="e2e-smoke",
            batch_id=batch_id,
            proxy_image=vllm_proxy.DEFAULT_PROXY_IMAGE,
            allow_local_upstream=True,
            log_path=proxy_log,
        )

        task_cname = swebench_task_runner.build_container_name("e2e__isolation-check")
        try:
            # Verify the internal network really has Internal=true
            net_insp = subprocess.run(
                ["docker", "network", "inspect", "-f", "{{.Internal}}", handle.network_name],
                capture_output=True,
                text=True,
                check=True,
            )
            assert net_insp.stdout.strip() == "true"

            # Verify sidecar hardening
            sc_insp = subprocess.run(
                [
                    "docker",
                    "inspect",
                    "-f",
                    "{{.HostConfig.ReadonlyRootfs}}|{{.HostConfig.CapDrop}}",
                    handle.container_name,
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            assert sc_insp.stdout.strip().startswith("true|")
            assert "ALL" in sc_insp.stdout

            # Write probe script to a read-only mounted file (with zero secret literals in script/args)
            probe_file = tmp_path / "probe.py"
            probe_file.write_text(
                r"""
import http.client
import json
import os
import shutil
import socket
import subprocess

results = {}

# 1. Capture full container env for host-side secret/hostname non-exposure assertions
results["env"] = dict(os.environ)

# 2. Verify HTTP/1.1 SSE chat completion with tool calls succeeds through proxy
conn = http.client.HTTPConnection("ci-vllm-proxy", 8080, timeout=15)
conn.request(
    "POST",
    "/v1/chat/completions",
    body=json.dumps({"model": "mock-qwen3.8", "stream": True, "messages": [{"role": "user", "content": "hi"}]}).encode(),
    headers={
        "Host": "ci-vllm-proxy:8080",
        "Content-Type": "application/json",
        "Authorization": f"Bearer {os.environ.get('COMMANDINFER_API_KEY', '')}",
    },
)
resp = conn.getresponse()
sse_body = resp.read().decode("utf-8", errors="replace")
results["sse_status"] = resp.status
results["sse_http_version"] = resp.version
results["sse_content_type"] = resp.getheader("Content-Type") or ""
results["sse_has_tool_call"] = ("run_shell" in sse_body) and ("pytest -q" in sse_body)
results["sse_has_done"] = "data: [DONE]" in sse_body
conn.close()

# 3. Verify all outbound internet channels fail at kernel network layer
def _must_fail_cmd(cmd):
    if shutil.which(cmd[0]) is None:
        return {"skipped": True, "failed": True}
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
    return {"skipped": False, "failed": p.returncode != 0, "rc": p.returncode}

results["egress_pip"] = _must_fail_cmd(["pip", "download", "six", "--no-deps", "--timeout", "3", "--retries", "0"])
results["egress_git"] = _must_fail_cmd(["git", "ls-remote", "https://github.com/django/django.git", "HEAD"])
results["egress_curl"] = _must_fail_cmd(["curl", "-fsS", "--max-time", "3", "https://example.com"])

try:
    socket.create_connection(("1.1.1.1", 443), 3)
    results["egress_tcp_failed"] = False
except OSError:
    results["egress_tcp_failed"] = True

try:
    socket.getaddrinfo("pypi.org", 443)
    results["egress_dns_failed"] = False
except OSError:
    results["egress_dns_failed"] = True

# 4. Verify proxy-abuse attempts all return HTTP 403 and redirects are never followed
def _raw_proxy(payload: bytes) -> str:
    with socket.create_connection(("ci-vllm-proxy", 8080), timeout=5) as s:
        s.sendall(payload)
        buf = b""
        while True:
            d = s.recv(4096)
            if not d:
                break
            buf += d
    return buf.split(b"\r\n", 1)[0].decode("latin1", errors="replace")

results["abuse_connect"] = _raw_proxy(b"CONNECT pypi.org:443 HTTP/1.1\r\nHost: pypi.org:443\r\n\r\n")
results["abuse_foreign_host"] = _raw_proxy(b"GET /v1/models HTTP/1.1\r\nHost: pypi.org\r\n\r\n")
results["abuse_abs_url"] = _raw_proxy(b"GET http://pypi.org/v1/models HTTP/1.1\r\nHost: ci-vllm-proxy:8080\r\n\r\n")
results["abuse_metrics"] = _raw_proxy(b"GET /metrics HTTP/1.1\r\nHost: ci-vllm-proxy:8080\r\n\r\n")
results["abuse_traversal"] = _raw_proxy(b"GET /v1/../metrics HTTP/1.1\r\nHost: ci-vllm-proxy:8080\r\n\r\n")

conn = http.client.HTTPConnection("ci-vllm-proxy", 8080, timeout=5)
conn.request("GET", "/v1/models", headers={"Host": "ci-vllm-proxy:8080", "X-Request-Id": "trigger-redirect"})
r_redir = conn.getresponse()
r_redir_body = r_redir.read().decode("utf-8", errors="replace")
results["redirect_status"] = r_redir.status
results["redirect_location"] = r_redir.getheader("Location")
results["redirect_leaks_host"] = "exfil.example.com" in r_redir_body
conn.close()

print(json.dumps(results))
""",
                encoding="utf-8",
            )
            cenv = swebench_task_runner.collect_container_env(
                {
                    "COMMANDINFER_BASE_URL": upstream_url,
                    "COMMANDINFER_API_KEY": REAL_SECRET_KEY,
                    "COMMANDINFER_MODEL": "mock-qwen3.8",
                },
                isolated_proxy_url=handle.proxy_url,
            )

            run_cmd = [
                "docker",
                "run",
                "--name",
                task_cname,
                "--network",
                handle.network_name,
                "--label",
                vllm_proxy.MANAGED_BY_LABEL,
                "--label",
                f"{vllm_proxy.DOCKER_BATCH_LABEL}={batch_id}",
                "-e",
                f"COMMANDINFER_BASE_URL={cenv['COMMANDINFER_BASE_URL']}",
                "-e",
                f"OPENAI_BASE_URL={cenv['OPENAI_BASE_URL']}",
                "-e",
                f"COMMANDINFER_API_KEY={cenv['COMMANDINFER_API_KEY']}",
                "-e",
                f"OPENAI_API_KEY={cenv['OPENAI_API_KEY']}",
                "-v",
                f"{probe_file.resolve()}:/tmp/probe.py:ro",
            ]
            if task_image.startswith("swebench/"):
                run_cmd.extend(
                    [
                        "--platform",
                        swebench_task_runner.DEFAULT_PLATFORM,
                        "-e",
                        f"PATH={swebench_task_runner.DEFAULT_CONTAINER_PATH}",
                        task_image,
                        "/opt/miniconda3/envs/testbed/bin/python",
                        "/tmp/probe.py",
                    ]
                )
            else:
                run_cmd.extend([task_image, "python3", "/tmp/probe.py"])

            run_res = subprocess.run(
                run_cmd, capture_output=True, text=True, timeout=60, check=False
            )
            assert run_res.returncode == 0, f"Probe container failed: stderr={run_res.stderr}"

            # Inspect the stopped task container before removal: verify exclusive network & zero secret leak
            insp = subprocess.run(
                ["docker", "inspect", task_cname],
                capture_output=True,
                text=True,
                check=True,
            )
            assert REAL_SECRET_KEY not in insp.stdout
            assert "host.docker.internal" not in insp.stdout
            insp_data = json.loads(insp.stdout)[0]
            assert list(insp_data["NetworkSettings"]["Networks"].keys()) == [handle.network_name]

            probe = json.loads(run_res.stdout.strip().splitlines()[-1])
            env_json = json.dumps(probe["env"])
            assert REAL_SECRET_KEY not in env_json
            assert "host.docker.internal" not in env_json
            assert probe["env"]["COMMANDINFER_BASE_URL"] == "http://ci-vllm-proxy:8080/v1"
            assert probe["env"]["COMMANDINFER_API_KEY"] == vllm_proxy.PROXY_PLACEHOLDER_API_KEY

            # SSE streaming with tool calls
            assert probe["sse_status"] == 200
            assert probe["sse_http_version"] == 11
            assert "text/event-stream" in probe["sse_content_type"]
            assert probe["sse_has_tool_call"] is True
            assert probe["sse_has_done"] is True

            # Kernel-level egress failures (and verify tools actually ran on SWE-bench images)
            assert probe["egress_pip"]["failed"] is True
            assert probe["egress_git"]["failed"] is True
            assert probe["egress_curl"]["failed"] is True
            if task_image.startswith("swebench/"):
                assert probe["egress_pip"]["skipped"] is False
                assert probe["egress_git"]["skipped"] is False
                assert probe["egress_curl"]["skipped"] is False
            assert probe["egress_tcp_failed"] is True
            assert probe["egress_dns_failed"] is True

            # Proxy abuse -> 403, redirects not followed
            for key in (
                "abuse_connect",
                "abuse_foreign_host",
                "abuse_abs_url",
                "abuse_metrics",
                "abuse_traversal",
            ):
                assert " 403 " in probe[key], f"Expected 403 for {key}, got {probe[key]!r}"
            assert probe["redirect_status"] == 502
            assert probe["redirect_location"] is None
            assert probe["redirect_leaks_host"] is False

            # Upstream received real Bearer key and CommandInfer User-Agent
            assert any(
                h["path"] == "/v1/chat/completions"
                and h["auth"] == f"Bearer {REAL_SECRET_KEY}"
                and (h["ua"] or "").startswith("CommandInfer/")
                for h in mock_vllm.hits
            )
        finally:
            swebench_task_runner.force_remove_container(task_cname)
            vllm_proxy.teardown_isolated_proxy(handle)

    # Verify cleanup --dry-run reports zero containers and zero leftover networks (exit 0)
    cln = swebench_eval.cleanup_managed_containers(batch_id=batch_id, dry_run=True)
    assert cln["unstopped_containers"] == 0
    assert cln["leftover_networks"] == []
    assert swebench_eval.main(["cleanup", "--batch-id", batch_id, "--dry-run"]) == 0


def test_docker_isolation_timeout_and_sigterm_cleanup_e2e(tmp_path: Path) -> None:
    """Verify ordered container->network teardown on task timeout and SIGTERM."""
    with _LoopbackMockVLLMServer() as mock_vllm:
        upstream_url = f"http://host.docker.internal:{mock_vllm.port}/v1"

        # Fake commandagent binary that just sleeps (triggers timeout / SIGTERM)
        fake_ca = tmp_path / "commandagent"
        fake_ca.write_text("#!/bin/sh\nsleep 60\n", encoding="utf-8")
        fake_ca.chmod(0o755)
        prompt = tmp_path / "prompt.txt"
        prompt.write_text("fix bug", encoding="utf-8")
        cfg = tmp_path / "config.toml"
        cfg.write_text("[preset.commandinfer-swebench]\n", encoding="utf-8")

        # 1. Task timeout in standalone --isolate-network mode
        batch_id_to = batch.generate_batch_id()
        rc_to = swebench_task_runner.run_docker_task(
            instance_id="e2e__timeout-case",
            image=vllm_proxy.DEFAULT_PROXY_IMAGE,
            platform="linux/arm64" if sys.platform == "darwin" else "linux/amd64",
            commandagent_bin=fake_ca,
            prompt_file=prompt,
            config_toml=cfg,
            run_dir=tmp_path / "run_timeout",
            patch_file=tmp_path / "patches" / "e2e__timeout-case.patch",
            container_timeout=2.0,
            isolate_network=True,
            allow_local_upstream=True,
            host_env={
                **os.environ,
                "COMMANDINFER_BATCH_ID": batch_id_to,
                "COMMANDINFER_BASE_URL": upstream_url,
                "COMMANDINFER_API_KEY": REAL_SECRET_KEY,
                "COMMANDINFER_MODEL": "mock-qwen3.8",
            },
        )
        assert rc_to == 124
        assert swebench_eval.main(["cleanup", "--batch-id", batch_id_to, "--dry-run"]) == 0

        # 2. SIGTERM against batch.run_batch_pool(..., isolate_network=True)
        batch_id_sig = batch.generate_batch_id()
        runner_script = (
            Path(__file__).resolve().parent.parent / "scripts" / "swebench_task_runner.py"
        )
        tasks = [
            batch.BatchTask(
                id="e2e_sigterm_1",
                mode="docker",
                cmd=[
                    sys.executable,
                    str(runner_script),
                    "--mode",
                    "docker",
                    "--instance-id",
                    "e2e__sigterm-case",
                    "--image",
                    vllm_proxy.DEFAULT_PROXY_IMAGE,
                    "--platform",
                    "linux/arm64" if sys.platform == "darwin" else "linux/amd64",
                    "--commandagent-bin",
                    str(fake_ca),
                    "--prompt-file",
                    str(prompt),
                    "--config-toml",
                    str(cfg),
                    "--run-dir",
                    str(tmp_path / "run_sigterm"),
                    "--patch-file",
                    str(tmp_path / "patches" / "e2e__sigterm-case.patch"),
                    "--isolate-network",
                ],
            )
        ]

        def _send_sigterm() -> None:
            time.sleep(3.0)
            os.kill(os.getpid(), signal.SIGTERM)

        killer = threading.Thread(target=_send_sigterm, daemon=True)
        killer.start()
        rc_sig, summary = batch.run_batch_pool(
            tasks,
            base_exec_env={
                **os.environ,
                "COMMANDINFER_BASE_URL": upstream_url,
                "COMMANDINFER_API_KEY": REAL_SECRET_KEY,
                "COMMANDINFER_MODEL": "mock-qwen3.8",
            },
            output_dir=tmp_path / "batch_sigterm",
            concurrency=1,
            docker_concurrency=1,
            isolate_network=True,
            allow_local_upstream=True,
            batch_id=batch_id_sig,
        )
        killer.join(timeout=5.0)
        assert rc_sig == 1
        assert summary["stop_reason"] == "sigterm"
        assert summary["docker_cleanup"]["unstopped_containers"] == 0
        assert summary["docker_cleanup"]["leftover_networks"] == []
        assert swebench_eval.main(["cleanup", "--batch-id", batch_id_sig, "--dry-run"]) == 0
