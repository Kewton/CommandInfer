"""Unit and loopback integration tests for CommandInfer <-> CommandKev Fast Signal Lane."""

from __future__ import annotations

import http.client
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from scripts.swebench_task_runner import collect_container_env
from scripts.vllm_proxy import (
    create_proxy_server,
    parse_upstream_url,
    validate_inbound_request,
)


class _MockHandler(BaseHTTPRequestHandler):
    seen_auth: list[str | None] = []
    seen_paths: list[tuple[str, str]] = []

    def log_message(self, format: str, *args: object) -> None:
        return

    def _reply(self) -> None:
        length = int(self.headers.get("Content-Length") or "0")
        body = self.rfile.read(length) if length > 0 else b""
        self.seen_auth.append(self.headers.get("Authorization"))
        self.seen_paths.append((self.command, self.path))
        payload = json.dumps({"ok": True, "path": self.path, "len": len(body)}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        self._reply()

    def do_POST(self) -> None:
        self._reply()

    def do_DELETE(self) -> None:
        self._reply()


def _start_mock() -> tuple[HTTPServer, int]:
    srv = HTTPServer(("127.0.0.1", 0), _MockHandler)
    port = int(srv.server_address[1])
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, port


def test_kev_routes_rejected_when_opt_in_disabled() -> None:
    ok, reason = validate_inbound_request(
        method="POST",
        raw_path="/v1/kev/score_spans",
        host_headers=["ci-vllm-proxy:8080"],
        allowed_hosts=frozenset({"ci-vllm-proxy", "localhost"}),
        allow_kev_routes=False,
    )
    assert ok is False
    assert reason == "route_not_allowlisted"


def test_proxy_forwards_kev_routes_without_leaking_vllm_api_key() -> None:
    _MockHandler.seen_auth.clear()
    _MockHandler.seen_paths.clear()
    llm_srv, llm_port = _start_mock()
    kev_srv, kev_port = _start_mock()

    proxy = create_proxy_server(
        listen_host="127.0.0.1",
        listen_port=0,
        upstream=parse_upstream_url(
            f"http://127.0.0.1:{llm_port}/v1",
            api_key="super-secret-llm-key",
            allow_local_http=True,
        ),
        kev_upstream=parse_upstream_url(
            f"http://127.0.0.1:{kev_port}",
            api_key="",
            allow_local_http=True,
        ),
        allowed_hosts=["127.0.0.1", "localhost"],
    )
    proxy_port = int(proxy.server_address[1])
    threading.Thread(target=proxy.serve_forever, daemon=True).start()

    try:
        for method, path, body in (
            ("GET", "/v1/kev/health", None),
            ("GET", "/v1/kev/metrics", None),
            ("POST", "/v1/kev/score_spans", b'{"intent":"x","spans":[]}'),
            ("POST", "/v1/kev/guard", b'{"proposed_action":"pytest"}'),
            ("POST", "/v1/kev/sessions/task-1/events", b'{"event_type":"action","text":"ok"}'),
            ("DELETE", "/v1/kev/sessions/task-1", None),
        ):
            conn = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=3.0)
            hdrs = {"Host": f"127.0.0.1:{proxy_port}", "Content-Type": "application/json"}
            conn.request(method, path, body=body, headers=hdrs)
            resp = conn.getresponse()
            data = json.loads(resp.read().decode("utf-8"))
            conn.close()
            assert resp.status == 200
            assert data["path"] == path

        # Secret LLM API key MUST NEVER be sent to Kev upstream
        assert all(a is None for a in _MockHandler.seen_auth)

        # Path traversal or non-allowlisted Kev path MUST still return 403
        for bad_path in ("/v1/kev/../admin", "/v1/kev/sessions/../../etc", "/v1/kev/unknown"):
            conn = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=3.0)
            conn.request("GET", bad_path, headers={"Host": f"127.0.0.1:{proxy_port}"})
            resp = conn.getresponse()
            resp.read()
            conn.close()
            assert resp.status == 403
    finally:
        proxy.shutdown()
        proxy.server_close()
        llm_srv.shutdown()
        llm_srv.server_close()
        kev_srv.shutdown()
        kev_srv.server_close()


def test_collect_container_env_feature_flag_gating() -> None:
    # Default OFF: zero KEV_* injected
    env_off = collect_container_env(
        {"COMMANDINFER_BASE_URL": "http://127.0.0.1:18000/v1", "KEV_BASE_URL": "http://127.0.0.1:18081"},
        isolated_proxy_url="http://ci-vllm-proxy:8080/v1",
        instance_id="pytest-dev__pytest-10051",
    )
    assert "KEV_ENABLED" not in env_off
    assert "KEV_BASE_URL" not in env_off

    # Opt-in ON: rewrites KEV_BASE_URL to proxy origin & populates KEV_SESSION_ID
    env_on = collect_container_env(
        {
            "COMMANDINFER_BASE_URL": "http://127.0.0.1:18000/v1",
            "KEV_ENABLED": "true",
            "KEV_BASE_URL": "http://127.0.0.1:18081",
        },
        isolated_proxy_url="http://ci-vllm-proxy:8080/v1",
        instance_id="pytest-dev__pytest-10051",
    )
    assert env_on["KEV_ENABLED"] == "true"
    assert env_on["KEV_BASE_URL"] == "http://ci-vllm-proxy:8080"
    assert env_on["KEV_SESSION_ID"] == "pytest-dev__pytest-10051"


def test_batch_isolated_proxy_forwards_kev_upstream_only_when_enabled(tmp_path) -> None:
    import sys

    import batch
    from scripts.vllm_proxy import IsolatedProxyHandle

    captured_calls: list[dict[str, object]] = []

    def _fake_proxy_starter(**kwargs: object) -> IsolatedProxyHandle:
        captured_calls.append(dict(kwargs))
        return IsolatedProxyHandle(
            network_name="ci-net-test",
            container_name="ci-proxy-test",
            proxy_alias="ci-vllm-proxy",
            proxy_url="http://ci-vllm-proxy:8080/v1",
        )

    tasks = [
        batch.BatchTask(
            id="t1",
            cmd=[sys.executable, "-c", "print('ok')"],
            mode="docker",
        )
    ]

    # 1. KEV_ENABLED unset: kev_upstream_url must NOT be forwarded even if KEV_UPSTREAM_URL is set
    out_off = tmp_path / "batch_off"
    rc_off, summary_off = batch.run_batch_pool(
        tasks,
        base_exec_env={
            "COMMANDINFER_BASE_URL": "https://example.proxy.runpod.net/v1",
            "COMMANDINFER_API_KEY": "secret-key",
            "KEV_UPSTREAM_URL": "http://127.0.0.1:18081",
        },
        output_dir=out_off,
        concurrency=1,
        isolate_network=True,
        docker_proxy_factory=_fake_proxy_starter,
        docker_proxy_teardown_fn=lambda _h: None,
        docker_cleanup_fn=lambda bid: {"batch_id": bid, "swept_container_ids": [], "unstopped_containers": 0},
    )
    assert rc_off == 0
    assert summary_off["kev_enabled"] is False
    assert len(captured_calls) == 1
    assert "kev_upstream_url" not in captured_calls[0]

    # 2. KEV_ENABLED=true: kev_upstream_url must be forwarded to the batch-scoped proxy starter
    captured_calls.clear()
    out_on = tmp_path / "batch_on"
    rc_on, summary_on = batch.run_batch_pool(
        tasks,
        base_exec_env={
            "COMMANDINFER_BASE_URL": "https://example.proxy.runpod.net/v1",
            "COMMANDINFER_API_KEY": "secret-key",
            "KEV_ENABLED": "true",
            "KEV_UPSTREAM_URL": "http://127.0.0.1:18081",
        },
        output_dir=out_on,
        concurrency=1,
        isolate_network=True,
        docker_proxy_factory=_fake_proxy_starter,
        docker_proxy_teardown_fn=lambda _h: None,
        docker_cleanup_fn=lambda bid: {"batch_id": bid, "swept_container_ids": [], "unstopped_containers": 0},
    )
    assert rc_on == 0
    assert summary_on["kev_enabled"] is True
    assert len(captured_calls) == 1
    assert captured_calls[0]["kev_upstream_url"] == "http://127.0.0.1:18081"
