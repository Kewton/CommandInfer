"""Unit and loopback integration tests for CommandInfer <-> CommandKev Fast Signal Lane."""

from __future__ import annotations

import http.client
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer

from scripts.swebench_task_runner import (
    build_kev_session_id,
    collect_container_env,
    delete_kev_session,
)
from commandinfer.vllm_proxy import (
    DEFAULT_KEV_UPSTREAM_TIMEOUT,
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
    session_id_re = re.compile(r"^[A-Za-z0-9._-]{1,128}$")

    # Default OFF: zero KEV_* injected (AC #4)
    env_off = collect_container_env(
        {
            "COMMANDINFER_BASE_URL": "http://127.0.0.1:18000/v1",
            "KEV_BASE_URL": "http://127.0.0.1:18081",
            "KEV_SESSION_ID": "ignored-when-off",
        },
        isolated_proxy_url="http://ci-vllm-proxy:8080/v1",
        instance_id="pytest-dev__pytest-10051",
    )
    assert not any(k.startswith("KEV_") for k in env_off)

    # Opt-in ON without KEV_SESSION_ID: rewrites KEV_BASE_URL & generates unique per-call session IDs (AC #1)
    base_on = {
        "COMMANDINFER_BASE_URL": "http://127.0.0.1:18000/v1",
        "KEV_ENABLED": "true",
        "KEV_BASE_URL": "http://127.0.0.1:18081",
    }
    env_on_1 = collect_container_env(
        base_on,
        isolated_proxy_url="http://ci-vllm-proxy:8080/v1",
        instance_id="pytest-dev__pytest-10051",
    )
    env_on_2 = collect_container_env(
        base_on,
        isolated_proxy_url="http://ci-vllm-proxy:8080/v1",
        instance_id="pytest-dev__pytest-10051",
    )
    assert env_on_1["KEV_ENABLED"] == "true"
    assert env_on_1["KEV_BASE_URL"] == "http://ci-vllm-proxy:8080"
    sid1 = env_on_1["KEV_SESSION_ID"]
    sid2 = env_on_2["KEV_SESSION_ID"]
    assert sid1 != sid2
    for sid in (sid1, sid2):
        assert sid.startswith("pytest-dev__pytest-10051-")
        assert session_id_re.match(sid)
        ok, reason = validate_inbound_request(
            method="POST",
            raw_path=f"/v1/kev/sessions/{sid}/events",
            host_headers=["ci-vllm-proxy:8080"],
            allowed_hosts=frozenset({"ci-vllm-proxy", "localhost"}),
            allow_kev_routes=True,
        )
        assert ok is True, reason

    # Whitespace-only KEV_SESSION_ID falls back to generated unique ID
    env_ws = collect_container_env(
        {**base_on, "KEV_SESSION_ID": "   "},
        isolated_proxy_url="http://ci-vllm-proxy:8080/v1",
        instance_id="pytest-dev__pytest-10051",
    )
    assert env_ws["KEV_SESSION_ID"].startswith("pytest-dev__pytest-10051-")
    assert session_id_re.match(env_ws["KEV_SESSION_ID"])

    # Explicit KEV_SESSION_ID is preserved verbatim (AC #3)
    env_explicit = collect_container_env(
        {**base_on, "KEV_SESSION_ID": "custom-session-42"},
        isolated_proxy_url="http://ci-vllm-proxy:8080/v1",
        instance_id="pytest-dev__pytest-10051",
    )
    assert env_explicit["KEV_SESSION_ID"] == "custom-session-42"

    # Long / uppercase / special-char instance IDs are sanitized and bounded to <= 128 chars
    long_id = "Org_Name/Repo-With Space!" + ("A" * 160)
    sanitized_sid = build_kev_session_id(long_id, unique_suffix="deadbeef")
    assert len(sanitized_sid) <= 128
    assert sanitized_sid.startswith("Org_Name-Repo-With-Space-")
    assert sanitized_sid.endswith("-deadbeef")
    assert session_id_re.match(sanitized_sid)
    ok, reason = validate_inbound_request(
        method="DELETE",
        raw_path=f"/v1/kev/sessions/{sanitized_sid}",
        host_headers=["ci-vllm-proxy:8080"],
        allowed_hosts=frozenset({"ci-vllm-proxy", "localhost"}),
        allow_kev_routes=True,
    )
    assert ok is True, reason


def test_delete_kev_session_best_effort_handles_success_and_errors() -> None:
    seen_deletes: list[str] = []

    class _DeleteHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_DELETE(self) -> None:
            seen_deletes.append(self.path)
            status = 500 if "fail" in self.path else 200
            body = b'{"ok":true}' if status == 200 else b'{"error":"boom"}'
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = HTTPServer(("127.0.0.1", 0), _DeleteHandler)
    port = int(srv.server_address[1])
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        assert (
            delete_kev_session(f"http://127.0.0.1:{port}/v1/kev", "django__django-10097-a1b2c3d4")
            is True
        )
        assert delete_kev_session(f"http://127.0.0.1:{port}", "django__django-10097-fail") is False
        assert seen_deletes == [
            "/v1/kev/sessions/django__django-10097-a1b2c3d4",
            "/v1/kev/sessions/django__django-10097-fail",
        ]
    finally:
        srv.shutdown()
        srv.server_close()

    # Connection error / unreachable server never raises
    assert delete_kev_session(f"http://127.0.0.1:{port}", "after-close", timeout=0.5) is False
    assert delete_kev_session("", "empty-url") is False


def test_batch_isolated_proxy_forwards_kev_upstream_only_when_enabled(tmp_path) -> None:
    import sys

    from commandinfer import batch
    from commandinfer.vllm_proxy import IsolatedProxyHandle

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
        docker_cleanup_fn=lambda bid: {
            "batch_id": bid,
            "swept_container_ids": [],
            "unstopped_containers": 0,
        },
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
        docker_cleanup_fn=lambda bid: {
            "batch_id": bid,
            "swept_container_ids": [],
            "unstopped_containers": 0,
        },
    )
    assert rc_on == 0
    assert summary_on["kev_enabled"] is True
    assert len(captured_calls) == 1
    assert captured_calls[0]["kev_upstream_url"] == "http://127.0.0.1:18081"


def test_kev_proxy_reuses_http11_keepalive_connection_and_recovers_from_stale_socket() -> None:
    seen_peers: list[tuple[str, int]] = []
    server_sockets: list[object] = []

    class _KeepAliveKevHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            return

        def _reply(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            if length > 0:
                self.rfile.read(length)
            seen_peers.append((self.client_address[0], int(self.client_address[1])))
            server_sockets.append(self.connection)
            payload = json.dumps({"ok": True, "path": self.path}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.wfile.write(payload)
            self.wfile.flush()

        def do_GET(self) -> None:
            self._reply()

        def do_POST(self) -> None:
            self._reply()

    llm_srv, llm_port = _start_mock()
    kev_srv = ThreadingHTTPServer(("127.0.0.1", 0), _KeepAliveKevHandler)
    kev_port = int(kev_srv.server_address[1])
    threading.Thread(target=kev_srv.serve_forever, daemon=True).start()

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
            timeout=DEFAULT_KEV_UPSTREAM_TIMEOUT,
            allow_local_http=True,
        ),
        allowed_hosts=["127.0.0.1", "localhost"],
    )
    proxy_port = int(proxy.server_address[1])
    threading.Thread(target=proxy.serve_forever, daemon=True).start()

    def _call_proxy(method: str, path: str, body: bytes | None = None) -> int:
        conn = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=3.0)
        try:
            hdrs = {"Host": f"127.0.0.1:{proxy_port}", "Content-Type": "application/json"}
            conn.request(method, path, body=body, headers=hdrs)
            resp = conn.getresponse()
            resp.read()
            return resp.status
        finally:
            conn.close()

    try:
        assert DEFAULT_KEV_UPSTREAM_TIMEOUT == 3.0
        # 3 sequential Kev calls MUST reuse the exact same upstream keep-alive TCP socket.
        assert _call_proxy("GET", "/v1/kev/health") == 200
        assert _call_proxy("POST", "/v1/kev/guard", b'{"proposed_action":"pytest"}') == 200
        assert _call_proxy("POST", "/v1/kev/sessions/t1/events", b'{"event_type":"action"}') == 200
        assert len(seen_peers) == 3
        assert len(set(seen_peers)) == 1

        # Simulate upstream idle-closing the pooled keep-alive socket on the server side.
        import socket

        last_sock = server_sockets[-1]
        assert isinstance(last_sock, socket.socket)
        try:
            last_sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        last_sock.close()

        # Next request MUST transparently discard the stale socket, reconnect once, and return 200.
        assert _call_proxy("POST", "/v1/kev/guard", b'{"proposed_action":"ls"}') == 200
        assert len(seen_peers) == 4
        assert len(set(seen_peers)) == 2
    finally:
        proxy.shutdown()
        proxy.server_close()
        assert proxy.kev_pool.empty()
        llm_srv.shutdown()
        llm_srv.server_close()
        kev_srv.shutdown()
        kev_srv.server_close()


def test_kev_proxy_retries_transient_connect_timeout_once_and_logs_phase(
    monkeypatch, capsys
) -> None:
    import time

    llm_srv, llm_port = _start_mock()

    slow_mode = {"sleep_s": 0.0}

    class _SlowableKevHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            if slow_mode["sleep_s"] > 0:
                time.sleep(slow_mode["sleep_s"])
            payload = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                self.wfile.write(payload)
                self.wfile.flush()
            except OSError:
                pass

    kev_srv = ThreadingHTTPServer(("127.0.0.1", 0), _SlowableKevHandler)
    kev_port = int(kev_srv.server_address[1])
    threading.Thread(target=kev_srv.serve_forever, daemon=True).start()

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
            timeout=0.2,
            allow_local_http=True,
        ),
        allowed_hosts=["127.0.0.1", "localhost"],
    )
    proxy_port = int(proxy.server_address[1])
    threading.Thread(target=proxy.serve_forever, daemon=True).start()

    real_connect = http.client.HTTPConnection.connect
    fail_budget = {"remaining": 1}
    kev_connect_calls = {"count": 0}

    def _flaky_connect(self: http.client.HTTPConnection) -> None:
        if self.port == kev_port:
            kev_connect_calls["count"] += 1
            if fail_budget["remaining"] > 0:
                fail_budget["remaining"] -= 1
                raise TimeoutError("simulated transient SYN drop")
        real_connect(self)

    monkeypatch.setattr(http.client.HTTPConnection, "connect", _flaky_connect)

    def _get_health() -> tuple[int, dict[str, object]]:
        conn = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=3.0)
        try:
            conn.request("GET", "/v1/kev/health", headers={"Host": f"127.0.0.1:{proxy_port}"})
            resp = conn.getresponse()
            body = json.loads(resp.read().decode("utf-8"))
            return resp.status, body
        finally:
            conn.close()

    try:
        # 1. Single transient connect timeout MUST recover transparently via 1 automatic retry.
        status, body = _get_health()
        assert status == 200
        assert body["ok"] is True
        assert kev_connect_calls["count"] == 2

        # 2. Persistent connect timeout MUST return 504 and log phase=connect + reused=false.
        capsys.readouterr()
        kev_connect_calls["count"] = 0
        fail_budget["remaining"] = 10
        status, body = _get_health()
        assert status == 504
        assert body["error"] == "upstream timeout"
        assert kev_connect_calls["count"] == 2
        err_connect = capsys.readouterr().err
        assert "UPSTREAM_TIMEOUT phase=connect ms=" in err_connect
        assert "reused=false" in err_connect

        # 3. Upstream slow response MUST return 504 and log phase=response (distinct from connect).
        fail_budget["remaining"] = 0
        slow_mode["sleep_s"] = 0.45
        status, body = _get_health()
        assert status == 504
        assert body["error"] == "upstream timeout"
        err_resp = capsys.readouterr().err
        assert "UPSTREAM_TIMEOUT phase=response ms=" in err_resp
    finally:
        slow_mode["sleep_s"] = 0.0
        proxy.shutdown()
        proxy.server_close()
        llm_srv.shutdown()
        llm_srv.server_close()
        kev_srv.shutdown()
        kev_srv.server_close()
