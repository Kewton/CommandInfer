"""Token-control plane and structured audit tests for ``vllm_proxy`` (Issue #52, Phase 2a)."""

from __future__ import annotations

import http.client
import io
import json
import os
import signal
import socket
import stat
import struct
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import pytest

from commandinfer import vllm_proxy

TOKEN_A = "tok-aaaaaaaaaa-01"
TOKEN_B = "tok-bbbbbbbbbb-02"
TOKEN_C = "tok-cccccccccc-03"
REAL_API_KEY = "real-upstream-api-key-secret-98765"


class _MockUpstreamServer(ThreadingHTTPServer):
    # Same listen backlog as the production proxy server (the default is 5).
    request_queue_size = 128


class MockUpstream:
    """Threaded 127.0.0.1 mock upstream with swappable per-request responder."""

    def __init__(self) -> None:
        self.hits: list[dict[str, Any]] = []
        self.lock = threading.Lock()
        self.responder: Callable[[BaseHTTPRequestHandler, dict[str, Any]], None] | None = None
        owner = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:
                return

            def _handle(self) -> None:
                length = int(self.headers.get("Content-Length") or "0")
                body = self.rfile.read(length) if length > 0 else b""
                rec = {
                    "method": self.command,
                    "path": self.path,
                    "auth": self.headers.get("Authorization"),
                    "host": self.headers.get("Host"),
                    "user_agent": self.headers.get("User-Agent"),
                    "request_id": self.headers.get("X-Request-Id"),
                    "body": body.decode("utf-8", "replace"),
                }
                with owner.lock:
                    owner.hits.append(rec)
                    responder = owner.responder
                if responder is not None:
                    responder(self, rec)
                    return
                payload = json.dumps({"ok": True, "path": self.path}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(payload)
                self.wfile.flush()
                self.close_connection = True

            def do_GET(self) -> None:
                self._handle()

            def do_POST(self) -> None:
                self._handle()

            def do_DELETE(self) -> None:
                self._handle()

        self._server = _MockUpstreamServer(("127.0.0.1", 0), _Handler)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=1.0)


def _default_responder(handler: BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
    payload = json.dumps({"ok": True, "path": rec["path"]}).encode("utf-8")
    handler.send_response(200)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(payload)))
    handler.send_header("Connection", "close")
    handler.end_headers()
    handler.wfile.write(payload)
    handler.wfile.flush()
    handler.close_connection = True


def _start_proxy(
    upstream_cfg: vllm_proxy.UpstreamConfig,
    *,
    audit: vllm_proxy.ProxyAuditConfig | None = None,
    kev_upstream: vllm_proxy.UpstreamConfig | None = None,
    listen_host: str = "127.0.0.1",
    allowed_hosts: tuple[str, ...] = ("ci-vllm-proxy",),
) -> tuple[vllm_proxy._VLLMProxyServer, int]:
    server = vllm_proxy.create_proxy_server(
        listen_host=listen_host,
        listen_port=0,
        upstream=upstream_cfg,
        allowed_hosts=list(allowed_hosts),
        kev_upstream=kev_upstream,
        audit=audit,
    )
    port = int(server.server_address[1])
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
    )
    thread.start()
    return server, port


def _stop_proxy(server: vllm_proxy._VLLMProxyServer) -> None:
    server.shutdown()
    server.server_close()


def _send(
    port: int,
    *,
    host: str = "127.0.0.1",
    method: str = "GET",
    path: str = "/v1/models",
    token: str | None = None,
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
    conn: http.client.HTTPConnection | None = None,
    keep_connection: bool = False,
    timeout: float = 5.0,
) -> tuple[int, bytes, dict[str, str], http.client.HTTPConnection]:
    own_conn = conn is None
    if own_conn:
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
    assert conn is not None
    request_headers: dict[str, str] = {"Host": "ci-vllm-proxy"}
    if headers:
        request_headers.update(headers)
    if token is not None:
        request_headers["Authorization"] = f"Bearer {token}"
    if body is not None:
        request_headers.setdefault("Content-Type", "application/json")
    try:
        conn.request(method, path, body=body, headers=request_headers)
        resp = conn.getresponse()
        data = resp.read()
        response_headers = {key.lower(): value for key, value in resp.getheaders()}
        status = resp.status
    finally:
        if own_conn and not keep_connection:
            conn.close()
    return status, data, response_headers, conn


def _raw_http(port: int, payload: bytes, *, host: str = "127.0.0.1", timeout: float = 5.0) -> bytes:
    with socket.create_connection((host, port), timeout=timeout) as sock:
        sock.sendall(payload)
        chunks: list[bytes] = []
        while True:
            try:
                data = sock.recv(65536)
            except (TimeoutError, OSError):
                break
            if not data:
                break
            chunks.append(data)
        return b"".join(chunks)


def _raw_request_bytes(
    method: str,
    target: str,
    *,
    token: str | None = None,
    host: str = "ci-vllm-proxy",
) -> bytes:
    lines = [f"{method} {target} HTTP/1.1", f"Host: {host}", "Connection: close"]
    if token is not None:
        lines.append(f"Authorization: Bearer {token}")
    lines.append("")
    return ("\r\n".join(lines) + "\r\n").encode("ascii")


def _raw_status(raw: bytes) -> int:
    first = raw.split(b"\r\n", 1)[0]
    parts = first.split(b" ", 2)
    return int(parts[1])


def _entry(token_id: str, job_id: str, attempt: int, container_ip: str) -> dict[str, Any]:
    return {
        "token_id": token_id,
        "job_id": job_id,
        "attempt": attempt,
        "container_ip": container_ip,
    }


def _table_payload(
    generation: int,
    entries: dict[str, dict[str, Any]],
    *,
    updated_at: str = "2026-12-22T00:00:00Z",
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "generation": generation,
        "updated_at": updated_at,
        "tokens": entries,
    }


def _write_text_atomic(path: Path, text: str, *, fixed_mtime_ns: int | None = None) -> None:
    tmp = path.parent / (path.name + ".next.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.chmod(tmp, 0o600)
    if fixed_mtime_ns is not None:
        os.utime(tmp, ns=(fixed_mtime_ns, fixed_mtime_ns))
    os.replace(tmp, path)


def _write_tokens_atomic(
    path: Path,
    payload: dict[str, Any],
    *,
    fixed_mtime_ns: int | None = None,
) -> None:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    _write_text_atomic(path, text, fixed_mtime_ns=fixed_mtime_ns)


def _read_raw_stats(stats_dir: Path) -> dict[str, Any] | None:
    path = stats_dir / "stats.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _wait_for_attempt(
    stats_dir: Path,
    token_id: str,
    predicate: Callable[[dict[str, Any]], bool],
    *,
    timeout: float = 2.0,
    interval: float = 0.01,
) -> dict[str, Any] | None:
    deadline = time.monotonic() + timeout
    while True:
        data = _read_raw_stats(stats_dir)
        if isinstance(data, dict):
            attempts = data.get("attempts")
            if isinstance(attempts, dict) and isinstance(attempts.get(token_id), dict):
                if predicate(attempts[token_id]):
                    return data
        if time.monotonic() >= deadline:
            return None
        time.sleep(interval)


def _stats_counters(**overrides: int) -> dict[str, int]:
    counters = {field_name: 0 for field_name in vllm_proxy.AUDIT_COUNTER_FIELDS}
    counters.update(overrides)
    return counters


def _wait_for_stats(
    stats_dir: Path,
    predicate: Callable[[dict[str, Any]], bool],
    *,
    timeout: float = 2.0,
    interval: float = 0.01,
) -> dict[str, Any] | None:
    deadline = time.monotonic() + timeout
    while True:
        data = _read_raw_stats(stats_dir)
        if isinstance(data, dict) and predicate(data):
            return data
        if time.monotonic() >= deadline:
            return None
        time.sleep(interval)


def test_audit_opt_in_disabled_preserves_legacy_proxy_and_cmd_defaults() -> None:
    upstream = MockUpstream()
    try:
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key="legacy-real-key",
            allow_local_http=True,
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=None)
        try:
            status, _, headers, _ = _send(proxy_port, method="GET", path="/v1/models")
            assert status == 200
            assert headers["connection"] == "close"
            assert upstream.hits[-1]["auth"] == "Bearer legacy-real-key"

            hits_before = len(upstream.hits)
            status, _, _, _ = _send(proxy_port, method="GET", path="/admin")
            assert status == 403
            assert len(upstream.hits) == hits_before
        finally:
            _stop_proxy(server)

        cmd = vllm_proxy.build_proxy_docker_create_cmd(
            container_name="ci-proxy-test",
            upstream_url="https://example.invalid/v1",
        )
        pids_index = cmd.index("--pids-limit")
        assert cmd[pids_index + 1] == "128"
        assert "commandinfer.mode=swebench" in cmd
        assert "commandinfer.mode=queue" not in cmd
        assert not any(arg.startswith("VLLM_PROXY_TOKENS_FILE=") for arg in cmd)
        assert "--user" not in cmd

        custom = vllm_proxy.build_proxy_docker_create_cmd(
            container_name="ci-proxy-test",
            upstream_url="https://example.invalid/v1",
            pids_limit=64,
        )
        assert custom[custom.index("--pids-limit") + 1] == "64"
    finally:
        upstream.close()


def test_tokens_file_reloads_on_same_second_atomic_replacements(tmp_path: Path) -> None:
    upstream = MockUpstream()
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    stats_dir = tmp_path / "stats"
    tokens_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        fixed_mtime_ns = 1_700_000_000_123_456_789
        payload_gen_1 = _table_payload(
            1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}
        )
        payload_gen_2 = _table_payload(
            2, {TOKEN_B: _entry("tid-b-0002", "job-b-0002", 2, "127.0.0.1")}
        )
        payload_gen_3 = _table_payload(
            3, {TOKEN_C: _entry("tid-c-0003", "job-c-0003", 3, "127.0.0.1")}
        )
        texts = [
            json.dumps(payload, sort_keys=True, separators=(",", ":"))
            for payload in (payload_gen_1, payload_gen_2, payload_gen_3)
        ]
        assert len({len(text) for text in texts}) == 1

        _write_tokens_atomic(tokens_file, payload_gen_1, fixed_mtime_ns=fixed_mtime_ns)
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            table_poll_seconds=60.0,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
        try:
            assert _send(proxy_port, token=TOKEN_A)[0] == 200
            assert len(upstream.hits) == 1

            _write_tokens_atomic(tokens_file, payload_gen_2, fixed_mtime_ns=fixed_mtime_ns)
            assert tokens_file.stat().st_mtime_ns == fixed_mtime_ns
            assert _send(proxy_port, token=TOKEN_B)[0] == 200
            assert _send(proxy_port, token=TOKEN_A)[0] == 403
            assert len(upstream.hits) == 2

            _write_tokens_atomic(tokens_file, payload_gen_3, fixed_mtime_ns=fixed_mtime_ns)
            assert tokens_file.stat().st_mtime_ns == fixed_mtime_ns
            assert _send(proxy_port, token=TOKEN_C)[0] == 200
            assert _send(proxy_port, token=TOKEN_B)[0] == 403
            assert len(upstream.hits) == 3
        finally:
            _stop_proxy(server)
    finally:
        upstream.close()


def test_broken_or_regressing_tokens_tables_fail_closed_with_503(tmp_path: Path) -> None:
    upstream = MockUpstream()
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    stats_dir = tmp_path / "stats"
    tokens_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            table_poll_seconds=60.0,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
        try:
            assert _send(proxy_port, token=TOKEN_A)[0] == 503
            assert len(upstream.hits) == 0
            raw_stats = _read_raw_stats(stats_dir)
            assert raw_stats is not None and raw_stats["table_state"] == "missing"
            assert vllm_proxy.read_proxy_stats(stats_dir / "stats.json") is None

            _write_tokens_atomic(
                tokens_file,
                _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
            )
            assert _send(proxy_port, token=TOKEN_A)[0] == 200
            assert len(upstream.hits) == 1

            _write_text_atomic(tokens_file, "{not-json")
            assert _send(proxy_port, token=TOKEN_A)[0] == 503
            assert len(upstream.hits) == 1
            raw_stats = _read_raw_stats(stats_dir)
            assert raw_stats is not None
            assert raw_stats["table_state"] == "invalid"
            assert raw_stats["totals"]["rejected_403"] == 0

            duplicate_key_text = (
                '{"schema_version":1,"generation":2,"updated_at":"x","tokens":{'
                f'"{TOKEN_A}":{{"token_id":"tid-a","job_id":"job-a","attempt":1,'
                '"container_ip":"127.0.0.1"},'
                f'"{TOKEN_A}":{{"token_id":"tid-b","job_id":"job-b","attempt":2,'
                '"container_ip":"127.0.0.2"}}}}'
            )
            _write_text_atomic(tokens_file, duplicate_key_text)
            assert _send(proxy_port, token=TOKEN_A)[0] == 503

            _write_tokens_atomic(
                tokens_file,
                _table_payload(
                    3,
                    {
                        TOKEN_A: _entry("tid-dup", "job-a", 1, "127.0.0.1"),
                        TOKEN_B: _entry("tid-dup", "job-b", 2, "127.0.0.2"),
                    },
                ),
            )
            assert _send(proxy_port, token=TOKEN_A)[0] == 503

            _write_tokens_atomic(
                tokens_file,
                _table_payload(
                    4,
                    {
                        TOKEN_A: _entry("tid-a", "job-dup", 1, "127.0.0.1"),
                        TOKEN_B: _entry("tid-b", "job-dup", 1, "127.0.0.2"),
                    },
                ),
            )
            assert _send(proxy_port, token=TOKEN_A)[0] == 503

            _write_tokens_atomic(
                tokens_file,
                _table_payload(
                    5,
                    {
                        TOKEN_A: _entry("tid-a", "job-a", 1, "127.0.0.1"),
                        TOKEN_B: _entry("tid-b", "job-b", 2, "127.0.0.1"),
                    },
                ),
            )
            assert _send(proxy_port, token=TOKEN_A)[0] == 503
            assert len(upstream.hits) == 1

            _write_tokens_atomic(
                tokens_file,
                _table_payload(6, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
            )
            assert _send(proxy_port, token=TOKEN_A)[0] == 200
            assert len(upstream.hits) == 2

            _write_tokens_atomic(
                tokens_file,
                _table_payload(5, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
            )
            assert _send(proxy_port, token=TOKEN_A)[0] == 503
            raw_stats = _read_raw_stats(stats_dir)
            assert raw_stats is not None

            _write_tokens_atomic(
                tokens_file,
                _table_payload(7, {TOKEN_B: _entry("tid-b-0002", "job-b-0002", 2, "127.0.0.1")}),
            )
            assert _send(proxy_port, token=TOKEN_B)[0] == 200
            assert len(upstream.hits) == 3

            _write_tokens_atomic(
                tokens_file,
                _table_payload(7, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
            )
            assert _send(proxy_port, token=TOKEN_B)[0] == 503

            _write_tokens_atomic(
                tokens_file,
                _table_payload(7, {TOKEN_B: _entry("tid-b-0002", "job-b-0002", 2, "127.0.0.1")}),
            )
            assert _send(proxy_port, token=TOKEN_B)[0] == 200
            assert len(upstream.hits) == 4

            tokens_file.unlink()
            assert _send(proxy_port, token=TOKEN_B)[0] == 503
            raw_stats = _read_raw_stats(stats_dir)
            assert raw_stats is not None and raw_stats["table_state"] == "missing"
            assert len(upstream.hits) == 4

            _write_tokens_atomic(
                tokens_file,
                _table_payload(8, {TOKEN_B: _entry("tid-b-0002", "job-b-0002", 2, "127.0.0.1")}),
            )
            assert _send(proxy_port, token=TOKEN_B)[0] == 200
            assert len(upstream.hits) == 5
        finally:
            _stop_proxy(server)
    finally:
        upstream.close()


def test_parallel_clients_auth_attribution_and_forbidden_requests(tmp_path: Path) -> None:
    upstream = MockUpstream()
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    stats_dir = tmp_path / "stats"
    tokens_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        _write_tokens_atomic(
            tokens_file,
            _table_payload(
                1,
                {
                    TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1"),
                    TOKEN_C: _entry("tid-c-0003", "job-c-0003", 3, "10.0.0.9"),
                },
            ),
        )
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            table_poll_seconds=60.0,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit, listen_host="::")
        try:
            assert _send(proxy_port, token=TOKEN_A, method="GET", path="/v1/models")[0] == 200
            assert (
                _send(
                    proxy_port,
                    token=TOKEN_A,
                    method="POST",
                    path="/v1/chat/completions",
                    body=b'{"model":"m"}',
                )[0]
                == 200
            )
            # Unregistered token from a known job-attempt IP -> attributed to that attempt.
            assert _send(proxy_port, token=TOKEN_B, host="127.0.0.1")[0] == 403
            # Missing token from a known job-attempt IP -> attributed to that attempt.
            assert _send(proxy_port, host="127.0.0.1")[0] == 403
            # Valid token from a mismatched source IP -> 403, not credited to the token owner.
            assert _send(proxy_port, token=TOKEN_A, host="::1")[0] == 403
            # Unknown source IP (::1 has no active attempt) -> unattributed.
            assert _send(proxy_port, host="::1")[0] == 403
            # Valid token C from a known different IP -> source IP attribution, not owner C.
            assert _send(proxy_port, token=TOKEN_C, host="127.0.0.1")[0] == 403

            forbidden_paths = [
                _raw_request_bytes("GET", "/admin", token=TOKEN_A),
                _raw_request_bytes("CONNECT", "example.com:443", token=TOKEN_A),
                _raw_request_bytes("GET", "/v1/../admin", token=TOKEN_A),
                _raw_request_bytes("GET", "/admin"),
            ]
            for raw_request in forbidden_paths:
                raw_response = _raw_http(proxy_port, raw_request)
                assert _raw_status(raw_response) == 403
                assert REAL_API_KEY.encode() not in raw_response

            assert (
                _send(
                    proxy_port,
                    token=TOKEN_A,
                    method="POST",
                    path="/v1/responses",
                    body=b'{"model":"m"}',
                )[0]
                == 200
            )
            assert len(upstream.hits) == 3

            raw_stats = _wait_for_stats(
                stats_dir,
                lambda data: (
                    data.get("attempts", {}).get("tid-a-0001", {}).get("allowed_requests") == 3
                    and data.get("attempts", {})
                    .get("tid-a-0001", {})
                    .get("inference_requests_provisional")
                    == 2
                    and data.get("attempts", {}).get("tid-a-0001", {}).get("rejected_403") == 7
                    and data.get("unattributed", {}).get("rejected_403") == 2
                ),
            )
            assert raw_stats is not None
            attempt_a = raw_stats["attempts"]["tid-a-0001"]
            attempt_c = raw_stats["attempts"]["tid-c-0003"]
            assert attempt_a["allowed_requests"] == 3
            assert attempt_a["inference_requests"] is None
            assert attempt_a["inference_requests_provisional"] == 2
            assert attempt_a["rejected_403"] == 7
            assert attempt_c["allowed_requests"] == 0
            assert attempt_c["inference_requests_provisional"] == 0
            assert attempt_c["rejected_403"] == 0
            assert raw_stats["unattributed"]["rejected_403"] == 2
            assert vllm_proxy.read_proxy_stats(stats_dir / "stats.json") is None

            _write_tokens_atomic(
                tokens_file,
                _table_payload(
                    2,
                    {
                        TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1"),
                        TOKEN_B: _entry("tid-b-0002", "job-b-0002", 2, "::1"),
                        TOKEN_C: _entry("tid-c-0003", "job-c-0003", 3, "10.0.0.9"),
                    },
                ),
            )

            tasks: list[tuple[str, str, int | None, str, str, bytes | None]] = []
            for _ in range(10):
                tasks.append(
                    (
                        "127.0.0.1",
                        "POST",
                        None,
                        "/v1/chat/completions",
                        TOKEN_A,
                        b'{"model":"m"}',
                    )
                )
            for _ in range(6):
                tasks.append(("::1", "POST", None, "/v1/responses", TOKEN_B, b'{"model":"m"}'))
            for _ in range(4):
                tasks.append(("::1", "GET", None, "/v1/models", TOKEN_A, None))
            for _ in range(4):
                tasks.append(("127.0.0.1", "GET", None, "/v1/models", None, None))
            for _ in range(3):
                tasks.append(("::1", "GET", None, "/v1/models", "unregistered-token", None))

            def _run(
                item: tuple[str, str, int | None, str, str | None, bytes | None],
            ) -> int:
                host, method, _unused, path, token, body = item
                return _send(
                    proxy_port, host=host, method=method, path=path, token=token, body=body
                )[0]

            with ThreadPoolExecutor(max_workers=12) as pool:
                statuses = list(pool.map(_run, tasks))

            expected_statuses = [200] * 16 + [403] * 11
            assert sorted(statuses) == sorted(expected_statuses)
            assert len(upstream.hits) == 19

            raw_stats = _wait_for_stats(
                stats_dir,
                lambda data: (
                    data.get("attempts", {}).get("tid-a-0001", {}).get("allowed_requests") == 13
                    and data.get("attempts", {})
                    .get("tid-a-0001", {})
                    .get("inference_requests_provisional")
                    == 12
                    and data.get("attempts", {}).get("tid-a-0001", {}).get("rejected_403") == 11
                    and data.get("attempts", {}).get("tid-b-0002", {}).get("allowed_requests") == 6
                    and data.get("attempts", {})
                    .get("tid-b-0002", {})
                    .get("inference_requests_provisional")
                    == 6
                    and data.get("attempts", {}).get("tid-b-0002", {}).get("rejected_403") == 7
                    and data.get("attempts", {}).get("tid-c-0003", {}).get("rejected_403") == 0
                    and data.get("unattributed", {}).get("rejected_403") == 2
                ),
            )
            assert raw_stats is not None
            attempt_a = raw_stats["attempts"]["tid-a-0001"]
            attempt_b = raw_stats["attempts"]["tid-b-0002"]
            attempt_c = raw_stats["attempts"]["tid-c-0003"]
            assert attempt_a["allowed_requests"] == 13
            assert attempt_a["inference_requests_provisional"] == 12
            assert attempt_a["rejected_403"] == 11
            assert attempt_b["allowed_requests"] == 6
            assert attempt_b["inference_requests_provisional"] == 6
            assert attempt_b["rejected_403"] == 7
            assert attempt_c["allowed_requests"] == 0
            assert attempt_c["inference_requests_provisional"] == 0
            assert attempt_c["rejected_403"] == 0
            assert raw_stats["unattributed"]["rejected_403"] == 2

            stats_text = (stats_dir / "stats.json").read_text(encoding="utf-8")
            for secret in (TOKEN_A, TOKEN_B, TOKEN_C, REAL_API_KEY):
                assert secret not in stats_text
            assert "tid-a-0001" in stats_text
        finally:
            _stop_proxy(server)
    finally:
        upstream.close()


def test_inference_requests_counting_separates_models_kev_and_upstream_errors(
    tmp_path: Path,
) -> None:
    vllm_upstream = MockUpstream()
    kev_upstream = MockUpstream()

    def _vllm_responder(handler: BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
        if rec["request_id"] == "upstream-500":
            payload = b'{"error":"boom"}'
            handler.send_response(500)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(payload)))
            handler.send_header("Connection", "close")
            handler.end_headers()
            handler.wfile.write(payload)
            handler.wfile.flush()
            handler.close_connection = True
            return
        if rec["request_id"] == "drop":
            handler.close_connection = True
            try:
                handler.connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                handler.connection.close()
            except OSError:
                pass
            return
        if rec["request_id"] == "redirect":
            handler.send_response(302)
            handler.send_header("Location", "https://evil-exfil.example.com/steal")
            handler.send_header("Content-Length", "0")
            handler.send_header("Connection", "close")
            handler.end_headers()
            handler.close_connection = True
            return
        _default_responder(handler, rec)

    vllm_upstream.responder = _vllm_responder
    try:
        tokens_file = tmp_path / "ctrl" / "tokens.json"
        stats_dir = tmp_path / "stats"
        tokens_file.parent.mkdir(parents=True, exist_ok=True)
        _write_tokens_atomic(
            tokens_file,
            _table_payload(
                1,
                {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")},
            ),
        )
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{vllm_upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        kev_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{kev_upstream.port}",
            api_key="",
            timeout=vllm_proxy.DEFAULT_KEV_UPSTREAM_TIMEOUT,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            table_poll_seconds=60.0,
            approved_upstream_addrs=[f"127.0.0.1:{vllm_upstream.port}"],
            approved_kev_upstream_addrs=[f"127.0.0.1:{kev_upstream.port}"],
        )
        server, proxy_port = _start_proxy(upstream_cfg, kev_upstream=kev_cfg, audit=audit)
        try:
            assert _send(proxy_port, token=TOKEN_A, method="GET", path="/v1/models")[0] == 200
            assert (
                _send(
                    proxy_port,
                    token=TOKEN_A,
                    method="POST",
                    path="/v1/chat/completions",
                    body=b'{"model":"m"}',
                )[0]
                == 200
            )
            assert (
                _send(
                    proxy_port,
                    token=TOKEN_A,
                    method="POST",
                    path="/v1/responses",
                    body=b'{"model":"m"}',
                )[0]
                == 200
            )
            assert (
                _send(
                    proxy_port,
                    token=TOKEN_A,
                    method="POST",
                    path="/v1/kev/score_spans",
                    body=b'{"intent":"x","spans":[]}',
                )[0]
                == 200
            )
            assert _send(proxy_port, token=TOKEN_A, method="GET", path="/v1/kev/health")[0] == 200
            assert (
                _send(
                    proxy_port,
                    token=TOKEN_A,
                    method="POST",
                    path="/v1/chat/completions",
                    headers={"X-Request-Id": "upstream-500"},
                    body=b'{"model":"m"}',
                )[0]
                == 500
            )
            assert (
                _send(
                    proxy_port,
                    token=TOKEN_A,
                    method="POST",
                    path="/v1/chat/completions",
                    headers={"X-Request-Id": "drop"},
                    body=b'{"model":"m"}',
                )[0]
                == 502
            )
            redirect_status, _, redirect_headers, _ = _send(
                proxy_port,
                token=TOKEN_A,
                method="POST",
                path="/v1/chat/completions",
                headers={"X-Request-Id": "redirect"},
                body=b'{"model":"m"}',
            )
            assert redirect_status == 502
            assert "location" not in redirect_headers
            assert _send(proxy_port, token=TOKEN_A, method="GET", path="/admin")[0] == 403

            raw_stats = _wait_for_stats(
                stats_dir,
                lambda data: (
                    data.get("attempts", {}).get("tid-a-0001", {}).get("allowed_requests") == 8
                    and data.get("attempts", {})
                    .get("tid-a-0001", {})
                    .get("inference_requests_provisional")
                    == 2
                    and data.get("attempts", {}).get("tid-a-0001", {}).get("kev_requests") == 2
                    and data.get("attempts", {}).get("tid-a-0001", {}).get("rejected_403") == 1
                    and data.get("attempts", {}).get("tid-a-0001", {}).get("rejected_redirect") == 1
                    and data.get("attempts", {}).get("tid-a-0001", {}).get("upstream_error") == 2
                ),
            )
            assert raw_stats is not None
            attempt = raw_stats["attempts"]["tid-a-0001"]
            assert attempt["inference_requests"] is None
            assert attempt["inference_requests_provisional"] == 2
            assert attempt["kev_requests"] == 2
            assert attempt["rejected_403"] == 1
            assert attempt["rejected_redirect"] == 1
            assert attempt["upstream_error"] == 2
            assert attempt["upstream_timeout"] == 0
            assert attempt["bytes_in"] > 0
            assert attempt["bytes_out"] > 0
            assert raw_stats["unattributed"]["rejected_403"] == 0
            assert len(vllm_upstream.hits) == 6
            assert len(kev_upstream.hits) == 2
        finally:
            _stop_proxy(server)
    finally:
        vllm_upstream.close()
        kev_upstream.close()


def test_client_disconnect_counted_separately_and_inference_not_retracted(
    tmp_path: Path,
) -> None:
    upstream = MockUpstream()
    started = threading.Event()
    release = threading.Event()

    def _responder(handler: BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
        if rec["request_id"] != "stream-close":
            _default_responder(handler, rec)
            return
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
        handler.send_header("Transfer-Encoding", "chunked")
        handler.send_header("Connection", "close")
        handler.end_headers()
        first = b'data: {"delta":"first"}\n\n'
        handler.wfile.write(f"{len(first):x}\r\n".encode("ascii") + first + b"\r\n")
        handler.wfile.flush()
        started.set()
        release.wait(timeout=5.0)
        try:
            for _ in range(8):
                chunk = b"x" * (128 * 1024)
                handler.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                handler.wfile.flush()
            handler.wfile.write(b"0\r\n\r\n")
            handler.wfile.flush()
        except OSError:
            pass
        handler.close_connection = True

    upstream.responder = _responder
    try:
        tokens_file = tmp_path / "ctrl" / "tokens.json"
        stats_dir = tmp_path / "stats"
        tokens_file.parent.mkdir(parents=True, exist_ok=True)
        _write_tokens_atomic(
            tokens_file,
            _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
        )
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            table_poll_seconds=60.0,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
        try:
            body = b'{"model":"m","stream":true}'
            request = (
                "POST /v1/chat/completions HTTP/1.1\r\n"
                "Host: ci-vllm-proxy\r\n"
                f"Authorization: Bearer {TOKEN_A}\r\n"
                "X-Request-Id: stream-close\r\n"
                "Content-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\n"
                "Connection: keep-alive\r\n\r\n"
            ).encode("ascii") + body
            client_sock = socket.create_connection(("127.0.0.1", proxy_port), timeout=5.0)
            client_sock.sendall(request)
            partial = b""
            while b"data:" not in partial:
                data = client_sock.recv(4096)
                if not data:
                    break
                partial += data
            assert started.wait(timeout=3.0)
            client_sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            client_sock.close()
            release.set()
            data = _wait_for_attempt(
                stats_dir,
                "tid-a-0001",
                lambda att: att["client_disconnect"] >= 1,
                timeout=3.0,
            )
            assert data is not None
            attempt = data["attempts"]["tid-a-0001"]
            assert attempt["client_disconnect"] == 1
            assert attempt["inference_requests_provisional"] == 1
            assert attempt["upstream_error"] == 0
        finally:
            release.set()
            _stop_proxy(server)
    finally:
        upstream.close()


def test_revocation_finalizes_stats_atomically_without_secret_leakage(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    upstream = MockUpstream()
    try:
        tokens_file = tmp_path / "ctrl" / "tokens.json"
        stats_dir = tmp_path / "stats"
        tokens_file.parent.mkdir(parents=True, exist_ok=True)
        _write_tokens_atomic(
            tokens_file,
            _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
        )
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            table_poll_seconds=0.02,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
        try:
            assert (
                _send(
                    proxy_port,
                    token=TOKEN_A,
                    method="POST",
                    path="/v1/chat/completions",
                    body=b'{"model":"m"}',
                )[0]
                == 200
            )
            assert len(upstream.hits) == 1
            raw_stats = _wait_for_attempt(
                stats_dir,
                "tid-a-0001",
                lambda att: att["inference_requests_provisional"] == 1,
                timeout=2.0,
            )
            assert raw_stats is not None
            attempt = raw_stats["attempts"]["tid-a-0001"]
            assert attempt["finalized"] is False
            assert attempt["inference_requests"] is None
            assert attempt["inference_requests_provisional"] == 1
            assert vllm_proxy.read_proxy_stats(stats_dir / "stats.json") is None

            new_generation = vllm_proxy.revoke_proxy_token(tokens_file, token=TOKEN_A)
            assert new_generation == 2

            data = vllm_proxy.wait_for_finalized_proxy_stats(
                stats_dir / "stats.json",
                token_id="tid-a-0001",
                expected_generation=2,
                timeout=2.0,
                poll_interval=0.02,
            )
            assert data is not None
            attempt = data["attempts"]["tid-a-0001"]
            assert attempt["finalized"] is True
            assert attempt["finalized_generation"] == 2
            assert attempt["inference_requests"] == 1
            assert attempt["inference_requests_provisional"] == 1
            assert attempt["allowed_requests"] == 1
            assert attempt["rejected_403"] == 0

            stats_path = stats_dir / "stats.json"
            assert stat.S_IMODE(stats_path.stat().st_mode) == 0o600
            assert stat.S_IMODE(tokens_file.stat().st_mode) == 0o600
            assert stat.S_IMODE(tokens_file.parent.stat().st_mode) == 0o700
            stats_text = stats_path.read_text(encoding="utf-8")
            assert TOKEN_A not in stats_text
            assert REAL_API_KEY not in stats_text
            assert "tid-a-0001" in stats_text

            captured = capsys.readouterr()
            assert TOKEN_A not in captured.err
            assert REAL_API_KEY not in captured.err

            status, _, _, _ = _send(
                proxy_port,
                token=TOKEN_A,
                method="POST",
                path="/v1/chat/completions",
                body=b'{"model":"m"}',
            )
            assert status == 403
            assert len(upstream.hits) == 1

            raw_after = _read_raw_stats(stats_dir)
            assert raw_after is not None
            attempt_after = raw_after["attempts"]["tid-a-0001"]
            assert attempt_after["finalized"] is True
            assert attempt_after["inference_requests"] == 1
            assert attempt_after["rejected_403"] == 0
            assert raw_after["unattributed"]["rejected_403"] == 1
            assert raw_after["totals"]["rejected_403"] == 1
            assert raw_after["totals"]["inference_requests"] == 1
        finally:
            _stop_proxy(server)
    finally:
        upstream.close()


def test_keepalive_connection_reauth_after_revocation_and_attribution(tmp_path: Path) -> None:
    upstream = MockUpstream()
    try:
        tokens_file = tmp_path / "ctrl" / "tokens.json"
        stats_dir = tmp_path / "stats"
        tokens_file.parent.mkdir(parents=True, exist_ok=True)
        _write_tokens_atomic(
            tokens_file,
            _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
        )
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            table_poll_seconds=60.0,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
        try:
            conn = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=5.0)
            status, _, headers, conn = _send(
                proxy_port,
                conn=conn,
                keep_connection=True,
                token=TOKEN_A,
                method="POST",
                path="/v1/chat/completions",
                body=b'{"model":"m"}',
            )
            assert status == 200
            assert headers["connection"] == "keep-alive"
            assert len(upstream.hits) == 1
            first_state = _wait_for_attempt(
                stats_dir,
                "tid-a-0001",
                lambda att: att["inference_requests_provisional"] == 1,
                timeout=2.0,
            )
            assert first_state is not None

            _write_tokens_atomic(tokens_file, _table_payload(2, {}))
            status, _, _, conn = _send(
                proxy_port,
                conn=conn,
                keep_connection=True,
                token=TOKEN_A,
                method="POST",
                path="/v1/chat/completions",
                body=b'{"model":"m"}',
            )
            assert status == 403
            conn.close()
            assert len(upstream.hits) == 1

            raw_stats = _wait_for_stats(
                stats_dir,
                lambda data: (
                    data.get("attempts", {}).get("tid-a-0001", {}).get("rejected_403") == 0
                    and data.get("attempts", {}).get("tid-a-0001", {}).get("finalized") is False
                    and data.get("unattributed", {}).get("rejected_403") == 1
                ),
            )
            assert raw_stats is not None
            attempt = raw_stats["attempts"]["tid-a-0001"]
            assert attempt["rejected_403"] == 0
            assert attempt["finalized"] is False
            assert raw_stats["unattributed"]["rejected_403"] == 1

            server.audit.finalize_for_shutdown(timeout=0.5)
            data = vllm_proxy.read_proxy_stats(
                stats_dir / "stats.json", token_id="tid-a-0001", expected_generation=2
            )
            assert data is not None
            attempt = data["attempts"]["tid-a-0001"]
            assert attempt["finalized"] is True
            assert attempt["finalized_generation"] == 2
            assert attempt["inference_requests"] == 1
            assert attempt["rejected_403"] == 0
        finally:
            _stop_proxy(server)
    finally:
        upstream.close()


def test_inflight_revocation_grace_cuts_and_does_not_double_count(tmp_path: Path) -> None:
    upstream = MockUpstream()
    started = threading.Event()
    release = threading.Event()

    def _responder(handler: BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
        if rec["request_id"] != "block":
            _default_responder(handler, rec)
            return
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
        handler.send_header("Transfer-Encoding", "chunked")
        handler.send_header("Connection", "close")
        handler.end_headers()
        chunk = b'data: {"delta":"first"}\n\n'
        try:
            handler.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
            handler.wfile.flush()
        except OSError:
            pass
        started.set()
        release.wait(timeout=5.0)
        try:
            handler.wfile.write(b"0\r\n\r\n")
            handler.wfile.flush()
        except OSError:
            pass
        handler.close_connection = True

    upstream.responder = _responder
    try:
        tokens_file = tmp_path / "ctrl" / "tokens.json"
        stats_dir = tmp_path / "stats"
        tokens_file.parent.mkdir(parents=True, exist_ok=True)
        _write_tokens_atomic(
            tokens_file,
            _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
        )
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            revoke_grace_seconds=0.4,
            table_poll_seconds=0.02,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
        original_result: dict[str, Any] = {}

        def _original_request() -> None:
            try:
                status, _, _, _ = _send(
                    proxy_port,
                    token=TOKEN_A,
                    method="POST",
                    path="/v1/chat/completions",
                    headers={"X-Request-Id": "block"},
                    body=b'{"model":"m","stream":true}',
                    timeout=5.0,
                )
                original_result["status"] = status
            except Exception as exc:  # noqa: BLE001 - cut connection is expected
                original_result["error"] = type(exc).__name__

        try:
            original_thread = threading.Thread(target=_original_request, daemon=True)
            original_thread.start()
            assert started.wait(timeout=3.0)
            provisional = _wait_for_attempt(
                stats_dir,
                "tid-a-0001",
                lambda att: att["inference_requests_provisional"] == 1,
                timeout=2.0,
            )
            assert provisional is not None
            assert len(upstream.hits) == 1

            _write_tokens_atomic(tokens_file, _table_payload(2, {}))

            status, _, _, _ = _send(
                proxy_port,
                token=TOKEN_A,
                method="POST",
                path="/v1/chat/completions",
                body=b'{"model":"m"}',
            )
            assert status == 403
            assert len(upstream.hits) == 1

            in_grace = _wait_for_stats(
                stats_dir,
                lambda data: (
                    data.get("attempts", {}).get("tid-a-0001", {}).get("rejected_403") == 0
                    and data.get("attempts", {}).get("tid-a-0001", {}).get("finalized") is False
                    and data.get("unattributed", {}).get("rejected_403") == 1
                ),
            )
            assert in_grace is not None
            assert in_grace["attempts"]["tid-a-0001"]["rejected_403"] == 0
            assert in_grace["attempts"]["tid-a-0001"]["finalized"] is False
            assert in_grace["unattributed"]["rejected_403"] == 1

            data = vllm_proxy.wait_for_finalized_proxy_stats(
                stats_dir / "stats.json",
                token_id="tid-a-0001",
                expected_generation=2,
                timeout=3.0,
                poll_interval=0.02,
            )
            assert data is not None
            original_thread.join(timeout=2.0)
            release.set()
            assert not original_thread.is_alive()
            attempt = data["attempts"]["tid-a-0001"]
            assert attempt["finalized"] is True
            assert attempt["inference_requests"] == 1
            assert attempt["inference_requests_provisional"] == 1
            assert attempt["rejected_403"] == 0
            assert attempt["allowed_requests"] == 1
            assert data["unattributed"]["rejected_403"] == 1
            assert len(upstream.hits) == 1

            status, _, _, _ = _send(
                proxy_port,
                token=TOKEN_A,
                method="POST",
                path="/v1/chat/completions",
                body=b'{"model":"m"}',
            )
            assert status == 403
            assert len(upstream.hits) == 1
            final_raw = _read_raw_stats(stats_dir)
            assert final_raw is not None
            attempt_final = final_raw["attempts"]["tid-a-0001"]
            assert attempt_final["inference_requests"] == 1
            assert attempt_final["rejected_403"] == 0
            assert final_raw["unattributed"]["rejected_403"] == 2
        finally:
            release.set()
            _stop_proxy(server)
    finally:
        upstream.close()


def test_ip_reuse_and_unattributed_attribution(tmp_path: Path) -> None:
    upstream = MockUpstream()
    try:
        tokens_file = tmp_path / "ctrl" / "tokens.json"
        stats_dir = tmp_path / "stats"
        tokens_file.parent.mkdir(parents=True, exist_ok=True)
        _write_tokens_atomic(
            tokens_file,
            _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
        )
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            table_poll_seconds=0.02,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
        try:
            assert (
                _send(
                    proxy_port,
                    token=TOKEN_A,
                    method="POST",
                    path="/v1/chat/completions",
                    body=b'{"model":"m"}',
                )[0]
                == 200
            )
            assert len(upstream.hits) == 1

            first_state = _wait_for_attempt(
                stats_dir,
                "tid-a-0001",
                lambda att: att["inference_requests_provisional"] == 1,
                timeout=2.0,
            )
            assert first_state is not None

            _write_tokens_atomic(
                tokens_file,
                _table_payload(
                    2,
                    {TOKEN_B: _entry("tid-b-0002", "job-b-0002", 1, "127.0.0.1")},
                ),
            )
            assert (
                _send(
                    proxy_port,
                    token=TOKEN_B,
                    method="POST",
                    path="/v1/chat/completions",
                    body=b'{"model":"m"}',
                )[0]
                == 200
            )
            assert len(upstream.hits) == 2
            assert _send(proxy_port, host="127.0.0.1")[0] == 403
            # Revoked token A from the reused IP belongs to the current active attempt B,
            # never the finalized old attempt A.
            assert _send(proxy_port, token=TOKEN_A, host="127.0.0.1")[0] == 403
            assert len(upstream.hits) == 2

            data_a = vllm_proxy.wait_for_finalized_proxy_stats(
                stats_dir / "stats.json",
                token_id="tid-a-0001",
                expected_generation=2,
                timeout=2.0,
                poll_interval=0.02,
            )
            assert data_a is not None
            old_attempt = data_a["attempts"]["tid-a-0001"]
            assert old_attempt["finalized"] is True
            assert old_attempt["finalized_generation"] == 2
            assert old_attempt["inference_requests"] == 1
            assert old_attempt["rejected_403"] == 0

            raw_running = _wait_for_stats(
                stats_dir,
                lambda data: (
                    data.get("attempts", {}).get("tid-b-0002", {}).get("allowed_requests") == 1
                    and data.get("attempts", {})
                    .get("tid-b-0002", {})
                    .get("inference_requests_provisional")
                    == 1
                    and data.get("attempts", {}).get("tid-b-0002", {}).get("rejected_403") == 2
                    and data.get("attempts", {}).get("tid-b-0002", {}).get("finalized") is False
                ),
            )
            assert raw_running is not None
            new_attempt = raw_running["attempts"]["tid-b-0002"]
            assert new_attempt["finalized"] is False
            assert new_attempt["allowed_requests"] == 1
            assert new_attempt["inference_requests_provisional"] == 1
            assert new_attempt["rejected_403"] == 2

            server.audit.finalize_for_shutdown(timeout=0.5)
            data_b = vllm_proxy.read_proxy_stats(
                stats_dir / "stats.json", token_id="tid-b-0002", expected_generation=2
            )
            assert data_b is not None
            new_final = data_b["attempts"]["tid-b-0002"]
            assert new_final["finalized"] is True
            assert new_final["inference_requests"] == 1
            assert new_final["rejected_403"] == 2
            assert data_b["totals"]["inference_requests"] == 2
            stats_text = (stats_dir / "stats.json").read_text(encoding="utf-8")
            assert TOKEN_A not in stats_text
            assert TOKEN_B not in stats_text
        finally:
            _stop_proxy(server)
    finally:
        upstream.close()


def test_upstream_pinning_ignores_dns_re_resolution_and_redirects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream = MockUpstream()

    def _responder(handler: BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
        if rec["request_id"] == "redirect":
            handler.send_response(302)
            handler.send_header("Location", "https://evil-exfil.example.com/steal")
            handler.send_header("Content-Length", "0")
            handler.send_header("Connection", "close")
            handler.end_headers()
            handler.close_connection = True
            return
        _default_responder(handler, rec)

    upstream.responder = _responder
    real_getaddrinfo = socket.getaddrinfo
    calls: list[tuple[str, Any]] = []

    def _fake_getaddrinfo(host: Any, port: Any, *args: Any, **kwargs: Any) -> Any:
        calls.append((str(host), port))
        if str(host) == "host.docker.internal":
            return [
                (
                    socket.AF_INET,
                    socket.SOCK_STREAM,
                    socket.IPPROTO_TCP,
                    "",
                    ("10.255.255.1", int(port)),
                )
            ]
        return real_getaddrinfo(host, port, *args, **kwargs)

    try:
        tokens_file = tmp_path / "ctrl" / "tokens.json"
        stats_dir = tmp_path / "stats"
        tokens_file.parent.mkdir(parents=True, exist_ok=True)
        _write_tokens_atomic(
            tokens_file,
            _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
        )
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://host.docker.internal:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            table_poll_seconds=60.0,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo)
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
        try:
            status, _, _, _ = _send(
                proxy_port,
                token=TOKEN_A,
                method="POST",
                path="/v1/chat/completions",
                body=b'{"model":"m"}',
            )
            assert status == 200
            assert len(upstream.hits) == 1
            assert upstream.hits[-1]["host"] == f"host.docker.internal:{upstream.port}"
            assert upstream.hits[-1]["auth"] == f"Bearer {REAL_API_KEY}"
            assert not any(host == "host.docker.internal" for host, _ in calls)

            hits_before = len(upstream.hits)
            status, _, headers, _ = _send(
                proxy_port,
                token=TOKEN_A,
                method="POST",
                path="/v1/chat/completions",
                headers={"X-Request-Id": "redirect"},
                body=b'{"model":"m"}',
            )
            assert status == 502
            assert "location" not in headers
            assert len(upstream.hits) == hits_before + 1

            raw_response = _raw_http(
                proxy_port,
                _raw_request_bytes("GET", "http://evil.example/v1/models", token=TOKEN_A),
            )
            assert _raw_status(raw_response) == 403
            assert len(upstream.hits) == hits_before + 1

            raw_stats = _wait_for_stats(
                stats_dir,
                lambda data: (
                    data.get("attempts", {})
                    .get("tid-a-0001", {})
                    .get("inference_requests_provisional")
                    == 1
                    and data.get("attempts", {}).get("tid-a-0001", {}).get("rejected_redirect") == 1
                ),
            )
            assert raw_stats is not None
            assert raw_stats["attempts"]["tid-a-0001"]["inference_requests_provisional"] == 1
            assert raw_stats["attempts"]["tid-a-0001"]["rejected_redirect"] == 1
        finally:
            _stop_proxy(server)
    finally:
        upstream.close()


def test_startup_validation_rejects_missing_auth_geometry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    upstream = MockUpstream()
    try:
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key="",
            allow_local_http=True,
        )
        with pytest.raises(ValueError):
            vllm_proxy.create_proxy_server(
                listen_host="127.0.0.1",
                listen_port=0,
                upstream=upstream_cfg,
                audit=vllm_proxy.ProxyAuditConfig(
                    tokens_file=tokens_file,
                    approved_upstream_addrs=None,
                ),
            )

        assert (
            vllm_proxy.main(
                [
                    "--upstream",
                    f"http://127.0.0.1:{upstream.port}/v1",
                    "--allow-local-upstream",
                    "--require-token-auth",
                ]
            )
            == 2
        )
        assert (
            vllm_proxy.main(
                [
                    "--upstream",
                    f"http://127.0.0.1:{upstream.port}/v1",
                    "--allow-local-upstream",
                    "--tokens-file",
                    str(tokens_file),
                    "--ctrl-dir",
                    str(tokens_file.parent),
                ]
            )
            == 2
        )
        assert (
            vllm_proxy.main(
                [
                    "--upstream",
                    f"http://127.0.0.1:{upstream.port}/v1",
                    "--allow-local-upstream",
                    "--tokens-file",
                    str(tokens_file),
                ]
            )
            == 2
        )
        assert (
            vllm_proxy.main(
                [
                    "--upstream",
                    f"http://127.0.0.1:{upstream.port}/v1",
                    "--allow-local-upstream",
                    "--stats-dir",
                    str(tmp_path / "stats"),
                ]
            )
            == 2
        )
    finally:
        upstream.close()


def test_main_sigterm_finalizes_stats_atomically_without_secrets(tmp_path: Path) -> None:
    upstream = MockUpstream()
    try:
        tokens_file = tmp_path / "ctrl" / "tokens.json"
        stats_dir = tmp_path / "stats"
        tokens_file.parent.mkdir(parents=True, exist_ok=True)
        _write_tokens_atomic(
            tokens_file,
            _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
        )
        port_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        port_sock.bind(("127.0.0.1", 0))
        proxy_port = int(port_sock.getsockname()[1])
        port_sock.close()
        env = dict(os.environ)
        env["COMMANDINFER_API_KEY"] = REAL_API_KEY
        proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "from commandinfer.vllm_proxy import main; raise SystemExit(main())",
                "--upstream",
                f"http://127.0.0.1:{upstream.port}/v1",
                "--listen-host",
                "127.0.0.1",
                "--listen-port",
                str(proxy_port),
                "--allow-local-upstream",
                "--tokens-file",
                str(tokens_file),
                "--stats-dir",
                str(stats_dir),
                "--approved-upstream-addrs",
                f"127.0.0.1:{upstream.port}",
                "--revoke-grace-seconds",
                "0.5",
                "--table-poll-seconds",
                "0.05",
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            deadline = time.monotonic() + 5.0
            last_error: Exception | None = None
            while time.monotonic() < deadline:
                try:
                    status, _, _, _ = _send(
                        proxy_port,
                        token=TOKEN_A,
                        method="POST",
                        path="/v1/chat/completions",
                        body=b'{"model":"m"}',
                        timeout=1.0,
                    )
                    if status == 200:
                        break
                except Exception as exc:  # noqa: BLE001 - startup polling
                    last_error = exc
                time.sleep(0.05)
            else:
                raise AssertionError(
                    f"proxy subprocess did not start: {last_error}"
                ) from last_error

            assert len(upstream.hits) == 1
            proc.send_signal(signal.SIGTERM)
            stdout, stderr = proc.communicate(timeout=10.0)
            assert proc.returncode == 0, stderr
            assert TOKEN_A not in stdout and TOKEN_A not in stderr
            assert REAL_API_KEY not in stdout and REAL_API_KEY not in stderr

            data = vllm_proxy.read_proxy_stats(
                stats_dir / "stats.json", token_id="tid-a-0001", expected_generation=1
            )
            assert data is not None
            attempt = data["attempts"]["tid-a-0001"]
            assert attempt["finalized"] is True
            assert attempt["finalized_generation"] == 1
            assert attempt["inference_requests"] == 1
            stats_text = (stats_dir / "stats.json").read_text(encoding="utf-8")
            assert TOKEN_A not in stats_text
            assert REAL_API_KEY not in stats_text
            assert stat.S_IMODE((stats_dir / "stats.json").stat().st_mode) == 0o600
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5.0)
    finally:
        upstream.close()


def test_restart_preserves_previous_finalized_attempts_without_zeroing(
    tmp_path: Path,
) -> None:
    upstream = MockUpstream()
    try:
        tokens_file = tmp_path / "ctrl" / "tokens.json"
        stats_dir = tmp_path / "stats"
        tokens_file.parent.mkdir(parents=True, exist_ok=True)
        vllm_proxy.ensure_proxy_stats_dir(stats_dir)
        _write_tokens_atomic(
            tokens_file,
            _table_payload(
                2,
                {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")},
            ),
        )
        old_counters = _stats_counters(
            allowed_requests=7,
            inference_requests=7,
            bytes_in=100,
            bytes_out=200,
        )
        old_attempt = {
            "token_id": "tid-old-0000",
            "job_id": "job-old",
            "attempt": 1,
            "container_ip": "127.0.0.9",
            "generation": 1,
            "finalized": True,
            "finalized_generation": 1,
            "inference_requests": 7,
            "inference_requests_provisional": 7,
            **{k: v for k, v in old_counters.items() if k != "inference_requests"},
        }
        previous_stats = {
            "schema_version": 1,
            "loaded_generation": 1,
            "table_state": "ok",
            "totals": dict(old_counters),
            "attempts": {"tid-old-0000": old_attempt},
            "unattributed": _stats_counters(),
            "finalized": True,
            "finalized_generation": 1,
        }
        _write_text_atomic(stats_dir / "stats.json", json.dumps(previous_stats))
        os.chmod(stats_dir / "stats.json", 0o600)

        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            table_poll_seconds=0.02,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
        try:
            assert (
                _send(
                    proxy_port,
                    token=TOKEN_A,
                    method="POST",
                    path="/v1/chat/completions",
                    body=b'{"model":"m"}',
                )[0]
                == 200
            )
            current = _wait_for_attempt(
                stats_dir,
                "tid-a-0001",
                lambda att: att["inference_requests_provisional"] == 1,
                timeout=2.0,
            )
            assert current is not None
            assert current["attempts"]["tid-old-0000"]["finalized"] is True
            assert current["attempts"]["tid-old-0000"]["inference_requests"] == 7

            server.audit.finalize_for_shutdown(timeout=0.5)
            data = vllm_proxy.read_proxy_stats(stats_dir / "stats.json", expected_generation=2)
            assert data is not None
            assert data["attempts"]["tid-old-0000"]["finalized"] is True
            assert data["attempts"]["tid-old-0000"]["inference_requests"] == 7
            assert data["attempts"]["tid-a-0001"]["finalized"] is True
            assert data["attempts"]["tid-a-0001"]["finalized_generation"] == 2
            assert data["attempts"]["tid-a-0001"]["inference_requests"] == 1
            assert data["totals"]["inference_requests"] == 8
            assert stat.S_IMODE((stats_dir / "stats.json").stat().st_mode) == 0o600
        finally:
            _stop_proxy(server)
    finally:
        upstream.close()


def test_read_proxy_stats_returns_none_for_unfinalized_corrupt_or_stale(tmp_path: Path) -> None:
    stats_path = tmp_path / "stats.json"
    attempt_base = {
        "token_id": "tid-a-0001",
        "job_id": "job-a",
        "attempt": 1,
        "container_ip": "127.0.0.1",
        "generation": 3,
        "finalized": True,
        "finalized_generation": 3,
        "allowed_requests": 2,
        "inference_requests": 1,
        "inference_requests_provisional": 1,
        "rejected_403": 0,
        "rejected_redirect": 0,
        "upstream_timeout": 0,
        "upstream_error": 0,
        "client_disconnect": 0,
        "kev_requests": 0,
        "bytes_in": 10,
        "bytes_out": 20,
    }
    counters = {
        "allowed_requests": 2,
        "inference_requests": 1,
        "rejected_403": 0,
        "rejected_redirect": 0,
        "upstream_timeout": 0,
        "upstream_error": 0,
        "client_disconnect": 0,
        "kev_requests": 0,
        "bytes_in": 10,
        "bytes_out": 20,
    }
    finalized_payload = {
        "schema_version": 1,
        "loaded_generation": 3,
        "table_state": "ok",
        "totals": counters,
        "attempts": {"tid-a-0001": attempt_base},
        "unattributed": {
            key: 0
            for key in attempt_base
            if key.endswith(("_requests", "_403", "_redirect", "_timeout", "_error", "_disconnect"))
        },
        "finalized": True,
        "finalized_generation": 3,
    }
    # Fill unattributed counters with the real counter names.
    finalized_payload["unattributed"] = {
        "allowed_requests": 0,
        "inference_requests": 0,
        "rejected_403": 0,
        "rejected_redirect": 0,
        "upstream_timeout": 0,
        "upstream_error": 0,
        "client_disconnect": 0,
        "kev_requests": 0,
        "bytes_in": 0,
        "bytes_out": 0,
    }
    _write_text_atomic(stats_path, json.dumps(finalized_payload))
    assert vllm_proxy.read_proxy_stats(stats_path) is not None
    assert vllm_proxy.read_proxy_stats(stats_path, token_id="tid-a-0001") is not None
    assert (
        vllm_proxy.read_proxy_stats(stats_path, expected_generation=3, token_id="tid-a-0001")
        is not None
    )
    assert vllm_proxy.read_proxy_stats(stats_path, expected_generation=4) is None
    assert vllm_proxy.read_proxy_stats(stats_path, token_id="missing") is None
    assert vllm_proxy.read_proxy_stats(tmp_path / "missing.json") is None

    unfinalized_attempt = dict(attempt_base)
    unfinalized_attempt["finalized"] = False
    unfinalized_attempt["finalized_generation"] = None
    unfinalized_attempt["inference_requests"] = None
    unfinalized_attempt["inference_requests_provisional"] = 2
    unfinalized_payload = dict(finalized_payload)
    unfinalized_payload["attempts"] = {"tid-a-0001": unfinalized_attempt}
    unfinalized_payload["finalized"] = False
    unfinalized_payload["finalized_generation"] = None
    _write_text_atomic(stats_path, json.dumps(unfinalized_payload))
    assert vllm_proxy.read_proxy_stats(stats_path) is None
    assert vllm_proxy.read_proxy_stats(stats_path, token_id="tid-a-0001") is None

    corrupt_attempt = dict(attempt_base)
    corrupt_attempt["inference_requests"] = None
    corrupt_payload = dict(finalized_payload)
    corrupt_payload["attempts"] = {"tid-a-0001": corrupt_attempt}
    _write_text_atomic(stats_path, json.dumps(corrupt_payload))
    assert vllm_proxy.read_proxy_stats(stats_path) is None

    missing_field_attempt = dict(attempt_base)
    missing_field_attempt.pop("job_id")
    missing_field_payload = dict(finalized_payload)
    missing_field_payload["attempts"] = {"tid-a-0001": missing_field_attempt}
    _write_text_atomic(stats_path, json.dumps(missing_field_payload))
    assert vllm_proxy.read_proxy_stats(stats_path) is None

    invalid_table_payload = dict(finalized_payload)
    invalid_table_payload["table_state"] = "invalid"
    _write_text_atomic(stats_path, json.dumps(invalid_table_payload))
    assert vllm_proxy.read_proxy_stats(stats_path) is None
    assert vllm_proxy.read_proxy_stats(stats_path, token_id="tid-a-0001") is None

    missing_table_payload = dict(finalized_payload)
    missing_table_payload["table_state"] = "missing"
    _write_text_atomic(stats_path, json.dumps(missing_table_payload))
    assert vllm_proxy.read_proxy_stats(stats_path) is None

    _write_text_atomic(stats_path, "{broken-json")
    assert vllm_proxy.read_proxy_stats(stats_path) is None

    _write_text_atomic(
        stats_path,
        '{"schema_version":1,"schema_version":1,"loaded_generation":1,"table_state":"ok",'
        '"totals":{},"attempts":{},"unattributed":{},"finalized":true}',
    )
    assert vllm_proxy.read_proxy_stats(stats_path) is None

    assert vllm_proxy.wait_for_finalized_proxy_stats(stats_path, timeout=0.02) is None


def test_host_token_registry_serializes_concurrent_updates_and_permissions(
    tmp_path: Path,
) -> None:
    ctrl_dir = tmp_path / "ctrl"
    stats_dir = tmp_path / "stats"
    vllm_proxy.ensure_proxy_control_dir(ctrl_dir)
    vllm_proxy.ensure_proxy_stats_dir(stats_dir)
    assert stat.S_IMODE(ctrl_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(stats_dir.stat().st_mode) == 0o700
    tokens_file = ctrl_dir / "tokens.json"

    registrations: list[vllm_proxy.RegisteredProxyToken] = []

    def _register(index: int) -> vllm_proxy.RegisteredProxyToken:
        return vllm_proxy.register_proxy_token(
            tokens_file,
            job_id=f"job-{index}",
            attempt=index,
            container_ip=f"127.0.1.{index + 1}",
            token_id=f"tid-{index}",
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        registrations = list(pool.map(_register, range(16)))

    table = vllm_proxy.read_proxy_tokens(tokens_file)
    assert table.generation == 16
    assert len(table.tokens) == 16
    assert stat.S_IMODE(tokens_file.stat().st_mode) == 0o600
    all_tokens = {reg.token for reg in registrations}
    assert all_tokens == set(table.tokens)
    assert all("tok" not in repr(reg) or reg.token not in repr(reg) for reg in registrations)
    assert all(reg.token not in repr(reg) for reg in registrations)

    def _revoke(index: int) -> int:
        return vllm_proxy.revoke_proxy_token(tokens_file, token_id=f"tid-{index}")

    with ThreadPoolExecutor(max_workers=8) as pool:
        generations = list(pool.map(_revoke, range(8)))
    assert len(set(generations)) == 8
    table = vllm_proxy.read_proxy_tokens(tokens_file)
    assert table.generation == 24
    assert len(table.tokens) == 8
    assert all(
        entry.token_id not in {f"tid-{i}" for i in range(8)} for entry in table.tokens.values()
    )

    process_tokens_file = tmp_path / "ctrl_proc" / "tokens.json"
    process_tokens_file.parent.mkdir(parents=True, exist_ok=True)
    script = (
        "import sys\n"
        "from commandinfer.vllm_proxy import register_proxy_token\n"
        "path = sys.argv[1]\n"
        "worker = int(sys.argv[2])\n"
        "count = int(sys.argv[3])\n"
        "for i in range(count):\n"
        "    register_proxy_token(\n"
        "        path,\n"
        "        job_id=f'job-{worker}-{i}',\n"
        "        attempt=i,\n"
        "        container_ip=f'127.0.2.{worker * 10 + i + 1}',\n"
        "        token_id=f'tid-{worker}-{i}',\n"
        "    )\n"
    )
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", script, str(process_tokens_file), str(worker), "3"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for worker in range(3)
    ]
    for proc in procs:
        stdout, stderr = proc.communicate(timeout=15.0)
        assert proc.returncode == 0, stderr
    process_table = vllm_proxy.read_proxy_tokens(process_tokens_file)
    assert process_table.generation == 9
    assert len(process_table.tokens) == 9


def test_build_proxy_docker_create_cmd_control_mounts_user_and_queue_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctrl_dir = vllm_proxy.ensure_proxy_control_dir(tmp_path / "ctrl")
    stats_dir = vllm_proxy.ensure_proxy_stats_dir(tmp_path / "stats")
    tokens_file = ctrl_dir / "tokens.json"
    registration = vllm_proxy.register_proxy_token(
        tokens_file,
        job_id="job-queue",
        attempt=1,
        container_ip="172.18.0.5",
        token_id="tid-queue-1",
    )
    owner_uid, owner_gid = ctrl_dir.stat().st_uid, ctrl_dir.stat().st_gid
    assert tokens_file.stat().st_uid == owner_uid
    assert stats_dir.stat().st_uid == owner_uid

    cmd = vllm_proxy.build_proxy_docker_create_cmd(
        container_name="ci-proxy-queue",
        upstream_url="https://example.invalid/v1",
        has_api_key=True,
        pids_limit=96,
        mode="queue",
        drain_id="drain-42",
        ctrl_dir=ctrl_dir,
        stats_dir=stats_dir,
        require_token_auth=True,
        approved_upstream_addrs=["127.0.0.1:8000"],
        revoke_grace_seconds=2.5,
    )
    assert cmd[cmd.index("--pids-limit") + 1] == "96"
    assert cmd[cmd.index("--user") + 1] == f"{owner_uid}:{owner_gid}"
    assert f"{ctrl_dir.resolve()}:/run/ci-proxy-ctrl:ro" in cmd
    assert f"{stats_dir.resolve()}:/run/ci-proxy-stats:rw" in cmd
    assert "VLLM_PROXY_TOKENS_FILE=/run/ci-proxy-ctrl/tokens.json" in cmd
    assert "VLLM_PROXY_STATS_DIR=/run/ci-proxy-stats" in cmd
    assert "VLLM_PROXY_REQUIRE_TOKEN_AUTH=1" in cmd
    assert "VLLM_PROXY_APPROVED_UPSTREAM_ADDRS=127.0.0.1:8000" in cmd
    assert "VLLM_PROXY_REVOKE_GRACE_SECONDS=2.5" in cmd
    assert "commandinfer.mode=queue" in cmd
    assert "commandinfer.drain_id=drain-42" in cmd
    assert "commandinfer.mode=swebench" not in cmd
    assert "COMMANDINFER_API_KEY" in cmd
    joined = " ".join(cmd)
    assert registration.token not in joined
    assert REAL_API_KEY not in joined
    assert "--cap-drop=ALL" in cmd
    assert "--read-only" in cmd
    assert "--security-opt" in cmd and "no-new-privileges:true" in cmd

    tokens_cmd = vllm_proxy.build_proxy_docker_create_cmd(
        container_name="ci-proxy-tokens",
        upstream_url="https://example.invalid/v1",
        tokens_file=tokens_file,
        stats_dir=stats_dir,
    )
    assert f"{ctrl_dir.resolve()}:/run/ci-proxy-ctrl:ro" in tokens_cmd
    assert "VLLM_PROXY_TOKENS_FILE=/run/ci-proxy-ctrl/tokens.json" in tokens_cmd

    with pytest.raises(ValueError):
        vllm_proxy.build_proxy_docker_create_cmd(
            container_name="ci-proxy-bad",
            upstream_url="https://example.invalid/v1",
            ctrl_dir=ctrl_dir,
            tokens_file=tokens_file,
        )
    with pytest.raises(ValueError):
        vllm_proxy.build_proxy_docker_create_cmd(
            container_name="ci-proxy-root",
            upstream_url="https://example.invalid/v1",
            ctrl_dir=ctrl_dir,
            container_uid=0,
            container_gid=0,
        )

    captured: list[list[str]] = []

    def _fake_run(argv: list[str], **_kwargs: Any) -> Any:
        captured.append(list(argv))
        if "inspect" in argv:
            stdout = json.dumps({"ci-net-t-1234": {"IPAddress": "172.18.0.9"}})
        else:
            stdout = ""
        return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(vllm_proxy.subprocess, "run", _fake_run)
    network_name = vllm_proxy.create_attempt_network(
        "t",
        mode="queue",
        drain_id="drain-42",
        unique_suffix="1234",
    )
    assert network_name == "ci-net-t-1234"
    assert "commandinfer.mode=queue" in captured[-1]
    assert "commandinfer.drain_id=drain-42" in captured[-1]
    vllm_proxy.connect_container_to_network(
        network_name,
        "ci-attempt-1",
        alias="task",
        ipv4_address="172.18.0.9",
    )
    assert "--ip" in captured[-1] and "172.18.0.9" in captured[-1]
    assert vllm_proxy.get_container_ip_on_network("ci-attempt-1", network_name) == "172.18.0.9"
    assert vllm_proxy.disconnect_container_from_network(network_name, "ci-attempt-1") is True
    assert vllm_proxy.remove_attempt_network(network_name) is True


def _raw_http_until_close(
    port: int,
    payload: bytes,
    *,
    host: str = "127.0.0.1",
    timeout: float = 2.0,
    half_close: bool = False,
) -> bytes:
    with socket.create_connection((host, port), timeout=timeout) as sock:
        sock.settimeout(timeout)
        sock.sendall(payload)
        if half_close:
            sock.shutdown(socket.SHUT_WR)
        chunks: list[bytes] = []
        while True:
            try:
                data = sock.recv(65536)
            except TimeoutError:
                pytest.fail("connection was left open")
            except ConnectionResetError:
                break
            if not data:
                break
            chunks.append(data)
        return b"".join(chunks)


def _raw_read_http_headers(sock: socket.socket) -> tuple[int, dict[str, str], bytes]:
    sock.settimeout(2.0)
    buffer = b""
    while b"\r\n\r\n" not in buffer:
        data = sock.recv(65536)
        if not data:
            raise AssertionError("unexpected EOF before response headers")
        buffer += data
    head, rest = buffer.split(b"\r\n\r\n", 1)
    lines = head.split(b"\r\n")
    status = int(lines[0].split(b" ", 2)[1])
    headers: dict[str, str] = {}
    for line in lines[1:]:
        if b":" in line:
            key, value = line.split(b":", 1)
            headers[key.decode("latin1").lower()] = value.decode("latin1").strip()
    return status, headers, rest


def _raw_read_response(sock: socket.socket) -> tuple[int, dict[str, str], bytes]:
    sock.settimeout(2.0)
    buffer = b""
    while b"\r\n\r\n" not in buffer:
        data = sock.recv(65536)
        if not data:
            raise AssertionError("unexpected EOF before response headers")
        buffer += data
    head, rest = buffer.split(b"\r\n\r\n", 1)
    lines = head.split(b"\r\n")
    status = int(lines[0].split(b" ", 2)[1])
    headers: dict[str, str] = {}
    for line in lines[1:]:
        if b":" in line:
            key, value = line.split(b":", 1)
            headers[key.decode("latin1").lower()] = value.decode("latin1").strip()
    if "content-length" in headers:
        length = int(headers["content-length"])
        while len(rest) < length:
            data = sock.recv(65536)
            if not data:
                break
            rest += data
        return status, headers, rest[:length]
    if headers.get("transfer-encoding", "").lower() == "chunked":
        body = bytearray()
        raw = rest
        while True:
            while b"\r\n" not in raw:
                data = sock.recv(65536)
                if not data:
                    raise AssertionError("unexpected EOF in chunked response")
                raw += data
            line, raw = raw.split(b"\r\n", 1)
            size = int(line.split(b";", 1)[0], 16)
            if size == 0:
                while len(raw) < 2:
                    data = sock.recv(65536)
                    if not data:
                        break
                    raw += data
                break
            while len(raw) < size + 2:
                data = sock.recv(65536)
                if not data:
                    raise AssertionError("unexpected EOF in chunked body")
                raw += data
            body.extend(raw[:size])
            raw = raw[size + 2 :]
        return status, headers, bytes(body)
    return status, headers, b""


def _sse_blocking_responder(
    started: threading.Event,
    release: threading.Event,
    *,
    request_id: str = "block",
) -> Callable[[BaseHTTPRequestHandler, dict[str, Any]], None]:
    def _responder(handler: BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
        if rec["request_id"] != request_id:
            _default_responder(handler, rec)
            return
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
        handler.send_header("Transfer-Encoding", "chunked")
        handler.send_header("Connection", "close")
        handler.end_headers()
        chunk = b'data: {"delta":"first"}\n\n'
        try:
            handler.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
            handler.wfile.flush()
        except OSError:
            pass
        started.set()
        release.wait(timeout=5.0)
        try:
            handler.wfile.write(b"0\r\n\r\n")
            handler.wfile.flush()
        except OSError:
            pass
        handler.close_connection = True

    return _responder


def test_revocation_during_slow_connect_never_reaches_upstream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream = MockUpstream()
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    stats_dir = tmp_path / "stats"
    tokens_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        _write_tokens_atomic(
            tokens_file,
            _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
        )
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            revoke_grace_seconds=0.2,
            table_poll_seconds=0.02,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
        real_connect = socket.socket.connect
        connect_started = threading.Event()
        proceed = threading.Event()
        observed_sockets: list[socket.socket] = []
        target_addr = ("127.0.0.1", upstream.port)

        def _slow_connect(self_sock: socket.socket, address: Any) -> Any:
            if tuple(address) == target_addr:
                observed_sockets.append(self_sock)
                connect_started.set()
                proceed.wait(timeout=5.0)
                if self_sock.fileno() == -1 or getattr(self_sock, "_closed", False):
                    raise OSError("socket closed during connect")
                return real_connect(self_sock, address)
            return real_connect(self_sock, address)

        monkeypatch.setattr(socket.socket, "connect", _slow_connect)
        result: dict[str, Any] = {}

        def _request() -> None:
            try:
                status, _, _, _ = _send(
                    proxy_port,
                    token=TOKEN_A,
                    method="POST",
                    path="/v1/chat/completions",
                    body=b'{"model":"m"}',
                    timeout=5.0,
                )
                result["status"] = status
            except Exception as exc:  # noqa: BLE001 - interrupted connection is expected
                result["error"] = type(exc).__name__

        thread = threading.Thread(target=_request, daemon=True)
        try:
            thread.start()
            assert connect_started.wait(timeout=3.0)
            connecting_sock = observed_sockets[0]
            vllm_proxy.revoke_proxy_token(tokens_file, token=TOKEN_A)
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and connecting_sock.fileno() != -1:
                time.sleep(0.01)
            assert connecting_sock.fileno() == -1
            proceed.set()
            thread.join(timeout=2.0)
            assert not thread.is_alive()
            assert len(upstream.hits) == 0
            data = vllm_proxy.wait_for_finalized_proxy_stats(
                stats_dir / "stats.json",
                token_id="tid-a-0001",
                expected_generation=2,
                timeout=2.0,
                poll_interval=0.02,
            )
            assert data is not None
            attempt = data["attempts"]["tid-a-0001"]
            assert attempt["allowed_requests"] == 0
            assert attempt["inference_requests"] == 0
            assert attempt["upstream_error"] == 0
            assert data["totals"]["allowed_requests"] == 0
        finally:
            proceed.set()
            thread.join(timeout=2.0)
            _stop_proxy(server)
    finally:
        upstream.close()


def test_kev_pooled_connection_revocation_never_resends(tmp_path: Path) -> None:
    vllm_upstream = MockUpstream()
    kev_upstream = MockUpstream()
    guard_started = threading.Event()
    release_guard = threading.Event()
    guard_calls = {"count": 0}
    guard_lock = threading.Lock()

    def _keepalive_json(handler: BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
        payload = json.dumps({"ok": True, "path": rec["path"]}).encode("utf-8")
        try:
            handler.send_response(200)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(payload)))
            handler.send_header("Connection", "keep-alive")
            handler.end_headers()
            handler.wfile.write(payload)
            handler.wfile.flush()
        except OSError:
            handler.close_connection = True

    def _kev_responder(handler: BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
        if rec["path"] == "/v1/kev/guard":
            with guard_lock:
                guard_calls["count"] += 1
                invocation = guard_calls["count"]
            if invocation == 1:
                guard_started.set()
                release_guard.wait(timeout=5.0)
            _keepalive_json(handler, rec)
            return
        _keepalive_json(handler, rec)

    kev_upstream.responder = _kev_responder
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    stats_dir = tmp_path / "stats"
    tokens_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        _write_tokens_atomic(
            tokens_file,
            _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
        )
        vllm_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{vllm_upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        kev_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{kev_upstream.port}",
            api_key="",
            timeout=vllm_proxy.DEFAULT_KEV_UPSTREAM_TIMEOUT,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            revoke_grace_seconds=0.2,
            table_poll_seconds=0.02,
            approved_upstream_addrs=[f"127.0.0.1:{vllm_upstream.port}"],
            approved_kev_upstream_addrs=[f"127.0.0.1:{kev_upstream.port}"],
        )
        server, proxy_port = _start_proxy(vllm_cfg, kev_upstream=kev_cfg, audit=audit)
        result: dict[str, Any] = {}

        def _guard_request() -> None:
            try:
                status, _, _, _ = _send(
                    proxy_port,
                    token=TOKEN_A,
                    method="POST",
                    path="/v1/kev/guard",
                    body=b'{"proposed_action":"pytest"}',
                    timeout=5.0,
                )
                result["status"] = status
            except Exception as exc:  # noqa: BLE001 - interrupted connection is expected
                result["error"] = type(exc).__name__

        thread = threading.Thread(target=_guard_request, daemon=True)
        try:
            assert _send(proxy_port, token=TOKEN_A, method="GET", path="/v1/kev/health")[0] == 200
            health_state = _wait_for_attempt(
                stats_dir,
                "tid-a-0001",
                lambda att: att["kev_requests"] == 1,
                timeout=2.0,
            )
            assert health_state is not None
            thread.start()
            assert guard_started.wait(timeout=3.0)
            before_cut = _wait_for_attempt(
                stats_dir,
                "tid-a-0001",
                lambda att: att["allowed_requests"] == 2,
                timeout=2.0,
            )
            assert before_cut is not None
            vllm_proxy.revoke_proxy_token(tokens_file, token=TOKEN_A)
            thread.join(timeout=2.0)
            assert not thread.is_alive()
            data = vllm_proxy.wait_for_finalized_proxy_stats(
                stats_dir / "stats.json",
                token_id="tid-a-0001",
                expected_generation=2,
                timeout=2.0,
                poll_interval=0.02,
            )
            assert data is not None
            assert guard_calls["count"] == 1
            assert len(kev_upstream.hits) == 2
            attempt = data["attempts"]["tid-a-0001"]
            assert attempt["allowed_requests"] == 2
            assert attempt["inference_requests"] == 0
            assert attempt["upstream_error"] == 0
        finally:
            release_guard.set()
            thread.join(timeout=2.0)
            _stop_proxy(server)
    finally:
        vllm_upstream.close()
        kev_upstream.close()


def test_revocation_during_tls_handshake_interrupts_within_grace(tmp_path: Path) -> None:
    tcp_server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    tcp_server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    tcp_server.bind(("127.0.0.1", 0))
    tcp_server.listen(1)
    tls_port = int(tcp_server.getsockname()[1])
    accepted_event = threading.Event()
    accepted_sockets: list[socket.socket] = []

    def _accept_and_hold() -> None:
        try:
            conn, _addr = tcp_server.accept()
        except OSError:
            return
        accepted_sockets.append(conn)
        conn.settimeout(5.0)
        try:
            conn.recv(4096)
        except OSError:
            pass
        accepted_event.set()
        try:
            conn.recv(4096)
        except OSError:
            pass

    accept_thread = threading.Thread(target=_accept_and_hold, daemon=True)
    accept_thread.start()
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    stats_dir = tmp_path / "stats"
    tokens_file.parent.mkdir(parents=True, exist_ok=True)
    _write_tokens_atomic(
        tokens_file,
        _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
    )
    upstream_cfg = vllm_proxy.parse_upstream_url(
        f"https://approved.example:{tls_port}/v1",
        api_key=REAL_API_KEY,
    )
    audit = vllm_proxy.ProxyAuditConfig(
        tokens_file=tokens_file,
        stats_dir=stats_dir,
        revoke_grace_seconds=0.2,
        table_poll_seconds=0.02,
        approved_upstream_addrs=[f"127.0.0.1:{tls_port}"],
    )
    server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
    request_result: dict[str, Any] = {}

    def _request() -> None:
        try:
            status, _, _, _ = _send(
                proxy_port,
                token=TOKEN_A,
                method="POST",
                path="/v1/chat/completions",
                body=b'{"model":"m"}',
                timeout=5.0,
            )
            request_result["status"] = status
        except Exception as exc:  # noqa: BLE001 - interrupted handshake is expected
            request_result["error"] = type(exc).__name__

    thread = threading.Thread(target=_request, daemon=True)
    try:
        thread.start()
        assert accepted_event.wait(timeout=3.0)
        vllm_proxy.revoke_proxy_token(tokens_file, token=TOKEN_A)
        thread.join(timeout=2.0)
        assert not thread.is_alive()
        data = vllm_proxy.wait_for_finalized_proxy_stats(
            stats_dir / "stats.json",
            token_id="tid-a-0001",
            expected_generation=2,
            timeout=2.0,
            poll_interval=0.02,
        )
        assert data is not None
        attempt = data["attempts"]["tid-a-0001"]
        assert attempt["allowed_requests"] == 0
        assert attempt["inference_requests"] == 0
        assert attempt["upstream_error"] == 0
    finally:
        for accepted in accepted_sockets:
            try:
                accepted.close()
            except OSError:
                pass
        try:
            tcp_server.close()
        except OSError:
            pass
        accept_thread.join(timeout=1.0)
        thread.join(timeout=2.0)
        _stop_proxy(server)


def test_pinned_https_verifies_original_hostname_and_handshakes_explicitly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeSSLSocket:
        def __init__(self) -> None:
            self.handshake_called = False
            self.timeout: float | None = None

        def setblocking(self, flag: bool) -> None:
            self.blocking = bool(flag)

        def settimeout(self, timeout: float | None) -> None:
            self.timeout = timeout

        def do_handshake(self) -> None:
            self.handshake_called = True

        def close(self) -> None:
            pass

        def shutdown(self, how: int) -> None:
            pass

    class _FakeSSLContext:
        def __init__(self) -> None:
            self.calls: list[tuple[Any, str | None, bool]] = []

        def wrap_socket(
            self,
            sock: Any,
            *,
            server_hostname: str | None = None,
            do_handshake_on_connect: bool = True,
        ) -> _FakeSSLSocket:
            self.calls.append((sock, server_hostname, do_handshake_on_connect))
            ssl_sock = _FakeSSLSocket()
            if do_handshake_on_connect:
                ssl_sock.do_handshake()
            return ssl_sock

    raw_socket = object()
    monkeypatch.setattr(
        vllm_proxy,
        "_connect_pinned_socket",
        lambda *args, **kwargs: raw_socket,
    )
    context = _FakeSSLContext()
    conn = vllm_proxy._PinnedHTTPSConnection(
        "approved.example",
        443,
        pinned_addrs=(("127.0.0.1", 443),),
        timeout=1.0,
        context=context,  # type: ignore[arg-type]
    )
    conn.connect()
    assert len(context.calls) == 1
    passed_sock, server_hostname, do_handshake_on_connect = context.calls[0]
    assert passed_sock is raw_socket
    assert server_hostname == "approved.example"
    assert do_handshake_on_connect is False
    assert isinstance(conn.sock, _FakeSSLSocket)
    assert conn.sock.handshake_called is True
    assert conn.auto_open == 0


def test_pinned_http_connection_disables_auto_open() -> None:
    conn = vllm_proxy._PinnedHTTPConnection(
        "approved.example",
        80,
        pinned_addrs=(("127.0.0.1", 80),),
        timeout=1.0,
    )
    assert conn.auto_open == 0


def test_restart_rejects_tokens_table_older_than_loaded_generation(tmp_path: Path) -> None:
    upstream = MockUpstream()
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    stats_dir = tmp_path / "stats"
    tokens_file.parent.mkdir(parents=True, exist_ok=True)
    vllm_proxy.ensure_proxy_stats_dir(stats_dir)
    try:
        _write_tokens_atomic(
            tokens_file,
            _table_payload(4, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
        )
        previous_stats = {
            "schema_version": 1,
            "loaded_generation": 5,
            "table_state": "ok",
            "totals": _stats_counters(),
            "attempts": {},
            "unattributed": _stats_counters(),
            "finalized": True,
            "finalized_generation": 5,
        }
        _write_text_atomic(stats_dir / "stats.json", json.dumps(previous_stats))
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            table_poll_seconds=60.0,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
        try:
            assert _send(proxy_port, token=TOKEN_A)[0] == 503
            assert len(upstream.hits) == 0
            raw = _wait_for_stats(
                stats_dir,
                lambda data: (
                    data.get("table_state") == "invalid"
                    and data.get("table_error") == "generation_regression"
                ),
            )
            assert raw is not None
            assert vllm_proxy.read_proxy_stats(stats_dir / "stats.json") is None
        finally:
            _stop_proxy(server)
    finally:
        upstream.close()


@pytest.mark.parametrize("trigger", ["revoke", "shutdown"])
def test_preserved_unfinalized_attempt_is_cut_but_never_finalized(
    tmp_path: Path, trigger: str
) -> None:
    upstream = MockUpstream()
    started = threading.Event()
    release = threading.Event()
    upstream.responder = _sse_blocking_responder(started, release)
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    stats_dir = tmp_path / "stats"
    tokens_file.parent.mkdir(parents=True, exist_ok=True)
    vllm_proxy.ensure_proxy_stats_dir(stats_dir)
    try:
        _write_tokens_atomic(
            tokens_file,
            _table_payload(
                2,
                {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")},
            ),
        )
        counters = _stats_counters(
            allowed_requests=2,
            inference_requests=2,
            bytes_in=10,
            bytes_out=20,
        )
        previous_attempt = {
            "token_id": "tid-a-0001",
            "job_id": "job-a-0001",
            "attempt": 1,
            "container_ip": "127.0.0.1",
            "generation": 1,
            "finalized": False,
            "finalized_generation": None,
            "inference_requests": None,
            "inference_requests_provisional": 2,
            **{k: v for k, v in counters.items() if k != "inference_requests"},
        }
        previous_stats = {
            "schema_version": 1,
            "loaded_generation": 1,
            "table_state": "ok",
            "totals": counters,
            "attempts": {"tid-a-0001": previous_attempt},
            "unattributed": _stats_counters(),
            "finalized": False,
            "finalized_generation": None,
        }
        _write_text_atomic(stats_dir / "stats.json", json.dumps(previous_stats))
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            revoke_grace_seconds=0.2,
            table_poll_seconds=0.02,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
        request_result: dict[str, Any] = {}

        def _request() -> None:
            try:
                status, _, _, _ = _send(
                    proxy_port,
                    token=TOKEN_A,
                    method="POST",
                    path="/v1/chat/completions",
                    headers={"X-Request-Id": "block"},
                    body=b'{"model":"m"}',
                    timeout=5.0,
                )
                request_result["status"] = status
            except Exception as exc:  # noqa: BLE001 - cut connection is expected
                request_result["error"] = type(exc).__name__

        thread = threading.Thread(target=_request, daemon=True)
        try:
            thread.start()
            assert started.wait(timeout=3.0)
            running = _wait_for_attempt(
                stats_dir,
                "tid-a-0001",
                lambda att: (
                    att["inference_requests_provisional"] >= 3 and att["finalized"] is False
                ),
                timeout=2.0,
            )
            assert running is not None
            if trigger == "revoke":
                _write_tokens_atomic(tokens_file, _table_payload(3, {}))
            else:
                server.audit.finalize_for_shutdown(timeout=0.2)
            thread.join(timeout=2.0)
            assert not thread.is_alive()
            assert len(upstream.hits) == 1
            raw = _read_raw_stats(stats_dir)
            assert raw is not None
            attempt = raw["attempts"]["tid-a-0001"]
            assert attempt["finalized"] is False
            assert attempt["finalized_generation"] is None
            assert attempt["inference_requests"] is None
            assert vllm_proxy.read_proxy_stats(stats_dir / "stats.json") is None
            assert (
                vllm_proxy.read_proxy_stats(stats_dir / "stats.json", token_id="tid-a-0001") is None
            )
        finally:
            release.set()
            thread.join(timeout=2.0)
            _stop_proxy(server)
    finally:
        upstream.close()


def _raw_post_request(
    token: str,
    extra_headers: list[bytes],
    *,
    body: bytes = b"",
    target: str = "/v1/chat/completions",
    connection: bytes = b"close",
) -> bytes:
    lines = [
        f"POST {target} HTTP/1.1".encode("ascii"),
        b"Host: ci-vllm-proxy",
        f"Authorization: Bearer {token}".encode("ascii"),
        b"Content-Type: application/json",
        b"Connection: " + connection,
        *extra_headers,
    ]
    return b"\r\n".join(lines) + b"\r\n\r\n" + body


@pytest.mark.parametrize(
    "case_id,extra_headers,body,half_close",
    [
        (
            "chunked_size_lf_only",
            [b"Transfer-Encoding: chunked"],
            b"5\nhello\r\n0\r\n\r\n",
            False,
        ),
        (
            "chunked_terminator_lf_only",
            [b"Transfer-Encoding: chunked"],
            b"5\r\nhello\n0\r\n\r\n",
            False,
        ),
        (
            "chunked_trailer_lf_only",
            [b"Transfer-Encoding: chunked"],
            b"0\r\nX-T: v\n\r\n",
            False,
        ),
        (
            "chunked_trailer_eof_mid",
            [b"Transfer-Encoding: chunked"],
            b"0\r\nX-T: v",
            True,
        ),
        (
            "chunked_size_line_too_long",
            [b"Transfer-Encoding: chunked"],
            b"0" * (vllm_proxy.MAX_CHUNKED_LINE_BYTES + 1) + b"\r\n",
            False,
        ),
        (
            "chunked_trailer_line_too_long",
            [b"Transfer-Encoding: chunked"],
            b"0\r\nX-T: " + b"a" * (vllm_proxy.MAX_CHUNKED_LINE_BYTES + 1) + b"\r\n\r\n",
            False,
        ),
        (
            "chunked_trailers_too_many",
            [b"Transfer-Encoding: chunked"],
            b"0\r\n" + b"X-T: v\r\n" * (vllm_proxy.MAX_CHUNKED_TRAILER_LINES + 1) + b"\r\n",
            False,
        ),
        (
            "chunked_trailers_too_long",
            [b"Transfer-Encoding: chunked"],
            b"0\r\n" + (b"X-T: " + b"a" * 40000 + b"\r\n") * 2 + b"\r\n",
            False,
        ),
        (
            "multiple_transfer_encoding",
            [b"Transfer-Encoding: chunked", b"Transfer-Encoding: chunked"],
            b"0\r\n\r\n",
            False,
        ),
        ("empty_transfer_encoding", [b"Transfer-Encoding: "], b"", False),
        ("unsupported_transfer_encoding", [b"Transfer-Encoding: gzip"], b"", False),
        (
            "te_and_content_length",
            [b"Transfer-Encoding: chunked", b"Content-Length: 0"],
            b"0\r\n\r\n",
            False,
        ),
        (
            "duplicate_content_length",
            [b"Content-Length: 0", b"Content-Length: 0"],
            b"",
            False,
        ),
        ("content_length_plus", [b"Content-Length: +5"], b"abcde", False),
        ("content_length_underscore", [b"Content-Length: 1_0"], b"0123456789", False),
        ("content_length_hex", [b"Content-Length: 0x5"], b"abcde", False),
        ("content_length_comma", [b"Content-Length: 5, 5"], b"abcde", False),
        ("content_length_non_ascii", [b"Content-Length: \xd9\xa5"], b"abcde", False),
    ],
    ids=lambda value: value if isinstance(value, str) and " " not in value else None,
)
def test_auth_raw_socket_malformed_bodies_are_rejected_and_closed(
    tmp_path: Path,
    case_id: str,
    extra_headers: list[bytes],
    body: bytes,
    half_close: bool,
) -> None:
    upstream = MockUpstream()
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    stats_dir = tmp_path / "stats"
    tokens_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        _write_tokens_atomic(
            tokens_file,
            _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
        )
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            table_poll_seconds=60.0,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
        try:
            request = _raw_post_request(
                TOKEN_A,
                extra_headers,
                body=body,
                connection=b"keep-alive",
            )
            raw = _raw_http_until_close(proxy_port, request, half_close=half_close)
            assert raw.split(b"\r\n", 1)[0].startswith(b"HTTP/1.1 400"), (case_id, raw[:200])
            assert b"connection: close" in raw.lower(), case_id
            assert len(upstream.hits) == 0, case_id
        finally:
            _stop_proxy(server)
    finally:
        upstream.close()


def test_auth_raw_socket_normal_requests_reuse_same_connection(tmp_path: Path) -> None:
    upstream = MockUpstream()
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    stats_dir = tmp_path / "stats"
    tokens_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        _write_tokens_atomic(
            tokens_file,
            _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
        )
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            table_poll_seconds=60.0,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
        sock = socket.create_connection(("127.0.0.1", proxy_port), timeout=2.0)
        try:
            first_body = b'{"model":"m"}'
            first_request = _raw_post_request(
                TOKEN_A,
                [f"Content-Length: {len(first_body)}".encode("ascii")],
                body=first_body,
                connection=b"keep-alive",
            )
            sock.sendall(first_request)
            status_1, headers_1, _body_1 = _raw_read_response(sock)
            assert status_1 == 200
            assert headers_1["connection"] == "keep-alive"

            second_request = _raw_post_request(
                TOKEN_A,
                [b"Transfer-Encoding: chunked"],
                body=b"5\r\nhello\r\n0\r\n\r\n",
                connection=b"keep-alive",
            )
            sock.sendall(second_request)
            status_2, headers_2, body_2 = _raw_read_response(sock)
            assert status_2 == 200
            assert headers_2["connection"] == "keep-alive"
            assert b'"ok": true' in body_2
            assert len(upstream.hits) == 2
            assert upstream.hits[0]["body"] == first_body.decode("utf-8")
            assert upstream.hits[1]["body"] == "hello"
        finally:
            sock.close()
            _stop_proxy(server)
    finally:
        upstream.close()


def test_strict_body_parser_rejects_non_ascii_digit_content_length() -> None:
    class _Headers:
        def get_all(self, name: str) -> list[str]:
            if name == "Transfer-Encoding":
                return []
            if name == "Content-Length":
                return ["\u0665"]
            return []

    class _Upstream:
        max_body_bytes = 1024

    class _Server:
        upstream = _Upstream()

    class _FakeHandler:
        headers = _Headers()
        rfile = io.BytesIO(b"abcde")
        server = _Server()

    body, status, _message = vllm_proxy.VLLMProxyRequestHandler._read_request_body(
        _FakeHandler(), strict=True
    )
    assert body is None
    assert status == 400


def test_invalid_tokens_table_blocks_release_finalization_until_repaired(
    tmp_path: Path,
) -> None:
    upstream = MockUpstream()
    started = threading.Event()
    release = threading.Event()
    upstream.responder = _sse_blocking_responder(started, release)
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    stats_dir = tmp_path / "stats"
    tokens_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        _write_tokens_atomic(
            tokens_file,
            _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
        )
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            revoke_grace_seconds=10.0,
            table_poll_seconds=0.02,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
        request_result: dict[str, Any] = {}

        def _request() -> None:
            try:
                status, _, _, _ = _send(
                    proxy_port,
                    token=TOKEN_A,
                    method="POST",
                    path="/v1/chat/completions",
                    headers={"X-Request-Id": "block"},
                    body=b'{"model":"m"}',
                    timeout=5.0,
                )
                request_result["status"] = status
            except Exception as exc:  # noqa: BLE001 - unexpected
                request_result["error"] = type(exc).__name__

        thread = threading.Thread(target=_request, daemon=True)
        try:
            thread.start()
            assert started.wait(timeout=3.0)
            running = _wait_for_attempt(
                stats_dir,
                "tid-a-0001",
                lambda att: att["inference_requests_provisional"] == 1,
                timeout=2.0,
            )
            assert running is not None

            _write_tokens_atomic(tokens_file, _table_payload(2, {}))
            applied = _wait_for_stats(
                stats_dir,
                lambda data: data.get("loaded_generation") == 2 and data.get("table_state") == "ok",
            )
            assert applied is not None
            _write_text_atomic(tokens_file, "{broken-json")
            invalid = _wait_for_stats(
                stats_dir,
                lambda data: data.get("table_state") == "invalid",
            )
            assert invalid is not None

            release.set()
            thread.join(timeout=2.0)
            assert not thread.is_alive()
            assert request_result.get("status") == 200
            raw_still_open = _read_raw_stats(stats_dir)
            assert raw_still_open is not None
            attempt = raw_still_open["attempts"]["tid-a-0001"]
            assert attempt["finalized"] is False
            assert attempt["inference_requests"] is None
            assert vllm_proxy.read_proxy_stats(stats_dir / "stats.json") is None
            assert (
                vllm_proxy.read_proxy_stats(stats_dir / "stats.json", token_id="tid-a-0001") is None
            )

            _write_tokens_atomic(tokens_file, _table_payload(3, {}))
            data = vllm_proxy.wait_for_finalized_proxy_stats(
                stats_dir / "stats.json",
                token_id="tid-a-0001",
                expected_generation=3,
                timeout=2.0,
                poll_interval=0.02,
            )
            assert data is not None
            attempt = data["attempts"]["tid-a-0001"]
            assert attempt["finalized"] is True
            assert attempt["finalized_generation"] == 3
            assert attempt["inference_requests"] == 1
        finally:
            release.set()
            thread.join(timeout=2.0)
            _stop_proxy(server)
    finally:
        upstream.close()


@pytest.mark.parametrize("poll_seconds", [0.01, 60.0])
def test_revoked_attempt_rejections_are_unattributed_regardless_of_poll_interval(
    tmp_path: Path, poll_seconds: float
) -> None:
    upstream = MockUpstream()
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    stats_dir = tmp_path / "stats"
    tokens_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        _write_tokens_atomic(
            tokens_file,
            _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
        )
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            table_poll_seconds=poll_seconds,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
        try:
            assert _send(proxy_port, host="127.0.0.1")[0] == 403
            active_rejection = _wait_for_attempt(
                stats_dir,
                "tid-a-0001",
                lambda att: att["rejected_403"] == 1,
                timeout=2.0,
            )
            assert active_rejection is not None

            _write_tokens_atomic(tokens_file, _table_payload(2, {}))
            assert _send(proxy_port, host="127.0.0.1")[0] == 403
            raw = _wait_for_stats(
                stats_dir,
                lambda data: (
                    data.get("attempts", {}).get("tid-a-0001", {}).get("rejected_403") == 1
                    and data.get("unattributed", {}).get("rejected_403") == 1
                ),
            )
            assert raw is not None
            attempt = raw["attempts"]["tid-a-0001"]
            assert attempt["rejected_403"] == 1
            assert raw["unattributed"]["rejected_403"] == 1
            assert len(upstream.hits) == 0
        finally:
            _stop_proxy(server)
    finally:
        upstream.close()


def test_pre_restart_attempt_is_never_a_rejection_target(tmp_path: Path) -> None:
    upstream = MockUpstream()
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    stats_dir = tmp_path / "stats"
    tokens_file.parent.mkdir(parents=True, exist_ok=True)
    vllm_proxy.ensure_proxy_stats_dir(stats_dir)
    try:
        _write_tokens_atomic(
            tokens_file,
            _table_payload(2, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
        )
        previous_attempt = {
            "token_id": "tid-a-0001",
            "job_id": "job-a-0001",
            "attempt": 1,
            "container_ip": "127.0.0.1",
            "generation": 1,
            "finalized": False,
            "finalized_generation": None,
            "inference_requests": None,
            "inference_requests_provisional": 0,
            **_stats_counters(),
        }
        previous_attempt.pop("inference_requests", None)
        previous_attempt["inference_requests"] = None
        previous_stats = {
            "schema_version": 1,
            "loaded_generation": 1,
            "table_state": "ok",
            "totals": _stats_counters(),
            "attempts": {"tid-a-0001": previous_attempt},
            "unattributed": _stats_counters(),
            "finalized": False,
            "finalized_generation": None,
        }
        _write_text_atomic(stats_dir / "stats.json", json.dumps(previous_stats))
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            table_poll_seconds=60.0,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
        try:
            assert _send(proxy_port, host="127.0.0.1")[0] == 403
            raw = _wait_for_stats(
                stats_dir,
                lambda data: data.get("unattributed", {}).get("rejected_403") == 1,
            )
            assert raw is not None
            assert raw["attempts"]["tid-a-0001"]["rejected_403"] == 0
            assert raw["unattributed"]["rejected_403"] == 1
        finally:
            _stop_proxy(server)
    finally:
        upstream.close()


def test_kev_never_reuses_vllm_approved_addresses_and_rejects_port_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vllm_upstream = MockUpstream()
    kev_upstream = MockUpstream()
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    tokens_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        vllm_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{vllm_upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        kev_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{kev_upstream.port}",
            api_key="",
            timeout=vllm_proxy.DEFAULT_KEV_UPSTREAM_TIMEOUT,
            allow_local_http=True,
        )
        with pytest.raises(ValueError):
            vllm_proxy.create_proxy_server(
                listen_host="127.0.0.1",
                listen_port=0,
                upstream=vllm_cfg,
                kev_upstream=kev_cfg,
                audit=vllm_proxy.ProxyAuditConfig(
                    tokens_file=tokens_file,
                    approved_upstream_addrs=["127.0.0.1"],
                    approved_kev_upstream_addrs=None,
                ),
            )

        real_getaddrinfo = socket.getaddrinfo
        calls: list[tuple[str, Any]] = []

        def _fake_getaddrinfo(host: Any, port: Any, *args: Any, **kwargs: Any) -> Any:
            calls.append((str(host), port))
            if str(host) == "host.docker.internal":
                return [
                    (
                        socket.AF_INET,
                        socket.SOCK_STREAM,
                        socket.IPPROTO_TCP,
                        "",
                        ("127.0.0.1", int(port)),
                    )
                ]
            return real_getaddrinfo(host, port, *args, **kwargs)

        monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo)
        kev_docker = vllm_proxy.parse_upstream_url(
            f"http://host.docker.internal:{kev_upstream.port}",
            api_key="",
            timeout=vllm_proxy.DEFAULT_KEV_UPSTREAM_TIMEOUT,
            allow_local_http=True,
        )
        with pytest.raises(ValueError):
            vllm_proxy.create_proxy_server(
                listen_host="127.0.0.1",
                listen_port=0,
                upstream=vllm_cfg,
                kev_upstream=kev_docker,
                audit=vllm_proxy.ProxyAuditConfig(
                    tokens_file=tokens_file,
                    approved_upstream_addrs=[f"127.0.0.1:{vllm_upstream.port}"],
                    approved_kev_upstream_addrs=[f"127.0.0.1:{kev_upstream.port + 1}"],
                ),
            )
        assert not any(host == "host.docker.internal" for host, _ in calls)

        vllm_docker = vllm_proxy.parse_upstream_url(
            f"http://host.docker.internal:{vllm_upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        with pytest.raises(ValueError):
            vllm_proxy.create_proxy_server(
                listen_host="127.0.0.1",
                listen_port=0,
                upstream=vllm_docker,
                audit=vllm_proxy.ProxyAuditConfig(
                    tokens_file=tokens_file,
                    approved_upstream_addrs=[f"127.0.0.1:{vllm_upstream.port + 1}"],
                ),
            )
        assert not any(host == "host.docker.internal" for host, _ in calls)
    finally:
        vllm_upstream.close()
        kev_upstream.close()


def test_host_docker_internal_resolves_once_at_startup_and_is_pinned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream = MockUpstream()
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    stats_dir = tmp_path / "stats"
    tokens_file.parent.mkdir(parents=True, exist_ok=True)
    real_getaddrinfo = socket.getaddrinfo
    calls: list[tuple[str, Any]] = []

    def _fake_getaddrinfo(host: Any, port: Any, *args: Any, **kwargs: Any) -> Any:
        if str(host) == "host.docker.internal":
            calls.append((str(host), int(port)))
            return [
                (
                    socket.AF_INET,
                    socket.SOCK_STREAM,
                    socket.IPPROTO_TCP,
                    "",
                    ("127.0.0.1", int(port)),
                )
            ]
        return real_getaddrinfo(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo)
    try:
        _write_tokens_atomic(
            tokens_file,
            _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
        )
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://host.docker.internal:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            table_poll_seconds=60.0,
            approved_upstream_addrs=None,
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
        try:
            assert len(calls) == 1
            assert _send(proxy_port, token=TOKEN_A)[0] == 200
            assert _send(proxy_port, token=TOKEN_A)[0] == 200
            assert len(calls) == 1
            assert len(upstream.hits) == 2
            assert upstream.hits[-1]["host"] == f"host.docker.internal:{upstream.port}"
        finally:
            _stop_proxy(server)
    finally:
        upstream.close()


def test_kev_host_docker_internal_resolves_once_at_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vllm_upstream = MockUpstream()
    kev_upstream = MockUpstream()
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    stats_dir = tmp_path / "stats"
    tokens_file.parent.mkdir(parents=True, exist_ok=True)
    real_getaddrinfo = socket.getaddrinfo
    calls: list[tuple[str, Any]] = []

    def _fake_getaddrinfo(host: Any, port: Any, *args: Any, **kwargs: Any) -> Any:
        if str(host) == "host.docker.internal":
            calls.append((str(host), int(port)))
            return [
                (
                    socket.AF_INET,
                    socket.SOCK_STREAM,
                    socket.IPPROTO_TCP,
                    "",
                    ("127.0.0.1", int(port)),
                )
            ]
        return real_getaddrinfo(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo)
    try:
        _write_tokens_atomic(
            tokens_file,
            _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
        )
        vllm_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{vllm_upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        kev_cfg = vllm_proxy.parse_upstream_url(
            f"http://host.docker.internal:{kev_upstream.port}",
            api_key="",
            timeout=vllm_proxy.DEFAULT_KEV_UPSTREAM_TIMEOUT,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            table_poll_seconds=60.0,
            approved_upstream_addrs=[f"127.0.0.1:{vllm_upstream.port}"],
            approved_kev_upstream_addrs=None,
        )
        server, proxy_port = _start_proxy(vllm_cfg, kev_upstream=kev_cfg, audit=audit)
        try:
            assert calls == [("host.docker.internal", kev_upstream.port)]
            assert _send(proxy_port, token=TOKEN_A, method="GET", path="/v1/kev/health")[0] == 200
            assert _send(proxy_port, token=TOKEN_A, method="GET", path="/v1/kev/health")[0] == 200
            assert calls == [("host.docker.internal", kev_upstream.port)]
        finally:
            _stop_proxy(server)
    finally:
        vllm_upstream.close()
        kev_upstream.close()


def test_truncated_content_length_upstream_counts_error_closes_and_never_logs_ok(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    upstream = MockUpstream()

    def _responder(handler: BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
        if rec["request_id"] != "truncate":
            _default_responder(handler, rec)
            return
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", "100")
        handler.send_header("Connection", "close")
        handler.end_headers()
        handler.wfile.write(b"short")
        handler.wfile.flush()
        handler.close_connection = True

    upstream.responder = _responder
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    stats_dir = tmp_path / "stats"
    tokens_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        _write_tokens_atomic(
            tokens_file,
            _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
        )
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            table_poll_seconds=60.0,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
        try:
            capsys.readouterr()
            request = _raw_post_request(
                TOKEN_A,
                [b"Content-Length: 13", b"X-Request-Id: truncate"],
                body=b'{"model":"m"}',
                connection=b"keep-alive",
            )
            raw = _raw_http_until_close(proxy_port, request)
            assert raw.split(b"\r\n", 1)[0].startswith(b"HTTP/1.1 200")
            assert raw.endswith(b"short")
            captured = capsys.readouterr()
            assert "UPSTREAM_ERROR phase=stream" in captured.err
            assert "OK " not in captured.err

            raw_stats = _wait_for_stats(
                stats_dir,
                lambda data: (
                    data.get("attempts", {}).get("tid-a-0001", {}).get("upstream_error") == 1
                    and data.get("attempts", {})
                    .get("tid-a-0001", {})
                    .get("inference_requests_provisional")
                    == 1
                ),
            )
            assert raw_stats is not None
            attempt = raw_stats["attempts"]["tid-a-0001"]
            assert attempt["allowed_requests"] == 1
            assert attempt["inference_requests_provisional"] == 1
            assert attempt["upstream_error"] == 1
            assert attempt["client_disconnect"] == 0
        finally:
            _stop_proxy(server)
    finally:
        upstream.close()


def test_unreadable_tokens_file_signature_is_not_cached_after_repair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream = MockUpstream()
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    stats_dir = tmp_path / "stats"
    tokens_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        _write_tokens_atomic(
            tokens_file,
            _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
        )
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            table_poll_seconds=60.0,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
        try:
            assert _send(proxy_port, token=TOKEN_A)[0] == 200
            _write_tokens_atomic(
                tokens_file,
                _table_payload(2, {TOKEN_B: _entry("tid-b-0002", "job-b-0002", 1, "127.0.0.1")}),
            )
            real_read_bytes = Path.read_bytes
            fail_once = {"value": True}

            def _flaky_read_bytes(self_path: Path) -> bytes:
                if self_path == tokens_file and fail_once["value"]:
                    fail_once["value"] = False
                    raise PermissionError("simulated read failure")
                return real_read_bytes(self_path)

            monkeypatch.setattr(Path, "read_bytes", _flaky_read_bytes)
            assert _send(proxy_port, token=TOKEN_B)[0] == 503
            # Same file signature, permission/read failure repaired on the next check.
            assert _send(proxy_port, token=TOKEN_B)[0] == 200
        finally:
            _stop_proxy(server)
    finally:
        upstream.close()


def test_changed_during_read_signature_is_not_cached_and_next_check_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream = MockUpstream()
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    stats_dir = tmp_path / "stats"
    tokens_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        _write_tokens_atomic(
            tokens_file,
            _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
        )
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            table_poll_seconds=60.0,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
        try:
            assert _send(proxy_port, token=TOKEN_A)[0] == 200
            _write_tokens_atomic(
                tokens_file,
                _table_payload(2, {TOKEN_B: _entry("tid-b-0002", "job-b-0002", 1, "127.0.0.1")}),
            )
            real_loader = vllm_proxy._load_tokens_table_from_path
            fail_once = {"value": True}

            def _flaky_loader(path: Path) -> vllm_proxy.ProxyTokenTable:
                if fail_once["value"]:
                    fail_once["value"] = False
                    raise vllm_proxy.TokenTableError("tokens_file_changed_during_read")
                return real_loader(path)

            monkeypatch.setattr(vllm_proxy, "_load_tokens_table_from_path", _flaky_loader)
            assert _send(proxy_port, token=TOKEN_B)[0] == 503
            assert _send(proxy_port, token=TOKEN_B)[0] == 200
        finally:
            _stop_proxy(server)
    finally:
        upstream.close()


def test_host_file_helpers_reject_symlinks_enforce_modes_and_close_fds(
    tmp_path: Path,
) -> None:
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    link_dir = tmp_path / "link"
    link_dir.symlink_to(real_dir, target_is_directory=True)
    with pytest.raises((OSError, ValueError)):
        vllm_proxy.ensure_proxy_control_dir(link_dir)
    with pytest.raises((OSError, ValueError)):
        vllm_proxy.ensure_proxy_stats_dir(link_dir)

    ctrl_dir = vllm_proxy.ensure_proxy_control_dir(tmp_path / "ctrl")
    with pytest.raises(ValueError):
        vllm_proxy.build_proxy_docker_create_cmd(
            container_name="ci-proxy-symlink",
            upstream_url="https://example.invalid/v1",
            ctrl_dir=link_dir,
        )
    with pytest.raises(ValueError):
        vllm_proxy.build_proxy_docker_create_cmd(
            container_name="ci-proxy-stats-symlink",
            upstream_url="https://example.invalid/v1",
            ctrl_dir=ctrl_dir,
            stats_dir=link_dir,
        )
    with pytest.raises(ValueError):
        vllm_proxy.build_proxy_docker_create_cmd(
            container_name="ci-proxy-tokens-symlink",
            upstream_url="https://example.invalid/v1",
            tokens_file=link_dir / "tokens.json",
        )

    lock_target = tmp_path / "lock-target"
    lock_target.write_text("sentinel", encoding="utf-8")
    lock_path = ctrl_dir / ".tokens.lock"
    lock_path.symlink_to(lock_target)
    with pytest.raises(OSError):
        vllm_proxy.register_proxy_token(
            ctrl_dir / "tokens.json",
            job_id="job-lock",
            attempt=1,
            container_ip="127.0.0.1",
            token="tok-lock",
            token_id="tid-lock",
        )
    assert lock_target.read_text(encoding="utf-8") == "sentinel"
    assert not (ctrl_dir / "tokens.json").exists()

    manual_dir = tmp_path / "manual"
    manual_dir.mkdir(mode=0o755)
    vllm_proxy.ensure_proxy_control_dir(manual_dir)
    assert stat.S_IMODE(manual_dir.stat().st_mode) == 0o700

    with monkeypatch_scope() as scope:
        opened: list[int] = []
        real_open = os.open
        real_fchmod = os.fchmod

        def _open_spy(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
            fd = real_open(path, flags, *args, **kwargs)
            opened.append(fd)
            return fd

        def _deny_fchmod(fd: int, mode: int) -> None:
            raise PermissionError("fchmod denied")

        scope.setattr(vllm_proxy.os, "open", _open_spy)
        scope.setattr(vllm_proxy.os, "fchmod", _deny_fchmod)
        with pytest.raises(PermissionError):
            vllm_proxy.ensure_proxy_control_dir(tmp_path / "never")
        assert opened
        with pytest.raises(OSError):
            os.fstat(opened[-1])
        scope.setattr(vllm_proxy.os, "fchmod", real_fchmod)

    lock_dir = vllm_proxy.ensure_proxy_control_dir(tmp_path / "lock")
    tokens_path = lock_dir / "tokens.json"
    with monkeypatch_scope() as scope:
        recorded_lock_fd: dict[str, int | None] = {"fd": None}
        real_open = os.open
        real_fchmod = os.fchmod
        call_count = {"count": 0}

        def _lock_open_spy(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
            fd = real_open(path, flags, *args, **kwargs)
            if str(path).endswith(".tokens.lock"):
                recorded_lock_fd["fd"] = fd
            return fd

        def _fail_second_fchmod(fd: int, mode: int) -> None:
            call_count["count"] += 1
            if call_count["count"] >= 2:
                raise PermissionError("lock fchmod denied")
            real_fchmod(fd, mode)

        scope.setattr(vllm_proxy.os, "open", _lock_open_spy)
        scope.setattr(vllm_proxy.os, "fchmod", _fail_second_fchmod)
        with pytest.raises(PermissionError):
            with vllm_proxy._locked_tokens_file(tokens_path):
                pass
    assert recorded_lock_fd["fd"] is not None
    with pytest.raises(OSError):
        os.fstat(recorded_lock_fd["fd"])

    atomic_dir = vllm_proxy.ensure_proxy_control_dir(tmp_path / "atomic")
    atomic_target = atomic_dir / "out.json"
    with monkeypatch_scope() as scope:
        recorded_temp_fd: dict[str, int | None] = {"fd": None}
        real_fchmod = os.fchmod
        call_count = {"count": 0}

        def _fail_temp_fchmod(fd: int, mode: int) -> None:
            call_count["count"] += 1
            if call_count["count"] == 2:
                recorded_temp_fd["fd"] = fd
                raise PermissionError("temp fchmod denied")
            real_fchmod(fd, mode)

        scope.setattr(vllm_proxy.os, "fchmod", _fail_temp_fchmod)
        with pytest.raises(PermissionError):
            vllm_proxy._atomic_write_json(
                atomic_target,
                {"a": 1},
                temp_prefix=".tokens-",
            )
    assert recorded_temp_fd["fd"] is not None
    with pytest.raises(OSError):
        os.fstat(recorded_temp_fd["fd"])
    assert not atomic_target.exists()
    assert list(atomic_dir.iterdir()) == []


class monkeypatch_scope:
    """Tiny pytest-monkeypatch-compatible context for local scoped patches."""

    def __init__(self) -> None:
        self._dirty: list[tuple[Any, str, Any]] = []

    def __enter__(self) -> monkeypatch_scope:
        return self

    def __exit__(self, *_exc: Any) -> None:
        for target, name, old in reversed(self._dirty):
            setattr(target, name, old)
        self._dirty.clear()

    def setattr(self, target: Any, name: str, value: Any) -> None:
        self._dirty.append((target, name, getattr(target, name)))
        setattr(target, name, value)


def test_build_cmd_rejects_tokens_file_owner_mismatch_and_enforces_uid_gid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctrl_dir = vllm_proxy.ensure_proxy_control_dir(tmp_path / "ctrl")
    tokens_file = ctrl_dir / "tokens.json"
    vllm_proxy.register_proxy_token(
        tokens_file,
        job_id="job-owner",
        attempt=1,
        container_ip="127.0.0.1",
        token="tok-owner",
        token_id="tid-owner",
    )
    real_stat = Path.stat
    tokens_stat = real_stat(tokens_file)

    def _fake_stat(self_path: Path, *args: Any, **kwargs: Any) -> os.stat_result:
        if self_path == tokens_file:
            return os.stat_result(
                (
                    tokens_stat.st_mode,
                    tokens_stat.st_ino,
                    tokens_stat.st_dev,
                    tokens_stat.st_nlink,
                    tokens_stat.st_uid + 1,
                    tokens_stat.st_gid,
                    tokens_stat.st_size,
                    tokens_stat.st_atime,
                    tokens_stat.st_mtime,
                    tokens_stat.st_ctime,
                )
            )
        return real_stat(self_path, *args, **kwargs)

    with monkeypatch.context() as scope:
        scope.setattr(Path, "stat", _fake_stat)
        with pytest.raises(ValueError):
            vllm_proxy.build_proxy_docker_create_cmd(
                container_name="ci-proxy-owner",
                upstream_url="https://example.invalid/v1",
                ctrl_dir=ctrl_dir,
            )
        with pytest.raises(ValueError):
            vllm_proxy.build_proxy_docker_create_cmd(
                container_name="ci-proxy-owner-2",
                upstream_url="https://example.invalid/v1",
                tokens_file=tokens_file,
            )

    gid_zero_cmd = vllm_proxy.build_proxy_docker_create_cmd(
        container_name="ci-proxy-uid",
        upstream_url="https://example.invalid/v1",
        container_uid=1,
        container_gid=0,
    )
    assert gid_zero_cmd[gid_zero_cmd.index("--user") + 1] == "1:0"
    for bad_uid, bad_gid in [(0, 0), (-1, 0), (1, -1), (True, 0), (1, True)]:
        with pytest.raises(ValueError):
            vllm_proxy.build_proxy_docker_create_cmd(
                container_name="ci-proxy-bad-uid",
                upstream_url="https://example.invalid/v1",
                container_uid=bad_uid,
                container_gid=bad_gid,
            )


def test_revoke_proxy_token_both_identifiers_must_match_same_registration(
    tmp_path: Path,
) -> None:
    ctrl_dir = vllm_proxy.ensure_proxy_control_dir(tmp_path / "ctrl")
    tokens_file = ctrl_dir / "tokens.json"
    reg_a = vllm_proxy.register_proxy_token(
        tokens_file,
        job_id="job-a",
        attempt=1,
        container_ip="127.0.0.1",
        token="tok-reg-a",
        token_id="tid-reg-a",
    )
    vllm_proxy.register_proxy_token(
        tokens_file,
        job_id="job-b",
        attempt=1,
        container_ip="127.0.0.2",
        token="tok-reg-b",
        token_id="tid-reg-b",
    )
    before = vllm_proxy.read_proxy_tokens(tokens_file)
    with pytest.raises(vllm_proxy.TokenTableError):
        vllm_proxy.revoke_proxy_token(
            tokens_file,
            token="tok-reg-a",
            token_id="tid-reg-b",
        )
    with pytest.raises(vllm_proxy.TokenTableError):
        vllm_proxy.revoke_proxy_token(
            tokens_file,
            token="tok-reg-a",
            token_id="tid-missing",
        )
    unchanged = vllm_proxy.read_proxy_tokens(tokens_file)
    assert unchanged.generation == before.generation
    assert set(unchanged.tokens) == set(before.tokens)

    new_generation = vllm_proxy.revoke_proxy_token(
        tokens_file,
        token="tok-reg-a",
        token_id="tid-reg-a",
    )
    assert new_generation == before.generation + 1
    after = vllm_proxy.read_proxy_tokens(tokens_file)
    assert set(after.tokens) == {"tok-reg-b"}
    assert reg_a.token not in repr(reg_a)

    link_dir = tmp_path / "ctrl-link"
    link_dir.symlink_to(ctrl_dir, target_is_directory=True)
    assert vllm_proxy._token_thread_lock(tokens_file) is vllm_proxy._token_thread_lock(
        link_dir / "tokens.json"
    )
    cfg = vllm_proxy.parse_upstream_url(
        "https://example.invalid/v1",
        api_key="super-secret-repr-key",
    )
    assert "super-secret-repr-key" not in repr(cfg)
    assert "super-secret-repr-key" not in str(cfg)


def test_teardown_only_stops_when_stats_mounted_and_keeps_legacy_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[list[str], float | None]] = []

    def _fake_run(argv: list[str], **kwargs: Any) -> Any:
        calls.append((list(argv), kwargs.get("timeout")))
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(vllm_proxy.subprocess, "run", _fake_run)
    legacy_handle = vllm_proxy.IsolatedProxyHandle(
        network_name="ci-net-legacy",
        container_name="ci-proxy-legacy",
        proxy_alias="ci-vllm-proxy",
        proxy_url="http://ci-vllm-proxy:8080/v1",
    )
    result = vllm_proxy.teardown_isolated_proxy(legacy_handle)
    assert result == {
        "container_name": "ci-proxy-legacy",
        "network_name": "ci-net-legacy",
        "container_removed": True,
        "network_removed": True,
    }
    assert [cmd for cmd, _timeout in calls] == [
        ["docker", "rm", "-f", "ci-proxy-legacy"],
        ["docker", "network", "rm", "ci-net-legacy"],
    ]
    assert all(timeout == 15.0 for _cmd, timeout in calls)

    calls.clear()

    def _failing_stop_run(argv: list[str], **kwargs: Any) -> Any:
        calls.append((list(argv), kwargs.get("timeout")))
        if "stop" in argv:
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="stop failed")
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(vllm_proxy.subprocess, "run", _failing_stop_run)
    stats_handle = vllm_proxy.IsolatedProxyHandle(
        network_name="ci-net-stats",
        container_name="ci-proxy-stats",
        proxy_alias="ci-vllm-proxy",
        proxy_url="http://ci-vllm-proxy:8080/v1",
        stats_mounted=True,
        shutdown_grace_seconds=10.0,
    )
    result = vllm_proxy.teardown_isolated_proxy(stats_handle, timeout=15.0)
    assert result["container_removed"] is True
    assert result["network_removed"] is True
    assert [cmd[:2] for cmd, _timeout in calls] == [
        ["docker", "stop"],
        ["docker", "rm"],
        ["docker", "network"],
    ]
    stop_cmd, stop_timeout = calls[0]
    assert stop_cmd[:3] == ["docker", "stop", "--time"]
    stop_seconds = int(stop_cmd[3])
    assert stop_seconds >= 10.0 + vllm_proxy._shutdown_grace_margin(10.0)
    assert stop_timeout is not None and stop_timeout > stop_seconds
    assert calls[1][0] == ["docker", "rm", "-f", "ci-proxy-stats"]
    assert calls[2][0] == ["docker", "network", "rm", "ci-net-stats"]


def test_start_isolated_proxy_new_args_and_failure_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream = MockUpstream()
    ctrl_dir = vllm_proxy.ensure_proxy_control_dir(tmp_path / "ctrl")
    stats_dir = vllm_proxy.ensure_proxy_stats_dir(tmp_path / "stats")
    tokens_file = ctrl_dir / "tokens.json"
    registration = vllm_proxy.register_proxy_token(
        tokens_file,
        job_id="job-start",
        attempt=1,
        container_ip="172.18.0.5",
        token_id="tid-start",
    )
    recorded: list[tuple[list[str], dict[str, Any]]] = []

    def _fake_run(argv: list[str], **kwargs: Any) -> Any:
        recorded.append((list(argv), dict(kwargs)))
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    def _fail_ready(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("readiness probe failed")

    monkeypatch.setattr(vllm_proxy.subprocess, "run", _fake_run)
    monkeypatch.setattr(vllm_proxy, "_wait_for_proxy_ready", _fail_ready)
    try:
        with pytest.raises(RuntimeError, match="readiness probe failed"):
            vllm_proxy.start_isolated_proxy(
                upstream_url=f"http://127.0.0.1:{upstream.port}/v1",
                api_key=REAL_API_KEY,
                tag="start-test",
                allow_local_upstream=True,
                pids_limit=64,
                mode="queue",
                drain_id="drain-start",
                ctrl_dir=ctrl_dir,
                stats_dir=stats_dir,
                require_token_auth=True,
                approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
                revoke_grace_seconds=0.5,
            )
    finally:
        upstream.close()

    commands = [argv for argv, _kwargs in recorded]
    assert commands[0][:2] == ["docker", "network"]
    assert "commandinfer.mode=queue" in commands[0]
    assert "commandinfer.drain_id=drain-start" in commands[0]
    create_cmd, create_kwargs = recorded[1]
    assert create_cmd[:3] == ["docker", "create", "--name"]
    assert create_cmd[create_cmd.index("--pids-limit") + 1] == "64"
    assert "--user" in create_cmd
    assert f"{ctrl_dir.resolve()}:/run/ci-proxy-ctrl:ro" in create_cmd
    assert f"{stats_dir.resolve()}:/run/ci-proxy-stats:rw" in create_cmd
    assert "VLLM_PROXY_TOKENS_FILE=/run/ci-proxy-ctrl/tokens.json" in create_cmd
    assert "VLLM_PROXY_STATS_DIR=/run/ci-proxy-stats" in create_cmd
    assert "VLLM_PROXY_REQUIRE_TOKEN_AUTH=1" in create_cmd
    assert f"VLLM_PROXY_APPROVED_UPSTREAM_ADDRS=127.0.0.1:{upstream.port}" in create_cmd
    assert "VLLM_PROXY_REVOKE_GRACE_SECONDS=0.5" in create_cmd
    assert "commandinfer.mode=queue" in create_cmd
    assert "commandinfer.drain_id=drain-start" in create_cmd
    assert registration.token not in " ".join(create_cmd)
    assert REAL_API_KEY not in " ".join(create_cmd)
    assert create_kwargs["env"]["COMMANDINFER_API_KEY"] == REAL_API_KEY

    cleanup_commands = commands[-3:]
    assert cleanup_commands[0][:3] == ["docker", "stop", "--time"]
    assert cleanup_commands[1][:3] == ["docker", "rm", "-f"]
    assert cleanup_commands[2][:3] == ["docker", "network", "rm"]
    stop_call = next((argv, kwargs) for argv, kwargs in recorded if argv[:2] == ["docker", "stop"])
    stop_seconds = int(stop_call[0][3])
    assert stop_seconds >= 0.5 + vllm_proxy._shutdown_grace_margin(0.5)
    assert stop_call[1]["timeout"] > stop_seconds


@pytest.mark.parametrize("host_env_mode", ["ambient", "explicit"])
def test_isolated_proxy_docker_subprocesses_use_sanitized_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, host_env_mode: str
) -> None:
    upstream = MockUpstream()
    recorded: list[tuple[list[str], dict[str, Any]]] = []

    def _fake_run(argv: list[str], **kwargs: Any) -> Any:
        recorded.append((list(argv), dict(kwargs)))
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    class _FakePopen:
        def __init__(self, argv: list[str], **kwargs: Any) -> None:
            recorded.append((list(argv), dict(kwargs)))

        def poll(self) -> int:
            return 0

        def terminate(self) -> None:
            pass

        def wait(self, timeout: float | None = None) -> int:
            return 0

        def kill(self) -> None:
            pass

    monkeypatch.setattr(vllm_proxy.subprocess, "run", _fake_run)
    monkeypatch.setattr(vllm_proxy.subprocess, "Popen", _FakePopen)
    secrets = {
        "RUNPOD_API_KEY": "runpod-secret-value",
        "HF_TOKEN": "hf-secret-value",
        "OPENAI_API_KEY": "openai-secret-value",
        "MY_PROVIDER_SECRET": "provider-secret-value",
        "GIT_ASKPASS": "git-secret-value",
        "KEV_API_TOKEN": "kev-secret-value",
    }
    for key, value in secrets.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("COMMANDINFER_API_KEY", "ambient-commandinfer-key")
    monkeypatch.setenv("KEEP_ME", "ambient-keep-value")
    if host_env_mode == "explicit":
        host_env: dict[str, str] | None = {
            **secrets,
            "COMMANDINFER_API_KEY": "explicit-commandinfer-key",
            "KEEP_ME": "explicit-keep-value",
            "PATH": os.environ.get("PATH", ""),
        }
        expected_keep = "explicit-keep-value"
    else:
        host_env = None
        expected_keep = "ambient-keep-value"
    try:
        handle = vllm_proxy.start_isolated_proxy(
            upstream_url=f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            tag="sanitized-env",
            allow_local_upstream=True,
            log_path=tmp_path / "proxy.log",
            ready_timeout=0.5,
            host_env=host_env,
        )
        teardown = vllm_proxy.teardown_isolated_proxy(handle)
    finally:
        upstream.close()
    assert teardown["container_removed"] is True
    assert teardown["network_removed"] is True
    assert recorded
    create_calls = [entry for entry in recorded if entry[0][:2] == ["docker", "create"]]
    assert len(create_calls) == 1
    for argv, kwargs in recorded:
        assert argv and argv[0] == "docker"
        env = kwargs.get("env")
        assert isinstance(env, dict)
        assert env.get("KEEP_ME") == expected_keep
        for name in secrets:
            assert name not in env
        if argv[:2] != ["docker", "create"]:
            assert "COMMANDINFER_API_KEY" not in env
    assert create_calls[0][1]["env"]["COMMANDINFER_API_KEY"] == REAL_API_KEY
    assert any(argv[:2] == ["docker", "rm"] for argv, _kwargs in recorded)
    assert any(argv[:3] == ["docker", "network", "rm"] for argv, _kwargs in recorded)


def test_lowercase_http_methods_are_forbidden_when_auth_enabled(tmp_path: Path) -> None:
    upstream = MockUpstream()
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    stats_dir = tmp_path / "stats"
    tokens_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        _write_tokens_atomic(
            tokens_file,
            _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
        )
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            table_poll_seconds=60.0,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
        try:
            requests = [
                b"\r\n".join(
                    [
                        b"get /v1/models HTTP/1.1",
                        b"Host: ci-vllm-proxy",
                        f"Authorization: Bearer {TOKEN_A}".encode("ascii"),
                        b"Connection: close",
                    ]
                )
                + b"\r\n\r\n",
                b"\r\n".join(
                    [
                        b"post /v1/chat/completions HTTP/1.1",
                        b"Host: ci-vllm-proxy",
                        f"Authorization: Bearer {TOKEN_A}".encode("ascii"),
                        b"Content-Length: 0",
                        b"Connection: close",
                    ]
                )
                + b"\r\n\r\n",
            ]
            for payload in requests:
                raw = _raw_http_until_close(proxy_port, payload)
                assert raw.split(b"\r\n", 1)[0].startswith(b"HTTP/1.1 403")
            assert len(upstream.hits) == 0
            raw_stats = _wait_for_attempt(
                stats_dir,
                "tid-a-0001",
                lambda att: att["rejected_403"] == 2,
                timeout=2.0,
            )
            assert raw_stats is not None
            assert raw_stats["attempts"]["tid-a-0001"]["allowed_requests"] == 0
        finally:
            _stop_proxy(server)
    finally:
        upstream.close()


def test_finite_numeric_and_uid_gid_validation(tmp_path: Path) -> None:
    tokens_file = tmp_path / "tokens.json"
    bad_numbers = [float("nan"), float("inf"), float("-inf")]
    for bad in bad_numbers:
        with pytest.raises(ValueError):
            vllm_proxy.ProxyAuditController(tokens_file=tokens_file, revoke_grace_seconds=bad)
        with pytest.raises(ValueError):
            vllm_proxy.ProxyAuditController(tokens_file=tokens_file, table_poll_seconds=bad)
        with pytest.raises(ValueError):
            vllm_proxy.ProxyAuditController(tokens_file=tokens_file, idle_connection_timeout=bad)
        with pytest.raises(ValueError):
            vllm_proxy.build_proxy_docker_create_cmd(
                container_name="ci-proxy-number",
                upstream_url="https://example.invalid/v1",
                revoke_grace_seconds=bad,
            )
    with pytest.raises(ValueError):
        vllm_proxy.ProxyAuditController(tokens_file=tokens_file, revoke_grace_seconds=-1)
    with pytest.raises(ValueError):
        vllm_proxy.ProxyAuditController(tokens_file=tokens_file, table_poll_seconds=0)
    with pytest.raises(ValueError):
        vllm_proxy.ProxyAuditController(tokens_file=tokens_file, idle_connection_timeout=0)

    assert (
        vllm_proxy.main(
            ["--upstream", "https://example.invalid/v1", "--revoke-grace-seconds", "nan"]
        )
        == 2
    )
    assert (
        vllm_proxy.main(["--upstream", "https://example.invalid/v1", "--table-poll-seconds", "inf"])
        == 2
    )
    assert (
        vllm_proxy.main(
            [
                "--upstream",
                "https://example.invalid/v1",
                "--idle-connection-timeout",
                "nan",
            ]
        )
        == 2
    )
    assert (
        vllm_proxy.main(["--upstream", "https://example.invalid/v1", "--upstream-timeout", "nan"])
        == 2
    )


def test_idle_keepalive_connection_times_out(tmp_path: Path) -> None:
    upstream = MockUpstream()
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    stats_dir = tmp_path / "stats"
    tokens_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        _write_tokens_atomic(
            tokens_file,
            _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
        )
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            table_poll_seconds=60.0,
            idle_connection_timeout=0.15,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
        try:
            conn = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=2.0)
            status, _, headers, conn = _send(
                proxy_port,
                conn=conn,
                keep_connection=True,
                token=TOKEN_A,
                method="POST",
                path="/v1/chat/completions",
                body=b'{"model":"m"}',
                timeout=2.0,
            )
            assert status == 200
            assert headers["connection"] == "keep-alive"
            assert len(upstream.hits) == 1
            time.sleep(0.35)
            ended = False
            try:
                _send(
                    proxy_port,
                    conn=conn,
                    keep_connection=True,
                    token=TOKEN_A,
                    method="GET",
                    path="/v1/models",
                    timeout=2.0,
                )
            except (http.client.HTTPException, OSError, TimeoutError):
                ended = True
            conn.close()
            assert ended is True
            assert len(upstream.hits) == 1
        finally:
            _stop_proxy(server)
    finally:
        upstream.close()


def test_upstream_timeout_counts_and_returns_504(tmp_path: Path) -> None:
    upstream = MockUpstream()
    upstream_started = threading.Event()
    release_upstream = threading.Event()

    def _responder(handler: BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
        if rec["request_id"] != "slow":
            _default_responder(handler, rec)
            return
        upstream_started.set()
        release_upstream.wait(timeout=5.0)
        payload = b'{"ok":true}'
        try:
            handler.send_response(200)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(payload)))
            handler.send_header("Connection", "close")
            handler.end_headers()
            handler.wfile.write(payload)
            handler.wfile.flush()
        except OSError:
            pass
        handler.close_connection = True

    upstream.responder = _responder
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    stats_dir = tmp_path / "stats"
    tokens_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        _write_tokens_atomic(
            tokens_file,
            _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
        )
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
            timeout=0.2,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            table_poll_seconds=60.0,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
        result: dict[str, Any] = {}

        def _request() -> None:
            try:
                status, _, _, _ = _send(
                    proxy_port,
                    token=TOKEN_A,
                    method="POST",
                    path="/v1/chat/completions",
                    headers={"X-Request-Id": "slow"},
                    body=b'{"model":"m"}',
                    timeout=5.0,
                )
                result["status"] = status
            except Exception as exc:  # noqa: BLE001 - unexpected
                result["error"] = type(exc).__name__

        thread = threading.Thread(target=_request, daemon=True)
        try:
            thread.start()
            assert upstream_started.wait(timeout=3.0)
            thread.join(timeout=3.0)
            assert not thread.is_alive()
            assert result.get("status") == 504
            assert len(upstream.hits) == 1
            raw_stats = _wait_for_attempt(
                stats_dir,
                "tid-a-0001",
                lambda att: att["upstream_timeout"] == 1,
                timeout=2.0,
            )
            assert raw_stats is not None
            attempt = raw_stats["attempts"]["tid-a-0001"]
            assert attempt["allowed_requests"] == 1
            assert attempt["upstream_timeout"] == 1
            assert attempt["inference_requests_provisional"] == 0
            assert attempt["upstream_error"] == 0
        finally:
            release_upstream.set()
            thread.join(timeout=2.0)
            _stop_proxy(server)
    finally:
        upstream.close()


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _clean_proxy_env(overrides: dict[str, str] | None = None) -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("VLLM_PROXY_") and not key.startswith("COMMANDINFER_")
    }
    if overrides:
        env.update(overrides)
    return env


def _wait_for_tcp_ready(port: int, process: subprocess.Popen[str], timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            _stdout, stderr = process.communicate(timeout=2.0)
            raise AssertionError(f"proxy process exited early: {stderr}")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.05)
    raise AssertionError("proxy subprocess did not open its port")


def test_single_file_startup_without_auth_keeps_legacy_startup_log(tmp_path: Path) -> None:
    upstream = MockUpstream()
    proxy_port = _free_tcp_port()
    script_path = Path(vllm_proxy.__file__).resolve()
    process: subprocess.Popen[str] | None = None
    try:
        process = subprocess.Popen(
            [
                sys.executable,
                "-B",
                str(script_path),
                "--upstream",
                f"http://127.0.0.1:{upstream.port}/v1",
                "--listen-host",
                "127.0.0.1",
                "--listen-port",
                str(proxy_port),
                "--allow-local-upstream",
            ],
            cwd=str(tmp_path),
            env=_clean_proxy_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        _wait_for_tcp_ready(proxy_port, process)
        assert _send(proxy_port, method="GET", path="/v1/models", timeout=2.0)[0] == 200
        process.send_signal(signal.SIGTERM)
        stdout, stderr = process.communicate(timeout=10.0)
        assert process.returncode == 0, stderr
        first_line = stderr.splitlines()[0]
        assert first_line == (
            f"[vllm_proxy] Listening on 127.0.0.1:{proxy_port} "
            "(allowed_hosts=['127.0.0.1', '::1', 'ci-vllm-proxy', 'localhost'], "
            "auth=none)"
        )
        assert "token_auth" not in first_line
        assert TOKEN_A not in stdout and TOKEN_A not in stderr
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait(timeout=5.0)
        upstream.close()


def _kev_keepalive_responder(handler: BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
    if rec["method"] == "DELETE" and rec["path"].startswith("/v1/kev/sessions/"):
        handler.send_response(204)
        handler.send_header("Connection", "keep-alive")
        handler.end_headers()
        return
    payload = json.dumps({"ok": True, "path": rec["path"]}).encode("utf-8")
    handler.send_response(200)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(payload)))
    handler.send_header("Connection", "keep-alive")
    handler.end_headers()
    handler.wfile.write(payload)
    handler.wfile.flush()


def test_auth_enabled_kev_204_sends_no_chunked_and_keeps_connection(
    tmp_path: Path,
) -> None:
    vllm_upstream = MockUpstream()
    kev_upstream = MockUpstream()
    kev_upstream.responder = _kev_keepalive_responder
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    stats_dir = tmp_path / "stats"
    tokens_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        _write_tokens_atomic(
            tokens_file,
            _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
        )
        vllm_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{vllm_upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        kev_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{kev_upstream.port}",
            api_key="",
            timeout=vllm_proxy.DEFAULT_KEV_UPSTREAM_TIMEOUT,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            table_poll_seconds=60.0,
            approved_upstream_addrs=[f"127.0.0.1:{vllm_upstream.port}"],
            approved_kev_upstream_addrs=[f"127.0.0.1:{kev_upstream.port}"],
        )
        server, proxy_port = _start_proxy(vllm_cfg, kev_upstream=kev_cfg, audit=audit)
        sock = socket.create_connection(("127.0.0.1", proxy_port), timeout=2.0)
        try:
            delete_request = (
                b"\r\n".join(
                    [
                        b"DELETE /v1/kev/sessions/task-1 HTTP/1.1",
                        b"Host: ci-vllm-proxy",
                        f"Authorization: Bearer {TOKEN_A}".encode("ascii"),
                        b"Connection: keep-alive",
                        b"Content-Length: 0",
                    ]
                )
                + b"\r\n\r\n"
            )
            sock.sendall(delete_request)
            status, headers, rest = _raw_read_http_headers(sock)
            assert status == 204
            assert "transfer-encoding" not in headers
            assert headers.get("connection") == "keep-alive"
            assert rest == b""
            sock.settimeout(0.15)
            try:
                extra = sock.recv(4096)
            except TimeoutError:
                extra = None
            assert extra is None, f"unexpected bytes after 204 response: {extra!r}"
            sock.settimeout(2.0)
            health_request = (
                b"\r\n".join(
                    [
                        b"GET /v1/kev/health HTTP/1.1",
                        b"Host: ci-vllm-proxy",
                        f"Authorization: Bearer {TOKEN_A}".encode("ascii"),
                        b"Connection: keep-alive",
                    ]
                )
                + b"\r\n\r\n"
            )
            sock.sendall(health_request)
            status_2, headers_2, body_2 = _raw_read_response(sock)
            assert status_2 == 200
            assert headers_2.get("connection") == "keep-alive"
            assert json.loads(body_2)["path"] == "/v1/kev/health"
            assert [hit["method"] for hit in kev_upstream.hits] == ["DELETE", "GET"]
        finally:
            sock.close()
            _stop_proxy(server)
    finally:
        vllm_upstream.close()
        kev_upstream.close()


def test_legacy_204_response_remains_unchanged_without_auth(tmp_path: Path) -> None:
    vllm_upstream = MockUpstream()
    kev_upstream = MockUpstream()
    kev_upstream.responder = _kev_keepalive_responder
    try:
        vllm_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{vllm_upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        kev_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{kev_upstream.port}",
            api_key="",
            timeout=vllm_proxy.DEFAULT_KEV_UPSTREAM_TIMEOUT,
            allow_local_http=True,
        )
        server, proxy_port = _start_proxy(vllm_cfg, kev_upstream=kev_cfg, audit=None)
        try:
            delete_request = (
                b"\r\n".join(
                    [
                        b"DELETE /v1/kev/sessions/task-1 HTTP/1.1",
                        b"Host: ci-vllm-proxy",
                        b"Connection: close",
                    ]
                )
                + b"\r\n\r\n"
            )
            raw = _raw_http_until_close(proxy_port, delete_request)
            assert raw.split(b"\r\n", 1)[0].startswith(b"HTTP/1.1 204")
            assert b"transfer-encoding: chunked" in raw.lower()
            assert raw.endswith(b"0\r\n\r\n")
        finally:
            _stop_proxy(server)
    finally:
        vllm_upstream.close()
        kev_upstream.close()


def test_sse_with_content_length_truncation_counts_error_and_bad_upstream_content_length(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    upstream = MockUpstream()

    def _responder(handler: BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
        request_id = rec["request_id"]
        if request_id == "sse-truncate":
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
            handler.send_header("Content-Length", "100")
            handler.send_header("Connection", "close")
            handler.end_headers()
            handler.wfile.write(b"data: x\n\n")
            handler.wfile.flush()
            handler.close_connection = True
            return
        if request_id == "bad-cl":
            handler.send_response(200)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", "+5")
            handler.send_header("Connection", "keep-alive")
            handler.end_headers()
            handler.wfile.write(b"hello")
            handler.wfile.flush()
            return
        if request_id == "dup-cl":
            handler.send_response(200)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", "5")
            handler.send_header("Content-Length", "5")
            handler.send_header("Connection", "close")
            handler.end_headers()
            try:
                handler.wfile.write(b"hello")
                handler.wfile.flush()
            except OSError:
                pass
            handler.close_connection = True
            return
        _default_responder(handler, rec)

    upstream.responder = _responder
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    stats_dir = tmp_path / "stats"
    tokens_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        _write_tokens_atomic(
            tokens_file,
            _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
        )
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            table_poll_seconds=60.0,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
        try:
            capsys.readouterr()
            body = b'{"model":"m"}'
            sse_request = _raw_post_request(
                TOKEN_A,
                [f"Content-Length: {len(body)}".encode("ascii"), b"X-Request-Id: sse-truncate"],
                body=body,
                connection=b"keep-alive",
            )
            raw = _raw_http_until_close(proxy_port, sse_request)
            assert raw.split(b"\r\n", 1)[0].startswith(b"HTTP/1.1 200")
            assert b"data: x" in raw
            assert not raw.endswith(b"0\r\n\r\n")
            captured = capsys.readouterr()
            assert "UPSTREAM_ERROR phase=stream" in captured.err
            assert "OK " not in captured.err
            truncated_stats = _wait_for_attempt(
                stats_dir,
                "tid-a-0001",
                lambda att: (
                    att["upstream_error"] == 1 and att["inference_requests_provisional"] == 1
                ),
                timeout=2.0,
            )
            assert truncated_stats is not None
            assert truncated_stats["attempts"]["tid-a-0001"]["allowed_requests"] == 1

            bad_cl_request = _raw_post_request(
                TOKEN_A,
                [f"Content-Length: {len(body)}".encode("ascii"), b"X-Request-Id: bad-cl"],
                body=body,
                connection=b"keep-alive",
            )
            raw_bad_cl = _raw_http_until_close(proxy_port, bad_cl_request)
            assert raw_bad_cl.split(b"\r\n", 1)[0].startswith(b"HTTP/1.1 200")
            assert b"connection: close" in raw_bad_cl.lower()
            assert b"transfer-encoding: chunked" in raw_bad_cl.lower()
            assert b"hello" in raw_bad_cl
            assert b"content-length" not in raw_bad_cl.lower()

            dup_cl_request = _raw_post_request(
                TOKEN_A,
                [f"Content-Length: {len(body)}".encode("ascii"), b"X-Request-Id: dup-cl"],
                body=body,
                connection=b"keep-alive",
            )
            raw_dup_cl = _raw_http_until_close(proxy_port, dup_cl_request)
            assert raw_dup_cl.split(b"\r\n", 1)[0].startswith(b"HTTP/1.1 200")
            assert b"connection: close" in raw_dup_cl.lower()
            assert b"transfer-encoding: chunked" in raw_dup_cl.lower()
            assert b"hello" in raw_dup_cl
            assert b"content-length" not in raw_dup_cl.lower()

            final_stats = _wait_for_attempt(
                stats_dir,
                "tid-a-0001",
                lambda att: (
                    att["allowed_requests"] == 3
                    and att["inference_requests_provisional"] == 3
                    and att["upstream_error"] == 1
                ),
                timeout=2.0,
            )
            assert final_stats is not None
            assert "Traceback" not in capsys.readouterr().err
        finally:
            _stop_proxy(server)
    finally:
        upstream.close()


class _FakeLeaseStatus:
    def __init__(self, active: bool) -> None:
        self._active = active

    def is_active(self) -> bool:
        return self._active


class _SequencedLeaseStatus:
    def __init__(self, *values: bool) -> None:
        self._values = list(values)
        self._index = 0

    def is_active(self) -> bool:
        index = min(self._index, len(self._values) - 1)
        self._index += 1
        return self._values[index]


@pytest.mark.parametrize("exc_type", [OSError, ValueError, AttributeError])
@pytest.mark.parametrize("raise_at", ["do_handshake", "settimeout"])
def test_tls_handshake_errors_become_request_cancelled_or_upstream_error(
    exc_type: type[Exception], raise_at: str
) -> None:
    class _FakeSSLSocket:
        def setblocking(self, flag: bool) -> None:
            pass

        def do_handshake(self) -> None:
            if raise_at == "do_handshake":
                raise exc_type("closed by other thread")

        def settimeout(self, timeout: float | None) -> None:
            if raise_at == "settimeout":
                raise exc_type("closed by other thread")

    with pytest.raises(vllm_proxy._RequestCancelled):
        vllm_proxy._tls_handshake_interruptible(
            _FakeSSLSocket(),
            1.0,
            _SequencedLeaseStatus(True, False),  # type: ignore[arg-type]
        )
    with pytest.raises(OSError) as active_error:
        vllm_proxy._tls_handshake_interruptible(
            _FakeSSLSocket(),
            1.0,
            _FakeLeaseStatus(True),  # type: ignore[arg-type]
        )
    assert not isinstance(active_error.value, vllm_proxy._RequestCancelled)


def test_tls_handshake_value_error_without_cancel_returns_502_without_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class _FakeSSLSocket:
        def setblocking(self, flag: bool) -> None:
            pass

        def do_handshake(self) -> None:
            raise ValueError("handshake transport disappeared")

        def settimeout(self, timeout: float | None) -> None:
            pass

        def shutdown(self, how: int) -> None:
            pass

        def close(self) -> None:
            pass

    class _FakeSSLContext:
        def wrap_socket(
            self,
            sock: Any,
            *,
            server_hostname: str | None = None,
            do_handshake_on_connect: bool = True,
        ) -> _FakeSSLSocket:
            return _FakeSSLSocket()

    tokens_file = tmp_path / "ctrl" / "tokens.json"
    stats_dir = tmp_path / "stats"
    tokens_file.parent.mkdir(parents=True, exist_ok=True)
    _write_tokens_atomic(
        tokens_file,
        _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
    )
    upstream_cfg = vllm_proxy.parse_upstream_url(
        "https://approved.example/v1",
        api_key=REAL_API_KEY,
    )
    audit = vllm_proxy.ProxyAuditConfig(
        tokens_file=tokens_file,
        stats_dir=stats_dir,
        table_poll_seconds=60.0,
        approved_upstream_addrs=["127.0.0.1:443"],
    )
    raw_placeholder = object()
    monkeypatch.setattr(
        vllm_proxy,
        "_connect_pinned_socket",
        lambda *args, **kwargs: raw_placeholder,
    )
    server = vllm_proxy.create_proxy_server(
        listen_host="127.0.0.1",
        listen_port=0,
        upstream=upstream_cfg,
        allowed_hosts=["ci-vllm-proxy"],
        ssl_context=_FakeSSLContext(),  # type: ignore[arg-type]
        audit=audit,
    )
    proxy_port = int(server.server_address[1])
    threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.02},
        daemon=True,
    ).start()
    try:
        capsys.readouterr()
        status, _, _, _ = _send(
            proxy_port,
            token=TOKEN_A,
            method="POST",
            path="/v1/chat/completions",
            body=b'{"model":"m"}',
            timeout=3.0,
        )
        assert status == 502
        captured = capsys.readouterr()
        assert "Traceback" not in captured.err
        assert "UPSTREAM_ERROR" in captured.err
        raw_stats = _wait_for_attempt(
            stats_dir,
            "tid-a-0001",
            lambda att: att["upstream_error"] == 1,
            timeout=2.0,
        )
        assert raw_stats is not None
        attempt = raw_stats["attempts"]["tid-a-0001"]
        assert attempt["allowed_requests"] == 0
        assert attempt["inference_requests_provisional"] == 0
        assert attempt["upstream_error"] == 1
    finally:
        _stop_proxy(server)


def test_inactive_lease_forward_start_closes_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream = MockUpstream()
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    stats_dir = tmp_path / "stats"
    tokens_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        _write_tokens_atomic(
            tokens_file,
            _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
        )
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            table_poll_seconds=60.0,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
        original_forward = vllm_proxy.VLLMProxyRequestHandler._forward_request

        def _cancel_before_forward(
            self_handler: Any,
            *,
            body: bytes,
            is_kev: bool,
            lease: Any,
        ) -> None:
            if lease is not None:
                lease.cancelled = True
            original_forward(
                self_handler,
                body=body,
                is_kev=is_kev,
                lease=lease,
            )

        monkeypatch.setattr(
            vllm_proxy.VLLMProxyRequestHandler,
            "_forward_request",
            _cancel_before_forward,
        )
        conn = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=1.0)
        try:
            with pytest.raises(
                (http.client.RemoteDisconnected, ConnectionResetError, BrokenPipeError)
            ):
                _send(
                    proxy_port,
                    conn=conn,
                    keep_connection=True,
                    token=TOKEN_A,
                    method="POST",
                    path="/v1/chat/completions",
                    body=b'{"model":"m"}',
                    timeout=1.0,
                )
            assert len(upstream.hits) == 0
        finally:
            conn.close()
            _stop_proxy(server)
    finally:
        upstream.close()


def test_inactive_lease_before_pooled_reuse_closes_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vllm_upstream = MockUpstream()
    kev_upstream = MockUpstream()
    kev_upstream.responder = _kev_keepalive_responder
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    stats_dir = tmp_path / "stats"
    tokens_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        _write_tokens_atomic(
            tokens_file,
            _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
        )
        vllm_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{vllm_upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        kev_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{kev_upstream.port}",
            api_key="",
            timeout=vllm_proxy.DEFAULT_KEV_UPSTREAM_TIMEOUT,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            table_poll_seconds=60.0,
            approved_upstream_addrs=[f"127.0.0.1:{vllm_upstream.port}"],
            approved_kev_upstream_addrs=[f"127.0.0.1:{kev_upstream.port}"],
        )
        server, proxy_port = _start_proxy(vllm_cfg, kev_upstream=kev_cfg, audit=audit)
        try:
            assert _send(proxy_port, token=TOKEN_A, method="GET", path="/v1/kev/health")[0] == 200
            original_forward = vllm_proxy.VLLMProxyRequestHandler._forward_request

            def _second_active_check_false(
                self_handler: Any,
                *,
                body: bytes,
                is_kev: bool,
                lease: Any,
            ) -> None:
                if lease is not None and is_kev:
                    real_is_active = lease.is_active
                    calls = {"count": 0}

                    def _flaky_is_active() -> bool:
                        calls["count"] += 1
                        if calls["count"] == 1:
                            return real_is_active()
                        return False

                    lease.is_active = _flaky_is_active
                original_forward(
                    self_handler,
                    body=body,
                    is_kev=is_kev,
                    lease=lease,
                )

            monkeypatch.setattr(
                vllm_proxy.VLLMProxyRequestHandler,
                "_forward_request",
                _second_active_check_false,
            )
            conn = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=1.0)
            try:
                with pytest.raises(
                    (http.client.RemoteDisconnected, ConnectionResetError, BrokenPipeError)
                ):
                    _send(
                        proxy_port,
                        conn=conn,
                        keep_connection=True,
                        token=TOKEN_A,
                        method="POST",
                        path="/v1/kev/guard",
                        body=b"{}",
                        timeout=1.0,
                    )
                assert len(kev_upstream.hits) == 1
            finally:
                conn.close()
        finally:
            _stop_proxy(server)
    finally:
        vllm_upstream.close()
        kev_upstream.close()


def test_wait_for_finalized_proxy_stats_rejects_non_finite_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        vllm_proxy,
        "read_proxy_stats",
        lambda *args, **kwargs: {"ok": True},
    )
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            vllm_proxy.wait_for_finalized_proxy_stats(tmp_path / "stats.json", timeout=bad)
        with pytest.raises(ValueError):
            vllm_proxy.wait_for_finalized_proxy_stats(tmp_path / "stats.json", poll_interval=bad)
    with pytest.raises(ValueError):
        vllm_proxy.wait_for_finalized_proxy_stats(tmp_path / "stats.json", timeout=True)
    with pytest.raises(ValueError):
        vllm_proxy.wait_for_finalized_proxy_stats(tmp_path / "stats.json", poll_interval=True)


def test_connect_and_tls_waits_use_selectors(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[str] = []
    real_selector = vllm_proxy.selectors.DefaultSelector

    class _SpySelector:
        def __init__(self) -> None:
            created.append("selector")
            self._inner = real_selector()

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

        def close(self) -> None:
            self._inner.close()

    monkeypatch.setattr(vllm_proxy.selectors, "DefaultSelector", _SpySelector)
    sock_a, sock_b = socket.socketpair()
    try:

        class _FakeSSLSock:
            def __init__(self) -> None:
                self.handshake_calls = 0

            def fileno(self) -> int:
                return sock_a.fileno()

            def setblocking(self, flag: bool) -> None:
                pass

            def settimeout(self, timeout: float | None) -> None:
                pass

            def do_handshake(self) -> None:
                self.handshake_calls += 1
                if self.handshake_calls == 1:
                    raise vllm_proxy.ssl.SSLWantReadError("want read")

        sock_b.sendall(b"x")
        vllm_proxy._tls_handshake_interruptible(
            _FakeSSLSock(),  # type: ignore[arg-type]
            1.0,
            None,
        )
        assert len(created) == 1

        class _FakeConnectSock:
            def fileno(self) -> int:
                return sock_a.fileno()

            def setblocking(self, flag: bool) -> None:
                pass

            def connect(self, address: tuple[str, int]) -> None:
                raise BlockingIOError()

            def settimeout(self, timeout: float | None) -> None:
                pass

            def getsockopt(self, level: int, option: int) -> int:
                return 0

        vllm_proxy._connect_socket_interruptible(
            _FakeConnectSock(),  # type: ignore[arg-type]
            ("127.0.0.1", 1),
            1.0,
            None,
        )
        assert len(created) == 2
    finally:
        sock_a.close()
        sock_b.close()


def test_sigterm_with_inflight_request_cuts_and_finalizes(tmp_path: Path) -> None:
    upstream = MockUpstream()
    started = threading.Event()
    release = threading.Event()
    upstream.responder = _sse_blocking_responder(started, release)
    ctrl_dir = vllm_proxy.ensure_proxy_control_dir(tmp_path / "ctrl")
    stats_dir = vllm_proxy.ensure_proxy_stats_dir(tmp_path / "stats")
    tokens_file = ctrl_dir / "tokens.json"
    _write_tokens_atomic(
        tokens_file,
        _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
    )
    proxy_port = _free_tcp_port()
    script_path = Path(vllm_proxy.__file__).resolve()
    process: subprocess.Popen[str] | None = None
    request_result: dict[str, Any] = {}

    def _request() -> None:
        try:
            status, _, _, _ = _send(
                proxy_port,
                token=TOKEN_A,
                method="POST",
                path="/v1/chat/completions",
                headers={"X-Request-Id": "block"},
                body=b'{"model":"m","stream":true}',
                timeout=5.0,
            )
            request_result["status"] = status
        except Exception as exc:  # noqa: BLE001 - cut connection is expected
            request_result["error"] = type(exc).__name__

    thread = threading.Thread(target=_request, daemon=True)
    try:
        process = subprocess.Popen(
            [
                sys.executable,
                "-B",
                str(script_path),
                "--upstream",
                f"http://127.0.0.1:{upstream.port}/v1",
                "--listen-host",
                "127.0.0.1",
                "--listen-port",
                str(proxy_port),
                "--allow-local-upstream",
                "--tokens-file",
                str(tokens_file),
                "--stats-dir",
                str(stats_dir),
                "--approved-upstream-addrs",
                f"127.0.0.1:{upstream.port}",
                "--revoke-grace-seconds",
                "0.3",
                "--table-poll-seconds",
                "0.02",
            ],
            cwd=str(tmp_path),
            env=_clean_proxy_env({"COMMANDINFER_API_KEY": REAL_API_KEY}),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        _wait_for_tcp_ready(proxy_port, process)
        thread.start()
        assert started.wait(timeout=3.0)
        running = _wait_for_attempt(
            stats_dir,
            "tid-a-0001",
            lambda att: att["allowed_requests"] == 1 and att["inference_requests_provisional"] == 1,
            timeout=3.0,
        )
        assert running is not None
        process.send_signal(signal.SIGTERM)
        stdout, stderr = process.communicate(timeout=10.0)
        release.set()
        assert process.returncode == 0, stderr
        thread.join(timeout=2.0)
        assert not thread.is_alive()
        assert TOKEN_A not in stdout and TOKEN_A not in stderr
        assert REAL_API_KEY not in stdout and REAL_API_KEY not in stderr
        data = vllm_proxy.read_proxy_stats(
            stats_dir / "stats.json", token_id="tid-a-0001", expected_generation=1
        )
        assert data is not None
        attempt = data["attempts"]["tid-a-0001"]
        assert attempt["finalized"] is True
        assert attempt["finalized_generation"] == 1
        assert attempt["allowed_requests"] == 1
        assert attempt["inference_requests"] == 1
        assert attempt["upstream_error"] == 0
        assert stat.S_IMODE((stats_dir / "stats.json").stat().st_mode) == 0o600
    finally:
        release.set()
        thread.join(timeout=2.0)
        if process is not None and process.poll() is None:
            process.kill()
            process.wait(timeout=5.0)
        upstream.close()


def test_legacy_sse_content_length_truncation_omits_terminal_chunk(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    upstream = MockUpstream()

    def _responder(handler: BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
        if rec["request_id"] != "sse-truncate":
            _default_responder(handler, rec)
            return
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
        handler.send_header("Content-Length", "100")
        handler.send_header("Connection", "close")
        handler.end_headers()
        handler.wfile.write(b"data: x")
        handler.wfile.flush()
        handler.close_connection = True

    upstream.responder = _responder
    try:
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=None)
        try:
            capsys.readouterr()
            body = b'{"model":"m"}'
            request = _raw_post_request(
                TOKEN_A,
                [f"Content-Length: {len(body)}".encode("ascii"), b"X-Request-Id: sse-truncate"],
                body=body,
                connection=b"keep-alive",
            )
            raw = _raw_http_until_close(proxy_port, request)
            assert raw.split(b"\r\n", 1)[0].startswith(b"HTTP/1.1 200")
            assert b"data: x" in raw
            assert not raw.endswith(b"0\r\n\r\n")
            captured = capsys.readouterr()
            assert "UPSTREAM_ERROR phase=stream" in captured.err
            assert "OK " not in captured.err
            assert "Traceback" not in captured.err
        finally:
            _stop_proxy(server)
    finally:
        upstream.close()


def test_upstream_chunked_takes_precedence_over_content_length(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    upstream = MockUpstream()

    def _responder(handler: BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
        if rec["request_id"] != "chunked-with-cl":
            _default_responder(handler, rec)
            return
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", "100")
        handler.send_header("Transfer-Encoding", "chunked")
        handler.send_header("Connection", "close")
        handler.end_headers()
        handler.wfile.write(b"5\r\nhello\r\n0\r\n\r\n")
        handler.wfile.flush()
        handler.close_connection = True

    upstream.responder = _responder
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    stats_dir = tmp_path / "stats"
    tokens_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        _write_tokens_atomic(
            tokens_file,
            _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
        )
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            table_poll_seconds=60.0,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
        try:
            capsys.readouterr()
            body = b'{"model":"m"}'
            request = _raw_post_request(
                TOKEN_A,
                [
                    f"Content-Length: {len(body)}".encode("ascii"),
                    b"X-Request-Id: chunked-with-cl",
                ],
                body=body,
                connection=b"close",
            )
            raw = _raw_http_until_close(proxy_port, request)
            assert raw.split(b"\r\n", 1)[0].startswith(b"HTTP/1.1 200")
            assert b"hello" in raw
            assert raw.endswith(b"0\r\n\r\n")
            captured = capsys.readouterr()
            assert "OK 200" in captured.err
            assert "UPSTREAM_ERROR" not in captured.err
            raw_stats = _wait_for_attempt(
                stats_dir,
                "tid-a-0001",
                lambda att: (
                    att["allowed_requests"] == 1
                    and att["inference_requests_provisional"] == 1
                    and att["upstream_error"] == 0
                ),
                timeout=2.0,
            )
            assert raw_stats is not None
            assert raw_stats["attempts"]["tid-a-0001"]["upstream_error"] == 0
        finally:
            _stop_proxy(server)
    finally:
        upstream.close()


def test_auth_oversized_content_length_digits_returns_413(
    tmp_path: Path,
) -> None:
    upstream = MockUpstream()
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    stats_dir = tmp_path / "stats"
    tokens_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        _write_tokens_atomic(
            tokens_file,
            _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
        )
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            table_poll_seconds=60.0,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
        try:
            huge_length = "9" * 4301
            request = _raw_post_request(
                TOKEN_A,
                [f"Content-Length: {huge_length}".encode("ascii")],
                body=b"",
                connection=b"keep-alive",
            )
            raw = _raw_http_until_close(proxy_port, request)
            assert raw.split(b"\r\n", 1)[0].startswith(b"HTTP/1.1 413"), raw[:200]
            assert b"connection: close" in raw.lower()
            assert len(upstream.hits) == 0

            server.audit.finalize_for_shutdown(timeout=0.5)
            data = vllm_proxy.read_proxy_stats(stats_dir / "stats.json", token_id="tid-a-0001")
            assert data is not None
            attempt = data["attempts"]["tid-a-0001"]
            assert attempt["client_disconnect"] == 0
            assert attempt["allowed_requests"] == 0
            assert attempt["upstream_error"] == 0
        finally:
            _stop_proxy(server)
    finally:
        upstream.close()


def test_auth_content_length_leading_zeros_are_normalized(tmp_path: Path) -> None:
    upstream = MockUpstream()
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    stats_dir = tmp_path / "stats"
    tokens_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        _write_tokens_atomic(
            tokens_file,
            _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
        )
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            table_poll_seconds=60.0,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
        try:
            cases = [
                (b"000000005", b"hello", "hello"),
                (b"0000000000", b"", ""),
                (b"0" * 5000 + b"5", b"hello", "hello"),
            ]
            for index, (length_value, body, expected_body) in enumerate(cases):
                request = _raw_post_request(
                    TOKEN_A,
                    [b"Content-Length: " + length_value],
                    body=body,
                    connection=b"close",
                )
                raw = _raw_http_until_close(proxy_port, request)
                assert raw.split(b"\r\n", 1)[0].startswith(b"HTTP/1.1 200"), raw[:200]
                assert len(upstream.hits) == index + 1
                assert upstream.hits[-1]["body"] == expected_body
        finally:
            _stop_proxy(server)
    finally:
        upstream.close()


def test_expired_revocation_deadline_before_send_blocks_upstream_without_monitor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream = MockUpstream()
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    stats_dir = tmp_path / "stats"
    tokens_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        _write_tokens_atomic(
            tokens_file,
            _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
        )
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            revoke_grace_seconds=0.0,
            table_poll_seconds=60.0,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
        entered = threading.Event()
        proceed = threading.Event()
        original_forward = vllm_proxy.VLLMProxyRequestHandler._forward_request

        def _paused_forward(self_handler: Any, *, body: bytes, is_kev: bool, lease: Any) -> None:
            entered.set()
            assert proceed.wait(timeout=3.0)
            original_forward(
                self_handler,
                body=body,
                is_kev=is_kev,
                lease=lease,
            )

        monkeypatch.setattr(
            vllm_proxy.VLLMProxyRequestHandler,
            "_forward_request",
            _paused_forward,
        )
        result: dict[str, Any] = {}

        def _request() -> None:
            try:
                status, _, _, _ = _send(
                    proxy_port,
                    token=TOKEN_A,
                    method="POST",
                    path="/v1/chat/completions",
                    body=b'{"model":"m"}',
                    timeout=3.0,
                )
                result["status"] = status
            except Exception as exc:  # noqa: BLE001 - cut connection is expected
                result["error"] = type(exc).__name__

        thread = threading.Thread(target=_request, daemon=True)
        try:
            thread.start()
            assert entered.wait(timeout=3.0)
            _write_tokens_atomic(tokens_file, _table_payload(2, {}))
            server.audit.refresh_table()
            proceed.set()
            thread.join(timeout=2.0)
            assert not thread.is_alive()
            assert len(upstream.hits) == 0
            data = vllm_proxy.wait_for_finalized_proxy_stats(
                stats_dir / "stats.json",
                token_id="tid-a-0001",
                expected_generation=2,
                timeout=2.0,
                poll_interval=0.01,
            )
            assert data is not None
            attempt = data["attempts"]["tid-a-0001"]
            assert attempt["allowed_requests"] == 0
            assert attempt["inference_requests"] == 0
            assert attempt["upstream_error"] == 0
            assert attempt["upstream_timeout"] == 0
            assert attempt["client_disconnect"] == 0
        finally:
            proceed.set()
            thread.join(timeout=2.0)
            _stop_proxy(server)
    finally:
        upstream.close()


def test_expired_revocation_grace_after_connect_blocks_send(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream = MockUpstream()
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    stats_dir = tmp_path / "stats"
    tokens_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        _write_tokens_atomic(
            tokens_file,
            _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
        )
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            revoke_grace_seconds=0.0,
            table_poll_seconds=60.0,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
        original_open = vllm_proxy.VLLMProxyRequestHandler._open_upstream
        revoked = {"done": False}

        def _open_then_revoke(self_handler: Any, *args: Any, **kwargs: Any) -> Any:
            conn = original_open(self_handler, *args, **kwargs)
            if not revoked["done"]:
                revoked["done"] = True
                _write_tokens_atomic(tokens_file, _table_payload(2, {}))
                self_handler.server.audit.refresh_table()
            return conn

        monkeypatch.setattr(
            vllm_proxy.VLLMProxyRequestHandler,
            "_open_upstream",
            _open_then_revoke,
        )
        try:
            with pytest.raises(
                (http.client.RemoteDisconnected, ConnectionResetError, BrokenPipeError)
            ):
                _send(
                    proxy_port,
                    token=TOKEN_A,
                    method="POST",
                    path="/v1/chat/completions",
                    body=b'{"model":"m"}',
                    timeout=3.0,
                )
            assert len(upstream.hits) == 0
            data = vllm_proxy.wait_for_finalized_proxy_stats(
                stats_dir / "stats.json",
                token_id="tid-a-0001",
                expected_generation=2,
                timeout=2.0,
                poll_interval=0.01,
            )
            assert data is not None
            attempt = data["attempts"]["tid-a-0001"]
            assert attempt["allowed_requests"] == 0
            assert attempt["inference_requests"] == 0
            assert attempt["upstream_error"] == 0
            assert attempt["upstream_timeout"] == 0
            assert attempt["client_disconnect"] == 0
        finally:
            _stop_proxy(server)
    finally:
        upstream.close()


def test_expired_revocation_grace_before_kev_pool_reuse_blocks_send(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vllm_upstream = MockUpstream()
    kev_upstream = MockUpstream()
    kev_upstream.responder = _kev_keepalive_responder
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    stats_dir = tmp_path / "stats"
    tokens_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        _write_tokens_atomic(
            tokens_file,
            _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
        )
        vllm_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{vllm_upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        kev_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{kev_upstream.port}",
            api_key="",
            timeout=vllm_proxy.DEFAULT_KEV_UPSTREAM_TIMEOUT,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            revoke_grace_seconds=0.0,
            table_poll_seconds=60.0,
            approved_upstream_addrs=[f"127.0.0.1:{vllm_upstream.port}"],
            approved_kev_upstream_addrs=[f"127.0.0.1:{kev_upstream.port}"],
        )
        server, proxy_port = _start_proxy(vllm_cfg, kev_upstream=kev_cfg, audit=audit)
        try:
            assert _send(proxy_port, token=TOKEN_A, method="GET", path="/v1/kev/health")[0] == 200
            health_state = _wait_for_attempt(
                stats_dir,
                "tid-a-0001",
                lambda att: att["allowed_requests"] == 1 and att["kev_requests"] == 1,
                timeout=2.0,
            )
            assert health_state is not None

            original_register = vllm_proxy._ActiveRequest.register_connect_socket
            fired = {"done": False}

            def _register_then_revoke(self_lease: Any, sock: Any) -> bool:
                registered = original_register(self_lease, sock)
                if registered and not fired["done"]:
                    fired["done"] = True
                    _write_tokens_atomic(tokens_file, _table_payload(2, {}))
                    self_lease.audit.refresh_table()
                return registered

            monkeypatch.setattr(
                vllm_proxy._ActiveRequest,
                "register_connect_socket",
                _register_then_revoke,
            )
            with pytest.raises(
                (http.client.RemoteDisconnected, ConnectionResetError, BrokenPipeError)
            ):
                _send(
                    proxy_port,
                    token=TOKEN_A,
                    method="POST",
                    path="/v1/kev/guard",
                    body=b"{}",
                    timeout=3.0,
                )
            assert len(kev_upstream.hits) == 1
            data = vllm_proxy.wait_for_finalized_proxy_stats(
                stats_dir / "stats.json",
                token_id="tid-a-0001",
                expected_generation=2,
                timeout=2.0,
                poll_interval=0.01,
            )
            assert data is not None
            attempt = data["attempts"]["tid-a-0001"]
            assert attempt["allowed_requests"] == 1
            assert attempt["kev_requests"] == 1
            assert attempt["inference_requests"] == 0
            assert attempt["upstream_error"] == 0
            assert attempt["client_disconnect"] == 0
        finally:
            _stop_proxy(server)
    finally:
        vllm_upstream.close()
        kev_upstream.close()


def test_revocation_before_grace_deadline_still_sends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream = MockUpstream()
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    stats_dir = tmp_path / "stats"
    tokens_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        _write_tokens_atomic(
            tokens_file,
            _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
        )
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            revoke_grace_seconds=60.0,
            table_poll_seconds=60.0,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
        entered = threading.Event()
        proceed = threading.Event()
        original_forward = vllm_proxy.VLLMProxyRequestHandler._forward_request

        def _paused_forward(self_handler: Any, *, body: bytes, is_kev: bool, lease: Any) -> None:
            entered.set()
            assert proceed.wait(timeout=3.0)
            original_forward(
                self_handler,
                body=body,
                is_kev=is_kev,
                lease=lease,
            )

        monkeypatch.setattr(
            vllm_proxy.VLLMProxyRequestHandler,
            "_forward_request",
            _paused_forward,
        )
        result: dict[str, Any] = {}

        def _request() -> None:
            try:
                status, _, _, _ = _send(
                    proxy_port,
                    token=TOKEN_A,
                    method="POST",
                    path="/v1/chat/completions",
                    body=b'{"model":"m"}',
                    timeout=3.0,
                )
                result["status"] = status
            except Exception as exc:  # noqa: BLE001 - unexpected
                result["error"] = type(exc).__name__

        thread = threading.Thread(target=_request, daemon=True)
        try:
            thread.start()
            assert entered.wait(timeout=3.0)
            _write_tokens_atomic(tokens_file, _table_payload(2, {}))
            server.audit.refresh_table()
            proceed.set()
            thread.join(timeout=2.0)
            assert not thread.is_alive()
            assert result.get("status") == 200
            assert len(upstream.hits) == 1
        finally:
            proceed.set()
            thread.join(timeout=2.0)
            _stop_proxy(server)
    finally:
        upstream.close()


def _drain_until_closed(sock: socket.socket, *, timeout: float = 2.0) -> bytes:
    sock.settimeout(timeout)
    data = bytearray()
    while True:
        try:
            chunk = sock.recv(65536)
        except ConnectionResetError:
            break
        except TimeoutError:
            pytest.fail("connection was left open")
        if not chunk:
            break
        data.extend(chunk)
    return bytes(data)


def _track_request_threads(server: Any, expected: int) -> threading.Event:
    done = threading.Event()
    state = {"count": 0}
    lock = threading.Lock()
    original = server.process_request_thread

    def _tracked(request: Any, client_address: Any) -> None:
        try:
            original(request, client_address)
        finally:
            with lock:
                state["count"] += 1
                if state["count"] >= expected:
                    done.set()

    server.process_request_thread = _tracked
    return done


def test_expired_revocation_cuts_all_inflight_requests_and_finalizes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream = MockUpstream()
    stream_started = threading.Event()
    release_upstream = threading.Event()

    def _responder(handler: BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
        if rec["request_id"] != "stream-hold":
            _default_responder(handler, rec)
            return
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
        handler.send_header("Transfer-Encoding", "chunked")
        handler.send_header("Connection", "close")
        handler.end_headers()
        chunk = b'data: {"delta":"first"}\n\n'
        handler.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
        handler.wfile.flush()
        stream_started.set()
        release_upstream.wait(timeout=5.0)
        try:
            handler.wfile.write(b"0\r\n\r\n")
            handler.wfile.flush()
        except OSError:
            pass
        handler.close_connection = True

    upstream.responder = _responder
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    stats_dir = tmp_path / "stats"
    tokens_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        _write_tokens_atomic(
            tokens_file,
            _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
        )
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            revoke_grace_seconds=0.5,
            table_poll_seconds=60.0,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
        requests_done = _track_request_threads(server, expected=2)
        second_entered = threading.Event()
        second_proceed = threading.Event()
        original_forward = vllm_proxy.VLLMProxyRequestHandler._forward_request

        def _paused_second_forward(
            self_handler: Any, *, body: bytes, is_kev: bool, lease: Any
        ) -> None:
            if self_handler.headers.get("X-Request-Id") == "second":
                second_entered.set()
                assert second_proceed.wait(timeout=3.0)
            original_forward(
                self_handler,
                body=body,
                is_kev=is_kev,
                lease=lease,
            )

        monkeypatch.setattr(
            vllm_proxy.VLLMProxyRequestHandler,
            "_forward_request",
            _paused_second_forward,
        )
        stream_body = b'{"model":"m","stream":true}'
        stream_sock = socket.create_connection(("127.0.0.1", proxy_port), timeout=2.0)
        second_result: dict[str, Any] = {}

        def _second_request() -> None:
            try:
                status, _, _, _ = _send(
                    proxy_port,
                    token=TOKEN_A,
                    method="POST",
                    path="/v1/chat/completions",
                    headers={"X-Request-Id": "second"},
                    body=b'{"model":"m"}',
                    timeout=3.0,
                )
                second_result["status"] = status
            except Exception as exc:  # noqa: BLE001 - cut connection is expected
                second_result["error"] = type(exc).__name__

        second_thread = threading.Thread(target=_second_request, daemon=True)
        try:
            stream_request = _raw_post_request(
                TOKEN_A,
                [
                    f"Content-Length: {len(stream_body)}".encode("ascii"),
                    b"X-Request-Id: stream-hold",
                ],
                body=stream_body,
                connection=b"keep-alive",
            )
            stream_sock.sendall(stream_request)
            assert stream_started.wait(timeout=3.0)
            partial = b""
            stream_sock.settimeout(2.0)
            while b"data:" not in partial:
                data = stream_sock.recv(4096)
                if not data:
                    break
                partial += data
            assert b"data:" in partial

            second_thread.start()
            assert second_entered.wait(timeout=3.0)
            _write_tokens_atomic(tokens_file, _table_payload(2, {}))
            server.audit.refresh_table()
            with server.audit._lock:
                record = server.audit._attempts["tid-a-0001"]
                record.revoke_deadline = time.monotonic() - 1.0
            second_proceed.set()
            assert requests_done.wait(timeout=2.0)
            second_thread.join(timeout=2.0)
            assert not second_thread.is_alive()
            assert "error" in second_result
            _drain_until_closed(stream_sock)

            data = vllm_proxy.wait_for_finalized_proxy_stats(
                stats_dir / "stats.json",
                token_id="tid-a-0001",
                expected_generation=2,
                timeout=2.0,
                poll_interval=0.01,
            )
            assert data is not None
            attempt = data["attempts"]["tid-a-0001"]
            assert attempt["finalized"] is True
            assert attempt["finalized_generation"] == 2
            assert attempt["allowed_requests"] == 1
            assert attempt["inference_requests"] == 1
            assert attempt["upstream_error"] == 0
            assert attempt["client_disconnect"] == 0
        finally:
            second_proceed.set()
            second_thread.join(timeout=2.0)
            stream_sock.close()
            release_upstream.set()
            _stop_proxy(server)
    finally:
        release_upstream.set()
        upstream.close()


@pytest.mark.parametrize("stream_kind", ["chunked", "content-length"])
@pytest.mark.parametrize("cancelled", [True, False])
def test_stream_read_attribute_error_is_quiet_when_cut_and_upstream_error_otherwise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    stream_kind: str,
    cancelled: bool,
) -> None:
    upstream = MockUpstream()
    release_upstream = threading.Event()

    def _responder(handler: BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
        if rec["request_id"] != "stream-target":
            _default_responder(handler, rec)
            return
        if stream_kind == "chunked":
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
            handler.send_header("Transfer-Encoding", "chunked")
            handler.send_header("Connection", "close")
            handler.end_headers()
            chunk = b"data: x\n\n"
            handler.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
            handler.wfile.flush()
        else:
            handler.send_response(200)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", "50")
            handler.send_header("Connection", "close")
            handler.end_headers()
            handler.wfile.write(b"hello")
            handler.wfile.flush()
        release_upstream.wait(timeout=5.0)
        handler.close_connection = True

    upstream.responder = _responder
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    stats_dir = tmp_path / "stats"
    tokens_file.parent.mkdir(parents=True, exist_ok=True)
    original_read1 = http.client.HTTPResponse.read1
    second_read_started = threading.Event()
    allow_second_read = threading.Event()
    read_calls = {"count": 0}

    def _flaky_read1(self_resp: http.client.HTTPResponse, n: int = -1) -> bytes:
        read_calls["count"] += 1
        if read_calls["count"] == 2:
            second_read_started.set()
            assert allow_second_read.wait(timeout=3.0)
            raise AttributeError("'NoneType' object has no attribute 'close'")
        return original_read1(self_resp, n)

    monkeypatch.setattr(http.client.HTTPResponse, "read1", _flaky_read1)
    try:
        _write_tokens_atomic(
            tokens_file,
            _table_payload(1, {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")}),
        )
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            revoke_grace_seconds=0.5,
            table_poll_seconds=60.0,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
        request_done = _track_request_threads(server, expected=1)
        capsys.readouterr()
        client_sock = socket.create_connection(("127.0.0.1", proxy_port), timeout=2.0)
        try:
            body = b'{"model":"m","stream":true}'
            request = _raw_post_request(
                TOKEN_A,
                [
                    f"Content-Length: {len(body)}".encode("ascii"),
                    b"X-Request-Id: stream-target",
                ],
                body=body,
                connection=b"keep-alive",
            )
            client_sock.sendall(request)
            assert second_read_started.wait(timeout=3.0)
            if cancelled:
                _write_tokens_atomic(tokens_file, _table_payload(2, {}))
                server.audit.refresh_table()
                with server.audit._lock:
                    record = server.audit._attempts["tid-a-0001"]
                    record.revoke_deadline = time.monotonic() - 1.0
                    server.audit._process_revocations_locked(time.monotonic())
            allow_second_read.set()
            assert request_done.wait(timeout=2.0)
            _drain_until_closed(client_sock)
            captured = capsys.readouterr()
            assert "Traceback" not in captured.err
            if cancelled:
                assert "UPSTREAM_ERROR" not in captured.err
                assert "OK " not in captured.err
                data = vllm_proxy.wait_for_finalized_proxy_stats(
                    stats_dir / "stats.json",
                    token_id="tid-a-0001",
                    expected_generation=2,
                    timeout=2.0,
                    poll_interval=0.01,
                )
                assert data is not None
                attempt = data["attempts"]["tid-a-0001"]
                assert attempt["finalized"] is True
                assert attempt["allowed_requests"] == 1
                assert attempt["inference_requests"] == 1
                assert attempt["upstream_error"] == 0
                assert attempt["client_disconnect"] == 0
            else:
                assert "UPSTREAM_ERROR phase=stream" in captured.err
                assert "OK " not in captured.err
                raw_stats = _wait_for_attempt(
                    stats_dir,
                    "tid-a-0001",
                    lambda att: (
                        att["allowed_requests"] == 1
                        and att["inference_requests_provisional"] == 1
                        and att["upstream_error"] == 1
                    ),
                    timeout=2.0,
                )
                assert raw_stats is not None
                assert raw_stats["attempts"]["tid-a-0001"]["upstream_error"] == 1
        finally:
            allow_second_read.set()
            client_sock.close()
            release_upstream.set()
            _stop_proxy(server)
    finally:
        release_upstream.set()
        upstream.close()


def _stale_reads(
    monkeypatch: pytest.MonkeyPatch, tokens_file: Path, contents: list[bytes]
) -> list[int]:
    """Serve ``contents`` for the next reads of ``tokens_file``; count every read."""
    real_read_bytes = Path.read_bytes
    pending = list(contents)
    reads = [0]

    def _read_bytes(self_path: Path) -> bytes:
        if self_path != tokens_file:
            return real_read_bytes(self_path)
        reads[0] += 1
        return pending.pop(0) if pending else real_read_bytes(self_path)

    monkeypatch.setattr(Path, "read_bytes", _read_bytes)
    return reads


@pytest.mark.parametrize("stale", ["old_content", "truncated", "regressed"])
def test_stale_read_after_atomic_replace_recovers_without_rewrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stale: str
) -> None:
    tokens_file = tmp_path / "tokens.json"
    stats_dir = tmp_path / "stats"
    entry_a = _entry("tid-a", "job-a", 1, "127.0.0.1")
    entry_b = _entry("tid-b", "job-b", 1, "127.0.0.2")
    _write_tokens_atomic(tokens_file, _table_payload(1, {TOKEN_A: entry_a}))
    generation_1 = tokens_file.read_bytes()
    controller = vllm_proxy.ProxyAuditController(
        tokens_file=tokens_file, stats_dir=stats_dir, table_poll_seconds=0.02
    )
    _write_tokens_atomic(tokens_file, _table_payload(2, {TOKEN_A: entry_a, TOKEN_B: entry_b}))
    generation_2 = tokens_file.read_bytes()
    assert controller.refresh_table() == "ok"

    # The host revokes token A, but the first read of the new file is stale.
    _write_tokens_atomic(tokens_file, _table_payload(3, {TOKEN_B: entry_b}))
    replaced = tokens_file.stat()
    content = {
        "old_content": generation_2,
        "truncated": tokens_file.read_bytes()[:20],
        "regressed": generation_1,
    }[stale]
    _stale_reads(monkeypatch, tokens_file, [content])
    assert controller.refresh_table() == ("ok" if stale == "old_content" else "invalid")
    if stale != "old_content":
        assert controller.authenticate_token(TOKEN_A, "127.0.0.1")[0] == "table_error"
        assert controller.authenticate_token(TOKEN_B, "127.0.0.2")[0] == "table_error"

    controller.start()
    try:
        stats = _wait_for_attempt(stats_dir, "tid-a", lambda attempt: attempt["finalized"])
        assert stats is not None
        assert stats["loaded_generation"] == 3
        assert controller.authenticate_token(TOKEN_A, "127.0.0.1")[0] == "invalid_token"
        assert controller.authenticate_token(TOKEN_B, "127.0.0.2")[0] == "ok"
        assert tokens_file.stat().st_ino == replaced.st_ino
        assert tokens_file.stat().st_mtime_ns == replaced.st_mtime_ns
    finally:
        controller.stop()


def test_unchanged_table_is_revalidated_after_ttl_without_stats_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tokens_file = tmp_path / "tokens.json"
    _write_tokens_atomic(
        tokens_file, _table_payload(1, {TOKEN_A: _entry("tid-a", "job-a", 1, "127.0.0.1")})
    )
    clock = [1000.0]
    monkeypatch.setattr(vllm_proxy.time, "monotonic", lambda: clock[0])
    controller = vllm_proxy.ProxyAuditController(
        tokens_file=tokens_file, stats_dir=tmp_path / "stats", table_poll_seconds=60.0
    )
    controller.refresh_table()
    reads = _stale_reads(monkeypatch, tokens_file, [])
    writes: list[int] = []
    monkeypatch.setattr(controller, "_write_stats_locked", lambda: writes.append(1))
    # Within the TTL an unchanged signature is trusted: no read per request.
    for _ in range(5):
        controller.refresh_table()
    assert reads == [0]
    clock[0] += 0.3
    for _ in range(5):
        assert controller.refresh_table() == "ok"
    assert reads == [1]
    assert controller._dirty is False
    assert writes == []


@pytest.mark.parametrize("broken", ["truncated", "regressed"])
def test_broken_table_on_disk_stays_unavailable_and_never_revives_a_revoked_token(
    tmp_path: Path, broken: str
) -> None:
    tokens_file = tmp_path / "tokens.json"
    entry_a = _entry("tid-a", "job-a", 1, "127.0.0.1")
    _write_tokens_atomic(tokens_file, _table_payload(1, {TOKEN_A: entry_a}))
    controller = vllm_proxy.ProxyAuditController(tokens_file=tokens_file, table_poll_seconds=0.02)
    assert controller.authenticate_token(TOKEN_A, "127.0.0.1")[0] == "ok"
    _write_tokens_atomic(tokens_file, _table_payload(2, {}))
    assert controller.begin_request(TOKEN_A, "127.0.0.1")[0] == "invalid_token"

    if broken == "truncated":
        _write_text_atomic(tokens_file, "{not-json")
    else:
        _write_tokens_atomic(tokens_file, _table_payload(1, {TOKEN_A: entry_a}))
    for _ in range(5):
        assert controller.begin_request(TOKEN_A, "127.0.0.1") == ("table_error", None)
        time.sleep(0.01)


def test_disconnect_container_uses_the_given_host_env(tmp_path: Path) -> None:
    record = tmp_path / "env.txt"
    fake = tmp_path / "docker"
    fake.write_text(f'#!/bin/sh\nenv > "{record}"\n', encoding="utf-8")
    fake.chmod(0o755)
    assert vllm_proxy.disconnect_container_from_network(
        "net", "ctr", docker_bin=str(fake), host_env={"KEEP": "yes", "HF_TOKEN": "hf-value"}
    )
    text = record.read_text(encoding="utf-8")
    assert "KEEP=yes" in text
    assert "hf-value" not in text


@pytest.mark.parametrize("listing_fails", [False, True])
def test_stale_directory_entry_is_refreshed_by_listing_the_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, listing_fails: bool
) -> None:
    """A replaced file whose open() fails until its directory is listed stays available."""
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    tokens_file.parent.mkdir()
    entry_a = _entry("tid-a", "job-a", 1, "127.0.0.1")
    entry_b = _entry("tid-b", "job-b", 1, "127.0.0.2")
    _write_tokens_atomic(tokens_file, _table_payload(1, {TOKEN_A: entry_a}))
    controller = vllm_proxy.ProxyAuditController(tokens_file=tokens_file, table_poll_seconds=0.02)
    real_listdir = os.listdir
    real_loader = vllm_proxy._load_tokens_table_from_path
    stale_entry = [False]

    def listdir(path: Any = ".") -> list[str]:
        if Path(path) == tokens_file.parent:
            if listing_fails:
                raise PermissionError("simulated listing failure")
            stale_entry[0] = False
        return real_listdir(path)

    def load(path: Path) -> vllm_proxy.ProxyTokenTable:
        if stale_entry[0]:
            raise FileNotFoundError(path)
        return real_loader(path)

    monkeypatch.setattr(vllm_proxy.os, "listdir", listdir)
    monkeypatch.setattr(vllm_proxy, "_load_tokens_table_from_path", load)
    for generation in (2, 3):
        entries = {TOKEN_A: entry_a, TOKEN_B: entry_b} if generation == 2 else {TOKEN_B: entry_b}
        _write_tokens_atomic(tokens_file, _table_payload(generation, entries))
        stale_entry[0] = True
        status = controller.begin_request(TOKEN_B, "127.0.0.2")[0]
        # A failed listing is ignored; the failing open() still decides, fail closed.
        assert status == ("table_error" if listing_fails else "ok")
        assert controller._table_state == ("missing" if listing_fails else "ok")
    if not listing_fails:
        assert controller.begin_request(TOKEN_A, "127.0.0.1")[0] == "invalid_token"


def test_listing_failure_alone_does_not_make_a_readable_table_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tokens_file = tmp_path / "tokens.json"
    _write_tokens_atomic(
        tokens_file, _table_payload(1, {TOKEN_A: _entry("tid-a", "job-a", 1, "127.0.0.1")})
    )

    def listdir(path: Any = ".") -> list[str]:
        raise PermissionError("simulated listing failure")

    monkeypatch.setattr(vllm_proxy.os, "listdir", listdir)
    controller = vllm_proxy.ProxyAuditController(tokens_file=tokens_file)
    assert controller.begin_request(TOKEN_A, "127.0.0.1")[0] == "ok"


def test_really_missing_tokens_file_stays_503(tmp_path: Path) -> None:
    upstream = MockUpstream()
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    tokens_file.parent.mkdir()
    try:
        _write_tokens_atomic(
            tokens_file, _table_payload(1, {TOKEN_A: _entry("tid-a", "job-a", 1, "127.0.0.1")})
        )
        server, proxy_port = _start_proxy(
            vllm_proxy.parse_upstream_url(
                f"http://127.0.0.1:{upstream.port}/v1", api_key=REAL_API_KEY, allow_local_http=True
            ),
            audit=vllm_proxy.ProxyAuditConfig(
                tokens_file=tokens_file,
                stats_dir=tmp_path / "stats",
                table_poll_seconds=0.02,
                approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
            ),
        )
        try:
            assert _send(proxy_port, token=TOKEN_A)[0] == 200
            tokens_file.unlink()
            for _ in range(3):
                assert _send(proxy_port, token=TOKEN_A)[0] == 503
                time.sleep(0.03)
            tokens_file.parent.rmdir()
            assert _send(proxy_port, token=TOKEN_A)[0] == 503
            assert len(upstream.hits) == 1
        finally:
            _stop_proxy(server)
    finally:
        upstream.close()


def test_valid_token_is_never_503_while_tokens_json_is_replaced(tmp_path: Path) -> None:
    upstream = MockUpstream()
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    registered = vllm_proxy.register_proxy_token(
        tokens_file, job_id="steady", attempt=1, container_ip="127.0.0.1"
    )
    server, proxy_port = _start_proxy(
        vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1", api_key=REAL_API_KEY, allow_local_http=True
        ),
        audit=vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=tmp_path / "stats",
            table_poll_seconds=0.02,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        ),
    )
    stop = threading.Event()
    replaced: list[int] = []

    def churn() -> None:
        while not stop.is_set():
            other = vllm_proxy.register_proxy_token(
                tokens_file, job_id=f"churn-{len(replaced)}", attempt=1, container_ip="127.0.0.2"
            )
            replaced.append(vllm_proxy.revoke_proxy_token(tokens_file, token=other.token))

    writer = threading.Thread(target=churn)
    writer.start()
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            responses = list(
                pool.map(lambda _: _send(proxy_port, token=registered.token)[:2], range(200))
            )
    finally:
        stop.set()
        writer.join(timeout=10)
        _stop_proxy(server)
        upstream.close()
    # Show every non-200 response on failure, with the keys redacted.
    failures = [
        (
            status,
            body.decode("utf-8", "replace")
            .replace(registered.token, "[token]")
            .replace(REAL_API_KEY, "[api-key]"),
        )
        for status, body in responses
        if status != 200
    ]
    assert not failures, f"{len(failures)} of {len(responses)} responses were not 200: {failures}"
    assert len(responses) == 200
    assert len(replaced) > 1


@pytest.mark.parametrize("stale", ["stat-missing", "stat-old", "open-missing"])
def test_stale_bind_mount_entry_is_retried_without_a_first_listing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stale: str
) -> None:
    """The entry goes stale after the request's own listing; a retry lists again."""
    tokens_file = tmp_path / "ctrl" / "tokens.json"
    tokens_file.parent.mkdir()
    entry_a = _entry("tid-a", "job-a", 1, "127.0.0.1")
    entry_b = _entry("tid-b", "job-b", 1, "127.0.0.2")
    _write_tokens_atomic(tokens_file, _table_payload(1, {TOKEN_A: entry_a, TOKEN_B: entry_b}))
    controller = vllm_proxy.ProxyAuditController(tokens_file=tokens_file)
    old_stat = tokens_file.stat()
    _write_tokens_atomic(tokens_file, _table_payload(2, {TOKEN_A: entry_a}))
    controller._revalidate_at = 0.0  # the cached table is due for a re-read
    is_stale = [True]
    listings: list[int] = []
    real_listdir, real_stat, real_read = os.listdir, Path.stat, Path.read_bytes

    def listdir(path: Any = ".") -> list[str]:
        if Path(path) == tokens_file.parent:
            listings.append(1)
            is_stale[0] = False
        return real_listdir(path)

    def fake_stat(self: Path, **kwargs: Any) -> os.stat_result:
        if self == tokens_file and is_stale[0]:
            if stale == "stat-missing":
                raise FileNotFoundError(self)
            if stale == "stat-old":
                return old_stat
        return real_stat(self, **kwargs)

    def read_bytes(self: Path) -> bytes:
        if self == tokens_file and is_stale[0]:
            raise FileNotFoundError(self)
        return real_read(self)

    monkeypatch.setattr(vllm_proxy.os, "listdir", listdir)
    monkeypatch.setattr(Path, "stat", fake_stat)
    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    assert controller.begin_request(TOKEN_A, "127.0.0.1")[0] == "ok"
    assert listings == [1]
    # The refreshed table is the new one: the revoked token stays refused.
    assert controller.begin_request(TOKEN_B, "127.0.0.2")[0] == "invalid_token"


def test_a_file_that_changes_during_several_reads_is_read_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tokens_file = tmp_path / "tokens.json"
    entry_a = _entry("tid-a", "job-a", 1, "127.0.0.1")
    _write_tokens_atomic(tokens_file, _table_payload(1, {TOKEN_A: entry_a}))
    real_read = Path.read_bytes
    changes = [vllm_proxy.TOKENS_CHANGED_ATTEMPTS - 1]
    generation = [1]

    def read_bytes(self: Path) -> bytes:
        data = real_read(self)
        if self == tokens_file and changes[0]:
            changes[0] -= 1
            generation[0] += 1
            _write_tokens_atomic(tokens_file, _table_payload(generation[0], {TOKEN_A: entry_a}))
        return data

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    assert vllm_proxy.read_proxy_tokens(tokens_file).generation == generation[0]
    changes[0] = 1000  # it never settles: still an error, after a bounded number of reads
    with pytest.raises(vllm_proxy.TokenTableError, match="changed_during_read"):
        vllm_proxy.read_proxy_tokens(tokens_file)
    assert changes[0] == 1000 - vllm_proxy.TOKENS_CHANGED_ATTEMPTS


def test_one_request_lists_the_control_directory_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tokens_file = tmp_path / "tokens.json"
    _write_tokens_atomic(
        tokens_file, _table_payload(1, {TOKEN_A: _entry("tid-a", "job-a", 1, "127.0.0.1")})
    )
    controller = vllm_proxy.ProxyAuditController(tokens_file=tokens_file)
    listings: list[Any] = []
    monkeypatch.setattr(vllm_proxy.os, "listdir", lambda path=".": listings.append(path) or [])
    # The two table checks of _handle_audited_proxy_request().
    assert controller.refresh_table() == "ok"
    assert controller.begin_request(TOKEN_A, "127.0.0.1")[0] == "ok"
    assert listings == [tmp_path]


def test_listen_backlog_is_128() -> None:
    assert vllm_proxy._VLLMProxyServer.request_queue_size == 128
    assert vllm_proxy._VLLMProxyServerV6.request_queue_size == 128


@pytest.mark.parametrize(
    ("listen_host", "server_cls"),
    [("127.0.0.1", "_VLLMProxyServer"), ("::1", "_VLLMProxyServerV6")],
)
def test_proxy_starts_without_a_reverse_lookup(
    monkeypatch: pytest.MonkeyPatch, listen_host: str, server_cls: str
) -> None:
    def fail(*args: object) -> None:
        raise AssertionError("reverse lookup while binding")

    monkeypatch.setattr(socket, "getfqdn", fail)
    monkeypatch.setattr(socket, "gethostbyaddr", fail)
    cfg = vllm_proxy.parse_upstream_url("https://api.example.com/v1", api_key="k")
    server, port = _start_proxy(cfg, listen_host=listen_host)
    try:
        assert type(server) is getattr(vllm_proxy, server_cls)
        assert (server.server_name, server.server_port) == (listen_host, port)
        with socket.create_connection((listen_host, port), timeout=5):
            pass
    finally:
        server.shutdown()
        server.server_close()


def test_upstream_connects_to_ipv4_addresses_first(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = vllm_proxy.parse_upstream_url("https://api.example.com/v1", api_key="k")
    approved = ["[2001:db8::1]:443", "192.0.2.2:443", "[2001:db8::2]:443", "192.0.2.1:443"]
    ordered = vllm_proxy._resolve_pinned_addrs(cfg, approved, field_name="upstream")
    assert [ip for ip, _ in ordered] == ["192.0.2.2", "192.0.2.1", "2001:db8::1", "2001:db8::2"]

    infos = [
        (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("fdc4::1", 80, 0, 0)),
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.65.254", 80)),
    ]
    monkeypatch.setattr(vllm_proxy.socket, "getaddrinfo", lambda *args, **kwargs: infos)
    local = vllm_proxy.parse_upstream_url(
        "http://host.docker.internal:80/v1", api_key="", allow_local_http=True
    )
    resolved = vllm_proxy._resolve_pinned_addrs(local, None, field_name="upstream")
    assert [ip for ip, _ in resolved] == ["192.168.65.254", "fdc4::1"]


def _optional_stats_attempt(
    token_id: str,
    *,
    finalized: bool = True,
    optional: dict[str, Any] | None = None,
) -> dict[str, Any]:
    attempt: dict[str, Any] = {
        "token_id": token_id,
        "job_id": f"job-{token_id}",
        "attempt": 1,
        "container_ip": "127.0.0.1",
        "generation": 3,
        "finalized": finalized,
        "finalized_generation": 3 if finalized else None,
        "inference_requests": 1 if finalized else None,
        "inference_requests_provisional": 1,
    }
    for field_name in vllm_proxy.AUDIT_COUNTER_FIELDS:
        attempt[field_name] = 0
    if not finalized:
        attempt["inference_requests"] = None
    if optional:
        attempt.update(optional)
    return attempt


def _optional_stats_payload(attempts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    counters = {field_name: 0 for field_name in vllm_proxy.AUDIT_COUNTER_FIELDS}
    return {
        "schema_version": vllm_proxy.STATS_SCHEMA_VERSION,
        "loaded_generation": 3,
        "table_state": "ok",
        "totals": counters,
        "unattributed": dict(counters),
        "attempts": attempts,
        "finalized": all(attempt["finalized"] for attempt in attempts.values()),
        "finalized_generation": (
            3 if all(attempt["finalized"] for attempt in attempts.values()) else None
        ),
    }


def test_keyless_models_rejected_counts_only_bare_get_models_from_a_known_attempt(
    tmp_path: Path,
) -> None:
    upstream = MockUpstream()
    try:
        tokens_file = tmp_path / "ctrl" / "tokens.json"
        stats_dir = tmp_path / "stats"
        tokens_file.parent.mkdir(parents=True, exist_ok=True)
        _write_tokens_atomic(
            tokens_file,
            _table_payload(
                1,
                {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")},
            ),
        )
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            table_poll_seconds=0.02,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
        try:
            initial = _wait_for_attempt(
                stats_dir,
                "tid-a-0001",
                lambda att: (
                    att.get("keyless_models_rejected") == 0 and att.get("inference_completed") == 0
                ),
            )
            assert initial is not None

            upstream_hits = len(upstream.hits)
            status, _, _, _ = _send(proxy_port, method="GET", path="/v1/models")
            assert status == 403
            first = _wait_for_stats(
                stats_dir,
                lambda data: (
                    data["attempts"]["tid-a-0001"].get("rejected_403") == 1
                    and data["attempts"]["tid-a-0001"].get("keyless_models_rejected") == 1
                ),
            )
            assert first is not None
            rejected = 1

            duplicate_auth = (
                b"GET /v1/models HTTP/1.1\r\n"
                b"Host: ci-vllm-proxy\r\n"
                + f"Authorization: Bearer {TOKEN_A}\r\n".encode("ascii")
                + f"Authorization: Bearer {TOKEN_A}\r\n".encode("ascii")
                + b"Connection: close\r\n\r\n"
            )
            assert _raw_status(_raw_http(proxy_port, duplicate_auth)) == 403
            rejected += 1

            status, _, _, _ = _send(
                proxy_port,
                method="GET",
                path="/v1/models",
                headers={"Authorization": "NotBearer value"},
            )
            assert status == 403
            rejected += 1

            status, _, _, _ = _send(
                proxy_port,
                method="GET",
                path="/v1/models",
                headers={"Authorization": "Bearer "},
            )
            assert status == 403
            rejected += 1

            status, _, _, _ = _send(proxy_port, token=TOKEN_B, method="GET", path="/v1/models")
            assert status == 403
            rejected += 1

            assert (
                _raw_status(
                    _raw_http(
                        proxy_port,
                        _raw_request_bytes("GET", "/v1/models", host="evil.example"),
                    )
                )
                == 403
            )
            rejected += 1

            assert (
                _raw_status(_raw_http(proxy_port, _raw_request_bytes("GET", "//v1/models"))) == 403
            )
            rejected += 1

            assert (
                _raw_status(
                    _raw_http(
                        proxy_port,
                        _raw_request_bytes("GET", "/v1/models?x=1"),
                    )
                )
                == 403
            )
            rejected += 1

            status, _, _, _ = _send(proxy_port, method="POST", path="/v1/models")
            assert status == 403
            rejected += 1

            duplicate_host = (
                b"GET /v1/models HTTP/1.1\r\n"
                b"Host: ci-vllm-proxy\r\n"
                b"Host: ci-vllm-proxy\r\n"
                b"Connection: close\r\n\r\n"
            )
            assert _raw_status(_raw_http(proxy_port, duplicate_host)) == 403
            rejected += 1

            lowercase_get = (
                b"get /v1/models HTTP/1.1\r\nHost: ci-vllm-proxy\r\nConnection: close\r\n\r\n"
            )
            assert _raw_status(_raw_http(proxy_port, lowercase_get)) == 403
            rejected += 1

            malformed_header = (
                b"GET /v1/models HTTP/1.1\r\n"
                b"Host: ci-vllm-proxy\r\n"
                b"Broken Header: value\r\n"
                + f"Authorization: Bearer {TOKEN_A}\r\n".encode("ascii")
                + b"Connection: close\r\n\r\n"
            )
            assert _raw_status(_raw_http(proxy_port, malformed_header)) == 403
            rejected += 1

            stats = _wait_for_stats(
                stats_dir,
                lambda data: (
                    data["attempts"]["tid-a-0001"].get("rejected_403") == rejected
                    and data["attempts"]["tid-a-0001"].get("keyless_models_rejected") == 1
                ),
            )
            assert stats is not None
            assert len(upstream.hits) == upstream_hits

            status, _, _, _ = _send(proxy_port, method="GET", path="/v1/models")
            assert status == 403
            stats = _wait_for_stats(
                stats_dir,
                lambda data: (
                    data["attempts"]["tid-a-0001"].get("rejected_403") == rejected + 1
                    and data["attempts"]["tid-a-0001"].get("keyless_models_rejected") == 2
                ),
            )
            assert stats is not None
            assert stats["attempts"]["tid-a-0001"]["inference_completed"] == 0
            assert len(upstream.hits) == upstream_hits
        finally:
            _stop_proxy(server)
    finally:
        upstream.close()


def test_keyless_models_rejected_is_not_counted_without_a_known_attempt(tmp_path: Path) -> None:
    upstream = MockUpstream()
    try:
        tokens_file = tmp_path / "ctrl" / "tokens.json"
        stats_dir = tmp_path / "stats"
        tokens_file.parent.mkdir(parents=True, exist_ok=True)
        _write_tokens_atomic(
            tokens_file,
            _table_payload(
                1,
                {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "10.0.0.9")},
            ),
        )
        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            table_poll_seconds=0.02,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
        try:
            status, _, _, _ = _send(proxy_port, method="GET", path="/v1/models")
            assert status == 403
            stats = _wait_for_stats(
                stats_dir,
                lambda data: data.get("unattributed", {}).get("rejected_403") == 1,
            )
            assert stats is not None
            assert "keyless_models_rejected" not in stats["unattributed"]
            assert stats["attempts"]["tid-a-0001"]["keyless_models_rejected"] == 0
            assert len(upstream.hits) == 0
        finally:
            _stop_proxy(server)
    finally:
        upstream.close()


def _start_single_attempt_audit_proxy(
    tmp_path: Path,
    upstream: MockUpstream,
    name: str,
    *,
    max_body_bytes: int = vllm_proxy.DEFAULT_MAX_REQUEST_BODY_BYTES,
) -> tuple[vllm_proxy._VLLMProxyServer, int, Path, Path]:
    case_dir = tmp_path / name
    tokens_file = case_dir / "ctrl" / "tokens.json"
    stats_dir = case_dir / "stats"
    tokens_file.parent.mkdir(parents=True, exist_ok=True)
    _write_tokens_atomic(
        tokens_file,
        _table_payload(
            1,
            {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")},
        ),
    )
    upstream_cfg = vllm_proxy.parse_upstream_url(
        f"http://127.0.0.1:{upstream.port}/v1",
        api_key=REAL_API_KEY,
        allow_local_http=True,
        max_body_bytes=max_body_bytes,
    )
    audit = vllm_proxy.ProxyAuditConfig(
        tokens_file=tokens_file,
        stats_dir=stats_dir,
        table_poll_seconds=0.02,
        approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
    )
    server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
    return server, proxy_port, tokens_file, stats_dir


def _finalize_single_attempt(
    server: vllm_proxy._VLLMProxyServer,
    stats_dir: Path,
) -> dict[str, Any]:
    server.audit.finalize_for_shutdown(timeout=10.0)
    data = vllm_proxy.read_proxy_stats(
        stats_dir / "stats.json",
        token_id="tid-a-0001",
    )
    assert data is not None
    return data["attempts"]["tid-a-0001"]


def test_token_table_unavailable_marks_keyless_models_rejected_unknown(
    tmp_path: Path,
) -> None:
    upstream = MockUpstream()
    try:
        server, proxy_port, tokens_file, stats_dir = _start_single_attempt_audit_proxy(
            tmp_path, upstream, "table-503"
        )
        try:
            assert _send(proxy_port, method="GET", path="/v1/models")[0] == 403
            assert (
                _send(
                    proxy_port,
                    token=TOKEN_A,
                    method="POST",
                    path="/v1/chat/completions",
                    body=b'{"model":"m"}',
                )[0]
                == 200
            )
            _write_text_atomic(tokens_file, "{broken-tokens")
            assert _send(proxy_port, token=TOKEN_A, method="GET", path="/v1/models")[0] == 503
            _write_tokens_atomic(
                tokens_file,
                _table_payload(
                    2,
                    {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")},
                ),
            )
            assert server.audit.refresh_table() == "ok"
            attempt = _finalize_single_attempt(server, stats_dir)
            assert "keyless_models_rejected" not in attempt
            assert attempt["rejected_403"] == 1
            assert attempt["inference_completed"] == 1
        finally:
            _stop_proxy(server)
    finally:
        upstream.close()


def test_token_table_invalid_at_authentication_marks_keyless_models_rejected_unknown(
    tmp_path: Path,
) -> None:
    upstream = MockUpstream()
    try:
        server, proxy_port, tokens_file, stats_dir = _start_single_attempt_audit_proxy(
            tmp_path, upstream, "auth-503"
        )
        try:
            assert server.audit.refresh_table() == "ok"
            assert _send(proxy_port, method="GET", path="/v1/models")[0] == 403
            assert (
                _send(
                    proxy_port,
                    token=TOKEN_A,
                    method="POST",
                    path="/v1/chat/completions",
                    body=b'{"model":"m"}',
                )[0]
                == 200
            )
            original_authenticate = server.audit.authenticate_token

            def authenticate(token: str | None, client_ip: str) -> Any:
                _write_text_atomic(tokens_file, "{broken-tokens")
                server.audit.refresh_table()
                return original_authenticate(token, client_ip)

            server.audit.authenticate_token = authenticate  # type: ignore[method-assign]
            try:
                assert _send(proxy_port, token=TOKEN_A, method="GET", path="/v1/models")[0] == 503
            finally:
                server.audit.authenticate_token = original_authenticate  # type: ignore[method-assign]
            _write_tokens_atomic(
                tokens_file,
                _table_payload(
                    2,
                    {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")},
                ),
            )
            assert server.audit.refresh_table() == "ok"
            attempt = _finalize_single_attempt(server, stats_dir)
            assert "keyless_models_rejected" not in attempt
            assert attempt["rejected_403"] == 1
            assert attempt["inference_completed"] == 1
        finally:
            _stop_proxy(server)
    finally:
        upstream.close()


def test_token_table_invalid_in_begin_request_marks_keyless_models_rejected_unknown(
    tmp_path: Path,
) -> None:
    upstream = MockUpstream()
    try:
        server, proxy_port, tokens_file, stats_dir = _start_single_attempt_audit_proxy(
            tmp_path, upstream, "begin-503"
        )
        try:
            assert server.audit.refresh_table() == "ok"
            assert _send(proxy_port, method="GET", path="/v1/models")[0] == 403
            assert (
                _send(
                    proxy_port,
                    token=TOKEN_A,
                    method="POST",
                    path="/v1/chat/completions",
                    body=b'{"model":"m"}',
                )[0]
                == 200
            )
            original_begin = server.audit.begin_request

            def begin(token: str | None, client_ip: str) -> Any:
                _write_text_atomic(tokens_file, "{broken-tokens")
                return original_begin(token, client_ip)

            server.audit.begin_request = begin  # type: ignore[method-assign]
            try:
                assert _send(proxy_port, token=TOKEN_A, method="GET", path="/v1/models")[0] == 503
            finally:
                server.audit.begin_request = original_begin  # type: ignore[method-assign]
            _write_tokens_atomic(
                tokens_file,
                _table_payload(
                    2,
                    {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")},
                ),
            )
            assert server.audit.refresh_table() == "ok"
            attempt = _finalize_single_attempt(server, stats_dir)
            assert "keyless_models_rejected" not in attempt
            assert attempt["rejected_403"] == 1
            assert attempt["inference_completed"] == 1
        finally:
            _stop_proxy(server)
    finally:
        upstream.close()


def test_body_too_large_marks_keyless_models_rejected_unknown(tmp_path: Path) -> None:
    upstream = MockUpstream()
    try:
        server, proxy_port, _tokens_file, stats_dir = _start_single_attempt_audit_proxy(
            tmp_path, upstream, "body-413", max_body_bytes=32
        )
        try:
            assert _send(proxy_port, method="GET", path="/v1/models")[0] == 403
            assert (
                _send(
                    proxy_port,
                    token=TOKEN_A,
                    method="POST",
                    path="/v1/chat/completions",
                    body=b'{"model":"m"}',
                )[0]
                == 200
            )
            raw = _raw_http_until_close(
                proxy_port,
                _raw_post_request(
                    TOKEN_A,
                    [b"Content-Length: 100", b"X-Request-Id: too-big"],
                    body=b"x" * 100,
                ),
            )
            assert _raw_status(raw) == 413
            attempt = _finalize_single_attempt(server, stats_dir)
            assert "keyless_models_rejected" not in attempt
            assert attempt["rejected_403"] == 1
            assert attempt["inference_completed"] == 1
        finally:
            _stop_proxy(server)
    finally:
        upstream.close()


def test_keyless_models_rejected_stays_unknown_after_a_later_403(tmp_path: Path) -> None:
    upstream = MockUpstream()
    try:
        server, proxy_port, tokens_file, stats_dir = _start_single_attempt_audit_proxy(
            tmp_path, upstream, "unknown-sticky"
        )
        try:
            assert _send(proxy_port, method="GET", path="/v1/models")[0] == 403
            _write_text_atomic(tokens_file, "{broken-tokens")
            assert _send(proxy_port, token=TOKEN_A, method="GET", path="/v1/models")[0] == 503
            _write_tokens_atomic(
                tokens_file,
                _table_payload(
                    2,
                    {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")},
                ),
            )
            assert server.audit.refresh_table() == "ok"
            assert _send(proxy_port, method="GET", path="/v1/models")[0] == 403
            attempt = _finalize_single_attempt(server, stats_dir)
            assert "keyless_models_rejected" not in attempt
            assert attempt["rejected_403"] == 2
        finally:
            _stop_proxy(server)
    finally:
        upstream.close()


def test_inference_completed_counts_only_fully_relayed_2xx_inference_responses(
    tmp_path: Path,
) -> None:
    upstream = MockUpstream()

    def _responder(handler: BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
        request_id = rec["request_id"]
        if request_id == "chunked-full":
            handler.send_response(200)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Transfer-Encoding", "chunked")
            handler.send_header("Connection", "close")
            handler.end_headers()
            for part in (b"first", b"second"):
                handler.wfile.write(f"{len(part):x}\r\n".encode("ascii") + part + b"\r\n")
            handler.wfile.write(b"0\r\n\r\n")
            handler.wfile.flush()
            handler.close_connection = True
            return
        if request_id in {"chunked-cut-zero-a", "chunked-zero-crlf"}:
            handler.send_response(200)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Transfer-Encoding", "chunked")
            handler.send_header("Connection", "close")
            handler.end_headers()
            handler.wfile.write(b"5\r\nhello\r\n")
            handler.wfile.write(b"0" if request_id == "chunked-cut-zero-a" else b"0\r\n")
            handler.wfile.flush()
            handler.close_connection = True
            return
        if request_id == "chunked-leading-zero":
            handler.send_response(200)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Transfer-Encoding", "chunked")
            handler.send_header("Connection", "close")
            handler.end_headers()
            handler.wfile.write(b"0A\r\n0123456789\r\n0\r\n\r\n")
            handler.wfile.flush()
            handler.close_connection = True
            return
        if request_id == "cl-truncate":
            handler.send_response(200)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", "100")
            handler.send_header("Connection", "close")
            handler.end_headers()
            handler.wfile.write(b"short")
            handler.wfile.flush()
            handler.close_connection = True
            return
        if request_id == "chunked-truncate":
            handler.send_response(200)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Transfer-Encoding", "chunked")
            handler.send_header("Connection", "close")
            handler.end_headers()
            handler.wfile.write(b"5\r\nhello\r\n")
            handler.wfile.flush()
            handler.close_connection = True
            return
        if request_id == "status-400":
            payload = b'{"error":"bad"}'
            handler.send_response(400)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(payload)))
            handler.send_header("Connection", "close")
            handler.end_headers()
            handler.wfile.write(payload)
            handler.wfile.flush()
            handler.close_connection = True
            return
        if request_id == "no-end":
            handler.send_response(200)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Connection", "close")
            handler.end_headers()
            handler.wfile.write(b'{"ok":true}')
            handler.wfile.flush()
            handler.close_connection = True
            return
        _default_responder(handler, rec)

    upstream.responder = _responder
    body = b'{"model":"m"}'

    def run_case(name: str, send: Callable[[int], None]) -> dict[str, Any]:
        server, proxy_port, _tokens_file, stats_dir = _start_single_attempt_audit_proxy(
            tmp_path, upstream, name
        )
        try:
            send(proxy_port)
            attempt = _finalize_single_attempt(server, stats_dir)
            assert attempt["allowed_requests"] == 1
            return attempt
        finally:
            _stop_proxy(server)

    def post(
        proxy_port: int,
        request_id: str,
        *,
        path: str = "/v1/chat/completions",
        expected_status: int = 200,
    ) -> None:
        status, _, _, _ = _send(
            proxy_port,
            token=TOKEN_A,
            method="POST",
            path=path,
            headers={"X-Request-Id": request_id},
            body=body,
        )
        assert status == expected_status

    def post_raw(proxy_port: int, request_id: str) -> None:
        raw = _raw_http_until_close(
            proxy_port,
            _raw_post_request(
                TOKEN_A,
                [
                    b"Content-Length: 13",
                    f"X-Request-Id: {request_id}".encode("ascii"),
                ],
                body=body,
            ),
        )
        assert raw.split(b"\r\n", 1)[0].startswith(b"HTTP/1.1 200")

    def get_models(proxy_port: int) -> None:
        assert _send(proxy_port, token=TOKEN_A, method="GET", path="/v1/models")[0] == 200

    try:
        attempt = run_case("cl-full", lambda proxy_port: post(proxy_port, "cl-full"))
        assert attempt["inference_completed"] == 1
        assert attempt["inference_requests_provisional"] == 1
        assert attempt["upstream_error"] == 0

        attempt = run_case(
            "chunked-full",
            lambda proxy_port: post(proxy_port, "chunked-full", path="/v1/responses"),
        )
        assert attempt["inference_completed"] == 1
        assert attempt["inference_requests_provisional"] == 1
        assert attempt["upstream_error"] == 0

        attempt = run_case(
            "chunked-cut-zero-a",
            lambda proxy_port: post_raw(proxy_port, "chunked-cut-zero-a"),
        )
        assert attempt["inference_completed"] == 0
        assert attempt["inference_requests_provisional"] == 1
        assert attempt["upstream_error"] == 0

        attempt = run_case(
            "chunked-zero-crlf",
            lambda proxy_port: post_raw(proxy_port, "chunked-zero-crlf"),
        )
        assert attempt["inference_completed"] == 1
        assert attempt["inference_requests_provisional"] == 1
        assert attempt["upstream_error"] == 0

        attempt = run_case(
            "chunked-leading-zero",
            lambda proxy_port: post_raw(proxy_port, "chunked-leading-zero"),
        )
        assert attempt["inference_completed"] == 1
        assert attempt["inference_requests_provisional"] == 1
        assert attempt["upstream_error"] == 0

        attempt = run_case("cl-truncate", lambda proxy_port: post_raw(proxy_port, "cl-truncate"))
        assert attempt["inference_completed"] == 0
        assert attempt["inference_requests_provisional"] == 1
        assert attempt["upstream_error"] == 1

        attempt = run_case(
            "chunked-truncate",
            lambda proxy_port: post_raw(proxy_port, "chunked-truncate"),
        )
        assert attempt["inference_completed"] == 0
        assert attempt["inference_requests_provisional"] == 1
        assert attempt["upstream_error"] == 1

        attempt = run_case(
            "status-400",
            lambda proxy_port: post(proxy_port, "status-400", expected_status=400),
        )
        assert attempt["inference_completed"] == 0
        assert attempt["inference_requests_provisional"] == 0
        assert attempt["upstream_error"] == 1

        attempt = run_case("no-end", lambda proxy_port: post(proxy_port, "no-end"))
        assert attempt["inference_completed"] == 0
        assert attempt["inference_requests_provisional"] == 1
        assert attempt["upstream_error"] == 0

        attempt = run_case("get-models", get_models)
        assert attempt["inference_completed"] == 0
        assert attempt["inference_requests_provisional"] == 0
        assert attempt["upstream_error"] == 0
    finally:
        upstream.close()


def test_inference_completed_is_not_counted_after_client_disconnect(tmp_path: Path) -> None:
    upstream = MockUpstream()
    started = threading.Event()
    release = threading.Event()
    release_timed_out = threading.Event()
    first_chunk = b'data: {"delta":"first"}\n\n'

    def _responder(handler: BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
        if rec["request_id"] != "disconnect":
            _default_responder(handler, rec)
            return
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
        handler.send_header("Transfer-Encoding", "chunked")
        handler.send_header("Connection", "close")
        handler.end_headers()
        handler.wfile.write(f"{len(first_chunk):x}\r\n".encode("ascii") + first_chunk + b"\r\n")
        handler.wfile.flush()
        started.set()
        if not release.wait(timeout=5.0):
            release_timed_out.set()
            handler.close_connection = True
            return
        try:
            second = b'data: {"delta":"second"}\n\n'
            handler.wfile.write(f"{len(second):x}\r\n".encode("ascii") + second + b"\r\n")
            handler.wfile.write(b"0\r\n\r\n")
            handler.wfile.flush()
        except OSError:
            pass
        handler.close_connection = True

    upstream.responder = _responder
    try:
        server, proxy_port, _tokens_file, stats_dir = _start_single_attempt_audit_proxy(
            tmp_path, upstream, "disconnect"
        )
        try:
            body = b'{"model":"m","stream":true}'
            request = (
                "POST /v1/chat/completions HTTP/1.1\r\n"
                "Host: ci-vllm-proxy\r\n"
                f"Authorization: Bearer {TOKEN_A}\r\n"
                "X-Request-Id: disconnect\r\n"
                "Content-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\n"
                "Connection: keep-alive\r\n\r\n"
            ).encode("ascii") + body
            client_sock = socket.create_connection(("127.0.0.1", proxy_port), timeout=10.0)
            client_sock.sendall(request)
            partial = b""
            while first_chunk not in partial:
                data = client_sock.recv(4096)
                if not data:
                    break
                partial += data
            assert first_chunk in partial
            assert started.wait(timeout=10.0)
            client_sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            client_sock.close()
            release.set()
            assert not release_timed_out.is_set()
            observed = _wait_for_attempt(
                stats_dir,
                "tid-a-0001",
                lambda att: att["client_disconnect"] == 1,
                timeout=10.0,
            )
            assert observed is not None
            attempt = _finalize_single_attempt(server, stats_dir)
            assert attempt["client_disconnect"] == 1
            assert attempt["inference_completed"] == 0
            assert attempt["inference_requests_provisional"] == 1
            assert attempt["upstream_error"] == 0
        finally:
            release.set()
            _stop_proxy(server)
    finally:
        upstream.close()


def test_read_proxy_stats_accepts_missing_and_invalid_optional_attempt_fields(
    tmp_path: Path,
) -> None:
    stats_path = tmp_path / "stats.json"
    attempts = {
        "tid-valid": _optional_stats_attempt(
            "tid-valid",
            optional={"keyless_models_rejected": 1, "inference_completed": 3},
        ),
        "tid-missing": _optional_stats_attempt("tid-missing"),
        "tid-wrong-types": _optional_stats_attempt(
            "tid-wrong-types",
            optional={"keyless_models_rejected": True, "inference_completed": "many"},
        ),
        "tid-negative": _optional_stats_attempt(
            "tid-negative",
            optional={"keyless_models_rejected": -1, "inference_completed": -2},
        ),
        "tid-null": _optional_stats_attempt(
            "tid-null",
            optional={"keyless_models_rejected": None, "inference_completed": None},
        ),
    }
    _write_text_atomic(stats_path, json.dumps(_optional_stats_payload(attempts)))
    assert vllm_proxy.read_proxy_stats(stats_path) is not None
    for token_id in attempts:
        assert vllm_proxy.read_proxy_stats(stats_path, token_id=token_id) is not None


def test_restart_preserves_finalized_optional_counters_and_omits_unknown(
    tmp_path: Path,
) -> None:
    upstream = MockUpstream()
    try:
        tokens_file = tmp_path / "ctrl" / "tokens.json"
        stats_dir = tmp_path / "stats"
        tokens_file.parent.mkdir(parents=True, exist_ok=True)
        vllm_proxy.ensure_proxy_stats_dir(stats_dir)
        _write_tokens_atomic(
            tokens_file,
            _table_payload(
                2,
                {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")},
            ),
        )
        attempts = {
            "tid-old-valid": _optional_stats_attempt(
                "tid-old-valid",
                optional={"keyless_models_rejected": 1, "inference_completed": 3},
            ),
            "tid-old-missing": _optional_stats_attempt("tid-old-missing"),
            "tid-old-invalid": _optional_stats_attempt(
                "tid-old-invalid",
                optional={"keyless_models_rejected": True, "inference_completed": -1},
            ),
        }
        previous_stats = _optional_stats_payload(attempts)
        previous_stats["loaded_generation"] = 1
        previous_stats["finalized_generation"] = 1
        _write_text_atomic(stats_dir / "stats.json", json.dumps(previous_stats))
        os.chmod(stats_dir / "stats.json", 0o600)

        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            table_poll_seconds=0.02,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        server, proxy_port = _start_proxy(upstream_cfg, audit=audit)
        try:
            assert _send(proxy_port, token=TOKEN_A, method="GET", path="/v1/models")[0] == 200
            current = _wait_for_attempt(
                stats_dir,
                "tid-a-0001",
                lambda att: att["allowed_requests"] == 1,
            )
            assert current is not None
            server.audit.finalize_for_shutdown(timeout=0.5)
            raw = _read_raw_stats(stats_dir)
            assert raw is not None
            old_valid = raw["attempts"]["tid-old-valid"]
            assert old_valid["keyless_models_rejected"] == 1
            assert old_valid["inference_completed"] == 3
            for name in ("tid-old-missing", "tid-old-invalid"):
                old = raw["attempts"][name]
                assert "keyless_models_rejected" not in old
                assert "inference_completed" not in old
            current_attempt = raw["attempts"]["tid-a-0001"]
            assert current_attempt["keyless_models_rejected"] == 0
            assert current_attempt["inference_completed"] == 0
            data = vllm_proxy.read_proxy_stats(stats_dir / "stats.json", expected_generation=2)
            assert data is not None
            assert data["attempts"]["tid-old-valid"]["keyless_models_rejected"] == 1
            assert data["attempts"]["tid-old-valid"]["inference_completed"] == 3
        finally:
            _stop_proxy(server)
    finally:
        upstream.close()


def test_restart_keeps_unfinalized_attempt_unfinalized_and_drops_optional_counters(
    tmp_path: Path,
) -> None:
    upstream = MockUpstream()
    try:
        tokens_file = tmp_path / "ctrl" / "tokens.json"
        stats_dir = tmp_path / "stats"
        tokens_file.parent.mkdir(parents=True, exist_ok=True)
        vllm_proxy.ensure_proxy_stats_dir(stats_dir)
        _write_tokens_atomic(
            tokens_file,
            _table_payload(
                2,
                {TOKEN_A: _entry("tid-a-0001", "job-a-0001", 1, "127.0.0.1")},
            ),
        )
        previous_attempt = _optional_stats_attempt(
            "tid-a-0001",
            finalized=False,
            optional={"keyless_models_rejected": 1, "inference_completed": 2},
        )
        previous_attempt["job_id"] = "job-a-0001"
        previous_stats = _optional_stats_payload({"tid-a-0001": previous_attempt})
        previous_stats["loaded_generation"] = 1
        _write_text_atomic(stats_dir / "stats.json", json.dumps(previous_stats))
        os.chmod(stats_dir / "stats.json", 0o600)

        upstream_cfg = vllm_proxy.parse_upstream_url(
            f"http://127.0.0.1:{upstream.port}/v1",
            api_key=REAL_API_KEY,
            allow_local_http=True,
        )
        audit = vllm_proxy.ProxyAuditConfig(
            tokens_file=tokens_file,
            stats_dir=stats_dir,
            table_poll_seconds=0.02,
            approved_upstream_addrs=[f"127.0.0.1:{upstream.port}"],
        )
        server, _proxy_port = _start_proxy(upstream_cfg, audit=audit)
        try:
            server.audit.finalize_for_shutdown(timeout=0.2)
            raw = _read_raw_stats(stats_dir)
            assert raw is not None
            attempt = raw["attempts"]["tid-a-0001"]
            assert attempt["finalized"] is False
            assert attempt["finalized_generation"] is None
            assert attempt["inference_requests"] is None
            assert "keyless_models_rejected" not in attempt
            assert "inference_completed" not in attempt
            assert vllm_proxy.read_proxy_stats(stats_dir / "stats.json") is None
            assert (
                vllm_proxy.read_proxy_stats(stats_dir / "stats.json", token_id="tid-a-0001") is None
            )
        finally:
            _stop_proxy(server)
    finally:
        upstream.close()
