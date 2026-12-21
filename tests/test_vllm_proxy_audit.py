"""Token-control plane and structured audit tests for ``vllm_proxy`` (Issue #52, Phase 2a)."""

from __future__ import annotations

import http.client
import json
import os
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

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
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
            approved_upstream_addrs=[
                f"127.0.0.1:{vllm_upstream.port}",
                f"127.0.0.1:{kev_upstream.port}",
            ],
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
                    data.get("attempts", {}).get("tid-a-0001", {}).get("rejected_403") == 1
                    and data.get("attempts", {}).get("tid-a-0001", {}).get("finalized") is False
                ),
            )
            assert raw_stats is not None
            attempt = raw_stats["attempts"]["tid-a-0001"]
            assert attempt["rejected_403"] == 1
            assert attempt["finalized"] is False

            server.audit.finalize_for_shutdown(timeout=0.5)
            data = vllm_proxy.read_proxy_stats(
                stats_dir / "stats.json", token_id="tid-a-0001", expected_generation=2
            )
            assert data is not None
            attempt = data["attempts"]["tid-a-0001"]
            assert attempt["finalized"] is True
            assert attempt["finalized_generation"] == 2
            assert attempt["inference_requests"] == 1
            assert attempt["rejected_403"] == 1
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

            in_grace = _read_raw_stats(stats_dir)
            assert in_grace is not None
            assert in_grace["attempts"]["tid-a-0001"]["rejected_403"] == 1
            assert in_grace["attempts"]["tid-a-0001"]["finalized"] is False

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
            assert attempt["rejected_403"] == 1
            assert attempt["allowed_requests"] == 1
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
            assert attempt_final["rejected_403"] == 1
            assert final_raw["unattributed"]["rejected_403"] == 1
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
            proc.send_signal(subprocess.signal.SIGTERM)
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
