#!/usr/bin/env python3
"""Single-endpoint HTTP/1.1 + SSE reverse-proxy sidecar and Docker network isolation helpers.

This module has two roles and intentionally uses ONLY the Python standard library
so it can be bind-mounted read-only (``:ro``) directly into a lightweight native
``python:3.12-slim`` Docker container with zero pip installs:

1. **In-container reverse-proxy server (``python3 -B -u /app/vllm_proxy.py``)**:
   - Listens on an ``--internal`` Docker network (``http://<proxy_alias>:8080``)
     while holding external egress on Docker's ``bridge`` network.
   - Enforces a strict single-origin upstream allowlist (``COMMANDINFER_BASE_URL`` /
     ``VLLM_PROXY_UPSTREAM_URL``) and an exact method+path allowlist:
     ``GET /v1/models``, ``POST /v1/chat/completions``, ``POST /v1/responses``.
   - Rejects ``CONNECT``, absolute-URL requests, foreign ``Host`` headers, path
     traversal / dot segments (``..``, ``%2e``, ``\\``), query strings, and all
     other methods/paths with HTTP ``403``.
   - Never follows upstream HTTP ``3xx`` redirects (rejects with ``502`` and
     strips ``Location``).
   - Never echoes upstream hostnames, URLs, or API keys in error responses.
   - Unconditionally injects ``Authorization: Bearer <COMMANDINFER_API_KEY>``
     (read from env inherited via ``docker create -e COMMANDINFER_API_KEY``)
     and explicit Cloudflare-friendly ``User-Agent`` + upstream ``Host``.
   - Speaks ``HTTP/1.1`` with ``TCP_NODELAY`` and low-latency chunked SSE
     (``text/event-stream``) streaming via ``HTTPResponse.read1()`` + immediate
     ``flush()``, tearing down the upstream socket cleanly on client disconnect.

2. **Host-side Docker isolation orchestration helpers**:
   - Create and tear down ``--internal`` Docker networks + hardened proxy sidecars
     (``--cap-drop=ALL``, ``--read-only``, ``--memory 256m``) with deterministic
     container-before-network cleanup.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import queue
import re
import secrets
import signal
import socket
import ssl
import subprocess
import sys
import threading
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

DEFAULT_PROXY_IMAGE = "python:3.12-slim"
DEFAULT_PROXY_PORT = 8080
DEFAULT_PROXY_ALIAS = "ci-vllm-proxy"
DEFAULT_PROXY_MEMORY = "256m"
DEFAULT_UPSTREAM_TIMEOUT = 660.0
DEFAULT_MAX_REQUEST_BODY_BYTES = 64 * 1024 * 1024  # 64 MiB
PROXY_PLACEHOLDER_API_KEY = "commandinfer-proxy-local"
# The container runs this file on its own, so the default carries no version. The
# host-side helpers resolve ``CommandInfer/<version>`` (see ``resolve_host_user_agent``)
# and pass it in through ``VLLM_PROXY_USER_AGENT``.
DEFAULT_USER_AGENT = "CommandInfer"

MANAGED_BY_LABEL = "managed_by=commandinfer"
DOCKER_MODE_LABEL = "commandinfer.mode=swebench"
DOCKER_ROLE_PROXY_LABEL = "commandinfer.role=vllm-proxy"
DOCKER_BATCH_LABEL = "commandinfer.batch_id"

ALLOWED_ROUTES: frozenset[tuple[str, str]] = frozenset(
    {
        ("GET", "/v1/models"),
        ("POST", "/v1/chat/completions"),
        ("POST", "/v1/responses"),
    }
)

KEV_STATIC_ROUTES: frozenset[tuple[str, str]] = frozenset(
    {
        ("GET", "/v1/kev/health"),
        ("GET", "/v1/kev/metrics"),
        ("POST", "/v1/kev/score_spans"),
        ("POST", "/v1/kev/guard"),
    }
)
_KEV_SESSION_EVENTS_RE = re.compile(r"^/v1/kev/sessions/[A-Za-z0-9._-]{1,128}/events$")
_KEV_SESSION_DELETE_RE = re.compile(r"^/v1/kev/sessions/[A-Za-z0-9._-]{1,128}$")
DEFAULT_KEV_UPSTREAM_TIMEOUT = 3.0
DEFAULT_KEV_CONNECT_TIMEOUT = 0.35
DEFAULT_KEV_CONNECT_RETRIES = 1
DEFAULT_KEV_POOL_SIZE = 16


def is_kev_route(method: str, raw_path: str) -> bool:
    """Return True if `(method, raw_path)` matches an allowlisted `/v1/kev/*` Fast Signal Lane route."""
    m = method.upper()
    if (m, raw_path) in KEV_STATIC_ROUTES:
        return True
    if m == "POST" and _KEV_SESSION_EVENTS_RE.match(raw_path):
        return True
    if m == "DELETE" and _KEV_SESSION_DELETE_RE.match(raw_path):
        return True
    return False


LOCAL_UPSTREAM_HOSTS: frozenset[str] = frozenset(
    {
        "host.docker.internal",
        "127.0.0.1",
        "localhost",
        "::1",
    }
)

_HOP_BY_HOP_HEADERS: frozenset[str] = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
    }
)

_SAFE_FORWARD_REQUEST_HEADERS: frozenset[str] = frozenset(
    {
        "accept",
        "accept-encoding",
        "content-type",
        "openai-beta",
        "openai-organization",
        "openai-project",
        "x-request-id",
    }
)

_FORBIDDEN_PATH_TOKENS: tuple[str, ...] = (
    "..",
    "%2e",
    "\\",
    "%5c",
    "%2f",
    "%00",
    "?",
    "#",
)


@dataclass(frozen=True)
class UpstreamConfig:
    """Validated single-origin upstream target for the vLLM reverse proxy."""

    scheme: str
    host: str
    port: int
    base_prefix: str  # e.g. "" or "/api" (never ends with "/" or "/v1")
    host_header: str
    api_key: str
    user_agent: str = DEFAULT_USER_AGENT
    timeout: float = DEFAULT_UPSTREAM_TIMEOUT
    max_body_bytes: int = DEFAULT_MAX_REQUEST_BODY_BYTES


def _reject_control_characters(raw_url: str) -> None:
    if any(ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F for ch in raw_url):
        raise ValueError("Upstream URL contains control characters")


def _parsed_port(parsed: Any) -> int | None:
    try:
        return parsed.port
    except ValueError:
        raise ValueError("Invalid upstream port") from None


def parse_upstream_url(
    raw_url: str,
    *,
    api_key: str = "",
    user_agent: str = DEFAULT_USER_AGENT,
    timeout: float = DEFAULT_UPSTREAM_TIMEOUT,
    allow_local_http: bool = False,
    max_body_bytes: int = DEFAULT_MAX_REQUEST_BODY_BYTES,
) -> UpstreamConfig:
    """Parse and strictly validate a single-origin upstream OpenAI/vLLM URL."""
    _reject_control_characters(raw_url)
    url = raw_url.strip()
    if not url:
        raise ValueError("Upstream URL must not be empty")

    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("Upstream URL is missing a valid hostname")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Upstream URL must not embed credentials")
    if parsed.query or parsed.fragment:
        raise ValueError("Upstream URL must not include query parameters or fragments")

    if scheme == "https":
        default_port = 443
    elif scheme == "http":
        if not allow_local_http or host not in LOCAL_UPSTREAM_HOSTS:
            raise ValueError(
                "HTTP upstream is disallowed unless allow_local_http is enabled "
                "for host.docker.internal / loopback testing"
            )
        default_port = 80
    else:
        raise ValueError(f"Unsupported upstream scheme {scheme!r}; only 'https' is allowed")

    parsed_port = _parsed_port(parsed)
    port = parsed_port if parsed_port is not None else default_port
    if port <= 0 or port > 65535:
        raise ValueError("Invalid upstream port")

    # Normalize path prefix so allowlisted `/v1/...` paths map cleanly without `/v1/v1/...`.
    raw_path = parsed.path.rstrip("/")
    if raw_path.endswith("/v1"):
        base_prefix = raw_path[:-3].rstrip("/")
    else:
        base_prefix = raw_path
    if base_prefix and not base_prefix.startswith("/"):
        base_prefix = "/" + base_prefix

    host_fmt = f"[{host}]" if ":" in host else host
    host_header = host_fmt if port == default_port else f"{host_fmt}:{port}"

    return UpstreamConfig(
        scheme=scheme,
        host=host,
        port=port,
        base_prefix=base_prefix,
        host_header=host_header,
        api_key=api_key,
        user_agent=user_agent or DEFAULT_USER_AGENT,
        timeout=float(timeout),
        max_body_bytes=int(max_body_bytes),
    )


def rewrite_upstream_for_container(
    raw_url: str,
    *,
    allow_local_upstream: bool = False,
) -> tuple[str, bool]:
    """Prepare an upstream URL for use inside the proxy sidecar container.

    Inside a container, ``127.0.0.1`` / ``localhost`` refers to the container
    itself. When ``allow_local_upstream`` is explicitly enabled for GPU-free
    loopback E2E tests, rewrite loopback hosts to ``host.docker.internal`` and
    indicate whether ``--add-host=host.docker.internal:host-gateway`` is needed.
    """
    _reject_control_characters(raw_url)
    stripped = raw_url.strip()
    parsed = urlsplit(stripped)
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError("Upstream URL must not embed credentials")
    if parsed.query or parsed.fragment or "?" in stripped or "#" in stripped:
        raise ValueError("Upstream URL must not include query parameters or fragments")
    parsed_port = _parsed_port(parsed)
    if parsed_port is not None and (parsed_port <= 0 or parsed_port > 65535):
        raise ValueError("Invalid upstream port")
    host = (parsed.hostname or "").strip().lower()
    if host == "host.docker.internal":
        return stripped, True
    if allow_local_upstream and host in {"127.0.0.1", "localhost", "::1"}:
        port_part = f":{parsed_port}" if parsed_port is not None else ""
        path_part = parsed.path or ""
        rewritten = f"{parsed.scheme}://host.docker.internal{port_part}{path_part}"
        return rewritten, True
    return stripped, False


def _extract_host_header_hostname(raw_host: str) -> str | None:
    """Parse hostname from an HTTP/1.1 Host header, returning None if malformed."""
    val = raw_host.strip()
    if not val:
        return None
    if any(ch.isspace() or ch in "@/\\" or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in val):
        return None

    if val.startswith("["):
        end = val.find("]")
        if end <= 1:
            return None
        host = val[1:end].lower()
        rest = val[end + 1 :]
        if rest:
            if not rest.startswith(":") or not rest[1:].isdigit():
                return None
        return host

    if ":" in val:
        host, port_str = val.rsplit(":", 1)
        if not host or not port_str.isdigit():
            return None
        return host.lower()
    return val.lower()


def validate_inbound_request(
    *,
    method: str,
    raw_path: str,
    host_headers: list[str],
    allowed_hosts: frozenset[str],
    allow_kev_routes: bool = False,
) -> tuple[bool, str]:
    """Validate method, raw request target, and Host header against strict allowlists.

    Returns ``(ok, reason)``; any rejection MUST produce HTTP 403.
    """
    if len(host_headers) != 1:
        return False, "missing_or_multiple_host_header"

    hostname = _extract_host_header_hostname(host_headers[0])
    if hostname is None or hostname not in allowed_hosts:
        return False, "foreign_host_header"

    if not raw_path or not raw_path.startswith("/") or raw_path.startswith("//"):
        return False, "non_origin_request_target"

    if any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in raw_path):
        return False, "invalid_path_character"

    lowered = raw_path.lower()
    for token in _FORBIDDEN_PATH_TOKENS:
        if token in lowered:
            return False, "disallowed_path_token"

    if (method.upper(), raw_path) in ALLOWED_ROUTES:
        return True, "ok"
    if allow_kev_routes and is_kev_route(method, raw_path):
        return True, "ok_kev"
    return False, "route_not_allowlisted"


class _VLLMProxyServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        *,
        upstream: UpstreamConfig,
        allowed_hosts: frozenset[str],
        ssl_context: ssl.SSLContext | None = None,
        kev_upstream: UpstreamConfig | None = None,
    ) -> None:
        self.upstream = upstream
        self.kev_upstream = kev_upstream
        self.allowed_hosts = allowed_hosts
        self.ssl_context = ssl_context or ssl.create_default_context()
        self.kev_pool: queue.LifoQueue[http.client.HTTPConnection] = queue.LifoQueue(
            maxsize=DEFAULT_KEV_POOL_SIZE
        )
        super().__init__(server_address, handler_cls)

    def acquire_kev_conn(self) -> http.client.HTTPConnection | None:
        try:
            return self.kev_pool.get_nowait()
        except queue.Empty:
            return None

    def release_kev_conn(self, conn: http.client.HTTPConnection) -> None:
        try:
            self.kev_pool.put_nowait(conn)
        except queue.Full:
            try:
                conn.close()
            except Exception:
                pass

    def server_close(self) -> None:
        while True:
            conn = self.acquire_kev_conn()
            if conn is None:
                break
            try:
                conn.close()
            except Exception:
                pass
        super().server_close()


class VLLMProxyRequestHandler(BaseHTTPRequestHandler):
    """Strict single-endpoint HTTP/1.1 + SSE reverse-proxy request handler."""

    protocol_version = "HTTP/1.1"
    server: _VLLMProxyServer  # type: ignore[assignment]

    def setup(self) -> None:
        super().setup()
        try:
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass

    def log_message(self, format: str, *args: Any) -> None:
        # Keep logging minimal and guaranteed secret-free on stderr.
        msg = format % args if args else format
        sys.stderr.write(f"[vllm_proxy] {msg}\n")
        sys.stderr.flush()

    def _send_json_error(self, status: int, message: str) -> None:
        payload = json.dumps({"error": message}).encode("utf-8")
        self.close_connection = True
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)
            self.wfile.flush()
        except OSError:
            pass

    def _reject_forbidden(self) -> None:
        self.log_message("REJECT 403 method=%s path=%s", self.command, self.path)
        self._send_json_error(403, "forbidden")

    def do_GET(self) -> None:
        self._handle_proxy_request()

    def do_POST(self) -> None:
        self._handle_proxy_request()

    def do_CONNECT(self) -> None:
        self._reject_forbidden()

    def do_HEAD(self) -> None:
        self._reject_forbidden()

    def do_PUT(self) -> None:
        self._reject_forbidden()

    def do_DELETE(self) -> None:
        if self.server.kev_upstream is not None:
            self._handle_proxy_request()
        else:
            self._reject_forbidden()

    def do_PATCH(self) -> None:
        self._reject_forbidden()

    def do_OPTIONS(self) -> None:
        self._reject_forbidden()

    def do_TRACE(self) -> None:
        self._reject_forbidden()

    def __getattr__(self, name: str) -> Any:
        # Reject any non-standard HTTP method (e.g., PROPFIND, MKCOL) with 403.
        if name.startswith("do_"):
            return self._reject_forbidden
        raise AttributeError(name)

    def _read_request_body(self) -> tuple[bytes | None, int | None, str | None]:
        """Read inbound request body supporting Content-Length and chunked transfer."""
        te = self.headers.get("Transfer-Encoding")
        cl_headers = self.headers.get_all("Content-Length") or []

        if te and cl_headers:
            return None, 400, "conflicting content-length and transfer-encoding"

        max_bytes = self.server.upstream.max_body_bytes

        if te:
            if te.strip().lower() != "chunked":
                return None, 400, "unsupported transfer-encoding"
            chunks: list[bytes] = []
            total = 0
            while True:
                line = self.rfile.readline(65536)
                if not line:
                    return None, 400, "truncated chunked request"
                size_str = line.split(b";", 1)[0].strip()
                try:
                    chunk_size = int(size_str, 16)
                except ValueError:
                    return None, 400, "invalid chunk size"
                if chunk_size < 0:
                    return None, 400, "invalid chunk size"
                if chunk_size == 0:
                    # Consume trailing headers + CRLF
                    while True:
                        trailer = self.rfile.readline(65536)
                        if not trailer or trailer in (b"\r\n", b"\n"):
                            break
                    break
                total += chunk_size
                if total > max_bytes:
                    return None, 413, "request body too large"
                data = self.rfile.read(chunk_size)
                if len(data) != chunk_size:
                    return None, 400, "truncated chunk body"
                crlf = self.rfile.read(2)
                if crlf not in (b"\r\n", b"\n"):
                    return None, 400, "malformed chunk terminator"
                chunks.append(data)
            return b"".join(chunks), None, None

        if not cl_headers:
            return b"", None, None
        if len(cl_headers) > 1:
            return None, 400, "duplicate content-length"
        try:
            length = int(cl_headers[0].strip())
        except ValueError:
            return None, 400, "invalid content-length"
        if length < 0:
            return None, 400, "invalid content-length"
        if length > max_bytes:
            return None, 413, "request body too large"
        if length == 0:
            return b"", None, None
        body = self.rfile.read(length)
        if len(body) != length:
            return None, 400, "truncated request body"
        return body, None, None

    def _open_upstream(
        self,
        cfg: UpstreamConfig | None = None,
        *,
        connect_timeout: float | None = None,
        connect_retries: int = 0,
    ) -> http.client.HTTPConnection:
        target = cfg if cfg is not None else self.server.upstream
        effective_connect_timeout = (
            min(float(connect_timeout), target.timeout)
            if connect_timeout is not None
            else target.timeout
        )
        attempts = max(1, int(connect_retries) + 1)
        last_exc: Exception | None = None
        for attempt in range(attempts):
            if target.scheme == "https":
                conn: http.client.HTTPConnection = http.client.HTTPSConnection(
                    target.host,
                    target.port,
                    timeout=effective_connect_timeout,
                    context=self.server.ssl_context,
                )
            else:
                conn = http.client.HTTPConnection(
                    target.host,
                    target.port,
                    timeout=effective_connect_timeout,
                )
            try:
                conn.connect()
                if conn.sock is not None:
                    try:
                        conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    except OSError:
                        pass
                    try:
                        conn.sock.settimeout(target.timeout)
                    except OSError:
                        pass
                conn.timeout = target.timeout
                return conn
            except (TimeoutError, OSError) as exc:
                last_exc = exc
                try:
                    conn.close()
                except Exception:
                    pass
                if attempt + 1 >= attempts:
                    raise
        assert last_exc is not None
        raise last_exc

    def _handle_proxy_request(self) -> None:
        self.close_connection = True
        host_headers = self.headers.get_all("Host") or []
        allow_kev = self.server.kev_upstream is not None
        ok, reason = validate_inbound_request(
            method=self.command,
            raw_path=self.path,
            host_headers=host_headers,
            allowed_hosts=self.server.allowed_hosts,
            allow_kev_routes=allow_kev,
        )
        if not ok:
            self.log_message(
                "REJECT 403 reason=%s method=%s path=%s",
                reason,
                self.command,
                self.path,
            )
            self._send_json_error(403, "forbidden")
            return

        body, err_status, err_msg = self._read_request_body()
        if err_status is not None or body is None:
            self._send_json_error(err_status or 400, err_msg or "bad request")
            return

        is_kev = reason == "ok_kev" and self.server.kev_upstream is not None
        cfg = self.server.kev_upstream if is_kev else self.server.upstream
        assert cfg is not None
        upstream_path = f"{cfg.base_prefix}{self.path}"

        # Build sanitized upstream headers: never forward inbound Authorization or Proxy-*
        out_headers: dict[str, str] = {
            "Host": cfg.host_header,
            "User-Agent": cfg.user_agent,
            "Connection": "keep-alive" if is_kev else "close",
        }
        for key, value in self.headers.items():
            lower_key = key.lower()
            if lower_key in _SAFE_FORWARD_REQUEST_HEADERS:
                out_headers[key] = value
        if body or self.command == "POST":
            out_headers["Content-Length"] = str(len(body))
        if cfg.api_key and not is_kev:
            out_headers["Authorization"] = f"Bearer {cfg.api_key}"

        conn: http.client.HTTPConnection | None = None
        headers_sent = False
        reused = False
        return_to_pool = False
        phase = "connect"
        started = time.monotonic()
        req_body = body if (body or self.command == "POST") else None

        try:
            resp: http.client.HTTPResponse | None = None
            if is_kev:
                pooled = self.server.acquire_kev_conn()
                if pooled is not None:
                    conn = pooled
                    reused = True
                    try:
                        phase = "request"
                        conn.request(
                            self.command,
                            upstream_path,
                            body=req_body,
                            headers=out_headers,
                        )
                        phase = "response"
                        resp = conn.getresponse()
                    except (
                        http.client.RemoteDisconnected,
                        http.client.BadStatusLine,
                        http.client.CannotSendRequest,
                        BrokenPipeError,
                        ConnectionResetError,
                    ):
                        # Stale idle keep-alive socket closed by upstream: discard and reconnect once.
                        try:
                            conn.close()
                        except Exception:
                            pass
                        conn = None
                        reused = False
                        resp = None

            if resp is None:
                phase = "connect"
                if is_kev:
                    conn = self._open_upstream(
                        cfg,
                        connect_timeout=DEFAULT_KEV_CONNECT_TIMEOUT,
                        connect_retries=DEFAULT_KEV_CONNECT_RETRIES,
                    )
                else:
                    conn = self._open_upstream(cfg)
                phase = "request"
                conn.request(
                    self.command,
                    upstream_path,
                    body=req_body,
                    headers=out_headers,
                )
                phase = "response"
                resp = conn.getresponse()

            # Never follow redirects and never leak upstream Location / hostname.
            if 300 <= resp.status < 400:
                self.log_message(
                    "REJECT_REDIRECT upstream_status=%d method=%s path=%s",
                    resp.status,
                    self.command,
                    self.path,
                )
                self._send_json_error(502, "upstream redirect rejected")
                return

            content_type = resp.getheader("Content-Type") or ""
            content_length_raw = resp.getheader("Content-Length")
            is_sse = "text/event-stream" in content_type.lower()
            use_chunked = is_sse or resp.chunked or (content_length_raw is None)

            self.send_response(resp.status, resp.reason)
            for hdr_name, hdr_val in resp.getheaders():
                low = hdr_name.lower()
                if low in _HOP_BY_HOP_HEADERS or low == "location":
                    continue
                if use_chunked and low == "content-length":
                    continue
                self.send_header(hdr_name, hdr_val)

            if use_chunked:
                self.send_header("Transfer-Encoding", "chunked")
                if is_sse and resp.getheader("Cache-Control") is None:
                    self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            headers_sent = True
            phase = "stream"

            if use_chunked:
                while True:
                    chunk = resp.read1(4096)
                    if not chunk:
                        break
                    self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii"))
                    self.wfile.write(chunk)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            else:
                while True:
                    chunk = resp.read1(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()

            if (
                is_kev
                and not resp.will_close
                and resp.isclosed()
                and (resp.getheader("Connection") or "").strip().lower() != "close"
            ):
                return_to_pool = True

            elapsed_ms = int((time.monotonic() - started) * 1000)
            self.log_message(
                "OK %d method=%s path=%s sse=%s ms=%d",
                resp.status,
                self.command,
                self.path,
                str(is_sse).lower(),
                elapsed_ms,
            )
        except (BrokenPipeError, ConnectionResetError):
            if headers_sent:
                self.log_message("CLIENT_DISCONNECT method=%s path=%s", self.command, self.path)
            else:
                elapsed_ms = int((time.monotonic() - started) * 1000)
                self.log_message(
                    "UPSTREAM_ERROR phase=%s ms=%d reused=%s method=%s path=%s",
                    phase,
                    elapsed_ms,
                    str(reused).lower(),
                    self.command,
                    self.path,
                )
                self._send_json_error(502, "upstream unavailable")
        except TimeoutError:
            elapsed_ms = int((time.monotonic() - started) * 1000)
            self.log_message(
                "UPSTREAM_TIMEOUT phase=%s ms=%d reused=%s method=%s path=%s",
                phase,
                elapsed_ms,
                str(reused).lower(),
                self.command,
                self.path,
            )
            if not headers_sent:
                self._send_json_error(504, "upstream timeout")
        except (http.client.HTTPException, OSError, ssl.SSLError):
            elapsed_ms = int((time.monotonic() - started) * 1000)
            self.log_message(
                "UPSTREAM_ERROR phase=%s ms=%d reused=%s method=%s path=%s",
                phase,
                elapsed_ms,
                str(reused).lower(),
                self.command,
                self.path,
            )
            if not headers_sent:
                self._send_json_error(502, "upstream unavailable")
        finally:
            if conn is not None:
                if return_to_pool:
                    self.server.release_kev_conn(conn)
                else:
                    try:
                        conn.close()
                    except Exception:
                        pass


def create_proxy_server(
    *,
    listen_host: str = "0.0.0.0",
    listen_port: int = DEFAULT_PROXY_PORT,
    upstream: UpstreamConfig,
    allowed_hosts: Iterable[str] | None = None,
    ssl_context: ssl.SSLContext | None = None,
    kev_upstream: UpstreamConfig | None = None,
) -> _VLLMProxyServer:
    """Create a configured ThreadingHTTPServer for the single-endpoint vLLM proxy."""
    hosts = {h.strip().lower() for h in (allowed_hosts or ()) if h and h.strip()}
    hosts.update({"localhost", "127.0.0.1", "::1"})
    return _VLLMProxyServer(
        (listen_host, int(listen_port)),
        VLLMProxyRequestHandler,
        upstream=upstream,
        allowed_hosts=frozenset(hosts),
        ssl_context=ssl_context,
        kev_upstream=kev_upstream,
    )


# ---------------------------------------------------------------------------
# Host-side Docker internal network & proxy sidecar orchestration helpers
# ---------------------------------------------------------------------------


@dataclass
class IsolatedProxyHandle:
    """Live handle for an isolated ``--internal`` Docker network + proxy sidecar."""

    network_name: str
    container_name: str
    proxy_alias: str
    proxy_url: str
    docker_bin: str = "docker"
    log_proc: subprocess.Popen[Any] | None = None
    log_file: Any = None


def _sanitize_docker_token(raw: str, max_len: int = 32) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "-", raw).strip(".-").lower()
    if not sanitized:
        sanitized = "ci"
    return sanitized[:max_len].rstrip(".-") or "ci"


def build_isolated_network_name(tag: str, *, unique_suffix: str | None = None) -> str:
    """Build a unique Docker ``--internal`` network name."""
    suffix = unique_suffix or secrets.token_hex(4)
    body = _sanitize_docker_token(tag, max_len=max(1, 46 - len(suffix)))
    return f"ci-net-{body}-{suffix}"


def build_proxy_container_name(tag: str, *, unique_suffix: str | None = None) -> str:
    """Build a unique Docker container name for the vLLM proxy sidecar."""
    suffix = unique_suffix or secrets.token_hex(4)
    body = _sanitize_docker_token(tag, max_len=max(1, 44 - len(suffix)))
    return f"ci-proxy-{body}-{suffix}"


def resolve_host_user_agent() -> str:
    """Return ``CommandInfer/<version>`` from the installed distribution, else ``CommandInfer``.

    Standard library only: this module must stay runnable as a single file in the
    proxy container, where the ``commandinfer`` distribution is not installed.
    """
    from importlib.metadata import PackageNotFoundError, version

    try:
        return f"{DEFAULT_USER_AGENT}/{version('commandinfer')}"
    except PackageNotFoundError:
        return DEFAULT_USER_AGENT


def build_proxy_docker_create_cmd(
    *,
    docker_bin: str = "docker",
    container_name: str,
    proxy_image: str = DEFAULT_PROXY_IMAGE,
    proxy_script_path: Path | None = None,
    upstream_url: str,
    proxy_alias: str = DEFAULT_PROXY_ALIAS,
    listen_port: int = DEFAULT_PROXY_PORT,
    batch_id: str | None = None,
    has_api_key: bool = True,
    user_agent: str | None = None,
    allow_local_upstream: bool = False,
    add_host_gateway: bool = False,
    memory_limit: str = DEFAULT_PROXY_MEMORY,
    kev_upstream_url: str | None = None,
) -> list[str]:
    """Build hardened ``docker create`` argv for the vLLM reverse-proxy sidecar.

    The real ``COMMANDINFER_API_KEY`` is NEVER placed in argv: it is passed via
    value-less ``-e COMMANDINFER_API_KEY`` so Docker inherits it from the
    subprocess environment. Without ``user_agent`` the host's
    ``resolve_host_user_agent()`` is passed to the container.
    """
    if not user_agent:
        user_agent = resolve_host_user_agent()
    script_path = (proxy_script_path or Path(__file__)).resolve()
    allowed_hosts = f"{proxy_alias},localhost,127.0.0.1"

    cmd: list[str] = [
        docker_bin,
        "create",
        "--name",
        container_name,
        "--network",
        "bridge",
        "--label",
        MANAGED_BY_LABEL,
        "--label",
        DOCKER_MODE_LABEL,
        "--label",
        DOCKER_ROLE_PROXY_LABEL,
    ]
    if batch_id:
        cmd.extend(["--label", f"{DOCKER_BATCH_LABEL}={batch_id}"])

    cmd.extend(
        [
            "--cap-drop=ALL",
            "--read-only",
            "--security-opt",
            "no-new-privileges:true",
            "--memory",
            memory_limit,
        ]
    )
    if add_host_gateway:
        cmd.extend(["--add-host", "host.docker.internal:host-gateway"])

    cmd.extend(
        [
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "PYTHONUNBUFFERED=1",
            "-e",
            f"VLLM_PROXY_UPSTREAM_URL={upstream_url}",
            "-e",
            "VLLM_PROXY_LISTEN_HOST=0.0.0.0",
            "-e",
            f"VLLM_PROXY_LISTEN_PORT={int(listen_port)}",
            "-e",
            f"VLLM_PROXY_ALLOWED_HOSTS={allowed_hosts}",
            "-e",
            f"VLLM_PROXY_USER_AGENT={user_agent}",
        ]
    )
    if allow_local_upstream:
        cmd.extend(["-e", "VLLM_PROXY_ALLOW_LOCAL_UPSTREAM=1"])
    if kev_upstream_url:
        cmd.extend(["-e", f"VLLM_PROXY_KEV_UPSTREAM_URL={kev_upstream_url}"])
    if has_api_key:
        # Value-less -e: inherited from subprocess env, never exposed in CLI argv / ps.
        cmd.extend(["-e", "COMMANDINFER_API_KEY"])

    cmd.extend(
        [
            "-v",
            f"{script_path}:/app/vllm_proxy.py:ro",
            proxy_image,
            "python3",
            "-B",
            "-u",
            "/app/vllm_proxy.py",
        ]
    )
    return cmd


def _wait_for_proxy_ready(
    container_name: str,
    *,
    listen_port: int = DEFAULT_PROXY_PORT,
    docker_bin: str = "docker",
    timeout: float = 30.0,
) -> None:
    """Wait until the sidecar container is running and accepting TCP connections."""
    deadline = time.monotonic() + float(timeout)
    probe_code = (
        "import socket; "
        f"s = socket.create_connection(('127.0.0.1', {int(listen_port)}), 1.0); "
        "s.close()"
    )
    last_err = ""
    while time.monotonic() < deadline:
        insp = subprocess.run(
            [docker_bin, "inspect", "-f", "{{.State.Running}}", container_name],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if insp.returncode == 0 and insp.stdout.strip().lower() == "false":
            logs = subprocess.run(
                [docker_bin, "logs", container_name],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            detail = (logs.stderr or logs.stdout or "").strip()
            raise RuntimeError(f"vLLM proxy sidecar {container_name} exited prematurely: {detail}")

        probe = subprocess.run(
            [docker_bin, "exec", container_name, "python3", "-B", "-c", probe_code],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if probe.returncode == 0:
            return
        last_err = (probe.stderr or probe.stdout or "").strip()
        time.sleep(0.15)

    raise TimeoutError(
        f"Timed out waiting {timeout:.1f}s for vLLM proxy sidecar {container_name} "
        f"to listen on port {listen_port}: {last_err}"
    )


def start_isolated_proxy(
    *,
    upstream_url: str,
    api_key: str = "",
    tag: str = "swebench",
    batch_id: str | None = None,
    proxy_image: str = DEFAULT_PROXY_IMAGE,
    proxy_alias: str = DEFAULT_PROXY_ALIAS,
    listen_port: int = DEFAULT_PROXY_PORT,
    user_agent: str | None = None,
    allow_local_upstream: bool = False,
    log_path: Path | None = None,
    ready_timeout: float = 30.0,
    docker_bin: str = "docker",
    host_env: Mapping[str, str] | None = None,
    kev_upstream_url: str | None = None,
) -> IsolatedProxyHandle:
    """Create an ``--internal`` Docker network and start the hardened vLLM proxy sidecar.

    Uses ``docker create --network bridge`` -> ``docker network connect --alias``
    -> ``docker start`` -> readiness probe so the sidecar bridges external vLLM
    egress and the internal-only task network. Cleans up deterministically on
    any startup error. Without ``user_agent`` the host's ``resolve_host_user_agent()``
    is used.
    """
    if not user_agent:
        user_agent = resolve_host_user_agent()
    # Validate the raw upstream URL before any container rewrite can drop
    # credentials, query strings, or fragments.
    parse_upstream_url(
        upstream_url,
        api_key=api_key,
        user_agent=user_agent,
        allow_local_http=allow_local_upstream,
    )
    container_upstream, uses_host_gateway = rewrite_upstream_for_container(
        upstream_url, allow_local_upstream=allow_local_upstream
    )
    # Re-validate the container-facing URL (e.g. host.docker.internal rewrite).
    parse_upstream_url(
        container_upstream,
        api_key=api_key,
        user_agent=user_agent,
        allow_local_http=allow_local_upstream,
    )

    container_kev_upstream: str | None = None
    if kev_upstream_url and kev_upstream_url.strip():
        container_kev_upstream, kev_uses_gw = rewrite_upstream_for_container(
            kev_upstream_url, allow_local_upstream=True
        )
        uses_host_gateway = uses_host_gateway or kev_uses_gw
        parse_upstream_url(
            container_kev_upstream,
            api_key="",
            user_agent=user_agent,
            timeout=DEFAULT_KEV_UPSTREAM_TIMEOUT,
            allow_local_http=True,
        )

    network_name = build_isolated_network_name(tag)
    container_name = build_proxy_container_name(tag)
    proxy_url = f"http://{proxy_alias}:{int(listen_port)}/v1"

    handle = IsolatedProxyHandle(
        network_name=network_name,
        container_name=container_name,
        proxy_alias=proxy_alias,
        proxy_url=proxy_url,
        docker_bin=docker_bin,
    )

    net_created = False
    container_created = False

    try:
        net_cmd = [
            docker_bin,
            "network",
            "create",
            "--internal",
            "--label",
            MANAGED_BY_LABEL,
            "--label",
            DOCKER_MODE_LABEL,
        ]
        if batch_id:
            net_cmd.extend(["--label", f"{DOCKER_BATCH_LABEL}={batch_id}"])
        net_cmd.append(network_name)

        net_res = subprocess.run(net_cmd, capture_output=True, text=True, timeout=30.0, check=False)
        if net_res.returncode != 0:
            raise RuntimeError(
                f"Failed to create internal Docker network {network_name}: "
                f"{net_res.stderr.strip() or net_res.stdout.strip()}"
            )
        net_created = True

        # Add host-gateway mapping on Linux Docker when routing to local loopback mock.
        add_host_gateway = uses_host_gateway and not sys.platform.startswith("darwin")

        create_cmd = build_proxy_docker_create_cmd(
            docker_bin=docker_bin,
            container_name=container_name,
            proxy_image=proxy_image,
            upstream_url=container_upstream,
            proxy_alias=proxy_alias,
            listen_port=listen_port,
            batch_id=batch_id,
            has_api_key=bool(api_key),
            user_agent=user_agent,
            allow_local_upstream=allow_local_upstream,
            add_host_gateway=add_host_gateway,
            kev_upstream_url=container_kev_upstream,
        )
        docker_env = dict(os.environ if host_env is None else host_env)
        if api_key:
            docker_env["COMMANDINFER_API_KEY"] = api_key
        else:
            docker_env.pop("COMMANDINFER_API_KEY", None)

        create_res = subprocess.run(
            create_cmd,
            env=docker_env,
            capture_output=True,
            text=True,
            timeout=60.0,
            check=False,
        )
        if create_res.returncode != 0:
            raise RuntimeError(
                f"Failed to create vLLM proxy sidecar {container_name} "
                f"(image={proxy_image}): {create_res.stderr.strip() or create_res.stdout.strip()}"
            )
        container_created = True

        conn_res = subprocess.run(
            [
                docker_bin,
                "network",
                "connect",
                "--alias",
                proxy_alias,
                network_name,
                container_name,
            ],
            capture_output=True,
            text=True,
            timeout=30.0,
            check=False,
        )
        if conn_res.returncode != 0:
            raise RuntimeError(
                f"Failed to attach sidecar {container_name} to {network_name}: "
                f"{conn_res.stderr.strip() or conn_res.stdout.strip()}"
            )

        start_res = subprocess.run(
            [docker_bin, "start", container_name],
            capture_output=True,
            text=True,
            timeout=30.0,
            check=False,
        )
        if start_res.returncode != 0:
            raise RuntimeError(
                f"Failed to start vLLM proxy sidecar {container_name}: "
                f"{start_res.stderr.strip() or start_res.stdout.strip()}"
            )

        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_file = log_path.open("wb")
            handle.log_file = log_file
            handle.log_proc = subprocess.Popen(
                [docker_bin, "logs", "-f", container_name],
                stdout=log_file,
                stderr=subprocess.STDOUT,
            )

        _wait_for_proxy_ready(
            container_name,
            listen_port=listen_port,
            docker_bin=docker_bin,
            timeout=ready_timeout,
        )
        return handle
    except BaseException:
        teardown_isolated_proxy(
            handle,
            remove_container=container_created,
            remove_network=net_created,
        )
        raise


def teardown_isolated_proxy(
    handle: IsolatedProxyHandle,
    *,
    remove_container: bool = True,
    remove_network: bool = True,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Tear down proxy sidecar container FIRST, then the ``--internal`` Docker network."""
    if handle.log_proc is not None:
        try:
            if handle.log_proc.poll() is None:
                handle.log_proc.terminate()
                try:
                    handle.log_proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    handle.log_proc.kill()
                    handle.log_proc.wait(timeout=2.0)
        except OSError:
            pass
        handle.log_proc = None

    if handle.log_file is not None:
        try:
            handle.log_file.close()
        except OSError:
            pass
        handle.log_file = None

    container_removed = True
    if remove_container:
        container_removed = False
        try:
            res = subprocess.run(
                [handle.docker_bin, "rm", "-f", handle.container_name],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            container_removed = res.returncode == 0 or "no such container" in res.stderr.lower()
        except (OSError, subprocess.SubprocessError):
            container_removed = False

    network_removed = True
    if remove_network:
        network_removed = False
        for _attempt in range(2):
            try:
                res = subprocess.run(
                    [handle.docker_bin, "network", "rm", handle.network_name],
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    check=False,
                )
                if res.returncode == 0 or "no such network" in res.stderr.lower():
                    network_removed = True
                    break
            except (OSError, subprocess.SubprocessError):
                break
            time.sleep(0.2)

    return {
        "container_name": handle.container_name,
        "network_name": handle.network_name,
        "container_removed": container_removed,
        "network_removed": network_removed,
    }


def cleanup_managed_docker_networks(
    label_filter: str,
    *,
    dry_run: bool = False,
    docker_bin: str = "docker",
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Inspect and remove managed Docker networks matching ``label_filter``.

    Callers MUST remove attached containers first because ``docker network rm``
    fails while any container (even stopped) remains attached.
    """
    try:
        listed = subprocess.run(
            [docker_bin, "network", "ls", "-q", "--filter", f"label={label_filter}"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "found_networks": [],
            "swept_network_ids": [],
            "leftover_networks": [],
            "error": str(exc),
        }

    if listed.returncode != 0:
        return {
            "found_networks": [],
            "swept_network_ids": [],
            "leftover_networks": [],
            "error": listed.stderr.strip() or f"docker network ls exited {listed.returncode}",
        }

    net_ids = [line.strip() for line in listed.stdout.splitlines() if line.strip()]
    swept: list[str] = []
    rm_error: str | None = None

    if net_ids and not dry_run:
        for nid in net_ids:
            try:
                rm_res = subprocess.run(
                    [docker_bin, "network", "rm", nid],
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    check=False,
                )
                if rm_res.returncode == 0:
                    swept.append(nid)
                elif rm_error is None:
                    rm_error = (
                        rm_res.stderr.strip() or f"docker network rm exited {rm_res.returncode}"
                    )
            except (OSError, subprocess.SubprocessError) as exc:
                if rm_error is None:
                    rm_error = str(exc)

    if dry_run:
        leftover = list(net_ids)
    else:
        try:
            chk = subprocess.run(
                [docker_bin, "network", "ls", "-q", "--filter", f"label={label_filter}"],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            if chk.returncode == 0:
                leftover = [line.strip() for line in chk.stdout.splitlines() if line.strip()]
            else:
                leftover = [nid for nid in net_ids if nid not in swept]
                if rm_error is None:
                    rm_error = chk.stderr.strip() or f"docker network ls exited {chk.returncode}"
        except (OSError, subprocess.SubprocessError) as exc:
            leftover = [nid for nid in net_ids if nid not in swept]
            if rm_error is None:
                rm_error = str(exc)

    return {
        "found_networks": net_ids,
        "swept_network_ids": swept,
        "leftover_networks": leftover,
        "error": rm_error,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Single-endpoint HTTP/1.1 + SSE reverse proxy for isolated SWE-bench containers."
    )
    parser.add_argument(
        "--upstream",
        default=os.environ.get("VLLM_PROXY_UPSTREAM_URL")
        or os.environ.get("COMMANDINFER_BASE_URL")
        or "",
        help="Single-origin upstream OpenAI/vLLM base URL.",
    )
    parser.add_argument(
        "--listen-host",
        default=os.environ.get("VLLM_PROXY_LISTEN_HOST", "0.0.0.0"),
        help="Listen address (default: 0.0.0.0).",
    )
    parser.add_argument(
        "--listen-port",
        type=int,
        default=int(os.environ.get("VLLM_PROXY_LISTEN_PORT", str(DEFAULT_PROXY_PORT))),
        help=f"Listen port (default: {DEFAULT_PROXY_PORT}).",
    )
    parser.add_argument(
        "--allowed-hosts",
        default=os.environ.get("VLLM_PROXY_ALLOWED_HOSTS", DEFAULT_PROXY_ALIAS),
        help="Comma-separated allowlist of inbound Host header hostnames.",
    )
    parser.add_argument(
        "--user-agent",
        default=os.environ.get("VLLM_PROXY_USER_AGENT", DEFAULT_USER_AGENT),
        help="User-Agent header sent to upstream vLLM proxy.",
    )
    parser.add_argument(
        "--upstream-timeout",
        type=float,
        default=float(os.environ.get("VLLM_PROXY_UPSTREAM_TIMEOUT", str(DEFAULT_UPSTREAM_TIMEOUT))),
        help="Upstream socket timeout in seconds.",
    )
    parser.add_argument(
        "--allow-local-upstream",
        action="store_true",
        default=os.environ.get("VLLM_PROXY_ALLOW_LOCAL_UPSTREAM", "").strip().lower()
        in {"1", "true", "yes"},
        help="Allow http://host.docker.internal or loopback upstream for local E2E tests.",
    )
    parser.add_argument(
        "--kev-upstream",
        default=os.environ.get("VLLM_PROXY_KEV_UPSTREAM_URL", ""),
        help="Optional opt-in CommandKev Fast Signal Lane upstream URL for /v1/kev/* routes.",
    )
    parser.add_argument(
        "--kev-timeout",
        type=float,
        default=float(os.environ.get("VLLM_PROXY_KEV_TIMEOUT", str(DEFAULT_KEV_UPSTREAM_TIMEOUT))),
        help="Upstream socket timeout in seconds for /v1/kev/* routes.",
    )
    args = parser.parse_args(argv)

    api_key = os.environ.get("COMMANDINFER_API_KEY", "")
    upstream = parse_upstream_url(
        args.upstream,
        api_key=api_key,
        user_agent=args.user_agent,
        timeout=args.upstream_timeout,
        allow_local_http=args.allow_local_upstream,
    )
    kev_upstream: UpstreamConfig | None = None
    if args.kev_upstream and args.kev_upstream.strip():
        kev_upstream = parse_upstream_url(
            args.kev_upstream,
            api_key="",
            user_agent=args.user_agent,
            timeout=args.kev_timeout,
            allow_local_http=True,
        )
    allowed_hosts = [h.strip() for h in args.allowed_hosts.split(",") if h.strip()]
    server = create_proxy_server(
        listen_host=args.listen_host,
        listen_port=args.listen_port,
        upstream=upstream,
        allowed_hosts=allowed_hosts,
        kev_upstream=kev_upstream,
    )

    def _shutdown_handler(_signum: int, _frame: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, _shutdown_handler)
        signal.signal(signal.SIGINT, _shutdown_handler)

    sys.stderr.write(
        f"[vllm_proxy] Listening on {args.listen_host}:{args.listen_port} "
        f"(allowed_hosts={sorted(server.allowed_hosts)}, auth={'set' if api_key else 'none'})\n"
    )
    sys.stderr.flush()
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
