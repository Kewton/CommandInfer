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
import fcntl
import hmac
import http.client
import ipaddress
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
import tempfile
import threading
import time
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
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

# A ThreadingHTTPServer serves each connection on its own thread. With the default
# --pids-limit=128 the sidecar can hold roughly 120 simultaneous connections before
# creating a new thread/process entry fails, so raise the limit for higher fan-out.
DEFAULT_PIDS_LIMIT = 128
DEFAULT_REVOKE_GRACE_SECONDS = 10.0
DEFAULT_TOKEN_TABLE_POLL_SECONDS = 0.1
DEFAULT_IDLE_CONNECTION_TIMEOUT = 30.0
TOKENS_SCHEMA_VERSION = 1
STATS_SCHEMA_VERSION = 1
DEFAULT_CTRL_DIR_CONTAINER = "/run/ci-proxy-ctrl"
DEFAULT_STATS_DIR_CONTAINER = "/run/ci-proxy-stats"

MANAGED_BY_LABEL = "managed_by=commandinfer"
DOCKER_MODE_LABEL = "commandinfer.mode=swebench"
DOCKER_QUEUE_MODE_LABEL = "commandinfer.mode=queue"
DOCKER_ROLE_PROXY_LABEL = "commandinfer.role=vllm-proxy"
DOCKER_BATCH_LABEL = "commandinfer.batch_id"
DOCKER_DRAIN_ID_LABEL = "commandinfer.drain_id"

AUDIT_COUNTER_FIELDS: tuple[str, ...] = (
    "allowed_requests",
    "inference_requests",
    "rejected_403",
    "rejected_redirect",
    "upstream_timeout",
    "upstream_error",
    "client_disconnect",
    "kev_requests",
    "bytes_in",
    "bytes_out",
)
_AUDIT_ONCE_FIELDS: frozenset[str] = frozenset(
    field_name for field_name in AUDIT_COUNTER_FIELDS if field_name not in {"bytes_in", "bytes_out"}
)
_INFERENCE_ROUTES: frozenset[tuple[str, str]] = frozenset(
    {
        ("POST", "/v1/chat/completions"),
        ("POST", "/v1/responses"),
    }
)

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
    pinned_addrs: tuple[tuple[str, int], ...] = ()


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


class TokenTableError(ValueError):
    """Sanitized error raised when a tokens control file is invalid or unavailable."""


def _empty_counters() -> dict[str, int]:
    return {name: 0 for name in AUDIT_COUNTER_FIELDS}


def _is_int_not_bool(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _canonical_ip(raw: str) -> str:
    text = str(raw).strip()
    if not text:
        raise ValueError("empty IP address")
    ip_obj = ipaddress.ip_address(text)
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped
    return str(ip_obj)


def _json_object_no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise TokenTableError("duplicate_json_key")
        obj[key] = value
    return obj


@dataclass(frozen=True)
class ProxyTokenEntry:
    token_id: str
    job_id: str
    attempt: int
    container_ip: str


@dataclass(frozen=True)
class ProxyTokenTable:
    generation: int
    updated_at: str
    tokens: Mapping[str, ProxyTokenEntry] = field(repr=False)
    signature: tuple[int, int, int] | None = None


@dataclass(frozen=True)
class RegisteredProxyToken:
    token: str = field(repr=False)
    token_id: str
    generation: int
    job_id: str
    attempt: int
    container_ip: str


def _validate_tokens_payload(
    data: Any,
    *,
    signature: tuple[int, int, int] | None = None,
) -> ProxyTokenTable:
    if not isinstance(data, dict):
        raise TokenTableError("tokens_root_not_object")
    schema_version = data.get("schema_version")
    if not _is_int_not_bool(schema_version) or schema_version != TOKENS_SCHEMA_VERSION:
        raise TokenTableError("unsupported_tokens_schema_version")
    generation = data.get("generation")
    if not _is_int_not_bool(generation) or generation < 0:
        raise TokenTableError("invalid_generation")
    updated_at = data.get("updated_at")
    if not isinstance(updated_at, str) or not updated_at.strip():
        raise TokenTableError("invalid_updated_at")
    raw_tokens = data.get("tokens")
    if not isinstance(raw_tokens, dict):
        raise TokenTableError("tokens_not_object")

    tokens: dict[str, ProxyTokenEntry] = {}
    seen_token_ids: set[str] = set()
    seen_attempts: set[tuple[str, int]] = set()
    seen_ips: set[str] = set()
    for raw_token, raw_entry in raw_tokens.items():
        if not isinstance(raw_token, str) or not raw_token or len(raw_token) > 4096:
            raise TokenTableError("invalid_token_key")
        if not isinstance(raw_entry, dict):
            raise TokenTableError("token_entry_not_object")
        token_id = raw_entry.get("token_id")
        if not isinstance(token_id, str) or not token_id or len(token_id) > 512:
            raise TokenTableError("invalid_token_id")
        job_id = raw_entry.get("job_id")
        if not isinstance(job_id, str) or not job_id or len(job_id) > 512:
            raise TokenTableError("invalid_job_id")
        attempt = raw_entry.get("attempt")
        if not _is_int_not_bool(attempt) or attempt < 0:
            raise TokenTableError("invalid_attempt")
        raw_ip = raw_entry.get("container_ip")
        if not isinstance(raw_ip, str):
            raise TokenTableError("invalid_container_ip")
        try:
            container_ip = _canonical_ip(raw_ip)
        except ValueError:
            raise TokenTableError("invalid_container_ip") from None

        if token_id in seen_token_ids:
            raise TokenTableError("duplicate_token_id")
        attempt_key = (job_id, attempt)
        if attempt_key in seen_attempts:
            raise TokenTableError("duplicate_attempt")
        if container_ip in seen_ips:
            raise TokenTableError("duplicate_container_ip")
        seen_token_ids.add(token_id)
        seen_attempts.add(attempt_key)
        seen_ips.add(container_ip)
        tokens[raw_token] = ProxyTokenEntry(
            token_id=token_id,
            job_id=job_id,
            attempt=int(attempt),
            container_ip=container_ip,
        )

    return ProxyTokenTable(
        generation=int(generation),
        updated_at=updated_at,
        tokens=tokens,
        signature=signature,
    )


def _file_signature(path: Path) -> tuple[int, int, int] | None:
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    except OSError:
        raise TokenTableError("tokens_file_unreadable") from None
    return (st.st_ino, st.st_mtime_ns, st.st_size)


def _load_tokens_table_from_path(path: Path) -> ProxyTokenTable:
    last_error: TokenTableError | None = None
    for _attempt in range(3):
        try:
            st_before = path.stat()
        except FileNotFoundError:
            raise
        except OSError:
            raise TokenTableError("tokens_file_unreadable") from None
        signature = (st_before.st_ino, st_before.st_mtime_ns, st_before.st_size)
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            raise
        except OSError:
            raise TokenTableError("tokens_file_unreadable") from None
        try:
            st_after = path.stat()
        except FileNotFoundError:
            raise
        except OSError:
            raise TokenTableError("tokens_file_unreadable") from None
        if (st_after.st_ino, st_after.st_mtime_ns, st_after.st_size) != signature:
            last_error = TokenTableError("tokens_file_changed_during_read")
            continue
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            raise TokenTableError("invalid_tokens_encoding") from None
        try:
            payload = json.loads(text, object_pairs_hook=_json_object_no_duplicates)
        except TokenTableError:
            raise
        except (json.JSONDecodeError, ValueError):
            raise TokenTableError("invalid_tokens_json") from None
        return _validate_tokens_payload(payload, signature=signature)
    raise last_error or TokenTableError("tokens_file_unstable")


def read_proxy_tokens(tokens_file: Path | str) -> ProxyTokenTable:
    """Read and validate a host-managed ``tokens.json`` control table."""
    return _load_tokens_table_from_path(Path(tokens_file))


def _proxy_tokens_payload(table: ProxyTokenTable) -> dict[str, Any]:
    return {
        "schema_version": TOKENS_SCHEMA_VERSION,
        "generation": table.generation,
        "updated_at": table.updated_at,
        "tokens": {
            raw_token: {
                "token_id": entry.token_id,
                "job_id": entry.job_id,
                "attempt": entry.attempt,
                "container_ip": entry.container_ip,
            }
            for raw_token, entry in table.tokens.items()
        },
    }


def ensure_proxy_control_dir(path: Path | str) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        os.chmod(directory, 0o700)
    except OSError:
        pass
    return directory


def ensure_proxy_stats_dir(path: Path | str) -> Path:
    return ensure_proxy_control_dir(path)


def _atomic_write_json(
    path: Path,
    payload: Mapping[str, Any],
    *,
    mode: int = 0o600,
    temp_prefix: str = ".tmp-",
) -> None:
    directory = path.parent
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, tmp_name = tempfile.mkstemp(prefix=temp_prefix, suffix=".tmp", dir=str(directory))
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
        try:
            os.chmod(path, mode)
        except OSError:
            pass
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


_TOKEN_PATH_LOCKS: dict[str, threading.RLock] = {}
_TOKEN_PATH_LOCKS_GUARD = threading.Lock()


def _token_thread_lock(path: Path) -> threading.RLock:
    key = str(path.absolute())
    with _TOKEN_PATH_LOCKS_GUARD:
        lock = _TOKEN_PATH_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _TOKEN_PATH_LOCKS[key] = lock
        return lock


@contextmanager
def _locked_tokens_file(path: Path) -> Iterator[None]:
    ensure_proxy_control_dir(path.parent)
    lock = _token_thread_lock(path)
    with lock:
        lock_path = path.parent / ".tokens.lock"
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            try:
                os.fchmod(fd, 0o600)
            except OSError:
                pass
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
            os.close(fd)


def write_proxy_tokens_file(
    tokens_file: Path | str,
    *,
    generation: int,
    tokens: Mapping[str, Mapping[str, Any]],
    updated_at: str | None = None,
) -> ProxyTokenTable:
    """Atomically replace ``tokens.json`` (``0600``) with a validated table."""
    payload = {
        "schema_version": TOKENS_SCHEMA_VERSION,
        "generation": generation,
        "updated_at": updated_at or _utc_now_iso(),
        "tokens": {key: dict(value) for key, value in tokens.items()},
    }
    table = _validate_tokens_payload(payload)
    path = Path(tokens_file)
    with _locked_tokens_file(path):
        _atomic_write_json(path, _proxy_tokens_payload(table), temp_prefix=".tokens-")
    return table


def register_proxy_token(
    tokens_file: Path | str,
    *,
    job_id: str,
    attempt: int,
    container_ip: str,
    token_id: str | None = None,
    token: str | None = None,
) -> RegisteredProxyToken:
    """Serialized read-modify-write registration of one ephemeral proxy token."""
    path = Path(tokens_file)
    with _locked_tokens_file(path):
        if path.exists():
            existing = _load_tokens_table_from_path(path)
        else:
            existing = ProxyTokenTable(generation=0, updated_at="", tokens={})
        try:
            canonical_ip = _canonical_ip(container_ip)
        except ValueError:
            raise TokenTableError("invalid_container_ip") from None
        resolved_token_id = token_id or f"{job_id}:{attempt}"
        raw_token = token if token is not None else secrets.token_urlsafe(32)
        if not raw_token or raw_token in existing.tokens:
            raise TokenTableError("duplicate_token")
        for entry in existing.tokens.values():
            if entry.token_id == resolved_token_id:
                raise TokenTableError("duplicate_token_id")
            if (entry.job_id, entry.attempt) == (job_id, int(attempt)):
                raise TokenTableError("duplicate_attempt")
            if entry.container_ip == canonical_ip:
                raise TokenTableError("duplicate_container_ip")
        new_generation = existing.generation + 1
        payload_tokens: dict[str, dict[str, Any]] = {
            existing_token: {
                "token_id": entry.token_id,
                "job_id": entry.job_id,
                "attempt": entry.attempt,
                "container_ip": entry.container_ip,
            }
            for existing_token, entry in existing.tokens.items()
        }
        payload_tokens[raw_token] = {
            "token_id": resolved_token_id,
            "job_id": job_id,
            "attempt": attempt,
            "container_ip": canonical_ip,
        }
        payload = {
            "schema_version": TOKENS_SCHEMA_VERSION,
            "generation": new_generation,
            "updated_at": _utc_now_iso(),
            "tokens": payload_tokens,
        }
        table = _validate_tokens_payload(payload)
        _atomic_write_json(path, _proxy_tokens_payload(table), temp_prefix=".tokens-")
    return RegisteredProxyToken(
        token=raw_token,
        token_id=resolved_token_id,
        generation=new_generation,
        job_id=job_id,
        attempt=int(attempt),
        container_ip=canonical_ip,
    )


def revoke_proxy_token(
    tokens_file: Path | str,
    *,
    token: str | None = None,
    token_id: str | None = None,
) -> int:
    """Serialized read-modify-write revocation; returns the resulting generation."""
    if token is None and token_id is None:
        raise ValueError("token or token_id is required")
    path = Path(tokens_file)
    with _locked_tokens_file(path):
        if not path.exists():
            raise TokenTableError("tokens_file_missing")
        existing = _load_tokens_table_from_path(path)
        candidate = token.encode("utf-8", "surrogateescape") if token is not None else None
        keep: dict[str, ProxyTokenEntry] = {}
        removed = False
        for raw_token, entry in existing.tokens.items():
            remove_by_token = candidate is not None and hmac.compare_digest(
                raw_token.encode("utf-8", "surrogateescape"), candidate
            )
            remove_by_id = token_id is not None and entry.token_id == token_id
            if remove_by_token or remove_by_id:
                removed = True
                continue
            keep[raw_token] = entry
        if not removed:
            return existing.generation
        new_generation = existing.generation + 1
        payload = {
            "schema_version": TOKENS_SCHEMA_VERSION,
            "generation": new_generation,
            "updated_at": _utc_now_iso(),
            "tokens": {
                raw_token: {
                    "token_id": entry.token_id,
                    "job_id": entry.job_id,
                    "attempt": entry.attempt,
                    "container_ip": entry.container_ip,
                }
                for raw_token, entry in keep.items()
            },
        }
        table = _validate_tokens_payload(payload)
        _atomic_write_json(path, _proxy_tokens_payload(table), temp_prefix=".tokens-")
        return new_generation


def _stats_counters_valid(counters: Any) -> bool:
    if not isinstance(counters, dict):
        return False
    for field_name in AUDIT_COUNTER_FIELDS:
        value = counters.get(field_name)
        if not _is_int_not_bool(value) or value < 0:
            return False
    return True


def read_proxy_stats(
    stats_file: Path | str,
    *,
    expected_generation: int | None = None,
    token_id: str | None = None,
) -> dict[str, Any] | None:
    """Return finalized proxy stats, or ``None`` if absent, corrupt, stale or unfinalized."""
    try:
        raw = Path(stats_file).read_text(encoding="utf-8")
        data = json.loads(raw, object_pairs_hook=_json_object_no_duplicates)
    except (OSError, ValueError, TokenTableError):
        return None
    if not isinstance(data, dict):
        return None
    schema_version = data.get("schema_version")
    if not _is_int_not_bool(schema_version) or schema_version != STATS_SCHEMA_VERSION:
        return None
    loaded_generation = data.get("loaded_generation")
    if not _is_int_not_bool(loaded_generation) or loaded_generation < 0:
        return None
    if data.get("table_state") not in {"ok", "missing", "invalid"}:
        return None
    if not isinstance(data.get("finalized"), bool):
        return None
    if not _stats_counters_valid(data.get("totals")):
        return None
    if not _stats_counters_valid(data.get("unattributed")):
        return None
    attempts = data.get("attempts")
    if not isinstance(attempts, dict):
        return None
    for attempt_key, attempt in attempts.items():
        if not isinstance(attempt_key, str) or not isinstance(attempt, dict):
            return None
        token_id_value = attempt.get("token_id")
        if (
            not isinstance(token_id_value, str)
            or not token_id_value
            or token_id_value != attempt_key
        ):
            return None
        job_id_value = attempt.get("job_id")
        if not isinstance(job_id_value, str) or not job_id_value:
            return None
        raw_container_ip = attempt.get("container_ip")
        if not isinstance(raw_container_ip, str):
            return None
        try:
            if _canonical_ip(raw_container_ip) != raw_container_ip:
                return None
        except ValueError:
            return None
        if not isinstance(attempt.get("finalized"), bool):
            return None
        if not _is_int_not_bool(attempt.get("attempt")) or attempt.get("attempt") < 0:
            return None
        if not _is_int_not_bool(attempt.get("generation")):
            return None
        provisional = attempt.get("inference_requests_provisional")
        if not _is_int_not_bool(provisional) or provisional < 0:
            return None
        inference = attempt.get("inference_requests")
        if attempt["finalized"]:
            if not _is_int_not_bool(inference) or inference < 0:
                return None
            finalized_generation = attempt.get("finalized_generation")
            if not _is_int_not_bool(finalized_generation):
                return None
        else:
            if inference is not None:
                return None
            if attempt.get("finalized_generation") is not None:
                return None
        for field_name in AUDIT_COUNTER_FIELDS:
            if field_name == "inference_requests":
                continue
            value = attempt.get(field_name)
            if not _is_int_not_bool(value) or value < 0:
                return None
    if expected_generation is not None:
        if loaded_generation < int(expected_generation):
            return None
    if token_id is not None:
        attempt = attempts.get(token_id)
        if not isinstance(attempt, dict):
            return None
        if attempt.get("finalized") is not True:
            return None
        if not _is_int_not_bool(attempt.get("inference_requests")):
            return None
        return data
    if data.get("finalized") is not True:
        return None
    for attempt in attempts.values():
        if attempt.get("finalized") is not True:
            return None
        if not _is_int_not_bool(attempt.get("inference_requests")):
            return None
    return data


def wait_for_finalized_proxy_stats(
    stats_file: Path | str,
    *,
    token_id: str | None = None,
    expected_generation: int | None = None,
    timeout: float = 10.0,
    poll_interval: float = 0.05,
) -> dict[str, Any] | None:
    """Poll ``read_proxy_stats`` until finalized stats are readable or ``timeout`` expires."""
    deadline = time.monotonic() + max(0.0, float(timeout))
    sleep_interval = max(0.001, float(poll_interval))
    while True:
        data = read_proxy_stats(
            stats_file,
            expected_generation=expected_generation,
            token_id=token_id,
        )
        if data is not None:
            return data
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        time.sleep(min(sleep_interval, remaining))


@dataclass(frozen=True)
class ProxyAuditConfig:
    tokens_file: Path | str
    stats_dir: Path | str | None = None
    revoke_grace_seconds: float = DEFAULT_REVOKE_GRACE_SECONDS
    table_poll_seconds: float = DEFAULT_TOKEN_TABLE_POLL_SECONDS
    idle_connection_timeout: float = DEFAULT_IDLE_CONNECTION_TIMEOUT
    approved_upstream_addrs: str | Iterable[str] | None = None
    approved_kev_upstream_addrs: str | Iterable[str] | None = None


def _parse_approved_addr_entries(
    raw_addrs: str | Iterable[str] | None,
) -> list[tuple[str, int | None]]:
    if raw_addrs is None:
        return []
    if isinstance(raw_addrs, str):
        raw_items: list[str] = raw_addrs.split(",")
    else:
        raw_items = []
        for part in raw_addrs:
            raw_items.extend(str(part).split(","))
    entries: list[tuple[str, int | None]] = []
    for raw_item in raw_items:
        item = raw_item.strip()
        if not item:
            continue
        ip_text = item
        port: int | None = None
        if item.startswith("["):
            end = item.find("]")
            if end <= 1:
                raise ValueError("Invalid approved upstream address")
            ip_text = item[1:end]
            rest = item[end + 1 :]
            if rest:
                if not rest.startswith(":") or not rest[1:].isdigit():
                    raise ValueError("Invalid approved upstream address")
                port = int(rest[1:])
        elif item.count(":") == 1:
            host_part, port_part = item.rsplit(":", 1)
            if not host_part or not port_part.isdigit():
                raise ValueError("Invalid approved upstream address")
            try:
                ipaddress.ip_address(host_part)
            except ValueError:
                raise ValueError("Invalid approved upstream address") from None
            ip_text = host_part
            port = int(port_part)
        try:
            ip_obj = ipaddress.ip_address(ip_text)
        except ValueError:
            raise ValueError("Invalid approved upstream address") from None
        if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
            ip_obj = ip_obj.ipv4_mapped
        if port is not None and not (0 < port <= 65535):
            raise ValueError("Invalid approved upstream port")
        entries.append((str(ip_obj), port))
    return entries


def _resolve_host_once(host: str, port: int) -> tuple[tuple[str, int], ...]:
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError:
        raise ValueError("Failed to resolve approved upstream host") from None
    resolved: list[tuple[str, int]] = []
    for info in infos:
        sockaddr = info[4]
        raw_ip = sockaddr[0]
        try:
            canonical = _canonical_ip(raw_ip)
        except ValueError:
            continue
        entry = (canonical, int(sockaddr[1]))
        if entry not in resolved:
            resolved.append(entry)
    if not resolved:
        raise ValueError("Failed to resolve approved upstream host")
    return tuple(resolved)


def _resolve_pinned_addrs(
    cfg: UpstreamConfig,
    raw_addrs: str | Iterable[str] | None,
    *,
    field_name: str,
) -> tuple[tuple[str, int], ...]:
    entries = _parse_approved_addr_entries(raw_addrs)
    matching: list[tuple[str, int]] = []
    for ip_text, port in entries:
        if port is None or port == cfg.port:
            pair = (ip_text, port if port is not None else cfg.port)
            if pair not in matching:
                matching.append(pair)
    if matching:
        return tuple(matching)
    if cfg.host == "host.docker.internal":
        return _resolve_host_once(cfg.host, cfg.port)
    raise ValueError(
        f"token auth requires an approved upstream address for {field_name}; "
        "pass --approved-upstream-addrs"
    )


def _with_pinned_upstream(
    cfg: UpstreamConfig,
    raw_addrs: str | Iterable[str] | None,
    *,
    field_name: str,
) -> UpstreamConfig:
    if cfg.pinned_addrs:
        return cfg
    return replace(cfg, pinned_addrs=_resolve_pinned_addrs(cfg, raw_addrs, field_name=field_name))


def _connect_pinned_socket(
    pinned_addrs: tuple[tuple[str, int], ...],
    timeout: float,
) -> socket.socket:
    last_exc: OSError | None = None
    for ip_text, port in pinned_addrs:
        try:
            ip_obj = ipaddress.ip_address(ip_text)
        except ValueError:
            last_exc = OSError("invalid pinned upstream address")
            continue
        family = socket.AF_INET6 if ip_obj.version == 6 else socket.AF_INET
        sock = socket.socket(family, socket.SOCK_STREAM)
        try:
            sock.settimeout(timeout)
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            sock.connect((ip_text, int(port)))
            return sock
        except OSError as exc:
            last_exc = exc
            try:
                sock.close()
            except OSError:
                pass
    if last_exc is not None:
        raise last_exc
    raise OSError("no approved upstream address")


class _PinnedHTTPConnection(http.client.HTTPConnection):
    def __init__(
        self,
        host: str,
        port: int,
        *,
        pinned_addrs: tuple[tuple[str, int], ...],
        timeout: float,
    ) -> None:
        super().__init__(host, port, timeout=timeout)
        self._pinned_addrs = tuple(pinned_addrs)

    def connect(self) -> None:
        self.sock = _connect_pinned_socket(self._pinned_addrs, float(self.timeout or 0.0))


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(
        self,
        host: str,
        port: int,
        *,
        pinned_addrs: tuple[tuple[str, int], ...],
        timeout: float,
        context: ssl.SSLContext,
    ) -> None:
        super().__init__(host, port, timeout=timeout, context=context)
        self._pinned_addrs = tuple(pinned_addrs)

    def connect(self) -> None:
        raw = _connect_pinned_socket(self._pinned_addrs, float(self.timeout or 0.0))
        try:
            self.sock = self._context.wrap_socket(raw, server_hostname=self.host)
        except BaseException:
            try:
                raw.close()
            except OSError:
                pass
            raise


def _table_content_key(table: ProxyTokenTable) -> tuple[Any, ...]:
    return (
        table.generation,
        table.updated_at,
        tuple(
            sorted(
                (
                    raw_token,
                    entry.token_id,
                    entry.job_id,
                    entry.attempt,
                    entry.container_ip,
                )
                for raw_token, entry in table.tokens.items()
            )
        ),
    )


@dataclass
class _AttemptRecord:
    token_id: str
    job_id: str
    attempt: int
    container_ip: str
    generation: int
    counters: dict[str, int] = field(default_factory=_empty_counters)
    finalized: bool = False
    finalized_generation: int | None = None
    active: bool = False
    revoked: bool = False
    revoke_deadline: float | None = None
    inflight: int = 0
    preserved_from_previous: bool = False
    cut_done: bool = False


class _ActiveRequest:
    def __init__(self, audit: ProxyAuditController, record: _AttemptRecord) -> None:
        self.audit = audit
        self.record = record
        self._counted: set[str] = set()
        self._counted_lock = threading.Lock()
        self._socket_lock = threading.Lock()
        self.client_sock: socket.socket | None = None
        self.upstream_conn: Any = None
        self.upstream_sock: socket.socket | None = None
        self.cancelled = False
        self.released = False
        self._cut_done = False

    def count_once(self, field_name: str) -> None:
        if field_name not in _AUDIT_ONCE_FIELDS:
            raise ValueError(f"{field_name} is not a once-per-request counter")
        with self._counted_lock:
            if field_name in self._counted:
                return
            self._counted.add(field_name)
        self.audit._lease_increment(self, field_name, 1)

    def add_bytes(self, field_name: str, amount: int) -> None:
        if field_name not in {"bytes_in", "bytes_out"} or amount <= 0:
            return
        self.audit._lease_increment(self, field_name, int(amount))

    def attach_client(self, sock: socket.socket) -> None:
        with self._socket_lock:
            self.client_sock = sock
            cancelled = self.cancelled
        if cancelled:
            _close_socket(sock)

    def attach_upstream(self, conn: Any) -> None:
        with self._socket_lock:
            self.upstream_conn = conn
            cancelled = self.cancelled
        if cancelled and conn is not None:
            _close_connection(conn)

    def detach_upstream(self, conn: Any) -> None:
        with self._socket_lock:
            if self.upstream_conn is conn:
                self.upstream_conn = None

    def attach_upstream_socket(self, sock: socket.socket | None) -> None:
        with self._socket_lock:
            self.upstream_sock = sock
            cancelled = self.cancelled
        if cancelled and sock is not None:
            _close_socket(sock)

    def detach_upstream_socket(self, sock: socket.socket | None) -> None:
        with self._socket_lock:
            if self.upstream_sock is sock:
                self.upstream_sock = None

    def cut(self) -> None:
        with self._socket_lock:
            if self._cut_done:
                return
            self._cut_done = True
            self.cancelled = True
            client_sock = self.client_sock
            upstream_conn = self.upstream_conn
            upstream_sock = self.upstream_sock
        if client_sock is not None:
            _close_socket(client_sock)
        if upstream_sock is not None:
            _close_socket(upstream_sock)
        if upstream_conn is not None:
            _close_connection(upstream_conn)

    def release(self) -> None:
        self.audit._release_lease(self)


def _close_socket(sock: socket.socket) -> None:
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    try:
        sock.close()
    except OSError:
        pass


def _close_connection(conn: Any) -> None:
    try:
        sock = getattr(conn, "sock", None)
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
    except Exception:
        pass
    try:
        conn.close()
    except Exception:
        pass


class ProxyAuditController:
    """Token-table authentication, attribution and stats finalization state machine."""

    def __init__(
        self,
        *,
        tokens_file: Path | str,
        stats_dir: Path | str | None = None,
        revoke_grace_seconds: float = DEFAULT_REVOKE_GRACE_SECONDS,
        table_poll_seconds: float = DEFAULT_TOKEN_TABLE_POLL_SECONDS,
        idle_connection_timeout: float = DEFAULT_IDLE_CONNECTION_TIMEOUT,
    ) -> None:
        if revoke_grace_seconds < 0:
            raise ValueError("revoke_grace_seconds must be >= 0")
        if table_poll_seconds <= 0:
            raise ValueError("table_poll_seconds must be > 0")
        if idle_connection_timeout <= 0:
            raise ValueError("idle_connection_timeout must be > 0")
        self.tokens_file = Path(tokens_file)
        self.revoke_grace_seconds = float(revoke_grace_seconds)
        self.table_poll_seconds = float(table_poll_seconds)
        self.idle_connection_timeout = float(idle_connection_timeout)
        self.stats_dir: Path | None = Path(stats_dir) if stats_dir is not None else None
        if self.stats_dir is not None:
            try:
                ensure_proxy_stats_dir(self.stats_dir)
            except OSError:
                pass
        self.stats_file: Path | None = (
            self.stats_dir / "stats.json" if self.stats_dir is not None else None
        )

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._monitor_thread: threading.Thread | None = None
        self._shutting_down = False
        self._table_state = "missing"
        self._table_error: str | None = "tokens_file_missing"
        self._table: ProxyTokenTable | None = None
        self._last_signature: tuple[int, int, int] | None = None
        self._last_generation = 0
        self._last_content: tuple[Any, ...] | None = None
        self._attempts: dict[str, _AttemptRecord] = {}
        self._active_by_token_id: dict[str, _AttemptRecord] = {}
        self._active_by_ip: dict[str, _AttemptRecord] = {}
        self._unattributed: dict[str, int] = _empty_counters()
        self._leases: dict[int, _ActiveRequest] = {}
        self._dirty = True

        self._load_existing_stats_into_state_locked()
        with self._lock:
            self._reload_table_locked()

    def start(self) -> None:
        with self._lock:
            if self._monitor_thread is not None:
                return
            self._monitor_thread = threading.Thread(
                target=self._monitor_loop,
                name="vllm-proxy-audit",
                daemon=True,
            )
            self._monitor_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        thread = self._monitor_thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1.0)
        with self._lock:
            self._monitor_thread = None

    def _monitor_loop(self) -> None:
        while not self._stop_event.wait(self.table_poll_seconds):
            try:
                with self._lock:
                    if self._shutting_down:
                        continue
                    changed = self._reload_table_locked()
                    self._process_revocations_locked(time.monotonic())
                    if changed or self._dirty:
                        self._write_stats_locked()
            except Exception:
                continue

    def _load_existing_stats_into_state_locked(self) -> None:
        path = self.stats_file
        if path is None or not path.exists():
            return
        try:
            raw = path.read_text(encoding="utf-8")
            data = json.loads(raw, object_pairs_hook=_json_object_no_duplicates)
        except Exception:
            return
        if not isinstance(data, dict):
            return
        if data.get("schema_version") != STATS_SCHEMA_VERSION:
            return
        loaded_generation = data.get("loaded_generation")
        if _is_int_not_bool(loaded_generation) and loaded_generation >= 0:
            self._last_generation = int(loaded_generation)
        unattributed = data.get("unattributed")
        if isinstance(unattributed, dict):
            for field_name in AUDIT_COUNTER_FIELDS:
                value = unattributed.get(field_name)
                if _is_int_not_bool(value) and value >= 0:
                    self._unattributed[field_name] = int(value)
        attempts = data.get("attempts")
        if not isinstance(attempts, dict):
            return
        for attempt_key, raw_attempt in attempts.items():
            if not isinstance(attempt_key, str) or not isinstance(raw_attempt, dict):
                continue
            job_id = raw_attempt.get("job_id")
            raw_ip = raw_attempt.get("container_ip")
            if not isinstance(job_id, str) or not isinstance(raw_ip, str):
                continue
            try:
                container_ip = _canonical_ip(raw_ip)
            except ValueError:
                continue
            attempt_number = raw_attempt.get("attempt")
            generation = raw_attempt.get("generation")
            record = _AttemptRecord(
                token_id=str(raw_attempt.get("token_id") or attempt_key),
                job_id=job_id,
                attempt=int(attempt_number) if _is_int_not_bool(attempt_number) else 0,
                container_ip=container_ip,
                generation=(
                    int(generation) if _is_int_not_bool(generation) else self._last_generation
                ),
            )
            for field_name in AUDIT_COUNTER_FIELDS:
                if field_name == "inference_requests":
                    value = raw_attempt.get("inference_requests")
                    if not _is_int_not_bool(value):
                        value = raw_attempt.get("inference_requests_provisional")
                else:
                    value = raw_attempt.get(field_name)
                if _is_int_not_bool(value) and value >= 0:
                    record.counters[field_name] = int(value)
            if raw_attempt.get("inference_requests_provisional") is not None:
                provisional = raw_attempt.get("inference_requests_provisional")
                if _is_int_not_bool(provisional) and provisional >= 0:
                    record.counters["inference_requests"] = int(provisional)
            record.finalized = raw_attempt.get("finalized") is True
            finalized_generation = raw_attempt.get("finalized_generation")
            record.finalized_generation = (
                int(finalized_generation) if _is_int_not_bool(finalized_generation) else None
            )
            record.active = False
            record.revoked = False
            record.preserved_from_previous = True
            self._attempts[record.token_id] = record

    def _set_table_unavailable_locked(self, state: str, reason: str) -> bool:
        changed = (
            self._table_state != state or self._table_error != reason or self._table is not None
        )
        self._table_state = state
        self._table_error = reason
        self._table = None
        if changed:
            self._dirty = True
        return changed

    def _reload_table_locked(self) -> bool:
        path = self.tokens_file
        try:
            signature = _file_signature(path)
        except TokenTableError as exc:
            self._last_signature = None
            return self._set_table_unavailable_locked("invalid", str(exc))
        if signature is None:
            self._last_signature = None
            return self._set_table_unavailable_locked("missing", "tokens_file_missing")
        if self._last_signature == signature:
            return False
        try:
            table = _load_tokens_table_from_path(path)
        except FileNotFoundError:
            self._last_signature = None
            return self._set_table_unavailable_locked("missing", "tokens_file_missing")
        except TokenTableError as exc:
            self._last_signature = signature
            return self._set_table_unavailable_locked("invalid", str(exc))
        content_key = _table_content_key(table)
        if self._last_content is not None:
            if table.generation < self._last_generation:
                self._last_signature = signature
                return self._set_table_unavailable_locked("invalid", "generation_regression")
            if table.generation == self._last_generation:
                if content_key != self._last_content:
                    self._last_signature = signature
                    return self._set_table_unavailable_locked(
                        "invalid", "generation_content_mismatch"
                    )
                self._last_signature = signature
                changed = self._table_state != "ok" or self._table_error is not None
                self._table = table
                self._table_state = "ok"
                self._table_error = None
                if changed:
                    self._dirty = True
                return changed
        try:
            self._check_table_against_state_locked(table)
        except TokenTableError as exc:
            self._last_signature = signature
            return self._set_table_unavailable_locked("invalid", str(exc))
        self._apply_table_locked(table)
        self._last_signature = signature
        self._last_generation = table.generation
        self._last_content = content_key
        self._table = table
        self._table_state = "ok"
        self._table_error = None
        self._dirty = True
        return True

    def _check_table_against_state_locked(self, table: ProxyTokenTable) -> None:
        for entry in table.tokens.values():
            existing = self._attempts.get(entry.token_id)
            if existing is None:
                continue
            if (existing.job_id, existing.attempt, existing.container_ip) != (
                entry.job_id,
                entry.attempt,
                entry.container_ip,
            ):
                raise TokenTableError("token_metadata_conflict")

    def _apply_table_locked(self, table: ProxyTokenTable) -> None:
        new_ids = {entry.token_id for entry in table.tokens.values()}
        now = time.monotonic()
        for old_id, record in list(self._active_by_token_id.items()):
            if old_id not in new_ids:
                record.active = False
                if not record.finalized:
                    record.revoked = True
                    if record.revoke_deadline is None:
                        record.revoke_deadline = now + self.revoke_grace_seconds
        self._active_by_token_id = {}
        self._active_by_ip = {}
        for entry in table.tokens.values():
            record = self._attempts.get(entry.token_id)
            if record is None:
                record = _AttemptRecord(
                    token_id=entry.token_id,
                    job_id=entry.job_id,
                    attempt=entry.attempt,
                    container_ip=entry.container_ip,
                    generation=table.generation,
                )
                self._attempts[entry.token_id] = record
            if not record.finalized:
                record.active = True
                record.revoked = False
                record.revoke_deadline = None
                record.cut_done = False
            self._active_by_token_id[entry.token_id] = record
            self._active_by_ip[entry.container_ip] = record

    def refresh_table(self) -> str:
        with self._lock:
            if self._shutting_down:
                return self._table_state
            changed = self._reload_table_locked()
            if changed or self._dirty:
                self._write_stats_locked()
            return self._table_state

    def is_shutting_down(self) -> bool:
        with self._lock:
            return self._shutting_down

    def _authenticate_locked(
        self,
        raw_token: str | None,
        client_ip: str,
    ) -> tuple[str, _AttemptRecord | None]:
        if self._table_state != "ok" or self._table is None:
            return "table_error", None
        token = raw_token or ""
        if not token:
            return "missing_token", None
        candidate = token.encode("utf-8", "surrogateescape")
        matched: ProxyTokenEntry | None = None
        for stored_token, entry in self._table.tokens.items():
            stored = stored_token.encode("utf-8", "surrogateescape")
            if hmac.compare_digest(candidate, stored):
                matched = entry
        if matched is None:
            return "invalid_token", None
        record = self._active_by_token_id.get(matched.token_id)
        if record is None or not record.active or record.finalized:
            return "revoked", None
        try:
            normalized_client_ip = _canonical_ip(client_ip)
        except ValueError:
            normalized_client_ip = str(client_ip)
        if normalized_client_ip != matched.container_ip:
            return "ip_mismatch", record
        return "ok", record

    def authenticate_token(
        self,
        raw_token: str | None,
        client_ip: str,
    ) -> tuple[str, _AttemptRecord | None]:
        with self._lock:
            if self._shutting_down:
                return "shutting_down", None
            return self._authenticate_locked(raw_token, client_ip)

    def begin_request(
        self,
        raw_token: str | None,
        client_ip: str,
    ) -> tuple[str, _ActiveRequest | None]:
        with self._lock:
            if self._shutting_down:
                return "shutting_down", None
            if self._reload_table_locked():
                self._write_stats_locked()
            if self._table_state != "ok" or self._table is None:
                return "table_error", None
            status, record = self._authenticate_locked(raw_token, client_ip)
            if status != "ok" or record is None:
                return status, None
            record.inflight += 1
            lease = _ActiveRequest(self, record)
            self._leases[id(lease)] = lease
            self._dirty = True
            return "ok", lease

    def _find_rejection_target_locked(self, client_ip: str) -> _AttemptRecord | None:
        try:
            normalized_ip = _canonical_ip(client_ip)
        except ValueError:
            normalized_ip = str(client_ip)
        record = self._active_by_ip.get(normalized_ip)
        if record is not None and not record.finalized:
            return record
        candidates = [
            candidate
            for candidate in self._attempts.values()
            if not candidate.finalized and candidate.container_ip == normalized_ip
        ]
        if not candidates:
            return None
        candidates.sort(
            key=lambda candidate: (candidate.generation, candidate.revoke_deadline or 0.0)
        )
        return candidates[-1]

    def record_rejection(
        self,
        client_ip: str,
        *,
        record_hint: _AttemptRecord | None = None,
    ) -> None:
        with self._lock:
            target: _AttemptRecord | None = None
            if record_hint is not None and not record_hint.finalized:
                target = record_hint
            else:
                target = self._find_rejection_target_locked(client_ip)
            self._increment_locked(target, "rejected_403", 1)
            self._write_stats_locked()

    def _increment_locked(
        self,
        target: _AttemptRecord | None,
        field_name: str,
        amount: int,
    ) -> None:
        if target is not None and target.finalized:
            target = None
        if target is None:
            self._unattributed[field_name] = self._unattributed.get(field_name, 0) + int(amount)
        else:
            target.counters[field_name] = target.counters.get(field_name, 0) + int(amount)
        self._dirty = True

    def _lease_increment(self, lease: _ActiveRequest, field_name: str, amount: int) -> None:
        with self._lock:
            self._increment_locked(lease.record, field_name, amount)

    def _finalize_record_locked(
        self,
        record: _AttemptRecord,
        generation: int,
    ) -> bool:
        if record.finalized or record.inflight != 0:
            return False
        record.finalized = True
        record.finalized_generation = int(generation)
        record.active = False
        self._dirty = True
        return True

    def _cut_leases_for_record_locked(self, record: _AttemptRecord) -> None:
        for lease in list(self._leases.values()):
            if lease.record is record:
                lease.cut()

    def _process_revocations_locked(self, now: float) -> None:
        if self._table_state != "ok":
            return
        for record in list(self._attempts.values()):
            if record.finalized or record.preserved_from_previous or record.active:
                continue
            if record.revoke_deadline is None:
                continue
            if record.inflight > 0:
                if now >= record.revoke_deadline and not record.cut_done:
                    record.cut_done = True
                    self._cut_leases_for_record_locked(record)
            else:
                self._finalize_record_locked(record, self._last_generation)

    def _release_lease(self, lease: _ActiveRequest) -> None:
        with self._lock:
            if lease.released:
                return
            lease.released = True
            self._leases.pop(id(lease), None)
            record = lease.record
            if record is not None:
                record.inflight = max(0, record.inflight - 1)
                if (
                    not record.finalized
                    and not record.active
                    and record.revoke_deadline is not None
                    and record.inflight == 0
                    and not record.preserved_from_previous
                ):
                    self._finalize_record_locked(record, self._last_generation)
            self._dirty = True
            self._write_stats_locked()

    def finalize_for_shutdown(self, *, timeout: float | None = None) -> None:
        grace = self.revoke_grace_seconds if timeout is None else max(0.0, float(timeout))
        start = time.monotonic()
        cut_deadline = start + grace
        hard_deadline = start + grace + (min(1.0, max(0.25, grace)) if grace > 0 else 0.25)
        cut_done = False
        with self._lock:
            self._shutting_down = True
            pending = [
                record
                for record in self._attempts.values()
                if not record.finalized and not record.preserved_from_previous
            ]
            total_inflight = sum(record.inflight for record in pending)
        while total_inflight > 0:
            now = time.monotonic()
            if now >= cut_deadline and not cut_done:
                with self._lock:
                    for record in pending:
                        if record.inflight > 0 and not record.cut_done:
                            record.cut_done = True
                            self._cut_leases_for_record_locked(record)
                cut_done = True
            if now >= hard_deadline:
                break
            time.sleep(0.01)
            with self._lock:
                total_inflight = sum(
                    record.inflight
                    for record in self._attempts.values()
                    if not record.finalized and not record.preserved_from_previous
                )
        with self._lock:
            if self._table_state == "ok":
                for record in self._attempts.values():
                    if record.finalized or record.preserved_from_previous:
                        continue
                    if record.inflight == 0:
                        self._finalize_record_locked(record, self._last_generation)
                        record.active = False
            self._dirty = True
            self._write_stats_locked()

    def _serialize_attempt_locked(self, record: _AttemptRecord) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "token_id": record.token_id,
            "job_id": record.job_id,
            "attempt": record.attempt,
            "container_ip": record.container_ip,
            "generation": record.generation,
            "finalized": record.finalized,
            "finalized_generation": record.finalized_generation,
        }
        for field_name in AUDIT_COUNTER_FIELDS:
            if field_name == "inference_requests":
                payload["inference_requests"] = (
                    record.counters[field_name] if record.finalized else None
                )
                payload["inference_requests_provisional"] = record.counters[field_name]
            else:
                payload[field_name] = record.counters[field_name]
        return payload

    def _build_stats_payload_locked(self) -> dict[str, Any]:
        attempts_payload = {
            token_id: self._serialize_attempt_locked(record)
            for token_id, record in self._attempts.items()
        }
        unattributed = dict(self._unattributed)
        totals = _empty_counters()
        for field_name in AUDIT_COUNTER_FIELDS:
            total = unattributed.get(field_name, 0)
            for record in self._attempts.values():
                total += record.counters.get(field_name, 0)
            totals[field_name] = total
        all_finalized = self._table_state == "ok" and all(
            record.finalized for record in self._attempts.values()
        )
        payload: dict[str, Any] = {
            "schema_version": STATS_SCHEMA_VERSION,
            "loaded_generation": self._last_generation,
            "table_state": self._table_state,
            "totals": totals,
            "attempts": attempts_payload,
            "unattributed": unattributed,
            "finalized": all_finalized,
            "finalized_generation": self._last_generation if all_finalized else None,
        }
        if self._table_error:
            payload["table_error"] = self._table_error
        return payload

    def _write_stats_locked(self) -> None:
        if self.stats_file is None:
            self._dirty = False
            return
        try:
            payload = self._build_stats_payload_locked()
            _atomic_write_json(
                self.stats_file,
                payload,
                mode=0o600,
                temp_prefix=".stats-",
            )
            self._dirty = False
        except OSError:
            # Best-effort: stats persistence must never stop proxying or leak details.
            pass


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
        audit: ProxyAuditController | None = None,
    ) -> None:
        self.upstream = upstream
        self.kev_upstream = kev_upstream
        self.allowed_hosts = allowed_hosts
        self.ssl_context = ssl_context or ssl.create_default_context()
        self.audit = audit
        self.kev_pool: queue.LifoQueue[http.client.HTTPConnection] = queue.LifoQueue(
            maxsize=DEFAULT_KEV_POOL_SIZE
        )
        super().__init__(server_address, handler_cls)
        if self.audit is not None:
            self.audit.start()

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
        if self.audit is not None:
            self.audit.stop()


class _VLLMProxyServerV6(_VLLMProxyServer):
    address_family = socket.AF_INET6

    def server_bind(self) -> None:
        try:
            self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        except OSError:
            pass
        super().server_bind()


class VLLMProxyRequestHandler(BaseHTTPRequestHandler):
    """Strict single-endpoint HTTP/1.1 + SSE reverse-proxy request handler."""

    protocol_version = "HTTP/1.1"
    server: _VLLMProxyServer  # type: ignore[assignment]

    def setup(self) -> None:
        audit = getattr(self.server, "audit", None)
        if audit is not None:
            self.timeout = audit.idle_connection_timeout
        super().setup()
        try:
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass

    def _client_ip(self) -> str:
        raw = self.client_address[0] if self.client_address else ""
        try:
            return _canonical_ip(raw)
        except ValueError:
            return str(raw)

    def _extract_bearer_token(self) -> str | None:
        auth_headers = self.headers.get_all("Authorization") or []
        if len(auth_headers) != 1:
            return None
        value = auth_headers[0].strip()
        if " " not in value:
            return None
        scheme, token = value.split(" ", 1)
        if scheme.lower() != "bearer":
            return None
        token = token.strip()
        return token or None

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

    def _dispatch_other_method(self) -> None:
        if self.server.audit is not None:
            self._handle_proxy_request()
        else:
            self._reject_forbidden()

    def do_GET(self) -> None:
        self._handle_proxy_request()

    def do_POST(self) -> None:
        self._handle_proxy_request()

    def do_CONNECT(self) -> None:
        self._dispatch_other_method()

    def do_HEAD(self) -> None:
        self._dispatch_other_method()

    def do_PUT(self) -> None:
        self._dispatch_other_method()

    def do_DELETE(self) -> None:
        if self.server.kev_upstream is not None or self.server.audit is not None:
            self._handle_proxy_request()
        else:
            self._reject_forbidden()

    def do_PATCH(self) -> None:
        self._dispatch_other_method()

    def do_OPTIONS(self) -> None:
        self._dispatch_other_method()

    def do_TRACE(self) -> None:
        self._dispatch_other_method()

    def __getattr__(self, name: str) -> Any:
        # Reject any non-standard HTTP method (e.g., PROPFIND, MKCOL) with 403.
        if name.startswith("do_"):
            return self._dispatch_other_method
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
                if target.pinned_addrs:
                    conn: http.client.HTTPConnection = _PinnedHTTPSConnection(
                        target.host,
                        target.port,
                        pinned_addrs=target.pinned_addrs,
                        timeout=effective_connect_timeout,
                        context=self.server.ssl_context,
                    )
                else:
                    conn = http.client.HTTPSConnection(
                        target.host,
                        target.port,
                        timeout=effective_connect_timeout,
                        context=self.server.ssl_context,
                    )
            else:
                if target.pinned_addrs:
                    conn = _PinnedHTTPConnection(
                        target.host,
                        target.port,
                        pinned_addrs=target.pinned_addrs,
                        timeout=effective_connect_timeout,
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
        audit = self.server.audit
        if audit is None:
            self._handle_legacy_proxy_request()
        else:
            self._handle_audited_proxy_request(audit)

    def _handle_legacy_proxy_request(self) -> None:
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
        self._forward_request(body=body, is_kev=is_kev, lease=None)

    def _handle_audited_proxy_request(self, audit: ProxyAuditController) -> None:
        client_ip = self._client_ip()
        state = audit.refresh_table()
        if audit.is_shutting_down() or state != "ok":
            self.log_message(
                "REJECT 503 table_state=%s method=%s path=%s",
                "shutting_down" if audit.is_shutting_down() else state,
                self.command,
                self.path,
            )
            self._send_json_error(503, "token table unavailable")
            return

        token = self._extract_bearer_token()
        auth_status, record = audit.authenticate_token(token, client_ip)
        if auth_status != "ok" or record is None:
            if auth_status in {"table_error", "shutting_down"}:
                self._send_json_error(503, "token table unavailable")
                return
            audit.record_rejection(client_ip)
            self.log_message(
                "REJECT 403 reason=%s method=%s path=%s",
                auth_status,
                self.command,
                self.path,
            )
            self._send_json_error(403, "forbidden")
            return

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
            audit.record_rejection(client_ip, record_hint=record)
            self.log_message(
                "REJECT 403 reason=%s method=%s path=%s",
                reason,
                self.command,
                self.path,
            )
            self._send_json_error(403, "forbidden")
            return

        begin_status, lease = audit.begin_request(token, client_ip)
        if begin_status != "ok" or lease is None:
            if begin_status in {"table_error", "shutting_down"}:
                self._send_json_error(503, "token table unavailable")
                return
            audit.record_rejection(client_ip)
            self.log_message(
                "REJECT 403 reason=%s method=%s path=%s",
                begin_status,
                self.command,
                self.path,
            )
            self._send_json_error(403, "forbidden")
            return

        lease.attach_client(self.connection)
        try:
            try:
                body, err_status, err_msg = self._read_request_body()
            except (TimeoutError, OSError, ValueError):
                if not lease.cancelled:
                    lease.count_once("client_disconnect")
                self.close_connection = True
                return
            if err_status is not None or body is None:
                self._send_json_error(err_status or 400, err_msg or "bad request")
                return
            is_kev = reason == "ok_kev" and self.server.kev_upstream is not None
            self._forward_request(body=body, is_kev=is_kev, lease=lease)
        finally:
            lease.release()

    def _is_inference_route(self) -> bool:
        return (self.command.upper(), self.path) in _INFERENCE_ROUTES

    def _forward_request(
        self,
        *,
        body: bytes,
        is_kev: bool,
        lease: _ActiveRequest | None,
    ) -> None:
        if lease is not None:
            lease.count_once("allowed_requests")
            if is_kev:
                lease.count_once("kev_requests")
            lease.add_bytes("bytes_in", len(body))

        cfg = self.server.kev_upstream if is_kev else self.server.upstream
        assert cfg is not None
        upstream_path = f"{cfg.base_prefix}{self.path}"
        client_keepalive = (
            lease is not None and not self.close_connection and self.request_version == "HTTP/1.1"
        )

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
        response_sock: socket.socket | None = None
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
                    if lease is not None:
                        lease.attach_upstream(conn)
                    try:
                        phase = "request"
                        conn.request(
                            self.command,
                            upstream_path,
                            body=req_body,
                            headers=out_headers,
                        )
                        phase = "response"
                        response_sock = conn.sock
                        resp = conn.getresponse()
                        if lease is not None:
                            lease.attach_upstream_socket(response_sock)
                    except (
                        http.client.RemoteDisconnected,
                        http.client.BadStatusLine,
                        http.client.CannotSendRequest,
                        BrokenPipeError,
                        ConnectionResetError,
                    ):
                        # Stale idle keep-alive socket closed by upstream: discard and reconnect once.
                        if lease is not None:
                            lease.detach_upstream(conn)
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
                if lease is not None:
                    lease.attach_upstream(conn)
                phase = "request"
                conn.request(
                    self.command,
                    upstream_path,
                    body=req_body,
                    headers=out_headers,
                )
                phase = "response"
                response_sock = conn.sock
                resp = conn.getresponse()
                if lease is not None:
                    lease.attach_upstream_socket(response_sock)

            # Never follow redirects and never leak upstream Location / hostname.
            if 300 <= resp.status < 400:
                if lease is not None:
                    lease.count_once("rejected_redirect")
                self.log_message(
                    "REJECT_REDIRECT upstream_status=%d method=%s path=%s",
                    resp.status,
                    self.command,
                    self.path,
                )
                self._send_json_error(502, "upstream redirect rejected")
                return

            if lease is not None:
                if resp.status >= 400:
                    lease.count_once("upstream_error")
                elif 200 <= resp.status < 300 and not is_kev and self._is_inference_route():
                    lease.count_once("inference_requests")

            content_type = resp.getheader("Content-Type") or ""
            content_length_raw = resp.getheader("Content-Length")
            is_sse = "text/event-stream" in content_type.lower()
            use_chunked = is_sse or resp.chunked or (content_length_raw is None)
            keep_alive = (
                client_keepalive
                and (lease is None or not lease.cancelled)
                and 200 <= resp.status < 300
            )

            try:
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
                if keep_alive:
                    self.send_header("Connection", "keep-alive")
                else:
                    self.send_header("Connection", "close")
                    self.close_connection = True
                self.end_headers()
                headers_sent = True
            except (BrokenPipeError, ConnectionResetError, OSError, ValueError):
                if lease is not None and not lease.cancelled:
                    lease.count_once("client_disconnect")
                self.log_message("CLIENT_DISCONNECT method=%s path=%s", self.command, self.path)
                self.close_connection = True
                return
            phase = "stream"

            aborted = False
            if use_chunked:
                while True:
                    try:
                        chunk = resp.read1(4096)
                    except TimeoutError:
                        raise
                    except (http.client.HTTPException, OSError, ssl.SSLError, ValueError):
                        if lease is not None and lease.cancelled:
                            self.close_connection = True
                            aborted = True
                            break
                        if lease is not None:
                            lease.count_once("upstream_error")
                        elapsed_ms = int((time.monotonic() - started) * 1000)
                        self.log_message(
                            "UPSTREAM_ERROR phase=%s ms=%d reused=%s method=%s path=%s",
                            phase,
                            elapsed_ms,
                            str(reused).lower(),
                            self.command,
                            self.path,
                        )
                        self.close_connection = True
                        aborted = True
                        break
                    if not chunk:
                        break
                    try:
                        self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii"))
                        self.wfile.write(chunk)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError, ValueError):
                        if lease is not None and not lease.cancelled:
                            lease.count_once("client_disconnect")
                        self.log_message(
                            "CLIENT_DISCONNECT method=%s path=%s", self.command, self.path
                        )
                        self.close_connection = True
                        aborted = True
                        break
                    if lease is not None:
                        lease.add_bytes("bytes_out", len(chunk))
                if not aborted:
                    try:
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError, ValueError):
                        if lease is not None and not lease.cancelled:
                            lease.count_once("client_disconnect")
                        self.log_message(
                            "CLIENT_DISCONNECT method=%s path=%s", self.command, self.path
                        )
                        self.close_connection = True
                        aborted = True
            else:
                while True:
                    try:
                        chunk = resp.read1(65536)
                    except TimeoutError:
                        raise
                    except (http.client.HTTPException, OSError, ssl.SSLError, ValueError):
                        if lease is not None and lease.cancelled:
                            self.close_connection = True
                            aborted = True
                            break
                        if lease is not None:
                            lease.count_once("upstream_error")
                        elapsed_ms = int((time.monotonic() - started) * 1000)
                        self.log_message(
                            "UPSTREAM_ERROR phase=%s ms=%d reused=%s method=%s path=%s",
                            phase,
                            elapsed_ms,
                            str(reused).lower(),
                            self.command,
                            self.path,
                        )
                        self.close_connection = True
                        aborted = True
                        break
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError, ValueError):
                        if lease is not None and not lease.cancelled:
                            lease.count_once("client_disconnect")
                        self.log_message(
                            "CLIENT_DISCONNECT method=%s path=%s", self.command, self.path
                        )
                        self.close_connection = True
                        aborted = True
                        break
                    if lease is not None:
                        lease.add_bytes("bytes_out", len(chunk))
            if aborted:
                return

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
        except TimeoutError:
            if lease is not None and lease.cancelled:
                self.close_connection = True
                return
            if lease is not None:
                lease.count_once("upstream_timeout")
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
            else:
                self.close_connection = True
        except (
            BrokenPipeError,
            ConnectionResetError,
            http.client.HTTPException,
            OSError,
            ssl.SSLError,
        ):
            if lease is not None and lease.cancelled:
                self.close_connection = True
                return
            if lease is not None:
                lease.count_once("upstream_error")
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
            else:
                self.close_connection = True
        finally:
            if lease is not None:
                lease.detach_upstream_socket(response_sock)
            if conn is not None:
                if return_to_pool:
                    if lease is not None:
                        lease.detach_upstream(conn)
                    self.server.release_kev_conn(conn)
                else:
                    if lease is not None:
                        lease.detach_upstream(conn)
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
    audit: ProxyAuditConfig | None = None,
) -> _VLLMProxyServer:
    """Create a configured ThreadingHTTPServer for the single-endpoint vLLM proxy."""
    hosts = {h.strip().lower() for h in (allowed_hosts or ()) if h and h.strip()}
    hosts.update({"localhost", "127.0.0.1", "::1"})
    server_cls: type[_VLLMProxyServer] = (
        _VLLMProxyServerV6 if ":" in str(listen_host) else _VLLMProxyServer
    )
    if audit is not None:
        if not str(audit.tokens_file or "").strip():
            raise ValueError("ProxyAuditConfig.tokens_file is required")
        pinned_upstream = _with_pinned_upstream(
            upstream,
            audit.approved_upstream_addrs,
            field_name="vllm",
        )
        pinned_kev = None
        if kev_upstream is not None:
            kev_raw = (
                audit.approved_kev_upstream_addrs
                if audit.approved_kev_upstream_addrs is not None
                else audit.approved_upstream_addrs
            )
            pinned_kev = _with_pinned_upstream(kev_upstream, kev_raw, field_name="kev")
        audit_controller = ProxyAuditController(
            tokens_file=audit.tokens_file,
            stats_dir=audit.stats_dir,
            revoke_grace_seconds=audit.revoke_grace_seconds,
            table_poll_seconds=audit.table_poll_seconds,
            idle_connection_timeout=audit.idle_connection_timeout,
        )
    else:
        pinned_upstream = upstream
        pinned_kev = kev_upstream
        audit_controller = None
    return server_cls(
        (listen_host, int(listen_port)),
        VLLMProxyRequestHandler,
        upstream=pinned_upstream,
        allowed_hosts=frozenset(hosts),
        ssl_context=ssl_context,
        kev_upstream=pinned_kev,
        audit=audit_controller,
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


def _validate_label_value(name: str, value: str) -> str:
    if not isinstance(value, str) or not value or len(value) > 256:
        raise ValueError(f"Invalid Docker label value for {name}")
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value):
        raise ValueError(f"Invalid Docker label value for {name}")
    return value


def build_docker_mode_label(mode: str = "swebench") -> str:
    _validate_label_value("mode", mode)
    return f"commandinfer.mode={mode}"


def _approved_addrs_env_value(value: str | Iterable[str] | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        return text or None
    items: list[str] = []
    for part in value:
        for item in str(part).split(","):
            stripped = item.strip()
            if stripped:
                items.append(stripped)
    return ",".join(items) or None


def _resolve_mount_owner(paths: list[Path]) -> tuple[int, int] | None:
    if not paths:
        return None
    owners: set[tuple[int, int]] = set()
    for path in paths:
        if not path.exists():
            raise ValueError("proxy control or stats directory does not exist")
        st = path.stat()
        owners.add((st.st_uid, st.st_gid))
    if len(owners) > 1:
        raise ValueError("proxy control and stats directories must share an owner")
    uid, gid = next(iter(owners))
    if uid == 0:
        raise ValueError("proxy control directories must not be owned by UID 0")
    return uid, gid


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
    pids_limit: int = DEFAULT_PIDS_LIMIT,
    mode: str = "swebench",
    drain_id: str | None = None,
    ctrl_dir: Path | str | None = None,
    stats_dir: Path | str | None = None,
    tokens_file: Path | str | None = None,
    require_token_auth: bool = False,
    approved_upstream_addrs: str | Iterable[str] | None = None,
    approved_kev_upstream_addrs: str | Iterable[str] | None = None,
    revoke_grace_seconds: float | None = None,
    container_uid: int | None = None,
    container_gid: int | None = None,
) -> list[str]:
    """Build hardened ``docker create`` argv for the vLLM reverse-proxy sidecar.

    The real ``COMMANDINFER_API_KEY`` is NEVER placed in argv: it is passed via
    value-less ``-e COMMANDINFER_API_KEY`` so Docker inherits it from the
    subprocess environment. Without ``user_agent`` the host's
    ``resolve_host_user_agent()`` is passed to the container.
    """
    if int(pids_limit) <= 0:
        raise ValueError("pids_limit must be > 0")
    if tokens_file is not None and ctrl_dir is not None:
        raise ValueError("tokens_file and ctrl_dir are mutually exclusive")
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
        build_docker_mode_label(mode),
        "--label",
        DOCKER_ROLE_PROXY_LABEL,
    ]
    if drain_id is not None:
        cmd.extend(
            [
                "--label",
                f"{DOCKER_DRAIN_ID_LABEL}={_validate_label_value('drain_id', drain_id)}",
            ]
        )
    if batch_id:
        cmd.extend(["--label", f"{DOCKER_BATCH_LABEL}={batch_id}"])

    ctrl_mount: str | None = None
    tokens_container_path: str | None = None
    stats_mount: str | None = None
    owner_paths: list[Path] = []
    if ctrl_dir is not None:
        ctrl_host = Path(ctrl_dir).resolve()
        if not ctrl_host.is_dir():
            raise ValueError("control directory does not exist")
        owner_paths.append(ctrl_host)
        ctrl_mount = f"{ctrl_host}:{DEFAULT_CTRL_DIR_CONTAINER}:ro"
        tokens_container_path = f"{DEFAULT_CTRL_DIR_CONTAINER}/tokens.json"
    elif tokens_file is not None:
        tokens_host = Path(tokens_file).resolve()
        parent = tokens_host.parent
        if not parent.is_dir():
            raise ValueError("tokens file parent directory does not exist")
        owner_paths.append(parent)
        ctrl_mount = f"{parent}:{DEFAULT_CTRL_DIR_CONTAINER}:ro"
        tokens_container_path = f"{DEFAULT_CTRL_DIR_CONTAINER}/{tokens_host.name}"
    if stats_dir is not None:
        stats_host = Path(stats_dir).resolve()
        if not stats_host.is_dir():
            raise ValueError("stats directory does not exist")
        owner_paths.append(stats_host)
        stats_mount = f"{stats_host}:{DEFAULT_STATS_DIR_CONTAINER}:rw"

    owner = _resolve_mount_owner(owner_paths)
    uid_gid: tuple[int, int] | None
    if container_uid is not None or container_gid is not None:
        if container_uid is None or container_gid is None:
            raise ValueError("container_uid and container_gid must be provided together")
        if int(container_uid) == 0:
            raise ValueError("proxy must not run as UID 0")
        if owner is not None and owner != (int(container_uid), int(container_gid)):
            raise ValueError("container uid/gid must match the control directory owner")
        uid_gid = (int(container_uid), int(container_gid))
    else:
        uid_gid = owner

    cmd.extend(
        [
            "--cap-drop=ALL",
            "--read-only",
            "--security-opt",
            "no-new-privileges:true",
            "--memory",
            memory_limit,
            "--pids-limit",
            str(int(pids_limit)),
        ]
    )
    if uid_gid is not None:
        cmd.extend(["--user", f"{uid_gid[0]}:{uid_gid[1]}"])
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
    if tokens_container_path:
        cmd.extend(["-e", f"VLLM_PROXY_TOKENS_FILE={tokens_container_path}"])
    if stats_mount is not None:
        cmd.extend(["-e", f"VLLM_PROXY_STATS_DIR={DEFAULT_STATS_DIR_CONTAINER}"])
    if require_token_auth:
        cmd.extend(["-e", "VLLM_PROXY_REQUIRE_TOKEN_AUTH=1"])
    approved_env = _approved_addrs_env_value(approved_upstream_addrs)
    if approved_env:
        cmd.extend(["-e", f"VLLM_PROXY_APPROVED_UPSTREAM_ADDRS={approved_env}"])
    approved_kev_env = _approved_addrs_env_value(approved_kev_upstream_addrs)
    if approved_kev_env:
        cmd.extend(["-e", f"VLLM_PROXY_APPROVED_KEV_UPSTREAM_ADDRS={approved_kev_env}"])
    if revoke_grace_seconds is not None:
        cmd.extend(["-e", f"VLLM_PROXY_REVOKE_GRACE_SECONDS={float(revoke_grace_seconds)}"])
    if has_api_key:
        # Value-less -e: inherited from subprocess env, never exposed in CLI argv / ps.
        cmd.extend(["-e", "COMMANDINFER_API_KEY"])
    if ctrl_mount is not None:
        cmd.extend(["-v", ctrl_mount])
    if stats_mount is not None:
        cmd.extend(["-v", stats_mount])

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
    pids_limit: int = DEFAULT_PIDS_LIMIT,
    mode: str = "swebench",
    drain_id: str | None = None,
    ctrl_dir: Path | str | None = None,
    stats_dir: Path | str | None = None,
    tokens_file: Path | str | None = None,
    require_token_auth: bool = False,
    approved_upstream_addrs: str | Iterable[str] | None = None,
    approved_kev_upstream_addrs: str | Iterable[str] | None = None,
    revoke_grace_seconds: float | None = None,
) -> IsolatedProxyHandle:
    """Create an ``--internal`` Docker network and start the hardened vLLM proxy sidecar.

    Uses ``docker create --network bridge`` -> ``docker network connect --alias``
    -> ``docker start`` -> readiness probe so the sidecar bridges external vLLM
    egress and the internal-only task network. Cleans up deterministically on
    any startup error. Without ``user_agent`` the host's ``resolve_host_user_agent()``
    is used.
    """
    build_docker_mode_label(mode)
    if drain_id is not None:
        _validate_label_value("drain_id", drain_id)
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
            build_docker_mode_label(mode),
        ]
        if drain_id is not None:
            net_cmd.extend(["--label", f"{DOCKER_DRAIN_ID_LABEL}={drain_id}"])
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
            pids_limit=pids_limit,
            mode=mode,
            drain_id=drain_id,
            ctrl_dir=ctrl_dir,
            stats_dir=stats_dir,
            tokens_file=tokens_file,
            require_token_auth=require_token_auth,
            approved_upstream_addrs=approved_upstream_addrs,
            approved_kev_upstream_addrs=approved_kev_upstream_addrs,
            revoke_grace_seconds=revoke_grace_seconds,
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


def build_attempt_network_name(tag: str, *, unique_suffix: str | None = None) -> str:
    return build_isolated_network_name(tag, unique_suffix=unique_suffix)


def create_attempt_network(
    tag: str,
    *,
    docker_bin: str = "docker",
    mode: str = "swebench",
    drain_id: str | None = None,
    batch_id: str | None = None,
    unique_suffix: str | None = None,
    timeout: float = 30.0,
) -> str:
    """Create a per-attempt internal Docker network with generic queue labels."""
    build_docker_mode_label(mode)
    if drain_id is not None:
        _validate_label_value("drain_id", drain_id)
    network_name = build_attempt_network_name(tag, unique_suffix=unique_suffix)
    cmd = [
        docker_bin,
        "network",
        "create",
        "--internal",
        "--label",
        MANAGED_BY_LABEL,
        "--label",
        build_docker_mode_label(mode),
    ]
    if drain_id is not None:
        cmd.extend(["--label", f"{DOCKER_DRAIN_ID_LABEL}={drain_id}"])
    if batch_id:
        cmd.extend(["--label", f"{DOCKER_BATCH_LABEL}={batch_id}"])
    cmd.append(network_name)
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        raise RuntimeError("Failed to create attempt Docker network") from None
    if res.returncode != 0:
        raise RuntimeError("Failed to create attempt Docker network")
    return network_name


def connect_container_to_network(
    network_name: str,
    container_name: str,
    *,
    docker_bin: str = "docker",
    alias: str | None = None,
    ipv4_address: str | None = None,
    timeout: float = 30.0,
) -> None:
    cmd = [docker_bin, "network", "connect"]
    if alias:
        cmd.extend(["--alias", alias])
    if ipv4_address:
        try:
            ip_obj = ipaddress.ip_address(ipv4_address)
        except ValueError:
            raise ValueError("Invalid container IPv4 address") from None
        if ip_obj.version != 4:
            raise ValueError("Invalid container IPv4 address")
        cmd.extend(["--ip", str(ip_obj)])
    cmd.extend([network_name, container_name])
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        raise RuntimeError("Failed to connect container to attempt network") from None
    if res.returncode != 0:
        raise RuntimeError("Failed to connect container to attempt network")


def disconnect_container_from_network(
    network_name: str,
    container_name: str,
    *,
    docker_bin: str = "docker",
    force: bool = False,
    timeout: float = 30.0,
) -> bool:
    cmd = [docker_bin, "network", "disconnect"]
    if force:
        cmd.append("-f")
    cmd.extend([network_name, container_name])
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return res.returncode == 0 or "is not connected" in (res.stderr or "").lower()


def remove_attempt_network(
    network_name: str,
    *,
    docker_bin: str = "docker",
    timeout: float = 30.0,
) -> bool:
    try:
        res = subprocess.run(
            [docker_bin, "network", "rm", network_name],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return res.returncode == 0 or "no such network" in (res.stderr or "").lower()


def get_container_ip_on_network(
    container_name: str,
    network_name: str,
    *,
    docker_bin: str = "docker",
    timeout: float = 30.0,
) -> str | None:
    try:
        res = subprocess.run(
            [
                docker_bin,
                "inspect",
                "--format",
                "{{json .NetworkSettings.Networks}}",
                container_name,
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    try:
        networks = json.loads(res.stdout)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(networks, dict):
        return None
    network = networks.get(network_name)
    if not isinstance(network, dict):
        return None
    raw_ip = network.get("IPAddress")
    if not isinstance(raw_ip, str) or not raw_ip.strip():
        return None
    try:
        canonical = _canonical_ip(raw_ip)
    except ValueError:
        return None
    if canonical == "0.0.0.0":
        return None
    return canonical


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
    parser.add_argument(
        "--tokens-file",
        default=os.environ.get("VLLM_PROXY_TOKENS_FILE", ""),
        help="Opt-in host-managed tokens.json control file enabling per-attempt token auth.",
    )
    parser.add_argument(
        "--ctrl-dir",
        default=os.environ.get("VLLM_PROXY_CTRL_DIR", ""),
        help="Opt-in read-only control directory containing tokens.json.",
    )
    parser.add_argument(
        "--require-token-auth",
        action="store_true",
        default=os.environ.get("VLLM_PROXY_REQUIRE_TOKEN_AUTH", "").strip().lower()
        in {"1", "true", "yes"},
        help="Fail closed unless a tokens control file is configured.",
    )
    parser.add_argument(
        "--stats-dir",
        default=os.environ.get("VLLM_PROXY_STATS_DIR", ""),
        help="Opt-in writable directory for atomic stats.json audit output.",
    )
    parser.add_argument(
        "--revoke-grace-seconds",
        type=float,
        default=float(
            os.environ.get("VLLM_PROXY_REVOKE_GRACE_SECONDS", str(DEFAULT_REVOKE_GRACE_SECONDS))
        ),
        help="Grace period for in-flight requests after token revocation or shutdown.",
    )
    parser.add_argument(
        "--table-poll-seconds",
        type=float,
        default=float(
            os.environ.get("VLLM_PROXY_TABLE_POLL_SECONDS", str(DEFAULT_TOKEN_TABLE_POLL_SECONDS))
        ),
        help="Period for monitoring tokens.json changes and revocation finalization.",
    )
    parser.add_argument(
        "--idle-connection-timeout",
        type=float,
        default=float(
            os.environ.get(
                "VLLM_PROXY_IDLE_CONNECTION_TIMEOUT",
                str(DEFAULT_IDLE_CONNECTION_TIMEOUT),
            )
        ),
        help="Idle timeout for kept-alive authenticated client connections.",
    )
    parser.add_argument(
        "--approved-upstream-addrs",
        default=os.environ.get("VLLM_PROXY_APPROVED_UPSTREAM_ADDRS", ""),
        help="Comma-separated approved IP[:port] addresses for auth-enabled upstream pinning.",
    )
    parser.add_argument(
        "--approved-kev-upstream-addrs",
        default=os.environ.get("VLLM_PROXY_APPROVED_KEV_UPSTREAM_ADDRS", ""),
        help="Comma-separated approved IP[:port] addresses for auth-enabled Kev pinning.",
    )
    args = parser.parse_args(argv)

    tokens_file_arg = (args.tokens_file or "").strip()
    ctrl_dir_arg = (args.ctrl_dir or "").strip()
    stats_dir_arg = (args.stats_dir or "").strip()
    require_auth = bool(args.require_token_auth)
    if tokens_file_arg and ctrl_dir_arg:
        sys.stderr.write("[vllm_proxy] --tokens-file and --ctrl-dir are mutually exclusive\n")
        return 2
    if require_auth and not (tokens_file_arg or ctrl_dir_arg):
        sys.stderr.write("[vllm_proxy] --require-token-auth needs --tokens-file or --ctrl-dir\n")
        return 2
    auth_enabled = bool(tokens_file_arg or ctrl_dir_arg or require_auth)
    if not auth_enabled and (
        stats_dir_arg
        or (args.approved_upstream_addrs or "").strip()
        or (args.approved_kev_upstream_addrs or "").strip()
    ):
        sys.stderr.write("[vllm_proxy] audit options require --tokens-file or --ctrl-dir\n")
        return 2
    if args.revoke_grace_seconds < 0:
        sys.stderr.write("[vllm_proxy] --revoke-grace-seconds must be >= 0\n")
        return 2
    if args.table_poll_seconds <= 0:
        sys.stderr.write("[vllm_proxy] --table-poll-seconds must be > 0\n")
        return 2
    if args.idle_connection_timeout <= 0:
        sys.stderr.write("[vllm_proxy] --idle-connection-timeout must be > 0\n")
        return 2

    audit_config: ProxyAuditConfig | None = None
    if auth_enabled:
        tokens_path = Path(ctrl_dir_arg) / "tokens.json" if ctrl_dir_arg else Path(tokens_file_arg)
        audit_config = ProxyAuditConfig(
            tokens_file=tokens_path,
            stats_dir=Path(stats_dir_arg) if stats_dir_arg else None,
            revoke_grace_seconds=args.revoke_grace_seconds,
            table_poll_seconds=args.table_poll_seconds,
            idle_connection_timeout=args.idle_connection_timeout,
            approved_upstream_addrs=(args.approved_upstream_addrs or "").strip() or None,
            approved_kev_upstream_addrs=(args.approved_kev_upstream_addrs or "").strip() or None,
        )

    api_key = os.environ.get("COMMANDINFER_API_KEY", "")
    kev_upstream: UpstreamConfig | None = None
    try:
        upstream = parse_upstream_url(
            args.upstream,
            api_key=api_key,
            user_agent=args.user_agent,
            timeout=args.upstream_timeout,
            allow_local_http=args.allow_local_upstream,
        )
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
            audit=audit_config,
        )
    except ValueError as exc:
        sys.stderr.write(f"[vllm_proxy] startup error: {exc}\n")
        return 2

    def _shutdown_handler(_signum: int, _frame: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, _shutdown_handler)
        signal.signal(signal.SIGINT, _shutdown_handler)

    sys.stderr.write(
        f"[vllm_proxy] Listening on {args.listen_host}:{args.listen_port} "
        f"(allowed_hosts={sorted(server.allowed_hosts)}, auth={'set' if api_key else 'none'}, "
        f"token_auth={'on' if audit_config is not None else 'off'})\n"
    )
    sys.stderr.flush()
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        if server.audit is not None:
            server.audit.finalize_for_shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
