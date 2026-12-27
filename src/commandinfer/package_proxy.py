#!/usr/bin/env python3
"""Package-registry relay for attempts that may download packages while they work.

The relay is a second sidecar next to ``vllm_proxy.py``.  It holds no key and reads
no environment variable.  Only the Python standard library is used, plus the
connection and control-file helpers of ``vllm_proxy.py``, which must sit in the same
folder: both files are mounted read-only into a ``python:3.12-slim`` container and
started with ``python3 -B -u /app/package_proxy.py``.

What passes (list version 1, exact host names):

* ``http_proxy`` form (absolute URL, port 80): the Debian and Ubuntu archives.
* ``/pypi/simple/<name>/``: the PyPI index page of one project, fetched over https.
  The file URLs in the page are rewritten to ``/pypi/files/...`` of this relay.
* ``/pypi/files/<path>``: a file that an index page showed to the same attempt, or its
  ``.metadata``, fetched over https from ``files.pythonhosted.org``.

Everything else is refused with 403: ``CONNECT``, methods other than GET and HEAD,
request bodies, queries, other hosts and ports, ambiguous path encodings, blocked
names and clients that are not registered.  Redirects are followed inside the relay and
every hop is checked again; a refused hop is a 502.  A name must resolve to a public
address, and the connection goes to that address.

There is no network control port.  The host registers and revokes ``(attempt, IP)``
pairs in ``attempts.json`` of a control folder that is mounted read-only.  The relay
answers in ``status.json`` of the status folder, next to one JSONL request log per
attempt.  A revocation cuts every connection of the attempt at once, idle ones
included, and drops the state that the attempt had built up.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import http.client
import ipaddress
import json
import os
import re
import signal
import socket
import socketserver
import ssl
import struct
import sys
import threading
import time
import zlib
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any
from urllib.parse import unquote_to_bytes

if __package__:
    from commandinfer import vllm_proxy as _vp
else:  # Run as a file: load the neighbour by path, which also works with ``python -I``.
    import importlib.util

    _spec = importlib.util.spec_from_file_location(
        "vllm_proxy", Path(__file__).resolve().with_name("vllm_proxy.py")
    )
    if _spec is None or _spec.loader is None:
        raise ImportError("vllm_proxy.py must be next to package_proxy.py")
    _vp = importlib.util.module_from_spec(_spec)
    sys.modules["vllm_proxy"] = _vp
    _spec.loader.exec_module(_vp)

REGISTRY_LIST_VERSION = 1
APT_HOSTS: frozenset[str] = frozenset(
    {
        "deb.debian.org",
        "security.debian.org",
        "archive.ubuntu.com",
        "security.ubuntu.com",
        "ports.ubuntu.com",
    }
)
PYPI_INDEX_HOST = "pypi.org"
PYPI_FILES_HOST = "files.pythonhosted.org"
# Compared with the lower-case letters and digits of a name, as a prefix.
BLOCKED_NAME_PREFIXES: tuple[str, ...] = ("terminalbench", "tbench", "harbor")

DEFAULT_PACKAGE_PROXY_ALIAS = "ci-package-proxy"
DEFAULT_PACKAGE_PROXY_PORT = 8080
DEFAULT_MAX_ATTEMPTS = 8
INDEX_PREFIX = "/pypi/simple/"
FILES_PREFIX = "/pypi/files"

ATTEMPTS_FILE = "attempts.json"
STATUS_FILE = "status.json"
REQUEST_LOG_DIR = "requests"
UNREGISTERED_LOG = "unregistered.jsonl"
ATTEMPTS_SCHEMA_VERSION = 1
STATUS_SCHEMA_VERSION = 1

POLL_SECONDS = 0.1
# A control file that cannot be read keeps the last table for this long. Then the
# relay fails closed: it cuts every connection and refuses every request.
TABLE_GRACE_SECONDS = 2.0
# A table that contradicts the last one is no read error: there is no grace for it.
_CONTRADICTIONS = frozenset({"generation_regression", "generation_content_mismatch"})
TABLE_READ_ATTEMPTS = 5
RESOLVE_CACHE_SECONDS = 30.0
MAX_ADDRESSES = 4
MAX_UNREGISTERED_CONNECTIONS = 32
UNREGISTERED_LOG_BYTES = 1024 * 1024
INDEX_SLOTS = 2
IO_CHUNK = 64 * 1024
MAX_LOGGED_URL = 2048
# Files of many parts exist (one for 64 KiB); empty parts must not cost time without end.
MAX_GZIP_MEMBERS = 10_000
_GZIP_PIECE_BYTES = 1024
USER_AGENT = "CommandInfer"

_MIB = 1024 * 1024
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_RESPONSE_HEADERS: tuple[str, ...] = (
    "Content-Type",
    "Content-Encoding",
    "Content-Range",
    "Accept-Ranges",
    "Last-Modified",
    "ETag",
    "Cache-Control",
    "Expires",
    "Date",
    "Age",
    "Retry-After",
)
# The body of an index page is rewritten, so its validators no longer describe it.
_INDEX_RESPONSE_HEADERS: tuple[str, ...] = ("Last-Modified", "Cache-Control", "Date", "Age")
_INDEX_ERROR_HEADERS: tuple[str, ...] = (*_INDEX_RESPONSE_HEADERS, "Retry-After")

_TOKEN_RE = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+\Z")
_VISIBLE_RE = re.compile(r"[\x21-\x7e]+\Z")
_PRINTABLE_RE = re.compile(r"[\x20-\x7e]*\Z")
_URL_RE = re.compile(r"([A-Za-z][A-Za-z0-9+.-]*)://([^/?#]*)([^?#]*)(\?[^#]*)?(#.*)?\Z")
_BAD_PERCENT_RE = re.compile(r"%(?![0-9A-Fa-f]{2})")
_PROJECT_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]{0,198}[A-Za-z0-9])?\Z")
_RANGE_RE = re.compile(r"bytes=(?:[0-9]{1,18}-[0-9]{0,18}|-[0-9]{1,18})\Z")
_ANCHOR_RE = re.compile(r"""<a\s(?:[^>"']|"[^"]*"|'[^']*')*+>""", re.IGNORECASE)
_ATTRIBUTE_RE = re.compile(r"""([^\s"'>/=]+)(?:\s*=\s*("[^"]*"|'[^']*'|[^\s"'>]+))?""")


@dataclass(frozen=True)
class RelayLimits:
    """Limits of one attempt. Sizes are in bytes and times in seconds."""

    max_connections: int = 16
    max_total_bytes: int = 2 * 1024 * _MIB
    max_response_bytes: int = 1024 * _MIB
    max_index_bytes: int = 16 * _MIB
    max_index_files: int = 200_000
    max_head_bytes: int = 32 * 1024
    max_redirects: int = 5
    max_log_bytes: int = 8 * _MIB
    connect_timeout: float = 15.0  # per address, and again for the TLS handshake
    idle_timeout: float = 60.0
    max_request_seconds: float = 1800.0

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if item.type == "int":
                if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                    raise ValueError(f"{item.name} must be a positive integer")
            else:
                _vp._validate_finite_seconds(item.name, value)


def container_limits(
    max_attempts: int = DEFAULT_MAX_ATTEMPTS, limits: RelayLimits | None = None
) -> dict[str, int]:
    """Return ``pids_limit`` and ``memory_mb`` for the sidecar container.

    Every connection has one thread. An attempt can hold ``max_connections`` served
    connections and as many that only receive a 503.
    """
    limits = limits or RelayLimits()
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
        raise ValueError("max_attempts must be a positive integer")
    connections = max_attempts * limits.max_connections * 2
    index_mb = max(1, limits.max_index_bytes // _MIB)
    return {
        "pids_limit": connections + MAX_UNREGISTERED_CONNECTIONS + 32,
        "memory_mb": 256 + INDEX_SLOTS * index_mb * 10 + max_attempts * 64 + connections,
    }


def build_attempt_environment(
    *,
    proxy_host: str = DEFAULT_PACKAGE_PROXY_ALIAS,
    proxy_port: int = DEFAULT_PACKAGE_PROXY_PORT,
    no_proxy_hosts: Iterable[str],
) -> dict[str, str]:
    """Return the variables that point apt, curl, pip and uv at the relay.

    ``no_proxy_hosts`` names the inference proxy. The caller must apply the result
    over the image's and the user's own values.
    """
    base = f"http://{proxy_host}:{proxy_port}"
    direct: list[str] = []
    for host in (*no_proxy_hosts, proxy_host, "localhost", "127.0.0.1", "::1"):
        if not host or not _VISIBLE_RE.match(host) or "," in host:
            raise ValueError("invalid no_proxy host")
        if host not in direct:
            direct.append(host)
    index = f"{base}{INDEX_PREFIX}"
    env = {
        "PIP_INDEX_URL": index,
        "PIP_TRUSTED_HOST": proxy_host,
        "UV_DEFAULT_INDEX": index,
        "UV_INDEX_URL": index,  # uv releases before UV_DEFAULT_INDEX
        "UV_CONCURRENT_DOWNLOADS": "8",  # the default of 50 exceeds max_connections
        "UV_PYTHON_DOWNLOADS": "never",
    }
    for name, value in (
        ("http_proxy", base),
        ("https_proxy", base),
        ("no_proxy", ",".join(direct)),
    ):
        env[name] = value
        env[name.upper()] = value
    return env


# ---------------------------------------------------------------------------
# Rules: names, paths, destinations, addresses
# ---------------------------------------------------------------------------


class _Refused(Exception):
    """A request that ends with an error response of the relay itself."""

    def __init__(self, reason: str, status: int = 403, *, close: bool = False) -> None:
        super().__init__(reason)
        self.reason = reason
        self.status = status
        self.close = close


class _ClientGone(Exception):
    """The client went away while the relay was answering."""


@dataclass(frozen=True)
class Target:
    """One checked upstream request."""

    kind: str  # "apt", "index" or "file"
    host: str
    path: str  # as sent upstream
    decoded_path: str  # as judged

    @property
    def scheme(self) -> str:
        return "http" if self.kind == "apt" else "https"

    @property
    def port(self) -> int:
        return 80 if self.kind == "apt" else 443

    @property
    def url(self) -> str:
        return f"{self.scheme}://{self.host}{self.path}"


def is_blocked_name(name: str) -> bool:
    """Tell whether a project, file or path segment name belongs to the benchmark."""
    return re.sub(r"[^a-z0-9]", "", name.lower()).startswith(BLOCKED_NAME_PREFIXES)


def decode_path(raw: str) -> str:
    """Percent-decode a path exactly once, or refuse it when its meaning is ambiguous."""
    if not raw.startswith("/") or not _VISIBLE_RE.match(raw) or "\\" in raw:
        raise _Refused("bad_path")
    if "?" in raw:
        raise _Refused("query_not_allowed")
    if "#" in raw:
        raise _Refused("bad_path")
    if _BAD_PERCENT_RE.search(raw) or re.search(r"%(?:25|2f|5c)", raw, re.IGNORECASE):
        raise _Refused("bad_path_encoding")
    try:
        decoded = unquote_to_bytes(raw).decode("utf-8")
    except UnicodeDecodeError:
        raise _Refused("bad_path_encoding") from None
    if any(ord(char) < 0x20 or 0x7F <= ord(char) < 0xA0 for char in decoded):
        raise _Refused("bad_path_encoding")
    if any(segment in {".", ".."} for segment in decoded.split("/")):
        raise _Refused("dot_segment")
    return decoded


def _split_url(url: str) -> tuple[str, str, int | None, str]:
    """Split an absolute URL into scheme, host, port and path; no userinfo, no query."""
    match = _URL_RE.match(url) if _VISIBLE_RE.match(url) else None
    if match is None:
        raise _Refused("bad_url")
    scheme, authority, path, query, fragment = match.groups()
    if query is not None:
        raise _Refused("query_not_allowed")
    if fragment is not None or "@" in authority:
        raise _Refused("bad_url")
    if authority.startswith("["):
        raise _Refused("ip_literal")
    host, colon, port_text = authority.partition(":")
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        raise _Refused("ip_literal")
    if colon and not re.fullmatch(r"[0-9]{1,5}", port_text):
        raise _Refused("port_not_allowed")
    return scheme.lower(), host.lower(), int(port_text) if colon else None, path or "/"


def _check_destination(url: str, scheme: str, hosts: Iterable[str], port: int) -> tuple[str, str]:
    got_scheme, host, got_port, path = _split_url(url)
    if host not in hosts:
        raise _Refused("host_not_allowed")
    if got_scheme != scheme:
        raise _Refused("scheme_not_allowed")
    if got_port not in (None, port):
        raise _Refused("port_not_allowed")
    return host, path


def apt_target(url: str) -> Target:
    host, path = _check_destination(url, "http", APT_HOSTS, 80)
    decoded = decode_path(path)
    if any(is_blocked_name(segment) for segment in decoded.split("/")):
        raise _Refused("blocked_name")
    return Target("apt", host, path, decoded)


def index_target(path: str) -> Target:
    """Check ``/simple/<name>/``; the name is sent upstream in its normalized form."""
    decoded = decode_path(path)
    match = re.fullmatch(r"/simple/([^/]+)/", decoded)
    if match is None or not _PROJECT_RE.match(match.group(1)):
        raise _Refused("path_not_allowed")
    name = re.sub(r"[-_.]+", "-", match.group(1)).lower()
    if is_blocked_name(name):
        raise _Refused("blocked_name")
    normalized = f"/simple/{name}/"
    return Target("index", PYPI_INDEX_HOST, normalized, normalized)


def file_target(path: str, shown_paths: Iterable[str]) -> Target:
    """Check a file path against the paths that index pages showed to the attempt."""
    decoded = decode_path(path)
    file_path = decoded.removesuffix(".metadata")
    if is_blocked_name(file_path.rsplit("/", 1)[-1]):
        raise _Refused("blocked_name")
    if decoded not in shown_paths and file_path not in shown_paths:
        raise _Refused("file_not_in_index")
    return Target("file", PYPI_FILES_HOST, path, decoded)


def _networks(*values: str) -> tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]:
    return tuple(ipaddress.ip_network(value) for value in values)


_IPV4_NOT_PUBLIC = _networks(
    "0.0.0.0/8",
    "10.0.0.0/8",
    "100.64.0.0/10",
    "127.0.0.0/8",
    "169.254.0.0/16",
    "172.16.0.0/12",
    "192.0.0.0/24",
    "192.0.2.0/24",
    "192.31.196.0/24",
    "192.52.193.0/24",
    "192.88.99.0/24",
    "192.168.0.0/16",
    "192.175.48.0/24",
    "198.18.0.0/15",
    "198.51.100.0/24",
    "203.0.113.0/24",
    "224.0.0.0/3",
)
# Only 2000::/3 is public at all. That leaves out loopback, IPv4-mapped (::ffff:0:0/96),
# NAT64 (64:ff9b::/96 and 64:ff9b:1::/48), unique local, link-local and multicast.
_IPV6_GLOBAL = ipaddress.ip_network("2000::/3")
_IPV6_NOT_PUBLIC = _networks(
    "2001::/23",  # Teredo, ORCHID, benchmarking and other protocol assignments
    "2001:db8::/32",
    "2002::/16",  # 6to4
    "2620:4f:8000::/48",
    "3fff::/20",
)


def is_public_ip(text: str) -> bool:
    """Tell whether an address is an ordinary public one.

    The ranges are written out because ``ipaddress.is_global`` changed between Python
    patch releases. Forms that embed an IPv4 address are refused whatever they embed.
    """
    try:
        address = ipaddress.ip_address(text)
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv4Address):
        return not any(address in network for network in _IPV4_NOT_PUBLIC)
    if address.scope_id is not None or address not in _IPV6_GLOBAL:
        return False
    return not any(address in network for network in _IPV6_NOT_PUBLIC)


# ---------------------------------------------------------------------------
# Index pages
# ---------------------------------------------------------------------------


def _relay_file_url(url: str, base: str, shown: set[str]) -> str | None:
    """Return the relay URL for a PyPI file URL and add its path to ``shown``."""
    address, hash_mark, fragment = url.partition("#")
    try:
        _, path = _check_destination(address, "https", (PYPI_FILES_HOST,), 443)
        decoded = decode_path(path)
    except _Refused:
        return None  # left as it is; the relay will not serve it
    shown.add(decoded)
    return f"{base}{FILES_PREFIX}{path}{hash_mark}{fragment}"


def rewrite_index(body: bytes, content_type: str, base: str) -> tuple[bytes, set[str]]:
    """Point the file URLs of an index page at the relay; change nothing else."""
    media_type = content_type.partition(";")[0].strip().lower()
    shown: set[str] = set()
    try:
        text = body.decode("utf-8")
        if media_type in {"application/json", "application/vnd.pypi.simple.v1+json"}:
            page = json.loads(text)
            if not isinstance(page, dict) or not isinstance(page.get("files"), list):
                raise ValueError("no files")
            for item in page["files"]:
                if isinstance(item, dict) and isinstance(item.get("url"), str):
                    item["url"] = _relay_file_url(item["url"], base, shown) or item["url"]
            return json.dumps(page, ensure_ascii=False).encode("utf-8"), shown
    except (ValueError, RecursionError):
        raise _Refused("bad_index", 502) from None
    if media_type not in {"text/html", "application/vnd.pypi.simple.v1+html"}:
        raise _Refused("bad_index_type", 502)

    def rewrite_anchor(anchor: re.Match[str]) -> str:
        tag = anchor.group(0)
        for attribute in _ATTRIBUTE_RE.finditer(tag, 2):
            if attribute.group(1).lower() != "href" or attribute.group(2) is None:
                continue
            new_url = _relay_file_url(html.unescape(attribute.group(2).strip("\"'")), base, shown)
            if new_url is None:
                return tag
            quoted = f'"{html.escape(new_url)}"'
            return tag[: attribute.start(2)] + quoted + tag[attribute.end(2) :]
        return tag

    return _ANCHOR_RE.sub(rewrite_anchor, text).encode("utf-8"), shown


def _decompress(body: bytes, encoding: str, limit: int) -> bytes:
    encoding = encoding.strip().lower()
    if encoding in {"", "identity"}:
        return body
    if encoding not in {"gzip", "x-gzip"}:
        raise _Refused("bad_index_encoding", 502)
    # Small pieces: a decoder copies what is left of its input at the end of its member.
    source, position, plain = memoryview(body), 0, bytearray()
    for _member in range(MAX_GZIP_MEMBERS):
        decoder = zlib.decompressobj(wbits=31)
        while not decoder.eof:
            piece = source[position : position + _GZIP_PIECE_BYTES]
            if not piece:
                raise _Refused("bad_index_encoding", 502)
            try:
                plain += decoder.decompress(piece, limit + 1 - len(plain))
            except zlib.error:
                raise _Refused("bad_index_encoding", 502) from None
            if len(plain) > limit:
                raise _Refused("index_too_large", 502)
            position += len(piece) - len(decoder.unused_data)
        if position == len(body):
            return bytes(plain)
    raise _Refused("bad_index_encoding", 502)


# ---------------------------------------------------------------------------
# Control table: host side
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AttemptEntry:
    job_id: str
    attempt: int
    container_ip: str

    @property
    def key(self) -> tuple[str, int]:
        return (self.job_id, self.attempt)


@dataclass(frozen=True)
class AttemptTable:
    generation: int
    entries: tuple[AttemptEntry, ...]


def _checked_entry(job_id: Any, attempt: Any, container_ip: Any) -> AttemptEntry:
    if not isinstance(job_id, str) or not job_id or len(job_id) > 512:
        raise _vp.TokenTableError("invalid_job_id")
    if not _vp._is_int_not_bool(attempt) or attempt < 0:
        raise _vp.TokenTableError("invalid_attempt")
    try:
        return AttemptEntry(job_id, attempt, _vp._canonical_ip(container_ip))
    except ValueError:
        raise _vp.TokenTableError("invalid_container_ip") from None


def _parse_attempt_table(raw: bytes) -> AttemptTable:
    try:
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=_vp._json_object_no_duplicates)
    except _vp.TokenTableError:
        raise
    except ValueError:
        raise _vp.TokenTableError("invalid_attempts_json") from None
    if not isinstance(data, dict) or data.get("schema_version") != ATTEMPTS_SCHEMA_VERSION:
        raise _vp.TokenTableError("unsupported_attempts_schema")
    generation = data.get("generation")
    rows = data.get("attempts")
    if not _vp._is_int_not_bool(generation) or generation < 0 or not isinstance(rows, list):
        raise _vp.TokenTableError("invalid_attempts_table")
    entries: list[AttemptEntry] = []
    for row in rows:
        if not isinstance(row, dict):
            raise _vp.TokenTableError("invalid_attempts_table")
        entries.append(
            _checked_entry(row.get("job_id"), row.get("attempt"), row.get("container_ip"))
        )
    if len({entry.key for entry in entries}) != len(entries):
        raise _vp.TokenTableError("duplicate_attempt")
    if len({entry.container_ip for entry in entries}) != len(entries):
        raise _vp.TokenTableError("duplicate_container_ip")
    return AttemptTable(generation, tuple(entries))


def read_attempt_table(ctrl_dir: Path | str) -> AttemptTable:
    """Read ``attempts.json``, with short retries while the host replaces it."""
    path = Path(ctrl_dir) / ATTEMPTS_FILE
    for remaining in reversed(range(TABLE_READ_ATTEMPTS)):
        _vp._refresh_directory_entry(path)
        try:
            return _parse_attempt_table(path.read_bytes())
        except (OSError, _vp.TokenTableError) as exc:
            if not remaining:
                if isinstance(exc, _vp.TokenTableError):
                    raise
                missing = isinstance(exc, FileNotFoundError)
                reason = "attempts_file_missing" if missing else "attempts_file_unreadable"
                raise _vp.TokenTableError(reason) from None
        time.sleep(_vp.TOKENS_RETRY_SECONDS)
    raise AssertionError("unreachable")


def _write_attempt_table(path: Path, table: AttemptTable) -> None:
    payload = {
        "schema_version": ATTEMPTS_SCHEMA_VERSION,
        "generation": table.generation,
        "updated_at": _vp._utc_now_iso(),
        "attempts": [
            {
                "job_id": entry.job_id,
                "attempt": entry.attempt,
                "container_ip": entry.container_ip,
            }
            for entry in table.entries
        ],
    }
    _vp._atomic_write_json(path, payload, temp_prefix=".attempts-")


def initialize_control_dir(ctrl_dir: Path | str) -> None:
    """Create the control folder with an empty table; keep a table that exists."""
    path = Path(ctrl_dir) / ATTEMPTS_FILE
    with _vp._locked_tokens_file(path):
        if not path.exists():
            _write_attempt_table(path, AttemptTable(0, ()))


def register_package_attempt(
    ctrl_dir: Path | str, *, job_id: str, attempt: int, container_ip: str
) -> int:
    """Allow one ``(attempt, IP)`` pair and return the new table generation."""
    entry = _checked_entry(job_id, attempt, container_ip)
    path = Path(ctrl_dir) / ATTEMPTS_FILE
    with _vp._locked_tokens_file(path):
        table = read_attempt_table(ctrl_dir) if path.exists() else AttemptTable(0, ())
        if any(entry.key == other.key for other in table.entries):
            raise _vp.TokenTableError("duplicate_attempt")
        if any(entry.container_ip == other.container_ip for other in table.entries):
            raise _vp.TokenTableError("duplicate_container_ip")
        table = AttemptTable(table.generation + 1, (*table.entries, entry))
        _write_attempt_table(path, table)
        return table.generation


def revoke_package_attempt(
    ctrl_dir: Path | str, *, job_id: str, attempt: int, container_ip: str
) -> int:
    """Remove one ``(attempt, IP)`` pair and return the generation to wait for.

    Revoking a pair that is not in the table changes nothing, so every exit path of a
    caller can revoke. The same attempt with another IP is an error.
    """
    entry = _checked_entry(job_id, attempt, container_ip)
    path = Path(ctrl_dir) / ATTEMPTS_FILE
    with _vp._locked_tokens_file(path):
        table = read_attempt_table(ctrl_dir)
        found = next((other for other in table.entries if other.key == entry.key), None)
        if found is None:
            return table.generation
        if found != entry:
            raise _vp.TokenTableError("container_ip_mismatch")
        rest = tuple(other for other in table.entries if other != entry)
        table = AttemptTable(table.generation + 1, rest)
        _write_attempt_table(path, table)
        return table.generation


def read_package_proxy_status(status_dir: Path | str) -> dict[str, Any] | None:
    """Return the relay's last status, or ``None`` when there is no usable one."""
    path = Path(status_dir) / STATUS_FILE
    _vp._refresh_directory_entry(path)
    try:
        status = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return None
    if not isinstance(status, dict) or status.get("schema_version") != STATUS_SCHEMA_VERSION:
        return None
    return status


def _wait_for_attempt(
    status_dir: Path | str,
    generation: int,
    entry: AttemptEntry,
    timeout: float,
    accept: Callable[[dict[str, Any] | None], bool],
    goal: str,
) -> dict[str, Any] | None:
    deadline = time.monotonic() + timeout
    while True:
        status = read_package_proxy_status(status_dir)
        if (
            status is not None
            and status.get("table_state") == "ok"
            and status.get("loaded_generation", -1) >= generation
        ):
            row = next(
                (
                    row
                    for row in status.get("attempts", [])
                    if (row["job_id"], row["attempt"]) == entry.key
                ),
                None,
            )
            if row is not None and row["container_ip"] != entry.container_ip:
                raise _vp.TokenTableError("container_ip_mismatch")
            if accept(row):
                return row
        if time.monotonic() >= deadline:
            raise TimeoutError(f"the package proxy did not confirm that the attempt is {goal}")
        time.sleep(0.02)


def wait_for_attempt_registered(
    status_dir: Path | str,
    *,
    generation: int,
    job_id: str,
    attempt: int,
    container_ip: str,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Wait until the relay serves the pair. An attempt cannot be registered twice."""
    entry = _checked_entry(job_id, attempt, container_ip)
    row = _wait_for_attempt(
        status_dir,
        generation,
        entry,
        timeout,
        lambda row: row is not None and row["state"] == "active",
        "registered",
    )
    assert row is not None
    return row


def wait_for_attempt_disconnected(
    status_dir: Path | str,
    *,
    generation: int,
    job_id: str,
    attempt: int,
    container_ip: str,
    timeout: float = 10.0,
) -> dict[str, Any] | None:
    """Wait until the revocation is loaded and no connection of the attempt is left.

    Returns the final counts, or ``None`` when the relay never saw the attempt. Raises
    ``TimeoutError`` otherwise: the caller must then not go on to scoring.
    """
    entry = _checked_entry(job_id, attempt, container_ip)
    return _wait_for_attempt(
        status_dir,
        generation,
        entry,
        timeout,
        lambda row: row is None or bool(row["finalized"]),
        "disconnected",
    )


# ---------------------------------------------------------------------------
# Relay state
# ---------------------------------------------------------------------------


def attempt_log_name(job_id: str, attempt: int) -> str:
    """File name of an attempt's request log; safe and unique for any job id."""
    readable = re.sub(r"[^A-Za-z0-9._-]+", "-", job_id)[:60].strip(".-") or "job"
    digest = hashlib.sha256(job_id.encode("utf-8", "surrogatepass")).hexdigest()[:12]
    return f"{readable}-{digest}-{attempt}.jsonl"


class _RequestLog:
    """Bounded JSONL file plus counts that continue after the file is full."""

    def __init__(self, path: Path, max_bytes: int) -> None:
        self.path = path
        self._max_bytes = max_bytes
        self._lock = threading.Lock()
        self._size = 0
        self.truncated = False
        self.write_errors = 0
        self.requests = 0
        self.bytes_down = 0
        self.outcomes = {"allowed": 0, "refused": 0, "failed": 0, "cut": 0}
        self.reasons: dict[str, int] = {}

    def add(self, entry: Mapping[str, Any]) -> None:
        line = (json.dumps(entry, sort_keys=True) + "\n").encode("ascii")
        with self._lock:
            self.requests += 1
            self.outcomes[entry["outcome"]] += 1
            if entry["reason"]:
                self.reasons[entry["reason"]] = self.reasons.get(entry["reason"], 0) + 1
            if self.truncated or self._size + len(line) > self._max_bytes:
                self.truncated = True
                return
            try:
                flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
                with open(os.open(self.path, flags, 0o600), "ab") as handle:
                    handle.write(line)
                self._size += len(line)
            except OSError:
                self.write_errors += 1

    def add_bytes(self, amount: int) -> int:
        with self._lock:
            self.bytes_down += amount
            return self.bytes_down

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "requests": self.requests,
                **self.outcomes,
                "reasons": dict(self.reasons),
                "bytes_down": self.bytes_down,
                "log_file": f"{REQUEST_LOG_DIR}/{self.path.name}",
                "log_truncated": self.truncated,
                "log_write_errors": self.write_errors,
            }


@dataclass(eq=False)
class _Attempt:
    entry: AttemptEntry
    generation: int
    log: _RequestLog
    active: bool = True
    shown_paths: set[str] = field(default_factory=set)
    connections: set[_Connection] = field(default_factory=set)


class _Connection(_vp._ActiveRequest):
    """One client connection, bound for life to the attempt that opened it.

    The base class tracks the client and upstream sockets, so ``cut()`` from another
    thread interrupts a read, a connect or a TLS handshake.
    """

    def __init__(
        self, registry: RelayRegistry, record: _Attempt | None, sock: socket.socket, client_ip: str
    ) -> None:
        super().__init__(registry, record)
        self.client_ip = client_ip
        self.refusal: tuple[str, int] | None = None
        self.deadline = float("inf")
        self.expired = False
        self.attach_client(sock)

    def is_active(self) -> bool:
        return not self.is_cancelled_or_cut()

    def cut(self) -> None:
        if self.client_sock is not None:
            _reset_on_close(self.client_sock)
        super().cut()


def _reset_on_close(sock: socket.socket) -> None:
    """Drop unsent data at close, so that the client cannot take it for a complete body."""
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    except (OSError, ValueError):
        pass


class RelayRegistry:
    """Registered attempts, their connections and the status file."""

    def __init__(
        self,
        *,
        ctrl_dir: Path | str,
        status_dir: Path | str,
        limits: RelayLimits,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    ) -> None:
        self.limits = limits
        self._ctrl_dir = Path(ctrl_dir)
        self._status_dir = _vp._open_real_directory(Path(status_dir))
        self._log_dir = _vp._open_real_directory(self._status_dir / REQUEST_LOG_DIR)
        self._max_connections = max_attempts * limits.max_connections * 2
        self._lock = threading.RLock()
        self._reload_lock = threading.Lock()
        self._stop = threading.Event()
        self._stopped = False
        self._table: AttemptTable | None = None
        self._table_error: str | None = "attempts_file_missing"
        self._bad_since = float("-inf")
        self._attempts: dict[tuple[str, int], _Attempt] = {}
        self._by_ip: dict[str, _Attempt] = {}
        self._connections: set[_Connection] = set()
        self._dropped_connections = 0
        self.unregistered_log = _RequestLog(
            self._log_dir / UNREGISTERED_LOG, UNREGISTERED_LOG_BYTES
        )
        self.reload()
        self._write_status(self._status_locked())
        self._thread = threading.Thread(target=self._monitor, name="package-relay", daemon=True)
        self._thread.start()

    # -- control table

    def reload(self) -> None:
        with self._reload_lock:
            try:
                table = read_attempt_table(self._ctrl_dir)
                error = None
            except _vp.TokenTableError as exc:
                table, error = None, str(exc)
            with self._lock:
                if table is not None and self._table is not None:
                    if table.generation < self._table.generation:
                        error = "generation_regression"
                    elif table.generation == self._table.generation and table != self._table:
                        error = "generation_content_mismatch"
                if error is None:
                    assert table is not None
                    self._table_error = None
                    if table != self._table:
                        self._apply_locked(table)
                    return
                if self._table_error is None:
                    self._bad_since = time.monotonic()
                self._table_error = error
                if not self._usable_locked():
                    for connection in self._connections:
                        connection.cut()

    def _usable_locked(self) -> bool:
        if self._stopped or self._table is None:
            return False
        if self._table_error is None:
            return True
        if self._table_error in _CONTRADICTIONS:
            return False
        return time.monotonic() - self._bad_since < TABLE_GRACE_SECONDS

    def _apply_locked(self, table: AttemptTable) -> None:
        wanted = set(table.entries)
        for record in self._attempts.values():
            if record.active and record.entry not in wanted:
                record.active = False
                del self._by_ip[record.entry.container_ip]
                record.shown_paths = set()
                for connection in record.connections:
                    connection.cut()
        for entry in table.entries:
            # A revoked attempt stays revoked: its limits and its log must not restart.
            if entry.key in self._attempts:
                continue
            log = _RequestLog(
                self._log_dir / attempt_log_name(*entry.key), self.limits.max_log_bytes
            )
            record = _Attempt(entry, table.generation, log)
            self._attempts[entry.key] = record
            self._by_ip[entry.container_ip] = record
        self._table = table

    # -- connections

    def admit(self, sock: socket.socket, client_ip: str) -> _Connection | None:
        """Track a new connection; ``None`` means that it must be closed unanswered."""
        with self._lock:
            current = client_ip in self._by_ip and self._table_error is None
        if not current:
            self.reload()  # the table may be newer than the last poll
        with self._lock:
            # The grace is for the connections that are open; a new one needs a good table.
            usable = self._usable_locked() and self._table_error is None
            record = self._by_ip.get(client_ip) if usable else None
            connection = _Connection(self, record, sock, client_ip)
            if record is None:
                connection.refusal = ("not_registered" if usable else "control_unavailable", 403)
                count = sum(1 for other in self._connections if other.record is None)
                full = self._stopped or count >= MAX_UNREGISTERED_CONNECTIONS
            else:
                limit = self.limits.max_connections
                count = len(record.connections)
                if count >= limit:
                    connection.refusal = ("too_many_connections", 503)
                full = count >= 2 * limit or len(self._connections) >= (
                    self._max_connections + MAX_UNREGISTERED_CONNECTIONS
                )
            if full:
                self._dropped_connections += 1
                return None
            connection.deadline = time.monotonic() + self.limits.idle_timeout
            self._connections.add(connection)
            if record is not None:
                record.connections.add(connection)
            return connection

    def release(self, connection: _Connection) -> None:
        with self._lock:
            self._connections.discard(connection)
            if connection.record is not None:
                connection.record.connections.discard(connection)

    def add_shown_paths(self, record: _Attempt, paths: set[str]) -> None:
        with self._lock:
            if not record.active:
                return
            new = paths - record.shown_paths
            if len(record.shown_paths) + len(new) > self.limits.max_index_files:
                raise _Refused("too_many_index_files", 502)
            record.shown_paths |= new

    # -- monitor and status

    def _monitor(self) -> None:
        previous: dict[str, Any] | None = None
        while not self._stop.wait(POLL_SECONDS):
            try:
                self.reload()
                now = time.monotonic()
                with self._lock:
                    for connection in self._connections:
                        if now >= connection.deadline and connection.is_active():
                            connection.expired = True
                            connection.cut()
                    current = self._status_locked()
                if current != previous and self._write_status(current):
                    previous = current
            except Exception as exc:  # the monitor must survive, or revocation stops working
                sys.stderr.write(f"[package_proxy] monitor error: {type(exc).__name__}\n")

    def _status_locked(self) -> dict[str, Any]:
        return {
            "schema_version": STATUS_SCHEMA_VERSION,
            "registry_list_version": REGISTRY_LIST_VERSION,
            "loaded_generation": self._table.generation if self._table is not None else -1,
            "table_state": "ok" if self._table_error is None else "unavailable",
            "table_error": self._table_error,
            "stopped": self._stopped,
            "dropped_connections": self._dropped_connections,
            "unregistered": self.unregistered_log.snapshot(),
            "attempts": [
                {
                    "job_id": record.entry.job_id,
                    "attempt": record.entry.attempt,
                    "container_ip": record.entry.container_ip,
                    "generation": record.generation,
                    "state": "active" if record.active else "revoked",
                    "open_connections": len(record.connections),
                    "finalized": not record.active and not record.connections,
                    **record.log.snapshot(),
                }
                for record in self._attempts.values()
            ],
        }

    def _write_status(self, payload: Mapping[str, Any]) -> bool:
        try:
            _vp._atomic_write_json(self._status_dir / STATUS_FILE, payload, temp_prefix=".status-")
        except OSError:
            return False
        return True

    def close(self) -> None:
        """Cut every connection, wait for its log line and write the last status."""
        self._stop.set()
        self._thread.join(timeout=5.0)
        # So that the last status knows a revocation that no poll has seen.
        self.reload()
        with self._lock:
            self._stopped = True
            for record in self._attempts.values():
                record.active = False
                record.shown_paths = set()
            self._by_ip.clear()
            for connection in self._connections:
                connection.cut()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with self._lock:
                if not self._connections:
                    break
            time.sleep(0.01)
        with self._lock:
            payload = self._status_locked()
        self._write_status(payload)


# ---------------------------------------------------------------------------
# Upstream
# ---------------------------------------------------------------------------

Resolve = Callable[[str, int], Iterable[str]]
Dial = Callable[
    [Target, "tuple[tuple[str, int], ...]", float, _Connection], http.client.HTTPConnection
]


def _system_resolve(host: str, port: int) -> list[str]:
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return [str(info[4][0]) for info in infos]


class _PublicResolver:
    """Resolve the few allowed names; only public addresses come out.

    ``getaddrinfo`` cannot be interrupted, so it runs in a helper thread, at most one
    per name, and a caller stops waiting as soon as its connection is cut.
    """

    def __init__(self, resolve: Resolve) -> None:
        self._resolve = resolve
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[float, list[str]]] = {}
        self._running: dict[str, tuple[threading.Event, list[list[str]]]] = {}

    def _run(self, host: str, port: int, done: threading.Event, result: list[list[str]]) -> None:
        found: list[str] = []
        try:
            found = list(self._resolve(host, port))
        except Exception:
            pass  # an empty answer is reported as a failed lookup
        with self._lock:
            result.append(found)
            if found:
                self._cache[host] = (time.monotonic() + RESOLVE_CACHE_SECONDS, found)
            del self._running[host]
        done.set()

    def addresses(
        self, host: str, port: int, timeout: float, connection: _Connection
    ) -> tuple[tuple[str, int], ...]:
        with self._lock:
            expires, found = self._cache.get(host, (0.0, []))
            running = None
            if time.monotonic() >= expires:
                running = self._running.get(host)
                if running is None:
                    running = self._running[host] = (threading.Event(), [])
                    worker = threading.Thread(
                        target=self._run, args=(host, port, *running), daemon=True
                    )
                    try:
                        worker.start()
                    except RuntimeError:  # no thread left
                        del self._running[host]
                        raise _Refused("dns_failed", 502) from None
        if running is not None:
            done, result = running
            deadline = time.monotonic() + timeout
            while not done.wait(0.05):
                if not connection.is_active():
                    raise _vp._RequestCancelled("request cancelled during name lookup")
                if time.monotonic() >= deadline:
                    raise _Refused("dns_failed", 502)
            found = result[0]
        if not found:
            raise _Refused("dns_failed", 502)
        public = [(ip, port) for ip in dict.fromkeys(found) if is_public_ip(ip)]
        if not public:
            raise _Refused("non_public_address", 502)
        return tuple(sorted(public, key=_vp._is_ipv6_pair)[:MAX_ADDRESSES])


def _pinned_dialer(ssl_context: ssl.SSLContext) -> Dial:
    def dial(
        target: Target,
        addresses: tuple[tuple[str, int], ...],
        timeout: float,
        connection: _Connection,
    ) -> http.client.HTTPConnection:
        options: dict[str, Any] = {
            "pinned_addrs": addresses,
            "timeout": timeout,
            "lease": connection,
        }
        if target.scheme == "https":
            return _vp._PinnedHTTPSConnection(
                target.host, target.port, context=ssl_context, **options
            )
        return _vp._PinnedHTTPConnection(target.host, target.port, **options)

    return dial


# ---------------------------------------------------------------------------
# Client side
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Request:
    method: str
    url: str
    version: str
    headers: Mapping[str, list[str]]

    def header(self, name: str) -> str | None:
        """Return a header to pass on; a repeated or unprintable one is refused."""
        values = self.headers.get(name.lower(), [])
        if not values:
            return None
        if len(values) > 1 or not _PRINTABLE_RE.match(values[0]):
            raise _Refused("bad_header")
        return values[0]

    @property
    def keep_alive(self) -> bool:
        tokens = {
            token.strip().lower()
            for name in ("connection", "proxy-connection")
            for value in self.headers.get(name, [])
            for token in value.split(",")
        }
        if "close" in tokens:
            return False
        return self.version == "HTTP/1.1" or "keep-alive" in tokens


def _loggable_url(url: str) -> str:
    """Remove userinfo, query and fragment, which may carry a secret, and bound the length.

    The URL may be malformed.  When a "?" or "#" comes before the first "/" after the scheme
    and there is an "@" too, nobody can say where the secret ends, so all of it goes.
    """
    match = re.match(r"(?:[^/?#@]*//)?", url)
    assert match is not None
    start, rest = match[0], url[match.end() :]
    end = re.search(r"[/?#]", rest)
    if end is not None and end[0] != "/" and "@" in rest:
        return start[:MAX_LOGGED_URL] + "<redacted>"
    userinfo, at, _host = (rest if end is None else rest[: end.start()]).rpartition("@")
    if at:
        rest = "<redacted>@" + rest[len(userinfo) + 1 :]
    kept = re.split(r"[?#]", rest, maxsplit=1)[0]
    mark = rest[len(kept) : len(kept) + 1]
    return (start + kept)[:MAX_LOGGED_URL] + (f"{mark}<redacted>" if mark else "")


class _ClientHandler:
    """Serve the requests of one connection in order (pipelining included)."""

    def __init__(self, server: PackageProxyServer, connection: _Connection) -> None:
        self._server = server
        self._registry = server.registry
        self._limits = server.registry.limits
        self._connection = connection
        assert connection.client_sock is not None
        self._sock: socket.socket = connection.client_sock
        self._sock.settimeout(self._limits.idle_timeout)
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._reader = self._sock.makefile("rb", IO_CHUNK)
        self._keep_alive = True
        self._response_started = False

    def run(self) -> None:
        with self._reader:
            while self._keep_alive and self._connection.is_active():
                self._connection.deadline = time.monotonic() + self._limits.idle_timeout
                entry: dict[str, Any] = {
                    "method": None,
                    "url": None,
                    "status": None,
                    "bytes": 0,
                    "sha256": None,
                    "range": None,
                    "content_range": None,
                    "redirects": [],
                    "outcome": "allowed",
                    "reason": None,
                }
                self._response_started = False
                request: _Request | None = None
                completed = False
                try:
                    request = self._read_request(entry)
                    if request is None:
                        return
                    self._connection.deadline = time.monotonic() + self._limits.max_request_seconds
                    self._keep_alive = request.keep_alive
                    self._answer(request, entry)
                    completed = True
                except _Refused as refusal:
                    self._refuse(request, entry, refusal)
                except _ClientGone:
                    self._keep_alive = False
                    if self._connection.is_active():
                        entry.update(outcome="failed", reason="client_disconnect")
                except Exception as exc:
                    # Closing a socket under a running call can surface as nearly any
                    # exception, so whether the connection was cut decides first.
                    if request is None and isinstance(exc, OSError):
                        if self._connection.is_active():
                            entry.update(outcome="failed", reason="client_disconnect")
                        return  # else _log() records why the connection was cut
                    known = isinstance(exc, (OSError, http.client.HTTPException))
                    timed_out = isinstance(exc, TimeoutError)
                    reason = "upstream_timeout" if timed_out else "upstream_error"
                    self._refuse(
                        request, entry, _Refused(reason if known else "internal_error", 502)
                    )
                finally:
                    if entry["method"] is not None:
                        self._log(entry, completed)

    # -- request

    def _read_line(self, budget: int) -> bytes:
        line = self._reader.readline(budget + 1)
        if len(line) > budget:
            raise _Refused("head_too_large", close=True)
        return line

    def _read_request(self, entry: dict[str, Any]) -> _Request | None:
        budget = self._limits.max_head_bytes
        line = self._read_line(budget)
        if line == b"\r\n":  # allowed before a request line
            line = self._read_line(budget)
        if not line:
            return None
        entry.update(method="?", url="")
        budget -= len(line)
        parts = line.decode("latin-1").removesuffix("\r\n").split(" ")
        if not line.endswith(b"\r\n") or len(parts) != 3 or not _TOKEN_RE.match(parts[0]):
            raise _Refused("bad_request", close=True)
        method, url, version = parts
        entry.update(method=method[:32], url=_loggable_url(url))
        if version not in {"HTTP/1.0", "HTTP/1.1"} or not _VISIBLE_RE.match(url):
            raise _Refused("bad_request", close=True)
        headers: dict[str, list[str]] = {}
        while True:
            line = self._read_line(budget)
            budget -= len(line)
            if line == b"\r\n":
                break
            name, colon, value = line.decode("latin-1").partition(":")
            if not line.endswith(b"\r\n") or not colon or not _TOKEN_RE.match(name):
                raise _Refused("bad_request", close=True)
            headers.setdefault(name.lower(), []).append(value.strip(" \t\r\n"))
        return _Request(method, url, version, headers)

    def _answer(self, request: _Request, entry: dict[str, Any]) -> None:
        connection = self._connection
        if connection.refusal is not None:
            reason, status = connection.refusal
            raise _Refused(reason, status, close=True)
        if request.method == "CONNECT":
            raise _Refused("connect_not_allowed", close=True)
        if request.method not in {"GET", "HEAD"}:
            raise _Refused("method_not_allowed", close=True)
        if "transfer-encoding" in request.headers or any(
            value != "0" for value in request.headers.get("content-length", [])
        ):
            raise _Refused("body_not_allowed", close=True)
        record: _Attempt = connection.record
        if record.log.bytes_down >= self._limits.max_total_bytes:
            raise _Refused("download_budget")
        if not request.url.startswith("/"):
            self._relay_body(request, apt_target(request.url), entry)
            return
        base = self._own_base(request)
        if request.url.startswith(INDEX_PREFIX):
            self._relay_index(request, index_target(request.url.removeprefix("/pypi")), base, entry)
        elif request.url.startswith(f"{FILES_PREFIX}/"):
            path = request.url.removeprefix(FILES_PREFIX)
            self._relay_body(request, file_target(path, record.shown_paths), entry)
        else:
            decode_path(request.url)  # for a precise reason in the log
            raise _Refused("path_not_allowed")

    def _own_base(self, request: _Request) -> str:
        """Return ``http://<Host>`` after checking that the client means this relay."""
        host = request.header("Host") or ""
        name, colon, port = host.partition(":")
        own_port = str(self._server.server_address[1])
        if name.lower() not in self._server.allowed_hosts or (colon and port != own_port):
            raise _Refused("bad_host_header")
        if not colon and own_port != "80":
            host = f"{name}:{own_port}"  # else the client would look for the files on port 80
        return f"http://{host}"

    # -- upstream

    def _fetch(
        self, method: str, target: Target, headers: Mapping[str, str], entry: dict[str, Any]
    ) -> http.client.HTTPResponse:
        connection = self._connection
        for _ in range(self._limits.max_redirects + 1):
            timeout = self._limits.connect_timeout
            addresses = self._server.resolver.addresses(
                target.host, target.port, timeout, connection
            )
            upstream = self._server.dial(target, addresses, timeout, connection)
            upstream.connect()
            upstream.sock.settimeout(self._limits.idle_timeout)
            upstream.putrequest(method, target.path, skip_host=True, skip_accept_encoding=True)
            upstream.putheader("Host", target.host)
            upstream.putheader("User-Agent", USER_AGENT)
            for name, value in headers.items():
                upstream.putheader(name, value)
            upstream.putheader("Connection", "close")
            upstream.endheaders()
            response = upstream.getresponse()
            if response.status not in _REDIRECT_STATUSES:
                if response.status < 200 or (300 <= response.status < 400) != (
                    response.status == 304
                ):
                    raise _Refused("bad_upstream_status", 502)
                return response
            location = response.headers.get_all("Location") or []
            self._close_upstream(response)
            target = self._redirect_target(target, location)
            entry["redirects"].append(_loggable_url(target.url))
        raise _Refused("too_many_redirects", 502)

    def _redirect_target(self, current: Target, location: list[str]) -> Target:
        """Apply every rule again to a redirect. It must stay within the same kind."""
        if len(location) != 1:
            raise _Refused("redirect_refused:bad_url", 502)
        url = location[0].strip(" \t")
        if url.startswith("//"):
            url = f"{current.scheme}:{url}"
        elif url.startswith("/"):
            url = f"{current.scheme}://{current.host}{url}"
        try:
            if current.kind == "apt":
                return apt_target(url)
            _, path = _check_destination(url, "https", (current.host,), 443)
            if current.kind == "index":
                return index_target(path)
            return file_target(path, self._connection.record.shown_paths)
        except _Refused as refusal:
            raise _Refused(f"redirect_refused:{refusal.reason}", 502) from None

    def _close_upstream(self, response: http.client.HTTPResponse | None = None) -> None:
        sock = self._connection.upstream_sock
        if sock is not None:
            self._connection.detach_upstream_socket(sock)
            _vp._close_socket(sock)
        if response is not None:
            response.close()

    def _check_not_cut(self) -> None:
        # A socket that another thread closed reads like the normal end of a body.
        if not self._connection.is_active():
            raise _vp._RequestCancelled("request cancelled while reading")

    def _count_download(self, amount: int) -> None:
        if self._connection.record.log.add_bytes(amount) > self._limits.max_total_bytes:
            raise _Refused("download_budget")

    # -- responses

    def _relay_index(
        self, request: _Request, target: Target, base: str, entry: dict[str, Any]
    ) -> None:
        # HEAD also fetches the page: only the rewritten page has the right length.
        headers = {"Accept": request.header("Accept") or "*/*", "Accept-Encoding": "gzip"}
        modified_since = request.header("If-Modified-Since")
        if modified_since is not None:
            headers["If-Modified-Since"] = modified_since
        response = self._fetch("GET", target, headers, entry)
        passed = self._response_headers(response, _INDEX_RESPONSE_HEADERS)
        if response.status != 200:
            entry["status"] = response.status
            passed = self._response_headers(response, _INDEX_ERROR_HEADERS)
            message = b"" if response.status == 304 else b"the index did not return a page\n"
            self._send(request, response.status, passed, message)
            return
        limit = self._limits.max_index_bytes
        raw = bytearray()
        length = self._declared_length(response)
        if length is not None and length > limit:
            raise _Refused("index_too_large", 502)
        while chunk := response.read1(IO_CHUNK):
            self._count_download(len(chunk))
            raw += chunk
            if len(raw) > limit:
                raise _Refused("index_too_large", 502)
        self._check_not_cut()
        if length is not None and len(raw) != length:
            raise _Refused("upstream_truncated", 502)
        while not self._server.index_slots.acquire(timeout=0.05):
            if not self._connection.is_active():
                raise _vp._RequestCancelled("request cancelled while waiting")
        try:
            page = _decompress(bytes(raw), response.getheader("Content-Encoding") or "", limit)
            content_type = response.getheader("Content-Type") or ""
            if not _PRINTABLE_RE.match(content_type):
                raise _Refused("bad_index_type", 502)
            rewritten, shown = rewrite_index(page, content_type, base)
        finally:
            self._server.index_slots.release()
        self._registry.add_shown_paths(self._connection.record, shown)
        # The log describes the page as PyPI sent it, so that runs can be compared.
        # An answer to HEAD has no body, as with the package files.
        entry["status"] = 200
        if request.method != "HEAD":
            entry.update(bytes=len(page), sha256=hashlib.sha256(page).hexdigest())
        self._send(request, 200, [("Content-Type", content_type), *passed], rewritten)

    def _relay_body(self, request: _Request, target: Target, entry: dict[str, Any]) -> None:
        """Pass a package file or an apt file on without changing a byte."""
        headers = {"Accept": request.header("Accept") or "*/*", "Accept-Encoding": "identity"}
        for name in ("Range", "If-Range", "If-Modified-Since"):
            value = request.header(name)
            if value is not None:
                headers[name] = value
        if "Range" in headers and not _RANGE_RE.match(headers["Range"]):
            # Several ranges or another unit: a server may ignore the header.
            del headers["Range"]
            headers.pop("If-Range", None)
        entry["range"] = headers.get("Range")
        response = self._fetch(request.method, target, headers, entry)
        entry["status"] = response.status
        passed = self._response_headers(response, _RESPONSE_HEADERS)
        entry["content_range"] = dict(passed).get("Content-Range")
        length = self._declared_length(response)
        if request.method == "HEAD" or response.status in {204, 304}:
            if length is not None and response.status not in {204, 304}:
                passed.append(("Content-Length", str(length)))
            self._send_head(response.status, passed)
            return
        if length is not None:
            if length > self._limits.max_response_bytes:
                raise _Refused("response_too_large", 502)
            if self._connection.record.log.bytes_down + length > self._limits.max_total_bytes:
                raise _Refused("download_budget")
            passed.append(("Content-Length", str(length)))
        chunked = length is None and request.version == "HTTP/1.1"
        if chunked:
            passed.append(("Transfer-Encoding", "chunked"))
        elif length is None:
            self._keep_alive = False
        self._send_head(response.status, passed)
        digest = hashlib.sha256()
        while chunk := response.read1(IO_CHUNK):
            self._count_download(len(chunk))
            if entry["bytes"] + len(chunk) > self._limits.max_response_bytes:
                raise _Refused("response_too_large", 502)
            self._write(b"%x\r\n%b\r\n" % (len(chunk), chunk) if chunked else chunk)
            digest.update(chunk)
            entry["bytes"] += len(chunk)
        self._check_not_cut()
        if length is not None and entry["bytes"] != length:
            raise _Refused("upstream_truncated", 502)
        if chunked:
            self._write(b"0\r\n\r\n")
        entry["sha256"] = digest.hexdigest()

    @staticmethod
    def _declared_length(response: http.client.HTTPResponse) -> int | None:
        values = response.headers.get_all("Content-Length") or []
        if not values or response.chunked:
            return None
        if len(values) > 1 or not re.fullmatch(r"[0-9]{1,18}", values[0].strip()):
            raise _Refused("bad_upstream_length", 502)
        return int(values[0])

    @staticmethod
    def _response_headers(
        response: http.client.HTTPResponse, names: Iterable[str]
    ) -> list[tuple[str, str]]:
        passed = []
        for name in names:
            value = response.getheader(name)
            if value is not None and _PRINTABLE_RE.match(value):
                passed.append((name, value))
        return passed

    def _write(self, data: bytes) -> None:
        try:
            self._sock.sendall(data)
        except (OSError, ValueError):
            raise _ClientGone from None

    def _send_head(
        self, status: int, headers: Iterable[tuple[str, str]], body: bytes = b""
    ) -> None:
        lines = [f"HTTP/1.1 {status} {http.client.responses.get(status, 'Unknown')}"]
        lines += [f"{name}: {value}" for name, value in headers]
        lines.append(f"Connection: {'keep-alive' if self._keep_alive else 'close'}")
        self._response_started = True
        self._write("\r\n".join([*lines, "", ""]).encode("latin-1") + body)

    def _send(
        self,
        request: _Request | None,
        status: int,
        headers: Iterable[tuple[str, str]],
        body: bytes,
    ) -> None:
        if status == 304:
            self._send_head(status, headers)
            return
        no_body = request is not None and request.method == "HEAD"
        length = ("Content-Length", str(len(body)))
        self._send_head(status, [*headers, length], b"" if no_body else body)

    def _refuse(self, request: _Request | None, entry: dict[str, Any], refusal: _Refused) -> None:
        if not self._connection.is_active():
            self._keep_alive = False
            return  # _log() records why the connection was cut
        entry["reason"] = refusal.reason
        entry["outcome"] = "failed" if refusal.status == 502 else "refused"
        if self._response_started:
            # The status is out already. Only a reset tells the client that the body is
            # not complete.
            _reset_on_close(self._sock)
            self._keep_alive = False
            return
        entry["status"] = refusal.status
        if refusal.close:
            self._keep_alive = False
        headers = [("Content-Type", "text/plain; charset=utf-8")]
        if refusal.status == 503:
            headers.append(("Retry-After", "1"))
        body = f"commandinfer package proxy: {refusal.reason}\n".encode()
        try:
            self._send(request, refusal.status, headers, body)
            if refusal.close:
                self._drain()
        except _ClientGone:
            self._keep_alive = False

    def _drain(self) -> None:
        """Read a little of an unwanted body, so that closing does not reset the answer."""
        try:
            self._sock.shutdown(socket.SHUT_WR)
            self._sock.settimeout(0.5)
            for _ in range(16):
                if not self._sock.recv(IO_CHUNK):
                    return
        except (OSError, ValueError):
            pass

    def _log(self, entry: dict[str, Any], completed: bool) -> None:
        self._close_upstream()
        connection = self._connection
        if not completed and entry["reason"] is None:
            entry["outcome"] = "cut"
            entry["reason"] = "time_limit" if connection.expired else "revoked"
        entry["time"] = _vp._utc_now_iso()
        if connection.record is None:
            entry["client_ip"] = connection.client_ip
            self._registry.unregistered_log.add(entry)
        else:
            connection.record.log.add(entry)


class PackageProxyServer(socketserver.TCPServer):
    allow_reuse_address = True
    request_queue_size = _vp.PROXY_LISTEN_BACKLOG

    def __init__(
        self,
        address: tuple[str, int],
        *,
        registry: RelayRegistry,
        allowed_hosts: frozenset[str],
        resolver: _PublicResolver,
        dial: Dial,
    ) -> None:
        self.registry = registry
        self.allowed_hosts = allowed_hosts
        self.resolver = resolver
        self.dial = dial
        self.index_slots = threading.BoundedSemaphore(INDEX_SLOTS)
        super().__init__(address, socketserver.BaseRequestHandler)

    def process_request(self, request: Any, client_address: Any) -> None:
        connection = self.registry.admit(request, _vp._canonical_ip(client_address[0]))
        if connection is None:
            self.shutdown_request(request)
            return
        try:
            threading.Thread(target=self._serve, args=(connection, request), daemon=True).start()
        except RuntimeError:  # no thread left
            self.registry.release(connection)
            self.shutdown_request(request)

    def _serve(self, connection: _Connection, request: socket.socket) -> None:
        try:
            _ClientHandler(self, connection).run()
        except Exception as exc:
            if connection.is_active():
                sys.stderr.write(f"[package_proxy] connection error: {type(exc).__name__}\n")
        finally:
            self.shutdown_request(request)
            self.registry.release(connection)

    def server_close(self) -> None:
        super().server_close()
        self.registry.close()


def create_package_proxy_server(
    *,
    ctrl_dir: Path | str,
    status_dir: Path | str,
    listen_host: str = "0.0.0.0",
    listen_port: int = DEFAULT_PACKAGE_PROXY_PORT,
    allowed_hosts: Iterable[str] = (DEFAULT_PACKAGE_PROXY_ALIAS,),
    limits: RelayLimits | None = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    resolve: Resolve | None = None,
    dial: Dial | None = None,
) -> PackageProxyServer:
    """Create the relay.

    ``resolve`` and ``dial`` exist for tests in this process. The command line has no
    option for them, so a running sidecar always uses the system resolver, the public
    address check and verified TLS.
    """
    limits = limits or RelayLimits()
    container_limits(max_attempts, limits)  # validates max_attempts
    registry = RelayRegistry(
        ctrl_dir=ctrl_dir, status_dir=status_dir, limits=limits, max_attempts=max_attempts
    )
    names = {host.strip().lower() for host in allowed_hosts if host.strip()}
    try:
        return PackageProxyServer(
            (listen_host, listen_port),
            registry=registry,
            allowed_hosts=frozenset(names | {"localhost", "127.0.0.1"}),
            resolver=_PublicResolver(resolve or _system_resolve),
            dial=dial or _pinned_dialer(ssl.create_default_context()),
        )
    except BaseException:
        registry.close()
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Package-registry relay for isolated attempts.")
    parser.add_argument(
        "--ctrl-dir", required=True, help="Folder with attempts.json, written by the host."
    )
    parser.add_argument(
        "--status-dir", required=True, help="Writable folder for status.json and request logs."
    )
    parser.add_argument("--listen-host", default="0.0.0.0")
    parser.add_argument("--listen-port", type=int, default=DEFAULT_PACKAGE_PROXY_PORT)
    parser.add_argument(
        "--allowed-hosts",
        default=DEFAULT_PACKAGE_PROXY_ALIAS,
        help="Comma-separated names under which clients reach the relay.",
    )
    parser.add_argument("--max-attempts", type=int, default=DEFAULT_MAX_ATTEMPTS)
    for item in fields(RelayLimits):
        parser.add_argument(
            f"--{item.name.replace('_', '-')}",
            type=int if item.type == "int" else float,
            default=item.default,
            help="Limit of one attempt (default: %(default)s).",
        )
    args = parser.parse_args(argv)
    try:
        server = create_package_proxy_server(
            ctrl_dir=args.ctrl_dir,
            status_dir=args.status_dir,
            listen_host=args.listen_host,
            listen_port=args.listen_port,
            allowed_hosts=args.allowed_hosts.split(","),
            limits=RelayLimits(
                **{item.name: getattr(args, item.name) for item in fields(RelayLimits)}
            ),
            max_attempts=args.max_attempts,
        )
    except ValueError as exc:
        sys.stderr.write(f"[package_proxy] startup error: {exc}\n")
        return 2
    except OSError as exc:
        sys.stderr.write(f"[package_proxy] startup io error: {type(exc).__name__}\n")
        return 2

    def stop(_signum: int, _frame: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
    sys.stderr.write(f"[package_proxy] Listening on port {server.server_address[1]}\n")
    sys.stderr.flush()
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
