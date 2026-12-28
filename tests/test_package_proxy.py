"""Tests of the package-registry relay (Issue #146).

The only upstream is a fake registry on 127.0.0.1. Name lookup and the connection are
replaced through constructor arguments, which the command line does not offer.
"""

from __future__ import annotations

import gzip
import hashlib
import http.client
import io
import json
import os
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import threading
import time
import zipfile
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from commandinfer import package_proxy as pp
from commandinfer import vllm_proxy

PUBLIC_IP = "151.101.2.132"
DEB = b"!<arch>\n" + bytes(range(256)) * 40
FILE_PATH = "/packages/aa/bb/cc/demo-1.0-py3-none-any.whl"
JOB = {"job_id": "tb/hello world", "attempt": 1, "container_ip": "127.0.0.1"}
SIMPLE_JSON = "application/vnd.pypi.simple.v1+json"


def _wheel() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as wheel:
        wheel.writestr("demo.py", "VALUE = 1\n")
        wheel.writestr(
            "demo-1.0.dist-info/METADATA", "Metadata-Version: 2.1\nName: demo\nVersion: 1.0\n"
        )
        wheel.writestr(
            "demo-1.0.dist-info/WHEEL",
            "Wheel-Version: 1.0\nGenerator: t\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        )
        wheel.writestr(
            "demo-1.0.dist-info/RECORD",
            "demo.py,,\ndemo-1.0.dist-info/METADATA,,\n"
            "demo-1.0.dist-info/WHEEL,,\ndemo-1.0.dist-info/RECORD,,\n",
        )
    return buffer.getvalue()


WHEEL = _wheel()
METADATA = b"Metadata-Version: 2.1\nName: demo\nVersion: 1.0\n"


def _index_json(*urls: str) -> dict[str, Any]:
    return {
        "meta": {"api-version": "1.1"},
        "name": "demo",
        "versions": ["1.0"],
        "files": [
            {
                "filename": url.rsplit("/", 1)[-1],
                "url": url,
                "hashes": {"sha256": hashlib.sha256(WHEEL).hexdigest()},
                "yanked": "because <reasons>",
                "core-metadata": {"sha256": hashlib.sha256(METADATA).hexdigest()},
            }
            for url in urls
        ],
    }


class FakeRegistry:
    """One loopback HTTP server that plays every upstream host."""

    def __init__(self) -> None:
        self.hits: list[dict[str, Any]] = []
        self.routes: dict[str, Callable[[BaseHTTPRequestHandler], None]] = {}
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                key = f"{self.headers['Host']}{self.path}"
                headers = {name.lower(): value for name, value in self.headers.items()}
                owner.hits.append({"key": key, "method": self.command, "headers": headers})
                self.close_connection = True
                owner.routes.get(key, reply(404, b"missing"))(self)

            do_HEAD = do_GET

        class Server(ThreadingHTTPServer):
            daemon_threads = True
            request_queue_size = 128

            def handle_error(self, request: Any, client_address: Any) -> None:
                return  # the relay cuts connections on purpose

            def server_bind(self) -> None:
                import socketserver

                socketserver.TCPServer.server_bind(self)
                self.server_name, self.server_port = self.server_address[:2]

        self._server = Server(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


def reply(
    status: int, body: bytes = b"", length: bool = True, **headers: str
) -> Callable[[BaseHTTPRequestHandler], None]:
    def respond(handler: BaseHTTPRequestHandler) -> None:
        handler.send_response(status)
        for name, value in headers.items():
            handler.send_header(name.replace("_", "-"), value)
        if length and "Content_Length" not in headers:
            handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        if handler.command != "HEAD":
            handler.wfile.write(body)

    return respond


def serve_file(body: bytes) -> Callable[[BaseHTTPRequestHandler], None]:
    """A file with Last-Modified, single ranges and conditional requests."""

    def respond(handler: BaseHTTPRequestHandler) -> None:
        common = {"Last_Modified": "Mon, 01 Jan 2024 00:00:00 GMT", "Accept_Ranges": "bytes"}
        if handler.headers.get("If-Modified-Since"):
            reply(304, length=False, **common)(handler)
            return
        wanted = handler.headers.get("Range")
        if wanted:
            first, _, last = wanted.removeprefix("bytes=").partition("-")
            start, stop = int(first), int(last or len(body) - 1) + 1
            content_range = f"bytes {start}-{stop - 1}/{len(body)}"
            reply(206, body[start:stop], Content_Range=content_range, **common)(handler)
            return
        reply(200, body, **common)(handler)

    return respond


class Relay:
    def __init__(self, tmp_path: Path, registry: FakeRegistry, **limits: Any) -> None:
        self.ctrl = tmp_path / "ctrl"
        self.status_dir = tmp_path / "status"
        self.addresses: dict[str, list[str]] = {}
        self.resolved: list[str] = []
        self.dialled: list[tuple[pp.Target, tuple[tuple[str, int], ...]]] = []
        pp.initialize_control_dir(self.ctrl)

        def resolve(host: str, port: int) -> list[str]:
            self.resolved.append(host)
            return self.addresses.get(host, [PUBLIC_IP])

        def dial(target: Any, addresses: Any, timeout: float, connection: Any) -> Any:
            self.dialled.append((target, addresses))
            return vllm_proxy._PinnedHTTPConnection(
                target.host,
                target.port,
                pinned_addrs=(("127.0.0.1", registry.port),),
                timeout=timeout,
                lease=connection,
            )

        self.server = pp.create_package_proxy_server(
            ctrl_dir=self.ctrl,
            status_dir=self.status_dir,
            listen_host="127.0.0.1",
            listen_port=0,
            limits=pp.RelayLimits(**limits),
            resolve=resolve,
            dial=dial,
        )
        self.port = self.server.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        self._thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def register(self) -> None:
        generation = pp.register_package_attempt(self.ctrl, **JOB)
        pp.wait_for_attempt_registered(self.status_dir, generation=generation, **JOB)

    def revoke(self, timeout: float = 5.0) -> dict[str, Any] | None:
        generation = pp.revoke_package_attempt(self.ctrl, **JOB)
        return pp.wait_for_attempt_disconnected(
            self.status_dir, generation=generation, timeout=timeout, **JOB
        )

    def connect(self) -> socket.socket:
        return socket.create_connection(("127.0.0.1", self.port), timeout=10)

    def raw(self, data: bytes) -> bytes:
        """Send bytes and read until the relay closes the connection."""
        with self.connect() as sock:
            sock.sendall(data)
            return b"".join(iter(lambda: sock.recv(65536), b""))

    def request(
        self, url: str, method: str = "GET", headers: dict[str, str] | None = None
    ) -> tuple[int, dict[str, str], bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request(method, url, headers=headers or {})
            response = conn.getresponse()
            body = response.read()
            return response.status, {k.lower(): v for k, v in response.getheaders()}, body
        finally:
            conn.close()

    def log(self, name: str | None = None) -> list[dict[str, Any]]:
        name = name or pp.attempt_log_name(JOB["job_id"], JOB["attempt"])
        path = self.status_dir / "requests" / name
        return [json.loads(line) for line in path.read_text().splitlines()]

    def last_log(self, count: int = 1) -> dict[str, Any]:
        """The newest log line, once ``count`` lines exist (a line follows its answer)."""
        wait_until(lambda: self._log_size() >= count)
        return self.log()[-1]

    def _log_size(self) -> int:
        try:
            return len(self.log())
        except OSError:
            return 0


def assert_closed(sock: socket.socket) -> None:
    """The relay ended the connection; a cut may arrive as a reset."""
    try:
        assert sock.recv(1) == b""
    except ConnectionResetError:
        pass


def wait_until(condition: Callable[[], bool], timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not reached"
        time.sleep(0.01)


@pytest.fixture(autouse=True)
def _fast_poll(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pp, "POLL_SECONDS", 0.02)


@pytest.fixture
def registry() -> Iterator[FakeRegistry]:
    fake = FakeRegistry()
    fake.routes["deb.debian.org/debian/pool/main/d/demo/demo_1%2b2%7e1_all.deb"] = serve_file(DEB)
    page = json.dumps(_index_json(f"https://files.pythonhosted.org{FILE_PATH}")).encode()
    fake.routes["pypi.org/simple/demo/"] = reply(
        200, gzip.compress(page), Content_Type=SIMPLE_JSON, Content_Encoding="gzip", ETag='"x"'
    )
    fake.routes[f"files.pythonhosted.org{FILE_PATH}"] = serve_file(WHEEL)
    fake.routes[f"files.pythonhosted.org{FILE_PATH}.metadata"] = serve_file(METADATA)
    yield fake
    fake.close()


@pytest.fixture
def make_relay(tmp_path: Path, registry: FakeRegistry) -> Iterator[Callable[..., Relay]]:
    relays: list[Relay] = []

    def make(register: bool = True, **limits: Any) -> Relay:
        relay = Relay(tmp_path / f"relay{len(relays)}", registry, **limits)
        relays.append(relay)
        if register:
            relay.register()
        return relay

    yield make
    for relay in relays:
        relay.close()


@pytest.fixture
def relay(make_relay: Callable[..., Relay]) -> Relay:
    return make_relay()


DEB_URL = "http://deb.debian.org/debian/pool/main/d/demo/demo_1%2b2%7e1_all.deb"

# --- requests that pass -------------------------------------------------------


def test_apt_file_passes_unchanged_and_is_recorded(relay: Relay, registry: FakeRegistry) -> None:
    status, headers, body = relay.request(
        DEB_URL,
        headers={
            "User-Agent": "Debian APT-HTTP/1.3",
            "Authorization": "Bearer secret",
            "Cookie": "secret",
            "X-Other": "secret",
        },
    )
    assert (status, body) == (200, DEB)
    assert headers["content-length"] == str(len(DEB))
    sent = registry.hits[-1]["headers"]
    assert sent == {
        "host": "deb.debian.org",
        "user-agent": "CommandInfer",
        "accept": "*/*",
        "accept-encoding": "identity",
        "connection": "close",
    }
    entry = relay.last_log()
    assert entry["url"] == DEB_URL
    assert (entry["method"], entry["status"], entry["outcome"]) == ("GET", 200, "allowed")
    assert (entry["bytes"], entry["sha256"]) == (len(DEB), hashlib.sha256(DEB).hexdigest())
    target, addresses = relay.dialled[-1]
    assert (target.scheme, target.port, addresses) == ("http", 80, ((PUBLIC_IP, 80),))


def test_apt_resume_not_modified_and_missing_keep_the_connection(relay: Relay) -> None:
    conn = http.client.HTTPConnection("127.0.0.1", relay.port, timeout=10)
    conn.connect()
    sock = conn.sock

    def get(url: str, method: str = "GET", **headers: str) -> tuple[Any, bytes]:
        conn.request(method, url, headers={k.replace("_", "-"): v for k, v in headers.items()})
        response = conn.getresponse()
        return response, response.read()

    response, body = get(DEB_URL, Range="bytes=100-", If_Range="Mon, 01 Jan 2024 00:00:00 GMT")
    assert (response.status, body) == (206, DEB[100:])
    assert response.getheader("Content-Range") == f"bytes 100-{len(DEB) - 1}/{len(DEB)}"
    response, body = get(DEB_URL, If_Modified_Since="Mon, 01 Jan 2024 00:00:00 GMT")
    assert (response.status, body) == (304, b"")
    response, body = get("http://deb.debian.org/debian/none")
    assert (response.status, body) == (404, b"missing")
    response, body = get(DEB_URL, method="HEAD")
    assert (response.status, body) == (200, b"")
    assert response.getheader("Content-Length") == str(len(DEB))
    response, body = get("http://example.com/")  # a refusal does not end it either
    assert response.status == 403
    response, body = get(DEB_URL)
    assert (response.status, body) == (200, DEB)
    assert conn.sock is sock
    conn.close()
    relay.last_log(6)
    partial = relay.log()[0]
    assert partial["range"] == "bytes=100-"
    assert partial["content_range"] == f"bytes 100-{len(DEB) - 1}/{len(DEB)}"
    assert partial["sha256"] == hashlib.sha256(DEB[100:]).hexdigest()


def test_pipelined_requests_are_answered_in_order(relay: Relay, registry: FakeRegistry) -> None:
    urls = [f"http://deb.debian.org/debian/f{i}" for i in range(6)]
    for i in range(6):
        if i != 3:
            registry.routes[f"deb.debian.org/debian/f{i}"] = reply(200, f"body-{i}".encode())
    data = b"".join(f"GET {url} HTTP/1.1\r\nHost: deb.debian.org\r\n\r\n".encode() for url in urls)
    data += b"GET http://deb.debian.org/debian/f0 HTTP/1.1\r\nConnection: close\r\n\r\n"
    answer = relay.raw(data)
    assert answer.count(b"HTTP/1.1 ") == 7
    positions = [answer.index(f"body-{i}".encode()) for i in (0, 1, 2, 4, 5)]
    assert positions == sorted(positions)
    assert answer.count(b"HTTP/1.1 404") == 1


@pytest.mark.parametrize("version, framing", [("1.1", b"chunked"), ("1.0", b"Connection: close")])
def test_body_without_length(
    relay: Relay, registry: FakeRegistry, version: str, framing: bytes
) -> None:
    registry.routes["archive.ubuntu.com/x"] = reply(200, b"abc", length=False)
    answer = relay.raw(
        f"GET http://archive.ubuntu.com/x HTTP/{version}\r\nConnection: close\r\n\r\n".encode()
    )
    head, _, body = answer.partition(b"\r\n\r\n")
    assert framing in head
    assert body == (b"3\r\nabc\r\n0\r\n\r\n" if version == "1.1" else b"abc")


def test_json_index_rewrites_only_file_urls(relay: Relay, registry: FakeRegistry) -> None:
    status, headers, body = relay.request("/pypi/simple/Demo/", headers={"Accept": SIMPLE_JSON})
    assert status == 200
    assert headers["content-type"] == SIMPLE_JSON
    assert int(headers["content-length"]) == len(body)
    assert "content-encoding" not in headers and "etag" not in headers
    assert json.loads(body) == _index_json(f"{relay.base}/pypi/files{FILE_PATH}")
    assert registry.hits[-1]["key"] == "pypi.org/simple/demo/"
    assert registry.hits[-1]["headers"]["accept"] == SIMPLE_JSON
    assert registry.hits[-1]["headers"]["accept-encoding"] == "gzip"
    target, addresses = relay.dialled[-1]
    assert (target.scheme, addresses) == ("https", ((PUBLIC_IP, 443),))

    status, head, empty = relay.request("/pypi/simple/demo/", method="HEAD")
    assert (status, empty, head["content-length"]) == (200, b"", str(len(body)))

    status, _, wheel = relay.request(f"/pypi/files{FILE_PATH}")
    assert (status, wheel) == (200, WHEEL)
    status, _, metadata = relay.request(f"/pypi/files{FILE_PATH}.metadata")
    assert (status, metadata) == (200, METADATA)
    assert relay.last_log(4)["url"] == f"/pypi/files{FILE_PATH}.metadata"


def test_html_index_keeps_every_other_byte() -> None:
    page = (
        "<!DOCTYPE html>\n<html><body><h1>Links</h1>\n"
        '<a href="https://files.pythonhosted.org/packages/a/demo-1.tar.gz#sha256=ab&amp;x=1" '
        'data-requires-python="&gt;=3.8" data-yanked="href=\'no\' >" '
        'data-core-metadata="sha256=cd">demo</a><br/>\n'
        "<A data-x='1' HREF='https://files.pythonhosted.org/packages/b/demo-2.tar.gz'>two</A>\n"
        '<a href="https://example.com/demo-3.tar.gz">three</a>\n</body></html>'
    )
    body, shown = pp.rewrite_index(page.encode(), "text/html; charset=utf-8", "http://relay:1")
    assert shown == {"/packages/a/demo-1.tar.gz", "/packages/b/demo-2.tar.gz"}
    expected = page.replace(
        "https://files.pythonhosted.org/packages/a", "http://relay:1/pypi/files/packages/a"
    ).replace(
        "'https://files.pythonhosted.org/packages/b/demo-2.tar.gz'",
        '"http://relay:1/pypi/files/packages/b/demo-2.tar.gz"',
    )
    assert body.decode() == expected


def test_real_uv_installs_through_the_relay(relay: Relay, tmp_path: Path) -> None:
    uv = os.environ.get("UV") or shutil.which("uv")
    assert uv, "uv is required (the project is managed with uv)"
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "UV_NO_CONFIG": "1"}
    env |= pp.build_attempt_environment(
        proxy_host="127.0.0.1", proxy_port=relay.port, no_proxy_hosts=["ci-vllm-proxy"]
    )
    target = tmp_path / "target"
    command = [uv, "pip", "install", "--no-cache", "--python", sys.executable]
    result = subprocess.run(
        [*command, "--target", str(target), "demo==1.0"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert (target / "demo.py").read_text() == "VALUE = 1\n"
    urls = [entry["url"] for entry in relay.log()]
    assert urls[0] == "/pypi/simple/demo/"
    assert any(url.startswith(f"/pypi/files{FILE_PATH}") for url in urls)


# --- requests that are refused ------------------------------------------------


@pytest.mark.parametrize(
    "url, reason",
    [
        ("http://example.com/x", "host_not_allowed"),
        ("http://snapshot.debian.org/x", "host_not_allowed"),
        ("http://deb.debian.org.example.com/x", "host_not_allowed"),
        ("http://deb.debian.org./x", "host_not_allowed"),
        ("http://pypi.org/simple/demo/", "host_not_allowed"),
        ("http://files.pythonhosted.org/packages/x", "host_not_allowed"),
        ("https://deb.debian.org/x", "scheme_not_allowed"),
        ("ftp://deb.debian.org/x", "scheme_not_allowed"),
        ("http://deb.debian.org:443/x", "port_not_allowed"),
        ("http://deb.debian.org:/x", "port_not_allowed"),
        ("http://user:pw@deb.debian.org/x", "bad_url"),
        ("http://151.101.2.132/x", "ip_literal"),
        ("http://[2a04:4e42::644]/x", "ip_literal"),
        ("http://deb.debian.org/x?q=1", "query_not_allowed"),
        ("http://deb.debian.org/x?", "query_not_allowed"),
        ("http://deb.debian.org/x#f", "bad_url"),
        ("http://deb.debian.org/%zz", "bad_path_encoding"),
        ("http://deb.debian.org/%4", "bad_path_encoding"),
        ("http://deb.debian.org/%252e", "bad_path_encoding"),
        ("http://deb.debian.org/a%2Fb", "bad_path_encoding"),
        ("http://deb.debian.org/a%5cb", "bad_path_encoding"),
        ("http://deb.debian.org/a%00b", "bad_path_encoding"),
        ("http://deb.debian.org/a%0d%0ab", "bad_path_encoding"),
        ("http://deb.debian.org/a%ff", "bad_path_encoding"),
        ("http://deb.debian.org/a%c2%85", "bad_path_encoding"),
        ("http://deb.debian.org/a\\b", "bad_path"),
        ("http://deb.debian.org/a/../b", "dot_segment"),
        ("http://deb.debian.org/a/%2e%2E/b", "dot_segment"),
        ("http://deb.debian.org/a/.", "dot_segment"),
        ("http://deb.debian.org/pool/h/harbor/x.deb", "blocked_name"),
        ("http://deb.debian.org/pool/Terminal%2dBench_1.deb", "blocked_name"),
        ("/", "path_not_allowed"),
        ("/pypi/simple/", "path_not_allowed"),
        ("/pypi/simple/demo", "path_not_allowed"),
        ("/pypi/simple/demo/1.0/", "path_not_allowed"),
        ("/pypi/demo/json", "path_not_allowed"),
        ("/pypi/simple/-demo/", "path_not_allowed"),
        ("/pypi/simple/demo/?format=json", "query_not_allowed"),
        ("/pypi/simple/d%2565mo/", "bad_path_encoding"),
        ("/pypi/simple/terminal-bench/", "blocked_name"),
        ("/pypi/simple/Terminal_._Bench/", "blocked_name"),
        ("/pypi/simple/terminal%2dbench-core/", "blocked_name"),
        ("/pypi/simple/t-bench/", "blocked_name"),
        ("/pypi/simple/%68arbor/", "blocked_name"),
        ("/pypi/simple/harbor-ai/", "blocked_name"),
        ("/pypi/files/packages/x/other-1.0.tar.gz", "file_not_in_index"),
        ("/pypi/files/packages/x/harbor-1.0.tar.gz.metadata", "blocked_name"),
        ("*", "bad_url"),
    ],
)
def test_refused_targets(relay: Relay, registry: FakeRegistry, url: str, reason: str) -> None:
    for method in ("GET", "HEAD"):
        answer = relay.raw(
            f"{method} {url} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n".encode()
        )
        assert answer.startswith(b"HTTP/1.1 403 "), answer
        assert (reason.encode() in answer) == (method == "GET")
    entry = relay.last_log(2)
    assert (entry["outcome"], entry["reason"], entry["status"]) == ("refused", reason, 403)
    assert "pw" not in entry["url"] and "q=1" not in entry["url"]
    assert registry.hits == [] and relay.resolved == []


@pytest.mark.parametrize(
    "head, reason",
    [
        ("CONNECT github.com:443 HTTP/1.1", "connect_not_allowed"),
        (f"POST {DEB_URL} HTTP/1.1", "method_not_allowed"),
        (f"OPTIONS {DEB_URL} HTTP/1.1", "method_not_allowed"),
        (f"GET {DEB_URL} HTTP/1.1\r\nContent-Length: 4", "body_not_allowed"),
        (f"GET {DEB_URL} HTTP/1.1\r\nContent-Length: 0\r\nContent-Length: 4", "body_not_allowed"),
        (f"GET {DEB_URL} HTTP/1.1\r\nTransfer-Encoding: chunked", "body_not_allowed"),
        (f"GET {DEB_URL} HTTP/2.0", "bad_request"),
        (f"GET {DEB_URL}", "bad_request"),
        (f"GET  {DEB_URL} HTTP/1.1", "bad_request"),
        (f"GET {DEB_URL} HTTP/1.1\r\nBad Name: x", "bad_request"),
        (f"GET {DEB_URL} HTTP/1.1\r\nA: 1\r\n folded", "bad_request"),
        (f"GET {DEB_URL} HTTP/1.1\r\nA: {'x' * 40000}", "head_too_large"),
    ],
)
def test_refused_requests_close_the_connection(
    relay: Relay, registry: FakeRegistry, head: str, reason: str
) -> None:
    answer = relay.raw(f"{head}\r\nHost: x\r\n\r\nbody".encode())
    assert answer.startswith(b"HTTP/1.1 403 ")
    assert answer.count(b"HTTP/1.1") == 1
    assert relay.last_log()["reason"] == reason
    assert registry.hits == []


def test_connect_records_host_and_port(relay: Relay) -> None:
    relay.raw(b"CONNECT github.com:443 HTTP/1.1\r\nHost: github.com:443\r\n\r\n")
    entry = relay.last_log()
    assert (entry["method"], entry["url"], entry["status"]) == ("CONNECT", "github.com:443", 403)


@pytest.mark.parametrize("host", ["", "pypi.org", "127.0.0.1:1"])
def test_index_needs_the_relays_own_host_name(relay: Relay, host: str) -> None:
    status, _, body = relay.request("/pypi/simple/demo/", headers={"Host": host})
    assert (status, b"bad_host_header" in body) == (403, True)


@pytest.mark.parametrize(
    "path, location, reason",
    [
        ("/r", "http://example.com/x", "host_not_allowed"),
        ("/r", "//example.com/x", "host_not_allowed"),
        ("/r", "https://deb.debian.org/x", "scheme_not_allowed"),
        ("/r", "http://deb.debian.org:8080/x", "port_not_allowed"),
        ("/r", "http://169.254.169.254/x", "ip_literal"),
        ("/r", "/a/../b", "dot_segment"),
        ("/r", "/x?token=1", "query_not_allowed"),
        ("/r", "/pool/harbor/x", "blocked_name"),
        ("/r", "x", "bad_url"),
        ("index", "https://pypi.org/simple/harbor/", "blocked_name"),
        ("index", "https://pypi.org/pypi/demo/json", "path_not_allowed"),
        ("index", "https://files.pythonhosted.org/simple/demo/", "host_not_allowed"),
        ("index", "http://pypi.org/simple/demo/", "scheme_not_allowed"),
        ("file", "https://files.pythonhosted.org/packages/z/z-1.tar.gz", "file_not_in_index"),
        ("file", "https://pypi.org/simple/demo/", "host_not_allowed"),
    ],
)
def test_redirects_are_checked_again(
    relay: Relay, registry: FakeRegistry, path: str, location: str, reason: str
) -> None:
    url, key = {
        "/r": ("http://deb.debian.org/r", "deb.debian.org/r"),
        "index": ("/pypi/simple/other/", "pypi.org/simple/other/"),
        "file": (f"/pypi/files{FILE_PATH}", f"files.pythonhosted.org{FILE_PATH}"),
    }[path]
    if path == "file":
        assert relay.request("/pypi/simple/demo/")[0] == 200
    registry.routes[key] = reply(302, b"", Location=location)
    status, headers, body = relay.request(url)
    assert (status, body.decode().strip().rpartition(" ")[2]) == (502, f"redirect_refused:{reason}")
    assert "location" not in headers


def test_allowed_redirect_is_followed_and_recorded(relay: Relay, registry: FakeRegistry) -> None:
    registry.routes["deb.debian.org/old"] = reply(301, Location="http://archive.ubuntu.com/new")
    registry.routes["archive.ubuntu.com/new"] = reply(200, b"moved")
    status, headers, body = relay.request("http://deb.debian.org/old")
    assert (status, body) == (200, b"moved")
    assert relay.resolved == ["deb.debian.org", "archive.ubuntu.com"]
    assert relay.last_log()["redirects"] == ["http://archive.ubuntu.com/new"]


def test_redirect_to_a_name_with_a_private_address(relay: Relay, registry: FakeRegistry) -> None:
    registry.routes["deb.debian.org/old"] = reply(301, Location="http://ports.ubuntu.com/new")
    relay.addresses["ports.ubuntu.com"] = ["10.0.0.5"]
    status, _, body = relay.request("http://deb.debian.org/old")
    assert (status, b"non_public_address" in body) == (502, True)
    assert len(relay.dialled) == 1


def test_redirect_loop_ends(relay: Relay, registry: FakeRegistry) -> None:
    registry.routes["deb.debian.org/loop"] = reply(302, Location="/loop")
    status, _, body = relay.request("http://deb.debian.org/loop")
    assert (status, b"too_many_redirects" in body) == (502, True)
    assert len(registry.hits) == pp.RelayLimits().max_redirects + 1


@pytest.mark.parametrize("addresses", [[], ["127.0.0.1"], ["::ffff:151.101.2.132", "fe80::1"]])
def test_only_public_addresses_are_dialled(relay: Relay, addresses: list[str]) -> None:
    relay.addresses["deb.debian.org"] = addresses
    status, _, body = relay.request(DEB_URL)
    assert status == 502
    assert (b"non_public_address" if addresses else b"dns_failed") in body
    assert relay.dialled == []
    relay.addresses["archive.ubuntu.com"] = [*addresses, "2a04:4e42::644", PUBLIC_IP]
    assert relay.request("http://archive.ubuntu.com/x")[0] == 404
    assert relay.dialled[0][1] == ((PUBLIC_IP, 80), ("2a04:4e42::644", 80))


@pytest.mark.parametrize(
    "address, public",
    [
        ("151.101.2.132", True),
        ("2a04:4e42::644", True),
        ("2001:67c:1360:8001::23", True),
        ("0.0.0.0", False),
        ("10.1.2.3", False),
        ("100.64.0.1", False),
        ("127.0.0.1", False),
        ("169.254.169.254", False),
        ("172.31.0.1", False),
        ("192.0.0.170", False),
        ("192.0.2.1", False),
        ("192.88.99.1", False),
        ("192.168.65.254", False),
        ("198.19.0.1", False),
        ("203.0.113.9", False),
        ("224.0.0.1", False),
        ("240.0.0.1", False),
        ("255.255.255.255", False),
        ("::", False),
        ("::1", False),
        ("::7f00:1", False),
        ("::ffff:10.0.0.1", False),
        ("::ffff:151.101.2.132", False),
        ("64:ff9b::a00:1", False),
        ("64:ff9b::9765:284", False),
        ("64:ff9b:1::1", False),
        ("100::1", False),
        ("2001::1", False),
        ("2001:20::1", False),
        ("2001:db8::1", False),
        ("2002:a00:1::1", False),
        ("3fff::1", False),
        ("fc00::1", False),
        ("fe80::1%eth0", False),
        ("fec0::1", False),
        ("ff02::1", False),
        ("not-an-ip", False),
    ],
)
def test_is_public_ip(address: str, public: bool) -> None:
    assert pp.is_public_ip(address) is public


@pytest.mark.parametrize(
    "respond, reason",
    [
        (reply(200, b"{}", Content_Type=SIMPLE_JSON), "bad_index"),
        (reply(200, b"\xff", Content_Type="text/html"), "bad_index"),
        (reply(200, b"x", Content_Type="application/pdf"), "bad_index_type"),
        (reply(200, b"x", Content_Type="text/html", Content_Encoding="br"), "bad_index_encoding"),
        (reply(200, b"x", Content_Type="text/html", Content_Encoding="gzip"), "bad_index_encoding"),
        (reply(200, b"x" * 5000, Content_Type="text/html"), "index_too_large"),
        (
            reply(
                200, gzip.compress(b"x" * 5000), Content_Type="text/html", Content_Encoding="gzip"
            ),
            "index_too_large",
        ),
        (reply(200, b"x", Content_Type="text/html", Content_Length="9"), "upstream_truncated"),
        (reply(300), "bad_upstream_status"),
    ],
)
def test_unusable_index_answers(
    make_relay: Callable[..., Relay], registry: FakeRegistry, respond: Any, reason: str
) -> None:
    relay = make_relay(max_index_bytes=4096)
    registry.routes["pypi.org/simple/odd/"] = respond
    status, _, body = relay.request("/pypi/simple/odd/")
    assert (status, body.decode().strip().rpartition(" ")[2]) == (502, reason)


def test_too_many_index_files(make_relay: Callable[..., Relay], registry: FakeRegistry) -> None:
    relay = make_relay(max_index_files=1)
    assert relay.request("/pypi/simple/demo/")[0] == 200
    assert relay.request("/pypi/simple/demo/")[0] == 200  # nothing new
    page = json.dumps(_index_json("https://files.pythonhosted.org/packages/o/o-1.tar.gz")).encode()
    registry.routes["pypi.org/simple/o/"] = reply(200, page, Content_Type=SIMPLE_JSON)
    assert relay.request("/pypi/simple/o/")[0] == 502


def test_tls_is_verified_by_default(tmp_path: Path) -> None:
    """The dialer that the command line uses refuses a certificate it cannot verify."""
    openssl = shutil.which("openssl")
    if openssl is None:
        pytest.skip("openssl is needed to make a throw-away certificate")
    cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
    subprocess.run(
        [openssl, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2"]
        + ["-subj", "/CN=pypi.org", "-addext", "subjectAltName=DNS:pypi.org"]
        + ["-keyout", str(key), "-out", str(cert)],
        check=True,
        capture_output=True,
        timeout=60,
    )
    server_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_context.load_cert_chain(cert, key)
    listener = socket.create_server(("127.0.0.1", 0))

    def accept_two() -> None:
        for _ in range(2):
            try:
                sock, _ = listener.accept()
                with sock:
                    server_context.wrap_socket(sock, server_side=True).close()
            except OSError:
                pass  # the client refused the certificate, or the test is over

    thread = threading.Thread(target=accept_two, daemon=True)
    thread.start()
    pp.initialize_control_dir(tmp_path / "ctrl")
    server = pp.create_package_proxy_server(
        ctrl_dir=tmp_path / "ctrl",
        status_dir=tmp_path / "status",
        listen_host="127.0.0.1",
        listen_port=0,
    )
    target = pp.index_target("/simple/demo/")
    addresses = (("127.0.0.1", listener.getsockname()[1]),)
    try:
        assert server.resolver._resolve is pp._system_resolve
        with pytest.raises(OSError, match="TLS"):
            server.dial(target, addresses, 5.0, None).connect()
        trusting = ssl.create_default_context(cafile=str(cert))
        conn = pp._pinned_dialer(trusting)(target, addresses, 5.0, None)
        conn.connect()  # the same dialer accepts it once it is trusted
        conn.close()
        thread.join(timeout=5)
    finally:
        listener.close()
        server.server_close()


# --- registration, revocation, limits -----------------------------------------


def test_unregistered_client_is_refused(
    make_relay: Callable[..., Relay], registry: FakeRegistry
) -> None:
    relay = make_relay(register=False)
    for url in (DEB_URL, "/pypi/simple/demo/"):
        status, _, body = relay.request(url)
        assert (status, b"not_registered" in body) == (403, True)
    assert registry.hits == []
    wait_until(lambda: len(relay.log(pp.UNREGISTERED_LOG)) == 2)
    assert relay.log(pp.UNREGISTERED_LOG)[0]["client_ip"] == "127.0.0.1"
    relay.register()
    assert relay.request(DEB_URL)[0] == 200


def test_revocation_cuts_idle_and_busy_connections_at_once(
    relay: Relay, registry: FakeRegistry
) -> None:
    release = threading.Event()

    def stall(handler: BaseHTTPRequestHandler) -> None:
        handler.send_response(200)
        handler.send_header("Content-Length", "1000")
        handler.end_headers()
        handler.wfile.write(b"part")
        handler.wfile.flush()
        release.wait(10)

    def silent(_handler: BaseHTTPRequestHandler) -> None:
        release.wait(10)

    registry.routes["deb.debian.org/stall"] = stall
    registry.routes["deb.debian.org/silent"] = silent
    try:
        assert relay.request("/pypi/simple/demo/")[0] == 200
        fresh, kept, half, busy, waiting = (relay.connect() for _ in range(5))
        kept.sendall(b"GET http://example.com/ HTTP/1.1\r\n\r\n")
        answer = b""
        while not answer.endswith(b"host_not_allowed\n"):
            answer += kept.recv(65536)
        half.sendall(b"GET http://deb.debian.org/ HT")
        busy.sendall(b"GET http://deb.debian.org/stall HTTP/1.1\r\n\r\n")
        seen = b""
        while b"part" not in seen:
            seen += busy.recv(65536)
        waiting.sendall(b"GET http://deb.debian.org/silent HTTP/1.1\r\n\r\n")
        wait_until(lambda: any("silent" in hit["key"] for hit in registry.hits))

        started = time.monotonic()
        final = relay.revoke()
        assert time.monotonic() - started < 2.0
        assert final is not None
        assert (final["state"], final["open_connections"], final["finalized"]) == (
            "revoked",
            0,
            True,
        )
        assert final["cut"] >= 2
        for sock in (fresh, kept, half, busy, waiting):
            assert_closed(sock)
            sock.close()
    finally:
        release.set()
    reasons = {entry["url"]: entry["reason"] for entry in relay.log()}
    assert reasons["http://deb.debian.org/stall"] == "revoked"
    assert reasons["http://deb.debian.org/silent"] == "revoked"
    assert relay.request(DEB_URL)[0] == 403
    # The attempt's state is gone, and the same attempt cannot come back.
    assert relay.server.registry._attempts[("tb/hello world", 1)].shown_paths == set()
    pp.register_package_attempt(relay.ctrl, **JOB)
    assert relay.request(DEB_URL)[0] == 403


def test_revocation_during_a_name_lookup(relay: Relay) -> None:
    release = threading.Event()
    relay.server.resolver._resolve = lambda host, port: release.wait(10) and [PUBLIC_IP]
    try:
        with relay.connect() as sock:
            sock.sendall(f"GET {DEB_URL} HTTP/1.1\r\n\r\n".encode())
            wait_until(lambda: bool(relay.server.resolver._running))
            final = relay.revoke(timeout=2.0)
            assert final is not None and final["cut"] == 1
    finally:
        release.set()
    assert relay.dialled == []


def test_file_paths_belong_to_one_attempt(relay: Relay) -> None:
    assert relay.request("/pypi/simple/demo/")[0] == 200
    relay.revoke()
    generation = pp.register_package_attempt(relay.ctrl, **{**JOB, "attempt": 2})
    pp.wait_for_attempt_registered(relay.status_dir, generation=generation, **{**JOB, "attempt": 2})
    status, _, body = relay.request(f"/pypi/files{FILE_PATH}")
    assert (status, b"file_not_in_index" in body) == (403, True)
    assert relay.request("/pypi/simple/demo/")[0] == 200
    assert relay.request(f"/pypi/files{FILE_PATH}")[0] == 200


def test_control_table_rules(tmp_path: Path) -> None:
    ctrl = tmp_path / "ctrl"
    with pytest.raises(vllm_proxy.TokenTableError, match="attempts_file_missing"):
        pp.revoke_package_attempt(ctrl, **JOB)
    assert pp.register_package_attempt(ctrl, **JOB) == 1
    assert (ctrl / pp.ATTEMPTS_FILE).stat().st_mode & 0o777 == 0o600
    with pytest.raises(vllm_proxy.TokenTableError, match="duplicate_attempt"):
        pp.register_package_attempt(ctrl, **{**JOB, "container_ip": "10.0.0.2"})
    with pytest.raises(vllm_proxy.TokenTableError, match="duplicate_container_ip"):
        pp.register_package_attempt(ctrl, **{**JOB, "attempt": 2})
    with pytest.raises(vllm_proxy.TokenTableError, match="container_ip_mismatch"):
        pp.revoke_package_attempt(ctrl, **{**JOB, "container_ip": "10.0.0.2"})
    with pytest.raises(vllm_proxy.TokenTableError, match="invalid_container_ip"):
        pp.register_package_attempt(ctrl, **{**JOB, "container_ip": "host"})
    assert pp.revoke_package_attempt(ctrl, **JOB) == 2
    assert pp.revoke_package_attempt(ctrl, **JOB) == 2  # every exit path may revoke
    pp.initialize_control_dir(ctrl)  # keeps the table
    assert pp.read_attempt_table(ctrl) == pp.AttemptTable(2, ())


def test_waiting_fails_without_a_confirmation(tmp_path: Path, relay: Relay) -> None:
    generation = pp.read_attempt_table(relay.ctrl).generation
    for status_dir, wanted in ((tmp_path / "none", generation), (relay.status_dir, generation + 1)):
        with pytest.raises(TimeoutError):
            pp.wait_for_attempt_disconnected(status_dir, generation=wanted, timeout=0.05, **JOB)
    with pytest.raises(TimeoutError):  # loaded, but still active
        pp.wait_for_attempt_disconnected(
            relay.status_dir, generation=generation, timeout=0.05, **JOB
        )
    other = {**JOB, "job_id": "never-registered"}
    assert (
        pp.wait_for_attempt_disconnected(relay.status_dir, generation=generation, **other) is None
    )


@pytest.mark.parametrize("damage", ["missing", "garbage", "older"])
def test_unusable_control_table_fails_closed(
    relay: Relay, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    path = relay.ctrl / pp.ATTEMPTS_FILE
    good = path.read_text()
    with relay.connect() as sock:
        wait_until(lambda: len(relay.server.registry._connections) == 1)
        monkeypatch.setattr(pp, "TABLE_GRACE_SECONDS", 0.2)
        if damage == "missing":
            path.unlink()
        elif damage == "garbage":
            path.write_text("{")
        else:
            path.write_text(json.dumps({**json.loads(good), "generation": 0}))
        assert_closed(sock)
    status, _, body = relay.request(DEB_URL)
    assert (status, b"control_unavailable" in body) == (403, True)
    path.write_text(good)
    wait_until(lambda: relay.request(DEB_URL)[0] == 200)


def test_connection_limit(make_relay: Callable[..., Relay]) -> None:
    relay = make_relay(max_connections=2)
    held = [relay.connect() for _ in range(2)]
    wait_until(lambda: len(relay.server.registry._connections) == 2)
    status, headers, body = relay.request(DEB_URL)
    assert (status, headers["retry-after"]) == (503, "1")
    assert b"too_many_connections" in body
    wait_until(lambda: len(relay.server.registry._connections) == 2)
    held += [relay.connect() for _ in range(2)]
    wait_until(lambda: len(relay.server.registry._connections) == 4)
    with relay.connect() as extra:  # beyond twice the limit: closed without an answer
        assert_closed(extra)
    for sock in held:
        sock.close()
    wait_until(lambda: not relay.server.registry._connections)
    assert relay.request(DEB_URL)[0] == 200


def test_download_limits(make_relay: Callable[..., Relay], registry: FakeRegistry) -> None:
    relay = make_relay(max_response_bytes=1000, max_total_bytes=2500)
    registry.routes["deb.debian.org/big"] = reply(200, b"x" * 1001)
    registry.routes["deb.debian.org/unknown"] = reply(200, b"x" * 1001, length=False)
    registry.routes["deb.debian.org/ok"] = reply(200, b"x" * 1000)
    status, _, body = relay.request("http://deb.debian.org/big")
    assert (status, b"response_too_large" in body) == (502, True)
    with pytest.raises((http.client.IncompleteRead, ConnectionResetError)):
        relay.request("http://deb.debian.org/unknown")
    assert relay.last_log(2)["reason"] == "response_too_large"
    assert relay.request("http://deb.debian.org/ok")[0] == 200
    status, _, body = relay.request("http://deb.debian.org/ok")
    assert (status, b"download_budget" in body) == (403, True)


def test_total_limit_stops_a_running_download(
    make_relay: Callable[..., Relay], registry: FakeRegistry
) -> None:
    relay = make_relay(max_total_bytes=1000)
    registry.routes["deb.debian.org/unknown"] = reply(200, b"x" * 1001, length=False)
    with pytest.raises((http.client.IncompleteRead, ConnectionResetError)):
        relay.request("http://deb.debian.org/unknown")
    assert relay.last_log()["reason"] == "download_budget"
    status, _, body = relay.request(DEB_URL)
    assert (status, b"download_budget" in body) == (403, True)


def test_truncated_body_is_not_passed_off_as_complete(relay: Relay, registry: FakeRegistry) -> None:
    registry.routes["deb.debian.org/cut"] = reply(200, b"abc", Content_Length="10")
    with pytest.raises((http.client.IncompleteRead, ConnectionResetError)):
        relay.request("http://deb.debian.org/cut")
    entry = relay.last_log()
    assert (entry["outcome"], entry["reason"]) == ("failed", "upstream_truncated")
    assert entry["sha256"] is None


def test_time_limits(make_relay: Callable[..., Relay], registry: FakeRegistry) -> None:
    release = threading.Event()

    def trickle(handler: BaseHTTPRequestHandler) -> None:
        handler.send_response(200)
        handler.send_header("Content-Length", "1000")
        handler.end_headers()
        while not release.wait(0.05):
            handler.wfile.write(b"x")

    registry.routes["deb.debian.org/trickle"] = trickle
    registry.routes["deb.debian.org/silent"] = lambda handler: release.wait(10) and None
    try:
        relay = make_relay(max_request_seconds=0.4)
        with pytest.raises((http.client.IncompleteRead, ConnectionResetError)):
            relay.request("http://deb.debian.org/trickle")
        entry = relay.last_log()
        assert (entry["outcome"], entry["reason"]) == ("cut", "time_limit")
        relay = make_relay(idle_timeout=0.3)
        status, _, body = relay.request("http://deb.debian.org/silent")
        assert (status, b"upstream_timeout" in body) == (502, True)
        with relay.connect() as sock:
            assert_closed(sock)
    finally:
        release.set()


def test_log_limit_keeps_counting(make_relay: Callable[..., Relay]) -> None:
    relay = make_relay(max_log_bytes=1000)
    for _ in range(6):
        relay.request("http://example.com/")
    final = relay.revoke()
    assert final is not None
    assert final["log_truncated"] is True
    assert (final["requests"], final["refused"]) == (6, 6)
    assert final["reasons"] == {"host_not_allowed": 6}
    log_file = relay.status_dir / final["log_file"]
    assert 0 < log_file.stat().st_size <= 1000
    assert log_file.stat().st_mode & 0o777 == 0o600


def test_log_names_are_safe_and_distinct() -> None:
    names = {pp.attempt_log_name(job, 1) for job in ("../../a", "..-..-a", "a", "", "あ" * 300)}
    assert len(names) == 5
    assert all("/" not in name and not name.startswith(".") for name in names)
    assert all(len(name) < 100 for name in names)


# --- configuration and stand-alone start --------------------------------------


def test_attempt_environment() -> None:
    env = pp.build_attempt_environment(no_proxy_hosts=["ci-vllm-proxy"])
    base = "http://ci-package-proxy:8080"
    for name in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
        assert env[name] == base
    direct = "ci-vllm-proxy,ci-package-proxy,localhost,127.0.0.1,::1"
    assert env["no_proxy"] == env["NO_PROXY"] == direct
    assert env["PIP_INDEX_URL"] == env["UV_DEFAULT_INDEX"] == f"{base}/pypi/simple/"
    assert env["PIP_TRUSTED_HOST"] == "ci-package-proxy"
    assert int(env["UV_CONCURRENT_DOWNLOADS"]) <= pp.RelayLimits().max_connections
    with pytest.raises(ValueError):
        pp.build_attempt_environment(no_proxy_hosts=["a,b"])


def test_container_limits_follow_attempts_and_connections() -> None:
    limits = pp.RelayLimits(max_connections=4)
    small, large = pp.container_limits(1, limits), pp.container_limits(3, limits)
    assert large["pids_limit"] - small["pids_limit"] == 2 * 2 * 4
    assert large["memory_mb"] > small["memory_mb"]
    with pytest.raises(ValueError):
        pp.container_limits(0)
    for bad in ({"max_connections": 0}, {"idle_timeout": float("inf")}, {"max_log_bytes": 1.5}):
        with pytest.raises(ValueError):
            pp.RelayLimits(**bad)


def test_runs_from_two_files_and_stops_on_sigterm(tmp_path: Path) -> None:
    app = tmp_path / "app"
    app.mkdir()
    for module in (pp, vllm_proxy):
        shutil.copy(str(module.__file__), app)
    ctrl, status_dir = tmp_path / "ctrl", tmp_path / "status"
    generation = pp.register_package_attempt(ctrl, **JOB)
    process = subprocess.Popen(
        [sys.executable, "-I", "-B", "-u", str(app / "package_proxy.py")]
        + ["--ctrl-dir", str(ctrl), "--status-dir", str(status_dir)]
        + ["--listen-host", "127.0.0.1", "--listen-port", "0"],
        cwd=tmp_path,
        env={},
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stderr is not None
        line = process.stderr.readline()
        assert "Listening on port " in line, line
        port = int(line.rsplit(" ", 1)[1])
        pp.wait_for_attempt_registered(status_dir, generation=generation, **JOB)
        with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
            sock.sendall(b"CONNECT pypi.org:443 HTTP/1.1\r\n\r\n")
            assert sock.recv(65536).startswith(b"HTTP/1.1 403 ")
        with socket.create_connection(("127.0.0.1", port), timeout=5) as idle:
            process.send_signal(signal.SIGTERM)
            assert process.wait(timeout=10) == 0
            assert_closed(idle)
    finally:
        if process.poll() is None:
            process.kill()
        process.communicate(timeout=10)
    status = pp.read_package_proxy_status(status_dir)
    assert status is not None and status["stopped"] is True
    assert status["attempts"][0]["finalized"] is True
    assert status["attempts"][0]["reasons"] == {"connect_not_allowed": 1}


def test_no_environment_variable_is_read() -> None:
    source = Path(str(pp.__file__)).read_text(encoding="utf-8")
    assert "os.environ" not in source and "getenv" not in source


# --- fixes found by the review of the relay (Issue #147) ------------------------


@pytest.mark.parametrize("damage", ["older", "other_content"])
def test_a_contradicting_table_cuts_at_once(
    relay: Relay, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    monkeypatch.setattr(pp, "TABLE_GRACE_SECONDS", 60.0)
    path = relay.ctrl / pp.ATTEMPTS_FILE
    good = json.loads(path.read_text())
    bad = {**good, "generation": 0} if damage == "older" else {**good, "attempts": []}
    with relay.connect() as sock:
        wait_until(lambda: len(relay.server.registry._connections) == 1)
        path.write_text(json.dumps(bad))
        assert_closed(sock)
    status, _, body = relay.request(DEB_URL)
    assert (status, b"control_unavailable" in body) == (403, True)


def test_no_new_connection_while_the_table_cannot_be_read(
    relay: Relay, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pp, "TABLE_GRACE_SECONDS", 60.0)
    path = relay.ctrl / pp.ATTEMPTS_FILE
    good = path.read_text()
    request = b"GET http://example.com/ HTTP/1.1\r\n\r\n"
    with relay.connect() as kept:
        wait_until(lambda: len(relay.server.registry._connections) == 1)
        path.write_text("{")
        wait_until(lambda: relay.server.registry._table_error is not None)
        status, _, body = relay.request(DEB_URL)
        assert (status, b"control_unavailable" in body) == (403, True)
        # The connection that was open has the grace.
        kept.sendall(request)
        assert b"403" in kept.recv(65536)
        path.write_text(good)
        wait_until(lambda: relay.request(DEB_URL)[0] == 200)


def test_the_status_file_never_lags_behind_what_was_compared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A change between the comparison and the writing must be written by the next round."""
    ctrl, status_dir = tmp_path / "ctrl", tmp_path / "status"
    pp.initialize_control_dir(ctrl)
    registry = pp.RelayRegistry(ctrl_dir=ctrl, status_dir=status_dir, limits=pp.RelayLimits())
    write = vllm_proxy._atomic_write_json
    raced = threading.Event()

    def race(path: Path, payload: Any, **options: Any) -> None:
        if path.name == pp.STATUS_FILE and payload["dropped_connections"] == 1:
            registry._dropped_connections = 2
            raced.set()
        write(path, payload, **options)

    monkeypatch.setattr(vllm_proxy, "_atomic_write_json", race)
    try:
        registry._dropped_connections = 1
        assert raced.wait(5)

        def written() -> bool:
            status = pp.read_package_proxy_status(status_dir)
            return status is not None and status["dropped_connections"] == 2

        wait_until(written)
    finally:
        registry.close()


def test_closing_reads_the_table_once_more(
    make_relay: Callable[..., Relay], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pp, "POLL_SECONDS", 60.0)
    relay = make_relay(register=False)
    generation = pp.register_package_attempt(relay.ctrl, **JOB)
    relay.server.registry.close()
    status = pp.read_package_proxy_status(relay.status_dir)
    assert status is not None
    assert (status["loaded_generation"], status["stopped"]) == (generation, True)
    assert status["attempts"][0]["finalized"] is True


def test_a_request_head_cut_by_the_revocation_is_recorded_as_revoked(relay: Relay) -> None:
    with relay.connect() as half:
        half.sendall(b"GET http://deb.debian.org/half HTTP/1.1\r\nAccept: ")
        time.sleep(0.05)
        relay.revoke()
        assert_closed(half)
    entry = relay.last_log()
    assert (entry["outcome"], entry["reason"]) == ("cut", "revoked")


def test_index_head_has_the_length_and_counts_no_bytes(relay: Relay) -> None:
    _, _, page = relay.request("/pypi/simple/demo/")
    status, headers, body = relay.request("/pypi/simple/demo/", method="HEAD")
    assert (status, headers["content-length"], body) == (200, str(len(page)), b"")
    entry = relay.last_log(2)
    assert (entry["method"], entry["bytes"], entry["sha256"]) == ("HEAD", 0, None)


def test_index_error_passes_retry_after(relay: Relay, registry: FakeRegistry) -> None:
    registry.routes["pypi.org/simple/demo/"] = reply(429, b"slow down", Retry_After="7")
    status, headers, _ = relay.request("/pypi/simple/demo/")
    assert (status, headers["retry-after"]) == (429, "7")


def test_gzip_index_in_several_parts(relay: Relay, registry: FakeRegistry) -> None:
    page = json.dumps(_index_json(f"https://files.pythonhosted.org{FILE_PATH}")).encode()
    parts = gzip.compress(page[:50]) + gzip.compress(b"") + gzip.compress(page[50:])
    registry.routes["pypi.org/simple/demo/"] = reply(
        200, parts, Content_Type=SIMPLE_JSON, Content_Encoding="gzip"
    )
    status, _, body = relay.request("/pypi/simple/demo/")
    assert status == 200 and json.loads(body)["name"] == "demo"


@pytest.mark.parametrize(
    "body, reason",
    [
        (gzip.compress(b"x" * 600) * 2, "index_too_large"),
        (gzip.compress(b"x") + b"garbage", "bad_index_encoding"),
        (gzip.compress(b"x") + gzip.compress(b"y")[:-4], "bad_index_encoding"),
    ],
)
def test_gzip_parts_share_the_limit(body: bytes, reason: str) -> None:
    with pytest.raises(pp._Refused) as refused:
        pp._decompress(body, "gzip", 1000)
    assert refused.value.reason == reason


def test_index_urls_carry_the_port_when_the_host_header_does_not(relay: Relay) -> None:
    _, _, body = relay.request("/pypi/simple/demo/", headers={"Host": "ci-package-proxy"})
    url = json.loads(body)["files"][0]["url"]
    assert url.startswith(f"http://ci-package-proxy:{relay.port}/pypi/files/")


def test_many_gzip_parts_are_read_in_small_pieces(monkeypatch: pytest.MonkeyPatch) -> None:
    sizes: list[int] = []
    original = pp.zlib.decompressobj

    class Decoder:
        def __init__(self, wbits: int) -> None:
            self._decoder = original(wbits=wbits)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._decoder, name)

        def decompress(self, data: Any, limit: int) -> bytes:
            sizes.append(len(data))
            return self._decoder.decompress(data, limit)

    monkeypatch.setattr(pp.zlib, "decompressobj", Decoder)
    part, empty = gzip.compress(b"x"), gzip.compress(b"")
    # What a decoder copies at the end of its part stays small, however long the rest is.
    assert pp._decompress(part * 3000, "gzip", 3000) == b"x" * 3000
    assert max(sizes) <= 1024
    big = os.urandom(5000)
    assert pp._decompress(gzip.compress(big), "gzip", 5000) == big
    with pytest.raises(pp._Refused) as refused:
        pp._decompress(empty * 10_001, "gzip", 1000)
    assert refused.value.reason == "bad_index_encoding"


@pytest.mark.parametrize(
    ("url", "shown"),
    [
        ("http://h.example/a@b/c", "http://h.example/a@b/c"),
        ("http://h.example/a/c", "http://h.example/a/c"),
        ("http://h.example?x=secret", "http://h.example?<redacted>"),
        ("http://pypi.org?token=u@SECRET", "http://<redacted>"),
        ("http://pypi.org#u@SECRET", "http://<redacted>"),
        ("http://u:p?w@h/a?k=x@SECRET", "http://<redacted>"),
        ("http://u:SEC?RET@h/a", "http://<redacted>"),
        ("http://u:SEC#RET@h/a#x@SECRET", "http://<redacted>"),
        ("http://h.example/a#secret", "http://h.example/a#<redacted>"),
        ("http://h.example/a?x=u@SECRET", "http://h.example/a?<redacted>"),
        ("http://h.example/a#x=u@SECRET", "http://h.example/a#<redacted>"),
        ("http://h.example/a?x=secret#secret", "http://h.example/a?<redacted>"),
        ("http://user:secret@h.example/a", "http://<redacted>@h.example/a"),
        ("http://user:se?cret@h.example/a", "http://<redacted>"),
        ("http://user:se#cret@h.example/a?secret", "http://<redacted>"),
        ("http://user:se?cr/et@h.example/a", "http://<redacted>"),
        ("http://user@secret@h.example", "http://<redacted>@h.example"),
        ("user:se?cret@h.example:443", "<redacted>"),
        ("/pypi/simple/demo/#secret", "/pypi/simple/demo/#<redacted>"),
    ],
)
def test_logged_urls_have_no_secret(url: str, shown: str) -> None:
    assert pp._loggable_url(url) == shown
    # The export applies it once more.
    assert pp._loggable_url(shown) == shown


# --- review leftovers (Issue #151) -----------------------------------------------------------


def test_a_new_connection_reads_the_control_table_before_it_is_admitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pp, "POLL_SECONDS", 60.0)
    ctrl, status_dir = tmp_path / "ctrl", tmp_path / "status"
    pp.initialize_control_dir(ctrl)
    pp.register_package_attempt(ctrl, **JOB)
    registry = pp.RelayRegistry(ctrl_dir=ctrl, status_dir=status_dir, limits=pp.RelayLimits())
    left, right = socket.socketpair()
    try:
        first = registry.admit(left, JOB["container_ip"])
        assert first is not None and first.record is not None and first.refusal is None
        registry.release(first)
        assert pp.revoke_package_attempt(ctrl, **JOB) == 2
        second = registry.admit(right, JOB["container_ip"])
        assert second is not None
        assert second.record is None
        assert second.refusal == ("not_registered", 403)
        registry.release(second)
    finally:
        left.close()
        right.close()
        registry.close()


@pytest.mark.parametrize(
    "url",
    [
        "a" * (pp.MAX_LOGGED_URL + 50) + "//?user@SECRET",
        "http://user:SECRET@" + "h" * (pp.MAX_LOGGED_URL + 20) + "/?token=SECRET",
    ],
)
def test_logged_urls_are_redacted_before_they_are_cut(url: str) -> None:
    shown = pp._loggable_url(url)
    assert "SECRET" not in shown
    assert len(shown) <= pp.MAX_LOGGED_URL
    assert pp._loggable_url(shown) == shown
