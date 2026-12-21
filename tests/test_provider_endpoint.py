"""Tests for the connect-only `endpoint` provider (Issue #43)."""

from __future__ import annotations

import json
import socket
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest

from commandinfer import batch, cli, vllm_proxy
from commandinfer.providers import runpod
from commandinfer.providers.base import (
    AuthenticationError,
    InstanceInfo,
    InstanceStatus,
    ProviderCapabilities,
)
from commandinfer.providers.endpoint import (
    EndpointProvider,
    endpoint_allows_local_upstream,
)

AUTH_FAILURE_MARKER = "SERVER_AUTH_FAILURE_BODY_MARKER"


class _FakeOpenAIServer:
    def __init__(
        self,
        *,
        models: tuple[str, ...] = ("test-model",),
        required_api_key: str | None = None,
        models_status: int = 200,
        chat_status: int = 200,
        metrics_enabled: bool = True,
        redirect_to: str | None = None,
    ) -> None:
        self.models = list(models)
        self.required_api_key = required_api_key
        self.models_status = models_status
        self.chat_status = chat_status
        self.metrics_enabled = metrics_enabled
        self.redirect_to = redirect_to
        self.requests: list[tuple[str, str, dict[str, str]]] = []
        self.models_requests = 0
        self.chat_requests = 0
        self.metrics_requests = 0
        self.auth_failures = 0
        self.chat_payloads: list[dict[str, Any]] = []
        self.port = 0
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def url(self, suffix: str = "") -> str:
        return f"http://127.0.0.1:{self.port}{suffix}"

    def start(self) -> _FakeOpenAIServer:
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return None

            def _send(
                self,
                status: int,
                body: bytes = b"",
                content_type: str = "application/json",
                extra_headers: dict[str, str] | None = None,
            ) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                for key, value in (extra_headers or {}).items():
                    self.send_header(key, value)
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def _authorized(self) -> bool:
                if outer.required_api_key is None:
                    return True
                return self.headers.get("Authorization") == f"Bearer {outer.required_api_key}"

            def _reject_auth(self) -> None:
                outer.auth_failures += 1
                self._send(
                    401,
                    json.dumps({"error": AUTH_FAILURE_MARKER}).encode("utf-8"),
                )

            def do_GET(self) -> None:
                outer.requests.append(("GET", self.path, dict(self.headers)))
                if self.path == "/v1/models":
                    outer.models_requests += 1
                    if outer.redirect_to is not None:
                        self._send(302, b"", extra_headers={"Location": outer.redirect_to})
                        return
                    if not self._authorized():
                        self._reject_auth()
                        return
                    if outer.models_status != 200:
                        self._send(outer.models_status, b'{"error": "unavailable"}')
                        return
                    self._send(
                        200,
                        json.dumps(
                            {
                                "object": "list",
                                "data": [{"id": model_id} for model_id in outer.models],
                            }
                        ).encode("utf-8"),
                    )
                    return
                if self.path == "/metrics":
                    outer.metrics_requests += 1
                    if outer.metrics_enabled:
                        text = (
                            'vllm:prefix_cache_hits_total{model="test"} 500\n'
                            'vllm:prefix_cache_queries_total{model="test"} 1000\n'
                        )
                        self._send(200, text.encode("utf-8"), content_type="text/plain")
                        return
                    self._send(404)
                    return
                self._send(404)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(length) if length else b""
                outer.requests.append(("POST", self.path, dict(self.headers)))
                if self.path == "/v1/chat/completions":
                    outer.chat_requests += 1
                    try:
                        outer.chat_payloads.append(json.loads(raw.decode("utf-8")))
                    except json.JSONDecodeError:
                        outer.chat_payloads.append({})
                    if not self._authorized():
                        self._reject_auth()
                        return
                    if outer.chat_status != 200:
                        self._send(outer.chat_status, b'{"error": "unavailable"}')
                        return
                    self._send(
                        200,
                        json.dumps(
                            {
                                "id": "chatcmpl-test",
                                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                            }
                        ).encode("utf-8"),
                    )
                    return
                self._send(404)

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        httpd.daemon_threads = True
        self.port = httpd.server_address[1]
        self._httpd = httpd
        self._thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._httpd is None:
            return
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self._httpd = None
        self._thread = None

    def __enter__(self) -> _FakeOpenAIServer:
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.stop()


@pytest.fixture
def server_factory() -> Iterator[Any]:
    created: list[_FakeOpenAIServer] = []

    def _make(**kwargs: Any) -> _FakeOpenAIServer:
        server = _FakeOpenAIServer(**kwargs).start()
        created.append(server)
        return server

    yield _make
    for server in created:
        server.stop()


@pytest.fixture
def proxy_server_factory() -> Iterator[Any]:
    servers: list[vllm_proxy._VLLMProxyServer] = []
    threads: list[threading.Thread] = []

    def _make(upstream: vllm_proxy.UpstreamConfig) -> tuple[str, int]:
        proxy = vllm_proxy.create_proxy_server(
            listen_host="127.0.0.1",
            listen_port=0,
            upstream=upstream,
            allowed_hosts=["ci-vllm-proxy"],
        )
        port = proxy.server_address[1]
        thread = threading.Thread(target=proxy.serve_forever, daemon=True)
        thread.start()
        servers.append(proxy)
        threads.append(thread)
        return "ci-vllm-proxy", port

    yield _make
    for proxy in servers:
        proxy.shutdown()
        proxy.server_close()
    for thread in threads:
        thread.join(timeout=5.0)


def _write_tasks(path: Path, entries: list[dict[str, Any]]) -> Path:
    path.write_text("\n".join(json.dumps(entry) for entry in entries) + "\n", encoding="utf-8")
    return path


def _env_dump_script(dump: Path, names: tuple[str, ...] = ()) -> str:
    return (
        "import json, os; "
        f"open({str(dump)!r}, 'w').write(json.dumps({{"
        "'base_url': os.environ.get('COMMANDINFER_BASE_URL'), "
        "'api_key': os.environ.get('COMMANDINFER_API_KEY'), "
        "'model': os.environ.get('COMMANDINFER_MODEL'), "
        "'budget': os.environ.get('COMMANDINFER_CONTEXT_BUDGET'), "
        f"'present': {{name: name in os.environ for name in {list(names)!r}}}"
        "}))"
    )


def _free_closed_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _cloud_operation_spy(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []

    def _record(name: str):
        def _fn(*_args: Any, **_kwargs: Any) -> Any:
            calls.append(name)
            raise AssertionError(f"cloud operation attempted: {name}")

        return _fn

    monkeypatch.setattr(runpod.RunPodProvider, "__init__", _record("init"))
    monkeypatch.setattr(runpod.RunPodProvider, "provision", _record("provision"))
    monkeypatch.setattr(runpod.RunPodProvider, "wait_until_ready", _record("wait_until_ready"))
    monkeypatch.setattr(runpod.RunPodProvider, "terminate", _record("terminate"))
    monkeypatch.setattr(runpod.RunPodProvider, "get_cost_estimate", _record("get_cost_estimate"))
    monkeypatch.setattr(runpod.RunPodProvider, "_graphql", _record("graphql"))
    monkeypatch.setattr(runpod.RunPodProvider, "_terminate_via_rest", _record("rest"))
    return calls


@contextmanager
def _block_httpx(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    calls: list[str] = []

    def _block_client(*args: Any, **kwargs: Any) -> Any:
        calls.append("Client")
        raise AssertionError("on-demand httpx.Client creation must not happen")

    async def _block_async_client(*args: Any, **kwargs: Any) -> Any:
        calls.append("AsyncClient")
        raise AssertionError("httpx.AsyncClient creation must not happen")

    monkeypatch.setattr(httpx, "Client", _block_client)
    monkeypatch.setattr(httpx, "AsyncClient", _block_async_client)
    yield calls


def _fake_managed_provider() -> Any:
    class _FakeBatchProvider:
        name = "runpod"
        capabilities = ProviderCapabilities(
            billing=True,
            managed_lifecycle=True,
            default_concurrency=16,
        )

        def provision(
            self,
            gpu_type: str,
            model_config: str,
            volume_id: str | None = None,
            vllm_overrides: dict[str, Any] | None = None,
        ) -> InstanceInfo:
            return InstanceInfo(
                instance_id="pod_batch_ep",
                endpoint_url="https://pod_batch_ep.invalid",
                provider="runpod",
                gpu_type=gpu_type,
                model_config=model_config,
                hourly_cost_usd=1.0,
                api_key="ci-key",
                status=InstanceStatus.STARTING,
            )

        def wait_until_ready(self, instance_id: str, timeout: int = 180) -> str:
            return "https://pod_batch_ep.invalid"

        def get_cost_estimate(self, instance_id: str) -> float:
            return 0.0

        def terminate(self, instance_id: str) -> None:
            return None

        @contextmanager
        def managed_instance(
            self,
            gpu_type: str,
            model_config: str,
            volume_id: str | None = None,
            timeout: int = 180,
            vllm_overrides: dict[str, Any] | None = None,
        ) -> Iterator[InstanceInfo]:
            instance = self.provision(gpu_type, model_config, volume_id, vllm_overrides)
            instance.endpoint_url = self.wait_until_ready(instance.instance_id, timeout=timeout)
            instance.status = InstanceStatus.READY
            try:
                yield instance
            finally:
                self.terminate(instance.instance_id)

    return _FakeBatchProvider()


@pytest.mark.parametrize(
    "suffix",
    ["/v1", "/v1/", ""],
)
def test_endpoint_exec_normalizes_base_url_and_checks_models(
    suffix: str,
    server_factory: Any,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    server = server_factory(models=("local-model",))
    dump = tmp_path / "env.json"
    rc = cli.main(
        [
            "exec",
            "--provider",
            "endpoint",
            "--endpoint-url",
            server.url(suffix),
            "--served-model-name",
            "local-model",
            "--context-length",
            "8192",
            "--",
            sys.executable,
            "-c",
            _env_dump_script(dump),
        ]
    )
    assert rc == 0
    assert server.models_requests == 1
    assert server.requests[0][1] == "/v1/models"
    data = json.loads(dump.read_text(encoding="utf-8"))
    assert data["base_url"] == server.url("/v1")
    assert data["model"] == "local-model"
    assert data["budget"] == "4096"
    err = capsys.readouterr().err
    assert "provider=endpoint" in err
    assert f"endpoint_url={server.url('/v1')}" in err
    assert "served_model_name=local-model" in err


def test_endpoint_batch_default_concurrency_summary_and_env(
    server_factory: Any,
    tmp_path: Path,
) -> None:
    server = server_factory(models=("batch-model",))
    dump = tmp_path / "batch_env.json"
    tasks_file = _write_tasks(
        tmp_path / "tasks.jsonl",
        [{"id": "t1", "cmd": [sys.executable, "-c", _env_dump_script(dump)]}],
    )
    out_dir = tmp_path / "out"
    rc = cli.main(
        [
            "batch",
            "--provider",
            "endpoint",
            "--endpoint-url",
            server.url("/v1"),
            "--served-model-name",
            "batch-model",
            "--context-length",
            "8192",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["provider"] == "endpoint"
    assert summary["endpoint_url"] == server.url("/v1")
    assert summary["served_model_name"] == "batch-model"
    assert summary["concurrency"] == 4
    assert summary["cloud_type"] is None
    data = json.loads(dump.read_text(encoding="utf-8"))
    assert data["base_url"] == server.url("/v1")
    assert data["model"] == "batch-model"
    assert data["budget"] == "4096"
    assert server.models_requests == 1
    assert all(path.startswith("/v1/") or path == "/metrics" for _m, path, _h in server.requests)


def test_endpoint_runpod_default_concurrency_is_16(tmp_path: Path) -> None:
    dump = tmp_path / "runpod_batch_env.json"
    tasks_file = _write_tasks(
        tmp_path / "tasks.jsonl",
        [{"id": "t1", "cmd": [sys.executable, "-c", _env_dump_script(dump)]}],
    )
    out_dir = tmp_path / "out_runpod"
    fake = _fake_managed_provider()
    rc = cli.main(
        [
            "batch",
            "--config",
            "qwen3.8-27b",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(out_dir),
        ],
        provider_factory=lambda **_: fake,  # type: ignore[arg-type]
    )
    assert rc == 0
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["concurrency"] == 16


def test_endpoint_concurrency_over_default_warns_but_runs(
    server_factory: Any,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    server = server_factory(models=("batch-model",))
    tasks_file = _write_tasks(
        tmp_path / "tasks.jsonl",
        [{"id": "t1", "cmd": [sys.executable, "-c", "pass"]}],
    )
    out_dir = tmp_path / "out_conc"
    rc = cli.main(
        [
            "batch",
            "--provider",
            "endpoint",
            "--endpoint-url",
            server.url("/v1"),
            "--served-model-name",
            "batch-model",
            "--context-length",
            "8192",
            "--concurrency",
            "5",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    err = capsys.readouterr().err
    assert "--concurrency" in err and "exceeds" in err
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["concurrency"] == 5


def test_endpoint_bench_runs_without_base_url_or_provision_and_zero_cost(
    server_factory: Any,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    server = server_factory(models=("bench-model",))
    json_out = tmp_path / "bench.json"
    rc = cli.main(
        [
            "bench",
            "--provider",
            "endpoint",
            "--endpoint-url",
            server.url("/v1"),
            "--served-model-name",
            "bench-model",
            "--concurrency",
            "2",
            "--num-requests",
            "2",
            "--no-warmup",
            "--json-out",
            str(json_out),
        ]
    )
    assert rc == 0
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["model"] == "bench-model"
    assert payload["base_url"] == server.url("/v1")
    assert payload["hourly_rate_usd"] == 0.0
    assert payload["batch_cost_usd"] == 0.0
    assert payload["succeeded"] == 2
    assert server.models_requests == 1
    assert server.chat_requests == 2
    assert all(item["model"] == "bench-model" for item in server.chat_payloads)
    out = capsys.readouterr().out
    assert "@$0.00/hr" in out


def test_endpoint_model_alias_for_bench_and_conflicting_model_exits_2(
    server_factory: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    server = server_factory(models=("alias-model",))
    rc_alias = cli.main(
        [
            "bench",
            "--provider",
            "endpoint",
            "--endpoint-url",
            server.url("/v1"),
            "--model",
            "alias-model",
            "--concurrency",
            "1",
            "--num-requests",
            "1",
            "--no-warmup",
        ]
    )
    assert rc_alias == 0
    assert server.chat_payloads[0]["model"] == "alias-model"
    capsys.readouterr()

    server.requests.clear()
    with _block_httpx(monkeypatch) as network_calls:
        rc_conflict = cli.main(
            [
                "bench",
                "--provider",
                "endpoint",
                "--endpoint-url",
                server.url("/v1"),
                "--model",
                "alias-model",
                "--served-model-name",
                "other-model",
            ]
        )
    assert rc_conflict == 2
    assert network_calls == []
    assert server.requests == []
    err = capsys.readouterr().err
    assert "--model" in err and "--served-model-name" in err


def test_endpoint_api_key_env_used_stripped_and_not_printed(
    server_factory: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    server = server_factory(models=("local-model",), required_api_key="ep-dummy-key-123")
    monkeypatch.setenv("MY_ENDPOINT_KEY", "ep-dummy-key-123")
    monkeypatch.setenv("VLLM_API_KEY", "parent-vllm-key-should-not-be-used")
    dump = tmp_path / "key_env.json"
    rc = cli.main(
        [
            "exec",
            "--provider",
            "endpoint",
            "--endpoint-url",
            server.url("/v1"),
            "--served-model-name",
            "local-model",
            "--context-length",
            "8192",
            "--endpoint-api-key-env",
            "MY_ENDPOINT_KEY",
            "--",
            sys.executable,
            "-c",
            _env_dump_script(dump, ("MY_ENDPOINT_KEY",)),
        ]
    )
    assert rc == 0
    data = json.loads(dump.read_text(encoding="utf-8"))
    assert data["present"] == {"MY_ENDPOINT_KEY": False}
    assert data["api_key"] == "ep-dummy-key-123"
    assert server.requests[0][2].get("Authorization") == "Bearer ep-dummy-key-123"
    out, err = capsys.readouterr()
    assert "ep-dummy-key-123" not in out + err
    assert "parent-vllm-key-should-not-be-used" not in out + err


def test_endpoint_never_uses_parent_vllm_api_key_without_key_env(
    server_factory: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = server_factory(models=("local-model",))
    monkeypatch.setenv("VLLM_API_KEY", "parent-vllm-key-should-not-be-used")
    rc = cli.main(
        [
            "exec",
            "--provider",
            "endpoint",
            "--endpoint-url",
            server.url("/v1"),
            "--served-model-name",
            "local-model",
            "--context-length",
            "8192",
            "--",
            sys.executable,
            "-c",
            "pass",
        ]
    )
    assert rc == 0
    assert "Authorization" not in server.requests[0][2]


@pytest.mark.parametrize("kind", ["unset", "empty", "reserved", "management", "collision"])
def test_endpoint_api_key_env_invalid_exits_2_without_network(
    kind: str,
    server_factory: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    server = server_factory(models=("local-model",))
    extra: list[str] = []
    env_name = "SYNTHETIC_ENDPOINT_KEY"
    if kind == "unset":
        monkeypatch.delenv(env_name, raising=False)
    elif kind == "empty":
        monkeypatch.setenv(env_name, "")
    elif kind == "reserved":
        env_name = "COMMANDINFER_ENDPOINT_KEY"
        monkeypatch.setenv(env_name, "synthetic-value")
    elif kind == "management":
        env_name = "RUNPOD_API_KEY"
        monkeypatch.setenv(env_name, "synthetic-management-value")
    else:
        monkeypatch.setenv("RUNPOD_API_KEY", "synthetic-shared-value")
        env_name = "SYNTHETIC_ENDPOINT_KEY"
        monkeypatch.setenv(env_name, "synthetic-shared-value")
    extra = ["--endpoint-api-key-env", env_name]
    rc = cli.main(
        [
            "exec",
            "--provider",
            "endpoint",
            "--endpoint-url",
            server.url("/v1"),
            "--served-model-name",
            "local-model",
            "--context-length",
            "8192",
            *extra,
            "--",
            sys.executable,
            "-c",
            "pass",
        ]
    )
    assert rc == 2
    assert server.requests == []
    err = capsys.readouterr().err
    assert (env_name in err) or ("RUNPOD_API_KEY" in err)
    assert "synthetic-value" not in err
    assert "synthetic-management-value" not in err
    assert "synthetic-shared-value" not in err


@pytest.mark.parametrize("command", ["exec", "batch", "bench"])
def test_endpoint_missing_model_and_stopped_server_exit_1(
    command: str,
    server_factory: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cloud_calls = _cloud_operation_spy(monkeypatch)
    server = server_factory(models=("other-model",))
    tasks_file = _write_tasks(
        tmp_path / "tasks.jsonl",
        [{"id": "t1", "cmd": [sys.executable, "-c", "pass"]}],
    )

    def _argv(url: str, served: str) -> list[str]:
        if command == "exec":
            return [
                "exec",
                "--provider",
                "endpoint",
                "--endpoint-url",
                url,
                "--served-model-name",
                served,
                "--context-length",
                "8192",
                "--",
                sys.executable,
                "-c",
                "pass",
            ]
        if command == "batch":
            return [
                "batch",
                "--provider",
                "endpoint",
                "--endpoint-url",
                url,
                "--served-model-name",
                served,
                "--context-length",
                "8192",
                "--tasks",
                str(tasks_file),
                "--output-dir",
                str(tmp_path / f"out_{command}"),
            ]
        return [
            "bench",
            "--provider",
            "endpoint",
            "--endpoint-url",
            url,
            "--served-model-name",
            served,
            "--num-requests",
            "1",
        ]

    rc = cli.main(_argv(server.url("/v1"), "missing-model"))
    assert rc == 1
    err = capsys.readouterr().err
    assert "missing-model" in err
    assert "other-model" in err
    assert "omlx serve --model-dir" in err
    assert server.url("/v1") not in err
    assert server.models_requests == 1

    stopped_port = _free_closed_port()
    rc_stopped = cli.main(_argv(f"http://127.0.0.1:{stopped_port}", "missing-model"))
    assert rc_stopped == 1
    err_stopped = capsys.readouterr().err
    assert "Cannot reach" in err_stopped
    assert f"http://127.0.0.1:{stopped_port}" not in err_stopped
    assert cloud_calls == []


def test_endpoint_direct_wait_rejects_redirect_without_contacting_other_host(
    server_factory: Any,
) -> None:
    from commandinfer.providers.base import ProviderError

    other = server_factory(models=("other-model",))
    upstream = server_factory(
        models=("local-model",),
        redirect_to=f"http://127.0.0.1:{other.port}/v1/models",
    )
    provider = EndpointProvider(
        endpoint_url=upstream.url("/v1"),
        served_model_name="local-model",
    )
    with pytest.raises(ProviderError) as exc_info:
        provider.wait_until_ready("endpoint", timeout=5)
    assert other.requests == []
    assert upstream.models_requests == 1
    assert f"127.0.0.1:{other.port}" not in str(exc_info.value)


def test_endpoint_direct_connection_only_contacts_configured_host(
    server_factory: Any,
    tmp_path: Path,
) -> None:
    configured = server_factory(models=("local-model",))
    other = server_factory(models=("other-model",))
    dump = tmp_path / "direct_env.json"
    rc = cli.main(
        [
            "exec",
            "--provider",
            "endpoint",
            "--endpoint-url",
            configured.url("/v1"),
            "--served-model-name",
            "local-model",
            "--context-length",
            "8192",
            "--",
            sys.executable,
            "-c",
            _env_dump_script(dump),
        ]
    )
    assert rc == 0
    assert configured.models_requests == 1
    assert other.requests == []


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--endpoint-url", "http://user:pass@127.0.0.1:8000/v1"],
        ["--endpoint-url", "http://192.168.1.10:8000/v1"],
        ["--endpoint-url", "http://127.0.0.1:8000/v1", "--reuse"],
    ],
)
def test_endpoint_isolated_rejected_urls_and_conflicts_never_start_proxy(
    extra_args: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    started: list[dict[str, Any]] = []

    def _fake_start(**kwargs: Any) -> vllm_proxy.IsolatedProxyHandle:
        started.append(dict(kwargs))
        raise AssertionError("proxy must not be started for rejected arguments")

    monkeypatch.setattr(batch, "start_isolated_proxy", _fake_start)
    tasks_file = _write_tasks(
        tmp_path / "tasks.jsonl",
        [{"id": "t1", "cmd": [sys.executable, "-c", "pass"]}],
    )
    with _block_httpx(monkeypatch) as network_calls:
        rc = cli.main(
            [
                "batch",
                "--provider",
                "endpoint",
                "--served-model-name",
                "local-model",
                "--context-length",
                "8192",
                *extra_args,
                "--tasks",
                str(tasks_file),
                "--output-dir",
                str(tmp_path / "out_iso_conflict"),
                "--isolate-network",
            ]
        )
    assert rc == 2
    assert started == []
    assert network_calls == []
    capsys.readouterr()


def test_endpoint_record_reuse_rejected_without_state_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    state_file = tmp_path / "instances.json"
    cli.save_state(
        state_file,
        {
            "endpoint_record": {
                "instance_id": "endpoint_record",
                "provider": "endpoint",
                "endpoint_url": "http://127.0.0.1:8000/v1",
                "openai_base_url": "http://127.0.0.1:8000/v1",
                "served_model_name": "local-model",
                "model_config": "qwen3.8-27b",
                "api_key": "ci-key",
            }
        },
    )
    original = state_file.read_text(encoding="utf-8")
    with _block_httpx(monkeypatch) as network_calls:
        rc = cli.main(
            [
                "--state-file",
                str(state_file),
                "exec",
                "--reuse",
                "--",
                sys.executable,
                "-c",
                "pass",
            ]
        )
    assert rc == 2
    assert network_calls == []
    assert "endpoint" in capsys.readouterr().err
    assert state_file.read_text(encoding="utf-8") == original


def test_batch_reuse_non_runpod_record_sets_cloud_type_null(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from commandinfer.providers.base import ComputeProvider
    from commandinfer.providers.registry import register_provider, unregister_provider

    class _ReuseOnlyProvider(ComputeProvider):
        name = "reuse-fake"
        capabilities = ProviderCapabilities(billing=False, managed_lifecycle=True)
        default_model_config = "qwen3.8-27b"

        def provision(self, gpu_type, model_config, volume_id=None):
            raise AssertionError("must not provision in reuse mode")

        def wait_until_ready(self, instance_id, timeout=180):
            raise AssertionError("must not wait in reuse mode")

        def get_cost_estimate(self, instance_id):
            return 0.0

        def terminate(self, instance_id):
            return None

    register_provider("reuse-fake", _ReuseOnlyProvider)
    try:
        state_file = tmp_path / "instances.json"
        cli.save_state(
            state_file,
            {
                "pod_reuse_fake": {
                    "instance_id": "pod_reuse_fake",
                    "provider": "reuse-fake",
                    "openai_base_url": "https://pod_reuse_fake.invalid/v1",
                    "api_key": "ci-safe-key",
                    "model_config": "qwen3.8-27b",
                    "hourly_cost_usd": 1.0,
                }
            },
        )
        monkeypatch.setattr(batch, "fetch_vllm_metrics", lambda *a, **kw: None)
        monkeypatch.setattr(batch, "check_vllm_health", lambda *a, **kw: True)
        tasks_file = _write_tasks(
            tmp_path / "tasks.jsonl",
            [{"id": "t1", "cmd": [sys.executable, "-c", "pass"]}],
        )
        out_dir = tmp_path / "out_reuse_fake"
        rc = cli.main(
            [
                "--state-file",
                str(state_file),
                "batch",
                "--reuse",
                "--tasks",
                str(tasks_file),
                "--output-dir",
                str(out_dir),
            ]
        )
        assert rc == 0
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        assert summary["provider"] == "reuse-fake"
        assert summary["cloud_type"] is None
        assert summary["endpoint_url"] == "https://pod_reuse_fake.invalid/v1"
    finally:
        unregister_provider("reuse-fake")


def test_endpoint_auth_failure_exits_1_and_hides_dummy_key_and_body(
    server_factory: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    server = server_factory(models=("local-model",), required_api_key="correct-key")
    monkeypatch.setenv("SYNTHETIC_DUMMY_KEY", "dummy-auth-key-should-not-leak")
    rc = cli.main(
        [
            "exec",
            "--provider",
            "endpoint",
            "--endpoint-url",
            server.url("/v1"),
            "--served-model-name",
            "local-model",
            "--context-length",
            "8192",
            "--endpoint-api-key-env",
            "SYNTHETIC_DUMMY_KEY",
            "--",
            sys.executable,
            "-c",
            "pass",
        ]
    )
    assert rc == 1
    out, err = capsys.readouterr()
    combined = out + err
    assert "authentication" in err.lower()
    assert "dummy-auth-key-should-not-leak" not in combined
    assert AUTH_FAILURE_MARKER not in combined
    assert server.auth_failures == 1

    provider = EndpointProvider(
        endpoint_url=server.url("/v1"),
        api_key_env="SYNTHETIC_DUMMY_KEY",
        served_model_name="local-model",
    )
    with pytest.raises(AuthenticationError) as exc_info:
        provider.wait_until_ready("endpoint", timeout=5)
    assert "dummy-auth-key-should-not-leak" not in str(exc_info.value)
    assert AUTH_FAILURE_MARKER not in str(exc_info.value)


def test_endpoint_context_warnings_and_safe_default(
    server_factory: Any,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    server = server_factory(models=("local-model", "cfg-model"))
    dump = tmp_path / "default_ctx.json"
    rc_default = cli.main(
        [
            "exec",
            "--provider",
            "endpoint",
            "--endpoint-url",
            server.url("/v1"),
            "--served-model-name",
            "local-model",
            "--",
            sys.executable,
            "-c",
            _env_dump_script(dump),
        ]
    )
    assert rc_default == 0
    data = json.loads(dump.read_text(encoding="utf-8"))
    assert data["model"] == "local-model"
    assert data["budget"] == str(32768 - 4096)
    err = capsys.readouterr().err
    assert "WARNING" in err
    assert "--context-length" in err
    assert "32768" in err
    assert "qwen3.8-27b" in err

    config_path = tmp_path / "local-model.yaml"
    config_path.write_text(
        "model:\n"
        "  id: local/cfg-model\n"
        "  served_model_name: cfg-model\n"
        "vllm:\n"
        "  max_model_len: 40960\n",
        encoding="utf-8",
    )
    dump_cfg = tmp_path / "cfg_ctx.json"
    rc_cfg = cli.main(
        [
            "exec",
            "--provider",
            "endpoint",
            "--endpoint-url",
            server.url("/v1"),
            "--config",
            str(config_path),
            "--",
            sys.executable,
            "-c",
            _env_dump_script(dump_cfg),
        ]
    )
    assert rc_cfg == 0
    cfg_data = json.loads(dump_cfg.read_text(encoding="utf-8"))
    assert cfg_data["model"] == "cfg-model"
    assert cfg_data["budget"] == str(40960 - 4096)
    err_cfg = capsys.readouterr().err
    assert "--context-length" in err_cfg
    assert "max_model_len" in err_cfg

    dump_explicit = tmp_path / "explicit_ctx.json"
    rc_explicit = cli.main(
        [
            "exec",
            "--provider",
            "endpoint",
            "--endpoint-url",
            server.url("/v1"),
            "--config",
            str(config_path),
            "--context-length",
            "16384",
            "--",
            sys.executable,
            "-c",
            _env_dump_script(dump_explicit),
        ]
    )
    assert rc_explicit == 0
    explicit_data = json.loads(dump_explicit.read_text(encoding="utf-8"))
    assert explicit_data["budget"] == str(16384 - 4096)
    assert "--context-length is not set" not in capsys.readouterr().err


def test_endpoint_config_absent_requires_served_model_name_without_network(
    server_factory: Any,
    capsys: pytest.CaptureFixture[str],
) -> None:
    server = server_factory(models=("local-model",))
    rc = cli.main(
        [
            "exec",
            "--provider",
            "endpoint",
            "--endpoint-url",
            server.url("/v1"),
            "--",
            sys.executable,
            "-c",
            "pass",
        ]
    )
    assert rc == 2
    assert server.requests == []
    assert "--served-model-name" in capsys.readouterr().err


def test_endpoint_context_length_and_concurrency_must_be_positive(
    server_factory: Any,
) -> None:
    server = server_factory(models=("local-model",))
    for value in ("0", "-1", "abc"):
        with pytest.raises(SystemExit) as exc_info:
            cli.main(
                [
                    "exec",
                    "--provider",
                    "endpoint",
                    "--endpoint-url",
                    server.url("/v1"),
                    "--served-model-name",
                    "local-model",
                    "--context-length",
                    value,
                    "--",
                    sys.executable,
                    "-c",
                    "pass",
                ]
            )
        assert exc_info.value.code == 2
    with pytest.raises(SystemExit) as exc_info:
        cli.main(
            [
                "batch",
                "--provider",
                "endpoint",
                "--endpoint-url",
                server.url("/v1"),
                "--served-model-name",
                "local-model",
                "--concurrency",
                "0",
                "--tasks",
                "missing.jsonl",
            ]
        )
    assert exc_info.value.code == 2
    assert server.requests == []


@pytest.mark.parametrize(
    "url,expected",
    [
        ("http://127.0.0.1:8000/v1", True),
        ("http://127.0.0.1:8000", True),
        ("http://localhost:8000/v1", True),
        ("http://[::1]:8000/v1", True),
        ("http://host.docker.internal:8000/v1", True),
        ("http://169.254.169.254/latest/meta-data", False),
        ("http://192.168.1.10:8000/v1", False),
        ("http://127.0.0.1.evil.com:8000/v1", False),
        ("http://localhost.evil.com:8000/v1", False),
        ("https://10.0.0.1:8000/v1", False),
        ("https://127.0.0.1.evil.com:8000/v1", False),
    ],
)
def test_endpoint_allow_local_upstream_exact_host_match(url: str, expected: bool) -> None:
    assert endpoint_allows_local_upstream(url) is expected


def test_endpoint_isolate_network_auto_local_upstream_only_for_exact_local_hosts(
    server_factory: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = server_factory(models=("local-model",))
    started: list[dict[str, Any]] = []
    torn_down: list[str] = []

    def _fake_start(**kwargs: Any) -> vllm_proxy.IsolatedProxyHandle:
        started.append(dict(kwargs))
        return vllm_proxy.IsolatedProxyHandle(
            network_name="ci-net-endpoint-local",
            container_name="ci-proxy-endpoint-local",
            proxy_alias="ci-vllm-proxy",
            proxy_url="http://ci-vllm-proxy:8080/v1",
        )

    def _fake_teardown(handle: vllm_proxy.IsolatedProxyHandle) -> dict[str, Any]:
        torn_down.append(handle.container_name)
        return {"container_removed": True, "network_removed": True}

    def _fake_cleanup(bid: str, **_kwargs: Any) -> dict[str, Any]:
        return {
            "batch_id": bid,
            "swept_container_ids": [],
            "unstopped_containers": 0,
            "swept_network_ids": [],
            "leftover_networks": [],
            "error": None,
        }

    monkeypatch.setattr(batch, "start_isolated_proxy", _fake_start)
    monkeypatch.setattr(batch, "teardown_isolated_proxy", _fake_teardown)
    monkeypatch.setattr(batch, "cleanup_batch_docker_containers", _fake_cleanup)
    monkeypatch.setattr(batch, "fetch_vllm_metrics", lambda *a, **kw: None)
    monkeypatch.setattr(batch, "check_vllm_health", lambda *a, **kw: True)
    monkeypatch.setenv("ISOLATED_ENDPOINT_KEY", "isolated-endpoint-key")
    dump = tmp_path / "isolated_env.json"
    tasks_file = _write_tasks(
        tmp_path / "tasks.jsonl",
        [
            {
                "id": "t1",
                "mode": "docker",
                "cmd": [
                    sys.executable,
                    "-c",
                    _env_dump_script(dump, ("ISOLATED_ENDPOINT_KEY",)),
                ],
            }
        ],
    )
    out_dir = tmp_path / "out_iso_endpoint"
    rc = cli.main(
        [
            "batch",
            "--provider",
            "endpoint",
            "--endpoint-url",
            server.url("/v1"),
            "--served-model-name",
            "local-model",
            "--context-length",
            "8192",
            "--endpoint-api-key-env",
            "ISOLATED_ENDPOINT_KEY",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(out_dir),
            "--isolate-network",
            "--concurrency",
            "1",
        ]
    )
    assert rc == 0
    assert len(started) == 1
    assert started[0]["upstream_url"] == server.url("/v1")
    assert started[0]["api_key"] == "isolated-endpoint-key"
    assert started[0]["allow_local_upstream"] is True
    assert torn_down == ["ci-proxy-endpoint-local"]
    data = json.loads(dump.read_text(encoding="utf-8"))
    assert data["base_url"] == "http://ci-vllm-proxy:8080/v1"
    assert data["api_key"] == vllm_proxy.PROXY_PLACEHOLDER_API_KEY
    assert data["present"] == {"ISOLATED_ENDPOINT_KEY": False}
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["provider"] == "endpoint"
    assert summary["endpoint_url"] == server.url("/v1")
    assert summary["served_model_name"] == "local-model"

    for _index, remote_url in enumerate(
        (
            "https://192.168.1.10:8000/v1",
            "https://169.254.169.254/v1",
            "https://127.0.0.1.evil.com:8443/v1",
        )
    ):
        started.clear()
        torn_down.clear()
        monkeypatch.setattr(
            EndpointProvider,
            "wait_until_ready",
            lambda self, instance_id, timeout=180: self._base_url,
        )
        tasks_file_remote = _write_tasks(
            tmp_path / f"tasks_remote_{_index}.jsonl",
            [{"id": "t1", "mode": "docker", "cmd": [sys.executable, "-c", "pass"]}],
        )
        rc_remote = cli.main(
            [
                "batch",
                "--provider",
                "endpoint",
                "--endpoint-url",
                remote_url,
                "--served-model-name",
                "remote-model",
                "--context-length",
                "8192",
                "--tasks",
                str(tasks_file_remote),
                "--output-dir",
                str(tmp_path / f"out_remote_{_index}"),
                "--isolate-network",
                "--concurrency",
                "1",
            ]
        )
        assert rc_remote == 0
        assert len(started) == 1
        assert started[0]["upstream_url"] == remote_url
        assert started[0]["allow_local_upstream"] is False
        assert torn_down == ["ci-proxy-endpoint-local"]


def test_endpoint_proxy_upstream_config_preserves_exact_host_and_port() -> None:
    cfg = vllm_proxy.parse_upstream_url(
        "http://127.0.0.1:8123/v1",
        api_key="ci-key",
        allow_local_http=True,
    )
    assert (cfg.host, cfg.port, cfg.base_prefix) == ("127.0.0.1", 8123, "")

    rewritten, uses_gateway = vllm_proxy.rewrite_upstream_for_container(
        "http://127.0.0.1:8123/v1",
        allow_local_upstream=True,
    )
    assert rewritten == "http://host.docker.internal:8123/v1"
    assert uses_gateway is True

    rewritten_localhost, uses_gateway_localhost = vllm_proxy.rewrite_upstream_for_container(
        "http://localhost:8123/v1",
        allow_local_upstream=True,
    )
    assert rewritten_localhost == "http://host.docker.internal:8123/v1"
    assert uses_gateway_localhost is True

    unchanged_exact, uses_gateway_exact = vllm_proxy.rewrite_upstream_for_container(
        "http://host.docker.internal:8123/v1",
        allow_local_upstream=True,
    )
    assert unchanged_exact == "http://host.docker.internal:8123/v1"
    assert uses_gateway_exact is True

    for non_local in (
        "https://127.0.0.1.evil.com:8443/v1",
        "http://192.168.1.10:8000/v1",
        "http://169.254.169.254/v1",
    ):
        unchanged, gateway = vllm_proxy.rewrite_upstream_for_container(
            non_local,
            allow_local_upstream=True,
        )
        assert unchanged == non_local
        assert gateway is False

    with pytest.raises(ValueError, match="HTTP upstream"):
        vllm_proxy.parse_upstream_url("http://192.168.1.10:8000/v1")
    with pytest.raises(ValueError, match="HTTP upstream"):
        vllm_proxy.parse_upstream_url("http://127.0.0.1.evil.com:8000/v1")


@pytest.mark.parametrize(
    "bad_url,secret",
    [
        ("http://user:pass@127.0.0.1:8000/v1", "user:pass"),
        ("http://127.0.0.1:8000/v1?token=SECRET_QUERY", "SECRET_QUERY"),
        ("http://127.0.0.1:8000/v1#SECRET_FRAGMENT", "SECRET_FRAGMENT"),
    ],
)
def test_isolated_proxy_validates_before_rewrite_without_docker_or_raw_url(
    bad_url: str,
    secret: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    docker_calls: list[list[str]] = []

    def _forbid_run(*args: Any, **kwargs: Any) -> Any:
        docker_calls.append(list(args))
        raise AssertionError("docker must not be called for a rejected URL")

    monkeypatch.setattr(vllm_proxy.subprocess, "run", _forbid_run)
    with pytest.raises(ValueError) as exc_info:
        vllm_proxy.start_isolated_proxy(
            upstream_url=bad_url,
            api_key="ci-key",
            allow_local_upstream=True,
        )
    assert docker_calls == []
    message = str(exc_info.value)
    assert secret not in message
    assert "127.0.0.1:8000" not in message


def test_endpoint_isolated_proxy_blocks_foreign_hosts_and_redirects(
    server_factory: Any,
    proxy_server_factory: Any,
    capsys: pytest.CaptureFixture[str],
) -> None:
    upstream = server_factory(models=("proxy-model",))
    other = server_factory(models=("other-model",))
    cfg = vllm_proxy.parse_upstream_url(
        upstream.url("/v1"),
        api_key="ci-dummy-key",
        allow_local_http=True,
    )
    _alias, proxy_port = proxy_server_factory(cfg)
    proxy_base = f"http://127.0.0.1:{proxy_port}"

    response = httpx.get(
        f"{proxy_base}/v1/models",
        headers={"Host": "ci-vllm-proxy"},
        timeout=5.0,
    )
    assert response.status_code == 200
    assert upstream.models_requests == 1
    assert other.requests == []
    assert "ci-dummy-key" not in response.text
    assert "ci-dummy-key" not in capsys.readouterr().err

    foreign = httpx.get(
        f"{proxy_base}/v1/models",
        headers={"Host": "other.invalid"},
        timeout=5.0,
    )
    assert foreign.status_code == 403
    assert upstream.models_requests == 1
    assert other.requests == []

    absolute = (
        f"GET http://127.0.0.1:{other.port}/v1/chat/completions HTTP/1.1\r\n"
        "Host: ci-vllm-proxy\r\n\r\n"
    ).encode("ascii")
    with socket.create_connection(("127.0.0.1", proxy_port), timeout=5.0) as sock:
        sock.sendall(absolute)
        raw = sock.recv(4096)
    assert raw.startswith(b"HTTP/1.1 403")
    assert other.requests == []

    redirect_upstream = server_factory(
        models=("proxy-model",),
        redirect_to=f"http://127.0.0.1:{other.port}/v1/models",
    )
    redirect_cfg = vllm_proxy.parse_upstream_url(
        redirect_upstream.url("/v1"),
        api_key="ci-dummy-key",
        allow_local_http=True,
    )
    _alias2, redirect_proxy_port = proxy_server_factory(redirect_cfg)
    redirected = httpx.get(
        f"http://127.0.0.1:{redirect_proxy_port}/v1/models",
        headers={"Host": "ci-vllm-proxy"},
        timeout=5.0,
    )
    assert redirected.status_code == 502
    assert other.requests == []
    assert f"127.0.0.1:{other.port}" not in redirected.text


def test_endpoint_isolated_proxy_auth_failure_does_not_leak_dummy_key(
    server_factory: Any,
    proxy_server_factory: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    upstream = server_factory(models=("proxy-model",), required_api_key="correct-key")
    cfg = vllm_proxy.parse_upstream_url(
        upstream.url("/v1"),
        api_key="dummy-isolated-key-should-not-leak",
        allow_local_http=True,
    )
    _alias, proxy_port = proxy_server_factory(cfg)
    proxy_url = f"http://127.0.0.1:{proxy_port}"
    response = httpx.get(
        f"{proxy_url}/v1/models",
        headers={"Host": "ci-vllm-proxy"},
        timeout=5.0,
    )
    assert response.status_code == 401
    out_err = capsys.readouterr()
    assert "dummy-isolated-key-should-not-leak" not in response.text + out_err.err
    assert upstream.auth_failures == 1

    provider = EndpointProvider(
        endpoint_url=f"{proxy_url}/v1",
        served_model_name="proxy-model",
    )
    with pytest.raises(AuthenticationError) as exc_info:
        provider.wait_until_ready("endpoint", timeout=5)
    assert "dummy-isolated-key-should-not-leak" not in str(exc_info.value)
    assert "correct-key" not in str(exc_info.value)
    assert AUTH_FAILURE_MARKER not in str(exc_info.value)


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://user:pass@127.0.0.1:8000/v1",
        "http://127.0.0.1:8000/v1?token=SECRET_QUERY",
        "http://127.0.0.1:8000/v1#SECRET_FRAGMENT",
        "http://127.0.0.1:99999/v1",
        "http://127.0.0.1:abc/v1",
        "http://127.0.0.1:/v1",
        "ftp://127.0.0.1:8000/v1",
        "http://192.168.1.10:8000/v1",
        "http://169.254.169.254/v1",
        "http://127.0.0.1.evil.com/v1",
    ],
)
def test_endpoint_rejects_invalid_urls_without_network(
    bad_url: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with _block_httpx(monkeypatch) as network_calls:
        rc = cli.main(
            [
                "exec",
                "--provider",
                "endpoint",
                "--endpoint-url",
                bad_url,
                "--served-model-name",
                "local-model",
                "--",
                sys.executable,
                "-c",
                "pass",
            ]
        )
    assert rc == 2
    assert network_calls == []
    err = capsys.readouterr().err
    for leaked in ("user:pass", "SECRET_QUERY", "SECRET_FRAGMENT", "99999"):
        assert leaked not in err
    assert "http://" not in err
    assert "ftp://" not in err


def test_endpoint_missing_url_and_conflicts_and_state_ops_exit_2_without_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    tasks_file = _write_tasks(
        tmp_path / "tasks.jsonl",
        [{"id": "t1", "cmd": [sys.executable, "-c", "pass"]}],
    )
    state_file = tmp_path / "instances.json"
    cli.save_state(
        state_file,
        {
            "pod_endpoint_state": {
                "instance_id": "pod_endpoint_state",
                "provider": "endpoint",
                "openai_base_url": "http://127.0.0.1:8000/v1",
                "served_model_name": "local-model",
            }
        },
    )
    original_state = state_file.read_text(encoding="utf-8")

    cases = [
        [
            "exec",
            "--provider",
            "endpoint",
            "--served-model-name",
            "local-model",
            "--",
            sys.executable,
            "-c",
            "pass",
        ],
        [
            "exec",
            "--provider",
            "endpoint",
            "--endpoint-url",
            "http://127.0.0.1:8000/v1",
            "--served-model-name",
            "local-model",
            "--reuse",
            "--",
            sys.executable,
            "-c",
            "pass",
        ],
        [
            "exec",
            "--provider",
            "endpoint",
            "--endpoint-url",
            "http://127.0.0.1:8000/v1",
            "--served-model-name",
            "local-model",
            "--instance-id",
            "pod_x",
            "--",
            sys.executable,
            "-c",
            "pass",
        ],
        [
            "batch",
            "--provider",
            "endpoint",
            "--endpoint-url",
            "http://127.0.0.1:8000/v1",
            "--served-model-name",
            "local-model",
            "--reuse",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(tmp_path / "out_reuse"),
        ],
        [
            "batch",
            "--provider",
            "endpoint",
            "--endpoint-url",
            "http://127.0.0.1:8000/v1",
            "--served-model-name",
            "local-model",
            "--instance-id",
            "pod_x",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(tmp_path / "out_iid"),
        ],
        [
            "bench",
            "--provider",
            "endpoint",
            "--endpoint-url",
            "http://127.0.0.1:8000/v1",
            "--served-model-name",
            "local-model",
            "--base-url",
            "http://127.0.0.1:8000/v1",
        ],
        [
            "bench",
            "--provider",
            "endpoint",
            "--endpoint-url",
            "http://127.0.0.1:8000/v1",
            "--served-model-name",
            "local-model",
            "--provision",
        ],
        ["--state-file", str(state_file), "up", "--provider", "endpoint"],
        ["--state-file", str(state_file), "status", "--provider", "endpoint", "any-id"],
        [
            "--state-file",
            str(state_file),
            "down",
            "--provider",
            "endpoint",
            "pod_endpoint_state",
        ],
    ]
    for argv in cases:
        with _block_httpx(monkeypatch) as network_calls:
            rc = cli.main(argv)
        assert rc == 2, argv
        assert network_calls == [], argv
        capsys.readouterr()
    assert state_file.read_text(encoding="utf-8") == original_state


@pytest.mark.parametrize(
    "option,value,expected_hint",
    [
        ("--vllm-api-key", "key", "--endpoint-api-key-env"),
        ("--max-model-len", "8192", "--context-length"),
        ("--max-num-seqs", "8", "server"),
        ("--gpu", "L40S", "server"),
        ("--idle-timeout", "30", "server"),
    ],
)
def test_endpoint_rejects_server_only_options_without_network(
    option: str,
    value: str,
    expected_hint: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with _block_httpx(monkeypatch) as network_calls:
        rc = cli.main(
            [
                "exec",
                "--provider",
                "endpoint",
                "--endpoint-url",
                "http://127.0.0.1:8000/v1",
                "--served-model-name",
                "local-model",
                "--context-length",
                "8192",
                option,
                value,
                "--",
                sys.executable,
                "-c",
                "pass",
            ]
        )
    assert rc == 2
    assert network_calls == []
    err = capsys.readouterr().err
    assert option in err or option.replace("--", "") in err
    assert expected_hint in err


def test_endpoint_negative_context_reserve_rejected_without_network(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with _block_httpx(monkeypatch) as network_calls:
        rc = cli.main(
            [
                "exec",
                "--provider",
                "endpoint",
                "--endpoint-url",
                "http://127.0.0.1:8000/v1",
                "--served-model-name",
                "local-model",
                "--context-length",
                "8192",
                "--context-reserve",
                "-1",
                "--",
                sys.executable,
                "-c",
                "pass",
            ]
        )
    assert rc == 2
    assert network_calls == []
    assert "--context-reserve" in capsys.readouterr().err


def test_endpoint_batch_max_budget_warning_and_consecutive_failure_stop(
    server_factory: Any,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    server = server_factory(models=("batch-model",))
    tasks_file = _write_tasks(
        tmp_path / "tasks.jsonl",
        [
            {"id": f"t{i}", "cmd": [sys.executable, "-c", "import sys; sys.exit(1)"]}
            for i in range(5)
        ],
    )
    out_dir = tmp_path / "out_fail"
    rc = cli.main(
        [
            "batch",
            "--provider",
            "endpoint",
            "--endpoint-url",
            server.url("/v1"),
            "--served-model-name",
            "batch-model",
            "--context-length",
            "8192",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(out_dir),
            "--concurrency",
            "1",
            "--max-consecutive-errors",
            "2",
            "--max-budget-usd",
            "5.0",
        ]
    )
    assert rc == 1
    err = capsys.readouterr().err
    assert "--max-budget-usd" in err
    assert "consecutive" in err
    assert "Circuit breaker triggered" in err
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["stop_reason"] == "circuit_breaker_task_errors"
    assert summary["completed_tasks"] == 2
    assert summary["unstarted"] == 3
    assert summary["estimated_cost_usd"] == 0.0
    assert summary["provider"] == "endpoint"


def test_endpoint_cloud_operations_zero_on_failure_and_interrupt_direct_and_isolated(
    server_factory: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cloud_calls = _cloud_operation_spy(monkeypatch)
    real_wait = EndpointProvider.wait_until_ready
    missing_model_server = server_factory(models=("other-model",))
    # Direct failure (model missing)
    rc_fail = cli.main(
        [
            "exec",
            "--provider",
            "endpoint",
            "--endpoint-url",
            missing_model_server.url("/v1"),
            "--served-model-name",
            "missing-model",
            "--context-length",
            "8192",
            "--",
            sys.executable,
            "-c",
            "pass",
        ]
    )
    assert rc_fail == 1
    assert cloud_calls == []

    # Direct interruption during the managed body
    server = server_factory(models=("local-model",))
    monkeypatch.setattr(
        cli,
        "_run_child_process",
        lambda *a, **kw: (_ for _ in ()).throw(KeyboardInterrupt()),
    )
    with pytest.raises(KeyboardInterrupt):
        cli.main(
            [
                "exec",
                "--provider",
                "endpoint",
                "--endpoint-url",
                server.url("/v1"),
                "--served-model-name",
                "local-model",
                "--context-length",
                "8192",
                "--",
                sys.executable,
                "-c",
                "pass",
            ]
        )
    assert cloud_calls == []

    # Direct interruption while waiting for readiness
    monkeypatch.setattr(
        EndpointProvider,
        "wait_until_ready",
        lambda self, instance_id, timeout=180: (_ for _ in ()).throw(KeyboardInterrupt()),
    )
    with pytest.raises(KeyboardInterrupt):
        cli.main(
            [
                "exec",
                "--provider",
                "endpoint",
                "--endpoint-url",
                server.url("/v1"),
                "--served-model-name",
                "local-model",
                "--context-length",
                "8192",
                "--",
                sys.executable,
                "-c",
                "pass",
            ]
        )
    assert cloud_calls == []

    # Isolated failure (model missing before proxy start) and isolated interruption
    started: list[dict[str, Any]] = []

    def _fake_start(**kwargs: Any) -> vllm_proxy.IsolatedProxyHandle:
        started.append(dict(kwargs))
        return vllm_proxy.IsolatedProxyHandle(
            network_name="ci-net-cloud-zero",
            container_name="ci-proxy-cloud-zero",
            proxy_alias="ci-vllm-proxy",
            proxy_url="http://ci-vllm-proxy:8080/v1",
        )

    def _fake_teardown(_handle: vllm_proxy.IsolatedProxyHandle) -> dict[str, Any]:
        return {"container_removed": True, "network_removed": True}

    def _fake_cleanup(bid: str, **_kwargs: Any) -> dict[str, Any]:
        return {
            "batch_id": bid,
            "swept_container_ids": [],
            "unstopped_containers": 0,
            "swept_network_ids": [],
            "leftover_networks": [],
            "error": None,
        }

    monkeypatch.setattr(batch, "start_isolated_proxy", _fake_start)
    monkeypatch.setattr(batch, "teardown_isolated_proxy", _fake_teardown)
    monkeypatch.setattr(batch, "cleanup_batch_docker_containers", _fake_cleanup)
    monkeypatch.setattr(EndpointProvider, "wait_until_ready", real_wait)
    absent_models = server_factory(models=("another-model",))
    tasks_file = _write_tasks(
        tmp_path / "tasks.jsonl",
        [{"id": "t1", "mode": "docker", "cmd": [sys.executable, "-c", "pass"]}],
    )
    rc_iso_fail = cli.main(
        [
            "batch",
            "--provider",
            "endpoint",
            "--endpoint-url",
            absent_models.url("/v1"),
            "--served-model-name",
            "not-there-model",
            "--context-length",
            "8192",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(tmp_path / "out_iso_zero"),
            "--isolate-network",
            "--concurrency",
            "1",
        ]
    )
    assert rc_iso_fail == 1
    assert started == []
    assert cloud_calls == []

    # Isolated interruption inside the worker pool
    monkeypatch.setattr(
        batch, "run_batch_pool", lambda *a, **kw: (_ for _ in ()).throw(KeyboardInterrupt())
    )
    with pytest.raises(KeyboardInterrupt):
        cli.main(
            [
                "batch",
                "--provider",
                "endpoint",
                "--endpoint-url",
                server.url("/v1"),
                "--served-model-name",
                "local-model",
                "--context-length",
                "8192",
                "--tasks",
                str(tasks_file),
                "--output-dir",
                str(tmp_path / "out_iso_int"),
                "--isolate-network",
                "--concurrency",
                "1",
            ]
        )
    assert cloud_calls == []
