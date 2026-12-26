"""Unit tests for model config loading, ComputeProvider base, and RunPodProvider."""

from __future__ import annotations

import json
import threading
import time
from typing import Any

import httpx
import pytest

from commandinfer.providers.base import (
    AuthenticationError,
    HealthCheckTimeoutError,
    InstanceInfo,
    InstanceStatus,
    TerminationError,
    build_vllm_args,
    load_model_config,
)
from commandinfer.providers.runpod import (
    DEFAULT_USER_AGENT,
    RunPodProvider,
    build_proxy_url,
    get_default_hourly_rate,
    resolve_gpu_type_id,
)


def test_load_qwen_config_and_build_vllm_args() -> None:
    cfg = load_model_config("qwen3.8-27b")
    assert cfg["model"]["id"] == "Qwen/Qwen3.8-27B-FP8"
    assert cfg["hardware"]["recommended_gpu"] == "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    assert cfg["hardware"]["volume_mount_path"] == "/workspace"
    assert cfg["hardware"]["fallback_gpus"] == [
        "NVIDIA L40S",
        "NVIDIA RTX 6000 Ada Generation",
        "NVIDIA RTX A6000",
    ]
    assert cfg["runtime"]["port"] == 8000

    args = build_vllm_args(cfg)
    assert "--model" in args and "Qwen/Qwen3.8-27B-FP8" in args
    # Pre-quantized FP8 checkpoint is auto-detected by vLLM
    assert "--quantization" not in args
    assert "--enable-prefix-caching" in args
    assert "--kv-cache-dtype" in args
    assert args[args.index("--kv-cache-dtype") + 1] == "fp8"
    assert args[args.index("--max-num-seqs") + 1] == "128"
    assert args[args.index("--max-model-len") + 1] == "40960"
    assert "--enable-auto-tool-choice" in args
    assert args[args.index("--tool-call-parser") + 1] == "qwen3_coder"
    assert args[args.index("--reasoning-parser") + 1] == "qwen3"


def test_gpu_alias_and_proxy_url() -> None:
    assert resolve_gpu_type_id("L40S") == "NVIDIA L40S"
    assert resolve_gpu_type_id("RTX A6000") == "NVIDIA RTX A6000"
    assert build_proxy_url("pod123", 8000) == "https://pod123-8000.proxy.runpod.net"


@pytest.mark.parametrize(
    "endpoint,expected",
    [
        ("https://host.example", "https://host.example/v1"),
        ("https://host.example/", "https://host.example/v1"),
        ("https://host.example/v1", "https://host.example/v1"),
        ("https://host.example/v1/", "https://host.example/v1"),
        ("https://host.example/my-v1", "https://host.example/my-v1/v1"),
        ("https://host.example/api/v1/", "https://host.example/api/v1"),
    ],
)
def test_openai_base_url_normalizes_v1_without_double_suffix(endpoint: str, expected: str) -> None:
    info = InstanceInfo(
        instance_id="pod_1",
        endpoint_url=endpoint,
        provider="runpod",
        gpu_type="NVIDIA L40S",
        model_config="qwen3.8-27b",
    )
    assert info.openai_base_url == expected


def test_runpod_provider_metadata_and_capabilities() -> None:
    assert RunPodProvider.name == "runpod"
    caps = RunPodProvider.capabilities
    assert caps.billing is True
    assert caps.watchdog is True
    assert caps.volumes is True
    assert caps.managed_lifecycle is True
    assert caps.default_concurrency == 16
    assert RunPodProvider.hourly_rate("B200", cloud_type="COMMUNITY") == get_default_hourly_rate(
        "B200", "COMMUNITY"
    )
    assert RunPodProvider.endpoint_for_record({"instance_id": "pod_x"}) == (
        "https://pod_x-8000.proxy.runpod.net/v1"
    )


def test_runpod_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    with pytest.raises(AuthenticationError):
        RunPodProvider(terminate_on_exit=False)


def test_runpod_lifecycle_provision_ready_cost_terminate() -> None:
    captured_graphql: list[dict[str, Any]] = []
    health_calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.runpod.io":
            assert request.headers["Authorization"] == "Bearer test-key"
            body = json.loads(request.content.decode("utf-8"))
            captured_graphql.append(body)
            query = body["query"]

            if "podFindAndDeployOnDemand" in query:
                return httpx.Response(
                    200,
                    json={
                        "data": {
                            "podFindAndDeployOnDemand": {
                                "id": "pod_abc123",
                                "name": body["variables"]["input"]["name"],
                                "desiredStatus": "RUNNING",
                                "costPerHr": 0.79,
                                "imageName": body["variables"]["input"]["imageName"],
                                "machineId": "machine_1",
                                "runtime": None,
                            }
                        }
                    },
                )
            if "GetPod" in query:
                return httpx.Response(
                    200,
                    json={
                        "data": {
                            "pod": {
                                "id": "pod_abc123",
                                "costPerHr": 0.79,
                                "runtime": {"uptimeInSeconds": 1800},
                            }
                        }
                    },
                )
            if "podTerminate" in query:
                return httpx.Response(200, json={"data": {"podTerminate": None}})
            raise AssertionError(f"Unexpected GraphQL query: {query}")

        if request.url.path == "/v1/models":
            health_calls["count"] += 1
            assert request.headers.get("Authorization", "").startswith("Bearer ci-")
            if health_calls["count"] == 1:
                return httpx.Response(503, text="starting")
            return httpx.Response(200, json={"data": [{"id": "qwen3.8-27b"}]})

        raise AssertionError(f"Unexpected URL: {request.url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = RunPodProvider(
        api_key="test-key",
        poll_interval=0.01,
        max_runtime_seconds=3600,
        terminate_on_exit=False,
        http_client=client,
    )

    instance = provider.provision(
        gpu_type="L40S",
        model_config="configs/qwen3.8-27b.yaml",
        volume_id="vol_999",
    )
    assert instance.instance_id == "pod_abc123"
    assert instance.endpoint_url == "https://pod_abc123-8000.proxy.runpod.net"
    assert instance.openai_base_url == "https://pod_abc123-8000.proxy.runpod.net/v1"
    assert instance.volume_id == "vol_999"

    provision_input = captured_graphql[0]["variables"]["input"]
    assert provision_input["gpuTypeId"] == "NVIDIA L40S"
    assert provision_input["networkVolumeId"] == "vol_999"
    assert provision_input["volumeMountPath"] == "/workspace"
    assert provision_input["ports"] == "8000/http"
    assert "--enable-prefix-caching" in provision_input["dockerArgs"]
    env_dict = {item["key"]: item["value"] for item in provision_input["env"]}
    assert env_dict["HF_HUB_ENABLE_HF_TRANSFER"] == "1"
    assert env_dict["MAX_RUNTIME_SECONDS"] == "3600"
    assert instance.api_key is not None and instance.api_key.startswith("ci-")
    assert env_dict["VLLM_API_KEY"] == instance.api_key
    assert instance.api_key not in provision_input["dockerArgs"]

    ready_url = provider.wait_until_ready(instance.instance_id, timeout=5)
    assert ready_url == "https://pod_abc123-8000.proxy.runpod.net"
    assert health_calls["count"] == 2
    assert instance.status == InstanceStatus.READY

    cost = provider.get_cost_estimate(instance.instance_id)
    assert cost == pytest.approx(0.395, rel=1e-4)

    provider.terminate(instance.instance_id)
    assert instance.status == InstanceStatus.TERMINATED
    assert "podTerminate" in captured_graphql[-1]["query"]
    assert "podStop" not in captured_graphql[-1]["query"]

    # Calling terminate a second time is idempotent and does not hit API again
    count_before = len(captured_graphql)
    provider.terminate(instance.instance_id)
    assert len(captured_graphql) == count_before


def test_runpod_wait_until_ready_timeout() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="not ready")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = RunPodProvider(
        api_key="test-key",
        poll_interval=0.01,
        terminate_on_exit=False,
        http_client=client,
    )

    with pytest.raises(HealthCheckTimeoutError):
        provider.wait_until_ready("pod_timeout", timeout=0.05)  # type: ignore[arg-type]


def test_managed_instance_terminates_on_exception() -> None:
    terminated_ids: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.runpod.io":
            body = json.loads(request.content.decode("utf-8"))
            if "podFindAndDeployOnDemand" in body["query"]:
                return httpx.Response(
                    200,
                    json={
                        "data": {
                            "podFindAndDeployOnDemand": {
                                "id": "pod_ctx",
                                "name": "ctx",
                                "desiredStatus": "RUNNING",
                                "costPerHr": 0.79,
                            }
                        }
                    },
                )
            if "podTerminate" in body["query"]:
                terminated_ids.append(body["variables"]["input"]["podId"])
                return httpx.Response(200, json={"data": {"podTerminate": None}})
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": []})
        raise AssertionError(f"Unexpected request: {request.url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = RunPodProvider(
        api_key="test-key",
        poll_interval=0.01,
        terminate_on_exit=False,
        http_client=client,
    )

    with pytest.raises(RuntimeError, match="boom"):
        with provider.managed_instance("L40S", "qwen3.8-27b", timeout=5) as inst:
            assert inst.status == InstanceStatus.READY
            raise RuntimeError("boom")

    assert terminated_ids == ["pod_ctx"]


def test_deadmans_switch_auto_terminates_pod() -> None:
    terminated_event = threading.Event()

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "podFindAndDeployOnDemand" in body["query"]:
            return httpx.Response(
                200,
                json={
                    "data": {
                        "podFindAndDeployOnDemand": {
                            "id": "pod_deadman",
                            "name": "deadman",
                            "desiredStatus": "RUNNING",
                            "costPerHr": 0.79,
                        }
                    }
                },
            )
        if "podTerminate" in body["query"]:
            terminated_event.set()
            return httpx.Response(200, json={"data": {"podTerminate": None}})
        raise AssertionError(f"Unexpected request: {request.url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = RunPodProvider(
        api_key="test-key",
        max_runtime_seconds=0.05,
        terminate_on_exit=False,
        http_client=client,
    )

    instance = provider.provision("L40S", "qwen3.8-27b")
    assert terminated_event.wait(timeout=2.0), "Dead-man's switch did not terminate pod"
    # Give the callback a brief moment to update status
    time.sleep(0.02)
    assert instance.status == InstanceStatus.TERMINATED


def test_provision_falls_back_to_secondary_gpu_when_primary_unavailable() -> None:
    attempted_gpus: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "podFindAndDeployOnDemand" in body["query"]:
            gpu_id = body["variables"]["input"]["gpuTypeId"]
            attempted_gpus.append(gpu_id)
            if gpu_id == "NVIDIA L40S":
                return httpx.Response(
                    200,
                    json={"errors": [{"message": "There are no longer any instances available"}]},
                )
            return httpx.Response(
                200,
                json={
                    "data": {
                        "podFindAndDeployOnDemand": {
                            "id": "pod_fallback",
                            "name": "fallback",
                            "desiredStatus": "RUNNING",
                            "costPerHr": 0.77,
                        }
                    }
                },
            )
        raise AssertionError(f"Unexpected request: {request.url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = RunPodProvider(
        api_key="test-key",
        vllm_api_key="fixed-secret-key",
        max_runtime_seconds=None,
        terminate_on_exit=False,
        http_client=client,
    )

    instance = provider.provision("L40S", "qwen3.8-27b", volume_id="vol_dc1")
    assert attempted_gpus == ["NVIDIA L40S", "NVIDIA RTX 6000 Ada Generation"]
    assert instance.instance_id == "pod_fallback"
    assert instance.gpu_type == "NVIDIA RTX 6000 Ada Generation"
    assert instance.api_key == "fixed-secret-key"


def test_load_nvfp4_131k_config_and_build_vllm_args() -> None:
    cfg = load_model_config("qwen3.8-27b-nvfp4-131k")
    assert cfg["model"]["id"] == "nvidia/Qwen3.8-27B-NVFP4"
    assert cfg["model"]["served_model_name"] == "qwen3.8-27b-nvfp4"
    assert cfg["hardware"]["recommended_gpu"] == "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    assert cfg["vllm"]["max_model_len"] == 131072
    assert cfg["vllm"]["max_num_seqs"] == 32

    args = build_vllm_args(cfg)
    assert args[args.index("--model") + 1] == "nvidia/Qwen3.8-27B-NVFP4"
    assert args[args.index("--served-model-name") + 1] == "qwen3.8-27b-nvfp4"
    assert "--enable-prefix-caching" in args
    assert args[args.index("--kv-cache-dtype") + 1] == "fp8"
    assert args[args.index("--max-model-len") + 1] == "131072"
    assert args[args.index("--max-num-seqs") + 1] == "32"
    assert "--speculative-config" in args
    assert (
        args[args.index("--speculative-config") + 1]
        == '{"method":"mtp","num_speculative_tokens":2}'
    )


def test_runpod_provision_applies_vllm_overrides_to_docker_args() -> None:
    captured_inputs: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "podFindAndDeployOnDemand" in body["query"]:
            captured_inputs.append(body["variables"]["input"])
            return httpx.Response(
                200,
                json={
                    "data": {
                        "podFindAndDeployOnDemand": {
                            "id": "pod_131k",
                            "name": body["variables"]["input"]["name"],
                            "desiredStatus": "RUNNING",
                            "costPerHr": 2.69,
                        }
                    }
                },
            )
        raise AssertionError(f"Unexpected request: {request.url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = RunPodProvider(
        api_key="test-key",
        max_runtime_seconds=None,
        terminate_on_exit=False,
        http_client=client,
    )

    instance = provider.provision(
        gpu_type="RTX PRO 6000 Blackwell",
        model_config="qwen3.8-27b-nvfp4",
        vllm_overrides={"max_model_len": 131072, "max_num_seqs": 32},
    )
    docker_args = captured_inputs[0]["dockerArgs"]
    assert "--max-model-len 131072" in docker_args
    assert "--max-num-seqs 32" in docker_args
    assert "--max-model-len 40960" not in docker_args
    assert "--max-num-seqs 128" not in docker_args
    assert instance.metadata["vllm_overrides"] == {
        "max_model_len": 131072,
        "max_num_seqs": 32,
    }

    with pytest.raises(ValueError, match="positive integer"):
        build_vllm_args(
            load_model_config("qwen3.8-27b-nvfp4"),
            vllm_overrides={"max_model_len": 0},
        )


def test_wait_until_ready_sends_explicit_user_agent() -> None:
    seen_user_agents: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_user_agents.append(request.headers.get("User-Agent", ""))
        return httpx.Response(200, json={"data": [{"id": "qwen3.8-27b-nvfp4"}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = RunPodProvider(
        api_key="test-key",
        poll_interval=0.01,
        terminate_on_exit=False,
        http_client=client,
    )

    url = provider.wait_until_ready("pod_ua_test", timeout=5)
    assert url == "https://pod_ua_test-8000.proxy.runpod.net"
    assert seen_user_agents == [DEFAULT_USER_AGENT]
    assert DEFAULT_USER_AGENT.startswith("CommandInfer/")


@pytest.mark.parametrize(
    "status_code,expected_hint",
    [
        (401, "Bearer authentication"),
        (403, "Cloudflare proxy"),
    ],
)
def test_wait_until_ready_warns_and_fails_fast_on_401_403(
    status_code: int,
    expected_hint: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    call_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        call_count["n"] += 1
        assert request.headers.get("User-Agent") == DEFAULT_USER_AGENT
        return httpx.Response(status_code, text="blocked")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = RunPodProvider(
        api_key="test-key",
        poll_interval=0.01,
        terminate_on_exit=False,
        http_client=client,
    )

    with caplog.at_level("WARNING", logger="commandinfer.providers.runpod"):
        with pytest.raises(AuthenticationError, match=f"HTTP {status_code}") as exc_info:
            provider.wait_until_ready("pod_blocked", timeout=30, max_auth_errors=3)

    assert expected_hint in str(exc_info.value)
    assert call_count["n"] == 3
    warning_messages = [rec.message for rec in caplog.records if rec.levelname == "WARNING"]
    assert len(warning_messages) == 3
    assert all(f"HTTP {status_code}" in msg for msg in warning_messages)


def test_wait_until_ready_recovers_after_transient_403(
    caplog: pytest.LogCaptureFixture,
) -> None:
    statuses = iter([403, 503, 200])

    def handler(request: httpx.Request) -> httpx.Response:
        code = next(statuses)
        return httpx.Response(code, json={"data": []})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = RunPodProvider(
        api_key="test-key",
        poll_interval=0.01,
        terminate_on_exit=False,
        http_client=client,
    )

    with caplog.at_level("WARNING", logger="commandinfer.providers.runpod"):
        url = provider.wait_until_ready("pod_transient", timeout=5, max_auth_errors=3)

    assert url == "https://pod_transient-8000.proxy.runpod.net"
    assert any("HTTP 403" in rec.message for rec in caplog.records)


@pytest.mark.parametrize("graphql_status", [429, 502])
@pytest.mark.parametrize("rest_status", [204, 404])
def test_terminate_falls_back_to_rest_on_graphql_429_or_5xx(
    graphql_status: int,
    rest_status: int,
) -> None:
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, str(request.url)))
        assert request.headers.get("User-Agent") == DEFAULT_USER_AGENT
        assert request.headers.get("Authorization") == "Bearer test-key"

        if request.url.path == "/graphql":
            if graphql_status == 429:
                return httpx.Response(
                    429,
                    json={"error": "Too Many Requests", "retryAfter": 416},
                )
            return httpx.Response(graphql_status, text="bad gateway")

        if request.method == "DELETE":
            assert request.url.path == "/v2/pods/pod_fallback_rest"
            if rest_status == 404:
                return httpx.Response(
                    404, json={"title": "Not Found", "status": 404, "detail": "resource not found"}
                )
            return httpx.Response(rest_status)

        if request.url.path == "/v2/pods" and rest_status == 404:
            return httpx.Response(
                200, json={"pods": [], "pagination": {"nextCursor": None, "hasNextPage": False}}
            )

        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = RunPodProvider(
        api_key="test-key",
        terminate_on_exit=False,
        http_client=client,
        rest_retry_backoff_seconds=0.0,
    )

    t0 = time.monotonic()
    provider.terminate("pod_fallback_rest")
    elapsed = time.monotonic() - t0

    # Must fail over immediately without waiting for GraphQL retryAfter=416s
    assert elapsed < 1.0
    expected = [
        ("POST", "https://api.runpod.io/graphql"),
        ("DELETE", "https://api.runpod.io/v2/pods/pod_fallback_rest"),
    ]
    if rest_status == 404:
        expected.append(("GET", "https://api.runpod.io/v2/pods"))
    assert calls == expected


def test_terminate_rest_fallback_retries_transient_5xx_then_succeeds() -> None:
    rest_statuses = iter([503, 429, 204])
    rest_calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/graphql":
            return httpx.Response(429, json={"error": "Too Many Requests", "retryAfter": 416})
        if request.url.path.startswith("/v2/pods/"):
            rest_calls["n"] += 1
            code = next(rest_statuses)
            return httpx.Response(code, json={"error": "retry"} if code == 429 else None)
        raise AssertionError(f"Unexpected request: {request.url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = RunPodProvider(
        api_key="test-key",
        terminate_on_exit=False,
        http_client=client,
        rest_terminate_attempts=3,
        rest_retry_backoff_seconds=0.0,
        retry_backoff_cap_seconds=0.0,
    )

    provider.terminate("pod_rest_retry")
    assert rest_calls["n"] == 3


def test_terminate_raises_with_actionable_guidance_when_both_graphql_and_rest_fail(
    capsys: pytest.CaptureFixture[str],
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/graphql":
            return httpx.Response(429, json={"error": "Too Many Requests", "retryAfter": 416})
        if request.url.path.startswith("/v2/pods/"):
            return httpx.Response(503, text="service unavailable")
        raise AssertionError(f"Unexpected request: {request.url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = RunPodProvider(
        api_key="test-key",
        terminate_on_exit=False,
        http_client=client,
        rest_terminate_attempts=2,
        rest_retry_backoff_seconds=0.0,
    )

    with pytest.raises(TerminationError) as exc_info:
        provider.terminate("pod_orphan_999")

    msg = str(exc_info.value)
    assert "pod_orphan_999" in msg
    assert "commandinfer down pod_orphan_999" in msg
    assert "/pods/pod_orphan_999" in msg

    err = capsys.readouterr().err
    assert "pod_orphan_999" in err
    assert "commandinfer down pod_orphan_999" in err


def test_get_cost_estimate_caches_graphql_calls_within_ttl() -> None:
    get_pod_calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "podFindAndDeployOnDemand" in body["query"]:
            return httpx.Response(
                200,
                json={
                    "data": {
                        "podFindAndDeployOnDemand": {
                            "id": "pod_cache_1",
                            "name": "cache",
                            "desiredStatus": "RUNNING",
                            "costPerHr": 2.69,
                        }
                    }
                },
            )
        if "GetPod" in body["query"]:
            get_pod_calls["n"] += 1
            return httpx.Response(
                200,
                json={
                    "data": {
                        "pod": {
                            "id": "pod_cache_1",
                            "costPerHr": 2.69,
                            "runtime": {"uptimeInSeconds": 3600},
                        }
                    }
                },
            )
        raise AssertionError(f"Unexpected query: {body['query']}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = RunPodProvider(
        api_key="test-key",
        max_runtime_seconds=None,
        terminate_on_exit=False,
        http_client=client,
        cost_cache_ttl_seconds=60.0,
    )
    inst = provider.provision("RTX PRO 6000 Blackwell", "qwen3.8-27b-nvfp4")

    # Call get_cost_estimate 50 times in a tight loop -> must only hit GraphQL ONCE
    costs = [provider.get_cost_estimate(inst.instance_id) for _ in range(50)]
    assert get_pod_calls["n"] == 1
    assert all(c >= 2.69 for c in costs)


def test_graphql_bounded_retry_on_429_respects_backoff_cap() -> None:
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "416"},
                json={"error": "Too Many Requests", "retryAfter": 416},
            )
        return httpx.Response(
            200,
            json={
                "data": {
                    "pod": {
                        "id": "pod_ok",
                        "costPerHr": 1.0,
                        "runtime": {"uptimeInSeconds": 60},
                    }
                }
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = RunPodProvider(
        api_key="test-key",
        terminate_on_exit=False,
        http_client=client,
        max_graphql_retries=2,
        retry_backoff_cap_seconds=0.01,
    )

    t0 = time.monotonic()
    data = provider._graphql("query GetPod { pod { id } }", {})
    assert time.monotonic() - t0 < 1.0
    assert attempts["n"] == 2
    assert data["pod"]["id"] == "pod_ok"


def test_load_qwen4_config_and_build_vllm_args() -> None:
    cfg = load_model_config("qwen4-35b-a3b-fp8")
    assert cfg["model"]["id"] == "Qwen/Qwen4-35B-A3B-FP8"
    assert cfg["model"]["served_model_name"] == "qwen4-35b-a3b-fp8"
    assert cfg["model"]["estimated_vram_gb"] == 40
    assert cfg["model"]["estimated_disk_gb"] == 65

    assert cfg["hardware"]["recommended_gpu"] == "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    # Blackwell-only fallback (no Hopper GPUs for nvfp4 KV cache)
    assert cfg["hardware"]["fallback_gpus"] == ["NVIDIA B200"]
    assert cfg["hardware"]["container_disk_gb"] == 120
    assert cfg["runtime"]["image"] == "vllm/vllm-openai:qwen4"
    assert cfg["runtime"]["startup_timeout_seconds"] == 600
    assert cfg["env"]["VLLM_USE_RUST_FRONTEND"] == "1"

    args = build_vllm_args(cfg)
    assert args[args.index("--model") + 1] == "Qwen/Qwen4-35B-A3B-FP8"
    assert args[args.index("--served-model-name") + 1] == "qwen4-35b-a3b-fp8"
    assert "--trust-remote-code" in args
    assert "--enable-prefix-caching" in args
    assert args[args.index("--kv-cache-dtype") + 1] == "nvfp4"
    assert args[args.index("--max-model-len") + 1] == "262144"
    assert args[args.index("--max-num-seqs") + 1] == "32"
    assert "--enable-auto-tool-choice" in args
    assert args[args.index("--tool-call-parser") + 1] == "qwen4"
    assert args[args.index("--reasoning-parser") + 1] == "qwen4"
    assert "--disable-flashinfer-autotune" in args
    assert args[args.index("--attention-config.indexer_kv_dtype") + 1] == "fp8"
    assert (
        args[args.index("--speculative-config") + 1]
        == '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
    )


def test_b200_alias_and_hourly_rates() -> None:
    assert resolve_gpu_type_id("B200") == "NVIDIA B200"
    assert resolve_gpu_type_id("nvidia b200") == "NVIDIA B200"
    secure_rate = get_default_hourly_rate("B200", "SECURE")
    community_rate = get_default_hourly_rate("NVIDIA B200", "COMMUNITY")
    assert secure_rate > 0
    assert community_rate > 0
    assert community_rate <= secure_rate
