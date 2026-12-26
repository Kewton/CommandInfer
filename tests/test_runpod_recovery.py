"""RunPod recovery: unknown create results, ownership references, proof of termination."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from commandinfer.providers.base import (
    AuthenticationError,
    ComputeProvider,
    InstanceInfo,
    InstanceStatus,
    ProviderConfigError,
    ProvisionError,
    ProvisionOutcomeUnknownError,
)
from commandinfer.providers.runpod import OWNERSHIP_REF_ENV_NAME, RunPodProvider

REF = "ci-drain-7-abc123"
FALLBACK = "NVIDIA RTX A6000"
STOCK_ERROR = {"message": "There are no longer any instances available"}


def created(pod_id: str = "pod_1") -> httpx.Response:
    pod = {"id": pod_id, "name": "n", "costPerHr": 0.5}
    return httpx.Response(200, json={"data": {"podFindAndDeployOnDemand": pod}})


def pod_response(pod: Any) -> httpx.Response:
    return httpx.Response(200, json={"data": {"pod": pod}})


class FakeRunPod:
    """Answers each kind of request with a fixed value, an exception or a callable."""

    def __init__(self, **answers: Any) -> None:
        self.answers = answers
        self.calls: list[str] = []
        self.create_inputs: list[dict[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.runpod.io":
            body = json.loads(request.content)
            query = body["query"]
            if "podFindAndDeployOnDemand" in query:
                kind = "create"
                self.create_inputs.append(body["variables"]["input"])
            elif "podTerminate" in query:
                kind = "terminate"
            elif "myself" in query:
                kind = "gql_list"
            else:
                kind = "gql_pod"
        elif request.method == "DELETE":
            kind = "rest_delete"
        else:
            kind = "rest_list" if request.url.path == "/v1/pods" else "rest_pod"
        self.calls.append(kind)
        if kind not in self.answers:
            raise AssertionError(f"unexpected request: {kind}")
        answer = self.answers[kind]
        if isinstance(answer, list):
            answer = answer.pop(0) if len(answer) > 1 else answer[0]
        if isinstance(answer, Exception):
            raise answer
        return answer


def make_provider(api: Callable[[httpx.Request], httpx.Response], **kwargs: Any) -> RunPodProvider:
    options: dict[str, Any] = {
        "api_key": "rp-secret-key",
        "vllm_api_key": "vllm-secret-key",
        "max_runtime_seconds": None,
        "terminate_on_exit": False,
        "poll_interval": 0.0,
        "max_graphql_retries": 0,
        "rest_retry_backoff_seconds": 0.0,
        "http_client": httpx.Client(transport=httpx.MockTransport(api)),
    }
    return RunPodProvider(**(options | kwargs))


def provision(provider: RunPodProvider, **kwargs: Any) -> InstanceInfo:
    return provider.provision("L40S", "qwen3.8-27b", fallback_gpus=[FALLBACK], **kwargs)


# --- provision ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "answer",
    [
        httpx.ReadTimeout("timed out"),
        httpx.ConnectError("connection lost"),
        httpx.RemoteProtocolError("server disconnected"),
        httpx.Response(500, text="oops"),
        httpx.Response(503, text="unavailable"),
        httpx.Response(408, text="timeout"),
        httpx.Response(302, headers={"Location": "https://example.invalid"}),
        httpx.Response(200, text="<html>not json"),
        httpx.Response(200, json=["not", "an", "object"]),
        httpx.Response(200, json={"errors": [{"message": "Something went wrong."}]}),
        httpx.Response(200, json={"errors": "broken"}),
        httpx.Response(200, json={"errors": [STOCK_ERROR, {"message": "Internal error"}]}),
        httpx.Response(
            200,
            json={"errors": [STOCK_ERROR], "data": {"podFindAndDeployOnDemand": {"id": "p"}}},
        ),
        httpx.Response(200, json={"data": None}),
        httpx.Response(200, json={"data": {"podFindAndDeployOnDemand": None}}),
        httpx.Response(200, json={"data": {"podFindAndDeployOnDemand": {"name": "n"}}}),
        httpx.Response(200, json={"data": {"podFindAndDeployOnDemand": "odd"}}),
    ],
)
def test_unknown_create_result_is_never_resent(answer: Any) -> None:
    api = FakeRunPod(create=answer)

    with pytest.raises(ProvisionOutcomeUnknownError) as caught:
        provision(make_provider(api), ownership_ref=REF)

    assert api.calls == ["create"]
    assert isinstance(caught.value, ProvisionError)
    assert caught.value.ownership_ref == REF
    assert "console.runpod.io" in str(caught.value)
    assert REF in str(caught.value)


@pytest.mark.parametrize(
    "answer",
    [
        httpx.Response(200, json={"errors": [STOCK_ERROR]}),
        httpx.Response(
            200, json={"errors": [STOCK_ERROR], "data": {"podFindAndDeployOnDemand": None}}
        ),
        httpx.Response(
            200,
            json={"errors": [{"message": "x", "extensions": {"code": "SUPPLY_CONSTRAINT"}}]},
        ),
        httpx.Response(
            200, json={"errors": [{"message": "x", "extensions": {"code": "BAD_USER_INPUT"}}]}
        ),
        httpx.Response(400, text="invalid input"),
        httpx.Response(429, text="slow down"),
    ],
)
def test_proven_non_creation_moves_to_the_next_gpu(answer: httpx.Response) -> None:
    api = FakeRunPod(create=[answer, created()])

    instance = provision(make_provider(api))

    assert [item["gpuTypeId"] for item in api.create_inputs] == ["NVIDIA L40S", FALLBACK]
    assert instance.gpu_type == FALLBACK


def test_unknown_result_after_a_proven_failure_stops_the_fallback() -> None:
    api = FakeRunPod(
        create=[httpx.Response(200, json={"errors": [STOCK_ERROR]}), httpx.ReadTimeout("t")]
    )
    with pytest.raises(ProvisionOutcomeUnknownError):
        provider = make_provider(api)
        provider.provision("L40S", "qwen3.8-27b", fallback_gpus=[FALLBACK, "NVIDIA B200"])
    assert api.calls == ["create", "create"]


def test_all_gpus_proven_unavailable_is_a_plain_provision_error() -> None:
    api = FakeRunPod(create=httpx.Response(200, json={"errors": [STOCK_ERROR]}))
    with pytest.raises(ProvisionError) as caught:
        provision(make_provider(api))
    assert not isinstance(caught.value, ProvisionOutcomeUnknownError)
    assert api.calls == ["create", "create"]


def test_authentication_error_on_create_is_unchanged() -> None:
    api = FakeRunPod(create=httpx.Response(401))
    with pytest.raises(AuthenticationError):
        provision(make_provider(api))
    assert api.calls == ["create"]


def test_errors_echoing_the_request_do_not_show_keys(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf-secret-token")
    echo = "bad: rp-secret-key vllm-secret-key hf-secret-token"
    api = FakeRunPod(create=[httpx.Response(400, text=echo), httpx.Response(500, text=echo)])
    with pytest.raises(ProvisionOutcomeUnknownError) as caught:
        provision(make_provider(api))
    assert "[REDACTED]" in str(caught.value) and "[REDACTED]" in caplog.text
    for shown in (str(caught.value), str(caught.value.__cause__), caplog.text):
        assert "secret" not in shown


def test_ownership_ref_is_the_pod_name_and_an_environment_variable() -> None:
    api = FakeRunPod(create=created())
    provision(make_provider(api), ownership_ref=REF)
    pod_input = api.create_inputs[0]
    env = {item["key"]: item["value"] for item in pod_input["env"]}
    assert pod_input["name"] == REF
    assert env[OWNERSHIP_REF_ENV_NAME] == REF


def test_without_ownership_ref_the_name_is_unchanged() -> None:
    api = FakeRunPod(create=created())
    provision(make_provider(api))
    pod_input = api.create_inputs[0]
    assert pod_input["name"].startswith("commandinfer-")
    assert OWNERSHIP_REF_ENV_NAME not in {item["key"] for item in pod_input["env"]}


@pytest.mark.parametrize("ref", ["", " ", "a b", "a\n", "x" * 129])
def test_invalid_ownership_ref_is_rejected_before_any_request(ref: str) -> None:
    api = FakeRunPod()
    provider = make_provider(api)
    with pytest.raises(ProviderConfigError):
        provision(provider, ownership_ref=ref)
    with pytest.raises(ProviderConfigError):
        provider.find_instances_by_ownership_ref(ref)
    assert api.calls == []


# --- termination -------------------------------------------------------------------------

GQL_DOWN = httpx.Response(502, text="bad gateway")


@pytest.mark.parametrize(
    ("answers", "confirmed"),
    [
        ({"gql_pod": pod_response(None)}, True),
        (
            {
                "gql_pod": GQL_DOWN,
                "rest_pod": httpx.Response(404),
                "rest_list": httpx.Response(200, json=[]),
            },
            True,
        ),
        # A withdrawn REST API answers 404 everywhere: no evidence about the pod.
        (
            {
                "gql_pod": GQL_DOWN,
                "rest_pod": httpx.Response(404),
                "rest_list": httpx.Response(404),
            },
            False,
        ),
        ({"gql_pod": pod_response({"id": "pod_1", "desiredStatus": "EXITED"})}, False),
        ({"gql_pod": pod_response({"id": "pod_1", "desiredStatus": "TERMINATED"})}, False),
        ({"gql_pod": pod_response({"id": "pod_1", "desiredStatus": "RUNNING"})}, False),
        ({"gql_pod": httpx.Response(401)}, False),
        ({"gql_pod": httpx.Response(403)}, False),
        (
            {
                "gql_pod": httpx.Response(
                    200,
                    json={
                        "data": {"pod": None},
                        "errors": [{"message": "no", "extensions": {"code": "FORBIDDEN"}}],
                    },
                )
            },
            False,
        ),
        ({"gql_pod": GQL_DOWN, "rest_pod": httpx.Response(403)}, False),
        ({"gql_pod": GQL_DOWN, "rest_pod": httpx.Response(500)}, False),
        ({"gql_pod": GQL_DOWN, "rest_pod": httpx.ReadTimeout("t")}, False),
        ({"gql_pod": GQL_DOWN, "rest_pod": httpx.Response(200, text="?")}, False),
        ({"gql_pod": GQL_DOWN, "rest_pod": httpx.Response(200, json=None)}, False),
        (
            {
                "gql_pod": httpx.Response(200, json={"data": {}}),
                "rest_pod": httpx.Response(200, json={"id": "pod_1", "desiredStatus": "EXITED"}),
            },
            False,
        ),
    ],
)
def test_only_404_and_null_pod_confirm_termination(
    answers: dict[str, Any], confirmed: bool
) -> None:
    result = make_provider(FakeRunPod(**answers)).confirm_terminated("pod_1", timeout=0)
    assert result.supported
    assert result.confirmed is confirmed
    assert bool(result) is confirmed


def test_confirm_terminated_waits_until_the_pod_is_gone() -> None:
    alive = pod_response({"id": "pod_1", "desiredStatus": "RUNNING"})
    api = FakeRunPod(gql_pod=[alive, alive, pod_response(None)])
    assert make_provider(api).confirm_terminated("pod_1", timeout=5)
    assert api.calls == ["gql_pod"] * 3


@pytest.mark.parametrize("timeout", [-1.0, float("inf"), float("nan")])
def test_confirm_terminated_rejects_an_unbounded_timeout(timeout: float) -> None:
    with pytest.raises(ProviderConfigError):
        make_provider(FakeRunPod()).confirm_terminated("pod_1", timeout=timeout)


@pytest.mark.parametrize(
    "check",
    [
        lambda provider: provider.confirm_terminated("pod_1", timeout=0),
        lambda provider: provider.get_instance_status("pod_1"),
    ],
)
@pytest.mark.parametrize("retry", ["terminate", "terminate_all"])
def test_acknowledged_terminate_is_sent_again_while_the_pod_remains(
    check: Callable[[RunPodProvider], Any], retry: str
) -> None:
    api = FakeRunPod(
        create=created(),
        terminate=httpx.Response(200, json={"data": {"podTerminate": None}}),
        gql_pod=[
            pod_response({"id": "pod_1", "desiredStatus": "RUNNING"}),
            pod_response(None),
        ],
    )
    provider = make_provider(api)
    instance = provision(provider)
    provider.terminate("pod_1")
    check(provider)
    assert instance.status == InstanceStatus.ERROR

    if retry == "terminate":
        provider.terminate("pod_1")
    else:
        provider.terminate_all()
    assert api.calls.count("terminate") == 2

    assert provider.confirm_terminated("pod_1", timeout=0)
    assert instance.status == InstanceStatus.TERMINATED
    provider.terminate("pod_1")
    assert api.calls.count("terminate") == 2


def test_failed_check_also_makes_terminate_send_again() -> None:
    api = FakeRunPod(
        create=created(),
        terminate=httpx.Response(200, json={"data": {"podTerminate": None}}),
        gql_pod=GQL_DOWN,
        rest_pod=httpx.Response(500),
    )
    provider = make_provider(api)
    provision(provider)
    provider.terminate("pod_1")
    assert not provider.confirm_terminated("pod_1", timeout=0)
    provider.terminate("pod_1")
    assert api.calls.count("terminate") == 2


def test_status_check_does_not_touch_a_running_instance() -> None:
    api = FakeRunPod(
        create=created(), gql_pod=pod_response({"id": "pod_1", "desiredStatus": "RUNNING"})
    )
    provider = make_provider(api, max_runtime_seconds=3600)
    instance = provision(provider)
    status = provider.get_instance_status("pod_1")
    assert (status.exists, status.provider_status) == (True, "RUNNING")
    assert instance.status == InstanceStatus.STARTING
    assert "pod_1" in provider._max_runtime_timers
    provider._cancel_timers("pod_1")


# --- lookup ------------------------------------------------------------------------------


def rest_pod(pod_id: str, ref: str = REF, **extra: Any) -> dict[str, Any]:
    return {"id": pod_id, "name": ref, "env": {OWNERSHIP_REF_ENV_NAME: ref}} | extra


def gql_pod(pod_id: str, ref: str = REF, **extra: Any) -> dict[str, Any]:
    return {"id": pod_id, "name": ref, "env": ["A=b=c", f"{OWNERSHIP_REF_ENV_NAME}={ref}"]} | extra


def gql_list(pods: Any, account: Any = "user_1") -> httpx.Response:
    return httpx.Response(200, json={"data": {"myself": {"id": account, "pods": pods}}})


def lookup(rest: Any, graphql: Any) -> Any:
    api = FakeRunPod(rest_list=rest, gql_list=graphql)
    result = make_provider(api).find_instances_by_ownership_ref(REF)
    assert api.calls == ["rest_list", "gql_list"]
    assert result.supported
    return result


@pytest.mark.parametrize(
    ("ids", "others"),
    [((), ()), (("p1",), ()), (("p1", "p2"), ()), ((), ("x1",)), (("p1",), ("x1", "x2"))],
)
def test_lookup_counts_exact_matches_only(ids: tuple[str, ...], others: tuple[str, ...]) -> None:
    result = lookup(
        httpx.Response(
            200,
            json=[rest_pod(i) for i in ids] + [rest_pod(i, f"{REF}-other") for i in others],
        ),
        gql_list([gql_pod(i) for i in ids] + [gql_pod(i, REF[:-1]) for i in others]),
    )
    assert result.instance_ids == ids
    assert result.account_id == "user_1"
    assert result.complete


def test_lookup_uses_the_variable_first_and_the_name_as_a_fallback() -> None:
    pods = [
        rest_pod("renamed", name="renamed by the user"),
        rest_pod("other_owner", "someone-else", name=REF),
        {"id": "no_env", "name": REF},
    ]
    result = lookup(httpx.Response(200, json=pods), gql_list([]))
    assert result.instance_ids == ("renamed", "no_env")


@pytest.mark.parametrize(
    ("rest", "auth_error"),
    [
        (httpx.Response(401), True),
        (httpx.Response(403), True),
        (httpx.Response(404), False),
        (httpx.Response(500), False),
        (httpx.ConnectError("down"), False),
        (httpx.Response(200, text="?"), False),
        (httpx.Response(200, json=None), False),
        (httpx.Response(200, json={"message": "?"}), False),
        (httpx.Response(200, json=[None]), False),
        (httpx.Response(200, json=[{"name": REF}]), False),
        (httpx.Response(200, json=[{"id": "p1"}]), False),
        (httpx.Response(200, json=[{"id": "p1", "name": "n", "env": 3}]), False),
    ],
)
def test_failed_rest_route_is_not_zero_matches(rest: Any, auth_error: bool) -> None:
    result = lookup(rest, gql_list([gql_pod("p1")]))
    rest_route, graphql_route = result.routes
    assert (rest_route.ok, rest_route.auth_error) == (False, auth_error)
    assert rest_route.error and rest_route.has_more
    assert graphql_route.ok
    assert result.instance_ids == ("p1",)
    assert not result.complete


@pytest.mark.parametrize(
    ("graphql", "auth_error", "account"),
    [
        (httpx.Response(401), True, None),
        (
            httpx.Response(
                200, json={"errors": [{"message": "no", "extensions": {"code": "FORBIDDEN"}}]}
            ),
            True,
            None,
        ),
        (httpx.Response(500), False, None),
        (httpx.ReadTimeout("t"), False, None),
        (httpx.Response(200, json={"data": {"myself": None}}), False, None),
        (gql_list(None), False, "user_1"),
        (gql_list({"edges": []}), False, "user_1"),
    ],
)
def test_failed_graphql_route_is_not_zero_matches(
    graphql: Any, auth_error: bool, account: str | None
) -> None:
    result = lookup(httpx.Response(200, json=[]), graphql)
    rest_route, graphql_route = result.routes
    assert rest_route.ok
    assert (graphql_route.ok, graphql_route.auth_error) == (False, auth_error)
    assert result.account_id == account
    assert not result.complete


def test_lookup_without_an_account_id_is_incomplete() -> None:
    result = lookup(httpx.Response(200, json=[]), gql_list([], account=None))
    assert all(route.ok for route in result.routes)
    assert not result.complete


@pytest.mark.parametrize(
    ("rest", "has_more"),
    [
        (httpx.Response(200, json=[]), False),
        (httpx.Response(200, json=[], headers={"Link": '<https://x/?p=2>; rel="next"'}), True),
        (httpx.Response(200, json={"pods": [], "pagination": {"hasNextPage": False}}), False),
        (httpx.Response(200, json={"pods": [], "pagination": {"hasNextPage": True}}), True),
        (httpx.Response(200, json={"pods": [], "pagination": {}}), True),
        (httpx.Response(200, json={"pods": []}), True),
    ],
)
def test_lookup_reports_a_further_page(rest: httpx.Response, has_more: bool) -> None:
    result = lookup(rest, gql_list([]))
    assert result.routes[0].ok
    assert result.routes[0].has_more is has_more
    assert result.complete is not has_more


# --- other providers and CLI arguments ---------------------------------------------------


class LegacyProvider(ComputeProvider):
    """A user provider written before the recovery hooks existed."""

    name = "legacy"

    def __init__(self) -> None:
        self.events: list[str] = []

    def provision(
        self, gpu_type: str, model_config: str, volume_id: str | None = None
    ) -> InstanceInfo:
        self.events.append("provision")
        return InstanceInfo("i1", "http://127.0.0.1:1", "legacy", gpu_type, model_config)

    def wait_until_ready(self, instance_id: str, timeout: int = 180) -> str:
        return "http://127.0.0.1:1"

    def get_cost_estimate(self, instance_id: str) -> float:
        return 0.0

    def terminate(self, instance_id: str) -> None:
        self.events.append("terminate")


def test_legacy_provider_still_works_and_reports_the_hooks_as_unsupported() -> None:
    provider = LegacyProvider()
    with provider.managed_instance("gpu", "model"):
        pass
    assert provider.events == ["provision", "terminate"]

    status = provider.get_instance_status("i1")
    assert (status.supported, status.exists) == (False, None)
    confirmation = provider.confirm_terminated("i1", timeout=1)
    assert not confirmation and not confirmation.supported
    found = provider.find_instances_by_ownership_ref(REF)
    assert (found.supported, found.instance_ids, found.complete) == (False, (), False)


def test_ownership_ref_is_refused_before_start_when_it_cannot_be_attached() -> None:
    provider = LegacyProvider()
    with pytest.raises(ProviderConfigError):
        with provider.managed_instance("gpu", "model", ownership_ref=REF):
            pass
    assert provider.events == []


def test_managed_instance_passes_the_ownership_ref_to_runpod() -> None:
    api = FakeRunPod(
        create=created(), terminate=httpx.Response(200, json={"data": {"podTerminate": None}})
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": []})
        return api(request)

    with make_provider(handler).managed_instance("L40S", "qwen3.8-27b", ownership_ref=REF):
        pass
    assert api.create_inputs[0]["name"] == REF
    assert api.calls == ["create", "terminate"]


def test_drain_cli_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RUNPOD_VOLUME_ID", raising=False)
    parser = argparse.ArgumentParser()
    RunPodProvider.add_cli_arguments(parser, "drain")

    args = parser.parse_args([])
    assert (args.volume_id, args.no_volume, args.cloud_type) == (None, False, "SECURE")

    bad = parser.parse_args(["--volume-id", "v1", "--cloud-type", "community"])
    with pytest.raises(ProviderConfigError):
        RunPodProvider.validate_cli_args(bad, "drain")
    ok = parser.parse_args(["--volume-id", "v1", "--cloud-type", "community", "--no-volume"])
    RunPodProvider.validate_cli_args(ok, "drain")
