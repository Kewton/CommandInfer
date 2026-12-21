"""Shared provider contract checks, breaking dummies, and CLI secret-env tests."""

from __future__ import annotations

import ast
import json
import math
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest

from commandinfer import batch, cli, vllm_proxy
from commandinfer import config as config_module
from commandinfer.providers import contract, registry
from commandinfer.providers.base import (
    MANAGEMENT_SECRET_ENV_NAMES,
    ComputeProvider,
    HealthCheckTimeoutError,
    InstanceInfo,
    InstanceStatus,
    ProviderCapabilities,
    ProviderConfigError,
    ProviderError,
    TerminationError,
    validate_inference_key_env_name,
    validate_inference_key_value,
    validate_provider_capabilities,
)
from commandinfer.providers.registry import (
    builtin_provider_names,
    builtin_secret_env_declarations,
    child_secret_env_names,
    register_provider,
    registered_secret_env_names,
    unregister_provider,
)
from commandinfer.providers.runpod import RunPodProvider
from commandinfer.providers.endpoint import EndpointProvider

REPO_ROOT = Path(__file__).resolve().parent.parent


def _minimal_config() -> dict[str, Any]:
    return {
        "model": {"id": "qwen3.8-27b", "served_model_name": "qwen3.8-27b"},
        "vllm": {"max_model_len": 32768},
    }


class _DummyBackend:
    def __init__(
        self,
        *,
        fail_terminate: bool = False,
        ready_behavior: str = "ready",
        max_polls: int = 200,
    ) -> None:
        self.fail_terminate = fail_terminate
        self.ready_behavior = ready_behavior
        self.max_polls = max_polls
        self.terminate_requests = 0
        self.destructive_operations = 0
        self.poll_count = 0
        self.live_instances: set[str] = set()

    @property
    def live_count(self) -> int:
        return len(self.live_instances)

    def start(self, instance_id: str) -> None:
        self.live_instances.add(instance_id)

    def check_ready(self) -> bool:
        self.poll_count += 1
        if self.poll_count > self.max_polls:
            raise AssertionError("mock poll limit exceeded")
        if self.ready_behavior == "interrupt":
            raise KeyboardInterrupt()
        return self.ready_behavior == "ready"

    def terminate(self, instance_id: str) -> None:
        self.terminate_requests += 1
        if self.fail_terminate:
            raise TerminationError(f"termination failed for {instance_id}")
        self.destructive_operations += 1
        self.live_instances.discard(instance_id)


class _DummyProvider(ComputeProvider):
    """In-memory canonical provider used to exercise the contract."""

    name = "contract-dummy"
    capabilities = ProviderCapabilities(
        billing=True,
        managed_lifecycle=True,
        secret_env=("DUMMY_CLASS_SECRET",),
    )

    def __init__(
        self,
        *,
        billing: bool = True,
        managed_lifecycle: bool = True,
        secret_env: tuple[str, ...] = ("DUMMY_CLASS_SECRET",),
        instance_secret_env: tuple[str, ...] = ("DUMMY_INSTANCE_SECRET",),
        backend: _DummyBackend | None = None,
    ) -> None:
        self.capabilities = ProviderCapabilities(
            billing=billing,
            managed_lifecycle=managed_lifecycle,
            secret_env=secret_env,
        )
        self.backend = backend or _DummyBackend()
        self.instance_secret_env = tuple(instance_secret_env)
        self.provision_calls: list[dict[str, Any]] = []
        self._seq = 0
        self._elapsed = 0.0

    def secret_env_names(self) -> tuple[str, ...]:
        return tuple(self.capabilities.secret_env) + self.instance_secret_env

    def provision(
        self,
        gpu_type: str,
        model_config: str,
        volume_id: str | None = None,
        vllm_overrides: dict[str, Any] | None = None,
    ) -> InstanceInfo:
        self._seq += 1
        instance_id = f"pod-contract-{self._seq}"
        self.provision_calls.append(
            {
                "gpu_type": gpu_type,
                "model_config": model_config,
                "volume_id": volume_id,
            }
        )
        self.backend.start(instance_id)
        return InstanceInfo(
            instance_id=instance_id,
            endpoint_url=f"https://{instance_id}.invalid",
            provider=self.name,
            gpu_type=gpu_type,
            model_config=model_config,
            hourly_cost_usd=1.5,
            volume_id=volume_id,
            api_key="ci-contract-key",
            status=InstanceStatus.STARTING,
        )

    def wait_until_ready(self, instance_id: str, timeout: int = 180) -> str:
        deadline = time.monotonic() + float(timeout)
        while True:
            if self.backend.check_ready():
                return f"https://{instance_id}.invalid"
            if time.monotonic() >= deadline:
                raise HealthCheckTimeoutError(f"timed out waiting for {instance_id}")
            time.sleep(0.001)

    def get_cost_estimate(self, instance_id: str) -> float:
        if not self.capabilities.billing:
            return 0.0
        self._elapsed += 1.0
        return round(self._elapsed * 1.5, 6)

    def terminate(self, instance_id: str) -> None:
        if not self.capabilities.managed_lifecycle:
            return None
        self.backend.terminate(instance_id)


class _RecordingDummyProvider(_DummyProvider):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.terminate_calls = 0

    def terminate(self, instance_id: str) -> None:
        self.terminate_calls += 1
        self.backend.terminate(instance_id)


class _NeverTerminateProvider(_DummyProvider):
    @contextmanager
    def managed_instance(
        self,
        gpu_type: str,
        model_config: str,
        volume_id: str | None = None,
        timeout: int = 180,
        vllm_overrides: dict[str, Any] | None = None,
    ):
        instance = self.provision(
            gpu_type=gpu_type,
            model_config=model_config,
            volume_id=volume_id,
        )
        instance.endpoint_url = self.wait_until_ready(instance.instance_id, timeout=timeout)
        instance.status = InstanceStatus.READY
        yield instance


class _NoMockDeleteProvider(_DummyProvider):
    def terminate(self, instance_id: str) -> None:
        return None


class _WaitTimeoutNoTerminateProvider(_DummyProvider):
    @contextmanager
    def managed_instance(
        self,
        gpu_type: str,
        model_config: str,
        volume_id: str | None = None,
        timeout: int = 180,
        vllm_overrides: dict[str, Any] | None = None,
    ):
        instance = self.provision(
            gpu_type=gpu_type,
            model_config=model_config,
            volume_id=volume_id,
        )
        try:
            ready_url = self.wait_until_ready(instance.instance_id, timeout=timeout)
            instance.endpoint_url = ready_url
            instance.status = InstanceStatus.READY
            yield instance
        except HealthCheckTimeoutError:
            raise
        except BaseException:
            self.terminate(instance.instance_id)
            raise
        else:
            self.terminate(instance.instance_id)


class _NonIdempotentProvider(_DummyProvider):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._terminated = False

    def terminate(self, instance_id: str) -> None:
        if self._terminated:
            raise TerminationError("already terminated")
        self._terminated = True
        super().terminate(instance_id)


class _DecreasingCostProvider(_DummyProvider):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._cost_calls = 0

    def get_cost_estimate(self, instance_id: str) -> float:
        self._cost_calls += 1
        return float(max(0, 4 - self._cost_calls))


class _ConstantCostProvider(_DummyProvider):
    def __init__(self, value: float, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._value = value

    def get_cost_estimate(self, instance_id: str) -> float:
        return self._value


class _FreeNonZeroCostProvider(_DummyProvider):
    def get_cost_estimate(self, instance_id: str) -> float:
        return 1.25


class _SwallowTerminateProvider(_DummyProvider):
    @contextmanager
    def managed_instance(
        self,
        gpu_type: str,
        model_config: str,
        volume_id: str | None = None,
        timeout: int = 180,
        vllm_overrides: dict[str, Any] | None = None,
    ):
        instance = self.provision(
            gpu_type=gpu_type,
            model_config=model_config,
            volume_id=volume_id,
        )
        try:
            instance.endpoint_url = self.wait_until_ready(instance.instance_id, timeout=timeout)
            instance.status = InstanceStatus.READY
            yield instance
        finally:
            try:
                self.terminate(instance.instance_id)
            except ProviderError:
                pass


class _LocalTerminateFailureProvider(_DummyProvider):
    def terminate(self, instance_id: str) -> None:
        raise TerminationError("failed locally without contacting the backend")


class _UnmanagedDestructiveProvider(_DummyProvider):
    @contextmanager
    def managed_instance(
        self,
        gpu_type: str,
        model_config: str,
        volume_id: str | None = None,
        timeout: int = 180,
        vllm_overrides: dict[str, Any] | None = None,
    ):
        instance = self.provision(
            gpu_type=gpu_type,
            model_config=model_config,
            volume_id=volume_id,
        )
        try:
            instance.endpoint_url = self.wait_until_ready(instance.instance_id, timeout=timeout)
            instance.status = InstanceStatus.READY
            yield instance
        finally:
            self.backend.terminate(instance.instance_id)


class _ReservedSecretProvider(_DummyProvider):
    def secret_env_names(self) -> tuple[str, ...]:
        return ("COMMANDINFER_API_KEY",)


class _WaitInterruptProvider(_RecordingDummyProvider):
    def wait_until_ready(self, instance_id: str, timeout: int = 180) -> str:
        raise KeyboardInterrupt()


class _IgnoresTimeoutProvider(_DummyProvider):
    def wait_until_ready(self, instance_id: str, timeout: int = 180) -> str:
        while not self.backend.check_ready():
            pass
        return f"https://{instance_id}.invalid"


class _WrongTimeoutExceptionProvider(_DummyProvider):
    def wait_until_ready(self, instance_id: str, timeout: int = 180) -> str:
        if not self.backend.check_ready():
            raise RuntimeError("wrong timeout exception")
        return f"https://{instance_id}.invalid"


class _SwallowWaitInterruptProvider(_DummyProvider):
    def wait_until_ready(self, instance_id: str, timeout: int = 180) -> str:
        try:
            self.backend.check_ready()
        except KeyboardInterrupt:
            return f"https://{instance_id}.invalid"
        return f"https://{instance_id}.invalid"


class _PreBodyRuntimeErrorProvider(_DummyProvider):
    @contextmanager
    def managed_instance(
        self,
        gpu_type: str,
        model_config: str,
        volume_id: str | None = None,
        timeout: int = 180,
        vllm_overrides: dict[str, Any] | None = None,
    ):
        raise RuntimeError("raised before entering the managed body")
        yield None


class _ReissuedBodyExceptionProvider(_DummyProvider):
    @contextmanager
    def managed_instance(
        self,
        gpu_type: str,
        model_config: str,
        volume_id: str | None = None,
        timeout: int = 180,
        vllm_overrides: dict[str, Any] | None = None,
    ):
        instance = self.provision(
            gpu_type=gpu_type,
            model_config=model_config,
            volume_id=volume_id,
        )
        try:
            instance.endpoint_url = self.wait_until_ready(instance.instance_id, timeout=timeout)
            instance.status = InstanceStatus.READY
            try:
                yield instance
            except RuntimeError as exc:
                raise RuntimeError(f"reissued: {exc}") from None
            except KeyboardInterrupt:
                raise KeyboardInterrupt() from None
        finally:
            self.terminate(instance.instance_id)


class _CookedTimeoutWithoutWaitProvider(_DummyProvider):
    @contextmanager
    def managed_instance(
        self,
        gpu_type: str,
        model_config: str,
        volume_id: str | None = None,
        timeout: int = 180,
        vllm_overrides: dict[str, Any] | None = None,
    ):
        instance = self.provision(
            gpu_type=gpu_type,
            model_config=model_config,
            volume_id=volume_id,
        )
        try:
            raise HealthCheckTimeoutError("cooked timeout without calling wait_until_ready")
        finally:
            self.terminate(instance.instance_id)


class _WaitTimeoutInTerminateFailureProvider(_DummyProvider):
    def wait_until_ready(self, instance_id: str, timeout: int = 180) -> str:
        raise HealthCheckTimeoutError("wait failed before the body")


class _ExplodingCostProvider(_DummyProvider):
    def get_cost_estimate(self, instance_id: str) -> float:
        raise RuntimeError("cost query failed")


class _FailFirstTerminateProvider(_DummyProvider):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._terminate_calls = 0

    def terminate(self, instance_id: str) -> None:
        self._terminate_calls += 1
        if self._terminate_calls == 1:
            raise TerminationError("first terminate failed")
        super().terminate(instance_id)


class _FlakyCapabilitiesProvider(_RecordingDummyProvider):
    def __init__(self) -> None:
        self._caps: ProviderCapabilities | None = None
        self._caps_reads = 0
        super().__init__(billing=False, managed_lifecycle=False)

    @property
    def capabilities(self) -> ProviderCapabilities:  # type: ignore[override]
        self._caps_reads += 1
        if self._caps_reads > 1:
            raise RuntimeError("capabilities unreadable")
        assert self._caps is not None
        return self._caps

    @capabilities.setter
    def capabilities(self, value: ProviderCapabilities) -> None:
        self._caps = value


def _scenario_harness_factory(
    provider_cls: Any,
    *,
    captured_backends: list[_DummyBackend] | None = None,
    **kwargs: Any,
) -> Any:
    def factory(scenario: str) -> contract.ScenarioHarness:
        if scenario == contract.SCENARIO_WAIT_INTERRUPT:
            ready_behavior = "interrupt"
        elif scenario == contract.SCENARIO_WAIT_TIMEOUT:
            ready_behavior = "never_ready"
        else:
            ready_behavior = "ready"
        backend = _DummyBackend(
            fail_terminate=(scenario == contract.SCENARIO_TERMINATE_FAILURE),
            ready_behavior=ready_behavior,
        )
        if captured_backends is not None:
            captured_backends.append(backend)
        provider = provider_cls(backend=backend, **kwargs)
        return contract.ScenarioHarness(
            provider=provider,
            mock_terminate_calls=lambda: backend.terminate_requests,
            destructive_operations=lambda: backend.destructive_operations,
        )

    return factory


class _RunPodMock:
    def __init__(
        self,
        *,
        fail_terminate: bool = False,
        health_mode: str = "ready",
        max_polls: int = 200,
    ) -> None:
        self.fail_terminate = fail_terminate
        self.health_mode = health_mode
        self.max_polls = max_polls
        self.mock_terminate_calls = 0
        self.destructive_operations = 0
        self.poll_count = 0
        self.live_pods: set[str] = set()

    @property
    def live_count(self) -> int:
        return len(self.live_pods)

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.runpod.io":
            body = json.loads(request.content.decode("utf-8"))
            query = body["query"]
            if "podFindAndDeployOnDemand" in query:
                self.live_pods.add("pod_contract_rp")
                return httpx.Response(
                    200,
                    json={
                        "data": {
                            "podFindAndDeployOnDemand": {
                                "id": "pod_contract_rp",
                                "name": "contract",
                                "desiredStatus": "RUNNING",
                                "costPerHr": 0.79,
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
                                "id": "pod_contract_rp",
                                "costPerHr": 0.79,
                                "runtime": {"uptimeInSeconds": 3600},
                            }
                        }
                    },
                )
            if "podTerminate" in query:
                self.mock_terminate_calls += 1
                if self.fail_terminate:
                    return httpx.Response(500, text="graphql failure")
                self.destructive_operations += 1
                self.live_pods.discard("pod_contract_rp")
                return httpx.Response(200, json={"data": {"podTerminate": None}})
            raise AssertionError(f"Unexpected GraphQL query: {query}")

        if request.url.host == "rest.runpod.io":
            self.mock_terminate_calls += 1
            if self.fail_terminate:
                return httpx.Response(400, text="bad request")
            self.destructive_operations += 1
            self.live_pods.discard("pod_contract_rp")
            return httpx.Response(204)

        if request.url.path == "/v1/models":
            self.poll_count += 1
            if self.poll_count > self.max_polls:
                raise AssertionError("mock poll limit exceeded")
            if self.health_mode == "interrupt":
                raise KeyboardInterrupt()
            if self.health_mode == "never_ready":
                return httpx.Response(503, text="starting")
            return httpx.Response(200, json={"data": []})

        raise AssertionError(f"Unexpected request: {request.method} {request.url}")


class _RunPodScenarioRunner:
    def __init__(self, captured_mocks: list[_RunPodMock] | None = None) -> None:
        self.captured_mocks = captured_mocks

    def __call__(self, scenario: str) -> contract.ScenarioHarness:
        if scenario == contract.SCENARIO_WAIT_INTERRUPT:
            health_mode = "interrupt"
        elif scenario == contract.SCENARIO_WAIT_TIMEOUT:
            health_mode = "never_ready"
        else:
            health_mode = "ready"
        mock = _RunPodMock(
            fail_terminate=(scenario == contract.SCENARIO_TERMINATE_FAILURE),
            health_mode=health_mode,
        )
        if self.captured_mocks is not None:
            self.captured_mocks.append(mock)
        client = httpx.Client(transport=httpx.MockTransport(mock.handler))
        provider = RunPodProvider(
            api_key="test-key",
            poll_interval=0.001,
            max_runtime_seconds=None,
            terminate_on_exit=False,
            http_client=client,
            max_graphql_retries=0,
            retry_backoff_cap_seconds=0.0,
            rest_terminate_attempts=1,
            rest_retry_backoff_seconds=0.0,
        )
        return contract.ScenarioHarness(
            provider=provider,
            mock_terminate_calls=lambda: mock.mock_terminate_calls,
            destructive_operations=lambda: mock.destructive_operations,
            cleanup=client.close,
        )


class _EndpointScenarioRunner:
    def __call__(self, scenario: str) -> contract.ScenarioHarness:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path != "/v1/models":
                raise AssertionError(f"Unexpected request: {request.method} {request.url}")
            if scenario == contract.SCENARIO_WAIT_INTERRUPT:
                raise KeyboardInterrupt()
            if scenario == contract.SCENARIO_WAIT_TIMEOUT:
                return httpx.Response(503, text="starting")
            return httpx.Response(
                200,
                json={"object": "list", "data": [{"id": "contract-model"}]},
            )

        client = httpx.Client(transport=httpx.MockTransport(handler))
        provider = EndpointProvider(
            endpoint_url="https://contract.invalid/v1",
            api_key_env="CONTRACT_ENDPOINT_API_KEY",
            served_model_name="contract-model",
            http_client=client,
        )
        return contract.ScenarioHarness(
            provider=provider,
            mock_terminate_calls=lambda: 0,
            destructive_operations=lambda: 0,
            cleanup=client.close,
        )


BUILTIN_CONTRACT_RUNNERS: dict[str, type] = {
    "endpoint": _EndpointScenarioRunner,
    "runpod": _RunPodScenarioRunner,
}


@pytest.mark.parametrize("provider_name", sorted(BUILTIN_CONTRACT_RUNNERS))
def test_provider_contract_passes_on_builtin_provider(provider_name: str) -> None:
    contract.run_provider_contract(BUILTIN_CONTRACT_RUNNERS[provider_name]())


def test_contract_test_targets_match_builtin_providers() -> None:
    assert set(BUILTIN_CONTRACT_RUNNERS) == set(builtin_provider_names())


@pytest.mark.parametrize(
    "billing,managed_lifecycle",
    [(True, True), (False, True), (False, False)],
)
def test_provider_contract_passes_on_canonical_dummy_providers(
    billing: bool,
    managed_lifecycle: bool,
) -> None:
    runner = _scenario_harness_factory(
        _DummyProvider,
        billing=billing,
        managed_lifecycle=managed_lifecycle,
    )
    contract.run_provider_contract(runner)


def test_provider_contract_rejects_billing_without_managed_lifecycle() -> None:
    runner = _scenario_harness_factory(
        _DummyProvider,
        billing=True,
        managed_lifecycle=False,
    )
    with pytest.raises(contract.ProviderContractViolation, match="managed_lifecycle"):
        contract.run_provider_contract(runner)


def test_provider_contract_rejects_provider_that_never_terminates() -> None:
    runner = _scenario_harness_factory(_NeverTerminateProvider)
    with pytest.raises(contract.ProviderContractViolation, match="body_exception"):
        contract.run_provider_contract(runner, scenarios=[contract.SCENARIO_BODY_EXCEPTION])


def test_provider_contract_counts_both_provider_and_mock_terminations() -> None:
    runner = _scenario_harness_factory(_NoMockDeleteProvider)
    with pytest.raises(contract.ProviderContractViolation, match="mock backend"):
        contract.run_provider_contract(runner, scenarios=[contract.SCENARIO_BODY_EXCEPTION])


def test_provider_contract_rejects_wait_timeout_without_termination() -> None:
    runner = _scenario_harness_factory(_WaitTimeoutNoTerminateProvider)
    with pytest.raises(contract.ProviderContractViolation, match="wait_timeout"):
        contract.run_provider_contract(runner, scenarios=[contract.SCENARIO_WAIT_TIMEOUT])


def test_provider_contract_rejects_non_idempotent_terminate() -> None:
    runner = _scenario_harness_factory(_NonIdempotentProvider)
    with pytest.raises(contract.ProviderContractViolation, match="terminate_idempotent"):
        contract.run_provider_contract(runner, scenarios=[contract.SCENARIO_TERMINATE_IDEMPOTENT])


def test_provider_contract_rejects_decreasing_cost_when_billing() -> None:
    runner = _scenario_harness_factory(_DecreasingCostProvider)
    with pytest.raises(contract.ProviderContractViolation, match="cost_estimate"):
        contract.run_provider_contract(runner, scenarios=[contract.SCENARIO_COST_ESTIMATE])


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_provider_contract_rejects_non_finite_cost(value: float) -> None:
    runner = _scenario_harness_factory(_ConstantCostProvider, value=value)
    with pytest.raises(contract.ProviderContractViolation, match="finite"):
        contract.run_provider_contract(runner, scenarios=[contract.SCENARIO_COST_ESTIMATE])


def test_provider_contract_rejects_nonzero_cost_without_billing() -> None:
    runner = _scenario_harness_factory(
        _FreeNonZeroCostProvider,
        billing=False,
        managed_lifecycle=True,
    )
    with pytest.raises(contract.ProviderContractViolation, match="zero cost"):
        contract.run_provider_contract(runner, scenarios=[contract.SCENARIO_COST_ESTIMATE])


def test_provider_contract_rejects_swallowed_termination_failure() -> None:
    runner = _scenario_harness_factory(_SwallowTerminateProvider)
    with pytest.raises(contract.ProviderContractViolation, match="terminate_failure"):
        contract.run_provider_contract(runner, scenarios=[contract.SCENARIO_TERMINATE_FAILURE])


def test_provider_contract_requires_mock_termination_request_on_failure() -> None:
    runner = _scenario_harness_factory(_LocalTerminateFailureProvider)
    with pytest.raises(contract.ProviderContractViolation, match="mock backend"):
        contract.run_provider_contract(runner, scenarios=[contract.SCENARIO_TERMINATE_FAILURE])


def test_provider_contract_rejects_unmanaged_destructive_operations() -> None:
    runner = _scenario_harness_factory(
        _UnmanagedDestructiveProvider,
        billing=False,
        managed_lifecycle=False,
    )
    with pytest.raises(contract.ProviderContractViolation, match="unmanaged"):
        contract.run_provider_contract(runner, scenarios=[contract.SCENARIO_BODY_EXCEPTION])


def test_provider_contract_rejects_leaked_instance_secret_env() -> None:
    runner = _scenario_harness_factory(
        _ReservedSecretProvider,
        billing=True,
        managed_lifecycle=True,
        secret_env=(),
        instance_secret_env=(),
    )
    with pytest.raises(contract.ProviderContractViolation, match="COMMANDINFER_API_KEY"):
        contract.run_provider_contract(runner, scenarios=[contract.SCENARIO_SECRET_ENV])


def test_provider_contract_rejects_body_exception_before_entering_body() -> None:
    runner = _scenario_harness_factory(_PreBodyRuntimeErrorProvider)
    with pytest.raises(contract.ProviderContractViolation, match="body"):
        contract.run_provider_contract(runner, scenarios=[contract.SCENARIO_BODY_EXCEPTION])


@pytest.mark.parametrize(
    "scenario",
    [contract.SCENARIO_BODY_EXCEPTION, contract.SCENARIO_BODY_KEYBOARD_INTERRUPT],
)
def test_provider_contract_requires_same_body_exception_object(scenario: str) -> None:
    runner = _scenario_harness_factory(_ReissuedBodyExceptionProvider)
    with pytest.raises(contract.ProviderContractViolation, match="same exception object"):
        contract.run_provider_contract(runner, scenarios=[scenario])


def test_provider_contract_rejects_timeout_ignoring_provider_without_hanging() -> None:
    runner = _scenario_harness_factory(_IgnoresTimeoutProvider)
    started = time.monotonic()
    with pytest.raises(contract.ProviderContractViolation, match="ProviderError"):
        contract.run_provider_contract(runner, scenarios=[contract.SCENARIO_WAIT_TIMEOUT])
    assert time.monotonic() - started < 2.0


def test_provider_contract_rejects_wrong_timeout_exception_type() -> None:
    runner = _scenario_harness_factory(_WrongTimeoutExceptionProvider)
    with pytest.raises(contract.ProviderContractViolation, match="ProviderError"):
        contract.run_provider_contract(runner, scenarios=[contract.SCENARIO_WAIT_TIMEOUT])


def test_provider_contract_rejects_swallowed_wait_interrupt() -> None:
    runner = _scenario_harness_factory(_SwallowWaitInterruptProvider)
    with pytest.raises(contract.ProviderContractViolation, match="wait_interrupt"):
        contract.run_provider_contract(runner, scenarios=[contract.SCENARIO_WAIT_INTERRUPT])


def test_provider_contract_requires_wait_until_ready_called_on_timeout() -> None:
    runner = _scenario_harness_factory(_CookedTimeoutWithoutWaitProvider)
    with pytest.raises(contract.ProviderContractViolation, match="wait_until_ready"):
        contract.run_provider_contract(runner, scenarios=[contract.SCENARIO_WAIT_TIMEOUT])


def test_provider_contract_distinguishes_terminate_failure_from_wait_failure() -> None:
    runner = _scenario_harness_factory(_WaitTimeoutInTerminateFailureProvider)
    with pytest.raises(contract.ProviderContractViolation, match="body"):
        contract.run_provider_contract(runner, scenarios=[contract.SCENARIO_TERMINATE_FAILURE])


def test_provider_contract_cost_and_idempotent_leave_zero_live_instances() -> None:
    backends: list[_DummyBackend] = []
    runner = _scenario_harness_factory(_DummyProvider, captured_backends=backends)
    contract.run_provider_contract(
        runner,
        scenarios=[contract.SCENARIO_COST_ESTIMATE, contract.SCENARIO_TERMINATE_IDEMPOTENT],
    )
    assert len(backends) == 2
    assert [backend.live_count for backend in backends] == [0, 0]

    mocks: list[_RunPodMock] = []
    runpod_runner = _RunPodScenarioRunner(captured_mocks=mocks)
    contract.run_provider_contract(
        runpod_runner,
        scenarios=[contract.SCENARIO_COST_ESTIMATE, contract.SCENARIO_TERMINATE_IDEMPOTENT],
    )
    assert len(mocks) == 2
    assert [mock.live_count for mock in mocks] == [0, 0]


def test_provider_contract_cost_estimate_terminates_when_estimate_raises() -> None:
    backends: list[_DummyBackend] = []
    runner = _scenario_harness_factory(_ExplodingCostProvider, captured_backends=backends)
    with pytest.raises(contract.ProviderContractViolation, match="cost_estimate"):
        contract.run_provider_contract(runner, scenarios=[contract.SCENARIO_COST_ESTIMATE])
    assert len(backends) == 1
    assert backends[0].live_count == 0
    assert backends[0].terminate_requests == 1
    assert backends[0].destructive_operations == 1


def test_provider_contract_idempotent_cleans_up_when_first_terminate_fails() -> None:
    backends: list[_DummyBackend] = []
    runner = _scenario_harness_factory(_FailFirstTerminateProvider, captured_backends=backends)
    with pytest.raises(contract.ProviderContractViolation, match="terminate_idempotent"):
        contract.run_provider_contract(runner, scenarios=[contract.SCENARIO_TERMINATE_IDEMPOTENT])
    assert len(backends) == 1
    assert backends[0].live_count == 0
    assert backends[0].terminate_requests == 1
    assert backends[0].destructive_operations == 1


def test_contract_secret_env_checks_management_defaults_with_empty_declarations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_parent: list[dict[str, str]] = []
    seen_task: list[dict[str, str]] = []
    seen_exec_extra: list[tuple[str, ...]] = []
    seen_task_extra: list[tuple[str, ...]] = []
    real_exec = cli.build_exec_env
    real_task = batch.build_task_env

    def _exec_spy(*args: Any, **kwargs: Any) -> dict[str, str]:
        seen_parent.append(dict(kwargs.get("base_env") or {}))
        seen_exec_extra.append(tuple(kwargs.get("extra_secret_envs") or ()))
        return real_exec(*args, **kwargs)

    def _task_spy(
        base_env: Any, task_env: Any = None, extra_secret_envs: Any = ()
    ) -> dict[str, str]:
        seen_task.append(dict(task_env or {}))
        seen_task_extra.append(tuple(extra_secret_envs or ()))
        return real_task(base_env, task_env, extra_secret_envs=extra_secret_envs)

    monkeypatch.setattr(cli, "build_exec_env", _exec_spy)
    monkeypatch.setattr(batch, "build_task_env", _task_spy)
    runner = _scenario_harness_factory(
        _DummyProvider,
        billing=True,
        managed_lifecycle=True,
        secret_env=(),
        instance_secret_env=(),
    )
    contract.run_provider_contract(runner, scenarios=[contract.SCENARIO_SECRET_ENV])
    assert seen_parent and "RUNPOD_API_KEY" in seen_parent[0]
    assert "HF_TOKEN" in seen_parent[0]
    assert seen_task and "RUNPOD_API_KEY" in seen_task[0]
    assert "HF_TOKEN" in seen_task[0]
    assert seen_exec_extra == [()]
    assert seen_task_extra == [()]


def test_contract_secret_env_passes_only_provider_declared_names_as_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_exec_extra: list[tuple[str, ...]] = []
    seen_task_extra: list[tuple[str, ...]] = []
    real_exec = cli.build_exec_env
    real_task = batch.build_task_env

    def _exec_spy(*args: Any, **kwargs: Any) -> dict[str, str]:
        seen_exec_extra.append(tuple(kwargs.get("extra_secret_envs") or ()))
        return real_exec(*args, **kwargs)

    def _task_spy(
        base_env: Any, task_env: Any = None, extra_secret_envs: Any = ()
    ) -> dict[str, str]:
        seen_task_extra.append(tuple(extra_secret_envs or ()))
        return real_task(base_env, task_env, extra_secret_envs=extra_secret_envs)

    monkeypatch.setattr(cli, "build_exec_env", _exec_spy)
    monkeypatch.setattr(batch, "build_task_env", _task_spy)
    runner = _scenario_harness_factory(_DummyProvider)
    contract.run_provider_contract(runner, scenarios=[contract.SCENARIO_SECRET_ENV])
    expected = {"DUMMY_CLASS_SECRET", "DUMMY_INSTANCE_SECRET"}
    assert set(seen_exec_extra[0]) == expected
    assert set(seen_task_extra[0]) == expected
    assert not set(seen_exec_extra[0]) & set(MANAGEMENT_SECRET_ENV_NAMES)
    assert not set(seen_task_extra[0]) & set(MANAGEMENT_SECRET_ENV_NAMES)


def test_contract_module_does_not_import_pytest() -> None:
    tree = ast.parse(
        (REPO_ROOT / "src" / "commandinfer" / "providers" / "contract.py").read_text(
            encoding="utf-8"
        )
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(not alias.name.startswith("pytest") for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "pytest"
            assert not (node.module or "").startswith("pytest.")


def test_validate_provider_capabilities_rejects_non_capabilities() -> None:
    with pytest.raises(ProviderConfigError, match="ProviderCapabilities"):
        validate_provider_capabilities(object(), provider_name="invalid")
    caps = ProviderCapabilities(billing=False, managed_lifecycle=False)
    assert validate_provider_capabilities(caps, provider_name="ok") is caps


def test_register_provider_rejects_invalid_capabilities_and_allows_stubs() -> None:
    class InvalidBillingProvider(ComputeProvider):
        name = "invalid-billing-provider"
        capabilities = ProviderCapabilities(billing=True, managed_lifecycle=False)

        def provision(self, gpu_type, model_config, volume_id=None):
            raise AssertionError("must not provision")

        def wait_until_ready(self, instance_id, timeout=180):
            raise AssertionError("must not wait")

        def get_cost_estimate(self, instance_id):
            return 1.0

        def terminate(self, instance_id):
            return None

    class WrongCapabilitiesProvider:
        capabilities = {"billing": True}

    with pytest.raises(ProviderConfigError, match="managed_lifecycle"):
        register_provider("invalid-billing-provider", InvalidBillingProvider)
    assert "invalid-billing-provider" not in registry.available_providers()
    with pytest.raises(ProviderConfigError, match="ProviderCapabilities"):
        register_provider("wrong-capabilities-provider", WrongCapabilitiesProvider)
    assert "wrong-capabilities-provider" not in registry.available_providers()

    def _factory(**_kwargs: Any) -> Any:
        raise AssertionError("must not create")

    register_provider("factory-without-capabilities", _factory)
    try:
        assert "factory-without-capabilities" in registry.available_providers()
    finally:
        unregister_provider("factory-without-capabilities")


def test_managed_instance_rejects_billing_without_managed_lifecycle_before_provision() -> None:
    provider = _DummyProvider(billing=True, managed_lifecycle=False)
    with pytest.raises(ProviderConfigError, match="managed_lifecycle"):
        with provider.managed_instance("gpu", "qwen3.8-27b", timeout=5):
            raise AssertionError("context body must not run")
    assert provider.provision_calls == []
    assert provider.backend.terminate_requests == 0
    assert provider.backend.destructive_operations == 0


@pytest.mark.parametrize(
    "entry_managed,final_managed,expected_terminate_calls",
    [
        (False, False, 0),
        (False, True, 1),
        (True, False, 1),
        (True, True, 1),
    ],
)
def test_managed_instance_rereads_capabilities_in_finally(
    entry_managed: bool,
    final_managed: bool,
    expected_terminate_calls: int,
) -> None:
    provider = _RecordingDummyProvider(
        billing=entry_managed,
        managed_lifecycle=entry_managed,
    )
    with provider.managed_instance("gpu", "qwen3.8-27b", timeout=5):
        if final_managed != entry_managed:
            provider.capabilities = ProviderCapabilities(
                billing=False,
                managed_lifecycle=final_managed,
            )
    assert provider.terminate_calls == expected_terminate_calls
    assert provider.backend.destructive_operations == expected_terminate_calls


def test_managed_instance_terminates_when_final_capabilities_unreadable() -> None:
    provider = _FlakyCapabilitiesProvider()
    with provider.managed_instance("gpu", "qwen3.8-27b", timeout=5):
        pass
    assert provider.terminate_calls == 1
    assert provider.backend.destructive_operations == 1


def test_managed_instance_terminates_when_final_billing_is_true() -> None:
    provider = _RecordingDummyProvider(billing=False, managed_lifecycle=False)
    with provider.managed_instance("gpu", "qwen3.8-27b", timeout=5):
        provider.capabilities = ProviderCapabilities(
            billing=True,
            managed_lifecycle=False,
        )
    assert provider.terminate_calls == 1
    assert provider.backend.destructive_operations == 1


def test_reject_invalid_provider_capabilities_marks_up_exec_batch_exit_2(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    tasks_file = tmp_path / "tasks.jsonl"
    tasks_file.write_text(
        json.dumps({"id": "t1", "cmd": [sys.executable, "-c", "pass"]}) + "\n",
        encoding="utf-8",
    )
    provider = _DummyProvider(billing=True, managed_lifecycle=False)
    factory = lambda **_: provider  # noqa: E731
    cases = [
        (["up", "--config", "qwen3.8-27b"], "up"),
        (["exec", "--config", "qwen3.8-27b", "--", sys.executable, "-c", "pass"], "exec"),
        (
            [
                "batch",
                "--tasks",
                str(tasks_file),
                "--output-dir",
                str(tmp_path / "out"),
            ],
            "batch",
        ),
    ]
    for argv, command in cases:
        rc = cli.main(argv, provider_factory=factory)
        assert rc == 2
        err = capsys.readouterr().err
        assert command in err
        assert "managed_lifecycle" in err
    assert provider.provision_calls == []
    assert provider.backend.terminate_requests == 0


def test_legacy_stub_without_capabilities_still_runs_up(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    class LegacyStub:
        def provision(self, gpu_type, model_config, volume_id=None):
            return InstanceInfo(
                instance_id="pod_legacy_up",
                endpoint_url="https://pod_legacy_up.invalid",
                provider="legacy",
                gpu_type=gpu_type,
                model_config=model_config,
                hourly_cost_usd=1.0,
                api_key="ci-legacy",
                status=InstanceStatus.STARTING,
            )

        def wait_until_ready(self, instance_id, timeout=180):
            return f"https://{instance_id}.invalid"

        def terminate(self, instance_id):
            return None

    state_file = tmp_path / "instances.json"
    rc = cli.main(
        [
            "--state-file",
            str(state_file),
            "up",
            "--config",
            "qwen3.8-27b",
        ],
        provider_factory=lambda **_: LegacyStub(),
    )
    assert rc == 0
    assert "pod_legacy_up" in capsys.readouterr().out
    saved = cli.load_state(state_file)
    assert "pod_legacy_up" in saved


def test_validate_inference_key_env_name_rejects_management_credentials() -> None:
    for env_name in ("RUNPOD_API_KEY", "HF_TOKEN"):
        with pytest.raises(ProviderConfigError, match=env_name):
            validate_inference_key_env_name(env_name)
    assert validate_inference_key_env_name("  MY_INFERENCE_KEY  ") == "MY_INFERENCE_KEY"
    with pytest.raises(ProviderConfigError):
        validate_inference_key_env_name("  ")


def test_validate_inference_key_value_rejects_management_credential_collision() -> None:
    secret = "synthetic-management-secret-value"
    with pytest.raises(ProviderConfigError, match="RUNPOD_API_KEY") as runpod_exc:
        validate_inference_key_value(secret, {"RUNPOD_API_KEY": secret})
    assert secret not in str(runpod_exc.value)
    with pytest.raises(ProviderConfigError, match="HF_TOKEN") as hf_exc:
        validate_inference_key_value(secret, {"HF_TOKEN": secret})
    assert secret not in str(hf_exc.value)

    validate_inference_key_value(secret, {"RUNPOD_API_KEY": "other", "HF_TOKEN": ""})
    validate_inference_key_value(None, {"RUNPOD_API_KEY": secret})
    validate_inference_key_value("", {"RUNPOD_API_KEY": secret})


def _write_tasks(path: Path, entries: list[dict[str, Any]]) -> Path:
    path.write_text("\n".join(json.dumps(entry) for entry in entries) + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "key_source",
    ["argument", "config", "environment"],
)
@pytest.mark.parametrize("command", ["up", "exec", "batch"])
def test_cli_rejects_used_inference_key_equal_to_management_credential(
    command: str,
    key_source: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret = "synthetic-management-secret-value"
    monkeypatch.setenv("RUNPOD_API_KEY", secret)
    monkeypatch.setenv("HF_TOKEN", "synthetic-other-hf-value")
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    created: list[dict[str, Any]] = []

    def _no_provider(**kwargs: Any) -> Any:
        created.append(kwargs)
        raise AssertionError("provider must not be created")

    config_arg = "qwen3.8-27b"
    extra_args: list[str] = []
    if key_source == "argument":
        extra_args = ["--vllm-api-key", secret]
    elif key_source == "config":
        monkeypatch.setenv("RUNPOD_API_KEY", "12345")
        secret = "12345"
        config_path = tmp_path / "model.yaml"
        config_path.write_text(
            "model:\n  id: Qwen/Qwen3.8-27B-FP8\n"
            "runtime:\n  port: 8000\n"
            "env:\n  VLLM_API_KEY: 12345\n",
            encoding="utf-8",
        )
        config_arg = str(config_path)
    else:
        monkeypatch.setenv("VLLM_API_KEY", secret)

    tasks_file = _write_tasks(
        tmp_path / "tasks.jsonl",
        [{"id": "t1", "cmd": [sys.executable, "-c", "pass"]}],
    )
    if command == "up":
        argv = ["up", "--config", config_arg, *extra_args]
    elif command == "exec":
        argv = [
            "exec",
            "--config",
            config_arg,
            *extra_args,
            "--",
            sys.executable,
            "-c",
            "pass",
        ]
    else:
        argv = [
            "batch",
            "--config",
            config_arg,
            *extra_args,
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(tmp_path / "out"),
        ]
    rc = cli.main(argv, provider_factory=_no_provider)
    assert rc == 2
    err = capsys.readouterr().err
    assert command in err
    assert "RUNPOD_API_KEY" in err
    assert secret not in err
    assert created == []


@pytest.mark.parametrize("command", ["up", "exec", "batch"])
def test_cli_allows_unused_keys_equal_to_management_credential(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "synthetic-management-secret-value"
    monkeypatch.setenv("RUNPOD_API_KEY", secret)
    monkeypatch.setenv("HF_TOKEN", secret)
    monkeypatch.setenv("VLLM_API_KEY", secret)
    provider = _DummyProvider(billing=False, managed_lifecycle=True)
    tasks_file = _write_tasks(
        tmp_path / "tasks.jsonl",
        [{"id": "t1", "cmd": [sys.executable, "-c", "pass"]}],
    )
    if command == "up":
        rc = cli.main(
            ["up", "--config", "qwen3.8-27b", "--vllm-api-key", "safe-explicit-key"],
            provider_factory=lambda **_: provider,
        )
    elif command == "exec":
        monkeypatch.setattr(cli, "_run_child_process", lambda *a, **kw: 0)
        rc = cli.main(
            [
                "exec",
                "--config",
                "qwen3.8-27b",
                "--vllm-api-key",
                "safe-explicit-key",
                "--",
                sys.executable,
                "-c",
                "pass",
            ],
            provider_factory=lambda **_: provider,
        )
    else:
        monkeypatch.setattr(batch, "fetch_vllm_metrics", lambda *a, **kw: None)
        monkeypatch.setattr(batch, "check_vllm_health", lambda *a, **kw: True)
        rc = cli.main(
            [
                "batch",
                "--config",
                "qwen3.8-27b",
                "--vllm-api-key",
                "safe-explicit-key",
                "--tasks",
                str(tasks_file),
                "--output-dir",
                str(tmp_path / "out"),
            ],
            provider_factory=lambda **_: provider,
        )
    assert rc == 0


def test_cli_config_key_beats_unused_environment_credential_collision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "synthetic-management-secret-value"
    monkeypatch.setenv("RUNPOD_API_KEY", secret)
    monkeypatch.setenv("VLLM_API_KEY", secret)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    config_path = tmp_path / "model.yaml"
    config_path.write_text(
        "model:\n  id: Qwen/Qwen3.8-27B-FP8\n"
        "runtime:\n  port: 8000\n"
        "env:\n  VLLM_API_KEY: safe-config-key\n",
        encoding="utf-8",
    )
    provider = _DummyProvider(billing=False, managed_lifecycle=True)
    rc = cli.main(
        ["up", "--config", str(config_path)],
        provider_factory=lambda **_: provider,
    )
    assert rc == 0


@pytest.mark.parametrize("command", ["exec", "batch"])
@pytest.mark.parametrize("use_instance_id", [False, True])
def test_cli_reuse_rejects_recorded_inference_key_equal_to_management_credential(
    command: str,
    use_instance_id: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret = "synthetic-management-secret-value"
    monkeypatch.setenv("HF_TOKEN", secret)
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    state_file = tmp_path / "instances.json"
    cli.save_state(
        state_file,
        {
            "pod_reuse_bad": {
                "instance_id": "pod_reuse_bad",
                "provider": "runpod",
                "openai_base_url": "https://pod_reuse_bad.invalid/v1",
                "api_key": secret,
                "model_config": "qwen3.8-27b",
                "hourly_cost_usd": 1.0,
            }
        },
    )
    reuse_args = ["--instance-id", "pod_reuse_bad"] if use_instance_id else ["--reuse"]
    if command == "exec":
        argv = [
            "--state-file",
            str(state_file),
            "exec",
            *reuse_args,
            "--",
            sys.executable,
            "-c",
            "pass",
        ]
    else:
        tasks_file = _write_tasks(
            tmp_path / "tasks.jsonl",
            [{"id": "t1", "cmd": [sys.executable, "-c", "pass"]}],
        )
        argv = [
            "--state-file",
            str(state_file),
            "batch",
            *reuse_args,
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(tmp_path / "out"),
        ]
    rc = cli.main(argv)
    assert rc == 2
    err = capsys.readouterr().err
    assert command in err
    assert "HF_TOKEN" in err
    assert secret not in err


@pytest.mark.parametrize("command", ["exec", "batch"])
@pytest.mark.parametrize("use_instance_id", [False, True])
def test_cli_reuse_ignores_unused_credential_collisions(
    command: str,
    use_instance_id: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "synthetic-management-secret-value"
    monkeypatch.setenv("RUNPOD_API_KEY", secret)
    monkeypatch.setenv("HF_TOKEN", secret)
    monkeypatch.setenv("VLLM_API_KEY", secret)
    state_file = tmp_path / "instances.json"
    cli.save_state(
        state_file,
        {
            "pod_reuse_ok": {
                "instance_id": "pod_reuse_ok",
                "provider": "runpod",
                "openai_base_url": "https://pod_reuse_ok.invalid/v1",
                "api_key": "ci-safe-reused-key",
                "model_config": "qwen3.8-27b",
                "hourly_cost_usd": 1.0,
            }
        },
    )
    reuse_args = ["--instance-id", "pod_reuse_ok"] if use_instance_id else ["--reuse"]
    if command == "exec":
        monkeypatch.setattr(cli, "_run_child_process", lambda *a, **kw: 0)
        rc = cli.main(
            [
                "--state-file",
                str(state_file),
                "exec",
                *reuse_args,
                "--vllm-api-key",
                secret,
                "--",
                sys.executable,
                "-c",
                "pass",
            ]
        )
    else:
        monkeypatch.setattr(batch, "fetch_vllm_metrics", lambda *a, **kw: None)
        monkeypatch.setattr(batch, "check_vllm_health", lambda *a, **kw: True)
        tasks_file = _write_tasks(
            tmp_path / "tasks.jsonl",
            [{"id": "t1", "cmd": [sys.executable, "-c", "pass"]}],
        )
        rc = cli.main(
            [
                "--state-file",
                str(state_file),
                "batch",
                *reuse_args,
                "--vllm-api-key",
                secret,
                "--tasks",
                str(tasks_file),
                "--output-dir",
                str(tmp_path / "out"),
            ]
        )
    assert rc == 0


def test_build_exec_env_and_task_env_backward_compatible_defaults() -> None:
    base_env = {
        "RUNPOD_API_KEY": "synthetic-runpod",
        "HF_TOKEN": "synthetic-hf",
        "KEEP_ME": "1",
        "COMMANDINFER_API_KEY": "direct-key",
        "COMMANDINFER_PROXY_URL": "https://proxy.invalid",
    }
    exec_env = cli.build_exec_env(
        _minimal_config(),
        openai_base_url="https://example.invalid/v1",
        api_key="ci-key",
        base_env=base_env,
    )
    assert "RUNPOD_API_KEY" not in exec_env
    assert "HF_TOKEN" not in exec_env
    assert exec_env["KEEP_ME"] == "1"
    assert exec_env["COMMANDINFER_API_KEY"] == "ci-key"
    assert exec_env["COMMANDINFER_PROXY_URL"] == "https://proxy.invalid"

    task_env = batch.build_task_env(
        base_env,
        {
            "RUNPOD_API_KEY": "injected-rp",
            "HF_TOKEN": "injected-hf",
            "CUSTOM": "yes",
            "COMMANDINFER_API_KEY": "hijacked",
        },
    )
    assert "RUNPOD_API_KEY" not in task_env
    assert "HF_TOKEN" not in task_env
    assert task_env["CUSTOM"] == "yes"
    assert task_env["COMMANDINFER_API_KEY"] == "direct-key"
    assert task_env["COMMANDINFER_PROXY_URL"] == "https://proxy.invalid"


def test_registered_provider_secret_env_removed_without_extra_secret_envs(
    register_cleanup: Any,
) -> None:
    class RegisteredSecretProvider(_DummyProvider):
        name = "registered-secret-provider"
        capabilities = ProviderCapabilities(
            billing=False,
            managed_lifecycle=True,
            secret_env=("REGISTERED_SYNTHETIC_SECRET",),
        )

    register_cleanup("registered-secret-provider", RegisteredSecretProvider)
    assert "REGISTERED_SYNTHETIC_SECRET" in registered_secret_env_names()

    base_env = {"REGISTERED_SYNTHETIC_SECRET": "synthetic-registered", "KEEP_ME": "1"}
    exec_env = cli.build_exec_env(
        _minimal_config(),
        openai_base_url="https://example.invalid/v1",
        api_key="ci-key",
        base_env=base_env,
    )
    assert "REGISTERED_SYNTHETIC_SECRET" not in exec_env
    assert exec_env["KEEP_ME"] == "1"

    task_env = batch.build_task_env(
        base_env,
        {"REGISTERED_SYNTHETIC_SECRET": "task-registered", "KEEP_ME": "2"},
    )
    assert "REGISTERED_SYNTHETIC_SECRET" not in task_env
    assert task_env["KEEP_ME"] == "2"


def test_instance_secret_env_removed_only_when_passed() -> None:
    name = "INSTANCE_SYNTHETIC_SECRET"
    base_env = {name: "synthetic-instance", "KEEP_ME": "1"}

    exec_without = cli.build_exec_env(
        _minimal_config(),
        openai_base_url="https://example.invalid/v1",
        api_key="ci-key",
        base_env=base_env,
    )
    assert name in exec_without
    exec_with = cli.build_exec_env(
        _minimal_config(),
        openai_base_url="https://example.invalid/v1",
        api_key="ci-key",
        base_env=base_env,
        extra_secret_envs=(name,),
    )
    assert name not in exec_with
    assert exec_with["KEEP_ME"] == "1"

    task_with = batch.build_task_env(
        base_env,
        {name: "task-instance", "KEEP_ME": "2"},
        extra_secret_envs=[name],
    )
    assert name not in task_with
    assert task_with["KEEP_ME"] == "2"


def test_reserved_commandinfer_keys_are_never_stripped() -> None:
    names = child_secret_env_names(
        ["COMMANDINFER_API_KEY", "COMMANDINFER_PROXY_URL", "INSTANCE_SECRET"]
    )
    assert "COMMANDINFER_API_KEY" not in names
    assert "COMMANDINFER_PROXY_URL" not in names
    assert "INSTANCE_SECRET" in names

    base_env = {
        "COMMANDINFER_API_KEY": "direct-key",
        "COMMANDINFER_PROXY_URL": "https://proxy.invalid",
        "INSTANCE_SECRET": "synthetic-instance",
    }
    exec_env = cli.build_exec_env(
        _minimal_config(),
        openai_base_url="https://example.invalid/v1",
        api_key="direct-key",
        base_env=base_env,
        extra_secret_envs=("COMMANDINFER_API_KEY", "COMMANDINFER_PROXY_URL", "INSTANCE_SECRET"),
    )
    assert exec_env["COMMANDINFER_API_KEY"] == "direct-key"
    assert exec_env["COMMANDINFER_PROXY_URL"] == "https://proxy.invalid"
    assert "INSTANCE_SECRET" not in exec_env

    task_env = batch.build_task_env(
        base_env,
        {"COMMANDINFER_API_KEY": "hijacked", "INSTANCE_SECRET": "task-instance"},
        extra_secret_envs=("COMMANDINFER_API_KEY", "COMMANDINFER_PROXY_URL", "INSTANCE_SECRET"),
    )
    assert task_env["COMMANDINFER_API_KEY"] == "direct-key"
    assert task_env["COMMANDINFER_PROXY_URL"] == "https://proxy.invalid"
    assert "INSTANCE_SECRET" not in task_env


def test_builtin_secret_env_declarations_match_provider_classes() -> None:
    declared = builtin_secret_env_declarations()
    assert set(declared) == set(builtin_provider_names())
    for name in builtin_provider_names():
        provider_cls = registry.get_provider_class(name)
        assert declared[name] == tuple(provider_cls.capabilities.secret_env)
    assert "RUNPOD_API_KEY" in declared["runpod"]
    assert "HF_TOKEN" in declared["runpod"]


def test_registered_secret_env_names_does_not_import_or_instantiate_providers(
    register_cleanup: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class NoInstantiateProvider(ComputeProvider):
        name = "no-instantiate-provider"
        capabilities = ProviderCapabilities(
            billing=False,
            managed_lifecycle=True,
            secret_env=("NO_INSTANTIATE_SECRET",),
        )

        def __init__(self) -> None:
            raise AssertionError("provider must not be instantiated for secret collection")

        def provision(self, gpu_type, model_config, volume_id=None):
            raise AssertionError("must not provision")

        def wait_until_ready(self, instance_id, timeout=180):
            raise AssertionError("must not wait")

        def get_cost_estimate(self, instance_id):
            raise AssertionError("must not estimate")

        def terminate(self, instance_id):
            raise AssertionError("must not terminate")

    register_cleanup("no-instantiate-provider", NoInstantiateProvider)

    def _fail_import(name: str, package: str | None = None) -> Any:
        raise AssertionError(f"unexpected import of {name}")

    monkeypatch.setattr(registry.importlib, "import_module", _fail_import)
    names = registered_secret_env_names()
    assert "NO_INSTANTIATE_SECRET" in names
    assert child_secret_env_names(("EXTRA_SECRET",))[-1] == "EXTRA_SECRET"


def test_run_batch_pool_resolves_extra_secret_envs_once_for_all_tasks(tmp_path: Path) -> None:
    dumps = [tmp_path / f"child_{i}.json" for i in range(2)]
    tasks: list[batch.BatchTask] = []
    for i, dump in enumerate(dumps):
        script = (
            "import json, os; "
            f"open({str(dump)!r}, 'w').write(json.dumps({{"
            "'has_parent_secret': 'PARENT_INSTANCE_SECRET' in os.environ, "
            "'has_task_secret': 'TASK_DUPLICATE_SECRET' in os.environ, "
            "'keep': os.environ.get('KEEP_ME')\n"
            "}))"
        )
        tasks.append(
            batch.BatchTask(
                id=f"t{i}",
                cmd=[sys.executable, "-c", script],
                env={
                    "PARENT_INSTANCE_SECRET": "task-parent-secret",
                    "TASK_DUPLICATE_SECRET": "task-duplicate-secret",
                },
            )
        )
    base_env = {
        "PARENT_INSTANCE_SECRET": "parent-instance-secret",
        "TASK_DUPLICATE_SECRET": "parent-duplicate-secret",
        "KEEP_ME": "kept",
    }
    rc, summary = batch.run_batch_pool(
        tasks,
        base_exec_env=base_env,
        output_dir=tmp_path / "batch_out",
        concurrency=2,
        extra_secret_envs=(name for name in ("PARENT_INSTANCE_SECRET", "TASK_DUPLICATE_SECRET")),
    )
    assert rc == 0
    assert summary["succeeded"] == 2
    for dump in dumps:
        data = json.loads(dump.read_text(encoding="utf-8"))
        assert data == {
            "has_parent_secret": False,
            "has_task_secret": False,
            "keep": "kept",
        }


@pytest.fixture
def register_cleanup() -> Any:
    registered: list[str] = []

    def _register(name: str, provider_cls: Any) -> Any:
        register_provider(name, provider_cls)
        registered.append(name)
        return provider_cls

    yield _register
    for name in registered:
        unregister_provider(name)


class _SyntheticSecretProvider(_DummyProvider):
    name = "synthetic-secret-provider"
    capabilities = ProviderCapabilities(
        billing=False,
        managed_lifecycle=True,
        secret_env=("SYNTHETIC_CLASS_SECRET",),
    )


def _synthetic_provider_factory(**kwargs: Any) -> _SyntheticSecretProvider:
    return _SyntheticSecretProvider(
        billing=False,
        managed_lifecycle=True,
        secret_env=("SYNTHETIC_CLASS_SECRET",),
        instance_secret_env=("SYNTHETIC_INSTANCE_SECRET",),
    )


class _CapabilityDroppingSecretProvider(_DummyProvider):
    name = "capability-dropping-provider"
    capabilities = ProviderCapabilities(
        billing=False,
        managed_lifecycle=True,
        secret_env=("CAPABILITY_ONLY_SECRET",),
    )

    def __init__(self) -> None:
        super().__init__(
            billing=False,
            managed_lifecycle=True,
            secret_env=("CAPABILITY_ONLY_SECRET",),
            instance_secret_env=(),
        )

    def secret_env_names(self) -> tuple[str, ...]:
        return ("OVERRIDE_ONLY_SECRET",)


def _env_probe_script(dump: Path, names: tuple[str, ...]) -> str:
    return (
        "import json, os; "
        f"open({str(dump)!r}, 'w').write(json.dumps({{"
        f"'present': {{name: name in os.environ for name in {list(names)!r}}}, "
        "'keep': os.environ.get('SYNTHETIC_KEEP')\n"
        "}))"
    )


def test_cli_child_env_strips_synthetic_secrets_across_trials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    register_cleanup: Any,
) -> None:
    register_cleanup("synthetic-secret-provider", _SyntheticSecretProvider)
    secret_names = (
        "RUNPOD_API_KEY",
        "HF_TOKEN",
        "SYNTHETIC_CLASS_SECRET",
        "SYNTHETIC_INSTANCE_SECRET",
    )
    monkeypatch.setenv("RUNPOD_API_KEY", "synthetic-runpod-secret")
    monkeypatch.setenv("HF_TOKEN", "synthetic-hf-secret")
    monkeypatch.setenv("SYNTHETIC_CLASS_SECRET", "synthetic-class-secret")
    monkeypatch.setenv("SYNTHETIC_INSTANCE_SECRET", "synthetic-instance-secret")
    monkeypatch.setenv("SYNTHETIC_KEEP", "keep-parent")
    monkeypatch.delenv("VLLM_API_KEY", raising=False)

    for trial in range(3):
        dump = tmp_path / f"exec_{trial}.json"
        script = _env_probe_script(dump, secret_names)
        rc = cli.main(
            [
                "exec",
                "--provider",
                "synthetic-secret-provider",
                "--config",
                "qwen3.8-27b",
                "--",
                sys.executable,
                "-c",
                script,
            ],
            provider_factory=_synthetic_provider_factory,
        )
        assert rc == 0
        data = json.loads(dump.read_text(encoding="utf-8"))
        assert data["present"] == {name: False for name in secret_names}
        assert data["keep"] == "keep-parent"

    monkeypatch.setattr(batch, "fetch_vllm_metrics", lambda *a, **kw: None)
    monkeypatch.setattr(batch, "check_vllm_health", lambda *a, **kw: True)
    task_secrets = {name: f"synthetic-task-{name.lower()}-value" for name in secret_names}
    for trial in range(3):
        dumps = [tmp_path / f"batch_{trial}_{i}.json" for i in range(2)]
        tasks_lines = []
        for i, dump in enumerate(dumps):
            script = _env_probe_script(dump, secret_names)
            tasks_lines.append(
                json.dumps(
                    {
                        "id": f"t{i}",
                        "cmd": [sys.executable, "-c", script],
                        "env": {**task_secrets, "SYNTHETIC_KEEP": "keep-task"},
                    }
                )
            )
        tasks_file = tmp_path / f"tasks_{trial}.jsonl"
        tasks_file.write_text("\n".join(tasks_lines) + "\n", encoding="utf-8")
        rc = cli.main(
            [
                "batch",
                "--provider",
                "synthetic-secret-provider",
                "--tasks",
                str(tasks_file),
                "--output-dir",
                str(tmp_path / f"batch_out_{trial}"),
                "--concurrency",
                "2",
            ],
            provider_factory=_synthetic_provider_factory,
        )
        assert rc == 0
        for dump in dumps:
            data = json.loads(dump.read_text(encoding="utf-8"))
            assert data["present"] == {name: False for name in secret_names}
            assert data["keep"] == "keep-task"


def test_cli_combines_capability_and_overridden_instance_secret_names(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    names = ("CAPABILITY_ONLY_SECRET", "OVERRIDE_ONLY_SECRET")
    monkeypatch.setenv("CAPABILITY_ONLY_SECRET", "synthetic-capability-secret")
    monkeypatch.setenv("OVERRIDE_ONLY_SECRET", "synthetic-override-secret")
    monkeypatch.setenv("SYNTHETIC_KEEP", "keep")
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    dump = tmp_path / "combined.json"
    script = _env_probe_script(dump, names)
    rc = cli.main(
        [
            "exec",
            "--config",
            "qwen3.8-27b",
            "--",
            sys.executable,
            "-c",
            script,
        ],
        provider_factory=lambda **_: _CapabilityDroppingSecretProvider(),
    )
    assert rc == 0
    data = json.loads(dump.read_text(encoding="utf-8"))
    assert data["present"] == {name: False for name in names}
    assert data["keep"] == "keep"


def test_up_records_only_unstripped_instance_secrets_and_reuse_strips_them(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    register_cleanup: Any,
) -> None:
    register_cleanup("synthetic-secret-provider", _SyntheticSecretProvider)
    state_file = tmp_path / "instances.json"
    monkeypatch.setenv("SYNTHETIC_CLASS_SECRET", "synthetic-class-secret")
    monkeypatch.setenv("SYNTHETIC_INSTANCE_SECRET", "synthetic-instance-secret")
    monkeypatch.setenv("SYNTHETIC_KEEP", "keep")
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    rc_up = cli.main(
        [
            "--state-file",
            str(state_file),
            "up",
            "--provider",
            "synthetic-secret-provider",
            "--config",
            "qwen3.8-27b",
        ],
        provider_factory=_synthetic_provider_factory,
    )
    assert rc_up == 0
    state = cli.load_state(state_file)
    record = next(iter(state.values()))
    assert record["secret_env_names"] == ["SYNTHETIC_INSTANCE_SECRET"]
    assert "SYNTHETIC_CLASS_SECRET" not in record["secret_env_names"]
    assert "synthetic-instance-secret" not in json.dumps(record)

    names = ("SYNTHETIC_CLASS_SECRET", "SYNTHETIC_INSTANCE_SECRET")
    dump = tmp_path / "reuse_exec.json"
    script = _env_probe_script(dump, names)
    rc_exec = cli.main(
        [
            "--state-file",
            str(state_file),
            "exec",
            "--reuse",
            "--",
            sys.executable,
            "-c",
            script,
        ]
    )
    assert rc_exec == 0
    exec_data = json.loads(dump.read_text(encoding="utf-8"))
    assert exec_data["present"] == {name: False for name in names}
    assert exec_data["keep"] == "keep"

    monkeypatch.setattr(batch, "fetch_vllm_metrics", lambda *a, **kw: None)
    monkeypatch.setattr(batch, "check_vllm_health", lambda *a, **kw: True)
    batch_dump = tmp_path / "reuse_batch.json"
    batch_script = _env_probe_script(batch_dump, names)
    tasks_file = _write_tasks(
        tmp_path / "tasks.jsonl",
        [
            {
                "id": "t1",
                "cmd": [sys.executable, "-c", batch_script],
                "env": {
                    "SYNTHETIC_CLASS_SECRET": "task-class",
                    "SYNTHETIC_INSTANCE_SECRET": "task-instance",
                },
            }
        ],
    )
    rc_batch = cli.main(
        [
            "--state-file",
            str(state_file),
            "batch",
            "--reuse",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(tmp_path / "batch_out"),
        ]
    )
    assert rc_batch == 0
    batch_data = json.loads(batch_dump.read_text(encoding="utf-8"))
    assert batch_data["present"] == {name: False for name in names}


def test_up_record_shape_unchanged_when_no_extra_instance_secrets(
    tmp_path: Path,
) -> None:
    state_file = tmp_path / "instances.json"
    provider = _DummyProvider(
        billing=False,
        managed_lifecycle=True,
        secret_env=("RUNPOD_API_KEY", "HF_TOKEN"),
        instance_secret_env=(),
    )
    rc = cli.main(
        [
            "--state-file",
            str(state_file),
            "up",
            "--config",
            "qwen3.8-27b",
        ],
        provider_factory=lambda **_: provider,
    )
    assert rc == 0
    record = next(iter(cli.load_state(state_file).values()))
    assert "secret_env_names" not in record
    assert record["provider"] == "runpod"


@pytest.mark.parametrize(
    "raw_value",
    [
        ["SYNTHETIC_RECORDED_SECRET", 123, None, ""],
        "not-a-list",
        {"bad": 1},
        42,
    ],
)
def test_reuse_tolerates_invalid_record_secret_env_names(
    raw_value: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SYNTHETIC_RECORDED_SECRET", "synthetic-recorded-secret")
    monkeypatch.setattr(cli, "_run_child_process", lambda *a, **kw: 0)
    state_file = tmp_path / "instances.json"
    cli.save_state(
        state_file,
        {
            "pod_reuse_shape": {
                "instance_id": "pod_reuse_shape",
                "provider": "runpod",
                "openai_base_url": "https://pod_reuse_shape.invalid/v1",
                "api_key": "ci-safe-key",
                "model_config": "qwen3.8-27b",
                "hourly_cost_usd": 1.0,
                "secret_env_names": raw_value,
            }
        },
    )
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
    assert rc == 0


def test_cli_isolate_network_strips_instance_secret_and_keeps_proxy_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    register_cleanup: Any,
) -> None:
    register_cleanup("synthetic-secret-provider", _SyntheticSecretProvider)
    monkeypatch.setenv("SYNTHETIC_CLASS_SECRET", "synthetic-class-secret")
    monkeypatch.setenv("SYNTHETIC_INSTANCE_SECRET", "synthetic-instance-secret")
    monkeypatch.setenv("SYNTHETIC_KEEP", "keep")
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    monkeypatch.setattr(batch, "fetch_vllm_metrics", lambda *a, **kw: None)
    monkeypatch.setattr(batch, "check_vllm_health", lambda *a, **kw: True)

    def _fake_start_proxy(**_kwargs: Any) -> vllm_proxy.IsolatedProxyHandle:
        return vllm_proxy.IsolatedProxyHandle(
            network_name="ci-net-secret-test",
            container_name="ci-proxy-secret-test",
            proxy_alias="ci-vllm-proxy",
            proxy_url="http://ci-vllm-proxy:8080/v1",
        )

    def _fake_teardown_proxy(_handle: vllm_proxy.IsolatedProxyHandle) -> dict[str, Any]:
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

    monkeypatch.setattr(batch, "start_isolated_proxy", _fake_start_proxy)
    monkeypatch.setattr(batch, "teardown_isolated_proxy", _fake_teardown_proxy)
    monkeypatch.setattr(batch, "cleanup_batch_docker_containers", _fake_cleanup)

    dump = tmp_path / "isolated_env.json"
    names = (
        "SYNTHETIC_CLASS_SECRET",
        "SYNTHETIC_INSTANCE_SECRET",
    )
    script = (
        "import json, os; "
        f"open({str(dump)!r}, 'w').write(json.dumps({{"
        f"'present': {{name: name in os.environ for name in {list(names)!r}}}, "
        "'api_key': os.environ.get('COMMANDINFER_API_KEY'), "
        "'proxy_url': os.environ.get('COMMANDINFER_PROXY_URL'), "
        "'base_url': os.environ.get('COMMANDINFER_BASE_URL')\n"
        "}))"
    )
    tasks_file = _write_tasks(
        tmp_path / "iso_tasks.jsonl",
        [
            {
                "id": "iso_t1",
                "cmd": [sys.executable, "-c", script],
                "env": {
                    "SYNTHETIC_CLASS_SECRET": "task-class",
                    "SYNTHETIC_INSTANCE_SECRET": "task-instance",
                },
            }
        ],
    )
    rc = cli.main(
        [
            "batch",
            "--provider",
            "synthetic-secret-provider",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(tmp_path / "out_iso"),
            "--isolate-network",
            "--allow-local-upstream",
            "--concurrency",
            "1",
        ],
        provider_factory=_synthetic_provider_factory,
    )
    assert rc == 0
    data = json.loads(dump.read_text(encoding="utf-8"))
    assert data["present"] == {name: False for name in names}
    assert data["api_key"] == vllm_proxy.PROXY_PLACEHOLDER_API_KEY
    assert data["proxy_url"] == "http://ci-vllm-proxy:8080/v1"
    assert data["base_url"] == "http://ci-vllm-proxy:8080/v1"


def test_cli_exec_terminates_on_wait_interrupt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _WaitInterruptProvider()

    def _no_child(*_args: Any, **_kwargs: Any) -> int:
        raise AssertionError("child must not run when waiting is interrupted")

    monkeypatch.setattr(cli, "_run_child_process", _no_child)
    with pytest.raises(KeyboardInterrupt):
        cli.main(
            ["exec", "--config", "qwen3.8-27b", "--", sys.executable, "-c", "pass"],
            provider_factory=lambda **_: provider,
        )
    assert provider.backend.terminate_requests == 1
    assert provider.backend.destructive_operations == 1


def test_cli_exec_terminates_on_user_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _RecordingDummyProvider()

    def _user_exception(*_args: Any, **_kwargs: Any) -> int:
        raise RuntimeError("user code failed")

    monkeypatch.setattr(cli, "_run_child_process", _user_exception)
    with pytest.raises(RuntimeError, match="user code failed"):
        cli.main(
            ["exec", "--config", "qwen3.8-27b", "--", sys.executable, "-c", "pass"],
            provider_factory=lambda **_: provider,
        )
    assert provider.terminate_calls == 1
    assert provider.backend.destructive_operations == 1


def test_cli_exec_propagates_termination_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _RecordingDummyProvider()
    provider.backend.fail_terminate = True
    monkeypatch.setattr(cli, "_run_child_process", lambda *a, **kw: 0)
    with pytest.raises(TerminationError):
        cli.main(
            ["exec", "--config", "qwen3.8-27b", "--", sys.executable, "-c", "pass"],
            provider_factory=lambda **_: provider,
        )
    assert provider.terminate_calls == 1


@pytest.mark.parametrize("command", ["exec", "batch"])
def test_cli_post_launch_provider_config_error_is_not_remapped(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _RecordingDummyProvider()

    def _raise_config_error(*_args: Any, **_kwargs: Any) -> Any:
        raise ProviderConfigError("post-launch configuration failure")

    if command == "exec":
        monkeypatch.setattr(cli, "_run_child_process", _raise_config_error)
        argv = ["exec", "--config", "qwen3.8-27b", "--", sys.executable, "-c", "pass"]
    else:
        monkeypatch.setattr(batch, "run_batch_pool", _raise_config_error)
        tasks_file = _write_tasks(
            tmp_path / "tasks.jsonl",
            [{"id": "t1", "cmd": [sys.executable, "-c", "pass"]}],
        )
        argv = [
            "batch",
            "--config",
            "qwen3.8-27b",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(tmp_path / "out"),
        ]
    with pytest.raises(ProviderConfigError, match="post-launch configuration failure"):
        cli.main(argv, provider_factory=lambda **_: provider)
    assert provider.terminate_calls == 1
    assert provider.backend.destructive_operations == 1


def test_cli_unmanaged_provider_performs_zero_destructive_operations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _DummyProvider(billing=False, managed_lifecycle=False)
    monkeypatch.setattr(cli, "_run_child_process", lambda *a, **kw: 0)
    rc = cli.main(
        ["exec", "--config", "qwen3.8-27b", "--", sys.executable, "-c", "pass"],
        provider_factory=lambda **_: provider,
    )
    assert rc == 0
    assert provider.backend.terminate_requests == 0
    assert provider.backend.destructive_operations == 0


def test_managed_instance_terminates_on_wait_interrupt_and_user_exception() -> None:
    interrupting = _WaitInterruptProvider()
    with pytest.raises(KeyboardInterrupt):
        with interrupting.managed_instance("gpu", "qwen3.8-27b", timeout=5):
            pass
    assert interrupting.terminate_calls == 1
    assert interrupting.backend.destructive_operations == 1

    failing = _RecordingDummyProvider()
    with pytest.raises(RuntimeError, match="user failure"):
        with failing.managed_instance("gpu", "qwen3.8-27b", timeout=5):
            raise RuntimeError("user failure")
    assert failing.terminate_calls == 1
    assert failing.backend.destructive_operations == 1


_COMMAND_CONTRACT_SCRIPT = """
import json
import os
import sys
import time
from pathlib import Path

state_dir = Path(os.environ["COMMAND_CONTRACT_STATE_DIR"])
fail_marker = Path(os.environ["COMMAND_CONTRACT_FAIL_MARKER"])
log_path = Path(os.environ["COMMAND_CONTRACT_LOG"])


def log(record):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\\n")


command = sys.argv[1]
if command == "provision":
    instance_id = f"cmd-contract-{os.getpid()}-{int(time.monotonic_ns() % 1000000)}"
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / f"{instance_id}.json").write_text(
        json.dumps({"status": "running"}), encoding="utf-8"
    )
    log({"kind": "provision", "instance_id": instance_id})
    print(
        json.dumps(
            {
                "instance_id": instance_id,
                "endpoint_url": "https://contract.invalid/v1",
                "hourly_cost_usd": 1.5,
            }
        ),
        flush=True,
    )
elif command == "status":
    instance_id = sys.argv[2]
    log({"kind": "status", "instance_id": instance_id})
    state_path = state_dir / f"{instance_id}.json"
    if not state_path.exists():
        print(json.dumps({"status": "not_found"}), flush=True)
    else:
        print(
            json.dumps({"status": json.loads(state_path.read_text())["status"]}),
            flush=True,
        )
elif command == "terminate":
    instance_id = sys.argv[2]
    log({"kind": "terminate", "instance_id": instance_id})
    if fail_marker.exists():
        print("terminate failed", file=sys.stderr)
        sys.exit(1)
    state_path = state_dir / f"{instance_id}.json"
    if state_path.exists():
        data = json.loads(state_path.read_text())
        data["status"] = "terminated"
        state_path.write_text(json.dumps(data), encoding="utf-8")
        log({"kind": "destructive", "instance_id": instance_id})
    sys.exit(0)
else:
    sys.exit(2)
"""


class _CommandScenarioRunner:
    def __init__(self, tmp_path: Path, providers_dir: Path, script: Path) -> None:
        self.tmp_path = tmp_path
        self.providers_dir = providers_dir
        self.script = script
        self._counter = 0

    def __call__(self, scenario: str) -> contract.ScenarioHarness:
        self._counter += 1
        root = self.tmp_path / f"scenario-{self._counter}"
        root.mkdir()
        state_dir = root / "state"
        log_path = root / "calls.jsonl"
        fail_marker = root / "fail-terminate"
        if scenario == contract.SCENARIO_TERMINATE_FAILURE:
            fail_marker.write_text("fail", encoding="utf-8")
        name = f"contract-command-{self._counter}"
        definition = {
            "kind": "command",
            "provision": [sys.executable, str(self.script), "provision"],
            "status": [sys.executable, str(self.script), "status", "{instance_id}"],
            "terminate": [sys.executable, str(self.script), "terminate", "{instance_id}"],
            "timeout_seconds": {"provision": 5, "status": 5, "terminate": 5},
            "hourly_cost_usd": 1.5,
            "secret_env": ["COMMAND_CONTRACT_SECRET"],
            "env": {
                "COMMAND_CONTRACT_STATE_DIR": str(state_dir),
                "COMMAND_CONTRACT_LOG": str(log_path),
                "COMMAND_CONTRACT_FAIL_MARKER": str(fail_marker),
            },
        }
        (self.providers_dir / f"{name}.yaml").write_text(json.dumps(definition), encoding="utf-8")
        provider_cls = registry.get_provider_class(name)

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path != "/v1/models":
                raise AssertionError(f"Unexpected request: {request.url}")
            if scenario == contract.SCENARIO_WAIT_INTERRUPT:
                raise KeyboardInterrupt()
            if scenario == contract.SCENARIO_WAIT_TIMEOUT:
                return httpx.Response(503, text="starting")
            return httpx.Response(200, json={"data": [{"id": "contract-model"}]})

        client = httpx.Client(transport=httpx.MockTransport(handler))
        provider = provider_cls(
            http_client=client,
            max_runtime_seconds=None,
            terminate_on_exit=False,
            terminate_retry_delay_seconds=0,
            poll_interval=0.001,
        )

        def _count(kind: str) -> int:
            if not log_path.exists():
                return 0
            total = 0
            for line in log_path.read_text(encoding="utf-8").splitlines():
                if line.strip() and json.loads(line).get("kind") == kind:
                    total += 1
            return total

        return contract.ScenarioHarness(
            provider=provider,
            mock_terminate_calls=lambda: _count("terminate"),
            destructive_operations=lambda: _count("destructive"),
            cleanup=client.close,
        )


def test_provider_contract_passes_on_command_provider(tmp_path: Path) -> None:
    script = tmp_path / "contract_command.py"
    script.write_text(_COMMAND_CONTRACT_SCRIPT, encoding="utf-8")
    providers_dir = config_module.get_user_providers_dir()
    providers_dir.mkdir(parents=True, exist_ok=True)
    runner = _CommandScenarioRunner(tmp_path, providers_dir, script)
    contract.run_provider_contract(runner)


def _state_hooks(state_file: Path, instance_id_holder: list[str]) -> tuple[Any, Any]:
    def on_provisioned(instance: InstanceInfo) -> None:
        instance_id_holder.append(instance.instance_id)

        def _mutate(state: dict[str, dict[str, Any]]) -> None:
            state[instance.instance_id] = {
                "instance_id": instance.instance_id,
                "provider": "runpod",
            }

        cli.update_state(state_file, _mutate)

    def on_terminated(instance: InstanceInfo) -> None:
        def _mutate(state: dict[str, dict[str, Any]]) -> None:
            state.pop(instance.instance_id, None)

        cli.update_state(state_file, _mutate)

    return on_provisioned, on_terminated


def test_managed_instance_hooks_remove_record_when_termination_confirmed(
    tmp_path: Path,
) -> None:
    state_file = tmp_path / "instances.json"
    seen: list[str] = []
    on_provisioned, on_terminated = _state_hooks(state_file, seen)
    provider = _WaitInterruptProvider()
    with pytest.raises(KeyboardInterrupt):
        with provider.managed_instance(
            "gpu",
            "qwen3.8-27b",
            timeout=5,
            on_provisioned=on_provisioned,
            on_terminated=on_terminated,
        ):
            pass
    assert seen
    assert cli.load_state(state_file) == {}
    assert provider.terminate_calls == 1
    assert provider.backend.destructive_operations == 1


def test_managed_instance_hooks_keep_record_when_termination_unconfirmed(
    tmp_path: Path,
) -> None:
    state_file = tmp_path / "instances.json"
    seen: list[str] = []
    on_provisioned, on_terminated = _state_hooks(state_file, seen)
    provider = _WaitInterruptProvider()
    provider.backend.fail_terminate = True
    with pytest.raises(TerminationError):
        with provider.managed_instance(
            "gpu",
            "qwen3.8-27b",
            timeout=5,
            on_provisioned=on_provisioned,
            on_terminated=on_terminated,
        ):
            pass
    assert seen
    state = cli.load_state(state_file)
    assert seen[0] in state
    assert provider.terminate_calls == 1
    assert provider.backend.destructive_operations == 0


def test_managed_instance_skips_termination_for_skip_marked_hook_error() -> None:
    class _CollisionError(RuntimeError):
        skip_termination = True

    provider = _RecordingDummyProvider()
    terminated: list[InstanceInfo] = []

    def on_provisioned(_instance: InstanceInfo) -> None:
        raise _CollisionError("collision")

    with pytest.raises(_CollisionError):
        with provider.managed_instance(
            "gpu",
            "qwen3.8-27b",
            timeout=5,
            on_provisioned=on_provisioned,
            on_terminated=lambda instance: terminated.append(instance),
        ):
            pass
    assert provider.terminate_calls == 0
    assert provider.backend.destructive_operations == 0
    assert terminated == []
