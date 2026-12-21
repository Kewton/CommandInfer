"""Shared provider contract checks, breaking dummies, and CLI secret-env tests."""

from __future__ import annotations

import ast
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest

from commandinfer import batch, cli
from commandinfer.providers import contract, registry
from commandinfer.providers.base import (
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

REPO_ROOT = Path(__file__).resolve().parent.parent


def _minimal_config() -> dict[str, Any]:
    return {
        "model": {"id": "qwen3.8-27b", "served_model_name": "qwen3.8-27b"},
        "vllm": {"max_model_len": 32768},
    }


class _DummyBackend:
    def __init__(self, *, fail_terminate: bool = False) -> None:
        self.fail_terminate = fail_terminate
        self.terminate_requests = 0
        self.destructive_operations = 0

    def create(self, instance_id: str) -> None:
        return None

    def terminate(self, instance_id: str) -> None:
        self.terminate_requests += 1
        if self.fail_terminate:
            raise TerminationError(f"termination failed for {instance_id}")
        self.destructive_operations += 1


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
        wait_error: BaseException | None = None,
        provider_remote_delete: bool = True,
        raising_second_terminate: bool = False,
        cost_mode: str = "good",
    ) -> None:
        self.capabilities = ProviderCapabilities(
            billing=billing,
            managed_lifecycle=managed_lifecycle,
            secret_env=secret_env,
        )
        self.backend = backend or _DummyBackend()
        self.instance_secret_env = tuple(instance_secret_env)
        self.wait_error = wait_error
        self.provider_remote_delete = provider_remote_delete
        self.raising_second_terminate = raising_second_terminate
        self.cost_mode = cost_mode
        self.provider_terminate_calls = 0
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
        self.backend.create(instance_id)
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
        if self.wait_error is not None:
            raise self.wait_error
        return f"https://{instance_id}.invalid"

    def get_cost_estimate(self, instance_id: str) -> float:
        if self.cost_mode == "decreasing":
            if self._elapsed >= 1.0:
                self._elapsed -= 1.0
            else:
                self._elapsed = 2.0
            return self._elapsed
        if self.cost_mode == "nonzero_when_free":
            return 1.25
        if not self.capabilities.billing:
            return 0.0
        self._elapsed += 1.0
        return round(self._elapsed * 1.5, 6)

    def terminate(self, instance_id: str) -> None:
        self.provider_terminate_calls += 1
        if self.raising_second_terminate and self.provider_terminate_calls >= 2:
            raise TerminationError("second terminate failed")
        if self.provider_remote_delete and self.capabilities.managed_lifecycle:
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


class _DummyScenarioRunner:
    def __init__(self, provider_factory: Any, *, leak_secret_envs: bool = False) -> None:
        self.provider_factory = provider_factory
        self.leak_secret_envs = leak_secret_envs

    def _observation(
        self,
        provider: _DummyProvider,
        *,
        error: BaseException | None = None,
        cost_estimates: tuple[float, ...] = (),
        env_snapshots: dict[str, dict[str, str]] | None = None,
    ) -> contract.ContractObservation:
        backend = provider.backend
        return contract.ContractObservation(
            provider=provider,
            provider_terminate_calls=provider.provider_terminate_calls,
            mock_terminate_calls=backend.terminate_requests,
            destructive_operations=backend.destructive_operations,
            error=error,
            cost_estimates=cost_estimates,
            env_snapshots=env_snapshots or {},
        )

    def __call__(self, scenario: str) -> contract.ContractObservation:
        provider = self.provider_factory()
        if scenario == contract.SCENARIO_BODY_EXCEPTION:
            error: BaseException | None = None
            try:
                with provider.managed_instance("gpu", "qwen3.8-27b", timeout=5):
                    raise RuntimeError("contract boom")
            except ProviderConfigError as exc:
                error = exc
            except RuntimeError as exc:
                error = exc
            return self._observation(provider, error=error)

        if scenario == contract.SCENARIO_BODY_KEYBOARD_INTERRUPT:
            error = None
            try:
                with provider.managed_instance("gpu", "qwen3.8-27b", timeout=5):
                    raise KeyboardInterrupt()
            except ProviderConfigError as exc:
                error = exc
            except KeyboardInterrupt as exc:
                error = exc
            return self._observation(provider, error=error)

        if scenario == contract.SCENARIO_WAIT_INTERRUPT:
            provider.wait_error = KeyboardInterrupt()
            error = None
            try:
                with provider.managed_instance("gpu", "qwen3.8-27b", timeout=5):
                    pass
            except ProviderConfigError as exc:
                error = exc
            except KeyboardInterrupt as exc:
                error = exc
            return self._observation(provider, error=error)

        if scenario == contract.SCENARIO_WAIT_TIMEOUT:
            provider.wait_error = HealthCheckTimeoutError("wait timed out")
            error = None
            try:
                with provider.managed_instance("gpu", "qwen3.8-27b", timeout=1):
                    pass
            except ProviderConfigError as exc:
                error = exc
            except ProviderError as exc:
                error = exc
            return self._observation(provider, error=error)

        if scenario == contract.SCENARIO_TERMINATE_IDEMPOTENT:
            instance = provider.provision("gpu", "qwen3.8-27b")
            error = None
            try:
                provider.terminate(instance.instance_id)
                provider.terminate(instance.instance_id)
            except Exception as exc:
                error = exc
            return self._observation(provider, error=error)

        if scenario == contract.SCENARIO_TERMINATE_FAILURE:
            provider.backend.fail_terminate = True
            error = None
            try:
                with provider.managed_instance("gpu", "qwen3.8-27b", timeout=5):
                    pass
            except ProviderConfigError as exc:
                error = exc
            except ProviderError as exc:
                error = exc
            return self._observation(provider, error=error)

        if scenario == contract.SCENARIO_COST_ESTIMATE:
            instance = provider.provision("gpu", "qwen3.8-27b")
            error = None
            estimates: tuple[float, ...] = ()
            try:
                estimates = tuple(
                    float(provider.get_cost_estimate(instance.instance_id)) for _ in range(3)
                )
            except Exception as exc:
                error = exc
            return self._observation(provider, error=error, cost_estimates=estimates)

        if scenario == contract.SCENARIO_SECRET_ENV:
            secret_names = tuple(
                dict.fromkeys(
                    [
                        "RUNPOD_API_KEY",
                        "HF_TOKEN",
                        *provider.capabilities.secret_env,
                        *provider.secret_env_names(),
                    ]
                )
            )
            synthetic = {name: f"synthetic-{name.lower()}-value" for name in secret_names}
            base_env = {"KEEP_ME": "kept", **synthetic}
            extra = () if self.leak_secret_envs else provider.secret_env_names()
            exec_env = cli.build_exec_env(
                _minimal_config(),
                openai_base_url="https://dummy.invalid/v1",
                api_key="ci-contract-key",
                base_env=base_env,
                extra_secret_envs=extra,
            )
            task_env = batch.build_task_env(
                base_env,
                {**synthetic, "KEEP_ME": "from-task"},
                extra_secret_envs=extra,
            )
            return self._observation(
                provider,
                env_snapshots={"build_exec_env": exec_env, "build_task_env": task_env},
            )

        raise AssertionError(f"unexpected scenario: {scenario}")


class _RunPodMock:
    def __init__(self, *, health: str = "ready", fail_terminate: bool = False) -> None:
        self.health = health
        self.fail_terminate = fail_terminate
        self.mock_terminate_calls = 0
        self.destructive_operations = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.runpod.io":
            body = json.loads(request.content.decode("utf-8"))
            query = body["query"]
            if "podFindAndDeployOnDemand" in query:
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
                return httpx.Response(200, json={"data": {"podTerminate": None}})
            raise AssertionError(f"Unexpected GraphQL query: {query}")

        if request.url.host == "rest.runpod.io":
            self.mock_terminate_calls += 1
            if self.fail_terminate:
                return httpx.Response(400, text="bad request")
            self.destructive_operations += 1
            return httpx.Response(204)

        if request.url.path == "/v1/models":
            if self.health == "interrupt":
                raise KeyboardInterrupt()
            if self.health == "timeout":
                return httpx.Response(503, text="starting")
            return httpx.Response(200, json={"data": []})

        raise AssertionError(f"Unexpected request: {request.method} {request.url}")


class _CountingRunPodProvider(RunPodProvider):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.provider_terminate_calls = 0

    def terminate(self, instance_id: str) -> None:
        self.provider_terminate_calls += 1
        return super().terminate(instance_id)


class _RunPodScenarioRunner:
    def _make_provider(
        self,
        mock: _RunPodMock,
        *,
        poll_interval: float = 0.001,
    ) -> _CountingRunPodProvider:
        client = httpx.Client(transport=httpx.MockTransport(mock.handler))
        return _CountingRunPodProvider(
            api_key="test-key",
            poll_interval=poll_interval,
            max_runtime_seconds=None,
            terminate_on_exit=False,
            http_client=client,
            max_graphql_retries=0,
            retry_backoff_cap_seconds=0.0,
            rest_terminate_attempts=1,
            rest_retry_backoff_seconds=0.0,
        )

    def _observation(
        self,
        provider: _CountingRunPodProvider,
        mock: _RunPodMock,
        *,
        error: BaseException | None = None,
        cost_estimates: tuple[float, ...] = (),
        env_snapshots: dict[str, dict[str, str]] | None = None,
    ) -> contract.ContractObservation:
        return contract.ContractObservation(
            provider=provider,
            provider_terminate_calls=provider.provider_terminate_calls,
            mock_terminate_calls=mock.mock_terminate_calls,
            destructive_operations=mock.destructive_operations,
            error=error,
            cost_estimates=cost_estimates,
            env_snapshots=env_snapshots or {},
        )

    def __call__(self, scenario: str) -> contract.ContractObservation:
        if scenario == contract.SCENARIO_BODY_EXCEPTION:
            mock = _RunPodMock()
            provider = self._make_provider(mock)
            error: BaseException | None = None
            try:
                with provider.managed_instance("L40S", "qwen3.8-27b", timeout=5):
                    raise RuntimeError("contract boom")
            except RuntimeError as exc:
                error = exc
            return self._observation(provider, mock, error=error)

        if scenario == contract.SCENARIO_BODY_KEYBOARD_INTERRUPT:
            mock = _RunPodMock()
            provider = self._make_provider(mock)
            error = None
            try:
                with provider.managed_instance("L40S", "qwen3.8-27b", timeout=5):
                    raise KeyboardInterrupt()
            except KeyboardInterrupt as exc:
                error = exc
            return self._observation(provider, mock, error=error)

        if scenario == contract.SCENARIO_WAIT_INTERRUPT:
            mock = _RunPodMock(health="interrupt")
            provider = self._make_provider(mock)
            error = None
            try:
                with provider.managed_instance("L40S", "qwen3.8-27b", timeout=5):
                    pass
            except KeyboardInterrupt as exc:
                error = exc
            return self._observation(provider, mock, error=error)

        if scenario == contract.SCENARIO_WAIT_TIMEOUT:
            mock = _RunPodMock(health="timeout")
            provider = self._make_provider(mock)
            error = None
            try:
                with provider.managed_instance("L40S", "qwen3.8-27b", timeout=0.01):
                    pass
            except ProviderError as exc:
                error = exc
            return self._observation(provider, mock, error=error)

        if scenario == contract.SCENARIO_TERMINATE_IDEMPOTENT:
            mock = _RunPodMock()
            provider = self._make_provider(mock)
            instance = provider.provision("L40S", "qwen3.8-27b")
            error = None
            try:
                provider.terminate(instance.instance_id)
                provider.terminate(instance.instance_id)
            except Exception as exc:
                error = exc
            return self._observation(provider, mock, error=error)

        if scenario == contract.SCENARIO_TERMINATE_FAILURE:
            mock = _RunPodMock(fail_terminate=True)
            provider = self._make_provider(mock)
            error = None
            try:
                with provider.managed_instance("L40S", "qwen3.8-27b", timeout=5):
                    pass
            except ProviderError as exc:
                error = exc
            return self._observation(provider, mock, error=error)

        if scenario == contract.SCENARIO_COST_ESTIMATE:
            mock = _RunPodMock()
            provider = self._make_provider(mock)
            instance = provider.provision("L40S", "qwen3.8-27b")
            estimates = tuple(
                float(provider.get_cost_estimate(instance.instance_id)) for _ in range(3)
            )
            return self._observation(provider, mock, cost_estimates=estimates)

        if scenario == contract.SCENARIO_SECRET_ENV:
            mock = _RunPodMock()
            provider = self._make_provider(mock)
            secret_names = tuple(
                dict.fromkeys(
                    [
                        "RUNPOD_API_KEY",
                        "HF_TOKEN",
                        *provider.capabilities.secret_env,
                        *provider.secret_env_names(),
                    ]
                )
            )
            synthetic = {name: f"synthetic-{name.lower()}-value" for name in secret_names}
            base_env = {"KEEP_ME": "kept", **synthetic}
            extra = provider.secret_env_names()
            exec_env = cli.build_exec_env(
                _minimal_config(),
                openai_base_url="https://dummy.invalid/v1",
                api_key="ci-contract-key",
                base_env=base_env,
                extra_secret_envs=extra,
            )
            task_env = batch.build_task_env(
                base_env,
                {**synthetic, "KEEP_ME": "from-task"},
                extra_secret_envs=extra,
            )
            return self._observation(
                provider,
                mock,
                env_snapshots={"build_exec_env": exec_env, "build_task_env": task_env},
            )

        raise AssertionError(f"unexpected scenario: {scenario}")


def test_provider_contract_passes_on_runpod() -> None:
    contract.run_provider_contract(_RunPodScenarioRunner())


@pytest.mark.parametrize(
    "billing,managed_lifecycle",
    [(True, True), (False, True), (False, False)],
)
def test_provider_contract_passes_on_canonical_dummy_providers(
    billing: bool,
    managed_lifecycle: bool,
) -> None:
    runner = _DummyScenarioRunner(
        lambda: _DummyProvider(
            billing=billing,
            managed_lifecycle=managed_lifecycle,
        )
    )
    contract.run_provider_contract(runner)


def test_provider_contract_rejects_billing_without_managed_lifecycle() -> None:
    runner = _DummyScenarioRunner(lambda: _DummyProvider(billing=True, managed_lifecycle=False))
    with pytest.raises(contract.ProviderContractViolation, match="managed_lifecycle"):
        contract.run_provider_contract(runner)


def test_provider_contract_rejects_provider_that_never_terminates() -> None:
    runner = _DummyScenarioRunner(lambda: _NeverTerminateProvider())
    with pytest.raises(contract.ProviderContractViolation, match="body_exception"):
        contract.run_provider_contract(runner, scenarios=[contract.SCENARIO_BODY_EXCEPTION])


def test_provider_contract_counts_both_provider_and_mock_terminations() -> None:
    runner = _DummyScenarioRunner(lambda: _DummyProvider(provider_remote_delete=False))
    with pytest.raises(contract.ProviderContractViolation, match="mock backend"):
        contract.run_provider_contract(runner, scenarios=[contract.SCENARIO_BODY_EXCEPTION])


def test_provider_contract_rejects_wait_timeout_without_termination() -> None:
    runner = _DummyScenarioRunner(lambda: _WaitTimeoutNoTerminateProvider())
    with pytest.raises(contract.ProviderContractViolation, match="wait_timeout"):
        contract.run_provider_contract(runner, scenarios=[contract.SCENARIO_WAIT_TIMEOUT])


def test_provider_contract_rejects_non_idempotent_terminate() -> None:
    runner = _DummyScenarioRunner(lambda: _DummyProvider(raising_second_terminate=True))
    with pytest.raises(contract.ProviderContractViolation, match="terminate_idempotent"):
        contract.run_provider_contract(runner, scenarios=[contract.SCENARIO_TERMINATE_IDEMPOTENT])


def test_provider_contract_rejects_decreasing_cost_when_billing() -> None:
    runner = _DummyScenarioRunner(lambda: _DummyProvider(cost_mode="decreasing"))
    with pytest.raises(contract.ProviderContractViolation, match="cost_estimate"):
        contract.run_provider_contract(runner, scenarios=[contract.SCENARIO_COST_ESTIMATE])


def test_provider_contract_rejects_nonzero_cost_without_billing() -> None:
    runner = _DummyScenarioRunner(
        lambda: _DummyProvider(billing=False, cost_mode="nonzero_when_free")
    )
    with pytest.raises(contract.ProviderContractViolation, match="zero cost"):
        contract.run_provider_contract(runner, scenarios=[contract.SCENARIO_COST_ESTIMATE])


def test_provider_contract_rejects_swallowed_termination_failure() -> None:
    runner = _DummyScenarioRunner(lambda: _SwallowTerminateProvider())
    with pytest.raises(contract.ProviderContractViolation, match="terminate_failure"):
        contract.run_provider_contract(runner, scenarios=[contract.SCENARIO_TERMINATE_FAILURE])


def test_provider_contract_rejects_leaked_instance_secret_env() -> None:
    runner = _DummyScenarioRunner(
        lambda: _DummyProvider(secret_env=()),
        leak_secret_envs=True,
    )
    with pytest.raises(contract.ProviderContractViolation, match="DUMMY_INSTANCE_SECRET"):
        contract.run_provider_contract(runner, scenarios=[contract.SCENARIO_SECRET_ENV])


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


def test_register_provider_rejects_billing_without_managed_lifecycle() -> None:
    class InvalidProvider(ComputeProvider):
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

    with pytest.raises(ProviderConfigError, match="managed_lifecycle"):
        register_provider("invalid-billing-provider", InvalidProvider)
    assert "invalid-billing-provider" not in registry.available_providers()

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


def test_cli_rejects_inference_key_equal_to_management_credential_before_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret = "synthetic-management-secret-value"
    monkeypatch.setenv("RUNPOD_API_KEY", secret)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    created: list[dict[str, Any]] = []

    def _no_provider(**kwargs: Any) -> Any:
        created.append(kwargs)
        raise AssertionError("provider must not be created")

    tasks_file = tmp_path / "tasks.jsonl"
    tasks_file.write_text(
        json.dumps({"id": "t1", "cmd": [sys.executable, "-c", "pass"]}) + "\n",
        encoding="utf-8",
    )
    cases = [
        (["exec", "--vllm-api-key", secret, "--", sys.executable, "-c", "pass"], "exec"),
        (["up", "--vllm-api-key", secret], "up"),
        (
            [
                "batch",
                "--vllm-api-key",
                secret,
                "--tasks",
                str(tasks_file),
                "--output-dir",
                str(tmp_path / "out"),
            ],
            "batch",
        ),
    ]
    for argv, command in cases:
        rc = cli.main(argv, provider_factory=_no_provider)
        assert rc == 2
        err = capsys.readouterr().err
        assert command in err
        assert "RUNPOD_API_KEY" in err
        assert secret not in err
    assert created == []

    other_secret = "synthetic-hf-secret-value"
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    monkeypatch.setenv("HF_TOKEN", other_secret)
    monkeypatch.setenv("VLLM_API_KEY", other_secret)
    rc_env = cli.main(["up", "--config", "qwen3.8-27b"], provider_factory=_no_provider)
    assert rc_env == 2
    err_env = capsys.readouterr().err
    assert "HF_TOKEN" in err_env
    assert other_secret not in err_env
    assert created == []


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


def _synthetic_provider_factory(**_kwargs: Any) -> _SyntheticSecretProvider:
    return _SyntheticSecretProvider(
        billing=False,
        managed_lifecycle=True,
        secret_env=("SYNTHETIC_CLASS_SECRET",),
        instance_secret_env=("SYNTHETIC_INSTANCE_SECRET",),
    )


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
            task_entry = {
                "id": f"t{i}",
                "cmd": [sys.executable, "-c", script],
                "env": {**task_secrets, "SYNTHETIC_KEEP": "keep-task"},
            }
            tasks_lines.append(json.dumps(task_entry))
        tasks_file = tmp_path / f"tasks_{trial}.jsonl"
        tasks_file.write_text("\n".join(tasks_lines) + "\n", encoding="utf-8")
        out_dir = tmp_path / f"batch_out_{trial}"
        rc = cli.main(
            [
                "batch",
                "--provider",
                "synthetic-secret-provider",
                "--tasks",
                str(tasks_file),
                "--output-dir",
                str(out_dir),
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


def test_managed_instance_terminates_on_wait_interrupt_and_user_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    interrupting = _DummyProvider(wait_error=KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        with interrupting.managed_instance("gpu", "qwen3.8-27b", timeout=5):
            pass
    assert interrupting.provider_terminate_calls == 1
    assert interrupting.backend.destructive_operations == 1

    failing = _DummyProvider()
    with pytest.raises(RuntimeError, match="user failure"):
        with failing.managed_instance("gpu", "qwen3.8-27b", timeout=5):
            raise RuntimeError("user failure")
    assert failing.provider_terminate_calls == 1
    assert failing.backend.destructive_operations == 1

    cli_provider = _DummyProvider()
    monkeypatch.setattr(cli, "_run_child_process", lambda *a, **kw: 0)
    with pytest.raises(TerminationError):
        with cli_provider.managed_instance("gpu", "qwen3.8-27b", timeout=5):
            raise TerminationError("expected terminate failure")


def test_cli_managed_lifecycle_bounds_and_failure_propagation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    interrupting_provider = _DummyProvider(wait_error=KeyboardInterrupt())

    def _no_child(*_args: Any, **_kwargs: Any) -> int:
        raise AssertionError("child must not run when waiting is interrupted")

    monkeypatch.setattr(cli, "_run_child_process", _no_child)
    with pytest.raises(KeyboardInterrupt):
        cli.main(
            ["exec", "--config", "qwen3.8-27b", "--", sys.executable, "-c", "pass"],
            provider_factory=lambda **_: interrupting_provider,
        )
    assert interrupting_provider.provider_terminate_calls == 1
    assert interrupting_provider.backend.destructive_operations == 1

    user_exception_provider = _DummyProvider()

    def _user_exception(*_args: Any, **_kwargs: Any) -> int:
        raise RuntimeError("user code failed")

    monkeypatch.setattr(cli, "_run_child_process", _user_exception)
    with pytest.raises(RuntimeError, match="user code failed"):
        cli.main(
            ["exec", "--config", "qwen3.8-27b", "--", sys.executable, "-c", "pass"],
            provider_factory=lambda **_: user_exception_provider,
        )
    assert user_exception_provider.provider_terminate_calls == 1
    assert user_exception_provider.backend.destructive_operations == 1

    terminate_failure_provider = _DummyProvider()
    terminate_failure_provider.backend.fail_terminate = True
    monkeypatch.setattr(cli, "_run_child_process", lambda *a, **kw: 0)
    with pytest.raises(TerminationError):
        cli.main(
            ["exec", "--config", "qwen3.8-27b", "--", sys.executable, "-c", "pass"],
            provider_factory=lambda **_: terminate_failure_provider,
        )
    assert terminate_failure_provider.provider_terminate_calls == 1

    unmanaged_provider = _DummyProvider(billing=False, managed_lifecycle=False)
    monkeypatch.setattr(cli, "_run_child_process", lambda *a, **kw: 0)
    rc = cli.main(
        ["exec", "--config", "qwen3.8-27b", "--", sys.executable, "-c", "pass"],
        provider_factory=lambda **_: unmanaged_provider,
    )
    assert rc == 0
    assert unmanaged_provider.provider_terminate_calls == 0
    assert unmanaged_provider.backend.terminate_requests == 0
    assert unmanaged_provider.backend.destructive_operations == 0
