"""Shared contract checks for every compute provider.

The helpers run without pytest so the module ships in the wheel and a provider
implementation can verify itself outside the test suite.

A caller supplies ``scenario_runner(scenario_name)`` returning a
:class:`ScenarioHarness`: a configured provider (wired to an offline mock
backend) plus callables reading the mock's actual termination request count and
destructive operation count, and an optional cleanup callback. The contract
executes every scenario itself: it enters ``managed_instance``, raises inside
the body, injects wait interruption/timeout, counts calls to
``provider.terminate``, calls ``terminate`` twice, takes repeated cost
estimates, and runs the real ``build_exec_env``/``build_task_env`` with
synthetic secrets from both the parent environment and task settings.

Caller preparation per scenario:

- ``body_exception`` / ``body_keyboard_interrupt``: provider wired to a mock
  whose provision and readiness succeed; the contract raises inside the
  ``managed_instance`` body.
- ``wait_interrupt`` / ``wait_timeout``: same ready provider; the contract
  replaces ``wait_until_ready`` with KeyboardInterrupt /
  ``HealthCheckTimeoutError``.
- ``terminate_idempotent``: provider+mock where provisioning and termination
  work; the contract provisions and calls ``terminate`` twice.
- ``terminate_failure``: mock must reject termination and record the request,
  so ``provider.terminate`` raises a ProviderError.
- ``cost_estimate``: mock must let provisioning and ``get_cost_estimate``
  succeed repeatedly; non-billing providers return zero.
- ``secret_env``: provider must declare its class/instance secret names; the
  contract synthesizes secrets for them plus RUNPOD_API_KEY/HF_TOKEN, runs the
  real env builders, and checks they do not remain.
- ``cleanup`` (optional) runs after each scenario, even on failure.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from commandinfer.providers.base import (
    HealthCheckTimeoutError,
    ProviderCapabilities,
    ProviderConfigError,
    ProviderError,
    validate_provider_capabilities,
)

SCENARIO_BODY_EXCEPTION = "body_exception"
SCENARIO_BODY_KEYBOARD_INTERRUPT = "body_keyboard_interrupt"
SCENARIO_WAIT_INTERRUPT = "wait_interrupt"
SCENARIO_WAIT_TIMEOUT = "wait_timeout"
SCENARIO_TERMINATE_IDEMPOTENT = "terminate_idempotent"
SCENARIO_TERMINATE_FAILURE = "terminate_failure"
SCENARIO_COST_ESTIMATE = "cost_estimate"
SCENARIO_SECRET_ENV = "secret_env"

DEFAULT_SCENARIOS: tuple[str, ...] = (
    SCENARIO_BODY_EXCEPTION,
    SCENARIO_BODY_KEYBOARD_INTERRUPT,
    SCENARIO_WAIT_INTERRUPT,
    SCENARIO_WAIT_TIMEOUT,
    SCENARIO_TERMINATE_IDEMPOTENT,
    SCENARIO_TERMINATE_FAILURE,
    SCENARIO_COST_ESTIMATE,
    SCENARIO_SECRET_ENV,
)

SECRET_ENV_SNAPSHOT_NAMES: tuple[str, ...] = ("build_exec_env", "build_task_env")
MANAGEMENT_SECRET_ENV_NAMES: tuple[str, ...] = ("RUNPOD_API_KEY", "HF_TOKEN")
CONTRACT_GPU_TYPE = "NVIDIA L40S"
CONTRACT_MODEL_CONFIG = "qwen3.8-27b"
CONTRACT_TIMEOUT_SECONDS = 5
CONTRACT_KEEP_ENV_NAME = "CONTRACT_KEEP_ME"
CONTRACT_KEEP_PARENT_VALUE = "contract-parent-keep"
CONTRACT_KEEP_TASK_VALUE = "contract-task-keep"


class ProviderContractViolation(AssertionError):
    """Raised when an implementation breaks the shared provider contract."""


@dataclass(frozen=True)
class ScenarioHarness:
    """Configured provider plus mock observation readers for one scenario.

    ``mock_terminate_calls`` returns how many termination requests reached the
    mock backend; ``destructive_operations`` returns how many destructive
    operations (terminate/delete/stop) the mock actually performed. ``cleanup``
    is optional and called after the scenario finishes or fails.
    """

    provider: object
    mock_terminate_calls: Callable[[], int]
    destructive_operations: Callable[[], int]
    cleanup: Callable[[], None] | None = None


ScenarioRunner = Callable[[str], ScenarioHarness]


@dataclass(frozen=True)
class _ScenarioResult:
    provider: object
    capabilities: ProviderCapabilities
    provider_terminate_calls: int = 0
    mock_terminate_calls: int = 0
    destructive_operations: int = 0
    error: BaseException | None = None
    cost_estimates: tuple[Any, ...] = ()
    secret_env_names: tuple[str, ...] = ()
    env_snapshots: Mapping[str, Mapping[str, str]] = field(default_factory=dict)


def _provider_label(provider: object) -> str:
    name = getattr(provider, "name", None)
    if isinstance(name, str) and name:
        return name
    return type(provider).__name__


def _require_capabilities(provider: object, scenario: str) -> ProviderCapabilities:
    try:
        capabilities = getattr(provider, "capabilities")
    except Exception as exc:
        raise ProviderContractViolation(
            f"{_provider_label(provider)} ({scenario}): capabilities could not be read: {exc}"
        ) from exc
    try:
        validate_provider_capabilities(capabilities, provider_name=_provider_label(provider))
    except ProviderConfigError as exc:
        raise ProviderContractViolation(f"{scenario}: {exc}") from exc
    assert isinstance(capabilities, ProviderCapabilities)
    return capabilities


@contextmanager
def _count_terminate_calls(provider: object):
    state = {"count": 0}
    original = getattr(provider, "terminate")
    provider_dict = getattr(provider, "__dict__", {})
    had_instance_attr = "terminate" in provider_dict
    previous_instance_attr = provider_dict.get("terminate")

    def counted(*args: Any, **kwargs: Any) -> Any:
        state["count"] += 1
        return original(*args, **kwargs)

    setattr(provider, "terminate", counted)
    try:
        yield state
    finally:
        if had_instance_attr:
            setattr(provider, "terminate", previous_instance_attr)
        else:
            try:
                delattr(provider, "terminate")
            except AttributeError:
                pass


@contextmanager
def _override_wait(provider: object, error: BaseException | None):
    if error is None:
        yield
        return
    provider_dict = getattr(provider, "__dict__", {})
    had_instance_attr = "wait_until_ready" in provider_dict
    previous_instance_attr = provider_dict.get("wait_until_ready")

    def failing_wait(instance_id: str, timeout: int = 180) -> str:
        raise error

    setattr(provider, "wait_until_ready", failing_wait)
    try:
        yield
    finally:
        if had_instance_attr:
            setattr(provider, "wait_until_ready", previous_instance_attr)
        else:
            try:
                delattr(provider, "wait_until_ready")
            except AttributeError:
                pass


def _mock_counts(harness: ScenarioHarness) -> tuple[int, int]:
    return int(harness.mock_terminate_calls()), int(harness.destructive_operations())


def _secret_names_from_value(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,) if value else ()
    try:
        items = list(value)
    except TypeError:
        return ()
    return tuple(name for name in items if isinstance(name, str) and name)


def _declared_secret_env_names(
    provider: object,
    capabilities: ProviderCapabilities,
) -> tuple[str, ...]:
    names: list[str] = list(MANAGEMENT_SECRET_ENV_NAMES)
    names.extend(_secret_names_from_value(capabilities.secret_env))
    names_fn = getattr(provider, "secret_env_names", None)
    if callable(names_fn):
        names.extend(_secret_names_from_value(names_fn()))
    return tuple(dict.fromkeys(names))


def _execute_secret_env(
    provider: object,
    capabilities: ProviderCapabilities,
) -> tuple[BaseException | None, tuple[str, ...], dict[str, dict[str, str]]]:
    from commandinfer import batch, cli

    error: BaseException | None = None
    declared: tuple[str, ...] = ()
    snapshots: dict[str, dict[str, str]] = {}
    try:
        declared = _declared_secret_env_names(provider, capabilities)
        parent_env: dict[str, str] = {
            CONTRACT_KEEP_ENV_NAME: CONTRACT_KEEP_PARENT_VALUE,
            **{
                name: f"contract-parent-secret-{index}-{name}"
                for index, name in enumerate(declared)
            },
        }
        task_env: dict[str, str] = {
            CONTRACT_KEEP_ENV_NAME: CONTRACT_KEEP_TASK_VALUE,
            **{name: f"contract-task-secret-{index}-{name}" for index, name in enumerate(declared)},
        }
        config = {
            "model": {"id": CONTRACT_MODEL_CONFIG},
            "vllm": {"max_model_len": 32768},
        }
        exec_env = cli.build_exec_env(
            config,
            openai_base_url="https://contract.invalid/v1",
            api_key="ci-contract-key",
            base_env=parent_env,
            extra_secret_envs=declared,
        )
        batch_env = batch.build_task_env(
            parent_env,
            task_env,
            extra_secret_envs=declared,
        )
        snapshots = {"build_exec_env": exec_env, "build_task_env": batch_env}
    except BaseException as exc:
        error = exc
    return error, declared, snapshots


def _execute_scenario(
    scenario: str,
    harness: ScenarioHarness,
    capabilities: ProviderCapabilities,
) -> _ScenarioResult:
    provider = harness.provider
    error: BaseException | None = None
    cost_estimates: tuple[Any, ...] = ()
    secret_names: tuple[str, ...] = ()
    env_snapshots: dict[str, dict[str, str]] = {}
    provider_terminate_calls = 0

    if scenario in (
        SCENARIO_BODY_EXCEPTION,
        SCENARIO_BODY_KEYBOARD_INTERRUPT,
        SCENARIO_WAIT_INTERRUPT,
        SCENARIO_WAIT_TIMEOUT,
        SCENARIO_TERMINATE_FAILURE,
    ):
        wait_error: BaseException | None = None
        if scenario == SCENARIO_WAIT_INTERRUPT:
            wait_error = KeyboardInterrupt()
        elif scenario == SCENARIO_WAIT_TIMEOUT:
            wait_error = HealthCheckTimeoutError("contract wait timeout")
        with _override_wait(provider, wait_error):
            with _count_terminate_calls(provider) as counter:
                try:
                    with provider.managed_instance(  # type: ignore[attr-defined]
                        CONTRACT_GPU_TYPE,
                        CONTRACT_MODEL_CONFIG,
                        timeout=CONTRACT_TIMEOUT_SECONDS,
                    ):
                        if scenario == SCENARIO_BODY_EXCEPTION:
                            raise RuntimeError("contract body exception")
                        if scenario == SCENARIO_BODY_KEYBOARD_INTERRUPT:
                            raise KeyboardInterrupt()
                except BaseException as exc:
                    error = exc
                provider_terminate_calls = int(counter["count"])
    elif scenario == SCENARIO_TERMINATE_IDEMPOTENT:
        try:
            instance = provider.provision(  # type: ignore[attr-defined]
                CONTRACT_GPU_TYPE,
                CONTRACT_MODEL_CONFIG,
            )
            with _count_terminate_calls(provider) as counter:
                try:
                    provider.terminate(instance.instance_id)  # type: ignore[attr-defined]
                    provider.terminate(instance.instance_id)  # type: ignore[attr-defined]
                except BaseException as exc:
                    error = exc
                provider_terminate_calls = int(counter["count"])
        except BaseException as exc:
            error = exc
    elif scenario == SCENARIO_COST_ESTIMATE:
        try:
            instance = provider.provision(  # type: ignore[attr-defined]
                CONTRACT_GPU_TYPE,
                CONTRACT_MODEL_CONFIG,
            )
            estimates = []
            for _ in range(3):
                estimates.append(
                    provider.get_cost_estimate(instance.instance_id)  # type: ignore[attr-defined]
                )
            cost_estimates = tuple(estimates)
        except BaseException as exc:
            error = exc
    elif scenario == SCENARIO_SECRET_ENV:
        error, secret_names, env_snapshots = _execute_secret_env(provider, capabilities)
    else:
        raise ValueError(f"Unknown provider contract scenario: {scenario!r}")

    mock_terminate_calls, destructive_operations = _mock_counts(harness)
    return _ScenarioResult(
        provider=provider,
        capabilities=capabilities,
        provider_terminate_calls=provider_terminate_calls,
        mock_terminate_calls=mock_terminate_calls,
        destructive_operations=destructive_operations,
        error=error,
        cost_estimates=cost_estimates,
        secret_env_names=secret_names,
        env_snapshots=env_snapshots,
    )


def _require_error(
    scenario: str,
    result: _ScenarioResult,
    expected: type[BaseException],
) -> None:
    if not isinstance(result.error, expected):
        actual = type(result.error).__name__ if result.error is not None else "no error"
        raise ProviderContractViolation(
            f"{scenario}: expected {expected.__name__} to propagate, got {actual}."
        )


def _require_termination(scenario: str, result: _ScenarioResult) -> None:
    if result.capabilities.managed_lifecycle:
        if result.provider_terminate_calls != 1:
            raise ProviderContractViolation(
                f"{scenario}: managed lifecycle must call terminate exactly once, got "
                f"{result.provider_terminate_calls}."
            )
        if result.mock_terminate_calls != 1:
            raise ProviderContractViolation(
                f"{scenario}: mock backend must receive exactly one termination, got "
                f"{result.mock_terminate_calls}."
            )
        if result.destructive_operations != 1:
            raise ProviderContractViolation(
                f"{scenario}: managed lifecycle must perform exactly one destructive operation, got "
                f"{result.destructive_operations}."
            )
        return
    if result.provider_terminate_calls != 0:
        raise ProviderContractViolation(
            f"{scenario}: unmanaged provider must not call terminate, got "
            f"{result.provider_terminate_calls}."
        )
    if result.mock_terminate_calls != 0:
        raise ProviderContractViolation(
            f"{scenario}: unmanaged provider must not send termination, got "
            f"{result.mock_terminate_calls}."
        )
    if result.destructive_operations != 0:
        raise ProviderContractViolation(
            f"{scenario}: unmanaged provider must perform zero destructive operations, got "
            f"{result.destructive_operations}."
        )


def _check_cost_estimate(scenario: str, result: _ScenarioResult) -> None:
    if result.error is not None:
        raise ProviderContractViolation(
            f"{scenario}: cost estimate raised {type(result.error).__name__}: {result.error}"
        )
    estimates: list[float] = []
    for raw in result.cost_estimates:
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ProviderContractViolation(
                f"{scenario}: cost estimate must be numeric, got {raw!r}."
            )
        value = float(raw)
        if not math.isfinite(value):
            raise ProviderContractViolation(
                f"{scenario}: cost estimate must be finite, got {value!r}."
            )
        estimates.append(value)
    if len(estimates) < 2:
        raise ProviderContractViolation(
            f"{scenario}: contract must record at least two cost estimates, got {len(estimates)}."
        )
    if result.capabilities.billing:
        if any(value < 0 for value in estimates):
            raise ProviderContractViolation(
                f"{scenario}: billing cost estimates must be non-negative, got {estimates!r}."
            )
        for earlier, later in zip(estimates, estimates[1:]):
            if later < earlier:
                raise ProviderContractViolation(
                    f"{scenario}: billing cost estimate decreased from {earlier} to {later}."
                )
    elif any(value != 0 for value in estimates):
        raise ProviderContractViolation(
            f"{scenario}: non-billing provider must estimate zero cost, got {estimates!r}."
        )


def _check_secret_env(scenario: str, result: _ScenarioResult) -> None:
    if result.error is not None:
        raise ProviderContractViolation(
            f"{scenario}: secret env check raised {type(result.error).__name__}: {result.error}"
        )
    for snapshot_name in SECRET_ENV_SNAPSHOT_NAMES:
        if snapshot_name not in result.env_snapshots:
            raise ProviderContractViolation(f"{scenario}: missing {snapshot_name} snapshot.")
    exec_env = result.env_snapshots["build_exec_env"]
    task_env = result.env_snapshots["build_task_env"]
    if exec_env.get(CONTRACT_KEEP_ENV_NAME) != CONTRACT_KEEP_PARENT_VALUE:
        raise ProviderContractViolation(
            f"{scenario}: build_exec_env dropped the non-secret sentinel variable."
        )
    if task_env.get(CONTRACT_KEEP_ENV_NAME) != CONTRACT_KEEP_TASK_VALUE:
        raise ProviderContractViolation(
            f"{scenario}: build_task_env dropped or overwrote the task sentinel variable."
        )
    for snapshot_name, env in result.env_snapshots.items():
        for secret_name in result.secret_env_names:
            if secret_name in env:
                raise ProviderContractViolation(
                    f"{scenario}: secret environment variable {secret_name} leaked into "
                    f"{snapshot_name}."
                )


def _check_scenario(scenario: str, result: _ScenarioResult) -> None:
    if scenario == SCENARIO_BODY_EXCEPTION:
        _require_error(scenario, result, RuntimeError)
        _require_termination(scenario, result)
    elif scenario == SCENARIO_BODY_KEYBOARD_INTERRUPT:
        _require_error(scenario, result, KeyboardInterrupt)
        _require_termination(scenario, result)
    elif scenario == SCENARIO_WAIT_INTERRUPT:
        _require_error(scenario, result, KeyboardInterrupt)
        _require_termination(scenario, result)
    elif scenario == SCENARIO_WAIT_TIMEOUT:
        _require_error(scenario, result, ProviderError)
        _require_termination(scenario, result)
    elif scenario == SCENARIO_TERMINATE_IDEMPOTENT:
        if result.error is not None:
            raise ProviderContractViolation(
                f"{scenario}: second terminate raised {type(result.error).__name__}: {result.error}"
            )
        if result.provider_terminate_calls != 2:
            raise ProviderContractViolation(
                f"{scenario}: terminate must be called twice, got "
                f"{result.provider_terminate_calls}."
            )
        if not result.capabilities.managed_lifecycle and (
            result.mock_terminate_calls != 0 or result.destructive_operations != 0
        ):
            raise ProviderContractViolation(
                f"{scenario}: unmanaged provider terminate must be a safe no-op, got "
                f"{result.mock_terminate_calls} mock termination(s) and "
                f"{result.destructive_operations} destructive operation(s)."
            )
        if result.capabilities.managed_lifecycle and result.mock_terminate_calls < 1:
            raise ProviderContractViolation(
                f"{scenario}: mock backend must observe at least one termination, got "
                f"{result.mock_terminate_calls}."
            )
    elif scenario == SCENARIO_TERMINATE_FAILURE:
        if result.capabilities.managed_lifecycle:
            if not isinstance(result.error, ProviderError):
                actual = type(result.error).__name__ if result.error is not None else "no error"
                raise ProviderContractViolation(
                    f"{scenario}: termination failure must propagate ProviderError, got {actual}."
                )
            if result.provider_terminate_calls != 1:
                raise ProviderContractViolation(
                    f"{scenario}: managed lifecycle must attempt terminate once, got "
                    f"{result.provider_terminate_calls}."
                )
            if result.mock_terminate_calls < 1:
                raise ProviderContractViolation(
                    f"{scenario}: mock backend must receive at least one termination request, got "
                    f"{result.mock_terminate_calls}."
                )
        else:
            if result.error is not None:
                raise ProviderContractViolation(
                    f"{scenario}: unmanaged provider must not raise on exit, got "
                    f"{type(result.error).__name__}: {result.error}"
                )
            _require_termination(scenario, result)
    elif scenario == SCENARIO_COST_ESTIMATE:
        _check_cost_estimate(scenario, result)
    elif scenario == SCENARIO_SECRET_ENV:
        _check_secret_env(scenario, result)
    else:
        raise ValueError(f"Unknown provider contract scenario: {scenario!r}")


def run_provider_contract(
    scenario_runner: ScenarioRunner,
    *,
    scenarios: tuple[str, ...] | list[str] | None = None,
) -> None:
    """Run the shared provider contract against ``scenario_runner``.

    Each failure is reported as :class:`ProviderContractViolation`, an
    ``AssertionError`` subclass naming the failing scenario. See the module
    docstring for what the caller prepares for each scenario.
    """
    selected = DEFAULT_SCENARIOS if scenarios is None else tuple(scenarios)
    for scenario in selected:
        harness = scenario_runner(scenario)
        try:
            capabilities = _require_capabilities(harness.provider, scenario)
            result = _execute_scenario(scenario, harness, capabilities)
        finally:
            if harness.cleanup is not None:
                harness.cleanup()
        _check_scenario(scenario, result)
