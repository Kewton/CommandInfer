"""Shared contract checks for every compute provider.

The helpers run without pytest so the module ships in the wheel and a provider
implementation can verify itself outside the test suite. A caller supplies a
``scenario_runner(scenario_name)`` that builds a provider together with its mock
backend, runs the named scenario, and returns a :class:`ContractObservation`.
The checker itself never invokes mock transports or the network.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from commandinfer.providers.base import (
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


class ProviderContractViolation(AssertionError):
    """Raised when an implementation breaks the shared provider contract."""


@dataclass(frozen=True)
class ContractObservation:
    """Provider plus mock observations returned for one contract scenario.

    ``provider_terminate_calls`` counts calls to the provider's own
    ``terminate`` method; ``mock_terminate_calls`` counts termination requests
    that reached the mock backend. ``destructive_operations`` counts destructive
    operations (terminate/delete/stop) performed against the mock backend.
    ``error`` is the exception observed by the scenario runner, if any.
    """

    provider: object
    provider_terminate_calls: int = 0
    mock_terminate_calls: int = 0
    destructive_operations: int = 0
    error: BaseException | None = None
    cost_estimates: tuple[float, ...] = ()
    env_snapshots: Mapping[str, Mapping[str, str]] = field(default_factory=dict)


ScenarioRunner = Callable[[str], ContractObservation]


def _provider_label(provider: object) -> str:
    name = getattr(provider, "name", None)
    if isinstance(name, str) and name:
        return name
    return type(provider).__name__


def _require_capabilities(provider: object, scenario: str) -> ProviderCapabilities:
    capabilities = getattr(provider, "capabilities", None)
    if not isinstance(capabilities, ProviderCapabilities):
        raise ProviderContractViolation(
            f"{_provider_label(provider)} ({scenario}): provider does not declare ProviderCapabilities."
        )
    try:
        validate_provider_capabilities(capabilities, provider_name=_provider_label(provider))
    except ProviderConfigError as exc:
        raise ProviderContractViolation(f"{scenario}: {exc}") from exc
    return capabilities


def _require_error(
    scenario: str,
    observation: ContractObservation,
    expected: type[BaseException],
) -> BaseException:
    if not isinstance(observation.error, expected):
        raise ProviderContractViolation(
            f"{scenario}: expected {expected.__name__} to propagate, got "
            f"{type(observation.error).__name__ if observation.error is not None else 'no error'}."
        )
    return observation.error


def _require_termination(
    scenario: str,
    observation: ContractObservation,
    capabilities: ProviderCapabilities,
) -> None:
    if capabilities.managed_lifecycle:
        if observation.provider_terminate_calls != 1:
            raise ProviderContractViolation(
                f"{scenario}: managed lifecycle must call terminate exactly once, got "
                f"{observation.provider_terminate_calls}."
            )
        if observation.mock_terminate_calls != 1:
            raise ProviderContractViolation(
                f"{scenario}: mock backend must receive exactly one termination, got "
                f"{observation.mock_terminate_calls}."
            )
        if observation.destructive_operations != 1:
            raise ProviderContractViolation(
                f"{scenario}: managed lifecycle must perform exactly one destructive operation, got "
                f"{observation.destructive_operations}."
            )
        return
    if observation.provider_terminate_calls != 0:
        raise ProviderContractViolation(
            f"{scenario}: unmanaged provider must not call terminate, got "
            f"{observation.provider_terminate_calls}."
        )
    if observation.mock_terminate_calls != 0:
        raise ProviderContractViolation(
            f"{scenario}: unmanaged provider must not send termination, got "
            f"{observation.mock_terminate_calls}."
        )
    if observation.destructive_operations != 0:
        raise ProviderContractViolation(
            f"{scenario}: unmanaged provider must perform zero destructive operations, got "
            f"{observation.destructive_operations}."
        )


def _check_cost_estimate(
    observation: ContractObservation,
    capabilities: ProviderCapabilities,
) -> None:
    scenario = SCENARIO_COST_ESTIMATE
    if observation.error is not None:
        raise ProviderContractViolation(
            f"{scenario}: cost estimate raised {type(observation.error).__name__}: "
            f"{observation.error}"
        )
    estimates = tuple(float(value) for value in observation.cost_estimates)
    if len(estimates) < 2:
        raise ProviderContractViolation(
            f"{scenario}: scenario must record at least two cost estimates, got {len(estimates)}."
        )
    if capabilities.billing:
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


def _check_secret_env(
    observation: ContractObservation,
    capabilities: ProviderCapabilities,
) -> None:
    scenario = SCENARIO_SECRET_ENV
    declared: list[str] = [str(name) for name in capabilities.secret_env if name]
    names_fn = getattr(observation.provider, "secret_env_names", None)
    if callable(names_fn):
        instance_names = tuple(names_fn())
        declared.extend(str(name) for name in instance_names if name)
    snapshots = observation.env_snapshots
    for snapshot_name in SECRET_ENV_SNAPSHOT_NAMES:
        if snapshot_name not in snapshots:
            raise ProviderContractViolation(f"{scenario}: missing {snapshot_name} snapshot.")
    for snapshot_name, env in snapshots.items():
        for secret_name in declared:
            if secret_name in env:
                raise ProviderContractViolation(
                    f"{scenario}: secret environment variable {secret_name} leaked into "
                    f"{snapshot_name}."
                )


def _check_scenario(scenario: str, observation: ContractObservation) -> None:
    capabilities = _require_capabilities(observation.provider, scenario)
    if scenario == SCENARIO_BODY_EXCEPTION:
        _require_error(scenario, observation, RuntimeError)
        _require_termination(scenario, observation, capabilities)
    elif scenario == SCENARIO_BODY_KEYBOARD_INTERRUPT:
        _require_error(scenario, observation, KeyboardInterrupt)
        _require_termination(scenario, observation, capabilities)
    elif scenario == SCENARIO_WAIT_INTERRUPT:
        _require_error(scenario, observation, KeyboardInterrupt)
        _require_termination(scenario, observation, capabilities)
    elif scenario == SCENARIO_WAIT_TIMEOUT:
        _require_error(scenario, observation, ProviderError)
        _require_termination(scenario, observation, capabilities)
    elif scenario == SCENARIO_TERMINATE_IDEMPOTENT:
        if observation.error is not None:
            raise ProviderContractViolation(
                f"{scenario}: second terminate raised {type(observation.error).__name__}: "
                f"{observation.error}"
            )
        if observation.provider_terminate_calls != 2:
            raise ProviderContractViolation(
                f"{scenario}: terminate must be called twice, got "
                f"{observation.provider_terminate_calls}."
            )
        if not capabilities.managed_lifecycle and (
            observation.mock_terminate_calls != 0 or observation.destructive_operations != 0
        ):
            raise ProviderContractViolation(
                f"{scenario}: unmanaged provider terminate must be a safe no-op, got "
                f"{observation.mock_terminate_calls} mock termination(s) and "
                f"{observation.destructive_operations} destructive operation(s)."
            )
        if capabilities.managed_lifecycle and observation.mock_terminate_calls < 1:
            raise ProviderContractViolation(
                f"{scenario}: mock backend must observe at least one termination, got "
                f"{observation.mock_terminate_calls}."
            )
    elif scenario == SCENARIO_TERMINATE_FAILURE:
        if capabilities.managed_lifecycle:
            if not isinstance(observation.error, ProviderError):
                raise ProviderContractViolation(
                    f"{scenario}: termination failure must propagate ProviderError, got "
                    f"{type(observation.error).__name__ if observation.error is not None else 'no error'}."
                )
            if observation.provider_terminate_calls != 1:
                raise ProviderContractViolation(
                    f"{scenario}: managed lifecycle must attempt terminate once, got "
                    f"{observation.provider_terminate_calls}."
                )
        else:
            if observation.error is not None:
                raise ProviderContractViolation(
                    f"{scenario}: unmanaged provider must not raise on exit, got "
                    f"{type(observation.error).__name__}: {observation.error}"
                )
            _require_termination(scenario, observation, capabilities)
    elif scenario == SCENARIO_COST_ESTIMATE:
        _check_cost_estimate(observation, capabilities)
    elif scenario == SCENARIO_SECRET_ENV:
        _check_secret_env(observation, capabilities)
    else:
        raise ValueError(f"Unknown provider contract scenario: {scenario!r}")


def run_provider_contract(
    scenario_runner: ScenarioRunner,
    *,
    scenarios: tuple[str, ...] | list[str] | None = None,
) -> None:
    """Run the shared provider contract against ``scenario_runner``.

    Each failure is reported as :class:`ProviderContractViolation`, an
    ``AssertionError`` subclass; the session verifies the named scenario.
    """
    selected = DEFAULT_SCENARIOS if scenarios is None else tuple(scenarios)
    for scenario in selected:
        observation = scenario_runner(scenario)
        _check_scenario(scenario, observation)
