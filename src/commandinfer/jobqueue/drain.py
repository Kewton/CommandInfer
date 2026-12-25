"""Control loop for ``commandinfer queue drain`` (Phase 1b)."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from commandinfer.contracts.agent_result import AgentResult, AttemptDecision, decide_attempt
from commandinfer.jobqueue.lock import QueueLock, QueuePaths
from commandinfer.jobqueue.policy import (
    Destination,
    DestinationPolicyDecision,
    DestinationRegistry,
    authorize_destination,
    evaluate_job_policy,
    kev_enabled_from_env,
    load_destination_registry,
    verify_connection_target,
)
from commandinfer.jobqueue.store import (
    JobRecord,
    PolicyViolationError,
    SqliteQueueStore,
    utc_now,
)
from commandinfer.providers.base import (
    ProviderCapabilities,
    ProviderConfigError,
    ProviderError,
)
from commandinfer.providers.endpoint import validate_endpoint_url
from commandinfer.providers.registry import (
    is_command_provider_class,
    provider_reference_is_python,
    resolve_provider,
)
from commandinfer.runners import (
    AttemptOutcome,
    AttemptRequest,
    JobRunner,
    RunnerUnavailableError,
    default_runner_registry,
)


class DrainError(RuntimeError):
    """Base error for the drain control loop."""

    exit_code = 1


class DrainConfigError(DrainError):
    """Invalid provider, runner, destination or configuration (exit 2)."""

    exit_code = 2


class DrainExecutionError(DrainError):
    """A drain step failed while executing (exit 1)."""

    exit_code = 1


@dataclass(frozen=True)
class DrainOutcome:
    """Result of one ``queue drain`` invocation."""

    exit_code: int
    processed: int = 0
    failed: int = 0
    claimed: int = 0
    drain_id: int | None = None
    no_candidates: bool = False


def resolve_drain_provider(provider_name: str | None) -> tuple[str, Any]:
    """Resolve a provider for ``queue drain`` without loading Python provider code.

    Phase 1 accepts the built-in ``endpoint`` provider and injected mock providers
    that declare ``billing=False`` and ``managed_lifecycle=False``.  Python,
    command, runpod, omitted and other providers are rejected with exit 2.
    """
    if not isinstance(provider_name, str) or not provider_name.strip():
        raise DrainConfigError(
            "--provider is required for queue drain; Phase 1 accepts endpoint or an "
            "injected mock with billing=false and managed_lifecycle=false"
        )
    raw = provider_name.strip()
    try:
        provider_key, entry = resolve_provider(raw)
    except (ProviderError, ValueError) as exc:
        raise DrainConfigError(str(exc)) from None
    if provider_reference_is_python(entry):
        raise DrainConfigError(
            f"provider {raw!r} is a Python provider; Phase 1 queue drain does not "
            "load user Python provider code"
        )
    if is_command_provider_class(entry):
        raise DrainConfigError(
            f"provider {raw!r} is a command provider; Phase 1 queue drain accepts only "
            "endpoint or an injected mock"
        )
    if provider_key == "endpoint":
        return provider_key, entry
    capabilities = getattr(entry, "capabilities", None)
    if (
        not isinstance(capabilities, ProviderCapabilities)
        or capabilities.billing is not False
        or capabilities.managed_lifecycle is not False
    ):
        raise DrainConfigError(
            f"provider {raw!r} is not supported by Phase 1 queue drain; only endpoint "
            "or an injected mock with billing=false and managed_lifecycle=false is allowed"
        )
    return provider_key, entry


def _resolve_runner(
    target_mode: str,
    runner_factory: Callable[[str], Any] | None,
    *,
    extra_secret_envs: Iterable[str],
) -> JobRunner:
    if runner_factory is None:
        try:
            runner = default_runner_registry(extra_secret_envs=extra_secret_envs).resolve(
                target_mode
            )
        except RunnerUnavailableError:
            raise
    else:
        try:
            runner = runner_factory(target_mode)
        except RunnerUnavailableError:
            raise
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            raise RunnerUnavailableError(
                f"runner_factory failed for target_mode {target_mode!r}: {exc}"
            ) from exc
        if runner is None:
            raise RunnerUnavailableError(
                f"runner_factory returned no runner for target_mode {target_mode!r}"
            )
        if not isinstance(runner, JobRunner):
            raise RunnerUnavailableError("runner_factory did not return a JobRunner")
    if not runner.is_available():
        raise RunnerUnavailableError(
            f"no runnable execution backend is connected for target_mode {target_mode!r}"
        )
    if target_mode not in getattr(runner, "target_modes", frozenset()):
        raise RunnerUnavailableError(
            f"runner {getattr(runner, 'runner_name', '?')!r} does not support "
            f"target_mode {target_mode!r}"
        )
    return runner


def preflight_runners(
    store: SqliteQueueStore,
    runner_factory: Callable[[str], Any] | None,
    *,
    extra_secret_envs: Iterable[str] = (),
) -> dict[str, JobRunner]:
    """Resolve and verify runners before the drain lock or any claim."""
    modes: set[str] = set()
    for job in store.list_jobs():
        if job.status in ("queued", "retry_pending") and job.attempt_count < job.max_attempts:
            modes.add(job.target_mode)
    if not modes:
        modes.add("repo")
    secrets = tuple(extra_secret_envs)
    runners: dict[str, JobRunner] = {}
    for mode in sorted(modes):
        runners[mode] = _resolve_runner(mode, runner_factory, extra_secret_envs=secrets)
    return runners


def _deny() -> tuple[bool, tuple[str, ...]]:
    return False, ()


def _destination_matches(
    destination: Destination,
    *,
    endpoint_url: str,
    port: int,
    kev_enabled: bool,
) -> bool:
    check = verify_connection_target(
        destination,
        url=endpoint_url,
        port=port,
        kev_enabled=kev_enabled,
    )
    return bool(check.allowed)


def _explicit_destination_error(
    registry: DestinationRegistry,
    destination_id: str | None,
    *,
    endpoint_url: str,
    port: int,
    kev_enabled: bool,
) -> str | None:
    if destination_id is None:
        return None
    destination = registry.get(destination_id)
    if destination is None:
        return f"destination {destination_id!r} is not registered in destinations.yaml"
    if destination.kind != "inference":
        return f"destination {destination_id!r} is not an inference destination"
    if not _destination_matches(
        destination, endpoint_url=endpoint_url, port=port, kev_enabled=kev_enabled
    ):
        return f"destination {destination_id!r} does not match --endpoint-url"
    return None


def build_policy_checker(
    registry: DestinationRegistry,
    *,
    destination_id: str | None,
    endpoint_url: str,
    port: int,
    kev_enabled: bool,
) -> Callable[[JobRecord], tuple[bool, tuple[str, ...]]]:
    """Bind policy evaluation, destination authorization and URL verification."""

    def policy_checker(job: JobRecord) -> tuple[bool, tuple[str, ...]]:
        decision: DestinationPolicyDecision = evaluate_job_policy(
            data_policy=job.data_policy,
            approved_destination_ids=job.approved_destination_ids_json,
            destination_policy_version=job.destination_policy_version,
            registry=registry,
            kev_enabled=kev_enabled,
        )
        if not decision.allowed:
            return _deny()
        chosen: Destination | None = None
        if destination_id is not None:
            try:
                candidate = authorize_destination(
                    decision,
                    destination_id,
                    kind="inference",
                    kev_enabled=kev_enabled,
                )
            except PolicyViolationError:
                return _deny()
            if not _destination_matches(
                candidate, endpoint_url=endpoint_url, port=port, kev_enabled=kev_enabled
            ):
                return _deny()
            chosen = candidate
        else:
            for candidate in decision.destinations:
                if candidate.id not in decision.destination_ids or candidate.kind != "inference":
                    continue
                try:
                    authorized = authorize_destination(
                        decision,
                        candidate.id,
                        kind="inference",
                        kev_enabled=kev_enabled,
                    )
                except PolicyViolationError:
                    continue
                if _destination_matches(
                    authorized,
                    endpoint_url=endpoint_url,
                    port=port,
                    kev_enabled=kev_enabled,
                ):
                    chosen = authorized
                    break
        if chosen is None:
            return _deny()
        return True, (chosen.id,)

    return policy_checker


def _attempt_status(result: AgentResult, decision: AttemptDecision) -> str:
    measured = result.measured
    if measured.interrupted:
        return "interrupted"
    if measured.deadline_exceeded:
        return "timed_out"
    if decision.status == "verified_ready":
        return "succeeded"
    if decision.status == "review_ready":
        if (
            measured.exit_code == 0
            and measured.security_passed
            and measured.patch_extracted
            and not (measured.verify_executed is True and measured.verify_passed is False)
        ):
            return "succeeded"
        return "failed"
    return "failed"


def _prepare_provider(provider: Any) -> Any:
    provision = getattr(provider, "provision", None)
    if callable(provision):
        try:
            instance = provision("endpoint", "")
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            raise DrainExecutionError(f"provider preparation failed: {exc}") from exc
        instance_id = getattr(instance, "instance_id", "endpoint")
    else:
        instance = None
        instance_id = "endpoint"
    wait_until_ready = getattr(provider, "wait_until_ready", None)
    if callable(wait_until_ready):
        try:
            wait_until_ready(instance_id, timeout=180)
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            raise DrainExecutionError(f"provider readiness check failed: {exc}") from exc
    return instance


def run_drain(
    *,
    paths: QueuePaths,
    store: SqliteQueueStore,
    provider_key: str,
    provider_name: str,
    build_provider: Callable[[], Any],
    runner_factory: Callable[[str], Any] | None = None,
    destination_id: str | None = None,
    endpoint_url: str | None = None,
    reconcile_policy: str = "requeue",
    reconcile_terminate_orphans: bool = False,
    concurrency: int | None = None,
    docker_concurrency: int | None = None,
    isolate_network: bool = True,
    proxy_image: str | None = None,
    extra_secret_envs: Iterable[str] = (),
    kev_enabled: bool | None = None,
) -> DrainOutcome:
    """Run the drain control flow: preflight, lock, reconcile, policy, claim/run."""
    if isolate_network is not True:
        raise DrainConfigError("--isolate-network cannot be disabled for queue drain")
    if not isinstance(reconcile_terminate_orphans, bool):
        raise DrainConfigError("reconcile_terminate_orphans must be a boolean")
    if reconcile_policy not in ("requeue", "fail"):
        raise DrainConfigError("reconcile_policy must be 'requeue' or 'fail'")
    if concurrency is not None and (
        isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency <= 0
    ):
        raise DrainConfigError("--concurrency must be a positive integer")
    if docker_concurrency is not None and (
        isinstance(docker_concurrency, bool)
        or not isinstance(docker_concurrency, int)
        or docker_concurrency <= 0
    ):
        raise DrainConfigError("--docker-concurrency must be a positive integer")
    if proxy_image is not None and (not isinstance(proxy_image, str) or not proxy_image.strip()):
        raise DrainConfigError("--proxy-image must be a non-empty string")
    if not isinstance(endpoint_url, str) or not endpoint_url.strip():
        raise DrainConfigError(
            "--endpoint-url is required for queue drain so the destination policy can be checked"
        )
    try:
        parsed_endpoint = validate_endpoint_url(endpoint_url)
    except (ProviderConfigError, ValueError) as exc:
        raise DrainConfigError(str(exc)) from None
    normalized_endpoint_url = parsed_endpoint.base_url
    endpoint_port = parsed_endpoint.port
    effective_kev = kev_enabled_from_env() if kev_enabled is None else bool(kev_enabled)

    runners = preflight_runners(store, runner_factory, extra_secret_envs=tuple(extra_secret_envs))

    lock = QueueLock(paths)
    lock.acquire()
    try:
        reconciled = lock.reconcile(store, reconcile_policy=reconcile_policy)
        if reconciled.unreclaimed_resources or reconciled.unconfirmed_job_ids:
            resources = ", ".join(str(item.id) for item in reconciled.unreclaimed_resources)
            orphan_jobs = ", ".join(str(item) for item in reconciled.unconfirmed_job_ids)
            raise DrainExecutionError(
                "reconcile left unconfirmed work; refusing to claim new jobs "
                f"(unreclaimed drains: [{resources}], unconfirmed jobs: [{orphan_jobs}])"
            )
        try:
            registry = load_destination_registry()
        except ValueError as exc:
            raise DrainConfigError(str(exc)) from None
        explicit_error = _explicit_destination_error(
            registry,
            destination_id,
            endpoint_url=normalized_endpoint_url,
            port=endpoint_port,
            kev_enabled=effective_kev,
        )
        if explicit_error is not None:
            raise DrainConfigError(explicit_error)
        policy_checker = build_policy_checker(
            registry,
            destination_id=destination_id,
            endpoint_url=normalized_endpoint_url,
            port=endpoint_port,
            kev_enabled=effective_kev,
        )
        has_candidate = False
        for job in store.list_jobs():
            if job.status in ("queued", "retry_pending") and job.attempt_count < job.max_attempts:
                allowed, _destination_ids = policy_checker(job)
                if allowed:
                    has_candidate = True
                    break
        if not has_candidate:
            return DrainOutcome(exit_code=0, no_candidates=True)

        try:
            provider = build_provider()
        except ProviderConfigError as exc:
            raise DrainConfigError(str(exc)) from None
        except (KeyboardInterrupt, SystemExit):
            raise
        except ProviderError as exc:
            raise DrainExecutionError(str(exc)) from exc
        except Exception as exc:
            raise DrainExecutionError(f"provider creation failed: {exc}") from exc
        _prepare_provider(provider)
        secret_names: list[str] = []
        secret_fn = getattr(provider, "secret_env_names", None)
        if callable(secret_fn):
            try:
                raw_secret_names = secret_fn()
            except Exception:
                raw_secret_names = ()
            if isinstance(raw_secret_names, str):
                raw_secret_names = (raw_secret_names,)
            if isinstance(raw_secret_names, Iterable):
                secret_names = [
                    name for name in raw_secret_names if isinstance(name, str) and name.strip()
                ]
        if secret_names:
            applied: set[int] = set()
            for runner in runners.values():
                if id(runner) in applied:
                    continue
                applied.add(id(runner))
                updater = getattr(runner, "add_extra_secret_envs", None)
                if callable(updater):
                    updater(secret_names)

        drain_id = store.record_drain_run(
            status="running",
            resource_status="none",
            started_at=utc_now(),
            provider_name=provider_key,
        )
        processed = 0
        failed = 0
        claimed = 0
        interrupted = False
        drain_error = False
        try:
            while True:
                attempt = store.claim_next_job(drain_id=drain_id, policy_checker=policy_checker)
                if attempt is None:
                    break
                claimed += 1
                attempt_completed = False
                try:
                    job = store.get_job(attempt.job_id)
                    runner = runners.get(job.target_mode)
                    if runner is None:
                        raise RunnerUnavailableError(
                            f"no runner is available for target_mode {job.target_mode!r}"
                        )
                    try:
                        outcome: AttemptOutcome = runner.run_attempt(
                            AttemptRequest(job=job, attempt=attempt, paths=paths)
                        )
                    except (KeyboardInterrupt, SystemExit):
                        raise
                    except Exception as exc:
                        store.complete_attempt(
                            attempt.job_id,
                            attempt.attempt_no,
                            target_status="failed",
                            drain_id=drain_id,
                            attempt_status="failed",
                            last_error=str(exc) or type(exc).__name__,
                        )
                        attempt_completed = True
                        processed += 1
                        failed += 1
                        continue
                    decision = decide_attempt(
                        outcome.result,
                        allow_empty_patch=bool(job.allow_empty_patch),
                        attempt_count=job.attempt_count,
                        max_attempts=job.max_attempts,
                        verify_cmd=job.verify_cmd,
                    )
                    attempt_status = _attempt_status(outcome.result, decision)
                    store.complete_attempt(
                        attempt.job_id,
                        attempt.attempt_no,
                        target_status=decision.status,
                        drain_id=drain_id,
                        attempt_status=attempt_status,
                        result=outcome.result,
                        result_path=outcome.result_path,
                        patch_path=outcome.patch_path,
                        retry_reason=decision.retry_reason,
                        last_error=outcome.last_error,
                    )
                    attempt_completed = True
                    processed += 1
                    if decision.status == "failed":
                        failed += 1
                except KeyboardInterrupt:
                    if not attempt_completed:
                        current_attempt = store.get_attempt(attempt.job_id, attempt.attempt_no)
                        if current_attempt.status == "running":
                            store.complete_attempt(
                                attempt.job_id,
                                attempt.attempt_no,
                                target_status="failed",
                                drain_id=drain_id,
                                attempt_status="interrupted",
                                last_error="interrupted",
                            )
                        else:
                            processed += 1
                            if store.get_job(attempt.job_id).status == "failed":
                                failed += 1
                    raise
        except KeyboardInterrupt:
            interrupted = True
            raise
        except BaseException:
            drain_error = True
            raise
        finally:
            status = (
                "interrupted"
                if interrupted
                else ("failed" if (failed or drain_error) else "completed")
            )
            summary = {"processed": processed, "failed": failed, "claimed": claimed}
            store.finish_drain_run(drain_id, status=status, summary_json=summary)
        return DrainOutcome(
            exit_code=1 if failed else 0,
            processed=processed,
            failed=failed,
            claimed=claimed,
            drain_id=drain_id,
        )
    finally:
        lock.release()


__all__ = [
    "DrainConfigError",
    "DrainError",
    "DrainExecutionError",
    "DrainOutcome",
    "build_policy_checker",
    "preflight_runners",
    "resolve_drain_provider",
    "run_drain",
]
