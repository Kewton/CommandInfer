"""Control loop for ``commandinfer queue drain`` (Phase 1b)."""

from __future__ import annotations

import base64
import hashlib
import ipaddress
import json
import re
import socket
import ssl
import threading
import time
import tomllib
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from commandinfer.adapters.commandagent import CONFIG_TOML_OPTION, DEFAULT_PRESET
from commandinfer.contracts.agent_result import AgentResult, AttemptDecision, decide_attempt
from commandinfer.jobqueue.concurrency import (
    SOURCE_CLI,
    SOURCE_DEFAULT,
    ConcurrencyDecision,
    decide_concurrency,
    load_concurrency_config,
    lookup_concurrency,
    memory_warning,
    parse_memory_bytes,
    task_memory_warning,
)
from commandinfer.jobqueue.lock import QueueLock, QueuePaths, default_process_probe
from commandinfer.jobqueue.policy import (
    DYNAMIC_DESTINATION_PORT,
    ConnectionCheckResult,
    ConnectionTarget,
    Destination,
    DestinationPolicyDecision,
    DestinationRegistry,
    authorize_destination,
    authorize_dynamic_destination,
    check_job_agent_network,
    evaluate_job_policy,
    filter_allowed_destinations,
    kev_enabled_from_env,
    load_destination_registry,
    verify_connection_target,
    verify_dynamic_connection_target,
)
from commandinfer.jobqueue.provider_session import (
    STOP_SIGTERM,
    DrainClock,
    DrainConfigError,
    DrainError,
    DrainExecutionError,
    DrainStop,
    LaunchOptions,
    LaunchPlan,
    ManagedSession,
    SignalGuard,
    WakeSignal,
    collect_orphans,
    forget_collected_instances,
    plan_launch,
    uncollected_message,
)
from commandinfer.jobqueue.store import (
    AttemptRecord,
    JobRecord,
    PolicyViolationError,
    QueueStoreError,
    SqliteQueueStore,
    utc_now,
)
from commandinfer.providers.base import (
    InstanceInfo,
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
from commandinfer.providers.runpod import build_proxy_url
from commandinfer.runners import (
    DEFAULT_TASK_IMAGE,
    AttemptOutcome,
    AttemptRequest,
    HarborRunner,
    ImageRunner,
    JobRunner,
    RunnerError,
    RunnerUnavailableError,
    default_runner_registry,
)
from commandinfer.runners.base import AUDIT_COUNTER_FIELDS
from commandinfer.runners import docker_base as _docker_base
from commandinfer.runners.docker_base import (
    RUNNER_METADATA_PACKAGE_PROXY,
    AttemptInterruptedError,
    DockerIsolationConfig,
    DrainProxySession,
    IsolationPreflight,
    PackageProxySession,
    PinnedImage,
    inspect_and_pin_image,
    preflight_strict_isolation,
    reclaim_owned_docker_resources,
    validate_elf_binary,
)
from commandinfer.runners.harbor import find_harbor, harbor_job, load_task, other_task_images
from commandinfer.runners.local_repo import CONTEXT_BUDGET_ENV_NAME
from commandinfer import vllm_proxy
from commandinfer.vllm_proxy import DEFAULT_PROXY_IMAGE

TLS_PROBE_TIMEOUT_SECONDS = 5.0
# How long an interrupted drain waits for its workers to clean up.
WORKER_STOP_TIMEOUT_SECONDS = 60.0
# Each run needs one more Ctrl-C, so this only bounds a step that cannot succeed.
MAX_INTERRUPTED_STEP_RUNS = 100
# The proxy uses one thread per connection; one attempt may hold several.
PROXY_PIDS_BASE = 64
PROXY_PIDS_PER_ATTEMPT = 32
# Built-in providers whose instance the drain itself starts, pays for and terminates.
BILLED_PROVIDERS = frozenset({"runpod"})
# The isolation preflight may need a proxy before a billed instance has a URL. This one
# leads nowhere: a reserved name and a documentation address (RFC 2606, RFC 5737).
PREFLIGHT_UPSTREAM_URL = "https://preflight.invalid/v1"
PREFLIGHT_UPSTREAM_ADDRS = ("192.0.2.1:443",)
_LAUNCHED_URL_RE = re.compile(r"https://[a-z0-9]{1,57}-[0-9]{1,5}\.proxy\.runpod\.net")
# The key of the instance. On a billed drain no child process or job needs it.
INFERENCE_KEY_ENV_NAME = "VLLM_API_KEY"
_DOCKER_ORIGINALS = {
    "DrainProxySession": _docker_base.DrainProxySession,
    "PackageProxySession": _docker_base.PackageProxySession,
    "inspect_and_pin_image": _docker_base.inspect_and_pin_image,
    "preflight_strict_isolation": _docker_base.preflight_strict_isolation,
    "reclaim_owned_docker_resources": _docker_base.reclaim_owned_docker_resources,
    "validate_elf_binary": _docker_base.validate_elf_binary,
}


def _docker_symbol(name: str, current: Any) -> Any:
    original = _DOCKER_ORIGINALS[name]
    if current is not original:
        return current
    candidate = getattr(_docker_base, name, original)
    return candidate if candidate is not original else current


_LOCAL_UPSTREAM_HOSTS = frozenset({"host.docker.internal", "127.0.0.1", "localhost", "::1"})
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


@dataclass(frozen=True)
class DrainOutcome:
    """Result of one ``queue drain`` invocation."""

    exit_code: int
    processed: int = 0
    failed: int = 0
    claimed: int = 0
    drain_id: int | None = None
    no_candidates: bool = False
    # Attempts that could run at once; None when the drain ended before deciding it.
    concurrency: int | None = None
    # Why a billed drain ended before the queue was empty.
    stop_reason: str | None = None


def effective_concurrency(concurrency: int | None, docker_concurrency: int | None) -> int:
    """Return how many attempts may run at once: the smaller of both limits."""
    return decide_concurrency(
        None, concurrency=concurrency, docker_concurrency=docker_concurrency
    ).limit


def proxy_pids_limit_for(concurrency: int) -> int:
    """Return the proxy sidecar's pids limit, never below the fixed default."""
    return max(
        vllm_proxy.DEFAULT_PIDS_LIMIT, PROXY_PIDS_BASE + PROXY_PIDS_PER_ATTEMPT * concurrency
    )


def resolve_drain_provider(provider_name: str | None) -> tuple[str, Any]:
    """Resolve a provider for ``queue drain`` without loading Python provider code.

    Accepted are the built-in ``endpoint`` and ``runpod`` providers and injected mock
    providers that declare ``billing=False`` and ``managed_lifecycle=False``.  Python,
    command, omitted and other providers are rejected with exit 2.
    """
    if not isinstance(provider_name, str) or not provider_name.strip():
        raise DrainConfigError(
            "--provider is required for queue drain; it accepts endpoint, runpod or an "
            "injected mock with billing=false and managed_lifecycle=false"
        )
    raw = provider_name.strip()
    try:
        provider_key, entry = resolve_provider(raw)
    except (ProviderError, ValueError) as exc:
        raise DrainConfigError(str(exc)) from None
    if provider_reference_is_python(entry):
        raise DrainConfigError(
            f"provider {raw!r} is a Python provider; queue drain does not "
            "load user Python provider code"
        )
    if is_command_provider_class(entry):
        raise DrainConfigError(
            f"provider {raw!r} is a command provider; queue drain accepts only "
            "endpoint, runpod or an injected mock"
        )
    if provider_key == "endpoint" or provider_key in BILLED_PROVIDERS:
        return provider_key, entry
    capabilities = getattr(entry, "capabilities", None)
    if (
        not isinstance(capabilities, ProviderCapabilities)
        or capabilities.billing is not False
        or capabilities.managed_lifecycle is not False
    ):
        raise DrainConfigError(
            f"provider {raw!r} is not supported by queue drain; only endpoint, runpod "
            "or an injected mock with billing=false and managed_lifecycle=false is allowed"
        )
    return provider_key, entry


@dataclass(frozen=True)
class _ProxyTargets:
    approved_upstream_addrs: tuple[str, ...] | None
    approved_kev_upstream_addrs: tuple[str, ...] | None
    kev_upstream_url: str | None
    allow_local_upstream: bool


def _format_pinned_address(address: str, port: int) -> str:
    if ":" in address and not address.startswith("["):
        return f"[{address}]:{int(port)}"
    return f"{address}:{int(port)}"


def _resolve_host_addresses(host: str, port: int) -> tuple[str, ...]:
    try:
        infos = socket.getaddrinfo(host, int(port), type=socket.SOCK_STREAM)
    except OSError:
        return ()
    addresses: list[str] = []
    for info in infos:
        sockaddr = info[4]
        if not isinstance(sockaddr, tuple) or not sockaddr:
            continue
        raw = sockaddr[0]
        try:
            parsed = ipaddress.ip_address(str(raw))
        except ValueError:
            continue
        if isinstance(parsed, ipaddress.IPv6Address) and parsed.ipv4_mapped is not None:
            parsed = parsed.ipv4_mapped
        canonical = str(parsed)
        if canonical not in addresses:
            addresses.append(canonical)
    return tuple(addresses)


def _der_tlv(data: bytes, offset: int) -> tuple[int, int, int, int]:
    if offset + 2 > len(data):
        raise ValueError("truncated DER element")
    tag = data[offset]
    first = data[offset + 1]
    index = offset + 2
    if first & 0x80:
        length_bytes = first & 0x7F
        if length_bytes == 0 or length_bytes > 4 or index + length_bytes > len(data):
            raise ValueError("invalid DER length")
        length = int.from_bytes(data[index : index + length_bytes], "big")
        index += length_bytes
    else:
        length = first
    end = index + length
    if end > len(data):
        raise ValueError("DER element exceeds certificate")
    return tag, offset, index, end


def _extract_spki_der(certificate_der: bytes) -> bytes:
    tag, _, content_start, end = _der_tlv(certificate_der, 0)
    if tag != 0x30 or end != len(certificate_der):
        raise ValueError("certificate is not a DER sequence")
    tag, _, tbs_start, _ = _der_tlv(certificate_der, content_start)
    if tag != 0x30:
        raise ValueError("certificate tbsCertificate is missing")
    pos = tbs_start
    first_tag, _, _, first_end = _der_tlv(certificate_der, pos)
    if first_tag == 0xA0:
        pos = first_end
    # serialNumber, signature, issuer, validity and subject precede SPKI.
    for _ in range(5):
        _, _, _, pos = _der_tlv(certificate_der, pos)
    tag, spki_start, _, spki_end = _der_tlv(certificate_der, pos)
    if tag != 0x30:
        raise ValueError("certificate subjectPublicKeyInfo is missing")
    return certificate_der[spki_start:spki_end]


def _spki_sha256_matches(expected: str, certificate_der: bytes) -> bool:
    spki = _extract_spki_der(certificate_der)
    digest = hashlib.sha256(spki).digest()
    expected_text = expected.strip()
    base64_digest = base64.b64encode(digest).decode("ascii")
    candidates = {
        digest.hex(),
        digest.hex().upper(),
        base64_digest,
        f"sha256/{base64_digest}",
        f"sha256-{base64_digest}",
    }
    return expected_text in candidates or expected_text.lower() == digest.hex()


def _probe_tls_spki_identity(
    destination: Destination,
    resolved_addresses: Sequence[str],
    *,
    timeout: float = TLS_PROBE_TIMEOUT_SECONDS,
) -> tuple[bool, str | None]:
    identity = destination.tls_identity
    if identity is None:
        return True, None
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    if not resolved_addresses:
        return False, "TLS identity probe failed: no resolved address"
    # The proxy may connect to any pinned address, so every one must prove the
    # identity; an address that cannot be probed fails the whole destination.
    for address in resolved_addresses:
        try:
            with socket.create_connection((address, destination.port), timeout=timeout) as raw_sock:
                with context.wrap_socket(
                    raw_sock, server_hostname=identity.server_name
                ) as tls_sock:
                    certificate = tls_sock.getpeercert(binary_form=True)
            if not isinstance(certificate, bytes) or not certificate:
                raise ValueError("peer did not provide a DER certificate")
            if not _spki_sha256_matches(identity.spki_sha256, certificate):
                return False, "TLS spki_sha256 does not match"
        except (OSError, ssl.SSLError, ValueError) as exc:
            return False, f"TLS identity probe failed: {exc}"
    return True, None


def _check_destination_target(
    destination: Destination,
    *,
    url: str,
    port: int,
    kev_enabled: bool,
    resolver: Callable[[str], Sequence[str]] | None = None,
) -> tuple[bool, str | None, tuple[str, ...]]:
    raw_addresses = (
        resolver(destination.host)
        if resolver is not None
        else _resolve_host_addresses(destination.host, port)
    )
    resolved: list[str] = []
    for raw in raw_addresses:
        if not isinstance(raw, str) or not raw.strip():
            return False, "invalid resolved address", ()
        try:
            parsed = ipaddress.ip_address(raw.strip())
        except ValueError:
            return False, f"invalid resolved address {raw!r}", ()
        canonical = str(parsed)
        if canonical not in resolved:
            resolved.append(canonical)
    if not resolved:
        return False, "no resolved addresses", ()
    addresses = tuple(resolved)
    if destination.tls_identity is not None:
        precheck_destination = replace(destination, tls_identity=None)
        precheck = verify_connection_target(
            precheck_destination,
            url=url,
            port=port,
            resolved_addresses=addresses,
            kev_enabled=kev_enabled,
        )
        if not precheck.allowed:
            return False, precheck.reason, ()
        # The approved identity must name the destination host itself.  The SPKI of
        # the real peers is compared by the probe below.
        check = verify_connection_target(
            destination,
            url=url,
            port=port,
            resolved_addresses=addresses,
            tls_server_name=destination.host,
            tls_spki_sha256=destination.tls_identity.spki_sha256,
            kev_enabled=kev_enabled,
        )
        if not check.allowed:
            return False, check.reason, ()
        ok, reason = _probe_tls_spki_identity(destination, addresses)
        if not ok:
            return False, reason, ()
        return True, None, addresses
    check = verify_connection_target(
        destination,
        url=url,
        port=port,
        resolved_addresses=addresses,
        kev_enabled=kev_enabled,
    )
    if not check.allowed:
        return False, check.reason, ()
    return True, None, addresses


def _cached_destination_check(
    destination: Destination,
    *,
    endpoint_url: str,
    port: int,
    kev_enabled: bool,
    cache: dict[tuple[str, str, int, bool], tuple[bool, str | None, tuple[str, ...]]] | None,
) -> tuple[bool, str | None, tuple[str, ...]]:
    key = (destination.id, endpoint_url, int(port), bool(kev_enabled))
    if cache is not None and key in cache:
        return cache[key]
    result = _check_destination_target(
        destination,
        url=endpoint_url,
        port=port,
        kev_enabled=kev_enabled,
    )
    if cache is not None:
        cache[key] = result
    return result


def _allow_local_upstream(destination: Destination) -> bool:
    return (
        destination.locality == "local"
        and destination.admin_verified_local
        and (destination.host in _LOCAL_UPSTREAM_HOSTS or destination.scheme == "http")
    )


def _container_view_addrs(
    destination: Destination,
    resolved_addresses: Sequence[str],
    *,
    allow_local: bool,
) -> tuple[str, ...] | None:
    if destination.host in _LOOPBACK_HOSTS and allow_local:
        # The proxy rewrites loopback upstreams to host.docker.internal.  Never
        # resolve that name on the host (external DNS could return an
        # unapproved address); let vllm_proxy resolve it once inside the
        # sidecar container where host-gateway/Docker Desktop DNS is managed.
        return None
    if destination.host == "host.docker.internal":
        usable = []
        for address in resolved_addresses:
            parsed = ipaddress.ip_address(address)
            if parsed.is_loopback:
                continue
            usable.append(address)
        if not usable:
            return None
        return tuple(_format_pinned_address(address, destination.port) for address in usable)
    return tuple(
        _format_pinned_address(address, destination.port) for address in resolved_addresses
    )


def _build_proxy_targets(
    selected_destinations: Sequence[Destination],
    kev_destinations: Sequence[Destination],
    *,
    endpoint_url: str,
    endpoint_port: int,
    effective_kev: bool,
    check_cache: dict[tuple[str, str, int, bool], tuple[bool, str | None, tuple[str, ...]]],
) -> _ProxyTargets:
    approved_addrs: list[str] = []
    allow_local = False
    seen_inference: set[str] = set()
    for destination in selected_destinations:
        if destination.id in seen_inference:
            continue
        seen_inference.add(destination.id)
        allowed, reason, resolved = _cached_destination_check(
            destination,
            endpoint_url=endpoint_url,
            port=endpoint_port,
            kev_enabled=effective_kev,
            cache=check_cache,
        )
        if not allowed:
            raise DrainConfigError(
                f"approved destination {destination.id!r} failed host-side connection "
                f"verification: {reason or 'not allowed'}"
            )
        local = _allow_local_upstream(destination)
        allow_local = allow_local or local
        pinned = _container_view_addrs(destination, resolved, allow_local=local)
        if pinned is not None:
            for address in pinned:
                if address not in approved_addrs:
                    approved_addrs.append(address)

    kev_url: str | None = None
    approved_kev: list[str] = []
    if effective_kev:
        ordered_kev = sorted(
            {destination.id: destination for destination in kev_destinations}.values(),
            key=lambda item: item.id,
        )
        if ordered_kev:
            kev_destination = ordered_kev[0]
            allowed, reason, resolved = _cached_destination_check(
                kev_destination,
                endpoint_url=kev_destination.url,
                port=kev_destination.port,
                kev_enabled=True,
                cache=check_cache,
            )
            if not allowed:
                raise DrainConfigError(
                    f"approved Kev destination {kev_destination.id!r} failed host-side "
                    f"connection verification: {reason or 'not allowed'}"
                )
            kev_url = kev_destination.url
            pinned_kev = _container_view_addrs(kev_destination, resolved, allow_local=True)
            if pinned_kev is not None:
                approved_kev.extend(pinned_kev)
    return _ProxyTargets(
        approved_upstream_addrs=tuple(approved_addrs) or None,
        approved_kev_upstream_addrs=tuple(approved_kev) or None,
        kev_upstream_url=kev_url,
        allow_local_upstream=allow_local,
    )


def _provider_secret_names(provider: Any) -> list[str]:
    secret_fn = getattr(provider, "secret_env_names", None)
    if not callable(secret_fn):
        return []
    try:
        raw_secret_names = secret_fn()
    except Exception:
        return []
    if isinstance(raw_secret_names, str):
        raw_secret_names = (raw_secret_names,)
    if isinstance(raw_secret_names, Iterable):
        return [name for name in raw_secret_names if isinstance(name, str) and name.strip()]
    return []


def _resolve_runner(
    target_mode: str,
    runner_factory: Callable[[str], Any] | None,
    *,
    extra_secret_envs: Iterable[str],
    allow_pending_docker: bool = False,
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
        if not (
            allow_pending_docker
            and getattr(runner, "requires_docker", False)
            and callable(getattr(runner, "configure_docker", None))
        ):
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
    allow_pending_docker: bool = False,
) -> dict[str, JobRunner]:
    """Resolve and verify runners before the drain lock or any claim."""
    modes: set[str] = set()
    jobs = store.list_jobs()
    for job in jobs:
        if job.status in ("queued", "retry_pending") and job.attempt_count < job.max_attempts:
            modes.add(job.target_mode)
    # A killed drain left this job; after the reconciliation it waits again.
    if any(
        job.target_mode == "container"
        and job.status == "running"
        and job.attempt_count < job.max_attempts
        for job in jobs
    ):
        modes.add("container")
    if not modes:
        modes.add("repo")
    secrets = tuple(extra_secret_envs)
    runners: dict[str, JobRunner] = {}
    for mode in sorted(modes):
        runners[mode] = _resolve_runner(
            mode,
            runner_factory,
            extra_secret_envs=secrets,
            allow_pending_docker=allow_pending_docker,
        )
    return runners


def _deny() -> tuple[bool, tuple[str, ...]]:
    return False, ()


def _destination_matches(
    destination: Destination,
    *,
    endpoint_url: str,
    port: int,
    kev_enabled: bool,
    check_cache: dict[tuple[str, str, int, bool], tuple[bool, str | None, tuple[str, ...]]]
    | None = None,
) -> bool:
    result = _cached_destination_check(
        destination,
        endpoint_url=endpoint_url,
        port=port,
        kev_enabled=kev_enabled,
        cache=check_cache,
    )
    return bool(result[0])


def _explicit_destination_error(
    registry: DestinationRegistry,
    destination_id: str | None,
    *,
    endpoint_url: str,
    port: int,
    kev_enabled: bool,
    check_cache: dict[tuple[str, str, int, bool], tuple[bool, str | None, tuple[str, ...]]]
    | None = None,
    dynamic_provider: str | None = None,
) -> str | None:
    if destination_id is None:
        return None
    destination = registry.get(destination_id)
    if destination is None:
        return f"destination {destination_id!r} is not registered in destinations.yaml"
    if destination.kind != "inference":
        return f"destination {destination_id!r} is not an inference destination"
    if dynamic_provider is not None:
        if destination.provider == dynamic_provider:
            return None
        return f"destination {destination_id!r} is not a {dynamic_provider!r} destination"
    if not _destination_matches(
        destination,
        endpoint_url=endpoint_url,
        port=port,
        kev_enabled=kev_enabled,
        check_cache=check_cache,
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
    kev_destination_id: str | None = None,
    check_cache: dict[tuple[str, str, int, bool], tuple[bool, str | None, tuple[str, ...]]]
    | None = None,
    selected_destinations: list[Destination] | None = None,
    dynamic_provider: str | None = None,
    dynamic_check: Callable[[Destination], bool] | None = None,
) -> Callable[[JobRecord], tuple[bool, tuple[str, ...]]]:
    """Bind policy evaluation, destination authorization and URL verification.

    With ``dynamic_provider`` only destinations of that provider are chosen, and
    ``dynamic_check`` takes the place of the URL verification.
    """

    def usable(decision: DestinationPolicyDecision, candidate_id: str) -> Destination | None:
        try:
            if dynamic_provider is not None:
                candidate = authorize_dynamic_destination(
                    decision, candidate_id, provider=dynamic_provider
                )
                return candidate if dynamic_check is None or dynamic_check(candidate) else None
            candidate = authorize_destination(
                decision, candidate_id, kind="inference", kev_enabled=kev_enabled
            )
        except PolicyViolationError:
            return None
        matches = _destination_matches(
            candidate,
            endpoint_url=endpoint_url,
            port=port,
            kev_enabled=kev_enabled,
            check_cache=check_cache,
        )
        return candidate if matches else None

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
            chosen = usable(decision, destination_id)
        else:
            for candidate in decision.destinations:
                if candidate.id not in decision.destination_ids or candidate.kind != "inference":
                    continue
                chosen = usable(decision, candidate.id)
                if chosen is not None:
                    break
        if chosen is None:
            return _deny()
        destination_ids = (chosen.id,)
        if kev_enabled and kev_destination_id is not None:
            try:
                authorize_destination(
                    decision,
                    kev_destination_id,
                    kind="kev",
                    kev_enabled=True,
                )
            except PolicyViolationError:
                return _deny()
            destination_ids = (chosen.id, kev_destination_id)
        if selected_destinations is not None:
            selected_destinations.append(chosen)
        return True, destination_ids

    return policy_checker


def _job_context_budget(job: JobRecord) -> int | None:
    """Return the largest context budget the job states for its agent, or None.

    It is stated in the environment or in the preset that CommandAgent uses.
    """

    def json_object(raw: str | None) -> dict[str, Any]:
        value = json.loads(raw) if raw else None
        return value if isinstance(value, dict) else {}

    stated: list[Any] = []
    try:
        stated.append(int(json_object(job.extra_env_json)[CONTEXT_BUDGET_ENV_NAME]))
    except (KeyError, TypeError, ValueError):
        pass
    options = json_object(job.harness_options_json)
    try:
        presets = tomllib.loads(options[CONFIG_TOML_OPTION])["preset"]
        name = options.get("preset", DEFAULT_PRESET)
        # A number would choose from an array of tables, which CommandAgent does not.
        if isinstance(presets, dict) and isinstance(name, str):
            stated.append(presets[name]["context_budget"])
    except (KeyError, TypeError, ValueError):
        pass  # not stated, or not a file that CommandAgent can read
    return max((value for value in stated if type(value) is int), default=None)


# Runners that can say, without Docker and before a claim, that they never execute a job.
_JOB_CHECKS: Mapping[str, Callable[[JobRecord], None]] = {
    "image": ImageRunner.check_job,
    "container": HarborRunner.check_job,
}


def _job_refusal(job: JobRecord, context_length: int | None) -> str | None:
    """Say why this drain must not claim the ``image`` or ``container`` job, or None.

    A ``repo`` job is refused only when it asks for the package registries.
    """
    check = _JOB_CHECKS.get(job.target_mode)
    if check is None:
        try:
            check_job_agent_network(job)
        except PolicyViolationError as exc:
            return str(exc)
        return None
    try:
        check(job)
    except RunnerError as exc:
        return str(exc)
    except OSError as exc:
        return f"it cannot be checked: {exc.strerror or type(exc).__name__}"
    budget = _job_context_budget(job)
    if context_length is not None and budget is not None and budget > context_length:
        return (
            f"its context budget of {budget} tokens is larger than the context length of "
            f"the destination ({context_length})"
        )
    return None


def _job_image(job: JobRecord) -> str | None:
    """Return the image that the job names; a Harbor task names it in its ``task.toml``."""
    image = job.docker_image
    if isinstance(image, str) and image.strip():
        return image.strip()
    if job.target_mode != "container":
        return None
    try:
        return load_task(Path(job.target_container)).docker_image
    except RunnerError as exc:
        raise RunnerUnavailableError(str(exc)) from None
    except OSError as exc:
        raise RunnerUnavailableError(
            f"the task cannot be read: {exc.strerror or type(exc).__name__}"
        ) from None


OLD_PROXY_LEFT = "a proxy of an earlier drain could not be removed; refusing to claim new jobs"


class _ContainerJobGate:
    """Checks each ``container`` job once, before this drain may claim it.

    A job that was added after the start gets the checks of the start: the task, Harbor,
    the local image and the agent binary.  They start other programs, so they run between
    the claims and not inside the transaction of a claim.  A refused job stays queued.
    """

    def __init__(
        self,
        *,
        store: SqliteQueueStore,
        policy_checker: Callable[[JobRecord], tuple[bool, tuple[str, ...]]],
        context_length: int | None,
        harbor_checked: bool,
        accepted: Iterable[int],
        package_proxy: bool = False,
        old_proxies_gone: bool | None = True,
    ) -> None:
        self._store = store
        self._policy_checker = policy_checker
        self._context_length = context_length
        self._harbor_checked = harbor_checked
        self._harbor_error: str | None = None
        # Whether this drain has the package-registry relay, which only its start can make.
        self._package_proxy = package_proxy
        self._old_proxies_gone = True if old_proxies_gone is None else old_proxies_gone
        self._answers: dict[int, str | None] = {job_id: None for job_id in accepted}
        # Set when the drain pins images: checks the image and the binary of a job.
        self.pin: Callable[[JobRecord], PinnedImage] | None = None

    def check_new_jobs(self) -> None:
        for job in self._store.list_jobs():
            if (
                job.target_mode == "container"
                and job.status in ("queued", "retry_pending")
                and job.attempt_count < job.max_attempts
                and int(job.id) not in self._answers
                and self._policy_checker(job)[0]
            ):
                self._answers[int(job.id)] = self._check(job)

    def answer(self, job: JobRecord) -> tuple[bool, str | None]:
        """Return whether the job was checked, and why it is refused."""
        job_id = int(job.id)
        return job_id in self._answers, self._answers.get(job_id)

    def _check(self, job: JobRecord) -> str | None:
        reason = _job_refusal(job, self._context_length)
        if reason is None and not self._old_proxies_gone:
            reason = OLD_PROXY_LEFT
        if reason is None and not self._package_proxy and check_job_agent_network(job):
            reason = (
                "this drain cannot run it: it started without the package proxy; "
                "it waits for the next drain"
            )
        reason = reason or self._check_harbor()
        if reason is not None:
            return reason
        digest = job.image_digest
        if self.pin is not None:
            try:
                digest = self.pin(job).digest
            except RunnerError as exc:
                return str(exc)
        if digest is None:
            return "its image_digest is not recorded; it waits for the next drain"
        if job.image_digest is None:
            try:
                self._store.update_job(int(job.id), image_digest=digest)
            except QueueStoreError as exc:
                return str(exc)
        return None

    def _check_harbor(self) -> str | None:
        if not self._harbor_checked:
            self._harbor_checked = True
            try:
                find_harbor()
            except RunnerError as exc:
                self._harbor_error = str(exc)
        return self._harbor_error


def _late_job_refusal(job: JobRecord, runner_modes: Collection[str]) -> str | None:
    """Say what the start of this drain did not prepare for the job, or None."""
    if job.target_mode not in runner_modes:
        return (
            f"this drain started without a runner for {job.target_mode} jobs; "
            "it waits for the next drain"
        )
    if job.target_mode in _JOB_CHECKS and job.image_digest is None:
        return "its image_digest is not recorded; it waits for the next drain"
    return None


def _skip_refused_jobs(
    policy_checker: Callable[[JobRecord], tuple[bool, tuple[str, ...]]],
    context_length: int | None,
    runner_modes: Collection[str],
    gate: _ContainerJobGate | None,
    warn: Callable[[str], None],
    warned: set[int] | None = None,
) -> Callable[[JobRecord], tuple[bool, tuple[str, ...]]]:
    """Check jobs that were added after the drain started, before they are claimed.

    Such a job stays queued: stopping here would interrupt the attempts that run.
    ``warned`` may be shared with the drain's start so a job is named only once.
    """
    if warned is None:
        warned = set()

    def checker(job: JobRecord) -> tuple[bool, tuple[str, ...]]:
        allowed, destination_ids = policy_checker(job)
        if not allowed:
            return allowed, destination_ids
        if job.target_mode not in runner_modes:
            reason = None  # nothing to look at; the refusal below says why
        elif job.target_mode == "container" and gate is not None:
            checked, reason = gate.answer(job)
            if not checked:
                return _deny()  # added since the last check; the next one sees it
        else:
            reason = _job_refusal(job, context_length)
        reason = reason or _late_job_refusal(job, runner_modes)
        if reason is None:
            return allowed, destination_ids
        if int(job.id) not in warned:
            warned.add(int(job.id))
            warn(f"job {job.id} is not claimed: {reason}")
        return _deny()

    return checker


def _attempt_succeeded(job: JobRecord, outcome: AttemptOutcome, status: str) -> bool | None:
    """Say what the attempt means for ``--max-consecutive-errors``.

    True resets the count, False adds one and None leaves it.  A graded wrong answer of a
    Harbor task is no error when the agent ended by itself: the pod, the proxy, Harbor and
    the grading worked.  It is an error when the attempt shows that one of them, or the
    agent, broke; a counter that is not known shows it too.  When only the time ran out,
    a pod that does not answer looks the same as a long task, so that says nothing.
    One keyless ``GET /v1/models`` rejection is the agent's startup probe when an
    inference response was relayed to its end and the agent ended normally or timed out.
    """
    if status not in ("failed", "retry_pending"):
        return True
    result = outcome.result
    measured = result.measured
    optional_raw = getattr(outcome, "optional_counters", None)
    optional = optional_raw if isinstance(optional_raw, Mapping) else {}

    def known_non_negative(value: Any) -> int | None:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            return None
        return value

    keyless_models_rejected = known_non_negative(optional.get("keyless_models_rejected"))
    inference_completed = known_non_negative(optional.get("inference_completed"))
    if not (
        job.target_mode == "container"
        and measured.verify_executed is True
        and measured.verify_passed is False
        and not measured.interrupted
        and not measured.config_error
        and not measured.oom
        and measured.security_passed
        and measured.patch_extracted
        and bool(measured.inference_requests)
        and outcome.upstream_error == 0
        and outcome.upstream_timeout == 0
        and outcome.rejected_redirect == 0
        and (
            outcome.rejected_403 == 0
            or (
                outcome.rejected_403 == 1
                and keyless_models_rejected == 1
                and inference_completed is not None
                and inference_completed >= 1
                and (measured.deadline_exceeded or measured.exit_code in (0, 1))
            )
        )
        and result.stop_class not in ("offline", "stream")
    ):
        return False
    if measured.deadline_exceeded or result.stop_class == "wall_clock":
        return None
    # CommandAgent ends with 0 or 1; a signal or a failed start gives another code.
    return measured.exit_code in (0, 1)


def _proxy_mark(paths: QueuePaths) -> str:
    """Return the label value of the proxies that drains of this database start."""
    return "queue-" + hashlib.sha256(paths.identity_path.read_bytes()).hexdigest()[:32]


def _remove_marked_proxies(
    mark: str, *, docker_bin: str, env: Mapping[str, str], timeout: float
) -> bool:
    """Remove the proxies, and their networks, that killed drains of this database left.

    Call it with the drain lock held and before this drain starts its own proxy: then every
    proxy with the mark belongs to a drain that is gone.  Returns whether none is left.
    """

    def run(*args: str) -> Any:
        return _docker_base._run_docker_text([docker_bin, *args], env=env, timeout=timeout)

    managed_name, _, managed_value = vllm_proxy.MANAGED_BY_LABEL.partition("=")
    clean = True
    for listing, inspect, remove in (
        (
            ("ps", "-a", "-q", "--no-trunc"),
            ("inspect", "--format", "{{json .Config.Labels}}"),
            ("rm", "-f", "-v"),
        ),
        (
            ("network", "ls", "-q", "--no-trunc"),
            ("network", "inspect", "--format", "{{json .Labels}}"),
            ("network", "rm"),
        ),
    ):
        listing = (*listing, "--filter", f"label={vllm_proxy.DOCKER_BATCH_LABEL}={mark}")
        found = run(*listing)
        for name in found.stdout.split() if found.ok else ():
            try:
                labels = json.loads(run(*inspect, name).stdout)
            except ValueError:
                continue
            if (
                isinstance(labels, Mapping)
                and labels.get(managed_name) == managed_value
                and labels.get(vllm_proxy.DOCKER_BATCH_LABEL) == mark
            ):
                run(*remove, name)
        left = run(*listing) if found.ok and found.stdout.split() else found
        clean = clean and left.ok and not left.stdout.split()
    return clean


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


def verify_launched_target(
    destination: Destination, instance: InstanceInfo, addresses: Sequence[str]
) -> ConnectionCheckResult:
    """Compare the URL of the instance this drain started with an approved destination."""
    port = instance.metadata.get("port")
    return verify_dynamic_connection_target(
        destination,
        instance_id=instance.instance_id,
        internal_port=port,
        url=instance.endpoint_url,
        port=DYNAMIC_DESTINATION_PORT,
        resolved_addresses=addresses,
    )


def _launched_addresses(instance: InstanceInfo) -> tuple[str, ...]:
    """Resolve the host of the instance, but only a host that belongs to this instance.

    No address is returned for any other URL, and ``verify_launched_target`` refuses it.
    """
    url = instance.endpoint_url
    port = instance.metadata.get("port")
    if (
        not isinstance(url, str)
        or _LAUNCHED_URL_RE.fullmatch(url) is None
        or url != build_proxy_url(instance.instance_id, port=port)
    ):
        return ()
    return _resolve_host_addresses(url.removeprefix("https://"), DYNAMIC_DESTINATION_PORT)


def _validate_job_agent_binary(job: JobRecord, pinned: PinnedImage) -> None:
    bin_mode = getattr(job, "agent_bin_mode", None) or "auto"
    raw_bin_path = getattr(job, "agent_bin_path", None)
    bin_path = (
        raw_bin_path.strip() if isinstance(raw_bin_path, str) and raw_bin_path.strip() else None
    )
    raw_host_path = getattr(job, "agent_bin_host_path", None)
    host_path = (
        raw_host_path.strip() if isinstance(raw_host_path, str) and raw_host_path.strip() else None
    )
    if bin_mode == "mount":
        if host_path is None:
            raise RunnerUnavailableError(
                "agent_bin_mode=mount requires agent_bin_host_path before any container"
            )
        _docker_symbol("validate_elf_binary", validate_elf_binary)(
            host_path, expected_arch=pinned.architecture
        )
    elif bin_mode == "auto" and bin_path is None and host_path is not None:
        _docker_symbol("validate_elf_binary", validate_elf_binary)(
            host_path, expected_arch=pinned.architecture
        )


def _attempt_completion_fields(outcome: AttemptOutcome) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    if outcome.proxy_token_id is not None:
        fields["proxy_token_id"] = outcome.proxy_token_id
    if outcome.container_owned:
        fields["container_owned"] = True
    counters: dict[str, int | None] = {}
    for name in AUDIT_COUNTER_FIELDS:
        value = getattr(outcome, name, None)
        if value is not None:
            counters[name] = value
    if isinstance(outcome.audit_counters, Mapping):
        for name in AUDIT_COUNTER_FIELDS:
            if name in counters:
                continue
            if name in outcome.audit_counters:
                counters[name] = outcome.audit_counters.get(name)
            else:
                counters[name] = None
    if counters:
        fields["audit_counters"] = counters
    return fields


def _concurrency_destination_ids(
    registry: DestinationRegistry,
    destination_id: str | None,
    endpoint_url: str,
    dynamic_provider: str | None = None,
) -> tuple[str, ...]:
    """Return the destinations whose limits apply to this drain.

    Without ``--destination-id`` these are all the ids registered for the URL (or for
    the provider that starts the instance), not only those of the jobs seen so far: a
    job added later may use another one.
    """
    if destination_id is not None:
        return (destination_id,)
    if dynamic_provider is not None:
        return tuple(
            item.id for item in registry.destinations.values() if item.provider == dynamic_provider
        )
    return tuple(
        item.id
        for item in registry.destinations.values()
        if item.kind == "inference" and item.provider is None and item.url == endpoint_url
    )


def _docker_total_memory(config: DockerIsolationConfig, secrets: Iterable[str]) -> int | None:
    """Return the memory Docker has, or None when it cannot be read."""
    try:
        info = _docker_base._run_docker_text(
            [config.docker_bin, "info", "--format", "{{json .}}"],
            env=_docker_base._safe_child_env(secrets),
            timeout=config.stats_timeout_s,
        )
        total = json.loads(info.stdout)["MemTotal"] if info.ok else None
    except (KeyError, TypeError, ValueError):
        return None
    return total if type(total) is int and total > 0 else None


def _task_memory(job: JobRecord, default_memory: str) -> int | None:
    """Return what a Harbor task with recorded images may use at once, at most.

    Its main container and services run together; its verifier runs after they are gone, so the
    larger of the two counts.  A container that states no memory gets ``default_memory``, as the
    runner gives it.  None for other jobs, and for anything that cannot be read or computed: the
    warning is then left out, and the gate refuses a task that cannot be read.
    """
    if job.target_mode != "container":
        return None
    try:
        images = harbor_job(job).images
        if images is None:
            return None
        separate = load_task(Path(job.target_container), images).separate
        if separate is None:
            return None
        services = [
            parse_memory_bytes(size or default_memory) for size in separate.service_memory.values()
        ]
        verifier = parse_memory_bytes(separate.verifier_memory or default_memory)
        if verifier is None or any(size is None for size in services):
            return None
        return max(sum(size for size in services if size is not None), verifier)
    except Exception:
        return None


def _served_model_name(instance: Any) -> str | None:
    metadata = getattr(instance, "metadata", None)
    name = metadata.get("served_model_name") if isinstance(metadata, Mapping) else None
    return name.strip() if isinstance(name, str) and name.strip() else None


def _retry_on_interrupt(step: Callable[[], Any]) -> KeyboardInterrupt | None:
    """Finish one idempotent stop step although the user presses Ctrl-C again.

    Returns the last interrupt that cut the step, for a caller that must not lose it.
    """
    cut: KeyboardInterrupt | None = None
    for _ in range(MAX_INTERRUPTED_STEP_RUNS):
        try:
            step()
            return cut
        except KeyboardInterrupt as exc:
            cut = exc
    assert cut is not None
    raise cut


@dataclass(eq=False)
class _RunningAttempt:
    """One claimed attempt; the worker writes its fields before setting ``done``."""

    job: JobRecord
    attempt: AttemptRecord
    thread: threading.Thread | None = None
    done: threading.Event = field(default_factory=threading.Event)
    outcome: AttemptOutcome | None = None
    error: BaseException | None = None

    @property
    def key(self) -> tuple[int, int]:
        return int(self.attempt.job_id), int(self.attempt.attempt_no)

    @property
    def started(self) -> bool:
        return self.thread is not None and self.thread.ident is not None


class _AttemptScheduler:
    """Claims and records on the calling thread; runs each attempt on a worker.

    Stopping has separate steps, so that the caller can release a paid provider
    between them: :meth:`signal_stop` only notifies, :meth:`finish_stop` waits for
    the workers up to a deadline and records what was interrupted.
    """

    def __init__(
        self,
        *,
        store: SqliteQueueStore,
        paths: QueuePaths,
        runners: Mapping[str, JobRunner],
        drain_id: int,
        limit: int,
        policy_checker: Callable[[JobRecord], tuple[bool, tuple[str, ...]]],
        reclaim: Callable[[Mapping[str, Any]], bool],
        model_name: str | None = None,
        managed: ManagedSession | None = None,
        before_claim: Callable[[], None] | None = None,
        signals: SignalGuard | None = None,
        reconcile_policy: str = "requeue",
    ) -> None:
        self._store = store
        self._paths = paths
        self._runners = runners
        self._drain_id = drain_id
        self._limit = limit
        self._policy_checker = policy_checker
        self._reclaim = reclaim
        self._model_name = model_name
        # A billed instance has limits, so the waits end and the claims are checked.
        self._managed = managed
        self._before_claim = before_claim
        self._signals = signals
        self._reconcile_policy = reconcile_policy
        self._endpoint_stop_reason: str | None = None
        if managed is not None:
            self._wake = managed.wake
        elif signals is not None:
            self._wake = signals.wake
        else:
            self._wake = WakeSignal()
        self._stopping = threading.Event()
        self._finished_before_stop: frozenset[tuple[int, int]] | None = None
        self._stop_deadline: float | None = None
        self._running: dict[tuple[int, int], _RunningAttempt] = {}
        self._claimed: set[tuple[int, int]] = set()
        # Finished attempts, each counted once: key -> whether the job failed.
        self._finished: dict[tuple[int, int], bool] = {}

    def counts(self) -> tuple[int, int, int]:
        """Return how many attempts were processed, failed and claimed."""
        return len(self._finished), sum(self._finished.values()), len(self._claimed)

    def note_stop_reason(self, reason: str | None) -> None:
        """Remember why an endpoint drain was stopped, for interrupted attempts."""
        self._endpoint_stop_reason = reason

    def _check_endpoint_signal(self) -> None:
        if self._signals is not None and self._signals.sigterm:
            raise DrainStop(STOP_SIGTERM)

    def run(self) -> None:
        """Run until no job can be claimed and every worker has finished."""
        while True:
            while len(self._running) < self._limit:
                self._check_endpoint_signal()
                if self._before_claim is not None:
                    self._before_claim()
                if self._managed is not None:
                    self._managed.check()
                self._check_endpoint_signal()
                attempt = self._store.claim_next_job(
                    drain_id=self._drain_id,
                    policy_checker=self._policy_checker,
                    model_name=self._model_name,
                )
                if attempt is None:
                    break
                self._start(attempt)
            if not self._running:
                return
            if self._managed is None:
                self._wake.wait()
                self._check_endpoint_signal()
            else:
                self._managed.wait()
                self._managed.check()
            for entry in list(self._running.values()):
                if entry.done.is_set():
                    self._record(entry)

    def _start(self, attempt: AttemptRecord) -> None:
        entry = _RunningAttempt(job=self._store.get_job(attempt.job_id), attempt=attempt)
        self._claimed.add(entry.key)
        self._running[entry.key] = entry
        if self._managed is not None:
            self._managed.note_running(len(self._running))
        runner = self._runners.get(entry.job.target_mode)
        if runner is None:
            raise RunnerUnavailableError(
                f"no runner is available for target_mode {entry.job.target_mode!r}"
            )
        # A daemon thread: a worker stuck past the stop deadline cannot keep the
        # process alive.
        entry.thread = threading.Thread(
            target=self._work,
            args=(entry, runner),
            name=f"commandinfer-attempt-{entry.key[0]}-{entry.key[1]}",
            daemon=True,
        )
        entry.thread.start()

    def _work(self, entry: _RunningAttempt, runner: JobRunner) -> None:
        try:
            if self._stopping.is_set():
                raise AttemptInterruptedError("attempt interrupted by the drain")
            entry.outcome = runner.run_attempt(
                AttemptRequest(job=entry.job, attempt=entry.attempt, paths=self._paths)
            )
        except BaseException as exc:
            entry.error = exc
        finally:
            self._store.close_thread_connection()
            entry.done.set()
            self._wake.set()

    def _settle(self, entry: _RunningAttempt, *, failed: bool) -> None:
        self._finished[entry.key] = failed
        self._running.pop(entry.key, None)
        if self._managed is not None:
            self._managed.note_running(len(self._running))

    def _note_result(self, *, succeeded: bool) -> None:
        if self._managed is not None:
            self._managed.note_result(succeeded=succeeded)

    def _record(self, entry: _RunningAttempt) -> None:
        """Record an attempt whose worker returned."""
        error = entry.error
        if error is not None:
            if not isinstance(error, Exception):
                raise error
            self._store.complete_attempt(
                entry.attempt.job_id,
                entry.attempt.attempt_no,
                target_status="failed",
                drain_id=self._drain_id,
                attempt_status="failed",
                last_error=str(error) or type(error).__name__,
            )
            self._settle(entry, failed=True)
            self._note_result(succeeded=False)
            return
        outcome = entry.outcome
        assert outcome is not None
        job = entry.job
        decision = decide_attempt(
            outcome.result,
            allow_empty_patch=bool(job.allow_empty_patch),
            attempt_count=job.attempt_count,
            max_attempts=job.max_attempts,
            verify_cmd=job.verify_cmd,
        )
        self._store.complete_attempt(
            entry.attempt.job_id,
            entry.attempt.attempt_no,
            target_status=decision.status,
            drain_id=self._drain_id,
            attempt_status=_attempt_status(outcome.result, decision),
            result=outcome.result,
            result_path=outcome.result_path,
            patch_path=outcome.patch_path,
            retry_reason=decision.retry_reason,
            last_error=outcome.last_error,
            **_attempt_completion_fields(outcome),
        )
        self._settle(entry, failed=decision.status == "failed")
        succeeded = _attempt_succeeded(job, outcome, decision.status)
        if succeeded is not None:
            self._note_result(succeeded=succeeded)

    def signal_stop(self) -> None:
        """Stop claiming and interrupt the running attempts, without waiting."""
        if self._finished_before_stop is None:
            self._finished_before_stop = frozenset(
                key for key, entry in list(self._running.items()) if entry.done.is_set()
            )
        self._stopping.set()
        notified: set[int] = set()
        for runner in self._runners.values():
            for target in (runner, getattr(runner, "executor", None)):
                request_stop = getattr(target, "request_stop", None)
                if not callable(request_stop) or id(target) in notified:
                    continue
                notified.add(id(target))
                try:
                    request_stop()
                except Exception:
                    # The deadline and the reclaim in finish_stop() still apply.
                    pass

    def finish_stop(self, timeout: float) -> None:
        """Wait for the workers up to ``timeout`` and record every open attempt.

        Run it again after a KeyboardInterrupt: it goes on where it was cut, and
        does not wait for the workers any more.
        """
        if self._stop_deadline is None:
            self._stop_deadline = time.monotonic() + timeout
        for entry in list(self._running.values()):
            while entry.started and not entry.done.is_set():
                remaining = self._stop_deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    entry.done.wait(remaining)
                except KeyboardInterrupt:
                    # A second Ctrl-C ends the waiting.
                    self._stop_deadline = time.monotonic()
        try:
            self._adopt_unstarted_claims()
        except Exception:
            pass  # the attempts known here are still recorded; the next drain reconciles
        for entry in list(self._running.values()):
            try:
                self._record_stopped(entry)
            except Exception:
                # Left "running" on purpose: the next drain reconciles it.
                continue

    def _adopt_unstarted_claims(self) -> None:
        """Pick up a claim that was committed right before the interrupt."""
        for job in self._store.list_jobs(status="running"):
            key = (int(job.id), int(job.attempt_count))
            if job.current_drain_id != self._drain_id or key in self._running:
                continue
            self._claimed.add(key)
            self._running[key] = _RunningAttempt(job=job, attempt=self._store.get_attempt(*key))

    def _record_stopped(self, entry: _RunningAttempt) -> None:
        if entry.key in self._finished:
            self._running.pop(entry.key, None)
            return
        status = self._store.get_attempt(*entry.key).status
        if status == "interrupted":
            # Recorded by a run of this step that was cut; never counted as processed.
            self._running.pop(entry.key, None)
            return
        if status != "running":
            # Recorded, but interrupted before it was counted.
            failed = self._store.get_job(entry.key[0]).status == "failed"
            self._settle(entry, failed=failed)
            return
        finished = entry.done.is_set() and (
            entry.error is None
            or (
                isinstance(entry.error, Exception)
                and entry.key in (self._finished_before_stop or frozenset())
            )
        )
        if finished:
            self._record(entry)
            return
        last_error = "interrupted"
        if self._managed is not None and self._managed.stop_reason is not None:
            last_error = f"interrupted: {self._managed.stop_reason}"
        worker_stopped = not entry.started or entry.done.is_set()
        if not worker_stopped:
            last_error = f"{last_error}; the worker did not stop before the deadline"
        metadata = self._runner_metadata(entry.key)
        cleanup_confirmed = worker_stopped
        if metadata is not None and not self._reclaim_quietly(metadata):
            cleanup_confirmed = False
            last_error = (
                f"{last_error}; Docker cleanup was not confirmed "
                f"(container {metadata.get('edit_container')}, "
                f"network {metadata.get('network_name')})"
            )
        requeue = (
            self._managed is None
            and self._endpoint_stop_reason == STOP_SIGTERM
            and self._reconcile_policy == "requeue"
            and cleanup_confirmed
        )
        if requeue:
            job = self._store.get_job(entry.key[0])
            requeue = int(job.attempt_count) < int(job.max_attempts)
        timestamp = utc_now()
        if requeue:
            with self._store.write_transaction() as conn:
                self._store.complete_attempt(
                    *entry.key,
                    target_status="failed",
                    drain_id=self._drain_id,
                    attempt_status="interrupted",
                    last_error=last_error,
                    now=timestamp,
                )
                cursor = conn.execute(
                    "UPDATE jobs SET status = 'retry_pending', updated_at = ?"
                    " WHERE id = ? AND status = 'failed' AND current_drain_id IS NULL"
                    " AND attempt_count = ?",
                    (timestamp, entry.key[0], entry.key[1]),
                )
                if cursor.rowcount != 1:
                    raise QueueStoreError("interrupted job was not returned to retry_pending")
        else:
            self._store.complete_attempt(
                *entry.key,
                target_status="failed",
                drain_id=self._drain_id,
                attempt_status="interrupted",
                last_error=last_error,
                now=timestamp,
            )
        self._running.pop(entry.key, None)

    def _runner_metadata(self, key: tuple[int, int]) -> Mapping[str, Any] | None:
        raw = self._store.get_attempt(*key).runner_metadata_json
        if not isinstance(raw, str):
            return None
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, Mapping) and parsed.get("ownership") else None

    def _reclaim_quietly(self, metadata: Mapping[str, Any]) -> bool:
        try:
            return bool(self._reclaim(metadata))
        except Exception:
            return False


def _write_drain_summary(paths: QueuePaths, drain_id: int, summary: Mapping[str, Any]) -> None:
    """Best effort: the database row, not this file, is the record of the drain."""
    data = json.dumps(dict(summary), sort_keys=True, indent=2) + "\n"
    try:
        _docker_base._write_private_file_atomic(
            paths.drains_dir / str(drain_id) / "summary.json", data.encode("utf-8")
        )
    except OSError:
        pass


def run_drain(
    *,
    paths: QueuePaths,
    store: SqliteQueueStore,
    provider_key: str,
    provider_name: str,
    build_provider: Callable[..., Any],
    runner_factory: Callable[[str], Any] | None = None,
    destination_id: str | None = None,
    endpoint_url: str | None = None,
    reconcile_policy: str = "requeue",
    reconcile_terminate_orphans: bool = False,
    concurrency: int | None = None,
    docker_concurrency: int | None = None,
    isolate_network: bool = True,
    proxy_image: str | None = None,
    task_image: str | None = None,
    docker_config: DockerIsolationConfig | None = None,
    upstream_api_key: str | None = None,
    extra_secret_envs: Iterable[str] = (),
    kev_enabled: bool | None = None,
    context_budget: int | None = None,
    context_length: int | None = None,
    model_config_name: str | None = None,
    on_warning: Callable[[str], None] | None = None,
    on_provider_stop: Callable[[Any], None] | None = None,
    launch: LaunchOptions | None = None,
    clock: DrainClock | None = None,
) -> DrainOutcome:
    """Run the drain control flow: preflight, lock, reconcile, policy, claim/run.

    This thread claims jobs and records results; up to ``concurrency`` attempts
    (capped by ``docker_concurrency``) run on worker threads.  A limit that is None
    comes from ``concurrency.yaml``, looked up by destination and by model:
    ``model_config_name``, then the served model name.  ``on_warning`` receives
    messages about limits that look too high; they never stop the drain.

    ``on_provider_stop`` is called with the provider on every way out after its
    preparation began; once, or again if a Ctrl-C cut the first call.  When the
    drain is interrupted it runs right after the running attempts were told to stop,
    and before anything waits for a worker or for Docker cleanup.

    ``launch`` is required for a billed provider and starts one instance for this drain:
    ``build_provider`` is then called with ``max_runtime_seconds``, ``endpoint_url`` is
    not allowed, and the instance is terminated and confirmed gone on every way out
    (:class:`ManagedSession`) in place of ``on_provider_stop``.

    ``reconcile_terminate_orphans`` lets a billed drain first terminate the instances that
    earlier drains of this database left (:func:`collect_orphans`). Without it no
    termination is requested. While one of them is not proven gone, the drain fails.

    ``context_budget`` is the model's context length minus the reserve for the
    output, or None when the length is unknown.  ``context_length`` is the length
    before that.  An ``image`` or ``container`` job whose own context budget is larger,
    or that its runner never executes, ends the drain before anything is started or
    claimed; when it is added later, it is only not claimed.  The same holds for a job
    that is added later while the drain has no runner for its mode, and for an ``image``
    job that is added later without an ``image_digest``: the next drain can run it.

    ``container`` jobs also need the pinned Harbor, their local image and their agent
    binary.  The start checks them for the jobs that wait then, and the loop for a job
    that is added later (:class:`_ContainerJobGate`).  Without such a job, Harbor is not
    looked for.

    With Kev enabled, one drain uses exactly one Kev destination.  Jobs are
    scanned in ``priority DESC, id ASC`` order; the first host-verified Kev
    destination allowed by the first runnable job that has one (destinations in
    id order) is used for the whole drain.  Jobs that need another Kev
    destination stay ``queued`` / ``retry_pending`` for a later drain, so a
    lower-priority job that matches the chosen destination can run first.
    """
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
    if task_image is not None and (not isinstance(task_image, str) or not task_image.strip()):
        raise DrainConfigError("--task-image must be a non-empty string")
    if docker_config is not None and not isinstance(docker_config, DockerIsolationConfig):
        raise DrainConfigError("docker_config must be a DockerIsolationConfig")
    for label, value in (("context_budget", context_budget), ("context_length", context_length)):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
        ):
            raise DrainConfigError(f"{label} must be a positive integer")
    try:
        concurrency_config = load_concurrency_config()
    except ValueError as exc:
        raise DrainConfigError(str(exc)) from None
    if (provider_key in BILLED_PROVIDERS) != (launch is not None):
        raise DrainConfigError("launch options are required for a billed provider, and only for it")
    dynamic_provider = provider_key if launch is not None else None
    if dynamic_provider is not None:
        if endpoint_url is not None:
            raise DrainConfigError(
                f"--endpoint-url cannot be used with --provider {provider_key}: the drain "
                "starts the instance and uses only its URL"
            )
        normalized_endpoint_url = PREFLIGHT_UPSTREAM_URL
        endpoint_port = DYNAMIC_DESTINATION_PORT
    elif not isinstance(endpoint_url, str) or not endpoint_url.strip():
        raise DrainConfigError(
            "--endpoint-url is required for queue drain so the destination policy can be checked"
        )
    else:
        try:
            parsed_endpoint = validate_endpoint_url(endpoint_url)
        except (ProviderConfigError, ValueError) as exc:
            raise DrainConfigError(str(exc)) from None
        normalized_endpoint_url = parsed_endpoint.base_url
        endpoint_port = parsed_endpoint.port
    effective_kev = kev_enabled_from_env() if kev_enabled is None else bool(kev_enabled)
    secrets = tuple(str(name) for name in extra_secret_envs)
    process_probe: Callable[..., str] | None = None
    if dynamic_provider is not None:
        # From here on, before the first child process, whether or not a pod is started.
        secrets = tuple(dict.fromkeys([*secrets, INFERENCE_KEY_ENV_NAME]))

        def process_probe(metadata: Mapping[str, Any] | None) -> str:
            return default_process_probe(
                metadata,
                start_time_reader=lambda pid: _docker_base._process_start_time(pid, secrets),
            )

    runners = preflight_runners(
        store,
        runner_factory,
        extra_secret_envs=secrets,
        allow_pending_docker=True,
    )
    base_docker_config = docker_config
    if base_docker_config is None:
        for runner in runners.values():
            candidate_config = getattr(runner, "docker_config", None)
            if isinstance(candidate_config, DockerIsolationConfig):
                base_docker_config = candidate_config
                break
    if base_docker_config is None:
        base_docker_config = DockerIsolationConfig()

    lock = QueueLock(paths)
    lock.acquire()
    managed: ManagedSession | None = None
    endpoint_signals: SignalGuard | None = None
    drain_id: int | None = None
    counts = (0, 0, 0)
    try:
        if launch is None:
            endpoint_signals = SignalGuard(WakeSignal(), sigint=False)
            endpoint_signals.install()
        proxy_session: Any = None
        plan: LaunchPlan | None = None
        launched_addresses: tuple[str, ...] = ()
        release_error: DrainExecutionError | None = None
        # Extended with the provider's own names once the provider exists.
        child_secrets: tuple[str, ...] = secrets

        package_session: Any = None
        # Whether no proxy of a drain that is gone is left; None until it was looked at.  It is
        # looked at once, and always before this drain starts its own proxies.
        old_proxies_gone: bool | None = None

        def stop_if_signalled() -> None:
            if endpoint_signals is not None and endpoint_signals.sigterm:
                raise DrainStop(STOP_SIGTERM)

        def remove_old_proxies() -> bool:
            gone = _remove_marked_proxies(
                _proxy_mark(paths),
                docker_bin=base_docker_config.docker_bin,
                env=_docker_base._safe_child_env(child_secrets),
                timeout=base_docker_config.cleanup_timeout_s,
            )
            if not gone:
                warn("it is not confirmed that the proxy of an earlier drain is gone")
            return gone

        def reclaim_hook(metadata: Mapping[str, Any]) -> bool:
            nonlocal old_proxies_gone
            raw_name = metadata.get("network_name")
            network_name = raw_name.strip() if isinstance(raw_name, str) else ""
            has_package_proxy = RUNNER_METADATA_PACKAGE_PROXY in metadata
            if has_package_proxy and old_proxies_gone is None:
                # The old relay knows this attempt by its address, so it has to go first.
                try:
                    old_proxies_gone = remove_old_proxies()
                except Exception:
                    old_proxies_gone = False  # the pod of that drain is still collected
                    warn("it is not confirmed that the proxy of an earlier drain is gone")
            if has_package_proxy and not old_proxies_gone:
                # The old relay may still know the address of the attempt: remove nothing.
                return False
            kept = (
                has_package_proxy
                and package_session is not None
                and package_session.keeps_network(network_name)
            )
            for key, session in (
                ("proxy_container", proxy_session),
                (RUNNER_METADATA_PACKAGE_PROXY, package_session),
            ):
                proxy_container = metadata.get(key)
                if not (
                    network_name and isinstance(proxy_container, str) and proxy_container.strip()
                ):
                    continue
                try:
                    with getattr(session, "network_lock", None) or nullcontext():
                        vllm_proxy.disconnect_container_from_network(
                            network_name,
                            proxy_container.strip(),
                            docker_bin=base_docker_config.docker_bin,
                            force=True,
                            timeout=base_docker_config.cleanup_timeout_s,
                            host_env=_docker_base._safe_child_env(child_secrets),
                        )
                except Exception:
                    pass
            if kept:
                # The relay of this drain removes the network when it stops.
                metadata = {k: v for k, v in metadata.items() if k != "network_name"}
            reclaimed = bool(
                _docker_symbol("reclaim_owned_docker_resources", reclaim_owned_docker_resources)(
                    metadata,
                    docker_bin=base_docker_config.docker_bin,
                    workspaces_dir=paths.workspaces_dir,
                    cleanup_timeout_s=base_docker_config.cleanup_timeout_s,
                    extra_secret_envs=child_secrets,
                )
            )
            return reclaimed and not kept

        provider: Any = None
        provider_open = False

        def release_provider() -> None:
            nonlocal provider_open, release_error
            if not provider_open:
                return
            try:
                if managed is not None:
                    managed.close()
                elif on_provider_stop is not None:
                    on_provider_stop(provider)
            except Exception as exc:
                provider_open = False
                release_error = DrainExecutionError(f"provider shutdown failed: {exc}")
                raise release_error from exc
            # A KeyboardInterrupt leaves it open: the outer finally tries again.
            provider_open = False

        def stop_proxy_quietly(session: Any) -> None:
            if session is None:
                return
            try:
                cut = _retry_on_interrupt(session.stop)
            except Exception:
                return
            if cut is not None:
                raise cut

        def shut_down() -> None:
            """Release the provider, then the proxy; a failure to release is never lost."""
            cut: KeyboardInterrupt | None = None
            try:
                cut = _retry_on_interrupt(release_provider)
            except DrainExecutionError:
                pass  # kept in release_error
            except KeyboardInterrupt as exc:
                # The retry limit was reached.  Try the pod once more, and never leave
                # either proxy running because of the interrupt.
                cut = exc
                try:
                    release_provider()
                except DrainExecutionError:
                    pass  # kept in release_error
                except KeyboardInterrupt as again:
                    cut = again
            try:
                if managed is not None:
                    interrupted_finish = _retry_on_interrupt(finish_managed)
                    cut = cut or interrupted_finish
            finally:
                try:
                    try:
                        stop_proxy_quietly(proxy_session)
                    finally:
                        # Second: it also removes networks that both proxies were in.
                        stop_proxy_quietly(package_session)
                except KeyboardInterrupt as exc:
                    cut = exc
                failure = None if managed is None else managed.failure
                if failure is not None:
                    raise DrainExecutionError(failure)
                if release_error is not None:
                    raise release_error
            if cut is not None:
                raise cut

        def finish_managed() -> None:
            """Close the row of a billed drain that ended before its first claim."""
            if managed is None or managed.drain_id is None:
                return
            if store.get_drain_run(managed.drain_id).status == "running":
                status = "failed" if managed.exit_status == "completed" else managed.exit_status
                details = {"processed": 0, "failed": 0, "claimed": 0}
                details["provider"] = managed.summary()
                store.finish_drain_run(
                    managed.drain_id,
                    status=status,
                    stop_reason=managed.stop_reason,
                    summary_json=details,
                    total_cost_usd=managed.estimated_cost_usd(),
                )
                _write_drain_summary(
                    paths,
                    managed.drain_id,
                    {
                        **details,
                        "drain_id": managed.drain_id,
                        "status": status,
                        "stop_reason": managed.stop_reason,
                    },
                )

        def create_provider() -> Any:
            if plan is None:
                return build_provider()
            # The provider's own timer is a last resort behind the drain's limits. It gets
            # neither the budget (it would add time) nor the idle limit (it cannot see use).
            return build_provider(max_runtime_seconds=plan.limit_seconds)

        def start_instance() -> InstanceInfo:
            """Launch, compare the real URL with the approved one, then wait for the model."""
            nonlocal managed, provider_open, launched_addresses
            nonlocal normalized_endpoint_url, upstream_api_key
            assert plan is not None
            managed = ManagedSession(
                plan=plan,
                provider=provider,
                provider_key=provider_key,
                store=store,
                paths=paths,
                clock=clock,
                warn=warn,
            )
            managed.signals.install()
            provider_open = True
            instance = managed.launch()
            launched_addresses = _launched_addresses(instance)
            target: ConnectionTarget | None = None
            for destination in {item.id: item for item in selected_destinations}.values():
                check = verify_launched_target(destination, instance, launched_addresses)
                if not check.allowed or check.target is None:
                    raise DrainExecutionError(
                        f"the started instance does not match destination {destination.id!r}: "
                        f"{check.reason}"
                    )
                target = check.target
            if target is None:
                raise DrainExecutionError("no destination was checked for the started instance")
            normalized_endpoint_url = target.url
            launched_addresses = target.allowed_ips
            managed.wait_ready(target)
            upstream_api_key = instance.api_key
            return instance

        def dynamic_check(destination: Destination) -> bool:
            if managed is None or managed.instance is None:
                return True  # before launch only the registry entry can be checked
            return verify_launched_target(destination, managed.instance, launched_addresses).allowed

        def decide_limit(
            model_name: str | None, gpu_type: str | None = None
        ) -> ConcurrencyDecision:
            result = decide_concurrency(
                lookup_concurrency(
                    concurrency_config,
                    destination_ids=_concurrency_destination_ids(
                        registry, destination_id, normalized_endpoint_url, dynamic_provider
                    ),
                    provider=provider_key,
                    gpu_type=gpu_type,
                    config_name=model_config_name,
                    served_model_name=model_name,
                ),
                concurrency=concurrency,
                docker_concurrency=docker_concurrency,
                configured_docker_concurrency=concurrency_config.docker_concurrency,
            )
            for message in result.warnings:
                if result.source != SOURCE_CLI:
                    # The Docker cap is lower than the option.
                    message = message.replace(
                        "the option is used", f"{result.limit} is used ({result.source})"
                    )
                warn(message)
            return result

        def warn(message: str) -> None:
            if on_warning is not None:
                on_warning(message)

        try:
            reconciled = lock.reconcile(
                store,
                process_probe=process_probe,
                reconcile_policy=reconcile_policy,
                reclaim_hook=reclaim_hook,
            )
            if launch is not None:
                if reconcile_terminate_orphans and reconciled.unreclaimed_resources:
                    try:
                        collector = create_provider()
                    except ProviderConfigError as exc:
                        raise DrainConfigError(str(exc)) from None
                    except Exception as exc:
                        raise DrainExecutionError(f"provider creation failed: {exc}") from exc
                    collect_orphans(
                        lock=lock,
                        store=store,
                        provider=collector,
                        provider_key=provider_key,
                        clock=clock,
                        warn=warn,
                    )
                    reconciled = replace(
                        reconciled,
                        unreclaimed_resources=tuple(store.list_unreclaimed_resources()),
                    )
                forget_collected_instances(lock=lock, store=store, warn=warn)
            elif reconcile_terminate_orphans:
                warn(
                    f"--reconcile-terminate-orphans has no effect with provider {provider_key!r}, "
                    "which is not billed"
                )
            stop_if_signalled()
            container_runner = runners.get("container")
            has_container_jobs = any(job.target_mode == "container" for job in store.list_jobs())
            if (
                old_proxies_gone is None
                and has_container_jobs
                and (
                    container_runner is None or getattr(container_runner, "requires_docker", False)
                )
            ):
                # A killed drain leaves its proxies too, and that of the inference holds the key.
                # They have to go even when the pod of that drain, or a job, stops this drain
                # below.
                old_proxies_gone = remove_old_proxies()
            elif old_proxies_gone is None and has_container_jobs:
                old_proxies_gone = True  # from here on, a proxy with the mark is this drain's
            if launch is not None and reconciled.unreclaimed_resources:
                raise DrainExecutionError(
                    uncollected_message(paths, list(reconciled.unreclaimed_resources))
                )
            if reconciled.unreclaimed_resources or reconciled.unconfirmed_job_ids:
                resources = ", ".join(str(item.id) for item in reconciled.unreclaimed_resources)
                orphan_jobs = ", ".join(str(item) for item in reconciled.unconfirmed_job_ids)
                raise DrainExecutionError(
                    "reconcile left unconfirmed work; refusing to claim new jobs "
                    f"(unreclaimed drains: [{resources}], unconfirmed jobs: [{orphan_jobs}])"
                )
            if launch is not None:
                plan = plan_launch(launch)
            try:
                registry = load_destination_registry()
            except ValueError as exc:
                raise DrainConfigError(str(exc)) from None
            check_cache: dict[
                tuple[str, str, int, bool], tuple[bool, str | None, tuple[str, ...]]
            ] = {}
            explicit_error = _explicit_destination_error(
                registry,
                destination_id,
                endpoint_url=normalized_endpoint_url,
                port=endpoint_port,
                kev_enabled=effective_kev,
                check_cache=check_cache,
                dynamic_provider=dynamic_provider,
            )
            if explicit_error is not None:
                raise DrainConfigError(explicit_error)
            selected_destinations: list[Destination] = []
            preliminary_checker = build_policy_checker(
                registry,
                destination_id=destination_id,
                endpoint_url=normalized_endpoint_url,
                port=endpoint_port,
                kev_enabled=effective_kev,
                check_cache=check_cache,
                dynamic_provider=dynamic_provider,
            )
            warned_without_runner: set[int] = set()

            def skip_without_runner(job: JobRecord) -> bool:
                if job.target_mode in runners:
                    return False
                job_id = int(job.id)
                if job_id not in warned_without_runner:
                    warned_without_runner.add(job_id)
                    reason = _late_job_refusal(job, runners)
                    warn(f"job {job.id} is not claimed: {reason}")
                return True

            preliminary_jobs: list[JobRecord] = []
            for job in store.list_jobs():
                if (
                    job.status in ("queued", "retry_pending")
                    and job.attempt_count < job.max_attempts
                ):
                    allowed, _destination_ids = preliminary_checker(job)
                    if allowed and not skip_without_runner(job):
                        preliminary_jobs.append(job)
            if not preliminary_jobs:
                return DrainOutcome(exit_code=0, no_candidates=True)
            chosen_kev: Destination | None = None
            if effective_kev:
                last_kev_failure: str | None = None
                for job in preliminary_jobs:
                    decision = evaluate_job_policy(
                        data_policy=job.data_policy,
                        approved_destination_ids=job.approved_destination_ids_json,
                        destination_policy_version=job.destination_policy_version,
                        registry=registry,
                        kev_enabled=True,
                    )
                    if not decision.allowed:
                        continue
                    kev_candidates = sorted(
                        filter_allowed_destinations(decision, kind="kev", kev_enabled=True),
                        key=lambda item: item.id,
                    )
                    for candidate in kev_candidates:
                        try:
                            authorize_destination(
                                decision,
                                candidate.id,
                                kind="kev",
                                kev_enabled=True,
                            )
                        except PolicyViolationError:
                            continue
                        allowed, reason, _resolved = _cached_destination_check(
                            candidate,
                            endpoint_url=candidate.url,
                            port=candidate.port,
                            kev_enabled=True,
                            cache=check_cache,
                        )
                        if allowed:
                            chosen_kev = candidate
                            break
                        last_kev_failure = f"{candidate.id}: {reason or 'not allowed'}"
                    if chosen_kev is not None:
                        break
                if chosen_kev is None:
                    detail = f": {last_kev_failure}" if last_kev_failure else ""
                    raise DrainConfigError(
                        "no host-verified approved Kev destination is available for "
                        f"this drain{detail}"
                    )
                policy_checker = build_policy_checker(
                    registry,
                    destination_id=destination_id,
                    endpoint_url=normalized_endpoint_url,
                    port=endpoint_port,
                    kev_enabled=True,
                    kev_destination_id=chosen_kev.id,
                    check_cache=check_cache,
                    selected_destinations=selected_destinations,
                    dynamic_provider=dynamic_provider,
                    dynamic_check=dynamic_check,
                )
            else:
                policy_checker = build_policy_checker(
                    registry,
                    destination_id=destination_id,
                    endpoint_url=normalized_endpoint_url,
                    port=endpoint_port,
                    kev_enabled=False,
                    check_cache=check_cache,
                    selected_destinations=selected_destinations,
                    dynamic_provider=dynamic_provider,
                    dynamic_check=dynamic_check,
                )
            candidate_jobs: list[JobRecord] = []
            for job in store.list_jobs():
                if (
                    job.status in ("queued", "retry_pending")
                    and job.attempt_count < job.max_attempts
                ):
                    allowed, _destination_ids = policy_checker(job)
                    if allowed and not skip_without_runner(job):
                        candidate_jobs.append(job)
            if not candidate_jobs:
                return DrainOutcome(exit_code=0, no_candidates=True)
            refusals = [
                f"job {job.id}: {reason}"
                for job in candidate_jobs
                if (reason := _job_refusal(job, context_length)) is not None
            ]
            if refusals:
                raise DrainConfigError("no job was claimed; " + "; ".join(refusals))
            harbor_jobs = [int(job.id) for job in candidate_jobs if job.target_mode == "container"]
            if harbor_jobs and not old_proxies_gone:
                raise DrainExecutionError(OLD_PROXY_LEFT)
            if harbor_jobs:
                find_harbor()
            package_jobs = any(check_job_agent_network(job) for job in candidate_jobs)
            gate: _ContainerJobGate | None = None
            if "container" in runners:
                gate = _ContainerJobGate(
                    store=store,
                    policy_checker=policy_checker,
                    context_length=context_length,
                    harbor_checked=bool(harbor_jobs),
                    accepted=harbor_jobs,
                    package_proxy=package_jobs,
                    old_proxies_gone=old_proxies_gone,
                )
            policy_checker = _skip_refused_jobs(
                policy_checker,
                context_length,
                frozenset(runners),
                gate,
                warn,
                warned_without_runner,
            )

            docker_runners = {
                mode: runner
                for mode, runner in runners.items()
                if getattr(runner, "requires_docker", False)
            }
            pinned_by_job: dict[int, PinnedImage] = {}
            if docker_runners:
                effective_config = docker_config
                if effective_config is None:
                    for runner in docker_runners.values():
                        candidate_config = getattr(runner, "docker_config", None)
                        if isinstance(candidate_config, DockerIsolationConfig):
                            effective_config = candidate_config
                            break
                if effective_config is None:
                    effective_config = DockerIsolationConfig()
                effective_config = replace(effective_config)
                docker_jobs = [job for job in candidate_jobs if job.target_mode in docker_runners]
                requested_proxy_image = (proxy_image or DEFAULT_PROXY_IMAGE).strip()
                # The default image serves repo jobs and the isolation probe, which needs
                # Python: the image of a Harbor task may have none, that of the proxy has it.
                default_jobs = [job for job in docker_jobs if job.target_mode != "container"]
                if task_image is not None:
                    effective_config = replace(
                        effective_config, default_task_image=task_image.strip()
                    )
                elif effective_config.default_task_image is None:
                    job_images: list[str] = []
                    for job in default_jobs:
                        raw_image = getattr(job, "docker_image", None)
                        if isinstance(raw_image, str) and raw_image.strip():
                            job_images.append(raw_image.strip())
                    if docker_jobs and not default_jobs:
                        effective_config = replace(
                            effective_config, default_task_image=requested_proxy_image
                        )
                    elif default_jobs and len(job_images) == len(default_jobs):
                        effective_config = replace(
                            effective_config, default_task_image=job_images[0]
                        )
                    else:
                        effective_config = replace(
                            effective_config, default_task_image=DEFAULT_TASK_IMAGE
                        )
                pinned_cache: dict[tuple[Any, ...], PinnedImage] = {}

                def pin_job_image(job: JobRecord) -> PinnedImage:
                    """Pin the job's local image and check its agent binary against it."""
                    image_ref = _job_image(job) or effective_config.default_task_image
                    if not isinstance(image_ref, str) or not image_ref.strip():
                        raise RunnerUnavailableError(
                            "a local task image is required for repo jobs (job image or "
                            "--task-image); no image is pulled"
                        )
                    platform = getattr(job, "docker_platform", None)
                    expected_digest = getattr(job, "image_digest", None)
                    cache_key = (image_ref.strip(), platform, expected_digest)
                    pinned = pinned_cache.get(cache_key)
                    if pinned is None:
                        pinned = _docker_symbol("inspect_and_pin_image", inspect_and_pin_image)(
                            image_ref.strip(),
                            platform=platform,
                            docker_bin=effective_config.docker_bin,
                            expected_digest=expected_digest,
                            extra_secret_envs=child_secrets,
                        )
                        pinned_cache[cache_key] = pinned
                    for digest in other_task_images(job) if job.target_mode == "container" else ():
                        # The other containers of a Harbor task and its verifier.
                        other_key = (digest, platform, digest)
                        if other_key not in pinned_cache:
                            pinned_cache[other_key] = _docker_symbol(
                                "inspect_and_pin_image", inspect_and_pin_image
                            )(
                                digest,
                                platform=platform,
                                docker_bin=effective_config.docker_bin,
                                expected_digest=digest,
                                extra_secret_envs=child_secrets,
                            )
                    _validate_job_agent_binary(job, pinned)
                    return pinned

                for job in docker_jobs:
                    pinned_by_job[int(job.id)] = pin_job_image(job)
                if gate is not None and "container" in docker_runners:
                    gate.pin = pin_job_image

                pinned_proxy = _docker_symbol("inspect_and_pin_image", inspect_and_pin_image)(
                    requested_proxy_image,
                    docker_bin=effective_config.docker_bin,
                    extra_secret_envs=secrets,
                )

                kev_destinations: list[Destination] = [chosen_kev] if chosen_kev is not None else []
                targets = _build_proxy_targets(
                    # The addresses of a billed instance are known after its launch.
                    selected_destinations if dynamic_provider is None else (),
                    kev_destinations,
                    endpoint_url=normalized_endpoint_url,
                    endpoint_port=endpoint_port,
                    effective_kev=effective_kev,
                    check_cache=check_cache,
                )
                if dynamic_provider is not None:
                    targets = replace(targets, approved_upstream_addrs=PREFLIGHT_UPSTREAM_ADDRS)

                def make_session(extra_secrets: Iterable[str]) -> Any:
                    try:
                        return _docker_symbol("DrainProxySession", DrainProxySession)(
                            upstream_url=normalized_endpoint_url,
                            api_key=upstream_api_key or "",
                            drain_id=None,
                            tag="queue",
                            batch_id=_proxy_mark(paths),
                            proxy_image=pinned_proxy.digest,
                            config=effective_config,
                            approved_upstream_addrs=targets.approved_upstream_addrs,
                            approved_kev_upstream_addrs=targets.approved_kev_upstream_addrs,
                            kev_upstream_url=targets.kev_upstream_url,
                            allow_local_upstream=targets.allow_local_upstream,
                            extra_secret_envs=tuple(extra_secrets),
                        )
                    except (TypeError, ValueError) as exc:
                        raise DrainConfigError(str(exc)) from None

                def start_session(session: Any, *, stop_after_failure: bool = True) -> None:
                    def stop() -> None:
                        if stop_after_failure:
                            stop_proxy_quietly(session)

                    try:
                        session.start()
                    except (KeyboardInterrupt, SystemExit):
                        stop()
                        raise
                    except RunnerUnavailableError:
                        stop()
                        raise
                    except (ValueError, ProviderConfigError) as exc:
                        stop()
                        raise DrainConfigError(str(exc)) from None
                    except Exception as exc:
                        stop()
                        raise RunnerUnavailableError(
                            f"failed to start isolated proxy sidecar: {exc}"
                        ) from None

                if old_proxies_gone is None:
                    # Repo and image only: remove old marked proxies after the jobs were
                    # accepted and before this drain starts its own proxy or preflight.
                    try:
                        old_proxies_gone = remove_old_proxies()
                    except Exception:
                        old_proxies_gone = False
                        warn("it is not confirmed that the proxy of an earlier drain is gone")
                proxy_started = False
                try:
                    preflight: IsolationPreflight = _docker_symbol(
                        "preflight_strict_isolation", preflight_strict_isolation
                    )(
                        config=effective_config,
                        proxy_container=None,
                        extra_secret_envs=secrets,
                    )
                except RunnerUnavailableError as exc:
                    if "requires an authenticated proxy container" not in str(exc):
                        raise
                    proxy_session = make_session(secrets)
                    start_session(proxy_session)
                    proxy_started = True
                    stop_if_signalled()
                    try:
                        preflight = _docker_symbol(
                            "preflight_strict_isolation", preflight_strict_isolation
                        )(
                            config=effective_config,
                            proxy_container=proxy_session.proxy_container_name,
                            extra_secret_envs=secrets,
                        )
                    except BaseException:
                        stop_proxy_quietly(proxy_session)
                        proxy_session = None
                        raise
                effective_config = replace(
                    effective_config,
                    gateway_mode_ipv4_isolated=bool(preflight.gateway_mode_ipv4_isolated),
                )
                if proxy_session is not None:
                    try:
                        proxy_session.config = effective_config
                    except Exception:
                        pass
                stop_if_signalled()
                if dynamic_provider is not None and proxy_session is not None:
                    stop_proxy_quietly(proxy_session)
                    proxy_session = None
                    proxy_started = False
                # Read before the provider starts, so that it never waits for this.
                docker_memory = _docker_total_memory(effective_config, secrets)
                try:
                    provider = create_provider()
                except ProviderConfigError as exc:
                    raise DrainConfigError(str(exc)) from None
                except (KeyboardInterrupt, SystemExit):
                    raise
                except ProviderError as exc:
                    raise DrainExecutionError(str(exc)) from exc
                except Exception as exc:
                    raise DrainExecutionError(f"provider creation failed: {exc}") from exc
                secret_names = _provider_secret_names(provider)
                merged_secrets = list(dict.fromkeys([*secrets, *secret_names]))
                child_secrets = tuple(merged_secrets)
                if proxy_session is not None:
                    existing_secrets = tuple(getattr(proxy_session, "extra_secret_envs", ()) or ())
                    if any(name not in existing_secrets for name in merged_secrets):
                        stop_proxy_quietly(proxy_session)
                        proxy_session = None
                        proxy_started = False
                    else:
                        updater = getattr(proxy_session, "add_extra_secret_envs", None)
                        if callable(updater):
                            updater(secret_names)
                if dynamic_provider is not None:
                    instance = start_instance()
                    targets = replace(
                        targets,
                        approved_upstream_addrs=tuple(
                            _format_pinned_address(address, DYNAMIC_DESTINATION_PORT)
                            for address in launched_addresses
                        ),
                    )
                if proxy_session is None:
                    # Started below, once the provider is ready and the limits are known.
                    proxy_session = make_session(merged_secrets)
                    try:
                        proxy_session.config = effective_config
                    except Exception:
                        pass

                if package_jobs and "container" in docker_runners:
                    # Started last, when the limit of parallel attempts is known.
                    package_session = _docker_symbol("PackageProxySession", PackageProxySession)(
                        proxy_image=pinned_proxy.digest,
                        batch_id=_proxy_mark(paths),
                        config=effective_config,
                        extra_secret_envs=tuple(merged_secrets),
                    )

                def runtime_update(request: Any, update: Mapping[str, Any]) -> None:
                    payload = dict(update)
                    metadata = payload.get("runner_metadata_json")
                    if isinstance(metadata, Mapping) and proxy_session is not None:
                        proxy_name = getattr(proxy_session, "proxy_container_name", None)
                        if isinstance(proxy_name, str) and proxy_name.strip():
                            enriched = dict(metadata)
                            enriched.setdefault("proxy_container", proxy_name.strip())
                            payload["runner_metadata_json"] = enriched
                    store.update_attempt_runtime(
                        request.job.id,
                        request.attempt.attempt_no,
                        **payload,
                    )

                def configure_runners(config: DockerIsolationConfig) -> None:
                    for runner in {id(item): item for item in docker_runners.values()}.values():
                        configure = getattr(runner, "configure_docker", None)
                        if not callable(configure):
                            continue
                        try:
                            configure(
                                proxy_session,
                                docker_config=config,
                                task_image=config.default_task_image,
                                on_runtime_update=runtime_update,
                                **(
                                    {}
                                    if package_session is None
                                    else {"package_session": package_session}
                                ),
                            )
                        except (TypeError, ValueError) as exc:
                            raise DrainConfigError(str(exc)) from None

                configure_runners(effective_config)

                applied_secret_ids: set[int] = set()
                for runner in runners.values():
                    if id(runner) in applied_secret_ids or not merged_secrets:
                        continue
                    applied_secret_ids.add(id(runner))
                    updater = getattr(runner, "add_extra_secret_envs", None)
                    if callable(updater):
                        updater(merged_secrets)
                if merged_secrets:
                    updater = getattr(proxy_session, "add_extra_secret_envs", None)
                    if callable(updater):
                        updater(merged_secrets)
                provider_open = True
                if plan is not None:
                    model_name = plan.served_model_name
                    limit_decision = decide_limit(model_name, instance.gpu_type)
                else:
                    model_name = _served_model_name(_prepare_provider(provider))
                    limit_decision = decide_limit(model_name)
                limit = limit_decision.limit
                memory_message = memory_warning(limit, effective_config.memory, docker_memory)
                if memory_message is not None:
                    warn(memory_message)
                task_memory = [
                    size
                    for size in (_task_memory(job, effective_config.memory) for job in docker_jobs)
                    if size is not None
                ]
                memory_message = task_memory_warning(limit, task_memory, docker_memory)
                if memory_message is not None:
                    warn(memory_message)
                if model_name is not None or context_budget is not None:
                    effective_config = replace(
                        effective_config, model_name=model_name, context_budget=context_budget
                    )
                    try:
                        proxy_session.config = effective_config
                    except Exception:
                        pass
                    configure_runners(effective_config)
                pids_limit = proxy_pids_limit_for(limit)
                if proxy_started and pids_limit > getattr(
                    proxy_session, "proxy_pids_limit", vllm_proxy.DEFAULT_PIDS_LIMIT
                ):
                    # The preflight needed a proxy before the limits were known.
                    stop_proxy_quietly(proxy_session)
                    proxy_started = False
                if not proxy_started:
                    proxy_session.proxy_pids_limit = pids_limit
                    start_session(proxy_session)
                    stop_if_signalled()
                if package_session is not None:
                    package_session.config = effective_config
                    package_session.max_attempts = limit
                    # The pod is up: shut_down() ends it first and stops the relay after it.
                    start_session(package_session, stop_after_failure=False)
                    stop_if_signalled()
            else:
                try:
                    provider = create_provider()
                except ProviderConfigError as exc:
                    raise DrainConfigError(str(exc)) from None
                except (KeyboardInterrupt, SystemExit):
                    raise
                except ProviderError as exc:
                    raise DrainExecutionError(str(exc)) from exc
                except Exception as exc:
                    raise DrainExecutionError(f"provider creation failed: {exc}") from exc
                provider_open = True
                if plan is not None:
                    instance = start_instance()
                    model_name = plan.served_model_name
                    limit_decision = decide_limit(model_name, instance.gpu_type)
                else:
                    model_name = _served_model_name(_prepare_provider(provider))
                    limit_decision = decide_limit(model_name)
                limit = limit_decision.limit
                merged_secrets = list(dict.fromkeys([*secrets, *_provider_secret_names(provider)]))
                child_secrets = tuple(merged_secrets)
                if merged_secrets:
                    applied_secret_ids = set()
                    for runner in runners.values():
                        if id(runner) in applied_secret_ids:
                            continue
                        applied_secret_ids.add(id(runner))
                        updater = getattr(runner, "add_extra_secret_envs", None)
                        if callable(updater):
                            updater(merged_secrets)

            if old_proxies_gone is None:
                old_proxies_gone = True

            # Pin only now that nothing before the claim can stop this drain.
            for job in candidate_jobs:
                pinned_image = pinned_by_job.get(int(job.id))
                if pinned_image is not None and job.image_digest is None and job.attempt_count == 0:
                    store.update_job(int(job.id), image_digest=pinned_image.digest)
            stop_if_signalled()

            if managed is not None:
                assert managed.drain_id is not None
                drain_id = managed.drain_id
            else:
                drain_id = store.record_drain_run(
                    status="running",
                    resource_status="none",
                    started_at=utc_now(),
                    provider_name=provider_key,
                )
            scheduler = _AttemptScheduler(
                store=store,
                paths=paths,
                runners=runners,
                drain_id=drain_id,
                limit=limit,
                policy_checker=policy_checker,
                reclaim=reclaim_hook,
                model_name=model_name,
                managed=managed,
                before_claim=None if gate is None else gate.check_new_jobs,
                signals=endpoint_signals,
                reconcile_policy=reconcile_policy,
            )
            processed = failed = claimed = 0
            interrupted = False
            drain_error = False
            endpoint_stop_reason: str | None = None
            try:
                scheduler.run()
                processed, failed, claimed = scheduler.counts()
                if managed is not None:
                    release_provider()
                    if managed.signals.sigterm:
                        raise DrainStop(STOP_SIGTERM)
                elif endpoint_signals is not None and endpoint_signals.sigterm:
                    raise DrainStop(STOP_SIGTERM)
            except BaseException as exc:
                endpoint_sigterm = (
                    managed is None and isinstance(exc, DrainStop) and exc.reason == STOP_SIGTERM
                )
                if endpoint_sigterm:
                    endpoint_stop_reason = STOP_SIGTERM
                    scheduler.note_stop_reason(STOP_SIGTERM)
                interrupted = isinstance(exc, KeyboardInterrupt) or endpoint_sigterm
                drain_error = not interrupted
                if managed is not None:
                    managed.note_exit(exc)
                # (1) Notify only.  (2) Release the provider: nothing before this
                # point waits for a worker or for Docker.  (3) Wait with a deadline
                # and record; the proxy stops in the outer finally.
                _retry_on_interrupt(scheduler.signal_stop)
                try:
                    release_provider()
                except (DrainExecutionError, KeyboardInterrupt) as release_exc:
                    exc.add_note(str(release_exc) or "provider shutdown was interrupted")
                _retry_on_interrupt(lambda: scheduler.finish_stop(WORKER_STOP_TIMEOUT_SECONDS))
                processed, failed, claimed = counts = scheduler.counts()
                raise
            finally:
                status = (
                    "interrupted"
                    if interrupted
                    else ("failed" if (failed or drain_error) else "completed")
                )
                summary: dict[str, Any] = {
                    "processed": processed,
                    "failed": failed,
                    "claimed": claimed,
                }
                details = {
                    **summary,
                    "drain_id": drain_id,
                    "status": status,
                    "concurrency": limit,
                    "concurrency_source": limit_decision.source,
                    "model_name": model_name,
                    "context_budget": context_budget,
                }
                if (
                    concurrency is not None
                    or docker_concurrency is not None
                    or limit_decision.source != SOURCE_DEFAULT
                ):
                    summary["concurrency"] = limit
                extra: dict[str, Any] = {}
                if managed is not None:
                    if managed.exit_status != "completed":
                        status = managed.exit_status
                    elif managed.failure is not None:
                        status = "failed"
                    summary["provider"] = managed.summary()
                    details |= {
                        "status": status,
                        "stop_reason": managed.stop_reason,
                        "provider": summary["provider"],
                    }
                    extra = {
                        "stop_reason": managed.stop_reason,
                        "total_cost_usd": managed.estimated_cost_usd(),
                    }
                elif endpoint_stop_reason is not None:
                    details["stop_reason"] = endpoint_stop_reason
                    extra = {"stop_reason": endpoint_stop_reason}

                def record_drain() -> None:
                    # A run that was cut may already have committed the row.
                    if store.get_drain_run(drain_id).status == "running":
                        store.finish_drain_run(
                            drain_id, status=status, summary_json=summary, **extra
                        )
                    _write_drain_summary(paths, drain_id, details)

                cut = _retry_on_interrupt(record_drain)
                if cut is not None:
                    raise cut
            return DrainOutcome(
                exit_code=1 if failed else 0,
                processed=processed,
                failed=failed,
                claimed=claimed,
                drain_id=drain_id,
                concurrency=limit,
            )
        except BaseException as exc:
            if managed is not None:
                managed.note_exit(exc)
            raise
        finally:
            shut_down()
    except DrainStop as stop:
        processed, failed, claimed = counts
        return DrainOutcome(
            exit_code=stop.exit_code,
            processed=processed,
            failed=failed,
            claimed=claimed,
            drain_id=managed.drain_id if managed is not None else drain_id,
            stop_reason=stop.reason,
        )
    finally:
        try:
            if managed is not None:
                # Does nothing when shut_down() came to its end.
                try:
                    _retry_on_interrupt(managed.close)
                finally:
                    _retry_on_interrupt(managed.signals.restore)
            elif endpoint_signals is not None:
                _retry_on_interrupt(endpoint_signals.restore)
        finally:
            lock.release()


__all__ = [
    "DrainConfigError",
    "DrainError",
    "DrainExecutionError",
    "DrainOutcome",
    "build_policy_checker",
    "effective_concurrency",
    "preflight_runners",
    "proxy_pids_limit_for",
    "resolve_drain_provider",
    "run_drain",
]
