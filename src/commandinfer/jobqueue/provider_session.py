"""One billed instance of ``queue drain``: limits, launch, watchdog and proof of termination.

Only the main thread touches SQLite and files. The watchdog thread only asks the provider,
so a Docker or SQLite call that never returns cannot keep a pod running (Issue #54).
"""

from __future__ import annotations

import http.client
import io
import json
import logging
import math
import os
import secrets
import shlex
import signal
import socket
import ssl
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

from commandinfer import DEFAULT_USER_AGENT, vllm_proxy
from commandinfer.config import apply_vllm_overrides, load_model_config
from commandinfer.jobqueue.lock import QueueLock, QueuePaths, require_queue_lock
from commandinfer.jobqueue.policy import ConnectionTarget
from commandinfer.jobqueue.store import DrainRecord, SqliteQueueStore
from commandinfer.providers.base import (
    MANAGEMENT_SECRET_ENV_NAMES,
    AuthenticationError,
    HealthCheckTimeoutError,
    InstanceInfo,
    ProviderConfigError,
    ProvisionError,
    ProvisionOutcomeUnknownError,
)
from commandinfer.providers.runpod import (
    DEFAULT_MAX_HEALTH_AUTH_ERRORS,
    RUNPOD_CONSOLE_PODS_URL,
    get_effective_hourly_rate,
    load_runpod_rate_overrides,
    resolve_gpu_type_id,
)
from commandinfer.vllm_proxy import _PinnedHTTPSConnection

logger = logging.getLogger(__name__)

DEFAULT_MAX_RUNTIME_SECONDS = 3600
# Above this a limit is a typing error; much larger values do not fit a date or SQLite.
MAX_LIMIT_SECONDS = 365 * 24 * 3600
MAX_CONSECUTIVE_ERRORS_LIMIT = 1_000_000
DEFAULT_TERMINATION_GRACE_SECONDS = 120
# One termination and one check can take about this long.
MIN_TERMINATION_GRACE_SECONDS = 60
DEFAULT_MAX_CONSECUTIVE_ERRORS = 5
DEFAULT_STARTUP_TIMEOUT_SECONDS = 240
MAX_HEALTH_FAILURES = 3
HEALTH_CHECK_INTERVAL_SECONDS = 15.0
READY_POLL_SECONDS = 5.0
HEALTH_REQUEST_TIMEOUT_SECONDS = 10.0
# With time to spare, the first address does not use the whole wait before the next is tried.
MIN_ADDRESS_CONNECT_SECONDS = 2.0
# UTC is compared this often: the monotonic clock stops while a Mac sleeps.
POLL_SECONDS = 2.0
CONFIRM_TIMEOUT_SECONDS = 30.0
TERMINATE_RETRY_SECONDS = 2.0
# When the deadline has already passed (the machine slept), keep trying for this long.
OVERDUE_TERMINATION_SECONDS = 60.0
LOOKUP_ATTEMPTS = 3
LOOKUP_INTERVAL_SECONDS = 3.0
MAX_INTERRUPTED_RECORDS = 100
# A pod may be missing from the lists just after its create request.
ORPHAN_ABSENCE_SECONDS = 120.0
# Both must list no pod before a create request without a known ID counts as "no pod".
ORPHAN_LOOKUP_ROUTES = frozenset({"rest", "graphql"})

STOP_SIGTERM = "sigterm"
STOP_SIGINT = "sigint"
STOP_ERROR = "error"
STOP_IDLE = "idle_timeout"
STOP_ERRORS = "max_consecutive_errors"
STOP_HEALTH = "health_check"
LIMIT_RUNTIME = "max_runtime"
LIMIT_BUDGET = "max_budget_usd"


class DrainError(RuntimeError):
    """Base error for the drain control loop."""

    exit_code = 1


class DrainConfigError(DrainError):
    """Invalid provider, runner, destination or configuration (exit 2)."""

    exit_code = 2


class DrainExecutionError(DrainError):
    """A drain step failed while executing (exit 1)."""

    exit_code = 1


class DrainStop(Exception):
    """A limit or SIGTERM ends the drain; not an error of a step."""

    def __init__(self, reason: str) -> None:
        super().__init__(f"the drain was stopped: {reason}")
        self.reason = reason
        self.exit_code = 143 if reason == STOP_SIGTERM else 1


class WakeSignal:
    """An auto-reset event whose ``set`` is safe inside a signal handler.

    ``threading.Event.set`` takes a lock that the interrupted thread may already hold.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._lock.acquire()

    def set(self) -> None:
        try:
            self._lock.release()
        except RuntimeError:
            pass  # already set

    def wait(self, timeout: float | None = None) -> bool:
        """Return True and reset when set; False when ``timeout`` seconds passed."""
        return self._lock.acquire(timeout=-1 if timeout is None else max(0.0, timeout))


class DrainClock:
    """Every clock and every wait of a billed drain, replaceable in tests."""

    def monotonic(self) -> float:
        return time.monotonic()

    def utc(self) -> datetime:
        return datetime.now(timezone.utc)

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)

    def wait(self, wake: WakeSignal, timeout: float | None) -> bool:
        return wake.wait(timeout)


class _Deadline:
    """One monotonic deadline shared by every phase of a health request."""

    def __init__(self, timeout: float) -> None:
        self._expires = time.monotonic() + timeout

    def remaining(self) -> float:
        return self._expires - time.monotonic()

    def socket_timeout(self) -> float:
        remaining = self.remaining()
        if remaining <= 0:
            raise TimeoutError("the health check timed out")
        return remaining


def _close_quietly(sock: Any) -> None:
    try:
        sock.close()
    except Exception:
        pass


class _DeadlineRawIO(io.RawIOBase):
    def __init__(self, sock: _DeadlineSocket) -> None:
        self._sock = sock

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        return self._sock.recv_into(buffer)


class _DeadlineSocket:
    """A socket whose timeout is the remaining deadline before every send and read."""

    def __init__(self, sock: Any, deadline: _Deadline) -> None:
        self._sock = sock
        self._deadline = deadline

    def settimeout(self, timeout: float | None) -> None:
        self._sock.settimeout(timeout)

    def gettimeout(self) -> float | None:
        return self._sock.gettimeout()

    def sendall(self, data: Any, flags: int = 0) -> None:
        del flags
        self._sock.settimeout(self._deadline.socket_timeout())
        self._sock.sendall(data)

    def recv(self, bufsize: int, flags: int = 0) -> bytes:
        self._sock.settimeout(self._deadline.socket_timeout())
        return self._sock.recv(bufsize, flags)

    def recv_into(self, buffer: Any, nbytes: int = 0, flags: int = 0) -> int:
        self._sock.settimeout(self._deadline.socket_timeout())
        if nbytes:
            return self._sock.recv_into(buffer, nbytes, flags)
        return self._sock.recv_into(buffer)

    def makefile(self, mode: str = "rb", *args: Any, **kwargs: Any) -> Any:
        if mode != "rb":
            return self._sock.makefile(mode, *args, **kwargs)
        return io.BufferedReader(_DeadlineRawIO(self))

    def close(self) -> None:
        self._sock.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._sock, name)


class _DeadlineHTTPSConnection(_PinnedHTTPSConnection):
    """A pinned HTTPS connection whose connect, TLS, send and receive share one deadline."""

    def __init__(
        self,
        host: str,
        port: int,
        *,
        pinned_addrs: tuple[tuple[str, int], ...],
        timeout: float,
        context: ssl.SSLContext,
        deadline: _Deadline,
    ) -> None:
        super().__init__(host, port, pinned_addrs=pinned_addrs, timeout=timeout, context=context)
        self._deadline = deadline

    def connect(self) -> None:
        last_error: OSError | None = None
        raw: socket.socket | None = None
        addresses = self._pinned_addrs
        for index, address in enumerate(addresses):
            left = self._deadline.remaining()
            if left <= 0:
                raise TimeoutError("the health check timed out")
            untried = len(addresses) - index
            # A short remainder goes to the first address; a long wait is shared.
            timeout = min(left, max(MIN_ADDRESS_CONNECT_SECONDS, left / untried))
            try:
                raw = vllm_proxy._connect_pinned_socket((address,), timeout)
                break
            except OSError as exc:
                last_error = exc
                if self._deadline.remaining() <= 0:
                    raise
        if raw is None:
            if last_error is not None:
                raise last_error
            raise OSError("no approved upstream address")
        try:
            raw.settimeout(self._deadline.socket_timeout())
            ssl_sock = self._context.wrap_socket(
                raw, server_hostname=self.host, do_handshake_on_connect=False
            )
        except BaseException:
            _close_quietly(raw)
            raise
        try:
            ssl_sock.settimeout(self._deadline.socket_timeout())
            ssl_sock.do_handshake()
        except BaseException:
            _close_quietly(ssl_sock)
            self.sock = None
            raise
        self.sock = _DeadlineSocket(ssl_sock, self._deadline)


def request_status(
    target: ConnectionTarget, path: str, headers: Mapping[str, str], *, timeout: float
) -> int:
    """GET ``path`` of the verified target and return the HTTP status.

    It connects only to the verified addresses, checks the certificate with the usual CAs
    against the host name, and follows neither a proxy from the environment nor a redirect.
    The headers, which hold the key, are sent only after that check.  Connecting, the TLS
    handshake, sending and receiving all share one deadline.
    """
    deadline = _Deadline(timeout)
    connection = _DeadlineHTTPSConnection(
        target.host,
        target.port,
        pinned_addrs=tuple((address, target.port) for address in target.allowed_ips),
        timeout=timeout,
        context=httpx.create_ssl_context(),
        deadline=deadline,
    )
    try:
        connection.connect()
        connection.sock.settimeout(deadline.socket_timeout())
        connection.request("GET", path, headers=dict(headers))
        connection.sock.settimeout(deadline.socket_timeout())
        return connection.getresponse().status
    finally:
        connection.close()


@dataclass(frozen=True)
class LaunchOptions:
    """What the user asked for; :func:`plan_launch` checks it before anything is started."""

    model_config: str
    gpu_type: str | None = None
    cloud_type: str = "SECURE"
    volume_id: str | None = None
    vllm_overrides: Mapping[str, Any] = field(default_factory=dict)
    startup_timeout_seconds: float | None = None
    max_runtime_seconds: float = DEFAULT_MAX_RUNTIME_SECONDS
    max_budget_usd: float | None = None
    fixed_cost_usd: float = 0.0
    termination_grace_seconds: float = DEFAULT_TERMINATION_GRACE_SECONDS
    idle_timeout_seconds: float | None = None
    max_consecutive_errors: int = DEFAULT_MAX_CONSECUTIVE_ERRORS

    def __post_init__(self) -> None:
        for option, value in (
            ("--config", self.model_config),
            ("--gpu", self.gpu_type),
            ("--volume-id", self.volume_id),
        ):
            if value is not None and not value.strip():
                raise DrainConfigError(f"{option} must not be empty")


@dataclass(frozen=True)
class LaunchPlan:
    options: LaunchOptions
    gpu_types: tuple[str, ...]
    # GPU type -> (USD per hour, where the rate comes from)
    rates: Mapping[str, tuple[float, str]]
    limit_seconds: float
    limit_source: str
    startup_timeout_seconds: float
    served_model_name: str

    @property
    def highest_rate(self) -> tuple[float, str]:
        return max(self.rates.values())

    def budget_seconds(self, hourly_rate: float) -> float | None:
        budget = self.options.max_budget_usd
        if budget is None:
            return None
        return (budget - self.options.fixed_cost_usd) / hourly_rate * 3600.0


def _is_number(value: Any, *, minimum: float, exclusive: bool = False) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        if not math.isfinite(value):
            return False
    except OverflowError:
        return False  # an integer that no float can hold
    return value > minimum if exclusive else value >= minimum


def plan_launch(options: LaunchOptions) -> LaunchPlan:
    """Check the limits and every candidate GPU's rate; raise ``DrainConfigError`` (exit 2)."""
    grace = options.termination_grace_seconds
    if not _is_number(options.max_runtime_seconds, minimum=0, exclusive=True):
        raise DrainConfigError("--max-runtime must be a finite, positive number of seconds")
    if options.max_runtime_seconds > MAX_LIMIT_SECONDS:
        raise DrainConfigError(f"--max-runtime must be at most {MAX_LIMIT_SECONDS} seconds")
    if not _is_number(grace, minimum=MIN_TERMINATION_GRACE_SECONDS):
        raise DrainConfigError(
            f"--termination-grace-seconds must be at least {MIN_TERMINATION_GRACE_SECONDS}: "
            "the pod must be terminated and confirmed gone within it"
        )
    if not _is_number(options.fixed_cost_usd, minimum=0):
        raise DrainConfigError("--fixed-cost-usd must be a finite number of 0 or more")
    budget = options.max_budget_usd
    if budget is not None:
        if not _is_number(budget, minimum=0, exclusive=True):
            raise DrainConfigError("--max-budget-usd must be a finite, positive number")
        if budget <= options.fixed_cost_usd:
            raise DrainConfigError("--max-budget-usd must be higher than --fixed-cost-usd")
    idle = options.idle_timeout_seconds
    if idle is not None and not _is_number(idle, minimum=0, exclusive=True):
        raise DrainConfigError("--idle-timeout must be a finite, positive number of seconds")
    if idle is not None and idle > MAX_LIMIT_SECONDS:
        raise DrainConfigError(f"--idle-timeout must be at most {MAX_LIMIT_SECONDS} seconds")
    errors = options.max_consecutive_errors
    if isinstance(errors, bool) or not isinstance(errors, int) or errors < 0:
        raise DrainConfigError("--max-consecutive-errors must be an integer of 0 or more")
    if errors > MAX_CONSECUTIVE_ERRORS_LIMIT:
        raise DrainConfigError(
            f"--max-consecutive-errors must be at most {MAX_CONSECUTIVE_ERRORS_LIMIT}"
        )

    try:
        config = apply_vllm_overrides(
            load_model_config(options.model_config), options.vllm_overrides or None
        )
        overrides = load_runpod_rate_overrides()
    except (FileNotFoundError, ValueError) as exc:
        raise DrainConfigError(str(exc)) from None
    hardware = config.get("hardware") or {}
    runtime = config.get("runtime") or {}
    model = config.get("model") or {}
    primary = options.gpu_type or hardware.get("recommended_gpu") or "NVIDIA L40S"
    names = [primary, *(hardware.get("fallback_gpus") or [])]
    gpu_types = tuple(dict.fromkeys(resolve_gpu_type_id(str(name)) for name in names))
    tier = options.cloud_type.strip().upper()
    rates: dict[str, tuple[float, str]] = {}
    for gpu_type in gpu_types:
        rate = get_effective_hourly_rate(gpu_type, tier)
        if rate is None or not math.isfinite(rate) or rate <= 0:
            raise DrainConfigError(
                f"the hourly rate of GPU {gpu_type!r} ({tier}) is unknown; add it to rates.yaml"
            )
        source = "rates.yaml" if gpu_type in (overrides.get(tier) or {}) else "built-in"
        rates[gpu_type] = (rate, source)

    startup = options.startup_timeout_seconds
    if startup is None:
        startup = runtime.get("startup_timeout_seconds", DEFAULT_STARTUP_TIMEOUT_SECONDS)
    if not _is_number(startup, minimum=0, exclusive=True):
        raise DrainConfigError("the startup timeout must be a finite, positive number of seconds")
    served = model.get("served_model_name") or model.get("id")
    if not served:
        raise DrainConfigError("the model config has no model.id")

    limit, source = float(options.max_runtime_seconds), LIMIT_RUNTIME
    if budget is not None:
        # Which GPU will be free is not known yet, so the highest rate decides.
        rate = max(rates.values())[0]
        affordable = (budget - options.fixed_cost_usd) / rate * 3600.0
        if affordable < limit:
            limit, source = affordable, LIMIT_BUDGET
    if limit <= grace:
        raise DrainConfigError(
            f"--{source.replace('_', '-')} allows {limit:.0f}s, which is not longer than the "
            f"termination grace of {grace:.0f}s"
        )
    return LaunchPlan(
        options=options,
        gpu_types=gpu_types,
        rates=rates,
        limit_seconds=limit,
        limit_source=source,
        startup_timeout_seconds=float(startup),
        served_model_name=str(served),
    )


class BillingDeadline:
    """Time since billing started, by the clock that ran further; it never gets longer."""

    def __init__(self, clock: DrainClock, limit_seconds: float) -> None:
        self._clock = clock
        self._start_monotonic = clock.monotonic()
        self.started_at = clock.utc()
        self.limit_seconds = limit_seconds

    def elapsed(self) -> float:
        return max(
            self._clock.monotonic() - self._start_monotonic,
            (self._clock.utc() - self.started_at).total_seconds(),
        )

    def remaining(self) -> float:
        return self.limit_seconds - self.elapsed()

    def shorten(self, limit_seconds: float) -> bool:
        if limit_seconds >= self.limit_seconds:
            return False
        self.limit_seconds = limit_seconds
        return True

    @property
    def deadline_at(self) -> datetime:
        return self.started_at + timedelta(seconds=self.limit_seconds)


class SignalGuard:
    """SIGTERM only leaves a mark; SIGINT raises, but not inside :meth:`shield`."""

    def __init__(self, wake: WakeSignal, *, sigint: bool = True) -> None:
        self._wake = wake
        self._watch_sigint = sigint
        self._depth = 0
        self._pending = False
        self._previous: dict[int, Any] = {}
        self.sigint = False
        self.sigterm = False

    @property
    def wake(self) -> WakeSignal:
        return self._wake

    def install(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return
        handlers: list[tuple[int, Any]] = []
        if self._watch_sigint:
            handlers.append((signal.SIGINT, self._on_sigint))
        handlers.append((signal.SIGTERM, self._on_sigterm))
        for number, handler in handlers:
            previous = signal.getsignal(number)
            if previous is signal.SIG_IGN:
                continue  # e.g. a background job: the shell asked to ignore it
            self._previous[number] = previous
            signal.signal(number, handler)

    def restore(self) -> None:
        for number, previous in list(self._previous.items()):
            signal.signal(number, signal.SIG_DFL if previous is None else previous)
            del self._previous[number]

    def _on_sigterm(self, signum: int, frame: Any) -> None:
        self.sigterm = True
        self._wake.set()

    def _on_sigint(self, signum: int, frame: Any) -> None:
        self.sigint = True
        self._wake.set()
        if self._depth == 0:
            raise KeyboardInterrupt
        self._pending = True

    def defer_interrupt(self) -> None:
        """Keep a KeyboardInterrupt that was caught inside a shield."""
        self.sigint = True
        self._pending = True

    @contextmanager
    def shield(self) -> Iterator[None]:
        """Hold SIGINT back until the block ends; an error of the block goes first."""
        self._depth += 1
        try:
            yield
        finally:
            self._depth -= 1
        if self._depth == 0 and self._pending:
            self._pending = False
            raise KeyboardInterrupt


def _timestamp(value: datetime) -> str:
    return value.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _escaped_secret_forms(secret: str) -> set[str]:
    forms = {
        secret,
        repr(secret)[1:-1],
        ascii(secret)[1:-1],
        json.dumps(secret)[1:-1],
        json.dumps(secret, ensure_ascii=False)[1:-1],
    }
    for errors in ("surrogateescape", "surrogatepass"):
        try:
            encoded = secret.encode("utf-8", errors)
        except UnicodeEncodeError:
            continue
        forms.add(repr(encoded)[2:-1])
    return {form for form in forms if form}


def _redact(value: Any, *extra: str | None) -> str:
    """Text of ``value`` without the keys of the environment and the ``extra`` ones."""
    text = str(value) or type(value).__name__
    known = [os.environ.get(name) for name in (*MANAGEMENT_SECRET_ENV_NAMES, "VLLM_API_KEY")]
    known.extend(extra)
    forms: set[str] = set()
    for secret in known:
        if not secret or not secret.strip():
            continue
        for base in dict.fromkeys((secret, secret.strip())):
            if base:
                forms.update(_escaped_secret_forms(base))
    for form in sorted(forms, key=len, reverse=True):
        text = text.replace(form, "[REDACTED]")
    return text


def uncollected_message(paths: QueuePaths, records: list[DrainRecord]) -> str:
    """Name what an earlier drain may have left running, and where it is recorded."""
    items = "; ".join(
        f"drain {record.id}: pod {record.provider_instance_id or 'unknown'}, "
        f"ownership_ref {record.ownership_ref}, {record.resource_status}"
        + (f" ({record.cleanup_error})" if record.cleanup_error else "")
        for record in records
    )
    db = shlex.quote(str(paths.db_path))
    return (
        f"an instance of an earlier drain is not confirmed terminated and may still be billing "
        f"({items}). Check {RUNPOD_CONSOLE_PODS_URL} for a pod with that ID or name and "
        f"terminate it there or with `commandinfer down --provider runpod <pod ID>`; "
        "then, or to let the drain terminate it, run `queue drain --provider runpod "
        "--reconcile-terminate-orphans` with a key of the same account. "
        f"`commandinfer queue status --db {db} --json` shows the record; no billed instance is "
        "started for this database while it is open"
    )


def _recorded_account_id(record: DrainRecord) -> str | None:
    """The provider account that the launch wrote into the row, or None."""
    try:
        account_id = json.loads(record.summary_json)["provider"]["account_id"]
    except (TypeError, ValueError, KeyError):
        return None
    return account_id if isinstance(account_id, str) and account_id else None


def _seconds_since_launch(record: DrainRecord, clock: DrainClock) -> float | None:
    """Seconds since the create request; None when the row has no usable time."""
    try:
        return (clock.utc() - datetime.fromisoformat(record.billing_start_at)).total_seconds()
    except (TypeError, ValueError):
        return None


def _terminate_orphan(provider: Any, instance_id: str, clock: DrainClock) -> str | None:
    """Repeat terminate and confirm; return None once it is gone, else what went wrong."""
    window = BillingDeadline(clock, DEFAULT_TERMINATION_GRACE_SECONDS)
    while True:
        detail = "termination was not confirmed"
        try:
            provider.terminate(instance_id)
        except Exception as exc:
            detail = str(exc) or type(exc).__name__
        try:
            timeout = max(1.0, min(CONFIRM_TIMEOUT_SECONDS, window.remaining()))
            result = provider.confirm_terminated(instance_id, timeout=timeout)
            if result.confirmed:
                return None
            detail = f"{detail}; {result.detail}"
        except Exception as exc:
            detail = f"{detail}; {str(exc) or type(exc).__name__}"
        left = window.remaining()
        if left <= 0:
            return detail
        clock.sleep(min(TERMINATE_RETRY_SECONDS, left))


def _collect_orphan(
    store: SqliteQueueStore,
    record: DrainRecord,
    provider: Any,
    provider_key: str,
    clock: DrainClock,
) -> str | None:
    """Collect one row; return None when it is ``terminated``, else why it stays open."""
    if record.provider_name != provider_key:
        # A recorded name never selects or loads a provider.
        return f"it was started by provider {record.provider_name!r}, not by {provider_key!r}"
    if not record.ownership_ref:
        return "its ownership_ref is not recorded"
    account_id = _recorded_account_id(record)
    if account_id is None:
        return "the provider account that started it is not recorded"
    age = _seconds_since_launch(record, clock)  # before the lookup, which takes time
    try:
        lookup = provider.find_instances_by_ownership_ref(record.ownership_ref)
    except Exception as exc:
        return f"the lookup failed: {str(exc) or type(exc).__name__}"
    errors = "; ".join(f"{route.name}: {route.error}" for route in lookup.routes if route.error)
    # Another account answers "not found" for this pod, which proves nothing.
    if lookup.account_id is None:
        return f"the account of the current key could not be identified ({errors or 'no answer'})"
    if lookup.account_id != account_id:
        return f"the current key belongs to another account than {account_id}, which started it"

    found = lookup.instance_ids
    instance_id = record.provider_instance_id
    if instance_id is None:
        if len(found) > 1:
            return (
                f"{len(found)} instances carry its ownership_ref: {', '.join(found)}; "
                "nothing was terminated"
            )
        if found:
            instance_id = found[0]
    if instance_id is not None:
        # The ID is committed before the request that ends the instance.
        store.update_drain_resource_status(
            record.id, resource_status="terminating", provider_instance_id=instance_id
        )
        failure = _terminate_orphan(provider, instance_id, clock)
        if failure is not None:
            return failure
        others = [item for item in found if item != instance_id]
        if others:
            return f"other instances carry its ownership_ref: {', '.join(others)}"
    else:
        names = {route.name for route in lookup.routes}
        if not lookup.complete or not names >= ORPHAN_LOOKUP_ROUTES:
            return f"no instance was found, but the lookup was incomplete ({errors or 'no detail'})"
        if age is None:
            return "no instance was found, but the time of the create request is not recorded"
        if age < ORPHAN_ABSENCE_SECONDS:
            return (
                f"no instance was found, but the create request is only {age:.0f}s old; "
                f"try again when it is {ORPHAN_ABSENCE_SECONDS:.0f}s old"
            )
        store.update_drain_resource_status(record.id, resource_status="terminating")
    store.update_drain_resource_status(
        record.id,
        resource_status="terminated",
        termination_confirmed_at=_timestamp(clock.utc()),
        cleanup_error=None,
    )
    return None


def collect_orphans(
    *,
    lock: QueueLock,
    store: SqliteQueueStore,
    provider: Any,
    provider_key: str,
    clock: DrainClock | None = None,
    warn: Callable[[str], None] = lambda message: None,
) -> None:
    """Terminate what earlier drains of this database left (``--reconcile-terminate-orphans``).

    The held lock proves that those drains are over. A row becomes ``terminated`` only with
    proof; any other row becomes ``cleanup_failed`` with the reason and still blocks a launch.
    A crash or Ctrl-C at any point leaves a row that the next run can collect.
    """
    require_queue_lock(store, lock)
    clock = clock or DrainClock()
    for record in store.list_unreclaimed_resources():
        failure = _collect_orphan(store, record, provider, provider_key, clock)
        if failure is not None:
            store.update_drain_resource_status(
                record.id, resource_status="cleanup_failed", cleanup_error=_redact(failure)
            )
            continue
        instance_id = store.get_drain_run(record.id).provider_instance_id
        if instance_id is None:
            warn(f"earlier drain {record.id} is closed: it left no instance")
        else:
            warn(f"earlier drain {record.id} is closed: instance {instance_id} is terminated")


def forget_collected_instances(
    *,
    lock: QueueLock,
    store: SqliteQueueStore,
    warn: Callable[[str], None] = lambda message: None,
) -> None:
    """Remove from ``instances.json`` what the database, the authority, has as terminated.

    Such an entry is left when a drain is killed between the two updates.
    """
    from commandinfer.cli import load_state, update_state  # that module imports this one

    require_queue_lock(store, lock)
    path = lock.paths.instances_path
    if not path.exists():
        return
    rows = {row.id: row for row in store.list_drain_runs(resource_status="terminated")}

    def collected(state: Mapping[str, Mapping[str, Any]]) -> list[str]:
        keys = []
        for key, entry in state.items():
            drain_id = entry.get("drain_id")
            row = rows.get(drain_id) if type(drain_id) is int else None
            if (
                row is not None
                and row.provider_instance_id == key
                and row.ownership_ref is not None
                and row.ownership_ref == entry.get("ownership_ref")
            ):
                keys.append(key)
        return keys

    def remove(state: dict[str, dict[str, Any]]) -> None:
        for key in collected(state):
            del state[key]

    try:
        if collected(load_state(path)):
            update_state(path, remove)
    except Exception as exc:
        warn(f"{path.name} was not updated: {_redact(exc)}")


class ManagedSession:
    """Launches one instance, watches its limits and proves that it is gone.

    ``launch``, ``wait_ready``, ``check`` and ``close`` belong to the main thread.
    """

    def __init__(
        self,
        *,
        plan: LaunchPlan,
        provider: Any,
        provider_key: str,
        store: SqliteQueueStore,
        paths: QueuePaths,
        clock: DrainClock | None = None,
        warn: Callable[[str], None] = lambda message: None,
    ) -> None:
        self.plan = plan
        self.provider = provider
        self.provider_key = provider_key
        self.clock = clock or DrainClock()
        self.wake = WakeSignal()
        self.signals = SignalGuard(self.wake)
        self.ownership_ref = f"commandinfer-queue-{secrets.token_hex(12)}"
        self.account_id: str | None = None
        self.drain_id: int | None = None
        self.instance: InstanceInfo | None = None
        self.instance_id: str | None = None
        self.deadline: BillingDeadline | None = None
        self.hourly_rate, self.rate_source = plan.highest_rate
        self.limit_source = plan.limit_source
        self.exit_status = "completed"

        self._store = store
        self._paths = paths
        self._warn = warn
        self._not_created = False
        self._requested = False
        self._recorded = False
        self._terminate_tried = False
        self._confirmed_at: datetime | None = None
        self._terminated_by: str | None = None
        self._billed_seconds: float | None = None
        self._cleanup_error: str | None = None
        self._record_error: str | None = None

        self._terminate_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._stop_reason: str | None = None
        self._stop_elapsed = 0.0
        self._idle_since: float | None = None
        self._target: ConnectionTarget | None = None
        self._ready_wake = WakeSignal()
        self._next_health: float | None = None
        self._health_failures = 0
        self._consecutive_errors = 0
        self._closing = threading.Event()
        self._finished = threading.Event()
        self._watch_wake = WakeSignal()

    # --- limits ------------------------------------------------------------------------

    @property
    def stop_reason(self) -> str | None:
        return self._stop_reason

    @property
    def confirmed(self) -> bool:
        return self._confirmed_at is not None

    def request_stop(self, reason: str) -> None:
        """Set the reason unless an earlier one is already set."""
        with self._state_lock:
            if self._stop_reason is None:
                # First the time: the watchdog reads both without this lock.
                self._stop_elapsed = 0.0 if self.deadline is None else self.deadline.elapsed()
                self._stop_reason = reason

    def _due_reason(self) -> str | None:
        if self.signals.sigterm:
            return STOP_SIGTERM
        if self.signals.sigint:
            return STOP_SIGINT
        if self.deadline is None:
            return None
        if self.deadline.remaining() <= self.plan.options.termination_grace_seconds:
            return self.limit_source
        idle = self.plan.options.idle_timeout_seconds
        since = self._idle_since
        if idle is not None and since is not None and self.deadline.elapsed() - since >= idle:
            return STOP_IDLE
        return None

    def evaluate(self) -> str | None:
        """Return why the drain must stop, or None. Safe on every thread."""
        if self._stop_reason is None:
            reason = self._due_reason()
            if reason is not None:
                self.request_stop(reason)
        return self._stop_reason

    def check(self) -> None:
        """Raise when no new work may start; also runs the health check when it is due."""
        self._raise_if_stopped()
        if self._next_health is not None and self._elapsed() >= self._next_health:
            self._check_health()
            self._raise_if_stopped()

    def _raise_if_stopped(self) -> None:
        reason = self.evaluate()
        if reason == STOP_SIGINT:
            raise KeyboardInterrupt
        if reason is not None:
            raise DrainStop(reason)

    def _check_health(self) -> None:
        remaining = self.deadline.remaining() - self.plan.options.termination_grace_seconds
        timeout = min(HEALTH_REQUEST_TIMEOUT_SECONDS, remaining)
        if timeout <= 0:
            self.evaluate()
            return
        status, _ = self._request_health(timeout)
        if status == 200:
            self._health_failures = 0
        else:
            self.evaluate()
            self._health_failures += 1
            if self._health_failures >= MAX_HEALTH_FAILURES:
                self.request_stop(STOP_HEALTH)
        self._next_health = self._elapsed() + HEALTH_CHECK_INTERVAL_SECONDS

    def _request_health(self, timeout: float) -> tuple[int | None, str]:
        """Ask the verified target once; return the HTTP status, if any, and a description."""
        assert self._target is not None and self.instance is not None
        path = str(self.instance.metadata.get("health_check_path", "/v1/models"))
        # Without a User-Agent the RunPod/Cloudflare proxy answers 403.
        headers = {"User-Agent": DEFAULT_USER_AGENT}
        if self.instance.api_key:
            headers["Authorization"] = f"Bearer {self.instance.api_key}"
        try:
            status = request_status(self._target, "/" + path.lstrip("/"), headers, timeout=timeout)
        except (OSError, http.client.HTTPException) as exc:
            return None, self.redact(exc)
        except Exception as exc:
            # E.g. a header that cannot be sent; such a message may show the key escaped.
            return None, type(exc).__name__
        return status, f"HTTP {status}"

    def note_running(self, count: int) -> None:
        """Idle means: the instance is ready, but no attempt is running."""
        self._idle_since = None if count > 0 else self._elapsed()

    def note_result(self, *, succeeded: bool) -> None:
        """Count consecutive attempts that failed, whether or not the job is tried again."""
        self._consecutive_errors = 0 if succeeded else self._consecutive_errors + 1
        limit = self.plan.options.max_consecutive_errors
        if limit > 0 and self._consecutive_errors >= limit:
            self.request_stop(STOP_ERRORS)

    def wait(self) -> None:
        """Wait for a finished attempt, a signal or the next limit."""
        due = [POLL_SECONDS]
        if self.deadline is not None:
            elapsed = self.deadline.elapsed()
            due.append(self.deadline.remaining() - self.plan.options.termination_grace_seconds)
            if self._next_health is not None:
                due.append(self._next_health - elapsed)
            if self._idle_since is not None and self.plan.options.idle_timeout_seconds:
                due.append(self._idle_since + self.plan.options.idle_timeout_seconds - elapsed)
        self.clock.wait(self.wake, max(0.01, min(due)))

    def _elapsed(self) -> float:
        assert self.deadline is not None
        return self.deadline.elapsed()

    # --- launch ------------------------------------------------------------------------

    def redact(self, value: Any) -> str:
        return _redact(value, None if self.instance is None else self.instance.api_key)

    def launch(self) -> InstanceInfo:
        """Record the intent, start the instance once and record its ID."""
        from commandinfer.cli import _state_writable_reason  # that module imports this one

        reason = _state_writable_reason(self._paths.instances_path)
        if reason is not None:
            raise DrainExecutionError(f"{self._paths.instances_path.name} is not usable: {reason}")
        try:
            account_id = self.provider.find_instances_by_ownership_ref(
                self.ownership_ref
            ).account_id
        except Exception as exc:
            raise DrainExecutionError(
                f"the provider account could not be read: {self.redact(exc)}"
            ) from None
        if not account_id:
            raise DrainExecutionError(
                "the provider account of the current key could not be identified; nothing started"
            )
        self.account_id = account_id
        self._raise_if_stopped()

        with self.signals.shield():
            self.deadline = BillingDeadline(self.clock, self.plan.limit_seconds)
            self._record_intent()
            if self.signals.sigint or self.signals.sigterm:
                self._not_created = True
                self._raise_if_stopped()
            self._requested = True
            try:
                self.instance = self._provision()
            except ProvisionOutcomeUnknownError as exc:
                self._resolve_lost_response(exc)
            except (ProvisionError, AuthenticationError, ProviderConfigError) as exc:
                self._not_created = True
                raise DrainExecutionError(f"no instance was created: {self.redact(exc)}") from None
            except BaseException as exc:
                if isinstance(exc, KeyboardInterrupt):
                    self.signals.defer_interrupt()
                self._resolve_lost_response(exc)
            instance = self.instance
            self._adopt(instance.instance_id)
            self._apply_actual_rate(instance)
            self._store.update_drain_resource_status(
                self.drain_id,
                resource_status="active",
                provider_instance_id=instance.instance_id,
            )
            self._add_instance_record(instance)
        return instance

    def _record_intent(self) -> None:
        options = self.plan.options
        assert self.deadline is not None
        idle = options.idle_timeout_seconds
        self.drain_id = self._store.record_drain_run(
            status="running",
            resource_status="provisioning",
            ownership_ref=self.ownership_ref,
            provider_name=self.provider_key,
            provider_billing="hourly",
            started_at=_timestamp(self.deadline.started_at),
            billing_start_at=_timestamp(self.deadline.started_at),
            deadline_at=_timestamp(self.deadline.deadline_at),
            hourly_rate_usd=self.hourly_rate,
            termination_grace_seconds=int(options.termination_grace_seconds),
            max_runtime_seconds=int(options.max_runtime_seconds),
            budget_usd=options.max_budget_usd,
            fixed_cost_usd=options.fixed_cost_usd,
            idle_timeout_seconds=None if idle is None else int(idle),
            max_consecutive_errors=options.max_consecutive_errors,
            summary_json={"provider": {"account_id": self.account_id}},
        )

    def _provision(self) -> InstanceInfo:
        options = self.plan.options
        return self.provider.provision(
            gpu_type=self.plan.gpu_types[0],
            model_config=options.model_config,
            volume_id=options.volume_id,
            fallback_gpus=list(self.plan.gpu_types[1:]),
            vllm_overrides=dict(options.vllm_overrides) or None,
            ownership_ref=self.ownership_ref,
        )

    def _resolve_lost_response(self, cause: BaseException) -> None:
        """Look for the instance by its reference; never send the create request again."""
        found: tuple[str, ...] = ()
        detail = "no lookup was made"
        for number in range(LOOKUP_ATTEMPTS):
            if number:
                if self.deadline is None or self.deadline.remaining() <= LOOKUP_INTERVAL_SECONDS:
                    break
                self.clock.sleep(LOOKUP_INTERVAL_SECONDS)
            try:
                lookup = self.provider.find_instances_by_ownership_ref(self.ownership_ref)
            except Exception as exc:
                detail = f"the last lookup failed: {exc}"
                continue
            found = lookup.instance_ids
            if found:
                break
            errors = [route.error for route in lookup.routes if route.error]
            if errors:
                detail = f"the last lookup was incomplete: {'; '.join(errors)}"
            else:
                detail = "no instance with this ownership_ref was found"
        message = f"the result of the create request is unknown ({self.redact(cause)})"
        if len(found) == 1:
            self._adopt(found[0])
            raise DrainExecutionError(
                f"{message}; instance {found[0]} was found by its ownership_ref and is terminated"
            ) from None
        if found:
            detail = f"{len(found)} instances carry this ownership_ref: {', '.join(found)}"
        self._cleanup_error = self.redact(f"{message}; {detail}; nothing was terminated")
        raise DrainExecutionError(self._cleanup_error) from None

    def _adopt(self, instance_id: str) -> None:
        self.instance_id = instance_id
        threading.Thread(
            target=self._watch, name="commandinfer-instance-watchdog", daemon=True
        ).start()

    def _apply_actual_rate(self, instance: InstanceInfo) -> None:
        rate, source = self.plan.rates.get(instance.gpu_type, self.plan.highest_rate)
        actual = instance.metadata.get("actual_hourly_rate_usd")
        if _is_number(actual, minimum=rate, exclusive=True):
            rate, source = float(actual), "provider"
        self.hourly_rate, self.rate_source = rate, source
        affordable = self.plan.budget_seconds(rate)
        assert self.deadline is not None
        if affordable is not None and self.deadline.shorten(affordable):
            self.limit_source = LIMIT_BUDGET

    def wait_ready(self, target: ConnectionTarget) -> None:
        """Wait for the model on a helper thread, so that every limit still ends the wait.

        ``target`` is the verified URL and addresses; health checks connect to nothing else.
        """
        assert self.deadline is not None
        self._target = target
        self.check()
        spare = self.deadline.remaining() - self.plan.options.termination_grace_seconds
        timeout = min(float(self.plan.startup_timeout_seconds), spare)
        results: list[BaseException | None] = []

        def work() -> None:
            error: BaseException | None = None
            try:
                self._poll_ready(timeout)
            except BaseException as exc:
                error = exc
            results.append(error)
            self.wake.set()

        threading.Thread(target=work, name="commandinfer-instance-ready", daemon=True).start()
        while not results:
            self._raise_if_stopped()
            self.wait()
        self._raise_if_stopped()
        if results[0] is not None:
            raise DrainExecutionError(f"provider readiness check failed: {self.redact(results[0])}")
        self._next_health = self._elapsed() + HEALTH_CHECK_INTERVAL_SECONDS
        self.note_running(0)

    def _poll_ready(self, timeout: float) -> None:
        """Ask until HTTP 200; give up early when the key is refused again and again."""
        end = self._elapsed() + timeout
        refused = 0
        detail = "no answer yet"
        grace = self.plan.options.termination_grace_seconds

        def remaining() -> tuple[float, float]:
            return end - self._elapsed(), self.deadline.remaining() - grace

        while self._stop_reason is None and not self._closing.is_set():
            startup_left, stop_left = remaining()
            if stop_left <= 0:
                raise HealthCheckTimeoutError(
                    f"instance {self.instance_id} did not become ready within {timeout:g}s "
                    f"(last error: {detail})"
                )
            request_timeout = min(HEALTH_REQUEST_TIMEOUT_SECONDS, max(1.0, startup_left), stop_left)
            status, detail = self._request_health(request_timeout)
            if status == 200:
                return
            if status in (401, 403):
                refused += 1
                hint = (
                    "vLLM Bearer authentication failed (check VLLM_API_KEY)"
                    if status == 401
                    else "RunPod/Cloudflare proxy blocked or forbade the request"
                )
                detail = f"{detail}: {hint}"
                logger.warning(
                    "Health check of instance %s returned %s (%d/%d)",
                    self.instance_id,
                    detail,
                    refused,
                    DEFAULT_MAX_HEALTH_AUTH_ERRORS,
                )
                if refused >= DEFAULT_MAX_HEALTH_AUTH_ERRORS:
                    raise AuthenticationError(
                        f"instance {self.instance_id} answered {refused} times in a row: {detail}"
                    )
            else:
                refused = 0
            startup_left, stop_left = remaining()
            if startup_left <= 0 or stop_left <= 0:
                raise HealthCheckTimeoutError(
                    f"instance {self.instance_id} did not become ready within {timeout:g}s "
                    f"(last error: {detail})"
                )
            self.clock.wait(self._ready_wake, min(READY_POLL_SECONDS, startup_left, stop_left))

    # --- instances.json ----------------------------------------------------------------

    def _add_instance_record(self, instance: InstanceInfo) -> None:
        from commandinfer.cli import instance_to_record, update_state

        record = instance_to_record(instance) | {
            "api_key": None,
            "hourly_cost_usd": self.hourly_rate,
            "drain_id": self.drain_id,
            "ownership_ref": self.ownership_ref,
            "in_use_by": "queue drain",
            "in_use_pid": os.getpid(),
        }

        def add(state: dict[str, dict[str, Any]]) -> None:
            state[instance.instance_id] = record

        update_state(self._paths.instances_path, add)

    def _remove_instance_record(self) -> None:
        from commandinfer.cli import update_state

        def remove(state: dict[str, dict[str, Any]]) -> None:
            record = state.get(self.instance_id or "")
            if (
                record is not None
                and record.get("ownership_ref") == self.ownership_ref
                and record.get("drain_id") == self.drain_id
            ):
                del state[self.instance_id]

        try:
            update_state(self._paths.instances_path, remove)
        except Exception as exc:
            self._notify(f"{self._paths.instances_path.name} was not updated: {self.redact(exc)}")

    # --- termination -------------------------------------------------------------------

    def _watch(self) -> None:
        """Terminate the instance when the main thread does not do it in time."""
        delay = self.plan.options.termination_grace_seconds / 4
        while not self._finished.is_set():
            try:
                if not self._closing.is_set() and self.evaluate() is not None:
                    self.wake.set()
                    late = self._elapsed() - self._stop_elapsed >= delay
                    if late and not self.confirmed:
                        self._terminate("watchdog")
                self.clock.wait(self._watch_wake, POLL_SECONDS)
            except Exception as exc:
                # The watchdog must outlive any surprise; this wait needs no other part.
                logger.error("the instance watchdog failed once: %s", self.redact(exc))
                self._finished.wait(POLL_SECONDS)

    def _terminate(self, caller: str) -> None:
        """Repeat terminate and confirm until the instance is gone or the time is up."""
        with self._terminate_lock:
            if self.confirmed:
                return
            assert self.deadline is not None
            window = min(self.deadline.remaining(), self.plan.options.termination_grace_seconds)
            if window < CONFIRM_TIMEOUT_SECONDS:
                window = OVERDUE_TERMINATION_SECONDS
            end = self._elapsed() + window
            while True:
                detail = "termination was not confirmed"
                try:
                    self.provider.terminate(self.instance_id)
                except BaseException as exc:
                    detail = self._termination_failure(exc)
                try:
                    timeout = max(1.0, min(CONFIRM_TIMEOUT_SECONDS, end - self._elapsed()))
                    result = self.provider.confirm_terminated(self.instance_id, timeout=timeout)
                    if result.confirmed:
                        self._billed_seconds = self._elapsed()
                        self._terminated_by = caller
                        self._cleanup_error = None
                        self._confirmed_at = self.clock.utc()
                        return
                    detail = f"{detail}; {result.detail}"
                except BaseException as exc:
                    detail = f"{detail}; {self._termination_failure(exc)}"
                self._cleanup_error = self.redact(detail)
                left = end - self._elapsed()
                if left <= 0:
                    return
                self.clock.sleep(min(TERMINATE_RETRY_SECONDS, left))

    def _termination_failure(self, exc: BaseException) -> str:
        if isinstance(exc, KeyboardInterrupt):
            self.signals.defer_interrupt()
            return "interrupted"
        return str(exc) or type(exc).__name__

    def close(self) -> None:
        """Terminate, confirm and record; safe to call again. Ctrl-C does not cut it."""
        if self._recorded:
            return
        with self.signals.shield():
            self._closing.set()
            self._ready_wake.set()
            if self.instance_id is not None and not self._terminate_tried:
                try:
                    self._terminate("main")
                except Exception as exc:
                    self._cleanup_error = self.redact(exc)
                self._terminate_tried = True
                if not self.confirmed:
                    self._notify(self._failure_message())
            self._finished.set()
            self._watch_wake.set()
            if self.drain_id is None:
                self._recorded = True
                return
            for _ in range(MAX_INTERRUPTED_RECORDS):
                try:
                    self._record_resource()
                    self._recorded, self._record_error = True, None
                    break
                except KeyboardInterrupt:
                    self.signals.defer_interrupt()
                except Exception as exc:
                    self._record_error = self.redact(exc)
                    break
            if self.confirmed:
                self._remove_instance_record()

    def _notify(self, message: str) -> None:
        """Warn; a closed stderr must not keep the result out of the database."""
        try:
            self._warn(message)
        except KeyboardInterrupt:
            self.signals.defer_interrupt()
        except Exception as exc:
            logger.error("a warning could not be shown: %s", type(exc).__name__)

    def _record_resource(self) -> None:
        status = self._store.get_drain_run(self.drain_id).resource_status
        if status == "terminated":
            return
        known: dict[str, Any] = {}
        if self.instance_id is not None:
            known["provider_instance_id"] = self.instance_id
        if self.confirmed or self._gone_without_instance():
            if status != "terminating":
                self._store.update_drain_resource_status(
                    self.drain_id, resource_status="terminating", **known
                )
            self._store.update_drain_resource_status(
                self.drain_id,
                resource_status="terminated",
                termination_confirmed_at=_timestamp(self._confirmed_at or self.clock.utc()),
                cleanup_error=None,
            )
        elif status != "cleanup_failed":
            self._store.update_drain_resource_status(
                self.drain_id,
                resource_status="cleanup_failed",
                cleanup_error=self._cleanup_error or "termination was not confirmed",
                **known,
            )

    def _gone_without_instance(self) -> bool:
        """True when it is certain that no instance was created."""
        return self.instance_id is None and (self._not_created or not self._requested)

    @property
    def failure(self) -> str | None:
        """Why the instance may still be billing, or its record is wrong; None when neither."""
        if self.drain_id is None:
            return None
        if not self.confirmed and not self._gone_without_instance():
            return self._failure_message()
        if self._record_error is not None:
            return (
                f"the instance is gone, but the database was not updated: {self._record_error}; "
                "the next billed drain is refused"
            )
        return None

    def _failure_message(self) -> str:
        db = shlex.quote(str(self._paths.db_path))
        return (
            f"TERMINATION NOT CONFIRMED: pod {self.instance_id or 'unknown'} (ownership_ref "
            f"{self.ownership_ref}) may still be billing: {self._cleanup_error}. Check "
            f"{RUNPOD_CONSOLE_PODS_URL} and terminate it there or with `commandinfer down "
            f"--provider runpod {self.instance_id or '<pod ID>'}`. The record stays in the "
            f"database (`commandinfer queue status --db {db} --json`)"
        )

    # --- record ------------------------------------------------------------------------

    def estimated_cost_usd(self) -> float:
        if self.deadline is None or self._gone_without_instance():
            return 0.0
        seconds = self._billed_seconds if self._billed_seconds is not None else self._elapsed()
        return round(seconds / 3600.0 * self.hourly_rate + self.plan.options.fixed_cost_usd, 6)

    def summary(self) -> dict[str, Any]:
        """The ``provider`` part of the drain's summary. It never holds a key."""
        options = self.plan.options
        deadline = self.deadline
        if self.confirmed or self._gone_without_instance():
            status = "terminated"
        else:
            status = "cleanup_failed"
        confirmed_at = self._confirmed_at
        return {
            "name": self.provider_key,
            "account_id": self.account_id,
            "instance_id": self.instance_id,
            "ownership_ref": self.ownership_ref,
            "gpu_type": None if self.instance is None else self.instance.gpu_type,
            "resource_status": status,
            "cleanup_error": self._cleanup_error,
            "billing_start_at": None if deadline is None else _timestamp(deadline.started_at),
            "deadline_at": None if deadline is None else _timestamp(deadline.deadline_at),
            "termination_confirmed_at": None if confirmed_at is None else _timestamp(confirmed_at),
            "terminated_by": self._terminated_by,
            "limit_source": self.limit_source,
            "termination_grace_seconds": options.termination_grace_seconds,
            "hourly_rate_usd": self.hourly_rate,
            "hourly_rate_source": self.rate_source,
            "max_budget_usd": options.max_budget_usd,
            "fixed_cost_usd": options.fixed_cost_usd,
            "estimated_cost_usd": self.estimated_cost_usd(),
        }

    def note_exit(self, exc: BaseException) -> None:
        """Remember how the drain ends, for its status and stop reason."""
        if isinstance(exc, KeyboardInterrupt):
            self.request_stop(STOP_SIGINT)
        elif isinstance(exc, DrainStop):
            self.request_stop(exc.reason)
        else:
            self.request_stop(STOP_ERROR)
        if self._stop_reason in (STOP_SIGINT, STOP_SIGTERM):
            self.exit_status = "interrupted"
        elif isinstance(exc, DrainStop):
            self.exit_status = "stopped"
        else:
            self.exit_status = "failed"


__all__ = [
    "BillingDeadline",
    "DrainClock",
    "DrainConfigError",
    "DrainError",
    "DrainExecutionError",
    "DrainStop",
    "LaunchOptions",
    "LaunchPlan",
    "ManagedSession",
    "SignalGuard",
    "WakeSignal",
    "collect_orphans",
    "forget_collected_instances",
    "plan_launch",
    "uncollected_message",
]
