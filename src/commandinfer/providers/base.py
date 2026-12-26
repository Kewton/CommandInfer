"""Common interfaces and models for compute providers."""

from __future__ import annotations

import argparse
import inspect
import math
import types
import os
import sys
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, ClassVar

from commandinfer.config import (
    apply_vllm_overrides,
    normalize_model_config,
)
from commandinfer.config import load_model_config as load_model_config

MANAGEMENT_SECRET_ENV_NAMES: tuple[str, ...] = ("RUNPOD_API_KEY", "HF_TOKEN")


def cap_max_runtime_for_budget(
    max_runtime: float | None,
    *,
    max_budget_usd: float,
    hourly_rate: float,
) -> int:
    """Return the lesser of ``max_runtime`` and the budget-derived runtime cap."""
    budget_cap = max(60, int((max_budget_usd / hourly_rate) * 3600) + 300)
    if max_runtime is None or max_runtime <= 0:
        return budget_cap
    return min(int(max_runtime), budget_cap)


class ProviderError(Exception):
    """Base exception for compute provider errors."""


class ProviderConfigError(ValueError):
    """Raised when provider-specific CLI arguments are invalid (exit 2)."""


class PythonProviderValidationError(ProviderConfigError):
    """Raised when a loaded Python provider fails a runtime validation (exit 2)."""


class PythonProviderStopError(ProviderError):
    """Raised when a Python provider stop started before the body (exit 1)."""


class _PythonOwnValidationError(PythonProviderValidationError):
    """A ``PythonProviderValidationError`` raised by CommandInfer's own checks.

    Only these messages are shown; the same exception types raised by a provider's code
    are shown by type only (their text may hold a secret value).
    """


class _PythonOwnStopError(PythonProviderStopError):
    """A ``PythonProviderStopError`` raised by CommandInfer itself (its message is shown)."""


def python_error_text(exc: BaseException) -> str:
    """The text to print for an exception from a Python provider's flow: CommandInfer's
    own check messages as they are, anything a provider's code raised by type only."""
    if isinstance(exc, (_PythonOwnValidationError, _PythonOwnStopError)):
        return str(exc)
    return f"Python provider failed ({type(exc).__name__})."


class PythonInvalidInstanceIdError(ProviderError):
    """Raised when a Python provider's provision() returned no usable instance_id (exit 1).

    The instance cannot be identified, so nothing is terminated, recorded, or removed by ID.
    """


@dataclass
class PythonInstanceBinding:
    """The instance_id confirmed once right after a Python provider's provision()."""

    instance_id: str | None = None


@dataclass(frozen=True)
class ProviderCapabilities:
    """Static capability flags advertised by a compute provider."""

    billing: bool = True
    watchdog: bool = False
    volumes: bool = False
    managed_lifecycle: bool = True
    default_concurrency: int = 16
    secret_env: tuple[str, ...] = ()


def validate_provider_capabilities(
    capabilities: Any,
    *,
    provider_name: str | None = None,
) -> ProviderCapabilities:
    """Reject missing capabilities and capability combinations that cannot stop spending."""
    label = f"Provider {provider_name!r} " if provider_name else "Provider "
    if not isinstance(capabilities, ProviderCapabilities):
        raise ProviderConfigError(f"{label}does not declare ProviderCapabilities.")
    if capabilities.billing and not capabilities.managed_lifecycle:
        raise ProviderConfigError(
            f"{label}declares capabilities.billing=True with managed_lifecycle=False; "
            "a billing provider must guarantee instance termination."
        )
    return capabilities


def validate_inference_key_env_name(env_name: str) -> str:
    """Validate an environment variable name used as the inference key source."""
    if not isinstance(env_name, str) or not env_name.strip():
        raise ProviderConfigError(
            "Inference API key environment variable name must be a non-empty string."
        )
    key = env_name.strip()
    if key in MANAGEMENT_SECRET_ENV_NAMES:
        raise ProviderConfigError(
            f"{key} is a cloud management credential and cannot be used as the "
            "inference API key source."
        )
    return key


def validate_inference_key_value(
    value: str | None,
    environ: Mapping[str, str] | None = None,
) -> None:
    """Reject an inference key equal to a non-empty management credential in ``environ``."""
    if not value:
        return
    env = os.environ if environ is None else environ
    for env_name in MANAGEMENT_SECRET_ENV_NAMES:
        secret = env.get(env_name)
        if secret and secret == value:
            raise ProviderConfigError(
                f"Inference API key value matches the management credential in {env_name}; "
                "refusing to reuse it."
            )


class AuthenticationError(ProviderError):
    """Raised when provider API authentication fails or credentials are missing."""


class ProvisionError(ProviderError):
    """Raised when provisioning a GPU instance fails."""


class ProvisionOutcomeUnknownError(ProvisionError):
    """Raised when a create request may have started a billed instance.

    The request must not be sent again: the first one may already have succeeded.
    """

    def __init__(self, message: str, *, ownership_ref: str | None = None) -> None:
        super().__init__(message)
        self.ownership_ref = ownership_ref


class HealthCheckTimeoutError(ProviderError):
    """Raised when an instance fails to become ready within the timeout."""


class TerminationError(ProviderError):
    """Raised when terminating an instance fails."""


class InstanceStatus(str, Enum):
    """Lifecycle status of a compute instance."""

    PROVISIONING = "provisioning"
    STARTING = "starting"
    READY = "ready"
    TERMINATING = "terminating"
    TERMINATED = "terminated"
    ERROR = "error"


@dataclass(frozen=True)
class InstanceStatusResult:
    """What the provider's API currently says about one instance.

    ``exists`` is ``None`` when that could not be determined (unsupported, request
    failure, permission error, unknown response); it never means "gone".
    """

    supported: bool = False
    exists: bool | None = None
    provider_status: str | None = None
    auth_error: bool = False
    detail: str = ""


@dataclass(frozen=True)
class TerminationConfirmation:
    """Result of ``confirm_terminated``; truthy only when termination was confirmed."""

    confirmed: bool = False
    supported: bool = False
    detail: str = ""

    def __bool__(self) -> bool:
        return self.confirmed


@dataclass(frozen=True)
class OwnershipLookupRoute:
    """Outcome of one lookup route. ``instance_ids`` is meaningful only when ``ok``."""

    name: str
    ok: bool = False
    instance_ids: tuple[str, ...] = ()
    has_more: bool = True
    auth_error: bool = False
    error: str | None = None


@dataclass(frozen=True)
class OwnershipLookup:
    """Instances carrying an ownership reference, with the evidence behind the answer.

    An empty ``instance_ids`` proves absence only when ``complete`` is true.
    """

    ownership_ref: str
    supported: bool = False
    account_id: str | None = None
    routes: tuple[OwnershipLookupRoute, ...] = ()

    @property
    def instance_ids(self) -> tuple[str, ...]:
        """Return the distinct matching IDs over the routes that succeeded."""
        return tuple(
            dict.fromkeys(
                instance_id
                for route in self.routes
                if route.ok
                for instance_id in route.instance_ids
            )
        )

    @property
    def complete(self) -> bool:
        """Return True when every route succeeded, had no further page, and named the account."""
        return (
            self.supported
            and self.account_id is not None
            and bool(self.routes)
            and all(route.ok and not route.has_more for route in self.routes)
        )


@dataclass
class InstanceInfo:
    """Metadata and connection details for a provisioned GPU instance."""

    instance_id: str
    endpoint_url: str
    provider: str
    gpu_type: str
    model_config: str
    hourly_cost_usd: float = 0.0
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    volume_id: str | None = None
    api_key: str | None = None
    status: InstanceStatus = InstanceStatus.PROVISIONING
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def openai_base_url(self) -> str:
        """Return the OpenAI-compatible /v1 base URL without duplicating /v1."""
        return normalize_openai_base_url(self.endpoint_url)


# The built-in instance-dictionary descriptor of InstanceInfo (never a subclass override).
_INSTANCE_INFO_DICT = vars(InstanceInfo)["__dict__"]


def normalize_openai_base_url(endpoint_url: str) -> str:
    """Append ``/v1`` unless the normalized endpoint already ends with ``/v1``."""
    stripped = endpoint_url.rstrip("/")
    if stripped.endswith("/v1"):
        return stripped
    return f"{stripped}/v1"


def build_vllm_args(
    config: dict[str, Any],
    *,
    vllm_overrides: Mapping[str, Any] | None = None,
) -> list[str]:
    """Build vLLM CLI arguments from a parsed model config dictionary."""
    effective_config = apply_vllm_overrides(config, vllm_overrides)
    effective_config = normalize_model_config(effective_config)
    model_cfg = effective_config.get("model", {})
    runtime_cfg = effective_config.get("runtime", {})
    vllm_cfg = effective_config.get("vllm", {})

    model_id = model_cfg.get("id")
    if not model_id:
        raise ValueError("Model config is missing required 'model.id'")

    args: list[str] = [
        "--model",
        str(model_id),
        "--host",
        "0.0.0.0",
        "--port",
        str(runtime_cfg.get("port", 8000)),
    ]

    served_name = model_cfg.get("served_model_name")
    if served_name:
        args.extend(["--served-model-name", str(served_name)])

    quantization = model_cfg.get("quantization")
    if quantization:
        args.extend(["--quantization", str(quantization)])

    if vllm_cfg.get("enable_prefix_caching", False):
        args.append("--enable-prefix-caching")

    if "kv_cache_dtype" in vllm_cfg and vllm_cfg["kv_cache_dtype"]:
        args.extend(["--kv-cache-dtype", str(vllm_cfg["kv_cache_dtype"])])

    if "max_num_seqs" in vllm_cfg and vllm_cfg["max_num_seqs"] is not None:
        args.extend(["--max-num-seqs", str(vllm_cfg["max_num_seqs"])])

    if "max_model_len" in vllm_cfg and vllm_cfg["max_model_len"] is not None:
        args.extend(["--max-model-len", str(vllm_cfg["max_model_len"])])

    if "gpu_memory_utilization" in vllm_cfg and vllm_cfg["gpu_memory_utilization"] is not None:
        args.extend(["--gpu-memory-utilization", str(vllm_cfg["gpu_memory_utilization"])])

    if "dtype" in vllm_cfg and vllm_cfg["dtype"]:
        args.extend(["--dtype", str(vllm_cfg["dtype"])])

    if vllm_cfg.get("trust_remote_code", False):
        args.append("--trust-remote-code")

    if vllm_cfg.get("enable_auto_tool_choice", False):
        args.append("--enable-auto-tool-choice")

    if vllm_cfg.get("tool_call_parser"):
        args.extend(["--tool-call-parser", str(vllm_cfg["tool_call_parser"])])

    if vllm_cfg.get("tool_parser_plugin"):
        args.extend(["--tool-parser-plugin", str(vllm_cfg["tool_parser_plugin"])])

    if vllm_cfg.get("reasoning_parser"):
        args.extend(["--reasoning-parser", str(vllm_cfg["reasoning_parser"])])

    if vllm_cfg.get("reasoning_parser_plugin"):
        args.extend(["--reasoning-parser-plugin", str(vllm_cfg["reasoning_parser_plugin"])])

    extra_args = vllm_cfg.get("extra_args") or []
    args.extend(str(arg) for arg in extra_args)

    return args


_STATIC_MISSING = object()
# Built-in descriptors only: reading through them never runs a user-defined ``__mro__``,
# ``__dict__`` or ``__class__`` (a subclass or metaclass may override any of these).
_TYPE_MRO = type.__dict__["__mro__"]
_TYPE_DICT = type.__dict__["__dict__"]


def _static_mro(cls: type) -> tuple[type, ...]:
    return _TYPE_MRO.__get__(cls, type)


def _static_class_namespace(klass: type) -> Mapping[str, Any]:
    return _TYPE_DICT.__get__(klass, type)


def _type_defines(cls: type, name: str) -> bool:
    try:
        mro = _static_mro(cls)
    except Exception:
        return True
    for klass in mro:
        try:
            if name in _static_class_namespace(klass):
                return True
        except Exception:
            return True
    return False


def python_static_attribute(instance: Any, name: str, default: Any = None) -> Any:
    """Read ``name`` from an ``InstanceInfo`` without running user-defined code.

    The class is ``type(instance)`` and the instance dictionary is read through
    ``InstanceInfo``'s built-in ``__dict__`` descriptor, so a user ``__class__`` or ``__dict__``
    property is never called. Instance dictionary entries and ``__slots__`` members are read;
    a property or any other user descriptor is never called and yields ``default``. A value
    that is not an ``InstanceInfo`` cannot be read safely and yields ``default``.
    ``KeyboardInterrupt`` and ``SystemExit`` are never turned into a missing value.
    """
    cls = type(instance)
    try:
        mro = _static_mro(cls)
    except Exception:
        return default
    if InstanceInfo not in mro:
        return default
    class_attr: Any = _STATIC_MISSING
    for klass in mro:
        try:
            namespace = _static_class_namespace(klass)
        except Exception:
            return default
        if name in namespace:
            class_attr = namespace[name]
            break
    if type(class_attr) is types.MemberDescriptorType:
        try:
            return class_attr.__get__(instance, cls)
        except Exception:
            return default
    if class_attr is not _STATIC_MISSING:
        class_type = type(class_attr)
        if _type_defines(class_type, "__set__") or _type_defines(class_type, "__delete__"):
            return default
    try:
        data = _INSTANCE_INFO_DICT.__get__(instance, cls)
    except Exception:
        data = None
    if data is not None and issubclass(type(data), dict) and dict.__contains__(data, name):
        return dict.__getitem__(data, name)
    if class_attr is _STATIC_MISSING or _type_defines(type(class_attr), "__get__"):
        return default
    return class_attr


def python_hourly_rate_number(value: Any) -> float | None:
    """A Python provider's hourly rate as a float, or None when it is unknown.

    A bool, a non-number, a value that does not convert to a float, a non-finite value
    and a negative value are all unknown. Shared by the CLI and ``bench``.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        rate = float(value)
    except (OverflowError, ValueError, TypeError):
        return None
    if not math.isfinite(rate) or rate < 0:
        return None
    return rate


def python_static_instance_id(instance: Any) -> str | None:
    """Return the statically readable, valid instance_id of ``instance`` or None.

    Only the built-in ``str`` methods are used on the value, and a ``str`` subclass is
    returned as a plain ``str`` with the same characters.
    """
    value = python_static_attribute(instance, "instance_id")
    if not issubclass(type(value), str):
        return None
    text = str.__str__(value)
    if not str.strip(text):
        return None
    return text


_CWD_OPEN_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)


def _warn_working_directory(action: str, exc: BaseException) -> None:
    try:
        print(
            f"[providers] WARNING: could not {action} the working directory "
            f"{'before' if action == 'save' else 'after'} Python provider code "
            f"({type(exc).__name__}); continuing.",
            file=sys.stderr,
        )
    except Exception:
        pass


def _save_working_directory() -> tuple[int | None, str | None]:
    try:
        return os.open(".", _CWD_OPEN_FLAGS), None
    except OSError:
        pass
    try:
        return None, os.getcwd()
    except OSError as exc:
        _warn_working_directory("save", exc)
        return None, None


def _return_to_working_directory(saved_fd: int | None, saved_path: str | None) -> None:
    try:
        if saved_fd is not None:
            os.fchdir(saved_fd)
        elif saved_path is not None and os.getcwd() != saved_path:
            os.chdir(saved_path)
    except OSError as exc:
        _warn_working_directory("return to", exc)
    finally:
        if saved_fd is not None:
            try:
                os.close(saved_fd)
            except OSError:
                pass


@contextmanager
def restore_working_directory(
    deferred: list[BaseException] | None = None,
) -> Iterator[None]:
    """Run a Python provider's code, then return to the working directory it started in.

    Changing the working directory inside provider code is not supported (see
    ``docs/providers.md``); this keeps CommandInfer's own later steps (state files,
    control commands, child processes, batch tasks) in the folder they started in. The
    directory is held open while the code runs, and restored when the block exits,
    including on an exception or ``KeyboardInterrupt``. When it cannot be saved or
    restored (it was removed from outside, for example) one warning line is printed and
    the caller goes on, so a stop or a record update is never skipped because of it. The
    effect on work running at the same time in other threads is not covered.

    ``deferred``: a ``KeyboardInterrupt`` or ``SystemExit`` raised while the directory is
    being restored is appended to this list instead of being raised (when the block
    raised, its own exception goes on), so the caller can first take ownership of what
    the code returned (``provision()``'s instance) and then raise it. Nothing is
    swallowed: the caller must raise what it finds in the list.
    """
    saved_fd, saved_path = _save_working_directory()
    try:
        yield
    except BaseException:
        if deferred is None:
            _return_to_working_directory(saved_fd, saved_path)
            raise
        try:
            _return_to_working_directory(saved_fd, saved_path)
        except (KeyboardInterrupt, SystemExit) as exc:
            deferred.append(exc)
        raise
    if deferred is None:
        _return_to_working_directory(saved_fd, saved_path)
        return
    try:
        _return_to_working_directory(saved_fd, saved_path)
    except (KeyboardInterrupt, SystemExit) as exc:
        deferred.append(exc)


def python_secret_env_collection(
    raw: Any,
    *,
    subject: str,
    error_type: type[Exception],
) -> tuple[str, ...]:
    """Check a Python provider's declared secret variable names and return them as a tuple.

    The value must be a tuple or a list whose items are non-empty strings. A string itself
    (``("NAME")`` without the trailing comma) would be split into characters, and a
    one-time iterator (a generator, ``iter([...])``) would be used up by the first read, so
    both are rejected with ``error_type`` (``ProviderConfigError`` in the class check,
    ``PythonProviderValidationError`` after the instance is created). Built-in and command
    providers do not use this check.
    """
    if isinstance(raw, Iterator):
        raise error_type(
            f"{subject} must be a reusable collection of environment variable names "
            "(a tuple or a list), not a one-time iterator such as a generator."
        )
    if not isinstance(raw, (tuple, list)):
        raise error_type(
            f"{subject} must be a tuple or a list of environment variable names, not "
            f'{type(raw).__name__} (write one name as a one-item tuple: ("NAME",)).'
        )
    names = tuple(raw)
    for name in names:
        if not isinstance(name, str) or not name.strip():
            raise error_type(
                f"{subject} must contain only non-empty strings (environment variable names)."
            )
    return names


def python_capability_secret_env(capabilities: Any) -> tuple[str, ...]:
    """``capabilities.secret_env`` of a Python provider instance, checked before it is read
    (see ``python_secret_env_collection``; raises ``PythonProviderValidationError``)."""
    raw = getattr(capabilities, "secret_env", ())
    return python_secret_env_collection(
        raw,
        subject="Python provider capabilities.secret_env",
        error_type=_PythonOwnValidationError,
    )


def raise_deferred(deferred: list[BaseException]) -> None:
    """Raise the first interrupt kept by ``restore_working_directory(deferred=...)``."""
    if deferred:
        raise deferred[0]


def python_confirm_instance_id(instance: Any) -> str:
    """Read the provisioned instance_id once, statically, and require a non-blank string."""
    value = python_static_instance_id(instance)
    if value is None:
        raise PythonInvalidInstanceIdError(
            "Python provider returned an invalid instance_id from provision(); the instance "
            "cannot be identified."
        )
    return value


class PythonStopController:
    """Serialize termination, deadman timers, and stop confirmation for Python providers."""

    def __init__(
        self,
        provider: Any,
        *,
        on_terminated: Callable[[InstanceInfo], None] | None = None,
    ) -> None:
        self._provider = provider
        self._on_terminated = on_terminated
        self._instance: InstanceInfo | None = None
        self._instance_id: str | None = None
        self._condition = threading.Condition(threading.RLock())
        self._max_timer: threading.Timer | None = None
        self._idle_timer: threading.Timer | None = None
        self._idle_timeout_seconds: float | None = None
        self._stop_started = False
        self._stop_done = False
        self._terminated = False
        self._discarded = False
        self._released = False
        self._stop_reason: str | None = None
        self._termination_error: BaseException | None = None
        self._hook_error: BaseException | None = None
        self._hook_called = False

    def bind(self, instance: InstanceInfo, *, instance_id: str | None = None) -> None:
        if instance_id is None:
            instance_id = python_confirm_instance_id(instance)
        elif not isinstance(instance_id, str) or not instance_id.strip():
            raise PythonInvalidInstanceIdError(
                "Python provider instance_id is invalid; the instance cannot be identified."
            )
        with self._condition:
            self._instance = instance
            self._instance_id = instance_id

    @property
    def instance_id(self) -> str | None:
        with self._condition:
            return self._instance_id

    def discard(self) -> None:
        with self._condition:
            self._discarded = True
            self._cancel_timers_locked()

    @property
    def discarded(self) -> bool:
        with self._condition:
            return self._discarded

    @property
    def stop_started(self) -> bool:
        with self._condition:
            return self._stop_started

    @property
    def stop_reason(self) -> str | None:
        with self._condition:
            return self._stop_reason

    @property
    def terminated(self) -> bool:
        with self._condition:
            return self._terminated

    @property
    def termination_error(self) -> BaseException | None:
        with self._condition:
            return self._termination_error

    def _cancel_timers_locked(self) -> None:
        for timer in (self._max_timer, self._idle_timer):
            if timer is not None:
                try:
                    timer.cancel()
                except Exception:
                    pass
        self._max_timer = None
        self._idle_timer = None

    def cancel_timers(self) -> None:
        with self._condition:
            self._cancel_timers_locked()

    def _label(self) -> str:
        name = getattr(self._provider, "name", None)
        if isinstance(name, str) and name:
            return name
        return type(self._provider).__name__

    def arm(
        self,
        *,
        max_runtime_seconds: float | None,
        idle_timeout_seconds: float | None,
    ) -> None:
        with self._condition:
            instance_id = self._instance_id
            if instance_id is None or self._discarded or self._released or self._stop_started:
                return
            self._idle_timeout_seconds = idle_timeout_seconds
            if (
                isinstance(max_runtime_seconds, (int, float))
                and not isinstance(max_runtime_seconds, bool)
                and max_runtime_seconds > 0
            ):
                timer = threading.Timer(
                    float(max_runtime_seconds),
                    self._timer_fired,
                    args=(instance_id, "max_runtime_seconds exceeded"),
                )
                timer.daemon = True
                self._max_timer = timer
                timer.start()
            if (
                isinstance(idle_timeout_seconds, (int, float))
                and not isinstance(idle_timeout_seconds, bool)
                and idle_timeout_seconds > 0
            ):
                self._start_idle_timer_locked(instance_id)

    def _start_idle_timer_locked(self, instance_id: str) -> None:
        if self._idle_timeout_seconds is None or self._idle_timeout_seconds <= 0:
            return
        if self._discarded or self._released or self._stop_started:
            return
        existing = self._idle_timer
        if existing is not None:
            try:
                existing.cancel()
            except Exception:
                pass
        timer = threading.Timer(
            float(self._idle_timeout_seconds),
            self._timer_fired,
            args=(instance_id, "idle_timeout_seconds exceeded"),
        )
        timer.daemon = True
        self._idle_timer = timer
        timer.start()

    def reset_idle(self) -> None:
        with self._condition:
            instance_id = self._instance_id
            if instance_id is None or self._idle_timeout_seconds is None:
                return
            self._start_idle_timer_locked(instance_id)

    def _timer_fired(self, instance_id: str, reason: str) -> None:
        with self._condition:
            if self._released or self._discarded or self._stop_started or self._stop_done:
                return
            self._stop_started = True
            self._stop_reason = reason
            self._stop_done = False
            self._cancel_timers_locked()
        try:
            label = self._label()
            print(
                f"[{label}] WARNING: {reason}; terminating instance {instance_id}.",
                file=sys.stderr,
            )
        except BaseException:
            pass
        self._perform_terminate(instance_id)

    def _perform_terminate(self, instance_id: str) -> None:
        try:
            with restore_working_directory():
                self._provider.terminate(instance_id)
        except BaseException as exc:
            with self._condition:
                self._termination_error = exc
                self._stop_done = True
                self._condition.notify_all()
            return
        with self._condition:
            self._terminated = True
        self._run_terminated_hook()
        with self._condition:
            self._stop_done = True
            self._condition.notify_all()

    def _run_terminated_hook(self) -> None:
        with self._condition:
            if self._hook_called or self._discarded:
                return
            self._hook_called = True
            hook = self._on_terminated
            instance = self._instance
        if callable(hook) and instance is not None:
            try:
                hook(instance)
            except BaseException as exc:
                with self._condition:
                    self._hook_error = exc

    def terminate_now(self, instance_id: str) -> None:
        with self._condition:
            if self._discarded:
                return
            if self._stop_started:
                while not self._stop_done:
                    self._condition.wait()
                error = self._termination_error or self._hook_error
                if error is not None:
                    raise error
                return
            self._stop_started = True
            self._stop_done = False
            self._cancel_timers_locked()
        self._perform_terminate(instance_id)
        with self._condition:
            error = self._termination_error or self._hook_error
        if error is not None:
            raise error

    def publish_unless_stopped(self, publish: Callable[[], None]) -> bool:
        """Run ``publish`` under the stop lock unless a stop already started.

        A timer that fires meanwhile starts its stop only after ``publish`` returns, so it
        sees what was published. ``publish`` must not wait for a stop to finish.
        """
        with self._condition:
            if self._stop_started:
                return False
            publish()
            return True

    def release_for_handoff(self) -> bool:
        with self._condition:
            if self._stop_started:
                return False
            self._released = True
            self._cancel_timers_locked()
            return True

    def wait_for_stop(self) -> tuple[bool, BaseException | None]:
        with self._condition:
            while self._stop_started and not self._stop_done:
                self._condition.wait()
            return self._terminated, self._termination_error or self._hook_error


class ComputeProvider(ABC):
    """Abstract base class for cloud/local GPU compute providers.

    All provider implementations must support lifecycle management with strict
    termination semantics to prevent idle billing.
    """

    name: ClassVar[str] = ""
    capabilities: ClassVar[ProviderCapabilities] = ProviderCapabilities()
    default_model_config: ClassVar[str | None] = "qwen3.8-27b"

    @classmethod
    def add_cli_arguments(cls, parser: argparse.ArgumentParser, subcommand: str) -> None:
        """Register provider-specific CLI arguments for ``subcommand``."""

    @classmethod
    def validate_cli_args(cls, args: argparse.Namespace, subcommand: str) -> None:
        """Validate provider-specific CLI arguments before any provisioning."""

    @classmethod
    def from_cli_args(cls, args: argparse.Namespace, **common: Any) -> ComputeProvider:
        """Create a provider instance from parsed CLI arguments."""
        init = cls.__init__
        if init is object.__init__:
            return cls()
        try:
            signature = inspect.signature(init)
        except (TypeError, ValueError):
            return cls()
        parameters = list(signature.parameters.values())
        if any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters):
            return cls(**common)
        accepted = {
            parameter.name
            for parameter in parameters
            if parameter.name != "self"
            and parameter.kind
            in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        }
        return cls(**{key: value for key, value in common.items() if key in accepted})

    @classmethod
    def endpoint_for_record(cls, record: Mapping[str, Any]) -> str:
        """Return the OpenAI-compatible base URL for a saved state record."""
        raw_url = record.get("openai_base_url") or record.get("endpoint_url")
        if not raw_url:
            raise ProviderError("Instance record has no endpoint URL.")
        return normalize_openai_base_url(str(raw_url))

    @classmethod
    def hourly_rate(cls, gpu_type: str, **options: Any) -> float:
        """Return the estimated hourly USD rate for a GPU type."""
        return 0.0

    def secret_env_names(self) -> tuple[str, ...]:
        """Return environment variable names holding secrets for this provider instance."""
        return tuple(self.capabilities.secret_env)

    @abstractmethod
    def provision(
        self,
        gpu_type: str,
        model_config: str,
        volume_id: str | None = None,
    ) -> InstanceInfo:
        """Create and start a GPU instance for the given model configuration.

        Args:
            gpu_type: Target GPU type identifier (e.g. ``"NVIDIA L40S"``).
            model_config: Path or name of the model YAML config.
            volume_id: Optional persistent network volume ID to mount at ``/workspace``.

        An implementation may also declare an ``ownership_ref`` keyword and attach it to
        the instance; it is passed only to implementations that declare it.

        Returns:
            InstanceInfo containing the instance ID and OpenAI-compatible endpoint URL.
        """

    @abstractmethod
    def wait_until_ready(self, instance_id: str, timeout: int = 180) -> str:
        """Poll ``/v1/models`` until HTTP 200 is returned and return the ready endpoint URL."""

    @abstractmethod
    def get_cost_estimate(self, instance_id: str) -> float:
        """Calculate estimated cumulative cost (USD) from launch time and hourly rate."""

    @abstractmethod
    def terminate(self, instance_id: str) -> None:
        """Permanently terminate the instance to stop all billing immediately.

        Implementations MUST terminate (delete) rather than stop/pause the instance.
        """

    def accepts_ownership_ref(self) -> bool:
        """Return True when ``provision`` declares an ``ownership_ref`` parameter.

        ``**kwargs`` alone does not count: it could swallow the reference silently.
        """
        try:
            parameter = inspect.signature(self.provision).parameters.get("ownership_ref")
        except (TypeError, ValueError):
            return False
        return parameter is not None and parameter.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )

    def get_instance_status(self, instance_id: str) -> InstanceStatusResult:
        """Ask the provider whether the instance still exists (default: unsupported)."""
        return InstanceStatusResult(detail="get_instance_status is not supported")

    def confirm_terminated(self, instance_id: str, *, timeout: float) -> TerminationConfirmation:
        """Wait up to ``timeout`` seconds for proof of termination (default: unsupported)."""
        return TerminationConfirmation(detail="confirm_terminated is not supported")

    def find_instances_by_ownership_ref(self, ownership_ref: str) -> OwnershipLookup:
        """Find instances created with ``ownership_ref`` (default: unsupported)."""
        return OwnershipLookup(ownership_ref=ownership_ref)

    @contextmanager
    def _python_managed_instance(
        self,
        gpu_type: str,
        model_config: str,
        *,
        volume_id: str | None,
        timeout: int,
        vllm_overrides: Mapping[str, Any] | None,
        on_provisioned: Callable[[InstanceInfo], None] | None,
        on_terminated: Callable[[InstanceInfo], None] | None,
        python_config: Mapping[str, Any],
    ) -> Iterator[InstanceInfo]:
        entry_capabilities = self.capabilities
        validate_provider_capabilities(
            entry_capabilities,
            provider_name=self.name or type(self).__name__,
        )
        assert isinstance(entry_capabilities, ProviderCapabilities)
        managed_lifecycle = bool(entry_capabilities.managed_lifecycle)
        billing = bool(entry_capabilities.billing)
        class_capabilities = python_config.get("class_capabilities")
        if class_capabilities is not None:
            # The stop responsibility and the timers follow the values the class check
            # accepted (the instance was checked to keep them before the start).
            managed_lifecycle = bool(class_capabilities.managed_lifecycle)
            billing = bool(class_capabilities.billing)
        provision_kwargs: dict[str, Any] = {
            "gpu_type": gpu_type,
            "model_config": model_config,
            "volume_id": volume_id,
        }
        if vllm_overrides:
            provision_kwargs["vllm_overrides"] = vllm_overrides
        controller = PythonStopController(self, on_terminated=on_terminated)
        raw_binding = python_config.get("binding")
        binding = raw_binding if isinstance(raw_binding, PythonInstanceBinding) else None
        instance: InstanceInfo | None = None
        confirmed_instance_id: str | None = None

        def _require_confirmed_id() -> None:
            current_instance_id = python_static_instance_id(instance)
            if current_instance_id != confirmed_instance_id:
                raise _PythonOwnStopError(
                    "instance_id changed after provisioning "
                    f"(expected {confirmed_instance_id!r}, got {current_instance_id!r})."
                )

        check_capabilities = python_config.get("check_capabilities")
        if callable(check_capabilities):
            # Right before provision(): the instance still keeps the class's billing,
            # managed_lifecycle and secret_env (nothing is provisioned otherwise).
            check_capabilities()
        # An interrupt while the working directory is restored after provision() is held
        # until the instance is owned (ID confirmed, controller bound, provisional record
        # and collision check), then raised so the normal stop handles it.
        interrupted: list[BaseException] = []
        try:
            try:
                with restore_working_directory(deferred=interrupted):
                    instance = self.provision(**provision_kwargs)
                    # Read and check the ID exactly once, before the working directory is
                    # restored (a value changed meanwhile is never used); every later step
                    # (records, timers, stop, guidance, cost queries) uses this value.
                    confirmed_instance_id = python_confirm_instance_id(instance)
                    if binding is not None:
                        binding.instance_id = confirmed_instance_id
                    controller.bind(instance, instance_id=confirmed_instance_id)
            except BaseException as exc:
                if interrupted:
                    if isinstance(exc, PythonInvalidInstanceIdError):
                        # The caller reports the invalid ID, then raises the interrupt.
                        exc.deferred_interrupt = interrupted[0]  # type: ignore[attr-defined]
                        raise
                    raise_deferred(interrupted)
                raise
            try:
                if on_provisioned is not None:
                    try:
                        on_provisioned(instance)
                    except BaseException as exc:
                        if getattr(exc, "skip_termination", False):
                            controller.discard()
                            try:
                                ComputeProvider.discard_provisioned_instance(
                                    self, confirmed_instance_id
                                )
                            except Exception:
                                pass
                        raise
            except BaseException:
                raise_deferred(interrupted)
                raise
            raise_deferred(interrupted)
            if callable(check_capabilities):
                # Right after provisioning (the provisional record and the collision check
                # are done), before the timers and the wait: provision() must not have
                # changed the class's billing, managed_lifecycle or secret_env. A mismatch
                # stops the instance through the normal stop below.
                check_capabilities()
            try:
                validate_inference_key_value(instance.api_key)
            except ProviderConfigError as exc:
                raise _PythonOwnValidationError(str(exc)) from None
            if managed_lifecycle and billing:
                controller.arm(
                    max_runtime_seconds=python_config.get("max_runtime_seconds"),
                    idle_timeout_seconds=python_config.get("idle_timeout_seconds"),
                )
            with restore_working_directory():
                ready_url = self.wait_until_ready(confirmed_instance_id, timeout=timeout)
            _require_confirmed_id()
            instance.endpoint_url = ready_url
            instance.status = InstanceStatus.READY
            controller.reset_idle()
            if controller.stop_started:
                reason = controller.stop_reason or "provider stop started"
                raise _PythonOwnStopError(f"{reason}; instance {confirmed_instance_id}")
            validate_ready = python_config.get("validate_ready")
            checked: dict[str, Any] = {}
            if callable(validate_ready):
                raw_checked = validate_ready(instance)
                if isinstance(raw_checked, Mapping):
                    checked = dict(raw_checked)
            _require_confirmed_id()
            if "api_key" in checked:
                instance.api_key = checked["api_key"]
            if "endpoint_url" in checked:
                instance.endpoint_url = checked["endpoint_url"]
            on_ready = python_config.get("on_ready")
            if callable(on_ready):
                on_ready(instance, checked, controller)
            _require_confirmed_id()
            if controller.stop_started:
                reason = controller.stop_reason or "provider stop started"
                raise _PythonOwnStopError(f"{reason}; instance {confirmed_instance_id}")
            yield instance
        finally:
            if instance is not None:
                try:
                    if confirmed_instance_id is None:
                        # No usable ID: never guess another ID to stop or remove.
                        controller.discard()
                    elif managed_lifecycle:
                        if not controller.discarded:
                            controller.terminate_now(confirmed_instance_id)
                    else:
                        controller.discard()
                finally:
                    controller.cancel_timers()

    def discard_provisioned_instance(self, instance_id: str) -> None:
        """Remove an instance from in-memory tracking and timers without terminating it."""
        lock = getattr(self, "_lock", None)
        if lock is not None and hasattr(lock, "__enter__"):
            with lock:
                ComputeProvider._discard_provisioned_instance_unlocked(self, instance_id)
        else:
            ComputeProvider._discard_provisioned_instance_unlocked(self, instance_id)

    def _discard_provisioned_instance_unlocked(self, instance_id: str) -> None:
        instances = getattr(self, "_instances", None)
        if isinstance(instances, dict):
            instances.pop(instance_id, None)
        for attr in ("_created_at", "_effective_rates"):
            mapping = getattr(self, attr, None)
            if isinstance(mapping, dict):
                mapping.pop(instance_id, None)
        for attr in ("_max_runtime_timers", "_idle_timers"):
            timers = getattr(self, attr, None)
            if isinstance(timers, dict):
                timer = timers.pop(instance_id, None)
                if timer is not None:
                    try:
                        timer.cancel()
                    except Exception:
                        pass

    @contextmanager
    def managed_instance(
        self,
        gpu_type: str,
        model_config: str,
        volume_id: str | None = None,
        timeout: int = 180,
        vllm_overrides: Mapping[str, Any] | None = None,
        on_provisioned: Callable[[InstanceInfo], None] | None = None,
        on_terminated: Callable[[InstanceInfo], None] | None = None,
        *,
        python_config: Mapping[str, Any] | None = None,
        ownership_ref: str | None = None,
    ) -> Iterator[InstanceInfo]:
        """Provision, wait for readiness, and guarantee termination on exit.

        ``on_provisioned`` runs immediately after ``provision`` returns (before
        readiness waiting) and ``on_terminated`` runs only after ``terminate``
        succeeds. Both hooks are optional for backward compatibility.

        ``ownership_ref`` is rejected before provisioning when the provider cannot
        attach it, so an untraceable instance is never started.
        """
        if ownership_ref is not None and (
            python_config is not None or not ComputeProvider.accepts_ownership_ref(self)
        ):
            raise ProviderConfigError("This provider does not support ownership_ref.")
        if python_config is not None:
            with ComputeProvider._python_managed_instance(
                self,
                gpu_type,
                model_config,
                volume_id=volume_id,
                timeout=timeout,
                vllm_overrides=vllm_overrides,
                on_provisioned=on_provisioned,
                on_terminated=on_terminated,
                python_config=python_config,
            ) as instance:
                yield instance
            return
        try:
            entry_capabilities = self.capabilities
        except Exception:
            entry_capabilities = None
        validate_provider_capabilities(
            entry_capabilities,
            provider_name=self.name or type(self).__name__,
        )
        assert isinstance(entry_capabilities, ProviderCapabilities)
        entry_managed_lifecycle = entry_capabilities.managed_lifecycle
        provision_kwargs: dict[str, Any] = {
            "gpu_type": gpu_type,
            "model_config": model_config,
            "volume_id": volume_id,
        }
        if vllm_overrides:
            provision_kwargs["vllm_overrides"] = vllm_overrides
        if ownership_ref is not None:
            provision_kwargs["ownership_ref"] = ownership_ref
        startup_guard_factory = getattr(self, "command_startup_guard", None)
        startup_guard_cm = (
            startup_guard_factory() if callable(startup_guard_factory) else nullcontext()
        )
        instance: InstanceInfo | None = None
        skip_termination_override = False
        try:
            with startup_guard_cm as startup_guard:
                instance = self.provision(**provision_kwargs)
                if on_provisioned is not None:
                    try:
                        on_provisioned(instance)
                    except BaseException as exc:
                        if getattr(exc, "skip_termination", False):
                            skip_termination_override = True
                            discard = getattr(self, "discard_provisioned_instance", None)
                            if callable(discard):
                                try:
                                    discard(instance.instance_id)
                                except Exception:
                                    pass
                        raise
                if startup_guard is not None:
                    finish_guard = getattr(self, "finish_startup_interrupt_guard", None)
                    if callable(finish_guard):
                        try:
                            finish_guard(instance.instance_id, startup_guard)
                        except BaseException as exc:
                            if getattr(exc, "skip_termination", False):
                                skip_termination_override = True
                            raise
            assert instance is not None
            ready_url = self.wait_until_ready(instance.instance_id, timeout=timeout)
            instance.endpoint_url = ready_url
            instance.status = InstanceStatus.READY
            yield instance
        finally:
            if instance is not None:
                final_managed_lifecycle: bool | None = None
                final_billing: bool | None = None
                try:
                    final_capabilities = self.capabilities
                except Exception:
                    final_capabilities = None
                if isinstance(final_capabilities, ProviderCapabilities):
                    managed_flag = final_capabilities.managed_lifecycle
                    billing_flag = final_capabilities.billing
                    if isinstance(managed_flag, bool):
                        final_managed_lifecycle = managed_flag
                    if isinstance(billing_flag, bool):
                        final_billing = billing_flag
                skip_termination = skip_termination_override or (
                    entry_managed_lifecycle is False
                    and final_managed_lifecycle is False
                    and final_billing is False
                )
                if not skip_termination:
                    self.terminate(instance.instance_id)
                    if on_terminated is not None:
                        on_terminated(instance)


def has_custom_hourly_rate(provider_target: Any) -> bool:
    """Return True when ``provider_target`` overrides ComputeProvider.hourly_rate."""
    hourly_rate_fn = getattr(provider_target, "hourly_rate", None)
    if not callable(hourly_rate_fn):
        return False
    hourly_func = getattr(hourly_rate_fn, "__func__", hourly_rate_fn)
    base_func = getattr(ComputeProvider.hourly_rate, "__func__", ComputeProvider.hourly_rate)
    return hourly_func is not base_func
