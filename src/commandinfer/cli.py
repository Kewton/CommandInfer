#!/usr/bin/env python3
"""CommandInfer CLI entrypoint for managing on-demand GPU inference pods.

Subcommands:
    up      Provision a RunPod GPU pod, wait for /v1/models readiness, and save state.
    exec    Provision (or reuse) a pod, inject COMMANDINFER_* env vars, run a command, and terminate.
    batch   Run a fixed-concurrency worker pool of JSONL tasks with budget/circuit-breaker guards.
    status  Show tracked instance details, readiness, and estimated cumulative cost.
    down    Permanently terminate a pod (never stop) and remove it from local state.
    bench   Run the multi-concurrency throughput benchmark (commandinfer.benchmarks.eval_throughput).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import argparse
import errno
import functools
import importlib
import inspect
import json
import math
import os
import secrets
import shlex
import signal
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from commandinfer import config as config_module
from commandinfer.vllm_proxy import DEFAULT_PROXY_IMAGE

if TYPE_CHECKING:
    from commandinfer.providers.base import InstanceInfo

DEFAULT_STATE_FILE = Path(".commandinfer") / "instances.json"
DEFAULT_CONTEXT_RESERVE = 4096
REDACTED_CHILD_ENV_KEYS = ("RUNPOD_API_KEY", "HF_TOKEN")
STATE_LOCK_TIMEOUT_SECONDS = 30.0
STATE_LOCK_POLL_SECONDS = 0.05
_COMMANDS = ("up", "exec", "batch", "status", "down", "bench", "config", "provider", "queue")
_UNSET = object()
_STATE_LOCKS = threading.local()


def _reset_python_provider_cache() -> None:
    module = sys.modules.get("commandinfer.providers.loader")
    if module is None:
        return
    reset = getattr(module, "reset_loaded_python_providers", None)
    if callable(reset):
        reset()


class StateFileError(RuntimeError):
    """Raised when the state file cannot be safely read or written."""


class StateLockError(StateFileError):
    """Raised when the state file lock cannot be created or held."""


class StateLockUnavailableError(StateLockError):
    """Raised when the state lock file cannot be created (for example read-only folder)."""


class StateLockTimeoutError(TimeoutError):
    """Raised when waiting for the state file lock times out."""


class _ReuseSelectionError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        excluded: Iterable[str] = (),
        unusable: Mapping[str, str] | None = None,
    ) -> None:
        self.excluded = list(excluded)
        self.unusable = dict(unusable or {})
        super().__init__(message)


class _ReuseClaim:
    def __init__(
        self,
        instance_id: str,
        record: dict[str, Any],
        *,
        excluded: list[str],
        unusable: Mapping[str, str] | None = None,
        claimed: bool,
        warning: str | None,
    ) -> None:
        self.instance_id = instance_id
        self.record = record
        self.excluded = excluded
        self.unusable = dict(unusable or {})
        self.claimed = claimed
        self.warning = warning


class _InstanceCollisionError(RuntimeError):
    def __init__(self, instance_id: str, existing_provider: str | None) -> None:
        self.instance_id = instance_id
        self.existing_provider = existing_provider
        super().__init__(instance_id)
        self.skip_termination = True


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer value: {value!r}") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"value must be a positive integer, got {parsed}")
    return parsed


def _non_negative_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer value: {value!r}") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError(f"value must be a non-negative integer, got {parsed}")
    return parsed


def _positive_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid float value: {value!r}") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"value must be a positive number, got {parsed}")
    return parsed


def _extract_vllm_overrides(args: argparse.Namespace) -> dict[str, int]:
    overrides: dict[str, int] = {}
    max_model_len = getattr(args, "max_model_len", None)
    max_num_seqs = getattr(args, "max_num_seqs", None)
    if max_model_len is not None:
        overrides["max_model_len"] = int(max_model_len)
    if max_num_seqs is not None:
        overrides["max_num_seqs"] = int(max_num_seqs)
    return overrides


def _absolute_state_path(path: Path) -> Path:
    """``path`` made absolute once, before a Python provider's code runs, so a change of
    the working directory by that code cannot redirect later state operations. Shared
    state operations take the path as given, as on main; temporary files fix their
    parent folder (as mkstemp's absolute path did).

    ``absolute()``, not ``resolve()``: symbolic links are kept as they are. When the
    working directory itself is gone the path is returned unchanged, as before.
    """
    try:
        return path.absolute()
    except OSError:
        return path


@contextmanager
def _state_lock(
    state_file: Path,
    *,
    create_parent: bool = True,
    timeout: float | None = None,
):
    """Acquire an exclusive advisory lock for ``state_file`` (reentrant per thread)."""
    import fcntl

    if timeout is None:
        timeout = STATE_LOCK_TIMEOUT_SECONDS
    key = os.path.abspath(str(state_file))
    held = getattr(_STATE_LOCKS, "held", None)
    if held is None:
        held = {}
        _STATE_LOCKS.held = held
    if key in held:
        held[key] += 1
        try:
            yield
        finally:
            held[key] -= 1
            if held[key] <= 0:
                del held[key]
        return

    parent = state_file.parent
    if create_parent:
        try:
            parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            reason = exc.strerror or type(exc).__name__
            raise StateLockUnavailableError(
                f"Cannot create state lock directory for {state_file.name}: {reason}"
            ) from None
    elif not parent.exists():
        yield
        return

    lock_path = state_file.with_name(state_file.name + ".lock")
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        raise StateLockUnavailableError(
            f"Cannot create state lock file ({state_file.name}.lock): {reason}"
        ) from None
    try:
        try:
            os.chmod(lock_path, 0o600)
        except OSError:
            pass
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise StateLockTimeoutError(
                        f"Timed out waiting for the state file lock ({state_file.name})."
                    ) from None
                time.sleep(STATE_LOCK_POLL_SECONDS)
        held[key] = 1
        try:
            yield
        finally:
            del held[key]
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
    finally:
        os.close(fd)


def _read_state_file_unlocked(state_file: Path) -> dict[str, dict[str, Any]]:
    if not state_file.exists():
        return {}
    if state_file.is_dir():
        raise StateFileError(f"{state_file.name} is a directory, not a state file.")
    try:
        with state_file.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError:
        raise StateFileError(
            f"State file {state_file.name} contains invalid JSON; refusing to overwrite it."
        ) from None
    except UnicodeDecodeError:
        raise StateFileError(
            f"State file {state_file.name} is not valid UTF-8; refusing to overwrite it."
        ) from None
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        raise StateFileError(f"Cannot read state file {state_file.name}: {reason}") from None
    if not isinstance(data, dict) or any(not isinstance(value, dict) for value in data.values()):
        raise StateFileError(
            f"State file {state_file.name} must contain a JSON object of instance records; "
            "refusing to overwrite it."
        )
    return data


def _write_state_file_unlocked(state_file: Path, state: dict[str, dict[str, Any]]) -> None:
    if not state:
        try:
            state_file.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            reason = exc.strerror or type(exc).__name__
            raise StateFileError(f"Cannot remove empty state file: {reason}") from None
        return
    with _prepared_state_file_unlocked(state_file, state) as prepared:
        _replace_state_file_unlocked(prepared.path, state_file)
        prepared.published = True


_TEMP_FILE_FLAGS = (
    os.O_WRONLY
    | os.O_CREAT
    | os.O_EXCL
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_CLOEXEC", 0)
)
_TEMP_NAME_ATTEMPTS = 100


@dataclass
class _TempFile:
    """A temporary file next to the state file; removed on exit unless published.

    ``path`` is set only once this process has created the file (``os.open`` with
    ``O_EXCL`` returned), so it never names a file someone else owns.
    """

    path: Path | None = None
    fd: int | None = None
    published: bool = False


def _fixed_temp_parent(parent: Path) -> Path:
    """The absolute folder for a temporary file, fixed once before any name is chosen.

    As mkstemp did (``os.path.abspath``), ``..`` is collapsed, so a long working directory
    with a relative ``../state.json`` still yields a short path. The collapsed path is used
    only when it is the same folder (device and inode) as ``parent`` itself, so a ``..``
    after a symbolic link never moves the file to another folder; otherwise the plain
    absolute path is kept.
    """
    absolute = _absolute_state_path(parent)
    try:
        collapsed = Path(os.path.abspath(parent))
    except (OSError, ValueError):
        return absolute
    if collapsed == absolute:
        return absolute
    try:
        expected = os.stat(parent)
        found = os.stat(collapsed)
    except (OSError, ValueError):
        return absolute
    if (expected.st_dev, expected.st_ino) == (found.st_dev, found.st_ino):
        return collapsed
    return absolute


@contextmanager
def _exclusive_temp_file(parent: Path, prefix: str, suffix: str) -> Iterator[_TempFile]:
    """Create a new 0600 file in ``parent`` and guarantee its cleanup.

    ``parent`` is made absolute before any name is chosen, so the cleanup reaches the
    same file after a change of the working directory. A candidate name is not owned:
    only a file this call created is closed and removed on exit (unless the caller
    marked it ``published``). A name that collided (``FileExistsError``), an open that
    failed for another reason (``EMFILE`` ...) or an interrupt before ``os.open``
    returned never removes the file of that name. When ``os.open`` returned a descriptor
    but the path was not recorded yet, the held descriptor proves the creation, so that
    candidate is removed.
    """
    parent = _fixed_temp_parent(parent)
    temp = _TempFile()
    candidate: Path | None = None
    creating: Path | None = None
    try:
        for _ in range(_TEMP_NAME_ATTEMPTS):
            candidate = parent / f"{prefix}{secrets.token_hex(4)}{suffix}"
            creating = None
            existed_before = True
            try:
                os.lstat(candidate)
            except FileNotFoundError:
                existed_before = False
            except OSError:
                existed_before = True
            if not existed_before:
                creating = candidate
            try:
                temp.fd = os.open(candidate, _TEMP_FILE_FLAGS, 0o600)
            except FileExistsError:
                creating = None
                continue
            temp.path = candidate
            break
        else:
            raise FileExistsError(errno.EEXIST, "No usable temporary file name found")
        yield temp
    finally:
        owned = temp.path
        if owned is None and temp.fd is not None:
            owned = candidate
        in_flight = sys.exc_info()[1]
        if (
            owned is None
            and creating is not None
            and not isinstance(in_flight, OSError)
            and not isinstance(getattr(in_flight, "__context__", None), OSError)
        ):
            try:
                created_stat = os.lstat(creating)
            except OSError:
                created_stat = None
            if (
                created_stat is not None
                and stat.S_ISREG(created_stat.st_mode)
                and created_stat.st_size == 0
            ):
                owned = creating
        if temp.fd is not None:
            try:
                os.close(temp.fd)
            except OSError:
                pass
            temp.fd = None
        if owned is not None and not temp.published:
            _discard_state_temp_file(owned)


@contextmanager
def _prepared_state_file_unlocked(
    state_file: Path,
    state: dict[str, dict[str, Any]],
) -> Iterator[_TempFile]:
    """Write ``state`` to a synced, closed 0600 temporary file next to ``state_file``.

    The caller publishes it inside the ``with`` block (``_replace_state_file_unlocked``,
    then ``published = True``); otherwise it is removed on exit, including on an
    interrupt. Only the write's ``OSError`` becomes ``StateFileError``; exceptions
    raised by the caller inside the block pass through unchanged.
    """
    parent = state_file.parent
    parent.mkdir(parents=True, exist_ok=True)
    with _exclusive_temp_file(parent, f".{state_file.name}.", ".tmp") as prepared:
        try:
            assert prepared.fd is not None
            os.fchmod(prepared.fd, 0o600)
            handle = os.fdopen(prepared.fd, "w", encoding="utf-8")
            prepared.fd = None
            with handle:
                json.dump(state, handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
        except OSError as exc:
            reason = exc.strerror or type(exc).__name__
            raise StateFileError(f"Cannot write state file: {reason}") from None
        yield prepared


def _replace_state_file_unlocked(tmp_path: Path, state_file: Path) -> None:
    """Publish a prepared temporary file as ``state_file``. Cleanup is the caller's."""
    try:
        os.replace(tmp_path, state_file)
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        raise StateFileError(f"Cannot write state file: {reason}") from None


def _discard_state_temp_file(tmp_path: Path) -> None:
    try:
        tmp_path.unlink()
    except OSError:
        pass


def load_state(
    state_file: Path,
    *,
    allow_unlocked_read: bool = False,
) -> dict[str, dict[str, Any]]:
    """Load tracked instances from the local JSON state file."""
    if not state_file.exists() and not state_file.parent.exists():
        return {}
    try:
        with _state_lock(state_file, create_parent=False):
            return _read_state_file_unlocked(state_file)
    except StateLockUnavailableError:
        if allow_unlocked_read:
            return _read_state_file_unlocked(state_file)
        raise


def _state_error_message(exc: BaseException) -> str:
    if isinstance(exc, OSError) and exc.strerror:
        return exc.strerror
    message = str(exc).strip()
    return message or type(exc).__name__


def save_state(state_file: Path, state: dict[str, dict[str, Any]]) -> None:
    """Persist tracked instances atomically under an exclusive lock (0600 permissions)."""
    with _state_lock(state_file, create_parent=True):
        _write_state_file_unlocked(state_file, state)


def update_state(
    state_file: Path,
    mutator: Callable[[dict[str, dict[str, Any]]], Any],
) -> Any:
    """Read-modify-write the state file under one lock, preserving other records."""
    with _state_lock(state_file, create_parent=True):
        state = load_state(state_file)
        result = mutator(state)
        save_state(state_file, state)
        return result


def _state_writable_reason(state_file: Path) -> str | None:
    try:
        with _state_lock(state_file, create_parent=True):
            _read_state_file_unlocked(state_file)
            parent = state_file.parent
            with _exclusive_temp_file(parent, f".{state_file.name}.", ".probe") as probe:
                assert probe.fd is not None
                fd, probe.fd = probe.fd, None
                os.close(fd)
    except Exception as exc:
        if isinstance(exc, OSError):
            reason = exc.strerror or type(exc).__name__
        else:
            reason = str(exc) or type(exc).__name__
        return reason
    return None


def instance_to_record(instance: InstanceInfo) -> dict[str, Any]:
    """Serialize an InstanceInfo into a JSON-compatible dictionary."""
    hourly_cost: float | None = instance.hourly_cost_usd
    if (
        isinstance(instance.metadata, Mapping)
        and instance.metadata.get("hourly_rate_known") is False
    ):
        hourly_cost = None
    record: dict[str, Any] = {
        "instance_id": instance.instance_id,
        "endpoint_url": instance.endpoint_url,
        "openai_base_url": instance.openai_base_url,
        "provider": instance.provider,
        "gpu_type": instance.gpu_type,
        "model_config": instance.model_config,
        "hourly_cost_usd": hourly_cost,
        "created_at": instance.created_at.isoformat(),
        "volume_id": instance.volume_id,
        "api_key": instance.api_key,
    }
    vllm_overrides = (
        instance.metadata.get("vllm_overrides") if isinstance(instance.metadata, Mapping) else None
    )
    if isinstance(vllm_overrides, Mapping) and vllm_overrides:
        record["vllm_overrides"] = dict(vllm_overrides)
    return record


def _provider_is_command(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().startswith("command:")
    if getattr(value, "provider_kind", None) == "command":
        return True
    record_name = getattr(value, "record_provider_name", None)
    return isinstance(record_name, str) and record_name.startswith("command:")


def _entry_is_python(value: Any) -> bool:
    from commandinfer.providers.loader import PythonProviderRef

    return isinstance(value, PythonProviderRef)


def _is_direct_python_name(value: Any) -> bool:
    if not isinstance(value, str) or ":" not in value:
        return False
    left, _right = value.rsplit(":", 1)
    return left.endswith(".py")


def _provider_is_python(value: Any) -> bool:
    if _entry_is_python(value):
        return True
    from commandinfer.providers.loader import (
        is_user_python_provider_class,
        split_direct_python_spec,
    )

    if isinstance(value, str) and split_direct_python_spec(value) is not None:
        return True
    return is_user_python_provider_class(value)


def _provider_is_user_defined(value: Any) -> bool:
    return _provider_is_command(value) or _provider_is_python(value)


@dataclass(frozen=True)
class _PythonApproval:
    ref: Any
    identity: tuple[str, int, int, int, int] | None


def _make_python_approval(ref: Any) -> _PythonApproval:
    from commandinfer.providers.loader import python_file_identity

    return _PythonApproval(ref=ref, identity=python_file_identity(ref.path))


class _ProviderHandle:
    """Resolved provider key and entry (class, factory, or Python reference)."""

    def __init__(
        self,
        key: str,
        entry: Any,
        approval: _PythonApproval | None = None,
        approval_raw: str | None = None,
    ) -> None:
        self.key = key
        self.entry = entry
        self.approval = approval
        self.approval_raw = approval_raw
        if self.is_python and self.approval is None:
            self.approval = _make_python_approval(entry)
        self._loaded: Any = None

    @property
    def is_python(self) -> bool:
        return _entry_is_python(self.entry)

    @property
    def is_command(self) -> bool:
        return _provider_is_command(self.entry) or _provider_is_command(self.key)

    @property
    def is_user_defined(self) -> bool:
        return self.is_command or self.is_python

    def load(self) -> Any:
        if self.is_python:
            if self._loaded is None:
                from commandinfer.providers.base import ProviderConfigError
                from commandinfer.providers.loader import (
                    load_python_provider,
                    python_file_identity,
                )

                if self.approval is None:
                    raise ProviderConfigError(
                        f"Python provider {self.key!r} has no approval record."
                    )
                current_identity = python_file_identity(self.approval.ref.path)
                if self.approval.identity is None or current_identity != self.approval.identity:
                    raise ProviderConfigError(
                        f"Python provider {self.approval.ref.record_key}: "
                        "file changed since approval; refusing to load."
                    )
                self._loaded = load_python_provider(
                    self.approval.ref,
                    expected_identity=self.approval.identity,
                )
            return self._loaded
        return self.entry


def _verify_handle_binding(
    command: str,
    handle: _ProviderHandle,
    *,
    args: argparse.Namespace | None = None,
    resolutions: _RecordResolutions | None = None,
) -> int | None:
    from commandinfer.providers.loader import (
        PythonProviderRef,
        python_file_identity,
    )

    if not handle.is_python or handle.approval is None:
        return None
    approval = handle.approval
    ref = approval.ref
    current_identity = python_file_identity(ref.path)
    if approval.identity is None or current_identity != approval.identity:
        print(
            f"[{command}] ERROR: Python provider {ref.record_key} changed after approval; "
            "refusing to load.",
            file=sys.stderr,
        )
        return 2
    if handle.approval_raw is not None:
        try:
            if args is not None:
                _key, entry = _args_provider_resolution(args, handle.approval_raw, resolutions)
            elif resolutions is not None:
                _key, entry = _resolve_record_provider(handle.approval_raw, resolutions)
            else:
                _key, entry = _resolve_provider(handle.approval_raw)
        except Exception as exc:
            print(
                f"[{command}] ERROR: Python provider {handle.approval_raw!r} could not be "
                f"resolved after approval ({type(exc).__name__}); refusing to load.",
                file=sys.stderr,
            )
            return 2
        if (
            not isinstance(entry, PythonProviderRef)
            or entry.record_key != ref.record_key
            or entry.path != ref.path
            or entry.class_name != ref.class_name
        ):
            print(
                f"[{command}] ERROR: Python provider {handle.approval_raw!r} changed after "
                "approval; refusing to load.",
                file=sys.stderr,
            )
            return 2
    return None


def _provider_handle(name: str) -> _ProviderHandle:
    key, entry = _resolve_provider(name)
    return _ProviderHandle(key, entry)


def _args_provider_handle(args: argparse.Namespace, fallback_name: str) -> _ProviderHandle:
    binding = getattr(args, "provider_binding", None)
    if isinstance(binding, _PythonApproval):
        raw = getattr(args, "provider", None)
        if not isinstance(raw, str):
            raw = binding.ref.record_key
        return _ProviderHandle(
            binding.ref.record_key,
            binding.ref,
            binding,
            approval_raw=raw,
        )
    return _provider_handle(fallback_name)


def _load_handle_class(
    command: str,
    handle: _ProviderHandle,
    *,
    args: argparse.Namespace | None = None,
    resolutions: _RecordResolutions | None = None,
) -> tuple[Any, int | None]:
    from commandinfer.providers.base import ProviderConfigError

    verify_error = _verify_handle_binding(
        command,
        handle,
        args=args,
        resolutions=resolutions,
    )
    if verify_error is not None:
        return None, verify_error
    try:
        return handle.load(), None
    except ProviderConfigError as exc:
        print(f"[{command}] ERROR: {exc}", file=sys.stderr)
        return None, 2


class _PythonRecordError(RuntimeError):
    """Internal error for Python provider state record updates."""


def _python_create_provider(
    command: str,
    provider_cls: Any,
    args: argparse.Namespace,
    subcommand: str,
    provider_factory: Callable[..., Any] | None,
    *,
    is_python: bool,
    **common: Any,
) -> tuple[Any, int | None]:
    from commandinfer.providers.base import ProviderConfigError
    from commandinfer.providers.loader import check_python_provider_instance

    try:
        provider = _create_provider(provider_cls, args, subcommand, provider_factory, **common)
        if is_python:
            check_python_provider_instance(provider, provider_cls)
        return provider, None
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as exc:
        if not is_python:
            raise
        if isinstance(exc, ProviderConfigError):
            message = str(exc)
            if len(message) > 200:
                message = message[:200]
            print(f"[{command}] ERROR: {message}", file=sys.stderr)
        else:
            print(
                f"[{command}] ERROR: Python provider could not be created ({type(exc).__name__}).",
                file=sys.stderr,
            )
        return None, 2


def _python_record_target(entry: Any) -> dict[str, str] | None:
    """The normalized file path and class name of a Python provider reference."""
    from commandinfer.providers.loader import PythonProviderRef

    if not isinstance(entry, PythonProviderRef):
        return None
    return {"path": str(entry.path), "class": str(entry.class_name)}


def _python_selected_definition_secret_env(entry: Any) -> tuple[str, ...]:
    """The selected YAML definition's secret_env for a Python provider reference (empty
    for a direct path or another provider type); recorded with the class's names."""
    from commandinfer.providers.loader import PythonProviderRef

    if not isinstance(entry, PythonProviderRef):
        return ()
    return tuple(name for name in entry.secret_env if isinstance(name, str) and name)


def _python_yaml_secret_env_names() -> tuple[str, ...]:
    """Secret variable names declared by every provider definition YAML, read before a
    Python provider's code runs.

    The configuration folder may be given as a relative path, and the provider's code may
    change the working directory, after which a later scan would look in the wrong folder.
    The names are kept for the command and stripped again when a child environment is
    built, together with ``child_secret_env_names()``; they are never saved to the state
    file.
    """
    from commandinfer.providers.registry import command_definition_secret_env_names

    return command_definition_secret_env_names(warn=True)


def _python_code(
    target: Any,
    *,
    python: bool = False,
    deferred: list[BaseException] | None = None,
) -> AbstractContextManager[None]:
    """Wrap a call into a user Python provider (``target`` is its class or instance): the
    working directory is restored when the call ends. Built-in and command providers get a
    context that does nothing. ``python=True`` is passed where the caller already knows
    the provider is a Python one, so the object's own class is not consulted."""
    if python:
        from commandinfer.providers.base import restore_working_directory

        return restore_working_directory(deferred=deferred)
    from commandinfer.providers.loader import python_code_guard

    return python_code_guard(target, deferred=deferred)


def _python_secret_env_names_checked(
    provider: Any,
    provider_cls: Any,
    *,
    seen: dict[str, None] | None,
) -> tuple[str, ...]:
    """The instance keeps the class's billing, managed_lifecycle and secret_env (checked
    before and after ``secret_env_names()``); returns every secret name declared so far in
    this command (``seen``), the class's checked ``secret_env`` included."""
    from commandinfer.providers.loader import collect_python_secret_env_names

    return collect_python_secret_env_names(provider, provider_cls, seen)


def _python_check_capabilities(provider: Any, provider_cls: Any) -> None:
    """Compare the instance's billing, managed_lifecycle and secret_env with the class's
    (no ``secret_env_names()`` call); raises ``PythonProviderValidationError``."""
    from commandinfer.providers.loader import check_python_instance_capabilities

    with _python_code(provider, python=True):
        check_python_instance_capabilities(provider, provider_cls)


def _python_validate_inference_key_value(value: Any) -> None:
    from commandinfer.providers.base import (
        ProviderConfigError,
        _PythonOwnValidationError,
        validate_inference_key_value,
    )

    try:
        validate_inference_key_value(value)
    except ProviderConfigError as exc:
        raise _PythonOwnValidationError(str(exc)) from None


def _python_validate_inference_key(instance: InstanceInfo) -> None:
    _python_validate_inference_key_value(instance.api_key)


def _python_validate_before_start(
    provider: Any,
    provider_cls: Any,
    *,
    seen: dict[str, None],
) -> tuple[int, str] | None:
    from commandinfer.providers.base import PythonProviderValidationError, python_error_text

    try:
        _python_secret_env_names_checked(provider, provider_cls, seen=seen)
    except PythonProviderValidationError as exc:
        return 2, python_error_text(exc)
    return None


def _python_rate_number(value: Any) -> float | None:
    """Hourly rate after readiness: a negative, non-finite or unconvertible value is unknown."""
    from commandinfer.providers.base import python_hourly_rate_number

    return python_hourly_rate_number(value)


def _python_cost_estimate_for_budget(value: Any, *, budget_enabled: bool) -> tuple[Any, bool]:
    """Normalize a Python provider cost estimate for the batch budget guard.

    Returns ``(estimate, remember)``.  ``NaN`` and ``-inf`` are unknown (``None``) and
    never replace the last estimate.  ``+inf`` still reports over budget when a budget
    cap is configured and is remembered so concurrent re-reads see it; the summary
    keeps its own last finite estimate separately.  Other values keep their previous
    pass-through behavior for ``batch._safe_cost()`` to convert.
    """
    if type(value) is float:
        if math.isfinite(value):
            return value, True
        if value == math.inf and budget_enabled:
            return value, True
        return None, False
    if type(value) is int:
        try:
            number = float(value)
        except OverflowError:
            return None, False
        if math.isfinite(number):
            return number, True
        return None, False
    return value, True


def _python_static_rate_number(value: Any) -> float | None:
    """Rate for the provisional record: built-in int/float only, no user ``__float__``.

    A value that cannot be converted (for example an int too large for a float) is unknown.
    """
    if type(value) not in (int, float):
        return None
    try:
        rate = float(value)
    except (OverflowError, ValueError):
        return None
    if not math.isfinite(rate) or rate < 0:
        return None
    return rate


def _python_static_text(value: Any) -> str | None:
    if not issubclass(type(value), str):
        return None
    return str.__str__(value)


def _python_static_created_at(value: Any) -> str | None:
    """Creation time for the provisional record without running user code.

    A datetime is formatted only when it is naive or uses the built-in ``timezone``; a
    user ``tzinfo`` could run code, so that value is treated as unreadable here.
    """
    if issubclass(type(value), datetime):
        tzinfo = datetime.__dict__["tzinfo"].__get__(value, datetime)
        if tzinfo is not None and type(tzinfo) is not timezone:
            return None
        try:
            return datetime.isoformat(value)
        except Exception:
            return None
    text = _python_static_text(value)
    return text if text else None


def _python_hourly_cost_static(instance: InstanceInfo) -> float | None:
    """Hourly rate for the provisional record, read without running user code.

    A rate whose ``metadata`` cannot be read statically is treated as unknown.
    """
    from commandinfer.providers.base import python_static_attribute

    metadata = python_static_attribute(instance, "metadata")
    if not issubclass(type(metadata), dict):
        return None
    if dict.get(metadata, "hourly_rate_known") is False:
        return None
    return _python_static_rate_number(python_static_attribute(instance, "hourly_cost_usd"))


def _python_hourly_cost_value(instance: InstanceInfo) -> float | None:
    """Hourly rate after readiness, read from the instance's actual attributes."""
    metadata = instance.metadata
    if isinstance(metadata, Mapping) and metadata.get("hourly_rate_known") is False:
        return None
    return _python_rate_number(instance.hourly_cost_usd)


def _python_rate_label(hourly: Any) -> str:
    rate = _python_rate_number(hourly)
    if rate is None:
        return "unknown/hr"
    return f"${rate:.2f}/hr"


def _python_validate_pre_ready(
    provider: Any,
    provider_cls: Any,
    instance: InstanceInfo,
    *,
    seen: dict[str, None],
) -> dict[str, Any]:
    names = _python_secret_env_names_checked(provider, provider_cls, seen=seen)
    api_key = instance.api_key
    _python_validate_inference_key_value(api_key)
    # Reading the instance may run user code: the three values must still be the class's.
    _python_check_capabilities(provider, provider_cls)
    return {
        "api_key": api_key,
        "secret_env_names": names,
    }


def _python_snapshot_connection(
    provider: Any,
    provider_cls: Any,
    instance: InstanceInfo,
    *,
    seen: dict[str, None],
) -> dict[str, Any]:
    names = _python_secret_env_names_checked(provider, provider_cls, seen=seen)
    snapshot: dict[str, Any] = {
        "api_key": instance.api_key,
        "secret_env_names": names,
        "endpoint_url": instance.endpoint_url,
        "openai_base_url": instance.openai_base_url,
        "hourly_cost_usd": _python_hourly_cost_value(instance),
        "gpu_type": instance.gpu_type,
        "model_config": instance.model_config,
        "volume_id": instance.volume_id,
        "created_at": instance.created_at,
    }
    _python_validate_inference_key_value(snapshot["api_key"])
    # Checked last, before the record is published: reading the instance may run user
    # code, and the three values must still be the class's.
    _python_check_capabilities(provider, provider_cls)
    return snapshot


def _python_validate_ready(
    provider: Any,
    provider_cls: Any,
    instance: InstanceInfo,
    *,
    seen: dict[str, None],
) -> dict[str, Any]:
    return _python_snapshot_connection(provider, provider_cls, instance, seen=seen)


class _PythonTrace:
    def __init__(self, *, managed: bool = True) -> None:
        self.managed = managed
        self.provider_key: str | None = None
        self.instance_id: str | None = None
        self.terminated_confirmed = False
        self.record_error: BaseException | None = None


def _python_manual_guidance(instance_id: str, provider_key: str | None) -> str:
    if provider_key:
        quoted = shlex.quote(provider_key)
        return (
            f"Manually delete instance {instance_id} in your cloud provider, then remove its "
            f"tracked record with `commandinfer down {instance_id} --provider {quoted}` once "
            "the provider is available."
        )
    return (
        f"Manually delete instance {instance_id} in your cloud provider and remove its tracked "
        "record."
    )


def _python_require_instance_id(instance: Any, expected_id: str) -> None:
    from commandinfer.providers.base import python_static_instance_id

    current_id = python_static_instance_id(instance)
    if current_id != expected_id:
        from commandinfer.providers.base import _PythonOwnStopError

        raise _PythonOwnStopError(
            "instance_id changed after provisioning "
            f"(expected {expected_id!r}, got {current_id!r})."
        )


def _python_created_at_value(value: Any) -> str | None:
    if isinstance(value, datetime):
        try:
            return datetime.isoformat(value)
        except Exception:
            return None
    if isinstance(value, str) and value:
        return value
    return None


def _python_provisional_record(
    instance: InstanceInfo,
    provider_key: str,
    *,
    instance_id: str,
    in_use_by: str | None,
    class_capabilities: Any = None,
    secret_env_names: Iterable[str] = (),
    target: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Build the first record from static values only (no user method or property runs)."""
    from commandinfer.providers.base import python_static_attribute

    created_at = _python_static_created_at(python_static_attribute(instance, "created_at"))
    record: dict[str, Any] = {
        "instance_id": instance_id,
        "endpoint_url": "",
        "openai_base_url": "",
        "provider": provider_key,
        "gpu_type": _python_static_text(python_static_attribute(instance, "gpu_type")) or "",
        "model_config": (
            _python_static_text(python_static_attribute(instance, "model_config")) or ""
        ),
        "hourly_cost_usd": _python_hourly_cost_static(instance),
        "created_at": created_at or datetime.now(timezone.utc).isoformat(),
        "volume_id": _python_static_text(python_static_attribute(instance, "volume_id")),
        "api_key": None,
    }
    names = tuple(dict.fromkeys(name for name in secret_env_names if isinstance(name, str)))
    if class_capabilities is not None:
        # A Python provider record (design v21/v22): its type, the class check's values at
        # provisioning (down, status and --reuse compare them with the class as it is
        # then, and never decide from them alone), and the selected YAML definition's and
        # the class's secret names, kept even when empty.
        record[STATE_PROVIDER_KIND_KEY] = PYTHON_RECORD_KIND
        record[STATE_MANAGED_LIFECYCLE_KEY] = bool(class_capabilities.managed_lifecycle)
        record[STATE_BILLING_KEY] = bool(class_capabilities.billing)
        record[STATE_PYTHON_PROVISION_ID_KEY] = secrets.token_hex(16)
        record[STATE_SECRET_ENV_NAMES_KEY] = list(names)
        if target:
            # The normalized file and class at provisioning (design v23); compared with
            # the trusted definition later and never used to load anything.
            record[STATE_PYTHON_TARGET_KEY] = dict(target)
    elif names:
        record[STATE_SECRET_ENV_NAMES_KEY] = list(names)
    if in_use_by:
        record["in_use_by"] = in_use_by
        record["in_use_pid"] = os.getpid()
    return record


def _unstripped_secret_env_names_from_names(names: Iterable[str]) -> tuple[str, ...]:
    from commandinfer.providers.registry import child_secret_env_names

    baseline = set(child_secret_env_names(()))
    extras: list[str] = []
    for name in names:
        if name in baseline:
            continue
        if name not in child_secret_env_names((name,)):
            continue
        extras.append(name)
    return tuple(dict.fromkeys(extras))


def _python_ready_record(
    provisional: Mapping[str, Any],
    checked: Mapping[str, Any],
    *,
    in_use_by: str | None = None,
    vllm_overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    record = dict(provisional)
    record["api_key"] = checked.get("api_key")
    record["endpoint_url"] = str(checked.get("endpoint_url") or "")
    record["openai_base_url"] = str(checked.get("openai_base_url") or "")
    # The rate checked after readiness always wins; a missing value is unknown, never the
    # provisional rate.
    record["hourly_cost_usd"] = _python_rate_number(checked.get("hourly_cost_usd"))
    for field_name in ("gpu_type", "model_config"):
        value = checked.get(field_name)
        if isinstance(value, str):
            record[field_name] = value
    if "volume_id" in checked:
        volume_id = checked.get("volume_id")
        record["volume_id"] = volume_id if isinstance(volume_id, str) else None
    # Keep the provisioning time unless the instance reports its own creation time; never
    # replace it with the readiness time.
    created_at = _python_created_at_value(checked.get("created_at"))
    if created_at is not None:
        record["created_at"] = created_at
    record.pop("api_key_env", None)
    if isinstance(vllm_overrides, Mapping) and vllm_overrides:
        record["vllm_overrides"] = dict(vllm_overrides)
    secret_names = checked.get("secret_env_names", ())
    if isinstance(secret_names, str) or not isinstance(secret_names, Iterable):
        secret_names = ()
    names = tuple(dict.fromkeys(name for name in secret_names if isinstance(name, str) and name))
    if names or provisional.get(STATE_PROVIDER_KIND_KEY) == PYTHON_RECORD_KIND:
        # Kept even when empty for a Python provider record (design v22); the names
        # declared at provisioning stay.
        saved = provisional.get(STATE_SECRET_ENV_NAMES_KEY)
        earlier = [n for n in saved if isinstance(n, str) and n] if isinstance(saved, list) else []
        record[STATE_SECRET_ENV_NAMES_KEY] = list(dict.fromkeys([*earlier, *names]))
    else:
        record.pop(STATE_SECRET_ENV_NAMES_KEY, None)
    if in_use_by:
        record["in_use_by"] = in_use_by
        record["in_use_pid"] = os.getpid()
    return record


def _python_print_validation_error(command: str, message: str) -> None:
    print(f"[{command}] ERROR: {message}", file=sys.stderr)


def _python_report_invalid_instance_id(command: str, *, managed: bool) -> None:
    print(
        f"[{command}] ERROR: Python provider returned an invalid instance_id from provision(); "
        "the instance cannot be identified, so nothing was terminated, recorded, or removed.",
        file=sys.stderr,
    )
    if managed:
        print(
            f"[{command}] ERROR: termination could not be confirmed. Check your cloud provider "
            "manually for an instance this provider may have created and delete it there.",
            file=sys.stderr,
        )


def _python_trace_failure(
    command: str,
    trace: _PythonTrace,
    exc: BaseException,
    *,
    provider_key: str | None,
) -> int:
    from commandinfer.providers.base import (
        PythonInvalidInstanceIdError,
        PythonProviderStopError,
        PythonProviderValidationError,
        python_error_text,
    )

    if isinstance(exc, PythonInvalidInstanceIdError) and not trace.instance_id:
        _python_report_invalid_instance_id(command, managed=trace.managed)
        # An interrupt held while the working directory was restored after provision()
        # is raised once the invalid ID has been reported.
        deferred_interrupt = getattr(exc, "deferred_interrupt", None)
        if isinstance(deferred_interrupt, BaseException):
            raise deferred_interrupt
        return 1
    if trace.instance_id and trace.managed and not trace.terminated_confirmed:
        # An instance was provisioned under a confirmed ID and its stop is not confirmed:
        # this guidance wins over every error classification (exit 1, record kept).
        # Here the exception normally comes from the provider's terminate(); only messages
        # this CLI wrote itself are shown, anything else by type only.
        if isinstance(exc, _PythonRecordError):
            print(f"[{command}] ERROR: {exc}", file=sys.stderr)
        else:
            print(
                f"[{command}] ERROR: Python provider failed ({type(exc).__name__}).",
                file=sys.stderr,
            )
        print(
            f"[{command}] ERROR: termination of instance {trace.instance_id} could not be "
            "confirmed.",
            file=sys.stderr,
        )
        print(
            f"[{command}] ERROR: {_python_manual_guidance(trace.instance_id, provider_key)}",
            file=sys.stderr,
        )
        return 1
    if isinstance(exc, PythonProviderValidationError):
        # CommandInfer's own check messages only; a provider's own text is never shown.
        _python_print_validation_error(command, python_error_text(exc))
        return 2
    if isinstance(exc, _PythonRecordError):
        print(f"[{command}] ERROR: {exc}", file=sys.stderr)
    elif isinstance(exc, PythonProviderStopError):
        print(f"[{command}] ERROR: {python_error_text(exc)}", file=sys.stderr)
        if trace.instance_id and not trace.terminated_confirmed and trace.managed:
            print(
                f"[{command}] ERROR: {_python_manual_guidance(trace.instance_id, provider_key)}",
                file=sys.stderr,
            )
        return 1
    else:
        print(
            f"[{command}] ERROR: Python provider failed ({type(exc).__name__}).",
            file=sys.stderr,
        )
    if trace.instance_id and not trace.terminated_confirmed and trace.managed:
        print(
            f"[{command}] ERROR: termination of instance {trace.instance_id} could not be "
            "confirmed.",
            file=sys.stderr,
        )
        print(
            f"[{command}] ERROR: {_python_manual_guidance(trace.instance_id, provider_key)}",
            file=sys.stderr,
        )
    return 1


def _python_record_owned(
    state: Mapping[str, Any],
    instance_id: str,
    own_record: Mapping[str, Any] | None,
) -> bool:
    """Return True when ``state[instance_id]`` is still the record this process wrote."""
    if not isinstance(own_record, Mapping):
        return False
    current = state.get(instance_id)
    if not isinstance(current, Mapping):
        return False
    # The type and the provisioning target must also match (design v25); records that
    # have neither (older forms) keep the name and creation-time comparison.
    if current.get(STATE_PROVIDER_KIND_KEY) != own_record.get(STATE_PROVIDER_KIND_KEY):
        return False
    if current.get(STATE_PYTHON_TARGET_KEY) != own_record.get(STATE_PYTHON_TARGET_KEY):
        return False
    # Each provision gets its own CommandInfer-generated id (carried from the provisional
    # record to the ready one); records without one keep the comparison below.
    if current.get(STATE_PYTHON_PROVISION_ID_KEY) != own_record.get(STATE_PYTHON_PROVISION_ID_KEY):
        return False
    return current.get("provider") == own_record.get("provider") and current.get(
        "created_at"
    ) == own_record.get("created_at")


def _python_remove_owned_record(
    state_file: Path,
    instance_id: str,
    own_record: Mapping[str, Any] | Callable[[], Mapping[str, Any] | None] | None,
) -> str:
    """Remove ``state[instance_id]`` only while it is still this process's record.

    ``own_record`` may be a callable; it is evaluated after the state lock is taken, so it
    sees an ownership update committed under the same lock. Returns ``"removed"``,
    ``"kept"`` (a different record is there now and was left in place) or ``"absent"``.
    """
    state_file = _absolute_state_path(state_file)
    with _state_lock(state_file, create_parent=True):
        state = load_state(state_file)
        expected = own_record() if callable(own_record) else own_record
        if _python_record_owned(state, instance_id, expected):
            state.pop(instance_id, None)
            save_state(state_file, state)
            return "removed"
        return "kept" if instance_id in state else "absent"


def _python_commit_owned_record(
    state_file: Path,
    instance_id: str,
    record: dict[str, Any],
    *,
    expected_owner: Callable[[], Mapping[str, Any] | None],
    stop_started: Callable[[], bool],
    commit_owner: Callable[[dict[str, Any]], None],
    publish_unless_stopped: Callable[[Callable[[], None]], bool] | None = None,
) -> bool:
    """Write the ready record and the new ownership value under one state lock.

    Returns False (nothing written) when a stop already started, checked both before
    the state is read and again right before the record is published. The temporary
    file is written and synced under the state lock only; ``publish_unless_stopped``
    (the stop controller's) runs just the last check, ``os.replace`` and the ownership
    update under the stop lock, so a timer can always start its stop while the data is
    being written, and cannot start one between the last check and the publish. Raises
    ``_PythonRecordError`` when the tracked record is no longer this process's.
    """
    # One absolute path for the lock, read, temporary file, publish and cleanup.
    state_file = _absolute_state_path(state_file)
    with _state_lock(state_file, create_parent=True):
        if stop_started():
            return False
        state = load_state(state_file)
        if not _python_record_owned(state, instance_id, expected_owner()):
            raise _PythonRecordError(
                f"Tracked record for instance {instance_id} was replaced or removed by "
                "another command; refusing to update it."
            )
        state[instance_id] = record
        # The temporary file is written and synced here, outside the stop lock. Its
        # cleanup (when it was not published) runs when this block exits, also outside
        # the stop lock, and covers an interrupt anywhere after it was created.
        with _prepared_state_file_unlocked(state_file, state) as prepared:

            def _publish() -> None:
                # Under the stop lock: only os.replace and the ownership update.
                _replace_state_file_unlocked(prepared.path, state_file)
                prepared.published = True
                commit_owner(record)

            try:
                if publish_unless_stopped is not None:
                    return publish_unless_stopped(_publish)
                if stop_started():
                    return False
                _publish()
                return True
            except BaseException:
                # Still under the state lock: make the ownership value match the file.
                _python_reconcile_committed_owner(state_file, instance_id, record, commit_owner)
                raise


def _python_reconcile_committed_owner(
    state_file: Path,
    instance_id: str,
    record: dict[str, Any],
    commit_owner: Callable[[dict[str, Any]], None],
) -> None:
    """After a failed or interrupted ready write, match the ownership value to the file.

    Called with the state lock still held. When the ready record did reach the file, it
    becomes the owner, so a later stop removes it; when it did not, the provisional owner
    stays. A failure here is swallowed so the original exception is kept.
    """
    try:
        if _python_record_owned(load_state(state_file), instance_id, record):
            commit_owner(record)
    except BaseException:
        pass


def _python_tracked_instance_id(context: Mapping[str, Any]) -> str:
    """The instance_id confirmed at provisioning (never re-read from the instance)."""
    binding = context.get("binding")
    instance_id = getattr(binding, "instance_id", None)
    if not isinstance(instance_id, str) or not instance_id:
        raise _PythonRecordError("Python provider instance_id was not confirmed.")
    return instance_id


def _python_lifecycle_callbacks(
    *,
    state_file: Path | None,
    provider_key: str,
    provider: Any,
    provider_cls: Any,
    trace: _PythonTrace,
    context: dict[str, Any],
    in_use_by: str | None = None,
    vllm_overrides: Mapping[str, Any] | None = None,
) -> tuple[Callable[[InstanceInfo], None], Callable[[InstanceInfo], None], dict[str, Any]]:
    from commandinfer.providers.base import PythonInstanceBinding
    from commandinfer.providers.loader import python_class_capabilities

    binding = PythonInstanceBinding()
    context["binding"] = binding
    if state_file is not None:
        # The provider's code runs in this process and may change the working directory.
        state_file = _absolute_state_path(state_file)

    def _confirmed_id() -> str:
        instance_id = binding.instance_id
        if not isinstance(instance_id, str) or not instance_id:
            raise _PythonRecordError("Python provider instance_id was not confirmed.")
        return instance_id

    def on_provisioned(instance: InstanceInfo) -> None:
        trace.provider_key = provider_key
        instance_id = _confirmed_id()
        trace.instance_id = instance_id
        context["instance_id"] = instance_id
        record = _python_provisional_record(
            instance,
            provider_key,
            instance_id=instance_id,
            in_use_by=in_use_by,
            class_capabilities=python_class_capabilities(provider_cls),
            secret_env_names=tuple(context.get("secret_names_seen") or ()),
            target=context.get("python_target"),
        )
        if state_file is None:
            return
        context["provisional"] = record
        try:
            _save_provisioned_record(state_file, instance_id, record, provider_key)
        except _InstanceCollisionError:
            raise
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            trace.record_error = exc
            raise _PythonRecordError(
                f"Failed to record instance {instance_id}: {_safe_exc_reason(exc)}"
            ) from None
        context["own_record"] = record

    def on_terminated(instance: InstanceInfo) -> None:
        trace.terminated_confirmed = True
        if state_file is None:
            return
        instance_id = _confirmed_id()
        try:
            _python_remove_owned_record(state_file, instance_id, lambda: context.get("own_record"))
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            trace.record_error = exc
            raise _PythonRecordError(
                f"Failed to remove state record for terminated instance "
                f"{instance_id}: {_safe_exc_reason(exc)}"
            ) from None

    seen = context.setdefault("secret_names_seen", {})

    def validate_ready(instance: InstanceInfo) -> dict[str, Any]:
        return _python_validate_ready(provider, provider_cls, instance, seen=seen)

    def check_capabilities() -> None:
        _python_check_capabilities(provider, provider_cls)

    def on_ready(
        instance: InstanceInfo,
        checked: Mapping[str, Any],
        controller: Any,
    ) -> None:
        context["checked"] = dict(checked)
        if state_file is None:
            return
        instance_id = _confirmed_id()
        provisional = context.get("provisional")
        if not isinstance(provisional, Mapping):
            raise _PythonRecordError(f"Missing provisional record for instance {instance_id}.")
        record = _python_ready_record(
            provisional,
            checked,
            in_use_by=in_use_by,
            vllm_overrides=vllm_overrides,
        )

        _python_commit_owned_record(
            state_file,
            instance_id,
            record,
            expected_owner=lambda: context.get("own_record"),
            stop_started=lambda: bool(controller.stop_started),
            commit_owner=lambda committed: context.__setitem__("own_record", committed),
            publish_unless_stopped=controller.publish_unless_stopped,
        )

    python_config: dict[str, Any] = {
        "validate_ready": validate_ready,
        "on_ready": on_ready,
        "max_runtime_seconds": context.get("max_runtime_seconds"),
        "idle_timeout_seconds": context.get("idle_timeout_seconds"),
        "binding": binding,
        # The stop responsibility and the timers follow the class check's values.
        "class_capabilities": python_class_capabilities(provider_cls),
        # Run right before provision(): the instance still keeps the class's values.
        "check_capabilities": check_capabilities,
    }
    return on_provisioned, on_terminated, python_config


def _provider_record_key(provider_cls: Any, fallback: str) -> str:
    record_name = getattr(provider_cls, "record_provider_name", None)
    if isinstance(record_name, str) and record_name:
        return record_name
    return fallback


def _safe_exc_reason(exc: BaseException) -> str:
    if isinstance(exc, OSError) and exc.strerror:
        return exc.strerror
    message = str(exc).strip()
    if not message:
        return type(exc).__name__
    if len(message) > 200:
        return message[:200] + "..."
    return message


def _build_instance_record(
    instance: InstanceInfo,
    provider_key: str,
    *,
    provider: Any = None,
    in_use_by: str | None = None,
    vllm_overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    record = instance_to_record(instance)
    record["provider"] = provider_key
    if isinstance(vllm_overrides, Mapping) and vllm_overrides:
        record["vllm_overrides"] = dict(vllm_overrides)
    provider_for_kind = provider if provider is not None else provider_key
    if _provider_is_command(provider_for_kind):
        record["api_key"] = None
        metadata = instance.metadata if isinstance(instance.metadata, Mapping) else {}
        api_key_env = metadata.get("api_key_env")
        if isinstance(api_key_env, str) and api_key_env:
            record["api_key_env"] = api_key_env
    if provider is not None:
        extra_secret_envs = _unstripped_secret_env_names(provider)
        if extra_secret_envs:
            record[STATE_SECRET_ENV_NAMES_KEY] = list(extra_secret_envs)
    if in_use_by:
        record["in_use_by"] = in_use_by
        record["in_use_pid"] = os.getpid()
    return record


def _save_provisioned_record(
    state_file: Path,
    instance_id: str,
    record: dict[str, Any],
    provider_key: str,
) -> None:
    from commandinfer.providers.registry import UnknownProviderError

    def _mutate(state: dict[str, dict[str, Any]]) -> None:
        existing = state.get(instance_id)
        if existing is not None:
            if existing.get(STATE_PROVIDER_KIND_KEY) == PYTHON_RECORD_KIND:
                # A Python record is never overwritten by another provider type, whatever
                # its name resolves to now (design v23), nor by a Python provider of
                # another file or class (design v24). Records without a target keep the
                # name comparison below.
                if record.get(STATE_PROVIDER_KIND_KEY) != PYTHON_RECORD_KIND:
                    raise _InstanceCollisionError(instance_id, existing.get("provider"))
                saved_target = existing.get(STATE_PYTHON_TARGET_KEY)
                if saved_target is not None and saved_target != record.get(STATE_PYTHON_TARGET_KEY):
                    raise _InstanceCollisionError(instance_id, existing.get("provider"))
                # Nor by a record whose billing or stop responsibility differs from the
                # saved one (design v25); a saved value that is not a bool also collides.
                for key in (STATE_MANAGED_LIFECYCLE_KEY, STATE_BILLING_KEY):
                    if key in existing:
                        saved = existing[key]
                        if type(saved) is not bool or saved is not record.get(key):
                            raise _InstanceCollisionError(instance_id, existing.get("provider"))
            raw_provider = existing.get("provider")
            if isinstance(raw_provider, str) and _is_direct_python_name(raw_provider):
                existing_provider: str | None = raw_provider
            else:
                try:
                    existing_provider = _record_provider_name(existing)
                except UnknownProviderError:
                    existing_provider = None
                if existing_provider is not None:
                    try:
                        existing_provider, _existing_cls = _resolve_provider(existing_provider)
                    except (UnknownProviderError, ValueError):
                        pass
            if existing_provider != provider_key:
                raise _InstanceCollisionError(instance_id, existing_provider)
        state[instance_id] = record

    update_state(state_file, _mutate)


def _remove_state_record(state_file: Path, instance_id: str) -> str:
    """Remove a non-Python provider's record (command, runpod and other types).

    Under the state lock, a record that is now a Python provider record (saved under the
    same ID by another command while this one ran) is left in place (design v24).
    Returns ``"removed"``, ``"kept"`` or ``"absent"``.
    """
    outcome = "absent"

    def _mutate(state: dict[str, dict[str, Any]]) -> None:
        nonlocal outcome
        current = state.get(instance_id)
        if current is None:
            outcome = "absent"
            return
        if isinstance(current, Mapping) and (
            current.get(STATE_PROVIDER_KIND_KEY) == PYTHON_RECORD_KIND
        ):
            outcome = "kept"
            return
        state.pop(instance_id, None)
        outcome = "removed"

    update_state(state_file, _mutate)
    return outcome


def _mark_record_in_use(state_file: Path, instance_id: str, command: str) -> None:
    def _mutate(state: dict[str, dict[str, Any]]) -> None:
        record = state.get(instance_id)
        if record is None:
            raise StateFileError(
                f"Tracked instance {instance_id} disappeared before it could be marked in use."
            )
        record["in_use_by"] = command
        record["in_use_pid"] = os.getpid()

    update_state(state_file, _mutate)


def _clear_record_in_use(state_file: Path, instance_id: str, command: str) -> None:
    def _mutate(state: dict[str, dict[str, Any]]) -> None:
        record = state.get(instance_id)
        if record is None:
            return
        if record.get("in_use_by") != command or record.get("in_use_pid") != os.getpid():
            return
        record.pop("in_use_by", None)
        record.pop("in_use_pid", None)

    try:
        update_state(state_file, _mutate)
    except Exception:
        pass


def _script_record_connection_error(
    record: Mapping[str, Any],
    provider_key: str,
    *,
    python: bool,
) -> str | None:
    raw_url = record.get("openai_base_url")
    reason: str | None = None
    if not isinstance(raw_url, str) or not raw_url.strip():
        reason = "has no usable endpoint URL (provisioning may be incomplete)"
    else:
        try:
            from commandinfer.providers.endpoint import validate_endpoint_url

            validate_endpoint_url(raw_url)
        except Exception:
            reason = "has an invalid endpoint URL"
    if reason is None:
        return None
    instance_id = str(record.get("instance_id") or "")
    label = "Python provider instance" if python else "command instance"
    displayed_key = shlex.quote(provider_key) if python else provider_key
    return (
        f"Tracked {label} '{instance_id}' {reason}; refusing to reuse it. "
        f"Run `commandinfer down {instance_id} --provider {displayed_key}` to remove it."
    )


def _command_record_connection_error(
    record: Mapping[str, Any],
    resolutions: _RecordResolutions | None = None,
) -> str | None:
    try:
        raw_provider = _record_provider_name(record)
    except Exception:
        return None
    provider_key = raw_provider
    provider_is_command = raw_provider.startswith("command:")
    provider_is_python = _is_direct_python_name(raw_provider)
    try:
        provider_key, provider_cls = _resolve_record_provider(raw_provider, resolutions)
    except Exception:
        if provider_is_python:
            return _script_record_connection_error(record, provider_key, python=True)
        if not provider_is_command:
            return None
    else:
        provider_is_command = (
            provider_is_command
            or _provider_is_command(provider_cls)
            or _provider_is_command(provider_key)
        )
        provider_is_python = (
            provider_is_python
            or _entry_is_python(provider_cls)
            or _provider_is_python(provider_cls)
            or _provider_is_python(provider_key)
        )
    if provider_is_command:
        return _script_record_connection_error(record, provider_key, python=False)
    if provider_is_python:
        return _script_record_connection_error(record, provider_key, python=True)
    return None


def _print_skipped_unusable(command: str, unusable: Mapping[str, str]) -> None:
    if not unusable:
        return
    ids = sorted(unusable)
    print(
        f"[{command}] WARNING: Skipping unusable instance(s): {', '.join(ids)}",
        file=sys.stderr,
    )
    for instance_id in ids:
        print(f"[{command}] WARNING: {unusable[instance_id]}", file=sys.stderr)


def _args_provider_resolution(
    args: argparse.Namespace,
    name: str,
    resolutions: _RecordResolutions | None = None,
) -> tuple[str, Any]:
    """Resolve ``name`` for ``args``: main()'s resolution of --provider is used when the
    name is the one it resolved (the definition is not opened again, as on main);
    otherwise the command's resolutions are used, when given, so a failure is kept."""
    resolved = getattr(args, "provider_resolved", None)
    if (
        isinstance(resolved, tuple)
        and len(resolved) == 2
        and isinstance(name, str)
        and name.strip() == resolved[0]
    ):
        return resolved
    if resolutions is not None:
        return _resolve_record_provider(name, resolutions)
    return _resolve_provider(name)


def _explicit_provider_context(
    args: argparse.Namespace,
    resolutions: _RecordResolutions | None = None,
) -> tuple[str | None, bool, _PythonApproval | None]:
    explicit = getattr(args, "provider_explicit", None)
    if explicit is None:
        return None, False, None
    binding = getattr(args, "provider_binding", None)
    if isinstance(binding, _PythonApproval) and binding.ref.record_key == explicit:
        return explicit, True, binding
    try:
        key, entry = _args_provider_resolution(args, explicit, resolutions)
    except Exception:
        return explicit, False, None
    if _entry_is_python(entry):
        return key, True, _make_python_approval(entry)
    return key, _provider_is_python(entry), None


def _explicit_provider_info(args: argparse.Namespace) -> tuple[str | None, bool]:
    key, is_python, _approval = _explicit_provider_context(args)
    return key, is_python


def _direct_python_hint(raw: str) -> str:
    from commandinfer.providers.loader import parse_python_spec

    try:
        ref = parse_python_spec(raw)
    except Exception:
        return raw
    if ref is not None:
        return ref.record_key
    return raw


def _python_record_common_error(record: Mapping[str, Any]) -> str | None:
    instance_id = str(record.get("instance_id") or "")
    raw_api_key_env = record.get("api_key_env")
    if raw_api_key_env not in (None, ""):
        return (
            f"Tracked Python provider instance '{instance_id}' contains api_key_env "
            f"{raw_api_key_env!r}; refusing to reuse it."
        )
    return None


def _python_record_is_python(
    record: Mapping[str, Any],
    resolutions: _RecordResolutions | None = None,
) -> bool:
    raw = record.get("provider")
    if not isinstance(raw, str) or not raw.strip():
        return False
    if _is_direct_python_name(raw):
        return True
    try:
        _key, entry = _resolve_record_provider(raw, resolutions)
    except Exception as exc:
        return _record_failure_is_python(exc, raw, resolutions)
    return _entry_is_python(entry)


def _python_record_approval_decision(
    record: Mapping[str, Any],
    *,
    explicit_key: str | None,
    explicit_is_python: bool,
    explicit_approval: _PythonApproval | None,
    resolutions: _RecordResolutions | None = None,
) -> tuple[str | None, _PythonApproval | None, bool]:
    from commandinfer.providers.loader import (
        parse_python_spec,
    )

    raw = record.get("provider")
    instance_id = str(record.get("instance_id") or "")
    if not isinstance(raw, str) or not raw.strip():
        if record.get(STATE_PROVIDER_KIND_KEY) == PYTHON_RECORD_KIND:
            # A Python record without a usable provider name never falls back to the
            # default provider (design v23).
            return (
                f"Tracked instance '{instance_id}' was recorded by a Python provider, but its "
                "provider name is missing or invalid. Nothing was loaded, terminated or "
                "changed, and the tracked record was kept. Check the instance manually in "
                "your cloud provider before changing or removing its record.",
                None,
                True,
            )
        return None, None, False
    if _is_direct_python_name(raw):
        hint = _direct_python_hint(raw)
        if explicit_key is None or not explicit_is_python or raw != explicit_key:
            return (
                f"Tracked instance '{instance_id}' uses direct Python provider {raw!r}, which is "
                "not approved for loading from the state file. Pass the normalized path and "
                f"class explicitly with --provider {shlex.quote(hint)}.",
                None,
                True,
            )
        if explicit_approval is not None and explicit_approval.ref.record_key == raw:
            return None, explicit_approval, True
        try:
            ref = parse_python_spec(raw)
        except Exception:
            return (
                f"Tracked instance '{instance_id}' uses direct Python provider {raw!r}, which "
                f"could not be resolved. Pass the normalized path and class explicitly with "
                f"--provider {shlex.quote(hint)}.",
                None,
                True,
            )
        if ref is None:
            return (
                f"Tracked instance '{instance_id}' uses direct Python provider {raw!r}, which "
                f"could not be resolved. Pass the normalized path and class explicitly with "
                f"--provider {shlex.quote(hint)}.",
                None,
                True,
            )
        return None, _make_python_approval(ref), True
    # A record saved by a Python provider (design v22). Used only to refuse: it never
    # allows a module to be loaded.
    recorded_python = record.get(STATE_PROVIDER_KIND_KEY) == PYTHON_RECORD_KIND
    try:
        _resolved_key, entry = _resolve_record_provider(raw, resolutions)
    except Exception as exc:
        # The failure is kept and raised again by the planning (as on main); with the
        # command's resolutions the definition is not read again to find its kind.
        if _record_failure_is_python(exc, raw, resolutions):
            return (
                f"Tracked instance '{instance_id}' uses Python provider {raw!r}, which could "
                "not be resolved. Restore the provider definition or pass the normalized path "
                f"and class explicitly with --provider {shlex.quote(raw)}.",
                None,
                True,
            )
        if recorded_python:
            return _python_record_kind_changed_error(instance_id, raw, "missing"), None, True
        return None, None, False
    if _entry_is_python(entry):
        target_error = _python_record_target_mismatch(record, entry)
        if target_error is not None:
            return target_error, None, True
        if (
            explicit_approval is not None
            and explicit_key == raw
            and explicit_approval.ref.record_key == raw
        ):
            return None, explicit_approval, True
        return None, _make_python_approval(entry), True
    if recorded_python:
        kind = "a command provider" if _provider_is_command(entry) else "another provider type"
        return _python_record_kind_changed_error(instance_id, raw, kind), None, True
    return None, None, False


def _python_record_target_mismatch(record: Mapping[str, Any], entry: Any) -> str | None:
    """Refuse a record whose provisioning file or class is not the trusted definition's
    now (design v23). The saved target is only compared, never loaded."""
    saved = record.get(STATE_PYTHON_TARGET_KEY)
    if saved is None:
        return None
    current = _python_record_target(entry)
    if isinstance(saved, Mapping) and current is not None:
        if saved.get("path") == current["path"] and saved.get("class") == current["class"]:
            return None
    instance_id = str(record.get("instance_id") or "")
    raw = record.get("provider")
    return (
        f"Tracked instance '{instance_id}' was provisioned by a different Python provider "
        f"file or class than definition {raw!r} names now. Nothing was loaded, terminated "
        "or changed, and the tracked record was kept. Check the instance manually in your "
        "cloud provider, or restore the definition, before changing or removing its record."
    )


def _python_record_kind_changed_error(instance_id: str, raw: str, now: str) -> str:
    return (
        f"Tracked instance '{instance_id}' was recorded by Python provider {raw!r}, but that "
        f"definition is no longer a Python provider (now: {now}). Nothing was loaded, "
        "terminated or changed, and the tracked record was kept. Check the instance "
        "manually in your cloud provider before changing or removing its record."
    )


def _python_record_selected_error(
    record: Mapping[str, Any],
    *,
    explicit_key: str | None,
    explicit_is_python: bool,
    reject_api_key_env: bool = True,
    resolutions: _RecordResolutions | None = None,
) -> str | None:
    raw = record.get("provider")
    if not isinstance(raw, str) or not raw.strip():
        return None
    instance_id = str(record.get("instance_id") or "")
    if _is_direct_python_name(raw):
        return _python_record_common_error(record) if reject_api_key_env else None
    resolved_key = raw.strip()
    entry: Any = None
    resolution_failed = False
    failed_as_python = False
    try:
        resolved_key, entry = _resolve_record_provider(raw, resolutions)
    except Exception as exc:
        resolution_failed = True
        failed_as_python = _record_failure_is_python(exc, raw, resolutions)
    if entry is not None and _entry_is_python(entry):
        if explicit_key is not None and raw != explicit_key:
            return (
                f"Tracked instance '{instance_id}' uses Python provider {raw!r}, which does "
                f"not match --provider {explicit_key!r}."
            )
        return _python_record_common_error(record) if reject_api_key_env else None
    if resolution_failed and failed_as_python:
        return (
            f"Tracked instance '{instance_id}' uses Python provider {raw!r}, which could not "
            "be resolved. Restore the provider definition or pass the normalized path and "
            f"class explicitly with --provider {shlex.quote(raw)}."
        )
    if explicit_is_python:
        if resolved_key == "endpoint" or raw.strip() == "endpoint":
            return (
                "endpoint does not support --reuse or --instance-id; connect directly with "
                "--endpoint-url."
            )
        return (
            f"--provider {explicit_key!r} conflicts with tracked instance {instance_id!r} "
            f"provider {resolved_key!r}."
        )
    return None


def _python_record_reuse_error(
    record: Mapping[str, Any],
    *,
    explicit_key: str | None,
    explicit_is_python: bool,
    reject_api_key_env: bool = True,
) -> str | None:
    error, _approval, is_python_record = _python_record_approval_decision(
        record,
        explicit_key=explicit_key,
        explicit_is_python=explicit_is_python,
        explicit_approval=None,
    )
    if error:
        return error
    if not is_python_record and not explicit_is_python:
        return None
    return _python_record_selected_error(
        record,
        explicit_key=explicit_key,
        explicit_is_python=explicit_is_python,
        reject_api_key_env=reject_api_key_env,
    )


def _reuse_python_validators(
    args: argparse.Namespace,
    approvals: dict[str, _PythonApproval],
    resolutions: _RecordResolutions | None = None,
) -> tuple[
    Callable[[Mapping[str, Any]], str | None],
    Callable[[Mapping[str, Any]], str | None],
]:
    explicit_key, explicit_is_python, explicit_approval = _explicit_provider_context(
        args, resolutions
    )

    def _approval(record: Mapping[str, Any]) -> str | None:
        error, approval, is_python_record = _python_record_approval_decision(
            record,
            explicit_key=explicit_key,
            explicit_is_python=explicit_is_python,
            explicit_approval=explicit_approval,
            resolutions=resolutions,
        )
        if error:
            return error
        raw = record.get("provider")
        if is_python_record and approval is not None and isinstance(raw, str):
            approvals[raw] = approval
        return None

    def _selected(record: Mapping[str, Any]) -> str | None:
        return _python_record_selected_error(
            record,
            explicit_key=explicit_key,
            explicit_is_python=explicit_is_python,
            reject_api_key_env=True,
            resolutions=resolutions,
        )

    return _approval, _selected


def _args_provider_is_python(
    args: argparse.Namespace,
    resolutions: _RecordResolutions | None = None,
) -> bool:
    if resolutions is None:
        resolutions = {}
    _explicit_key, explicit_is_python, approval = _explicit_provider_context(args, resolutions)
    if explicit_is_python or approval is not None:
        return True
    provider_value = getattr(args, "provider", None)
    if not isinstance(provider_value, str):
        return False
    try:
        _key, entry = _args_provider_resolution(args, provider_value, resolutions)
    except Exception:
        return _provider_is_python(provider_value)
    return _entry_is_python(entry) or _provider_is_python(entry)


def _record_provider_is_builtin_or_registered(key: str) -> bool:
    from commandinfer.providers.registry import _REGISTERED_PROVIDERS, builtin_provider_names

    return key in builtin_provider_names() or key in _REGISTERED_PROVIDERS


def _record_provider_yaml_is_regular(key: str) -> bool:
    """Whether ``providers/<key>.yaml`` is a regular file (or a symlink to one).

    A named pipe, device or missing file is refused without opening it, so an empty-ID
    check never blocks on or reads a definition that cannot be a Python provider.
    """
    from commandinfer.providers.loader import validate_definition_name
    from commandinfer.providers.registry import command_definition_directory

    try:
        validate_definition_name(key)
        return (command_definition_directory() / f"{key}.yaml").is_file()
    except Exception:
        return False


def _state_has_python_record(
    state: Mapping[str, Mapping[str, Any]],
    resolutions: _RecordResolutions | None = None,
) -> bool:
    # A failed resolution is kept (and not read again) in the command's resolutions.
    if resolutions is None:
        resolutions = {}
    for record in state.values():
        if not isinstance(record, Mapping):
            continue
        if record.get(STATE_PROVIDER_KIND_KEY) == PYTHON_RECORD_KIND:
            return True
        raw = record.get("provider")
        if isinstance(raw, str) and raw.strip():
            stripped = raw.strip()
            if _provider_is_command(stripped):
                # ``command:<name>`` is always a command provider, never a Python one.
                continue
            if _is_direct_python_name(stripped):
                return True
            if not _record_provider_is_builtin_or_registered(stripped) and not (
                _record_provider_yaml_is_regular(stripped)
            ):
                continue
        if _python_record_is_python(record, resolutions):
            return True
    return False


def _empty_id_targets_python(
    args: argparse.Namespace,
    resolutions: _RecordResolutions | None = None,
) -> bool:
    if resolutions is None:
        resolutions = {}
    explicit = getattr(args, "provider_explicit", None)
    _explicit_key, explicit_is_python, approval = _explicit_provider_context(args, resolutions)
    if explicit_is_python or approval is not None:
        return True
    if explicit is not None:
        return False
    state_file = Path(args.state_file)
    try:
        if not state_file.exists():
            return False
        state = _read_state_file_unlocked(state_file)
    except (StateFileError, TimeoutError, OSError):
        return False
    return _state_has_python_record(state, resolutions)


def _approve_script_targets(
    target_ids: Sequence[str],
    state: Mapping[str, Mapping[str, Any]],
    args: argparse.Namespace,
    approvals: dict[str, _PythonApproval] | None = None,
    resolutions: _RecordResolutions | None = None,
) -> list[str]:
    explicit_key, explicit_is_python, explicit_approval = _explicit_provider_context(
        args, resolutions
    )
    errors: list[str] = []
    # First, every refusal that needs no definition file: a direct Python path, or a
    # Python record without a usable provider name. Nothing is opened when one holds.
    for pod_id in target_ids:
        if pod_id not in state:
            continue
        record = _child_record(state.get(pod_id, {}), pod_id)
        raw = record.get("provider")
        direct = isinstance(raw, str) and raw.strip() and _is_direct_python_name(raw)
        nameless_python = (not isinstance(raw, str) or not raw.strip()) and record.get(
            STATE_PROVIDER_KIND_KEY
        ) == PYTHON_RECORD_KIND
        if not direct and not nameless_python:
            continue
        error, _approval, _is_python = _python_record_approval_decision(
            record,
            explicit_key=explicit_key,
            explicit_is_python=explicit_is_python,
            explicit_approval=explicit_approval,
            resolutions=resolutions,
        )
        if error:
            errors.append(error)
    if errors:
        return errors
    failed = False
    for pod_id in target_ids:
        if pod_id not in state:
            continue
        record = _child_record(state.get(pod_id, {}), pod_id)
        if failed and record.get(STATE_PROVIDER_KIND_KEY) != PYTHON_RECORD_KIND:
            # After a non-Python record failed to resolve, the planning stops at that
            # record (as on main); later definitions are not opened.
            continue
        error, approval, is_python_record = _python_record_approval_decision(
            record,
            explicit_key=explicit_key,
            explicit_is_python=explicit_is_python,
            explicit_approval=explicit_approval,
            resolutions=resolutions,
        )
        if error:
            errors.append(error)
            continue
        if not is_python_record:
            raw_name = record.get("provider")
            if "provider" in record and (not isinstance(raw_name, str) or not raw_name.strip()):
                failed = True
            elif (
                resolutions is not None
                and isinstance(raw_name, str)
                and isinstance(resolutions.get(raw_name.strip()), BaseException)
            ):
                failed = True
            continue
        selected_error = _python_record_selected_error(
            record,
            explicit_key=explicit_key,
            explicit_is_python=explicit_is_python,
            reject_api_key_env=False,
            resolutions=resolutions,
        )
        if selected_error:
            errors.append(selected_error)
            continue
        raw = record.get("provider")
        if approvals is not None and approval is not None and isinstance(raw, str):
            approvals[raw] = approval
    return errors


def _prepare_python_providers(
    command: str,
    plans: Sequence[tuple[str, dict[str, Any], str, Any]],
    args: argparse.Namespace,
    provider_factory: Callable[..., Any] | None,
    approvals: Mapping[str, _PythonApproval] | None = None,
    resolutions: _RecordResolutions | None = None,
) -> tuple[dict[str, Any], dict[str, Any], int | None]:
    python_classes: dict[str, Any] = {}
    python_instances: dict[str, Any] = {}
    handles: dict[str, _ProviderHandle] = {}
    for _pod_id, record, provider_name, entry in plans:
        if not _entry_is_python(entry) or provider_name in handles:
            continue
        raw = record.get("provider") if isinstance(record, dict) else None
        approval = approvals.get(raw) if approvals is not None and isinstance(raw, str) else None
        if approval is not None:
            handle = _ProviderHandle(
                approval.ref.record_key,
                approval.ref,
                approval,
                approval_raw=raw,
            )
        else:
            handle = _ProviderHandle(provider_name, entry)
        handles[provider_name] = handle
        verify_error = _verify_handle_binding(
            command,
            handle,
            args=args,
            resolutions=resolutions,
        )
        if verify_error is not None:
            return {}, {}, verify_error
    for _pod_id, _record, provider_name, _entry in plans:
        if provider_name not in handles or provider_name in python_instances:
            continue
        handle = handles[provider_name]
        provider_cls, load_error = _load_handle_class(
            command,
            handle,
            args=args,
            resolutions=resolutions,
        )
        if load_error is not None:
            return {}, {}, load_error
        # Each record's managed_lifecycle and billing from provisioning must still be the
        # class's (design v21); otherwise nothing is stopped or shown from the class's
        # decision, and every record is kept.
        for pod_id, record, name, _ent in plans:
            if name != provider_name:
                continue
            mismatch = _python_record_capability_mismatch(record, provider_cls)
            if mismatch is not None:
                done = "Nothing was terminated and the" if command == "down" else "The"
                print(f"[{command}] ERROR: Instance {pod_id}: {mismatch}.", file=sys.stderr)
                print(
                    f"[{command}] ERROR: {done} tracked record(s) were kept. Check instance "
                    f"{pod_id} of provider {provider_name!r} manually in your cloud provider "
                    "before changing or removing its record.",
                    file=sys.stderr,
                )
                return {}, {}, 2
        provider, create_error = _python_create_provider(
            command,
            provider_cls,
            args,
            command,
            provider_factory,
            is_python=True,
            max_runtime_seconds=None,
            vllm_api_key=None,
            terminate_on_exit=False,
        )
        if create_error is not None:
            return {}, {}, create_error
        if command in ("down", "status"):
            # Whether to stop (or to show) follows the class check's values (design v20);
            # an instance that changes them is refused before any stop or output, and every
            # record is kept.
            from commandinfer.providers.base import PythonProviderValidationError

            try:
                _python_check_capabilities(provider, provider_cls)
            except PythonProviderValidationError as exc:
                from commandinfer.providers.base import python_error_text

                if command == "down":
                    ids = ", ".join(
                        pod_id for pod_id, _rec, name, _ent in plans if name == provider_name
                    )
                    print(f"[down] ERROR: {python_error_text(exc)}", file=sys.stderr)
                    print(
                        f"[down] ERROR: Nothing was terminated and the tracked record(s) were "
                        f"kept. Check instance(s) {ids} of provider {provider_name!r} manually in "
                        "your cloud provider, and make the provider instance keep the class's "
                        "capabilities before running down again.",
                        file=sys.stderr,
                    )
                else:
                    print(f"[status] ERROR: {python_error_text(exc)}", file=sys.stderr)
                return {}, {}, 2
        python_classes[provider_name] = provider_cls
        python_instances[provider_name] = provider
    return python_classes, python_instances, None


def _claim_reuse_record(
    state_file: Path,
    *,
    instance_id: str | None,
    command: str,
    approval_validator: Callable[[Mapping[str, Any]], str | None] | None = None,
    python_selected_validator: Callable[[Mapping[str, Any]], str | None] | None = None,
    validate: Callable[[Mapping[str, Any]], str | None] | None = None,
    connection_validator: Callable[[Mapping[str, Any]], str | None] | None = None,
    resolutions: _RecordResolutions | None = None,
) -> _ReuseClaim:
    excluded: list[str] = []
    unusable: dict[str, str] = {}
    with _state_lock(state_file, create_parent=True):
        state = load_state(state_file)
        warning: str | None = None
        if instance_id:
            existing = state.get(instance_id)
            if existing is None:
                raise _ReuseSelectionError(f"Instance '{instance_id}' not found in {state_file}.")
            selected_id = instance_id
            if approval_validator is not None:
                approval_error = approval_validator(existing)
                if approval_error:
                    raise _ReuseSelectionError(approval_error)
            record_is_python = (
                _python_record_is_python(existing, resolutions)
                if python_selected_validator is not None
                else False
            )
            if python_selected_validator is not None and record_is_python:
                selected_error = python_selected_validator(existing)
                if selected_error:
                    raise _ReuseSelectionError(selected_error)
            if connection_validator is not None:
                connection_error = connection_validator(existing)
                if connection_error:
                    raise _ReuseSelectionError(connection_error)
            if python_selected_validator is not None and not record_is_python:
                selected_error = python_selected_validator(existing)
                if selected_error:
                    raise _ReuseSelectionError(selected_error)
            if validate is not None:
                error = validate(existing)
                if error:
                    raise _ReuseSelectionError(error)
            selected_record = dict(existing)
            if _record_in_use(existing):
                warning = (
                    f"Instance '{selected_id}' is already in use by "
                    f"{existing.get('in_use_by')} (pid {existing.get('in_use_pid')}); "
                    "continuing without changing its record."
                )
                return _ReuseClaim(
                    selected_id,
                    selected_record,
                    excluded=excluded,
                    unusable=unusable,
                    claimed=False,
                    warning=warning,
                )
            selected_record["in_use_by"] = command
            selected_record["in_use_pid"] = os.getpid()
            state[selected_id] = selected_record
            save_state(state_file, state)
            return _ReuseClaim(
                selected_id,
                selected_record,
                excluded=excluded,
                unusable=unusable,
                claimed=True,
                warning=None,
            )

        usable, excluded = _partition_in_use(state)
        if approval_validator is not None:
            for candidate_id in sorted(list(usable)):
                approval_error = approval_validator(usable[candidate_id])
                if approval_error:
                    raise _ReuseSelectionError(
                        approval_error,
                        excluded=excluded,
                        unusable=unusable,
                    )
        if connection_validator is not None:
            for candidate_id in sorted(list(usable)):
                connection_error = connection_validator(usable[candidate_id])
                if connection_error:
                    unusable[candidate_id] = connection_error
                    del usable[candidate_id]
        if len(usable) != 1:
            raise _ReuseSelectionError(
                f"--reuse requires exactly 1 tracked instance in {state_file} "
                f"(found {len(usable)}). Pass --instance-id <pod_id> explicitly.",
                excluded=excluded,
                unusable=unusable,
            )
        selected_id, selected_record = next(iter(usable.items()))
        if python_selected_validator is not None:
            selected_error = python_selected_validator(selected_record)
            if selected_error:
                raise _ReuseSelectionError(
                    selected_error,
                    excluded=excluded,
                    unusable=unusable,
                )
        if validate is not None:
            error = validate(selected_record)
            if error:
                raise _ReuseSelectionError(error, excluded=excluded, unusable=unusable)
        selected_record["in_use_by"] = command
        selected_record["in_use_pid"] = os.getpid()
        state[selected_id] = selected_record
        save_state(state_file, state)
        return _ReuseClaim(
            selected_id,
            selected_record,
            excluded=excluded,
            unusable=unusable,
            claimed=True,
            warning=None,
        )


def _build_provisional_record(
    instance_id: str,
    info: Mapping[str, Any],
    provider_key: str,
    *,
    in_use_by: str | None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "instance_id": instance_id,
        "endpoint_url": "",
        "openai_base_url": "",
        "provider": provider_key,
        "gpu_type": str(info.get("gpu_type") or ""),
        "model_config": str(info.get("model_config") or ""),
        "hourly_cost_usd": info.get("hourly_cost_usd"),
        "created_at": info.get("created_at") or datetime.now(timezone.utc).isoformat(),
        "volume_id": info.get("volume_id"),
        "api_key": None,
    }
    api_key_env = info.get("api_key_env")
    if isinstance(api_key_env, str) and api_key_env:
        record["api_key_env"] = api_key_env
    if in_use_by:
        record["in_use_by"] = in_use_by
        record["in_use_pid"] = os.getpid()
    return record


def _startup_guard_context(provider: Any) -> Any:
    factory = getattr(provider, "command_startup_guard", None)
    if callable(factory):
        return factory()
    return nullcontext()


def _configure_command_provision_hooks(
    provider: Any,
    state_file: Path,
    provider_key: str,
    *,
    in_use_by: str | None,
) -> None:
    if not _provider_is_command(provider):
        return
    setter = getattr(provider, "set_provision_record_hooks", None)
    if not callable(setter):
        return

    def on_record(instance_id: str, info: Mapping[str, Any]) -> None:
        record = _build_provisional_record(
            instance_id,
            info,
            provider_key,
            in_use_by=in_use_by,
        )
        _save_provisioned_record(state_file, instance_id, record, provider_key)

    def on_remove(instance_id: str) -> None:
        _remove_state_record(state_file, instance_id)

    setter(on_record, on_remove)


def _pid_is_alive(pid: Any) -> bool:
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _record_in_use(record: Mapping[str, Any]) -> bool:
    command = record.get("in_use_by")
    if not isinstance(command, str) or not command:
        return False
    return _pid_is_alive(record.get("in_use_pid"))


def _partition_in_use(
    state: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    usable: dict[str, dict[str, Any]] = {}
    excluded: list[str] = []
    for instance_id in sorted(state):
        record = state[instance_id]
        if _record_in_use(record):
            excluded.append(instance_id)
        else:
            usable[instance_id] = dict(record)
    return usable, excluded


def _print_skipped_in_use(command: str, excluded: Iterable[str]) -> None:
    ids = list(excluded)
    if ids:
        print(
            f"[{command}] Skipping in-use instance(s): {', '.join(ids)}",
            file=sys.stderr,
        )


def _managed_instance_accepts_hook(provider: Any, hook_name: str) -> bool:
    method = getattr(provider, "managed_instance", None)
    if not callable(method):
        return False
    try:
        signature = inspect.signature(method)
    except (TypeError, ValueError):
        return False
    if hook_name in signature.parameters:
        return True
    return any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )


def _build_managed_hooks(
    state_file: Path,
    command: str,
    provider: Any,
    provider_key: str,
    *,
    tolerant: bool = False,
) -> dict[str, Callable[[InstanceInfo], None]]:
    from commandinfer.providers.base import ProviderError

    hooks: dict[str, Callable[[InstanceInfo], None]] = {}

    def on_provisioned(instance: InstanceInfo) -> None:
        record = _build_instance_record(
            instance,
            provider_key,
            provider=provider,
            in_use_by=command,
        )
        try:
            _save_provisioned_record(state_file, instance.instance_id, record, provider_key)
        except _InstanceCollisionError:
            raise
        except Exception as exc:
            reason = _safe_exc_reason(exc)
            if tolerant:
                print(
                    f"[{command}] WARNING: failed to record instance {instance.instance_id} in "
                    f"the state file ({reason}); continuing without tracking it.",
                    file=sys.stderr,
                )
                return
            raise ProviderError(
                f"Failed to save state record for instance {instance.instance_id}: {reason}"
            ) from None

    def on_terminated(instance: InstanceInfo) -> None:
        try:
            _remove_state_record(state_file, instance.instance_id)
        except Exception as exc:
            reason = _safe_exc_reason(exc)
            if tolerant:
                print(
                    f"[{command}] WARNING: failed to remove instance {instance.instance_id} "
                    f"from the state file ({reason}); remove its record manually.",
                    file=sys.stderr,
                )
                return
            raise ProviderError(
                f"Failed to remove state record for terminated instance "
                f"{instance.instance_id}: {reason}"
            ) from None

    hooks["on_provisioned"] = on_provisioned
    hooks["on_terminated"] = on_terminated
    return hooks


def _report_command_termination_failure(command: str, exc: BaseException) -> None:
    print(
        f"[{command}] ERROR: termination could not be confirmed; manual cleanup is required.",
        file=sys.stderr,
    )
    print(f"[{command}] ERROR: {exc}", file=sys.stderr)


def _matches_long_option(token: str, option: str) -> bool:
    option_part = token.split("=", 1)[0]
    return option_part.startswith("--") and len(option_part) > 2 and option.startswith(option_part)


def _locate_command(argv: Sequence[str]) -> tuple[str | None, int]:
    index = 0
    while index < len(argv):
        token = argv[index]
        if token in ("-h", "--help") or _matches_long_option(token, "--help"):
            return None, index
        if _matches_long_option(token, "--state-file"):
            index += 1 if "=" in token else 2
            continue
        if token.startswith("-"):
            index += 1
            continue
        if token in _COMMANDS:
            return token, index
        return None, index
    return None, len(argv)


def _exec_option_arity() -> dict[str, int]:
    """Map exec option strings to the number of following argv values they consume."""
    from commandinfer.providers.registry import available_providers, get_provider_class

    arity: dict[str, int] = {
        "--provider": 1,
        "--config": 1,
        "--gpu": 1,
        "--timeout": 1,
        "--max-runtime": 1,
        "--max-runtime-seconds": 1,
        "--idle-timeout": 1,
        "--vllm-api-key": 1,
        "--max-model-len": 1,
        "--max-num-seqs": 1,
        "--reuse": 0,
        "--instance-id": 1,
        "--context-reserve": 1,
        "-h": 0,
        "--help": 0,
    }
    for name in available_providers():
        try:
            provider_cls = get_provider_class(name)
            if _entry_is_python(provider_cls):
                continue
            adder = getattr(provider_cls, "add_cli_arguments", None)
            if not callable(adder):
                continue
            probe = argparse.ArgumentParser(add_help=False)
            adder(probe, "exec")
        except Exception:
            continue
        for action in probe._actions:
            if not action.option_strings:
                continue
            nargs = action.nargs
            if nargs == 0:
                option_arity = 0
            elif isinstance(nargs, int):
                option_arity = nargs
            else:
                option_arity = 1
            for option_string in action.option_strings:
                arity.setdefault(option_string, option_arity)
    return arity


def _scan_exec_provider_argument(argv: Sequence[str], start: int) -> tuple[str | None, str | None]:
    """Read exec's own --provider only before the child command or ``--``."""
    values: list[str] = []
    option_arity = _exec_option_arity()
    index = start
    while index < len(argv):
        token = argv[index]
        if token == "--":
            break
        if token == "-" or not token.startswith("-"):
            break
        if token.startswith("--provider="):
            values.append(token.split("=", 1)[1])
            index += 1
            continue
        if "=" in token:
            index += 1
            continue
        if token == "--provider":
            if index + 1 >= len(argv) or argv[index + 1] == "--" or argv[index + 1].startswith("-"):
                return None, "argument --provider: expected one argument"
            values.append(argv[index + 1])
            index += 2
            continue
        consumed = option_arity.get(token, 0)
        if consumed <= 0:
            index += 1
            continue
        end_index = index + 1 + consumed
        if any(value == "--" for value in argv[index + 1 : end_index]):
            break
        index = end_index
    if len(values) > 1:
        return None, "--provider must be specified at most once"
    return (values[0] if values else None), None


def _scan_provider_argument(
    argv: Sequence[str], start: int, subcommand: str
) -> tuple[str | None, str | None]:
    """Read CommandInfer's own --provider without touching delegated/child argv."""
    if subcommand == "exec":
        return _scan_exec_provider_argument(argv, start)
    if subcommand not in ("up", "batch", "status", "down"):
        return None, None
    values: list[str] = []
    index = start
    while index < len(argv):
        token = argv[index]
        if token == "--":
            break
        if token == "--provider":
            if index + 1 >= len(argv) or argv[index + 1] == "--" or argv[index + 1].startswith("-"):
                return None, "argument --provider: expected one argument"
            values.append(argv[index + 1])
            index += 2
            continue
        if token.startswith("--provider="):
            values.append(token.split("=", 1)[1])
            index += 1
            continue
        index += 1
    if len(values) > 1:
        return None, "--provider must be specified at most once"
    return (values[0] if values else None), None


def _resolve_provider(provider_name: str) -> tuple[str, Any]:
    from commandinfer.providers.registry import resolve_provider

    return resolve_provider(provider_name)


# One command's resolutions of tracked records' providers, made while approving them
# and reused by the later planning, so a selected definition is read once (as on main):
# a non-Python result, or the exception of a failed resolution (raised again unchanged).
_RecordResolutions = dict[str, Any]


def _record_failure_is_python(
    exc: BaseException,
    raw: str,
    resolutions: _RecordResolutions | None,
) -> bool:
    """Whether a failed resolution was a Python definition's. With the command's kept
    resolutions the failure itself says so; the definition is not read again."""
    if resolutions is not None:
        return bool(getattr(exc, "python_definition", False))
    from commandinfer.providers.loader import definition_name_is_python

    return definition_name_is_python(raw.strip())


def _resolve_record_provider(
    raw: str,
    resolutions: _RecordResolutions | None,
) -> tuple[str, Any]:
    key = raw.strip()
    if resolutions is not None and key in resolutions:
        kept = resolutions[key]
        if isinstance(kept, BaseException):
            raise kept
        return kept
    try:
        resolved = _resolve_provider(raw)
    except Exception as exc:
        if resolutions is not None:
            resolutions[key] = exc
        raise
    if resolutions is not None:
        resolutions[key] = resolved
    return resolved


def _initial_record_resolutions(args: argparse.Namespace) -> _RecordResolutions:
    """The command's resolutions seeded with main()'s resolution of a Python --provider.

    A YAML-named Python provider resolved once in main() is not opened again for the
    records; built-in and command providers keep their existing resolution paths.
    """
    resolved = getattr(args, "provider_resolved", None)
    if (
        isinstance(resolved, tuple)
        and len(resolved) == 2
        and isinstance(resolved[0], str)
        and _entry_is_python(resolved[1])
    ):
        return {resolved[0]: resolved}
    return {}


def _record_provider_name(record: Mapping[str, Any]) -> str:
    from commandinfer.providers.registry import DEFAULT_PROVIDER_NAME, UnknownProviderError

    if "provider" not in record:
        return DEFAULT_PROVIDER_NAME
    provider = record.get("provider")
    if not isinstance(provider, str) or not provider.strip():
        raise UnknownProviderError(provider)
    return provider.strip()


def _child_record(record: Mapping[str, Any], pod_id: str) -> dict[str, Any]:
    copied = dict(record)
    copied.setdefault("instance_id", pod_id)
    return copied


def _create_provider(
    provider_cls: Any,
    args: argparse.Namespace,
    subcommand: str,
    provider_factory: Callable[..., Any] | None,
    **common: Any,
) -> Any:
    if provider_factory is not None:
        hook_kwargs = dict(common)
        hook_kwargs["cloud_type"] = getattr(args, "cloud_type", "SECURE")
        return provider_factory(**hook_kwargs)
    from_cli_args = getattr(provider_cls, "from_cli_args", None)
    if callable(from_cli_args):
        with _python_code(provider_cls):
            return from_cli_args(args, **common)
    if callable(provider_cls):
        with _python_code(provider_cls):
            return provider_cls(**common)
    from commandinfer.providers.base import ProviderError

    raise ProviderError(f"Provider for {subcommand!r} cannot be instantiated.")


def _endpoint_for_record(
    provider: Any,
    provider_cls: Any,
    record: Mapping[str, Any],
    *,
    python: bool = False,
) -> str:
    endpoint_fn = getattr(provider, "endpoint_for_record", None)
    if not callable(endpoint_fn):
        endpoint_fn = getattr(provider_cls, "endpoint_for_record", None)
    if callable(endpoint_fn):
        with _python_code(
            provider_cls if provider is None else provider,
            python=python,
        ):
            endpoint = endpoint_fn(record)
        return str(endpoint)
    return str(record.get("openai_base_url") or record.get("endpoint_url") or "")


STATE_SECRET_ENV_NAMES_KEY = "secret_env_names"
# Python provider records: the class check's values at provisioning (design v21).
STATE_MANAGED_LIFECYCLE_KEY = "managed_lifecycle"
# Python provider records keep their type; a record whose definition no longer resolves
# as a Python provider is refused (design v22).
STATE_PROVIDER_KIND_KEY = "provider_kind"
PYTHON_RECORD_KIND = "python"
# The normalized provider file and class at provisioning (design v23).
STATE_PYTHON_TARGET_KEY = "python_target"
STATE_BILLING_KEY = "billing"
# A CommandInfer-generated id for each Python provision, carried from the provisional record
# to the ready record so two provisions of the same target, ID and creation time differ.
STATE_PYTHON_PROVISION_ID_KEY = "python_provision_id"


def _python_record_capability_mismatch(record: Any, provider_cls: Any) -> str | None:
    """Compare a Python record's saved managed_lifecycle and billing with the class check's
    values now; return a description when they differ (``None`` when they match, or when
    the record has no saved values, as older records do)."""
    from commandinfer.providers.loader import python_class_capabilities

    class_capabilities = python_class_capabilities(provider_cls)
    if class_capabilities is None or not isinstance(record, Mapping):
        return None
    changed: list[str] = []
    for key in (STATE_MANAGED_LIFECYCLE_KEY, STATE_BILLING_KEY):
        if key not in record:
            continue
        saved = record.get(key)
        current = getattr(class_capabilities, key)
        if type(saved) is not bool or saved is not current:
            changed.append(f"{key} (recorded {saved!r}, class now {current!r})")
    if not changed:
        return None
    return (
        "the provider class's capabilities changed since the instance was provisioned: "
        + ", ".join(changed)
    )


def _provider_label(provider: Any) -> str:
    name = getattr(provider, "name", None)
    if isinstance(name, str) and name:
        return name
    return type(provider).__name__


def _secret_names_from_value(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,) if value else ()
    try:
        items = tuple(value)
    except TypeError:
        return ()
    return tuple(name for name in items if isinstance(name, str) and name)


def _provider_capabilities_value(target: Any) -> Any:
    try:
        return getattr(target, "capabilities")
    except Exception:
        return None


def _provider_secret_env_names(provider: Any) -> tuple[str, ...]:
    names: list[str] = []
    capabilities = _provider_capabilities_value(provider)
    if capabilities is not None:
        names.extend(_secret_names_from_value(getattr(capabilities, "secret_env", ())))
    get_names = getattr(provider, "secret_env_names", None)
    if callable(get_names):
        # Materialized inside the block: a generator's body runs here, too.
        with _python_code(provider):
            names.extend(_secret_names_from_value(get_names()))
    return tuple(dict.fromkeys(names))


def _provider_class_secret_env_names(provider_cls: Any) -> tuple[str, ...]:
    from commandinfer.providers.loader import python_class_capabilities

    class_capabilities = python_class_capabilities(provider_cls)
    if class_capabilities is not None:
        # A Python provider class: the names its class check accepted.
        return _secret_names_from_value(class_capabilities.secret_env)
    capabilities = _provider_capabilities_value(provider_cls)
    if capabilities is None:
        return ()
    return _secret_names_from_value(getattr(capabilities, "secret_env", ()))


def _default_model_config(provider_cls: Any) -> str | None:
    missing = object()
    value = getattr(provider_cls, "default_model_config", missing)
    if value is missing:
        return "qwen3.8-27b"
    if value is None:
        return None
    return str(value)


def _provider_default_concurrency(provider_cls: Any) -> int:
    capabilities = _provider_capabilities_value(provider_cls)
    value = getattr(capabilities, "default_concurrency", None)
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return 16


def _provider_is_unmanaged(provider: Any, provider_cls: Any = None) -> bool:
    from commandinfer.providers.loader import python_class_capabilities

    # A Python provider: the class check's value only (design v20); the instance's value is
    # used only to compare with it.
    class_capabilities = python_class_capabilities(provider_cls)
    if class_capabilities is None:
        class_capabilities = python_class_capabilities(type(provider))
    if class_capabilities is not None:
        return class_capabilities.managed_lifecycle is False
    capabilities = _provider_capabilities_value(provider)
    return getattr(capabilities, "managed_lifecycle", None) is False


def _resolve_batch_concurrency(args: argparse.Namespace, provider_cls: Any) -> int:
    default_concurrency = _provider_default_concurrency(provider_cls)
    requested = getattr(args, "concurrency", None)
    if requested is None:
        return default_concurrency
    if requested > default_concurrency:
        print(
            f"[batch] WARNING: --concurrency {requested} exceeds the provider default "
            f"({default_concurrency}); tasks may contend for server capacity.",
            file=sys.stderr,
        )
    return requested


def _safe_url_for_output(url: str) -> str:
    try:
        parsed = urlsplit(str(url).strip())
        host = parsed.hostname or ""
        if not host:
            return ""
        port = parsed.port
    except ValueError:
        return ""
    host_fmt = f"[{host}]" if ":" in host else host
    netloc = host_fmt if port is None else f"{host_fmt}:{port}"
    path = parsed.path or ""
    return f"{parsed.scheme}://{netloc}{path}"


def _served_model_name_from_config(cfg: Mapping[str, Any]) -> str | None:
    model = cfg.get("model") if isinstance(cfg, Mapping) else None
    if isinstance(model, Mapping):
        value = model.get("served_model_name") or model.get("id")
        if isinstance(value, str) and value:
            return value
    return None


def _record_secret_env_names(record: Mapping[str, Any]) -> tuple[str, ...]:
    raw = record.get(STATE_SECRET_ENV_NAMES_KEY)
    if not isinstance(raw, (list, tuple)):
        return ()
    return tuple(name for name in raw if isinstance(name, str) and name)


def _python_records_secret_env_names(
    plans: Sequence[tuple[str, Mapping[str, Any], str, Any]],
    python_classes: Mapping[str, Any] | None = None,
) -> tuple[str, ...]:
    """Secret names for the planned Python provider records (design v22/v23): the names
    saved in each record, the selected YAML definition's secret_env and the loaded
    current class's secret_env."""
    names: list[str] = []
    for _pod_id, record, provider_name, entry in plans:
        if not isinstance(record, Mapping):
            continue
        if _entry_is_python(entry) or record.get(STATE_PROVIDER_KIND_KEY) == PYTHON_RECORD_KIND:
            names.extend(_record_secret_env_names(record))
            names.extend(_python_selected_definition_secret_env(entry))
            provider_cls = (python_classes or {}).get(provider_name)
            if provider_cls is not None:
                names.extend(_provider_class_secret_env_names(provider_cls))
    return tuple(dict.fromkeys(names))


def _strip_python_record_secrets(provider: Any, provider_cls: Any, names: Sequence[str]) -> None:
    """Make a command provider's control commands (status, down) also drop the secret
    names saved in Python provider records; nothing changes when there are none."""
    if names and _provider_is_command(provider_cls):
        setter = getattr(provider, "add_control_strip_secret_env", None)
        if callable(setter):
            setter(tuple(names))


def _unstripped_secret_env_names(provider: Any) -> tuple[str, ...]:
    return _unstripped_secret_env_names_from_names(_provider_secret_env_names(provider))


def _stringify_inference_key(value: Any) -> str | None:
    if value is None:
        return None
    text = value if isinstance(value, str) else str(value)
    return text if text else None


def _resolve_new_inference_key(
    args: argparse.Namespace,
    cfg: Mapping[str, Any] | None,
) -> str | None:
    explicit_key = _stringify_inference_key(getattr(args, "vllm_api_key", None))
    if explicit_key is not None:
        return explicit_key
    if isinstance(cfg, Mapping):
        env_cfg = cfg.get("env")
        if isinstance(env_cfg, Mapping):
            config_key = _stringify_inference_key(env_cfg.get("VLLM_API_KEY"))
            if config_key is not None:
                return config_key
    return _stringify_inference_key(os.environ.get("VLLM_API_KEY"))


def _reject_inference_key(command: str, value: str | None) -> int | None:
    if value is None:
        return None
    from commandinfer.providers.base import ProviderConfigError, validate_inference_key_value

    try:
        validate_inference_key_value(value)
    except ProviderConfigError as exc:
        print(f"[{command}] ERROR: {exc}", file=sys.stderr)
        return 2
    return None


def _reject_invalid_provider_capabilities(command: str, provider: Any) -> int | None:
    missing = object()
    try:
        capabilities = getattr(provider, "capabilities", missing)
    except Exception:
        capabilities = None
    if capabilities is missing:
        return None
    from commandinfer.providers.base import ProviderConfigError, validate_provider_capabilities

    try:
        validate_provider_capabilities(capabilities, provider_name=_provider_label(provider))
    except ProviderConfigError as exc:
        print(f"[{command}] ERROR: {exc}", file=sys.stderr)
        return 2
    return None


def build_exec_env(
    config: dict[str, Any],
    *,
    openai_base_url: str,
    api_key: str | None,
    context_reserve: int = DEFAULT_CONTEXT_RESERVE,
    base_env: Mapping[str, str] | None = None,
    extra_secret_envs: Iterable[str] = (),
) -> dict[str, str]:
    """Build a least-privilege child process environment with COMMANDINFER_* vars.

    Strips cloud management credentials, registered provider secrets, and
    ``extra_secret_envs`` (instance-specific names) so child agents and tool
    logs never gain access to billing/control-plane keys.
    """
    from commandinfer.providers.registry import child_secret_env_names

    env = dict(os.environ if base_env is None else base_env)
    for key in child_secret_env_names(extra_secret_envs):
        env.pop(key, None)

    model_cfg = config.get("model", {})
    vllm_cfg = config.get("vllm", {})

    model_name = str(model_cfg.get("served_model_name") or model_cfg.get("id") or "")
    max_model_len = int(vllm_cfg.get("max_model_len", 32768))
    context_budget = max(0, max_model_len - int(context_reserve))

    env["COMMANDINFER_BASE_URL"] = openai_base_url
    env["COMMANDINFER_API_KEY"] = api_key or ""
    env["COMMANDINFER_MODEL"] = model_name
    env["COMMANDINFER_CONTEXT_BUDGET"] = str(context_budget)
    return env


def _run_child_process(cmd_argv: Sequence[str], env: dict[str, str]) -> int:
    """Run child command inheriting TTY/stdio, forwarding SIGINT/SIGTERM cleanly."""
    proc = subprocess.Popen(list(cmd_argv), env=env)
    is_main_thread = threading.current_thread() is threading.main_thread()
    prev_sigterm = None

    def _handle_sigterm(signum: int, _frame: Any) -> None:
        if proc.poll() is None:
            proc.terminate()
        raise SystemExit(128 + signum)

    if is_main_thread:
        prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        return int(proc.wait())
    except KeyboardInterrupt:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=5)
        return 130
    finally:
        if is_main_thread and prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def _estimate_record_cost_usd(record: Mapping[str, Any]) -> float | None:
    """Estimate cumulative USD cost from a saved local instance state record."""
    created_raw = record.get("created_at")
    hourly = record.get("hourly_cost_usd")
    if not created_raw or hourly is None:
        return None
    try:
        created_at = datetime.fromisoformat(str(created_raw))
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=timezone.utc)
        elapsed = max(0.0, (datetime.now(timezone.utc) - created_at).total_seconds())
        return round((elapsed / 3600.0) * float(hourly), 6)
    except (TypeError, ValueError):
        return None


def _config_source_payload(source: config_module.ModelConfigSource) -> dict[str, str]:
    return {
        "kind": source.kind,
        "path": config_module.display_path(source.path),
    }


def _print_config_source(command: str, source: config_module.ModelConfigSource) -> None:
    payload = _config_source_payload(source)
    print(
        f"[{command}] config source: source={payload['kind']} path={payload['path']} "
        f"override={'yes' if source.overrides_bundled else 'no'}",
        file=sys.stderr,
    )


def _candidate_gpu_types(gpu_type: str, hardware_cfg: Mapping[str, Any]) -> list[str]:
    candidates: list[str] = [gpu_type]
    raw_fallbacks = hardware_cfg.get("fallback_gpus") if hardware_cfg else None
    if isinstance(raw_fallbacks, (list, tuple)):
        for candidate in raw_fallbacks:
            text = str(candidate)
            if text not in candidates:
                candidates.append(text)
    return candidates


def _preflight_hourly_rates(
    command: str,
    provider_cls: Any,
    gpu_candidates: Sequence[str],
    cloud_type: str,
    *,
    budget_usd: float | None,
) -> int | None:
    from commandinfer.providers.base import has_custom_hourly_rate

    is_python_provider = _provider_is_python(provider_cls)
    if _provider_is_command(provider_cls):
        definition = getattr(provider_cls, "definition", None)
        hourly_cost = getattr(definition, "hourly_cost_usd", None)
        if hourly_cost is None:
            if budget_usd is not None and budget_usd > 0:
                definition_name = getattr(definition, "name", "unknown")
                print(
                    f"[{command}] ERROR: Command provider '{definition_name}' does not set "
                    "hourly_cost_usd; cannot enforce --max-budget-usd MAX_RUNTIME_SECONDS cap.",
                    file=sys.stderr,
                )
                return 2
        return None
    from commandinfer.providers.loader import python_class_capabilities

    class_capabilities = python_class_capabilities(provider_cls) if is_python_provider else None
    if class_capabilities is not None:
        # A Python provider: billing as its class check accepted it.
        if class_capabilities.billing is False:
            return None
    else:
        capabilities = getattr(provider_cls, "capabilities", None)
        if capabilities is not None and getattr(capabilities, "billing", True) is False:
            return None
    hourly_rate_fn = getattr(provider_cls, "hourly_rate", None)
    if not callable(hourly_rate_fn):
        return None
    if not has_custom_hourly_rate(provider_cls):
        return None

    checked: list[str] = []
    for candidate in gpu_candidates:
        if candidate in checked:
            continue
        checked.append(candidate)
        try:
            with _python_code(provider_cls):
                raw_rate = hourly_rate_fn(candidate, cloud_type=cloud_type)
            rate = float(raw_rate)
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            if is_python_provider:
                print(
                    f"[{command}] ERROR: Python provider hourly_rate() failed "
                    f"({type(exc).__name__}).",
                    file=sys.stderr,
                )
                return 2
            if not isinstance(exc, ValueError):
                raise
            print(f"[{command}] ERROR: {exc}", file=sys.stderr)
            return 2
        if rate <= 0:
            if budget_usd is not None and budget_usd > 0:
                print(
                    f"[{command}] ERROR: Hourly rate (hourly_rate) for GPU {candidate!r} is "
                    f"unknown; add it to rates.yaml for {cloud_type}. Cannot enforce "
                    "--max-budget-usd MAX_RUNTIME_SECONDS cap.",
                    file=sys.stderr,
                )
                return 2
            print(
                f"[{command}] WARNING: hourly rate for GPU {candidate!r} is unknown; add it to "
                "rates.yaml. Will use the provider-reported rate if available.",
                file=sys.stderr,
            )
    return None


def cmd_exec(
    args: argparse.Namespace,
    provider_factory: Callable[..., Any] | None,
) -> int:
    from commandinfer.providers.base import ProviderError, apply_vllm_overrides
    from commandinfer.providers.registry import DEFAULT_PROVIDER_NAME

    cmd_argv = list(args.exec_cmd)
    if cmd_argv and cmd_argv[0] == "--":
        cmd_argv = cmd_argv[1:]
    if not cmd_argv:
        print(
            "[exec] ERROR: Missing command to execute. Usage: commandinfer exec [options] -- <command> [args...]",
            file=sys.stderr,
        )
        return 2
    # The command's resolutions of providers, kept from the first check to the reuse.
    reuse_resolutions: _RecordResolutions = _initial_record_resolutions(args)
    if (
        isinstance(args.instance_id, str)
        and args.instance_id == ""
        and _empty_id_targets_python(args, reuse_resolutions)
    ):
        print(
            "[exec] ERROR: --instance-id must be non-empty for Python providers.",
            file=sys.stderr,
        )
        return 2

    # Reuse mode: inject env vars from an existing tracked instance without terminating on exit
    if args.reuse or args.instance_id:
        # As given (a relative path follows a renamed working directory, as before).
        # Shared state operations take the path as given, as in a3b2e39; it is fixed
        # to an absolute path only below, before a Python record's module is loaded.
        state_file = Path(args.state_file)
        try:
            approvals_by_provider: dict[str, _PythonApproval] = {}
            approval_validator, reuse_selected_validator = _reuse_python_validators(
                args,
                approvals_by_provider,
                reuse_resolutions,
            )
            claim = _claim_reuse_record(
                state_file,
                instance_id=args.instance_id,
                command="exec",
                approval_validator=approval_validator,
                python_selected_validator=reuse_selected_validator,
                connection_validator=functools.partial(
                    _command_record_connection_error, resolutions=reuse_resolutions
                ),
                resolutions=reuse_resolutions,
            )
        except _ReuseSelectionError as exc:
            if exc.excluded:
                _print_skipped_in_use("exec", exc.excluded)
            if exc.unusable:
                _print_skipped_unusable("exec", exc.unusable)
            print(f"[exec] ERROR: {exc}", file=sys.stderr)
            return 2
        except (StateFileError, TimeoutError, OSError) as exc:
            print(f"[exec] ERROR: {_state_error_message(exc)}", file=sys.stderr)
            return 2
        if claim.excluded:
            _print_skipped_in_use("exec", claim.excluded)
        if claim.unusable:
            _print_skipped_unusable("exec", claim.unusable)
        if claim.warning:
            print(f"[exec] WARNING: {claim.warning}", file=sys.stderr)
        selected_id = claim.instance_id
        record = claim.record
        try:
            from commandinfer.providers.base import ProviderConfigError
            from commandinfer.providers.registry import UnknownProviderError

            try:
                record_provider_raw = _record_provider_name(record)
            except (ProviderConfigError, UnknownProviderError) as exc:
                print(
                    f"[exec] ERROR: {exc} Restore the provider definition or remove the tracked "
                    "record manually.",
                    file=sys.stderr,
                )
                return 2
            approval_raw = (
                record.get("provider")
                if isinstance(record.get("provider"), str)
                else record_provider_raw
            )
            approval = approvals_by_provider.get(approval_raw)
            python_yaml_secret_names: tuple[str, ...] = ()
            if approval is not None:
                # A Python record: its code may change the working directory, so the
                # path used to release the claim and the YAML secret_env names are
                # fixed before the module is loaded.
                state_file = _absolute_state_path(state_file)
                # The selected definition's names are included even when listing every
                # YAML fails (design v23).
                python_yaml_secret_names = tuple(
                    dict.fromkeys(
                        (
                            *_python_selected_definition_secret_env(approval.ref),
                            *_python_yaml_secret_env_names(),
                        )
                    )
                )
                record_provider = approval.ref.record_key
                record_provider_cls, load_error = _load_handle_class(
                    "exec",
                    _ProviderHandle(
                        record_provider,
                        approval.ref,
                        approval,
                        approval_raw=approval_raw,
                    ),
                    args=args,
                    resolutions=reuse_resolutions,
                )
                if load_error is not None:
                    return load_error
                # The record's managed_lifecycle and billing from provisioning must still
                # be the class's (design v21); the record is kept as it is.
                mismatch = _python_record_capability_mismatch(record, record_provider_cls)
                if mismatch is not None:
                    print(
                        f"[exec] ERROR: Instance {selected_id}: {mismatch}. The tracked "
                        "record was kept; check the instance manually in your cloud "
                        "provider before reusing, changing or removing it.",
                        file=sys.stderr,
                    )
                    return 2
                record_is_python = True
            else:
                try:
                    record_provider, record_entry = _resolve_record_provider(
                        record_provider_raw, reuse_resolutions
                    )
                except (ProviderConfigError, UnknownProviderError) as exc:
                    print(
                        f"[exec] ERROR: {exc} Restore the provider definition or remove the tracked "
                        "record manually.",
                        file=sys.stderr,
                    )
                    return 2
                record_is_python = _entry_is_python(record_entry) or _provider_is_python(
                    record_entry
                )
                if record_is_python:
                    print(
                        f"[exec] ERROR: Tracked Python provider record {approval_raw!r} has no "
                        "approval; refusing to load.",
                        file=sys.stderr,
                    )
                    return 2
                record_provider_cls = record_entry
            if record_provider == "endpoint":
                print(
                    "[exec] ERROR: endpoint does not support --reuse or --instance-id; "
                    "connect directly with --endpoint-url.",
                    file=sys.stderr,
                )
                return 2
            explicit_provider = getattr(args, "provider_explicit", None)
            if explicit_provider is not None and explicit_provider != record_provider:
                print(
                    f"[exec] ERROR: --provider {explicit_provider!r} conflicts with tracked instance "
                    f"{record.get('instance_id')!r} provider {record_provider!r}.",
                    file=sys.stderr,
                )
                return 2

            cli_overrides = _extract_vllm_overrides(args)
            config_ref = str(
                record.get("model_config")
                or args.config
                or _default_model_config(record_provider_cls)
                or ""
            )
            if not config_ref:
                print(
                    f"[exec] ERROR: Tracked instance {record.get('instance_id')!r} has no model_config; "
                    "pass --config.",
                    file=sys.stderr,
                )
                return 2
            try:
                cfg, config_source = config_module.load_model_config_with_source(config_ref)
            except (FileNotFoundError, ValueError) as exc:
                print(f"[exec] ERROR: {exc}", file=sys.stderr)
                return 2
            _print_config_source("exec", config_source)
            saved_overrides = (
                record.get("vllm_overrides")
                if isinstance(record.get("vllm_overrides"), Mapping)
                else None
            )
            merged_overrides = {**(saved_overrides or {}), **cli_overrides}
            if merged_overrides:
                try:
                    cfg = apply_vllm_overrides(cfg, merged_overrides)
                except ValueError as exc:
                    print(f"[exec] ERROR: {exc}", file=sys.stderr)
                    return 2
            recorded_api_key_env = None if record_is_python else record.get("api_key_env")
            api_key_env_name = (
                recorded_api_key_env.strip()
                if isinstance(recorded_api_key_env, str) and recorded_api_key_env.strip()
                else None
            )
            if api_key_env_name:
                resolved_api_key = os.environ.get(api_key_env_name)
                if not resolved_api_key:
                    print(
                        f"[exec] ERROR: Environment variable {api_key_env_name} named by "
                        "api_key_env is not set or is empty.",
                        file=sys.stderr,
                    )
                    return 2
            else:
                resolved_api_key = record.get("api_key")
            rejection = _reject_inference_key("exec", _stringify_inference_key(resolved_api_key))
            if rejection is not None:
                return rejection
            secret_env_parts = [
                *python_yaml_secret_names,
                *_provider_class_secret_env_names(record_provider_cls),
                *_record_secret_env_names(record),
            ]
            if api_key_env_name:
                secret_env_parts.append(api_key_env_name)
            extra_secret_envs = tuple(dict.fromkeys(secret_env_parts))
            child_env = build_exec_env(
                cfg,
                openai_base_url=str(record["openai_base_url"]),
                api_key=resolved_api_key,
                context_reserve=args.context_reserve,
                extra_secret_envs=extra_secret_envs,
            )
            try:
                return _run_child_process(cmd_argv, child_env)
            finally:
                est = _estimate_record_cost_usd(record)
                if est is not None:
                    print(
                        f"[exec] Reused pod {record['instance_id']} (left running; "
                        f"est. cost=${est:.4f} USD)",
                        file=sys.stderr,
                    )

        finally:
            if claim.claimed:
                _clear_record_in_use(state_file, selected_id, "exec")

    # Normal on-demand mode: provision, run child, report cost to stderr, guarantee Terminate
    requested_provider = getattr(args, "provider", None) or DEFAULT_PROVIDER_NAME
    handle = _args_provider_handle(args, requested_provider)
    provider_name = handle.key
    provider_key = handle.key
    is_endpoint = provider_name == "endpoint"
    is_python = handle.is_python
    is_command = handle.is_command
    is_user_defined = handle.is_user_defined
    # Python: fixed once, before the module is imported, the class created or
    # secret_env_names() called, and used for every later state operation. Built-in and
    # command providers run no user code here and keep the path as given.
    state_file = Path(args.state_file)
    if is_python:
        state_file = _absolute_state_path(state_file)
        state_reason = _state_writable_reason(state_file)
        if state_reason is not None:
            print(
                f"[exec] ERROR: state file is not writable ({state_reason}); refusing to start.",
                file=sys.stderr,
            )
            return 2
        # Read before the module is imported (see _python_yaml_secret_env_names).
        python_yaml_secret_names = _python_yaml_secret_env_names()
        provider_cls, load_error = _load_handle_class("exec", handle, args=args)
        if load_error is not None:
            return load_error
    else:
        provider_cls = handle.entry
    config_source: config_module.ModelConfigSource | None = None
    if is_endpoint:
        from commandinfer.providers.endpoint import resolve_endpoint_settings

        settings = resolve_endpoint_settings(args)
        cfg = settings.config
        config_ref = settings.model_config or settings.served_model_name
        vllm_overrides: dict[str, int] = {}
        if settings.model_config:
            try:
                _, config_source = config_module.load_model_config_with_source(
                    settings.model_config
                )
            except (FileNotFoundError, ValueError):
                config_source = None
        rejection = _reject_inference_key("exec", settings.api_key)
    else:
        config_ref = _default_model_config(provider_cls) if args.config is None else args.config
        vllm_overrides = _extract_vllm_overrides(args)
        if config_ref is None:
            print("[exec] ERROR: No model config is available; pass --config.", file=sys.stderr)
            return 2
        try:
            cfg, config_source = config_module.load_model_config_with_source(config_ref)
            cfg = apply_vllm_overrides(cfg, vllm_overrides)
        except (FileNotFoundError, ValueError) as exc:
            print(f"[exec] ERROR: {exc}", file=sys.stderr)
            return 2
        rejection = _reject_inference_key("exec", _resolve_new_inference_key(args, cfg))
    if config_source is not None:
        _print_config_source("exec", config_source)
    if rejection is not None:
        return rejection
    hardware_cfg = cfg.get("hardware", {})
    runtime_cfg = cfg.get("runtime", {})

    gpu_type = args.gpu or str(hardware_cfg.get("recommended_gpu", "NVIDIA L40S"))
    timeout = (
        args.timeout
        if args.timeout is not None
        else int(runtime_cfg.get("startup_timeout_seconds", 240))
    )
    if not is_endpoint:
        rate_error = _preflight_hourly_rates(
            "exec",
            provider_cls,
            _candidate_gpu_types(gpu_type, hardware_cfg),
            str(getattr(args, "cloud_type", "SECURE") or "SECURE"),
            budget_usd=None,
        )
        if rate_error is not None:
            return rate_error

    provider, create_error = _python_create_provider(
        "exec",
        provider_cls,
        args,
        "exec",
        provider_factory,
        is_python=is_python,
        max_runtime_seconds=args.max_runtime,
        idle_timeout_seconds=args.idle_timeout,
        vllm_api_key=args.vllm_api_key,
        terminate_on_exit=True,
    )
    if create_error is not None:
        return create_error
    if not is_python:
        rejection = _reject_invalid_provider_capabilities("exec", provider)
        if rejection is not None:
            return rejection
    # Every secret variable name declared during this command (design v20): a name
    # declared before the start stays stripped and recorded even if dropped later.
    python_secret_seen: dict[str, None] = dict.fromkeys(
        _python_selected_definition_secret_env(handle.entry)
    )
    if is_python:
        secret_check = _python_validate_before_start(
            provider, provider_cls, seen=python_secret_seen
        )
        if secret_check is not None:
            code, message = secret_check
            _python_print_validation_error("exec", message)
            return code

    managed_kwargs: dict[str, Any] = {
        "gpu_type": gpu_type,
        "model_config": config_ref,
        "volume_id": getattr(args, "volume_id", None),
        "timeout": timeout,
    }
    if vllm_overrides:
        managed_kwargs["vllm_overrides"] = vllm_overrides

    managed_lifecycle = not _provider_is_unmanaged(provider, provider_cls)
    hooks_enabled = managed_lifecycle
    if hooks_enabled:
        state_reason = _state_writable_reason(state_file)
        if state_reason is not None:
            if is_user_defined:
                print(
                    f"[exec] ERROR: state file is not writable ({state_reason}); refusing to "
                    "start.",
                    file=sys.stderr,
                )
                return 2
            print(
                f"[exec] WARNING: state file is not writable ({state_reason}); continuing "
                "without tracking this instance.",
                file=sys.stderr,
            )
            hooks_enabled = False
    python_trace = _PythonTrace(managed=managed_lifecycle)
    python_context: dict[str, Any] = {
        "max_runtime_seconds": args.max_runtime,
        "idle_timeout_seconds": args.idle_timeout,
        "secret_names_seen": python_secret_seen,
        "python_target": _python_record_target(handle.entry),
    }
    python_config: dict[str, Any] | None = None
    if is_python:
        on_provisioned, on_terminated, python_config = _python_lifecycle_callbacks(
            state_file=state_file if hooks_enabled else None,
            provider_key=provider_key,
            provider=provider,
            provider_cls=provider_cls,
            trace=python_trace,
            context=python_context,
            in_use_by="exec",
            vllm_overrides=vllm_overrides,
        )
        managed_kwargs["on_provisioned"] = on_provisioned
        managed_kwargs["on_terminated"] = on_terminated
    elif hooks_enabled:
        hooks = _build_managed_hooks(
            state_file,
            "exec",
            provider,
            provider_key,
            tolerant=not is_command,
        )
        if _managed_instance_accepts_hook(provider, "on_provisioned"):
            managed_kwargs["on_provisioned"] = hooks["on_provisioned"]
        if _managed_instance_accepts_hook(provider, "on_terminated"):
            managed_kwargs["on_terminated"] = hooks["on_terminated"]
    if not is_python:
        _configure_command_provision_hooks(provider, state_file, provider_key, in_use_by="exec")

    exit_code = 1
    entered = False
    from commandinfer.providers.base import ComputeProvider, ProviderConfigError, TerminationError

    try:
        if is_python:
            assert python_config is not None
            managed_context = ComputeProvider.managed_instance(
                provider,
                **managed_kwargs,
                python_config=python_config,
            )
        else:
            managed_context = provider.managed_instance(**managed_kwargs)
        with managed_context as instance:
            entered = True
            if is_python:
                checked_ready = python_context.get("checked", {})
                extra_secret_envs = tuple(
                    dict.fromkeys(
                        (
                            *python_yaml_secret_names,
                            *checked_ready.get("secret_env_names", ()),
                        )
                    )
                )
                connection_base_url = str(checked_ready.get("openai_base_url") or "")
                connection_api_key = checked_ready.get("api_key")
            else:
                extra_secret_envs = _provider_secret_env_names(provider)
                connection_base_url = instance.openai_base_url
                connection_api_key = instance.api_key
            if is_endpoint:
                served_name = _served_model_name_from_config(cfg) or ""
                print(
                    f"[exec] provider={provider_name} "
                    f"endpoint_url={_safe_url_for_output(instance.openai_base_url)} "
                    f"served_model_name={served_name}",
                    file=sys.stderr,
                )
            child_env = build_exec_env(
                cfg,
                openai_base_url=connection_base_url,
                api_key=connection_api_key,
                context_reserve=args.context_reserve,
                extra_secret_envs=extra_secret_envs,
            )
            python_instance_id = _python_tracked_instance_id(python_context) if is_python else None
            try:
                exit_code = _run_child_process(cmd_argv, child_env)
            finally:
                tracked_instance_id = (
                    python_instance_id if python_instance_id is not None else instance.instance_id
                )
                try:
                    with _python_code(provider, python=is_python):
                        est_cost = provider.get_cost_estimate(tracked_instance_id)
                    if _provider_is_unmanaged(provider, provider_cls):
                        print(
                            f"[exec] Estimated cost for endpoint: ${est_cost:.4f} USD "
                            "(external server; no termination).",
                            file=sys.stderr,
                        )
                    else:
                        print(
                            f"[exec] Estimated cost for pod {tracked_instance_id}: "
                            f"${est_cost:.4f} USD (terminating...)",
                            file=sys.stderr,
                        )
                except Exception as cost_exc:
                    shown = type(cost_exc).__name__ if is_python else cost_exc
                    if _provider_is_unmanaged(provider, provider_cls):
                        print(
                            f"[exec] Estimated cost unavailable ({shown}); "
                            "external endpoint; no termination.",
                            file=sys.stderr,
                        )
                    else:
                        print(
                            f"[exec] Estimated cost unavailable ({shown}); "
                            f"terminating pod {tracked_instance_id}...",
                            file=sys.stderr,
                        )
                if is_python and not isinstance(sys.exc_info()[1], (KeyboardInterrupt, SystemExit)):
                    _python_check_capabilities(provider, provider_cls)
    except _InstanceCollisionError as exc:
        print(
            f"[exec] ERROR: Instance '{exc.instance_id}' is already tracked for provider "
            f"{exc.existing_provider!r}; refusing to overwrite or terminate it. Check the "
            "tracked instance manually before removing its record.",
            file=sys.stderr,
        )
        return 2
    except Exception as exc:
        if is_python:
            return _python_trace_failure("exec", python_trace, exc, provider_key=provider_key)
        if isinstance(exc, ProviderConfigError):
            if is_command:
                print(f"[exec] ERROR: {exc}", file=sys.stderr)
                return 2
            raise
        if isinstance(exc, TerminationError):
            if is_command:
                _report_command_termination_failure("exec", exc)
                return 1
            raise
        if isinstance(exc, ProviderError):
            if not entered and _provider_is_unmanaged(provider, provider_cls):
                print(f"[exec] ERROR: {exc}", file=sys.stderr)
                return 1
            if is_command:
                print(f"[exec] ERROR: {exc}", file=sys.stderr)
                return 1
            raise
        raise

    return exit_code


def cmd_batch(
    args: argparse.Namespace,
    provider_factory: Callable[..., Any] | None,
) -> int:
    """Run a fixed-concurrency worker pool of JSONL tasks against an on-demand or reused pod."""
    from commandinfer import batch
    from commandinfer.providers.base import (
        ProviderError,
        PythonProviderValidationError,
        apply_vllm_overrides,
    )
    from commandinfer.providers.registry import DEFAULT_PROVIDER_NAME

    requested_provider = getattr(args, "provider", None) or DEFAULT_PROVIDER_NAME
    handle = _args_provider_handle(args, requested_provider)
    provider_name = handle.key
    provider_key = handle.key
    is_endpoint = provider_name == "endpoint"
    is_python = handle.is_python
    is_command = handle.is_command
    is_user_defined = handle.is_user_defined
    provider_cls: Any = None if is_python else handle.entry
    cloud_type = getattr(args, "cloud_type", None)
    effective_volume_id = (
        None if getattr(args, "no_volume", False) else getattr(args, "volume_id", None)
    )
    # The command's resolutions of providers, kept from the first check to the reuse.
    reuse_resolutions: _RecordResolutions = _initial_record_resolutions(args)
    if (
        isinstance(args.instance_id, str)
        and args.instance_id == ""
        and _empty_id_targets_python(args, reuse_resolutions)
    ):
        print(
            "[batch] ERROR: --instance-id must be non-empty for Python providers.",
            file=sys.stderr,
        )
        return 2

    # 1. Pre-flight config validation (before any Pod provisioning -> exit 2)
    resume_mode = args.resume_mode or batch.DEFAULT_RESUME_MODE
    if args.resume_mode is not None and not args.resume:
        print("[batch] ERROR: --resume-mode requires --resume.", file=sys.stderr)
        return 2
    completed_exit_codes = batch.DEFAULT_RESUME_COMPLETED_EXIT_CODES
    if args.resume_completed_exit_codes is not None:
        if not args.resume or resume_mode != "completed":
            print(
                "[batch] ERROR: --resume-completed-exit-codes requires --resume --resume-mode completed.",
                file=sys.stderr,
            )
            return 2
        try:
            completed_exit_codes = batch.parse_exit_code_list(args.resume_completed_exit_codes)
        except batch.BatchConfigError as exc:
            print(f"[batch] ERROR: {exc}", file=sys.stderr)
            return 2

    try:
        all_tasks = batch.load_batch_tasks(Path(args.tasks))
    except batch.BatchConfigError as exc:
        print(f"[batch] ERROR: {exc}", file=sys.stderr)
        return 2

    output_dir = Path(args.output_dir)
    skipped_count = 0
    if args.resume:
        completed_ids, resume_line = batch.plan_resume(
            [t.id for t in all_tasks],
            output_dir / "results.jsonl",
            mode=resume_mode,
            completed_exit_codes=completed_exit_codes,
        )
        print(f"[batch] {resume_line}", file=sys.stderr)
        pending_tasks = [t for t in all_tasks if t.id not in completed_ids]
        skipped_count = len(all_tasks) - len(pending_tasks)
        if not pending_tasks:
            print(
                f"[batch] All {len(all_tasks)} task(s) are already completed in "
                f"{output_dir / 'results.jsonl'}; skipping pod provisioning.",
                file=sys.stderr,
            )
            return 0
    else:
        pending_tasks = all_tasks

    # 2. Reuse mode: use existing tracked instance without terminating on exit
    if args.reuse or args.instance_id:
        # As given (a relative path follows a renamed working directory, as before).
        # Shared state operations take the path as given, as in a3b2e39; it is fixed
        # to an absolute path only below, before a Python record's module is loaded.
        state_file = Path(args.state_file)
        from commandinfer.providers.registry import UnknownProviderError

        def _validate_batch_reuse(record: Mapping[str, Any]) -> str | None:
            if args.max_budget_usd is None or args.max_budget_usd <= 0:
                return None
            try:
                raw_provider = _record_provider_name(record)
                _resolved_key, resolved_entry = _resolve_record_provider(
                    raw_provider, reuse_resolutions
                )
            except (UnknownProviderError, ValueError):
                return None
            if _provider_is_command(resolved_entry):
                if record.get("hourly_cost_usd") is None:
                    return (
                        "Command provider record has no known hourly cost; cannot enforce "
                        "--max-budget-usd with --reuse. Set hourly_cost_usd in the definition "
                        "or omit --max-budget-usd."
                    )
                return None
            if _entry_is_python(resolved_entry) or _provider_is_python(resolved_entry):
                # The stored rate itself must be usable (a known 0.0 is fine): a negative
                # rate can round to an estimate of -0.0 that never reaches the budget.
                hourly = _python_rate_number(record.get("hourly_cost_usd"))
                estimate = _estimate_record_cost_usd(record) if hourly is not None else None
                if estimate is None or not math.isfinite(estimate) or estimate < 0:
                    return (
                        "Python provider record has no usable hourly cost estimate; cannot "
                        "enforce --max-budget-usd with --reuse. Check hourly_cost_usd and "
                        "created_at or omit --max-budget-usd."
                    )
            return None

        try:
            approvals_by_provider: dict[str, _PythonApproval] = {}
            approval_validator, reuse_selected_validator = _reuse_python_validators(
                args,
                approvals_by_provider,
                reuse_resolutions,
            )
            claim = _claim_reuse_record(
                state_file,
                instance_id=args.instance_id,
                command="batch",
                approval_validator=approval_validator,
                python_selected_validator=reuse_selected_validator,
                validate=_validate_batch_reuse,
                connection_validator=functools.partial(
                    _command_record_connection_error, resolutions=reuse_resolutions
                ),
                resolutions=reuse_resolutions,
            )
        except _ReuseSelectionError as exc:
            if exc.excluded:
                _print_skipped_in_use("batch", exc.excluded)
            if exc.unusable:
                _print_skipped_unusable("batch", exc.unusable)
            print(f"[batch] ERROR: {exc}", file=sys.stderr)
            return 2
        except (StateFileError, TimeoutError, OSError) as exc:
            print(f"[batch] ERROR: {_state_error_message(exc)}", file=sys.stderr)
            return 2
        if claim.excluded:
            _print_skipped_in_use("batch", claim.excluded)
        if claim.unusable:
            _print_skipped_unusable("batch", claim.unusable)
        if claim.warning:
            print(f"[batch] WARNING: {claim.warning}", file=sys.stderr)
        selected_id = claim.instance_id
        record = claim.record
        try:
            from commandinfer.providers.base import ProviderConfigError
            from commandinfer.providers.registry import UnknownProviderError

            try:
                record_provider_raw = _record_provider_name(record)
            except (ProviderConfigError, UnknownProviderError) as exc:
                print(
                    f"[batch] ERROR: {exc} Restore the provider definition or remove the tracked "
                    "record manually.",
                    file=sys.stderr,
                )
                return 2
            approval_raw = (
                record.get("provider")
                if isinstance(record.get("provider"), str)
                else record_provider_raw
            )
            approval = approvals_by_provider.get(approval_raw)
            python_yaml_secret_names: tuple[str, ...] = ()
            if approval is not None:
                # A Python record: its code may change the working directory, so the
                # path used to release the claim and the YAML secret_env names are
                # fixed before the module is loaded.
                state_file = _absolute_state_path(state_file)
                # The selected definition's names are included even when listing every
                # YAML fails (design v23).
                python_yaml_secret_names = tuple(
                    dict.fromkeys(
                        (
                            *_python_selected_definition_secret_env(approval.ref),
                            *_python_yaml_secret_env_names(),
                        )
                    )
                )
                record_provider = approval.ref.record_key
                record_provider_cls, load_error = _load_handle_class(
                    "batch",
                    _ProviderHandle(
                        record_provider,
                        approval.ref,
                        approval,
                        approval_raw=approval_raw,
                    ),
                    args=args,
                    resolutions=reuse_resolutions,
                )
                if load_error is not None:
                    return load_error
                # The record's managed_lifecycle and billing from provisioning must still
                # be the class's (design v21); the record is kept as it is.
                mismatch = _python_record_capability_mismatch(record, record_provider_cls)
                if mismatch is not None:
                    print(
                        f"[batch] ERROR: Instance {selected_id}: {mismatch}. The tracked "
                        "record was kept; check the instance manually in your cloud "
                        "provider before reusing, changing or removing it.",
                        file=sys.stderr,
                    )
                    return 2
                record_is_python = True
            else:
                try:
                    record_provider, record_entry = _resolve_record_provider(
                        record_provider_raw, reuse_resolutions
                    )
                except (ProviderConfigError, UnknownProviderError) as exc:
                    print(
                        f"[batch] ERROR: {exc} Restore the provider definition or remove the tracked "
                        "record manually.",
                        file=sys.stderr,
                    )
                    return 2
                record_is_python = _entry_is_python(record_entry) or _provider_is_python(
                    record_entry
                )
                if record_is_python:
                    print(
                        f"[batch] ERROR: Tracked Python provider record {approval_raw!r} has no "
                        "approval; refusing to load.",
                        file=sys.stderr,
                    )
                    return 2
                record_provider_cls = record_entry
            if record_provider == "endpoint":
                print(
                    "[batch] ERROR: endpoint does not support --reuse or --instance-id; "
                    "connect directly with --endpoint-url.",
                    file=sys.stderr,
                )
                return 2
            explicit_provider = getattr(args, "provider_explicit", None)
            if explicit_provider is not None and explicit_provider != record_provider:
                print(
                    f"[batch] ERROR: --provider {explicit_provider!r} conflicts with tracked instance "
                    f"{record.get('instance_id')!r} provider {record_provider!r}.",
                    file=sys.stderr,
                )
                return 2

            cli_overrides = _extract_vllm_overrides(args)
            config_ref = str(
                record.get("model_config")
                or args.config
                or _default_model_config(record_provider_cls)
                or ""
            )
            if not config_ref:
                print(
                    f"[batch] ERROR: Tracked instance {record.get('instance_id')!r} has no "
                    "model_config; pass --config.",
                    file=sys.stderr,
                )
                return 2
            try:
                cfg, config_source = config_module.load_model_config_with_source(config_ref)
            except (FileNotFoundError, ValueError) as exc:
                print(f"[batch] ERROR: {exc}", file=sys.stderr)
                return 2
            _print_config_source("batch", config_source)
            saved_overrides = (
                record.get("vllm_overrides")
                if isinstance(record.get("vllm_overrides"), Mapping)
                else None
            )
            merged_overrides = {**(saved_overrides or {}), **cli_overrides}
            if merged_overrides:
                try:
                    cfg = apply_vllm_overrides(cfg, merged_overrides)
                except ValueError as exc:
                    print(f"[batch] ERROR: {exc}", file=sys.stderr)
                    return 2

            openai_base_url = str(record["openai_base_url"])
            recorded_api_key_env = None if record_is_python else record.get("api_key_env")
            api_key_env_name = (
                recorded_api_key_env.strip()
                if isinstance(recorded_api_key_env, str) and recorded_api_key_env.strip()
                else None
            )
            if api_key_env_name:
                api_key = os.environ.get(api_key_env_name)
                if not api_key:
                    print(
                        f"[batch] ERROR: Environment variable {api_key_env_name} named by "
                        "api_key_env is not set or is empty.",
                        file=sys.stderr,
                    )
                    return 2
            else:
                api_key = record.get("api_key")
            rejection = _reject_inference_key("batch", _stringify_inference_key(api_key))
            if rejection is not None:
                return rejection
            secret_env_parts = [
                *python_yaml_secret_names,
                *_provider_class_secret_env_names(record_provider_cls),
                *_record_secret_env_names(record),
            ]
            if api_key_env_name:
                secret_env_parts.append(api_key_env_name)
            extra_secret_envs = tuple(dict.fromkeys(secret_env_parts))
            base_exec_env = build_exec_env(
                cfg,
                openai_base_url=openai_base_url,
                api_key=api_key,
                context_reserve=args.context_reserve,
                extra_secret_envs=extra_secret_envs,
            )

            reuse_concurrency = _resolve_batch_concurrency(args, record_provider_cls)
            reuse_cloud_type = cloud_type if record_provider == DEFAULT_PROVIDER_NAME else None
            record_is_command = _provider_is_command(record_provider_cls) or _provider_is_command(
                record_provider
            )
            record_is_user_defined = record_is_command or record_is_python
            reuse_health_kwargs: dict[str, Any] = {}
            reuse_metrics_kwargs: dict[str, Any] = {}
            reuse_allow_local = args.allow_local_upstream
            if record_is_user_defined:
                from commandinfer.providers.endpoint import endpoint_allows_local_upstream

                local_upstream = endpoint_allows_local_upstream(openai_base_url)
                reuse_health_kwargs = {
                    "trust_env": not local_upstream,
                    "follow_redirects": False,
                }
                reuse_metrics_kwargs = {
                    **reuse_health_kwargs,
                    "include_exception_detail": False,
                }
                reuse_allow_local = reuse_allow_local or local_upstream
            exit_code, _summary = batch.run_batch_pool(
                pending_tasks,
                base_exec_env=base_exec_env,
                output_dir=output_dir,
                concurrency=reuse_concurrency,
                extra_secret_envs=extra_secret_envs,
                docker_concurrency=args.docker_concurrency,
                task_timeout=float(args.task_timeout),
                drain_timeout=float(args.drain_timeout) if args.drain_timeout is not None else None,
                max_budget_usd=args.max_budget_usd,
                max_consecutive_errors=args.max_consecutive_errors,
                progress_interval=args.progress_interval,
                cost_fn=lambda: _estimate_record_cost_usd(record),
                health_check_fn=lambda: batch.check_vllm_health(
                    openai_base_url, api_key, **reuse_health_kwargs
                ),
                metrics_fetch_fn=lambda: batch.fetch_vllm_metrics(
                    openai_base_url, api_key, **reuse_metrics_kwargs
                ),
                isolate_network=args.isolate_network,
                proxy_image=args.proxy_image,
                allow_local_upstream=reuse_allow_local,
                skipped_count=skipped_count,
                total_manifest_tasks=len(all_tasks),
                instance_id=str(record.get("instance_id") or selected_id),
                gpu_type=str(record.get("gpu_type") or ""),
                cloud_type=reuse_cloud_type,
                provider=record_provider,
                allow_openai_api_key_fallback=(
                    record_provider == DEFAULT_PROVIDER_NAME and not record_is_user_defined
                ),
                endpoint_url=_safe_url_for_output(openai_base_url),
                served_model_name=_served_model_name_from_config(cfg),
                config_source=_config_source_payload(config_source),
            )
            print(
                f"[batch] Reused pod {record['instance_id']} (left running).",
                file=sys.stderr,
            )
            return exit_code
        finally:
            if claim.claimed:
                _clear_record_in_use(state_file, selected_id, "batch")

    # 3. On-demand mode: provision, wait for readiness, run pool, guarantee Terminate
    # Python: fixed once, before the module is imported, the class created or
    # secret_env_names() called, and used for every later state operation. Built-in and
    # command providers run no user code here and keep the path as given.
    state_file = Path(args.state_file)
    if is_python:
        state_file = _absolute_state_path(state_file)
        state_reason = _state_writable_reason(state_file)
        if state_reason is not None:
            print(
                f"[batch] ERROR: state file is not writable ({state_reason}); refusing to start.",
                file=sys.stderr,
            )
            return 2
        # Read before the module is imported (see _python_yaml_secret_env_names).
        python_yaml_secret_names = _python_yaml_secret_env_names()
        provider_cls, load_error = _load_handle_class("batch", handle, args=args)
        if load_error is not None:
            return load_error
    config_source: config_module.ModelConfigSource | None = None
    if is_endpoint:
        from commandinfer.providers.endpoint import resolve_endpoint_settings

        settings = resolve_endpoint_settings(args)
        cfg = settings.config
        config_ref = settings.model_config or settings.served_model_name
        vllm_overrides: dict[str, int] = {}
        if settings.model_config:
            try:
                _, config_source = config_module.load_model_config_with_source(
                    settings.model_config
                )
            except (FileNotFoundError, ValueError):
                config_source = None
        rejection = _reject_inference_key("batch", settings.api_key)
    else:
        config_ref = _default_model_config(provider_cls) if args.config is None else args.config
        if config_ref is None:
            print("[batch] ERROR: No model config is available; pass --config.", file=sys.stderr)
            return 2
        vllm_overrides = _extract_vllm_overrides(args)
        try:
            cfg, config_source = config_module.load_model_config_with_source(config_ref)
            cfg = apply_vllm_overrides(cfg, vllm_overrides)
        except (FileNotFoundError, ValueError) as exc:
            print(f"[batch] ERROR: {exc}", file=sys.stderr)
            return 2
        rejection = _reject_inference_key("batch", _resolve_new_inference_key(args, cfg))
    if config_source is not None:
        _print_config_source("batch", config_source)
    if rejection is not None:
        return rejection

    hardware_cfg = cfg.get("hardware", {})
    runtime_cfg = cfg.get("runtime", {})
    gpu_type = args.gpu or str(hardware_cfg.get("recommended_gpu", "NVIDIA L40S"))
    timeout = (
        args.timeout
        if args.timeout is not None
        else int(runtime_cfg.get("startup_timeout_seconds", 240))
    )
    concurrency = _resolve_batch_concurrency(args, provider_cls)
    if not is_endpoint:
        rate_error = _preflight_hourly_rates(
            "batch",
            provider_cls,
            _candidate_gpu_types(gpu_type, hardware_cfg),
            str(cloud_type or "SECURE"),
            budget_usd=args.max_budget_usd,
        )
        if rate_error is not None:
            return rate_error

    try:
        effective_max_runtime = batch.compute_effective_max_runtime(
            args.max_runtime,
            max_budget_usd=args.max_budget_usd,
            gpu_type=gpu_type,
            cloud_type=str(cloud_type or "SECURE"),
            provider=provider_cls,
            fallback_gpu_types=_candidate_gpu_types(gpu_type, hardware_cfg)[1:],
        )
    except (batch.BatchConfigError, ValueError) as exc:
        print(f"[batch] ERROR: {exc}", file=sys.stderr)
        return 2

    provider_common: dict[str, Any] = {
        "max_runtime_seconds": effective_max_runtime,
        "idle_timeout_seconds": args.idle_timeout,
        "vllm_api_key": args.vllm_api_key,
        "terminate_on_exit": True,
    }
    if provider_name == DEFAULT_PROVIDER_NAME:
        provider_common["max_budget_usd"] = args.max_budget_usd
        provider_common["requested_max_runtime_seconds"] = args.max_runtime
    provider, create_error = _python_create_provider(
        "batch",
        provider_cls,
        args,
        "batch",
        provider_factory,
        is_python=is_python,
        **provider_common,
    )
    if create_error is not None:
        return create_error
    if not is_python:
        rejection = _reject_invalid_provider_capabilities("batch", provider)
        if rejection is not None:
            return rejection
    # Every secret variable name declared during this command (design v20): a name
    # declared before the start stays stripped and recorded even if dropped later.
    python_secret_seen: dict[str, None] = dict.fromkeys(
        _python_selected_definition_secret_env(handle.entry)
    )
    if is_python:
        secret_check = _python_validate_before_start(
            provider, provider_cls, seen=python_secret_seen
        )
        if secret_check is not None:
            code, message = secret_check
            _python_print_validation_error("batch", message)
            return code

    managed_kwargs: dict[str, Any] = {
        "gpu_type": gpu_type,
        "model_config": config_ref,
        "volume_id": effective_volume_id,
        "timeout": timeout,
    }
    if vllm_overrides:
        managed_kwargs["vllm_overrides"] = vllm_overrides

    managed_lifecycle = not _provider_is_unmanaged(provider, provider_cls)
    hooks_enabled = managed_lifecycle
    if hooks_enabled:
        state_reason = _state_writable_reason(state_file)
        if state_reason is not None:
            if is_user_defined:
                print(
                    f"[batch] ERROR: state file is not writable ({state_reason}); refusing to "
                    "start.",
                    file=sys.stderr,
                )
                return 2
            print(
                f"[batch] WARNING: state file is not writable ({state_reason}); continuing "
                "without tracking this instance.",
                file=sys.stderr,
            )
            hooks_enabled = False
    python_trace = _PythonTrace(managed=managed_lifecycle)
    python_context: dict[str, Any] = {
        "max_runtime_seconds": effective_max_runtime,
        "idle_timeout_seconds": args.idle_timeout,
        "secret_names_seen": python_secret_seen,
        "python_target": _python_record_target(handle.entry),
    }
    python_config: dict[str, Any] | None = None
    if is_python:
        on_provisioned, on_terminated, python_config = _python_lifecycle_callbacks(
            state_file=state_file if hooks_enabled else None,
            provider_key=provider_key,
            provider=provider,
            provider_cls=provider_cls,
            trace=python_trace,
            context=python_context,
            in_use_by="batch",
            vllm_overrides=vllm_overrides,
        )
        managed_kwargs["on_provisioned"] = on_provisioned
        managed_kwargs["on_terminated"] = on_terminated
    elif hooks_enabled:
        hooks = _build_managed_hooks(
            state_file,
            "batch",
            provider,
            provider_key,
            tolerant=not is_command,
        )
        if _managed_instance_accepts_hook(provider, "on_provisioned"):
            managed_kwargs["on_provisioned"] = hooks["on_provisioned"]
        if _managed_instance_accepts_hook(provider, "on_terminated"):
            managed_kwargs["on_terminated"] = hooks["on_terminated"]
    if not is_python:
        _configure_command_provision_hooks(provider, state_file, provider_key, in_use_by="batch")

    exit_code = 1
    entered = False
    from commandinfer.providers.base import ComputeProvider, ProviderConfigError, TerminationError

    try:
        if is_python:
            assert python_config is not None
            managed_context = ComputeProvider.managed_instance(
                provider,
                **managed_kwargs,
                python_config=python_config,
            )
        else:
            managed_context = provider.managed_instance(**managed_kwargs)
        with managed_context as instance:
            entered = True
            if is_python:
                checked_ready = python_context.get("checked", {})
                extra_secret_envs = tuple(
                    dict.fromkeys(
                        (
                            *python_yaml_secret_names,
                            *checked_ready.get("secret_env_names", ()),
                        )
                    )
                )
                connection_base_url = str(checked_ready.get("openai_base_url") or "")
                connection_api_key = checked_ready.get("api_key")
            else:
                extra_secret_envs = _provider_secret_env_names(provider)
                connection_base_url = instance.openai_base_url
                connection_api_key = instance.api_key
            base_exec_env = build_exec_env(
                cfg,
                openai_base_url=connection_base_url,
                api_key=connection_api_key,
                context_reserve=args.context_reserve,
                extra_secret_envs=extra_secret_envs,
            )
            allow_local_upstream = args.allow_local_upstream
            endpoint_http_options: dict[str, Any] = {}
            endpoint_metrics_options: dict[str, Any] = {}
            if is_endpoint or is_user_defined:
                from commandinfer.providers.endpoint import endpoint_allows_local_upstream

                local_upstream = endpoint_allows_local_upstream(connection_base_url)
                endpoint_http_options = {
                    "trust_env": not local_upstream,
                    "follow_redirects": False,
                }
                endpoint_metrics_options = {
                    **endpoint_http_options,
                    "include_exception_detail": False,
                }
                allow_local_upstream = allow_local_upstream or local_upstream
            python_instance_id = _python_tracked_instance_id(python_context) if is_python else None
            capability_failure: list[BaseException] = []
            capability_lock = threading.Lock()
            last_python_estimate: list[Any] = []
            last_finite_python_estimate: list[float] = []

            def _capability_failed() -> bool:
                with capability_lock:
                    return bool(capability_failure)

            def _cost_fn() -> float | None:
                if python_instance_id is not None:
                    with capability_lock:
                        if capability_failure:
                            return last_python_estimate[0] if last_python_estimate else None
                        returned = False
                        estimate: Any = None
                        try:
                            with _python_code(provider, python=True):
                                estimate = provider.get_cost_estimate(python_instance_id)
                            returned = True
                        finally:
                            if not isinstance(sys.exc_info()[1], (KeyboardInterrupt, SystemExit)):
                                try:
                                    _python_check_capabilities(provider, provider_cls)
                                except PythonProviderValidationError as exc:
                                    if not capability_failure:
                                        capability_failure.append(exc)
                            if returned:
                                estimate, remember = _python_cost_estimate_for_budget(
                                    estimate,
                                    budget_enabled=args.max_budget_usd is not None,
                                )
                                if remember:
                                    if last_python_estimate:
                                        last_python_estimate[0] = estimate
                                    else:
                                        last_python_estimate.append(estimate)
                                if type(estimate) is float and math.isfinite(estimate):
                                    if last_finite_python_estimate:
                                        last_finite_python_estimate[0] = estimate
                                    else:
                                        last_finite_python_estimate.append(estimate)
                        if returned:
                            return estimate
                        return None
                return provider.get_cost_estimate(instance.instance_id)

            def _summary_cost() -> float | None:
                try:
                    raw = _cost_fn()
                    value = float(raw) if raw is not None else None
                except Exception:
                    value = None
                if value is not None and math.isfinite(value):
                    return value
                with capability_lock:
                    if last_finite_python_estimate:
                        return last_finite_python_estimate[0]
                return None

            exit_code, _summary = batch.run_batch_pool(
                pending_tasks,
                base_exec_env=base_exec_env,
                output_dir=output_dir,
                concurrency=concurrency,
                extra_secret_envs=extra_secret_envs,
                docker_concurrency=args.docker_concurrency,
                task_timeout=float(args.task_timeout),
                drain_timeout=(
                    float(args.drain_timeout) if args.drain_timeout is not None else None
                ),
                max_budget_usd=args.max_budget_usd,
                max_consecutive_errors=args.max_consecutive_errors,
                progress_interval=args.progress_interval,
                cost_fn=_cost_fn,
                stop_check_fn=(_capability_failed if python_instance_id is not None else None),
                summary_cost_fn=(_summary_cost if python_instance_id is not None else None),
                health_check_fn=lambda: batch.check_vllm_health(
                    connection_base_url, connection_api_key, **endpoint_http_options
                ),
                metrics_fetch_fn=lambda: batch.fetch_vllm_metrics(
                    connection_base_url, connection_api_key, **endpoint_metrics_options
                ),
                isolate_network=args.isolate_network,
                proxy_image=args.proxy_image,
                allow_local_upstream=allow_local_upstream,
                skipped_count=skipped_count,
                total_manifest_tasks=len(all_tasks),
                instance_id=(
                    python_instance_id if python_instance_id is not None else instance.instance_id
                ),
                gpu_type=instance.gpu_type,
                cloud_type=cloud_type,
                provider=provider_key,
                allow_openai_api_key_fallback=(
                    provider_name == DEFAULT_PROVIDER_NAME and not is_user_defined
                ),
                endpoint_url=_safe_url_for_output(connection_base_url),
                served_model_name=_served_model_name_from_config(cfg),
                config_source=(
                    _config_source_payload(config_source) if config_source is not None else None
                ),
            )
            if python_instance_id is not None and exit_code != 130:
                if capability_failure:
                    raise capability_failure[0]
                _python_check_capabilities(provider, provider_cls)
            if _provider_is_unmanaged(provider, provider_cls):
                print(
                    f"[batch] {provider_name} batch finished (external server is not terminated).",
                    file=sys.stderr,
                )
            else:
                stop_target = (
                    python_instance_id if python_instance_id is not None else instance.instance_id
                )
                print(
                    f"[batch] Terminating pod {stop_target}...",
                    file=sys.stderr,
                )
    except _InstanceCollisionError as exc:
        print(
            f"[batch] ERROR: Instance '{exc.instance_id}' is already tracked for provider "
            f"{exc.existing_provider!r}; refusing to overwrite or terminate it. Check the "
            "tracked instance manually before removing its record.",
            file=sys.stderr,
        )
        return 2
    except Exception as exc:
        if is_python:
            return _python_trace_failure("batch", python_trace, exc, provider_key=provider_key)
        if isinstance(exc, ProviderConfigError):
            if is_command:
                print(f"[batch] ERROR: {exc}", file=sys.stderr)
                return 2
            raise
        if isinstance(exc, TerminationError):
            if is_command:
                _report_command_termination_failure("batch", exc)
                return 1
            raise
        if isinstance(exc, ProviderError):
            if not entered and _provider_is_unmanaged(provider, provider_cls):
                print(f"[batch] ERROR: {exc}", file=sys.stderr)
                return 1
            if is_command:
                print(f"[batch] ERROR: {exc}", file=sys.stderr)
                return 1
            raise
        raise

    return exit_code


def _python_up_stop_exit(
    controller: Any,
    instance_id: str,
    provider_key: str,
) -> int:
    terminated, error = controller.wait_for_stop()
    reason = controller.stop_reason or "provider stop started"
    print(f"[up] ERROR: {reason}; instance {instance_id}", file=sys.stderr)
    if not terminated:
        if error is not None:
            print(
                f"[up] ERROR: Python provider failed ({type(error).__name__}).",
                file=sys.stderr,
            )
        print(
            f"[up] ERROR: {_python_manual_guidance(instance_id, provider_key)}",
            file=sys.stderr,
        )
    return 1


def _cmd_up_python(
    args: argparse.Namespace,
    provider: Any,
    provider_cls: Any,
    provider_key: str,
    state_file: Path,
    gpu_type: str,
    timeout: int,
    vllm_overrides: Mapping[str, Any] | None,
    provision_kwargs: Mapping[str, Any],
    secret_names_seen: dict[str, None],
    python_target: Mapping[str, str] | None = None,
) -> int:
    from commandinfer.providers.base import (
        InstanceStatus,
        PythonInvalidInstanceIdError,
        PythonProviderValidationError,
        PythonStopController,
        python_confirm_instance_id,
        python_error_text,
        raise_deferred,
    )

    from commandinfer.providers.loader import python_class_capabilities

    # The stop responsibility and the timers follow the class check's values (the
    # instance was checked to keep them before this point).
    class_capabilities = python_class_capabilities(provider_cls)
    if class_capabilities is not None:
        managed = class_capabilities.managed_lifecycle is not False
        class_billing = bool(class_capabilities.billing)
    else:
        managed = not _provider_is_unmanaged(provider, provider_cls)
        class_billing = bool(getattr(getattr(provider, "capabilities", None), "billing", False))
    trace = _PythonTrace(managed=managed)
    record_saved = False
    # The ID confirmed right after provision(); records, timers and stops use only this.
    confirmed_id: str | None = None
    own_record: dict[str, Any] | None = None

    def _current_owner() -> dict[str, Any] | None:
        return own_record

    def _commit_owner(record: dict[str, Any]) -> None:
        nonlocal own_record
        own_record = record

    def _on_terminated(instance: Any) -> None:
        trace.terminated_confirmed = True
        if confirmed_id is None:
            return
        try:
            _python_remove_owned_record(state_file, confirmed_id, _current_owner)
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            trace.record_error = exc
            raise _PythonRecordError(
                f"Failed to remove state record for terminated instance "
                f"{confirmed_id}: {_safe_exc_reason(exc)}"
            ) from None

    controller = PythonStopController(
        provider,
        on_terminated=_on_terminated if managed else None,
    )
    instance: Any = None
    try:
        # Right before provision(): the instance still keeps the class's values.
        _python_check_capabilities(provider, provider_cls)
    except PythonProviderValidationError as exc:
        _python_print_validation_error("up", python_error_text(exc))
        return 2
    # An interrupt while the working directory is restored after provision() is held
    # until the instance is owned (ID confirmed, controller bound, provisional record and
    # collision check), then raised so the stop below handles it.
    interrupted: list[BaseException] = []
    try:
        invalid_id = False
        try:
            with _python_code(provider, python=True, deferred=interrupted):
                instance = provider.provision(**dict(provision_kwargs))
                # The ID is read and the controller bound before the working directory
                # is restored, so a value changed meanwhile is never used.
                try:
                    instance_id = python_confirm_instance_id(instance)
                except PythonInvalidInstanceIdError:
                    invalid_id = True
                else:
                    confirmed_id = instance_id
                    trace.instance_id = instance_id
                    controller.bind(instance, instance_id=instance_id)
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            raise_deferred(interrupted)
            return _python_trace_failure("up", trace, exc, provider_key=provider_key)
        trace.provider_key = provider_key
        if invalid_id:
            controller.discard()
            _python_report_invalid_instance_id("up", managed=managed)
            raise_deferred(interrupted)
            return 1
        provisional = _python_provisional_record(
            instance,
            provider_key,
            instance_id=instance_id,
            in_use_by=None,
            class_capabilities=class_capabilities,
            secret_env_names=tuple(secret_names_seen),
            target=python_target,
        )
        try:
            _save_provisioned_record(state_file, instance_id, provisional, provider_key)
        except _InstanceCollisionError as exc:
            controller.discard()
            print(
                f"[up] ERROR: Instance '{exc.instance_id}' is already tracked for provider "
                f"{exc.existing_provider!r}; refusing to overwrite or terminate it. Check the "
                "tracked instance manually before removing its record.",
                file=sys.stderr,
            )
            raise_deferred(interrupted)
            return 2
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            trace.record_error = exc
            raise_deferred(interrupted)
            raise _PythonRecordError(
                f"Failed to record instance {instance_id}: {_safe_exc_reason(exc)}"
            ) from None
        record_saved = True
        own_record = provisional
        raise_deferred(interrupted)
        print(
            f"[up] Provisioned pod {instance_id} "
            f"(gpu={provisional['gpu_type']}, "
            f"rate={_python_rate_label(provisional['hourly_cost_usd'])}). "
            f"Waiting up to {timeout}s for /v1/models..."
        )
        _python_validate_pre_ready(provider, provider_cls, instance, seen=secret_names_seen)
        _python_require_instance_id(instance, instance_id)
        if managed and class_billing:
            controller.arm(
                max_runtime_seconds=getattr(args, "max_runtime", None),
                idle_timeout_seconds=getattr(args, "idle_timeout", None),
            )
        with _python_code(provider, python=True):
            ready_url = provider.wait_until_ready(instance_id, timeout=timeout)
        _python_require_instance_id(instance, instance_id)
        instance.endpoint_url = ready_url
        try:
            instance.status = InstanceStatus.READY
        except Exception:
            pass
        controller.reset_idle()
        if controller.stop_started:
            return _python_up_stop_exit(controller, instance_id, provider_key)
        checked = _python_snapshot_connection(
            provider, provider_cls, instance, seen=secret_names_seen
        )
        _python_require_instance_id(instance, instance_id)
        if not controller.release_for_handoff():
            return _python_up_stop_exit(controller, instance_id, provider_key)
        record = _python_ready_record(
            provisional,
            checked,
            in_use_by=None,
            vllm_overrides=vllm_overrides,
        )

        if not _python_commit_owned_record(
            state_file,
            instance_id,
            record,
            expected_owner=_current_owner,
            stop_started=lambda: bool(controller.stop_started),
            commit_owner=_commit_owner,
            publish_unless_stopped=controller.publish_unless_stopped,
        ):
            return _python_up_stop_exit(controller, instance_id, provider_key)
        print(f"[ready] instance_id    : {instance_id}")
        print(f"[ready] openai_base_url: {checked['openai_base_url']}")
        if checked.get("api_key"):
            print(f"[ready] api_key        : {checked['api_key']}")
        print(
            f"[ready] gpu_type       : {record['gpu_type']} "
            f"({_python_rate_label(record['hourly_cost_usd'])})"
        )
        terminate_cmd = f"commandinfer down {instance_id} --provider {shlex.quote(provider_key)}"
        print(f"[ready] terminate cmd  : {terminate_cmd}")
        return 0
    except (KeyboardInterrupt, SystemExit):
        if instance is not None and confirmed_id is not None:
            target_id = confirmed_id
            if managed and not trace.terminated_confirmed:
                try:
                    controller.terminate_now(target_id)
                except BaseException as term_exc:
                    if not trace.terminated_confirmed:
                        try:
                            print(
                                f"[up] ERROR: {_python_manual_guidance(target_id, provider_key)}",
                                file=sys.stderr,
                            )
                            print(
                                f"[up] ERROR: Python provider termination failed "
                                f"({type(term_exc).__name__}).",
                                file=sys.stderr,
                            )
                        except OSError:
                            pass
                    if isinstance(term_exc, (KeyboardInterrupt, SystemExit)):
                        raise term_exc
            elif not managed:
                controller.discard()
                if record_saved:
                    try:
                        _python_remove_owned_record(state_file, target_id, _current_owner)
                    except Exception:
                        pass
        elif instance is not None:
            controller.discard()
        raise
    except Exception as exc:
        failure: BaseException = exc
        if instance is not None and confirmed_id is not None:
            target_id = confirmed_id
            if managed and not trace.terminated_confirmed and not controller.discarded:
                try:
                    controller.terminate_now(target_id)
                except BaseException as term_exc:
                    failure = term_exc
            elif not managed:
                controller.discard()
                if record_saved:
                    try:
                        _python_remove_owned_record(state_file, target_id, _current_owner)
                    except Exception:
                        pass
        elif instance is not None:
            controller.discard()
        return _python_trace_failure("up", trace, failure, provider_key=provider_key)


def cmd_up(
    args: argparse.Namespace,
    provider_factory: Callable[..., Any] | None,
) -> int:
    from commandinfer.providers.base import ProviderError, apply_vllm_overrides, TerminationError
    from commandinfer.providers.registry import DEFAULT_PROVIDER_NAME

    requested_provider = getattr(args, "provider", None) or DEFAULT_PROVIDER_NAME
    handle = _args_provider_handle(args, requested_provider)
    provider_name = handle.key
    provider_key = handle.key
    is_python = handle.is_python
    is_command = handle.is_command
    is_user_defined = handle.is_user_defined
    state_file = Path(args.state_file)
    if is_python:
        # Fixed before the module is imported; built-in and command keep it as given.
        state_file = _absolute_state_path(state_file)
    if is_user_defined:
        state_reason = _state_writable_reason(state_file)
        if state_reason is not None:
            print(
                f"[up] ERROR: state file is not writable ({state_reason}); refusing to start.",
                file=sys.stderr,
            )
            return 2
    if is_python:
        provider_cls, load_error = _load_handle_class("up", handle, args=args)
        if load_error is not None:
            return load_error
    else:
        provider_cls = handle.entry
    config_ref = _default_model_config(provider_cls) if args.config is None else args.config
    if config_ref is None:
        print("[up] ERROR: No model config is available; pass --config.", file=sys.stderr)
        return 2
    vllm_overrides = _extract_vllm_overrides(args)
    try:
        cfg, config_source = config_module.load_model_config_with_source(config_ref)
        cfg = apply_vllm_overrides(cfg, vllm_overrides)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[up] ERROR: {exc}", file=sys.stderr)
        return 2
    _print_config_source("up", config_source)
    rejection = _reject_inference_key("up", _resolve_new_inference_key(args, cfg))
    if rejection is not None:
        return rejection
    hardware_cfg = cfg.get("hardware", {})
    runtime_cfg = cfg.get("runtime", {})

    gpu_type = args.gpu or str(hardware_cfg.get("recommended_gpu", "NVIDIA L40S"))
    timeout = (
        args.timeout
        if args.timeout is not None
        else int(runtime_cfg.get("startup_timeout_seconds", 240))
    )
    rate_error = _preflight_hourly_rates(
        "up",
        provider_cls,
        _candidate_gpu_types(gpu_type, hardware_cfg),
        str(getattr(args, "cloud_type", "SECURE") or "SECURE"),
        budget_usd=None,
    )
    if rate_error is not None:
        return rate_error

    provider, create_error = _python_create_provider(
        "up",
        provider_cls,
        args,
        "up",
        provider_factory,
        is_python=is_python,
        max_runtime_seconds=args.max_runtime,
        vllm_api_key=args.vllm_api_key,
        terminate_on_exit=False,
    )
    if create_error is not None:
        return create_error
    if not is_python:
        rejection = _reject_invalid_provider_capabilities("up", provider)
        if rejection is not None:
            return rejection
    # Every secret variable name declared during this command (design v20): a name
    # declared before the start stays stripped and recorded even if dropped later.
    python_secret_seen: dict[str, None] = dict.fromkeys(
        _python_selected_definition_secret_env(handle.entry)
    )
    if is_python:
        secret_check = _python_validate_before_start(
            provider, provider_cls, seen=python_secret_seen
        )
        if secret_check is not None:
            code, message = secret_check
            _python_print_validation_error("up", message)
            return code

    provision_kwargs: dict[str, Any] = {
        "gpu_type": gpu_type,
        "model_config": config_ref,
        "volume_id": getattr(args, "volume_id", None),
    }
    if vllm_overrides:
        provision_kwargs["vllm_overrides"] = vllm_overrides

    if is_python:
        return _cmd_up_python(
            args,
            provider,
            provider_cls,
            provider_key,
            state_file,
            gpu_type,
            timeout,
            vllm_overrides,
            provision_kwargs,
            python_secret_seen,
            python_target=_python_record_target(handle.entry),
        )

    if not is_python:
        _configure_command_provision_hooks(provider, state_file, provider_key, in_use_by=None)
    with _startup_guard_context(provider) as startup_guard:
        try:
            instance = provider.provision(**provision_kwargs)
        except _InstanceCollisionError as exc:
            if is_command:
                discard = getattr(provider, "discard_provisioned_instance", None)
                if callable(discard):
                    try:
                        discard(exc.instance_id)
                    except Exception:
                        pass
                print(
                    f"[up] ERROR: Instance '{exc.instance_id}' is already tracked for provider "
                    f"{exc.existing_provider!r}; refusing to overwrite or terminate it. Check the "
                    "tracked instance manually before removing its record.",
                    file=sys.stderr,
                )
                return 2
            raise
        except ProviderError as exc:
            if is_command:
                print(f"[up] ERROR: {exc}", file=sys.stderr)
                return 1
            raise
        rate_known = (
            bool(instance.metadata.get("hourly_rate_known", True))
            if isinstance(instance.metadata, Mapping)
            else True
        )
        rate_label = f"${instance.hourly_cost_usd:.2f}/hr" if rate_known else "unknown/hr"
        print(
            f"[up] Provisioned pod {instance.instance_id} "
            f"(gpu={instance.gpu_type}, rate={rate_label}). "
            f"Waiting up to {timeout}s for /v1/models..."
        )

        try:
            record = _build_instance_record(
                instance,
                provider_key,
                provider=provider,
                vllm_overrides=vllm_overrides,
            )
            _save_provisioned_record(state_file, instance.instance_id, record, provider_key)
        except _InstanceCollisionError as exc:
            if is_command:
                discard = getattr(provider, "discard_provisioned_instance", None)
                if callable(discard):
                    try:
                        discard(instance.instance_id)
                    except Exception:
                        pass
                print(
                    f"[up] ERROR: Instance '{instance.instance_id}' is already tracked for provider "
                    f"{exc.existing_provider!r}; refusing to overwrite or terminate it. Check the "
                    "tracked instance manually before removing its record.",
                    file=sys.stderr,
                )
                return 2
            try:
                provider.terminate(instance.instance_id)
            except Exception as term_exc:
                print(
                    f"[up] WARNING: Failed to terminate {instance.instance_id}: "
                    f"{_safe_exc_reason(term_exc)}",
                    file=sys.stderr,
                )
            print(
                f"[up] ERROR: Instance '{instance.instance_id}' is already tracked for provider "
                f"{exc.existing_provider!r}; refusing to overwrite with {provider_name!r}.",
                file=sys.stderr,
            )
            return 2
        except BaseException as record_exc:
            if is_command:
                print(
                    f"[up] Failed to record instance {instance.instance_id}; terminating and "
                    "confirming cleanup...",
                    file=sys.stderr,
                )
            else:
                print(
                    f"[up] Failed to record pod {instance.instance_id}; terminating pod to prevent "
                    "idle billing...",
                    file=sys.stderr,
                )
            cleanup_failed = False
            try:
                provider.terminate(instance.instance_id)
            except TerminationError as term_exc:
                if is_command:
                    _report_command_termination_failure("up", term_exc)
                    return 1
                cleanup_failed = True
                print(
                    f"[up] WARNING: Failed to terminate {instance.instance_id}: "
                    f"{_safe_exc_reason(term_exc)}",
                    file=sys.stderr,
                )
            except Exception as term_exc:
                if is_command:
                    _report_command_termination_failure("up", term_exc)
                    return 1
                cleanup_failed = True
                print(
                    f"[up] WARNING: Failed to terminate {instance.instance_id}: "
                    f"{_safe_exc_reason(term_exc)}",
                    file=sys.stderr,
                )
            if is_command:
                if not cleanup_failed:
                    try:
                        _remove_state_record(state_file, instance.instance_id)
                    except Exception:
                        pass
                print(f"[up] ERROR: {_safe_exc_reason(record_exc)}", file=sys.stderr)
                return 1
            raise

        if startup_guard is not None:
            finish_guard = getattr(provider, "finish_startup_interrupt_guard", None)
            if callable(finish_guard):
                finish_guard(instance.instance_id, startup_guard)

    try:
        ready_url = provider.wait_until_ready(instance.instance_id, timeout=timeout)
        instance.endpoint_url = ready_url
    except BaseException as wait_exc:
        print(
            f"[up] Startup aborted or failed; terminating pod {instance.instance_id} to prevent idle billing...",
            file=sys.stderr,
        )
        cleanup_failed = False
        try:
            provider.terminate(instance.instance_id)
        except TerminationError as term_exc:
            if is_command:
                _report_command_termination_failure("up", term_exc)
                return 1
            cleanup_failed = True
            print(
                f"[up] WARNING: Failed to terminate {instance.instance_id}: "
                f"{_safe_exc_reason(term_exc)}",
                file=sys.stderr,
            )
        except Exception as term_exc:
            if is_command:
                _report_command_termination_failure("up", term_exc)
                return 1
            cleanup_failed = True
            print(
                f"[up] WARNING: Failed to terminate {instance.instance_id}: "
                f"{_safe_exc_reason(term_exc)}",
                file=sys.stderr,
            )
        else:
            try:
                _remove_state_record(state_file, instance.instance_id)
            except Exception as remove_exc:
                if is_command:
                    print(
                        f"[up] WARNING: Failed to remove state record for terminated instance "
                        f"{instance.instance_id}: {_safe_exc_reason(remove_exc)}",
                        file=sys.stderr,
                    )
        if is_command and not cleanup_failed and not isinstance(wait_exc, KeyboardInterrupt):
            print(f"[up] ERROR: {_safe_exc_reason(wait_exc)}", file=sys.stderr)
            return 1
        raise

    if is_command:
        release = getattr(provider, "release_handed_off_instance", None)
        if callable(release):
            release(instance.instance_id)
    print(f"[ready] instance_id    : {instance.instance_id}")
    print(f"[ready] openai_base_url: {instance.openai_base_url}")
    if is_command:
        metadata = instance.metadata if isinstance(instance.metadata, Mapping) else {}
        api_key_env = metadata.get("api_key_env")
        if isinstance(api_key_env, str) and api_key_env:
            print(f"[ready] api_key_env    : {api_key_env}")
    elif instance.api_key:
        print(f"[ready] api_key        : {instance.api_key}")
    print(f"[ready] gpu_type       : {instance.gpu_type} ({rate_label})")
    terminate_cmd = f"commandinfer down {instance.instance_id}"
    if is_command:
        terminate_cmd = f"{terminate_cmd} --provider {provider_key}"
    print(f"[ready] terminate cmd  : {terminate_cmd}")
    return 0


def _record_provider_plans(
    target_ids: Sequence[str],
    state: Mapping[str, Mapping[str, Any]],
    args: argparse.Namespace,
    approvals: Mapping[str, _PythonApproval] | None = None,
    resolutions: _RecordResolutions | None = None,
) -> list[tuple[str, dict[str, Any], str, Any]]:
    from commandinfer.providers.registry import DEFAULT_PROVIDER_NAME

    fallback_provider = getattr(args, "provider", None) or DEFAULT_PROVIDER_NAME
    binding = getattr(args, "provider_binding", None)
    plans: list[tuple[str, dict[str, Any], str, Any]] = []
    for pod_id in target_ids:
        record = _child_record(state.get(pod_id, {}), pod_id)
        if pod_id in state:
            raw = record.get("provider")
            if approvals is not None and isinstance(raw, str) and raw in approvals:
                approval = approvals[raw]
                plans.append(
                    (
                        pod_id,
                        record,
                        approval.ref.record_key,
                        approval.ref,
                    )
                )
                continue
            provider_name = _record_provider_name(record)
        elif isinstance(binding, _PythonApproval) and fallback_provider == binding.ref.record_key:
            plans.append(
                (
                    pod_id,
                    record,
                    binding.ref.record_key,
                    binding.ref,
                )
            )
            continue
        else:
            provider_name = fallback_provider
        if pod_id in state:
            provider_name, provider_cls = _resolve_record_provider(provider_name, resolutions)
        else:
            provider_name, provider_cls = _args_provider_resolution(
                args, provider_name, resolutions
            )
        plans.append((pod_id, record, provider_name, provider_cls))
    return plans


def cmd_status(
    args: argparse.Namespace,
    provider_factory: Callable[..., Any] | None,
) -> int:
    from commandinfer.providers.base import ProviderConfigError, ProviderError
    from commandinfer.providers.registry import UnknownProviderError

    # Read once before any provider code runs; nothing is written later.
    state_file = Path(args.state_file)
    # The command's resolutions of providers, kept from the first check to the planning.
    record_resolutions: _RecordResolutions = _initial_record_resolutions(args)
    if (
        isinstance(args.instance_id, str)
        and args.instance_id == ""
        and _args_provider_is_python(args, record_resolutions)
    ):
        print(
            "[status] ERROR: instance_id must be non-empty for Python providers.",
            file=sys.stderr,
        )
        return 2
    try:
        state = load_state(state_file, allow_unlocked_read=True)
    except (StateFileError, TimeoutError, OSError) as exc:
        print(f"[status] ERROR: {_state_error_message(exc)}", file=sys.stderr)
        return 2
    if (
        isinstance(args.instance_id, str)
        and args.instance_id == ""
        and getattr(args, "provider_explicit", None) is None
        and _state_has_python_record(state, record_resolutions)
    ):
        print(
            "[status] ERROR: instance_id must be non-empty for Python providers.",
            file=sys.stderr,
        )
        return 2

    target_ids: list[str]
    if args.instance_id:
        target_ids = [args.instance_id]
    else:
        target_ids = sorted(state.keys())

    if not target_ids:
        print("No tracked instances found.")
        return 0

    approvals: dict[str, _PythonApproval] = {}
    approval_errors = _approve_script_targets(
        target_ids, state, args, approvals, record_resolutions
    )
    if approval_errors:
        for message in approval_errors:
            print(f"[status] ERROR: {message}", file=sys.stderr)
        return 2
    try:
        plans = _record_provider_plans(target_ids, state, args, approvals, record_resolutions)
    except (ProviderConfigError, UnknownProviderError) as exc:
        print(
            f"[status] ERROR: {exc} Restore the provider definition or remove the tracked "
            "record manually.",
            file=sys.stderr,
        )
        return 2
    python_classes, python_instances, provider_error = _prepare_python_providers(
        "status",
        plans,
        args,
        provider_factory,
        approvals,
        record_resolutions,
    )
    if provider_error is not None:
        return provider_error
    providers: dict[str, Any] = dict(python_instances)
    python_record_secret_names = _python_records_secret_env_names(plans, python_classes)
    for pod_id, rec, provider_name, provider_cls_entry in plans:
        provider_cls = python_classes.get(provider_name, provider_cls_entry)
        provider = providers.get(provider_name)
        if provider is None:
            provider = _create_provider(
                provider_cls,
                args,
                "status",
                provider_factory,
                max_runtime_seconds=None,
                vllm_api_key=None,
                terminate_on_exit=False,
            )
            _strip_python_record_secrets(provider, provider_cls, python_record_secret_names)
            providers[provider_name] = provider
        command_record = _provider_is_command(provider_cls) or _provider_is_command(provider_name)
        python_record = _entry_is_python(provider_cls_entry) or _provider_is_python(provider_cls)
        if command_record or python_record:
            if rec.get("hourly_cost_usd") is None:
                cost_str = "unknown"
            else:
                est_cost = _estimate_record_cost_usd(rec)
                cost_str = f"${est_cost:.4f}" if est_cost is not None else "unknown"
        else:
            try:
                cost_usd = provider.get_cost_estimate(pod_id)
                cost_str = f"${cost_usd:.4f}"
            except Exception as exc:
                cost_str = f"unavailable ({exc})"

        gpu = rec.get("gpu_type", "unknown")
        try:
            url = _endpoint_for_record(provider, provider_cls, rec, python=python_record)
        except ProviderError:
            url = str(rec.get("openai_base_url") or rec.get("endpoint_url") or "")
        except Exception:
            if not python_record:
                raise
            url = str(rec.get("openai_base_url") or rec.get("endpoint_url") or "")
        if python_record:
            from commandinfer.providers.base import (
                PythonProviderValidationError,
                python_error_text,
            )

            try:
                _python_check_capabilities(provider, provider_cls)
            except PythonProviderValidationError as exc:
                print(f"[status] ERROR: {python_error_text(exc)}", file=sys.stderr)
                return 2
        in_use_suffix = ""
        if _record_in_use(rec):
            in_use_suffix = (
                f" | in_use=yes (by {rec.get('in_use_by')}, pid {rec.get('in_use_pid')})"
            )
        incomplete_suffix = ""
        if (command_record or python_record) and _command_record_connection_error(
            rec, record_resolutions
        ) is not None:
            incomplete_suffix = " | provisioning=incomplete"
        print(
            f"- {pod_id} | gpu={gpu} | est_cost={cost_str} | url={url}"
            f"{in_use_suffix}{incomplete_suffix}"
        )

    return 0


def cmd_down(
    args: argparse.Namespace,
    provider_factory: Callable[..., Any] | None,
) -> int:
    from commandinfer.providers.base import ProviderConfigError, ProviderError
    from commandinfer.providers.registry import UnknownProviderError

    # As given (a relative path follows a renamed working directory, as before); fixed
    # below only when a Python provider's code is about to run.
    state_file = Path(args.state_file)
    # The command's resolutions of providers, kept from the first check to the planning.
    record_resolutions: _RecordResolutions = _initial_record_resolutions(args)
    if (
        isinstance(args.instance_id, str)
        and args.instance_id == ""
        and _args_provider_is_python(args, record_resolutions)
    ):
        print(
            "[down] ERROR: instance_id must be non-empty for Python providers.",
            file=sys.stderr,
        )
        return 2
    try:
        state = load_state(state_file)
    except (StateFileError, TimeoutError, OSError) as exc:
        print(f"[down] ERROR: {_state_error_message(exc)}", file=sys.stderr)
        return 2
    if (
        isinstance(args.instance_id, str)
        and args.instance_id == ""
        and getattr(args, "provider_explicit", None) is None
        and _state_has_python_record(state, record_resolutions)
    ):
        print(
            "[down] ERROR: instance_id must be non-empty for Python providers.",
            file=sys.stderr,
        )
        return 2

    if args.all:
        usable, excluded = _partition_in_use(state)
        _print_skipped_in_use("down", excluded)
        target_ids = sorted(usable.keys())
        if not target_ids:
            print("No tracked instances to terminate.")
            return 0
    elif args.instance_id:
        target_ids = [args.instance_id]
    else:
        if not state:
            print(
                "Specify an instance_id or pass --all when multiple (or zero) instances are tracked.",
                file=sys.stderr,
            )
            return 2
        usable, excluded = _partition_in_use(state)
        _print_skipped_in_use("down", excluded)
        if not usable:
            print("No tracked instances to terminate.")
            return 0
        if len(usable) != 1:
            print(
                "Specify an instance_id or pass --all when multiple (or zero) instances are tracked.",
                file=sys.stderr,
            )
            return 2
        target_ids = sorted(usable.keys())

    approvals: dict[str, _PythonApproval] = {}
    approval_errors = _approve_script_targets(
        target_ids, state, args, approvals, record_resolutions
    )
    if approval_errors:
        for message in approval_errors:
            print(f"[down] ERROR: {message}", file=sys.stderr)
        return 2
    try:
        plans = _record_provider_plans(target_ids, state, args, approvals, record_resolutions)
    except (ProviderConfigError, UnknownProviderError) as exc:
        print(
            f"[down] ERROR: {exc} Restore the provider definition or remove the tracked "
            "record manually.",
            file=sys.stderr,
        )
        return 2
    if any(_entry_is_python(entry) for _pod_id, _record, _name, entry in plans):
        # The targets are planned; a Python provider's module is imported next and its
        # code may change the working directory, so every later removal uses this path.
        state_file = _absolute_state_path(state_file)
    python_classes, python_instances, provider_error = _prepare_python_providers(
        "down",
        plans,
        args,
        provider_factory,
        approvals,
        record_resolutions,
    )
    if provider_error is not None:
        return provider_error
    providers: dict[str, Any] = dict(python_instances)
    python_record_secret_names = _python_records_secret_env_names(plans, python_classes)
    record_existed = {pod_id: pod_id in state for pod_id in target_ids}
    terminated_ids: list[str] = []
    failed_ids: list[str] = []
    record_cleanup_failed_ids: list[str] = []
    for pod_id, _rec, provider_name, provider_cls_entry in plans:
        provider_cls = python_classes.get(provider_name, provider_cls_entry)
        is_python_provider = _entry_is_python(provider_cls_entry) or _provider_is_python(
            provider_cls
        )
        provider = providers.get(provider_name)
        if provider is None:
            try:
                provider = _create_provider(
                    provider_cls,
                    args,
                    "down",
                    provider_factory,
                    max_runtime_seconds=None,
                    vllm_api_key=None,
                    terminate_on_exit=False,
                )
            except Exception as create_exc:
                print(
                    f"[down] ERROR: could not create provider for {pod_id}: "
                    f"{_safe_exc_reason(create_exc)}",
                    file=sys.stderr,
                )
                failed_ids.append(pod_id)
                continue
            _strip_python_record_secrets(provider, provider_cls, python_record_secret_names)
            providers[provider_name] = provider
        if is_python_provider and _provider_is_unmanaged(provider, provider_cls):
            pass
        else:
            try:
                with _python_code(provider, python=is_python_provider):
                    provider.terminate(pod_id)
            except KeyboardInterrupt:
                if is_python_provider:
                    raise
                if _provider_is_command(provider_cls) or _provider_is_command(provider_name):
                    return 130
                raise
            except ProviderConfigError as exc:
                if is_python_provider:
                    print(
                        f"[down] ERROR: Failed to terminate pod {pod_id}: Python provider "
                        f"failed ({type(exc).__name__}).",
                        file=sys.stderr,
                    )
                    print(
                        f"[down] ERROR: {_python_manual_guidance(pod_id, provider_name)}",
                        file=sys.stderr,
                    )
                else:
                    print(
                        f"[down] ERROR: Failed to terminate pod {pod_id}: {_safe_exc_reason(exc)}",
                        file=sys.stderr,
                    )
                failed_ids.append(pod_id)
                continue
            except ProviderError as exc:
                if is_python_provider:
                    print(
                        f"[down] ERROR: Failed to terminate pod {pod_id}: Python provider "
                        f"failed ({type(exc).__name__}).",
                        file=sys.stderr,
                    )
                    print(
                        f"[down] ERROR: {_python_manual_guidance(pod_id, provider_name)}",
                        file=sys.stderr,
                    )
                else:
                    print(f"[down] ERROR: Failed to terminate pod {pod_id}: {exc}", file=sys.stderr)
                failed_ids.append(pod_id)
                continue
            except Exception as exc:
                if is_python_provider:
                    print(
                        f"[down] ERROR: Failed to terminate pod {pod_id}: Python provider "
                        f"failed ({type(exc).__name__}).",
                        file=sys.stderr,
                    )
                    print(
                        f"[down] ERROR: {_python_manual_guidance(pod_id, provider_name)}",
                        file=sys.stderr,
                    )
                else:
                    print(
                        f"[down] ERROR: Failed to terminate pod {pod_id}: {_safe_exc_reason(exc)}",
                        file=sys.stderr,
                    )
                failed_ids.append(pod_id)
                continue
        removal = "removed"
        try:
            if is_python_provider:
                # Remove only the record approved above; a record that another command saved
                # under the same ID while this stop ran (or that did not exist at approval)
                # is left in place.
                removal = _python_remove_owned_record(
                    state_file,
                    pod_id,
                    _rec if record_existed.get(pod_id) else None,
                )
            else:
                removal = _remove_state_record(state_file, pod_id)
        except (StateFileError, TimeoutError, OSError) as remove_exc:
            print(
                f"[down] ERROR: Terminated pod {pod_id} but failed to remove its state record: "
                f"{_state_error_message(remove_exc)}",
                file=sys.stderr,
            )
            record_cleanup_failed_ids.append(pod_id)
            continue
        except Exception as remove_exc:
            print(
                f"[down] ERROR: Terminated pod {pod_id} but failed to remove its state record: "
                f"{_safe_exc_reason(remove_exc)}",
                file=sys.stderr,
            )
            record_cleanup_failed_ids.append(pod_id)
            continue
        terminated_ids.append(pod_id)
        print(f"[down] Terminated pod {pod_id}")
        if removal == "kept":
            print(
                f"[down] WARNING: Terminated pod {pod_id}, but its tracked record now belongs "
                "to another command (it was replaced while stopping); the record was left in "
                "place. Check it before removing it.",
                file=sys.stderr,
            )

    if failed_ids or record_cleanup_failed_ids:
        print(
            f"[down] Terminated instance(s): {', '.join(terminated_ids) or '(none)'}",
            file=sys.stderr,
        )
        print(
            f"[down] Failed to terminate instance(s): {', '.join(failed_ids) or '(none)'}",
            file=sys.stderr,
        )
        print(
            "[down] Terminated but could not remove state record for instance(s): "
            f"{', '.join(record_cleanup_failed_ids) or '(none)'}",
            file=sys.stderr,
        )
        return 1
    return 0


def _cmd_config_list() -> int:
    errors: list[str] = []
    for entry in config_module.list_model_config_entries():
        override = "yes" if entry.overrides_bundled else "no"
        print(
            f"{entry.name} | source={entry.kind} | "
            f"path={config_module.display_path(entry.path)} | override={override}"
        )
        try:
            config_module.load_model_config_entry(entry)
        except (FileNotFoundError, ValueError) as exc:
            errors.append(str(exc))
    try:
        config_module.load_rate_overrides()
    except (FileNotFoundError, ValueError) as exc:
        errors.append(str(exc))
    for message in errors:
        print(f"[config] ERROR: {message}", file=sys.stderr)
    return 2 if errors else 0


def _cmd_config_show(name: str) -> int:
    import yaml

    try:
        cfg, source = config_module.load_model_config_with_source(name)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[config] ERROR: {exc}", file=sys.stderr)
        return 2
    override = "yes" if source.overrides_bundled else "no"
    print(
        f"source={source.kind} path={config_module.display_path(source.path)} override={override}"
    )
    redacted = config_module.redact_config_for_display(cfg)
    print(yaml.safe_dump(redacted, sort_keys=False, allow_unicode=True).rstrip())
    return 0


def cmd_config(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="commandinfer config",
        description="Show model configuration sources and normalized content.",
    )
    subparsers = parser.add_subparsers(dest="config_command", required=True)
    subparsers.add_parser(
        "list", help="List bundled and user model configs with their effective source."
    )
    show_parser = subparsers.add_parser(
        "show", help="Show a model config's source and normalized content."
    )
    show_parser.add_argument("name", help="Model config name or YAML path.")
    args = parser.parse_args(list(argv))
    if args.config_command == "list":
        return _cmd_config_list()
    return _cmd_config_show(args.name)


def _redact_command_argv(argv: Sequence[str]) -> list[str]:
    from commandinfer.config import _is_secret_key

    redacted: list[str] = []
    mask_next = False
    for item in argv:
        if mask_next:
            redacted.append("***")
            mask_next = False
            continue
        if item.startswith("-"):
            flag, separator, _value = item.partition("=")
            flag_name = flag.lstrip("-")
            if _is_secret_key(flag_name):
                if separator:
                    redacted.append(f"{flag}=***")
                else:
                    redacted.append(item)
                    mask_next = True
                continue
        if "=" in item and not item.startswith("-"):
            key, separator, _value = item.partition("=")
            if separator and _is_secret_key(key):
                redacted.append(f"{key}=***")
                continue
        redacted.append(item)
    return redacted


def _print_python_provider_check(
    definition_name: str,
    provider_cls: Any,
    class_name: str,
) -> None:
    print(f"definition={definition_name} kind=python class={class_name} valid=yes")
    print(f"name={getattr(provider_cls, 'name', '')}")


def _cmd_provider_check(name: str, *, dry_run: bool) -> int:
    from commandinfer.providers.base import ProviderConfigError
    from commandinfer.providers.command import (
        load_command_definition,
        parse_command_definition,
        render_instance_argv,
        render_provision_argv,
    )
    from commandinfer.providers.loader import (
        PYTHON_PROVIDER_KIND,
        PythonProviderRef,
        definition_kind,
        load_python_provider,
        parse_python_definition,
        parse_python_spec,
        python_file_identity,
        read_definition_yaml,
    )
    from commandinfer.providers.registry import COMMAND_PROVIDER_PREFIX

    def _load_checked(ref: PythonProviderRef) -> Any:
        # Take the file identity right after resolving and hand it to the loader, so the
        # file that is executed is the one that was resolved (same as exec/bench).
        identity = python_file_identity(ref.path)
        if identity is None:
            raise ProviderConfigError(
                f"Python provider {ref.record_key}: file could not be identified; refusing to load."
            )
        return load_python_provider(ref, expected_identity=identity)

    raw_name = name.strip()
    command_data: Mapping[str, Any] | None = None
    if raw_name.startswith(COMMAND_PROVIDER_PREFIX):
        raw_name = raw_name[len(COMMAND_PROVIDER_PREFIX) :]
    else:
        try:
            python_ref = parse_python_spec(raw_name)
        except (ValueError, OSError) as exc:
            print(f"[provider] ERROR: {exc}", file=sys.stderr)
            return 2
        if python_ref is not None:
            try:
                provider_cls = _load_checked(python_ref)
            except (ValueError, OSError) as exc:
                print(f"[provider] ERROR: {exc}", file=sys.stderr)
                return 2
            _print_python_provider_check(
                python_ref.record_key,
                provider_cls,
                python_ref.class_name,
            )
            return 0
        try:
            data, yaml_path = read_definition_yaml(raw_name)
        except (FileNotFoundError, ValueError, OSError) as exc:
            print(f"[provider] ERROR: {exc}", file=sys.stderr)
            return 2
        if definition_kind(data) == PYTHON_PROVIDER_KIND:
            try:
                definition = parse_python_definition(
                    raw_name,
                    data,
                    yaml_dir=yaml_path.parent,
                )
                python_ref = PythonProviderRef(
                    spec=raw_name,
                    record_key=definition.name,
                    path=definition.path,
                    class_name=definition.class_name,
                    origin="yaml",
                )
                provider_cls = _load_checked(python_ref)
            except (ValueError, OSError) as exc:
                print(f"[provider] ERROR: {exc}", file=sys.stderr)
                return 2
            _print_python_provider_check(
                definition.name,
                provider_cls,
                definition.class_name,
            )
            return 0
        # The command definition is validated from the mapping already read, so the
        # selected YAML is opened once (as on main).
        command_data = data
    try:
        if command_data is not None:
            definition = parse_command_definition(raw_name, command_data)
        else:
            definition = load_command_definition(raw_name)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[provider] ERROR: {exc}", file=sys.stderr)
        return 2
    if definition is None:
        print(f"[provider] ERROR: Provider definition '{raw_name}' was not found.", file=sys.stderr)
        return 2
    if not dry_run:
        rate_text = (
            f"{definition.hourly_cost_usd:g}" if definition.hourly_cost_usd is not None else "unset"
        )
        print(f"definition={definition.name} kind=command valid=yes")
        print(
            f"timeouts: provision={definition.timeout_seconds['provision']:g}s "
            f"status={definition.timeout_seconds['status']:g}s "
            f"terminate={definition.timeout_seconds['terminate']:g}s"
        )
        print(f"hourly_cost_usd={rate_text}")
        if definition.api_key_env:
            print(f"api_key_env={', '.join(definition.api_key_env)}")
        if definition.secret_env:
            print(f"secret_env={', '.join(definition.secret_env)}")
        return 0
    sample_vllm_args = json.dumps(
        ["--model", "Qwen/Qwen3.8-27B-FP8", "--host", "0.0.0.0", "--port", "8000"],
        separators=(",", ":"),
    )
    provision_argv = render_provision_argv(
        definition,
        gpu_type="NVIDIA L40S",
        model_id="Qwen/Qwen3.8-27B-FP8",
        served_model_name="qwen3.8-27b",
        max_runtime_seconds="3600",
        vllm_args_json=sample_vllm_args,
    )
    status_argv = render_instance_argv(definition, "status", instance_id="example-instance-id")
    terminate_argv = render_instance_argv(
        definition, "terminate", instance_id="example-instance-id"
    )
    print(f"provision: {shlex.join(_redact_command_argv(provision_argv))}")
    print(f"status: {shlex.join(_redact_command_argv(status_argv))}")
    print(f"terminate: {shlex.join(_redact_command_argv(terminate_argv))}")
    for key in definition.env:
        print(f"env: {key}=***")
    return 0


def cmd_provider(argv: Sequence[str]) -> int:
    _reset_python_provider_cache()
    parser = argparse.ArgumentParser(
        prog="commandinfer provider",
        description="Inspect command and Python provider definitions.",
    )
    subparsers = parser.add_subparsers(dest="provider_command", required=True)
    check_parser = subparsers.add_parser("check", help="Validate a command provider definition.")
    check_parser.add_argument("name", help="Provider definition name.")
    check_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show the substituted commands without executing them.",
    )
    args = parser.parse_args(list(argv))
    if args.provider_command == "check":
        return _cmd_provider_check(args.name, dry_run=args.dry_run)
    parser.error(f"Unknown provider command: {args.provider_command}")
    return 2


def _validate_bench_prefix(prefix: Sequence[str]) -> None:
    if not prefix:
        return
    parser = argparse.ArgumentParser(
        prog="commandinfer",
        description="CommandInfer CLI for on-demand cloud GPU inference pods.",
    )
    parser.add_argument(
        "--state-file",
        default=str(DEFAULT_STATE_FILE),
        help=f"Path to local tracked instances state file (default: {DEFAULT_STATE_FILE}).",
    )
    _args, unknown = parser.parse_known_args(list(prefix))
    if unknown:
        parser.error(f"unrecognized arguments: {' '.join(unknown)}")


def cmd_bench(args: argparse.Namespace) -> int:
    _reset_python_provider_cache()
    try:
        bench_mod = importlib.import_module("commandinfer.benchmarks.eval_throughput")
    except ModuleNotFoundError:
        print(
            "Benchmark module 'commandinfer.benchmarks.eval_throughput' could not be imported.",
            file=sys.stderr,
        )
        return 1

    runner = getattr(bench_mod, "main", None)
    if not callable(runner):
        print(
            "commandinfer.benchmarks.eval_throughput does not expose a callable main(argv).",
            file=sys.stderr,
        )
        return 1
    return int(runner(args.bench_args))


def _add_provider_arguments(
    provider_cls: Any, parser: argparse.ArgumentParser, subcommand: str
) -> None:
    if _entry_is_python(provider_cls):
        return
    adder = getattr(provider_cls, "add_cli_arguments", None)
    if callable(adder):
        adder(parser, subcommand)


def build_parser(
    provider_name: str | None = None,
    *,
    provider_default: Any = _UNSET,
    provider_entry: Any = _UNSET,
) -> argparse.ArgumentParser:
    from commandinfer import batch
    from commandinfer.providers.registry import DEFAULT_PROVIDER_NAME, available_providers

    if provider_name is None:
        provider_name = DEFAULT_PROVIDER_NAME
    if provider_entry is _UNSET:
        provider_key, provider_cls = _resolve_provider(provider_name)
    else:
        provider_key, provider_cls = provider_name, provider_entry
    default_provider_value = provider_key if provider_default is _UNSET else provider_default
    parser = argparse.ArgumentParser(
        prog="commandinfer",
        description="CommandInfer CLI for on-demand cloud GPU inference pods.",
    )
    parser.add_argument(
        "--state-file",
        default=str(DEFAULT_STATE_FILE),
        help=f"Path to local tracked instances state file (default: {DEFAULT_STATE_FILE}).",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)
    provider_help = (
        f"Compute provider name (default: {DEFAULT_PROVIDER_NAME}; "
        f"available: {', '.join(available_providers())})."
    )

    up_parser = subparsers.add_parser(
        "up", help="Provision a GPU pod and wait until /v1/models is ready."
    )
    up_parser.add_argument("--provider", default=default_provider_value, help=provider_help)
    _add_provider_arguments(provider_cls, up_parser, "up")
    up_parser.add_argument(
        "--config",
        default=None,
        help="Model config name or YAML path (default: provider default; runpod: qwen3.8-27b).",
    )
    up_parser.add_argument(
        "--gpu",
        default=None,
        help="GPU type override (default: hardware.recommended_gpu from config).",
    )
    up_parser.add_argument(
        "--timeout",
        type=int,
        default=None,
        help="Health check timeout in seconds (default: runtime.startup_timeout_seconds).",
    )
    up_parser.add_argument(
        "--max-runtime",
        "--max-runtime-seconds",
        dest="max_runtime",
        type=int,
        default=3600,
        help="Container-side MAX_RUNTIME_SECONDS watchdog in seconds (default: 3600; use e.g. 5400 for long batches).",
    )
    up_parser.add_argument(
        "--vllm-api-key",
        default=None,
        help="Explicit Bearer API key for vLLM (auto-generated if omitted).",
    )
    up_parser.add_argument(
        "--max-model-len",
        type=_positive_int,
        default=None,
        help="Override vllm.max_model_len from the model config (e.g. 131072).",
    )
    up_parser.add_argument(
        "--max-num-seqs",
        type=_positive_int,
        default=None,
        help="Override vllm.max_num_seqs from the model config (e.g. 32).",
    )

    exec_parser = subparsers.add_parser(
        "exec",
        help="Provision (or reuse) a pod, inject COMMANDINFER_* env vars, run a command, and terminate.",
    )
    exec_parser.add_argument("--provider", default=default_provider_value, help=provider_help)
    _add_provider_arguments(provider_cls, exec_parser, "exec")
    exec_parser.add_argument(
        "--config",
        default=None,
        help="Model config name or YAML path (default: provider default; runpod: qwen3.8-27b).",
    )
    exec_parser.add_argument(
        "--gpu",
        default=None,
        help="GPU type override (default: hardware.recommended_gpu from config).",
    )
    exec_parser.add_argument(
        "--timeout",
        type=int,
        default=None,
        help="Health check timeout in seconds (default: runtime.startup_timeout_seconds).",
    )
    exec_parser.add_argument(
        "--max-runtime",
        "--max-runtime-seconds",
        dest="max_runtime",
        type=int,
        default=3600,
        help="Dead-man's switch MAX_RUNTIME_SECONDS in seconds (default: 3600; use e.g. 5400 for long batches).",
    )
    exec_parser.add_argument(
        "--idle-timeout",
        type=int,
        default=None,
        help="Optional idle timeout in seconds before automatic termination.",
    )
    exec_parser.add_argument(
        "--vllm-api-key",
        default=None,
        help="Explicit Bearer API key for vLLM (auto-generated if omitted).",
    )
    exec_parser.add_argument(
        "--max-model-len",
        type=_positive_int,
        default=None,
        help="Override vllm.max_model_len from the model config (e.g. 131072).",
    )
    exec_parser.add_argument(
        "--max-num-seqs",
        type=_positive_int,
        default=None,
        help="Override vllm.max_num_seqs from the model config (e.g. 32).",
    )
    reuse_group = exec_parser.add_mutually_exclusive_group()
    reuse_group.add_argument(
        "--reuse",
        action="store_true",
        help="Reuse the single tracked instance in the state file without terminating on exit.",
    )
    reuse_group.add_argument(
        "--instance-id",
        default=None,
        help="Reuse a specific tracked instance ID from the state file without terminating on exit.",
    )
    exec_parser.add_argument(
        "--context-reserve",
        type=int,
        default=DEFAULT_CONTEXT_RESERVE,
        help=f"Tokens reserved for output/safety when computing COMMANDINFER_CONTEXT_BUDGET (default: {DEFAULT_CONTEXT_RESERVE}).",
    )
    exec_parser.add_argument(
        "exec_cmd",
        nargs=argparse.REMAINDER,
        help="Command and arguments to run (preceded by --).",
    )

    batch_parser = subparsers.add_parser(
        "batch",
        help="Run a fixed-concurrency worker pool of JSONL tasks with budget/circuit-breaker guards.",
    )
    batch_parser.add_argument("--provider", default=default_provider_value, help=provider_help)
    _add_provider_arguments(provider_cls, batch_parser, "batch")
    batch_parser.add_argument(
        "--tasks",
        required=True,
        help="Path to JSONL task manifest (each line: {id, cmd, cwd?, env?, timeout_s?, mode?}).",
    )
    batch_parser.add_argument(
        "--concurrency",
        type=_positive_int,
        default=None,
        help=(
            "Maximum number of concurrent worker slots "
            "(default: provider default; runpod: 16, endpoint: 4)."
        ),
    )
    batch_parser.add_argument(
        "--docker-concurrency",
        type=_positive_int,
        default=None,
        help=(
            "Optional concurrency cap for Docker-mode tasks (accounts for macOS Docker Desktop "
            "CPU/RAM limits independently of --concurrency)."
        ),
    )
    batch_parser.add_argument(
        "--isolate-network",
        action="store_true",
        help=(
            "Enforce kernel-level outbound network isolation for Docker tasks via a batch-scoped "
            "--internal Docker network and single-endpoint vLLM reverse-proxy sidecar."
        ),
    )
    batch_parser.add_argument(
        "--proxy-image",
        default=DEFAULT_PROXY_IMAGE,
        help=f"Docker image for the vLLM reverse-proxy sidecar (default: {DEFAULT_PROXY_IMAGE}).",
    )
    batch_parser.add_argument(
        "--allow-local-upstream",
        action="store_true",
        help="Allow http://host.docker.internal / loopback upstream in the isolated proxy (local E2E tests only).",
    )
    batch_parser.add_argument(
        "--task-timeout",
        type=_positive_float,
        default=2400.0,
        help="Default per-task timeout in seconds (default: 2400).",
    )
    batch_parser.add_argument(
        "--drain-timeout",
        type=_positive_float,
        default=None,
        help="Max seconds to wait for active tasks after budget/circuit-breaker stop (default: --task-timeout).",
    )
    batch_parser.add_argument(
        "--max-budget-usd",
        type=_positive_float,
        default=None,
        help="Stop dispatching new tasks when estimated USD cost reaches this limit (also caps MAX_RUNTIME_SECONDS).",
    )
    batch_parser.add_argument(
        "--max-consecutive-errors",
        type=_non_negative_int,
        default=5,
        help="Circuit breaker threshold for consecutive task failures or /v1/models failures (0 disables; default: 5).",
    )
    batch_parser.add_argument(
        "--output-dir",
        default="./batch_out",
        help="Directory for results.jsonl, summary.json, metrics_*.txt, and logs/ (default: ./batch_out).",
    )
    batch_parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Skip tasks already finished in <output-dir>/results.jsonl (the last record of each task "
            "decides). What counts as finished is set by --resume-mode: 'success' (default) skips "
            "only exit_code == 0, so tasks that exited non-zero are run again."
        ),
    )
    batch_parser.add_argument(
        "--resume-mode",
        choices=batch.RESUME_MODES,
        default=None,
        help=(
            "With --resume: 'success' (default) skips only exit_code == 0; 'completed' also skips "
            "status=failed records whose exit code means the task's own command ran to its end "
            "(default allow-list: 1, e.g. CommandAgent's iteration budget). aborted, timeout, "
            "spawn_error and failed with any other exit code (docker 125-127, OOM 137, runner 2, "
            "container timeout 124, 130/143) are always run again. Requires --resume."
        ),
    )
    batch_parser.add_argument(
        "--resume-completed-exit-codes",
        default=None,
        metavar="CODES",
        help=(
            "Comma-separated exit codes skipped by --resume-mode completed for status=failed "
            "records (default: 1). Requires --resume --resume-mode completed."
        ),
    )
    batch_parser.add_argument(
        "--progress-interval",
        type=_positive_float,
        default=10.0,
        help="Progress report interval in seconds on stderr (default: 10).",
    )
    batch_parser.add_argument(
        "--config",
        default=None,
        help="Model config name or YAML path (default: provider default; runpod: qwen3.8-27b).",
    )
    batch_parser.add_argument(
        "--gpu",
        default=None,
        help="GPU type override (default: hardware.recommended_gpu from config).",
    )
    batch_parser.add_argument(
        "--timeout",
        type=_positive_int,
        default=None,
        help="Health check timeout in seconds (default: runtime.startup_timeout_seconds).",
    )
    batch_parser.add_argument(
        "--max-runtime",
        "--max-runtime-seconds",
        dest="max_runtime",
        type=_positive_int,
        default=3600,
        help="Dead-man's switch MAX_RUNTIME_SECONDS in seconds (default: 3600; auto-capped by --max-budget-usd).",
    )
    batch_parser.add_argument(
        "--idle-timeout",
        type=_positive_int,
        default=None,
        help="Optional idle timeout in seconds before automatic termination.",
    )
    batch_parser.add_argument(
        "--vllm-api-key",
        default=None,
        help="Explicit Bearer API key for vLLM (auto-generated if omitted).",
    )
    batch_parser.add_argument(
        "--max-model-len",
        type=_positive_int,
        default=None,
        help="Override vllm.max_model_len from the model config (e.g. 131072).",
    )
    batch_parser.add_argument(
        "--max-num-seqs",
        type=_positive_int,
        default=None,
        help="Override vllm.max_num_seqs from the model config (e.g. 32).",
    )
    batch_reuse_group = batch_parser.add_mutually_exclusive_group()
    batch_reuse_group.add_argument(
        "--reuse",
        action="store_true",
        help="Reuse the single tracked instance in the state file without terminating on exit.",
    )
    batch_reuse_group.add_argument(
        "--instance-id",
        default=None,
        help="Reuse a specific tracked instance ID from the state file without terminating on exit.",
    )
    batch_parser.add_argument(
        "--context-reserve",
        type=int,
        default=DEFAULT_CONTEXT_RESERVE,
        help=f"Tokens reserved for output/safety when computing COMMANDINFER_CONTEXT_BUDGET (default: {DEFAULT_CONTEXT_RESERVE}).",
    )

    status_parser = subparsers.add_parser(
        "status", help="Show tracked instances and estimated cumulative USD cost."
    )
    status_parser.add_argument("--provider", default=default_provider_value, help=provider_help)
    _add_provider_arguments(provider_cls, status_parser, "status")
    status_parser.add_argument(
        "instance_id",
        nargs="?",
        default=None,
        help="Optional specific pod ID (defaults to all tracked instances).",
    )

    down_parser = subparsers.add_parser(
        "down", help="Permanently terminate a pod (never stops/pauses)."
    )
    down_parser.add_argument("--provider", default=default_provider_value, help=provider_help)
    _add_provider_arguments(provider_cls, down_parser, "down")
    down_parser.add_argument(
        "instance_id",
        nargs="?",
        default=None,
        help="Pod ID to terminate (optional if exactly one instance is tracked).",
    )
    down_parser.add_argument(
        "--all",
        action="store_true",
        help="Terminate all tracked instances in the state file.",
    )

    bench_parser = subparsers.add_parser(
        "bench",
        add_help=False,
        help="Run the multi-concurrency throughput benchmark (commandinfer.benchmarks.eval_throughput).",
    )
    bench_parser.add_argument(
        "bench_args",
        nargs=argparse.REMAINDER,
        help="Arguments forwarded to commandinfer.benchmarks.eval_throughput.",
    )

    config_parser = subparsers.add_parser(
        "config",
        help="List or show model configuration sources and normalized content.",
    )
    config_parser.add_argument(
        "config_args",
        nargs=argparse.REMAINDER,
        help="Config subcommand arguments (list or show <name>).",
    )

    provider_parser = subparsers.add_parser(
        "provider",
        add_help=False,
        help="Inspect YAML command provider definitions (provider check <name> [--dry-run]).",
    )
    provider_parser.add_argument(
        "provider_args",
        nargs=argparse.REMAINDER,
        help="Provider subcommand arguments (check <name> [--dry-run]).",
    )

    queue_parser = subparsers.add_parser(
        "queue",
        add_help=False,
        help="Manage the local zero-trust job queue (add, import, list, show, drain, apply).",
    )
    queue_parser.add_argument(
        "queue_args",
        nargs=argparse.REMAINDER,
        help="Queue subcommand arguments.",
    )

    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    provider_factory: Callable[..., Any] | None = None,
    runner_factory: Callable[..., Any] | None = None,
) -> int:
    argv_list = list(sys.argv[1:] if argv is None else argv)
    _reset_python_provider_cache()
    subcommand, subcommand_index = _locate_command(argv_list)
    if subcommand == "config":
        _validate_bench_prefix(argv_list[:subcommand_index])
        return cmd_config(argv_list[subcommand_index + 1 :])
    if subcommand == "bench":
        _validate_bench_prefix(argv_list[:subcommand_index])
        return cmd_bench(argparse.Namespace(bench_args=argv_list[subcommand_index + 1 :]))
    if subcommand == "provider":
        _validate_bench_prefix(argv_list[:subcommand_index])
        return cmd_provider(argv_list[subcommand_index + 1 :])
    if subcommand == "queue":
        _validate_bench_prefix(argv_list[:subcommand_index])
        from commandinfer.jobqueue.cli import cmd_queue

        return cmd_queue(
            argv_list[subcommand_index + 1 :],
            runner_factory=runner_factory,
            provider_factory=provider_factory,
        )

    from commandinfer.providers.registry import (
        DEFAULT_PROVIDER_NAME,
        UnknownProviderError,
        reset_definition_warnings,
    )

    reset_definition_warnings()
    explicit_provider: str | None = None
    provider_error: str | None = None
    if subcommand is not None:
        explicit_provider, provider_error = _scan_provider_argument(
            argv_list, subcommand_index + 1, subcommand
        )
    if provider_error is not None:
        print(f"[{subcommand or 'command'}] ERROR: {provider_error}", file=sys.stderr)
        return 2

    requested_provider = (
        explicit_provider if explicit_provider is not None else DEFAULT_PROVIDER_NAME
    )
    try:
        provider_key, provider_cls = _resolve_provider(requested_provider)
    except (UnknownProviderError, ValueError) as exc:
        print(f"[{subcommand or 'command'}] ERROR: {exc}", file=sys.stderr)
        return 2
    provider_binding = (
        _make_python_approval(provider_cls) if _entry_is_python(provider_cls) else None
    )

    parser = build_parser(
        provider_key,
        provider_default=None,
        provider_entry=provider_cls if _entry_is_python(provider_cls) else _UNSET,
    )
    args, unknown = parser.parse_known_args(argv_list)
    args.provider_binding = provider_binding

    if unknown:
        parser.error(f"unrecognized arguments: {' '.join(unknown)}")

    command = args.command
    if subcommand is not None and command != subcommand:
        print(
            f"[{command or 'command'}] ERROR: parsed command {command!r} does not match "
            f"pre-resolved command {subcommand!r}.",
            file=sys.stderr,
        )
        return 2

    if command in ("up", "exec", "batch", "status", "down"):
        parsed_provider = args.provider
        if parsed_provider is None:
            if explicit_provider is not None:
                print(
                    f"[{command}] ERROR: --provider could not be resolved consistently.",
                    file=sys.stderr,
                )
                return 2
            resolved_provider = provider_key
            provider_explicit = None
            resolved_entry = provider_cls
        else:
            raw_provider = parsed_provider.strip()
            if (
                _entry_is_python(provider_cls)
                and explicit_provider is not None
                and raw_provider == explicit_provider.strip()
            ):
                # The Python provider was resolved above; do not resolve it again.
                parsed_key, _parsed_cls = provider_key, provider_cls
            else:
                try:
                    parsed_key, _parsed_cls = _resolve_provider(raw_provider)
                except (UnknownProviderError, ValueError):
                    print(
                        f"[{command}] ERROR: --provider {parsed_provider!r} does not match "
                        f"the pre-resolved provider {provider_key!r}.",
                        file=sys.stderr,
                    )
                    return 2
            if parsed_key != provider_key:
                print(
                    f"[{command}] ERROR: --provider {parsed_provider!r} does not match "
                    f"the pre-resolved provider {provider_key!r}.",
                    file=sys.stderr,
                )
                return 2
            resolved_provider = provider_key
            provider_explicit = provider_key
            resolved_entry = _parsed_cls
        args.provider = resolved_provider
        args.provider_explicit = provider_explicit
        # Kept so later checks use this resolution instead of opening the definition
        # again (as on main).
        args.provider_resolved = (resolved_provider, resolved_entry)
        if not _entry_is_python(provider_cls):
            validator = getattr(provider_cls, "validate_cli_args", None)
            if callable(validator):
                try:
                    validator(args, command)
                except ValueError as exc:
                    print(f"[{command}] ERROR: {exc}", file=sys.stderr)
                    return 2

    try:
        if command == "up":
            return cmd_up(args, provider_factory)
        if command == "exec":
            return cmd_exec(args, provider_factory)
        if command == "batch":
            return cmd_batch(args, provider_factory)
        if command == "status":
            return cmd_status(args, provider_factory)
        if command == "down":
            return cmd_down(args, provider_factory)
    except UnknownProviderError as exc:
        print(f"[{command or 'command'}] ERROR: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        if command in ("up", "exec", "batch") and (
            _provider_is_command(provider_cls) or _provider_is_command(args.provider)
        ):
            return 130
        raise

    parser.error(f"Unknown command: {command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
