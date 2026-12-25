"""Loading and validation of user Python provider files."""

from __future__ import annotations

import importlib.util
import inspect
import keyword
import os
import re
import stat
import sys
import threading
from collections.abc import Mapping
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

import yaml

from commandinfer.config import display_path, get_user_providers_dir
from commandinfer.providers.base import (
    ComputeProvider,
    ProviderCapabilities,
    ProviderConfigError,
    _PythonOwnValidationError,
    PythonProviderValidationError,
    python_capability_secret_env,
    python_secret_env_collection,
    restore_working_directory,
)

PYTHON_PROVIDER_KIND = "python"


@dataclass(frozen=True)
class PythonClassCapabilities:
    """The capabilities values the class check accepted for a Python provider class.

    A Python provider's instance must keep these three as the class declares them (design
    v19 section 9); cost limits, timers and secret stripping use these values.
    """

    billing: bool
    managed_lifecycle: bool
    secret_env: tuple[str, ...]


# The static ``__mro__`` of a class (a metaclass cannot replace this descriptor).
_TYPE_MRO = type.__dict__["__mro__"]
# The static ``__dict__`` of a class (the class body itself, never an inherited value).
_TYPE_DICT = type.__dict__["__dict__"]
_PYTHON_SUFFIX = ".py"
_RESERVED_ENV_PREFIX = "COMMANDINFER_"

_PROVIDER_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_ENV_NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_PYTHON_DEFINITION_KEYS = frozenset({"kind", "python", "secret_env"})
_PYTHON_SECTION_KEYS = frozenset({"path", "class"})
_COMMAND_ONLY_KEYS = frozenset(
    {
        "provision",
        "status",
        "terminate",
        "timeout_seconds",
        "hourly_cost_usd",
        "api_key_env",
        "env",
    }
)
_FORBIDDEN_OVERRIDES = (
    "add_cli_arguments",
    "validate_cli_args",
    "managed_instance",
    "_python_managed_instance",
    "_discard_provisioned_instance_unlocked",
    # Secret variable names come only from the class's capabilities.secret_env and the
    # YAML definitions, fixed when the command starts (design v21).
    "secret_env_names",
)
_MISSING = object()

_LOAD_LOCK = threading.Lock()
_LOADED_MODULES: dict[str, ModuleType] = {}
_LOADED_IDENTITIES: dict[str, tuple[str, int, int, int, int] | None] = {}
_LOADED_CLASSES: dict[str, type[ComputeProvider]] = {}
_LOADED_CLASS_IDENTITIES: dict[str, tuple[str, int, int, int, int] | None] = {}
_REGISTERED_MODULE_NAMES: set[str] = set()
_USER_CLASS_IDS: set[int] = set()
_USER_CLASS_CAPABILITIES: dict[int, PythonClassCapabilities] = {}
_MODULE_COUNTER = 0


@dataclass(frozen=True)
class PythonProviderRef:
    """Resolved reference to a user Python provider class (never loaded here)."""

    spec: str
    record_key: str
    path: Path
    class_name: str
    origin: str
    # The selected YAML definition's secret_env (empty for a direct path). Saved in the
    # instance's records with the class's names (design v22); not part of the identity.
    secret_env: tuple[str, ...] = field(default=(), compare=False)


@dataclass(frozen=True)
class PythonProviderDefinition:
    """Validated YAML Python provider definition."""

    name: str
    path: Path
    class_name: str
    secret_env: tuple[str, ...] = ()


def _display_path(path: Path) -> str:
    shown = display_path(path)
    if shown != str(path):
        return shown
    try:
        real_home = Path.home().resolve()
        real_path = Path(path).resolve()
        if real_path == real_home:
            return "~"
        return "~/" + real_path.relative_to(real_home).as_posix()
    except (KeyError, RuntimeError, OSError, ValueError):
        return shown


def _remove_module_tree_unlocked(root: str) -> None:
    """Drop a loader-only module and every submodule under it from ``sys.modules``.

    The caller holds ``_LOAD_LOCK``. Only names under the loader's private prefix are passed.
    """
    prefix = root + "."
    for name in tuple(sys.modules):
        if name == root or name.startswith(prefix):
            sys.modules.pop(name, None)


def _discard_registered_module(module_name: str) -> None:
    with _LOAD_LOCK:
        _remove_module_tree_unlocked(module_name)
        _REGISTERED_MODULE_NAMES.discard(module_name)


def reset_loaded_python_providers() -> None:
    """Forget modules loaded during a previous CLI invocation."""
    global _MODULE_COUNTER
    with _LOAD_LOCK:
        for module_name in tuple(_REGISTERED_MODULE_NAMES):
            _remove_module_tree_unlocked(module_name)
        _REGISTERED_MODULE_NAMES.clear()
        _LOADED_MODULES.clear()
        _LOADED_IDENTITIES.clear()
        _LOADED_CLASSES.clear()
        _LOADED_CLASS_IDENTITIES.clear()
        _USER_CLASS_IDS.clear()
        _USER_CLASS_CAPABILITIES.clear()
        _MODULE_COUNTER = 0


def python_file_identity(path: str | Path) -> tuple[str, int, int, int, int] | None:
    """Return an identity fingerprint for a resolved Python provider file."""
    try:
        candidate = Path(path)
        resolved = candidate.resolve(strict=True)
        if resolved != candidate:
            return None
        file_stat = resolved.stat()
    except (OSError, RuntimeError, ValueError):
        return None
    return (
        str(resolved),
        int(file_stat.st_dev),
        int(file_stat.st_ino),
        int(file_stat.st_mtime_ns),
        int(file_stat.st_size),
    )


def validate_definition_name(name: Any) -> str:
    """Validate a provider definition name before any filesystem access."""
    if not isinstance(name, str) or not name:
        raise ProviderConfigError("Provider definition name must be a non-empty string.")
    if (
        ".." in name
        or "/" in name
        or "\\" in name
        or "\x00" in name
        or not _PROVIDER_NAME_PATTERN.fullmatch(name)
    ):
        raise ProviderConfigError(
            f"Invalid provider name {name!r}: provider names must match "
            "'^[a-z0-9][a-z0-9_-]{0,63}$' and must not contain path separators or '..'."
        )
    return name


def split_direct_python_spec(value: Any) -> tuple[str, str] | None:
    """Return ``(path_part, class_name)`` for a ``.py:Class`` direct spec."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if ":" not in text:
        return None
    left, right = text.rsplit(":", 1)
    if not left.endswith(_PYTHON_SUFFIX):
        return None
    return left, right


def _validate_class_name(raw: Any, *, label: str) -> str:
    if not isinstance(raw, str) or not raw:
        raise ProviderConfigError(
            f"{label}: Python provider class name must be a non-empty string."
        )
    if not raw.isidentifier() or keyword.iskeyword(raw):
        raise ProviderConfigError(
            f"{label}: invalid Python provider class name {raw!r}; it must be a Python identifier."
        )
    return raw


def _normalize_python_path(
    raw_path: Any,
    *,
    base_dir: Path | None = None,
    label: str,
) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ProviderConfigError(f"{label}: Python provider path must be a non-empty string.")
    text = raw_path.strip()
    if "\x00" in text:
        raise ProviderConfigError(f"{label}: Python provider path contains a NUL byte.")
    try:
        expanded = Path(text).expanduser()
    except (KeyError, RuntimeError, OSError) as exc:
        raise ProviderConfigError(
            f"{label}: cannot resolve Python provider path ({type(exc).__name__})."
        ) from None
    if not expanded.is_absolute():
        expanded = (base_dir if base_dir is not None else Path.cwd()) / expanded
    try:
        resolved = expanded.resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise ProviderConfigError(
            f"{label}: cannot resolve Python provider path ({type(exc).__name__})."
        ) from None
    if not resolved.name.endswith(_PYTHON_SUFFIX):
        raise ProviderConfigError(
            f"{label}: Python provider path must end with '{_PYTHON_SUFFIX}': "
            f"{_display_path(resolved)}."
        )
    try:
        file_stat = resolved.stat()
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        raise ProviderConfigError(
            f"{label}: Python provider file not found or unreadable: "
            f"{_display_path(resolved)} ({reason})."
        ) from None
    if not stat.S_ISREG(file_stat.st_mode):
        raise ProviderConfigError(
            f"{label}: Python provider path is not a regular file: {_display_path(resolved)}."
        )
    return resolved


def parse_python_spec(value: Any) -> PythonProviderRef | None:
    """Parse a direct ``*.py:Class`` value without opening or executing the file."""
    direct = split_direct_python_spec(value)
    if direct is None:
        return None
    path_part, class_name = direct
    label = "Python provider"
    validated_class = _validate_class_name(class_name, label=label)
    resolved = _normalize_python_path(path_part, base_dir=Path.cwd(), label=label)
    text = value.strip() if isinstance(value, str) else str(value)
    return PythonProviderRef(
        spec=text,
        record_key=f"{resolved}:{validated_class}",
        path=resolved,
        class_name=validated_class,
        origin="direct",
    )


def _parse_secret_env(raw: Any, *, name: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        values = [raw]
    elif isinstance(raw, list):
        values = raw
    else:
        raise ProviderConfigError(
            f"Provider definition '{name}': secret_env must be a list of strings."
        )
    names: list[str] = []
    for item in values:
        if not isinstance(item, str) or not item.strip():
            raise ProviderConfigError(
                f"Provider definition '{name}': secret_env entries must be non-empty strings."
            )
        env_name = item.strip()
        if not _ENV_NAME_PATTERN.fullmatch(env_name):
            raise ProviderConfigError(
                f"Provider definition '{name}': secret_env {env_name!r} is not a valid "
                "environment variable name."
            )
        if env_name.startswith(_RESERVED_ENV_PREFIX):
            raise ProviderConfigError(
                f"Provider definition '{name}': secret_env {env_name!r} starts with "
                f"{_RESERVED_ENV_PREFIX} and cannot be stripped from child processes."
            )
        names.append(env_name)
    return tuple(dict.fromkeys(names))


def definition_kind(data: Mapping[str, Any]) -> str:
    """Classify a provider YAML mapping as ``python`` or ``command``."""
    kind = data.get("kind")
    if kind == PYTHON_PROVIDER_KIND:
        return PYTHON_PROVIDER_KIND
    if kind is None and "python" in data:
        return PYTHON_PROVIDER_KIND
    return "command"


def parse_python_definition(
    name: str,
    data: Mapping[str, Any],
    *,
    yaml_dir: Path | None = None,
) -> PythonProviderDefinition:
    """Validate a YAML Python provider definition without loading user code."""
    validated_name = validate_definition_name(name)
    if not isinstance(data, Mapping):
        raise ProviderConfigError(
            f"Provider definition '{validated_name}': must be a YAML mapping."
        )
    kind = data.get("kind")
    if kind is not None and kind != PYTHON_PROVIDER_KIND:
        raise ProviderConfigError(
            f"Provider definition '{validated_name}': kind {kind!r} does not match a "
            "Python provider definition."
        )
    if "python" not in data:
        raise ProviderConfigError(
            f"Provider definition '{validated_name}': missing required 'python' section."
        )
    unknown_keys = sorted(str(key) for key in data if str(key) not in _PYTHON_DEFINITION_KEYS)
    if unknown_keys:
        command_keys = [key for key in unknown_keys if key in _COMMAND_ONLY_KEYS]
        if command_keys:
            raise ProviderConfigError(
                f"Provider definition '{validated_name}': cannot mix 'python' with "
                f"command provider key(s): {', '.join(command_keys)}."
            )
        raise ProviderConfigError(
            f"Provider definition '{validated_name}': unknown key(s): {', '.join(unknown_keys)}."
        )
    section = data.get("python")
    if not isinstance(section, Mapping):
        raise ProviderConfigError(
            f"Provider definition '{validated_name}': 'python' must be a mapping with "
            "'path' and 'class'."
        )
    extra_keys = sorted(str(key) for key in section if str(key) not in _PYTHON_SECTION_KEYS)
    if extra_keys:
        raise ProviderConfigError(
            f"Provider definition '{validated_name}': unknown python key(s): "
            f"{', '.join(extra_keys)}."
        )
    missing_keys = [key for key in ("path", "class") if key not in section]
    if missing_keys:
        raise ProviderConfigError(
            f"Provider definition '{validated_name}': python section is missing "
            f"required key(s): {', '.join(missing_keys)}."
        )
    label = f"Provider definition '{validated_name}'"
    class_name = _validate_class_name(section.get("class"), label=label)
    path = _normalize_python_path(
        section.get("path"),
        base_dir=yaml_dir,
        label=label,
    )
    secret_env = _parse_secret_env(data.get("secret_env"), name=validated_name)
    return PythonProviderDefinition(
        name=validated_name,
        path=path,
        class_name=class_name,
        secret_env=secret_env,
    )


def _definition_yaml_paths(name: str, providers_dir: Path | None = None) -> tuple[Path, Path]:
    validated = validate_definition_name(name)
    directory = providers_dir if providers_dir is not None else get_user_providers_dir()
    return (
        Path(directory) / f"{validated}.yaml",
        Path(directory) / f"{validated}.yml",
    )


def _is_path_present(path: Path) -> bool:
    try:
        return path.exists() or path.is_symlink()
    except OSError:
        return False


def read_definition_yaml(
    name: str,
    *,
    providers_dir: Path | None = None,
) -> tuple[Mapping[str, Any], Path]:
    """Read ``providers/<name>.yaml`` as a mapping with consistent errors."""
    yaml_path, yml_path = _definition_yaml_paths(name, providers_dir)
    if not _is_path_present(yaml_path):
        if _is_path_present(yml_path):
            raise ProviderConfigError(
                f"Provider definition '{name}' must use the .yaml extension; found {name}.yml."
            )
        raise FileNotFoundError(f"Provider definition '{name}' was not found.")
    label = _display_path(yaml_path)
    try:
        with yaml_path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None) or getattr(exc, "context_mark", None)
        if mark is not None:
            raise ProviderConfigError(
                f"Provider definition '{name}' ({label}): YAML syntax error at line "
                f"{mark.line + 1}, column {mark.column + 1}."
            ) from None
        raise ProviderConfigError(
            f"Provider definition '{name}' ({label}): YAML syntax error."
        ) from None
    except UnicodeDecodeError:
        raise ProviderConfigError(
            f"Provider definition '{name}' ({label}): cannot decode file as UTF-8."
        ) from None
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        raise ProviderConfigError(
            f"Provider definition '{name}' ({label}): cannot read file: {reason}"
        ) from None
    if not isinstance(data, Mapping):
        raise ProviderConfigError(
            f"Provider definition '{name}' ({label}): must be a YAML mapping."
        )
    return data, yaml_path


def load_python_definition(
    name: str,
    *,
    providers_dir: Path | None = None,
) -> PythonProviderDefinition:
    """Read and validate a YAML Python provider definition."""
    data, yaml_path = read_definition_yaml(name, providers_dir=providers_dir)
    return parse_python_definition(name, data, yaml_dir=yaml_path.parent)


def definition_name_is_python(
    name: str,
    *,
    providers_dir: Path | None = None,
) -> bool:
    """Return True when ``providers/<name>.yaml`` declares a Python provider."""
    try:
        data, _yaml_path = read_definition_yaml(name, providers_dir=providers_dir)
    except Exception:
        return False
    return definition_kind(data) == PYTHON_PROVIDER_KIND


def _warn_user_code(path: Path, class_name: str) -> None:
    print(
        f"WARNING: executing user Python code from {_display_path(path)} (class {class_name})",
        file=sys.stderr,
        flush=True,
    )


def _safe_user_getattr(
    target: Any,
    name: str,
    *,
    label: str,
    default: Any = _MISSING,
) -> Any:
    try:
        if default is _MISSING:
            return getattr(target, name)
        return getattr(target, name, default)
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as exc:
        raise ProviderConfigError(
            f"{label}: could not access attribute {name!r} ({type(exc).__name__})."
        ) from None


def _validate_provider_class(
    provider_cls: Any,
    *,
    path: Path,
    class_name: str,
) -> type[ComputeProvider]:
    label = f"Python provider {_display_path(path)}:{class_name}"
    try:
        is_type = isinstance(provider_cls, type)
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        raise ProviderConfigError(f"{label}: class check failed ({type(exc).__name__}).") from None
    if not is_type:
        raise ProviderConfigError(f"{label}: attribute {class_name!r} is not a class.")
    if provider_cls is ComputeProvider:
        raise ProviderConfigError(f"{label}: ComputeProvider itself cannot be used as a provider.")
    try:
        is_subclass = issubclass(provider_cls, ComputeProvider)
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        raise ProviderConfigError(f"{label}: class check failed ({type(exc).__name__}).") from None
    if not is_subclass:
        raise ProviderConfigError(f"{label}: {class_name!r} must subclass ComputeProvider.")
    try:
        is_abstract = inspect.isabstract(provider_cls) or bool(
            getattr(provider_cls, "__abstractmethods__", None)
        )
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        raise ProviderConfigError(f"{label}: class check failed ({type(exc).__name__}).") from None
    if is_abstract:
        raise ProviderConfigError(f"{label}: {class_name!r} has unimplemented abstract method(s).")
    provider_name = _safe_user_getattr(provider_cls, "name", default=None, label=label)
    if not isinstance(provider_name, str):
        raise ProviderConfigError(f"{label}: provider 'name' must be a non-empty string.")
    try:
        stripped_name = provider_name.strip()
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        raise ProviderConfigError(
            f"{label}: provider 'name' could not be read ({type(exc).__name__})."
        ) from None
    if not stripped_name:
        raise ProviderConfigError(f"{label}: provider 'name' must be a non-empty string.")
    from commandinfer.providers.registry import builtin_provider_names

    if stripped_name in builtin_provider_names():
        raise ProviderConfigError(
            f"{label}: provider name {provider_name!r} is reserved by a built-in provider."
        )
    for attr_name in _FORBIDDEN_OVERRIDES:
        candidate = _safe_user_getattr(provider_cls, attr_name, label=label)
        base_attr = getattr(ComputeProvider, attr_name)
        candidate_fn = _safe_user_getattr(
            candidate,
            "__func__",
            default=candidate,
            label=label,
        )
        base_fn = _safe_user_getattr(
            base_attr,
            "__func__",
            default=base_attr,
            label=label,
        )
        if candidate_fn is not base_fn:
            raise ProviderConfigError(f"{label}: Python providers cannot override {attr_name}().")
    # Only the value written directly in the class body is read (design v21): not one
    # inherited from another class, and not through the class's attribute lookup.
    try:
        own_dict = _TYPE_DICT.__get__(provider_cls, type)
        declared = "capabilities" in own_dict
        capabilities = own_dict["capabilities"] if declared else None
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        raise ProviderConfigError(f"{label}: class check failed ({type(exc).__name__}).") from None
    if not declared:
        raise ProviderConfigError(
            f"{label}: provider must declare 'capabilities' explicitly in the class body "
            "(capabilities = ProviderCapabilities(...)); an inherited value is not used."
        )
    if not isinstance(capabilities, ProviderCapabilities):
        # A descriptor or another object is never used; reading it as an attribute keeps
        # the type-only message for one whose access fails.
        _safe_user_getattr(provider_cls, "capabilities", default=None, label=label)
        raise ProviderConfigError(
            f"Provider {provider_name!r} does not declare ProviderCapabilities."
        )
    billing = _safe_user_getattr(capabilities, "billing", label=label)
    managed_lifecycle = _safe_user_getattr(capabilities, "managed_lifecycle", label=label)
    if type(billing) is not bool or type(managed_lifecycle) is not bool:
        # 0, 1, None, "true" and the like could be read differently by different checks.
        raise ProviderConfigError(
            f"{label}: capabilities.billing and capabilities.managed_lifecycle must be "
            f"True or False (got {type(billing).__name__} and "
            f"{type(managed_lifecycle).__name__})."
        )
    if billing and not managed_lifecycle:
        raise ProviderConfigError(
            f"Provider {provider_name!r} declares capabilities.billing=True with "
            "managed_lifecycle=False; a billing provider must guarantee instance termination."
        )
    raw_secret_env = _safe_user_getattr(
        capabilities,
        "secret_env",
        default=(),
        label=label,
    )
    # A tuple or a list of non-empty strings only: a string itself would be split into
    # characters, and a one-time iterator would be used up here so that every later read
    # (before the start, at readiness, secret_env_names()) would see no names.
    try:
        secret_env = python_secret_env_collection(
            raw_secret_env,
            subject=f"{label}: capabilities.secret_env",
            error_type=ProviderConfigError,
        )
    except ProviderConfigError:
        raise
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        raise ProviderConfigError(
            f"{label}: capabilities.secret_env could not be read ({type(exc).__name__})."
        ) from None
    try:
        reserved_candidates = [
            name
            for name in secret_env
            if isinstance(name, str) and str.startswith(name, _RESERVED_ENV_PREFIX)
        ]
        reserved_secret = sorted(reserved_candidates)
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        raise ProviderConfigError(
            f"{label}: capabilities.secret_env could not be read ({type(exc).__name__})."
        ) from None
    if reserved_secret:
        raise ProviderConfigError(
            f"{label}: capabilities.secret_env has reserved variable(s): {', '.join(reserved_secret)}."
        )
    checked_capabilities = PythonClassCapabilities(
        billing=billing,
        managed_lifecycle=managed_lifecycle,
        secret_env=secret_env,
    )
    with _LOAD_LOCK:
        _USER_CLASS_CAPABILITIES[id(provider_cls)] = checked_capabilities
    return provider_cls


def _read_provider_source(
    path: Path,
    class_name: str,
    expected_identity: tuple[str, int, int, int, int] | None,
) -> tuple[bytes, tuple[str, int, int, int, int]]:
    # Non-blocking so a path swapped for a FIFO cannot hang the open; the descriptor is
    # checked to be a regular file before anything is read from it.
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        raise ProviderConfigError(
            f"Python provider {_display_path(path)}:{class_name}: "
            f"file could not be opened ({type(exc).__name__})."
        ) from None
    try:
        file_stat = os.fstat(fd)
        if not stat.S_ISREG(file_stat.st_mode):
            raise ProviderConfigError(
                f"Python provider {_display_path(path)}:{class_name}: not a regular file; "
                "refusing to load."
            )
        actual_identity = (
            str(path),
            int(file_stat.st_dev),
            int(file_stat.st_ino),
            int(file_stat.st_mtime_ns),
            int(file_stat.st_size),
        )
        if expected_identity is not None and actual_identity != expected_identity:
            raise ProviderConfigError(
                f"Python provider {_display_path(path)}:{class_name}: "
                "file changed after approval; refusing to load."
            )
        chunks: list[bytes] = []
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
        after_stat = os.fstat(fd)
        after_identity = (
            str(path),
            int(after_stat.st_dev),
            int(after_stat.st_ino),
            int(after_stat.st_mtime_ns),
            int(after_stat.st_size),
        )
        if expected_identity is not None and after_identity != expected_identity:
            raise ProviderConfigError(
                f"Python provider {_display_path(path)}:{class_name}: "
                "file changed after approval; refusing to load."
            )
        if after_identity != actual_identity:
            raise ProviderConfigError(
                f"Python provider {_display_path(path)}:{class_name}: "
                "file changed while reading; refusing to load."
            )
        return b"".join(chunks), after_identity
    except ProviderConfigError:
        raise
    except OSError as exc:
        raise ProviderConfigError(
            f"Python provider {_display_path(path)}:{class_name}: "
            f"file could not be read ({type(exc).__name__})."
        ) from None
    finally:
        os.close(fd)


def _read_provider_file(
    path: Path,
    class_name: str,
    *,
    expected_identity: tuple[str, int, int, int, int] | None = None,
) -> ModuleType:
    key = str(path)
    with _LOAD_LOCK:
        cached = _LOADED_MODULES.get(key)
        cached_identity = _LOADED_IDENTITIES.get(key)
    if cached is not None:
        if expected_identity is not None and cached_identity != expected_identity:
            raise ProviderConfigError(
                f"Python provider {_display_path(path)}:{class_name}: "
                "file changed after approval; refusing to load."
            )
        return cached
    source_bytes, actual_identity = _read_provider_source(
        path,
        class_name,
        expected_identity,
    )
    global _MODULE_COUNTER
    with _LOAD_LOCK:
        _MODULE_COUNTER += 1
        safe_stem = re.sub(r"[^A-Za-z0-9_]", "_", path.stem)
        module_name = f"_commandinfer_user_provider_{safe_stem}_{_MODULE_COUNTER}"
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ProviderConfigError(
            f"Python provider {_display_path(path)}:{class_name}: cannot create an import spec."
        )
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(path)
    with _LOAD_LOCK:
        sys.modules[module_name] = module
        _REGISTERED_MODULE_NAMES.add(module_name)
    try:
        _warn_user_code(path, class_name)
    except BaseException:
        _discard_registered_module(module_name)
        raise
    try:
        code = compile(source_bytes, str(path), "exec", dont_inherit=True)
        exec(code, module.__dict__)
    except (KeyboardInterrupt, SystemExit):
        _discard_registered_module(module_name)
        raise
    except BaseException as exc:
        _discard_registered_module(module_name)
        raise ProviderConfigError(
            f"Python provider {_display_path(path)}:{class_name}: failed to load "
            f"({type(exc).__name__})."
        ) from None
    with _LOAD_LOCK:
        _LOADED_MODULES[key] = module
        _LOADED_IDENTITIES[key] = actual_identity
    return module


def load_python_provider(
    ref: PythonProviderRef,
    *,
    expected_identity: tuple[str, int, int, int, int] | None = None,
) -> type[ComputeProvider]:
    """Import and validate the user provider class described by ``ref``."""
    if not isinstance(ref, PythonProviderRef):
        from commandinfer.providers.registry import get_provider_class

        entry = get_provider_class(str(ref))
        if isinstance(entry, PythonProviderRef):
            ref = entry
        else:
            return entry  # type: ignore[return-value]
    with _LOAD_LOCK:
        cached = _LOADED_CLASSES.get(ref.record_key)
        cached_identity = _LOADED_CLASS_IDENTITIES.get(ref.record_key)
    if cached is not None:
        if expected_identity is not None and cached_identity != expected_identity:
            raise ProviderConfigError(
                f"Python provider {_display_path(ref.path)}:{ref.class_name}: "
                "file changed after approval; refusing to load."
            )
        return cached
    # The module, the class lookup and the class checks run user code: the working
    # directory is restored after them (see restore_working_directory).
    with restore_working_directory():
        return _load_and_validate(ref, expected_identity=expected_identity)


def _load_and_validate(
    ref: PythonProviderRef,
    *,
    expected_identity: tuple[str, int, int, int, int] | None,
) -> type[ComputeProvider]:
    module = _read_provider_file(
        ref.path,
        ref.class_name,
        expected_identity=expected_identity,
    )
    missing = object()
    try:
        provider_cls = getattr(module, ref.class_name, missing)
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as exc:
        raise ProviderConfigError(
            f"Python provider {_display_path(ref.path)}:{ref.class_name}: "
            f"class {ref.class_name!r} could not be accessed ({type(exc).__name__})."
        ) from None
    if provider_cls is missing:
        raise ProviderConfigError(
            f"Python provider {_display_path(ref.path)}:{ref.class_name}: "
            f"class {ref.class_name!r} was not found."
        )
    validated = _validate_provider_class(provider_cls, path=ref.path, class_name=ref.class_name)
    with _LOAD_LOCK:
        _LOADED_CLASSES[ref.record_key] = validated
        _LOADED_CLASS_IDENTITIES[ref.record_key] = expected_identity or _LOADED_IDENTITIES.get(
            str(ref.path)
        )
        _USER_CLASS_IDS.add(id(validated))
    return validated


def python_code_guard(
    target: Any,
    *,
    deferred: list[BaseException] | None = None,
) -> AbstractContextManager[None]:
    """``restore_working_directory()`` when ``target`` (a class or an instance) comes from
    a user Python provider file, or its class derives from one (``from_cli_args`` may
    return a subclass); otherwise a context that does nothing, so built-in and command
    providers run exactly as before."""
    cls = target if isinstance(target, type) else type(target)
    try:
        mro = _TYPE_MRO.__get__(cls, type)
    except Exception:
        mro = (cls,)
    with _LOAD_LOCK:
        is_user = any(id(item) in _USER_CLASS_IDS for item in mro)
    if is_user:
        return restore_working_directory(deferred=deferred)
    return nullcontext()


def python_class_capabilities(provider_cls: Any) -> PythonClassCapabilities | None:
    """The values the class check accepted for a loaded user Python provider class."""
    if not isinstance(provider_cls, type):
        return None
    with _LOAD_LOCK:
        if id(provider_cls) not in _USER_CLASS_IDS:
            return None
        return _USER_CLASS_CAPABILITIES.get(id(provider_cls))


def _check_python_instance_name(raw_name: Any, *, label: str) -> None:
    if not isinstance(raw_name, str):
        raise _PythonOwnValidationError(f"{label} name must be a non-empty string.")
    try:
        stripped_name = raw_name.strip()
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        raise _PythonOwnValidationError(
            f"{label} name could not be read ({type(exc).__name__})."
        ) from None
    if not stripped_name:
        raise _PythonOwnValidationError(f"{label} name must be a non-empty string.")
    from commandinfer.providers.registry import builtin_provider_names

    if stripped_name in builtin_provider_names():
        raise _PythonOwnValidationError(
            f"{label} name {stripped_name!r} is reserved by a built-in provider."
        )


def check_python_provider_instance(provider: Any, provider_cls: Any) -> None:
    """Check that an instance from ``from_cli_args()`` is the approved class or its subclass.

    The approved class, or a subclass of it that does not override the enforced hooks, is
    accepted (``from_cli_args()`` may return a subclass). Anything else is refused with
    ``_PythonOwnValidationError`` (CommandInfer's own message, exit 2) before any
    provision, status or stop.
    """
    if python_class_capabilities(provider_cls) is None:
        raise _PythonOwnValidationError(
            "Python provider class was not checked; refusing to use its instance."
        )
    with restore_working_directory():
        try:
            instance_cls = type(provider)
            mro = _TYPE_MRO.__get__(instance_cls, type)
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            raise _PythonOwnValidationError(
                f"Python provider instance could not be checked ({type(exc).__name__})."
            ) from None
        if not any(item is provider_cls for item in mro):
            raise _PythonOwnValidationError(
                "from_cli_args() returned an instance whose class is unrelated to the approved "
                "Python provider class; refusing to use it."
            )
        if instance_cls is not provider_cls:
            try:
                subclass_name = getattr(instance_cls, "name")
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as exc:
                raise _PythonOwnValidationError(
                    f"Python provider instance could not be checked ({type(exc).__name__})."
                ) from None
            _check_python_instance_name(subclass_name, label="Python provider class")
        try:
            instance_name = getattr(provider, "name")
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:
            raise _PythonOwnValidationError(
                f"Python provider instance could not be checked ({type(exc).__name__})."
            ) from None
        _check_python_instance_name(instance_name, label="Python provider instance")
        if instance_cls is provider_cls:
            return
        for attr_name in _FORBIDDEN_OVERRIDES:
            try:
                candidate = getattr(instance_cls, attr_name)
                base_attr = getattr(ComputeProvider, attr_name)
                candidate_fn = getattr(candidate, "__func__", candidate)
                base_fn = getattr(base_attr, "__func__", base_attr)
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as exc:
                raise _PythonOwnValidationError(
                    f"Python provider instance could not be checked ({type(exc).__name__})."
                ) from None
            if candidate_fn is not base_fn:
                raise _PythonOwnValidationError(f"Python providers cannot override {attr_name}().")


def _same_value(left: Any, right: Any) -> bool:
    return type(left) is type(right) and left == right


def check_python_instance_capabilities(
    provider: Any,
    provider_cls: Any,
) -> PythonClassCapabilities:
    """Check that a Python provider instance keeps the class's billing, managed_lifecycle
    and secret_env; return the class's values.

    Other capabilities fields (``default_concurrency`` and so on) may differ. Raises
    ``PythonProviderValidationError`` (exit 2; after the start, the stop runs first).
    """
    expected = python_class_capabilities(provider_cls)
    if expected is None:
        raise _PythonOwnValidationError(
            "Python provider class was not checked; refusing to use its instance."
        )
    try:
        capabilities = getattr(provider, "capabilities")
        billing = getattr(capabilities, "billing", None)
        managed_lifecycle = getattr(capabilities, "managed_lifecycle", None)
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as exc:
        raise _PythonOwnValidationError(
            f"Python provider capabilities could not be read ({type(exc).__name__})."
        ) from None
    # A tuple or a list of non-empty strings only (a string or a one-time iterator is
    # rejected before it is read).
    try:
        secret_env = python_capability_secret_env(capabilities)
    except (KeyboardInterrupt, SystemExit, PythonProviderValidationError):
        raise
    except BaseException as exc:
        raise _PythonOwnValidationError(
            f"Python provider capabilities.secret_env could not be read ({type(exc).__name__})."
        ) from None
    changed = [
        field
        for field, actual, declared in (
            ("billing", billing, expected.billing),
            ("managed_lifecycle", managed_lifecycle, expected.managed_lifecycle),
            ("secret_env", secret_env, expected.secret_env),
        )
        if not _same_value(actual, declared)
    ]
    if changed:
        raise _PythonOwnValidationError(
            "Python provider instance changed capabilities."
            + ", capabilities.".join(changed)
            + " from the class declaration; billing, managed_lifecycle and secret_env are "
            "fixed by the class (other fields such as default_concurrency may differ)."
        )
    return expected


def collect_python_secret_env_names(
    provider: Any,
    provider_cls: Any,
    seen: dict[str, None] | None = None,
) -> tuple[str, ...]:
    """Check a Python provider instance and return the secret variable names to strip.

    The instance must keep the class's billing, managed_lifecycle and secret_env. The
    names are the class's checked ``capabilities.secret_env`` only: a Python provider
    cannot override ``secret_env_names()`` (design v21), and no method of the instance is
    called here, so the names are fixed when the command starts. With ``seen`` (one dict
    per command) the names are also kept there. Raises ``PythonProviderValidationError``.
    """
    class_capabilities = check_python_instance_capabilities(provider, provider_cls)
    names = tuple(dict.fromkeys(class_capabilities.secret_env))
    if seen is None:
        return names
    seen.update(dict.fromkeys(names))
    return tuple(seen)


def is_user_python_provider_class(value: Any) -> bool:
    """Return True when ``value`` is a class loaded from a user Python provider file."""
    if not isinstance(value, type):
        return False
    with _LOAD_LOCK:
        return id(value) in _USER_CLASS_IDS
