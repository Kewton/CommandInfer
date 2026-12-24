"""Registry mapping provider names to compute provider classes or factories."""

from __future__ import annotations

import importlib
import re
import sys
import threading
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import yaml

from commandinfer.config import get_user_providers_dir
from commandinfer.providers.base import (
    MANAGEMENT_SECRET_ENV_NAMES,
    ComputeProvider,
    ProviderCapabilities,
    ProviderConfigError,
    ProviderError,
    validate_provider_capabilities,
)
from commandinfer.providers.loader import (
    PYTHON_PROVIDER_KIND,
    PythonProviderRef,
    definition_kind,
    parse_python_definition,
    parse_python_spec,
    read_definition_yaml,
)

DEFAULT_PROVIDER = "runpod"
DEFAULT_PROVIDER_NAME = DEFAULT_PROVIDER
RESERVED_CHILD_ENV_PREFIX = "COMMANDINFER_"
COMMAND_PROVIDER_PREFIX = "command:"
_PROVIDER_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_ENV_NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

ProviderEntry = type[ComputeProvider] | Callable[..., ComputeProvider] | PythonProviderRef

_BUILTIN_PROVIDERS: dict[str, tuple[str, str]] = {
    "endpoint": ("commandinfer.providers.endpoint", "EndpointProvider"),
    "runpod": ("commandinfer.providers.runpod", "RunPodProvider"),
}
_BUILTIN_PROVIDER_SECRET_ENVS: dict[str, tuple[str, ...]] = {
    "endpoint": (),
    "runpod": ("RUNPOD_API_KEY", "HF_TOKEN"),
}
_REGISTERED_PROVIDERS: dict[str, ProviderEntry] = {}
_WARNED_DEFINITIONS: set[tuple[str, int, int]] = set()
_WARN_LOCK = threading.Lock()


def _warn_definition_once(
    entry: Path | Any,
    stem: str,
    message: str,
) -> None:
    try:
        stat = entry.stat()
        key = (str(entry), int(stat.st_mtime_ns), int(stat.st_size))
    except OSError:
        key = (str(entry), 0, 0)
    with _WARN_LOCK:
        if key in _WARNED_DEFINITIONS:
            return
        _WARNED_DEFINITIONS.add(key)
        print(
            f"[providers] WARNING: provider definition '{stem}' {message}",
            file=sys.stderr,
        )


class UnknownProviderError(ProviderError, ValueError):
    """Raised when a provider name is not registered."""

    def __init__(self, name: Any) -> None:
        self.provider_name = name
        self.available = available_providers()
        display = repr(name)
        candidates = ", ".join(self.available)
        super().__init__(f"Unknown provider {display}. Available providers: {candidates}")


class ProviderDefinitionError(UnknownProviderError):
    """Raised when a command provider definition is missing."""

    def __init__(self, name: str, raw_name: str | None = None) -> None:
        self.provider_name = name
        self.available = available_providers()
        candidates = ", ".join(self.available)
        raw = raw_name or f"{COMMAND_PROVIDER_PREFIX}{name}"
        guidance = (
            f"Unknown provider {raw!r}: provider definition '{name}' was not found in the "
            "user providers directory. Restore the definition or remove the tracked record "
            "manually."
        )
        if candidates:
            guidance = f"{guidance} Available providers: {candidates}"
        ProviderError.__init__(self, guidance)


def reset_definition_warnings() -> None:
    with _WARN_LOCK:
        _WARNED_DEFINITIONS.clear()


def _provider_capabilities(provider: Any) -> ProviderCapabilities | None:
    capabilities = getattr(provider, "capabilities", None)
    return capabilities if isinstance(capabilities, ProviderCapabilities) else None


def _is_valid_definition_name(name: str) -> bool:
    return (
        bool(name)
        and ".." not in name
        and "\x00" not in name
        and bool(_PROVIDER_NAME_PATTERN.fullmatch(name))
    )


def _definition_name_is_python(name: str) -> bool:
    """For the provider list only: a definition is read only when it is a regular file
    (or a symbolic link to one), so a named pipe or device is never opened."""
    path = command_definition_directory() / f"{name}.yaml"
    try:
        if not path.is_file():
            return False
    except OSError:
        return False
    try:
        data, _yaml_path = read_definition_yaml(name)
    except Exception:
        return False
    return definition_kind(data) == PYTHON_PROVIDER_KIND


def provider_reference_is_python(value: Any) -> bool:
    """Return True when ``value`` is a Python provider reference (not loaded)."""
    return isinstance(value, PythonProviderRef)


def _python_definition_problem(data: Mapping[str, Any]) -> str | None:
    unknown = sorted(str(key) for key in data if str(key) not in {"kind", "python", "secret_env"})
    if unknown:
        return f"has unknown key(s): {', '.join(unknown)}"
    if data.get("kind", PYTHON_PROVIDER_KIND) != PYTHON_PROVIDER_KIND:
        return f"has unsupported kind {data.get('kind')!r}"
    section = data.get("python")
    if not isinstance(section, Mapping):
        return "'python' must be a mapping with 'path' and 'class'"
    extra = sorted(str(key) for key in section if str(key) not in {"path", "class"})
    if extra:
        return f"has unknown python key(s): {', '.join(extra)}"
    missing = [key for key in ("path", "class") if key not in section]
    if missing:
        return f"is missing python key(s): {', '.join(missing)}"
    raw = data.get("secret_env")
    if raw is not None:
        values = [raw] if isinstance(raw, str) else raw
        if not isinstance(values, (list, tuple)):
            return "has an invalid secret_env declaration"
        if any(not isinstance(item, str) or not item.strip() for item in values):
            return "has an invalid secret_env declaration"
    return None


def command_definition_directory() -> Path:
    """Return the directory holding user command provider definitions."""
    return get_user_providers_dir()


def command_definition_names() -> list[str]:
    """Return safe definition names discovered as ``<name>.yaml`` files."""
    directory = command_definition_directory()
    try:
        entries = sorted(directory.iterdir(), key=lambda entry: entry.name)
    except OSError:
        return []
    names: list[str] = []
    for entry in entries:
        if not entry.name.endswith(".yaml"):
            continue
        stem = entry.name[: -len(".yaml")]
        if not _is_valid_definition_name(stem):
            continue
        try:
            if entry.is_dir():
                continue
        except OSError:
            continue
        names.append(stem)
    return names


def _definition_has_yaml(name: str) -> bool:
    path = command_definition_directory() / f"{name}.yaml"
    try:
        return path.exists() or path.is_symlink()
    except OSError:
        return False


def _definition_has_yml(name: str) -> bool:
    path = command_definition_directory() / f"{name}.yml"
    try:
        return path.exists() or path.is_symlink()
    except OSError:
        return False


def _extract_definition_secret_names(data: Mapping[str, Any]) -> tuple[str, ...]:
    names: list[str] = []
    for key in ("secret_env", "api_key_env"):
        raw = data.get(key)
        if raw is None:
            continue
        values = [raw] if isinstance(raw, str) else raw
        if not isinstance(values, (list, tuple)):
            continue
        for item in values:
            if isinstance(item, str):
                candidate = item.strip()
                if candidate and _ENV_NAME_PATTERN.fullmatch(candidate):
                    names.append(candidate)
    return tuple(dict.fromkeys(names))


def command_definition_secret_env_names(*, warn: bool = True) -> tuple[str, ...]:
    """Return secret_env and api_key_env names declared by all YAML definitions."""
    directory = command_definition_directory()
    try:
        entries = sorted(directory.iterdir(), key=lambda entry: entry.name)
    except OSError:
        return ()
    names: list[str] = []
    for entry in entries:
        if not entry.name.endswith(".yaml"):
            continue
        stem = entry.name[: -len(".yaml")]
        if not _is_valid_definition_name(stem):
            continue
        try:
            if entry.is_dir():
                continue
        except OSError:
            continue
        try:
            with entry.open("r", encoding="utf-8") as handle:
                data = yaml.safe_load(handle)
        except Exception:
            if warn:
                _warn_definition_once(
                    entry,
                    stem,
                    "could not be read; its secret_env variables cannot be applied.",
                )
            continue
        if not isinstance(data, Mapping):
            if warn:
                _warn_definition_once(
                    entry,
                    stem,
                    "is not a YAML mapping; its secret_env variables cannot be applied.",
                )
            continue
        problems: list[str] = []
        if definition_kind(data) == PYTHON_PROVIDER_KIND:
            python_problem = _python_definition_problem(data)
            if python_problem is not None:
                problems.append(python_problem)
            if problems and warn:
                _warn_definition_once(
                    entry,
                    stem,
                    "is invalid ("
                    + "; ".join(problems)
                    + "); its valid secret_env entries are still applied.",
                )
            names.extend(_extract_definition_secret_names(data))
            continue
        allowed_keys = {
            "kind",
            "provision",
            "status",
            "terminate",
            "timeout_seconds",
            "hourly_cost_usd",
            "secret_env",
            "api_key_env",
            "env",
        }
        unknown_keys = sorted(str(key) for key in data if str(key) not in allowed_keys)
        missing_commands = [
            command for command in ("provision", "status", "terminate") if command not in data
        ]
        if unknown_keys:
            problems.append(f"has unknown key(s): {', '.join(unknown_keys)}")
        elif missing_commands:
            problems.append(f"is missing required command(s): {', '.join(missing_commands)}")
        elif data.get("kind", "command") != "command":
            problems.append(f"has unsupported kind {data.get('kind')!r}")
        declared_names: dict[str, set[str]] = {}
        for key in ("secret_env", "api_key_env"):
            raw = data.get(key)
            if raw is None:
                continue
            values = [raw] if isinstance(raw, str) else raw
            if isinstance(values, (list, tuple)):
                if any(not isinstance(item, str) or not item.strip() for item in values):
                    problems.append(
                        f"has an invalid {key} declaration; its valid entries are still applied"
                    )
                declared_names[key] = {
                    item.strip()
                    for item in values
                    if isinstance(item, str)
                    and item.strip()
                    and _ENV_NAME_PATTERN.fullmatch(item.strip())
                }
            else:
                problems.append(f"has an invalid {key} declaration; it is ignored")
        overlap_names = sorted(
            declared_names.get("secret_env", set()) & declared_names.get("api_key_env", set())
        )
        if overlap_names:
            problems.append(
                f"has overlapping secret_env and api_key_env ({', '.join(overlap_names)})"
            )
        if problems and warn:
            _warn_definition_once(
                entry,
                stem,
                "is invalid ("
                + "; ".join(problems)
                + "); its valid secret_env entries are still applied.",
            )
        names.extend(_extract_definition_secret_names(data))
    return tuple(dict.fromkeys(names))


def register_provider(name: str, provider: ProviderEntry) -> None:
    """Register a provider class or factory under ``name``."""
    key = name.strip()
    if not key:
        raise ValueError("Provider name must be a non-empty string.")
    missing = object()
    capabilities = getattr(provider, "capabilities", missing)
    if capabilities is not missing:
        validate_provider_capabilities(capabilities, provider_name=key)
    _REGISTERED_PROVIDERS[key] = provider


def unregister_provider(name: str) -> None:
    """Remove a registered provider override (built-in providers stay available)."""
    _REGISTERED_PROVIDERS.pop(name.strip(), None)


def available_providers() -> list[str]:
    """Return the sorted list of provider names known to the registry."""
    names: set[str] = set(_BUILTIN_PROVIDERS) | set(_REGISTERED_PROVIDERS)
    for definition_name in command_definition_names():
        # A name that does not collide is listed without reading its definition.
        if definition_name not in names:
            names.add(definition_name)
            continue
        # A Python definition with a built-in or registered name gets no command:
        # candidate (design: available_providers).
        if not _definition_name_is_python(definition_name):
            names.add(f"{COMMAND_PROVIDER_PREFIX}{definition_name}")
    return sorted(names)


def builtin_provider_names() -> tuple[str, ...]:
    """Return the statically declared built-in provider names."""
    return tuple(sorted(_BUILTIN_PROVIDERS))


def builtin_secret_env_declarations() -> dict[str, tuple[str, ...]]:
    """Return the statically declared secret env var names for built-in providers."""
    return {name: tuple(names) for name, names in _BUILTIN_PROVIDER_SECRET_ENVS.items()}


def registered_secret_env_names() -> tuple[str, ...]:
    """Return every secret env var name declared by built-in and registered providers.

    Reads registered attributes and user provider definition YAML files only; it
    never imports or instantiates providers.
    """
    names: list[str] = []
    for secret_envs in _BUILTIN_PROVIDER_SECRET_ENVS.values():
        names.extend(secret_envs)
    for provider in _REGISTERED_PROVIDERS.values():
        capabilities = _provider_capabilities(provider)
        if capabilities is not None:
            names.extend(capabilities.secret_env)
    names.extend(command_definition_secret_env_names(warn=True))
    return tuple(dict.fromkeys(name for name in names if isinstance(name, str) and name))


def child_secret_env_names(extra_secret_envs: Iterable[str] = ()) -> tuple[str, ...]:
    """Return env var names to strip from child processes, preserving COMMANDINFER_*."""
    candidates: list[str] = [
        *MANAGEMENT_SECRET_ENV_NAMES,
        *registered_secret_env_names(),
    ]
    for name in extra_secret_envs:
        if isinstance(name, str) and name:
            candidates.append(name)
    ordered = dict.fromkeys(name for name in candidates if isinstance(name, str) and name)
    return tuple(name for name in ordered if not name.startswith(RESERVED_CHILD_ENV_PREFIX))


def _load_command_provider(name: str, *, original: str) -> ProviderEntry:
    from commandinfer.providers.command import command_provider_class, load_command_definition

    try:
        definition = load_command_definition(name)
    except FileNotFoundError:
        raise ProviderDefinitionError(name, original) from None
    assert definition is not None
    return command_provider_class(definition)


def get_provider_class(name: str) -> ProviderEntry:
    """Resolve ``name`` to a provider class, factory, or Python reference."""
    if not isinstance(name, str) or not name.strip():
        raise UnknownProviderError(name)
    key = name.strip()
    if key.startswith(COMMAND_PROVIDER_PREFIX):
        raw_name = key[len(COMMAND_PROVIDER_PREFIX) :]
        from commandinfer.providers.command import validate_definition_name

        validate_definition_name(raw_name)
        return _load_command_provider(raw_name, original=key)
    python_ref = parse_python_spec(key)
    if python_ref is not None:
        return python_ref
    if key in _REGISTERED_PROVIDERS:
        return _REGISTERED_PROVIDERS[key]
    if key in _BUILTIN_PROVIDERS:
        module_name, attr_name = _BUILTIN_PROVIDERS[key]
        module = importlib.import_module(module_name)
        provider = getattr(module, attr_name)
        return provider
    from commandinfer.providers.command import validate_definition_name

    validate_definition_name(key)
    if _definition_has_yaml(key):
        try:
            data, yaml_path = read_definition_yaml(key)
        except FileNotFoundError:
            raise ProviderDefinitionError(key, key) from None
        if definition_kind(data) == PYTHON_PROVIDER_KIND:
            try:
                definition = parse_python_definition(key, data, yaml_dir=yaml_path.parent)
            except Exception as exc:
                # Marks the failure as a Python definition's, so callers need not read
                # the file again to find its kind.
                exc.python_definition = True  # type: ignore[attr-defined]
                raise
            return PythonProviderRef(
                spec=key,
                record_key=definition.name,
                path=definition.path,
                class_name=definition.class_name,
                origin="yaml",
                secret_env=definition.secret_env,
            )
        # Validated from the mapping already read: the selected YAML is opened once.
        from commandinfer.providers.command import (
            command_provider_class,
            parse_command_definition,
        )

        return command_provider_class(parse_command_definition(key, data))
    if _definition_has_yml(key):
        raise ProviderConfigError(
            f"Provider definition '{key}' must use the .yaml extension; found {key}.yml."
        )
    raise UnknownProviderError(name)


def resolve_provider(name: str) -> tuple[str, ProviderEntry]:
    """Resolve ``name`` and return its canonical key and provider class/factory/reference."""
    provider = get_provider_class(name)
    if isinstance(provider, PythonProviderRef):
        return provider.record_key, provider
    record_name = getattr(provider, "record_provider_name", None)
    if isinstance(record_name, str) and record_name:
        return record_name, provider
    return name.strip(), provider


def is_command_provider_class(provider_cls: Any) -> bool:
    """Return True when ``provider_cls`` is backed by a command definition."""
    return getattr(provider_cls, "provider_kind", None) == "command"
