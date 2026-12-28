"""Concurrency per destination and model, from ``concurrency.yaml`` (Issue #108).

The file is separate from ``destinations.yaml`` on purpose: a change there changes
the approval version and invalidates jobs that were already approved.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from commandinfer.config import (
    YAML_SUFFIXES,
    ConfigError,
    get_user_config_dir,
    normalize_runpod_gpu_type,
)

CONCURRENCY_FILENAME = "concurrency.yaml"
CONCURRENCY_VERSION = 1
SOURCE_DEFAULT = "default"
SOURCE_CLI = "--concurrency"
SOURCE_CLI_DOCKER = "--docker-concurrency"
SOURCE_CONFIG_DOCKER = f"{CONCURRENCY_FILENAME}: docker_concurrency"

_MEMORY_PATTERN = re.compile(r"(\d+(?:\.\d+)?) ?(?:([kmgtp])i?)?b?", re.IGNORECASE)


@dataclass(frozen=True)
class ConcurrencyScope:
    """``default`` and ``models`` of one destination, provider or GPU.

    ``key`` is where the scope is written in the file, for messages and summaries.
    """

    key: str
    default: int | None = None
    models: Mapping[str, int] = field(default_factory=dict)

    def lookup(self, model_names: Iterable[str | None]) -> tuple[int, str] | None:
        """Return the value and its key: the first known model name, else the default."""
        for name in model_names:
            if name is not None and name in self.models:
                return self.models[name], f"{self.key}.models.{name}"
        if self.default is not None:
            return self.default, f"{self.key}.default"
        return None


@dataclass(frozen=True)
class ProviderConcurrency:
    scope: ConcurrencyScope
    gpus: Mapping[str, ConcurrencyScope] = field(default_factory=dict)


@dataclass(frozen=True)
class ConcurrencyConfig:
    """Validated ``concurrency.yaml``; the default value means "no file"."""

    docker_concurrency: int | None = None
    destinations: Mapping[str, ConcurrencyScope] = field(default_factory=dict)
    providers: Mapping[str, ProviderConcurrency] = field(default_factory=dict)


@dataclass(frozen=True)
class ConcurrencyDecision:
    """How many attempts may run at once, and what decided it."""

    limit: int
    source: str
    warnings: tuple[str, ...] = ()


class _UniqueKeyLoader(yaml.SafeLoader):
    """A repeated key would silently replace the first value; refuse it."""

    def construct_mapping(self, node: Any, deep: bool = False) -> dict[Any, Any]:
        seen: set[str] = set()
        for key_node, _ in node.value:
            if isinstance(key_node, yaml.ScalarNode):
                if key_node.value in seen:
                    raise yaml.constructor.ConstructorError(
                        None, None, f"duplicate key {key_node.value!r}", key_node.start_mark
                    )
                seen.add(key_node.value)
        return super().construct_mapping(node, deep=deep)


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigError(f"{label} must be an integer of 1 or more")
    return value


def _named_entries(value: Any, label: str) -> dict[str, Any]:
    """Return a mapping with name keys; an empty section is the same as no section."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ConfigError(f"{label} must be a mapping")
    for name in value:
        if not isinstance(name, str) or not name.strip() or name != name.strip():
            raise ConfigError(
                f"{label} has an invalid name {name!r}: use a non-empty string without "
                "surrounding whitespace"
            )
    return dict(value)


def _check_keys(value: Any, allowed: set[str], label: str) -> None:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{label} must be a mapping")
    unknown = sorted(str(key) for key in value if key not in allowed)
    if unknown:
        raise ConfigError(f"{label} has unknown keys: {unknown}")


def _parse_scope(value: Any, key: str, *, extra_keys: Iterable[str] = ()) -> ConcurrencyScope:
    label = f"{CONCURRENCY_FILENAME}: {key}"
    _check_keys(value, {"default", "models", *extra_keys}, label)
    default = None
    if "default" in value:
        default = _positive_int(value["default"], f"{label}.default")
    models = {
        name: _positive_int(limit, f"{label}.models.{name}")
        for name, limit in _named_entries(value.get("models"), f"{label}.models").items()
    }
    return ConcurrencyScope(key=key, default=default, models=models)


def _normalize_gpu(provider: str, gpu_type: str) -> str:
    # Only RunPod has GPU aliases; ``rates.yaml`` treats other providers the same way.
    return normalize_runpod_gpu_type(gpu_type) if provider == "runpod" else gpu_type.strip()


def _parse_provider(name: str, value: Any) -> ProviderConcurrency:
    key = f"providers.{name}"
    scope = _parse_scope(value, key, extra_keys=("gpus",))
    gpus: dict[str, ConcurrencyScope] = {}
    label = f"{CONCURRENCY_FILENAME}: {key}.gpus"
    for gpu_name, entry in _named_entries(value.get("gpus"), label).items():
        gpu_type = _normalize_gpu(name, gpu_name)
        if gpu_type in gpus:
            raise ConfigError(f"{label} names the same GPU twice: {gpu_type!r}")
        gpus[gpu_type] = _parse_scope(entry, f"{key}.gpus.{gpu_name}")
    return ProviderConcurrency(scope=scope, gpus=gpus)


def load_concurrency_config(config_dir: Path | None = None) -> ConcurrencyConfig:
    """Load and validate ``concurrency.yaml``; without the file nothing is configured."""
    base = Path(config_dir).expanduser() if config_dir is not None else get_user_config_dir()
    path = base / CONCURRENCY_FILENAME
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        if path.is_symlink():
            raise ConfigError(f"{path.name}: the symbolic link has no target") from None
        return ConcurrencyConfig()
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        raise ConfigError(f"{path.name}: cannot read file: {reason}") from None
    except UnicodeDecodeError:
        raise ConfigError(f"{path.name}: cannot decode file as UTF-8") from None
    try:
        raw = yaml.load(text, Loader=_UniqueKeyLoader)  # a SafeLoader
    except (yaml.YAMLError, ValueError) as exc:
        raise ConfigError(f"{path.name}: YAML syntax error: {exc}") from None
    _check_keys(raw, {"version", "docker_concurrency", "destinations", "providers"}, path.name)
    version = raw.get("version")
    if type(version) is not int or version != CONCURRENCY_VERSION:
        raise ConfigError(f"{path.name}: version must be {CONCURRENCY_VERSION}")
    docker_concurrency = None
    if "docker_concurrency" in raw:
        docker_concurrency = _positive_int(
            raw["docker_concurrency"], f"{path.name}: docker_concurrency"
        )
    destinations = _named_entries(raw.get("destinations"), f"{path.name}: destinations")
    providers = _named_entries(raw.get("providers"), f"{path.name}: providers")
    return ConcurrencyConfig(
        docker_concurrency=docker_concurrency,
        destinations={
            name: _parse_scope(entry, f"destinations.{name}")
            for name, entry in destinations.items()
        },
        providers={name: _parse_provider(name, entry) for name, entry in providers.items()},
    )


def model_config_name(spec: str | None) -> str | None:
    """Return the config name of a ``--config`` value, which may be a YAML path."""
    if not isinstance(spec, str) or not spec.strip():
        return None
    path = Path(spec.strip())
    return (path.stem if path.suffix.lower() in YAML_SUFFIXES else path.name) or None


def lookup_concurrency(
    config: ConcurrencyConfig,
    *,
    destination_ids: Iterable[str] = (),
    provider: str | None = None,
    gpu_type: str | None = None,
    config_name: str | None = None,
    served_model_name: str | None = None,
) -> tuple[int, str] | None:
    """Return the configured value and its key, or None when nothing matches.

    Pure, so a caller can look again when an instance starts on another GPU.  Each
    destination is tried from the most to the least specific scope; with several
    destinations the smallest value wins.
    """
    model_names = (config_name, served_model_name)
    fallback: list[ConcurrencyScope] = []
    provider_entry = config.providers.get(provider) if provider is not None else None
    if provider is not None and provider_entry is not None:
        if gpu_type is not None:
            gpu_scope = provider_entry.gpus.get(_normalize_gpu(provider, gpu_type))
            if gpu_scope is not None:
                fallback.append(gpu_scope)
        fallback.append(provider_entry.scope)

    found: list[tuple[int, str]] = []
    for destination_id in tuple(destination_ids) or (None,):
        scopes = list(fallback)
        if destination_id is not None and destination_id in config.destinations:
            scopes.insert(0, config.destinations[destination_id])
        for scope in scopes:
            match = scope.lookup(model_names)
            if match is not None:
                found.append(match)
                break
    return min(found, key=lambda item: item[0]) if found else None


def decide_concurrency(
    configured: tuple[int, str] | None,
    *,
    concurrency: int | None,
    docker_concurrency: int | None,
    configured_docker_concurrency: int | None = None,
) -> ConcurrencyDecision:
    """Combine the options with the configured values; an option always wins."""
    warnings: list[str] = []
    if concurrency is not None:
        limit, source = concurrency, SOURCE_CLI
        if configured is not None and concurrency > configured[0]:
            warnings.append(
                f"--concurrency {concurrency} is higher than {configured[0]} from "
                f"{CONCURRENCY_FILENAME}: {configured[1]}; the option is used"
            )
    elif configured is not None:
        limit, source = configured[0], f"{CONCURRENCY_FILENAME}: {configured[1]}"
    else:
        limit, source = 1, SOURCE_DEFAULT
    if docker_concurrency is not None:
        cap, cap_source = docker_concurrency, SOURCE_CLI_DOCKER
    else:
        cap, cap_source = configured_docker_concurrency, SOURCE_CONFIG_DOCKER
    if cap is not None and cap < limit:
        limit, source = cap, cap_source
    return ConcurrencyDecision(limit=limit, source=source, warnings=tuple(warnings))


def parse_memory_bytes(value: str) -> int | None:
    """Return a Docker ``--memory`` value in bytes, or None when it is not understood."""
    match = _MEMORY_PATTERN.fullmatch(value.strip())
    if match is None:
        return None
    unit = (match.group(2) or "").lower()
    return int(float(match.group(1)) * 1024 ** " kmgtp".index(unit or " "))


def memory_warning(limit: int, container_memory: str, docker_memory: int | None) -> str | None:
    """Warn when the containers together may use more memory than Docker has."""
    per_container = parse_memory_bytes(container_memory)
    if per_container is None or docker_memory is None or limit * per_container <= docker_memory:
        return None
    gib = 1024**3
    return (
        f"{limit} containers of {container_memory} may need {limit * per_container / gib:.1f} "
        f"GiB, but Docker has {docker_memory / gib:.1f} GiB; lower the concurrency or give "
        "Docker more memory"
    )


def task_memory_warning(
    limit: int, task_memory: Sequence[int], docker_memory: int | None
) -> str | None:
    """Warn when the ``limit`` largest tasks together may use more memory than Docker has.

    ``task_memory`` holds, for each task with several containers, the most that it may use at
    once (its containers together, or its verifier alone); one-container tasks are left to
    :func:`memory_warning`.
    """
    if docker_memory is None or not task_memory:
        return None
    try:
        largest = sorted(task_memory, reverse=True)[:limit]
        total = sum(largest)
        if total <= docker_memory:
            return None
        gib = 1024**3
        return (
            f"{len(largest)} tasks at once may need {total / gib:.1f} GiB "
            f"(the largest task {largest[0] / gib:.1f} GiB), but Docker has "
            f"{docker_memory / gib:.1f} GiB; lower the concurrency or give Docker more memory"
        )
    except (ArithmeticError, ValueError):
        # A number too large to show leaves the warning out; the drain goes on.
        return None


__all__ = [
    "CONCURRENCY_FILENAME",
    "ConcurrencyConfig",
    "ConcurrencyDecision",
    "ConcurrencyScope",
    "ProviderConcurrency",
    "decide_concurrency",
    "load_concurrency_config",
    "lookup_concurrency",
    "memory_warning",
    "model_config_name",
    "parse_memory_bytes",
    "task_memory_warning",
]
