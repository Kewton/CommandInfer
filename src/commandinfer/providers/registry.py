"""Registry mapping provider names to compute provider classes or factories."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Iterable
from typing import Any

from commandinfer.providers.base import (
    MANAGEMENT_SECRET_ENV_NAMES,
    ComputeProvider,
    ProviderCapabilities,
    ProviderError,
    validate_provider_capabilities,
)

DEFAULT_PROVIDER = "runpod"
DEFAULT_PROVIDER_NAME = DEFAULT_PROVIDER
RESERVED_CHILD_ENV_PREFIX = "COMMANDINFER_"

ProviderEntry = type[ComputeProvider] | Callable[..., ComputeProvider]

_BUILTIN_PROVIDERS: dict[str, tuple[str, str]] = {
    "endpoint": ("commandinfer.providers.endpoint", "EndpointProvider"),
    "runpod": ("commandinfer.providers.runpod", "RunPodProvider"),
}
_BUILTIN_PROVIDER_SECRET_ENVS: dict[str, tuple[str, ...]] = {
    "endpoint": (),
    "runpod": ("RUNPOD_API_KEY", "HF_TOKEN"),
}
_REGISTERED_PROVIDERS: dict[str, ProviderEntry] = {}


class UnknownProviderError(ProviderError, ValueError):
    """Raised when a provider name is not registered."""

    def __init__(self, name: Any) -> None:
        self.provider_name = name
        self.available = available_providers()
        display = repr(name)
        candidates = ", ".join(self.available)
        super().__init__(f"Unknown provider {display}. Available providers: {candidates}")


def _provider_capabilities(provider: Any) -> ProviderCapabilities | None:
    capabilities = getattr(provider, "capabilities", None)
    return capabilities if isinstance(capabilities, ProviderCapabilities) else None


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
    return sorted(set(_BUILTIN_PROVIDERS) | set(_REGISTERED_PROVIDERS))


def builtin_provider_names() -> tuple[str, ...]:
    """Return the statically declared built-in provider names."""
    return tuple(sorted(_BUILTIN_PROVIDERS))


def builtin_secret_env_declarations() -> dict[str, tuple[str, ...]]:
    """Return the statically declared secret env var names for built-in providers."""
    return {name: tuple(names) for name, names in _BUILTIN_PROVIDER_SECRET_ENVS.items()}


def registered_secret_env_names() -> tuple[str, ...]:
    """Return every secret env var name declared by built-in and registered providers.

    Reads registered attributes only; it never imports or instantiates providers.
    """
    names: list[str] = []
    for secret_envs in _BUILTIN_PROVIDER_SECRET_ENVS.values():
        names.extend(secret_envs)
    for provider in _REGISTERED_PROVIDERS.values():
        capabilities = _provider_capabilities(provider)
        if capabilities is not None:
            names.extend(capabilities.secret_env)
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


def get_provider_class(name: str) -> ProviderEntry:
    """Resolve ``name`` to a provider class or factory, or raise with candidates."""
    if not isinstance(name, str) or not name.strip():
        raise UnknownProviderError(name)
    key = name.strip()
    if key in _REGISTERED_PROVIDERS:
        return _REGISTERED_PROVIDERS[key]
    if key in _BUILTIN_PROVIDERS:
        module_name, attr_name = _BUILTIN_PROVIDERS[key]
        module = importlib.import_module(module_name)
        provider = getattr(module, attr_name)
        return provider
    raise UnknownProviderError(name)
