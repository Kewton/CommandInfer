"""Registry mapping provider names to compute provider classes or factories."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

from commandinfer.providers.base import ComputeProvider, ProviderError

DEFAULT_PROVIDER = "runpod"
DEFAULT_PROVIDER_NAME = DEFAULT_PROVIDER

ProviderEntry = type[ComputeProvider] | Callable[..., ComputeProvider]

_BUILTIN_PROVIDERS: dict[str, tuple[str, str]] = {
    "runpod": ("commandinfer.providers.runpod", "RunPodProvider"),
}
_REGISTERED_PROVIDERS: dict[str, ProviderEntry] = {}


class UnknownProviderError(ProviderError, ValueError):
    """Raised when a provider name is not registered."""

    def __init__(self, name: Any) -> None:
        self.provider_name = name
        self.available = available_providers()
        display = name if isinstance(name, str) else repr(name)
        candidates = ", ".join(self.available)
        super().__init__(f"Unknown provider {display!r}. Available providers: {candidates}")


def register_provider(name: str, provider: ProviderEntry) -> None:
    """Register a provider class or factory under ``name``."""
    key = name.strip()
    if not key:
        raise ValueError("Provider name must be a non-empty string.")
    _REGISTERED_PROVIDERS[key] = provider


def unregister_provider(name: str) -> None:
    """Remove a registered provider override (built-in providers stay available)."""
    _REGISTERED_PROVIDERS.pop(name.strip(), None)


def available_providers() -> list[str]:
    """Return the sorted list of provider names known to the registry."""
    return sorted(set(_BUILTIN_PROVIDERS) | set(_REGISTERED_PROVIDERS))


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
