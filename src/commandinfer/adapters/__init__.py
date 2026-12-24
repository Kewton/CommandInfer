"""Harness adapters for the zero-trust job queue."""

from __future__ import annotations

from collections.abc import Mapping

from commandinfer.adapters.base import AgentAdapter, Invocation, InvocationRequest
from commandinfer.adapters.commandagent import CommandAgentAdapter
from commandinfer.adapters.generic import GenericCliAdapter

ADAPTER_REGISTRY: Mapping[str, type[AgentAdapter]] = {
    "commandagent": CommandAgentAdapter,
    "generic": GenericCliAdapter,
}


class UnknownAdapterError(ValueError):
    """Raised when an agent harness name is not registered."""


def adapter_names() -> tuple[str, ...]:
    return tuple(sorted(ADAPTER_REGISTRY))


def get_adapter(name: str) -> AgentAdapter:
    if not isinstance(name, str) or not name.strip():
        raise UnknownAdapterError("agent harness name must be a non-empty string")
    try:
        factory = ADAPTER_REGISTRY[name.strip()]
    except KeyError:
        raise UnknownAdapterError(
            f"unknown agent harness {name!r}; available: {', '.join(adapter_names())}"
        ) from None
    return factory()


__all__ = [
    "ADAPTER_REGISTRY",
    "AgentAdapter",
    "CommandAgentAdapter",
    "GenericCliAdapter",
    "Invocation",
    "InvocationRequest",
    "UnknownAdapterError",
    "adapter_names",
    "get_adapter",
]
