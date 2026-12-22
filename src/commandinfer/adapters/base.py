"""Harness abstraction for the zero-trust job queue (Phase 0).

An :class:`AgentAdapter` turns a job request into a concrete process invocation
and normalizes the harness output into the shared :mod:`commandinfer.contracts`
result.  The protocol depends only on the standard library and on the local
contract types; it does not implement any real harness.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from commandinfer.contracts.agent_result import AgentReport, AgentResult, MeasuredOutcome


@dataclass(frozen=True)
class InvocationRequest:
    """Everything the runner knows when it asks an adapter to build a command."""

    prompt: str = field(repr=False)
    workdir: str
    model: str | None = None
    options: Mapping[str, Any] = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class Invocation:
    """The process invocation an adapter returns.

    ``argv`` is the argument array (never a shell string), ``env`` holds extra
    environment variables, and ``config_files`` maps a relative path to the file
    content the runner must materialize before starting the process.
    """

    argv: tuple[str, ...] = field(repr=False)
    env: Mapping[str, str] = field(default_factory=dict, repr=False)
    config_files: Mapping[str, str] = field(default_factory=dict, repr=False)


@runtime_checkable
class AgentAdapter(Protocol):
    """A multi-harness adapter.

    ``build_invocation`` returns only startup data.  ``normalize_result`` takes
    the agent's self-report and the runner's measurements as separate arguments
    so measured values can never be overwritten by the agent.
    """

    harness_name: str

    def build_invocation(self, request: InvocationRequest) -> Invocation:
        """Return the argv, environment and config files for one attempt."""
        ...

    def normalize_result(self, report: AgentReport, *, measured: MeasuredOutcome) -> AgentResult:
        """Assemble the v1.0 result from a self-report and trusted measurements."""
        ...


__all__ = [
    "AgentAdapter",
    "Invocation",
    "InvocationRequest",
]
