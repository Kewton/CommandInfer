"""Generic command-template CLI harness adapter (Phase 1b)."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from commandinfer.adapters.base import Invocation, InvocationRequest
from commandinfer.contracts.agent_result import (
    AgentReport,
    AgentResult,
    MeasuredOutcome,
    ResultContractError,
    build_result,
)

PLACEHOLDERS = ("prompt", "workdir", "model")
_PLACEHOLDER_RE = re.compile(r"\{(prompt|workdir|model)\}")


class GenericCliAdapter:
    """Run an arbitrary one-shot CLI harness from ``options["command"]``.

    ``command`` must be an argv array of strings, never a shell string.  Only
    the known placeholders ``{prompt}``, ``{workdir}`` and ``{model}`` are
    substituted, in a single pass, so a substituted value that looks like a
    placeholder, a shell metacharacter or a leading ``-`` stays data.
    """

    harness_name = "generic"

    def build_invocation(self, request: InvocationRequest) -> Invocation:
        options = request.options
        if not isinstance(options, Mapping):
            raise ValueError("Generic options must be a mapping")
        command = options.get("command")
        if isinstance(command, (str, bytes, bytearray)) or not isinstance(command, Sequence):
            raise ValueError("command must be a sequence of strings, not a shell string")
        template = tuple(command)
        if not template:
            raise ValueError("command must not be empty")
        if any(not isinstance(part, str) for part in template):
            raise ValueError("command must contain only strings")
        if not template[0].strip():
            raise ValueError("command executable must be a non-empty string")
        if not isinstance(request.prompt, str):
            raise ValueError("prompt must be a string")
        if not isinstance(request.workdir, str) or not request.workdir.strip():
            raise ValueError("workdir must be a non-empty string")
        if request.model is not None and not isinstance(request.model, str):
            raise ValueError("model must be a string or null")

        values = {
            "prompt": request.prompt,
            "workdir": request.workdir,
            "model": "" if request.model is None else request.model,
        }
        argv = tuple(
            _PLACEHOLDER_RE.sub(lambda match: values[match.group(1)], part) for part in template
        )
        extra_env = options.get("env", {})
        if not isinstance(extra_env, Mapping):
            raise ValueError("env must be a mapping of strings")
        env: dict[str, str] = {}
        for key, value in extra_env.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("env keys must be non-empty strings")
            if not isinstance(value, str):
                raise ValueError("env values must be strings")
            env[key] = value
        return Invocation(argv=argv, env=env)

    def normalize_result(self, report: AgentReport, *, measured: MeasuredOutcome) -> AgentResult:
        if not isinstance(measured, MeasuredOutcome):
            raise ResultContractError("measured must be a MeasuredOutcome")
        return build_result(report, measured)


__all__ = ["PLACEHOLDERS", "GenericCliAdapter"]
