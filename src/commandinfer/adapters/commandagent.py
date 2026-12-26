"""CommandAgent harness adapter for the zero-trust job queue (Phase 1b)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from commandinfer.adapters.base import Invocation, InvocationRequest
from commandinfer.contracts.agent_result import (
    AgentReport,
    AgentResult,
    MeasuredOutcome,
    ResultContractError,
    build_result,
)

COMMANDAGENT_EXECUTION_MODES = ("prompt", "plan-run", "ultra-plan-run")
DEFAULT_EXECUTION_MODE = "prompt"
DEFAULT_PRESET = "commandinfer"
DEFAULT_MAX_ITERATIONS = 40
DEFAULT_BIN = "commandagent"
EVENTS_ENV = "COMMANDAGENT_EVAL_EVENTS"
DEFAULT_EVENTS_PATH = "events.jsonl"
CONFIG_FILE_PATH = ".commandagent/config.toml"
CONFIG_TOML_OPTION = "config_toml"
# Set by a runner that places the config files below the working folder.
CONFIG_PLACED_OPTION = "config_files_placed"


def _non_blank(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _string_sequence(value: Any, label: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise ValueError(f"{label} must be a sequence of strings")
    items = tuple(value)
    if any(not isinstance(item, str) for item in items):
        raise ValueError(f"{label} must contain only strings")
    return items


class CommandAgentAdapter:
    """Build the real ``commandagent`` argv and normalize its result.

    ``prompt`` mode passes the prompt as ``--prompt=<text>`` so a prompt that
    starts with ``-`` stays one data argument.  ``plan-run`` and
    ``ultra-plan-run`` follow the reference invocation in
    ``scripts/swebench_task_runner.py`` and place the prompt after ``--``.
    Events are directed by the ``COMMANDAGENT_EVAL_EVENTS`` environment
    variable.

    The optional ``config_toml`` option is the text of a CommandAgent
    configuration.  It is returned as the config file ``.commandagent/config.toml``,
    which the runner of ``image`` jobs places below the working folder; without the
    option no config file is returned.  Other runners do not place the file where
    CommandAgent looks for it, so the option is refused unless the runner says, with the
    option ``config_files_placed``, that it does.
    """

    harness_name = "commandagent"

    def build_invocation(self, request: InvocationRequest) -> Invocation:
        options = request.options
        if not isinstance(options, Mapping):
            raise ValueError("CommandAgent options must be a mapping")
        workdir = _non_blank(request.workdir, "workdir")
        if not isinstance(request.prompt, str):
            raise ValueError("prompt must be a string")
        execution_mode = options.get("execution_mode", DEFAULT_EXECUTION_MODE)
        if execution_mode not in COMMANDAGENT_EXECUTION_MODES:
            raise ValueError(
                f"execution_mode must be one of {COMMANDAGENT_EXECUTION_MODES}, "
                f"not {execution_mode!r}"
            )
        preset = _non_blank(options.get("preset", DEFAULT_PRESET), "preset")
        max_iterations = _positive_int(
            options.get("max_iterations", DEFAULT_MAX_ITERATIONS), "max_iterations"
        )
        binary = _non_blank(options.get("bin", DEFAULT_BIN), "bin")
        extra_args = _string_sequence(options.get("extra_args", ()), "extra_args")
        events_path = _non_blank(options.get("events_path", DEFAULT_EVENTS_PATH), "events_path")
        chat_timeout = options.get("chat_timeout_secs")
        if chat_timeout is not None:
            chat_timeout = _positive_int(chat_timeout, "chat_timeout_secs")
        config_toml = options.get(CONFIG_TOML_OPTION)
        if config_toml is not None and options.get(CONFIG_PLACED_OPTION) is not True:
            raise ValueError("config_toml is supported only for image jobs")
        config_files = (
            {}
            if config_toml is None
            else {CONFIG_FILE_PATH: _non_blank(config_toml, "config_toml")}
        )

        argv: list[str] = ["--cwd", workdir, "--preset", preset]
        if execution_mode == "prompt":
            argv += ["--prompt=" + request.prompt, "--yes"]
        else:
            argv += [f"--{execution_mode}", "--yes"]
        argv += ["--max-iterations", str(max_iterations)]
        if chat_timeout is not None:
            argv += ["--chat-timeout-secs", str(chat_timeout)]
        if execution_mode == "prompt":
            argv += ["--fresh-session", "--summary-json", *extra_args]
        else:
            argv += ["--summary-json", *extra_args, "--", request.prompt]
        return Invocation(
            argv=(binary, *argv),
            env={EVENTS_ENV: events_path},
            config_files=config_files,
        )

    def normalize_result(self, report: AgentReport, *, measured: MeasuredOutcome) -> AgentResult:
        if not isinstance(measured, MeasuredOutcome):
            raise ResultContractError("measured must be a MeasuredOutcome")
        return build_result(report, measured)


__all__ = [
    "COMMANDAGENT_EXECUTION_MODES",
    "CONFIG_FILE_PATH",
    "CONFIG_PLACED_OPTION",
    "CONFIG_TOML_OPTION",
    "DEFAULT_BIN",
    "DEFAULT_EVENTS_PATH",
    "DEFAULT_EXECUTION_MODE",
    "DEFAULT_MAX_ITERATIONS",
    "DEFAULT_PRESET",
    "EVENTS_ENV",
    "CommandAgentAdapter",
]
