"""YAML-defined command provider: lifecycle delegated to user CLI scripts."""

from __future__ import annotations

import argparse
import atexit
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import yaml

from commandinfer import DEFAULT_USER_AGENT
from commandinfer.config import (
    apply_vllm_overrides,
    display_path,
    get_user_providers_dir,
    get_user_rates_path,
    load_model_config,
)
from commandinfer.providers.base import (
    MANAGEMENT_SECRET_ENV_NAMES,
    AuthenticationError,
    ComputeProvider,
    HealthCheckTimeoutError,
    InstanceInfo,
    InstanceStatus,
    ProviderCapabilities,
    ProviderConfigError,
    ProviderError,
    ProvisionError,
    TerminationError,
    build_vllm_args,
    validate_inference_key_env_name,
    validate_inference_key_value,
)
from commandinfer.providers.endpoint import validate_endpoint_url

COMMAND_PROVIDER_KIND = "command"
COMMAND_PROVIDER_PREFIX = "command:"
PROVIDER_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")

PROVISION_PLACEHOLDERS = frozenset(
    {
        "gpu_type",
        "model_id",
        "served_model_name",
        "max_runtime_seconds",
        "vllm_args_json",
    }
)
INSTANCE_PLACEHOLDERS = frozenset({"instance_id"})
KNOWN_PLACEHOLDERS = PROVISION_PLACEHOLDERS | INSTANCE_PLACEHOLDERS
COMMAND_NAMES: tuple[str, ...] = ("provision", "status", "terminate")
DEFAULT_TIMEOUT_SECONDS: dict[str, float] = {
    "provision": 600.0,
    "status": 60.0,
    "terminate": 120.0,
}
ALLOWED_DEFINITION_KEYS = frozenset(
    {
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
)
ALLOWED_TIMEOUT_KEYS = frozenset(COMMAND_NAMES)
TERMINATED_STATUS_VALUES = frozenset({"terminated", "not_found"})
DEFAULT_RETRY_DELAY_SECONDS = 2.0
DEFAULT_TERMINATE_RETRY_DELAY_SECONDS = DEFAULT_RETRY_DELAY_SECONDS
DEFAULT_POLL_INTERVAL_SECONDS = 0.5
MAX_TERMINATE_ATTEMPTS = 3
MAX_COMMAND_OUTPUT_BYTES = 1024 * 1024
STREAM_DRAIN_GRACE_SECONDS = 0.25
STREAM_KILL_JOIN_SECONDS = 0.25
INTERRUPT_POLL_SECONDS = 0.05
_MISSING = object()
_ENV_NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class _SigintCounter:
    """Count SIGINT during a guarded interval without raising from the handler."""

    def __init__(self) -> None:
        self._count = 0
        self._previous_handler: Any = None
        self._installed = False

    def _handler(self, signum: int, frame: Any) -> None:
        self._count += 1

    def presses(self) -> int:
        return self._count

    def check_abort(self) -> bool:
        return self.presses() >= 2

    def __enter__(self) -> "_SigintCounter":
        if threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGINT"):
            previous = signal.getsignal(signal.SIGINT)
            if previous is None:
                previous = signal.default_int_handler
            signal.signal(signal.SIGINT, self._handler)
            self._previous_handler = previous
            self._installed = True
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        if self._installed:
            previous = self._previous_handler
            try:
                signal.signal(
                    signal.SIGINT,
                    previous if previous is not None else signal.default_int_handler,
                )
            finally:
                self._installed = False
                self._previous_handler = None
        return False


class _StartupInterruptGuard(_SigintCounter):
    """Startup/record guard that acknowledges the first press while polling."""

    def __init__(self, provider: "CommandProvider") -> None:
        super().__init__()
        self.provider = provider
        self.notified = False

    def check_abort(self) -> bool:
        count = self.presses()
        if count >= 1 and not self.notified:
            self.notified = True
            self.provider._print_startup_interrupt_notice()
        return count >= 2


class _StopInterruptGuard:
    """Count SIGINT for one termination interval and track stop notices/aborts."""

    def __init__(self, provider: "CommandProvider", instance_id: str) -> None:
        self.provider = provider
        self.instance_id = instance_id
        self.counter = _SigintCounter()
        self.notice_printed = False
        self.aborted = False

    def presses(self) -> int:
        return self.counter.presses()

    def __enter__(self) -> "_StopInterruptGuard":
        self.counter.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return self.counter.__exit__(exc_type, exc, tb)

    def check_abort(self) -> bool:
        count = self.counter.presses()
        if count >= 1 and not self.notice_printed:
            self.notice_printed = True
            self.provider._print_stop_confirmation_notice(self.instance_id)
        if count >= 2:
            self.aborted = True
            return True
        return False


def _join_sentences(*parts: str) -> str:
    result = ""
    for raw in parts:
        sentence = str(raw).strip()
        if not sentence:
            continue
        if not result:
            result = sentence
        elif result.endswith((".", "!", "?")):
            result = f"{result} {sentence}"
        else:
            result = f"{result}. {sentence}"
    return result


def _mark_skip_termination(exc: BaseException) -> BaseException:
    try:
        setattr(exc, "skip_termination", True)
    except Exception:
        pass
    return exc


@dataclass(frozen=True)
class CommandDefinition:
    """Validated YAML command provider definition."""

    name: str
    provision: tuple[str, ...]
    status: tuple[str, ...]
    terminate: tuple[str, ...]
    timeout_seconds: dict[str, float]
    hourly_cost_usd: float | None
    secret_env: tuple[str, ...]
    api_key_env: tuple[str, ...]
    env: dict[str, str]


@dataclass(frozen=True)
class _TemplateToken:
    kind: str
    value: str


def _is_valid_instance_id(value: Any) -> bool:
    if not isinstance(value, str) or not value:
        return False
    candidate = value.strip()
    if not candidate or candidate != value or candidate.startswith("-"):
        return False
    return not any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in candidate)


def validate_instance_id(value: Any) -> str:
    if not _is_valid_instance_id(value):
        raise ProviderConfigError(
            "Instance ID must be non-empty, must not contain control characters, "
            "and must not start with '-'."
        )
    return str(value)


@dataclass(frozen=True)
class _CommandResult:
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool = False
    output_limit_exceeded: bool = False
    forced_stop: bool = False
    interrupted: bool = False


def validate_definition_name(name: Any) -> str:
    """Validate a provider definition name before any filesystem access."""
    if not isinstance(name, str) or not name:
        raise ProviderConfigError("Provider definition name must be a non-empty string.")
    if (
        ".." in name
        or "/" in name
        or "\\" in name
        or "\x00" in name
        or not PROVIDER_NAME_PATTERN.fullmatch(name)
    ):
        raise ProviderConfigError(
            f"Invalid provider name {name!r}: provider names must match "
            "'^[a-z0-9][a-z0-9_-]{0,63}$' and must not contain path separators or '..'."
        )
    return name


def command_definition_path(name: str, *, providers_dir: Path | None = None) -> Path:
    validated = validate_definition_name(name)
    directory = providers_dir if providers_dir is not None else get_user_providers_dir()
    return Path(directory) / f"{validated}.yaml"


def _is_path_present(path: Path) -> bool:
    try:
        return path.exists() or path.is_symlink()
    except OSError:
        return False


def _validate_env_name(raw: Any, *, label: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ProviderConfigError(f"{label} must be a non-empty string.")
    name = raw.strip()
    if not _ENV_NAME_PATTERN.fullmatch(name):
        raise ProviderConfigError(f"{label} {name!r} is not a valid environment variable name.")
    return name


def _parse_string_list(raw: Any, *, label: str, allow_single_string: bool) -> tuple[str, ...]:
    if isinstance(raw, str) and allow_single_string:
        values = [raw]
    elif isinstance(raw, list):
        values = raw
    else:
        raise ProviderConfigError(f"{label} must be a list of strings.")
    result: list[str] = []
    for item in values:
        if not isinstance(item, str) or not item.strip():
            raise ProviderConfigError(f"{label} entries must be non-empty strings.")
        result.append(item.strip())
    return tuple(dict.fromkeys(result))


def _parse_command_argv(raw: Any, *, command: str, definition_name: str) -> tuple[str, ...]:
    if not isinstance(raw, list) or not raw:
        raise ProviderConfigError(
            f"Provider definition '{definition_name}': '{command}' must be a non-empty list of "
            "strings."
        )
    argv: list[str] = []
    for item in raw:
        if not isinstance(item, str) or item == "":
            raise ProviderConfigError(
                f"Provider definition '{definition_name}': '{command}' entries must be non-empty "
                "strings."
            )
        argv.append(item)
    return tuple(argv)


def _validate_template(
    text: str,
    *,
    allowed: frozenset[str],
    command: str,
    definition_name: str,
) -> None:
    _parse_template(text, allowed=allowed, command=command, definition_name=definition_name)


def _parse_template(
    text: str,
    *,
    allowed: frozenset[str],
    command: str,
    definition_name: str,
) -> list[_TemplateToken]:
    tokens: list[_TemplateToken] = []
    literal: list[str] = []

    def _flush() -> None:
        if literal:
            tokens.append(_TemplateToken("literal", "".join(literal)))
            literal.clear()

    index = 0
    length = len(text)
    while index < length:
        if text[index] == "{":
            if index + 1 < length and text[index + 1] == "{":
                close = text.find("}}", index + 2)
                if close != -1:
                    inner = text[index + 2 : close]
                    if inner in KNOWN_PLACEHOLDERS:
                        literal.append("{" + inner + "}")
                        index = close + 2
                        continue
            close = text.find("}", index + 1)
            if close != -1:
                inner = text[index + 1 : close]
                if inner in KNOWN_PLACEHOLDERS:
                    if inner not in allowed:
                        raise ProviderConfigError(
                            f"Provider definition '{definition_name}': placeholder "
                            f"'{{{inner}}}' is not allowed in the '{command}' command."
                        )
                    _flush()
                    tokens.append(_TemplateToken("placeholder", inner))
                    index = close + 1
                    continue
        literal.append(text[index])
        index += 1
    _flush()
    return tokens


def _render_tokens(tokens: list[_TemplateToken], values: Mapping[str, str]) -> str:
    rendered: list[str] = []
    for token in tokens:
        if token.kind == "placeholder":
            rendered.append(str(values[token.value]))
        else:
            rendered.append(token.value)
    return "".join(rendered)


def _render_argv(
    argv: tuple[str, ...],
    *,
    allowed: frozenset[str],
    values: Mapping[str, str],
    command: str,
    definition_name: str,
) -> tuple[str, ...]:
    rendered: list[str] = []
    for item in argv:
        tokens = _parse_template(
            item, allowed=allowed, command=command, definition_name=definition_name
        )
        rendered.append(_render_tokens(tokens, values))
    return tuple(rendered)


def _parse_hourly_cost(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProviderConfigError(f"{label} must be a finite non-negative number.")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ProviderConfigError(f"{label} must be a finite non-negative number.")
    return number


def _parse_timeout_value(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProviderConfigError(f"{label} must be a finite positive number.")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ProviderConfigError(f"{label} must be a finite positive number.")
    return number


def parse_command_definition(name: str, data: Mapping[str, Any]) -> CommandDefinition:
    """Validate a parsed YAML mapping into a :class:`CommandDefinition`."""
    validated_name = validate_definition_name(name)
    raw = dict(data)
    kind = raw.get("kind", COMMAND_PROVIDER_KIND)
    if kind != COMMAND_PROVIDER_KIND:
        raise ProviderConfigError(
            f"Provider definition '{validated_name}': unsupported kind {kind!r}; "
            f"only {COMMAND_PROVIDER_KIND!r} is supported."
        )
    unknown = sorted(set(raw) - ALLOWED_DEFINITION_KEYS, key=str)
    if unknown:
        raise ProviderConfigError(
            f"Provider definition '{validated_name}': unknown key(s): {', '.join(map(str, unknown))}."
        )

    command_argvs: dict[str, tuple[str, ...]] = {}
    allowed_by_command = {
        "provision": PROVISION_PLACEHOLDERS,
        "status": INSTANCE_PLACEHOLDERS,
        "terminate": INSTANCE_PLACEHOLDERS,
    }
    for command in COMMAND_NAMES:
        if command not in raw:
            raise ProviderConfigError(
                f"Provider definition '{validated_name}': missing required '{command}' command."
            )
        argv = _parse_command_argv(raw[command], command=command, definition_name=validated_name)
        for item in argv:
            _validate_template(
                item,
                allowed=allowed_by_command[command],
                command=command,
                definition_name=validated_name,
            )
        command_argvs[command] = argv

    timeouts = dict(DEFAULT_TIMEOUT_SECONDS)
    raw_timeouts = raw.get("timeout_seconds")
    if raw_timeouts is not None:
        if not isinstance(raw_timeouts, Mapping):
            raise ProviderConfigError(
                f"Provider definition '{validated_name}': 'timeout_seconds' must be a mapping."
            )
        unknown_timeouts = sorted(
            str(key) for key in raw_timeouts if str(key) not in ALLOWED_TIMEOUT_KEYS
        )
        if unknown_timeouts:
            raise ProviderConfigError(
                f"Provider definition '{validated_name}': unknown timeout_seconds key(s): "
                f"{', '.join(unknown_timeouts)}."
            )
        for key, value in raw_timeouts.items():
            command = str(key)
            timeouts[command] = _parse_timeout_value(
                value,
                label=f"Provider definition '{validated_name}': timeout_seconds.{command}",
            )

    hourly_cost: float | None = None
    if "hourly_cost_usd" in raw:
        hourly_cost = _parse_hourly_cost(
            raw["hourly_cost_usd"],
            label=f"Provider definition '{validated_name}': hourly_cost_usd",
        )

    secret_env: tuple[str, ...] = ()
    if "secret_env" in raw and raw["secret_env"] is not None:
        parsed_secret = _parse_string_list(
            raw["secret_env"],
            label=f"Provider definition '{validated_name}': secret_env",
            allow_single_string=True,
        )
        secret_env = tuple(
            _validate_env_name(item, label=f"Provider definition '{validated_name}': secret_env")
            for item in parsed_secret
        )

    api_key_env: tuple[str, ...] = ()
    if "api_key_env" in raw and raw["api_key_env"] is not None:
        parsed_key_envs = _parse_string_list(
            raw["api_key_env"],
            label=f"Provider definition '{validated_name}': api_key_env",
            allow_single_string=True,
        )
        validated_key_envs: list[str] = []
        for item in parsed_key_envs:
            env_name = validate_inference_key_env_name(item)
            if env_name.startswith("COMMANDINFER_"):
                raise ProviderConfigError(
                    f"Provider definition '{validated_name}': api_key_env {env_name!r} starts "
                    "with COMMANDINFER_ and cannot be stripped from child processes."
                )
            _validate_env_name(
                env_name, label=f"Provider definition '{validated_name}': api_key_env"
            )
            validated_key_envs.append(env_name)
        api_key_env = tuple(dict.fromkeys(validated_key_envs))

    overlap = sorted(set(secret_env) & set(api_key_env))
    if overlap:
        raise ProviderConfigError(
            f"Provider definition '{validated_name}': secret_env and api_key_env must not "
            f"overlap ({', '.join(overlap)})."
        )

    env: dict[str, str] = {}
    raw_env = raw.get("env")
    if raw_env is not None:
        if not isinstance(raw_env, Mapping):
            raise ProviderConfigError(
                f"Provider definition '{validated_name}': 'env' must be a mapping."
            )
        for key, value in raw_env.items():
            env_name = _validate_env_name(
                str(key), label=f"Provider definition '{validated_name}': env key"
            )
            if isinstance(value, (Mapping, list, tuple, set)) or value is None:
                raise ProviderConfigError(
                    f"Provider definition '{validated_name}': env value for {env_name!r} must "
                    "be a scalar."
                )
            env[env_name] = str(value)

    return CommandDefinition(
        name=validated_name,
        provision=command_argvs["provision"],
        status=command_argvs["status"],
        terminate=command_argvs["terminate"],
        timeout_seconds=timeouts,
        hourly_cost_usd=hourly_cost,
        secret_env=secret_env,
        api_key_env=api_key_env,
        env=env,
    )


def load_command_definition(
    name: str,
    *,
    providers_dir: Path | None = None,
    require: bool = True,
) -> CommandDefinition | None:
    """Load and validate ``providers/<name>.yaml`` from the user config directory."""
    validated = validate_definition_name(name)
    directory = providers_dir if providers_dir is not None else get_user_providers_dir()
    yaml_path = Path(directory) / f"{validated}.yaml"
    yml_path = Path(directory) / f"{validated}.yml"
    if not _is_path_present(yaml_path):
        if _is_path_present(yml_path):
            raise ProviderConfigError(
                f"Provider definition '{validated}' must use the .yaml extension; "
                f"found {validated}.yml."
            )
        if require:
            raise FileNotFoundError(f"Provider definition '{validated}' was not found.")
        return None
    label = display_path(yaml_path)
    try:
        with yaml_path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None) or getattr(exc, "context_mark", None)
        if mark is not None:
            raise ProviderConfigError(
                f"Provider definition '{validated}' ({label}): YAML syntax error at line "
                f"{mark.line + 1}, column {mark.column + 1}."
            ) from None
        raise ProviderConfigError(
            f"Provider definition '{validated}' ({label}): YAML syntax error."
        ) from None
    except UnicodeDecodeError:
        raise ProviderConfigError(
            f"Provider definition '{validated}' ({label}): cannot decode file as UTF-8."
        ) from None
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        raise ProviderConfigError(
            f"Provider definition '{validated}' ({label}): cannot read file: {reason}"
        ) from None
    if not isinstance(data, Mapping):
        raise ProviderConfigError(
            f"Provider definition '{validated}' ({label}): must be a YAML mapping."
        )
    return parse_command_definition(validated, data)


def render_provision_argv(
    definition: CommandDefinition,
    *,
    gpu_type: str,
    model_id: str,
    served_model_name: str,
    max_runtime_seconds: str,
    vllm_args_json: str,
) -> tuple[str, ...]:
    values = {
        "gpu_type": gpu_type,
        "model_id": model_id,
        "served_model_name": served_model_name,
        "max_runtime_seconds": max_runtime_seconds,
        "vllm_args_json": vllm_args_json,
    }
    return _render_argv(
        definition.provision,
        allowed=PROVISION_PLACEHOLDERS,
        values=values,
        command="provision",
        definition_name=definition.name,
    )


def render_instance_argv(
    definition: CommandDefinition,
    command: str,
    *,
    instance_id: str,
) -> tuple[str, ...]:
    if command not in ("status", "terminate"):
        raise ValueError(f"Unsupported instance command: {command!r}")
    validated_id = validate_instance_id(instance_id)
    argv = definition.status if command == "status" else definition.terminate
    return _render_argv(
        argv,
        allowed=INSTANCE_PLACEHOLDERS,
        values={"instance_id": validated_id},
        command=command,
        definition_name=definition.name,
    )


def redact_provider_definition_env(definition: CommandDefinition) -> dict[str, str]:
    """Return definition env with every value masked for display."""
    return {key: "***" for key in definition.env}


def warn_definition_rate_usage(definition: CommandDefinition, command: str) -> None:
    """Warn on unknown definition rate and an ignored rates.yaml section."""
    if definition.hourly_cost_usd is None:
        print(
            f"[{command}] WARNING: provider definition '{definition.name}' does not set "
            "hourly_cost_usd; hourly cost is unknown and will use the provision response rate "
            "if one is returned.",
            file=sys.stderr,
        )
    rates_path = get_user_rates_path()
    if not _is_path_present(rates_path):
        return
    try:
        with rates_path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
    except Exception:
        return
    if not isinstance(data, Mapping):
        return
    for raw_key in data:
        if str(raw_key).strip().lower() == definition.name.lower():
            print(
                f"[{command}] WARNING: rates.yaml section '{definition.name}' is ignored for "
                f"command provider '{definition.name}'; hourly costs come only from the "
                "definition's hourly_cost_usd.",
                file=sys.stderr,
            )
            break


def _kill_process_group(proc: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except OSError:
            pass


def _last_nonempty_line(text: str) -> str:
    for line in reversed(text.splitlines()):
        if line.strip():
            return line.strip()
    return ""


class CommandProvider(ComputeProvider):
    """Compute provider whose lifecycle commands come from a YAML definition."""

    provider_kind = COMMAND_PROVIDER_KIND
    definition: CommandDefinition
    definition_name: str
    default_model_config = "qwen3.8-27b"

    @classmethod
    def validate_cli_args(cls, args: argparse.Namespace, subcommand: str) -> None:
        definition = getattr(cls, "definition", None)
        if not isinstance(definition, CommandDefinition):
            raise ProviderConfigError("Command provider definition is missing.")
        if subcommand in ("up", "exec", "batch") and (
            getattr(args, "vllm_api_key", None) is not None
        ):
            raise ProviderConfigError(
                "--vllm-api-key is not supported with command providers; approve the key "
                "environment variable with api_key_env in the definition and export it instead."
            )
        if subcommand == "batch":
            budget = getattr(args, "max_budget_usd", None)
            reuse_requested = bool(
                getattr(args, "reuse", False) or getattr(args, "instance_id", None)
            )
            if (
                not reuse_requested
                and budget is not None
                and budget > 0
                and definition.hourly_cost_usd is None
            ):
                raise ProviderConfigError(
                    f"Command provider '{definition.name}' does not set hourly_cost_usd; "
                    "cannot enforce --max-budget-usd. Set hourly_cost_usd in the definition "
                    "or omit --max-budget-usd."
                )
        if subcommand in ("up", "exec", "batch", "bench"):
            warn_definition_rate_usage(definition, subcommand)

    @classmethod
    def hourly_rate(cls, gpu_type: str, **options: Any) -> float:
        definition = getattr(cls, "definition", None)
        if not isinstance(definition, CommandDefinition):
            return 0.0
        if definition.hourly_cost_usd is None:
            return 0.0
        return float(definition.hourly_cost_usd)

    def __init__(
        self,
        *,
        definition: CommandDefinition | None = None,
        max_runtime_seconds: float | None = 3600.0,
        idle_timeout_seconds: float | None = None,
        vllm_api_key: str | None = None,
        terminate_on_exit: bool = True,
        max_budget_usd: float | None = None,
        requested_max_runtime_seconds: float | None = None,
        terminate_retry_delay_seconds: float | None = None,
        retry_delay_seconds: float | None = None,
        poll_interval: float | None = None,
        http_client: httpx.Client | None = None,
        **_common: Any,
    ) -> None:
        resolved_definition = definition or getattr(type(self), "definition", None)
        if not isinstance(resolved_definition, CommandDefinition):
            raise ProviderConfigError("Command provider requires a loaded definition.")
        if vllm_api_key is not None:
            raise ProviderConfigError(
                "--vllm-api-key is not supported with command providers; approve the key "
                "environment variable with api_key_env in the definition and export it instead."
            )
        if (
            max_budget_usd is not None
            and max_budget_usd > 0
            and resolved_definition.hourly_cost_usd is None
        ):
            raise ProviderConfigError(
                f"Command provider '{resolved_definition.name}' does not set hourly_cost_usd; "
                "cannot enforce --max-budget-usd."
            )
        delay = (
            terminate_retry_delay_seconds
            if terminate_retry_delay_seconds is not None
            else retry_delay_seconds
        )
        if delay is None:
            delay = DEFAULT_TERMINATE_RETRY_DELAY_SECONDS
        try:
            delay_value = float(delay)
        except (TypeError, ValueError):
            raise ProviderConfigError(
                "terminate retry delay must be a non-negative number."
            ) from None
        if not math.isfinite(delay_value) or delay_value < 0:
            raise ProviderConfigError("terminate retry delay must be a non-negative number.")
        poll = DEFAULT_POLL_INTERVAL_SECONDS if poll_interval is None else float(poll_interval)
        if not math.isfinite(poll) or poll <= 0:
            poll = DEFAULT_POLL_INTERVAL_SECONDS

        self._definition = resolved_definition
        self._max_runtime_seconds = max_runtime_seconds
        self._idle_timeout_seconds = idle_timeout_seconds
        self._terminate_on_exit = terminate_on_exit
        self._retry_delay_seconds = delay_value
        self._poll_interval = poll
        self._http_client = http_client
        self._lock = threading.RLock()
        self._instances: dict[str, InstanceInfo] = {}
        self._created_at: dict[str, datetime] = {}
        self._effective_rates: dict[str, float | None] = {}
        self._provisioned_api_key_envs: set[str] = set()
        self._max_runtime_timers: dict[str, threading.Timer] = {}
        self._idle_timers: dict[str, threading.Timer] = {}
        self._terminate_locks: dict[str, threading.Lock] = {}
        self._terminated_ids: set[str] = set()
        self._termination_failures: dict[str, str] = {}
        self._interrupted_ids: set[str] = set()
        self._active_startup_guard: _StartupInterruptGuard | None = None
        self._discarded_ids: set[str] = set()
        self._provision_record_hook: (
            Any  # Callable[[str, Mapping[str, Any]], None] | None
        ) = None
        self._provision_remove_hook: Any = None  # Callable[[str], None] | None
        if terminate_on_exit:
            atexit.register(self.terminate_all)

    def set_provision_record_hooks(
        self,
        on_record: Any,
        on_remove: Any,
    ) -> None:
        self._provision_record_hook = on_record
        self._provision_remove_hook = on_remove

    def discard_provisioned_instance(self, instance_id: str) -> None:
        with self._lock:
            self._discarded_ids.add(instance_id)
            self._instances.pop(instance_id, None)
            self._created_at.pop(instance_id, None)
            self._effective_rates.pop(instance_id, None)
            self._cancel_timers(instance_id)

    def release_handed_off_instance(self, instance_id: str) -> None:
        self.discard_provisioned_instance(instance_id)

    @contextmanager
    def command_startup_guard(self) -> Iterator[_StartupInterruptGuard]:
        active = self._active_startup_guard
        if active is not None:
            yield active
            return
        counter = _StartupInterruptGuard(self)
        self._active_startup_guard = counter
        try:
            with counter:
                yield counter
        finally:
            self._active_startup_guard = None

    def finish_startup_interrupt_guard(
        self,
        instance_id: str,
        guard: _SigintCounter,
    ) -> None:
        presses = guard.presses()
        if presses <= 0:
            return
        if presses >= 2:
            self.discard_provisioned_instance(instance_id)
            self._raise_startup_forced_interrupt(instance_id, None)
        self._cleanup_after_first_interrupt(instance_id)

    def secret_env_names(self) -> tuple[str, ...]:
        names = [
            *self._definition.secret_env,
            *self._definition.api_key_env,
            *sorted(self._provisioned_api_key_envs),
        ]
        return tuple(dict.fromkeys(name for name in names if isinstance(name, str) and name))

    def add_control_strip_secret_env(self, names: tuple[str, ...]) -> None:
        """Also drop these names from control commands (the secret names saved in Python
        provider records handled by the same status or down; a name this definition
        declares in its own secret_env is still passed to it)."""
        extra = getattr(self, "_extra_control_strip_secret_env", ())
        self._extra_control_strip_secret_env = tuple(dict.fromkeys([*extra, *names]))

    def _build_control_env(self) -> dict[str, str]:
        from commandinfer.providers.registry import command_definition_secret_env_names

        env = dict(os.environ)
        strip_names = set(MANAGEMENT_SECRET_ENV_NAMES)
        try:
            strip_names.update(command_definition_secret_env_names(warn=True))
        except Exception:
            pass
        strip_names.update(getattr(self, "_extra_control_strip_secret_env", ()))
        keep_secret_env = set(self._definition.secret_env) - set(self._definition.api_key_env)
        strip_names.difference_update(keep_secret_env)
        strip_names.update(self._definition.api_key_env)
        for name in strip_names:
            env.pop(name, None)
        for key, value in self._definition.env.items():
            env[key] = value
        for name in (*MANAGEMENT_SECRET_ENV_NAMES, *self._definition.api_key_env):
            env.pop(name, None)
        return env

    def _run_control_command(
        self,
        command: str,
        argv: tuple[str, ...] | list[str],
        *,
        timeout: float,
        interrupt_guard: Any = None,
    ) -> _CommandResult:
        env = self._build_control_env()
        try:
            proc = subprocess.Popen(
                list(argv),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                shell=False,
                start_new_session=True,
            )
        except OSError as exc:
            raise ProvisionError(
                f"Provider definition '{self._definition.name}': {command} command could not "
                f"be started ({type(exc).__name__})."
            ) from None

        stdout_chunks: list[bytes] = []
        stderr_chunks: list[bytes] = []
        counts = {"stdout": 0, "stderr": 0}
        lock = threading.Lock()
        overflow = threading.Event()

        def _reader(stream: Any, key: str, chunks: list[bytes]) -> None:
            try:
                while True:
                    data = os.read(stream.fileno(), 65536)
                    if not data:
                        break
                    with lock:
                        used = counts["stdout"] + counts["stderr"]
                        remaining = MAX_COMMAND_OUTPUT_BYTES - used
                        if remaining <= 0 or len(data) > remaining:
                            if remaining > 0:
                                chunks.append(data[:remaining])
                                counts[key] += remaining
                            overflow.set()
                        else:
                            chunks.append(data)
                            counts[key] += len(data)
            except (OSError, ValueError):
                pass
            finally:
                try:
                    stream.close()
                except Exception:
                    pass

        out_thread = threading.Thread(
            target=_reader, args=(proc.stdout, "stdout", stdout_chunks), daemon=True
        )
        err_thread = threading.Thread(
            target=_reader, args=(proc.stderr, "stderr", stderr_chunks), daemon=True
        )
        out_thread.start()
        err_thread.start()

        deadline = time.monotonic() + max(0.0, float(timeout))
        timed_out = False
        aborted = False

        def _abort_requested() -> bool:
            nonlocal aborted
            if interrupt_guard is not None and interrupt_guard.check_abort():
                aborted = True
                return True
            return False

        def _wait_for_process(wait_seconds: float) -> None:
            end_time = time.monotonic() + wait_seconds
            while proc.poll() is None:
                if _abort_requested():
                    _kill_process_group(proc)
                    break
                remaining_wait = end_time - time.monotonic()
                if remaining_wait <= 0:
                    _kill_process_group(proc)
                    break
                try:
                    proc.wait(timeout=min(INTERRUPT_POLL_SECONDS, remaining_wait))
                except subprocess.TimeoutExpired:
                    continue

        while True:
            if _abort_requested():
                _kill_process_group(proc)
                break
            if overflow.is_set():
                _kill_process_group(proc)
                break
            if proc.poll() is not None:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                _kill_process_group(proc)
                break
            time.sleep(min(INTERRUPT_POLL_SECONDS, remaining))

        if proc.poll() is None:
            _wait_for_process(2.0)
            if proc.poll() is None:
                _wait_for_process(1.0)

        def _join_readers(grace: float) -> bool:
            end_time = time.monotonic() + grace
            threads = (out_thread, err_thread)
            while any(thread.is_alive() for thread in threads):
                if _abort_requested():
                    _kill_process_group(proc)
                    return False
                remaining_join = end_time - time.monotonic()
                if remaining_join <= 0:
                    return False
                for thread in threads:
                    if thread.is_alive():
                        thread.join(timeout=min(0.02, max(0.0, remaining_join)))
            return True

        if not _join_readers(STREAM_DRAIN_GRACE_SECONDS):
            _kill_process_group(proc)
            if proc.poll() is None:
                _wait_for_process(1.0)
            _join_readers(STREAM_KILL_JOIN_SECONDS)
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
        with lock:
            stdout_text = b"".join(stdout_chunks).decode("utf-8", errors="replace")
            stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace")
            output_limit = overflow.is_set()
        return _CommandResult(
            returncode=proc.returncode,
            stdout=stdout_text,
            stderr=stderr_text,
            timed_out=timed_out,
            output_limit_exceeded=output_limit,
            forced_stop=aborted,
            interrupted=aborted,
        )

    def _manual_id_guidance(self) -> str:
        return (
            f"Provider definition '{self._definition.name}': the provision response did not "
            "contain a valid instance_id. CommandInfer will not automatically resend the "
            "provision command. Check your cloud provider console manually for resources "
            f"created by definition '{self._definition.name}' and remove any that were created."
        )

    def _manual_termination_guidance(self, instance_id: str) -> str:
        return (
            f"Instance {instance_id} created by provider definition '{self._definition.name}' "
            "could not be confirmed terminated. Manually delete the instance in your cloud "
            "provider, then remove it from local state with "
            f"`commandinfer down {instance_id} --provider "
            f"{COMMAND_PROVIDER_PREFIX}{self._definition.name}` once the definition is "
            "restored, or edit the state file manually."
        )

    def _manual_unrecorded_instance_guidance(self, instance_id: str) -> str:
        return (
            f"Instance {instance_id} created by provider definition '{self._definition.name}' "
            "is not recorded in local state. Manually delete the cloud resource using your "
            "cloud provider's CLI or console and verify that it is gone."
        )

    def _status_confirmation(
        self,
        instance_id: str,
        *,
        interrupt_guard: Any = None,
    ) -> tuple[bool, str]:
        argv = render_instance_argv(self._definition, "status", instance_id=instance_id)
        try:
            result = self._run_control_command(
                "status",
                argv,
                timeout=self._definition.timeout_seconds["status"],
                interrupt_guard=interrupt_guard,
            )
        except Exception as exc:
            return False, f"status command failed ({type(exc).__name__})"
        if interrupt_guard is not None:
            if getattr(interrupt_guard, "aborted", False) or interrupt_guard.check_abort():
                return False, "status check was interrupted"
        if result.timed_out or result.output_limit_exceeded:
            return False, "status command timed out or exceeded the output limit"
        if result.returncode != 0:
            return False, "status command exited non-zero"
        line = _last_nonempty_line(result.stdout)
        if not line:
            return False, "status command produced no output"
        try:
            payload = json.loads(line)
        except Exception:
            return False, "status command returned invalid JSON"
        if not isinstance(payload, Mapping):
            return False, "status command returned a non-object JSON value"
        status_value = payload.get("status")
        if not isinstance(status_value, str) or not status_value.strip():
            return False, "status command returned an invalid status field"
        normalized = status_value.strip().lower()
        if normalized in TERMINATED_STATUS_VALUES:
            return True, normalized
        return False, "status command reported a non-terminated state"

    def _cancel_timers(self, instance_id: str) -> None:
        for registry in (self._max_runtime_timers, self._idle_timers):
            timer = registry.pop(instance_id, None)
            if timer is not None:
                timer.cancel()

    def _arm_deadman_timers(self, instance_id: str) -> None:
        effective_max_runtime = self._max_runtime_seconds
        if effective_max_runtime is not None and effective_max_runtime > 0:
            timer = threading.Timer(
                effective_max_runtime,
                self._force_terminate,
                args=(instance_id, "max_runtime_seconds exceeded"),
            )
            timer.daemon = True
            timer.start()
            self._max_runtime_timers[instance_id] = timer
        self._reset_idle_timer(instance_id)

    def _reset_idle_timer(self, instance_id: str) -> None:
        existing = self._idle_timers.pop(instance_id, None)
        if existing is not None:
            existing.cancel()
        if self._idle_timeout_seconds is not None and self._idle_timeout_seconds > 0:
            timer = threading.Timer(
                self._idle_timeout_seconds,
                self._force_terminate,
                args=(instance_id, "idle_timeout_seconds exceeded"),
            )
            timer.daemon = True
            timer.start()
            self._idle_timers[instance_id] = timer

    def record_activity(self, instance_id: str) -> None:
        with self._lock:
            if instance_id in self._instances:
                self._reset_idle_timer(instance_id)

    def _force_terminate(self, instance_id: str, reason: str) -> None:
        with self._lock:
            if (
                instance_id in self._terminated_ids
                or instance_id in self._termination_failures
                or instance_id in self._interrupted_ids
                or instance_id in self._discarded_ids
            ):
                return
        print(
            f"[{self._definition.name}] WARNING: {reason}; terminating instance {instance_id}.",
            file=sys.stderr,
        )
        try:
            self.terminate(instance_id)
        except KeyboardInterrupt:
            return
        except Exception as exc:
            detail = str(exc).strip() or type(exc).__name__
            if instance_id in detail and (
                "manually" in detail.lower() or "commandinfer down" in detail
            ):
                message = detail
            else:
                message = _join_sentences(detail, self._manual_termination_guidance(instance_id))
            print(
                f"[{self._definition.name}] ERROR: automatic termination failed for instance "
                f"{instance_id}: {message}",
                file=sys.stderr,
            )

    def terminate_all(self) -> None:
        with self._lock:
            active_ids = [
                instance_id
                for instance_id in self._instances
                if instance_id not in self._terminated_ids
                and instance_id not in self._termination_failures
                and instance_id not in self._interrupted_ids
                and instance_id not in self._discarded_ids
            ]
        for instance_id in active_ids:
            try:
                self.terminate(instance_id)
            except KeyboardInterrupt:
                pass
            except Exception:
                pass

    def close(self) -> None:
        self.terminate_all()

    def _resolve_provision_rate(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        definition_rate = self._definition.hourly_cost_usd
        response_rate: float | None = None
        if "hourly_cost_usd" in payload:
            response_rate = _parse_hourly_cost(
                payload.get("hourly_cost_usd"),
                label=(
                    f"Provider definition '{self._definition.name}': provision response "
                    "hourly_cost_usd"
                ),
            )
        if definition_rate is None:
            if response_rate is None:
                return {
                    "effective": None,
                    "known": False,
                    "source": "unknown",
                }
            if response_rate == 0:
                raise ProvisionError(
                    f"Provider definition '{self._definition.name}': provision returned "
                    "hourly_cost_usd 0, which changes the billing class declared by the "
                    "definition (billing enabled, rate unknown)."
                )
            return {
                "effective": float(response_rate),
                "known": True,
                "source": "response",
            }
        expected_billing = definition_rate > 0
        if response_rate is not None:
            if (response_rate > 0) != expected_billing:
                raise ProvisionError(
                    f"Provider definition '{self._definition.name}': provision returned "
                    f"hourly_cost_usd {response_rate:g}, which changes the billing class "
                    f"declared by the definition ({definition_rate:g})."
                )
            if response_rate > definition_rate:
                raise ProvisionError(
                    f"Provider definition '{self._definition.name}': provision returned "
                    f"hourly_cost_usd {response_rate:g}, higher than the definition "
                    f"hourly_cost_usd {definition_rate:g}."
                )
        return {
            "effective": float(definition_rate),
            "known": True,
            "source": "definition" if response_rate is None else "definition_max",
        }

    def _resolve_provision_api_key(
        self, payload: Mapping[str, Any]
    ) -> tuple[str | None, str | None]:
        approved = self._definition.api_key_env
        chosen: str | None = None
        if "api_key_env" in payload:
            raw_name = payload.get("api_key_env")
            candidate = raw_name.strip() if isinstance(raw_name, str) else ""
            if not candidate or candidate not in approved:
                raise ProvisionError(
                    f"Provider definition '{self._definition.name}': provision returned an "
                    "api_key_env that is not approved by the definition's api_key_env."
                )
            chosen = candidate
        elif len(approved) == 1:
            chosen = approved[0]
        elif len(approved) > 1:
            raise ProvisionError(
                f"Provider definition '{self._definition.name}' approves multiple api_key_env "
                "names; the provision response must specify which one to use."
            )
        if chosen is None:
            return None, None
        key_value = os.environ.get(chosen)
        if not key_value:
            raise ProvisionError(
                f"Provider definition '{self._definition.name}': environment variable "
                f"{chosen} named by api_key_env is not set or is empty."
            )
        validate_inference_key_value(key_value)
        self._provisioned_api_key_envs.add(chosen)
        return key_value, chosen

    def _annotate_provision_failure(
        self,
        exc: BaseException,
        instance_id: str,
        *,
        cleanup_done: bool = True,
    ) -> BaseException:
        try:
            setattr(exc, "instance_id", instance_id)
            setattr(exc, "provision_cleanup_done", cleanup_done)
            setattr(exc, "skip_termination", True)
        except Exception:
            pass
        return exc

    def _print_startup_interrupt_notice(self) -> None:
        print(
            f"[{self._definition.name}] Interrupt received; waiting for the provisioning result.",
            file=sys.stderr,
            flush=True,
        )

    def _print_stop_confirmation_notice(self, instance_id: str) -> None:
        print(
            f"[{self._definition.name}] Instance {instance_id}: confirming termination; "
            "press Ctrl+C again to interrupt. 停止を確認しています。もう一度押すと中断します。",
            file=sys.stderr,
            flush=True,
        )

    def _provision_info_payload(
        self,
        payload: Mapping[str, Any] | None,
        *,
        gpu_type: str,
        model_config: str,
        volume_id: str | None,
    ) -> dict[str, Any]:
        approved = self._definition.api_key_env
        api_key_env: str | None = None
        raw_env = payload.get("api_key_env") if isinstance(payload, Mapping) else None
        if isinstance(raw_env, str) and raw_env.strip() in approved:
            api_key_env = raw_env.strip()
        elif len(approved) == 1:
            api_key_env = approved[0]
        return {
            "gpu_type": str(gpu_type),
            "model_config": str(model_config),
            "volume_id": volume_id,
            "hourly_cost_usd": self._definition.hourly_cost_usd,
            "api_key_env": api_key_env,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

    def _record_provision_instance(
        self,
        instance_id: str,
        payload: Mapping[str, Any] | None,
        *,
        gpu_type: str,
        model_config: str,
        volume_id: str | None,
    ) -> bool:
        hook = self._provision_record_hook
        if hook is None:
            return False
        info = self._provision_info_payload(
            payload,
            gpu_type=gpu_type,
            model_config=model_config,
            volume_id=volume_id,
        )
        hook(instance_id, info)
        return True

    def _remove_provision_record(self, instance_id: str) -> None:
        hook = self._provision_remove_hook
        if hook is None:
            return
        try:
            hook(instance_id)
        except Exception as exc:
            reason = str(exc).strip() or type(exc).__name__
            print(
                f"[{self._definition.name}] WARNING: failed to remove state record for "
                f"instance {instance_id}: {reason}",
                file=sys.stderr,
            )

    def _post_id_failure_detail(self, instance_id: str, cause: BaseException) -> str:
        reason = str(cause).strip() or type(cause).__name__
        return (
            f"Provider definition '{self._definition.name}': instance {instance_id} was "
            f"created, but {reason}"
        )

    def _cleanup_provision_instance(
        self,
        instance_id: str,
        cause: BaseException,
    ) -> BaseException:
        summary = self._post_id_failure_detail(instance_id, cause)
        try:
            self.terminate(instance_id)
        except KeyboardInterrupt:
            raise
        except TerminationError as term_exc:
            detail = str(term_exc).strip()
            message = _join_sentences(
                summary,
                f"Termination could not be confirmed: {detail}",
            )
            return self._annotate_provision_failure(
                TerminationError(message), instance_id, cleanup_done=False
            )
        except BaseException as term_exc:
            detail = str(term_exc).strip() or type(term_exc).__name__
            if "commandinfer down" not in detail and "manually" not in detail.lower():
                detail = _join_sentences(detail, self._manual_termination_guidance(instance_id))
            message = _join_sentences(
                summary,
                f"Termination could not be confirmed: {detail}",
            )
            return self._annotate_provision_failure(
                TerminationError(message), instance_id, cleanup_done=False
            )
        self._remove_provision_record(instance_id)
        if self._provision_record_hook is None:
            summary = _join_sentences(
                summary,
                self._manual_unrecorded_instance_guidance(instance_id),
            )
        return self._annotate_provision_failure(
            ProvisionError(summary), instance_id, cleanup_done=True
        )

    def _cleanup_after_first_interrupt(
        self,
        instance_id: str,
        *,
        record_error: BaseException | None = None,
    ) -> None:
        print(
            f"[{self._definition.name}] Interrupt received; confirming termination of "
            f"instance {instance_id}.",
            file=sys.stderr,
            flush=True,
        )
        if record_error is not None:
            reason = str(record_error).strip() or type(record_error).__name__
            print(
                f"[{self._definition.name}] WARNING: failed to record instance "
                f"{instance_id}: {reason}",
                file=sys.stderr,
            )
        try:
            self.terminate(instance_id)
        except KeyboardInterrupt as exc:
            _mark_skip_termination(exc)
            raise
        except TerminationError as term_exc:
            print(f"[{self._definition.name}] ERROR: {term_exc}", file=sys.stderr)
            exc = KeyboardInterrupt()
            _mark_skip_termination(exc)
            raise exc from None
        except Exception as exc:
            detail = str(exc).strip() or type(exc).__name__
            if "commandinfer down" not in detail and "manually" not in detail.lower():
                detail = _join_sentences(detail, self._manual_termination_guidance(instance_id))
            print(f"[{self._definition.name}] ERROR: {detail}", file=sys.stderr)
            exc = KeyboardInterrupt()
            _mark_skip_termination(exc)
            raise exc from None
        self._remove_provision_record(instance_id)
        exc = KeyboardInterrupt()
        _mark_skip_termination(exc)
        raise exc

    def _raise_startup_no_id_interrupt(self, *, forced: bool) -> None:
        reason = "interrupted twice and stopped" if forced else "interrupted"
        message = _join_sentences(
            f"Provider definition '{self._definition.name}': provision was {reason} before a "
            "valid instance_id was returned.",
            self._manual_id_guidance(),
        )
        print(f"[{self._definition.name}] ERROR: {message}", file=sys.stderr, flush=True)
        exc = KeyboardInterrupt()
        _mark_skip_termination(exc)
        raise exc

    def _raise_startup_forced_interrupt(
        self,
        instance_id: str,
        record_error: BaseException | None,
    ) -> None:
        self.discard_provisioned_instance(instance_id)
        if self._provision_record_hook is None or record_error is not None:
            guidance = self._manual_unrecorded_instance_guidance(instance_id)
        else:
            guidance = self._manual_termination_guidance(instance_id)
        fragments = [
            f"Provider definition '{self._definition.name}': provision was interrupted twice "
            f"and stopped after creating instance {instance_id}"
        ]
        if record_error is not None:
            reason = str(record_error).strip() or type(record_error).__name__
            fragments.append(f"Recording the instance also failed: {reason}")
        fragments.append(guidance)
        message = _join_sentences(*fragments)
        print(f"[{self._definition.name}] ERROR: {message}", file=sys.stderr, flush=True)
        exc = KeyboardInterrupt()
        _mark_skip_termination(exc)
        raise exc

    def provision(
        self,
        gpu_type: str,
        model_config: str,
        volume_id: str | None = None,
        vllm_overrides: Mapping[str, Any] | None = None,
    ) -> InstanceInfo:
        active_guard = self._active_startup_guard
        if active_guard is not None:
            return self._provision_with_guard(
                active_guard,
                gpu_type,
                model_config,
                volume_id=volume_id,
                vllm_overrides=vllm_overrides,
            )
        with self.command_startup_guard() as guard:
            return self._provision_with_guard(
                guard,
                gpu_type,
                model_config,
                volume_id=volume_id,
                vllm_overrides=vllm_overrides,
            )

    def _provision_with_guard(
        self,
        guard: _SigintCounter,
        gpu_type: str,
        model_config: str,
        *,
        volume_id: str | None = None,
        vllm_overrides: Mapping[str, Any] | None = None,
    ) -> InstanceInfo:
        cfg = apply_vllm_overrides(load_model_config(model_config), vllm_overrides)
        model_cfg = cfg.get("model", {})
        if not isinstance(model_cfg, Mapping) or not model_cfg.get("id"):
            raise ProvisionError(
                f"Provider definition '{self._definition.name}': model config {model_config!r} "
                "is missing model.id."
            )
        model_id = str(model_cfg.get("id"))
        served_model_name = str(model_cfg.get("served_model_name") or model_id)
        max_runtime = self._max_runtime_seconds
        if max_runtime is None:
            max_runtime = 3600.0
        if isinstance(max_runtime, float) and max_runtime.is_integer():
            max_runtime_text = str(int(max_runtime))
        else:
            max_runtime_text = str(max_runtime)
        vllm_args_json = json.dumps(build_vllm_args(cfg), separators=(",", ":"))
        argv = render_provision_argv(
            self._definition,
            gpu_type=str(gpu_type),
            model_id=model_id,
            served_model_name=served_model_name,
            max_runtime_seconds=max_runtime_text,
            vllm_args_json=vllm_args_json,
        )
        try:
            result = self._run_control_command(
                "provision",
                argv,
                timeout=self._definition.timeout_seconds["provision"],
                interrupt_guard=guard,
            )
        except ProviderError:
            raise

        line = _last_nonempty_line(result.stdout)
        payload: Mapping[str, Any] | None = None
        if line:
            try:
                parsed = json.loads(line)
                if isinstance(parsed, Mapping):
                    payload = parsed
            except Exception:
                payload = None
        instance_id: str | None = None
        if payload is not None:
            raw_id = payload.get("instance_id")
            if _is_valid_instance_id(raw_id):
                instance_id = str(raw_id)

        presses = guard.presses()
        if instance_id is None:
            if presses >= 1:
                self._raise_startup_no_id_interrupt(forced=presses >= 2)
            failure_kind = "timed out" if result.timed_out else "failed"
            if result.output_limit_exceeded:
                failure_kind = "exceeded the output limit"
            elif result.returncode not in (None, 0) and not result.timed_out:
                failure_kind = f"exited with code {result.returncode}"
            raise ProvisionError(
                f"Provider definition '{self._definition.name}': provision command "
                f"{failure_kind} and returned no valid instance_id. {self._manual_id_guidance()}"
            )

        record_error: BaseException | None = None
        try:
            self._record_provision_instance(
                instance_id,
                payload,
                gpu_type=str(gpu_type),
                model_config=str(model_config),
                volume_id=volume_id,
            )
        except BaseException as rec_exc:
            if getattr(rec_exc, "skip_termination", False):
                self.discard_provisioned_instance(instance_id)
                raise
            record_error = rec_exc

        presses = guard.presses()
        if presses >= 2:
            self._raise_startup_forced_interrupt(instance_id, record_error)
        if presses >= 1:
            self._cleanup_after_first_interrupt(instance_id, record_error=record_error)

        if record_error is not None:
            raise self._cleanup_provision_instance(instance_id, record_error)

        if result.timed_out or result.output_limit_exceeded or result.returncode != 0:
            reason = (
                "exceeded the output limit"
                if result.output_limit_exceeded
                else "timed out"
                if result.timed_out
                else f"exited with code {result.returncode}"
            )
            cause = ProvisionError(
                f"provision command {reason} after creating instance {instance_id}."
            )
            raise self._cleanup_provision_instance(instance_id, cause)

        def _build_instance() -> tuple[InstanceInfo, dict[str, Any]]:
            endpoint = self._validate_provision_endpoint(payload.get("endpoint_url"))
            rate_info = self._resolve_provision_rate(payload)
            api_key, api_key_env = self._resolve_provision_api_key(payload)
            metadata: dict[str, Any] = {
                "api_key_env": api_key_env,
                "hourly_rate_known": rate_info["known"],
                "hourly_rate_usd": rate_info["effective"],
                "hourly_rate_source": rate_info["source"],
                "served_model_name": served_model_name,
            }
            if vllm_overrides and any(value is not None for value in vllm_overrides.values()):
                metadata["vllm_overrides"] = {
                    key: value for key, value in vllm_overrides.items() if value is not None
                }
            hourly_cost = (
                float(rate_info["effective"]) if rate_info["effective"] is not None else 0.0
            )
            built = InstanceInfo(
                instance_id=instance_id,
                endpoint_url=endpoint.base_url,
                provider=self.name,
                gpu_type=str(gpu_type),
                model_config=str(model_config),
                hourly_cost_usd=hourly_cost,
                created_at=datetime.now(timezone.utc),
                volume_id=volume_id,
                api_key=api_key,
                status=InstanceStatus.STARTING,
                metadata=metadata,
            )
            return built, rate_info

        try:
            instance, rate_info = _build_instance()
        except ProviderConfigError as exc:
            presses = guard.presses()
            if presses >= 2:
                self._raise_startup_forced_interrupt(instance_id, record_error)
            if presses >= 1:
                self._cleanup_after_first_interrupt(instance_id, record_error=record_error)
            raise self._cleanup_provision_instance(instance_id, ProvisionError(str(exc))) from None
        except ProviderError as exc:
            presses = guard.presses()
            if presses >= 2:
                self._raise_startup_forced_interrupt(instance_id, record_error)
            if presses >= 1:
                self._cleanup_after_first_interrupt(instance_id, record_error=record_error)
            raise self._cleanup_provision_instance(instance_id, exc) from None
        except BaseException as exc:
            presses = guard.presses()
            if presses >= 2:
                self._raise_startup_forced_interrupt(instance_id, record_error)
            if presses >= 1:
                self._cleanup_after_first_interrupt(instance_id, record_error=record_error)
            raise self._cleanup_provision_instance(instance_id, exc)

        presses = guard.presses()
        if presses >= 2:
            self._raise_startup_forced_interrupt(instance_id, record_error)
        if presses >= 1:
            self._cleanup_after_first_interrupt(instance_id, record_error=record_error)

        with self._lock:
            self._instances[instance_id] = instance
            self._created_at[instance_id] = instance.created_at
            self._effective_rates[instance_id] = rate_info["effective"]
            self._arm_deadman_timers(instance_id)
        presses = guard.presses()
        if presses >= 2:
            self._raise_startup_forced_interrupt(instance_id, record_error)
        if presses >= 1:
            self._cleanup_after_first_interrupt(instance_id, record_error=record_error)
        return instance

    def wait_until_ready(self, instance_id: str, timeout: int = 180) -> str:
        with self._lock:
            instance = self._instances.get(instance_id)
        if instance is None:
            raise ProviderError(
                f"Provider definition '{self._definition.name}': unknown instance {instance_id}."
            )
        endpoint = validate_endpoint_url(instance.endpoint_url)
        models_url = f"{endpoint.base_url.rstrip('/')}/models"
        headers = {"User-Agent": DEFAULT_USER_AGENT}
        if instance.api_key:
            headers["Authorization"] = f"Bearer {instance.api_key}"
        owns_client = self._http_client is None
        client_kwargs: dict[str, Any] = {
            "follow_redirects": False,
            "timeout": 10.0,
        }
        if endpoint.is_local:
            client_kwargs["trust_env"] = False
        client = self._http_client or httpx.Client(**client_kwargs)
        deadline = time.monotonic() + max(0.0, float(timeout))
        last_reason = "no response"
        try:
            while True:
                remaining = deadline - time.monotonic()
                request_timeout = min(10.0, max(0.05, remaining))
                response: httpx.Response | None = None
                try:
                    response = client.get(
                        models_url,
                        headers=headers,
                        timeout=request_timeout,
                        follow_redirects=False,
                    )
                except httpx.TimeoutException:
                    last_reason = "request timed out"
                except httpx.HTTPError:
                    last_reason = "connection error"
                if response is not None:
                    status_code = response.status_code
                    if status_code == 200:
                        with self._lock:
                            if instance_id in self._instances:
                                self._instances[instance_id].status = InstanceStatus.READY
                                self._reset_idle_timer(instance_id)
                        return instance.endpoint_url
                    if status_code in (401, 403):
                        raise AuthenticationError(
                            f"Provider definition '{self._definition.name}': endpoint rejected "
                            f"authentication (HTTP {status_code}); check the api_key_env variable."
                        )
                    if 300 <= status_code < 400:
                        raise ProviderError(
                            f"Provider definition '{self._definition.name}': endpoint returned "
                            f"a redirect (HTTP {status_code}); redirects are not followed."
                        )
                    last_reason = f"HTTP {status_code}"
                if time.monotonic() >= deadline:
                    break
                sleep_for = min(self._poll_interval, max(0.0, deadline - time.monotonic()))
                if sleep_for > 0:
                    time.sleep(sleep_for)
            raise HealthCheckTimeoutError(
                f"Provider definition '{self._definition.name}': instance {instance_id} did "
                f"not become ready within {timeout}s ({last_reason})."
            )
        finally:
            if owns_client:
                client.close()

    def get_cost_estimate(self, instance_id: str) -> float:
        with self._lock:
            rate = self._effective_rates.get(instance_id, _MISSING)
            created_at = self._created_at.get(instance_id)
        if rate is _MISSING:
            definition_rate = self._definition.hourly_cost_usd
            rate = definition_rate
        if rate is None:
            raise ProviderError(
                f"Provider definition '{self._definition.name}': hourly cost for instance "
                f"{instance_id} is unknown."
            )
        if float(rate) == 0.0:
            return 0.0
        if created_at is None:
            with self._lock:
                created_at = self._created_at.setdefault(instance_id, datetime.now(timezone.utc))
        elapsed = max(0.0, (datetime.now(timezone.utc) - created_at).total_seconds())
        return round((elapsed / 3600.0) * float(rate), 6)

    def _get_terminate_lock(self, instance_id: str) -> threading.Lock:
        with self._lock:
            return self._terminate_locks.setdefault(instance_id, threading.Lock())

    def _validate_provision_endpoint(self, raw_endpoint: Any) -> Any:
        if not isinstance(raw_endpoint, str) or not raw_endpoint.strip():
            raise ProvisionError(
                f"Provider definition '{self._definition.name}': provision response "
                "endpoint_url is missing or invalid."
            )
        try:
            return validate_endpoint_url(raw_endpoint)
        except ProviderConfigError:
            raise ProvisionError(
                f"Provider definition '{self._definition.name}': provision response "
                "endpoint_url is invalid; use https for remote hosts or http only for "
                "localhost, 127.0.0.1, ::1, or host.docker.internal."
            ) from None

    def _raise_stop_interrupted(self, instance_id: str) -> None:
        guidance = self._manual_termination_guidance(instance_id)
        message = _join_sentences(
            f"Provider definition '{self._definition.name}': termination of instance "
            f"{instance_id} was interrupted",
            guidance,
        )
        print(f"[{self._definition.name}] ERROR: {message}", file=sys.stderr, flush=True)
        with self._lock:
            self._instances.pop(instance_id, None)
            self._created_at.pop(instance_id, None)
            self._effective_rates.pop(instance_id, None)
            self._cancel_timers(instance_id)
            self._interrupted_ids.add(instance_id)
            self._termination_failures[instance_id] = message
        exc = KeyboardInterrupt()
        _mark_skip_termination(exc)
        raise exc

    def _wait_retry(self, seconds: float, guard: _StopInterruptGuard) -> bool:
        end_time = time.monotonic() + max(0.0, float(seconds))
        while True:
            if guard.check_abort():
                return True
            remaining = end_time - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(INTERRUPT_POLL_SECONDS, remaining))

    def terminate(self, instance_id: str) -> None:
        validated_id = validate_instance_id(instance_id)
        terminate_lock = self._get_terminate_lock(validated_id)
        with _StopInterruptGuard(self, validated_id) as guard:
            lock_acquired = False
            try:
                while not terminate_lock.acquire(timeout=INTERRUPT_POLL_SECONDS):
                    if guard.check_abort():
                        self._raise_stop_interrupted(validated_id)
                lock_acquired = True
                with self._lock:
                    if validated_id in self._discarded_ids or validated_id in self._terminated_ids:
                        return
                    if validated_id in self._interrupted_ids:
                        exc = KeyboardInterrupt()
                        _mark_skip_termination(exc)
                        raise exc
                    if validated_id in self._termination_failures:
                        raise TerminationError(self._termination_failures[validated_id])
                    self._cancel_timers(validated_id)
                argv = render_instance_argv(self._definition, "terminate", instance_id=validated_id)
                last_reason = "termination was not confirmed"
                for attempt in range(1, MAX_TERMINATE_ATTEMPTS + 1):
                    if guard.check_abort():
                        self._raise_stop_interrupted(validated_id)
                    try:
                        self._run_control_command(
                            "terminate",
                            argv,
                            timeout=self._definition.timeout_seconds["terminate"],
                            interrupt_guard=guard,
                        )
                    except Exception:
                        pass
                    if guard.aborted or guard.check_abort():
                        self._raise_stop_interrupted(validated_id)
                    try:
                        confirmed, reason = self._status_confirmation(
                            validated_id,
                            interrupt_guard=guard,
                        )
                    except Exception:
                        confirmed, reason = False, "status command failed"
                    if guard.aborted or guard.check_abort():
                        self._raise_stop_interrupted(validated_id)
                    if confirmed:
                        with self._lock:
                            self._instances.pop(validated_id, None)
                            self._created_at.pop(validated_id, None)
                            self._effective_rates.pop(validated_id, None)
                            self._cancel_timers(validated_id)
                            self._terminated_ids.add(validated_id)
                            self._termination_failures.pop(validated_id, None)
                            self._interrupted_ids.discard(validated_id)
                        return
                    last_reason = reason
                    if attempt < MAX_TERMINATE_ATTEMPTS:
                        if self._retry_delay_seconds > 0:
                            if self._wait_retry(self._retry_delay_seconds, guard):
                                self._raise_stop_interrupted(validated_id)
                        elif guard.check_abort():
                            self._raise_stop_interrupted(validated_id)
                message = _join_sentences(
                    f"Provider definition '{self._definition.name}': failed to confirm "
                    f"termination of instance {validated_id} after "
                    f"{MAX_TERMINATE_ATTEMPTS} attempt(s) ({last_reason}).",
                    self._manual_termination_guidance(validated_id),
                )
                with self._lock:
                    self._instances.pop(validated_id, None)
                    self._created_at.pop(validated_id, None)
                    self._effective_rates.pop(validated_id, None)
                    self._cancel_timers(validated_id)
                    self._termination_failures[validated_id] = message
                raise TerminationError(message)
            finally:
                if lock_acquired:
                    terminate_lock.release()


def command_provider_class(definition: CommandDefinition) -> type[CommandProvider]:
    """Build a provider class bound to a validated YAML definition."""
    capabilities = ProviderCapabilities(
        billing=definition.hourly_cost_usd is None or definition.hourly_cost_usd > 0,
        watchdog=True,
        volumes=False,
        managed_lifecycle=True,
        default_concurrency=16,
        secret_env=tuple(dict.fromkeys([*definition.secret_env, *definition.api_key_env])),
    )
    record_name = f"{COMMAND_PROVIDER_PREFIX}{definition.name}"
    attrs = {
        "name": definition.name,
        "definition": definition,
        "definition_name": definition.name,
        "provider_kind": COMMAND_PROVIDER_KIND,
        "provider_key": record_name,
        "record_provider_name": record_name,
        "capabilities": capabilities,
        "default_model_config": "qwen3.8-27b",
        "__module__": __name__,
    }
    return type(f"CommandProvider_{definition.name}", (CommandProvider,), attrs)
