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
from collections.abc import Mapping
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
_MISSING = object()
_ENV_NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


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


def _render_tokens(tokens: list[_TemplateToken], values: Mapping[str, str]) -> tuple[str, ...]:
    rendered: list[str] = []
    for token in tokens:
        if token.kind == "placeholder":
            rendered.append(str(values[token.value]))
        else:
            rendered.append(token.value)
    return tuple(rendered)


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
        rendered.extend(_render_tokens(tokens, values))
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
    argv = definition.status if command == "status" else definition.terminate
    return _render_argv(
        argv,
        allowed=INSTANCE_PLACEHOLDERS,
        values={"instance_id": instance_id},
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
            if budget is not None and budget > 0 and definition.hourly_cost_usd is None:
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
        if terminate_on_exit:
            atexit.register(self.terminate_all)

    def secret_env_names(self) -> tuple[str, ...]:
        names = [
            *self._definition.secret_env,
            *self._definition.api_key_env,
            *sorted(self._provisioned_api_key_envs),
        ]
        return tuple(dict.fromkeys(name for name in names if isinstance(name, str) and name))

    def _build_control_env(self) -> dict[str, str]:
        from commandinfer.providers.registry import command_definition_secret_env_names

        env = dict(os.environ)
        strip_names = set(MANAGEMENT_SECRET_ENV_NAMES)
        try:
            strip_names.update(command_definition_secret_env_names(warn=True))
        except Exception:
            pass
        strip_names.difference_update(set(self._definition.secret_env))
        for name in strip_names:
            env.pop(name, None)
        for key, value in self._definition.env.items():
            env[key] = value
        for name in MANAGEMENT_SECRET_ENV_NAMES:
            env.pop(name, None)
        return env

    def _run_control_command(
        self,
        command: str,
        argv: tuple[str, ...] | list[str],
        *,
        timeout: float,
        interactive_provision: bool = False,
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
        forced_stop = False
        interrupted = False
        while True:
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
            try:
                time.sleep(min(0.05, remaining))
            except KeyboardInterrupt:
                if interactive_provision and not interrupted:
                    interrupted = True
                    continue
                if interactive_provision:
                    forced_stop = True
                    _kill_process_group(proc)
                    break
                _kill_process_group(proc)
                try:
                    proc.wait(timeout=2)
                except Exception:
                    pass
                raise

        if proc.poll() is None:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                _kill_process_group(proc)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        out_thread.join(timeout=2)
        err_thread.join(timeout=2)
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
            forced_stop=forced_stop,
            interrupted=interrupted,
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
            f"provider, then remove it from local state with `commandinfer down {instance_id}` "
            "once the definition is restored, or edit the state file manually."
        )

    def _status_confirmation(self, instance_id: str) -> tuple[bool, str]:
        argv = render_instance_argv(self._definition, "status", instance_id=instance_id)
        try:
            result = self._run_control_command(
                "status", argv, timeout=self._definition.timeout_seconds["status"]
            )
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            return False, f"status command failed ({type(exc).__name__})"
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
        print(
            f"[{self._definition.name}] WARNING: {reason}; terminating instance {instance_id}.",
            file=sys.stderr,
        )
        try:
            self.terminate(instance_id)
        except Exception:
            pass

    def terminate_all(self) -> None:
        with self._lock:
            active_ids = list(self._instances)
        for instance_id in active_ids:
            try:
                self.terminate(instance_id)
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

    def _annotate_provision_failure(self, exc: BaseException, instance_id: str) -> BaseException:
        try:
            setattr(exc, "instance_id", instance_id)
            setattr(exc, "provision_cleanup_done", True)
            setattr(exc, "skip_termination", True)
        except Exception:
            pass
        return exc

    def _cleanup_failed_provision(self, instance_id: str, cause: BaseException) -> BaseException:
        try:
            self.terminate(instance_id)
        except TerminationError as term_exc:
            message = (
                f"Provider definition '{self._definition.name}': provision failed after "
                f"instance {instance_id} was created ({cause}); termination could not be "
                f"confirmed. {term_exc}"
            )
            wrapped = TerminationError(message)
            return self._annotate_provision_failure(wrapped, instance_id)
        return self._annotate_provision_failure(cause, instance_id)

    def provision(
        self,
        gpu_type: str,
        model_config: str,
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
                interactive_provision=True,
            )
        except ProviderError:
            raise

        if result.forced_stop:
            raise ProvisionError(
                f"Provider definition '{self._definition.name}': provision was interrupted "
                "twice and stopped. The instance ID is unknown. "
                f"{self._manual_id_guidance()}"
            )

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
            if isinstance(raw_id, str):
                candidate = raw_id.strip()
                if (
                    candidate
                    and not candidate.startswith("-")
                    and candidate == raw_id
                    and not any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in candidate)
                ):
                    instance_id = candidate

        if instance_id is None:
            failure_kind = "timed out" if result.timed_out else "failed"
            if result.output_limit_exceeded:
                failure_kind = "exceeded the output limit"
            elif result.returncode not in (None, 0) and not result.timed_out:
                failure_kind = f"exited with code {result.returncode}"
            raise ProvisionError(
                f"Provider definition '{self._definition.name}': provision command "
                f"{failure_kind} and returned no valid instance_id. {self._manual_id_guidance()}"
            )

        if result.interrupted:
            cleanup_error = self._cleanup_failed_provision(instance_id, KeyboardInterrupt())
            if isinstance(cleanup_error, TerminationError):
                raise cleanup_error
            raise KeyboardInterrupt

        if result.timed_out or result.output_limit_exceeded or result.returncode != 0:
            reason = (
                "exceeded the output limit"
                if result.output_limit_exceeded
                else "timed out"
                if result.timed_out
                else f"exited with code {result.returncode}"
            )
            cause = ProvisionError(
                f"Provider definition '{self._definition.name}': provision command {reason} "
                f"after creating instance {instance_id}."
            )
            raise self._cleanup_failed_provision(instance_id, cause)

        try:
            endpoint_url = payload.get("endpoint_url")
            endpoint = validate_endpoint_url(endpoint_url if isinstance(endpoint_url, str) else "")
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
            instance = InstanceInfo(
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
        except ProviderConfigError as exc:
            raise self._cleanup_failed_provision(instance_id, ProvisionError(str(exc))) from None
        except ProviderError as exc:
            raise self._cleanup_failed_provision(instance_id, exc) from None
        except BaseException as exc:
            raise self._cleanup_failed_provision(instance_id, exc)

        with self._lock:
            self._instances[instance_id] = instance
            self._created_at[instance_id] = instance.created_at
            self._effective_rates[instance_id] = rate_info["effective"]
            self._arm_deadman_timers(instance_id)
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

    def terminate(self, instance_id: str) -> None:
        with self._lock:
            self._cancel_timers(instance_id)
        argv = render_instance_argv(self._definition, "terminate", instance_id=instance_id)
        last_reason = "termination was not confirmed"
        for attempt in range(1, MAX_TERMINATE_ATTEMPTS + 1):
            try:
                self._run_control_command(
                    "terminate",
                    argv,
                    timeout=self._definition.timeout_seconds["terminate"],
                )
            except KeyboardInterrupt:
                raise
            except Exception:
                pass
            confirmed, reason = self._status_confirmation(instance_id)
            if confirmed:
                with self._lock:
                    self._instances.pop(instance_id, None)
                    self._created_at.pop(instance_id, None)
                    self._effective_rates.pop(instance_id, None)
                    self._cancel_timers(instance_id)
                return
            last_reason = reason
            if attempt < MAX_TERMINATE_ATTEMPTS and self._retry_delay_seconds > 0:
                time.sleep(self._retry_delay_seconds)
        raise TerminationError(
            f"Provider definition '{self._definition.name}': failed to confirm termination of "
            f"instance {instance_id} after {MAX_TERMINATE_ATTEMPTS} attempt(s) "
            f"({last_reason}). {self._manual_termination_guidance(instance_id)}"
        )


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
