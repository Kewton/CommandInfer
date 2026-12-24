"""Connect-only compute provider for an already-running OpenAI-compatible endpoint."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import httpx

from commandinfer import DEFAULT_USER_AGENT
from commandinfer.providers.base import (
    AuthenticationError,
    ComputeProvider,
    HealthCheckTimeoutError,
    InstanceInfo,
    InstanceStatus,
    ProviderCapabilities,
    ProviderConfigError,
    ProviderError,
    load_model_config,
    validate_inference_key_env_name,
    validate_inference_key_value,
)
from commandinfer.vllm_proxy import LOCAL_UPSTREAM_HOSTS

ENDPOINT_PROVIDER_NAME = "endpoint"
DEFAULT_SAFE_CONTEXT_LENGTH = 32768
DEFAULT_MODELS_CHECK_TIMEOUT = 10.0
MAX_LISTED_MODEL_IDS = 20
MAX_MODEL_ID_DISPLAY_LENGTH = 100
RESERVED_CHILD_ENV_PREFIX = "COMMANDINFER_"
LOCAL_START_HINT = "omlx serve --model-dir <dir> --port {port}"

_SERVING_ONLY_OPTIONS: tuple[tuple[str, str, str], ...] = (
    ("vllm_api_key", "--vllm-api-key", "--endpoint-api-key-env"),
    ("max_model_len", "--max-model-len", "--context-length"),
    ("max_num_seqs", "--max-num-seqs", "the server's own configuration"),
    ("gpu", "--gpu", "the server's own configuration"),
    ("idle_timeout", "--idle-timeout", "the server's own configuration"),
)


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer value: {value!r}") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"value must be a positive integer, got {parsed}")
    return parsed


@dataclass(frozen=True)
class EndpointURL:
    """Validated, normalized OpenAI-compatible endpoint target."""

    scheme: str
    host: str
    port: int
    base_url: str
    is_local: bool


@dataclass(frozen=True)
class EndpointSettings:
    """Resolved endpoint URL, credentials, model name, and context settings."""

    endpoint: EndpointURL
    api_key_env: str | None
    api_key: str | None
    served_model_name: str
    context_length: int
    context_source: str
    model_config: str | None
    config: dict[str, Any]


def _is_control_char(ch: str) -> bool:
    return ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F


def _contains_control_or_whitespace(value: str) -> bool:
    return any(ch.isspace() or _is_control_char(ch) for ch in value)


def _format_host_port(host: str, port: int) -> str:
    host_fmt = f"[{host}]" if ":" in host else host
    return f"{host_fmt}:{port}"


_PATH_ALLOWED_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._~-/"
)


def validate_endpoint_url(raw_url: str | None) -> EndpointURL:
    """Validate ``--endpoint-url`` and normalize its trailing ``/v1``."""
    if raw_url is None or not isinstance(raw_url, str) or not raw_url:
        raise ProviderConfigError("--endpoint-url is required for the endpoint provider.")
    if _contains_control_or_whitespace(raw_url):
        raise ProviderConfigError(
            "--endpoint-url contains invalid whitespace or control characters."
        )
    url = raw_url.strip()
    try:
        parsed = urlsplit(url)
    except ValueError:
        raise ProviderConfigError("--endpoint-url is not a valid URL.") from None

    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise ProviderConfigError("--endpoint-url must use http or https.")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ProviderConfigError("--endpoint-url is missing a valid hostname.")
    if (
        any(ch in host for ch in "/\\@?#%")
        or any(_is_control_char(ch) for ch in host)
        or host.isspace()
    ):
        raise ProviderConfigError("--endpoint-url is missing a valid hostname.")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ProviderConfigError("--endpoint-url must not embed credentials.")
    if parsed.query or parsed.fragment or "?" in url or "#" in url:
        raise ProviderConfigError("--endpoint-url must not include query parameters or fragments.")
    raw_path = parsed.path
    if any(ch not in _PATH_ALLOWED_CHARS for ch in raw_path):
        raise ProviderConfigError("--endpoint-url path contains disallowed characters.")
    if any(segment in (".", "..") for segment in raw_path.split("/")):
        raise ProviderConfigError("--endpoint-url path must not contain . or .. segments.")
    if parsed.netloc.endswith(":"):
        raise ProviderConfigError("--endpoint-url has an invalid port.")
    try:
        port = parsed.port
    except ValueError:
        raise ProviderConfigError("--endpoint-url has an invalid port.") from None
    if port is None:
        port = 443 if scheme == "https" else 80
    if port <= 0 or port > 65535:
        raise ProviderConfigError("--endpoint-url has an invalid port.")

    is_local = host in LOCAL_UPSTREAM_HOSTS
    if scheme == "http" and not is_local:
        raise ProviderConfigError(
            "Plain http --endpoint-url is allowed only for localhost, 127.0.0.1, ::1, "
            "or host.docker.internal; use https for other hosts."
        )

    path = raw_path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-3].rstrip("/")
    if path and not path.startswith("/"):
        raise ProviderConfigError("--endpoint-url has an invalid path.")

    host_fmt = f"[{host}]" if ":" in host else host
    default_port = 443 if scheme == "https" else 80
    netloc = host_fmt if port == default_port else f"{host_fmt}:{port}"
    base_url = f"{scheme}://{netloc}{path}/v1"
    return EndpointURL(
        scheme=scheme,
        host=host,
        port=port,
        base_url=base_url,
        is_local=is_local,
    )


def endpoint_allows_local_upstream(endpoint_url: str) -> bool:
    """Return True only when the endpoint hostname exactly matches a local host."""
    if not isinstance(endpoint_url, str) or _contains_control_or_whitespace(endpoint_url):
        return False
    try:
        parsed = urlsplit(endpoint_url.strip())
    except ValueError:
        return False
    host = (parsed.hostname or "").strip().lower()
    return bool(host) and host in LOCAL_UPSTREAM_HOSTS


def _sanitize_display(text: str, max_len: int = MAX_MODEL_ID_DISPLAY_LENGTH) -> str:
    cleaned = "".join(ch for ch in str(text) if not _is_control_char(ch))
    if len(cleaned) > max_len:
        return cleaned[:max_len] + "..."
    return cleaned


def _format_model_list(model_ids: list[str]) -> str:
    if not model_ids:
        return "(none)"
    shown = [_sanitize_display(model_id) for model_id in model_ids[:MAX_LISTED_MODEL_IDS]]
    suffix = ""
    if len(model_ids) > MAX_LISTED_MODEL_IDS:
        suffix = f" (+{len(model_ids) - MAX_LISTED_MODEL_IDS} more)"
    return ", ".join(shown) + suffix


def resolve_endpoint_settings(args: argparse.Namespace) -> EndpointSettings:
    """Resolve and validate endpoint settings from parsed CLI arguments."""
    endpoint = validate_endpoint_url(getattr(args, "endpoint_url", None))

    config_arg = getattr(args, "config", None)
    served_arg = getattr(args, "served_model_name", None)
    model_alias = getattr(args, "model", None)
    if served_arg is not None and model_alias is not None and served_arg != model_alias:
        raise ProviderConfigError("--model and --served-model-name must match when both are given.")
    served_override = served_arg if served_arg is not None else model_alias
    if served_override is not None:
        if not isinstance(served_override, str) or not served_override.strip():
            raise ProviderConfigError("--served-model-name must be a non-empty string.")
        served_override = served_override.strip()

    loaded_config: dict[str, Any] | None = None
    if config_arg is not None:
        if not isinstance(config_arg, str) or not config_arg.strip():
            raise ProviderConfigError("--config must be a non-empty value.")
        try:
            loaded_config = load_model_config(config_arg)
        except (FileNotFoundError, ValueError) as exc:
            raise ProviderConfigError(f"Model config could not be loaded: {exc}") from None

    if served_override is not None:
        served_model_name = served_override
    elif loaded_config is not None:
        model_section = loaded_config.get("model")
        model_data = model_section if isinstance(model_section, Mapping) else {}
        raw_served = model_data.get("served_model_name") or model_data.get("id")
        if not isinstance(raw_served, str) or not raw_served.strip():
            raise ProviderConfigError(
                "Model config has no model.served_model_name or model.id; pass --served-model-name."
            )
        served_model_name = raw_served.strip()
    else:
        raise ProviderConfigError(
            "--served-model-name is required when --config is not specified "
            "with the endpoint provider."
        )

    context_arg = getattr(args, "context_length", None)
    if context_arg is not None:
        if isinstance(context_arg, bool) or not isinstance(context_arg, int) or context_arg <= 0:
            raise ProviderConfigError("--context-length must be a positive integer.")
        context_length = int(context_arg)
        context_source = "argument"
    elif loaded_config is not None:
        vllm_section = loaded_config.get("vllm")
        vllm_data = vllm_section if isinstance(vllm_section, Mapping) else {}
        raw_len = vllm_data.get("max_model_len")
        if isinstance(raw_len, int) and not isinstance(raw_len, bool) and raw_len > 0:
            context_length = raw_len
        else:
            context_length = DEFAULT_SAFE_CONTEXT_LENGTH
        context_source = "config"
    else:
        context_length = DEFAULT_SAFE_CONTEXT_LENGTH
        context_source = "default"

    env_name_raw = getattr(args, "endpoint_api_key_env", None)
    api_key_env: str | None = None
    api_key: str | None = None
    if env_name_raw is not None:
        if not isinstance(env_name_raw, str):
            raise ProviderConfigError("--endpoint-api-key-env must be a string.")
        api_key_env = validate_inference_key_env_name(env_name_raw)
        if api_key_env.startswith(RESERVED_CHILD_ENV_PREFIX):
            raise ProviderConfigError(
                f"{api_key_env} starts with {RESERVED_CHILD_ENV_PREFIX} and cannot be used "
                "with --endpoint-api-key-env because child processes would not have it removed."
            )
        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise ProviderConfigError(
                f"--endpoint-api-key-env names {api_key_env}, but that environment variable "
                "is not set or is empty."
            )
        validate_inference_key_value(api_key)

    config: dict[str, Any] = dict(loaded_config) if loaded_config is not None else {}
    model_section = config.get("model")
    model_data = dict(model_section) if isinstance(model_section, Mapping) else {}
    model_data.setdefault("id", served_model_name)
    model_data["served_model_name"] = served_model_name
    config["model"] = model_data
    vllm_section = config.get("vllm")
    vllm_data = dict(vllm_section) if isinstance(vllm_section, Mapping) else {}
    vllm_data["max_model_len"] = context_length
    config["vllm"] = vllm_data

    return EndpointSettings(
        endpoint=endpoint,
        api_key_env=api_key_env,
        api_key=api_key,
        served_model_name=served_model_name,
        context_length=context_length,
        context_source=context_source,
        model_config=config_arg if config_arg is not None else None,
        config=config,
    )


def validate_endpoint_cli_args(args: argparse.Namespace, subcommand: str) -> None:
    """Validate endpoint arguments before any network activity (exit 2 on failure)."""
    if subcommand in ("up", "down", "status"):
        raise ProviderConfigError(
            f"endpoint does not manage servers (does not start, stop, or restart them); "
            f"{subcommand} is not supported. Start the OpenAI-compatible server yourself "
            "and use exec, batch, or bench."
        )
    if subcommand in ("exec", "batch"):
        if getattr(args, "reuse", False) or getattr(args, "instance_id", None):
            raise ProviderConfigError(
                "--reuse and --instance-id cannot be used with the endpoint provider; "
                "endpoint connects to an already running server."
            )
    if subcommand == "bench":
        if getattr(args, "base_url", None) is not None:
            raise ProviderConfigError(
                "--base-url cannot be combined with --provider endpoint; use --endpoint-url."
            )
        if getattr(args, "provision", False):
            raise ProviderConfigError(
                "--provision cannot be used with --provider endpoint; "
                "endpoint connects to an already running server."
            )
        sweep_raw = getattr(args, "sweep", None)
        if sweep_raw is not None:
            if not isinstance(sweep_raw, str):
                raise ProviderConfigError("Invalid --sweep specification.")
            try:
                sweep_levels = [int(part.strip()) for part in sweep_raw.split(",") if part.strip()]
            except ValueError:
                raise ProviderConfigError("Invalid --sweep specification.") from None
            if not sweep_levels or any(level <= 0 for level in sweep_levels):
                raise ProviderConfigError("Invalid --sweep specification.")

    for attr, option, alternative in _SERVING_ONLY_OPTIONS:
        if getattr(args, attr, None) is not None:
            raise ProviderConfigError(
                f"{option} has no effect with the endpoint provider; use {alternative} instead."
            )

    context_reserve = getattr(args, "context_reserve", None)
    if subcommand in ("exec", "batch") and context_reserve is not None:
        if (
            isinstance(context_reserve, bool)
            or not isinstance(context_reserve, int)
            or context_reserve < 0
        ):
            raise ProviderConfigError(
                "--context-reserve must be a non-negative integer for the endpoint provider."
            )
    concurrency = getattr(args, "concurrency", None)
    if concurrency is not None and (
        isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency <= 0
    ):
        raise ProviderConfigError("--concurrency must be a positive integer.")
    context_length = getattr(args, "context_length", None)
    if context_length is not None and (
        isinstance(context_length, bool)
        or not isinstance(context_length, int)
        or context_length <= 0
    ):
        raise ProviderConfigError("--context-length must be a positive integer.")

    settings = resolve_endpoint_settings(args)

    if subcommand in ("exec", "batch", "drain"):
        if settings.context_source == "config":
            print(
                f"[{subcommand}] WARNING: --context-length is not set; using max_model_len "
                "from the model config (or the safe default 32768 when absent) as the server "
                "context limit. Pass --context-length to match the server's actual limit.",
                file=sys.stderr,
            )
        elif settings.context_source == "default":
            print(
                f"[{subcommand}] WARNING: --context-length is not set and --config was not "
                f"specified; using a safe default context length of "
                f"{DEFAULT_SAFE_CONTEXT_LENGTH} instead of qwen3.8-27b. "
                "Pass --context-length to match the server's actual limit.",
                file=sys.stderr,
            )
    if subcommand == "batch" and getattr(args, "max_budget_usd", None) is not None:
        print(
            "[batch] WARNING: --max-budget-usd does not control external billing at a "
            "pre-started endpoint; endpoint cost is recorded as $0. "
            "--max-consecutive-errors still stops the batch on consecutive failures.",
            file=sys.stderr,
        )


def _extract_model_ids(payload: Any) -> list[str]:
    items = payload.get("data") if isinstance(payload, Mapping) else payload
    if not isinstance(items, list):
        raise ProviderError("Endpoint server returned an invalid /v1/models response.")
    model_ids: list[str] = []
    for item in items:
        if isinstance(item, Mapping):
            model_id = item.get("id")
            if isinstance(model_id, str):
                model_ids.append(model_id)
        elif isinstance(item, str):
            model_ids.append(item)
    return model_ids


class EndpointProvider(ComputeProvider):
    """Connect-only provider for a pre-started OpenAI-compatible endpoint."""

    name = ENDPOINT_PROVIDER_NAME
    default_model_config = None
    capabilities = ProviderCapabilities(
        billing=False,
        watchdog=False,
        volumes=False,
        managed_lifecycle=False,
        default_concurrency=4,
        secret_env=(),
    )

    @classmethod
    def add_cli_arguments(cls, parser: argparse.ArgumentParser, subcommand: str) -> None:
        """Register endpoint-specific CLI arguments for ``subcommand``."""
        if subcommand not in ("exec", "batch", "bench", "drain"):
            return
        parser.add_argument(
            "--endpoint-url",
            default=None,
            help="OpenAI-compatible endpoint URL of the already-running server (with or without /v1).",
        )
        parser.add_argument(
            "--endpoint-api-key-env",
            default=None,
            help="Environment variable name holding the endpoint Bearer API key (no key by default).",
        )
        parser.add_argument(
            "--served-model-name",
            default=None,
            help="Served model name to verify at /v1/models (required when --config is omitted).",
        )
        parser.add_argument(
            "--context-length",
            type=_positive_int,
            default=None,
            help="Server's actual context length limit in tokens.",
        )

    @classmethod
    def validate_cli_args(cls, args: argparse.Namespace, subcommand: str) -> None:
        """Validate endpoint CLI arguments before any network activity."""
        validate_endpoint_cli_args(args, subcommand)

    @classmethod
    def from_cli_args(cls, args: argparse.Namespace, **common: Any) -> EndpointProvider:
        """Create an endpoint provider from parsed CLI arguments."""
        settings = resolve_endpoint_settings(args)
        return cls(
            endpoint_url=settings.endpoint.base_url,
            api_key_env=settings.api_key_env,
            api_key=settings.api_key,
            served_model_name=settings.served_model_name,
            context_length=settings.context_length,
        )

    def __init__(
        self,
        *,
        endpoint_url: str,
        api_key_env: str | None = None,
        api_key: str | None = None,
        served_model_name: str | None = None,
        context_length: int | None = None,
        user_agent: str = DEFAULT_USER_AGENT,
        models_timeout: float = DEFAULT_MODELS_CHECK_TIMEOUT,
        http_client: httpx.Client | None = None,
        **_common: Any,
    ) -> None:
        endpoint = validate_endpoint_url(endpoint_url)
        self._endpoint = endpoint
        self._base_url = endpoint.base_url
        resolved_key_env: str | None = None
        if api_key_env is not None:
            resolved_key_env = validate_inference_key_env_name(api_key_env)
            if resolved_key_env.startswith(RESERVED_CHILD_ENV_PREFIX):
                raise ProviderConfigError(
                    f"{resolved_key_env} starts with {RESERVED_CHILD_ENV_PREFIX} and cannot "
                    "be used with --endpoint-api-key-env."
                )
        self._api_key_env = resolved_key_env
        if api_key is not None:
            self._api_key = api_key
        elif resolved_key_env:
            self._api_key = os.environ.get(resolved_key_env) or None
        else:
            self._api_key = None
        if context_length is not None and (
            isinstance(context_length, bool)
            or not isinstance(context_length, int)
            or context_length <= 0
        ):
            raise ProviderConfigError("--context-length must be a positive integer.")
        self._served_model_name = (
            served_model_name.strip()
            if isinstance(served_model_name, str) and served_model_name.strip()
            else None
        )
        self._context_length = context_length
        self._user_agent = user_agent
        self._models_timeout = max(0.001, float(models_timeout))
        self._http_client = http_client

    def secret_env_names(self) -> tuple[str, ...]:
        """Return the endpoint key environment variable name, when configured."""
        if self._api_key_env:
            return (self._api_key_env,)
        return ()

    def _start_hint(self) -> str:
        if not self._endpoint.is_local:
            return ""
        return f" Start example: {LOCAL_START_HINT.format(port=self._endpoint.port)}"

    def _unreachable_message(self, reason: str) -> str:
        location = _format_host_port(self._endpoint.host, self._endpoint.port)
        return (
            f"Cannot reach the endpoint server at {location} ({reason}). "
            f"Make sure the server is running.{self._start_hint()}"
        )

    def provision(
        self,
        gpu_type: str,
        model_config: str,
        volume_id: str | None = None,
        vllm_overrides: Mapping[str, Any] | None = None,
    ) -> InstanceInfo:
        """Return connection info without contacting the server or building cloud resources."""
        return InstanceInfo(
            instance_id="endpoint",
            endpoint_url=self._base_url,
            provider=self.name,
            gpu_type="endpoint",
            model_config=str(model_config or self._served_model_name or ""),
            hourly_cost_usd=0.0,
            volume_id=None,
            api_key=self._api_key,
            status=InstanceStatus.STARTING,
            metadata={
                "served_model_name": self._served_model_name,
                "context_length": self._context_length,
            },
        )

    def wait_until_ready(self, instance_id: str, timeout: int = 180) -> str:
        """Perform a single bounded ``GET /v1/models`` check and verify the served model."""
        models_url = f"{self._base_url}/models"
        headers = {"User-Agent": self._user_agent}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        request_timeout = max(0.001, min(float(timeout), self._models_timeout))
        owns_client = self._http_client is None
        client_kwargs: dict[str, Any] = {
            "timeout": request_timeout,
            "follow_redirects": False,
        }
        if self._endpoint.is_local:
            client_kwargs["trust_env"] = False
        client = self._http_client or httpx.Client(**client_kwargs)
        try:
            response = client.get(
                models_url,
                headers=headers,
                timeout=request_timeout,
                follow_redirects=False,
            )
        except httpx.InvalidURL:
            raise ProviderError(self._unreachable_message("invalid URL")) from None
        except httpx.TimeoutException:
            raise HealthCheckTimeoutError(self._unreachable_message("no response")) from None
        except httpx.HTTPError:
            raise ProviderError(self._unreachable_message("no response")) from None
        finally:
            if owns_client:
                client.close()

        if response.status_code in (401, 403):
            raise AuthenticationError(
                f"Endpoint server rejected authentication (HTTP {response.status_code}). "
                "Check the environment variable named by --endpoint-api-key-env."
            )
        if response.status_code != 200:
            raise ProviderError(
                f"Endpoint server returned HTTP {response.status_code} while checking "
                "/v1/models." + self._start_hint()
            )
        try:
            payload = response.json()
        except Exception:
            raise ProviderError(
                "Endpoint server returned an invalid /v1/models response."
            ) from None
        model_ids = _extract_model_ids(payload)
        if self._served_model_name is not None and self._served_model_name not in model_ids:
            displayed_name = _sanitize_display(self._served_model_name)
            raise ProviderError(
                f"Model {displayed_name!r} was not found on the endpoint server. "
                f"Available models: {_format_model_list(model_ids)}.{self._start_hint()}"
            )
        return self._base_url

    def get_cost_estimate(self, instance_id: str) -> float:
        """Return zero cost; the endpoint server is not billed by CommandInfer."""
        return 0.0

    def terminate(self, instance_id: str) -> None:
        """Do nothing; CommandInfer never starts or stops the endpoint server."""
        return None

    @classmethod
    def hourly_rate(cls, gpu_type: str, **options: Any) -> float:
        """Return zero hourly rate for an external endpoint."""
        return 0.0
