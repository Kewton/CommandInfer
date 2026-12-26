"""RunPod compute provider implementation with dead-man's switch protection."""

from __future__ import annotations

import argparse
import atexit
import json
import logging
import math
import os
import re
import secrets
import shlex
import sys
import threading
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

import httpx

from commandinfer import DEFAULT_USER_AGENT
from commandinfer.config import RUNPOD_GPU_TYPE_ALIASES, load_rate_overrides
from commandinfer.providers.base import (
    AuthenticationError,
    ComputeProvider,
    HealthCheckTimeoutError,
    InstanceInfo,
    InstanceStatus,
    InstanceStatusResult,
    OwnershipLookup,
    OwnershipLookupRoute,
    ProviderCapabilities,
    ProviderConfigError,
    ProviderError,
    ProvisionError,
    ProvisionOutcomeUnknownError,
    TerminationConfirmation,
    TerminationError,
    apply_vllm_overrides,
    build_vllm_args,
    cap_max_runtime_for_budget,
    load_model_config,
    normalize_openai_base_url,
)

logger = logging.getLogger(__name__)

RUNPOD_GRAPHQL_URL = "https://api.runpod.io/graphql"
RUNPOD_REST_API_URL = "https://api.runpod.io/v2"
RUNPOD_PROXY_URL_TEMPLATE = "https://{pod_id}-{port}.proxy.runpod.net"

RUNPOD_CONSOLE_PODS_URL = "https://console.runpod.io/pods"

OWNERSHIP_REF_ENV_NAME = "COMMANDINFER_OWNERSHIP_REF"
_OWNERSHIP_REF_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")

DEFAULT_MAX_HEALTH_AUTH_ERRORS = 3
DEFAULT_STATUS_REQUEST_TIMEOUT_SECONDS = 10.0
# Limit for one whole check of a pod, which can take several requests.
DEFAULT_STATUS_CHECK_TIMEOUT_SECONDS = 30.0
MAX_REST_LIST_PAGES = 20
DEFAULT_COST_CACHE_TTL_SECONDS = 60.0
DEFAULT_GRAPHQL_MAX_RETRIES = 2
DEFAULT_RETRY_BACKOFF_CAP_SECONDS = 15.0
DEFAULT_REST_TERMINATE_ATTEMPTS = 3
DEFAULT_REST_RETRY_BACKOFF_SECONDS = 1.0

GPU_TYPE_ALIASES: dict[str, str] = RUNPOD_GPU_TYPE_ALIASES

DEFAULT_HOURLY_RATES_USD: dict[str, float] = {
    "NVIDIA RTX PRO 6000 Blackwell Server Edition": 2.69,
    "NVIDIA B200": 5.98,
    "NVIDIA L40S": 1.09,
    "NVIDIA RTX A6000": 0.69,
    "NVIDIA RTX 6000 Ada Generation": 1.09,
    "NVIDIA A100 80GB PCIe": 1.64,
}

DEFAULT_COMMUNITY_HOURLY_RATES_USD: dict[str, float] = {
    "NVIDIA RTX PRO 6000 Blackwell Server Edition": 1.69,
    "NVIDIA B200": 4.99,
    "NVIDIA L40S": 0.79,
    "NVIDIA RTX A6000": 0.49,
    "NVIDIA RTX 6000 Ada Generation": 0.79,
    "NVIDIA A100 80GB PCIe": 1.19,
}

_PROVISION_POD_MUTATION = """
mutation ProvisionPod($input: PodFindAndDeployOnDemandInput!) {
  podFindAndDeployOnDemand(input: $input) {
    id
    name
    desiredStatus
    costPerHr
    imageName
    machineId
    runtime {
      uptimeInSeconds
      ports {
        ip
        isIpPublic
        privatePort
        publicPort
        type
      }
    }
  }
}
"""

_GET_POD_QUERY = """
query GetPod($input: PodFilter!) {
  pod(input: $input) {
    id
    name
    desiredStatus
    costPerHr
    runtime {
      uptimeInSeconds
      ports {
        ip
        isIpPublic
        privatePort
        publicPort
        type
      }
    }
  }
}
"""

_TERMINATE_POD_MUTATION = """
mutation TerminatePod($input: PodTerminateInput!) {
  podTerminate(input: $input)
}
"""

_LIST_PODS_QUERY = """
query ListPods {
  myself {
    id
    pods {
      id
      name
      desiredStatus
      env
    }
  }
}
"""

# HTTP statuses of a create request that prove no pod was created. Every other failure
# status (5xx, 408, 409, redirects, ...) leaves the outcome unknown.
_NOT_CREATED_HTTP_STATUSES = frozenset({400, 404, 405, 413, 415, 422, 429})
_NOT_CREATED_GRAPHQL_CODES = frozenset(
    {"SUPPLY_CONSTRAINT", "BAD_USER_INPUT", "GRAPHQL_VALIDATION_FAILED", "GRAPHQL_PARSE_FAILED"}
)
_NOT_CREATED_GRAPHQL_MESSAGES = (
    "no longer any instances available",
    "no instances available",
    "no instances currently available",
    "out of stock",
    "does not have the resources to deploy your pod",
)
_PERMISSION_GRAPHQL_CODES = frozenset({"UNAUTHENTICATED", "UNAUTHORIZED", "FORBIDDEN"})
_SECRET_ENV_NAME_PATTERN = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL", re.IGNORECASE)


class _RunPodRequestError(ProviderError):
    """A failed GraphQL request; ``not_created`` is True only for a proven non-creation."""

    def __init__(
        self, message: str, *, not_created: bool = False, permission_denied: bool = False
    ) -> None:
        super().__init__(message)
        self.not_created = not_created
        self.permission_denied = permission_denied


class _RestError(Exception):
    """A REST answer that does not settle the question. The message is already redacted."""

    def __init__(
        self,
        message: str,
        *,
        auth_error: bool = False,
        retryable: bool = False,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.auth_error = auth_error
        self.retryable = retryable
        self.retry_after = retry_after


def _json_or_none(response: httpx.Response) -> Any:
    try:
        return response.json()
    except (ValueError, RecursionError):
        return None


def _is_rest_not_found(response: httpx.Response) -> bool:
    """Return True for a 404 in the v2 error form; a withdrawn API can answer any other 404."""
    body = _json_or_none(response)
    return (
        response.status_code == 404
        and isinstance(body, dict)
        and type(body.get("status")) is int
        and body["status"] == 404
        and all(isinstance(body.get(k), str) and body[k].strip() for k in ("title", "detail"))
    )


def _graphql_error_code(error: Any) -> str | None:
    extensions = error.get("extensions") if isinstance(error, dict) else None
    code = extensions.get("code") if isinstance(extensions, dict) else None
    return code if isinstance(code, str) else None


def _graphql_errors_prove_not_created(payload: Mapping[str, Any]) -> bool:
    errors = payload.get("errors")
    if not isinstance(errors, list) or not errors:
        return False
    data = payload.get("data")
    if data is not None and not (
        isinstance(data, dict) and all(value is None for value in data.values())
    ):
        return False
    for error in errors:
        if not isinstance(error, dict):
            return False
        message = str(error.get("message") or "").lower()
        if not (
            _graphql_error_code(error) in _NOT_CREATED_GRAPHQL_CODES
            or any(known in message for known in _NOT_CREATED_GRAPHQL_MESSAGES)
        ):
            return False
    return True


def validate_ownership_ref(ownership_ref: Any) -> str:
    """Return a usable ownership reference or raise ``ProviderConfigError``."""
    if not isinstance(ownership_ref, str) or not _OWNERSHIP_REF_PATTERN.fullmatch(ownership_ref):
        raise ProviderConfigError(
            "ownership_ref must be 1-128 characters of A-Z a-z 0-9 . _ : - "
            "and start with a letter or digit."
        )
    return ownership_ref


class _UnknownResponseShape(ValueError):
    """A lookup response that cannot be read; it must not be counted as zero matches."""


def _pod_env_ownership_ref(env: Any) -> str | None:
    """Read the ownership variable from a REST (map) or GraphQL (``K=V`` list) ``env``."""
    if env is None:
        return None
    if isinstance(env, dict):
        value = env.get(OWNERSHIP_REF_ENV_NAME)
        return None if value is None else str(value)
    if not isinstance(env, list):
        raise _UnknownResponseShape("pod env has an unknown form")
    for item in env:
        if isinstance(item, str):
            key, _, value = item.partition("=")
        elif isinstance(item, dict) and "key" in item:
            key, value = item["key"], str(item.get("value"))
        else:
            raise _UnknownResponseShape("pod env has an unknown form")
        if key == OWNERSHIP_REF_ENV_NAME:
            return value
    return None


def _matching_pod_ids(pods: Any, ownership_ref: str) -> tuple[str, ...]:
    """Return IDs of pods owned by exactly ``ownership_ref``.

    The environment variable decides when present (a pod can be renamed); otherwise the
    pod name does. Any unreadable entry fails the whole list.
    """
    if not isinstance(pods, list):
        raise _UnknownResponseShape("pod list is missing or has an unknown form")
    matches: list[str] = []
    for pod in pods:
        if not isinstance(pod, dict):
            raise _UnknownResponseShape("pod entry has an unknown form")
        pod_id = pod.get("id")
        if not isinstance(pod_id, str) or not pod_id:
            raise _UnknownResponseShape("pod entry has no ID")
        owner = _pod_env_ownership_ref(pod.get("env"))
        if owner is None:
            owner = pod.get("name")
            if not isinstance(owner, str):
                raise _UnknownResponseShape("pod entry has neither a name nor an owner")
        if owner == ownership_ref:
            matches.append(pod_id)
    return tuple(matches)


def resolve_gpu_type_id(gpu_type: str) -> str:
    """Normalize friendly GPU names to RunPod GPU type IDs."""
    return GPU_TYPE_ALIASES.get(gpu_type.strip().lower(), gpu_type.strip())


def get_default_hourly_rate(gpu_type: str, cloud_type: str = "SECURE") -> float:
    """Return the default estimated hourly USD rate for a GPU type and cloud tier."""
    resolved = resolve_gpu_type_id(gpu_type)
    tier = cloud_type.strip().upper()
    if tier == "COMMUNITY" and resolved in DEFAULT_COMMUNITY_HOURLY_RATES_USD:
        return DEFAULT_COMMUNITY_HOURLY_RATES_USD[resolved]
    return DEFAULT_HOURLY_RATES_USD.get(resolved, 0.0)


def _rate_tier(cloud_type: str) -> str:
    return str(cloud_type or "SECURE").strip().upper()


def load_runpod_rate_overrides() -> dict[str, dict[str, float]]:
    """Return validated runpod rate overrides keyed by cloud tier and resolved GPU."""
    return load_rate_overrides().get("runpod", {})


def _resolved_hourly_rate(
    gpu_type: str,
    cloud_type: str,
    overrides: Mapping[str, Mapping[str, float]] | None = None,
) -> float | None:
    resolved = resolve_gpu_type_id(gpu_type)
    tier = _rate_tier(cloud_type)
    if overrides is None:
        overrides = load_runpod_rate_overrides()
    tier_rates = overrides.get(tier) or {}
    if resolved in tier_rates:
        return float(tier_rates[resolved])
    default_rate = get_default_hourly_rate(resolved, tier)
    if default_rate > 0:
        return default_rate
    return None


def get_effective_hourly_rate(gpu_type: str, cloud_type: str = "SECURE") -> float | None:
    """Resolve rates.yaml override, then the built-in default table, else ``None``."""
    return _resolved_hourly_rate(gpu_type, cloud_type)


def build_proxy_url(pod_id: str, port: int = 8000) -> str:
    """Build the RunPod HTTP proxy URL for an exposed pod port."""
    return RUNPOD_PROXY_URL_TEMPLATE.format(pod_id=pod_id, port=port)


def normalize_cloud_type(value: str) -> str:
    """Parse and normalize a RunPod cloud tier name for argparse."""
    normalized = value.strip().upper()
    if normalized not in ("SECURE", "COMMUNITY"):
        raise argparse.ArgumentTypeError(
            f"invalid cloud type: {value!r} (choose from 'SECURE', 'COMMUNITY')"
        )
    return normalized


class RunPodProvider(ComputeProvider):
    """RunPod GPU compute provider using the RunPod GraphQL API.

    Safety features:
    - Always calls ``podTerminate`` (never ``podStop``) to avoid ongoing disk charges.
    - Supports a dead-man's switch via ``max_runtime_seconds`` and optional
      ``idle_timeout_seconds`` that automatically terminates pods if forgotten.
    - Optionally terminates any still-active pods when the Python process exits.
    """

    name = "runpod"
    default_model_config = "qwen3.8-27b"
    capabilities = ProviderCapabilities(
        billing=True,
        watchdog=True,
        volumes=True,
        managed_lifecycle=True,
        default_concurrency=16,
        secret_env=("RUNPOD_API_KEY", "HF_TOKEN"),
    )

    @classmethod
    def add_cli_arguments(cls, parser: argparse.ArgumentParser, subcommand: str) -> None:
        """Register RunPod-specific CLI arguments for ``subcommand``."""
        if subcommand == "bench":
            parser.add_argument(
                "--volume-id",
                default=os.environ.get("RUNPOD_VOLUME_ID"),
                help="RunPod Network Volume ID for --provision (or set RUNPOD_VOLUME_ID).",
            )
            return
        if subcommand in ("up", "exec"):
            parser.add_argument(
                "--volume-id",
                default=os.environ.get("RUNPOD_VOLUME_ID"),
                help="RunPod Network Volume ID to mount at /workspace (or set RUNPOD_VOLUME_ID).",
            )
            parser.add_argument(
                "--cloud-type",
                "--cloud",
                dest="cloud_type",
                default="SECURE",
                type=normalize_cloud_type,
                help="RunPod cloud tier: SECURE or COMMUNITY (default: SECURE; SECURE required for Network Volumes).",
            )
            return
        if subcommand in ("batch", "drain"):
            parser.add_argument(
                "--volume-id",
                default=os.environ.get("RUNPOD_VOLUME_ID"),
                help="RunPod Network Volume ID to mount at /workspace (or set RUNPOD_VOLUME_ID).",
            )
            parser.add_argument(
                "--no-volume",
                action="store_true",
                help="Explicitly disable Network Volume mounting even if RUNPOD_VOLUME_ID is set (required for COMMUNITY cloud).",
            )
            parser.add_argument(
                "--cloud-type",
                "--cloud",
                dest="cloud_type",
                default="SECURE",
                type=normalize_cloud_type,
                help="RunPod cloud tier: SECURE or COMMUNITY (case-insensitive; default: SECURE).",
            )

    @classmethod
    def validate_cli_args(cls, args: argparse.Namespace, subcommand: str) -> None:
        """Reject COMMUNITY cloud combined with a Network Volume before provisioning."""
        if subcommand not in ("batch", "drain"):
            return
        if getattr(args, "reuse", False) or getattr(args, "instance_id", None):
            return
        effective_volume_id = (
            None if getattr(args, "no_volume", False) else getattr(args, "volume_id", None)
        )
        if getattr(args, "cloud_type", "SECURE") == "COMMUNITY" and effective_volume_id:
            raise ProviderConfigError(
                "--cloud-type COMMUNITY cannot be combined with a RunPod Network Volume "
                f"(volume_id={effective_volume_id!r}). Pass --no-volume "
                "(or unset RUNPOD_VOLUME_ID), or use --cloud-type SECURE."
            )

    @classmethod
    def from_cli_args(cls, args: argparse.Namespace, **common: Any) -> RunPodProvider:
        """Create a RunPod provider from parsed CLI args and shared options."""
        kwargs = dict(common)
        kwargs.setdefault("cloud_type", getattr(args, "cloud_type", "SECURE"))
        return cls(**kwargs)

    @classmethod
    def endpoint_for_record(cls, record: Mapping[str, Any]) -> str:
        """Return the OpenAI base URL for a saved RunPod state record."""
        raw_url = record.get("openai_base_url") or record.get("endpoint_url")
        if raw_url:
            return normalize_openai_base_url(str(raw_url))
        instance_id = record.get("instance_id")
        if not instance_id:
            raise ProviderError("RunPod record is missing an endpoint URL or instance ID.")
        return normalize_openai_base_url(build_proxy_url(str(instance_id), port=8000))

    @classmethod
    def hourly_rate(cls, gpu_type: str, **options: Any) -> float:
        """Return the RunPod hourly USD rate for a GPU type and cloud tier."""
        rate = get_effective_hourly_rate(gpu_type, str(options.get("cloud_type") or "SECURE"))
        return rate if rate is not None else 0.0

    def __init__(
        self,
        api_key: str | None = None,
        *,
        vllm_api_key: str | None = None,
        auto_generate_vllm_api_key: bool = True,
        cloud_type: str = "SECURE",
        max_runtime_seconds: float | None = 3600.0,
        max_budget_usd: float | None = None,
        requested_max_runtime_seconds: float | None = None,
        idle_timeout_seconds: float | None = None,
        poll_interval: float = 5.0,
        terminate_on_exit: bool = True,
        api_url: str = RUNPOD_GRAPHQL_URL,
        rest_api_url: str = RUNPOD_REST_API_URL,
        http_client: httpx.Client | None = None,
        user_agent: str = DEFAULT_USER_AGENT,
        cost_cache_ttl_seconds: float = DEFAULT_COST_CACHE_TTL_SECONDS,
        max_graphql_retries: int = DEFAULT_GRAPHQL_MAX_RETRIES,
        retry_backoff_cap_seconds: float = DEFAULT_RETRY_BACKOFF_CAP_SECONDS,
        rest_terminate_attempts: int = DEFAULT_REST_TERMINATE_ATTEMPTS,
        rest_retry_backoff_seconds: float = DEFAULT_REST_RETRY_BACKOFF_SECONDS,
    ) -> None:
        resolved_key = api_key or os.environ.get("RUNPOD_API_KEY")
        if not resolved_key:
            raise AuthenticationError(
                "RunPod API key is required. Pass api_key or set RUNPOD_API_KEY."
            )

        self._api_key = resolved_key
        self._vllm_api_key = vllm_api_key
        self._auto_generate_vllm_api_key = auto_generate_vllm_api_key
        self._cloud_type = cloud_type
        self._max_runtime_seconds = max_runtime_seconds
        self._max_budget_usd = max_budget_usd
        self._requested_max_runtime_seconds = requested_max_runtime_seconds
        self._idle_timeout_seconds = idle_timeout_seconds
        self._poll_interval = poll_interval
        self._api_url = api_url
        self._rest_api_url = rest_api_url.rstrip("/")
        self._user_agent = user_agent
        self._cost_cache_ttl_seconds = max(0.0, float(cost_cache_ttl_seconds))
        self._max_graphql_retries = max(0, int(max_graphql_retries))
        self._retry_backoff_cap_seconds = max(0.0, float(retry_backoff_cap_seconds))
        self._rest_terminate_attempts = max(1, int(rest_terminate_attempts))
        self._rest_retry_backoff_seconds = max(0.0, float(rest_retry_backoff_seconds))
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(timeout=30.0)

        self._lock = threading.RLock()
        self._instances: dict[str, InstanceInfo] = {}
        # instance_id -> (fetched_mono, base_uptime_seconds, hourly_rate_usd or None if unknown)
        self._cost_cache: dict[str, tuple[float, float, float | None]] = {}
        self._max_runtime_timers: dict[str, threading.Timer] = {}
        self._idle_timers: dict[str, threading.Timer] = {}
        self._closed = False
        self._secret_values: set[str] = {
            value for value in (resolved_key, vllm_api_key, os.environ.get("HF_TOKEN")) if value
        }

        if terminate_on_exit:
            atexit.register(self.terminate_all)

    @staticmethod
    def _parse_retry_after_seconds(response: httpx.Response) -> float | None:
        """Extract Retry-After delay (seconds) from HTTP header or JSON body."""
        header_val = response.headers.get("Retry-After")
        if header_val is not None:
            try:
                parsed = float(header_val.strip())
                if parsed >= 0:
                    return parsed
            except ValueError:
                pass
        try:
            body = response.json()
            if isinstance(body, dict) and body.get("retryAfter") is not None:
                parsed = float(body["retryAfter"])
                if parsed >= 0:
                    return parsed
        except Exception:
            pass
        return None

    def _redact(self, text: Any) -> str:
        """Remove known secret values (an API error can echo the request) from ``text``."""
        redacted = str(text)
        forms: set[str] = set()
        for secret in self._secret_values:
            if not secret.strip():
                continue  # replacing every space would hide the message, not a key
            # An error can also show a value escaped, e.g. h11 prints an illegal header's bytes.
            escaped_bytes = repr(secret.encode("utf-8", "backslashreplace"))[2:-1]
            forms |= {secret, secret.strip(), repr(secret)[1:-1], escaped_bytes}
            forms.add(json.dumps(secret)[1:-1])
        for secret in sorted(forms - {""}, key=len, reverse=True):
            redacted = redacted.replace(secret, "[REDACTED]")
        return redacted

    def _describe_http_error(self, exc: httpx.HTTPError) -> str:
        return self._redact(str(exc) or type(exc).__name__)

    def _graphql(
        self,
        query: str,
        variables: dict[str, Any],
        *,
        retry_on_429: bool = True,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Execute a RunPod GraphQL request and return the ``data`` payload."""
        request_options: dict[str, Any] = {} if timeout is None else {"timeout": timeout}
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": self._user_agent,
        }
        max_attempts = (1 + self._max_graphql_retries) if retry_on_429 else 1

        for attempt in range(1, max_attempts + 1):
            # Raised outside the handler: the HTTP exception, kept as a cause or context,
            # could show a key in a traceback.
            request_error: str | None = None
            try:
                response = self._client.post(
                    self._api_url,
                    json={"query": query, "variables": variables},
                    headers=headers,
                    **request_options,
                )
            except httpx.HTTPError as exc:
                request_error = self._describe_http_error(exc)
            if request_error is not None:
                raise _RunPodRequestError(f"RunPod API request failed: {request_error}")

            if response.status_code in (401, 403):
                raise AuthenticationError(
                    f"RunPod API authentication failed (HTTP {response.status_code})."
                )

            if response.status_code == 429:
                if retry_on_429 and attempt < max_attempts:
                    raw_delay = self._parse_retry_after_seconds(response)
                    base_delay = raw_delay if raw_delay is not None else float(2 ** (attempt - 1))
                    delay = min(base_delay, self._retry_backoff_cap_seconds)
                    logger.warning(
                        "RunPod GraphQL API returned HTTP 429 (attempt %d/%d); retrying in %.2fs.",
                        attempt,
                        max_attempts,
                        delay,
                    )
                    if delay > 0:
                        time.sleep(delay)
                    continue
                raise _RunPodRequestError(
                    self._redact(f"RunPod API returned HTTP 429: {response.text}"),
                    not_created=True,
                )

            if not response.is_success:
                raise _RunPodRequestError(
                    self._redact(
                        f"RunPod API returned HTTP {response.status_code}: {response.text}"
                    ),
                    not_created=response.status_code in _NOT_CREATED_HTTP_STATUSES,
                )

            try:
                payload = response.json()
            except (ValueError, RecursionError):
                raise _RunPodRequestError("RunPod API returned invalid JSON.") from None
            if not isinstance(payload, dict):
                raise _RunPodRequestError("RunPod API returned an unexpected JSON value.")
            errors = payload.get("errors")
            if errors:
                error_list = errors if isinstance(errors, list) else [errors]
                messages = "; ".join(
                    str(err.get("message", err)) if isinstance(err, dict) else str(err)
                    for err in error_list
                )
                raise _RunPodRequestError(
                    self._redact(f"RunPod GraphQL error: {messages}"),
                    not_created=_graphql_errors_prove_not_created(payload),
                    permission_denied=any(
                        _graphql_error_code(err) in _PERMISSION_GRAPHQL_CODES for err in error_list
                    ),
                )

            data = payload.get("data")
            if not isinstance(data, dict):
                raise _RunPodRequestError(
                    self._redact(f"Unexpected RunPod GraphQL response: {payload}")
                )
            return data

        raise ProviderError("RunPod GraphQL request exhausted retry attempts.")

    def provision(
        self,
        gpu_type: str,
        model_config: str,
        volume_id: str | None = None,
        fallback_gpus: list[str] | None = None,
        vllm_overrides: Mapping[str, Any] | None = None,
        *,
        ownership_ref: str | None = None,
    ) -> InstanceInfo:
        """Create and start a RunPod GPU pod with optional Network Volume mount.

        If provisioning the primary ``gpu_type`` fails (e.g., out of stock in the
        Network Volume's data center), automatically tries each GPU in
        ``fallback_gpus`` (or ``hardware.fallback_gpus`` from the model config).
        The next GPU is tried only when the failure proves that no pod was created;
        otherwise ``ProvisionOutcomeUnknownError`` is raised without another request.

        ``ownership_ref`` becomes the pod name and ``COMMANDINFER_OWNERSHIP_REF``.
        """
        if ownership_ref is not None:
            validate_ownership_ref(ownership_ref)
        config = apply_vllm_overrides(load_model_config(model_config), vllm_overrides)
        runtime_cfg = config.get("runtime", {})
        hardware_cfg = config.get("hardware", {})

        primary_gpu = resolve_gpu_type_id(gpu_type)
        raw_fallbacks = (
            fallback_gpus
            if fallback_gpus is not None
            else (hardware_cfg.get("fallback_gpus") or [])
        )
        candidate_gpus: list[str] = [primary_gpu]
        for candidate in raw_fallbacks:
            resolved = resolve_gpu_type_id(str(candidate))
            if resolved not in candidate_gpus:
                candidate_gpus.append(resolved)

        tier = _rate_tier(self._cloud_type)
        rate_overrides = load_runpod_rate_overrides()
        candidate_caps: dict[str, int] | None = None
        if self._max_budget_usd is not None and self._max_budget_usd > 0:
            base_max_runtime = (
                self._requested_max_runtime_seconds
                if self._requested_max_runtime_seconds is not None
                else self._max_runtime_seconds
            )
            candidate_caps = {}
            for gpu_type_id in candidate_gpus:
                rate = _resolved_hourly_rate(gpu_type_id, tier, rate_overrides)
                if rate is None:
                    raise ProviderConfigError(
                        f"Hourly rate (hourly_rate) for GPU {gpu_type_id!r} is unknown; add it "
                        f"to rates.yaml for {tier}. Cannot enforce --max-budget-usd."
                    )
                candidate_caps[gpu_type_id] = cap_max_runtime_for_budget(
                    base_max_runtime,
                    max_budget_usd=self._max_budget_usd,
                    hourly_rate=rate,
                )

        port = int(runtime_cfg.get("port", 8000))
        image_name = str(runtime_cfg.get("image", "ghcr.io/kewton/commandinfer-vllm:latest"))
        container_disk_gb = int(hardware_cfg.get("container_disk_gb", 20))
        volume_mount_path = str(hardware_cfg.get("volume_mount_path", "/workspace"))
        config_name = str(config.get("name", "model"))

        vllm_args = build_vllm_args(config)
        docker_args = shlex.join(vllm_args)

        env_map: dict[str, str] = {str(k): str(v) for k, v in (config.get("env") or {}).items()}
        hf_token = os.environ.get("HF_TOKEN")
        if hf_token:
            env_map.setdefault("HF_TOKEN", hf_token)

        resolved_vllm_api_key = (
            self._vllm_api_key or env_map.get("VLLM_API_KEY") or os.environ.get("VLLM_API_KEY")
        )
        if not resolved_vllm_api_key and self._auto_generate_vllm_api_key:
            resolved_vllm_api_key = f"ci-{secrets.token_urlsafe(32)}"
        if resolved_vllm_api_key:
            env_map["VLLM_API_KEY"] = resolved_vllm_api_key
        if ownership_ref is not None:
            env_map[OWNERSHIP_REF_ENV_NAME] = ownership_ref
        # Rebound, not mutated: a timer thread may be redacting at the same time.
        self._secret_values = self._secret_values | {
            value
            for key, value in env_map.items()
            if key == "VLLM_API_KEY" or (len(value) >= 8 and _SECRET_ENV_NAME_PATTERN.search(key))
        }

        pod: dict[str, Any] | None = None
        selected_gpu_type_id = primary_gpu
        errors: list[str] = []

        for gpu_type_id in candidate_gpus:
            candidate_max_runtime = (
                candidate_caps[gpu_type_id]
                if candidate_caps is not None
                else self._max_runtime_seconds
            )
            candidate_env_map = dict(env_map)
            if candidate_max_runtime is not None and candidate_max_runtime > 0:
                if candidate_caps is not None and "MAX_RUNTIME_SECONDS" in candidate_env_map:
                    existing_raw = candidate_env_map["MAX_RUNTIME_SECONDS"]
                    existing_value: int | None = None
                    try:
                        parsed_existing = float(existing_raw)
                    except (TypeError, ValueError):
                        parsed_existing = 0.0
                    if math.isfinite(parsed_existing) and parsed_existing > 0:
                        existing_value = int(parsed_existing)
                    if existing_value is not None and existing_value > 0:
                        candidate_env_map["MAX_RUNTIME_SECONDS"] = str(
                            min(existing_value, int(candidate_max_runtime))
                        )
                    else:
                        candidate_env_map["MAX_RUNTIME_SECONDS"] = str(int(candidate_max_runtime))
                else:
                    candidate_env_map.setdefault(
                        "MAX_RUNTIME_SECONDS", str(int(candidate_max_runtime))
                    )

            pod_name = ownership_ref or f"commandinfer-{config_name}-{int(time.time())}"
            pod_input: dict[str, Any] = {
                "cloudType": self._cloud_type,
                "gpuCount": 1,
                "gpuTypeId": gpu_type_id,
                "name": pod_name,
                "imageName": image_name,
                "ports": f"{port}/http",
                "containerDiskInGb": container_disk_gb,
                "volumeMountPath": volume_mount_path,
                "dockerArgs": docker_args,
                "env": [{"key": k, "value": v} for k, v in candidate_env_map.items()],
            }

            if volume_id:
                pod_input["networkVolumeId"] = volume_id
            else:
                pod_input["volumeInGb"] = 0

            try:
                data = self._graphql(_PROVISION_POD_MUTATION, {"input": pod_input})
            except AuthenticationError:
                raise
            except ProviderError as exc:
                if not getattr(exc, "not_created", False):
                    raise self._provision_outcome_unknown(
                        gpu_type_id, pod_name, str(exc), ownership_ref
                    ) from exc
                errors.append(f"{gpu_type_id}: {exc}")
                logger.warning(
                    "RunPod provision failed for GPU %s (%s); trying next fallback if available.",
                    gpu_type_id,
                    exc,
                )
                continue

            candidate_pod = data.get("podFindAndDeployOnDemand")
            if not isinstance(candidate_pod, dict) or not candidate_pod.get("id"):
                raise self._provision_outcome_unknown(
                    gpu_type_id, pod_name, "RunPod did not return a pod ID", ownership_ref
                )
            pod = candidate_pod
            selected_gpu_type_id = gpu_type_id
            break

        if pod is None:
            raise ProvisionError(
                f"Failed to provision RunPod instance across GPUs {candidate_gpus}: "
                + "; ".join(errors)
            )

        pod_id = str(pod["id"])
        actual_cost: float | None = None
        if pod.get("costPerHr") is not None:
            try:
                parsed_cost = float(pod["costPerHr"])
            except (TypeError, ValueError):
                parsed_cost = 0.0
            if parsed_cost > 0:
                actual_cost = parsed_cost

        override_rate = (rate_overrides.get(tier) or {}).get(selected_gpu_type_id)
        warning_emitted = False
        if override_rate is not None:
            if actual_cost is not None and actual_cost > override_rate:
                self._warn_actual_rate_higher(
                    selected_gpu_type_id, actual_cost, override_rate, tier
                )
                warning_emitted = True
            cost_per_hr = float(override_rate)
            rate_source = "rates"
        elif actual_cost is not None:
            cost_per_hr = actual_cost
            rate_source = "runpod"
        else:
            default_rate = get_default_hourly_rate(selected_gpu_type_id, self._cloud_type)
            if default_rate > 0:
                cost_per_hr = float(default_rate)
                rate_source = "default"
            else:
                cost_per_hr = 0.0
                rate_source = "unknown"

        endpoint_url = build_proxy_url(pod_id, port=port)
        selected_max_runtime = (
            candidate_caps[selected_gpu_type_id]
            if candidate_caps is not None
            else self._max_runtime_seconds
        )
        timer_max_runtime = selected_max_runtime
        if (
            override_rate is None
            and actual_cost is not None
            and self._max_budget_usd is not None
            and self._max_budget_usd > 0
        ):
            base_max_runtime = (
                self._requested_max_runtime_seconds
                if self._requested_max_runtime_seconds is not None
                else self._max_runtime_seconds
            )
            actual_cap = cap_max_runtime_for_budget(
                base_max_runtime,
                max_budget_usd=self._max_budget_usd,
                hourly_rate=actual_cost,
            )
            if selected_max_runtime is None or selected_max_runtime <= 0:
                timer_max_runtime = actual_cap
            else:
                timer_max_runtime = min(selected_max_runtime, actual_cap)

        instance = InstanceInfo(
            instance_id=pod_id,
            endpoint_url=endpoint_url,
            provider="runpod",
            gpu_type=selected_gpu_type_id,
            model_config=str(model_config),
            hourly_cost_usd=cost_per_hr,
            created_at=datetime.now(timezone.utc),
            volume_id=volume_id,
            api_key=resolved_vllm_api_key,
            status=InstanceStatus.STARTING,
            metadata={
                "pod_name": pod.get("name"),
                "port": port,
                "health_check_path": str(runtime_cfg.get("health_check_path", "/v1/models")),
                "volume_mount_path": volume_mount_path,
                "image": image_name,
                "hourly_rate_source": rate_source,
                "hourly_rate_known": rate_source != "unknown",
                "hourly_rate_usd": cost_per_hr,
                # What RunPod itself reports, even when rates.yaml decides the rate above.
                "actual_hourly_rate_usd": actual_cost,
                "hourly_rate_warning_emitted": warning_emitted,
                "cloud_type": tier,
                **(
                    {"vllm_overrides": {k: v for k, v in vllm_overrides.items() if v is not None}}
                    if vllm_overrides and any(v is not None for v in vllm_overrides.values())
                    else {}
                ),
            },
        )

        with self._lock:
            self._instances[pod_id] = instance
            self._arm_deadman_timers(pod_id, max_runtime_seconds=timer_max_runtime)

        return instance

    @staticmethod
    def _provision_outcome_unknown(
        gpu_type_id: str,
        pod_name: str,
        reason: str,
        ownership_ref: str | None,
    ) -> ProvisionOutcomeUnknownError:
        return ProvisionOutcomeUnknownError(
            f"The result of creating a RunPod pod on {gpu_type_id} is unknown ({reason}). "
            "A pod may be running and billing, so no other GPU was tried. Check "
            f"{RUNPOD_CONSOLE_PODS_URL} for a pod named {pod_name!r} and terminate it if it "
            "is there.",
            ownership_ref=ownership_ref,
        )

    @staticmethod
    def _warn_actual_rate_higher(
        gpu_type: str,
        actual_rate: float,
        configured_rate: float,
        tier: str,
    ) -> None:
        print(
            f"[runpod] WARNING: RunPod reports ${actual_rate:.4f}/hr for {gpu_type} ({tier}), "
            f"higher than rates.yaml ${configured_rate:.4f}/hr; keeping rates.yaml rate.",
            file=sys.stderr,
        )

    def wait_until_ready(
        self,
        instance_id: str,
        timeout: int = 180,
        *,
        max_auth_errors: int = DEFAULT_MAX_HEALTH_AUTH_ERRORS,
    ) -> str:
        """Poll ``/v1/models`` until HTTP 200 is returned and return the endpoint URL.

        Sends an explicit ``User-Agent`` header to avoid RunPod/Cloudflare proxy
        HTTP 403 blocks against bare HTTP clients. Logs an immediate warning on
        HTTP 401/403 and fails fast with ``AuthenticationError`` after
        ``max_auth_errors`` consecutive 401/403 responses to prevent idle billing.
        """
        with self._lock:
            instance = self._instances.get(instance_id)

        port = int(instance.metadata.get("port", 8000)) if instance else 8000
        health_path = (
            str(instance.metadata.get("health_check_path", "/v1/models"))
            if instance
            else "/v1/models"
        )
        endpoint_url = (
            instance.endpoint_url if instance else build_proxy_url(instance_id, port=port)
        )
        health_url = f"{endpoint_url.rstrip('/')}/{health_path.lstrip('/')}"
        headers: dict[str, str] = {
            "User-Agent": self._user_agent,
        }
        if instance and instance.api_key:
            headers["Authorization"] = f"Bearer {instance.api_key}"

        deadline = time.monotonic() + timeout
        last_error: str | None = None
        consecutive_auth_errors = 0

        while True:
            try:
                response = self._client.get(health_url, headers=headers, timeout=10.0)
                if response.status_code == 200:
                    with self._lock:
                        if instance_id in self._instances:
                            self._instances[instance_id].status = InstanceStatus.READY
                            self._instances[instance_id].endpoint_url = endpoint_url
                            self._reset_idle_timer(instance_id)
                    return endpoint_url

                if response.status_code in (401, 403):
                    consecutive_auth_errors += 1
                    cause_hint = (
                        "vLLM Bearer authentication failed (check VLLM_API_KEY)"
                        if response.status_code == 401
                        else "RunPod/Cloudflare proxy blocked or forbade the request (check User-Agent and VLLM_API_KEY)"
                    )
                    last_error = f"HTTP {response.status_code} ({cause_hint})"
                    logger.warning(
                        "Health check for RunPod instance %s at %s returned HTTP %d (%d/%d): %s",
                        instance_id,
                        health_url,
                        response.status_code,
                        consecutive_auth_errors,
                        max_auth_errors,
                        cause_hint,
                    )
                    if max_auth_errors > 0 and consecutive_auth_errors >= max_auth_errors:
                        raise AuthenticationError(
                            f"Health check for RunPod instance {instance_id} at {health_url} "
                            f"failed repeatedly with HTTP {response.status_code} "
                            f"({consecutive_auth_errors} consecutive responses): {cause_hint}"
                        )
                else:
                    consecutive_auth_errors = 0
                    last_error = f"HTTP {response.status_code}"
            except httpx.HTTPError as exc:
                consecutive_auth_errors = 0
                last_error = self._describe_http_error(exc)

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise HealthCheckTimeoutError(
                    f"RunPod instance {instance_id} did not become ready at {health_url} "
                    f"within {timeout}s (last error: {last_error})"
                )

            time.sleep(min(self._poll_interval, remaining))

    def get_cost_estimate(self, instance_id: str) -> float:
        """Estimate cumulative USD cost using cached remote uptime + local elapsed time.

        Avoids hammering RunPod's GraphQL endpoint during tight monitoring loops by
        caching remote ``_GET_POD_QUERY`` responses for ``cost_cache_ttl_seconds``
        (default 60s) and advancing uptime locally between refreshes.
        """
        now_mono = time.monotonic()
        with self._lock:
            cached = self._cost_cache.get(instance_id)
            if cached is not None and self._cost_cache_ttl_seconds > 0:
                fetched_mono, base_uptime, cached_rate = cached
                age = now_mono - fetched_mono
                if age < self._cost_cache_ttl_seconds:
                    uptime_seconds = max(0.0, base_uptime + age)
                    if cached_rate is None:
                        raise ProviderError(
                            f"Hourly rate for RunPod instance {instance_id} is unknown; "
                            "add the GPU to rates.yaml."
                        )
                    return round((uptime_seconds / 3600.0) * cached_rate, 6)

        remote_cost: float | None = None
        uptime_seconds: float | None = None
        data: dict[str, Any] | None = None
        try:
            data = self._graphql(
                _GET_POD_QUERY,
                {"input": {"podId": instance_id}},
                retry_on_429=False,
            )
        except ProviderError as exc:
            with self._lock:
                instance_exists = instance_id in self._instances
            if not instance_exists:
                raise
            logger.warning(
                "RunPod GraphQL cost query failed for %s (%s); using local elapsed-time estimate.",
                instance_id,
                exc,
            )

        if data is not None:
            pod = data.get("pod") or {}
            if pod.get("costPerHr") is not None:
                try:
                    parsed_cost = float(pod["costPerHr"])
                except (TypeError, ValueError):
                    parsed_cost = 0.0
                if parsed_cost > 0:
                    remote_cost = parsed_cost
            runtime = pod.get("runtime") or {}
            if runtime.get("uptimeInSeconds") is not None:
                uptime_seconds = float(runtime["uptimeInSeconds"])

        with self._lock:
            instance = self._instances.get(instance_id)
            if instance is None:
                if data is None:
                    raise ProviderError(f"Unknown RunPod instance: {instance_id}")
                hourly_rate: float | None = remote_cost
                rate_known = remote_cost is not None
            else:
                hourly_rate = float(instance.hourly_cost_usd)
                rate_known = bool(instance.metadata.get("hourly_rate_known", True))
                rate_source = str(instance.metadata.get("hourly_rate_source", "runpod"))
                tier = str(instance.metadata.get("cloud_type") or _rate_tier(self._cloud_type))
                if rate_source == "rates":
                    rate_known = True
                    if (
                        remote_cost is not None
                        and remote_cost > hourly_rate
                        and not instance.metadata.get("hourly_rate_warning_emitted")
                    ):
                        self._warn_actual_rate_higher(
                            instance.gpu_type, remote_cost, hourly_rate, tier
                        )
                        instance.metadata["hourly_rate_warning_emitted"] = True
                elif remote_cost is not None:
                    hourly_rate = remote_cost
                    rate_known = True
                    instance.hourly_cost_usd = hourly_rate
                    instance.metadata["hourly_rate_source"] = "runpod"
                    instance.metadata["hourly_rate_known"] = True
                    instance.metadata["hourly_rate_usd"] = hourly_rate
            if uptime_seconds is None:
                if instance is None:
                    raise ProviderError(f"Unknown RunPod instance: {instance_id}")
                elapsed = (datetime.now(timezone.utc) - instance.created_at).total_seconds()
                uptime_seconds = max(0.0, elapsed)
            if not rate_known or hourly_rate is None or hourly_rate <= 0:
                cached_existing = self._cost_cache.get(instance_id)
                if cached_existing is not None and cached_existing[2] is not None:
                    hourly_rate = float(cached_existing[2])
                    rate_known = True
                    if instance is not None:
                        instance.hourly_cost_usd = hourly_rate
                        instance.metadata["hourly_rate_known"] = True
                        instance.metadata["hourly_rate_usd"] = hourly_rate
                else:
                    self._cost_cache[instance_id] = (time.monotonic(), uptime_seconds, None)
                    raise ProviderError(
                        f"Hourly rate for RunPod instance {instance_id} is unknown; "
                        "add the GPU to rates.yaml."
                    )
            self._cost_cache[instance_id] = (
                time.monotonic(),
                uptime_seconds,
                float(hourly_rate),
            )
            return round((uptime_seconds / 3600.0) * float(hourly_rate), 6)

    def _rest_request(
        self,
        method: str,
        path: str,
        *,
        timeout: float,
        params: dict[str, str] | None = None,
    ) -> httpx.Response:
        try:
            return self._client.request(
                method,
                f"{self._rest_api_url}{path}",
                params=params,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "User-Agent": self._user_agent,
                },
                timeout=timeout,
            )
        except httpx.HTTPError as exc:
            reason = self._describe_http_error(exc)
        raise _RestError(f"REST {method} network error: {reason}", retryable=True)

    def _rest_get(
        self, path: str, deadline: float | None, params: dict[str, str] | None = None
    ) -> httpx.Response:
        """Send a GET limited to the time left; send nothing once ``deadline`` has passed."""
        timeout = DEFAULT_STATUS_REQUEST_TIMEOUT_SECONDS
        if deadline is not None:
            timeout = min(timeout, deadline - time.monotonic())
            if timeout <= 0:
                raise _RestError("time ran out before the REST API answered", retryable=True)
        return self._rest_request("GET", path, timeout=timeout, params=params)

    def _rest_status_error(self, method: str, response: httpx.Response) -> _RestError:
        status = response.status_code
        message = f"REST {method} returned HTTP {status}"
        if method == "DELETE":
            message = self._redact(f"{message}: {response.text}")
        return _RestError(
            message,
            auth_error=status in (401, 403),
            retryable=status == 429 or status >= 500,
            retry_after=self._parse_retry_after_seconds(response) if status == 429 else None,
        )

    def _list_pods_via_rest(
        self, deadline: float | None
    ) -> tuple[list[list[dict[str, Any]]], _RestError | None]:
        """Read ``GET /v2/pods`` to its last page.

        Returns the pages that were read and, when the list was not read to its end, the
        reason. Only a result without a reason can prove that a pod is absent.
        """
        pages: list[list[dict[str, Any]]] = []
        seen_cursors: set[str] = set()
        params: dict[str, str] | None = None
        try:
            for _ in range(MAX_REST_LIST_PAGES):
                response = self._rest_get("/pods", deadline, params)
                if response.status_code != 200:
                    raise self._rest_status_error("GET pod list", response)
                body = _json_or_none(response)
                pods = body.get("pods") if isinstance(body, dict) else None
                if not isinstance(pods, list) or not all(
                    isinstance(pod, dict) and isinstance(pod.get("id"), str) and pod["id"]
                    for pod in pods
                ):
                    raise _RestError("REST pod list has an unknown form")
                pages.append(pods)

                pagination = body.get("pagination")
                if not isinstance(pagination, dict):
                    raise _RestError("REST pod list has no pagination")
                has_next, cursor = pagination.get("hasNextPage"), pagination.get("nextCursor")
                if has_next is False and cursor in (None, ""):
                    return pages, None
                if has_next is not True or not isinstance(cursor, str) or not cursor:
                    raise _RestError("REST pod list has an unknown pagination")
                if cursor in seen_cursors:
                    raise _RestError("REST pod list repeated a page cursor")
                seen_cursors.add(cursor)
                params = {"cursor": cursor}
            raise _RestError(f"REST pod list has more than {MAX_REST_LIST_PAGES} pages")
        except _RestError as exc:
            return pages, exc

    def _status_after_rest_404(
        self, instance_id: str, response: httpx.Response, deadline: float
    ) -> InstanceStatusResult:
        """Decide what a 404 means: gone only if the complete pod list does not have the pod.

        Raises ``_RestError`` when that cannot be decided.
        """
        if not _is_rest_not_found(response):
            raise _RestError("REST HTTP 404 is not a v2 'not found' answer")
        pages, error = self._list_pods_via_rest(deadline)
        for pod in (pod for pods in pages for pod in pods):
            if pod["id"] == instance_id:
                status = pod.get("status")
                return InstanceStatusResult(
                    supported=True,
                    exists=True,
                    provider_status=status if isinstance(status, str) else None,
                    detail="REST HTTP 404, but the pod is still listed",
                )
        if error is not None:
            raise error
        return InstanceStatusResult(
            supported=True, exists=False, detail="REST HTTP 404 and the pod is not listed"
        )

    def _query_instance_via_rest(self, instance_id: str, deadline: float) -> InstanceStatusResult:
        """Return whether the pod exists; raise ``_RestError`` when that is not clear."""
        response = self._rest_get(f"/pods/{instance_id}", deadline)
        if response.status_code == 404:
            return self._status_after_rest_404(instance_id, response, deadline)
        if response.status_code != 200:
            raise self._rest_status_error("GET", response)
        body = _json_or_none(response)
        if not isinstance(body, dict) or body.get("id") != instance_id:
            raise _RestError("REST returned an unknown pod response")
        status = body.get("status")
        return InstanceStatusResult(
            supported=True,
            exists=True,
            provider_status=status if isinstance(status, str) else None,
            detail="REST returned the pod",
        )

    def _rest_delete_once(self, instance_id: str) -> None:
        """Send one DELETE; raise ``_RestError`` unless the pod is deleted or proven absent."""
        response: httpx.Response | None = None
        try:
            response = self._rest_request("DELETE", f"/pods/{instance_id}", timeout=15.0)
        except _RestError as exc:
            outcome = str(exc)
        else:
            if response.status_code == 204:
                return
            if response.status_code != 404 and not response.is_success:
                raise self._rest_status_error("DELETE", response)
            outcome = f"REST DELETE returned HTTP {response.status_code}"

        deadline = time.monotonic() + DEFAULT_STATUS_CHECK_TIMEOUT_SECONDS
        try:
            if response is not None and response.status_code == 404:
                status = self._status_after_rest_404(instance_id, response, deadline)
            else:
                status = self._query_instance_via_rest(instance_id, deadline)
        except _RestError as exc:
            exc.args = (f"{outcome}; {exc}",)
            raise
        if status.exists is not False:
            raise _RestError(f"{outcome}; {status.detail}", retryable=True)

    def _terminate_via_rest(self, instance_id: str) -> None:
        """Terminate a RunPod pod via the REST API (DELETE /v2/pods/{id}).

        HTTP 204 is success. A 404, another 2xx or a network error is success only when the
        pod is proven absent. 429, 5xx, network errors and a pod that is still listed are
        retried from the DELETE; every other answer fails at once.
        """
        attempt = 1
        while True:
            try:
                self._rest_delete_once(instance_id)
            except _RestError as exc:
                failure = exc
            else:
                logger.info("Terminated RunPod instance %s via REST fallback.", instance_id)
                return

            if failure.auth_error or not failure.retryable:
                break
            if attempt >= self._rest_terminate_attempts:
                break
            base_delay = (
                failure.retry_after
                if failure.retry_after is not None
                else self._rest_retry_backoff_seconds * attempt
            )
            delay = min(base_delay, self._retry_backoff_cap_seconds)
            logger.warning(
                "RunPod REST termination of %s failed (attempt %d/%d: %s); retrying in %.2fs.",
                instance_id,
                attempt,
                self._rest_terminate_attempts,
                failure,
                delay,
            )
            if delay > 0:
                time.sleep(delay)
            attempt += 1

        if failure.auth_error:
            raise AuthenticationError(f"RunPod REST API authentication failed ({failure}).")
        raise ProviderError(str(failure))

    def terminate(self, instance_id: str) -> None:
        """Permanently terminate the RunPod pod (never stops/pauses).

        Attempts GraphQL ``podTerminate`` first (without waiting on 429 lockouts)
        and immediately falls back to RunPod REST ``DELETE /v2/pods/{id}`` on any
        non-authentication ``ProviderError``.

        An acknowledged request is not proof of termination. A repeated call is skipped
        only until ``confirm_terminated`` or ``get_instance_status`` fails to see the pod
        gone; from then on the request is sent again.
        """
        with self._lock:
            instance = self._instances.get(instance_id)
        try:
            with self._lock:
                self._cancel_timers(instance_id)
                if instance is not None:
                    if instance.status == InstanceStatus.TERMINATED:
                        return
                    instance.status = InstanceStatus.TERMINATING
            self._send_terminate(instance_id)
            with self._lock:
                self._cost_cache.pop(instance_id, None)
                if instance is not None:
                    instance.status = InstanceStatus.TERMINATED
        finally:
            # Also on an interrupt: terminate_all() skips TERMINATING, so a pod left in
            # that state would never be terminated by the cleanup at exit.
            with self._lock:
                if instance is not None and instance.status == InstanceStatus.TERMINATING:
                    instance.status = InstanceStatus.ERROR

    def _send_terminate(self, instance_id: str) -> None:
        """Send ``podTerminate``, then the REST fallback; raise unless one was accepted."""
        graphql_error: ProviderError | None = None
        try:
            self._graphql(
                _TERMINATE_POD_MUTATION,
                {"input": {"podId": instance_id}},
                retry_on_429=False,
            )
        except AuthenticationError:
            raise
        except ProviderError as exc:
            graphql_error = exc
            logger.warning(
                "RunPod GraphQL podTerminate failed for %s (%s); falling back to REST DELETE /v2/pods/%s.",
                instance_id,
                exc,
                instance_id,
            )

        if graphql_error is not None:
            try:
                self._terminate_via_rest(instance_id)
            except ProviderError as rest_exc:
                guidance = (
                    f"Manual cleanup required for pod {instance_id}: run "
                    f"`commandinfer down {instance_id}` or "
                    f"`curl -X DELETE {self._rest_api_url}/pods/{instance_id} "
                    f'-H "Authorization: Bearer $RUNPOD_API_KEY"`.'
                )
                print(
                    f"[runpod] ERROR: Failed to terminate pod {instance_id} via both GraphQL "
                    f"({graphql_error}) and REST ({rest_exc}). {guidance}",
                    file=sys.stderr,
                )
                raise TerminationError(
                    f"Failed to terminate RunPod instance {instance_id} "
                    f"(GraphQL: {graphql_error}; REST: {rest_exc}). {guidance}"
                ) from rest_exc

    def _query_instance(self, instance_id: str, deadline: float) -> InstanceStatusResult:
        """Ask GraphQL, then REST if GraphQL gave no answer, whether the pod exists.

        No request is sent after ``deadline``, and none gets a longer timeout than the time left.
        """
        timeout = min(DEFAULT_STATUS_REQUEST_TIMEOUT_SECONDS, deadline - time.monotonic())
        if timeout <= 0:
            return InstanceStatusResult(supported=True, detail="time ran out before the check")
        try:
            data = self._graphql(
                _GET_POD_QUERY,
                {"input": {"podId": instance_id}},
                retry_on_429=False,
                timeout=timeout,
            )
        except AuthenticationError as exc:
            return InstanceStatusResult(supported=True, auth_error=True, detail=str(exc))
        except ProviderError as exc:
            detail = str(exc)
            if getattr(exc, "permission_denied", False):
                return InstanceStatusResult(supported=True, auth_error=True, detail=detail)
        else:
            pod = data.get("pod")
            if "pod" in data and pod is None:
                return InstanceStatusResult(
                    supported=True, exists=False, detail="GraphQL pod: null"
                )
            if isinstance(pod, dict) and pod.get("id") == instance_id:
                status = pod.get("desiredStatus")
                return InstanceStatusResult(
                    supported=True,
                    exists=True,
                    provider_status=status if isinstance(status, str) else None,
                    detail="GraphQL returned the pod",
                )
            detail = "GraphQL returned an unknown pod response"

        try:
            return self._query_instance_via_rest(instance_id, deadline)
        except _RestError as exc:
            return InstanceStatusResult(
                supported=True, auth_error=exc.auth_error, detail=f"{detail}; {exc}"
            )

    def _record_termination_check(self, instance_id: str, result: InstanceStatusResult) -> None:
        """Let an observation, not a past acknowledgement, decide the tracked status."""
        with self._lock:
            instance = self._instances.get(instance_id)
            if result.exists is False:
                self._cancel_timers(instance_id)
                self._cost_cache.pop(instance_id, None)
                if instance is not None:
                    instance.status = InstanceStatus.TERMINATED
            elif instance is not None and instance.status == InstanceStatus.TERMINATED:
                # ERROR makes terminate() and terminate_all() send the request again.
                instance.status = InstanceStatus.ERROR

    def _check_instance(self, instance_id: str, deadline: float) -> InstanceStatusResult:
        """Query the pod and record the answer, also when the query is interrupted."""
        result = InstanceStatusResult(supported=True, detail="the check was interrupted")
        try:
            result = self._query_instance(instance_id, deadline)
        finally:
            self._record_termination_check(instance_id, result)
        return result

    def get_instance_status(self, instance_id: str) -> InstanceStatusResult:
        """Return whether the pod still exists, asking the API once."""
        return self._check_instance(
            instance_id, time.monotonic() + DEFAULT_STATUS_CHECK_TIMEOUT_SECONDS
        )

    def confirm_terminated(self, instance_id: str, *, timeout: float) -> TerminationConfirmation:
        """Poll until the pod is gone (GraphQL ``pod: null`` or proven by REST) or time runs out.

        ``EXITED``, transient errors and permission errors are never a confirmation.
        ``timeout=0`` checks once, within ``DEFAULT_STATUS_CHECK_TIMEOUT_SECONDS``; otherwise
        no request is sent after ``timeout``.
        """
        if not math.isfinite(timeout) or timeout < 0:
            raise ProviderConfigError("confirm_terminated timeout must be finite and >= 0.")
        deadline = time.monotonic() + (timeout or DEFAULT_STATUS_CHECK_TIMEOUT_SECONDS)
        while True:
            result = self._check_instance(instance_id, deadline)
            if result.exists is False or result.auth_error or timeout == 0:
                break
            remaining = deadline - time.monotonic()
            if remaining > 0:
                time.sleep(min(max(self._poll_interval, 0.01), remaining))
            if time.monotonic() >= deadline:
                break

        detail = result.detail
        if result.provider_status:
            detail = f"{detail} (status={result.provider_status})"
        return TerminationConfirmation(
            confirmed=result.exists is False, supported=True, detail=detail
        )

    def _find_via_rest(self, ownership_ref: str) -> OwnershipLookupRoute:
        pages, error = self._list_pods_via_rest(None)
        instance_ids: list[str] = []
        pages_read = 0
        for pods in pages:
            try:
                instance_ids.extend(_matching_pod_ids(pods, ownership_ref))
            except _UnknownResponseShape as exc:
                error = _RestError(str(exc))
                break
            pages_read += 1
        # IDs found before a failure stay visible; ``has_more`` keeps the lookup incomplete.
        return OwnershipLookupRoute(
            name="rest",
            ok=pages_read > 0,
            instance_ids=tuple(dict.fromkeys(instance_ids)),
            has_more=error is not None,
            auth_error=error is not None and error.auth_error,
            error=None if error is None else str(error),
        )

    def _find_via_graphql(self, ownership_ref: str) -> tuple[OwnershipLookupRoute, str | None]:
        account_id: str | None = None
        try:
            data = self._graphql(
                _LIST_PODS_QUERY,
                {},
                retry_on_429=False,
                timeout=DEFAULT_STATUS_REQUEST_TIMEOUT_SECONDS,
            )
            myself = data.get("myself")
            if not isinstance(myself, dict):
                raise _UnknownResponseShape("GraphQL returned no account")
            raw_account_id = myself.get("id")
            if isinstance(raw_account_id, str) and raw_account_id:
                account_id = raw_account_id
            instance_ids = _matching_pod_ids(myself.get("pods"), ownership_ref)
        except (ProviderError, _UnknownResponseShape) as exc:
            route = OwnershipLookupRoute(
                name="graphql",
                auth_error=isinstance(exc, AuthenticationError)
                or getattr(exc, "permission_denied", False),
                error=str(exc),
            )
            return route, account_id
        # myself.pods has no paging: one response holds every pod.
        route = OwnershipLookupRoute(
            name="graphql", ok=True, instance_ids=instance_ids, has_more=False
        )
        return route, account_id

    def find_instances_by_ownership_ref(self, ownership_ref: str) -> OwnershipLookup:
        """Look the reference up through REST and GraphQL; failures stay visible per route."""
        validate_ownership_ref(ownership_ref)
        rest_route = self._find_via_rest(ownership_ref)
        graphql_route, account_id = self._find_via_graphql(ownership_ref)
        return OwnershipLookup(
            ownership_ref=ownership_ref,
            supported=True,
            account_id=account_id,
            routes=(rest_route, graphql_route),
        )

    def record_activity(self, instance_id: str) -> None:
        """Reset the idle watchdog timer for an active instance."""
        with self._lock:
            if instance_id in self._instances:
                self._reset_idle_timer(instance_id)

    def terminate_all(self) -> None:
        """Best-effort termination of all tracked non-terminated instances."""
        with self._lock:
            active_ids = [
                pod_id
                for pod_id, info in self._instances.items()
                if info.status not in (InstanceStatus.TERMINATED, InstanceStatus.TERMINATING)
            ]

        for pod_id in active_ids:
            try:
                self.terminate(pod_id)
            except Exception:  # pragma: no cover - defensive cleanup path
                logger.exception("Failed to terminate RunPod instance %s during cleanup", pod_id)

    def close(self) -> None:
        """Cancel timers, terminate active pods, and close owned HTTP client."""
        if self._closed:
            return
        self._closed = True
        self.terminate_all()
        if self._owns_client:
            self._client.close()

    def _arm_deadman_timers(
        self,
        instance_id: str,
        *,
        max_runtime_seconds: float | None = None,
    ) -> None:
        effective_max_runtime = (
            self._max_runtime_seconds if max_runtime_seconds is None else max_runtime_seconds
        )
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

    def _cancel_timers(self, instance_id: str) -> None:
        for registry in (self._max_runtime_timers, self._idle_timers):
            timer = registry.pop(instance_id, None)
            if timer is not None:
                timer.cancel()

    def _force_terminate(self, instance_id: str, reason: str) -> None:
        logger.warning(
            "Dead-man's switch triggered for RunPod instance %s (%s); terminating.",
            instance_id,
            reason,
        )
        try:
            self.terminate(instance_id)
        except Exception:  # pragma: no cover - background safeguard
            logger.exception("Automatic termination failed for RunPod instance %s", instance_id)
