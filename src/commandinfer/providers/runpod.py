"""RunPod compute provider implementation with dead-man's switch protection."""

from __future__ import annotations

import argparse
import atexit
import logging
import math
import os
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
    ProviderCapabilities,
    ProviderConfigError,
    ProviderError,
    ProvisionError,
    TerminationError,
    apply_vllm_overrides,
    build_vllm_args,
    cap_max_runtime_for_budget,
    load_model_config,
    normalize_openai_base_url,
)

logger = logging.getLogger(__name__)

RUNPOD_GRAPHQL_URL = "https://api.runpod.io/graphql"
RUNPOD_REST_API_URL = "https://rest.runpod.io/v1"
RUNPOD_PROXY_URL_TEMPLATE = "https://{pod_id}-{port}.proxy.runpod.net"

DEFAULT_MAX_HEALTH_AUTH_ERRORS = 3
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
        if subcommand == "batch":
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
        if subcommand != "batch":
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

    def _graphql(
        self,
        query: str,
        variables: dict[str, Any],
        *,
        retry_on_429: bool = True,
    ) -> dict[str, Any]:
        """Execute a RunPod GraphQL request and return the ``data`` payload."""
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": self._user_agent,
        }
        max_attempts = (1 + self._max_graphql_retries) if retry_on_429 else 1

        for attempt in range(1, max_attempts + 1):
            try:
                response = self._client.post(
                    self._api_url,
                    json={"query": query, "variables": variables},
                    headers=headers,
                )
            except httpx.HTTPError as exc:
                raise ProviderError(f"RunPod API request failed: {exc}") from exc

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
                raise ProviderError(f"RunPod API returned HTTP 429: {response.text}")

            try:
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                raise ProviderError(
                    f"RunPod API returned HTTP {response.status_code}: {response.text}"
                ) from exc

            payload = response.json()
            if payload.get("errors"):
                messages = "; ".join(str(err.get("message", err)) for err in payload["errors"])
                raise ProviderError(f"RunPod GraphQL error: {messages}")

            data = payload.get("data")
            if not isinstance(data, dict):
                raise ProviderError(f"Unexpected RunPod GraphQL response: {payload}")
            return data

        raise ProviderError("RunPod GraphQL request exhausted retry attempts.")

    def provision(
        self,
        gpu_type: str,
        model_config: str,
        volume_id: str | None = None,
        fallback_gpus: list[str] | None = None,
        vllm_overrides: Mapping[str, Any] | None = None,
    ) -> InstanceInfo:
        """Create and start a RunPod GPU pod with optional Network Volume mount.

        If provisioning the primary ``gpu_type`` fails (e.g., out of stock in the
        Network Volume's data center), automatically tries each GPU in
        ``fallback_gpus`` (or ``hardware.fallback_gpus`` from the model config).
        """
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

            pod_input: dict[str, Any] = {
                "cloudType": self._cloud_type,
                "gpuCount": 1,
                "gpuTypeId": gpu_type_id,
                "name": f"commandinfer-{config_name}-{int(time.time())}",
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
                errors.append(f"{gpu_type_id}: {exc}")
                logger.warning(
                    "RunPod provision failed for GPU %s (%s); trying next fallback if available.",
                    gpu_type_id,
                    exc,
                )
                continue

            candidate_pod = data.get("podFindAndDeployOnDemand")
            if candidate_pod and candidate_pod.get("id"):
                pod = candidate_pod
                selected_gpu_type_id = gpu_type_id
                break
            errors.append(f"{gpu_type_id}: RunPod did not return a pod ID ({data})")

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
                last_error = str(exc)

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

    def _terminate_via_rest(self, instance_id: str) -> None:
        """Terminate a RunPod pod via the REST API (DELETE /v1/pods/{id}).

        Treats HTTP 200, 204, and 404 (already deleted) as idempotent success,
        retries transient 429/5xx/network errors with short backoff, and performs
        a best-effort GET verification only when DELETE outcome is ambiguous.
        """
        pod_url = f"{self._rest_api_url}/pods/{instance_id}"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "User-Agent": self._user_agent,
        }
        last_error: str = "unknown error"

        for attempt in range(1, self._rest_terminate_attempts + 1):
            ambiguous = False
            try:
                response = self._client.delete(pod_url, headers=headers, timeout=15.0)
            except httpx.HTTPError as exc:
                last_error = f"REST DELETE network error: {exc}"
                ambiguous = True
                # Best-effort check if pod was already deleted despite network error
                try:
                    verify_resp = self._client.get(pod_url, headers=headers, timeout=10.0)
                    if verify_resp.status_code == 404:
                        logger.info(
                            "REST GET confirmed RunPod instance %s is already deleted (HTTP 404).",
                            instance_id,
                        )
                        return
                except httpx.HTTPError:
                    pass
            else:
                if response.status_code in (200, 204, 404):
                    logger.info(
                        "Terminated RunPod instance %s via REST fallback (HTTP %d).",
                        instance_id,
                        response.status_code,
                    )
                    return

                if response.status_code in (401, 403):
                    raise AuthenticationError(
                        f"RunPod REST API authentication failed (HTTP {response.status_code})."
                    )

                last_error = f"REST DELETE returned HTTP {response.status_code}: {response.text}"
                if response.status_code != 429 and response.status_code < 500:
                    raise ProviderError(last_error)

                if attempt < self._rest_terminate_attempts:
                    raw_delay = (
                        self._parse_retry_after_seconds(response)
                        if response.status_code == 429
                        else None
                    )
                    base_delay = (
                        raw_delay
                        if raw_delay is not None
                        else (self._rest_retry_backoff_seconds * attempt)
                    )
                    delay = min(base_delay, self._retry_backoff_cap_seconds)
                    logger.warning(
                        "RunPod REST DELETE for %s returned HTTP %d (attempt %d/%d); retrying in %.2fs.",
                        instance_id,
                        response.status_code,
                        attempt,
                        self._rest_terminate_attempts,
                        delay,
                    )
                    if delay > 0:
                        time.sleep(delay)
                    continue

            if ambiguous and attempt < self._rest_terminate_attempts:
                delay = min(
                    self._rest_retry_backoff_seconds * attempt,
                    self._retry_backoff_cap_seconds,
                )
                logger.warning(
                    "RunPod REST DELETE for %s hit network error (attempt %d/%d); retrying in %.2fs.",
                    instance_id,
                    attempt,
                    self._rest_terminate_attempts,
                    delay,
                )
                if delay > 0:
                    time.sleep(delay)

        raise ProviderError(last_error)

    def terminate(self, instance_id: str) -> None:
        """Permanently terminate the RunPod pod (never stops/pauses).

        Attempts GraphQL ``podTerminate`` first (without waiting on 429 lockouts)
        and immediately falls back to RunPod REST ``DELETE /v1/pods/{id}`` on any
        non-authentication ``ProviderError``.
        """
        with self._lock:
            self._cancel_timers(instance_id)
            instance = self._instances.get(instance_id)
            if instance is not None:
                if instance.status == InstanceStatus.TERMINATED:
                    return
                instance.status = InstanceStatus.TERMINATING

        graphql_error: ProviderError | None = None
        try:
            self._graphql(
                _TERMINATE_POD_MUTATION,
                {"input": {"podId": instance_id}},
                retry_on_429=False,
            )
        except AuthenticationError:
            with self._lock:
                if instance is not None:
                    instance.status = InstanceStatus.ERROR
            raise
        except ProviderError as exc:
            graphql_error = exc
            logger.warning(
                "RunPod GraphQL podTerminate failed for %s (%s); falling back to REST DELETE /v1/pods/%s.",
                instance_id,
                exc,
                instance_id,
            )

        if graphql_error is not None:
            try:
                self._terminate_via_rest(instance_id)
            except ProviderError as rest_exc:
                with self._lock:
                    if instance is not None:
                        instance.status = InstanceStatus.ERROR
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

        with self._lock:
            self._cost_cache.pop(instance_id, None)
            if instance is not None:
                instance.status = InstanceStatus.TERMINATED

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
