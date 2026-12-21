"""Common interfaces and models for compute providers."""

from __future__ import annotations

import argparse
import os
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, ClassVar

from commandinfer.config import (
    apply_vllm_overrides,
    normalize_model_config,
)
from commandinfer.config import load_model_config as load_model_config

MANAGEMENT_SECRET_ENV_NAMES: tuple[str, ...] = ("RUNPOD_API_KEY", "HF_TOKEN")


def cap_max_runtime_for_budget(
    max_runtime: float | None,
    *,
    max_budget_usd: float,
    hourly_rate: float,
) -> int:
    """Return the lesser of ``max_runtime`` and the budget-derived runtime cap."""
    budget_cap = max(60, int((max_budget_usd / hourly_rate) * 3600) + 300)
    if max_runtime is None or max_runtime <= 0:
        return budget_cap
    return min(int(max_runtime), budget_cap)


class ProviderError(Exception):
    """Base exception for compute provider errors."""


class ProviderConfigError(ValueError):
    """Raised when provider-specific CLI arguments are invalid (exit 2)."""


@dataclass(frozen=True)
class ProviderCapabilities:
    """Static capability flags advertised by a compute provider."""

    billing: bool = True
    watchdog: bool = False
    volumes: bool = False
    managed_lifecycle: bool = True
    default_concurrency: int = 16
    secret_env: tuple[str, ...] = ()


def validate_provider_capabilities(
    capabilities: Any,
    *,
    provider_name: str | None = None,
) -> ProviderCapabilities:
    """Reject missing capabilities and capability combinations that cannot stop spending."""
    label = f"Provider {provider_name!r} " if provider_name else "Provider "
    if not isinstance(capabilities, ProviderCapabilities):
        raise ProviderConfigError(f"{label}does not declare ProviderCapabilities.")
    if capabilities.billing and not capabilities.managed_lifecycle:
        raise ProviderConfigError(
            f"{label}declares capabilities.billing=True with managed_lifecycle=False; "
            "a billing provider must guarantee instance termination."
        )
    return capabilities


def validate_inference_key_env_name(env_name: str) -> str:
    """Validate an environment variable name used as the inference key source."""
    if not isinstance(env_name, str) or not env_name.strip():
        raise ProviderConfigError(
            "Inference API key environment variable name must be a non-empty string."
        )
    key = env_name.strip()
    if key in MANAGEMENT_SECRET_ENV_NAMES:
        raise ProviderConfigError(
            f"{key} is a cloud management credential and cannot be used as the "
            "inference API key source."
        )
    return key


def validate_inference_key_value(
    value: str | None,
    environ: Mapping[str, str] | None = None,
) -> None:
    """Reject an inference key equal to a non-empty management credential in ``environ``."""
    if not value:
        return
    env = os.environ if environ is None else environ
    for env_name in MANAGEMENT_SECRET_ENV_NAMES:
        secret = env.get(env_name)
        if secret and secret == value:
            raise ProviderConfigError(
                f"Inference API key value matches the management credential in {env_name}; "
                "refusing to reuse it."
            )


class AuthenticationError(ProviderError):
    """Raised when provider API authentication fails or credentials are missing."""


class ProvisionError(ProviderError):
    """Raised when provisioning a GPU instance fails."""


class HealthCheckTimeoutError(ProviderError):
    """Raised when an instance fails to become ready within the timeout."""


class TerminationError(ProviderError):
    """Raised when terminating an instance fails."""


class InstanceStatus(str, Enum):
    """Lifecycle status of a compute instance."""

    PROVISIONING = "provisioning"
    STARTING = "starting"
    READY = "ready"
    TERMINATING = "terminating"
    TERMINATED = "terminated"
    ERROR = "error"


@dataclass
class InstanceInfo:
    """Metadata and connection details for a provisioned GPU instance."""

    instance_id: str
    endpoint_url: str
    provider: str
    gpu_type: str
    model_config: str
    hourly_cost_usd: float = 0.0
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    volume_id: str | None = None
    api_key: str | None = None
    status: InstanceStatus = InstanceStatus.PROVISIONING
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def openai_base_url(self) -> str:
        """Return the OpenAI-compatible /v1 base URL without duplicating /v1."""
        return normalize_openai_base_url(self.endpoint_url)


def normalize_openai_base_url(endpoint_url: str) -> str:
    """Append ``/v1`` unless the normalized endpoint already ends with ``/v1``."""
    stripped = endpoint_url.rstrip("/")
    if stripped.endswith("/v1"):
        return stripped
    return f"{stripped}/v1"


def build_vllm_args(
    config: dict[str, Any],
    *,
    vllm_overrides: Mapping[str, Any] | None = None,
) -> list[str]:
    """Build vLLM CLI arguments from a parsed model config dictionary."""
    effective_config = apply_vllm_overrides(config, vllm_overrides)
    effective_config = normalize_model_config(effective_config)
    model_cfg = effective_config.get("model", {})
    runtime_cfg = effective_config.get("runtime", {})
    vllm_cfg = effective_config.get("vllm", {})

    model_id = model_cfg.get("id")
    if not model_id:
        raise ValueError("Model config is missing required 'model.id'")

    args: list[str] = [
        "--model",
        str(model_id),
        "--host",
        "0.0.0.0",
        "--port",
        str(runtime_cfg.get("port", 8000)),
    ]

    served_name = model_cfg.get("served_model_name")
    if served_name:
        args.extend(["--served-model-name", str(served_name)])

    quantization = model_cfg.get("quantization")
    if quantization:
        args.extend(["--quantization", str(quantization)])

    if vllm_cfg.get("enable_prefix_caching", False):
        args.append("--enable-prefix-caching")

    if "kv_cache_dtype" in vllm_cfg and vllm_cfg["kv_cache_dtype"]:
        args.extend(["--kv-cache-dtype", str(vllm_cfg["kv_cache_dtype"])])

    if "max_num_seqs" in vllm_cfg and vllm_cfg["max_num_seqs"] is not None:
        args.extend(["--max-num-seqs", str(vllm_cfg["max_num_seqs"])])

    if "max_model_len" in vllm_cfg and vllm_cfg["max_model_len"] is not None:
        args.extend(["--max-model-len", str(vllm_cfg["max_model_len"])])

    if "gpu_memory_utilization" in vllm_cfg and vllm_cfg["gpu_memory_utilization"] is not None:
        args.extend(["--gpu-memory-utilization", str(vllm_cfg["gpu_memory_utilization"])])

    if "dtype" in vllm_cfg and vllm_cfg["dtype"]:
        args.extend(["--dtype", str(vllm_cfg["dtype"])])

    if vllm_cfg.get("trust_remote_code", False):
        args.append("--trust-remote-code")

    if vllm_cfg.get("enable_auto_tool_choice", False):
        args.append("--enable-auto-tool-choice")

    if vllm_cfg.get("tool_call_parser"):
        args.extend(["--tool-call-parser", str(vllm_cfg["tool_call_parser"])])

    if vllm_cfg.get("tool_parser_plugin"):
        args.extend(["--tool-parser-plugin", str(vllm_cfg["tool_parser_plugin"])])

    if vllm_cfg.get("reasoning_parser"):
        args.extend(["--reasoning-parser", str(vllm_cfg["reasoning_parser"])])

    if vllm_cfg.get("reasoning_parser_plugin"):
        args.extend(["--reasoning-parser-plugin", str(vllm_cfg["reasoning_parser_plugin"])])

    extra_args = vllm_cfg.get("extra_args") or []
    args.extend(str(arg) for arg in extra_args)

    return args


class ComputeProvider(ABC):
    """Abstract base class for cloud/local GPU compute providers.

    All provider implementations must support lifecycle management with strict
    termination semantics to prevent idle billing.
    """

    name: ClassVar[str] = ""
    capabilities: ClassVar[ProviderCapabilities] = ProviderCapabilities()
    default_model_config: ClassVar[str | None] = "qwen3.8-27b"

    @classmethod
    def add_cli_arguments(cls, parser: argparse.ArgumentParser, subcommand: str) -> None:
        """Register provider-specific CLI arguments for ``subcommand``."""

    @classmethod
    def validate_cli_args(cls, args: argparse.Namespace, subcommand: str) -> None:
        """Validate provider-specific CLI arguments before any provisioning."""

    @classmethod
    def from_cli_args(cls, args: argparse.Namespace, **common: Any) -> ComputeProvider:
        """Create a provider instance from parsed CLI arguments."""
        return cls(**common)

    @classmethod
    def endpoint_for_record(cls, record: Mapping[str, Any]) -> str:
        """Return the OpenAI-compatible base URL for a saved state record."""
        raw_url = record.get("openai_base_url") or record.get("endpoint_url")
        if not raw_url:
            raise ProviderError("Instance record has no endpoint URL.")
        return normalize_openai_base_url(str(raw_url))

    @classmethod
    def hourly_rate(cls, gpu_type: str, **options: Any) -> float:
        """Return the estimated hourly USD rate for a GPU type."""
        return 0.0

    def secret_env_names(self) -> tuple[str, ...]:
        """Return environment variable names holding secrets for this provider instance."""
        return tuple(self.capabilities.secret_env)

    @abstractmethod
    def provision(
        self,
        gpu_type: str,
        model_config: str,
        volume_id: str | None = None,
    ) -> InstanceInfo:
        """Create and start a GPU instance for the given model configuration.

        Args:
            gpu_type: Target GPU type identifier (e.g. ``"NVIDIA L40S"``).
            model_config: Path or name of the model YAML config.
            volume_id: Optional persistent network volume ID to mount at ``/workspace``.

        Returns:
            InstanceInfo containing the instance ID and OpenAI-compatible endpoint URL.
        """

    @abstractmethod
    def wait_until_ready(self, instance_id: str, timeout: int = 180) -> str:
        """Poll ``/v1/models`` until HTTP 200 is returned and return the ready endpoint URL."""

    @abstractmethod
    def get_cost_estimate(self, instance_id: str) -> float:
        """Calculate estimated cumulative cost (USD) from launch time and hourly rate."""

    @abstractmethod
    def terminate(self, instance_id: str) -> None:
        """Permanently terminate the instance to stop all billing immediately.

        Implementations MUST terminate (delete) rather than stop/pause the instance.
        """

    def discard_provisioned_instance(self, instance_id: str) -> None:
        """Remove an instance from in-memory tracking and timers without terminating it."""
        lock = getattr(self, "_lock", None)
        if lock is not None and hasattr(lock, "__enter__"):
            with lock:
                self._discard_provisioned_instance_unlocked(instance_id)
        else:
            self._discard_provisioned_instance_unlocked(instance_id)

    def _discard_provisioned_instance_unlocked(self, instance_id: str) -> None:
        instances = getattr(self, "_instances", None)
        if isinstance(instances, dict):
            instances.pop(instance_id, None)
        for attr in ("_created_at", "_effective_rates"):
            mapping = getattr(self, attr, None)
            if isinstance(mapping, dict):
                mapping.pop(instance_id, None)
        for attr in ("_max_runtime_timers", "_idle_timers"):
            timers = getattr(self, attr, None)
            if isinstance(timers, dict):
                timer = timers.pop(instance_id, None)
                if timer is not None:
                    try:
                        timer.cancel()
                    except Exception:
                        pass

    @contextmanager
    def managed_instance(
        self,
        gpu_type: str,
        model_config: str,
        volume_id: str | None = None,
        timeout: int = 180,
        vllm_overrides: Mapping[str, Any] | None = None,
        on_provisioned: Callable[[InstanceInfo], None] | None = None,
        on_terminated: Callable[[InstanceInfo], None] | None = None,
    ) -> Iterator[InstanceInfo]:
        """Provision, wait for readiness, and guarantee termination on exit.

        ``on_provisioned`` runs immediately after ``provision`` returns (before
        readiness waiting) and ``on_terminated`` runs only after ``terminate``
        succeeds. Both hooks are optional for backward compatibility.
        """
        try:
            entry_capabilities = self.capabilities
        except Exception:
            entry_capabilities = None
        validate_provider_capabilities(
            entry_capabilities,
            provider_name=self.name or type(self).__name__,
        )
        assert isinstance(entry_capabilities, ProviderCapabilities)
        entry_managed_lifecycle = entry_capabilities.managed_lifecycle
        provision_kwargs: dict[str, Any] = {
            "gpu_type": gpu_type,
            "model_config": model_config,
            "volume_id": volume_id,
        }
        if vllm_overrides:
            provision_kwargs["vllm_overrides"] = vllm_overrides
        startup_guard_factory = getattr(self, "command_startup_guard", None)
        startup_guard_cm = (
            startup_guard_factory() if callable(startup_guard_factory) else nullcontext()
        )
        instance: InstanceInfo | None = None
        skip_termination_override = False
        try:
            with startup_guard_cm as startup_guard:
                instance = self.provision(**provision_kwargs)
                if on_provisioned is not None:
                    try:
                        on_provisioned(instance)
                    except BaseException as exc:
                        if getattr(exc, "skip_termination", False):
                            skip_termination_override = True
                            discard = getattr(self, "discard_provisioned_instance", None)
                            if callable(discard):
                                try:
                                    discard(instance.instance_id)
                                except Exception:
                                    pass
                        raise
                if startup_guard is not None:
                    finish_guard = getattr(self, "finish_startup_interrupt_guard", None)
                    if callable(finish_guard):
                        try:
                            finish_guard(instance.instance_id, startup_guard)
                        except BaseException as exc:
                            if getattr(exc, "skip_termination", False):
                                skip_termination_override = True
                            raise
            assert instance is not None
            ready_url = self.wait_until_ready(instance.instance_id, timeout=timeout)
            instance.endpoint_url = ready_url
            instance.status = InstanceStatus.READY
            yield instance
        finally:
            if instance is not None:
                final_managed_lifecycle: bool | None = None
                final_billing: bool | None = None
                try:
                    final_capabilities = self.capabilities
                except Exception:
                    final_capabilities = None
                if isinstance(final_capabilities, ProviderCapabilities):
                    managed_flag = final_capabilities.managed_lifecycle
                    billing_flag = final_capabilities.billing
                    if isinstance(managed_flag, bool):
                        final_managed_lifecycle = managed_flag
                    if isinstance(billing_flag, bool):
                        final_billing = billing_flag
                skip_termination = skip_termination_override or (
                    entry_managed_lifecycle is False
                    and final_managed_lifecycle is False
                    and final_billing is False
                )
                if not skip_termination:
                    self.terminate(instance.instance_id)
                    if on_terminated is not None:
                        on_terminated(instance)


def has_custom_hourly_rate(provider_target: Any) -> bool:
    """Return True when ``provider_target`` overrides ComputeProvider.hourly_rate."""
    hourly_rate_fn = getattr(provider_target, "hourly_rate", None)
    if not callable(hourly_rate_fn):
        return False
    hourly_func = getattr(hourly_rate_fn, "__func__", hourly_rate_fn)
    base_func = getattr(ComputeProvider.hourly_rate, "__func__", ComputeProvider.hourly_rate)
    return hourly_func is not base_func
