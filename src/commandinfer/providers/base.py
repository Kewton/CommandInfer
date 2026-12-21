"""Common interfaces and models for compute providers."""

from __future__ import annotations

import argparse
import os
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Any, ClassVar

import yaml

MANAGEMENT_SECRET_ENV_NAMES: tuple[str, ...] = ("RUNPOD_API_KEY", "HF_TOKEN")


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


def load_model_config(model_config: str | Path) -> dict[str, Any]:
    """Load a model configuration YAML by path or config name.

    Accepts either a direct file path (e.g. ``./my-model.yaml``) or a short
    config name (e.g. ``qwen3.8-27b``). A path that does not exist falls back,
    by file name, to the model configs bundled in ``commandinfer.configs``, so
    ``configs/qwen3.8-27b.yaml`` and ``qwen3.8-27b.yaml`` keep working.
    """
    candidate: Path | Traversable = Path(model_config)
    if not candidate.exists():
        bundled = files("commandinfer.configs")
        name = Path(model_config).name
        if Path(model_config).suffix in {".yaml", ".yml"}:
            candidate = bundled / name
        else:
            candidate = bundled / f"{name}.yaml"

    if not candidate.is_file():
        raise FileNotFoundError(f"Model config file not found: {model_config}")

    with candidate.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError(f"Model config must be a YAML mapping: {candidate}")

    return data


def apply_vllm_overrides(
    config: dict[str, Any],
    vllm_overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a shallow copy of ``config`` with non-None ``vllm`` overrides applied."""
    if not vllm_overrides:
        return config

    filtered = {k: v for k, v in vllm_overrides.items() if v is not None}
    if not filtered:
        return config

    for int_key in ("max_model_len", "max_num_seqs"):
        if int_key in filtered:
            val = filtered[int_key]
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(
                    f"vllm override '{int_key}' must be a positive integer, got {val!r}"
                )

    updated = dict(config)
    vllm_cfg = dict(config.get("vllm") or {})
    vllm_cfg.update(filtered)
    updated["vllm"] = vllm_cfg
    return updated


def build_vllm_args(
    config: dict[str, Any],
    *,
    vllm_overrides: Mapping[str, Any] | None = None,
) -> list[str]:
    """Build vLLM CLI arguments from a parsed model config dictionary."""
    effective_config = apply_vllm_overrides(config, vllm_overrides)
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

    @contextmanager
    def managed_instance(
        self,
        gpu_type: str,
        model_config: str,
        volume_id: str | None = None,
        timeout: int = 180,
        vllm_overrides: Mapping[str, Any] | None = None,
    ) -> Iterator[InstanceInfo]:
        """Provision, wait for readiness, and guarantee termination on exit."""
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
        instance = self.provision(**provision_kwargs)
        try:
            ready_url = self.wait_until_ready(instance.instance_id, timeout=timeout)
            instance.endpoint_url = ready_url
            instance.status = InstanceStatus.READY
            yield instance
        finally:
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
            skip_termination = (
                entry_managed_lifecycle is False
                and final_managed_lifecycle is False
                and final_billing is False
            )
            if not skip_termination:
                self.terminate(instance.instance_id)
