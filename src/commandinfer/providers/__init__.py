"""Compute provider package for CommandInfer."""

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
    build_vllm_args,
    load_model_config,
)
from commandinfer.providers.command import CommandProvider
from commandinfer.providers.registry import (
    DEFAULT_PROVIDER,
    UnknownProviderError,
    available_providers,
    get_provider_class,
    register_provider,
)
from commandinfer.providers.runpod import RunPodProvider
from commandinfer.providers.endpoint import EndpointProvider

__all__ = [
    "AuthenticationError",
    "CommandProvider",
    "ComputeProvider",
    "DEFAULT_PROVIDER",
    "EndpointProvider",
    "HealthCheckTimeoutError",
    "InstanceInfo",
    "InstanceStatus",
    "ProviderCapabilities",
    "ProviderConfigError",
    "ProviderError",
    "ProvisionError",
    "RunPodProvider",
    "TerminationError",
    "UnknownProviderError",
    "available_providers",
    "build_vllm_args",
    "get_provider_class",
    "load_model_config",
    "register_provider",
]
