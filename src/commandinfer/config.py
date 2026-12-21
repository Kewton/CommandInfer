"""Model config and rate-table loading with user configuration overrides."""

from __future__ import annotations

import copy
import math
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Any

import yaml

REDACTED = "***"
YAML_SUFFIXES = (".yaml", ".yml")
SERVING_KEYS: tuple[str, ...] = (
    "image",
    "port",
    "health_check_path",
    "startup_timeout_seconds",
)
RATE_CLOUD_TIERS: tuple[str, ...] = ("SECURE", "COMMUNITY")
RUNPOD_GPU_TYPE_ALIASES: dict[str, str] = {
    "rtx pro 6000": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
    "rtx pro 6000 blackwell": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
    "nvidia rtx pro 6000 blackwell server edition": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
    "b200": "NVIDIA B200",
    "nvidia b200": "NVIDIA B200",
    "l40s": "NVIDIA L40S",
    "nvidia l40s": "NVIDIA L40S",
    "a6000": "NVIDIA RTX A6000",
    "rtx a6000": "NVIDIA RTX A6000",
    "nvidia rtx a6000": "NVIDIA RTX A6000",
    "rtx 6000 ada": "NVIDIA RTX 6000 Ada Generation",
    "nvidia rtx 6000 ada generation": "NVIDIA RTX 6000 Ada Generation",
    "a100": "NVIDIA A100 80GB PCIe",
    "a100-80gb": "NVIDIA A100 80GB PCIe",
}

RateOverrides = dict[str, dict[str, dict[str, float]]]


def normalize_runpod_gpu_type(gpu_type: str) -> str:
    """Normalize a friendly RunPod GPU name or alias to its RunPod GPU type ID."""
    return RUNPOD_GPU_TYPE_ALIASES.get(gpu_type.strip().lower(), gpu_type.strip())


class ConfigError(ValueError):
    """Raised when a model config or rates.yaml is invalid (CLI exit 2)."""


@dataclass(frozen=True)
class ModelConfigSource:
    """Where a model configuration was loaded from."""

    kind: str
    path: str
    overrides_bundled: bool = False


@dataclass(frozen=True)
class ModelConfigEntry:
    """One model config available to ``commandinfer config list``."""

    name: str
    kind: str
    path: str
    overrides_bundled: bool


def get_user_config_dir() -> Path:
    """Return the user configuration directory, reading ``COMMANDINFER_CONFIG_DIR`` per call."""
    raw = os.environ.get("COMMANDINFER_CONFIG_DIR")
    if raw is not None and raw.strip():
        return Path(raw.strip()).expanduser()
    return Path.home() / ".config" / "commandinfer"


def get_user_configs_dir() -> Path:
    """Return the user model config directory (``configs/``)."""
    return get_user_config_dir() / "configs"


def get_user_providers_dir() -> Path:
    """Return the user provider config directory (``providers/``)."""
    return get_user_config_dir() / "providers"


def get_user_rates_path() -> Path:
    """Return the user rate override path (``rates.yaml``)."""
    return get_user_config_dir() / "rates.yaml"


def bundled_configs_dir() -> Traversable:
    """Return the model configs shipped inside the ``commandinfer.configs`` package."""
    return files("commandinfer.configs")


def display_path(path: str | Path | Traversable) -> str:
    """Replace the current home directory prefix with ``~`` for display."""
    text = str(path)
    try:
        home = str(Path.home())
    except (KeyError, RuntimeError):
        return text
    if text == home:
        return "~"
    prefix = home + os.sep
    if text.startswith(prefix):
        return "~" + text[len(home) :]
    return text


def _read_yaml_mapping(path: Any, *, label: str, allow_empty: bool = True) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None) or getattr(exc, "context_mark", None)
        if mark is not None:
            line = mark.line + 1
            column = mark.column + 1
            raise ConfigError(
                f"{label}: YAML syntax error at line {line}, column {column}"
            ) from None
        raise ConfigError(f"{label}: YAML syntax error") from None
    except UnicodeDecodeError:
        raise ConfigError(f"{label}: cannot decode file as UTF-8") from None
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        raise ConfigError(f"{label}: cannot read file: {reason}") from None

    if data is None:
        if allow_empty:
            return {}
        raise ConfigError(f"{label}: model config must not be empty")
    if not isinstance(data, dict):
        raise ConfigError(f"{label}: must be a YAML mapping")
    if not allow_empty and not data:
        raise ConfigError(f"{label}: model config must not be empty")
    return data


def _typed_equal(first: Any, second: Any) -> bool:
    if type(first) is not type(second):
        return False
    if isinstance(first, dict):
        if set(first.keys()) != set(second.keys()):
            return False
        return all(_typed_equal(first[key], second[key]) for key in first)
    if isinstance(first, list):
        return len(first) == len(second) and all(
            _typed_equal(left, right) for left, right in zip(first, second)
        )
    return bool(first == second)


def _section_mapping(data: Mapping[str, Any], name: str, *, label: str) -> dict[str, Any]:
    raw = data.get(name)
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{label}: '{name}' must be a mapping")
    return {str(key): copy.deepcopy(value) for key, value in raw.items()}


def _merge_field(
    target: dict[str, Any],
    key: str,
    value: Any,
    *,
    label: str,
    field_name: str,
) -> None:
    if key in target:
        if not _typed_equal(target[key], value):
            raise ConfigError(
                f"{label}: conflicting values between legacy and new config formats "
                f"for '{field_name}'"
            )
        return
    target[key] = copy.deepcopy(value)


def normalize_model_config(
    data: Mapping[str, Any],
    *,
    source: str | None = None,
) -> dict[str, Any]:
    """Normalize legacy and new model config formats into one dictionary."""
    label = source or "model config"
    if not isinstance(data, Mapping):
        raise ConfigError(f"{label}: must be a YAML mapping")

    result: dict[str, Any] = {}
    known_sections = {"model", "serving", "providers", "hardware", "runtime", "vllm", "env"}
    for key, value in data.items():
        if key not in known_sections:
            result[key] = copy.deepcopy(value)

    model = _section_mapping(data, "model", label=label)
    hardware = _section_mapping(data, "hardware", label=label)
    runtime = _section_mapping(data, "runtime", label=label)
    legacy_vllm = _section_mapping(data, "vllm", label=label)
    legacy_env = _section_mapping(data, "env", label=label)
    serving_raw = _section_mapping(data, "serving", label=label)
    providers_raw = _section_mapping(data, "providers", label=label)

    raw_serving = data.get("serving")
    has_new_serving_vllm = isinstance(raw_serving, Mapping) and "vllm" in raw_serving
    raw_serving_vllm = serving_raw.get("vllm")
    if raw_serving_vllm is None:
        serving_vllm_raw: dict[str, Any] = {}
    elif isinstance(raw_serving_vllm, Mapping):
        serving_vllm_raw = {
            str(key): copy.deepcopy(value) for key, value in raw_serving_vllm.items()
        }
    else:
        raise ConfigError(f"{label}: 'serving.vllm' must be a mapping")

    non_vllm_engine = "engine" in runtime and runtime["engine"] != "vllm"
    if non_vllm_engine and (has_new_serving_vllm or bool(legacy_vllm)):
        raise ConfigError(
            f"{label}: 'runtime.engine' other than 'vllm' conflicts with 'serving.vllm'"
        )

    serving_vllm: dict[str, Any] = {}
    env_merged: dict[str, Any] = copy.deepcopy(legacy_env)
    had_env = bool(legacy_env) or "env" in serving_vllm_raw
    if not non_vllm_engine:
        for key, value in runtime.items():
            if key == "engine":
                continue
            _merge_field(
                serving_vllm,
                key,
                value,
                label=label,
                field_name=f"serving.vllm.{key}",
            )
        for key, value in legacy_vllm.items():
            _merge_field(
                serving_vllm,
                key,
                value,
                label=label,
                field_name=f"serving.vllm.{key}",
            )

        if "env" in serving_vllm_raw:
            raw_env = serving_vllm_raw.get("env")
            if raw_env is None:
                raw_env = {}
            if not isinstance(raw_env, Mapping):
                raise ConfigError(f"{label}: 'serving.vllm.env' must be a mapping")
            for key, value in raw_env.items():
                env_key = str(key)
                if env_key in env_merged and not _typed_equal(env_merged[env_key], value):
                    raise ConfigError(
                        f"{label}: conflicting values between legacy and new config formats "
                        f"for 'env.{env_key}'"
                    )
                if env_key not in env_merged:
                    env_merged[env_key] = copy.deepcopy(value)

        for key, value in serving_vllm_raw.items():
            if key == "env":
                continue
            _merge_field(
                serving_vllm,
                key,
                value,
                label=label,
                field_name=f"serving.vllm.{key}",
            )
        if had_env:
            serving_vllm["env"] = copy.deepcopy(env_merged)

    runtime_view = copy.deepcopy(runtime)
    has_serving_runtime = any(key in serving_vllm for key in SERVING_KEYS)
    if "engine" not in runtime_view and (has_new_serving_vllm or has_serving_runtime):
        runtime_view["engine"] = "vllm"
    for key in SERVING_KEYS:
        if key in serving_vllm and key not in runtime_view:
            runtime_view[key] = copy.deepcopy(serving_vllm[key])

    vllm_view = {
        key: copy.deepcopy(value)
        for key, value in serving_vllm.items()
        if key not in SERVING_KEYS and key != "env"
    }

    raw_runpod = providers_raw.get("runpod")
    if raw_runpod is None:
        runpod_raw: dict[str, Any] = {}
    elif isinstance(raw_runpod, Mapping):
        runpod_raw = {str(key): copy.deepcopy(value) for key, value in raw_runpod.items()}
    else:
        raise ConfigError(f"{label}: 'providers.runpod' must be a mapping")

    providers_runpod: dict[str, Any] = {}
    for key, value in hardware.items():
        _merge_field(
            providers_runpod,
            key,
            value,
            label=label,
            field_name=f"providers.runpod.{key}",
        )
    for key, value in runpod_raw.items():
        _merge_field(
            providers_runpod,
            key,
            value,
            label=label,
            field_name=f"providers.runpod.{key}",
        )

    serving = copy.deepcopy(serving_raw)
    if non_vllm_engine:
        serving.pop("vllm", None)
    else:
        serving["vllm"] = copy.deepcopy(serving_vllm)
    providers = copy.deepcopy(providers_raw)
    providers["runpod"] = copy.deepcopy(providers_runpod)

    result["model"] = model
    result["serving"] = serving
    result["providers"] = providers
    result["hardware"] = copy.deepcopy(providers_runpod)
    result["runtime"] = runtime_view
    result["vllm"] = vllm_view
    if had_env:
        result["env"] = copy.deepcopy(env_merged)
    return result


def apply_vllm_overrides(
    config: dict[str, Any],
    vllm_overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a copy of ``config`` with non-None ``vllm`` overrides applied to both views."""
    if not vllm_overrides:
        return config

    filtered = {key: value for key, value in vllm_overrides.items() if value is not None}
    if not filtered:
        return config

    for int_key in ("max_model_len", "max_num_seqs"):
        if int_key in filtered:
            value = filtered[int_key]
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(
                    f"vllm override '{int_key}' must be a positive integer, got {value!r}"
                )

    serving_existing = config.get("serving")
    serving_vllm: dict[str, Any] = {}
    if isinstance(serving_existing, Mapping):
        raw_vllm = serving_existing.get("vllm")
        if isinstance(raw_vllm, Mapping):
            serving_vllm = {str(key): copy.deepcopy(value) for key, value in raw_vllm.items()}

    top_existing = config.get("vllm")
    top_vllm = (
        {str(key): copy.deepcopy(value) for key, value in top_existing.items()}
        if isinstance(top_existing, Mapping)
        else {}
    )

    args_cfg = dict(top_vllm)
    for key, value in serving_vllm.items():
        if key in SERVING_KEYS or key == "env":
            continue
        if key in args_cfg and not _typed_equal(args_cfg[key], value):
            raise ConfigError(
                f"conflicting values between legacy and new config formats for 'serving.vllm.{key}'"
            )
        args_cfg[key] = copy.deepcopy(value)
    args_cfg.update(copy.deepcopy(filtered))

    updated = dict(config)
    updated["vllm"] = copy.deepcopy(args_cfg)
    serving_updated = (
        copy.deepcopy(dict(serving_existing)) if isinstance(serving_existing, Mapping) else {}
    )
    new_serving_vllm = copy.deepcopy(serving_vllm)
    new_serving_vllm.update(copy.deepcopy(args_cfg))
    serving_updated["vllm"] = new_serving_vllm
    updated["serving"] = serving_updated
    return updated


def _candidate_names(spec: str | Path) -> list[str]:
    candidate = Path(spec).expanduser()
    if candidate.suffix.lower() in YAML_SUFFIXES:
        return [candidate.name]
    return [f"{candidate.name}.yaml", f"{candidate.name}.yml"]


def _is_broken_symlink(path: Any) -> bool:
    try:
        is_symlink = getattr(path, "is_symlink", None)
        if callable(is_symlink) and is_symlink():
            return not bool(path.exists())
    except OSError:
        return False
    return False


def _path_present(path: Any) -> bool:
    try:
        if path.exists():
            return True
    except OSError:
        return True
    try:
        is_symlink = getattr(path, "is_symlink", None)
        return bool(callable(is_symlink) and is_symlink())
    except OSError:
        return False


def _validate_model_config_path(path: Any) -> None:
    label = display_path(path)
    if _is_broken_symlink(path):
        raise ConfigError(f"{label}: broken symbolic link")
    if not path.is_file():
        raise ConfigError(f"{label}: model config is not a file")


def _bundled_exists(names: list[str]) -> bool:
    bundled = bundled_configs_dir()
    return any(_path_present(bundled / name) for name in names)


def _find_model_config_by_name(
    spec: str | Path,
    *,
    include_user: bool,
) -> tuple[str, Path | Traversable, bool]:
    names = _candidate_names(spec)
    if include_user:
        user_dir = get_user_configs_dir()
        for name in names:
            user_path = user_dir / name
            if _path_present(user_path):
                return "user", user_path, _bundled_exists(names)

    bundled = bundled_configs_dir()
    for name in names:
        bundled_path = bundled / name
        if _path_present(bundled_path):
            return "bundled", bundled_path, False
    raise FileNotFoundError(f"Model config file not found: {spec}")


def _locate_model_config(
    spec: str | Path,
    *,
    include_user: bool,
) -> tuple[str, Path | Traversable, bool]:
    candidate = Path(spec).expanduser()
    if _is_broken_symlink(candidate):
        raise ConfigError(f"{display_path(candidate)}: broken symbolic link")
    if candidate.exists():
        if not candidate.is_file():
            raise FileNotFoundError(f"Model config file not found: {spec}")
        return "explicit", candidate, False

    kind, path, overrides_bundled = _find_model_config_by_name(spec, include_user=include_user)
    _validate_model_config_path(path)
    return kind, path, overrides_bundled


def load_model_config_with_source(
    model_config: str | Path,
    *,
    include_user: bool = True,
) -> tuple[dict[str, Any], ModelConfigSource]:
    """Load and normalize a model config, returning its source alongside the config."""
    kind, path, overrides_bundled = _locate_model_config(model_config, include_user=include_user)
    label = display_path(path)
    data = _read_yaml_mapping(path, label=label, allow_empty=False)
    normalized = normalize_model_config(data, source=label)
    source = ModelConfigSource(
        kind=kind,
        path=str(path),
        overrides_bundled=overrides_bundled,
    )
    return normalized, source


def load_model_config(
    model_config: str | Path,
    *,
    include_user: bool = True,
) -> dict[str, Any]:
    """Load a model config YAML by path or config name.

    Search order is an existing path, the user's ``configs/`` directory, then
    the bundled ``commandinfer.configs`` package. The result contains both the
    new (``serving.vllm`` / ``providers.runpod``) and legacy top-level views.
    """
    config, _source = load_model_config_with_source(model_config, include_user=include_user)
    return config


def load_bundled_model_config(model_config: str | Path) -> dict[str, Any]:
    """Load a model config without consulting the user's configuration directory."""
    return load_model_config(model_config, include_user=False)


def _names_in_dir(root: Traversable | Path, *, include_non_files: bool = False) -> set[str]:
    if not root.is_dir():
        return set()
    names: set[str] = set()
    for entry in root.iterdir():
        if not entry.name.lower().endswith(YAML_SUFFIXES):
            continue
        if include_non_files or entry.is_file():
            names.add(entry.name.rsplit(".", 1)[0])
    return names


def list_model_config_entries() -> list[ModelConfigEntry]:
    """Return bundled and user model configs with their effective source."""
    names = _names_in_dir(bundled_configs_dir()) | _names_in_dir(
        get_user_configs_dir(), include_non_files=True
    )
    entries: list[ModelConfigEntry] = []
    for name in sorted(names):
        kind, path, overrides_bundled = _find_model_config_by_name(name, include_user=True)
        entries.append(
            ModelConfigEntry(
                name=name,
                kind=kind,
                path=str(path),
                overrides_bundled=overrides_bundled,
            )
        )
    return entries


def load_model_config_entry(entry: ModelConfigEntry) -> dict[str, Any]:
    """Load and normalize a listed entry without consulting the current directory."""
    if entry.kind == "bundled":
        path: Path | Traversable = bundled_configs_dir() / Path(entry.path).name
    else:
        path = Path(entry.path)
    _validate_model_config_path(path)
    label = display_path(path)
    data = _read_yaml_mapping(path, label=label, allow_empty=False)
    return normalize_model_config(data, source=label)


def load_rate_overrides(
    *,
    gpu_normalizer: Callable[[str], str] | None = None,
) -> RateOverrides:
    """Load and validate ``rates.yaml`` from the user's configuration directory."""
    path = get_user_rates_path()
    label = display_path(path)
    if _is_broken_symlink(path):
        raise ConfigError(f"{label}: broken symbolic link")
    if not path.exists():
        return {}
    if not path.is_file():
        raise ConfigError(f"{label}: rates.yaml is not a file")
    data = _read_yaml_mapping(path, label=label)

    result: RateOverrides = {}
    for provider_raw, provider_section in data.items():
        provider = str(provider_raw).strip().lower()
        if not provider:
            raise ConfigError(f"{label}: rates.yaml contains an empty provider name")
        if provider in result:
            raise ConfigError(f"{label}: duplicate provider entry '{provider}'")
        if not isinstance(provider_section, Mapping):
            raise ConfigError(f"{label}: rates.yaml section '{provider}' must be a mapping")
        provider_rates: dict[str, dict[str, float]] = {}
        for tier_raw, tier_section in provider_section.items():
            tier = str(tier_raw).strip().upper()
            if tier not in RATE_CLOUD_TIERS:
                raise ConfigError(
                    f"{label}: rates.yaml cloud type must be SECURE or COMMUNITY "
                    f"(provider '{provider}')"
                )
            if tier in provider_rates:
                raise ConfigError(
                    f"{label}: duplicate cloud type '{tier}' in provider '{provider}'"
                )
            if not isinstance(tier_section, Mapping):
                raise ConfigError(f"{label}: rates.yaml {provider}.{tier} must be a mapping")
            tier_rates: dict[str, float] = {}
            for gpu_raw, value in tier_section.items():
                gpu_name = str(gpu_raw).strip()
                if not gpu_name:
                    raise ConfigError(f"{label}: rates.yaml contains an empty GPU name")
                if gpu_normalizer is not None:
                    resolved = str(gpu_normalizer(gpu_name)).strip()
                elif provider == "runpod":
                    resolved = normalize_runpod_gpu_type(gpu_name)
                else:
                    resolved = gpu_name
                if not resolved:
                    raise ConfigError(f"{label}: rates.yaml contains an invalid GPU name")
                if resolved in tier_rates:
                    raise ConfigError(
                        f"{label}: duplicate GPU entry '{resolved}' in {provider}.{tier}"
                    )
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                    or float(value) <= 0
                ):
                    raise ConfigError(
                        f"{label}: rate for {provider}.{tier}.{resolved} must be a finite "
                        "positive number"
                    )
                tier_rates[resolved] = float(value)
            provider_rates[tier] = tier_rates
        result[provider] = provider_rates
    return result


def _is_secret_key(key: str) -> bool:
    name = key.strip().lower().replace("-", "_").replace(".", "_")
    tokens = [token for token in name.split("_") if token]
    secret_tokens = {
        "secret",
        "token",
        "password",
        "passwd",
        "pass",
        "credential",
        "credentials",
        "authorization",
        "bearer",
        "auth",
        "key",
    }
    if any(token in secret_tokens for token in tokens):
        return True
    return "api_key" in name or "apikey" in name or name.endswith("_key") or name == "key"


def _redact_extra_args(items: Any) -> Any:
    if not isinstance(items, list):
        return _redact_display_value(items, key_name="")
    redacted: list[Any] = []
    mask_next = False
    for item in items:
        if mask_next:
            redacted.append(REDACTED)
            mask_next = False
            continue
        if isinstance(item, str) and item.startswith("-"):
            flag, separator, _value = item.partition("=")
            flag_name = flag.lstrip("-")
            if _is_secret_key(flag_name):
                if separator:
                    redacted.append(f"{flag}={REDACTED}")
                else:
                    redacted.append(item)
                    mask_next = True
                continue
        redacted.append(_redact_display_value(item, key_name=""))
    return redacted


def _redact_display_value(value: Any, *, key_name: str) -> Any:
    if key_name == "env":
        if isinstance(value, Mapping):
            return {str(key): REDACTED for key in value}
        return REDACTED
    if key_name and _is_secret_key(key_name):
        return REDACTED
    if key_name == "extra_args":
        return _redact_extra_args(value)
    if isinstance(value, Mapping):
        return {
            str(key): _redact_display_value(child, key_name=str(key))
            for key, child in value.items()
        }
    if isinstance(value, list):
        return [_redact_display_value(item, key_name="") for item in value]
    return value


def redact_config_for_display(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of ``config`` safe to print: env values and secrets masked."""
    redacted = _redact_display_value(config, key_name="")
    if not isinstance(redacted, dict):
        return {}
    return redacted
