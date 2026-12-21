#!/usr/bin/env python3
"""Pre-download pre-quantized (FP8 / NVFP4) model weights onto a RunPod Network Volume.

Run this script once inside a RunPod Pod (with the Network Volume mounted at
``/workspace``) to populate ``/workspace/huggingface`` using ``hf_transfer``.
Subsequent GPU pods mounting the same Network Volume can boot without
re-downloading model weights.

Examples:
    python -m commandinfer.download_models --config qwen3.8-27b-nvfp4
    python -m commandinfer.download_models --config qwen3.8-27b
    python -m commandinfer.download_models --all
    python -m commandinfer.download_models --config qwen3.8-27b-nvfp4 --dry-run
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from collections.abc import Sequence
from importlib.resources.abc import Traversable
from importlib.resources import files
from pathlib import Path

from commandinfer.config import load_bundled_model_config

DEFAULT_HF_HOME = "/workspace/huggingface"


def bundled_configs_dir() -> Traversable:
    """Return the model configs shipped inside the ``commandinfer.configs`` package."""
    return files("commandinfer.configs")


def discover_config_names(configs_dir: Path | Traversable | None = None) -> list[str]:
    """Return sorted model config names (bundled configs unless ``configs_dir`` is given)."""
    root = bundled_configs_dir() if configs_dir is None else configs_dir
    if not root.is_dir():
        # Same as the earlier ``glob("*.yaml")``: a missing directory has no configs.
        return []
    return sorted(
        entry.name[: -len(".yaml")]
        for entry in root.iterdir()
        if entry.name.endswith(".yaml") and entry.is_file()
    )


def resolve_targets(
    config_names: Sequence[str] | None,
    download_all: bool,
    configs_dir: Path | Traversable | None = None,
) -> list[dict]:
    """Load target model config dicts from CLI arguments."""
    if download_all:
        names = discover_config_names(configs_dir)
    elif config_names:
        names = list(config_names)
    else:
        raise ValueError("Specify at least one --config <name> or pass --all.")

    if not names:
        where = configs_dir if configs_dir is not None else "the bundled configs"
        raise ValueError(f"No YAML model configs found in {where}")

    return [load_bundled_model_config(name) for name in names]


def check_free_space_gb(target_dir: Path) -> float:
    """Return available disk space in GiB for ``target_dir`` (or its nearest parent)."""
    probe = target_dir
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    return usage.free / (1024**3)


def get_estimated_disk_gb(config: dict) -> float | None:
    """Return estimated disk footprint (GB), preferring ``model.estimated_disk_gb`` over ``estimated_vram_gb``."""
    model_cfg = config.get("model", {})
    for key in ("estimated_disk_gb", "estimated_vram_gb"):
        val = model_cfg.get(key)
        if not isinstance(val, bool) and isinstance(val, (int, float)) and val > 0:
            return float(val)
    return None


def download_model(
    config: dict,
    *,
    hf_home: str,
    hf_token: str | None = None,
    dry_run: bool = False,
) -> Path | None:
    """Download a single model's weights into ``hf_home`` using ``hf_transfer``."""
    model_cfg = config.get("model", {})
    model_id = str(model_cfg["id"])
    est_disk_gb = get_estimated_disk_gb(config)
    est_label = f"{est_disk_gb:g}" if est_disk_gb is not None else "?"

    os.environ["HF_HOME"] = hf_home
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

    cache_dir = Path(hf_home) / "hub"
    print(f"[download] model={model_id} (est. ~{est_label}GB disk) -> {cache_dir}")

    if dry_run:
        print(
            f"[dry-run] Would call snapshot_download(repo_id={model_id!r}, cache_dir={str(cache_dir)!r})"
        )
        return None

    cache_dir.mkdir(parents=True, exist_ok=True)
    free_gb = check_free_space_gb(cache_dir)
    if est_disk_gb is not None and free_gb < est_disk_gb:
        print(
            f"[warning] Available space ({free_gb:.1f} GiB) is less than estimated "
            f"model disk size ({est_label} GB). Continuing anyway...",
            file=sys.stderr,
        )

    from huggingface_hub import snapshot_download

    start = time.monotonic()
    local_path = snapshot_download(
        repo_id=model_id,
        cache_dir=str(cache_dir),
        token=hf_token,
    )
    elapsed = time.monotonic() - start
    print(f"[done] {model_id} downloaded to {local_path} in {elapsed:.1f}s")
    return Path(local_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pre-download CommandInfer pre-quantized (FP8 / NVFP4) models onto a RunPod Network Volume."
    )
    parser.add_argument(
        "--config",
        action="append",
        dest="configs",
        help="Model config name or YAML path (repeatable, e.g. --config qwen3.8-27b).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        dest="download_all",
        help="Download all bundled model configs (commandinfer/configs/*.yaml).",
    )
    parser.add_argument(
        "--hf-home",
        default=os.environ.get("HF_HOME", DEFAULT_HF_HOME),
        help=f"Target HF_HOME directory (default: {DEFAULT_HF_HOME}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be downloaded without contacting Hugging Face Hub.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        targets = resolve_targets(args.configs, args.download_all)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))

    hf_token = os.environ.get("HF_TOKEN")
    for cfg in targets:
        download_model(
            cfg,
            hf_home=args.hf_home,
            hf_token=hf_token,
            dry_run=args.dry_run,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
