"""Unit tests for commandinfer.download_models."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

from commandinfer.providers.base import load_model_config
from commandinfer import download_models
from commandinfer.download_models import (
    discover_config_names,
    download_model,
    get_estimated_disk_gb,
    main,
    resolve_targets,
)


def test_discover_config_names_finds_both_models() -> None:
    names = discover_config_names()
    assert "qwen3.8-27b" in names
    assert "llm-jp-4.1-33b" in names
    assert "qwen4-35b-a3b-fp8" in names


def test_discover_config_names_missing_dir_returns_empty(tmp_path: Path) -> None:
    assert discover_config_names(tmp_path / "does-not-exist") == []


def test_resolve_targets_single_and_all() -> None:
    single = resolve_targets(["qwen3.8-27b"], download_all=False)
    assert len(single) == 1
    assert single[0]["model"]["id"] == "Qwen/Qwen3.8-27B-FP8"

    all_targets = resolve_targets(None, download_all=True)
    ids = {cfg["model"]["id"] for cfg in all_targets}
    assert "Qwen/Qwen3.8-27B-FP8" in ids
    assert "InfiniCloud/llm-jp-4.1-33b-thinking-FP8-Dynamic" in ids


def test_resolve_targets_requires_flag() -> None:
    with pytest.raises(ValueError, match="--config"):
        resolve_targets(None, download_all=False)


def test_cli_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["--config", "qwen3.8-27b", "--hf-home", str(tmp_path), "--dry-run"])
    assert rc == 0
    captured = capsys.readouterr()
    assert "Qwen/Qwen3.8-27B-FP8" in captured.out
    assert "[dry-run]" in captured.out


def test_estimated_disk_gb_prefers_explicit_field_and_warns_on_undersized_volume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    qwen4_cfg = load_model_config("qwen4-35b-a3b-fp8")
    qwen38_cfg = load_model_config("qwen3.8-27b")
    assert get_estimated_disk_gb(qwen4_cfg) == 65.0
    assert get_estimated_disk_gb(qwen38_cfg) == 28.0

    # Simulate a 50 GiB volume (insufficient for 65 GB Qwen4 checkpoint, even though VRAM is 40 GB)
    monkeypatch.setattr(download_models, "check_free_space_gb", lambda _p: 50.0)
    fake_hf = SimpleNamespace(
        snapshot_download=lambda repo_id, cache_dir, token=None: str(Path(cache_dir) / "snapshot")
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    out_path = download_model(qwen4_cfg, hf_home=str(tmp_path), dry_run=False)
    assert out_path == tmp_path / "hub" / "snapshot"
    err = capsys.readouterr().err
    assert "[warning]" in err
    assert "65 GB" in err
