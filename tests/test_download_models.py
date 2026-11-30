"""Unit tests for scripts/download_models.py."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.download_models import discover_config_names, main, resolve_targets


def test_discover_config_names_finds_both_models() -> None:
    names = discover_config_names()
    assert "qwen3.8-27b" in names
    assert "llm-jp-4.1-33b" in names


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
