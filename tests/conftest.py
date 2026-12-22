"""Shared pytest fixtures for CommandInfer tests."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolate_commandinfer_config_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate every test from the user's real ~/.config/commandinfer directory."""
    from commandinfer import cli

    home_dir = tmp_path / "home"
    home_dir.mkdir(parents=True, exist_ok=True)
    config_dir = tmp_path / "commandinfer-config"
    config_dir.mkdir(parents=True, exist_ok=True)
    state_file = tmp_path / "commandinfer-state" / "instances.json"
    monkeypatch.setenv("HOME", str(home_dir))
    monkeypatch.setenv("COMMANDINFER_CONFIG_DIR", str(config_dir))
    monkeypatch.setattr(cli, "DEFAULT_STATE_FILE", state_file)
    return config_dir
