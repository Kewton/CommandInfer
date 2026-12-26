"""Shared pytest fixtures for CommandInfer tests."""

from __future__ import annotations

import os
import socket
from pathlib import Path

import pytest


def isolate_home(monkeypatch: pytest.MonkeyPatch, home_dir: Path) -> None:
    """Point HOME at ``home_dir``, keeping the Docker CLI configuration for the E2E.

    The Docker CLI finds its contexts under ``$HOME/.docker`` unless
    ``DOCKER_CONFIG`` is set, so the opt-in E2E would lose the selected context.
    """
    original_home = os.environ.get("HOME")
    if (
        os.environ.get("COMMANDINFER_RUN_DOCKER_E2E") == "1"
        and not os.environ.get("DOCKER_CONFIG")
        and original_home
    ):
        monkeypatch.setenv("DOCKER_CONFIG", str(Path(original_home) / ".docker"))
    monkeypatch.setenv("HOME", str(home_dir))


@pytest.fixture(autouse=True)
def skip_reverse_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the tests' own HTTP servers off the system resolver.

    ``HTTPServer.server_bind`` looks up its address, which can take about 35 seconds
    on macOS. ``server_bind`` itself is not replaced, so the product servers are
    still tested as they are.
    """
    monkeypatch.setattr(socket, "getfqdn", lambda name="": name)


@pytest.fixture(autouse=True)
def isolate_commandinfer_config_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolate every test from the user's real ~/.config/commandinfer directory."""
    from commandinfer import cli

    home_dir = tmp_path / "home"
    home_dir.mkdir(parents=True, exist_ok=True)
    config_dir = tmp_path / "commandinfer-config"
    config_dir.mkdir(parents=True, exist_ok=True)
    state_file = tmp_path / "commandinfer-state" / "instances.json"
    isolate_home(monkeypatch, home_dir)
    monkeypatch.setenv("COMMANDINFER_CONFIG_DIR", str(config_dir))
    monkeypatch.setattr(cli, "DEFAULT_STATE_FILE", state_file)
    return config_dir
