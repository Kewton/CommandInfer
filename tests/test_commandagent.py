"""Tests for the configuration file of the CommandAgent adapter (Issue #109)."""

from __future__ import annotations

from typing import Any

import pytest

from commandinfer.adapters import CommandAgentAdapter
from commandinfer.adapters.base import InvocationRequest


def build(options: dict[str, Any], *, placed: bool = True) -> Any:
    if placed:
        options = {**options, "config_files_placed": True}
    return CommandAgentAdapter().build_invocation(
        InvocationRequest(prompt="fix", workdir="/testbed", options=options)
    )


def test_a_config_file_is_returned_only_when_it_is_given() -> None:
    plain = build({})
    configured = build({"config_toml": "[preset.commandinfer]\n"})
    assert plain.config_files == {}
    assert configured.config_files == {".commandagent/config.toml": "[preset.commandinfer]\n"}
    assert configured.argv == plain.argv and configured.env == plain.env


@pytest.mark.parametrize("value", ["", "  \n", 3, ["x"]])
def test_an_invalid_config_is_rejected(value: Any) -> None:
    with pytest.raises(ValueError, match="config_toml"):
        build({"config_toml": value})


def test_a_config_that_no_runner_places_is_refused() -> None:
    with pytest.raises(ValueError, match="only for image jobs"):
        build({"config_toml": "[preset.commandinfer]\n"}, placed=False)
    assert build({}, placed=False).config_files == {}
