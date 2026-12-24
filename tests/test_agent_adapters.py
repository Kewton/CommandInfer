"""Tests for the AgentAdapter implementations and registry (Issue #51)."""

from __future__ import annotations

from typing import Any

import pytest

from commandinfer.adapters import (
    ADAPTER_REGISTRY,
    CommandAgentAdapter,
    GenericCliAdapter,
    UnknownAdapterError,
    adapter_names,
    get_adapter,
)
from commandinfer.adapters.base import AgentAdapter, InvocationRequest
from commandinfer.contracts.agent_result import (
    AgentReport,
    MeasuredOutcome,
    ResultContractError,
    build_result,
    parse_agent_report,
)

SPECIAL_PROMPT = (
    "-leading\n$(touch should-not-run) ; `echo hi` {prompt} {workdir} "
    "\"double\" 'single' | & > < * ? [x] 日本語\ttail"
)


def _measured() -> MeasuredOutcome:
    return MeasuredOutcome(
        exit_code=0,
        patch_extracted=True,
        patch_bytes=42,
        patch_sha256="a" * 64,
        verify_executed=True,
        verify_passed=True,
        verify_exit_code=0,
        security_passed=True,
        security_violations=(),
        inference_requests=3,
        agent_executed_after_last_edit=True,
    )


def test_adapter_registry_lists_and_builds_adapters() -> None:
    assert adapter_names() == ("commandagent", "generic")
    assert set(ADAPTER_REGISTRY) == {"commandagent", "generic"}
    commandagent = get_adapter("commandagent")
    generic = get_adapter(" generic ")
    assert isinstance(commandagent, CommandAgentAdapter)
    assert isinstance(generic, GenericCliAdapter)
    assert isinstance(commandagent, AgentAdapter)
    assert isinstance(generic, AgentAdapter)
    assert commandagent.harness_name == "commandagent"
    assert generic.harness_name == "generic"


@pytest.mark.parametrize("bad_name", ["", "   ", "missing", None])
def test_adapter_registry_rejects_unknown_names(bad_name: Any) -> None:
    with pytest.raises(UnknownAdapterError):
        get_adapter(bad_name)


def test_commandagent_prompt_mode_preserves_prompt_as_data() -> None:
    request = InvocationRequest(
        prompt=SPECIAL_PROMPT,
        workdir="/tmp/work dir",
        options={},
    )
    invocation = CommandAgentAdapter().build_invocation(request)
    assert invocation.argv[0] == "commandagent"
    assert "--cwd" in invocation.argv
    assert invocation.argv[invocation.argv.index("--cwd") + 1] == "/tmp/work dir"
    assert "--preset" in invocation.argv
    assert invocation.argv[invocation.argv.index("--preset") + 1] == "commandinfer"
    prompt_args = [item for item in invocation.argv if item.startswith("--prompt=")]
    assert prompt_args == ["--prompt=" + SPECIAL_PROMPT]
    assert "--yes" in invocation.argv
    assert "--fresh-session" in invocation.argv
    assert "--summary-json" in invocation.argv
    assert "--max-iterations" in invocation.argv
    assert invocation.env == {"COMMANDAGENT_EVAL_EVENTS": "events.jsonl"}


def test_commandagent_prompt_mode_custom_options() -> None:
    request = InvocationRequest(
        prompt="fix it",
        workdir="/w",
        options={
            "bin": "/opt/commandagent",
            "preset": "custom-preset",
            "max_iterations": 7,
            "chat_timeout_secs": 300,
            "events_path": "out/events.jsonl",
            "extra_args": ["--extra", "value"],
        },
    )
    invocation = CommandAgentAdapter().build_invocation(request)
    assert invocation.argv[:5] == (
        "/opt/commandagent",
        "--cwd",
        "/w",
        "--preset",
        "custom-preset",
    )
    assert "--prompt=fix it" in invocation.argv
    assert invocation.argv[invocation.argv.index("--max-iterations") + 1] == "7"
    assert invocation.argv[invocation.argv.index("--chat-timeout-secs") + 1] == "300"
    assert "--extra" in invocation.argv and "value" in invocation.argv
    assert invocation.env == {"COMMANDAGENT_EVAL_EVENTS": "out/events.jsonl"}


@pytest.mark.parametrize("mode", ["plan-run", "ultra-plan-run"])
def test_commandagent_plan_modes_pass_prompt_after_double_dash(mode: str) -> None:
    request = InvocationRequest(
        prompt=SPECIAL_PROMPT,
        workdir="/workspace",
        options={
            "execution_mode": mode,
            "preset": "p",
            "max_iterations": 5,
            "chat_timeout_secs": 60,
            "extra_args": ["--flag", "x"],
        },
    )
    invocation = CommandAgentAdapter().build_invocation(request)
    argv = invocation.argv
    assert argv[0] == "commandagent"
    assert f"--{mode}" in argv
    assert not any(item.startswith("--prompt=") for item in argv)
    assert "--fresh-session" not in argv
    assert "--yes" in argv
    assert "--summary-json" in argv
    assert argv[-2:] == ("--", SPECIAL_PROMPT)
    assert argv.index("--summary-json") < argv.index("--") < len(argv) - 1
    assert "--flag" in argv[: argv.index("--")]
    assert invocation.env == {"COMMANDAGENT_EVAL_EVENTS": "events.jsonl"}


@pytest.mark.parametrize(
    "options",
    [
        {"execution_mode": "bad"},
        {"preset": ""},
        {"max_iterations": 0},
        {"max_iterations": True},
        {"max_iterations": "3"},
        {"extra_args": "--not-a-list"},
        {"extra_args": [1]},
        {"events_path": "   "},
        {"chat_timeout_secs": 0},
        {"chat_timeout_secs": True},
    ],
)
def test_commandagent_rejects_invalid_options(options: dict[str, Any]) -> None:
    request = InvocationRequest(prompt="p", workdir="/w", options=options)
    with pytest.raises(ValueError):
        CommandAgentAdapter().build_invocation(request)


def test_commandagent_rejects_invalid_request_fields() -> None:
    adapter = CommandAgentAdapter()
    with pytest.raises(ValueError):
        adapter.build_invocation(InvocationRequest(prompt="p", workdir="/w", options=[]))
    with pytest.raises(ValueError):
        adapter.build_invocation(InvocationRequest(prompt="p", workdir=" ", options={}))
    with pytest.raises(ValueError):
        adapter.build_invocation(InvocationRequest(prompt=123, workdir="/w", options={}))  # type: ignore[arg-type]


def test_generic_cli_substitutes_only_known_placeholders_once() -> None:
    request = InvocationRequest(
        prompt=SPECIAL_PROMPT,
        workdir="/tmp/work",
        model="model-x",
        options={
            "command": [
                "/bin/tool",
                "--prompt",
                "{prompt}",
                "--cwd={workdir}",
                "--model={model}",
                "{unknown}",
                "--literal",
                "plain",
            ],
            "env": {"HARNESS_FLAG": "1"},
        },
    )
    invocation = GenericCliAdapter().build_invocation(request)
    assert invocation.argv == (
        "/bin/tool",
        "--prompt",
        SPECIAL_PROMPT,
        "--cwd=/tmp/work",
        "--model=model-x",
        "{unknown}",
        "--literal",
        "plain",
    )
    # The substituted prompt contained {workdir}; it stayed data and was not expanded again.
    assert "{workdir}" in invocation.argv[2]
    assert "{prompt}" in invocation.argv[2]
    assert invocation.env == {"HARNESS_FLAG": "1"}


def test_generic_cli_leading_dash_and_missing_model_stay_data() -> None:
    request = InvocationRequest(
        prompt="--looks-like-an-option",
        workdir="/w",
        options={"command": ["harness", "{prompt}", "{model}"]},
    )
    invocation = GenericCliAdapter().build_invocation(request)
    assert invocation.argv == ("harness", "--looks-like-an-option", "")
    assert invocation.env == {}


@pytest.mark.parametrize(
    "options",
    [
        {"command": "harness --prompt {prompt}"},
        {"command": b"harness"},
        {"command": []},
        {"command": ["harness", 1]},
        {"command": ["   "]},
        {"command": ["harness"], "env": "KEY=V"},
        {"command": ["harness"], "env": {"": "v"}},
        {"command": ["harness"], "env": {"KEY": 1}},
    ],
)
def test_generic_cli_rejects_shell_strings_and_invalid_options(
    options: dict[str, Any],
) -> None:
    request = InvocationRequest(prompt="p", workdir="/w", options=options)
    with pytest.raises(ValueError):
        GenericCliAdapter().build_invocation(request)


def test_generic_cli_rejects_invalid_request_fields() -> None:
    adapter = GenericCliAdapter()
    command = {"command": ["harness", "{prompt}"]}
    with pytest.raises(ValueError):
        adapter.build_invocation(InvocationRequest(prompt="p", workdir="/w", options=[]))
    with pytest.raises(ValueError):
        adapter.build_invocation(InvocationRequest(prompt="p", workdir=" ", options=command))
    with pytest.raises(ValueError):
        adapter.build_invocation(
            InvocationRequest(prompt="p", workdir="/w", model=1, options=command)
        )
    with pytest.raises(ValueError):
        adapter.build_invocation(InvocationRequest(prompt=1, workdir="/w", options=command))


@pytest.mark.parametrize("adapter_name", ["commandagent", "generic"])
def test_normalize_result_uses_build_result_and_ignores_self_report(
    adapter_name: str,
) -> None:
    adapter = get_adapter(adapter_name)
    raw_report = {
        "schema_version": "1.0",
        "stop_reason": "completed: done",
        "summary": "worker summary",
        "notes": ["worker note"],
        # Trusted-looking fields in the self-report must be discarded.
        "exit_code": 99,
        "patch_extracted": False,
        "patch_bytes": 0,
        "patch_sha256": "0" * 64,
        "verify_passed": False,
        "security_passed": False,
        "inference_requests": 999,
        "trusted": {"exit_code": 99, "verify_passed": False},
    }
    report: AgentReport = parse_agent_report(raw_report)
    measured = _measured()
    result = adapter.normalize_result(report, measured=measured)
    assert result == build_result(report, measured)
    assert result.stop_reason == "completed: done"
    assert result.stop_class == "completed"
    assert result.summary == "worker summary"
    trusted = result.to_dict()["trusted"]
    assert trusted["exit_code"] == 0
    assert trusted["patch_extracted"] is True
    assert trusted["patch_bytes"] == 42
    assert trusted["patch_sha256"] == "a" * 64
    assert trusted["verify_passed"] is True
    assert trusted["security_passed"] is True
    assert trusted["inference_requests"] == 3


@pytest.mark.parametrize("adapter_name", ["commandagent", "generic"])
def test_normalize_result_rejects_non_measured_values(adapter_name: str) -> None:
    adapter = get_adapter(adapter_name)
    report = AgentReport(schema_version="1.0", stop_reason="completed")
    with pytest.raises(ResultContractError):
        adapter.normalize_result(report, measured={"exit_code": 0})  # type: ignore[arg-type]
