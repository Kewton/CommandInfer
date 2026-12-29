"""Tests for the launchd / cron drain templates and the queue documentation (Issue #57)."""

from __future__ import annotations

import plistlib
import re
import shlex
from pathlib import Path
from typing import Any

import pytest

from commandinfer.jobqueue import cli as queue_cli
from commandinfer.jobqueue import drain as drain_module
from commandinfer.jobqueue.cli import _BILLED_ONLY_OPTIONS, _BUDGET_OPTIONS, cmd_queue
from commandinfer.jobqueue.drain import BILLED_PROVIDERS, resolve_drain_provider
from commandinfer.jobqueue.lock import QueueLock, resolve_queue_paths
from commandinfer.jobqueue.policy import load_destination_registry

ROOT = Path(__file__).resolve().parents[1]
PLIST_PATH = ROOT / "examples" / "launchd" / "com.commandinfer.drain.plist"
DOC_PATHS = (
    "README.md",
    "docs/commandagent-integration.md",
    "docs/swebench-evaluation.md",
    "examples/launchd/README.md",
    "examples/cron/README.md",
)
PLACEHOLDERS = (
    "__COMMANDINFER_BIN__",
    "__QUEUE_DB__",
    "__ENDPOINT_URL__",
    "__DESTINATION_ID__",
    "__SERVED_MODEL_NAME__",
    "__CONTEXT_LENGTH__",
    "__CONFIG_DIR__",
    "__LOG_DIR__",
)
DEST_URL = "http://127.0.0.1:8000/v1"


def _load_plist() -> dict[str, Any]:
    with PLIST_PATH.open("rb") as handle:
        data = plistlib.load(handle)
    assert isinstance(data, dict)
    return data


def _replace_values(value: Any, replacements: dict[str, str]) -> Any:
    if isinstance(value, str):
        for placeholder, replacement in replacements.items():
            value = value.replace(placeholder, replacement)
        return value
    if isinstance(value, list):
        return [_replace_values(item, replacements) for item in value]
    if isinstance(value, dict):
        return {key: _replace_values(item, replacements) for key, item in value.items()}
    return value


def test_plist_is_valid_and_safe() -> None:
    payload = _load_plist()
    raw = PLIST_PATH.read_text(encoding="utf-8")

    assert payload["Label"] == "com.commandinfer.drain"
    for marker in ("/Users/", "/home/", "/Volumes/"):
        assert marker not in raw
    for word in ("API_KEY", "TOKEN", "SECRET", "PASSWORD", "Bearer", "BEGIN PRIVATE KEY"):
        assert word not in raw
    assert "flock" not in raw.lower()
    for shell in ("/bin/sh", "/bin/bash", "/bin/zsh", "sh -c", "bash -c"):
        assert shell not in raw

    program = payload["ProgramArguments"]
    assert isinstance(program, list)
    assert all(isinstance(item, str) and item for item in program)
    assert not any(re.search(r"\s", item) for item in program)
    for shell in ("sh", "bash", "zsh", "/bin/sh", "/bin/bash", "/bin/zsh"):
        assert shell not in program
    assert program[0] == "__COMMANDINFER_BIN__"
    assert program[1:3] == ["queue", "drain"]
    for option, value in (
        ("--provider", "endpoint"),
        ("--db", "__QUEUE_DB__"),
        ("--endpoint-url", "__ENDPOINT_URL__"),
        ("--destination-id", "__DESTINATION_ID__"),
        ("--served-model-name", "__SERVED_MODEL_NAME__"),
        ("--context-length", "__CONTEXT_LENGTH__"),
    ):
        index = program.index(option)
        assert program[index + 1] == value
    assert "--config" not in program

    assert not payload.get("RunAtLoad", False)
    assert not payload.get("KeepAlive", False)

    calendar = payload["StartCalendarInterval"]
    if isinstance(calendar, list):
        assert len(calendar) == 1
        calendar = calendar[0]
    assert isinstance(calendar, dict)
    assert set(calendar) == {"Hour", "Minute"}
    assert isinstance(calendar["Hour"], int) and 0 <= calendar["Hour"] <= 23
    assert isinstance(calendar["Minute"], int) and 0 <= calendar["Minute"] <= 59

    env = payload["EnvironmentVariables"]
    assert set(env) == {"PATH", "COMMANDINFER_CONFIG_DIR"}
    assert env["COMMANDINFER_CONFIG_DIR"] == "__CONFIG_DIR__"
    path_parts = env["PATH"].split(":")
    assert "/usr/local/bin" in path_parts
    assert "/usr/bin" in path_parts

    umask = payload["Umask"]
    assert isinstance(umask, int) and not isinstance(umask, bool)
    assert umask & 0o077 == 0o077
    assert payload["StandardOutPath"].startswith("__LOG_DIR__/")
    assert payload["StandardErrorPath"].startswith("__LOG_DIR__/")

    found = set(re.findall(r"__[A-Z0-9_]+__", raw))
    assert set(PLACEHOLDERS) <= found


def test_plist_arguments_survive_paths_with_spaces_and_parse(tmp_path: Path) -> None:
    payload = _load_plist()
    replacements = {
        "__COMMANDINFER_BIN__": str(tmp_path / "Command Infer" / "bin" / "commandinfer"),
        "__QUEUE_DB__": str(tmp_path / "Queue Data" / "queue.db"),
        "__ENDPOINT_URL__": DEST_URL,
        "__DESTINATION_ID__": "local-inference",
        "__SERVED_MODEL_NAME__": "served model",
        "__CONTEXT_LENGTH__": "32768",
        "__CONFIG_DIR__": str(tmp_path / "Config Dir"),
        "__LOG_DIR__": str(tmp_path / "Log Dir"),
    }
    original = payload["ProgramArguments"]
    argv = _replace_values(original, replacements)
    assert len(argv) == len(original)
    assert argv[0] == replacements["__COMMANDINFER_BIN__"]
    assert " " in argv[0]
    assert argv[1:3] == ["queue", "drain"]
    assert "--reconcile-terminate-orphans" not in argv
    assert "apply" not in argv
    assert "--force" not in argv
    assert "--accept-unverified" not in argv
    assert "runpod" not in argv

    parser = queue_cli._build_queue_parser(provider_context=resolve_drain_provider("endpoint"))
    args = parser.parse_args(argv[2:])
    assert args.queue_command == "drain"
    assert args.provider == "endpoint"
    assert args.provider not in BILLED_PROVIDERS
    assert args.db == replacements["__QUEUE_DB__"]
    assert args.endpoint_url == DEST_URL
    assert args.destination_id == "local-inference"
    assert args.served_model_name == "served model"
    assert args.context_length == 32768
    assert args.reconcile_terminate_orphans is False
    for attribute, option in (*_BILLED_ONLY_OPTIONS, *_BUDGET_OPTIONS):
        assert getattr(args, attribute) is None, option

    env = _replace_values(payload["EnvironmentVariables"], replacements)
    assert env["COMMANDINFER_CONFIG_DIR"] == replacements["__CONFIG_DIR__"]
    assert " " in env["COMMANDINFER_CONFIG_DIR"]
    assert env["PATH"] == payload["EnvironmentVariables"]["PATH"]
    for key in payload:
        if isinstance(payload[key], str):
            assert "__" not in _replace_values(payload[key], replacements)


def _normalize_shell_text(text: str) -> str:
    text = re.sub(r"\\[ \t]*\r?\n", " ", text)
    text = re.sub(r"\$\([^()\n]*\)", "1", text)
    text = re.sub(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}", "1", text)
    text = re.sub(r"\$[A-Za-z_][A-Za-z0-9_]*", "1", text)
    return re.sub(r"<[^<>\s]+>", "1", text)


def _shell_segments(text: str) -> list[str]:
    text = _normalize_shell_text(text)
    segments: list[str] = []
    current: list[str] = []
    quote: str | None = None
    skipping_redirect = False
    index = 0

    def end_segment() -> None:
        nonlocal skipping_redirect
        segment = "".join(current).strip()
        if segment:
            segments.append(segment)
        current.clear()
        skipping_redirect = False

    while index < len(text):
        char = text[index]
        if quote is not None:
            if not skipping_redirect:
                current.append(char)
            if char == "\\" and quote == '"' and index + 1 < len(text):
                if not skipping_redirect:
                    current.append(text[index + 1])
                index += 2
                continue
            if char == quote:
                quote = None
            index += 1
            continue
        if char == "\\" and index + 1 < len(text):
            if not skipping_redirect:
                current.extend((char, text[index + 1]))
            index += 2
            continue
        if char in ("'", '"'):
            quote = char
            if not skipping_redirect:
                current.append(char)
            index += 1
            continue
        if char == "#" and (index == 0 or text[index - 1] in " \t\r\n;|&()"):
            while index < len(text) and text[index] not in "\r\n":
                index += 1
            continue
        if not skipping_redirect and char in "<>":
            prefix = re.sub(r"(?:^|\s)\d+$", "", "".join(current))
            current[:] = list(prefix)
            skipping_redirect = True
            index += 1
            while index < len(text) and text[index] in "<>&|":
                index += 1
            continue
        if char in "\r\n;&|()":
            end_segment()
            index += 1
            continue
        if not skipping_redirect:
            current.append(char)
        index += 1
    end_segment()
    return segments


def _tokens(segment: str) -> list[str]:
    lexer = shlex.shlex(segment, posix=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        return list(lexer)
    except ValueError:
        return []


def _extract_queue_commands(text: str) -> list[list[str]]:
    commands: list[list[str]] = []
    for segment in _shell_segments(text):
        tokens = _tokens(segment)
        index = 0
        while index < len(tokens) and (
            tokens[index] == "$" or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", tokens[index])
        ):
            index += 1
        if (
            index + 2 < len(tokens)
            and tokens[index] == "commandinfer"
            and tokens[index + 1] == "queue"
        ):
            commands.append(tokens[index + 2 :])
    return commands


def _document_queue_commands(text: str) -> list[list[str]]:
    commands: list[list[str]] = []
    code_blocks = re.findall(r"```[^\n]*\n(.*?)```", text, flags=re.DOTALL)
    for block in code_blocks:
        commands.extend(_extract_queue_commands(block))
    outside = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    for span in re.findall(r"`([^`\n]+)`", outside):
        commands.extend(_extract_queue_commands(span))
    return commands


def _parser_for(tokens: list[str]) -> tuple[Any, str | None]:
    if tokens[0] != "drain":
        return queue_cli._build_queue_parser(), None
    provider: str | None = None
    for index, token in enumerate(tokens):
        if token == "--provider" and index + 1 < len(tokens):
            provider = tokens[index + 1]
            break
        if token.startswith("--provider="):
            provider = token.split("=", 1)[1]
            break
    if provider in ("endpoint", "runpod"):
        return (
            queue_cli._build_queue_parser(provider_context=resolve_drain_provider(provider)),
            provider,
        )
    return queue_cli._build_queue_parser(), None


def test_documented_queue_commands_parse_with_provider_parsers() -> None:
    counts: dict[str, int] = {}
    drain_providers: set[str] = set()
    for relative in DOC_PATHS:
        text = (ROOT / relative).read_text(encoding="utf-8")
        commands = _document_queue_commands(text)
        counts[relative] = len(commands)
        for tokens in commands:
            parser, provider = _parser_for(tokens)
            if tokens[0] == "drain" and provider is not None:
                drain_providers.add(provider)
            try:
                parsed = parser.parse_args(tokens)
            except SystemExit as exc:
                pytest.fail(
                    f"{relative}: commandinfer queue {' '.join(tokens)!r} "
                    f"failed parse_args (exit {exc.code})"
                )
            assert parsed.queue_command == tokens[0]
    assert all(count > 0 for count in counts.values()), counts
    assert {"endpoint", "runpod"} <= drain_providers


@pytest.mark.parametrize("relative", ("examples/launchd/README.md", "examples/cron/README.md"))
def test_example_readmes_have_no_local_paths_or_secrets(relative: str) -> None:
    text = (ROOT / relative).read_text(encoding="utf-8")
    for marker in ("/Users/", "/home/", "/Volumes/"):
        assert marker not in text
    for pattern in ("RUNPOD_API_KEY=", "HF_TOKEN=", "-----BEGIN", "sk-"):
        assert pattern not in text


def test_documented_destinations_yaml_loads(tmp_path: Path) -> None:
    text = (ROOT / "examples" / "launchd" / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```yaml\n(.*?)```", text, flags=re.DOTALL)
    block = next(block for block in blocks if "destinations:" in block)
    config_dir = tmp_path / "documented-config"
    config_dir.mkdir()
    (config_dir / "destinations.yaml").write_text(block, encoding="utf-8")
    registry = load_destination_registry(config_dir)
    destination = registry.get("local-inference")
    assert destination is not None
    assert (
        destination.kind,
        destination.locality,
        destination.route,
        destination.admin_verified_local,
    ) == ("inference", "local", "direct", True)


def _write_local_destinations(config_dir: Path) -> None:
    (config_dir / "destinations.yaml").write_text(
        "version: 1\n"
        "destinations:\n"
        "  local-inference:\n"
        f"    url: {DEST_URL}\n"
        "    kind: inference\n"
        "    locality: local\n"
        "    owner: admin\n"
        "    route: direct\n"
        "    admin_verified_local: true\n",
        encoding="utf-8",
    )


def _drain_command(db: Path) -> list[str]:
    return [
        "drain",
        "--db",
        str(db),
        "--provider",
        "endpoint",
        "--endpoint-url",
        DEST_URL,
        "--destination-id",
        "local-inference",
        "--served-model-name",
        "test-model",
        "--context-length",
        "32768",
    ]


def test_documented_exit_code_zero_without_jobs(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_local_destinations(isolate_commandinfer_config_dir)
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))
    monkeypatch.setattr(
        drain_module, "_resolve_host_addresses", lambda _host, _port: ("127.0.0.1",)
    )
    db = tmp_path / "queue-no-jobs.db"
    assert cmd_queue(_drain_command(db)) == 0
    assert "No claimable jobs" in capsys.readouterr().out


def test_documented_exit_code_three_when_another_drain_holds_the_lock(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_local_destinations(isolate_commandinfer_config_dir)
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))
    monkeypatch.setattr(
        drain_module, "_resolve_host_addresses", lambda _host, _port: ("127.0.0.1",)
    )
    db = tmp_path / "queue-lock.db"
    with QueueLock(resolve_queue_paths(db)):
        assert cmd_queue(_drain_command(db)) == 3
    assert "already held" in capsys.readouterr().err


def test_documented_exit_code_two_without_model_name(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))
    db = tmp_path / "queue-no-model.db"
    rc = cmd_queue(
        [
            "drain",
            "--db",
            str(db),
            "--provider",
            "endpoint",
            "--endpoint-url",
            DEST_URL,
        ]
    )
    assert rc == 2
    assert "--served-model-name" in capsys.readouterr().err
