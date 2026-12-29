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
from commandinfer.jobqueue.apply import _target_selection_count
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
    exit_timeout = payload["ExitTimeOut"]
    assert isinstance(exit_timeout, int) and not isinstance(exit_timeout, bool)
    assert exit_timeout == 180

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
    text = text.replace("__COMMANDINFER_BIN__", "commandinfer")
    text = re.sub(r"__[A-Z0-9_]+__", "1", text)
    text = re.sub(r"\$\([^()\n]*\)", "1", text)
    text = re.sub(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}", "1", text)
    text = re.sub(r"\$[A-Za-z_][A-Za-z0-9_]*", "1", text)
    return re.sub(r"<[^<>\s]+>", "1", text)


def _skip_redirect_target(text: str, index: int) -> int:
    length = len(text)
    while index < length and text[index] in " \t":
        index += 1
    if index >= length or text[index] in "\r\n;&|()<>":
        return index
    quote: str | None = None
    while index < length:
        char = text[index]
        if quote is not None:
            if char == "\\" and quote == '"' and index + 1 < length:
                index += 2
                continue
            if char == quote:
                quote = None
            index += 1
            continue
        if char in ("'", '"'):
            quote = char
            index += 1
            continue
        if char == "\\" and index + 1 < length:
            index += 2
            continue
        if char.isspace() or char in ";&|()<>":
            break
        index += 1
    return index


def _shell_segments(text: str) -> list[str]:
    text = _normalize_shell_text(text)
    segments: list[str] = []
    current: list[str] = []
    quote: str | None = None
    index = 0

    def end_segment() -> None:
        segment = "".join(current).strip()
        if segment:
            segments.append(segment)
        current.clear()

    while index < len(text):
        char = text[index]
        if quote is not None:
            current.append(char)
            if char == "\\" and quote == '"' and index + 1 < len(text):
                current.append(text[index + 1])
                index += 2
                continue
            if char == quote:
                quote = None
            index += 1
            continue
        if char == "\\" and index + 1 < len(text):
            current.extend((char, text[index + 1]))
            index += 2
            continue
        if char in ("'", '"'):
            quote = char
            current.append(char)
            index += 1
            continue
        if char == "#" and (index == 0 or text[index - 1] in " \t\r\n;|&()"):
            while index < len(text) and text[index] not in "\r\n":
                index += 1
            continue
        if char == "&" and index + 1 < len(text) and text[index + 1] == ">":
            index += 2
            if index < len(text) and text[index] == ">":
                index += 1
            index = _skip_redirect_target(text, index)
            continue
        if char in "<>":
            prefix = re.sub(r"(?:^|\s)\d+$", "", "".join(current))
            current[:] = list(prefix)
            index += 1
            if index < len(text) and text[index] == char:
                index += 1
            if index < len(text) and text[index] == "&":
                index += 1
                if index < len(text) and text[index] in "0123456789-":
                    while index < len(text) and text[index] in "0123456789-":
                        index += 1
                else:
                    index = _skip_redirect_target(text, index)
            else:
                index = _skip_redirect_target(text, index)
            continue
        if char in "\r\n;&|()":
            end_segment()
            index += 1
            continue
        current.append(char)
        index += 1
    if quote is not None:
        raise AssertionError(f"unterminated quote in shell text: {text!r}")
    end_segment()
    return segments


def _tokens(segment: str) -> list[str]:
    lexer = shlex.shlex(segment, posix=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        return list(lexer)
    except ValueError as exc:
        raise AssertionError(f"cannot parse shell segment {segment!r}: {exc}") from exc


def _extract_queue_commands(text: str) -> list[list[str]]:
    commands: list[list[str]] = []
    for segment in _shell_segments(text):
        if "commandinfer" not in segment:
            continue
        tokens = _tokens(segment)
        for index in range(len(tokens) - 2):
            if tokens[index] == "commandinfer" and tokens[index + 1] == "queue":
                commands.append(tokens[index + 2 :])
                break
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


def _validate_document_commands(name: str, text: str) -> list[tuple[list[str], Any]]:
    validated: list[tuple[list[str], Any]] = []
    for tokens in _document_queue_commands(text):
        parser, provider = _parser_for(tokens)
        try:
            parsed = parser.parse_args(tokens)
        except SystemExit as exc:
            raise AssertionError(
                f"{name}: commandinfer queue {' '.join(tokens)!r} "
                f"failed parse_args (exit {exc.code})"
            ) from exc
        assert parsed.queue_command == tokens[0], f"{name}: {tokens!r}"
        if tokens[0] == "drain":
            assert provider in ("endpoint", "runpod"), (
                f"{name}: drain needs --provider: {' '.join(tokens)}"
            )
            if provider == "endpoint":
                for attribute, option in (*_BILLED_ONLY_OPTIONS, *_BUDGET_OPTIONS):
                    assert getattr(parsed, attribute) is None, (
                        f"{name}: endpoint drain uses billed option {option}: {' '.join(tokens)}"
                    )
                for option in ("--config", "--reconcile-terminate-orphans"):
                    assert option not in tokens, (
                        f"{name}: endpoint drain uses {option}: {' '.join(tokens)}"
                    )
                if "--db" in tokens:
                    assert "--endpoint-url" in tokens, (
                        f"{name}: endpoint drain needs --endpoint-url: {' '.join(tokens)}"
                    )
        if tokens[0] == "apply":
            count = _target_selection_count(parsed.create_branch, parsed.worktree, parsed.in_place)
            assert count == 1, f"{name}: apply needs exactly one target: {' '.join(tokens)}"
        validated.append((tokens, parsed))
    return validated


def test_documented_queue_commands_parse_with_provider_parsers() -> None:
    counts: dict[str, int] = {}
    drain_providers: set[str] = set()
    for relative in DOC_PATHS:
        text = (ROOT / relative).read_text(encoding="utf-8")
        validated = _validate_document_commands(relative, text)
        counts[relative] = len(validated)
        for tokens, parsed in validated:
            if tokens[0] == "drain":
                drain_providers.add(parsed.provider)
    assert all(count > 0 for count in counts.values()), counts
    assert {"endpoint", "runpod"} <= drain_providers

    cron_text = (ROOT / "examples" / "cron" / "README.md").read_text(encoding="utf-8")
    assert '"__COMMANDINFER_BIN__" queue drain' in cron_text
    cron_drains = [
        tokens
        for tokens, parsed in _validate_document_commands("examples/cron/README.md", cron_text)
        if tokens[0] == "drain" and parsed.provider == "endpoint"
    ]
    assert len(cron_drains) >= 2


def test_cron_placeholder_binary_command_is_extracted() -> None:
    assert _extract_queue_commands(
        "__COMMANDINFER_BIN__ queue drain --provider endpoint --db __QUEUE_DB__"
    ) == [["drain", "--provider", "endpoint", "--db", "1"]]


def test_extraction_keeps_arguments_after_placeholders_and_redirects() -> None:
    validated = _validate_document_commands(
        "sample.md",
        "```bash\n"
        "commandinfer queue show <job_id> --db <db-path> --diff "
        ">> out.log 2>&1 --verify-log\n"
        "```\n",
    )
    assert len(validated) == 1
    tokens, parsed = validated[0]
    assert parsed.job_id == 1
    assert parsed.diff is True
    assert parsed.verify_log is True
    assert "--verify-log" in tokens


def test_extraction_rejects_unterminated_quotes() -> None:
    with pytest.raises(AssertionError, match="unterminated quote"):
        _validate_document_commands(
            "bad.md",
            '```bash\ncommandinfer queue show <job_id> --db "unterminated\n```\n',
        )


def test_document_validation_rejects_bad_examples() -> None:
    bad_docs = {
        "placeholder": (
            "```text\n15 2 * * * __COMMANDINFER_BIN__ queue drain "
            "--provider endpoint --not-a-real-option\n```\n"
        ),
        "redirect_arg": (
            "```bash\ncommandinfer queue show <job_id> --db x > out.log --not-a-real-option\n```\n"
        ),
        "placeholder_arg": (
            "```bash\ncommandinfer queue show <job_id> --db <x> --not-a-real-option\n```\n"
        ),
        "billed_option": (
            "```bash\ncommandinfer queue drain --provider endpoint --db x "
            "--endpoint-url http://127.0.0.1:8000/v1 --served-model-name m "
            "--max-runtime 60\n```\n"
        ),
        "endpoint_config": (
            "```bash\ncommandinfer queue drain --provider endpoint --db x "
            "--endpoint-url http://127.0.0.1:8000/v1 --served-model-name m "
            "--config model\n```\n"
        ),
        "endpoint_reconcile": (
            "```bash\ncommandinfer queue drain --provider endpoint --db x "
            "--endpoint-url http://127.0.0.1:8000/v1 --served-model-name m "
            "--reconcile-terminate-orphans\n```\n"
        ),
        "endpoint_missing_url": (
            "```bash\ncommandinfer queue drain --provider endpoint --db x "
            "--served-model-name m\n```\n"
        ),
        "missing_provider": (
            "```bash\ncommandinfer queue drain --db x "
            "--endpoint-url http://127.0.0.1:8000/v1 --served-model-name m\n```\n"
        ),
        "apply_no_target": "```bash\ncommandinfer queue apply <job_id> --db x\n```\n",
        "apply_two_targets": (
            "```bash\ncommandinfer queue apply <job_id> --db x --create-branch b --in-place\n```\n"
        ),
    }
    for name, text in bad_docs.items():
        with pytest.raises(AssertionError):
            _validate_document_commands(name, text)


def test_orphan_recovery_warning_and_limits_are_near_the_command() -> None:
    text = (ROOT / "examples" / "launchd" / "README.md").read_text(encoding="utf-8")
    match = re.search(r"```bash\n(?P<body>[^`]*--reconcile-terminate-orphans[^`]*)```", text)
    assert match is not None
    body = match.group("body")
    assert "--provider runpod" in body
    assert "--max-runtime" in body
    assert "--max-budget-usd" in body
    prefix = text[: match.start()]
    assert 'commandinfer queue list --db "$QUEUE_DB" --status queued' in prefix
    assert 'commandinfer queue list --db "$QUEUE_DB" --status retry_pending' in prefix
    nearby = prefix.rsplit("```", 1)[-1]
    assert "**注意:" in nearby
    assert "新しい Pod を起動します" in nearby
    assert "5.2 節" in nearby

    cron_text = (ROOT / "examples" / "cron" / "README.md").read_text(encoding="utf-8")
    assert "新しい Pod を起動" in cron_text
    assert "5.2 節" in cron_text


def test_exit_codes_and_endpoint_rejected_options_are_documented() -> None:
    launchd = (ROOT / "examples" / "launchd" / "README.md").read_text(encoding="utf-8")
    integration = (ROOT / "docs" / "commandagent-integration.md").read_text(encoding="utf-8")
    assert "Docker が起動していない" in launchd
    assert "| 143 |" in launchd
    assert "--termination-grace-seconds" in launchd
    assert "--termination-grace-seconds" in integration


@pytest.mark.parametrize("relative", ("examples/launchd/README.md", "examples/cron/README.md"))
def test_example_readmes_have_no_local_paths_or_secrets(relative: str) -> None:
    text = (ROOT / relative).read_text(encoding="utf-8")
    for marker in ("/Users/", "/home/", "/Volumes/"):
        assert marker not in text
    for pattern in ("RUNPOD_API_KEY=", "HF_TOKEN=", "-----BEGIN"):
        assert pattern not in text
    # An OpenAI-style key starts at a word boundary; "task-" and similar names are fine.
    assert re.search(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{8,}", text) is None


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
