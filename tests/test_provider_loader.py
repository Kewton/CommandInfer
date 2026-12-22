"""Tests for user Python provider loading, validation, approval, and docs."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from commandinfer import batch, cli
from commandinfer.benchmarks import eval_throughput
from commandinfer.providers.base import ProviderConfigError
from commandinfer.providers.loader import PythonProviderRef
from commandinfer.providers.registry import (
    available_providers,
    command_definition_secret_env_names,
    get_provider_class,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _provider_source(
    *,
    class_name: str = "PyProvider",
    provider_name: str = "py-provider",
    capabilities: str | None = (
        "ProviderCapabilities(billing=True, managed_lifecycle=True, default_concurrency=2)"
    ),
    bases: str = "ComputeProvider",
    top_level: str = "",
    import_extra: str = "",
    class_members: str = "",
    provision_body: str | None = None,
    wait_body: str | None = None,
    terminate_body: str | None = None,
    endpoint: str = "https://fake.invalid/v1",
    default_instance_id: str = "py-inst-1",
    api_key: str = "ci-infer-key",
    hourly_cost: str = "0.1",
) -> str:
    if provision_body is None:
        provision_body = f"""return InstanceInfo(
    instance_id=os.environ.get("PY_PROVIDER_INSTANCE_ID", {default_instance_id!r}),
    endpoint_url={endpoint!r},
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd={hourly_cost},
    api_key={api_key!r},
    volume_id=volume_id,
    status=InstanceStatus.STARTING,
)"""
    if wait_body is None:
        wait_body = f"return {endpoint!r}"
    if terminate_body is None:
        terminate_body = "pass"
    caps_line = f"    capabilities = {capabilities}\n" if capabilities is not None else ""
    members = ""
    if class_members:
        members += textwrap.indent(textwrap.dedent(class_members).strip() + "\n", "    ")
    members += (
        "    def provision(self, gpu_type, model_config, volume_id=None, vllm_overrides=None):\n"
    )
    members += textwrap.indent(textwrap.dedent(provision_body).strip() + "\n", "        ")
    members += "    def wait_until_ready(self, instance_id, timeout=180):\n"
    members += textwrap.indent(textwrap.dedent(wait_body).strip() + "\n", "        ")
    members += "    def get_cost_estimate(self, instance_id):\n        return 0.01\n"
    members += "    def terminate(self, instance_id):\n"
    members += textwrap.indent(textwrap.dedent(terminate_body).strip() + "\n", "        ")
    prefix = ""
    if import_extra:
        prefix += textwrap.dedent(import_extra).strip() + "\n"
    if top_level:
        prefix += textwrap.dedent(top_level).strip() + "\n"
    return f"""import os
from commandinfer.providers.base import (
    ComputeProvider, InstanceInfo, InstanceStatus, ProviderCapabilities,
    ProviderError, TerminationError, ProviderConfigError,
)
{prefix}
class {class_name}({bases}):
    name = {provider_name!r}
{caps_line}{members}"""


def _write_provider(path: Path, **kwargs: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_provider_source(**kwargs), encoding="utf-8")
    return path


def _count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    return len([line for line in path.read_text(encoding="utf-8").splitlines() if line])


def _state_args(state_file: Path, *args: str) -> list[str]:
    return ["--state-file", str(state_file), *args]


def _write_yaml_definition(
    isolate_commandinfer_config_dir: Path,
    name: str,
    *,
    path: str,
    class_name: str = "PyProvider",
    kind: str | None = "python",
    extra_yaml: str = "",
) -> Path:
    directory = isolate_commandinfer_config_dir / "providers"
    directory.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    if kind is not None:
        lines.append(f"kind: {kind}")
    lines.append("python:")
    lines.append(f"  path: {path}")
    lines.append(f"  class: {class_name}")
    content = "\n".join(lines) + "\n" + extra_yaml
    yaml_path = directory / f"{name}.yaml"
    yaml_path.write_text(content, encoding="utf-8")
    return yaml_path


def _direct_record(
    provider: str,
    *,
    instance_id: str = "py-rec-1",
    openai_base_url: str = "https://fake.invalid/v1",
    api_key: str = "ci-reuse-key",
    hourly_cost_usd: float | None = 0.1,
) -> dict[str, Any]:
    return {
        "instance_id": instance_id,
        "provider": provider,
        "endpoint_url": openai_base_url,
        "openai_base_url": openai_base_url,
        "api_key": api_key,
        "model_config": "qwen3.8-27b",
        "hourly_cost_usd": hourly_cost_usd,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "gpu_type": "gpu-test",
    }


def test_direct_python_provider_exec_runs_and_cleans_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    term_log = tmp_path / "term.log"
    env_dump = tmp_path / "env.json"
    provider = _write_provider(
        tmp_path / "my_provider.py",
        terminate_body=f"""
from pathlib import Path
with Path({str(term_log)!r}).open("a", encoding="utf-8") as handle:
    handle.write(str(instance_id) + "\\n")
""",
    )
    script = (
        "import json, os; "
        f"open({str(env_dump)!r}, 'w', encoding='utf-8').write(json.dumps(dict("
        "base_url=os.environ.get('COMMANDINFER_BASE_URL'), "
        "api_key=os.environ.get('COMMANDINFER_API_KEY'), "
        "model=os.environ.get('COMMANDINFER_MODEL'))))"
    )
    state = tmp_path / "state.json"
    rc = cli.main(
        _state_args(
            state,
            "exec",
            "--provider",
            "./my_provider.py:PyProvider",
            "--config",
            "qwen3.8-27b",
            "--",
            sys.executable,
            "-c",
            script,
        )
    )
    assert rc == 0
    data = json.loads(env_dump.read_text(encoding="utf-8"))
    assert data == {
        "base_url": "https://fake.invalid/v1",
        "api_key": "ci-infer-key",
        "model": "qwen3.8-27b",
    }
    assert _count_lines(term_log) == 1
    assert cli.load_state(state) == {}
    err = capsys.readouterr().err
    assert "WARNING: executing user Python code from" in err
    assert str(provider.resolve()) in err
    assert "(class PyProvider)" in err


def test_yaml_python_relative_path_exec_and_up_status_down(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    term_log = tmp_path / "term_yaml.log"
    provider = _write_provider(
        tmp_path / "lib" / "my_provider.py",
        terminate_body=f"""
from pathlib import Path
with Path({str(term_log)!r}).open("a", encoding="utf-8") as handle:
    handle.write(str(instance_id) + "\\n")
""",
    )
    yaml_dir = isolate_commandinfer_config_dir / "providers"
    yaml_dir.mkdir(parents=True, exist_ok=True)
    relative = os.path.relpath(provider, yaml_dir)
    _write_yaml_definition(isolate_commandinfer_config_dir, "my-py", path=relative)

    state = tmp_path / "state.json"
    marker = tmp_path / "child_ran.txt"
    rc_exec = cli.main(
        _state_args(
            state,
            "exec",
            "--provider",
            "my-py",
            "--config",
            "qwen3.8-27b",
            "--",
            sys.executable,
            "-c",
            f"open({str(marker)!r}, 'w').write('ran')",
        )
    )
    assert rc_exec == 0
    assert marker.exists()
    err_exec = capsys.readouterr().err
    assert "WARNING: executing user Python code from" in err_exec
    assert str(provider.resolve()) in err_exec
    assert cli.load_state(state) == {}

    rc_up = cli.main(_state_args(state, "up", "--provider", "my-py", "--config", "qwen3.8-27b"))
    assert rc_up == 0
    err_up = capsys.readouterr().err
    assert "WARNING: executing user Python code from" in err_up
    saved = cli.load_state(state)
    record = saved["py-inst-1"]
    assert record["provider"] == "my-py"
    assert record["api_key"] == "ci-infer-key"
    assert record["openai_base_url"] == "https://fake.invalid/v1"

    rc_status = cli.main(_state_args(state, "status"))
    assert rc_status == 0
    status_out = capsys.readouterr()
    assert "py-inst-1" in status_out.out
    assert "WARNING: executing user Python code from" in status_out.err

    rc_down = cli.main(_state_args(state, "down"))
    assert rc_down == 0
    down_out = capsys.readouterr()
    assert "WARNING: executing user Python code from" in down_out.err
    assert "Terminated pod py-inst-1" in down_out.out
    assert cli.load_state(state) == {}
    assert _count_lines(term_log) == 2


@pytest.mark.parametrize(
    "case",
    [
        "non_subclass",
        "missing_capabilities",
        "missing_file",
        "empty_class",
        "billing_contract",
        "class_secret_reserved",
        "override_add_cli",
        "override_validate_cli",
        "override_managed_instance",
        "inherited_endpoint",
    ],
)
def test_invalid_python_provider_classes_exit_2(
    case: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    counter = tmp_path / "loaded.log"
    top = f"""
from pathlib import Path
with Path({str(counter)!r}).open("a", encoding="utf-8") as handle:
    handle.write("loaded\\n")
"""
    if case == "non_subclass":
        path = _write_provider(tmp_path / "p.py", bases="object", top_level=top)
        rc = cli.main(["provider", "check", f"{path}:PyProvider"])
        assert rc == 2
        assert "subclass" in capsys.readouterr().err
        assert _count_lines(counter) == 1
    elif case == "missing_capabilities":
        path = _write_provider(tmp_path / "p.py", capabilities=None, top_level=top)
        rc = cli.main(["provider", "check", f"{path}:PyProvider"])
        assert rc == 2
        assert "capabilities" in capsys.readouterr().err
        assert _count_lines(counter) == 1
    elif case == "missing_file":
        rc = cli.main(["provider", "check", f"{tmp_path / 'missing.py'}:PyProvider"])
        assert rc == 2
        assert "not found" in capsys.readouterr().err
    elif case == "empty_class":
        path = _write_provider(tmp_path / "p.py", top_level=top)
        rc = cli.main(["provider", "check", f"{path}:"])
        assert rc == 2
        assert _count_lines(counter) == 0
    elif case == "billing_contract":
        path = _write_provider(
            tmp_path / "p.py",
            capabilities="ProviderCapabilities(billing=True, managed_lifecycle=False)",
            top_level=top,
        )
        rc = cli.main(["provider", "check", f"{path}:PyProvider"])
        assert rc == 2
        assert "managed_lifecycle" in capsys.readouterr().err
        assert _count_lines(counter) == 1
    elif case == "class_secret_reserved":
        path = _write_provider(
            tmp_path / "p.py",
            capabilities=(
                "ProviderCapabilities(billing=True, managed_lifecycle=True, "
                'secret_env=("COMMANDINFER_SECRET",))'
            ),
            top_level=top,
        )
        rc = cli.main(["provider", "check", f"{path}:PyProvider"])
        assert rc == 2
        assert "COMMANDINFER_" in capsys.readouterr().err
        assert _count_lines(counter) == 1
    elif case in ("override_add_cli", "override_validate_cli", "override_managed_instance"):
        method = {
            "override_add_cli": "@classmethod\ndef add_cli_arguments(cls, parser, subcommand):\n    pass",
            "override_validate_cli": "@classmethod\ndef validate_cli_args(cls, args, subcommand):\n    pass",
            "override_managed_instance": "def managed_instance(self, *args, **kwargs):\n    pass",
        }[case]
        path = _write_provider(tmp_path / "p.py", class_members=method, top_level=top)
        rc = cli.main(["provider", "check", f"{path}:PyProvider"])
        assert rc == 2
        assert "override" in capsys.readouterr().err
        assert _count_lines(counter) == 1
    elif case == "inherited_endpoint":
        path = _write_provider(
            tmp_path / "p.py",
            bases="EndpointProvider",
            capabilities=None,
            import_extra="from commandinfer.providers.endpoint import EndpointProvider",
            top_level=top,
        )
        rc = cli.main(["provider", "check", f"{path}:PyProvider"])
        assert rc == 2
        assert "override" in capsys.readouterr().err
        assert _count_lines(counter) == 1


def test_yaml_structure_errors_and_command_prefix_exit_2_without_loading(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    counter = tmp_path / "loaded.log"
    provider = _write_provider(
        tmp_path / "p.py",
        top_level=f"""
from pathlib import Path
with Path({str(counter)!r}).open("a", encoding="utf-8") as handle:
    handle.write("loaded\\n")
""",
    )
    yaml_dir = isolate_commandinfer_config_dir / "providers"
    yaml_dir.mkdir(parents=True, exist_ok=True)
    relative = os.path.relpath(provider, yaml_dir)

    (yaml_dir / "mixed.yaml").write_text(
        f"kind: python\npython:\n  path: {relative}\n  class: PyProvider\nprovision:\n  - echo\n",
        encoding="utf-8",
    )
    (yaml_dir / "mismatch.yaml").write_text(
        f"kind: command\npython:\n  path: {relative}\n  class: PyProvider\n",
        encoding="utf-8",
    )
    (yaml_dir / "apikey.yaml").write_text(
        f"kind: python\npython:\n  path: {relative}\n  class: PyProvider\napi_key_env: X\n",
        encoding="utf-8",
    )
    (yaml_dir / "reserved.yaml").write_text(
        f"kind: python\npython:\n  path: {relative}\n  class: PyProvider\n"
        "secret_env:\n  - COMMANDINFER_SECRET\n",
        encoding="utf-8",
    )
    (yaml_dir / "badpath.yaml").write_text(
        "kind: python\npython:\n  path: ./nope.py\n  class: PyProvider\n",
        encoding="utf-8",
    )
    _write_yaml_definition(isolate_commandinfer_config_dir, "valid-py", path=relative)

    for argv in (
        ["provider", "check", "mixed"],
        ["provider", "check", "mismatch"],
        ["provider", "check", "apikey"],
        ["provider", "check", "reserved"],
        ["provider", "check", "badpath"],
        ["provider", "check", "command:valid-py"],
        ["up", "--provider", "command:valid-py"],
    ):
        rc = cli.main(argv)
        assert rc == 2, argv
        capsys.readouterr()
    assert _count_lines(counter) == 0


def test_state_file_direct_python_record_is_not_auto_loaded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    counter = tmp_path / "loaded.log"
    term_log = tmp_path / "term.log"
    provider = _write_provider(
        tmp_path / "my_provider.py",
        top_level=f"""
from pathlib import Path
with Path({str(counter)!r}).open("a", encoding="utf-8") as handle:
    handle.write("loaded\\n")
""",
        terminate_body=f"""
from pathlib import Path
with Path({str(term_log)!r}).open("a", encoding="utf-8") as handle:
    handle.write(str(instance_id) + "\\n")
""",
    )
    absolute_key = f"{provider.resolve()}:PyProvider"
    state = tmp_path / "state.json"
    original = {"py-rec-1": _direct_record(absolute_key)}
    cli.save_state(state, original)

    for argv in (
        ["status"],
        ["down"],
        ["down", "--all"],
        ["exec", "--reuse", "--", sys.executable, "-c", "pass"],
    ):
        rc = cli.main(_state_args(state, *argv))
        assert rc == 2, argv
        err = capsys.readouterr().err
        assert "--provider" in err
        assert _count_lines(counter) == 0
        assert _count_lines(term_log) == 0
        assert cli.load_state(state) == original

    # Other class / relative path / symlink records are rejected without loading.
    link = tmp_path / "link_provider.py"
    link.symlink_to(provider)
    home_provider = Path(os.environ["HOME"]) / "lib" / "my_provider.py"
    _write_provider(home_provider)

    rejected = [
        (
            _direct_record(f"{provider.resolve()}:PyProvider"),
            f"{provider.resolve()}:OtherProvider",
        ),
        (_direct_record("./my_provider.py:PyProvider"), "./my_provider.py:PyProvider"),
        (_direct_record(f"{link}:PyProvider"), f"{link}:PyProvider"),
        (
            _direct_record("~/lib/my_provider.py:PyProvider"),
            "~/lib/my_provider.py:PyProvider",
        ),
    ]
    for record, explicit in rejected:
        cli.save_state(state, {"py-rec-1": record})
        rc = cli.main(
            _state_args(
                state,
                "exec",
                "--instance-id",
                "py-rec-1",
                "--provider",
                explicit,
                "--",
                sys.executable,
                "-c",
                "pass",
            )
        )
        assert rc == 2, explicit
        err = capsys.readouterr().err
        assert "--provider" in err
        assert _count_lines(counter) == 0
        assert _count_lines(term_log) == 0
        assert cli.load_state(state) == {"py-rec-1": record}


def test_load_counts_unapproved_different_class_help_reuse_and_mixed_down_all(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    counter = tmp_path / "loaded.log"
    term_log = tmp_path / "term.log"
    top = f"""
from pathlib import Path
with Path({str(counter)!r}).open("a", encoding="utf-8") as handle:
    handle.write("loaded\\n")
"""
    provider = _write_provider(
        tmp_path / "my_provider.py",
        top_level=top,
        terminate_body=f"""
from pathlib import Path
with Path({str(term_log)!r}).open("a", encoding="utf-8") as handle:
    handle.write(str(instance_id) + "\\n")
""",
    )
    key = f"{provider.resolve()}:PyProvider"
    other_key = f"{provider.resolve()}:OtherProvider"
    state = tmp_path / "state.json"

    # Help does not load the provider module.
    with pytest.raises(SystemExit) as exc_info:
        cli.main(
            [
                "--state-file",
                str(state),
                "exec",
                "--provider",
                "./my_provider.py:PyProvider",
                "--help",
            ]
        )
    assert exc_info.value.code == 0
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["bench", "--provider", f"{provider}:PyProvider", "--help"])
    assert exc_info.value.code == 0
    assert _count_lines(counter) == 0

    # Unapproved direct record, different class, mixed down --all: zero loads/stops.
    original = {"py-rec-1": _direct_record(key)}
    cli.save_state(state, original)
    rc = cli.main(_state_args(state, "status", "--provider", other_key))
    assert rc == 2
    assert _count_lines(counter) == 0
    capsys.readouterr()

    two_direct = {
        "id-a": _direct_record(key, instance_id="id-a"),
        "id-b": _direct_record(other_key, instance_id="id-b"),
    }
    cli.save_state(state, two_direct)
    rc = cli.main(_state_args(state, "down", "--all"))
    assert rc == 2
    assert _count_lines(counter) == 0
    assert _count_lines(term_log) == 0
    assert cli.load_state(state) == two_direct
    assert "--provider" in capsys.readouterr().err

    # Explicitly approved direct provider loads once and runs.
    cli.save_state(state, original)
    rc = cli.main(
        _state_args(
            state,
            "exec",
            "--instance-id",
            "py-rec-1",
            "--provider",
            key,
            "--",
            sys.executable,
            "-c",
            "pass",
        )
    )
    assert rc == 0
    assert _count_lines(counter) == 1
    assert _count_lines(term_log) == 0
    assert cli.load_state(state) == original
    err = capsys.readouterr().err
    assert err.count("WARNING: executing user Python code from") == 1

    rc = cli.main(_state_args(state, "status", "--provider", key))
    assert rc == 0
    assert _count_lines(counter) == 2
    assert "py-rec-1" in capsys.readouterr().out

    term_log.unlink(missing_ok=True)
    rc = cli.main(_state_args(state, "down", "--provider", key))
    assert rc == 0
    assert _count_lines(counter) == 3
    assert _count_lines(term_log) == 1
    assert cli.load_state(state) == {}


def test_same_file_two_classes_loaded_once_per_cli_call(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    counter = tmp_path / "loaded.log"
    term_log = tmp_path / "term.log"
    source = _provider_source(
        class_name="PyProvider",
        provider_name="py-a",
        top_level=f"""
from pathlib import Path
with Path({str(counter)!r}).open("a", encoding="utf-8") as handle:
    handle.write("loaded\\n")
""",
        terminate_body=f"""
from pathlib import Path
with Path({str(term_log)!r}).open("a", encoding="utf-8") as handle:
    handle.write(str(instance_id) + "\\n")
""",
    )
    second_class = _provider_source(
        class_name="OtherProvider",
        provider_name="py-b",
        terminate_body=f"""
from pathlib import Path
with Path({str(term_log)!r}).open("a", encoding="utf-8") as handle:
    handle.write(str(instance_id) + "\\n")
""",
    )
    second_body = second_class.split("class OtherProvider", 1)[1]
    provider = tmp_path / "shared.py"
    provider.write_text(source + "\nclass OtherProvider" + second_body, encoding="utf-8")

    yaml_dir = isolate_commandinfer_config_dir / "providers"
    yaml_dir.mkdir(parents=True, exist_ok=True)
    relative = os.path.relpath(provider, yaml_dir)
    _write_yaml_definition(
        isolate_commandinfer_config_dir, "py-a", path=relative, class_name="PyProvider"
    )
    _write_yaml_definition(
        isolate_commandinfer_config_dir, "py-b", path=relative, class_name="OtherProvider"
    )

    state = tmp_path / "state.json"
    state_records = {
        "id-a": _direct_record("py-a", instance_id="id-a"),
        "id-b": _direct_record("py-b", instance_id="id-b"),
    }
    cli.save_state(state, state_records)
    rc = cli.main(_state_args(state, "down", "--all"))
    assert rc == 0
    out = capsys.readouterr()
    assert _count_lines(counter) == 1
    assert out.err.count("WARNING: executing user Python code from") == 1
    assert _count_lines(term_log) == 2
    assert cli.load_state(state) == {}


def test_provider_check_python_direct_yaml_and_dry_run(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    counter = tmp_path / "loaded.log"
    init_log = tmp_path / "init.log"
    provider = _write_provider(
        tmp_path / "my_provider.py",
        top_level=f"""
from pathlib import Path
with Path({str(counter)!r}).open("a", encoding="utf-8") as handle:
    handle.write("loaded\\n")
""",
        class_members=f"""
def __init__(self):
    Path({str(init_log)!r}).open("a", encoding="utf-8").write("init\\n")
""",
        provision_body='raise AssertionError("must not provision")',
        terminate_body='raise AssertionError("must not terminate")',
    )
    yaml_dir = isolate_commandinfer_config_dir / "providers"
    yaml_dir.mkdir(parents=True, exist_ok=True)
    _write_yaml_definition(
        isolate_commandinfer_config_dir,
        "check-py",
        path=os.path.relpath(provider, yaml_dir),
    )
    direct = f"{provider}:PyProvider"

    for argv in (
        ["provider", "check", direct],
        ["provider", "check", direct, "--dry-run"],
        ["provider", "check", "check-py"],
        ["provider", "check", "check-py", "--dry-run"],
    ):
        rc = cli.main(argv)
        assert rc == 0, argv
        out = capsys.readouterr()
        assert "kind=python" in out.out
        assert "valid=yes" in out.out
        assert "WARNING: executing user Python code from" in out.err
    assert _count_lines(counter) == 4
    assert _count_lines(init_log) == 0

    # Calling main twice in the same process reloads and warns again.
    rc1 = cli.main(["provider", "check", direct])
    err1 = capsys.readouterr().err
    rc2 = cli.main(["provider", "check", direct])
    err2 = capsys.readouterr().err
    assert rc1 == 0 and rc2 == 0
    assert "WARNING: executing user Python code from" in err1
    assert "WARNING: executing user Python code from" in err2
    assert _count_lines(counter) == 6
    assert _count_lines(init_log) == 0


def test_yaml_secret_env_scanned_without_loading_and_no_false_warning(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    counter = tmp_path / "loaded.log"
    provider = _write_provider(
        tmp_path / "p.py",
        top_level=f"""
from pathlib import Path
with Path({str(counter)!r}).open("a", encoding="utf-8") as handle:
    handle.write("loaded\\n")
""",
    )
    yaml_dir = isolate_commandinfer_config_dir / "providers"
    yaml_dir.mkdir(parents=True, exist_ok=True)
    relative = os.path.relpath(provider, yaml_dir)
    _write_yaml_definition(
        isolate_commandinfer_config_dir,
        "secret-py",
        path=relative,
        kind=None,
        extra_yaml="secret_env:\n  - MY_PY_TOKEN\n",
    )
    names = command_definition_secret_env_names(warn=True)
    assert "MY_PY_TOKEN" in names
    assert capsys.readouterr().err == ""
    assert _count_lines(counter) == 0

    cfg = {"model": {"id": "qwen3.8-27b"}, "vllm": {"max_model_len": 32768}}
    env = cli.build_exec_env(
        cfg,
        openai_base_url="https://fake.invalid/v1",
        api_key="k",
        base_env={"MY_PY_TOKEN": "secret", "KEEP_ME": "1"},
    )
    assert "MY_PY_TOKEN" not in env
    assert env["KEEP_ME"] == "1"

    available = available_providers()
    assert "secret-py" in available
    provider_ref = get_provider_class("secret-py")
    assert isinstance(provider_ref, PythonProviderRef)
    assert _count_lines(counter) == 0


def test_available_providers_omits_command_alias_for_python_builtin_name(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    counter = tmp_path / "loaded.log"
    provider = _write_provider(
        tmp_path / "p.py",
        top_level=f"""
from pathlib import Path
with Path({str(counter)!r}).open("a", encoding="utf-8") as handle:
    handle.write("loaded\\n")
""",
    )
    yaml_dir = isolate_commandinfer_config_dir / "providers"
    yaml_dir.mkdir(parents=True, exist_ok=True)
    _write_yaml_definition(
        isolate_commandinfer_config_dir,
        "runpod",
        path=os.path.relpath(provider, yaml_dir),
    )
    names = available_providers()
    assert "runpod" in names
    assert "command:runpod" not in names
    with pytest.raises(ProviderConfigError):
        get_provider_class("command:runpod")
    assert _count_lines(counter) == 0


def test_python_provider_load_failure_hides_exception_body(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    _write_provider(
        tmp_path / "bad.py",
        top_level='raise ProviderConfigError("top-secret-body")',
    )
    state = tmp_path / "state.json"
    rc = cli.main(
        _state_args(
            state,
            "exec",
            "--provider",
            "./bad.py:PyProvider",
            "--config",
            "qwen3.8-27b",
            "--",
            sys.executable,
            "-c",
            "pass",
        )
    )
    assert rc == 2
    err = capsys.readouterr().err
    assert "ProviderConfigError" in err
    assert "top-secret-body" not in err


def test_python_creation_errors_exit_2_and_constructor_argument_filtering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    provision_log = tmp_path / "provision.log"

    key_error = _write_provider(
        tmp_path / "keyerr.py",
        class_members='def __init__(self):\n    raise KeyError("secret-key-body")',
        provision_body=f"""
from pathlib import Path
Path({str(provision_log)!r}).open("a", encoding="utf-8").write("provisioned\\n")
return InstanceInfo(instance_id="x", endpoint_url="https://fake.invalid/v1", provider=self.name, gpu_type=gpu_type, model_config=model_config)
""",
    )
    rc = cli.main(
        _state_args(
            state,
            "exec",
            "--provider",
            f"{key_error}:PyProvider",
            "--config",
            "qwen3.8-27b",
            "--",
            sys.executable,
            "-c",
            "pass",
        )
    )
    assert rc == 2
    err = capsys.readouterr().err
    assert "KeyError" in err
    assert "secret-key-body" not in err
    assert _count_lines(provision_log) == 0

    long_message = "configure-MY_PROVIDER=" + "a" * 260
    config_error = _write_provider(
        tmp_path / "configerr.py",
        class_members=f"""
def __init__(self):
    raise ProviderConfigError({long_message!r})
""",
    )
    rc = cli.main(
        _state_args(
            state,
            "exec",
            "--provider",
            f"{config_error}:PyProvider",
            "--config",
            "qwen3.8-27b",
            "--",
            sys.executable,
            "-c",
            "pass",
        )
    )
    assert rc == 2
    err = capsys.readouterr().err
    assert "configure-MY_PROVIDER=" in err
    assert long_message[:200] in err
    assert long_message not in err

    init_log = tmp_path / "init_arg.txt"
    no_args = _write_provider(
        tmp_path / "initarg.py",
        class_members=f"""
def __init__(self, max_runtime_seconds=None):
    with open({str(init_log)!r}, "w", encoding="utf-8") as handle:
        handle.write(str(max_runtime_seconds))
""",
    )
    rc = cli.main(
        _state_args(
            state,
            "exec",
            "--provider",
            f"{no_args}:PyProvider",
            "--config",
            "qwen3.8-27b",
            "--max-runtime",
            "77",
            "--",
            sys.executable,
            "-c",
            "pass",
        )
    )
    assert rc == 0
    assert init_log.read_text(encoding="utf-8") == "77"


def test_python_validation_failure_skips_or_terminates_by_management(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RUNPOD_API_KEY", "management-secret-value")
    state = tmp_path / "state.json"
    provision_log = tmp_path / "prov.log"
    wait_log = tmp_path / "wait.log"
    term_log = tmp_path / "term.log"

    provision_body = f"""
from pathlib import Path
Path({str(provision_log)!r}).open("a", encoding="utf-8").write("prov\\n")
return InstanceInfo(
    instance_id="py-val-1",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.1,
    api_key=os.environ["RUNPOD_API_KEY"],
)
"""
    wait_body = f"""
from pathlib import Path
Path({str(wait_log)!r}).open("a", encoding="utf-8").write("wait\\n")
return "https://fake.invalid/v1"
"""
    terminate_body = f"""
from pathlib import Path
Path({str(term_log)!r}).open("a", encoding="utf-8").write(str(instance_id) + "\\n")
"""
    unmanaged = _write_provider(
        tmp_path / "unmanaged.py",
        capabilities="ProviderCapabilities(billing=False, managed_lifecycle=False, default_concurrency=2)",
        provision_body=provision_body,
        wait_body=wait_body,
        terminate_body=terminate_body,
    )
    rc = cli.main(
        _state_args(
            state,
            "exec",
            "--provider",
            f"{unmanaged}:PyProvider",
            "--config",
            "qwen3.8-27b",
            "--",
            sys.executable,
            "-c",
            "pass",
        )
    )
    assert rc == 2
    err = capsys.readouterr().err
    assert "RUNPOD_API_KEY" in err
    assert "management-secret-value" not in err
    assert _count_lines(provision_log) == 1
    assert _count_lines(wait_log) == 0
    assert _count_lines(term_log) == 0
    assert cli.load_state(state) == {}

    managed = _write_provider(
        tmp_path / "managed.py",
        provision_body=provision_body,
        wait_body=wait_body,
        terminate_body=terminate_body,
    )
    rc = cli.main(
        _state_args(
            state,
            "exec",
            "--provider",
            f"{managed}:PyProvider",
            "--config",
            "qwen3.8-27b",
            "--",
            sys.executable,
            "-c",
            "pass",
        )
    )
    assert rc == 2
    err = capsys.readouterr().err
    assert "RUNPOD_API_KEY" in err
    assert "management-secret-value" not in err
    assert _count_lines(term_log) == 1
    assert _count_lines(wait_log) == 0
    assert cli.load_state(state) == {}


def test_python_validation_failure_with_termination_failure_keeps_keyless_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RUNPOD_API_KEY", "management-secret-value")
    state = tmp_path / "state.json"
    provider = _write_provider(
        tmp_path / "p.py",
        provision_body="""
return InstanceInfo(
    instance_id="py-fail-1",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.1,
    api_key=os.environ["RUNPOD_API_KEY"],
)
""",
        terminate_body='raise RuntimeError("termination-secret-body")',
    )
    rc = cli.main(
        _state_args(
            state,
            "exec",
            "--provider",
            f"{provider}:PyProvider",
            "--config",
            "qwen3.8-27b",
            "--",
            sys.executable,
            "-c",
            "pass",
        )
    )
    assert rc == 1
    err = capsys.readouterr().err
    assert "py-fail-1" in err
    assert "commandinfer down py-fail-1 --provider" in err
    assert "termination-secret-body" not in err
    saved = cli.load_state(state)
    assert "py-fail-1" in saved
    assert saved["py-fail-1"]["api_key"] is None
    assert saved["py-fail-1"]["endpoint_url"] == ""


def test_termination_failure_keeps_record_and_shows_id_guidance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    term_log = tmp_path / "term.log"
    provider = _write_provider(
        tmp_path / "p.py",
        terminate_body=f"""
from pathlib import Path
with Path({str(term_log)!r}).open("a", encoding="utf-8") as handle:
    handle.write(str(instance_id) + "\\n")
raise RuntimeError("leaky-termination-body")
""",
    )
    rc = cli.main(
        _state_args(
            state,
            "exec",
            "--provider",
            f"{provider}:PyProvider",
            "--config",
            "qwen3.8-27b",
            "--",
            sys.executable,
            "-c",
            "pass",
        )
    )
    assert rc == 1
    err = capsys.readouterr().err
    assert "py-inst-1" in err
    assert "commandinfer down py-inst-1 --provider" in err
    assert "leaky-termination-body" not in err
    assert "Traceback" not in err
    assert _count_lines(term_log) == 1
    saved = cli.load_state(state)
    assert "py-inst-1" in saved
    assert saved["py-inst-1"]["provider"] == f"{provider.resolve()}:PyProvider"


def test_dynamic_secret_env_reserved_rejected_before_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    provision_log = tmp_path / "prov.log"
    provider = _write_provider(
        tmp_path / "p.py",
        class_members='def secret_env_names(self):\n    return ("COMMANDINFER_BAD",)',
        provision_body=f"""
from pathlib import Path
Path({str(provision_log)!r}).open("a", encoding="utf-8").write("prov\\n")
return InstanceInfo(instance_id="x", endpoint_url="https://fake.invalid/v1", provider=self.name, gpu_type=gpu_type, model_config=model_config)
""",
    )
    rc = cli.main(
        _state_args(
            state,
            "exec",
            "--provider",
            f"{provider}:PyProvider",
            "--config",
            "qwen3.8-27b",
            "--",
            sys.executable,
            "-c",
            "pass",
        )
    )
    assert rc == 2
    err = capsys.readouterr().err
    assert "COMMANDINFER_BAD" in err
    assert _count_lines(provision_log) == 0


def test_python_up_reuse_down_secret_env_and_api_key_env_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CAP_SECRET", "cap-secret-value")
    monkeypatch.setenv("DYN_SECRET", "dyn-secret-value")
    monkeypatch.setenv("HOST_API_KEY_ENV", "host-env-secret")
    state = tmp_path / "state.json"
    term_log = tmp_path / "term.log"
    counter = tmp_path / "loaded.log"
    provider = _write_provider(
        tmp_path / "p.py",
        capabilities=(
            "ProviderCapabilities(billing=True, managed_lifecycle=True, "
            'default_concurrency=2, secret_env=("CAP_SECRET",))'
        ),
        class_members='def secret_env_names(self):\n    return ("DYN_SECRET",)',
        top_level=f"""
from pathlib import Path
with Path({str(counter)!r}).open("a", encoding="utf-8") as handle:
    handle.write("loaded\\n")
""",
        terminate_body=f"""
from pathlib import Path
with Path({str(term_log)!r}).open("a", encoding="utf-8") as handle:
    handle.write(str(instance_id) + "\\n")
""",
    )
    key = f"{provider.resolve()}:PyProvider"
    rc_up = cli.main(_state_args(state, "up", "--provider", key, "--config", "qwen3.8-27b"))
    assert rc_up == 0
    err_up = capsys.readouterr().err
    assert "WARNING: executing user Python code from" in err_up
    saved = cli.load_state(state)
    record = saved["py-inst-1"]
    assert record["provider"] == key
    assert record["api_key"] == "ci-infer-key"
    assert set(record.get("secret_env_names", [])) == {"CAP_SECRET", "DYN_SECRET"}

    env_dump = tmp_path / "reuse_env.json"
    script = (
        "import json, os; "
        f"open({str(env_dump)!r}, 'w', encoding='utf-8').write(json.dumps(dict("
        "base_url=os.environ.get('COMMANDINFER_BASE_URL'), "
        "api_key=os.environ.get('COMMANDINFER_API_KEY'), "
        "has_cap='CAP_SECRET' in os.environ, "
        "has_dyn='DYN_SECRET' in os.environ)))"
    )
    rc_reuse = cli.main(
        _state_args(
            state,
            "exec",
            "--instance-id",
            "py-inst-1",
            "--provider",
            key,
            "--",
            sys.executable,
            "-c",
            script,
        )
    )
    assert rc_reuse == 0
    data = json.loads(env_dump.read_text(encoding="utf-8"))
    assert data == {
        "base_url": "https://fake.invalid/v1",
        "api_key": "ci-infer-key",
        "has_cap": False,
        "has_dyn": False,
    }
    assert _count_lines(term_log) == 0
    assert cli.load_state(state) == saved

    tampered = dict(saved)
    tampered["py-inst-1"] = dict(record)
    tampered["py-inst-1"]["api_key_env"] = "HOST_API_KEY_ENV"
    cli.save_state(state, tampered)
    rc_tampered = cli.main(
        _state_args(
            state,
            "exec",
            "--instance-id",
            "py-inst-1",
            "--provider",
            key,
            "--",
            sys.executable,
            "-c",
            "pass",
        )
    )
    assert rc_tampered == 2
    err_tampered = capsys.readouterr().err
    assert "api_key_env" in err_tampered
    assert "host-env-secret" not in err_tampered
    assert cli.load_state(state) == tampered

    rc_empty_id = cli.main(
        _state_args(
            state,
            "exec",
            "--provider",
            key,
            "--instance-id",
            "",
            "--",
            sys.executable,
            "-c",
            "pass",
        )
    )
    assert rc_empty_id == 2
    capsys.readouterr()

    rc_down = cli.main(_state_args(state, "down", "--provider", key))
    assert rc_down == 0
    assert _count_lines(term_log) == 1
    assert cli.load_state(state) == {}


def test_python_up_unmanaged_interrupt_propagates_without_terminate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    term_log = tmp_path / "term.log"
    provision_log = tmp_path / "prov.log"
    provider = _write_provider(
        tmp_path / "p.py",
        capabilities="ProviderCapabilities(billing=False, managed_lifecycle=False, default_concurrency=2)",
        provision_body=f"""
from pathlib import Path
Path({str(provision_log)!r}).open("a", encoding="utf-8").write("prov\\n")
return InstanceInfo(
    instance_id="py-unmanaged-1",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.0,
    api_key=None,
)
""",
        wait_body="raise KeyboardInterrupt()",
        terminate_body=f"""
from pathlib import Path
Path({str(term_log)!r}).open("a", encoding="utf-8").write(str(instance_id) + "\\n")
""",
    )
    with pytest.raises(KeyboardInterrupt):
        cli.main(
            _state_args(
                state,
                "up",
                "--provider",
                f"{provider.resolve()}:PyProvider",
                "--config",
                "qwen3.8-27b",
            )
        )
    assert _count_lines(provision_log) == 1
    assert _count_lines(term_log) == 0
    assert cli.load_state(state) == {}


def test_python_timer_terminates_and_blocks_body(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    term_log = tmp_path / "term.log"
    marker = tmp_path / "child_marker.txt"
    provider = _write_provider(
        tmp_path / "p.py",
        wait_body=f"""
import time
deadline = time.monotonic() + 8
while time.monotonic() < deadline:
    if os.path.exists({str(term_log)!r}):
        break
    time.sleep(0.02)
return "https://fake.invalid/v1"
""",
        terminate_body=f"""
from pathlib import Path
with Path({str(term_log)!r}).open("a", encoding="utf-8") as handle:
    handle.write(str(instance_id) + "\\n")
""",
    )
    rc = cli.main(
        _state_args(
            state,
            "exec",
            "--provider",
            f"{provider.resolve()}:PyProvider",
            "--config",
            "qwen3.8-27b",
            "--max-runtime",
            "1",
            "--",
            sys.executable,
            "-c",
            f"open({str(marker)!r}, 'w').write('ran')",
        )
    )
    assert rc == 1
    assert not marker.exists()
    assert _count_lines(term_log) == 1
    assert cli.load_state(state) == {}
    err = capsys.readouterr().err
    assert "max_runtime_seconds exceeded" in err


def test_python_batch_smoke_reuse_and_unknown_rate_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(batch, "check_vllm_health", lambda *a, **kw: True)
    monkeypatch.setattr(batch, "fetch_vllm_metrics", lambda *a, **kw: None)
    state = tmp_path / "state.json"
    term_log = tmp_path / "term.log"
    counter = tmp_path / "loaded.log"
    provider = _write_provider(
        tmp_path / "p.py",
        top_level=f"""
from pathlib import Path
with Path({str(counter)!r}).open("a", encoding="utf-8") as handle:
    handle.write("loaded\\n")
""",
        terminate_body=f"""
from pathlib import Path
with Path({str(term_log)!r}).open("a", encoding="utf-8") as handle:
    handle.write(str(instance_id) + "\\n")
""",
    )
    key = f"{provider.resolve()}:PyProvider"
    marker = tmp_path / "batch_marker.txt"
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(
        json.dumps(
            {
                "id": "t1",
                "cmd": [
                    sys.executable,
                    "-c",
                    f"open({str(marker)!r}, 'w').write('ok')",
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "batch_out"
    rc = cli.main(
        _state_args(
            state,
            "batch",
            "--provider",
            key,
            "--tasks",
            str(tasks),
            "--output-dir",
            str(out_dir),
            "--config",
            "qwen3.8-27b",
            "--concurrency",
            "1",
        )
    )
    assert rc == 0
    assert marker.exists()
    assert _count_lines(counter) == 1
    assert _count_lines(term_log) == 1
    assert cli.load_state(state) == {}
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["provider"] == key
    err = capsys.readouterr().err
    assert "WARNING: executing user Python code from" in err

    # Reuse path uses the stored record and leaves the instance running.
    record = _direct_record(key, instance_id="py-batch-reuse")
    cli.save_state(state, {"py-batch-reuse": record})
    reuse_marker = tmp_path / "reuse_marker.txt"
    reuse_tasks = tmp_path / "reuse_tasks.jsonl"
    reuse_tasks.write_text(
        json.dumps(
            {
                "id": "t1",
                "cmd": [
                    sys.executable,
                    "-c",
                    f"open({str(reuse_marker)!r}, 'w').write('ok')",
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    rc_reuse = cli.main(
        _state_args(
            state,
            "batch",
            "--instance-id",
            "py-batch-reuse",
            "--provider",
            key,
            "--tasks",
            str(reuse_tasks),
            "--output-dir",
            str(tmp_path / "reuse_out"),
            "--concurrency",
            "1",
        )
    )
    assert rc_reuse == 0
    assert reuse_marker.exists()
    assert _count_lines(term_log) == 1
    assert _count_lines(counter) == 2
    assert cli.load_state(state) == {"py-batch-reuse": record}

    unknown_rate = dict(record)
    unknown_rate["hourly_cost_usd"] = None
    cli.save_state(state, {"py-batch-reuse": unknown_rate})
    rc_budget = cli.main(
        _state_args(
            state,
            "batch",
            "--instance-id",
            "py-batch-reuse",
            "--provider",
            key,
            "--tasks",
            str(reuse_tasks),
            "--output-dir",
            str(tmp_path / "budget_out"),
            "--concurrency",
            "1",
            "--max-budget-usd",
            "1",
        )
    )
    assert rc_budget == 2
    err_budget = capsys.readouterr().err
    assert "--max-budget-usd" in err_budget
    assert "hourly" in err_budget.lower()
    assert _count_lines(counter) == 2
    assert cli.load_state(state) == {"py-batch-reuse": unknown_rate}


def test_python_bench_help_provision_and_creation_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    counter = tmp_path / "loaded.log"
    term_log = tmp_path / "term.log"
    provider = _write_provider(
        tmp_path / "p.py",
        top_level=f"""
from pathlib import Path
with Path({str(counter)!r}).open("a", encoding="utf-8") as handle:
    handle.write("loaded\\n")
""",
        terminate_body=f"""
from pathlib import Path
with Path({str(term_log)!r}).open("a", encoding="utf-8") as handle:
    handle.write(str(instance_id) + "\\n")
""",
    )
    with pytest.raises(SystemExit) as exc_info:
        eval_throughput.main(["--provider", f"{provider}:PyProvider", "--help"])
    assert exc_info.value.code == 0
    assert _count_lines(counter) == 0

    async def _fake_run_benchmark(**kwargs: Any) -> Any:
        return eval_throughput.BenchmarkReport(
            model=kwargs["model"],
            base_url=kwargs["base_url"],
            concurrency=kwargs["concurrency"],
            num_requests=kwargs["num_requests"],
            succeeded=kwargs["num_requests"],
            failed=0,
            wall_time_s=0.1,
            cold_start_s=kwargs.get("cold_start_s"),
            total_prompt_tokens=10,
            total_completion_tokens=5,
            completion_tps=50.0,
            total_tps=150.0,
            latency_p50_s=0.1,
            latency_p95_s=0.1,
            latency_max_s=0.1,
            apc_hit_rate=None,
            apc_cache_hit_tokens=None,
            hourly_rate_usd=kwargs["hourly_rate_usd"],
            batch_cost_usd=0.0,
            cost_per_completed_task_usd=0.0,
        )

    monkeypatch.setattr(eval_throughput, "run_benchmark", _fake_run_benchmark)
    rc = eval_throughput.main(
        [
            "--provider",
            f"{provider.resolve()}:PyProvider",
            "--provision",
            "--config",
            "qwen3.8-27b",
            "--concurrency",
            "1",
            "--num-requests",
            "1",
            "--no-warmup",
        ]
    )
    assert rc == 0
    assert _count_lines(counter) == 1
    assert _count_lines(term_log) == 1
    err = capsys.readouterr().err
    assert "WARNING: executing user Python code from" in err

    failing = _write_provider(
        tmp_path / "fail.py",
        top_level=f"""
from pathlib import Path
with Path({str(counter)!r}).open("a", encoding="utf-8") as handle:
    handle.write("loaded\\n")
""",
        class_members='def __init__(self):\n    raise KeyError("bench-secret-body")',
    )
    rc_fail = eval_throughput.main(
        [
            "--provider",
            f"{failing.resolve()}:PyProvider",
            "--provision",
            "--config",
            "qwen3.8-27b",
            "--concurrency",
            "1",
            "--num-requests",
            "1",
        ]
    )
    assert rc_fail == 2
    err_fail = capsys.readouterr().err
    assert "KeyError" in err_fail
    assert "bench-secret-body" not in err_fail


def test_unapproved_direct_record_blocks_idless_reuse_before_yaml_record(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    counter = tmp_path / "loaded.log"
    provider = _write_provider(
        tmp_path / "p.py",
        top_level=f"""
from pathlib import Path
with Path({str(counter)!r}).open("a", encoding="utf-8") as handle:
    handle.write("loaded\\n")
""",
    )
    yaml_dir = isolate_commandinfer_config_dir / "providers"
    yaml_dir.mkdir(parents=True, exist_ok=True)
    _write_yaml_definition(
        isolate_commandinfer_config_dir,
        "my-py",
        path=os.path.relpath(provider, yaml_dir),
    )
    key = f"{provider.resolve()}:PyProvider"
    state = tmp_path / "state.json"
    child_marker = tmp_path / "child.txt"
    for records in (
        {
            "a-direct": _direct_record(key, instance_id="a-direct", openai_base_url=""),
            "b-yaml": _direct_record("my-py", instance_id="b-yaml"),
        },
        {
            "a-yaml": _direct_record("my-py", instance_id="a-yaml"),
            "b-direct": _direct_record(key, instance_id="b-direct", openai_base_url=""),
        },
    ):
        cli.save_state(state, records)
        rc = cli.main(
            _state_args(
                state,
                "exec",
                "--reuse",
                "--",
                sys.executable,
                "-c",
                f"open({str(child_marker)!r}, 'w').write('ran')",
            )
        )
        assert rc == 2
        err = capsys.readouterr().err
        assert "--provider" in err
        assert _count_lines(counter) == 0
        assert not child_marker.exists()
        assert cli.load_state(state) == records


def test_python_provider_state_file_not_writable_refuses_before_load_and_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    counter = tmp_path / "loaded.log"
    provision_log = tmp_path / "prov.log"
    provider = _write_provider(
        tmp_path / "p.py",
        top_level=f"""
from pathlib import Path
with Path({str(counter)!r}).open("a", encoding="utf-8") as handle:
    handle.write("loaded\\n")
""",
        provision_body=f"""
from pathlib import Path
Path({str(provision_log)!r}).open("a", encoding="utf-8").write("prov\\n")
return InstanceInfo(instance_id="x", endpoint_url="https://fake.invalid/v1", provider=self.name, gpu_type=gpu_type, model_config=model_config)
""",
    )
    blocked = tmp_path / "blocked"
    blocked.write_text("not a directory", encoding="utf-8")
    state = blocked / "instances.json"
    rc = cli.main(
        _state_args(
            state,
            "up",
            "--provider",
            f"{provider.resolve()}:PyProvider",
            "--config",
            "qwen3.8-27b",
        )
    )
    assert rc == 2
    assert "not writable" in capsys.readouterr().err
    assert _count_lines(counter) == 0
    assert _count_lines(provision_log) == 0


def test_down_all_mixed_runpod_and_failing_python_init_stops_nothing(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from commandinfer.providers.runpod import RunPodProvider

    monkeypatch.chdir(tmp_path)
    counter = tmp_path / "loaded.log"
    provider = _write_provider(
        tmp_path / "fail.py",
        class_members='def __init__(self):\n    raise KeyError("init-secret-body")',
        top_level=f"""
from pathlib import Path
with Path({str(counter)!r}).open("a", encoding="utf-8") as handle:
    handle.write("loaded\\n")
""",
    )
    yaml_dir = isolate_commandinfer_config_dir / "providers"
    yaml_dir.mkdir(parents=True, exist_ok=True)
    _write_yaml_definition(
        isolate_commandinfer_config_dir,
        "bad-py",
        path=os.path.relpath(provider, yaml_dir),
    )
    state = tmp_path / "state.json"
    original = {
        "runpod-id": _direct_record("runpod", instance_id="runpod-id"),
        "py-id": _direct_record("bad-py", instance_id="py-id"),
    }
    cli.save_state(state, original)
    terminated: list[str] = []
    monkeypatch.setattr(
        RunPodProvider,
        "terminate",
        lambda self, iid: terminated.append(iid),
    )
    rc = cli.main(_state_args(state, "down", "--all"))
    assert rc == 2
    assert terminated == []
    assert _count_lines(counter) == 1
    err = capsys.readouterr().err
    assert "KeyError" in err
    assert "init-secret-body" not in err
    assert cli.load_state(state) == original


def test_python_up_timer_fired_before_ready_exits_1_without_ready_line(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    term_log = tmp_path / "term.log"
    provider = _write_provider(
        tmp_path / "p.py",
        wait_body=f"""
import time
deadline = time.monotonic() + 8
while time.monotonic() < deadline:
    if os.path.exists({str(term_log)!r}):
        break
    time.sleep(0.02)
return "https://fake.invalid/v1"
""",
        terminate_body=f"""
from pathlib import Path
with Path({str(term_log)!r}).open("a", encoding="utf-8") as handle:
    handle.write(str(instance_id) + "\\n")
""",
    )
    rc = cli.main(
        _state_args(
            state,
            "up",
            "--provider",
            f"{provider.resolve()}:PyProvider",
            "--config",
            "qwen3.8-27b",
            "--max-runtime",
            "1",
        )
    )
    assert rc == 1
    assert _count_lines(term_log) == 1
    assert cli.load_state(state) == {}
    captured = capsys.readouterr()
    assert "[ready]" not in captured.out
    assert "max_runtime_seconds exceeded" in captured.err


def test_docs_providers_contract_example_runs_in_separate_process(
    tmp_path: Path,
) -> None:
    docs_path = REPO_ROOT / "docs" / "providers.md"
    text = docs_path.read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", text, re.S)
    assert len(blocks) == 1
    assert "run_provider_contract" in blocks[0]
    assert "managed_instance" in text
    assert "secret_env_names()" in text
    assert "ProviderConfigError" in text
    assert "commandinfer.providers.contract" in text
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "docs/providers.md" in readme

    script = tmp_path / "contract_example.py"
    script.write_text(blocks[0], encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    assert "provider contract: passed" in result.stdout
