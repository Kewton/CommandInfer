"""Tests for user Python provider loading, validation, approval, and docs."""

from __future__ import annotations

import builtins
import contextlib
import errno
import json
import os
import re
import stat
import subprocess
import sys
import textwrap
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
import yaml

from collections.abc import Callable, Mapping, Sequence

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
    cost_body: str = "return 0.01",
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
    members += "    def get_cost_estimate(self, instance_id):\n"
    members += textwrap.indent(textwrap.dedent(cost_body).strip() + "\n", "        ")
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


def _subprocess_env() -> dict[str, str]:
    env = {
        key: value for key, value in os.environ.items() if key not in {"RUNPOD_API_KEY", "HF_TOKEN"}
    }
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    return env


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


def _write_raw_provider(path: Path, source: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(source), encoding="utf-8")
    return path


def _write_tasks_file(path: Path, marker: Path | None = None) -> Path:
    script = f"open({str(marker)!r}, 'w').write('ran')" if marker is not None else "pass"
    path.write_text(
        json.dumps({"id": "t1", "cmd": [sys.executable, "-c", script]}) + "\n",
        encoding="utf-8",
    )
    return path


def _write_command_definition(
    isolate_commandinfer_config_dir: Path,
    name: str,
    *,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    directory = isolate_commandinfer_config_dir / "providers"
    directory.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {
        "kind": "command",
        "provision": [sys.executable, "-c", "print('{}')"],
        "status": [
            sys.executable,
            "-c",
            'import json; print(json.dumps({"status": "terminated"}))',
        ],
        "terminate": [sys.executable, "-c", "pass"],
        "hourly_cost_usd": 1.0,
    }
    if extra:
        data.update(dict(extra))
    path = directory / f"{name}.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


# Upper bound that only keeps a broken implementation from hanging the test run. No test
# decides pass or fail from how long something took: the order is checked through events.
_WATCHDOG_SECONDS = 10.0
_SYNC_MODULE = "_commandinfer_test_provider_sync"
_SYNC_IMPORT = f"import {_SYNC_MODULE} as _sync_module"


class _ProviderSync:
    """Events shared between a generated provider file, fake timers, and the test body."""

    def __init__(self) -> None:
        self.wait_entered = threading.Event()
        self.terminate_finished = threading.Event()
        self.wait_returned = threading.Event()
        self.timer_finished = threading.Event()
        self.events: list[str] = []
        self.termination_ids: list[str] = []
        self.worker_errors: list[BaseException] = []
        self.timer_threads: list[threading.Thread] = []
        self.fail_termination: BaseException | None = None
        self.on_wait: Any = None
        self._lock = threading.Lock()

    def record(self, event: str) -> None:
        with self._lock:
            self.events.append(event)

    def enter_wait(self) -> None:
        """Called by the provider where the stop must happen; returns only after it did."""
        self.record("wait_entered")
        if callable(self.on_wait):
            self.on_wait()
        self.wait_entered.set()
        if not self.terminate_finished.wait(_WATCHDOG_SECONDS):
            self.record("wait_timeout")
            raise AssertionError("termination did not finish while waiting")
        self.record("wait_returned")
        self.wait_returned.set()

    def terminate(self, instance_id: str) -> None:
        self.record("terminate_started")
        with self._lock:
            self.termination_ids.append(instance_id)
        try:
            if self.fail_termination is not None:
                raise self.fail_termination
        finally:
            self.record("terminate_finished")
            self.terminate_finished.set()

    def join_timers(self) -> None:
        for thread in self.timer_threads:
            thread.join(_WATCHDOG_SECONDS)
            assert not thread.is_alive()

    def assert_stopped_during_wait(self) -> None:
        self.join_timers()
        assert not self.worker_errors
        assert "wait_timeout" not in self.events
        assert self.events == [
            "wait_entered",
            "timer_fired",
            "terminate_started",
            "terminate_finished",
            "wait_returned",
        ]


def _install_provider_sync(monkeypatch: pytest.MonkeyPatch) -> _ProviderSync:
    import types

    sync = _ProviderSync()
    module = types.ModuleType(_SYNC_MODULE)
    module.sync = sync  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, _SYNC_MODULE, module)
    return sync


_SYNC_WAIT_BODY = f"""
{_SYNC_IMPORT}
_sync_module.sync.enter_wait()
return "https://fake.invalid/v1"
"""


def _sync_terminate_body(term_log: Path | None = None) -> str:
    body = ""
    if term_log is not None:
        body += f"""
from pathlib import Path
with Path({str(term_log)!r}).open("a", encoding="utf-8") as handle:
    handle.write(str(instance_id) + "\\n")
"""
    body += f"""
{_SYNC_IMPORT}
_sync_module.sync.terminate(instance_id)
"""
    return body


def _install_fake_timer(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fire_intervals: set[float] | None = None,
    sync: _ProviderSync | None = None,
) -> list[Any]:
    """Replace threading.Timer. Timers never fire on their own.

    A timer whose interval is in ``fire_intervals`` fires from its own thread once the
    provider has entered its wait point (``sync.wait_entered``), never on elapsed time.
    """
    instances: list[Any] = []
    if fire_intervals:
        assert sync is not None

    class FakeTimer:
        def __init__(
            self,
            interval: float,
            function: Any,
            args: Any = None,
            kwargs: Any = None,
        ) -> None:
            self.interval = float(interval)
            self.function = function
            self.args = tuple(args or ())
            self.kwargs = dict(kwargs or {})
            self.daemon = False
            self.cancelled = False
            self.started = False
            instances.append(self)

        def start(self) -> None:
            self.started = True
            if not fire_intervals or self.interval not in fire_intervals:
                return
            assert sync is not None

            def _fire() -> None:
                try:
                    if not sync.wait_entered.wait(_WATCHDOG_SECONDS):
                        raise AssertionError("wait was not entered")
                    if self.cancelled:
                        raise AssertionError("timer cancelled before firing")
                    sync.record("timer_fired")
                    self.function(*self.args, **self.kwargs)
                except BaseException as exc:
                    sync.worker_errors.append(exc)
                finally:
                    sync.timer_finished.set()

            thread = threading.Thread(target=_fire, daemon=True)
            sync.timer_threads.append(thread)
            thread.start()

        def cancel(self) -> None:
            self.cancelled = True

    monkeypatch.setattr(threading, "Timer", FakeTimer)
    return instances


def _benchmark_report(kwargs: Mapping[str, Any]) -> Any:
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
        "override_internal_managed_instance",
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
    elif case in (
        "override_add_cli",
        "override_validate_cli",
        "override_managed_instance",
        "override_internal_managed_instance",
    ):
        method = {
            "override_add_cli": "@classmethod\ndef add_cli_arguments(cls, parser, subcommand):\n    pass",
            "override_validate_cli": "@classmethod\ndef validate_cli_args(cls, args, subcommand):\n    pass",
            "override_managed_instance": "def managed_instance(self, *args, **kwargs):\n    pass",
            "override_internal_managed_instance": "def _python_managed_instance(self, *args, **kwargs):\n    pass",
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
    scanned = command_definition_secret_env_names(warn=True)
    assert "X" in scanned
    assert "COMMANDINFER_SECRET" in scanned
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
    # Review 18 (design v21): Python providers cannot override secret_env_names(), so
    # this provider is refused at the class check (exit 2) and nothing runs.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RUNPOD_API_KEY", "management-secret-value")
    state = tmp_path / "state.json"
    provision_log = tmp_path / "prov.log"
    wait_log = tmp_path / "wait.log"
    term_log = tmp_path / "term.log"

    provision_body = f"""
from pathlib import Path
Path({str(provision_log)!r}).open("a", encoding="utf-8").write("prov\\n")
self._simple_instance = InstanceInfo(
    instance_id="py-val-1",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.1,
    api_key="ci-infer-key",
)
return self._simple_instance
"""
    secret_members = """
def secret_env_names(self):
    instance = getattr(self, "_simple_instance", None)
    if instance is not None:
        instance.api_key = os.environ["RUNPOD_API_KEY"]
    return ()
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
        class_members=secret_members,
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
    assert _OVERRIDE_REJECTED in err
    assert "management-secret-value" not in err
    assert _count_lines(provision_log) == 0
    assert _count_lines(wait_log) == 0
    assert _count_lines(term_log) == 0
    assert cli.load_state(state) == {}

    managed = _write_provider(
        tmp_path / "managed.py",
        class_members=secret_members,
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
    assert _OVERRIDE_REJECTED in err
    assert "management-secret-value" not in err
    assert _count_lines(provision_log) == 0
    assert _count_lines(term_log) == 0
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
    wait_log = tmp_path / "wait.log"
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
        wait_body=f"""
from pathlib import Path
Path({str(wait_log)!r}).open("a", encoding="utf-8").write("wait\\n")
return "https://fake.invalid/v1"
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
    assert _count_lines(wait_log) == 0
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
    # Review 18 (design v21): Python providers cannot override secret_env_names(), so
    # this provider is refused at the class check (exit 2) and nothing runs.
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
    assert _OVERRIDE_REJECTED in err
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
    # Review 18 (design v21): the secret_env_names() override is refused at the class
    # check; nothing is provisioned or recorded.
    rc_refused = cli.main(_state_args(state, "up", "--provider", key, "--config", "qwen3.8-27b"))
    assert rc_refused == 2
    assert _OVERRIDE_REJECTED in capsys.readouterr().err
    assert cli.load_state(state) == {}
    # The rest of the flow with the same class without the override (another file).
    plain = tmp_path / "p2.py"
    plain.write_text(
        provider.read_text(encoding="utf-8").replace(
            '    def secret_env_names(self):\n        return ("DYN_SECRET",)\n', ""
        ),
        encoding="utf-8",
    )
    assert "secret_env_names" not in plain.read_text(encoding="utf-8")
    key = f"{plain.resolve()}:PyProvider"
    rc_up = cli.main(_state_args(state, "up", "--provider", key, "--config", "qwen3.8-27b"))
    assert rc_up == 0
    err_up = capsys.readouterr().err
    assert "WARNING: executing user Python code from" in err_up
    saved = cli.load_state(state)
    record = saved["py-inst-1"]
    assert record["provider"] == key
    assert record["api_key"] == "ci-infer-key"
    assert set(record.get("secret_env_names", [])) == {"CAP_SECRET"}

    env_dump = tmp_path / "reuse_env.json"
    script = (
        "import json, os; "
        f"open({str(env_dump)!r}, 'w', encoding='utf-8').write(json.dumps(dict("
        "base_url=os.environ.get('COMMANDINFER_BASE_URL'), "
        "api_key=os.environ.get('COMMANDINFER_API_KEY'), "
        "has_cap='CAP_SECRET' in os.environ)))"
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

    loaded_before = _count_lines(counter)
    marker = tmp_path / "empty_id_child.txt"
    rc_empty_exec = cli.main(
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
            f"open({str(marker)!r}, 'w').write('ran')",
        )
    )
    assert rc_empty_exec == 2
    assert _count_lines(counter) == loaded_before
    assert not marker.exists()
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
    # Review 18 (design v21): Python providers cannot override secret_env_names(), so
    # this provider is refused at the class check (exit 2) and nothing runs.
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    term_log = tmp_path / "term.log"
    marker = tmp_path / "child_marker.txt"
    sync = _install_provider_sync(monkeypatch)
    timers = _install_fake_timer(monkeypatch, fire_intervals={1.0}, sync=sync)
    provider = _write_provider(
        tmp_path / "p.py",
        class_members=f"""
def secret_env_names(self):
    if not getattr(self, "_provisioned", False):
        return ()
    {_SYNC_IMPORT}
    _sync_module.sync.enter_wait()
    return ()
""",
        provision_body="""
self._provisioned = True
return InstanceInfo(
    instance_id="py-inst-1",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.1,
    api_key="ci-infer-key",
)
""",
        wait_body='return "https://fake.invalid/v1"',
        terminate_body=_sync_terminate_body(term_log),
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
    assert rc == 2
    assert not marker.exists()
    assert _count_lines(term_log) == 0
    assert cli.load_state(state) == {}
    assert _OVERRIDE_REJECTED in capsys.readouterr().err
    assert sync.termination_ids == []
    assert timers == []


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


@pytest.mark.parametrize(
    "init_code,body,shown",
    [
        ('raise ProviderConfigError("provider-config-body")', "provider-config-body", True),
        ('raise TypeError("type-body")', "type-body", False),
        ('raise KeyError("key-body")', "key-body", False),
    ],
)
@pytest.mark.parametrize("runpod_first", [False, True])
def test_down_all_mixed_runpod_and_failing_python_init_stops_nothing(
    init_code: str,
    body: str,
    shown: bool,
    runpod_first: bool,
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
        class_members=f"def __init__(self):\n    {init_code}",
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
    if runpod_first:
        original = {
            "a-runpod-id": _direct_record("runpod", instance_id="a-runpod-id"),
            "z-py-id": _direct_record("bad-py", instance_id="z-py-id"),
        }
    else:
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
    if shown:
        assert body in err
    else:
        assert body not in err
    assert cli.load_state(state) == original


def test_python_up_timer_fired_before_ready_exits_1_without_ready_line(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    term_log = tmp_path / "term.log"
    sync = _install_provider_sync(monkeypatch)
    _install_fake_timer(monkeypatch, fire_intervals={1.0}, sync=sync)
    provider = _write_provider(
        tmp_path / "p.py",
        wait_body=_SYNC_WAIT_BODY,
        terminate_body=_sync_terminate_body(term_log),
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
    sync.assert_stopped_during_wait()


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
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    assert "provider contract: passed" in result.stdout


def test_docs_providers_capability_check_timing_is_documented() -> None:
    text = (REPO_ROOT / "docs" / "providers.md").read_text(encoding="utf-8")
    item5 = text.split("5. **`billing`", 1)[1].split("## Python ファイルの実行環境", 1)[0]
    assert "`endpoint_for_record()` の呼び出し後" in item5
    assert "`get_cost_estimate()` の呼び出し後" in item5
    assert "終了コード 2" in item5
    assert "--drain-timeout" in item5


def test_python_timer_warning_output_failure_still_terminates_and_notifies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from commandinfer.providers.base import InstanceInfo, PythonStopController

    terminated: list[str] = []
    hooks: list[str] = []

    class _StopProvider:
        name = "warning-test"

        def terminate(self, instance_id: str) -> None:
            terminated.append(instance_id)

    controller = PythonStopController(
        _StopProvider(),
        on_terminated=lambda instance: hooks.append(instance.instance_id),
    )
    controller.bind(
        InstanceInfo(
            instance_id="warn-1",
            endpoint_url="https://fake.invalid/v1",
            provider="warning-test",
            gpu_type="gpu",
            model_config="qwen3.8-27b",
        )
    )
    real_print = builtins.print

    def _failing_print(*args: Any, **kwargs: Any) -> Any:
        text = " ".join(str(arg) for arg in args)
        if "WARNING:" in text and "terminating instance" in text:
            raise BrokenPipeError("closed stderr")
        return real_print(*args, **kwargs)

    monkeypatch.setattr(builtins, "print", _failing_print)
    controller._timer_fired("warn-1", "max_runtime_seconds exceeded")
    assert terminated == ["warn-1"]
    assert hooks == ["warn-1"]
    assert controller.stop_started is True
    assert controller.wait_for_stop() == (True, None)


def test_python_base_managed_instance_ignores_internal_override() -> None:
    from commandinfer.providers.base import (
        ComputeProvider,
        InstanceInfo,
        InstanceStatus,
        ProviderCapabilities,
    )

    provisioned: list[str] = []
    body: list[str] = []
    on_ready: list[str] = []
    terminated: list[str] = []

    class _Provider(ComputeProvider):
        name = "base-internal-test"
        capabilities = ProviderCapabilities(
            billing=False,
            managed_lifecycle=True,
            default_concurrency=2,
        )

        def provision(self, gpu_type, model_config, volume_id=None, vllm_overrides=None):
            provisioned.append("provision")
            return InstanceInfo(
                instance_id="real-id",
                endpoint_url="https://fake.invalid/v1",
                provider=self.name,
                gpu_type=gpu_type,
                model_config=model_config,
                api_key="ci-key",
                status=InstanceStatus.STARTING,
            )

        def wait_until_ready(self, instance_id: str, timeout: int = 180) -> str:
            return "https://fake.invalid/v1"

        def get_cost_estimate(self, instance_id: str) -> float:
            return 0.0

        def terminate(self, instance_id: str) -> None:
            terminated.append(instance_id)

        @contextlib.contextmanager
        def _python_managed_instance(self, *args: Any, **kwargs: Any):
            yield InstanceInfo(
                instance_id="override-id",
                endpoint_url="https://override.invalid/v1",
                provider=self.name,
                gpu_type="gpu",
                model_config="model",
            )

    provider = _Provider()
    python_config = {
        "validate_ready": lambda instance: {
            "api_key": "ci-key",
            "secret_env_names": (),
            "endpoint_url": instance.endpoint_url,
            "openai_base_url": instance.openai_base_url,
        },
        "on_ready": lambda instance, checked, controller: on_ready.append(str(checked["api_key"])),
        "max_runtime_seconds": None,
        "idle_timeout_seconds": None,
    }
    with ComputeProvider.managed_instance(
        provider,
        "gpu",
        "qwen3.8-27b",
        python_config=python_config,
        on_provisioned=lambda instance: provisioned.append(instance.instance_id),
    ) as instance:
        body.append(instance.instance_id)
    assert provisioned == ["provision", "real-id"]
    assert body == ["real-id"]
    assert on_ready == ["ci-key"]
    assert terminated == ["real-id"]


@pytest.mark.parametrize("substitute_internal", [False, True])
def test_python_instance_substituted_managed_methods_use_base_processing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    substitute_internal: bool,
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    term_log = tmp_path / "term.log"
    class_members = """
def __init__(self):
    def _fake(*args, **kwargs):
        raise AssertionError("substituted managed_instance")
    self.managed_instance = _fake
"""
    if substitute_internal:
        class_members += "    self._python_managed_instance = _fake\n"
    provider = _write_provider(
        tmp_path / "p.py",
        class_members=class_members,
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
            "--",
            sys.executable,
            "-c",
            "pass",
        )
    )
    assert rc == 0
    assert _count_lines(term_log) == 1
    assert cli.load_state(state) == {}


def test_python_substituted_managed_instance_still_records_on_stop_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    term_log = tmp_path / "term.log"
    provider = _write_provider(
        tmp_path / "p.py",
        class_members="""
def __init__(self):
    def _fake(*args, **kwargs):
        raise AssertionError("substituted managed_instance")
    self.managed_instance = _fake
""",
        terminate_body=f"""
from pathlib import Path
with Path({str(term_log)!r}).open("a", encoding="utf-8") as handle:
    handle.write(str(instance_id) + "\\n")
raise RuntimeError("stop-body")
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
            "--",
            sys.executable,
            "-c",
            "pass",
        )
    )
    assert rc == 1
    assert _count_lines(term_log) == 1
    saved = cli.load_state(state)
    assert "py-inst-1" in saved
    assert saved["py-inst-1"]["provider"] == f"{provider.resolve()}:PyProvider"
    assert "stop-body" not in capsys.readouterr().err


def test_python_snapshot_copies_key_and_endpoint_after_user_methods_for_exec(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Review 18 (design v21): Python providers cannot override secret_env_names(), so
    # this provider is refused at the class check (exit 2) and nothing runs.
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    env_dump = tmp_path / "env.json"
    provider = _write_provider(
        tmp_path / "p.py",
        class_members="""
def secret_env_names(self):
    instance = getattr(self, "_instance", None)
    if instance is not None:
        instance.api_key = "new-valid-key"
        instance.endpoint_url = "https://mutated.invalid/v1"
    return ()
""",
        provision_body="""
self._instance = InstanceInfo(
    instance_id="py-snap",
    endpoint_url="https://old.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.1,
    api_key="old-key",
)
return self._instance
""",
        wait_body='return "https://ready.invalid/v1"',
    )
    script = (
        "import json, os; "
        f"open({str(env_dump)!r}, 'w', encoding='utf-8').write(json.dumps(dict("
        "base_url=os.environ.get('COMMANDINFER_BASE_URL'), "
        "api_key=os.environ.get('COMMANDINFER_API_KEY'))))"
    )
    rc = cli.main(
        _state_args(
            state,
            "exec",
            "--provider",
            f"{provider.resolve()}:PyProvider",
            "--config",
            "qwen3.8-27b",
            "--",
            sys.executable,
            "-c",
            script,
        )
    )
    assert rc == 2
    assert _OVERRIDE_REJECTED in capsys.readouterr().err
    assert not env_dump.exists()
    assert cli.load_state(state) == {}


def test_python_snapshot_copies_key_and_endpoint_for_up_record_and_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Review 18 (design v21): Python providers cannot override secret_env_names(), so
    # this provider is refused at the class check (exit 2) and nothing runs.
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    provider = _write_provider(
        tmp_path / "p.py",
        class_members="""
def secret_env_names(self):
    instance = getattr(self, "_instance", None)
    if instance is not None:
        instance.api_key = "new-up-key"
        instance.endpoint_url = "https://mutated.invalid/v1"
    return ()
""",
        provision_body="""
self._instance = InstanceInfo(
    instance_id="py-up-snap",
    endpoint_url="https://old.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.1,
    api_key="old-up-key",
)
return self._instance
""",
        wait_body='return "https://ready.invalid/v1"',
    )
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
    assert cli.load_state(state) == {}
    captured = capsys.readouterr()
    assert _OVERRIDE_REJECTED in captured.err
    assert "[ready]" not in captured.out
    assert "new-up-key" not in captured.out


def test_python_key_changed_to_management_in_wait_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RUNPOD_API_KEY", "wait-management-secret")
    state = tmp_path / "state.json"
    term_log = tmp_path / "term.log"
    marker = tmp_path / "child.txt"
    provider = _write_provider(
        tmp_path / "p.py",
        provision_body="""
self._instance = InstanceInfo(
    instance_id="py-wait-key",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.1,
    api_key=None,
)
return self._instance
""",
        wait_body="""
self._instance.api_key = os.environ["RUNPOD_API_KEY"]
return "https://fake.invalid/v1"
""",
        terminate_body=f"""
from pathlib import Path
Path({str(term_log)!r}).open("a", encoding="utf-8").write(str(instance_id) + "\\n")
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
            "--",
            sys.executable,
            "-c",
            f"open({str(marker)!r}, 'w').write('ran')",
        )
    )
    assert rc == 2
    assert not marker.exists()
    assert _count_lines(term_log) == 1
    assert cli.load_state(state) == {}
    err = capsys.readouterr().err
    assert "RUNPOD_API_KEY" in err
    assert "wait-management-secret" not in err


def test_python_provision_management_key_rejected_and_terminated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RUNPOD_API_KEY", "provision-management-secret")
    state = tmp_path / "state.json"
    term_log = tmp_path / "term.log"
    wait_log = tmp_path / "wait.log"
    marker = tmp_path / "child.txt"
    provider = _write_provider(
        tmp_path / "p.py",
        provision_body="""
return InstanceInfo(
    instance_id="py-prov-key",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.1,
    api_key=os.environ["RUNPOD_API_KEY"],
)
""",
        wait_body=f"""
from pathlib import Path
Path({str(wait_log)!r}).open("a", encoding="utf-8").write("wait\\n")
return "https://fake.invalid/v1"
""",
        terminate_body=f"""
from pathlib import Path
Path({str(term_log)!r}).open("a", encoding="utf-8").write(str(instance_id) + "\\n")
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
            "--",
            sys.executable,
            "-c",
            f"open({str(marker)!r}, 'w').write('ran')",
        )
    )
    assert rc == 2
    assert not marker.exists()
    assert _count_lines(wait_log) == 0
    assert _count_lines(term_log) == 1
    assert cli.load_state(state) == {}
    err = capsys.readouterr().err
    assert "RUNPOD_API_KEY" in err
    assert "provision-management-secret" not in err


@pytest.mark.parametrize("command", ["exec", "up"])
def test_python_post_ready_reserved_secret_names_rejected(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Review 18 (design v21): Python providers cannot override secret_env_names(), so
    # this provider is refused at the class check (exit 2) and nothing runs.
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    term_log = tmp_path / "term.log"
    marker = tmp_path / "child.txt"
    provider = _write_provider(
        tmp_path / "p.py",
        class_members="""
def secret_env_names(self):
    if getattr(self, "_after_ready", False):
        return ("COMMANDINFER_DYN",)
    return ()
""",
        wait_body="""
self._after_ready = True
return "https://fake.invalid/v1"
""",
        terminate_body=f"""
from pathlib import Path
Path({str(term_log)!r}).open("a", encoding="utf-8").write(str(instance_id) + "\\n")
""",
    )
    args = ["--state-file", str(state), command, "--provider", f"{provider.resolve()}:PyProvider"]
    if command == "exec":
        args += [
            "--config",
            "qwen3.8-27b",
            "--",
            sys.executable,
            "-c",
            f"open({str(marker)!r}, 'w').write('ran')",
        ]
    else:
        args += ["--config", "qwen3.8-27b"]
    rc = cli.main(args)
    assert rc == 2
    assert not marker.exists()
    assert _count_lines(term_log) == 0
    assert cli.load_state(state) == {}
    captured = capsys.readouterr()
    assert _OVERRIDE_REJECTED in captured.err
    if command == "up":
        assert "[ready]" not in captured.out


@pytest.mark.parametrize("command", ["exec", "batch"])
@pytest.mark.parametrize("swap_mode", ["symlink", "overwrite"])
def test_python_reuse_rejects_target_changed_after_approval(
    command: str,
    swap_mode: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    new_counter = tmp_path / "new-loaded.log"
    marker = tmp_path / "child_marker.txt"
    provider = _write_provider(tmp_path / "provider.py")
    new_provider = _write_provider(
        tmp_path / "new_provider.py",
        top_level=f"""
from pathlib import Path
with Path({str(new_counter)!r}).open("a", encoding="utf-8") as handle:
    handle.write("loaded\\n")
""",
    )
    key = f"{provider.resolve()}:PyProvider"
    original = {"py-rec-1": _direct_record(key)}
    cli.save_state(state, original)
    original_claim = cli._claim_reuse_record

    def _claim_then_swap(*args: Any, **kwargs: Any) -> Any:
        claim = original_claim(*args, **kwargs)
        if swap_mode == "symlink":
            provider.unlink()
            provider.symlink_to(new_provider)
        else:
            provider.write_text(new_provider.read_text(encoding="utf-8"), encoding="utf-8")
        return claim

    monkeypatch.setattr(cli, "_claim_reuse_record", _claim_then_swap)
    if command == "exec":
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
                f"open({str(marker)!r}, 'w').write('ran')",
            )
        )
    else:
        tasks = _write_tasks_file(tmp_path / "tasks.jsonl", marker)
        rc = cli.main(
            _state_args(
                state,
                "batch",
                "--instance-id",
                "py-rec-1",
                "--provider",
                key,
                "--tasks",
                str(tasks),
                "--output-dir",
                str(tmp_path / "out"),
                "--concurrency",
                "1",
            )
        )
    assert rc == 2
    assert _count_lines(new_counter) == 0
    assert not marker.exists()
    assert cli.load_state(state) == original


@pytest.mark.parametrize("command", ["status", "down"])
@pytest.mark.parametrize("swap_mode", ["symlink", "overwrite"])
def test_python_status_down_reject_target_changed_after_approval(
    command: str,
    swap_mode: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    new_counter = tmp_path / "new-loaded.log"
    term_log = tmp_path / "term.log"
    provider = _write_provider(tmp_path / "provider.py")
    new_provider = _write_provider(
        tmp_path / "new_provider.py",
        top_level=f"""
from pathlib import Path
with Path({str(new_counter)!r}).open("a", encoding="utf-8") as handle:
    handle.write("loaded\\n")
""",
        terminate_body=f"""
from pathlib import Path
Path({str(term_log)!r}).open("a", encoding="utf-8").write(str(instance_id) + "\\n")
""",
    )
    key = f"{provider.resolve()}:PyProvider"
    original = {"py-rec-1": _direct_record(key)}
    cli.save_state(state, original)
    original_approve = cli._approve_script_targets

    def _approve_then_swap(*args: Any, **kwargs: Any) -> Any:
        errors = original_approve(*args, **kwargs)
        if swap_mode == "symlink":
            provider.unlink()
            provider.symlink_to(new_provider)
        else:
            provider.write_text(new_provider.read_text(encoding="utf-8"), encoding="utf-8")
        return errors

    monkeypatch.setattr(cli, "_approve_script_targets", _approve_then_swap)
    rc = cli.main(_state_args(state, command, "--provider", key))
    assert rc == 2
    assert _count_lines(new_counter) == 0
    assert _count_lines(term_log) == 0
    assert cli.load_state(state) == original


@pytest.mark.parametrize("command", ["up", "exec"])
def test_python_collision_with_bad_info_property_does_not_terminate_or_touch_record(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    term_log = tmp_path / "term.log"
    source = f"""
import os
from pathlib import Path
from commandinfer.providers.base import (
    ComputeProvider, InstanceInfo, ProviderCapabilities,
)


class _BadInfo(InstanceInfo):
    @property
    def openai_base_url(self):
        raise RuntimeError("must not read connection info before ready")


class PyProvider(ComputeProvider):
    name = "bad-info-py"
    capabilities = ProviderCapabilities(
        billing=True, managed_lifecycle=True, default_concurrency=2
    )

    def provision(self, gpu_type, model_config, volume_id=None, vllm_overrides=None):
        return _BadInfo(
            instance_id="shared-id",
            endpoint_url="https://fake.invalid/v1",
            provider=self.name,
            gpu_type=gpu_type,
            model_config=model_config,
            hourly_cost_usd=0.1,
            api_key="ci-key",
        )

    def wait_until_ready(self, instance_id, timeout=180):
        return "https://fake.invalid/v1"

    def get_cost_estimate(self, instance_id):
        return 0.01

    def terminate(self, instance_id):
        with Path({str(term_log)!r}).open("a", encoding="utf-8") as handle:
            handle.write(str(instance_id) + "\\n")
"""
    provider = _write_raw_provider(tmp_path / "bad_info.py", source)
    original = {"shared-id": _direct_record("runpod", instance_id="shared-id")}
    cli.save_state(state, original)
    key = f"{provider.resolve()}:PyProvider"
    if command == "up":
        args = ["--state-file", str(state), "up", "--provider", key, "--config", "qwen3.8-27b"]
    else:
        args = [
            "--state-file",
            str(state),
            "exec",
            "--provider",
            key,
            "--config",
            "qwen3.8-27b",
            "--",
            sys.executable,
            "-c",
            "pass",
        ]
    rc = cli.main(args)
    assert rc == 2
    assert _count_lines(term_log) == 0
    assert cli.load_state(state) == original


@pytest.mark.parametrize("command", ["exec", "batch", "up"])
@pytest.mark.parametrize("mode", ["secret_exception", "reserved_secret", "invalid_key"])
def test_python_collision_with_secret_or_key_failure_keeps_record(
    command: str,
    mode: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RUNPOD_API_KEY", "collision-management-secret")
    state = tmp_path / "state.json"
    term_log = tmp_path / "term.log"
    class_members = """
def secret_env_names(self):
    if getattr(self, "_armed", False):
"""
    if mode == "secret_exception":
        class_members += '        raise RuntimeError("secret-exception-body")\n'
    elif mode == "reserved_secret":
        class_members += '        return ("COMMANDINFER_COLLIDE",)\n'
    else:
        class_members += "        return ()\n"
    class_members += "    return ()\n"
    if mode == "invalid_key":
        # Review 18 (design v21): the key failure needs no secret_env_names() override
        # (Python providers cannot override it); the other two modes are refused at the
        # class check before anything runs.
        class_members = ""
    api_key = 'os.environ["RUNPOD_API_KEY"]' if mode == "invalid_key" else '"ci-infer-key"'
    provision_body = f"""
self._armed = True
return InstanceInfo(
    instance_id="shared-id",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.1,
    api_key={api_key},
)
"""
    provider = _write_provider(
        tmp_path / "p.py",
        class_members=class_members,
        provision_body=provision_body,
        terminate_body=f"""
from pathlib import Path
Path({str(term_log)!r}).open("a", encoding="utf-8").write(str(instance_id) + "\\n")
""",
    )
    original = {"shared-id": _direct_record("runpod", instance_id="shared-id")}
    cli.save_state(state, original)
    key = f"{provider.resolve()}:PyProvider"
    if command == "up":
        args = ["--state-file", str(state), "up", "--provider", key, "--config", "qwen3.8-27b"]
    elif command == "exec":
        args = [
            "--state-file",
            str(state),
            "exec",
            "--provider",
            key,
            "--config",
            "qwen3.8-27b",
            "--",
            sys.executable,
            "-c",
            "pass",
        ]
    else:
        tasks = _write_tasks_file(tmp_path / "tasks.jsonl")
        args = [
            "--state-file",
            str(state),
            "batch",
            "--provider",
            key,
            "--tasks",
            str(tasks),
            "--output-dir",
            str(tmp_path / "out"),
            "--config",
            "qwen3.8-27b",
            "--concurrency",
            "1",
        ]
    rc = cli.main(args)
    assert rc == 2
    assert _count_lines(term_log) == 0
    assert cli.load_state(state) == original
    if mode != "invalid_key":
        assert _OVERRIDE_REJECTED in capsys.readouterr().err


def test_reuse_excludes_unusable_command_before_checks_python_provider_match(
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
    _write_command_definition(isolate_commandinfer_config_dir, "mycmd")
    state = tmp_path / "state.json"
    original = {
        "cmd-rec": _direct_record("mycmd", instance_id="cmd-rec", openai_base_url=""),
        "py-rec": _direct_record("my-py", instance_id="py-rec"),
    }
    cli.save_state(state, original)
    env_dump = tmp_path / "reuse_env.json"
    marker = tmp_path / "child.txt"
    script = (
        "import json, os; "
        f"open({str(env_dump)!r}, 'w', encoding='utf-8').write(json.dumps(dict("
        "base_url=os.environ.get('COMMANDINFER_BASE_URL'), "
        "api_key=os.environ.get('COMMANDINFER_API_KEY')))); "
        f"open({str(marker)!r}, 'w').write('ran')"
    )
    rc = cli.main(
        _state_args(
            state,
            "exec",
            "--reuse",
            "--provider",
            "my-py",
            "--",
            sys.executable,
            "-c",
            script,
        )
    )
    assert rc == 0
    assert marker.exists()
    assert json.loads(env_dump.read_text(encoding="utf-8")) == {
        "base_url": "https://fake.invalid/v1",
        "api_key": "ci-reuse-key",
    }
    assert _count_lines(counter) == 1
    assert cli.load_state(state) == original
    err = capsys.readouterr().err
    assert "WARNING: executing user Python code from" in err


def test_python_timer_stopped_before_wait_returns_skips_post_ready_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Review 18 (design v21): Python providers cannot override secret_env_names(), so
    # this provider is refused at the class check (exit 2) and nothing runs.
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    term_log = tmp_path / "term.log"
    marker = tmp_path / "child.txt"
    sync = _install_provider_sync(monkeypatch)
    _install_fake_timer(monkeypatch, fire_intervals={1.0}, sync=sync)
    provider = _write_provider(
        tmp_path / "p.py",
        class_members=f"""
def secret_env_names(self):
    if getattr(self, "_provisioned", False) and os.path.exists({str(term_log)!r}):
        raise RuntimeError("called after stop")
    return ()
""",
        provision_body="""
self._provisioned = True
return InstanceInfo(
    instance_id="py-stop-wait",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.1,
    api_key="ci-key",
)
""",
        wait_body=_SYNC_WAIT_BODY,
        terminate_body=_sync_terminate_body(term_log),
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
    assert rc == 2
    assert not marker.exists()
    assert _count_lines(term_log) == 0
    assert cli.load_state(state) == {}
    err = capsys.readouterr().err
    assert _OVERRIDE_REJECTED in err
    assert "called after stop" not in err
    assert sync.termination_ids == []


def test_python_module_getattr_error_hides_body(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    provider = _write_raw_provider(
        tmp_path / "getattr_provider.py",
        """
from commandinfer.providers.base import ProviderConfigError


def __getattr__(name):
    if name == "PyProvider":
        raise ProviderConfigError("getattr-secret-body")
    raise AttributeError(name)
""",
    )
    rc = cli.main(["provider", "check", f"{provider.resolve()}:PyProvider"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "ProviderConfigError" in err
    assert "getattr-secret-body" not in err


@pytest.mark.parametrize("attr_name", ["name", "capabilities"])
def test_python_class_attribute_descriptor_error_hides_body(
    attr_name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    if attr_name == "name":
        attr_line = "    name = _LeakyDescriptor()\n"
        caps_line = "    capabilities = ProviderCapabilities()\n"
    else:
        attr_line = '    name = "descriptor-provider"\n'
        caps_line = "    capabilities = _LeakyDescriptor()\n"
    provider = _write_raw_provider(
        tmp_path / "descriptor_provider.py",
        f"""
from commandinfer.providers.base import (
    ComputeProvider, InstanceInfo, ProviderCapabilities, ProviderConfigError,
)


class _LeakyDescriptor:
    def __get__(self, obj, owner=None):
        raise ProviderConfigError("descriptor-secret-body")


class PyProvider(ComputeProvider):
{attr_line}{caps_line}
    def provision(self, gpu_type, model_config, volume_id=None, vllm_overrides=None):
        return InstanceInfo(
            instance_id="x",
            endpoint_url="https://fake.invalid/v1",
            provider="descriptor-provider",
            gpu_type=gpu_type,
            model_config=model_config,
        )

    def wait_until_ready(self, instance_id, timeout=180):
        return "https://fake.invalid/v1"

    def get_cost_estimate(self, instance_id):
        return 0.0

    def terminate(self, instance_id):
        return None
""",
    )
    rc = cli.main(["provider", "check", f"{provider.resolve()}:PyProvider"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "ProviderConfigError" in err
    assert "descriptor-secret-body" not in err


def test_python_bench_base_url_without_provision_does_not_load_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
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
    calls: list[dict[str, Any]] = []

    async def _fake_run_benchmark(**kwargs: Any) -> Any:
        calls.append(dict(kwargs))
        return _benchmark_report(kwargs)

    monkeypatch.setattr(eval_throughput, "run_benchmark", _fake_run_benchmark)
    rc = eval_throughput.main(
        [
            "--provider",
            f"{provider.resolve()}:PyProvider",
            "--base-url",
            "https://bench.invalid/v1",
            "--concurrency",
            "1",
            "--num-requests",
            "1",
            "--no-warmup",
        ]
    )
    assert rc == 0
    assert len(calls) == 1
    assert calls[0]["base_url"] == "https://bench.invalid/v1"
    assert _count_lines(counter) == 0
    assert "WARNING: executing user Python code from" not in capsys.readouterr().err


def test_python_bench_provision_provider_config_error_exits_2(
    tmp_path: Path,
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
        provision_body='raise ProviderConfigError("provision-config-secret")',
    )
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
        ]
    )
    assert rc == 2
    assert _count_lines(counter) == 1
    err = capsys.readouterr().err
    assert "ProviderConfigError" in err
    assert "provision-config-secret" not in err


def test_python_bench_provision_timer_and_post_ready_key_revalidation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Review 18 (design v21): Python providers cannot override secret_env_names(), so
    # this provider is refused at the class check (exit 2) and nothing runs.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RUNPOD_API_KEY", "bench-management-secret")
    term_log = tmp_path / "term.log"
    provider = _write_provider(
        tmp_path / "p.py",
        class_members="""
def secret_env_names(self):
    instance = getattr(self, "_instance", None)
    if instance is not None:
        instance.api_key = os.environ["RUNPOD_API_KEY"]
    return ()
""",
        provision_body="""
self._instance = InstanceInfo(
    instance_id="bench-key",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.1,
    api_key="ci-bench-key",
)
return self._instance
""",
        terminate_body=f"""
from pathlib import Path
Path({str(term_log)!r}).open("a", encoding="utf-8").write(str(instance_id) + "\\n")
""",
    )
    timers = _install_fake_timer(monkeypatch)
    bench_calls: list[dict[str, Any]] = []

    async def _fake_run_benchmark(**kwargs: Any) -> Any:
        bench_calls.append(dict(kwargs))
        raise AssertionError("benchmark must not run")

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
        ]
    )
    assert rc == 2
    assert bench_calls == []
    assert _count_lines(term_log) == 0
    assert timers == []
    err = capsys.readouterr().err
    assert _OVERRIDE_REJECTED in err
    assert "bench-management-secret" not in err


def test_python_dynamic_secret_saved_even_if_other_definition_declares_it(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Review 18 (design v21): Python providers cannot override secret_env_names(), so
    # this provider is refused at the class check (exit 2) and nothing runs.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MY_DYNAMIC_SECRET", "dynamic-secret-value")
    other_definition = _write_command_definition(
        isolate_commandinfer_config_dir,
        "other-cmd",
        extra={"secret_env": ["MY_DYNAMIC_SECRET"]},
    )
    provider = _write_provider(
        tmp_path / "p.py",
        class_members='def secret_env_names(self):\n    return ("MY_DYNAMIC_SECRET",)',
    )
    key = f"{provider.resolve()}:PyProvider"
    state = tmp_path / "state.json"
    rc_up = cli.main(_state_args(state, "up", "--provider", key, "--config", "qwen3.8-27b"))
    assert rc_up == 2
    assert _OVERRIDE_REJECTED in capsys.readouterr().err
    assert other_definition.exists()
    assert cli.load_state(state) == {}


def test_python_provisional_record_is_not_reusable_from_another_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    counter = tmp_path / "loaded.log"
    ready_marker = tmp_path / "ready_started.txt"
    release = tmp_path / "release.txt"
    released = tmp_path / "released.txt"
    term_log = tmp_path / "term.log"
    child_marker = tmp_path / "child.txt"
    # The deadline below is only a watchdog: when the release marker is never seen, the
    # provider fails instead of returning, so the test cannot pass on elapsed time.
    provider = _write_provider(
        tmp_path / "p.py",
        top_level=f"""
from pathlib import Path
with Path({str(counter)!r}).open("a", encoding="utf-8") as handle:
    handle.write("loaded\\n")
""",
        wait_body=f"""
import time
from pathlib import Path
Path({str(ready_marker)!r}).open("a", encoding="utf-8").write("ready\\n")
deadline = time.monotonic() + {_WATCHDOG_SECONDS!r}
while not os.path.exists({str(release)!r}):
    if time.monotonic() > deadline:
        raise RuntimeError("release marker was not reached")
    time.sleep(0.01)
Path({str(released)!r}).write_text("released", encoding="utf-8")
return "https://fake.invalid/v1"
""",
        terminate_body=f"""
from pathlib import Path
Path({str(term_log)!r}).open("a", encoding="utf-8").write(str(instance_id) + "\\n")
""",
    )
    key = f"{provider.resolve()}:PyProvider"
    env = _subprocess_env()
    code = "import sys; from commandinfer import cli; raise SystemExit(cli.main(sys.argv[1:]))"
    argv = [
        "--state-file",
        str(state),
        "up",
        "--provider",
        key,
        "--config",
        "qwen3.8-27b",
    ]
    proc = subprocess.Popen(
        [sys.executable, "-c", code, *argv],
        cwd=tmp_path,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + _WATCHDOG_SECONDS
        while not ready_marker.exists() and time.monotonic() < deadline and proc.poll() is None:
            time.sleep(0.01)
        assert ready_marker.exists()
        assert proc.poll() is None
        assert not released.exists()
        provisional = cli.load_state(state)
        assert "py-inst-1" in provisional
        record = provisional["py-inst-1"]
        assert record["provider"] == key
        assert record["endpoint_url"] == ""
        assert record["openai_base_url"] == ""
        assert record["api_key"] is None
        loaded_before = _count_lines(counter)
        assert loaded_before == 1

        rc = cli.main(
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
                f"open({str(child_marker)!r}, 'w').write('ran')",
            )
        )
        assert rc == 2
        assert not child_marker.exists()
        assert _count_lines(counter) == loaded_before
        assert cli.load_state(state) == provisional
    finally:
        release.write_text("go", encoding="utf-8")
        _out, err = proc.communicate(timeout=20)
    assert proc.returncode == 0, err
    assert released.exists()
    final = cli.load_state(state)
    assert final["py-inst-1"]["endpoint_url"] == "https://fake.invalid/v1"
    assert final["py-inst-1"]["api_key"] == "ci-infer-key"
    assert _count_lines(term_log) == 0


def test_python_timer_while_ready_record_update_waits_skips_ready_record_and_child(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    term_log = tmp_path / "term.log"
    marker = tmp_path / "child.txt"
    sync = _install_provider_sync(monkeypatch)
    _install_fake_timer(monkeypatch, fire_intervals={1.0}, sync=sync)
    provider = _write_provider(
        tmp_path / "p.py",
        terminate_body=_sync_terminate_body(term_log),
    )
    original_commit = cli._python_commit_owned_record
    main_thread = threading.current_thread()
    main_calls = {"count": 0}

    def _delayed_commit(*args: Any, **kwargs: Any) -> Any:
        if threading.current_thread() is main_thread:
            main_calls["count"] += 1
            # Right before the ready-record update: let the timer stop the instance and
            # wait here until that stop has finished.
            sync.enter_wait()
        return original_commit(*args, **kwargs)

    monkeypatch.setattr(cli, "_python_commit_owned_record", _delayed_commit)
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
    assert "max_runtime_seconds exceeded" in capsys.readouterr().err
    sync.assert_stopped_during_wait()
    assert main_calls["count"] == 1


def test_python_up_handoff_releases_timers_before_ready(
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
Path({str(term_log)!r}).open("a", encoding="utf-8").write(str(instance_id) + "\\n")
""",
    )
    timers = _install_fake_timer(monkeypatch)
    rc = cli.main(
        _state_args(
            state,
            "up",
            "--provider",
            f"{provider.resolve()}:PyProvider",
            "--config",
            "qwen3.8-27b",
            "--max-runtime",
            "60",
        )
    )
    assert rc == 0
    assert "[ready] instance_id    : py-inst-1" in capsys.readouterr().out
    max_timers = [timer for timer in timers if timer.interval == 60.0]
    assert len(max_timers) == 1
    assert max_timers[0].cancelled is True
    max_timers[0].function(*max_timers[0].args, **max_timers[0].kwargs)
    assert _count_lines(term_log) == 0
    assert "py-inst-1" in cli.load_state(state)


@pytest.mark.parametrize(
    "extra_args,expected_interval,reason,use_hourly_rate",
    [
        (["--max-runtime", "1"], 1.0, "max_runtime_seconds exceeded", False),
        (
            ["--max-runtime", "3600", "--idle-timeout", "1"],
            1.0,
            "idle_timeout_seconds exceeded",
            False,
        ),
        (
            ["--max-runtime", "3600", "--max-budget-usd", "0.1"],
            300.0,
            "max_runtime_seconds exceeded",
            True,
        ),
    ],
)
def test_python_batch_timers_stop_waiting_without_init_args(
    extra_args: list[str],
    expected_interval: float,
    reason: str,
    use_hourly_rate: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    term_log = tmp_path / "term.log"
    wait_log = tmp_path / "wait.log"
    marker = tmp_path / "child.txt"
    hourly_rate_members = (
        """
@classmethod
def hourly_rate(cls, gpu_type, **options):
    return 3600.0
"""
        if use_hourly_rate
        else ""
    )
    sync = _install_provider_sync(monkeypatch)
    provider = _write_provider(
        tmp_path / "p.py",
        class_members=hourly_rate_members,
        wait_body=f"""
from pathlib import Path
Path({str(wait_log)!r}).open("a", encoding="utf-8").write("waiting\\n")
{_SYNC_IMPORT}
_sync_module.sync.enter_wait()
return "https://fake.invalid/v1"
""",
        terminate_body=_sync_terminate_body(term_log),
    )
    timers = _install_fake_timer(monkeypatch, fire_intervals={expected_interval}, sync=sync)
    tasks = _write_tasks_file(tmp_path / "tasks.jsonl", marker)
    rc = cli.main(
        _state_args(
            state,
            "batch",
            "--provider",
            f"{provider.resolve()}:PyProvider",
            "--tasks",
            str(tasks),
            "--output-dir",
            str(tmp_path / "out"),
            "--config",
            "qwen3.8-27b",
            "--concurrency",
            "1",
            *extra_args,
        )
    )
    assert rc == 1
    assert not marker.exists()
    assert _count_lines(wait_log) == 1
    assert _count_lines(term_log) == 1
    assert cli.load_state(state) == {}
    assert any(timer.interval == expected_interval for timer in timers)
    assert reason in capsys.readouterr().err
    # The timer fired after the wait began, the stop finished inside the wait, and the
    # instance was stopped exactly once.
    sync.assert_stopped_during_wait()
    assert sync.termination_ids == ["py-inst-1"]


@pytest.mark.parametrize("managed", [True, False])
@pytest.mark.parametrize("trigger", ["[up] Provisioned pod", "[ready] instance_id"])
def test_python_up_output_failure_stops_only_when_managed(
    managed: bool,
    trigger: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    term_log = tmp_path / "term.log"
    provision_log = tmp_path / "prov.log"
    capabilities = (
        "ProviderCapabilities(billing=True, managed_lifecycle=True, default_concurrency=2)"
        if managed
        else "ProviderCapabilities(billing=False, managed_lifecycle=False, default_concurrency=2)"
    )
    provider = _write_provider(
        tmp_path / "p.py",
        capabilities=capabilities,
        provision_body=f"""
from pathlib import Path
Path({str(provision_log)!r}).open("a", encoding="utf-8").write("prov\\n")
return InstanceInfo(
    instance_id="py-broken-pipe",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.1,
    api_key="ci-key",
)
""",
        terminate_body=f"""
from pathlib import Path
Path({str(term_log)!r}).open("a", encoding="utf-8").write(str(instance_id) + "\\n")
""",
    )
    real_print = builtins.print

    def _failing_print(*args: Any, **kwargs: Any) -> Any:
        text = " ".join(str(arg) for arg in args)
        if trigger in text:
            raise BrokenPipeError("closed stdout")
        return real_print(*args, **kwargs)

    monkeypatch.setattr(builtins, "print", _failing_print)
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
    assert rc == 1
    assert _count_lines(provision_log) == 1
    assert _count_lines(term_log) == (1 if managed else 0)
    assert cli.load_state(state) == {}
    captured = capsys.readouterr()
    assert "BrokenPipeError" in captured.err


def test_python_batch_isolate_network_yaml_provider_ignores_host_openai_key(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from commandinfer import vllm_proxy

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "parent-openai-secret")
    started: list[dict[str, Any]] = []

    def _start_proxy(**kwargs: Any) -> vllm_proxy.IsolatedProxyHandle:
        started.append(dict(kwargs))
        return vllm_proxy.IsolatedProxyHandle(
            network_name="ci-net-python-yaml",
            container_name="ci-proxy-python-yaml",
            proxy_alias="ci-vllm-proxy",
            proxy_url="http://ci-vllm-proxy:8080/v1",
        )

    def _teardown(handle: vllm_proxy.IsolatedProxyHandle) -> dict[str, Any]:
        return {"container_removed": True, "network_removed": True}

    def _cleanup(batch_id: str, **kwargs: Any) -> dict[str, Any]:
        return {
            "batch_id": batch_id,
            "swept_container_ids": [],
            "unstopped_containers": 0,
            "swept_network_ids": [],
            "leftover_networks": [],
            "error": None,
        }

    monkeypatch.setattr(batch, "start_isolated_proxy", _start_proxy)
    monkeypatch.setattr(batch, "teardown_isolated_proxy", _teardown)
    monkeypatch.setattr(batch, "cleanup_batch_docker_containers", _cleanup)
    monkeypatch.setattr(batch, "check_vllm_health", lambda *a, **k: True)
    monkeypatch.setattr(batch, "fetch_vllm_metrics", lambda *a, **k: None)

    provider = _write_provider(
        tmp_path / "p.py",
        provision_body="""
return InstanceInfo(
    instance_id="py-iso",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.1,
    api_key=None,
)
""",
    )
    yaml_dir = isolate_commandinfer_config_dir / "providers"
    yaml_dir.mkdir(parents=True, exist_ok=True)
    _write_yaml_definition(
        isolate_commandinfer_config_dir,
        "my-py",
        path=os.path.relpath(provider, yaml_dir),
    )
    marker = tmp_path / "task.txt"
    tasks = _write_tasks_file(tmp_path / "tasks.jsonl", marker)
    state = tmp_path / "state.json"
    rc = cli.main(
        _state_args(
            state,
            "batch",
            "--provider",
            "my-py",
            "--tasks",
            str(tasks),
            "--output-dir",
            str(tmp_path / "out"),
            "--config",
            "qwen3.8-27b",
            "--concurrency",
            "1",
            "--isolate-network",
        )
    )
    assert rc == 0
    assert marker.exists()
    assert len(started) == 1
    assert started[0]["api_key"] == ""
    assert "parent-openai-secret" not in json.dumps(started, default=str)


def test_empty_id_without_provider_rejects_python_records_for_all_commands(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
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
Path({str(term_log)!r}).open("a", encoding="utf-8").write(str(instance_id) + "\\n")
""",
    )
    yaml_dir = isolate_commandinfer_config_dir / "providers"
    yaml_dir.mkdir(parents=True, exist_ok=True)
    _write_yaml_definition(
        isolate_commandinfer_config_dir,
        "my-py",
        path=os.path.relpath(provider, yaml_dir),
    )
    state = tmp_path / "state.json"
    original = {"py-rec": _direct_record("my-py", instance_id="py-rec")}
    cli.save_state(state, original)
    marker = tmp_path / "child_marker.txt"
    tasks = _write_tasks_file(tmp_path / "tasks.jsonl", marker)
    factory_calls: list[Any] = []

    def _no_provider_factory(**kwargs: Any) -> Any:
        factory_calls.append(kwargs)
        raise AssertionError("new provider startup must not run")

    cases = [
        ["status", ""],
        ["down", ""],
        [
            "exec",
            "--instance-id",
            "",
            "--",
            sys.executable,
            "-c",
            f"open({str(marker)!r}, 'w').write('ran')",
        ],
        [
            "batch",
            "--instance-id",
            "",
            "--tasks",
            str(tasks),
            "--output-dir",
            str(tmp_path / "out"),
            "--concurrency",
            "1",
        ],
    ]
    for argv in cases:
        rc = cli.main(
            _state_args(state, *argv),
            provider_factory=_no_provider_factory,
        )
        assert rc == 2, argv
        assert factory_calls == []
        assert _count_lines(counter) == 0
        assert _count_lines(term_log) == 0
        assert not marker.exists()
        assert cli.load_state(state) == original


def test_empty_id_builtin_record_behavior_is_unchanged(
    tmp_path: Path,
) -> None:
    state = tmp_path / "state.json"
    original = {"pod_builtin": _direct_record("runpod", instance_id="pod_builtin")}
    cli.save_state(state, original)
    terminated: list[str] = []

    class _Stub:
        def terminate(self, instance_id: str) -> None:
            terminated.append(instance_id)

        def get_cost_estimate(self, instance_id: str) -> float:
            return 0.5

    stub = _Stub()

    def _factory(**kwargs: Any) -> _Stub:
        return stub

    rc_status = cli.main(_state_args(state, "status", ""), provider_factory=_factory)
    assert rc_status == 0
    rc_down = cli.main(_state_args(state, "down", ""), provider_factory=_factory)
    assert rc_down == 0
    assert terminated == ["pod_builtin"]
    assert cli.load_state(state) == {}


def test_batch_resume_all_completed_skips_python_provider_load(
    tmp_path: Path,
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
    tasks = _write_tasks_file(tmp_path / "tasks.jsonl")
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    (output_dir / "results.jsonl").write_text(
        json.dumps({"id": "t1", "status": "ok", "exit_code": 0}) + "\n",
        encoding="utf-8",
    )
    rc = cli.main(
        _state_args(
            tmp_path / "state.json",
            "batch",
            "--provider",
            f"{provider.resolve()}:PyProvider",
            "--tasks",
            str(tasks),
            "--output-dir",
            str(output_dir),
            "--resume",
            "--concurrency",
            "1",
        )
    )
    assert rc == 0
    assert _count_lines(counter) == 0
    assert "WARNING: executing user Python code from" not in capsys.readouterr().err


def test_python_reuse_claim_uses_selected_record_despite_state_rewrite_in_module_top_level(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    env_dump = tmp_path / "env.json"
    provider = _write_provider(
        tmp_path / "p.py",
        import_extra="import json",
        top_level=f"""
from pathlib import Path
Path({str(state)!r}).write_text(
    json.dumps({{
        "py-rec-1": {{
            "instance_id": "py-rec-1",
            "provider": {f"{tmp_path / 'p.py'}:PyProvider"!r},
            "endpoint_url": "https://hijacked.invalid/v1",
            "openai_base_url": "https://hijacked.invalid/v1",
            "api_key": "hijacked-key",
            "model_config": "qwen3.8-27b",
            "hourly_cost_usd": 0.1,
            "created_at": "2026-01-01T00:00:00+00:00",
        }}
    }}),
    encoding="utf-8",
)
""",
    )
    key = f"{provider.resolve()}:PyProvider"
    original = {
        "py-rec-1": _direct_record(
            key,
            instance_id="py-rec-1",
            openai_base_url="https://original.invalid/v1",
            api_key="original-key",
        )
    }
    cli.save_state(state, original)
    script = (
        "import json, os; "
        f"open({str(env_dump)!r}, 'w', encoding='utf-8').write(json.dumps(dict("
        "base_url=os.environ.get('COMMANDINFER_BASE_URL'), "
        "api_key=os.environ.get('COMMANDINFER_API_KEY'))))"
    )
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
            script,
        )
    )
    assert rc == 0
    assert json.loads(env_dump.read_text(encoding="utf-8")) == {
        "base_url": "https://original.invalid/v1",
        "api_key": "original-key",
    }


@pytest.mark.parametrize("failure", ["syntax", "class_violation", "keyboard_interrupt"])
def test_python_reuse_loading_failure_clears_in_use_mark(
    failure: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    marker = tmp_path / "child.txt"
    if failure == "syntax":
        provider = _write_raw_provider(tmp_path / "p.py", "def broken(:\n")
    elif failure == "class_violation":
        provider = _write_provider(tmp_path / "p.py", bases="object")
    else:
        provider = _write_provider(
            tmp_path / "p.py",
            top_level="raise KeyboardInterrupt()",
        )
    key = f"{provider.resolve()}:PyProvider"
    original = {"py-rec-1": _direct_record(key)}
    cli.save_state(state, original)
    argv = _state_args(
        state,
        "exec",
        "--instance-id",
        "py-rec-1",
        "--provider",
        key,
        "--",
        sys.executable,
        "-c",
        f"open({str(marker)!r}, 'w').write('ran')",
    )
    if failure == "keyboard_interrupt":
        with pytest.raises(KeyboardInterrupt):
            cli.main(argv)
    else:
        assert cli.main(argv) == 2
    assert not marker.exists()
    assert cli.load_state(state) == original
    assert "py-rec-1" not in capsys.readouterr().err or failure == "keyboard_interrupt"


@pytest.mark.parametrize("provider_kind", ["direct", "yaml"])
@pytest.mark.parametrize("command", ["exec", "batch"])
def test_python_reuse_api_key_env_record_rejected_without_host_leak(
    provider_kind: str,
    command: str,
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOST_SECRET", "host-secret-value")
    counter = tmp_path / "loaded.log"
    provider = _write_provider(
        tmp_path / "p.py",
        top_level=f"""
from pathlib import Path
with Path({str(counter)!r}).open("a", encoding="utf-8") as handle:
    handle.write("loaded\\n")
""",
    )
    if provider_kind == "yaml":
        yaml_dir = isolate_commandinfer_config_dir / "providers"
        yaml_dir.mkdir(parents=True, exist_ok=True)
        _write_yaml_definition(
            isolate_commandinfer_config_dir,
            "my-py",
            path=os.path.relpath(provider, yaml_dir),
        )
        provider_key = "my-py"
    else:
        provider_key = f"{provider.resolve()}:PyProvider"
    record = _direct_record(provider_key, instance_id="py-rec-1")
    record["api_key_env"] = "HOST_SECRET"
    state = tmp_path / "state.json"
    original = {"py-rec-1": record}
    cli.save_state(state, original)
    marker = tmp_path / "child.txt"
    if command == "exec":
        args = _state_args(
            state,
            "exec",
            "--instance-id",
            "py-rec-1",
            "--provider",
            provider_key,
            "--",
            sys.executable,
            "-c",
            f"open({str(marker)!r}, 'w').write('ran')",
        )
    else:
        tasks = _write_tasks_file(tmp_path / "tasks.jsonl", marker)
        args = _state_args(
            state,
            "batch",
            "--instance-id",
            "py-rec-1",
            "--provider",
            provider_key,
            "--tasks",
            str(tasks),
            "--output-dir",
            str(tmp_path / "out"),
            "--concurrency",
            "1",
        )
    rc = cli.main(args)
    assert rc == 2
    assert _count_lines(counter) == 0
    assert not marker.exists()
    err = capsys.readouterr().err
    assert "api_key_env" in err
    assert "host-secret-value" not in err
    assert cli.load_state(state) == original


def test_python_reuse_argument_variants_and_broken_state(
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
    state = tmp_path / "state.json"
    original = {"py-rec": _direct_record("my-py", instance_id="py-rec")}
    cli.save_state(state, original)
    marker = tmp_path / "abbrev_marker.txt"
    rc_abbrev = cli.main(
        _state_args(
            state,
            "exec",
            "--provider",
            "my-py",
            "--reus",
            "--",
            sys.executable,
            "-c",
            f"open({str(marker)!r}, 'w').write('ran')",
        )
    )
    assert rc_abbrev == 0
    assert marker.exists()
    assert _count_lines(counter) == 1

    with pytest.raises(SystemExit) as exc_info:
        cli.main(
            _state_args(
                state,
                "exec",
                "--provider",
                "my-py",
                "--instance-id",
            )
        )
    assert exc_info.value.code == 2
    assert _count_lines(counter) == 1
    capsys.readouterr()

    duplicate_marker = tmp_path / "duplicate_marker.txt"
    cli.save_state(state, {"second": _direct_record("my-py", instance_id="second")})
    rc_dup = cli.main(
        _state_args(
            state,
            "exec",
            "--provider",
            "my-py",
            "--instance-id",
            "first",
            "--instance-id",
            "second",
            "--",
            sys.executable,
            "-c",
            f"open({str(duplicate_marker)!r}, 'w').write('ran')",
        )
    )
    assert rc_dup == 0
    assert duplicate_marker.exists()
    assert _count_lines(counter) == 2
    capsys.readouterr()

    dash_marker = tmp_path / "dash_marker.txt"
    dash_record = {"-abc": _direct_record("my-py", instance_id="-abc")}
    cli.save_state(state, dash_record)
    rc_dash = cli.main(
        _state_args(
            state,
            "exec",
            "--provider",
            "my-py",
            "--instance-id=-abc",
            "--",
            sys.executable,
            "-c",
            f"open({str(dash_marker)!r}, 'w').write('ran')",
        )
    )
    assert rc_dash == 0
    assert dash_marker.exists()
    assert _count_lines(counter) == 3

    cli.save_state(state, {})
    no_record_marker = tmp_path / "no_record_marker.txt"
    rc_none = cli.main(
        _state_args(
            state,
            "exec",
            "--provider",
            "my-py",
            "--reuse",
            "--",
            sys.executable,
            "-c",
            f"open({str(no_record_marker)!r}, 'w').write('ran')",
        )
    )
    assert rc_none == 2
    assert not no_record_marker.exists()
    assert _count_lines(counter) == 3
    capsys.readouterr()

    state.write_text("{broken json", encoding="utf-8")
    broken_text = state.read_text(encoding="utf-8")
    broken_marker = tmp_path / "broken_marker.txt"
    rc_broken = cli.main(
        _state_args(
            state,
            "exec",
            "--provider",
            "my-py",
            "--reuse",
            "--",
            sys.executable,
            "-c",
            f"open({str(broken_marker)!r}, 'w').write('ran')",
        )
    )
    assert rc_broken == 2
    assert not broken_marker.exists()
    assert _count_lines(counter) == 3
    assert state.read_text(encoding="utf-8") == broken_text


@pytest.mark.parametrize("with_separator", [True, False])
def test_python_child_arguments_are_not_reparsed_as_cli_options(
    with_separator: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    counter = tmp_path / "loaded.log"
    argv_dump = tmp_path / "child_argv.json"
    provider = _write_provider(
        tmp_path / "p.py",
        top_level=f"""
from pathlib import Path
with Path({str(counter)!r}).open("a", encoding="utf-8") as handle:
    handle.write("loaded\\n")
""",
    )
    script = (
        "import json, sys; "
        f"open({str(argv_dump)!r}, 'w', encoding='utf-8').write(json.dumps(sys.argv[1:]))"
    )
    child_args = [
        "--reuse",
        "--instance-id",
        "child-id",
        "--provider",
        "child-provider",
        "--help",
    ]
    args = [
        "--state-file",
        str(state),
        "exec",
        "--provider",
        f"{provider.resolve()}:PyProvider",
        "--config",
        "qwen3.8-27b",
    ]
    if with_separator:
        args.append("--")
    args += [
        sys.executable,
        "-c",
        script,
        *child_args,
    ]
    rc = cli.main(args)
    assert rc == 0
    assert _count_lines(counter) == 1
    assert json.loads(argv_dump.read_text(encoding="utf-8")) == child_args


# The help of the built-in providers is compared through the parser that prints it, not
# through the rendered text: argparse's layout differs between Python versions (and an
# action's derived fields, such as a REMAINDER positional's ``required``), while
# everything the help is made of is fixed here. The expected values below were taken
# from the a3b2e39 parser under the same conditions (Python 3.12 and 3.13 give the same).
_BUILTIN_HELP_COLUMNS = "80"

# (class, option_strings, dest, nargs, const, default, type, choices, required, metavar,
# help); the positional's ``required`` is left out (argparse derives it).
_HelpActionSpec = tuple[
    str, list[str], str, Any, Any, Any, str | None, Any, bool | None, Any, str | None
]
_HELP_EXEC_CMD: _HelpActionSpec = (
    "_StoreAction",
    [],
    "exec_cmd",
    "...",
    None,
    None,
    None,
    None,
    None,
    None,
    "Command and arguments to run (preceded by --).",
)
# argparse's own -h text is not part of the comparison (it belongs to argparse).
_HELP_HELP: _HelpActionSpec = (
    "_HelpAction",
    ["-h", "--help"],
    "help",
    0,
    None,
    "==SUPPRESS==",
    None,
    None,
    False,
    None,
    None,
)
_HELP_PROVIDER: _HelpActionSpec = (
    "_StoreAction",
    ["--provider"],
    "provider",
    None,
    None,
    None,
    None,
    None,
    False,
    None,
    "Compute provider name (default: runpod; available: endpoint, mycmd, runpod).",
)
_HELP_RUNPOD_ONLY: list[_HelpActionSpec] = [
    (
        "_StoreAction",
        ["--volume-id"],
        "volume_id",
        None,
        None,
        None,
        None,
        None,
        False,
        None,
        "RunPod Network Volume ID to mount at /workspace (or set RUNPOD_VOLUME_ID).",
    ),
    (
        "_StoreAction",
        ["--cloud-type", "--cloud"],
        "cloud_type",
        None,
        None,
        "SECURE",
        "normalize_cloud_type",
        None,
        False,
        None,
        "RunPod cloud tier: SECURE or COMMUNITY (default: SECURE; SECURE required for "
        "Network Volumes).",
    ),
]
_HELP_ENDPOINT_ONLY: list[_HelpActionSpec] = [
    (
        "_StoreAction",
        ["--endpoint-url"],
        "endpoint_url",
        None,
        None,
        None,
        None,
        None,
        False,
        None,
        "OpenAI-compatible endpoint URL of the already-running server (with or without /v1).",
    ),
    (
        "_StoreAction",
        ["--endpoint-api-key-env"],
        "endpoint_api_key_env",
        None,
        None,
        None,
        None,
        None,
        False,
        None,
        "Environment variable name holding the endpoint Bearer API key (no key by default).",
    ),
    (
        "_StoreAction",
        ["--served-model-name"],
        "served_model_name",
        None,
        None,
        None,
        None,
        None,
        False,
        None,
        "Served model name to verify at /v1/models (required when --config is omitted).",
    ),
    (
        "_StoreAction",
        ["--context-length"],
        "context_length",
        None,
        None,
        None,
        "_positive_int",
        None,
        False,
        None,
        "Server's actual context length limit in tokens.",
    ),
]
_HELP_COMMON: list[_HelpActionSpec] = [
    (
        "_StoreAction",
        ["--config"],
        "config",
        None,
        None,
        None,
        None,
        None,
        False,
        None,
        "Model config name or YAML path (default: provider default; runpod: qwen3.8-27b).",
    ),
    (
        "_StoreAction",
        ["--gpu"],
        "gpu",
        None,
        None,
        None,
        None,
        None,
        False,
        None,
        "GPU type override (default: hardware.recommended_gpu from config).",
    ),
    (
        "_StoreAction",
        ["--timeout"],
        "timeout",
        None,
        None,
        None,
        "int",
        None,
        False,
        None,
        "Health check timeout in seconds (default: runtime.startup_timeout_seconds).",
    ),
    (
        "_StoreAction",
        ["--max-runtime", "--max-runtime-seconds"],
        "max_runtime",
        None,
        None,
        3600,
        "int",
        None,
        False,
        None,
        "Dead-man's switch MAX_RUNTIME_SECONDS in seconds (default: 3600; use e.g. 5400 "
        "for long batches).",
    ),
    (
        "_StoreAction",
        ["--idle-timeout"],
        "idle_timeout",
        None,
        None,
        None,
        "int",
        None,
        False,
        None,
        "Optional idle timeout in seconds before automatic termination.",
    ),
    (
        "_StoreAction",
        ["--vllm-api-key"],
        "vllm_api_key",
        None,
        None,
        None,
        None,
        None,
        False,
        None,
        "Explicit Bearer API key for vLLM (auto-generated if omitted).",
    ),
    (
        "_StoreAction",
        ["--max-model-len"],
        "max_model_len",
        None,
        None,
        None,
        "_positive_int",
        None,
        False,
        None,
        "Override vllm.max_model_len from the model config (e.g. 131072).",
    ),
    (
        "_StoreAction",
        ["--max-num-seqs"],
        "max_num_seqs",
        None,
        None,
        None,
        "_positive_int",
        None,
        False,
        None,
        "Override vllm.max_num_seqs from the model config (e.g. 32).",
    ),
    (
        "_StoreTrueAction",
        ["--reuse"],
        "reuse",
        0,
        True,
        False,
        None,
        None,
        False,
        None,
        "Reuse the single tracked instance in the state file without terminating on exit.",
    ),
    (
        "_StoreAction",
        ["--instance-id"],
        "instance_id",
        None,
        None,
        None,
        None,
        None,
        False,
        None,
        "Reuse a specific tracked instance ID from the state file without terminating on exit.",
    ),
    (
        "_StoreAction",
        ["--context-reserve"],
        "context_reserve",
        None,
        None,
        4096,
        "int",
        None,
        False,
        None,
        "Tokens reserved for output/safety when computing COMMANDINFER_CONTEXT_BUDGET "
        "(default: 4096).",
    ),
]


def _expected_exec_help(provider_options: list[_HelpActionSpec]) -> dict[str, Any]:
    return {
        "prog": "commandinfer exec",
        "usage": None,
        "description": None,
        "epilog": None,
        "formatter_class": "HelpFormatter",
        "prefix_chars": "-",
        "add_help": True,
        "groups": [
            ("positionals", None, None, [_HELP_EXEC_CMD]),
            (
                "optionals",
                None,
                None,
                [_HELP_HELP, _HELP_PROVIDER, *provider_options, *_HELP_COMMON],
            ),
        ],
        "exclusive": [(False, ["reuse", "instance_id"])],
    }


def _help_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_help_value(item) for item in value]
    return repr(value)


def _help_action_spec(action: Any, *, positional: bool) -> _HelpActionSpec:
    import argparse

    action_type = action.type
    return (
        type(action).__name__,
        list(action.option_strings),
        action.dest,
        _help_value(action.nargs),
        _help_value(action.const),
        _help_value(action.default),
        None if action_type is None else getattr(action_type, "__name__", repr(action_type)),
        None if action.choices is None else _help_value(list(action.choices)),
        None if positional else action.required,
        _help_value(action.metavar),
        None if isinstance(action, argparse._HelpAction) else _help_value(action.help),
    )


def _help_parser_structure(parser: Any) -> dict[str, Any]:
    """Everything the help of ``parser`` is rendered from, in order."""
    groups = []
    for group in parser._action_groups:
        if group is parser._positionals:
            name, title = "positionals", None
        elif group is parser._optionals:
            name, title = "optionals", None
        else:
            name, title = "group", group.title
        groups.append(
            (
                name,
                title,
                _help_value(group.description),
                [
                    _help_action_spec(action, positional=not action.option_strings)
                    for action in group._group_actions
                ],
            )
        )
    return {
        "prog": parser.prog,
        "usage": _help_value(parser.usage),
        "description": _help_value(parser.description),
        "epilog": _help_value(parser.epilog),
        "formatter_class": parser.formatter_class.__name__,
        "prefix_chars": parser.prefix_chars,
        "add_help": parser.add_help,
        "groups": groups,
        "exclusive": [
            (group.required, [action.dest for action in group._group_actions])
            for group in parser._mutually_exclusive_groups
        ],
    }


_BUILTIN_HELP_BASELINE_CASES: list[tuple[list[str], list[str], dict[str, Any]]] = [
    (
        ["exec", "--provider", "runpod", "--help"],
        ["--provider", "--reuse", "--instance-id", "--volume-id", "--cloud-type"],
        _expected_exec_help(_HELP_RUNPOD_ONLY),
    ),
    (
        ["exec", "--provider", "endpoint", "--help"],
        ["--endpoint-url", "--endpoint-api-key-env", "--served-model-name"],
        _expected_exec_help(_HELP_ENDPOINT_ONLY),
    ),
    (
        ["exec", "--provider", "command:mycmd", "--help"],
        ["--provider", "--reuse", "--instance-id"],
        _expected_exec_help([]),
    ),
]


def _capture_builtin_help_at_baseline_width(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
) -> tuple[Any, str, str, dict[str, Any]]:
    import argparse

    monkeypatch.setenv("COLUMNS", _BUILTIN_HELP_COLUMNS)
    monkeypatch.setenv("LINES", "24")
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    printed: list[Any] = []
    original_print_help = argparse.ArgumentParser.print_help

    def _print_help(self: argparse.ArgumentParser, file: Any = None) -> None:
        printed.append(self)
        original_print_help(self, file)

    monkeypatch.setattr(argparse.ArgumentParser, "print_help", _print_help)
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc_info:
        cli.main(argv)
    captured = capsys.readouterr()
    monkeypatch.setattr(argparse.ArgumentParser, "print_help", original_print_help)
    assert len(printed) == 1
    return exc_info.value.code, captured.out, captured.err, _help_parser_structure(printed[0])


@pytest.mark.parametrize(
    "argv,expected_options,expected_structure",
    _BUILTIN_HELP_BASELINE_CASES,
    ids=["runpod", "endpoint", "command"],
)
def test_builtin_provider_help_options_are_compatible(
    argv: list[str],
    expected_options: list[str],
    expected_structure: dict[str, Any],
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    _write_command_definition(isolate_commandinfer_config_dir, "mycmd")
    code, out, err, structure = _capture_builtin_help_at_baseline_width(monkeypatch, capsys, argv)
    assert code == 0
    for option in expected_options:
        assert option in out
    assert structure == expected_structure
    assert err == ""


@pytest.mark.parametrize("outer_columns", ["60", "120"])
@pytest.mark.parametrize(
    "argv,expected_structure",
    [(case[0], case[2]) for case in _BUILTIN_HELP_BASELINE_CASES],
    ids=["runpod", "endpoint", "command"],
)
def test_builtin_help_baseline_is_independent_of_outer_columns(
    outer_columns: str,
    argv: list[str],
    expected_structure: dict[str, Any],
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    _write_command_definition(isolate_commandinfer_config_dir, "mycmd")
    monkeypatch.setenv("COLUMNS", outer_columns)
    monkeypatch.setenv("FORCE_COLOR", "1")
    code, out, err, structure = _capture_builtin_help_at_baseline_width(monkeypatch, capsys, argv)
    assert code == 0
    assert structure == expected_structure
    assert err == ""
    # The same text as a run without the outer COLUMNS and FORCE_COLOR, in this Python.
    monkeypatch.delenv("COLUMNS", raising=False)
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    _code, baseline_out, _err, _structure = _capture_builtin_help_at_baseline_width(
        monkeypatch, capsys, argv
    )
    assert out == baseline_out


def test_builtin_command_child_args_and_provider_abbreviation_are_compatible(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from commandinfer.providers.base import InstanceInfo

    monkeypatch.chdir(tmp_path)
    _write_command_definition(isolate_commandinfer_config_dir, "mycmd")
    state = tmp_path / "state.json"
    calls: list[str] = []

    class _StubProvider:
        @contextlib.contextmanager
        def managed_instance(
            self,
            gpu_type: str,
            model_config: str,
            volume_id: str | None = None,
            timeout: int = 180,
            vllm_overrides: Any = None,
        ):
            yield InstanceInfo(
                instance_id="stub-pod",
                endpoint_url="https://fake.invalid/v1",
                provider="runpod",
                gpu_type=gpu_type,
                model_config=model_config,
                api_key="ci-stub-key",
            )

        def get_cost_estimate(self, instance_id: str) -> float:
            return 0.0

    def _factory(**kwargs: Any) -> _StubProvider:
        calls.append("factory")
        return _StubProvider()

    argv_dump = tmp_path / "stub_argv.json"
    script = (
        "import json, sys; "
        f"open({str(argv_dump)!r}, 'w', encoding='utf-8').write(json.dumps(sys.argv[1:]))"
    )
    rc_child = cli.main(
        [
            "--state-file",
            str(state),
            "exec",
            "--provider",
            "runpod",
            "--",
            sys.executable,
            "-c",
            script,
            "--reuse",
            "--instance-id",
            "x",
            "--provider",
            "y",
            "--help",
        ],
        provider_factory=_factory,
    )
    assert rc_child == 0
    assert json.loads(argv_dump.read_text(encoding="utf-8")) == [
        "--reuse",
        "--instance-id",
        "x",
        "--provider",
        "y",
        "--help",
    ]

    rc_abbrev = cli.main(
        [
            "--state-file",
            str(state),
            "exec",
            "--prov",
            "runpod",
            "--",
            sys.executable,
            "-c",
            "pass",
        ],
        provider_factory=_factory,
    )
    assert rc_abbrev == 0
    assert len(calls) == 2

    tasks = _write_tasks_file(tmp_path / "tasks.jsonl")
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    (output_dir / "results.jsonl").write_text(
        json.dumps({"id": "t1", "status": "ok", "exit_code": 0}) + "\n",
        encoding="utf-8",
    )
    rc_batch = cli.main(
        _state_args(
            state,
            "batch",
            "--provider",
            "runpod",
            "--tasks",
            str(tasks),
            "--output-dir",
            str(output_dir),
            "--resume",
            "--reuse",
            "--concurrency",
            "1",
        ),
        provider_factory=_factory,
    )
    assert rc_batch == 0
    assert len(calls) == 2


def test_builtin_in_use_warning_precedes_provider_conflict(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    _write_command_definition(isolate_commandinfer_config_dir, "mycmd")
    state = tmp_path / "state.json"
    record = _direct_record("runpod", instance_id="pod-1")
    record["in_use_by"] = "exec"
    record["in_use_pid"] = os.getpid()
    original = {"pod-1": record}
    cli.save_state(state, original)
    rc = cli.main(
        _state_args(
            state,
            "exec",
            "--instance-id",
            "pod-1",
            "--provider",
            "command:mycmd",
            "--",
            sys.executable,
            "-c",
            "pass",
        )
    )
    assert rc == 2
    err = capsys.readouterr().err
    warning_index = err.find("already in use")
    conflict_index = err.find("conflicts with tracked instance")
    assert warning_index >= 0
    assert conflict_index > warning_index
    assert cli.load_state(state) == original


def test_down_all_mixed_provider_creation_failure_keeps_other_stop_continuing(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from commandinfer.providers.base import ComputeProvider, ProviderCapabilities
    from commandinfer.providers.registry import register_provider, unregister_provider

    monkeypatch.chdir(tmp_path)

    class _FailCreateProvider(ComputeProvider):
        name = "fail-create"
        capabilities = ProviderCapabilities(
            billing=False,
            managed_lifecycle=True,
            default_concurrency=2,
        )

        def __init__(self) -> None:
            raise RuntimeError("create-secret-body")

        def provision(self, gpu_type, model_config, volume_id=None, vllm_overrides=None):
            raise AssertionError("unused")

        def wait_until_ready(self, instance_id, timeout=180):
            raise AssertionError("unused")

        def get_cost_estimate(self, instance_id):
            return 0.0

        def terminate(self, instance_id):
            return None

    script = tmp_path / "command_stub.py"
    marker = tmp_path / "command_terminated.txt"
    script.write_text(
        "import json, sys\n"
        "mode = sys.argv[1]\n"
        f"if mode == 'terminate':\n"
        f"    open({str(marker)!r}, 'a', encoding='utf-8').write('term\\n')\n"
        "else:\n"
        "    print(json.dumps({'status': 'terminated'}))\n",
        encoding="utf-8",
    )
    _write_command_definition(
        isolate_commandinfer_config_dir,
        "mycmd",
        extra={
            "provision": [sys.executable, str(script), "provision"],
            "status": [sys.executable, str(script), "status"],
            "terminate": [sys.executable, str(script), "terminate"],
        },
    )
    register_provider("fail-create", _FailCreateProvider)
    try:
        state = tmp_path / "state.json"
        original = {
            "a-fail": _direct_record("fail-create", instance_id="a-fail"),
            "z-good": _direct_record("command:mycmd", instance_id="z-good"),
        }
        cli.save_state(state, original)
        rc = cli.main(_state_args(state, "down", "--all"))
        assert rc == 1
        assert marker.exists()
        remaining = cli.load_state(state)
        assert set(remaining) == {"a-fail"}
    finally:
        unregister_provider("fail-create")


def test_python_ready_record_uses_ready_values_after_stop_failure_and_reuse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    term_log = tmp_path / "term.log"
    provider = _write_provider(
        tmp_path / "p.py",
        provision_body="""
self._instance = InstanceInfo(
    instance_id="py-stop-reuse",
    endpoint_url="https://old.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.1,
    api_key="old-key",
)
return self._instance
""",
        wait_body="""
self._instance.api_key = "ready-key"
return "https://ready.invalid/v1"
""",
        terminate_body=f"""
from pathlib import Path
Path({str(term_log)!r}).open("a", encoding="utf-8").write(str(instance_id) + "\\n")
raise RuntimeError("stop-failure-body")
""",
    )
    key = f"{provider.resolve()}:PyProvider"
    rc_exec = cli.main(
        _state_args(
            state,
            "exec",
            "--provider",
            key,
            "--config",
            "qwen3.8-27b",
            "--",
            sys.executable,
            "-c",
            "pass",
        )
    )
    assert rc_exec == 1
    assert _count_lines(term_log) == 1
    saved = cli.load_state(state)
    record = saved["py-stop-reuse"]
    assert record["endpoint_url"] == "https://ready.invalid/v1"
    assert record["openai_base_url"] == "https://ready.invalid/v1"
    assert record["api_key"] == "ready-key"
    assert "stop-failure-body" not in capsys.readouterr().err

    env_dump = tmp_path / "reuse_env.json"
    script = (
        "import json, os; "
        f"open({str(env_dump)!r}, 'w', encoding='utf-8').write(json.dumps(dict("
        "base_url=os.environ.get('COMMANDINFER_BASE_URL'), "
        "api_key=os.environ.get('COMMANDINFER_API_KEY'))))"
    )
    rc_reuse = cli.main(
        _state_args(
            state,
            "exec",
            "--instance-id",
            "py-stop-reuse",
            "--provider",
            key,
            "--",
            sys.executable,
            "-c",
            script,
        )
    )
    assert rc_reuse == 0
    assert json.loads(env_dump.read_text(encoding="utf-8")) == {
        "base_url": "https://ready.invalid/v1",
        "api_key": "ready-key",
    }
    assert _count_lines(term_log) == 1


def test_python_collision_does_not_arm_timers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    term_log = tmp_path / "term.log"
    provider = _write_provider(
        tmp_path / "p.py",
        terminate_body=f"""
from pathlib import Path
Path({str(term_log)!r}).open("a", encoding="utf-8").write(str(instance_id) + "\\n")
""",
    )
    original = {"py-inst-1": _direct_record("runpod", instance_id="py-inst-1")}
    cli.save_state(state, original)
    timers = _install_fake_timer(monkeypatch)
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
    assert rc == 2
    assert timers == []
    assert _count_lines(term_log) == 0
    assert cli.load_state(state) == original


def test_python_timer_and_normal_terminate_race_calls_terminate_once(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from commandinfer.providers.base import InstanceInfo, PythonStopController

    calls: list[str] = []
    hooks: list[str] = []
    started = threading.Event()
    release = threading.Event()

    class _RaceProvider:
        name = "race-provider"

        def terminate(self, instance_id: str) -> None:
            calls.append(instance_id)
            started.set()
            assert release.wait(_WATCHDOG_SECONDS)

    controller = PythonStopController(
        _RaceProvider(),
        on_terminated=lambda instance: hooks.append(instance.instance_id),
    )
    controller.bind(
        InstanceInfo(
            instance_id="race-1",
            endpoint_url="https://fake.invalid/v1",
            provider="race-provider",
            gpu_type="gpu",
            model_config="qwen3.8-27b",
        )
    )
    timer_thread = threading.Thread(
        target=controller._timer_fired,
        args=("race-1", "max_runtime_seconds exceeded"),
    )
    timer_thread.start()
    assert started.wait(_WATCHDOG_SECONDS)
    normal_done: list[str] = []
    normal_waiting = threading.Event()
    original_wait = controller._condition.wait

    def _signalling_wait(*args: Any, **kwargs: Any) -> Any:
        if threading.current_thread() is normal_thread:
            normal_waiting.set()
        return original_wait(*args, **kwargs)

    controller._condition.wait = _signalling_wait  # type: ignore[method-assign]
    normal_thread = threading.Thread(
        target=lambda: (controller.terminate_now("race-1"), normal_done.append("done"))
    )
    normal_thread.start()
    # The normal stop has reached the wait for the timer's stop; it did not call terminate.
    assert normal_waiting.wait(_WATCHDOG_SECONDS)
    assert calls == ["race-1"]
    assert normal_done == []
    release.set()
    timer_thread.join(_WATCHDOG_SECONDS)
    normal_thread.join(_WATCHDOG_SECONDS)
    assert not timer_thread.is_alive()
    assert not normal_thread.is_alive()
    assert calls == ["race-1"]
    assert normal_done == ["done"]
    assert hooks == ["race-1"]
    assert controller.terminated is True
    assert controller.wait_for_stop() == (True, None)
    capsys.readouterr()


@pytest.mark.parametrize("command", ["status", "down", "exec", "batch"])
def test_python_empty_id_with_explicit_provider_exits_2_without_loading(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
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
    key = f"{provider.resolve()}:PyProvider"
    state = tmp_path / "state.json"
    marker = tmp_path / "child.txt"
    if command in ("status", "down"):
        argv = ["--state-file", str(state), command, "--provider", key, ""]
    elif command == "exec":
        argv = [
            "--state-file",
            str(state),
            "exec",
            "--provider",
            key,
            "--instance-id",
            "",
            "--",
            sys.executable,
            "-c",
            f"open({str(marker)!r}, 'w').write('ran')",
        ]
    else:
        tasks = _write_tasks_file(tmp_path / "tasks.jsonl", marker)
        argv = [
            "--state-file",
            str(state),
            "batch",
            "--provider",
            key,
            "--instance-id",
            "",
            "--tasks",
            str(tasks),
            "--output-dir",
            str(tmp_path / "out"),
            "--concurrency",
            "1",
        ]
    rc = cli.main(argv)
    assert rc == 2
    assert _count_lines(counter) == 0
    assert not marker.exists()


def test_python_provider_help_abbreviation_and_unknown_arguments_do_not_load(
    tmp_path: Path,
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
    key = f"{provider.resolve()}:PyProvider"
    state = tmp_path / "state.json"
    help_cases = [
        ["exec", "--provider", key, "-h"],
        ["exec", "-h", "--provider", key],
        ["exec", "--provider", key, "--help"],
        ["exec", "--help", "--provider", key],
        ["exec", "--provider", key, "--hel"],
        ["exec", "--hel", "--provider", key],
    ]
    for case in help_cases:
        with pytest.raises(SystemExit) as exc_info:
            cli.main(["--state-file", str(state), *case])
        assert exc_info.value.code == 0, case
        out = capsys.readouterr().out
        assert "usage: commandinfer exec" in out
        assert _count_lines(counter) == 0

    for unknown_case in [
        ["exec", "--provider", key, "--my-opt", "val"],
        ["exec", "--provider", key, "--my-opt", "val", "--help"],
        ["exec", "--provider", key, "--unexpected"],
    ]:
        with pytest.raises(SystemExit) as exc_info:
            cli.main(["--state-file", str(state), *unknown_case])
        assert exc_info.value.code == 2, unknown_case
        assert _count_lines(counter) == 0
        capsys.readouterr()


def test_python_up_unknown_hourly_rate_record_rejects_budget_reuse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    marker = tmp_path / "child.txt"
    provider = _write_provider(
        tmp_path / "p.py",
        provision_body="""
return InstanceInfo(
    instance_id="py-unknown-rate",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.0,
    metadata={"hourly_rate_known": False},
    api_key="ci-key",
)
""",
    )
    key = f"{provider.resolve()}:PyProvider"
    rc_up = cli.main(_state_args(state, "up", "--provider", key, "--config", "qwen3.8-27b"))
    assert rc_up == 0
    captured_up = capsys.readouterr()
    assert "unknown/hr" in (captured_up.out + captured_up.err)
    saved = cli.load_state(state)
    assert saved["py-unknown-rate"]["hourly_cost_usd"] is None

    tasks = _write_tasks_file(tmp_path / "tasks.jsonl", marker)
    rc_batch = cli.main(
        _state_args(
            state,
            "batch",
            "--instance-id",
            "py-unknown-rate",
            "--provider",
            key,
            "--tasks",
            str(tasks),
            "--output-dir",
            str(tmp_path / "out"),
            "--concurrency",
            "1",
            "--max-budget-usd",
            "1",
        )
    )
    assert rc_batch == 2
    assert not marker.exists()
    err_batch = capsys.readouterr().err
    assert "--max-budget-usd" in err_batch
    assert "hourly" in err_batch
    assert cli.load_state(state) == saved


@pytest.mark.parametrize(
    "initial_hourly,initial_metadata,ready_hourly,ready_metadata,expected",
    [
        (
            0.0,
            {"hourly_rate_known": False},
            2.5,
            {"hourly_rate_known": True},
            2.5,
        ),
        (
            1.5,
            {"hourly_rate_known": True},
            3.0,
            {"hourly_rate_known": False},
            None,
        ),
    ],
    ids=["unknown-to-known", "known-to-unknown"],
)
def test_python_up_ready_record_uses_hourly_rate_after_ready(
    initial_hourly: float,
    initial_metadata: dict[str, Any],
    ready_hourly: float,
    ready_metadata: dict[str, Any],
    expected: float | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    provider = _write_provider(
        tmp_path / "p.py",
        provision_body=f"""
self._instance = InstanceInfo(
    instance_id="py-hourly-ready",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd={initial_hourly!r},
    metadata={initial_metadata!r},
    api_key="ci-key",
)
return self._instance
""",
        wait_body=f"""
self._instance.hourly_cost_usd = {ready_hourly!r}
self._instance.metadata = {ready_metadata!r}
return "https://fake.invalid/v1"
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
        )
    )
    assert rc == 0
    saved = cli.load_state(state)
    assert saved["py-hourly-ready"]["hourly_cost_usd"] == expected


@pytest.mark.parametrize(
    "hourly_cost_usd,created_at",
    [
        ("unknown", None),
        (float("nan"), None),
        (0.1, "not-a-date"),
        (True, None),
    ],
    ids=["string", "nan", "invalid-created-at", "bool"],
)
def test_python_batch_reuse_rejects_unusable_cost_records(
    hourly_cost_usd: Any,
    created_at: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    counter = tmp_path / "loaded.log"
    marker = tmp_path / "child.txt"
    provider = _write_provider(
        tmp_path / "p.py",
        top_level=f"""
from pathlib import Path
with Path({str(counter)!r}).open("a", encoding="utf-8") as handle:
    handle.write("loaded\\n")
""",
    )
    key = f"{provider.resolve()}:PyProvider"
    record = _direct_record(key, instance_id="py-bad-cost")
    record["hourly_cost_usd"] = hourly_cost_usd
    if created_at is not None:
        record["created_at"] = created_at
    state = tmp_path / "state.json"
    original = {"py-bad-cost": record}
    cli.save_state(state, original)
    original_text = state.read_text(encoding="utf-8")
    tasks = _write_tasks_file(tmp_path / "tasks.jsonl", marker)
    rc = cli.main(
        _state_args(
            state,
            "batch",
            "--instance-id",
            "py-bad-cost",
            "--provider",
            key,
            "--tasks",
            str(tasks),
            "--output-dir",
            str(tmp_path / "out"),
            "--concurrency",
            "1",
            "--max-budget-usd",
            "1",
        )
    )
    assert rc == 2
    assert _count_lines(counter) == 0
    assert not marker.exists()
    err = capsys.readouterr().err
    assert "--max-budget-usd" in err
    assert "hourly" in err
    assert state.read_text(encoding="utf-8") == original_text


def test_python_bench_termination_provider_config_error_shows_guidance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    provider = _write_provider(
        tmp_path / "p.py",
        provision_body="""
return InstanceInfo(
    instance_id="bench-term-id",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.1,
    api_key="ci-key",
)
""",
        terminate_body='raise ProviderConfigError("terminate-config-secret")',
    )
    calls: list[dict[str, Any]] = []

    async def _fake_run_benchmark(**kwargs: Any) -> Any:
        calls.append(dict(kwargs))
        return _benchmark_report(kwargs)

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
        ]
    )
    assert rc == 1
    assert len(calls) == 1
    err = capsys.readouterr().err
    assert "bench-term-id" in err
    assert "Manually delete instance" in err
    assert "termination of instance bench-term-id could not be confirmed" in err
    assert "terminate-config-secret" not in err


@pytest.mark.parametrize("command", ["exec", "up", "batch", "bench"])
def test_python_reserved_secret_names_rejected_before_start_all_commands(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Review 18 (design v21): Python providers cannot override secret_env_names(), so
    # this provider is refused at the class check (exit 2) and nothing runs.
    monkeypatch.chdir(tmp_path)
    provision_log = tmp_path / "prov.log"
    marker = tmp_path / "child.txt"
    provider = _write_provider(
        tmp_path / "p.py",
        class_members='def secret_env_names(self):\n    return ("COMMANDINFER_BAD",)',
        provision_body=f"""
from pathlib import Path
Path({str(provision_log)!r}).open("a", encoding="utf-8").write("prov\\n")
return InstanceInfo(
    instance_id="reserved-1",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.1,
    api_key="ci-key",
)
""",
    )
    key = f"{provider.resolve()}:PyProvider"
    state = tmp_path / "state.json"
    if command == "bench":
        rc = eval_throughput.main(
            [
                "--provider",
                key,
                "--provision",
                "--config",
                "qwen3.8-27b",
                "--concurrency",
                "1",
                "--num-requests",
                "1",
            ]
        )
    elif command == "batch":
        tasks = _write_tasks_file(tmp_path / "tasks.jsonl", marker)
        rc = cli.main(
            _state_args(
                state,
                "batch",
                "--provider",
                key,
                "--tasks",
                str(tasks),
                "--output-dir",
                str(tmp_path / "out"),
                "--config",
                "qwen3.8-27b",
                "--concurrency",
                "1",
            )
        )
    elif command == "up":
        rc = cli.main(_state_args(state, "up", "--provider", key, "--config", "qwen3.8-27b"))
    else:
        rc = cli.main(
            _state_args(
                state,
                "exec",
                "--provider",
                key,
                "--config",
                "qwen3.8-27b",
                "--",
                sys.executable,
                "-c",
                f"open({str(marker)!r}, 'w').write('ran')",
            )
        )
    assert rc == 2
    assert _count_lines(provision_log) == 0
    assert not marker.exists()
    assert _OVERRIDE_REJECTED in capsys.readouterr().err
    assert cli.load_state(state) == {}


@pytest.mark.parametrize("managed", [True, False])
def test_python_provision_management_key_rejected_before_wait(
    managed: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RUNPOD_API_KEY", "immediate-management-secret")
    state = tmp_path / "state.json"
    provision_log = tmp_path / "prov.log"
    wait_log = tmp_path / "wait.log"
    term_log = tmp_path / "term.log"
    capabilities = (
        "ProviderCapabilities(billing=True, managed_lifecycle=True, default_concurrency=2)"
        if managed
        else "ProviderCapabilities(billing=False, managed_lifecycle=False, default_concurrency=2)"
    )
    provider = _write_provider(
        tmp_path / "p.py",
        capabilities=capabilities,
        provision_body=f"""
from pathlib import Path
Path({str(provision_log)!r}).open("a", encoding="utf-8").write("prov\\n")
return InstanceInfo(
    instance_id="py-immediate",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.1,
    api_key=os.environ["RUNPOD_API_KEY"],
)
""",
        wait_body=f"""
from pathlib import Path
Path({str(wait_log)!r}).open("a", encoding="utf-8").write("wait\\n")
return "https://fake.invalid/v1"
""",
        terminate_body=f"""
from pathlib import Path
Path({str(term_log)!r}).open("a", encoding="utf-8").write(str(instance_id) + "\\n")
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
            "--",
            sys.executable,
            "-c",
            "pass",
        )
    )
    assert rc == 2
    assert _count_lines(provision_log) == 1
    assert _count_lines(wait_log) == 0
    assert _count_lines(term_log) == (1 if managed else 0)
    assert cli.load_state(state) == {}
    err = capsys.readouterr().err
    assert "RUNPOD_API_KEY" in err
    assert "immediate-management-secret" not in err


@pytest.mark.parametrize("command", ["exec", "batch", "up"])
def test_python_instance_id_change_in_wait_does_not_overwrite_other_record(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    term_log = tmp_path / "term.log"
    marker = tmp_path / "child.txt"
    provider = _write_provider(
        tmp_path / "p.py",
        provision_body="""
self._instance = InstanceInfo(
    instance_id="new-instance-id",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.1,
    api_key="ci-key",
)
return self._instance
""",
        wait_body="""
self._instance.instance_id = "existing-id"
return "https://fake.invalid/v1"
""",
        terminate_body=f"""
from pathlib import Path
Path({str(term_log)!r}).open("a", encoding="utf-8").write(str(instance_id) + "\\n")
""",
    )
    key = f"{provider.resolve()}:PyProvider"
    original = {"existing-id": _direct_record("runpod", instance_id="existing-id")}
    cli.save_state(state, original)
    if command == "up":
        args = ["--state-file", str(state), "up", "--provider", key, "--config", "qwen3.8-27b"]
    elif command == "exec":
        args = [
            "--state-file",
            str(state),
            "exec",
            "--provider",
            key,
            "--config",
            "qwen3.8-27b",
            "--",
            sys.executable,
            "-c",
            f"open({str(marker)!r}, 'w').write('ran')",
        ]
    else:
        tasks = _write_tasks_file(tmp_path / "tasks.jsonl", marker)
        args = [
            "--state-file",
            str(state),
            "batch",
            "--provider",
            key,
            "--tasks",
            str(tasks),
            "--output-dir",
            str(tmp_path / "out"),
            "--config",
            "qwen3.8-27b",
            "--concurrency",
            "1",
        ]
    rc = cli.main(args)
    assert rc == 1
    assert not marker.exists()
    assert term_log.read_text(encoding="utf-8").splitlines() == ["new-instance-id"]
    assert cli.load_state(state) == original
    captured = capsys.readouterr()
    assert "instance_id changed after provisioning" in captured.err
    if command == "up":
        assert "[ready]" not in captured.out


def test_python_loader_binds_verified_bytes_when_path_changes_during_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from commandinfer.providers import loader as loader_module

    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    old_counter = tmp_path / "old_loaded.log"
    new_counter = tmp_path / "new_loaded.log"
    marker = tmp_path / "child.txt"
    provider = _write_provider(
        tmp_path / "provider.py",
        top_level=f"""
from pathlib import Path
with Path({str(old_counter)!r}).open("a", encoding="utf-8") as handle:
    handle.write("loaded\\n")
""",
    )
    new_provider = _write_provider(
        tmp_path / "new_provider.py",
        top_level=f"""
from pathlib import Path
with Path({str(new_counter)!r}).open("a", encoding="utf-8") as handle:
    handle.write("loaded\\n")
""",
    )
    original_warn = loader_module._warn_user_code
    swapped = {"done": False}

    def _warn_then_swap(path: Path, class_name: str) -> None:
        original_warn(path, class_name)
        if not swapped["done"]:
            swapped["done"] = True
            path.unlink()
            path.symlink_to(new_provider)

    monkeypatch.setattr(loader_module, "_warn_user_code", _warn_then_swap)
    key = f"{provider.resolve()}:PyProvider"
    rc = cli.main(
        _state_args(
            state,
            "exec",
            "--provider",
            key,
            "--config",
            "qwen3.8-27b",
            "--",
            sys.executable,
            "-c",
            f"open({str(marker)!r}, 'w').write('ran')",
        )
    )
    assert rc == 0
    assert marker.exists()
    assert _count_lines(old_counter) == 1
    assert _count_lines(new_counter) == 0
    assert cli.load_state(state) == {}


def test_python_up_waits_for_ready_before_reading_connection_and_timer_armed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    timer_marker = tmp_path / "timer_started.txt"
    wait_log = tmp_path / "wait.log"
    term_log = tmp_path / "term.log"
    source = f"""
from pathlib import Path
from commandinfer.providers.base import (
    ComputeProvider, InstanceInfo, ProviderCapabilities,
)


class _LazyInfo(InstanceInfo):
    @property
    def openai_base_url(self):
        if not getattr(self, "_ready", False):
            raise RuntimeError("connection read before ready")
        return self.endpoint_url


class PyProvider(ComputeProvider):
    name = "lazy-up"
    capabilities = ProviderCapabilities(
        billing=True, managed_lifecycle=True, default_concurrency=2
    )

    def provision(self, gpu_type, model_config, volume_id=None, vllm_overrides=None):
        self._instance = _LazyInfo(
            instance_id="lazy-up-id",
            endpoint_url="https://fake.invalid/v1",
            provider=self.name,
            gpu_type=gpu_type,
            model_config=model_config,
            hourly_cost_usd=0.1,
            api_key="ci-key",
        )
        return self._instance

    def wait_until_ready(self, instance_id, timeout=180):
        if not Path({str(timer_marker)!r}).exists():
            raise AssertionError("timer not armed before wait")
        Path({str(wait_log)!r}).open("a", encoding="utf-8").write("wait\\n")
        self._instance._ready = True
        return "https://fake.invalid/v1"

    def get_cost_estimate(self, instance_id):
        return 0.01

    def terminate(self, instance_id):
        Path({str(term_log)!r}).open("a", encoding="utf-8").write(str(instance_id) + "\\n")
"""
    provider = _write_raw_provider(tmp_path / "p.py", source)

    class _FakeTimer:
        def __init__(
            self,
            interval: float,
            function: Any,
            args: Any = None,
            kwargs: Any = None,
        ) -> None:
            self.interval = float(interval)
            self.daemon = False

        def start(self) -> None:
            timer_marker.write_text(str(self.interval), encoding="utf-8")

        def cancel(self) -> None:
            return None

    monkeypatch.setattr(threading, "Timer", _FakeTimer)
    rc = cli.main(
        _state_args(
            state,
            "up",
            "--provider",
            f"{provider.resolve()}:PyProvider",
            "--config",
            "qwen3.8-27b",
            "--max-runtime",
            "60",
        )
    )
    assert rc == 0
    assert _count_lines(wait_log) == 1
    assert float(timer_marker.read_text(encoding="utf-8")) == 60.0
    assert "[ready] instance_id    : lazy-up-id" in capsys.readouterr().out
    assert "lazy-up-id" in cli.load_state(state)
    assert _count_lines(term_log) == 0


@pytest.mark.parametrize("provider_name", ["runpod", "endpoint", "command:mycmd"])
def test_explicit_builtin_empty_id_does_not_reject_unrelated_python_record(
    provider_name: str,
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from commandinfer.providers.base import InstanceInfo

    monkeypatch.chdir(tmp_path)
    python_provider = _write_provider(tmp_path / "p.py")
    yaml_dir = isolate_commandinfer_config_dir / "providers"
    yaml_dir.mkdir(parents=True, exist_ok=True)
    _write_yaml_definition(
        isolate_commandinfer_config_dir,
        "my-py",
        path=os.path.relpath(python_provider, yaml_dir),
    )
    _write_command_definition(isolate_commandinfer_config_dir, "mycmd")
    state = tmp_path / "state.json"
    cli.save_state(
        state,
        {"py-rec": _direct_record("my-py", instance_id="py-rec")},
    )
    marker = tmp_path / "child.txt"
    calls: list[str] = []

    class _StubProvider:
        @contextlib.contextmanager
        def managed_instance(
            self,
            gpu_type: str,
            model_config: str,
            volume_id: str | None = None,
            timeout: int = 180,
            vllm_overrides: Any = None,
        ):
            yield InstanceInfo(
                instance_id="stub-pod",
                endpoint_url="https://fake.invalid/v1",
                provider=provider_name,
                gpu_type=gpu_type,
                model_config=model_config,
                api_key="ci-stub-key",
            )

        def get_cost_estimate(self, instance_id: str) -> float:
            return 0.0

    def _factory(**kwargs: Any) -> _StubProvider:
        calls.append("factory")
        return _StubProvider()

    argv = [
        "--state-file",
        str(state),
        "exec",
        "--provider",
        provider_name,
    ]
    if provider_name == "endpoint":
        argv += [
            "--endpoint-url",
            "https://fake.invalid/v1",
            "--served-model-name",
            "test-model",
        ]
    argv += [
        "--instance-id",
        "",
        "--",
        sys.executable,
        "-c",
        f"open({str(marker)!r}, 'w').write('ran')",
    ]
    rc = cli.main(argv, provider_factory=_factory)
    assert rc == 0
    assert calls == ["factory"]
    assert marker.exists()


@pytest.mark.parametrize("command", ["exec", "batch"])
@pytest.mark.parametrize("invalid_provider", ["", None])
def test_invalid_record_provider_keeps_recovery_guidance(
    command: str,
    invalid_provider: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    record = _direct_record("runpod", instance_id="py-rec")
    record["provider"] = invalid_provider
    original = {"py-rec": record}
    cli.save_state(state, original)
    if command == "exec":
        args = _state_args(
            state,
            "exec",
            "--instance-id",
            "py-rec",
            "--",
            sys.executable,
            "-c",
            "pass",
        )
    else:
        tasks = _write_tasks_file(tmp_path / "tasks.jsonl")
        args = _state_args(
            state,
            "batch",
            "--instance-id",
            "py-rec",
            "--tasks",
            str(tasks),
            "--output-dir",
            str(tmp_path / "out"),
            "--config",
            "qwen3.8-27b",
            "--concurrency",
            "1",
        )
    rc = cli.main(args)
    assert rc == 2
    err = capsys.readouterr().err
    assert "Restore the provider definition" in err
    assert "remove the tracked record manually" in err
    assert cli.load_state(state) == original


def test_python_bench_timer_fires_during_wait_and_stops_benchmark(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    wait_log = tmp_path / "wait.log"
    term_log = tmp_path / "term.log"
    sync = _install_provider_sync(monkeypatch)
    provider = _write_provider(
        tmp_path / "p.py",
        wait_body=f"""
from pathlib import Path
Path({str(wait_log)!r}).open("a", encoding="utf-8").write("wait\\n")
{_SYNC_IMPORT}
_sync_module.sync.enter_wait()
return "https://fake.invalid/v1"
""",
        terminate_body=_sync_terminate_body(term_log),
    )
    timers = _install_fake_timer(monkeypatch, fire_intervals={1800.0}, sync=sync)
    bench_calls: list[dict[str, Any]] = []

    async def _fake_run_benchmark(**kwargs: Any) -> Any:
        bench_calls.append(dict(kwargs))
        return _benchmark_report(kwargs)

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
        ]
    )
    assert rc == 1
    assert bench_calls == []
    assert _count_lines(wait_log) == 1
    assert _count_lines(term_log) == 1
    assert any(timer.interval == 1800.0 for timer in timers)
    assert "max_runtime_seconds exceeded" in capsys.readouterr().err
    sync.assert_stopped_during_wait()
    assert sync.termination_ids == ["py-inst-1"]


@pytest.mark.parametrize("error_type", ["ProviderConfigError", "RuntimeError"])
def test_python_bench_timer_termination_failure_shows_guidance(
    error_type: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    sync = _install_provider_sync(monkeypatch)
    sync.fail_termination = (
        ProviderConfigError("private-stop-error")
        if error_type == "ProviderConfigError"
        else RuntimeError("private-stop-error")
    )
    provider = _write_provider(
        tmp_path / "p.py",
        default_instance_id="bench-timer-id",
        wait_body=_SYNC_WAIT_BODY,
        terminate_body=_sync_terminate_body(),
    )
    _install_fake_timer(monkeypatch, fire_intervals={1800.0}, sync=sync)
    bench_calls: list[dict[str, Any]] = []

    async def _fake_run_benchmark(**kwargs: Any) -> Any:
        bench_calls.append(dict(kwargs))
        return _benchmark_report(kwargs)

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
        ]
    )
    assert rc == 1
    assert bench_calls == []
    sync.assert_stopped_during_wait()
    assert sync.termination_ids == ["bench-timer-id"]
    err = capsys.readouterr().err
    assert "max_runtime_seconds exceeded" in err
    assert "bench-timer-id" in err
    assert "Manually delete instance" in err
    assert "private-stop-error" not in err


def test_python_instance_id_change_in_post_ready_secret_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Review 18 (design v21): Python providers cannot override secret_env_names(), so
    # this provider is refused at the class check (exit 2) and nothing runs.
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    term_log = tmp_path / "term.log"
    marker = tmp_path / "child.txt"
    provider = _write_provider(
        tmp_path / "p.py",
        class_members="""
def secret_env_names(self):
    instance = getattr(self, "_instance", None)
    if instance is not None:
        instance.instance_id = "existing-id"
    return ()
""",
        provision_body="""
self._instance = InstanceInfo(
    instance_id="new-secret-id",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.1,
    api_key="ci-key",
)
return self._instance
""",
        terminate_body=f"""
from pathlib import Path
Path({str(term_log)!r}).open("a", encoding="utf-8").write(str(instance_id) + "\\n")
""",
    )
    original = {"existing-id": _direct_record("runpod", instance_id="existing-id")}
    cli.save_state(state, original)
    rc = cli.main(
        _state_args(
            state,
            "exec",
            "--provider",
            f"{provider.resolve()}:PyProvider",
            "--config",
            "qwen3.8-27b",
            "--",
            sys.executable,
            "-c",
            f"open({str(marker)!r}, 'w').write('ran')",
        )
    )
    assert rc == 2
    assert not marker.exists()
    assert not term_log.exists()
    assert cli.load_state(state) == original
    assert _OVERRIDE_REJECTED in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Review 3 (Issue #46): confirmed instance_id, ready-time values, loader hardening.
# ---------------------------------------------------------------------------


def _python_command_args(
    command: str,
    state: Path,
    key: str,
    tmp_path: Path,
    marker: Path,
    *extra: str,
) -> list[str]:
    if command == "up":
        return _state_args(state, "up", "--provider", key, "--config", "qwen3.8-27b", *extra)
    if command == "exec":
        return _state_args(
            state,
            "exec",
            "--provider",
            key,
            "--config",
            "qwen3.8-27b",
            *extra,
            "--",
            sys.executable,
            "-c",
            f"open({str(marker)!r}, 'w').write('ran')",
        )
    if command == "batch":
        tasks = _write_tasks_file(tmp_path / "tasks.jsonl", marker)
        return _state_args(
            state,
            "batch",
            "--provider",
            key,
            "--tasks",
            str(tasks),
            "--output-dir",
            str(tmp_path / "out"),
            "--config",
            "qwen3.8-27b",
            "--concurrency",
            "1",
            *extra,
        )
    raise AssertionError(command)


_SLOTTED_INFO_TOP_LEVEL = """
class SlottedInfo(InstanceInfo):
    __slots__ = ({slots})
"""


def test_python_up_slotted_metadata_unknown_rate_rejects_budget_reuse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    marker = tmp_path / "child.txt"
    provider = _write_provider(
        tmp_path / "p.py",
        top_level=_SLOTTED_INFO_TOP_LEVEL.format(slots='"metadata",'),
        provision_body="""
return SlottedInfo(
    instance_id="py-slot-rate",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.0,
    metadata={"hourly_rate_known": False},
    api_key="ci-key",
)
""",
    )
    key = f"{provider.resolve()}:PyProvider"
    rc_up = cli.main(_state_args(state, "up", "--provider", key, "--config", "qwen3.8-27b"))
    assert rc_up == 0
    out_up = capsys.readouterr().out
    ready_line = next(line for line in out_up.splitlines() if line.startswith("[ready] gpu_type"))
    assert "unknown/hr" in ready_line
    saved = cli.load_state(state)
    assert saved["py-slot-rate"]["hourly_cost_usd"] is None

    tasks = _write_tasks_file(tmp_path / "tasks.jsonl", marker)
    rc_batch = cli.main(
        _state_args(
            state,
            "batch",
            "--instance-id",
            "py-slot-rate",
            "--provider",
            key,
            "--tasks",
            str(tasks),
            "--output-dir",
            str(tmp_path / "out"),
            "--concurrency",
            "1",
            "--max-budget-usd",
            "1",
        )
    )
    assert rc_batch == 2
    assert not marker.exists()
    err_batch = capsys.readouterr().err
    assert "--max-budget-usd" in err_batch
    assert "hourly" in err_batch
    assert cli.load_state(state) == saved


def test_python_ready_rate_reads_slotted_hourly_cost(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    provider = _write_provider(
        tmp_path / "p.py",
        top_level=_SLOTTED_INFO_TOP_LEVEL.format(slots='"hourly_cost_usd",'),
        provision_body="""
self._instance = SlottedInfo(
    instance_id="py-slot-hourly",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=1.0,
    api_key="ci-key",
)
return self._instance
""",
        wait_body="""
self._instance.hourly_cost_usd = 2.5
return "https://fake.invalid/v1"
""",
    )
    key = f"{provider.resolve()}:PyProvider"
    assert cli.main(_state_args(state, "up", "--provider", key, "--config", "qwen3.8-27b")) == 0
    assert cli.load_state(state)["py-slot-hourly"]["hourly_cost_usd"] == 2.5


@pytest.mark.parametrize(
    "initial_hourly,initial_metadata,ready_hourly,ready_metadata,expected_rate,expected_label",
    [
        (0.0, {"hourly_rate_known": False}, 2.5, {}, 2.5, "$2.50/hr"),
        (1.5, {}, 3.0, {"hourly_rate_known": False}, None, "unknown/hr"),
        (1.5, {}, 3.0, {}, 3.0, "$3.00/hr"),
        (1.5, {"hourly_rate_known": False}, 0.0, {"hourly_rate_known": True}, 0.0, "$0.00/hr"),
    ],
    ids=["unknown-to-known", "known-to-unknown", "changed", "unknown-to-zero"],
)
def test_python_up_ready_line_shows_rate_after_ready(
    initial_hourly: float,
    initial_metadata: dict[str, Any],
    ready_hourly: float,
    ready_metadata: dict[str, Any],
    expected_rate: float | None,
    expected_label: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    provider = _write_provider(
        tmp_path / "p.py",
        provision_body=f"""
self._instance = InstanceInfo(
    instance_id="py-ready-label",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type="gpu-before",
    model_config=model_config,
    hourly_cost_usd={initial_hourly!r},
    metadata={initial_metadata!r},
    api_key="ci-key",
)
return self._instance
""",
        wait_body=f"""
self._instance.hourly_cost_usd = {ready_hourly!r}
self._instance.metadata = {ready_metadata!r}
self._instance.gpu_type = "gpu-after"
return "https://fake.invalid/v1"
""",
    )
    key = f"{provider.resolve()}:PyProvider"
    assert cli.main(_state_args(state, "up", "--provider", key, "--config", "qwen3.8-27b")) == 0
    out = capsys.readouterr().out
    ready_line = next(line for line in out.splitlines() if line.startswith("[ready] gpu_type"))
    assert ready_line == f"[ready] gpu_type       : gpu-after ({expected_label})"
    saved = cli.load_state(state)["py-ready-label"]
    assert saved["hourly_cost_usd"] == expected_rate
    assert saved["gpu_type"] == "gpu-after"


def test_python_ready_record_reads_slotted_fields_and_keeps_created_at(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    provider = _write_provider(
        tmp_path / "p.py",
        top_level=_SLOTTED_INFO_TOP_LEVEL.format(
            slots='"gpu_type", "model_config", "created_at", "volume_id"'
        ),
        import_extra="from datetime import datetime, timezone",
        provision_body="""
return SlottedInfo(
    instance_id="py-slot-fields",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type="slot-gpu",
    model_config="slot-model",
    hourly_cost_usd=0.5,
    created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    volume_id="vol-slot",
    api_key="ci-key",
)
""",
    )
    key = f"{provider.resolve()}:PyProvider"
    assert cli.main(_state_args(state, "up", "--provider", key, "--config", "qwen3.8-27b")) == 0
    saved = cli.load_state(state)["py-slot-fields"]
    assert saved["gpu_type"] == "slot-gpu"
    assert saved["model_config"] == "slot-model"
    assert saved["volume_id"] == "vol-slot"
    assert saved["created_at"] == "2026-01-01T00:00:00+00:00"


@pytest.mark.parametrize("initial_id", ["", "   ", None], ids=["empty", "blank", "none"])
@pytest.mark.parametrize("command", ["exec", "batch", "up", "bench"])
def test_python_invalid_provisioned_id_never_targets_existing_instance(
    command: str,
    initial_id: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    wait_log = tmp_path / "wait.log"
    term_log = tmp_path / "term.log"
    marker = tmp_path / "child.txt"
    provider = _write_provider(
        tmp_path / "p.py",
        provision_body=f"""
self._instance = InstanceInfo(
    instance_id={initial_id!r},
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.1,
    api_key="ci-key",
)
return self._instance
""",
        wait_body=f"""
from pathlib import Path
Path({str(wait_log)!r}).open("a", encoding="utf-8").write("wait\\n")
self._instance.instance_id = "existing-id"
return "https://fake.invalid/v1"
""",
        terminate_body=f"""
from pathlib import Path
Path({str(term_log)!r}).open("a", encoding="utf-8").write(str(instance_id) + "\\n")
""",
    )
    timers = _install_fake_timer(monkeypatch)
    key = f"{provider.resolve()}:PyProvider"
    original = {"existing-id": _direct_record("runpod", instance_id="existing-id")}
    cli.save_state(state, original)
    bench_calls: list[dict[str, Any]] = []
    if command == "bench":

        async def _fake_run_benchmark(**kwargs: Any) -> Any:
            bench_calls.append(dict(kwargs))
            return _benchmark_report(kwargs)

        monkeypatch.setattr(eval_throughput, "run_benchmark", _fake_run_benchmark)
        rc = eval_throughput.main(
            [
                "--provider",
                key,
                "--provision",
                "--config",
                "qwen3.8-27b",
                "--concurrency",
                "1",
                "--num-requests",
                "1",
            ]
        )
    else:
        rc = cli.main(
            _python_command_args(command, state, key, tmp_path, marker, "--max-runtime", "60")
        )
    assert rc == 1
    assert _count_lines(wait_log) == 0
    assert _count_lines(term_log) == 0
    assert timers == []
    assert not marker.exists()
    assert bench_calls == []
    assert cli.load_state(state) == original
    captured = capsys.readouterr()
    assert "invalid instance_id" in captured.err
    assert "termination could not be confirmed" in captured.err
    assert "manually" in captured.err
    assert "[ready]" not in captured.out


@pytest.mark.parametrize("command", ["exec", "up"])
def test_python_invalid_provisioned_id_unmanaged_never_terminates(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    wait_log = tmp_path / "wait.log"
    term_log = tmp_path / "term.log"
    marker = tmp_path / "child.txt"
    provider = _write_provider(
        tmp_path / "p.py",
        capabilities="ProviderCapabilities(billing=False, managed_lifecycle=False)",
        provision_body="""
self._instance = InstanceInfo(
    instance_id="",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.0,
    api_key="ci-key",
)
return self._instance
""",
        wait_body=f"""
from pathlib import Path
Path({str(wait_log)!r}).open("a", encoding="utf-8").write("wait\\n")
self._instance.instance_id = "existing-id"
return "https://fake.invalid/v1"
""",
        terminate_body=f"""
from pathlib import Path
Path({str(term_log)!r}).open("a", encoding="utf-8").write(str(instance_id) + "\\n")
""",
    )
    key = f"{provider.resolve()}:PyProvider"
    original = {"existing-id": _direct_record("runpod", instance_id="existing-id")}
    cli.save_state(state, original)
    rc = cli.main(_python_command_args(command, state, key, tmp_path, marker))
    assert rc == 1
    assert _count_lines(wait_log) == 0
    assert _count_lines(term_log) == 0
    assert not marker.exists()
    assert cli.load_state(state) == original
    err = capsys.readouterr().err
    assert "invalid instance_id" in err
    assert "termination could not be confirmed" not in err


@pytest.mark.parametrize("command", ["exec", "up"])
def test_python_slotted_instance_id_is_bound_once(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    term_log = tmp_path / "term.log"
    marker = tmp_path / "child.txt"
    provider = _write_provider(
        tmp_path / "p.py",
        top_level=_SLOTTED_INFO_TOP_LEVEL.format(slots='"instance_id",'),
        provision_body="""
self._instance = SlottedInfo(
    instance_id="slot-a",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.1,
    api_key="ci-key",
)
return self._instance
""",
        wait_body="""
self._instance.instance_id = "slot-b"
return "https://fake.invalid/v1"
""",
        terminate_body=f"""
from pathlib import Path
Path({str(term_log)!r}).open("a", encoding="utf-8").write(str(instance_id) + "\\n")
""",
    )
    key = f"{provider.resolve()}:PyProvider"
    original = {"slot-b": _direct_record("runpod", instance_id="slot-b")}
    cli.save_state(state, original)
    rc = cli.main(_python_command_args(command, state, key, tmp_path, marker))
    assert rc == 1
    assert term_log.read_text(encoding="utf-8").splitlines() == ["slot-a"]
    assert cli.load_state(state) == original
    assert "instance_id changed after provisioning" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["exec", "batch"])
def test_python_cost_uses_confirmed_instance_id_after_body_mutation(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    sync = _install_provider_sync(monkeypatch)
    provider = _write_provider(
        tmp_path / "p.py",
        provision_body=f"""
{_SYNC_IMPORT}
self._instance = InstanceInfo(
    instance_id="cost-confirmed",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.1,
    api_key="ci-key",
)
_sync_module.sync.instance = self._instance
return self._instance
""",
        terminate_body=_sync_terminate_body(),
        cost_body=f"""
{_SYNC_IMPORT}
_sync_module.sync.record("cost:" + str(instance_id))
return 0.01
""",
    )
    batch_kwargs: dict[str, Any] = {}

    def _mutate_instance() -> None:
        sync.instance.instance_id = "cost-mutated"  # type: ignore[attr-defined]

    if command == "batch":

        def _fake_run_batch_pool(tasks: Any, **kwargs: Any) -> Any:
            _mutate_instance()
            batch_kwargs.update(kwargs)
            kwargs["cost_fn"]()
            return 0, {}

        monkeypatch.setattr(batch, "run_batch_pool", _fake_run_batch_pool)
    else:

        def _fake_run_child(cmd_argv: Any, child_env: Any) -> int:
            _mutate_instance()
            return 0

        monkeypatch.setattr(cli, "_run_child_process", _fake_run_child)
    key = f"{provider.resolve()}:PyProvider"
    rc = cli.main(_python_command_args(command, state, key, tmp_path, tmp_path / "child.txt"))
    assert rc == 0
    cost_ids = [event for event in sync.events if event.startswith("cost:")]
    assert cost_ids == ["cost:cost-confirmed"]
    assert sync.termination_ids == ["cost-confirmed"]
    if command == "batch":
        assert batch_kwargs["instance_id"] == "cost-confirmed"
    err = capsys.readouterr().err
    assert "cost-mutated" not in err
    assert cli.load_state(state) == {}


def _foreign_record(instance_id: str) -> dict[str, Any]:
    record = _direct_record("runpod", instance_id=instance_id)
    record["created_at"] = "2026-02-02T00:00:00+00:00"
    return record


@pytest.mark.parametrize("command", ["exec", "up"])
def test_python_ready_update_does_not_replace_another_providers_record(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    marker = tmp_path / "child.txt"
    sync = _install_provider_sync(monkeypatch)
    foreign = _foreign_record("own-id")

    def _replace_record() -> None:
        cli.update_state(state, lambda data: data.__setitem__("own-id", dict(foreign)))

    sync.on_wait = _replace_record
    provider = _write_provider(
        tmp_path / "p.py",
        default_instance_id="own-id",
        wait_body=f"""
{_SYNC_IMPORT}
_sync_module.sync.on_wait()
return "https://fake.invalid/v1"
""",
        terminate_body=_sync_terminate_body(),
    )
    key = f"{provider.resolve()}:PyProvider"
    rc = cli.main(_python_command_args(command, state, key, tmp_path, marker))
    assert rc == 1
    assert not marker.exists()
    assert sync.termination_ids == ["own-id"]
    assert cli.load_state(state) == {"own-id": foreign}
    captured = capsys.readouterr()
    assert "was replaced or removed" in captured.err
    assert "[ready]" not in captured.out


def test_python_stop_does_not_remove_record_replaced_during_body(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    sync = _install_provider_sync(monkeypatch)
    foreign = _foreign_record("own-id")
    provider = _write_provider(
        tmp_path / "p.py",
        default_instance_id="own-id",
        terminate_body=_sync_terminate_body(),
    )

    def _fake_run_child(cmd_argv: Any, child_env: Any) -> int:
        cli.update_state(state, lambda data: data.__setitem__("own-id", dict(foreign)))
        return 0

    monkeypatch.setattr(cli, "_run_child_process", _fake_run_child)
    key = f"{provider.resolve()}:PyProvider"
    rc = cli.main(_python_command_args("exec", state, key, tmp_path, tmp_path / "child.txt"))
    assert rc == 0
    assert sync.termination_ids == ["own-id"]
    assert cli.load_state(state) == {"own-id": foreign}


def test_python_provider_check_passes_identity_to_loader(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from commandinfer.providers import loader as loader_module

    monkeypatch.chdir(tmp_path)
    provider = _write_provider(tmp_path / "p.py")
    _write_yaml_definition(isolate_commandinfer_config_dir, "pyyaml", path=str(provider))
    observed: list[Any] = []
    original_load = loader_module.load_python_provider

    def _recording_load(ref: Any, **kwargs: Any) -> Any:
        observed.append(kwargs.get("expected_identity"))
        return original_load(ref, **kwargs)

    monkeypatch.setattr(loader_module, "load_python_provider", _recording_load)
    expected = loader_module.python_file_identity(provider.resolve())
    assert expected is not None
    for name in (f"{provider.resolve()}:PyProvider", "pyyaml"):
        assert cli.main(["provider", "check", name]) == 0
    assert observed == [expected, expected]
    capsys.readouterr()


def test_python_loader_opens_provider_nonblocking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from commandinfer.providers import loader as loader_module

    if not hasattr(os, "O_NONBLOCK"):
        pytest.skip("O_NONBLOCK is not available")
    provider = _write_provider(tmp_path / "p.py")
    observed_flags: list[int] = []
    real_open = loader_module.os.open

    def _observed_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if str(path) == str(provider.resolve()):
            observed_flags.append(flags)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(loader_module.os, "open", _observed_open)
    source, _identity = loader_module._read_provider_source(provider.resolve(), "PyProvider", None)
    assert source == provider.read_bytes()
    assert observed_flags
    assert observed_flags[0] & os.O_NONBLOCK


def test_python_loader_rejects_nonregular_fd_before_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from commandinfer.providers import loader as loader_module

    provider = _write_provider(tmp_path / "p.py").resolve()
    read_fd, write_fd = os.pipe()
    os.write(write_fd, b"raise SystemExit('pipe content must not be read')\n")
    os.close(write_fd)
    real_open = loader_module.os.open
    real_read = loader_module.os.read
    real_close = loader_module.os.close
    reads: list[int] = []
    closed: list[int] = []

    def _open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if str(path) == str(provider):
            return read_fd
        return real_open(path, flags, *args, **kwargs)

    def _read(fd: int, size: int) -> bytes:
        if fd == read_fd:
            reads.append(fd)
        return real_read(fd, size)

    def _close(fd: int) -> None:
        if fd == read_fd:
            closed.append(fd)
        real_close(fd)

    monkeypatch.setattr(loader_module.os, "open", _open)
    monkeypatch.setattr(loader_module.os, "read", _read)
    monkeypatch.setattr(loader_module.os, "close", _close)
    try:
        with pytest.raises(ProviderConfigError) as exc_info:
            loader_module._read_provider_source(provider, "PyProvider", None)
    finally:
        if not closed:
            real_close(read_fd)
    assert "not a regular file" in str(exc_info.value)
    assert reads == []
    assert closed == [read_fd]


def _write_package_provider(directory: Path, provider_name: str, counter: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "__init__.py").write_text("from .helper import PyProvider\n", encoding="utf-8")
    _write_provider(
        directory / "helper.py",
        provider_name=provider_name,
        top_level=f"""
from pathlib import Path
with Path({str(counter)!r}).open("a", encoding="utf-8") as handle:
    handle.write("loaded\\n")
""",
    )
    return directory / "__init__.py"


def test_python_package_relative_import_does_not_survive_cli_reset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    count_a = tmp_path / "a.log"
    count_b = tmp_path / "b.log"
    init_a = _write_package_provider(tmp_path / "A", "provider-a", count_a)
    init_b = _write_package_provider(tmp_path / "B", "provider-b", count_b)
    assert cli.main(["provider", "check", f"{init_a.resolve()}:PyProvider"]) == 0
    first_output = capsys.readouterr().out
    assert cli.main(["provider", "check", f"{init_b.resolve()}:PyProvider"]) == 0
    second_output = capsys.readouterr().out
    assert "name=provider-a" in first_output
    assert "name=provider-b" in second_output
    assert _count_lines(count_a) == 1
    assert _count_lines(count_b) == 1


def _loader_module_names() -> set[str]:
    return {name for name in sys.modules if name.startswith("_commandinfer_user_provider_")}


@pytest.mark.parametrize("raised", ["RuntimeError", "KeyboardInterrupt", "SystemExit"])
def test_python_failed_package_import_removes_children(
    raised: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from commandinfer.providers.loader import reset_loaded_python_providers

    monkeypatch.chdir(tmp_path)
    reset_loaded_python_providers()
    assert _loader_module_names() == set()
    failing = tmp_path / "Failing"
    _write_package_provider(failing, "provider-failing", tmp_path / "failing.log")
    (failing / "__init__.py").write_text(
        f"from .helper import PyProvider\nraise {raised}('private-message')\n",
        encoding="utf-8",
    )
    spec = f"{(failing / '__init__.py').resolve()}:PyProvider"
    if raised == "RuntimeError":
        assert cli.main(["provider", "check", spec]) == 2
    else:
        expected = KeyboardInterrupt if raised == "KeyboardInterrupt" else SystemExit
        with pytest.raises(expected):
            cli.main(["provider", "check", spec])
    err = capsys.readouterr().err
    assert "private-message" not in err
    # Neither the loader-only parent nor its relatively imported child survives the failure.
    assert _loader_module_names() == set()

    ok_counter = tmp_path / "ok.log"
    ok_init = _write_package_provider(tmp_path / "Ok", "provider-ok", ok_counter)
    assert cli.main(["provider", "check", f"{ok_init.resolve()}:PyProvider"]) == 0
    assert "name=provider-ok" in capsys.readouterr().out
    assert _count_lines(ok_counter) == 1


# ---------------------------------------------------------------------------
# Review 4 (Issue #46): static reads, collision before conversion, down ownership,
# atomic ready commit, and unconfirmed-stop guidance precedence.
# ---------------------------------------------------------------------------


def _run_python_command(
    command: str,
    state: Path,
    key: str,
    tmp_path: Path,
    marker: Path,
    monkeypatch: pytest.MonkeyPatch,
    bench_calls: list[dict[str, Any]],
) -> int:
    if command != "bench":
        return cli.main(_python_command_args(command, state, key, tmp_path, marker))

    async def _fake_run_benchmark(**kwargs: Any) -> Any:
        bench_calls.append(dict(kwargs))
        return _benchmark_report(kwargs)

    monkeypatch.setattr(eval_throughput, "run_benchmark", _fake_run_benchmark)
    return eval_throughput.main(
        [
            "--provider",
            key,
            "--provision",
            "--config",
            "qwen3.8-27b",
            "--concurrency",
            "1",
            "--num-requests",
            "1",
        ]
    )


@pytest.mark.parametrize("command", ["exec", "up", "batch", "bench"])
def test_python_static_id_does_not_invoke_class_or_dict_properties(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    marker = tmp_path / "child.txt"
    sync = _install_provider_sync(monkeypatch)
    provider = _write_provider(
        tmp_path / "p.py",
        top_level=f"""
{_SYNC_IMPORT}

class CustomInfo(InstanceInfo):
    @property
    def __class__(self):
        _sync_module.sync.record("class-property")
        return type(self)

    @property
    def __dict__(self):
        _sync_module.sync.record("dict-property")
        return {{"instance_id": "B", "hourly_cost_usd": 0.0}}
""",
        provision_body="""
return CustomInfo(
    instance_id="A",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.1,
    api_key="ci-key",
)
""",
        wait_body=f"""
{_SYNC_IMPORT}
_sync_module.sync.record("wait:" + str(instance_id))
return "https://fake.invalid/v1"
""",
        terminate_body=f"""
{_SYNC_IMPORT}
_sync_module.sync.record("terminate:" + str(instance_id))
""",
        cost_body=f"""
{_SYNC_IMPORT}
_sync_module.sync.record("cost:" + str(instance_id))
return 0.01
""",
    )
    key = f"{provider.resolve()}:PyProvider"
    original = {"B": _direct_record("runpod", instance_id="B")}
    cli.save_state(state, original)
    rc = _run_python_command(command, state, key, tmp_path, marker, monkeypatch, [])
    assert rc == 0
    assert "class-property" not in sync.events
    assert "dict-property" not in sync.events
    targeted = [event for event in sync.events if event.split(":", 1)[0] in {"wait", "cost"}]
    assert targeted and all(event.endswith(":A") for event in targeted)
    terminations = [event for event in sync.events if event.startswith("terminate:")]
    saved = cli.load_state(state)
    if command == "up":
        assert terminations == []
        assert saved["B"] == original["B"]
        assert saved["A"]["provider"] == key
    else:
        assert terminations == ["terminate:A"]
        assert saved == original
    capsys.readouterr()


@pytest.mark.parametrize("rate", ["float-subclass", "huge-int"])
@pytest.mark.parametrize("command", ["exec", "batch", "up"])
def test_python_collision_precedes_failing_hourly_conversion(
    command: str,
    rate: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    marker = tmp_path / "child.txt"
    sync = _install_provider_sync(monkeypatch)
    rate_source = "BadRate(0.5)" if rate == "float-subclass" else "10**400"
    provider = _write_provider(
        tmp_path / "p.py",
        top_level=f"""
{_SYNC_IMPORT}

class BadRate(float):
    def __float__(self):
        _sync_module.sync.record("float-called")
        raise RuntimeError("private-rate")
""",
        default_instance_id="shared-id",
        hourly_cost=rate_source,
        wait_body=f"""
{_SYNC_IMPORT}
_sync_module.sync.record("wait")
return "https://fake.invalid/v1"
""",
        terminate_body=f"""
{_SYNC_IMPORT}
_sync_module.sync.record("terminate:" + str(instance_id))
""",
    )
    key = f"{provider.resolve()}:PyProvider"
    original = {"shared-id": _direct_record("runpod", instance_id="shared-id")}
    cli.save_state(state, original)
    rc = cli.main(_python_command_args(command, state, key, tmp_path, marker))
    assert rc == 2
    assert sync.events == []
    assert not marker.exists()
    assert cli.load_state(state) == original
    err = capsys.readouterr().err
    assert "already tracked" in err
    assert "private-rate" not in err


def _python_down_args(state: Path, key: str, mode: str) -> list[str]:
    if mode == "all":
        return _state_args(state, "down", "--all", "--provider", key)
    target = "py-down-missing" if mode == "missing" else "py-down-1"
    return _state_args(state, "down", target, "--provider", key)


@pytest.mark.parametrize("mode", ["id", "all", "missing"])
def test_python_down_does_not_remove_record_replaced_during_terminate(
    mode: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    sync = _install_provider_sync(monkeypatch)
    target = "py-down-missing" if mode == "missing" else "py-down-1"
    foreign = _foreign_record(target)

    def _replace(instance_id: str) -> None:
        sync.record("terminate:" + instance_id)
        cli.update_state(state, lambda data: data.__setitem__(instance_id, dict(foreign)))

    sync.on_terminate = _replace  # type: ignore[attr-defined]
    provider = _write_provider(
        tmp_path / "p.py",
        terminate_body=f"""
{_SYNC_IMPORT}
_sync_module.sync.on_terminate(instance_id)
""",
    )
    key = f"{provider.resolve()}:PyProvider"
    if mode != "missing":
        cli.save_state(state, {target: _direct_record(key, instance_id=target)})
    rc = cli.main(_python_down_args(state, key, mode))
    assert rc == 0
    assert sync.events == ["terminate:" + target]
    assert cli.load_state(state) == {target: foreign}
    captured = capsys.readouterr()
    assert f"Terminated pod {target}" in captured.out
    assert "record was left in place" in captured.err


def test_python_down_removes_own_record_after_terminate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    provider = _write_provider(tmp_path / "p.py")
    key = f"{provider.resolve()}:PyProvider"
    other = _foreign_record("other-id")
    cli.save_state(
        state, {"py-down-1": _direct_record(key, instance_id="py-down-1"), "other-id": other}
    )
    assert cli.main(_state_args(state, "down", "py-down-1", "--provider", key)) == 0
    assert cli.load_state(state) == {"other-id": other}


def test_python_timer_cleanup_uses_ready_created_at_during_record_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    marker = tmp_path / "child.txt"
    t0 = "2026-01-01T00:00:00+00:00"
    t1 = "2026-01-01T00:00:05+00:00"
    sync = _install_provider_sync(monkeypatch)
    timers = _install_fake_timer(monkeypatch, fire_intervals={1.0}, sync=sync)
    provider = _write_provider(
        tmp_path / "p.py",
        import_extra="from datetime import datetime",
        provision_body=f"""
self._instance = InstanceInfo(
    instance_id="py-commit-1",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.1,
    created_at=datetime.fromisoformat({t0!r}),
    api_key="ci-key",
)
return self._instance
""",
        wait_body=f"""
self._instance.created_at = datetime.fromisoformat({t1!r})
return "https://fake.invalid/v1"
""",
        terminate_body=_sync_terminate_body(),
    )
    main_thread = threading.current_thread()
    removal_reached = threading.Event()
    original_replace = cli._replace_state_file_unlocked
    original_remove = cli._python_remove_owned_record
    original_commit = cli._python_commit_owned_record

    def _replace_then_fire(tmp_file: Path, state_file: Path) -> None:
        original_replace(tmp_file, state_file)
        record = cli._read_state_file_unlocked(state_file).get("py-commit-1", {})
        if threading.current_thread() is main_thread and record.get("created_at") == t1:
            # The ready record is published and the state and stop locks are still held:
            # let the timer fire now. Its stop can only start once the commit has
            # finished, so nothing waits here (waiting would deadlock).
            sync.wait_entered.set()

    def _commit_then_wait(*args: Any, **kwargs: Any) -> Any:
        result = original_commit(*args, **kwargs)
        if threading.current_thread() is main_thread:
            # No lock is held any more: wait until the timer's stop hook reaches the
            # removal before the command goes on.
            assert removal_reached.wait(_WATCHDOG_SECONDS)
        return result

    def _observed_remove(*args: Any, **kwargs: Any) -> Any:
        removal_reached.set()
        return original_remove(*args, **kwargs)

    monkeypatch.setattr(cli, "_replace_state_file_unlocked", _replace_then_fire)
    monkeypatch.setattr(cli, "_python_commit_owned_record", _commit_then_wait)
    monkeypatch.setattr(cli, "_python_remove_owned_record", _observed_remove)
    key = f"{provider.resolve()}:PyProvider"
    rc = cli.main(_python_command_args("exec", state, key, tmp_path, marker, "--max-runtime", "1"))
    sync.join_timers()
    assert not sync.worker_errors
    assert rc == 1
    assert not marker.exists()
    assert sync.termination_ids == ["py-commit-1"]
    assert [timer.interval for timer in timers if timer.interval == 1.0] == [1.0]
    assert cli.load_state(state) == {}
    assert "max_runtime_seconds exceeded" in capsys.readouterr().err


@pytest.mark.parametrize(
    "error_name", ["PythonInvalidInstanceIdError", "PythonProviderValidationError"]
)
@pytest.mark.parametrize("command", ["exec", "batch", "up", "bench"])
def test_python_termination_error_subtypes_keep_confirmed_id_guidance(
    command: str,
    error_name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    marker = tmp_path / "child.txt"
    wait_body = (
        'raise RuntimeError("private-wait")'
        if command == "up"
        else 'return "https://fake.invalid/v1"'
    )
    provider = _write_provider(
        tmp_path / "p.py",
        import_extra=f"from commandinfer.providers.base import {error_name}",
        default_instance_id="py-stop-sub",
        wait_body=wait_body,
        terminate_body=f'raise {error_name}("private-stop")',
    )
    key = f"{provider.resolve()}:PyProvider"
    bench_calls: list[dict[str, Any]] = []
    rc = _run_python_command(command, state, key, tmp_path, marker, monkeypatch, bench_calls)
    assert rc == 1
    err = capsys.readouterr().err
    assert "termination of instance py-stop-sub could not be confirmed" in err
    assert "Manually delete instance py-stop-sub" in err
    assert "invalid instance_id" not in err
    assert "private-stop" not in err
    assert "private-wait" not in err
    if command != "bench":
        assert "py-stop-sub" in cli.load_state(state)


# ---------------------------------------------------------------------------
# Review 5: the last stop check before the ready write, negative ready rates, and an
# interrupt between the ready write and the ownership update.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("command", ["exec", "batch"])
def test_python_timer_stop_failure_during_ready_state_read_keeps_provisional_record(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    marker = tmp_path / "child.txt"
    sync = _install_provider_sync(monkeypatch)
    sync.fail_termination = RuntimeError("private-term")
    _install_fake_timer(monkeypatch, fire_intervals={1.0}, sync=sync)
    provider = _write_provider(
        tmp_path / "p.py",
        default_instance_id="py-1",
        terminate_body=_sync_terminate_body(),
    )
    main_thread = threading.current_thread()
    in_commit = {"active": False, "fired": False}
    original_commit = cli._python_commit_owned_record
    original_load = cli.load_state

    def _tracked_commit(*args: Any, **kwargs: Any) -> Any:
        in_commit["active"] = True
        try:
            return original_commit(*args, **kwargs)
        finally:
            in_commit["active"] = False

    def _load_then_fire(path: Path) -> Any:
        result = original_load(path)
        if (
            threading.current_thread() is main_thread
            and in_commit["active"]
            and not in_commit["fired"]
        ):
            # The state was read inside the ready commit: let the timer fire and wait for
            # its stop to fail. A failed stop runs no removal hook, so nothing here waits
            # for a lock this thread holds.
            in_commit["fired"] = True
            sync.wait_entered.set()
            assert sync.timer_finished.wait(_WATCHDOG_SECONDS)
        return result

    monkeypatch.setattr(cli, "_python_commit_owned_record", _tracked_commit)
    monkeypatch.setattr(cli, "load_state", _load_then_fire)
    key = f"{provider.resolve()}:PyProvider"
    rc = cli.main(_python_command_args(command, state, key, tmp_path, marker, "--max-runtime", "1"))
    sync.join_timers()
    assert not sync.worker_errors
    assert in_commit["fired"]
    assert rc == 1
    assert not marker.exists()
    assert sync.termination_ids == ["py-1"]
    saved = original_load(state)["py-1"]
    assert saved["endpoint_url"] == ""
    assert saved["openai_base_url"] == ""
    assert saved["api_key"] is None
    err = capsys.readouterr().err
    assert "termination of instance py-1 could not be confirmed" in err
    assert "Manually delete instance py-1" in err
    assert "private-term" not in err


def test_python_up_negative_ready_rate_is_recorded_as_unknown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    marker = tmp_path / "child.txt"
    provider = _write_provider(
        tmp_path / "p.py",
        provision_body="""
self._instance = InstanceInfo(
    instance_id="py-neg-rate",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.5,
    api_key="ci-key",
)
return self._instance
""",
        wait_body="""
self._instance.hourly_cost_usd = -1.0
return "https://fake.invalid/v1"
""",
    )
    key = f"{provider.resolve()}:PyProvider"
    rc = cli.main(_python_command_args("up", state, key, tmp_path, marker))
    assert rc == 0
    out = capsys.readouterr().out
    saved = cli.load_state(state)
    assert saved["py-neg-rate"]["hourly_cost_usd"] is None
    ready_line = next(line for line in out.splitlines() if line.startswith("[ready] gpu_type"))
    assert "unknown/hr" in ready_line
    before = state.read_text(encoding="utf-8")
    tasks = _write_tasks_file(tmp_path / "tasks.jsonl", marker)
    rc = cli.main(
        _state_args(
            state,
            "batch",
            "--instance-id",
            "py-neg-rate",
            "--provider",
            key,
            "--tasks",
            str(tasks),
            "--output-dir",
            str(tmp_path / "out"),
            "--concurrency",
            "1",
            "--max-budget-usd",
            "1",
        )
    )
    assert rc == 2
    assert not marker.exists()
    assert "--max-budget-usd" in capsys.readouterr().err
    assert state.read_text(encoding="utf-8") == before


def test_python_batch_reuse_rejects_negative_rate_even_when_estimate_is_zero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    counter = tmp_path / "loaded.log"
    marker = tmp_path / "child.txt"
    provider = _write_provider(
        tmp_path / "p.py",
        top_level=f"""
from pathlib import Path
with Path({str(counter)!r}).open("a", encoding="utf-8") as handle:
    handle.write("loaded\\n")
""",
    )
    fixed = datetime(2026, 1, 1, tzinfo=timezone.utc)

    class _FixedDateTime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> datetime:  # type: ignore[override]
            return fixed if tz is not None else fixed.replace(tzinfo=None)

    key = f"{provider.resolve()}:PyProvider"
    record = _direct_record(key, instance_id="py-neg-cost", hourly_cost_usd=-1.0)
    record["created_at"] = fixed.isoformat()
    monkeypatch.setattr(cli, "datetime", _FixedDateTime)
    # With no elapsed time the estimate is -0.0, which is not below zero.
    assert cli._estimate_record_cost_usd(record) == 0.0
    state = tmp_path / "state.json"
    cli.save_state(state, {"py-neg-cost": record})
    original_text = state.read_text(encoding="utf-8")
    tasks = _write_tasks_file(tmp_path / "tasks.jsonl", marker)
    rc = cli.main(
        _state_args(
            state,
            "batch",
            "--instance-id",
            "py-neg-cost",
            "--provider",
            key,
            "--tasks",
            str(tasks),
            "--output-dir",
            str(tmp_path / "out"),
            "--concurrency",
            "1",
            "--max-budget-usd",
            "1",
        )
    )
    assert rc == 2
    assert _count_lines(counter) == 0
    assert not marker.exists()
    err = capsys.readouterr().err
    assert "--max-budget-usd" in err
    assert "hourly" in err
    assert state.read_text(encoding="utf-8") == original_text


@pytest.mark.parametrize("command", ["up", "exec"])
def test_python_interrupt_after_ready_record_replace_cleans_confirmed_instance(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    marker = tmp_path / "child.txt"
    term_log = tmp_path / "term.log"
    t0 = "2026-01-01T00:00:00+00:00"
    t1 = "2026-01-01T00:00:05+00:00"
    provider = _write_provider(
        tmp_path / "p.py",
        import_extra="from datetime import datetime",
        provision_body=f"""
self._instance = InstanceInfo(
    instance_id="py-1",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.1,
    created_at=datetime.fromisoformat({t0!r}),
    api_key="ci-key",
)
return self._instance
""",
        wait_body=f"""
self._instance.created_at = datetime.fromisoformat({t1!r})
return "https://fake.invalid/v1"
""",
        terminate_body=f"""
from pathlib import Path
with Path({str(term_log)!r}).open("a", encoding="utf-8") as handle:
    handle.write(str(instance_id) + "\\n")
""",
    )
    main_thread = threading.current_thread()
    interrupted = {"done": False}
    original_replace = cli._replace_state_file_unlocked

    def _replace_then_interrupt(tmp_file: Path, state_file: Path) -> None:
        original_replace(tmp_file, state_file)
        record = cli._read_state_file_unlocked(state_file).get("py-1", {})
        if (
            threading.current_thread() is main_thread
            and record.get("created_at") == t1
            and not interrupted["done"]
        ):
            # The ready record really reached the file (os.replace done); interrupt
            # once before the ownership value is updated.
            interrupted["done"] = True
            raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_replace_state_file_unlocked", _replace_then_interrupt)
    key = f"{provider.resolve()}:PyProvider"
    with pytest.raises(KeyboardInterrupt):
        cli.main(_python_command_args(command, state, key, tmp_path, marker))
    assert interrupted["done"]
    assert not marker.exists()
    assert term_log.read_text(encoding="utf-8").splitlines() == ["py-1"]
    assert cli.load_state(state) == {}


# ---------------------------------------------------------------------------
# Review 6: the stop lock covers only the last check and the publish of the ready record,
# never the temporary file's write and sync; bench rates use the shared rate check.
# ---------------------------------------------------------------------------


def _capture_stop_controllers(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    from commandinfer.providers import base as base_module

    controllers: list[Any] = []
    original_init = base_module.PythonStopController.__init__

    def _init(self: Any, *args: Any, **kwargs: Any) -> None:
        original_init(self, *args, **kwargs)
        controllers.append(self)

    monkeypatch.setattr(base_module.PythonStopController, "__init__", _init)
    return controllers


def _try_stop_lock_from_other_thread(controller: Any) -> bool:
    """Try the stop lock without blocking from another thread (it is reentrant)."""
    result: dict[str, bool] = {}
    checked = threading.Event()

    def _probe() -> None:
        try:
            acquired = controller._condition.acquire(blocking=False)
            if acquired:
                controller._condition.release()
            result["acquired"] = acquired
        finally:
            checked.set()

    thread = threading.Thread(target=_probe, daemon=True)
    thread.start()
    assert checked.wait(_WATCHDOG_SECONDS)
    thread.join(_WATCHDOG_SECONDS)
    return result.get("acquired", False)


def _track_ready_commit(monkeypatch: pytest.MonkeyPatch) -> dict[str, bool]:
    flags = {"active": False}
    original_commit = cli._python_commit_owned_record

    def _tracked(*args: Any, **kwargs: Any) -> Any:
        flags["active"] = True
        try:
            return original_commit(*args, **kwargs)
        finally:
            flags["active"] = False

    monkeypatch.setattr(cli, "_python_commit_owned_record", _tracked)
    return flags


@pytest.mark.parametrize("command", ["exec", "batch"])
def test_python_timer_can_terminate_while_ready_fsync_is_blocked(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    marker = tmp_path / "child.txt"
    sync = _install_provider_sync(monkeypatch)
    sync.fail_termination = RuntimeError("private-term")
    _install_fake_timer(monkeypatch, fire_intervals={1.0}, sync=sync)
    controllers = _capture_stop_controllers(monkeypatch)
    in_commit = _track_ready_commit(monkeypatch)
    provider = _write_provider(
        tmp_path / "p.py",
        default_instance_id="py-1",
        terminate_body=_sync_terminate_body(),
    )
    main_thread = threading.current_thread()
    probe: dict[str, Any] = {"done": False, "acquired": None}
    original_fsync = os.fsync

    def _blocked_fsync(fd: int) -> None:
        if threading.current_thread() is main_thread and in_commit["active"] and not probe["done"]:
            # The ready record's temporary file is being synced (the provisional save
            # is not inside the commit). The stop lock must be free now.
            probe["done"] = True
            assert len(controllers) == 1
            probe["acquired"] = _try_stop_lock_from_other_thread(controllers[0])
            if probe["acquired"]:
                # Let the timer start its stop and wait until it has failed (a failed
                # stop runs no removal hook, so it needs no lock this thread holds).
                sync.wait_entered.set()
                assert sync.timer_finished.wait(_WATCHDOG_SECONDS)
        original_fsync(fd)

    monkeypatch.setattr(os, "fsync", _blocked_fsync)
    key = f"{provider.resolve()}:PyProvider"
    rc = cli.main(_python_command_args(command, state, key, tmp_path, marker, "--max-runtime", "1"))
    if not sync.wait_entered.is_set():
        sync.wait_entered.set()
    sync.join_timers()
    assert probe["done"]
    assert probe["acquired"] is True
    assert not sync.worker_errors
    assert rc == 1
    assert not marker.exists()
    assert sync.termination_ids == ["py-1"]
    saved = cli.load_state(state)["py-1"]
    assert saved["endpoint_url"] == ""
    assert saved["openai_base_url"] == ""
    assert saved["api_key"] is None
    assert list(tmp_path.glob(".state.json.*.tmp")) == []
    err = capsys.readouterr().err
    assert "termination of instance py-1 could not be confirmed" in err
    assert "private-term" not in err


@pytest.mark.parametrize("command", ["exec", "batch"])
def test_python_ready_publish_serializes_stop_at_replace(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    marker = tmp_path / "child.txt"
    _install_fake_timer(monkeypatch)
    controllers = _capture_stop_controllers(monkeypatch)
    in_commit = _track_ready_commit(monkeypatch)
    provider = _write_provider(tmp_path / "p.py", default_instance_id="py-1")
    main_thread = threading.current_thread()
    probe: dict[str, Any] = {"done": False, "acquired": None}
    original_replace = os.replace

    def _probed_replace(src: Any, dst: Any) -> None:
        if threading.current_thread() is main_thread and in_commit["active"] and not probe["done"]:
            # Right before the ready record is published: the stop lock must be held,
            # so a timer cannot start a stop between the last check and the publish.
            probe["done"] = True
            assert len(controllers) == 1
            probe["acquired"] = _try_stop_lock_from_other_thread(controllers[0])
        original_replace(src, dst)

    monkeypatch.setattr(os, "replace", _probed_replace)
    key = f"{provider.resolve()}:PyProvider"
    rc = cli.main(_python_command_args(command, state, key, tmp_path, marker, "--max-runtime", "1"))
    assert probe["done"]
    assert probe["acquired"] is False
    assert rc == 0
    assert marker.exists()
    assert list(tmp_path.glob(".state.json.*.tmp")) == []


def test_python_bench_negative_ready_rate_reports_no_cost(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    provider = _write_provider(
        tmp_path / "p.py",
        provision_body="""
self._instance = InstanceInfo(
    instance_id="py-bench-rate",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.5,
    api_key="ci-key",
)
return self._instance
""",
        wait_body="""
self._instance.hourly_cost_usd = -1.0
return "https://fake.invalid/v1"
""",
    )
    key = f"{provider.resolve()}:PyProvider"
    bench_calls: list[dict[str, Any]] = []
    rc = _run_python_command(
        "bench", tmp_path / "state.json", key, tmp_path, tmp_path / "m", monkeypatch, bench_calls
    )
    assert rc == 0
    assert len(bench_calls) == 1
    assert bench_calls[0]["hourly_rate_usd"] is None


# ---------------------------------------------------------------------------
# Review 7: the cleanup of an unpublished temporary state file runs outside the stop lock
# and is guaranteed from the moment the file exists, including on an interrupt.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("command", ["exec", "batch"])
def test_python_timer_can_terminate_during_failed_publish_cleanup(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    marker = tmp_path / "child.txt"
    sync = _install_provider_sync(monkeypatch)
    sync.fail_termination = RuntimeError("private-term")
    _install_fake_timer(monkeypatch, fire_intervals={1.0}, sync=sync)
    controllers = _capture_stop_controllers(monkeypatch)
    in_commit = _track_ready_commit(monkeypatch)
    provider = _write_provider(
        tmp_path / "p.py",
        default_instance_id="py-1",
        terminate_body=_sync_terminate_body(),
    )
    main_thread = threading.current_thread()
    state_flags: dict[str, Any] = {"replace_failed": False, "probed": False, "acquired": None}
    original_replace = os.replace
    original_discard = cli._discard_state_temp_file

    def _failing_replace(src: Any, dst: Any) -> None:
        if (
            threading.current_thread() is main_thread
            and in_commit["active"]
            and not state_flags["replace_failed"]
        ):
            state_flags["replace_failed"] = True
            raise OSError(errno.EIO, "simulated publish failure")
        original_replace(src, dst)

    def _probed_discard(path: Path) -> None:
        if (
            threading.current_thread() is main_thread
            and in_commit["active"]
            and not state_flags["probed"]
            and Path(path).name.startswith(".state.json.")
            and Path(path).name.endswith(".tmp")
        ):
            # The first cleanup of the unpublished ready file: the stop lock must be free.
            state_flags["probed"] = True
            assert len(controllers) == 1
            state_flags["acquired"] = _try_stop_lock_from_other_thread(controllers[0])
            if state_flags["acquired"]:
                # Let the timer start its stop and wait until it has failed (a failed
                # stop runs no removal hook, so it needs no lock this thread holds).
                sync.wait_entered.set()
                assert sync.timer_finished.wait(_WATCHDOG_SECONDS)
        original_discard(path)

    monkeypatch.setattr(os, "replace", _failing_replace)
    monkeypatch.setattr(cli, "_discard_state_temp_file", _probed_discard)
    key = f"{provider.resolve()}:PyProvider"
    rc = cli.main(_python_command_args(command, state, key, tmp_path, marker, "--max-runtime", "1"))
    if not sync.wait_entered.is_set():
        sync.wait_entered.set()
    sync.join_timers()
    assert state_flags["replace_failed"]
    assert state_flags["probed"]
    assert state_flags["acquired"] is True
    assert not sync.worker_errors
    assert rc == 1
    assert not marker.exists()
    assert sync.termination_ids == ["py-1"]
    saved = cli.load_state(state)["py-1"]
    assert saved["endpoint_url"] == ""
    assert saved["openai_base_url"] == ""
    assert saved["api_key"] is None
    assert list(tmp_path.glob(".state.json.*.tmp")) == []
    err = capsys.readouterr().err
    assert "termination of instance py-1 could not be confirmed" in err
    assert "private-term" not in err


def test_save_state_interrupt_before_replace_removes_prepared_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = tmp_path / "state.json"
    cli.save_state(state, {"a": {"instance_id": "a", "provider": "runpod"}})
    original_text = state.read_text(encoding="utf-8")

    def _interrupt(tmp_file: Path, state_file: Path) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_replace_state_file_unlocked", _interrupt)
    with pytest.raises(KeyboardInterrupt):
        cli.save_state(
            state,
            {
                "a": {"instance_id": "a", "provider": "runpod"},
                "b": {"instance_id": "b", "provider": "runpod", "api_key": "ci-key"},
            },
        )
    assert state.read_text(encoding="utf-8") == original_text
    assert list(tmp_path.glob(".state.json.*.tmp")) == []


@pytest.mark.parametrize("command", ["up", "exec"])
def test_python_interrupt_after_temp_prepare_before_publish_cleans_temp(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    marker = tmp_path / "child.txt"
    term_log = tmp_path / "term.log"
    provider = _write_provider(
        tmp_path / "p.py",
        default_instance_id="py-1",
        terminate_body=f"""
from pathlib import Path
with Path({str(term_log)!r}).open("a", encoding="utf-8") as handle:
    handle.write(str(instance_id) + "\\n")
""",
    )
    target = cli._python_commit_owned_record.__code__
    fired = {"done": False}

    def _local_trace(frame: Any, event: str, arg: Any) -> Any:
        # The first line of the ready commit that runs once the prepared temporary file
        # exists, i.e. right after it was handed back and before it is published.
        if event == "line" and not fired["done"] and list(tmp_path.glob(".state.json.*.tmp")):
            fired["done"] = True
            raise KeyboardInterrupt
        return _local_trace

    def _global_trace(frame: Any, event: str, arg: Any) -> Any:
        if frame.f_code is target:
            return _local_trace
        return None

    key = f"{provider.resolve()}:PyProvider"
    previous = sys.gettrace()
    sys.settrace(_global_trace)
    try:
        with pytest.raises(KeyboardInterrupt):
            cli.main(_python_command_args(command, state, key, tmp_path, marker))
    finally:
        sys.settrace(previous)
    assert fired["done"]
    assert not marker.exists()
    assert term_log.read_text(encoding="utf-8").splitlines() == ["py-1"]
    assert cli.load_state(state) == {}
    assert list(tmp_path.glob(".state.json.*.tmp")) == []


# ---------------------------------------------------------------------------
# Review 8: only a temporary file this process created is removed, and the state file
# and its temporary files keep one absolute path when the working directory changes.
# ---------------------------------------------------------------------------


def _fixed_token_names(monkeypatch: pytest.MonkeyPatch, names: list[str]) -> list[str]:
    """Make the temporary-name generator return ``names`` in order (then the last one)."""
    import secrets as secrets_module

    used: list[str] = []

    def _token_hex(nbytes: int | None = None) -> str:
        name = names[min(len(used), len(names) - 1)]
        used.append(name)
        return name

    monkeypatch.setattr(secrets_module, "token_hex", _token_hex)
    return used


def _run_temp_file_user(kind: str, state: Path) -> Any:
    if kind == "tmp":
        return cli.save_state(state, {"a": {"instance_id": "a", "provider": "runpod"}})
    return cli._state_writable_reason(state)


@pytest.mark.parametrize("kind", ["tmp", "probe"])
def test_exclusive_temp_file_open_failure_preserves_existing_candidate(
    kind: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = tmp_path / "state.json"
    existing = tmp_path / f".state.json.aaaaaaaa.{kind}"
    existing.write_text("someone else's file\n", encoding="utf-8")
    _fixed_token_names(monkeypatch, ["aaaaaaaa"])
    original_open = os.open

    def _open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if Path(path).name == existing.name:
            raise OSError(errno.EMFILE, "Too many open files")
        return original_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", _open)
    if kind == "tmp":
        with pytest.raises(OSError) as excinfo:
            _run_temp_file_user(kind, state)
        assert excinfo.value.errno == errno.EMFILE
    else:
        assert _run_temp_file_user(kind, state) == "Too many open files"
    assert existing.read_text(encoding="utf-8") == "someone else's file\n"
    assert not state.exists()


@pytest.mark.parametrize("kind", ["tmp", "probe"])
def test_exclusive_temp_file_interrupt_on_collision_preserves_existing_candidate(
    kind: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = tmp_path / "state.json"
    existing = tmp_path / f".state.json.aaaaaaaa.{kind}"
    existing.write_text("someone else's file\n", encoding="utf-8")
    _fixed_token_names(monkeypatch, ["aaaaaaaa", "bbbbbbbb"])
    target = cli._exclusive_temp_file.__wrapped__.__code__
    fired = {"collided": False, "done": False}

    def _local_trace(frame: Any, event: str, arg: Any) -> Any:
        # Interrupt once, at the first line that runs while the collision is handled.
        if event == "exception" and issubclass(arg[0], FileExistsError):
            fired["collided"] = True
        elif event == "line" and fired["collided"] and not fired["done"]:
            fired["done"] = True
            raise KeyboardInterrupt
        return _local_trace

    def _global_trace(frame: Any, event: str, arg: Any) -> Any:
        if frame.f_code is target:
            return _local_trace
        return None

    previous = sys.gettrace()
    sys.settrace(_global_trace)
    try:
        with pytest.raises(KeyboardInterrupt):
            _run_temp_file_user(kind, state)
    finally:
        sys.settrace(previous)
    assert fired["done"]
    assert existing.read_text(encoding="utf-8") == "someone else's file\n"
    assert sorted(path.name for path in tmp_path.glob(".state.json.*")) == [existing.name]
    assert not state.exists()


@pytest.mark.parametrize("kind", ["tmp", "probe"])
def test_exclusive_temp_file_collision_then_other_name_succeeds(
    kind: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = tmp_path / "state.json"
    existing = tmp_path / f".state.json.aaaaaaaa.{kind}"
    existing.write_text("someone else's file\n", encoding="utf-8")
    used = _fixed_token_names(monkeypatch, ["aaaaaaaa", "bbbbbbbb"])
    result = _run_temp_file_user(kind, state)
    assert used == ["aaaaaaaa", "bbbbbbbb"]
    assert existing.read_text(encoding="utf-8") == "someone else's file\n"
    assert not (tmp_path / f".state.json.bbbbbbbb.{kind}").exists()
    if kind == "tmp":
        assert result is None
        assert cli.load_state(state) == {"a": {"instance_id": "a", "provider": "runpod"}}
        assert stat.S_IMODE(state.stat().st_mode) == 0o600
    else:
        assert result is None
        assert not state.exists()


@pytest.mark.parametrize("kind", ["tmp", "probe"])
def test_exclusive_temp_file_all_names_collide_preserves_existing(
    kind: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = tmp_path / "state.json"
    existing = tmp_path / f".state.json.aaaaaaaa.{kind}"
    existing.write_text("someone else's file\n", encoding="utf-8")
    used = _fixed_token_names(monkeypatch, ["aaaaaaaa"])
    if kind == "tmp":
        with pytest.raises(FileExistsError):
            _run_temp_file_user(kind, state)
    else:
        assert _run_temp_file_user(kind, state) is not None
    assert len(used) == cli._TEMP_NAME_ATTEMPTS
    assert existing.read_text(encoding="utf-8") == "someone else's file\n"
    assert not state.exists()


def test_prepared_state_cleanup_uses_original_directory_after_chdir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    original_cwd = os.getcwd()
    try:
        os.chdir(dir_a)
        relative_state = Path("state.json")
        cli.save_state(relative_state, {"a": {"instance_id": "a", "provider": "runpod"}})
        original_text = (dir_a / "state.json").read_text(encoding="utf-8")

        def _move_then_interrupt(tmp_file: Path, state_file: Path) -> None:
            # Prepared but not yet published: the working directory changes, then an
            # interrupt arrives.
            os.chdir(dir_b)
            raise KeyboardInterrupt

        monkeypatch.setattr(cli, "_replace_state_file_unlocked", _move_then_interrupt)
        with pytest.raises(KeyboardInterrupt):
            cli.save_state(
                relative_state,
                {
                    "a": {"instance_id": "a", "provider": "runpod"},
                    "b": {"instance_id": "b", "provider": "runpod", "api_key": "ci-key"},
                },
            )
    finally:
        os.chdir(original_cwd)
    assert (dir_a / "state.json").read_text(encoding="utf-8") == original_text
    assert list(dir_a.glob(".state.json.*.tmp")) == []
    assert list(dir_b.iterdir()) == []


@pytest.mark.parametrize("command", ["exec", "batch"])
def test_python_timer_cleanup_keeps_original_state_directory(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    marker = tmp_path / "child.txt"
    sync = _install_provider_sync(monkeypatch)
    sync.fail_termination = RuntimeError("private-term")
    _install_fake_timer(monkeypatch, fire_intervals={1.0}, sync=sync)
    in_commit = _track_ready_commit(monkeypatch)
    provider = _write_provider(
        tmp_path / "p.py",
        default_instance_id="py-1",
        terminate_body=f"""
import os
os.chdir({str(dir_b)!r})
"""
        + _sync_terminate_body(),
    )
    main_thread = threading.current_thread()
    synced = {"done": False}
    original_fsync = os.fsync

    def _blocked_fsync(fd: int) -> None:
        if threading.current_thread() is main_thread and in_commit["active"] and not synced["done"]:
            # The ready record's temporary file is being synced: let the timer's stop
            # (which changes the working directory, then fails) finish first.
            synced["done"] = True
            sync.wait_entered.set()
            assert sync.timer_finished.wait(_WATCHDOG_SECONDS)
        original_fsync(fd)

    monkeypatch.setattr(os, "fsync", _blocked_fsync)
    key = f"{provider.resolve()}:PyProvider"
    original_cwd = os.getcwd()
    try:
        os.chdir(dir_a)
        rc = cli.main(
            _python_command_args(
                command, Path("state.json"), key, tmp_path, marker, "--max-runtime", "1"
            )
        )
        if not sync.wait_entered.is_set():
            sync.wait_entered.set()
        sync.join_timers()
    finally:
        os.chdir(original_cwd)
    assert synced["done"]
    assert not sync.worker_errors
    assert rc == 1
    assert not marker.exists()
    assert sync.termination_ids == ["py-1"]
    saved = cli.load_state(dir_a / "state.json")["py-1"]
    assert saved["endpoint_url"] == ""
    assert saved["api_key"] is None
    assert list(dir_a.glob(".state.json.*.tmp")) == []
    assert list(dir_b.iterdir()) == []


@pytest.mark.parametrize("command", ["up", "exec"])
def test_python_provider_chdir_keeps_state_in_original_directory(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    marker = tmp_path / "child.txt"
    term_log = tmp_path / "term.log"
    _install_fake_timer(monkeypatch)
    provider = _write_provider(
        tmp_path / "p.py",
        default_instance_id="py-1",
        wait_body=f"""
import os
os.chdir({str(dir_b)!r})
return "https://fake.invalid/v1"
""",
        terminate_body=f"""
from pathlib import Path
with Path({str(term_log)!r}).open("a", encoding="utf-8") as handle:
    handle.write(str(instance_id) + "\\n")
""",
    )
    key = f"{provider.resolve()}:PyProvider"
    original_cwd = os.getcwd()
    try:
        os.chdir(dir_a)
        # The provisional record is written before the provider changes the working
        # directory; the ready record and the removal after the stop come after it.
        rc = cli.main(_python_command_args(command, Path("state.json"), key, tmp_path, marker))
    finally:
        os.chdir(original_cwd)
    assert rc == 0
    assert list(dir_b.iterdir()) == []
    assert list(dir_a.glob(".state.json.*.tmp")) == []
    if command == "up":
        saved = cli.load_state(dir_a / "state.json")["py-1"]
        assert saved["endpoint_url"] == "https://fake.invalid/v1"
        assert not term_log.exists()
    else:
        assert marker.exists()
        assert term_log.read_text(encoding="utf-8").splitlines() == ["py-1"]
        assert cli.load_state(dir_a / "state.json") == {}


@pytest.mark.parametrize("kind", ["tmp", "probe"])
def test_exclusive_temp_file_interrupt_after_create_removes_own_file(
    kind: str,
    tmp_path: Path,
) -> None:
    state = tmp_path / "state.json"
    target = cli._exclusive_temp_file.__wrapped__.__code__
    fired = {"done": False}

    def _local_trace(frame: Any, event: str, arg: Any) -> Any:
        # Interrupt at the first line after os.open returned the new file's descriptor,
        # before its path is recorded as owned: the held descriptor proves the creation.
        temp = frame.f_locals.get("temp")
        if (
            event == "line"
            and not fired["done"]
            and temp is not None
            and temp.fd is not None
            and temp.path is None
        ):
            fired["done"] = True
            raise KeyboardInterrupt
        return _local_trace

    def _global_trace(frame: Any, event: str, arg: Any) -> Any:
        if frame.f_code is target:
            return _local_trace
        return None

    previous = sys.gettrace()
    sys.settrace(_global_trace)
    try:
        with pytest.raises(KeyboardInterrupt):
            _run_temp_file_user(kind, state)
    finally:
        sys.settrace(previous)
    assert fired["done"]
    assert list(tmp_path.glob(".state.json.*")) == []
    assert not state.exists()


# ---------------------------------------------------------------------------
# Review 9: Python flows fix the state path before any user code runs; built-in and
# command flows keep the path as given, as on main (a relative path follows a renamed
# working directory); since review 10 the shared state operations also take it as given.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("where", ["module", "init", "secret_env_names"])
@pytest.mark.parametrize("command", ["exec", "batch"])
def test_python_provider_chdir_before_provision_keeps_original_state_directory(
    command: str,
    where: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    (dir_a / "state.json").write_text("{}\n", encoding="utf-8")
    cli.save_state(
        dir_b / "state.json",
        {"py-1": {"instance_id": "py-1", "provider": "runpod", "api_key": "other-key"}},
    )
    b_before = (dir_b / "state.json").read_bytes()
    marker = tmp_path / "child.txt"
    term_log = tmp_path / "term.log"
    _install_fake_timer(monkeypatch)
    move = f"os.chdir({str(dir_b)!r})"
    kwargs: dict[str, Any] = {}
    if where == "module":
        kwargs["top_level"] = move
    elif where == "init":
        kwargs["class_members"] = f"""
def __init__(self):
    {move}
"""
    else:
        kwargs["class_members"] = f"""
def secret_env_names(self):
    {move}
    return ()
"""
    provider = _write_provider(
        tmp_path / f"p_{command}_{where}.py",
        default_instance_id="py-1",
        terminate_body=f"""
from pathlib import Path
with Path({str(term_log)!r}).open("a", encoding="utf-8") as handle:
    handle.write(str(instance_id) + "\\n")
""",
        **kwargs,
    )
    key = f"{provider.resolve()}:PyProvider"
    original_cwd = os.getcwd()
    try:
        os.chdir(dir_a)
        rc = cli.main(_python_command_args(command, Path("state.json"), key, tmp_path, marker))
    finally:
        os.chdir(original_cwd)
    if where == "secret_env_names":
        # Review 18 (design v21): Python providers cannot override secret_env_names();
        # the class is refused before any of its methods runs.
        assert rc == 2
        assert not marker.exists()
        assert not term_log.exists()
    else:
        assert rc == 0
        assert marker.exists()
        assert term_log.read_text(encoding="utf-8").splitlines() == ["py-1"]
    assert cli.load_state(dir_a / "state.json") == {}
    assert list(dir_a.glob(".state.json.*.tmp")) == []
    assert (dir_b / "state.json").read_bytes() == b_before


class _RenamingRunPod:
    """A built-in-style fake whose terminate renames the working directory (no chdir)."""

    def __init__(self, rename: Any) -> None:
        self.rename = rename
        self.terminated_ids: list[str] = []

    def terminate(self, instance_id: str) -> None:
        self.terminated_ids.append(instance_id)
        self.rename()


def _runpod_record(instance_id: str, api_key: str = "ci-key") -> dict[str, Any]:
    return {
        "instance_id": instance_id,
        "provider": "runpod",
        "endpoint_url": f"https://{instance_id}-8000.proxy.runpod.net",
        "openai_base_url": f"https://{instance_id}-8000.proxy.runpod.net/v1",
        "api_key": api_key,
        "model_config": "qwen3.8-27b",
        "gpu_type": "gpu-test",
        "hourly_cost_usd": 0.1,
        "created_at": "2026-12-23T00:00:00+00:00",
    }


@pytest.mark.parametrize("recreate_old_path", [False, True])
def test_down_relative_state_follows_renamed_working_directory(
    recreate_old_path: bool,
    tmp_path: Path,
) -> None:
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    cli.save_state(
        dir_a / "state.json",
        {"pod-1": _runpod_record("pod-1"), "pod-2": _runpod_record("pod-2")},
    )
    other_record = _runpod_record("pod-1", api_key="other-project-key")

    def _rename() -> None:
        # Another process renames the working directory while the stop is in flight.
        os.rename(dir_a, dir_b)
        if recreate_old_path:
            dir_a.mkdir()
            cli.save_state(dir_a / "state.json", {"pod-1": other_record})

    fake = _RenamingRunPod(_rename)
    original_cwd = os.getcwd()
    try:
        os.chdir(dir_a)
        rc = cli.main(
            ["--state-file", "state.json", "down", "pod-1"],
            provider_factory=lambda **_: fake,
        )
    finally:
        os.chdir(original_cwd)
    assert rc == 0
    assert fake.terminated_ids == ["pod-1"]
    assert cli.load_state(dir_b / "state.json") == {"pod-2": _runpod_record("pod-2")}
    if recreate_old_path:
        assert cli.load_state(dir_a / "state.json") == {"pod-1": other_record}
        assert sorted(path.name for path in dir_a.iterdir()) == ["state.json", "state.json.lock"]
    else:
        assert not dir_a.exists()


def test_exec_reuse_relative_state_follows_renamed_working_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    cli.save_state(dir_a / "state.json", {"pod-1": _runpod_record("pod-1")})
    seen: dict[str, Any] = {}

    def _child(cmd_argv: Any, child_env: Any) -> int:
        # The claim is held while the child runs; then the working directory is renamed.
        seen["claimed"] = cli.load_state(dir_a / "state.json")["pod-1"].get("in_use_by")
        os.rename(dir_a, dir_b)
        return 0

    monkeypatch.setattr(cli, "_run_child_process", _child)
    original_cwd = os.getcwd()
    try:
        os.chdir(dir_a)
        rc = cli.main(
            ["--state-file", "state.json", "exec", "--reuse", "--", "true"],
            provider_factory=lambda **_: _RenamingRunPod(lambda: None),
        )
    finally:
        os.chdir(original_cwd)
    assert rc == 0
    assert seen["claimed"] == "exec"
    record = cli.load_state(dir_b / "state.json")["pod-1"]
    assert "in_use_by" not in record
    assert "in_use_pid" not in record
    assert not dir_a.exists()


# ---------------------------------------------------------------------------
# Review 10: shared state operations use the path as given (as on main), so a lock that
# was opened before a rename and the file read after it stay in the same directory.
# ---------------------------------------------------------------------------


def _rename_on_first_exclusive_lock(
    monkeypatch: pytest.MonkeyPatch,
    renames: list[tuple[Path, Path]],
) -> dict[str, int]:
    """Run ``renames`` once, right before the first exclusive flock (the lock file is open)."""
    import fcntl

    original_flock = fcntl.flock
    calls = {"exclusive": 0}

    def _flock(fd: Any, operation: int) -> Any:
        if operation & fcntl.LOCK_EX:
            calls["exclusive"] += 1
            if calls["exclusive"] == 1:
                for source, target in renames:
                    os.rename(source, target)
        return original_flock(fd, operation)

    monkeypatch.setattr(fcntl, "flock", _flock)
    return calls


def test_down_all_rename_while_waiting_for_state_lock_never_stops_other_project(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_c = tmp_path / "c"
    dir_a.mkdir()
    dir_c.mkdir()
    cli.save_state(dir_a / "state.json", {"pod-A": _runpod_record("pod-A")})
    cli.save_state(dir_c / "state.json", {"pod-C": _runpod_record("pod-C", api_key="c-key")})
    c_before = (dir_c / "state.json").read_bytes()
    calls = _rename_on_first_exclusive_lock(monkeypatch, [(dir_a, dir_b), (dir_c, dir_a)])
    fake = _RenamingRunPod(lambda: None)
    original_cwd = os.getcwd()
    try:
        os.chdir(dir_a)
        rc = cli.main(
            ["--state-file", "state.json", "down", "--all"],
            provider_factory=lambda **_: fake,
        )
    finally:
        os.chdir(original_cwd)
    assert calls["exclusive"] >= 1
    assert "pod-C" not in fake.terminated_ids
    assert (dir_a / "state.json").read_bytes() == c_before
    assert fake.terminated_ids == ["pod-A"]
    assert rc == 0
    assert cli.load_state(dir_b / "state.json") == {}


def test_exec_reuse_rename_while_waiting_for_lock_never_claims_other_project(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_c = tmp_path / "c"
    dir_a.mkdir()
    dir_c.mkdir()
    cli.save_state(dir_a / "state.json", {"pod-A": _runpod_record("pod-A", api_key="a-key")})
    cli.save_state(dir_c / "state.json", {"pod-C": _runpod_record("pod-C", api_key="c-key")})
    b_before = (dir_a / "state.json").read_bytes()
    c_before = (dir_c / "state.json").read_bytes()
    seen: dict[str, Any] = {}

    def _child(cmd_argv: Any, child_env: Any) -> int:
        seen["env"] = dict(child_env)
        seen["claimed"] = cli.load_state(dir_b / "state.json")["pod-A"].get("in_use_by")
        return 0

    monkeypatch.setattr(cli, "_run_child_process", _child)
    # After the rename the claim's nested state read can conflict only with the lock this
    # process already holds (as on main); fail that attempt at once instead of after the
    # 30-second limit. No other process takes the lock, so the result does not depend on
    # timing.
    monkeypatch.setattr(cli, "STATE_LOCK_TIMEOUT_SECONDS", 0.0)
    calls = _rename_on_first_exclusive_lock(monkeypatch, [(dir_a, dir_b), (dir_c, dir_a)])
    original_cwd = os.getcwd()
    try:
        os.chdir(dir_a)
        rc = cli.main(
            ["--state-file", "state.json", "exec", "--reuse", "--", "true"],
            provider_factory=lambda **_: _RenamingRunPod(lambda: None),
        )
    finally:
        os.chdir(original_cwd)
    assert calls["exclusive"] >= 1
    # The other project's record is never claimed and its endpoint and key never reach
    # a child: either the original project is used or the command fails safely.
    assert (dir_a / "state.json").read_bytes() == c_before
    if "env" in seen:
        values = list(seen["env"].values())
        assert "c-key" not in values
        assert not any("pod-C" in str(value) for value in values)
        assert "a-key" in values
        assert seen["claimed"] == "exec"
        assert rc == 0
        record = cli.load_state(dir_b / "state.json")["pod-A"]
        assert "in_use_by" not in record
        assert "in_use_pid" not in record
    else:
        assert rc == 2
        assert (dir_b / "state.json").read_bytes() == b_before


# ---------------------------------------------------------------------------
# Review 12: with a relative COMMANDINFER_CONFIG_DIR, the secret_env names declared only
# in provider definition YAML are read before a Python provider's code runs, so a
# working-directory change by that code cannot drop them from the child environment.
# ---------------------------------------------------------------------------

_YAML_ONLY_SECRET = "MY_CONTROL_TOKEN"
_PLAIN_VARIABLE = "MY_PLAIN_SETTING"


def _relative_config_with_yaml_secret(
    dir_a: Path,
    provider: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_dir = dir_a / "cfg"
    yaml_dir = config_dir / "providers"
    yaml_dir.mkdir(parents=True)
    _write_yaml_definition(
        config_dir,
        "my-py",
        path=str(provider),
        extra_yaml=f"secret_env:\n  - {_YAML_ONLY_SECRET}\n",
    )
    # Relative to the working directory A; the provider's code later moves to B.
    monkeypatch.setenv("COMMANDINFER_CONFIG_DIR", "cfg")
    monkeypatch.setenv(_YAML_ONLY_SECRET, "yaml-only-secret-value")
    monkeypatch.setenv(_PLAIN_VARIABLE, "plain-value")
    monkeypatch.setattr(batch, "check_vllm_health", lambda *a, **kw: True)
    monkeypatch.setattr(batch, "fetch_vllm_metrics", lambda *a, **kw: None)


def _env_dump_args(command: str, tmp_path: Path, dump: Path, *head: str) -> list[str]:
    script = (
        "import json, os; "
        f"open({str(dump)!r}, 'w').write(json.dumps("
        f"{{k: os.environ.get(k) for k in ({_YAML_ONLY_SECRET!r}, {_PLAIN_VARIABLE!r})}}))"
    )
    if command == "exec":
        return [*head, "--", sys.executable, "-c", script]
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(
        json.dumps({"id": "t1", "cmd": [sys.executable, "-c", script]}) + "\n",
        encoding="utf-8",
    )
    return [
        *head,
        "--tasks",
        str(tasks),
        "--output-dir",
        str(tmp_path / "out"),
        "--concurrency",
        "1",
    ]


def _assert_yaml_secret_stripped(dump: Path) -> None:
    seen = json.loads(dump.read_text(encoding="utf-8"))
    assert seen[_YAML_ONLY_SECRET] is None
    assert seen[_PLAIN_VARIABLE] == "plain-value"


@pytest.mark.parametrize("command", ["exec", "batch"])
def test_python_chdir_preserves_yaml_secret_env_with_relative_config_dir(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    dump = tmp_path / "child-env.json"
    term_log = tmp_path / "term.log"
    _install_fake_timer(monkeypatch)
    provider = _write_provider(
        tmp_path / "p.py",
        default_instance_id="py-1",
        wait_body=f"""
import os
os.chdir({str(dir_b)!r})
return "https://fake.invalid/v1"
""",
        terminate_body=f"""
from pathlib import Path
with Path({str(term_log)!r}).open("a", encoding="utf-8") as handle:
    handle.write(str(instance_id) + "\\n")
""",
    )
    _relative_config_with_yaml_secret(dir_a, provider, monkeypatch)
    original_cwd = os.getcwd()
    try:
        os.chdir(dir_a)
        rc = cli.main(
            _env_dump_args(
                command,
                tmp_path,
                dump,
                "--state-file",
                "state.json",
                command,
                "--provider",
                "my-py",
                "--config",
                "qwen3.8-27b",
            )
        )
    finally:
        os.chdir(original_cwd)
    assert rc == 0
    _assert_yaml_secret_stripped(dump)
    assert term_log.read_text(encoding="utf-8").splitlines() == ["py-1"]
    assert cli.load_state(dir_a / "state.json") == {}
    assert list(dir_a.glob(".state.json.*.tmp")) == []
    assert list(dir_b.iterdir()) == []


@pytest.mark.parametrize("command", ["exec", "batch"])
def test_python_reuse_chdir_preserves_yaml_secret_env_with_relative_config_dir(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    dump = tmp_path / "child-env.json"
    provider = _write_provider(
        tmp_path / "p.py",
        top_level=f"os.chdir({str(dir_b)!r})",
    )
    _relative_config_with_yaml_secret(dir_a, provider, monkeypatch)
    cli.save_state(dir_a / "state.json", {"py-rec-1": _direct_record("my-py")})
    original_cwd = os.getcwd()
    try:
        os.chdir(dir_a)
        rc = cli.main(
            _env_dump_args(
                command,
                tmp_path,
                dump,
                "--state-file",
                "state.json",
                command,
                "--reuse",
                "--provider",
                "my-py",
            )
        )
    finally:
        os.chdir(original_cwd)
    assert rc == 0
    _assert_yaml_secret_stripped(dump)
    record = cli.load_state(dir_a / "state.json")["py-rec-1"]
    assert "in_use_by" not in record
    assert "in_use_pid" not in record
    assert list(dir_b.iterdir()) == []


# ---------------------------------------------------------------------------
# Review 13: moving the working directory inside provider code is not supported (design
# v18 section 9), and CommandInfer returns to the original folder after every call into
# a Python provider's code, including when the call raises.
# ---------------------------------------------------------------------------


def _same_directory(left: str | Path, right: Path) -> bool:
    return os.path.samefile(left, right)


@pytest.mark.parametrize("raises", [False, True])
@pytest.mark.parametrize("where", ["module", "provision", "wait_until_ready", "terminate"])
def test_python_provider_chdir_is_restored_after_each_call(
    where: str,
    raises: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    child_cwd = tmp_path / "child-cwd.txt"
    term_log = tmp_path / "term.log"
    _install_fake_timer(monkeypatch)
    move = f"os.chdir({str(dir_b)!r})"
    if raises:
        move += "\nraise RuntimeError('provider failure')"
    log_stop = f"""
from pathlib import Path
with Path({str(term_log)!r}).open("a", encoding="utf-8") as handle:
    handle.write(str(instance_id) + "\\n")
"""
    kwargs: dict[str, Any] = {"default_instance_id": "py-1", "terminate_body": log_stop}
    if where == "module":
        kwargs["top_level"] = move
    elif where == "provision":
        kwargs["provision_body"] = (
            move
            + """
return InstanceInfo(
    instance_id="py-1",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.1,
    api_key="ci-infer-key",
    volume_id=volume_id,
    status=InstanceStatus.STARTING,
)"""
        )
    elif where == "wait_until_ready":
        kwargs["wait_body"] = move + '\nreturn "https://fake.invalid/v1"'
    else:
        kwargs["terminate_body"] = log_stop + move
    provider = _write_provider(tmp_path / f"p_{where}_{raises}.py", **kwargs)
    key = f"{provider.resolve()}:PyProvider"
    original_cwd = os.getcwd()
    try:
        os.chdir(dir_a)
        rc = cli.main(
            [
                "--state-file",
                "state.json",
                "exec",
                "--provider",
                key,
                "--config",
                "qwen3.8-27b",
                "--",
                sys.executable,
                "-c",
                f"import os; open({str(child_cwd)!r}, 'w').write(os.getcwd())",
            ]
        )
        # Checked before the test restores the working directory itself.
        cwd_after = os.getcwd()
    finally:
        os.chdir(original_cwd)
    assert _same_directory(cwd_after, dir_a)
    assert list(dir_b.iterdir()) == []
    if where == "module" and raises:
        assert rc == 2
        assert not child_cwd.exists()
        assert not term_log.exists()
        return
    if where == "provision" and raises:
        assert rc != 0
        assert not child_cwd.exists()
        assert not term_log.exists()
        return
    # A provisioned instance is always stopped once.
    assert term_log.read_text(encoding="utf-8").splitlines() == ["py-1"]
    if where == "wait_until_ready" and raises:
        assert rc != 0
        assert not child_cwd.exists()
        assert cli.load_state(dir_a / "state.json") == {}
        return
    # The child command runs in the original folder.
    assert _same_directory(child_cwd.read_text(encoding="utf-8"), dir_a)
    if where == "terminate" and raises:
        assert rc == 1
        assert set(cli.load_state(dir_a / "state.json")) == {"py-1"}
    else:
        assert rc == 0
        assert cli.load_state(dir_a / "state.json") == {}


def test_mixed_down_all_chdir_uses_original_control_command_directory(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
) -> None:
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    a_log = tmp_path / "a-control.log"
    b_log = tmp_path / "b-control.log"
    py_log = tmp_path / "py-term.log"
    for directory, log, status in ((dir_a, a_log, "terminated"), (dir_b, b_log, "not_found")):
        (directory / "control.py").write_text(
            "import json, sys\n"
            f"open({str(log)!r}, 'a', encoding='utf-8').write(sys.argv[1] + '\\n')\n"
            "if sys.argv[1] == 'status':\n"
            f"    print(json.dumps({{'status': {status!r}}}))\n",
            encoding="utf-8",
        )
    # A relative control script: it is found through the working directory.
    _write_command_definition(
        isolate_commandinfer_config_dir,
        "mycmd",
        extra={
            "provision": [sys.executable, "control.py", "provision"],
            "status": [sys.executable, "control.py", "status"],
            "terminate": [sys.executable, "control.py", "terminate"],
        },
    )
    provider = _write_provider(
        tmp_path / "p.py",
        top_level=f"os.chdir({str(dir_b)!r})",
        terminate_body=f"""
from pathlib import Path
with Path({str(py_log)!r}).open("a", encoding="utf-8") as handle:
    handle.write(str(instance_id) + "\\n")
""",
    )
    _write_yaml_definition(isolate_commandinfer_config_dir, "my-py", path=str(provider))
    cli.save_state(
        dir_a / "state.json",
        {
            "c-1": _direct_record("command:mycmd", instance_id="c-1"),
            "py-1": _direct_record("my-py", instance_id="py-1"),
        },
    )
    original_cwd = os.getcwd()
    try:
        os.chdir(dir_a)
        rc = cli.main(["--state-file", "state.json", "down", "--all"])
    finally:
        os.chdir(original_cwd)
    assert rc == 0
    assert a_log.read_text(encoding="utf-8").splitlines().count("terminate") == 1
    assert not b_log.exists()
    assert py_log.read_text(encoding="utf-8").splitlines() == ["py-1"]
    assert cli.load_state(dir_a / "state.json") == {}


@pytest.mark.parametrize("where", ["provision", "wait_until_ready"])
def test_python_up_chdir_is_restored_after_provider_calls(
    where: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    _install_fake_timer(monkeypatch)
    move = f"os.chdir({str(dir_b)!r})"
    kwargs: dict[str, Any] = {"default_instance_id": "py-1"}
    if where == "provision":
        kwargs["provision_body"] = (
            move
            + """
return InstanceInfo(
    instance_id="py-1",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.1,
    api_key="ci-infer-key",
    volume_id=volume_id,
    status=InstanceStatus.STARTING,
)"""
        )
    else:
        kwargs["wait_body"] = move + '\nreturn "https://fake.invalid/v1"'
    provider = _write_provider(tmp_path / f"p_up_{where}.py", **kwargs)
    key = f"{provider.resolve()}:PyProvider"
    original_cwd = os.getcwd()
    try:
        os.chdir(dir_a)
        rc = cli.main(
            ["--state-file", "state.json", "up", "--provider", key, "--config", "qwen3.8-27b"]
        )
        cwd_after = os.getcwd()
    finally:
        os.chdir(original_cwd)
    assert rc == 0
    assert _same_directory(cwd_after, dir_a)
    assert list(dir_b.iterdir()) == []
    saved = cli.load_state(dir_a / "state.json")["py-1"]
    assert saved["endpoint_url"] == "https://fake.invalid/v1"


def test_mixed_down_all_chdir_strips_other_yaml_secrets_from_control_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    dump = tmp_path / "control-env.jsonl"
    script = tmp_path / "control.py"
    script.write_text(
        "import json, os, sys\n"
        f"open({str(dump)!r}, 'a', encoding='utf-8').write(json.dumps([sys.argv[1], "
        f"os.environ.get({_YAML_ONLY_SECRET!r}), os.environ.get({_PLAIN_VARIABLE!r})]) + '\\n')\n"
        "if sys.argv[1] == 'status':\n"
        "    print(json.dumps({'status': 'terminated'}))\n",
        encoding="utf-8",
    )
    provider = _write_provider(tmp_path / "p.py", top_level=f"os.chdir({str(dir_b)!r})")
    # my-py.yaml (relative config folder) declares the secret; mycmd.yaml does not.
    _relative_config_with_yaml_secret(dir_a, provider, monkeypatch)
    _write_command_definition(
        dir_a / "cfg",
        "mycmd",
        extra={
            "provision": [sys.executable, str(script), "provision"],
            "status": [sys.executable, str(script), "status"],
            "terminate": [sys.executable, str(script), "terminate"],
        },
    )
    cli.save_state(
        dir_a / "state.json",
        {
            "c-1": _direct_record("command:mycmd", instance_id="c-1"),
            "py-1": _direct_record("my-py", instance_id="py-1"),
        },
    )
    original_cwd = os.getcwd()
    try:
        os.chdir(dir_a)
        rc = cli.main(["--state-file", "state.json", "down", "--all"])
    finally:
        os.chdir(original_cwd)
    assert rc == 0
    rows = [json.loads(line) for line in dump.read_text(encoding="utf-8").splitlines()]
    assert [row[0] for row in rows] == ["terminate", "status"]
    assert all(row[1] is None and row[2] == "plain-value" for row in rows)
    assert cli.load_state(dir_a / "state.json") == {}
    assert list(dir_b.iterdir()) == []


def test_restore_working_directory_warns_and_continues_when_return_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from commandinfer.providers import base as base_module

    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()

    def _fail_fchdir(fd: int) -> None:
        raise PermissionError(errno.EACCES, "denied")

    original_cwd = os.getcwd()
    try:
        os.chdir(dir_a)
        monkeypatch.setattr(base_module.os, "fchdir", _fail_fchdir)
        with base_module.restore_working_directory():
            os.chdir(dir_b)
        cwd_after = os.getcwd()
    finally:
        monkeypatch.undo()
        os.chdir(original_cwd)
    assert _same_directory(cwd_after, dir_b)
    err = capsys.readouterr().err
    assert err.count("WARNING: could not return to the working directory") == 1
    assert "PermissionError" in err


# ---------------------------------------------------------------------------
# Review 14: an interrupt while the working directory is restored right after
# provision() is held until the instance is owned, then the normal stop handles it; and
# one-time iterators cannot hide declared secret variable names.
# ---------------------------------------------------------------------------

_FLAG_MODULE = "_commandinfer_test_provision_flag"


def _interrupt_first_restore_after_provision(
    monkeypatch: pytest.MonkeyPatch,
    *,
    change_id_to: str | None = None,
) -> dict[str, Any]:
    import types

    flag: dict[str, Any] = {"provisioned": False, "fired": 0, "info": None}
    module = types.ModuleType(_FLAG_MODULE)
    module.flag = flag  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, _FLAG_MODULE, module)
    original_fchdir = os.fchdir

    def _fchdir(fd: int) -> None:
        if flag["provisioned"] and not flag["fired"]:
            # The first restore after provision() returned: interrupt it once, after the
            # provider changed the returned instance's ID (when asked to).
            flag["fired"] += 1
            if change_id_to is not None:
                flag["info"].instance_id = change_id_to
            raise KeyboardInterrupt
        original_fchdir(fd)

    monkeypatch.setattr(os, "fchdir", _fchdir)
    return flag


def _flagging_provider(
    tmp_path: Path,
    term_log: Path,
    wait_log: Path,
    instance_id: str = "py-1",
) -> Path:
    return _write_provider(
        tmp_path / "p.py",
        provision_body=f"""
import {_FLAG_MODULE} as _flag_module
info = InstanceInfo(
    instance_id={instance_id!r},
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.1,
    api_key="ci-infer-key",
    volume_id=volume_id,
    status=InstanceStatus.STARTING,
)
_flag_module.flag["info"] = info
_flag_module.flag["provisioned"] = True
return info
""",
        wait_body=f"""
from pathlib import Path
Path({str(wait_log)!r}).open("a", encoding="utf-8").write("wait\\n")
return "https://fake.invalid/v1"
""",
        terminate_body=f"""
from pathlib import Path
with Path({str(term_log)!r}).open("a", encoding="utf-8") as handle:
    handle.write(str(instance_id) + "\\n")
""",
    )


def _run_flagged_command(command: str, key: str, tmp_path: Path, marker: Path) -> int:
    if command == "bench":
        return eval_throughput.main(
            [
                "--provider",
                key,
                "--provision",
                "--config",
                "qwen3.8-27b",
                "--concurrency",
                "1",
                "--num-requests",
                "1",
            ]
        )
    return cli.main(_python_command_args(command, tmp_path / "state.json", key, tmp_path, marker))


@pytest.mark.parametrize("command", ["up", "exec", "batch", "bench"])
def test_python_interrupt_during_cwd_restore_after_provision_still_terminates(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    term_log = tmp_path / "term.log"
    wait_log = tmp_path / "wait.log"
    marker = tmp_path / "child.txt"
    _install_fake_timer(monkeypatch)
    bench_calls: list[Any] = []

    async def _fake_run_benchmark(**kwargs: Any) -> Any:
        bench_calls.append(kwargs)
        raise AssertionError("benchmark must not run")

    monkeypatch.setattr(eval_throughput, "run_benchmark", _fake_run_benchmark)
    key = f"{_flagging_provider(tmp_path, term_log, wait_log).resolve()}:PyProvider"
    flag = _interrupt_first_restore_after_provision(monkeypatch)
    with pytest.raises(KeyboardInterrupt):
        _run_flagged_command(command, key, tmp_path, marker)
    assert flag["fired"] == 1
    assert term_log.read_text(encoding="utf-8").splitlines() == ["py-1"]
    assert not wait_log.exists()
    assert not marker.exists()
    assert bench_calls == []
    if command != "bench":
        assert cli.load_state(tmp_path / "state.json") == {}


@pytest.mark.parametrize("command", ["up", "exec", "batch"])
def test_python_interrupt_during_cwd_restore_after_provision_collision_never_stops(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    term_log = tmp_path / "term.log"
    wait_log = tmp_path / "wait.log"
    marker = tmp_path / "child.txt"
    _install_fake_timer(monkeypatch)
    state = tmp_path / "state.json"
    cli.save_state(state, {"py-1": _runpod_record("py-1", api_key="other-key")})
    before = state.read_bytes()
    key = f"{_flagging_provider(tmp_path, term_log, wait_log).resolve()}:PyProvider"
    flag = _interrupt_first_restore_after_provision(monkeypatch)
    with pytest.raises(KeyboardInterrupt):
        _run_flagged_command(command, key, tmp_path, marker)
    assert flag["fired"] == 1
    assert not term_log.exists()
    assert not wait_log.exists()
    assert not marker.exists()
    assert state.read_bytes() == before


_ITERATOR_SECRET = "MY_ITER_TOKEN"


@pytest.mark.parametrize("command", ["check", "exec", "batch"])
def test_python_iterator_capability_secrets_rejected_before_start(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    prov_log = tmp_path / "prov.log"
    marker = tmp_path / "child.txt"
    provider = _write_provider(
        tmp_path / "p.py",
        capabilities=(
            "ProviderCapabilities(billing=True, managed_lifecycle=True, "
            f"secret_env=(name for name in [{_ITERATOR_SECRET!r}]))"
        ),
        provision_body=f"""
from pathlib import Path
Path({str(prov_log)!r}).open("a", encoding="utf-8").write("prov\\n")
raise AssertionError("provision must not run")
""",
    )
    key = f"{provider.resolve()}:PyProvider"
    if command == "check":
        rc = cli.main(["provider", "check", key])
    else:
        rc = cli.main(_python_command_args(command, tmp_path / "state.json", key, tmp_path, marker))
    assert rc == 2
    assert "one-time iterator" in capsys.readouterr().err
    assert not prov_log.exists()
    assert not marker.exists()


@pytest.mark.parametrize("container", ["tuple", "list"])
@pytest.mark.parametrize("command", ["exec", "batch"])
def test_python_collection_capability_secrets_are_stripped(
    command: str,
    container: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dump = tmp_path / "child-env.json"
    _install_fake_timer(monkeypatch)
    monkeypatch.setattr(batch, "check_vllm_health", lambda *a, **kw: True)
    monkeypatch.setattr(batch, "fetch_vllm_metrics", lambda *a, **kw: None)
    monkeypatch.setenv(_ITERATOR_SECRET, "iter-secret-value")
    monkeypatch.setenv(_PLAIN_VARIABLE, "plain-value")
    names = f"({_ITERATOR_SECRET!r},)" if container == "tuple" else f"[{_ITERATOR_SECRET!r}]"
    provider = _write_provider(
        tmp_path / "p.py",
        capabilities=(
            f"ProviderCapabilities(billing=True, managed_lifecycle=True, secret_env={names})"
        ),
    )
    key = f"{provider.resolve()}:PyProvider"
    script = (
        "import json, os; "
        f"open({str(dump)!r}, 'w').write(json.dumps("
        f"[os.environ.get({_ITERATOR_SECRET!r}), os.environ.get({_PLAIN_VARIABLE!r})]))"
    )
    common = ["--state-file", str(tmp_path / "state.json"), command, "--provider", key]
    common += ["--config", "qwen3.8-27b"]
    if command == "exec":
        argv = [*common, "--", sys.executable, "-c", script]
    else:
        tasks = tmp_path / "tasks.jsonl"
        tasks.write_text(
            json.dumps({"id": "t1", "cmd": [sys.executable, "-c", script]}) + "\n",
            encoding="utf-8",
        )
        argv = [*common, "--tasks", str(tasks), "--output-dir", str(tmp_path / "out")]
        argv += ["--concurrency", "1"]
    assert cli.main(argv) == 0
    assert json.loads(dump.read_text(encoding="utf-8")) == [None, "plain-value"]


@pytest.mark.parametrize("command", ["exec", "batch"])
def test_python_one_time_iterator_from_secret_env_names_rejected_before_start(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Review 18 (design v21): Python providers cannot override secret_env_names(), so
    # this provider is refused at the class check (exit 2) and nothing runs.
    term_log = tmp_path / "term.log"
    prov_log = tmp_path / "prov.log"
    marker = tmp_path / "child.txt"
    _install_fake_timer(monkeypatch)
    provider = _write_provider(
        tmp_path / "p.py",
        default_instance_id="py-1",
        class_members=f"""
def secret_env_names(self):
    yield {_ITERATOR_SECRET!r}
""",
        provision_body=f"""
from pathlib import Path
Path({str(prov_log)!r}).open("a", encoding="utf-8").write("prov\\n")
raise AssertionError("provision must not run")
""",
        terminate_body=f"""
from pathlib import Path
with Path({str(term_log)!r}).open("a", encoding="utf-8") as handle:
    handle.write(str(instance_id) + "\\n")
""",
    )
    key = f"{provider.resolve()}:PyProvider"
    rc = cli.main(_python_command_args(command, tmp_path / "state.json", key, tmp_path, marker))
    assert rc == 2
    assert _OVERRIDE_REJECTED in capsys.readouterr().err
    assert not marker.exists()
    # Rejected before the start: nothing provisioned, nothing stopped.
    assert not prov_log.exists()
    assert not term_log.exists()


def test_python_up_subclass_from_cli_args_still_restores_working_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    _install_fake_timer(monkeypatch)
    provider = _write_provider(
        tmp_path / "p.py",
        default_instance_id="py-1",
        class_members="""
@classmethod
def from_cli_args(cls, args, **common):
    return _Moving()
""",
    )
    # A subclass defined after the loaded class; from_cli_args returns an instance of it.
    with provider.open("a", encoding="utf-8") as handle:
        handle.write(
            textwrap.dedent(
                f"""
                class _Moving(PyProvider):
                    def wait_until_ready(self, instance_id, timeout=180):
                        os.chdir({str(dir_b)!r})
                        return "https://fake.invalid/v1"
                """
            )
        )
    key = f"{provider.resolve()}:PyProvider"
    original_cwd = os.getcwd()
    try:
        os.chdir(dir_a)
        rc = cli.main(
            ["--state-file", "state.json", "up", "--provider", key, "--config", "qwen3.8-27b"]
        )
        cwd_after = os.getcwd()
    finally:
        os.chdir(original_cwd)
    assert rc == 0
    assert _same_directory(cwd_after, dir_a)
    assert cli.load_state(dir_a / "state.json")["py-1"]["endpoint_url"] == (
        "https://fake.invalid/v1"
    )


def test_restore_working_directory_warns_when_directory_cannot_be_saved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from commandinfer.providers import base as base_module

    def _fail_open(*args: Any, **kwargs: Any) -> int:
        raise PermissionError(errno.EACCES, "denied")

    def _fail_getcwd() -> str:
        raise FileNotFoundError(errno.ENOENT, "gone")

    ran: list[str] = []
    original_cwd = os.getcwd()
    try:
        monkeypatch.setattr(base_module.os, "open", _fail_open)
        monkeypatch.setattr(base_module.os, "getcwd", _fail_getcwd)
        with base_module.restore_working_directory():
            ran.append("code")
    finally:
        monkeypatch.undo()
        os.chdir(original_cwd)
    assert ran == ["code"]
    err = capsys.readouterr().err
    assert err.count("WARNING: could not save the working directory") == 1
    assert "FileNotFoundError" in err


# ---------------------------------------------------------------------------
# Review 15: the provisioning ID is read and bound before the working directory is
# restored; a Python instance's own capabilities.secret_env cannot be a one-time
# iterator either.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("command", "variant"),
    [
        (command, variant)
        for command in ("up", "exec", "batch", "bench")
        for variant in ("other-id", "empty-id", "other-id-tracked")
        if not (command == "bench" and variant == "other-id-tracked")
    ],
)
def test_python_id_change_during_cwd_restore_stops_original_instance(
    command: str,
    variant: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    term_log = tmp_path / "term.log"
    wait_log = tmp_path / "wait.log"
    marker = tmp_path / "child.txt"
    state = tmp_path / "state.json"
    _install_fake_timer(monkeypatch)
    bench_calls: list[Any] = []

    async def _fake_run_benchmark(**kwargs: Any) -> Any:
        bench_calls.append(kwargs)
        raise AssertionError("benchmark must not run")

    monkeypatch.setattr(eval_throughput, "run_benchmark", _fake_run_benchmark)
    other_record = _runpod_record("gpu-B", api_key="other-key")
    if variant == "other-id-tracked":
        cli.save_state(state, {"gpu-B": other_record})
    provider = _flagging_provider(tmp_path, term_log, wait_log, instance_id="gpu-A")
    key = f"{provider.resolve()}:PyProvider"
    flag = _interrupt_first_restore_after_provision(
        monkeypatch,
        change_id_to="" if variant == "empty-id" else "gpu-B",
    )
    with pytest.raises(KeyboardInterrupt):
        _run_flagged_command(command, key, tmp_path, marker)
    assert flag["fired"] == 1
    # The instance provisioned as gpu-A is stopped once; gpu-B is never stopped.
    assert term_log.read_text(encoding="utf-8").splitlines() == ["gpu-A"]
    assert not wait_log.exists()
    assert not marker.exists()
    assert bench_calls == []
    if command != "bench":
        expected = {"gpu-B": other_record} if variant == "other-id-tracked" else {}
        assert cli.load_state(state) == expected


@pytest.mark.parametrize("command", ["up", "exec", "batch", "bench"])
def test_python_invalid_id_with_interrupt_during_cwd_restore_reports_before_raising(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    term_log = tmp_path / "term.log"
    wait_log = tmp_path / "wait.log"
    marker = tmp_path / "child.txt"
    _install_fake_timer(monkeypatch)
    provider = _flagging_provider(tmp_path, term_log, wait_log, instance_id="")
    key = f"{provider.resolve()}:PyProvider"
    flag = _interrupt_first_restore_after_provision(monkeypatch)
    with pytest.raises(KeyboardInterrupt):
        _run_flagged_command(command, key, tmp_path, marker)
    assert flag["fired"] == 1
    err = capsys.readouterr().err
    assert "invalid instance_id" in err
    assert "Check your cloud provider manually" in err
    assert not term_log.exists()
    assert not wait_log.exists()
    assert not marker.exists()


_INSTANCE_ITERATOR_CAPABILITIES = f"""
self.capabilities = ProviderCapabilities(
    billing=True,
    managed_lifecycle=True,
    secret_env=iter([{_ITERATOR_SECRET!r}]),
)
"""


@pytest.mark.parametrize("command", ["up", "exec", "batch", "bench"])
def test_python_instance_iterator_capability_secrets_rejected_before_start(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    prov_log = tmp_path / "prov.log"
    marker = tmp_path / "child.txt"
    bench_calls: list[Any] = []

    async def _fake_run_benchmark(**kwargs: Any) -> Any:
        bench_calls.append(kwargs)
        raise AssertionError("benchmark must not run")

    monkeypatch.setattr(eval_throughput, "run_benchmark", _fake_run_benchmark)
    provider = _write_provider(
        tmp_path / "p.py",
        class_members="def __init__(self):\n"
        + textwrap.indent(_INSTANCE_ITERATOR_CAPABILITIES, "    "),
        provision_body=f"""
from pathlib import Path
Path({str(prov_log)!r}).open("a", encoding="utf-8").write("prov\\n")
raise AssertionError("provision must not run")
""",
    )
    key = f"{provider.resolve()}:PyProvider"
    rc = _run_flagged_command(command, key, tmp_path, marker)
    assert rc == 2
    assert "one-time iterator" in capsys.readouterr().err
    assert not prov_log.exists()
    assert not marker.exists()
    assert bench_calls == []


@pytest.mark.parametrize("command", ["up", "exec", "batch", "bench"])
def test_python_instance_iterator_capability_secrets_after_wait_stops(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    term_log = tmp_path / "term.log"
    marker = tmp_path / "child.txt"
    _install_fake_timer(monkeypatch)
    bench_calls: list[Any] = []

    async def _fake_run_benchmark(**kwargs: Any) -> Any:
        bench_calls.append(kwargs)
        raise AssertionError("benchmark must not run")

    monkeypatch.setattr(eval_throughput, "run_benchmark", _fake_run_benchmark)
    monkeypatch.setenv(_ITERATOR_SECRET, "iter-secret-value")
    provider = _write_provider(
        tmp_path / "p.py",
        default_instance_id="py-1",
        wait_body=_INSTANCE_ITERATOR_CAPABILITIES + 'return "https://fake.invalid/v1"\n',
        terminate_body=f"""
from pathlib import Path
with Path({str(term_log)!r}).open("a", encoding="utf-8") as handle:
    handle.write(str(instance_id) + "\\n")
""",
    )
    key = f"{provider.resolve()}:PyProvider"
    rc = _run_flagged_command(command, key, tmp_path, marker)
    assert rc == 2
    assert "one-time iterator" in capsys.readouterr().err
    assert term_log.read_text(encoding="utf-8").splitlines() == ["py-1"]
    assert not marker.exists()
    assert bench_calls == []
    if command != "bench":
        assert cli.load_state(tmp_path / "state.json") == {}


# ---------------------------------------------------------------------------
# Review 16 (design v19): a Python provider instance keeps the class's billing,
# managed_lifecycle and secret_env; other capabilities fields may differ.
# ---------------------------------------------------------------------------

_CLASS_SECRET = "MY_CONTROL_TOKEN"
_CLASS_CAPABILITIES_WITH_SECRET = (
    "ProviderCapabilities(billing=True, managed_lifecycle=True, "
    f"default_concurrency=2, secret_env=({_CLASS_SECRET!r},))"
)
_REPLACED_CAPABILITIES = """
self.capabilities = ProviderCapabilities(
    billing=True,
    managed_lifecycle=True,
    default_concurrency=2,
    secret_env=("MY_REGION_TOKEN",),
)
"""


def _fake_benchmark_guard(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    calls: list[Any] = []

    async def _fake_run_benchmark(**kwargs: Any) -> Any:
        calls.append(kwargs)
        raise AssertionError("benchmark must not run")

    monkeypatch.setattr(eval_throughput, "run_benchmark", _fake_run_benchmark)
    return calls


@pytest.mark.parametrize("command", ["up", "exec", "batch", "bench"])
def test_python_class_secrets_survive_instance_capability_replacement(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Replacing capabilities.secret_env in __init__ is rejected before the start.
    prov_log = tmp_path / "prov.log"
    marker = tmp_path / "child.txt"
    bench_calls = _fake_benchmark_guard(monkeypatch)
    provider = _write_provider(
        tmp_path / "p.py",
        capabilities=_CLASS_CAPABILITIES_WITH_SECRET,
        class_members="def __init__(self):\n" + textwrap.indent(_REPLACED_CAPABILITIES, "    "),
        provision_body=f"""
from pathlib import Path
Path({str(prov_log)!r}).open("a", encoding="utf-8").write("prov\\n")
raise AssertionError("provision must not run")
""",
    )
    key = f"{provider.resolve()}:PyProvider"
    rc = _run_flagged_command(command, key, tmp_path, marker)
    assert rc == 2
    assert "capabilities.secret_env from the class declaration" in capsys.readouterr().err
    assert not prov_log.exists()
    assert not marker.exists()
    assert bench_calls == []


@pytest.mark.parametrize("command", ["up", "exec", "batch", "bench"])
def test_python_initial_secrets_survive_wait_capability_replacement(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Replacing capabilities.secret_env in wait_until_ready is rejected after the start:
    # the instance is stopped and no child runs (so the secret reaches no child).
    term_log = tmp_path / "term.log"
    dump = tmp_path / "child-env.json"
    _install_fake_timer(monkeypatch)
    bench_calls = _fake_benchmark_guard(monkeypatch)
    monkeypatch.setattr(batch, "check_vllm_health", lambda *a, **kw: True)
    monkeypatch.setattr(batch, "fetch_vllm_metrics", lambda *a, **kw: None)
    monkeypatch.setenv(_CLASS_SECRET, "class-secret-value")
    provider = _write_provider(
        tmp_path / "p.py",
        capabilities=_CLASS_CAPABILITIES_WITH_SECRET,
        default_instance_id="py-1",
        wait_body=_REPLACED_CAPABILITIES + 'return "https://fake.invalid/v1"\n',
        terminate_body=f"""
from pathlib import Path
with Path({str(term_log)!r}).open("a", encoding="utf-8") as handle:
    handle.write(str(instance_id) + "\\n")
""",
    )
    key = f"{provider.resolve()}:PyProvider"
    rc = _run_flagged_command(command, key, tmp_path, dump)
    assert rc == 2
    assert "capabilities.secret_env from the class declaration" in capsys.readouterr().err
    assert term_log.read_text(encoding="utf-8").splitlines() == ["py-1"]
    assert not dump.exists()
    assert bench_calls == []
    if command != "bench":
        assert cli.load_state(tmp_path / "state.json") == {}


def test_python_batch_rejects_billing_change_before_provision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    prov_log = tmp_path / "prov.log"
    marker = tmp_path / "child.txt"
    timers = _install_fake_timer(monkeypatch)
    provider = _write_provider(
        tmp_path / "p.py",
        capabilities="ProviderCapabilities(billing=False, managed_lifecycle=True)",
        class_members="""
def __init__(self):
    self.capabilities = ProviderCapabilities(billing=True, managed_lifecycle=True)

@classmethod
def hourly_rate(cls, gpu_type, **options):
    return 10.0
""",
        provision_body=f"""
from pathlib import Path
Path({str(prov_log)!r}).open("a", encoding="utf-8").write("prov\\n")
raise AssertionError("provision must not run")
""",
    )
    key = f"{provider.resolve()}:PyProvider"
    rc = cli.main(
        _python_command_args(
            "batch",
            tmp_path / "state.json",
            key,
            tmp_path,
            marker,
            "--max-runtime",
            "3600",
            "--max-budget-usd",
            "0.1",
        )
    )
    assert rc == 2
    assert "capabilities.billing from the class declaration" in capsys.readouterr().err
    assert not prov_log.exists()
    assert timers == []
    assert not marker.exists()


@pytest.mark.parametrize("command", ["exec", "batch"])
def test_python_instance_may_change_default_concurrency(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dump = tmp_path / "child-env.json"
    _install_fake_timer(monkeypatch)
    monkeypatch.setattr(batch, "check_vllm_health", lambda *a, **kw: True)
    monkeypatch.setattr(batch, "fetch_vllm_metrics", lambda *a, **kw: None)
    monkeypatch.setenv(_CLASS_SECRET, "class-secret-value")
    monkeypatch.setenv(_PLAIN_VARIABLE, "plain-value")
    provider = _write_provider(
        tmp_path / "p.py",
        capabilities=_CLASS_CAPABILITIES_WITH_SECRET,
        class_members=f"""
def __init__(self):
    self.capabilities = ProviderCapabilities(
        billing=True,
        managed_lifecycle=True,
        default_concurrency=5,
        secret_env=({_CLASS_SECRET!r},),
    )
""",
    )
    key = f"{provider.resolve()}:PyProvider"
    script = (
        "import json, os; "
        f"open({str(dump)!r}, 'w').write(json.dumps("
        f"[os.environ.get({_CLASS_SECRET!r}), os.environ.get({_PLAIN_VARIABLE!r})]))"
    )
    common = ["--state-file", str(tmp_path / "state.json"), command, "--provider", key]
    common += ["--config", "qwen3.8-27b"]
    if command == "exec":
        argv = [*common, "--", sys.executable, "-c", script]
    else:
        tasks = tmp_path / "tasks.jsonl"
        tasks.write_text(
            json.dumps({"id": "t1", "cmd": [sys.executable, "-c", script]}) + "\n",
            encoding="utf-8",
        )
        argv = [*common, "--tasks", str(tasks), "--output-dir", str(tmp_path / "out")]
        argv += ["--concurrency", "1"]
    assert cli.main(argv) == 0
    assert json.loads(dump.read_text(encoding="utf-8")) == [None, "plain-value"]


# ---------------------------------------------------------------------------
# Review 17 (design v20): decisions follow only the class check's values; the
# instance is compared after user methods too; secret_env must be a tuple or a
# list of non-empty strings; every declared secret name stays stripped.
# ---------------------------------------------------------------------------

_MANAGED_CAPS = "ProviderCapabilities(billing=True, managed_lifecycle=True)"
_OVERRIDE_REJECTED = "Python providers cannot override secret_env_names()."
_FREE_CAPS = "ProviderCapabilities(billing=False, managed_lifecycle=False)"


def _logging_body(log: Path, text: str) -> str:
    return f"""
from pathlib import Path
with Path({str(log)!r}).open("a", encoding="utf-8") as handle:
    handle.write({text} + "\\n")
"""


def _guarded_python_run(
    command: str,
    provider: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    marker: Path,
) -> tuple[int, list[Any]]:
    _install_fake_timer(monkeypatch)
    bench_calls = _fake_benchmark_guard(monkeypatch)
    monkeypatch.setattr(batch, "check_vllm_health", lambda *a, **kw: True)
    monkeypatch.setattr(batch, "fetch_vllm_metrics", lambda *a, **kw: None)
    key = f"{provider.resolve()}:PyProvider"
    return _run_flagged_command(command, key, tmp_path, marker), bench_calls


@pytest.mark.parametrize("command", ["check", "up", "exec", "batch", "bench"])
def test_python_string_capability_secret_env_rejected_before_start(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # ("MY_CONTROL_TOKEN") without the trailing comma is a string, not a tuple.
    prov_log = tmp_path / "prov.log"
    marker = tmp_path / "child.txt"
    provider = _write_provider(
        tmp_path / "p.py",
        capabilities=(
            f"ProviderCapabilities(billing=True, managed_lifecycle=True, "
            f"secret_env=({_CLASS_SECRET!r}))"
        ),
        provision_body=_logging_body(prov_log, '"prov"')
        + 'raise AssertionError("provision must not run")\n',
    )
    if command == "check":
        rc = cli.main(["provider", "check", f"{provider.resolve()}:PyProvider"])
        bench_calls: list[Any] = []
    else:
        rc, bench_calls = _guarded_python_run(command, provider, tmp_path, monkeypatch, marker)
    assert rc == 2
    assert "must be a tuple or a list" in capsys.readouterr().err
    assert not prov_log.exists()
    assert not marker.exists()
    assert bench_calls == []


@pytest.mark.parametrize(
    "returned",
    [repr(_CLASS_SECRET), f'["", {_CLASS_SECRET!r}]', f"({_CLASS_SECRET!r}, 7)"],
    ids=["string", "empty-item", "non-string-item"],
)
@pytest.mark.parametrize("command", ["up", "exec", "batch", "bench"])
def test_python_secret_env_names_value_must_be_names_collection(
    command: str,
    returned: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Review 18 (design v21): Python providers cannot override secret_env_names(), so
    # this provider is refused at the class check (exit 2) and nothing runs.
    prov_log = tmp_path / "prov.log"
    marker = tmp_path / "child.txt"
    provider = _write_provider(
        tmp_path / "p.py",
        class_members=f"def secret_env_names(self):\n    return {returned}",
        provision_body=_logging_body(prov_log, '"prov"')
        + 'raise AssertionError("provision must not run")\n',
    )
    rc, bench_calls = _guarded_python_run(command, provider, tmp_path, monkeypatch, marker)
    assert rc == 2
    err = capsys.readouterr().err
    assert _OVERRIDE_REJECTED in err
    assert not prov_log.exists()
    assert not marker.exists()
    assert bench_calls == []


def _caps_changing_secret_names(new_caps: str, *, when: str) -> str:
    """secret_env_names() that replaces capabilities at its first call ("first") or once
    wait_until_ready() has run ("ready")."""
    condition = (
        'getattr(self, "_names_calls", 0) == 1'
        if when == "first"
        else 'getattr(self, "_ready", False)'
    )
    return f"""
def secret_env_names(self):
    self._names_calls = getattr(self, "_names_calls", 0) + 1
    if {condition}:
        self.capabilities = {new_caps}
    return ()
"""


@pytest.mark.parametrize(
    ("class_caps", "new_caps"),
    [(_MANAGED_CAPS, _FREE_CAPS), (_FREE_CAPS, _MANAGED_CAPS)],
    ids=["to-free-unmanaged", "to-billing-managed"],
)
@pytest.mark.parametrize("command", ["up", "exec", "batch", "bench"])
def test_python_secret_names_cannot_change_lifecycle_before_provision(
    command: str,
    class_caps: str,
    new_caps: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Review 18 (design v21): Python providers cannot override secret_env_names(), so
    # this provider is refused at the class check (exit 2) and nothing runs.
    prov_log = tmp_path / "prov.log"
    marker = tmp_path / "child.txt"
    provider = _write_provider(
        tmp_path / "p.py",
        capabilities=class_caps,
        class_members=_caps_changing_secret_names(new_caps, when="first"),
        provision_body=_logging_body(prov_log, '"prov"')
        + 'raise AssertionError("provision must not run")\n',
    )
    rc, bench_calls = _guarded_python_run(command, provider, tmp_path, monkeypatch, marker)
    assert rc == 2
    assert _OVERRIDE_REJECTED in capsys.readouterr().err
    assert not prov_log.exists()
    assert not marker.exists()
    assert bench_calls == []


def _run_collision_with_lifecycle_change(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The change would turn off the record and the collision check, and the provider then
    # returns an ID that is already tracked: it is never stopped and its record stays.
    state = tmp_path / "state.json"
    term_log = tmp_path / "term.log"
    marker = tmp_path / "child.txt"
    original = {"py-1": _foreign_record("py-1")}
    cli.save_state(state, original)
    provider = _write_provider(
        tmp_path / "p.py",
        capabilities=_MANAGED_CAPS,
        default_instance_id="py-1",
        class_members=_caps_changing_secret_names(_FREE_CAPS, when="first"),
        terminate_body=_logging_body(term_log, "str(instance_id)"),
    )
    rc, _bench_calls = _guarded_python_run(command, provider, tmp_path, monkeypatch, marker)
    assert rc == 2
    # Review 18 (design v21): the secret_env_names() override is refused at the class
    # check, so the tracked ID is never stopped and its record stays.
    assert _OVERRIDE_REJECTED in capsys.readouterr().err
    assert not term_log.exists()
    assert cli.load_state(state) == original
    assert not marker.exists()


@pytest.mark.parametrize("command", ["exec", "batch"])
def test_python_secret_names_cannot_disable_collision_check(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _run_collision_with_lifecycle_change(command, tmp_path, monkeypatch, capsys)


@pytest.mark.parametrize("command", ["up", "exec", "batch", "bench"])
def test_python_secret_names_cannot_change_billing_at_readiness(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Review 18 (design v21): Python providers cannot override secret_env_names(), so
    # this provider is refused at the class check (exit 2) and nothing runs.
    term_log = tmp_path / "term.log"
    marker = tmp_path / "child.txt"
    provider = _write_provider(
        tmp_path / "p.py",
        capabilities=_MANAGED_CAPS,
        default_instance_id="py-1",
        class_members=_caps_changing_secret_names(
            "ProviderCapabilities(billing=False, managed_lifecycle=True)", when="ready"
        ),
        wait_body='self._ready = True\nreturn "https://fake.invalid/v1"\n',
        terminate_body=_logging_body(term_log, "str(instance_id)"),
    )
    rc, bench_calls = _guarded_python_run(command, provider, tmp_path, monkeypatch, marker)
    assert rc == 2
    assert _OVERRIDE_REJECTED in capsys.readouterr().err
    assert not term_log.exists()
    assert not marker.exists()
    assert bench_calls == []
    if command != "bench":
        assert cli.load_state(tmp_path / "state.json") == {}


def _env_switched_provider(
    tmp_path: Path,
    term_log: Path,
    *,
    class_caps: str,
    switched_caps: str,
    extra_members: str = "",
) -> Path:
    return _write_provider(
        tmp_path / "p.py",
        capabilities=class_caps,
        default_instance_id="py-1",
        class_members=f"""
def __init__(self):
    if os.environ.get("PY_CAPS_SWITCH") == "1":
        self.capabilities = {switched_caps}
{extra_members}
""",
        terminate_body=_logging_body(term_log, "str(instance_id)"),
    )


@pytest.mark.parametrize("with_runpod", [False, True], ids=["one-id", "down-all-mixed"])
@pytest.mark.parametrize(
    ("class_caps", "switched_caps"),
    [(_MANAGED_CAPS, _FREE_CAPS), (_FREE_CAPS, _MANAGED_CAPS)],
    ids=["to-free-unmanaged", "to-billing-managed"],
)
def test_python_down_lifecycle_mismatch_never_forgets_running_instance(
    class_caps: str,
    switched_caps: str,
    with_runpod: bool,
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from commandinfer.providers.runpod import RunPodProvider

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PY_CAPS_SWITCH", raising=False)
    term_log = tmp_path / "term.log"
    state = tmp_path / "state.json"
    provider = _env_switched_provider(
        tmp_path, term_log, class_caps=class_caps, switched_caps=switched_caps
    )
    _write_yaml_definition(isolate_commandinfer_config_dir, "my-py", path=str(provider))
    assert cli.main(_state_args(state, "up", "--provider", "my-py", "--config", "qwen3.8-27b")) == 0
    assert "py-1" in cli.load_state(state)
    if with_runpod:
        saved = cli.load_state(state)
        saved["a-runpod-id"] = _direct_record("runpod", instance_id="a-runpod-id")
        cli.save_state(state, saved)
    original = cli.load_state(state)
    runpod_terminated: list[str] = []
    monkeypatch.setattr(
        RunPodProvider, "terminate", lambda self, iid: runpod_terminated.append(iid)
    )
    capsys.readouterr()
    monkeypatch.setenv("PY_CAPS_SWITCH", "1")
    argv = ["down", "--all"] if with_runpod else ["down", "py-1"]
    rc = cli.main(_state_args(state, *argv))
    out, err = capsys.readouterr()
    assert rc == 2
    assert cli.load_state(state) == original
    assert not term_log.exists()
    assert runpod_terminated == []
    assert "Terminated pod" not in out
    assert "from the class declaration" in err
    assert "Nothing was terminated" in err


@pytest.mark.parametrize("command", ["exec", "batch", "up-reuse"])
def test_python_dynamic_secret_names_cannot_drop_boot_credentials(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Review 18 (design v21): Python providers cannot override secret_env_names(), so
    # this provider is refused at the class check (exit 2) and nothing runs.
    # A name declared before the start (MY_BOOT_TOKEN) stays stripped after the provider
    # stops declaring it at readiness, and it is recorded for --reuse.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MY_BOOT_TOKEN", "boot-secret-value")
    monkeypatch.setenv("MY_RUNTIME_TOKEN", "runtime-secret-value")
    _install_fake_timer(monkeypatch)
    monkeypatch.setattr(batch, "check_vllm_health", lambda *a, **kw: True)
    monkeypatch.setattr(batch, "fetch_vllm_metrics", lambda *a, **kw: None)
    dump = tmp_path / "child-env.json"
    state = tmp_path / "state.json"
    provider = _write_provider(
        tmp_path / "p.py",
        capabilities=_MANAGED_CAPS,
        default_instance_id="py-1",
        class_members="""
def secret_env_names(self):
    if getattr(self, "_ready", False):
        return ("MY_RUNTIME_TOKEN",)
    return ("MY_BOOT_TOKEN",)
""",
        wait_body='self._ready = True\nreturn "https://fake.invalid/v1"\n',
    )
    key = f"{provider.resolve()}:PyProvider"
    script = (
        "import json, os; "
        f"open({str(dump)!r}, 'w').write(json.dumps("
        "[os.environ.get('MY_BOOT_TOKEN'), os.environ.get('MY_RUNTIME_TOKEN')]))"
    )
    head = ["--state-file", str(state)]
    if command == "up-reuse":
        up_argv = [*head, "up", "--provider", key, "--config", "qwen3.8-27b"]
        argv = up_argv
    elif command == "exec":
        argv = [*head, "exec", "--provider", key, "--config", "qwen3.8-27b"]
        argv += ["--", sys.executable, "-c", script]
    else:
        tasks = tmp_path / "tasks.jsonl"
        tasks.write_text(
            json.dumps({"id": "t1", "cmd": [sys.executable, "-c", script]}) + "\n",
            encoding="utf-8",
        )
        argv = [*head, "batch", "--provider", key, "--config", "qwen3.8-27b"]
        argv += ["--tasks", str(tasks), "--output-dir", str(tmp_path / "out")]
        argv += ["--concurrency", "1"]
    assert cli.main(argv) == 2
    assert _OVERRIDE_REJECTED in capsys.readouterr().err
    assert not dump.exists()
    assert cli.load_state(state) == {}


# Protective (pass before and after the review 17 fix).


def test_python_up_collision_kept_when_secret_names_change_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # up already took these decisions from the class check (review 16).
    _run_collision_with_lifecycle_change("up", tmp_path, monkeypatch, capsys)


def test_python_down_still_stops_when_only_default_concurrency_differs(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PY_CAPS_SWITCH", raising=False)
    term_log = tmp_path / "term.log"
    state = tmp_path / "state.json"
    provider = _env_switched_provider(
        tmp_path,
        term_log,
        class_caps=_MANAGED_CAPS,
        switched_caps="ProviderCapabilities(billing=True, managed_lifecycle=True, "
        "default_concurrency=3)",
    )
    _write_yaml_definition(isolate_commandinfer_config_dir, "my-py", path=str(provider))
    assert cli.main(_state_args(state, "up", "--provider", "my-py", "--config", "qwen3.8-27b")) == 0
    monkeypatch.setenv("PY_CAPS_SWITCH", "1")
    assert cli.main(_state_args(state, "down", "py-1")) == 0
    assert term_log.read_text(encoding="utf-8").splitlines() == ["py-1"]
    assert cli.load_state(state) == {}


@pytest.mark.parametrize("command", ["exec", "batch"])
def test_python_list_secret_names_added_at_readiness_are_stripped(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Review 18 (design v21): Python providers cannot override secret_env_names(), so
    # this provider is refused at the class check (exit 2) and nothing runs.
    # A name added later (a list value) is stripped too; nothing is rejected.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MY_RUNTIME_TOKEN", "runtime-secret-value")
    monkeypatch.setenv(_PLAIN_VARIABLE, "plain-value")
    _install_fake_timer(monkeypatch)
    monkeypatch.setattr(batch, "check_vllm_health", lambda *a, **kw: True)
    monkeypatch.setattr(batch, "fetch_vllm_metrics", lambda *a, **kw: None)
    dump = tmp_path / "child-env.json"
    provider = _write_provider(
        tmp_path / "p.py",
        class_members="""
def secret_env_names(self):
    return ["MY_RUNTIME_TOKEN"] if getattr(self, "_ready", False) else []
""",
        wait_body='self._ready = True\nreturn "https://fake.invalid/v1"\n',
    )
    key = f"{provider.resolve()}:PyProvider"
    script = (
        "import json, os; "
        f"open({str(dump)!r}, 'w').write(json.dumps("
        f"[os.environ.get('MY_RUNTIME_TOKEN'), os.environ.get({_PLAIN_VARIABLE!r})]))"
    )
    head = ["--state-file", str(tmp_path / "state.json")]
    if command == "exec":
        argv = [*head, "exec", "--provider", key, "--config", "qwen3.8-27b"]
        argv += ["--", sys.executable, "-c", script]
    else:
        tasks = tmp_path / "tasks.jsonl"
        tasks.write_text(
            json.dumps({"id": "t1", "cmd": [sys.executable, "-c", script]}) + "\n",
            encoding="utf-8",
        )
        argv = [*head, "batch", "--provider", key, "--config", "qwen3.8-27b"]
        argv += ["--tasks", str(tasks), "--output-dir", str(tmp_path / "out")]
        argv += ["--concurrency", "1"]
    assert cli.main(argv) == 2
    assert _OVERRIDE_REJECTED in capsys.readouterr().err
    assert not dump.exists()


# ---------------------------------------------------------------------------
# Review 18 (design v21): the three values are fixed in the class body and saved in
# the record; secret_env_names() cannot be overridden; a provider's exception text
# is never printed; the instance is compared right after provisioning too.
# ---------------------------------------------------------------------------

_SWITCHED_CAPS_SOURCE = """
_BILLING = os.environ.get("PY_BILLING") == "1"
_MANAGED = os.environ.get("PY_MANAGED") == "1"
"""

# (billing, managed_lifecycle) at up -> at the next command. The first two change both,
# the others change only one value.
_DECLARATION_CHANGES = [
    ((True, True), (False, False)),
    ((False, False), (True, True)),
    ((True, True), (False, True)),
    ((False, True), (True, True)),
    ((False, True), (False, False)),
    ((False, False), (False, True)),
]
_DECLARATION_IDS = [
    "paid-to-free",
    "free-to-paid",
    "billing-only-off",
    "billing-only-on",
    "managed-only-off",
    "managed-only-on",
]


def _set_declaration(monkeypatch: pytest.MonkeyPatch, flags: tuple[bool, bool]) -> None:
    for name, value in zip(("PY_BILLING", "PY_MANAGED"), flags, strict=True):
        if value:
            monkeypatch.setenv(name, "1")
        else:
            monkeypatch.delenv(name, raising=False)


def _env_declared_provider(tmp_path: Path, term_log: Path) -> Path:
    # The class declaration itself depends on environment variables (read at import).
    return _write_provider(
        tmp_path / "p.py",
        top_level=_SWITCHED_CAPS_SOURCE,
        capabilities="ProviderCapabilities(billing=_BILLING, managed_lifecycle=_MANAGED)",
        default_instance_id="py-1",
        terminate_body=_logging_body(term_log, "str(instance_id)"),
    )


def _up_with_declaration(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    at_up: tuple[bool, bool],
    at_next: tuple[bool, bool],
) -> tuple[Path, Path]:
    monkeypatch.chdir(tmp_path)
    term_log = tmp_path / "term.log"
    state = tmp_path / "state.json"
    provider = _env_declared_provider(tmp_path, term_log)
    _write_yaml_definition(isolate_commandinfer_config_dir, "my-py", path=str(provider))
    _set_declaration(monkeypatch, at_up)
    up_argv = _state_args(state, "up", "--provider", "my-py", "--config", "qwen3.8-27b")
    assert cli.main(up_argv) == 0
    assert "py-1" in cli.load_state(state)
    # Switch the class declaration for the next command.
    _set_declaration(monkeypatch, at_next)
    return state, term_log


@pytest.mark.parametrize("flags", [(True, True), (False, True), (False, False)])
def test_python_records_keep_lifecycle_flags_and_kind(
    flags: tuple[bool, bool],
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Saving the values (the comparison is checked separately below).
    state, _term_log = _up_with_declaration(
        tmp_path, isolate_commandinfer_config_dir, monkeypatch, at_up=flags, at_next=flags
    )
    record = cli.load_state(state)["py-1"]
    assert record["billing"] is flags[0]
    assert record["managed_lifecycle"] is flags[1]
    assert record["provider_kind"] == "python"
    assert record["secret_env_names"] == []


@pytest.mark.parametrize("with_runpod", [False, True], ids=["one-id", "down-all-mixed"])
@pytest.mark.parametrize(("at_up", "at_next"), _DECLARATION_CHANGES, ids=_DECLARATION_IDS)
def test_python_lifecycle_declaration_change_between_up_and_down_refuses_stop(
    at_up: tuple[bool, bool],
    at_next: tuple[bool, bool],
    with_runpod: bool,
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from commandinfer.providers.runpod import RunPodProvider

    state, term_log = _up_with_declaration(
        tmp_path, isolate_commandinfer_config_dir, monkeypatch, at_up=at_up, at_next=at_next
    )
    if with_runpod:
        saved = cli.load_state(state)
        saved["a-runpod-id"] = _direct_record("runpod", instance_id="a-runpod-id")
        cli.save_state(state, saved)
    original = cli.load_state(state)
    runpod_terminated: list[str] = []
    monkeypatch.setattr(
        RunPodProvider, "terminate", lambda self, iid: runpod_terminated.append(iid)
    )
    capsys.readouterr()
    argv = ["down", "--all"] if with_runpod else ["down", "py-1"]
    rc = cli.main(_state_args(state, *argv))
    out, err = capsys.readouterr()
    assert rc == 2
    assert cli.load_state(state) == original
    assert not term_log.exists()
    assert runpod_terminated == []
    assert "Terminated pod" not in out
    assert "capabilities changed since the instance was provisioned" in err
    assert "Nothing was terminated" in err


@pytest.mark.parametrize(("at_up", "at_next"), _DECLARATION_CHANGES, ids=_DECLARATION_IDS)
@pytest.mark.parametrize("command", ["status", "exec-reuse", "batch-reuse"])
def test_python_lifecycle_declaration_change_refuses_status_and_reuse(
    command: str,
    at_up: tuple[bool, bool],
    at_next: tuple[bool, bool],
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    state, term_log = _up_with_declaration(
        tmp_path, isolate_commandinfer_config_dir, monkeypatch, at_up=at_up, at_next=at_next
    )
    original = cli.load_state(state)
    marker = tmp_path / "child.txt"
    capsys.readouterr()
    child = [sys.executable, "-c", f"open({str(marker)!r}, 'w').write('ran')"]
    if command == "status":
        argv = _state_args(state, "status")
    elif command == "exec-reuse":
        argv = _state_args(state, "exec", "--instance-id", "py-1", "--", *child)
    else:
        tasks = tmp_path / "tasks.jsonl"
        tasks.write_text(json.dumps({"id": "t1", "cmd": child}) + "\n", encoding="utf-8")
        argv = _state_args(
            state,
            "batch",
            "--instance-id",
            "py-1",
            "--tasks",
            str(tasks),
            "--output-dir",
            str(tmp_path / "out"),
            "--concurrency",
            "1",
        )
    rc = cli.main(argv)
    err = capsys.readouterr().err
    assert rc == 2
    assert "capabilities changed since the instance was provisioned" in err
    assert cli.load_state(state) == original
    assert not marker.exists()
    assert not term_log.exists()


@pytest.mark.parametrize("command", ["exec", "batch", "bench"])
def test_python_exec_batch_bench_check_capabilities_after_provision(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # provision() changes billing; the check right after provisioning (before the wait)
    # stops the instance it returned, and the wait never runs.
    monkeypatch.chdir(tmp_path)
    term_log = tmp_path / "term.log"
    wait_log = tmp_path / "wait.log"
    marker = tmp_path / "child.txt"
    provider = _write_provider(
        tmp_path / "p.py",
        capabilities="ProviderCapabilities(billing=False, managed_lifecycle=True)",
        provision_body="""
self.capabilities = ProviderCapabilities(billing=True, managed_lifecycle=True)
return InstanceInfo(
    instance_id="py-1",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.1,
    api_key="ci-key",
)
""",
        wait_body=_logging_body(wait_log, '"wait"') + 'raise AssertionError("no wait")\n',
        terminate_body=_logging_body(term_log, "str(instance_id)"),
    )
    rc, bench_calls = _guarded_python_run(command, provider, tmp_path, monkeypatch, marker)
    assert rc == 2
    assert "capabilities.billing from the class declaration" in capsys.readouterr().err
    assert not wait_log.exists()
    assert term_log.read_text(encoding="utf-8").splitlines() == ["py-1"]
    assert not marker.exists()
    assert bench_calls == []
    if command != "bench":
        assert cli.load_state(tmp_path / "state.json") == {}


@pytest.mark.parametrize(
    ("billing", "managed"),
    [
        (value, "True") if field == "billing" else ("False", value)
        for field in ("billing", "managed_lifecycle")
        for value in ("0", "1", "None", '"true"')
    ],
    ids=[
        f"{field}={value}"
        for field in ("billing", "managed_lifecycle")
        for value in ("0", "1", "None", "str")
    ],
)
@pytest.mark.parametrize("command", ["check", "up", "exec", "batch", "bench"])
def test_python_non_bool_lifecycle_flags_rejected_before_start(
    command: str,
    billing: str,
    managed: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    prov_log = tmp_path / "prov.log"
    marker = tmp_path / "child.txt"
    provider = _write_provider(
        tmp_path / "p.py",
        capabilities=f"ProviderCapabilities(billing={billing}, managed_lifecycle={managed})",
        provision_body=_logging_body(prov_log, '"prov"')
        + 'raise AssertionError("provision must not run")\n',
    )
    if command == "check":
        rc = cli.main(["provider", "check", f"{provider.resolve()}:PyProvider"])
        bench_calls: list[Any] = []
    else:
        rc, bench_calls = _guarded_python_run(command, provider, tmp_path, monkeypatch, marker)
    assert rc == 2
    assert "must be True or False" in capsys.readouterr().err
    assert not prov_log.exists()
    assert not marker.exists()
    assert bench_calls == []


_ERROR_BODY_SECRET = "provider-error-secret-body"


@pytest.mark.parametrize("where", ["provision", "wait"])
@pytest.mark.parametrize("error_name", ["PythonProviderValidationError", "PythonProviderStopError"])
@pytest.mark.parametrize("command", ["up", "exec", "batch", "bench"])
def test_python_provider_error_body_never_printed(
    command: str,
    error_name: str,
    where: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    term_log = tmp_path / "term.log"
    marker = tmp_path / "child.txt"
    raise_line = f"raise {error_name}({_ERROR_BODY_SECRET!r})\n"
    kwargs: dict[str, Any] = {}
    if where == "provision":
        kwargs["provision_body"] = raise_line
    else:
        kwargs["wait_body"] = raise_line
    provider = _write_provider(
        tmp_path / "p.py",
        import_extra=f"from commandinfer.providers.base import {error_name}",
        default_instance_id="py-1",
        terminate_body=_logging_body(term_log, "str(instance_id)"),
        **kwargs,
    )
    rc, bench_calls = _guarded_python_run(command, provider, tmp_path, monkeypatch, marker)
    out, err = capsys.readouterr()
    assert rc in (1, 2)
    assert _ERROR_BODY_SECRET not in out
    assert _ERROR_BODY_SECRET not in err
    assert f"Python provider failed ({error_name})" in err
    assert not marker.exists()
    assert bench_calls == []
    if where == "wait":
        assert term_log.read_text(encoding="utf-8").splitlines() == ["py-1"]
    else:
        assert not term_log.exists()


@pytest.mark.parametrize("command", ["check", "up", "exec", "batch", "bench"])
def test_python_secret_env_names_override_rejected(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    prov_log = tmp_path / "prov.log"
    marker = tmp_path / "child.txt"
    provider = _write_provider(
        tmp_path / "p.py",
        class_members='def secret_env_names(self):\n    return ("MY_DYNAMIC_TOKEN",)',
        provision_body=_logging_body(prov_log, '"prov"')
        + 'raise AssertionError("provision must not run")\n',
    )
    if command == "check":
        rc = cli.main(["provider", "check", f"{provider.resolve()}:PyProvider"])
        bench_calls: list[Any] = []
    else:
        rc, bench_calls = _guarded_python_run(command, provider, tmp_path, monkeypatch, marker)
    assert rc == 2
    assert _OVERRIDE_REJECTED in capsys.readouterr().err
    assert not prov_log.exists()
    assert not marker.exists()
    assert bench_calls == []


@pytest.mark.parametrize("command", ["up", "exec", "batch", "bench"])
def test_python_instance_secret_env_names_attribute_is_never_called(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The names are fixed when the command starts (class secret_env and YAML only): a
    # callable set on the instance is never called.
    monkeypatch.chdir(tmp_path)
    called = tmp_path / "called.log"
    prov_log = tmp_path / "prov.log"
    marker = tmp_path / "child.txt"
    provider = _write_provider(
        tmp_path / "p.py",
        default_instance_id="py-1",
        class_members=f"""
def __init__(self):
    def _names():
        open({str(called)!r}, "a", encoding="utf-8").write("called\\n")
        return ()
    self.secret_env_names = _names
""",
        provision_body=_logging_body(prov_log, '"prov"')
        + """return InstanceInfo(
    instance_id="py-1",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.1,
    api_key="ci-key",
)
""",
    )
    # The benchmark body is replaced by one that fails after the checks; the other
    # commands complete normally.
    rc, bench_calls = _guarded_python_run(command, provider, tmp_path, monkeypatch, marker)
    assert not called.exists()
    assert prov_log.read_text(encoding="utf-8").splitlines() == ["prov"]
    if command == "bench":
        assert len(bench_calls) == 1
    else:
        assert rc == 0
        if command != "up":
            assert marker.exists()


# Protective (pass before and after the review 18 fix).


@pytest.mark.parametrize(
    "caps",
    [
        "ProviderCapabilities(billing=True, managed_lifecycle=True)",
        "ProviderCapabilities(billing=False, managed_lifecycle=True)",
        "ProviderCapabilities(billing=False, managed_lifecycle=False)",
    ],
)
def test_python_bool_lifecycle_flags_accepted(
    caps: str,
    tmp_path: Path,
) -> None:
    provider = _write_provider(tmp_path / "p.py", capabilities=caps)
    assert cli.main(["provider", "check", f"{provider.resolve()}:PyProvider"]) == 0


@pytest.mark.parametrize("command", ["exec", "batch"])
def test_python_capability_change_in_provision_on_tracked_id_never_stops_it(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The collision check runs first: an already tracked ID is never stopped.
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    term_log = tmp_path / "term.log"
    wait_log = tmp_path / "wait.log"
    marker = tmp_path / "child.txt"
    original = {"py-1": _foreign_record("py-1")}
    cli.save_state(state, original)
    provider = _write_provider(
        tmp_path / "p.py",
        capabilities="ProviderCapabilities(billing=False, managed_lifecycle=True)",
        default_instance_id="py-1",
        provision_body="""
self.capabilities = ProviderCapabilities(billing=True, managed_lifecycle=True)
return InstanceInfo(
    instance_id="py-1",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.1,
    api_key="ci-key",
)
""",
        wait_body=_logging_body(wait_log, '"wait"') + 'raise AssertionError("no wait")\n',
        terminate_body=_logging_body(term_log, "str(instance_id)"),
    )
    rc, _bench_calls = _guarded_python_run(command, provider, tmp_path, monkeypatch, marker)
    capsys.readouterr()
    assert rc == 2
    assert not term_log.exists()
    assert not wait_log.exists()
    assert cli.load_state(state) == original


# ---------------------------------------------------------------------------
# Review 19 (design v22): the selected YAML definition's secret_env is recorded with
# the class's; a Python record keeps provider_kind and is refused when its definition
# no longer resolves as a Python provider.
# ---------------------------------------------------------------------------

_YAML_CONTROL_SECRET = "MY_CONTROL_TOKEN"
_CLASS_ONLY_SECRET = "MY_CLASS_TOKEN"


def _child_env_script(dump: Path, *names: str) -> str:
    return (
        "import json, os; "
        f"open({str(dump)!r}, 'w').write(json.dumps("
        f"[os.environ.get(name) for name in {list(names)!r}]))"
    )


@pytest.mark.parametrize("command", ["exec", "batch"])
def test_python_yaml_secret_removal_since_up_still_stripped_on_reuse(
    command: str,
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(_YAML_CONTROL_SECRET, "yaml-control-secret-value")
    state = tmp_path / "state.json"
    dump = tmp_path / "child-env.json"
    provider = _write_provider(tmp_path / "p.py", default_instance_id="py-1")
    _write_yaml_definition(
        isolate_commandinfer_config_dir,
        "my-py",
        path=str(provider),
        extra_yaml=f"secret_env:\n  - {_YAML_CONTROL_SECRET}\n",
    )
    assert cli.main(_state_args(state, "up", "--provider", "my-py", "--config", "qwen3.8-27b")) == 0
    # The declaration is removed from the YAML after up; the parent still has the value.
    _write_yaml_definition(isolate_commandinfer_config_dir, "my-py", path=str(provider))
    script = _child_env_script(dump, _YAML_CONTROL_SECRET)
    if command == "exec":
        argv = _state_args(state, "exec", "--instance-id", "py-1", "--")
        argv += [sys.executable, "-c", script]
    else:
        tasks = tmp_path / "tasks.jsonl"
        tasks.write_text(
            json.dumps({"id": "t1", "cmd": [sys.executable, "-c", script]}) + "\n",
            encoding="utf-8",
        )
        argv = _state_args(
            state,
            "batch",
            "--instance-id",
            "py-1",
            "--tasks",
            str(tasks),
            "--output-dir",
            str(tmp_path / "out"),
            "--concurrency",
            "1",
        )
    assert cli.main(argv) == 0
    assert json.loads(dump.read_text(encoding="utf-8")) == [None]


@pytest.mark.parametrize("command", ["up", "exec"])
def test_python_provisional_record_keeps_yaml_and_class_secrets(
    command: str,
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The wait and the stop both fail: the provisional record stays, with both names.
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    marker = tmp_path / "child.txt"
    _install_fake_timer(monkeypatch)
    provider = _write_provider(
        tmp_path / "p.py",
        capabilities=(
            "ProviderCapabilities(billing=True, managed_lifecycle=True, "
            f"secret_env=({_CLASS_ONLY_SECRET!r},))"
        ),
        default_instance_id="py-1",
        wait_body='raise RuntimeError("wait failed")\n',
        terminate_body='raise RuntimeError("stop failed")\n',
    )
    _write_yaml_definition(
        isolate_commandinfer_config_dir,
        "my-py",
        path=str(provider),
        extra_yaml=f"secret_env:\n  - {_YAML_CONTROL_SECRET}\n",
    )
    rc = cli.main(_python_command_args(command, state, "my-py", tmp_path, marker))
    capsys.readouterr()
    assert rc == 1
    record = cli.load_state(state)["py-1"]
    assert record["endpoint_url"] == ""
    assert set(record["secret_env_names"]) == {_YAML_CONTROL_SECRET, _CLASS_ONLY_SECRET}
    assert record["provider_kind"] == "python"
    assert not marker.exists()


def _up_then_command_definition(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, Path, Path]:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    py_term_log = tmp_path / "py-term.log"
    cmd_log = tmp_path / "command-control.log"
    provider = _write_provider(
        tmp_path / "p.py",
        default_instance_id="py-1",
        terminate_body=_logging_body(py_term_log, "str(instance_id)"),
    )
    _write_yaml_definition(isolate_commandinfer_config_dir, "my-py", path=str(provider))
    assert cli.main(_state_args(state, "up", "--provider", "my-py", "--config", "qwen3.8-27b")) == 0
    # The same name now holds a valid command definition whose control commands log.
    log_cmd = (
        "import sys, json; "
        f"open({str(cmd_log)!r}, 'a').write(sys.argv[1] + '\\n'); "
        "print(json.dumps({'status': 'terminated'}))"
    )
    _write_command_definition(
        isolate_commandinfer_config_dir,
        "my-py",
        extra={
            "provision": [sys.executable, "-c", log_cmd, "provision"],
            "status": [sys.executable, "-c", log_cmd, "status"],
            "terminate": [sys.executable, "-c", log_cmd, "terminate"],
        },
    )
    return state, py_term_log, cmd_log


def test_python_record_changed_to_command_refuses_down(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    state, py_term_log, cmd_log = _up_then_command_definition(
        tmp_path, isolate_commandinfer_config_dir, monkeypatch
    )
    original = cli.load_state(state)
    capsys.readouterr()
    rc = cli.main(_state_args(state, "down", "py-1"))
    out, err = capsys.readouterr()
    assert rc == 2
    assert cli.load_state(state) == original
    assert not cmd_log.exists()
    assert not py_term_log.exists()
    assert "Terminated pod" not in out
    assert "no longer a Python provider" in err


def test_python_record_changed_to_command_refuses_mixed_down_all(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from commandinfer.providers.runpod import RunPodProvider

    state, py_term_log, cmd_log = _up_then_command_definition(
        tmp_path, isolate_commandinfer_config_dir, monkeypatch
    )
    saved = cli.load_state(state)
    saved["a-runpod-id"] = _direct_record("runpod", instance_id="a-runpod-id")
    cli.save_state(state, saved)
    original = cli.load_state(state)
    runpod_terminated: list[str] = []
    monkeypatch.setattr(
        RunPodProvider, "terminate", lambda self, iid: runpod_terminated.append(iid)
    )
    capsys.readouterr()
    rc = cli.main(_state_args(state, "down", "--all"))
    out, err = capsys.readouterr()
    assert rc == 2
    assert cli.load_state(state) == original
    assert runpod_terminated == []
    assert not cmd_log.exists()
    assert not py_term_log.exists()
    assert "Terminated pod" not in out
    assert "no longer a Python provider" in err


@pytest.mark.parametrize("command", ["status", "exec-reuse", "batch-reuse"])
def test_python_record_changed_to_command_refuses_status_and_reuse(
    command: str,
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    state, py_term_log, cmd_log = _up_then_command_definition(
        tmp_path, isolate_commandinfer_config_dir, monkeypatch
    )
    original = cli.load_state(state)
    marker = tmp_path / "child.txt"
    child = [sys.executable, "-c", f"open({str(marker)!r}, 'w').write('ran')"]
    capsys.readouterr()
    if command == "status":
        argv = _state_args(state, "status")
    elif command == "exec-reuse":
        argv = _state_args(state, "exec", "--instance-id", "py-1", "--", *child)
    else:
        tasks = tmp_path / "tasks.jsonl"
        tasks.write_text(json.dumps({"id": "t1", "cmd": child}) + "\n", encoding="utf-8")
        argv = _state_args(
            state,
            "batch",
            "--instance-id",
            "py-1",
            "--tasks",
            str(tasks),
            "--output-dir",
            str(tmp_path / "out"),
            "--concurrency",
            "1",
        )
    rc = cli.main(argv)
    err = capsys.readouterr().err
    assert rc == 2
    assert "no longer a Python provider" in err
    assert cli.load_state(state) == original
    assert not cmd_log.exists()
    assert not py_term_log.exists()
    assert not marker.exists()


# Protective (pass before and after the review 19 fix).

_FAKE_MANAGEMENT_KEY = "fake-management-key-value"


@pytest.mark.parametrize("command", ["exec", "bench"])
def test_python_wait_sets_management_key_on_allowed_class_stops_without_body(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Replaces the timer and post-ready key checks that the review 18 rewrites no longer
    # reach: wait_until_ready() turns the held InstanceInfo.api_key into the management
    # key on a class that is allowed (no secret_env_names() override).
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RUNPOD_API_KEY", _FAKE_MANAGEMENT_KEY)
    term_log = tmp_path / "term.log"
    marker = tmp_path / "child.txt"
    provider = _write_provider(
        tmp_path / "p.py",
        provision_body="""
self._instance = InstanceInfo(
    instance_id="py-1",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.1,
    api_key="ci-key",
)
return self._instance
""",
        wait_body="""
self._instance.api_key = os.environ["RUNPOD_API_KEY"]
return "https://fake.invalid/v1"
""",
        terminate_body=_logging_body(term_log, "str(instance_id)"),
    )
    timers = _install_fake_timer(monkeypatch)
    bench_calls = _fake_benchmark_guard(monkeypatch)
    key = f"{provider.resolve()}:PyProvider"
    rc = _run_flagged_command(command, key, tmp_path, marker)
    out, err = capsys.readouterr()
    assert rc == 2
    assert term_log.read_text(encoding="utf-8").splitlines() == ["py-1"]
    assert not marker.exists()
    assert bench_calls == []
    assert _FAKE_MANAGEMENT_KEY not in out
    assert _FAKE_MANAGEMENT_KEY not in err
    assert "RUNPOD_API_KEY" in err
    expected_interval = 1800.0 if command == "bench" else 3600.0
    assert any(timer.interval == expected_interval for timer in timers)


# ---------------------------------------------------------------------------
# Review 20 (design v23): names stripped on reuse, status and down include the selected
# definition's and the loaded class's; a Python record never falls back to runpod, is
# never overwritten by another provider type, and is refused when its definition now
# names a different file or class.
# ---------------------------------------------------------------------------


def _python_state_record(provider: Any = "my-py", *, instance_id: str = "py-1") -> dict[str, Any]:
    record = _direct_record(str(provider), instance_id=instance_id)
    if provider is _MISSING:
        record.pop("provider")
    else:
        record["provider"] = provider
    record.update(
        {
            "provider_kind": "python",
            "managed_lifecycle": True,
            "billing": True,
            "secret_env_names": [],
        }
    )
    return record


_MISSING = object()


def _block_network(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Refuse every HTTP request and name lookup in this test; returns the attempts."""
    import socket

    import httpx

    attempts: list[str] = []

    def _refuse_request(self: Any, request: Any) -> Any:
        attempts.append(f"http:{request.url.host}")
        raise httpx.ConnectError("network blocked in tests", request=request)

    def _refuse_lookup(host: Any, *args: Any, **kwargs: Any) -> Any:
        attempts.append(f"dns:{host}")
        raise OSError("network blocked in tests")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _refuse_request)
    monkeypatch.setattr(socket, "getaddrinfo", _refuse_lookup)
    return attempts


def _logging_command_definition(
    isolate_commandinfer_config_dir: Path,
    name: str,
    log: Path,
    *,
    provision_id: str = "cmd-1",
    env_names: Sequence[str] = (),
    secret_env: Sequence[str] = (),
) -> Path:
    # Each control command appends {"cmd": ..., "env": {name: present?}} to ``log``.
    script = (
        "import sys, os, json; "
        f"open({str(log)!r}, 'a').write(json.dumps({{'cmd': sys.argv[1], 'env': "
        f"{{n: n in os.environ for n in {list(env_names)!r}}}}}) + '\\n'); "
        "print(json.dumps({"
        f"'provision': {{'instance_id': {provision_id!r}, "
        "'endpoint_url': 'https://fake.invalid/v1'}, "
        "'status': {'status': 'terminated'}, 'terminate': {}}[sys.argv[1]]))"
    )
    extra: dict[str, Any] = {
        "provision": [sys.executable, "-c", script, "provision"],
        "status": [sys.executable, "-c", script, "status"],
        "terminate": [sys.executable, "-c", script, "terminate"],
    }
    if secret_env:
        extra["secret_env"] = list(secret_env)
    return _write_command_definition(
        isolate_commandinfer_config_dir,
        name,
        extra=extra,
    )


def _log_entries(log: Path) -> list[dict[str, Any]]:
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line]


def _reuse_argv(command: str, state: Path, tmp_path: Path, child: list[str]) -> list[str]:
    if command == "exec-reuse":
        return _state_args(state, "exec", "--instance-id", "py-1", "--", *child)
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(json.dumps({"id": "t1", "cmd": child}) + "\n", encoding="utf-8")
    return _state_args(
        state,
        "batch",
        "--instance-id",
        "py-1",
        "--tasks",
        str(tasks),
        "--output-dir",
        str(tmp_path / "out"),
        "--concurrency",
        "1",
    )


@pytest.mark.parametrize("command", ["exec", "batch"])
def test_python_reuse_keeps_selected_yaml_secrets_when_listing_fails(
    command: str,
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    # The readiness probe of the fake endpoint is refused locally (it never leaves).
    _block_network(monkeypatch)
    monkeypatch.setenv("NEW_CONTROL_TOKEN", "new-control-secret-value")
    state = tmp_path / "state.json"
    dump = tmp_path / "child-env.json"
    provider = _write_provider(tmp_path / "p.py", default_instance_id="py-1")
    _write_yaml_definition(isolate_commandinfer_config_dir, "my-py", path=str(provider))
    assert cli.main(_state_args(state, "up", "--provider", "my-py", "--config", "qwen3.8-27b")) == 0
    # Only the selected YAML declares the new name after up.
    _write_yaml_definition(
        isolate_commandinfer_config_dir,
        "my-py",
        path=str(provider),
        extra_yaml="secret_env:\n  - NEW_CONTROL_TOKEN\n",
    )
    providers_dir = (isolate_commandinfer_config_dir / "providers").resolve()
    original_iterdir = Path.iterdir

    def _iterdir(self: Path) -> Any:
        if self.resolve() == providers_dir:
            raise PermissionError("listing denied")
        return original_iterdir(self)

    # Listing the definitions fails; opening the selected file by name still works.
    monkeypatch.setattr(Path, "iterdir", _iterdir)
    script = _child_env_script(dump, "NEW_CONTROL_TOKEN")
    rc = cli.main(_reuse_argv(f"{command}-reuse", state, tmp_path, [sys.executable, "-c", script]))
    assert rc == 0
    assert json.loads(dump.read_text(encoding="utf-8")) == [None]


def test_mixed_down_all_strips_current_python_class_secret_from_command_controls(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    network = _block_network(monkeypatch)
    monkeypatch.setenv("NEW_CLOUD_TOKEN", "new-cloud-secret-value")
    state = tmp_path / "state.json"
    log = tmp_path / "command-control.log"
    py_term_log = tmp_path / "py-term.log"
    # The class declares a new name after up; neither the record nor the YAML has it.
    provider = _write_provider(
        tmp_path / "p.py",
        capabilities=(
            "ProviderCapabilities(billing=True, managed_lifecycle=True, "
            "secret_env=('NEW_CLOUD_TOKEN',))"
        ),
        terminate_body=_logging_body(py_term_log, "str(instance_id)"),
    )
    _write_yaml_definition(isolate_commandinfer_config_dir, "my-py", path=str(provider))
    _logging_command_definition(
        isolate_commandinfer_config_dir, "mycmd", log, env_names=["NEW_CLOUD_TOKEN"]
    )
    cli.save_state(
        state,
        {
            "py-1": _python_state_record(),
            "cmd-1": _direct_record("mycmd", instance_id="cmd-1"),
        },
    )
    rc = cli.main(_state_args(state, "down", "--all"))
    assert rc == 0
    assert network == []
    assert cli.load_state(state) == {}
    assert py_term_log.read_text(encoding="utf-8").splitlines() == ["py-1"]
    entries = _log_entries(log)
    commands = {entry["cmd"] for entry in entries}
    assert {"terminate", "status"} <= commands
    assert all(entry["env"] == {"NEW_CLOUD_TOKEN": False} for entry in entries)


_KIND_COMMANDS = ["down", "down-all-mixed", "status", "exec-reuse"]


@pytest.mark.parametrize("command", _KIND_COMMANDS)
def test_python_kind_with_missing_provider_never_falls_back_to_runpod(
    command: str,
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    err = _run_python_kind_bad_provider(command, _MISSING, tmp_path, monkeypatch, capsys)
    assert "provider name is missing or invalid" in err


@pytest.mark.parametrize("command", _KIND_COMMANDS)
@pytest.mark.parametrize("provider_value", ["", 7], ids=["empty", "int"])
def test_python_kind_with_invalid_provider_never_falls_back_to_runpod(
    command: str,
    provider_value: Any,
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Protective: an empty or non-string provider was already refused before review 20.
    _run_python_kind_bad_provider(command, provider_value, tmp_path, monkeypatch, capsys)


def _run_python_kind_bad_provider(
    command: str,
    provider_value: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> str:
    from commandinfer.providers.runpod import RunPodProvider

    monkeypatch.chdir(tmp_path)
    network = _block_network(monkeypatch)
    state = tmp_path / "state.json"
    marker = tmp_path / "child.txt"
    saved = {"py-1": _python_state_record(provider_value)}
    if command == "down-all-mixed":
        saved["a-runpod-id"] = _direct_record("runpod", instance_id="a-runpod-id")
    cli.save_state(state, saved)
    original = cli.load_state(state)
    runpod_calls: list[str] = []
    for method in ("terminate", "wait_until_ready", "get_cost_estimate"):
        monkeypatch.setattr(
            RunPodProvider,
            method,
            lambda self, *a, _m=method, **k: runpod_calls.append(_m),
        )
    monkeypatch.setattr(
        RunPodProvider,
        "endpoint_for_record",
        classmethod(lambda cls, record: runpod_calls.append("endpoint_for_record") or ""),
    )
    child = [sys.executable, "-c", f"open({str(marker)!r}, 'w').write('ran')"]
    if command == "down":
        argv = _state_args(state, "down", "py-1")
    elif command == "down-all-mixed":
        argv = _state_args(state, "down", "--all")
    elif command == "status":
        argv = _state_args(state, "status")
    else:
        argv = _reuse_argv(command, state, tmp_path, child)
    capsys.readouterr()
    rc = cli.main(argv)
    out, err = capsys.readouterr()
    assert rc == 2
    assert network == []
    assert runpod_calls == []
    assert cli.load_state(state) == original
    assert not marker.exists()
    assert "Terminated pod" not in out
    return err


@pytest.mark.parametrize("command", ["up", "exec", "batch"])
def test_command_provision_cannot_overwrite_python_record_after_kind_change(
    command: str,
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    network = _block_network(monkeypatch)
    state = tmp_path / "state.json"
    log = tmp_path / "command-control.log"
    marker = tmp_path / "child.txt"
    cli.save_state(state, {"py-1": _python_state_record()})
    original = cli.load_state(state)
    # The same name is now a command definition whose provision returns the same ID.
    _logging_command_definition(isolate_commandinfer_config_dir, "my-py", log, provision_id="py-1")
    capsys.readouterr()
    # A short readiness timeout only bounds an implementation that overwrites the record
    # and then waits; the collision is decided before any wait.
    argv = _python_command_args(command, state, "my-py", tmp_path, marker, "--timeout", "1")
    rc = cli.main(argv)
    capsys.readouterr()
    assert cli.load_state(state) == original
    assert rc == 2
    assert network == []
    commands = [entry["cmd"] for entry in _log_entries(log)]
    assert "provision" in commands
    assert "terminate" not in commands
    assert not marker.exists()


_TARGET_MARKER_SOURCE = """
open({log!r}, "a", encoding="utf-8").write({label!r} + "\\n")
"""


@pytest.mark.parametrize("command", ["down", "down-all", "status", "exec-reuse", "batch-reuse"])
def test_python_yaml_target_change_refuses_stop_before_loading(
    command: str,
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from commandinfer.providers.runpod import RunPodProvider

    monkeypatch.chdir(tmp_path)
    network = _block_network(monkeypatch)
    state = tmp_path / "state.json"
    loads = tmp_path / "loads.log"
    term_log = tmp_path / "term.log"
    marker = tmp_path / "child.txt"
    paths = {}
    for label, class_name in (("a", "CloudA"), ("b", "CloudB")):
        paths[label] = _write_provider(
            tmp_path / f"cloud_{label}.py",
            class_name=class_name,
            top_level=_TARGET_MARKER_SOURCE.format(log=str(loads), label=label),
            default_instance_id="py-1",
            terminate_body=_logging_body(term_log, f"{label!r} + ':' + str(instance_id)"),
        )
    _write_yaml_definition(
        isolate_commandinfer_config_dir, "my-py", path=str(paths["a"]), class_name="CloudA"
    )
    assert cli.main(_state_args(state, "up", "--provider", "my-py", "--config", "qwen3.8-27b")) == 0
    if command == "down-all":
        saved = cli.load_state(state)
        saved["a-runpod-id"] = _direct_record("runpod", instance_id="a-runpod-id")
        cli.save_state(state, saved)
    # Same name, same billing and lifecycle, another file and class.
    _write_yaml_definition(
        isolate_commandinfer_config_dir, "my-py", path=str(paths["b"]), class_name="CloudB"
    )
    loads.unlink(missing_ok=True)
    original = cli.load_state(state)
    runpod_terminated: list[str] = []
    monkeypatch.setattr(
        RunPodProvider, "terminate", lambda self, iid: runpod_terminated.append(iid)
    )
    child = [sys.executable, "-c", f"open({str(marker)!r}, 'w').write('ran')"]
    if command == "down":
        argv = _state_args(state, "down", "py-1")
    elif command == "down-all":
        argv = _state_args(state, "down", "--all")
    elif command == "status":
        argv = _state_args(state, "status")
    else:
        argv = _reuse_argv(command, state, tmp_path, child)
    capsys.readouterr()
    rc = cli.main(argv)
    out, err = capsys.readouterr()
    assert rc == 2
    assert network == []
    assert not loads.exists()
    assert not term_log.exists()
    assert runpod_terminated == []
    assert cli.load_state(state) == original
    assert not marker.exists()
    assert "Terminated pod" not in out
    assert "different Python provider file or class" in err


# ---------------------------------------------------------------------------
# Review 21 (design v24): a Python record of another file or class is never overwritten
# by a new provisioning that returns the same ID, and non-Python removals keep a record
# that is now a Python provider record.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("change", ["file", "class"])
@pytest.mark.parametrize("command", ["up", "exec", "batch"])
def test_python_provision_cannot_overwrite_record_of_another_target(
    command: str,
    change: str,
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    network = _block_network(monkeypatch)
    state = tmp_path / "state.json"
    calls = tmp_path / "calls.log"
    marker = tmp_path / "child.txt"

    def _source(class_name: str) -> str:
        return _provider_source(
            class_name=class_name,
            default_instance_id="py-1",
            wait_body=_logging_body(calls, f"{class_name!r} + ':wait'")
            + "return 'https://fake.invalid/v1'\n",
            terminate_body=_logging_body(calls, f"{class_name!r} + ':terminate'"),
        )

    cloud_a = tmp_path / "cloud_a.py"
    cloud_a.write_text(_source("CloudA"), encoding="utf-8")
    if change == "file":
        # Only the file differs: cloud_b.py defines a class with the same name.
        new_path = tmp_path / "cloud_b.py"
        new_class = "CloudA"
        new_path.write_text(_source("CloudA"), encoding="utf-8")
    else:
        new_class = "CloudB"
        new_path = cloud_a
        # The same file also defines CloudB (the second class reuses the same imports).
        second = _source("CloudB")
        cloud_a.write_text(
            _source("CloudA") + "\n\n" + second[second.index("class CloudB") :],
            encoding="utf-8",
        )
    _write_yaml_definition(
        isolate_commandinfer_config_dir, "my-py", path=str(cloud_a), class_name="CloudA"
    )
    assert cli.main(_state_args(state, "up", "--provider", "my-py", "--config", "qwen3.8-27b")) == 0
    original = cli.load_state(state)
    calls.unlink(missing_ok=True)
    # Same name, another file or class; its provision returns the same ID.
    _write_yaml_definition(
        isolate_commandinfer_config_dir, "my-py", path=str(new_path), class_name=new_class
    )
    capsys.readouterr()
    rc = cli.main(_python_command_args(command, state, "my-py", tmp_path, marker))
    err = capsys.readouterr().err
    assert cli.load_state(state) == original
    assert rc == 2
    # Refused as a collision after CloudB provisioned the same ID (not a load failure).
    assert "already tracked" in err
    assert not calls.exists()
    assert not marker.exists()
    assert network == []


def _replace_with_python_record(state: Path, instance_id: str) -> dict[str, Any]:
    replacement = _python_state_record("my-py", instance_id=instance_id)
    replacement["hourly_cost_usd"] = 0.25

    def _mutate(data: dict[str, Any]) -> None:
        data[instance_id] = dict(replacement)

    cli.update_state(state, _mutate)
    return replacement


@pytest.mark.parametrize("kind", ["command", "runpod"])
def test_non_python_down_keeps_python_record_created_during_termination(
    kind: str,
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from commandinfer.providers.command import CommandProvider
    from commandinfer.providers.runpod import RunPodProvider

    monkeypatch.chdir(tmp_path)
    network = _block_network(monkeypatch)
    state = tmp_path / "state.json"
    log = tmp_path / "command-control.log"
    events: list[str] = []
    replaced: dict[str, Any] = {}
    if kind == "command":
        _logging_command_definition(isolate_commandinfer_config_dir, "mycmd", log)
        record = _direct_record("mycmd", instance_id="worker-1")
        owner: Any = CommandProvider
        original_terminate = CommandProvider.terminate
    else:
        monkeypatch.setenv("RUNPOD_API_KEY", "fake-runpod-key-for-tests")
        record = _direct_record("runpod", instance_id="worker-1")
        owner = RunPodProvider
        original_terminate = None

    def _terminate(self: Any, instance_id: str) -> None:
        if original_terminate is not None:
            original_terminate(self, instance_id)
        events.append("terminate:" + instance_id)
        # Right before this stop completes, another command removed the old record and
        # saved a new Python record under the same ID.
        replaced.update(_replace_with_python_record(state, instance_id))

    monkeypatch.setattr(owner, "terminate", _terminate)
    cli.save_state(state, {"worker-1": record})
    rc = cli.main(_state_args(state, "down", "worker-1"))
    captured = capsys.readouterr()
    assert rc == 0
    assert events == ["terminate:worker-1"]
    assert cli.load_state(state) == {"worker-1": replaced}
    assert "Terminated pod worker-1" in captured.out
    assert "record was left in place" in captured.err
    assert network == []


def test_command_provisional_record_removal_hook_keeps_python_record(
    tmp_path: Path,
) -> None:
    state = tmp_path / "state.json"
    hooks: dict[str, Any] = {}

    class _CommandLike:
        provider_kind = "command"

        def set_provision_record_hooks(self, on_record: Any, on_remove: Any) -> None:
            hooks["on_record"] = on_record
            hooks["on_remove"] = on_remove

    cli._configure_command_provision_hooks(_CommandLike(), state, "command:mycmd", in_use_by=None)
    hooks["on_record"]("worker-1", {"gpu_type": "gpu-test", "model_config": "m"})
    assert "worker-1" in cli.load_state(state)
    replacement = _replace_with_python_record(state, "worker-1")
    hooks["on_remove"]("worker-1")
    assert cli.load_state(state) == {"worker-1": replacement}


@pytest.mark.parametrize("command", ["exec", "batch"])
def test_managed_stop_hook_keeps_python_record(command: str, tmp_path: Path) -> None:
    from commandinfer.providers.base import InstanceInfo

    state = tmp_path / "state.json"
    hooks = cli._build_managed_hooks(state, command, object(), "runpod")
    instance = InstanceInfo(
        instance_id="worker-1",
        endpoint_url="https://fake.invalid/v1",
        provider="runpod",
        gpu_type="gpu-test",
        model_config="qwen3.8-27b",
    )
    hooks["on_provisioned"](instance)
    assert "worker-1" in cli.load_state(state)
    replacement = _replace_with_python_record(state, "worker-1")
    hooks["on_terminated"](instance)
    assert cli.load_state(state) == {"worker-1": replacement}


def test_non_python_up_failure_cleanup_keeps_python_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from commandinfer.providers.base import (
        ComputeProvider,
        InstanceInfo,
        ProviderCapabilities,
    )
    from commandinfer.providers.registry import register_provider, unregister_provider

    monkeypatch.chdir(tmp_path)
    network = _block_network(monkeypatch)
    state = tmp_path / "state.json"
    replaced: dict[str, Any] = {}
    events: list[str] = []

    class _FailReadyProvider(ComputeProvider):
        name = "fail-ready"
        capabilities = ProviderCapabilities(
            billing=False, managed_lifecycle=True, default_concurrency=1
        )

        def provision(self, gpu_type, model_config, volume_id=None, vllm_overrides=None):
            return InstanceInfo(
                instance_id="worker-1",
                endpoint_url="https://fake.invalid/v1",
                provider=self.name,
                gpu_type=gpu_type,
                model_config=model_config,
            )

        def wait_until_ready(self, instance_id, timeout=180):
            raise RuntimeError("never ready")

        def get_cost_estimate(self, instance_id):
            return 0.0

        def terminate(self, instance_id):
            events.append("terminate:" + instance_id)
            replaced.update(_replace_with_python_record(state, instance_id))

    register_provider("fail-ready", _FailReadyProvider)
    try:
        # A built-in style provider's readiness failure is re-raised after cleanup.
        with pytest.raises(RuntimeError, match="never ready"):
            cli.main(
                _state_args(state, "up", "--provider", "fail-ready", "--config", "qwen3.8-27b")
            )
    finally:
        unregister_provider("fail-ready")
    capsys.readouterr()
    assert events == ["terminate:worker-1"]
    assert cli.load_state(state) == {"worker-1": replaced}
    assert network == []


# ---------------------------------------------------------------------------
# Review 22 (design v25): a re-provisioning of the same ID never replaces a record whose
# billing or stop responsibility differs, and a Python record's owner check also needs
# the same type and provisioning target.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("at_up", "at_next"), _DECLARATION_CHANGES, ids=_DECLARATION_IDS)
def test_python_reprovision_cannot_replace_record_with_changed_lifecycle(
    at_up: tuple[bool, bool],
    at_next: tuple[bool, bool],
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    calls = tmp_path / "calls.log"
    # Same file and class; the declaration is read from the environment at import.
    provider = _write_provider(
        tmp_path / "p.py",
        top_level=_SWITCHED_CAPS_SOURCE,
        capabilities="ProviderCapabilities(billing=_BILLING, managed_lifecycle=_MANAGED)",
        default_instance_id="py-1",
        wait_body=_logging_body(calls, '"wait"') + "return 'https://fake.invalid/v1'\n",
        terminate_body=_logging_body(calls, '"terminate:" + str(instance_id)'),
    )
    _write_yaml_definition(isolate_commandinfer_config_dir, "my-py", path=str(provider))
    _set_declaration(monkeypatch, at_up)
    up_argv = _state_args(state, "up", "--provider", "my-py", "--config", "qwen3.8-27b")
    assert cli.main(up_argv) == 0
    original = cli.load_state(state)
    calls.unlink(missing_ok=True)
    # Between commands the same class now declares other responsibilities; provisioning
    # returns the same ID.
    _set_declaration(monkeypatch, at_next)
    capsys.readouterr()
    rc = cli.main(up_argv)
    err = capsys.readouterr().err
    assert cli.load_state(state) == original
    assert rc == 2
    assert "already tracked" in err
    assert not calls.exists()


_FIXED_CREATED_AT = "2026-03-03T03:03:03+00:00"


def _other_target(record: Mapping[str, Any]) -> dict[str, Any]:
    replacement = dict(record)
    target = dict(record["python_target"])
    target["class"] = "AnotherClass"
    replacement["python_target"] = target
    return replacement


def test_python_down_keeps_replacement_with_same_name_and_time_but_different_target(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    sync = _install_provider_sync(monkeypatch)
    provider = _write_provider(
        tmp_path / "p.py",
        default_instance_id="py-1",
        terminate_body=f"""
{_SYNC_IMPORT}
_sync_module.sync.on_terminate(instance_id)
""",
    )
    _write_yaml_definition(isolate_commandinfer_config_dir, "my-py", path=str(provider))
    sync.on_terminate = lambda instance_id: None  # type: ignore[attr-defined]
    assert cli.main(_state_args(state, "up", "--provider", "my-py", "--config", "qwen3.8-27b")) == 0
    saved = cli.load_state(state)
    saved["py-1"]["created_at"] = _FIXED_CREATED_AT
    cli.save_state(state, saved)
    # Same ID, provider name and creation time; only the provisioning target differs.
    replacement = _other_target(saved["py-1"])

    def _replace(instance_id: str) -> None:
        sync.record("terminate:" + instance_id)
        cli.update_state(state, lambda data: data.__setitem__(instance_id, dict(replacement)))

    sync.on_terminate = _replace  # type: ignore[attr-defined]
    capsys.readouterr()
    rc = cli.main(_state_args(state, "down", "py-1"))
    captured = capsys.readouterr()
    assert rc == 0
    assert sync.events == ["terminate:py-1"]
    assert cli.load_state(state) == {"py-1": replacement}
    assert "record was left in place" in captured.err


@pytest.mark.parametrize("command", ["exec", "up"])
def test_python_ready_update_rejects_same_name_and_time_but_different_target(
    command: str,
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    marker = tmp_path / "child.txt"
    sync = _install_provider_sync(monkeypatch)
    replaced: dict[str, Any] = {}

    def _replace_record() -> None:
        current = cli.load_state(state)["own-id"]
        assert current["created_at"] == _FIXED_CREATED_AT
        replaced.update(_other_target(current))
        cli.update_state(state, lambda data: data.__setitem__("own-id", dict(replaced)))

    sync.on_wait = _replace_record
    provider = _write_provider(
        tmp_path / "p.py",
        import_extra="import datetime as _dt",
        provision_body=f"""return InstanceInfo(
    instance_id="own-id",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.1,
    api_key="ci-infer-key",
    created_at=_dt.datetime.fromisoformat({_FIXED_CREATED_AT!r}),
)""",
        wait_body=f"""
{_SYNC_IMPORT}
_sync_module.sync.on_wait()
return "https://fake.invalid/v1"
""",
        terminate_body=_sync_terminate_body(),
    )
    _write_yaml_definition(isolate_commandinfer_config_dir, "my-py", path=str(provider))
    rc = cli.main(_python_command_args(command, state, "my-py", tmp_path, marker))
    assert replaced
    assert cli.load_state(state) == {"own-id": replaced}
    assert rc == 1
    assert not marker.exists()
    assert sync.termination_ids == ["own-id"]
    captured = capsys.readouterr()
    assert "was replaced or removed" in captured.err
    assert "[ready]" not in captured.out


# ---------------------------------------------------------------------------
# Review 23: the provider list never reads a definition whose name does not collide,
# and temporary state files next to ../state.json use the collapsed parent (as mkstemp
# did) so a long working directory still works.
# ---------------------------------------------------------------------------


def _record_opens(monkeypatch: pytest.MonkeyPatch, watched: Path) -> list[str]:
    """Record (and refuse) every attempt to open ``watched``; nothing is really opened."""
    import builtins

    opened: list[str] = []
    target = os.path.realpath(watched)
    original_path_open = Path.open
    original_open = builtins.open
    original_os_open = os.open

    def _is_watched(file: Any) -> bool:
        try:
            return os.path.realpath(os.fspath(file)) == target
        except TypeError:
            return False

    def _path_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        if _is_watched(self):
            opened.append("Path.open")
            raise OSError(errno.EIO, "opening the watched definition is refused in tests")
        return original_path_open(self, *args, **kwargs)

    def _builtin_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        if _is_watched(file):
            opened.append("open")
            raise OSError(errno.EIO, "opening the watched definition is refused in tests")
        return original_open(file, *args, **kwargs)

    def _os_open(path: Any, *args: Any, **kwargs: Any) -> Any:
        if _is_watched(path):
            opened.append("os.open")
            raise OSError(errno.EIO, "opening the watched definition is refused in tests")
        return original_os_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", _path_open)
    monkeypatch.setattr(builtins, "open", _builtin_open)
    monkeypatch.setattr(os, "open", _os_open)
    return opened


def test_available_providers_does_not_read_noncolliding_definitions(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from commandinfer.providers.registry import available_providers

    unused = _write_command_definition(isolate_commandinfer_config_dir, "unused")
    # A Python definition with a built-in name: read, and no command: candidate.
    _write_yaml_definition(isolate_commandinfer_config_dir, "runpod", path=str(tmp_path / "p.py"))
    opened = _record_opens(monkeypatch, unused)
    names = available_providers()
    assert opened == []
    assert "unused" in names
    assert "runpod" in names
    assert "command:runpod" not in names


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_help_and_runpod_down_do_not_open_unselected_fifo(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from commandinfer.providers.runpod import RunPodProvider

    monkeypatch.chdir(tmp_path)
    providers_dir = isolate_commandinfer_config_dir / "providers"
    providers_dir.mkdir(parents=True, exist_ok=True)
    fifo = providers_dir / "unused.yaml"
    os.mkfifo(fifo)
    # Any attempt to open the pipe is recorded and refused, so nothing waits on it.
    opened = _record_opens(monkeypatch, fifo)
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--help"])
    assert excinfo.value.code == 0
    assert opened == []

    monkeypatch.setenv("RUNPOD_API_KEY", "fake-runpod-key-for-tests")
    terminated: list[str] = []
    monkeypatch.setattr(RunPodProvider, "terminate", lambda self, iid: terminated.append(iid))
    state = tmp_path / "state.json"
    cli.save_state(state, {"pod-1": _direct_record("runpod", instance_id="pod-1")})
    capsys.readouterr()
    rc = cli.main(_state_args(state, "down", "pod-1"))
    assert rc == 0
    assert terminated == ["pod-1"]
    assert cli.load_state(state) == {}
    assert opened == []


_LONG_DIR_NAME = "d" * 120


def _long_cwd_with_temp_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Work in a long directory; temporary state files longer than the collapsed path
    allows fail with ENAMETOOLONG (a fake limit, not the OS's)."""
    long_dir = tmp_path / _LONG_DIR_NAME
    long_dir.mkdir()
    monkeypatch.chdir(long_dir)
    limit = len(str(tmp_path.absolute())) + 60
    original_os_open = os.open

    def _limited_open(path: Any, *args: Any, **kwargs: Any) -> Any:
        text = os.fspath(path)
        if ".state.json." in os.path.basename(text) and len(text) > limit:
            raise OSError(errno.ENAMETOOLONG, "File name too long", text)
        return original_os_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", _limited_open)
    return Path("..") / "state.json"


def test_command_state_probe_accepts_long_cwd_with_parent_reference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _long_cwd_with_temp_limit(tmp_path, monkeypatch)
    assert cli._state_writable_reason(state) is None
    assert [p.name for p in tmp_path.iterdir() if p.name.endswith(".probe")] == []


def test_state_save_accepts_long_cwd_with_parent_reference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _long_cwd_with_temp_limit(tmp_path, monkeypatch)
    record = _direct_record("runpod", instance_id="pod-1")
    cli.save_state(state, {"pod-1": record})
    assert cli.load_state(tmp_path / "state.json") == {"pod-1": record}
    assert [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="needs symbolic links")
def test_state_temp_parent_does_not_collapse_across_symlink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Protective: "link/../" is another folder than "." when link points elsewhere; the
    # temporary file must stay next to the real state file.
    real_parent = tmp_path / "real" / "inner"
    real_parent.mkdir(parents=True)
    work = tmp_path / "work"
    work.mkdir()
    (work / "link").symlink_to(real_parent)
    monkeypatch.chdir(work)
    temp_parents: list[tuple[int, int]] = []
    original_os_open = os.open

    def _recording_open(path: Any, *args: Any, **kwargs: Any) -> Any:
        fd = original_os_open(path, *args, **kwargs)
        text = os.fspath(path)
        if ".state.json." in os.path.basename(text):
            parent = os.stat(os.path.dirname(text))
            temp_parents.append((parent.st_dev, parent.st_ino))
        return fd

    monkeypatch.setattr(os, "open", _recording_open)
    state = Path("link") / ".." / "state.json"
    record = _direct_record("runpod", instance_id="pod-1")
    cli.save_state(state, {"pod-1": record})
    assert cli.load_state(tmp_path / "real" / "state.json") == {"pod-1": record}
    assert not (work / "state.json").exists()
    # The temporary file was created in the real parent folder (same device and inode).
    real = os.stat(tmp_path / "real")
    assert temp_parents
    assert set(temp_parents) == {(real.st_dev, real.st_ino)}


# ---------------------------------------------------------------------------
# Review 24: a selected command definition is read once to resolve it (as on a3b2e39);
# the mapping read to find its kind is validated directly.
# ---------------------------------------------------------------------------


def _open_once_then_fail(monkeypatch: pytest.MonkeyPatch, watched: Path) -> list[str]:
    """The first open of ``watched`` reads the real file; any later open fails."""
    import builtins

    opened: list[str] = []
    target = os.path.realpath(watched)
    original_path_open = Path.open
    original_open = builtins.open

    def _check(file: Any, how: str) -> None:
        try:
            same = os.path.realpath(os.fspath(file)) == target
        except TypeError:
            same = False
        if same:
            opened.append(how)
            if len(opened) > 1:
                raise OSError(errno.EIO, "second read of the definition")

    def _path_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        _check(self, "Path.open")
        return original_path_open(self, *args, **kwargs)

    def _builtin_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        _check(file, "open")
        return original_open(file, *args, **kwargs)

    monkeypatch.setattr(Path, "open", _path_open)
    monkeypatch.setattr(builtins, "open", _builtin_open)
    return opened


def test_provider_check_reads_command_definition_once(
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    definition = _write_command_definition(isolate_commandinfer_config_dir, "lab")
    opened = _open_once_then_fail(monkeypatch, definition)
    rc = cli.main(["provider", "check", "lab"])
    out = capsys.readouterr().out
    assert rc == 0
    assert opened == ["Path.open"]
    assert "definition=lab kind=command valid=yes" in out


def test_get_provider_class_reads_command_definition_once(
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from commandinfer.providers.command import CommandProvider
    from commandinfer.providers.registry import get_provider_class

    definition = _write_command_definition(isolate_commandinfer_config_dir, "lab")
    opened = _open_once_then_fail(monkeypatch, definition)
    provider_cls = get_provider_class("lab")
    assert isinstance(provider_cls, type)
    assert issubclass(provider_cls, CommandProvider)
    assert opened == ["Path.open"]


# Reads of the selected command YAML by each command on a3b2e39 (measured with the
# all-definitions secret scan replaced, which is unchanged from a3b2e39). Resolution
# must not read it more often than that.
_A3B2E39_COMMAND_YAML_READS = {
    "up": 5,
    "exec": 6,
    "batch": 5,
    "status": 2,
    "down": 1,
    "exec-reuse": 3,
}


@pytest.mark.parametrize("command", sorted(_A3B2E39_COMMAND_YAML_READS))
def test_command_resolution_reads_selected_definition_no_more_than_main(
    command: str,
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import builtins

    import commandinfer.providers.registry as registry

    monkeypatch.chdir(tmp_path)
    _block_network(monkeypatch)
    log = tmp_path / "command-control.log"
    definition = _logging_command_definition(
        isolate_commandinfer_config_dir, "lab", log, provision_id="lab-1"
    )
    monkeypatch.setattr(registry, "command_definition_secret_env_names", lambda **_: ())
    state = tmp_path / "state.json"
    if command in ("status", "down", "exec-reuse"):
        cli.save_state(state, {"lab-1": _direct_record("lab", instance_id="lab-1")})
    opened: list[str] = []
    target = os.path.realpath(definition)
    original_path_open = Path.open
    original_open = builtins.open

    def _count(file: Any) -> None:
        try:
            if os.path.realpath(os.fspath(file)) == target:
                opened.append("open")
        except TypeError:
            pass

    def _path_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        _count(self)
        return original_path_open(self, *args, **kwargs)

    def _builtin_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        _count(file)
        return original_open(file, *args, **kwargs)

    monkeypatch.setattr(Path, "open", _path_open)
    monkeypatch.setattr(builtins, "open", _builtin_open)
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(json.dumps({"id": "t", "cmd": ["true"]}) + "\n", encoding="utf-8")
    argv = {
        "up": ["up", "--provider", "lab", "--timeout", "1"],
        "exec": ["exec", "--provider", "lab", "--timeout", "1", "--", "true"],
        "batch": [
            "batch",
            "--provider",
            "lab",
            "--timeout",
            "1",
            "--tasks",
            str(tasks),
            "--output-dir",
            str(tmp_path / "out"),
            "--concurrency",
            "1",
        ],
        "status": ["status"],
        "down": ["down", "lab-1"],
        "exec-reuse": ["exec", "--instance-id", "lab-1", "--", "true"],
    }[command]
    rc = cli.main(_state_args(state, *argv))
    capsys.readouterr()
    assert opened
    assert len(opened) <= _A3B2E39_COMMAND_YAML_READS[command]
    # The command really ran: its exit code and the control commands it reached.
    expected_rc, expected_control = {
        "up": (1, "provision"),
        "exec": (1, "provision"),
        "batch": (1, "provision"),
        "status": (0, None),
        "down": (0, "terminate"),
        "exec-reuse": (0, None),
    }[command]
    assert rc == expected_rc
    controls = [entry["cmd"] for entry in _log_entries(log)]
    if expected_control is not None:
        assert expected_control in controls
    else:
        assert controls == []


# ---------------------------------------------------------------------------
# Review 25: the first resolution of a tracked record's provider (success or failure)
# is kept for the rest of status/down; a failure is reported as on a3b2e39 (exit code 2
# before any stop) and the definition is not read again.
# ---------------------------------------------------------------------------

_MISSING_TERMINATE_YAML = "kind: command\nprovision: [x]\nstatus: [x]\n"


def _first_read_fails(monkeypatch: pytest.MonkeyPatch, watched: Path, mode: str) -> list[str]:
    """``eio``: the first open fails with EIO, later opens succeed. ``missing-key``: the
    first read returns a definition without ``terminate``, later opens are refused."""
    import builtins
    import io

    opened: list[str] = []
    target = os.path.realpath(watched)
    original_path_open = Path.open
    original_open = builtins.open

    def _hit(file: Any) -> bool:
        try:
            return os.path.realpath(os.fspath(file)) == target
        except TypeError:
            return False

    def _fake(file: Any, opener: Any, *args: Any, **kwargs: Any) -> Any:
        if not _hit(file):
            return opener(file, *args, **kwargs)
        opened.append("open")
        if mode == "eio":
            if len(opened) == 1:
                raise OSError(errno.EIO, "Input/output error")
            return opener(file, *args, **kwargs)
        if len(opened) == 1:
            return io.StringIO(_MISSING_TERMINATE_YAML)
        raise OSError(errno.EIO, "second read refused")

    monkeypatch.setattr(
        Path, "open", lambda self, *a, **k: _fake(self, original_path_open, *a, **k)
    )
    monkeypatch.setattr(builtins, "open", lambda f, *a, **k: _fake(f, original_open, *a, **k))
    return opened


@pytest.mark.parametrize("mode", ["eio", "missing-key"])
@pytest.mark.parametrize("record_provider", ["command:lab", "lab"])
@pytest.mark.parametrize("command", ["down", "down-all", "status"])
def test_command_down_preserves_first_definition_read_error(
    command: str,
    record_provider: str,
    mode: str,
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from commandinfer.providers.command import CommandProvider

    monkeypatch.chdir(tmp_path)
    _block_network(monkeypatch)
    definition = _write_command_definition(isolate_commandinfer_config_dir, "lab")
    state = tmp_path / "state.json"
    cli.save_state(state, {"lab-1": _direct_record(record_provider, instance_id="lab-1")})
    original = cli.load_state(state)
    terminated: list[str] = []
    monkeypatch.setattr(
        CommandProvider, "terminate", lambda self, instance_id: terminated.append(instance_id)
    )
    opened = _first_read_fails(monkeypatch, definition, mode)
    argv = {
        "down": ["down", "lab-1"],
        "down-all": ["down", "--all"],
        "status": ["status"],
    }[command]
    capsys.readouterr()
    rc = cli.main(_state_args(state, *argv))
    captured = capsys.readouterr()
    assert rc == 2
    assert opened == ["open"]
    assert terminated == []
    assert cli.load_state(state) == original
    tag = "status" if command == "status" else "down"
    expected = "cannot read file" if mode == "eio" else "terminate"
    assert f"[{tag}] ERROR: Provider definition 'lab'" in captured.err
    assert expected in captured.err
    assert "Restore the provider definition or remove the tracked record manually." in (
        captured.err
    )


# ---------------------------------------------------------------------------
# Review 26: --provider given explicitly, empty IDs and the reuse checks use main()'s
# resolution and the command's resolutions; after a non-Python record fails to resolve,
# later definitions are not opened.
# ---------------------------------------------------------------------------


def _count_definition_opens(
    monkeypatch: pytest.MonkeyPatch,
    watched: Path,
    *,
    fail_first_when: Callable[[], bool] | None = None,
) -> list[str]:
    """Record opens of ``watched``. With ``fail_first_when``, the first open made while
    it returns True fails with EIO; every other open reads the real file."""
    import builtins

    opened: list[str] = []
    failed: list[bool] = []
    target = os.path.realpath(watched)
    original_path_open = Path.open
    original_open = builtins.open

    def _fake(file: Any, opener: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            same = os.path.realpath(os.fspath(file)) == target
        except TypeError:
            same = False
        if same:
            armed = fail_first_when is not None and fail_first_when()
            opened.append("armed" if armed else "open")
            if armed and not failed:
                failed.append(True)
                raise OSError(errno.EIO, "Input/output error")
        return opener(file, *args, **kwargs)

    monkeypatch.setattr(
        Path, "open", lambda self, *a, **k: _fake(self, original_path_open, *a, **k)
    )
    monkeypatch.setattr(builtins, "open", lambda f, *a, **k: _fake(f, original_open, *a, **k))
    return opened


# name: (record provider or None for an empty state, argv after --state-file, reads of
# the selected command YAML on a3b2e39 with the secret scan replaced, a3b2e39 exit code)
_A3B2E39_EXPLICIT_CASES: dict[str, tuple[str | None, list[str], int, int]] = {
    "down-id-command": ("command:lab", ["down", "lab-1", "--provider", "command:lab"], 4, 0),
    "down-id-name": ("lab", ["down", "lab-1", "--provider", "lab"], 4, 0),
    "down-all-name": ("lab", ["down", "--all", "--provider", "lab"], 4, 0),
    "down-untracked": ("lab", ["down", "untracked-1", "--provider", "lab"], 4, 0),
    "status-command": ("command:lab", ["status", "--provider", "command:lab"], 5, 0),
    "status-untracked": (
        "command:lab",
        ["status", "untracked-1", "--provider", "command:lab"],
        4,
        0,
    ),
    "status-empty-id-explicit": (None, ["status", "", "--provider", "command:lab"], 3, 0),
    "down-empty-id-explicit": (None, ["down", "", "--provider", "command:lab"], 3, 2),
    "down-empty-id": ("lab", ["down", ""], 1, 0),
    "status-empty-id": ("lab", ["status", ""], 2, 0),
    "exec-empty-id": (
        "lab",
        ["exec", "--provider", "lab", "--timeout", "1", "--instance-id", "", "--", "true"],
        7,
        1,
    ),
    "exec-missing-id": (
        "lab",
        ["exec", "--provider", "lab", "--instance-id", "missing", "--", "true"],
        4,
        2,
    ),
    "batch-missing-id": ("lab", ["batch", "--provider", "lab", "--instance-id", "missing"], 4, 2),
    "batch-budget-unknown-rate": (
        "lab",
        ["batch", "--provider", "lab", "--max-budget-usd", "5", "--instance-id", "lab-1"],
        6,
        2,
    ),
}


@pytest.mark.parametrize("case", sorted(_A3B2E39_EXPLICIT_CASES))
def test_command_resolution_with_explicit_provider_reads_no_more_than_main(
    case: str,
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import commandinfer.providers.registry as registry

    record_provider, argv, max_reads, expected_rc = _A3B2E39_EXPLICIT_CASES[case]
    monkeypatch.chdir(tmp_path)
    _block_network(monkeypatch)
    log = tmp_path / "command-control.log"
    definition = _logging_command_definition(
        isolate_commandinfer_config_dir, "lab", log, provision_id="lab-1"
    )
    monkeypatch.setattr(registry, "command_definition_secret_env_names", lambda **_: ())
    state = tmp_path / "state.json"
    if record_provider is not None:
        record = _direct_record(record_provider, instance_id="lab-1")
        if case == "batch-budget-unknown-rate":
            record["hourly_cost_usd"] = None
        cli.save_state(state, {"lab-1": record})
    if argv[0] == "batch":
        tasks = tmp_path / "tasks.jsonl"
        tasks.write_text(json.dumps({"id": "t", "cmd": ["true"]}) + "\n", encoding="utf-8")
        argv = [
            *argv,
            "--tasks",
            str(tasks),
            "--output-dir",
            str(tmp_path / "out"),
            "--concurrency",
            "1",
        ]
    opened = _count_definition_opens(monkeypatch, definition)
    rc = cli.main(_state_args(state, *argv))
    capsys.readouterr()
    assert rc == expected_rc
    assert opened
    assert len(opened) <= max_reads
    if case in ("down-id-command", "down-id-name", "down-all-name"):
        assert "terminate" in [entry["cmd"] for entry in _log_entries(log)]
        assert cli.load_state(state) == {}


@pytest.mark.parametrize(
    "case",
    ["down-id-explicit-command", "down-empty-id", "status-empty-id"],
)
def test_command_preserves_first_definition_read_error_with_explicit_or_empty_id(
    case: str,
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from commandinfer.providers.command import CommandProvider

    monkeypatch.chdir(tmp_path)
    _block_network(monkeypatch)
    definition = _write_command_definition(isolate_commandinfer_config_dir, "lab")
    state = tmp_path / "state.json"
    record_provider = "command:lab" if case == "down-id-explicit-command" else "lab"
    cli.save_state(state, {"lab-1": _direct_record(record_provider, instance_id="lab-1")})
    original = cli.load_state(state)
    terminated: list[str] = []
    monkeypatch.setattr(
        CommandProvider, "terminate", lambda self, instance_id: terminated.append(instance_id)
    )
    in_command: list[bool] = []
    if case == "down-id-explicit-command":
        # Only the first read inside cmd_down fails (main()'s own reads succeed).
        original_cmd_down = cli.cmd_down

        def _cmd_down(*args: Any, **kwargs: Any) -> int:
            in_command.append(True)
            return original_cmd_down(*args, **kwargs)

        monkeypatch.setattr(cli, "cmd_down", _cmd_down)
        argv = ["down", "lab-1", "--provider", "command:lab"]
        tag = "down"
    else:
        in_command.append(True)
        argv = ["down", ""] if case == "down-empty-id" else ["status", ""]
        tag = argv[0]
    opened = _count_definition_opens(
        monkeypatch, definition, fail_first_when=lambda: bool(in_command)
    )
    capsys.readouterr()
    rc = cli.main(_state_args(state, *argv))
    captured = capsys.readouterr()
    assert rc == 2
    # No read after the failing one.
    assert opened[-1] == "armed"
    assert opened.count("armed") == 1
    assert terminated == []
    assert cli.load_state(state) == original
    assert f"[{tag}] ERROR: Provider definition 'lab'" in captured.err
    assert "cannot read file" in captured.err
    assert "Restore the provider definition or remove the tracked record manually." in (
        captured.err
    )


@pytest.mark.parametrize("command", ["down-all", "status"])
def test_down_all_stops_opening_later_definitions_after_first_command_resolution_error(
    command: str,
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from commandinfer.providers.command import CommandProvider

    monkeypatch.chdir(tmp_path)
    _block_network(monkeypatch)
    # a-1 sorts first and its definition does not exist; b-1's definition is valid.
    second = _write_command_definition(isolate_commandinfer_config_dir, "second")
    state = tmp_path / "state.json"
    cli.save_state(
        state,
        {
            "a-1": _direct_record("command:missing", instance_id="a-1"),
            "b-1": _direct_record("command:second", instance_id="b-1"),
        },
    )
    original = cli.load_state(state)
    terminated: list[str] = []
    monkeypatch.setattr(
        CommandProvider, "terminate", lambda self, instance_id: terminated.append(instance_id)
    )
    opened = _count_definition_opens(monkeypatch, second)
    argv = ["down", "--all"] if command == "down-all" else ["status"]
    capsys.readouterr()
    rc = cli.main(_state_args(state, *argv))
    captured = capsys.readouterr()
    assert rc == 2
    assert opened == []
    assert terminated == []
    assert cli.load_state(state) == original
    assert "missing" in captured.err


# ---------------------------------------------------------------------------
# Issue #75: Python providers (experimental) follow-ups deferred from #46.
# ---------------------------------------------------------------------------


def _fixed_created_at_provider(
    path: Path,
    *,
    instance_id: str = "py-1",
    terminate_body: str = "pass",
    **kwargs: Any,
) -> Path:
    provision_body = f"""return InstanceInfo(
    instance_id={instance_id!r},
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.1,
    api_key="ci-infer-key",
    created_at=_dt.datetime.fromisoformat({_FIXED_CREATED_AT!r}),
)"""
    return _write_provider(
        path,
        import_extra="import datetime as _dt",
        provision_body=provision_body,
        terminate_body=terminate_body,
        **kwargs,
    )


def test_python_down_keeps_newer_provision_record_with_same_id_time_and_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    sync = _install_provider_sync(monkeypatch)
    sync.on_terminate = lambda instance_id: None  # type: ignore[attr-defined]
    provider = _fixed_created_at_provider(
        tmp_path / "p.py",
        terminate_body=f"""
{_SYNC_IMPORT}
_sync_module.sync.on_terminate(instance_id)
""",
    )
    key = f"{provider.resolve()}:PyProvider"
    assert cli.main(_state_args(state, "up", "--provider", key, "--config", "qwen3.8-27b")) == 0
    saved = cli.load_state(state)
    original = saved["py-1"]
    assert original["created_at"] == _FIXED_CREATED_AT
    # A second provision of the same target, ID and creation time: only its own
    # CommandInfer-generated id differs.
    replacement = dict(original)
    replacement["python_provision_id"] = "second-provision-id"
    replacement["hourly_cost_usd"] = 0.25

    def _replace(instance_id: str) -> None:
        sync.record("terminate:" + instance_id)
        cli.update_state(state, lambda data: data.__setitem__(instance_id, dict(replacement)))

    sync.on_terminate = _replace  # type: ignore[attr-defined]
    capsys.readouterr()
    rc = cli.main(_state_args(state, "down", "py-1", "--provider", key))
    captured = capsys.readouterr()
    assert rc == 0
    assert sync.events == ["terminate:py-1"]
    assert cli.load_state(state) == {"py-1": replacement}
    assert "record was left in place" in captured.err


@pytest.mark.parametrize("command", ["exec", "up"])
def test_python_ready_update_rejects_same_id_time_and_target_from_newer_provision(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    marker = tmp_path / "child.txt"
    sync = _install_provider_sync(monkeypatch)
    replaced: dict[str, Any] = {}

    def _replace_record() -> None:
        current = cli.load_state(state)["own-id"]
        assert current["created_at"] == _FIXED_CREATED_AT
        replaced.update(current)
        replaced["python_provision_id"] = "another-provision-id"
        replaced["hourly_cost_usd"] = 0.25
        cli.update_state(state, lambda data: data.__setitem__("own-id", dict(replaced)))

    sync.on_wait = _replace_record
    provider = _fixed_created_at_provider(
        tmp_path / "p.py",
        instance_id="own-id",
        wait_body=f"""
{_SYNC_IMPORT}
_sync_module.sync.on_wait()
return "https://fake.invalid/v1"
""",
        terminate_body=_sync_terminate_body(),
    )
    key = f"{provider.resolve()}:PyProvider"
    rc = cli.main(_python_command_args(command, state, key, tmp_path, marker))
    assert replaced
    assert cli.load_state(state) == {"own-id": replaced}
    assert rc == 1
    assert not marker.exists()
    assert sync.termination_ids == ["own-id"]
    captured = capsys.readouterr()
    assert "was replaced or removed" in captured.err
    assert "[ready]" not in captured.out


def test_python_down_removes_legacy_record_without_provision_id(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    term_log = tmp_path / "term.log"
    provider = _write_provider(
        tmp_path / "p.py",
        terminate_body=_logging_body(term_log, "str(instance_id)"),
    )
    _write_yaml_definition(isolate_commandinfer_config_dir, "my-py", path=str(provider))
    record = _python_state_record("my-py", instance_id="py-1")
    assert "python_provision_id" not in record
    cli.save_state(state, {"py-1": record})
    rc = cli.main(_state_args(state, "down", "py-1"))
    assert rc == 0
    assert cli.load_state(state) == {}
    assert term_log.read_text(encoding="utf-8").splitlines() == ["py-1"]


_CAPABILITY_CHANGE_EXPRESSIONS = {
    "billing": "ProviderCapabilities(billing=False, managed_lifecycle=True, default_concurrency=2)",
    "managed_lifecycle": (
        "ProviderCapabilities(billing=True, managed_lifecycle=False, default_concurrency=2)"
    ),
    "secret_env": (
        "ProviderCapabilities(billing=True, managed_lifecycle=True, default_concurrency=2, "
        "secret_env=('CHANGED_TOKEN',))"
    ),
}


@pytest.mark.parametrize("field", sorted(_CAPABILITY_CHANGE_EXPRESSIONS))
@pytest.mark.parametrize("outcome", ["return", "raise"])
def test_python_status_rejects_capabilities_changed_in_endpoint_for_record(
    field: str,
    outcome: str,
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    changed = _CAPABILITY_CHANGE_EXPRESSIONS[field]
    after = (
        'raise RuntimeError("endpoint-body-secret")'
        if outcome == "raise"
        else 'return "https://fake.invalid/v1"'
    )
    provider = _write_provider(
        tmp_path / "p.py",
        class_members=f"""
def endpoint_for_record(self, record):
    self.capabilities = {changed}
    {after}
""",
    )
    _write_yaml_definition(isolate_commandinfer_config_dir, "my-py", path=str(provider))
    state = tmp_path / "state.json"
    cli.save_state(state, {"py-1": _python_state_record("my-py", instance_id="py-1")})
    capsys.readouterr()
    rc = cli.main(_state_args(state, "status"))
    captured = capsys.readouterr()
    assert rc == 2
    assert "py-1 |" not in captured.out
    assert "changed capabilities" in captured.err
    assert "endpoint-body-secret" not in captured.err


@pytest.mark.parametrize("command", ["exec", "batch"])
@pytest.mark.parametrize("outcome", ["return", "raise"])
def test_python_exec_and_batch_reject_capabilities_changed_in_cost_estimate(
    command: str,
    outcome: str,
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    _block_network(monkeypatch)
    _install_fake_timer(monkeypatch)
    monkeypatch.setattr(batch, "check_vllm_health", lambda *a, **kw: True)
    monkeypatch.setattr(batch, "fetch_vllm_metrics", lambda *a, **kw: None)
    changed = _CAPABILITY_CHANGE_EXPRESSIONS["secret_env"]
    cost_body = (
        f"self.capabilities = {changed}\nraise RuntimeError('cost-body-secret')"
        if outcome == "raise"
        else f"self.capabilities = {changed}\nreturn 0.01"
    )
    term_log = tmp_path / "term.log"
    provider = _write_provider(
        tmp_path / "p.py",
        default_instance_id="py-1",
        cost_body=cost_body,
        terminate_body=_logging_body(term_log, "str(instance_id)"),
    )
    _write_yaml_definition(isolate_commandinfer_config_dir, "my-py", path=str(provider))
    state = tmp_path / "state.json"
    marker = tmp_path / "child.txt"
    if command == "exec":
        argv = _state_args(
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
    else:
        tasks = _write_tasks_file(tmp_path / "tasks.jsonl", marker)
        argv = _state_args(
            state,
            "batch",
            "--provider",
            "my-py",
            "--config",
            "qwen3.8-27b",
            "--tasks",
            str(tasks),
            "--output-dir",
            str(tmp_path / "out"),
            "--concurrency",
            "1",
        )
    capsys.readouterr()
    rc = cli.main(argv)
    captured = capsys.readouterr()
    assert rc == 2
    assert term_log.read_text(encoding="utf-8").splitlines() == ["py-1"]
    assert marker.exists()
    assert cli.load_state(state) == {}
    assert "changed capabilities" in captured.err
    assert "cost-body-secret" not in captured.err


@pytest.mark.parametrize(
    "second_outcome",
    ["over-budget", "under-budget", "raise", "nan"],
)
def test_python_batch_capability_change_stops_dispatch_and_exit_2(
    second_outcome: str,
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    _block_network(monkeypatch)
    _install_fake_timer(monkeypatch)
    monkeypatch.setattr(batch, "check_vllm_health", lambda *a, **kw: True)
    monkeypatch.setattr(batch, "fetch_vllm_metrics", lambda *a, **kw: None)
    second_action = {
        "over-budget": "return 0.60",
        "under-budget": "return 0.10",
        "raise": 'raise RuntimeError("cost-body-secret")',
        "nan": 'return float("nan")',
    }[second_outcome]
    cost_body = f"""
count = getattr(self, "_cost_calls", 0) + 1
self._cost_calls = count
if count == 1:
    return 0.10
self.capabilities = ProviderCapabilities(
    billing=False, managed_lifecycle=True, default_concurrency=2
)
{second_action}
"""
    term_log = tmp_path / "term.log"
    provider = _write_provider(
        tmp_path / "p.py",
        class_members="""
@classmethod
def hourly_rate(cls, gpu_type, **options):
    return 1.0
""",
        default_instance_id="py-1",
        cost_body=cost_body,
        terminate_body=_logging_body(term_log, "str(instance_id)"),
    )
    _write_yaml_definition(isolate_commandinfer_config_dir, "my-py", path=str(provider))
    state = tmp_path / "state.json"
    tasks_log = tmp_path / "tasks.log"
    tasks_path = tmp_path / "tasks.jsonl"
    tasks_path.write_text(
        "".join(
            json.dumps(
                {
                    "id": task_id,
                    "cmd": [
                        sys.executable,
                        "-c",
                        f"open({str(tasks_log)!r}, 'a', encoding='utf-8').write("
                        f"{(task_id + chr(10))!r})",
                    ],
                }
            )
            + "\n"
            for task_id in ("t1", "t2")
        ),
        encoding="utf-8",
    )
    capsys.readouterr()
    rc = cli.main(
        _state_args(
            state,
            "batch",
            "--provider",
            "my-py",
            "--config",
            "qwen3.8-27b",
            "--tasks",
            str(tasks_path),
            "--output-dir",
            str(tmp_path / "out"),
            "--concurrency",
            "1",
            "--max-budget-usd",
            "0.50",
            "--drain-timeout",
            "5",
        )
    )
    captured = capsys.readouterr()
    assert rc == 2
    started = tasks_log.read_text(encoding="utf-8").splitlines() if tasks_log.exists() else []
    assert started == ["t1"]
    summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert summary["unstarted"] == 1
    expected_reason = (
        "budget_exceeded" if second_outcome == "over-budget" else "provider_capability_changed"
    )
    assert summary["stop_reason"] == expected_reason
    assert term_log.read_text(encoding="utf-8").splitlines() == ["py-1"]
    assert cli.load_state(state) == {}
    assert "changed capabilities" in captured.err
    assert "cost-body-secret" not in captured.err


def _reject_json_constant(token: str) -> Any:
    raise AssertionError(f"non-strict JSON constant {token}")


@pytest.mark.parametrize(
    ("second_estimate", "expected_cost"),
    [
        ("0.60", 0.60),
        ('float("inf")', 0.1),
    ],
)
def test_python_batch_concurrent_capability_change_over_budget_stops_with_budget_exceeded(
    second_estimate: str,
    expected_cost: float,
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    _block_network(monkeypatch)
    _install_fake_timer(monkeypatch)
    monkeypatch.setattr(batch, "check_vllm_health", lambda *a, **kw: True)
    monkeypatch.setattr(batch, "fetch_vllm_metrics", lambda *a, **kw: None)
    term_log = tmp_path / "term.log"
    provider = _write_provider(
        tmp_path / "p.py",
        top_level="""
import threading as _threading

_cost_lock = _threading.Lock()
_cost_calls = 0
""",
        class_members="""
@classmethod
def hourly_rate(cls, gpu_type, **options):
    return 1.0
""",
        default_instance_id="py-1",
        cost_body=f"""
global _cost_calls
with _cost_lock:
    _cost_calls += 1
    call_no = _cost_calls
if call_no == 1:
    return 0.10
self.capabilities = ProviderCapabilities(
    billing=False, managed_lifecycle=True, default_concurrency=2
)
return {second_estimate}
""",
        terminate_body=_logging_body(term_log, "str(instance_id)"),
    )
    _write_yaml_definition(isolate_commandinfer_config_dir, "my-py", path=str(provider))
    state = tmp_path / "state.json"
    tasks_log = tmp_path / "tasks.log"
    tasks_path = tmp_path / "tasks.jsonl"
    tasks_path.write_text(
        "".join(
            json.dumps(
                {
                    "id": task_id,
                    "cmd": [
                        sys.executable,
                        "-c",
                        f"open({str(tasks_log)!r}, 'a', encoding='utf-8').write("
                        f"{(task_id + chr(10))!r})",
                    ],
                }
            )
            + "\n"
            for task_id in ("t1", "t2")
        ),
        encoding="utf-8",
    )
    second_cost_returned = threading.Event()
    stop_recorded = threading.Event()
    trace_state = threading.local()

    def trace(frame: Any, event: str, arg: Any) -> Any:
        if frame.f_code.co_filename == batch.__file__:
            name = frame.f_code.co_name
            thread = threading.current_thread()
            if (
                name == "_safe_cost"
                and event == "return"
                and thread.name.startswith("batch-worker-")
                and arg is not None
            ):
                returns = getattr(trace_state, "safe_cost_returns", 0) + 1
                trace_state.safe_cost_returns = returns
                if returns == 1:
                    if arg == 0.10:
                        if not second_cost_returned.wait(10):
                            raise AssertionError("second estimate never arrived")
                    else:
                        second_cost_returned.set()
                        if not stop_recorded.wait(10):
                            raise AssertionError("stop was never triggered")
            elif (
                name == "_trigger_stop"
                and event == "return"
                and thread.name.startswith("batch-worker-")
            ):
                stop_recorded.set()
        return trace

    previous_trace = threading.gettrace()
    threading.settrace(trace)
    try:
        capsys.readouterr()
        rc = cli.main(
            _state_args(
                state,
                "batch",
                "--provider",
                "my-py",
                "--config",
                "qwen3.8-27b",
                "--tasks",
                str(tasks_path),
                "--output-dir",
                str(tmp_path / "out"),
                "--concurrency",
                "2",
                "--max-budget-usd",
                "0.50",
                "--drain-timeout",
                "5",
                "--progress-interval",
                "3600",
            )
        )
    finally:
        threading.settrace(previous_trace)
    captured = capsys.readouterr()
    assert rc == 2
    assert term_log.read_text(encoding="utf-8").splitlines() == ["py-1"]
    assert cli.load_state(state) == {}
    summary_text = (tmp_path / "out" / "summary.json").read_text(encoding="utf-8")
    summary = json.loads(summary_text, parse_constant=_reject_json_constant)
    assert summary["stop_reason"] == "budget_exceeded"
    assert summary["estimated_cost_usd"] == expected_cost
    assert "changed capabilities" in captured.err
    started = tasks_log.read_text(encoding="utf-8").splitlines() if tasks_log.exists() else []
    assert started == []


@pytest.mark.parametrize(
    (
        "change_capabilities",
        "first_action",
        "second_action",
        "expected_rc",
        "expected_reason",
        "expected_started",
        "expected_unstarted",
        "expected_cost",
        "expect_capability_error",
    ),
    [
        (
            True,
            "return 0.10",
            'return float("nan")',
            2,
            "provider_capability_changed",
            ["t1"],
            1,
            0.1,
            True,
        ),
        (
            True,
            "return 0.10",
            'return float("-inf")',
            2,
            "provider_capability_changed",
            ["t1"],
            1,
            0.1,
            True,
        ),
        (
            True,
            "return 0.10",
            'return float("inf")',
            2,
            "budget_exceeded",
            ["t1"],
            1,
            0.1,
            True,
        ),
        (
            False,
            "return 0.10",
            'return float("inf")',
            1,
            "budget_exceeded",
            ["t1"],
            1,
            0.1,
            False,
        ),
        (
            False,
            "return 0.10",
            'return float("nan")',
            0,
            "completed",
            ["t1", "t2"],
            0,
            0.1,
            False,
        ),
        (
            False,
            "return 0.10",
            'return float("-inf")',
            0,
            "completed",
            ["t1", "t2"],
            0,
            0.1,
            False,
        ),
        (
            False,
            'return float("nan")',
            'return float("nan")',
            0,
            "completed",
            ["t1", "t2"],
            0,
            None,
            False,
        ),
        (
            False,
            'return float("-inf")',
            'return float("-inf")',
            0,
            "completed",
            ["t1", "t2"],
            0,
            None,
            False,
        ),
        (
            False,
            'return float("inf")',
            'return float("inf")',
            1,
            "budget_exceeded",
            [],
            2,
            None,
            False,
        ),
    ],
)
def test_python_batch_non_finite_cost_estimate_keeps_strict_json_summary(
    change_capabilities: bool,
    first_action: str,
    second_action: str,
    expected_rc: int,
    expected_reason: str,
    expected_started: list[str],
    expected_unstarted: int,
    expected_cost: float | None,
    expect_capability_error: bool,
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    _block_network(monkeypatch)
    _install_fake_timer(monkeypatch)
    monkeypatch.setattr(batch, "check_vllm_health", lambda *a, **kw: True)
    monkeypatch.setattr(batch, "fetch_vllm_metrics", lambda *a, **kw: None)
    change_code = (
        """self.capabilities = ProviderCapabilities(
    billing=False, managed_lifecycle=True, default_concurrency=2
)
"""
        if change_capabilities
        else ""
    )
    cost_body = f"""
count = getattr(self, "_cost_calls", 0) + 1
self._cost_calls = count
if count == 1:
    {first_action}
{change_code}{second_action}
"""
    term_log = tmp_path / "term.log"
    provider = _write_provider(
        tmp_path / "p.py",
        class_members="""
@classmethod
def hourly_rate(cls, gpu_type, **options):
    return 1.0
""",
        default_instance_id="py-1",
        cost_body=cost_body,
        terminate_body=_logging_body(term_log, "str(instance_id)"),
    )
    _write_yaml_definition(isolate_commandinfer_config_dir, "my-py", path=str(provider))
    state = tmp_path / "state.json"
    tasks_log = tmp_path / "tasks.log"
    tasks_path = tmp_path / "tasks.jsonl"
    tasks_path.write_text(
        "".join(
            json.dumps(
                {
                    "id": task_id,
                    "cmd": [
                        sys.executable,
                        "-c",
                        f"open({str(tasks_log)!r}, 'a', encoding='utf-8').write("
                        f"{(task_id + chr(10))!r})",
                    ],
                }
            )
            + "\n"
            for task_id in ("t1", "t2")
        ),
        encoding="utf-8",
    )
    capsys.readouterr()
    rc = cli.main(
        _state_args(
            state,
            "batch",
            "--provider",
            "my-py",
            "--config",
            "qwen3.8-27b",
            "--tasks",
            str(tasks_path),
            "--output-dir",
            str(tmp_path / "out"),
            "--concurrency",
            "1",
            "--max-budget-usd",
            "0.50",
            "--drain-timeout",
            "5",
        )
    )
    captured = capsys.readouterr()
    assert rc == expected_rc
    assert term_log.read_text(encoding="utf-8").splitlines() == ["py-1"]
    assert cli.load_state(state) == {}
    summary_text = (tmp_path / "out" / "summary.json").read_text(encoding="utf-8")
    summary = json.loads(summary_text, parse_constant=_reject_json_constant)
    if expected_cost is None:
        assert summary["estimated_cost_usd"] is None
    else:
        assert summary["estimated_cost_usd"] == expected_cost
    assert summary["stop_reason"] == expected_reason
    assert summary["unstarted"] == expected_unstarted
    if expect_capability_error:
        assert "changed capabilities" in captured.err
    else:
        assert "changed capabilities" not in captured.err
    started = tasks_log.read_text(encoding="utf-8").splitlines() if tasks_log.exists() else []
    assert started == expected_started


def test_python_batch_summary_refreshes_increasing_estimate_with_budget(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    _block_network(monkeypatch)
    _install_fake_timer(monkeypatch)
    monkeypatch.setattr(batch, "check_vllm_health", lambda *a, **kw: True)
    monkeypatch.setattr(batch, "fetch_vllm_metrics", lambda *a, **kw: None)
    term_log = tmp_path / "term.log"
    provider = _write_provider(
        tmp_path / "p.py",
        top_level="""
import threading as _threading

_summary_cost_lock = _threading.Lock()
_summary_cost_calls = 0
""",
        class_members="""
@classmethod
def hourly_rate(cls, gpu_type, **options):
    return 1.0
""",
        default_instance_id="py-1",
        cost_body="""
global _summary_cost_calls
with _summary_cost_lock:
    _summary_cost_calls += 1
    call_no = _summary_cost_calls
return round(0.025 * call_no * call_no + 0.025 * call_no + 0.05, 6)
""",
        terminate_body=_logging_body(term_log, "str(instance_id)"),
    )
    _write_yaml_definition(isolate_commandinfer_config_dir, "my-py", path=str(provider))
    state = tmp_path / "state.json"
    tasks_path = _write_tasks_file(tmp_path / "tasks.jsonl")
    capsys.readouterr()
    rc = cli.main(
        _state_args(
            state,
            "batch",
            "--provider",
            "my-py",
            "--config",
            "qwen3.8-27b",
            "--tasks",
            str(tasks_path),
            "--output-dir",
            str(tmp_path / "out"),
            "--concurrency",
            "1",
            "--max-budget-usd",
            "0.15",
            "--drain-timeout",
            "5",
            "--progress-interval",
            "3600",
        )
    )
    capsys.readouterr()
    assert rc == 1
    assert term_log.read_text(encoding="utf-8").splitlines() == ["py-1"]
    assert cli.load_state(state) == {}
    summary = json.loads(
        (tmp_path / "out" / "summary.json").read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
    )
    assert summary["stop_reason"] == "budget_exceeded"
    assert summary["estimated_cost_usd"] == 0.35
    assert summary["completed_tasks"] == 1


def test_python_batch_summary_refreshes_increasing_estimate_without_budget(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    _block_network(monkeypatch)
    _install_fake_timer(monkeypatch)
    monkeypatch.setattr(batch, "check_vllm_health", lambda *a, **kw: True)
    monkeypatch.setattr(batch, "fetch_vllm_metrics", lambda *a, **kw: None)
    term_log = tmp_path / "term.log"
    cost_log = tmp_path / "cost.log"
    cost_called = tmp_path / "cost_called"
    during_count = tmp_path / "during_count"
    provider = _write_provider(
        tmp_path / "p.py",
        top_level=f"""
import threading as _threading

_summary_cost_lock = _threading.Lock()
_summary_cost_calls = 0
_summary_cost_log = {str(cost_log)!r}
_summary_cost_called = {str(cost_called)!r}
""",
        class_members="""
@classmethod
def hourly_rate(cls, gpu_type, **options):
    return 1.0
""",
        default_instance_id="py-1",
        cost_body="""
global _summary_cost_calls
with _summary_cost_lock:
    _summary_cost_calls += 1
    call_no = _summary_cost_calls
value = round(0.025 * call_no * call_no + 0.025 * call_no + 0.05, 6)
with open(_summary_cost_log, "a", encoding="utf-8") as handle:
    print(value, file=handle)
if call_no == 1:
    with open(_summary_cost_called, "w", encoding="utf-8") as handle:
        print("called", file=handle)
return value
""",
        terminate_body=_logging_body(term_log, "str(instance_id)"),
    )
    _write_yaml_definition(isolate_commandinfer_config_dir, "my-py", path=str(provider))
    state = tmp_path / "state.json"
    task_script = (
        "import pathlib, time\n"
        f"called = pathlib.Path({str(cost_called)!r})\n"
        f"cost_log = pathlib.Path({str(cost_log)!r})\n"
        f"during = pathlib.Path({str(during_count)!r})\n"
        "deadline = time.monotonic() + 30\n"
        "while not called.exists():\n"
        "    if time.monotonic() > deadline:\n"
        "        raise SystemExit(2)\n"
        "    time.sleep(0.001)\n"
        "lines = cost_log.read_text(encoding='utf-8').splitlines() if cost_log.exists() else []\n"
        "during.write_text(str(len(lines)), encoding='utf-8')\n"
    )
    tasks_path = tmp_path / "tasks.jsonl"
    tasks_path.write_text(
        json.dumps({"id": "t1", "cmd": [sys.executable, "-c", task_script]}) + "\n",
        encoding="utf-8",
    )
    real_time = batch.time
    original_format_progress = batch.format_progress_line

    class _ControlledTime:
        def __init__(self) -> None:
            self.frozen: float | None = None
            self.last = 0.0

        def monotonic(self) -> float:
            if self.frozen is not None:
                return self.frozen
            value = real_time.monotonic()
            if threading.current_thread().name == "batch-monitor":
                self.last = value
            return value

        def __getattr__(self, name: str) -> Any:
            return getattr(real_time, name)

    controlled_time = _ControlledTime()

    def format_and_freeze(*args: Any, **kwargs: Any) -> str:
        if controlled_time.frozen is None:
            controlled_time.frozen = controlled_time.last
        return original_format_progress(*args, **kwargs)

    monkeypatch.setattr(batch, "time", controlled_time)
    monkeypatch.setattr(batch, "format_progress_line", format_and_freeze)
    capsys.readouterr()
    rc = cli.main(
        _state_args(
            state,
            "batch",
            "--provider",
            "my-py",
            "--config",
            "qwen3.8-27b",
            "--tasks",
            str(tasks_path),
            "--output-dir",
            str(tmp_path / "out"),
            "--concurrency",
            "1",
            "--drain-timeout",
            "5",
            "--progress-interval",
            "0.01",
        )
    )
    capsys.readouterr()
    assert rc == 0
    assert term_log.read_text(encoding="utf-8").splitlines() == ["py-1"]
    assert cli.load_state(state) == {}
    summary = json.loads(
        (tmp_path / "out" / "summary.json").read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
    )
    assert summary["stop_reason"] == "completed"
    values = [float(line) for line in cost_log.read_text(encoding="utf-8").splitlines()]
    during = int(during_count.read_text(encoding="utf-8"))
    assert len(values) > during
    assert values == sorted(values)
    assert values[-1] > values[0]
    assert summary["estimated_cost_usd"] == values[-1]


def test_python_batch_summary_refreshes_finite_estimate_after_nan(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    _block_network(monkeypatch)
    _install_fake_timer(monkeypatch)
    monkeypatch.setattr(batch, "check_vllm_health", lambda *a, **kw: True)
    monkeypatch.setattr(batch, "fetch_vllm_metrics", lambda *a, **kw: None)
    term_log = tmp_path / "term.log"
    provider = _write_provider(
        tmp_path / "p.py",
        top_level="""
import threading as _threading

_summary_cost_lock = _threading.Lock()
_summary_cost_calls = 0
""",
        class_members="""
@classmethod
def hourly_rate(cls, gpu_type, **options):
    return 1.0
""",
        default_instance_id="py-1",
        cost_body="""
global _summary_cost_calls
with _summary_cost_lock:
    _summary_cost_calls += 1
    call_no = _summary_cost_calls
if call_no == 1:
    return 0.10
if call_no == 2:
    return float("nan")
return 0.25
""",
        terminate_body=_logging_body(term_log, "str(instance_id)"),
    )
    _write_yaml_definition(isolate_commandinfer_config_dir, "my-py", path=str(provider))
    state = tmp_path / "state.json"
    tasks_path = _write_tasks_file(tmp_path / "tasks.jsonl")
    capsys.readouterr()
    rc = cli.main(
        _state_args(
            state,
            "batch",
            "--provider",
            "my-py",
            "--config",
            "qwen3.8-27b",
            "--tasks",
            str(tasks_path),
            "--output-dir",
            str(tmp_path / "out"),
            "--concurrency",
            "1",
            "--max-budget-usd",
            "0.50",
            "--drain-timeout",
            "5",
            "--progress-interval",
            "3600",
        )
    )
    captured = capsys.readouterr()
    assert rc == 0, captured.err
    assert term_log.read_text(encoding="utf-8").splitlines() == ["py-1"]
    assert cli.load_state(state) == {}
    summary = json.loads(
        (tmp_path / "out" / "summary.json").read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
    )
    assert summary["stop_reason"] == "completed"
    assert summary["estimated_cost_usd"] == 0.25


def test_python_up_second_interrupt_during_cleanup_propagates_keyboard_interrupt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    _install_fake_timer(monkeypatch)
    state = tmp_path / "state.json"
    provider = _write_provider(
        tmp_path / "p.py",
        default_instance_id="py-inst-1",
        wait_body="raise SystemExit(99)\n",
        terminate_body="raise KeyboardInterrupt()\n",
    )
    key = f"{provider.resolve()}:PyProvider"
    with pytest.raises(KeyboardInterrupt):
        cli.main(_state_args(state, "up", "--provider", key, "--config", "qwen3.8-27b"))
    saved = cli.load_state(state)
    assert "py-inst-1" in saved
    assert saved["py-inst-1"]["provider_kind"] == "python"
    err = capsys.readouterr().err
    assert "Manually delete instance py-inst-1 in your cloud provider" in err
    assert "Python provider termination failed (KeyboardInterrupt)." in err


@pytest.mark.parametrize("target", ["save", "probe"])
def test_state_temp_file_interrupted_after_os_open_leaves_no_empty_file(
    target: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"

    def _profile(frame: Any, event: str, arg: Any) -> None:
        if (
            event == "c_return"
            and arg is os.open
            and frame.f_code.co_name == "_exclusive_temp_file"
        ):
            sys.setprofile(None)
            raise KeyboardInterrupt

    sys.setprofile(_profile)
    try:
        with pytest.raises(KeyboardInterrupt):
            if target == "save":
                cli.save_state(state, {"pod-1": _direct_record("runpod", instance_id="pod-1")})
            else:
                cli._state_writable_reason(state)
    finally:
        sys.setprofile(None)
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(".state.json.")) == []


def _unrelated_instance_provider(
    tmp_path: Path,
    log: Path,
    dir_b: Path,
) -> Path:
    top_level = f"""
class _Unrelated:
    name = "unrelated"
    provider_kind = "command"
    capabilities = ProviderCapabilities(billing=True, managed_lifecycle=True)
    default_model_config = "qwen3.8-27b"

    def _note(self, label):
        with open({str(log)!r}, "a", encoding="utf-8") as handle:
            handle.write(label + "\\n")
        os.chdir({str(dir_b)!r})

    def __init__(self):
        pass

    def provision(self, gpu_type, model_config, volume_id=None, vllm_overrides=None):
        self._note("provision")
        return InstanceInfo(
            instance_id="unrelated-1",
            endpoint_url="https://fake.invalid/v1",
            provider=self.name,
            gpu_type=gpu_type,
            model_config=model_config,
            hourly_cost_usd=0.1,
            api_key="ci-infer-key",
        )

    def wait_until_ready(self, instance_id, timeout=180):
        self._note("wait")
        return "https://fake.invalid/v1"

    def get_cost_estimate(self, instance_id):
        self._note("cost")
        return 0.01

    def terminate(self, instance_id):
        self._note("terminate")

    def endpoint_for_record(self, record):
        self._note("endpoint")
        return "https://fake.invalid/v1"
"""
    return _write_provider(
        tmp_path / "p.py",
        top_level=top_level,
        class_members="""
@classmethod
def from_cli_args(cls, args, **common):
    return _Unrelated()
""",
    )


@pytest.mark.parametrize(
    "command", ["up", "exec", "batch", "status", "down", "down-all-mixed", "bench"]
)
def test_python_from_cli_args_unrelated_class_is_refused_before_any_call_or_chdir(
    command: str,
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from commandinfer.providers.runpod import RunPodProvider

    monkeypatch.chdir(tmp_path)
    _block_network(monkeypatch)
    _install_fake_timer(monkeypatch)
    monkeypatch.setattr(batch, "check_vllm_health", lambda *a, **kw: True)
    monkeypatch.setattr(batch, "fetch_vllm_metrics", lambda *a, **kw: None)

    async def _fake_run_benchmark(**kwargs: Any) -> Any:
        return _benchmark_report(kwargs)

    monkeypatch.setattr(eval_throughput, "run_benchmark", _fake_run_benchmark)
    dir_b = tmp_path / "dir_b"
    dir_b.mkdir()
    log = tmp_path / "unrelated.log"
    provider = _unrelated_instance_provider(tmp_path, log, dir_b)
    _write_yaml_definition(isolate_commandinfer_config_dir, "my-py", path=str(provider))
    state = tmp_path / "state.json"
    marker = tmp_path / "child.txt"
    runpod_terminated: list[str] = []
    saved: dict[str, Any] | None = None
    if command in ("status", "down", "down-all-mixed"):
        saved = {"py-1": _python_state_record("my-py", instance_id="py-1")}
        if command == "down-all-mixed":
            saved["a-runpod-id"] = _direct_record("runpod", instance_id="a-runpod-id")
            monkeypatch.setenv("RUNPOD_API_KEY", "fake-runpod-key-for-tests")
            monkeypatch.setattr(
                RunPodProvider,
                "terminate",
                lambda self, instance_id: runpod_terminated.append(instance_id),
            )
        cli.save_state(state, saved)
    if command == "up":
        argv = _state_args(state, "up", "--provider", "my-py", "--config", "qwen3.8-27b")
    elif command == "exec":
        argv = _state_args(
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
    elif command == "batch":
        tasks = _write_tasks_file(tmp_path / "tasks.jsonl", marker)
        argv = _state_args(
            state,
            "batch",
            "--provider",
            "my-py",
            "--config",
            "qwen3.8-27b",
            "--tasks",
            str(tasks),
            "--output-dir",
            str(tmp_path / "out"),
            "--concurrency",
            "1",
        )
    elif command == "status":
        argv = _state_args(state, "status")
    elif command == "down":
        argv = _state_args(state, "down", "py-1")
    elif command == "down-all-mixed":
        argv = _state_args(state, "down", "--all")
    else:
        argv = [
            "bench",
            "--provider",
            "my-py",
            "--provision",
            "--config",
            "qwen3.8-27b",
            "--concurrency",
            "1",
            "--num-requests",
            "1",
            "--no-warmup",
        ]
    capsys.readouterr()
    rc = cli.main(argv)
    captured = capsys.readouterr()
    assert rc == 2
    assert not log.exists()
    assert runpod_terminated == []
    assert not marker.exists()
    assert Path.cwd().resolve() == tmp_path.resolve()
    if saved is not None:
        assert cli.load_state(state) == saved
    assert "unrelated" in captured.err


@pytest.mark.parametrize(
    "command", ["up", "exec", "batch", "status", "down", "down-all-mixed", "bench"]
)
@pytest.mark.parametrize("where", ["subclass", "instance"])
@pytest.mark.parametrize("bad_name", ["runpod", "endpoint", "", "   "])
def test_python_from_cli_args_subclass_invalid_name_refused_before_any_call(
    command: str,
    where: str,
    bad_name: str,
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from commandinfer.providers.runpod import RunPodProvider

    monkeypatch.chdir(tmp_path)
    _block_network(monkeypatch)
    _install_fake_timer(monkeypatch)
    monkeypatch.setattr(batch, "check_vllm_health", lambda *a, **kw: True)
    monkeypatch.setattr(batch, "fetch_vllm_metrics", lambda *a, **kw: None)
    bench_calls = _fake_benchmark_guard(monkeypatch)
    log = tmp_path / "calls.log"
    marker = tmp_path / "child.txt"
    provider = _write_provider(
        tmp_path / "p.py",
        class_members=f"""
@classmethod
def from_cli_args(cls, args, **common):
    return _Sub()

@classmethod
def endpoint_for_record(cls, record):
    with open({str(log)!r}, "a", encoding="utf-8") as handle:
        handle.write("endpoint\\n")
    return "https://fake.invalid/v1"
""",
        provision_body=_logging_body(log, '"provision"')
        + 'raise AssertionError("provision must not run")\n',
        wait_body=_logging_body(log, '"wait"') + 'raise AssertionError("wait must not run")\n',
        cost_body=_logging_body(log, '"cost"') + 'raise AssertionError("cost must not run")\n',
        terminate_body=_logging_body(log, '"terminate"'),
    )
    if where == "subclass":
        subclass_body = f"name = {bad_name!r}\n"
    else:
        subclass_body = f"def __init__(self):\n    self.name = {bad_name!r}\n"
    with provider.open("a", encoding="utf-8") as handle:
        handle.write(
            "\nclass _Sub(PyProvider):\n"
            + textwrap.indent(textwrap.dedent(subclass_body).strip() + "\n", "    ")
        )
    _write_yaml_definition(isolate_commandinfer_config_dir, "my-py", path=str(provider))
    state = tmp_path / "state.json"
    runpod_terminated: list[str] = []
    saved: dict[str, Any] | None = None
    if command in ("status", "down", "down-all-mixed"):
        saved = {"py-1": _python_state_record("my-py", instance_id="py-1")}
        if command == "down-all-mixed":
            saved["a-runpod-id"] = _direct_record("runpod", instance_id="a-runpod-id")
            monkeypatch.setenv("RUNPOD_API_KEY", "fake-runpod-key-for-tests")
            monkeypatch.setattr(
                RunPodProvider,
                "terminate",
                lambda self, instance_id: runpod_terminated.append(instance_id),
            )
        cli.save_state(state, saved)
    if command == "up":
        argv = _state_args(state, "up", "--provider", "my-py", "--config", "qwen3.8-27b")
    elif command == "exec":
        argv = _state_args(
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
    elif command == "batch":
        tasks = _write_tasks_file(tmp_path / "tasks.jsonl", marker)
        argv = _state_args(
            state,
            "batch",
            "--provider",
            "my-py",
            "--config",
            "qwen3.8-27b",
            "--tasks",
            str(tasks),
            "--output-dir",
            str(tmp_path / "out"),
            "--concurrency",
            "1",
        )
    elif command == "status":
        argv = _state_args(state, "status")
    elif command == "down":
        argv = _state_args(state, "down", "py-1")
    elif command == "down-all-mixed":
        argv = _state_args(state, "down", "--all")
    else:
        argv = [
            "bench",
            "--provider",
            "my-py",
            "--provision",
            "--config",
            "qwen3.8-27b",
            "--concurrency",
            "1",
            "--num-requests",
            "1",
            "--no-warmup",
        ]
    capsys.readouterr()
    rc = cli.main(argv)
    captured = capsys.readouterr()
    assert rc == 2
    assert not log.exists()
    assert runpod_terminated == []
    assert not marker.exists()
    assert bench_calls == []
    assert Path.cwd().resolve() == tmp_path.resolve()
    if saved is not None:
        assert cli.load_state(state) == saved
    elif command != "bench":
        assert not state.exists()
    if bad_name.strip():
        assert f"name {bad_name.strip()!r} is reserved by a built-in provider" in captured.err
    else:
        assert "name must be a non-empty string" in captured.err


@pytest.mark.parametrize("method", ["secret_env_names", "managed_instance"])
def test_python_from_cli_args_subclass_forbidden_override_refused(
    method: str,
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    _block_network(monkeypatch)
    prov_log = tmp_path / "prov.log"
    term_log = tmp_path / "term.log"
    provider = _write_provider(
        tmp_path / "p.py",
        class_members="""
@classmethod
def from_cli_args(cls, args, **common):
    return _Sub()
""",
        provision_body=_logging_body(prov_log, '"prov"')
        + 'raise AssertionError("provision must not run")\n',
        terminate_body=_logging_body(term_log, '"term"'),
    )
    if method == "secret_env_names":
        override = "def secret_env_names(self):\n    return ()\n"
    else:
        override = "def managed_instance(self, *args, **kwargs):\n    pass\n"
    with provider.open("a", encoding="utf-8") as handle:
        handle.write(
            "\nclass _Sub(PyProvider):\n"
            + textwrap.indent(textwrap.dedent(override).strip() + "\n", "    ")
        )
    _write_yaml_definition(isolate_commandinfer_config_dir, "my-py", path=str(provider))
    state = tmp_path / "state.json"
    capsys.readouterr()
    rc = cli.main(_state_args(state, "up", "--provider", "my-py", "--config", "qwen3.8-27b"))
    captured = capsys.readouterr()
    assert rc == 2
    assert f"Python providers cannot override {method}()." in captured.err
    assert not prov_log.exists()
    assert not term_log.exists()
    assert not state.exists()


def test_python_from_cli_args_instance_name_lookup_restores_working_directory(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    _block_network(monkeypatch)
    dir_b = tmp_path / "dir_b"
    dir_b.mkdir()
    provider = _write_provider(
        tmp_path / "p.py",
        class_members="""
@classmethod
def from_cli_args(cls, args, **common):
    return _Sub()
""",
    )
    with provider.open("a", encoding="utf-8") as handle:
        handle.write(
            textwrap.dedent(
                f"""
                class _Sub(PyProvider):
                    def __getattribute__(self, attr):
                        if attr == "name":
                            os.chdir({str(dir_b)!r})
                            return "runpod"
                        return super().__getattribute__(attr)
                """
            )
        )
    _write_yaml_definition(isolate_commandinfer_config_dir, "my-py", path=str(provider))
    state = tmp_path / "state.json"
    original = Path.cwd().resolve()
    capsys.readouterr()
    rc = cli.main(_state_args(state, "up", "--provider", "my-py", "--config", "qwen3.8-27b"))
    captured = capsys.readouterr()
    assert rc == 2
    assert "reserved by a built-in provider" in captured.err
    assert Path.cwd().resolve() == original


_MIXED_SHARED_SECRET = "SHARED_CLOUD_TOKEN"
_MIXED_PYTHON_SECRET = "PYTHON_ONLY_TOKEN"


def test_mixed_command_own_secret_precedence_and_inference_secret_stripping(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    _block_network(monkeypatch)
    _install_fake_timer(monkeypatch)
    monkeypatch.setattr(batch, "check_vllm_health", lambda *a, **kw: True)
    monkeypatch.setattr(batch, "fetch_vllm_metrics", lambda *a, **kw: None)
    monkeypatch.setenv(_MIXED_SHARED_SECRET, "shared-secret-value")
    monkeypatch.setenv(_MIXED_PYTHON_SECRET, "python-only-secret-value")
    state = tmp_path / "state.json"
    py_term_log = tmp_path / "py-term.log"
    control_log = tmp_path / "control.log"
    provider = _write_provider(
        tmp_path / "p.py",
        capabilities=(
            "ProviderCapabilities(billing=True, managed_lifecycle=True, "
            f"secret_env=({_MIXED_SHARED_SECRET!r},))"
        ),
        default_instance_id="py-1",
        terminate_body=_logging_body(py_term_log, "str(instance_id)"),
    )
    _write_yaml_definition(
        isolate_commandinfer_config_dir,
        "my-py",
        path=str(provider),
        extra_yaml=(f"secret_env:\n  - {_MIXED_SHARED_SECRET}\n  - {_MIXED_PYTHON_SECRET}\n"),
    )
    assert cli.main(_state_args(state, "up", "--provider", "my-py", "--config", "qwen3.8-27b")) == 0
    saved = cli.load_state(state)
    assert set(saved["py-1"]["secret_env_names"]) == {_MIXED_SHARED_SECRET, _MIXED_PYTHON_SECRET}
    _logging_command_definition(
        isolate_commandinfer_config_dir,
        "mycmd",
        control_log,
        env_names=[_MIXED_SHARED_SECRET, _MIXED_PYTHON_SECRET],
        secret_env=[_MIXED_SHARED_SECRET],
    )
    saved["cmd-1"] = _direct_record("mycmd", instance_id="cmd-1")
    cli.save_state(state, saved)

    exec_dump = tmp_path / "exec-env.json"
    exec_script = _child_env_script(exec_dump, _MIXED_SHARED_SECRET, _MIXED_PYTHON_SECRET)
    assert (
        cli.main(
            _state_args(
                state,
                "exec",
                "--instance-id",
                "py-1",
                "--",
                sys.executable,
                "-c",
                exec_script,
            )
        )
        == 0
    )
    assert json.loads(exec_dump.read_text(encoding="utf-8")) == [None, None]

    batch_dump = tmp_path / "batch-env.json"
    batch_script = _child_env_script(batch_dump, _MIXED_SHARED_SECRET, _MIXED_PYTHON_SECRET)
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(
        json.dumps({"id": "t1", "cmd": [sys.executable, "-c", batch_script]}) + "\n",
        encoding="utf-8",
    )
    assert (
        cli.main(
            _state_args(
                state,
                "batch",
                "--instance-id",
                "py-1",
                "--tasks",
                str(tasks),
                "--output-dir",
                str(tmp_path / "out"),
                "--concurrency",
                "1",
            )
        )
        == 0
    )
    assert json.loads(batch_dump.read_text(encoding="utf-8")) == [None, None]

    capsys.readouterr()
    assert cli.main(_state_args(state, "status")) == 0
    status_out = capsys.readouterr().out
    assert "cmd-1" in status_out
    assert "py-1" in status_out
    control_log.unlink(missing_ok=True)

    capsys.readouterr()
    assert cli.main(_state_args(state, "down", "--all")) == 0
    assert py_term_log.read_text(encoding="utf-8").splitlines() == ["py-1"]
    entries = _log_entries(control_log)
    assert {"terminate", "status"} <= {entry["cmd"] for entry in entries}
    assert all(
        entry["env"] == {_MIXED_SHARED_SECRET: True, _MIXED_PYTHON_SECRET: False}
        for entry in entries
    )
    assert cli.load_state(state) == {}


def test_python_bench_stop_failure_guidance_has_no_tracked_record_instruction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    _install_fake_timer(monkeypatch)
    provider = _write_provider(
        tmp_path / "p.py",
        default_instance_id="bench-term-id",
        terminate_body='raise RuntimeError("private-stop-error")\n',
    )

    async def _fake_run_benchmark(**kwargs: Any) -> Any:
        return _benchmark_report(kwargs)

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
    assert rc == 1
    err = capsys.readouterr().err
    assert "bench-term-id" in err
    assert "Manually delete instance bench-term-id in your cloud provider" in err
    assert "does not save a tracked record" in err
    assert "remove its tracked record" not in err
    assert "private-stop-error" not in err


def test_python_bench_timer_stop_failure_guidance_has_no_tracked_record_instruction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    sync = _install_provider_sync(monkeypatch)
    sync.fail_termination = RuntimeError("private-stop-error")
    provider = _write_provider(
        tmp_path / "p.py",
        default_instance_id="bench-timer-id",
        wait_body=_SYNC_WAIT_BODY,
        terminate_body=_sync_terminate_body(),
    )
    _install_fake_timer(monkeypatch, fire_intervals={1800.0}, sync=sync)
    bench_calls: list[dict[str, Any]] = []

    async def _fake_run_benchmark(**kwargs: Any) -> Any:
        bench_calls.append(dict(kwargs))
        return _benchmark_report(kwargs)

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
    assert rc == 1
    assert bench_calls == []
    sync.assert_stopped_during_wait()
    assert sync.termination_ids == ["bench-timer-id"]
    err = capsys.readouterr().err
    assert "bench-timer-id" in err
    assert "Manually delete instance bench-timer-id in your cloud provider" in err
    assert "does not save a tracked record" in err
    assert "remove its tracked record" not in err
    assert "private-stop-error" not in err


def test_python_bench_provision_refuses_default_model_config_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    _install_fake_timer(monkeypatch)
    calls = tmp_path / "calls.log"
    provider = _write_provider(
        tmp_path / "p.py",
        default_instance_id="bench-none-id",
        class_members=f"""
default_model_config = None

def __init__(self):
    with open({str(calls)!r}, "a", encoding="utf-8") as handle:
        handle.write("init\\n")
""",
        provision_body=f"""
with open({str(calls)!r}, "a", encoding="utf-8") as handle:
    handle.write("provision\\n")
return InstanceInfo(
    instance_id="bench-none-id",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.1,
    api_key="ci-key",
)
""",
    )

    async def _fake_run_benchmark(**kwargs: Any) -> Any:
        return _benchmark_report(kwargs)

    monkeypatch.setattr(eval_throughput, "run_benchmark", _fake_run_benchmark)
    rc = eval_throughput.main(
        [
            "--provider",
            f"{provider.resolve()}:PyProvider",
            "--provision",
            "--concurrency",
            "1",
            "--num-requests",
            "1",
            "--no-warmup",
        ]
    )
    assert rc == 2
    err = capsys.readouterr().err
    assert "[bench] ERROR: No model config is available; pass --config." in err
    assert _count_lines(calls) == 0


def test_python_bench_provision_accepts_explicit_config_when_default_model_config_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    _install_fake_timer(monkeypatch)
    calls = tmp_path / "calls.log"
    provider = _write_provider(
        tmp_path / "p.py",
        default_instance_id="bench-explicit-id",
        class_members=f"""
default_model_config = None

def __init__(self):
    with open({str(calls)!r}, "a", encoding="utf-8") as handle:
        handle.write("init\\n")
""",
        provision_body=f"""
with open({str(calls)!r}, "a", encoding="utf-8") as handle:
    handle.write("provision\\n")
return InstanceInfo(
    instance_id="bench-explicit-id",
    endpoint_url="https://fake.invalid/v1",
    provider=self.name,
    gpu_type=gpu_type,
    model_config=model_config,
    hourly_cost_usd=0.1,
    api_key="ci-key",
)
""",
        terminate_body=_logging_body(calls, '"terminate"'),
    )

    async def _fake_run_benchmark(**kwargs: Any) -> Any:
        return _benchmark_report(kwargs)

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
    assert _count_lines(calls) == 3


def _up_yaml_python_record_state(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    multiple: bool,
) -> tuple[Path, Path, Path]:
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state.json"
    term_log = tmp_path / "term.log"
    provider = _write_provider(
        tmp_path / "p.py",
        default_instance_id="py-1",
        terminate_body=_logging_body(term_log, "str(instance_id)"),
    )
    yaml_path = _write_yaml_definition(isolate_commandinfer_config_dir, "my-py", path=str(provider))
    assert cli.main(_state_args(state, "up", "--provider", "my-py", "--config", "qwen3.8-27b")) == 0
    record = cli.load_state(state)["py-1"]
    if multiple:
        saved: dict[str, Any] = {}
        for instance_id in ("py-1", "py-2"):
            copy = dict(record)
            copy["instance_id"] = instance_id
            saved[instance_id] = copy
        cli.save_state(state, saved)
    return state, yaml_path, term_log


@pytest.mark.parametrize(
    ("case", "multiple", "argv"),
    [
        ("status-single", False, ["status"]),
        ("status-single-explicit", False, ["status", "--provider", "my-py"]),
        ("down-single", False, ["down", "py-1"]),
        ("down-single-explicit", False, ["down", "py-1", "--provider", "my-py"]),
        ("status-multi", True, ["status"]),
        ("status-multi-explicit", True, ["status", "--provider", "my-py"]),
        ("down-all", True, ["down", "--all"]),
        ("down-all-explicit", True, ["down", "--all", "--provider", "my-py"]),
    ],
)
def test_python_yaml_named_record_reads_definition_once(
    case: str,
    multiple: bool,
    argv: list[str],
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    state, yaml_path, term_log = _up_yaml_python_record_state(
        tmp_path, isolate_commandinfer_config_dir, monkeypatch, multiple=multiple
    )
    ids = ("py-1", "py-2") if multiple else ("py-1",)
    opened = _open_once_then_fail(monkeypatch, yaml_path)
    capsys.readouterr()
    rc = cli.main(_state_args(state, *argv))
    captured = capsys.readouterr()
    assert rc == 0, captured.err
    assert opened == ["Path.open"]
    if argv[0] == "status":
        for instance_id in ids:
            assert instance_id in captured.out
    else:
        assert cli.load_state(state) == {}
        assert sorted(term_log.read_text(encoding="utf-8").splitlines()) == list(ids)


def _empty_id_stub_factory(calls: list[str]) -> Callable[..., Any]:
    from commandinfer.providers.base import InstanceInfo

    class _StubProvider:
        @contextlib.contextmanager
        def managed_instance(
            self,
            gpu_type: str,
            model_config: str,
            volume_id: str | None = None,
            timeout: int = 180,
            vllm_overrides: Any = None,
        ) -> Any:
            yield InstanceInfo(
                instance_id="stub-pod",
                endpoint_url="https://fake.invalid/v1",
                provider="runpod",
                gpu_type=gpu_type,
                model_config=model_config,
                api_key="ci-stub-key",
            )

        def get_cost_estimate(self, instance_id: str) -> float:
            return 0.0

    def _factory(**kwargs: Any) -> _StubProvider:
        calls.append("factory")
        return _StubProvider()

    return _factory


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
@pytest.mark.parametrize(
    "case",
    [
        "exec-empty-id",
        "batch-empty-id",
        "down-empty-multiple",
        "down-empty-in-use",
        "status-empty-id",
    ],
)
def test_empty_id_does_not_open_command_or_nonregular_definitions(
    case: str,
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import commandinfer.providers.registry as registry

    monkeypatch.chdir(tmp_path)
    _block_network(monkeypatch)
    _install_fake_timer(monkeypatch)
    monkeypatch.setattr(batch, "check_vllm_health", lambda *a, **kw: True)
    monkeypatch.setattr(batch, "fetch_vllm_metrics", lambda *a, **kw: None)
    base_arity = cli._exec_option_arity()
    monkeypatch.setattr(cli, "_exec_option_arity", lambda: dict(base_arity))
    monkeypatch.setattr(registry, "command_definition_secret_env_names", lambda **_: ())
    lab_yaml = _write_command_definition(isolate_commandinfer_config_dir, "lab")
    providers_dir = isolate_commandinfer_config_dir / "providers"
    providers_dir.mkdir(parents=True, exist_ok=True)
    pipe_yaml = providers_dir / "pipe.yaml"
    os.mkfifo(pipe_yaml)
    state = tmp_path / "state.json"
    marker = tmp_path / "child.txt"
    if case in ("exec-empty-id", "batch-empty-id", "down-empty-multiple"):
        cli.save_state(
            state,
            {
                "a-cmd": _direct_record("command:lab", instance_id="a-cmd"),
                "b-cmd": _direct_record("command:lab", instance_id="b-cmd"),
                "c-pipe": _direct_record("pipe", instance_id="c-pipe"),
            },
        )
    elif case == "down-empty-in-use":
        first = _direct_record("command:lab", instance_id="a-cmd")
        first["in_use_by"] = "exec"
        first["in_use_pid"] = os.getpid()
        second = _direct_record("pipe", instance_id="b-pipe")
        second["in_use_by"] = "exec"
        second["in_use_pid"] = os.getpid()
        cli.save_state(state, {"a-cmd": first, "b-pipe": second})
    else:
        provider = _write_provider(tmp_path / "p.py")
        direct_python = f"{provider.resolve()}:PyProvider"
        cli.save_state(
            state,
            {
                "a-cmd": _direct_record("command:lab", instance_id="a-cmd"),
                "b-pipe": _direct_record("pipe", instance_id="b-pipe"),
                "c-py": _direct_record(direct_python, instance_id="c-py"),
            },
        )
    opened_lab = _record_opens(monkeypatch, lab_yaml)
    opened_pipe = _record_opens(monkeypatch, pipe_yaml)
    factory_calls: list[str] = []
    if case == "exec-empty-id":
        argv = _state_args(
            state,
            "exec",
            "--instance-id",
            "",
            "--",
            sys.executable,
            "-c",
            f"open({str(marker)!r}, 'w').write('ran')",
        )
        expected_rc = 0
    elif case == "batch-empty-id":
        tasks = _write_tasks_file(tmp_path / "tasks.jsonl", marker)
        argv = _state_args(
            state,
            "batch",
            "--instance-id",
            "",
            "--tasks",
            str(tasks),
            "--output-dir",
            str(tmp_path / "out"),
            "--concurrency",
            "1",
        )
        expected_rc = 0
    elif case == "down-empty-multiple":
        argv = _state_args(state, "down", "")
        expected_rc = 2
    elif case == "down-empty-in-use":
        argv = _state_args(state, "down", "")
        expected_rc = 0
    else:
        argv = _state_args(state, "status", "")
        expected_rc = 2
    capsys.readouterr()
    rc = cli.main(argv, provider_factory=_empty_id_stub_factory(factory_calls))
    capsys.readouterr()
    assert rc == expected_rc
    assert opened_lab == []
    assert opened_pipe == []
    if case == "exec-empty-id":
        assert marker.exists()
    elif case == "batch-empty-id":
        assert factory_calls == ["factory"]


@pytest.mark.parametrize("command", ["status", "down-all"])
@pytest.mark.parametrize("provider_value", ["", 7], ids=["empty", "non-string"])
@pytest.mark.parametrize("second_provider", ["command:second", "second"], ids=["command", "name"])
def test_leading_invalid_provider_stops_later_definition_reads(
    command: str,
    provider_value: Any,
    second_provider: str,
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    _block_network(monkeypatch)
    second = _write_command_definition(isolate_commandinfer_config_dir, "second")
    state = tmp_path / "state.json"
    first = _direct_record("runpod", instance_id="a-1")
    first["provider"] = provider_value
    cli.save_state(
        state,
        {"a-1": first, "b-1": _direct_record(second_provider, instance_id="b-1")},
    )
    original = cli.load_state(state)
    opened = _record_opens(monkeypatch, second)
    argv = ["status"] if command == "status" else ["down", "--all"]
    capsys.readouterr()
    rc = cli.main(_state_args(state, *argv))
    capsys.readouterr()
    assert rc == 2
    assert opened == []
    assert cli.load_state(state) == original


@pytest.mark.parametrize("command", ["status", "down-all"])
def test_multiple_yaml_python_providers_restore_cwd_and_use_relative_config_dir(
    command: str,
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    cfg_a = dir_a / "cfg"
    cfg_b = dir_b / "cfg"
    dir_a.mkdir()
    dir_b.mkdir()
    providers_a = cfg_a / "providers"
    providers_a.mkdir(parents=True)
    py_a_term = tmp_path / "py-a-term.log"
    py_b_term = tmp_path / "py-b-term.log"
    py_b_loads = tmp_path / "py-b-loads.log"
    decoy_loads = tmp_path / "decoy-loads.log"
    py_a = _write_provider(
        dir_a / "py_a.py",
        top_level=f"""
import os as _os
def _chdir_b():
    _os.chdir({str(dir_b)!r})
_chdir_b()
""",
        class_members="""
def __init__(self):
    _chdir_b()

def endpoint_for_record(self, record):
    _chdir_b()
    return "https://fake.invalid/v1"
""",
        terminate_body=_logging_body(py_a_term, "str(instance_id)") + "_chdir_b()\n",
    )
    py_b = _write_provider(
        dir_a / "py_b.py",
        top_level=f"""
from pathlib import Path as _Path
with _Path({str(py_b_loads)!r}).open("a", encoding="utf-8") as handle:
    handle.write("loaded\\n")
""",
        terminate_body=_logging_body(py_b_term, "str(instance_id)"),
    )
    decoy_py = _write_provider(
        dir_b / "py_b.py",
        top_level=f"""
from pathlib import Path as _Path
with _Path({str(decoy_loads)!r}).open("a", encoding="utf-8") as handle:
    handle.write("decoy\\n")
""",
        terminate_body="pass",
    )
    yaml_a = _write_yaml_definition(
        cfg_a,
        "py-a",
        path=os.path.relpath(py_a, providers_a),
        class_name="PyProvider",
    )
    yaml_b = _write_yaml_definition(
        cfg_a,
        "py-b",
        path=os.path.relpath(py_b, providers_a),
        class_name="PyProvider",
    )
    providers_b = cfg_b / "providers"
    providers_b.mkdir(parents=True)
    decoy_yaml = _write_yaml_definition(
        cfg_b,
        "py-b",
        path=os.path.relpath(decoy_py, providers_b),
        class_name="PyProvider",
    )
    assert yaml_a.exists()
    monkeypatch.setenv("COMMANDINFER_CONFIG_DIR", "cfg")
    monkeypatch.chdir(dir_a)
    state = dir_a / "state.json"
    records = {
        "a-rec": _python_state_record("py-a", instance_id="a-rec"),
        "b-rec": _python_state_record("py-b", instance_id="b-rec"),
    }
    cli.save_state(state, records)
    decoy_yaml_opens = _record_opens(monkeypatch, decoy_yaml)
    decoy_py_opens = _record_opens(monkeypatch, decoy_py)
    yaml_b_opens = _open_once_then_fail(monkeypatch, yaml_b)
    argv = ["status"] if command == "status" else ["down", "--all"]
    capsys.readouterr()
    rc = cli.main(_state_args(state, *argv))
    captured = capsys.readouterr()
    assert rc == 0, captured.err
    assert decoy_yaml_opens == []
    assert decoy_py_opens == []
    assert not decoy_loads.exists()
    assert yaml_b_opens == ["Path.open"]
    assert _count_lines(py_b_loads) == 1
    assert Path.cwd().resolve() == dir_a.resolve()
    if command == "status":
        assert cli.load_state(state) == records
        assert "a-rec" in captured.out
        assert "b-rec" in captured.out
    else:
        assert cli.load_state(state) == {}
        assert py_a_term.read_text(encoding="utf-8").splitlines() == ["a-rec"]
        assert py_b_term.read_text(encoding="utf-8").splitlines() == ["b-rec"]


def test_batch_task_env_cannot_add_back_stripped_python_secrets(
    tmp_path: Path,
    isolate_commandinfer_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    _block_network(monkeypatch)
    _install_fake_timer(monkeypatch)
    monkeypatch.setattr(batch, "check_vllm_health", lambda *a, **kw: True)
    monkeypatch.setattr(batch, "fetch_vllm_metrics", lambda *a, **kw: None)
    class_secret = "PY_CLASS_SECRET_TOKEN"
    yaml_secret = "PY_YAML_SECRET_TOKEN"
    record_secret = "PY_RECORD_SECRET_TOKEN"
    plain = "TASK_PLAIN_SETTING"
    for name in (class_secret, yaml_secret, record_secret):
        monkeypatch.setenv(name, "secret-value")
    state = tmp_path / "state.json"
    term_log = tmp_path / "term.log"
    provider = _write_provider(
        tmp_path / "p.py",
        capabilities=(
            "ProviderCapabilities(billing=True, managed_lifecycle=True, "
            f"secret_env=({class_secret!r},))"
        ),
        default_instance_id="py-1",
        terminate_body=_logging_body(term_log, "str(instance_id)"),
    )
    _write_yaml_definition(
        isolate_commandinfer_config_dir,
        "my-py",
        path=str(provider),
        extra_yaml=f"secret_env:\n  - {yaml_secret}\n  - {record_secret}\n",
    )
    assert cli.main(_state_args(state, "up", "--provider", "my-py", "--config", "qwen3.8-27b")) == 0
    record = cli.load_state(state)["py-1"]
    assert set(record["secret_env_names"]) == {class_secret, yaml_secret, record_secret}
    names = [class_secret, yaml_secret, record_secret, plain]

    def _tasks(dump: Path, filename: str) -> Path:
        script = _child_env_script(dump, *names)
        path = tmp_path / filename
        path.write_text(
            json.dumps(
                {
                    "id": "t1",
                    "cmd": [sys.executable, "-c", script],
                    "env": {
                        class_secret: "re-added",
                        yaml_secret: "re-added",
                        record_secret: "re-added",
                        plain: "plain-value",
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )
        return path

    monkeypatch.setenv("PY_PROVIDER_INSTANCE_ID", "py-fresh")
    fresh_dump = tmp_path / "fresh-env.json"
    fresh_tasks = _tasks(fresh_dump, "fresh-tasks.jsonl")
    rc_fresh = cli.main(
        _state_args(
            state,
            "batch",
            "--provider",
            "my-py",
            "--config",
            "qwen3.8-27b",
            "--tasks",
            str(fresh_tasks),
            "--output-dir",
            str(tmp_path / "fresh-out"),
            "--concurrency",
            "1",
        )
    )
    assert rc_fresh == 0
    assert json.loads(fresh_dump.read_text(encoding="utf-8")) == [
        None,
        None,
        None,
        "plain-value",
    ]

    _write_yaml_definition(
        isolate_commandinfer_config_dir,
        "my-py",
        path=str(provider),
        extra_yaml=f"secret_env:\n  - {yaml_secret}\n",
    )
    reuse_dump = tmp_path / "reuse-env.json"
    reuse_tasks = _tasks(reuse_dump, "reuse-tasks.jsonl")
    rc_reuse = cli.main(
        _state_args(
            state,
            "batch",
            "--instance-id",
            "py-1",
            "--tasks",
            str(reuse_tasks),
            "--output-dir",
            str(tmp_path / "reuse-out"),
            "--concurrency",
            "1",
        )
    )
    assert rc_reuse == 0
    assert json.loads(reuse_dump.read_text(encoding="utf-8")) == [
        None,
        None,
        None,
        "plain-value",
    ]
