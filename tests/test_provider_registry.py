"""Tests for the provider registry, provider selection CLI, and state routing."""

from __future__ import annotations

import argparse
import ast
import json
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from commandinfer import cli
from commandinfer.providers.base import (
    ComputeProvider,
    InstanceInfo,
    InstanceStatus,
    ProviderCapabilities,
)
from commandinfer.providers.registry import (
    UnknownProviderError,
    available_providers,
    get_provider_class,
    register_provider,
    unregister_provider,
)
from commandinfer.providers.runpod import RunPodProvider


def _make_fake_provider(
    name: str,
    *,
    instance_id: str = "pod_fake_1",
    cost: float = 1.23,
) -> tuple[type[ComputeProvider], dict[str, list[Any]]]:
    calls: dict[str, list[Any]] = {
        "created": [],
        "provisioned": [],
        "ready": [],
        "cost": [],
        "terminated": [],
    }

    class FakeProvider(ComputeProvider):
        capabilities = ProviderCapabilities(
            billing=False,
            watchdog=False,
            volumes=False,
            managed_lifecycle=True,
            default_concurrency=2,
        )

        @classmethod
        def add_cli_arguments(cls, parser: argparse.ArgumentParser, subcommand: str) -> None:
            if subcommand in ("up", "exec", "batch"):
                parser.add_argument(f"--{name}-flag", dest="fake_flag", default=None)

        @classmethod
        def from_cli_args(cls, args: argparse.Namespace, **common: Any) -> FakeProvider:
            instance = cls()
            calls["created"].append({"common": dict(common), "args": vars(args)})
            return instance

        def provision(
            self,
            gpu_type: str,
            model_config: str,
            volume_id: str | None = None,
            vllm_overrides: dict[str, Any] | None = None,
        ) -> InstanceInfo:
            call = {
                "gpu_type": gpu_type,
                "model_config": model_config,
                "volume_id": volume_id,
            }
            calls["provisioned"].append(call)
            return InstanceInfo(
                instance_id=instance_id,
                endpoint_url="https://fake.invalid",
                provider=name,
                gpu_type=gpu_type,
                model_config=model_config,
                hourly_cost_usd=cost,
                created_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
                volume_id=volume_id,
                api_key="fake-key",
                status=InstanceStatus.STARTING,
            )

        def wait_until_ready(self, instance_id: str, timeout: int = 180) -> str:
            calls["ready"].append(instance_id)
            return "https://fake.invalid"

        def get_cost_estimate(self, instance_id: str) -> float:
            calls["cost"].append(instance_id)
            return cost

        def terminate(self, instance_id: str) -> None:
            calls["terminated"].append(instance_id)

        @contextmanager
        def managed_instance(
            self,
            gpu_type: str,
            model_config: str,
            volume_id: str | None = None,
            timeout: int = 180,
            vllm_overrides: dict[str, Any] | None = None,
        ):
            inst = self.provision(
                gpu_type=gpu_type,
                model_config=model_config,
                volume_id=volume_id,
                vllm_overrides=vllm_overrides,
            )
            try:
                inst.endpoint_url = self.wait_until_ready(inst.instance_id, timeout=timeout)
                inst.status = InstanceStatus.READY
                yield inst
            finally:
                self.terminate(inst.instance_id)

    FakeProvider.name = name  # type: ignore[misc, assignment]
    return FakeProvider, calls


@pytest.fixture
def register_fake() -> Any:
    names: list[str] = []

    def _register(
        name: str, *, instance_id: str = "pod_fake_1", cost: float = 1.23
    ) -> tuple[type[ComputeProvider], dict[str, list[Any]]]:
        provider_cls, calls = _make_fake_provider(name, instance_id=instance_id, cost=cost)
        register_provider(name, provider_cls)
        names.append(name)
        return provider_cls, calls

    yield _register
    for name in names:
        unregister_provider(name)


def _no_provider_factory(**kwargs: Any) -> Any:
    raise AssertionError(f"provider must not be created: {kwargs}")


def test_registry_lists_and_resolves_builtin_and_registered_providers() -> None:
    assert "runpod" in available_providers()
    assert get_provider_class("runpod") is RunPodProvider

    provider_cls, _calls = _make_fake_provider("test-registry-fake")
    register_provider("test-registry-fake", provider_cls)
    try:
        assert "test-registry-fake" in available_providers()
        assert get_provider_class("test-registry-fake") is provider_cls
    finally:
        unregister_provider("test-registry-fake")
    assert "test-registry-fake" not in available_providers()

    # Factory functions are accepted as provider entries too.
    def factory(**kwargs: Any) -> Any:
        return kwargs

    register_provider("test-registry-factory", factory)
    try:
        assert get_provider_class("test-registry-factory") is factory
    finally:
        unregister_provider("test-registry-factory")


@pytest.mark.parametrize("bad_name", ["unknown-provider", "", "   "])
def test_registry_unknown_provider_error_lists_candidates(bad_name: str) -> None:
    with pytest.raises(UnknownProviderError) as exc_info:
        get_provider_class(bad_name)
    message = str(exc_info.value)
    assert "Unknown provider" in message
    assert "runpod" in message


def test_registry_unknown_provider_error_quotes_representations_once() -> None:
    assert str(UnknownProviderError("missing")).startswith("Unknown provider 'missing'.")
    message = str(UnknownProviderError(None))
    assert message.startswith("Unknown provider None.")
    assert "\"'None'\"" not in message


def test_cli_cli_and_batch_modules_do_not_import_runpod() -> None:
    root = Path(__file__).resolve().parent.parent
    targets = [
        root / "src" / "commandinfer" / "batch.py",
        root / "src" / "commandinfer" / "cli.py",
        root / "src" / "commandinfer" / "benchmarks" / "eval_throughput.py",
    ]
    forbidden = "commandinfer.providers.runpod"
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(alias.name != forbidden for alias in node.names), path
                assert all(not alias.name.startswith(f"{forbidden}.") for alias in node.names), path
            elif isinstance(node, ast.ImportFrom):
                assert node.module != forbidden, path
                assert not (
                    node.module == "commandinfer.providers"
                    and any(alias.name == "runpod" for alias in node.names)
                ), path


@pytest.mark.parametrize(
    "argv",
    [
        ["up", "--provider", "unknown"],
        ["exec", "--provider", "unknown", "--", "echo", "hi"],
        ["batch", "--provider", "unknown", "--tasks", "missing.jsonl"],
        ["status", "--provider", "unknown"],
        ["down", "--provider", "unknown"],
        ["up", "--provider=unknown"],
    ],
)
def test_cli_unknown_provider_exits_2_with_candidates(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    rc = cli.main(argv, provider_factory=_no_provider_factory)
    assert rc == 2
    err = capsys.readouterr().err
    assert "Unknown provider 'unknown'" in err
    assert "runpod" in err


@pytest.mark.parametrize(
    "argv",
    [
        ["up", "--provider", "runpod", "--provider", "runpod"],
        ["up", "--provider", "runpod", "--provider=other"],
        ["exec", "--provider", "runpod", "--provider", "other", "--", "echo", "hi"],
        ["batch", "--provider", "runpod", "--provider", "other", "--tasks", "x"],
        ["status", "--provider", "runpod", "--provider", "other"],
        ["down", "--provider", "runpod", "--provider", "other"],
    ],
)
def test_cli_duplicate_or_conflicting_provider_exits_2_before_creation(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    rc = cli.main(argv, provider_factory=_no_provider_factory)
    assert rc == 2
    assert "--provider" in capsys.readouterr().err


def test_cli_provider_missing_value_exits_2(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli.main(["up", "--provider"], provider_factory=_no_provider_factory)
    assert rc == 2
    assert "expected one argument" in capsys.readouterr().err


def test_cli_bench_unknown_provider_exits_2_with_candidates(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = cli.main(["bench", "--provider", "unknown"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "Unknown provider 'unknown'" in err
    assert "runpod" in err


def test_status_and_down_accept_legacy_record_without_provider(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    state_file = tmp_path / "instances.json"
    cli.save_state(
        state_file,
        {
            "pod_legacy": {
                "instance_id": "pod_legacy",
                "openai_base_url": "https://legacy.invalid/v1",
                "gpu_type": "NVIDIA L40S",
                "hourly_cost_usd": 1.09,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
        },
    )
    created: list[Any] = []

    class StubProvider:
        def get_cost_estimate(self, instance_id: str) -> float:
            return 0.4321

        def terminate(self, instance_id: str) -> None:
            created.append(instance_id)

    stub = StubProvider()

    def factory(**kwargs: Any) -> StubProvider:
        return stub

    rc_status = cli.main(
        ["--state-file", str(state_file), "status"],
        provider_factory=factory,
    )
    assert rc_status == 0
    out = capsys.readouterr().out
    assert "pod_legacy" in out
    assert "$0.4321" in out
    assert "https://legacy.invalid/v1" in out

    rc_down = cli.main(
        ["--state-file", str(state_file), "down"],
        provider_factory=factory,
    )
    assert rc_down == 0
    assert created == ["pod_legacy"]
    assert cli.load_state(state_file) == {}


def test_status_and_down_route_mixed_records_to_each_provider(
    tmp_path: Path, register_fake: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    _provider_a, calls_a = register_fake("fake-a", cost=1.5)
    _provider_b, calls_b = register_fake("fake-b", cost=2.5)
    state_file = tmp_path / "instances.json"
    cli.save_state(
        state_file,
        {
            "pod_a": {
                "instance_id": "pod_a",
                "provider": "fake-a",
                "gpu_type": "gpu-a",
                "openai_base_url": "https://a.invalid/v1",
            },
            "pod_b": {
                "instance_id": "pod_b",
                "provider": "fake-b",
                "gpu_type": "gpu-b",
                "openai_base_url": "https://b.invalid/v1",
            },
        },
    )

    rc_status = cli.main(["--state-file", str(state_file), "status"])
    assert rc_status == 0
    assert calls_a["cost"] == ["pod_a"]
    assert calls_b["cost"] == ["pod_b"]
    out = capsys.readouterr().out
    assert "$1.5000" in out
    assert "$2.5000" in out
    assert "https://a.invalid/v1" in out
    assert "https://b.invalid/v1" in out

    rc_down = cli.main(["--state-file", str(state_file), "down", "--all"])
    assert rc_down == 0
    assert calls_a["terminated"] == ["pod_a"]
    assert calls_b["terminated"] == ["pod_b"]
    assert cli.load_state(state_file) == {}


@pytest.mark.parametrize("bad_provider", ["unknown-provider", "", None, 123])
def test_status_and_down_reject_unknown_or_empty_record_provider(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], bad_provider: Any
) -> None:
    state_file = tmp_path / "instances.json"
    original = {
        "pod_bad": {"instance_id": "pod_bad", "provider": bad_provider},
    }
    cli.save_state(state_file, original)

    rc_status = cli.main(["--state-file", str(state_file), "status"])
    assert rc_status == 2
    assert "Unknown provider" in capsys.readouterr().err

    rc_down = cli.main(["--state-file", str(state_file), "down", "--all"])
    assert rc_down == 2
    assert "Unknown provider" in capsys.readouterr().err
    assert cli.load_state(state_file) == original


def test_down_does_not_terminate_other_records_when_one_provider_is_unknown(
    tmp_path: Path, register_fake: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    _provider_a, calls_a = register_fake("fake-a")
    state_file = tmp_path / "instances.json"
    original = {
        "pod_a": {"instance_id": "pod_a", "provider": "fake-a"},
        "pod_bad": {"instance_id": "pod_bad", "provider": "no-such-provider"},
    }
    cli.save_state(state_file, original)

    rc = cli.main(["--state-file", str(state_file), "down", "--all"])
    assert rc == 2
    assert "Unknown provider" in capsys.readouterr().err
    assert calls_a["created"] == []
    assert calls_a["terminated"] == []
    assert cli.load_state(state_file) == original


def test_up_refuses_to_overwrite_same_id_record_of_other_provider(
    tmp_path: Path, register_fake: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    _provider_a, calls_a = register_fake("fake-a", instance_id="pod_shared")
    _provider_b, calls_b = register_fake("fake-b", instance_id="pod_shared")
    state_file = tmp_path / "instances.json"
    cli.save_state(
        state_file,
        {
            "pod_shared": {
                "instance_id": "pod_shared",
                "provider": "fake-a",
                "openai_base_url": "https://a.invalid/v1",
                "gpu_type": "gpu-a",
                "model_config": "qwen3.8-27b",
            }
        },
    )

    rc = cli.main(
        ["--state-file", str(state_file), "up", "--provider", "fake-b"],
        provider_factory=None,
    )
    assert rc == 2
    assert len(calls_b["provisioned"]) == 1
    assert calls_b["terminated"] == ["pod_shared"]
    assert calls_a["created"] == []
    assert calls_a["terminated"] == []
    assert "refusing to overwrite" in capsys.readouterr().err
    state = cli.load_state(state_file)
    assert state["pod_shared"]["provider"] == "fake-a"
    assert state["pod_shared"]["openai_base_url"] == "https://a.invalid/v1"


def test_exec_and_batch_reuse_reject_conflicting_provider_without_side_effects(
    tmp_path: Path, register_fake: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    _provider_a, calls_a = register_fake("fake-a", instance_id="pod_reused")
    _provider_b, calls_b = register_fake("fake-b", instance_id="pod_reused")
    state_file = tmp_path / "instances.json"
    original = {
        "pod_reused": {
            "instance_id": "pod_reused",
            "provider": "fake-a",
            "openai_base_url": "https://a.invalid/v1",
            "api_key": "ci-reused-key",
            "model_config": "qwen3.8-27b",
            "hourly_cost_usd": 1.0,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
    }
    cli.save_state(state_file, original)

    rc_exec = cli.main(
        [
            "--state-file",
            str(state_file),
            "exec",
            "--reuse",
            "--provider",
            "fake-b",
            "--",
            sys.executable,
            "-c",
            "pass",
        ]
    )
    assert rc_exec == 2
    assert "conflicts" in capsys.readouterr().err

    tasks_file = tmp_path / "tasks.jsonl"
    tasks_file.write_text(
        json.dumps({"id": "t1", "cmd": [sys.executable, "-c", "pass"]}) + "\n",
        encoding="utf-8",
    )
    rc_batch = cli.main(
        [
            "--state-file",
            str(state_file),
            "batch",
            "--reuse",
            "--provider",
            "fake-b",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    assert rc_batch == 2
    assert "conflicts" in capsys.readouterr().err

    for calls in (calls_a, calls_b):
        assert calls["created"] == []
        assert calls["provisioned"] == []
        assert calls["terminated"] == []
    assert cli.load_state(state_file) == original


@pytest.mark.parametrize("bad_provider", ["unknown-provider", ""])
def test_reuse_rejects_unknown_or_empty_record_provider_without_side_effects(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], bad_provider: str
) -> None:
    state_file = tmp_path / "instances.json"
    original = {
        "pod_bad": {
            "instance_id": "pod_bad",
            "provider": bad_provider,
            "openai_base_url": "https://bad.invalid/v1",
            "api_key": "ci-key",
            "model_config": "qwen3.8-27b",
            "hourly_cost_usd": 1.0,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
    }
    cli.save_state(state_file, original)

    rc_exec = cli.main(
        [
            "--state-file",
            str(state_file),
            "exec",
            "--instance-id",
            "pod_bad",
            "--",
            sys.executable,
            "-c",
            "pass",
        ],
        provider_factory=_no_provider_factory,
    )
    assert rc_exec == 2
    assert "Unknown provider" in capsys.readouterr().err

    tasks_file = tmp_path / "tasks.jsonl"
    tasks_file.write_text(
        json.dumps({"id": "t1", "cmd": [sys.executable, "-c", "pass"]}) + "\n",
        encoding="utf-8",
    )
    rc_batch = cli.main(
        [
            "--state-file",
            str(state_file),
            "batch",
            "--instance-id",
            "pod_bad",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(tmp_path / "out"),
        ],
        provider_factory=_no_provider_factory,
    )
    assert rc_batch == 2
    assert "Unknown provider" in capsys.readouterr().err
    assert cli.load_state(state_file) == original


def test_status_and_down_provider_flag_is_fallback_for_untracked_id(
    tmp_path: Path, register_fake: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    _provider, calls = register_fake("fake-fallback", cost=0.75)
    state_file = tmp_path / "instances.json"
    cli.save_state(state_file, {})

    rc_status = cli.main(
        ["--state-file", str(state_file), "status", "pod_untracked", "--provider", "fake-fallback"]
    )
    assert rc_status == 0
    assert calls["cost"] == ["pod_untracked"]
    out = capsys.readouterr().out
    assert "pod_untracked" in out
    assert "$0.7500" in out

    rc_down = cli.main(
        ["--state-file", str(state_file), "down", "pod_untracked", "--provider", "fake-fallback"]
    )
    assert rc_down == 0
    assert calls["terminated"] == ["pod_untracked"]


def test_runpod_cli_argument_registration_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RUNPOD_VOLUME_ID", "vol_env")
    parser = argparse.ArgumentParser()
    RunPodProvider.add_cli_arguments(parser, "batch")
    args = parser.parse_args(["--cloud", "community", "--no-volume"])
    assert args.cloud_type == "COMMUNITY"
    assert args.no_volume is True
    assert args.volume_id == "vol_env"

    invalid = argparse.Namespace(
        cloud_type="COMMUNITY",
        volume_id="vol_123",
        no_volume=False,
        reuse=False,
        instance_id=None,
    )
    with pytest.raises(ValueError, match="COMMUNITY"):
        RunPodProvider.validate_cli_args(invalid, "batch")

    invalid.reuse = True
    RunPodProvider.validate_cli_args(invalid, "batch")
    invalid.reuse = False
    invalid.no_volume = True
    RunPodProvider.validate_cli_args(invalid, "batch")
