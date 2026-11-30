"""Unit tests for cli.py (up / status / down / bench)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

import cli
from providers.base import HealthCheckTimeoutError, InstanceInfo, InstanceStatus


class FakeRunPodProvider:
    """In-memory stub implementing the RunPodProvider methods used by cli.py."""

    def __init__(
        self,
        *,
        fail_wait: bool = False,
        cost_usd: float = 0.25,
    ) -> None:
        self.fail_wait = fail_wait
        self.cost_usd = cost_usd
        self.provision_calls: list[dict[str, Any]] = []
        self.terminated_ids: list[str] = []

    def provision(
        self,
        gpu_type: str,
        model_config: str,
        volume_id: str | None = None,
    ) -> InstanceInfo:
        self.provision_calls.append(
            {"gpu_type": gpu_type, "model_config": model_config, "volume_id": volume_id}
        )
        return InstanceInfo(
            instance_id="pod_cli_123",
            endpoint_url="https://pod_cli_123-8000.proxy.runpod.net",
            provider="runpod",
            gpu_type=gpu_type,
            model_config=model_config,
            hourly_cost_usd=1.09,
            created_at=datetime(2026, 11, 30, 0, 0, tzinfo=timezone.utc),
            volume_id=volume_id,
            api_key="ci-test-secret",
            status=InstanceStatus.STARTING,
        )

    def wait_until_ready(self, instance_id: str, timeout: int = 180) -> str:
        if self.fail_wait:
            raise HealthCheckTimeoutError("timed out")
        return f"https://{instance_id}-8000.proxy.runpod.net"

    def get_cost_estimate(self, instance_id: str) -> float:
        return self.cost_usd

    def terminate(self, instance_id: str) -> None:
        self.terminated_ids.append(instance_id)


def test_cli_up_status_down_lifecycle(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    state_file = tmp_path / "instances.json"
    fake = FakeRunPodProvider(cost_usd=0.3633)

    rc = cli.main(
        [
            "--state-file",
            str(state_file),
            "up",
            "--config",
            "qwen3.8-27b",
            "--volume-id",
            "tg8ssv0gya",
        ],
        provider_factory=lambda **_: fake,  # type: ignore[arg-type]
    )
    assert rc == 0
    assert fake.provision_calls == [
        {
            "gpu_type": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            "model_config": "qwen3.8-27b",
            "volume_id": "tg8ssv0gya",
        }
    ]
    out = capsys.readouterr().out
    assert "pod_cli_123" in out
    assert "https://pod_cli_123-8000.proxy.runpod.net/v1" in out
    assert "ci-test-secret" in out

    saved = cli.load_state(state_file)
    assert "pod_cli_123" in saved
    assert saved["pod_cli_123"]["api_key"] == "ci-test-secret"

    # status reads tracked instances and prints cost estimate
    rc_status = cli.main(
        ["--state-file", str(state_file), "status"],
        provider_factory=lambda **_: fake,  # type: ignore[arg-type]
    )
    assert rc_status == 0
    status_out = capsys.readouterr().out
    assert "pod_cli_123" in status_out
    assert "$0.3633" in status_out

    # down without explicit ID terminates the single tracked instance
    rc_down = cli.main(
        ["--state-file", str(state_file), "down"],
        provider_factory=lambda **_: fake,  # type: ignore[arg-type]
    )
    assert rc_down == 0
    assert fake.terminated_ids == ["pod_cli_123"]
    assert cli.load_state(state_file) == {}


def test_cli_up_terminates_pod_if_health_check_fails(tmp_path: Path) -> None:
    state_file = tmp_path / "instances.json"
    fake = FakeRunPodProvider(fail_wait=True)

    with pytest.raises(HealthCheckTimeoutError):
        cli.main(
            ["--state-file", str(state_file), "up", "--config", "qwen3.8-27b"],
            provider_factory=lambda **_: fake,  # type: ignore[arg-type]
        )

    assert fake.terminated_ids == ["pod_cli_123"]
    assert not state_file.exists()


def test_cli_down_all_terminates_multiple_instances(tmp_path: Path) -> None:
    state_file = tmp_path / "instances.json"
    cli.save_state(
        state_file,
        {
            "pod_a": {"instance_id": "pod_a"},
            "pod_b": {"instance_id": "pod_b"},
        },
    )
    fake = FakeRunPodProvider()

    rc = cli.main(
        ["--state-file", str(state_file), "down", "--all"],
        provider_factory=lambda **_: fake,  # type: ignore[arg-type]
    )
    assert rc == 0
    assert fake.terminated_ids == ["pod_a", "pod_b"]
    assert cli.load_state(state_file) == {}


def test_cli_bench_reports_missing_benchmark_module(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _raise_missing(name: str) -> Any:
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(cli.importlib, "import_module", _raise_missing)
    rc = cli.main(["bench"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "eval_throughput.py" in err
