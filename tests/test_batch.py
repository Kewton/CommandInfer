"""Unit tests for commandinfer batch (worker pool, guards, resume, metrics, exit codes)."""

from __future__ import annotations

import json
import os
import signal
import sys
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest

from commandinfer import batch
from commandinfer import cli
from commandinfer.providers.base import InstanceInfo, InstanceStatus
from commandinfer.providers.runpod import RunPodProvider, get_default_hourly_rate


class FakeBatchProvider:
    """In-memory stub provider for testing commandinfer batch lifecycles."""

    def __init__(
        self,
        *,
        cost_usd: float = 0.40,
        cost_fn: Any = None,
        hourly_cost_usd: float = 2.69,
    ) -> None:
        self.cost_usd = cost_usd
        self.cost_fn = cost_fn
        self.hourly_cost_usd = hourly_cost_usd
        self.provision_calls: list[dict[str, Any]] = []
        self.terminated_ids: list[str] = []

    def provision(
        self,
        gpu_type: str,
        model_config: str,
        volume_id: str | None = None,
        vllm_overrides: dict[str, Any] | None = None,
    ) -> InstanceInfo:
        call: dict[str, Any] = {
            "gpu_type": gpu_type,
            "model_config": model_config,
            "volume_id": volume_id,
        }
        if vllm_overrides:
            call["vllm_overrides"] = dict(vllm_overrides)
        self.provision_calls.append(call)
        return InstanceInfo(
            instance_id="pod_batch_001",
            endpoint_url="https://pod_batch_001-8000.proxy.runpod.net",
            provider="runpod",
            gpu_type=gpu_type,
            model_config=model_config,
            hourly_cost_usd=self.hourly_cost_usd,
            created_at=datetime.now(timezone.utc),
            volume_id=volume_id,
            api_key="ci-batch-secret-token",
            status=InstanceStatus.STARTING,
        )

    def wait_until_ready(self, instance_id: str, timeout: int = 180) -> str:
        return f"https://{instance_id}-8000.proxy.runpod.net"

    def get_cost_estimate(self, instance_id: str) -> float:
        if self.cost_fn is not None:
            return float(self.cost_fn())
        return self.cost_usd

    def terminate(self, instance_id: str) -> None:
        self.terminated_ids.append(instance_id)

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


def _write_tasks(path: Path, tasks: list[dict[str, Any]]) -> Path:
    lines = [json.dumps(t) for t in tasks]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _patch_no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(batch, "fetch_vllm_metrics", lambda *a, **kw: None)
    monkeypatch.setattr(batch, "check_vllm_health", lambda *a, **kw: True)


def test_cloud_specific_default_hourly_rates_and_budget_cap() -> None:
    secure_rate = get_default_hourly_rate("NVIDIA RTX PRO 6000 Blackwell Server Edition", "SECURE")
    comm_rate = get_default_hourly_rate("NVIDIA RTX PRO 6000 Blackwell Server Edition", "COMMUNITY")
    assert secure_rate == pytest.approx(2.69)
    assert comm_rate == pytest.approx(1.69)
    assert comm_rate < secure_rate

    cap_secure = batch.compute_effective_max_runtime(
        3600,
        max_budget_usd=1.0,
        gpu_type="NVIDIA RTX PRO 6000 Blackwell Server Edition",
        cloud_type="SECURE",
    )
    cap_comm = batch.compute_effective_max_runtime(
        3600,
        max_budget_usd=1.0,
        gpu_type="NVIDIA RTX PRO 6000 Blackwell Server Edition",
        cloud_type="COMMUNITY",
    )
    assert cap_secure == int(1.0 / 2.69 * 3600) + 300
    assert cap_comm == int(1.0 / 1.69 * 3600) + 300
    assert cap_comm > cap_secure

    # Smaller explicit max_runtime wins
    assert (
        batch.compute_effective_max_runtime(
            600,
            max_budget_usd=10.0,
            gpu_type="NVIDIA RTX PRO 6000 Blackwell Server Edition",
            cloud_type="SECURE",
        )
        == 600
    )

    class _CustomRateProvider:
        @classmethod
        def hourly_rate(cls, gpu_type: str, **options: Any) -> float:
            return 10.0

    assert (
        batch.compute_effective_max_runtime(
            3600,
            max_budget_usd=1.0,
            gpu_type="any",
            cloud_type="SECURE",
            provider=_CustomRateProvider,
        )
        == 660
    )


def test_batch_budget_cap_rejects_provider_without_hourly_rate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from commandinfer.providers.registry import register_provider, unregister_provider

    _patch_no_network(monkeypatch)

    def _factory_provider(**_kwargs: Any) -> Any:
        raise AssertionError("provider must not be created")

    register_provider("factory-no-rate", _factory_provider)
    try:
        with pytest.raises(batch.BatchConfigError, match="hourly_rate"):
            batch.compute_effective_max_runtime(
                3600,
                max_budget_usd=1.0,
                gpu_type="any",
                cloud_type="SECURE",
                provider="factory-no-rate",
            )
        tasks_file = _write_tasks(
            tmp_path / "tasks.jsonl",
            [{"id": "t1", "cmd": [sys.executable, "-c", "pass"]}],
        )
        rc = cli.main(
            [
                "batch",
                "--provider",
                "factory-no-rate",
                "--tasks",
                str(tasks_file),
                "--max-budget-usd",
                "1.0",
                "--output-dir",
                str(tmp_path / "out"),
            ],
            provider_factory=_factory_provider,  # type: ignore[arg-type]
        )
    finally:
        unregister_provider("factory-no-rate")
    assert rc == 2
    err = capsys.readouterr().err
    assert "hourly_rate" in err
    assert "--max-budget-usd" in err


def test_batch_rejects_invalid_task_schemas_with_exit_2_without_provisioning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_no_network(monkeypatch)
    fake = FakeBatchProvider()

    invalid_payloads = [
        [{"id": "../escape", "cmd": [sys.executable, "-c", "pass"]}],
        [{"id": "..", "cmd": [sys.executable, "-c", "pass"]}],
        [
            {"id": "dup", "cmd": [sys.executable, "-c", "pass"]},
            {"id": "dup", "cmd": [sys.executable, "-c", "pass"]},
        ],
        [{"id": "t1", "cmd": "echo shell-not-allowed"}],
        [{"id": "t1", "cmd": []}],
        [{"id": "t1", "cmd": [sys.executable], "timeout_s": -5}],
    ]

    for idx, payload in enumerate(invalid_payloads):
        tasks_file = _write_tasks(tmp_path / f"bad_{idx}.jsonl", payload)
        rc = cli.main(
            ["batch", "--tasks", str(tasks_file), "--output-dir", str(tmp_path / f"out_{idx}")],
            provider_factory=lambda **_: fake,  # type: ignore[arg-type]
        )
        assert rc == 2
        assert fake.provision_calls == []


def test_batch_rejects_community_cloud_with_network_volume_and_allows_no_volume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _patch_no_network(monkeypatch)
    monkeypatch.setenv("RUNPOD_VOLUME_ID", "vol_env_123")
    tasks_file = _write_tasks(
        tmp_path / "tasks.jsonl",
        [{"id": "t1", "cmd": [sys.executable, "-c", "print('ok')"]}],
    )
    fake = FakeBatchProvider()

    # Rejects COMMUNITY + RUNPOD_VOLUME_ID from env
    rc_err = cli.main(
        [
            "batch",
            "--config",
            "qwen3.8-27b-nvfp4-131k",
            "--tasks",
            str(tasks_file),
            "--cloud",
            "community",
            "--output-dir",
            str(tmp_path / "out_err"),
        ],
        provider_factory=lambda **_: fake,  # type: ignore[arg-type]
    )
    assert rc_err == 2
    assert fake.provision_calls == []
    assert "COMMUNITY" in capsys.readouterr().err

    # Succeeds when --no-volume is passed, and caps MAX_RUNTIME_SECONDS with COMMUNITY rate
    captured_factory_kwargs: dict[str, Any] = {}

    def _factory(**kwargs: Any) -> FakeBatchProvider:
        captured_factory_kwargs.update(kwargs)
        return fake

    rc_ok = cli.main(
        [
            "batch",
            "--config",
            "qwen3.8-27b-nvfp4-131k",
            "--tasks",
            str(tasks_file),
            "--cloud",
            "community",
            "--no-volume",
            "--max-budget-usd",
            "1.0",
            "--max-runtime",
            "3600",
            "--output-dir",
            str(tmp_path / "out_ok"),
        ],
        provider_factory=_factory,  # type: ignore[arg-type]
    )
    assert rc_ok == 0
    assert captured_factory_kwargs["cloud_type"] == "COMMUNITY"
    assert captured_factory_kwargs["max_runtime_seconds"] == int(1.0 / 1.69 * 3600) + 300
    assert fake.provision_calls[0]["volume_id"] is None
    assert fake.terminated_ids == ["pod_batch_001"]


def test_batch_env_precedence_log_separation_and_secret_redaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _patch_no_network(monkeypatch)
    monkeypatch.setenv("RUNPOD_API_KEY", "rp_top_secret_999")
    monkeypatch.setenv("HF_TOKEN", "hf_top_secret_888")

    env_dump_path = tmp_path / "child_env.json"
    script = (
        "import json, os, sys; "
        "print('hello stdout'); "
        "print('hello stderr', file=sys.stderr); "
        f"open({str(env_dump_path)!r}, 'w').write(json.dumps({{"
        "'base_url': os.environ.get('COMMANDINFER_BASE_URL'), "
        "'api_key': os.environ.get('COMMANDINFER_API_KEY'), "
        "'model': os.environ.get('COMMANDINFER_MODEL'), "
        "'budget': os.environ.get('COMMANDINFER_CONTEXT_BUDGET'), "
        "'custom': os.environ.get('CUSTOM_VAR'), "
        "'has_runpod': 'RUNPOD_API_KEY' in os.environ, "
        "'has_hf': 'HF_TOKEN' in os.environ"
        "}))"
    )
    tasks_file = _write_tasks(
        tmp_path / "tasks.jsonl",
        [
            {
                "id": "task_env_1",
                "cmd": [sys.executable, "-c", script],
                "env": {
                    "CUSTOM_VAR": "preserved",
                    "COMMANDINFER_API_KEY": "hijacked-key",
                    "COMMANDINFER_BASE_URL": "https://evil.example/v1",
                    "RUNPOD_API_KEY": "injected_rp_key",
                    "HF_TOKEN": "injected_hf_key",
                },
            }
        ],
    )
    out_dir = tmp_path / "batch_out"
    fake = FakeBatchProvider(cost_usd=0.15)

    rc = cli.main(
        [
            "batch",
            "--config",
            "qwen3.8-27b-nvfp4-131k",
            "--tasks",
            str(tasks_file),
            "--concurrency",
            "2",
            "--context-reserve",
            "65536",
            "--output-dir",
            str(out_dir),
        ],
        provider_factory=lambda **_: fake,  # type: ignore[arg-type]
    )
    assert rc == 0
    assert fake.terminated_ids == ["pod_batch_001"]

    dumped = json.loads(env_dump_path.read_text(encoding="utf-8"))
    assert dumped["base_url"] == "https://pod_batch_001-8000.proxy.runpod.net/v1"
    assert dumped["api_key"] == "ci-batch-secret-token"
    assert dumped["model"] == "qwen3.8-27b-nvfp4"
    assert dumped["budget"] == "65536"
    assert dumped["custom"] == "preserved"
    assert dumped["has_runpod"] is False
    assert dumped["has_hf"] is False

    # Separated stdout / stderr logs
    assert "hello stdout" in (out_dir / "logs" / "task_env_1.stdout.log").read_text(
        encoding="utf-8"
    )
    assert "hello stderr" in (out_dir / "logs" / "task_env_1.stderr.log").read_text(
        encoding="utf-8"
    )

    # Secrets must NEVER appear in results.jsonl, summary.json, or stderr
    err_output = capsys.readouterr().err
    results_text = (out_dir / "results.jsonl").read_text(encoding="utf-8")
    summary_text = (out_dir / "summary.json").read_text(encoding="utf-8")
    for secret in ("ci-batch-secret-token", "rp_top_secret_999", "hf_top_secret_888"):
        assert secret not in err_output
        assert secret not in results_text
        assert secret not in summary_text


def test_batch_resume_skips_completed_handles_corrupt_line_and_zero_cost_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _patch_no_network(monkeypatch)
    out_dir = tmp_path / "batch_out"
    out_dir.mkdir(parents=True)

    # Pre-populate results.jsonl: t1 succeeded, t2 failed, plus a truncated trailing line
    (out_dir / "results.jsonl").write_text(
        json.dumps({"id": "t1", "status": "ok", "exit_code": 0})
        + "\n"
        + json.dumps({"id": "t2", "status": "failed", "exit_code": 1})
        + "\n"
        + '{"id": "t3", "status": "trunc\n',
        encoding="utf-8",
    )

    marker = tmp_path / "ran.log"
    tasks_file = _write_tasks(
        tmp_path / "tasks.jsonl",
        [
            {
                "id": tid,
                "cmd": [sys.executable, "-c", f"open({str(marker)!r}, 'a').write('{tid}\\n')"],
            }
            for tid in ("t1", "t2", "t3")
        ],
    )

    fake1 = FakeBatchProvider()
    rc1 = cli.main(
        [
            "batch",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(out_dir),
            "--resume",
            "--concurrency",
            "2",
        ],
        provider_factory=lambda **_: fake1,  # type: ignore[arg-type]
    )
    assert rc1 == 0
    assert len(fake1.provision_calls) == 1
    assert fake1.terminated_ids == ["pod_batch_001"]

    ran_ids = sorted(marker.read_text(encoding="utf-8").splitlines())
    assert ran_ids == ["t2", "t3"]  # t1 skipped, t2 & t3 executed
    assert "Skipping corrupted line" in capsys.readouterr().err

    # Second --resume when all tasks are completed -> zero-cost guard (NO provision!)
    fake2 = FakeBatchProvider()
    rc2 = cli.main(
        [
            "batch",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(out_dir),
            "--resume",
        ],
        provider_factory=lambda **_: fake2,  # type: ignore[arg-type]
    )
    assert rc2 == 0
    assert fake2.provision_calls == []
    assert fake2.terminated_ids == []


def test_batch_task_timeout_kills_process_group_including_grandchild(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_no_network(monkeypatch)
    pid_file = tmp_path / "grandchild.pid"
    spawn_grandchild = (
        "import subprocess, sys, time; "
        f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        f"open({str(pid_file)!r}, 'w').write(str(p.pid)); "
        "time.sleep(60)"
    )
    tasks_file = _write_tasks(
        tmp_path / "tasks.jsonl",
        [{"id": "hang1", "cmd": [sys.executable, "-c", spawn_grandchild], "timeout_s": 0.4}],
    )
    out_dir = tmp_path / "out_timeout"
    fake = FakeBatchProvider()

    rc = cli.main(
        [
            "batch",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(out_dir),
            "--concurrency",
            "1",
            "--max-consecutive-errors",
            "0",
        ],
        provider_factory=lambda **_: fake,  # type: ignore[arg-type]
    )
    assert rc == 1
    assert fake.terminated_ids == ["pod_batch_001"]

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["timed_out"] == 1
    assert summary["failed"] == 1

    # Verify grandchild process was also terminated via os.killpg
    if pid_file.exists():
        gpid = int(pid_file.read_text(encoding="utf-8").strip())
        deadline = time.monotonic() + 3.0
        alive = True
        while time.monotonic() < deadline:
            try:
                os.kill(gpid, 0)
                time.sleep(0.05)
            except ProcessLookupError:
                alive = False
                break
        assert not alive, f"Grandchild process {gpid} should have been terminated"


def test_batch_budget_guard_stops_dispatch_and_terminates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_no_network(monkeypatch)
    calls = {"n": 0}

    def _rising_cost() -> float:
        calls["n"] += 1
        # Exceeds budget $0.50 after initial checks
        return 0.10 if calls["n"] <= 1 else 0.60

    tasks_file = _write_tasks(
        tmp_path / "tasks.jsonl",
        [
            {"id": f"t{i}", "cmd": [sys.executable, "-c", "import time; time.sleep(0.15)"]}
            for i in range(6)
        ],
    )
    out_dir = tmp_path / "out_budget"
    fake = FakeBatchProvider(cost_fn=_rising_cost)

    rc = cli.main(
        [
            "batch",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(out_dir),
            "--concurrency",
            "1",
            "--max-budget-usd",
            "0.50",
            "--drain-timeout",
            "5",
        ],
        provider_factory=lambda **_: fake,  # type: ignore[arg-type]
    )
    assert rc == 1
    assert fake.terminated_ids == ["pod_batch_001"]
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["stop_reason"] == "budget_exceeded"
    assert summary["unstarted"] > 0


def test_batch_circuit_breaker_on_consecutive_task_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_no_network(monkeypatch)
    tasks_file = _write_tasks(
        tmp_path / "tasks.jsonl",
        [
            {"id": f"fail_{i}", "cmd": [sys.executable, "-c", "import sys; sys.exit(1)"]}
            for i in range(6)
        ],
    )
    out_dir = tmp_path / "out_cb"
    fake = FakeBatchProvider()

    rc = cli.main(
        [
            "batch",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(out_dir),
            "--concurrency",
            "1",
            "--max-consecutive-errors",
            "2",
        ],
        provider_factory=lambda **_: fake,  # type: ignore[arg-type]
    )
    assert rc == 1
    assert fake.terminated_ids == ["pod_batch_001"]
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["stop_reason"] == "circuit_breaker_task_errors"
    assert summary["completed_tasks"] == 2
    assert summary["unstarted"] == 4


def test_batch_circuit_breaker_on_consecutive_health_check_failures(
    tmp_path: Path,
) -> None:
    tasks = [
        batch.BatchTask(id=f"t{i}", cmd=[sys.executable, "-c", "import time; time.sleep(0.2)"])
        for i in range(5)
    ]
    out_dir = tmp_path / "out_health_cb"
    rc, summary = batch.run_batch_pool(
        tasks,
        base_exec_env=dict(os.environ),
        output_dir=out_dir,
        concurrency=1,
        max_consecutive_errors=2,
        health_check_interval=0.05,
        health_check_fn=lambda: False,
        metrics_fetch_fn=lambda: None,
    )
    assert rc == 1
    assert summary["stop_reason"] == "circuit_breaker_health_check"
    assert summary["unstarted"] > 0


def test_batch_sigint_returns_130_and_terminates_pod(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_no_network(monkeypatch)
    tasks_file = _write_tasks(
        tmp_path / "tasks.jsonl",
        [{"id": "slow", "cmd": [sys.executable, "-c", "import time; time.sleep(30)"]}],
    )
    out_dir = tmp_path / "out_sigint"
    fake = FakeBatchProvider()

    def _send_sigint() -> None:
        time.sleep(0.25)
        os.kill(os.getpid(), signal.SIGINT)

    sender = threading.Thread(target=_send_sigint, daemon=True)
    sender.start()

    rc = cli.main(
        [
            "batch",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(out_dir),
            "--concurrency",
            "1",
        ],
        provider_factory=lambda **_: fake,  # type: ignore[arg-type]
    )
    sender.join(timeout=2.0)

    assert rc == 130
    assert fake.terminated_ids == ["pod_batch_001"]
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["stop_reason"] == "sigint"


def test_batch_reuse_does_not_terminate_pod(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_no_network(monkeypatch)
    state_file = tmp_path / "instances.json"
    cli.save_state(
        state_file,
        {
            "pod_reused_9": {
                "instance_id": "pod_reused_9",
                "endpoint_url": "https://pod_reused_9-8000.proxy.runpod.net",
                "openai_base_url": "https://pod_reused_9-8000.proxy.runpod.net/v1",
                "provider": "runpod",
                "gpu_type": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
                "model_config": "qwen3.8-27b-nvfp4-131k",
                "hourly_cost_usd": 2.69,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "volume_id": None,
                "api_key": "ci-reused-key",
            }
        },
    )
    tasks_file = _write_tasks(
        tmp_path / "tasks.jsonl",
        [{"id": "r1", "cmd": [sys.executable, "-c", "print('reused')"]}],
    )
    fake = FakeBatchProvider()

    rc = cli.main(
        [
            "--state-file",
            str(state_file),
            "batch",
            "--reuse",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(tmp_path / "out_reuse"),
        ],
        provider_factory=lambda **_: fake,  # type: ignore[arg-type]
    )
    assert rc == 0
    assert fake.provision_calls == []
    assert fake.terminated_ids == []


def test_batch_vllm_metrics_diff_and_failure_resilience(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    metrics_start = "\n".join(
        [
            'vllm:prefix_cache_hits_total{model="qwen"} 1000',
            'vllm:prefix_cache_queries_total{model="qwen"} 2000',
            'vllm:spec_decode_num_accepted_tokens_total{model="qwen"} 100',
            'vllm:spec_decode_num_draft_tokens_total{model="qwen"} 200',
            'vllm:num_preemptions_total{model="qwen"} 0',
            'vllm:prompt_tokens_total{model="qwen"} 5000',
            'vllm:generation_tokens_total{model="qwen"} 500',
        ]
    )
    metrics_end = "\n".join(
        [
            'vllm:prefix_cache_hits_total{model="qwen"} 10000',
            'vllm:prefix_cache_queries_total{model="qwen"} 12000',
            'vllm:spec_decode_num_accepted_tokens_total{model="qwen"} 900',
            'vllm:spec_decode_num_draft_tokens_total{model="qwen"} 1200',
            'vllm:num_preemptions_total{model="qwen"} 2',
            'vllm:prompt_tokens_total{model="qwen"} 25000',
            'vllm:generation_tokens_total{model="qwen"} 2500',
        ]
    )
    snapshots = iter([metrics_start, metrics_end])
    monkeypatch.setattr(batch, "fetch_vllm_metrics", lambda *a, **kw: next(snapshots))
    monkeypatch.setattr(batch, "check_vllm_health", lambda *a, **kw: True)

    tasks_file = _write_tasks(
        tmp_path / "tasks.jsonl",
        [
            {"id": "m1", "cmd": [sys.executable, "-c", "print('ok1')"]},
            {"id": "m2", "cmd": [sys.executable, "-c", "print('ok2')"]},
        ],
    )
    out_dir = tmp_path / "out_metrics"
    fake = FakeBatchProvider(cost_usd=0.08)

    rc = cli.main(
        [
            "batch",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(out_dir),
            "--concurrency",
            "2",
        ],
        provider_factory=lambda **_: fake,  # type: ignore[arg-type]
    )
    assert rc == 0
    assert fake.terminated_ids == ["pod_batch_001"]
    assert (out_dir / "metrics_start.txt").exists()
    assert (out_dir / "metrics_end.txt").exists()

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    vm = summary["vllm_metrics"]
    assert vm["available"] is True
    assert vm["apc_hit_rate"] == pytest.approx(0.9)  # 9000 / 10000
    assert vm["mtp_acceptance_rate"] == pytest.approx(0.8)  # 800 / 1000
    assert vm["num_preemptions"] == 2
    assert vm["generation_tokens"] == 2000
    assert summary["cost_per_task_usd"] == pytest.approx(0.04)
    assert summary["cost_per_succeeded_task_usd"] == pytest.approx(0.04)

    err = capsys.readouterr().err
    assert "APC=90.00%" in err
    assert "MTP=80.00%" in err
    assert "preemptions=2" in err

    # Now verify /metrics exception does NOT block pod termination
    def _boom(*_a: Any, **_kw: Any) -> str | None:
        raise RuntimeError("metrics endpoint unreachable")

    monkeypatch.setattr(batch, "fetch_vllm_metrics", _boom)
    fake2 = FakeBatchProvider(cost_usd=0.05)
    rc2 = cli.main(
        [
            "batch",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(tmp_path / "out_metrics_fail"),
            "--concurrency",
            "2",
        ],
        provider_factory=lambda **_: fake2,  # type: ignore[arg-type]
    )
    assert rc2 == 0
    assert fake2.terminated_ids == ["pod_batch_001"]


def test_batch_monitor_throttles_budget_cost_checks(tmp_path: Path) -> None:
    cost_calls = {"n": 0}

    def _count_cost() -> float:
        cost_calls["n"] += 1
        return 0.05

    tasks = [
        batch.BatchTask(
            id="sleep_task",
            cmd=[sys.executable, "-c", "import time; time.sleep(0.6)"],
        )
    ]
    rc, summary = batch.run_batch_pool(
        tasks,
        base_exec_env=dict(os.environ),
        output_dir=tmp_path / "out_throttle",
        concurrency=1,
        max_budget_usd=5.0,
        budget_check_interval=5.0,
        progress_interval=10.0,
        cost_fn=_count_cost,
        health_check_fn=None,
        metrics_fetch_fn=None,
    )
    assert rc == 0
    assert summary["succeeded"] == 1
    # Must NOT hammer cost_fn on the 0.1s monitor loop (only pre-dispatch + final summary)
    assert cost_calls["n"] <= 3


def test_batch_runpod_provider_graphql_429_terminates_via_rest_and_bounds_graphql_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_no_network(monkeypatch)
    graphql_get_pod_calls = {"n": 0}
    rest_delete_calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.runpod.io":
            body = json.loads(request.content.decode("utf-8"))
            query = body["query"]
            if "podFindAndDeployOnDemand" in query:
                return httpx.Response(
                    200,
                    json={
                        "data": {
                            "podFindAndDeployOnDemand": {
                                "id": "pod_e2e_429",
                                "name": "batch-e2e",
                                "desiredStatus": "RUNNING",
                                "costPerHr": 2.69,
                            }
                        }
                    },
                )
            if "GetPod" in query:
                graphql_get_pod_calls["n"] += 1
                return httpx.Response(
                    200,
                    json={
                        "data": {
                            "pod": {
                                "id": "pod_e2e_429",
                                "costPerHr": 2.69,
                                "runtime": {"uptimeInSeconds": 60},
                            }
                        }
                    },
                )
            if "podTerminate" in query:
                return httpx.Response(
                    429,
                    json={"error": "Too Many Requests", "retryAfter": 416},
                )
            raise AssertionError(f"Unexpected GraphQL query: {query}")

        if request.url.host == "rest.runpod.io" and request.method == "DELETE":
            rest_delete_calls.append(request.url.path)
            return httpx.Response(204)

        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "qwen3.8-27b-nvfp4"}]})

        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))

    def _provider_factory(**kwargs: Any) -> RunPodProvider:
        return RunPodProvider(
            api_key="test-key",
            vllm_api_key=kwargs.get("vllm_api_key"),
            cloud_type=kwargs.get("cloud_type", "SECURE"),
            max_runtime_seconds=kwargs.get("max_runtime_seconds"),
            idle_timeout_seconds=kwargs.get("idle_timeout_seconds"),
            poll_interval=0.01,
            terminate_on_exit=False,
            http_client=client,
            cost_cache_ttl_seconds=60.0,
            rest_retry_backoff_seconds=0.0,
        )

    tasks_file = _write_tasks(
        tmp_path / "tasks.jsonl",
        [
            {"id": f"t{i}", "cmd": [sys.executable, "-c", "import time; time.sleep(0.15)"]}
            for i in range(4)
        ],
    )

    rc = cli.main(
        [
            "batch",
            "--config",
            "qwen3.8-27b-nvfp4-131k",
            "--tasks",
            str(tasks_file),
            "--concurrency",
            "2",
            "--max-budget-usd",
            "2.0",
            "--no-volume",
            "--output-dir",
            str(tmp_path / "out_e2e_429"),
        ],
        provider_factory=_provider_factory,
    )

    assert rc == 0
    # Cached get_cost_estimate + throttled _monitor must keep GraphQL GetPod calls minimal
    assert graphql_get_pod_calls["n"] <= 1
    # GraphQL 429 during terminate() must immediately fall back to REST DELETE /v1/pods/pod_e2e_429
    assert rest_delete_calls == ["/v1/pods/pod_e2e_429"]


def test_batch_task_mode_validation_and_docker_detection(tmp_path: Path) -> None:
    good = _write_tasks(
        tmp_path / "good_modes.jsonl",
        [
            {"id": "h1", "mode": "host", "cmd": [sys.executable, "-c", "pass"]},
            {"id": "d1", "mode": "docker", "cmd": [sys.executable, "-c", "pass"]},
            {"id": "d2", "cmd": ["docker", "run", "alpine", "true"]},
            {"id": "d3", "cmd": [sys.executable, "runner.py", "--mode", "docker"]},
            {"id": "h2", "cmd": [sys.executable, "runner.py", "--mode", "host"]},
        ],
    )
    loaded = batch.load_batch_tasks(good)
    assert [batch.is_docker_task(t) for t in loaded] == [False, True, True, True, False]

    bad = _write_tasks(
        tmp_path / "bad_mode.jsonl",
        [{"id": "x1", "mode": "kubernetes", "cmd": [sys.executable, "-c", "pass"]}],
    )
    with pytest.raises(batch.BatchConfigError, match="mode"):
        batch.load_batch_tasks(bad)


def test_batch_docker_concurrency_caps_concurrent_docker_tasks_and_injects_batch_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_no_network(monkeypatch)
    active_dir = tmp_path / "active"
    active_dir.mkdir()
    peak_file = tmp_path / "peaks.jsonl"
    batch_ids_file = tmp_path / "batch_ids.txt"

    # Each docker task creates a marker file, records concurrent marker count, sleeps briefly, removes marker
    worker_script = (
        "import json, os, pathlib, time\n"
        f"active_dir = pathlib.Path({str(active_dir)!r})\n"
        f"peak_file = pathlib.Path({str(peak_file)!r})\n"
        f"bid_file = pathlib.Path({str(batch_ids_file)!r})\n"
        "tid = os.environ['TASK_TAG']\n"
        "marker = active_dir / f'{tid}.lock'\n"
        "marker.write_text('1')\n"
        "time.sleep(0.15)\n"
        "cnt = len(list(active_dir.glob('*.lock')))\n"
        "with peak_file.open('a') as f:\n"
        "    f.write(json.dumps({'id': tid, 'concurrent': cnt}) + '\\n')\n"
        "with bid_file.open('a') as f:\n"
        "    f.write(os.environ.get('COMMANDINFER_BATCH_ID', '') + '\\n')\n"
        "time.sleep(0.15)\n"
        "marker.unlink(missing_ok=True)\n"
    )

    tasks_file = _write_tasks(
        tmp_path / "docker_tasks.jsonl",
        [
            {
                "id": f"dk-{i}",
                "mode": "docker",
                "cmd": [sys.executable, "-c", worker_script],
                "env": {
                    "TASK_TAG": f"dk-{i}",
                    # Attempt to spoof COMMANDINFER_BATCH_ID (must be blocked)
                    "COMMANDINFER_BATCH_ID": "spoofed-batch-id",
                },
            }
            for i in range(6)
        ],
    )

    cleanup_calls: list[str] = []

    def _fake_cleanup(bid: str) -> dict[str, Any]:
        cleanup_calls.append(bid)
        return {
            "batch_id": bid,
            "swept_container_ids": [],
            "unstopped_containers": 0,
            "error": None,
        }

    monkeypatch.setattr(batch, "cleanup_batch_docker_containers", _fake_cleanup)
    fake = FakeBatchProvider(cost_usd=0.20)
    out_dir = tmp_path / "out_docker_cap"

    rc = cli.main(
        [
            "batch",
            "--tasks",
            str(tasks_file),
            "--concurrency",
            "6",
            "--docker-concurrency",
            "2",
            "--output-dir",
            str(out_dir),
        ],
        provider_factory=lambda **_: fake,  # type: ignore[arg-type]
    )
    assert rc == 0
    assert fake.terminated_ids == ["pod_batch_001"]

    peaks = [
        json.loads(line)["concurrent"]
        for line in peak_file.read_text().splitlines()
        if line.strip()
    ]
    assert len(peaks) == 6
    assert max(peaks) <= 2

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    bid = summary["batch_id"]
    assert bid.startswith("ci-")
    assert summary["docker_concurrency"] == 2
    assert summary["docker_cleanup"]["unstopped_containers"] == 0
    assert cleanup_calls == [bid]

    seen_bids = {line.strip() for line in batch_ids_file.read_text().splitlines() if line.strip()}
    assert seen_bids == {bid}


def test_cleanup_batch_docker_containers_sweeps_leaked_and_handles_missing_docker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from commandinfer import vllm_proxy

    calls: list[list[str]] = []
    network_removed = {"done": False}

    class _FakeCompleted:
        def __init__(self, rc: int = 0, stdout: str = "", stderr: str = "") -> None:
            self.returncode = rc
            self.stdout = stdout
            self.stderr = stderr

    def _fake_run(cmd: list[str], **_kwargs: Any) -> _FakeCompleted:
        calls.append(list(cmd))
        if cmd[:3] == ["docker", "ps", "-aq"]:
            return _FakeCompleted(0, stdout="abc123\ndef456\n")
        if cmd[:3] == ["docker", "rm", "-f"]:
            return _FakeCompleted(0, stdout="abc123\ndef456\n")
        if cmd[:3] == ["docker", "ps", "-q"]:
            return _FakeCompleted(0, stdout="")
        if cmd[:4] == ["docker", "network", "ls", "-q"]:
            return _FakeCompleted(0, stdout="" if network_removed["done"] else "net789\n")
        if cmd[:3] == ["docker", "network", "rm"]:
            network_removed["done"] = True
            return _FakeCompleted(0, stdout="net789\n")
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr(batch.subprocess, "run", _fake_run)
    monkeypatch.setattr(vllm_proxy.subprocess, "run", _fake_run)
    res = batch.cleanup_batch_docker_containers("ci-test-123")
    assert res["batch_id"] == "ci-test-123"
    assert res["swept_container_ids"] == ["abc123", "def456"]
    assert res["unstopped_containers"] == 0
    assert res["swept_network_ids"] == ["net789"]
    assert res["leftover_networks"] == []
    assert res["error"] is None
    rm_c_idx = next(i for i, c in enumerate(calls) if c[:3] == ["docker", "rm", "-f"])
    rm_n_idx = next(i for i, c in enumerate(calls) if c[:3] == ["docker", "network", "rm"])
    assert rm_c_idx < rm_n_idx
    assert calls[rm_c_idx] == ["docker", "rm", "-f", "abc123", "def456"]
    assert calls[rm_n_idx] == ["docker", "network", "rm", "net789"]

    # Missing docker binary must degrade safely without raising
    def _missing_docker(*_a: Any, **_kw: Any) -> Any:
        raise FileNotFoundError("docker not found")

    monkeypatch.setattr(batch.subprocess, "run", _missing_docker)
    monkeypatch.setattr(vllm_proxy.subprocess, "run", _missing_docker)
    err_res = batch.cleanup_batch_docker_containers("ci-test-456")
    assert err_res["swept_container_ids"] == []
    assert err_res["unstopped_containers"] is None
    assert err_res["swept_network_ids"] == []
    assert err_res["leftover_networks"] == []
    assert "docker not found" in (err_res["error"] or "")


def test_batch_isolate_network_injects_proxy_env_keeps_host_health_and_tears_down(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from commandinfer import vllm_proxy

    health_urls: list[tuple[str, str | None]] = []
    metrics_urls: list[tuple[str, str | None]] = []
    started_proxies: list[dict[str, Any]] = []
    torn_down: list[str] = []

    monkeypatch.setattr(
        batch,
        "check_vllm_health",
        lambda url, key=None, **_kw: health_urls.append((url, key)) or True,
    )
    monkeypatch.setattr(
        batch,
        "fetch_vllm_metrics",
        lambda url, key=None, **_kw: metrics_urls.append((url, key)) or None,
    )

    def _fake_start_proxy(**kwargs: Any) -> vllm_proxy.IsolatedProxyHandle:
        started_proxies.append(dict(kwargs))
        return vllm_proxy.IsolatedProxyHandle(
            network_name="ci-net-batch-iso",
            container_name="ci-proxy-batch-iso",
            proxy_alias="ci-vllm-proxy",
            proxy_url="http://ci-vllm-proxy:8080/v1",
        )

    def _fake_teardown_proxy(handle: vllm_proxy.IsolatedProxyHandle) -> dict[str, Any]:
        torn_down.append(f"{handle.container_name}->{handle.network_name}")
        return {"container_removed": True, "network_removed": True}

    def _fake_cleanup(bid: str, **_kw: Any) -> dict[str, Any]:
        return {
            "batch_id": bid,
            "swept_container_ids": [],
            "unstopped_containers": 0,
            "swept_network_ids": [],
            "leftover_networks": [],
            "error": None,
        }

    monkeypatch.setattr(batch, "start_isolated_proxy", _fake_start_proxy)
    monkeypatch.setattr(batch, "teardown_isolated_proxy", _fake_teardown_proxy)
    monkeypatch.setattr(batch, "cleanup_batch_docker_containers", _fake_cleanup)

    dump_path = tmp_path / "isolated_child_env.json"
    child_script = (
        "import json, os; "
        f"open({str(dump_path)!r}, 'w').write(json.dumps({{"
        "'net': os.environ.get('COMMANDINFER_DOCKER_NETWORK'), "
        "'proxy_url': os.environ.get('COMMANDINFER_PROXY_URL'), "
        "'base_url': os.environ.get('COMMANDINFER_BASE_URL'), "
        "'api_key': os.environ.get('COMMANDINFER_API_KEY'), "
        "'batch_id': os.environ.get('COMMANDINFER_BATCH_ID')"
        "}))"
    )
    tasks_file = _write_tasks(
        tmp_path / "iso_tasks.jsonl",
        [
            {
                "id": "iso_t1",
                "mode": "docker",
                "cmd": [sys.executable, "-c", child_script],
                "env": {
                    # Attempt to spoof reserved COMMANDINFER_* keys (must be blocked)
                    "COMMANDINFER_DOCKER_NETWORK": "bridge",
                    "COMMANDINFER_PROXY_URL": "https://evil.example/v1",
                },
            }
        ],
    )
    fake = FakeBatchProvider(cost_usd=0.10)
    out_dir = tmp_path / "out_iso_batch"

    rc = cli.main(
        [
            "batch",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(out_dir),
            "--isolate-network",
            "--proxy-image",
            "python:3.12-slim",
            "--concurrency",
            "1",
        ],
        provider_factory=lambda **_: fake,  # type: ignore[arg-type]
    )
    assert rc == 0
    assert fake.terminated_ids == ["pod_batch_001"]

    # Sidecar received the REAL RunPod upstream URL and API key, and logs go under output_dir/logs
    assert len(started_proxies) == 1
    assert started_proxies[0]["upstream_url"] == "https://pod_batch_001-8000.proxy.runpod.net/v1"
    assert started_proxies[0]["api_key"] == "ci-batch-secret-token"
    assert started_proxies[0]["proxy_image"] == "python:3.12-slim"
    assert started_proxies[0]["log_path"] == out_dir / "logs" / "vllm_proxy.stderr.log"

    # Host-side /metrics kept using the REAL RunPod URL & key
    assert len(metrics_urls) >= 2
    assert metrics_urls[0] == (
        "https://pod_batch_001-8000.proxy.runpod.net/v1",
        "ci-batch-secret-token",
    )

    # Child task got isolated network & proxy URL, placeholder key, and NEVER the real secret/host
    dumped = json.loads(dump_path.read_text(encoding="utf-8"))
    assert dumped["net"] == "ci-net-batch-iso"
    assert dumped["proxy_url"] == "http://ci-vllm-proxy:8080/v1"
    assert dumped["base_url"] == "http://ci-vllm-proxy:8080/v1"
    assert dumped["api_key"] == vllm_proxy.PROXY_PLACEHOLDER_API_KEY
    assert "ci-batch-secret-token" not in json.dumps(dumped)
    assert "pod_batch_001-8000.proxy.runpod.net" not in json.dumps(dumped)

    # Proxy sidecar and internal network were torn down cleanly
    assert torn_down == ["ci-proxy-batch-iso->ci-net-batch-iso"]
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["isolate_network"] is True
    assert summary["docker_cleanup"]["unstopped_containers"] == 0
    assert summary["docker_cleanup"]["leftover_networks"] == []


# ---------------------------------------------------------------------------
# Issue #24: --resume-mode {success,completed}
# ---------------------------------------------------------------------------

_RESUME_RECORDS = [
    {"id": "ok1", "status": "ok", "exit_code": 0},
    {"id": "f1", "status": "failed", "exit_code": 1},
    {"id": "f2", "status": "failed", "exit_code": 2},
    {"id": "f3", "status": "failed", "exit_code": 3},
    {"id": "f124", "status": "failed", "exit_code": 124},
    {"id": "f125", "status": "failed", "exit_code": 125},
    {"id": "f130", "status": "failed", "exit_code": 130},
    {"id": "f137", "status": "failed", "exit_code": 137},
    {"id": "f143", "status": "failed", "exit_code": 143},
    {"id": "ab", "status": "aborted", "exit_code": 143},
    {"id": "to", "status": "timeout", "exit_code": None},
    {"id": "sp", "status": "spawn_error", "exit_code": None},
]
_RESUME_IDS = [r["id"] for r in _RESUME_RECORDS] + ["new1", "new2"]


def _write_resume_results(path: Path, extra: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r) + "\n" for r in _RESUME_RECORDS) + extra, encoding="utf-8"
    )
    return path


def test_resume_success_mode_skips_only_exit_code_zero(tmp_path: Path) -> None:
    # AC 1 (default unchanged)
    res = _write_resume_results(tmp_path / "results.jsonl")
    assert batch.load_completed_task_ids(res) == {"ok1"}
    assert batch.load_completed_task_ids(res, mode="success") == {"ok1"}


def test_resume_completed_mode_skips_failed_rc1_and_reruns_the_rest(tmp_path: Path) -> None:
    # AC 2
    res = _write_resume_results(tmp_path / "results.jsonl")
    assert batch.load_completed_task_ids(res, mode="completed") == {"ok1", "f1"}
    # AC 2b: allow-list override
    assert batch.load_completed_task_ids(res, mode="completed", completed_exit_codes={1, 3}) == {
        "ok1",
        "f1",
        "f3",
    }


@pytest.mark.parametrize("mode", ["success", "completed"])
def test_resume_skips_corrupted_trailing_line_with_warning(
    tmp_path: Path, mode: str, capsys: pytest.CaptureFixture[str]
) -> None:
    # AC 4
    res = _write_resume_results(
        tmp_path / "results.jsonl", extra='[1, 2]\n{"id": "f1", "status": "trunc\n'
    )
    expected = {"ok1"} if mode == "success" else {"ok1", "f1"}
    assert batch.load_completed_task_ids(res, mode=mode) == expected
    err = capsys.readouterr().err
    assert "Skipping corrupted line 14" in err
    assert "Skipping non-object line 13" in err


@pytest.mark.parametrize("mode", ["success", "completed"])
def test_resume_last_record_decides(tmp_path: Path, mode: str) -> None:
    # AC 5
    res = tmp_path / "results.jsonl"
    res.write_text(
        json.dumps({"id": "a", "status": "aborted", "exit_code": 143})
        + "\n"
        + json.dumps({"id": "b", "status": "ok", "exit_code": 0})
        + "\n"
        + json.dumps({"id": "a", "status": "ok", "exit_code": 0})
        + "\n"
        + json.dumps({"id": "b", "status": "failed", "exit_code": 125})
        + "\n",
        encoding="utf-8",
    )
    assert batch.load_completed_task_ids(res, mode=mode) == {"a"}


def test_resume_plan_startup_line_reports_mode_and_counts(tmp_path: Path) -> None:
    # AC 6
    res = _write_resume_results(tmp_path / "results.jsonl")
    skip, line = batch.plan_resume(_RESUME_IDS, res, mode="completed")
    assert skip == {"ok1", "f1"}
    assert line == (
        "resume-mode=completed: skipping 2 (ok 1, failed rc=1 1); re-running 7 failed (other exit codes), "
        "1 aborted, 1 timeout, 1 spawn_error; 2 not started"
    )
    skip, line = batch.plan_resume(_RESUME_IDS, res, mode="completed", completed_exit_codes={1, 3})
    assert (
        "skipping 3 (ok 1, failed rc=1 1, failed rc=3 1); re-running 6 failed (other exit codes)"
        in line
    )
    skip, line = batch.plan_resume(_RESUME_IDS, res)
    assert skip == {"ok1"}
    assert line == (
        "resume-mode=success: skipping 1 (exit_code 0 1); re-running 8 failed, 1 aborted, 1 timeout, "
        "1 spawn_error; 2 not started"
    )
    # Records for tasks outside the manifest are not counted.
    _, line = batch.plan_resume(["ok1", "zzz"], res, mode="completed")
    assert line.endswith(
        "skipping 1 (ok 1); re-running 0 failed (other exit codes), 0 aborted, 0 timeout, 0 spawn_error; 1 not started"
    )


def test_batch_cli_resume_mode_completed_runs_only_unfinished(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # AC 2 / 2b / 6 end-to-end through `commandinfer batch`
    _patch_no_network(monkeypatch)
    out_dir = tmp_path / "batch_out"
    _write_resume_results(out_dir / "results.jsonl")
    marker = tmp_path / "ran.log"
    tasks_file = _write_tasks(
        tmp_path / "tasks.jsonl",
        [
            {
                "id": tid,
                "cmd": [sys.executable, "-c", f"open({str(marker)!r}, 'a').write('{tid}\\n')"],
            }
            for tid in _RESUME_IDS
        ],
    )
    fake = FakeBatchProvider()
    rc = cli.main(
        [
            "batch",
            "--tasks",
            str(tasks_file),
            "--output-dir",
            str(out_dir),
            "--resume",
            "--resume-mode",
            "completed",
            "--resume-completed-exit-codes",
            "1,3",
            "--concurrency",
            "4",
        ],
        provider_factory=lambda **_: fake,  # type: ignore[arg-type]
    )
    assert rc == 0
    ran = sorted(marker.read_text(encoding="utf-8").splitlines())
    assert ran == sorted(set(_RESUME_IDS) - {"ok1", "f1", "f3"})
    err = capsys.readouterr().err
    assert "[batch] resume-mode=completed: skipping 3 (ok 1, failed rc=1 1, failed rc=3 1)" in err


@pytest.mark.parametrize(
    "extra",
    [
        ["--resume-mode", "completed"],  # AC 3: no --resume
        ["--resume", "--resume-completed-exit-codes", "1,3"],  # AC 2b: mode is success
        ["--resume-completed-exit-codes", "1"],  # no --resume at all
        ["--resume", "--resume-mode", "completed", "--resume-completed-exit-codes", "x"],
        ["--resume", "--resume-mode", "completed", "--resume-completed-exit-codes", "0"],
    ],
)
def test_batch_cli_resume_option_errors_exit_2_before_provisioning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    extra: list[str],
) -> None:
    _patch_no_network(monkeypatch)
    tasks_file = _write_tasks(
        tmp_path / "tasks.jsonl", [{"id": "t1", "cmd": [sys.executable, "-c", "pass"]}]
    )
    fake = FakeBatchProvider()
    rc = cli.main(
        ["batch", "--tasks", str(tasks_file), "--output-dir", str(tmp_path / "out"), *extra],
        provider_factory=lambda **_: fake,  # type: ignore[arg-type]
    )
    assert rc == 2
    assert fake.provision_calls == []
    assert "[batch] ERROR:" in capsys.readouterr().err
