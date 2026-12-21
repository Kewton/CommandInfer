"""Unit tests for commandinfer.benchmarks.eval_throughput and the CLI bench dispatch."""

from __future__ import annotations

import asyncio
import json
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest

from commandinfer import cli
from commandinfer.benchmarks import eval_throughput
from commandinfer.benchmarks.eval_throughput import (
    BenchmarkReport,
    build_shared_prefix,
    build_task_messages,
    compute_apc_metrics,
    format_report,
    parse_prometheus_metrics,
    parse_sweep_levels,
    run_benchmark,
)
from commandinfer.providers.base import ComputeProvider, InstanceInfo, InstanceStatus
from commandinfer.providers.registry import register_provider, unregister_provider


def test_parse_prometheus_and_compute_apc_metrics() -> None:
    before_text = """
# HELP vllm:prefix_cache_hits_total Prefix cache hits
# TYPE vllm:prefix_cache_hits_total counter
vllm:prefix_cache_hits_total{model_name="qwen3.8-27b"} 1000
vllm:prefix_cache_queries_total{model_name="qwen3.8-27b"} 2000
"""
    after_text = """
vllm:prefix_cache_hits_total{model_name="qwen3.8-27b"} 19000
vllm:prefix_cache_queries_total{model_name="qwen3.8-27b"} 22000
"""
    before = parse_prometheus_metrics(before_text)
    after = parse_prometheus_metrics(after_text)
    rate, delta_hits = compute_apc_metrics(before, after)
    assert delta_hits == pytest.approx(18000.0)
    assert rate == pytest.approx(0.9, rel=1e-4)


def test_run_benchmark_20_way_concurrency_with_bearer_auth() -> None:
    metrics_calls = {"count": 0}
    seen_prefixes: set[str] = set()
    seen_suffixes: set[str] = set()

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("Authorization") == "Bearer ci-bench-key"
        if request.url.path == "/metrics":
            metrics_calls["count"] += 1
            if metrics_calls["count"] == 1:
                body = (
                    'vllm:prefix_cache_hits_total{model="qwen"} 500\n'
                    'vllm:prefix_cache_queries_total{model="qwen"} 1000\n'
                )
            else:
                body = (
                    'vllm:prefix_cache_hits_total{model="qwen"} 18500\n'
                    'vllm:prefix_cache_queries_total{model="qwen"} 21000\n'
                )
            return httpx.Response(200, text=body)

        if request.url.path == "/v1/chat/completions":
            payload = json.loads(request.content.decode("utf-8"))
            assert payload["model"] == "qwen3.8-27b"
            assert "options" not in payload  # strictly OpenAI-compatible
            seen_prefixes.add(payload["messages"][0]["content"])
            seen_suffixes.add(payload["messages"][1]["content"])
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-test",
                    "choices": [{"message": {"role": "assistant", "content": "def f(): pass"}}],
                    "usage": {"prompt_tokens": 1000, "completion_tokens": 120},
                },
            )

        raise AssertionError(f"Unexpected URL: {request.url}")

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await run_benchmark(
                base_url="https://pod123-8000.proxy.runpod.net/v1",
                model="qwen3.8-27b",
                api_key="ci-bench-key",
                concurrency=20,
                num_requests=20,
                warmup=True,
                hourly_rate_usd=1.09,
                http_client=client,
            )

    report = asyncio.run(_run())
    assert report.succeeded == 20
    assert report.failed == 0
    assert report.total_prompt_tokens == 20000
    assert report.total_completion_tokens == 2400
    assert report.completion_tps > 0
    assert report.apc_hit_rate == pytest.approx(0.9, rel=1e-4)
    assert report.cost_per_completed_task_usd is not None
    # Fixed immutable prefix across all requests + distinct variable suffixes (warmup + 20 tasks)
    assert len(seen_prefixes) == 1
    assert len(seen_suffixes) == 21

    text = format_report(report)
    assert "90.0%" in text
    assert "qwen3.8-27b" in text


def test_cli_bench_dispatches_to_eval_throughput(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["bench", "--help"])
    assert exc_info.value.code == 0
    out = capsys.readouterr().out
    assert "--concurrency" in out
    assert "--provision" in out
    assert "--prefix-tokens" in out
    assert "--sweep" in out


def test_cli_bench_forwards_arguments_in_original_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, list[str]] = {}

    class _FakeBenchModule:
        @staticmethod
        def main(argv: list[str]) -> int:
            captured["argv"] = list(argv)
            return 7

    def _fake_import(name: str) -> _FakeBenchModule:
        assert name == "commandinfer.benchmarks.eval_throughput"
        return _FakeBenchModule()

    monkeypatch.setattr(cli.importlib, "import_module", _fake_import)
    rc = cli.main(
        [
            "bench",
            "--provider",
            "runpod",
            "--base-url",
            "https://example.invalid/v1",
            "--provider=fake",
            "--concurrency",
            "20",
            "--provision",
        ]
    )
    assert rc == 7
    assert captured["argv"] == [
        "--provider",
        "runpod",
        "--base-url",
        "https://example.invalid/v1",
        "--provider=fake",
        "--concurrency",
        "20",
        "--provision",
    ]


def test_eval_throughput_unknown_provider_exits_2_with_candidates(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = eval_throughput.main(["--provider", "unknown"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "Unknown provider 'unknown'" in err
    assert "runpod" in err


def test_eval_throughput_provider_abbreviation_mismatch_exits_2(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = eval_throughput.main(
        ["--provid", "nonexistent", "--base-url", "https://example.invalid/v1"]
    )
    assert rc == 2
    err = capsys.readouterr().err
    assert "does not match" in err
    assert "runpod" in err


def test_cli_bench_rejects_unknown_global_option_before_subcommand(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--bogus-flag", "bench", "--help"])
    assert exc_info.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


@pytest.mark.parametrize("provider_args", [["--provider="], ["--provider", ""]])
def test_eval_throughput_empty_provider_exits_2(
    provider_args: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    rc = eval_throughput.main(provider_args)
    assert rc == 2
    err = capsys.readouterr().err
    assert "Unknown provider ''" in err
    assert "runpod" in err


@pytest.mark.parametrize("provider_args", [["--provider="], ["--provider", ""]])
def test_cli_bench_empty_provider_exits_2(
    provider_args: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    rc = cli.main(["bench", *provider_args])
    assert rc == 2
    err = capsys.readouterr().err
    assert "Unknown provider ''" in err
    assert "runpod" in err


def test_eval_throughput_provision_resolves_registered_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: dict[str, list[object]] = {
        "created": [],
        "managed": [],
        "exited": [],
    }

    class FakeBenchProvider(ComputeProvider):
        name = "fake-bench"

        @classmethod
        def add_cli_arguments(cls, parser, subcommand: str) -> None:
            parser.add_argument("--fake-bench-option", default=None)

        @classmethod
        def from_cli_args(cls, args, **common):
            calls["created"].append({"args": args, "common": dict(common)})
            return cls()

        def provision(self, gpu_type, model_config, volume_id=None):
            raise AssertionError("managed_instance must be used")

        def wait_until_ready(self, instance_id: str, timeout: int = 180) -> str:
            return "https://fake-bench.invalid"

        def get_cost_estimate(self, instance_id: str) -> float:
            return 0.0

        def terminate(self, instance_id: str) -> None:
            calls["exited"].append(instance_id)

        @contextmanager
        def managed_instance(
            self,
            gpu_type: str,
            model_config: str,
            volume_id: str | None = None,
            timeout: int = 180,
            vllm_overrides=None,
        ):
            calls["managed"].append(
                {
                    "gpu_type": gpu_type,
                    "model_config": model_config,
                    "volume_id": volume_id,
                    "timeout": timeout,
                }
            )
            try:
                yield InstanceInfo(
                    instance_id="pod_fake_bench",
                    endpoint_url="https://fake-bench.invalid",
                    provider="fake-bench",
                    gpu_type=gpu_type,
                    model_config=model_config,
                    hourly_cost_usd=1.0,
                    api_key="fake-key",
                    status=InstanceStatus.READY,
                )
            finally:
                self.terminate("pod_fake_bench")

    async def _fake_run_benchmark(**kwargs):
        return BenchmarkReport(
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
    register_provider("fake-bench", FakeBenchProvider)
    try:
        rc = eval_throughput.main(
            [
                "--provision",
                "--provider",
                "fake-bench",
                "--config",
                "qwen3.8-27b",
                "--concurrency",
                "2",
                "--num-requests",
                "2",
                "--fake-bench-option",
                "xyz",
            ]
        )
    finally:
        unregister_provider("fake-bench")

    assert rc == 0
    assert len(calls["created"]) == 1
    created = calls["created"][0]
    assert created["common"] == {"max_runtime_seconds": 1800}
    assert created["args"].fake_bench_option == "xyz"
    assert calls["managed"] == [
        {
            "gpu_type": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            "model_config": "qwen3.8-27b",
            "volume_id": None,
            "timeout": 240,
        }
    ]
    assert calls["exited"] == ["pod_fake_bench"]


def test_prefix_tokens_and_sweep_helpers() -> None:
    prefix = build_shared_prefix(28000)
    # ~4.2 chars/token heuristic -> >= 110k chars for ~28k tokens
    assert len(prefix) >= 110_000
    msgs = build_task_messages(5, shared_prefix=prefix, suffix_tokens=1500)
    assert msgs[0]["content"] == prefix
    assert len(msgs[1]["content"]) >= 6_000
    assert parse_sweep_levels("20,30,40,50,60") == [20, 30, 40, 50, 60]
    with pytest.raises(ValueError):
        parse_sweep_levels("0,-5")
