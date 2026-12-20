"""Unit tests for commandinfer.benchmarks.eval_throughput and the CLI bench dispatch."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from commandinfer import cli
from commandinfer.benchmarks.eval_throughput import (
    build_shared_prefix,
    build_task_messages,
    compute_apc_metrics,
    format_report,
    parse_prometheus_metrics,
    parse_sweep_levels,
    run_benchmark,
)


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
