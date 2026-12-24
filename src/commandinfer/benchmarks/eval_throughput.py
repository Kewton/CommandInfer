#!/usr/bin/env python3
"""20-way concurrency throughput, APC hit rate, and cost-per-task benchmark.

Measures CommandInfer's primary KPIs against an OpenAI-compatible vLLM server:
  - Aggregate batch throughput (completion tok/s and total tok/s)
  - Automatic Prefix Caching (APC) hit rate from Prometheus ``/metrics``
  - Per-request latency (p50 / p95 / max)
  - Estimated cost per batch and cost per completed task (USD)
  - Optional cold-start latency when run in ``--provision`` mode

Supports two modes:
  1. Existing endpoint:
     python -m commandinfer.benchmarks.eval_throughput \\
       --base-url https://<pod>-8000.proxy.runpod.net/v1 \\
       --api-key <VLLM_API_KEY> --model qwen3.8-27b --concurrency 20
  2. Managed on-demand RunPod (provisions, benchmarks, and guarantees Terminate):
     python -m commandinfer.benchmarks.eval_throughput \\
       --provision --config qwen3.8-27b --volume-id tg8ssv0gya --concurrency 20
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import statistics
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

from commandinfer.providers.base import (
    ComputeProvider,
    ProviderConfigError,
    ProviderError,
    PythonInstanceBinding,
    PythonInvalidInstanceIdError,
    _PythonOwnValidationError,
    PythonProviderStopError,
    PythonProviderValidationError,
    has_custom_hourly_rate,
    load_model_config,
    python_error_text,
    python_hourly_rate_number,
    restore_working_directory,
    validate_inference_key_value,
)
from commandinfer.providers.loader import (
    PythonProviderRef,
    check_python_instance_capabilities,
    check_python_provider_instance,
    collect_python_secret_env_names,
    load_python_provider,
    python_class_capabilities,
    python_code_guard,
    python_file_identity,
    reset_loaded_python_providers,
)
from commandinfer.providers.registry import (
    DEFAULT_PROVIDER_NAME,
    UnknownProviderError,
)

# Repeating reference paragraph (~50 tokens per repetition for Qwen/BPE tokenizers)
_PREFIX_UNIT = (
    "Reference specification block: All OpenAI-compatible requests MUST target "
    "/v1/chat/completions with fixed prefix ordering and variable error diffs appended at "
    "the suffix so Automatic Prefix Caching retains KV blocks across self-repair turns. "
    "Keep functions pure, typed, and deterministic under pytest verification.\n"
)

_SUFFIX_UNIT = (
    "Diff context line: verify edge cases for empty sequences, negative floats, NaN/Inf "
    "guards, and deterministic error messages in unit test assertions.\n"
)

# Default ~750-token shared immutable prefix
DEFAULT_SHARED_SYSTEM_PREFIX = (
    "You are CommandAgent, an autonomous software engineering agent operating inside a "
    "deterministic verification harness. Follow these immutable repository rules:\n"
    "1. Produce concise, correct Python 3.12 code with full type annotations.\n"
    "2. Never invent APIs or skip error handling; prefer explicit exceptions.\n"
    "3. Keep functions pure and testable; avoid global mutable state.\n"
    "4. Available tools: read_file(path), edit_file(path, target, replacement), "
    "run_pytest(target), git_diff().\n"
    "5. Repository layout: providers/ (ComputeProvider adapters), runtime/ (vLLM container), "
    "configs/ (YAML model specs), benchmarks/ (throughput & APC eval), tests/ (pytest suite).\n"
    + (_PREFIX_UNIT * 12)
)


def build_shared_prefix(target_tokens: int | None) -> str:
    """Build a deterministic shared system prefix of approximately ``target_tokens`` tokens.

    Uses ~4 characters per token as a fast tokenizer-free heuristic (calibrated for
    English technical text on Qwen BPE tokenizers).
    """
    if target_tokens is None or target_tokens <= 0:
        return DEFAULT_SHARED_SYSTEM_PREFIX

    header = (
        "You are CommandAgent, an autonomous software engineering agent operating inside a "
        "deterministic verification harness. The following immutable repository specification "
        "is shared across all concurrent tasks:\n"
    )
    target_chars = max(len(header), int(target_tokens * 4.2))
    chunks: list[str] = [header]
    current_len = len(header)
    section = 1
    while current_len < target_chars:
        block = f"[Spec Section {section:04d}] {_PREFIX_UNIT}"
        chunks.append(block)
        current_len += len(block)
        section += 1
    return "".join(chunks)


def build_task_messages(
    task_index: int,
    shared_prefix: str = DEFAULT_SHARED_SYSTEM_PREFIX,
    suffix_tokens: int = 0,
) -> list[dict[str, str]]:
    """Build an OpenAI-compatible chat payload with fixed prefix and variable suffix."""
    user_parts = [
        f"Task #{task_index:03d}: Write a short Python function `compute_metric_{task_index}` "
        f"that validates non-negative float inputs and returns their harmonic mean. "
        f"Include a concise docstring and type annotations.\n"
    ]
    if suffix_tokens > 0:
        target_chars = int(suffix_tokens * 4.2)
        current_len = len(user_parts[0])
        line_no = 1
        while current_len < target_chars:
            line = f"[Task {task_index:03d} / Case {line_no:04d}] {_SUFFIX_UNIT}"
            user_parts.append(line)
            current_len += len(line)
            line_no += 1

    return [
        {"role": "system", "content": shared_prefix},
        {"role": "user", "content": "".join(user_parts)},
    ]


_METRIC_LINE_RE = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+(?P<value>[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)$"
)


@dataclass
class RequestResult:
    request_id: int
    ok: bool
    latency_s: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str | None = None


@dataclass
class BenchmarkReport:
    model: str
    base_url: str
    concurrency: int
    num_requests: int
    succeeded: int
    failed: int
    wall_time_s: float
    cold_start_s: float | None
    total_prompt_tokens: int
    total_completion_tokens: int
    completion_tps: float
    total_tps: float
    latency_p50_s: float
    latency_p95_s: float
    latency_max_s: float
    apc_hit_rate: float | None
    apc_cache_hit_tokens: float | None
    hourly_rate_usd: float | None
    batch_cost_usd: float | None
    cost_per_completed_task_usd: float | None


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Sum numeric Prometheus counter/gauge values by metric name."""
    totals: dict[str, float] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _METRIC_LINE_RE.match(line)
        if not match:
            continue
        name = match.group("name")
        value = float(match.group("value"))
        totals[name] = totals.get(name, 0.0) + value
    return totals


def compute_apc_metrics(
    before: dict[str, float] | None,
    after: dict[str, float] | None,
) -> tuple[float | None, float | None]:
    """Compute (apc_hit_rate, delta_hit_tokens) from before/after Prometheus snapshots.

    Supports both vLLM v0.8+ ``vllm:prefix_cache_hits_total`` /
    ``vllm:prefix_cache_queries_total`` and legacy ``vllm:cache_hit_tokens_total`` /
    ``vllm:gpu_prefix_cache_hit_rate``.
    """
    if not after:
        return None, None
    before = before or {}

    for hit_key, query_key in (
        ("vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total"),
        ("vllm:gpu_prefix_cache_hits_total", "vllm:gpu_prefix_cache_queries_total"),
        ("vllm:cache_hit_tokens_total", "vllm:prompt_tokens_total"),
    ):
        if hit_key in after:
            delta_hits = max(0.0, after[hit_key] - before.get(hit_key, 0.0))
            if query_key in after:
                delta_queries = max(0.0, after[query_key] - before.get(query_key, 0.0))
                rate = (delta_hits / delta_queries) if delta_queries > 0 else 0.0
                return round(rate, 4), delta_hits
            return None, delta_hits

    for gauge_key in ("vllm:gpu_prefix_cache_hit_rate", "vllm:prefix_cache_hit_rate"):
        if gauge_key in after:
            return round(after[gauge_key], 4), None

    return None, None


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def _derive_metrics_url(base_url: str) -> str:
    stripped = base_url.rstrip("/")
    if stripped.endswith("/v1"):
        stripped = stripped[:-3]
    return f"{stripped}/metrics"


async def _fetch_metrics(
    client: httpx.AsyncClient,
    metrics_url: str,
    headers: dict[str, str],
) -> dict[str, float] | None:
    try:
        resp = await client.get(metrics_url, headers=headers, timeout=10.0)
        if resp.status_code == 200:
            return parse_prometheus_metrics(resp.text)
    except httpx.HTTPError:
        return None
    return None


async def _send_single_request(
    client: httpx.AsyncClient,
    *,
    chat_url: str,
    headers: dict[str, str],
    model: str,
    task_index: int,
    max_tokens: int,
    temperature: float,
    shared_prefix: str,
    suffix_tokens: int,
    ignore_eos: bool,
    semaphore: asyncio.Semaphore,
) -> RequestResult:
    payload: dict[str, Any] = {
        "model": model,
        "messages": build_task_messages(
            task_index,
            shared_prefix=shared_prefix,
            suffix_tokens=suffix_tokens,
        ),
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if ignore_eos:
        payload["ignore_eos"] = True
    async with semaphore:
        t0 = time.monotonic()
        try:
            resp = await client.post(chat_url, json=payload, headers=headers)
            latency = time.monotonic() - t0
            if resp.status_code != 200:
                return RequestResult(
                    request_id=task_index,
                    ok=False,
                    latency_s=latency,
                    error=f"HTTP {resp.status_code}: {resp.text[:200]}",
                )
            data = resp.json()
            usage = data.get("usage") or {}
            return RequestResult(
                request_id=task_index,
                ok=True,
                latency_s=latency,
                prompt_tokens=int(usage.get("prompt_tokens", 0)),
                completion_tokens=int(usage.get("completion_tokens", 0)),
            )
        except Exception as exc:
            return RequestResult(
                request_id=task_index,
                ok=False,
                latency_s=time.monotonic() - t0,
                error=str(exc),
            )


async def run_benchmark(
    *,
    base_url: str,
    model: str,
    api_key: str | None = None,
    concurrency: int = 20,
    num_requests: int = 20,
    max_tokens: int = 256,
    temperature: float = 0.2,
    warmup: bool = True,
    hourly_rate_usd: float | None = 1.09,
    cold_start_s: float | None = None,
    shared_prefix: str | None = None,
    prefix_tokens: int | None = None,
    suffix_tokens: int = 0,
    ignore_eos: bool = False,
    request_timeout_s: float = 300.0,
    http_client: httpx.AsyncClient | None = None,
    trust_env: bool = True,
    follow_redirects: bool = False,
) -> BenchmarkReport:
    """Run a concurrent OpenAI-compatible chat benchmark and compute KPIs."""
    resolved_prefix = (
        shared_prefix if shared_prefix is not None else build_shared_prefix(prefix_tokens)
    )
    chat_url = f"{base_url.rstrip('/')}/chat/completions"
    metrics_url = _derive_metrics_url(base_url)
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(
        timeout=request_timeout_s,
        trust_env=trust_env,
        follow_redirects=follow_redirects,
    )

    try:
        if warmup:
            warmup_sem = asyncio.Semaphore(1)
            await _send_single_request(
                client,
                chat_url=chat_url,
                headers=headers,
                model=model,
                task_index=0,
                max_tokens=32,
                temperature=temperature,
                shared_prefix=resolved_prefix,
                suffix_tokens=min(suffix_tokens, 64),
                ignore_eos=False,
                semaphore=warmup_sem,
            )

        metrics_before = await _fetch_metrics(client, metrics_url, headers)

        semaphore = asyncio.Semaphore(max(1, concurrency))
        t_start = time.monotonic()
        results = await asyncio.gather(
            *(
                _send_single_request(
                    client,
                    chat_url=chat_url,
                    headers=headers,
                    model=model,
                    task_index=i + 1,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    shared_prefix=resolved_prefix,
                    suffix_tokens=suffix_tokens,
                    ignore_eos=ignore_eos,
                    semaphore=semaphore,
                )
                for i in range(num_requests)
            )
        )
        wall_time = max(1e-6, time.monotonic() - t_start)

        metrics_after = await _fetch_metrics(client, metrics_url, headers)
    finally:
        if owns_client:
            await client.aclose()

    ok_results = [r for r in results if r.ok]
    failed = len(results) - len(ok_results)
    latencies = [r.latency_s for r in ok_results]
    total_prompt = sum(r.prompt_tokens for r in ok_results)
    total_completion = sum(r.completion_tokens for r in ok_results)

    apc_rate, apc_hit_tokens = compute_apc_metrics(metrics_before, metrics_after)
    if hourly_rate_usd is None:
        batch_cost: float | None = None
        cost_per_task: float | None = None
    else:
        batch_cost = (wall_time / 3600.0) * hourly_rate_usd
        cost_per_task = (batch_cost / len(ok_results)) if ok_results else None

    return BenchmarkReport(
        model=model,
        base_url=base_url,
        concurrency=concurrency,
        num_requests=num_requests,
        succeeded=len(ok_results),
        failed=failed,
        wall_time_s=round(wall_time, 3),
        cold_start_s=round(cold_start_s, 3) if cold_start_s is not None else None,
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_completion,
        completion_tps=round(total_completion / wall_time, 2),
        total_tps=round((total_prompt + total_completion) / wall_time, 2),
        latency_p50_s=round(statistics.median(latencies), 3) if latencies else 0.0,
        latency_p95_s=round(_percentile(latencies, 95.0), 3),
        latency_max_s=round(max(latencies), 3) if latencies else 0.0,
        apc_hit_rate=apc_rate,
        apc_cache_hit_tokens=apc_hit_tokens,
        hourly_rate_usd=hourly_rate_usd,
        batch_cost_usd=round(batch_cost, 6) if batch_cost is not None else None,
        cost_per_completed_task_usd=round(cost_per_task, 6) if cost_per_task is not None else None,
    )


def format_report(report: BenchmarkReport) -> str:
    """Format a BenchmarkReport as a readable CLI summary."""
    apc_str = f"{report.apc_hit_rate * 100:.1f}%" if report.apc_hit_rate is not None else "n/a"
    rate_unknown = report.hourly_rate_usd is None or report.batch_cost_usd is None
    if rate_unknown:
        cost_task_str = "unknown"
        batch_cost_line = "Batch Cost (@unknown/hr): unknown"
    else:
        cost_task_str = (
            f"${report.cost_per_completed_task_usd:.6f}"
            if report.cost_per_completed_task_usd is not None
            else "n/a"
        )
        batch_cost_line = (
            f"Batch Cost (@${report.hourly_rate_usd:.2f}/hr): ${report.batch_cost_usd:.6f}"
        )
    lines = [
        "=== CommandInfer Benchmark Report ===",
        f"Model                    : {report.model}",
        f"Endpoint                 : {report.base_url}",
        f"Concurrency / Requests   : {report.concurrency} / {report.num_requests} "
        f"(ok={report.succeeded}, failed={report.failed})",
        f"Wall Time                : {report.wall_time_s:.2f}s",
    ]
    if report.cold_start_s is not None:
        lines.append(f"Cold Start Time          : {report.cold_start_s:.2f}s")
    lines.extend(
        [
            f"Prompt / Completion Tok  : {report.total_prompt_tokens} / {report.total_completion_tokens}",
            f"Aggregate Output TPS     : {report.completion_tps:.2f} tok/s",
            f"Aggregate Total TPS      : {report.total_tps:.2f} tok/s",
            f"Latency (p50 / p95 / max): {report.latency_p50_s:.2f}s / {report.latency_p95_s:.2f}s / {report.latency_max_s:.2f}s",
            f"APC Hit Rate             : {apc_str}",
            batch_cost_line,
            f"Cost per Completed Task  : {cost_task_str}",
        ]
    )
    return "\n".join(lines)


def format_sweep_table(reports: Sequence[BenchmarkReport]) -> str:
    """Format multiple concurrency sweep BenchmarkReports as a Markdown table."""
    lines = [
        "| Concurrency | OK/Req | Wall (s) | Avg Prompt Tok | Out TPS | Total TPS | p50 / p95 / max (s) | APC Hit | Batch Cost | Cost / Task |",
        "| ---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |",
    ]
    for r in reports:
        avg_prompt = int(r.total_prompt_tokens / r.succeeded) if r.succeeded else 0
        apc = f"{r.apc_hit_rate * 100:.1f}%" if r.apc_hit_rate is not None else "n/a"
        rate_unknown = r.hourly_rate_usd is None or r.batch_cost_usd is None
        if rate_unknown:
            batch_cost_str = "unknown"
            cpt = "unknown"
        else:
            batch_cost_str = f"${r.batch_cost_usd:.6f}"
            cpt = (
                f"${r.cost_per_completed_task_usd:.6f}"
                if r.cost_per_completed_task_usd is not None
                else "n/a"
            )
        lines.append(
            f"| {r.concurrency} | {r.succeeded}/{r.num_requests} | {r.wall_time_s:.2f} | "
            f"{avg_prompt} | {r.completion_tps:.1f} | {r.total_tps:.1f} | "
            f"{r.latency_p50_s:.2f} / {r.latency_p95_s:.2f} / {r.latency_max_s:.2f} | "
            f"{apc} | {batch_cost_str} | {cpt} |"
        )
    return "\n".join(lines)


def parse_sweep_levels(sweep_str: str) -> list[int]:
    """Parse a comma-separated list of concurrency levels (e.g. '20,30,40,50,60')."""
    levels = [int(part.strip()) for part in sweep_str.split(",") if part.strip()]
    if not levels or any(n <= 0 for n in levels):
        raise ValueError(f"Invalid --sweep specification: {sweep_str!r}")
    return levels


def _resolve_provider(provider_name: str) -> tuple[str, Any]:
    from commandinfer.providers.registry import resolve_provider

    return resolve_provider(provider_name)


def _scan_provider_argument(argv: Sequence[str]) -> tuple[str | None, str | None]:
    values: list[str] = []
    index = 0
    while index < len(argv):
        token = argv[index]
        if token == "--":
            break
        if token == "--provider":
            if index + 1 >= len(argv) or argv[index + 1] == "--" or argv[index + 1].startswith("-"):
                return None, "argument --provider: expected one argument"
            values.append(argv[index + 1])
            index += 2
            continue
        if token.startswith("--provider="):
            values.append(token.split("=", 1)[1])
            index += 1
            continue
        index += 1
    if len(values) > 1:
        return None, "--provider must be specified at most once"
    return (values[0] if values else None), None


_UNSET = object()


def _python_secret_env_names_checked(
    provider: Any,
    provider_cls: Any,
    *,
    seen: dict[str, None] | None,
) -> tuple[str, ...]:
    # The instance keeps the class's billing, managed_lifecycle and secret_env (checked
    # before and after secret_env_names()); every name declared so far is returned.
    return collect_python_secret_env_names(provider, provider_cls, seen)


def _python_check_capabilities(provider: Any, provider_cls: Any) -> None:
    with restore_working_directory():
        check_python_instance_capabilities(provider, provider_cls)


def _python_hourly_cost_value(instance: Any) -> float | None:
    """Hourly rate after readiness, read from the instance's actual attributes."""
    metadata = instance.metadata
    if isinstance(metadata, Mapping) and metadata.get("hourly_rate_known") is False:
        return None
    return python_hourly_rate_number(instance.hourly_cost_usd)


def _python_validate_ready(
    provider: Any,
    provider_cls: Any,
    instance: Any,
    *,
    seen: dict[str, None],
) -> dict[str, Any]:
    names = _python_secret_env_names_checked(provider, provider_cls, seen=seen)
    snapshot: dict[str, Any] = {
        "api_key": instance.api_key,
        "secret_env_names": names,
        "endpoint_url": instance.endpoint_url,
        "openai_base_url": instance.openai_base_url,
        "hourly_cost_usd": _python_hourly_cost_value(instance),
    }
    try:
        validate_inference_key_value(snapshot["api_key"])
    except ProviderConfigError as exc:
        raise _PythonOwnValidationError(str(exc)) from None
    # Checked last: reading the instance may run user code.
    _python_check_capabilities(provider, provider_cls)
    return snapshot


def _python_manual_guidance(instance_id: str, provider_key: str | None) -> str:
    del provider_key
    return (
        f"Manually delete instance {instance_id} in your cloud provider and check there that "
        "it is gone; bench --provision does not save a tracked record."
    )


def _python_creation_error(exc: BaseException) -> int:
    if isinstance(exc, ProviderConfigError):
        message = str(exc)
        if len(message) > 200:
            message = message[:200]
        print(f"[bench] ERROR: {message}", file=sys.stderr)
    else:
        print(
            f"[bench] ERROR: Python provider could not be created ({type(exc).__name__}).",
            file=sys.stderr,
        )
    return 2


def _python_failure(trace: Mapping[str, Any], exc: BaseException) -> int:
    # An invalid ID is reported as such only when no ID was confirmed at provisioning;
    # otherwise the unconfirmed-stop guidance below (ID and manual deletion) wins.
    if isinstance(exc, PythonInvalidInstanceIdError) and not trace.get("instance_id"):
        print(
            "[bench] ERROR: Python provider returned an invalid instance_id from provision(); "
            "the instance cannot be identified, so nothing was terminated.",
            file=sys.stderr,
        )
        if trace.get("managed"):
            print(
                "[bench] ERROR: termination could not be confirmed. Check your cloud provider "
                "manually for an instance this provider may have created and delete it there.",
                file=sys.stderr,
            )
        # An interrupt held while the working directory was restored after provision()
        # is raised once the invalid ID has been reported.
        deferred_interrupt = getattr(exc, "deferred_interrupt", None)
        if isinstance(deferred_interrupt, BaseException):
            raise deferred_interrupt
        return 1
    instance_id = trace.get("instance_id")
    if instance_id and trace.get("managed") and not trace.get("confirmed"):
        # The exception here normally comes from the provider's terminate(): type only.
        print(
            f"[bench] ERROR: Python provider failed ({type(exc).__name__}).",
            file=sys.stderr,
        )
        print(
            f"[bench] ERROR: termination of instance {instance_id} could not be confirmed.",
            file=sys.stderr,
        )
        print(
            f"[bench] ERROR: {_python_manual_guidance(str(instance_id), trace.get('provider_key'))}",
            file=sys.stderr,
        )
        return 1
    if isinstance(exc, PythonProviderValidationError):
        # CommandInfer's own check messages only; a provider's own text is never shown.
        print(f"[bench] ERROR: {python_error_text(exc)}", file=sys.stderr)
        return 2
    if isinstance(exc, ProviderConfigError):
        print(
            f"[bench] ERROR: Python provider failed ({type(exc).__name__}).",
            file=sys.stderr,
        )
        return 2
    if isinstance(exc, PythonProviderStopError):
        print(f"[bench] ERROR: {python_error_text(exc)}", file=sys.stderr)
    else:
        print(
            f"[bench] ERROR: Python provider failed ({type(exc).__name__}).",
            file=sys.stderr,
        )
    return 1


def build_parser(
    provider_name: str = DEFAULT_PROVIDER_NAME,
    *,
    provider_default: Any = _UNSET,
) -> argparse.ArgumentParser:
    provider_key, provider_cls = _resolve_provider(provider_name)
    default_provider_value = provider_key if provider_default is _UNSET else provider_default
    parser = argparse.ArgumentParser(
        description="Run a 20-way concurrency throughput & APC benchmark against vLLM."
    )
    parser.add_argument(
        "--provider",
        default=default_provider_value,
        help="Compute provider name for --provision (default: runpod).",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Existing OpenAI-compatible base URL (e.g. https://<pod>-8000.proxy.runpod.net/v1).",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("VLLM_API_KEY"),
        help="Bearer API key for /v1/chat/completions (or set VLLM_API_KEY).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Served model name (default: model.served_model_name from --config).",
    )
    parser.add_argument(
        "--provision",
        action="store_true",
        help="Provision a temporary RunPod GPU pod, benchmark it, and terminate on exit.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Model config name or YAML path (default: provider default; runpod: qwen3.8-27b).",
    )
    parser.add_argument(
        "--gpu",
        default=None,
        help="GPU type override for --provision (default: config hardware.recommended_gpu).",
    )
    adder = (
        None
        if isinstance(provider_cls, PythonProviderRef)
        else getattr(provider_cls, "add_cli_arguments", None)
    )
    if callable(adder):
        adder(parser, "bench")
    parser.add_argument(
        "--concurrency",
        type=int,
        default=20,
        help="Number of concurrent requests (default: 20).",
    )
    parser.add_argument(
        "--num-requests",
        type=int,
        default=20,
        help="Total requests to send in the batch (default: 20).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Max completion tokens per request (default: 256).",
    )
    parser.add_argument(
        "--prefix-tokens",
        type=int,
        default=None,
        help="Approximate token length of the shared immutable system prefix (e.g. 28000 for 30k APC tests).",
    )
    parser.add_argument(
        "--suffix-tokens",
        type=int,
        default=0,
        help="Approximate token length of the per-request variable user suffix (e.g. 1500).",
    )
    parser.add_argument(
        "--sweep",
        default=None,
        help="Comma-separated concurrency levels to sweep sequentially (e.g. '20,30,40,50,60').",
    )
    parser.add_argument(
        "--ignore-eos",
        action="store_true",
        help="Send ignore_eos=true (vLLM extension) to force exact --max-tokens output length.",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=300.0,
        help="Per-request HTTP timeout in seconds (default: 300.0; increase for 7k+ output sweeps).",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Skip the single warmup request that primes the KV prefix cache.",
    )
    parser.add_argument(
        "--hourly-rate",
        type=float,
        default=1.09,
        help="Hourly GPU rate in USD for cost calculation in --base-url mode (default: 1.09).",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional path to write the benchmark report as JSON.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    argv_list = list(sys.argv[1:] if argv is None else argv)
    from commandinfer.providers.registry import reset_definition_warnings

    reset_definition_warnings()
    reset_loaded_python_providers()
    explicit_provider, provider_error = _scan_provider_argument(argv_list)
    if provider_error is not None:
        print(f"[bench] ERROR: {provider_error}", file=sys.stderr)
        return 2
    requested_provider = (
        explicit_provider if explicit_provider is not None else DEFAULT_PROVIDER_NAME
    )
    try:
        provider_key, provider_entry = _resolve_provider(requested_provider)
    except (UnknownProviderError, ValueError) as exc:
        print(f"[bench] ERROR: {exc}", file=sys.stderr)
        return 2

    parser = build_parser(provider_key, provider_default=None)
    args = parser.parse_args(argv_list)
    if args.provider is None:
        if explicit_provider is not None:
            print(
                "[bench] ERROR: --provider could not be resolved consistently.",
                file=sys.stderr,
            )
            return 2
        resolved_provider = provider_key
    else:
        raw_provider = args.provider.strip()
        try:
            parsed_key, _parsed_cls = _resolve_provider(raw_provider)
        except (UnknownProviderError, ValueError):
            print(
                f"[bench] ERROR: --provider {args.provider!r} does not match "
                f"the pre-resolved provider {provider_key!r}.",
                file=sys.stderr,
            )
            return 2
        if parsed_key != provider_key:
            print(
                f"[bench] ERROR: --provider {args.provider!r} does not match "
                f"the pre-resolved provider {provider_key!r}.",
                file=sys.stderr,
            )
            return 2
        resolved_provider = provider_key
    args.provider = resolved_provider

    is_python_provider = isinstance(provider_entry, PythonProviderRef)
    is_command_provider = getattr(provider_entry, "provider_kind", None) == "command"
    is_user_defined = is_python_provider or is_command_provider
    provider_cls: Any = None if is_python_provider else provider_entry
    provider_identity = python_file_identity(provider_entry.path) if is_python_provider else None

    def _ensure_provider_class() -> int | None:
        nonlocal provider_cls
        if provider_cls is not None:
            return None
        if (
            provider_identity is None
            or python_file_identity(provider_entry.path) != provider_identity
        ):
            print(
                f"[bench] ERROR: Python provider {provider_entry.record_key} changed after "
                "approval; refusing to load.",
                file=sys.stderr,
            )
            return 2
        try:
            provider_cls = load_python_provider(
                provider_entry,
                expected_identity=provider_identity,
            )
        except ProviderConfigError as exc:
            print(f"[bench] ERROR: {exc}", file=sys.stderr)
            return 2
        return None

    if not is_python_provider:
        validator = getattr(provider_cls, "validate_cli_args", None)
        if callable(validator):
            try:
                validator(args, "bench")
            except ValueError as exc:
                print(f"[bench] ERROR: {exc}", file=sys.stderr)
                return 2

    is_endpoint = provider_key == "endpoint"
    config_ref: str | None = None
    endpoint_settings = None
    if is_endpoint:
        from commandinfer.providers.endpoint import resolve_endpoint_settings

        try:
            endpoint_settings = resolve_endpoint_settings(args)
        except ValueError as exc:
            print(f"[bench] ERROR: {exc}", file=sys.stderr)
            return 2
        model_name = endpoint_settings.served_model_name
        cfg: dict[str, Any] = endpoint_settings.config
    else:
        if args.config is None:
            if is_python_provider and not args.provision:
                config_ref = "qwen3.8-27b"
            elif is_python_provider:
                load_error = _ensure_provider_class()
                if load_error is not None:
                    return load_error
                missing_default = object()
                try:
                    with python_code_guard(provider_cls):
                        raw_default = getattr(provider_cls, "default_model_config", missing_default)
                        if raw_default is not missing_default and raw_default is not None:
                            default_text = str(raw_default)
                except (KeyboardInterrupt, SystemExit):
                    raise
                except Exception as exc:
                    print(
                        "[bench] ERROR: Python provider default_model_config could not be read "
                        f"({type(exc).__name__}).",
                        file=sys.stderr,
                    )
                    return 2
                if raw_default is missing_default:
                    config_ref = "qwen3.8-27b"
                elif raw_default is None or not default_text.strip():
                    print(
                        "[bench] ERROR: No model config is available; pass --config.",
                        file=sys.stderr,
                    )
                    return 2
                else:
                    config_ref = default_text
            else:
                config_ref = str(
                    getattr(provider_cls, "default_model_config", None) or "qwen3.8-27b"
                )
        else:
            config_ref = args.config
        try:
            cfg = load_model_config(config_ref)
        except (FileNotFoundError, ValueError) as exc:
            print(f"[bench] ERROR: {exc}", file=sys.stderr)
            return 2
        model_name = args.model or str(
            cfg.get("model", {}).get("served_model_name") or cfg["model"]["id"]
        )

    if not is_endpoint and args.provision:
        if is_python_provider:
            load_error = _ensure_provider_class()
            if load_error is not None:
                return load_error
        hardware_cfg = cfg.get("hardware") if isinstance(cfg, Mapping) else None
        hardware_map = hardware_cfg if isinstance(hardware_cfg, Mapping) else {}
        gpu_candidate = args.gpu or str(hardware_map.get("recommended_gpu", "NVIDIA L40S"))
        candidates = [gpu_candidate]
        raw_fallbacks = hardware_map.get("fallback_gpus")
        if isinstance(raw_fallbacks, (list, tuple)):
            for fallback in raw_fallbacks:
                text = str(fallback)
                if text not in candidates:
                    candidates.append(text)
        checked_class = python_class_capabilities(provider_cls) if is_python_provider else None
        if checked_class is not None:
            # A Python provider: billing as its class check accepted it.
            billing = checked_class.billing is not False
        else:
            capabilities = getattr(provider_cls, "capabilities", None)
            billing = not (
                capabilities is not None and getattr(capabilities, "billing", True) is False
            )
        hourly_rate_fn = getattr(provider_cls, "hourly_rate", None)
        if (
            not is_command_provider
            and billing
            and callable(hourly_rate_fn)
            and has_custom_hourly_rate(provider_cls)
        ):
            for candidate in candidates:
                try:
                    with python_code_guard(provider_cls):
                        raw_rate = hourly_rate_fn(candidate, cloud_type="SECURE")
                    rate = float(raw_rate)
                except (KeyboardInterrupt, SystemExit):
                    raise
                except Exception as exc:
                    if is_python_provider:
                        print(
                            f"[bench] ERROR: Python provider hourly_rate() failed "
                            f"({type(exc).__name__}).",
                            file=sys.stderr,
                        )
                    else:
                        print(f"[bench] ERROR: {exc}", file=sys.stderr)
                    return 2
                if rate <= 0:
                    print(
                        f"[bench] WARNING: hourly rate for GPU {candidate!r} is unknown; "
                        "add it to rates.yaml. Will use the provider-reported rate if available.",
                        file=sys.stderr,
                    )

    shared_prefix = build_shared_prefix(args.prefix_tokens)
    sweep_levels = parse_sweep_levels(args.sweep) if args.sweep else None

    async def _execute(
        base_url: str,
        api_key: str | None,
        hourly_rate: float | None,
        cold_start_s: float | None,
        *,
        http_options: dict[str, Any] | None = None,
    ) -> list[BenchmarkReport]:
        run_kwargs = dict(http_options or {})
        if sweep_levels:
            reports: list[BenchmarkReport] = []
            for idx, level in enumerate(sweep_levels):
                rep = await run_benchmark(
                    base_url=base_url,
                    model=model_name,
                    api_key=api_key,
                    concurrency=level,
                    num_requests=level,
                    max_tokens=args.max_tokens,
                    warmup=(idx == 0 and not args.no_warmup),
                    hourly_rate_usd=hourly_rate,
                    cold_start_s=cold_start_s if idx == 0 else None,
                    shared_prefix=shared_prefix,
                    suffix_tokens=args.suffix_tokens,
                    ignore_eos=args.ignore_eos,
                    request_timeout_s=args.request_timeout,
                    **run_kwargs,
                )
                reports.append(rep)
                print(
                    f"[sweep] concurrency={level} ok={rep.succeeded}/{rep.num_requests} "
                    f"wall={rep.wall_time_s:.2f}s out_tps={rep.completion_tps:.1f} "
                    f"apc={rep.apc_hit_rate}",
                    file=sys.stderr,
                    flush=True,
                )
            return reports
        return [
            await run_benchmark(
                base_url=base_url,
                model=model_name,
                api_key=api_key,
                concurrency=args.concurrency,
                num_requests=args.num_requests,
                max_tokens=args.max_tokens,
                warmup=not args.no_warmup,
                hourly_rate_usd=hourly_rate,
                cold_start_s=cold_start_s,
                shared_prefix=shared_prefix,
                suffix_tokens=args.suffix_tokens,
                ignore_eos=args.ignore_eos,
                request_timeout_s=args.request_timeout,
                **run_kwargs,
            )
        ]

    if is_endpoint:
        assert endpoint_settings is not None
        from_cli_args = getattr(provider_cls, "from_cli_args", None)
        endpoint_http_options = {
            "trust_env": not endpoint_settings.endpoint.is_local,
            "follow_redirects": False,
        }
        entered = False
        try:
            if callable(from_cli_args):
                provider = from_cli_args(args, max_runtime_seconds=1800)
            elif callable(provider_cls):
                provider = provider_cls(max_runtime_seconds=1800)
            else:
                print("[bench] ERROR: Provider cannot be instantiated.", file=sys.stderr)
                return 2
            wait_timeout = min(10.0, float(getattr(args, "request_timeout", 10.0)))
            model_config_ref = endpoint_settings.model_config or endpoint_settings.served_model_name
            with provider.managed_instance(
                gpu_type="endpoint",
                model_config=model_config_ref,
                volume_id=None,
                timeout=wait_timeout,
            ) as instance:
                entered = True
                reports = asyncio.run(
                    _execute(
                        base_url=instance.openai_base_url,
                        api_key=instance.api_key,
                        hourly_rate=0.0,
                        cold_start_s=None,
                        http_options=endpoint_http_options,
                    )
                )
        except ProviderError as exc:
            if not entered:
                print(f"[bench] ERROR: {exc}", file=sys.stderr)
                return 1
            raise
    elif args.provision:
        assert config_ref is not None
        if is_python_provider:
            load_error = _ensure_provider_class()
            if load_error is not None:
                return load_error
        gpu_type = args.gpu or str(cfg.get("hardware", {}).get("recommended_gpu", "NVIDIA L40S"))
        timeout = int(cfg.get("runtime", {}).get("startup_timeout_seconds", 240))
        from_cli_args = getattr(provider_cls, "from_cli_args", None)
        try:
            with python_code_guard(provider_cls):
                if callable(from_cli_args):
                    provider = from_cli_args(args, max_runtime_seconds=1800)
                elif callable(provider_cls):
                    provider = provider_cls(max_runtime_seconds=1800)
                else:
                    provider = None
            if provider is None:
                print("[bench] ERROR: Provider cannot be instantiated.", file=sys.stderr)
                return 2
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            if not is_python_provider:
                raise
            return _python_creation_error(exc)
        if is_python_provider:
            try:
                check_python_provider_instance(provider, provider_cls)
            except PythonProviderValidationError as exc:
                print(f"[bench] ERROR: {python_error_text(exc)}", file=sys.stderr)
                return 2
        python_trace: dict[str, Any] = {
            "instance_id": None,
            "provider_key": provider_key,
            "managed": True,
            "confirmed": False,
        }
        python_config: dict[str, Any] | None = None
        bench_context: dict[str, Any] = {}
        if is_python_provider:
            # Every secret name declared during this command stays stripped (design v20).
            bench_secret_seen: dict[str, None] = {}
            try:
                _python_secret_env_names_checked(provider, provider_cls, seen=bench_secret_seen)
            except PythonProviderValidationError as exc:
                print(f"[bench] ERROR: {python_error_text(exc)}", file=sys.stderr)
                return 2
            class_capabilities = python_class_capabilities(provider_cls)
            python_trace["managed"] = (
                class_capabilities is None or class_capabilities.managed_lifecycle is not False
            )

            bench_binding = PythonInstanceBinding()

            def on_provisioned(instance: Any) -> None:
                # The ID confirmed once at provisioning; never re-read from the instance.
                python_trace["instance_id"] = bench_binding.instance_id

            def on_terminated(instance: Any) -> None:
                python_trace["confirmed"] = True

            def validate_ready(instance: Any) -> dict[str, Any]:
                return _python_validate_ready(
                    provider, provider_cls, instance, seen=bench_secret_seen
                )

            def check_capabilities() -> None:
                _python_check_capabilities(provider, provider_cls)

            def on_ready(instance: Any, checked: Mapping[str, Any], controller: Any) -> None:
                bench_context["checked"] = dict(checked)

            python_config = {
                "validate_ready": validate_ready,
                "on_ready": on_ready,
                "max_runtime_seconds": 1800,
                "idle_timeout_seconds": None,
                "binding": bench_binding,
                "class_capabilities": class_capabilities,
                "check_capabilities": check_capabilities,
            }
        t_boot = time.monotonic()
        try:
            managed_kwargs: dict[str, Any] = {
                "gpu_type": gpu_type,
                "model_config": config_ref,
                "volume_id": getattr(args, "volume_id", None),
                "timeout": timeout,
            }
            if is_python_provider:
                assert python_config is not None
                managed_context = ComputeProvider.managed_instance(
                    provider,
                    **managed_kwargs,
                    python_config=python_config,
                    on_provisioned=on_provisioned,
                    on_terminated=on_terminated,
                )
            else:
                managed_context = provider.managed_instance(**managed_kwargs)
            with managed_context as instance:
                cold_start_s = time.monotonic() - t_boot
                if is_python_provider:
                    checked_ready = bench_context.get("checked", {})
                    connection_base_url = str(checked_ready.get("openai_base_url") or "")
                    connection_api_key = checked_ready.get("api_key")
                else:
                    connection_base_url = instance.openai_base_url
                    connection_api_key = instance.api_key
                if is_python_provider:
                    provision_hourly_rate = checked_ready.get("hourly_cost_usd")
                else:
                    rate_known = (
                        bool(instance.metadata.get("hourly_rate_known", True))
                        if isinstance(instance.metadata, Mapping)
                        else True
                    )
                    provision_hourly_rate = float(instance.hourly_cost_usd) if rate_known else None
                command_http_options: dict[str, Any] = {}
                if is_user_defined:
                    from commandinfer.providers.endpoint import endpoint_allows_local_upstream

                    local_upstream = endpoint_allows_local_upstream(connection_base_url)
                    command_http_options = {
                        "trust_env": not local_upstream,
                        "follow_redirects": False,
                    }
                reports = asyncio.run(
                    _execute(
                        base_url=connection_base_url,
                        api_key=connection_api_key,
                        hourly_rate=provision_hourly_rate,
                        cold_start_s=cold_start_s,
                        http_options=command_http_options or None,
                    )
                )
        except Exception as exc:
            if is_python_provider:
                return _python_failure(python_trace, exc)
            if isinstance(exc, ProviderError):
                if is_command_provider:
                    print(f"[bench] ERROR: {exc}", file=sys.stderr)
                    return 1
                raise
            raise
        except KeyboardInterrupt:
            if is_command_provider:
                return 130
            raise
    else:
        if not args.base_url:
            parser.error("Provide --base-url or pass --provision.")
        reports = asyncio.run(
            _execute(
                base_url=args.base_url,
                api_key=args.api_key,
                hourly_rate=args.hourly_rate,
                cold_start_s=None,
            )
        )

    if len(reports) == 1:
        print(format_report(reports[0]))
        json_payload: Any = asdict(reports[0])
    else:
        print(format_sweep_table(reports))
        json_payload = [asdict(r) for r in reports]

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(json_payload, indent=2) + "\n", encoding="utf-8")

    return 0 if all(r.failed == 0 for r in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
