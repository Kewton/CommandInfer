"""Worker-pool batch runner for CommandInfer (`commandinfer batch`).

Manages fixed-concurrency continuous task dispatch against a vLLM endpoint with:
  - JSONL task schema validation (shell=False, safe IDs, per-task logs)
  - Least-privilege child environment (COMMANDINFER_* protected, cloud secrets stripped)
  - Per-task timeouts with process-group cleanup (`start_new_session=True` + `os.killpg`)
  - Real-time budget guard and container MAX_RUNTIME_SECONDS cap calculation
  - Circuit breaker on consecutive task failures or `/v1/models` health failures
  - Atomic JSONL result appending and `--resume` support
  - Prometheus `/metrics` before/after diffing (APC, MTP, preemptions, effective TPS)
"""

from __future__ import annotations

import json
import os
import queue
import re
import secrets
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from commandinfer import DEFAULT_USER_AGENT
from commandinfer.providers.base import ComputeProvider, cap_max_runtime_for_budget
from commandinfer.providers.registry import (
    DEFAULT_PROVIDER_NAME,
    child_secret_env_names,
    get_provider_class,
)
from commandinfer.vllm_proxy import (
    DEFAULT_PROXY_IMAGE,
    PROXY_PLACEHOLDER_API_KEY,
    IsolatedProxyHandle,
    cleanup_managed_docker_networks,
    start_isolated_proxy,
    teardown_isolated_proxy,
)

SAFE_TASK_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
REDACTED_CHILD_ENV_KEYS = ("RUNPOD_API_KEY", "HF_TOKEN")
RESERVED_ENV_PREFIX = "COMMANDINFER_"
DOCKER_BATCH_LABEL = "commandinfer.batch_id"
VALID_TASK_MODES = ("host", "docker")

_METRIC_LINE_RE = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+(?P<value>[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)$"
)


class BatchConfigError(ValueError):
    """Raised on invalid batch CLI options or JSONL task schema errors (exit 2)."""


@dataclass(frozen=True)
class BatchTask:
    """Validated task entry from a JSONL batch manifest."""

    id: str
    cmd: list[str]
    cwd: str | None = None
    env: dict[str, str] | None = None
    timeout_s: float | None = None
    mode: str | None = None


def is_docker_task(task: BatchTask) -> bool:
    """Return True if a batch task runs inside a Docker container."""
    if task.mode == "docker":
        return True
    if task.mode == "host":
        return False
    if not task.cmd:
        return False
    exe_name = Path(task.cmd[0]).name
    if exe_name == "docker":
        return True
    for idx, arg in enumerate(task.cmd):
        if arg == "--mode=docker":
            return True
        if arg == "--mode" and idx + 1 < len(task.cmd) and task.cmd[idx + 1] == "docker":
            return True
    return False


def generate_batch_id() -> str:
    """Generate a unique batch identifier used for Docker container labeling/cleanup."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"ci-{stamp}-{secrets.token_hex(4)}"


def cleanup_batch_docker_containers(
    batch_id: str,
    *,
    docker_bin: str = "docker",
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Force-remove leftover Docker containers FIRST, then managed networks for ``batch_id``.

    Never raises so pod termination is never blocked if Docker is unavailable.
    """
    label_kv = f"{DOCKER_BATCH_LABEL}={batch_id}"
    label_filter = f"label={label_kv}"
    try:
        listed = subprocess.run(
            [docker_bin, "ps", "-aq", "--filter", label_filter],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "batch_id": batch_id,
            "swept_container_ids": [],
            "unstopped_containers": None,
            "swept_network_ids": [],
            "leftover_networks": [],
            "error": str(exc),
        }

    if listed.returncode != 0:
        return {
            "batch_id": batch_id,
            "swept_container_ids": [],
            "unstopped_containers": None,
            "swept_network_ids": [],
            "leftover_networks": [],
            "error": listed.stderr.strip() or f"docker ps exited {listed.returncode}",
        }

    container_ids = [line.strip() for line in listed.stdout.splitlines() if line.strip()]
    rm_error: str | None = None
    if container_ids:
        try:
            removed = subprocess.run(
                [docker_bin, "rm", "-f", *container_ids],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            if removed.returncode != 0:
                rm_error = removed.stderr.strip() or f"docker rm -f exited {removed.returncode}"
        except (OSError, subprocess.SubprocessError) as exc:
            rm_error = str(exc)

    try:
        running = subprocess.run(
            [docker_bin, "ps", "-q", "--filter", label_filter],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if running.returncode == 0:
            remaining = [line.strip() for line in running.stdout.splitlines() if line.strip()]
            unstopped: int | None = len(remaining)
        else:
            unstopped = None
            if rm_error is None:
                rm_error = running.stderr.strip() or f"docker ps exited {running.returncode}"
    except (OSError, subprocess.SubprocessError) as exc:
        unstopped = None
        if rm_error is None:
            rm_error = str(exc)

    # Remove managed internal networks strictly AFTER containers are removed.
    net_res = cleanup_managed_docker_networks(
        label_kv,
        dry_run=False,
        docker_bin=docker_bin,
        timeout=timeout,
    )
    if rm_error is None and net_res.get("error"):
        rm_error = str(net_res["error"])

    return {
        "batch_id": batch_id,
        "swept_container_ids": container_ids,
        "unstopped_containers": unstopped,
        "swept_network_ids": list(net_res.get("swept_network_ids") or []),
        "leftover_networks": list(net_res.get("leftover_networks") or []),
        "error": rm_error,
    }


def load_batch_tasks(tasks_path: Path) -> list[BatchTask]:
    """Load and strictly validate a JSONL batch task manifest."""
    if not tasks_path.exists():
        raise BatchConfigError(f"Tasks file not found: {tasks_path}")
    if not tasks_path.is_file():
        raise BatchConfigError(f"Tasks path is not a file: {tasks_path}")

    tasks: list[BatchTask] = []
    seen_ids: set[str] = set()

    with tasks_path.open("r", encoding="utf-8") as f:
        for lineno, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise BatchConfigError(f"{tasks_path}:{lineno}: invalid JSON: {exc}") from exc

            if not isinstance(obj, dict):
                raise BatchConfigError(f"{tasks_path}:{lineno}: task entry must be a JSON object")

            task_id = obj.get("id")
            if not isinstance(task_id, str) or not task_id:
                raise BatchConfigError(f"{tasks_path}:{lineno}: 'id' must be a non-empty string")
            if task_id in {".", ".."} or not SAFE_TASK_ID_RE.fullmatch(task_id):
                raise BatchConfigError(
                    f"{tasks_path}:{lineno}: invalid task id {task_id!r} "
                    f"(must match [A-Za-z0-9._-]+ and not be '.' or '..')"
                )
            if task_id in seen_ids:
                raise BatchConfigError(f"{tasks_path}:{lineno}: duplicate task id {task_id!r}")
            seen_ids.add(task_id)

            cmd = obj.get("cmd")
            if (
                not isinstance(cmd, list)
                or len(cmd) == 0
                or not all(isinstance(arg, str) for arg in cmd)
                or not cmd[0]
            ):
                raise BatchConfigError(
                    f"{tasks_path}:{lineno}: 'cmd' must be a non-empty list[str] argv array"
                )

            cwd = obj.get("cwd")
            if cwd is not None and not isinstance(cwd, str):
                raise BatchConfigError(f"{tasks_path}:{lineno}: 'cwd' must be a string if provided")

            task_env = obj.get("env")
            validated_env: dict[str, str] | None = None
            if task_env is not None:
                if not isinstance(task_env, dict) or not all(
                    isinstance(k, str) and isinstance(v, str) for k, v in task_env.items()
                ):
                    raise BatchConfigError(
                        f"{tasks_path}:{lineno}: 'env' must be a string-to-string object if provided"
                    )
                validated_env = dict(task_env)

            timeout_s = obj.get("timeout_s")
            validated_timeout: float | None = None
            if timeout_s is not None:
                if (
                    isinstance(timeout_s, bool)
                    or not isinstance(timeout_s, (int, float))
                    or timeout_s <= 0
                ):
                    raise BatchConfigError(
                        f"{tasks_path}:{lineno}: 'timeout_s' must be a positive number if provided"
                    )
                validated_timeout = float(timeout_s)

            mode = obj.get("mode")
            validated_mode: str | None = None
            if mode is not None:
                if not isinstance(mode, str) or mode.strip().lower() not in VALID_TASK_MODES:
                    raise BatchConfigError(
                        f"{tasks_path}:{lineno}: 'mode' must be one of {VALID_TASK_MODES} if provided"
                    )
                validated_mode = mode.strip().lower()

            tasks.append(
                BatchTask(
                    id=task_id,
                    cmd=list(cmd),
                    cwd=cwd,
                    env=validated_env,
                    timeout_s=validated_timeout,
                    mode=validated_mode,
                )
            )

    if not tasks:
        raise BatchConfigError(f"Tasks file contains no tasks: {tasks_path}")

    return tasks


RESUME_MODES = ("success", "completed")
DEFAULT_RESUME_MODE = "success"
# exit codes meaning "the task's own command ran to its end and reported failure"
# (CommandAgent exits 1 when its iteration budget runs out or a guard stops it).
DEFAULT_RESUME_COMPLETED_EXIT_CODES: frozenset[int] = frozenset({1})
RERUN_STATUSES = ("aborted", "timeout", "spawn_error")


def load_last_task_records(results_path: Path) -> dict[str, dict[str, Any]]:
    """Return the last record per task ID in ``results.jsonl`` (file order).

    After an earlier resume a task can have several records; the last one decides.
    Corrupted/truncated lines from an interrupted run are logged as warnings to
    stderr and skipped.
    """
    last: dict[str, dict[str, Any]] = {}
    if not results_path.exists():
        return last

    with results_path.open("r", encoding="utf-8", errors="replace") as f:
        for lineno, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                print(
                    f"[batch] WARNING: Skipping corrupted line {lineno} in {results_path}: {exc}",
                    file=sys.stderr,
                )
                continue
            if not isinstance(rec, dict):
                print(
                    f"[batch] WARNING: Skipping non-object line {lineno} in {results_path}",
                    file=sys.stderr,
                )
                continue
            tid = rec.get("id")
            if isinstance(tid, str):
                last[tid] = rec
    return last


def resume_decision(
    rec: Mapping[str, Any],
    *,
    mode: str = DEFAULT_RESUME_MODE,
    completed_exit_codes: frozenset[int] | set[int] = DEFAULT_RESUME_COMPLETED_EXIT_CODES,
) -> tuple[bool, str]:
    """Decide whether a task's last record lets ``--resume`` skip it.

    Returns ``(skip, category)``. ``success``: skip only ``exit_code == 0``.
    ``completed``: also skip ``status == "failed"`` whose ``exit_code`` is in
    ``completed_exit_codes``; ``aborted`` / ``timeout`` / ``spawn_error`` and
    ``failed`` with any other exit code (docker 125-127, OOM 137, runner 2,
    container timeout 124, signals 130/143) are always run again.
    """
    if mode not in RESUME_MODES:
        raise BatchConfigError(f"Invalid resume mode {mode!r}; choose one of {RESUME_MODES}")
    status = str(rec.get("status"))
    exit_code = rec.get("exit_code")
    if mode == "success":
        if exit_code == 0:
            return True, "exit_code 0"
    else:
        if status == "ok":
            return True, "ok"
        if status == "failed" and isinstance(exit_code, int) and exit_code in completed_exit_codes:
            return True, f"failed rc={exit_code}"
    if status in RERUN_STATUSES:
        return False, status
    if status == "failed":
        return False, "failed"
    return False, "other"


def load_completed_task_ids(
    results_path: Path,
    *,
    mode: str = DEFAULT_RESUME_MODE,
    completed_exit_codes: frozenset[int] | set[int] = DEFAULT_RESUME_COMPLETED_EXIT_CODES,
) -> set[str]:
    """Task IDs that ``--resume`` skips, judged on each task's last record.

    ``mode="success"`` (default): ``exit_code == 0``. ``mode="completed"``: see
    :func:`resume_decision`. Corrupted/truncated trailing lines are skipped with a
    warning in both modes.
    """
    return {
        tid
        for tid, rec in load_last_task_records(results_path).items()
        if resume_decision(rec, mode=mode, completed_exit_codes=completed_exit_codes)[0]
    }


def plan_resume(
    task_ids: Sequence[str],
    results_path: Path,
    *,
    mode: str = DEFAULT_RESUME_MODE,
    completed_exit_codes: frozenset[int] | set[int] = DEFAULT_RESUME_COMPLETED_EXIT_CODES,
) -> tuple[set[str], str]:
    """Return ``(skip_ids, start-up line)`` for the manifest's task IDs."""
    last = load_last_task_records(results_path)
    skip_ids: set[str] = set()
    skipped: dict[str, int] = {}
    rerun = {"failed": 0, **{s: 0 for s in RERUN_STATUSES}, "other": 0}
    not_started = 0
    for tid in task_ids:
        rec = last.get(tid)
        if rec is None:
            not_started += 1
            continue
        skip, cat = resume_decision(rec, mode=mode, completed_exit_codes=completed_exit_codes)
        if skip:
            skip_ids.add(tid)
            skipped[cat] = skipped.get(cat, 0) + 1
        else:
            rerun[cat] += 1

    def _skip_key(cat: str) -> tuple[int, int]:
        if cat in ("ok", "exit_code 0"):
            return (0, 0)
        return (1, int(cat.rsplit("=", 1)[1]))

    skip_parts = ", ".join(
        f"{cat} {n}" for cat, n in sorted(skipped.items(), key=lambda kv: _skip_key(kv[0]))
    )
    failed_label = "failed (other exit codes)" if mode == "completed" else "failed"
    rerun_parts = [f"{rerun['failed']} {failed_label}"] + [
        f"{rerun[s]} {s}" for s in RERUN_STATUSES
    ]
    if rerun["other"]:
        rerun_parts.append(f"{rerun['other']} other")
    line = (
        f"resume-mode={mode}: skipping {len(skip_ids)}"
        + (f" ({skip_parts})" if skip_parts else "")
        + f"; re-running {', '.join(rerun_parts)}; {not_started} not started"
    )
    return skip_ids, line


def parse_exit_code_list(raw: str) -> frozenset[int]:
    """Parse ``"1,3"`` into exit codes; raises :class:`BatchConfigError` on bad input."""
    codes: set[int] = set()
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            code = int(part)
        except ValueError as exc:
            raise BatchConfigError(
                f"Invalid exit code {part!r} in --resume-completed-exit-codes"
            ) from exc
        if code <= 0 or code > 255:
            raise BatchConfigError(
                f"--resume-completed-exit-codes takes exit codes 1-255, got {code}"
            )
        codes.add(code)
    if not codes:
        raise BatchConfigError("--resume-completed-exit-codes needs at least one exit code")
    return frozenset(codes)


def build_task_env(
    base_exec_env: Mapping[str, str],
    task_env: Mapping[str, str] | None = None,
    extra_secret_envs: Iterable[str] = (),
) -> dict[str, str]:
    """Merge per-task env onto base_exec_env with strict security precedence.

    1. Task-specific ``env`` CANNOT override reserved ``COMMANDINFER_*`` keys.
    2. Secret credentials (default management keys, registered provider secrets
       and ``extra_secret_envs``) are always stripped as the final step.
    """
    env = dict(base_exec_env)
    if task_env:
        for key, value in task_env.items():
            if key.startswith(RESERVED_ENV_PREFIX):
                continue
            env[key] = value

    # Re-assert reserved COMMANDINFER_* keys from base_exec_env and strip secrets last.
    for key, value in base_exec_env.items():
        if key.startswith(RESERVED_ENV_PREFIX):
            env[key] = value
    for secret_key in child_secret_env_names(extra_secret_envs):
        env.pop(secret_key, None)

    return env


def compute_effective_max_runtime(
    max_runtime: int | None,
    *,
    max_budget_usd: float | None,
    gpu_type: str,
    cloud_type: str,
    provider: type[ComputeProvider] | ComputeProvider | str | None = None,
    fallback_gpu_types: Sequence[str] = (),
) -> int | None:
    """Cap container-side MAX_RUNTIME_SECONDS using --max-budget-usd and cloud-tier hourly rate."""
    if max_budget_usd is None or max_budget_usd <= 0:
        return max_runtime

    if provider is None:
        rate_source = get_provider_class(DEFAULT_PROVIDER_NAME)
    elif isinstance(provider, str):
        rate_source = get_provider_class(provider)
    else:
        rate_source = provider
    from commandinfer.providers.loader import (
        PythonProviderRef,
        is_user_python_provider_class,
        python_class_capabilities,
        python_code_guard,
    )

    if isinstance(rate_source, PythonProviderRef):
        raise BatchConfigError(
            "Python providers need the loaded provider class to compute the "
            "--max-budget-usd MAX_RUNTIME_SECONDS cap; load the provider before calling "
            "compute_effective_max_runtime()."
        )
    is_user_python = is_user_python_provider_class(rate_source)
    class_capabilities = python_class_capabilities(rate_source) if is_user_python else None
    if class_capabilities is not None:
        # A Python provider: billing as its class check accepted it (the instance must
        # keep it, design v19).
        if class_capabilities.billing is False:
            return max_runtime
    else:
        capabilities = getattr(rate_source, "capabilities", None)
        if capabilities is not None and getattr(capabilities, "billing", True) is False:
            return max_runtime
    if getattr(rate_source, "provider_kind", None) == "command":
        definition = getattr(rate_source, "definition", None)
        if definition is not None and getattr(definition, "hourly_cost_usd", None) is None:
            raise BatchConfigError(
                f"Command provider '{definition.name}' does not set hourly_cost_usd; "
                "cannot enforce --max-budget-usd MAX_RUNTIME_SECONDS cap."
            )
    hourly_rate_fn = getattr(rate_source, "hourly_rate", None)
    if not callable(hourly_rate_fn):
        provider_label = getattr(rate_source, "__name__", type(rate_source).__name__)
        raise BatchConfigError(
            f"Provider {provider_label!r} does not define hourly_rate(); "
            "cannot enforce --max-budget-usd MAX_RUNTIME_SECONDS cap."
        )

    def _resolve_rate(candidate: str) -> float:
        try:
            with python_code_guard(rate_source):
                raw_rate = hourly_rate_fn(candidate, cloud_type=cloud_type)
            rate = float(raw_rate)
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            if is_user_python:
                raise BatchConfigError(
                    f"Python provider hourly_rate() failed ({type(exc).__name__})."
                ) from exc
            if isinstance(exc, ValueError):
                raise BatchConfigError(str(exc)) from exc
            raise
        if rate <= 0:
            raise BatchConfigError(
                f"Hourly rate (hourly_rate) for GPU {candidate!r} is unknown; add it to "
                f"rates.yaml for {cloud_type}. Cannot enforce --max-budget-usd "
                "MAX_RUNTIME_SECONDS cap."
            )
        return rate

    primary_rate = _resolve_rate(gpu_type)
    for fallback_gpu in fallback_gpu_types:
        _resolve_rate(str(fallback_gpu))

    return cap_max_runtime_for_budget(
        max_runtime,
        max_budget_usd=max_budget_usd,
        hourly_rate=primary_rate,
    )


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


def compute_vllm_metrics_diff(
    before_text: str | None,
    after_text: str | None,
    *,
    wall_s: float,
) -> dict[str, Any]:
    """Compute APC, MTP, preemptions, token deltas, and effective TPS from /metrics snapshots."""
    result: dict[str, Any] = {
        "available": False,
        "apc_hit_rate": None,
        "apc_cache_hit_tokens": None,
        "apc_cache_query_tokens": None,
        "mtp_acceptance_rate": None,
        "spec_decode_accepted_tokens": None,
        "spec_decode_draft_tokens": None,
        "num_preemptions": None,
        "prompt_tokens": None,
        "generation_tokens": None,
        "effective_output_tps": None,
    }
    if not after_text:
        return result

    before = parse_prometheus_metrics(before_text) if before_text else {}
    after = parse_prometheus_metrics(after_text)
    if not after:
        return result

    result["available"] = True

    def _delta(keys: Sequence[str]) -> float | None:
        for key in keys:
            if key in after:
                return max(0.0, after[key] - before.get(key, 0.0))
        return None

    # APC hit rate
    for hit_key, query_key in (
        ("vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total"),
        ("vllm:gpu_prefix_cache_hits_total", "vllm:gpu_prefix_cache_queries_total"),
        ("vllm:cache_hit_tokens_total", "vllm:prompt_tokens_total"),
    ):
        if hit_key in after:
            d_hits = max(0.0, after[hit_key] - before.get(hit_key, 0.0))
            result["apc_cache_hit_tokens"] = round(d_hits, 2)
            if query_key in after:
                d_queries = max(0.0, after[query_key] - before.get(query_key, 0.0))
                result["apc_cache_query_tokens"] = round(d_queries, 2)
                result["apc_hit_rate"] = round(d_hits / d_queries, 4) if d_queries > 0 else 0.0
            break
    if result["apc_hit_rate"] is None:
        for gauge_key in ("vllm:gpu_prefix_cache_hit_rate", "vllm:prefix_cache_hit_rate"):
            if gauge_key in after:
                result["apc_hit_rate"] = round(after[gauge_key], 4)
                break

    # MTP / speculative decoding acceptance rate
    d_accepted = _delta(
        (
            "vllm:spec_decode_num_accepted_tokens_total",
            "vllm:spec_decode_num_accepted_tokens",
        )
    )
    d_draft = _delta(
        (
            "vllm:spec_decode_num_draft_tokens_total",
            "vllm:spec_decode_num_draft_tokens",
        )
    )
    if d_accepted is not None:
        result["spec_decode_accepted_tokens"] = round(d_accepted, 2)
    if d_draft is not None:
        result["spec_decode_draft_tokens"] = round(d_draft, 2)
    if d_accepted is not None and d_draft is not None:
        result["mtp_acceptance_rate"] = round(d_accepted / d_draft, 4) if d_draft > 0 else 0.0

    # Preemptions
    d_preempt = _delta(("vllm:num_preemptions_total", "vllm:num_preemptions"))
    if d_preempt is not None:
        result["num_preemptions"] = int(round(d_preempt))

    # Prompt / generation tokens and effective output TPS
    d_prompt = _delta(("vllm:prompt_tokens_total",))
    d_gen = _delta(("vllm:generation_tokens_total",))
    if d_prompt is not None:
        result["prompt_tokens"] = int(round(d_prompt))
    if d_gen is not None:
        result["generation_tokens"] = int(round(d_gen))
        if wall_s > 0:
            result["effective_output_tps"] = round(d_gen / wall_s, 2)

    return result


def _derive_base_endpoint(endpoint_or_openai_url: str) -> str:
    stripped = endpoint_or_openai_url.rstrip("/")
    if stripped.endswith("/v1"):
        stripped = stripped[:-3]
    return stripped


def fetch_vllm_metrics(
    endpoint_url: str,
    api_key: str | None = None,
    *,
    timeout: float = 10.0,
    user_agent: str = DEFAULT_USER_AGENT,
    trust_env: bool = True,
    follow_redirects: bool = False,
    include_exception_detail: bool = True,
) -> str | None:
    """Fetch raw Prometheus /metrics text from vLLM. Returns None on any error."""
    metrics_url = f"{_derive_base_endpoint(endpoint_url)}/metrics"
    headers = {"User-Agent": user_agent}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        with httpx.Client(
            timeout=timeout,
            trust_env=trust_env,
            follow_redirects=follow_redirects,
        ) as client:
            resp = client.get(
                metrics_url,
                headers=headers,
                follow_redirects=follow_redirects,
            )
            if resp.status_code == 200:
                return resp.text
            print(
                f"[batch] WARNING: /metrics returned HTTP {resp.status_code}; skipping metrics snapshot.",
                file=sys.stderr,
            )
    except Exception as exc:
        detail = str(exc) if include_exception_detail else type(exc).__name__
        print(
            f"[batch] WARNING: Failed to fetch /metrics ({detail}); continuing safely.",
            file=sys.stderr,
        )
    return None


def check_vllm_health(
    endpoint_url: str,
    api_key: str | None = None,
    *,
    timeout: float = 10.0,
    user_agent: str = DEFAULT_USER_AGENT,
    trust_env: bool = True,
    follow_redirects: bool = False,
) -> bool:
    """Check /v1/models readiness with explicit User-Agent and Bearer auth."""
    models_url = f"{_derive_base_endpoint(endpoint_url)}/v1/models"
    headers = {"User-Agent": user_agent}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        with httpx.Client(
            timeout=timeout,
            trust_env=trust_env,
            follow_redirects=follow_redirects,
        ) as client:
            resp = client.get(
                models_url,
                headers=headers,
                follow_redirects=follow_redirects,
            )
            return resp.status_code == 200
    except Exception:
        return False


def terminate_process_group(
    proc: subprocess.Popen[Any],
    *,
    grace_seconds: float = 5.0,
) -> None:
    """Terminate a child process and its entire process group (descendants included)."""
    if proc.poll() is not None:
        return
    try:
        if os.name == "posix":
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGTERM)
        else:
            proc.terminate()
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.terminate()
        except OSError:
            pass

    try:
        proc.wait(timeout=grace_seconds)
        return
    except subprocess.TimeoutExpired:
        pass

    try:
        if os.name == "posix":
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGKILL)
        else:
            proc.kill()
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except OSError:
            pass

    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        pass


def format_progress_line(
    *,
    done: int,
    total: int,
    active: int,
    succeeded: int,
    failed: int,
    elapsed_s: float,
    est_cost_usd: float | None,
) -> str:
    """Format the standard stderr progress line."""
    elapsed_m = elapsed_s / 60.0
    if est_cost_usd is not None:
        cost_str = f"${est_cost_usd:.2f}"
        unit_str = f"${(est_cost_usd / done):.3f}/task" if done > 0 else "n/a"
    else:
        cost_str = "n/a"
        unit_str = "n/a"
    return (
        f"[{done}/{total} done | {active} active | {succeeded} ok / {failed} fail | "
        f"elapsed {elapsed_m:.1f}m | est {cost_str} | {unit_str}]"
    )


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def run_batch_pool(
    tasks: Sequence[BatchTask],
    *,
    base_exec_env: Mapping[str, str],
    output_dir: Path,
    concurrency: int = 16,
    extra_secret_envs: Iterable[str] = (),
    docker_concurrency: int | None = None,
    task_timeout: float = 2400.0,
    drain_timeout: float | None = None,
    max_budget_usd: float | None = None,
    max_consecutive_errors: int = 5,
    progress_interval: float = 10.0,
    health_check_interval: float = 15.0,
    budget_check_interval: float = 5.0,
    terminate_grace_seconds: float = 5.0,
    cost_fn: Callable[[], float | None] | None = None,
    stop_check_fn: Callable[[], bool] | None = None,
    summary_cost_fn: Callable[[], float | None] | None = None,
    health_check_fn: Callable[[], bool] | None = None,
    metrics_fetch_fn: Callable[[], str | None] | None = None,
    docker_cleanup_fn: Callable[[str], dict[str, Any]] | None = None,
    isolate_network: bool = False,
    proxy_image: str = DEFAULT_PROXY_IMAGE,
    allow_local_upstream: bool = False,
    docker_proxy_factory: Callable[..., IsolatedProxyHandle] | None = None,
    docker_proxy_teardown_fn: Callable[[IsolatedProxyHandle], dict[str, Any]] | None = None,
    docker_bin: str = "docker",
    batch_id: str | None = None,
    skipped_count: int = 0,
    total_manifest_tasks: int | None = None,
    instance_id: str | None = None,
    gpu_type: str | None = None,
    cloud_type: str | None = None,
    provider: str | None = None,
    allow_openai_api_key_fallback: bool | None = None,
    endpoint_url: str | None = None,
    served_model_name: str | None = None,
    config_source: Mapping[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Execute tasks in a fixed-concurrency worker pool and write artifacts.

    Returns ``(exit_code, summary_dict)``.
    Exit code contract:
      - 0: all dispatched tasks succeeded (and no early stop)
      - 1: one or more tasks failed, or stopped due to budget / circuit breaker
      - 130: interrupted by SIGINT
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "results.jsonl"
    summary_path = output_dir / "summary.json"

    effective_drain_timeout = (
        float(drain_timeout) if drain_timeout is not None else float(task_timeout)
    )
    effective_batch_id = batch_id or generate_batch_id()
    effective_base_env = dict(base_exec_env)
    effective_base_env["COMMANDINFER_BATCH_ID"] = effective_batch_id
    effective_extra_secret_envs = tuple(extra_secret_envs)

    has_docker_tasks = any(is_docker_task(t) for t in tasks)
    all_docker_tasks = bool(tasks) and all(is_docker_task(t) for t in tasks)
    docker_sem = threading.Semaphore(docker_concurrency) if docker_concurrency is not None else None

    batch_proxy: IsolatedProxyHandle | None = None
    isolated_child_base_env: dict[str, str] | None = None

    total_to_run = len(tasks)
    manifest_total = (
        total_manifest_tasks if total_manifest_tasks is not None else (total_to_run + skipped_count)
    )

    # Capture initial /metrics snapshot (never aborts batch on failure)
    metrics_start_text: str | None = None
    if metrics_fetch_fn is not None:
        try:
            metrics_start_text = metrics_fetch_fn()
            if metrics_start_text is not None:
                (output_dir / "metrics_start.txt").write_text(metrics_start_text, encoding="utf-8")
        except Exception as exc:
            print(
                f"[batch] WARNING: Failed to capture initial /metrics ({exc}); continuing.",
                file=sys.stderr,
            )

    started_mono = time.monotonic()
    started_at_iso = _utc_now_iso()

    task_queue: queue.Queue[BatchTask] = queue.Queue()
    for t in tasks:
        task_queue.put(t)

    state_lock = threading.Lock()
    results_lock = threading.Lock()
    stop_dispatch = threading.Event()
    abort_running = threading.Event()
    workers_done = threading.Event()

    state: dict[str, Any] = {
        "active": 0,
        "done": 0,
        "succeeded": 0,
        "failed": 0,
        "timed_out": 0,
        "aborted": 0,
        "consecutive_errors": 0,
        "consecutive_health_failures": 0,
        "stop_reason": None,
        "stop_triggered_mono": None,
        "active_procs": {},  # task_id -> subprocess.Popen
    }

    def _safe_cost() -> float | None:
        if cost_fn is None:
            return None
        try:
            val = cost_fn()
            return float(val) if val is not None else None
        except Exception:
            return None

    def _trigger_stop(reason: str, *, abort_active: bool = False) -> None:
        with state_lock:
            if state["stop_reason"] is None:
                state["stop_reason"] = reason
                state["stop_triggered_mono"] = time.monotonic()
            elif abort_active and reason in ("sigint", "sigterm"):
                state["stop_reason"] = reason
            stop_dispatch.set()
            if abort_active:
                abort_running.set()

    def _stop_for_capability_change(estimate: float | None = None) -> bool:
        if stop_check_fn is None or stop_dispatch.is_set():
            return False
        try:
            changed = bool(stop_check_fn())
        except Exception:
            return False
        if not changed:
            return False
        if changed:
            exceeded = False
            latest = estimate
            if max_budget_usd is not None:
                refreshed = _safe_cost()
                if refreshed is not None and refreshed >= max_budget_usd:
                    exceeded = True
                    latest = refreshed
                elif estimate is not None and estimate >= max_budget_usd:
                    exceeded = True
            if exceeded:
                _trigger_stop("budget_exceeded", abort_active=False)
                print(
                    f"[batch] Budget limit reached (${latest:.4f} >= ${max_budget_usd:.4f}); "
                    f"stopping new dispatches and draining active tasks (up to "
                    f"{effective_drain_timeout:.0f}s).",
                    file=sys.stderr,
                )
                return True
        _trigger_stop("provider_capability_changed", abort_active=False)
        print(
            "[batch] Python provider capabilities changed; stopping new dispatches and "
            f"draining active tasks (up to {effective_drain_timeout:.0f}s).",
            file=sys.stderr,
        )
        return True

    def _kill_all_active_procs() -> None:
        with state_lock:
            procs = list(state["active_procs"].values())
        for proc in procs:
            terminate_process_group(proc, grace_seconds=terminate_grace_seconds)

    def _append_result(record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with results_lock:
            with results_path.open("a", encoding="utf-8") as f:
                f.write(line)
                f.flush()

    def _worker() -> None:
        while not stop_dispatch.is_set():
            # Pre-dispatch budget check
            est: float | None = None
            if max_budget_usd is not None:
                est = _safe_cost()
                if est is not None and est >= max_budget_usd:
                    _trigger_stop("budget_exceeded", abort_active=False)
                    print(
                        f"[batch] Budget limit reached (${est:.4f} >= ${max_budget_usd:.4f}); "
                        f"stopping new dispatches and draining active tasks (up to {effective_drain_timeout:.0f}s).",
                        file=sys.stderr,
                    )
                    break
            if _stop_for_capability_change(est):
                break

            try:
                task = task_queue.get_nowait()
            except queue.Empty:
                break

            if stop_dispatch.is_set():
                break

            needs_docker_slot = docker_sem is not None and is_docker_task(task)
            docker_slot_acquired = False
            if needs_docker_slot and docker_sem is not None:
                while not stop_dispatch.is_set():
                    if docker_sem.acquire(timeout=0.1):
                        docker_slot_acquired = True
                        break
                if not docker_slot_acquired:
                    break

            stdout_log_path = logs_dir / f"{task.id}.stdout.log"
            stderr_log_path = logs_dir / f"{task.id}.stderr.log"
            task_base_env = (
                isolated_child_base_env
                if (isolated_child_base_env is not None and task.mode != "host")
                else effective_base_env
            )
            child_env = build_task_env(
                task_base_env,
                task.env,
                extra_secret_envs=effective_extra_secret_envs,
            )
            effective_timeout = (
                task.timeout_s if task.timeout_s is not None else float(task_timeout)
            )

            task_start_mono = time.monotonic()
            task_started_iso = _utc_now_iso()
            status = "failed"
            exit_code: int | None = None
            proc: subprocess.Popen[Any] | None = None

            with state_lock:
                state["active"] += 1

            try:
                with (
                    stdout_log_path.open("wb") as out_f,
                    stderr_log_path.open("wb") as err_f,
                ):
                    try:
                        proc = subprocess.Popen(
                            list(task.cmd),
                            cwd=task.cwd,
                            env=child_env,
                            stdout=out_f,
                            stderr=err_f,
                            shell=False,
                            start_new_session=True,
                        )
                    except OSError as exc:
                        err_f.write(f"Failed to spawn command: {exc}\n".encode("utf-8"))
                        exit_code = 127
                        status = "spawn_error"
                    else:
                        with state_lock:
                            state["active_procs"][task.id] = proc

                        deadline = task_start_mono + effective_timeout
                        while True:
                            rc = proc.poll()
                            if rc is not None:
                                exit_code = int(rc)
                                status = "ok" if exit_code == 0 else "failed"
                                break

                            if abort_running.is_set():
                                terminate_process_group(proc, grace_seconds=terminate_grace_seconds)
                                rc_after = proc.poll()
                                exit_code = int(rc_after) if rc_after is not None else -15
                                status = "aborted"
                                break

                            if time.monotonic() >= deadline:
                                terminate_process_group(proc, grace_seconds=terminate_grace_seconds)
                                exit_code = -9
                                status = "timeout"
                                break

                            time.sleep(0.05)
            finally:
                if docker_slot_acquired and docker_sem is not None:
                    docker_sem.release()
                task_ended_iso = _utc_now_iso()
                wall_s = round(time.monotonic() - task_start_mono, 3)

                record = {
                    "id": task.id,
                    "status": status,
                    "exit_code": exit_code,
                    "wall_s": wall_s,
                    "started_at": task_started_iso,
                    "ended_at": task_ended_iso,
                    "stdout_log": str(stdout_log_path),
                    "stderr_log": str(stderr_log_path),
                }
                _append_result(record)

                with state_lock:
                    state["active"] -= 1
                    state["active_procs"].pop(task.id, None)
                    state["done"] += 1
                    if status == "ok":
                        state["succeeded"] += 1
                        state["consecutive_errors"] = 0
                    else:
                        state["failed"] += 1
                        if status == "timeout":
                            state["timed_out"] += 1
                        elif status == "aborted":
                            state["aborted"] += 1
                        if status != "aborted":
                            state["consecutive_errors"] += 1
                            if (
                                max_consecutive_errors > 0
                                and state["consecutive_errors"] >= max_consecutive_errors
                                and state["stop_reason"] is None
                            ):
                                state["stop_reason"] = "circuit_breaker_task_errors"
                                state["stop_triggered_mono"] = time.monotonic()
                                stop_dispatch.set()
                                print(
                                    f"[batch] Circuit breaker triggered after {state['consecutive_errors']} "
                                    f"consecutive task failures; stopping new dispatches.",
                                    file=sys.stderr,
                                )

    def _monitor() -> None:
        last_progress_mono = started_mono
        last_health_mono = started_mono
        last_budget_mono = started_mono
        while not workers_done.wait(timeout=0.1):
            now = time.monotonic()

            # Real-time budget monitoring (throttled to avoid hammering remote APIs)
            if (
                max_budget_usd is not None
                and not stop_dispatch.is_set()
                and (now - last_budget_mono) >= budget_check_interval
            ):
                last_budget_mono = now
                est = _safe_cost()
                if est is not None and est >= max_budget_usd:
                    _trigger_stop("budget_exceeded", abort_active=False)
                    print(
                        f"[batch] Budget limit reached (${est:.4f} >= ${max_budget_usd:.4f}); "
                        f"stopping new dispatches and draining active tasks.",
                        file=sys.stderr,
                    )
                else:
                    _stop_for_capability_change(est)

            # Drain timeout enforcement when stopped gracefully (budget / circuit breaker)
            with state_lock:
                triggered_mono = state["stop_triggered_mono"]
                has_active = state["active"] > 0
            if (
                stop_dispatch.is_set()
                and not abort_running.is_set()
                and triggered_mono is not None
                and has_active
                and (now - triggered_mono) >= effective_drain_timeout
            ):
                print(
                    f"[batch] Drain timeout ({effective_drain_timeout:.0f}s) reached; terminating remaining active tasks.",
                    file=sys.stderr,
                )
                abort_running.set()

            # Periodic /v1/models health check for circuit breaker
            if (
                health_check_fn is not None
                and max_consecutive_errors > 0
                and not stop_dispatch.is_set()
                and (now - last_health_mono) >= health_check_interval
            ):
                last_health_mono = now
                ok = False
                try:
                    ok = bool(health_check_fn())
                except Exception:
                    ok = False
                with state_lock:
                    if ok:
                        state["consecutive_health_failures"] = 0
                    else:
                        state["consecutive_health_failures"] += 1
                        if (
                            state["consecutive_health_failures"] >= max_consecutive_errors
                            and state["stop_reason"] is None
                        ):
                            state["stop_reason"] = "circuit_breaker_health_check"
                            state["stop_triggered_mono"] = now
                            stop_dispatch.set()
                            print(
                                f"[batch] Circuit breaker triggered after {state['consecutive_health_failures']} "
                                f"consecutive /v1/models health failures; stopping new dispatches.",
                                file=sys.stderr,
                            )

            # Periodic progress reporting to stderr
            if (now - last_progress_mono) >= progress_interval:
                last_progress_mono = now
                with state_lock:
                    snap_done = state["done"]
                    snap_active = state["active"]
                    snap_ok = state["succeeded"]
                    snap_fail = state["failed"]
                est_cost_usd = _safe_cost()
                _stop_for_capability_change(est_cost_usd)
                print(
                    format_progress_line(
                        done=snap_done,
                        total=total_to_run,
                        active=snap_active,
                        succeeded=snap_ok,
                        failed=snap_fail,
                        elapsed_s=now - started_mono,
                        est_cost_usd=est_cost_usd,
                    ),
                    file=sys.stderr,
                )

    is_main_thread = threading.current_thread() is threading.main_thread()
    prev_sigint = None
    prev_sigterm = None

    def _handle_sigint(_signum: int, _frame: Any) -> None:
        print(
            "[batch] SIGINT received; stopping new dispatches and terminating active process groups...",
            file=sys.stderr,
        )
        _trigger_stop("sigint", abort_active=True)

    def _handle_sigterm(_signum: int, _frame: Any) -> None:
        print(
            "[batch] SIGTERM received; stopping new dispatches and terminating active process groups...",
            file=sys.stderr,
        )
        _trigger_stop("sigterm", abort_active=True)

    if is_main_thread:
        prev_sigint = signal.signal(signal.SIGINT, _handle_sigint)
        prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)

    worker_count = min(max(1, concurrency), max(1, total_to_run))
    if all_docker_tasks and docker_concurrency is not None:
        worker_count = min(worker_count, max(1, docker_concurrency))
    threads = [
        threading.Thread(target=_worker, name=f"batch-worker-{i}", daemon=True)
        for i in range(worker_count)
    ]
    monitor_thread = threading.Thread(target=_monitor, name="batch-monitor", daemon=True)
    docker_cleanup_result: dict[str, Any] | None = None
    kev_enabled = (effective_base_env.get("KEV_ENABLED") or "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    kev_upstream_url = (
        (
            effective_base_env.get("KEV_UPSTREAM_URL")
            or effective_base_env.get("KEV_BASE_URL")
            or ""
        ).strip()
        if kev_enabled
        else ""
    )

    try:
        if isolate_network:
            upstream_url = (
                effective_base_env.get("COMMANDINFER_BASE_URL")
                or effective_base_env.get("OPENAI_BASE_URL")
                or ""
            )
            normalized_provider = (provider or "").strip().lower()
            if allow_openai_api_key_fallback is None:
                allow_fallback = not (
                    normalized_provider == "endpoint" or normalized_provider.startswith("command:")
                )
            else:
                allow_fallback = bool(allow_openai_api_key_fallback)
            if allow_fallback:
                upstream_api_key = (
                    effective_base_env.get("COMMANDINFER_API_KEY")
                    or effective_base_env.get("OPENAI_API_KEY")
                    or ""
                )
            else:
                upstream_api_key = effective_base_env.get("COMMANDINFER_API_KEY") or ""
            if kev_enabled and not kev_upstream_url:
                print(
                    "[batch] WARNING: KEV_ENABLED=true with --isolate-network, but neither "
                    "KEV_UPSTREAM_URL nor KEV_BASE_URL is set; /v1/kev/* routes will return 403.",
                    file=sys.stderr,
                )
            proxy_starter = docker_proxy_factory or start_isolated_proxy
            proxy_kwargs: dict[str, Any] = {
                "upstream_url": upstream_url,
                "api_key": upstream_api_key,
                "tag": effective_batch_id,
                "batch_id": effective_batch_id,
                "proxy_image": proxy_image,
                "user_agent": DEFAULT_USER_AGENT,
                "allow_local_upstream": allow_local_upstream,
                "log_path": logs_dir / "vllm_proxy.stderr.log",
                "docker_bin": docker_bin,
            }
            if kev_upstream_url:
                proxy_kwargs["kev_upstream_url"] = kev_upstream_url
            batch_proxy = proxy_starter(**proxy_kwargs)
            isolated_child_base_env = dict(effective_base_env)
            isolated_child_base_env["COMMANDINFER_DOCKER_NETWORK"] = batch_proxy.network_name
            isolated_child_base_env["COMMANDINFER_PROXY_URL"] = batch_proxy.proxy_url
            isolated_child_base_env["COMMANDINFER_BASE_URL"] = batch_proxy.proxy_url
            isolated_child_base_env["COMMANDINFER_API_KEY"] = PROXY_PLACEHOLDER_API_KEY
            kev_info = f" kev_upstream={kev_upstream_url}" if kev_upstream_url else ""
            print(
                f"[batch] Isolated Docker network ready: network={batch_proxy.network_name} "
                f"proxy={batch_proxy.proxy_url} sidecar={batch_proxy.container_name}{kev_info}",
                file=sys.stderr,
            )

        for t in threads:
            t.start()
        monitor_thread.start()

        while any(t.is_alive() for t in threads):
            for t in threads:
                t.join(timeout=0.1)
    except KeyboardInterrupt:
        _trigger_stop("sigint", abort_active=True)
        _kill_all_active_procs()
        for t in threads:
            if t.is_alive():
                t.join(timeout=5.0)
    finally:
        workers_done.set()
        if monitor_thread.is_alive():
            monitor_thread.join(timeout=2.0)
        _kill_all_active_procs()
        if batch_proxy is not None:
            teardown_fn = docker_proxy_teardown_fn or teardown_isolated_proxy
            try:
                teardown_fn(batch_proxy)
            except Exception as exc:
                print(
                    f"[batch] WARNING: Failed to tear down vLLM proxy sidecar/network ({exc}); "
                    "continuing with label-based Docker sweep.",
                    file=sys.stderr,
                )
        if (
            docker_cleanup_fn is not None
            or has_docker_tasks
            or docker_concurrency is not None
            or isolate_network
        ):
            if docker_cleanup_fn is not None:
                cleaner = docker_cleanup_fn
            elif docker_bin == "docker":
                cleaner = cleanup_batch_docker_containers
            else:
                cleaner = lambda bid: cleanup_batch_docker_containers(bid, docker_bin=docker_bin)  # noqa: E731
            try:
                docker_cleanup_result = cleaner(effective_batch_id)
            except Exception as exc:
                docker_cleanup_result = {
                    "batch_id": effective_batch_id,
                    "swept_container_ids": [],
                    "unstopped_containers": None,
                    "swept_network_ids": [],
                    "leftover_networks": [],
                    "error": str(exc),
                }
            swept = docker_cleanup_result.get("swept_container_ids") or []
            unstopped = docker_cleanup_result.get("unstopped_containers")
            swept_nets = docker_cleanup_result.get("swept_network_ids") or []
            leftover_nets = docker_cleanup_result.get("leftover_networks") or []
            if swept:
                print(
                    f"[batch] Swept {len(swept)} leftover Docker container(s) for batch {effective_batch_id}: "
                    f"{', '.join(str(cid) for cid in swept)}",
                    file=sys.stderr,
                )
            if swept_nets:
                print(
                    f"[batch] Swept {len(swept_nets)} leftover Docker network(s) for batch {effective_batch_id}: "
                    f"{', '.join(str(nid) for nid in swept_nets)}",
                    file=sys.stderr,
                )
            if unstopped not in (None, 0):
                print(
                    f"[batch] WARNING: {unstopped} Docker container(s) still running for batch {effective_batch_id}!",
                    file=sys.stderr,
                )
            if leftover_nets:
                print(
                    f"[batch] WARNING: {len(leftover_nets)} Docker network(s) still remain for batch {effective_batch_id}: "
                    f"{', '.join(str(nid) for nid in leftover_nets)}",
                    file=sys.stderr,
                )
        if is_main_thread:
            if prev_sigint is not None:
                signal.signal(signal.SIGINT, prev_sigint)
            if prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)

    ended_mono = time.monotonic()
    wall_s = round(max(0.0, ended_mono - started_mono), 3)
    ended_at_iso = _utc_now_iso()

    # Capture final /metrics snapshot (never blocks Terminate)
    metrics_end_text: str | None = None
    if metrics_fetch_fn is not None:
        try:
            metrics_end_text = metrics_fetch_fn()
            if metrics_end_text is not None:
                (output_dir / "metrics_end.txt").write_text(metrics_end_text, encoding="utf-8")
        except Exception as exc:
            print(
                f"[batch] WARNING: Failed to capture final /metrics ({exc}); continuing.",
                file=sys.stderr,
            )

    vllm_metrics = compute_vllm_metrics_diff(metrics_start_text, metrics_end_text, wall_s=wall_s)
    if summary_cost_fn is not None:
        est_cost = summary_cost_fn()
    else:
        est_cost = _safe_cost()

    with state_lock:
        done_count = state["done"]
        succeeded_count = state["succeeded"]
        failed_count = state["failed"]
        timed_out_count = state["timed_out"]
        aborted_count = state["aborted"]
        stop_reason = state["stop_reason"]

    remaining_unstarted = max(0, total_to_run - done_count)
    cost_per_task = (
        round(est_cost / done_count, 6) if (est_cost is not None and done_count > 0) else None
    )
    cost_per_succeeded = (
        round(est_cost / succeeded_count, 6)
        if (est_cost is not None and succeeded_count > 0)
        else None
    )

    # Final progress line
    print(
        format_progress_line(
            done=done_count,
            total=total_to_run,
            active=0,
            succeeded=succeeded_count,
            failed=failed_count,
            elapsed_s=wall_s,
            est_cost_usd=est_cost,
        ),
        file=sys.stderr,
    )

    summary: dict[str, Any] = {
        "batch_id": effective_batch_id,
        "started_at": started_at_iso,
        "ended_at": ended_at_iso,
        "wall_s": wall_s,
        "instance_id": instance_id,
        "gpu_type": gpu_type,
        "cloud_type": cloud_type,
        "provider": provider,
        "endpoint_url": endpoint_url,
        "served_model_name": served_model_name,
        "config_source": dict(config_source) if config_source is not None else None,
        "concurrency": concurrency,
        "docker_concurrency": docker_concurrency,
        "isolate_network": isolate_network,
        "kev_enabled": kev_enabled,
        "total_manifest_tasks": manifest_total,
        "skipped_completed": skipped_count,
        "scheduled_tasks": total_to_run,
        "completed_tasks": done_count,
        "succeeded": succeeded_count,
        "failed": failed_count,
        "timed_out": timed_out_count,
        "aborted": aborted_count,
        "unstarted": remaining_unstarted,
        "stop_reason": stop_reason or "completed",
        "estimated_cost_usd": round(est_cost, 6) if est_cost is not None else None,
        "cost_per_task_usd": cost_per_task,
        "cost_per_succeeded_task_usd": cost_per_succeeded,
        "vllm_metrics": vllm_metrics,
        "docker_cleanup": docker_cleanup_result,
    }

    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # Human-readable stderr summary (never contains secrets)
    apc_str = (
        f"{vllm_metrics['apc_hit_rate'] * 100:.2f}%"
        if vllm_metrics["apc_hit_rate"] is not None
        else "n/a"
    )
    mtp_str = (
        f"{vllm_metrics['mtp_acceptance_rate'] * 100:.2f}%"
        if vllm_metrics["mtp_acceptance_rate"] is not None
        else "n/a"
    )
    preempt_str = (
        str(vllm_metrics["num_preemptions"])
        if vllm_metrics["num_preemptions"] is not None
        else "n/a"
    )
    tps_str = (
        f"{vllm_metrics['effective_output_tps']:.1f} tok/s"
        if vllm_metrics["effective_output_tps"] is not None
        else "n/a"
    )
    cost_summary = f"${est_cost:.4f}" if est_cost is not None else "n/a"
    unit_summary = f"${cost_per_task:.4f}/task" if cost_per_task is not None else "n/a"
    ok_unit_summary = f"${cost_per_succeeded:.4f}/ok" if cost_per_succeeded is not None else "n/a"
    docker_summary = ""
    if docker_cleanup_result is not None:
        unstopped = docker_cleanup_result.get("unstopped_containers")
        swept_n = len(docker_cleanup_result.get("swept_container_ids") or [])
        leftover_nets_n = len(docker_cleanup_result.get("leftover_networks") or [])
        unstopped_str = str(unstopped) if unstopped is not None else "n/a"
        docker_summary = (
            f" | docker_swept={swept_n} unstopped_containers={unstopped_str} "
            f"leftover_networks={leftover_nets_n}"
        )
    print(
        f"[batch] Summary: stop_reason={summary['stop_reason']} | "
        f"ok={succeeded_count}/{total_to_run} fail={failed_count} unstarted={remaining_unstarted} | "
        f"wall={wall_s:.1f}s | APC={apc_str} MTP={mtp_str} preemptions={preempt_str} TPS={tps_str} | "
        f"est_cost={cost_summary} ({unit_summary}, {ok_unit_summary}){docker_summary} | summary={summary_path}",
        file=sys.stderr,
    )

    if stop_reason == "sigint":
        return 130, summary
    if stop_reason is not None or failed_count > 0 or remaining_unstarted > 0:
        return 1, summary
    return 0, summary
