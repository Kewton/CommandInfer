#!/usr/bin/env python3
"""CommandInfer CLI entrypoint for managing on-demand GPU inference pods.

Subcommands:
    up      Provision a RunPod GPU pod, wait for /v1/models readiness, and save state.
    exec    Provision (or reuse) a pod, inject COMMANDINFER_* env vars, run a command, and terminate.
    batch   Run a fixed-concurrency worker pool of JSONL tasks with budget/circuit-breaker guards.
    status  Show tracked instance details, readiness, and estimated cumulative cost.
    down    Permanently terminate a pod (never stop) and remove it from local state.
    bench   Run the multi-concurrency throughput benchmark (commandinfer.benchmarks.eval_throughput).
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import signal
import subprocess
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from commandinfer import batch
from commandinfer.providers.base import InstanceInfo, apply_vllm_overrides, load_model_config
from commandinfer.providers.runpod import RunPodProvider
from commandinfer.vllm_proxy import DEFAULT_PROXY_IMAGE

DEFAULT_STATE_FILE = Path(".commandinfer") / "instances.json"
DEFAULT_CONTEXT_RESERVE = 4096
REDACTED_CHILD_ENV_KEYS = ("RUNPOD_API_KEY", "HF_TOKEN")


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer value: {value!r}") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"value must be a positive integer, got {parsed}")
    return parsed


def _non_negative_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer value: {value!r}") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError(f"value must be a non-negative integer, got {parsed}")
    return parsed


def _positive_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid float value: {value!r}") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"value must be a positive number, got {parsed}")
    return parsed


def _normalize_cloud_type(value: str) -> str:
    normalized = value.strip().upper()
    if normalized not in ("SECURE", "COMMUNITY"):
        raise argparse.ArgumentTypeError(
            f"invalid cloud type: {value!r} (choose from 'SECURE', 'COMMUNITY')"
        )
    return normalized


def _extract_vllm_overrides(args: argparse.Namespace) -> dict[str, int]:
    overrides: dict[str, int] = {}
    max_model_len = getattr(args, "max_model_len", None)
    max_num_seqs = getattr(args, "max_num_seqs", None)
    if max_model_len is not None:
        overrides["max_model_len"] = int(max_model_len)
    if max_num_seqs is not None:
        overrides["max_num_seqs"] = int(max_num_seqs)
    return overrides


def load_state(state_file: Path) -> dict[str, dict[str, Any]]:
    """Load tracked instances from the local JSON state file."""
    if not state_file.exists():
        return {}
    with state_file.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        return {}
    return data


def save_state(state_file: Path, state: dict[str, dict[str, Any]]) -> None:
    """Persist tracked instances to the local JSON state file (0600 permissions)."""
    state_file.parent.mkdir(parents=True, exist_ok=True)
    with state_file.open("w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, sort_keys=True)
        f.write("\n")
    try:
        os.chmod(state_file, 0o600)
    except OSError:
        pass


def instance_to_record(instance: InstanceInfo) -> dict[str, Any]:
    """Serialize an InstanceInfo into a JSON-compatible dictionary."""
    record: dict[str, Any] = {
        "instance_id": instance.instance_id,
        "endpoint_url": instance.endpoint_url,
        "openai_base_url": instance.openai_base_url,
        "provider": instance.provider,
        "gpu_type": instance.gpu_type,
        "model_config": instance.model_config,
        "hourly_cost_usd": instance.hourly_cost_usd,
        "created_at": instance.created_at.isoformat(),
        "volume_id": instance.volume_id,
        "api_key": instance.api_key,
    }
    vllm_overrides = (
        instance.metadata.get("vllm_overrides") if isinstance(instance.metadata, Mapping) else None
    )
    if isinstance(vllm_overrides, Mapping) and vllm_overrides:
        record["vllm_overrides"] = dict(vllm_overrides)
    return record


def _default_provider_factory(
    *,
    max_runtime_seconds: float | None,
    cloud_type: str,
    vllm_api_key: str | None,
    idle_timeout_seconds: float | None = None,
    terminate_on_exit: bool = False,
) -> RunPodProvider:
    return RunPodProvider(
        vllm_api_key=vllm_api_key,
        cloud_type=cloud_type,
        max_runtime_seconds=max_runtime_seconds,
        idle_timeout_seconds=idle_timeout_seconds,
        terminate_on_exit=terminate_on_exit,
    )


def build_exec_env(
    config: dict[str, Any],
    *,
    openai_base_url: str,
    api_key: str | None,
    context_reserve: int = DEFAULT_CONTEXT_RESERVE,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build a least-privilege child process environment with COMMANDINFER_* vars.

    Strips cloud management credentials (``RUNPOD_API_KEY``, ``HF_TOKEN``) so child
    agents and tool logs never gain access to billing/control-plane keys.
    """
    env = dict(os.environ if base_env is None else base_env)
    for key in REDACTED_CHILD_ENV_KEYS:
        env.pop(key, None)

    model_cfg = config.get("model", {})
    vllm_cfg = config.get("vllm", {})

    model_name = str(model_cfg.get("served_model_name") or model_cfg.get("id") or "")
    max_model_len = int(vllm_cfg.get("max_model_len", 32768))
    context_budget = max(0, max_model_len - int(context_reserve))

    env["COMMANDINFER_BASE_URL"] = openai_base_url
    env["COMMANDINFER_API_KEY"] = api_key or ""
    env["COMMANDINFER_MODEL"] = model_name
    env["COMMANDINFER_CONTEXT_BUDGET"] = str(context_budget)
    return env


def _run_child_process(cmd_argv: Sequence[str], env: dict[str, str]) -> int:
    """Run child command inheriting TTY/stdio, forwarding SIGINT/SIGTERM cleanly."""
    proc = subprocess.Popen(list(cmd_argv), env=env)
    is_main_thread = threading.current_thread() is threading.main_thread()
    prev_sigterm = None

    def _handle_sigterm(signum: int, _frame: Any) -> None:
        if proc.poll() is None:
            proc.terminate()
        raise SystemExit(128 + signum)

    if is_main_thread:
        prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        return int(proc.wait())
    except KeyboardInterrupt:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=5)
        return 130
    finally:
        if is_main_thread and prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def _estimate_record_cost_usd(record: Mapping[str, Any]) -> float | None:
    """Estimate cumulative USD cost from a saved local instance state record."""
    created_raw = record.get("created_at")
    hourly = record.get("hourly_cost_usd")
    if not created_raw or hourly is None:
        return None
    try:
        created_at = datetime.fromisoformat(str(created_raw))
        elapsed = max(0.0, (datetime.now(timezone.utc) - created_at).total_seconds())
        return round((elapsed / 3600.0) * float(hourly), 6)
    except (TypeError, ValueError):
        return None


def cmd_exec(
    args: argparse.Namespace,
    provider_factory: Callable[..., RunPodProvider],
) -> int:
    cmd_argv = list(args.exec_cmd)
    if cmd_argv and cmd_argv[0] == "--":
        cmd_argv = cmd_argv[1:]
    if not cmd_argv:
        print(
            "[exec] ERROR: Missing command to execute. Usage: commandinfer exec [options] -- <command> [args...]",
            file=sys.stderr,
        )
        return 2

    # Reuse mode: inject env vars from an existing tracked instance without terminating on exit
    if args.reuse or args.instance_id:
        state_file = Path(args.state_file)
        state = load_state(state_file)
        if args.instance_id:
            record = state.get(args.instance_id)
            if record is None:
                print(
                    f"[exec] ERROR: Instance '{args.instance_id}' not found in {state_file}.",
                    file=sys.stderr,
                )
                return 2
        else:
            if len(state) != 1:
                print(
                    f"[exec] ERROR: --reuse requires exactly 1 tracked instance in {state_file} "
                    f"(found {len(state)}). Pass --instance-id <pod_id> explicitly.",
                    file=sys.stderr,
                )
                return 2
            record = next(iter(state.values()))

        cli_overrides = _extract_vllm_overrides(args)
        config_ref = str(record.get("model_config") or args.config)
        cfg = load_model_config(config_ref)
        saved_overrides = (
            record.get("vllm_overrides")
            if isinstance(record.get("vllm_overrides"), Mapping)
            else None
        )
        merged_overrides = {**(saved_overrides or {}), **cli_overrides}
        if merged_overrides:
            cfg = apply_vllm_overrides(cfg, merged_overrides)
        child_env = build_exec_env(
            cfg,
            openai_base_url=str(record["openai_base_url"]),
            api_key=record.get("api_key"),
            context_reserve=args.context_reserve,
        )
        try:
            return _run_child_process(cmd_argv, child_env)
        finally:
            est = _estimate_record_cost_usd(record)
            if est is not None:
                print(
                    f"[exec] Reused pod {record['instance_id']} (left running; est. cost=${est:.4f} USD)",
                    file=sys.stderr,
                )

    # Normal on-demand mode: provision, run child, report cost to stderr, guarantee Terminate
    vllm_overrides = _extract_vllm_overrides(args)
    cfg = apply_vllm_overrides(load_model_config(args.config), vllm_overrides)
    hardware_cfg = cfg.get("hardware", {})
    runtime_cfg = cfg.get("runtime", {})

    gpu_type = args.gpu or str(hardware_cfg.get("recommended_gpu", "NVIDIA L40S"))
    timeout = (
        args.timeout
        if args.timeout is not None
        else int(runtime_cfg.get("startup_timeout_seconds", 240))
    )

    provider = provider_factory(
        max_runtime_seconds=args.max_runtime,
        idle_timeout_seconds=args.idle_timeout,
        cloud_type=args.cloud_type,
        vllm_api_key=args.vllm_api_key,
        terminate_on_exit=True,
    )

    managed_kwargs: dict[str, Any] = {
        "gpu_type": gpu_type,
        "model_config": args.config,
        "volume_id": args.volume_id,
        "timeout": timeout,
    }
    if vllm_overrides:
        managed_kwargs["vllm_overrides"] = vllm_overrides

    exit_code = 1
    with provider.managed_instance(**managed_kwargs) as instance:
        child_env = build_exec_env(
            cfg,
            openai_base_url=instance.openai_base_url,
            api_key=instance.api_key,
            context_reserve=args.context_reserve,
        )
        try:
            exit_code = _run_child_process(cmd_argv, child_env)
        finally:
            try:
                est_cost = provider.get_cost_estimate(instance.instance_id)
                print(
                    f"[exec] Estimated cost for pod {instance.instance_id}: ${est_cost:.4f} USD (terminating...)",
                    file=sys.stderr,
                )
            except Exception as cost_exc:
                print(
                    f"[exec] Estimated cost unavailable ({cost_exc}); terminating pod {instance.instance_id}...",
                    file=sys.stderr,
                )

    return exit_code


def cmd_batch(
    args: argparse.Namespace,
    provider_factory: Callable[..., RunPodProvider],
) -> int:
    """Run a fixed-concurrency worker pool of JSONL tasks against an on-demand or reused pod."""
    effective_volume_id = None if args.no_volume else args.volume_id

    # 1. Pre-flight config validation (before any Pod provisioning -> exit 2)
    if (
        not args.reuse
        and not args.instance_id
        and args.cloud_type == "COMMUNITY"
        and effective_volume_id
    ):
        print(
            "[batch] ERROR: --cloud-type COMMUNITY cannot be combined with a RunPod Network Volume "
            f"(volume_id={effective_volume_id!r}). Pass --no-volume (or unset RUNPOD_VOLUME_ID), "
            "or use --cloud-type SECURE.",
            file=sys.stderr,
        )
        return 2

    resume_mode = args.resume_mode or batch.DEFAULT_RESUME_MODE
    if args.resume_mode is not None and not args.resume:
        print("[batch] ERROR: --resume-mode requires --resume.", file=sys.stderr)
        return 2
    completed_exit_codes = batch.DEFAULT_RESUME_COMPLETED_EXIT_CODES
    if args.resume_completed_exit_codes is not None:
        if not args.resume or resume_mode != "completed":
            print(
                "[batch] ERROR: --resume-completed-exit-codes requires --resume --resume-mode completed.",
                file=sys.stderr,
            )
            return 2
        try:
            completed_exit_codes = batch.parse_exit_code_list(args.resume_completed_exit_codes)
        except batch.BatchConfigError as exc:
            print(f"[batch] ERROR: {exc}", file=sys.stderr)
            return 2

    try:
        all_tasks = batch.load_batch_tasks(Path(args.tasks))
    except batch.BatchConfigError as exc:
        print(f"[batch] ERROR: {exc}", file=sys.stderr)
        return 2

    output_dir = Path(args.output_dir)
    skipped_count = 0
    if args.resume:
        completed_ids, resume_line = batch.plan_resume(
            [t.id for t in all_tasks],
            output_dir / "results.jsonl",
            mode=resume_mode,
            completed_exit_codes=completed_exit_codes,
        )
        print(f"[batch] {resume_line}", file=sys.stderr)
        pending_tasks = [t for t in all_tasks if t.id not in completed_ids]
        skipped_count = len(all_tasks) - len(pending_tasks)
        if not pending_tasks:
            print(
                f"[batch] All {len(all_tasks)} task(s) are already completed in "
                f"{output_dir / 'results.jsonl'}; skipping pod provisioning.",
                file=sys.stderr,
            )
            return 0
    else:
        pending_tasks = all_tasks

    # 2. Reuse mode: use existing tracked instance without terminating on exit
    if args.reuse or args.instance_id:
        state_file = Path(args.state_file)
        state = load_state(state_file)
        if args.instance_id:
            record = state.get(args.instance_id)
            if record is None:
                print(
                    f"[batch] ERROR: Instance '{args.instance_id}' not found in {state_file}.",
                    file=sys.stderr,
                )
                return 2
        else:
            if len(state) != 1:
                print(
                    f"[batch] ERROR: --reuse requires exactly 1 tracked instance in {state_file} "
                    f"(found {len(state)}). Pass --instance-id <pod_id> explicitly.",
                    file=sys.stderr,
                )
                return 2
            record = next(iter(state.values()))

        cli_overrides = _extract_vllm_overrides(args)
        config_ref = str(record.get("model_config") or args.config)
        try:
            cfg = load_model_config(config_ref)
        except (FileNotFoundError, ValueError) as exc:
            print(f"[batch] ERROR: {exc}", file=sys.stderr)
            return 2
        saved_overrides = (
            record.get("vllm_overrides")
            if isinstance(record.get("vllm_overrides"), Mapping)
            else None
        )
        merged_overrides = {**(saved_overrides or {}), **cli_overrides}
        if merged_overrides:
            cfg = apply_vllm_overrides(cfg, merged_overrides)

        openai_base_url = str(record["openai_base_url"])
        api_key = record.get("api_key")
        base_exec_env = build_exec_env(
            cfg,
            openai_base_url=openai_base_url,
            api_key=api_key,
            context_reserve=args.context_reserve,
        )

        exit_code, _summary = batch.run_batch_pool(
            pending_tasks,
            base_exec_env=base_exec_env,
            output_dir=output_dir,
            concurrency=args.concurrency,
            docker_concurrency=args.docker_concurrency,
            task_timeout=float(args.task_timeout),
            drain_timeout=float(args.drain_timeout) if args.drain_timeout is not None else None,
            max_budget_usd=args.max_budget_usd,
            max_consecutive_errors=args.max_consecutive_errors,
            progress_interval=args.progress_interval,
            cost_fn=lambda: _estimate_record_cost_usd(record),
            health_check_fn=lambda: batch.check_vllm_health(openai_base_url, api_key),
            metrics_fetch_fn=lambda: batch.fetch_vllm_metrics(openai_base_url, api_key),
            isolate_network=args.isolate_network,
            proxy_image=args.proxy_image,
            allow_local_upstream=args.allow_local_upstream,
            skipped_count=skipped_count,
            total_manifest_tasks=len(all_tasks),
            instance_id=str(record.get("instance_id") or ""),
            gpu_type=str(record.get("gpu_type") or ""),
            cloud_type=args.cloud_type,
        )
        print(
            f"[batch] Reused pod {record['instance_id']} (left running).",
            file=sys.stderr,
        )
        return exit_code

    # 3. On-demand mode: provision, wait for readiness, run pool, guarantee Terminate
    vllm_overrides = _extract_vllm_overrides(args)
    try:
        cfg = apply_vllm_overrides(load_model_config(args.config), vllm_overrides)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[batch] ERROR: {exc}", file=sys.stderr)
        return 2

    hardware_cfg = cfg.get("hardware", {})
    runtime_cfg = cfg.get("runtime", {})
    gpu_type = args.gpu or str(hardware_cfg.get("recommended_gpu", "NVIDIA L40S"))
    timeout = (
        args.timeout
        if args.timeout is not None
        else int(runtime_cfg.get("startup_timeout_seconds", 240))
    )

    effective_max_runtime = batch.compute_effective_max_runtime(
        args.max_runtime,
        max_budget_usd=args.max_budget_usd,
        gpu_type=gpu_type,
        cloud_type=args.cloud_type,
    )

    provider = provider_factory(
        max_runtime_seconds=effective_max_runtime,
        idle_timeout_seconds=args.idle_timeout,
        cloud_type=args.cloud_type,
        vllm_api_key=args.vllm_api_key,
        terminate_on_exit=True,
    )

    managed_kwargs: dict[str, Any] = {
        "gpu_type": gpu_type,
        "model_config": args.config,
        "volume_id": effective_volume_id,
        "timeout": timeout,
    }
    if vllm_overrides:
        managed_kwargs["vllm_overrides"] = vllm_overrides

    exit_code = 1
    with provider.managed_instance(**managed_kwargs) as instance:
        base_exec_env = build_exec_env(
            cfg,
            openai_base_url=instance.openai_base_url,
            api_key=instance.api_key,
            context_reserve=args.context_reserve,
        )
        exit_code, _summary = batch.run_batch_pool(
            pending_tasks,
            base_exec_env=base_exec_env,
            output_dir=output_dir,
            concurrency=args.concurrency,
            docker_concurrency=args.docker_concurrency,
            task_timeout=float(args.task_timeout),
            drain_timeout=float(args.drain_timeout) if args.drain_timeout is not None else None,
            max_budget_usd=args.max_budget_usd,
            max_consecutive_errors=args.max_consecutive_errors,
            progress_interval=args.progress_interval,
            cost_fn=lambda: provider.get_cost_estimate(instance.instance_id),
            health_check_fn=lambda: batch.check_vllm_health(
                instance.openai_base_url, instance.api_key
            ),
            metrics_fetch_fn=lambda: batch.fetch_vllm_metrics(
                instance.openai_base_url, instance.api_key
            ),
            isolate_network=args.isolate_network,
            proxy_image=args.proxy_image,
            allow_local_upstream=args.allow_local_upstream,
            skipped_count=skipped_count,
            total_manifest_tasks=len(all_tasks),
            instance_id=instance.instance_id,
            gpu_type=instance.gpu_type,
            cloud_type=args.cloud_type,
        )
        print(
            f"[batch] Terminating pod {instance.instance_id}...",
            file=sys.stderr,
        )

    return exit_code


def cmd_up(
    args: argparse.Namespace,
    provider_factory: Callable[..., RunPodProvider],
) -> int:
    vllm_overrides = _extract_vllm_overrides(args)
    cfg = apply_vllm_overrides(load_model_config(args.config), vllm_overrides)
    hardware_cfg = cfg.get("hardware", {})
    runtime_cfg = cfg.get("runtime", {})

    gpu_type = args.gpu or str(hardware_cfg.get("recommended_gpu", "NVIDIA L40S"))
    timeout = (
        args.timeout
        if args.timeout is not None
        else int(runtime_cfg.get("startup_timeout_seconds", 240))
    )

    provider = provider_factory(
        max_runtime_seconds=args.max_runtime,
        cloud_type=args.cloud_type,
        vllm_api_key=args.vllm_api_key,
    )

    provision_kwargs: dict[str, Any] = {
        "gpu_type": gpu_type,
        "model_config": args.config,
        "volume_id": args.volume_id,
    }
    if vllm_overrides:
        provision_kwargs["vllm_overrides"] = vllm_overrides

    instance = provider.provision(**provision_kwargs)
    print(
        f"[up] Provisioned pod {instance.instance_id} "
        f"(gpu={instance.gpu_type}, rate=${instance.hourly_cost_usd:.2f}/hr). "
        f"Waiting up to {timeout}s for /v1/models..."
    )

    try:
        ready_url = provider.wait_until_ready(instance.instance_id, timeout=timeout)
        instance.endpoint_url = ready_url
    except BaseException:
        print(
            f"[up] Startup aborted or failed; terminating pod {instance.instance_id} to prevent idle billing...",
            file=sys.stderr,
        )
        try:
            provider.terminate(instance.instance_id)
        except Exception as term_exc:
            print(
                f"[up] WARNING: Failed to terminate {instance.instance_id}: {term_exc}",
                file=sys.stderr,
            )
        raise

    state_file = Path(args.state_file)
    state = load_state(state_file)
    record = instance_to_record(instance)
    if vllm_overrides:
        record["vllm_overrides"] = dict(vllm_overrides)
    state[instance.instance_id] = record
    save_state(state_file, state)

    print(f"[ready] instance_id    : {instance.instance_id}")
    print(f"[ready] openai_base_url: {instance.openai_base_url}")
    if instance.api_key:
        print(f"[ready] api_key        : {instance.api_key}")
    print(f"[ready] gpu_type       : {instance.gpu_type} (${instance.hourly_cost_usd:.2f}/hr)")
    print(f"[ready] terminate cmd  : commandinfer down {instance.instance_id}")
    return 0


def cmd_status(
    args: argparse.Namespace,
    provider_factory: Callable[..., RunPodProvider],
) -> int:
    state_file = Path(args.state_file)
    state = load_state(state_file)

    target_ids: list[str]
    if args.instance_id:
        target_ids = [args.instance_id]
    else:
        target_ids = sorted(state.keys())

    if not target_ids:
        print("No tracked instances found.")
        return 0

    provider = provider_factory(
        max_runtime_seconds=None,
        cloud_type="SECURE",
        vllm_api_key=None,
    )

    for pod_id in target_ids:
        rec = state.get(pod_id, {})
        try:
            cost_usd = provider.get_cost_estimate(pod_id)
            cost_str = f"${cost_usd:.4f}"
        except Exception as exc:
            cost_str = f"unavailable ({exc})"

        gpu = rec.get("gpu_type", "unknown")
        url = rec.get("openai_base_url", f"https://{pod_id}-8000.proxy.runpod.net/v1")
        print(f"- {pod_id} | gpu={gpu} | est_cost={cost_str} | url={url}")

    return 0


def cmd_down(
    args: argparse.Namespace,
    provider_factory: Callable[..., RunPodProvider],
) -> int:
    state_file = Path(args.state_file)
    state = load_state(state_file)

    if args.all:
        target_ids = sorted(state.keys())
        if not target_ids:
            print("No tracked instances to terminate.")
            return 0
    elif args.instance_id:
        target_ids = [args.instance_id]
    elif len(state) == 1:
        target_ids = list(state.keys())
    else:
        print(
            "Specify an instance_id or pass --all when multiple (or zero) instances are tracked.",
            file=sys.stderr,
        )
        return 2

    provider = provider_factory(
        max_runtime_seconds=None,
        cloud_type="SECURE",
        vllm_api_key=None,
    )

    for pod_id in target_ids:
        provider.terminate(pod_id)
        state.pop(pod_id, None)
        print(f"[down] Terminated pod {pod_id}")

    save_state(state_file, state)
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    try:
        bench_mod = importlib.import_module("commandinfer.benchmarks.eval_throughput")
    except ModuleNotFoundError:
        print(
            "Benchmark module 'commandinfer.benchmarks.eval_throughput' could not be imported.",
            file=sys.stderr,
        )
        return 1

    runner = getattr(bench_mod, "main", None)
    if not callable(runner):
        print(
            "commandinfer.benchmarks.eval_throughput does not expose a callable main(argv).",
            file=sys.stderr,
        )
        return 1
    return int(runner(args.bench_args))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="commandinfer",
        description="CommandInfer CLI for on-demand cloud GPU inference pods.",
    )
    parser.add_argument(
        "--state-file",
        default=str(DEFAULT_STATE_FILE),
        help=f"Path to local tracked instances state file (default: {DEFAULT_STATE_FILE}).",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    up_parser = subparsers.add_parser(
        "up", help="Provision a GPU pod and wait until /v1/models is ready."
    )
    up_parser.add_argument(
        "--config",
        default="qwen3.8-27b",
        help="Model config name or YAML path (default: qwen3.8-27b).",
    )
    up_parser.add_argument(
        "--gpu",
        default=None,
        help="GPU type override (default: hardware.recommended_gpu from config).",
    )
    up_parser.add_argument(
        "--volume-id",
        default=os.environ.get("RUNPOD_VOLUME_ID"),
        help="RunPod Network Volume ID to mount at /workspace (or set RUNPOD_VOLUME_ID).",
    )
    up_parser.add_argument(
        "--cloud-type",
        "--cloud",
        dest="cloud_type",
        default="SECURE",
        type=_normalize_cloud_type,
        help="RunPod cloud tier: SECURE or COMMUNITY (default: SECURE; SECURE required for Network Volumes).",
    )
    up_parser.add_argument(
        "--timeout",
        type=int,
        default=None,
        help="Health check timeout in seconds (default: runtime.startup_timeout_seconds).",
    )
    up_parser.add_argument(
        "--max-runtime",
        "--max-runtime-seconds",
        dest="max_runtime",
        type=int,
        default=3600,
        help="Container-side MAX_RUNTIME_SECONDS watchdog in seconds (default: 3600; use e.g. 5400 for long batches).",
    )
    up_parser.add_argument(
        "--vllm-api-key",
        default=None,
        help="Explicit Bearer API key for vLLM (auto-generated if omitted).",
    )
    up_parser.add_argument(
        "--max-model-len",
        type=_positive_int,
        default=None,
        help="Override vllm.max_model_len from the model config (e.g. 131072).",
    )
    up_parser.add_argument(
        "--max-num-seqs",
        type=_positive_int,
        default=None,
        help="Override vllm.max_num_seqs from the model config (e.g. 32).",
    )

    exec_parser = subparsers.add_parser(
        "exec",
        help="Provision (or reuse) a pod, inject COMMANDINFER_* env vars, run a command, and terminate.",
    )
    exec_parser.add_argument(
        "--config",
        default="qwen3.8-27b",
        help="Model config name or YAML path (default: qwen3.8-27b).",
    )
    exec_parser.add_argument(
        "--gpu",
        default=None,
        help="GPU type override (default: hardware.recommended_gpu from config).",
    )
    exec_parser.add_argument(
        "--volume-id",
        default=os.environ.get("RUNPOD_VOLUME_ID"),
        help="RunPod Network Volume ID to mount at /workspace (or set RUNPOD_VOLUME_ID).",
    )
    exec_parser.add_argument(
        "--cloud-type",
        "--cloud",
        dest="cloud_type",
        default="SECURE",
        type=_normalize_cloud_type,
        help="RunPod cloud tier: SECURE or COMMUNITY (default: SECURE; SECURE required for Network Volumes).",
    )
    exec_parser.add_argument(
        "--timeout",
        type=int,
        default=None,
        help="Health check timeout in seconds (default: runtime.startup_timeout_seconds).",
    )
    exec_parser.add_argument(
        "--max-runtime",
        "--max-runtime-seconds",
        dest="max_runtime",
        type=int,
        default=3600,
        help="Dead-man's switch MAX_RUNTIME_SECONDS in seconds (default: 3600; use e.g. 5400 for long batches).",
    )
    exec_parser.add_argument(
        "--idle-timeout",
        type=int,
        default=None,
        help="Optional idle timeout in seconds before automatic termination.",
    )
    exec_parser.add_argument(
        "--vllm-api-key",
        default=None,
        help="Explicit Bearer API key for vLLM (auto-generated if omitted).",
    )
    exec_parser.add_argument(
        "--max-model-len",
        type=_positive_int,
        default=None,
        help="Override vllm.max_model_len from the model config (e.g. 131072).",
    )
    exec_parser.add_argument(
        "--max-num-seqs",
        type=_positive_int,
        default=None,
        help="Override vllm.max_num_seqs from the model config (e.g. 32).",
    )
    reuse_group = exec_parser.add_mutually_exclusive_group()
    reuse_group.add_argument(
        "--reuse",
        action="store_true",
        help="Reuse the single tracked instance in the state file without terminating on exit.",
    )
    reuse_group.add_argument(
        "--instance-id",
        default=None,
        help="Reuse a specific tracked instance ID from the state file without terminating on exit.",
    )
    exec_parser.add_argument(
        "--context-reserve",
        type=int,
        default=DEFAULT_CONTEXT_RESERVE,
        help=f"Tokens reserved for output/safety when computing COMMANDINFER_CONTEXT_BUDGET (default: {DEFAULT_CONTEXT_RESERVE}).",
    )
    exec_parser.add_argument(
        "exec_cmd",
        nargs=argparse.REMAINDER,
        help="Command and arguments to run (preceded by --).",
    )

    batch_parser = subparsers.add_parser(
        "batch",
        help="Run a fixed-concurrency worker pool of JSONL tasks with budget/circuit-breaker guards.",
    )
    batch_parser.add_argument(
        "--tasks",
        required=True,
        help="Path to JSONL task manifest (each line: {id, cmd, cwd?, env?, timeout_s?, mode?}).",
    )
    batch_parser.add_argument(
        "--concurrency",
        type=_positive_int,
        default=16,
        help="Maximum number of concurrent worker slots (default: 16).",
    )
    batch_parser.add_argument(
        "--docker-concurrency",
        type=_positive_int,
        default=None,
        help=(
            "Optional concurrency cap for Docker-mode tasks (accounts for macOS Docker Desktop "
            "CPU/RAM limits independently of --concurrency)."
        ),
    )
    batch_parser.add_argument(
        "--isolate-network",
        action="store_true",
        help=(
            "Enforce kernel-level outbound network isolation for Docker tasks via a batch-scoped "
            "--internal Docker network and single-endpoint vLLM reverse-proxy sidecar."
        ),
    )
    batch_parser.add_argument(
        "--proxy-image",
        default=DEFAULT_PROXY_IMAGE,
        help=f"Docker image for the vLLM reverse-proxy sidecar (default: {DEFAULT_PROXY_IMAGE}).",
    )
    batch_parser.add_argument(
        "--allow-local-upstream",
        action="store_true",
        help="Allow http://host.docker.internal / loopback upstream in the isolated proxy (local E2E tests only).",
    )
    batch_parser.add_argument(
        "--task-timeout",
        type=_positive_float,
        default=2400.0,
        help="Default per-task timeout in seconds (default: 2400).",
    )
    batch_parser.add_argument(
        "--drain-timeout",
        type=_positive_float,
        default=None,
        help="Max seconds to wait for active tasks after budget/circuit-breaker stop (default: --task-timeout).",
    )
    batch_parser.add_argument(
        "--max-budget-usd",
        type=_positive_float,
        default=None,
        help="Stop dispatching new tasks when estimated USD cost reaches this limit (also caps MAX_RUNTIME_SECONDS).",
    )
    batch_parser.add_argument(
        "--max-consecutive-errors",
        type=_non_negative_int,
        default=5,
        help="Circuit breaker threshold for consecutive task failures or /v1/models failures (0 disables; default: 5).",
    )
    batch_parser.add_argument(
        "--output-dir",
        default="./batch_out",
        help="Directory for results.jsonl, summary.json, metrics_*.txt, and logs/ (default: ./batch_out).",
    )
    batch_parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Skip tasks already finished in <output-dir>/results.jsonl (the last record of each task "
            "decides). What counts as finished is set by --resume-mode: 'success' (default) skips "
            "only exit_code == 0, so tasks that exited non-zero are run again."
        ),
    )
    batch_parser.add_argument(
        "--resume-mode",
        choices=batch.RESUME_MODES,
        default=None,
        help=(
            "With --resume: 'success' (default) skips only exit_code == 0; 'completed' also skips "
            "status=failed records whose exit code means the task's own command ran to its end "
            "(default allow-list: 1, e.g. CommandAgent's iteration budget). aborted, timeout, "
            "spawn_error and failed with any other exit code (docker 125-127, OOM 137, runner 2, "
            "container timeout 124, 130/143) are always run again. Requires --resume."
        ),
    )
    batch_parser.add_argument(
        "--resume-completed-exit-codes",
        default=None,
        metavar="CODES",
        help=(
            "Comma-separated exit codes skipped by --resume-mode completed for status=failed "
            "records (default: 1). Requires --resume --resume-mode completed."
        ),
    )
    batch_parser.add_argument(
        "--progress-interval",
        type=_positive_float,
        default=10.0,
        help="Progress report interval in seconds on stderr (default: 10).",
    )
    batch_parser.add_argument(
        "--config",
        default="qwen3.8-27b",
        help="Model config name or YAML path (default: qwen3.8-27b).",
    )
    batch_parser.add_argument(
        "--gpu",
        default=None,
        help="GPU type override (default: hardware.recommended_gpu from config).",
    )
    batch_parser.add_argument(
        "--volume-id",
        default=os.environ.get("RUNPOD_VOLUME_ID"),
        help="RunPod Network Volume ID to mount at /workspace (or set RUNPOD_VOLUME_ID).",
    )
    batch_parser.add_argument(
        "--no-volume",
        action="store_true",
        help="Explicitly disable Network Volume mounting even if RUNPOD_VOLUME_ID is set (required for COMMUNITY cloud).",
    )
    batch_parser.add_argument(
        "--cloud-type",
        "--cloud",
        dest="cloud_type",
        default="SECURE",
        type=_normalize_cloud_type,
        help="RunPod cloud tier: SECURE or COMMUNITY (case-insensitive; default: SECURE).",
    )
    batch_parser.add_argument(
        "--timeout",
        type=_positive_int,
        default=None,
        help="Health check timeout in seconds (default: runtime.startup_timeout_seconds).",
    )
    batch_parser.add_argument(
        "--max-runtime",
        "--max-runtime-seconds",
        dest="max_runtime",
        type=_positive_int,
        default=3600,
        help="Dead-man's switch MAX_RUNTIME_SECONDS in seconds (default: 3600; auto-capped by --max-budget-usd).",
    )
    batch_parser.add_argument(
        "--idle-timeout",
        type=_positive_int,
        default=None,
        help="Optional idle timeout in seconds before automatic termination.",
    )
    batch_parser.add_argument(
        "--vllm-api-key",
        default=None,
        help="Explicit Bearer API key for vLLM (auto-generated if omitted).",
    )
    batch_parser.add_argument(
        "--max-model-len",
        type=_positive_int,
        default=None,
        help="Override vllm.max_model_len from the model config (e.g. 131072).",
    )
    batch_parser.add_argument(
        "--max-num-seqs",
        type=_positive_int,
        default=None,
        help="Override vllm.max_num_seqs from the model config (e.g. 32).",
    )
    batch_reuse_group = batch_parser.add_mutually_exclusive_group()
    batch_reuse_group.add_argument(
        "--reuse",
        action="store_true",
        help="Reuse the single tracked instance in the state file without terminating on exit.",
    )
    batch_reuse_group.add_argument(
        "--instance-id",
        default=None,
        help="Reuse a specific tracked instance ID from the state file without terminating on exit.",
    )
    batch_parser.add_argument(
        "--context-reserve",
        type=int,
        default=DEFAULT_CONTEXT_RESERVE,
        help=f"Tokens reserved for output/safety when computing COMMANDINFER_CONTEXT_BUDGET (default: {DEFAULT_CONTEXT_RESERVE}).",
    )

    status_parser = subparsers.add_parser(
        "status", help="Show tracked instances and estimated cumulative USD cost."
    )
    status_parser.add_argument(
        "instance_id",
        nargs="?",
        default=None,
        help="Optional specific pod ID (defaults to all tracked instances).",
    )

    down_parser = subparsers.add_parser(
        "down", help="Permanently terminate a pod (never stops/pauses)."
    )
    down_parser.add_argument(
        "instance_id",
        nargs="?",
        default=None,
        help="Pod ID to terminate (optional if exactly one instance is tracked).",
    )
    down_parser.add_argument(
        "--all",
        action="store_true",
        help="Terminate all tracked instances in the state file.",
    )

    bench_parser = subparsers.add_parser(
        "bench",
        add_help=False,
        help="Run the multi-concurrency throughput benchmark (commandinfer.benchmarks.eval_throughput).",
    )
    bench_parser.add_argument(
        "bench_args",
        nargs=argparse.REMAINDER,
        help="Arguments forwarded to commandinfer.benchmarks.eval_throughput.",
    )

    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    provider_factory: Callable[..., RunPodProvider] = _default_provider_factory,
) -> int:
    parser = build_parser()
    args, unknown = parser.parse_known_args(argv)

    if args.command == "bench":
        args.bench_args = [*unknown, *args.bench_args]
        return cmd_bench(args)

    if unknown:
        parser.error(f"unrecognized arguments: {' '.join(unknown)}")

    if args.command == "up":
        return cmd_up(args, provider_factory)
    if args.command == "exec":
        return cmd_exec(args, provider_factory)
    if args.command == "batch":
        return cmd_batch(args, provider_factory)
    if args.command == "status":
        return cmd_status(args, provider_factory)
    if args.command == "down":
        return cmd_down(args, provider_factory)

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
