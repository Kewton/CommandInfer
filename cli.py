#!/usr/bin/env python3
"""CommandInfer CLI entrypoint for managing on-demand GPU inference pods.

Subcommands:
    up      Provision a RunPod GPU pod, wait for /v1/models readiness, and save state.
    status  Show tracked instance details, readiness, and estimated cumulative cost.
    down    Permanently terminate a pod (never stop) and remove it from local state.
    bench   Run the 20-way concurrency throughput benchmark (Step 6).
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from providers.base import InstanceInfo, load_model_config
from providers.runpod import RunPodProvider

DEFAULT_STATE_FILE = Path(".commandinfer") / "instances.json"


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
    return {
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


def _default_provider_factory(
    *,
    max_runtime_seconds: float | None,
    cloud_type: str,
    vllm_api_key: str | None,
) -> RunPodProvider:
    return RunPodProvider(
        vllm_api_key=vllm_api_key,
        cloud_type=cloud_type,
        max_runtime_seconds=max_runtime_seconds,
        terminate_on_exit=False,
    )


def cmd_up(
    args: argparse.Namespace,
    provider_factory: Callable[..., RunPodProvider],
) -> int:
    cfg = load_model_config(args.config)
    hardware_cfg = cfg.get("hardware", {})
    runtime_cfg = cfg.get("runtime", {})

    gpu_type = args.gpu or str(hardware_cfg.get("recommended_gpu", "NVIDIA L40S"))
    timeout = args.timeout if args.timeout is not None else int(runtime_cfg.get("startup_timeout_seconds", 240))

    provider = provider_factory(
        max_runtime_seconds=args.max_runtime,
        cloud_type=args.cloud_type,
        vllm_api_key=args.vllm_api_key,
    )

    instance = provider.provision(
        gpu_type=gpu_type,
        model_config=args.config,
        volume_id=args.volume_id,
    )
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
    state[instance.instance_id] = instance_to_record(instance)
    save_state(state_file, state)

    print(f"[ready] instance_id    : {instance.instance_id}")
    print(f"[ready] openai_base_url: {instance.openai_base_url}")
    if instance.api_key:
        print(f"[ready] api_key        : {instance.api_key}")
    print(f"[ready] gpu_type       : {instance.gpu_type} (${instance.hourly_cost_usd:.2f}/hr)")
    print(f"[ready] terminate cmd  : python cli.py down {instance.instance_id}")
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
        bench_mod = importlib.import_module("benchmarks.eval_throughput")
    except ModuleNotFoundError:
        print(
            "Benchmark module 'benchmarks/eval_throughput.py' is not implemented yet (Step 6).",
            file=sys.stderr,
        )
        return 1

    runner = getattr(bench_mod, "main", None)
    if not callable(runner):
        print(
            "benchmarks/eval_throughput.py does not expose a callable main(argv).",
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
        default="SECURE",
        choices=["SECURE", "COMMUNITY"],
        help="RunPod cloud tier (default: SECURE; required for Network Volumes).",
    )
    up_parser.add_argument(
        "--timeout",
        type=int,
        default=None,
        help="Health check timeout in seconds (default: runtime.startup_timeout_seconds).",
    )
    up_parser.add_argument(
        "--max-runtime",
        type=int,
        default=3600,
        help="Container-side MAX_RUNTIME_SECONDS watchdog in seconds (default: 3600).",
    )
    up_parser.add_argument(
        "--vllm-api-key",
        default=None,
        help="Explicit Bearer API key for vLLM (auto-generated if omitted).",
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
        help="Run the 20-way concurrency benchmark (benchmarks/eval_throughput.py).",
    )
    bench_parser.add_argument(
        "bench_args",
        nargs=argparse.REMAINDER,
        help="Arguments forwarded to benchmarks/eval_throughput.py.",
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
    if args.command == "status":
        return cmd_status(args, provider_factory)
    if args.command == "down":
        return cmd_down(args, provider_factory)

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
