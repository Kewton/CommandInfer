#!/usr/bin/env python3
"""End-to-end SWE-bench evaluation pipeline helper for CommandInfer (Host & Docker modes).

Subcommands:
    prepare   Generate prompts, CommandAgent config.toml, and an Issue #9/#12/#14 compliant tasks.jsonl.
    pull      Pre-pull official per-instance SWE-bench linux/amd64 Docker images in parallel.
    select    Run 4-stage zero-leakage automated patch selection over Best-of-N or multi-run candidates.
    score     Assemble predictions.jsonl from extracted patches and run swebench.harness.run_evaluation.
    compare   Compare Host vs. Docker (or Pass@1 vs. Best-of-N / multi-model) runs transparently.
    analyze   Per-task success over repeated runs, paired comparisons, mechanism counts, isolation audit.
    cleanup   Inspect and force-remove any leftover CommandInfer-managed SWE-bench containers/networks.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.swebench_task_runner import (  # noqa: E402
    DEFAULT_EXECUTION_MODE,
    DEFAULT_PLATFORM,
    DOCKER_BATCH_LABEL,
    EXECUTION_MODES,
    MANAGED_BY_LABEL,
    derive_swebench_image,
)
from commandinfer.vllm_proxy import (  # noqa: E402
    DEFAULT_PROXY_IMAGE,
    cleanup_managed_docker_networks,
)
from scripts import swebench_analyze, swebench_pull  # noqa: E402
from scripts.swebench_select import (  # noqa: E402
    DEFAULT_CMD_TIMEOUT,
    DEFAULT_VERIFY_CPUS,
    DEFAULT_VERIFY_MEMORY,
    parse_candidate_dir_spec,
    select_patches,
)

RUNNER_SCRIPT = REPO_ROOT / "scripts" / "swebench_task_runner.py"
DEFAULT_PRESET = "commandinfer-swebench"


def render_config_toml(
    *,
    preset: str = DEFAULT_PRESET,
    context_budget: int = 65536,
    num_predict: int = 16384,
    chat_timeout_secs: int = 600,
    planner_model: str | None = None,
    planner_provider: str | None = None,
    step_wall_clock_cap_secs: int | None = None,
) -> str:
    """Render a CommandAgent config.toml preset referencing COMMANDINFER_* env vars."""
    lines = [
        f"[preset.{preset}]",
        'provider = "openai-compatible"',
        'base_url = "${COMMANDINFER_BASE_URL}"',
        'api_key_env = "COMMANDINFER_API_KEY"',
        'model = "${COMMANDINFER_MODEL}"',
    ]
    if planner_provider:
        lines.append(f'planner_provider = "{planner_provider}"')
    if planner_model:
        lines.append(f'planner_model = "{planner_model}"')
    lines.extend(
        [
            f"context_budget = {int(context_budget)}",
            'api = "chat_completions"',
            'tool_protocol = "native"',
            'stream = "on"',
            "classifier_disable_thinking = true",
            "compatible_reasoning_replay = true",
            f"num_predict = {int(num_predict)}",
            f"chat_timeout_secs = {int(chat_timeout_secs)}",
        ]
    )
    if step_wall_clock_cap_secs is not None:
        lines.append(f"step_wall_clock_cap_secs = {int(step_wall_clock_cap_secs)}")
    return "\n".join(lines) + "\n"


PROMPT_STYLES = ("minimal", "thorough")
DEFAULT_PROMPT_STYLE = "minimal"
THOROUGH_EXTRA_INSTRUCTIONS = (
    "- Before finalizing, search the repository for sibling implementations, parallel code paths, "
    "or other files handling the same construct so you do not fix only one of multiple affected locations.\n"
    "- Verify your fix end-to-end through the public API or CLI entry point described in the issue "
    "(including exact return values, stdout/stderr output, and exceptions), not only internal helper functions.\n"
)
# Statement about the environment (Issue #23), not advice on how to work.
NETWORK_NOTICE_LINE = (
    "- This environment has no network access. Do not try `curl`, `wget`, `pip download`, "
    "`git fetch` or `git clone`; work only with the files in this repository.\n"
)


def build_issue_prompt(
    item: Mapping[str, Any],
    *,
    mode: str = "host",
    prompt_style: str = DEFAULT_PROMPT_STYLE,
    network_notice: bool = False,
) -> str:
    """Build a leakage-free SWE-bench problem prompt from a dataset record.

    ``network_notice`` adds :data:`NETWORK_NOTICE_LINE` right after the environment
    hint (after the explore line in host mode); off by default so the prompt is
    byte-identical to earlier runs.
    """
    if prompt_style not in PROMPT_STYLES:
        raise ValueError(f"Invalid prompt_style {prompt_style!r}; choose one of {PROMPT_STYLES}")
    env_hint = (
        "- You are running inside the repository's preconfigured test environment (`conda testbed` on PATH). "
        "Run targeted tests to verify your diagnosis and fix.\n"
        if mode == "docker"
        else ""
    )
    extra_instructions = THOROUGH_EXTRA_INSTRUCTIONS if prompt_style == "thorough" else ""
    net_line = NETWORK_NOTICE_LINE if network_notice else ""
    return (
        "You are fixing a real bug/issue in this repository.\n"
        "Instructions:\n"
        "- Explore the repository to locate the root cause and all affected files.\n"
        f"{env_hint}"
        f"{net_line}"
        f"{extra_instructions}"
        "- Apply minimal, accurate edits directly to the working tree to resolve the issue.\n"
        "- Do NOT run `git commit` or `git reset`; leave your final changes as unstaged modifications in the working tree.\n"
        "- Do NOT edit files outside this repository.\n\n"
        f"Repository: {item['repo']}\n"
        f"Base commit: {item['base_commit']}\n\n"
        "Issue description:\n"
        f"{item['problem_statement']}\n"
    )


def load_dataset_items(
    dataset_path: Path,
    *,
    instance_ids: Sequence[str] | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load SWE-bench dataset items from JSONL with optional ID/limit filtering."""
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    items: list[dict[str, Any]] = []
    with dataset_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            items.append(json.loads(stripped))

    if instance_ids:
        wanted = [iid.strip() for iid in instance_ids if iid.strip()]
        by_id = {str(it["instance_id"]): it for it in items}
        missing = [iid for iid in wanted if iid not in by_id]
        if missing:
            raise ValueError(
                f"Requested instance_id(s) not found in {dataset_path}: {', '.join(missing)}"
            )
        items = [by_id[iid] for iid in wanted]

    if limit is not None:
        if limit <= 0:
            raise ValueError(f"--limit must be positive, got {limit}")
        items = items[:limit]

    if not items:
        raise ValueError(f"No dataset items selected from {dataset_path}")
    return items


def resolve_instance_image(item: Mapping[str, Any], *, arch: str = "x86_64") -> str:
    """Resolve the Docker image for a SWE-bench item (prefers explicit 'image' field)."""
    explicit = item.get("image")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    return derive_swebench_image(str(item["instance_id"]), arch=arch)


def prepare_run(
    *,
    dataset_path: Path,
    mode: str,
    eval_root: Path,
    run_name: str,
    commandagent_bin: Path,
    worktrees_dir: Path | None = None,
    mount_worktree: bool = False,
    preset: str = DEFAULT_PRESET,
    context_budget: int = 65536,
    num_predict: int = 16384,
    max_iterations: int = 40,
    chat_timeout_secs: int = 600,
    execution_mode: str = DEFAULT_EXECUTION_MODE,
    planner_model: str | None = None,
    step_wall_clock_cap_secs: int | None = None,
    reasoning_effort: str | None = None,
    task_timeout: float = 1800.0,
    docker_platform: str = DEFAULT_PLATFORM,
    docker_arch: str = "x86_64",
    docker_cpus: float | None = None,
    docker_memory: str | None = None,
    isolate_network: bool = False,
    allow_local_upstream: bool = False,
    proxy_image: str | None = None,
    instance_ids: Sequence[str] | None = None,
    limit: int | None = None,
    python_bin: str = sys.executable,
    tasks_out: Path | None = None,
    overwrite_prompts: bool = False,
    prompt_style: str = DEFAULT_PROMPT_STYLE,
    samples: int = 1,
    sample_prompt_styles: Sequence[str] | None = None,
    sample_reasoning_efforts: Sequence[str] | None = None,
    verify_clean_worktrees: bool = True,
    extra_commandagent_args: Sequence[str] = (),
    retry_empty_patch: int = 0,
    network_notice: bool = False,
) -> dict[str, Any]:
    """Generate prompts, config.toml, and a ``commandinfer batch`` tasks.jsonl manifest."""
    if mode not in ("host", "docker"):
        raise ValueError(f"Invalid mode {mode!r}; choose 'host' or 'docker'")
    if execution_mode not in EXECUTION_MODES:
        raise ValueError(
            f"Invalid execution_mode {execution_mode!r}; choose one of {EXECUTION_MODES}"
        )
    if prompt_style not in PROMPT_STYLES:
        raise ValueError(f"Invalid prompt_style {prompt_style!r}; choose one of {PROMPT_STYLES}")
    if samples < 1:
        raise ValueError(f"--samples must be >= 1, got {samples}")
    if samples > 1 and mode != "docker":
        raise ValueError(
            "--samples > 1 is only supported with --mode docker (without --mount-worktree)"
        )
    if samples > 1 and mount_worktree:
        raise ValueError(
            "--samples > 1 cannot be combined with --mount-worktree because parallel samples "
            "would corrupt the same host worktree"
        )
    if retry_empty_patch < 0:
        raise ValueError(f"--retry-empty-patch must be >= 0, got {retry_empty_patch}")
    if retry_empty_patch > 0 and mode != "docker":
        raise ValueError(
            "--retry-empty-patch > 0 is only supported with --mode docker: in host mode the retry "
            "would start in the worktree the first attempt left behind"
        )
    if retry_empty_patch > 0 and mount_worktree:
        raise ValueError(
            "--retry-empty-patch > 0 cannot be combined with --mount-worktree: the retry would "
            "start in the host worktree the first attempt left behind"
        )
    if retry_empty_patch > 0 and samples > 1:
        raise ValueError(
            "--retry-empty-patch > 0 cannot be combined with --samples > 1: Best-of-N already "
            "draws several attempts per task, and mixing both makes the run neither Pass@1 nor Best-of-N"
        )
    if sample_prompt_styles:
        for st in sample_prompt_styles:
            if st not in PROMPT_STYLES:
                raise ValueError(
                    f"Invalid entry {st!r} in --sample-prompt-styles; choose from {PROMPT_STYLES}"
                )
    if mode == "host" and worktrees_dir is None:
        raise ValueError("--worktrees-dir is required for --mode host")
    if mode == "host" and isolate_network:
        raise ValueError("--isolate-network is only supported with --mode docker")
    if mode == "docker" and mount_worktree and worktrees_dir is None:
        raise ValueError("--worktrees-dir is required when --mount-worktree is set")
    if network_notice and not (isolate_network or "--offline" in extra_commandagent_args):
        # The notice states a fact about the environment, so it must be true: either the
        # container has no route out (--isolate-network) or CommandAgent runs --offline.
        raise ValueError(
            "--network-notice tells the model the network is unavailable; it requires "
            "--isolate-network (docker) or --extra-arg=--offline (docker or host)"
        )

    items = load_dataset_items(dataset_path, instance_ids=instance_ids, limit=limit)

    eval_root = eval_root.resolve()

    def _prompts_dir_for_style(style: str) -> Path:
        name = f"prompts_{mode}" if style == DEFAULT_PROMPT_STYLE else f"prompts_{mode}_{style}"
        if network_notice:
            # Separate cache so baseline prompts are never reused or overwritten.
            name += "_netnotice"
        d = eval_root / "datasets" / name
        d.mkdir(parents=True, exist_ok=True)
        return d

    prompts_dir = _prompts_dir_for_style(prompt_style)
    configs_dir = eval_root / "configs"
    runs_dir = eval_root / f"runs_{run_name}"
    patches_dir = eval_root / f"patches_{run_name}"
    samples_patches_dir = patches_dir / "samples"
    tasks_path = (
        tasks_out.resolve()
        if tasks_out is not None
        else (eval_root / "datasets" / f"tasks_{run_name}.jsonl")
    )

    configs_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    patches_dir.mkdir(parents=True, exist_ok=True)
    if samples > 1:
        samples_patches_dir.mkdir(parents=True, exist_ok=True)
    tasks_path.parent.mkdir(parents=True, exist_ok=True)

    effective_planner_model = planner_model or (
        "${COMMANDINFER_MODEL}" if execution_mode != DEFAULT_EXECUTION_MODE else None
    )
    effective_planner_provider = (
        "openai-compatible" if effective_planner_model is not None else None
    )
    config_toml_path = configs_dir / f"{run_name}.config.toml"
    config_toml_path.write_text(
        render_config_toml(
            preset=preset,
            context_budget=context_budget,
            num_predict=num_predict,
            chat_timeout_secs=chat_timeout_secs,
            planner_model=effective_planner_model,
            planner_provider=effective_planner_provider,
            step_wall_clock_cap_secs=step_wall_clock_cap_secs,
        ),
        encoding="utf-8",
    )

    # Leave a small buffer inside the container runner so diff rescue + docker rm -f
    # finishes cleanly before batch.py's outer task_timeout fires.
    inner_container_timeout = max(30.0, float(task_timeout) - 15.0)
    # With empty-patch retries, --container-timeout stays the per-attempt limit and the
    # outer batch timeout covers every attempt the runner may make.
    outer_task_timeout = float(task_timeout) * (1 + retry_empty_patch)

    tasks: list[dict[str, Any]] = []
    # Group samples of the same instance_id consecutively (APC-friendly ordering).
    for item in items:
        iid = str(item["instance_id"])
        for sample_idx in range(1, samples + 1):
            style_k = (
                sample_prompt_styles[(sample_idx - 1) % len(sample_prompt_styles)]
                if sample_prompt_styles
                else prompt_style
            )
            effort_k = (
                sample_reasoning_efforts[(sample_idx - 1) % len(sample_reasoning_efforts)]
                if sample_reasoning_efforts
                else reasoning_effort
            )
            style_prompts_dir = _prompts_dir_for_style(style_k)
            prompt_file = style_prompts_dir / f"{iid}.txt"
            if overwrite_prompts or not prompt_file.exists():
                prompt_file.write_text(
                    build_issue_prompt(
                        item, mode=mode, prompt_style=style_k, network_notice=network_notice
                    ),
                    encoding="utf-8",
                )

            if samples == 1:
                task_id = iid
                task_run_dir = runs_dir / iid
                patch_file = patches_dir / f"{iid}.patch"
            else:
                task_id = f"{iid}__s{sample_idx}"
                task_run_dir = runs_dir / task_id
                inst_sample_dir = samples_patches_dir / iid
                inst_sample_dir.mkdir(parents=True, exist_ok=True)
                patch_file = inst_sample_dir / f"s{sample_idx}.patch"

            cmd: list[str] = [
                python_bin,
                str(RUNNER_SCRIPT.resolve()),
                "--mode",
                mode,
                "--instance-id",
                iid,
                "--commandagent-bin",
                str(commandagent_bin.resolve()),
                "--prompt-file",
                str(prompt_file),
                "--config-toml",
                str(config_toml_path),
                "--run-dir",
                str(task_run_dir),
                "--patch-file",
                str(patch_file),
                "--preset",
                preset,
                "--max-iterations",
                str(max_iterations),
                "--chat-timeout-secs",
                str(chat_timeout_secs),
            ]
            if execution_mode != DEFAULT_EXECUTION_MODE:
                cmd.extend(["--execution-mode", execution_mode])

            task_cwd = str(eval_root)
            if mode == "docker":
                image = resolve_instance_image(item, arch=docker_arch)
                cmd.extend(
                    [
                        "--image",
                        image,
                        "--platform",
                        docker_platform,
                        "--container-timeout",
                        f"{inner_container_timeout:g}",
                    ]
                )
                if docker_cpus is not None:
                    cmd.extend(["--docker-cpus", f"{docker_cpus:g}"])
                if docker_memory:
                    cmd.extend(["--docker-memory", docker_memory])
                if isolate_network:
                    cmd.append("--isolate-network")
                    if allow_local_upstream:
                        cmd.append("--allow-local-upstream")
                    if proxy_image:
                        cmd.extend(["--proxy-image", proxy_image])
                if mount_worktree and worktrees_dir is not None:
                    wt = (worktrees_dir / iid).resolve()
                    if not wt.is_dir():
                        raise FileNotFoundError(f"Worktree not found for {iid}: {wt}")
                    cmd.extend(["--worktree", str(wt), "--mount-worktree"])
                if retry_empty_patch > 0:
                    cmd.extend(["--retry-empty-patch", str(retry_empty_patch)])
            else:
                assert worktrees_dir is not None
                wt = (worktrees_dir / iid).resolve()
                if not wt.is_dir():
                    raise FileNotFoundError(f"Worktree not found for {iid}: {wt}")
                if verify_clean_worktrees:
                    status = subprocess.run(
                        ["git", "-C", str(wt), "status", "--porcelain"],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    if status.returncode == 0 and status.stdout.strip():
                        raise RuntimeError(
                            f"Host worktree is dirty for {iid}: {wt}\n{status.stdout.strip()}"
                        )
                cmd.extend(["--worktree", str(wt)])
                task_cwd = str(wt)

            for extra in extra_commandagent_args:
                cmd.append(f"--extra-arg={extra}")

            task_env: dict[str, str] = {}
            if effort_k:
                task_env["COMMANDAGENT_COMPATIBLE_REASONING_EFFORT"] = effort_k

            entry: dict[str, Any] = {
                "id": task_id,
                "mode": mode,
                "cmd": cmd,
                "cwd": task_cwd,
                "timeout_s": outer_task_timeout,
            }
            if task_env:
                entry["env"] = dict(task_env)
            tasks.append(entry)

    with tasks_path.open("w", encoding="utf-8") as f:
        for entry in tasks:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    info: dict[str, Any] = {
        "mode": mode,
        "run_name": run_name,
        "execution_mode": execution_mode,
        "isolate_network": isolate_network,
        "prompt_style": prompt_style,
        "samples": samples,
        "network_notice": network_notice,
        "retry_empty_patch": retry_empty_patch,
        "instance_count": len(items),
        "task_count": len(tasks),
        "tasks_path": str(tasks_path),
        "config_toml": str(config_toml_path),
        "prompts_dir": str(prompts_dir),
        "runs_dir": str(runs_dir),
        "patches_dir": str(patches_dir),
        "batch_out_dir": str(eval_root / f"batch_{run_name}"),
    }
    if samples > 1:
        info["samples_dir"] = str(samples_patches_dir)
    return info


def pull_images(
    images: Sequence[str],
    *,
    platform: str = DEFAULT_PLATFORM,
    max_workers: int = 4,
    docker_bin: str = "docker",
    proxy_image: str | None = None,
    max_retries: int = swebench_pull.DEFAULT_MAX_RETRIES,
    rate_limit_wait_s: float = swebench_pull.DEFAULT_RATE_LIMIT_WAIT_S,
    max_rate_limit_wait_s: float = swebench_pull.DEFAULT_PULL_WINDOW_S,
) -> dict[str, Any]:
    """Ensure all specified Docker images exist locally, pulling missing ones in parallel.

    When ``proxy_image`` is specified, also ensures the native-architecture vLLM
    proxy sidecar image is pulled locally (without forcing ``--platform linux/amd64``).
    A failed pull does not abort the others: rate-limit errors are retried with a
    shared backoff and images that still fail are listed under ``"failed"`` (see
    :func:`scripts.swebench_pull.pull_images`).
    """
    return swebench_pull.pull_images(
        images,
        platform=platform,
        max_workers=max_workers,
        docker_bin=docker_bin,
        proxy_image=proxy_image,
        max_retries=max_retries,
        rate_limit_wait_s=rate_limit_wait_s,
        max_rate_limit_wait_s=max_rate_limit_wait_s,
    )


def build_predictions_jsonl(
    items: Sequence[Mapping[str, Any]],
    *,
    patches_dir: Path,
    predictions_path: Path,
    model_name: str,
) -> dict[str, Any]:
    """Build SWE-bench ``predictions.jsonl`` from per-instance ``.patch`` files."""
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    non_empty_ids: list[str] = []

    with predictions_path.open("w", encoding="utf-8") as out:
        for item in items:
            iid = str(item["instance_id"])
            pfile = patches_dir / f"{iid}.patch"
            patch_txt = (
                pfile.read_text(encoding="utf-8", errors="replace") if pfile.is_file() else ""
            )
            if patch_txt.strip():
                non_empty_ids.append(iid)
            rec = {
                "instance_id": iid,
                "model_name_or_path": model_name,
                "model_patch": patch_txt,
            }
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "total": len(items),
        "non_empty": len(non_empty_ids),
        "non_empty_ids": non_empty_ids,
        "predictions_path": str(predictions_path),
    }


def check_unstopped_containers(
    *,
    label_filter: str | None = None,
    docker_bin: str = "docker",
) -> list[str]:
    """Return running container IDs (optionally filtered by a Docker label)."""
    cmd = [docker_bin, "ps", "-q"]
    if label_filter:
        cmd.extend(["--filter", f"label={label_filter}"])
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return []
    return [line.strip() for line in res.stdout.splitlines() if line.strip()]


def score_predictions(
    *,
    dataset_path: Path,
    patches_dir: Path,
    model_name: str,
    run_id: str,
    report_dir: Path,
    swebench_python: str = sys.executable,
    dataset_name: str = "SWE-bench/SWE-bench_Verified",
    split: str = "test",
    max_workers: int = 6,
    instance_ids: Sequence[str] | None = None,
    limit: int | None = None,
    platform: str = DEFAULT_PLATFORM,
    docker_arch: str = "x86_64",
    skip_pull: bool = False,
    docker_bin: str = "docker",
) -> dict[str, Any]:
    """Assemble predictions.jsonl, ensure required images, and invoke official swebench scoring."""
    items = load_dataset_items(dataset_path, instance_ids=instance_ids, limit=limit)
    predictions_path = patches_dir / "predictions.jsonl"
    pred_stats = build_predictions_jsonl(
        items,
        patches_dir=patches_dir,
        predictions_path=predictions_path,
        model_name=model_name,
    )
    print(
        f"[score] Wrote {pred_stats['total']} predictions "
        f"({pred_stats['non_empty']} non-empty) to {predictions_path}",
        file=sys.stderr,
        flush=True,
    )

    if not skip_pull and pred_stats["non_empty_ids"]:
        non_empty_set = set(pred_stats["non_empty_ids"])
        images = [
            resolve_instance_image(it, arch=docker_arch)
            for it in items
            if str(it["instance_id"]) in non_empty_set
        ]
        pulled = pull_images(
            images, platform=platform, max_workers=min(4, max_workers), docker_bin=docker_bin
        )
        if pulled.get("failed"):
            for line in swebench_pull.format_failures(pulled):
                print(line, file=sys.stderr, flush=True)
            raise RuntimeError(
                f"{len(pulled['failed'])} image(s) could not be pulled; scoring aborted"
            )

    report_dir.mkdir(parents=True, exist_ok=True)
    eval_cmd: list[str] = [
        swebench_python,
        "-m",
        "swebench.harness.run_evaluation",
        "--dataset_name",
        dataset_name,
        "--split",
        split,
        "--predictions_path",
        str(predictions_path),
        "--max_workers",
        str(max_workers),
        "--run_id",
        run_id,
        "--report_dir",
        str(report_dir),
    ]
    if instance_ids or limit is not None:
        eval_cmd.extend(["--instance_ids", *[str(it["instance_id"]) for it in items]])

    print(f"[score] Running: {' '.join(eval_cmd)}", file=sys.stderr, flush=True)
    subprocess.run(eval_cmd, check=True)

    managed_running = check_unstopped_containers(
        label_filter=MANAGED_BY_LABEL, docker_bin=docker_bin
    )
    expected_report = report_dir / f"{model_name}.{run_id}.json"
    return {
        "predictions": pred_stats,
        "report_path": str(expected_report),
        "report_exists": expected_report.is_file(),
        "managed_unstopped_containers": len(managed_running),
    }


def _count_events_turns(events_path: Path) -> int | None:
    if not events_path.is_file():
        return None
    turns = 0
    try:
        with events_path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if ev.get("event") in ("turn_start", "turn_end", "llm_request", "assistant_turn"):
                    turns += 1
        return turns if turns > 0 else None
    except OSError:
        return None


def summarize_run(
    *,
    label: str,
    batch_dir: Path | None = None,
    eval_json: Path | None = None,
    patches_dir: Path | None = None,
    selection_report: Path | None = None,
    extra_batch_dirs: Sequence[Path] = (),
) -> dict[str, Any]:
    """Collect comparable metrics from batch summary.json, selection_report.json, and eval JSON.

    Separates ``total_instances`` (true SWE-bench instance denominator) from
    ``total_samples`` (total batch manifest tasks across Best-of-N / ensembles)
    and aggregates Best-of-N cost transparently.
    """
    batch_dirs: list[Path] = []
    if batch_dir is not None:
        batch_dirs.append(batch_dir)
    for extra in extra_batch_dirs:
        if extra not in batch_dirs:
            batch_dirs.append(extra)

    summaries: list[dict[str, Any]] = []
    for bdir in batch_dirs:
        sp = bdir / "summary.json"
        if sp.is_file():
            summaries.append(json.loads(sp.read_text(encoding="utf-8")))
    summary = summaries[0] if len(summaries) == 1 else {}

    eval_data = (
        json.loads(eval_json.read_text(encoding="utf-8"))
        if (eval_json is not None and eval_json.is_file())
        else {}
    )

    sel_path = selection_report
    if sel_path is None and patches_dir is not None:
        candidate_sel = patches_dir / "selection_report.json"
        if candidate_sel.is_file():
            sel_path = candidate_sel
    sel_data = (
        json.loads(sel_path.read_text(encoding="utf-8"))
        if (sel_path is not None and sel_path.is_file())
        else {}
    )

    # Separate total_samples (total generated trajectories) from total_instances (true problem count).
    # Official SWE-bench subset eval JSONs record `total_instances=500` alongside `submitted_instances=24`,
    # so prefer selection_report / submitted_instances / single-batch manifest count over eval_data.total_instances.
    batch_manifest_sum = sum(int(s.get("total_manifest_tasks") or 0) for s in summaries)
    eval_subset_instances = eval_data.get("submitted_instances") or eval_data.get("total_instances")
    total_samples = int(
        sel_data.get("total_samples") or batch_manifest_sum or eval_subset_instances or 0
    )
    total_instances = int(
        sel_data.get("total_instances")
        or eval_data.get("submitted_instances")
        or (batch_manifest_sum if len(summaries) <= 1 else 0)
        or eval_data.get("total_instances")
        or 0
    )
    if total_instances == 0 and total_samples > 0:
        total_instances = total_samples

    samples_val: int | float = 1
    if sel_data.get("samples_per_instance"):
        raw_s = sel_data["samples_per_instance"]
        samples_val = int(raw_s) if float(raw_s).is_integer() else round(float(raw_s), 2)
    elif total_instances > 0 and total_samples > total_instances:
        ratio = total_samples / total_instances
        samples_val = int(round(ratio)) if abs(ratio - round(ratio)) < 1e-6 else round(ratio, 2)

    resolved_ids = eval_data.get("resolved_ids") or []
    resolved = len(resolved_ids)
    completed_non_empty = int(eval_data.get("completed_instances") or 0)
    if completed_non_empty == 0 and patches_dir is not None and patches_dir.is_dir():
        completed_non_empty = sum(
            1
            for p in patches_dir.glob("*.patch")
            if p.read_text(encoding="utf-8", errors="replace").strip()
        )

    precision = (resolved / completed_non_empty) if completed_non_empty > 0 else None
    resolved_rate = (resolved / total_instances) if total_instances > 0 else None

    # Aggregate wall_s, cost, and unstopped containers across all contributing batch summaries
    wall_vals = [float(s["wall_s"]) for s in summaries if s.get("wall_s") is not None]
    wall_s = round(sum(wall_vals), 3) if wall_vals else None

    cost_vals = [
        float(s["estimated_cost_usd"]) for s in summaries if s.get("estimated_cost_usd") is not None
    ]
    if cost_vals:
        est_cost: float | None = round(sum(cost_vals), 6)
    elif sel_data.get("aggregated_cost_usd") is not None:
        est_cost = round(float(sel_data["aggregated_cost_usd"]), 6)
    else:
        est_cost = None

    cost_per_task = (
        round(est_cost / total_instances, 6)
        if (est_cost is not None and total_instances > 0)
        else None
    )
    cost_per_resolved = (
        round(est_cost / resolved, 6) if (est_cost is not None and resolved > 0) else None
    )

    vm = summary.get("vllm_metrics") or {}
    unstopped_vals = [
        int((s.get("docker_cleanup") or {})["unstopped_containers"])
        for s in summaries
        if (s.get("docker_cleanup") or {}).get("unstopped_containers") is not None
    ]
    if sel_data.get("unstopped_containers") is not None:
        unstopped_vals.append(int(sel_data["unstopped_containers"]))
    unstopped_total: int | None = sum(unstopped_vals) if unstopped_vals else None

    return {
        "label": label,
        "total": total_instances,
        "total_instances": total_instances,
        "total_samples": total_samples,
        "samples": samples_val,
        "resolved": resolved,
        "resolved_rate": round(resolved_rate, 4) if resolved_rate is not None else None,
        "non_empty_patches": completed_non_empty,
        "patch_precision": round(precision, 4) if precision is not None else None,
        "batch_ok": sum(int(s.get("succeeded") or 0) for s in summaries) if summaries else None,
        "batch_failed": sum(int(s.get("failed") or 0) for s in summaries) if summaries else None,
        "batch_timed_out": sum(int(s.get("timed_out") or 0) for s in summaries)
        if summaries
        else None,
        "concurrency": summary.get("concurrency"),
        "docker_concurrency": summary.get("docker_concurrency"),
        "wall_s": wall_s,
        "estimated_cost_usd": est_cost,
        "cost_per_task_usd": cost_per_task,
        "cost_per_resolved_usd": cost_per_resolved,
        "apc_hit_rate": vm.get("apc_hit_rate"),
        "mtp_acceptance_rate": vm.get("mtp_acceptance_rate"),
        "num_preemptions": vm.get("num_preemptions"),
        "effective_output_tps": vm.get("effective_output_tps"),
        "unstopped_containers": unstopped_total,
    }


def format_comparison_markdown(rows: Sequence[Mapping[str, Any]]) -> str:
    """Format run summaries as a comparable Markdown table (Pass@1 vs Best-of-N / Host vs Docker)."""
    headers = [
        "Run",
        "Resolved",
        "Non-empty",
        "Precision",
        "Samples",
        "Wall (m)",
        "Conc (Docker)",
        "APC",
        "MTP",
        "Preempt",
        "TPS",
        "Est Cost",
        "$/Task",
        "$/Resolved",
        "Unstopped",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        total = r.get("total_instances") or r.get("total") or 0
        res = r.get("resolved") or 0
        res_pct = f"{(res / total) * 100:.1f}%" if total else "n/a"
        non_empty = r.get("non_empty_patches") or 0
        prec = (
            f"{r['patch_precision'] * 100:.1f}%" if r.get("patch_precision") is not None else "n/a"
        )
        s_val = r.get("samples", 1)
        samples_str = (
            f"Best-of-{s_val:g}" if isinstance(s_val, (int, float)) and s_val > 1 else "N=1"
        )
        wall = f"{r['wall_s'] / 60:.1f}" if r.get("wall_s") is not None else "n/a"
        conc = str(r.get("concurrency") or "n/a")
        if r.get("docker_concurrency") is not None:
            conc = f"{conc} ({r['docker_concurrency']})"
        apc = f"{r['apc_hit_rate'] * 100:.2f}%" if r.get("apc_hit_rate") is not None else "n/a"
        mtp = (
            f"{r['mtp_acceptance_rate'] * 100:.2f}%"
            if r.get("mtp_acceptance_rate") is not None
            else "n/a"
        )
        preempt = str(r["num_preemptions"]) if r.get("num_preemptions") is not None else "n/a"
        tps = (
            f"{r['effective_output_tps']:.1f}"
            if r.get("effective_output_tps") is not None
            else "n/a"
        )
        cost = (
            f"${r['estimated_cost_usd']:.4f}" if r.get("estimated_cost_usd") is not None else "n/a"
        )
        cpt = f"${r['cost_per_task_usd']:.4f}" if r.get("cost_per_task_usd") is not None else "n/a"
        cpr = (
            f"${r['cost_per_resolved_usd']:.4f}"
            if r.get("cost_per_resolved_usd") is not None
            else "n/a"
        )
        unstopped = (
            str(r["unstopped_containers"]) if r.get("unstopped_containers") is not None else "n/a"
        )
        lines.append(
            f"| {r['label']} | {res}/{total} ({res_pct}) | {non_empty}/{total} | {prec} | "
            f"{samples_str} | {wall} | {conc} | {apc} | {mtp} | {preempt} | {tps} | "
            f"{cost} | {cpt} | {cpr} | {unstopped} |"
        )
    return "\n".join(lines)


def cleanup_managed_containers(
    *,
    batch_id: str | None = None,
    dry_run: bool = False,
    docker_bin: str = "docker",
) -> dict[str, Any]:
    """Inspect and force-remove CommandInfer-managed containers FIRST, then managed networks."""
    label_filter = f"{DOCKER_BATCH_LABEL}={batch_id}" if batch_id else MANAGED_BY_LABEL
    listed = subprocess.run(
        [docker_bin, "ps", "-aq", "--filter", f"label={label_filter}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if listed.returncode != 0:
        raise RuntimeError(listed.stderr.strip() or f"docker ps failed (rc={listed.returncode})")

    ids = [line.strip() for line in listed.stdout.splitlines() if line.strip()]
    removed: list[str] = []
    if ids and not dry_run:
        subprocess.run([docker_bin, "rm", "-f", *ids], check=False, capture_output=True)
        removed = list(ids)

    remaining_running = check_unstopped_containers(label_filter=label_filter, docker_bin=docker_bin)

    # Strictly sweep managed Docker networks AFTER containers are removed.
    net_res = cleanup_managed_docker_networks(
        label_filter,
        dry_run=dry_run,
        docker_bin=docker_bin,
    )
    return {
        "label_filter": label_filter,
        "found_containers": ids,
        "removed_containers": removed,
        "unstopped_containers": len(remaining_running),
        "found_networks": list(net_res.get("found_networks") or []),
        "swept_network_ids": list(net_res.get("swept_network_ids") or []),
        "leftover_networks": list(net_res.get("leftover_networks") or []),
        "dry_run": dry_run,
    }


def _parse_csv_ids(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    return parts or None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CommandInfer SWE-bench evaluation pipeline (Host and Docker modes)."
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    # prepare
    p_prep = sub.add_parser(
        "prepare",
        help="Prepare prompts, config.toml, and a commandinfer batch tasks.jsonl manifest.",
    )
    p_prep.add_argument(
        "--dataset", required=True, type=Path, help="Path to SWE-bench JSONL dataset."
    )
    p_prep.add_argument(
        "--mode",
        choices=("docker", "host"),
        required=True,
        help="Execution mode for generated tasks.jsonl.",
    )
    p_prep.add_argument(
        "--eval-root", required=True, type=Path, help="Evaluation working root directory."
    )
    p_prep.add_argument(
        "--run-name", required=True, help="Unique run identifier (used for output dirs/files)."
    )
    p_prep.add_argument(
        "--commandagent-bin",
        required=True,
        type=Path,
        help="Path to commandagent binary (x86_64-unknown-linux-musl for docker mode).",
    )
    p_prep.add_argument(
        "--worktrees-dir",
        type=Path,
        default=None,
        help="Directory of per-instance git worktrees (required for host mode; optional for docker --mount-worktree).",
    )
    p_prep.add_argument(
        "--mount-worktree",
        action="store_true",
        help="In docker mode, bind-mount each worktree at /testbed instead of using the image's /testbed.",
    )
    p_prep.add_argument(
        "--preset", default=DEFAULT_PRESET, help=f"CommandAgent preset (default: {DEFAULT_PRESET})."
    )
    p_prep.add_argument("--context-budget", type=int, default=65536)
    p_prep.add_argument("--num-predict", type=int, default=16384)
    p_prep.add_argument("--max-iterations", type=int, default=40)
    p_prep.add_argument("--chat-timeout-secs", type=int, default=600)
    p_prep.add_argument(
        "--execution-mode",
        choices=EXECUTION_MODES,
        default=DEFAULT_EXECUTION_MODE,
        help=(
            "CommandAgent action mode: 'prompt' (default minimal-loop), "
            "'plan-run' (StepPlan), or 'ultra-plan-run' (UltraPlan planner + execution)."
        ),
    )
    p_prep.add_argument(
        "--planner-model",
        default=None,
        help="Optional planner_model written into config.toml (defaults to ${COMMANDINFER_MODEL} for plan modes).",
    )
    p_prep.add_argument(
        "--step-wall-clock-cap-secs",
        type=int,
        default=None,
        help="Optional step_wall_clock_cap_secs written into config.toml.",
    )
    p_prep.add_argument(
        "--reasoning-effort",
        default=None,
        help="Optional COMMANDAGENT_COMPATIBLE_REASONING_EFFORT value (e.g. medium for Qwen3.8, high for Qwen4).",
    )
    p_prep.add_argument("--task-timeout", type=float, default=1800.0)
    p_prep.add_argument("--docker-platform", default=DEFAULT_PLATFORM)
    p_prep.add_argument("--docker-arch", default="x86_64")
    p_prep.add_argument(
        "--docker-cpus",
        type=float,
        default=None,
        help="Optional Docker --cpus limit per container.",
    )
    p_prep.add_argument(
        "--docker-memory",
        default=None,
        help="Optional Docker --memory limit per container (e.g. 4g).",
    )
    p_prep.add_argument(
        "--isolate-network",
        action="store_true",
        help=(
            "Enable kernel-level outbound network isolation (--internal Docker network + "
            "single-endpoint vLLM proxy sidecar) for --mode docker tasks."
        ),
    )
    p_prep.add_argument(
        "--allow-local-upstream",
        action="store_true",
        help="Allow loopback/host.docker.internal upstream in isolated proxy sidecar (for local oMLX/Ollama testing).",
    )
    p_prep.add_argument(
        "--proxy-image",
        default=None,
        help=f"Optional override for vLLM proxy sidecar image (default: {DEFAULT_PROXY_IMAGE}).",
    )
    p_prep.add_argument(
        "--instance-ids", default=None, help="Comma-separated subset of instance_ids."
    )
    p_prep.add_argument(
        "--limit", type=int, default=None, help="Optional limit to first N instances."
    )
    p_prep.add_argument(
        "--python-bin", default=sys.executable, help="Python executable used inside tasks.jsonl."
    )
    p_prep.add_argument(
        "--tasks-out",
        type=Path,
        default=None,
        help="Optional explicit output path for tasks.jsonl.",
    )
    p_prep.add_argument("--overwrite-prompts", action="store_true")
    p_prep.add_argument(
        "--prompt-style",
        choices=PROMPT_STYLES,
        default=DEFAULT_PROMPT_STYLE,
        help=(
            "Task prompt style: 'minimal' (default 6-line baseline) or 'thorough' "
            "(adds sibling-path search and end-to-end public API/CLI verification checks)."
        ),
    )
    p_prep.add_argument(
        "--network-notice",
        action="store_true",
        help=(
            "Add one prompt line saying the environment has no network access (default: off). "
            "Requires --isolate-network or --extra-arg=--offline so the statement is true. "
            "Prompts go to a separate prompts_<mode>[_<style>]_netnotice directory. A prompt "
            "change: runs with and without it are not strictly comparable for small differences."
        ),
    )
    p_prep.add_argument(
        "--samples",
        type=int,
        default=1,
        help=(
            "Number of parallel Best-of-N samples per instance_id (default: 1; "
            "values > 1 require --mode docker without --mount-worktree)."
        ),
    )
    p_prep.add_argument(
        "--sample-prompt-styles",
        default=None,
        help="Optional comma-separated prompt styles cycled across samples 1..N (e.g. minimal,thorough).",
    )
    p_prep.add_argument(
        "--sample-reasoning-efforts",
        default=None,
        help="Optional comma-separated reasoning efforts cycled across samples 1..N (e.g. medium,high).",
    )
    p_prep.add_argument(
        "--retry-empty-patch",
        type=int,
        default=0,
        metavar="N",
        help=(
            "Retry a task up to N times in a new container when its patch is empty and the "
            "attempt ended by itself after at least one model call (default: 0, no retry). "
            "Docker mode only; not with --mount-worktree or --samples > 1. --container-timeout "
            "stays the per-attempt limit (task timeout - 15s) and the batch timeout_s becomes "
            "(1 + N) * --task-timeout. A run with N > 0 is not a plain Pass@1 run: report it as "
            "'Pass@1 with empty-patch retry' together with the number of retried tasks."
        ),
    )
    p_prep.add_argument(
        "--skip-clean-check", action="store_true", help="Skip host worktree cleanliness check."
    )
    p_prep.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        help=(
            "Additional argument forwarded to commandagent via swebench_task_runner.py "
            "(repeatable; use --extra-arg=--flag for values starting with '-', e.g. --extra-arg=--offline)."
        ),
    )

    # pull
    p_pull = sub.add_parser("pull", help="Pre-pull official SWE-bench Docker images in parallel.")
    p_pull.add_argument("--dataset", required=True, type=Path)
    p_pull.add_argument("--instance-ids", default=None)
    p_pull.add_argument("--limit", type=int, default=None)
    p_pull.add_argument("--platform", default=DEFAULT_PLATFORM)
    p_pull.add_argument("--docker-arch", default="x86_64")
    p_pull.add_argument("--workers", type=int, default=4)
    p_pull.add_argument(
        "--isolate-network",
        "--include-proxy-image",
        dest="include_proxy_image",
        action="store_true",
        help=f"Also pre-pull the native-architecture vLLM proxy sidecar image (default: {DEFAULT_PROXY_IMAGE}).",
    )
    p_pull.add_argument(
        "--proxy-image",
        default=None,
        help="Explicit native-architecture vLLM proxy sidecar image to pre-pull (implies --include-proxy-image).",
    )
    p_pull.add_argument(
        "--docker-bin", default="docker", help="Docker CLI executable (default: docker)."
    )
    p_pull.add_argument(
        "--preflight-only",
        action="store_true",
        help="Print the preflight figures (missing images, space, Docker Hub allowance) as JSON and exit.",
    )
    p_pull.add_argument(
        "--no-preflight",
        action="store_true",
        help="Skip the preflight checks (space and Docker Hub allowance) and pull directly.",
    )
    p_pull.add_argument(
        "--force",
        action="store_true",
        help="Pull even when the preflight estimates that the images do not fit.",
    )
    p_pull.add_argument(
        "--avg-image-gb",
        type=float,
        default=None,
        help=(
            "Average unique size of one image in GB for the space estimate (default: mean of local "
            f"SWE-bench images, else {swebench_pull.DEFAULT_AVG_IMAGE_GB:g}); multiplied by "
            f"{swebench_pull.CONTAINERD_OVERHEAD} for the containerd image store."
        ),
    )
    p_pull.add_argument(
        "--free-gb",
        type=float,
        default=None,
        help="Free space of Docker's data root in GB, when it cannot be read (e.g. remote daemon).",
    )
    p_pull.add_argument(
        "--pull-limit",
        type=int,
        default=None,
        help=(
            "Docker Hub pulls allowed per window (default: from the registry's rate-limit headers "
            f"via an anonymous probe that uses no pull; else {swebench_pull.ANON_PULL_LIMIT} when not "
            f"logged in, {swebench_pull.AUTH_PULL_LIMIT} when logged in)."
        ),
    )
    p_pull.add_argument(
        "--pull-window-hours",
        type=float,
        default=None,
        help="Length of the Docker Hub allowance window in hours (default: from the probe, else 6).",
    )
    p_pull.add_argument(
        "--no-registry-probe",
        action="store_true",
        help="Do not contact Docker Hub for the rate-limit headers; use the documented defaults.",
    )
    p_pull.add_argument(
        "--max-retries",
        type=int,
        default=swebench_pull.DEFAULT_MAX_RETRIES,
        help=f"Retries per image after HTTP 429 (default: {swebench_pull.DEFAULT_MAX_RETRIES}).",
    )
    p_pull.add_argument(
        "--rate-limit-wait",
        type=float,
        default=swebench_pull.DEFAULT_RATE_LIMIT_WAIT_S,
        help=(
            "First wait in seconds after HTTP 429; doubles on each further 429 up to 30 min and is "
            f"shared by all workers (default: {swebench_pull.DEFAULT_RATE_LIMIT_WAIT_S:g})."
        ),
    )
    p_pull.add_argument(
        "--max-rate-limit-wait",
        type=float,
        default=None,
        help=(
            "Total seconds to wait through rate limiting before stopping with a time to resume "
            "(default: one allowance window, from the probe or 6 h)."
        ),
    )

    # select
    p_sel = sub.add_parser(
        "select",
        help="Run 4-stage zero-leakage patch selection over --samples N or multi-run --candidate-dir sets.",
    )
    p_sel.add_argument(
        "--dataset",
        required=True,
        type=Path,
        help="SWE-bench JSONL dataset (only instance_id/image read).",
    )
    p_sel.add_argument(
        "--out-patches-dir",
        required=True,
        type=Path,
        help="Output directory for selected <instance_id>.patch files.",
    )
    p_sel.add_argument(
        "--samples-dir",
        type=Path,
        default=None,
        help="Single-batch Best-of-N samples directory (e.g. patches_<run>/samples).",
    )
    p_sel.add_argument(
        "--runs-dir",
        type=Path,
        default=None,
        help="Optional single-batch runs directory containing <iid>__s<k>/events.jsonl.",
    )
    p_sel.add_argument(
        "--batch-dir",
        type=Path,
        default=None,
        help="Optional single-batch output directory containing summary.json and results.jsonl.",
    )
    p_sel.add_argument(
        "--candidate-dir",
        action="append",
        default=[],
        help="Repeatable multi-run candidate spec: '[label=]patches_dir[:runs_dir[:batch_dir]]'.",
    )
    p_sel.add_argument(
        "--report-out",
        type=Path,
        default=None,
        help="Output path for selection_report.json (default: <out-patches-dir>/selection_report.json).",
    )
    p_sel.add_argument(
        "--verify-docker",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run Stage 1-3 Docker (--network none) verification (use --no-verify-docker for instant metadata-only mode).",
    )
    p_sel.add_argument(
        "--keep-test-patch",
        action="store_true",
        help="Emit full raw candidate patch instead of stripping test_patch/doc_patch (default strips them for clean scoring).",
    )
    p_sel.add_argument("--max-workers", type=int, default=4)
    p_sel.add_argument("--cmd-timeout", type=float, default=DEFAULT_CMD_TIMEOUT)
    p_sel.add_argument("--platform", default=DEFAULT_PLATFORM)
    p_sel.add_argument("--docker-arch", default="x86_64")
    p_sel.add_argument("--docker-cpus", type=float, default=DEFAULT_VERIFY_CPUS)
    p_sel.add_argument("--docker-memory", default=DEFAULT_VERIFY_MEMORY)
    p_sel.add_argument("--instance-ids", default=None)
    p_sel.add_argument("--limit", type=int, default=None)

    # score
    p_score = sub.add_parser(
        "score", help="Build predictions.jsonl and run official swebench Docker evaluation."
    )
    p_score.add_argument("--dataset", required=True, type=Path)
    p_score.add_argument("--patches-dir", required=True, type=Path)
    p_score.add_argument(
        "--model-name", required=True, help="model_name_or_path written into predictions.jsonl."
    )
    p_score.add_argument("--run-id", required=True, help="SWE-bench evaluation --run_id.")
    p_score.add_argument("--report-dir", required=True, type=Path)
    p_score.add_argument(
        "--swebench-python",
        default=sys.executable,
        help="Python executable with swebench installed (e.g. <eval-root>/.venv/bin/python).",
    )
    p_score.add_argument("--dataset-name", default="SWE-bench/SWE-bench_Verified")
    p_score.add_argument("--split", default="test")
    p_score.add_argument("--max-workers", type=int, default=6)
    p_score.add_argument("--instance-ids", default=None)
    p_score.add_argument("--limit", type=int, default=None)
    p_score.add_argument("--platform", default=DEFAULT_PLATFORM)
    p_score.add_argument("--docker-arch", default="x86_64")
    p_score.add_argument("--skip-pull", action="store_true")

    # compare
    p_cmp = sub.add_parser(
        "compare", help="Compare Host vs. Docker (or multi-model) evaluation runs."
    )
    p_cmp.add_argument(
        "--run",
        action="append",
        required=True,
        help="Run spec: 'label=batch_dir[,batch_dir2][:eval_json[:patches_dir[:selection_report]]]' (repeatable).",
    )
    p_cmp.add_argument(
        "--json", action="store_true", dest="as_json", help="Print JSON instead of Markdown."
    )

    # analyze
    p_an = sub.add_parser(
        "analyze",
        help="Analyze repeated runs: per-task k of N, paired comparisons, mechanism counts, isolation audit.",
    )
    p_an.add_argument(
        "--run",
        action="append",
        default=[],
        help=(
            "Run spec 'label=A1,group=A,batch=DIR[,batch=DIR2],runs=DIR,eval=EVAL_JSON,reports=DIR' "
            "(repeatable; repeat batch= for a run split over several batch directories)."
        ),
    )
    p_an.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help='JSON manifest: {"runs": [{"label", "group", "batch_dirs", "runs_dir", "eval_json", "reports_dir"}]}.',
    )
    p_an.add_argument(
        "--compare",
        action="append",
        default=[],
        help="Paired comparison 'A:B' of two run labels or two group tags (repeatable).",
    )
    p_an.add_argument(
        "--exclude-ids",
        action="append",
        type=Path,
        default=[],
        help="File of instance ids (one per line); figures are also shown without them (repeatable).",
    )
    p_an.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional dataset JSONL defining the task set (default: union of submitted and started tasks).",
    )
    p_an.add_argument(
        "--per-task",
        choices=("all", "flaky", "none"),
        default="all",
        help="Rows of the per-task table in Markdown output (default: all).",
    )
    p_an.add_argument(
        "--json", action="store_true", dest="as_json", help="Print JSON instead of Markdown."
    )
    p_an.add_argument(
        "--json-out", type=Path, default=None, help="Also write the JSON report to this path."
    )

    # cleanup
    p_cln = sub.add_parser(
        "cleanup", help="Inspect or force-remove CommandInfer-managed SWE-bench containers."
    )
    p_cln.add_argument(
        "--batch-id", default=None, help="Optional specific COMMANDINFER_BATCH_ID to sweep."
    )
    p_cln.add_argument(
        "--dry-run", action="store_true", help="List matching containers without removing them."
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.subcommand == "prepare":
        if args.retry_empty_patch > 0 and (args.mode != "docker" or args.mount_worktree):
            parser.error(
                "--retry-empty-patch > 0 is only supported with --mode docker without "
                "--mount-worktree: the retry would start in the worktree the first attempt left behind"
            )
        info = prepare_run(
            dataset_path=args.dataset,
            mode=args.mode,
            eval_root=args.eval_root,
            run_name=args.run_name,
            commandagent_bin=args.commandagent_bin,
            worktrees_dir=args.worktrees_dir,
            mount_worktree=args.mount_worktree,
            preset=args.preset,
            context_budget=args.context_budget,
            num_predict=args.num_predict,
            max_iterations=args.max_iterations,
            chat_timeout_secs=args.chat_timeout_secs,
            execution_mode=args.execution_mode,
            planner_model=args.planner_model,
            step_wall_clock_cap_secs=args.step_wall_clock_cap_secs,
            reasoning_effort=args.reasoning_effort,
            task_timeout=args.task_timeout,
            docker_platform=args.docker_platform,
            docker_arch=args.docker_arch,
            docker_cpus=args.docker_cpus,
            docker_memory=args.docker_memory,
            isolate_network=args.isolate_network,
            allow_local_upstream=args.allow_local_upstream,
            proxy_image=args.proxy_image,
            instance_ids=_parse_csv_ids(args.instance_ids),
            limit=args.limit,
            python_bin=args.python_bin,
            tasks_out=args.tasks_out,
            overwrite_prompts=args.overwrite_prompts,
            prompt_style=args.prompt_style,
            network_notice=args.network_notice,
            samples=args.samples,
            sample_prompt_styles=_parse_csv_ids(args.sample_prompt_styles),
            sample_reasoning_efforts=_parse_csv_ids(args.sample_reasoning_efforts),
            verify_clean_worktrees=not args.skip_clean_check,
            extra_commandagent_args=args.extra_arg,
            retry_empty_patch=args.retry_empty_patch,
        )
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return 0

    if args.subcommand == "pull":
        items = load_dataset_items(
            args.dataset,
            instance_ids=_parse_csv_ids(args.instance_ids),
            limit=args.limit,
        )
        images = [resolve_instance_image(it, arch=args.docker_arch) for it in items]
        pull_proxy_img = args.proxy_image or (
            DEFAULT_PROXY_IMAGE if args.include_proxy_image else None
        )
        window_s: float = swebench_pull.DEFAULT_PULL_WINDOW_S
        if not args.no_preflight or args.preflight_only:
            pre = swebench_pull.preflight(
                images,
                proxy_image=pull_proxy_img,
                docker_bin=args.docker_bin,
                avg_image_gb=args.avg_image_gb,
                free_gb=args.free_gb,
                pull_limit=args.pull_limit,
                pull_window_s=args.pull_window_hours * 3600 if args.pull_window_hours else None,
                probe=not args.no_registry_probe,
            )
            if pre["missing"] or args.preflight_only:
                for line in swebench_pull.format_preflight(pre):
                    print(line, file=sys.stderr, flush=True)
            if args.preflight_only:
                print(json.dumps(pre, indent=2, ensure_ascii=False))
                return 1 if pre.get("space_short") else 0
            if pre.get("space_short") and not args.force:
                return 1
            if pre.get("pull_window_hours"):
                window_s = float(pre["pull_window_hours"]) * 3600
        stats = pull_images(
            images,
            platform=args.platform,
            max_workers=args.workers,
            docker_bin=args.docker_bin,
            proxy_image=pull_proxy_img,
            max_retries=args.max_retries,
            rate_limit_wait_s=args.rate_limit_wait,
            max_rate_limit_wait_s=args.max_rate_limit_wait
            if args.max_rate_limit_wait is not None
            else window_s,
        )
        print(json.dumps(stats, indent=2))
        if stats.get("failed"):
            for line in swebench_pull.format_failures(stats):
                print(line, file=sys.stderr, flush=True)
            return 1
        return 0

    if args.subcommand == "select":
        sources = [
            parse_candidate_dir_spec(spec, index=idx)
            for idx, spec in enumerate(args.candidate_dir, start=1)
        ]
        report = select_patches(
            dataset_path=args.dataset,
            out_patches_dir=args.out_patches_dir,
            samples_dir=args.samples_dir,
            runs_dir=args.runs_dir,
            batch_dir=args.batch_dir,
            candidate_sources=sources,
            report_out=args.report_out,
            verify_docker=args.verify_docker,
            keep_test_patch=args.keep_test_patch,
            max_workers=args.max_workers,
            cmd_timeout=args.cmd_timeout,
            platform=args.platform,
            docker_arch=args.docker_arch,
            docker_cpus=args.docker_cpus,
            docker_memory=args.docker_memory,
            instance_ids=_parse_csv_ids(args.instance_ids),
            limit=args.limit,
        )
        summary_out = {k: v for k, v in report.items() if k != "instances"}
        print(json.dumps(summary_out, indent=2, ensure_ascii=False))
        return 0 if report["unstopped_containers"] == 0 else 1

    if args.subcommand == "score":
        res = score_predictions(
            dataset_path=args.dataset,
            patches_dir=args.patches_dir,
            model_name=args.model_name,
            run_id=args.run_id,
            report_dir=args.report_dir,
            swebench_python=args.swebench_python,
            dataset_name=args.dataset_name,
            split=args.split,
            max_workers=args.max_workers,
            instance_ids=_parse_csv_ids(args.instance_ids),
            limit=args.limit,
            platform=args.platform,
            docker_arch=args.docker_arch,
            skip_pull=args.skip_pull,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.subcommand == "compare":
        rows = []
        for spec in args.run:
            if "=" not in spec:
                parser.error(
                    "Invalid --run spec (expected label=batch_dir[,batch_dir2][:eval_json[:patches_dir[:selection_report]]]): "
                    f"{spec!r}"
                )
            label, rest = spec.split("=", 1)
            parts = rest.split(":")
            batch_part = parts[0].strip() if parts else ""
            batch_list = [Path(p.strip()) for p in batch_part.split(",") if p.strip()]
            batch_dir = batch_list[0] if batch_list else None
            extra_batches = batch_list[1:] if len(batch_list) > 1 else []
            eval_json = Path(parts[1]) if len(parts) >= 2 and parts[1].strip() else None
            patches_dir = Path(parts[2]) if len(parts) >= 3 and parts[2].strip() else None
            sel_report = Path(parts[3]) if len(parts) >= 4 and parts[3].strip() else None
            rows.append(
                summarize_run(
                    label=label,
                    batch_dir=batch_dir,
                    eval_json=eval_json,
                    patches_dir=patches_dir,
                    selection_report=sel_report,
                    extra_batch_dirs=extra_batches,
                )
            )
        if args.as_json:
            print(json.dumps(rows, indent=2, ensure_ascii=False))
        else:
            print(format_comparison_markdown(rows))
        return 0

    if args.subcommand == "analyze":
        try:
            specs = [swebench_analyze.parse_run_spec(spec) for spec in args.run]
            if args.manifest is not None:
                specs.extend(swebench_analyze.load_run_manifest(args.manifest))
            if not specs:
                parser.error("analyze needs at least one --run or a --manifest")
            report = swebench_analyze.analyze(
                specs,
                compares=args.compare,
                exclude_files=args.exclude_ids,
                dataset_ids=(
                    swebench_analyze.load_dataset_ids(args.dataset)
                    if args.dataset is not None
                    else None
                ),
            )
        except ValueError as exc:
            parser.error(str(exc))
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(
                json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        if args.as_json:
            print(json.dumps(report, indent=2, ensure_ascii=False))
        else:
            print(swebench_analyze.format_analysis_markdown(report, per_task=args.per_task))
        return 0

    if args.subcommand == "cleanup":
        res = cleanup_managed_containers(batch_id=args.batch_id, dry_run=args.dry_run)
        print(json.dumps(res, indent=2))
        ok = res["unstopped_containers"] == 0 and len(res.get("leftover_networks") or []) == 0
        return 0 if ok else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
