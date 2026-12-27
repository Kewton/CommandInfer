"""``commandinfer queue`` subcommands and validation (Phase 1b)."""

from __future__ import annotations

import argparse
import codecs
import json
import math
import os
import re
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from commandinfer.adapters import adapter_names
from commandinfer.adapters.commandagent import COMMANDAGENT_EXECUTION_MODES
from commandinfer.config import load_model_config
from commandinfer.contracts.agent_result import parse_result_json
from commandinfer.jobqueue import export_terminal_bench
from commandinfer.jobqueue import import_terminal_bench as terminal_bench
from commandinfer.jobqueue import prepare_terminal_bench
from commandinfer.jobqueue.apply import (
    ApplyAfterWriteError,
    ApplyDeniedError,
    ApplyError,
    ApplyPreconditionError,
    PatchInspectionError,
    apply_job,
    inspect_patch_bytes,
    read_artifact_bytes,
)
from commandinfer.jobqueue.concurrency import model_config_name
from commandinfer.jobqueue.drain import (
    BILLED_PROVIDERS,
    DrainConfigError,
    DrainExecutionError,
    resolve_drain_provider,
    run_drain,
)
from commandinfer.jobqueue.export_swebench import export_run
from commandinfer.jobqueue.import_swebench import (
    AGENT_ENV_NAMES,
    DEFAULT_PLATFORM,
    PROMPT_STYLES,
    AgentSettings,
    build_job_fields,
    check_agent_binary,
    check_agent_env,
    check_extra_args,
    inspect_images,
    load_tasks,
    read_instance_ids,
    register_jobs,
    valid_name,
)
from commandinfer.jobqueue.lock import (
    QueueLock,
    QueueLockError,
    QueuePathError,
    QueuePaths,
    resolve_queue_paths,
)
from commandinfer.jobqueue.policy import (
    DATA_POLICIES,
    PACKAGE_REGISTRIES,
    check_agent_network,
    load_destination_registry,
    resolve_import_policy,
)
from commandinfer.jobqueue.provider_session import (
    DEFAULT_MAX_CONSECUTIVE_ERRORS,
    DEFAULT_MAX_RUNTIME_SECONDS,
    DEFAULT_TERMINATION_GRACE_SECONDS,
    MIN_TERMINATION_GRACE_SECONDS,
    LaunchOptions,
)
from commandinfer.jobqueue.store import (
    AGENT_BIN_MODES,
    AGENT_CONFIG_MODES,
    JOB_STATUSES,
    RECONCILE_POLICIES,
    ConflictError,
    InvalidTransitionError,
    JobNotFoundError,
    JobRecord,
    PolicyViolationError,
    QueueStoreError,
    SqliteQueueStore,
)
from commandinfer.providers.base import (
    MANAGEMENT_SECRET_ENV_NAMES,
    ProviderConfigError,
    validate_inference_key_value,
)
from commandinfer.providers.loader import reset_loaded_python_providers
from commandinfer.providers.registry import (
    registered_secret_env_names,
    reset_definition_warnings,
)
from commandinfer.runners.base import RunnerUnavailableError
from commandinfer.runners.harbor import HARBOR_OPTION
from commandinfer.runners.local_repo import (
    ARTIFACT_AGENT_LOG_FILENAME,
    ARTIFACT_RESULT_FILENAME,
    ARTIFACT_VERIFY_LOG_FILENAME,
    FULL_SHA_RE,
    JOB_OVERRIDABLE_ENV_NAMES,
    resolve_base_sha,
)
from commandinfer.vllm_proxy import DEFAULT_PROXY_IMAGE

_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_FORBIDDEN_ENV_PREFIXES = ("COMMANDINFER_", "GIT_", "KEV_")
_QUEUE_SUBCOMMANDS = (
    "add",
    "import",
    "import-swebench",
    "export-swebench",
    "prepare-terminal-bench",
    "import-terminal-bench",
    "export-terminal-bench",
    "status",
    "list",
    "show",
    "logs",
    "drain",
    "apply",
    "retry",
    "cancel",
)


class QueueCliError(RuntimeError):
    """Validation error for queue CLI inputs (exit 2)."""

    exit_code = 2


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer value: {value!r}") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"value must be a positive integer, got {parsed}")
    return parsed


def _non_negative_int(value: str) -> int:
    return 0 if value.strip() == "0" else _positive_int(value)


def _non_negative_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid number: {value!r}") from exc
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError(f"value must be a finite number of 0 or more: {value!r}")
    return parsed


def _positive_float(value: str) -> float:
    parsed = _non_negative_float(value)
    if parsed == 0:
        raise argparse.ArgumentTypeError("value must be higher than 0")
    return parsed


def _error(command: str | None, message: str) -> None:
    prefix = f"[queue {command}]" if command else "[queue]"
    print(f"{prefix} ERROR: {message}", file=sys.stderr)


def _warning(command: str, message: str) -> None:
    print(f"[queue {command}] WARNING: {message}", file=sys.stderr)


def _reset_caches() -> None:
    reset_definition_warnings()
    reset_loaded_python_providers()


def _has_option(parser: argparse.ArgumentParser, option: str) -> bool:
    return any(option in action.option_strings for action in parser._actions)


def _add_common_db(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--db",
        default=None,
        help="Path to the queue database (default: .commandinfer/queue.db or COMMANDINFER_QUEUE_DB).",
    )


def _locate_queue_subcommand(argv: Sequence[str]) -> tuple[str | None, int]:
    index = 0
    while index < len(argv):
        token = argv[index]
        if token in ("-h", "--help"):
            return None, index
        if token == "--db":
            index += 2
            continue
        if token.startswith("--db="):
            index += 1
            continue
        if token.startswith("-"):
            return None, index
        if token in _QUEUE_SUBCOMMANDS:
            return token, index
        return None, index
    return None, index


def _scan_provider_option(argv: Sequence[str]) -> tuple[str | None, str | None]:
    values: list[str] = []
    index = 0
    while index < len(argv):
        token = argv[index]
        if token == "--":
            break
        if token == "--provider":
            if index + 1 >= len(argv) or argv[index + 1].startswith("-"):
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


# Options of a billed instance: (attribute, option). Without billing there is nothing to
# spend, so a budget is only ignored with a warning. The others are refused: a limit that
# does not work must not look as if it did.
_BUDGET_OPTIONS = (
    ("max_budget_usd", "--max-budget-usd"),
    ("fixed_cost_usd", "--fixed-cost-usd"),
)
_BILLED_ONLY_OPTIONS = (
    ("max_runtime", "--max-runtime"),
    ("idle_timeout", "--idle-timeout"),
    ("max_consecutive_errors", "--max-consecutive-errors"),
    ("termination_grace_seconds", "--termination-grace-seconds"),
    ("timeout", "--timeout"),
    ("gpu", "--gpu"),
    ("max_model_len", "--max-model-len"),
    ("max_num_seqs", "--max-num-seqs"),
)


def _add_billing_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the options of a billed provider. Without a value they stay None."""
    group = parser.add_argument_group("billed provider (runpod)")
    options: tuple[tuple[str, Any, str], ...] = (
        (
            "--max-runtime",
            _positive_int,
            "Seconds from the create request until the pod must be gone, including the "
            f"termination grace (default: {DEFAULT_MAX_RUNTIME_SECONDS}).",
        ),
        (
            "--max-budget-usd",
            _positive_float,
            "Budget in USD, turned into time at the highest rate of the candidate GPUs; the "
            "shorter of this and --max-runtime applies.",
        ),
        (
            "--fixed-cost-usd",
            _non_negative_float,
            "Costs that do not depend on time, taken from the budget first (default: 0).",
        ),
        (
            "--termination-grace-seconds",
            _positive_int,
            "Time kept inside the limit to terminate the pod and confirm that it is gone "
            f"(default: {DEFAULT_TERMINATION_GRACE_SECONDS}; at least "
            f"{MIN_TERMINATION_GRACE_SECONDS}).",
        ),
        (
            "--idle-timeout",
            _positive_int,
            "Stop when the pod is ready but no attempt has run for this many seconds "
            "(default: off).",
        ),
        (
            "--max-consecutive-errors",
            _non_negative_int,
            "Stop after this many attempts in a row that failed or must be tried again "
            f"(0 disables; default: {DEFAULT_MAX_CONSECUTIVE_ERRORS}).",
        ),
        ("--gpu", str, "GPU type (default: hardware.recommended_gpu of the model config)."),
        (
            "--timeout",
            _positive_int,
            "Seconds to wait for the model (default: runtime.startup_timeout_seconds).",
        ),
        ("--max-model-len", _positive_int, "Override vllm.max_model_len of the model config."),
        ("--max-num-seqs", _positive_int, "Override vllm.max_num_seqs of the model config."),
    )
    for option, option_type, text in options:
        if not _has_option(parser, option):
            group.add_argument(option, type=option_type, default=None, help=text)


def _add_image_job_arguments(parser: argparse.ArgumentParser, note: str = "") -> None:
    parser.add_argument(
        "--agent-bin-host-path",
        default=None,
        help=(
            "Agent binary on this host, mounted read-only (image jobs and Harbor tasks only)."
            f"{note}"
        ),
    )
    parser.add_argument(
        "--agent-bin-path",
        default=None,
        help=f"Agent binary inside the image (image jobs and Harbor tasks only).{note}",
    )
    parser.add_argument(
        "--base-sha",
        default=None,
        help=(
            "Full SHA of the commit that the image has checked out; the patch is the "
            f"difference to it (image jobs only).{note}"
        ),
    )


def _add_benchmark_job_arguments(
    parser: argparse.ArgumentParser, defaults: AgentSettings, *limits: tuple[str, int, str]
) -> None:
    """Add what every benchmark import asks about CommandAgent and the jobs."""
    parser.add_argument("--docker-platform", default=DEFAULT_PLATFORM)
    parser.add_argument("--reasoning-effort", default=defaults.reasoning_effort)
    for option, value, text in (
        ("--context-budget", defaults.context_budget, "context_budget in config.toml"),
        ("--num-predict", defaults.num_predict, "num_predict in config.toml"),
        ("--max-iterations", defaults.max_iterations, "Iteration limit of the agent"),
        ("--chat-timeout-secs", defaults.chat_timeout_secs, "Limit of one model response"),
        *limits,
    ):
        parser.add_argument(
            option, type=_positive_int, default=value, help=f"{text} (default: {value})."
        )
    parser.add_argument(
        "--execution-mode", choices=COMMANDAGENT_EXECUTION_MODES, default=defaults.execution_mode
    )
    parser.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        metavar="ARG",
        help=(
            "Additional argument for CommandAgent (repeatable, order is kept; write "
            "--extra-arg=--flag for values starting with '-'). Does not change the prompt."
        ),
    )
    parser.add_argument(
        "--agent-env",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help=(
            "CommandAgent setting for the environment of every task (repeatable); the export "
            f"records it in summary.json. Names: {', '.join(AGENT_ENV_NAMES)}."
        ),
    )
    parser.add_argument("--data-policy", choices=DATA_POLICIES, default="local_only")
    parser.add_argument("--approved-destination", action="append", default=[], metavar="ID")
    parser.add_argument("--priority", type=int, default=0)
    parser.add_argument(
        "--max-attempts", type=_positive_int, default=1, help="Default: 1, no retry."
    )


def _add_task_selection(parser: argparse.ArgumentParser) -> None:
    ids = parser.add_mutually_exclusive_group()
    ids.add_argument("--task-ids", default=None, help="Comma-separated task ids.")
    ids.add_argument(
        "--task-ids-file",
        type=Path,
        default=None,
        help="File with one task id per line (# starts a comment).",
    )
    parser.add_argument(
        "--limit",
        type=_positive_int,
        default=None,
        help="Only the first N selected tasks in the order of their ids, excluded ones not counted.",
    )


def _add_terminal_bench_parsers(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "prepare-terminal-bench",
        help="Build or pull the local images of Terminal-Bench 4.1 tasks.",
        description=(
            "Build the images of the selected Terminal-Bench 4.1 tasks from an unchanged local "
            "checkout, and pull the outside images that they name by digest. The local names "
            "hold the task, the commit and the role. Images that are there are kept as they are; "
            "nothing is removed. A failed task does not stop the others; the exit code is 1 then."
        ),
    )
    parser.add_argument(
        "--tasks-dir", required=True, type=Path, help="The folder that holds the task folders."
    )
    parser.add_argument(
        "--version",
        default=prepare_terminal_bench.VERSION,
        help=f"Terminal-Bench version of the folder (only {prepare_terminal_bench.VERSION}).",
    )
    _add_task_selection(parser)
    parser.add_argument("--docker-platform", default=DEFAULT_PLATFORM)
    parser.add_argument(
        "--list-only",
        action="store_true",
        help=(
            "Only print each image of the selected tasks and whether it would be built, pulled or "
            "is present (task, role, action, name, source; tab-separated). Builds and pulls nothing."
        ),
    )

    parser = subparsers.add_parser(
        "import-terminal-bench",
        help="Import Terminal-Bench tasks as container jobs that Harbor grades.",
        description=(
            "Import the tasks of a local Terminal-Bench checkout. Its commit is recorded, so the "
            "tasks folder must be unchanged. Every image must be local (nothing is pulled or built; "
            "for 4.1 run prepare-terminal-bench first). If one task does not fit, nothing is "
            "imported. The prompt and the agent's time limit are those of the task (for 4.1 at "
            "most 1 hour); excluded tasks are left out."
        ),
    )
    _add_common_db(parser)
    parser.add_argument(
        "--tasks-dir", required=True, type=Path, help="The folder that holds the task folders."
    )
    parser.add_argument(
        "--version",
        default=terminal_bench.DEFAULT_VERSION,
        help=f"Terminal-Bench version of the folder (default: {terminal_bench.DEFAULT_VERSION}).",
    )
    parser.add_argument("--run-name", help="Name that export-terminal-bench selects by.")
    parser.add_argument(
        "--commandagent-bin",
        type=Path,
        help="CommandAgent ELF binary for --docker-platform (static musl build recommended).",
    )
    _add_task_selection(parser)
    parser.add_argument(
        "--list-missing-images",
        action="store_true",
        help=(
            "Only print the images of the selected tasks that must still be pulled, one per line. "
            "Needs neither --run-name nor --commandagent-bin. Not for 4.1: use "
            "prepare-terminal-bench --list-only."
        ),
    )
    parser.add_argument(
        "--agent-network",
        choices=[PACKAGE_REGISTRIES],
        default=None,
        help=(
            "Let the agent also fetch packages from Debian, Ubuntu and PyPI through a recording "
            "relay; everything else stays blocked. Needs --data-policy cloud_allowed. The scores "
            "are comparable neither to the default nor to the official setting. Default: only "
            "the inference proxy."
        ),
    )
    _add_benchmark_job_arguments(parser, AgentSettings())

    parser = subparsers.add_parser(
        "export-terminal-bench",
        help="Export the results of a Terminal-Bench run.",
        description=(
            "Write batch/ and runs/ in the layout of export-swebench, with the reward of every "
            "task and the score over the imported and over all tasks."
        ),
    )
    _add_common_db(parser)
    parser.add_argument(
        "--run-name", required=True, help="Run name given to import-terminal-bench."
    )
    parser.add_argument("--out", required=True, type=Path, help="New or empty output folder.")


def _add_swebench_parsers(subparsers: Any) -> None:
    defaults = AgentSettings()
    parser = subparsers.add_parser(
        "import-swebench",
        help="Import SWE-bench tasks as image jobs.",
        description=(
            "Import SWE-bench tasks as image jobs. Only instance_id, repo, base_commit, "
            "problem_statement and image are read from the dataset. Every image must be local "
            "(nothing is pulled) and have base_commit, or one commit on top of it, checked out; "
            "otherwise nothing is imported."
        ),
    )
    _add_common_db(parser)
    parser.add_argument("--dataset", required=True, type=Path, help="SWE-bench JSONL file.")
    parser.add_argument("--run-name", required=True, help="Name that export-swebench selects by.")
    parser.add_argument(
        "--commandagent-bin",
        required=True,
        type=Path,
        help="CommandAgent ELF binary for --docker-platform (static musl build recommended).",
    )
    ids = parser.add_mutually_exclusive_group()
    ids.add_argument("--instance-ids", default=None, help="Comma-separated instance ids.")
    ids.add_argument(
        "--instance-ids-file",
        type=Path,
        default=None,
        help="File with one instance id per line (# starts a comment).",
    )
    parser.add_argument(
        "--limit", type=_positive_int, default=None, help="Only the first N selected tasks."
    )
    _add_benchmark_job_arguments(
        parser,
        defaults,
        (
            "--task-timeout",
            defaults.task_timeout,
            "Limit of one task in seconds; as in batch, the agent is stopped 15 s earlier",
        ),
    )
    parser.add_argument("--prompt-style", choices=PROMPT_STYLES, default=defaults.prompt_style)
    parser.add_argument(
        "--network-notice",
        action="store_true",
        help="Add one prompt line that says there is no network access.",
    )

    parser = subparsers.add_parser(
        "export-swebench",
        help="Export the patches and results of a SWE-bench run for scoring.",
        description=(
            "Write patches/, batch/ and runs/ in the layout that scripts/swebench_eval.py "
            "score, compare and analyze read."
        ),
    )
    _add_common_db(parser)
    parser.add_argument("--run-name", required=True, help="Run name given to import-swebench.")
    parser.add_argument("--out", required=True, type=Path, help="New or empty output folder.")


def _build_queue_parser(
    *, provider_context: tuple[str, Any] | None = None
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="commandinfer queue",
        description="Manage the local zero-trust job queue.",
    )
    parser.add_argument(
        "--db",
        dest="global_db",
        default=None,
        help="Path to the queue database (default: .commandinfer/queue.db or COMMANDINFER_QUEUE_DB).",
    )
    subparsers = parser.add_subparsers(dest="queue_command", required=True)

    add_parser = subparsers.add_parser("add", help="Add one job to the queue.")
    _add_common_db(add_parser)
    prompt_group = add_parser.add_mutually_exclusive_group(required=True)
    prompt_group.add_argument("--prompt", default=None, help="Prompt text.")
    prompt_group.add_argument("--prompt-file", default=None, help="Read prompt text from a file.")
    prompt_group.add_argument(
        "--prompt-stdin", action="store_true", help="Read prompt text from standard input."
    )
    add_parser.add_argument("--repo", default=None, help="Repository path for target_mode=repo.")
    add_parser.add_argument("--base-ref", default=None, help="Git ref to fix (default: HEAD).")
    add_parser.add_argument("--image", default=None, help="Docker image for image/container modes.")
    add_parser.add_argument(
        "--container",
        default=None,
        help=(
            "Target of target_mode=container: the absolute path of a Harbor task folder, "
            "together with --harness-option harbor=JSON and --allow-empty-patch."
        ),
    )
    add_parser.add_argument("--workdir", default=None, help="Working directory in the target.")
    add_parser.add_argument("--verify-cmd", default=None, help="Independent verification command.")
    add_parser.add_argument("--allow-empty-patch", action="store_true", default=False)
    add_parser.add_argument(
        "--data-policy", choices=DATA_POLICIES, default="local_only", help="Data policy."
    )
    add_parser.add_argument("--approved-destination", action="append", default=[], metavar="ID")
    add_parser.add_argument("--harness", default="commandagent", help="Agent harness adapter.")
    add_parser.add_argument("--harness-option", action="append", default=[], metavar="KEY=VALUE")
    add_parser.add_argument("--agent-bin-mode", choices=AGENT_BIN_MODES, default="auto")
    add_parser.add_argument("--agent-config-mode", choices=AGENT_CONFIG_MODES, default="inject")
    add_parser.add_argument("--docker-platform", default=None)
    add_parser.add_argument("--env", action="append", default=[], metavar="KEY=VAL")
    add_parser.add_argument("--tag", action="append", default=[], metavar="TAG")
    add_parser.add_argument("--priority", type=int, default=0)
    add_parser.add_argument("--max-attempts", type=_positive_int, default=2)
    add_parser.add_argument("--max-iterations", type=_positive_int, default=None)
    add_parser.add_argument("--timeout", type=_positive_int, default=None)
    _add_image_job_arguments(add_parser)

    import_parser = subparsers.add_parser("import", help="Import jobs from a JSONL file or stdin.")
    _add_common_db(import_parser)
    import_parser.add_argument(
        "jsonl", nargs="?", default="-", help="JSONL path, or - for standard input (default)."
    )
    import_parser.add_argument(
        "--data-policy", choices=DATA_POLICIES, default=None, help="Explicit CLI data policy."
    )
    _add_image_job_arguments(
        import_parser, " Used for every line that does not set the field of the same name."
    )
    _add_swebench_parsers(subparsers)
    _add_terminal_bench_parsers(subparsers)

    status_parser = subparsers.add_parser("status", help="Show queue status.")
    _add_common_db(status_parser)
    status_parser.add_argument("--json", action="store_true", help="Emit JSON.")

    list_parser = subparsers.add_parser("list", help="List jobs.")
    _add_common_db(list_parser)
    list_parser.add_argument("--status", action="append", choices=JOB_STATUSES, default=[])
    list_parser.add_argument("--tag", action="append", default=[])
    list_parser.add_argument("--json", action="store_true", help="Emit JSON.")

    show_parser = subparsers.add_parser("show", help="Show one job and its artifacts.")
    _add_common_db(show_parser)
    show_parser.add_argument("job_id", type=_positive_int)
    show_parser.add_argument("--diff", action="store_true", help="Include the quarantined diff.")
    show_parser.add_argument("--verify-log", action="store_true", help="Include verify.log.")
    show_parser.add_argument("--result", action="store_true", help="Include result.json.")
    show_parser.add_argument("--logs", action="store_true", help="Include agent and verify logs.")
    show_parser.add_argument("--json", action="store_true", help="Emit JSON.")

    logs_parser = subparsers.add_parser("logs", help="Show attempt logs.")
    _add_common_db(logs_parser)
    logs_parser.add_argument("job_id", type=_positive_int)
    logs_parser.add_argument("--attempt", type=_positive_int, default=None)
    logs_parser.add_argument("-f", "--follow", action="store_true")

    drain_parser = subparsers.add_parser(
        "drain",
        help="Claim and execute runnable jobs.",
        description=(
            "Claim and execute runnable jobs. With Kev enabled, one drain uses one Kev "
            "destination: jobs are scanned in priority DESC, id ASC order, and the first "
            "host-verified Kev destination allowed by the first runnable job that has one "
            "(destinations in id order) is used for the whole drain. Jobs that need another Kev "
            "destination stay queued / retry_pending for a later drain, so a lower-priority "
            "job that matches the chosen destination can run first."
        ),
    )
    _add_common_db(drain_parser)
    drain_parser.add_argument(
        "--provider",
        default=None,
        help=(
            "endpoint (an already running server) or runpod (starts one pod, and terminates "
            "it when the drain ends)."
        ),
    )
    if provider_context is not None:
        _key, entry = provider_context
        adder = getattr(entry, "add_cli_arguments", None)
        if callable(adder):
            adder(drain_parser, "drain")
    if not _has_option(drain_parser, "--config"):
        drain_parser.add_argument("--config", default=None, help="Model config name or YAML path.")
    if not _has_option(drain_parser, "--endpoint-url"):
        drain_parser.add_argument("--endpoint-url", default=None)
    drain_parser.add_argument("--destination-id", default=None)
    drain_parser.add_argument(
        "--concurrency",
        type=_positive_int,
        default=None,
        help=(
            "Attempts to run at the same time (default: the value for the destination and "
            "model in concurrency.yaml, else 1)."
        ),
    )
    drain_parser.add_argument(
        "--docker-concurrency",
        type=_positive_int,
        default=None,
        help=(
            "Separate cap on attempt containers running at the same time; the smaller of "
            "this and --concurrency applies (default: docker_concurrency in "
            "concurrency.yaml, else no cap)."
        ),
    )
    drain_parser.add_argument(
        "--isolate-network",
        action="store_true",
        default=True,
        help="Network isolation is always enabled in Phase 1.",
    )
    drain_parser.add_argument("--proxy-image", default=DEFAULT_PROXY_IMAGE)
    drain_parser.add_argument(
        "--task-image",
        default=None,
        help=(
            "Local task image for repo jobs without --image "
            "(default: python:3.12-slim; never pulled)."
        ),
    )
    _add_billing_arguments(drain_parser)
    drain_parser.add_argument("--reconcile-policy", choices=RECONCILE_POLICIES, default="requeue")
    drain_parser.add_argument(
        "--reconcile-terminate-orphans",
        action="store_true",
        default=False,
        help=(
            "With a billed provider: first terminate the pods that earlier drains of this "
            "database left, and confirm that they are gone. Needs a key of the account that "
            "started them. Without this option such a pod only blocks the drain."
        ),
    )

    apply_parser = subparsers.add_parser("apply", help="Apply a quarantined patch safely.")
    _add_common_db(apply_parser)
    apply_parser.add_argument("job_id", type=_positive_int)
    target_group = apply_parser.add_mutually_exclusive_group()
    target_group.add_argument("--create-branch", default=None)
    target_group.add_argument("--worktree", default=None)
    target_group.add_argument("--in-place", action="store_true", default=False)
    apply_parser.add_argument("--accept-unverified", action="store_true", default=False)
    apply_parser.add_argument("--force", action="store_true", default=False)

    retry_parser = subparsers.add_parser("retry", help="Requeue a failed job.")
    _add_common_db(retry_parser)
    retry_parser.add_argument("job_id", type=_positive_int)
    retry_parser.add_argument("--extra-attempts", type=_positive_int, default=1)

    cancel_parser = subparsers.add_parser("cancel", help="Cancel a queued or retry_pending job.")
    _add_common_db(cancel_parser)
    cancel_parser.add_argument("job_id", type=_positive_int)

    return parser


def _parse_env_items(items: Sequence[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for item in items:
        if not isinstance(item, str) or "=" not in item:
            raise QueueCliError(f"environment entry must be KEY=VAL, got {item!r}")
        key, value = item.split("=", 1)
        if not _ENV_NAME_RE.fullmatch(key):
            raise QueueCliError(f"invalid environment variable name {key!r}")
        result[key] = value
    return result


def _validate_extra_env(
    extra_env: Mapping[str, Any] | None, *, allowed: frozenset[str] = frozenset()
) -> dict[str, str]:
    if extra_env is None:
        return {}
    if not isinstance(extra_env, Mapping):
        raise QueueCliError("env must be a mapping of strings")
    forbidden_exact = set(MANAGEMENT_SECRET_ENV_NAMES) | set(registered_secret_env_names())
    result: dict[str, str] = {}
    for key, value in extra_env.items():
        if not isinstance(key, str) or not _ENV_NAME_RE.fullmatch(key):
            raise QueueCliError(f"invalid environment variable name {key!r}")
        if not isinstance(value, str):
            raise QueueCliError(f"environment variable {key!r} must have a string value")
        reserved = key.startswith(_FORBIDDEN_ENV_PREFIXES) and key not in allowed
        if reserved or key in forbidden_exact:
            raise QueueCliError(f"environment variable {key!r} is reserved or a provider secret")
        result[key] = value
    return result


def _parse_harness_options(items: Sequence[str]) -> dict[str, Any]:
    options: dict[str, Any] = {}
    for item in items:
        if not isinstance(item, str) or "=" not in item:
            raise QueueCliError(f"harness option must be KEY=VALUE, got {item!r}")
        key, raw_value = item.split("=", 1)
        if not key.strip():
            raise QueueCliError("harness option key must be non-empty")
        try:
            value: Any = json.loads(raw_value)
        except (TypeError, ValueError):
            value = raw_value
        options[key] = value
    return options


def _validate_harness_options(options: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if options is None:
        return None
    if not isinstance(options, Mapping):
        raise QueueCliError("harness_options must be a JSON object")
    normalized: dict[str, Any] = {}
    for key, value in options.items():
        if not isinstance(key, str) or not key.strip():
            raise QueueCliError("harness option keys must be non-empty strings")
        if key == "env":
            if not isinstance(value, Mapping):
                raise QueueCliError("harness option env must be a JSON object")
            normalized[key] = _validate_extra_env(value)
            continue
        normalized[key] = value
    return normalized or None


def _read_prompt(args: argparse.Namespace) -> str:
    if args.prompt is not None:
        prompt = args.prompt
    elif args.prompt_file is not None:
        try:
            prompt = Path(args.prompt_file).expanduser().read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise QueueCliError(f"cannot read prompt file: {exc}") from None
    else:
        prompt = sys.stdin.read()
    if not isinstance(prompt, str) or not prompt.strip():
        raise QueueCliError("prompt must be a non-blank string")
    return prompt


def _normalize_repo_path(raw: str) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise QueueCliError("--repo must be a non-empty path")
    return Path(raw).expanduser().resolve()


def _destination_fields(
    data_policy: str, approved_destinations: Sequence[str]
) -> tuple[list[str] | None, str | None]:
    if data_policy not in DATA_POLICIES:
        raise QueueCliError(f"data_policy must be one of {DATA_POLICIES}")
    approved: list[str] = []
    seen: set[str] = set()
    for destination_id in approved_destinations:
        if not isinstance(destination_id, str) or not destination_id.strip():
            raise QueueCliError("approved destination ids must be non-empty strings")
        if destination_id in seen:
            raise QueueCliError(f"duplicate approved destination id {destination_id!r}")
        seen.add(destination_id)
        approved.append(destination_id)
    version: str | None = None
    if data_policy == "approved_endpoints":
        if not approved:
            raise QueueCliError(
                "data_policy approved_endpoints requires at least one approved destination"
            )
        try:
            registry = load_destination_registry()
        except ValueError as exc:
            raise QueueCliError(str(exc)) from None
        version = registry.approval_version
    return (approved or None), version


def _build_job_fields(
    *,
    repo: str | None,
    base_ref: str | None,
    image: str | None,
    container: str | None,
    workdir: str | None,
    prompt: str,
    verify_cmd: str | None,
    allow_empty_patch: bool,
    data_policy: str,
    approved_destinations: Sequence[str],
    harness: str,
    harness_options: Mapping[str, Any] | None,
    agent_bin_mode: str,
    agent_config_mode: str,
    docker_platform: str | None,
    extra_env: Mapping[str, Any] | None,
    tags: Sequence[str] | None,
    priority: Any,
    max_attempts: Any,
    max_iterations: Any,
    timeout_seconds: Any,
    agent_bin_host_path: Any = None,
    agent_bin_path: Any = None,
    image_base_sha: Any = None,
) -> dict[str, Any]:
    if not isinstance(prompt, str) or not prompt.strip():
        raise QueueCliError("prompt must be a non-blank string")
    if not isinstance(harness, str) or harness not in adapter_names():
        raise QueueCliError(f"unknown harness {harness!r}; available: {', '.join(adapter_names())}")
    if verify_cmd is not None:
        if not isinstance(verify_cmd, str) or not verify_cmd.strip():
            raise QueueCliError("verify_cmd must be a non-blank string or omitted")
    if not isinstance(allow_empty_patch, bool):
        raise QueueCliError("allow_empty_patch must be a boolean")
    if agent_bin_mode not in AGENT_BIN_MODES:
        raise QueueCliError(f"agent_bin_mode must be one of {AGENT_BIN_MODES}")
    if agent_config_mode not in AGENT_CONFIG_MODES:
        raise QueueCliError(f"agent_config_mode must be one of {AGENT_CONFIG_MODES}")
    if docker_platform is not None and (
        not isinstance(docker_platform, str) or not docker_platform.strip()
    ):
        raise QueueCliError("docker_platform must be a non-blank string or omitted")
    if isinstance(priority, bool) or not isinstance(priority, int):
        raise QueueCliError("priority must be an integer")
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
        raise QueueCliError("max_attempts must be a positive integer")
    if max_iterations is not None and (
        isinstance(max_iterations, bool)
        or not isinstance(max_iterations, int)
        or max_iterations < 1
    ):
        raise QueueCliError("max_iterations must be a positive integer or omitted")
    if timeout_seconds is not None and (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, int)
        or timeout_seconds < 1
    ):
        raise QueueCliError("timeout must be a positive integer or omitted")

    repo_value = repo.strip() if isinstance(repo, str) and repo.strip() else None
    container_value = (
        container.strip() if isinstance(container, str) and container.strip() else None
    )
    image_value = image.strip() if isinstance(image, str) and image.strip() else None
    workdir_value = workdir.strip() if isinstance(workdir, str) and workdir.strip() else None
    if repo is not None and repo_value is None:
        raise QueueCliError("--repo must be a non-empty path")
    if container is not None and container_value is None:
        raise QueueCliError("--container must be a non-empty name")
    if image is not None and image_value is None:
        raise QueueCliError("--image must be a non-empty value")
    if workdir is not None and workdir_value is None:
        raise QueueCliError("--workdir must be a non-empty value")
    if repo_value is not None and container_value is not None:
        raise QueueCliError("--repo and --container cannot be combined")
    if base_ref is not None and repo_value is None:
        raise QueueCliError("--base-ref requires --repo")

    repo_path: str | None = None
    base_ref_value: str | None = None
    base_sha: str | None = None
    target_container: str | None = None
    if repo_value is not None:
        target_mode = "repo"
        normalized_repo = _normalize_repo_path(repo_value)
        base_ref_value = "HEAD" if base_ref is None else base_ref
        if not isinstance(base_ref_value, str) or not base_ref_value.strip():
            raise QueueCliError("--base-ref must be a non-empty string")
        base_ref_value = base_ref_value.strip()
        try:
            base_sha = resolve_base_sha(normalized_repo, base_ref_value)
        except ValueError as exc:
            raise QueueCliError(str(exc)) from None
        repo_path = str(normalized_repo)
    elif container_value is not None:
        target_mode = "container"
        target_container = container_value
    elif image_value is not None:
        target_mode = "image"
    else:
        raise QueueCliError("one of --repo, --image or --container is required")

    is_harbor_job = (
        target_mode == "container"
        and isinstance(harness_options, Mapping)
        and HARBOR_OPTION in harness_options
    )
    for option, value in (
        ("agent_bin_host_path", agent_bin_host_path),
        ("agent_bin_path", agent_bin_path),
        ("base_sha", image_base_sha),
    ):
        if value is None:
            continue
        if option == "base_sha" and target_mode != "image":
            raise QueueCliError(f"{option} is supported only for image jobs")
        if target_mode != "image" and not is_harbor_job:
            raise QueueCliError(
                f"{option} is supported only for image jobs and for container jobs with the "
                f"harness option {HARBOR_OPTION!r}"
            )
        if not isinstance(value, str) or not value.strip():
            raise QueueCliError(f"{option} must be a non-blank string or omitted")
    if image_base_sha is not None:
        if not FULL_SHA_RE.fullmatch(image_base_sha):
            raise QueueCliError("base_sha must be a full 40-character lowercase SHA")
        base_sha = image_base_sha
    if agent_bin_host_path is not None:
        agent_bin_host_path = os.path.abspath(os.path.expanduser(agent_bin_host_path))

    docker_image = image_value
    if target_mode == "image" and docker_image is None:
        raise QueueCliError("--image is required for target_mode=image")

    approved_json, policy_version = _destination_fields(data_policy, approved_destinations)
    normalized_env = _validate_extra_env(extra_env, allowed=JOB_OVERRIDABLE_ENV_NAMES)
    normalized_options = _validate_harness_options(harness_options)
    normalized_tags: list[str] | None = None
    if tags:
        tag_list: list[str] = []
        for tag in tags:
            if not isinstance(tag, str) or not tag.strip():
                raise QueueCliError("tags must be non-empty strings")
            tag_list.append(tag.strip())
        normalized_tags = tag_list or None
    try:
        check_agent_network(
            target_mode=target_mode,
            data_policy=data_policy,
            harness_options=normalized_options,
            tags=normalized_tags,
        )
    except PolicyViolationError as exc:
        raise QueueCliError(str(exc)) from None
    return {
        "target_mode": target_mode,
        "data_policy": data_policy,
        "approved_destination_ids_json": approved_json,
        "destination_policy_version": policy_version,
        "repo_path": repo_path,
        "base_ref": base_ref_value,
        "base_sha": base_sha,
        "docker_image": docker_image,
        "target_container": target_container,
        "workdir_in_container": workdir_value,
        "prompt": prompt,
        "verify_cmd": verify_cmd,
        "allow_empty_patch": allow_empty_patch,
        "agent_harness": harness,
        "agent_bin_mode": agent_bin_mode,
        "agent_bin_host_path": agent_bin_host_path,
        "agent_bin_path": agent_bin_path,
        "agent_config_mode": agent_config_mode,
        "harness_options_json": normalized_options,
        "docker_platform": docker_platform,
        "extra_env_json": normalized_env or None,
        "tags_json": normalized_tags,
        "priority": priority,
        "max_attempts": max_attempts,
        "max_iterations": max_iterations,
        "timeout_seconds": timeout_seconds,
    }


def _cmd_add(args: argparse.Namespace, db: str | None) -> int:
    prompt = _read_prompt(args)
    extra_env = _parse_env_items(args.env or [])
    harness_options = _parse_harness_options(args.harness_option or [])
    fields = _build_job_fields(
        repo=args.repo,
        base_ref=args.base_ref,
        image=args.image,
        container=args.container,
        workdir=args.workdir,
        prompt=prompt,
        verify_cmd=args.verify_cmd,
        allow_empty_patch=args.allow_empty_patch,
        data_policy=args.data_policy,
        approved_destinations=args.approved_destination or [],
        harness=args.harness,
        harness_options=harness_options or None,
        agent_bin_mode=args.agent_bin_mode,
        agent_config_mode=args.agent_config_mode,
        docker_platform=args.docker_platform,
        extra_env=extra_env or None,
        tags=args.tag or [],
        priority=args.priority,
        max_attempts=args.max_attempts,
        max_iterations=args.max_iterations,
        timeout_seconds=args.timeout,
        agent_bin_host_path=args.agent_bin_host_path,
        agent_bin_path=args.agent_bin_path,
        image_base_sha=args.base_sha,
    )
    paths = resolve_queue_paths(db)
    with SqliteQueueStore(paths.db_path) as store:
        job_id = store.create_job(**fields)
    print(f"Added job {job_id}")
    return 0


def _pick_alias(data: Mapping[str, Any], primary: str, alias: str, default: Any = None) -> Any:
    if primary in data and alias in data:
        raise QueueCliError(f"cannot set both {primary!r} and {alias!r}")
    if primary in data:
        return data[primary]
    if alias in data:
        return data[alias]
    return default


_IMPORT_ALLOWED_KEYS = frozenset(
    {
        "repo",
        "repo_path",
        "base_ref",
        "image",
        "docker_image",
        "container",
        "target_container",
        "workdir",
        "workdir_in_container",
        "prompt",
        "verify_cmd",
        "allow_empty_patch",
        "data_policy",
        "approved_destination_ids",
        "approved_destinations",
        "harness",
        "agent_harness",
        "harness_options",
        "harness_options_json",
        "agent_bin_mode",
        "agent_bin_host_path",
        "agent_bin_path",
        "base_sha",
        "agent_config_mode",
        "docker_platform",
        "env",
        "extra_env",
        "tags",
        "priority",
        "max_attempts",
        "max_iterations",
        "timeout",
        "timeout_seconds",
    }
)


def _import_line_fields(data: Mapping[str, Any], *, cli_policy: str | None) -> dict[str, Any]:
    unknown = sorted(set(data) - _IMPORT_ALLOWED_KEYS)
    if unknown:
        raise QueueCliError(f"unknown import field(s): {', '.join(unknown)}")
    if "prompt" not in data:
        raise QueueCliError("prompt is required")
    input_policy = data.get("data_policy")
    try:
        data_policy = resolve_import_policy(input_policy, cli_policy=cli_policy)
    except (PolicyViolationError, ValueError) as exc:
        raise QueueCliError(str(exc)) from None
    approved_raw = _pick_alias(data, "approved_destination_ids", "approved_destinations", [])
    if approved_raw is None:
        approved_raw = []
    if not isinstance(approved_raw, list) or any(
        not isinstance(item, str) for item in approved_raw
    ):
        raise QueueCliError("approved destination ids must be a list of strings")
    harness_options = _pick_alias(data, "harness_options", "harness_options_json", None)
    if isinstance(harness_options, str):
        try:
            harness_options = json.loads(harness_options)
        except (TypeError, ValueError):
            raise QueueCliError("harness_options_json is not valid JSON") from None
    env_raw = _pick_alias(data, "env", "extra_env", None)
    if env_raw is not None and not isinstance(env_raw, Mapping):
        raise QueueCliError("env must be a JSON object")
    tags_raw = data.get("tags", [])
    if tags_raw is None:
        tags_raw = []
    if not isinstance(tags_raw, list):
        raise QueueCliError("tags must be a JSON array of strings")
    return _build_job_fields(
        repo=_pick_alias(data, "repo", "repo_path"),
        base_ref=data.get("base_ref"),
        image=_pick_alias(data, "image", "docker_image"),
        container=_pick_alias(data, "container", "target_container"),
        workdir=_pick_alias(data, "workdir", "workdir_in_container"),
        prompt=data.get("prompt"),
        verify_cmd=data.get("verify_cmd"),
        allow_empty_patch=data.get("allow_empty_patch", False),
        data_policy=data_policy,
        approved_destinations=approved_raw,
        harness=_pick_alias(data, "harness", "agent_harness", "commandagent"),
        harness_options=harness_options,
        agent_bin_mode=data.get("agent_bin_mode", "auto"),
        agent_config_mode=data.get("agent_config_mode", "inject"),
        docker_platform=data.get("docker_platform"),
        extra_env=env_raw,
        tags=tags_raw,
        priority=data.get("priority", 0),
        max_attempts=data.get("max_attempts", 2),
        max_iterations=data.get("max_iterations"),
        timeout_seconds=_pick_alias(data, "timeout", "timeout_seconds"),
        agent_bin_host_path=data.get("agent_bin_host_path"),
        agent_bin_path=data.get("agent_bin_path"),
        image_base_sha=data.get("base_sha"),
    )


def _cmd_import(args: argparse.Namespace, db: str | None) -> int:
    if args.jsonl == "-":
        text = sys.stdin.read()
    else:
        try:
            text = Path(args.jsonl).expanduser().read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise QueueCliError(f"cannot read JSONL file: {exc}") from None
    defaults = {
        name: value
        for name in ("agent_bin_host_path", "agent_bin_path", "base_sha")
        if (value := getattr(args, name)) is not None
    }
    prepared: list[dict[str, Any]] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            raise QueueCliError(f"line {line_no}: invalid JSON: {exc.msg}") from None
        if not isinstance(data, dict):
            raise QueueCliError(f"line {line_no}: each line must be a JSON object")
        try:
            prepared.append(_import_line_fields({**defaults, **data}, cli_policy=args.data_policy))
        except QueueCliError as exc:
            raise QueueCliError(f"line {line_no}: {exc}") from None
    if not prepared:
        raise QueueCliError("no jobs found in import input")
    paths = resolve_queue_paths(db)
    with SqliteQueueStore(paths.db_path) as store:
        with store.write_transaction():
            ids = [store.create_job(**fields) for fields in prepared]
    print("Imported jobs " + ", ".join(str(job_id) for job_id in ids))
    return 0


def _benchmark_run_name(raw: str) -> str:
    if not valid_name(raw):
        raise QueueCliError(
            "--run-name must start with a letter or digit and hold only letters, digits, "
            "'.', '_' and '-'"
        )
    return raw


def _cmd_import_swebench(args: argparse.Namespace, db: str | None) -> int:
    run_name = _benchmark_run_name(args.run_name)
    approved, policy_version = _destination_fields(args.data_policy, args.approved_destination)
    settings = AgentSettings(
        context_budget=args.context_budget,
        num_predict=args.num_predict,
        max_iterations=args.max_iterations,
        chat_timeout_secs=args.chat_timeout_secs,
        task_timeout=args.task_timeout,
        execution_mode=args.execution_mode,
        prompt_style=args.prompt_style,
        network_notice=args.network_notice,
        reasoning_effort=args.reasoning_effort,
        extra_args=check_extra_args(args.extra_arg),
        agent_env=check_agent_env(args.agent_env),
    )
    agent_bin = check_agent_binary(args.commandagent_bin, platform=args.docker_platform)
    instance_ids: list[str] | None = None
    if args.instance_ids is not None:
        instance_ids = [item.strip() for item in args.instance_ids.split(",") if item.strip()]
    elif args.instance_ids_file is not None:
        instance_ids = read_instance_ids(args.instance_ids_file)
    tasks = load_tasks(args.dataset, instance_ids=instance_ids, limit=args.limit)

    def progress(done: int, total: int) -> None:
        if done % 10 == 0 or done == total:
            print(f"[queue import-swebench] checked {done}/{total} images", file=sys.stderr)

    heads = inspect_images(tasks, platform=args.docker_platform, on_progress=progress)
    jobs = [
        {
            **build_job_fields(
                task,
                head,
                settings,
                run_name=run_name,
                dataset_name=args.dataset.name,
                agent_bin=agent_bin,
                platform=args.docker_platform,
            ),
            "data_policy": args.data_policy,
            "approved_destination_ids_json": approved,
            "destination_policy_version": policy_version,
            "priority": args.priority,
            "max_attempts": args.max_attempts,
        }
        for task, head in zip(tasks, heads, strict=True)
    ]
    paths = resolve_queue_paths(db)
    with SqliteQueueStore(paths.db_path) as store:
        ids = register_jobs(store, jobs, run_name=run_name)
    print(f"Imported {len(ids)} SWE-bench jobs of run {run_name}: {ids[0]}-{ids[-1]}")
    return 0


def _cmd_export_swebench(args: argparse.Namespace, db: str | None) -> int:
    run_name = _benchmark_run_name(args.run_name)
    out = args.out.expanduser()
    paths = resolve_queue_paths(db)
    with SqliteQueueStore(paths.db_path) as store:
        summary = export_run(
            store,
            paths,
            run_name=run_name,
            out=out,
            warn=lambda message: _warning("export-swebench", message),
        )
    print(
        f"Exported run {run_name} to {args.out}: patches={summary['patches']['exported']} "
        f"{_export_counts(summary)}"
    )
    return 0


def _export_counts(summary: Mapping[str, Any]) -> str:
    return " ".join(
        f"{name}={summary[key]}"
        for name, key in (
            ("ok", "succeeded"),
            ("failed", "failed"),
            ("timeout", "timed_out"),
            ("aborted", "aborted"),
            ("unstarted", "unstarted"),
        )
    )


def _cmd_import_terminal_bench(args: argparse.Namespace, db: str | None) -> int:
    version = terminal_bench.check_version(args.version)
    if args.list_missing_images:
        return _list_missing_images(args, version)
    if args.run_name is None or args.commandagent_bin is None:
        raise QueueCliError("--run-name and --commandagent-bin are required")
    run_name = _benchmark_run_name(args.run_name)
    approved, policy_version = _destination_fields(args.data_policy, args.approved_destination)
    settings = AgentSettings(
        context_budget=args.context_budget,
        num_predict=args.num_predict,
        max_iterations=args.max_iterations,
        chat_timeout_secs=args.chat_timeout_secs,
        execution_mode=args.execution_mode,
        reasoning_effort=args.reasoning_effort,
        extra_args=check_extra_args(args.extra_arg),
        agent_env=check_agent_env(args.agent_env),
    )
    agent_bin = check_agent_binary(args.commandagent_bin, platform=args.docker_platform)
    selection = _select_terminal_bench_tasks(args, version)
    jobs = [
        {
            **fields,
            "data_policy": args.data_policy,
            "approved_destination_ids_json": approved,
            "destination_policy_version": policy_version,
            "priority": args.priority,
            "max_attempts": args.max_attempts,
        }
        for fields in terminal_bench.prepare_jobs(
            selection,
            settings,
            run_name=run_name,
            agent_bin=agent_bin,
            platform=args.docker_platform,
            package_registries=args.agent_network == PACKAGE_REGISTRIES,
            data_policy=args.data_policy,
        )
    ]
    paths = resolve_queue_paths(db)
    with SqliteQueueStore(paths.db_path) as store:
        ids = terminal_bench.register_run(store, jobs, run_name=run_name)
    print(
        f"Imported {len(ids)} Terminal-Bench {version} jobs of run {run_name} "
        f"({selection.scope}): {ids[0]}-{ids[-1]}"
    )
    return 0


def _cmd_prepare_terminal_bench(args: argparse.Namespace) -> int:
    command = "prepare-terminal-bench"
    version = terminal_bench.check_version(args.version)
    if not terminal_bench.pinned_images(version):
        raise QueueCliError(
            f"version {version} needs no prepared images; its images are pulled "
            "(import-terminal-bench --list-missing-images)"
        )
    selection = _select_terminal_bench_tasks(args, version, command=command)
    commit = terminal_bench.read_commit(selection.tasks_dir)
    plans, problems = terminal_bench.load_plans(selection, commit)
    if terminal_bench.read_commit(selection.tasks_dir) != commit:
        raise QueueCliError("--tasks-dir changed its commit")
    if args.list_only:
        listed = prepare_terminal_bench.list_images(plans, platform=args.docker_platform)
        for spec, action in listed:
            print(prepare_terminal_bench.describe(spec, action, selection.tasks_dir))
        for problem in problems:
            _warning(command, problem)
        counts = prepare_terminal_bench.count(
            {spec.name: action for spec, action in listed}.values()
        )
        other = counts[prepare_terminal_bench.ACTION_OTHER_PLATFORM]
        print(
            f"[queue {command}] {len(plans)} tasks: {counts['build']} to build, "
            f"{counts['pull']} to pull, {counts['present']} present"
            + (f", {other} present for another platform than {args.docker_platform}" * bool(other))
            + (f"; {len(problems)} tasks cannot be prepared" if problems else ""),
            file=sys.stderr,
        )
        return 1 if problems or other else 0

    def current_commit() -> str:
        # A folder that is no longer clean is not at the commit either.
        try:
            return terminal_bench.read_commit(selection.tasks_dir)
        except terminal_bench.TerminalBenchImportError:
            return ""

    report = prepare_terminal_bench.prepare_images(
        plans,
        platform=args.docker_platform,
        commit=commit,
        read_commit=current_commit,
        progress=lambda message: print(f"[queue {command}] {message}", file=sys.stderr),
    )
    failed = prepare_terminal_bench.failures(report, problems)
    for line in failed:
        _error(command, line)
    if report.stopped is not None:
        _error(command, f"stopped before the remaining tasks: {report.stopped}")
    print(
        f"Prepared Terminal-Bench {version} images of commit {commit}: "
        f"{len(report.built)} built, {len(report.pulled)} pulled, "
        f"{len(report.present)} present; {len(failed)} tasks failed"
    )
    return 1 if failed or report.stopped is not None else 0


def _select_terminal_bench_tasks(
    args: argparse.Namespace, version: str, *, command: str = "import-terminal-bench"
) -> terminal_bench.Selection:
    task_ids: list[str] | None = None
    if args.task_ids is not None:
        task_ids = [item.strip() for item in args.task_ids.split(",") if item.strip()]
    elif args.task_ids_file is not None:
        task_ids = read_instance_ids(args.task_ids_file)
    selection = terminal_bench.select_tasks(
        args.tasks_dir, version=version, task_ids=task_ids, limit=args.limit
    )
    if task_ids is None and selection.excluded:
        print(
            f"[queue {command}] excluded from version {version}: {', '.join(selection.excluded)}",
            file=sys.stderr,
        )
    return selection


def _list_missing_images(args: argparse.Namespace, version: str) -> int:
    if terminal_bench.pinned_images(version):
        raise QueueCliError(
            f"the images of version {version} are made, not pulled: "
            "use queue prepare-terminal-bench --list-only"
        )
    tasks, problems = terminal_bench.load_tasks(_select_terminal_bench_tasks(args, version))
    if problems:
        raise QueueCliError("the images are not known:\n  " + "\n  ".join(problems))
    missing = terminal_bench.missing_images(tasks.values(), platform=args.docker_platform)
    for image, reason in missing.items():
        print(image)
        if reason != "not local":
            _warning("import-terminal-bench", reason)
    print(
        f"[queue import-terminal-bench] {len(missing)} images to pull for {args.docker_platform}",
        file=sys.stderr,
    )
    return 0


def _cmd_export_terminal_bench(args: argparse.Namespace, db: str | None) -> int:
    run_name = _benchmark_run_name(args.run_name)
    paths = resolve_queue_paths(db)
    with SqliteQueueStore(paths.db_path) as store:
        summary = export_terminal_bench.export_run(
            store,
            paths,
            run_name=run_name,
            out=args.out.expanduser(),
            warn=lambda message: _warning("export-terminal-bench", message),
        )
    scores = [summary["score_without_excluded"], summary["score_all_tasks"]]
    correct = " and ".join(
        f"{item['correct']}/{item['tasks']}" for item in scores if item["tasks"] is not None
    )
    print(
        f"Exported run {run_name} to {args.out}: {summary['scope']}, correct {correct}; "
        f"{_export_counts(summary)}"
    )
    return 0


def _decode_json(raw: str | None, default: Any) -> Any:
    if raw is None:
        return default
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return raw


def _job_summary(job: JobRecord) -> dict[str, Any]:
    return {
        "id": job.id,
        "status": job.status,
        "target_mode": job.target_mode,
        "repo_path": job.repo_path,
        "base_ref": job.base_ref,
        "base_sha": job.base_sha,
        "docker_image": job.docker_image,
        "target_container": job.target_container,
        "workdir_in_container": job.workdir_in_container,
        "prompt": job.prompt,
        "verify_cmd": job.verify_cmd,
        "allow_empty_patch": bool(job.allow_empty_patch),
        "data_policy": job.data_policy,
        "approved_destination_ids": _decode_json(job.approved_destination_ids_json, []),
        "destination_policy_version": job.destination_policy_version,
        "agent_harness": job.agent_harness,
        "agent_bin_mode": job.agent_bin_mode,
        "agent_config_mode": job.agent_config_mode,
        "harness_options": _decode_json(job.harness_options_json, None),
        "docker_platform": job.docker_platform,
        "extra_env": _decode_json(job.extra_env_json, None),
        "tags": _decode_json(job.tags_json, []),
        "priority": job.priority,
        "attempt_count": job.attempt_count,
        "max_attempts": job.max_attempts,
        "max_iterations": job.max_iterations,
        "timeout_seconds": job.timeout_seconds,
        "retry_meta_prompt": job.retry_meta_prompt,
        "last_error": job.last_error,
        "result_path": job.result_path,
        "patch_path": job.patch_path,
        "patch_sha256": job.patch_sha256,
        "patch_bytes": job.patch_bytes,
        "applied_commit": job.applied_commit,
        "applied_at": job.applied_at,
        "created_at": job.created_at,
        "updated_at": job.updated_at,
    }


def _attempt_summary(attempt: Any) -> dict[str, Any]:
    data = attempt.to_dict()
    for key in ("destination_ids_json", "runner_metadata_json"):
        if key in data and data[key] is not None:
            data[key] = _decode_json(data[key], None)
    return data


def _cmd_status(args: argparse.Namespace, db: str | None) -> int:
    paths = resolve_queue_paths(db)
    with SqliteQueueStore(paths.db_path) as store:
        jobs = store.list_jobs()
        drains = store.list_drain_runs()
    counts = {status: 0 for status in JOB_STATUSES}
    for job in jobs:
        counts[job.status] += 1
    payload = {
        "db_path": str(paths.db_path),
        "state_root": str(paths.state_root),
        "total_jobs": len(jobs),
        "jobs_by_status": counts,
        "drains": [
            {
                "id": drain.id,
                "status": drain.status,
                "resource_status": drain.resource_status,
                "provider_name": drain.provider_name,
                "provider_instance_id": drain.provider_instance_id,
                "ownership_ref": drain.ownership_ref,
                "cleanup_error": drain.cleanup_error,
                "started_at": drain.started_at,
                "finished_at": drain.finished_at,
            }
            for drain in drains
        ],
    }
    if args.json:
        print(json.dumps(payload, sort_keys=True))
        return 0
    print(f"queue db: {paths.db_path}")
    print(f"state root: {paths.state_root}")
    print(f"jobs: {len(jobs)}")
    for status in JOB_STATUSES:
        print(f"  {status}: {counts[status]}")
    print(f"drains: {len(drains)}")
    return 0


def _cmd_list(args: argparse.Namespace, db: str | None) -> int:
    paths = resolve_queue_paths(db)
    with SqliteQueueStore(paths.db_path) as store:
        jobs = store.list_jobs()
    statuses = set(args.status or [])
    tags_filter = list(args.tag or [])
    selected: list[JobRecord] = []
    for job in jobs:
        if statuses and job.status not in statuses:
            continue
        job_tags = _decode_json(job.tags_json, [])
        if not isinstance(job_tags, list):
            job_tags = []
        if any(tag not in job_tags for tag in tags_filter):
            continue
        selected.append(job)
    if args.json:
        print(json.dumps([_job_summary(job) for job in selected], sort_keys=True))
        return 0
    if not selected:
        print("No jobs.")
        return 0
    for job in selected:
        job_tags = _decode_json(job.tags_json, [])
        tags_text = ",".join(str(tag) for tag in job_tags) if isinstance(job_tags, list) else ""
        print(
            f"{job.id}\t{job.status}\t{job.target_mode}\t{job.agent_harness}\t"
            f"{job.attempt_count}/{job.max_attempts}\ttags={tags_text}"
        )
    return 0


def _read_optional_artifact(paths: QueuePaths, relative_ref: str) -> bytes | None:
    try:
        return read_artifact_bytes(paths.state_root, relative_ref).data
    except PatchInspectionError:
        return None


def _is_test_path(path: str) -> bool:
    parts = [part.lower() for part in path.split("/")]
    name = parts[-1] if parts else ""
    if name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py":
        return True
    return "tests" in parts or "test" in parts[:-1]


def _patch_changes(data: bytes) -> tuple[list[str], list[str]]:
    inspected = inspect_patch_bytes(data)
    changed = list(dict.fromkeys(inspected.paths))
    test_deletions = [
        path for path in dict.fromkeys(inspected.deleted_paths) if _is_test_path(path)
    ]
    return changed, test_deletions


def _attempt_artifact_ref(job_id: int, attempt_no: int, filename: str) -> str:
    return f"jobs/{job_id}/attempt-{attempt_no}/{filename}"


def _result_text(paths: QueuePaths, job: JobRecord, attempt_no: int | None) -> str | None:
    candidates: list[str] = []
    if job.result_path:
        candidates.append(job.result_path)
    if attempt_no is not None:
        candidates.append(_attempt_artifact_ref(job.id, attempt_no, ARTIFACT_RESULT_FILENAME))
    for ref in candidates:
        data = _read_optional_artifact(paths, ref)
        if data is not None:
            return data.decode("utf-8", errors="replace")
    if job.result_json:
        return job.result_json
    return None


def _cmd_show(args: argparse.Namespace, db: str | None) -> int:
    paths = resolve_queue_paths(db)
    with SqliteQueueStore(paths.db_path) as store:
        job = store.get_job(args.job_id)
        attempts = store.list_attempts(args.job_id)
    latest_attempt_no = job.attempt_count if job.attempt_count > 0 else None
    latest_attempt = attempts[-1] if attempts else None
    if latest_attempt is not None:
        latest_attempt_no = latest_attempt.attempt_no

    changed_files: list[str] = []
    test_deletions: list[str] = []
    patch_bytes: bytes | None = None
    patch_ref = job.patch_path
    if patch_ref is None and latest_attempt is not None:
        patch_ref = latest_attempt.patch_path
    if patch_ref:
        patch_bytes = _read_optional_artifact(paths, patch_ref)
        if patch_bytes is not None:
            try:
                changed_files, test_deletions = _patch_changes(patch_bytes)
            except PatchInspectionError as exc:
                raise QueueCliError(f"cannot inspect stored patch: {exc}") from None

    verify = {
        "cmd": job.verify_cmd,
        "executed": (None if latest_attempt is None else latest_attempt.verify_executed),
        "passed": None if latest_attempt is None else latest_attempt.verify_passed,
        "exit_code": (None if latest_attempt is None else latest_attempt.verify_exit_code),
        "attempt": latest_attempt_no,
    }
    hashes = {
        "patch_sha256": job.patch_sha256,
        "patch_bytes": job.patch_bytes,
        "result_path": job.result_path,
        "patch_path": job.patch_path,
    }
    payload: dict[str, Any] = {
        "job": _job_summary(job),
        "attempts": [_attempt_summary(attempt) for attempt in attempts],
        "changed_files": changed_files,
        "test_deletions": test_deletions,
        "verify": verify,
        "hashes": hashes,
    }
    diff_text: str | None = None
    if args.diff:
        diff_text = (
            patch_bytes.decode("utf-8", errors="replace") if patch_bytes is not None else None
        )
        payload["diff"] = diff_text
    verify_log_text: str | None = None
    if args.verify_log:
        if latest_attempt_no is not None:
            data = _read_optional_artifact(
                paths,
                _attempt_artifact_ref(job.id, latest_attempt_no, ARTIFACT_VERIFY_LOG_FILENAME),
            )
            if data is not None:
                verify_log_text = data.decode("utf-8", errors="replace")
        payload["verify_log"] = verify_log_text
    result_payload: Any = None
    result_text: str | None = None
    if args.result:
        result_text = _result_text(paths, job, latest_attempt_no)
        if result_text is not None:
            try:
                result_payload = parse_result_json(result_text).to_dict()
            except ValueError:
                result_payload = result_text
        payload["result"] = result_payload
    logs_payload: dict[str, str | None] | None = None
    if args.logs:
        agent_log = verify_log = None
        if latest_attempt_no is not None:
            agent_data = _read_optional_artifact(
                paths,
                _attempt_artifact_ref(job.id, latest_attempt_no, ARTIFACT_AGENT_LOG_FILENAME),
            )
            verify_data = _read_optional_artifact(
                paths,
                _attempt_artifact_ref(job.id, latest_attempt_no, ARTIFACT_VERIFY_LOG_FILENAME),
            )
            if agent_data is not None:
                agent_log = agent_data.decode("utf-8", errors="replace")
            if verify_data is not None:
                verify_log = verify_data.decode("utf-8", errors="replace")
        logs_payload = {"agent": agent_log, "verify": verify_log}
        payload["logs"] = logs_payload

    if args.json:
        print(json.dumps(payload, sort_keys=True))
        return 0

    print(f"Job {job.id}: status={job.status} target_mode={job.target_mode}")
    print(f"harness: {job.agent_harness}")
    if job.repo_path:
        print(f"repo: {job.repo_path} base_ref={job.base_ref} base_sha={job.base_sha}")
    if job.docker_image:
        print(f"image: {job.docker_image}")
    if job.target_container:
        print(f"container: {job.target_container}")
    print(f"prompt: {job.prompt}")
    print(f"verify_cmd: {job.verify_cmd}")
    print(
        "hashes: "
        f"patch_sha256={hashes['patch_sha256']} patch_bytes={hashes['patch_bytes']} "
        f"result_path={hashes['result_path']} patch_path={hashes['patch_path']}"
    )
    print("changed_files: " + (", ".join(changed_files) if changed_files else "(none)"))
    print("test_deletions: " + (", ".join(test_deletions) if test_deletions else "none"))
    print(
        "verify: "
        f"cmd={verify['cmd']!r} executed={verify['executed']} passed={verify['passed']} "
        f"exit_code={verify['exit_code']} attempt={verify['attempt']}"
    )
    if job.last_error:
        print(f"last_error: {job.last_error}")
    for attempt in attempts:
        print(
            f"attempt {attempt.attempt_no}: status={attempt.status} exit_code={attempt.exit_code} "
            f"patch_safety_passed={attempt.patch_safety_passed} "
            f"verify_executed={attempt.verify_executed} verify_passed={attempt.verify_passed} "
            f"verify_exit_code={attempt.verify_exit_code} "
            f"inference_requests={attempt.inference_requests} stop_reason={attempt.stop_reason}"
        )
    if args.diff:
        print("--- diff ---")
        print(diff_text if diff_text is not None else "(no patch)")
    if args.verify_log:
        print("--- verify log ---")
        print(verify_log_text if verify_log_text is not None else "(no verify log)")
    if args.result:
        print("--- result ---")
        if result_payload is None:
            print("(no result)")
        elif isinstance(result_payload, str):
            print(result_payload)
        else:
            print(json.dumps(result_payload, sort_keys=True))
    if args.logs and logs_payload is not None:
        print("--- agent log ---")
        print(logs_payload["agent"] if logs_payload["agent"] is not None else "(no agent log)")
        print("--- verify log ---")
        print(logs_payload["verify"] if logs_payload["verify"] is not None else "(no verify log)")
    return 0


def _read_attempt_logs(
    paths: QueuePaths, job_id: int, attempt_no: int
) -> tuple[str | None, str | None]:
    agent_data = _read_optional_artifact(
        paths, _attempt_artifact_ref(job_id, attempt_no, ARTIFACT_AGENT_LOG_FILENAME)
    )
    verify_data = _read_optional_artifact(
        paths, _attempt_artifact_ref(job_id, attempt_no, ARTIFACT_VERIFY_LOG_FILENAME)
    )
    return (
        agent_data.decode("utf-8", errors="replace") if agent_data is not None else None,
        verify_data.decode("utf-8", errors="replace") if verify_data is not None else None,
    )


def _cmd_logs(args: argparse.Namespace, db: str | None) -> int:
    paths = resolve_queue_paths(db)
    with SqliteQueueStore(paths.db_path) as store:
        job = store.get_job(args.job_id)
        attempt_no = args.attempt if args.attempt is not None else job.attempt_count
        if attempt_no < 1 or attempt_no > job.attempt_count:
            raise QueueCliError(
                f"job {job.id} has no attempt {attempt_no} (attempts: {job.attempt_count})"
            )
        if not args.follow:
            agent_log, verify_log = _read_attempt_logs(paths, job.id, attempt_no)
            if agent_log:
                print(agent_log, end="" if agent_log.endswith("\n") else "\n")
            if verify_log:
                print(verify_log, end="" if verify_log.endswith("\n") else "\n")
            return 0
        stream_refs = (
            _attempt_artifact_ref(job.id, attempt_no, ARTIFACT_AGENT_LOG_FILENAME),
            _attempt_artifact_ref(job.id, attempt_no, ARTIFACT_VERIFY_LOG_FILENAME),
        )
        offsets = [0 for _ in stream_refs]
        decoders = [codecs.getincrementaldecoder("utf-8")("replace") for _ in stream_refs]
        emitted = [False for _ in stream_refs]
        ended_with_newline = [True for _ in stream_refs]

        def _flush_tail(index: int) -> None:
            tail_text = decoders[index].decode(b"", final=True)
            if tail_text:
                print(tail_text, end="", flush=True)
                emitted[index] = True
                ended_with_newline[index] = tail_text.endswith("\n")

        def _emit(index: int, text: str) -> None:
            if not text:
                return
            for earlier in range(index):
                if emitted[earlier] or offsets[earlier] > 0:
                    _flush_tail(earlier)
                if emitted[earlier] and not ended_with_newline[earlier]:
                    print("", flush=True)
                    ended_with_newline[earlier] = True
            print(text, end="", flush=True)
            emitted[index] = True
            ended_with_newline[index] = text.endswith("\n")

        while True:
            attempt_now = store.get_attempt(job.id, attempt_no)
            job_now = store.get_job(job.id)
            done = attempt_now.status != "running" or job_now.status != "running"
            for index, ref in enumerate(stream_refs):
                data = _read_optional_artifact(paths, ref)
                if data is None:
                    continue
                if len(data) < offsets[index]:
                    offsets[index] = 0
                    decoders[index] = codecs.getincrementaldecoder("utf-8")("replace")
                chunk = data[offsets[index] :]
                offsets[index] = len(data)
                if chunk:
                    text = decoders[index].decode(chunk, final=False)
                    if text:
                        _emit(index, text)
            if done:
                for index in range(len(stream_refs)):
                    if offsets[index] > 0 or emitted[index]:
                        _flush_tail(index)
                    if emitted[index] and not ended_with_newline[index]:
                        print("", flush=True)
                        ended_with_newline[index] = True
                    emitted[index] = False
                break
            time.sleep(0.2)
    return 0


def _known_context_length(args: argparse.Namespace) -> int | None:
    """Return the context length the user or the model config states, never a default."""
    explicit = getattr(args, "context_length", None)
    if explicit is None:
        explicit = getattr(args, "max_model_len", None)
    if explicit is not None:
        return int(explicit)
    config_name = getattr(args, "config", None)
    if not isinstance(config_name, str) or not config_name.strip():
        return None
    try:
        vllm = load_model_config(config_name).get("vllm")
    except (FileNotFoundError, ValueError):
        return None  # the provider reports a config that it needs and cannot load
    value = vllm.get("max_model_len") if isinstance(vllm, Mapping) else None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def _known_context_budget(args: argparse.Namespace) -> int | None:
    """Return the known context length minus the reserve, as ``exec`` and ``batch`` do."""
    from commandinfer.cli import DEFAULT_CONTEXT_RESERVE  # that module imports this one

    length = _known_context_length(args)
    if length is None or length <= DEFAULT_CONTEXT_RESERVE:
        return None
    return length - DEFAULT_CONTEXT_RESERVE


def _launch_options(args: argparse.Namespace) -> LaunchOptions:
    """Collect the options of a billed drain; ``plan_launch`` checks them together."""

    def given(name: str, default: Any) -> Any:
        value = getattr(args, name, None)
        return default if value is None else value

    volume_id = getattr(args, "volume_id", None)
    if volume_id == os.environ.get("RUNPOD_VOLUME_ID") and not (volume_id or "").strip():
        volume_id = None  # the default from an empty variable, not an option
    if volume_id is not None and not volume_id.strip():
        raise QueueCliError("--volume-id must not be empty")  # also with --no-volume
    # This key goes to the proxy container and the pod.
    validate_inference_key_value(os.environ.get("VLLM_API_KEY"))
    return LaunchOptions(
        model_config=args.config,
        gpu_type=args.gpu,
        cloud_type=given("cloud_type", "SECURE"),
        volume_id=None if getattr(args, "no_volume", False) else volume_id,
        vllm_overrides={
            name: value
            for name in ("max_model_len", "max_num_seqs")
            if (value := getattr(args, name)) is not None
        },
        startup_timeout_seconds=args.timeout,
        max_runtime_seconds=given("max_runtime", DEFAULT_MAX_RUNTIME_SECONDS),
        max_budget_usd=args.max_budget_usd,
        fixed_cost_usd=given("fixed_cost_usd", 0.0),
        termination_grace_seconds=given(
            "termination_grace_seconds", DEFAULT_TERMINATION_GRACE_SECONDS
        ),
        idle_timeout_seconds=args.idle_timeout,
        max_consecutive_errors=given("max_consecutive_errors", DEFAULT_MAX_CONSECUTIVE_ERRORS),
    )


def _cmd_drain(
    args: argparse.Namespace,
    db: str | None,
    *,
    runner_factory: Callable[..., Any] | None,
    provider_factory: Callable[..., Any] | None,
) -> int:
    try:
        provider_key, entry = resolve_drain_provider(getattr(args, "provider", None))
    except DrainConfigError as exc:
        raise QueueCliError(str(exc)) from None
    validator = getattr(entry, "validate_cli_args", None)
    if callable(validator):
        try:
            validator(args, "drain")
        except ValueError as exc:
            raise QueueCliError(str(exc)) from None
    args.provider = provider_key
    args.provider_explicit = provider_key
    launch: LaunchOptions | None = None
    if provider_key in BILLED_PROVIDERS:
        if args.endpoint_url is not None:
            raise QueueCliError(
                f"--endpoint-url cannot be used with --provider {provider_key}: the drain starts "
                "the pod and uses only its URL"
            )
        if args.config is None:
            args.config = entry.default_model_config
        launch = _launch_options(args)
    else:
        for name, option in _BILLED_ONLY_OPTIONS:
            if getattr(args, name, None) is not None:
                raise QueueCliError(
                    f"{option} has no effect with provider {provider_key!r}, which is not billed"
                )
        for name, option in _BUDGET_OPTIONS:
            if getattr(args, name, None) is not None:
                _warning("drain", f"{option} is ignored: provider {provider_key!r} is not billed")
    paths = resolve_queue_paths(db)
    with SqliteQueueStore(paths.db_path) as store:

        def build_provider(**common: Any) -> Any:
            if provider_factory is not None:
                return provider_factory()
            from_cli_args = getattr(entry, "from_cli_args", None)
            if callable(from_cli_args):
                return from_cli_args(args, **common)
            if callable(entry):
                return entry()
            raise ProviderConfigError(f"provider {provider_key!r} cannot be instantiated")

        upstream_api_key = None
        extra_secret_envs: tuple[str, ...] = ()
        key_env_name = getattr(args, "endpoint_api_key_env", None)
        if isinstance(key_env_name, str) and key_env_name.strip():
            extra_secret_envs = (key_env_name.strip(),)
            upstream_api_key = os.environ.get(key_env_name.strip()) or None
        outcome = run_drain(
            paths=paths,
            store=store,
            provider_key=provider_key,
            provider_name=provider_key,
            build_provider=build_provider,
            runner_factory=runner_factory,
            destination_id=args.destination_id,
            endpoint_url=getattr(args, "endpoint_url", None),
            reconcile_policy=args.reconcile_policy,
            reconcile_terminate_orphans=args.reconcile_terminate_orphans,
            concurrency=args.concurrency,
            docker_concurrency=args.docker_concurrency,
            isolate_network=args.isolate_network,
            proxy_image=args.proxy_image,
            task_image=args.task_image,
            upstream_api_key=upstream_api_key,
            extra_secret_envs=extra_secret_envs,
            context_budget=_known_context_budget(args),
            context_length=_known_context_length(args),
            model_config_name=model_config_name(getattr(args, "config", None)),
            on_warning=lambda message: _warning("drain", message),
            launch=launch,
        )
    if outcome.stop_reason is not None:
        print(
            f"Drain {outcome.drain_id} stopped ({outcome.stop_reason}): "
            f"processed={outcome.processed} failed={outcome.failed}"
        )
    elif outcome.no_candidates:
        print("No claimable jobs matched the destination policy.")
    else:
        print(
            f"Drain {outcome.drain_id} finished: processed={outcome.processed} "
            f"failed={outcome.failed}"
        )
    return outcome.exit_code


def _cmd_apply(args: argparse.Namespace, db: str | None) -> int:
    target_count = sum(
        (
            1 if args.create_branch is not None else 0,
            1 if args.worktree is not None else 0,
            1 if args.in_place else 0,
        )
    )
    if target_count != 1:
        raise QueueCliError("exactly one of --create-branch, --worktree or --in-place is required")
    paths = resolve_queue_paths(db)
    lock = QueueLock(paths)
    lock.acquire()
    try:
        with SqliteQueueStore(paths.db_path) as store:
            result = apply_job(
                store,
                lock,
                args.job_id,
                accept_unverified=args.accept_unverified,
                force=args.force,
                create_branch=args.create_branch,
                worktree=args.worktree,
                in_place=args.in_place,
            )
    finally:
        lock.release()
    print(
        f"Applied job {result.job_id} attempt {result.attempt_no}: "
        f"target_mode={result.target_mode} target={result.target} "
        f"commit={result.applied_commit}"
    )
    return 0


def _cmd_retry(args: argparse.Namespace, db: str | None) -> int:
    paths = resolve_queue_paths(db)
    with SqliteQueueStore(paths.db_path) as store:
        job = store.retry_job(args.job_id, extra_attempts=args.extra_attempts)
    print(
        f"Retried job {job.id}: status={job.status} "
        f"attempt_count={job.attempt_count} max_attempts={job.max_attempts}"
    )
    return 0


def _cmd_cancel(args: argparse.Namespace, db: str | None) -> int:
    paths = resolve_queue_paths(db)
    with SqliteQueueStore(paths.db_path) as store:
        job = store.cancel_job(args.job_id)
    print(f"Cancelled job {job.id}: status={job.status}")
    return 0


def cmd_queue(
    argv: Sequence[str],
    *,
    runner_factory: Callable[..., Any] | None = None,
    provider_factory: Callable[..., Any] | None = None,
) -> int:
    """Entry point for ``commandinfer queue``."""
    _reset_caches()
    argv_list = list(argv)
    subcommand, _ = _locate_queue_subcommand(argv_list)
    provider_context: tuple[str, Any] | None = None
    provider_scan_error: str | None = None
    if subcommand == "drain":
        raw_provider, provider_scan_error = _scan_provider_option(argv_list)
        if provider_scan_error is None and raw_provider is not None:
            try:
                provider_context = resolve_drain_provider(raw_provider)
            except DrainConfigError:
                provider_context = None
    parser = _build_queue_parser(provider_context=provider_context)
    try:
        args = parser.parse_args(argv_list)
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        return int(code) if isinstance(code, int) else 2
    if provider_scan_error is not None:
        _error("drain", provider_scan_error)
        return 2
    db = args.db if getattr(args, "db", None) is not None else getattr(args, "global_db", None)
    command = args.queue_command
    try:
        if command == "add":
            return _cmd_add(args, db)
        if command == "import":
            return _cmd_import(args, db)
        if command == "import-swebench":
            return _cmd_import_swebench(args, db)
        if command == "export-swebench":
            return _cmd_export_swebench(args, db)
        if command == "prepare-terminal-bench":
            return _cmd_prepare_terminal_bench(args)
        if command == "import-terminal-bench":
            return _cmd_import_terminal_bench(args, db)
        if command == "export-terminal-bench":
            return _cmd_export_terminal_bench(args, db)
        if command == "status":
            return _cmd_status(args, db)
        if command == "list":
            return _cmd_list(args, db)
        if command == "show":
            return _cmd_show(args, db)
        if command == "logs":
            return _cmd_logs(args, db)
        if command == "drain":
            return _cmd_drain(
                args,
                db,
                runner_factory=runner_factory,
                provider_factory=provider_factory,
            )
        if command == "apply":
            return _cmd_apply(args, db)
        if command == "retry":
            return _cmd_retry(args, db)
        if command == "cancel":
            return _cmd_cancel(args, db)
        raise QueueCliError(f"unknown queue command {command!r}")
    except KeyboardInterrupt:
        return 130
    except QueuePathError as exc:
        _error(command, str(exc))
        return 2
    except QueueLockError as exc:
        _error(command, str(exc))
        return 3
    except DrainConfigError as exc:
        _error(command, str(exc))
        return 2
    except DrainExecutionError as exc:
        _error(command, str(exc))
        return 1
    except RunnerUnavailableError as exc:
        _error(command, str(exc))
        return 2
    except ApplyAfterWriteError as exc:
        _error(command, str(exc))
        return 1
    except (ApplyDeniedError, ApplyPreconditionError, PatchInspectionError) as exc:
        _error(command, str(exc))
        return 2
    except ApplyError as exc:
        _error(command, str(exc))
        return 1
    except (JobNotFoundError, InvalidTransitionError, ConflictError, PolicyViolationError) as exc:
        _error(command, str(exc))
        return 2
    except QueueStoreError as exc:
        _error(command, str(exc))
        return 2
    except ProviderConfigError as exc:
        _error(command, str(exc))
        return 2
    except QueueCliError as exc:
        _error(command, str(exc))
        return 2
    except ValueError as exc:
        _error(command, str(exc))
        return 2
    except OSError as exc:
        _error(command, str(exc))
        return 2


__all__ = ["QueueCliError", "cmd_queue"]
