"""Export a Terminal-Bench run (``queue export-terminal-bench``, Issue #133).

The output folder has the layout of ``queue export-swebench`` without ``patches/``::

    batch/results.jsonl, summary.json
    runs/<task id>/events.jsonl

The keys that both exports have mean the same.  What Harbor's verifier printed and the error
texts of an attempt stay in the queue: they may quote the grading.

A result is taken only from an attempt whose ``harbor_result.json`` agrees with the attempt's
row in the database.  If one does not, nothing is written.

For 4.1 (Issue #144) the rows and the summary also say which tasks ran with a shorter limit than
their own, and which settings of a task (MCP servers, skills) the agent was not given.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from commandinfer.jobqueue.apply import PatchInspectionError
from commandinfer.jobqueue.export_swebench import (
    PATCH_INTERRUPTED,
    PATCH_NONE,
    _Folder,
    _interrupted,
    _load_run,
    _only,
    _read_events,
    _refuse_used_folder,
    _row,
    _Run,
    _summary,
    _Task,
    _total,
    _warn_about_run,
    _write_batch,
    _write_out,
    _write_runs,
)
from commandinfer.jobqueue.import_swebench import tag_value
from commandinfer.jobqueue.import_terminal_bench import (
    BENCHMARK,
    COMMIT_TAG,
    OFFICIAL_TIMEOUT_TAG,
    RUN_TAG,
    SCOPE_FULL,
    SCOPE_PARTIAL,
    SCOPE_TAG,
    TASK_TAG,
    TOOLS_TAG,
    TOTAL_TASKS,
    VERSION_TAG,
    pinned_images,
)
from commandinfer.jobqueue.lock import QueuePaths
from commandinfer.jobqueue.provider_session import SignalGuard
from commandinfer.jobqueue.store import AttemptRecord, SqliteQueueStore
from commandinfer.runners.harbor import (
    ARTIFACT_HARBOR_RESULT_FILENAME,
    DEFAULT_AGENT_TIMEOUT_SECONDS,
    EXCLUDED_TASKS,
    OUTCOME_CORRECT,
    OUTCOME_FAILED,
    OUTCOME_INCORRECT,
    OUTCOME_SCORING_FAILED,
)
from commandinfer.runners.local_repo import ARTIFACT_AGENT_LOG_FILENAME

OUTCOME_ABORTED = "aborted"  # the drain stopped or crashed before the attempt ended
_OUTCOMES = (
    *(OUTCOME_CORRECT, OUTCOME_INCORRECT, OUTCOME_SCORING_FAILED),
    *(OUTCOME_FAILED, OUTCOME_ABORTED),
)
# All that is read of harbor_result.json; the rest may hold text of the grading.
_FACTS = (
    *("benchmark", "benchmark_version", "task_id", "harbor_version"),
    *("outcome", "reward", "isolated", "agent_timed_out", "agent_exit_code"),
    *("agent_timeout_seconds", "official_agent_timeout_seconds"),
)
# Read besides for a version whose images were made and whose limit may be shortened.
_PINNED_FACTS = ("agent_timeout_shortened", "task_tools_not_given")
_TURN_EVENT = "provider_turn_duration"
# The note that the runner puts at the end of agent.log when it cut events.jsonl.
_CUT_NOTE = b"\n[events.jsonl truncated to "


class TerminalBenchExportError(ValueError):
    """The export is refused and nothing was written (exit 2)."""


@dataclass(frozen=True)
class _Identity:
    """What all tasks of the run have in common."""

    version: str
    commit: str
    scope: str


@dataclass(frozen=True)
class _Recorded:
    """What the import recorded about a job's limit and the settings it did not give."""

    limit: int
    official: int
    # Only for a version with made images.
    tools: dict[str, Any] | None = None

    @property
    def shortened(self) -> bool | None:
        return None if self.tools is None else self.limit < self.official


@dataclass
class _Collected:
    rows: list[dict[str, Any]] = field(default_factory=list)
    events: dict[str, tuple[AttemptRecord, str]] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)
    recorded: dict[str, _Recorded] = field(default_factory=dict)


def _identity(run: _Run, run_name: str) -> _Identity:
    def common(prefix: str, what: str) -> str:
        values = {tag_value(task.job, prefix) for task in run.tasks}
        value = values.pop() if len(values) == 1 else None
        if value is None:
            raise TerminalBenchExportError(f"run {run_name!r} does not have exactly one {what}")
        return value

    version = common(VERSION_TAG, "version")
    if version not in TOTAL_TASKS:
        raise TerminalBenchExportError(f"version {version!r} is not supported")
    # The tag alone does not count: the run must really hold every task that is not excluded.
    complete = len(run.tasks) == TOTAL_TASKS[version] - len(EXCLUDED_TASKS[version])
    full = complete and {tag_value(task.job, SCOPE_TAG) for task in run.tasks} == {SCOPE_FULL}
    return _Identity(
        version=version,
        commit=common(COMMIT_TAG, "commit"),
        scope=SCOPE_FULL if full else SCOPE_PARTIAL,
    )


def _object(raw: str | bytes | None, what: str) -> dict[str, Any]:
    try:
        value = json.loads(raw) if raw else {}
    except (ValueError, RecursionError):
        value = None
    if not isinstance(value, dict):
        raise PatchInspectionError(f"{what} is not a JSON object")
    return value


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _read_facts(
    paths: QueuePaths,
    task: _Task,
    attempt: AttemptRecord,
    identity: _Identity,
    tags: _Recorded,
) -> dict[str, Any]:
    """Return the :data:`_FACTS` of a finished attempt; raise when the records disagree.

    Empty for an attempt that failed before its preparation: it left no folder.
    """
    metadata = _object(attempt.runner_metadata_json, "the metadata of the attempt")
    artifact = _read_events(paths, attempt, ARTIFACT_HARBOR_RESULT_FILENAME)
    if artifact is None:
        folder = paths.jobs_dir / str(attempt.job_id) / f"attempt-{attempt.attempt_no}"
        if metadata or os.path.lexists(folder):
            raise PatchInspectionError(f"{ARTIFACT_HARBOR_RESULT_FILENAME} is missing")
        return {}
    data = _object(artifact.data, ARTIFACT_HARBOR_RESULT_FILENAME)
    if data.get("schema_version") != 1:
        raise PatchInspectionError(f"{ARTIFACT_HARBOR_RESULT_FILENAME} has an unknown version")
    pinned = pinned_images(identity.version)
    facts = {name: data.get(name) for name in (*_FACTS, *(_PINNED_FACTS * pinned))}
    outcome = facts["outcome"]
    finished = outcome != OUTCOME_FAILED
    recorded = metadata.get("harbor")
    # The runner ignores it when it cannot record an attempt that failed anyway.
    if finished or recorded is not None:
        if not isinstance(recorded, Mapping):
            raise PatchInspectionError("the attempt did not record its result")
        if any(recorded.get(name) != value for name, value in facts.items()):
            raise PatchInspectionError(
                f"{ARTIFACT_HARBOR_RESULT_FILENAME} is not what the attempt recorded"
            )

    def require(condition: bool, name: str) -> None:
        if not condition:
            raise PatchInspectionError(
                f"{name} in {ARTIFACT_HARBOR_RESULT_FILENAME} contradicts the attempt"
            )

    # An attempt that failed early may not have come to a fact.
    def known(name: str, valid: Callable[[Any], bool]) -> None:
        require(valid(facts[name]) or (not finished and facts[name] is None), name)

    known("benchmark", lambda value: value == BENCHMARK)
    known("benchmark_version", lambda value: value == identity.version)
    known("task_id", lambda value: value == task.instance_id)
    known("harbor_version", lambda value: isinstance(value, str))
    known("isolated", lambda value: isinstance(value, bool))
    known("agent_timed_out", lambda value: isinstance(value, bool))
    known("agent_exit_code", lambda value: type(value) is int)
    limit = task.job.timeout_seconds
    known("agent_timeout_seconds", lambda value: value == limit)
    official = tags.official
    # The import rounds the official limit up; another value means that the task has changed.
    known(
        "official_agent_timeout_seconds",
        lambda value: _number(value) and math.ceil(value) == official,
    )
    if pinned:
        known(
            "agent_timeout_shortened",
            lambda value: isinstance(value, bool) and value == tags.shortened,
        )
        known("task_tools_not_given", lambda value: value == tags.tools)

    reward, timed_out = facts["reward"], attempt.status == "timed_out"
    if outcome == OUTCOME_CORRECT:
        require(_number(reward) and reward >= 1, "reward")
        require(attempt.verify_passed == 1 and not timed_out, "outcome")
    elif outcome == OUTCOME_INCORRECT:
        require(_number(reward) and reward < 1, "reward")
        require(attempt.verify_passed == 0, "outcome")
    else:
        require(outcome in (OUTCOME_SCORING_FAILED, OUTCOME_FAILED), "outcome")
        # An attempt that failed in the cleanup after the grading still has its reward.
        require(reward is None or (not finished and _number(reward)), "reward")
        # It does not count: the attempt as a whole failed.
        facts["reward"] = None
        require(attempt.verify_passed is None, "outcome")
    require((attempt.result_path is not None) == finished, "outcome")
    if outcome in (OUTCOME_INCORRECT, OUTCOME_SCORING_FAILED):
        require(facts["agent_timed_out"] == timed_out, "agent_timed_out")
    return facts


def _recorded(task: _Task, identity: _Identity) -> _Recorded:
    """Read the job's tags of a version with made images; 2.1 has none and uses its limit."""
    limit = task.job.timeout_seconds
    if not pinned_images(identity.version):
        return _Recorded(limit=limit, official=limit)
    try:
        raw = tag_value(task.job, OFFICIAL_TIMEOUT_TAG)
        tools_raw = tag_value(task.job, TOOLS_TAG)
    except ValueError as exc:
        raise PatchInspectionError(str(exc)) from None
    if raw is None or not re.fullmatch(r"[1-9][0-9]*", raw):
        raise PatchInspectionError("the job does not record a valid official time limit")
    official, cap = int(raw), DEFAULT_AGENT_TIMEOUT_SECONDS[identity.version]
    if limit != min(official, cap):
        raise PatchInspectionError(
            f"the time limit of the job is not the shorter of its official one and {cap}"
        )
    try:
        tools = json.loads(tools_raw) if tools_raw is not None else None
    except (ValueError, RecursionError):
        tools = None
    if not _tools_not_given(tools):
        raise PatchInspectionError("the job does not record the settings it was not given")
    return _Recorded(limit=limit, official=official, tools=tools)


def _tools_not_given(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and set(value) == {"mcp_servers", "skills"}
        and isinstance(value["mcp_servers"], list)
        and all(isinstance(name, str) for name in value["mcp_servers"])
        and isinstance(value["skills"], bool)
    )


def _reported_tokens(events: bytes | None) -> tuple[int | None, int | None]:
    """Sum the prompt and completion tokens that the agent noted for its model calls.

    A sum is None when the events are missing or broken, or when one call has no number: a
    smaller sum would look like a cheaper run.
    """
    if not events or not events.endswith(b"\n"):
        return None, None
    counts: dict[str, list[int | None]] = {"prompt_eval_count": [], "eval_count": []}
    for line in events.split(b"\n"):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except (ValueError, RecursionError):
            return None, None
        if not isinstance(event, dict):
            return None, None
        if event.get("event") == _TURN_EVENT:
            for name, values in counts.items():
                value = event.get(name)
                values.append(value if type(value) is int and value >= 0 else None)
    prompt, completion = (_total(values, 0) for values in counts.values())
    return (
        None if prompt is None else int(prompt),
        None if completion is None else int(completion),
    )


def _events_complete(paths: QueuePaths, attempt: AttemptRecord) -> bool:
    """Say whether the runner kept all events; without agent.log that is not known."""
    if attempt.result_path is None:
        return False
    log = _read_events(paths, attempt, ARTIFACT_AGENT_LOG_FILENAME)
    return log is not None and _CUT_NOTE not in log.data[-200:]


def _status(attempt: AttemptRecord, outcome: str) -> str:
    """Translate to the words of ``batch``; "ok" means a correct answer, also after a timeout."""
    if outcome == OUTCOME_ABORTED:
        return "aborted"
    if outcome == OUTCOME_CORRECT:
        return "ok"
    return "timeout" if attempt.status == "timed_out" else "failed"


def _collect(paths: QueuePaths, run: _Run, identity: _Identity) -> _Collected:
    result = _Collected()
    for task in run.tasks:
        try:
            recorded = result.recorded[task.instance_id] = _recorded(task, identity)
        except PatchInspectionError as exc:
            result.problems.append(f"{task.instance_id} (job {task.job.id}): {exc}")
            continue
        attempt = task.adopted
        if attempt is None:
            continue
        interrupted = _interrupted(attempt)
        tokens: tuple[int | None, int | None] = (None, None)
        try:
            facts = {} if interrupted else _read_facts(paths, task, attempt, identity, recorded)
            found = _read_events(paths, attempt)
            if found is not None:
                result.events[task.instance_id] = (attempt, found.sha256)
                if _events_complete(paths, attempt):
                    tokens = _reported_tokens(found.data)
        except PatchInspectionError as exc:
            result.problems.append(f"{task.instance_id} (job {task.job.id}): {exc}")
            continue
        outcome = OUTCOME_ABORTED if interrupted else facts.get("outcome", OUTCOME_FAILED)
        result.rows.append(
            {
                **_row(
                    task,
                    attempt,
                    status=_status(attempt, outcome),
                    # There is never a patch; the key says so in the words of the other export.
                    patch=PATCH_INTERRUPTED if interrupted else PATCH_NONE,
                ),
                "outcome": outcome,
                "reward": facts.get("reward"),
                "stop_reason": attempt.stop_reason,
                "stop_class": attempt.stop_class,
                "agent_exit_code": facts.get("agent_exit_code"),
                "agent_timed_out": facts.get("agent_timed_out"),
                "agent_timeout_seconds": task.job.timeout_seconds,
                "official_agent_timeout_seconds": facts.get("official_agent_timeout_seconds"),
                "isolated": facts.get("isolated"),
                "harbor_version": facts.get("harbor_version"),
                "inference_requests": attempt.inference_requests,
                # Measured by the proxy, then what the agent says about itself.
                "prompt_tokens": attempt.prompt_tokens,
                "completion_tokens": attempt.completion_tokens,
                "agent_reported_prompt_tokens": tokens[0],
                "agent_reported_completion_tokens": tokens[1],
                **(
                    {
                        "agent_timeout_shortened": recorded.shortened,
                        "task_tools_not_given": recorded.tools,
                    }
                    if pinned_images(identity.version)
                    else {}
                ),
            }
        )
    return result


def _score(correct: int, tasks: int | None) -> dict[str, Any]:
    return {
        "correct": None if tasks is None else correct,
        "tasks": tasks,
        "score": None if tasks is None else round(correct / tasks, 6),
    }


def _bench_summary(
    run: _Run, identity: _Identity, rows: list[dict[str, Any]], recorded: Mapping[str, _Recorded]
) -> dict[str, Any]:
    """The part of ``summary.json`` that ``export-swebench`` does not have."""
    outcomes = {name: sum(row["outcome"] == name for row in rows) for name in _OUTCOMES}
    correct = outcomes[OUTCOME_CORRECT]
    limits = [task.job.timeout_seconds for task in run.tasks]
    full = identity.scope == SCOPE_FULL
    return {
        "benchmark": BENCHMARK,
        "benchmark_version": identity.version,
        "benchmark_commit": identity.commit,
        "harbor_version": _only(row["harbor_version"] for row in rows if row["harbor_version"]),
        "scope": identity.scope,
        "excluded_tasks": sorted(EXCLUDED_TASKS[identity.version]),
        "outcomes": outcomes,
        # Tasks without a grade count as not correct in both scores.
        "ungraded": len(run.tasks) - correct - outcomes[OUTCOME_INCORRECT],
        "score_without_excluded": _score(correct, len(run.tasks)),
        # Unknown for a part of the tasks.
        "score_all_tasks": _score(correct, TOTAL_TASKS[identity.version] if full else None),
        # Tasks whose result comes from a second or later attempt.
        "retried_tasks": sum(row["attempt"] > 1 for row in rows),
        "isolated": bool(rows) and all(row["isolated"] is True for row in rows),
        "comparable_to_official_leaderboard": False,
        "agent_timeout_seconds": {"min": min(limits), "max": max(limits)},
        "agent_timeout_policy": "official",
        "agent_reported_tokens": {
            name: _total((row[f"agent_reported_{name}_tokens"] for row in rows), 0)
            for name in ("prompt", "completion")
        },
        **(_pinned_summary(identity, recorded) if pinned_images(identity.version) else {}),
    }


def _pinned_summary(identity: _Identity, recorded: Mapping[str, _Recorded]) -> dict[str, Any]:
    """The time limits and the settings not given, from what the import recorded for every task."""
    officials = [item.official for item in recorded.values()]
    not_given = {
        task: item.tools
        for task, item in recorded.items()
        if item.tools and (item.tools["mcp_servers"] or item.tools["skills"])
    }
    return {
        # The shorter of the task's own limit and the cap.
        "agent_timeout_policy": "official_capped",
        "agent_timeout_cap_seconds": DEFAULT_AGENT_TIMEOUT_SECONDS[identity.version],
        "official_agent_timeout_seconds": {"min": min(officials), "max": max(officials)},
        "agent_timeout_shortened_tasks": sorted(
            t for t, item in recorded.items() if item.shortened
        ),
        # By task: the MCP servers and skills of the task that the agent was not given.
        "task_tools_not_given": dict(sorted(not_given.items())),
    }


def export_run(
    store: SqliteQueueStore,
    paths: QueuePaths,
    *,
    run_name: str,
    out: Path,
    warn: Callable[[str], None],
) -> dict[str, Any]:
    """Write the run below ``out`` and return the content of ``summary.json``."""
    _refuse_used_folder(out)
    run = _load_run(store, run_name, run_tag=RUN_TAG, task_tag=TASK_TAG)
    identity = _identity(run, run_name)
    collected = _collect(paths, run, identity)
    if collected.problems:
        raise TerminalBenchExportError("nothing was written:\n  " + "\n  ".join(collected.problems))
    rows = collected.rows
    summary = {
        **_summary(run, run_name, rows),
        "datasets": [f"{BENCHMARK}@{identity.version}"],
        **_bench_summary(run, identity, rows, collected.recorded),
    }
    _warn_about_run(run, warn)

    def fill(root: _Folder, guard: SignalGuard) -> None:
        _write_runs(root, guard, paths, collected.events)
        _write_batch(root, rows, summary)

    _refuse_used_folder(out)
    _write_out(out, fill)
    return summary


__all__ = ["TerminalBenchExportError", "export_run"]
