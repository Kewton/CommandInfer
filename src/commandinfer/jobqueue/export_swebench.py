"""Export a SWE-bench run for scoring (``queue export-swebench``, Issue #55).

The output folder has the layout that ``scripts/swebench_eval.py`` reads::

    patches/<instance_id>.patch         score --patches-dir, compare
    batch/results.jsonl, summary.json   compare, analyze (batch=)
    runs/<instance_id>/events.jsonl     analyze (runs=)

Nothing is written before every task of the run has been checked, and ``summary.json`` is
written last, so a folder without it is incomplete.  No link is followed, neither when an
artifact is read nor below the output folder.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from commandinfer.jobqueue.apply import (
    PatchInspectionError,
    inspect_patch_bytes,
    read_artifact_bytes,
)
from commandinfer.jobqueue.import_swebench import (
    DATASET_TAG,
    INSTANCE_TAG,
    RUN_TAG,
    tag_value,
    valid_name,
)
from commandinfer.jobqueue.lock import QueuePaths
from commandinfer.jobqueue.store import (
    RECONCILED_AFTER_CRASH,
    RECONCILED_ORPHAN_RUNNING,
    AttemptRecord,
    DrainRecord,
    JobRecord,
    SqliteQueueStore,
)
from commandinfer.runners.image import MAX_EVENTS_BYTES
from commandinfer.runners.local_repo import ARTIFACT_EVENTS_FILENAME

_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
_FILE_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)

# What became of a task's patch (``patch`` in results.jsonl).
PATCH_EXPORTED = "exported"
PATCH_EMPTY = "empty"
PATCH_REFUSED = "refused"  # not extracted, or it failed the safety inspection
PATCH_INTERRUPTED = "interrupted"
PATCH_NONE = "none"  # the attempt failed before a patch was collected


class SwebenchExportError(ValueError):
    """The export is refused and nothing was written (exit 2)."""


@dataclass(frozen=True)
class _Task:
    """One task of the run; ``adopted`` is None when it never started."""

    instance_id: str
    job: JobRecord
    attempts: tuple[AttemptRecord, ...]
    adopted: AttemptRecord | None


@dataclass(frozen=True)
class _Run:
    tasks: tuple[_Task, ...]
    drains: tuple[DrainRecord, ...]
    # Drains that also ran jobs which do not belong to the run.
    shared_drain_ids: tuple[int, ...]
    unknown_drain: bool


def _interrupted(attempt: AttemptRecord) -> bool:
    # After a crash the next drain closes the attempt as "failed" with this reason.
    return (
        attempt.status in ("interrupted", "aborted")
        or attempt.stop_reason == RECONCILED_ORPHAN_RUNNING
    )


def _adopt(attempts: Sequence[AttemptRecord]) -> AttemptRecord | None:
    """The latest finished attempt, else the latest interrupted one."""
    finished = [attempt for attempt in attempts if not _interrupted(attempt)]
    return (finished or list(attempts) or [None])[-1]


def _load_run(store: SqliteQueueStore, run_name: str) -> _Run:
    # One write transaction, so that no drain changes a job between two reads.
    with store.write_transaction():
        jobs = store.list_jobs()
        attempts = {int(job.id): tuple(store.list_attempts(job.id)) for job in jobs}
        drains = {int(drain.id): drain for drain in store.list_drain_runs()}
    selected = sorted(
        (job for job in jobs if tag_value(job, RUN_TAG) == run_name), key=lambda job: job.id
    )
    if not selected:
        raise SwebenchExportError(f"no job belongs to run {run_name!r}")
    tasks: list[_Task] = []
    jobs_by_name: dict[str, list[str]] = {}
    running: list[str] = []
    for job in selected:
        instance_id = tag_value(job, INSTANCE_TAG)
        if instance_id is None or not valid_name(instance_id):
            raise SwebenchExportError(f"job {job.id} has no usable {INSTANCE_TAG!r} tag")
        own = attempts[int(job.id)]
        if job.status == "running" or any(item.status == "running" for item in own):
            running.append(f"{instance_id} (job {job.id})")
        # File names may ignore the case.
        jobs_by_name.setdefault(instance_id.casefold(), []).append(f"{instance_id} (job {job.id})")
        tasks.append(_Task(instance_id, job, own, _adopt(own)))
    duplicates = [name for names in jobs_by_name.values() if len(names) > 1 for name in names]
    if duplicates:
        raise SwebenchExportError(
            f"run {run_name!r} has more than one job for: {', '.join(duplicates)}"
        )
    if running:
        raise SwebenchExportError(f"attempts are still running: {', '.join(running)}")
    own_ids = {int(job.id) for job in selected}
    used = {item.drain_id for task in tasks for item in task.attempts}
    shared = {
        int(item.drain_id)
        for job_id, items in attempts.items()
        if job_id not in own_ids
        for item in items
        if item.drain_id is not None and item.drain_id in used
    }
    return _Run(
        tasks=tuple(tasks),
        drains=tuple(drains[item] for item in sorted(used - {None})),
        shared_drain_ids=tuple(sorted(shared)),
        unknown_drain=None in used,
    )


def _read_patch(paths: QueuePaths, attempt: AttemptRecord) -> tuple[str, bytes]:
    """Return what became of the patch, and its bytes when it is exported."""
    if _interrupted(attempt):
        return PATCH_INTERRUPTED, b""
    if attempt.patch_safety_passed is None:
        return PATCH_NONE, b""
    if not attempt.patch_safety_passed:
        return PATCH_REFUSED, b""
    if not attempt.patch_bytes:
        return PATCH_EMPTY, b""
    if not attempt.patch_path:
        raise PatchInspectionError("the recorded patch has no file")
    artifact = read_artifact_bytes(paths.state_root, attempt.patch_path)
    if (artifact.sha256, artifact.size) != (attempt.patch_sha256, attempt.patch_bytes):
        raise PatchInspectionError("the patch file is not the one that was recorded")
    return PATCH_EXPORTED, inspect_patch_bytes(artifact.data).data


def _read_events(paths: QueuePaths, attempt: AttemptRecord) -> bytes | None:
    ref = f"jobs/{attempt.job_id}/attempt-{attempt.attempt_no}/{ARTIFACT_EVENTS_FILENAME}"
    if not os.path.lexists(paths.state_root / ref):
        return None
    return read_artifact_bytes(paths.state_root, ref, max_bytes=MAX_EVENTS_BYTES).data


def _status(attempt: AttemptRecord, patch: str) -> str:
    """Translate to the words of ``batch``, where "ok" means that the agent exited 0.

    The queue calls an empty patch a failure; ``batch`` does not.
    """
    if _interrupted(attempt):
        return "aborted"
    if attempt.status == "timed_out":
        return "timeout"
    if attempt.status == "succeeded" or (attempt.exit_code == 0 and patch == PATCH_EMPTY):
        return "ok"
    return "failed"


def _seconds(start: str | None, end: str | None) -> float | None:
    if start is None or end is None:
        return None
    return round((datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds(), 3)


def _drain_seconds(drain: DrainRecord) -> float | None:
    if drain.stop_reason == RECONCILED_AFTER_CRASH:
        return None  # finished_at is when the next drain noticed the crash
    return _seconds(drain.started_at, drain.finished_at)


def _total(values: Iterable[float | None], digits: int) -> float | None:
    """Sum the values; one unknown value, or none at all, makes the sum unknown."""
    known = list(values)
    if not known or None in known:
        return None
    return round(sum(value for value in known if value is not None), digits)


def _only(values: Iterable[Any]) -> Any:
    """The value that all have in common, else None."""
    distinct = list(dict.fromkeys(values))
    return distinct[0] if len(distinct) == 1 else None


def _json_object(raw: str | None) -> dict[str, Any]:
    value = json.loads(raw) if raw else {}
    return value if isinstance(value, dict) else {}


def _stop_reason(drains: Sequence[DrainRecord]) -> str | None:
    if not drains or drains[-1].status == "running":
        return None
    last = drains[-1]
    return last.stop_reason or ("interrupted" if last.status == "interrupted" else "completed")


def _summary(run: _Run, run_name: str, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Build ``summary.json`` with the keys of ``batch``, then those of the queue."""

    def count(key: str, value: str) -> int:
        return sum(row[key] == value for row in rows)

    succeeded, timed_out = count("status", "ok"), count("status", "timeout")
    aborted = count("status", "aborted")
    costs = [None if run.unknown_drain else drain.total_cost_usd for drain in run.drains]
    seconds = [None if run.unknown_drain else _drain_seconds(drain) for drain in run.drains]
    cost = _total(costs, 6)
    details = [_json_object(drain.summary_json) for drain in run.drains]
    ends = [drain.finished_at for drain in run.drains]
    return {
        "batch_id": run_name,
        "started_at": min((d.started_at for d in run.drains if d.started_at), default=None),
        "ended_at": max((end for end in ends if end), default=None) if None not in ends else None,
        "wall_s": _total(seconds, 3),
        "provider": _only(drain.provider_name for drain in run.drains),
        "gpu_type": _only((item.get("provider") or {}).get("gpu_type") for item in details),
        "served_model_name": _only(
            task.adopted.model_name for task in run.tasks if task.adopted is not None
        ),
        "concurrency": _only(item.get("concurrency") for item in details),
        "docker_concurrency": None,
        "isolate_network": True,
        "total_manifest_tasks": len(run.tasks),
        "completed_tasks": len(rows),
        "succeeded": succeeded,
        "failed": len(rows) - succeeded - aborted,
        "timed_out": timed_out,
        "aborted": aborted,
        "unstarted": len(run.tasks) - len(rows),
        "stop_reason": _stop_reason(run.drains),
        "estimated_cost_usd": cost,
        "cost_per_task_usd": round(cost / len(rows), 6) if cost is not None and rows else None,
        "cost_per_succeeded_task_usd": (
            round(cost / succeeded, 6) if cost is not None and succeeded else None
        ),
        "vllm_metrics": None,
        "docker_cleanup": None,
        "source": "queue",
        "datasets": sorted({tag_value(task.job, DATASET_TAG) or "unknown" for task in run.tasks}),
        "patches": {
            name: count("patch", name)
            for name in (
                *(PATCH_EXPORTED, PATCH_EMPTY, PATCH_REFUSED),
                *(PATCH_INTERRUPTED, PATCH_NONE),
            )
        },
        "drains": [
            {
                "id": drain.id,
                "status": drain.status,
                "stop_reason": drain.stop_reason,
                "wall_s": _drain_seconds(drain),
                "cost_usd": drain.total_cost_usd,
            }
            for drain in run.drains
        ],
        # Not empty: wall_s and the cost include jobs that do not belong to the run.
        "shared_drain_ids": list(run.shared_drain_ids),
    }


def _refuse_used_folder(out: Path) -> None:
    try:
        fd = os.open(out, _DIR_FLAGS)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise SwebenchExportError(f"--out must be a real folder: {exc.strerror}") from None
    try:
        if os.listdir(fd):
            raise SwebenchExportError("--out must be a new or an empty folder")
    finally:
        os.close(fd)


class _Folder:
    """A folder that is written through its descriptor, so that no link is followed."""

    def __init__(self, fd: int) -> None:
        self._fd = fd

    def __enter__(self) -> _Folder:
        return self

    def __exit__(self, *_exc: object) -> None:
        os.close(self._fd)

    def folder(self, name: str) -> _Folder:
        os.mkdir(name, 0o700, dir_fd=self._fd)
        return _Folder(os.open(name, _DIR_FLAGS, dir_fd=self._fd))

    def write(self, name: str, data: bytes) -> None:
        with os.fdopen(os.open(name, _FILE_FLAGS, 0o600, dir_fd=self._fd), "wb") as handle:
            handle.write(data)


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
    run = _load_run(store, run_name)
    rows: list[dict[str, Any]] = []
    patches: dict[str, bytes] = {}
    events: dict[str, AttemptRecord] = {}
    problems: list[str] = []
    for task in run.tasks:
        attempt = task.adopted
        if attempt is None:
            continue
        try:
            patch, data = _read_patch(paths, attempt)
            if _read_events(paths, attempt) is not None:
                events[task.instance_id] = attempt
        except PatchInspectionError as exc:
            problems.append(f"{task.instance_id} (job {task.job.id}): {exc}")
            continue
        if patch == PATCH_EXPORTED:
            patches[task.instance_id] = data
        rows.append(
            {
                "id": task.instance_id,
                "status": _status(attempt, patch),
                "exit_code": attempt.exit_code,
                "wall_s": _seconds(attempt.started_at, attempt.finished_at),
                "started_at": attempt.started_at,
                "ended_at": attempt.finished_at,
                "patch": patch,
                "job_id": task.job.id,
                "attempt": attempt.attempt_no,
            }
        )
    if problems:
        raise SwebenchExportError("nothing was written:\n  " + "\n  ".join(problems))
    summary = _summary(run, run_name, rows)
    if run.shared_drain_ids:
        warn(
            "time and cost include jobs that do not belong to the run, in drain "
            + ", ".join(str(item) for item in run.shared_drain_ids)
        )

    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    _refuse_used_folder(out)
    with _Folder(os.open(out, _DIR_FLAGS)) as root:
        with root.folder("patches") as folder:
            for instance_id, data in patches.items():
                folder.write(f"{instance_id}.patch", data)
        with root.folder("runs") as runs:
            for instance_id, attempt in events.items():
                # Read again: all of them together may not fit in memory.
                content = _read_events(paths, attempt)
                with runs.folder(instance_id) as folder:
                    folder.write(ARTIFACT_EVENTS_FILENAME, content or b"")
        with root.folder("batch") as batch:
            lines = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
            batch.write("results.jsonl", lines.encode("utf-8"))
            text = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
            batch.write("summary.json", text.encode("utf-8"))
    return summary


__all__ = ["SwebenchExportError", "export_run"]
