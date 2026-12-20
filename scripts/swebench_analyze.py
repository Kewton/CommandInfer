"""Analysis of repeated SWE-bench runs (Issue #21): ``swebench_eval.py analyze``.

One run is one attempt at a task set. A run may be split over several batch
directories (stopped and resumed, or re-run on another Pod); all of them are
merged. Only tasks that *finished* in a run (batch status ``ok``, ``failed`` or
``timeout``) count for that run: unstarted, aborted and spawn-error tasks are
neither resolved nor unresolved.

Outputs (Markdown or JSON):

1. Per-task table: resolved ``k`` of ``N`` runs, and the distribution of ``k``.
2. Paired comparisons (``--compare A:B``) on tasks finished on both sides only.
   1-vs-1: exact McNemar. Group-vs-group: per-task mean resolve-rate difference
   with an exact task-level sign test and paired sign-flip permutation test
   (repeats of one task are never pooled into one McNemar table).
3. Mechanism counts per run: empty patches by stop reason, abnormal stops,
   failures on tasks solved in another run (empty / breaks ``PASS_TO_PASS`` /
   fails only ``FAIL_TO_PASS``), trajectories with a network command attempt.
4. Sub-denominators (``--exclude-ids FILE``): full and reduced figures side by side.
5. Isolation audit. ``events.jsonl`` holds no tool output, so exit status 0 of a
   network command is never reported as a connection. Commands are split by
   shape into ``net_cmd_status_ok_swallowed`` / ``net_cmd_status_ok_plain``; the
   proxy-side counts (sidecar ``403`` refusals, upstream errors) are the actual
   isolation evidence.

Nothing here reads the gold patch. ``PASS_TO_PASS`` / ``FAIL_TO_PASS`` results come
from the official evaluation output of a finished run and are only reported.
"""

from __future__ import annotations

import json
import math
import re
import shlex
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FINISHED_STATUSES = frozenset({"ok", "failed", "timeout"})
# Written by swebench_task_runner.py --retry-empty-patch (Issue #22).
ATTEMPTS_FILENAME = "attempts.json"
PROXY_LOG_NAME = "vllm_proxy.stderr.log"

REPEATS_NOTE = (
    "Rule of thumb from 4 repeats x 100 random SWE-bench Verified tasks (about 29 tasks "
    "change outcome between runs): with 4 repeats per condition a difference smaller than "
    "about 5 tasks is not detectable; about 11 repeats are needed for 3 tasks and about "
    "24 for 2 tasks."
)

STOP_CLASSES = (
    "completed",
    "budget",
    "wall_clock",
    "guard",
    "offline",
    "hidden_path",
    "policy_blocked",
    "stream",
    "other",
    "no_stop_event",
    "no_events",
)
NORMAL_STOP_CLASSES = frozenset({"completed", "budget"})
FAILURE_SPLIT_KEYS = (
    "empty",
    "breaks_pass_to_pass",
    "fails_only_fail_to_pass",
    "other",
    "no_report",
)

NET_ATTEMPT_RE = re.compile(
    r"\b(?:curl|wget)\b"
    r"|\bpip3?\s+(?:download|index)\b"
    r"|\bgit\s+(?:fetch|clone|pull|push|ls-remote)\b"
    r"|\b(?:urlopen|urllib\.request|requests\.(?:get|post|head)|httpx\.(?:get|post)|socket\.create_connection)\b"
)
NET_COMMANDS = frozenset({"curl", "wget"})
_SUBST_NET_RE = re.compile(r"(?:\$\(|`)\s*(?:[^`)]*?\s)?(?:curl|wget)\b")
# Operators after a network command that make the command's exit status not its own.
SWALLOWING_OPERATORS = frozenset({"||", ";", "|", "|&", "&", "\n"})
_WRAPPER_COMMANDS = frozenset({"sudo", "command", "exec", "nohup", "time", "env", "stdbuf", "nice"})
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")


# ---------------------------------------------------------------------------
# Input specs
# ---------------------------------------------------------------------------


@dataclass
class RunSpec:
    label: str
    group: str | None = None
    batch_dirs: list[Path] = field(default_factory=list)
    runs_dir: Path | None = None
    eval_json: Path | None = None
    reports_dir: Path | None = None


_SPEC_KEYS = {
    "label": "label",
    "group": "group",
    "batch": "batch",
    "batch_dir": "batch",
    "batch_dirs": "batch",
    "runs": "runs",
    "runs_dir": "runs",
    "eval": "eval",
    "eval_json": "eval",
    "reports": "reports",
    "reports_dir": "reports",
}


def parse_run_spec(spec: str) -> RunSpec:
    """Parse ``label=A1,group=A,batch=DIR,batch=DIR2,runs=DIR,eval=FILE,reports=DIR``.

    ``batch`` may repeat (a run split over several batch directories). ``runs`` (the
    ``events.jsonl`` directory) and ``reports`` (official per-instance evaluation logs)
    are read by the mechanism counts and isolation audit.
    """
    fields: dict[str, Any] = {"batch": []}
    for raw in spec.split(","):
        part = raw.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"Invalid --run field {part!r} in {spec!r} (expected key=value)")
        key, value = part.split("=", 1)
        canon = _SPEC_KEYS.get(key.strip())
        if canon is None:
            raise ValueError(
                f"Unknown --run key {key!r} in {spec!r}; known: {sorted(set(_SPEC_KEYS.values()))}"
            )
        value = value.strip()
        if canon == "batch":
            fields["batch"].append(value)
        elif canon in fields:
            raise ValueError(f"Duplicate --run key {key!r} in {spec!r}")
        else:
            fields[canon] = value
    return _run_spec_from_fields(fields, source=spec)


def _run_spec_from_fields(fields: Mapping[str, Any], *, source: str) -> RunSpec:
    label = str(fields.get("label") or "").strip()
    if not label:
        raise ValueError(f"Run spec has no label: {source!r}")
    if ":" in label:
        raise ValueError(f"Run label must not contain ':' ({label!r})")
    batches = fields.get("batch") or []
    if isinstance(batches, str):
        batches = [batches]

    def _opt(key: str) -> Path | None:
        val = fields.get(key)
        return Path(val) if val else None

    group = str(fields["group"]).strip() if fields.get("group") else None
    if group and ":" in group:
        raise ValueError(f"Run group must not contain ':' ({group!r})")
    return RunSpec(
        label=label,
        group=group,
        batch_dirs=[Path(b) for b in batches if str(b).strip()],
        runs_dir=_opt("runs"),
        eval_json=_opt("eval"),
        reports_dir=_opt("reports"),
    )


def load_run_manifest(path: Path) -> list[RunSpec]:
    """Load ``{"runs": [{"label", "group", "batch_dirs", "runs_dir", "eval_json", "reports_dir"}]}``.

    A bare list of run objects is also accepted. Relative paths resolve against
    the manifest's directory.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data.get("runs") if isinstance(data, Mapping) else data
    if not isinstance(items, list):
        raise ValueError(f"Manifest {path} must be a list or an object with a 'runs' list")
    base = path.parent
    specs: list[RunSpec] = []
    for idx, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise ValueError(f"Manifest {path} entry {idx} is not an object")
        fields: dict[str, Any] = {}
        for key, value in item.items():
            canon = _SPEC_KEYS.get(key)
            if canon is None:
                raise ValueError(f"Unknown manifest key {key!r} in entry {idx} of {path}")
            fields[canon] = value
        for key in ("batch", "runs", "eval", "reports"):
            val = fields.get(key)
            if not val:
                continue
            if key == "batch":
                vals = [val] if isinstance(val, str) else list(val)
                fields[key] = [str(_resolve(base, v)) for v in vals]
            else:
                fields[key] = str(_resolve(base, val))
        specs.append(_run_spec_from_fields(fields, source=f"{path}#{idx}"))
    return specs


def _resolve(base: Path, value: Any) -> Path:
    p = Path(str(value)).expanduser()
    return p if p.is_absolute() else base / p


def load_id_file(path: Path) -> list[str]:
    """One instance id per line; blank lines and ``#`` comments are ignored."""
    ids: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.split("#", 1)[0].strip()
        if s:
            ids.append(s)
    return ids


def load_dataset_ids(path: Path) -> list[str]:
    ids: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            ids.append(str(json.loads(line)["instance_id"]))
    return ids


# ---------------------------------------------------------------------------
# Shell command shape (isolation audit)
# ---------------------------------------------------------------------------


def split_shell_segments(cmd: str) -> list[tuple[str, str | None]]:
    """Split a shell command into top-level simple commands.

    Returns ``(segment, operator_after)`` pairs. Quotes, ``$(...)`` and backticks
    are respected; redirections such as ``2>&1`` / ``&>`` are not operators.
    """
    segments: list[tuple[str, str | None]] = []
    buf: list[str] = []
    i = 0
    n = len(cmd)
    quote: str | None = None
    depth = 0
    in_backtick = False

    def flush(op: str | None) -> None:
        seg = "".join(buf).strip()
        buf.clear()
        if seg or op is not None:
            segments.append((seg, op))

    while i < n:
        ch = cmd[i]
        if quote == "'":
            buf.append(ch)
            if ch == "'":
                quote = None
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            buf.append(cmd[i : i + 2])
            i += 2
            continue
        if quote == '"':
            buf.append(ch)
            if ch == '"':
                quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
            i += 1
            continue
        if ch == "`":
            in_backtick = not in_backtick
            buf.append(ch)
            i += 1
            continue
        if cmd.startswith("$(", i):
            depth += 1
            buf.append("$(")
            i += 2
            continue
        if ch == "(" and depth > 0:
            depth += 1
        if ch == ")" and depth > 0:
            depth -= 1
            buf.append(ch)
            i += 1
            continue
        if depth > 0 or in_backtick:
            buf.append(ch)
            i += 1
            continue
        two = cmd[i : i + 2]
        if two in ("||", "&&", "|&"):
            flush(two)
            i += 2
            continue
        if ch == "|":
            flush("|")
            i += 1
            continue
        if ch in (";", "\n"):
            flush(ch)
            i += 1
            continue
        if ch == "&":
            prev = cmd[i - 1] if i > 0 else ""
            nxt = cmd[i + 1] if i + 1 < n else ""
            if prev in "<>" or nxt == ">":
                buf.append(ch)
                i += 1
                continue
            flush("&")
            i += 1
            continue
        buf.append(ch)
        i += 1
    flush(None)
    # Drop a trailing empty segment created by a terminating ';' / '&'.
    while segments and not segments[-1][0] and segments[-1][1] is None:
        segments.pop()
    return segments


def _command_word(segment: str) -> str | None:
    try:
        words = shlex.split(segment, comments=False, posix=True)
    except ValueError:
        words = segment.split()
    idx = 0
    while idx < len(words):
        w = words[idx]
        if w in ("(", "{", "!"):
            idx += 1
            continue
        w = w.lstrip("({")
        if not w or _ENV_ASSIGN_RE.match(w):
            idx += 1
            continue
        base = w.rsplit("/", 1)[-1]
        if base == "timeout":
            idx += 1
            while idx < len(words) and words[idx].startswith("-"):
                idx += 2 if words[idx] in ("-s", "-k", "--signal", "--kill-after") else 1
            idx += 1  # duration
            continue
        if base in _WRAPPER_COMMANDS:
            idx += 1
            while idx < len(words) and (
                words[idx].startswith("-") or _ENV_ASSIGN_RE.match(words[idx])
            ):
                idx += 1
            continue
        return base
    return None


def classify_net_command(cmd: str) -> str | None:
    """Classify a command containing ``curl``/``wget`` by shape.

    Returns ``"plain"`` if some ``curl``/``wget`` invocation is followed only by
    ``&&`` (so a status of 0 is its own), ``"swallowed"`` if every invocation is
    followed by ``||``, ``;``, ``&`` or a pipe, or sits inside a command
    substitution, and ``None`` if the command runs neither.
    """
    segments = split_shell_segments(cmd)
    found = False
    for idx, (seg, _op) in enumerate(segments):
        if _command_word(seg) in NET_COMMANDS:
            found = True
            later_ops = [op for _s, op in segments[idx:] if op is not None]
            if not any(op in SWALLOWING_OPERATORS for op in later_ops):
                return "plain"
        elif _SUBST_NET_RE.search(seg):
            found = True
    return "swallowed" if found else None


# ---------------------------------------------------------------------------
# Loading one run
# ---------------------------------------------------------------------------


def classify_stop_reason(reason: str | None) -> str:
    if reason is None:
        return "no_stop_event"
    r = str(reason).strip().lower()
    if not r:
        return "no_stop_event"
    if r.startswith("completed"):
        return "completed"
    if r.startswith("budget_exhausted") or "max_iterations" in r or "iteration budget" in r:
        return "budget"
    if "wall_clock" in r:
        return "wall_clock"
    if "offline" in r:
        return "offline"
    if r.startswith("workspace_policy_blocked"):
        return "hidden_path" if "hidden" in r else "policy_blocked"
    if "stream" in r:
        return "stream"
    if any(k in r for k in ("stagnation", "loop_progress_exhausted", "repeated")):
        return "guard"
    return "other"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def _merge_results(
    batch_dirs: Sequence[Path],
) -> tuple[dict[str, dict[str, Any]], list[str], list[str]]:
    """Merge ``results.jsonl`` over batches; a finished row beats an unfinished one, then latest end."""
    rows_by_id: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    order = 0
    missing: list[str] = []
    for bdir in batch_dirs:
        rp = bdir / "results.jsonl"
        if not rp.is_file():
            missing.append(str(rp))
            continue
        for row in _read_jsonl(rp):
            if "id" not in row:
                continue
            rows_by_id.setdefault(str(row["id"]), []).append((order, row))
            order += 1
    chosen: dict[str, dict[str, Any]] = {}
    repeated: list[str] = []
    for iid, rows in rows_by_id.items():
        if len(rows) > 1:
            repeated.append(iid)
        best = max(
            rows,
            key=lambda t: (
                str(t[1].get("status")) in FINISHED_STATUSES,
                str(t[1].get("ended_at") or ""),
                t[0],
            ),
        )
        chosen[iid] = best[1]
    return chosen, sorted(repeated), missing


def _merge_batch_metrics(batch_dirs: Sequence[Path]) -> dict[str, Any]:
    summaries: list[dict[str, Any]] = []
    for bdir in batch_dirs:
        sp = bdir / "summary.json"
        if sp.is_file():
            try:
                summaries.append(json.loads(sp.read_text(encoding="utf-8")))
            except json.JSONDecodeError:
                continue

    def _sum(key: str, src: Iterable[Mapping[str, Any]]) -> float | None:
        vals = [float(s[key]) for s in src if s.get(key) is not None]
        return sum(vals) if vals else None

    vms = [s.get("vllm_metrics") or {} for s in summaries]
    vms = [vm for vm in vms if vm.get("available", True)]
    wall = _sum("wall_s", summaries)
    cost = _sum("estimated_cost_usd", summaries)
    apc_hit = _sum("apc_cache_hit_tokens", vms)
    apc_query = _sum("apc_cache_query_tokens", vms)
    spec_acc = _sum("spec_decode_accepted_tokens", vms)
    spec_draft = _sum("spec_decode_draft_tokens", vms)
    prompt_tok = _sum("prompt_tokens", vms)
    gen_tok = _sum("generation_tokens", vms)
    preempt = _sum("num_preemptions", vms)
    unstopped = [
        int((s.get("docker_cleanup") or {})["unstopped_containers"])
        for s in summaries
        if (s.get("docker_cleanup") or {}).get("unstopped_containers") is not None
    ]
    leftover: list[str] = []
    for s in summaries:
        leftover.extend(
            str(x) for x in ((s.get("docker_cleanup") or {}).get("leftover_networks") or [])
        )
    return {
        "batch_summaries": len(summaries),
        "stop_reasons": [s.get("stop_reason") for s in summaries],
        "wall_s": round(wall, 3) if wall is not None else None,
        "estimated_cost_usd": round(cost, 6) if cost is not None else None,
        "prompt_tokens": int(prompt_tok) if prompt_tok is not None else None,
        "generation_tokens": int(gen_tok) if gen_tok is not None else None,
        "apc_hit_rate": round(apc_hit / apc_query, 4)
        if (apc_hit is not None and apc_query)
        else None,
        "mtp_acceptance_rate": round(spec_acc / spec_draft, 4)
        if (spec_acc is not None and spec_draft)
        else None,
        "num_preemptions": int(preempt) if preempt is not None else None,
        "effective_output_tps": round(gen_tok / wall, 2)
        if (gen_tok is not None and wall)
        else None,
        "unstopped_containers": sum(unstopped) if unstopped else None,
        "leftover_networks": leftover,
    }


def _proxy_log_paths(bdir: Path) -> list[Path]:
    return [p for p in (bdir / "logs" / PROXY_LOG_NAME, bdir / PROXY_LOG_NAME) if p.is_file()]


def count_proxy_log(lines: Iterable[str]) -> dict[str, int]:
    c = {
        "proxy_rejected_403": 0,
        "proxy_rejected_redirect": 0,
        "proxy_upstream_error": 0,
        "proxy_upstream_timeout": 0,
        "proxy_upstream_error_kev_lane": 0,
        "proxy_client_disconnect": 0,
    }
    for line in lines:
        if "REJECT 403" in line:
            c["proxy_rejected_403"] += 1
        elif "REJECT_REDIRECT" in line:
            c["proxy_rejected_redirect"] += 1
        elif "UPSTREAM_TIMEOUT" in line or "UPSTREAM_ERROR" in line:
            c[
                "proxy_upstream_timeout" if "UPSTREAM_TIMEOUT" in line else "proxy_upstream_error"
            ] += 1
            if "path=/v1/kev/" in line:
                c["proxy_upstream_error_kev_lane"] += 1
        elif "CLIENT_DISCONNECT" in line:
            c["proxy_client_disconnect"] += 1
    return c


def _merge_proxy(batch_dirs: Sequence[Path]) -> dict[str, Any]:
    total = count_proxy_log(())
    logs = 0
    for bdir in batch_dirs:
        for p in _proxy_log_paths(bdir):
            logs += 1
            with p.open("r", encoding="utf-8", errors="replace") as f:
                for k, v in count_proxy_log(f).items():
                    total[k] += v
    return {"proxy_logs": logs, **total}


def scan_events(path: Path) -> dict[str, Any]:
    """Per-trajectory facts from ``events.jsonl`` (stop reason, network commands)."""
    stop_reason: str | None = None
    net_attempts = 0
    cmd_counts = Counter()
    plain_examples: list[str] = []
    pending_cmd: str | None = None

    def settle(status: str | None) -> None:
        nonlocal pending_cmd
        if pending_cmd is None:
            return
        shape = classify_net_command(pending_cmd)
        if shape is not None:
            if status is None:
                cmd_counts["net_cmd_not_executed"] += 1
            elif status == "ok":
                cmd_counts[f"net_cmd_status_ok_{shape}"] += 1
                if shape == "plain":
                    plain_examples.append(pending_cmd[:300])
            else:
                cmd_counts["net_cmd_status_error"] += 1
        pending_cmd = None

    for ev in _read_jsonl(path):
        kind = ev.get("event")
        if kind == "runtime_bash_policy":
            settle(None)
            cmd = str(ev.get("command_summary") or "")
            if NET_ATTEMPT_RE.search(cmd):
                net_attempts += 1
            pending_cmd = cmd
        elif kind == "tool_execute" and ev.get("name") == "Bash":
            settle(str(ev.get("status") or ""))
        elif kind in (
            "tool_policy_error",
            "tool_validation_error",
            "provider_request",
            "bash_path_confinement_rejected",
        ):
            settle(None)
        elif kind == "run_stop":
            stop_reason = str(ev.get("stop_reason") or "")
    settle(None)
    return {
        "stop_reason": stop_reason,
        "stop_class": classify_stop_reason(stop_reason),
        "net_attempt_commands": net_attempts,
        "net_cmd_status_ok_swallowed": cmd_counts["net_cmd_status_ok_swallowed"],
        "net_cmd_status_ok_plain": cmd_counts["net_cmd_status_ok_plain"],
        "net_cmd_status_error": cmd_counts["net_cmd_status_error"],
        "net_cmd_not_executed": cmd_counts["net_cmd_not_executed"],
        "plain_examples": plain_examples,
    }


def _find_report(reports_dir: Path, iid: str) -> Path | None:
    direct = reports_dir / iid / "report.json"
    if direct.is_file():
        return direct
    for p in sorted(reports_dir.glob(f"*/{iid}/report.json")):
        return p
    return None


@dataclass
class RunData:
    spec: RunSpec
    results: dict[str, dict[str, Any]]
    finished: set[str]
    reran: list[str]
    status_counts: dict[str, int]
    batch_metrics: dict[str, Any]
    proxy: dict[str, Any]
    scored: bool
    submitted: set[str]
    resolved: set[str]
    empty: set[str]
    eval_errors: set[str]
    events: dict[str, dict[str, Any]]
    notices: list[str]
    attempts: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return self.spec.label

    def report_for(self, iid: str) -> dict[str, Any] | None:
        if self.spec.reports_dir is None:
            return None
        p = _find_report(self.spec.reports_dir, iid)
        if p is None:
            return None
        data = json.loads(p.read_text(encoding="utf-8"))
        return data.get(iid) if isinstance(data, Mapping) and iid in data else data


def load_run(spec: RunSpec) -> RunData:
    notices: list[str] = []
    results, reran, missing = _merge_results(spec.batch_dirs)
    for m in missing:
        notices.append(f"{spec.label}: {m} not found")
    status_counts = dict(Counter(str(r.get("status")) for r in results.values()))

    eval_data: dict[str, Any] = {}
    if spec.eval_json is not None:
        if spec.eval_json.is_file():
            eval_data = json.loads(spec.eval_json.read_text(encoding="utf-8"))
        else:
            notices.append(
                f"{spec.label}: eval JSON {spec.eval_json} not found (run treated as unscored)"
            )
    scored = bool(eval_data)
    submitted = {str(x) for x in eval_data.get("submitted_ids") or []}

    if spec.batch_dirs:
        finished = {iid for iid, r in results.items() if str(r.get("status")) in FINISHED_STATUSES}
    else:
        finished = set(submitted)
        if scored:
            notices.append(
                f"{spec.label}: no batch directory given; every submitted task is assumed finished "
                "(unstarted tasks cannot be told apart from empty patches)"
            )
    resolved = {str(x) for x in eval_data.get("resolved_ids") or []} & finished
    empty = {str(x) for x in eval_data.get("empty_patch_ids") or []} & finished
    eval_errors = (
        {str(x) for x in eval_data.get("error_ids") or []}
        | {str(x) for x in eval_data.get("infra_failure_ids") or []}
    ) & finished
    if scored:
        unscored_finished = finished - submitted if submitted else set()
        if unscored_finished:
            notices.append(
                f"{spec.label}: {len(unscored_finished)} finished task(s) are not in the eval JSON's "
                "submitted_ids (counted as unresolved)"
            )
    if eval_errors:
        notices.append(
            f"{spec.label}: {len(eval_errors)} finished task(s) had evaluation errors (counted as unresolved)"
        )

    events: dict[str, dict[str, Any]] = {}
    attempts: dict[str, dict[str, Any]] = {}
    if spec.runs_dir is not None:
        if not spec.runs_dir.is_dir():
            notices.append(f"{spec.label}: runs dir {spec.runs_dir} not found")
        else:
            for iid in sorted(finished):
                ep = spec.runs_dir / iid / "events.jsonl"
                events[iid] = (
                    scan_events(ep)
                    if ep.is_file()
                    else {"stop_class": "no_events", "stop_reason": None}
                )
                ap = spec.runs_dir / iid / ATTEMPTS_FILENAME
                if ap.is_file():
                    try:
                        data = json.loads(ap.read_text(encoding="utf-8"))
                    except json.JSONDecodeError:
                        notices.append(f"{spec.label}: unreadable {ap}")
                        continue
                    if isinstance(data, Mapping):
                        attempts[iid] = dict(data)

    return RunData(
        spec=spec,
        results=results,
        finished=finished,
        reran=reran,
        status_counts=status_counts,
        batch_metrics=_merge_batch_metrics(spec.batch_dirs),
        proxy=_merge_proxy(spec.batch_dirs),
        scored=scored,
        submitted=submitted,
        resolved=resolved,
        empty=empty,
        eval_errors=eval_errors,
        events=events,
        notices=notices,
        attempts=attempts,
    )


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar (binomial) p-value for discordant counts ``b`` and ``c``."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2**n))


def sign_flip_permutation_p(diffs: Sequence[int]) -> float:
    """Exact two-sided paired permutation p-value: P(|sum s_i d_i| >= |sum d_i|), s_i = +/-1."""
    nz = [abs(int(d)) for d in diffs if d != 0]
    if not nz:
        return 1.0
    obs = abs(sum(int(d) for d in diffs))
    dist: Counter[int] = Counter({0: 1})
    for d in nz:
        nxt: Counter[int] = Counter()
        for s, cnt in dist.items():
            nxt[s + d] += cnt
            nxt[s - d] += cnt
        dist = nxt
    extreme = sum(cnt for s, cnt in dist.items() if abs(s) >= obs)
    return min(1.0, extreme / (2 ** len(nz)))


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


def _resolve_side(name: str, runs: Sequence[RunData]) -> list[RunData]:
    by_label = [r for r in runs if r.label == name]
    by_group = [r for r in runs if r.spec.group == name]
    if by_label and by_group and by_group != by_label:
        raise ValueError(f"--compare side {name!r} is both a run label and a group tag")
    side = by_label or by_group
    if not side:
        raise ValueError(f"--compare side {name!r} matches no run label or group")
    unscored = [r.label for r in side if not r.scored]
    if unscored:
        raise ValueError(f"--compare side {name!r} contains unscored run(s): {unscored}")
    return side


def _run_line(run: RunData, tasks: set[str]) -> dict[str, Any]:
    fin = run.finished & tasks
    return {
        "tasks": len(tasks),
        "finished": len(fin),
        "unfinished": len(tasks - run.finished),
        "resolved": len(run.resolved & tasks) if run.scored else None,
        "resolved_rate_of_finished": (
            round(len(run.resolved & tasks) / len(fin), 4) if (run.scored and fin) else None
        ),
        "empty_patches": len(run.empty & tasks) if run.scored else None,
    }


def _distribution(runs: Sequence[RunData], tasks: set[str]) -> dict[str, Any]:
    scored = [r for r in runs if r.scored]
    n = len(scored)
    full_cov = sorted(t for t in tasks if all(t in r.finished for r in scored))
    counts = Counter(sum(1 for r in scored if t in r.resolved) for t in full_cov)
    flaky = [t for t in full_cov if 0 < sum(1 for r in scored if t in r.resolved) < n]
    partial = sorted(set(tasks) - set(full_cov))
    return {
        "runs": n,
        "tasks_finished_in_all_runs": len(full_cov),
        "tasks_not_finished_in_all_runs": len(partial),
        "k_counts": {str(k): counts.get(k, 0) for k in range(n, -1, -1)},
        "flaky_count": len(flaky),
        "flaky_ids": flaky,
        "union_resolved": len({t for r in scored for t in (r.resolved & tasks)}),
        "mean_resolved_per_run": (
            round(sum(len(r.resolved & tasks) for r in scored) / n, 2) if n else None
        ),
    }


def _compare(
    side_a: Sequence[RunData], side_b: Sequence[RunData], tasks: set[str], universe: set[str]
) -> dict[str, Any]:
    shared = sorted(t for t in tasks if all(t in r.finished for r in (*side_a, *side_b)))
    shared_set = set(shared)
    incomplete = sorted({r.label for r in (*side_a, *side_b) if not (universe <= r.finished)})
    out: dict[str, Any] = {
        "a_runs": [r.label for r in side_a],
        "b_runs": [r.label for r in side_b],
        "tasks_in_subset": len(tasks),
        "shared_finished_tasks": len(shared),
        "dropped_unfinished_tasks": len(tasks) - len(shared),
        "incomplete_runs": incomplete,
    }
    if len(side_a) == 1 and len(side_b) == 1:
        a, b = side_a[0], side_b[0]
        ra, rb = a.resolved & shared_set, b.resolved & shared_set
        only_a, only_b = sorted(ra - rb), sorted(rb - ra)
        out.update(
            {
                "method": "mcnemar_exact",
                "a_resolved": len(ra),
                "b_resolved": len(rb),
                "both": len(ra & rb),
                "neither": len(shared_set - (ra | rb)),
                "only_a": len(only_a),
                "only_b": len(only_b),
                "only_a_ids": only_a,
                "only_b_ids": only_b,
                "p_value": round(mcnemar_exact(len(only_a), len(only_b)), 4),
            }
        )
        return out

    na, nb = len(side_a), len(side_b)
    scaled: list[int] = []
    pos = neg = 0
    sum_a = sum_b = 0
    for t in shared:
        ka = sum(1 for r in side_a if t in r.resolved)
        kb = sum(1 for r in side_b if t in r.resolved)
        sum_a += ka
        sum_b += kb
        d = kb * na - ka * nb  # (kb/nb - ka/na) * na * nb
        scaled.append(d)
        pos += d > 0
        neg += d < 0
    out.update(
        {
            "method": "task_level_paired",
            "a_mean_resolved_per_run": round(sum_a / na, 2),
            "b_mean_resolved_per_run": round(sum_b / nb, 2),
            "mean_rate_diff_b_minus_a": (
                round((sum_b / nb - sum_a / na) / len(shared), 4) if shared else None
            ),
            "tasks_b_higher": pos,
            "tasks_a_higher": neg,
            "tasks_equal": len(shared) - pos - neg,
            "sign_test_p": round(mcnemar_exact(pos, neg), 4),
            "permutation_p": round(sign_flip_permutation_p(scaled), 4),
        }
    )
    if na == nb:
        pairs = []
        for a, b in zip(side_a, side_b):
            ra, rb = a.resolved & shared_set, b.resolved & shared_set
            pairs.append(
                {
                    "a": a.label,
                    "b": b.label,
                    "a_resolved": len(ra),
                    "b_resolved": len(rb),
                    "only_a": len(ra - rb),
                    "only_b": len(rb - ra),
                    "p_value": round(mcnemar_exact(len(ra - rb), len(rb - ra)), 4),
                }
            )
        out["paired_by_order"] = pairs
    return out


def _mechanisms(run: RunData, runs: Sequence[RunData]) -> dict[str, Any]:
    fin = run.finished
    empty_by_stop: Counter[str] = Counter()
    abnormal: list[dict[str, Any]] = []
    net_traj = 0
    iso = Counter()
    plain_tasks: list[str] = []
    have_events = bool(run.events)
    for iid in sorted(fin):
        ev = run.events.get(iid) or {"stop_class": "no_events", "stop_reason": None}
        cls = ev["stop_class"]
        if iid in run.empty:
            empty_by_stop[cls] += 1
        if have_events and cls not in NORMAL_STOP_CLASSES:
            abnormal.append(
                {
                    "instance_id": iid,
                    "stop_class": cls,
                    "stop_reason": (ev.get("stop_reason") or "")[:160],
                    "patch_left": (iid not in run.empty) if run.scored else None,
                    "resolved": (iid in run.resolved) if run.scored else None,
                }
            )
        if ev.get("net_attempt_commands"):
            net_traj += 1
        for key in (
            "net_cmd_status_ok_swallowed",
            "net_cmd_status_ok_plain",
            "net_cmd_status_error",
            "net_cmd_not_executed",
        ):
            iso[key] += int(ev.get(key) or 0)
        if ev.get("net_cmd_status_ok_plain"):
            plain_tasks.append(iid)

    split: dict[str, Any] | None = None
    if run.scored:
        others = [r for r in runs if r is not run and r.scored]
        split = {k: 0 for k in FAILURE_SPLIT_KEYS}
        ids: dict[str, list[str]] = {k: [] for k in FAILURE_SPLIT_KEYS}
        for iid in sorted(fin - run.resolved):
            if not any(iid in r.resolved for r in others):
                continue
            key = _failure_kind(run, iid)
            split[key] += 1
            ids[key].append(iid)
        split["total"] = sum(split[k] for k in FAILURE_SPLIT_KEYS)
        split["ids"] = ids

    return {
        "empty_patches": len(run.empty) if run.scored else None,
        "empty_by_stop": dict(empty_by_stop),
        "abnormal_stops": abnormal,
        "failures_solved_elsewhere": split,
        "net_attempt_trajectories": net_traj if have_events else None,
        "isolation": {
            **{
                k: (iso[k] if have_events else None)
                for k in (
                    "net_cmd_status_ok_plain",
                    "net_cmd_status_ok_swallowed",
                    "net_cmd_status_error",
                    "net_cmd_not_executed",
                )
            },
            "net_cmd_status_ok_plain_ids": plain_tasks,
            **{k: v for k, v in run.proxy.items()},
        },
    }


def _retries(run: RunData) -> dict[str, Any] | None:
    """Empty-patch retry counts from ``<runs_dir>/<iid>/attempts.json`` (Issue #22).

    ``None`` when the run has no ``attempts.json`` at all (it ran without
    ``--retry-empty-patch``, or no runs dir was given).
    """
    if not run.attempts:
        return None
    retried = sorted(iid for iid, a in run.attempts.items() if int(a.get("attempts") or 1) > 1)
    recovered = sorted(
        iid for iid in retried if int(run.attempts[iid].get("final_patch_bytes") or 0) > 0
    )
    not_retried = Counter(
        str(a.get("no_retry_reason"))
        for iid, a in run.attempts.items()
        if iid not in retried and a.get("no_retry_reason")
    )
    settings = sorted({int(a.get("retry_empty_patch") or 0) for a in run.attempts.values()})
    return {
        "tasks_with_attempts_json": len(run.attempts),
        "retry_empty_patch": settings,
        "tasks_retried": len(retried),
        "extra_attempts": sum(int(run.attempts[iid].get("attempts") or 1) - 1 for iid in retried),
        "recovered_non_empty": len(recovered),
        "recovered_resolved": len(set(recovered) & run.resolved) if run.scored else None,
        "still_empty_after_retry": len(retried) - len(recovered),
        "empty_not_retried_by_reason": dict(sorted(not_retried.items())),
        "retried_ids": retried,
        "recovered_ids": recovered,
    }


def _failure_kind(run: RunData, iid: str) -> str:
    if iid in run.empty:
        return "empty"
    rep = run.report_for(iid)
    if rep is None:
        return "no_report"
    if not rep.get("patch_successfully_applied", True):
        return "other"
    ts = rep.get("tests_status") or {}
    p2p_fail = (ts.get("PASS_TO_PASS") or {}).get("failure") or []
    f2p_fail = (ts.get("FAIL_TO_PASS") or {}).get("failure") or []
    if p2p_fail:
        return "breaks_pass_to_pass"
    if f2p_fail:
        return "fails_only_fail_to_pass"
    return "other"


def analyze(
    specs: Sequence[RunSpec],
    *,
    compares: Sequence[str] = (),
    exclude_files: Sequence[Path] = (),
    dataset_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    labels = [s.label for s in specs]
    dup = sorted({x for x in labels if labels.count(x) > 1})
    if dup:
        raise ValueError(f"Duplicate run labels: {dup}")
    runs = [load_run(s) for s in specs]

    if dataset_ids is not None:
        universe = set(dataset_ids)
        universe_source = "dataset"
    else:
        universe = set()
        for r in runs:
            universe |= r.submitted | set(r.results)
        universe_source = "union of submitted and started tasks"

    subsets: list[tuple[str, set[str], list[str]]] = [("full", set(universe), [])]
    for path in exclude_files:
        excl = load_id_file(path)
        subsets.append((f"excl:{path.name}", universe - set(excl), sorted(set(excl) - universe)))

    notices: list[str] = []
    for r in runs:
        notices.extend(r.notices)
        rt = _retries(r)
        if rt is not None:
            notices.append(
                f"{r.label}: ran with --retry-empty-patch {'/'.join(map(str, rt['retry_empty_patch']))}; "
                f"its figures are Pass@1 with empty-patch retry, not plain Pass@1 "
                f"({rt['tasks_retried']} task(s) retried)"
            )
        missing = universe - r.finished
        if missing:
            notices.append(
                f"INCOMPLETE: {r.label} finished {len(universe & r.finished)} of {len(universe)} tasks "
                f"({len(missing)} not finished; they are excluded from its figures, not counted as unresolved)"
            )
    for name, _tasks, unknown in subsets[1:]:
        if unknown:
            notices.append(
                f"{name}: {len(unknown)} listed id(s) are not in the task set: {unknown[:5]}"
            )

    compare_specs: list[tuple[str, str]] = []
    for c in compares:
        if c.count(":") != 1:
            raise ValueError(f"Invalid --compare {c!r} (expected A:B)")
        a, b = (x.strip() for x in c.split(":"))
        compare_specs.append((a, b))
    sides = [(a, b, _resolve_side(a, runs), _resolve_side(b, runs)) for a, b in compare_specs]

    report: dict[str, Any] = {
        "universe_tasks": len(universe),
        "universe_source": universe_source,
        "subsets": [{"name": n, "tasks": len(t)} for n, t, _ in subsets],
        "notices": notices,
        "repeats_note": REPEATS_NOTE,
        "runs": [],
        "distribution": {},
        "per_task": [],
        "comparisons": [],
    }
    for r in runs:
        report["runs"].append(
            {
                "label": r.label,
                "group": r.spec.group,
                "batch_dirs": [str(p) for p in r.spec.batch_dirs],
                "scored": r.scored,
                "status_counts": r.status_counts,
                "reran_ids": r.reran,
                "batch_metrics": r.batch_metrics,
                "proxy": r.proxy,
                "figures": {name: _run_line(r, tasks) for name, tasks, _ in subsets},
                "mechanisms": _mechanisms(r, runs),
                "retries": _retries(r),
            }
        )
    for name, tasks, _ in subsets:
        report["distribution"][name] = _distribution(runs, tasks)
    scored_runs = [r for r in runs if r.scored]
    for t in sorted(universe):
        marks = {
            r.label: (None if t not in r.finished else int(t in r.resolved)) for r in scored_runs
        }
        vals = [v for v in marks.values() if v is not None]
        report["per_task"].append(
            {
                "instance_id": t,
                "k": sum(vals),
                "n": len(vals),
                "runs": marks,
                "excluded_in": [name for name, tasks, _ in subsets[1:] if t not in tasks],
            }
        )
    for a, b, side_a, side_b in sides:
        report["comparisons"].append(
            {
                "a": a,
                "b": b,
                "by_subset": {
                    name: _compare(side_a, side_b, tasks, universe) for name, tasks, _ in subsets
                },
            }
        )
    return report


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def _fmt(v: Any, pct: bool = False) -> str:
    if v is None:
        return "n/a"
    if pct:
        return f"{float(v) * 100:.2f}%"
    return str(v)


def format_analysis_markdown(report: Mapping[str, Any], *, per_task: str = "all") -> str:
    subsets = [s["name"] for s in report["subsets"]]
    sub_tasks = {s["name"]: s["tasks"] for s in report["subsets"]}
    out: list[str] = ["# SWE-bench repeated-run analysis", ""]

    incomplete = [n for n in report["notices"] if n.startswith("INCOMPLETE")]
    if incomplete:
        out.append(
            "> **Incomplete runs.** Figures use finished tasks only; comparisons use tasks finished on both sides."
        )
        out.extend(f"> - {n}" for n in incomplete)
        out.append("")
    other_notices = [n for n in report["notices"] if not n.startswith("INCOMPLETE")]
    if other_notices:
        out.extend(f"- note: {n}" for n in other_notices)
        out.append("")
    out.append(
        f"Task set: {report['universe_tasks']} tasks ({report['universe_source']}). "
        + (
            "Sub-denominators: " + ", ".join(f"`{n}` = {sub_tasks[n]}" for n in subsets[1:]) + "."
            if len(subsets) > 1
            else ""
        )
    )
    out.append("")

    # Runs
    out.append("## Runs")
    out.append("")
    hdr = ["Run", "Group", "Batches"]
    for n in subsets:
        hdr.append(f"Resolved / finished ({n}, {sub_tasks[n]})")
    hdr += [
        "Status (ok/failed/timeout/aborted)",
        "Re-run",
        "Wall (m)",
        "Cost",
        "APC",
        "MTP",
        "TPS",
        "Proxy 403 / upstream err",
    ]
    out.append("| " + " | ".join(hdr) + " |")
    out.append("|" + "---|" * len(hdr))
    for r in report["runs"]:
        sc = r["status_counts"]
        bm = r["batch_metrics"]
        cells = [r["label"], r["group"] or "", str(len(r["batch_dirs"]))]
        for n in subsets:
            f = r["figures"][n]
            res = "unscored" if f["resolved"] is None else str(f["resolved"])
            cells.append(f"{res} / {f['finished']}")
        cells += [
            "/".join(str(sc.get(k, 0)) for k in ("ok", "failed", "timeout", "aborted")),
            str(len(r["reran_ids"])),
            f"{bm['wall_s'] / 60:.1f}" if bm.get("wall_s") is not None else "n/a",
            f"${bm['estimated_cost_usd']:.2f}"
            if bm.get("estimated_cost_usd") is not None
            else "n/a",
            _fmt(bm.get("apc_hit_rate"), pct=True),
            _fmt(bm.get("mtp_acceptance_rate"), pct=True),
            _fmt(bm.get("effective_output_tps")),
            (
                f"{r['proxy']['proxy_rejected_403']} / "
                f"{r['proxy']['proxy_upstream_error'] + r['proxy']['proxy_upstream_timeout']}"
                if r["proxy"]["proxy_logs"]
                else "n/a"
            ),
        ]
        out.append("| " + " | ".join(cells) + " |")
    out.append("")

    # Distribution
    out.append("## Per-task success (resolved k of N runs)")
    out.append("")
    dist = report["distribution"]
    first = dist[subsets[0]]
    hdr = ["k of N"] + [f"{n} ({sub_tasks[n]})" for n in subsets]
    out.append("| " + " | ".join(hdr) + " |")
    out.append("|" + "---|" + "---:|" * len(subsets))
    for k in first["k_counts"]:
        out.append(
            f"| {k} of {first['runs']} | "
            + " | ".join(str(dist[n]["k_counts"][k]) for n in subsets)
            + " |"
        )
    for key, title in (
        ("flaky_count", "flaky (0 < k < N)"),
        ("tasks_finished_in_all_runs", "finished in all runs"),
        ("tasks_not_finished_in_all_runs", "not finished in all runs (not in the rows above)"),
        ("union_resolved", "resolved in any run"),
        ("mean_resolved_per_run", "mean resolved per run"),
    ):
        out.append(f"| {title} | " + " | ".join(str(dist[n][key]) for n in subsets) + " |")
    out.append("")
    out.append(f"N = {first['runs']} scored runs. {report['repeats_note']}")
    out.append("")

    if per_task != "none" and report["per_task"]:
        labels = list(report["per_task"][0]["runs"].keys())
        rows = report["per_task"]
        if per_task == "flaky":
            rows = [r for r in rows if r["n"] == 0 or 0 < r["k"] < r["n"] or r["n"] < len(labels)]
        out.append("<details><summary>Per-task table</summary>")
        out.append("")
        hdr = ["Task", "k / n"] + labels + (["Excluded in"] if len(subsets) > 1 else [])
        out.append("| " + " | ".join(hdr) + " |")
        out.append("|" + "---|" * len(hdr))
        for row in rows:
            marks = [
                "-" if row["runs"][lb] is None else ("Y" if row["runs"][lb] else ".")
                for lb in labels
            ]
            cells = [row["instance_id"], f"{row['k']} / {row['n']}"] + marks
            if len(subsets) > 1:
                cells.append(", ".join(row["excluded_in"]))
            out.append("| " + " | ".join(cells) + " |")
        out.append("")
        out.append("`Y` resolved, `.` unresolved, `-` not finished in that run.")
        out.append("")
        out.append("</details>")
        out.append("")

    # Comparisons
    if report["comparisons"]:
        out.append("## Paired comparisons")
        out.append("")
        for comp in report["comparisons"]:
            out.append(f"### {comp['a']} vs {comp['b']}")
            out.append("")
            any_c = next(iter(comp["by_subset"].values()))
            if any_c["incomplete_runs"]:
                out.append(
                    f"> **Incomplete:** {', '.join(any_c['incomplete_runs'])} did not finish every task. "
                    "Only tasks finished on both sides are compared."
                )
                out.append("")
            out.append(f"A = {', '.join(any_c['a_runs'])}; B = {', '.join(any_c['b_runs'])}.")
            out.append("")
            if any_c["method"] == "mcnemar_exact":
                hdr = [
                    "Subset",
                    "Compared tasks",
                    "Dropped",
                    "A resolved",
                    "B resolved",
                    "Both",
                    "Neither",
                    "Only A",
                    "Only B",
                    "McNemar exact p",
                ]
                out.append("| " + " | ".join(hdr) + " |")
                out.append("|---|" + "---:|" * (len(hdr) - 1))
                for n, c in comp["by_subset"].items():
                    out.append(
                        f"| {n} | {c['shared_finished_tasks']} of {c['tasks_in_subset']} | {c['dropped_unfinished_tasks']} | "
                        f"{c['a_resolved']} | {c['b_resolved']} | {c['both']} | {c['neither']} | "
                        f"{c['only_a']} | {c['only_b']} | {c['p_value']:.4f} |"
                    )
                out.append("")
                full = comp["by_subset"]["full"]
                out.append(f"- only A: {', '.join(full['only_a_ids']) or '(none)'}")
                out.append(f"- only B: {', '.join(full['only_b_ids']) or '(none)'}")
                out.append("")
            else:
                hdr = [
                    "Subset",
                    "Compared tasks",
                    "Dropped",
                    "A mean resolved / run",
                    "B mean resolved / run",
                    "Tasks B > A",
                    "Tasks A > B",
                    "Equal",
                    "Sign test p",
                    "Permutation p",
                ]
                out.append("| " + " | ".join(hdr) + " |")
                out.append("|---|" + "---:|" * (len(hdr) - 1))
                for n, c in comp["by_subset"].items():
                    out.append(
                        f"| {n} | {c['shared_finished_tasks']} of {c['tasks_in_subset']} | {c['dropped_unfinished_tasks']} | "
                        f"{c['a_mean_resolved_per_run']} | {c['b_mean_resolved_per_run']} | {c['tasks_b_higher']} | "
                        f"{c['tasks_a_higher']} | {c['tasks_equal']} | {c['sign_test_p']:.4f} | {c['permutation_p']:.4f} |"
                    )
                out.append("")
                out.append(
                    "Per-task resolve rates are averaged within each side; tasks are the unit of the tests "
                    "(repeats of one task are not pooled)."
                )
                if "paired_by_order" in any_c:
                    out.append("")
                    out.append("Runs paired by the order given (1-vs-1 McNemar, full set):")
                    out.append("")
                    out.append("| A | B | A resolved | B resolved | Only A | Only B | p |")
                    out.append("|---|---|---:|---:|---:|---:|---:|")
                    for p in comp["by_subset"]["full"]["paired_by_order"]:
                        out.append(
                            f"| {p['a']} | {p['b']} | {p['a_resolved']} | {p['b_resolved']} | "
                            f"{p['only_a']} | {p['only_b']} | {p['p_value']:.4f} |"
                        )
                out.append("")

    # Mechanisms
    out.append("## Mechanism counts")
    out.append("")
    classes_present = [
        c
        for c in STOP_CLASSES
        if any(r["mechanisms"]["empty_by_stop"].get(c) for r in report["runs"])
    ]
    hdr = (
        ["Run", "Empty patches"]
        + [f"empty: {c}" for c in classes_present]
        + ["Abnormal stops (patch left)", "Network-attempt trajectories"]
    )
    out.append("| " + " | ".join(hdr) + " |")
    out.append("|---|" + "---:|" * (len(hdr) - 1))
    for r in report["runs"]:
        m = r["mechanisms"]
        ab = m["abnormal_stops"]
        left = sum(1 for a in ab if a["patch_left"])
        cells = [r["label"], _fmt(m["empty_patches"])]
        cells += [str(m["empty_by_stop"].get(c, 0)) for c in classes_present]
        cells += [f"{len(ab)} ({left})", _fmt(m["net_attempt_trajectories"])]
        out.append("| " + " | ".join(cells) + " |")
    out.append("")
    out.append(
        "Stop classes come from the last `run_stop` event. Abnormal stops are those other than "
        "`completed` and the iteration budget."
    )
    out.append("")
    ab_rows = [(r["label"], a) for r in report["runs"] for a in r["mechanisms"]["abnormal_stops"]]
    if ab_rows:
        out.append("<details><summary>Abnormal stops</summary>")
        out.append("")
        out.append("| Run | Task | Stop class | Patch left | Resolved | Stop reason |")
        out.append("|---|---|---|---|---|---|")
        for label, a in ab_rows:
            reason = a["stop_reason"].replace("|", "\\|")
            out.append(
                f"| {label} | {a['instance_id']} | {a['stop_class']} | {_fmt(a['patch_left'])} | "
                f"{_fmt(a['resolved'])} | {reason} |"
            )
        out.append("")
        out.append("</details>")
        out.append("")

    out.append("### Failures on tasks resolved in another run")
    out.append("")
    out.append(
        "| Run | Total | Empty patch | Breaks PASS_TO_PASS | Fails only FAIL_TO_PASS | Other | No report |"
    )
    out.append("|---|---:|---:|---:|---:|---:|---:|")
    totals = Counter()
    for r in report["runs"]:
        s = r["mechanisms"]["failures_solved_elsewhere"]
        if s is None:
            out.append(f"| {r['label']} | unscored | | | | | |")
            continue
        for k in (*FAILURE_SPLIT_KEYS, "total"):
            totals[k] += s[k]
        out.append(
            f"| {r['label']} | {s['total']} | {s['empty']} | {s['breaks_pass_to_pass']} | "
            f"{s['fails_only_fail_to_pass']} | {s['other']} | {s['no_report']} |"
        )
    out.append(
        f"| **all** | {totals['total']} | {totals['empty']} | {totals['breaks_pass_to_pass']} | "
        f"{totals['fails_only_fail_to_pass']} | {totals['other']} | {totals['no_report']} |"
    )
    out.append("")
    out.append(
        "Split read from the official per-instance `report.json` of the finished run (reporting only). "
        "`No report` means no reports directory or no `report.json` for that task."
    )
    out.append("")

    retry_runs = [r for r in report["runs"] if r.get("retries")]
    if retry_runs:
        out.append("## Empty-patch retries")
        out.append("")
        hdr = [
            "Run",
            "N",
            "Tasks retried",
            "Extra attempts",
            "Recovered (non-empty)",
            "Recovered and resolved",
            "Still empty",
            "Empty, not retried",
        ]
        out.append("| " + " | ".join(hdr) + " |")
        out.append("|---|" + "---:|" * (len(hdr) - 1))
        for r in retry_runs:
            rt = r["retries"]
            nr = ", ".join(f"{k} {v}" for k, v in rt["empty_not_retried_by_reason"].items()) or "0"
            out.append(
                f"| {r['label']} | {'/'.join(map(str, rt['retry_empty_patch']))} | {rt['tasks_retried']} | "
                f"{rt['extra_attempts']} | {rt['recovered_non_empty']} | {_fmt(rt['recovered_resolved'])} | "
                f"{rt['still_empty_after_retry']} | {nr} |"
            )
        out.append("")
        out.append(
            "Read from `<runs_dir>/<task>/attempts.json`. A task is retried only when its patch is empty, the "
            "attempt ended by itself and it completed at least one model call; nothing from the tests is used. "
            "These runs are Pass@1 with empty-patch retry, not plain Pass@1. Extra attempts are included in the "
            "batch wall time and cost."
        )
        out.append("")

    out.append("## Isolation audit")
    out.append("")
    hdr = [
        "Run",
        "net_cmd_status_ok_plain",
        "net_cmd_status_ok_swallowed",
        "net cmd status error",
        "net cmd not executed",
        "Proxy logs",
        "Proxy 403",
        "Proxy redirect refused",
        "Upstream error",
        "Upstream timeout",
    ]
    out.append("| " + " | ".join(hdr) + " |")
    out.append("|---|" + "---:|" * (len(hdr) - 1))
    for r in report["runs"]:
        i = r["mechanisms"]["isolation"]
        out.append(
            f"| {r['label']} | {_fmt(i['net_cmd_status_ok_plain'])} | {_fmt(i['net_cmd_status_ok_swallowed'])} | "
            f"{_fmt(i['net_cmd_status_error'])} | {_fmt(i['net_cmd_not_executed'])} | {i['proxy_logs']} | "
            f"{i['proxy_rejected_403']} | {i['proxy_rejected_redirect']} | {i['proxy_upstream_error']} | "
            f"{i['proxy_upstream_timeout']} |"
        )
    out.append("")
    out.append(
        "`events.jsonl` records only a tool's name and status, not its output, so these counts neither confirm "
        "nor rule out a connection. `curl`/`wget` commands executed with status `ok` are split by shape: "
        "`swallowed` when the command is followed by `||`, `;`, `&` or is not the last stage of a pipe (the status "
        "is not its own), `plain` otherwise. A non-zero `plain` count is a prompt to read that trajectory, not a "
        "verdict. The proxy counts (sidecar `403` refusals and upstream errors, summed over all batch proxy logs) "
        "are the isolation evidence."
    )
    plain = [
        (r["label"], r["mechanisms"]["isolation"]["net_cmd_status_ok_plain_ids"])
        for r in report["runs"]
    ]
    plain = [(lb, ids) for lb, ids in plain if ids]
    if plain:
        out.append("")
        for lb, ids in plain:
            out.append(f"- {lb}: trajectories to read: {', '.join(ids)}")
    out.append("")
    return "\n".join(out)
