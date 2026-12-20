#!/usr/bin/env python3
"""Zero-leakage 4-stage automated patch selection for SWE-bench Best-of-N / ensembles.

Selects the best candidate patch per SWE-bench ``instance_id`` from either:
  - A single ``prepare --samples N`` run (``patches_<run>/samples/<iid>/s<k>.patch``), or
  - Multiple independent runs (``--candidate-dir patches_dir[:runs_dir[:batch_dir]]``).

Strict Hygiene & Isolation Guarantees:
  - **Zero leakage**: Never reads ``patch``, ``test_patch``, ``FAIL_TO_PASS``,
    ``PASS_TO_PASS``, or ``hints_text`` from the dataset. Reads only ``instance_id``
    and image-resolution metadata (``image`` / ``repo``).
  - **Kernel-isolated verification**: All Docker verification containers run with
    ``--network none``, ``--cpus 2``, ``--memory 4g``, read-only input mounts,
    labels ``managed_by=commandinfer`` and ``commandinfer.mode=swebench-select``,
    ``shell=False`` command execution with bounded timeouts, and deterministic
    ``finally: docker rm -f`` + ``SIGINT``/``SIGTERM`` cleanup.
  - **Clean scoring output**: Emits ``code_patch``-only ``<out-patches-dir>/<iid>.patch``
    by default (stripping candidate-authored ``test_patch`` and ``doc_patch`` so
    ``swebench.harness.run_evaluation`` never hits gold ``test_patch`` conflicts).
"""

from __future__ import annotations

import concurrent.futures
import difflib
import hashlib
import json
import re
import secrets
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.swebench_task_runner import (  # noqa: E402
    DEFAULT_CONDA_ENV,
    DEFAULT_CONDA_PREFIX,
    DEFAULT_CONTAINER_PATH,
    DEFAULT_PLATFORM,
    DOCKER_INSTANCE_LABEL,
    MANAGED_BY_LABEL,
    derive_swebench_image,
    force_remove_container,
)

SELECT_MODE_LABEL = "commandinfer.mode=swebench-select"
DEFAULT_VERIFY_CPUS = 2.0
DEFAULT_VERIFY_MEMORY = "4g"
DEFAULT_CMD_TIMEOUT = 150.0
MAX_SHARED_COMMANDS = 3

# Allowlist of dataset keys that selection is permitted to inspect (strict zero-leakage).
ALLOWED_DATASET_KEYS: frozenset[str] = frozenset({"instance_id", "image", "repo"})

_SHELL_META_SUBSTRINGS: tuple[str, ...] = (
    "&&",
    "||",
    ";",
    "|",
    "$",
    "`",
    ">",
    "<",
    "\n",
    "\r",
    "\x00",
    "&",
)

_TRUNCATION_MARKERS: tuple[str, ...] = (
    "[truncated",
    "<truncated",
    "...[",
)

_VALUE_REQUIRED_FLAGS: frozenset[str] = frozenset(
    {
        "-k",
        "-m",
        "-c",
        "-o",
        "-p",
        "-W",
        "--tb",
        "--maxfail",
        "--settings",
        "--parallel",
        "--tag",
        "--exclude-tag",
        "--rootdir",
        "--confcutdir",
        "--basetemp",
        "-n",
    }
)

_FORBIDDEN_TEST_FLAGS: frozenset[str] = frozenset(
    {
        "-c",
        "-o",
        "--confcutdir",
        "--rootdir",
        "--override-ini",
        "--import-mode",
    }
)

_EDIT_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "edit",
        "edit_file",
        "write",
        "write_file",
        "apply_patch",
        "patch_file",
        "replace_file",
        "str_replace",
        "str_replace_editor",
        "create_file",
        "update_file",
    }
)

# Executed inside `--network none` verification container via `python -c` with `/in/spec.json:ro`.
# Strictly runs every command with `shell=False` and bounded timeout.
# Must remain Python 3.5+ compatible (older SWE-bench testbed images ship Python 3.6,
# which does not support subprocess.run(..., capture_output=True, text=True)).
CONTAINER_VERIFY_HARNESS = r"""
import glob
import json
import os
import subprocess
import sys

def _as_text(val):
    if val is None:
        return ""
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    return val

def _resolve_fallback_command(argv, base_cwd):
    if not argv:
        return argv, False
    target_indices = []
    for i in range(len(argv)):
        tok = argv[i]
        if i == 0 or tok.startswith("-"):
            continue
        if tok.endswith(".py") and tok not in ("tests/runtests.py", "./tests/runtests.py", "bin/test", "./bin/test"):
            target_indices.append(i)
    if not target_indices:
        return argv, False

    prefix = [argv[i] for i in range(len(argv)) if i not in target_indices]
    resolved_targets = []
    for idx in target_indices:
        target = argv[idx]
        abs_target = target if os.path.isabs(target) else os.path.join(base_cwd, target)
        if os.path.isfile(abs_target):
            if target not in resolved_targets:
                resolved_targets.append(target)
            continue
        base_name = os.path.basename(target)
        stem = base_name[:-3]
        if stem.startswith("test_"):
            stem = stem[5:]
        matches = []
        if stem:
            patterns = [
                os.path.join(base_cwd, "tests", "test_" + stem + ".py"),
                os.path.join(base_cwd, "tests", "test_*_" + stem + ".py"),
                os.path.join(base_cwd, "tests", "*", "test_" + stem + ".py"),
                os.path.join(base_cwd, "tests", "*", "test_*_" + stem + ".py"),
                os.path.join(base_cwd, "*", "tests", "test_" + stem + ".py"),
            ]
            seen_m = set()
            for pat in patterns:
                for m in sorted(glob.glob(pat)):
                    if os.path.isfile(m):
                        rel_m = os.path.relpath(m, base_cwd).replace(os.sep, "/")
                        if rel_m not in seen_m:
                            seen_m.add(rel_m)
                            matches.append(rel_m)
                if len(matches) >= 3:
                    break
        for rel_m in matches[:3]:
            if rel_m not in resolved_targets:
                resolved_targets.append(rel_m)

    if not resolved_targets:
        return argv, True
    return prefix + resolved_targets[:3], False

with open("/in/spec.json", "r", encoding="utf-8") as f:
    spec = json.load(f)

cwd = "/testbed"
code_patch = spec.get("code_patch")
test_patch = spec.get("test_patch")
commands = spec.get("commands") or []
commands_are_fallback = bool(spec.get("commands_are_fallback", False))
cmd_timeout = float(spec.get("cmd_timeout") or 150.0)

# Resolve fallback paths strictly against unpatched base /testbed BEFORE git apply
# so every candidate for an instance executes the exact same deterministic test set.
resolved_plan = []
for argv in commands:
    if not isinstance(argv, list) or not argv:
        continue
    if commands_are_fallback:
        r_argv, skipped_missing = _resolve_fallback_command(argv, cwd)
        resolved_plan.append((r_argv, skipped_missing))
    else:
        resolved_plan.append((argv, False))

out = {
    "apply_ok": True,
    "test_apply_ok": True,
    "results": [],
}

if code_patch:
    chk = subprocess.run(
        ["git", "-C", cwd, "apply", "--check", code_patch],
        shell=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=30.0,
    )
    if chk.returncode != 0:
        out["apply_ok"] = False
        out["apply_stderr"] = _as_text(chk.stderr)[-2000:]
        print(json.dumps(out))
        sys.exit(0)
    ap = subprocess.run(
        ["git", "-C", cwd, "apply", code_patch],
        shell=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=30.0,
    )
    if ap.returncode != 0:
        out["apply_ok"] = False
        out["apply_stderr"] = _as_text(ap.stderr)[-2000:]
        print(json.dumps(out))
        sys.exit(0)

if test_patch:
    tap = subprocess.run(
        ["git", "-C", cwd, "apply", test_patch],
        shell=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=30.0,
    )
    if tap.returncode != 0:
        out["test_apply_ok"] = False
        out["test_apply_stderr"] = _as_text(tap.stderr)[-2000:]
        print(json.dumps(out))
        sys.exit(0)

for argv, skipped_missing in resolved_plan:
    if skipped_missing:
        out["results"].append(
            {
                "argv": argv,
                "returncode": 0,
                "stdout": "",
                "stderr": "fallback target not found in base /testbed",
                "timed_out": False,
                "skipped_missing": True,
            }
        )
        continue
    try:
        res = subprocess.run(
            argv,
            cwd=cwd,
            shell=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=cmd_timeout,
        )
        out["results"].append(
            {
                "argv": argv,
                "returncode": int(res.returncode),
                "stdout": _as_text(res.stdout)[-8000:],
                "stderr": _as_text(res.stderr)[-4000:],
                "timed_out": False,
                "skipped_missing": False,
            }
        )
    except subprocess.TimeoutExpired as exc:
        out["results"].append(
            {
                "argv": argv,
                "returncode": 124,
                "stdout": _as_text(exc.stdout)[-4000:],
                "stderr": _as_text(exc.stderr)[-2000:],
                "timed_out": True,
                "skipped_missing": False,
            }
        )
    except OSError as exc:
        out["results"].append(
            {
                "argv": argv,
                "returncode": 127,
                "stdout": "",
                "stderr": str(exc)[-1000:],
                "timed_out": False,
                "skipped_missing": False,
            }
        )

print(json.dumps(out))
""".strip()


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SelectionDatasetItem:
    """Zero-leakage dataset record containing ONLY non-gold identification metadata."""

    instance_id: str
    image: str
    repo: str | None = None


@dataclass(frozen=True)
class CandidateSource:
    """A source directory spec for multi-run ensemble selection."""

    label: str
    patches_dir: Path
    runs_dir: Path | None = None
    batch_dir: Path | None = None


@dataclass(frozen=True)
class DiffParts:
    """Unified diff split cleanly into production code, test, and documentation hunks."""

    code_patch: str
    test_patch: str
    doc_patch: str
    code_files: list[str]
    test_files: list[str]
    doc_files: list[str]
    code_changed_lines: int


@dataclass
class EventsTelemetry:
    """Sanitized commands and lightweight telemetry extracted from a candidate's events.jsonl."""

    commands: list[list[str]] = field(default_factory=list)
    succeeded_commands: list[list[str]] = field(default_factory=list)
    post_edit_test_ok: bool = False


@dataclass
class CandidatePatch:
    """One candidate patch for a specific SWE-bench instance."""

    candidate_id: str
    source_label: str
    instance_id: str
    raw_patch: str
    patch_path: Path | None = None
    events_path: Path | None = None
    batch_status: str | None = None
    batch_exit_code: int | None = None


@dataclass(frozen=True)
class TestRunResult:
    """Structured test runner outcome across pytest, Django unittest, and SymPy bin/test."""

    argv: list[str]
    returncode: int
    passed: int
    failed: int
    errors: int
    timed_out: bool = False
    apply_failed: bool = False
    runner: str = "unknown"

    @property
    def zero_tests(self) -> bool:
        return self.passed == 0 and self.failed == 0 and self.errors == 0

    @property
    def strict_pass(self) -> bool:
        return (
            not self.apply_failed
            and not self.timed_out
            and self.returncode == 0
            and self.passed > 0
            and self.failed == 0
            and self.errors == 0
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "argv": list(self.argv),
            "returncode": self.returncode,
            "passed": self.passed,
            "failed": self.failed,
            "errors": self.errors,
            "timed_out": self.timed_out,
            "apply_failed": self.apply_failed,
            "zero_tests": self.zero_tests,
            "strict_pass": self.strict_pass,
            "runner": self.runner,
        }


# ---------------------------------------------------------------------------
# Zero-leakage dataset loader
# ---------------------------------------------------------------------------


def load_selection_dataset(
    dataset_path: Path,
    *,
    instance_ids: Sequence[str] | None = None,
    limit: int | None = None,
    docker_arch: str = "x86_64",
) -> list[SelectionDatasetItem]:
    """Load ONLY ``instance_id`` and image metadata from a SWE-bench JSONL dataset.

    Strictly ignores gold ``patch``, ``test_patch``, ``FAIL_TO_PASS``,
    ``PASS_TO_PASS``, and any other evaluation fields.
    """
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    items: list[SelectionDatasetItem] = []
    with dataset_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            raw_obj = json.loads(stripped)
            if not isinstance(raw_obj, Mapping):
                continue
            iid = str(raw_obj["instance_id"])
            explicit_img = raw_obj.get("image")
            image = (
                explicit_img.strip()
                if isinstance(explicit_img, str) and explicit_img.strip()
                else derive_swebench_image(iid, arch=docker_arch)
            )
            repo_val = raw_obj.get("repo")
            repo = str(repo_val).strip() if isinstance(repo_val, str) and repo_val.strip() else None
            items.append(SelectionDatasetItem(instance_id=iid, image=image, repo=repo))

    if instance_ids:
        wanted = [iid.strip() for iid in instance_ids if iid.strip()]
        by_id = {it.instance_id: it for it in items}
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


# ---------------------------------------------------------------------------
# Stage 1: Diff classification & splitting
# ---------------------------------------------------------------------------


def _unquote_diff_path(raw: str) -> str:
    p = raw.strip()
    if len(p) >= 2 and p[0] == '"' and p[-1] == '"':
        p = p[1:-1]
    if p.startswith(("a/", "b/")):
        p = p[2:]
    return p


def is_test_path(path: str) -> bool:
    """Return True if a repository-relative path belongs to tests (excluding production modules)."""
    norm = path.replace("\\", "/").lstrip("./")
    if not norm:
        return False
    parts = [p.lower() for p in norm.split("/") if p]
    if not parts:
        return False
    basename = parts[-1]
    dir_parts = parts[:-1]

    # Explicit test filenames anywhere in the tree
    if (basename.startswith("test_") or basename.endswith("_test.py")) and basename.endswith(".py"):
        return True
    # Any `tests/` or `testing/` directory (e.g. `tests/...`, `sklearn/.../tests/...`, `testing/...`)
    if any(seg in ("tests", "testing") for seg in dir_parts):
        return True
    # Top-level `test/` directory (protects production modules like `django/test/client.py`)
    if dir_parts and dir_parts[0] == "test":
        return True
    return False


def is_doc_path(path: str) -> bool:
    """Return True if a repository-relative path is documentation / changelog only."""
    norm = path.replace("\\", "/").lstrip("./")
    if not norm:
        return False
    parts = [p.lower() for p in norm.split("/") if p]
    if not parts:
        return False
    basename = parts[-1]
    dir_parts = parts[:-1]

    if any(seg in ("doc", "docs") for seg in dir_parts):
        return True
    if basename.startswith(("changes", "changelog")):
        return True
    if basename.endswith((".rst", ".md")):
        return True
    return False


def _extract_block_path(block_lines: Sequence[str]) -> str:
    """Extract the canonical repo-relative file path from a single `diff --git` block."""
    plus_path: str | None = None
    minus_path: str | None = None
    for line in block_lines[1:8]:
        if line.startswith("+++ "):
            cand = line[4:].strip()
            if cand != "/dev/null":
                plus_path = _unquote_diff_path(cand)
        elif line.startswith("--- "):
            cand = line[4:].strip()
            if cand != "/dev/null":
                minus_path = _unquote_diff_path(cand)
    if plus_path:
        return plus_path
    if minus_path:
        return minus_path

    # Fallback to `diff --git a/... b/...` header
    header = block_lines[0].strip()
    m = re.match(r'^diff --git ("[^"]+"|\S+) ("[^"]+"|\S+)$', header)
    if m:
        return _unquote_diff_path(m.group(2))
    return ""


def _split_diff_blocks(raw_patch: str) -> list[tuple[str, str]]:
    """Split a unified diff into ``(repo_relative_path, block_text)`` pairs."""
    if not raw_patch or not raw_patch.strip():
        return []
    lines = raw_patch.splitlines(keepends=True)
    blocks: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if line.startswith("diff --git "):
            if current:
                blocks.append(current)
            current = [line]
        elif current:
            current.append(line)
    if current:
        blocks.append(current)

    result: list[tuple[str, str]] = []
    for blk in blocks:
        path = _extract_block_path(blk)
        text = "".join(blk)
        if text and not text.endswith("\n"):
            text += "\n"
        result.append((path, text))
    return result


def count_diff_changed_lines(patch_text: str) -> int:
    """Count added + removed content lines in a unified diff (excluding file headers)."""
    count = 0
    for line in patch_text.splitlines():
        if line.startswith(("+++", "---", "diff --git ", "@@")):
            continue
        if line.startswith(("+", "-")):
            count += 1
    return count


def split_unified_diff(raw_patch: str) -> DiffParts:
    """Split a candidate unified diff into ``(code_patch, test_patch, doc_patch)``."""
    code_blocks: list[str] = []
    test_blocks: list[str] = []
    doc_blocks: list[str] = []
    code_files: list[str] = []
    test_files: list[str] = []
    doc_files: list[str] = []

    for path, blk in _split_diff_blocks(raw_patch):
        if is_test_path(path):
            test_blocks.append(blk)
            if path and path not in test_files:
                test_files.append(path)
        elif is_doc_path(path):
            doc_blocks.append(blk)
            if path and path not in doc_files:
                doc_files.append(path)
        else:
            code_blocks.append(blk)
            if path and path not in code_files:
                code_files.append(path)

    code_patch = "".join(code_blocks)
    test_patch = "".join(test_blocks)
    doc_patch = "".join(doc_blocks)
    return DiffParts(
        code_patch=code_patch,
        test_patch=test_patch,
        doc_patch=doc_patch,
        code_files=code_files,
        test_files=test_files,
        doc_files=doc_files,
        code_changed_lines=count_diff_changed_lines(code_patch),
    )


# ---------------------------------------------------------------------------
# Stage 4: Indent-preserving code-diff normalization & consensus
# ---------------------------------------------------------------------------


def _strip_inline_comment_preserving_indent(code_line: str) -> str:
    """Strip Python `#` comments outside string literals while preserving leading indentation."""
    in_quote: str | None = None
    escaped = False
    for idx, ch in enumerate(code_line):
        if in_quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch in ("'", '"'):
            in_quote = ch
        elif ch == "#":
            return code_line[:idx].rstrip()
    return code_line.rstrip()


def normalize_code_patch(code_patch: str) -> str:
    """Normalize a production unified diff while preserving Python leading indentation.

    Strips full-line and inline comments, blank lines, and trailing whitespace,
    and sorts file blocks deterministically by file path. Leading indentation is
    strictly preserved so distinct Python block scopes never hash-collide.
    """
    blocks = _split_diff_blocks(code_patch)
    if not blocks:
        return ""

    norm_sections: list[str] = []
    for path, blk in sorted(blocks, key=lambda pair: pair[0]):
        kept: list[str] = [f"FILE:{path}"]
        for raw_line in blk.splitlines():
            if raw_line.startswith(
                (
                    "+++",
                    "---",
                    "diff --git ",
                    "@@",
                    "index ",
                    "new file",
                    "deleted file",
                    "old mode",
                    "new mode",
                )
            ):
                continue
            if not raw_line or raw_line[0] not in ("+", "-"):
                continue
            prefix = raw_line[0]
            body = _strip_inline_comment_preserving_indent(raw_line[1:])
            if not body.strip():
                continue
            kept.append(f"{prefix}{body}")
        if len(kept) > 1:
            norm_sections.append("\n".join(kept))
    return "\n".join(norm_sections)


def hash_normalized_code(norm_code: str) -> str:
    if not norm_code:
        return ""
    return hashlib.sha256(norm_code.encode("utf-8")).hexdigest()[:16]


def compute_pairwise_similarity(
    files_a: Sequence[str],
    norm_a: str,
    files_b: Sequence[str],
    norm_b: str,
) -> float:
    """Compute ``0.4 * file_jaccard + 0.6 * SequenceMatcher(norm_code).ratio()``."""
    set_a = set(files_a)
    set_b = set(files_b)
    union = set_a | set_b
    jaccard = (len(set_a & set_b) / len(union)) if union else 1.0
    seq_ratio = difflib.SequenceMatcher(None, norm_a, norm_b).ratio()
    return 0.4 * jaccard + 0.6 * seq_ratio


# ---------------------------------------------------------------------------
# Stage 2: Strict events.jsonl command extraction, sanitization & fallback
# ---------------------------------------------------------------------------


def sanitize_test_command(raw_cmd: str) -> list[str] | None:
    """Strictly validate and parse a candidate-executed test command into a ``shell=False`` argv.

    Rejects truncated commands, unclosed quotes, shell metacharacters,
    non-allowlisted commands, forbidden options, parent-directory traversal,
    and targetless full-suite invocations.
    """
    if not isinstance(raw_cmd, str):
        return None
    cmd = raw_cmd.strip()
    if not cmd:
        return None

    low = cmd.lower()
    if cmd.endswith(("...", "…")) or any(tok in low for tok in _TRUNCATION_MARKERS):
        return None
    if any(meta in cmd for meta in _SHELL_META_SUBSTRINGS):
        return None

    try:
        argv = shlex.split(cmd, posix=True)
    except ValueError:
        return None
    if not argv:
        return None

    # Normalize and verify exact allowlisted test runner prefix.
    normalized: list[str] | None = None
    rest_start = 0

    if argv[0] == "pytest":
        normalized = ["pytest"]
        rest_start = 1
    elif (
        len(argv) >= 3
        and argv[0] in ("python", "python3")
        and argv[1] == "-m"
        and argv[2] == "pytest"
    ):
        normalized = ["python", "-m", "pytest"]
        rest_start = 3
    elif argv[0] in ("./tests/runtests.py", "tests/runtests.py"):
        normalized = ["python", "tests/runtests.py"]
        rest_start = 1
    elif (
        len(argv) >= 2
        and argv[0] in ("python", "python3")
        and argv[1] in ("./tests/runtests.py", "tests/runtests.py")
    ):
        normalized = ["python", "tests/runtests.py"]
        rest_start = 2
    elif argv[0] in ("bin/test", "./bin/test"):
        normalized = ["python", "bin/test"]
        rest_start = 1
    elif (
        len(argv) >= 2
        and argv[0] in ("python", "python3")
        and argv[1] in ("bin/test", "./bin/test")
    ):
        normalized = ["python", "bin/test"]
        rest_start = 2
    elif (
        len(argv) >= 3
        and argv[0] in ("python", "python3")
        and argv[1] == "-m"
        and argv[2] == "unittest"
    ):
        normalized = ["python", "-m", "unittest"]
        rest_start = 3
    else:
        return None

    rest = argv[rest_start:]
    if not rest:
        # Reject targetless full-suite invocations (e.g. bare `pytest`).
        return None

    # Reject dangling value-requiring flags (common sign of mid-command truncation).
    if rest[-1] in _VALUE_REQUIRED_FLAGS:
        return None

    has_target = False
    skip_next = False
    for tok in rest:
        if any(meta in tok for meta in _SHELL_META_SUBSTRINGS):
            return None
        if tok.endswith(("...", "…")):
            return None
        if ".." in tok.split("/"):
            return None
        if skip_next:
            skip_next = False
            continue
        flag_name = tok.split("=", 1)[0]
        if flag_name in _FORBIDDEN_TEST_FLAGS:
            return None
        if tok in _VALUE_REQUIRED_FLAGS:
            skip_next = True
            continue
        if tok.startswith("-"):
            continue
        # Disallow arbitrary absolute paths outside /testbed
        if tok.startswith("/") and not tok.startswith("/testbed/"):
            return None
        has_target = True

    if not has_target:
        return None

    return [*normalized, *rest]


_SAFE_OUTPUT_FILTER_BINS: frozenset[str] = frozenset({"tail", "head", "grep", "egrep", "fgrep"})
_SAFE_GIT_STATUS_FLAGS: frozenset[str] = frozenset(
    {"-s", "--short", "--porcelain", "-b", "--branch", "-u", "-uno", "--untracked-files=no"}
)
_SAFE_GIT_DIFF_FLAGS: frozenset[str] = frozenset(
    {"--stat", "--name-only", "--name-status", "--shortstat", "--cached", "--staged", "--"}
)
_BASH_TOOL_NAMES: frozenset[str] = frozenset({"", "bash", "run_shell", "shell"})
_TOP_LEVEL_TESTS_REPOS: tuple[str, ...] = (
    "sphinx",
    "pylint",
    "seaborn",
    "requests",
    "flask",
    "click",
    "marshmallow",
)


def _split_and_chain(raw_cmd: str) -> list[str] | None:
    """Split a shell command string on quote-aware ``&&`` while rejecting unsafe operators.

    Rejects ``;``, ``||``, backticks, ``$``, newlines, NUL, file redirections
    (``>``, ``>>``, ``<`` except ``2>&1``), standalone ``&``, and unclosed quotes.
    """
    cmd = raw_cmd.strip()
    if not cmd:
        return None
    if any(ch in cmd for ch in ("`", "$", "\n", "\r", "\x00")):
        return None

    segments: list[str] = []
    buf: list[str] = []
    in_quote: str | None = None
    escaped = False
    i = 0
    n = len(cmd)

    while i < n:
        ch = cmd[i]
        if in_quote is not None:
            buf.append(ch)
            if in_quote == '"' and escaped:
                escaped = False
            elif in_quote == '"' and ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            i += 1
            continue

        if ch in ("'", '"'):
            in_quote = ch
            buf.append(ch)
            i += 1
            continue

        if ch in (";", "<"):
            return None

        # Reject `||` while allowing single `|` for later read-only output filter checks
        if ch == "|":
            if i + 1 < n and cmd[i + 1] == "|":
                return None
            buf.append(ch)
            i += 1
            continue

        # Allow `2>&1` ONLY as an exact token; reject all other `>` redirections
        if ch == ">":
            prev_is_2 = len(buf) >= 1 and buf[-1] == "2" and (len(buf) == 1 or buf[-2].isspace())
            next_is_amp1 = (
                i + 2 < n
                and cmd[i + 1] == "&"
                and cmd[i + 2] == "1"
                and (i + 3 == n or cmd[i + 3].isspace() or cmd[i + 3] in ("|", "&"))
            )
            if prev_is_2 and next_is_amp1:
                buf.append(">&1")
                i += 3
                continue
            return None

        if ch == "&":
            if i + 1 < n and cmd[i + 1] == "&":
                seg = "".join(buf).strip()
                if not seg:
                    return None
                segments.append(seg)
                buf = []
                i += 2
                continue
            return None

        buf.append(ch)
        i += 1

    if in_quote is not None:
        return None
    last_seg = "".join(buf).strip()
    if not last_seg:
        return None
    segments.append(last_seg)
    return segments


def _split_pipes_quote_aware(seg: str) -> list[str] | None:
    """Split a single segment on quote-aware single ``|``."""
    parts: list[str] = []
    buf: list[str] = []
    in_quote: str | None = None
    escaped = False
    for ch in seg:
        if in_quote is not None:
            buf.append(ch)
            if in_quote == '"' and escaped:
                escaped = False
            elif in_quote == '"' and ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch in ("'", '"'):
            in_quote = ch
            buf.append(ch)
            continue
        if ch == "|":
            part = "".join(buf).strip()
            if not part:
                return None
            parts.append(part)
            buf = []
            continue
        buf.append(ch)
    if in_quote is not None:
        return None
    last = "".join(buf).strip()
    if not last:
        return None
    parts.append(last)
    return parts


def _is_safe_rel_path(tok: str) -> bool:
    if not tok or tok.startswith(("/", "~", "-")):
        return False
    if any(ch in tok for ch in ("*", "?", "[", "]", "\\", "\x00")):
        return False
    if ".." in tok.split("/"):
        return False
    return True


def _is_safe_output_filter_stage(stage: str) -> bool:
    """Return True if a single pipe stage is a read-only output filter (tail/head/grep).

    Allows regex alternations like ``grep -E "^(OK|FAILED|Ran)"`` inside quotes
    while rejecting any unquoted shell metacharacters, redirections, or other binaries.
    """
    s = stage.strip()
    if not s or any(ch in s for ch in ("`", "$", "\n", "\r", "\x00")):
        return False
    in_quote: str | None = None
    escaped = False
    for ch in s:
        if in_quote is not None:
            if in_quote == '"' and escaped:
                escaped = False
            elif in_quote == '"' and ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch in ("'", '"'):
            in_quote = ch
            continue
        if ch in (";", "&", "|", ">", "<"):
            return False
    if in_quote is not None:
        return False
    try:
        tokens = shlex.split(s, posix=True)
    except ValueError:
        return False
    return bool(tokens) and tokens[0] in _SAFE_OUTPUT_FILTER_BINS


def _is_harmless_chain_segment(seg: str) -> tuple[bool, str | None]:
    """Validate strictly harmless non-test ``&&`` chain segments.

    Allows ONLY:
      - ``cd /testbed`` or ``cd /testbed/tests``
      - workspace-relative temp-file cleanup ``rm [-f] <rel_path>...``
      - strictly read-only ``git status`` / ``git diff``

    Returns ``(is_harmless, new_subdir_or_none)``.
    """
    if "|" in seg:
        return False, None
    cleaned = seg[:-5].strip() if seg.endswith(" 2>&1") else seg.strip()
    if cleaned == "cd /testbed":
        return True, ""
    if cleaned == "cd /testbed/tests":
        return True, "tests"

    try:
        tokens = shlex.split(cleaned, posix=True)
    except ValueError:
        return False, None
    if not tokens:
        return False, None

    if tokens[0] == "rm":
        targets: list[str] = []
        for tok in tokens[1:]:
            if tok == "-f":
                continue
            if tok.startswith("-"):
                # Reject -r, -R, -rf, -fr, --recursive, etc.
                return False, None
            if not _is_safe_rel_path(tok):
                return False, None
            targets.append(tok)
        return (len(targets) >= 1), None

    if tokens[0] == "git" and len(tokens) >= 2:
        sub = tokens[1]
        if sub == "status":
            if all(tok in _SAFE_GIT_STATUS_FLAGS for tok in tokens[2:]):
                return True, None
            return False, None
        if sub == "diff":
            for tok in tokens[2:]:
                if tok in _SAFE_GIT_DIFF_FLAGS:
                    continue
                if tok.startswith("-"):
                    return False, None
                if not _is_safe_rel_path(tok):
                    return False, None
            return True, None
        return False, None

    return False, None


def _unwrap_readonly_test_segments(raw_cmd: str) -> list[tuple[str, bool]]:
    """Safely extract test command(s) from allowlisted ``&&``-chained Bash wrappers.

    Every non-test segment in the chain MUST match ``_is_harmless_chain_segment``
    (``cd /testbed``, ``cd /testbed/tests``, single workspace-relative
    ``rm [-f] <rel_path>``, or read-only ``git status`` / ``git diff``).
    Every test segment may carry ``2>&1`` and/or strictly read-only pipe filters
    (``tail``, ``head``, ``grep``, ``egrep``, ``fgrep``), and MUST pass
    ``sanitize_test_command``.

    Returns a list of ``(base_test_cmd, was_piped)`` tuples (empty if any segment
    violates the safety invariants).
    """
    segments = _split_and_chain(raw_cmd)
    if not segments:
        return []

    current_subdir = ""
    extracted: list[tuple[str, bool]] = []

    for seg in segments:
        harmless, maybe_subdir = _is_harmless_chain_segment(seg)
        if harmless:
            if maybe_subdir is not None:
                current_subdir = maybe_subdir
            continue

        # Must be a valid test segment (optionally with trailing read-only pipe filter)
        seg_piped = False
        base_part = seg
        if "|" in seg:
            pipe_parts = _split_pipes_quote_aware(seg)
            if not pipe_parts or len(pipe_parts) < 2:
                return []
            pipe_stages = pipe_parts[1:]
            if not all(_is_safe_output_filter_stage(s) for s in pipe_stages):
                return []
            base_part = pipe_parts[0].strip()
            seg_piped = True

        if base_part.endswith(" 2>&1"):
            base_part = base_part[:-5].strip()

        if current_subdir == "tests":
            m_rt = re.match(r"^(?:(python3?)\s+)?(?:\./)?runtests\.py\b(.*)$", base_part)
            if m_rt:
                py_bin = m_rt.group(1) or "python"
                base_part = f"{py_bin} tests/runtests.py{m_rt.group(2)}".strip()

        if sanitize_test_command(base_part) is None:
            # Unknown or unsafe segment in the `&&` chain -> reject entire chain.
            return []

        extracted.append((base_part, seg_piped))

    return extracted


def _unwrap_readonly_test_wrapper(raw_cmd: str) -> tuple[str, bool]:
    """Return the first safely extracted ``(base_cmd, was_piped)`` from ``raw_cmd``."""
    extracted = _unwrap_readonly_test_segments(raw_cmd)
    if not extracted:
        return "", False
    return extracted[0]


def _extract_command_strings_from_event(ev: Mapping[str, Any]) -> list[tuple[str, bool]]:
    """Best-effort extraction of raw shell command strings from a CommandAgent event record.

    Returns ``(unwrapped_cmd, was_piped)`` tuples so callers can distinguish direct
    exit codes from exit codes masked by a trailing pipe (e.g. ``| tail``).
    """
    found: list[tuple[str, bool]] = []

    def _add_raw(val: str) -> None:
        for cleaned, was_piped in _unwrap_readonly_test_segments(val):
            if cleaned:
                found.append((cleaned, was_piped))

    def _visit(obj: Any) -> None:
        if isinstance(obj, Mapping):
            for key in ("command", "cmd", "command_summary"):
                val = obj.get(key)
                if isinstance(val, str) and val.strip():
                    _add_raw(val)
                elif isinstance(val, list) and val and all(isinstance(x, str) for x in val):
                    _add_raw(" ".join(shlex.quote(x) for x in val))
            for nested_key in ("args", "arguments", "input", "tool_input", "params", "payload"):
                nested = obj.get(nested_key)
                if isinstance(nested, Mapping):
                    _visit(nested)
                elif isinstance(nested, str) and nested.strip().startswith("{"):
                    try:
                        parsed = json.loads(nested)
                        if isinstance(parsed, Mapping):
                            _visit(parsed)
                    except json.JSONDecodeError:
                        pass
            # Inspect snippet fields only if they look like direct test commands (sanitizer rejects truncation)
            for snip_key in ("body_snippet", "argument_shape"):
                snip = obj.get(snip_key)
                if isinstance(snip, str) and snip.strip():
                    if snip.strip().startswith("{"):
                        try:
                            parsed = json.loads(snip)
                            if isinstance(parsed, Mapping):
                                _visit(parsed)
                        except json.JSONDecodeError:
                            pass
                    else:
                        _add_raw(snip)

    _visit(ev)
    return found


def _extract_edit_target_path(ev: Mapping[str, Any]) -> str | None:
    """Extract target file path from an Edit/Write tool_call_raw or tool event, if present."""
    for direct_key in ("path", "file_path"):
        val = ev.get(direct_key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    args = ev.get("arguments")
    if isinstance(args, Mapping):
        for direct_key in ("path", "file_path"):
            val = args.get(direct_key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        summaries = args.get("argument_summaries")
        if isinstance(summaries, Mapping):
            for direct_key in ("path", "file_path"):
                entry = summaries.get(direct_key)
                if isinstance(entry, Mapping):
                    prev = entry.get("preview")
                    if isinstance(prev, str) and prev.strip():
                        return prev.strip()
    return None


def _norm_repo_rel_path(raw: str) -> str:
    p = raw.strip().replace("\\", "/")
    if p.startswith("/testbed/"):
        p = p[len("/testbed/") :]
    return p.lstrip("./")


def extract_events_telemetry(
    events_path: Path | None,
    *,
    code_files: Sequence[str] | None = None,
) -> EventsTelemetry:
    """Extract sanitized test commands and post-edit test telemetry from ``events.jsonl``."""
    telemetry = EventsTelemetry()
    if events_path is None or not events_path.is_file():
        return telemetry

    norm_code_files = (
        [_norm_repo_rel_path(cf) for cf in code_files if cf and cf.strip()] if code_files else []
    )
    seen_all: set[tuple[str, ...]] = set()
    seen_ok: set[tuple[str, ...]] = set()
    saw_edit = False
    pending_edit_path: str | None = None
    pending_test_cmds: list[tuple[list[str], bool]] | None = None

    try:
        with events_path.open("r", encoding="utf-8", errors="replace") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(ev, Mapping):
                    continue

                tool_name = (
                    str(ev.get("tool") or ev.get("tool_name") or ev.get("name") or "")
                    .strip()
                    .lower()
                )
                event_kind = str(ev.get("event") or ev.get("type") or "").strip().lower()

                if tool_name in _EDIT_TOOL_NAMES:
                    ev_path = _extract_edit_target_path(ev)
                    if event_kind == "tool_call_raw":
                        pending_edit_path = ev_path
                        continue
                    target_path = ev_path or pending_edit_path
                    pending_edit_path = None
                    # If we know the candidate's production code_files and the edited path is
                    # explicitly an unrelated temporary helper script (e.g. `fix_check.py`),
                    # do not invalidate a passing post-edit test on the real code change.
                    affects_code = True
                    if norm_code_files and target_path:
                        norm_tp = _norm_repo_rel_path(target_path)
                        affects_code = any(
                            cf == norm_tp or cf.startswith(norm_tp) for cf in norm_code_files
                        )
                    if affects_code:
                        saw_edit = True
                        telemetry.post_edit_test_ok = False

                raw_cmds = _extract_command_strings_from_event(ev)
                sanitized_in_ev: list[tuple[list[str], bool]] = []
                for raw_cmd, was_piped in raw_cmds:
                    argv = sanitize_test_command(raw_cmd)
                    if argv is not None:
                        sanitized_in_ev.append((argv, was_piped))
                        key = tuple(argv)
                        if key not in seen_all:
                            seen_all.add(key)
                            telemetry.commands.append(argv)

                # Track command outcome (inline exit_code / ok / status, or following Bash tool_execute/result)
                ev_exit = ev.get("exit_code")
                ev_ok = ev.get("ok")
                ev_status = str(ev.get("status") or "").strip().lower()
                is_success = (
                    (ev_exit == 0)
                    or (ev_ok is True and ev_exit is None)
                    or (ev_status == "ok" and ev_exit is None and ev_ok is None)
                )
                is_failure = (
                    (ev_exit is not None and ev_exit != 0)
                    or (ev_ok is False)
                    or (ev_status in ("error", "failed", "timeout"))
                )

                if sanitized_in_ev:
                    pending_test_cmds = list(sanitized_in_ev)
                    if is_success:
                        for argv, was_piped in sanitized_in_ev:
                            if not was_piped:
                                key = tuple(argv)
                                if key not in seen_ok:
                                    seen_ok.add(key)
                                    telemetry.succeeded_commands.append(argv)
                                if saw_edit:
                                    telemetry.post_edit_test_ok = True
                        pending_test_cmds = None
                    elif is_failure:
                        if saw_edit:
                            telemetry.post_edit_test_ok = False
                        pending_test_cmds = None
                elif pending_test_cmds is not None and (
                    tool_name in _BASH_TOOL_NAMES
                    and (
                        "result" in event_kind
                        or event_kind == "tool_execute"
                        or ev_exit is not None
                        or ev_ok is not None
                        or ev_status in ("ok", "error", "failed", "timeout")
                    )
                ):
                    if is_success:
                        for argv, was_piped in pending_test_cmds:
                            if not was_piped:
                                key = tuple(argv)
                                if key not in seen_ok:
                                    seen_ok.add(key)
                                    telemetry.succeeded_commands.append(argv)
                                if saw_edit:
                                    telemetry.post_edit_test_ok = True
                    elif is_failure:
                        if saw_edit:
                            telemetry.post_edit_test_ok = False
                    pending_test_cmds = None
    except OSError:
        pass

    return telemetry


def _django_test_label_from_path(test_path: str) -> str:
    """Convert a Django test file path (e.g. ``tests/timezones/tests.py``) to a runtests.py label."""
    norm = test_path.replace("\\", "/").lstrip("./")
    if norm.startswith("tests/"):
        norm = norm[len("tests/") :]
    if norm.endswith(".py"):
        norm = norm[:-3]
    parts = [p for p in norm.split("/") if p]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts) if parts else norm


def build_fallback_test_commands(
    instance_id: str,
    code_files: Sequence[str],
    *,
    repo: str | None = None,
) -> list[list[str]]:
    """Deterministically map edited production modules to repo-aware existing test commands."""
    repo_hint = (repo or instance_id).lower()
    commands: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()

    def _add(argv: list[str]) -> None:
        key = tuple(argv)
        if key not in seen:
            seen.add(key)
            commands.append(argv)

    for rel in code_files:
        norm = rel.replace("\\", "/").lstrip("./")
        if not norm.endswith(".py"):
            continue
        p = Path(norm)
        stem = p.stem
        if stem == "__init__":
            stem = p.parent.name

        if "django" in repo_hint:
            # Map `django/utils/timezone.py` -> `timezones` or `utils_tests` / module name
            if len(p.parts) >= 2:
                app = p.parts[1]
                if app == "contrib" and len(p.parts) >= 3:
                    app = f"{p.parts[2]}_tests"
                _add(["python", "tests/runtests.py", "--parallel=1", app])
        elif "sympy" in repo_hint:
            # Map `sympy/<a>/<b>.py` -> `sympy/<a>/tests/test_<b>.py`
            test_rel = str(p.parent / "tests" / f"test_{stem}.py")
            _add(["python", "bin/test", test_rel])
        else:
            # Standard pytest repos: top-level `tests/` repos vs package-local `tests/` repos
            if "pytest" in repo_hint and norm.startswith("src/_pytest/"):
                _add(["pytest", "-q", f"testing/test_{stem}.py"])
            elif norm.startswith("src/") or any(tok in repo_hint for tok in _TOP_LEVEL_TESTS_REPOS):
                _add(["pytest", "-q", f"tests/test_{stem}.py"])
            else:
                _add(["pytest", "-q", str(p.parent / "tests" / f"test_{stem}.py")])
        if len(commands) >= MAX_SHARED_COMMANDS:
            break

    return commands


def build_shared_regression_plan(
    instance_id: str,
    candidates: Sequence[CandidatePatch],
    telemetry_by_id: Mapping[str, EventsTelemetry],
    diff_parts_by_id: Mapping[str, DiffParts],
    *,
    repo: str | None = None,
    max_commands: int = MAX_SHARED_COMMANDS,
) -> tuple[list[list[str]], bool]:
    """Construct ``(commands, is_fallback)`` for Stage 2 shared regression checks."""
    counts: Counter[tuple[str, ...]] = Counter()
    ok_counts: Counter[tuple[str, ...]] = Counter()

    for cand in candidates:
        tel = telemetry_by_id.get(cand.candidate_id)
        if tel is None:
            continue
        for argv in tel.commands:
            counts[tuple(argv)] += 1
        for argv in tel.succeeded_commands:
            ok_counts[tuple(argv)] += 1

    if counts:
        # Prefer commands that succeeded in candidate runs and appeared across more candidates.
        ranked = sorted(
            counts.keys(),
            key=lambda cmd: (-ok_counts[cmd], -counts[cmd], len(cmd), cmd),
        )
        return [list(cmd) for cmd in ranked[:max_commands]], False

    # Fallback: deterministic edited-module -> existing test-file mapping
    all_code_files: list[str] = []
    for cand in candidates:
        dp = diff_parts_by_id.get(cand.candidate_id)
        if dp:
            for fpath in dp.code_files:
                if fpath not in all_code_files:
                    all_code_files.append(fpath)
    return build_fallback_test_commands(instance_id, all_code_files, repo=repo)[:max_commands], True


def build_shared_regression_commands(
    instance_id: str,
    candidates: Sequence[CandidatePatch],
    telemetry_by_id: Mapping[str, EventsTelemetry],
    diff_parts_by_id: Mapping[str, DiffParts],
    *,
    repo: str | None = None,
    max_commands: int = MAX_SHARED_COMMANDS,
) -> list[list[str]]:
    """Construct ONE shared, deterministic test command set run identically on all candidates."""
    cmds, _is_fallback = build_shared_regression_plan(
        instance_id,
        candidates,
        telemetry_by_id,
        diff_parts_by_id,
        repo=repo,
        max_commands=max_commands,
    )
    return cmds


def build_cross_test_commands(
    instance_id: str,
    test_files: Sequence[str],
    *,
    repo: str | None = None,
) -> list[list[str]]:
    """Build repo-aware ``shell=False`` commands targeting candidate-authored test files."""
    py_tests = [p.replace("\\", "/").lstrip("./") for p in test_files if p.endswith(".py")]
    if not py_tests:
        return []
    repo_hint = (repo or instance_id).lower()

    if "django" in repo_hint:
        labels = list(dict.fromkeys(_django_test_label_from_path(p) for p in py_tests))
        return [["python", "tests/runtests.py", "--parallel=1", *labels]]
    if "sympy" in repo_hint:
        return [["python", "bin/test", *py_tests]]
    return [["pytest", "-q", *py_tests]]


# ---------------------------------------------------------------------------
# Repo-aware structured test output parsing (pytest, Django unittest, SymPy)
# ---------------------------------------------------------------------------

_PYTEST_SUMMARY_RE = re.compile(
    r"(?:^|=+\s*)(?P<body>[^=\n]*?\b(?:passed|failed|error|errors|skipped|xfailed|no tests ran)\b[^=\n]*?)\s+in\s+[0-9.]+s",
    re.IGNORECASE | re.MULTILINE,
)
_DJANGO_RAN_RE = re.compile(r"Ran\s+(?P<total>\d+)\s+tests?\s+in\s+[0-9.]+s", re.IGNORECASE)
_DJANGO_FAILED_RE = re.compile(r"FAILED\s*\((?P<details>[^)]+)\)")
_DJANGO_OK_RE = re.compile(r"^OK(?:\s*\((?P<details>[^)]+)\))?\s*$", re.MULTILINE)
_SYMPY_SUMMARY_RE = re.compile(
    r"tests finished:\s*(?P<body>[^\n]+?)(?:,\s*in\s+[0-9.]+\s*seconds|\s+in\s+[0-9.]+\s*seconds)",
    re.IGNORECASE,
)


def parse_test_output(
    argv: Sequence[str],
    stdout: str,
    stderr: str,
    returncode: int,
    *,
    timed_out: bool = False,
    apply_failed: bool = False,
) -> TestRunResult:
    """Parse structured ``(passed, failed, errors)`` from pytest, Django unittest, or SymPy output."""
    if apply_failed:
        return TestRunResult(
            argv=list(argv),
            returncode=returncode,
            passed=0,
            failed=0,
            errors=1,
            timed_out=False,
            apply_failed=True,
            runner="apply",
        )

    combined = f"{stdout}\n{stderr}"
    passed = 0
    failed = 0
    errors = 0
    runner = "unknown"
    parsed_any = False

    # 1. SymPy bin/test summary
    sympy_matches = list(_SYMPY_SUMMARY_RE.finditer(combined))
    if sympy_matches:
        body = sympy_matches[-1].group("body")
        runner = "sympy"
        m_p = re.search(r"(\d+)\s+passed", body, re.IGNORECASE)
        m_f = re.search(r"(\d+)\s+failed", body, re.IGNORECASE)
        m_e = re.search(r"(\d+)\s+exceptions?", body, re.IGNORECASE)
        passed = int(m_p.group(1)) if m_p else 0
        failed = int(m_f.group(1)) if m_f else 0
        errors = int(m_e.group(1)) if m_e else 0
        parsed_any = True

    # 2. Django runtests.py / Python unittest summary
    if not parsed_any:
        ran_matches = list(_DJANGO_RAN_RE.finditer(combined))
        if ran_matches:
            total = int(ran_matches[-1].group("total"))
            runner = "unittest"
            fail_matches = list(_DJANGO_FAILED_RE.finditer(combined))
            ok_matches = list(_DJANGO_OK_RE.finditer(combined))
            skipped = 0
            if fail_matches:
                details = fail_matches[-1].group("details")
                m_f = re.search(r"failures=(\d+)", details)
                m_e = re.search(r"errors=(\d+)", details)
                m_s = re.search(r"skipped=(\d+)", details)
                failed = int(m_f.group(1)) if m_f else 0
                errors = int(m_e.group(1)) if m_e else 0
                skipped = int(m_s.group(1)) if m_s else 0
                passed = max(0, total - failed - errors - skipped)
                parsed_any = True
            elif ok_matches:
                details = ok_matches[-1].group("details") or ""
                m_s = re.search(r"skipped=(\d+)", details)
                skipped = int(m_s.group(1)) if m_s else 0
                passed = max(0, total - skipped)
                failed = 0
                errors = 0
                parsed_any = True
            elif total == 0:
                passed = failed = errors = 0
                parsed_any = True

    # 3. Pytest summary line
    if not parsed_any:
        pytest_matches = list(_PYTEST_SUMMARY_RE.finditer(combined))
        if pytest_matches:
            body = pytest_matches[-1].group("body")
            runner = "pytest"
            if "no tests ran" in body.lower():
                passed = failed = errors = 0
            else:
                m_p = re.search(r"(\d+)\s+passed", body, re.IGNORECASE)
                m_f = re.search(r"(\d+)\s+failed", body, re.IGNORECASE)
                m_e = re.search(r"(\d+)\s+errors?", body, re.IGNORECASE)
                passed = int(m_p.group(1)) if m_p else 0
                failed = int(m_f.group(1)) if m_f else 0
                errors = int(m_e.group(1)) if m_e else 0
            parsed_any = True

    # Zero-test non-pass guard: `collected 0 items` or rc==5 (pytest no tests collected)
    if not parsed_any and ("collected 0 items" in combined.lower() or returncode == 5):
        runner = "pytest"
        passed = failed = errors = 0
        parsed_any = True

    # Crash / syntax / import / timeout guard: non-zero exit with 0 parsed failures/errors
    # must count as an error so broken candidates never beat candidates with baseline failures.
    if (timed_out or (returncode != 0 and returncode != 5)) and failed == 0 and errors == 0:
        errors = 1

    return TestRunResult(
        argv=list(argv),
        returncode=int(returncode),
        passed=passed,
        failed=failed,
        errors=errors,
        timed_out=timed_out,
        apply_failed=False,
        runner=runner,
    )


# ---------------------------------------------------------------------------
# Docker --network none verification runner with strict cleanup
# ---------------------------------------------------------------------------


def build_select_container_name(instance_id: str, *, unique_suffix: str | None = None) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "-", instance_id).strip(".-").lower() or "task"
    suffix = unique_suffix or secrets.token_hex(4)
    max_body = max(1, 46 - len(suffix))
    return f"ci-sel-{sanitized[:max_body].rstrip('.-')}-{suffix}"


def build_verify_docker_cmd(
    *,
    container_name: str,
    image: str,
    platform: str,
    instance_id: str,
    mount_dir: Path,
    docker_cpus: float = DEFAULT_VERIFY_CPUS,
    docker_memory: str = DEFAULT_VERIFY_MEMORY,
    docker_bin: str = "docker",
) -> list[str]:
    """Build hardened ``docker run --network none`` argv for zero-leakage verification."""
    return [
        docker_bin,
        "run",
        "--name",
        container_name,
        "--platform",
        platform,
        "--network",
        "none",
        "--cpus",
        f"{docker_cpus:g}",
        "--memory",
        docker_memory,
        "--label",
        MANAGED_BY_LABEL,
        "--label",
        SELECT_MODE_LABEL,
        "--label",
        f"{DOCKER_INSTANCE_LABEL}={instance_id}",
        "-e",
        f"CONDA_DEFAULT_ENV={DEFAULT_CONDA_ENV}",
        "-e",
        f"CONDA_PREFIX={DEFAULT_CONDA_PREFIX}",
        "-e",
        f"PATH={DEFAULT_CONTAINER_PATH}",
        "-e",
        "PYTHONUNBUFFERED=1",
        "-v",
        f"{mount_dir.resolve()}:/in:ro",
        image,
        "python",
        "-c",
        CONTAINER_VERIFY_HARNESS,
    ]


class _ActiveContainerRegistry:
    """Thread-safe tracker of running select containers for SIGINT/SIGTERM cleanup."""

    def __init__(self, docker_bin: str = "docker") -> None:
        self.docker_bin = docker_bin
        self._lock = threading.Lock()
        self._active: set[str] = set()
        self.stop_event = threading.Event()

    def add(self, name: str) -> None:
        with self._lock:
            self._active.add(name)

    def discard(self, name: str) -> None:
        with self._lock:
            self._active.discard(name)

    def cleanup_all(self) -> None:
        with self._lock:
            names = list(self._active)
        for name in names:
            force_remove_container(name, docker_bin=self.docker_bin)
            self.discard(name)


def run_docker_verification(
    *,
    instance_id: str,
    image: str,
    code_patch: str,
    test_patch: str | None = None,
    commands: Sequence[Sequence[str]] = (),
    commands_are_fallback: bool = False,
    cmd_timeout: float = DEFAULT_CMD_TIMEOUT,
    platform: str = DEFAULT_PLATFORM,
    docker_cpus: float = DEFAULT_VERIFY_CPUS,
    docker_memory: str = DEFAULT_VERIFY_MEMORY,
    docker_bin: str = "docker",
    registry: _ActiveContainerRegistry | None = None,
) -> tuple[bool, bool, list[TestRunResult]]:
    """Run ``git apply`` + ``shell=False`` test commands inside a ``--network none`` container.

    Returns ``(apply_ok, test_apply_ok, test_results)``.
    Guarantees deterministic ``docker rm -f`` cleanup in ``finally``.
    """
    if registry is not None and registry.stop_event.is_set():
        raise KeyboardInterrupt("Selection interrupted by signal")

    cname = build_select_container_name(instance_id)
    with tempfile.TemporaryDirectory(prefix="ci_sel_") as tmp_dir_str:
        mount_dir = Path(tmp_dir_str)
        code_path = mount_dir / "code.patch"
        code_path.write_text(code_patch, encoding="utf-8")

        spec: dict[str, Any] = {
            "code_patch": "/in/code.patch",
            "test_patch": None,
            "commands": [list(c) for c in commands],
            "commands_are_fallback": bool(commands_are_fallback),
            "cmd_timeout": float(cmd_timeout),
        }
        if test_patch is not None:
            (mount_dir / "test.patch").write_text(test_patch, encoding="utf-8")
            spec["test_patch"] = "/in/test.patch"
        (mount_dir / "spec.json").write_text(json.dumps(spec), encoding="utf-8")

        docker_cmd = build_verify_docker_cmd(
            container_name=cname,
            image=image,
            platform=platform,
            instance_id=instance_id,
            mount_dir=mount_dir,
            docker_cpus=docker_cpus,
            docker_memory=docker_memory,
            docker_bin=docker_bin,
        )

        outer_timeout = max(60.0, float(cmd_timeout) * max(1, len(commands)) + 45.0)
        if registry is not None:
            registry.add(cname)
        try:
            proc = subprocess.run(
                docker_cmd,
                capture_output=True,
                text=True,
                timeout=outer_timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return (
                True,
                True,
                [
                    parse_test_output(
                        list(c),
                        "",
                        "container verification timeout",
                        124,
                        timed_out=True,
                    )
                    for c in commands
                ],
            )
        finally:
            force_remove_container(cname, docker_bin=docker_bin)
            if registry is not None:
                registry.discard(cname)

    payload: dict[str, Any] | None = None
    for line in reversed((proc.stdout or "").splitlines()):
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                obj = json.loads(stripped)
                if isinstance(obj, dict) and "apply_ok" in obj:
                    payload = obj
                    break
            except json.JSONDecodeError:
                continue

    if payload is None:
        # Container failed before emitting JSON (e.g., missing image or OOM)
        return (
            False,
            False,
            [
                parse_test_output(
                    list(c),
                    proc.stdout or "",
                    proc.stderr or f"container exited {proc.returncode}",
                    proc.returncode or 1,
                )
                for c in commands
            ],
        )

    apply_ok = bool(payload.get("apply_ok"))
    test_apply_ok = bool(payload.get("test_apply_ok", True))
    if not apply_ok:
        return False, False, []
    if test_patch is not None and not test_apply_ok:
        return (
            True,
            False,
            [
                parse_test_output(list(c), "", "test_patch apply failed", 1, apply_failed=True)
                for c in commands
            ],
        )

    parsed_results: list[TestRunResult] = []
    for raw_res in payload.get("results") or []:
        if raw_res.get("skipped_missing"):
            parsed_results.append(
                TestRunResult(
                    argv=list(raw_res.get("argv") or []),
                    returncode=0,
                    passed=0,
                    failed=0,
                    errors=0,
                    timed_out=False,
                    apply_failed=False,
                    runner="skipped",
                )
            )
            continue
        parsed_results.append(
            parse_test_output(
                raw_res.get("argv") or [],
                str(raw_res.get("stdout") or ""),
                str(raw_res.get("stderr") or ""),
                int(raw_res.get("returncode", 1)),
                timed_out=bool(raw_res.get("timed_out", False)),
            )
        )
    return True, True, parsed_results


# Type alias for injectable verifier function (used for Docker execution and unit tests)
VerifyFn = Callable[
    [str, str, str, str | None, Sequence[Sequence[str]]],
    tuple[bool, bool, list[TestRunResult]],
]


# ---------------------------------------------------------------------------
# Candidate discovery & batch metadata loading
# ---------------------------------------------------------------------------


def _load_batch_results_map(batch_dir: Path | None) -> dict[str, dict[str, Any]]:
    if batch_dir is None:
        return {}
    results_path = batch_dir / "results.jsonl"
    if not results_path.is_file():
        return {}
    by_id: dict[str, dict[str, Any]] = {}
    with results_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict) and isinstance(rec.get("id"), str):
                by_id[rec["id"]] = rec
    return by_id


def _load_batch_summary(batch_dir: Path | None) -> dict[str, Any]:
    if batch_dir is None:
        return {}
    summary_path = batch_dir / "summary.json"
    if not summary_path.is_file():
        return {}
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def parse_candidate_dir_spec(spec: str, *, index: int = 1) -> CandidateSource:
    """Parse ``[label=]patches_dir[:runs_dir[:batch_dir]]``."""
    raw = spec.strip()
    label: str | None = None
    if "=" in raw:
        maybe_label, rest = raw.split("=", 1)
        if maybe_label.strip() and "/" not in maybe_label:
            label = maybe_label.strip()
            raw = rest.strip()
    parts = raw.split(":")
    patches_dir = Path(parts[0]).resolve()
    runs_dir = Path(parts[1]).resolve() if len(parts) >= 2 and parts[1].strip() else None
    batch_dir = Path(parts[2]).resolve() if len(parts) >= 3 and parts[2].strip() else None
    if not label:
        label = patches_dir.name or f"cand{index}"
    return CandidateSource(
        label=label,
        patches_dir=patches_dir,
        runs_dir=runs_dir,
        batch_dir=batch_dir,
    )


def _natural_sample_sort_key(path: Path) -> tuple[int, str]:
    m = re.match(r"^s(\d+)$", path.stem)
    return (int(m.group(1)), path.stem) if m else (10**9, path.stem)


def collect_candidates_for_instance(
    instance_id: str,
    *,
    samples_dir: Path | None = None,
    runs_dir: Path | None = None,
    batch_results_single: Mapping[str, Mapping[str, Any]] | None = None,
    candidate_sources: Sequence[CandidateSource] = (),
    source_batch_results: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
) -> list[CandidatePatch]:
    """Discover all candidate patches for a single ``instance_id``."""
    candidates: list[CandidatePatch] = []
    used_ids: set[str] = set()

    def _unique_id(base: str) -> str:
        cid = base
        n = 2
        while cid in used_ids:
            cid = f"{base}_{n}"
            n += 1
        used_ids.add(cid)
        return cid

    # 1. Single-batch `--samples N` layout: `<samples_dir>/<iid>/s<k>.patch`
    if samples_dir is not None:
        inst_samples_dir = samples_dir / instance_id
        if inst_samples_dir.is_dir():
            patch_files = sorted(inst_samples_dir.glob("*.patch"), key=_natural_sample_sort_key)
            for pf in patch_files:
                sample_stem = pf.stem  # e.g. s1
                cid = _unique_id(sample_stem)
                raw = pf.read_text(encoding="utf-8", errors="replace")
                ev_path: Path | None = None
                if runs_dir is not None:
                    cand_ev = runs_dir / f"{instance_id}__{sample_stem}" / "events.jsonl"
                    alt_ev = runs_dir / instance_id / sample_stem / "events.jsonl"
                    if cand_ev.is_file():
                        ev_path = cand_ev
                    elif alt_ev.is_file():
                        ev_path = alt_ev
                b_rec = (
                    (batch_results_single or {}).get(f"{instance_id}__{sample_stem}")
                    or (batch_results_single or {}).get(instance_id)
                    or {}
                )
                candidates.append(
                    CandidatePatch(
                        candidate_id=cid,
                        source_label=sample_stem,
                        instance_id=instance_id,
                        raw_patch=raw,
                        patch_path=pf,
                        events_path=ev_path,
                        batch_status=b_rec.get("status"),
                        batch_exit_code=b_rec.get("exit_code"),
                    )
                )

    # 2. Multi-run `--candidate-dir` layout: `<patches_dir>/<iid>.patch`
    for src in candidate_sources:
        pf = src.patches_dir / f"{instance_id}.patch"
        raw = pf.read_text(encoding="utf-8", errors="replace") if pf.is_file() else ""
        ev_path = None
        if src.runs_dir is not None:
            cand_ev = src.runs_dir / instance_id / "events.jsonl"
            if cand_ev.is_file():
                ev_path = cand_ev
        b_rec = ((source_batch_results or {}).get(src.label) or {}).get(instance_id) or {}
        cid = _unique_id(src.label)
        candidates.append(
            CandidatePatch(
                candidate_id=cid,
                source_label=src.label,
                instance_id=instance_id,
                raw_patch=raw,
                patch_path=pf if pf.is_file() else None,
                events_path=ev_path,
                batch_status=b_rec.get("status"),
                batch_exit_code=b_rec.get("exit_code"),
            )
        )

    return candidates


# ---------------------------------------------------------------------------
# 4-Stage Selection Engine (per instance)
# ---------------------------------------------------------------------------


def select_patch_for_instance(
    item: SelectionDatasetItem,
    candidates: Sequence[CandidatePatch],
    *,
    verify_docker: bool = True,
    keep_test_patch: bool = False,
    verify_fn: VerifyFn | None = None,
) -> tuple[str, dict[str, Any]]:
    """Run the 4-stage zero-leakage selection pipeline for one SWE-bench instance.

    Returns ``(selected_patch_text, per_instance_report_dict)``.
    """
    iid = item.instance_id
    diff_parts_by_id: dict[str, DiffParts] = {}
    telemetry_by_id: dict[str, EventsTelemetry] = {}
    norm_code_by_id: dict[str, str] = {}
    norm_hash_by_id: dict[str, str] = {}

    cand_reports: dict[str, dict[str, Any]] = {}
    for cand in candidates:
        dp = split_unified_diff(cand.raw_patch)
        tel = extract_events_telemetry(cand.events_path, code_files=dp.code_files)
        norm_code = normalize_code_patch(dp.code_patch)
        norm_hash = hash_normalized_code(norm_code)
        diff_parts_by_id[cand.candidate_id] = dp
        telemetry_by_id[cand.candidate_id] = tel
        norm_code_by_id[cand.candidate_id] = norm_code
        norm_hash_by_id[cand.candidate_id] = norm_hash
        cand_reports[cand.candidate_id] = {
            "candidate_id": cand.candidate_id,
            "source_label": cand.source_label,
            "code_files": dp.code_files,
            "test_files": dp.test_files,
            "doc_files": dp.doc_files,
            "code_changed_lines": dp.code_changed_lines,
            "has_code_patch": bool(dp.code_patch.strip()),
            "has_test_patch": bool(dp.test_patch.strip()),
            "norm_hash": norm_hash,
            "post_edit_test_ok": tel.post_edit_test_ok,
            "batch_status": cand.batch_status,
            "batch_exit_code": cand.batch_exit_code,
            "stage1_valid": False,
            "stage2_regression": None,
            "stage3_cross_test_passes": 0,
            "stage4_cluster_votes": 0,
            "stage4_mean_similarity": 0.0,
        }

    # --- Stage 1: Validity & Clean Production-Diff Filter ---
    non_empty = [c for c in candidates if diff_parts_by_id[c.candidate_id].code_patch.strip()]
    for c in non_empty:
        cand_reports[c.candidate_id]["stage1_valid"] = True

    def _emit(
        chosen: CandidatePatch | None,
        reason: str,
        stage2_cmds: list[list[str]],
        stage3_meta: dict[str, Any],
    ) -> tuple[str, dict[str, Any]]:
        if chosen is None:
            patch_out = ""
            chosen_id = None
        else:
            dp = diff_parts_by_id[chosen.candidate_id]
            patch_out = chosen.raw_patch if keep_test_patch else dp.code_patch
            chosen_id = chosen.candidate_id
        return patch_out, {
            "instance_id": iid,
            "total_candidates": len(candidates),
            "selected_candidate_id": chosen_id,
            "selection_reason": reason,
            "shared_regression_commands": stage2_cmds,
            "stage3_cross_tests": stage3_meta,
            "candidates": list(cand_reports.values()),
        }

    # Fast path: <=1 candidate with non-empty code_patch -> 0 verification containers launched.
    if len(non_empty) == 0:
        return _emit(None, "no_valid_code_patch", [], {})
    if len(non_empty) == 1:
        return _emit(non_empty[0], "stage1_single_valid_fast_path", [], {})

    surviving = list(non_empty)
    shared_cmds: list[list[str]] = []
    stage3_meta: dict[str, Any] = {
        "authored_test_candidates": [],
        "validated_test_candidates": [],
        "matrix": {},
    }

    # --- Stage 2: Existing Repository Regression Check (includes Stage 1 git apply --check) ---
    if verify_docker and verify_fn is not None:
        shared_cmds, shared_is_fallback = build_shared_regression_plan(
            iid,
            surviving,
            telemetry_by_id,
            diff_parts_by_id,
            repo=item.repo,
        )
        accepts_fallback = bool(getattr(verify_fn, "_accepts_fallback_flag", False))
        stage2_stats: dict[str, dict[str, Any]] = {}
        applicable: list[CandidatePatch] = []
        for cand in surviving:
            dp = diff_parts_by_id[cand.candidate_id]
            if accepts_fallback:
                apply_ok, _t_ok, cmd_results = verify_fn(  # type: ignore[call-arg]
                    iid,
                    item.image,
                    dp.code_patch,
                    None,
                    shared_cmds,
                    commands_are_fallback=shared_is_fallback,
                )
            else:
                apply_ok, _t_ok, cmd_results = verify_fn(
                    iid,
                    item.image,
                    dp.code_patch,
                    None,
                    shared_cmds,
                )
            if not apply_ok:
                cand_reports[cand.candidate_id]["stage1_valid"] = False
                cand_reports[cand.candidate_id]["stage2_regression"] = {"apply_ok": False}
                continue
            applicable.append(cand)
            total_failed = sum(r.failed for r in cmd_results)
            total_errors = sum(r.errors for r in cmd_results)
            total_passed = sum(r.passed for r in cmd_results)
            zero_test_only = bool(cmd_results) and all(r.zero_tests for r in cmd_results)
            stat = {
                "apply_ok": True,
                "passed": total_passed,
                "failed": total_failed,
                "errors": total_errors,
                "failures_plus_errors": total_failed + total_errors,
                "zero_test_only": zero_test_only,
                "command_results": [r.to_dict() for r in cmd_results],
            }
            stage2_stats[cand.candidate_id] = stat
            cand_reports[cand.candidate_id]["stage2_regression"] = stat

        if len(applicable) == 0:
            return _emit(None, "stage1_all_git_apply_failed", shared_cmds, stage3_meta)
        if len(applicable) == 1:
            return _emit(
                applicable[0], "stage1_single_applicable_candidate", shared_cmds, stage3_meta
            )

        surviving = applicable
        # Rank only when shared commands produced real test signal on at least one candidate.
        if shared_cmds and any(
            not stage2_stats[c.candidate_id]["zero_test_only"] for c in surviving
        ):

            def _s2_key(c: CandidatePatch) -> tuple[int, int, int]:
                st = stage2_stats[c.candidate_id]
                # Penalize zero-test runs relative to candidates that executed real tests;
                # minimize (errors + failed), maximize passed on ties.
                return (
                    1 if st["zero_test_only"] else 0,
                    int(st["failures_plus_errors"]),
                    -int(st["passed"]),
                )

            best_key = min(_s2_key(c) for c in surviving)
            surviving = [c for c in surviving if _s2_key(c) == best_key]
            if len(surviving) == 1:
                return _emit(surviving[0], "stage2_regression_winner", shared_cmds, stage3_meta)

    # --- Stage 3: Bias-Free Cross-Test Verification (Two-Step Self-Bias Guard) ---
    if verify_docker and verify_fn is not None and len(surviving) >= 2:
        test_authors = [c for c in surviving if diff_parts_by_id[c.candidate_id].test_patch.strip()]
        stage3_meta["authored_test_candidates"] = [c.candidate_id for c in test_authors]

        if test_authors:
            # Matrix[test_author_j][candidate_i] = strict_pass bool
            matrix: dict[str, dict[str, dict[str, Any]]] = {}
            validated_authors: list[str] = []

            for author in test_authors:
                author_id = author.candidate_id
                author_dp = diff_parts_by_id[author_id]
                t_cmds = build_cross_test_commands(iid, author_dp.test_files, repo=item.repo)
                if not t_cmds:
                    continue
                matrix[author_id] = {}
                for cand in surviving:
                    cid = cand.candidate_id
                    c_dp = diff_parts_by_id[cid]
                    apply_ok, test_apply_ok, t_results = verify_fn(
                        iid,
                        item.image,
                        c_dp.code_patch,
                        author_dp.test_patch,
                        t_cmds,
                    )
                    passed_all = (
                        apply_ok
                        and test_apply_ok
                        and bool(t_results)
                        and all(r.strict_pass for r in t_results)
                    )
                    matrix[author_id][cid] = {
                        "apply_ok": apply_ok,
                        "test_apply_ok": test_apply_ok,
                        "strict_pass": passed_all,
                        "results": [r.to_dict() for r in t_results],
                    }

                # Step 1 (Validation, i != j): Admit test hunk T_j ONLY if >=1 OTHER surviving
                # candidate (i != j) passes it strictly (rejects self-confirming buggy tests).
                passed_by_other = any(
                    entry["strict_pass"]
                    for cid, entry in matrix[author_id].items()
                    if cid != author_id
                )
                if passed_by_other:
                    validated_authors.append(author_id)

            stage3_meta["validated_test_candidates"] = validated_authors
            stage3_meta["matrix"] = matrix

            # Step 2 (Scoring, ALL surviving i including i == j): Count strict passes across
            # all validated tests so legitimate test authors are never penalized.
            if validated_authors:
                cross_scores: dict[str, int] = {c.candidate_id: 0 for c in surviving}
                for author_id in validated_authors:
                    for cid, entry in matrix[author_id].items():
                        if entry["strict_pass"]:
                            cross_scores[cid] += 1
                for cid, score in cross_scores.items():
                    cand_reports[cid]["stage3_cross_test_passes"] = score

                max_cross = max(cross_scores.values())
                surviving = [c for c in surviving if cross_scores[c.candidate_id] == max_cross]
                if len(surviving) == 1:
                    return _emit(surviving[0], "stage3_cross_test_winner", shared_cmds, stage3_meta)

    # --- Stage 4: Indent-Preserving Normalized Code-Diff Consensus & Minimal-Diff Tie-Breaker ---
    hash_counts = Counter(norm_hash_by_id[c.candidate_id] for c in surviving)
    for cand in surviving:
        cid = cand.candidate_id
        cand_reports[cid]["stage4_cluster_votes"] = hash_counts[norm_hash_by_id[cid]]
        others = [o for o in surviving if o.candidate_id != cid]
        if others:
            mean_sim = sum(
                compute_pairwise_similarity(
                    diff_parts_by_id[cid].code_files,
                    norm_code_by_id[cid],
                    diff_parts_by_id[o.candidate_id].code_files,
                    norm_code_by_id[o.candidate_id],
                )
                for o in others
            ) / len(others)
        else:
            mean_sim = 1.0
        cand_reports[cid]["stage4_mean_similarity"] = round(mean_sim, 6)

    def _stage4_rank_key(c: CandidatePatch) -> tuple[Any, ...]:
        rep = cand_reports[c.candidate_id]
        completed_ok = 1 if (c.batch_status in ("ok", "completed") or c.batch_exit_code == 0) else 0
        post_edit_ok = 1 if rep["post_edit_test_ok"] else 0
        return (
            -int(rep["stage4_cluster_votes"]),
            -post_edit_ok,
            -completed_ok,
            -round(float(rep["stage4_mean_similarity"]), 6),
            int(rep["code_changed_lines"]),
            c.candidate_id,
        )

    ranked_final = sorted(surviving, key=_stage4_rank_key)
    winner = ranked_final[0]
    top_votes = cand_reports[winner.candidate_id]["stage4_cluster_votes"]
    reason = "stage4_consensus_cluster" if top_votes > 1 else "stage4_similarity_and_minimal_diff"
    return _emit(winner, reason, shared_cmds, stage3_meta)


# ---------------------------------------------------------------------------
# End-to-end dataset selection orchestration
# ---------------------------------------------------------------------------


def select_patches(
    *,
    dataset_path: Path,
    out_patches_dir: Path,
    samples_dir: Path | None = None,
    runs_dir: Path | None = None,
    batch_dir: Path | None = None,
    candidate_sources: Sequence[CandidateSource] = (),
    report_out: Path | None = None,
    verify_docker: bool = True,
    keep_test_patch: bool = False,
    max_workers: int = 4,
    cmd_timeout: float = DEFAULT_CMD_TIMEOUT,
    platform: str = DEFAULT_PLATFORM,
    docker_arch: str = "x86_64",
    docker_cpus: float = DEFAULT_VERIFY_CPUS,
    docker_memory: str = DEFAULT_VERIFY_MEMORY,
    instance_ids: Sequence[str] | None = None,
    limit: int | None = None,
    docker_bin: str = "docker",
    verify_fn: VerifyFn | None = None,
) -> dict[str, Any]:
    """Run zero-leakage 4-stage patch selection across a SWE-bench dataset."""
    if samples_dir is None and not candidate_sources:
        raise ValueError("Provide --samples-dir or at least one --candidate-dir")

    items = load_selection_dataset(
        dataset_path,
        instance_ids=instance_ids,
        limit=limit,
        docker_arch=docker_arch,
    )

    out_patches_dir = out_patches_dir.resolve()
    out_patches_dir.mkdir(parents=True, exist_ok=True)
    report_path = (
        report_out.resolve()
        if report_out is not None
        else (out_patches_dir / "selection_report.json")
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)

    # Load batch results & aggregate source batch costs
    batch_results_single = _load_batch_results_map(batch_dir)
    source_batch_results: dict[str, dict[str, dict[str, Any]]] = {}
    source_batches_meta: list[dict[str, Any]] = []
    aggregated_cost_usd: float | None = None

    def _record_batch_meta(label: str, bdir: Path | None) -> None:
        nonlocal aggregated_cost_usd
        if bdir is None:
            return
        summary = _load_batch_summary(bdir)
        cost = summary.get("estimated_cost_usd")
        if isinstance(cost, (int, float)):
            aggregated_cost_usd = round((aggregated_cost_usd or 0.0) + float(cost), 6)
        source_batches_meta.append(
            {
                "label": label,
                "batch_dir": str(bdir),
                "batch_id": summary.get("batch_id"),
                "total_manifest_tasks": summary.get("total_manifest_tasks"),
                "estimated_cost_usd": cost,
                "wall_s": summary.get("wall_s"),
            }
        )

    if batch_dir is not None:
        _record_batch_meta("samples_batch", batch_dir)
    for src in candidate_sources:
        source_batch_results[src.label] = _load_batch_results_map(src.batch_dir)
        _record_batch_meta(src.label, src.batch_dir)

    registry = _ActiveContainerRegistry(docker_bin=docker_bin)
    is_main_thread = threading.current_thread() is threading.main_thread()
    prev_sigint = None
    prev_sigterm = None

    def _handle_signal(_signum: int, _frame: Any) -> None:
        registry.stop_event.set()
        registry.cleanup_all()

    if is_main_thread and verify_docker and verify_fn is None:
        prev_sigint = signal.signal(signal.SIGINT, _handle_signal)
        prev_sigterm = signal.signal(signal.SIGTERM, _handle_signal)

    effective_verify_fn: VerifyFn | None = verify_fn
    if verify_docker and effective_verify_fn is None:

        def _docker_verify(
            iid: str,
            img: str,
            code_patch: str,
            test_patch: str | None,
            cmds: Sequence[Sequence[str]],
            *,
            commands_are_fallback: bool = False,
        ) -> tuple[bool, bool, list[TestRunResult]]:
            return run_docker_verification(
                instance_id=iid,
                image=img,
                code_patch=code_patch,
                test_patch=test_patch,
                commands=cmds,
                commands_are_fallback=commands_are_fallback,
                cmd_timeout=cmd_timeout,
                platform=platform,
                docker_cpus=docker_cpus,
                docker_memory=docker_memory,
                docker_bin=docker_bin,
                registry=registry,
            )

        _docker_verify._accepts_fallback_flag = True  # type: ignore[attr-defined]
        effective_verify_fn = _docker_verify

    started = time.monotonic()
    instance_reports_by_id: dict[str, dict[str, Any]] = {}
    selected_non_empty = 0
    total_samples = 0

    def _process_one(item: SelectionDatasetItem) -> tuple[str, str, dict[str, Any]]:
        cands = collect_candidates_for_instance(
            item.instance_id,
            samples_dir=samples_dir,
            runs_dir=runs_dir,
            batch_results_single=batch_results_single,
            candidate_sources=candidate_sources,
            source_batch_results=source_batch_results,
        )
        patch_text, inst_rep = select_patch_for_instance(
            item,
            cands,
            verify_docker=verify_docker,
            keep_test_patch=keep_test_patch,
            verify_fn=effective_verify_fn,
        )
        return item.instance_id, patch_text, inst_rep

    try:
        worker_count = max(1, min(int(max_workers), len(items)))
        if worker_count == 1 or not verify_docker:
            results = [_process_one(it) for it in items]
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as ex:
                results = list(ex.map(_process_one, items))

        for iid, patch_text, inst_rep in results:
            (out_patches_dir / f"{iid}.patch").write_text(patch_text, encoding="utf-8")
            if patch_text.strip():
                selected_non_empty += 1
            total_samples += int(inst_rep.get("total_candidates") or 0)
            instance_reports_by_id[iid] = inst_rep
    finally:
        registry.cleanup_all()
        if is_main_thread:
            if prev_sigint is not None:
                signal.signal(signal.SIGINT, prev_sigint)
            if prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)

    elapsed_s = round(max(0.0, time.monotonic() - started), 3)

    unstopped_containers = 0
    if verify_docker and verify_fn is None:
        try:
            chk = subprocess.run(
                [docker_bin, "ps", "-q", "--filter", f"label={SELECT_MODE_LABEL}"],
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
            )
            if chk.returncode == 0:
                unstopped_containers = len(
                    [line for line in chk.stdout.splitlines() if line.strip()]
                )
        except (OSError, subprocess.SubprocessError):
            unstopped_containers = 0

    total_instances = len(items)
    samples_per_instance = round(total_samples / total_instances, 2) if total_instances > 0 else 0
    if float(samples_per_instance).is_integer():
        samples_per_instance = int(samples_per_instance)

    report: dict[str, Any] = {
        "schema_version": 1,
        "dataset_path": str(dataset_path.resolve()),
        "out_patches_dir": str(out_patches_dir),
        "report_path": str(report_path),
        "verify_docker": verify_docker,
        "keep_test_patch": keep_test_patch,
        "total_instances": total_instances,
        "total_samples": total_samples,
        "samples_per_instance": samples_per_instance,
        "selected_non_empty": selected_non_empty,
        "aggregated_cost_usd": aggregated_cost_usd,
        "source_batches": source_batches_meta,
        "verification_wall_s": elapsed_s,
        "unstopped_containers": unstopped_containers,
        "instances": [instance_reports_by_id[it.instance_id] for it in items],
    }
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report
