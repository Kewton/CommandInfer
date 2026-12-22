"""Quarantined patch inspection and safe application into a repository."""

from __future__ import annotations

import hashlib
import os
import re
import secrets
import shutil
import stat
import subprocess
import tempfile
import unicodedata
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from commandinfer.jobqueue.lock import (
    SECRET_ENV_KEYS,
    QueueLock,
    QueueLockError,
    require_queue_lock,
    sanitized_child_environment,
)
from commandinfer.jobqueue.store import JobRecord, SqliteQueueStore

MAX_PATCH_BYTES = 10 * 1024 * 1024
SYMLINK_FILE_MODE = "120000"
SAFE_FILE_MODES = frozenset({"100644", "100755"})

_BINARY_FILES_RE = re.compile(r"^Binary files .* differ$")
_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?:[ \t].*)?$")
_INDEX_HASH_RE = re.compile(r"^[0-9a-fA-F]+\.\.[0-9a-fA-F]+$")
_MODE_LINE_PREFIXES = (
    "new file mode ",
    "deleted file mode ",
    "old mode ",
    "new mode ",
)
_RENAME_PREFIXES = ("rename from ", "rename to ", "copy from ", "copy to ")
_RECONCILE_STEPS = (
    "Confirm the patch is present at the apply target and matches patch_sha256.",
    "Compare the applied change with the recorded job id and attempt number.",
    "If correct, record status='applied' (plus applied_at and applied_commit when a commit "
    "exists) in the queue database manually, then verify no drain re-used the job.",
    "If incorrect, investigate the target before any manual cleanup; do not re-apply "
    "automatically.",
)


class ApplyError(RuntimeError):
    """Base exception for apply failures."""


class PatchInspectionError(ApplyError):
    """Raised when patch bytes fail the safety inspection."""


class ApplyDeniedError(ApplyError):
    """Raised when the job state, flags or DB record forbid applying."""


class ApplyPreconditionError(ApplyError):
    """Raised when the repository or apply target precondition fails."""


class ApplyAfterWriteError(ApplyError):
    """Raised when the git apply succeeded but recording it in the DB failed."""

    def __init__(
        self,
        *,
        job_id: int,
        attempt_no: int,
        patch_sha256: str,
        target: str,
        applied_commit: str | None,
        reason: str,
    ) -> None:
        message = (
            f"git apply succeeded for job {job_id} attempt {attempt_no} "
            f"(patch_sha256={patch_sha256}, target={target}, "
            f"applied_commit={applied_commit}) but the queue database update failed: {reason}. "
            "Do not retry automatically. Reconcile manually: " + " ".join(_RECONCILE_STEPS)
        )
        super().__init__(message)
        self.job_id = job_id
        self.attempt_no = attempt_no
        self.patch_sha256 = patch_sha256
        self.target = target
        self.applied_commit = applied_commit
        self.reconcile_steps = _RECONCILE_STEPS


@dataclass(frozen=True)
class ArtifactBytes:
    """Bytes read once from a state-root-relative artifact path."""

    data: bytes
    sha256: str
    size: int


@dataclass(frozen=True)
class InspectedPatch:
    """Patch bytes that passed safety inspection, with their SHA-256 and paths."""

    data: bytes
    sha256: str
    size: int
    paths: tuple[str, ...]


@dataclass(frozen=True)
class AppliedTarget:
    """Where a prepared patch was applied and the commit created, if any."""

    target_mode: str
    target: str
    applied_commit: str | None


@dataclass(frozen=True)
class ApplyResult:
    """Successful apply result with the updated job row."""

    job_id: int
    attempt_no: int
    patch_sha256: str
    target_mode: str
    target: str
    applied_commit: str | None
    job: JobRecord


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _reject_relative_ref(relative_ref: Any) -> tuple[str, ...]:
    if not isinstance(relative_ref, str) or not relative_ref:
        raise PatchInspectionError("artifact reference must be a non-empty relative path")
    if "\x00" in relative_ref or relative_ref.startswith("/") or "\\" in relative_ref:
        raise PatchInspectionError("artifact reference must be a safe relative path")
    if relative_ref.startswith("~") or re.match(r"^[A-Za-z]:", relative_ref):
        raise PatchInspectionError("artifact reference must be relative to the state root")
    parts = tuple(relative_ref.split("/"))
    for part in parts:
        if part in ("", ".", ".."):
            raise PatchInspectionError("artifact reference must not contain . or .. segments")
    return parts


def read_artifact_bytes(
    state_root: str | Path,
    relative_ref: str,
    *,
    max_bytes: int = MAX_PATCH_BYTES,
) -> ArtifactBytes:
    """Read a state-root-relative artifact once without following any symlink."""
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise PatchInspectionError("max_bytes must be a positive integer")
    parts = _reject_relative_ref(relative_ref)
    root = Path(state_root)
    root_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    try:
        root_fd = os.open(root, root_flags)
    except OSError as exc:
        raise PatchInspectionError(f"cannot open state root safely: {exc.strerror}") from None
    current_fd = root_fd
    opened: list[int] = [root_fd]
    try:
        for part in parts[:-1]:
            dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
            try:
                next_fd = os.open(part, dir_flags, dir_fd=current_fd)
            except OSError as exc:
                raise PatchInspectionError(
                    f"artifact path component {part!r} is not a safe directory: {exc.strerror}"
                ) from None
            opened.append(next_fd)
            current_fd = next_fd
        final = parts[-1]
        try:
            info = os.stat(final, dir_fd=current_fd, follow_symlinks=False)
        except OSError as exc:
            raise PatchInspectionError(f"cannot inspect artifact: {exc.strerror}") from None
        if not stat.S_ISREG(info.st_mode):
            raise PatchInspectionError("artifact must be a regular file (no links, FIFOs, devices)")
        if info.st_size > max_bytes:
            raise PatchInspectionError(f"artifact exceeds {max_bytes} bytes")
        file_flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
        try:
            file_fd = os.open(final, file_flags, dir_fd=current_fd)
        except OSError as exc:
            raise PatchInspectionError(f"cannot open artifact safely: {exc.strerror}") from None
        opened.append(file_fd)
        final_info = os.fstat(file_fd)
        if not stat.S_ISREG(final_info.st_mode):
            raise PatchInspectionError("artifact must be a regular file")
        if final_info.st_size > max_bytes:
            raise PatchInspectionError(f"artifact exceeds {max_bytes} bytes")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(file_fd, min(65536, max_bytes + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            if total > max_bytes:
                raise PatchInspectionError(f"artifact exceeds {max_bytes} bytes")
        data = b"".join(chunks)
    finally:
        for fd in reversed(opened):
            if fd != root_fd:
                try:
                    os.close(fd)
                except OSError:
                    pass
        try:
            os.close(root_fd)
        except OSError:
            pass
    return ArtifactBytes(data=data, sha256=_sha256_bytes(data), size=len(data))


def _c_unquote(text: str, index: int) -> tuple[str, int]:
    if index >= len(text) or text[index] != '"':
        raise PatchInspectionError("expected a quoted git path")
    out = bytearray()
    i = index + 1
    length = len(text)
    simple = {
        "a": 0x07,
        "b": 0x08,
        "f": 0x0C,
        "n": 0x0A,
        "r": 0x0D,
        "t": 0x09,
        "v": 0x0B,
        "\\": 0x5C,
        '"': 0x22,
    }
    while i < length:
        ch = text[i]
        if ch == '"':
            return bytes(out).decode("utf-8", errors="surrogateescape"), i + 1
        if ch == "\\":
            i += 1
            if i >= length:
                raise PatchInspectionError("unterminated escaped git path")
            escape = text[i]
            if escape in simple:
                out.append(simple[escape])
                i += 1
                continue
            if escape in "01234567":
                digits = escape
                i += 1
                count = 1
                while i < length and count < 3 and text[i] in "01234567":
                    digits += text[i]
                    i += 1
                    count += 1
                value = int(digits, 8)
                if value > 0xFF:
                    raise PatchInspectionError("octal escape out of range in git path")
                out.append(value)
                continue
            raise PatchInspectionError("invalid escape in quoted git path")
        out.extend(ch.encode("utf-8"))
        i += 1
    raise PatchInspectionError("unterminated quoted git path")


def _validate_patch_path(path: str) -> str:
    if not isinstance(path, str) or not path:
        raise PatchInspectionError("patch path is empty")
    if "\x00" in path or "\\" in path:
        raise PatchInspectionError("patch path contains a forbidden character")
    if any(
        ord(ch) < 0x20
        or ord(ch) == 0x7F
        or 0xD800 <= ord(ch) <= 0xDFFF
        or unicodedata.category(ch) in ("Cc", "Cs", "Zl", "Zp")
        for ch in path
    ):
        raise PatchInspectionError("patch path contains a control character or line separator")
    if path.startswith("/") or re.match(r"^[A-Za-z]:", path):
        raise PatchInspectionError("patch path must not be absolute")
    for part in path.split("/"):
        if part in ("", ".", ".."):
            raise PatchInspectionError("patch path must not contain ., .. or empty segments")
        if part.casefold() == ".git":
            raise PatchInspectionError("patch path must not touch the .git directory")
    return path


def _strip_prefix(path: str, prefix: str) -> str:
    if path.startswith(f"{prefix}/"):
        return path[len(prefix) + 1 :]
    return path


def _parse_header_token(text: str, *, preferred_prefix: str | None = None) -> str:
    stripped = text.strip()
    if not stripped:
        raise PatchInspectionError("missing path in diff header")
    if stripped.startswith('"'):
        raw, end = _c_unquote(stripped, 0)
        trailing = stripped[end:]
        if trailing and not trailing.startswith("\t"):
            raise PatchInspectionError("unexpected trailing data in quoted diff path")
    else:
        raw = stripped.split("\t", 1)[0].strip()
    if raw == "/dev/null":
        return raw
    if preferred_prefix is not None:
        raw = _strip_prefix(raw, preferred_prefix)
    return _validate_patch_path(raw)


def _find_diff_git_separator(rest: str) -> int | None:
    position = 0
    while True:
        position = rest.find(" ", position)
        if position == -1:
            return None
        remainder = rest[position + 1 :]
        if remainder.startswith("b/") or remainder.startswith('"b/'):
            return position
        position += 1


def _parse_diff_git_line(line: str) -> tuple[str, str]:
    rest = line[len("diff --git ") :].lstrip()
    if not rest:
        raise PatchInspectionError("diff --git line has no paths")
    if rest.startswith('"'):
        old_raw, pos = _c_unquote(rest, 0)
        remainder = rest[pos:].lstrip()
        if not remainder:
            raise PatchInspectionError("diff --git line has one path only")
        if remainder.startswith('"'):
            new_raw, end = _c_unquote(remainder, 0)
            if remainder[end:].strip():
                raise PatchInspectionError("unexpected trailing data in diff --git line")
        else:
            new_raw = remainder.strip()
    else:
        separator = _find_diff_git_separator(rest)
        if separator is None:
            pieces = rest.split(" ", 1)
            if len(pieces) != 2:
                raise PatchInspectionError("diff --git line has one path only")
            old_raw, remainder = pieces[0], pieces[1].lstrip()
        else:
            old_raw = rest[:separator]
            remainder = rest[separator + 1 :].lstrip()
        if remainder.startswith('"'):
            new_raw, end = _c_unquote(remainder, 0)
            if remainder[end:].strip():
                raise PatchInspectionError("unexpected trailing data in diff --git line")
        else:
            new_raw = remainder.strip()
    if not old_raw.startswith("a/") or not new_raw.startswith("b/"):
        raise PatchInspectionError("diff --git paths must use a/ and b/ prefixes")
    old_path = _validate_patch_path(old_raw[2:])
    new_path = _validate_patch_path(new_raw[2:])
    return old_path, new_path


def _parse_quoted_or_raw(value: str) -> str:
    stripped = value.strip()
    if stripped.startswith('"'):
        decoded, end = _c_unquote(stripped, 0)
        if stripped[end:].strip():
            raise PatchInspectionError("unexpected trailing data in quoted diff path")
        return decoded
    return stripped


def inspect_patch_bytes(data: bytes, *, max_bytes: int = MAX_PATCH_BYTES) -> InspectedPatch:
    """Inspect diff bytes for binary content, dangerous paths and symlink modes."""
    if isinstance(data, (bytearray, memoryview)):
        data = bytes(data)
    if not isinstance(data, bytes):
        raise PatchInspectionError("patch data must be bytes")
    if len(data) > max_bytes:
        raise PatchInspectionError(f"patch exceeds {max_bytes} bytes")
    if not data.strip():
        raise PatchInspectionError("empty diff is rejected")
    if b"\x00" in data:
        raise PatchInspectionError("patch contains a NUL byte")
    text = data.decode("utf-8", errors="surrogateescape")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    paths: list[str] = []
    saw_file_header = False
    saw_change = False
    old_left = 0
    new_left = 0

    def record(path: str) -> None:
        if path != "/dev/null":
            paths.append(path)

    for raw_line in lines:
        line = raw_line[:-1] if raw_line.endswith("\r") else raw_line
        if old_left > 0 or new_left > 0:
            if line.startswith("+"):
                new_left -= 1
                if new_left < 0:
                    raise PatchInspectionError("hunk line count mismatch")
                continue
            if line.startswith("-"):
                old_left -= 1
                if old_left < 0:
                    raise PatchInspectionError("hunk line count mismatch")
                continue
            if line.startswith("\\"):
                continue
            if line == "" or line.startswith(" "):
                old_left -= 1
                new_left -= 1
                if old_left < 0 or new_left < 0:
                    raise PatchInspectionError("hunk line count mismatch")
                continue
            raise PatchInspectionError("invalid hunk body line")
        if line.startswith("\\"):
            continue
        if line.startswith("@@"):
            match = _HUNK_HEADER_RE.match(line)
            if match is None:
                raise PatchInspectionError("invalid hunk header")
            old_left = int(match.group(2)) if match.group(2) is not None else 1
            new_left = int(match.group(4)) if match.group(4) is not None else 1
            saw_change = True
            saw_file_header = True
            continue
        if line.startswith("GIT binary patch"):
            raise PatchInspectionError("binary patches are rejected")
        if _BINARY_FILES_RE.match(line):
            raise PatchInspectionError("binary file diffs are rejected")
        if line.startswith(("diff --cc ", "diff --combined ")):
            raise PatchInspectionError("combined diffs are rejected")
        if line.startswith("diff --git "):
            saw_file_header = True
            old_path, new_path = _parse_diff_git_line(line)
            record(old_path)
            record(new_path)
            continue
        if line.startswith("--- "):
            saw_file_header = True
            record(_parse_header_token(line[4:], preferred_prefix="a"))
            continue
        if line.startswith("+++ "):
            saw_file_header = True
            record(_parse_header_token(line[4:], preferred_prefix="b"))
            continue
        matched_rename = False
        for prefix in _RENAME_PREFIXES:
            if line.startswith(prefix):
                saw_file_header = True
                raw_value = _parse_quoted_or_raw(line[len(prefix) :])
                record(_validate_patch_path(raw_value))
                saw_change = True
                matched_rename = True
                break
        if matched_rename:
            continue
        matched_mode = False
        for prefix in _MODE_LINE_PREFIXES:
            if line.startswith(prefix):
                mode_tokens = line[len(prefix) :].strip().split()
                if len(mode_tokens) != 1 or mode_tokens[0] not in SAFE_FILE_MODES:
                    mode = mode_tokens[0] if mode_tokens else ""
                    raise PatchInspectionError(f"unsafe file mode {mode!r} is rejected")
                saw_change = True
                matched_mode = True
                break
        if matched_mode:
            continue
        if line.startswith("index "):
            tokens = line.split()
            if len(tokens) not in (2, 3) or tokens[0] != "index":
                raise PatchInspectionError("invalid index line")
            if not _INDEX_HASH_RE.match(tokens[1]):
                raise PatchInspectionError("invalid index hash pair")
            if len(tokens) == 3 and tokens[2] not in SAFE_FILE_MODES:
                raise PatchInspectionError(f"unsafe file mode {tokens[2]!r} is rejected")
            saw_file_header = True
            continue
        if line.startswith(("+", "-")):
            raise PatchInspectionError("unexpected hunk line outside a hunk")
    if old_left != 0 or new_left != 0:
        raise PatchInspectionError("hunk line count mismatch")
    if not saw_file_header or not saw_change:
        raise PatchInspectionError("empty diff is rejected")
    digest = _sha256_bytes(data)
    return InspectedPatch(
        data=data,
        sha256=digest,
        size=len(data),
        paths=tuple(paths),
    )


def git_environment(base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a git child environment without secrets or GIT_* overrides."""
    return sanitized_child_environment(base_env)


def _run_git(
    args: list[str],
    *,
    cwd: Path,
    input_bytes: bytes | None = None,
    env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[bytes]:
    try:
        return subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            input=input_bytes,
            capture_output=True,
            env=git_environment(env),
            shell=False,
            check=False,
            timeout=120.0,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ApplyError(f"failed to run git {args[0]}: {exc}") from exc


def _stderr_text(result: subprocess.CompletedProcess[bytes]) -> str:
    return result.stderr.decode("utf-8", errors="replace").strip()


def _stdout_text(result: subprocess.CompletedProcess[bytes]) -> str:
    return result.stdout.decode("utf-8", errors="replace").strip()


def _cleanup_worktree(
    repo_path: Path,
    worktree_path: Path,
    branch: str | None,
    *,
    temp_root: Path | None = None,
) -> None:
    removed = False
    try:
        result = _run_git(["worktree", "remove", "--force", str(worktree_path)], cwd=repo_path)
        removed = result.returncode == 0
    except Exception:
        removed = False
    if not removed and worktree_path.exists():
        shutil.rmtree(worktree_path, ignore_errors=True)
        try:
            _run_git(["worktree", "prune"], cwd=repo_path)
        except Exception:
            pass
    if branch is not None:
        try:
            _run_git(["branch", "-D", branch], cwd=repo_path)
        except Exception:
            pass
    if temp_root is not None:
        shutil.rmtree(temp_root, ignore_errors=True)


def _branch_exists(repo_path: Path, branch: str) -> bool:
    result = _run_git(["show-ref", "--verify", "--quiet", f"refs/heads/{branch}"], cwd=repo_path)
    return result.returncode == 0


def _validate_branch_name(repo_path: Path, branch: str) -> None:
    if not isinstance(branch, str) or not branch.strip():
        raise ApplyPreconditionError("branch name must be non-empty")
    if branch != branch.strip() or branch.startswith("-"):
        raise ApplyPreconditionError(f"invalid branch name {branch!r}")
    validity = _run_git(["check-ref-format", "--branch", branch], cwd=repo_path)
    if validity.returncode != 0:
        raise ApplyPreconditionError(f"invalid branch name {branch!r}")
    if _branch_exists(repo_path, branch):
        raise ApplyPreconditionError(f"branch {branch!r} already exists")


def _check_author_config(repo_path: Path) -> None:
    for key in ("user.name", "user.email"):
        result = _run_git(["config", "--get", key], cwd=repo_path)
        if result.returncode != 0 or not _stdout_text(result):
            raise ApplyPreconditionError(
                f"git {key} is not configured; refusing to apply before author identity exists"
            )


def _resolve_commit(repo_path: Path, ref: str) -> str:
    if not isinstance(ref, str) or not ref.strip():
        raise ApplyPreconditionError("base_sha is missing")
    result = _run_git(["rev-parse", "--verify", f"{ref}^{{commit}}"], cwd=repo_path)
    if result.returncode != 0:
        raise ApplyPreconditionError(f"base_sha {ref!r} is not a commit in the repository")
    value = _stdout_text(result)
    if not value:
        raise ApplyPreconditionError(f"base_sha {ref!r} could not be resolved")
    return value


def _require_git_repo(repo_path: Path) -> None:
    if not repo_path.is_dir():
        raise ApplyPreconditionError(f"repository path {repo_path} is not a directory")
    result = _run_git(["rev-parse", "--is-inside-work-tree"], cwd=repo_path)
    if result.returncode != 0 or _stdout_text(result) != "true":
        raise ApplyPreconditionError(f"{repo_path} is not a git working tree")


def _git_apply_bytes(
    target_dir: Path, data: bytes, *, cleanup: Callable[[], None] | None = None
) -> None:
    try:
        check = _run_git(["apply", "--check", "-"], cwd=target_dir, input_bytes=data)
    except BaseException:
        if cleanup is not None:
            cleanup()
        raise
    if check.returncode != 0:
        if cleanup is not None:
            cleanup()
        raise ApplyError(f"git apply --check rejected the patch: {_stderr_text(check)}")
    try:
        applied = _run_git(["apply", "-"], cwd=target_dir, input_bytes=data)
    except BaseException:
        if cleanup is not None:
            cleanup()
        raise
    if applied.returncode != 0:
        if cleanup is not None:
            cleanup()
        raise ApplyError(f"git apply failed: {_stderr_text(applied)}")


def _target_selection_count(
    create_branch: str | None, worktree: str | Path | None, in_place: bool
) -> int:
    return sum(
        (
            1 if create_branch is not None else 0,
            1 if worktree is not None else 0,
            1 if in_place else 0,
        )
    )


def apply_prepared_patch(
    inspected: InspectedPatch,
    *,
    repo_path: str | Path,
    base_sha: str,
    create_branch: str | None = None,
    worktree: str | Path | None = None,
    in_place: bool = False,
    workspace_dir: str | Path | None = None,
    job_id: int | None = None,
    attempt_no: int | None = None,
) -> AppliedTarget:
    """Apply already-inspected bytes to a fixed base revision; never reopens files."""
    if not isinstance(inspected, InspectedPatch):
        raise PatchInspectionError("inspected patch is required")
    recomputed = inspect_patch_bytes(inspected.data, max_bytes=MAX_PATCH_BYTES)
    if recomputed.sha256 != inspected.sha256:
        raise PatchInspectionError("inspected patch hash does not match its bytes")
    if not isinstance(in_place, bool):
        raise ApplyPreconditionError("in_place must be a boolean")
    if _target_selection_count(create_branch, worktree, in_place) != 1:
        raise ApplyPreconditionError(
            "exactly one of --create-branch, --worktree or --in-place is required"
        )
    repo = Path(repo_path).expanduser()
    if not repo.is_absolute():
        repo = Path(os.path.abspath(repo))
    _require_git_repo(repo)
    base_commit = _resolve_commit(repo, base_sha)
    data = recomputed.data

    if in_place:
        head = _resolve_commit(repo, "HEAD")
        if head != base_commit:
            raise ApplyPreconditionError("--in-place requires HEAD to equal base_sha")
        status = _run_git(["status", "--porcelain", "--untracked-files=all"], cwd=repo)
        if status.returncode != 0:
            raise ApplyError(f"git status failed: {_stderr_text(status)}")
        if status.stdout.strip():
            raise ApplyPreconditionError("--in-place requires an unchanged working tree")
        _git_apply_bytes(repo, data)
        return AppliedTarget(target_mode="in_place", target=str(repo), applied_commit=None)

    if worktree is not None:
        target_path = Path(worktree).expanduser()
        if not target_path.is_absolute():
            target_path = Path(os.path.abspath(target_path))
        if os.path.lexists(target_path):
            raise ApplyPreconditionError(f"worktree target {target_path} already exists")
        if not target_path.parent.is_dir():
            raise ApplyPreconditionError(
                f"worktree target parent {target_path.parent} is not a directory"
            )

        def cleanup_target() -> None:
            _cleanup_worktree(repo, target_path, None)

        try:
            added = _run_git(
                ["worktree", "add", "--detach", str(target_path), base_commit], cwd=repo
            )
        except BaseException:
            cleanup_target()
            raise
        if added.returncode != 0:
            cleanup_target()
            raise ApplyPreconditionError(f"git worktree add failed: {_stderr_text(added)}")
        try:
            _git_apply_bytes(target_path, data, cleanup=cleanup_target)
        except BaseException:
            cleanup_target()
            raise
        return AppliedTarget(target_mode="worktree", target=str(target_path), applied_commit=None)

    assert create_branch is not None
    branch = create_branch.strip()
    _validate_branch_name(repo, create_branch)
    _check_author_config(repo)
    temp_root: Path | None = None
    if workspace_dir is not None:
        workspace = Path(workspace_dir).expanduser()
        workspace.mkdir(parents=True, mode=0o700, exist_ok=True)
        temp_dir = workspace / f"apply-{job_id}-{attempt_no}-{secrets.token_hex(4)}"
    else:
        temp_root = Path(tempfile.mkdtemp(prefix="commandinfer-apply-"))
        temp_dir = temp_root / "worktree"

    def cleanup_branch() -> None:
        _cleanup_worktree(repo, temp_dir, branch, temp_root=temp_root)

    try:
        added = _run_git(["worktree", "add", "-b", branch, str(temp_dir), base_commit], cwd=repo)
        if added.returncode != 0:
            raise ApplyPreconditionError(f"git worktree add failed: {_stderr_text(added)}")
        _git_apply_bytes(temp_dir, data, cleanup=cleanup_branch)
        staged = _run_git(["add", "-A"], cwd=temp_dir)
        if staged.returncode != 0:
            raise ApplyError(f"git add failed: {_stderr_text(staged)}")
        message = (
            f"Apply quarantined patch for job {job_id} attempt {attempt_no}"
            if job_id is not None
            else "Apply quarantined patch"
        )
        committed = _run_git(["commit", "--no-verify", "-m", message], cwd=temp_dir)
        if committed.returncode != 0:
            raise ApplyError(f"git commit failed: {_stderr_text(committed)}")
        head_result = _run_git(["rev-parse", "HEAD"], cwd=temp_dir)
        if head_result.returncode != 0:
            raise ApplyError(f"git rev-parse failed: {_stderr_text(head_result)}")
        commit_sha = _stdout_text(head_result)
        if not commit_sha:
            raise ApplyError("git commit produced no commit sha")
        removed = _run_git(["worktree", "remove", "--force", str(temp_dir)], cwd=repo)
        if removed.returncode != 0:
            raise ApplyError(
                f"git worktree remove failed after commit {commit_sha}: {_stderr_text(removed)}"
            )
    except BaseException:
        cleanup_branch()
        raise
    if temp_root is not None:
        shutil.rmtree(temp_root, ignore_errors=True)
    return AppliedTarget(
        target_mode="branch",
        target=f"branch:{branch}",
        applied_commit=commit_sha,
    )


def apply_job(
    store: SqliteQueueStore,
    lock: QueueLock,
    job_id: int,
    *,
    accept_unverified: bool = False,
    force: bool = False,
    create_branch: str | None = None,
    worktree: str | Path | None = None,
    in_place: bool = False,
    now: str | None = None,
) -> ApplyResult:
    """Re-verify a job's recorded patch and apply it under the drain lock."""
    if not isinstance(lock, QueueLock) or not lock.is_held:
        raise QueueLockError("apply requires the queue drain lock")
    require_queue_lock(store, lock)
    if not isinstance(accept_unverified, bool) or not isinstance(force, bool):
        raise ApplyDeniedError("accept_unverified and force must be booleans")
    if _target_selection_count(create_branch, worktree, in_place) != 1:
        raise ApplyPreconditionError(
            "exactly one of --create-branch, --worktree or --in-place is required"
        )
    if create_branch is not None and (
        not isinstance(create_branch, str) or not create_branch.strip()
    ):
        raise ApplyPreconditionError("branch name must be non-empty")
    if worktree is not None and (
        not isinstance(worktree, (str, Path)) or not str(worktree).strip()
    ):
        raise ApplyPreconditionError("worktree path must be non-empty")

    git_completed = False
    attempt_no = 0
    patch_sha: str | None = None
    target_desc = ""
    applied_commit: str | None = None
    target_mode = ""
    try:
        with store.write_transaction():
            job = store.get_job(job_id)
            if job.status == "applied":
                raise ApplyDeniedError(f"job {job_id} is already applied")
            if job.status == "verified_ready":
                pass
            elif job.status == "review_ready":
                if not accept_unverified:
                    raise ApplyDeniedError("review_ready requires --accept-unverified")
            elif job.status == "failed":
                if not force:
                    raise ApplyDeniedError("failed requires --force")
            else:
                raise ApplyDeniedError(f"job status {job.status!r} cannot be applied")
            if job.target_mode != "repo":
                raise ApplyDeniedError("only repo target_mode can be applied")
            if not job.repo_path or not job.base_sha:
                raise ApplyDeniedError("job is missing repo_path or base_sha")
            if job.patch_bytes is None or job.patch_bytes <= 0:
                raise ApplyDeniedError("empty patch is rejected even with --force")
            if not job.patch_sha256 or not job.patch_path:
                raise ApplyDeniedError("job has no recorded patch bytes or patch path")
            attempt_no = job.attempt_count
            try:
                attempt = store.get_attempt(job.id, attempt_no)
            except Exception as exc:
                raise ApplyDeniedError("adopted attempt record is missing") from exc
            if attempt.status == "running":
                raise ApplyDeniedError("adopted attempt is still running")
            if job.status == "verified_ready" and attempt.status != "succeeded":
                raise ApplyDeniedError("verified_ready attempt is not succeeded")
            if attempt.patch_safety_passed != 1:
                raise ApplyDeniedError("adopted attempt did not pass patch safety inspection")
            if (
                attempt.patch_sha256 != job.patch_sha256
                or attempt.patch_bytes != job.patch_bytes
                or attempt.patch_path != job.patch_path
            ):
                raise ApplyDeniedError("adopted attempt patch record does not match the job")
            if job.status == "verified_ready" and (
                attempt.verify_executed != 1
                or attempt.verify_passed != 1
                or attempt.verify_exit_code != 0
            ):
                raise ApplyDeniedError("verified_ready attempt has no matching passed verify")
            patch_sha = job.patch_sha256
            artifact = read_artifact_bytes(lock.paths.state_root, job.patch_path)
            if artifact.sha256 != job.patch_sha256 or artifact.size != job.patch_bytes:
                raise ApplyDeniedError(
                    "patch bytes do not match the recorded patch_sha256 and patch_bytes"
                )
            inspected = inspect_patch_bytes(artifact.data)
            if inspected.sha256 != job.patch_sha256:
                raise ApplyDeniedError("inspected patch hash does not match the job record")
            applied = apply_prepared_patch(
                inspected,
                repo_path=job.repo_path,
                base_sha=job.base_sha,
                create_branch=create_branch,
                worktree=worktree,
                in_place=in_place,
                workspace_dir=lock.paths.workspaces_dir,
                job_id=job.id,
                attempt_no=attempt_no,
            )
            applied_commit = applied.applied_commit
            target_mode = applied.target_mode
            target_desc = applied.target
            git_completed = True
            updated = store.mark_applied(
                job.id,
                expected_attempt_no=attempt_no,
                expected_patch_sha256=patch_sha,
                applied_commit=applied_commit,
                now=now,
            )
        return ApplyResult(
            job_id=job_id,
            attempt_no=attempt_no,
            patch_sha256=patch_sha or "",
            target_mode=target_mode,
            target=target_desc,
            applied_commit=applied_commit,
            job=updated,
        )
    except ApplyAfterWriteError:
        raise
    except BaseException as exc:
        if git_completed and patch_sha is not None:
            raise ApplyAfterWriteError(
                job_id=job_id,
                attempt_no=attempt_no,
                patch_sha256=patch_sha,
                target=target_desc,
                applied_commit=applied_commit,
                reason=str(exc) or type(exc).__name__,
            ) from exc
        raise


__all__ = [
    "MAX_PATCH_BYTES",
    "SAFE_FILE_MODES",
    "SECRET_ENV_KEYS",
    "SYMLINK_FILE_MODE",
    "AppliedTarget",
    "ApplyAfterWriteError",
    "ApplyDeniedError",
    "ApplyError",
    "ApplyPreconditionError",
    "ApplyResult",
    "ArtifactBytes",
    "InspectedPatch",
    "PatchInspectionError",
    "apply_job",
    "apply_prepared_patch",
    "git_environment",
    "inspect_patch_bytes",
    "read_artifact_bytes",
]
