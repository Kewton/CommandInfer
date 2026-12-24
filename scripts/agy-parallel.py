#!/usr/bin/env python3
"""Experimental: ask several read-only questions with parallel ``agy -p`` runs.

Rules for who may run this and when: docs/dev/team-harness.md, section 4.

Ported from CommandKev's ``scripts/agy-parallel.py``, itself ported from
CommandAgent's (same author). Keep the copies' behavior in step: a fix to the
integrity checks in one belongs in the others.

Each brief gets its own throwaway copy of this repository at one commit. The
copy is built with ``git archive`` and unpacked with ``tarfile`` (``filter=
"data"``), so it holds tracked files only and no ``.git`` directory: it shares
no refs, hooks or configuration with the source. Right before and right after
the run, the copy is recorded entry by entry (path, type, mode, size and
SHA-256, or a symlink target) through directory descriptors, without following
links. Nothing inside the copy is executed and no ``git`` reads it. A copy that
differs from the record is ``modified_files`` and is kept; an unchanged one is
removed. This is not a sandbox: it does not stop ``agy`` from reading or writing
paths outside its copy.

A soft denial is its own status: headless ``agy`` exits 0 when it could not ask
for a tool permission, so a non-empty ``denied_actions`` array or the
documented denial notice on stderr is ``denied``, never ``ok``. ``ok`` also
requires the agent's own ``SUCCESS`` status and a ``DONE:`` closing line.

Exit codes: 0 every brief answered; 1 at least one did not; 2 usage (nothing
started); 33 refused for a scheduled run (nothing started); 130 interrupted.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JOBS = 2
MAX_JOBS = 4
DEFAULT_TIMEOUT_SECONDS = 900
MAX_BRIEF_CHARS = 10_000
GRACE_SECONDS = 5.0
POLL_SECONDS = 0.1
SUCCESS_STATUS = "SUCCESS"
# Headless mode soft-denies a tool it cannot ask about, then continues and
# exits 0. The notice it prints on stderr was observed in CommandAgent's
# approved runs and is described in
# https://antigravity.google/docs/cli/headless/#permissions-in-headless-mode
DENIAL_NOTICE = "auto-denied"
ENV_ALLOWED = (
    "HOME",
    "PATH",
    "USER",
    "LOGNAME",
    "SHELL",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TMPDIR",
    "TERM",
)
SUFFIX = (
    "\n\nRules for this request: do not run any shell or terminal command, and "
    "do not create, edit or delete any file. Answer by reading files only. "
    "End your answer with one line that starts with `DONE:`."
)
# The signal handler and the start of a child are serialized, so a child that
# starts after the handler has set the event cannot slip in. Reentrant, because
# a second signal may interrupt the handler itself.
START_LOCK = threading.RLock()


class UsageError(Exception):
    pass


def child_env() -> dict[str, str]:
    env = {name: os.environ[name] for name in ENV_ALLOWED if name in os.environ}
    # CommandMate refuses requests to agy from a run marked this way, so agy cannot ask itself again.
    env["CM_RUN_ORIGIN"] = "schedule"
    return env


def git_env(home: Path) -> dict[str, str]:
    """A minimal environment for git.

    A fresh environment drops every inherited ``GIT_*`` variable (``GIT_DIR``,
    ``GIT_WORK_TREE``, ``GIT_INDEX_FILE`` and the rest redirect the repository
    git reads; https://git-scm.com/docs/git#_environment_variables), and an
    empty ``HOME`` drops the user's own settings.
    """
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(home),
        "GIT_CONFIG_NOSYSTEM": "1",
    }


def git(cwd: Path, home: Path, *args: str) -> bytes:
    done = subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True,
        env=git_env(home),
        check=False,
    )
    if done.returncode != 0:
        detail = done.stderr.decode("utf-8", "replace").strip()
        raise UsageError(f"git {' '.join(args)} failed: {detail}")
    return done.stdout


def read_brief(path: Path) -> str:
    try:
        text = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError) as error:
        raise UsageError(f"cannot read the brief {path}: {error}") from error
    if not text or text.startswith("-"):
        raise UsageError(f"the brief {path} is empty or starts with '-'")
    if len(text) + len(SUFFIX) > MAX_BRIEF_CHARS:
        raise UsageError(
            f"the brief {path} is longer than {MAX_BRIEF_CHARS - len(SUFFIX)} characters"
        )
    return text + SUFFIX


def tracked_has_dotenv(repo: Path, home: Path, sha: str) -> bool:
    """True when the tree tracks a file named ``.env`` anywhere.

    ``-z`` prints the path verbatim and NUL-terminates it, so a path that would
    otherwise be quoted (a control character, a non-ASCII byte) is still read
    as one raw name (https://git-scm.com/docs/git-ls-tree#_output_format).
    """
    raw = git(repo, home, "ls-tree", "-r", "-z", "--name-only", sha)
    return any(path and path.rsplit(b"/", 1)[-1] == b".env" for path in raw.split(b"\x00"))


def signal_group(pgid: int, number: int) -> bool:
    """Signal a process group; False when it is gone."""
    if pgid <= 1 or pgid == os.getpgrp():
        raise ValueError(f"refusing to signal process group {pgid}")
    try:
        os.killpg(pgid, number)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def end_group(process: subprocess.Popen) -> bool:
    """End what is left of the child's group; True once it is seen gone."""
    for number in (signal.SIGTERM, signal.SIGKILL):
        if not signal_group(process.pid, number):
            return True
        deadline = time.monotonic() + GRACE_SECONDS
        while time.monotonic() < deadline:
            process.poll()
            if not signal_group(process.pid, 0):
                return True
            time.sleep(POLL_SECONDS)
    return False


def snapshot(directory: int) -> dict[str, tuple]:
    """Record every entry under an open directory, following nothing."""
    entries: dict[str, tuple] = {}
    walk(directory, "", entries)
    return entries


def walk(directory: int, prefix: str, entries: dict[str, tuple]) -> None:
    with os.scandir(directory) as listing:
        names = sorted(entry.name for entry in listing)
    for name in names:
        path = f"{prefix}/{name}" if prefix else name
        info = os.stat(name, dir_fd=directory, follow_symlinks=False)
        mode = stat.S_IMODE(info.st_mode)
        if stat.S_ISLNK(info.st_mode):
            entries[path] = ("link", mode, os.readlink(name, dir_fd=directory))
        elif stat.S_ISDIR(info.st_mode):
            child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            try:
                child_info = os.fstat(child)
                if not stat.S_ISDIR(child_info.st_mode):
                    entries[path] = ("other", mode, stat.S_IFMT(child_info.st_mode))
                    continue
                entries[path] = ("dir", stat.S_IMODE(child_info.st_mode), None)
                walk(child, path, entries)
            finally:
                os.close(child)
        elif stat.S_ISREG(info.st_mode):
            if info.st_nlink != 1:
                # A file with another link may be an inode outside the copy;
                # record the link count and never open or read its content.
                entries[path] = ("linked", mode, info.st_nlink)
                continue
            handle = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory)
            try:
                file_info = os.fstat(handle)
                if not stat.S_ISREG(file_info.st_mode):
                    entries[path] = ("other", mode, stat.S_IFMT(file_info.st_mode))
                    continue
                if file_info.st_nlink != 1:
                    entries[path] = ("linked", mode, file_info.st_nlink)
                    continue
                digest = hashlib.sha256()
                while True:
                    chunk = os.read(handle, 1 << 20)
                    if not chunk:
                        break
                    digest.update(chunk)
                entries[path] = (
                    "file",
                    stat.S_IMODE(file_info.st_mode),
                    (file_info.st_size, digest.hexdigest()),
                )
            finally:
                os.close(handle)
        else:
            entries[path] = ("other", mode, stat.S_IFMT(info.st_mode))


def snapshot_at(root: int, name: str) -> dict[str, tuple]:
    child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root)
    try:
        if not stat.S_ISDIR(os.fstat(child).st_mode):
            raise OSError(f"{name} is no longer a directory")
        return snapshot(child)
    finally:
        os.close(child)


def same_directory(path: Path, descriptor: int) -> bool:
    """True when ``path`` still names the directory open as ``descriptor``.

    The agent can replace the work directory with a symlink. Scanning and
    deleting are anchored on the descriptor, and this check keeps the cleanup
    from touching whatever the path now points at.
    """
    try:
        info = os.stat(path, follow_symlinks=False)
        current = os.fstat(descriptor)
    except OSError:
        return False
    return (info.st_dev, info.st_ino) == (current.st_dev, current.st_ino)


def interpret(stdout: bytes, stderr: str, returncode: int) -> dict:
    """Turn one finished run into a status.

    Every field used here appears in the approved outputs or in the documented
    JSON envelope (https://antigravity.google/docs/cli/headless/#json); only the
    documented ``SUCCESS`` value of ``status`` counts as success. The fields the
    develop record already carried (``conversation_id``) are kept whatever the
    status becomes.
    """
    notice = DENIAL_NOTICE in stderr
    parsed = None
    detail = "the output is not JSON"
    if stdout:
        try:
            parsed = json.loads(stdout.decode("utf-8"))
        except (UnicodeError, ValueError) as error:
            detail = str(error)
    if parsed is not None and not isinstance(parsed, dict):
        detail = "the answer is not an object"
    answer = parsed if isinstance(parsed, dict) else None
    carried = (
        {"conversation_id": answer["conversation_id"]}
        if answer is not None and "conversation_id" in answer
        else {}
    )
    if returncode != 0:
        if notice:
            return {"status": "denied", **carried}
        return {"status": "failed", "detail": f"agy exited with {returncode}", **carried}
    if answer is None:
        if notice:
            return {"status": "denied", **carried}
        return {"status": "bad_output", "detail": detail}
    status = answer.get("status")
    if not isinstance(status, str):
        return {"status": "bad_output", "detail": "status is missing or not a string", **carried}
    denied = answer.get("denied_actions", [])
    if not isinstance(denied, list) or not all(isinstance(item, dict) for item in denied):
        return {
            "status": "bad_output",
            "detail": "denied_actions is not a list of objects",
            **carried,
        }
    extra = {**carried, **({"denied_actions": denied} if denied else {})}
    if denied or notice:
        return {"status": "denied", **extra}
    if status != SUCCESS_STATUS:
        return {"status": "failed", "detail": f"agy status {status}", **extra}
    response = answer.get("response")
    if not isinstance(response, str):
        return {"status": "bad_output", "detail": "response is not a string", **extra}
    lines = [line for line in response.splitlines() if line.strip()]
    if not lines or not lines[-1].lstrip("*` ").startswith("DONE:"):
        return {"status": "no_done_line", "response": response, **extra}
    return {"status": "ok", "response": response, **extra}


def run_agy(
    brief: str,
    cwd: Path,
    prefix: Path,
    timeout: float,
    stop: threading.Event,
    model: str | None = None,
) -> dict:
    stdout_path, stderr_path = Path(f"{prefix}.stdout"), Path(f"{prefix}.stderr")
    # `--print-timeout` is documented
    # (https://antigravity.google/docs/cli/headless/#handle-exit-codes-and-errors)
    # and keeps the bound when this process is killed before it can clean up.
    seconds = max(1, int(math.ceil(timeout)))
    args = [
        "agy",
        "-p",
        brief,
        "--output-format",
        "json",
        "--mode",
        "plan",
        "--print-timeout",
        f"{seconds}s",
    ]
    if model:
        # `agy --model` picks the model for this session only (see `agy models`).
        args += ["--model", model]
    with stdout_path.open("wb") as out, stderr_path.open("wb") as err:
        with START_LOCK:
            if stop.is_set():
                return {"status": "interrupted"}
            try:
                process = subprocess.Popen(
                    args,
                    cwd=cwd,
                    env=child_env(),
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=err,
                    start_new_session=True,
                )
            except OSError as error:
                return {"status": "not_started", "detail": str(error)}
        deadline = time.monotonic() + timeout
        ended = None
        while process.poll() is None:
            if stop.is_set():
                ended = "interrupted"
                break
            if time.monotonic() >= deadline:
                ended = "timeout"
                break
            time.sleep(POLL_SECONDS)
        gone = end_group(process)
    if not gone:
        return {
            "status": "not_stopped",
            "detail": f"process group {process.pid} is still there",
        }
    if ended:
        return {"status": ended}
    try:
        stdout = stdout_path.read_bytes()
        stderr = stderr_path.read_text(encoding="utf-8", errors="replace")
    except OSError as error:
        return {"status": "bad_output", "detail": str(error)}
    return interpret(stdout, stderr, process.returncode)


def run_job(
    index: int,
    path: Path,
    brief: str,
    options: argparse.Namespace,
    sha: str,
    work: Path,
    work_fd: int,
    tar_path: Path,
    stop: threading.Event,
) -> dict:
    name = f"{index:02d}-{path.stem}"
    result: dict = {"name": name, "brief": str(path), "revision": sha}
    clone = work / name
    if stop.is_set():
        result["status"] = "interrupted"
    else:
        try:
            clone.mkdir()
            with tarfile.open(tar_path, "r:") as archive:
                archive.extractall(clone, filter="data")
            before = snapshot_at(work_fd, name)
        except (OSError, tarfile.TarError) as error:
            result.update({"status": "setup_failed", "detail": str(error)})
        else:
            result.update(
                run_agy(brief, clone, options.out / name, options.timeout, stop, options.model)
            )
            if result["status"] == "not_stopped":
                result["kept_clone"] = str(clone)
            else:
                try:
                    after = snapshot_at(work_fd, name)
                except OSError as error:
                    result.update({"status": "scan_failed", "detail": str(error)})
                    result["kept_clone"] = str(clone)
                else:
                    if after != before:
                        result["status"] = "modified_files"
                        result["kept_clone"] = str(clone)
                    elif same_directory(work, work_fd):
                        shutil.rmtree(clone)
                    else:
                        result.update(
                            {
                                "status": "scan_failed",
                                "detail": "the work directory was replaced",
                            }
                        )
                        result["kept_clone"] = str(clone)
    (options.out / f"{name}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"{name}: {result['status']}", flush=True)
    return result


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("briefs", nargs="+", type=Path, help="one file per request")
    parser.add_argument(
        "--out", required=True, type=Path, help="new or empty directory for the results"
    )
    parser.add_argument(
        "--jobs", type=int, default=DEFAULT_JOBS, help=f"parallel runs, 1-{MAX_JOBS}"
    )
    parser.add_argument("--rev", default="HEAD", help="committed revision the runs read")
    parser.add_argument(
        "--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS, help="seconds per run"
    )
    parser.add_argument(
        "--repo", type=Path, default=ROOT, help="source repository (must be this one)"
    )
    parser.add_argument(
        "--model",
        default=None,
        help="agy model for every run, e.g. gemini-4-carbon-high (default: agy's own default)",
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    options = parse_args(argv)
    if os.environ.get("CM_RUN_ORIGIN") == "schedule":
        print(
            "Refused: agy is not asked from a scheduled run. Nothing was started.",
            file=sys.stderr,
        )
        return 33
    try:
        if not 1 <= options.jobs <= MAX_JOBS:
            raise UsageError(f"--jobs must be 1-{MAX_JOBS}")
        if not 0 < options.timeout <= 86_400:
            raise UsageError("--timeout must be above 0 and at most 86400")
        if options.model is not None and (
            not options.model.strip() or options.model.startswith("-")
        ):
            raise UsageError("--model must be a model id from `agy models`")
        briefs = [(path, read_brief(path)) for path in options.briefs]
        options.repo = options.repo.resolve()
        if options.repo != ROOT:
            raise UsageError(f"--repo must be this repository ({ROOT})")
        options.out = options.out.resolve()
        if options.out.exists() and (not options.out.is_dir() or any(options.out.iterdir())):
            raise UsageError(f"--out {options.out} is not an empty directory")
    except (UsageError, OSError) as error:
        print(f"Error: {error}. Nothing was started.", file=sys.stderr)
        return 2

    work = Path(tempfile.mkdtemp(prefix="agy-parallel-"))
    git_home = work / "git-home"
    git_home.mkdir()
    try:
        top = git(options.repo, git_home, "rev-parse", "--show-toplevel")
        if Path(top.decode("utf-8", "surrogateescape").strip()).resolve() != ROOT:
            raise UsageError("the source is not this repository")
        sha = (
            git(options.repo, git_home, "rev-parse", "--verify", f"{options.rev}^{{commit}}")
            .decode("ascii")
            .strip()
        )
        if tracked_has_dotenv(options.repo, git_home, sha):
            raise UsageError(f"{sha} tracks a .env file")
        options.out.mkdir(parents=True, exist_ok=True)
        tar_path = work / "source.tar"
        git(
            options.repo,
            git_home,
            "archive",
            "--format=tar",
            "-o",
            str(tar_path),
            sha,
        )
    except (UsageError, OSError) as error:
        (work / "source.tar").unlink(missing_ok=True)
        if git_home.exists():
            git_home.rmdir()
        with contextlib.suppress(OSError):
            work.rmdir()
        print(f"Error: {error}. Nothing was started.", file=sys.stderr)
        return 2
    git_home.rmdir()

    stop = threading.Event()

    def request_stop(*_: object) -> None:
        with START_LOCK:
            stop.set()

    for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, request_stop)
    work_fd = os.open(work, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        with ThreadPoolExecutor(max_workers=options.jobs) as pool:
            futures = [
                pool.submit(
                    run_job,
                    index,
                    path,
                    brief,
                    options,
                    sha,
                    work,
                    work_fd,
                    tar_path,
                    stop,
                )
                for index, (path, brief) in enumerate(briefs, start=1)
            ]
            while not all(future.done() for future in futures):
                time.sleep(POLL_SECONDS)
        results = [future.result() for future in futures]
    finally:
        if same_directory(work, work_fd):
            tar_path.unlink(missing_ok=True)
            if not any(work.iterdir()):
                work.rmdir()
        os.close(work_fd)
    summary = [
        {key: value for key, value in result.items() if key != "response"} for result in results
    ]
    (options.out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"results: {options.out}")
    if stop.is_set():
        return 130
    return 0 if all(result["status"] == "ok" for result in results) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
