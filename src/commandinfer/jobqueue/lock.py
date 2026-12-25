"""Per-database drain lock, state root derivation and crash reconciliation."""

from __future__ import annotations

import errno
import fcntl
import inspect
import json
import os
import secrets
import socket
import stat
import subprocess
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from commandinfer.jobqueue.store import (
    PROCESS_RUNNING,
    PROCESS_STOPPED,
    PROCESS_UNKNOWN,
    DrainRecord,
    SqliteQueueStore,
)

DEFAULT_QUEUE_DB = Path(".commandinfer") / "queue.db"
QUEUE_DB_ENV = "COMMANDINFER_QUEUE_DB"
LOCK_FILENAME = "queue.drain.lock"
INSTANCES_FILENAME = "instances.json"
IDENTITY_FILENAME = "queue-db.identity.json"
STATE_SUBDIRS = ("jobs", "workspaces", "drains")
RUNNER_METADATA_HOST = "host"
RUNNER_METADATA_PID = "pid"
RUNNER_METADATA_START_TIME = "start_time"
RUNNER_METADATA_OWNERSHIP = "ownership"
RUNNER_METADATA_DRAIN_ID = "drain_id"
RUNNER_METADATA_EDIT_CONTAINER = "edit_container"
RUNNER_METADATA_VERIFY_CONTAINER = "verify_container"
RUNNER_METADATA_NETWORK_NAME = "network_name"
RUNNER_METADATA_WORKSPACES = "workspaces"
RUNNER_METADATA_WORKSPACE = RUNNER_METADATA_WORKSPACES
RUNNER_METADATA_RECLAIM_KEYS = (
    RUNNER_METADATA_OWNERSHIP,
    RUNNER_METADATA_DRAIN_ID,
    RUNNER_METADATA_EDIT_CONTAINER,
    RUNNER_METADATA_VERIFY_CONTAINER,
    RUNNER_METADATA_NETWORK_NAME,
    RUNNER_METADATA_WORKSPACES,
)
SECRET_ENV_KEYS = frozenset({"RUNPOD_API_KEY", "HF_TOKEN"})


def sanitized_child_environment(base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a child environment without provider secrets or GIT_* overrides."""
    env = dict(os.environ if base_env is None else base_env)
    for key in list(env):
        if key in SECRET_ENV_KEYS or key.startswith("GIT_"):
            env.pop(key, None)
    return env


class QueueLockError(RuntimeError):
    """Raised when the per-database drain lock is unavailable or misused."""

    exit_code = 3


class QueuePathError(QueueLockError):
    """Raised when the queue database path or state root is unsafe."""


@dataclass(frozen=True)
class QueuePaths:
    """Paths derived from one resolved queue database."""

    db_path: Path
    state_root: Path
    jobs_dir: Path
    workspaces_dir: Path
    drains_dir: Path
    lock_path: Path
    instances_path: Path
    identity_path: Path


def _stat_no_symlink(path: Path, label: str) -> os.stat_result | None:
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise QueuePathError(f"{label}: cannot inspect path: {exc.strerror}") from None
    if stat.S_ISLNK(info.st_mode):
        raise QueuePathError(f"{label} must not be a symbolic link")
    return info


def _ensure_db_file(db_path: Path) -> tuple[int, int]:
    existing = _stat_no_symlink(db_path, "queue database")
    if existing is not None:
        if not stat.S_ISREG(existing.st_mode):
            raise QueuePathError("queue database must be a regular file")
        if existing.st_nlink > 1:
            raise QueuePathError("queue database hardlink alias is rejected")
    flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(db_path, flags, 0o600)
    except OSError as exc:
        raise QueuePathError(f"cannot open queue database: {exc.strerror}") from None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise QueuePathError("queue database must be a regular file")
        if info.st_nlink > 1:
            raise QueuePathError("queue database hardlink alias is rejected")
        return info.st_dev, info.st_ino
    finally:
        os.close(fd)


def _prepare_private_dir(path: Path, label: str, *, create: bool) -> None:
    info = _stat_no_symlink(path, label)
    if info is None:
        if not create:
            raise QueuePathError(f"{label} does not exist")
        try:
            os.mkdir(path, 0o700)
        except FileExistsError:
            info = _stat_no_symlink(path, label)
            if info is None:
                raise QueuePathError(f"{label} disappeared while being created") from None
        except OSError as exc:
            raise QueuePathError(f"{label}: cannot create directory: {exc.strerror}") from None
        else:
            os.chmod(path, 0o700)
            return
    if not stat.S_ISDIR(info.st_mode):
        raise QueuePathError(f"{label} must be a directory")
    if info.st_mode & 0o077:
        raise QueuePathError(f"{label} must be private (0700); refusing to change permissions")


def _prepare_state_root(state_root: Path, *, dedicated: bool) -> None:
    info = _stat_no_symlink(state_root, "queue state root")
    if info is None:
        try:
            os.mkdir(state_root, 0o700)
        except FileExistsError:
            info = _stat_no_symlink(state_root, "queue state root")
            if info is None:
                raise QueuePathError("queue state root disappeared while being created") from None
        except OSError as exc:
            raise QueuePathError(
                f"queue state root: cannot create directory: {exc.strerror}"
            ) from None
        else:
            os.chmod(state_root, 0o700)
    if info is not None:
        if not stat.S_ISDIR(info.st_mode):
            raise QueuePathError("queue state root must be a directory")
        if dedicated and (info.st_mode & 0o077):
            raise QueuePathError(
                "dedicated queue state root must be private (0700); refusing to change permissions"
            )
    for name in STATE_SUBDIRS:
        _prepare_private_dir(state_root / name, f"queue state directory {name}", create=True)


def _read_identity(path: Path) -> dict[str, Any]:
    info = _stat_no_symlink(path, "queue database identity")
    if info is None:
        raise QueuePathError("queue database identity file is missing")
    if not stat.S_ISREG(info.st_mode):
        raise QueuePathError("queue database identity must be a regular file")
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise QueuePathError(f"cannot read queue database identity: {exc}") from None
    if not isinstance(loaded, dict) or set(loaded) != {"db_path", "st_dev", "st_ino"}:
        raise QueuePathError("queue database identity has an invalid shape")
    if not isinstance(loaded["db_path"], str) or not loaded["db_path"]:
        raise QueuePathError("queue database identity has an invalid db_path")
    for key in ("st_dev", "st_ino"):
        value = loaded[key]
        if isinstance(value, bool) or not isinstance(value, int):
            raise QueuePathError(f"queue database identity has an invalid {key}")
    return loaded


def _check_identity(identity_path: Path, db_path: Path, st_dev: int, st_ino: int) -> None:
    identity = _read_identity(identity_path)
    if identity["db_path"] != str(db_path):
        raise QueuePathError("state root already belongs to a different queue database")
    if identity["st_dev"] != st_dev or identity["st_ino"] != st_ino:
        raise QueuePathError("queue database inode changed; state root is stale")


def _write_identity_temp(path: Path, data: bytes) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(path, flags, 0o600)
    except OSError as exc:
        raise QueuePathError(f"cannot create temporary identity file: {exc.strerror}") from None
    try:
        with os.fdopen(fd, "wb") as handle:
            fd = -1
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as exc:
        raise QueuePathError(f"cannot write temporary identity file: {exc.strerror}") from None
    finally:
        if fd >= 0:
            os.close(fd)


def _ensure_identity(identity_path: Path, db_path: Path, st_dev: int, st_ino: int) -> None:
    info = _stat_no_symlink(identity_path, "queue database identity")
    if info is not None:
        _check_identity(identity_path, db_path, st_dev, st_ino)
        return
    payload = {"db_path": str(db_path), "st_dev": st_dev, "st_ino": st_ino}
    data = (json.dumps(payload, sort_keys=True) + "\n").encode("utf-8")
    temp_path = identity_path.parent / (
        f".{IDENTITY_FILENAME}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    )
    try:
        _write_identity_temp(temp_path, data)
        try:
            os.link(temp_path, identity_path)
        except FileExistsError:
            _check_identity(identity_path, db_path, st_dev, st_ino)
        except OSError as exc:
            raise QueuePathError(
                f"cannot publish queue database identity: {exc.strerror}"
            ) from None
    finally:
        try:
            os.unlink(temp_path)
        except OSError:
            pass


def resolve_queue_paths(
    db: str | Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
    cwd: str | Path | None = None,
) -> QueuePaths:
    """Resolve the queue database, derive its state root and validate both."""
    environment = os.environ if env is None else env
    working_dir = Path(cwd) if cwd is not None else Path.cwd()
    if db is not None:
        if not isinstance(db, (str, Path)) or not str(db).strip():
            raise QueuePathError("queue database path must be non-empty")
        raw = str(db)
    else:
        env_value = environment.get(QUEUE_DB_ENV)
        if isinstance(env_value, str) and env_value.strip():
            raw = env_value.strip()
        else:
            raw = str(DEFAULT_QUEUE_DB)
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = working_dir / candidate
    resolved = Path(os.path.realpath(candidate))
    parent = resolved.parent
    if not parent.exists():
        parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    if not parent.is_dir() or parent.is_symlink():
        raise QueuePathError("queue database parent must be a directory")
    st_dev, st_ino = _ensure_db_file(resolved)
    dedicated = not (resolved.parent.name == ".commandinfer" and resolved.name == "queue.db")
    if dedicated:
        state_root = resolved.parent / f"{resolved.name}.state"
    else:
        state_root = resolved.parent
    _prepare_state_root(state_root, dedicated=dedicated)
    identity_path = state_root / IDENTITY_FILENAME
    _ensure_identity(identity_path, resolved, st_dev, st_ino)
    return QueuePaths(
        db_path=resolved,
        state_root=state_root,
        jobs_dir=state_root / "jobs",
        workspaces_dir=state_root / "workspaces",
        drains_dir=state_root / "drains",
        lock_path=state_root / LOCK_FILENAME,
        instances_path=state_root / INSTANCES_FILENAME,
        identity_path=identity_path,
    )


class QueueLock:
    """Exclusive non-blocking ``flock`` of the per-database drain lock."""

    def __init__(self, paths: QueuePaths, *, blocking: bool = False) -> None:
        self.paths = paths
        self.blocking = bool(blocking)
        self._fd: int | None = None

    @classmethod
    def for_database(
        cls,
        db: str | Path | None = None,
        *,
        env: Mapping[str, str] | None = None,
        cwd: str | Path | None = None,
        blocking: bool = False,
    ) -> QueueLock:
        return cls(resolve_queue_paths(db, env=env, cwd=cwd), blocking=blocking)

    @property
    def is_held(self) -> bool:
        return self._fd is not None

    @property
    def fd(self) -> int | None:
        return self._fd

    def acquire(self) -> QueueLock:
        if self._fd is not None:
            raise QueueLockError("queue drain lock is already held by this handle")
        flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
        try:
            fd = os.open(self.paths.lock_path, flags, 0o600)
        except OSError as exc:
            raise QueuePathError(f"cannot open lock file: {exc.strerror}") from None
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise QueuePathError("lock file must be a regular file")
            os.fchmod(fd, 0o600)
            fd_flags = fcntl.fcntl(fd, fcntl.F_GETFD)
            if not (fd_flags & fcntl.FD_CLOEXEC):
                fcntl.fcntl(fd, fcntl.F_SETFD, fd_flags | fcntl.FD_CLOEXEC)
            mode = fcntl.LOCK_EX if self.blocking else fcntl.LOCK_EX | fcntl.LOCK_NB
            try:
                fcntl.flock(fd, mode)
            except OSError as exc:
                if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK):
                    raise QueueLockError(
                        "queue drain lock is already held for this database"
                    ) from None
                raise QueueLockError(
                    f"could not acquire queue drain lock: {exc.strerror}"
                ) from None
            self._fd = fd
            return self
        except BaseException:
            try:
                os.close(fd)
            except OSError:
                pass
            raise

    def release(self) -> None:
        fd = self._fd
        self._fd = None
        if fd is None:
            return
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(fd)
        except OSError:
            pass

    def __enter__(self) -> QueueLock:
        return self.acquire()

    def __exit__(self, *exc_info: object) -> None:
        self.release()

    def reconcile(
        self,
        store: SqliteQueueStore,
        *,
        process_probe: ProcessProbe | None = None,
        reconcile_policy: str = "requeue",
        now: str | None = None,
        reclaim_hook: Any = None,
        **hook_aliases: Any,
    ) -> ReconcileResult:
        return reconcile(
            store,
            self,
            process_probe=process_probe,
            reconcile_policy=reconcile_policy,
            now=now,
            reclaim_hook=reclaim_hook,
            **hook_aliases,
        )


@contextmanager
def queue_lock(
    db: str | Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
    cwd: str | Path | None = None,
    blocking: bool = False,
) -> Iterator[QueueLock]:
    lock = QueueLock.for_database(db, env=env, cwd=cwd, blocking=blocking)
    lock.acquire()
    try:
        yield lock
    finally:
        lock.release()


ProcessProbe = Callable[[Mapping[str, Any]], str]


@dataclass(frozen=True)
class ReconcileResult:
    """Outcome of one reconcile run plus the resources still to reclaim."""

    reconciled_drain_ids: tuple[int, ...]
    requeued_job_ids: tuple[int, ...]
    failed_job_ids: tuple[int, ...]
    unconfirmed_job_ids: tuple[int, ...]
    unreclaimed_resources: tuple[DrainRecord, ...]


def require_queue_lock(store: SqliteQueueStore, lock: QueueLock) -> None:
    """Raise :class:`QueueLockError` unless ``lock`` covers ``store``."""
    if not isinstance(lock, QueueLock):
        raise QueueLockError("a QueueLock is required")
    if not lock.is_held:
        raise QueueLockError("queue drain lock is not held")
    if os.path.realpath(store.db_path) != os.path.realpath(lock.paths.db_path):
        raise QueueLockError("queue drain lock belongs to a different database")


def _read_process_start_time(pid: int) -> str | None:
    try:
        result = subprocess.run(
            ["ps", "-o", "lstart=", "-p", str(pid)],
            capture_output=True,
            text=True,
            check=False,
            env=sanitized_child_environment(),
            shell=False,
            timeout=5.0,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    text = " ".join(result.stdout.split())
    return text or None


def default_process_probe(
    metadata: Mapping[str, Any] | None,
    *,
    hostname: str | None = None,
    start_time_reader: Callable[[int], str | None] | None = None,
) -> str:
    """Check the same machine's process id and start time from runner metadata."""
    if not isinstance(metadata, Mapping):
        return PROCESS_UNKNOWN
    host = metadata.get(RUNNER_METADATA_HOST)
    pid = metadata.get(RUNNER_METADATA_PID)
    start_time = metadata.get(RUNNER_METADATA_START_TIME)
    local_host = hostname if hostname is not None else socket.gethostname()
    if not isinstance(host, str) or not host.strip():
        return PROCESS_UNKNOWN
    if host.strip().lower() != local_host.strip().lower():
        return PROCESS_UNKNOWN
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return PROCESS_UNKNOWN
    if not isinstance(start_time, str) or not start_time.strip():
        return PROCESS_UNKNOWN
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return PROCESS_STOPPED
    except PermissionError:
        pass
    except OSError:
        return PROCESS_UNKNOWN
    reader = start_time_reader or _read_process_start_time
    try:
        current = reader(pid)
    except Exception:
        return PROCESS_UNKNOWN
    if not isinstance(current, str) or not current.strip():
        return PROCESS_UNKNOWN
    if " ".join(current.split()) == " ".join(start_time.split()):
        return PROCESS_RUNNING
    return PROCESS_STOPPED


ReclaimHook = Callable[..., Any]


def _has_reclaimable_metadata(metadata: Mapping[str, Any]) -> bool:
    for key in RUNNER_METADATA_RECLAIM_KEYS:
        if key not in metadata:
            continue
        value = metadata[key]
        if isinstance(value, (str, list, tuple, dict)) and not value:
            continue
        if value is not None:
            return True
    return False


def _attempt_requires_reclaim(attempt: Any, metadata: Mapping[str, Any]) -> bool:
    owned = getattr(attempt, "container_owned", 0)
    if owned in (1, True):
        return True
    return _has_reclaimable_metadata(metadata)


def _invoke_reclaim_hook(
    hook: ReclaimHook,
    *,
    job: Any,
    attempt: Any,
    metadata: Mapping[str, Any],
) -> Any:
    try:
        signature = inspect.signature(hook)
    except (TypeError, ValueError):
        return hook(metadata)
    positional = [
        parameter
        for parameter in signature.parameters.values()
        if parameter.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    has_varargs = any(
        parameter.kind == inspect.Parameter.VAR_POSITIONAL
        for parameter in signature.parameters.values()
    )
    if has_varargs:
        return hook(metadata)
    if positional:
        fallback = {
            1: [metadata],
            2: [attempt, metadata],
        }.get(len(positional), [job, attempt, metadata])

        def value_for(parameter: inspect.Parameter, index: int) -> Any:
            name = (parameter.name or "").lower()
            if "job" in name:
                return job
            if "attempt" in name or "record" in name:
                return attempt
            if "meta" in name or "runner" in name:
                return metadata
            return fallback[min(index, len(fallback) - 1)]

        args = [value_for(parameter, index) for index, parameter in enumerate(positional)]
        return hook(*args)
    keyword_names = {
        name: value
        for name, value in (
            ("job", job),
            ("attempt", attempt),
            ("metadata", metadata),
            ("runner_metadata", metadata),
        )
        if name in signature.parameters
    }
    if keyword_names:
        return hook(**keyword_names)
    return hook()


def _resolve_reclaim_hook(
    reclaim_hook: Any,
    aliases: Mapping[str, Any],
) -> Any:
    candidates = [reclaim_hook]
    for name, value in aliases.items():
        if value is not None and not callable(value):
            raise QueueLockError(f"unknown reconcile option: {name!r}")
        candidates.append(value)
    selected = [candidate for candidate in candidates if candidate is not None]
    if not selected:
        return None
    if len(selected) > 1:
        first = selected[0]
        if any(candidate is not first for candidate in selected[1:]):
            raise QueueLockError("multiple reclaim hooks were supplied")
    hook = selected[0]
    if not callable(hook):
        raise QueueLockError("reclaim_hook must be callable")
    return hook


def reconcile(
    store: SqliteQueueStore,
    lock: QueueLock,
    *,
    process_probe: ProcessProbe | None = None,
    reconcile_policy: str = "requeue",
    now: str | None = None,
    reclaim_hook: Any = None,
    **hook_aliases: Any,
) -> ReconcileResult:
    """Reconcile crash leftovers; requires the per-database drain lock."""
    require_queue_lock(store, lock)
    probe: ProcessProbe = process_probe if process_probe is not None else default_process_probe
    if not callable(probe):
        raise QueueLockError("process_probe must be callable")
    hook = _resolve_reclaim_hook(reclaim_hook, hook_aliases)

    def stopped_orphan_hook(job: Any, attempt: Any, metadata: Mapping[str, Any]) -> bool:
        if not _attempt_requires_reclaim(attempt, metadata):
            return True
        if hook is None:
            return False
        try:
            result = _invoke_reclaim_hook(hook, job=job, attempt=attempt, metadata=metadata)
        except Exception:
            return False
        return result is not False

    outcome = store.reconcile_orphans(
        process_probe=probe,
        reconcile_policy=reconcile_policy,
        now=now,
        reclaim_hook=stopped_orphan_hook,
    )
    resources = tuple(store.list_unreclaimed_resources())
    return ReconcileResult(
        reconciled_drain_ids=outcome.reconciled_drain_ids,
        requeued_job_ids=outcome.requeued_job_ids,
        failed_job_ids=outcome.failed_job_ids,
        unconfirmed_job_ids=outcome.unconfirmed_job_ids,
        unreclaimed_resources=resources,
    )


__all__ = [
    "DEFAULT_QUEUE_DB",
    "IDENTITY_FILENAME",
    "INSTANCES_FILENAME",
    "LOCK_FILENAME",
    "QUEUE_DB_ENV",
    "RUNNER_METADATA_DRAIN_ID",
    "RUNNER_METADATA_EDIT_CONTAINER",
    "RUNNER_METADATA_HOST",
    "RUNNER_METADATA_NETWORK_NAME",
    "RUNNER_METADATA_OWNERSHIP",
    "RUNNER_METADATA_PID",
    "RUNNER_METADATA_RECLAIM_KEYS",
    "RUNNER_METADATA_START_TIME",
    "RUNNER_METADATA_VERIFY_CONTAINER",
    "RUNNER_METADATA_WORKSPACE",
    "RUNNER_METADATA_WORKSPACES",
    "STATE_SUBDIRS",
    "ProcessProbe",
    "ReclaimHook",
    "QueueLock",
    "QueueLockError",
    "QueuePathError",
    "QueuePaths",
    "ReconcileResult",
    "default_process_probe",
    "queue_lock",
    "reconcile",
    "require_queue_lock",
    "resolve_queue_paths",
]
