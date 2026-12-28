"""Make the local images of Terminal-Bench 4.1 tasks (``queue prepare-terminal-bench``, Issue #144).

A 4.1 task has no ``docker_image``: its environment, its other Compose services and its verifier
are built from the task folder.  This is the only command that builds or pulls them; the import
and the drain only look them up.

Every image that is built gets a local name that tells the task, the commit of the checkout and
the role::

    commandinfer-terminal-bench/<task id>:<commit>-main
    commandinfer-terminal-bench/<task id>:<commit>-service-<Compose service>
    commandinfer-terminal-bench/<task id>:<commit>-verifier

A service that names an outside image (``main`` included, when it has no ``build``), and a task
or verifier with a ``docker_image`` of its own, use that image, which must name its digest
(``name@sha256:...``); it is pulled by that reference.  A Compose ``build`` may have ``context``,
``dockerfile`` (relative to the context, inside ``environment/``), ``args``, ``target`` and
``no_cache``.

A build may take three times the task's ``build_timeout_sec``: an amd64 image built on another CPU
is slow.  At a timeout, Ctrl-C or SIGTERM the whole process group of ``docker`` (``buildx``
included) is ended, and only then does the command stop.  The checkout must keep its commit while
a task is built, or the images would carry the name of another content.

An image that is already there is neither built nor pulled again, and no image is ever removed.
When one image of a task fails, the task's other images are left alone and the other tasks go on.

Zero leakage: ``solution/`` is never opened or sent.  ``tests/`` is sent to ``docker build`` as
the context of the verifier's image and is not read here; what that build prints is not shown.
No secret reaches Docker: of the environment only what Docker itself, a proxy and the locale
use is passed on, and of that nothing that the other Docker calls of the queue leave out.
"""

from __future__ import annotations

import os
import re
import signal
import stat
import subprocess
import threading
import tomllib
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from commandinfer.runners.base import RunnerError
from commandinfer.runners.docker_base import (
    _run_docker_text,
    _safe_child_env,
    inspect_and_pin_image,
    stop_process_group,
)
from commandinfer.runners.harbor import (
    MAIN_SERVICE,
    HarborTask,
    TaskImages,
    _read_task_file,
    compose_image_sources,
    load_task,
)

VERSION = "4.1"
IMAGE_REPOSITORY = "commandinfer-terminal-bench"
ROLE_MAIN = MAIN_SERVICE
ROLE_VERIFIER = "verifier"
SERVICE_ROLE_PREFIX = "service-"

ACTION_BUILD = "build"
ACTION_PULL = "pull"
ACTION_PRESENT = "present"
# There, but for another platform: neither used nor replaced.
ACTION_OTHER_PLATFORM = "other-platform"

_PULL_TIMEOUT_SECONDS = 3600.0
_INSPECT_TIMEOUT_SECONDS = 30.0
_BUILD_TIMEOUT_FACTOR = 3
_STOP_TIMEOUT_SECONDS = 10.0
_PINNED_RE = re.compile(r"[A-Za-z0-9][^\s@]*@sha256:[0-9a-f]{64}")
_ARG_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# The rules of Docker for a path component of a repository and for a tag.
_REPOSITORY_RE = re.compile(r"[a-z0-9]+(?:(?:[._]|__|-+)[a-z0-9]+)*")
_TAG_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")
_BUILD_KEYS = frozenset({"context", "dockerfile", "args", "target", "no_cache"})
_MAX_LINE = 300
_SHOWN_LINES = 20
# All of the environment that Docker gets.  The login of ``docker login`` is in a file below HOME
# or DOCKER_CONFIG; a key in a variable, such as DOCKER_AUTH_CONFIG, is not passed on.
_KEPT_ENV = frozenset(
    {"PATH", "HOME", "USER", "LOGNAME", "TMPDIR", "LANG", "TZ"}
    | {f"{name}_PROXY" for name in ("HTTP", "HTTPS", "ALL", "NO")}
    | {f"{name}_proxy" for name in ("http", "https", "all", "no")}
    | {
        *("DOCKER_HOST", "DOCKER_CONFIG", "DOCKER_CONTEXT", "DOCKER_TLS_VERIFY"),
        *("DOCKER_CERT_PATH", "DOCKER_API_VERSION", "DOCKER_BUILDKIT", "BUILDKIT_PROGRESS"),
        *("XDG_CONFIG_HOME", "XDG_RUNTIME_DIR"),
    }
)
_KEPT_ENV_PREFIXES = ("LC_",)


class TerminalBenchPrepareError(ValueError):
    """The images cannot be made at all, such as when Docker does not answer (exit 2)."""


class PrepareTerminated(KeyboardInterrupt):
    """SIGTERM arrived; it ends the command like Ctrl-C."""


@dataclass(frozen=True)
class ImageSpec:
    """One image of one task: where it comes from, and the name it has once it is there."""

    task_id: str
    role: str
    # The name that the import looks up.
    name: str
    # A build: the folder sent to Docker and the Dockerfile in it.
    context: Path | None = None
    dockerfile: Path | None = None
    # A pull: the reference with its digest; then ``name`` is the same.
    pull: str | None = None
    timeout: float = 600.0
    # More of a Compose build: (name, value) of each argument, the stage, and no cache.
    build_args: tuple[tuple[str, str], ...] = ()
    target: str | None = None
    no_cache: bool = False

    @property
    def action(self) -> str:
        return ACTION_PULL if self.pull is not None else ACTION_BUILD


@dataclass(frozen=True)
class TaskPlan:
    """A task, read with the names of its images, and how to make each image."""

    task: HarborTask
    specs: tuple[ImageSpec, ...]
    # Every Compose service besides main.
    services: tuple[str, ...]
    # The task folder whose changes must not slip by while an image is built.
    folder: Path | None = None

    def names(self) -> dict[str, str]:
        return {spec.role: spec.name for spec in self.specs}

    def images(self, digests: Mapping[str, str]) -> TaskImages:
        """Return the images of the job from the digest of each local name."""
        names = self.names()
        return TaskImages(
            main_name=names[ROLE_MAIN],
            main=digests[names[ROLE_MAIN]],
            services={
                service: digests[names[SERVICE_ROLE_PREFIX + service]] for service in self.services
            },
            verifier=digests[names[ROLE_VERIFIER]],
        )


@dataclass
class PrepareReport:
    """What happened to each image; a failed task names its first failure."""

    built: list[str] = field(default_factory=list)
    pulled: list[str] = field(default_factory=list)
    present: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    # Why the run stopped before the remaining tasks, such as a checkout that changed.
    stopped: str | None = None


def local_image_name(task_id: str, commit: str, role: str) -> str:
    """Return the local name of an image that is built; raise when Docker cannot take it."""
    repository, tag = task_id.lower(), f"{commit}-{role}"
    if not _REPOSITORY_RE.fullmatch(repository) or not _TAG_RE.fullmatch(tag):
        raise ValueError(f"no local image name can be made for the {role} of this task")
    return f"{IMAGE_REPOSITORY}/{repository}:{tag}"


def _inside(root: Path, relative: str, what: str) -> Path:
    """Return ``relative`` below ``root``; refuse a path that leaves it or is not there."""
    if not isinstance(relative, str) or not relative.strip() or os.path.isabs(relative):
        raise ValueError(f"{what} must be a relative path")
    found = Path(os.path.realpath(root / relative))
    if os.path.commonpath([found, root]) != str(root) or not found.exists():
        raise ValueError(f"{what} is not in {root.name}/")
    return found


def _build_text(value: Any, what: str) -> str:
    # The Compose file is read with every scalar as text: strings, numbers and booleans.
    if not isinstance(value, str):
        raise ValueError(f"{what} must be a string, a number or a boolean")
    return value


def _build_args(value: Any, service: str) -> tuple[tuple[str, str], ...]:
    """Return each build argument with its value; one without a value would come from here."""
    what = f"a build argument of {service}"
    if isinstance(value, list):
        pairs = []
        for item in value:
            name, separator, text = _build_text(item, what).partition("=")
            if not separator:
                raise ValueError(f"{what} has no value, which Docker would take from here")
            pairs.append((name, text))
    elif isinstance(value, Mapping):
        pairs = []
        for name, text in value.items():
            if text is None:
                raise ValueError(f"{what} has no value, which Docker would take from here")
            pairs.append((name, _build_text(text, what)))
    else:
        raise ValueError(f"the build args of {service} must be a list or a table")
    for name, _ in pairs:
        if not isinstance(name, str) or not _ARG_NAME_RE.fullmatch(name):
            raise ValueError(f"{what} has an unusable name")
    return tuple(pairs)


def _build_source(settings: Any, root: Path, service: str) -> dict[str, Any]:
    """Return how to build a Compose ``build`` below ``environment/``, as fields of a spec."""
    if isinstance(settings, str):
        settings = {"context": settings}
    if not isinstance(settings, Mapping) or set(settings) - _BUILD_KEYS:
        raise ValueError(
            f"the build of the service {service} may only have "
            "context, dockerfile, args, target and no_cache"
        )
    context = _inside(root, settings.get("context", "."), f"the build context of {service}")
    if not context.is_dir():
        raise ValueError(f"the build context of {service} is not a folder")
    relative = settings.get("dockerfile", "Dockerfile")
    if not isinstance(relative, str) or not relative.strip() or os.path.isabs(relative):
        raise ValueError(f"the Dockerfile of {service} must be a relative path")
    # Relative to the context, as for Compose; it may lie beside it, but in environment/.
    dockerfile = Path(os.path.realpath(context / relative))
    if os.path.commonpath([dockerfile, root]) != str(root) or not dockerfile.is_file():
        raise ValueError(f"the Dockerfile of {service} is not a file in environment/")
    no_cache = settings.get("no_cache", "false")
    if no_cache not in ("true", "false"):
        raise ValueError(f"no_cache of the build of {service} must be true or false")
    target = settings.get("target")
    if target is not None and (not isinstance(target, str) or not target.strip()):
        raise ValueError(f"target of the build of {service} must be a text")
    return {
        "context": context,
        "dockerfile": dockerfile,
        "build_args": _build_args(settings.get("args", {}), service),
        "target": target,
        "no_cache": no_cache == "true",
    }


def _pinned(reference: Any, what: str) -> str:
    if not isinstance(reference, str) or not _PINNED_RE.fullmatch(reference.strip()):
        raise ValueError(f"{what} must name its digest (name@sha256:...)")
    return reference.strip()


def plan_task(folder: Path, task_id: str, commit: str) -> TaskPlan:
    """Read a 4.1 task and say how each of its images is made.

    Raise :class:`ValueError` or :class:`RunnerError` for a task that cannot be run.  Neither
    ``tests/`` nor ``solution/`` is opened: only whether ``tests/Dockerfile`` is a file is seen.
    """
    sources = compose_image_sources(folder)
    services = tuple(sorted(name for name in sources if name != MAIN_SERVICE))
    names = {
        role: local_image_name(task_id, commit, role)
        for role in (ROLE_MAIN, ROLE_VERIFIER, *(SERVICE_ROLE_PREFIX + name for name in services))
    }
    # The IDs are only checked for their form later; here the task is read with its names.
    placeholder = TaskImages(
        main_name=names[ROLE_MAIN],
        main="",
        services={name: "" for name in services},
        verifier="",
    )
    task = load_task(folder, placeholder)
    timeout = task.build_timeout * _BUILD_TIMEOUT_FACTOR
    root = Path(os.path.realpath(folder / "environment"))
    specs: list[ImageSpec] = []

    def pull(role: str, reference: str) -> ImageSpec:
        return ImageSpec(task_id, role, reference, pull=reference, timeout=_PULL_TIMEOUT_SECONDS)

    main = sources[MAIN_SERVICE]
    if task.docker_image != names[ROLE_MAIN]:
        specs.append(pull(ROLE_MAIN, _pinned(task.docker_image, "the docker_image of the task")))
    elif "build" not in main and "image" in main:
        reference = _pinned(main["image"], "the image of the service main")
        specs.append(pull(ROLE_MAIN, reference))
        # The job names the image that main runs.
        task = load_task(folder, replace(placeholder, main_name=reference))
    else:
        build = _build_source(main.get("build", "."), root, MAIN_SERVICE)
        specs.append(ImageSpec(task_id, ROLE_MAIN, names[ROLE_MAIN], timeout=timeout, **build))
    for service in services:
        role = SERVICE_ROLE_PREFIX + service
        settings = sources[service]
        if "build" in settings:
            build = _build_source(settings["build"], root, service)
            specs.append(ImageSpec(task_id, role, names[role], timeout=timeout, **build))
        elif "image" in settings:
            specs.append(
                pull(role, _pinned(settings["image"], f"the image of the service {service}"))
            )
        else:
            raise ValueError(f"the service {service} has neither build nor image")

    # load_task() has parsed the same file, so it is valid TOML.
    verifier = tomllib.loads(_read_task_file(folder, "task.toml")).get("verifier", {})
    own = verifier.get("environment") if isinstance(verifier, Mapping) else None
    image = own.get("docker_image") if isinstance(own, Mapping) else None
    if image:
        specs.append(pull(ROLE_VERIFIER, _pinned(image, "the docker_image of the verifier")))
    else:
        tests = Path(os.path.realpath(folder / "tests"))
        # A link could lead to another folder, such as solution/.
        dockerfile = _inside(tests, "Dockerfile", "the Dockerfile of the verifier")
        if not dockerfile.is_file():
            raise ValueError("the Dockerfile of the verifier is not a file in tests/")
        specs.append(
            ImageSpec(
                task_id, ROLE_VERIFIER, names[ROLE_VERIFIER], tests, dockerfile, timeout=timeout
            )
        )
    return TaskPlan(task=task, specs=tuple(specs), services=services, folder=Path(folder))


def docker_env() -> dict[str, str]:
    """Return the environment of every Docker call of this module."""
    return {
        name: value
        for name, value in _safe_child_env().items()
        if name in _KEPT_ENV or name.startswith(_KEPT_ENV_PREFIXES)
    }


def _left_out() -> list[str]:
    """Name what :func:`docker_env` leaves out, for the calls that build their own environment."""
    kept = docker_env()
    return [name for name in os.environ if name not in kept]


def image_state(name: str, *, docker_bin: str = "docker") -> bool:
    """Say whether a local image of that name is there; raise when Docker does not answer."""
    found = _run_docker_text(
        [docker_bin, "image", "inspect", "--format", "{{json .Id}}", "--", name],
        env=docker_env(),
        timeout=_INSPECT_TIMEOUT_SECONDS,
    )
    if found.ok:
        return True
    if found.missing("no such image"):
        return False
    raise TerminalBenchPrepareError(f"the local images cannot be listed: {found.detail()}")


def _tail(text: str) -> list[str]:
    """Return the last lines of an output, each one cut to a sensible length."""
    lines = [line.rstrip() for line in text.splitlines() if line.strip()][-_SHOWN_LINES:]
    return [line if len(line) <= _MAX_LINE else line[: _MAX_LINE - 3] + "..." for line in lines]


@dataclass(frozen=True)
class _Ran:
    returncode: int | None
    output: str = ""
    timed_out: bool = False
    error: str | None = None


def _take_pending_signals(numbers: Sequence[int], received: list[int]) -> bool:
    """Move blocked pending signals for ``numbers`` into ``received``; say if supported."""
    pending = getattr(signal, "sigpending", None)
    sigwait = getattr(signal, "sigwait", None)
    if pending is None or sigwait is None:
        return False
    wanted = set(numbers)
    while True:
        waiting = [int(number) for number in pending() if int(number) in wanted]
        if not waiting:
            return True
        for number in waiting:
            try:
                sigwait({number})
            except (OSError, ValueError):
                return True
            received.append(number)


@contextmanager
def _defer_interrupts() -> Iterator[list[int]]:
    """Hold SIGINT and SIGTERM until the block ends, then restore both handlers.

    Signals are blocked while the handlers are swapped and restored, so a signal that
    arrives at either moment is not lost and does not cut the block short.
    """
    received: list[int] = []
    if threading.current_thread() is not threading.main_thread():
        yield received
        return

    def hold(signum: int, frame: Any) -> None:
        received.append(signum)

    numbers = (signal.SIGINT, signal.SIGTERM)
    old_mask = signal.pthread_sigmask(signal.SIG_BLOCK, numbers)
    previous: dict[int, Any] = {}
    restored = False
    try:
        for number in numbers:
            handler = signal.getsignal(number)
            if handler == signal.SIG_IGN:
                continue
            previous[number] = handler
            signal.signal(number, hold)
        signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)
        try:
            yield received
        finally:
            signal.pthread_sigmask(signal.SIG_BLOCK, numbers)
            installed = tuple(previous)
            if not _take_pending_signals(installed, received):
                signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)
                signal.pthread_sigmask(signal.SIG_BLOCK, numbers)
            for number, handler in previous.items():
                signal.signal(number, handler)
            restored = True
            _take_pending_signals(installed, received)
    finally:
        if not restored:
            signal.pthread_sigmask(signal.SIG_BLOCK, numbers)
            for number, handler in previous.items():
                signal.signal(number, handler)
            _take_pending_signals(tuple(previous), received)
        try:
            signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)
        except PrepareTerminated:
            received.append(signal.SIGTERM)
        except KeyboardInterrupt:
            received.append(signal.SIGINT)


def _interruption_for(number: int) -> KeyboardInterrupt:
    return PrepareTerminated() if number == signal.SIGTERM else KeyboardInterrupt()


def _close_output(process: subprocess.Popen[bytes]) -> None:
    for stream in (process.stdin, process.stdout, process.stderr):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


def _stop_and_collect(
    process: subprocess.Popen[bytes],
) -> tuple[bytes, bool, list[int]]:
    """Stop the process group without being cut, then wait for its output only briefly."""
    output = b""
    with _defer_interrupts() as received:
        gone = stop_process_group(process.pid, timeout=_STOP_TIMEOUT_SECONDS, leader=process)
        if gone:
            try:
                output, _ = process.communicate(timeout=_STOP_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                gone = False
    return output, gone, received


def _run_group(args: Sequence[str], *, timeout: float) -> _Ran:
    """Run ``docker`` in a process group of its own; end the whole group when it must stop.

    At a timeout the group is ended and the result says so; at Ctrl-C or SIGTERM it is ended and
    the interruption goes on, once nothing of the group is left.
    """
    try:
        process = subprocess.Popen(
            list(args),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=docker_env(),
            start_new_session=True,
        )
    except OSError as exc:
        return _Ran(None, error=str(exc))
    try:
        output, _ = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        output, gone, received = _stop_and_collect(process)
        if not gone:
            _close_output(process)
            raise TerminalBenchPrepareError(
                f"docker (process group {process.pid}) timed out and could not be ended"
            ) from None
        if received:
            raise _interruption_for(received[-1])
        return _Ran(None, output.decode("utf-8", "replace"), timed_out=True)
    except BaseException:
        _, gone, received = _stop_and_collect(process)
        if not gone:
            _close_output(process)
            raise TerminalBenchPrepareError(
                f"docker (process group {process.pid}) was interrupted and could not be ended"
            ) from None
        if received:
            raise _interruption_for(received[-1])
        raise
    return _Ran(process.returncode, output.decode("utf-8", "replace"))


def _command(spec: ImageSpec, platform: str, docker_bin: str) -> list[str]:
    if spec.pull is not None:
        return [docker_bin, "pull", "--platform", platform, spec.pull]
    assert spec.context is not None and spec.dockerfile is not None
    args = [docker_bin, "build", "--platform", platform, "--tag", spec.name]
    args += ["--file", str(spec.dockerfile)]
    for name, value in spec.build_args:
        args += ["--build-arg", f"{name}={value}"]
    if spec.target is not None:
        args += ["--target", spec.target]
    if spec.no_cache:
        args.append("--no-cache")
    return [*args, str(spec.context)]


def _make(spec: ImageSpec, *, platform: str, docker_bin: str) -> str | None:
    """Build or pull one image; return why it failed, or None."""
    result = _run_group(_command(spec, platform, docker_bin), timeout=spec.timeout)
    if result.error:
        return f"docker {spec.action} did not start: {result.error}"
    if result.timed_out:
        return f"docker {spec.action} timed out after {spec.timeout:g} seconds"
    if result.returncode == 0:
        return None
    reason = f"docker {spec.action} exited {result.returncode}"
    if spec.role == ROLE_VERIFIER:
        # The output of its build may quote the tests.
        return reason
    lines = _tail(result.output)
    return reason + "".join(f"\n    | {line}" for line in lines)


@contextmanager
def _sigterm_interrupts() -> Iterator[None]:
    """Let SIGTERM interrupt like Ctrl-C while images are made."""

    def interrupt(signum: int, frame: Any) -> None:
        raise PrepareTerminated

    if threading.current_thread() is not threading.main_thread():
        yield
        return
    numbers = (signal.SIGINT, signal.SIGTERM)
    old_mask = signal.pthread_sigmask(signal.SIG_BLOCK, numbers)
    previous: Any = None
    try:
        handler = signal.getsignal(signal.SIGTERM)
        if handler != signal.SIG_IGN:
            previous = handler
            signal.signal(signal.SIGTERM, interrupt)
        signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_BLOCK, numbers)
        try:
            if previous is not None:
                signal.signal(signal.SIGTERM, previous)
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)


def _folder_fingerprint(folder: Path) -> tuple[tuple[str, int, int, int, int, int, int], ...]:
    """Return the metadata of every entry of a task folder, without reading any content.

    No link is followed and the task's ``solution/`` folder is not entered.  A change that is
    undone before the build returns still changes at least one entry's time.
    """
    entries: list[tuple[str, int, int, int, int, int, int]] = []

    def visit(path: Path, relative: str) -> None:
        try:
            info = os.lstat(path)
        except OSError:
            return
        entries.append(
            (
                relative,
                stat.S_IFMT(info.st_mode),
                stat.S_IMODE(info.st_mode),
                info.st_ino,
                info.st_size,
                info.st_mtime_ns,
                info.st_ctime_ns,
            )
        )
        if not stat.S_ISDIR(info.st_mode):
            return
        try:
            with os.scandir(path) as children:
                names = sorted(child.name for child in children)
        except OSError:
            return
        for name in names:
            if relative == "" and name.casefold() == "solution":
                continue
            visit(path / name, name if relative == "" else f"{relative}/{name}")

    visit(folder, "")
    entries.sort(key=lambda entry: entry[0])
    return tuple(entries)


def _folder_changed(
    folder: Path | None, before: tuple[tuple[str, int, int, int, int, int, int], ...] | None
) -> bool:
    return folder is not None and before is not None and _folder_fingerprint(folder) != before


def _note_folder_change(
    report: PrepareReport,
    task_id: str,
    made: Sequence[str],
    progress: Callable[[str], None] | None = None,
) -> None:
    change = "the task folder changed while it was built"
    earlier = report.failed.get(task_id)
    report.failed[task_id] = change if earlier is None else f"{earlier}; {change}"
    listed = ", ".join(made) or "none"
    report.stopped = (
        "--tasks-dir changed while it was built; these images may hold another "
        f"content and should be removed (docker image rm): {listed}"
    )
    if progress is not None:
        try:
            progress(
                f"{task_id}: {change}; these images may hold another content and should be "
                f"removed (docker image rm): {listed}"
            )
        except Exception:
            pass


def prepare_images(
    plans: Mapping[str, TaskPlan],
    *,
    platform: str,
    commit: str,
    read_commit: Callable[[], str],
    docker_bin: str = "docker",
    progress: Callable[[str], None] = lambda message: None,
) -> PrepareReport:
    """Make every image of every task that is not there yet; go on after a failed task.

    ``read_commit`` returns the commit of the checkout, which must stay ``commit`` while a task
    is built; when it changes, the run stops and names what was built after the change.
    """
    report = PrepareReport()
    done: set[str] = set()
    with _sigterm_interrupts():
        for task_id, plan in plans.items():
            if read_commit() != commit:
                report.stopped = f"--tasks-dir is no longer at commit {commit}; nothing was built"
                report.failed[task_id] = "the commit of --tasks-dir changed"
                return report
            folder = plan.folder
            before = _folder_fingerprint(folder) if folder is not None else None
            built_before = len(report.built)
            try:
                made = _prepare_task(task_id, plan, report, done, platform, docker_bin, progress)
            except BaseException:
                if _folder_changed(folder, before):
                    _note_folder_change(report, task_id, report.built[built_before:], progress)
                raise
            if read_commit() != commit:
                report.failed[task_id] = "the commit of --tasks-dir changed while it was built"
                listed = ", ".join(made) or "none"
                report.stopped = (
                    f"--tasks-dir is no longer at commit {commit}; these images may hold another "
                    f"content and should be removed (docker image rm): {listed}"
                )
                return report
            if _folder_changed(folder, before):
                _note_folder_change(report, task_id, made, progress)
                return report
    return report


def _prepare_task(
    task_id: str,
    plan: TaskPlan,
    report: PrepareReport,
    done: set[str],
    platform: str,
    docker_bin: str,
    progress: Callable[[str], None],
) -> list[str]:
    """Make the images of one task; return the names of those it built."""
    made: list[str] = []
    for spec in plan.specs:
        if spec.name not in done:
            if image_state(spec.name, docker_bin=docker_bin):
                report.present.append(spec.name)
            else:
                progress(f"{task_id}: {spec.action} {spec.role} as {spec.name}")
                reason = _make(spec, platform=platform, docker_bin=docker_bin)
                if reason is not None:
                    report.failed[task_id] = f"{spec.role}: {reason}"
                    return made
                (report.pulled if spec.pull else report.built).append(spec.name)
                if spec.pull is None:
                    made.append(spec.name)
            done.add(spec.name)
        try:
            _pin(spec.name, platform, docker_bin)
        except RunnerError as exc:
            # It is left as it is: nothing is removed or made again.
            report.failed[task_id] = f"{spec.role}: {exc}"
            return made
    return made


def _pin(name: str, platform: str, docker_bin: str) -> None:
    inspect_and_pin_image(
        name, platform=platform, docker_bin=docker_bin, extra_secret_envs=_left_out()
    )


def list_images(
    plans: Mapping[str, TaskPlan], *, platform: str, docker_bin: str = "docker"
) -> list[tuple[ImageSpec, str]]:
    """Return each image with what a run would do to it, without building or pulling."""
    seen: dict[str, str] = {}
    result: list[tuple[ImageSpec, str]] = []
    for plan in plans.values():
        for spec in plan.specs:
            if spec.name not in seen:
                action = spec.action
                if image_state(spec.name, docker_bin=docker_bin):
                    try:
                        _pin(spec.name, platform, docker_bin)
                        action = ACTION_PRESENT
                    except RunnerError:
                        action = ACTION_OTHER_PLATFORM
                seen[spec.name] = action
            result.append((spec, seen[spec.name]))
    return result


def describe(spec: ImageSpec, action: str, tasks_dir: Path) -> str:
    """One line of the list: task, role, what happens, name and where a build comes from."""
    source = spec.pull or ""
    if spec.context is not None:
        source = os.path.relpath(spec.context, tasks_dir)
    return "\t".join((spec.task_id, spec.role, action, spec.name, source))


def count(actions: Iterable[str]) -> dict[str, int]:
    values = list(actions)
    names = (ACTION_BUILD, ACTION_PULL, ACTION_PRESENT, ACTION_OTHER_PLATFORM)
    return {name: values.count(name) for name in names}


def failures(report: PrepareReport, problems: Sequence[str]) -> list[str]:
    return sorted([*problems, *(f"{task}: {reason}" for task, reason in report.failed.items())])


__all__ = [
    "ACTION_BUILD",
    "ACTION_OTHER_PLATFORM",
    "ACTION_PRESENT",
    "ACTION_PULL",
    "IMAGE_REPOSITORY",
    "ROLE_MAIN",
    "ROLE_VERIFIER",
    "SERVICE_ROLE_PREFIX",
    "VERSION",
    "ImageSpec",
    "PrepareReport",
    "PrepareTerminated",
    "TaskPlan",
    "TerminalBenchPrepareError",
    "count",
    "describe",
    "failures",
    "image_state",
    "list_images",
    "local_image_name",
    "plan_task",
    "prepare_images",
]
