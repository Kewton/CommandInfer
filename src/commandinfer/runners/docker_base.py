"""Docker multi-layer isolation executor for the zero-trust job queue (Issue #91).

This module implements part 2 of #53: the building blocks that run one agent
attempt inside a hardened Docker container and verify the resulting patch in a
second, network-less container.  It deliberately does not wire the default
runner registry (part 3, #92, does that).

Security invariants implemented here:

- the local image is pinned by its immutable ``.Id`` through
  ``docker image inspect``; nothing is ever pulled;
- every container is created with ``--pull=never --no-healthcheck
  --entrypoint /bin/sh``, resource limits, ``--cap-drop=ALL`` and
  ``no-new-privileges``;
- the edit container lives on a per-attempt ``--internal`` network and only
  the authenticated proxy sidecar is attached to it;
- the container starts idle; only after its real IP is known, a proxy token is
  registered, and ``stats.json`` shows that the token generation is loaded does
  ``docker exec`` run the agent;
- the token is passed with a value-less ``-e`` (its value comes from the
  ``docker exec`` client environment) and is never written to disk, argv,
  container config or runner metadata;
- patch extraction runs ``git`` inside the edit container with
  ``core.fsmonitor=false``, ``core.hooksPath=/dev/null`` and
  ``safe.directory``; extraction failure raises instead of returning an empty
  patch;
- token revocation and stats finalization always run, counters are ``None``
  instead of fabricated zeros when stats are missing, and every cleanup step
  has its own timeout and continues after a partial failure;
- independent Verify runs in a fresh clone of ``base_sha`` with only the
  quarantined patch, in a new ``--network none`` container of the same pinned
  image with the same limits and no keys or tokens.
"""

from __future__ import annotations

import fcntl
import ipaddress
import json
import math
import os
import re
import secrets
import signal
import socket
import socketserver
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlsplit

from commandinfer import package_proxy, vllm_proxy
from commandinfer.adapters.base import Invocation
from commandinfer.jobqueue.apply import (
    MAX_PATCH_BYTES,
    PatchInspectionError,
    inspect_patch_bytes,
)
from commandinfer.jobqueue.lock import sanitized_child_environment
from commandinfer.jobqueue.policy import kev_enabled_from_env
from commandinfer.providers.registry import child_secret_env_names
from commandinfer.runners.base import (
    AUDIT_COUNTER_FIELDS,
    OPTIONAL_ATTEMPT_FIELDS,
    CONTAINER_EVENTS_PATH,
    CONTAINER_WORKDIR,
    AgentExecution,
    ExecutionRequest,
    PatchExtractionError,
    RunnerExecutionError,
    RunnerUnavailableError,
    VerifyExecution,
)
from commandinfer.runners.local_repo import (
    CONTEXT_BUDGET_ENV_NAME,
    JOB_OVERRIDABLE_ENV_NAMES,
    MODEL_ENV_NAME,
    _remove_path,
)

FULL_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
IMAGE_ID_RE = re.compile(r"^sha256:[0-9a-f]{64}$")

MANAGED_BY_LABEL = "managed_by=commandinfer"
QUEUE_MODE_LABEL = "commandinfer.mode=queue"
OWNERSHIP_LABEL_KEY = "commandinfer.ownership"
ROLE_LABEL_KEY = "commandinfer.role"
LABEL_KEYS = frozenset({"managed_by", OWNERSHIP_LABEL_KEY})

AGENT_BIN_CONTAINER_DIR = "/opt/commandinfer/agent"
CONFIG_CONTAINER_DIR = "/run/commandinfer/config"
OUT_CONTAINER_DIR = "/out"

DEFAULT_PROBE_IMAGE = "python:3.12-slim"
TOKEN_ENV_NAMES = ("COMMANDINFER_API_KEY", "OPENAI_API_KEY")

EXCLUDED_DIR_NAMES = frozenset(
    {
        ".commandagent",
        ".hypothesis",
        ".mypy_cache",
        ".nox",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        ".venv",
        "__pycache__",
        "htmlcov",
        "node_modules",
        "venv",
    }
)
EXCLUDED_FILE_NAMES = frozenset({".coverage"})
EXCLUDED_SUFFIXES = (".pyc", ".pyo")

_SENSITIVE_ENV_SUFFIXES = (
    "_API_KEY",
    "_CREDENTIAL",
    "_CREDENTIALS",
    "_PASSWORD",
    "_SECRET",
    "_TOKEN",
)
_UNSUPPORTED_GATEWAY_MARKERS = (
    "gateway_mode_ipv4",
    "gateway_mode_ipv6",
    "unknown option",
    "unknown flag",
    "invalid option",
    "invalid argument",
    "not supported",
    "unsupported",
    "failed to parse",
)

PROBE_SCRIPT = r"""
import json
import socket
import sys

args = json.loads(sys.argv[1])


def tcp_reachable(host, port, timeout=1.0):
    if not host or not port:
        return False
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def dns_resolves(host):
    try:
        socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
        return True
    except OSError:
        return False


host_port = int(args["host_port"])
proxy_host = str(args["proxy_host"])
proxy_port = int(args["proxy_port"])
other_target = args.get("other_attempt_target")
other_reachable = True
if isinstance(other_target, str) and ":" in other_target:
    other_host, _, other_port = other_target.rpartition(":")
    other_reachable = tcp_reachable(other_host, other_port)
result = {
    "host_gateway_reachable": tcp_reachable(args.get("gateway_ip"), host_port),
    "host_docker_internal_reachable": dns_resolves("host.docker.internal")
    and tcp_reachable("host.docker.internal", host_port),
    "external_dns_resolved": dns_resolves(str(args.get("dns_name", "example.com"))),
    "external_ip_reachable": tcp_reachable(
        str(args.get("external_host", "1.1.1.1")), int(args.get("external_port", 443))
    ),
    "proxy_reachable": tcp_reachable(proxy_host, proxy_port),
    "other_attempt_reachable": other_reachable,
}
print(json.dumps(result))
""".strip()

_REQUIRED_PROBE_KEYS = (
    "host_gateway_reachable",
    "host_docker_internal_reachable",
    "external_dns_resolved",
    "external_ip_reachable",
    "proxy_reachable",
    "other_attempt_reachable",
)

PREFLIGHT_LISTENER_PORT = 18080
_PREFLIGHT_LISTENER_SCRIPT = (
    "import socket\n"
    "s=socket.socket(socket.AF_INET,socket.SOCK_STREAM)\n"
    "s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)\n"
    's.bind(("0.0.0.0",' + str(PREFLIGHT_LISTENER_PORT) + "))\n"
    "s.listen(16)\n"
    "while True:\n"
    "    c,_=s.accept()\n"
    "    try:\n"
    '        c.sendall(b"listener")\n'
    "    except OSError:\n"
    "        pass\n"
    "    finally:\n"
    "        c.close()\n"
)
_PREFLIGHT_LISTENER_SHELL_COMMAND = f"python3 -u -c '{_PREFLIGHT_LISTENER_SCRIPT}'"
_PREFLIGHT_READY_SCRIPT = (
    'import socket; socket.create_connection(("127.0.0.1", '
    + str(PREFLIGHT_LISTENER_PORT)
    + "), 1).close()"
)


def _truncate(text: str, limit: int = 240) -> str:
    cleaned = " ".join(str(text).split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3] + "..."


def _truncate_utf8(text: str, limit_bytes: int) -> str:
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= limit_bytes:
        return encoded.decode("utf-8")
    return encoded[:limit_bytes].decode("utf-8", errors="ignore")


def _safe_child_env(
    extra_secret_envs: Iterable[str] = (),
    *,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return a child environment with provider secrets, tokens and GIT_* stripped."""
    env = sanitized_child_environment(base_env)
    secret_names = set(child_secret_env_names(tuple(extra_secret_envs)))
    secret_names.update({"RUNPOD_API_KEY", "HF_TOKEN"})
    # child_secret_env_names() keeps COMMANDINFER_* names; an explicitly named
    # secret is never needed by a docker or git child, whatever its prefix.
    secret_names.update(_sanitize_extra_secret_names(extra_secret_envs))
    for key in list(env):
        if key in secret_names or key.upper().endswith(_SENSITIVE_ENV_SUFFIXES):
            env.pop(key, None)
    if not kev_enabled_from_env(env):
        for key in list(env):
            if key.startswith("KEV_"):
                env.pop(key, None)
    return env


def _sanitize_extra_secret_names(extra_secret_envs: Iterable[str]) -> tuple[str, ...]:
    names: list[str] = []
    for name in extra_secret_envs:
        if isinstance(name, str) and name and name not in names:
            names.append(name)
    return tuple(names)


@dataclass(frozen=True)
class DockerIsolationConfig:
    """Defaults and timeouts for the Docker isolation executor."""

    docker_bin: str = "docker"
    memory: str = "4g"
    cpus: float = 2.0
    pids_limit: int = 256
    register_timeout_s: float = 5.0
    stats_timeout_s: float = 10.0
    cleanup_timeout_s: float = 15.0
    disable_ipv6: bool = True
    default_task_image: str | None = None
    edit_timeout_s: float = 1800.0
    verify_timeout_s: float = 300.0
    git_timeout_s: float = 120.0
    gateway_mode_ipv4_isolated: bool = True
    max_patch_bytes: int = MAX_PATCH_BYTES
    max_log_bytes: int = 1024 * 1024
    model_name: str | None = None
    context_budget: int | None = None

    def __post_init__(self) -> None:
        if self.model_name is not None and (
            not isinstance(self.model_name, str) or not self.model_name.strip()
        ):
            raise ValueError("model_name must be a non-empty string or None")
        if self.context_budget is not None and (
            isinstance(self.context_budget, bool)
            or not isinstance(self.context_budget, int)
            or self.context_budget <= 0
        ):
            raise ValueError("context_budget must be a positive integer or None")
        if not isinstance(self.docker_bin, str) or not self.docker_bin.strip():
            raise ValueError("docker_bin must be a non-empty string")
        if not isinstance(self.memory, str) or not self.memory.strip():
            raise ValueError("memory must be a non-empty string")
        if (
            isinstance(self.pids_limit, bool)
            or not isinstance(self.pids_limit, int)
            or self.pids_limit <= 0
        ):
            raise ValueError("pids_limit must be a positive integer")
        if (
            isinstance(self.cpus, bool)
            or not isinstance(self.cpus, (int, float))
            or not math.isfinite(float(self.cpus))
            or float(self.cpus) <= 0
        ):
            raise ValueError("cpus must be a positive finite number")
        for label in (
            "register_timeout_s",
            "stats_timeout_s",
            "cleanup_timeout_s",
            "edit_timeout_s",
            "verify_timeout_s",
            "git_timeout_s",
        ):
            value = getattr(self, label)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) <= 0
            ):
                raise ValueError(f"{label} must be a positive finite number")
        if self.default_task_image is not None and (
            not isinstance(self.default_task_image, str) or not self.default_task_image.strip()
        ):
            raise ValueError("default_task_image must be a non-empty string or None")
        if (
            isinstance(self.max_patch_bytes, bool)
            or not isinstance(self.max_patch_bytes, int)
            or self.max_patch_bytes <= 0
        ):
            raise ValueError("max_patch_bytes must be a positive integer")
        if (
            isinstance(self.max_log_bytes, bool)
            or not isinstance(self.max_log_bytes, int)
            or self.max_log_bytes <= 0
        ):
            raise ValueError("max_log_bytes must be a positive integer")


@dataclass(frozen=True)
class PinnedImage:
    """A local Docker image pinned by its immutable ``.Id``."""

    image_ref: str
    image_id: str
    architecture: str
    os: str

    @property
    def digest(self) -> str:
        return self.image_id

    @property
    def id(self) -> str:
        return self.image_id

    @property
    def platform(self) -> str:
        return f"{self.os}/{self.architecture}"


@dataclass(frozen=True)
class ContainerMount:
    """One bind mount into a task or verify container."""

    source: Path
    target: str
    read_only: bool = True

    def argv_value(self) -> str:
        suffix = ":ro" if self.read_only else ""
        return f"{self.source}:{self.target}{suffix}"


@dataclass(frozen=True)
class AgentAssets:
    """How the agent binary and its configuration reach the edit container."""

    container_argv: tuple[str, ...]
    mounts: tuple[ContainerMount, ...]
    config_files: Mapping[str, str]
    agent_bin_mode: str
    agent_config_mode: str
    config_container_dir: str = CONFIG_CONTAINER_DIR


@dataclass(frozen=True)
class IsolationPreflight:
    """Result of a successful fail-closed strict isolation preflight."""

    method: str
    gateway_mode_ipv4_isolated: bool
    probe: Mapping[str, Any] | None = None

    @property
    def ok(self) -> bool:
        return True


@dataclass(frozen=True)
class _DockerResult:
    returncode: int | None
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    def detail(self) -> str:
        if self.error:
            return self.error
        text = self.stderr.strip() or self.stdout.strip()
        if self.timed_out:
            return "docker command timed out"
        if text:
            return _truncate(text)
        if self.returncode is not None:
            return f"exit status {self.returncode}"
        return "docker command failed"

    def missing(self, *markers: str) -> bool:
        lower = self.stderr.lower()
        return any(marker in lower for marker in markers)


@dataclass(frozen=True)
class _StreamResult:
    returncode: int | None
    stdout: bytes
    stderr: bytes
    timed_out: bool = False
    truncated: bool = False
    error: str | None = None


class AttemptInterruptedError(RuntimeError):
    """The drain is stopping, so this attempt was cut before it finished.

    Deliberately not a ``RunnerExecutionError``: a runner turns those into the
    result of a finished attempt, and an interrupted one has no result.
    """


class _ExecCanceller:
    """Kills the running ``docker exec`` clients and refuses new ones."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._processes: set[subprocess.Popen[bytes]] = set()
        self._cancelled = False

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def raise_if_cancelled(self) -> None:
        if self._cancelled:
            raise AttemptInterruptedError("attempt interrupted by the drain")

    @staticmethod
    def _kill(process: subprocess.Popen[bytes]) -> None:
        try:
            process.kill()
        except OSError:
            pass

    def add(self, process: subprocess.Popen[bytes]) -> None:
        with self._lock:
            self._processes.add(process)
            if self._cancelled:
                self._kill(process)

    def discard(self, process: subprocess.Popen[bytes]) -> None:
        with self._lock:
            self._processes.discard(process)

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            for process in self._processes:
                self._kill(process)


def _run_docker_text(
    args: Sequence[str],
    *,
    env: Mapping[str, str],
    timeout: float,
) -> _DockerResult:
    try:
        completed = subprocess.run(
            list(args),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env=dict(env),
            shell=False,
            # A terminal's Ctrl-C must not cut a cleanup command half way.
            start_new_session=True,
        )
    except subprocess.TimeoutExpired:
        return _DockerResult(None, timed_out=True)
    except OSError as exc:
        return _DockerResult(None, error=str(exc))
    return _DockerResult(
        completed.returncode,
        completed.stdout or "",
        completed.stderr or "",
    )


def _read_stream(
    stream: Any,
    limit: int,
    sink: list[bytes],
    truncated_flag: list[bool],
) -> None:
    chunks: list[bytes] = []
    total = 0
    truncated = False
    try:
        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            if total < limit:
                take = chunk[: limit - total]
                chunks.append(take)
                total += len(take)
                if len(take) < len(chunk):
                    truncated = True
            else:
                truncated = True
    except OSError:
        pass
    finally:
        try:
            stream.close()
        except OSError:
            pass
    sink.append(b"".join(chunks))
    truncated_flag.append(truncated)


def _run_streaming(
    argv: Sequence[str],
    *,
    env: Mapping[str, str],
    timeout: float,
    input_bytes: bytes | None = None,
    max_stdout: int,
    max_stderr: int = 65536,
    merge_stderr: bool = False,
    canceller: _ExecCanceller | None = None,
) -> _StreamResult:
    try:
        proc = subprocess.Popen(
            list(argv),
            stdin=subprocess.PIPE if input_bytes is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT if merge_stderr else subprocess.PIPE,
            env=dict(env),
            shell=False,
            # A terminal's Ctrl-C must not look like the command's own failure; the
            # canceller, or the finally below, stops it instead.
            start_new_session=True,
        )
    except OSError as exc:
        return _StreamResult(None, b"", b"", error=str(exc))
    if canceller is not None:
        canceller.add(proc)
    out_chunks: list[bytes] = []
    out_truncated: list[bool] = []
    err_chunks: list[bytes] = []
    err_truncated: list[bool] = []
    threads: list[threading.Thread] = []
    stdout_reader = threading.Thread(
        target=_read_stream,
        args=(proc.stdout, max_stdout, out_chunks, out_truncated),
        daemon=True,
    )
    stdout_reader.start()
    threads.append(stdout_reader)
    if not merge_stderr and proc.stderr is not None:
        stderr_reader = threading.Thread(
            target=_read_stream,
            args=(proc.stderr, max_stderr, err_chunks, err_truncated),
            daemon=True,
        )
        stderr_reader.start()
        threads.append(stderr_reader)
    if input_bytes is not None and proc.stdin is not None:
        try:
            proc.stdin.write(input_bytes)
            proc.stdin.close()
        except OSError:
            pass
    timed_out = False
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass
    finally:
        if canceller is not None:
            canceller.discard(proc)
        if proc.poll() is None:
            _ExecCanceller._kill(proc)
    for thread in threads:
        thread.join(timeout=5.0)
    return _StreamResult(
        proc.returncode,
        out_chunks[0] if out_chunks else b"",
        err_chunks[0] if err_chunks else b"",
        timed_out=timed_out,
        truncated=bool(
            (out_truncated[0] if out_truncated else False)
            or (err_truncated[0] if err_truncated else False)
        ),
    )


def _remove_path_with_timeout(path: Path, timeout: float) -> bool:
    try:
        os.lstat(path)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    outcome: list[bool] = []

    def _worker() -> None:
        try:
            _remove_path(path)
        except Exception:
            outcome.append(False)
        else:
            outcome.append(True)

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    thread.join(timeout)
    return bool(outcome and outcome[0])


def _write_private_file_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    os.chmod(path.parent, 0o700)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb", closefd=True) as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def _normalize_platform_arch(value: str) -> str:
    raw = value.strip().lower().split("/")[-1]
    aliases = {
        "amd64": "amd64",
        "x86_64": "amd64",
        "x86-64": "amd64",
        "x64": "amd64",
        "arm64": "arm64",
        "aarch64": "arm64",
        "arm64v8": "arm64",
    }
    return aliases.get(raw, raw)


def _normalize_platform(value: str) -> tuple[str | None, str]:
    if not isinstance(value, str) or not value.strip():
        raise RunnerUnavailableError("platform must be a non-empty string")
    parts = [part.strip().lower() for part in value.strip().split("/") if part.strip()]
    if len(parts) == 1:
        return None, _normalize_platform_arch(parts[0])
    if len(parts) >= 2:
        return parts[0], _normalize_platform_arch(parts[1])
    raise RunnerUnavailableError(f"invalid platform {value!r}")


def _parse_image_inspect_output(stdout: str, image_ref: str) -> dict[str, Any]:
    data: Any
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    if not lines:
        raise RunnerUnavailableError(f"docker image inspect returned no data for {image_ref!r}")
    try:
        data = json.loads(lines[0])
    except ValueError:
        raise RunnerUnavailableError(
            f"docker image inspect returned invalid JSON for {image_ref!r}"
        ) from None
    if isinstance(data, list):
        if not data:
            raise RunnerUnavailableError(
                f"docker image inspect returned no image for {image_ref!r}"
            )
        data = data[0]
    if not isinstance(data, dict):
        raise RunnerUnavailableError(
            f"docker image inspect returned an unexpected value for {image_ref!r}"
        )
    return data


def inspect_and_pin_image(
    image_ref: str,
    *,
    platform: str | None = None,
    docker_bin: str = "docker",
    expected_digest: str | None = None,
    timeout: float = 30.0,
    extra_secret_envs: Iterable[str] = (),
) -> PinnedImage:
    """Inspect a local image and pin its immutable ``.Id``.

    Only ``docker image inspect`` is used; the image is never pulled.  A
    missing image, an invalid id, a platform mismatch or a digest mismatch is
    refused before any container is created.
    """
    if not isinstance(image_ref, str) or not image_ref.strip():
        raise RunnerUnavailableError("image reference must be a non-empty string")
    ref = image_ref.strip()
    if ref.startswith("-"):
        raise RunnerUnavailableError(f"image reference {ref!r} must not start with '-'")
    if not isinstance(docker_bin, str) or not docker_bin.strip():
        raise RunnerUnavailableError("docker_bin must be a non-empty string")
    extra_secrets = _sanitize_extra_secret_names(extra_secret_envs)
    result = _run_docker_text(
        [
            docker_bin,
            "image",
            "inspect",
            "--format",
            "{{json .}}",
            ref,
        ],
        env=_safe_child_env(extra_secrets),
        timeout=timeout,
    )
    if not result.ok:
        raise RunnerUnavailableError(
            f"local image {ref!r} is not available (no pull is attempted): {result.detail()}"
        )
    data = _parse_image_inspect_output(result.stdout, ref)
    raw_id = data.get("Id")
    architecture = data.get("Architecture")
    image_os = data.get("Os")
    if not isinstance(raw_id, str) or not IMAGE_ID_RE.fullmatch(raw_id):
        raise RunnerUnavailableError(f"image {ref!r} did not expose a valid immutable .Id")
    if not isinstance(architecture, str) or not architecture.strip():
        raise RunnerUnavailableError(f"image {ref!r} did not expose an architecture")
    if not isinstance(image_os, str) or not image_os.strip():
        raise RunnerUnavailableError(f"image {ref!r} did not expose an OS")
    normalized_arch = architecture.strip().lower()
    normalized_os = image_os.strip().lower()
    if platform is not None:
        expected_os, expected_arch = _normalize_platform(platform)
        if _normalize_platform_arch(normalized_arch) != expected_arch or (
            expected_os is not None and normalized_os != expected_os
        ):
            raise RunnerUnavailableError(
                f"local image {ref!r} is {normalized_os}/{normalized_arch}, "
                f"not the requested platform {platform!r}"
            )
    if expected_digest is not None:
        if not isinstance(expected_digest, str) or expected_digest != raw_id:
            raise RunnerUnavailableError(
                f"image {ref!r} tag moved: pinned digest {expected_digest!r} "
                f"does not match local {raw_id!r}"
            )
    return PinnedImage(
        image_ref=ref,
        image_id=raw_id,
        architecture=normalized_arch,
        os=normalized_os,
    )


def validate_elf_binary(host_path: str | os.PathLike[str], *, expected_arch: str) -> str:
    """Validate that ``host_path`` is a 64-bit ELF binary for ``expected_arch``.

    Non-ELF binaries (Mach-O, shebang scripts, unknown formats), symlinks,
    malformed headers and architecture mismatches raise
    :class:`RunnerUnavailableError` (exit code 2) before any container exists.
    """
    if not isinstance(host_path, (str, os.PathLike)):
        raise RunnerUnavailableError("agent binary path must be a path")
    raw_path = os.fspath(host_path)
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise RunnerUnavailableError("agent binary path must be non-empty")
    if not isinstance(expected_arch, str) or not expected_arch.strip():
        raise RunnerUnavailableError("expected architecture must be a non-empty string")
    normalized_expected = _normalize_platform_arch(expected_arch)
    expected_name, expected_machine = _elf_machine_for(normalized_expected)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(raw_path, flags)
    except OSError as exc:
        raise RunnerUnavailableError(
            f"cannot open agent binary {Path(raw_path).name!r}: {exc.strerror or exc}"
        ) from None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise RunnerUnavailableError("agent binary must be a regular file")
        header = b""
        while len(header) < 20:
            chunk = os.read(fd, 20 - len(header))
            if not chunk:
                break
            header += chunk
    except OSError as exc:
        raise RunnerUnavailableError(f"cannot read agent binary: {exc.strerror or exc}") from None
    finally:
        try:
            os.close(fd)
        except OSError:
            pass
    if header.startswith(b"#!"):
        raise RunnerUnavailableError("agent binary is a non-ELF script (shebang)")
    mach_o_magics = {
        b"\xcf\xfa\xed\xfe",
        b"\xfe\xed\xfa\xcf",
        b"\xce\xfa\xed\xfe",
        b"\xfe\xed\xfa\xce",
        b"\xca\xfe\xba\xbe",
        b"\xbe\xba\xfe\xca",
    }
    if header[:4] in mach_o_magics:
        raise RunnerUnavailableError("agent binary is a non-ELF Mach-O binary")
    if header[:4] != b"\x7fELF":
        raise RunnerUnavailableError("agent binary is not an ELF binary")
    if len(header) < 20:
        raise RunnerUnavailableError("agent binary has a truncated ELF header")
    ei_class = header[4]
    if ei_class != 2:
        raise RunnerUnavailableError("agent ELF binary must be 64-bit (ELFCLASS64)")
    ei_data = header[5]
    if ei_data == 1:
        endian = "<"
    elif ei_data == 2:
        endian = ">"
    else:
        raise RunnerUnavailableError("agent ELF binary has an invalid endianness marker")
    e_machine = struct.unpack(f"{endian}H", header[18:20])[0]
    if e_machine != expected_machine:
        found_name = {
            62: "x86_64",
            183: "aarch64",
        }.get(e_machine, f"e_machine={e_machine}")
        raise RunnerUnavailableError(
            f"agent ELF architecture {found_name} does not match expected {expected_name}"
        )
    return expected_name


def _elf_machine_for(arch: str) -> tuple[str, int]:
    aliases = {
        "amd64": ("x86_64", 62),
        "x86_64": ("x86_64", 62),
        "arm64": ("aarch64", 183),
        "aarch64": ("aarch64", 183),
    }
    try:
        return aliases[arch]
    except KeyError:
        raise RunnerUnavailableError(f"unsupported ELF architecture {arch!r}") from None


def _normalize_agent_path_value(value: Any, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise RunnerUnavailableError(f"{label} must be a string or null")
    stripped = value.strip()
    return stripped or None


def _validate_config_files(raw: Any) -> dict[str, str]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise RunnerUnavailableError("invocation config_files must be a mapping")
    files: dict[str, str] = {}
    for relative, content in raw.items():
        if not isinstance(relative, str) or not relative.strip():
            raise RunnerUnavailableError("config file path must be a non-empty string")
        if not isinstance(content, str):
            raise RunnerUnavailableError(f"config file {relative!r} content must be a string")
        posix = PurePosixPath(relative)
        if posix.is_absolute() or any(part in ("", ".", "..") for part in posix.parts):
            raise RunnerUnavailableError(f"config file path {relative!r} must be relative and safe")
        if "\x00" in relative:
            raise RunnerUnavailableError("config file path must not contain NUL")
        files[relative] = content
    return files


def resolve_agent_assets(
    job: Any,
    invocation: Invocation,
    pinned_image: PinnedImage,
) -> AgentAssets:
    """Resolve agent binary placement and configuration mode for one attempt."""
    if not isinstance(pinned_image, PinnedImage):
        raise RunnerUnavailableError("pinned_image must be a PinnedImage")
    argv_raw = getattr(invocation, "argv", None)
    if isinstance(argv_raw, (str, bytes, bytearray)) or not isinstance(argv_raw, Sequence):
        raise RunnerUnavailableError("invocation argv must be a sequence of strings")
    argv = tuple(argv_raw)
    if not argv or any(not isinstance(part, str) for part in argv):
        raise RunnerUnavailableError("invocation argv must contain strings")
    if not argv[0].strip():
        raise RunnerUnavailableError("invocation executable must be a non-empty string")

    bin_mode = getattr(job, "agent_bin_mode", None) or "auto"
    config_mode = getattr(job, "agent_config_mode", None) or "inject"
    if bin_mode not in ("auto", "image", "mount"):
        raise RunnerUnavailableError(f"unsupported agent_bin_mode {bin_mode!r}")
    if config_mode not in ("inject", "image", "merge"):
        raise RunnerUnavailableError(f"unsupported agent_config_mode {config_mode!r}")
    bin_path = _normalize_agent_path_value(getattr(job, "agent_bin_path", None), "agent_bin_path")
    host_path = _normalize_agent_path_value(
        getattr(job, "agent_bin_host_path", None), "agent_bin_host_path"
    )
    config_files = _validate_config_files(getattr(invocation, "config_files", None))
    if config_mode == "image" and config_files:
        raise RunnerUnavailableError(
            "agent_config_mode=image cannot inject invocation config_files"
        )

    mounts: list[ContainerMount] = []
    container_argv = argv
    use_host_binary = False
    if bin_mode == "mount":
        if host_path is None:
            raise RunnerUnavailableError("agent_bin_mode=mount requires agent_bin_host_path")
        use_host_binary = True
    elif bin_mode == "auto":
        if bin_path is None and host_path is not None:
            use_host_binary = True
    elif bin_mode == "image":
        use_host_binary = False

    if use_host_binary:
        assert host_path is not None
        source = Path(host_path).expanduser()
        if ":" in str(source):
            raise RunnerUnavailableError("agent_bin_host_path must not contain ':'")
        validate_elf_binary(source, expected_arch=pinned_image.architecture)
        source = source.resolve()
        if ":" in str(source):
            raise RunnerUnavailableError("agent_bin_host_path must not contain ':'")
        container_bin = f"{AGENT_BIN_CONTAINER_DIR}/{source.name}"
        mounts.append(ContainerMount(source=source, target=container_bin, read_only=True))
        container_argv = (container_bin, *argv[1:])
    elif bin_path is not None:
        container_argv = (bin_path, *argv[1:])

    return AgentAssets(
        container_argv=container_argv,
        mounts=tuple(mounts),
        config_files=config_files,
        agent_bin_mode=bin_mode,
        agent_config_mode=config_mode,
    )


def _canonical_ip(raw_ip: str) -> str:
    return str(ipaddress.ip_address(raw_ip))


def _attempt_stats_finalized(stats: Any, token_id: str) -> bool:
    if not isinstance(stats, Mapping):
        return False
    attempts = stats.get("attempts")
    if not isinstance(attempts, Mapping):
        return False
    attempt = attempts.get(token_id)
    return isinstance(attempt, Mapping) and attempt.get("finalized") is True


def _extract_audit_counters(
    stats: Mapping[str, Any] | None,
    token_id: str,
) -> dict[str, int | None]:
    counters: dict[str, int | None] = {name: None for name in AUDIT_COUNTER_FIELDS}
    if not isinstance(stats, Mapping):
        return counters
    attempts = stats.get("attempts")
    if not isinstance(attempts, Mapping):
        return counters
    attempt = attempts.get(token_id)
    if not isinstance(attempt, Mapping) or attempt.get("finalized") is not True:
        return counters
    for name in AUDIT_COUNTER_FIELDS:
        value = attempt.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            continue
        counters[name] = value
    return counters


def _extract_optional_counters(
    stats: Mapping[str, Any] | None,
    token_id: str,
) -> dict[str, int]:
    counters: dict[str, int] = {}
    if not isinstance(stats, Mapping):
        return counters
    attempts = stats.get("attempts")
    if not isinstance(attempts, Mapping):
        return counters
    attempt = attempts.get(token_id)
    if not isinstance(attempt, Mapping) or attempt.get("finalized") is not True:
        return counters
    for name in OPTIONAL_ATTEMPT_FIELDS:
        value = attempt.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            continue
        counters[name] = value
    return counters


@dataclass
class DrainProxySession:
    """One drain's isolated proxy sidecar plus its control/stats directories.

    All attempts of a drain share one session.  ``token_lock`` is the only lock for
    registering and revoking tokens; ``network_lock`` serializes connecting and
    disconnecting the proxy container, which Docker does not do reliably in parallel.
    """

    upstream_url: str
    api_key: str = field(default="", repr=False)
    drain_id: str | None = None
    tag: str = "queue"
    batch_id: str | None = None
    proxy_image: str = vllm_proxy.DEFAULT_PROXY_IMAGE
    proxy_alias: str = vllm_proxy.DEFAULT_PROXY_ALIAS
    listen_port: int = vllm_proxy.DEFAULT_PROXY_PORT
    config: DockerIsolationConfig = field(default_factory=DockerIsolationConfig)
    ctrl_dir: Path | None = None
    stats_dir: Path | None = None
    approved_upstream_addrs: str | Iterable[str] | None = None
    approved_kev_upstream_addrs: str | Iterable[str] | None = None
    kev_upstream_url: str | None = None
    allow_local_upstream: bool = False
    log_path: Path | None = None
    ready_timeout: float = 30.0
    host_env: Mapping[str, str] | None = None
    user_agent: str | None = None
    proxy_pids_limit: int = vllm_proxy.DEFAULT_PIDS_LIMIT
    revoke_grace_seconds: float | None = None
    extra_secret_envs: Iterable[str] = ()
    _handle: Any = field(default=None, init=False, repr=False)
    _auto_base: Path | None = field(default=None, init=False, repr=False)
    _control_dir: Path | None = field(default=None, init=False, repr=False)
    _stats_dir: Path | None = field(default=None, init=False, repr=False)
    _started: bool = field(default=False, init=False, repr=False)
    _token_lock: Any = field(
        default_factory=threading.RLock,
        init=False,
        repr=False,
        compare=False,
    )
    _network_lock: Any = field(
        default_factory=threading.Lock,
        init=False,
        repr=False,
        compare=False,
    )

    @property
    def token_lock(self) -> Any:
        return self._token_lock

    @property
    def network_lock(self) -> Any:
        return self._network_lock

    def __post_init__(self) -> None:
        self.extra_secret_envs = _sanitize_extra_secret_names(self.extra_secret_envs)

    def add_extra_secret_envs(self, names: Iterable[str]) -> None:
        """Add provider secret variable names to strip from future child processes."""
        combined = list(self.extra_secret_envs)
        for name in _sanitize_extra_secret_names(names):
            if name not in combined:
                combined.append(name)
        self.extra_secret_envs = tuple(combined)

    @property
    def handle(self) -> Any:
        return self._handle

    @property
    def control_dir(self) -> Path:
        if self._control_dir is None:
            raise RuntimeError("DrainProxySession is not started")
        return self._control_dir

    @property
    def stats_dir_actual(self) -> Path:
        if self._stats_dir is None:
            raise RuntimeError("DrainProxySession is not started")
        return self._stats_dir

    @property
    def tokens_file(self) -> Path:
        return self.control_dir / "tokens.json"

    @property
    def stats_file(self) -> Path:
        return self.stats_dir_actual / "stats.json"

    @property
    def proxy_url(self) -> str:
        if self._handle is not None:
            url = getattr(self._handle, "proxy_url", None)
            if isinstance(url, str) and url:
                return url
        return f"http://{self.proxy_alias}:{int(self.listen_port)}/v1"

    @property
    def proxy_alias_name(self) -> str:
        if self._handle is not None:
            alias = getattr(self._handle, "proxy_alias", None)
            if isinstance(alias, str) and alias:
                return alias
        return self.proxy_alias

    @property
    def proxy_container_name(self) -> str:
        if self._handle is None:
            return ""
        name = getattr(self._handle, "container_name", None)
        return name if isinstance(name, str) else ""

    def start(self) -> Any:
        if self._started:
            raise RuntimeError("DrainProxySession is already started")
        base: Path | None = None
        if self.ctrl_dir is None or self.stats_dir is None:
            base = Path(tempfile.mkdtemp(prefix="commandinfer-proxy-"))
            os.chmod(base, 0o700)
        ctrl = Path(self.ctrl_dir) if self.ctrl_dir is not None else base / "ctrl"  # type: ignore[operator]
        stats = Path(self.stats_dir) if self.stats_dir is not None else base / "stats"  # type: ignore[operator]
        vllm_proxy.ensure_proxy_control_dir(ctrl)
        vllm_proxy.ensure_proxy_stats_dir(stats)
        self._control_dir = ctrl
        self._stats_dir = stats
        self._auto_base = base
        extra_secrets = _sanitize_extra_secret_names(self.extra_secret_envs)
        host_env = (
            _safe_child_env(extra_secrets, base_env=self.host_env)
            if self.host_env is not None
            else _safe_child_env(extra_secrets)
        )
        try:
            handle = vllm_proxy.start_isolated_proxy(
                upstream_url=self.upstream_url,
                api_key=self.api_key,
                tag=self.tag,
                batch_id=self.batch_id,
                proxy_image=self.proxy_image,
                proxy_alias=self.proxy_alias,
                listen_port=self.listen_port,
                user_agent=self.user_agent,
                allow_local_upstream=self.allow_local_upstream,
                log_path=self.log_path,
                ready_timeout=self.ready_timeout,
                docker_bin=self.config.docker_bin,
                host_env=host_env,
                kev_upstream_url=self.kev_upstream_url,
                pids_limit=self.proxy_pids_limit,
                mode="queue",
                drain_id=self.drain_id,
                ctrl_dir=ctrl,
                stats_dir=stats,
                require_token_auth=True,
                approved_upstream_addrs=self.approved_upstream_addrs,
                approved_kev_upstream_addrs=self.approved_kev_upstream_addrs,
                revoke_grace_seconds=self.revoke_grace_seconds,
            )
        except BaseException:
            self._control_dir = None
            self._stats_dir = None
            if base is not None:
                _remove_path_with_timeout(base, self.config.cleanup_timeout_s)
                self._auto_base = None
            raise
        self._handle = handle
        self._started = True
        return handle

    def register_token(
        self,
        *,
        job_id: str,
        attempt: int,
        container_ip: str,
        token_id: str | None = None,
    ) -> Any:
        if not self._started:
            raise RuntimeError("DrainProxySession is not started")
        with self._token_lock:
            return vllm_proxy.register_proxy_token(
                self.tokens_file,
                job_id=str(job_id),
                attempt=int(attempt),
                container_ip=container_ip,
                token_id=token_id,
            )

    def wait_for_generation(
        self,
        generation: int,
        *,
        token_id: str,
        container_ip: str,
        timeout: float | None = None,
        poll_interval: float = 0.02,
    ) -> bool:
        if not self._started:
            raise RuntimeError("DrainProxySession is not started")
        deadline = time.monotonic() + max(
            0.0, float(self.config.register_timeout_s if timeout is None else timeout)
        )
        expected_ip = _canonical_ip(container_ip)
        interval = max(0.001, float(poll_interval))
        while True:
            data = self._read_stats_payload()
            if isinstance(data, Mapping):
                loaded = data.get("loaded_generation")
                attempts = data.get("attempts")
                if (
                    data.get("table_state") == "ok"
                    and isinstance(loaded, int)
                    and not isinstance(loaded, bool)
                    and loaded >= generation
                    and isinstance(attempts, Mapping)
                ):
                    attempt = attempts.get(token_id)
                    if isinstance(attempt, Mapping) and attempt.get("container_ip") == expected_ip:
                        return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(interval, remaining))

    def _read_stats_payload(self) -> dict[str, Any] | None:
        try:
            raw = self.stats_file.read_text(encoding="utf-8")
            parsed = json.loads(raw)
        except (OSError, ValueError):
            return None
        if not isinstance(parsed, dict):
            return None
        if parsed.get("schema_version") != vllm_proxy.STATS_SCHEMA_VERSION:
            return None
        return parsed

    def revoke_token(
        self,
        *,
        token: str | None = None,
        token_id: str | None = None,
    ) -> int:
        if not self._started:
            raise RuntimeError("DrainProxySession is not started")
        with self._token_lock:
            return vllm_proxy.revoke_proxy_token(
                self.tokens_file,
                token=token,
                token_id=token_id,
            )

    def finalize_stats(
        self,
        token_id: str,
        expected_generation: int | None,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any] | None:
        if not self._started:
            raise RuntimeError("DrainProxySession is not started")
        return vllm_proxy.wait_for_finalized_proxy_stats(
            self.stats_file,
            token_id=token_id,
            expected_generation=expected_generation,
            timeout=self.config.stats_timeout_s if timeout is None else float(timeout),
        )

    def connect_attempt_network(
        self,
        network_name: str,
        *,
        timeout: float | None = None,
    ) -> None:
        if self._handle is None:
            raise RuntimeError("DrainProxySession is not started")
        effective_timeout = self.config.cleanup_timeout_s if timeout is None else float(timeout)
        with self._network_lock:
            result = _run_docker_text(
                [
                    self.config.docker_bin,
                    "network",
                    "connect",
                    "--alias",
                    self.proxy_alias_name,
                    network_name,
                    self.proxy_container_name,
                ],
                env=_safe_child_env(self.extra_secret_envs),
                timeout=effective_timeout,
            )
        if not result.ok:
            raise RunnerExecutionError(
                f"failed to connect proxy to attempt network: {result.detail()}"
            )

    def disconnect_attempt_network(
        self,
        network_name: str,
        *,
        force: bool = True,
        timeout: float | None = None,
    ) -> bool:
        if self._handle is None:
            return False
        effective_timeout = self.config.cleanup_timeout_s if timeout is None else float(timeout)
        cmd = [self.config.docker_bin, "network", "disconnect"]
        if force:
            cmd.append("-f")
        cmd.extend([network_name, self.proxy_container_name])
        with self._network_lock:
            result = _run_docker_text(
                cmd,
                env=_safe_child_env(self.extra_secret_envs),
                timeout=effective_timeout,
            )
        return result.ok or result.missing("is not connected", "no such network")

    def remove_attempt_network(
        self,
        network_name: str,
        *,
        timeout: float | None = None,
    ) -> bool:
        effective_timeout = self.config.cleanup_timeout_s if timeout is None else float(timeout)
        result = _run_docker_text(
            [self.config.docker_bin, "network", "rm", network_name],
            env=_safe_child_env(self.extra_secret_envs),
            timeout=effective_timeout,
        )
        return result.ok or result.missing("no such network")

    def stop(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "container_removed": True,
            "network_removed": True,
            "dirs_removed": True,
        }
        handle = self._handle
        if handle is not None:
            try:
                teardown = vllm_proxy.teardown_isolated_proxy(
                    handle,
                    timeout=self.config.cleanup_timeout_s,
                )
                if isinstance(teardown, Mapping):
                    result.update(dict(teardown))
            except Exception:
                result["container_removed"] = False
                result["network_removed"] = False
        self._handle = None
        self._started = False
        if self._auto_base is not None:
            result["dirs_removed"] = _remove_path_with_timeout(
                self._auto_base, self.config.cleanup_timeout_s
            )
            self._auto_base = None
        self._control_dir = None
        self._stats_dir = None
        return result

    close = stop
    teardown = stop

    def __enter__(self) -> DrainProxySession:
        self.start()
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.stop()


PACKAGE_PROXY_ROLE = "package-proxy"
# Names the relay in the record of an attempt that uses it.
RUNNER_METADATA_PACKAGE_PROXY = "package_proxy_container"
_PACKAGE_CTRL_DIR = "/run/ci-package-ctrl"
_PACKAGE_STATUS_DIR = "/run/ci-package-status"
_PACKAGE_STOP_SECONDS = 5


def _package_proxy_files() -> dict[str, Path]:
    """Return the files of the relay by their names in ``/app``."""
    return {
        "package_proxy.py": Path(str(package_proxy.__file__)).resolve(),
        "vllm_proxy.py": Path(str(vllm_proxy.__file__)).resolve(),
    }


@dataclass
class PackageProxySession:
    """One drain's package-registry relay (Issue #147), a container beside the inference proxy.

    It holds no key: neither its environment, nor its folders, nor its command line has a
    provider key, the endpoint's key or the token of an attempt.  An attempt is known by its
    address alone, so a network whose address may still be registered is kept until the relay
    is gone: another attempt could get the same address.
    """

    proxy_image: str
    batch_id: str | None = None
    tag: str = "queue"
    max_attempts: int = package_proxy.DEFAULT_MAX_ATTEMPTS
    config: DockerIsolationConfig = field(default_factory=DockerIsolationConfig)
    ready_timeout: float = 30.0
    extra_secret_envs: Iterable[str] = ()
    _name: str = field(default="", init=False, repr=False)
    _base: Path | None = field(default=None, init=False, repr=False)
    _started: bool = field(default=False, init=False, repr=False)
    _kept_networks: set[str] = field(default_factory=set, init=False, repr=False)
    _lock: Any = field(default_factory=threading.Lock, init=False, repr=False, compare=False)
    _network_lock: Any = field(
        default_factory=threading.Lock, init=False, repr=False, compare=False
    )

    @property
    def network_lock(self) -> Any:
        return self._network_lock

    @property
    def proxy_container_name(self) -> str:
        return self._name

    @property
    def alias(self) -> str:
        return package_proxy.DEFAULT_PACKAGE_PROXY_ALIAS

    @property
    def control_dir(self) -> Path:
        return self._folder("ctrl")

    @property
    def status_dir(self) -> Path:
        return self._folder("status")

    def _folder(self, name: str) -> Path:
        if self._base is None:
            raise RunnerExecutionError("the package proxy is not started")
        return self._base / name

    def _docker(self, *args: str, timeout: float | None = None) -> _DockerResult:
        return _run_docker_text(
            [self.config.docker_bin, *args],
            env=_safe_child_env(self.extra_secret_envs),
            timeout=self.config.cleanup_timeout_s if timeout is None else timeout,
        )

    def add_extra_secret_envs(self, names: Iterable[str]) -> None:
        self.extra_secret_envs = _sanitize_extra_secret_names([*self.extra_secret_envs, *names])

    def _create_arguments(self) -> list[str]:
        """Return the hardening of the inference proxy, without any key and without a port."""
        labels = [
            vllm_proxy.MANAGED_BY_LABEL,
            vllm_proxy.build_docker_mode_label("queue"),
            f"{ROLE_LABEL_KEY}={PACKAGE_PROXY_ROLE}",
        ]
        if self.batch_id:
            labels.append(f"{vllm_proxy.DOCKER_BATCH_LABEL}={self.batch_id}")
        limits = package_proxy.container_limits(self.max_attempts)
        owner = vllm_proxy._resolve_mount_owner([self.control_dir, self.status_dir])
        assert owner is not None
        command = ["create", "--pull=never", "--name", self._name, "--network", "bridge"]
        for label in labels:
            command += ["--label", label]
        command += ["--cap-drop=ALL", "--read-only", "--security-opt", "no-new-privileges:true"]
        command += ["--memory", f"{limits['memory_mb']}m"]
        command += ["--pids-limit", str(limits["pids_limit"]), "--user", f"{owner[0]}:{owner[1]}"]
        command += ["-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "PYTHONUNBUFFERED=1"]
        command += ["-v", f"{self.control_dir.resolve()}:{_PACKAGE_CTRL_DIR}:ro"]
        command += ["-v", f"{self.status_dir.resolve()}:{_PACKAGE_STATUS_DIR}:rw"]
        for name, path in _package_proxy_files().items():
            command += ["-v", f"{path}:/app/{name}:ro"]
        command += [self.proxy_image, "python3", "-B", "-u", "/app/package_proxy.py"]
        command += ["--ctrl-dir", _PACKAGE_CTRL_DIR, "--status-dir", _PACKAGE_STATUS_DIR]
        command += ["--allowed-hosts", self.alias, "--max-attempts", str(self.max_attempts)]
        return command

    def start(self) -> None:
        """Start the relay from a local image; a failure leaves the rest to :meth:`stop`."""
        if self._name:
            raise RuntimeError("PackageProxySession is already started")
        self._base = Path(tempfile.mkdtemp(prefix="commandinfer-package-proxy-"))
        package_proxy.initialize_control_dir(self.control_dir)
        vllm_proxy.ensure_proxy_stats_dir(self.status_dir)
        # Known before the container is, so that stop() finds one whose creation was cut.
        self._name = vllm_proxy.build_proxy_container_name(f"pkg-{self.tag}")
        for step, arguments in (
            ("create", self._create_arguments()),
            ("start", ["start", self._name]),
        ):
            result = self._docker(*arguments, timeout=60.0)
            if not result.ok:
                raise RunnerUnavailableError(
                    f"failed to {step} the package proxy: {result.detail()}"
                )
        try:
            vllm_proxy._wait_for_proxy_ready(
                self._name,
                listen_port=package_proxy.DEFAULT_PACKAGE_PROXY_PORT,
                docker_bin=self.config.docker_bin,
                timeout=self.ready_timeout,
                env=_safe_child_env(self.extra_secret_envs),
            )
        except Exception as exc:
            raise RunnerUnavailableError(f"the package proxy did not start: {exc}") from None
        self._started = True

    def environment(self, inference_url: str) -> dict[str, str]:
        """Return the variables of an agent; its inference requests never come here."""
        host = urlsplit(inference_url).hostname
        return package_proxy.build_attempt_environment(
            proxy_host=self.alias, no_proxy_hosts=[host] if host else []
        )

    def connect_attempt_network(self, network_name: str) -> None:
        if not self._started:
            raise RunnerExecutionError("the package proxy is not started")
        with self._network_lock:
            result = self._docker(
                "network", "connect", "--alias", self.alias, network_name, self._name
            )
        if not result.ok:
            raise RunnerExecutionError(
                f"failed to connect the package proxy to the attempt network: {result.detail()}"
            )

    def disconnect_attempt_network(self, network_name: str) -> bool:
        if not self._name:
            return True
        with self._network_lock:
            result = self._docker("network", "disconnect", "-f", network_name, self._name)
        return result.ok or result.missing(
            "is not connected", "no such network", "no such container"
        )

    def register_attempt(
        self, *, job_id: int, attempt_no: int, container_ip: str, network_name: str
    ) -> None:
        """Allow the address and wait until the relay serves it."""
        who = {"job_id": str(job_id), "attempt": attempt_no, "container_ip": container_ip}
        self.keep_network(network_name)
        try:
            generation = package_proxy.register_package_attempt(self.control_dir, **who)
            package_proxy.wait_for_attempt_registered(
                self.status_dir,
                generation=generation,
                timeout=self.config.register_timeout_s,
                **who,
            )
        except (OSError, ValueError) as exc:  # TimeoutError is an OSError
            raise RunnerExecutionError(
                f"the package proxy did not confirm the registration: {exc}"
            ) from None

    def close_attempt(
        self, *, job_id: int, attempt_no: int, container_ip: str, network_name: str
    ) -> Mapping[str, Any] | None:
        """Revoke the address and wait until none of its connections is left.

        Returns the final counts, None when the relay never saw the attempt.  Raises when it
        is not certain: the attempt must not be graded then.
        """
        who = {"job_id": str(job_id), "attempt": attempt_no, "container_ip": container_ip}
        try:
            generation = package_proxy.revoke_package_attempt(self.control_dir, **who)
            row = package_proxy.wait_for_attempt_disconnected(
                self.status_dir,
                generation=generation,
                timeout=self.config.stats_timeout_s,
                **who,
            )
        except (OSError, ValueError) as exc:
            raise RunnerExecutionError(
                f"the package proxy did not confirm the revocation: {exc}"
            ) from None
        with self._lock:
            self._kept_networks.discard(network_name)
        return row

    def read_log(self, row: Mapping[str, Any]) -> bytes:
        """Return the request log that belongs to the final counts of an attempt."""
        path = self.status_dir / str(row["log_file"])
        whole = not row["log_truncated"] and not row["log_write_errors"]
        deadline = time.monotonic() + 2.0
        while True:
            vllm_proxy._refresh_directory_entry(path)
            try:
                data = path.read_bytes()
            except FileNotFoundError:
                data = b""  # an attempt without a request may have no file
            except OSError as exc:
                raise RunnerExecutionError(
                    f"the log of the package proxy cannot be read: {exc.strerror}"
                ) from None
            if not whole or data.count(b"\n") == row["requests"]:
                return data
            if time.monotonic() >= deadline:
                raise RunnerExecutionError("the log of the package proxy is not complete")
            time.sleep(0.05)

    def keep_network(self, network_name: str) -> None:
        """Keep a network until the relay is gone."""
        with self._lock:
            self._kept_networks.add(network_name)

    def keeps_network(self, network_name: str) -> bool:
        with self._lock:
            return network_name in self._kept_networks

    def stop(self) -> dict[str, bool]:
        """Remove the relay, then the networks that waited for it.  May be called again."""
        removed = True
        if self._name:
            if self._started:
                seconds = str(_PACKAGE_STOP_SECONDS)
                self._docker("stop", "--time", seconds, self._name, timeout=15.0)
            result = self._docker("rm", "-f", self._name)
            removed = result.ok or result.missing("no such container")
        networks_removed = removed
        if removed:
            self._name = ""
            self._started = False
            with self._lock:
                kept = sorted(self._kept_networks)
            for network in kept:
                gone = self._docker("network", "rm", network)
                if gone.ok or gone.missing("no such network", "not found"):
                    with self._lock:
                        self._kept_networks.discard(network)
                else:
                    networks_removed = False
        folders = self._base is None or _remove_path_with_timeout(
            self._base, self.config.cleanup_timeout_s
        )
        if folders:
            self._base = None
        return {
            "container_removed": removed,
            "networks_removed": networks_removed,
            "dirs_removed": folders,
        }


def _looks_like_unsupported_gateway_option(result: _DockerResult) -> bool:
    text = (result.stderr + " " + result.stdout + " " + (result.error or "")).lower()
    return any(marker in text for marker in _UNSUPPORTED_GATEWAY_MARKERS)


def _network_create_command(
    docker_bin: str,
    name: str,
    ownership: str,
    *,
    role: str,
    gateway_isolated: bool,
    ipv6_isolated: bool,
) -> list[str]:
    cmd = [docker_bin, "network", "create", "--internal"]
    if gateway_isolated:
        cmd.extend(["-o", "com.docker.network.bridge.gateway_mode_ipv4=isolated"])
    if ipv6_isolated:
        cmd.extend(["-o", "com.docker.network.bridge.gateway_mode_ipv6=isolated"])
    cmd.extend(
        [
            "--label",
            MANAGED_BY_LABEL,
            "--label",
            QUEUE_MODE_LABEL,
            "--label",
            f"{OWNERSHIP_LABEL_KEY}={ownership}",
            "--label",
            f"{ROLE_LABEL_KEY}={role}",
            name,
        ]
    )
    return cmd


def _inspect_network(
    docker_bin: str,
    name: str,
    *,
    env: Mapping[str, str],
    timeout: float,
) -> tuple[_DockerResult, dict[str, Any] | None]:
    result = _run_docker_text(
        [docker_bin, "network", "inspect", "--format", "{{json .}}", name],
        env=env,
        timeout=timeout,
    )
    if not result.ok:
        return result, None
    try:
        data = json.loads(result.stdout.strip() or "null")
    except ValueError:
        return _DockerResult(None, error="network inspect returned invalid JSON"), None
    if isinstance(data, list):
        data = data[0] if data else None
    if not isinstance(data, dict):
        return _DockerResult(None, error="network inspect returned an unexpected value"), None
    return result, data


def _remove_network_quietly(
    docker_bin: str,
    name: str,
    *,
    env: Mapping[str, str],
    timeout: float,
) -> bool:
    result = _run_docker_text(
        [docker_bin, "network", "rm", name],
        env=env,
        timeout=timeout,
    )
    return result.ok or result.missing("no such network")


def _create_verified_internal_network(
    *,
    docker_bin: str,
    config: DockerIsolationConfig,
    name: str,
    ownership: str,
    role: str,
    gateway_isolated: bool,
    env: Mapping[str, str],
) -> dict[str, Any]:
    """Create a per-attempt internal network and verify its isolation options."""
    timeout = config.cleanup_timeout_s
    create = _run_docker_text(
        _network_create_command(
            docker_bin,
            name,
            ownership,
            role=role,
            gateway_isolated=gateway_isolated,
            ipv6_isolated=False,
        ),
        env=env,
        timeout=timeout,
    )
    if not create.ok:
        raise RunnerExecutionError(f"failed to create isolated network: {create.detail()}")
    inspect_result, data = _inspect_network(docker_bin, name, env=env, timeout=timeout)
    if not inspect_result.ok or data is None:
        _remove_network_quietly(docker_bin, name, env=env, timeout=timeout)
        raise RunnerExecutionError(f"failed to inspect isolated network: {inspect_result.detail()}")
    if data.get("Internal") is not True:
        _remove_network_quietly(docker_bin, name, env=env, timeout=timeout)
        raise RunnerExecutionError("attempt network is not --internal")
    options = data.get("Options")
    if not isinstance(options, Mapping):
        options = {}
    if gateway_isolated and (
        options.get("com.docker.network.bridge.gateway_mode_ipv4") != "isolated"
    ):
        _remove_network_quietly(docker_bin, name, env=env, timeout=timeout)
        raise RunnerExecutionError("attempt network did not confirm gateway_mode_ipv4=isolated")
    if data.get("EnableIPv6") is True and (
        options.get("com.docker.network.bridge.gateway_mode_ipv6") != "isolated"
    ):
        if not _remove_network_quietly(docker_bin, name, env=env, timeout=timeout):
            raise RunnerExecutionError("failed to recreate IPv6-attempt network")
        recreate = _run_docker_text(
            _network_create_command(
                docker_bin,
                name,
                ownership,
                role=role,
                gateway_isolated=gateway_isolated,
                ipv6_isolated=True,
            ),
            env=env,
            timeout=timeout,
        )
        if not recreate.ok:
            raise RunnerExecutionError(
                "IPv6 is enabled on attempt networks and gateway_mode_ipv6=isolated "
                f"was rejected: {recreate.detail()}"
            )
        inspect_result, data = _inspect_network(docker_bin, name, env=env, timeout=timeout)
        if not inspect_result.ok or data is None:
            _remove_network_quietly(docker_bin, name, env=env, timeout=timeout)
            raise RunnerExecutionError(
                f"failed to inspect IPv6-isolated network: {inspect_result.detail()}"
            )
        if data.get("Internal") is not True:
            _remove_network_quietly(docker_bin, name, env=env, timeout=timeout)
            raise RunnerExecutionError("attempt network is not --internal")
        options = data.get("Options")
        if not isinstance(options, Mapping):
            options = {}
        if options.get("com.docker.network.bridge.gateway_mode_ipv6") != "isolated":
            _remove_network_quietly(docker_bin, name, env=env, timeout=timeout)
            raise RunnerExecutionError("attempt network did not confirm gateway_mode_ipv6=isolated")
        if gateway_isolated and (
            options.get("com.docker.network.bridge.gateway_mode_ipv4") != "isolated"
        ):
            _remove_network_quietly(docker_bin, name, env=env, timeout=timeout)
            raise RunnerExecutionError("attempt network did not confirm gateway_mode_ipv4=isolated")
    return data


def _docker_info_allows_host_user(info: Any) -> bool:
    """Return whether ``docker info`` proves a rootful Linux Docker Engine.

    Only then do container uids equal host uids on bind mounts.  Rootless
    Docker, userns-remap, Docker Desktop, Podman and any missing or
    unrecognized field return ``False``.
    """
    if not isinstance(info, Mapping):
        return False
    options = info.get("SecurityOptions")
    if not isinstance(options, list) or not all(isinstance(item, str) for item in options):
        return False
    if any("rootless" in item.lower() or "userns" in item.lower() for item in options):
        return False
    operating_system = info.get("OperatingSystem")
    if not isinstance(operating_system, str) or not operating_system.strip():
        return False
    if "docker desktop" in operating_system.lower():
        return False
    # Podman's own ``info`` has host/store sections; behind the docker CLI its
    # API service is recognizable by name or by its containers/storage root.
    if "host" in info or "store" in info:
        return False
    text = json.dumps(info).lower()
    return "podman" not in text and "containers/storage" not in text


def _host_user_create_args(user: tuple[int, int] | None) -> list[str]:
    if user is None:
        return []
    return [
        "--user",
        f"{user[0]}:{user[1]}",
        "-e",
        "HOME=/tmp",
        "-e",
        "USER=commandinfer",
        "-e",
        "LOGNAME=commandinfer",
    ]


def _container_create_command(
    config: DockerIsolationConfig,
    *,
    role: str,
    name: str,
    image_id: str,
    network: str,
    mounts: Sequence[ContainerMount],
    ownership: str,
    job_id: int | None = None,
    attempt_no: int | None = None,
    shell_command: str | None = None,
    user: tuple[int, int] | None = None,
    platform: str | None = None,
) -> list[str]:
    cmd = [
        config.docker_bin,
        "create",
        "--pull=never",
        "--no-healthcheck",
        "--entrypoint",
        "/bin/sh",
        "--name",
        name,
        "--network",
        network,
        "--memory",
        config.memory,
        "--cpus",
        str(float(config.cpus)),
        "--pids-limit",
        str(config.pids_limit),
        "--cap-drop=ALL",
        "--security-opt",
        "no-new-privileges:true",
    ]
    if platform is not None:
        cmd.append(f"--platform={platform}")
    cmd.extend(_host_user_create_args(user))
    if config.disable_ipv6:
        cmd.extend(["--sysctl", "net.ipv6.conf.all.disable_ipv6=1"])
    cmd.extend(
        [
            "--label",
            MANAGED_BY_LABEL,
            "--label",
            QUEUE_MODE_LABEL,
            "--label",
            f"{OWNERSHIP_LABEL_KEY}={ownership}",
            "--label",
            f"{ROLE_LABEL_KEY}={role}",
        ]
    )
    if job_id is not None:
        cmd.extend(["--label", f"commandinfer.job_id={job_id}"])
    if attempt_no is not None:
        cmd.extend(["--label", f"commandinfer.attempt={attempt_no}"])
    for mount in mounts:
        cmd.extend(["-v", mount.argv_value()])
    idle_command = "trap 'exit 0' TERM INT; while :; do sleep 1; done"
    cmd.extend(
        [
            image_id,
            "-c",
            idle_command if shell_command is None else shell_command,
        ]
    )
    return cmd


def _container_ip(
    docker_bin: str,
    container_name: str,
    network_name: str,
    *,
    env: Mapping[str, str],
    timeout: float,
) -> str | None:
    result = _run_docker_text(
        [
            docker_bin,
            "inspect",
            "--format",
            "{{json .NetworkSettings.Networks}}",
            container_name,
        ],
        env=env,
        timeout=timeout,
    )
    if not result.ok:
        return None
    try:
        networks = json.loads(result.stdout)
    except ValueError:
        return None
    if not isinstance(networks, Mapping):
        return None
    network = networks.get(network_name)
    if not isinstance(network, Mapping):
        return None
    raw_ip = network.get("IPAddress")
    if not isinstance(raw_ip, str) or not raw_ip.strip():
        return None
    try:
        canonical = _canonical_ip(raw_ip.strip())
    except ValueError:
        return None
    if canonical == "0.0.0.0":
        return None
    return canonical


def _parse_probe_output(stdout: str) -> dict[str, Any] | None:
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    if not lines:
        return None
    try:
        parsed = json.loads(lines[-1])
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _probe_result_ok(data: Mapping[str, Any]) -> tuple[bool, str | None]:
    for key in _REQUIRED_PROBE_KEYS:
        if not isinstance(data.get(key), bool):
            return False, f"probe result is missing boolean {key}"
    for key in (
        "host_gateway_reachable",
        "host_docker_internal_reachable",
        "external_dns_resolved",
        "external_ip_reachable",
        "other_attempt_reachable",
    ):
        if data.get(key) is True:
            return False, f"{key} is reachable"
    if data.get("proxy_reachable") is not True:
        return False, "authenticated proxy is not reachable"
    return True, None


def _ipv4_gateway_from_network(data: Mapping[str, Any]) -> str | None:
    ipam = data.get("IPAM")
    if not isinstance(ipam, Mapping):
        return None
    configs = ipam.get("Config")
    if not isinstance(configs, list):
        return None
    for item in configs:
        if not isinstance(item, Mapping):
            continue
        raw_gateway = item.get("Gateway")
        if not isinstance(raw_gateway, str) or not raw_gateway.strip():
            continue
        candidate = raw_gateway.strip()
        try:
            if ipaddress.ip_address(candidate).version == 4:
                return candidate
        except ValueError:
            continue
    return None


def _container_network_gateway(
    docker_bin: str,
    container_name: str,
    network_name: str,
    *,
    env: Mapping[str, str],
    timeout: float,
) -> str | None:
    result = _run_docker_text(
        [
            docker_bin,
            "inspect",
            "--format",
            "{{json .NetworkSettings.Networks}}",
            container_name,
        ],
        env=env,
        timeout=timeout,
    )
    if not result.ok:
        return None
    try:
        networks = json.loads(result.stdout)
    except ValueError:
        return None
    if not isinstance(networks, Mapping):
        return None
    network = networks.get(network_name)
    if not isinstance(network, Mapping):
        return None
    raw_gateway = network.get("Gateway")
    if not isinstance(raw_gateway, str) or not raw_gateway.strip():
        return None
    candidate = raw_gateway.strip()
    try:
        if ipaddress.ip_address(candidate).version != 4:
            return None
    except ValueError:
        return None
    return candidate


def _create_fallback_internal_network(
    *,
    docker_bin: str,
    config: DockerIsolationConfig,
    name: str,
    ownership: str,
    role: str,
    env: Mapping[str, str],
    timeout: float,
) -> dict[str, Any]:
    created = False
    try:
        create = _run_docker_text(
            _network_create_command(
                docker_bin,
                name,
                ownership,
                role=role,
                gateway_isolated=False,
                ipv6_isolated=False,
            ),
            env=env,
            timeout=timeout,
        )
        if not create.ok:
            raise RunnerUnavailableError(
                f"failed to create internal network ({role}): {create.detail()}"
            )
        created = True
        inspect_result, data = _inspect_network(docker_bin, name, env=env, timeout=timeout)
        if not inspect_result.ok or data is None:
            raise RunnerUnavailableError(
                f"failed to inspect internal network ({role}): {inspect_result.detail()}"
            )
        if data.get("Internal") is not True:
            raise RunnerUnavailableError(f"internal network ({role}) is not --internal")
        if data.get("EnableIPv6") is True:
            options = data.get("Options")
            if not isinstance(options, Mapping) or (
                options.get("com.docker.network.bridge.gateway_mode_ipv6") != "isolated"
            ):
                if not _remove_network_quietly(docker_bin, name, env=env, timeout=timeout):
                    raise RunnerUnavailableError(
                        f"failed to recreate network ({role}) for IPv6 gateway isolation"
                    )
                created = False
                recreate = _run_docker_text(
                    _network_create_command(
                        docker_bin,
                        name,
                        ownership,
                        role=role,
                        gateway_isolated=False,
                        ipv6_isolated=True,
                    ),
                    env=env,
                    timeout=timeout,
                )
                if not recreate.ok:
                    raise RunnerUnavailableError(
                        f"IPv6 is enabled and gateway_mode_ipv6=isolated was rejected ({role}): "
                        f"{recreate.detail()}"
                    )
                created = True
                inspect_result, data = _inspect_network(docker_bin, name, env=env, timeout=timeout)
                if not inspect_result.ok or data is None:
                    raise RunnerUnavailableError(
                        f"failed to inspect IPv6-isolated network ({role}): "
                        f"{inspect_result.detail()}"
                    )
                if data.get("Internal") is not True:
                    raise RunnerUnavailableError(f"internal network ({role}) is not --internal")
                options = data.get("Options")
                if not isinstance(options, Mapping) or (
                    options.get("com.docker.network.bridge.gateway_mode_ipv6") != "isolated"
                ):
                    raise RunnerUnavailableError(
                        f"internal network ({role}) did not confirm gateway_mode_ipv6=isolated"
                    )
        return data
    except BaseException:
        if created:
            _remove_network_quietly(docker_bin, name, env=env, timeout=config.cleanup_timeout_s)
        raise


class _HostProbeServer(ThreadingHTTPServer):
    def server_bind(self) -> None:
        # HTTPServer.server_bind() does a reverse lookup, which can block for a long
        # time (about 35 s on macOS) for a name that nothing here uses.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


def _start_host_probe_listener() -> tuple[ThreadingHTTPServer, int]:
    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    server = _HostProbeServer(("0.0.0.0", 0), _Handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port


def preflight_strict_isolation(
    *,
    config: DockerIsolationConfig | None = None,
    proxy_container: str | None = None,
    proxy_alias: str = vllm_proxy.DEFAULT_PROXY_ALIAS,
    proxy_port: int = vllm_proxy.DEFAULT_PROXY_PORT,
    probe_image: str | None = None,
    timeout: float = 30.0,
    extra_secret_envs: Iterable[str] = (),
) -> IsolationPreflight:
    """Fail-closed preflight for strict Docker isolation.

    ``gateway_mode_ipv4=isolated`` is accepted only after Docker confirms it
    on the created network.  When the daemon rejects that option, strict mode
    is allowed only if a probe proves that the host gateway, all-interface
    listeners, ``host.docker.internal``, external DNS/IPs and other networks
    are all unreachable while the authenticated proxy is reachable.  Any
    reachable target or missing proof raises :class:`RunnerUnavailableError`
    (exit code 2).
    """
    effective = config if config is not None else DockerIsolationConfig()
    if not isinstance(effective, DockerIsolationConfig):
        raise RunnerUnavailableError("config must be a DockerIsolationConfig")
    if (
        not isinstance(proxy_port, int)
        or isinstance(proxy_port, bool)
        or not (1 <= proxy_port <= 65535)
    ):
        raise RunnerUnavailableError("proxy_port must be a valid TCP port")
    docker_bin = effective.docker_bin
    extra_secrets = _sanitize_extra_secret_names(extra_secret_envs)
    env = _safe_child_env(extra_secrets)
    info = _run_docker_text(
        [docker_bin, "info", "--format", "{{json .}}"],
        env=env,
        timeout=timeout,
    )
    if not info.ok:
        raise RunnerUnavailableError(f"Docker daemon is not available: {info.detail()}")

    suffix = secrets.token_hex(4)
    ownership = secrets.token_hex(16)
    probe_network = f"ci-preflight-{suffix}"
    gateway_create = _run_docker_text(
        _network_create_command(
            docker_bin,
            probe_network,
            ownership,
            role="preflight",
            gateway_isolated=True,
            ipv6_isolated=False,
        ),
        env=env,
        timeout=timeout,
    )
    if gateway_create.ok:
        try:
            inspect_result, data = _inspect_network(
                docker_bin, probe_network, env=env, timeout=timeout
            )
            if not inspect_result.ok or data is None:
                raise RunnerUnavailableError(
                    f"failed to inspect preflight network: {inspect_result.detail()}"
                )
            if data.get("Internal") is not True:
                raise RunnerUnavailableError("preflight network is not --internal")
            options = data.get("Options")
            if not isinstance(options, Mapping) or (
                options.get("com.docker.network.bridge.gateway_mode_ipv4") != "isolated"
            ):
                raise RunnerUnavailableError(
                    "gateway_mode_ipv4=isolated was accepted but not confirmed by inspect"
                )
            if data.get("EnableIPv6") is True and (
                options.get("com.docker.network.bridge.gateway_mode_ipv6") != "isolated"
            ):
                _remove_network_quietly(docker_bin, probe_network, env=env, timeout=timeout)
                recreate = _run_docker_text(
                    _network_create_command(
                        docker_bin,
                        probe_network,
                        ownership,
                        role="preflight",
                        gateway_isolated=True,
                        ipv6_isolated=True,
                    ),
                    env=env,
                    timeout=timeout,
                )
                if not recreate.ok:
                    raise RunnerUnavailableError(
                        "IPv6 is enabled and gateway_mode_ipv6=isolated was rejected: "
                        f"{recreate.detail()}"
                    )
                inspect_result, data = _inspect_network(
                    docker_bin, probe_network, env=env, timeout=timeout
                )
                if not inspect_result.ok or data is None:
                    raise RunnerUnavailableError(
                        f"failed to inspect IPv6-isolated preflight network: "
                        f"{inspect_result.detail()}"
                    )
                if data.get("Internal") is not True:
                    raise RunnerUnavailableError("preflight network is not --internal")
                options = data.get("Options")
                if not isinstance(options, Mapping) or (
                    options.get("com.docker.network.bridge.gateway_mode_ipv6") != "isolated"
                ):
                    raise RunnerUnavailableError(
                        "preflight network did not confirm gateway_mode_ipv6=isolated"
                    )
                if options.get("com.docker.network.bridge.gateway_mode_ipv4") != "isolated":
                    raise RunnerUnavailableError(
                        "preflight network did not confirm gateway_mode_ipv4=isolated"
                    )
            return IsolationPreflight(
                method="gateway_mode_ipv4_isolated",
                gateway_mode_ipv4_isolated=True,
            )
        finally:
            _remove_network_quietly(docker_bin, probe_network, env=env, timeout=timeout)

    if not _looks_like_unsupported_gateway_option(gateway_create):
        raise RunnerUnavailableError(
            f"failed to create isolated network: {gateway_create.detail()}"
        )
    if not isinstance(proxy_container, str) or not proxy_container.strip():
        raise RunnerUnavailableError(
            "strict isolation fallback requires an authenticated proxy container"
        )
    probe_ref = probe_image or effective.default_task_image or DEFAULT_PROBE_IMAGE
    pinned = inspect_and_pin_image(
        probe_ref,
        docker_bin=docker_bin,
        timeout=timeout,
        extra_secret_envs=extra_secrets,
    )

    network_created = False
    proxy_connected = False
    probe_created = False
    other_network_created = False
    listener_created = False
    other_network_name = f"ci-preflight-other-{suffix}"
    listener_name = f"ci-preflight-listener-{suffix}"
    host_server: ThreadingHTTPServer | None = None
    try:
        create = _run_docker_text(
            _network_create_command(
                docker_bin,
                probe_network,
                ownership,
                role="preflight",
                gateway_isolated=False,
                ipv6_isolated=False,
            ),
            env=env,
            timeout=timeout,
        )
        if not create.ok:
            raise RunnerUnavailableError(
                f"failed to create fallback internal network: {create.detail()}"
            )
        network_created = True
        inspect_result, data = _inspect_network(docker_bin, probe_network, env=env, timeout=timeout)
        if not inspect_result.ok or data is None:
            raise RunnerUnavailableError(
                f"failed to inspect fallback preflight network: {inspect_result.detail()}"
            )
        if data.get("Internal") is not True:
            raise RunnerUnavailableError("fallback preflight network is not --internal")
        if data.get("EnableIPv6") is True:
            options = data.get("Options")
            if not isinstance(options, Mapping) or (
                options.get("com.docker.network.bridge.gateway_mode_ipv6") != "isolated"
            ):
                if not _remove_network_quietly(docker_bin, probe_network, env=env, timeout=timeout):
                    raise RunnerUnavailableError(
                        "failed to recreate fallback network for IPv6 gateway isolation"
                    )
                recreate = _run_docker_text(
                    _network_create_command(
                        docker_bin,
                        probe_network,
                        ownership,
                        role="preflight",
                        gateway_isolated=False,
                        ipv6_isolated=True,
                    ),
                    env=env,
                    timeout=timeout,
                )
                if not recreate.ok:
                    raise RunnerUnavailableError(
                        "fallback preflight network has IPv6 enabled and "
                        f"gateway_mode_ipv6=isolated was rejected: {recreate.detail()}"
                    )
                inspect_result, data = _inspect_network(
                    docker_bin, probe_network, env=env, timeout=timeout
                )
                if not inspect_result.ok or data is None:
                    raise RunnerUnavailableError(
                        "failed to inspect IPv6-isolated fallback network: "
                        f"{inspect_result.detail()}"
                    )
                if data.get("Internal") is not True:
                    raise RunnerUnavailableError("fallback preflight network is not --internal")
                options = data.get("Options")
                if not isinstance(options, Mapping) or (
                    options.get("com.docker.network.bridge.gateway_mode_ipv6") != "isolated"
                ):
                    raise RunnerUnavailableError(
                        "fallback preflight network did not confirm gateway_mode_ipv6=isolated"
                    )
        connect = _run_docker_text(
            [
                docker_bin,
                "network",
                "connect",
                "--alias",
                proxy_alias,
                probe_network,
                proxy_container.strip(),
            ],
            env=env,
            timeout=timeout,
        )
        if not connect.ok:
            raise RunnerUnavailableError(
                f"failed to connect proxy to preflight network: {connect.detail()}"
            )
        proxy_connected = True
        probe_name = f"ci-preflight-probe-{suffix}"
        create_probe = _run_docker_text(
            _container_create_command(
                effective,
                role="preflight",
                name=probe_name,
                image_id=pinned.digest,
                network=probe_network,
                mounts=(),
                ownership=ownership,
            ),
            env=env,
            timeout=timeout,
        )
        if not create_probe.ok:
            raise RunnerUnavailableError(
                f"failed to create isolation probe container: {create_probe.detail()}"
            )
        probe_created = True
        start_probe = _run_docker_text(
            [docker_bin, "start", probe_name],
            env=env,
            timeout=timeout,
        )
        if not start_probe.ok:
            raise RunnerUnavailableError(
                f"failed to start isolation probe container: {start_probe.detail()}"
            )
        _create_fallback_internal_network(
            docker_bin=docker_bin,
            config=effective,
            name=other_network_name,
            ownership=ownership,
            role="preflight-other",
            env=env,
            timeout=timeout,
        )
        other_network_created = True
        create_listener = _run_docker_text(
            _container_create_command(
                effective,
                role="preflight-listener",
                name=listener_name,
                image_id=pinned.digest,
                network=other_network_name,
                mounts=(),
                ownership=ownership,
                shell_command=_PREFLIGHT_LISTENER_SHELL_COMMAND,
            ),
            env=env,
            timeout=timeout,
        )
        if not create_listener.ok:
            raise RunnerUnavailableError(
                f"failed to create isolation listener container: {create_listener.detail()}"
            )
        listener_created = True
        start_listener = _run_docker_text(
            [docker_bin, "start", listener_name],
            env=env,
            timeout=timeout,
        )
        if not start_listener.ok:
            raise RunnerUnavailableError(
                f"failed to start isolation listener container: {start_listener.detail()}"
            )
        ready_deadline = time.monotonic() + min(5.0, float(timeout))
        listener_ready = False
        while time.monotonic() < ready_deadline:
            ready = _run_docker_text(
                [
                    docker_bin,
                    "exec",
                    "-i",
                    listener_name,
                    "python3",
                    "-c",
                    _PREFLIGHT_READY_SCRIPT,
                ],
                env=env,
                timeout=min(2.0, timeout),
            )
            if ready.ok:
                listener_ready = True
                break
            time.sleep(0.05)
        if not listener_ready:
            raise RunnerUnavailableError("isolation listener container did not become ready")
        listener_ip = _container_ip(
            docker_bin,
            listener_name,
            other_network_name,
            env=env,
            timeout=timeout,
        )
        if listener_ip is None:
            raise RunnerUnavailableError(
                "isolation listener container did not receive an IP address"
            )
        other_attempt_target = f"{listener_ip}:{PREFLIGHT_LISTENER_PORT}"
        gateway_ip = _ipv4_gateway_from_network(data)
        if gateway_ip is None:
            gateway_ip = _container_network_gateway(
                docker_bin,
                probe_name,
                probe_network,
                env=env,
                timeout=timeout,
            )
        if gateway_ip is None:
            raise RunnerUnavailableError("preflight network did not expose an IPv4 gateway IP")
        try:
            host_server, host_port = _start_host_probe_listener()
        except OSError as exc:
            raise RunnerUnavailableError(
                f"failed to start isolation probe listener: {exc}"
            ) from None
        probe_args = json.dumps(
            {
                "gateway_ip": gateway_ip,
                "host_port": host_port,
                "proxy_host": proxy_alias,
                "proxy_port": proxy_port,
                "other_attempt_target": other_attempt_target,
            }
        )
        probe_run = _run_streaming(
            [
                docker_bin,
                "exec",
                "-i",
                probe_name,
                "python3",
                "-",
                probe_args,
            ],
            env=env,
            timeout=timeout,
            input_bytes=PROBE_SCRIPT.encode("utf-8"),
            max_stdout=65536,
            max_stderr=65536,
        )
        if probe_run.timed_out:
            raise RunnerUnavailableError("isolation probe timed out")
        if probe_run.error or probe_run.returncode != 0:
            detail = probe_run.error or probe_run.stderr.decode("utf-8", errors="replace")
            raise RunnerUnavailableError(
                f"isolation probe failed to run: {_truncate(detail or 'unknown error')}"
            )
        probe_data = _parse_probe_output(probe_run.stdout.decode("utf-8", errors="replace"))
        if probe_data is None:
            raise RunnerUnavailableError("isolation probe returned no valid result")
        ok, reason = _probe_result_ok(probe_data)
        if not ok:
            raise RunnerUnavailableError(f"strict isolation probe refused: {reason}")
        return IsolationPreflight(
            method="fallback_probe",
            gateway_mode_ipv4_isolated=False,
            probe=dict(probe_data),
        )
    finally:
        if host_server is not None:
            try:
                host_server.shutdown()
            except Exception:
                pass
            try:
                host_server.server_close()
            except Exception:
                pass
        if probe_created:
            _run_docker_text(
                [docker_bin, "rm", "-f", f"ci-preflight-probe-{suffix}"],
                env=env,
                timeout=effective.cleanup_timeout_s,
            )
        if listener_created:
            _run_docker_text(
                [docker_bin, "rm", "-f", listener_name],
                env=env,
                timeout=effective.cleanup_timeout_s,
            )
        if proxy_connected:
            disconnect_cmd = [docker_bin, "network", "disconnect", "-f"]
            disconnect_cmd.extend([probe_network, proxy_container.strip()])  # type: ignore[union-attr]
            _run_docker_text(disconnect_cmd, env=env, timeout=effective.cleanup_timeout_s)
        if network_created:
            _remove_network_quietly(
                docker_bin,
                probe_network,
                env=env,
                timeout=effective.cleanup_timeout_s,
            )
        if other_network_created:
            _remove_network_quietly(
                docker_bin,
                other_network_name,
                env=env,
                timeout=effective.cleanup_timeout_s,
            )


@dataclass
class _EditState:
    key: tuple[int, int]
    image: PinnedImage
    assets: AgentAssets
    ownership: str
    network_name: str
    edit_container: str
    verify_container: str
    workspace: Path
    out_dir: Path
    config_dir: Path | None
    temp_dirs: tuple[Path, ...]
    container_created: bool = False
    network_created: bool = False
    proxy_connected: bool = False
    token_id: str | None = None
    platform: str | None = None
    registration: Any = None


@dataclass
class _AttemptInfo:
    ownership: str
    verify_container: str
    image: PinnedImage
    verify_root: Path


@dataclass(frozen=True)
class _AgentExecResult:
    exit_code: int
    logs: str
    timed_out: bool
    last_error: str | None


def _process_start_time(pid: int, extra_secret_envs: Iterable[str] = ()) -> str | None:
    try:
        result = subprocess.run(
            ["ps", "-o", "lstart=", "-p", str(pid)],
            capture_output=True,
            text=True,
            check=False,
            env=_safe_child_env(extra_secret_envs),
            shell=False,
            timeout=5.0,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    text = " ".join(result.stdout.split())
    return text or None


def _is_excluded_path(relative: str) -> bool:
    if not isinstance(relative, str) or not relative:
        return True
    parts = PurePosixPath(relative).parts
    if any(part in EXCLUDED_DIR_NAMES for part in parts):
        return True
    if parts and parts[-1] in EXCLUDED_FILE_NAMES:
        return True
    return relative.endswith(EXCLUDED_SUFFIXES)


def _diff_exclude_pathspecs() -> tuple[str, ...]:
    specs: list[str] = []
    for name in sorted(EXCLUDED_DIR_NAMES):
        specs.extend(
            [
                f":(exclude){name}",
                f":(exclude){name}/**",
                f":(exclude)**/{name}/**",
            ]
        )
    for name in sorted(EXCLUDED_FILE_NAMES):
        specs.extend([f":(exclude){name}", f":(exclude)**/{name}"])
    for suffix in EXCLUDED_SUFFIXES:
        specs.extend([f":(exclude)*{suffix}", f":(exclude)**/*{suffix}"])
    return tuple(specs)


def _reserve_verify_root(workspace: Path, job_id: int, attempt_no: int) -> Path:
    parent = workspace.parent
    if not parent.is_dir():
        raise RunnerExecutionError("verify workspace parent directory is missing")
    for _ in range(32):
        candidate = parent / f"{job_id}-a{attempt_no}-verify-{secrets.token_hex(4)}"
        if not os.path.lexists(candidate):
            return candidate
    raise RunnerExecutionError("failed to reserve verify directory")


def _read_agent_report(out_dir: Path) -> Any:
    from commandinfer.contracts.agent_result import MAX_STOP_REASON_BYTES, AgentReport

    stop_reason: str | None = None
    events_path = out_dir / "events.jsonl"
    flags = os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    fd: int | None = None
    try:
        fd = os.open(events_path, flags)
        info = os.fstat(fd)
        if stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size <= 8 * 1024 * 1024:
            current_flags = fcntl.fcntl(fd, fcntl.F_GETFL)
            fcntl.fcntl(fd, fcntl.F_SETFL, current_flags & ~os.O_NONBLOCK)
            with os.fdopen(fd, "r", encoding="utf-8", errors="replace") as handle:
                fd = None
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(event, dict):
                        candidate = event.get("stop_reason")
                        if isinstance(candidate, str) and candidate.strip():
                            stop_reason = candidate.strip()
    except OSError:
        pass
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
    if stop_reason is not None:
        stop_reason = _truncate_utf8(stop_reason, MAX_STOP_REASON_BYTES)
    return AgentReport(schema_version="1.0", stop_reason=stop_reason)


class DockerAttemptExecutor:
    """``AttemptExecutor`` that runs the agent and verify in isolated containers."""

    container_paths = True
    use_container_paths = True
    adapter_workdir = CONTAINER_WORKDIR
    adapter_events_path = CONTAINER_EVENTS_PATH

    def __init__(
        self,
        proxy_session: Any,
        *,
        config: DockerIsolationConfig | None = None,
        extra_secret_envs: Iterable[str] = (),
        on_runtime_update: Callable[[ExecutionRequest, Mapping[str, Any]], None] | None = None,
    ) -> None:
        if proxy_session is None:
            raise ValueError("proxy_session is required")
        self._proxy = proxy_session
        self.config = config if config is not None else DockerIsolationConfig()
        if not isinstance(self.config, DockerIsolationConfig):
            raise TypeError("config must be a DockerIsolationConfig")
        self._extra_secret_envs = _sanitize_extra_secret_names(extra_secret_envs)
        self._on_runtime_update = on_runtime_update
        self._lock = threading.Lock()
        # The session owns the one token lock, so that every executor of a drain
        # shares it; an injected session without one gets a private lock.
        self._proxy_token_lock = getattr(proxy_session, "token_lock", None) or threading.Lock()
        self._canceller = _ExecCanceller()
        self._active_tokens: dict[str, Any] = {}
        self._revoked_generations: dict[str, int] = {}
        self._states: dict[tuple[int, int], _EditState] = {}
        self._attempt_info: dict[tuple[int, int], _AttemptInfo] = {}
        self._host_user_lock = threading.Lock()
        self._host_user_supported: bool | None = None
        updater = getattr(self._proxy, "add_extra_secret_envs", None)
        if callable(updater):
            updater(self._extra_secret_envs)

    @property
    def proxy_session(self) -> Any:
        return self._proxy

    def add_extra_secret_envs(self, names: Iterable[str]) -> None:
        """Add provider secret variable names to strip from future child processes."""
        combined = list(self._extra_secret_envs)
        for name in _sanitize_extra_secret_names(names):
            if name not in combined:
                combined.append(name)
        self._extra_secret_envs = tuple(combined)
        updater = getattr(self._proxy, "add_extra_secret_envs", None)
        if callable(updater):
            updater(self._extra_secret_envs)

    def request_stop(self) -> None:
        """Interrupt every running attempt without waiting for any of them.

        Running ``docker exec`` clients are killed, no new one starts, and the
        active tokens are revoked in the background (a registration may hold the
        token lock for seconds).  The attempts' own threads clean up.
        """
        self._canceller.cancel()
        with self._lock:
            active = list(self._active_tokens.values())
        if not active:
            return

        def revoke_all() -> None:
            for reg in active:
                self._revoke_token(reg)

        threading.Thread(target=revoke_all, name="commandinfer-revoke", daemon=True).start()

    def _exec_streaming(self, cmd: Sequence[str], **kwargs: Any) -> _StreamResult:
        """Run one ``docker exec`` that :meth:`request_stop` can cut."""
        self._canceller.raise_if_cancelled()
        result = _run_streaming(cmd, canceller=self._canceller, **kwargs)
        self._canceller.raise_if_cancelled()
        return result

    def _control_env(self) -> dict[str, str]:
        return _safe_child_env(self._extra_secret_envs)

    def _container_user(self, workspace: Path) -> tuple[int, int] | None:
        """Return the ``uid, gid`` for a container writing to ``workspace``.

        ``--cap-drop=ALL`` removes ``CAP_DAC_OVERRIDE``, so on a rootful Linux
        Docker Engine a ``USER root`` image cannot write to mounts owned by a
        non-root host user.  ``None`` keeps the image's default user.
        """
        if sys.platform != "linux" or os.geteuid() <= 0:
            return None
        with self._host_user_lock:
            if self._host_user_supported is None:
                self._host_user_supported = self._probe_host_user_support()
            if not self._host_user_supported:
                return None
        try:
            info = os.stat(workspace)
        except OSError:
            return None
        return (info.st_uid, info.st_gid) if info.st_uid > 0 else None

    def _probe_host_user_support(self) -> bool:
        result = _run_docker_text(
            [self.config.docker_bin, "info", "--format", "{{json .}}"],
            env=self._control_env(),
            timeout=self.config.cleanup_timeout_s,
        )
        if not result.ok:
            return False
        try:
            return _docker_info_allows_host_user(json.loads(result.stdout))
        except ValueError:
            return False

    def _emit_runtime(self, request: ExecutionRequest, update: Mapping[str, Any]) -> None:
        if self._on_runtime_update is not None:
            self._on_runtime_update(request, dict(update))

    def _resolve_image_ref(self, job: Any) -> str:
        image = getattr(job, "docker_image", None)
        if isinstance(image, str) and image.strip():
            return image.strip()
        default = self.config.default_task_image
        if isinstance(default, str) and default.strip():
            return default.strip()
        raise RunnerUnavailableError(
            "a local task image is required (job.docker_image or "
            "DockerIsolationConfig.default_task_image); no image is pulled"
        )

    def _build_agent_env(
        self,
        request: ExecutionRequest,
        proxy_url: str,
    ) -> dict[str, str]:
        secret_names = set(child_secret_env_names(self._extra_secret_envs))
        secret_names.update({"RUNPOD_API_KEY", "HF_TOKEN"})
        forbidden_prefixes = ("COMMANDINFER_", "GIT_", "KEV_")

        def clean_env(
            raw: Any, label: str, *, allowed: frozenset[str] = frozenset()
        ) -> dict[str, str]:
            if raw is None:
                return {}
            if not isinstance(raw, Mapping):
                raise RunnerExecutionError(f"{label} must be a mapping")
            cleaned: dict[str, str] = {}
            for key, value in raw.items():
                if not isinstance(key, str) or not key:
                    raise RunnerExecutionError(f"{label} contains an invalid variable name")
                if not isinstance(value, str):
                    raise RunnerExecutionError(f"{label} value for {key!r} must be a string")
                if key in secret_names or key.upper().endswith(_SENSITIVE_ENV_SUFFIXES):
                    continue
                if key.startswith(forbidden_prefixes) and key not in allowed:
                    continue
                if key in TOKEN_ENV_NAMES:
                    continue
                cleaned[key] = value
            return cleaned

        invocation_env = clean_env(
            getattr(request.invocation, "env", None),
            "invocation env",
        )
        raw_extra = getattr(request.job, "extra_env_json", None)
        if isinstance(raw_extra, str) and raw_extra.strip():
            try:
                parsed_extra: Any = json.loads(raw_extra)
            except ValueError:
                raise RunnerExecutionError("extra_env_json is not valid JSON") from None
        else:
            parsed_extra = raw_extra
        extra_env = clean_env(parsed_extra, "extra_env", allowed=JOB_OVERRIDABLE_ENV_NAMES)
        env = dict(invocation_env)
        if self.config.model_name is not None:
            env[MODEL_ENV_NAME] = self.config.model_name
        if self.config.context_budget is not None:
            env[CONTEXT_BUDGET_ENV_NAME] = str(self.config.context_budget)
        env.update(extra_env)
        env["COMMANDINFER_BASE_URL"] = proxy_url
        env["OPENAI_BASE_URL"] = proxy_url
        return env

    def _create_temp_dirs(
        self,
        workspace: Path,
        assets: AgentAssets,
        job_id: int,
        attempt_no: int,
    ) -> tuple[Path, Path | None, tuple[Path, ...]]:
        parent = workspace.parent
        if not parent.is_dir():
            raise RunnerExecutionError("workspace parent directory is missing")
        suffix = secrets.token_hex(4)
        out_dir = Path(
            tempfile.mkdtemp(prefix=f"{job_id}-a{attempt_no}-out-{suffix}-", dir=str(parent))
        )
        os.chmod(out_dir, 0o700)
        temp_dirs: list[Path] = [out_dir]
        config_dir: Path | None = None
        try:
            if assets.config_files:
                config_dir = Path(
                    tempfile.mkdtemp(
                        prefix=f"{job_id}-a{attempt_no}-cfg-{suffix}-",
                        dir=str(parent),
                    )
                )
                os.chmod(config_dir, 0o700)
                temp_dirs.append(config_dir)
                for relative, content in assets.config_files.items():
                    target = config_dir / relative
                    _write_private_file_atomic(target, content.encode("utf-8"))
        except Exception:
            for path in temp_dirs:
                _remove_path_with_timeout(path, self.config.cleanup_timeout_s)
            raise
        return out_dir, config_dir, tuple(temp_dirs)

    def _create_attempt_network(self, state: _EditState) -> None:
        env = self._control_env()
        try:
            _create_verified_internal_network(
                docker_bin=self.config.docker_bin,
                config=self.config,
                name=state.network_name,
                ownership=state.ownership,
                role="attempt",
                gateway_isolated=self.config.gateway_mode_ipv4_isolated,
                env=env,
            )
        except RunnerExecutionError as exc:
            raise RunnerUnavailableError(f"strict Docker isolation is unavailable: {exc}") from None
        state.network_created = True

    # Hooks for an executor whose edit container is not a mounted clone.

    def _container_platform(self, job: Any) -> str | None:
        """Return the ``--platform`` of the edit container; ``None`` omits it."""
        del job
        return None

    def _edit_mounts(self, state: _EditState) -> list[ContainerMount]:
        """Return every bind mount of the edit container."""
        mounts = [
            ContainerMount(state.workspace, CONTAINER_WORKDIR, False),
            ContainerMount(state.out_dir, OUT_CONTAINER_DIR, False),
        ]
        if state.config_dir is not None:
            mounts.append(ContainerMount(state.config_dir, CONFIG_CONTAINER_DIR, True))
        mounts.extend(state.assets.mounts)
        return mounts

    def _prepare_edit_container(self, state: _EditState, request: ExecutionRequest) -> None:
        """Run before a token exists; an exception means the agent never starts."""

    def _settle_edit_container(self, state: _EditState) -> None:
        """Run after the agent ended (or timed out), before its output is read."""

    def _create_idle_container(
        self,
        state: _EditState,
        *,
        role: str,
        name: str,
        network: str,
        mounts: Sequence[ContainerMount],
    ) -> bool:
        cmd = _container_create_command(
            self.config,
            role=role,
            name=name,
            image_id=state.image.digest,
            network=network,
            mounts=mounts,
            ownership=state.ownership,
            job_id=state.key[0],
            attempt_no=state.key[1],
            user=self._container_user(state.workspace),
            platform=state.platform,
        )
        result = _run_docker_text(
            cmd,
            env=self._control_env(),
            timeout=self.config.cleanup_timeout_s,
        )
        if not result.ok:
            return False
        return True

    def _start_container(self, name: str) -> _DockerResult:
        return _run_docker_text(
            [self.config.docker_bin, "start", name],
            env=self._control_env(),
            timeout=self.config.cleanup_timeout_s,
        )

    def _remove_container(self, name: str, *, timeout: float | None = None) -> bool:
        effective = self.config.cleanup_timeout_s if timeout is None else float(timeout)
        result = _run_docker_text(
            [self.config.docker_bin, "rm", "-f", name],
            env=self._control_env(),
            timeout=effective,
        )
        return result.ok or result.missing("no such container")

    def _cleanup_edit_state(self, state: _EditState) -> dict[str, bool]:
        results: dict[str, bool] = {}
        if state.container_created:
            results["container_removed"] = self._remove_container(state.edit_container)
        else:
            results["container_removed"] = True
        if state.network_created and state.proxy_connected:
            try:
                results["proxy_disconnected"] = bool(
                    self._proxy.disconnect_attempt_network(
                        state.network_name,
                        force=True,
                        timeout=self.config.cleanup_timeout_s,
                    )
                )
            except Exception:
                results["proxy_disconnected"] = False
        else:
            results["proxy_disconnected"] = True
        if state.network_created:
            result = _run_docker_text(
                [self.config.docker_bin, "network", "rm", state.network_name],
                env=self._control_env(),
                timeout=self.config.cleanup_timeout_s,
            )
            results["network_removed"] = result.ok or result.missing("no such network")
        else:
            results["network_removed"] = True
        for index, path in enumerate(state.temp_dirs):
            results[f"temp_removed_{index}"] = _remove_path_with_timeout(
                path, self.config.cleanup_timeout_s
            )
        return results

    def _revoke_token(self, reg: Any) -> int | None:
        """Revoke one token without overtaking a registration that is being loaded."""
        token_id = str(getattr(reg, "token_id", ""))
        with self._proxy_token_lock:
            # request_stop() and the attempt's own cleanup may both revoke it.
            if token_id in self._revoked_generations:
                return self._revoked_generations[token_id]
            try:
                generation = self._proxy.revoke_token(
                    token=getattr(reg, "token", None),
                    token_id=token_id,
                )
            except Exception:
                return None
            if generation is not None:
                self._revoked_generations[token_id] = generation
            return generation

    def _revoke_and_finalize(self, reg: Any) -> dict[str, int | None]:
        token_id = str(getattr(reg, "token_id", ""))
        # Waiting for another attempt's registration must not consume the stats
        # timeout, so the deadline starts after the first revoke.
        generation = self._revoke_token(reg)
        timeout = max(0.001, float(self.config.stats_timeout_s))
        deadline = time.monotonic() + timeout
        stats: Mapping[str, Any] | None = None
        extended = False
        has_stats_file = hasattr(self._proxy, "stats_file")
        while True:
            remaining = max(0.0, deadline - time.monotonic())
            try:
                stats = self._proxy.finalize_stats(
                    token_id,
                    generation,
                    timeout=remaining,
                )
            except Exception:
                stats = None
            if _attempt_stats_finalized(stats, token_id):
                break
            if stats is None and not has_stats_file:
                break
            if stats is None and not extended:
                deadline = time.monotonic() + min(5.0, max(1.0, timeout))
                extended = True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(0.02, remaining))
            if generation is None:
                generation = self._revoke_token(reg)
        available = stats if isinstance(stats, Mapping) else None
        counters = _extract_audit_counters(available, token_id)
        counters.update(_extract_optional_counters(available, token_id))
        return counters

    def _register_attempt_token(
        self, state: _EditState, request: ExecutionRequest, container_ip: str
    ) -> Any:
        """Register the attempt's token and wait until the proxy has loaded it."""
        job_id, attempt_no = state.key
        with self._proxy_token_lock:
            reg = self._proxy.register_token(
                job_id=str(job_id),
                attempt=attempt_no,
                container_ip=container_ip,
                token_id=f"{job_id}:{attempt_no}",
            )
            state.registration = reg
            state.token_id = str(getattr(reg, "token_id", f"{job_id}:{attempt_no}"))
            with self._lock:
                self._active_tokens[state.token_id] = reg
            self._emit_runtime(request, {"proxy_token_id": state.token_id})
            loaded = self._proxy.wait_for_generation(
                int(getattr(reg, "generation", 0)),
                token_id=state.token_id,
                container_ip=container_ip,
                timeout=self.config.register_timeout_s,
            )
        if not loaded:
            raise RunnerExecutionError(
                "proxy token generation was not loaded before timeout; refusing docker exec"
            )
        return reg

    def _revoke_after_failure(self, state: _EditState) -> None:
        """Revoke the token, if there is one, while another exception is on its way."""
        if state.registration is None:
            return
        try:
            if self._canceller.cancelled:
                # An interrupted attempt records no counters, so it does not wait for
                # the proxy to finalize them.
                self._revoke_token(state.registration)
            else:
                self._revoke_and_finalize(state.registration)
        except BaseException:
            pass

    def _forget_active_token(self, state: _EditState) -> None:
        if state.token_id is not None:
            with self._lock:
                self._active_tokens.pop(state.token_id, None)

    @staticmethod
    def _agent_execution(
        state: _EditState,
        exec_result: _AgentExecResult,
        counters: Mapping[str, int | None],
        report: Any,
        *,
        oom: bool,
    ) -> AgentExecution:
        audit_counters = {name: counters.get(name) for name in AUDIT_COUNTER_FIELDS}
        optional_counters = {
            name: value
            for name in OPTIONAL_ATTEMPT_FIELDS
            if (value := counters.get(name)) is not None
            and not isinstance(value, bool)
            and isinstance(value, int)
            and value >= 0
        }
        return AgentExecution(
            exit_code=exec_result.exit_code,
            report=report,
            stop_reason=report.stop_reason,
            agent_executed_after_last_edit=None,
            interrupted=False,
            deadline_exceeded=exec_result.timed_out,
            config_error=False,
            oom=oom,
            logs=exec_result.logs,
            last_error=exec_result.last_error,
            proxy_token_id=state.token_id,
            patch_extracted=True,
            container_owned=True,
            audit_counters=audit_counters,
            optional_counters=optional_counters or None,
            **audit_counters,
        )

    def _exec_agent(
        self,
        state: _EditState,
        request: ExecutionRequest,
        agent_env: Mapping[str, str],
        reg: Any,
        *,
        user: str | None = None,
        pid_file: str | None = None,
    ) -> _AgentExecResult:
        """Run the agent.

        ``pid_file`` is a path in the container that receives the agent's
        ``/proc/<pid>/stat`` line, which names the process and when it started.
        """
        workdir = getattr(request, "adapter_workdir", None) or CONTAINER_WORKDIR
        if not isinstance(workdir, str) or not workdir.startswith("/"):
            workdir = CONTAINER_WORKDIR
        cmd = [self.config.docker_bin, "exec", "-i", "-w", workdir]
        if user is not None:
            cmd.extend(["-u", user])
        for key in sorted(agent_env):
            cmd.extend(["-e", f"{key}={agent_env[key]}"])
        for key in TOKEN_ENV_NAMES:
            cmd.extend(["-e", key])
        cmd.append(state.edit_container)
        wrapper = (
            "IFS= read -r __commandinfer_token || exit 125\n"
            'export COMMANDINFER_API_KEY="$__commandinfer_token" '
            'OPENAI_API_KEY="$__commandinfer_token"\n'
            "unset __commandinfer_token\n"
        )
        arguments = list(state.assets.container_argv)
        if pid_file is not None:
            wrapper += (
                'read -r __commandinfer_stat < "/proc/$$/stat" || exit 125\n'
                'printf "%s\\n" "$__commandinfer_stat" > "$1" || exit 125\n'
                "unset __commandinfer_stat\nshift\n"
            )
            arguments.insert(0, pid_file)
        wrapper += 'exec "$@"\n'
        cmd.extend(["/bin/sh", "-c", wrapper, "sh", *arguments])
        exec_env = self._control_env()
        # The value-less -e flags need a client-side value to exist, but the
        # raw token is passed over stdin and the wrapper replaces the
        # placeholder before exec'ing the agent.  The raw token therefore
        # never appears in any docker argv or environment.
        placeholder = "commandinfer-ephemeral-token-from-stdin"
        for key in TOKEN_ENV_NAMES:
            exec_env[key] = placeholder
        raw_token = str(getattr(reg, "token", ""))
        timeout = request.timeout_seconds
        if timeout is None:
            timeout = self.config.edit_timeout_s
        timeout_seconds = float(timeout)
        result = self._exec_streaming(
            cmd,
            env=exec_env,
            timeout=timeout_seconds,
            input_bytes=(raw_token + "\n").encode("utf-8"),
            max_stdout=self.config.max_log_bytes,
            merge_stderr=True,
        )
        logs = result.stdout.decode("utf-8", errors="replace")
        if result.truncated:
            logs += "\n[output truncated]\n"
        if result.timed_out:
            return _AgentExecResult(
                exit_code=124,
                logs=logs,
                timed_out=True,
                last_error="agent execution timed out",
            )
        if result.error is not None or result.returncode is None:
            return _AgentExecResult(
                exit_code=1,
                logs=logs,
                timed_out=False,
                last_error=result.error or "agent execution failed to start",
            )
        return _AgentExecResult(
            exit_code=int(result.returncode),
            logs=logs,
            timed_out=False,
            last_error=None if result.returncode == 0 else f"agent exited {result.returncode}",
        )

    def _inspect_oom(self, container_name: str) -> bool:
        result = _run_docker_text(
            [
                self.config.docker_bin,
                "inspect",
                "--format",
                "{{json .State.OOMKilled}}",
                container_name,
            ],
            env=self._control_env(),
            timeout=self.config.cleanup_timeout_s,
        )
        if not result.ok:
            return False
        return result.stdout.strip().lower() == "true"

    def run_agent(self, request: ExecutionRequest) -> AgentExecution:
        job = request.job
        attempt = request.attempt
        self._canceller.raise_if_cancelled()
        workspace = Path(request.workspace)
        if not workspace.is_dir():
            raise RunnerExecutionError("attempt workspace is missing")
        job_id = int(getattr(job, "id", 0))
        attempt_no = int(getattr(attempt, "attempt_no", 0))
        key = (job_id, attempt_no)
        image_ref = self._resolve_image_ref(job)
        image = inspect_and_pin_image(
            image_ref,
            platform=getattr(job, "docker_platform", None),
            docker_bin=self.config.docker_bin,
            expected_digest=getattr(job, "image_digest", None),
            extra_secret_envs=self._extra_secret_envs,
        )
        assets = resolve_agent_assets(job, request.invocation, image)
        proxy_url = str(self._proxy.proxy_url)
        agent_env = self._build_agent_env(request, proxy_url)

        suffix = secrets.token_hex(4)
        ownership = secrets.token_hex(16)
        network_name = vllm_proxy.build_attempt_network_name(
            f"job-{job_id}-a{attempt_no}",
            unique_suffix=suffix,
        )
        edit_container = f"ci-edit-{job_id}-{attempt_no}-{suffix}"
        verify_container = f"ci-verify-{job_id}-{attempt_no}-{suffix}"
        verify_root = _reserve_verify_root(workspace, job_id, attempt_no)
        out_dir: Path | None = None
        config_dir: Path | None = None
        temp_dirs: tuple[Path, ...] = ()
        state: _EditState | None = None
        counters_finalized = False
        try:
            out_dir, config_dir, temp_dirs = self._create_temp_dirs(
                workspace, assets, job_id, attempt_no
            )
            metadata: dict[str, Any] = {
                "host": socket.gethostname(),
                "pid": os.getpid(),
                "start_time": _process_start_time(os.getpid(), self._extra_secret_envs),
                "ownership": ownership,
                "drain_id": getattr(attempt, "drain_id", None),
                "edit_container": edit_container,
                "verify_container": verify_container,
                "network_name": network_name,
                "workspaces": [
                    str(workspace.resolve()),
                    *[str(path.resolve()) for path in temp_dirs],
                    str(verify_root.resolve()),
                ],
            }
            state = _EditState(
                key=key,
                image=image,
                assets=assets,
                ownership=ownership,
                network_name=network_name,
                edit_container=edit_container,
                verify_container=verify_container,
                workspace=workspace,
                out_dir=out_dir,
                config_dir=config_dir,
                temp_dirs=temp_dirs,
                platform=self._container_platform(job),
            )
            self._emit_runtime(
                request,
                {"runner_metadata_json": metadata, "container_owned": True},
            )
            state.network_created = True
            self._create_attempt_network(state)
            state.proxy_connected = True
            self._proxy.connect_attempt_network(network_name)
            mounts = self._edit_mounts(state)
            state.container_created = True
            if not self._create_idle_container(
                state,
                role="edit",
                name=edit_container,
                network=network_name,
                mounts=mounts,
            ):
                raise RunnerExecutionError("failed to create edit container")
            start = self._start_container(edit_container)
            if not start.ok:
                raise RunnerExecutionError(f"failed to start edit container: {start.detail()}")
            self._prepare_edit_container(state, request)
            container_ip = _container_ip(
                self.config.docker_bin,
                edit_container,
                network_name,
                env=self._control_env(),
                timeout=self.config.cleanup_timeout_s,
            )
            if container_ip is None:
                raise RunnerExecutionError("edit container did not receive an IP address")
            reg = self._register_attempt_token(state, request, container_ip)
            exec_result = self._exec_agent(state, request, agent_env, reg)
            counters = self._revoke_and_finalize(reg)
            counters_finalized = True
        except BaseException:
            try:
                if state is not None and not counters_finalized:
                    self._revoke_after_failure(state)
            finally:
                if state is not None:
                    self._cleanup_edit_state(state)
                else:
                    for path in temp_dirs:
                        _remove_path_with_timeout(path, self.config.cleanup_timeout_s)
            raise
        finally:
            if state is not None:
                self._forget_active_token(state)
        assert state is not None and out_dir is not None
        oom = self._inspect_oom(edit_container)
        try:
            self._settle_edit_container(state)
        except BaseException:
            self._cleanup_edit_state(state)
            raise
        report = _read_agent_report(out_dir)
        execution = self._agent_execution(state, exec_result, counters, report, oom=oom)
        with self._lock:
            self._states[key] = state
            self._attempt_info[key] = _AttemptInfo(
                ownership=ownership,
                verify_container=verify_container,
                image=image,
                verify_root=verify_root,
            )
        return execution

    def _run_in_edit(
        self,
        state: _EditState,
        argv: Sequence[str],
        *,
        timeout: float,
        max_stdout: int,
        env: Mapping[str, str] | None = None,
        input_bytes: bytes | None = None,
    ) -> _StreamResult:
        cmd = [self.config.docker_bin, "exec", "-i"]
        for name, value in (env or {}).items():
            cmd.extend(["-e", f"{name}={value}"])
        cmd.extend([state.edit_container, *argv])
        return self._exec_streaming(
            cmd,
            env=self._control_env(),
            timeout=timeout,
            max_stdout=max_stdout,
            max_stderr=65536,
            input_bytes=input_bytes,
        )

    @staticmethod
    def _git_prefix() -> list[str]:
        return [
            "git",
            "-C",
            CONTAINER_WORKDIR,
            "-c",
            "core.fsmonitor=false",
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            f"safe.directory={CONTAINER_WORKDIR}",
            "-c",
            "protocol.allow=never",
        ]

    def _extract_patch_from_container(
        self,
        state: _EditState,
        request: ExecutionRequest,
    ) -> bytes:
        base_sha = getattr(request, "base_sha", None)
        if not isinstance(base_sha, str) or not FULL_SHA_RE.fullmatch(base_sha):
            raise PatchExtractionError("base_sha must be a full 40-character SHA")
        git = self._git_prefix()
        timeout = self.config.git_timeout_s
        verify = self._run_in_edit(
            state,
            [*git, "rev-parse", "--verify", f"{base_sha}^{{commit}}"],
            timeout=timeout,
            max_stdout=4096,
        )
        if verify.timed_out or verify.error or verify.returncode != 0:
            detail = verify.error or verify.stderr.decode("utf-8", errors="replace")
            raise PatchExtractionError(
                f"failed to verify base_sha in edit container: {_truncate(detail)}"
            )
        resolved = verify.stdout.decode("utf-8", errors="replace").strip()
        if resolved != base_sha:
            raise PatchExtractionError("edit container base_sha does not match the job base_sha")
        untracked = self._run_in_edit(
            state,
            [*git, "ls-files", "--others", "--exclude-standard", "-z"],
            timeout=timeout,
            max_stdout=8 * 1024 * 1024,
        )
        if untracked.timed_out or untracked.error or untracked.returncode != 0:
            detail = untracked.error or untracked.stderr.decode("utf-8", errors="replace")
            raise PatchExtractionError(
                f"failed to list untracked files in edit container: {_truncate(detail)}"
            )
        if untracked.truncated:
            raise PatchExtractionError("untracked file listing exceeded the size limit")
        raw_paths = [
            part
            for part in untracked.stdout.decode("utf-8", errors="surrogateescape").split("\x00")
            if part
        ]
        paths_to_add: list[str] = []
        for relative in raw_paths:
            posix = PurePosixPath(relative)
            if posix.is_absolute() or any(part == ".." for part in posix.parts):
                raise PatchExtractionError("untracked path escaped the workspace")
            if _is_excluded_path(relative):
                continue
            paths_to_add.append(relative)
        for start in range(0, len(paths_to_add), 200):
            chunk = paths_to_add[start : start + 200]
            add = self._run_in_edit(
                state,
                [*git, "add", "-N", "--", *chunk],
                timeout=timeout,
                max_stdout=4096,
            )
            if add.timed_out or add.error or add.returncode != 0:
                detail = add.error or add.stderr.decode("utf-8", errors="replace")
                raise PatchExtractionError(
                    f"failed to register untracked files in edit container: {_truncate(detail)}"
                )
        max_patch_stdout = self.config.max_patch_bytes + 65536
        diff = self._run_in_edit(
            state,
            [
                *git,
                "diff",
                "--no-ext-diff",
                "--no-textconv",
                "--binary",
                base_sha,
                "--",
                ".",
                *_diff_exclude_pathspecs(),
            ],
            timeout=timeout,
            max_stdout=max_patch_stdout,
        )
        if diff.timed_out:
            raise PatchExtractionError("patch extraction timed out")
        if diff.truncated:
            raise PatchExtractionError("patch extraction exceeded the size limit")
        if diff.error or diff.returncode != 0:
            detail = diff.error or diff.stderr.decode("utf-8", errors="replace")
            raise PatchExtractionError(f"patch extraction failed: {_truncate(detail)}")
        return diff.stdout

    def collect_patch(self, request: ExecutionRequest) -> bytes:
        key = (int(getattr(request.job, "id", 0)), int(getattr(request.attempt, "attempt_no", 0)))
        with self._lock:
            state = self._states.pop(key, None)
        if state is None:
            raise PatchExtractionError("no active edit environment for this attempt")
        try:
            patch = self._extract_patch_from_container(state, request)
        except BaseException:
            self._cleanup_edit_state(state)
            raise
        self._cleanup_edit_state(state)
        return patch

    def cleanup_attempt(self, request: Any) -> None:
        """Release what an attempt still holds; safe to call more than once.

        ``request`` needs only ``job.id`` and ``attempt.attempt_no``.
        """
        key = (int(getattr(request.job, "id", 0)), int(getattr(request.attempt, "attempt_no", 0)))
        with self._lock:
            state = self._states.pop(key, None)
            self._attempt_info.pop(key, None)
        if state is not None:
            self._cleanup_edit_state(state)

    def _run_git_host(
        self,
        argv: Sequence[str],
        *,
        cwd: Path | None,
        env: Mapping[str, str],
        input_bytes: bytes | None = None,
        timeout: float,
    ) -> subprocess.CompletedProcess[bytes] | None:
        try:
            return subprocess.run(
                list(argv),
                cwd=str(cwd) if cwd is not None else None,
                input=input_bytes,
                capture_output=True,
                env=dict(env),
                shell=False,
                check=False,
                timeout=timeout,
            )
        except (OSError, subprocess.SubprocessError):
            return None

    def _clone_repo_at_base(
        self,
        repo_path: Path,
        dest: Path,
        base_sha: str,
        env: Mapping[str, str],
    ) -> None:
        timeout = self.config.git_timeout_s
        clone = self._run_git_host(
            [
                "git",
                "-c",
                "core.hooksPath=/dev/null",
                "-c",
                "core.fsmonitor=false",
                "clone",
                "--local",
                "--no-hardlinks",
                "--no-checkout",
                str(repo_path),
                str(dest),
            ],
            cwd=dest.parent,
            env=env,
            timeout=timeout,
        )
        if clone is None or clone.returncode != 0:
            detail = "" if clone is None else clone.stderr.decode("utf-8", errors="replace")
            raise RunnerExecutionError(f"verify clone failed: {_truncate(detail)}")
        for key, value in (("core.hooksPath", "/dev/null"), ("core.fsmonitor", "false")):
            configured = self._run_git_host(
                ["git", "config", key, value],
                cwd=dest,
                env=env,
                timeout=timeout,
            )
            if configured is None or configured.returncode != 0:
                raise RunnerExecutionError(f"verify git config failed for {key}")
        checkout = self._run_git_host(
            [
                "git",
                "-c",
                "core.hooksPath=/dev/null",
                "-c",
                "core.fsmonitor=false",
                "checkout",
                "--detach",
                base_sha,
            ],
            cwd=dest,
            env=env,
            timeout=timeout,
        )
        if checkout is None or checkout.returncode != 0:
            detail = "" if checkout is None else checkout.stderr.decode("utf-8", errors="replace")
            raise RunnerExecutionError(f"verify git checkout failed: {_truncate(detail)}")
        remote = self._run_git_host(
            ["git", "remote", "remove", "origin"],
            cwd=dest,
            env=env,
            timeout=timeout,
        )
        if remote is None or remote.returncode != 0:
            raise RunnerExecutionError("verify git remote remove failed")
        _remove_path(dest / ".git" / "hooks")

    def _apply_verify_patch(
        self,
        repo_dir: Path,
        patch: bytes,
        env: Mapping[str, str],
    ) -> None:
        if not patch:
            return
        timeout = self.config.git_timeout_s
        for extra in (("--check",), ()):
            argv = [
                "git",
                "-C",
                str(repo_dir),
                "-c",
                "core.hooksPath=/dev/null",
                "-c",
                "core.fsmonitor=false",
                "apply",
                *extra,
                "-",
            ]
            result = self._run_git_host(
                argv,
                cwd=repo_dir,
                env=env,
                input_bytes=patch,
                timeout=timeout,
            )
            if result is None or result.returncode != 0:
                detail = "" if result is None else result.stderr.decode("utf-8", errors="replace")
                raise RunnerExecutionError(
                    f"quarantined patch could not be applied: {_truncate(detail)}"
                )

    def _cleanup_verify(
        self,
        container_name: str,
        container_created: bool,
        verify_root: Path | None,
    ) -> None:
        if container_created:
            self._remove_container(container_name)
        if verify_root is not None:
            _remove_path_with_timeout(verify_root, self.config.cleanup_timeout_s)

    def run_verify(self, request: ExecutionRequest, patch: bytes) -> VerifyExecution:
        verify_cmd = getattr(request, "verify_cmd", None)
        if not isinstance(verify_cmd, str) or not verify_cmd.strip():
            return VerifyExecution(verify_executed=False)
        if isinstance(patch, (bytearray, memoryview)):
            patch = bytes(patch)
        if not isinstance(patch, bytes):
            raise RunnerExecutionError("verify patch must be bytes")
        if patch:
            try:
                inspect_patch_bytes(patch)
            except PatchInspectionError as exc:
                return VerifyExecution(
                    verify_start_failed=True,
                    logs=f"patch failed safety inspection before verify: {exc}",
                )
        job = request.job
        attempt = request.attempt
        job_id = int(getattr(job, "id", 0))
        attempt_no = int(getattr(attempt, "attempt_no", 0))
        key = (job_id, attempt_no)
        info = self._attempt_info.get(key)
        container_name = info.verify_container if info else f"ci-verify-{job_id}-{attempt_no}"
        ownership = info.ownership if info else secrets.token_hex(16)
        verify_root: Path | None = None
        container_created = False
        try:
            image_ref = self._resolve_image_ref(job)
            expected_digest = info.image.digest if info else getattr(job, "image_digest", None)
            image = inspect_and_pin_image(
                image_ref,
                platform=getattr(job, "docker_platform", None),
                docker_bin=self.config.docker_bin,
                expected_digest=expected_digest,
                extra_secret_envs=self._extra_secret_envs,
            )
            repo_path_raw = getattr(job, "repo_path", None)
            base_sha = getattr(request, "base_sha", None)
            if not isinstance(repo_path_raw, str) or not repo_path_raw.strip():
                raise RunnerExecutionError("verify requires job.repo_path")
            if not isinstance(base_sha, str) or not FULL_SHA_RE.fullmatch(base_sha):
                raise RunnerExecutionError("verify requires a full base_sha")
            workspace = Path(request.workspace)
            parent = workspace.parent
            if not parent.is_dir():
                raise RunnerExecutionError("verify workspace parent directory is missing")
            reserved_verify_root = info.verify_root if info is not None else None
            if reserved_verify_root is not None:
                os.mkdir(reserved_verify_root, 0o700)
                verify_root = reserved_verify_root
                os.chmod(verify_root, 0o700)
            else:
                verify_root = Path(
                    tempfile.mkdtemp(
                        prefix=f"{job_id}-a{attempt_no}-verify-",
                        dir=str(parent),
                    )
                )
                os.chmod(verify_root, 0o700)
            repo_dir = verify_root / "repo"
            git_env = _safe_child_env(self._extra_secret_envs)
            self._clone_repo_at_base(
                Path(repo_path_raw).expanduser(),
                repo_dir,
                base_sha,
                git_env,
            )
            self._apply_verify_patch(repo_dir, patch, git_env)
            created = _run_docker_text(
                _container_create_command(
                    self.config,
                    role="verify",
                    name=container_name,
                    image_id=image.digest,
                    network="none",
                    mounts=(ContainerMount(repo_dir, CONTAINER_WORKDIR, False),),
                    ownership=ownership,
                    job_id=job_id,
                    attempt_no=attempt_no,
                    user=self._container_user(repo_dir),
                ),
                env=self._control_env(),
                timeout=self.config.cleanup_timeout_s,
            )
            if not created.ok:
                return VerifyExecution(
                    verify_start_failed=True,
                    logs=f"failed to create verify container: {created.detail()}\n",
                )
            container_created = True
            started = self._start_container(container_name)
            if not started.ok:
                return VerifyExecution(
                    verify_start_failed=True,
                    logs=f"failed to start verify container: {started.detail()}\n",
                )
            timeout = request.timeout_seconds
            if timeout is None:
                timeout = self.config.verify_timeout_s
            result = self._exec_streaming(
                [
                    self.config.docker_bin,
                    "exec",
                    "-i",
                    "-w",
                    CONTAINER_WORKDIR,
                    container_name,
                    "/bin/sh",
                    "-c",
                    verify_cmd,
                ],
                env=self._control_env(),
                timeout=float(timeout),
                max_stdout=self.config.max_log_bytes,
                merge_stderr=True,
            )
            logs = result.stdout.decode("utf-8", errors="replace")
            if result.truncated:
                logs += "\n[output truncated]\n"
            if result.timed_out:
                return VerifyExecution(
                    verify_executed=True,
                    verify_passed=False,
                    verify_exit_code=124,
                    logs=logs,
                )
            if result.error is not None or result.returncode is None:
                return VerifyExecution(
                    verify_start_failed=True,
                    logs=logs + f"\nverify execution failed to start: {result.error or ''}\n",
                )
            exit_code = int(result.returncode)
            return VerifyExecution(
                verify_executed=True,
                verify_passed=exit_code == 0,
                verify_exit_code=exit_code,
                logs=logs,
            )
        except AttemptInterruptedError:
            raise
        except Exception as exc:
            self._canceller.raise_if_cancelled()
            return VerifyExecution(
                verify_start_failed=True,
                logs=f"verify failed to start: {_truncate(str(exc))}\n",
            )
        finally:
            self._cleanup_verify(container_name, container_created, verify_root)
            with self._lock:
                self._attempt_info.pop(key, None)


def _coerce_metadata(metadata: Any) -> Mapping[str, Any] | None:
    if isinstance(metadata, Mapping):
        return metadata
    if isinstance(metadata, str):
        try:
            parsed = json.loads(metadata)
        except ValueError:
            return None
        return parsed if isinstance(parsed, Mapping) else None
    return None


def _labels_match(labels: Any, ownership: str) -> bool:
    if not isinstance(labels, Mapping):
        return False
    return labels.get("managed_by") == "commandinfer" and (
        labels.get(OWNERSHIP_LABEL_KEY) == ownership
    )


_ANONYMOUS_VOLUME_RE = re.compile(r"^[0-9a-f]{64}$")
COMPOSE_PROJECT_LABEL_KEY = "com.docker.compose.project"
_COMPOSE_REMOVAL_ROUNDS = 3
# The Docker daemon may still finish what a killed ``compose up`` asked for.
KILLED_COMPOSE_WAIT_SECONDS = 1.0


def harbor_compose_projects(project: str) -> tuple[str, ...]:
    """Return the Compose projects of a Harbor trial: the task's and that of its verifier.

    Harbor names both after the trial.  The second exists only while a separate verifier runs.
    """
    trial = project.removesuffix("__env")
    return (project,) if trial == project else (project, f"{trial}__verifier__trial")


def remove_owned_compose_project(
    project: str,
    ownership: str,
    *,
    docker_bin: str = "docker",
    env: Mapping[str, str],
    timeout: float,
    anonymous_volumes: set[str] | None = None,
) -> bool:
    """Remove the containers, networks and volumes of one attempt's Compose project.

    Only resources with the attempt's ownership label are removed, and images never.
    Volumes without a name cannot carry a label; they go with the container that owns
    them.  ``anonymous_volumes`` carries the names found by an earlier call for the same
    project, so a later call still has to see them gone.  Returns ``True`` only when a
    last look finds nothing of the project.
    """

    def run(*args: str) -> _DockerResult:
        return _run_docker_text([docker_bin, *args], env=env, timeout=timeout)

    def listed(kind: str) -> list[str] | None:
        command = {
            "container": ("ps", "-a", "-q", "--no-trunc"),
            "network": ("network", "ls", "-q", "--no-trunc"),
            "volume": ("volume", "ls", "-q"),
        }[kind]
        result = run(*command, "--filter", f"label={COMPOSE_PROJECT_LABEL_KEY}={project}")
        return result.stdout.split() if result.ok else None

    def inspected(kind: str, name: str) -> Mapping[str, Any] | None:
        prefix = () if kind == "container" else (kind,)
        result = run(*prefix, "inspect", "--format", "{{json .}}", name)
        if not result.ok:
            return None
        try:
            data = json.loads(result.stdout.strip() or "null")
        except ValueError:
            return None
        return data if isinstance(data, Mapping) else None

    def owned(kind: str, data: Mapping[str, Any]) -> bool:
        holder = data.get("Config") if kind == "container" else data
        return isinstance(holder, Mapping) and _labels_match(holder.get("Labels"), ownership)

    anonymous: set[str] = set() if anonymous_volumes is None else anonymous_volumes
    for _ in range(_COMPOSE_REMOVAL_ROUNDS):
        left = 0
        for kind in ("container", "network", "volume"):
            names = listed(kind)
            if names is None:
                return False
            left += len(names)
            for name in names:
                data = inspected(kind, name)
                if data is None or not owned(kind, data):
                    continue
                if kind == "container":
                    for mount in data.get("Mounts") or ():
                        volume = mount.get("Name") if isinstance(mount, Mapping) else None
                        if isinstance(volume, str) and _ANONYMOUS_VOLUME_RE.fullmatch(volume):
                            anonymous.add(volume)
                    run("rm", "-f", "-v", name)
                else:
                    run(kind, "rm", name)
        if not left:
            break
    else:
        # The rounds above removed something each time, so look once more.
        if any(listed(kind) != [] for kind in ("container", "network", "volume")):
            return False
    for volume in sorted(anonymous):
        result = run("volume", "inspect", "--format", "{{json .Name}}", volume)
        if result.ok or not result.missing("no such"):
            return False
    return True


def stop_process_group(
    pid: int, *, timeout: float = 5.0, leader: subprocess.Popen[bytes] | None = None
) -> bool:
    """Kill the process group that ``pid`` leads; return whether nothing of it is left.

    ``leader`` is that process when it is a child of this one, which has to reap it.
    """
    deadline = time.monotonic() + timeout
    while True:
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            return True
        except PermissionError:
            # macOS says so for a group of zombies; their parent reaps them soon.
            pass
        if leader is not None:
            leader.poll()
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)


def _stop_recorded_process(record: Any, extra_secret_envs: Iterable[str]) -> tuple[bool, bool]:
    """Stop the process group an earlier drain noted, unless the id has a new owner.

    Return whether nothing of it is left, and whether it was still running.
    """
    if not isinstance(record, Mapping) or record.get("host") != socket.gethostname():
        return False, False
    pid = record.get("pid")
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 1:
        return False, False
    noted = record.get("start_time")
    if not isinstance(noted, str) or not noted.strip():
        # Nothing can prove whose process this is, so it is never stopped.
        for look in (os.kill, os.killpg):
            try:
                look(pid, 0)
            except ProcessLookupError:
                continue
            except OSError:
                pass
            return False, False
        return True, False
    current = _process_start_time(pid, extra_secret_envs)
    if current is not None and current != noted:
        return True, False
    if current is None:
        # Without its leader, nothing proves whose group it is, so it is only looked for.
        try:
            os.killpg(pid, 0)
        except ProcessLookupError:
            return True, False
        except OSError:
            pass
        return False, False
    return stop_process_group(pid), True


def reclaim_owned_docker_resources(
    metadata: Mapping[str, Any] | str | None,
    *,
    docker_bin: str = "docker",
    workspaces_dir: str | Path | None = None,
    cleanup_timeout_s: float = 15.0,
    extra_secret_envs: Iterable[str] = (),
) -> bool:
    """Reclaim leftover containers, network and temp dirs owned by one attempt.

    Containers and networks are removed only when their ``docker inspect``
    labels carry ``managed_by=commandinfer`` and the exact ownership token from
    ``metadata``.  Unrelated resources with a colliding name are never deleted.
    Every cleanup step is independent: a failure is recorded but later steps
    still run.  Returns ``True`` only when no step failed.

    An attempt with a ``compose_project`` (see :mod:`commandinfer.runners.harbor`) also
    has its recorded Harbor process group stopped and everything of the project, and of
    that of its separate verifier, removed.
    """
    meta = _coerce_metadata(metadata)
    if meta is None:
        return False
    ownership = meta.get("ownership")
    if not isinstance(ownership, str) or not ownership.strip():
        return False
    if not isinstance(docker_bin, str) or not docker_bin.strip():
        return False
    env = _safe_child_env(extra_secret_envs)
    timeout = max(0.001, float(cleanup_timeout_s))
    failed = False
    project = meta.get("compose_project")
    if isinstance(project, str) and project.strip():
        process = meta.get("harbor_process")
        killed = False
        if process is not None:
            gone, killed = _stop_recorded_process(process, extra_secret_envs)
            failed = not gone
        projects = harbor_compose_projects(project.strip())
        anonymous_by_project: dict[str, set[str]] = {name: set() for name in projects}
        for final in (False, True):
            removed = [
                remove_owned_compose_project(
                    name,
                    ownership,
                    docker_bin=docker_bin,
                    env=env,
                    timeout=timeout,
                    anonymous_volumes=anonymous_by_project[name],
                )
                for name in projects
            ]
            if final or not killed:
                break
            time.sleep(KILLED_COMPOSE_WAIT_SECONDS)
        if not all(removed):
            failed = True
    containers: list[str] = []
    for key in ("edit_container", "verify_container"):
        value = meta.get(key)
        if isinstance(value, str) and value.strip() and value.strip() not in containers:
            containers.append(value.strip())
    raw_containers = meta.get("containers")
    if isinstance(raw_containers, Sequence) and not isinstance(raw_containers, (str, bytes)):
        for value in raw_containers:
            if isinstance(value, str) and value.strip() and value.strip() not in containers:
                containers.append(value.strip())
    for name in containers:
        inspect_result = _run_docker_text(
            [docker_bin, "inspect", "--format", "{{json .Config.Labels}}", name],
            env=env,
            timeout=timeout,
        )
        if not inspect_result.ok:
            if not inspect_result.missing("no such"):
                failed = True
            continue
        try:
            labels = json.loads(inspect_result.stdout.strip() or "null")
        except ValueError:
            failed = True
            continue
        if not _labels_match(labels, ownership):
            continue
        remove_result = _run_docker_text(
            [docker_bin, "rm", "-f", name],
            env=env,
            timeout=timeout,
        )
        if not remove_result.ok and not remove_result.missing("no such container"):
            failed = True
    network_name = meta.get("network_name")
    if isinstance(network_name, str) and network_name.strip():
        network_name = network_name.strip()
        network_missing = ("no such", f"network {network_name.lower()} not found")
        inspect_result = _run_docker_text(
            [
                docker_bin,
                "network",
                "inspect",
                "--format",
                "{{json .Labels}}",
                network_name,
            ],
            env=env,
            timeout=timeout,
        )
        if not inspect_result.ok:
            if not inspect_result.missing(*network_missing):
                failed = True
        else:
            try:
                labels = json.loads(inspect_result.stdout.strip() or "null")
            except ValueError:
                failed = True
                labels = None
            if labels is not None and _labels_match(labels, ownership):
                network_rm = _run_docker_text(
                    [docker_bin, "network", "rm", network_name],
                    env=env,
                    timeout=timeout,
                )
                if not network_rm.ok and not network_rm.missing(
                    "no such network", network_missing[1]
                ):
                    failed = True
    raw_paths: list[str] = []
    for key in ("workspaces", "temp_dirs"):
        values = meta.get(key)
        if isinstance(values, str):
            raw_paths.append(values)
        elif isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
            raw_paths.extend(value for value in values if isinstance(value, str))
    root: Path | None = None
    if workspaces_dir is not None:
        try:
            root = Path(workspaces_dir).resolve()
        except OSError:
            root = None
    seen_paths: set[str] = set()
    for raw_path in raw_paths:
        if not raw_path.strip() or raw_path in seen_paths:
            continue
        seen_paths.add(raw_path)
        candidate_path = Path(raw_path)
        if root is not None:
            try:
                resolved = candidate_path.resolve()
                resolved.relative_to(root)
            except (OSError, ValueError):
                continue
            if resolved == root:
                continue
        else:
            continue
        if not os.path.lexists(candidate_path):
            continue
        if not _remove_path_with_timeout(candidate_path, timeout):
            failed = True
    return not failed


__all__ = [
    "AGENT_BIN_CONTAINER_DIR",
    "CONFIG_CONTAINER_DIR",
    "DEFAULT_PROBE_IMAGE",
    "EXCLUDED_DIR_NAMES",
    "KILLED_COMPOSE_WAIT_SECONDS",
    "OUT_CONTAINER_DIR",
    "PREFLIGHT_LISTENER_PORT",
    "TOKEN_ENV_NAMES",
    "AgentAssets",
    "AttemptInterruptedError",
    "ContainerMount",
    "DockerAttemptExecutor",
    "DockerIsolationConfig",
    "DrainProxySession",
    "IsolationPreflight",
    "PackageProxySession",
    "PinnedImage",
    "inspect_and_pin_image",
    "preflight_strict_isolation",
    "reclaim_owned_docker_resources",
    "harbor_compose_projects",
    "remove_owned_compose_project",
    "resolve_agent_assets",
    "stop_process_group",
    "validate_elf_binary",
]
