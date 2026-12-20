#!/usr/bin/env python3
"""Per-task SWE-bench runner supporting both Docker-container and Host execution modes.

Designed to be invoked by ``commandinfer batch`` (via ``tasks.jsonl``), injecting
CommandInfer's vLLM endpoint environment variables (``COMMANDINFER_*`` and
OpenAI-compatible ``OPENAI_BASE_URL`` / ``OPENAI_API_KEY``), executing
CommandAgent either inside the official per-instance SWE-bench Docker container
(with ``conda testbed`` on ``PATH``) or on a host git worktree, extracting a
clean ``git diff`` patch and ``events.jsonl``, and guaranteeing strict Docker
container lifecycle cleanup (``Unstopped containers: 0``) on normal exit,
non-zero exit, timeout, or SIGINT/SIGTERM.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from commandinfer.vllm_proxy import (  # noqa: E402
    DEFAULT_PROXY_IMAGE,
    PROXY_PLACEHOLDER_API_KEY,
    IsolatedProxyHandle,
    start_isolated_proxy,
    teardown_isolated_proxy,
)

DEFAULT_PLATFORM = "linux/amd64"
DEFAULT_CONDA_ENV = "testbed"
DEFAULT_CONDA_PREFIX = "/opt/miniconda3/envs/testbed"
DEFAULT_CONTAINER_PATH = (
    "/opt/miniconda3/envs/testbed/bin:/opt/miniconda3/bin:"
    "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
)
DEFAULT_EVENTS_IN_CONTAINER = "/out/run/events.jsonl"
EXECUTION_MODES = ("prompt", "plan-run", "ultra-plan-run")
DEFAULT_EXECUTION_MODE = "prompt"
MANAGED_BY_LABEL = "managed_by=commandinfer"
DOCKER_MODE_LABEL = "commandinfer.mode=swebench"
DOCKER_INSTANCE_LABEL = "commandinfer.instance_id"
DOCKER_BATCH_LABEL = "commandinfer.batch_id"

REDACTED_ENV_KEYS = frozenset({"RUNPOD_API_KEY", "HF_TOKEN"})
SECRET_FORWARD_ENV_KEYS = frozenset({"COMMANDINFER_API_KEY", "OPENAI_API_KEY"})
COMMANDINFER_FORWARD_KEYS = (
    "COMMANDINFER_BASE_URL",
    "COMMANDINFER_API_KEY",
    "COMMANDINFER_MODEL",
    "COMMANDINFER_CONTEXT_BUDGET",
)
KEV_FORWARD_KEYS = (
    "KEV_ENABLED",
    "KEV_BASE_URL",
    "KEV_SESSION_ID",
    "KEV_TIMEOUT_MS",
    "KEV_BUDGET_TOKENS",
    "KEV_BYPASS_TOKENS",
    "KEV_MODE",
)


def _is_truthy(val: str | None) -> bool:
    return (val or "").strip().lower() in {"1", "true", "yes", "on"}


# Executed via `bash -c <script> -- <preset> <max_iterations> <chat_timeout_secs> <patch_filename> <execution_mode> [extra_args...]`
CONTAINER_ENTRYPOINT_SCRIPT = r"""
set -u
PRESET="$1"
MAX_ITER="$2"
CHAT_TIMEOUT="$3"
PATCH_FILENAME="$4"
EXEC_MODE="$5"
shift 5

mkdir -p /testbed/.commandagent
cp /in/config.toml /testbed/.commandagent/config.toml
if [ -d /testbed/.git/info ]; then
  if ! grep -qxF ".commandagent/" /testbed/.git/info/exclude 2>/dev/null; then
    echo ".commandagent/" >> /testbed/.git/info/exclude
  fi
fi

PROMPT_TEXT="$(cat /in/prompt.txt)"
if [ "$EXEC_MODE" = "prompt" ]; then
  /usr/local/bin/commandagent \
    --cwd /testbed \
    --preset "$PRESET" \
    --prompt "$PROMPT_TEXT" \
    --yes \
    --max-iterations "$MAX_ITER" \
    --chat-timeout-secs "$CHAT_TIMEOUT" \
    --fresh-session \
    --summary-json \
    "$@"
elif [ "$EXEC_MODE" = "plan-run" ] || [ "$EXEC_MODE" = "ultra-plan-run" ]; then
  /usr/local/bin/commandagent \
    --cwd /testbed \
    --preset "$PRESET" \
    "--${EXEC_MODE}" \
    --yes \
    --max-iterations "$MAX_ITER" \
    --chat-timeout-secs "$CHAT_TIMEOUT" \
    --summary-json \
    "$@" \
    -- \
    "$PROMPT_TEXT"
else
  echo "[swebench_runner] ERROR: unsupported execution_mode: $EXEC_MODE" >&2
  exit 2
fi
CA_RC=$?

for _ca_dir in plans runs repairs; do
  if [ -d "/testbed/.commandagent/${_ca_dir}" ]; then
    mkdir -p "/out/run/${_ca_dir}" 2>/dev/null || true
    cp -r "/testbed/.commandagent/${_ca_dir}/." "/out/run/${_ca_dir}/" 2>/dev/null || true
  fi
done
if [ ! -s /out/run/events.jsonl ] && [ -d /out/run/runs ]; then
  _ev_src="$(find /out/run/runs -maxdepth 2 -name events.jsonl -type f 2>/dev/null | head -n 1)"
  if [ -n "$_ev_src" ]; then
    cp "$_ev_src" /out/run/events.jsonl 2>/dev/null || true
  fi
fi

TMP_PATCH="/out/patches/.${PATCH_FILENAME}.tmp.$$"
git -C /testbed diff > "$TMP_PATCH" 2>/dev/null || true
mv -f "$TMP_PATCH" "/out/patches/${PATCH_FILENAME}" 2>/dev/null || true

exit "$CA_RC"
""".strip()


def derive_swebench_image(
    instance_id: str,
    *,
    arch: str = "x86_64",
    namespace: str = "swebench",
    tag: str = "latest",
) -> str:
    """Derive the official SWE-bench Docker Hub image name for an ``instance_id``."""
    slug = instance_id.strip().lower().replace("__", "_1776_")
    return f"{namespace}/sweb.eval.{arch}.{slug}:{tag}"


KEV_SESSION_ID_MAX_LEN = 128
KEV_DELETE_TIMEOUT_SECS = 3.0


def build_kev_session_id(instance_id: str, *, unique_suffix: str | None = None) -> str:
    """Build a unique per-container CommandKev session ID matching ``[A-Za-z0-9._-]{1,128}``.

    Preserves case so the returned ID starts with ``instance_id`` for standard
    SWE-bench IDs (e.g., ``django__django-10097-a1b2c3d4``), while sanitizing
    disallowed characters and truncating to stay within the proxy allowlist.
    """
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "-", instance_id.strip()).strip(".-")
    if not sanitized:
        sanitized = "session"
    raw_suffix = (unique_suffix or secrets.token_hex(4)).strip()
    suffix = re.sub(r"[^A-Za-z0-9._-]+", "", raw_suffix)[:32] or secrets.token_hex(4)
    max_body = max(1, KEV_SESSION_ID_MAX_LEN - 1 - len(suffix))
    body = sanitized[:max_body].rstrip(".-") or "session"
    return f"{body}-{suffix}"


def delete_kev_session(
    kev_url: str,
    session_id: str,
    *,
    timeout: float = KEV_DELETE_TIMEOUT_SECS,
) -> bool:
    """Send a best-effort ``DELETE /v1/kev/sessions/<session_id>`` to the host Kev server.

    Evicts live per-session state after a container attempt finishes so large
    mixed batches do not hit CommandKev's ``max_sessions`` limit. Never raises;
    a failed DELETE must not fail the task.
    """
    base = kev_url.strip().rstrip("/")
    if not base or not session_id:
        return False
    if base.endswith("/v1/kev"):
        base = base[:-7]
    elif base.endswith("/v1"):
        base = base[:-3]
    url = f"{base}/v1/kev/sessions/{session_id}"
    req = urllib.request.Request(url, method="DELETE")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp.read()
            return 200 <= int(getattr(resp, "status", 200)) < 300
    except Exception:
        return False


def build_container_name(instance_id: str, *, unique_suffix: str | None = None) -> str:
    """Build a valid, unique Docker container name for a SWE-bench task."""
    sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "-", instance_id).strip(".-").lower()
    if not sanitized:
        sanitized = "task"
    suffix = unique_suffix or secrets.token_hex(4)
    # Keep total length comfortable for docker ps / inspection output
    max_body = max(1, 48 - len(suffix))
    return f"ci-sweb-{sanitized[:max_body].rstrip('.-')}-{suffix}"


def collect_container_env(
    host_env: Mapping[str, str],
    *,
    events_path_in_container: str = DEFAULT_EVENTS_IN_CONTAINER,
    conda_env: str = DEFAULT_CONDA_ENV,
    conda_prefix: str = DEFAULT_CONDA_PREFIX,
    container_path: str = DEFAULT_CONTAINER_PATH,
    isolated_proxy_url: str | None = None,
    instance_id: str | None = None,
    session_suffix: str | None = None,
) -> dict[str, str]:
    """Build least-privilege environment variables to inject into the SWE-bench container.

    Forwards ``COMMANDINFER_*``, OpenAI-compatible ``OPENAI_BASE_URL`` /
    ``OPENAI_API_KEY``, and ``COMMANDAGENT_*`` variables while never forwarding
    cloud control-plane secrets (``RUNPOD_API_KEY``, ``HF_TOKEN``).

    When ``isolated_proxy_url`` is set (``--isolate-network`` mode), replaces
    ``COMMANDINFER_BASE_URL`` / ``OPENAI_BASE_URL`` with the in-network proxy
    URL and uses a non-secret placeholder API key so neither the real
    ``COMMANDINFER_API_KEY`` nor the real RunPod hostname enters the task
    container.
    """
    env: dict[str, str] = {}
    for key in COMMANDINFER_FORWARD_KEYS:
        val = host_env.get(key)
        if val is not None:
            env[key] = val

    if isolated_proxy_url:
        env["COMMANDINFER_BASE_URL"] = isolated_proxy_url
        env["OPENAI_BASE_URL"] = isolated_proxy_url
        env["COMMANDINFER_API_KEY"] = PROXY_PLACEHOLDER_API_KEY
        env["OPENAI_API_KEY"] = PROXY_PLACEHOLDER_API_KEY
    else:
        # OpenAI-compatible aliases pointing to the CommandInfer vLLM endpoint
        base_url = host_env.get("COMMANDINFER_BASE_URL") or host_env.get("OPENAI_BASE_URL")
        if base_url:
            env["OPENAI_BASE_URL"] = base_url
        api_key = host_env.get("COMMANDINFER_API_KEY") or host_env.get("OPENAI_API_KEY")
        if api_key is not None:
            env["OPENAI_API_KEY"] = api_key

    # Forward CommandAgent tuning vars (e.g., COMMANDAGENT_COMPATIBLE_REASONING_EFFORT)
    for key, val in host_env.items():
        if key.startswith("COMMANDAGENT_") and key != "COMMANDAGENT_EVAL_EVENTS":
            env[key] = val

    # Opt-in CommandKev Fast Signal Lane forwarding (zero change when KEV_ENABLED is unset/false)
    if _is_truthy(host_env.get("KEV_ENABLED")):
        for key in KEV_FORWARD_KEYS:
            val = host_env.get(key)
            if val is not None:
                env[key] = val
        env["KEV_ENABLED"] = "true"
        if isolated_proxy_url:
            proxy_origin = isolated_proxy_url.rstrip("/")
            if proxy_origin.endswith("/v1"):
                proxy_origin = proxy_origin[:-3]
            env["KEV_BASE_URL"] = proxy_origin
        explicit_session_id = (env.get("KEV_SESSION_ID") or "").strip()
        if explicit_session_id:
            env["KEV_SESSION_ID"] = explicit_session_id
        else:
            env["KEV_SESSION_ID"] = build_kev_session_id(
                instance_id or "session",
                unique_suffix=session_suffix,
            )

    env["COMMANDAGENT_EVAL_EVENTS"] = events_path_in_container
    env["CONDA_DEFAULT_ENV"] = conda_env
    env["CONDA_PREFIX"] = conda_prefix
    env["PATH"] = container_path
    env["PYTHONUNBUFFERED"] = "1"

    for secret_key in REDACTED_ENV_KEYS:
        env.pop(secret_key, None)

    return env


def build_docker_run_cmd(
    *,
    docker_bin: str = "docker",
    container_name: str,
    image: str,
    platform: str,
    instance_id: str,
    commandagent_bin: Path,
    prompt_file: Path,
    config_toml: Path,
    run_dir: Path,
    patch_file: Path,
    container_env: Mapping[str, str],
    preset: str = "commandinfer-swebench",
    max_iterations: int = 40,
    chat_timeout_secs: int = 600,
    execution_mode: str = DEFAULT_EXECUTION_MODE,
    batch_id: str | None = None,
    docker_cpus: float | None = None,
    docker_memory: str | None = None,
    docker_network: str | None = None,
    mount_worktree: Path | None = None,
    extra_commandagent_args: Sequence[str] = (),
) -> list[str]:
    """Construct the ``docker run`` argv list (without ``--rm`` so cleanup/rescue is deterministic)."""
    if execution_mode not in EXECUTION_MODES:
        raise ValueError(
            f"Invalid execution_mode {execution_mode!r}; choose one of {EXECUTION_MODES}"
        )
    cmd: list[str] = [
        docker_bin,
        "run",
        "--name",
        container_name,
        "--platform",
        platform,
        "--label",
        MANAGED_BY_LABEL,
        "--label",
        DOCKER_MODE_LABEL,
        "--label",
        f"{DOCKER_INSTANCE_LABEL}={instance_id}",
    ]
    if batch_id:
        cmd.extend(["--label", f"{DOCKER_BATCH_LABEL}={batch_id}"])

    if docker_network:
        cmd.extend(["--network", docker_network])

    if docker_cpus is not None:
        cmd.extend(["--cpus", f"{docker_cpus:g}"])
    if docker_memory:
        cmd.extend(["--memory", docker_memory])

    # Secret keys are passed without values (`-e KEY`) so Docker inherits them from
    # the docker CLI subprocess environment instead of exposing them in argv / `ps`.
    for key in sorted(container_env.keys()):
        if key in SECRET_FORWARD_ENV_KEYS:
            cmd.extend(["-e", key])
        else:
            cmd.extend(["-e", f"{key}={container_env[key]}"])

    cmd.extend(
        [
            "-v",
            f"{commandagent_bin.resolve()}:/usr/local/bin/commandagent:ro",
            "-v",
            f"{prompt_file.resolve()}:/in/prompt.txt:ro",
            "-v",
            f"{config_toml.resolve()}:/in/config.toml:ro",
            "-v",
            f"{run_dir.resolve()}:/out/run",
            "-v",
            f"{patch_file.parent.resolve()}:/out/patches",
        ]
    )
    if mount_worktree is not None:
        cmd.extend(["-v", f"{mount_worktree.resolve()}:/testbed"])

    cmd.extend(
        [
            image,
            "bash",
            "-c",
            CONTAINER_ENTRYPOINT_SCRIPT,
            "--",
            preset,
            str(max_iterations),
            str(chat_timeout_secs),
            patch_file.name,
            execution_mode,
            *extra_commandagent_args,
        ]
    )
    return cmd


def _rescue_diff_from_container(
    container_name: str,
    patch_file: Path,
    *,
    docker_bin: str = "docker",
    timeout: float = 3.0,
) -> bool:
    """Best-effort rescue of ``git -C /testbed diff`` from a running container before removal."""
    try:
        res = subprocess.run(
            [docker_bin, "exec", container_name, "git", "-C", "/testbed", "diff"],
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False

    if res.returncode != 0:
        return False
    patch_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = patch_file.with_name(f".{patch_file.name}.rescue.tmp")
    tmp_path.write_bytes(res.stdout)
    tmp_path.replace(patch_file)
    return True


def force_remove_container(
    container_name: str,
    *,
    docker_bin: str = "docker",
    timeout: float = 15.0,
) -> bool:
    """Force-stop and remove a Docker container by name, verifying it is no longer running."""
    for _attempt in range(2):
        try:
            subprocess.run(
                [docker_bin, "rm", "-f", container_name],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            pass

        try:
            chk = subprocess.run(
                [docker_bin, "ps", "-q", "--filter", f"name=^{container_name}$"],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            if chk.returncode == 0 and not chk.stdout.strip():
                return True
        except (OSError, subprocess.SubprocessError):
            return False
    return False


def _ensure_git_exclude(worktree: Path, pattern: str = ".commandagent/") -> None:
    """Ensure ``.commandagent/`` is excluded from git status/diff for a host worktree."""
    try:
        res = subprocess.run(
            ["git", "-C", str(worktree), "rev-parse", "--git-path", "info/exclude"],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return
        exclude_path = Path(res.stdout.strip())
        if not exclude_path.is_absolute():
            exclude_path = worktree / exclude_path
        exclude_path.parent.mkdir(parents=True, exist_ok=True)
        existing = exclude_path.read_text(encoding="utf-8") if exclude_path.exists() else ""
        if pattern not in existing.splitlines():
            with exclude_path.open("a", encoding="utf-8") as f:
                if existing and not existing.endswith("\n"):
                    f.write("\n")
                f.write(f"{pattern}\n")
    except OSError:
        pass


def run_docker_task(
    *,
    instance_id: str,
    image: str,
    platform: str,
    commandagent_bin: Path,
    prompt_file: Path,
    config_toml: Path,
    run_dir: Path,
    patch_file: Path,
    preset: str = "commandinfer-swebench",
    max_iterations: int = 40,
    chat_timeout_secs: int = 600,
    execution_mode: str = DEFAULT_EXECUTION_MODE,
    docker_cpus: float | None = None,
    docker_memory: str | None = None,
    container_timeout: float | None = None,
    mount_worktree: Path | None = None,
    extra_commandagent_args: Sequence[str] = (),
    isolate_network: bool = False,
    docker_network: str | None = None,
    proxy_url: str | None = None,
    proxy_image: str = DEFAULT_PROXY_IMAGE,
    allow_local_upstream: bool = False,
    docker_bin: str = "docker",
    host_env: Mapping[str, str] | None = None,
    attempt_label: str | None = None,
    attempt_meta: dict[str, Any] | None = None,
) -> int:
    """Execute a single SWE-bench task inside its official Docker container with strict cleanup."""
    src_env = os.environ if host_env is None else host_env
    run_dir.mkdir(parents=True, exist_ok=True)
    patch_file.parent.mkdir(parents=True, exist_ok=True)

    batch_id = src_env.get("COMMANDINFER_BATCH_ID")
    container_suffix = secrets.token_hex(4)
    container_name = build_container_name(instance_id, unique_suffix=container_suffix)

    effective_network = docker_network or src_env.get("COMMANDINFER_DOCKER_NETWORK") or None
    effective_proxy_url = proxy_url or src_env.get("COMMANDINFER_PROXY_URL") or None
    isolation_active = bool(isolate_network or effective_network or effective_proxy_url)

    if bool(effective_network) != bool(effective_proxy_url):
        raise ValueError(
            "Both --docker-network (or COMMANDINFER_DOCKER_NETWORK) and "
            "--proxy-url (or COMMANDINFER_PROXY_URL) must be provided together"
        )

    owned_proxy: IsolatedProxyHandle | None = None
    proc: subprocess.Popen[Any] | None = None
    rc = 1
    timed_out = False
    cleaned = False
    stop_signal: dict[str, int | None] = {"signum": None}
    stop_event = threading.Event()
    is_main_thread = threading.current_thread() is threading.main_thread()
    prev_sigint = None
    prev_sigterm = None
    task_started = False
    kev_session_id: str | None = None
    kev_session_owned = not (src_env.get("KEV_SESSION_ID") or "").strip()
    kev_delete_base_url = (
        (src_env.get("KEV_UPSTREAM_URL") or src_env.get("KEV_BASE_URL") or "").strip()
        if _is_truthy(src_env.get("KEV_ENABLED"))
        else ""
    )

    try:
        if isolation_active and not effective_network:
            upstream_url = (
                src_env.get("COMMANDINFER_BASE_URL") or src_env.get("OPENAI_BASE_URL") or ""
            )
            upstream_api_key = (
                src_env.get("COMMANDINFER_API_KEY") or src_env.get("OPENAI_API_KEY") or ""
            )
            allow_local = allow_local_upstream or (
                src_env.get("COMMANDINFER_PROXY_ALLOW_LOCAL_UPSTREAM", "").strip().lower()
                in {"1", "true", "yes"}
            )
            kev_upstream = (
                (src_env.get("KEV_UPSTREAM_URL") or src_env.get("KEV_BASE_URL") or "").strip()
                if _is_truthy(src_env.get("KEV_ENABLED"))
                else None
            )
            owned_proxy = start_isolated_proxy(
                upstream_url=upstream_url,
                api_key=upstream_api_key,
                tag=instance_id,
                batch_id=batch_id,
                proxy_image=proxy_image,
                allow_local_upstream=allow_local,
                log_path=run_dir / "vllm_proxy.stderr.log",
                docker_bin=docker_bin,
                host_env=src_env,
                kev_upstream_url=kev_upstream or None,
            )
            effective_network = owned_proxy.network_name
            effective_proxy_url = owned_proxy.proxy_url

        container_env = collect_container_env(
            src_env,
            isolated_proxy_url=effective_proxy_url if isolation_active else None,
            instance_id=instance_id,
            session_suffix=container_suffix,
        )
        kev_session_id = container_env.get("KEV_SESSION_ID")
        if attempt_meta is not None and kev_session_id:
            attempt_meta["kev_session_id"] = kev_session_id

        docker_cmd = build_docker_run_cmd(
            docker_bin=docker_bin,
            container_name=container_name,
            image=image,
            platform=platform,
            instance_id=instance_id,
            commandagent_bin=commandagent_bin,
            prompt_file=prompt_file,
            config_toml=config_toml,
            run_dir=run_dir,
            patch_file=patch_file,
            container_env=container_env,
            preset=preset,
            max_iterations=max_iterations,
            chat_timeout_secs=chat_timeout_secs,
            execution_mode=execution_mode,
            batch_id=batch_id,
            docker_cpus=docker_cpus,
            docker_memory=docker_memory,
            docker_network=effective_network if isolation_active else None,
            mount_worktree=mount_worktree,
            extra_commandagent_args=extra_commandagent_args,
        )

        # Pass secrets via docker CLI environment (never in argv), keeping cloud secrets stripped.
        # In isolated mode, also scrub real upstream URL/keys from the task docker process env.
        docker_proc_env = {k: v for k, v in src_env.items() if k not in REDACTED_ENV_KEYS}
        if isolation_active:
            for key in (
                "COMMANDINFER_API_KEY",
                "OPENAI_API_KEY",
                "COMMANDINFER_BASE_URL",
                "OPENAI_BASE_URL",
            ):
                docker_proc_env.pop(key, None)
        for key in SECRET_FORWARD_ENV_KEYS:
            if key in container_env:
                docker_proc_env[key] = container_env[key]

        def _handle_signal(signum: int, _frame: Any) -> None:
            stop_signal["signum"] = signum
            stop_event.set()

        if is_main_thread:
            prev_sigint = signal.signal(signal.SIGINT, _handle_signal)
            prev_sigterm = signal.signal(signal.SIGTERM, _handle_signal)

        proc = subprocess.Popen(docker_cmd, env=docker_proc_env)
        task_started = True
        deadline = (time.monotonic() + container_timeout) if container_timeout else None

        while True:
            polled = proc.poll()
            if polled is not None:
                rc = int(polled)
                break

            if stop_event.is_set():
                sig = stop_signal["signum"]
                rc = 130 if sig == signal.SIGINT else 143
                if not patch_file.exists() or patch_file.stat().st_size == 0:
                    _rescue_diff_from_container(container_name, patch_file, docker_bin=docker_bin)
                break

            if deadline is not None and time.monotonic() >= deadline:
                timed_out = True
                rc = 124
                if not patch_file.exists() or patch_file.stat().st_size == 0:
                    _rescue_diff_from_container(container_name, patch_file, docker_bin=docker_bin)
                break

            time.sleep(0.1)
    finally:
        # Strict teardown ordering: remove task container FIRST, then owned sidecar & internal network.
        if task_started:
            cleaned = force_remove_container(container_name, docker_bin=docker_bin)
        if task_started and kev_session_owned and kev_session_id and kev_delete_base_url:
            delete_kev_session(kev_delete_base_url, kev_session_id)
        if proc is not None and proc.poll() is None:
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
        if owned_proxy is not None:
            teardown_isolated_proxy(owned_proxy)
        if is_main_thread:
            if prev_sigint is not None:
                signal.signal(signal.SIGINT, prev_sigint)
            if prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)

    if not patch_file.exists():
        patch_file.write_text("", encoding="utf-8")

    patch_bytes = patch_file.stat().st_size if patch_file.exists() else 0
    extra_flag = " timed_out=true" if timed_out else ""
    iso_flag = " isolated=true" if isolation_active else ""
    attempt_flag = f" attempt={attempt_label}" if attempt_label is not None else ""
    kev_flag = f" kev_session={kev_session_id}" if kev_session_id else ""
    print(
        f"[swebench_runner] mode=docker instance={instance_id} rc={rc} "
        f"patch_bytes={patch_bytes} container={container_name} cleaned={str(cleaned).lower()}"
        f"{iso_flag}{extra_flag}{attempt_flag}{kev_flag}",
        file=sys.stderr,
    )
    return rc


# ---------------------------------------------------------------------------
# Empty-patch retry (Issue #22)
# ---------------------------------------------------------------------------

INTERRUPTED_RCS = frozenset({130, 143})
TIMEOUT_RC = 124
ATTEMPTS_FILENAME = "attempts.json"
ATTEMPT_DIR_PREFIX = "attempt-"
NO_RETRY_INTERRUPTED = "interrupted"
NO_RETRY_TIMEOUT = "timeout"
NO_RETRY_NO_MODEL_CALL = "no_model_call"
NO_RETRY_LIMIT = "retry_limit"


def count_model_calls(events_path: Path) -> int:
    """Count completed model calls (``provider_response`` events) in an ``events.jsonl``."""
    if not events_path.is_file():
        return 0
    n = 0
    with events_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or "provider_response" not in line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(ev, dict) and ev.get("event") == "provider_response":
                n += 1
    return n


def empty_patch_no_retry_reason(
    *, rc: int, model_calls: int, retries_made: int, max_retries: int
) -> str | None:
    """Return why an empty-patch attempt must not be retried, or ``None`` if it may be.

    Only the attempt's own exit code and event log are consulted; nothing is read from
    the tests or the gold patch.
    """
    if rc in INTERRUPTED_RCS:
        return NO_RETRY_INTERRUPTED
    if rc == TIMEOUT_RC:
        return NO_RETRY_TIMEOUT
    if model_calls < 1:
        return NO_RETRY_NO_MODEL_CALL
    if retries_made >= max_retries:
        return NO_RETRY_LIMIT
    return None


def archive_attempt(run_dir: Path, attempt_no: int) -> Path:
    """Move every file the attempt left in ``run_dir`` into ``run_dir/attempt-<n>/``.

    Earlier ``attempt-*`` directories and ``attempts.json`` stay where they are.
    Nothing is overwritten: an existing target directory is an error.
    """
    dest = run_dir / f"{ATTEMPT_DIR_PREFIX}{attempt_no}"
    if dest.exists():
        raise FileExistsError(f"attempt archive already exists: {dest}")
    dest.mkdir(parents=True)
    for entry in sorted(run_dir.iterdir()):
        if entry == dest or entry.name == ATTEMPTS_FILENAME:
            continue
        if entry.is_dir() and entry.name.startswith(ATTEMPT_DIR_PREFIX):
            continue
        shutil.move(str(entry), str(dest / entry.name))
    return dest


def run_docker_task_with_retries(*, retry_empty_patch: int, **task_kwargs: Any) -> int:
    """Run :func:`run_docker_task`, retrying up to ``retry_empty_patch`` times on an empty patch.

    With ``retry_empty_patch == 0`` this is exactly :func:`run_docker_task` (no
    ``attempts.json``, no extra summary line). Otherwise each attempt is a full new
    container with the same prompt and settings; the files of a retried attempt are
    moved to ``<run_dir>/attempt-<n>/`` and the final attempt's files stay at the top
    of ``<run_dir>``. ``<run_dir>/attempts.json`` records every attempt.
    """
    if retry_empty_patch < 0:
        raise ValueError(f"retry_empty_patch must be >= 0, got {retry_empty_patch}")
    if retry_empty_patch == 0:
        return run_docker_task(**task_kwargs)

    run_dir: Path = task_kwargs["run_dir"]
    patch_file: Path = task_kwargs["patch_file"]
    instance_id: str = task_kwargs["instance_id"]
    run_dir.mkdir(parents=True, exist_ok=True)

    # A signal that arrives between attempts must stop the loop instead of killing the
    # runner before attempts.json is written. During an attempt, run_docker_task
    # installs its own handlers and restores these afterwards.
    stop_signal: dict[str, int | None] = {"signum": None}
    is_main_thread = threading.current_thread() is threading.main_thread()
    prev_handlers: list[tuple[int, Any]] = []

    def _handle_signal(signum: int, _frame: Any) -> None:
        stop_signal["signum"] = signum

    if is_main_thread:
        for sig in (signal.SIGINT, signal.SIGTERM):
            prev_handlers.append((sig, signal.signal(sig, _handle_signal)))

    attempts: list[dict[str, Any]] = []
    no_retry_reason: str | None = None
    rc = 1
    try:
        while True:
            attempt_no = len(attempts) + 1
            attempt_meta: dict[str, Any] = {}
            rc = run_docker_task(
                **task_kwargs,
                attempt_label=str(attempt_no),
                attempt_meta=attempt_meta,
            )
            patch_bytes = patch_file.stat().st_size if patch_file.exists() else 0
            model_calls = count_model_calls(run_dir / "events.jsonl")
            record: dict[str, Any] = {
                "attempt": attempt_no,
                "rc": rc,
                "patch_bytes": patch_bytes,
                "model_calls": model_calls,
            }
            if attempt_meta.get("kev_session_id"):
                record["kev_session_id"] = attempt_meta["kev_session_id"]
            attempts.append(record)
            if patch_bytes > 0:
                break
            no_retry_reason = empty_patch_no_retry_reason(
                rc=rc,
                model_calls=model_calls,
                retries_made=attempt_no - 1,
                max_retries=retry_empty_patch,
            )
            if no_retry_reason is None and stop_signal["signum"] is not None:
                no_retry_reason = NO_RETRY_INTERRUPTED
                rc = 130 if stop_signal["signum"] == signal.SIGINT else 143
            if no_retry_reason is not None:
                break
            record["archived_to"] = archive_attempt(run_dir, attempt_no).name
    finally:
        if is_main_thread:
            for sig, prev in prev_handlers:
                signal.signal(sig, prev)

        final_bytes = attempts[-1]["patch_bytes"] if attempts else 0
        summary = {
            "instance_id": instance_id,
            "retry_empty_patch": retry_empty_patch,
            "attempts": len(attempts),
            "retried": len(attempts) > 1,
            "recovered": len(attempts) > 1 and final_bytes > 0,
            "final_rc": rc,
            "final_patch_bytes": final_bytes,
            "no_retry_reason": None if final_bytes > 0 else no_retry_reason,
            "per_attempt": attempts,
        }
        (run_dir / ATTEMPTS_FILENAME).write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    reason_flag = (
        f" no_retry_reason={summary['no_retry_reason']}" if summary["no_retry_reason"] else ""
    )
    print(
        f"[swebench_runner] mode=docker instance={instance_id} rc={rc} "
        f"patch_bytes={summary['final_patch_bytes']} attempts={len(attempts)}{reason_flag}",
        file=sys.stderr,
    )
    return rc


def run_host_task(
    *,
    instance_id: str,
    worktree: Path,
    commandagent_bin: Path,
    prompt_file: Path,
    config_toml: Path | None,
    run_dir: Path,
    patch_file: Path,
    preset: str = "commandinfer-swebench",
    max_iterations: int = 40,
    chat_timeout_secs: int = 600,
    execution_mode: str = DEFAULT_EXECUTION_MODE,
    extra_commandagent_args: Sequence[str] = (),
    host_env: Mapping[str, str] | None = None,
) -> int:
    """Execute a single SWE-bench task directly on a host git worktree."""
    if execution_mode not in EXECUTION_MODES:
        raise ValueError(
            f"Invalid execution_mode {execution_mode!r}; choose one of {EXECUTION_MODES}"
        )
    src_env = os.environ if host_env is None else host_env
    run_dir.mkdir(parents=True, exist_ok=True)
    patch_file.parent.mkdir(parents=True, exist_ok=True)

    if config_toml is not None:
        ca_dir = worktree / ".commandagent"
        ca_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(config_toml, ca_dir / "config.toml")
        _ensure_git_exclude(worktree)

    prompt_text = prompt_file.read_text(encoding="utf-8")
    child_env = {k: v for k, v in src_env.items() if k not in REDACTED_ENV_KEYS}
    child_env["COMMANDAGENT_EVAL_EVENTS"] = str(run_dir / "events.jsonl")
    if child_env.get("COMMANDINFER_BASE_URL"):
        child_env.setdefault("OPENAI_BASE_URL", child_env["COMMANDINFER_BASE_URL"])
    if "COMMANDINFER_API_KEY" in child_env:
        child_env.setdefault("OPENAI_API_KEY", child_env["COMMANDINFER_API_KEY"])

    if execution_mode == "prompt":
        cmd = [
            str(commandagent_bin),
            "--cwd",
            str(worktree),
            "--preset",
            preset,
            "--prompt",
            prompt_text,
            "--yes",
            "--max-iterations",
            str(max_iterations),
            "--chat-timeout-secs",
            str(chat_timeout_secs),
            "--fresh-session",
            "--summary-json",
            *extra_commandagent_args,
        ]
    else:
        cmd = [
            str(commandagent_bin),
            "--cwd",
            str(worktree),
            "--preset",
            preset,
            f"--{execution_mode}",
            "--yes",
            "--max-iterations",
            str(max_iterations),
            "--chat-timeout-secs",
            str(chat_timeout_secs),
            "--summary-json",
            *extra_commandagent_args,
            "--",
            prompt_text,
        ]

    rc = 1
    try:
        res = subprocess.run(cmd, cwd=str(worktree), env=child_env, check=False)
        rc = int(res.returncode)
    finally:
        diff_res = subprocess.run(
            ["git", "-C", str(worktree), "diff"],
            capture_output=True,
            check=False,
        )
        patch_file.write_bytes(diff_res.stdout if diff_res.returncode == 0 else b"")

    patch_bytes = patch_file.stat().st_size if patch_file.exists() else 0
    print(
        f"[swebench_runner] mode=host instance={instance_id} rc={rc} patch_bytes={patch_bytes}",
        file=sys.stderr,
    )
    return rc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a single SWE-bench task with CommandAgent in Docker or Host mode."
    )
    parser.add_argument(
        "--mode",
        choices=("docker", "host"),
        required=True,
        help="Execution mode: 'docker' (official SWE-bench container with conda testbed) or 'host' (local worktree).",
    )
    parser.add_argument("--instance-id", required=True, help="SWE-bench instance_id.")
    parser.add_argument(
        "--image",
        default=None,
        help="Official SWE-bench Docker image (auto-derived from --instance-id if omitted in docker mode).",
    )
    parser.add_argument(
        "--platform",
        default=DEFAULT_PLATFORM,
        help=f"Docker platform for SWE-bench image (default: {DEFAULT_PLATFORM}).",
    )
    parser.add_argument(
        "--commandagent-bin",
        required=True,
        type=Path,
        help="Path to commandagent binary (Linux static musl binary for docker mode; host binary for host mode).",
    )
    parser.add_argument(
        "--prompt-file",
        required=True,
        type=Path,
        help="Path to task prompt text file.",
    )
    parser.add_argument(
        "--config-toml",
        default=None,
        type=Path,
        help="Path to CommandAgent config.toml template (required for docker mode).",
    )
    parser.add_argument(
        "--run-dir",
        required=True,
        type=Path,
        help="Directory where events.jsonl and per-task artifacts are written.",
    )
    parser.add_argument(
        "--patch-file",
        required=True,
        type=Path,
        help="Output path for the extracted git diff patch.",
    )
    parser.add_argument(
        "--worktree",
        default=None,
        type=Path,
        help="Host git worktree path (required for host mode; optional mount at /testbed for docker mode).",
    )
    parser.add_argument(
        "--mount-worktree",
        action="store_true",
        help="In docker mode, bind-mount --worktree to /testbed instead of using the container's built-in /testbed.",
    )
    parser.add_argument(
        "--preset",
        default="commandinfer-swebench",
        help="CommandAgent preset name (default: commandinfer-swebench).",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=40,
        help="CommandAgent --max-iterations value (default: 40).",
    )
    parser.add_argument(
        "--chat-timeout-secs",
        type=int,
        default=600,
        help="CommandAgent --chat-timeout-secs value (default: 600).",
    )
    parser.add_argument(
        "--execution-mode",
        choices=EXECUTION_MODES,
        default=DEFAULT_EXECUTION_MODE,
        help=(
            "CommandAgent action mode: 'prompt' (default minimal-loop), "
            "'plan-run' (StepPlan), or 'ultra-plan-run' (UltraPlan planner + execution)."
        ),
    )
    parser.add_argument(
        "--docker-cpus",
        type=float,
        default=None,
        help="Optional Docker --cpus limit per container (e.g. 2.0).",
    )
    parser.add_argument(
        "--docker-memory",
        default=None,
        help="Optional Docker --memory limit per container (e.g. 4g).",
    )
    parser.add_argument(
        "--container-timeout",
        type=float,
        default=None,
        help="Optional internal container timeout in seconds (triggers diff rescue + docker rm -f).",
    )
    parser.add_argument(
        "--isolate-network",
        action="store_true",
        help=(
            "Attach Docker task container exclusively to an --internal Docker network "
            "and route LLM traffic through a single-endpoint vLLM reverse-proxy sidecar."
        ),
    )
    parser.add_argument(
        "--docker-network",
        default=None,
        help="Optional pre-created --internal Docker network name (defaults to COMMANDINFER_DOCKER_NETWORK).",
    )
    parser.add_argument(
        "--proxy-url",
        default=None,
        help="Optional in-network vLLM proxy OpenAI base URL (defaults to COMMANDINFER_PROXY_URL).",
    )
    parser.add_argument(
        "--proxy-image",
        default=DEFAULT_PROXY_IMAGE,
        help=f"Docker image for standalone vLLM proxy sidecar (default: {DEFAULT_PROXY_IMAGE}).",
    )
    parser.add_argument(
        "--allow-local-upstream",
        action="store_true",
        help="Allow http://host.docker.internal / loopback upstream in the proxy sidecar (local E2E tests only).",
    )
    parser.add_argument(
        "--docker-bin",
        default="docker",
        help="Docker CLI executable path (default: docker).",
    )
    parser.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        help="Additional argument forwarded to commandagent (repeatable).",
    )
    parser.add_argument(
        "--retry-empty-patch",
        type=int,
        default=0,
        metavar="N",
        help=(
            "Docker mode only (not with --mount-worktree): retry the task up to N times in a new "
            "container when an attempt leaves a 0-byte patch, ended by itself (not interrupted, "
            "not timed out) and completed at least one model call. --container-timeout applies "
            "to each attempt; the caller's outer timeout must allow for N+1 attempts "
            "('swebench_eval.py prepare' scales timeout_s accordingly). Earlier attempts are "
            "moved to <run-dir>/attempt-<n>/ and <run-dir>/attempts.json records every attempt. "
            "Default 0 (no retry)."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.commandagent_bin.is_file():
        print(
            f"[swebench_runner] ERROR: commandagent binary not found: {args.commandagent_bin}",
            file=sys.stderr,
        )
        return 2
    if not args.prompt_file.is_file():
        print(
            f"[swebench_runner] ERROR: prompt file not found: {args.prompt_file}",
            file=sys.stderr,
        )
        return 2

    if args.retry_empty_patch < 0:
        print(
            f"[swebench_runner] ERROR: --retry-empty-patch must be >= 0, got {args.retry_empty_patch}.",
            file=sys.stderr,
        )
        return 2
    if args.retry_empty_patch > 0 and (args.mode != "docker" or args.mount_worktree):
        print(
            "[swebench_runner] ERROR: --retry-empty-patch > 0 is only supported with --mode docker "
            "without --mount-worktree (a retry there would start in the worktree the first attempt "
            "left behind).",
            file=sys.stderr,
        )
        return 2

    if args.mode == "docker":
        if args.config_toml is None or not args.config_toml.is_file():
            print(
                "[swebench_runner] ERROR: --config-toml is required and must exist in docker mode.",
                file=sys.stderr,
            )
            return 2
        if args.mount_worktree and (args.worktree is None or not args.worktree.is_dir()):
            print(
                "[swebench_runner] ERROR: --mount-worktree requires an existing --worktree directory.",
                file=sys.stderr,
            )
            return 2
        image = args.image or derive_swebench_image(args.instance_id)
        return run_docker_task_with_retries(
            retry_empty_patch=args.retry_empty_patch,
            instance_id=args.instance_id,
            image=image,
            platform=args.platform,
            commandagent_bin=args.commandagent_bin,
            prompt_file=args.prompt_file,
            config_toml=args.config_toml,
            run_dir=args.run_dir,
            patch_file=args.patch_file,
            preset=args.preset,
            max_iterations=args.max_iterations,
            chat_timeout_secs=args.chat_timeout_secs,
            execution_mode=args.execution_mode,
            docker_cpus=args.docker_cpus,
            docker_memory=args.docker_memory,
            container_timeout=args.container_timeout,
            mount_worktree=args.worktree if args.mount_worktree else None,
            extra_commandagent_args=args.extra_arg,
            isolate_network=args.isolate_network,
            docker_network=args.docker_network,
            proxy_url=args.proxy_url,
            proxy_image=args.proxy_image,
            allow_local_upstream=args.allow_local_upstream,
            docker_bin=args.docker_bin,
        )

    # Host mode
    if args.worktree is None or not args.worktree.is_dir():
        print(
            "[swebench_runner] ERROR: --worktree is required and must be an existing directory in host mode.",
            file=sys.stderr,
        )
        return 2
    if args.config_toml is not None and not args.config_toml.is_file():
        print(
            f"[swebench_runner] ERROR: config.toml not found: {args.config_toml}",
            file=sys.stderr,
        )
        return 2
    return run_host_task(
        instance_id=args.instance_id,
        worktree=args.worktree,
        commandagent_bin=args.commandagent_bin,
        prompt_file=args.prompt_file,
        config_toml=args.config_toml,
        run_dir=args.run_dir,
        patch_file=args.patch_file,
        preset=args.preset,
        max_iterations=args.max_iterations,
        chat_timeout_secs=args.chat_timeout_secs,
        execution_mode=args.execution_mode,
        extra_commandagent_args=args.extra_arg,
    )


if __name__ == "__main__":
    raise SystemExit(main())
