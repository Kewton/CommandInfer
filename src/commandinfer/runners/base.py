"""JobRunner protocol, six-stage lifecycle types and the runner registry."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from commandinfer.adapters.base import AgentAdapter, Invocation
from commandinfer.contracts.agent_result import AgentReport, AgentResult
from commandinfer.jobqueue.lock import QueuePaths
from commandinfer.jobqueue.store import AttemptRecord, JobRecord

TARGET_MODES = ("repo", "image", "container")

EVENT_AGENT_STARTED = "agent_started"
EVENT_PATCH_COLLECTED = "patch_collected"
EVENT_VERIFY_STARTED = "verify_started"
EVENT_VERIFY_FINISHED = "verify_finished"

CONTAINER_WORKDIR = "/workspace"
CONTAINER_EVENTS_PATH = "/out/events.jsonl"

AUDIT_COUNTER_FIELDS = (
    "prompt_tokens",
    "completion_tokens",
    "allowed_requests",
    "inference_requests",
    "rejected_403",
    "rejected_redirect",
    "upstream_timeout",
    "upstream_error",
    "client_disconnect",
    "kev_requests",
    "bytes_in",
    "bytes_out",
)

OPTIONAL_ATTEMPT_FIELDS = (
    "keyless_models_rejected",
    "inference_completed",
)


class RunnerError(RuntimeError):
    """Base exception for job runner failures."""


class RunnerUnavailableError(RunnerError):
    """Raised when no runnable execution backend is connected (exit 2)."""

    exit_code = 2


class RunnerExecutionError(RunnerError):
    """Raised when an attempt execution step fails (exit 1)."""


class PatchExtractionError(RunnerExecutionError):
    """Raised when the executor cannot extract a patch from the workspace."""


@dataclass(frozen=True)
class AttemptRequest:
    """What the drain hands to a runner for one claimed attempt."""

    job: JobRecord
    attempt: AttemptRecord
    paths: QueuePaths


@dataclass(frozen=True)
class ExecutionRequest:
    """Everything an injected executor needs to run and measure one attempt."""

    job: JobRecord
    attempt: AttemptRecord
    workspace: Path
    invocation: Invocation
    base_sha: str
    verify_cmd: str | None
    timeout_seconds: int | None
    env: Mapping[str, str]
    state_root: Path
    target_mode: str
    prompt: str
    retry_meta_prompt: str | None = None
    adapter_workdir: str | None = None
    adapter_events_path: str | None = None


@dataclass(frozen=True)
class AgentExecution:
    """Outcome of the edit stage (one harness process)."""

    exit_code: int
    report: AgentReport | None = None
    stop_reason: str | None = None
    inference_requests: int | None = None
    agent_executed_after_last_edit: bool | None = None
    interrupted: bool = False
    deadline_exceeded: bool = False
    config_error: bool = False
    oom: bool = False
    logs: str = ""
    last_error: str | None = None
    proxy_token_id: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    allowed_requests: int | None = None
    rejected_403: int | None = None
    rejected_redirect: int | None = None
    upstream_timeout: int | None = None
    upstream_error: int | None = None
    client_disconnect: int | None = None
    kev_requests: int | None = None
    bytes_in: int | None = None
    bytes_out: int | None = None
    patch_extracted: bool = True
    container_owned: bool = False
    audit_counters: Mapping[str, int | None] | None = None
    optional_counters: Mapping[str, int] | None = None


@dataclass(frozen=True)
class VerifyExecution:
    """Outcome of the independent Verify stage."""

    verify_executed: bool | None = None
    verify_passed: bool | None = None
    verify_exit_code: int | None = None
    verify_start_failed: bool = False
    logs: str = ""


@dataclass(frozen=True)
class PreparedAttempt:
    """State materialized by the prepare stage and shared by the remaining stages."""

    request: AttemptRequest
    workspace: Path
    adapter: AgentAdapter
    invocation: Invocation
    prompt: str
    execution_request: ExecutionRequest


@dataclass(frozen=True)
class AttemptOutcome:
    """Attempt artifacts and assembled result handed back to the drain."""

    result: AgentResult
    result_path: str
    patch_path: str | None = None
    patch_sha256: str | None = None
    patch_bytes: int | None = None
    patch_safety_passed: bool | None = None
    last_error: str | None = None
    patch_extracted: bool = True
    proxy_token_id: str | None = None
    inference_requests: int | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    allowed_requests: int | None = None
    rejected_403: int | None = None
    rejected_redirect: int | None = None
    upstream_timeout: int | None = None
    upstream_error: int | None = None
    client_disconnect: int | None = None
    kev_requests: int | None = None
    bytes_in: int | None = None
    bytes_out: int | None = None
    container_owned: bool = False
    audit_counters: Mapping[str, int | None] | None = None
    optional_counters: Mapping[str, int] | None = None


@runtime_checkable
class AttemptExecutor(Protocol):
    """Injected execution backend (host fixture in tests, container in Phase 2)."""

    def run_agent(self, request: ExecutionRequest) -> AgentExecution: ...

    def collect_patch(self, request: ExecutionRequest) -> bytes: ...

    def run_verify(self, request: ExecutionRequest, patch: bytes) -> VerifyExecution: ...


@runtime_checkable
class JobRunner(Protocol):
    """Six-stage lifecycle: prepare, edit, collect, verify, collect verify, cleanup."""

    runner_name: str
    target_modes: frozenset[str]

    def is_available(self) -> bool: ...

    def prepare(self, request: AttemptRequest) -> PreparedAttempt: ...

    def edit(self, prepared: PreparedAttempt) -> AgentExecution: ...

    def collect_candidates(self, prepared: PreparedAttempt) -> bytes: ...

    def verify(self, prepared: PreparedAttempt, edit: AgentExecution) -> VerifyExecution: ...

    def collect_verify(
        self,
        prepared: PreparedAttempt,
        edit: AgentExecution,
        patch: bytes,
        verify: VerifyExecution,
    ) -> AttemptOutcome: ...

    def cleanup(self, prepared: PreparedAttempt) -> None: ...

    def run_attempt(self, request: AttemptRequest) -> AttemptOutcome: ...


RunnerFactory = Callable[[str], JobRunner]


class RunnerRegistry:
    """Registry keyed by ``target_mode`` so later runners never collide."""

    def __init__(self) -> None:
        self._entries: dict[str, dict[str, JobRunner | Callable[[], JobRunner]]] = {}

    def register(
        self,
        target_mode: str,
        runner: JobRunner | Callable[[], JobRunner],
        *,
        name: str | None = None,
    ) -> None:
        if target_mode not in TARGET_MODES:
            raise ValueError(f"target_mode must be one of {TARGET_MODES}")
        key = name if name is not None else getattr(runner, "runner_name", None)
        if not isinstance(key, str) or not key.strip():
            raise ValueError("runner registration requires a non-empty name")
        branches = self._entries.setdefault(target_mode, {})
        if key in branches:
            raise ValueError(
                f"runner {key!r} is already registered for target_mode {target_mode!r}"
            )
        branches[key] = runner

    def registered_names(self, target_mode: str) -> tuple[str, ...]:
        return tuple(sorted(self._entries.get(target_mode, {})))

    def resolve(self, target_mode: str, *, name: str | None = None) -> JobRunner:
        if target_mode not in TARGET_MODES:
            raise RunnerUnavailableError(f"unsupported target_mode {target_mode!r}")
        branches = self._entries.get(target_mode, {})
        if not branches:
            raise RunnerUnavailableError(
                f"no job runner is registered for target_mode {target_mode!r}"
            )
        if name is None:
            if len(branches) != 1:
                raise RunnerUnavailableError(
                    f"multiple runners are registered for target_mode {target_mode!r}; "
                    "select one by name"
                )
            entry = next(iter(branches.values()))
        else:
            if name not in branches:
                raise RunnerUnavailableError(
                    f"job runner {name!r} is not registered for target_mode {target_mode!r}"
                )
            entry = branches[name]
        runner = entry() if callable(entry) and not isinstance(entry, JobRunner) else entry
        if not isinstance(runner, JobRunner):
            raise RunnerUnavailableError("registered runner does not satisfy JobRunner")
        return runner


@dataclass(frozen=True)
class RunnerStepLog:
    """Optional audit trail emitted by a runner during one attempt."""

    events: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    metadata: Mapping[str, Any] = field(default_factory=dict)


__all__ = [
    "AUDIT_COUNTER_FIELDS",
    "OPTIONAL_ATTEMPT_FIELDS",
    "CONTAINER_EVENTS_PATH",
    "CONTAINER_WORKDIR",
    "EVENT_AGENT_STARTED",
    "EVENT_PATCH_COLLECTED",
    "EVENT_VERIFY_FINISHED",
    "EVENT_VERIFY_STARTED",
    "TARGET_MODES",
    "AgentExecution",
    "AttemptExecutor",
    "AttemptOutcome",
    "AttemptRequest",
    "ExecutionRequest",
    "JobRunner",
    "PatchExtractionError",
    "PreparedAttempt",
    "RunnerError",
    "RunnerExecutionError",
    "RunnerFactory",
    "RunnerRegistry",
    "RunnerStepLog",
    "RunnerUnavailableError",
    "VerifyExecution",
]
