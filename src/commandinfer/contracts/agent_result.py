"""``result.json`` v1.0 contract between the job runner and an agent harness.

The runner measures what an agent did: its exit status, the patch it extracted,
an independent verify run, a safety inspection and the number of inference
requests that reached the upstream.  The agent writes a self-report of what it
believes it did.  The two are different types: :func:`build_result` copies
trusted fields only from :class:`MeasuredOutcome`, so a self-report can never
overwrite them.  ``stop_class`` is always recomputed from ``stop_reason`` with
:func:`classify_stop_reason`, the single implementation shared with the
SWE-bench analysis script.

Phase 0 fixes the contract only.  Nothing here launches an agent, a container
or a provider.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

RESULT_SCHEMA_VERSION = "1.0"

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

RETRY_EMPTY_PATCH = "empty_patch"
RETRY_UNVERIFIED_TURN_LIMIT = "unverified_turn_limit"
RETRY_REASONS = (RETRY_EMPTY_PATCH, RETRY_UNVERIFIED_TURN_LIMIT)

SUFFIX_META_INSTRUCTIONS = {
    RETRY_EMPTY_PATCH: (
        "Your previous attempt produced no changes. Make the smallest edit that "
        "addresses the issue, run the targeted tests, and leave the change in the "
        "working tree."
    ),
    RETRY_UNVERIFIED_TURN_LIMIT: (
        "Your previous attempt edited files but did not run the verification "
        "command after the last edit. Run the verification command, confirm its "
        "result, and stop."
    ),
}


class ResultContractError(ValueError):
    """Raised when a result document does not satisfy the v1.0 contract."""


def classify_stop_reason(reason: str | None) -> str:
    """Map a harness stop reason to one of :data:`STOP_CLASSES`.

    Moved here unchanged from ``scripts/swebench_analyze.py`` (Issue #49); the
    order and the conditions decide every existing classification.
    """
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


def build_suffix_meta_instruction(retry_reason: str) -> str:
    """Return the suffix meta instruction for a retry reason."""
    try:
        return SUFFIX_META_INSTRUCTIONS[retry_reason]
    except KeyError as exc:
        raise ValueError(f"Unknown retry reason: {retry_reason!r}") from exc


# ---------------------------------------------------------------------------
# Self-report written by the agent (untrusted input)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AgentReport:
    """What an agent claims it did.  Never trusted for measured fields."""

    schema_version: str
    stop_reason: str | None = None
    summary: str = ""
    notes: tuple[str, ...] = ()


def parse_agent_report(payload: Mapping[str, Any]) -> AgentReport:
    """Validate an agent self-report and keep only the untrusted fields.

    ``schema_version`` must be the string ``"1.0"``.  Any other key, including
    a same-named trusted key such as ``exit_code`` or ``verify_passed``, is
    discarded; the assembler takes those from :class:`MeasuredOutcome` only.
    """
    if not isinstance(payload, Mapping):
        raise ResultContractError("Agent report must be a JSON object")
    version = payload.get("schema_version")
    if not isinstance(version, str) or version != RESULT_SCHEMA_VERSION:
        raise ResultContractError(
            f"Unsupported result schema_version {version!r}; expected {RESULT_SCHEMA_VERSION!r}"
        )
    stop_reason = payload.get("stop_reason")
    if stop_reason is not None and not isinstance(stop_reason, str):
        raise ResultContractError("stop_reason must be a string or null")
    summary = payload.get("summary", "")
    if not isinstance(summary, str):
        raise ResultContractError("summary must be a string")
    notes_raw = payload.get("notes", ())
    if not isinstance(notes_raw, (list, tuple)) or any(
        not isinstance(note, str) for note in notes_raw
    ):
        raise ResultContractError("notes must be a list of strings")
    return AgentReport(
        schema_version=version,
        stop_reason=stop_reason,
        summary=summary,
        notes=tuple(notes_raw),
    )


# ---------------------------------------------------------------------------
# Trusted measurements produced by the runner
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MeasuredOutcome:
    """Facts the runner measured itself; the only source of trusted fields."""

    exit_code: int
    patch_extracted: bool
    patch_bytes: int
    patch_sha256: str | None = None
    verify_executed: bool | None = None
    verify_passed: bool | None = None
    verify_exit_code: int | None = None
    verify_start_failed: bool = False
    security_passed: bool = True
    security_violations: tuple[str, ...] = ()
    inference_requests: int | None = None
    runner_executed: bool = True
    agent_executed_after_last_edit: bool | None = None
    interrupted: bool = False
    deadline_exceeded: bool = False
    config_error: bool = False
    oom: bool = False

    def __post_init__(self) -> None:
        if not _is_int(self.exit_code):
            raise ResultContractError("exit_code must be an integer")
        if not isinstance(self.patch_extracted, bool):
            raise ResultContractError("patch_extracted must be a boolean")
        if not _is_int(self.patch_bytes) or self.patch_bytes < 0:
            raise ResultContractError("patch_bytes must be a non-negative integer")
        if self.patch_sha256 is not None and (
            not isinstance(self.patch_sha256, str) or not self.patch_sha256.strip()
        ):
            raise ResultContractError("patch_sha256 must be a non-empty string or null")
        if self.verify_executed not in (True, False, None):
            raise ResultContractError("verify_executed must be a boolean or null")
        if self.verify_start_failed:
            if self.verify_executed is True or self.verify_passed is not None:
                raise ResultContractError("a verify that failed to start cannot be executed")
            if self.verify_exit_code is not None:
                raise ResultContractError("a verify that failed to start has no exit code")
        if self.verify_executed is True:
            if not isinstance(self.verify_passed, bool):
                raise ResultContractError("an executed verify must report passed")
            if not _is_int(self.verify_exit_code):
                raise ResultContractError("an executed verify must report an exit code")
            if self.verify_passed and self.verify_exit_code != 0:
                raise ResultContractError("a passed verify must exit 0")
        elif self.verify_passed is not None or self.verify_exit_code is not None:
            raise ResultContractError("verify results require verify_executed=true")
        if self.inference_requests is not None and (
            not _is_int(self.inference_requests) or self.inference_requests < 0
        ):
            raise ResultContractError("inference_requests must be a non-negative integer or null")
        if self.agent_executed_after_last_edit not in (True, False, None):
            raise ResultContractError("agent_executed_after_last_edit must be a boolean or null")
        for flag in (
            "runner_executed",
            "interrupted",
            "deadline_exceeded",
            "config_error",
            "oom",
        ):
            if not isinstance(getattr(self, flag), bool):
                raise ResultContractError(f"{flag} must be a boolean")
        if not isinstance(self.security_passed, bool):
            raise ResultContractError("security_passed must be a boolean")
        if not isinstance(self.security_violations, tuple) or any(
            not isinstance(item, str) for item in self.security_violations
        ):
            raise ResultContractError("security_violations must be a tuple of strings")

    def to_dict(self) -> dict[str, Any]:
        return {
            "exit_code": self.exit_code,
            "patch_extracted": self.patch_extracted,
            "patch_bytes": self.patch_bytes,
            "patch_sha256": self.patch_sha256,
            "verify_executed": self.verify_executed,
            "verify_passed": self.verify_passed,
            "verify_exit_code": self.verify_exit_code,
            "verify_start_failed": self.verify_start_failed,
            "security_passed": self.security_passed,
            "security_violations": list(self.security_violations),
            "inference_requests": self.inference_requests,
            "runner_executed": self.runner_executed,
            "agent_executed_after_last_edit": self.agent_executed_after_last_edit,
            "interrupted": self.interrupted,
            "deadline_exceeded": self.deadline_exceeded,
            "config_error": self.config_error,
            "oom": self.oom,
        }


# ---------------------------------------------------------------------------
# Assembled result.json v1.0
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AgentResult:
    """The assembled result.  Trusted fields come from :class:`MeasuredOutcome`."""

    schema_version: str
    stop_reason: str | None
    stop_class: str
    summary: str
    notes: tuple[str, ...]
    measured: MeasuredOutcome

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "stop_reason": self.stop_reason,
            "stop_class": self.stop_class,
            "summary": self.summary,
            "notes": list(self.notes),
            "trusted": self.measured.to_dict(),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)


_RESULT_KEYS = frozenset(
    {"schema_version", "stop_reason", "stop_class", "summary", "notes", "trusted"}
)
_TRUSTED_KEYS = frozenset(MeasuredOutcome.__dataclass_fields__)


def build_result(report: AgentReport, measured: MeasuredOutcome) -> AgentResult:
    """Assemble a v1.0 result from an untrusted report and trusted measurements."""
    return AgentResult(
        schema_version=RESULT_SCHEMA_VERSION,
        stop_reason=report.stop_reason,
        stop_class=classify_stop_reason(report.stop_reason),
        summary=report.summary,
        notes=report.notes,
        measured=measured,
    )


def parse_result_json(text: str) -> AgentResult:
    """Parse and validate a ``result.json`` v1.0 document.

    Unknown keys in the trusted part (and at the top level) are rejected, so a
    file cannot smuggle in fields the contract does not define.
    """
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ResultContractError(f"result.json is not valid JSON: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise ResultContractError("result.json must be a JSON object")
    _reject_unknown(payload, _RESULT_KEYS, "result.json")
    version = payload.get("schema_version")
    if not isinstance(version, str) or version != RESULT_SCHEMA_VERSION:
        raise ResultContractError(
            f"Unsupported result schema_version {version!r}; expected {RESULT_SCHEMA_VERSION!r}"
        )
    stop_reason = payload.get("stop_reason")
    if stop_reason is not None and not isinstance(stop_reason, str):
        raise ResultContractError("stop_reason must be a string or null")
    stop_class = payload.get("stop_class")
    expected_class = classify_stop_reason(stop_reason)
    if not isinstance(stop_class, str) or stop_class != expected_class:
        raise ResultContractError(
            f"stop_class {stop_class!r} does not match stop_reason ({expected_class!r})"
        )
    summary = payload.get("summary", "")
    if not isinstance(summary, str):
        raise ResultContractError("summary must be a string")
    notes_raw = payload.get("notes", ())
    if not isinstance(notes_raw, (list, tuple)) or any(
        not isinstance(note, str) for note in notes_raw
    ):
        raise ResultContractError("notes must be a list of strings")
    measured_raw = payload.get("trusted")
    if not isinstance(measured_raw, Mapping):
        raise ResultContractError("trusted must be a JSON object")
    _reject_unknown(measured_raw, _TRUSTED_KEYS, "trusted")
    return AgentResult(
        schema_version=version,
        stop_reason=stop_reason,
        stop_class=stop_class,
        summary=summary,
        notes=tuple(notes_raw),
        measured=_measured_from_mapping(measured_raw),
    )


def _measured_from_mapping(data: Mapping[str, Any]) -> MeasuredOutcome:
    violations_raw = data.get("security_violations", ())
    if not isinstance(violations_raw, (list, tuple)) or any(
        not isinstance(item, str) for item in violations_raw
    ):
        raise ResultContractError("trusted.security_violations must be a list of strings")
    return MeasuredOutcome(
        exit_code=_int_field(data, "exit_code"),
        patch_extracted=_bool_field(data, "patch_extracted"),
        patch_bytes=_int_field(data, "patch_bytes"),
        patch_sha256=_optional_str_field(data, "patch_sha256"),
        verify_executed=_optional_bool_field(data, "verify_executed"),
        verify_passed=_optional_bool_field(data, "verify_passed"),
        verify_exit_code=_optional_int_field(data, "verify_exit_code"),
        verify_start_failed=_bool_field(data, "verify_start_failed"),
        security_passed=_bool_field(data, "security_passed"),
        security_violations=tuple(violations_raw),
        inference_requests=_optional_int_field(data, "inference_requests"),
        runner_executed=_bool_field(data, "runner_executed"),
        agent_executed_after_last_edit=_optional_bool_field(data, "agent_executed_after_last_edit"),
        interrupted=_bool_field(data, "interrupted"),
        deadline_exceeded=_bool_field(data, "deadline_exceeded"),
        config_error=_bool_field(data, "config_error"),
        oom=_bool_field(data, "oom"),
    )


# ---------------------------------------------------------------------------
# Selective retry decision (pure)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AttemptDecision:
    """The queue transition for one attempt and, for a retry, its meta prompt."""

    status: str
    retry_reason: str | None = None
    suffix_instruction: str | None = None

    @property
    def retry(self) -> bool:
        return self.retry_reason is not None


def decide_attempt(
    result: AgentResult,
    *,
    allow_empty_patch: bool,
    attempt_count: int,
    max_attempts: int,
    verify_cmd: str | None,
) -> AttemptDecision:
    """Apply the Selective Retry table to one assembled attempt.

    The rule order is: anomalies, the independent verify result, the empty
    patch, then the non-empty patch.  The first matching rule decides, and only
    ``empty_patch`` and ``unverified_turn_limit`` ask for a retry.
    """
    measured = result.measured

    if not measured.security_passed:
        return AttemptDecision("failed")
    if not measured.patch_extracted:
        return AttemptDecision("failed")
    if measured.deadline_exceeded or result.stop_class == "wall_clock":
        return AttemptDecision("failed")
    if measured.interrupted:
        return AttemptDecision("failed")
    if measured.config_error:
        return AttemptDecision("failed")
    if measured.oom:
        return AttemptDecision("failed")
    if measured.exit_code not in (0, 1):
        return AttemptDecision("failed")
    if result.stop_class not in NORMAL_STOP_CLASSES:
        return AttemptDecision("failed")

    if measured.verify_start_failed:
        return AttemptDecision("failed")
    if measured.verify_executed is True and measured.verify_passed is False:
        return AttemptDecision("failed")
    if measured.verify_executed is True and measured.verify_passed is True:
        if _is_verified_ready(measured):
            return AttemptDecision("verified_ready")
        return AttemptDecision("review_ready")

    if measured.patch_bytes == 0:
        if allow_empty_patch:
            if (
                measured.exit_code == 0
                and measured.inference_requests is not None
                and measured.inference_requests >= 1
            ):
                return AttemptDecision("review_ready")
            return AttemptDecision("failed")
        if not _has_inference(measured.inference_requests):
            return AttemptDecision("failed")
        if attempt_count >= max_attempts:
            return AttemptDecision("failed")
        return _retry(RETRY_EMPTY_PATCH)

    if measured.inference_requests == 0:
        return AttemptDecision("failed")
    if verify_cmd is None:
        if measured.inference_requests is None:
            return AttemptDecision("review_ready")
        if measured.agent_executed_after_last_edit is None:
            return AttemptDecision("review_ready")
        if attempt_count >= max_attempts:
            return AttemptDecision("review_ready")
        if (
            not measured.runner_executed
            and measured.agent_executed_after_last_edit is False
            and result.stop_class == "budget"
        ):
            return _retry(RETRY_UNVERIFIED_TURN_LIMIT)
        return AttemptDecision("review_ready")
    if measured.verify_executed is not True:
        return AttemptDecision("review_ready")
    return AttemptDecision("review_ready")


def _is_verified_ready(measured: MeasuredOutcome) -> bool:
    return (
        measured.exit_code == 0
        and measured.patch_bytes > 0
        and measured.patch_sha256 is not None
        and measured.security_passed
    )


def _has_inference(value: int | None) -> bool:
    return value is not None and value > 0


def _retry(reason: str) -> AttemptDecision:
    return AttemptDecision(
        "retry_pending",
        retry_reason=reason,
        suffix_instruction=build_suffix_meta_instruction(reason),
    )


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _reject_unknown(mapping: Mapping[str, Any], allowed: frozenset[str], where: str) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise ResultContractError(f"Unknown keys in {where}: {unknown}")


def _int_field(data: Mapping[str, Any], key: str) -> int:
    value = data.get(key)
    if not _is_int(value):
        raise ResultContractError(f"trusted.{key} must be an integer")
    return value


def _optional_int_field(data: Mapping[str, Any], key: str) -> int | None:
    value = data.get(key)
    if value is None:
        return None
    if not _is_int(value):
        raise ResultContractError(f"trusted.{key} must be an integer or null")
    return value


def _bool_field(data: Mapping[str, Any], key: str) -> bool:
    value = data.get(key)
    if not isinstance(value, bool):
        raise ResultContractError(f"trusted.{key} must be a boolean")
    return value


def _optional_bool_field(data: Mapping[str, Any], key: str) -> bool | None:
    value = data.get(key)
    if value is None:
        return None
    if not isinstance(value, bool):
        raise ResultContractError(f"trusted.{key} must be a boolean or null")
    return value


def _optional_str_field(data: Mapping[str, Any], key: str) -> str | None:
    value = data.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ResultContractError(f"trusted.{key} must be a string or null")
    return value


__all__ = [
    "NORMAL_STOP_CLASSES",
    "RESULT_SCHEMA_VERSION",
    "RETRY_EMPTY_PATCH",
    "RETRY_REASONS",
    "RETRY_UNVERIFIED_TURN_LIMIT",
    "STOP_CLASSES",
    "SUFFIX_META_INSTRUCTIONS",
    "AgentReport",
    "AgentResult",
    "AttemptDecision",
    "MeasuredOutcome",
    "ResultContractError",
    "build_result",
    "build_suffix_meta_instruction",
    "classify_stop_reason",
    "decide_attempt",
    "parse_agent_report",
    "parse_result_json",
]
