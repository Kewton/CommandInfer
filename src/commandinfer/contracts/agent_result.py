"""``result.json`` v1.0 contract between the job runner and an agent harness.

The runner measures what an agent did: its exit status, the patch it extracted,
an independent verify run, a safety inspection and the number of inference
requests that reached the upstream.  The agent writes a self-report of what it
believes it did.  The two are different types: :func:`build_result` copies
trusted fields only from :class:`MeasuredOutcome`, so a self-report can never
overwrite them.  ``stop_class`` is always recomputed from ``stop_reason`` with
:func:`classify_stop_reason`, the single implementation shared with the
SWE-bench analysis script.

Anomalies in :func:`decide_attempt` come from measured values only.
``stop_class`` is self-reported, so it is read only to recognise the
``wall_clock`` stop (which never retries) and the ``budget`` stop needed by the
``unverified_turn_limit`` retry.  The QueueStore, not this module, checks that
an independent Verify used the same base revision and image as the attempt.

Phase 0 fixes the contract only.  Nothing here launches an agent, a container
or a provider.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

RESULT_SCHEMA_VERSION = "1.0"
MAX_RESULT_BYTES = 1024 * 1024
MAX_SUMMARY_BYTES = 64 * 1024
MAX_NOTES = 100
MAX_NOTES_BYTES = 64 * 1024
MAX_STOP_REASON_BYTES = 1024
MAX_JSON_DEPTH = 64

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
    _validate_stop_reason(stop_reason)
    summary = payload.get("summary", "")
    if not isinstance(summary, str):
        raise ResultContractError("summary must be a string")
    _validate_summary(summary)
    notes_raw = payload.get("notes", ())
    if not isinstance(notes_raw, (list, tuple)) or any(
        not isinstance(note, str) for note in notes_raw
    ):
        raise ResultContractError("notes must be a list of strings")
    _validate_notes(notes_raw)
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
        _require_optional_bool(self.verify_executed, "verify_executed")
        _require_optional_bool(self.verify_passed, "verify_passed")
        _require_optional_bool(
            self.agent_executed_after_last_edit, "agent_executed_after_last_edit"
        )
        if not isinstance(self.verify_start_failed, bool):
            raise ResultContractError("verify_start_failed must be a boolean")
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
        for flag in ("interrupted", "deadline_exceeded", "config_error", "oom"):
            if not isinstance(getattr(self, flag), bool):
                raise ResultContractError(f"{flag} must be a boolean")
        if not isinstance(self.security_passed, bool):
            raise ResultContractError("security_passed must be a boolean")
        if not isinstance(self.security_violations, tuple) or any(
            not isinstance(item, str) for item in self.security_violations
        ):
            raise ResultContractError("security_violations must be a tuple of strings")
        if self.security_passed and self.security_violations:
            raise ResultContractError(
                "security_passed=true contradicts a non-empty security_violations"
            )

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
        _validate_stop_reason(self.stop_reason)
        _validate_summary(self.summary)
        _validate_notes(self.notes)
        try:
            return json.dumps(self.to_dict(), sort_keys=True, allow_nan=False)
        except (ValueError, RecursionError) as exc:
            raise ResultContractError(f"result.json cannot be serialized: {exc}") from exc


_RESULT_KEYS = frozenset(
    {"schema_version", "stop_reason", "stop_class", "summary", "notes", "trusted"}
)
_TRUSTED_KEYS = frozenset(MeasuredOutcome.__dataclass_fields__)


def build_result(report: AgentReport, measured: MeasuredOutcome) -> AgentResult:
    """Assemble a v1.0 result from an untrusted report and trusted measurements."""
    if not isinstance(report, AgentReport) or report.schema_version != RESULT_SCHEMA_VERSION:
        raise ResultContractError(
            f"Agent report must carry schema_version {RESULT_SCHEMA_VERSION!r}"
        )
    _validate_stop_reason(report.stop_reason)
    _validate_summary(report.summary)
    _validate_notes(report.notes)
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

    The document is limited to 1 MiB, and ``NaN``/``Infinity`` are rejected.
    Unknown keys in the trusted part (and at the top level) are rejected, so a
    file cannot smuggle in fields the contract does not define.
    """
    if not isinstance(text, str):
        raise ResultContractError("result.json must be text")
    if _utf8_len(text, "result.json") > MAX_RESULT_BYTES:
        raise ResultContractError(f"result.json exceeds {MAX_RESULT_BYTES} bytes (1 MiB)")
    try:
        payload = json.loads(text, parse_constant=_reject_json_constant)
    except ResultContractError:
        raise
    except json.JSONDecodeError as exc:
        raise ResultContractError(f"result.json is not valid JSON: {exc}") from exc
    except RecursionError as exc:
        raise ResultContractError("result.json is nested too deeply") from exc
    except ValueError as exc:
        raise ResultContractError(f"result.json is not valid JSON: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise ResultContractError("result.json must be a JSON object")
    _check_depth(payload)
    _reject_unknown(payload, _RESULT_KEYS, "result.json")
    version = payload.get("schema_version")
    if not isinstance(version, str) or version != RESULT_SCHEMA_VERSION:
        raise ResultContractError(
            f"Unsupported result schema_version {version!r}; expected {RESULT_SCHEMA_VERSION!r}"
        )
    stop_reason = payload.get("stop_reason")
    if stop_reason is not None and not isinstance(stop_reason, str):
        raise ResultContractError("stop_reason must be a string or null")
    _validate_stop_reason(stop_reason)
    stop_class = payload.get("stop_class")
    expected_class = classify_stop_reason(stop_reason)
    if not isinstance(stop_class, str) or stop_class != expected_class:
        raise ResultContractError(
            f"stop_class {stop_class!r} does not match stop_reason ({expected_class!r})"
        )
    summary = payload.get("summary", "")
    if not isinstance(summary, str):
        raise ResultContractError("summary must be a string")
    _validate_summary(summary)
    notes_raw = payload.get("notes", ())
    if not isinstance(notes_raw, (list, tuple)) or any(
        not isinstance(note, str) for note in notes_raw
    ):
        raise ResultContractError("notes must be a list of strings")
    _validate_notes(notes_raw)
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

    The rule order is: measured anomalies, the independent verify result, the
    empty patch, then the non-empty patch.  The first matching rule decides, and
    only ``empty_patch`` and ``unverified_turn_limit`` ask for a retry.  A blank
    ``verify_cmd`` means no verify was configured.  A ``wall_clock`` stop only
    forbids a retry; it does not change how the verify result or the patch is
    classified.

    The QueueStore, not this function, checks that the independent Verify used
    the same base revision and image as the attempt; here only the measured
    verify result is read.
    """
    if not _is_int(attempt_count) or attempt_count < 1:
        raise ValueError("attempt_count must be an integer >= 1")
    if not _is_int(max_attempts) or max_attempts < 1:
        raise ValueError("max_attempts must be an integer >= 1")
    if not isinstance(allow_empty_patch, bool):
        raise ValueError("allow_empty_patch must be a boolean")
    effective_verify_cmd = verify_cmd.strip() if isinstance(verify_cmd, str) else None
    if not effective_verify_cmd:
        effective_verify_cmd = None
    measured = result.measured

    if not measured.security_passed:
        return AttemptDecision("failed")
    if not measured.patch_extracted:
        return AttemptDecision("failed")
    if measured.deadline_exceeded:
        return AttemptDecision("failed")
    if measured.interrupted:
        return AttemptDecision("failed")
    if measured.config_error:
        return AttemptDecision("failed")
    if measured.oom:
        return AttemptDecision("failed")
    if measured.exit_code not in (0, 1):
        return AttemptDecision("failed")

    if measured.verify_start_failed:
        return AttemptDecision("failed")
    if measured.verify_executed is True and measured.verify_passed is False:
        return AttemptDecision("failed")
    if measured.verify_executed is True and measured.verify_passed is True:
        if measured.patch_bytes == 0:
            return _empty_patch_decision(
                measured,
                allow_empty_patch=allow_empty_patch,
                retry_allowed=False,
                attempt_count=attempt_count,
                max_attempts=max_attempts,
            )
        if measured.inference_requests == 0:
            return AttemptDecision("failed")
        if _is_verified_ready(measured, effective_verify_cmd):
            return AttemptDecision("verified_ready")
        return AttemptDecision("review_ready")

    if measured.patch_bytes == 0:
        return _empty_patch_decision(
            measured,
            allow_empty_patch=allow_empty_patch,
            retry_allowed=result.stop_class != "wall_clock",
            attempt_count=attempt_count,
            max_attempts=max_attempts,
        )

    if measured.inference_requests == 0:
        return AttemptDecision("failed")
    if effective_verify_cmd is None:
        if measured.inference_requests is None:
            return AttemptDecision("review_ready")
        if measured.agent_executed_after_last_edit is None:
            return AttemptDecision("review_ready")
        if attempt_count >= max_attempts:
            return AttemptDecision("review_ready")
        if measured.verify_executed is False and measured.agent_executed_after_last_edit is False:
            if result.stop_class == "budget":
                return _retry(RETRY_UNVERIFIED_TURN_LIMIT)
        return AttemptDecision("review_ready")
    return AttemptDecision("review_ready")


def _empty_patch_decision(
    measured: MeasuredOutcome,
    *,
    allow_empty_patch: bool,
    retry_allowed: bool,
    attempt_count: int,
    max_attempts: int,
) -> AttemptDecision:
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
    if not retry_allowed or attempt_count >= max_attempts:
        return AttemptDecision("failed")
    return _retry(RETRY_EMPTY_PATCH)


def _is_verified_ready(measured: MeasuredOutcome, verify_cmd: str | None) -> bool:
    return (
        measured.exit_code == 0
        and measured.security_passed
        and measured.patch_bytes > 0
        and measured.patch_sha256 is not None
        and verify_cmd is not None
        and measured.verify_exit_code == 0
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


def _utf8_len(text: str, label: str) -> int:
    try:
        return len(text.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise ResultContractError(f"{label} is not valid UTF-8: {exc}") from exc


def _check_depth(value: Any, limit: int = MAX_JSON_DEPTH) -> None:
    stack: list[tuple[Any, int]] = [(value, 1)]
    while stack:
        current, depth = stack.pop()
        if depth > limit:
            raise ResultContractError("result.json is nested too deeply")
        if isinstance(current, Mapping):
            stack.extend((child, depth + 1) for child in current.values())
        elif isinstance(current, (list, tuple)):
            stack.extend((child, depth + 1) for child in current)


def _validate_summary(summary: str) -> None:
    if _utf8_len(summary, "summary") > MAX_SUMMARY_BYTES:
        raise ResultContractError(f"summary exceeds {MAX_SUMMARY_BYTES} bytes")


def _validate_notes(notes: Sequence[str]) -> None:
    if len(notes) > MAX_NOTES:
        raise ResultContractError(f"notes exceeds {MAX_NOTES} items")
    total = 0
    for index, note in enumerate(notes):
        total += _utf8_len(note, f"notes[{index}]")
        if total > MAX_NOTES_BYTES:
            raise ResultContractError(f"notes exceeds {MAX_NOTES_BYTES} bytes in total")


def _validate_stop_reason(stop_reason: str | None) -> None:
    if stop_reason is None:
        return
    if _utf8_len(stop_reason, "stop_reason") > MAX_STOP_REASON_BYTES:
        raise ResultContractError(f"stop_reason exceeds {MAX_STOP_REASON_BYTES} bytes")


def _require_optional_bool(value: Any, name: str) -> None:
    if value is not None and not isinstance(value, bool):
        raise ResultContractError(f"{name} must be a boolean or null")


def _reject_json_constant(value: str) -> None:
    raise ResultContractError(f"result.json may not contain {value}")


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
    "MAX_NOTES",
    "MAX_NOTES_BYTES",
    "MAX_RESULT_BYTES",
    "MAX_STOP_REASON_BYTES",
    "MAX_SUMMARY_BYTES",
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
