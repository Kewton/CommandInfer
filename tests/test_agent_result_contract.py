"""Contract tests for ``result.json`` v1.0 and the Selective Retry table (Issue #49).

All data here is synthetic: no gold patch, gold test or real evaluation output.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from commandinfer.adapters import AgentAdapter, Invocation, InvocationRequest
from commandinfer.contracts.agent_result import (
    MAX_NOTES,
    MAX_NOTES_BYTES,
    MAX_RESULT_BYTES,
    MAX_STOP_REASON_BYTES,
    MAX_SUMMARY_BYTES,
    NORMAL_STOP_CLASSES,
    RESULT_SCHEMA_VERSION,
    RETRY_EMPTY_PATCH,
    RETRY_REASONS,
    RETRY_UNVERIFIED_TURN_LIMIT,
    STOP_CLASSES,
    AgentReport,
    AgentResult,
    MeasuredOutcome,
    ResultContractError,
    build_result,
    build_suffix_meta_instruction,
    classify_stop_reason,
    decide_attempt,
    parse_agent_report,
    parse_result_json,
)

DESIGN_DOC = Path(__file__).resolve().parent.parent / "docs" / "design-zero-trust-queue.md"


def make_result(stop_reason: str | None = "completed", **overrides: object):
    values: dict[str, object] = {
        "exit_code": 0,
        "patch_extracted": True,
        "patch_bytes": 10,
        "patch_sha256": "0" * 64,
        "agent_executed_after_last_edit": False,
    }
    values.update(overrides)
    measured = MeasuredOutcome(**values)  # type: ignore[arg-type]
    return build_result(AgentReport(RESULT_SCHEMA_VERSION, stop_reason), measured)


def decide(result, **overrides: object):
    options: dict[str, object] = {
        "allow_empty_patch": False,
        "attempt_count": 1,
        "max_attempts": 3,
        "verify_cmd": None,
    }
    options.update(overrides)
    return decide_attempt(result, **options)  # type: ignore[arg-type]


def unverified_result(**overrides: object):
    """A result that satisfies every unverified_turn_limit condition."""
    values: dict[str, object] = {
        "stop_reason": "budget_exhausted",
        "patch_bytes": 4,
        "inference_requests": 2,
        "verify_executed": False,
        "agent_executed_after_last_edit": False,
    }
    values.update(overrides)
    return make_result(**values)


# ---------------------------------------------------------------------------
# classify_stop_reason: unchanged classification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        (None, "no_stop_event"),
        ("", "no_stop_event"),
        ("   ", "no_stop_event"),
        ("completed", "completed"),
        ("Completed: done", "completed"),
        ("budget_exhausted", "budget"),
        ("max_iterations reached", "budget"),
        ("iteration budget exhausted", "budget"),
        ("wall_clock_timeout", "wall_clock"),
        ("offline", "offline"),
        ("workspace_policy_blocked: hidden path", "hidden_path"),
        ("workspace_policy_blocked: outside workspace", "policy_blocked"),
        ("stream_error", "stream"),
        ("stagnation detected", "guard"),
        ("loop_progress_exhausted", "guard"),
        ("repeated no progress", "guard"),
        ("something unexpected", "other"),
    ],
)
def test_classify_stop_reason_matches_existing_classification(
    reason: str | None, expected: str
) -> None:
    assert classify_stop_reason(reason) == expected
    assert expected in STOP_CLASSES


def test_stop_class_constants_unchanged() -> None:
    assert NORMAL_STOP_CLASSES == frozenset({"completed", "budget"})
    assert set(STOP_CLASSES) == {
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
    }


# ---------------------------------------------------------------------------
# result.json parsing / validation
# ---------------------------------------------------------------------------


def test_parse_agent_report_accepts_only_string_version() -> None:
    assert parse_agent_report({"schema_version": "1.0"}).schema_version == "1.0"
    for bad in (1.0, 1, "1.1", None):
        with pytest.raises(ResultContractError):
            parse_agent_report({"schema_version": bad})


def test_parse_agent_report_discards_trusted_lookalike_keys() -> None:
    report = parse_agent_report(
        {
            "schema_version": "1.0",
            "stop_reason": "completed",
            "summary": "done",
            "notes": ["n1"],
            "exit_code": 99,
            "patch_bytes": 0,
            "verify_passed": False,
            "inference_requests": 0,
            "trusted": {"exit_code": 99},
        }
    )
    assert report.stop_reason == "completed"
    assert report.summary == "done"
    assert report.notes == ("n1",)


def test_build_result_never_takes_trusted_fields_from_self_report() -> None:
    result = make_result(
        exit_code=0,
        patch_extracted=True,
        patch_bytes=7,
        patch_sha256="a" * 64,
        inference_requests=4,
        verify_executed=True,
        verify_passed=True,
        verify_exit_code=0,
    )
    trusted = result.to_dict()["trusted"]
    assert trusted["exit_code"] == 0
    assert trusted["patch_bytes"] == 7
    assert trusted["inference_requests"] == 4
    assert trusted["verify_passed"] is True
    self_report = parse_agent_report(
        {"schema_version": "1.0", "stop_reason": "completed", "exit_code": 5}
    )
    rebuilt = build_result(self_report, result.measured)
    assert rebuilt.to_dict()["trusted"]["exit_code"] == 0


def test_build_result_rejects_a_report_with_a_wrong_version() -> None:
    with pytest.raises(ResultContractError, match="schema_version"):
        build_result(
            AgentReport("0.9"),
            MeasuredOutcome(exit_code=0, patch_extracted=True, patch_bytes=1),
        )


def test_stop_class_is_recomputed_from_stop_reason() -> None:
    result = make_result(stop_reason="budget_exhausted")
    assert result.stop_class == "budget"
    assert parse_result_json(result.to_json()).stop_class == "budget"


def test_parse_result_json_round_trips() -> None:
    result = make_result(
        stop_reason="completed",
        verify_executed=True,
        verify_passed=True,
        verify_exit_code=0,
    )
    parsed = parse_result_json(result.to_json())
    assert parsed.to_dict() == result.to_dict()


def test_parse_result_json_rejects_unknown_trusted_key() -> None:
    document = make_result().to_dict()
    document["trusted"]["surprise"] = True
    with pytest.raises(ResultContractError, match="Unknown keys in trusted"):
        parse_result_json(json.dumps(document))


def test_parse_result_json_rejects_unknown_top_level_key() -> None:
    document = make_result().to_dict()
    document["surprise"] = True
    with pytest.raises(ResultContractError, match="Unknown keys in result.json"):
        parse_result_json(json.dumps(document))


def test_parse_result_json_rejects_stop_class_mismatch() -> None:
    document = make_result(stop_reason="completed").to_dict()
    document["stop_class"] = "failed"
    with pytest.raises(ResultContractError, match="stop_class"):
        parse_result_json(json.dumps(document))


def test_parse_result_json_rejects_bad_schema_version() -> None:
    document = make_result().to_dict()
    document["schema_version"] = 1.0
    with pytest.raises(ResultContractError, match="schema_version"):
        parse_result_json(json.dumps(document))


def test_parse_result_json_rejects_non_bool_trusted_flags() -> None:
    for value in (0, 1, 0.0):
        document = make_result().to_dict()
        document["trusted"]["verify_executed"] = value
        with pytest.raises(ResultContractError, match="boolean"):
            parse_result_json(json.dumps(document))


def test_parse_result_json_rejects_nan_and_infinity_everywhere() -> None:
    text = make_result().to_json()
    cases = [
        ('"exit_code": 0', "NaN"),
        ('"summary": ""', "Infinity"),
        ('"stop_reason": "completed"', "-Infinity"),
        (f'"patch_sha256": "{"0" * 64}"', "NaN"),
    ]
    for needle, constant in cases:
        assert needle in text
        broken = text.replace(needle, needle.split(":")[0] + f": {constant}")
        with pytest.raises(ResultContractError, match=constant):
            parse_result_json(broken)


def test_parse_result_json_rejects_excessive_nesting() -> None:
    depth = 5000
    text = '{"schema_version":' + "[" * depth + "]" * depth + "}"
    with pytest.raises(ResultContractError, match="nested too deeply"):
        parse_result_json(text)


def test_parse_result_json_rejects_depth_above_the_check_limit() -> None:
    depth = 70
    text = (
        '{"schema_version": "1.0", "trusted": {"security_violations": '
        + "[" * depth
        + "]" * depth
        + "}}"
    )
    with pytest.raises(ResultContractError, match="nested too deeply"):
        parse_result_json(text)


def test_to_json_rejects_nan_and_infinity() -> None:
    for value in (float("nan"), float("inf"), float("-inf")):
        measured = MeasuredOutcome(exit_code=0, patch_extracted=True, patch_bytes=1)
        object.__setattr__(measured, "exit_code", value)
        result = AgentResult(RESULT_SCHEMA_VERSION, "completed", "completed", "", (), measured)
        with pytest.raises(ResultContractError, match="cannot be serialized"):
            result.to_json()


def test_to_json_rejects_non_utf8_text() -> None:
    result = AgentResult(
        schema_version=RESULT_SCHEMA_VERSION,
        stop_reason="completed",
        stop_class="completed",
        summary="bad \ud800 surrogate",
        notes=(),
        measured=MeasuredOutcome(exit_code=0, patch_extracted=True, patch_bytes=1),
    )
    with pytest.raises(ResultContractError, match="UTF-8"):
        result.to_json()


def test_parse_result_json_enforces_the_size_limit() -> None:
    with pytest.raises(ResultContractError, match="MiB"):
        parse_result_json("x" * (MAX_RESULT_BYTES + 1))


def test_agent_report_limits_summary_and_notes() -> None:
    with pytest.raises(ResultContractError, match="summary"):
        parse_agent_report({"schema_version": "1.0", "summary": "a" * (MAX_SUMMARY_BYTES + 1)})
    with pytest.raises(ResultContractError, match="notes"):
        parse_agent_report({"schema_version": "1.0", "notes": ["n"] * (MAX_NOTES + 1)})


def test_result_json_limits_apply_on_parse_and_build() -> None:
    document = make_result().to_dict()
    document["summary"] = "a" * (MAX_SUMMARY_BYTES + 1)
    with pytest.raises(ResultContractError, match="summary"):
        parse_result_json(json.dumps(document))
    document = make_result().to_dict()
    document["notes"] = ["n"] * (MAX_NOTES + 1)
    with pytest.raises(ResultContractError, match="notes"):
        parse_result_json(json.dumps(document))
    measured = MeasuredOutcome(exit_code=0, patch_extracted=True, patch_bytes=1)
    with pytest.raises(ResultContractError, match="summary"):
        build_result(
            AgentReport(RESULT_SCHEMA_VERSION, summary="a" * (MAX_SUMMARY_BYTES + 1)),
            measured,
        )
    with pytest.raises(ResultContractError, match="notes"):
        build_result(AgentReport(RESULT_SCHEMA_VERSION, notes=("n",) * (MAX_NOTES + 1)), measured)


def test_parse_result_json_wraps_json_value_errors() -> None:
    huge_integer = "9" * 4301
    text = '{"schema_version": "1.0", "trusted": {"exit_code": ' + huge_integer + "}}"
    with pytest.raises(ResultContractError, match="not valid JSON"):
        parse_result_json(text)


def test_parse_result_json_does_not_double_wrap_result_errors() -> None:
    text = make_result().to_json().replace('"exit_code": 0', '"exit_code": NaN')
    with pytest.raises(ResultContractError) as excinfo:
        parse_result_json(text)
    assert str(excinfo.value) == "result.json may not contain NaN"
    assert excinfo.value.__cause__ is None


def test_stop_reason_limit_applies_everywhere() -> None:
    long_reason = "x" * (MAX_STOP_REASON_BYTES + 1)
    measured = MeasuredOutcome(exit_code=0, patch_extracted=True, patch_bytes=1)
    with pytest.raises(ResultContractError, match="stop_reason"):
        parse_agent_report({"schema_version": "1.0", "stop_reason": long_reason})
    with pytest.raises(ResultContractError, match="stop_reason"):
        build_result(AgentReport(RESULT_SCHEMA_VERSION, stop_reason=long_reason), measured)
    document = make_result().to_dict()
    document["stop_reason"] = long_reason
    document["stop_class"] = classify_stop_reason(long_reason)
    with pytest.raises(ResultContractError, match="stop_reason"):
        parse_result_json(json.dumps(document))
    result = AgentResult(
        RESULT_SCHEMA_VERSION,
        long_reason,
        classify_stop_reason(long_reason),
        "",
        (),
        measured,
    )
    with pytest.raises(ResultContractError, match="stop_reason"):
        result.to_json()


def test_stop_reason_must_be_utf8_everywhere() -> None:
    bad_reason = "bad \ud800"
    measured = MeasuredOutcome(exit_code=0, patch_extracted=True, patch_bytes=1)
    with pytest.raises(ResultContractError, match="UTF-8"):
        parse_agent_report({"schema_version": "1.0", "stop_reason": bad_reason})
    with pytest.raises(ResultContractError, match="UTF-8"):
        build_result(AgentReport(RESULT_SCHEMA_VERSION, stop_reason=bad_reason), measured)
    document = make_result().to_dict()
    document["stop_reason"] = bad_reason
    document["stop_class"] = classify_stop_reason(bad_reason)
    with pytest.raises(ResultContractError, match="UTF-8"):
        parse_result_json(json.dumps(document))
    result = AgentResult(
        RESULT_SCHEMA_VERSION,
        bad_reason,
        classify_stop_reason(bad_reason),
        "",
        (),
        measured,
    )
    with pytest.raises(ResultContractError, match="UTF-8"):
        result.to_json()


def test_notes_total_bytes_limit_applies_everywhere() -> None:
    each = "n" * (MAX_NOTES_BYTES // 2 + 1)
    notes = (each, each)
    measured = MeasuredOutcome(exit_code=0, patch_extracted=True, patch_bytes=1)
    with pytest.raises(ResultContractError, match="notes"):
        parse_agent_report({"schema_version": "1.0", "notes": list(notes)})
    with pytest.raises(ResultContractError, match="notes"):
        build_result(AgentReport(RESULT_SCHEMA_VERSION, notes=notes), measured)
    document = make_result().to_dict()
    document["notes"] = list(notes)
    with pytest.raises(ResultContractError, match="notes"):
        parse_result_json(json.dumps(document))
    result = AgentResult(RESULT_SCHEMA_VERSION, "completed", "completed", "", notes, measured)
    with pytest.raises(ResultContractError, match="notes"):
        result.to_json()


def test_measured_outcome_rejects_inconsistent_verify() -> None:
    with pytest.raises(ResultContractError):
        MeasuredOutcome(
            exit_code=0,
            patch_extracted=True,
            patch_bytes=1,
            verify_executed=True,
            verify_passed=True,
            verify_exit_code=1,
        )
    with pytest.raises(ResultContractError):
        MeasuredOutcome(
            exit_code=0,
            patch_extracted=True,
            patch_bytes=1,
            verify_executed=False,
            verify_passed=True,
        )
    with pytest.raises(ResultContractError):
        MeasuredOutcome(
            exit_code=0,
            patch_extracted=True,
            patch_bytes=1,
            verify_start_failed=True,
            verify_executed=True,
        )


def test_measured_outcome_rejects_non_bool_flags() -> None:
    for value in (0, 1, 0.0):
        with pytest.raises(ResultContractError, match="boolean"):
            MeasuredOutcome(
                exit_code=0,
                patch_extracted=True,
                patch_bytes=1,
                verify_executed=value,  # type: ignore[arg-type]
            )
        with pytest.raises(ResultContractError, match="boolean"):
            MeasuredOutcome(
                exit_code=0,
                patch_extracted=True,
                patch_bytes=1,
                agent_executed_after_last_edit=value,  # type: ignore[arg-type]
            )


def test_security_pass_cannot_carry_violations() -> None:
    with pytest.raises(ResultContractError, match="security"):
        MeasuredOutcome(
            exit_code=0,
            patch_extracted=True,
            patch_bytes=1,
            security_passed=True,
            security_violations=("raw-key",),
        )
    MeasuredOutcome(
        exit_code=0,
        patch_extracted=True,
        patch_bytes=1,
        security_passed=False,
        security_violations=("raw-key",),
    )


# ---------------------------------------------------------------------------
# Selective Retry: measured anomalies only
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {"security_passed": False},
        {"patch_extracted": False},
        {"deadline_exceeded": True},
        {"interrupted": True},
        {"config_error": True},
        {"oom": True},
        {"exit_code": 2},
        {"verify_start_failed": True},
    ],
)
def test_anomalies_fail_without_retry(overrides: dict[str, object]) -> None:
    decision = decide(make_result(**overrides))
    assert decision.status == "failed"
    assert decision.retry is False
    assert decision.retry_reason is None


@pytest.mark.parametrize(
    "stop_reason",
    [
        None,
        "offline",
        "workspace_policy_blocked: hidden path",
        "stream_error",
        "stagnation",
        "something unexpected",
    ],
)
def test_self_reported_stop_class_does_not_force_failure(stop_reason: str | None) -> None:
    result = make_result(
        stop_reason=stop_reason,
        verify_executed=True,
        verify_passed=True,
        verify_exit_code=0,
    )
    decision = decide(result, verify_cmd="pytest -q")
    assert decision.status == "verified_ready"
    assert decision.retry is False


def test_wall_clock_empty_patch_fails_without_retry() -> None:
    result = make_result(
        stop_reason="wall_clock_timeout",
        patch_bytes=0,
        patch_sha256=None,
        inference_requests=5,
    )
    decision = decide(result)
    assert decision.status == "failed"
    assert decision.retry is False


def test_wall_clock_empty_patch_with_allow_empty_follows_empty_report_rule() -> None:
    result = make_result(
        stop_reason="wall_clock_timeout",
        patch_bytes=0,
        patch_sha256=None,
        inference_requests=1,
    )
    decision = decide(result, allow_empty_patch=True)
    assert decision.status == "review_ready"
    assert decision.retry is False


def test_wall_clock_does_not_override_verify_failure() -> None:
    result = make_result(
        stop_reason="wall_clock_timeout",
        patch_bytes=5,
        inference_requests=2,
        verify_executed=True,
        verify_passed=False,
        verify_exit_code=1,
    )
    decision = decide(result, verify_cmd="pytest -q")
    assert decision.status == "failed"
    assert decision.retry is False


def test_wall_clock_does_not_override_verify_start_failure() -> None:
    result = make_result(
        stop_reason="wall_clock_timeout",
        patch_bytes=5,
        inference_requests=2,
        verify_start_failed=True,
    )
    decision = decide(result, verify_cmd="pytest -q")
    assert decision.status == "failed"
    assert decision.retry is False


def test_wall_clock_does_not_override_zero_inference() -> None:
    result = make_result(
        stop_reason="wall_clock_timeout",
        patch_bytes=5,
        inference_requests=0,
    )
    decision = decide(result, verify_cmd=None)
    assert decision.status == "failed"
    assert decision.retry is False


def test_wall_clock_verified_ready_when_verify_passes() -> None:
    result = make_result(
        stop_reason="wall_clock_timeout",
        patch_bytes=5,
        inference_requests=2,
        verify_executed=True,
        verify_passed=True,
        verify_exit_code=0,
    )
    decision = decide(result, verify_cmd="pytest -q")
    assert decision.status == "verified_ready"
    assert decision.retry is False


def test_wall_clock_non_empty_patch_without_verify_is_review_ready() -> None:
    result = make_result(
        stop_reason="wall_clock_timeout",
        patch_bytes=5,
        inference_requests=2,
    )
    decision = decide(result, verify_cmd=None)
    assert decision.status == "review_ready"
    assert decision.retry is False


# ---------------------------------------------------------------------------
# Selective Retry: independent verify result
# ---------------------------------------------------------------------------


def test_verify_failure_is_failed_and_not_retried() -> None:
    result = make_result(
        verify_executed=True,
        verify_passed=False,
        verify_exit_code=1,
    )
    decision = decide(result, verify_cmd="pytest -q")
    assert decision.status == "failed"
    assert decision.retry is False


def test_verified_ready_requires_clean_measurements() -> None:
    result = make_result(
        exit_code=0,
        patch_bytes=12,
        patch_sha256="b" * 64,
        verify_executed=True,
        verify_passed=True,
        verify_exit_code=0,
    )
    decision = decide(result, verify_cmd="pytest -q")
    assert decision.status == "verified_ready"
    assert decision.retry is False


def test_verify_success_with_agent_exit_1_is_review_ready() -> None:
    result = make_result(
        exit_code=1,
        verify_executed=True,
        verify_passed=True,
        verify_exit_code=0,
    )
    decision = decide(result, verify_cmd="pytest -q")
    assert decision.status == "review_ready"
    assert decision.retry is False


def test_verify_success_with_empty_patch_fails_without_retry() -> None:
    result = make_result(
        patch_bytes=0,
        patch_sha256=None,
        inference_requests=5,
        verify_executed=True,
        verify_passed=True,
        verify_exit_code=0,
    )
    decision = decide(result, verify_cmd="pytest -q")
    assert decision.status == "failed"
    assert decision.retry is False


def test_verify_success_with_zero_inference_is_failed() -> None:
    result = make_result(
        inference_requests=0,
        verify_executed=True,
        verify_passed=True,
        verify_exit_code=0,
    )
    decision = decide(result, verify_cmd="pytest -q")
    assert decision.status == "failed"
    assert decision.retry is False


def test_verified_ready_requires_a_hash_and_a_non_blank_verify_cmd() -> None:
    no_hash = make_result(
        patch_sha256=None,
        inference_requests=2,
        verify_executed=True,
        verify_passed=True,
        verify_exit_code=0,
    )
    assert decide(no_hash, verify_cmd="pytest -q").status == "review_ready"
    blank_cmd = make_result(
        inference_requests=2,
        verify_executed=True,
        verify_passed=True,
        verify_exit_code=0,
    )
    assert decide(blank_cmd, verify_cmd="   ").status == "review_ready"


# ---------------------------------------------------------------------------
# Selective Retry: empty patch
# ---------------------------------------------------------------------------


def test_empty_patch_retries_when_inference_is_confirmed() -> None:
    result = make_result(patch_bytes=0, patch_sha256=None, inference_requests=3)
    decision = decide(result)
    assert decision.status == "retry_pending"
    assert decision.retry_reason == RETRY_EMPTY_PATCH
    assert decision.suffix_instruction == build_suffix_meta_instruction(RETRY_EMPTY_PATCH)


@pytest.mark.parametrize("inference", [0, None])
def test_empty_patch_not_retried_without_confirmed_inference(inference: int | None) -> None:
    result = make_result(patch_bytes=0, patch_sha256=None, inference_requests=inference)
    decision = decide(result)
    assert decision.status == "failed"
    assert decision.retry is False


def test_empty_patch_at_attempt_limit_fails_without_retry() -> None:
    result = make_result(patch_bytes=0, patch_sha256=None, inference_requests=2)
    decision = decide(result, attempt_count=2, max_attempts=2)
    assert decision.status == "failed"
    assert decision.retry is False


def test_allow_empty_patch_reviews_only_a_confirmed_empty_report() -> None:
    confirmed = make_result(patch_bytes=0, patch_sha256=None, inference_requests=1)
    assert decide(confirmed, allow_empty_patch=True).status == "review_ready"
    assert decide(confirmed, allow_empty_patch=True).retry is False
    for overrides in (
        {"exit_code": 1, "inference_requests": 1},
        {"exit_code": 0, "inference_requests": 0},
        {"exit_code": 0, "inference_requests": None},
    ):
        result = make_result(patch_bytes=0, patch_sha256=None, **overrides)
        decision = decide(result, allow_empty_patch=True)
        assert decision.status == "failed"
        assert decision.retry is False


# ---------------------------------------------------------------------------
# Selective Retry: non-empty patch
# ---------------------------------------------------------------------------


def test_non_empty_diff_without_verify_cmd_is_review_ready() -> None:
    decision = decide(make_result(inference_requests=2))
    assert decision.status == "review_ready"
    assert decision.retry is False


def test_non_empty_diff_with_zero_inference_is_failed() -> None:
    decision = decide(make_result(inference_requests=0))
    assert decision.status == "failed"
    assert decision.retry is False


def test_declared_verify_cmd_that_did_not_execute_is_review_ready() -> None:
    decision = decide(unverified_result(), verify_cmd="pytest -q")
    assert decision.status == "review_ready"
    assert decision.retry is False


def test_unverified_turn_limit_retries_on_explicit_non_execution() -> None:
    decision = decide(unverified_result(), verify_cmd=None)
    assert decision.status == "retry_pending"
    assert decision.retry_reason == RETRY_UNVERIFIED_TURN_LIMIT
    assert decision.suffix_instruction == build_suffix_meta_instruction(RETRY_UNVERIFIED_TURN_LIMIT)


def test_blank_verify_cmd_keeps_the_unverified_turn_limit_retry() -> None:
    decision = decide(unverified_result(), verify_cmd="  \t ")
    assert decision.status == "retry_pending"
    assert decision.retry_reason == RETRY_UNVERIFIED_TURN_LIMIT


@pytest.mark.parametrize(
    "overrides",
    [
        {"inference_requests": None},
        {"verify_executed": None},
        {"agent_executed_after_last_edit": None},
    ],
)
def test_unverified_turn_limit_single_unknown_condition_does_not_retry(
    overrides: dict[str, object],
) -> None:
    decision = decide(unverified_result(**overrides), verify_cmd=None)
    assert decision.status == "review_ready"
    assert decision.retry is False


def test_unverified_turn_limit_does_not_retry_when_agent_executed_after_edit() -> None:
    decision = decide(unverified_result(agent_executed_after_last_edit=True), verify_cmd=None)
    assert decision.status == "review_ready"
    assert decision.retry is False


def test_unverified_turn_limit_does_not_retry_at_attempt_limit() -> None:
    decision = decide(unverified_result(), verify_cmd=None, attempt_count=2, max_attempts=2)
    assert decision.status == "review_ready"
    assert decision.retry is False


def test_only_empty_patch_and_unverified_turn_limit_are_retryable() -> None:
    scenarios = [
        make_result(patch_bytes=0, patch_sha256=None, inference_requests=1),
        make_result(
            stop_reason="budget_exhausted",
            patch_bytes=1,
            inference_requests=1,
            verify_executed=False,
            agent_executed_after_last_edit=False,
        ),
        make_result(inference_requests=1),
        make_result(patch_bytes=0, patch_sha256=None, inference_requests=0),
        make_result(verify_executed=True, verify_passed=False, verify_exit_code=1),
    ]
    for result in scenarios:
        decision = decide(result)
        assert decision.retry_reason is None or decision.retry_reason in RETRY_REASONS


def test_decision_priority_order() -> None:
    cases = [
        # A measured anomaly beats a successful verify.
        (
            {
                "security_passed": False,
                "verify_executed": True,
                "verify_passed": True,
                "verify_exit_code": 0,
            },
            {"verify_cmd": "pytest"},
            "failed",
            None,
        ),
        (
            {
                "exit_code": 2,
                "verify_executed": True,
                "verify_passed": True,
                "verify_exit_code": 0,
            },
            {"verify_cmd": "pytest"},
            "failed",
            None,
        ),
        (
            {
                "deadline_exceeded": True,
                "verify_executed": True,
                "verify_passed": True,
                "verify_exit_code": 0,
            },
            {"verify_cmd": "pytest"},
            "failed",
            None,
        ),
        # Verify runs before the empty-patch rule.
        (
            {
                "patch_bytes": 0,
                "patch_sha256": None,
                "inference_requests": 5,
                "verify_executed": True,
                "verify_passed": False,
                "verify_exit_code": 1,
            },
            {"verify_cmd": "pytest"},
            "failed",
            None,
        ),
        # Empty patch decides before the non-empty rules.
        (
            {"patch_bytes": 0, "patch_sha256": None, "inference_requests": 5},
            {},
            "retry_pending",
            RETRY_EMPTY_PATCH,
        ),
        ({"patch_bytes": 0, "patch_sha256": None, "inference_requests": 0}, {}, "failed", None),
        # Non-empty with zero inference fails before the review fallback.
        ({"inference_requests": 0}, {}, "failed", None),
        # wall_clock only forbids a retry; the verify result still decides.
        (
            {
                "stop_reason": "wall_clock_timeout",
                "patch_bytes": 5,
                "verify_executed": True,
                "verify_passed": False,
                "verify_exit_code": 1,
            },
            {"verify_cmd": "pytest"},
            "failed",
            None,
        ),
        (
            {
                "stop_reason": "wall_clock_timeout",
                "patch_bytes": 5,
                "verify_executed": True,
                "verify_passed": True,
                "verify_exit_code": 0,
            },
            {"verify_cmd": "pytest"},
            "verified_ready",
            None,
        ),
        (
            {
                "stop_reason": "wall_clock_timeout",
                "patch_bytes": 0,
                "patch_sha256": None,
                "inference_requests": 5,
            },
            {},
            "failed",
            None,
        ),
    ]
    for overrides, options, status, reason in cases:
        decision = decide(make_result(**overrides), **options)
        assert (decision.status, decision.retry_reason) == (status, reason)


def test_decide_attempt_validates_bounds() -> None:
    result = make_result()
    for attempt_count, max_attempts in ((0, 3), (1, 0), (True, 3), (1, False), (1.0, 3)):
        with pytest.raises(ValueError):
            decide_attempt(
                result,
                allow_empty_patch=False,
                attempt_count=attempt_count,  # type: ignore[arg-type]
                max_attempts=max_attempts,  # type: ignore[arg-type]
                verify_cmd=None,
            )


def test_suffix_instruction_rejects_unknown_reason() -> None:
    with pytest.raises(ValueError):
        build_suffix_meta_instruction("nope")


# ---------------------------------------------------------------------------
# AgentAdapter
# ---------------------------------------------------------------------------


class _DummyAdapter:
    harness_name = "dummy"

    def build_invocation(self, request: InvocationRequest) -> Invocation:
        return Invocation(
            argv=("agent", "--prompt", request.prompt),
            env={"AGENT_API_KEY": "secret-env-value"},
            config_files={"config.toml": "secret-file-value"},
        )

    def normalize_result(self, report: AgentReport, *, measured: MeasuredOutcome):
        return build_result(report, measured)


def test_agent_adapter_protocol_and_normalization() -> None:
    adapter = _DummyAdapter()
    assert isinstance(adapter, AgentAdapter)
    measured = MeasuredOutcome(exit_code=0, patch_extracted=True, patch_bytes=1)
    report = AgentReport(RESULT_SCHEMA_VERSION, "completed")
    assert adapter.normalize_result(report, measured=measured).measured == measured


def test_invocation_repr_does_not_leak_values() -> None:
    secret = "super-secret-token"
    request = InvocationRequest(
        prompt=f"do the work with {secret}",
        workdir="/repo",
        options={"api_key": secret},
    )
    invocation = Invocation(
        argv=("agent", "--token", secret),
        env={"AGENT_API_KEY": secret},
        config_files={"config.toml": secret},
    )
    for text in (repr(request), repr(invocation)):
        assert secret not in text
        assert "AGENT_API_KEY" not in text
        assert "api_key" not in text


# ---------------------------------------------------------------------------
# Import direction and re-export identity
# ---------------------------------------------------------------------------


def test_src_does_not_import_scripts() -> None:
    src = Path(__file__).resolve().parent.parent / "src" / "commandinfer"
    offenders: list[str] = []
    for path in sorted(src.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "scripts" or alias.name.startswith("scripts."):
                        offenders.append(f"{path}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if module == "scripts" or module.startswith("scripts."):
                    offenders.append(f"{path}:{node.lineno}: from {module}")
    assert offenders == []


def test_swebench_analyze_reexports_the_same_objects() -> None:
    from scripts import swebench_analyze

    assert swebench_analyze.classify_stop_reason is classify_stop_reason
    assert swebench_analyze.STOP_CLASSES is STOP_CLASSES
    assert swebench_analyze.NORMAL_STOP_CLASSES is NORMAL_STOP_CLASSES


def test_contract_package_reexports_the_limits() -> None:
    from commandinfer import contracts
    from commandinfer.contracts import agent_result

    assert contracts.MAX_NOTES == agent_result.MAX_NOTES
    assert contracts.MAX_NOTES_BYTES == agent_result.MAX_NOTES_BYTES
    assert contracts.MAX_RESULT_BYTES == agent_result.MAX_RESULT_BYTES
    assert contracts.MAX_STOP_REASON_BYTES == agent_result.MAX_STOP_REASON_BYTES
    assert contracts.MAX_SUMMARY_BYTES == agent_result.MAX_SUMMARY_BYTES
    for name in (
        "MAX_NOTES",
        "MAX_NOTES_BYTES",
        "MAX_RESULT_BYTES",
        "MAX_STOP_REASON_BYTES",
        "MAX_SUMMARY_BYTES",
    ):
        assert name in contracts.__all__


def test_agent_result_exports_the_new_limits() -> None:
    from commandinfer.contracts import agent_result

    for name in ("MAX_NOTES_BYTES", "MAX_STOP_REASON_BYTES"):
        assert name in agent_result.__all__


def test_design_document_initialization_order_matches_code() -> None:
    section = DESIGN_DOC.read_text(encoding="utf-8").split("### 3.6", 1)[1].split("## 4.", 1)[0]
    markers = [
        "open transaction",
        "`busy_timeout = 5000`",
        "`BEGIN IMMEDIATE`",
        "`COMMIT`",
        "enable WAL",
    ]
    positions = [section.index(marker) for marker in markers]
    assert positions == sorted(positions)
