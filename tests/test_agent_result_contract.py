"""Contract tests for ``result.json`` v1.0 and the Selective Retry table (Issue #49).

All data here is synthetic: no gold patch, gold test or real evaluation output.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from commandinfer.contracts.agent_result import (
    NORMAL_STOP_CLASSES,
    RESULT_SCHEMA_VERSION,
    RETRY_EMPTY_PATCH,
    RETRY_REASONS,
    RETRY_UNVERIFIED_TURN_LIMIT,
    STOP_CLASSES,
    AgentReport,
    MeasuredOutcome,
    ResultContractError,
    build_result,
    build_suffix_meta_instruction,
    classify_stop_reason,
    decide_attempt,
    parse_agent_report,
    parse_result_json,
)


def make_result(stop_reason: str | None = "completed", **overrides: object):
    values: dict[str, object] = {
        "exit_code": 0,
        "patch_extracted": True,
        "patch_bytes": 10,
        "patch_sha256": "0" * 64,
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
    document = result.to_dict()
    trusted = document["trusted"]
    assert trusted["exit_code"] == 0
    assert trusted["patch_bytes"] == 7
    assert trusted["inference_requests"] == 4
    assert trusted["verify_passed"] is True
    # A self-report with the same key cannot overwrite a measurement.
    self_report = parse_agent_report(
        {"schema_version": "1.0", "stop_reason": "completed", "exit_code": 5}
    )
    rebuilt = build_result(self_report, result.measured)
    assert rebuilt.to_dict()["trusted"]["exit_code"] == 0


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


# ---------------------------------------------------------------------------
# Selective Retry: anomalies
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
    ["offline", "workspace_policy_blocked: hidden path", "stream_error", "stagnation"],
)
def test_abnormal_stop_classes_fail_without_retry(stop_reason: str) -> None:
    decision = decide(make_result(stop_reason=stop_reason))
    assert decision.status == "failed"
    assert decision.retry is False


def test_wall_clock_stop_fails_without_retry() -> None:
    decision = decide(make_result(stop_reason="wall_clock_timeout"))
    assert decision.status == "failed"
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


def test_verify_start_failure_is_failed_and_not_retried() -> None:
    result = make_result(verify_start_failed=True)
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


def test_non_empty_diff_with_unknown_inference_is_review_ready() -> None:
    decision = decide(make_result(inference_requests=None))
    assert decision.status == "review_ready"
    assert decision.retry is False


def test_unknown_verify_history_is_review_ready() -> None:
    result = make_result(inference_requests=2, verify_executed=None)
    decision = decide(result, verify_cmd=None)
    assert decision.status == "review_ready"
    assert decision.retry is False


def test_declared_verify_cmd_that_did_not_execute_is_review_ready() -> None:
    result = make_result(inference_requests=2, verify_executed=False)
    decision = decide(result, verify_cmd="pytest -q")
    assert decision.status == "review_ready"
    assert decision.retry is False


def test_unverified_turn_limit_retries() -> None:
    result = make_result(
        stop_reason="budget_exhausted",
        patch_bytes=4,
        inference_requests=2,
        runner_executed=False,
        agent_executed_after_last_edit=False,
    )
    decision = decide(result, verify_cmd=None)
    assert decision.status == "retry_pending"
    assert decision.retry_reason == RETRY_UNVERIFIED_TURN_LIMIT
    assert decision.suffix_instruction == build_suffix_meta_instruction(RETRY_UNVERIFIED_TURN_LIMIT)


def test_unverified_turn_limit_does_not_retry_when_agent_executed_after_edit() -> None:
    result = make_result(
        stop_reason="budget_exhausted",
        patch_bytes=4,
        inference_requests=2,
        runner_executed=False,
        agent_executed_after_last_edit=True,
    )
    decision = decide(result, verify_cmd=None)
    assert decision.status == "review_ready"
    assert decision.retry is False


def test_unverified_turn_limit_does_not_retry_at_attempt_limit() -> None:
    result = make_result(
        stop_reason="budget_exhausted",
        patch_bytes=4,
        inference_requests=2,
        runner_executed=False,
        agent_executed_after_last_edit=False,
    )
    decision = decide(result, verify_cmd=None, attempt_count=2, max_attempts=2)
    assert decision.status == "review_ready"
    assert decision.retry is False


def test_only_empty_patch_and_unverified_turn_limit_are_retryable() -> None:
    scenarios = [
        make_result(patch_bytes=0, patch_sha256=None, inference_requests=1),
        make_result(
            stop_reason="budget_exhausted",
            patch_bytes=1,
            inference_requests=1,
            runner_executed=False,
            agent_executed_after_last_edit=False,
        ),
        make_result(inference_requests=1),
        make_result(patch_bytes=0, patch_sha256=None, inference_requests=0),
        make_result(verify_executed=True, verify_passed=False, verify_exit_code=1),
    ]
    for result in scenarios:
        decision = decide(result)
        assert decision.retry_reason is None or decision.retry_reason in RETRY_REASONS


def test_suffix_instruction_rejects_unknown_reason() -> None:
    with pytest.raises(ValueError):
        build_suffix_meta_instruction("nope")


# ---------------------------------------------------------------------------
# Import direction: src must not import scripts
# ---------------------------------------------------------------------------


def test_src_does_not_import_scripts() -> None:
    src = Path(__file__).resolve().parent.parent / "src" / "commandinfer"
    offenders: list[str] = []
    for path in sorted(src.rglob("*.py")):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith(("import scripts", "from scripts")):
                offenders.append(f"{path.relative_to(src.parent.parent)}:{lineno}: {stripped}")
    assert offenders == []
