"""Unit tests for Issue #14: Best-of-N sampling (--samples N), 4-stage zero-leakage selection, and transparent compare."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

import batch
from scripts import swebench_eval, swebench_select


def _make_diff(path: str, old_line: str, new_line: str) -> str:
    return (
        f"diff --git a/{path} b/{path}\n"
        "index 1111111..2222222 100644\n"
        f"--- a/{path}\n"
        f"+++ b/{path}\n"
        "@@ -1,3 +1,3 @@\n"
        " def f(x):\n"
        f"-{old_line}\n"
        f"+{new_line}\n"
    )


def _write_dataset(path: Path, items: list[dict[str, Any]]) -> Path:
    path.write_text("\n".join(json.dumps(it) for it in items) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. prepare --samples N generation & guards
# ---------------------------------------------------------------------------


def test_prepare_samples_backward_compat_apc_grouping_and_guards(tmp_path: Path) -> None:
    dataset = _write_dataset(
        tmp_path / "ds.jsonl",
        [
            {
                "instance_id": "django__django-11138",
                "repo": "django/django",
                "base_commit": "aaa111",
                "problem_statement": "Fix timezone conversion.",
            },
            {
                "instance_id": "sympy__sympy-11618",
                "repo": "sympy/sympy",
                "base_commit": "bbb222",
                "problem_statement": "Fix Point.distance dimension mismatch.",
            },
        ],
    )
    ca_bin = tmp_path / "commandagent"
    ca_bin.write_bytes(b"\x7fELF")
    eval_root = tmp_path / "eval_root"

    # --samples 1 matches legacy layout identically
    info1 = swebench_eval.prepare_run(
        dataset_path=dataset,
        mode="docker",
        eval_root=eval_root,
        run_name="single_run",
        commandagent_bin=ca_bin,
        samples=1,
    )
    assert info1["samples"] == 1
    assert info1["instance_count"] == 2
    assert info1["task_count"] == 2
    assert "samples_dir" not in info1
    tasks1 = batch.load_batch_tasks(Path(info1["tasks_path"]))
    assert [t.id for t in tasks1] == ["django__django-11138", "sympy__sympy-11618"]
    assert str(eval_root.resolve() / "patches_single_run" / "django__django-11138.patch") in tasks1[0].cmd
    assert str(eval_root.resolve() / "runs_single_run" / "django__django-11138") in tasks1[0].cmd

    # --samples 3 produces APC-grouped tasks (<iid>__s1..s3) with isolated dirs and cycled styles/efforts
    info3 = swebench_eval.prepare_run(
        dataset_path=dataset,
        mode="docker",
        eval_root=eval_root,
        run_name="bon3_run",
        commandagent_bin=ca_bin,
        samples=3,
        sample_prompt_styles=["minimal", "thorough"],
        sample_reasoning_efforts=["medium", "high"],
        isolate_network=True,
    )
    assert info3["samples"] == 3
    assert info3["instance_count"] == 2
    assert info3["task_count"] == 6
    assert info3["samples_dir"] == str(eval_root.resolve() / "patches_bon3_run" / "samples")

    tasks3 = batch.load_batch_tasks(Path(info3["tasks_path"]))
    # APC-friendly consecutive grouping per instance_id
    assert [t.id for t in tasks3] == [
        "django__django-11138__s1",
        "django__django-11138__s2",
        "django__django-11138__s3",
        "sympy__sympy-11618__s1",
        "sympy__sympy-11618__s2",
        "sympy__sympy-11618__s3",
    ]
    # Task runner still receives original instance_id, isolated patch & run dirs
    t0 = tasks3[0]
    assert t0.cmd[t0.cmd.index("--instance-id") + 1] == "django__django-11138"
    assert t0.cmd[t0.cmd.index("--patch-file") + 1].endswith("patches_bon3_run/samples/django__django-11138/s1.patch")
    assert t0.cmd[t0.cmd.index("--run-dir") + 1].endswith("runs_bon3_run/django__django-11138__s1")
    assert t0.env == {"COMMANDAGENT_COMPATIBLE_REASONING_EFFORT": "medium"}
    assert "prompts_docker/django__django-11138.txt" in t0.cmd[t0.cmd.index("--prompt-file") + 1]

    t1 = tasks3[1]
    assert t1.env == {"COMMANDAGENT_COMPATIBLE_REASONING_EFFORT": "high"}
    assert "prompts_docker_thorough/django__django-11138.txt" in t1.cmd[t1.cmd.index("--prompt-file") + 1]

    # Reject --samples > 1 with --mode host
    wt_dir = tmp_path / "wts"
    wt_dir.mkdir()
    with pytest.raises(ValueError, match="--samples > 1"):
        swebench_eval.prepare_run(
            dataset_path=dataset,
            mode="host",
            eval_root=eval_root,
            run_name="bad_host",
            commandagent_bin=ca_bin,
            worktrees_dir=wt_dir,
            samples=3,
        )

    # Reject --samples > 1 with --mode docker --mount-worktree
    with pytest.raises(ValueError, match="--mount-worktree"):
        swebench_eval.prepare_run(
            dataset_path=dataset,
            mode="docker",
            eval_root=eval_root,
            run_name="bad_mount",
            commandagent_bin=ca_bin,
            worktrees_dir=wt_dir,
            mount_worktree=True,
            samples=2,
        )


# ---------------------------------------------------------------------------
# 2. Diff splitting & Stage 1 code_patch-only emission
# ---------------------------------------------------------------------------


def test_split_unified_diff_protects_production_modules_and_strips_test_doc_hunks() -> None:
    raw = (
        _make_diff("django/test/client.py", "    return a", "    return b")
        + _make_diff("src/_pytest/logging.py", "    x = 1", "    x = 2")
        + _make_diff("tests/test_client.py", "    assert 1", "    assert 2")
        + _make_diff("testing/test_logging.py", "    assert 1", "    assert 2")
        + _make_diff("docs/releases/3.0.rst", "    old", "    new")
        + _make_diff("CHANGES.md", "    old", "    new")
    )
    parts = swebench_select.split_unified_diff(raw)
    # `django/test/client.py` and `src/_pytest/logging.py` are production code, NOT test files
    assert parts.code_files == ["django/test/client.py", "src/_pytest/logging.py"]
    assert parts.test_files == ["tests/test_client.py", "testing/test_logging.py"]
    assert parts.doc_files == ["docs/releases/3.0.rst", "CHANGES.md"]
    assert "django/test/client.py" in parts.code_patch
    assert "tests/test_client.py" not in parts.code_patch
    assert "CHANGES.md" not in parts.code_patch
    assert parts.code_changed_lines == 4


def test_stage1_filters_empty_and_doc_only_and_emits_code_patch_only_fast_path() -> None:
    item = swebench_select.SelectionDatasetItem(
        instance_id="astropy__astropy-14369",
        image="swebench/sweb.eval.x86_64.astropy_1776_astropy-14369:latest",
    )
    verify_calls: list[Any] = []

    def _never_called(*args: Any) -> Any:
        verify_calls.append(args)
        raise AssertionError("Fast path with <=1 valid candidate must launch 0 containers")

    cands = [
        swebench_select.CandidatePatch("s1", "s1", item.instance_id, ""),
        swebench_select.CandidatePatch(
            "s2", "s2", item.instance_id, _make_diff("docs/index.rst", " old", " new")
        ),
        swebench_select.CandidatePatch(
            "s3",
            "s3",
            item.instance_id,
            _make_diff("astropy/units/cds.py", "    x = 1", "    x = 2")
            + _make_diff("astropy/units/tests/test_cds.py", "    assert 1", "    assert 2"),
        ),
    ]
    patch_out, report = swebench_select.select_patch_for_instance(
        item,
        cands,
        verify_docker=True,
        keep_test_patch=False,
        verify_fn=_never_called,
    )
    assert verify_calls == []
    assert report["selected_candidate_id"] == "s3"
    assert report["selection_reason"] == "stage1_single_valid_fast_path"
    assert "astropy/units/cds.py" in patch_out
    assert "test_cds.py" not in patch_out

    # --keep-test-patch preserves full raw patch
    full_out, _ = swebench_select.select_patch_for_instance(
        item,
        cands,
        verify_docker=True,
        keep_test_patch=True,
        verify_fn=_never_called,
    )
    assert "test_cds.py" in full_out


# ---------------------------------------------------------------------------
# 3. Strict events.jsonl command sanitization & test output parsers
# ---------------------------------------------------------------------------


def test_sanitize_test_command_accepts_allowlisted_and_rejects_unsafe_or_truncated() -> None:
    # Accepted allowlisted prefixes
    assert swebench_select.sanitize_test_command("pytest -q tests/test_foo.py") == [
        "pytest", "-q", "tests/test_foo.py"
    ]
    assert swebench_select.sanitize_test_command("python -m pytest testing/test_logging.py -k 'clear'") == [
        "python", "-m", "pytest", "testing/test_logging.py", "-k", "clear"
    ]
    assert swebench_select.sanitize_test_command("./tests/runtests.py timezones") == [
        "python", "tests/runtests.py", "timezones"
    ]
    assert swebench_select.sanitize_test_command("python tests/runtests.py --parallel=1 timezones") == [
        "python", "tests/runtests.py", "--parallel=1", "timezones"
    ]
    assert swebench_select.sanitize_test_command("bin/test sympy/geometry/tests/test_point.py") == [
        "python", "bin/test", "sympy/geometry/tests/test_point.py"
    ]
    assert swebench_select.sanitize_test_command("python -m unittest tests.test_mod") == [
        "python", "-m", "unittest", "tests.test_mod"
    ]

    # Rejected: truncation, unclosed quotes, metacharacters, non-allowlisted, bare pytest, traversal
    rejected = [
        "pytest tests/test_foo.py...",
        "pytest tests/test_foo.py [truncated]",
        "pytest -k 'unclosed quote tests/test_foo.py",
        "pytest tests/test_foo.py -k",
        "pytest tests/test_foo.py && pip download six",
        "pytest tests/test_foo.py || echo hi",
        "pytest tests/test_foo.py; id",
        "pytest tests/test_foo.py | cat",
        "pytest $(echo tests/test_foo.py)",
        "pytest `echo tests/test_foo.py`",
        "pytest tests/test_foo.py > /tmp/out",
        "pytest tests/test_foo.py\nwhoami",
        "pip download pytest==7.2.0",
        "python -c 'import os; os.system(\"id\")'",
        "bash -c 'pytest tests/test_foo.py'",
        "pytest",
        "pytest -q",
        "pytest ../outside/test_a.py",
        "pytest -o addopts='--help' tests/test_foo.py",
        "pytest /etc/passwd",
    ]
    for bad in rejected:
        assert swebench_select.sanitize_test_command(bad) is None, f"Should reject: {bad!r}"


def test_parse_test_output_supports_pytest_django_sympy_and_zero_test_guard() -> None:
    # Pytest pass
    r_py_ok = swebench_select.parse_test_output(
        ["pytest", "tests/test_a.py"],
        "=== 14 passed, 2 skipped in 0.42s ===\n",
        "",
        0,
    )
    assert (r_py_ok.passed, r_py_ok.failed, r_py_ok.errors) == (14, 0, 0)
    assert r_py_ok.strict_pass is True
    assert r_py_ok.zero_tests is False

    # Pytest zero-test non-pass guard (exit 0 or exit 5 with 0 tests)
    r_py_zero = swebench_select.parse_test_output(
        ["pytest", "tests/test_a.py", "-k", "nonexistent"],
        "collected 0 items\n=== no tests ran in 0.01s ===\n",
        "",
        0,
    )
    assert r_py_zero.zero_tests is True
    assert r_py_zero.strict_pass is False

    # Django runtests.py with pre-existing failures + errors (django-11138 pattern)
    r_dj_err = swebench_select.parse_test_output(
        ["python", "tests/runtests.py", "timezones"],
        "",
        "Ran 57 tests in 1.234s\n\nFAILED (failures=3, errors=4)\n",
        1,
    )
    assert (r_dj_err.passed, r_dj_err.failed, r_dj_err.errors) == (50, 3, 4)
    assert r_dj_err.strict_pass is False

    r_dj_better = swebench_select.parse_test_output(
        ["python", "tests/runtests.py", "timezones"],
        "",
        "Ran 57 tests in 1.100s\n\nFAILED (failures=3)\n",
        1,
    )
    assert (r_dj_better.passed, r_dj_better.failed, r_dj_better.errors) == (54, 3, 0)
    assert (r_dj_better.failed + r_dj_better.errors) < (r_dj_err.failed + r_dj_err.errors)

    # SymPy bin/test
    r_sympy = swebench_select.parse_test_output(
        ["python", "bin/test", "sympy/geometry/tests/test_point.py"],
        "tests finished: 25 passed, 1 expected to fail, in 2.34 seconds\n",
        "",
        0,
    )
    assert (r_sympy.passed, r_sympy.failed, r_sympy.errors) == (25, 0, 0)
    assert r_sympy.strict_pass is True

    r_sympy_fail = swebench_select.parse_test_output(
        ["python", "bin/test", "sympy/geometry/tests/test_point.py"],
        "tests finished: 20 passed, 2 failed, 1 exceptions, in 2.34 seconds\n",
        "",
        1,
    )
    assert (r_sympy_fail.passed, r_sympy_fail.failed, r_sympy_fail.errors) == (20, 2, 1)

    # Crash / syntax error with rc=1 and no summary counts as error=1
    r_crash = swebench_select.parse_test_output(
        ["pytest", "tests/test_a.py"],
        "",
        "SyntaxError: invalid syntax\n",
        1,
    )
    assert r_crash.errors == 1
    assert r_crash.strict_pass is False


# ---------------------------------------------------------------------------
# 4. Stage 2 failure/error-count ranking (django-11138) + zero-test guard
# ---------------------------------------------------------------------------


def test_stage2_ranks_by_failure_error_count_under_baseline_failures_and_shared_cmds(
    tmp_path: Path,
) -> None:
    item = swebench_select.SelectionDatasetItem(
        instance_id="django__django-11138",
        image="swebench/sweb.eval.x86_64.django_1776_django-11138:latest",
        repo="django/django",
    )
    ev1 = tmp_path / "ev1.jsonl"
    ev1.write_text(
        json.dumps({"tool": "run_shell", "args": {"command": "./tests/runtests.py timezones"}, "exit_code": 1})
        + "\n",
        encoding="utf-8",
    )

    cands = [
        swebench_select.CandidatePatch(
            "bad_errors", "bad_errors", item.instance_id,
            _make_diff("django/db/backends/mysql/operations.py", "    return a", "    return b"),
            events_path=ev1,
        ),
        swebench_select.CandidatePatch(
            "winner_no_errors", "winner_no_errors", item.instance_id,
            _make_diff("django/db/backends/mysql/operations.py", "    return a", "    return c"),
        ),
        swebench_select.CandidatePatch(
            "zero_tests_cand", "zero_tests_cand", item.instance_id,
            _make_diff("django/db/backends/mysql/operations.py", "    return a", "    return d"),
        ),
    ]

    seen_cmds: list[list[list[str]]] = []

    def _fake_verify(
        _iid: str, _img: str, code_patch: str, _test_patch: str | None, cmds: Any
    ) -> tuple[bool, bool, list[swebench_select.TestRunResult]]:
        seen_cmds.append([list(c) for c in cmds])
        cmd0 = list(cmds[0])
        if "return b" in code_patch:
            return True, True, [swebench_select.TestRunResult(cmd0, 1, passed=50, failed=3, errors=4, runner="unittest")]
        if "return c" in code_patch:
            return True, True, [swebench_select.TestRunResult(cmd0, 1, passed=54, failed=3, errors=0, runner="unittest")]
        # Zero-test candidate exits 0 with 0 tests -> MUST NOT beat real test runs!
        return True, True, [swebench_select.TestRunResult(cmd0, 0, passed=0, failed=0, errors=0, runner="unittest")]

    _, report = swebench_select.select_patch_for_instance(
        item, cands, verify_docker=True, verify_fn=_fake_verify
    )
    # Identical shared command set executed on all 3 candidates
    assert len(seen_cmds) == 3
    assert seen_cmds[0] == seen_cmds[1] == seen_cmds[2] == [["python", "tests/runtests.py", "timezones"]]
    assert report["selected_candidate_id"] == "winner_no_errors"
    assert report["selection_reason"] == "stage2_regression_winner"


# ---------------------------------------------------------------------------
# 5. Stage 3 Two-Step Self-Bias Guard (scikit-learn-12682 & sympy-11618 / N=3)
# ---------------------------------------------------------------------------


def test_stage3_rejects_self_only_buggy_test_bias_sklearn_12682_pattern() -> None:
    item = swebench_select.SelectionDatasetItem(
        instance_id="scikit-learn__scikit-learn-12682",
        image="swebench/sweb.eval.x86_64.scikit-learn_1776_scikit-learn-12682:latest",
        repo="scikit-learn/scikit-learn",
    )
    good_code = _make_diff("sklearn/decomposition/dict_learning.py", "    max_iter = 1000", "    max_iter = self.transform_max_iter")
    buggy_code = _make_diff("sklearn/decomposition/dict_learning.py", "    max_iter = 1000", "    max_iter = 999")
    buggy_test = _make_diff("sklearn/decomposition/tests/test_dict_learning.py", "    assert 1", "    assert max_iter == 999")

    cands = [
        swebench_select.CandidatePatch("q38_40", "q38_40", item.instance_id, good_code),
        swebench_select.CandidatePatch("q4_40", "q4_40", item.instance_id, good_code),
        # Buggy candidate is the ONLY one that authored a test; its test passes ONLY itself!
        swebench_select.CandidatePatch("q4_60", "q4_60", item.instance_id, buggy_code + buggy_test),
    ]

    def _fake_verify(
        _iid: str, _img: str, code_patch: str, test_patch: str | None, cmds: Any
    ) -> tuple[bool, bool, list[swebench_select.TestRunResult]]:
        cmd0 = list(cmds[0]) if cmds else ["pytest"]
        if test_patch is None:
            # Stage 2: all 3 tie on existing regression tests
            return True, True, [swebench_select.TestRunResult(cmd0, 0, passed=10, failed=0, errors=0, runner="pytest")]
        # Stage 3: q4_60's buggy test passes ONLY on q4_60's buggy_code, fails on q38_40 & q4_40
        if "max_iter = 999" in code_patch:
            return True, True, [swebench_select.TestRunResult(cmd0, 0, passed=1, failed=0, errors=0, runner="pytest")]
        return True, True, [swebench_select.TestRunResult(cmd0, 1, passed=0, failed=1, errors=0, runner="pytest")]

    patch_out, report = swebench_select.select_patch_for_instance(
        item, cands, verify_docker=True, verify_fn=_fake_verify
    )
    assert report["stage3_cross_tests"]["authored_test_candidates"] == ["q4_60"]
    assert report["stage3_cross_tests"]["validated_test_candidates"] == []  # Rejected as self-only!
    assert report["selected_candidate_id"] in ("q38_40", "q4_40")
    assert "self.transform_max_iter" in patch_out


def test_stage3_validates_cross_test_and_fairly_scores_author_sympy_n3_pattern() -> None:
    item = swebench_select.SelectionDatasetItem(
        instance_id="sympy__sympy-11618",
        image="swebench/sweb.eval.x86_64.sympy_1776_sympy-11618:latest",
        repo="sympy/sympy",
    )
    good_code_short = _make_diff("sympy/geometry/point.py", "    return a", "    return zip_longest(a, b)")
    good_code_longer = (
        _make_diff("sympy/geometry/point.py", "    return a", "    x = zip_longest(a, b)\n+    return x")
    )
    wrong_code = _make_diff("sympy/geometry/point.py", "    return a", "    return a[:2]")
    valid_test = _make_diff("sympy/geometry/tests/test_point.py", "    assert 1", "    assert Point(2,0).distance(Point(1,0,2)) == sqrt(5)")

    cands = [
        # Author of legitimate test (also shorter valid code)
        swebench_select.CandidatePatch("s1_author", "s1_author", item.instance_id, good_code_short + valid_test),
        # Second correct candidate (no test)
        swebench_select.CandidatePatch("s2_good", "s2_good", item.instance_id, good_code_longer),
        # Incorrect candidate (no test; even shorter than s1/s2 to verify Stage 3 eliminates it first!)
        swebench_select.CandidatePatch("s3_wrong", "s3_wrong", item.instance_id, wrong_code),
    ]

    def _fake_verify(
        _iid: str, _img: str, code_patch: str, test_patch: str | None, cmds: Any
    ) -> tuple[bool, bool, list[swebench_select.TestRunResult]]:
        cmd0 = list(cmds[0]) if cmds else ["python", "bin/test"]
        if test_patch is None:
            return True, True, [swebench_select.TestRunResult(cmd0, 0, passed=20, failed=0, errors=0, runner="sympy")]
        # Validated test passes on BOTH s1_author (i == j) and s2_good (i != j), fails on s3_wrong
        if "zip_longest" in code_patch:
            return True, True, [swebench_select.TestRunResult(cmd0, 0, passed=5, failed=0, errors=0, runner="sympy")]
        return True, True, [swebench_select.TestRunResult(cmd0, 1, passed=4, failed=1, errors=0, runner="sympy")]

    _, report = swebench_select.select_patch_for_instance(
        item, cands, verify_docker=True, verify_fn=_fake_verify
    )
    assert report["stage3_cross_tests"]["validated_test_candidates"] == ["s1_author"]
    by_id = {c["candidate_id"]: c for c in report["candidates"]}
    # Author s1_author MUST receive fair score == 1 (equal to s2_good), while s3_wrong == 0 is eliminated
    assert by_id["s1_author"]["stage3_cross_test_passes"] == 1
    assert by_id["s2_good"]["stage3_cross_test_passes"] == 1
    assert by_id["s3_wrong"]["stage3_cross_test_passes"] == 0
    assert report["selected_candidate_id"] == "s1_author"


# ---------------------------------------------------------------------------
# 6. Stage 4 indent-preserving normalization & minimal-diff tie-breaker
# ---------------------------------------------------------------------------


def test_stage4_preserves_python_indentation_and_uses_minimal_diff_tie_breaker() -> None:
    # Distinct Python indentation MUST NOT hash-collide
    patch_inner_indent = _make_diff("pkg/mod.py", "        return None", "        return value")
    patch_outer_indent = _make_diff("pkg/mod.py", "        return None", "    return value")
    norm_inner = swebench_select.normalize_code_patch(patch_inner_indent)
    norm_outer = swebench_select.normalize_code_patch(patch_outer_indent)
    assert norm_inner != norm_outer
    assert swebench_select.hash_normalized_code(norm_inner) != swebench_select.hash_normalized_code(norm_outer)

    # Comments, blank lines, and trailing spaces DO normalize to identical hash
    patch_with_comment = (
        "diff --git a/pkg/mod.py b/pkg/mod.py\n"
        "--- a/pkg/mod.py\n"
        "+++ b/pkg/mod.py\n"
        "@@ -1,3 +1,5 @@\n"
        "-        return None\n"
        "+        # explain fix\n"
        "+        return value   # inline comment   \n"
        "+\n"
    )
    assert swebench_select.hash_normalized_code(
        swebench_select.normalize_code_patch(patch_with_comment)
    ) == swebench_select.hash_normalized_code(norm_inner)

    # Minimal-diff tie-breaker (astropy-14369 pattern) when tests & consensus tie
    item = swebench_select.SelectionDatasetItem(
        instance_id="astropy__astropy-14369",
        image="swebench/sweb.eval.x86_64.astropy_1776_astropy-14369:latest",
    )
    concise_patch = _make_diff("astropy/units/cds.py", "    p[0] = a", "    p[0] = a / b")
    bloated_patch = (
        "diff --git a/astropy/units/cds.py b/astropy/units/cds.py\n"
        "--- a/astropy/units/cds.py\n"
        "+++ b/astropy/units/cds.py\n"
        "@@ -1,3 +1,7 @@\n"
        "-    p[0] = a\n"
        "+    tmp1 = a\n"
        "+    tmp2 = b\n"
        "+    tmp3 = tmp1 / tmp2\n"
        "+    p[0] = tmp3\n"
    )
    cands = [
        swebench_select.CandidatePatch("bloated", "bloated", item.instance_id, bloated_patch),
        swebench_select.CandidatePatch("concise", "concise", item.instance_id, concise_patch),
    ]
    _, report = swebench_select.select_patch_for_instance(item, cands, verify_docker=False)
    assert report["selected_candidate_id"] == "concise"


# ---------------------------------------------------------------------------
# 7. Zero-leakage proof, multi-run replay, container flags & cleanup
# ---------------------------------------------------------------------------


def test_select_zero_leakage_and_multi_run_offline_replay(tmp_path: Path) -> None:
    sentinel_gold_patch = "SENTINEL_GOLD_PATCH_DO_NOT_READ_999"
    sentinel_test_patch = "SENTINEL_GOLD_TEST_PATCH_DO_NOT_READ_888"
    sentinel_f2p = "SENTINEL_FAIL_TO_PASS_777"
    sentinel_p2p = "SENTINEL_PASS_TO_PASS_666"

    dataset = _write_dataset(
        tmp_path / "ds_with_gold.jsonl",
        [
            {
                "instance_id": "django__django-10097",
                "repo": "django/django",
                "base_commit": "abc123",
                "problem_statement": "Fix URLValidator.",
                "patch": sentinel_gold_patch,
                "test_patch": sentinel_test_patch,
                "FAIL_TO_PASS": [sentinel_f2p],
                "PASS_TO_PASS": [sentinel_p2p],
            }
        ],
    )

    # Confirm loader stores ONLY non-gold fields
    loaded = swebench_select.load_selection_dataset(dataset)
    assert len(loaded) == 1
    assert loaded[0].instance_id == "django__django-10097"
    assert not hasattr(loaded[0], "patch")
    assert not hasattr(loaded[0], "test_patch")
    assert not hasattr(loaded[0], "FAIL_TO_PASS")

    # Build 3 multi-run candidate dirs (2 agree on same normalized fix, 1 differs)
    for name, diff_txt, cost in (
        ("run_a", _make_diff("django/core/validators.py", "    x = 1", "    x = 2"), 1.25),
        ("run_b", _make_diff("django/core/validators.py", "    x = 1", "    x = 2  # comment"), 1.30),
        ("run_c", _make_diff("django/core/validators.py", "    x = 1", "    x = 999"), 1.10),
    ):
        pdir = tmp_path / f"patches_{name}"
        bdir = tmp_path / f"batch_{name}"
        pdir.mkdir()
        bdir.mkdir()
        (pdir / "django__django-10097.patch").write_text(diff_txt, encoding="utf-8")
        (bdir / "summary.json").write_text(
            json.dumps({"total_manifest_tasks": 1, "estimated_cost_usd": cost, "wall_s": 100.0}),
            encoding="utf-8",
        )

    out_patches = tmp_path / "selected_patches"
    rc = swebench_eval.main(
        [
            "select",
            "--dataset",
            str(dataset),
            "--out-patches-dir",
            str(out_patches),
            "--no-verify-docker",
            "--candidate-dir",
            f"run_a={tmp_path / 'patches_run_a'}::{tmp_path / 'batch_run_a'}",
            "--candidate-dir",
            f"run_b={tmp_path / 'patches_run_b'}::{tmp_path / 'batch_run_b'}",
            "--candidate-dir",
            f"run_c={tmp_path / 'patches_run_c'}::{tmp_path / 'batch_run_c'}",
        ]
    )
    assert rc == 0

    selected_patch = (out_patches / "django__django-10097.patch").read_text(encoding="utf-8")
    report_text = (out_patches / "selection_report.json").read_text(encoding="utf-8")
    report = json.loads(report_text)

    assert "x = 2" in selected_patch
    assert report["aggregated_cost_usd"] == pytest.approx(3.65)
    assert report["total_instances"] == 1
    assert report["total_samples"] == 3
    assert report["samples_per_instance"] == 3
    assert report["unstopped_containers"] == 0

    # Zero leakage proof: none of the sentinel gold fields appear anywhere in outputs
    for sentinel in (sentinel_gold_patch, sentinel_test_patch, sentinel_f2p, sentinel_p2p):
        assert sentinel not in selected_patch
        assert sentinel not in report_text


def test_verify_docker_cmd_isolation_labels_and_cleanup_on_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cmd = swebench_select.build_verify_docker_cmd(
        container_name="ci-sel-django-1234",
        image="swebench/sweb.eval.x86_64.django_1776_django-10097:latest",
        platform="linux/amd64",
        instance_id="django__django-10097",
        mount_dir=tmp_path,
    )
    assert cmd[cmd.index("--network") + 1] == "none"
    assert "managed_by=commandinfer" in cmd
    assert "commandinfer.mode=swebench-select" in cmd
    assert "commandinfer.instance_id=django__django-10097" in cmd
    assert cmd[cmd.index("--cpus") + 1] == "2"
    assert cmd[cmd.index("--memory") + 1] == "4g"
    assert any(arg.endswith(":/in:ro") for arg in cmd)

    removed: list[str] = []

    def _timeout_run(argv: list[str], **_kw: Any) -> Any:
        raise subprocess.TimeoutExpired(argv, timeout=1.0)

    def _fake_rm(cname: str, **_kw: Any) -> bool:
        removed.append(cname)
        return True

    monkeypatch.setattr(swebench_select.subprocess, "run", _timeout_run)
    monkeypatch.setattr(swebench_select, "force_remove_container", _fake_rm)

    apply_ok, _t_ok, results = swebench_select.run_docker_verification(
        instance_id="django__django-10097",
        image="swebench/sweb.eval.x86_64.django_1776_django-10097:latest",
        code_patch=_make_diff("a.py", "x=1", "x=2"),
        commands=[["pytest", "-q", "tests/test_a.py"]],
    )
    assert apply_ok is True
    assert len(results) == 1
    assert results[0].timed_out is True
    assert results[0].errors == 1
    assert len(removed) == 1
    assert removed[0].startswith("ci-sel-django")


# ---------------------------------------------------------------------------
# 8. compare denominator separation (total_instances vs total_samples) & cost
# ---------------------------------------------------------------------------


def test_compare_separates_total_instances_from_total_samples_and_aggregates_cost(
    tmp_path: Path,
) -> None:
    # Single-run N=1 (24 tasks)
    b1 = tmp_path / "batch_n1"
    b1.mkdir()
    (b1 / "summary.json").write_text(
        json.dumps(
            {
                "total_manifest_tasks": 24,
                "succeeded": 20,
                "failed": 4,
                "timed_out": 0,
                "concurrency": 16,
                "docker_concurrency": 8,
                "wall_s": 600.0,
                "estimated_cost_usd": 1.20,
                "docker_cleanup": {"unstopped_containers": 0},
            }
        ),
        encoding="utf-8",
    )
    ev1 = tmp_path / "eval_n1.json"
    ev1.write_text(
        json.dumps({"total_instances": 24, "resolved_ids": ["x"] * 12, "completed_instances": 20}),
        encoding="utf-8",
    )

    # Single-batch Best-of-3 (--samples 3 => total_manifest_tasks=72, but total_instances=24!)
    b3 = tmp_path / "batch_bon3"
    b3.mkdir()
    (b3 / "summary.json").write_text(
        json.dumps(
            {
                "total_manifest_tasks": 72,
                "succeeded": 65,
                "failed": 7,
                "timed_out": 0,
                "concurrency": 16,
                "docker_concurrency": 8,
                "wall_s": 1620.0,
                "estimated_cost_usd": 3.60,
                "docker_cleanup": {"unstopped_containers": 0},
            }
        ),
        encoding="utf-8",
    )
    ev3 = tmp_path / "eval_bon3.json"
    ev3.write_text(
        json.dumps({"total_instances": 24, "resolved_ids": ["x"] * 15, "completed_instances": 22}),
        encoding="utf-8",
    )
    p3 = tmp_path / "patches_bon3"
    p3.mkdir()
    (p3 / "selection_report.json").write_text(
        json.dumps(
            {
                "total_instances": 24,
                "total_samples": 72,
                "samples_per_instance": 3,
                "aggregated_cost_usd": 3.60,
                "unstopped_containers": 0,
            }
        ),
        encoding="utf-8",
    )

    # Multi-batch 3-run ensemble (3 separate batch dirs aggregated)
    ens_batches = []
    for i, cost in enumerate((1.27, 1.27, 1.40), start=1):
        bd = tmp_path / f"ens_b{i}"
        bd.mkdir()
        (bd / "summary.json").write_text(
            json.dumps(
                {
                    "total_manifest_tasks": 24,
                    "succeeded": 21,
                    "failed": 3,
                    "wall_s": 500.0,
                    "estimated_cost_usd": cost,
                    "docker_cleanup": {"unstopped_containers": 0},
                }
            ),
            encoding="utf-8",
        )
        ens_batches.append(bd)
    ev_ens = tmp_path / "eval_ens.json"
    ev_ens.write_text(
        json.dumps({"total_instances": 24, "resolved_ids": ["x"] * 14, "completed_instances": 21}),
        encoding="utf-8",
    )

    row_n1 = swebench_eval.summarize_run(label="Q3.8 Pass@1", batch_dir=b1, eval_json=ev1)
    row_bon3 = swebench_eval.summarize_run(label="Q3.8 Best-of-3", batch_dir=b3, eval_json=ev3, patches_dir=p3)
    row_ens = swebench_eval.summarize_run(
        label="Q3.8+Q4 Ensemble",
        batch_dir=ens_batches[0],
        extra_batch_dirs=ens_batches[1:],
        eval_json=ev_ens,
    )

    # Denominator MUST be 24 (NOT 72!) for Best-of-3 and multi-batch ensemble
    assert row_n1["total_instances"] == 24 and row_n1["total_samples"] == 24 and row_n1["samples"] == 1
    assert row_bon3["total_instances"] == 24 and row_bon3["total_samples"] == 72 and row_bon3["samples"] == 3
    assert row_bon3["resolved_rate"] == pytest.approx(15 / 24, abs=1e-4)
    assert row_bon3["cost_per_task_usd"] == pytest.approx(3.60 / 24, abs=1e-4)
    assert row_bon3["cost_per_resolved_usd"] == pytest.approx(3.60 / 15, abs=1e-4)

    assert row_ens["total_instances"] == 24 and row_ens["total_samples"] == 72 and row_ens["samples"] == 3
    assert row_ens["estimated_cost_usd"] == pytest.approx(3.94)
    assert row_ens["cost_per_task_usd"] == pytest.approx(3.94 / 24, abs=1e-4)
    assert row_ens["cost_per_resolved_usd"] == pytest.approx(3.94 / 14, abs=1e-4)

    md = swebench_eval.format_comparison_markdown([row_n1, row_bon3, row_ens])
    assert "| Q3.8 Pass@1 | 12/24 (50.0%) | 20/24 | 60.0% | N=1 |" in md
    assert "| Q3.8 Best-of-3 | 15/24 (62.5%) | 22/24 | 68.2% | Best-of-3 |" in md
    assert "| Q3.8+Q4 Ensemble | 14/24 (58.3%) | 21/24 | 66.7% | Best-of-3 |" in md


def test_container_verify_harness_is_python36_compatible() -> None:
    """Older SWE-bench images (Django/scikit-learn) ship Python 3.6 in conda testbed."""
    harness = swebench_select.CONTAINER_VERIFY_HARNESS
    assert "capture_output=" not in harness
    assert "text=True" not in harness
    assert "stdout=subprocess.PIPE" in harness
    assert "stderr=subprocess.PIPE" in harness
    compile(harness, "<CONTAINER_VERIFY_HARNESS>", "exec")


def test_extract_events_telemetry_supports_commandagent_runtime_bash_policy_and_tool_execute(
    tmp_path: Path,
) -> None:
    """Real CommandAgent v0.1.11 events emit runtime_bash_policy + tool_execute(status='ok')."""
    ef = tmp_path / "events.jsonl"
    ef.write_text(
        "\n".join(
            [
                json.dumps({"event": "tool_execute", "name": "Edit", "status": "ok"}),
                json.dumps(
                    {
                        "event": "runtime_bash_policy",
                        "command_summary": "cd /testbed && ./tests/runtests.py timezones --parallel 1",
                        "tool_name": "Bash",
                    }
                ),
                json.dumps({"event": "tool_execute", "name": "Bash", "status": "ok"}),
                # Piped read-only tail/grep must be extracted into commands, NOT succeeded_commands
                json.dumps(
                    {
                        "event": "runtime_bash_policy",
                        "command_summary": "cd /testbed/tests && python runtests.py dates 2>&1 | tail -20",
                        "tool_name": "Bash",
                    }
                ),
                json.dumps({"event": "tool_execute", "name": "Bash", "status": "ok"}),
                # Unsafe pipe or chained git command must STILL be rejected
                json.dumps(
                    {
                        "event": "runtime_bash_policy",
                        "command_summary": "cd /testbed && pytest tests/test_a.py | python -c 'import os'",
                        "tool_name": "Bash",
                    }
                ),
                json.dumps({"event": "tool_execute", "name": "Bash", "status": "ok"}),
                json.dumps(
                    {
                        "event": "runtime_bash_policy",
                        "command_summary": "cd /testbed && git stash && python tests/runtests.py timezones 2>&1 | tail -5",
                        "tool_name": "Bash",
                    }
                ),
                json.dumps({"event": "tool_execute", "name": "Bash", "status": "ok"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    tel = swebench_select.extract_events_telemetry(ef)
    assert tel.post_edit_test_ok is True
    assert ["python", "tests/runtests.py", "timezones", "--parallel", "1"] in tel.succeeded_commands
    assert ["python", "tests/runtests.py", "dates"] in tel.commands
    assert ["python", "tests/runtests.py", "dates"] not in tel.succeeded_commands
    assert all("test_a.py" not in " ".join(c) for c in tel.commands)
    assert all("git" not in c for c in tel.commands)



