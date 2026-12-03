"""Comparison logic and status decision on synthetic runs."""

import pytest

from llm_regression_guard.compare import Status, Thresholds, compare_runs
from tests.helpers import make_run

T = Thresholds(warn=0.03, critical=0.08, alpha=0.05)


def flipped(n: int, regressions: int, improvements: int = 0) -> tuple[list[bool], list[bool]]:
    """Baseline passes all but `improvements` cases; candidate loses the first `regressions`."""
    base = [True] * (n - improvements) + [False] * improvements
    cand = [False] * regressions + [True] * (n - regressions - improvements) + [True] * improvements
    return base, cand


@pytest.mark.parametrize(
    ("n", "regressions", "expected"),
    [
        (100, 0, Status.PASS),
        (100, 2, Status.PASS),  # -2 points, under the warning threshold
        (100, 4, Status.WARNING),  # -4 points
        (100, 10, Status.FAIL),  # -10 points, p = 0.002
    ],
)
def test_status_follows_thresholds(n: int, regressions: int, expected: Status) -> None:
    base, cand = flipped(n, regressions)
    result = compare_runs(make_run(base), make_run(cand, prompt="v2"), T)
    assert result.status is expected
    assert len(result.regressions) == regressions
    assert result.delta == pytest.approx(-regressions / n)


def test_large_but_not_significant_drop_is_only_a_warning() -> None:
    base, cand = flipped(10, 1)  # -10 points from ONE case: p = 1.0
    result = compare_runs(make_run(base), make_run(cand), T)
    assert result.p_value == 1.0
    assert result.status is Status.WARNING
    assert any("downgraded" in r for r in result.reasons)

    strict = Thresholds(warn=0.03, critical=0.08, require_significance=False)
    assert compare_runs(make_run(base), make_run(cand), strict).status is Status.FAIL


def test_improvements_and_regressions_cancel_out_in_the_rate_not_in_the_lists() -> None:
    base, cand = flipped(40, regressions=3, improvements=3)
    result = compare_runs(make_run(base), make_run(cand), T)
    assert result.delta == 0
    assert (len(result.regressions), len(result.improvements)) == (3, 3)
    assert result.status is Status.PASS
    assert result.p_value == 1.0


def test_per_category_delta() -> None:
    base = [True] * 8
    cand = [False] + [True] * 7  # case-000 is billing (index 0 -> first category)
    result = compare_runs(make_run(base), make_run(cand), T)
    assert result.per_category_delta["billing"] == pytest.approx(-0.5)
    assert result.per_category_delta["technical"] == 0


def test_different_dataset_is_flagged_and_at_least_a_warning() -> None:
    base, cand = flipped(50, 0)
    result = compare_runs(make_run(base), make_run(cand, dataset_hash="other"), T)
    assert not result.comparable
    assert result.status is Status.WARNING


def test_only_common_cases_are_compared() -> None:
    baseline = make_run([True] * 10)
    candidate = make_run([True] * 12)  # two new cases
    result = compare_runs(baseline, candidate, T)
    assert result.n_common == 10
    assert any("not in the baseline" in r for r in result.reasons)


def test_errored_case_counts_as_regression() -> None:
    baseline = make_run([True] * 4)
    candidate = make_run([True] * 4)
    bad = candidate.results[0]
    bad.passed, bad.error, bad.predicted_category = False, "classification: timeout", None
    result = compare_runs(baseline, candidate, T)
    assert [c.case_id for c in result.regressions] == ["case-000"]
