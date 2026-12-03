"""Significance tests checked against hand-computed values."""

import pytest

from llm_regression_guard.stats import mcnemar_exact, paired_bootstrap_ci


@pytest.mark.parametrize(
    ("b", "c", "expected"),
    [
        (0, 0, 1.0),  # no discordant pair: no evidence at all
        (5, 5, 1.0),  # balanced flips: capped at 1
        (3, 0, 0.25),  # 2 * 0.5**3
        (7, 0, 0.015625),  # 2 * 0.5**7
        (10, 2, 2 * 79 / 4096),  # 2 * (C(12,0)+C(12,1)+C(12,2)) / 2**12
        (2, 10, 2 * 79 / 4096),  # symmetric
    ],
)
def test_mcnemar_exact_known_values(b: int, c: int, expected: float) -> None:
    assert mcnemar_exact(b, c) == pytest.approx(expected)


def test_mcnemar_rejects_negative_counts() -> None:
    with pytest.raises(ValueError):
        mcnemar_exact(-1, 2)


def test_bootstrap_identical_runs_give_zero_interval() -> None:
    runs = [True, False, True, True]
    ci = paired_bootstrap_ci(runs, runs)
    assert (ci.delta, ci.low, ci.high) == (0.0, 0.0, 0.0)


def test_bootstrap_total_collapse_is_certain() -> None:
    ci = paired_bootstrap_ci([True] * 20, [False] * 20)
    assert (ci.delta, ci.low, ci.high) == (-1.0, -1.0, -1.0)


def test_bootstrap_interval_contains_observed_delta_and_is_deterministic() -> None:
    base = [True] * 80
    cand = [True] * 72 + [False] * 8  # 8 regressions = -10 points
    first = paired_bootstrap_ci(base, cand, seed=1)
    again = paired_bootstrap_ci(base, cand, seed=1)
    assert first == again
    assert first.delta == pytest.approx(-0.1)
    assert first.low < -0.1 < first.high < 0  # clearly negative, never above zero


def test_bootstrap_requires_paired_inputs() -> None:
    with pytest.raises(ValueError):
        paired_bootstrap_ci([True], [True, False])
    with pytest.raises(ValueError):
        paired_bootstrap_ci([], [])
