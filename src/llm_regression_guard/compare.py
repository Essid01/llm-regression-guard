"""Compare a candidate run with a baseline run, case by case, and decide a status."""

from dataclasses import dataclass, field
from enum import StrEnum

from llm_regression_guard.results import CaseResult, RunRecord
from llm_regression_guard.stats import BootstrapCI, mcnemar_exact, paired_bootstrap_ci


class Status(StrEnum):
    PASS = "pass"
    WARNING = "warning"
    FAIL = "fail"


@dataclass(frozen=True)
class Thresholds:
    warn: float = 0.03
    critical: float = 0.08
    alpha: float = 0.05
    # FAIL (merge blocked) only when the drop is both large and statistically significant.
    require_significance: bool = True


@dataclass(frozen=True)
class CaseChange:
    case_id: str
    baseline: CaseResult
    candidate: CaseResult


@dataclass(frozen=True)
class Comparison:
    baseline: RunRecord
    candidate: RunRecord
    n_common: int
    comparable: bool  # same dataset content: otherwise the bar moved
    baseline_pass_rate: float  # on common cases
    candidate_pass_rate: float
    baseline_accuracy: float
    candidate_accuracy: float
    per_category_delta: dict[str, float]  # pass-rate delta by expected category
    regressions: list[CaseChange]  # pass -> fail
    improvements: list[CaseChange]  # fail -> pass
    p_value: float
    ci: BootstrapCI | None
    status: Status
    reasons: list[str] = field(default_factory=list)
    alpha: float = 0.05

    @property
    def delta(self) -> float:
        return self.candidate_pass_rate - self.baseline_pass_rate

    @property
    def significant(self) -> bool:
        return self.p_value < self.alpha


def _rate(values: list[bool]) -> float:
    return sum(values) / len(values) if values else 0.0


def compare_runs(baseline: RunRecord, candidate: RunRecord, thresholds: Thresholds) -> Comparison:
    base, cand = baseline.by_case(), candidate.by_case()
    common = [cid for cid in base if cid in cand]  # baseline (dataset) order
    b_pass = [base[c].passed for c in common]
    c_pass = [cand[c].passed for c in common]

    regressions = [
        CaseChange(c, base[c], cand[c]) for c in common if base[c].passed and not cand[c].passed
    ]
    improvements = [
        CaseChange(c, base[c], cand[c]) for c in common if not base[c].passed and cand[c].passed
    ]

    per_category: dict[str, float] = {}
    for cat in sorted({base[c].expected_category.value for c in common}):
        ids = [c for c in common if base[c].expected_category.value == cat]
        per_category[cat] = _rate([cand[c].passed for c in ids]) - _rate(
            [base[c].passed for c in ids]
        )

    p_value = mcnemar_exact(len(regressions), len(improvements))
    ci = paired_bootstrap_ci(b_pass, c_pass) if common else None
    comparable = baseline.metadata.dataset_hash == candidate.metadata.dataset_hash

    drop = _rate(b_pass) - _rate(c_pass)
    reasons: list[str] = []
    if drop >= thresholds.critical:
        status = Status.FAIL
        reasons.append(
            f"pass rate dropped {drop:.1%} (critical threshold {thresholds.critical:.0%})"
        )
    elif drop >= thresholds.warn:
        status = Status.WARNING
        reasons.append(f"pass rate dropped {drop:.1%} (warning threshold {thresholds.warn:.0%})")
    else:
        status = Status.PASS
    if status is not Status.PASS:
        significant = p_value < thresholds.alpha
        reasons.append(
            f"McNemar p = {p_value:.3f}: "
            + ("statistically significant" if significant else "could be noise")
        )
        if status is Status.FAIL and thresholds.require_significance and not significant:
            # A big drop driven by a handful of flipped cases is not enough to block a merge.
            status = Status.WARNING
            reasons.append("downgraded to warning: drop not significant (re-run or add cases)")
    if not comparable:
        reasons.append("baseline and candidate used different dataset versions")
        status = max(status, Status.WARNING, key=list(Status).index)
    if len(common) < len(cand):
        reasons.append(f"{len(cand) - len(common)} candidate case(s) not in the baseline: ignored")

    return Comparison(
        baseline=baseline,
        candidate=candidate,
        n_common=len(common),
        comparable=comparable,
        baseline_pass_rate=_rate(b_pass),
        candidate_pass_rate=_rate(c_pass),
        baseline_accuracy=_rate([base[c].category_correct for c in common]),
        candidate_accuracy=_rate([cand[c].category_correct for c in common]),
        per_category_delta=per_category,
        regressions=regressions,
        improvements=improvements,
        p_value=p_value,
        ci=ci,
        status=status,
        reasons=reasons,
        alpha=thresholds.alpha,
    )
