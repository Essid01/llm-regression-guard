"""Result types of an evaluation run and the metrics computed from them."""

import statistics
from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from llm_regression_guard.schemas import Category


class CaseResult(BaseModel):
    """Outcome of one golden case. A case that errored counts as failed (pessimistic)."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    expected_category: Category
    acceptable_categories: tuple[Category, ...] = ()
    predicted_category: Category | None = None
    summary: str | None = None
    category_correct: bool = False
    judge_score: Annotated[int, Field(ge=1, le=5)] | None = None
    judge_explanation: str | None = None
    passed: bool = False
    latency_s: float | None = None  # classification call only
    input_tokens: int = 0  # classification + judge
    output_tokens: int = 0
    cost_usd: float | None = None
    cached: bool = False
    error: str | None = None


class CategoryStats(BaseModel):
    n: int
    accuracy: float
    pass_rate: float


class RunSummary(BaseModel):
    n_cases: int
    n_passed: int
    pass_rate: float
    accuracy: float
    mean_judge_score: float | None
    n_errors: int
    latency_p50_s: float | None
    latency_p95_s: float | None
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    per_category: dict[str, CategoryStats]


class RunMetadata(BaseModel):
    run_id: str
    created_at: datetime
    label: str = ""
    prompt_version: str
    prompt_hash: str
    model: str
    judge_model: str | None
    dataset_version: str
    dataset_hash: str
    git_sha: str | None = None
    simulated: bool = False  # True when produced by the offline simulator, never a real metric


class RunRecord(BaseModel):
    metadata: RunMetadata
    summary: RunSummary
    results: list[CaseResult]

    def by_case(self) -> dict[str, CaseResult]:
        return {r.case_id: r for r in self.results}


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[int(q) - 1]


def summarise(results: list[CaseResult]) -> RunSummary:
    n = len(results)
    scores = [r.judge_score for r in results if r.judge_score is not None]
    latencies = [r.latency_s for r in results if r.latency_s is not None and not r.cached]
    costs = [r.cost_usd for r in results]
    per_category: dict[str, CategoryStats] = {}
    for cat in Category:
        subset = [r for r in results if r.expected_category is cat]
        if subset:
            per_category[cat.value] = CategoryStats(
                n=len(subset),
                accuracy=sum(r.category_correct for r in subset) / len(subset),
                pass_rate=sum(r.passed for r in subset) / len(subset),
            )
    return RunSummary(
        n_cases=n,
        n_passed=sum(r.passed for r in results),
        pass_rate=sum(r.passed for r in results) / n if n else 0.0,
        accuracy=sum(r.category_correct for r in results) / n if n else 0.0,
        mean_judge_score=statistics.fmean(scores) if scores else None,
        n_errors=sum(r.error is not None for r in results),
        latency_p50_s=_percentile(latencies, 50),
        latency_p95_s=_percentile(latencies, 95),
        input_tokens=sum(r.input_tokens for r in results),
        output_tokens=sum(r.output_tokens for r in results),
        cost_usd=None if any(c is None for c in costs) else sum(c for c in costs if c is not None),
        per_category=per_category,
    )
