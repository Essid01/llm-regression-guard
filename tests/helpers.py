"""Builders for synthetic runs with a known outcome."""

from datetime import UTC, datetime

from llm_regression_guard.results import CaseResult, RunMetadata, RunRecord, summarise
from llm_regression_guard.schemas import Category

CATEGORIES = list(Category)


def make_run(
    passes: list[bool],
    *,
    prompt: str = "v1",
    dataset_hash: str = "ds-hash",
    run_id: str | None = None,
    created_at: datetime | None = None,
    simulated: bool = False,
) -> RunRecord:
    """One case per entry; case i has category CATEGORIES[i % 4] and passes iff passes[i]."""
    results = [
        CaseResult(
            case_id=f"case-{i:03d}",
            expected_category=CATEGORIES[i % 4],
            predicted_category=CATEGORIES[i % 4] if ok else CATEGORIES[(i + 1) % 4],
            summary="summary",
            category_correct=ok,
            judge_score=5 if ok else 2,
            passed=ok,
            latency_s=0.5,
        )
        for i, ok in enumerate(passes)
    ]
    created = created_at or datetime(2026, 12, 1, tzinfo=UTC)
    return RunRecord(
        metadata=RunMetadata(
            run_id=run_id or f"{created:%Y%m%dT%H%M%SZ}-{prompt}-abcdef",
            created_at=created,
            prompt_version=prompt,
            prompt_hash="p-hash",
            model="m",
            judge_model="j",
            dataset_version="1.0.0",
            dataset_hash=dataset_hash,
            simulated=simulated,
        ),
        summary=summarise(results),
        results=results,
    )
