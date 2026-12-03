"""Batch runner: scoring, error isolation, bounded concurrency and resume."""

import asyncio
from pathlib import Path

from pydantic import BaseModel

from llm_regression_guard.dataset import load_dataset
from llm_regression_guard.judge import JudgeVerdict
from llm_regression_guard.llm.base import LLMError, LLMRequest, LLMResponse, T
from llm_regression_guard.llm.fake import FakeLLMClient
from llm_regression_guard.prompts import load_prompt
from llm_regression_guard.results import CaseResult
from llm_regression_guard.runner import EvalConfig, load_checkpoint, run_evaluation
from llm_regression_guard.schemas import Category, Classification

ROOT = Path(__file__).resolve().parents[1]
DATASET = load_dataset(ROOT / "tests" / "fixtures" / "mini_dataset.json")
PROMPT = load_prompt("v2", ROOT / "prompts")
CFG = EvalConfig(model="claude-haiku-5-5", judge_model="claude-sonnet-5-5", concurrency=3)


def oracle(
    *,
    judge_score: int = 4,
    fail_on: str | None = None,
    wrong_on: str | None = None,
    answer: Category = Category.GENERAL,
) -> FakeLLMClient:
    """Answers with the expected category (looked up by e-mail text) and a fixed judge score."""
    expected = {c.email: c.expected_category for c in DATASET.cases}

    def respond(request: LLMRequest, output_type: type[BaseModel]) -> BaseModel | Exception:
        if output_type is JudgeVerdict:
            return JudgeVerdict(explanation="ok", score=judge_score)
        email = request.messages[-1].content.split("<email>\n")[1].split("\n</email>")[0]
        if fail_on and fail_on in email:
            return LLMError("simulated timeout")
        category = expected[email]
        if wrong_on and wrong_on in email:
            category = answer
        return Classification(category=category, summary="A summary.")

    return FakeLLMClient(respond)


def run(
    client: FakeLLMClient, cfg: EvalConfig = CFG, checkpoint: Path | None = None
) -> list[CaseResult]:
    return asyncio.run(run_evaluation(list(DATASET.cases), PROMPT, client, client, cfg, checkpoint))


def test_all_correct_with_good_summaries_pass() -> None:
    client = oracle()
    results = run(client)
    assert [r.case_id for r in results] == [c.id for c in DATASET.cases]  # dataset order kept
    assert all(r.passed and r.category_correct and r.judge_score == 4 for r in results)
    assert len(client.calls) == 2 * len(DATASET.cases)  # classify + judge per case
    assert all(r.cost_usd is not None and r.cost_usd > 0 for r in results)


def test_low_judge_score_fails_even_with_right_category() -> None:
    results = run(oracle(judge_score=2))
    assert all(r.category_correct and not r.passed for r in results)


def test_wrong_category_fails() -> None:
    results = {r.case_id: r for r in run(oracle(wrong_on="charged twice"))}
    assert not results["fx-billing-001"].passed
    assert results["fx-billing-001"].predicted_category is Category.GENERAL
    assert results["fx-billing-002"].passed


def test_acceptable_category_counts_as_correct() -> None:
    # fx-ambiguous-001 expects billing but also accepts account.
    accepted = {r.case_id: r for r in run(oracle(wrong_on="locked out", answer=Category.ACCOUNT))}
    assert accepted["fx-ambiguous-001"].category_correct
    rejected = {r.case_id: r for r in run(oracle(wrong_on="locked out", answer=Category.GENERAL))}
    assert not rejected["fx-ambiguous-001"].category_correct


def test_one_failing_case_does_not_stop_the_batch() -> None:
    results = {r.case_id: r for r in run(oracle(fail_on="office in Lyon"))}
    failed = results["fx-general-001"]
    assert failed.error is not None and "timeout" in failed.error
    assert not failed.passed
    assert sum(r.passed for r in results.values()) == len(DATASET.cases) - 1


def test_judge_can_be_disabled() -> None:
    client = oracle(judge_score=1)
    results = run(client, EvalConfig(model="m", judge_model=None))
    assert all(r.passed and r.judge_score is None for r in results)
    assert len(client.calls) == len(DATASET.cases)


class SlowClient:
    """Counts how many calls are in flight at once."""

    def __init__(self) -> None:
        self.inner = oracle()
        self.in_flight = 0
        self.max_in_flight = 0

    async def complete(self, request: LLMRequest, output_type: type[T]) -> LLMResponse[T]:
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        await asyncio.sleep(0.01)
        try:
            return await self.inner.complete(request, output_type)
        finally:
            self.in_flight -= 1


def test_concurrency_is_bounded() -> None:
    client = SlowClient()
    asyncio.run(run_evaluation(list(DATASET.cases), PROMPT, client, client, CFG))
    assert client.max_in_flight == CFG.concurrency


def test_resume_skips_completed_cases_and_retries_errors(tmp_path: Path) -> None:
    checkpoint = tmp_path / "partial.jsonl"
    first = run(oracle(fail_on="office in Lyon"), checkpoint=checkpoint)
    assert len(load_checkpoint(checkpoint)) == len(first) - 1  # errored case not "done"

    checkpoint.write_text(checkpoint.read_text(encoding="utf-8") + '{"truncated', encoding="utf-8")
    client = oracle()
    second = run(client, checkpoint=checkpoint)
    assert len(client.calls) == 2  # only the previously failed case: classify + judge
    assert all(r.passed for r in second)
