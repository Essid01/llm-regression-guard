"""Asynchronous batch evaluation with bounded concurrency, per-case error capture and resume."""

import asyncio
import json
import logging
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from llm_regression_guard.classifier import classify_email
from llm_regression_guard.dataset import GoldenCase
from llm_regression_guard.judge import judge_summary
from llm_regression_guard.llm.base import LLMClient, LLMError
from llm_regression_guard.pricing import estimate_cost
from llm_regression_guard.prompts import PromptConfig
from llm_regression_guard.results import CaseResult

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvalConfig:
    model: str
    judge_model: str | None  # None disables the judge (category accuracy only)
    min_judge_score: int = 3
    concurrency: int = 5
    judge_effort: str | None = "low"


def _add_cost(current: float | None, model: str, tin: int, tout: int, first: bool) -> float | None:
    cost = estimate_cost(model, tin, tout)
    if cost is None:
        return None
    return cost if first else (None if current is None else current + cost)


async def evaluate_case(
    case: GoldenCase,
    prompt: PromptConfig,
    client: LLMClient,
    judge_client: LLMClient,
    cfg: EvalConfig,
) -> CaseResult:
    """Classify, then judge the summary. Never raises: failures are recorded on the result."""
    result = CaseResult(
        case_id=case.id,
        expected_category=case.expected_category,
        acceptable_categories=case.acceptable_categories,
    )
    try:
        response = await classify_email(client, prompt, case.email, cfg.model)
    except LLMError as exc:
        logger.warning("classification failed", extra={"case_id": case.id, "error": str(exc)})
        result.error = f"classification: {exc}"
        return result

    out = response.output
    result.predicted_category = out.category
    result.summary = out.summary
    result.category_correct = case.accepts(out.category)
    result.latency_s = response.latency_s
    result.cached = response.cached
    result.input_tokens, result.output_tokens = response.input_tokens, response.output_tokens
    result.cost_usd = _add_cost(
        None, cfg.model, response.input_tokens, response.output_tokens, True
    )

    summary_ok = True
    if cfg.judge_model is not None:
        try:
            verdict = await judge_summary(
                judge_client,
                email=case.email,
                reference=case.ideal_summary,
                candidate=out.summary,
                model=cfg.judge_model,
                effort=cfg.judge_effort,
            )
        except LLMError as exc:
            logger.warning("judge failed", extra={"case_id": case.id, "error": str(exc)})
            result.error = f"judge: {exc}"
            return result
        result.judge_score = verdict.output.score
        result.judge_explanation = verdict.output.explanation
        result.input_tokens += verdict.input_tokens
        result.output_tokens += verdict.output_tokens
        result.cost_usd = _add_cost(
            result.cost_usd, cfg.judge_model, verdict.input_tokens, verdict.output_tokens, False
        )
        summary_ok = verdict.output.score >= cfg.min_judge_score

    result.passed = result.category_correct and summary_ok
    return result


def load_checkpoint(path: Path) -> dict[str, CaseResult]:
    """Completed results from a previous, interrupted run. Errored cases are retried."""
    done: dict[str, CaseResult] = {}
    if not path.is_file():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = CaseResult.model_validate_json(line)
        except ValidationError:
            continue  # a line cut by a crash
        if r.error is None:
            done[r.case_id] = r
    return done


async def run_evaluation(
    cases: list[GoldenCase],
    prompt: PromptConfig,
    client: LLMClient,
    judge_client: LLMClient,
    cfg: EvalConfig,
    checkpoint: Path | None = None,
) -> list[CaseResult]:
    """Evaluate all cases (at most ``cfg.concurrency`` in flight), in dataset order."""
    done = load_checkpoint(checkpoint) if checkpoint else {}
    if done:
        logger.info("resuming run", extra={"already_done": len(done), "total": len(cases)})
    semaphore = asyncio.Semaphore(cfg.concurrency)
    write_lock = asyncio.Lock()

    async def worker(case: GoldenCase) -> CaseResult:
        if case.id in done:
            return done[case.id]
        async with semaphore:
            result = await evaluate_case(case, prompt, client, judge_client, cfg)
        if checkpoint is not None:
            async with write_lock:
                with checkpoint.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(result.model_dump(mode="json")) + "\n")
        return result

    return list(await asyncio.gather(*(worker(c) for c in cases)))
