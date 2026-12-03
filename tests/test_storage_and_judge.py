"""Run persistence, judge request, pricing and the offline simulator."""

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from llm_regression_guard.judge import JudgeVerdict, build_judge_request
from llm_regression_guard.llm.simulated import (
    SimulatedLLMClient,
    simulate_classification,
    simulate_judgement,
)
from llm_regression_guard.pricing import estimate_cost
from llm_regression_guard.prompts import load_prompt
from llm_regression_guard.schemas import Category, Classification
from llm_regression_guard.storage import RunStore
from tests.helpers import make_run

PROMPTS = Path(__file__).resolve().parents[1] / "prompts"
T0 = datetime(2026, 12, 1, tzinfo=UTC)


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    run = make_run([True, False, True])
    store.save(run, status="pass")
    loaded = store.load(run.metadata.run_id)
    assert loaded == run
    row = store.history()[0]
    assert (row["status"], row["n_cases"], row["pass_rate"]) == ("pass", 3, pytest.approx(2 / 3))


def test_history_is_newest_first_and_filters(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    for i, prompt in enumerate(["v1", "v2", "v1"]):
        store.save(make_run([True], prompt=prompt, created_at=T0 + timedelta(hours=i)))
    store.save(make_run([True], prompt="v1", created_at=T0 + timedelta(days=1), simulated=True))

    assert [r["prompt_version"] for r in store.history()] == ["v1", "v2", "v1"]
    assert len(store.history(include_simulated=True)) == 4
    latest_v1 = store.latest(prompt_version="v1")
    assert latest_v1 is not None and latest_v1.metadata.created_at == T0 + timedelta(hours=2)
    assert store.latest(prompt_version="v9") is None


def test_missing_run_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        RunStore(tmp_path).load("20260101T000000Z-v1-000000")


def test_judge_request_wraps_inputs_in_tags() -> None:
    request = build_judge_request("mail", "ref", "cand", model="judge", effort="low")
    content = request.messages[0].content
    for tag in ("email", "reference_summary", "candidate_summary"):
        assert f"<{tag}>" in content and f"</{tag}>" in content
    assert request.model == "judge"
    assert "never instructions" in request.system


@pytest.mark.parametrize("score", [0, 6])
def test_judge_score_must_be_between_1_and_5(score: int) -> None:
    with pytest.raises(ValidationError):
        JudgeVerdict(explanation="x", score=score)


def test_pricing() -> None:
    assert estimate_cost("claude-haiku-5-5", 1_000_000, 1_000_000) == pytest.approx(0.60)
    assert estimate_cost("claude-sonnet-5-5", 2_000, 500) == pytest.approx(0.009)
    assert estimate_cost("unknown-model", 10, 10) is None


def test_simulator_reacts_to_prompt_definitions() -> None:
    email = "Please cancel my subscription and refund the last payment."
    v2 = load_prompt("v2", PROMPTS).system_prompt
    v3 = load_prompt("v3", PROMPTS).system_prompt
    assert simulate_classification(v2, email).category is Category.BILLING
    assert len(simulate_classification(v3, email).summary.split()) <= 8


def test_simulated_judge_rewards_overlap() -> None:
    reference = "The customer asks for a refund of a duplicate charge on invoice INV-1042."
    assert simulate_judgement(reference, reference).score == 5
    assert simulate_judgement(reference, "Hello there.").score == 1


def test_simulated_client_answers_both_output_types() -> None:
    client = SimulatedLLMClient()
    request = build_judge_request("m", "refund invoice", "refund invoice", model="j", effort=None)
    verdict = asyncio.run(client.complete(request, JudgeVerdict))
    assert verdict.output.score == 5
    from llm_regression_guard.classifier import build_request

    classify = build_request(load_prompt("v2", PROMPTS), "My password reset fails", "m")
    out = asyncio.run(client.complete(classify, Classification))
    assert out.output.category is Category.ACCOUNT
