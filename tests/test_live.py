"""Real API smoke test. Excluded from `make test`; run with: pytest -m live"""

import asyncio
from pathlib import Path

import pytest

from llm_regression_guard.classifier import classify_email
from llm_regression_guard.config import Settings
from llm_regression_guard.llm.anthropic_client import AnthropicClient
from llm_regression_guard.prompts import load_prompt
from llm_regression_guard.schemas import Category

PROMPTS = Path(__file__).resolve().parents[1] / "prompts"


@pytest.mark.live
def test_real_classification_of_an_obvious_billing_email() -> None:
    settings = Settings()
    if settings.anthropic_api_key is None:
        pytest.skip("ANTHROPIC_API_KEY not set")
    client = AnthropicClient(settings.anthropic_api_key)
    email = "Hello, I was charged twice for my December invoice. Please refund one payment."
    result = asyncio.run(
        classify_email(client, load_prompt("v2", PROMPTS), email, settings.llm_model)
    )
    assert result.output.category is Category.BILLING
    assert result.output.summary
