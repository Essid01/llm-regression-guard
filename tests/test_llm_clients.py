"""Tests for the Anthropic client (HTTP replayed offline) and the disk cache."""

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx2 as httpx
import pytest
from pydantic import BaseModel, SecretStr

from llm_regression_guard.llm.anthropic_client import AnthropicClient
from llm_regression_guard.llm.base import (
    ChatMessage,
    LLMError,
    LLMOutputError,
    LLMRateLimitError,
    LLMRefusalError,
    LLMRequest,
)
from llm_regression_guard.llm.cache import CachedLLMClient
from llm_regression_guard.llm.fake import FakeLLMClient
from llm_regression_guard.schemas import Category, Classification

REQUEST = LLMRequest(
    model="claude-haiku-5-5",
    system="Classify.",
    messages=(ChatMessage("user", "<email>refund</email>"),),
    max_tokens=512,
    effort="low",
)


def api_message(text: str, stop_reason: str = "end_turn") -> dict[str, Any]:
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "content": [{"type": "text", "text": text}],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 120, "output_tokens": 30},
    }


def make_client(handler: Any) -> tuple[AnthropicClient, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def recording(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        result: httpx.Response = handler(request)
        return result

    http = httpx.AsyncClient(transport=httpx.MockTransport(recording))
    client = AnthropicClient(SecretStr("sk-test"), max_retries=0, http_client=http)
    return client, seen


def test_successful_call_is_parsed_and_sends_expected_body() -> None:
    answer = json.dumps({"category": "billing", "summary": "Refund request."})
    client, seen = make_client(lambda r: httpx.Response(200, json=api_message(answer)))

    result = asyncio.run(client.complete(REQUEST, Classification))

    assert result.output.category is Category.BILLING
    assert (result.input_tokens, result.output_tokens) == (120, 30)
    body = json.loads(seen[0].content)
    assert body["model"] == "claude-haiku-5-5"
    assert body["output_config"]["effort"] == "low"
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert "temperature" not in body


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (httpx.Response(200, json=api_message("", "refusal")), LLMRefusalError),
        (httpx.Response(200, json=api_message('{"category": "bill', "max_tokens")), LLMOutputError),
        (
            httpx.Response(200, json=api_message('{"category": "sales", "summary": "x"}')),
            LLMOutputError,
        ),
        (
            httpx.Response(
                429,
                json={"type": "error", "error": {"type": "rate_limit_error", "message": "slow"}},
            ),
            LLMRateLimitError,
        ),
        (
            httpx.Response(
                500, json={"type": "error", "error": {"type": "api_error", "message": "boom"}}
            ),
            LLMError,
        ),
    ],
)
def test_failures_map_to_typed_errors(response: httpx.Response, error: type[Exception]) -> None:
    client, _ = make_client(lambda r: response)
    with pytest.raises(error):
        asyncio.run(client.complete(REQUEST, Classification))


def _fixed(request: LLMRequest, output_type: type[BaseModel]) -> BaseModel:
    return Classification(category=Category.TECHNICAL, summary="Bug.")


def test_cache_returns_stored_response_without_calling_again(tmp_path: Path) -> None:
    fake = FakeLLMClient(_fixed)
    cached = CachedLLMClient(fake, tmp_path)

    first = asyncio.run(cached.complete(REQUEST, Classification))
    second = asyncio.run(cached.complete(REQUEST, Classification))

    assert len(fake.calls) == 1
    assert (first.cached, second.cached) == (False, True)
    assert second.output == first.output
    assert (cached.hits, cached.misses) == (1, 1)


def test_cache_key_changes_with_any_request_field(tmp_path: Path) -> None:
    fake = FakeLLMClient(_fixed)
    cached = CachedLLMClient(fake, tmp_path)
    variants = [
        REQUEST,
        LLMRequest(**{**REQUEST.__dict__, "model": "other"}),
        LLMRequest(**{**REQUEST.__dict__, "system": "Classify!"}),
        LLMRequest(**{**REQUEST.__dict__, "effort": "high"}),
    ]
    for request in variants:
        asyncio.run(cached.complete(request, Classification))
    assert len(fake.calls) == 4


def test_corrupted_cache_entry_is_ignored(tmp_path: Path) -> None:
    fake = FakeLLMClient(_fixed)
    cached = CachedLLMClient(fake, tmp_path)
    asyncio.run(cached.complete(REQUEST, Classification))
    for entry in tmp_path.rglob("*.json"):
        entry.write_text("{not json", encoding="utf-8")

    result = asyncio.run(cached.complete(REQUEST, Classification))
    assert result.cached is False
    assert len(fake.calls) == 2
