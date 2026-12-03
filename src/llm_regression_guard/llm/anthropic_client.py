"""``LLMClient`` implementation backed by the official Anthropic SDK (structured outputs)."""

import time
from typing import Any, cast

import anthropic
import httpx2
from anthropic.types import MessageParam, OutputConfigParam
from pydantic import SecretStr, ValidationError

from llm_regression_guard.llm.base import (
    ChatMessage,
    LLMError,
    LLMOutputError,
    LLMRateLimitError,
    LLMRefusalError,
    LLMRequest,
    LLMResponse,
    T,
)


class AnthropicClient:
    """Structured outputs: the server constrains the answer to the Pydantic model's schema.

    We call ``messages.create`` with ``output_config.format`` and validate ourselves rather
    than using ``messages.parse``: ``parse`` validates before we can read ``stop_reason``,
    so a refusal or a truncated answer would be misreported as a schema error.

    Transient errors (429, 5xx, overloaded, connection) are retried by the SDK itself with
    exponential backoff (``max_retries``); only what is left after that reaches us.
    """

    def __init__(
        self,
        api_key: SecretStr | None = None,
        *,
        max_retries: int = 4,
        timeout_s: float = 120.0,
        http_client: httpx2.AsyncClient | None = None,
    ) -> None:
        # api_key=None lets the SDK resolve credentials itself (env var or local profile).
        # http_client is injectable so tests can replay recorded HTTP responses offline.
        self._client = anthropic.AsyncAnthropic(
            api_key=api_key.get_secret_value() if api_key else None,
            max_retries=max_retries,
            timeout=timeout_s,
            http_client=http_client,
        )

    async def complete(self, request: LLMRequest, output_type: type[T]) -> LLMResponse[T]:
        messages = [_to_message_param(m) for m in request.messages]
        config: dict[str, Any] = {
            "format": {"type": "json_schema", "schema": anthropic.transform_schema(output_type)}
        }
        if request.effort is not None:
            config["effort"] = request.effort
        # Built as a plain dict (effort is a free string in our YAML), then typed for the SDK.
        output_config = cast(OutputConfigParam, config)

        start = time.perf_counter()
        try:
            response = await self._client.messages.create(
                model=request.model,
                max_tokens=request.max_tokens,
                system=request.system,
                messages=messages,
                output_config=output_config,
            )
        except anthropic.RateLimitError as exc:
            raise LLMRateLimitError(f"rate limited after retries: {exc.message}") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError(f"connection error: {exc}") from exc
        latency = time.perf_counter() - start

        if response.stop_reason == "refusal":
            raise LLMRefusalError("the model declined to answer")
        if response.stop_reason == "max_tokens":
            raise LLMOutputError(f"output truncated at max_tokens={request.max_tokens}")
        text = "".join(block.text for block in response.content if block.type == "text")
        try:
            parsed = output_type.model_validate_json(text)
        except ValidationError as exc:
            raise LLMOutputError(f"output does not match {output_type.__name__}: {exc}") from exc

        return LLMResponse(
            output=parsed,
            model=response.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            latency_s=latency,
        )


def _to_message_param(message: ChatMessage) -> MessageParam:
    if message.role == "user":
        return {"role": "user", "content": message.content}
    return {"role": "assistant", "content": message.content}
