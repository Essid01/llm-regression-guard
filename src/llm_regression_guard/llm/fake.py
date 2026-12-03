"""Deterministic fake ``LLMClient`` for tests and offline demos: no network, no API key."""

from collections.abc import Callable

from pydantic import BaseModel

from llm_regression_guard.llm.base import LLMRequest, LLMResponse, T

Responder = Callable[[LLMRequest, type[BaseModel]], BaseModel | Exception]


class FakeLLMClient:
    """Returns whatever ``responder`` produces; raises it if it is an exception."""

    def __init__(self, responder: Responder, *, latency_s: float = 0.01) -> None:
        self._responder = responder
        self._latency_s = latency_s
        self.calls: list[LLMRequest] = []

    async def complete(self, request: LLMRequest, output_type: type[T]) -> LLMResponse[T]:
        self.calls.append(request)
        result = self._responder(request, output_type)
        if isinstance(result, Exception):
            raise result
        output = output_type.model_validate(result.model_dump())
        prompt_chars = len(request.system) + sum(len(m.content) for m in request.messages)
        return LLMResponse(
            output=output,
            model=request.model,
            input_tokens=prompt_chars // 4,
            output_tokens=len(result.model_dump_json()) // 4,
            latency_s=self._latency_s,
        )
