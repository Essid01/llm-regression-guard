"""The ``LLMClient`` interface. The pipeline depends on this, never on a provider SDK."""

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Generic, Literal, Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMError(Exception):
    """Any failure to obtain a valid structured answer from the model."""


class LLMRateLimitError(LLMError):
    """Rate limit still hit after the SDK's own retries."""


class LLMRefusalError(LLMError):
    """The model declined to answer (``stop_reason == "refusal"``)."""


class LLMOutputError(LLMError):
    """The answer was truncated or did not match the expected schema."""


@dataclass(frozen=True)
class ChatMessage:
    role: Literal["user", "assistant"]
    content: str


@dataclass(frozen=True)
class LLMRequest:
    """Everything that determines a model call. Also the basis of the cache key."""

    model: str
    system: str
    messages: tuple[ChatMessage, ...]
    max_tokens: int
    effort: str | None = None

    def cache_key(self, output_type: type[BaseModel]) -> str:
        payload = {
            "request": asdict(self),
            "schema": output_type.model_json_schema(),
        }
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class LLMResponse(Generic[T]):
    output: T
    model: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    cached: bool = False


class LLMClient(Protocol):
    """Minimal async interface: one structured completion."""

    async def complete(self, request: LLMRequest, output_type: type[T]) -> LLMResponse[T]: ...
