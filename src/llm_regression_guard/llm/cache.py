"""On-disk response cache: never pay twice for the same call."""

import json
import logging
import os
import tempfile
from pathlib import Path

from llm_regression_guard.llm.base import LLMClient, LLMRequest, LLMResponse, T

logger = logging.getLogger(__name__)


class CachedLLMClient:
    """Wraps any ``LLMClient``. Key = SHA-256(model, prompt, messages, params, output schema).

    Caveat: LLM outputs are non-deterministic, so a cache hit replays *one* past sample.
    That is what we want for cost control in development and for re-running an unchanged
    baseline in CI, but not for drift monitoring (which must disable the cache).
    """

    def __init__(self, inner: LLMClient, cache_dir: Path) -> None:
        self._inner = inner
        self._dir = cache_dir
        self._dir.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0

    async def complete(self, request: LLMRequest, output_type: type[T]) -> LLMResponse[T]:
        key = request.cache_key(output_type)
        path = self._dir / key[:2] / f"{key}.json"
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                self.hits += 1
                return LLMResponse(
                    output=output_type.model_validate(data["output"]),
                    model=data["model"],
                    input_tokens=data["input_tokens"],
                    output_tokens=data["output_tokens"],
                    latency_s=data["latency_s"],
                    cached=True,
                )
            except (ValueError, KeyError) as exc:
                logger.warning(
                    "corrupted cache entry ignored", extra={"path": str(path), "error": str(exc)}
                )

        self.misses += 1
        response = await self._inner.complete(request, output_type)
        self._write(path, response)
        return response

    @staticmethod
    def _write(path: Path, response: LLMResponse[T]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "output": response.output.model_dump(mode="json"),
            "model": response.model,
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
            "latency_s": response.latency_s,
        }
        # Write to a temp file then rename: a crash never leaves a half-written entry.
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False)
        os.replace(tmp, path)
