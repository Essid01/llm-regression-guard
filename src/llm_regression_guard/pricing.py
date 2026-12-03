"""Estimated cost of API calls, from the public price list."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Price:
    input_per_mtok: float
    output_per_mtok: float


# USD per million tokens, from platform.claude.com/docs/en/about-claude/models/overview
# (checked 2026-12-03). Haiku 5.5 is listed "from" this price: prompts above 100K tokens cost
# more, which never happens here. Thinking tokens are billed as output tokens.
PRICES: dict[str, Price] = {
    "claude-haiku-5-5": Price(0.10, 0.50),
    "claude-sonnet-5-5": Price(2.00, 10.00),
    "claude-opus-5-5": Price(4.00, 20.00),
}


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Cost in USD, or None for a model missing from the price list."""
    price = PRICES.get(model)
    if price is None:
        return None
    return (input_tokens * price.input_per_mtok + output_tokens * price.output_per_mtok) / 1e6
