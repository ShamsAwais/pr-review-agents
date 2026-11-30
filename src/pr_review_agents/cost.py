"""Token -> USD cost estimation."""

from __future__ import annotations

import os

from subagent_orchestrator import Usage

# USD per 1M tokens (input, output). Override or add models with PR_REVIEW_PRICE_INPUT /
# PR_REVIEW_PRICE_OUTPUT, which take precedence over this table.
PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
}


def price_for(model: str) -> tuple[float, float] | None:
    env_in, env_out = (
        os.environ.get("PR_REVIEW_PRICE_INPUT"),
        os.environ.get("PR_REVIEW_PRICE_OUTPUT"),
    )
    if env_in and env_out:
        return float(env_in), float(env_out)
    name = model.rsplit("/", 1)[-1]
    # longest key first so "gpt-4o-mini" wins over "gpt-4o"
    for key in sorted(PRICES_PER_MTOK, key=len, reverse=True):
        if name == key or name.startswith(key + "-"):
            return PRICES_PER_MTOK[key]
    return None


def estimate_cost(usage: Usage, model: str) -> float | None:
    price = price_for(model)
    if price is None:
        return None
    return (usage.input_tokens * price[0] + usage.output_tokens * price[1]) / 1_000_000
