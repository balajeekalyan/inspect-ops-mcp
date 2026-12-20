"""Model prices (Inspect's ModelCost format, $ per million tokens) and cost arithmetic."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from inspect_ai.model import ModelCost, ModelUsage


def load_costs(path: Path | None) -> dict[str, ModelCost]:
    """Read an Inspect --model-cost-config file: {"provider/model": {input, output, input_cache_write, input_cache_read}}."""
    if path is None or not path.exists():
        return {}
    text = path.read_text()
    data: dict[str, Any] = json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
    return {name: ModelCost(**c) for name, c in (data or {}).items()}


def usage_cost(model: str, usage: ModelUsage, costs: dict[str, ModelCost]) -> float | None:
    """Cost of one usage record: Inspect's own total_cost if it computed one, else from the price table."""
    if usage.total_cost is not None:
        return usage.total_cost
    price = costs.get(model)
    if price is None:
        return None
    cache_read = usage.input_tokens_cache_read or 0
    cache_write = usage.input_tokens_cache_write or 0
    return (
        usage.input_tokens * price.input
        + usage.output_tokens * price.output
        + cache_read * price.input_cache_read
        + cache_write * price.input_cache_write
    ) / 1_000_000


def usages_cost(usages: dict[str, ModelUsage], costs: dict[str, ModelCost]) -> float | None:
    """Sum over models; None if any model's cost is unknown."""
    total = 0.0
    for model, usage in usages.items():
        c = usage_cost(model, usage, costs)
        if c is None:
            return None
        total += c
    return total


def estimate_cost(
    model: str, sample_epochs: int, tokens_per_sample: tuple[float, float] | None, costs: dict[str, ModelCost]
) -> float | None:
    """Projected $ for a launch, from (input, output) tokens per sample-epoch seen in earlier runs."""
    price = costs.get(model)
    if price is None or tokens_per_sample is None:
        return None
    tin, tout = tokens_per_sample
    return sample_epochs * (tin * price.input + tout * price.output) / 1_000_000
