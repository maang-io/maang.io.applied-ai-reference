"""Reads models.yml: which model to call, and what a call costs."""

from __future__ import annotations

import os
from functools import lru_cache
from importlib import resources
from typing import TYPE_CHECKING, Any

import yaml

if TYPE_CHECKING:  # deskmate.llm imports this module, so the type is not imported at run time
    from .llm.types import Usage


@lru_cache
def catalog() -> dict[str, Any]:
    text = resources.files("deskmate").joinpath("models.yml").read_text(encoding="utf-8")
    return yaml.safe_load(text)


def resolve_model(provider: str, model: str | None = None) -> str:
    """Pick the model: explicit name or tier, then LLM_MODEL, then the provider's default tier."""
    entry = catalog()["providers"][provider]
    choice = model or os.environ.get("LLM_MODEL") or entry["default"]
    return entry["tiers"].get(choice, choice)


def model_info(provider: str, model: str) -> dict[str, Any]:
    return catalog()["providers"].get(provider, {}).get("models", {}).get(model, {})


def cost_usd(provider: str, model: str, usage: Usage) -> float | None:
    """Cost of one call in dollars, or None when models.yml has no price for the model."""
    info = model_info(provider, model)
    if info.get("input") is None or info.get("output") is None:
        return None
    cached_price = info.get("cached_input")
    if cached_price is None:
        cached_price = info["input"]
    fresh = max(usage.input_tokens - usage.cached_input_tokens, 0)
    total = (
        fresh * info["input"]
        + usage.cached_input_tokens * cached_price
        + usage.output_tokens * info["output"]
    )
    return total / 1_000_000
