"""Your first call: `uv run python -m deskmate.hello "your question"`."""

from __future__ import annotations

import sys

from .llm import get_provider, user
from .models import cost_usd

SYSTEM = (
    "You are DeskMate, the support assistant for Kestrel Bikes, an online bike shop. "
    "Answer in two or three sentences."
)


def main() -> None:
    question = " ".join(sys.argv[1:]) or "What can you help me with?"
    provider = get_provider()
    result = provider.complete([user(question)], system=SYSTEM)

    print(result.text)
    print()
    print(f"provider   {result.provider}")
    print(f"model      {result.model}")
    print(f"tokens     {result.usage.input_tokens} in, {result.usage.output_tokens} out")
    cost = cost_usd(result.provider, result.model, result.usage)
    print(f"cost       {'unknown (no price in models.yml)' if cost is None else f'${cost:.6f}'}")
    print(f"time       {result.latency_s:.2f}s")


if __name__ == "__main__":
    main()
