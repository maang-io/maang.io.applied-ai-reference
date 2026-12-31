"""Run the three operations through whichever adapter LLM_PROVIDER names.

LLM_PROVIDER=fake uv run python labs/provider_adapter/try_it.py
LLM_PROVIDER=labs.provider_adapter.claude_adapter:ClaudeAdapter \\
    uv run python labs/provider_adapter/try_it.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

# `labs` lives at the repository root, which is not on the path when this file is run directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from deskmate.llm import get_provider, user  # noqa: E402

SYSTEM = "You are DeskMate, the support assistant for Kestrel Bikes. Answer in one sentence."
QUESTION = "The front brake on my new bike is not gripping at all. What should I do?"


class Triage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    urgency: Literal["low", "medium", "high"]
    mentions_brakes: bool


def main() -> None:
    llm = get_provider()
    print(f"adapter     {type(llm).__module__}.{type(llm).__name__} (name: {llm.name})")

    result = llm.complete([user(QUESTION)], system=SYSTEM)
    print(f"complete    {result.text}")
    print(
        f"            stop={result.stop_reason} tokens={result.usage.input_tokens} in, "
        f"{result.usage.output_tokens} out"
    )

    stream = llm.stream([user(QUESTION)], system=SYSTEM)
    pieces = list(stream)
    print(
        f"stream      {len(pieces)} pieces, joined == final text: "
        f"{''.join(pieces) == stream.completion.text}"
    )

    if llm.name == "fake":
        # The fake provider has no model behind it, so it is told what to answer.
        llm.script.append({"urgency": "high", "mentions_brakes": True})
    triage, _ = llm.structured([user(f"Triage this ticket: {QUESTION}")], Triage)
    print(f"structured  {triage!r}")


if __name__ == "__main__":
    main()
