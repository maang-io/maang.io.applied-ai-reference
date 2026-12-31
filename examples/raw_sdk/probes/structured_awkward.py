"""Give structured output a ticket that does not fit the schema, several times.

uv run python examples/raw_sdk/probes/structured_awkward.py
"""

import sys
from typing import Literal

import anthropic
from pydantic import BaseModel, ConfigDict

from deskmate.models import resolve_model

MODEL = resolve_model("anthropic")
SYSTEM = "You triage support tickets for Kestrel Bikes, an online bike shop."
AWKWARD = [
    "Do you have any job openings at your Denver warehouse? I have forklift experience.",
    "asdf",
    "The frame has a crack near the bottom bracket, and my card was charged twice for it.",
]
RUNS = 3


class Triage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    urgency: Literal["low", "medium", "high"]
    product_area: Literal["brakes", "e-bike", "frame", "orders", "payment", "returns", "shipping"]


def main():
    client = anthropic.Anthropic()
    tickets = sys.argv[1:] or AWKWARD
    for ticket in tickets:
        print("ticket:", ticket)
        for run in range(1, RUNS + 1):
            response = client.messages.parse(
                model=MODEL,
                max_tokens=16000,
                system=SYSTEM,
                messages=[{"role": "user", "content": ticket}],
                output_format=Triage,
            )
            raw = "".join(block.text for block in response.content if block.type == "text")
            print(f"  run {run}: stop={response.stop_reason} raw={raw}")
        print()


if __name__ == "__main__":
    main()
