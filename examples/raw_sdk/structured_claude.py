"""Structured output with the raw `anthropic` SDK: a ticket triage that matches a schema.

uv run python examples/raw_sdk/structured_claude.py
"""

import json
from pathlib import Path
from typing import Literal

import anthropic
from pydantic import BaseModel, ConfigDict

from deskmate.models import resolve_model

MODEL = resolve_model("anthropic")  # the model name lives in models.yml
TICKETS = Path(__file__).resolve().parents[2] / "data" / "tickets.jsonl"
SYSTEM = "You triage support tickets for Kestrel Bikes, an online bike shop."


class Triage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    urgency: Literal["low", "medium", "high"]
    product_area: Literal["brakes", "e-bike", "frame", "orders", "payment", "returns", "shipping"]


def main(client=None):
    client = client or anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
    ticket = json.loads(TICKETS.read_text(encoding="utf-8").splitlines()[1])  # T-1002

    # `parse` turns the Pydantic class into a JSON Schema, sends it as
    # output_config.format, and validates the JSON that comes back.
    response = client.messages.parse(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM,
        messages=[{"role": "user", "content": ticket["text"]}],
        output_format=Triage,
    )
    triage = response.parsed_output  # a Triage instance, or None if there was no valid JSON

    print("ticket:   ", ticket["text"])
    print("raw text: ", "".join(block.text for block in response.content if block.type == "text"))
    print("parsed:   ", repr(triage))
    print("stop:     ", response.stop_reason)
    print("usage:    ", response.usage.input_tokens, "in,", response.usage.output_tokens, "out")


if __name__ == "__main__":
    main()
