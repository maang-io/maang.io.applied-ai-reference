"""Structured output with the raw `openai` SDK: a ticket triage that matches a schema.

uv run python examples/raw_sdk/structured_openai.py
"""

import json
from pathlib import Path
from typing import Literal

import openai
from pydantic import BaseModel, ConfigDict

from deskmate.models import resolve_model

MODEL = resolve_model("openai")  # the model name lives in models.yml
TICKETS = Path(__file__).resolve().parents[2] / "data" / "tickets.jsonl"
SYSTEM = "You triage support tickets for Kestrel Bikes, an online bike shop."


class Triage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    urgency: Literal["low", "medium", "high"]
    product_area: Literal["brakes", "e-bike", "frame", "orders", "payment", "returns", "shipping"]


def main(client=None):
    client = client or openai.OpenAI()  # reads OPENAI_API_KEY
    ticket = json.loads(TICKETS.read_text(encoding="utf-8").splitlines()[1])  # T-1002

    # `parse` turns the Pydantic class into a JSON Schema, sends it as
    # response_format, and validates the JSON that comes back.
    response = client.chat.completions.parse(
        model=MODEL,
        max_completion_tokens=16000,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": ticket["text"]},
        ],
        response_format=Triage,
    )
    message = response.choices[0].message
    triage = message.parsed  # a Triage instance, or None if the model refused

    print("ticket:   ", ticket["text"])
    print("raw text: ", message.content)
    print("parsed:   ", repr(triage))
    print("stop:     ", response.choices[0].finish_reason)
    print(
        "usage:    ", response.usage.prompt_tokens, "in,", response.usage.completion_tokens, "out"
    )


if __name__ == "__main__":
    main()
