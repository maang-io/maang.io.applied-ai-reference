"""Print the whole response object of a simple call and of a tool call, as JSON.

uv run python examples/raw_sdk/probes/raw_response.py message
uv run python examples/raw_sdk/probes/raw_response.py tool
uv run python examples/raw_sdk/probes/raw_response.py message "your own question"
"""

import json
import sys

import anthropic

from deskmate.models import resolve_model

MODEL = resolve_model("anthropic")
SYSTEM = (
    "You are DeskMate, the support assistant for Kestrel Bikes, an online bike shop. "
    "Kestrel Bikes ships to all 50 US states and to Canada, and nowhere else. "
    "Answer in one or two sentences."
)
TOOLS = [
    {
        "name": "get_order_status",
        "description": "Look up the shipping status of an order by its order number.",
        "input_schema": {
            "type": "object",
            "properties": {"order_id": {"type": "string", "description": "For example KB-204817"}},
            "required": ["order_id"],
            "additionalProperties": False,
        },
    }
]


def main():
    client = anthropic.Anthropic()
    kind = sys.argv[1] if len(sys.argv) > 1 else "message"
    question = " ".join(sys.argv[2:])
    if kind == "tool":
        response = client.messages.create(
            model=MODEL,
            max_tokens=16000,
            system=SYSTEM,
            tools=TOOLS,
            messages=[{"role": "user", "content": question or "Where is my order KB-204817?"}],
        )
    else:
        response = client.messages.create(
            model=MODEL,
            max_tokens=16000,
            system=SYSTEM,
            messages=[{"role": "user", "content": question or "Do you ship to Canada?"}],
        )
    print(json.dumps(response.model_dump(), indent=2))


if __name__ == "__main__":
    main()
