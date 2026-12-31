"""One tool call round trip with the raw `anthropic` SDK.

The model asks for `get_order_status`, this script runs it, and the model answers.

uv run python examples/raw_sdk/tool_call_claude.py
"""

import json
from pathlib import Path

import anthropic

from deskmate.models import resolve_model

MODEL = resolve_model("anthropic")  # the model name lives in models.yml
TICKETS = Path(__file__).resolve().parents[2] / "data" / "tickets.jsonl"
SYSTEM = (
    "You are DeskMate, the support assistant for Kestrel Bikes, an online bike shop. "
    "Look up an order before you answer a question about it. Answer in one or two sentences."
)
ORDERS = {"KB-204817": "Left the warehouse on Monday. With the carrier. Due on Thursday."}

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


def get_order_status(order_id: str) -> str:
    """The local function. The model never runs it: this script does."""
    return ORDERS.get(order_id, f"No order found with the number {order_id}.")


def main(client=None):
    client = client or anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
    ticket = json.loads(TICKETS.read_text(encoding="utf-8").splitlines()[0])  # T-1001
    question = f"Order {ticket['order_number']}. {ticket['text']}"

    # Request 1: the model answers with a request to call the tool.
    messages = [{"role": "user", "content": question}]
    first = client.messages.create(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM,
        tools=TOOLS,
        messages=messages,
    )
    print("user:       ", question)
    print("stop:       ", first.stop_reason)
    call = next(block for block in first.content if block.type == "tool_use")
    print("tool call:  ", call.name, call.input, f"(id {call.id})")

    # Run the function ourselves. `call.input` is already a dict.
    result = get_order_status(**call.input)
    print("tool result:", result)

    # Request 2: send back the assistant turn unchanged, then the result in a user turn.
    messages.append({"role": "assistant", "content": first.content})
    messages.append(
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": call.id, "content": result}],
        }
    )
    second = client.messages.create(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM,
        tools=TOOLS,
        messages=messages,
    )
    print("assistant:  ", "".join(block.text for block in second.content if block.type == "text"))
    print("stop:       ", second.stop_reason)
    for n, r in enumerate((first, second), start=1):
        print(f"usage {n}:    ", r.usage.input_tokens, "in,", r.usage.output_tokens, "out")


if __name__ == "__main__":
    main()
