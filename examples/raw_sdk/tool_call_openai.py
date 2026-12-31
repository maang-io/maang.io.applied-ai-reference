"""One tool call round trip with the raw `openai` SDK (Chat Completions).

The model asks for `get_order_status`, this script runs it, and the model answers.

uv run python examples/raw_sdk/tool_call_openai.py
"""

import json
from pathlib import Path

import openai

from deskmate.models import resolve_model

MODEL = resolve_model("openai")  # the model name lives in models.yml
TICKETS = Path(__file__).resolve().parents[2] / "data" / "tickets.jsonl"
SYSTEM = (
    "You are DeskMate, the support assistant for Kestrel Bikes, an online bike shop. "
    "Look up an order before you answer a question about it. Answer in one or two sentences."
)
ORDERS = {"KB-204817": "Left the warehouse on Monday. With the carrier. Due on Thursday."}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_order_status",
            "description": "Look up the shipping status of an order by its order number.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "For example KB-204817"}
                },
                "required": ["order_id"],
                "additionalProperties": False,
            },
        },
    }
]


def get_order_status(order_id: str) -> str:
    """The local function. The model never runs it: this script does."""
    return ORDERS.get(order_id, f"No order found with the number {order_id}.")


def main(client=None):
    client = client or openai.OpenAI()  # reads OPENAI_API_KEY
    ticket = json.loads(TICKETS.read_text(encoding="utf-8").splitlines()[0])  # T-1001
    question = f"Order {ticket['order_number']}. {ticket['text']}"

    # Request 1: the model answers with a request to call the tool.
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question},
    ]
    first = client.chat.completions.create(
        model=MODEL,
        max_completion_tokens=16000,
        tools=TOOLS,
        messages=messages,
    )
    print("user:       ", question)
    print("stop:       ", first.choices[0].finish_reason)
    call = first.choices[0].message.tool_calls[0]
    print("tool call:  ", call.function.name, call.function.arguments, f"(id {call.id})")

    # Run the function ourselves. `arguments` is a JSON string: parse it first.
    result = get_order_status(**json.loads(call.function.arguments))
    print("tool result:", result)

    # Request 2: send back the assistant turn unchanged, then the result in a tool turn.
    messages.append(first.choices[0].message)
    messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    second = client.chat.completions.create(
        model=MODEL,
        max_completion_tokens=16000,
        tools=TOOLS,
        messages=messages,
    )
    print("assistant:  ", second.choices[0].message.content)
    print("stop:       ", second.choices[0].finish_reason)
    for n, r in enumerate((first, second), start=1):
        print(f"usage {n}:    ", r.usage.prompt_tokens, "in,", r.usage.completion_tokens, "out")


if __name__ == "__main__":
    main()
