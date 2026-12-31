"""Messages, roles and a system prompt, with the raw `anthropic` SDK.

uv run python examples/raw_sdk/messages_claude.py
"""

import json
from pathlib import Path

import anthropic

from deskmate.models import resolve_model

MODEL = resolve_model("anthropic")  # the model name lives in models.yml
TICKETS = Path(__file__).resolve().parents[2] / "data" / "tickets.jsonl"
SYSTEM = (
    "You are DeskMate, the support assistant for Kestrel Bikes, an online bike shop. "
    "Kestrel Bikes ships to all 50 US states and to Canada, and nowhere else. "
    "Answer in one or two sentences."
)


def main(client=None):
    client = client or anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
    ticket = json.loads(TICKETS.read_text(encoding="utf-8").splitlines()[2])  # T-1003

    # Request 1: one user turn. The system prompt is a parameter of its own.
    messages = [{"role": "user", "content": ticket["text"]}]
    first = client.messages.create(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM,
        messages=messages,
    )
    # `content` is a list of blocks. Keep the text blocks; other types can appear.
    answer = "".join(block.text for block in first.content if block.type == "text")
    print("user:     ", ticket["text"])
    print("assistant:", answer)
    print("stop:     ", first.stop_reason)
    print("usage:    ", first.usage.input_tokens, "in,", first.usage.output_tokens, "out")

    # Request 2: the API remembers nothing. Send the conversation so far, then the new turn.
    messages.append({"role": "assistant", "content": answer})
    messages.append({"role": "user", "content": "And to the UK?"})
    second = client.messages.create(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM,
        messages=messages,
    )
    print()
    print("user:     ", messages[-1]["content"])
    print("assistant:", "".join(block.text for block in second.content if block.type == "text"))
    print("stop:     ", second.stop_reason)
    print("usage:    ", second.usage.input_tokens, "in,", second.usage.output_tokens, "out")
    print("messages sent in request 2:", len(messages))


if __name__ == "__main__":
    main()
