"""Streaming with the raw `anthropic` SDK: print text as it arrives, then read the final message.

uv run python examples/raw_sdk/streaming_claude.py
"""

import json
from pathlib import Path

import anthropic

from deskmate.models import resolve_model

MODEL = resolve_model("anthropic")  # the model name lives in models.yml
TICKETS = Path(__file__).resolve().parents[2] / "data" / "tickets.jsonl"
SYSTEM = (
    "You are DeskMate, the support assistant for Kestrel Bikes, an online bike shop. "
    "Answer in three short sentences."
)


def main(client=None):
    client = client or anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
    ticket = json.loads(TICKETS.read_text(encoding="utf-8").splitlines()[5])  # T-1006

    pieces = []
    with client.messages.stream(
        model=MODEL,
        max_tokens=64000,
        system=SYSTEM,
        messages=[{"role": "user", "content": ticket["text"]}],
    ) as stream:
        for text in stream.text_stream:
            pieces.append(text)
            print(text, end="", flush=True)
        # The SDK has assembled the events into one message, the same type `create` returns.
        final = stream.get_final_message()

    final_text = "".join(block.text for block in final.content if block.type == "text")
    print("\n")
    print("pieces:   ", len(pieces))
    print("joined == final text:", "".join(pieces) == final_text)
    print("stop:     ", final.stop_reason)
    print("usage:    ", final.usage.input_tokens, "in,", final.usage.output_tokens, "out")


if __name__ == "__main__":
    main()
