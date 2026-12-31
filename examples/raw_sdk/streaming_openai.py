"""Streaming with the raw `openai` SDK: print text as it arrives, then assemble the answer.

uv run python examples/raw_sdk/streaming_openai.py
"""

import json
from pathlib import Path

import openai

from deskmate.models import resolve_model

MODEL = resolve_model("openai")  # the model name lives in models.yml
TICKETS = Path(__file__).resolve().parents[2] / "data" / "tickets.jsonl"
SYSTEM = (
    "You are DeskMate, the support assistant for Kestrel Bikes, an online bike shop. "
    "Answer in three short sentences."
)


def main(client=None):
    client = client or openai.OpenAI()  # reads OPENAI_API_KEY
    ticket = json.loads(TICKETS.read_text(encoding="utf-8").splitlines()[5])  # T-1006

    pieces = []
    finish_reason = None
    usage = None
    stream = client.chat.completions.create(
        model=MODEL,
        max_completion_tokens=64000,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": ticket["text"]},
        ],
        stream=True,
        stream_options={"include_usage": True},  # without this, a stream reports no usage
    )
    for chunk in stream:
        if chunk.usage:  # the last chunk: usage, and an empty `choices` list
            usage = chunk.usage
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        if choice.finish_reason:
            finish_reason = choice.finish_reason
        if choice.delta.content:
            pieces.append(choice.delta.content)
            print(choice.delta.content, end="", flush=True)

    # Nothing assembles the chunks for you here: the answer is the pieces joined.
    final_text = "".join(pieces)
    print("\n")
    print("pieces:   ", len(pieces))
    print("characters in the joined text:", len(final_text))
    print("stop:     ", finish_reason)
    print("usage:    ", usage.prompt_tokens, "in,", usage.completion_tokens, "out")


if __name__ == "__main__":
    main()
