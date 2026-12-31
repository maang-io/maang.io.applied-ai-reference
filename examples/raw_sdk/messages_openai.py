"""Messages, roles and a system prompt, with the raw `openai` SDK (Chat Completions).

uv run python examples/raw_sdk/messages_openai.py
"""

import json
from pathlib import Path

import openai

from deskmate.models import resolve_model

MODEL = resolve_model("openai")  # the model name lives in models.yml
TICKETS = Path(__file__).resolve().parents[2] / "data" / "tickets.jsonl"
SYSTEM = (
    "You are DeskMate, the support assistant for Kestrel Bikes, an online bike shop. "
    "Kestrel Bikes ships to all 50 US states and to Canada, and nowhere else. "
    "Answer in one or two sentences."
)


def main(client=None):
    client = client or openai.OpenAI()  # reads OPENAI_API_KEY
    ticket = json.loads(TICKETS.read_text(encoding="utf-8").splitlines()[2])  # T-1003

    # Request 1: one user turn. The system prompt is the first message in the list.
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": ticket["text"]},
    ]
    first = client.chat.completions.create(
        model=MODEL,
        max_completion_tokens=16000,
        messages=messages,
    )
    # The answer is one string, on the first (and only) choice.
    answer = first.choices[0].message.content
    print("user:     ", ticket["text"])
    print("assistant:", answer)
    print("stop:     ", first.choices[0].finish_reason)
    print("usage:    ", first.usage.prompt_tokens, "in,", first.usage.completion_tokens, "out")

    # Request 2: the API remembers nothing. Send the conversation so far, then the new turn.
    messages.append({"role": "assistant", "content": answer})
    messages.append({"role": "user", "content": "And to the UK?"})
    second = client.chat.completions.create(
        model=MODEL,
        max_completion_tokens=16000,
        messages=messages,
    )
    print()
    print("user:     ", messages[-1]["content"])
    print("assistant:", second.choices[0].message.content)
    print("stop:     ", second.choices[0].finish_reason)
    print("usage:    ", second.usage.prompt_tokens, "in,", second.usage.completion_tokens, "out")
    print("messages sent in request 2:", len(messages))


if __name__ == "__main__":
    main()
