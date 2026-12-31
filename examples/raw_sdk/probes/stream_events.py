"""List the raw events of one stream, in the order they arrive.

uv run python examples/raw_sdk/probes/stream_events.py
uv run python examples/raw_sdk/probes/stream_events.py "your own question"
"""

import sys

import anthropic

from deskmate.models import resolve_model

MODEL = resolve_model("anthropic")


def main():
    client = anthropic.Anthropic()
    question = " ".join(sys.argv[1:]) or "Count from 1 to 5, separated by spaces."
    # `stream=True` on `create` gives the events as the API sends them, with nothing assembled.
    events = client.messages.create(
        model=MODEL,
        max_tokens=64000,
        messages=[{"role": "user", "content": question}],
        stream=True,
    )
    for n, event in enumerate(events, start=1):
        detail = ""
        if event.type == "message_start":
            detail = f"usage={event.message.usage.model_dump(exclude_none=True)}"
        elif event.type == "content_block_start":
            detail = f"index={event.index} block={event.content_block.type}"
        elif event.type == "content_block_delta":
            delta = event.delta
            shown = getattr(delta, "text", None)
            detail = f"index={event.index} {delta.type}"
            if shown is not None:
                detail += f" {shown!r}"
        elif event.type == "content_block_stop":
            detail = f"index={event.index}"
        elif event.type == "message_delta":
            detail = (
                f"stop_reason={event.delta.stop_reason} "
                f"usage={event.usage.model_dump(exclude_none=True)}"
            )
        print(f"{n:>3}  {event.type:<20} {detail}")


if __name__ == "__main__":
    main()
