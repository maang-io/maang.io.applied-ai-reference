"""Stop reading a stream half way, and look at what you are left with.

uv run python examples/raw_sdk/probes/stream_cut_off.py
"""

import anthropic

from deskmate.models import resolve_model

MODEL = resolve_model("anthropic")
STOP_AFTER = 3  # text pieces


def main():
    client = anthropic.Anthropic()
    pieces = []
    with client.messages.stream(
        model=MODEL,
        max_tokens=64000,
        messages=[
            {
                "role": "user",
                "content": "Explain in about 120 words how to check a bike's brake pads for wear.",
            }
        ],
    ) as stream:
        for text in stream.text_stream:
            pieces.append(text)
            if len(pieces) == STOP_AFTER:
                break  # the user closed the tab, or your code hit a timeout
        # What the SDK has assembled so far. Do not call get_final_message() here:
        # it would read the rest of the stream.
        partial = stream.current_message_snapshot
    # Leaving the `with` block closed the connection.

    text = "".join(pieces)
    print("pieces read:      ", len(pieces))
    print("text so far:      ", repr(text))
    print("stop_reason:      ", partial.stop_reason)
    print(
        "usage so far:     ", partial.usage.input_tokens, "in,", partial.usage.output_tokens, "out"
    )
    print("blocks so far:    ", [block.type for block in partial.content])
    print("ends mid-sentence:", not text.rstrip().endswith((".", "!", "?")))


if __name__ == "__main__":
    main()
