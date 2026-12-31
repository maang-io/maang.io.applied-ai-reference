"""Set `max_tokens` very low and look at how the response ends.

uv run python examples/raw_sdk/probes/low_max_tokens.py 20
uv run python examples/raw_sdk/probes/low_max_tokens.py 20 "your own question"
"""

import sys

import anthropic

from deskmate.models import resolve_model

MODEL = resolve_model("anthropic")
QUESTION = "Explain in about 120 words how to check a bike's brake pads for wear."


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    question = " ".join(sys.argv[2:]) or QUESTION
    client = anthropic.Anthropic()
    response = client.messages.create(
        model=MODEL,
        max_tokens=limit,
        messages=[{"role": "user", "content": question}],
    )
    text = "".join(block.text for block in response.content if block.type == "text")
    print("max_tokens: ", limit)
    print("stop_reason:", response.stop_reason)
    print("blocks:     ", [block.type for block in response.content])
    print("usage:      ", response.usage.input_tokens, "in,", response.usage.output_tokens, "out")
    print("text:       ", repr(text))


if __name__ == "__main__":
    main()
